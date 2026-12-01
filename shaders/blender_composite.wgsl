struct BlenderSceneUniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    camera_pos_exposure: vec4<f32>,
    bounds_min_lights: vec4<f32>,
    bounds_max_bounces: vec4<f32>,
    sky_horizon: vec4<f32>,
    sky_zenith: vec4<f32>,
    flags: vec4<u32>,
    dims: vec4<u32>,
    flags2: vec4<u32>,
    c0_dims: vec4<u32>,
    c1_dims: vec4<u32>,
    c2_dims: vec4<u32>,
    params: vec4<f32>,
    post_params: vec4<f32>,
    prev_view_proj: mat4x4<f32>,
};

struct BlenderLight {
    pos_kind: vec4<f32>,
    dir_radius: vec4<f32>,
    color_power: vec4<f32>,
    spot_params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> scene: BlenderSceneUniforms;
@group(0) @binding(1) var<storage, read> lights: array<BlenderLight>;
@group(0) @binding(2) var gb_pos_rough: texture_2d<f32>;
@group(0) @binding(3) var gb_normal_metal: texture_2d<f32>;
@group(0) @binding(4) var gb_albedo_sss: texture_2d<f32>;
@group(0) @binding(5) var gb_emission_mask: texture_2d<f32>;
@group(0) @binding(6) var active_diff_gi: texture_2d<f32>;
@group(0) @binding(7) var active_glossy_gi: texture_2d<f32>;
@group(0) @binding(8) var ref_diff_gi: texture_2d<f32>;
@group(0) @binding(9) var ref_glossy_gi: texture_2d<f32>;
@group(0) @binding(10) var env_hdri_tex: texture_2d<f32>;
@group(0) @binding(11) var env_sampler: sampler;
@group(0) @binding(12) var prev_accum_tex: texture_2d<f32>;
@group(0) @binding(13) var shadows_ao_half_tex: texture_2d<f32>;
@group(0) @binding(14) var gb_local_mat: texture_2d<f32>;
@group(0) @binding(15) var gb_uv_depth: texture_2d<f32>;
@group(0) @binding(16) var color_tex_arr: texture_2d_array<f32>;
@group(0) @binding(17) var data_tex_arr: texture_2d_array<f32>;
@group(0) @binding(18) var mat_sampler: sampler;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) ndc_xy: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -3.0),
        vec2<f32>(3.0, 1.0),
        vec2<f32>(-1.0, 1.0),
    );
    let p = positions[vid];
    var out: VsOut;
    out.clip_pos = vec4<f32>(p, 0.0, 1.0);
    out.ndc_xy = p;
    return out;
}

const PI: f32 = 3.14159265359;
const TAU: f32 = 6.28318530718;

fn eval_sky(rd: vec3<f32>) -> vec3<f32> {
    if (scene.flags2.y != 0u) {
        let u = fract(atan2(rd.y, rd.x) / TAU + 0.5);
        let v = clamp(asin(clamp(rd.z, -1.0, 1.0)) / PI + 0.5, 0.001, 0.999);
        return textureSampleLevel(env_hdri_tex, env_sampler, vec2<f32>(u, v), 0.0).rgb * scene.sky_horizon.w;
    }
    let up = clamp(rd.z * 0.5 + 0.5, 0.0, 1.0);
    return mix(scene.sky_horizon.rgb, scene.sky_zenith.rgb, pow(up, 0.75)) * scene.sky_horizon.w;
}

fn distribution_ggx(n_dot_h: f32, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let denom = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 1e-5);
}

fn geometry_schlick_ggx(n_dot_v: f32, roughness: f32) -> f32 {
    let r = roughness + 1.0;
    let k = (r * r) * 0.125;
    return n_dot_v / max(n_dot_v * (1.0 - k) + k, 1e-5);
}

fn geometry_smith(n_dot_v: f32, n_dot_l: f32, roughness: f32) -> f32 {
    return geometry_schlick_ggx(n_dot_v, roughness) * geometry_schlick_ggx(n_dot_l, roughness);
}

fn fresnel_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    let p = pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
    return f0 + (vec3<f32>(1.0) - f0) * p;
}

/// Karis / Unreal Engine analytical EnvBRDF approximation for accurate metallic & dielectric IBL.
fn env_brdf_approx(f0: vec3<f32>, roughness: f32, n_dot_v: f32) -> vec3<f32> {
    let c0 = vec4<f32>(-1.0, -0.0275, -0.572, 0.022);
    let c1 = vec4<f32>(1.0, 0.0425, 1.04, -0.04);
    let r = roughness * c0 + c1;
    let a004 = min(r.x * r.x, exp2(-9.28 * n_dot_v)) * r.x + r.y;
    let ab = vec2<f32>(-1.04, 1.04) * a004 + r.zw;
    return f0 * ab.x + vec3<f32>(ab.y);
}

/// Authentic Troy Sobotka AgX sigmoid approximation (log2 inset -> 6th-order curve -> outset).
/// Matches Blender 4/5 native AgX contrast and highlight rolloff in the 3D Viewport.
fn agx_default_contrast_approx(x: vec3<f32>) -> vec3<f32> {
    let x2 = x * x;
    let x4 = x2 * x2;
    return 15.5 * x4 * x2
         - 40.14 * x4 * x
         + 31.96 * x4
         - 6.868 * x2 * x
         + 0.4298 * x2
         + 0.1191 * x
         - 0.00232;
}

fn tonemap_agx(color_in: vec3<f32>) -> vec3<f32> {
    let agx_mat = mat3x3<f32>(
        vec3<f32>(0.842479062253094, 0.0423282422610123, 0.0423756549057051),
        vec3<f32>(0.0784335999999992, 0.878468636469772, 0.0784336),
        vec3<f32>(0.0792237451477643, 0.0791661274605434, 0.879142973793104),
    );
    let agx_mat_inv = mat3x3<f32>(
        vec3<f32>(1.19687900512017, -0.0528968517574562, -0.0529716355144438),
        vec3<f32>(-0.0980208811401368, 1.15190312990417, -0.0980434501171241),
        vec3<f32>(-0.0990297440797205, -0.0989611768448433, 1.15107367264116),
    );
    let min_ev: f32 = -12.47393;
    let max_ev: f32 = 4.026069;

    var val = agx_mat * max(color_in, vec3<f32>(1e-6));
    val = clamp(log2(max(val, vec3<f32>(1e-6))), vec3<f32>(min_ev), vec3<f32>(max_ev));
    val = (val - vec3<f32>(min_ev)) / (max_ev - min_ev);
    val = agx_default_contrast_approx(val);
    val = agx_mat_inv * val;
    val = clamp(val, vec3<f32>(0.0), vec3<f32>(1.0));
    // Return linear because the Rgba8UnormSrgb target applies hardware sRGB encoding
    return pow(val, vec3<f32>(2.2));
}

fn inferno_ramp(t: f32) -> vec3<f32> {
    let x = clamp(t, 0.0, 1.0);
    let c0 = vec3<f32>(0.02, 0.02, 0.10);
    let c1 = vec3<f32>(0.34, 0.06, 0.43);
    let c2 = vec3<f32>(0.78, 0.22, 0.24);
    let c3 = vec3<f32>(0.98, 0.62, 0.09);
    let c4 = vec3<f32>(0.99, 0.98, 0.72);
    if (x < 0.25) {
        return mix(c0, c1, x * 4.0);
    } else if (x < 0.5) {
        return mix(c1, c2, (x - 0.25) * 4.0);
    } else if (x < 0.75) {
        return mix(c2, c3, (x - 0.5) * 4.0);
    }
    return mix(c3, c4, (x - 0.75) * 4.0);
}

/// 3x3 normal + position joint bilateral upsample of half-res Soft BVH Shadows (rgb) and GTAO (a).
fn sample_bilateral_shadows_ao(full_coord: vec2<i32>, world_pos: vec3<f32>, normal: vec3<f32>) -> vec4<f32> {
    let half_w = i32((scene.dims.x + 1u) / 2u);
    let half_h = i32((scene.dims.y + 1u) / 2u);
    let w = i32(scene.dims.x);
    let h = i32(scene.dims.y);
    let base_hc = full_coord / vec2<i32>(2, 2);

    var acc = vec4<f32>(0.0);
    var w_sum = 0.0;

    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
        for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
            let hc = clamp(base_hc + vec2<i32>(dx, dy), vec2<i32>(0, 0), vec2<i32>(half_w - 1, half_h - 1));
            let fc = clamp(hc * 2, vec2<i32>(0, 0), vec2<i32>(w - 1, h - 1));

            let mask_s = textureLoad(gb_emission_mask, fc, 0).w;
            if (mask_s < 0.5) {
                continue;
            }
            let p_s = textureLoad(gb_pos_rough, fc, 0).xyz;
            let n_s = normalize(textureLoad(gb_normal_metal, fc, 0).xyz);

            let spatial_w = select(0.5, 1.0, dx == 0 && dy == 0);
            let n_w = pow(max(dot(normal, n_s), 0.0), 8.0);
            let d_plane = abs(dot(p_s - world_pos, normal));
            let pos_w = exp(-d_plane * 6.0);
            let wt = spatial_w * n_w * pos_w;

            let val = textureLoad(shadows_ao_half_tex, hc, 0);
            acc = acc + val * wt;
            w_sum = w_sum + wt;
        }
    }

    if (w_sum < 1e-4) {
        return textureLoad(shadows_ao_half_tex, clamp(base_hc, vec2<i32>(0, 0), vec2<i32>(half_w - 1, half_h - 1)), 0);
    }
    return acc / w_sum;
}

fn shade_surface_linear(
    world_pos: vec3<f32>,
    normal: vec3<f32>,
    albedo: vec3<f32>,
    roughness: f32,
    metallic: f32,
    sss_weight: f32,
    emission: vec3<f32>,
    diff_gi: vec3<f32>,
    glossy_gi: vec3<f32>,
    demodulate: bool,
    shadows_ao: vec4<f32>,
) -> vec3<f32> {
    let v = normalize(scene.camera_pos_exposure.xyz - world_pos);
    let n_dot_v = max(dot(normal, v), 1e-4);

    let eff_albedo = select(vec3<f32>(0.65, 0.65, 0.65), albedo, demodulate);
    let f0 = mix(vec3<f32>(0.04), eff_albedo, metallic);
    let env_spec_brdf = env_brdf_approx(f0, roughness, n_dot_v);
    let kd_env = (vec3<f32>(1.0) - env_spec_brdf) * (1.0 - metallic);

    let ssao = shadows_ao.a;
    let rough_mix = clamp(roughness * roughness, 0.0, 1.0);
    let spec_env = mix(glossy_gi, diff_gi, rough_mix);
    let indirect = (kd_env * eff_albedo * diff_gi + env_spec_brdf * spec_env) * ssao;

    let light_count = u32(scene.bounds_min_lights.w);
    var direct = vec3<f32>(0.0);

    for (var li: u32 = 0u; li < light_count; li = li + 1u) {
        let lt = lights[li];
        let kind = u32(lt.pos_kind.w + 0.5);
        let is_sun = kind == 1u;
        var l_dir = vec3<f32>(0.0, 0.0, 1.0);
        var atten = 1.0;

        if (is_sun) {
            l_dir = normalize(-lt.dir_radius.xyz);
            atten = lt.color_power.w;
        } else {
            let to_l = lt.pos_kind.xyz - world_pos;
            let d2 = max(dot(to_l, to_l), 0.04);
            let dist = sqrt(d2);
            l_dir = to_l / dist;
            atten = lt.color_power.w / (4.0 * PI * d2);
            if (kind == 3u) {
                let cos_a = dot(-l_dir, normalize(lt.dir_radius.xyz));
                atten = atten * smoothstep(lt.spot_params.x, lt.spot_params.y, cos_a);
            }
        }

        let raw_ndotl = dot(normal, l_dir);
        let n_dot_l = max(raw_ndotl, 0.0);
        let wrap_ndotl = max((raw_ndotl + 0.45 * sss_weight) / (1.0 + 0.45 * sss_weight), 0.0);

        if ((n_dot_l > 0.001 || (sss_weight > 0.01 && wrap_ndotl > 0.001)) && atten > 1e-4) {
            var vis = 1.0;
            if (li == 0u) {
                vis = shadows_ao.x;
            } else if (li == 1u) {
                vis = shadows_ao.y;
            } else if (li == 2u) {
                vis = shadows_ao.z;
            }
            if (vis > 0.001) {
                let h = normalize(v + l_dir);
                let n_dot_h = max(dot(normal, h), 0.0);
                let h_dot_v = max(dot(h, v), 0.0);
                let ndf = distribution_ggx(n_dot_h, roughness);
                let geom = geometry_smith(n_dot_v, max(n_dot_l, 1e-4), roughness);
                let f = fresnel_schlick(h_dot_v, f0);
                let spec = (ndf * geom * f) / max(4.0 * n_dot_v * max(n_dot_l, 1e-4), 1e-4);
                let kd = (vec3<f32>(1.0) - f) * (1.0 - metallic);
                let rad = lt.color_power.rgb * atten * vis;

                var diffuse_term = (kd * eff_albedo / PI) * n_dot_l;
                if (sss_weight > 0.01) {
                    let sss_tint = vec3<f32>(1.0, 0.42, 0.28);
                    let scatter = max(wrap_ndotl - n_dot_l, 0.0) * sss_weight * 0.65;
                    diffuse_term = diffuse_term + (kd * eff_albedo / PI) * sss_tint * scatter;
                }
                direct = direct + (diffuse_term + spec * n_dot_l) * rad;
            }
        }
    }

    return emission + indirect + direct;
}

/// Context passed into dynamically compiled Blender/Game-Engine WGSL material graphs.
struct NarcShaderCtx {
    world_pos: vec3<f32>,
    local_pos: vec3<f32>,
    world_normal: vec3<f32>,
    geom_normal: vec3<f32>,
    view_dir: vec3<f32>,
    uv: vec2<f32>,
    vcolor: vec4<f32>,
    obj_color: vec4<f32>,
    diff_gi: vec3<f32>,
    glossy_gi: vec3<f32>,
    shadows_ao: vec4<f32>,
};

/// Evaluates Diffuse BSDF lighting (Direct Lights + Soft BVH Shadows + 3D FP16 Radiance Cascades GI)
/// for compiled Shader Nodes including Shader to RGB.
fn narc_eval_diffuse_lit(ctx: NarcShaderCtx, color: vec3<f32>, roughness: f32, normal_in: vec3<f32>) -> vec3<f32> {
    let n = normalize(select(ctx.world_normal, normal_in, length(normal_in) > 1e-4));
    let light_count = u32(scene.bounds_min_lights.w);
    var direct = vec3<f32>(0.0);

    for (var li: u32 = 0u; li < light_count; li = li + 1u) {
        let lt = lights[li];
        let kind = u32(lt.pos_kind.w + 0.5);
        var l_dir = vec3<f32>(0.0, 0.0, 1.0);
        var atten = 1.0;
        if (kind == 1u) {
            l_dir = normalize(-lt.dir_radius.xyz);
            atten = lt.color_power.w;
        } else {
            let to_l = lt.pos_kind.xyz - ctx.world_pos;
            let d2 = max(dot(to_l, to_l), 0.04);
            l_dir = to_l / sqrt(d2);
            atten = lt.color_power.w / (4.0 * PI * d2);
            if (kind == 3u) {
                let cos_a = dot(-l_dir, normalize(lt.dir_radius.xyz));
                atten = atten * smoothstep(lt.spot_params.x, lt.spot_params.y, cos_a);
            }
        }
        let n_dot_l = max(dot(n, l_dir), 0.0);
        if (n_dot_l > 0.001 && atten > 1e-4) {
            var vis = 1.0;
            if (li == 0u) {
                vis = ctx.shadows_ao.x;
            } else if (li == 1u) {
                vis = ctx.shadows_ao.y;
            } else if (li == 2u) {
                vis = ctx.shadows_ao.z;
            }
            direct = direct + (color / PI) * lt.color_power.rgb * atten * n_dot_l * vis;
        }
    }
    let indirect = color * ctx.diff_gi * ctx.shadows_ao.a * 0.12;
    return direct + indirect;
}

/// Evaluates Glossy BSDF lighting (GGX Direct Specular + Radiance Cascades Glossy GI)
/// for compiled Shader Nodes including Shader to RGB.
fn narc_eval_glossy_lit(ctx: NarcShaderCtx, color: vec3<f32>, roughness_in: f32, normal_in: vec3<f32>) -> vec3<f32> {
    let n = normalize(select(ctx.world_normal, normal_in, length(normal_in) > 1e-4));
    let rough = clamp(roughness_in, 0.04, 0.99);
    let n_dot_v = max(dot(n, ctx.view_dir), 1e-4);
    let light_count = u32(scene.bounds_min_lights.w);
    var direct = vec3<f32>(0.0);

    for (var li: u32 = 0u; li < light_count; li = li + 1u) {
        let lt = lights[li];
        let kind = u32(lt.pos_kind.w + 0.5);
        var l_dir = vec3<f32>(0.0, 0.0, 1.0);
        var atten = 1.0;
        if (kind == 1u) {
            l_dir = normalize(-lt.dir_radius.xyz);
            atten = lt.color_power.w;
        } else {
            let to_l = lt.pos_kind.xyz - ctx.world_pos;
            let d2 = max(dot(to_l, to_l), 0.04);
            l_dir = to_l / sqrt(d2);
            atten = lt.color_power.w / (4.0 * PI * d2);
            if (kind == 3u) {
                let cos_a = dot(-l_dir, normalize(lt.dir_radius.xyz));
                atten = atten * smoothstep(lt.spot_params.x, lt.spot_params.y, cos_a);
            }
        }
        let n_dot_l = max(dot(n, l_dir), 0.0);
        if (n_dot_l > 0.001 && atten > 1e-4) {
            var vis = 1.0;
            if (li == 0u) {
                vis = ctx.shadows_ao.x;
            } else if (li == 1u) {
                vis = ctx.shadows_ao.y;
            } else if (li == 2u) {
                vis = ctx.shadows_ao.z;
            }
            let h = normalize(ctx.view_dir + l_dir);
            let n_dot_h = max(dot(n, h), 0.0);
            let h_dot_v = max(dot(h, ctx.view_dir), 0.0);
            let ndf = distribution_ggx(n_dot_h, rough);
            let geom = geometry_smith(n_dot_v, n_dot_l, rough);
            let f = fresnel_schlick(h_dot_v, color);
            let spec = (ndf * geom * f) / max(4.0 * n_dot_v * n_dot_l, 1e-4);
            direct = direct + spec * n_dot_l * lt.color_power.rgb * atten * vis;
        }
    }
    let env_spec = env_brdf_approx(color, rough, n_dot_v) * mix(ctx.glossy_gi, ctx.diff_gi, rough * rough) * ctx.shadows_ao.a * 0.45;
    return direct + env_spec;
}

fn narc_eval_principled_lit(
    ctx: NarcShaderCtx,
    base_color: vec3<f32>,
    metallic: f32,
    roughness: f32,
    normal_in: vec3<f32>,
    emission: vec3<f32>,
    sss: f32,
) -> vec3<f32> {
    let n = normalize(select(ctx.world_normal, normal_in, length(normal_in) > 1e-4));
    return shade_surface_linear(
        ctx.world_pos,
        n,
        clamp(base_color, vec3<f32>(0.01), vec3<f32>(0.99)),
        clamp(roughness, 0.04, 0.99),
        clamp(metallic, 0.0, 1.0),
        clamp(sss, 0.0, 1.0),
        max(emission, vec3<f32>(0.0)),
        ctx.diff_gi,
        ctx.glossy_gi,
        scene.flags.y != 0u,
        ctx.shadows_ao,
    );
}

// @NARC_CUSTOM_MATERIALS_BEGIN
fn narc_eval_custom_material(mat_id: u32, ctx: NarcShaderCtx) -> vec4<f32> {
    return vec4<f32>(0.0, 0.0, 0.0, 0.0);
}
// @NARC_CUSTOM_MATERIALS_END

struct CompositeOut {
    @location(0) color_srgb: vec4<f32>,
    @location(1) accum_linear: vec4<f32>,
};

@fragment
fn fs_main(in: VsOut) -> CompositeOut {
    let coord = vec2<i32>(i32(in.clip_pos.x), i32(in.clip_pos.y));
    let emis_mask = textureLoad(gb_emission_mask, coord, 0);
    let render_mode = scene.flags.x;
    let split_enabled = scene.flags.w != 0u;
    let accum_count = scene.flags2.x;
    let exposure = scene.camera_pos_exposure.w;

    var linear_now = vec3<f32>(0.0);
    var is_heatmap = false;
    var has_surface = false;
    var surface_world_pos = vec3<f32>(0.0);

    if (emis_mask.w < 0.5) {
        if (render_mode == 3u && !split_enabled) {
            is_heatmap = true;
            linear_now = vec3<f32>(0.02, 0.02, 0.10);
        } else {
            let p_near = scene.inv_view_proj * vec4<f32>(in.ndc_xy, 0.0, 1.0);
            let p_far = scene.inv_view_proj * vec4<f32>(in.ndc_xy, 1.0, 1.0);
            let rd = normalize(p_far.xyz / p_far.w - p_near.xyz / p_near.w);
            linear_now = eval_sky(rd);
        }
    } else {
        has_surface = true;
        let pos_r = textureLoad(gb_pos_rough, coord, 0);
        let n_m = textureLoad(gb_normal_metal, coord, 0);
        let alb_sss = textureLoad(gb_albedo_sss, coord, 0);
        let local_mat = textureLoad(gb_local_mat, coord, 0);
        let uv_depth = textureLoad(gb_uv_depth, coord, 0);
        let diff_gi = textureLoad(active_diff_gi, coord, 0).rgb;
        let glossy_gi = textureLoad(active_glossy_gi, coord, 0).rgb;
        let demodulate = scene.flags.y != 0u;

        let world_pos = pos_r.xyz;
        surface_world_pos = world_pos;
        let normal = normalize(n_m.xyz);
        let shadows_ao = sample_bilateral_shadows_ao(coord, world_pos, normal);
        let mat_id = bitcast<u32>(local_mat.w);

        var ctx: NarcShaderCtx;
        ctx.world_pos = world_pos;
        ctx.local_pos = local_mat.xyz;
        ctx.world_normal = normal;
        ctx.geom_normal = normal;
        ctx.view_dir = normalize(scene.camera_pos_exposure.xyz - world_pos);
        ctx.uv = uv_depth.xy;
        ctx.vcolor = vec4<f32>(alb_sss.rgb, 1.0);
        ctx.obj_color = vec4<f32>(1.0, 1.0, 1.0, 1.0);
        ctx.diff_gi = diff_gi;
        ctx.glossy_gi = glossy_gi;
        ctx.shadows_ao = shadows_ao;

        if (render_mode == 2u && !split_enabled) {
            linear_now = diff_gi * shadows_ao.a;
        } else if (split_enabled) {
            let split_px = scene.sky_zenith.w * f32(scene.dims.x);
            if (abs(in.clip_pos.x - split_px) < 1.5) {
                var div_out: CompositeOut;
                div_out.color_srgb = vec4<f32>(0.95, 0.96, 1.0, 1.0);
                div_out.accum_linear = vec4<f32>(1.0);
                return div_out;
            }
            let use_ref = in.clip_pos.x < split_px;
            let d_gi = select(diff_gi, textureLoad(ref_diff_gi, coord, 0).rgb, use_ref);
            let g_gi = select(glossy_gi, textureLoad(ref_glossy_gi, coord, 0).rgb, use_ref);
            ctx.diff_gi = d_gi;
            ctx.glossy_gi = g_gi;
            let custom_res = narc_eval_custom_material(mat_id, ctx);
            if (custom_res.w > 0.5) {
                linear_now = custom_res.rgb;
            } else {
                linear_now = shade_surface_linear(
                    world_pos, normal, alb_sss.rgb, pos_r.w, n_m.w, alb_sss.a,
                    emis_mask.rgb, d_gi, g_gi, demodulate, shadows_ao
                );
            }
        } else if (render_mode == 3u) {
            is_heatmap = true;
            let active_lin = shade_surface_linear(
                world_pos, normal, alb_sss.rgb, pos_r.w, n_m.w, alb_sss.a,
                emis_mask.rgb, diff_gi, glossy_gi, demodulate, shadows_ao
            );
            let ref_lin = shade_surface_linear(
                world_pos, normal, alb_sss.rgb, pos_r.w, n_m.w, alb_sss.a,
                emis_mask.rgb,
                textureLoad(ref_diff_gi, coord, 0).rgb,
                textureLoad(ref_glossy_gi, coord, 0).rgb,
                demodulate, shadows_ao
            );
            let err = length(tonemap_agx(ref_lin * exposure) - tonemap_agx(active_lin * exposure)) * scene.params.x;
            linear_now = inferno_ramp(err);
        } else {
            let custom_res = narc_eval_custom_material(mat_id, ctx);
            if (custom_res.w > 0.5) {
                linear_now = custom_res.rgb;
            } else {
                linear_now = shade_surface_linear(
                    world_pos, normal, alb_sss.rgb, pos_r.w, n_m.w, alb_sss.a,
                    emis_mask.rgb, diff_gi, glossy_gi, demodulate, shadows_ao
                );
            }
        }
    }

    // Temporal accumulation: progressive TAA when still, motion-vector reprojection when moving
    var accum = linear_now;
    if (!is_heatmap && accum_count > 1u) {
        let prev = textureLoad(prev_accum_tex, coord, 0).rgb;
        let alpha = 1.0 / f32(accum_count);
        accum = mix(prev, linear_now, alpha);
    } else if (!is_heatmap && accum_count == 0u && has_surface) {
        // Motion-vector reprojection mode (accum_count == 0 signals active camera orbit with valid prev_view_proj)
        let prev_clip = scene.prev_view_proj * vec4<f32>(surface_world_pos, 1.0);
        if (prev_clip.w > 1e-4) {
            let prev_ndc = prev_clip.xy / prev_clip.w;
            let prev_uv = vec2<f32>(prev_ndc.x * 0.5 + 0.5, 0.5 - prev_ndc.y * 0.5);
            if (prev_uv.x > 0.002 && prev_uv.x < 0.998 && prev_uv.y > 0.002 && prev_uv.y < 0.998) {
                let pc = vec2<i32>(
                    clamp(i32(prev_uv.x * f32(scene.dims.x)), 0, i32(scene.dims.x) - 1),
                    clamp(i32(prev_uv.y * f32(scene.dims.y)), 0, i32(scene.dims.y) - 1),
                );
                let prev_col = textureLoad(prev_accum_tex, pc, 0).rgb;
                // Soft luma-gated clamping to suppress ghosting while smoothing shadows/AO during orbit
                let diff_l = length(prev_col - linear_now);
                let max_d = max(length(linear_now) * 0.35, 0.08);
                let w_reproj = clamp(1.0 - diff_l / max(max_d, 1e-4), 0.0, 0.72);
                accum = mix(linear_now, prev_col, w_reproj);
            }
        }
    }

    var out: CompositeOut;
    out.accum_linear = vec4<f32>(accum, 1.0);
    if (is_heatmap) {
        out.color_srgb = vec4<f32>(accum, 1.0);
    } else {
        out.color_srgb = vec4<f32>(tonemap_agx(accum * exposure), 1.0);
    }
    return out;
}
