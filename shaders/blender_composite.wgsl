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
};

struct BlenderLight {
    pos_kind: vec4<f32>,
    dir_radius: vec4<f32>,
    color_power: vec4<f32>,
    spot_params: vec4<f32>,
};

struct BvhNode {
    aabb_min: vec3<f32>,
    left_or_first: u32,
    aabb_max: vec3<f32>,
    tri_count: u32,
};

struct BvhTri {
    v0_pad: vec4<f32>,
    e1_pad: vec4<f32>,
    e2_pad: vec4<f32>,
    albedo_rough: vec4<f32>,
    emissive_metal: vec4<f32>,
};

@group(0) @binding(0) var<uniform> scene: BlenderSceneUniforms;
@group(0) @binding(1) var<storage, read> bvh_nodes: array<BvhNode>;
@group(0) @binding(2) var<storage, read> bvh_tris: array<BvhTri>;
@group(0) @binding(3) var<storage, read> lights: array<BlenderLight>;
@group(0) @binding(4) var gb_pos_rough: texture_2d<f32>;
@group(0) @binding(5) var gb_normal_metal: texture_2d<f32>;
@group(0) @binding(6) var gb_albedo_sss: texture_2d<f32>;
@group(0) @binding(7) var gb_emission_mask: texture_2d<f32>;
@group(0) @binding(8) var active_diff_gi: texture_2d<f32>;
@group(0) @binding(9) var active_glossy_gi: texture_2d<f32>;
@group(0) @binding(10) var ref_diff_gi: texture_2d<f32>;
@group(0) @binding(11) var ref_glossy_gi: texture_2d<f32>;
@group(0) @binding(12) var env_hdri_tex: texture_2d<f32>;
@group(0) @binding(13) var env_sampler: sampler;
@group(0) @binding(14) var prev_accum_tex: texture_2d<f32>;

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

fn interleaved_noise(pos: vec2<f32>, frame_idx: f32) -> f32 {
    let p = pos + vec2<f32>(frame_idx * 5.588238, frame_idx * 3.141592);
    return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}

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

/// AgX-inspired neutral filmic tonemapping with clean highlight desaturation.
fn tonemap_agx(color_in: vec3<f32>) -> vec3<f32> {
    let x = max(color_in, vec3<f32>(0.0));
    let m1 = mat3x3<f32>(
        vec3<f32>(0.84247906, 0.04232824, 0.04237565),
        vec3<f32>(0.07843360, 0.87846864, 0.07843360),
        vec3<f32>(0.07922375, 0.07916613, 0.87914297),
    );
    let m2 = mat3x3<f32>(
        vec3<f32>(1.19687900, -0.05289685, -0.05297163),
        vec3<f32>(-0.09802088, 1.15190313, -0.09804345),
        vec3<f32>(-0.09902975, -0.09896118, 1.15107367),
    );
    let inset = m1 * x;
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    let curved = clamp((inset * (a * inset + b)) / (inset * (c * inset + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
    return clamp(m2 * curved, vec3<f32>(0.0), vec3<f32>(1.0));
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

fn intersect_aabb(ro: vec3<f32>, inv_rd: vec3<f32>, bmin: vec3<f32>, bmax: vec3<f32>, t_max: f32) -> f32 {
    let t0 = (bmin - ro) * inv_rd;
    let t1 = (bmax - ro) * inv_rd;
    let tmin = min(t0, t1);
    let tmax = max(t0, t1);
    let enter = max(max(tmin.x, tmin.y), max(tmin.z, 0.0005));
    let exit_t = min(min(tmax.x, tmax.y), min(tmax.z, t_max));
    return select(1e30, enter, exit_t >= enter);
}

fn trace_bvh_shadow_ray(ro: vec3<f32>, rd: vec3<f32>, max_dist: f32) -> f32 {
    let node_count = scene.dims.z;
    if (node_count == 0u) {
        return 1.0;
    }
    let safe_rd = vec3<f32>(
        select(rd.x, 1e-6, abs(rd.x) < 1e-6),
        select(rd.y, 1e-6, abs(rd.y) < 1e-6),
        select(rd.z, 1e-6, abs(rd.z) < 1e-6)
    );
    let inv_rd = vec3<f32>(1.0) / safe_rd;

    var stack: array<u32, 32>;
    var sp: i32 = 0;
    stack[0] = 0u;
    sp = 1;

    while (sp > 0) {
        sp = sp - 1;
        let idx = stack[sp];
        if (idx >= node_count) {
            continue;
        }
        let node = bvh_nodes[idx];
        if (intersect_aabb(ro, inv_rd, node.aabb_min, node.aabb_max, max_dist) >= max_dist) {
            continue;
        }
        if (node.tri_count > 0u) {
            for (var i: u32 = 0u; i < node.tri_count; i = i + 1u) {
                let tri = bvh_tris[node.left_or_first + i];
                let e1 = tri.e1_pad.xyz;
                let e2 = tri.e2_pad.xyz;
                let h = cross(rd, e2);
                let a = dot(e1, h);
                if (abs(a) < 1e-7) {
                    continue;
                }
                let f = 1.0 / a;
                let s = ro - tri.v0_pad.xyz;
                let u = f * dot(s, h);
                if (u < 0.0 || u > 1.0) {
                    continue;
                }
                let q = cross(s, e1);
                let v = f * dot(rd, q);
                if (v < 0.0 || u + v > 1.0) {
                    continue;
                }
                let t = f * dot(e2, q);
                if (t > 0.005 && t < max_dist) {
                    return 0.0;
                }
            }
        } else if (sp + 2 <= 32) {
            let left = node.left_or_first;
            stack[sp] = left + 1u;
            sp = sp + 1;
            stack[sp] = left;
            sp = sp + 1;
        }
    }
    return 1.0;
}

/// Multi-ray disc-jittered BVH soft shadow for physically plausible area/point/sun penumbras.
fn eval_soft_shadow(
    ro: vec3<f32>,
    l_dir: vec3<f32>,
    dist: f32,
    light_radius: f32,
    is_sun: bool,
    px_coord: vec2<f32>,
) -> f32 {
    if (scene.flags.z == 0u || scene.dims.z == 0u) {
        return 1.0;
    }
    let samples = clamp(scene.flags2.w, 1u, 4u);
    let ang_radius = select(clamp(light_radius / max(dist, 0.2), 0.003, 0.14), clamp(light_radius * 0.04, 0.005, 0.06), is_sun);
    if (samples <= 1u) {
        if (ang_radius < 0.002) {
            return trace_bvh_shadow_ray(ro, l_dir, max(dist - 0.04, 0.01));
        }
        let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(l_dir.z) < 0.92);
        let t = normalize(cross(up, l_dir));
        let b = cross(l_dir, t);
        let a = interleaved_noise(px_coord, scene.params.y) * TAU;
        let r = sqrt(interleaved_noise(px_coord + vec2<f32>(17.0, 31.0), scene.params.y)) * ang_radius;
        let jitter_dir = normalize(l_dir + (t * cos(a) + b * sin(a)) * r);
        return trace_bvh_shadow_ray(ro, jitter_dir, max(dist - 0.04, 0.01));
    }

    let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(l_dir.z) < 0.92);
    let t = normalize(cross(up, l_dir));
    let b = cross(l_dir, t);
    let base_angle = interleaved_noise(px_coord, scene.params.y) * TAU;

    var vis = 0.0;
    for (var s: u32 = 0u; s < samples; s = s + 1u) {
        let a = base_angle + (f32(s) + 0.5) * (TAU / f32(samples));
        let r = sqrt((f32(s) + 0.5) / f32(samples)) * ang_radius;
        let jitter_dir = normalize(l_dir + (t * cos(a) + b * sin(a)) * r);
        vis = vis + trace_bvh_shadow_ray(ro, jitter_dir, max(dist - 0.04, 0.01));
    }
    return vis / f32(samples);
}

/// Screen-space GTAO-style contact ambient occlusion for sub-probe geometric crevices.
fn eval_screen_space_ao(coord: vec2<i32>, world_pos: vec3<f32>, normal: vec3<f32>) -> f32 {
    if (scene.flags2.z == 0u) {
        return 1.0;
    }
    let w = i32(scene.dims.x);
    let h = i32(scene.dims.y);
    let ao_radius = scene.post_params.z;
    let ao_strength = scene.post_params.w;
    let angle0 = interleaved_noise(vec2<f32>(coord), scene.params.y) * TAU;

    var occ = 0.0;
    let dirs = 4u;
    let max_px_radius = 16.0;
    for (var i: u32 = 0u; i < dirs; i = i + 1u) {
        let a = angle0 + f32(i) * (TAU / f32(dirs));
        let dir2 = vec2<f32>(cos(a), sin(a));
        for (var step: u32 = 1u; step <= 2u; step = step + 1u) {
            let rad_px = (f32(step) / 2.0) * max_px_radius;
            let sc = coord + vec2<i32>(i32(dir2.x * rad_px), i32(dir2.y * rad_px));
            if (sc.x < 0 || sc.x >= w || sc.y < 0 || sc.y >= h) {
                continue;
            }
            let mask_s = textureLoad(gb_emission_mask, sc, 0).w;
            if (mask_s < 0.5) {
                continue;
            }
            let p_s = textureLoad(gb_pos_rough, sc, 0).xyz;
            let diff = p_s - world_pos;
            let dist = length(diff);
            if (dist > 0.008 && dist < ao_radius) {
                let cos_h = dot(diff / dist, normal);
                let falloff = 1.0 - (dist / ao_radius);
                occ = occ + max(cos_h - 0.12, 0.0) * falloff * falloff;
            }
        }
    }
    let ao = 1.0 - clamp((occ / f32(dirs * 2u)) * ao_strength * 2.4, 0.0, 0.85);
    return ao;
}

fn shade_surface_linear(
    coord: vec2<i32>,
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
    ssao: f32,
) -> vec3<f32> {
    let v = normalize(scene.camera_pos_exposure.xyz - world_pos);
    let n_dot_v = max(dot(normal, v), 1e-4);

    let eff_albedo = select(vec3<f32>(0.65, 0.65, 0.65), albedo, demodulate);
    let f0 = mix(vec3<f32>(0.04), eff_albedo, metallic);
    let f_env = fresnel_schlick(n_dot_v, f0);
    let kd_env = (vec3<f32>(1.0) - f_env) * (1.0 - metallic);

    // Demodulated indirect GI + glossy cascade reflection + contact SSAO
    let rough_mix = clamp(roughness * roughness, 0.0, 1.0);
    let spec_env = mix(glossy_gi, diff_gi, rough_mix);
    let indirect = (kd_env * eff_albedo * diff_gi + f_env * spec_env * (1.0 - 0.45 * roughness)) * ssao;

    // Dynamic Control Variate direct pass with multi-ray soft BVH shadows + SSS wrap
    let light_count = u32(scene.bounds_min_lights.w);
    let shadow_ro = world_pos + normal * 0.018;
    var direct = vec3<f32>(0.0);

    for (var li: u32 = 0u; li < light_count; li = li + 1u) {
        let lt = lights[li];
        let kind = u32(lt.pos_kind.w + 0.5);
        let is_sun = kind == 1u;
        var l_dir = vec3<f32>(0.0, 0.0, 1.0);
        var dist = 100.0;
        var atten = 1.0;

        if (is_sun) {
            l_dir = normalize(-lt.dir_radius.xyz);
            dist = 200.0;
            atten = lt.color_power.w;
        } else {
            let to_l = lt.pos_kind.xyz - world_pos;
            let d2 = max(dot(to_l, to_l), 0.04);
            dist = sqrt(d2);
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
            let vis = eval_soft_shadow(shadow_ro, l_dir, dist, lt.dir_radius.w, is_sun, vec2<f32>(coord));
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
        let pos_r = textureLoad(gb_pos_rough, coord, 0);
        let n_m = textureLoad(gb_normal_metal, coord, 0);
        let alb_sss = textureLoad(gb_albedo_sss, coord, 0);
        let diff_gi = textureLoad(active_diff_gi, coord, 0).rgb;
        let glossy_gi = textureLoad(active_glossy_gi, coord, 0).rgb;
        let demodulate = scene.flags.y != 0u;

        let world_pos = pos_r.xyz;
        let normal = normalize(n_m.xyz);
        let ssao = eval_screen_space_ao(coord, world_pos, normal);

        if (render_mode == 2u && !split_enabled) {
            linear_now = diff_gi * ssao;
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
            linear_now = shade_surface_linear(
                coord, world_pos, normal, alb_sss.rgb, pos_r.w, n_m.w, alb_sss.a,
                emis_mask.rgb, d_gi, g_gi, demodulate, ssao
            );
        } else if (render_mode == 3u) {
            is_heatmap = true;
            let active_lin = shade_surface_linear(
                coord, world_pos, normal, alb_sss.rgb, pos_r.w, n_m.w, alb_sss.a,
                emis_mask.rgb, diff_gi, glossy_gi, demodulate, ssao
            );
            let ref_lin = shade_surface_linear(
                coord, world_pos, normal, alb_sss.rgb, pos_r.w, n_m.w, alb_sss.a,
                emis_mask.rgb,
                textureLoad(ref_diff_gi, coord, 0).rgb,
                textureLoad(ref_glossy_gi, coord, 0).rgb,
                demodulate, ssao
            );
            let err = length(tonemap_agx(ref_lin * exposure) - tonemap_agx(active_lin * exposure)) * scene.params.x;
            linear_now = inferno_ramp(err);
        } else {
            linear_now = shade_surface_linear(
                coord, world_pos, normal, alb_sss.rgb, pos_r.w, n_m.w, alb_sss.a,
                emis_mask.rgb, diff_gi, glossy_gi, demodulate, ssao
            );
        }
    }

    var accum = linear_now;
    if (accum_count > 1u && !is_heatmap) {
        let prev = textureLoad(prev_accum_tex, coord, 0).rgb;
        let alpha = 1.0 / f32(accum_count);
        accum = mix(prev, linear_now, alpha);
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
