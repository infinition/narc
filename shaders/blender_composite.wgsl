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
    c0_dims: vec4<u32>,
    c1_dims: vec4<u32>,
    c2_dims: vec4<u32>,
    params: vec4<f32>,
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
@group(0) @binding(6) var gb_albedo_mask: texture_2d<f32>;
@group(0) @binding(7) var gb_emission_ao: texture_2d<f32>;
@group(0) @binding(8) var active_diff_gi: texture_2d<f32>;
@group(0) @binding(9) var active_glossy_gi: texture_2d<f32>;
@group(0) @binding(10) var ref_diff_gi: texture_2d<f32>;
@group(0) @binding(11) var ref_glossy_gi: texture_2d<f32>;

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

fn eval_sky(rd: vec3<f32>) -> vec3<f32> {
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

fn aces_tonemap(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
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

fn trace_bvh_shadow(ro: vec3<f32>, rd: vec3<f32>, max_dist: f32) -> f32 {
    if (scene.flags.z == 0u || scene.dims.z == 0u) {
        return 1.0;
    }
    let node_count = scene.dims.z;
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
                if (t > 0.004 && t < max_dist) {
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

fn shade_surface(
    world_pos: vec3<f32>,
    normal: vec3<f32>,
    albedo: vec3<f32>,
    roughness: f32,
    metallic: f32,
    emission: vec3<f32>,
    diff_gi: vec3<f32>,
    glossy_gi: vec3<f32>,
    demodulate: bool,
) -> vec3<f32> {
    let v = normalize(scene.camera_pos_exposure.xyz - world_pos);
    let n_dot_v = max(dot(normal, v), 1e-4);

    let eff_albedo = select(vec3<f32>(0.65, 0.65, 0.65), albedo, demodulate);
    let f0 = mix(vec3<f32>(0.04), eff_albedo, metallic);
    let f_env = fresnel_schlick(n_dot_v, f0);
    let kd_env = (vec3<f32>(1.0) - f_env) * (1.0 - metallic);

    // Demodulated indirect GI + glossy cascade reflection
    let rough_mix = clamp(roughness * roughness, 0.0, 1.0);
    let spec_env = mix(glossy_gi, diff_gi, rough_mix);
    let indirect = kd_env * eff_albedo * diff_gi + f_env * spec_env * (1.0 - 0.55 * roughness);

    // Dynamic Control Variate direct pass over all Blender lights with live BVH shadows
    let light_count = u32(scene.bounds_min_lights.w);
    let shadow_ro = world_pos + normal * 0.015;
    var direct = vec3<f32>(0.0);

    for (var li: u32 = 0u; li < light_count; li = li + 1u) {
        let lt = lights[li];
        let kind = u32(lt.pos_kind.w + 0.5);
        var l_dir = vec3<f32>(0.0, 0.0, 1.0);
        var dist = 100.0;
        var atten = 1.0;

        if (kind == 1u) {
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

        let n_dot_l = max(dot(normal, l_dir), 0.0);
        if (n_dot_l > 0.001 && atten > 1e-4) {
            let vis = trace_bvh_shadow(shadow_ro, l_dir, max(dist - 0.04, 0.01));
            if (vis > 0.001) {
                let h = normalize(v + l_dir);
                let n_dot_h = max(dot(normal, h), 0.0);
                let h_dot_v = max(dot(h, v), 0.0);
                let ndf = distribution_ggx(n_dot_h, roughness);
                let geom = geometry_smith(n_dot_v, n_dot_l, roughness);
                let f = fresnel_schlick(h_dot_v, f0);
                let spec = (ndf * geom * f) / max(4.0 * n_dot_v * n_dot_l, 1e-4);
                let kd = (vec3<f32>(1.0) - f) * (1.0 - metallic);
                let rad = lt.color_power.rgb * atten * vis;
                direct = direct + ((kd * eff_albedo / PI) + spec) * rad * n_dot_l;
            }
        }
    }

    let exposure = scene.camera_pos_exposure.w;
    return aces_tonemap((emission + indirect + direct) * exposure);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let coord = vec2<i32>(i32(in.clip_pos.x), i32(in.clip_pos.y));
    let alb_mask = textureLoad(gb_albedo_mask, coord, 0);
    let render_mode = scene.flags.x;
    let split_enabled = scene.flags.w != 0u;

    if (alb_mask.w < 0.5) {
        if (render_mode == 3u && !split_enabled) {
            return vec4<f32>(0.02, 0.02, 0.10, 1.0);
        }
        // Reconstruct world sky ray from inv_view_proj
        let p_near = scene.inv_view_proj * vec4<f32>(in.ndc_xy, 0.0, 1.0);
        let p_far = scene.inv_view_proj * vec4<f32>(in.ndc_xy, 1.0, 1.0);
        let rd = normalize(p_far.xyz / p_far.w - p_near.xyz / p_near.w);
        let sky = aces_tonemap(eval_sky(rd) * scene.camera_pos_exposure.w);
        return vec4<f32>(sky, 1.0);
    }

    let pos_r = textureLoad(gb_pos_rough, coord, 0);
    let n_m = textureLoad(gb_normal_metal, coord, 0);
    let emis_ao = textureLoad(gb_emission_ao, coord, 0);
    let diff_gi = textureLoad(active_diff_gi, coord, 0).rgb;
    let glossy_gi = textureLoad(active_glossy_gi, coord, 0).rgb;
    let demodulate = scene.flags.y != 0u;

    // Mode 2: Raw GI Irradiance Cache visualization
    if (render_mode == 2u && !split_enabled) {
        return vec4<f32>(aces_tonemap(diff_gi * scene.camera_pos_exposure.w), 1.0);
    }

    if (split_enabled) {
        let split_px = scene.sky_zenith.w * f32(scene.dims.x);
        if (abs(in.clip_pos.x - split_px) < 1.5) {
            return vec4<f32>(0.95, 0.96, 1.0, 1.0);
        }
        let use_ref = in.clip_pos.x < split_px;
        let d_gi = select(diff_gi, textureLoad(ref_diff_gi, coord, 0).rgb, use_ref);
        let g_gi = select(glossy_gi, textureLoad(ref_glossy_gi, coord, 0).rgb, use_ref);
        let col = shade_surface(
            pos_r.xyz, normalize(n_m.xyz), alb_mask.rgb, pos_r.w, n_m.w, emis_ao.rgb,
            d_gi, g_gi, demodulate
        );
        return vec4<f32>(col, 1.0);
    }

    let active_col = shade_surface(
        pos_r.xyz, normalize(n_m.xyz), alb_mask.rgb, pos_r.w, n_m.w, emis_ao.rgb,
        diff_gi, glossy_gi, demodulate
    );

    if (render_mode == 3u) {
        let r_diff = textureLoad(ref_diff_gi, coord, 0).rgb;
        let r_gloss = textureLoad(ref_glossy_gi, coord, 0).rgb;
        let ref_col = shade_surface(
            pos_r.xyz, normalize(n_m.xyz), alb_mask.rgb, pos_r.w, n_m.w, emis_ao.rgb,
            r_diff, r_gloss, demodulate
        );
        let err = length(ref_col - active_col) * scene.params.x;
        return vec4<f32>(inferno_ramp(err), 1.0);
    }

    return vec4<f32>(active_col, 1.0);
}
