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
@group(0) @binding(6) var gb_emission_mask: texture_2d<f32>;
@group(0) @binding(7) var out_shadows_ao: texture_storage_2d<rgba16float, write>;

const TAU: f32 = 6.28318530718;

fn bayer_noise(coord: vec2<u32>, frame_idx: u32) -> f32 {
    // Coherent 4x4 Bayer + temporal golden-ratio rotation minimizes SIMD BVH divergence
    let x = coord.x & 3u;
    let y = coord.y & 3u;
    var bayer = array<f32, 16>(
         0.0,  8.0,  2.0, 10.0,
        12.0,  4.0, 14.0,  6.0,
         3.0, 11.0,  1.0,  9.0,
        15.0,  7.0, 13.0,  5.0,
    );
    return fract(bayer[y * 4u + x] / 16.0 + f32(frame_idx) * 0.61803398875);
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

fn eval_light_shadow(
    li: u32,
    world_pos: vec3<f32>,
    normal: vec3<f32>,
    gid: vec2<u32>,
) -> f32 {
    let light_count = u32(scene.bounds_min_lights.w);
    if (scene.flags.z == 0u || li >= light_count || scene.dims.z == 0u) {
        return 1.0;
    }

    let lt = lights[li];
    let kind = u32(lt.pos_kind.w + 0.5);
    let is_sun = kind == 1u;
    var l_dir = vec3<f32>(0.0, 0.0, 1.0);
    var dist = 100.0;

    if (is_sun) {
        l_dir = normalize(-lt.dir_radius.xyz);
        dist = 200.0;
    } else {
        let to_l = lt.pos_kind.xyz - world_pos;
        let d2 = max(dot(to_l, to_l), 0.04);
        dist = sqrt(d2);
        l_dir = to_l / dist;
    }

    // Back-facing surfaces relative to light need no shadow ray
    if (dot(normal, l_dir) <= -0.15) {
        return 0.0;
    }

    let ro = world_pos + normal * 0.02;
    let samples = clamp(scene.flags2.w, 1u, 4u);
    let ang_radius = select(
        clamp(lt.dir_radius.w / max(dist, 0.25), 0.003, 0.14),
        clamp(lt.dir_radius.w * 0.04, 0.005, 0.06),
        is_sun
    );

    let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(l_dir.z) < 0.92);
    let t = normalize(cross(up, l_dir));
    let b = cross(l_dir, t);
    let frame_u = u32(scene.params.y);
    let base_n = bayer_noise(gid, frame_u + li * 7u);

    var vis = 0.0;
    for (var s: u32 = 0u; s < samples; s = s + 1u) {
        let a = (base_n + f32(s) / f32(samples)) * TAU;
        let r = sqrt(fract(base_n * 1.73205 + (f32(s) + 0.5) / f32(samples))) * ang_radius;
        let jitter_dir = normalize(l_dir + (t * cos(a) + b * sin(a)) * r);
        vis = vis + trace_bvh_shadow_ray(ro, jitter_dir, max(dist - 0.04, 0.01));
    }
    return vis / f32(samples);
}

fn eval_half_res_gtao(full_coord: vec2<i32>, world_pos: vec3<f32>, normal: vec3<f32>, gid: vec2<u32>) -> f32 {
    if (scene.flags2.z == 0u) {
        return 1.0;
    }
    let w = i32(scene.dims.x);
    let h = i32(scene.dims.y);
    let ao_radius = scene.post_params.z;
    let ao_strength = scene.post_params.w;
    let angle0 = bayer_noise(gid, u32(scene.params.y)) * TAU;

    var occ = 0.0;
    let dirs = 4u;
    let max_px_radius = 18.0;
    for (var i: u32 = 0u; i < dirs; i = i + 1u) {
        let a = angle0 + f32(i) * (TAU / f32(dirs));
        let dir2 = vec2<f32>(cos(a), sin(a));
        for (var step: u32 = 1u; step <= 2u; step = step + 1u) {
            let rad_px = (f32(step) / 2.0) * max_px_radius;
            let sc = full_coord + vec2<i32>(i32(dir2.x * rad_px), i32(dir2.y * rad_px));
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
    return 1.0 - clamp((occ / f32(dirs * 2u)) * ao_strength * 2.5, 0.0, 0.85);
}

@compute @workgroup_size(8, 8, 1)
fn cs_shadows_ao(@builtin(global_invocation_id) gid: vec3<u32>) {
    let half_w = (scene.dims.x + 1u) / 2u;
    let half_h = (scene.dims.y + 1u) / 2u;
    if (gid.x >= half_w || gid.y >= half_h) {
        return;
    }

    let full_coord = vec2<i32>(
        min(i32(gid.x * 2u), i32(scene.dims.x) - 1),
        min(i32(gid.y * 2u), i32(scene.dims.y) - 1)
    );

    let mask = textureLoad(gb_emission_mask, full_coord, 0).w;
    if (mask < 0.5) {
        textureStore(out_shadows_ao, vec2<i32>(gid.xy), vec4<f32>(1.0, 1.0, 1.0, 1.0));
        return;
    }

    let world_pos = textureLoad(gb_pos_rough, full_coord, 0).xyz;
    let normal = normalize(textureLoad(gb_normal_metal, full_coord, 0).xyz);

    let s0 = eval_light_shadow(0u, world_pos, normal, gid.xy);
    let s1 = eval_light_shadow(1u, world_pos, normal, gid.xy);
    let s2 = eval_light_shadow(2u, world_pos, normal, gid.xy);
    let ao = eval_half_res_gtao(full_coord, world_pos, normal, gid.xy);

    textureStore(out_shadows_ao, vec2<i32>(gid.xy), vec4<f32>(s0, s1, s2, ao));
}
