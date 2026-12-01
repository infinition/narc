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
@group(0) @binding(4) var base_c0_tex: texture_3d<f32>;
@group(0) @binding(5) var base_c1_tex: texture_3d<f32>;
@group(0) @binding(6) var env_hdri_tex: texture_2d<f32>;
@group(0) @binding(7) var cache_sampler: sampler;
@group(0) @binding(8) var out_cascade: texture_storage_3d<rgba16float, write>;

const PI: f32 = 3.14159265359;
const TAU: f32 = 6.28318530718;

fn hash_u32(x_in: u32) -> u32 {
    var x = x_in;
    x = x ^ (x >> 16u);
    x = x * 0x7FEB352Du;
    x = x ^ (x >> 15u);
    x = x * 0x846CA68Bu;
    x = x ^ (x >> 16u);
    return x;
}

fn rand01(seed: u32) -> f32 {
    return f32(hash_u32(seed) & 0x00FFFFFFu) / 16777216.0;
}

fn oct_decode(uv: vec2<f32>) -> vec3<f32> {
    let f = uv * 2.0 - vec2<f32>(1.0);
    var n = vec3<f32>(f.x, f.y, 1.0 - abs(f.x) - abs(f.y));
    let t = max(-n.z, 0.0);
    n.x = n.x + select(t, -t, n.x >= 0.0);
    n.y = n.y + select(t, -t, n.y >= 0.0);
    return normalize(n);
}

fn sample_grid_3d_hw(tex: texture_3d<f32>, dims: vec4<u32>, uvw: vec3<f32>, oct: vec2<f32>) -> vec3<f32> {
    let nx = f32(dims.x);
    let ny = f32(dims.y);
    let nz = f32(dims.z);
    let ang = dims.w;
    let ang_f = f32(ang);

    let fu = clamp(oct.x, 0.0, 1.0) * (ang_f - 1.0);
    let fv = clamp(oct.y, 0.0, 1.0) * (ang_f - 1.0);
    let u0 = min(u32(floor(fu)), ang - 1u);
    let v0 = min(u32(floor(fv)), ang - 1u);
    let u1 = min(u0 + 1u, ang - 1u);
    let v1 = min(v0 + 1u, ang - 1u);
    let tu = fu - f32(u0);
    let tv = fv - f32(v0);

    let sx = 0.5 + clamp(uvw.x, 0.0, 1.0) * (nx - 1.0);
    let sy = 0.5 + clamp(uvw.y, 0.0, 1.0) * (ny - 1.0);
    let sz = (0.5 + clamp(uvw.z, 0.0, 1.0) * (nz - 1.0)) / nz;
    let inv_w = 1.0 / (nx * ang_f);
    let inv_h = 1.0 / (ny * ang_f);

    let x_u0 = (f32(u0) * nx + sx) * inv_w;
    let x_u1 = (f32(u1) * nx + sx) * inv_w;
    let y_v0 = (f32(v0) * ny + sy) * inv_h;
    let y_v1 = (f32(v1) * ny + sy) * inv_h;

    let c00 = textureSampleLevel(tex, cache_sampler, vec3<f32>(x_u0, y_v0, sz), 0.0).rgb;
    let c10 = textureSampleLevel(tex, cache_sampler, vec3<f32>(x_u1, y_v0, sz), 0.0).rgb;
    let c01 = textureSampleLevel(tex, cache_sampler, vec3<f32>(x_u0, y_v1, sz), 0.0).rgb;
    let c11 = textureSampleLevel(tex, cache_sampler, vec3<f32>(x_u1, y_v1, sz), 0.0).rgb;

    return mix(mix(c00, c10, tu), mix(c01, c11, tu), tv);
}

fn eval_sky(rd: vec3<f32>) -> vec3<f32> {
    if (scene.flags2.y != 0u) {
        let u = fract(atan2(rd.y, rd.x) / TAU + 0.5);
        let v = clamp(asin(clamp(rd.z, -1.0, 1.0)) / PI + 0.5, 0.001, 0.999);
        return textureSampleLevel(env_hdri_tex, cache_sampler, vec2<f32>(u, v), 0.0).rgb * scene.sky_horizon.w;
    }
    let up = clamp(rd.z * 0.5 + 0.5, 0.0, 1.0);
    return mix(scene.sky_horizon.rgb, scene.sky_zenith.rgb, pow(up, 0.75)) * scene.sky_horizon.w;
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

struct HitInfo {
    t: f32,
    tri_idx: u32,
    normal: vec3<f32>,
};

fn trace_bvh(ro: vec3<f32>, rd: vec3<f32>, t_max: f32) -> HitInfo {
    var best = HitInfo(t_max, 0xFFFFFFFFu, vec3<f32>(0.0, 0.0, 1.0));
    let node_count = scene.dims.z;
    if (node_count == 0u) {
        return best;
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
        if (intersect_aabb(ro, inv_rd, node.aabb_min, node.aabb_max, best.t) >= best.t) {
            continue;
        }
        if (node.tri_count > 0u) {
            for (var i: u32 = 0u; i < node.tri_count; i = i + 1u) {
                let ti = node.left_or_first + i;
                let tri = bvh_tris[ti];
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
                if (t > 0.002 && t < best.t) {
                    best.t = t;
                    best.tri_idx = ti;
                    let geo_n = normalize(cross(e1, e2));
                    best.normal = select(geo_n, -geo_n, dot(geo_n, rd) > 0.0);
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
    return best;
}

fn eval_direct_at_hit(hit_pos: vec3<f32>, hit_n: vec3<f32>, albedo: vec3<f32>) -> vec3<f32> {
    let light_count = u32(scene.bounds_min_lights.w);
    var sum = vec3<f32>(0.0);
    let ro = hit_pos + hit_n * 0.012;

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
            let to_l = lt.pos_kind.xyz - hit_pos;
            let d2 = max(dot(to_l, to_l), 0.04);
            dist = sqrt(d2);
            l_dir = to_l / dist;
            atten = lt.color_power.w / (4.0 * PI * d2);
            if (kind == 3u) {
                let cos_a = dot(-l_dir, normalize(lt.dir_radius.xyz));
                atten = atten * smoothstep(lt.spot_params.x, lt.spot_params.y, cos_a);
            }
        }

        let ndotl = max(dot(hit_n, l_dir), 0.0);
        if (ndotl > 0.001 && atten > 1e-4) {
            let hit = trace_bvh(ro, l_dir, max(dist - 0.03, 0.01));
            let vis = select(0.0, 1.0, hit.tri_idx == 0xFFFFFFFFu);
            sum = sum + (albedo / PI) * lt.color_power.rgb * atten * ndotl * vis;
        }
    }
    return sum;
}

fn gather_irradiance(world_pos: vec3<f32>, normal: vec3<f32>, base_seed: u32, spp: u32) -> vec3<f32> {
    let n = normalize(normal);
    let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(n.z) < 0.92);
    let tangent = normalize(cross(up, n));
    let bitangent = cross(n, tangent);

    let ro = world_pos + n * 0.16;
    // Coherent zero-rotation Fibonacci lattice eliminates probe-to-probe Monte Carlo blotching
    let golden_angle = 2.39996323;
    let _seed_unused = base_seed;
    var acc = vec3<f32>(0.0);
    var weight_sum = 0.0;

    for (var s: u32 = 0u; s < spp; s = s + 1u) {
        let u1 = (f32(s) + 0.5) / f32(spp);
        let r = sqrt(clamp(u1, 0.0, 1.0));
        let phi = f32(s) * golden_angle;
        let rd = normalize(tangent * (r * cos(phi)) + bitangent * (r * sin(phi)) + n * sqrt(max(1.0 - u1, 0.0)));

        let hit = trace_bvh(ro, rd, 120.0);
        if (hit.tri_idx == 0xFFFFFFFFu) {
            acc = acc + min(eval_sky(rd), vec3<f32>(5.0));
            weight_sum = weight_sum + 1.0;
        } else {
            let tri = bvh_tris[hit.tri_idx];
            let geo_n = normalize(cross(tri.e1_pad.xyz, tri.e2_pad.xyz));
            if (dot(geo_n, rd) > 0.0 && hit.t < 0.55) {
                continue;
            }
            let hit_p = ro + rd * hit.t;
            let diffuse_alb = tri.albedo_rough.rgb * (1.0 - tri.emissive_metal.w);
            let direct = eval_direct_at_hit(hit_p, hit.normal, diffuse_alb);
            let ambient_fill = diffuse_alb * eval_sky(hit.normal) * 0.22;
            let rad = min(tri.emissive_metal.rgb + direct + ambient_fill, vec3<f32>(4.5));
            acc = acc + rad;
            weight_sum = weight_sum + 1.0;
        }
    }

    if (weight_sum < 0.5) {
        return eval_sky(n) * 0.25 * scene.bounds_max_bounces.w;
    }
    return (acc / weight_sum) * scene.bounds_max_bounces.w;
}

@compute @workgroup_size(4, 4, 4)
fn cs_bake_c0(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = scene.c0_dims;
    let tex_w = dims.x * dims.w;
    let tex_h = dims.y * dims.w;
    if (gid.x >= tex_w || gid.y >= tex_h || gid.z >= dims.z) {
        return;
    }
    let iu = gid.x / dims.x;
    let ix = gid.x % dims.x;
    let iv = gid.y / dims.y;
    let iy = gid.y % dims.y;
    let iz = gid.z;

    let uvw = vec3<f32>(
        f32(ix) / max(f32(dims.x - 1u), 1.0),
        f32(iy) / max(f32(dims.y - 1u), 1.0),
        f32(iz) / max(f32(dims.z - 1u), 1.0)
    );
    let oct = vec2<f32>(
        f32(iu) / max(f32(dims.w - 1u), 1.0),
        f32(iv) / max(f32(dims.w - 1u), 1.0)
    );

    let world_pos = mix(scene.bounds_min_lights.xyz, scene.bounds_max_bounces.xyz, uvw);
    let normal = oct_decode(oct);
    let seed = gid.x * 73856093u ^ gid.y * 19349663u ^ gid.z * 83492791u ^ 0x101u;
    let spp = u32(max(scene.params.w, 4.0));
    let irr = gather_irradiance(world_pos, normal, seed, spp);
    textureStore(out_cascade, vec3<i32>(gid), vec4<f32>(irr, 1.0));
}

@compute @workgroup_size(4, 4, 4)
fn cs_bake_c1(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = scene.c1_dims;
    let tex_w = dims.x * dims.w;
    let tex_h = dims.y * dims.w;
    if (gid.x >= tex_w || gid.y >= tex_h || gid.z >= dims.z) {
        return;
    }
    let iu = gid.x / dims.x;
    let ix = gid.x % dims.x;
    let iv = gid.y / dims.y;
    let iy = gid.y % dims.y;
    let iz = gid.z;

    let uvw = vec3<f32>(
        f32(ix) / max(f32(dims.x - 1u), 1.0),
        f32(iy) / max(f32(dims.y - 1u), 1.0),
        f32(iz) / max(f32(dims.z - 1u), 1.0)
    );
    let oct = vec2<f32>(
        f32(iu) / max(f32(dims.w - 1u), 1.0),
        f32(iv) / max(f32(dims.w - 1u), 1.0)
    );

    let world_pos = mix(scene.bounds_min_lights.xyz, scene.bounds_max_bounces.xyz, uvw);
    let normal = oct_decode(oct);
    let seed = gid.x * 73856093u ^ gid.y * 19349663u ^ gid.z * 83492791u ^ 0x202u;
    let spp = u32(max(scene.params.w, 4.0));
    let irr = gather_irradiance(world_pos, normal, seed, spp);
    let base_c0 = sample_grid_3d_hw(base_c0_tex, scene.c0_dims, uvw, oct);
    textureStore(out_cascade, vec3<i32>(gid), vec4<f32>(irr - base_c0, 1.0));
}

@compute @workgroup_size(4, 4, 4)
fn cs_bake_c2(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = scene.c2_dims;
    let tex_w = dims.x * dims.w;
    let tex_h = dims.y * dims.w;
    if (gid.x >= tex_w || gid.y >= tex_h || gid.z >= dims.z) {
        return;
    }
    let iu = gid.x / dims.x;
    let ix = gid.x % dims.x;
    let iv = gid.y / dims.y;
    let iy = gid.y % dims.y;
    let iz = gid.z;

    let uvw = vec3<f32>(
        f32(ix) / max(f32(dims.x - 1u), 1.0),
        f32(iy) / max(f32(dims.y - 1u), 1.0),
        f32(iz) / max(f32(dims.z - 1u), 1.0)
    );
    let oct = vec2<f32>(
        f32(iu) / max(f32(dims.w - 1u), 1.0),
        f32(iv) / max(f32(dims.w - 1u), 1.0)
    );

    let world_pos = mix(scene.bounds_min_lights.xyz, scene.bounds_max_bounces.xyz, uvw);
    let dir = oct_decode(oct);
    let hit = trace_bvh(world_pos + dir * 0.06, dir, 120.0);
    var env_rad = eval_sky(dir);
    if (hit.tri_idx != 0xFFFFFFFFu) {
        let tri = bvh_tris[hit.tri_idx];
        let hit_p = world_pos + dir * (0.06 + hit.t);
        let diffuse_alb = tri.albedo_rough.rgb * (1.0 - tri.emissive_metal.w);
        env_rad = tri.emissive_metal.rgb
            + eval_direct_at_hit(hit_p, hit.normal, diffuse_alb)
            + diffuse_alb * eval_sky(hit.normal) * 0.22;
    }
    textureStore(out_cascade, vec3<i32>(gid), vec4<f32>(env_rad * scene.bounds_max_bounces.w, 1.0));
}

/// 7-tap intra-tile 3D spatial filter on Cascade 0 (eliminates probe grid ringing on flat walls).
@compute @workgroup_size(4, 4, 4)
fn cs_smooth_c0(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = scene.c0_dims;
    let tex_w = dims.x * dims.w;
    let tex_h = dims.y * dims.w;
    if (gid.x >= tex_w || gid.y >= tex_h || gid.z >= dims.z) {
        return;
    }
    let iu = gid.x / dims.x;
    let ix = gid.x % dims.x;
    let iv = gid.y / dims.y;
    let iy = gid.y % dims.y;
    let iz = gid.z;

    let bx = iu * dims.x;
    let by = iv * dims.y;
    let xm = bx + select(ix - 1u, 0u, ix == 0u);
    let xp = bx + min(ix + 1u, dims.x - 1u);
    let ym = by + select(iy - 1u, 0u, iy == 0u);
    let yp = by + min(iy + 1u, dims.y - 1u);
    let zm = select(iz - 1u, 0u, iz == 0u);
    let zp = min(iz + 1u, dims.z - 1u);

    let c_mid = textureLoad(base_c0_tex, vec3<i32>(i32(gid.x), i32(gid.y), i32(iz)), 0).rgb;
    let c_xm = textureLoad(base_c0_tex, vec3<i32>(i32(xm), i32(gid.y), i32(iz)), 0).rgb;
    let c_xp = textureLoad(base_c0_tex, vec3<i32>(i32(xp), i32(gid.y), i32(iz)), 0).rgb;
    let c_ym = textureLoad(base_c0_tex, vec3<i32>(i32(gid.x), i32(ym), i32(iz)), 0).rgb;
    let c_yp = textureLoad(base_c0_tex, vec3<i32>(i32(gid.x), i32(yp), i32(iz)), 0).rgb;
    let c_zm = textureLoad(base_c0_tex, vec3<i32>(i32(gid.x), i32(gid.y), i32(zm)), 0).rgb;
    let c_zp = textureLoad(base_c0_tex, vec3<i32>(i32(gid.x), i32(gid.y), i32(zp)), 0).rgb;

    let smoothed = c_mid * 0.40 + (c_xm + c_xp + c_ym + c_yp + c_zm + c_zp) * 0.10;
    textureStore(out_cascade, vec3<i32>(gid), vec4<f32>(smoothed, 1.0));
}
