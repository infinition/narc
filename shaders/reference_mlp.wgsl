struct FrameUniforms {
    view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    light_pos_intensity: vec4<f32>,
    light_color_exposure: vec4<f32>,
    flags: vec4<u32>,
    flags2: vec4<u32>,
    params: vec4<f32>,
};

struct GridLevel {
    dims: vec4<u32>,
    grid_info: vec4<u32>,
};

struct CacheHeader {
    bounds_min: vec4<f32>,
    bounds_max: vec4<f32>,
    env_light_dir: vec4<f32>,
    cascades: array<GridLevel, 3>,
    uniform_grid: GridLevel,
};

struct MlpWeights {
    w1: array<vec4<f32>, 192>,
    b1: array<vec4<f32>, 16>,
    w2: array<vec4<f32>, 1024>,
    b2: array<vec4<f32>, 16>,
    w3: array<vec4<f32>, 1024>,
    b3: array<vec4<f32>, 16>,
    w4: array<vec4<f32>, 48>,
    b4: vec4<f32>,
};

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var<uniform> cache_header: CacheHeader;
@group(0) @binding(2) var<storage, read> mlp: MlpWeights;
@group(0) @binding(3) var gb_pos_rough: texture_2d<f32>;
@group(0) @binding(4) var gb_normal_mask: texture_2d<f32>;
@group(0) @binding(5) var out_irradiance: texture_storage_2d<rgba16float, write>;

const HALL_HALF: f32 = 30.0;
const HALL_HEIGHT: f32 = 12.0;
const PILLAR_HEIGHT: f32 = 9.2;
const PILLAR_RADIUS: f32 = 0.37;
const PILLAR_FIRST_X: f32 = 3.2;
const PILLAR_STEP_X: f32 = 1.62;
const PILLAR_START_Z: f32 = -27.2;
const PILLAR_STEP_Z: f32 = 1.70;
const PILLAR_ROWS: i32 = 32;
const BAKE_ACTIVE_RANKS: i32 = 8;

fn silu(x: f32) -> f32 {
    let xc = clamp(x, -12.0, 12.0);
    return xc / (1.0 + exp(-xc));
}

fn soft_pos(x: f32) -> f32 {
    return 0.5 * (x + sqrt(x * x + 0.09));
}

fn eval_teacher_mlp(pos_norm: vec3<f32>, normal: vec3<f32>, view_dir: vec3<f32>, env_light: vec3<f32>) -> vec3<f32> {
    let in0 = vec4<f32>(pos_norm.x, pos_norm.y, pos_norm.z, normal.x);
    let in1 = vec4<f32>(normal.y, normal.z, view_dir.x, view_dir.y);
    let in2 = vec4<f32>(view_dir.z, env_light.x, env_light.y, env_light.z);

    var h1: array<vec4<f32>, 16>;
    for (var g: u32 = 0u; g < 16u; g = g + 1u) {
        let bias = mlp.b1[g];
        let r0 = (g * 4u + 0u) * 3u;
        let r1 = (g * 4u + 1u) * 3u;
        let r2 = (g * 4u + 2u) * 3u;
        let r3 = (g * 4u + 3u) * 3u;

        let s0 = dot(mlp.w1[r0], in0) + dot(mlp.w1[r0 + 1u], in1) + dot(mlp.w1[r0 + 2u], in2) + bias.x;
        let s1 = dot(mlp.w1[r1], in0) + dot(mlp.w1[r1 + 1u], in1) + dot(mlp.w1[r1 + 2u], in2) + bias.y;
        let s2 = dot(mlp.w1[r2], in0) + dot(mlp.w1[r2 + 1u], in1) + dot(mlp.w1[r2 + 2u], in2) + bias.z;
        let s3 = dot(mlp.w1[r3], in0) + dot(mlp.w1[r3 + 1u], in1) + dot(mlp.w1[r3 + 2u], in2) + bias.w;

        h1[g] = vec4<f32>(silu(s0), silu(s1), silu(s2), silu(s3));
    }

    var h2: array<vec4<f32>, 16>;
    for (var g: u32 = 0u; g < 16u; g = g + 1u) {
        let bias = mlp.b2[g];
        var s0 = bias.x;
        var s1 = bias.y;
        var s2 = bias.z;
        var s3 = bias.w;
        let base0 = (g * 4u + 0u) * 16u;
        let base1 = (g * 4u + 1u) * 16u;
        let base2 = (g * 4u + 2u) * 16u;
        let base3 = (g * 4u + 3u) * 16u;

        for (var k: u32 = 0u; k < 16u; k = k + 1u) {
            let x = h1[k];
            s0 = s0 + dot(mlp.w2[base0 + k], x);
            s1 = s1 + dot(mlp.w2[base1 + k], x);
            s2 = s2 + dot(mlp.w2[base2 + k], x);
            s3 = s3 + dot(mlp.w2[base3 + k], x);
        }
        h2[g] = vec4<f32>(silu(s0), silu(s1), silu(s2), silu(s3));
    }

    var h3: array<vec4<f32>, 16>;
    for (var g: u32 = 0u; g < 16u; g = g + 1u) {
        let bias = mlp.b3[g];
        var s0 = bias.x;
        var s1 = bias.y;
        var s2 = bias.z;
        var s3 = bias.w;
        let base0 = (g * 4u + 0u) * 16u;
        let base1 = (g * 4u + 1u) * 16u;
        let base2 = (g * 4u + 2u) * 16u;
        let base3 = (g * 4u + 3u) * 16u;

        for (var k: u32 = 0u; k < 16u; k = k + 1u) {
            let x = h2[k];
            s0 = s0 + dot(mlp.w3[base0 + k], x);
            s1 = s1 + dot(mlp.w3[base1 + k], x);
            s2 = s2 + dot(mlp.w3[base2 + k], x);
            s3 = s3 + dot(mlp.w3[base3 + k], x);
        }
        h3[g] = vec4<f32>(silu(s0), silu(s1), silu(s2), silu(s3));
    }

    var o0 = mlp.b4.x;
    var o1 = mlp.b4.y;
    var o2 = mlp.b4.z;
    for (var k: u32 = 0u; k < 16u; k = k + 1u) {
        let x = h3[k];
        o0 = o0 + dot(mlp.w4[0u + k], x);
        o1 = o1 + dot(mlp.w4[16u + k], x);
        o2 = o2 + dot(mlp.w4[32u + k], x);
    }
    return vec3<f32>(soft_pos(o0), soft_pos(o1), soft_pos(o2));
}

fn intersect_pillar_cylinder(ro: vec3<f32>, rd: vec3<f32>, cx: f32, cz: f32, r: f32, t_max: f32) -> f32 {
    let oc_x = ro.x - cx;
    let oc_z = ro.z - cz;
    let a = rd.x * rd.x + rd.z * rd.z;
    if (a < 1e-6) {
        return t_max;
    }
    let b = oc_x * rd.x + oc_z * rd.z;
    let c = oc_x * oc_x + oc_z * oc_z - r * r;
    let disc = b * b - a * c;
    if (disc < 0.0) {
        return t_max;
    }
    let t = (-b - sqrt(disc)) / a;
    if (t > 0.04 && t < t_max) {
        let hit_y = ro.y + rd.y * t;
        if (hit_y >= 0.0 && hit_y <= PILLAR_HEIGHT) {
            return t;
        }
    }
    return t_max;
}

fn trace_colonnade_pillars(ro: vec3<f32>, rd: vec3<f32>, t_max: f32, active_ranks: i32) -> f32 {
    var best_t = t_max;
    let march_limit = min(t_max, 26.0);
    let dt = march_limit / 16.0;

    for (var s: i32 = 0; s < 16; s = s + 1) {
        let t_sample = (f32(s) + 0.5) * dt;
        if (t_sample >= best_t) {
            break;
        }
        let px = ro.x + rd.x * t_sample;
        let py = ro.y + rd.y * t_sample;
        let pz = ro.z + rd.z * t_sample;
        if (py < -0.5 || py > PILLAR_HEIGHT + 0.8) {
            continue;
        }

        let side = select(-1.0, 1.0, px >= 0.0);
        let rank_f = (abs(px) - PILLAR_FIRST_X) / PILLAR_STEP_X;
        let r0 = clamp(i32(floor(rank_f)), 0, active_ranks - 1);
        let row_f = (pz - PILLAR_START_Z) / PILLAR_STEP_Z - 0.5;
        let z0 = clamp(i32(floor(row_f)), 0, PILLAR_ROWS - 1);

        for (var dr: i32 = 0; dr <= 1; dr = dr + 1) {
            let rk = r0 + dr;
            if (rk < 0 || rk >= active_ranks) {
                continue;
            }
            let cx = side * (PILLAR_FIRST_X + f32(rk) * PILLAR_STEP_X);
            for (var dz: i32 = 0; dz <= 1; dz = dz + 1) {
                let rw = z0 + dz;
                if (rw < 0 || rw >= PILLAR_ROWS) {
                    continue;
                }
                let cz = PILLAR_START_Z + (f32(rw) + 0.5) * PILLAR_STEP_Z;
                let hit = intersect_pillar_cylinder(ro, rd, cx, cz, PILLAR_RADIUS, best_t);
                if (hit < best_t) {
                    best_t = hit;
                }
            }
        }
    }
    return best_t;
}

fn eval_gi_ray(ro: vec3<f32>, rd: vec3<f32>, active_ranks: i32) -> vec3<f32> {
    var t_hit = 100.0;
    var hit_kind: u32 = 0u;

    if (rd.y < -1e-4) {
        let t = -ro.y / rd.y;
        if (t > 0.02 && t < t_hit) {
            t_hit = t;
            hit_kind = 1u;
        }
    }
    if (rd.y > 1e-4) {
        let t = (HALL_HEIGHT - ro.y) / rd.y;
        if (t > 0.02 && t < t_hit) {
            t_hit = t;
            hit_kind = 2u;
        }
    }
    if (rd.z < -1e-4) {
        let t = (-HALL_HALF - ro.z) / rd.z;
        if (t > 0.02 && t < t_hit) {
            t_hit = t;
            hit_kind = 3u;
        }
    } else if (rd.z > 1e-4) {
        let t = (HALL_HALF - ro.z) / rd.z;
        if (t > 0.02 && t < t_hit) {
            t_hit = t;
            hit_kind = 4u;
        }
    }
    if (abs(rd.x) > 1e-4) {
        let target_x = select(-HALL_HALF, HALL_HALF, rd.x > 0.0);
        let t = (target_x - ro.x) / rd.x;
        if (t > 0.02 && t < t_hit) {
            t_hit = t;
            hit_kind = 5u;
        }
    }

    let t_pillar = trace_colonnade_pillars(ro, rd, t_hit, active_ranks);
    if (t_pillar < t_hit) {
        let hit_p = ro + rd * t_pillar;
        let nave_glow = exp(-abs(hit_p.x) * 0.14);
        let height_grad = clamp(hit_p.y / PILLAR_HEIGHT, 0.0, 1.0);
        return vec3<f32>(0.24, 0.22, 0.21) * (0.48 + 0.72 * nave_glow) * (0.65 + 0.45 * height_grad);
    }

    let hp = ro + rd * t_hit;
    if (hit_kind == 1u) {
        let nave_strip = pow(1.0 - clamp(abs(hp.x) / 4.2, 0.0, 1.0), 1.5);
        let bay = fract((hp.z + 30.0) / 8.5);
        let sun_patch = select(0.35, 1.0, bay > 0.18 && bay < 0.82);
        return mix(vec3<f32>(0.22, 0.20, 0.19), vec3<f32>(0.86, 0.72, 0.52), nave_strip * sun_patch);
    } else if (hit_kind == 2u) {
        let bay = fract((hp.z + 30.0) / 8.5);
        if (abs(hp.x) < 3.1 && bay > 0.18 && bay < 0.82) {
            return vec3<f32>(1.55, 1.62, 1.85);
        }
        return vec3<f32>(0.14, 0.14, 0.17);
    } else if (hit_kind == 3u) {
        let h = clamp(hp.y / HALL_HEIGHT, 0.0, 1.0);
        return vec3<f32>(0.76, 0.42, 0.22) * (0.55 + 0.45 * h);
    } else if (hit_kind == 4u) {
        let h = clamp(hp.y / HALL_HEIGHT, 0.0, 1.0);
        return vec3<f32>(0.24, 0.44, 0.76) * (0.55 + 0.45 * h);
    }
    return vec3<f32>(0.26, 0.25, 0.27);
}

fn eval_colonnade_gi(world_pos: vec3<f32>, normal: vec3<f32>, active_ranks: i32) -> vec3<f32> {
    let n = normalize(normal);
    let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(n.y) < 0.92);
    let tangent = normalize(cross(up, n));
    let bitangent = cross(n, tangent);

    let dirs = array<vec3<f32>, 8>(
        vec3<f32>(0.38, 0.00, 0.925),
        vec3<f32>(-0.38, 0.00, 0.925),
        vec3<f32>(0.00, 0.38, 0.925),
        vec3<f32>(0.00, -0.38, 0.925),
        vec3<f32>(0.62, 0.62, 0.48),
        vec3<f32>(-0.62, 0.62, 0.48),
        vec3<f32>(-0.62, -0.62, 0.48),
        vec3<f32>(0.62, -0.62, 0.48),
    );

    let origin = world_pos + n * 0.06;
    var acc = vec3<f32>(0.0);
    for (var i: u32 = 0u; i < 8u; i = i + 1u) {
        let d = dirs[i];
        let rd = normalize(tangent * d.x + bitangent * d.y + n * d.z);
        acc = acc + eval_gi_ray(origin, rd, active_ranks);
    }
    return acc * 0.125;
}

@compute @workgroup_size(8, 8, 1)
fn cs_reference(@builtin(global_invocation_id) gid: vec3<u32>) {
    let width = frame.flags.z;
    let height = frame.flags.w;
    if (gid.x >= width || gid.y >= height) {
        return;
    }

    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let n_mask = textureLoad(gb_normal_mask, coord, 0);
    if (n_mask.w < 0.5) {
        textureStore(out_irradiance, coord, vec4<f32>(0.0, 0.0, 0.0, 0.0));
        return;
    }

    let pos_r = textureLoad(gb_pos_rough, coord, 0);
    let world_pos = pos_r.xyz;
    let normal = normalize(n_mask.xyz);
    let view_dir = normalize(frame.camera_pos.xyz - world_pos);

    let bmin = cache_header.bounds_min.xyz;
    let bmax = cache_header.bounds_max.xyz;
    let uvw = clamp((world_pos - bmin) / (bmax - bmin), vec3<f32>(0.0), vec3<f32>(1.0));
    let pos_norm = uvw * 2.0 - vec3<f32>(1.0);

    let neural = eval_teacher_mlp(pos_norm, normal, view_dir, cache_header.env_light_dir.xyz);
    let geometric = eval_colonnade_gi(world_pos, normal, BAKE_ACTIVE_RANKS);
    let irr = max(neural * 0.42 + geometric * 0.78, vec3<f32>(0.0));
    textureStore(out_irradiance, coord, vec4<f32>(irr, 1.0));
}
