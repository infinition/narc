struct FrameUniforms {
    view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    light_pos_intensity: vec4<f32>,
    light_color_exposure: vec4<f32>,
    flags: vec4<u32>,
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

    let irr = eval_teacher_mlp(pos_norm, normal, view_dir, cache_header.env_light_dir.xyz);
    textureStore(out_irradiance, coord, vec4<f32>(irr, 1.0));
}
