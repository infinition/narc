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

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var<uniform> cache_header: CacheHeader;
@group(0) @binding(2) var cascade0_tex: texture_3d<f32>;
@group(0) @binding(3) var cascade1_tex: texture_3d<f32>;
@group(0) @binding(4) var cascade2_tex: texture_3d<f32>;
@group(0) @binding(5) var uniform_tex: texture_3d<f32>;
@group(0) @binding(6) var cache_sampler: sampler;
@group(0) @binding(7) var gb_pos_rough: texture_2d<f32>;
@group(0) @binding(8) var gb_normal_mask: texture_2d<f32>;
@group(0) @binding(9) var out_irradiance: texture_storage_2d<rgba16float, write>;

fn sign_not_zero(v: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(
        select(-1.0, 1.0, v.x >= 0.0),
        select(-1.0, 1.0, v.y >= 0.0)
    );
}

fn oct_encode(dir: vec3<f32>) -> vec2<f32> {
    let n = normalize(dir);
    let denom = abs(n.x) + abs(n.y) + abs(n.z);
    if (denom < 1e-6) {
        return vec2<f32>(0.5, 0.5);
    }
    var p = n.xy / denom;
    if (n.z < 0.0) {
        let s = sign_not_zero(p);
        p = vec2<f32>((1.0 - abs(p.y)) * s.x, (1.0 - abs(p.x)) * s.y);
    }
    return clamp(p * 0.5 + vec2<f32>(0.5), vec2<f32>(0.0), vec2<f32>(1.0));
}

/// Hardware-accelerated 5D lookup: 4 trilinear TMU fetches on tiled Rgba16Float 3D texture.
/// Half-texel clamping inside each angular tile guarantees zero cross-tile bleed.
fn sample_grid_3d_hw(
    tex: texture_3d<f32>,
    dims: vec4<u32>,
    uvw: vec3<f32>,
    oct: vec2<f32>,
) -> vec3<f32> {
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

@compute @workgroup_size(8, 8, 1)
fn cs_cascades(@builtin(global_invocation_id) gid: vec3<u32>) {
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

    let oct_n = oct_encode(normal);
    let oct_v = oct_encode(view_dir);

    let c0 = sample_grid_3d_hw(cascade0_tex, cache_header.cascades[0].dims, uvw, oct_n);
    let c1 = sample_grid_3d_hw(cascade1_tex, cache_header.cascades[1].dims, uvw, oct_n);
    let c2 = sample_grid_3d_hw(cascade2_tex, cache_header.cascades[2].dims, uvw, oct_v);
    let irr = max(c0 + c1 + c2, vec3<f32>(0.0));

    textureStore(out_irradiance, coord, vec4<f32>(irr, 1.0));
}

@compute @workgroup_size(8, 8, 1)
fn cs_uniform(@builtin(global_invocation_id) gid: vec3<u32>) {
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

    let bmin = cache_header.bounds_min.xyz;
    let bmax = cache_header.bounds_max.xyz;
    let uvw = clamp((world_pos - bmin) / (bmax - bmin), vec3<f32>(0.0), vec3<f32>(1.0));

    let oct_n = oct_encode(normal);
    let irr = max(sample_grid_3d_hw(uniform_tex, cache_header.uniform_grid.dims, uvw, oct_n), vec3<f32>(0.0));

    textureStore(out_irradiance, coord, vec4<f32>(irr, 1.0));
}
