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

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var<uniform> cache_header: CacheHeader;
@group(0) @binding(2) var<storage, read> cascades_buf: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> uniform_buf: array<vec4<f32>>;
@group(0) @binding(4) var gb_pos_rough: texture_2d<f32>;
@group(0) @binding(5) var gb_normal_mask: texture_2d<f32>;
@group(0) @binding(6) var out_irradiance: texture_storage_2d<rgba16float, write>;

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

fn grid_index_5d(dims: vec4<u32>, ix: u32, iy: u32, iz: u32, iu: u32, iv: u32) -> u32 {
    let nx = dims.x;
    let ny = dims.y;
    let ang = dims.w;
    let spatial_idx = (iz * ny + iy) * nx + ix;
    let angular_idx = iv * ang + iu;
    return spatial_idx * (ang * ang) + angular_idx;
}

fn sample_cascade_ang(level: GridLevel, ix: u32, iy: u32, iz: u32, u0: u32, u1: u32, v0: u32, v1: u32, tu: f32, tv: f32) -> vec3<f32> {
    let base = level.grid_info.x;
    let d = level.dims;
    let c00 = cascades_buf[base + grid_index_5d(d, ix, iy, iz, u0, v0)].xyz;
    let c10 = cascades_buf[base + grid_index_5d(d, ix, iy, iz, u1, v0)].xyz;
    let c01 = cascades_buf[base + grid_index_5d(d, ix, iy, iz, u0, v1)].xyz;
    let c11 = cascades_buf[base + grid_index_5d(d, ix, iy, iz, u1, v1)].xyz;
    let c0 = mix(c00, c10, tu);
    let c1 = mix(c01, c11, tu);
    return mix(c0, c1, tv);
}

fn sample_cascade_5d(level: GridLevel, uvw: vec3<f32>, oct: vec2<f32>) -> vec3<f32> {
    let nx = level.dims.x;
    let ny = level.dims.y;
    let nz = level.dims.z;
    let ang = level.dims.w;

    let fx = clamp(uvw.x, 0.0, 1.0) * f32(nx - 1u);
    let fy = clamp(uvw.y, 0.0, 1.0) * f32(ny - 1u);
    let fz = clamp(uvw.z, 0.0, 1.0) * f32(nz - 1u);
    let fu = clamp(oct.x, 0.0, 1.0) * f32(ang - 1u);
    let fv = clamp(oct.y, 0.0, 1.0) * f32(ang - 1u);

    let x0 = min(u32(floor(fx)), nx - 1u);
    let y0 = min(u32(floor(fy)), ny - 1u);
    let z0 = min(u32(floor(fz)), nz - 1u);
    let u0 = min(u32(floor(fu)), ang - 1u);
    let v0 = min(u32(floor(fv)), ang - 1u);

    let x1 = min(x0 + 1u, nx - 1u);
    let y1 = min(y0 + 1u, ny - 1u);
    let z1 = min(z0 + 1u, nz - 1u);
    let u1 = min(u0 + 1u, ang - 1u);
    let v1 = min(v0 + 1u, ang - 1u);

    let tx = fx - f32(x0);
    let ty = fy - f32(y0);
    let tz = fz - f32(z0);
    let tu = fu - f32(u0);
    let tv = fv - f32(v0);

    let c000 = sample_cascade_ang(level, x0, y0, z0, u0, u1, v0, v1, tu, tv);
    let c100 = sample_cascade_ang(level, x1, y0, z0, u0, u1, v0, v1, tu, tv);
    let c010 = sample_cascade_ang(level, x0, y1, z0, u0, u1, v0, v1, tu, tv);
    let c110 = sample_cascade_ang(level, x1, y1, z0, u0, u1, v0, v1, tu, tv);
    let c001 = sample_cascade_ang(level, x0, y0, z1, u0, u1, v0, v1, tu, tv);
    let c101 = sample_cascade_ang(level, x1, y0, z1, u0, u1, v0, v1, tu, tv);
    let c011 = sample_cascade_ang(level, x0, y1, z1, u0, u1, v0, v1, tu, tv);
    let c111 = sample_cascade_ang(level, x1, y1, z1, u0, u1, v0, v1, tu, tv);

    let c00 = mix(c000, c100, tx);
    let c10 = mix(c010, c110, tx);
    let c01 = mix(c001, c101, tx);
    let c11 = mix(c011, c111, tx);

    let c0 = mix(c00, c10, ty);
    let c1 = mix(c01, c11, ty);
    return mix(c0, c1, tz);
}

fn sample_uniform_ang(level: GridLevel, ix: u32, iy: u32, iz: u32, u0: u32, u1: u32, v0: u32, v1: u32, tu: f32, tv: f32) -> vec3<f32> {
    let d = level.dims;
    let c00 = uniform_buf[grid_index_5d(d, ix, iy, iz, u0, v0)].xyz;
    let c10 = uniform_buf[grid_index_5d(d, ix, iy, iz, u1, v0)].xyz;
    let c01 = uniform_buf[grid_index_5d(d, ix, iy, iz, u0, v1)].xyz;
    let c11 = uniform_buf[grid_index_5d(d, ix, iy, iz, u1, v1)].xyz;
    let c0 = mix(c00, c10, tu);
    let c1 = mix(c01, c11, tu);
    return mix(c0, c1, tv);
}

fn sample_uniform_5d(level: GridLevel, uvw: vec3<f32>, oct: vec2<f32>) -> vec3<f32> {
    let nx = level.dims.x;
    let ny = level.dims.y;
    let nz = level.dims.z;
    let ang = level.dims.w;

    let fx = clamp(uvw.x, 0.0, 1.0) * f32(nx - 1u);
    let fy = clamp(uvw.y, 0.0, 1.0) * f32(ny - 1u);
    let fz = clamp(uvw.z, 0.0, 1.0) * f32(nz - 1u);
    let fu = clamp(oct.x, 0.0, 1.0) * f32(ang - 1u);
    let fv = clamp(oct.y, 0.0, 1.0) * f32(ang - 1u);

    let x0 = min(u32(floor(fx)), nx - 1u);
    let y0 = min(u32(floor(fy)), ny - 1u);
    let z0 = min(u32(floor(fz)), nz - 1u);
    let u0 = min(u32(floor(fu)), ang - 1u);
    let v0 = min(u32(floor(fv)), ang - 1u);

    let x1 = min(x0 + 1u, nx - 1u);
    let y1 = min(y0 + 1u, ny - 1u);
    let z1 = min(z0 + 1u, nz - 1u);
    let u1 = min(u0 + 1u, ang - 1u);
    let v1 = min(v0 + 1u, ang - 1u);

    let tx = fx - f32(x0);
    let ty = fy - f32(y0);
    let tz = fz - f32(z0);
    let tu = fu - f32(u0);
    let tv = fv - f32(v0);

    let c000 = sample_uniform_ang(level, x0, y0, z0, u0, u1, v0, v1, tu, tv);
    let c100 = sample_uniform_ang(level, x1, y0, z0, u0, u1, v0, v1, tu, tv);
    let c010 = sample_uniform_ang(level, x0, y1, z0, u0, u1, v0, v1, tu, tv);
    let c110 = sample_uniform_ang(level, x1, y1, z0, u0, u1, v0, v1, tu, tv);
    let c001 = sample_uniform_ang(level, x0, y0, z1, u0, u1, v0, v1, tu, tv);
    let c101 = sample_uniform_ang(level, x1, y0, z1, u0, u1, v0, v1, tu, tv);
    let c011 = sample_uniform_ang(level, x0, y1, z1, u0, u1, v0, v1, tu, tv);
    let c111 = sample_uniform_ang(level, x1, y1, z1, u0, u1, v0, v1, tu, tv);

    let c00 = mix(c000, c100, tx);
    let c10 = mix(c010, c110, tx);
    let c01 = mix(c001, c101, tx);
    let c11 = mix(c011, c111, tx);

    let c0 = mix(c00, c10, ty);
    let c1 = mix(c01, c11, ty);
    return mix(c0, c1, tz);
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

    let c0 = sample_cascade_5d(cache_header.cascades[0], uvw, oct_n);
    let c1 = sample_cascade_5d(cache_header.cascades[1], uvw, oct_n);
    let c2 = sample_cascade_5d(cache_header.cascades[2], uvw, oct_v);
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
    let irr = max(sample_uniform_5d(cache_header.uniform_grid, uvw, oct_n), vec3<f32>(0.0));

    textureStore(out_irradiance, coord, vec4<f32>(irr, 1.0));
}
