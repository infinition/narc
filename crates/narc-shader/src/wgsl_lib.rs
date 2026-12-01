/// Portable WebGPU/WGSL standard node runtime library shared by both
/// material shaders and procedural World HDRI bake compute shaders.
pub const WGSL_NODE_RUNTIME_LIB: &str = r#"
const NARC_PI: f32 = 3.14159265359;
const NARC_TAU: f32 = 6.28318530718;

fn narc_safe_div(a: f32, b: f32) -> f32 {
    return select(0.0, a / b, abs(b) > 1e-6);
}

fn narc_safe_pow(a: f32, b: f32) -> f32 {
    if (a <= 0.0) {
        return select(0.0, 1.0, abs(b) < 1e-6);
    }
    return pow(a, clamp(b, -32.0, 32.0));
}

fn narc_hash31(p_in: vec3<f32>) -> f32 {
    var p = fract(p_in * 0.1031);
    p = p + vec3<f32>(dot(p, p.yzx + vec3<f32>(33.33)));
    return fract((p.x + p.y) * p.z);
}

fn narc_hash33(p_in: vec3<f32>) -> vec3<f32> {
    var p = fract(p_in * vec3<f32>(0.1031, 0.1030, 0.0973));
    p = p + vec3<f32>(dot(p, p.yxz + vec3<f32>(33.33)));
    return fract((p.xxy + p.yxx) * p.zyx);
}

fn narc_value_noise_3d(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (vec3<f32>(3.0) - 2.0 * f);

    let n000 = narc_hash31(i + vec3<f32>(0.0, 0.0, 0.0));
    let n100 = narc_hash31(i + vec3<f32>(1.0, 0.0, 0.0));
    let n010 = narc_hash31(i + vec3<f32>(0.0, 1.0, 0.0));
    let n110 = narc_hash31(i + vec3<f32>(1.0, 1.0, 0.0));
    let n001 = narc_hash31(i + vec3<f32>(0.0, 0.0, 1.0));
    let n101 = narc_hash31(i + vec3<f32>(1.0, 0.0, 1.0));
    let n011 = narc_hash31(i + vec3<f32>(0.0, 1.0, 1.0));
    let n111 = narc_hash31(i + vec3<f32>(1.0, 1.0, 1.0));

    let nx00 = mix(n000, n100, u.x);
    let nx10 = mix(n010, n110, u.x);
    let nx01 = mix(n001, n101, u.x);
    let nx11 = mix(n011, n111, u.x);
    let nxy0 = mix(nx00, nx10, u.y);
    let nxy1 = mix(nx01, nx11, u.y);
    return mix(nxy0, nxy1, u.z);
}

fn narc_fbm_3d(p_in: vec3<f32>, detail: f32, roughness: f32) -> f32 {
    let octaves = clamp(i32(detail + 0.5) + 1, 1, 6);
    var amp = 0.5;
    var freq = 1.0;
    var sum = 0.0;
    var norm = 0.0;
    let rough = clamp(roughness, 0.0, 1.0);
    for (var i: i32 = 0; i < octaves; i = i + 1) {
        sum = sum + narc_value_noise_3d(p_in * freq) * amp;
        norm = norm + amp;
        freq = freq * 2.02;
        amp = amp * rough;
    }
    return sum / max(norm, 1e-5);
}

/// Returns vec4(factor, color.r, color.g, color.b) matching Blender ShaderNodeTexNoise.
fn narc_tex_noise(pos: vec3<f32>, scale: f32, detail: f32, roughness: f32) -> vec4<f32> {
    let p = pos * scale;
    let f = narc_fbm_3d(p, detail, roughness);
    let g = narc_fbm_3d(p + vec3<f32>(17.3, 31.7, 11.1), detail, roughness);
    let b = narc_fbm_3d(p + vec3<f32>(43.1, 7.9, 29.3), detail, roughness);
    return vec4<f32>(f, f, g, b);
}

/// Returns factor in [0, 1] matching Blender ShaderNodeTexWave (BANDS or RINGS).
fn narc_tex_wave(pos: vec3<f32>, scale: f32, distortion: f32, detail: f32, phase: f32, is_rings: bool) -> f32 {
    let p = pos * scale;
    var n = select((p.x + p.y + p.z) * 10.0, length(p) * 20.0, is_rings);
    if (abs(distortion) > 1e-4) {
        n = n + distortion * (narc_fbm_3d(p * 2.0, detail, 0.5) * 2.0 - 1.0);
    }
    return 0.5 + 0.5 * sin(n + phase);
}

/// Returns vec4(distance, color.r, color.g, color.b) matching Blender ShaderNodeTexVoronoi (F1).
fn narc_tex_voronoi(pos: vec3<f32>, scale: f32, randomness: f32) -> vec4<f32> {
    let p = pos * scale;
    let cell = floor(p);
    let f = fract(p);
    let rand_amt = clamp(randomness, 0.0, 1.0);
    var min_d = 8.0;
    var best_col = vec3<f32>(0.0);
    for (var dz: i32 = -1; dz <= 1; dz = dz + 1) {
        for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
            for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
                let offset = vec3<f32>(f32(dx), f32(dy), f32(dz));
                let h = narc_hash33(cell + offset);
                let pt = offset + h * rand_amt;
                let d = length(pt - f);
                if (d < min_d) {
                    min_d = d;
                    best_col = h;
                }
            }
        }
    }
    return vec4<f32>(min_d, best_col.x, best_col.y, best_col.z);
}

fn narc_rgb_to_bw(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn narc_rgb_to_hsv(c: vec3<f32>) -> vec3<f32> {
    let k = vec4<f32>(0.0, -1.0 / 3.0, 2.0 / 3.0, -1.0);
    let p = select(vec4<f32>(c.gb, k.xy), vec4<f32>(c.bg, k.wz), c.g < c.b);
    let q = select(vec4<f32>(c.r, p.yzx), vec4<f32>(p.xyw, c.r), c.r < p.x);
    let d = q.x - min(q.w, q.y);
    let e = 1e-10;
    return vec3<f32>(abs(q.z + (q.w - q.y) / (6.0 * d + e)), d / (q.x + e), q.x);
}

fn narc_hsv_to_rgb(c: vec3<f32>) -> vec3<f32> {
    let k = vec4<f32>(1.0, 2.0 / 3.0, 1.0 / 3.0, 3.0);
    let p = abs(fract(c.xxx + k.xyz) * 6.0 - k.www);
    return c.z * mix(k.xxx, clamp(p - k.xxx, vec3<f32>(0.0), vec3<f32>(1.0)), c.y);
}

fn narc_hue_sat(hue: f32, sat: f32, val: f32, fac: f32, col: vec3<f32>) -> vec3<f32> {
    var hsv = narc_rgb_to_hsv(max(col, vec3<f32>(0.0)));
    hsv.x = fract(hsv.x + hue + 0.5);
    hsv.y = clamp(hsv.y * sat, 0.0, 1.0);
    hsv.z = max(hsv.z * val, 0.0);
    let out_c = narc_hsv_to_rgb(hsv);
    return mix(col, out_c, clamp(fac, 0.0, 1.0));
}

/// Blender ShaderNodeMix RGBA blend modes:
/// 0=MIX, 1=MULTIPLY, 2=ADD, 3=SUBTRACT, 4=SCREEN, 5=OVERLAY, 6=DARKEN, 7=LIGHTEN, 8=COLOR, 9=DIFFERENCE
fn narc_blend_rgba(mode: u32, fac_in: f32, a: vec3<f32>, b: vec3<f32>, clamp_fac: bool, clamp_res: bool) -> vec3<f32> {
    let fac = select(fac_in, clamp(fac_in, 0.0, 1.0), clamp_fac);
    var res = mix(a, b, fac);
    if (mode == 1u) {
        res = mix(a, a * b, fac);
    } else if (mode == 2u) {
        res = a + b * fac;
    } else if (mode == 3u) {
        res = a - b * fac;
    } else if (mode == 4u) {
        let scr = vec3<f32>(1.0) - (vec3<f32>(1.0) - a) * (vec3<f32>(1.0) - b);
        res = mix(a, scr, fac);
    } else if (mode == 5u) {
        let ov_lo = 2.0 * a * b;
        let ov_hi = vec3<f32>(1.0) - 2.0 * (vec3<f32>(1.0) - a) * (vec3<f32>(1.0) - b);
        let ov = select(ov_hi, ov_lo, a < vec3<f32>(0.5));
        res = mix(a, ov, fac);
    } else if (mode == 6u) {
        res = mix(a, min(a, b), fac);
    } else if (mode == 7u) {
        res = mix(a, max(a, b), fac);
    } else if (mode == 8u) {
        let hsv_a = narc_rgb_to_hsv(max(a, vec3<f32>(0.0)));
        let hsv_b = narc_rgb_to_hsv(max(b, vec3<f32>(0.0)));
        let col_blend = narc_hsv_to_rgb(vec3<f32>(hsv_b.x, hsv_b.y, hsv_a.z));
        res = mix(a, col_blend, fac);
    } else if (mode == 9u) {
        res = mix(a, abs(a - b), fac);
    }
    return select(res, clamp(res, vec3<f32>(0.0), vec3<f32>(1.0)), clamp_res);
}

fn narc_map_range(val: f32, fmin: f32, fmax: f32, tmin: f32, tmax: f32, smooth_mode: u32, do_clamp: bool) -> f32 {
    let denom = fmax - fmin;
    if (abs(denom) < 1e-6) {
        return tmin;
    }
    var t = (val - fmin) / denom;
    if (do_clamp || smooth_mode > 0u) {
        t = clamp(t, 0.0, 1.0);
    }
    if (smooth_mode == 1u) {
        t = t * t * (3.0 - 2.0 * t);
    } else if (smooth_mode == 2u) {
        t = t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
    }
    var res = tmin + t * (tmax - tmin);
    if (do_clamp) {
        let lo = min(tmin, tmax);
        let hi = max(tmin, tmax);
        res = clamp(res, lo, hi);
    }
    return res;
}

fn narc_vec_rotate_axis(v: vec3<f32>, center: vec3<f32>, axis_in: vec3<f32>, angle: f32) -> vec3<f32> {
    let axis_len = length(axis_in);
    let k = select(vec3<f32>(0.0, 0.0, 1.0), axis_in / axis_len, axis_len > 1e-5);
    let p = v - center;
    let c = cos(angle);
    let s = sin(angle);
    let rot = p * c + cross(k, p) * s + k * dot(k, p) * (1.0 - c);
    return rot + center;
}

fn narc_layer_weight(normal: vec3<f32>, view_dir: vec3<f32>, blend_in: f32) -> vec2<f32> {
    let n_dot_v = clamp(dot(normalize(normal), normalize(view_dir)), 0.0, 1.0);
    let blend = clamp(blend_in, 1e-4, 0.9999);
    let facing = 1.0 - pow(n_dot_v, select(1.0 / (2.0 * (1.0 - blend)), 2.0 * blend, blend < 0.5));
    let eta = max(1.0 - blend, 1e-4);
    let fresnel = clamp(pow(1.0 - n_dot_v, 5.0 * eta), 0.0, 1.0);
    return vec2<f32>(fresnel, clamp(facing, 0.0, 1.0));
}

fn narc_tex_sky_nishita(rd_in: vec3<f32>, sun_dir_in: vec3<f32>) -> vec3<f32> {
    let rd = normalize(rd_in);
    let sun_dir = normalize(select(vec3<f32>(0.3, 0.4, 0.6), sun_dir_in, length(sun_dir_in) > 1e-4));
    let up = clamp(rd.z, 0.0, 1.0);
    let horizon_c = vec3<f32>(0.55, 0.68, 0.85);
    let zenith_c = vec3<f32>(0.12, 0.28, 0.62);
    let ground_c = vec3<f32>(0.10, 0.10, 0.12);
    var sky = select(ground_c, mix(horizon_c, zenith_c, pow(up, 0.55)), rd.z >= 0.0);
    let sdot = max(dot(rd, sun_dir), 0.0);
    sky = sky + vec3<f32>(1.0, 0.92, 0.78) * (pow(sdot, 16.0) * 0.35 + pow(sdot, 512.0) * 4.0);
    return sky;
}
"#;
