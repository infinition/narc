use glam::Vec3;
use narc_core::BakedTextures;
use rayon::prelude::*;
use std::f32::consts::TAU;

/// Seamless periodic 2D hash in [0, 1].
#[inline]
fn hash2_periodic(ix: i32, iy: i32, period: i32, seed: u32) -> f32 {
    let px = ix.rem_euclid(period) as u32;
    let py = iy.rem_euclid(period) as u32;
    let mut h = px.wrapping_mul(374_761_393)
        ^ py.wrapping_mul(668_265_263)
        ^ seed.wrapping_mul(2_246_822_519);
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    h ^= h >> 16;
    (h & 0x00FF_FFFF) as f32 / 16_777_215.0
}

#[inline]
fn smoothstep(t: f32) -> f32 {
    t * t * (3.0 - 2.0 * t)
}

/// Seamless periodic value noise on [0, 1)^2 with integer period.
fn periodic_noise(u: f32, v: f32, period: i32, seed: u32) -> f32 {
    let x = u * period as f32;
    let y = v * period as f32;
    let ix = x.floor() as i32;
    let iy = y.floor() as i32;
    let fx = smoothstep(x - ix as f32);
    let fy = smoothstep(y - iy as f32);

    let v00 = hash2_periodic(ix, iy, period, seed);
    let v10 = hash2_periodic(ix + 1, iy, period, seed);
    let v01 = hash2_periodic(ix, iy + 1, period, seed);
    let v11 = hash2_periodic(ix + 1, iy + 1, period, seed);

    let a = v00 + (v10 - v00) * fx;
    let b = v01 + (v11 - v01) * fx;
    a + (b - a) * fy
}

fn periodic_fbm(u: f32, v: f32, base_period: i32, octaves: u32, seed: u32) -> f32 {
    let mut sum = 0.0_f32;
    let mut amp = 0.5_f32;
    let mut norm = 0.0_f32;
    let mut period = base_period;
    for oct in 0..octaves {
        sum += amp * periodic_noise(u, v, period, seed.wrapping_add(oct * 97));
        norm += amp;
        amp *= 0.5;
        period *= 2;
    }
    sum / norm
}

/// Evaluates the procedural offline-baked neural material fields at UV in [0, 1)^2.
/// Returns (albedo_linear, height, roughness).
fn eval_neural_material(u: f32, v: f32, seed: u32) -> (Vec3, f32, f32) {
    // Domain-warped high-frequency marble veins + chiselled architectural relief
    let warp_x = periodic_fbm(u, v, 4, 4, seed ^ 0x11) - 0.5;
    let warp_y = periodic_fbm(u + 0.37, v + 0.19, 4, 4, seed ^ 0x29) - 0.5;
    let fine = periodic_fbm(u, v, 16, 4, seed ^ 0x43);
    let micro = periodic_noise(u, v, 64, seed ^ 0x71);

    let vein_coord = (u * 3.0 + v * 2.0) * TAU + warp_x * 6.5 + warp_y * 4.2;
    let primary_vein = (1.0 - vein_coord.sin().abs()).powf(6.0);
    let secondary_coord = (u * 6.0 - v * 4.0) * TAU + warp_y * 8.0;
    let secondary_vein = (1.0 - secondary_coord.sin().abs()).powf(8.0);

    // Architectural carved horizontal masonry joints & recessed decorative bands
    let band_phase = (v * 4.0).fract();
    let groove = if band_phase < 0.035 || band_phase > 0.965 {
        let d = band_phase.min(1.0 - band_phase) / 0.035;
        1.0 - smoothstep(d)
    } else {
        0.0
    };
    let vertical_joint_phase = (u * 4.0).fract();
    let v_groove = if vertical_joint_phase < 0.018 || vertical_joint_phase > 0.982 {
        let d = vertical_joint_phase.min(1.0 - vertical_joint_phase) / 0.018;
        (1.0 - smoothstep(d)) * 0.65
    } else {
        0.0
    };
    let total_groove = groove.max(v_groove);

    // Rich veined travertine/Carrara marble palette with bronze-ochre mineral inclusions
    let base_stone = Vec3::new(0.76, 0.72, 0.66) * (0.86 + 0.24 * fine);
    let dark_vein = Vec3::new(0.24, 0.22, 0.21);
    let gold_vein = Vec3::new(0.68, 0.51, 0.30);
    let recess_col = Vec3::new(0.32, 0.29, 0.26);

    let mut albedo = base_stone.lerp(dark_vein, (primary_vein * 0.72).clamp(0.0, 1.0));
    albedo = albedo.lerp(gold_vein, (secondary_vein * 0.55).clamp(0.0, 1.0));
    albedo *= 0.94 + 0.12 * micro;
    albedo = albedo.lerp(recess_col, total_groove * 0.65);

    let height = 0.65
        + 0.16 * fine
        + 0.06 * micro
        - 0.12 * primary_vein
        - 0.07 * secondary_vein
        - 0.35 * total_groove;

    let roughness = (0.20 + 0.22 * fine + 0.26 * primary_vein + 0.42 * total_groove).clamp(0.12, 0.88);

    (albedo.clamp(Vec3::splat(0.05), Vec3::splat(0.95)), height, roughness)
}

#[inline]
fn to_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

/// Offline bake of shared UV material maps (Albedo, Normal, Roughness).
pub fn bake_uv_materials(size: u32, seed: u64) -> BakedTextures {
    let n = size as usize;
    let seed32 = (seed ^ (seed >> 32)) as u32;
    let inv = 1.0 / size as f32;

    // First pass: evaluate albedo, heightfield, roughness in parallel
    let pixels: Vec<(Vec3, f32, f32)> = (0..(n * n))
        .into_par_iter()
        .map(|idx| {
            let x = idx % n;
            let y = idx / n;
            let u = (x as f32 + 0.5) * inv;
            let v = (y as f32 + 0.5) * inv;
            eval_neural_material(u, v, seed32)
        })
        .collect();

    let mut albedo_rgba8 = vec![0u8; n * n * 4];
    let mut normal_rgba8 = vec![0u8; n * n * 4];
    let mut roughness_rgba8 = vec![0u8; n * n * 4];

    // Second pass: compute tangent-space normals via periodic central differences
    let normal_strength = 4.2_f32;
    let row_results: Vec<(Vec<u8>, Vec<u8>, Vec<u8>)> = (0..n)
        .into_par_iter()
        .map(|y| {
            let mut a_row = vec![0u8; n * 4];
            let mut n_row = vec![0u8; n * 4];
            let mut r_row = vec![0u8; n * 4];
            let ym = (y + n - 1) % n;
            let yp = (y + 1) % n;

            for x in 0..n {
                let xm = (x + n - 1) % n;
                let xp = (x + 1) % n;

                let (alb, _h, rough) = pixels[y * n + x];
                let hl = pixels[y * n + xm].1;
                let hr = pixels[y * n + xp].1;
                let hd = pixels[ym * n + x].1;
                let hu = pixels[yp * n + x].1;

                let dx = (hr - hl) * normal_strength;
                let dy = (hu - hd) * normal_strength;
                let normal = Vec3::new(-dx, -dy, 1.0).normalize();

                let off = x * 4;
                a_row[off] = to_u8(alb.x);
                a_row[off + 1] = to_u8(alb.y);
                a_row[off + 2] = to_u8(alb.z);
                a_row[off + 3] = 255;

                n_row[off] = to_u8(normal.x * 0.5 + 0.5);
                n_row[off + 1] = to_u8(normal.y * 0.5 + 0.5);
                n_row[off + 2] = to_u8(normal.z * 0.5 + 0.5);
                n_row[off + 3] = 255;

                let r_u8 = to_u8(rough);
                r_row[off] = r_u8;
                r_row[off + 1] = r_u8;
                r_row[off + 2] = r_u8;
                r_row[off + 3] = 255;
            }
            (a_row, n_row, r_row)
        })
        .collect();

    for (y, (a_row, n_row, r_row)) in row_results.into_iter().enumerate() {
        let start = y * n * 4;
        let end = start + n * 4;
        albedo_rgba8[start..end].copy_from_slice(&a_row);
        normal_rgba8[start..end].copy_from_slice(&n_row);
        roughness_rgba8[start..end].copy_from_slice(&r_row);
    }

    BakedTextures {
        size,
        albedo_rgba8,
        normal_rgba8,
        roughness_rgba8,
    }
}
