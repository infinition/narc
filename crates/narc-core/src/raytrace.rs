use glam::{Vec2, Vec3};

use crate::config::WorldBounds;
use crate::mlp::TeacherMlp;

/// Shared architectural colonnade lattice constants (must match scene.rs and WGSL shaders).
pub const HALL_HALF_EXTENT: f32 = 30.0;
pub const HALL_HEIGHT: f32 = 12.0;
pub const PILLAR_HEIGHT: f32 = 9.2;
pub const PILLAR_RADIUS: f32 = 0.37;
pub const PILLAR_FIRST_X: f32 = 3.2;
pub const PILLAR_STEP_X: f32 = 1.62;
pub const PILLAR_START_Z: f32 = -27.2;
pub const PILLAR_STEP_Z: f32 = 1.70;
pub const PILLAR_ROWS: i32 = 32;
pub const PILLAR_RANKS_PER_SIDE: i32 = 16;

/// Analytical ray-cylinder intersection in XZ for a finite-height vertical pillar.
#[inline]
fn intersect_pillar_cylinder(ro: Vec3, rd: Vec3, cx: f32, cz: f32, r: f32, t_max: f32) -> f32 {
    let oc_x = ro.x - cx;
    let oc_z = ro.z - cz;
    let a = rd.x * rd.x + rd.z * rd.z;
    if a < 1e-6 {
        return t_max;
    }
    let b = oc_x * rd.x + oc_z * rd.z;
    let c = oc_x * oc_x + oc_z * oc_z - r * r;
    let disc = b * b - a * c;
    if disc < 0.0 {
        return t_max;
    }
    let t = (-b - disc.sqrt()) / a;
    if t > 0.04 && t < t_max {
        let hit_y = ro.y + rd.y * t;
        if hit_y >= 0.0 && hit_y <= PILLAR_HEIGHT {
            return t;
        }
    }
    t_max
}

/// Checks whether a ray hits any pillar in the colonnade lattice along [0.04, t_max].
/// Uses coarse parametric marching with exact analytical 2x2 neighborhood cylinder tests.
pub fn trace_colonnade_pillars(ro: Vec3, rd: Vec3, t_max: f32, active_ranks: i32) -> f32 {
    let mut best_t = t_max;
    let steps = 16;
    let march_limit = t_max.min(26.0);
    let dt = march_limit / steps as f32;

    for s in 0..steps {
        let t_sample = (s as f32 + 0.5) * dt;
        if t_sample >= best_t {
            break;
        }
        let px = ro.x + rd.x * t_sample;
        let pz = ro.z + rd.z * t_sample;
        let py = ro.y + rd.y * t_sample;
        if py < -0.5 || py > PILLAR_HEIGHT + 0.8 {
            continue;
        }

        let side = if px >= 0.0 { 1.0_f32 } else { -1.0_f32 };
        let rank_f = (px.abs() - PILLAR_FIRST_X) / PILLAR_STEP_X;
        let r0 = (rank_f.floor() as i32).clamp(0, active_ranks - 1);
        let row_f = (pz - PILLAR_START_Z) / PILLAR_STEP_Z - 0.5;
        let z0 = (row_f.floor() as i32).clamp(0, PILLAR_ROWS - 1);

        for dr in 0..=1 {
            let rk = r0 + dr;
            if rk < 0 || rk >= active_ranks {
                continue;
            }
            let cx = side * (PILLAR_FIRST_X + rk as f32 * PILLAR_STEP_X);
            for dz in 0..=1 {
                let rw = z0 + dz;
                if rw < 0 || rw >= PILLAR_ROWS {
                    continue;
                }
                let cz = PILLAR_START_Z + (rw as f32 + 0.5) * PILLAR_STEP_Z;
                let hit = intersect_pillar_cylinder(ro, rd, cx, cz, PILLAR_RADIUS, best_t);
                if hit < best_t {
                    best_t = hit;
                }
            }
        }
    }
    best_t
}

/// Evaluates analytical radiance along a single indirect GI ray inside the architectural hall.
/// Matches WGSL `eval_gi_ray` identically.
pub fn eval_gi_ray(ro: Vec3, rd: Vec3, active_ranks: i32) -> Vec3 {
    let mut t_hit = 100.0_f32;
    let mut hit_kind = 0u32; // 1=floor, 2=ceiling, 3=north, 4=south, 5=east/west

    // Floor y = 0
    if rd.y < -1e-4 {
        let t = -ro.y / rd.y;
        if t > 0.02 && t < t_hit {
            t_hit = t;
            hit_kind = 1;
        }
    }
    // Ceiling y = 12
    if rd.y > 1e-4 {
        let t = (HALL_HEIGHT - ro.y) / rd.y;
        if t > 0.02 && t < t_hit {
            t_hit = t;
            hit_kind = 2;
        }
    }
    // Walls z = +-30
    if rd.z < -1e-4 {
        let t = (-HALL_HALF_EXTENT - ro.z) / rd.z;
        if t > 0.02 && t < t_hit {
            t_hit = t;
            hit_kind = 3;
        }
    } else if rd.z > 1e-4 {
        let t = (HALL_HALF_EXTENT - ro.z) / rd.z;
        if t > 0.02 && t < t_hit {
            t_hit = t;
            hit_kind = 4;
        }
    }
    // Walls x = +-30
    if rd.x.abs() > 1e-4 {
        let target_x = if rd.x > 0.0 {
            HALL_HALF_EXTENT
        } else {
            -HALL_HALF_EXTENT
        };
        let t = (target_x - ro.x) / rd.x;
        if t > 0.02 && t < t_hit {
            t_hit = t;
            hit_kind = 5;
        }
    }

    // Check colonnade pillars closer than room shell
    let t_pillar = trace_colonnade_pillars(ro, rd, t_hit, active_ranks);
    if t_pillar < t_hit {
        let hit_p = ro + rd * t_pillar;
        // Columns nearer the sunlit central nave bounce warmer bright light; deep aisle columns are darker
        let nave_glow = (-hit_p.x.abs() * 0.14).exp();
        let height_grad = (hit_p.y / PILLAR_HEIGHT).clamp(0.0, 1.0);
        return Vec3::new(0.24, 0.22, 0.21) * (0.48 + 0.72 * nave_glow) * (0.65 + 0.45 * height_grad);
    }

    let hp = ro + rd * t_hit;
    match hit_kind {
        1 => {
            // Sunlit nave floor creates warm second-bounce upward illumination
            let nave_strip = (1.0 - (hp.x.abs() / 4.2).clamp(0.0, 1.0)).powf(1.5);
            let bay = ((hp.z + 30.0) / 8.5).fract();
            let sun_patch = if bay > 0.18 && bay < 0.82 { 1.0 } else { 0.35 };
            let dark_floor = Vec3::new(0.22, 0.20, 0.19);
            let sunlit_bounce = Vec3::new(0.86, 0.72, 0.52);
            dark_floor.lerp(sunlit_bounce, nave_strip * sun_patch)
        }
        2 => {
            // Periodic vaulted skylight apertures along the central nave
            let bay = ((hp.z + 30.0) / 8.5).fract();
            if hp.x.abs() < 3.1 && bay > 0.18 && bay < 0.82 {
                // Direct sky aperture radiance (cool azure + warm sun tint)
                Vec3::new(1.55, 1.62, 1.85)
            } else {
                // Shaded coffered ceiling
                Vec3::new(0.14, 0.14, 0.17)
            }
        }
        3 => {
            // North sanctuary wall: warm amber/terracotta architectural bounce
            let h = (hp.y / HALL_HEIGHT).clamp(0.0, 1.0);
            Vec3::new(0.76, 0.42, 0.22) * (0.55 + 0.45 * h)
        }
        4 => {
            // South entrance wall: cool slate-cobalt architectural bounce
            let h = (hp.y / HALL_HEIGHT).clamp(0.0, 1.0);
            Vec3::new(0.24, 0.44, 0.76) * (0.55 + 0.45 * h)
        }
        _ => {
            // East/West outer aisle walls
            Vec3::new(0.26, 0.25, 0.27)
        }
    }
}

/// Evaluates 8-ray hemisphere-gathered colonnade GI + skylight shafts around `normal`.
/// Identical to WGSL `eval_colonnade_gi`.
pub fn eval_colonnade_gi(world_pos: Vec3, normal: Vec3, active_ranks: i32) -> Vec3 {
    let n = normal.normalize_or_zero();
    let up = if n.y.abs() < 0.92 { Vec3::Y } else { Vec3::X };
    let tangent = up.cross(n).normalize_or_zero();
    let bitangent = n.cross(tangent);

    // 8 deterministic cosine-weighted hemisphere directions (2 rings of 4)
    let dirs_local: [(f32, f32, f32); 8] = [
        (0.38, 0.00, 0.925),
        (-0.38, 0.00, 0.925),
        (0.00, 0.38, 0.925),
        (0.00, -0.38, 0.925),
        (0.62, 0.62, 0.48),
        (-0.62, 0.62, 0.48),
        (-0.62, -0.62, 0.48),
        (0.62, -0.62, 0.48),
    ];

    let origin = world_pos + n * 0.06;
    let mut acc = Vec3::ZERO;
    for (lx, ly, lz) in dirs_local {
        let rd = (tangent * lx + bitangent * ly + n * lz).normalize();
        acc += eval_gi_ray(origin, rd, active_ranks);
    }
    acc * 0.125
}

/// Full ground-truth Teacher GI field combining the Neural Teacher MLP and ray-traced colonnade GI.
/// Evaluated identically on CPU during offline Radiance Cascades baking and on GPU in Mode 1 (Reference).
pub fn eval_ground_truth_gi(
    mlp: &TeacherMlp,
    bounds: &WorldBounds,
    env_light_dir: Vec3,
    world_pos: Vec3,
    normal: Vec3,
    view_dir: Vec3,
    active_ranks: i32,
) -> Vec3 {
    let pos_norm = bounds.world_to_mlp_norm(world_pos);
    let neural = mlp.evaluate(pos_norm, normal, view_dir, env_light_dir);
    let geometric = eval_colonnade_gi(world_pos, normal, active_ranks);
    (neural * 0.42 + geometric * 0.78).max(Vec3::ZERO)
}

/// Convenience helper for 2D pillar center coordinates.
#[inline]
pub fn pillar_center_xz(side: f32, rank: i32, row: i32) -> Vec2 {
    Vec2::new(
        side * (PILLAR_FIRST_X + rank as f32 * PILLAR_STEP_X),
        PILLAR_START_Z + (row as f32 + 0.5) * PILLAR_STEP_Z,
    )
}
