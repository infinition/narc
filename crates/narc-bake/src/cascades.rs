use glam::{Vec2, Vec3};
use narc_core::{
    decode_octahedral, eval_colonnade_gi, eval_ground_truth_gi, grid_index_5d, sample_grid_5d,
    sample_grid_5d_oct, CacheConfig, CascadeLevelSpec, TeacherMlp,
};
use rayon::prelude::*;

/// Default baked colonnade depth (8 ranks per side = 512 pillars).
pub const BAKE_ACTIVE_RANKS: i32 = 8;

/// Regular tetrahedron unit directions on the sphere for unbiased directional averaging.
fn tetra_directions() -> [Vec3; 4] {
    let inv_sqrt3 = 1.0 / 3.0_f32.sqrt();
    [
        Vec3::new(inv_sqrt3, inv_sqrt3, inv_sqrt3),
        Vec3::new(inv_sqrt3, -inv_sqrt3, -inv_sqrt3),
        Vec3::new(-inv_sqrt3, inv_sqrt3, -inv_sqrt3),
        Vec3::new(-inv_sqrt3, -inv_sqrt3, inv_sqrt3),
    ]
}

#[inline]
fn cell_coord(i: u32, dim: u32) -> f32 {
    if dim <= 1 {
        0.5
    } else {
        i as f32 / (dim - 1) as f32
    }
}

/// Evaluates view-averaged ground-truth diffuse GI: 0.42 * mean_v[MLP] + 0.78 * Raytraced_Colonnade_GI.
#[inline]
fn eval_diffuse_ground_truth(
    mlp: &TeacherMlp,
    config: &CacheConfig,
    world_pos: Vec3,
    pos_norm: Vec3,
    normal: Vec3,
    env_light: Vec3,
) -> Vec3 {
    let dirs = tetra_directions();
    let mut neural_acc = Vec3::ZERO;
    for v in dirs {
        neural_acc += mlp.evaluate(pos_norm, normal, v, env_light);
    }
    let neural_mean = neural_acc * 0.25;
    let geometric = eval_colonnade_gi(world_pos, normal, BAKE_ACTIVE_RANKS);
    let _ = config;
    (neural_mean * 0.42 + geometric * 0.78).max(Vec3::ZERO)
}

fn bake_single_diffuse_grid(
    config: &CacheConfig,
    spec: &CascadeLevelSpec,
    mlp: &TeacherMlp,
    subtract_base: Option<(&[[f32; 4]], usize, &CascadeLevelSpec)>,
) -> Vec<[f32; 4]> {
    let nx = spec.spatial_dims[0];
    let ny = spec.spatial_dims[1];
    let nz = spec.spatial_dims[2];
    let ang = spec.angular_res;
    let env_light = Vec3::from_array(config.env_light_dir);
    let spatial_total = (nx * ny * nz) as usize;
    let ang_total = (ang * ang) as usize;

    let mut out = vec![[0.0_f32; 4]; spec.entry_count()];

    out.par_chunks_mut(ang_total)
        .enumerate()
        .for_each(|(spatial_idx, chunk)| {
            let ix = (spatial_idx as u32) % nx;
            let iy = ((spatial_idx as u32) / nx) % ny;
            let iz = (spatial_idx as u32) / (nx * ny);

            let uvw = Vec3::new(
                cell_coord(ix, nx),
                cell_coord(iy, ny),
                cell_coord(iz, nz),
            );
            let world_pos = config.bounds.unit_to_world(uvw);
            let pos_norm = uvw * 2.0 - Vec3::ONE;

            for iv in 0..ang {
                let ov = cell_coord(iv, ang);
                for iu in 0..ang {
                    let ou = cell_coord(iu, ang);
                    let oct = Vec2::new(ou, ov);
                    let normal = decode_octahedral(oct);
                    let mut val = eval_diffuse_ground_truth(
                        mlp, config, world_pos, pos_norm, normal, env_light,
                    );

                    if let Some((base_data, base_offset, base_spec)) = subtract_base {
                        let base_val =
                            sample_grid_5d_oct(base_data, base_offset, base_spec, uvw, oct);
                        val -= base_val;
                    }

                    let local_idx = (iv * ang + iu) as usize;
                    chunk[local_idx] = [val.x, val.y, val.z, 0.0];
                }
            }
        });

    debug_assert_eq!(spatial_total * ang_total, out.len());
    out
}

/// Bakes Cascade 2: coarse spatial x fine angular (16x16) view-dependent residual over oct(view_dir).
fn bake_view_residual_cascade(
    config: &CacheConfig,
    spec: &CascadeLevelSpec,
    mlp: &TeacherMlp,
    c0_data: &[[f32; 4]],
    c0_spec: &CascadeLevelSpec,
    c1_data: &[[f32; 4]],
    c1_spec: &CascadeLevelSpec,
) -> Vec<[f32; 4]> {
    let nx = spec.spatial_dims[0];
    let ny = spec.spatial_dims[1];
    let nz = spec.spatial_dims[2];
    let ang = spec.angular_res;
    let env_light = Vec3::from_array(config.env_light_dir);
    let ang_total = (ang * ang) as usize;
    let normals = tetra_directions();

    let mut out = vec![[0.0_f32; 4]; spec.entry_count()];

    out.par_chunks_mut(ang_total)
        .enumerate()
        .for_each(|(spatial_idx, chunk)| {
            let ix = (spatial_idx as u32) % nx;
            let iy = ((spatial_idx as u32) / nx) % ny;
            let iz = (spatial_idx as u32) / (nx * ny);

            let uvw = Vec3::new(
                cell_coord(ix, nx),
                cell_coord(iy, ny),
                cell_coord(iz, nz),
            );
            let world_pos = config.bounds.unit_to_world(uvw);

            let mut base_at_n = [Vec3::ZERO; 4];
            for (k, &n) in normals.iter().enumerate() {
                base_at_n[k] = sample_grid_5d(c0_data, 0, c0_spec, uvw, n)
                    + sample_grid_5d(c1_data, 0, c1_spec, uvw, n);
            }

            for iv in 0..ang {
                let ov = cell_coord(iv, ang);
                for iu in 0..ang {
                    let ou = cell_coord(iu, ang);
                    let view_dir = decode_octahedral(Vec2::new(ou, ov));

                    let mut residual = Vec3::ZERO;
                    for (k, &n) in normals.iter().enumerate() {
                        let teacher = eval_ground_truth_gi(
                            mlp,
                            &config.bounds,
                            env_light,
                            world_pos,
                            n,
                            view_dir,
                            BAKE_ACTIVE_RANKS,
                        );
                        residual += teacher - base_at_n[k];
                    }
                    residual *= 0.25;

                    let local_idx = (iv * ang + iu) as usize;
                    chunk[local_idx] = [residual.x, residual.y, residual.z, 0.0];
                }
            }
        });

    debug_assert_eq!(
        grid_index_5d(spec, nx - 1, ny - 1, nz - 1, ang - 1, ang - 1),
        out.len() - 1
    );
    out
}

/// Bakes the 3-level Radiance Cascades into one contiguous buffer.
pub fn bake_radiance_cascades(config: &CacheConfig, mlp: &TeacherMlp) -> Vec<[f32; 4]> {
    let c0_spec = &config.cascades[0];
    let c1_spec = &config.cascades[1];
    let c2_spec = &config.cascades[2];

    let c0 = bake_single_diffuse_grid(config, c0_spec, mlp, None);
    let c1 = bake_single_diffuse_grid(config, c1_spec, mlp, Some((&c0, 0, c0_spec)));
    let c2 = bake_view_residual_cascade(config, c2_spec, mlp, &c0, c0_spec, &c1, c1_spec);

    let mut combined = Vec::with_capacity(c0.len() + c1.len() + c2.len());
    combined.extend_from_slice(&c0);
    combined.extend_from_slice(&c1);
    combined.extend_from_slice(&c2);
    combined
}

/// Bakes the single Uniform 5D Grid baseline for VRAM and PSNR comparison.
pub fn bake_uniform_grid(config: &CacheConfig, mlp: &TeacherMlp) -> Vec<[f32; 4]> {
    bake_single_diffuse_grid(config, &config.uniform_grid, mlp, None)
}
