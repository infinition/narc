use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

use anyhow::{bail, Context, Result};
use bytemuck::{Pod, Zeroable};
use glam::{Vec2, Vec3};

use crate::config::{CacheConfig, CascadeLevelSpec};
use crate::fp16::pack_rgba16f;
use crate::octahedral::encode_octahedral;

const CACHE_MAGIC: &[u8; 8] = b"NARCRC01";

/// GPU-aligned descriptor for a single 5D radiance grid (3D spatial x 2D octahedral angular).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GridLevelGpu {
    /// [nx, ny, nz, angular_res]
    pub dims: [u32; 4],
    /// [base_offset_in_vec4, mode_flags, pad0, pad1]
    pub meta: [u32; 4],
}

/// GPU uniform buffer describing world bounds and all cascade + uniform grid descriptors.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct CacheHeaderGpu {
    pub bounds_min: [f32; 4],
    pub bounds_max: [f32; 4],
    pub env_light_dir: [f32; 4],
    pub cascades: [GridLevelGpu; 3],
    pub uniform_grid: GridLevelGpu,
}

impl CacheHeaderGpu {
    pub fn from_config(cfg: &CacheConfig) -> Self {
        let mut offset = 0u32;
        let mut cascades = [GridLevelGpu::zeroed(); 3];
        for (i, spec) in cfg.cascades.iter().enumerate() {
            cascades[i] = GridLevelGpu {
                dims: [
                    spec.spatial_dims[0],
                    spec.spatial_dims[1],
                    spec.spatial_dims[2],
                    spec.angular_res,
                ],
                meta: [offset, i as u32, 0, 0],
            };
            offset += spec.entry_count() as u32;
        }
        let uniform_grid = GridLevelGpu {
            dims: [
                cfg.uniform_grid.spatial_dims[0],
                cfg.uniform_grid.spatial_dims[1],
                cfg.uniform_grid.spatial_dims[2],
                cfg.uniform_grid.angular_res,
            ],
            meta: [0, 0, 0, 0],
        };

        Self {
            bounds_min: [cfg.bounds.min[0], cfg.bounds.min[1], cfg.bounds.min[2], 0.0],
            bounds_max: [cfg.bounds.max[0], cfg.bounds.max[1], cfg.bounds.max[2], 0.0],
            env_light_dir: [
                cfg.env_light_dir[0],
                cfg.env_light_dir[1],
                cfg.env_light_dir[2],
                0.0,
            ],
            cascades,
            uniform_grid,
        }
    }
}

/// Computes the flat 1D index into a 5D radiance grid (matching WGSL `grid_index_5d`).
#[inline]
pub fn grid_index_5d(
    spec: &CascadeLevelSpec,
    ix: u32,
    iy: u32,
    iz: u32,
    iu: u32,
    iv: u32,
) -> usize {
    let nx = spec.spatial_dims[0] as usize;
    let ny = spec.spatial_dims[1] as usize;
    let ang = spec.angular_res as usize;
    let spatial_idx = (iz as usize * ny + iy as usize) * nx + ix as usize;
    let angular_idx = iv as usize * ang + iu as usize;
    spatial_idx * (ang * ang) + angular_idx
}

/// 5D multilinear interpolation (trilinear in 3D space x bilinear in 2D octahedral angle).
/// Matches WGSL `sample_grid_5d` identically.
pub fn sample_grid_5d(
    data: &[[f32; 4]],
    base_offset: usize,
    spec: &CascadeLevelSpec,
    uvw: Vec3,
    dir: Vec3,
) -> Vec3 {
    let oct = encode_octahedral(dir);
    sample_grid_5d_oct(data, base_offset, spec, uvw, oct)
}

pub fn sample_grid_5d_oct(
    data: &[[f32; 4]],
    base_offset: usize,
    spec: &CascadeLevelSpec,
    uvw: Vec3,
    oct: Vec2,
) -> Vec3 {
    let nx = spec.spatial_dims[0];
    let ny = spec.spatial_dims[1];
    let nz = spec.spatial_dims[2];
    let ang = spec.angular_res;

    let fx = uvw.x.clamp(0.0, 1.0) * (nx - 1) as f32;
    let fy = uvw.y.clamp(0.0, 1.0) * (ny - 1) as f32;
    let fz = uvw.z.clamp(0.0, 1.0) * (nz - 1) as f32;
    let fu = oct.x.clamp(0.0, 1.0) * (ang - 1) as f32;
    let fv = oct.y.clamp(0.0, 1.0) * (ang - 1) as f32;

    let x0 = (fx.floor() as u32).min(nx - 1);
    let y0 = (fy.floor() as u32).min(ny - 1);
    let z0 = (fz.floor() as u32).min(nz - 1);
    let u0 = (fu.floor() as u32).min(ang - 1);
    let v0 = (fv.floor() as u32).min(ang - 1);

    let x1 = (x0 + 1).min(nx - 1);
    let y1 = (y0 + 1).min(ny - 1);
    let z1 = (z0 + 1).min(nz - 1);
    let u1 = (u0 + 1).min(ang - 1);
    let v1 = (v0 + 1).min(ang - 1);

    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;
    let tz = fz - z0 as f32;
    let tu = fu - u0 as f32;
    let tv = fv - v0 as f32;

    let sample_ang = |ix: u32, iy: u32, iz: u32| -> Vec3 {
        let c00 = Vec3::from_slice(&data[base_offset + grid_index_5d(spec, ix, iy, iz, u0, v0)][..3]);
        let c10 = Vec3::from_slice(&data[base_offset + grid_index_5d(spec, ix, iy, iz, u1, v0)][..3]);
        let c01 = Vec3::from_slice(&data[base_offset + grid_index_5d(spec, ix, iy, iz, u0, v1)][..3]);
        let c11 = Vec3::from_slice(&data[base_offset + grid_index_5d(spec, ix, iy, iz, u1, v1)][..3]);
        let c0 = c00.lerp(c10, tu);
        let c1 = c01.lerp(c11, tu);
        c0.lerp(c1, tv)
    };

    let c000 = sample_ang(x0, y0, z0);
    let c100 = sample_ang(x1, y0, z0);
    let c010 = sample_ang(x0, y1, z0);
    let c110 = sample_ang(x1, y1, z0);
    let c001 = sample_ang(x0, y0, z1);
    let c101 = sample_ang(x1, y0, z1);
    let c011 = sample_ang(x0, y1, z1);
    let c111 = sample_ang(x1, y1, z1);

    let c00 = c000.lerp(c100, tx);
    let c10 = c010.lerp(c110, tx);
    let c01 = c001.lerp(c101, tx);
    let c11 = c011.lerp(c111, tx);

    let c0 = c00.lerp(c10, ty);
    let c1 = c01.lerp(c11, ty);
    c0.lerp(c1, tz)
}

#[derive(Debug, Clone)]
pub struct BakedTextures {
    pub size: u32,
    pub albedo_rgba8: Vec<u8>,
    pub normal_rgba8: Vec<u8>,
    pub roughness_rgba8: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct BakedCacheBundle {
    pub config: CacheConfig,
    pub config_hash: String,
    pub textures: BakedTextures,
    /// Contiguous buffer holding Cascade 0, Cascade 1, Cascade 2 sequentially.
    pub cascades_data: Vec<[f32; 4]>,
    /// Uniform 5D grid baseline.
    pub uniform_data: Vec<[f32; 4]>,
}

impl BakedCacheBundle {
    pub fn cascades_offset(&self, level: usize) -> usize {
        let mut off = 0usize;
        for i in 0..level {
            off += self.config.cascades[i].entry_count();
        }
        off
    }

    pub fn evaluate_cascades(&self, world_pos: Vec3, normal: Vec3, view_dir: Vec3) -> Vec3 {
        let uvw = self.config.bounds.world_to_unit(world_pos);
        let c0 = sample_grid_5d(
            &self.cascades_data,
            self.cascades_offset(0),
            &self.config.cascades[0],
            uvw,
            normal,
        );
        let c1 = sample_grid_5d(
            &self.cascades_data,
            self.cascades_offset(1),
            &self.config.cascades[1],
            uvw,
            normal,
        );
        let c2 = sample_grid_5d(
            &self.cascades_data,
            self.cascades_offset(2),
            &self.config.cascades[2],
            uvw,
            view_dir,
        );
        (c0 + c1 + c2).max(Vec3::ZERO)
    }

    pub fn evaluate_uniform(&self, world_pos: Vec3, normal: Vec3) -> Vec3 {
        let uvw = self.config.bounds.world_to_unit(world_pos);
        sample_grid_5d(
            &self.uniform_data,
            0,
            &self.config.uniform_grid,
            uvw,
            normal,
        )
        .max(Vec3::ZERO)
    }

    /// Packs a 5D radiance grid into a tiled 3D Rgba16Float (FP16) texture upload buffer.
    /// Layout: width = nx * ang, height = ny * ang, depth = nz.
    /// Each angular bin (iu, iv) occupies a contiguous (nx, ny, nz) sub-volume for hardware trilinear filtering.
    pub fn pack_level_rgba16f_3d(
        data: &[[f32; 4]],
        base_offset: usize,
        spec: &CascadeLevelSpec,
    ) -> (u32, u32, u32, Vec<u16>) {
        let nx = spec.spatial_dims[0] as usize;
        let ny = spec.spatial_dims[1] as usize;
        let nz = spec.spatial_dims[2] as usize;
        let ang = spec.angular_res as usize;

        let tex_w = nx * ang;
        let tex_h = ny * ang;
        let mut out = vec![0u16; tex_w * tex_h * nz * 4];

        for iz in 0..nz {
            for iv in 0..ang {
                for iy in 0..ny {
                    let y = iv * ny + iy;
                    let row_base = (iz * tex_h + y) * tex_w;
                    for iu in 0..ang {
                        for ix in 0..nx {
                            let x = iu * nx + ix;
                            let src_idx = base_offset
                                + grid_index_5d(
                                    spec,
                                    ix as u32,
                                    iy as u32,
                                    iz as u32,
                                    iu as u32,
                                    iv as u32,
                                );
                            let packed = pack_rgba16f(data[src_idx]);
                            let dst = (row_base + x) * 4;
                            out[dst..dst + 4].copy_from_slice(&packed);
                        }
                    }
                }
            }
        }

        (tex_w as u32, tex_h as u32, nz as u32, out)
    }

    pub fn save_to_file(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let file = File::create(path)
            .with_context(|| format!("failed to create cache file {}", path.display()))?;
        let mut w = BufWriter::new(file);

        w.write_all(CACHE_MAGIC)?;
        let hash_bytes = self.config_hash.as_bytes();
        w.write_all(&(hash_bytes.len() as u32).to_le_bytes())?;
        w.write_all(hash_bytes)?;

        w.write_all(&self.textures.size.to_le_bytes())?;
        w.write_all(&self.textures.albedo_rgba8)?;
        w.write_all(&self.textures.normal_rgba8)?;
        w.write_all(&self.textures.roughness_rgba8)?;

        w.write_all(&(self.cascades_data.len() as u64).to_le_bytes())?;
        w.write_all(bytemuck::cast_slice(&self.cascades_data))?;

        w.write_all(&(self.uniform_data.len() as u64).to_le_bytes())?;
        w.write_all(bytemuck::cast_slice(&self.uniform_data))?;

        w.flush()?;
        Ok(())
    }

    pub fn load_from_file(path: &Path, expected_config: &CacheConfig) -> Result<Self> {
        let file = File::open(path)
            .with_context(|| format!("failed to open cache file {}", path.display()))?;
        let mut r = BufReader::new(file);

        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != CACHE_MAGIC {
            bail!("invalid cache file magic");
        }

        let mut len_buf = [0u8; 4];
        r.read_exact(&mut len_buf)?;
        let hash_len = u32::from_le_bytes(len_buf) as usize;
        let mut hash_bytes = vec![0u8; hash_len];
        r.read_exact(&mut hash_bytes)?;
        let stored_hash = String::from_utf8(hash_bytes)?;
        let expected_hash = expected_config.config_hash();
        if stored_hash != expected_hash {
            bail!(
                "cache config hash mismatch: stored={} expected={}",
                stored_hash,
                expected_hash
            );
        }

        r.read_exact(&mut len_buf)?;
        let tex_size = u32::from_le_bytes(len_buf);
        if tex_size != expected_config.texture_size {
            bail!("cache texture size mismatch");
        }
        let tex_bytes = (tex_size as usize) * (tex_size as usize) * 4;
        let mut albedo_rgba8 = vec![0u8; tex_bytes];
        let mut normal_rgba8 = vec![0u8; tex_bytes];
        let mut roughness_rgba8 = vec![0u8; tex_bytes];
        r.read_exact(&mut albedo_rgba8)?;
        r.read_exact(&mut normal_rgba8)?;
        r.read_exact(&mut roughness_rgba8)?;

        let mut count_buf = [0u8; 8];
        r.read_exact(&mut count_buf)?;
        let cascades_len = u64::from_le_bytes(count_buf) as usize;
        if cascades_len != expected_config.cascades_total_entries() {
            bail!("cache cascades entry count mismatch");
        }
        let mut cascades_data = vec![[0.0_f32; 4]; cascades_len];
        r.read_exact(bytemuck::cast_slice_mut(&mut cascades_data))?;

        r.read_exact(&mut count_buf)?;
        let uniform_len = u64::from_le_bytes(count_buf) as usize;
        if uniform_len != expected_config.uniform_grid.entry_count() {
            bail!("cache uniform entry count mismatch");
        }
        let mut uniform_data = vec![[0.0_f32; 4]; uniform_len];
        r.read_exact(bytemuck::cast_slice_mut(&mut uniform_data))?;

        Ok(Self {
            config: expected_config.clone(),
            config_hash: stored_hash,
            textures: BakedTextures {
                size: tex_size,
                albedo_rgba8,
                normal_rgba8,
                roughness_rgba8,
            },
            cascades_data,
            uniform_data,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_index_5d_is_bijective_and_in_bounds() {
        let spec = CascadeLevelSpec {
            spatial_dims: [4, 3, 5],
            angular_res: 4,
        };
        let total = spec.entry_count();
        let mut seen = vec![false; total];
        for iz in 0..spec.spatial_dims[2] {
            for iy in 0..spec.spatial_dims[1] {
                for ix in 0..spec.spatial_dims[0] {
                    for iv in 0..spec.angular_res {
                        for iu in 0..spec.angular_res {
                            let idx = grid_index_5d(&spec, ix, iy, iz, iu, iv);
                            assert!(idx < total);
                            assert!(!seen[idx], "duplicate index {}", idx);
                            seen[idx] = true;
                        }
                    }
                }
            }
        }
        assert!(seen.iter().all(|&v| v));
    }

    #[test]
    fn multilinear_sampling_reproduces_linear_field() {
        let spec = CascadeLevelSpec {
            spatial_dims: [4, 4, 4],
            angular_res: 4,
        };
        let mut data = vec![[0.0_f32; 4]; spec.entry_count()];
        for iz in 0..4 {
            for iy in 0..4 {
                for ix in 0..4 {
                    let fx = ix as f32 / 3.0;
                    let fy = iy as f32 / 3.0;
                    let fz = iz as f32 / 3.0;
                    for iv in 0..4 {
                        for iu in 0..4 {
                            let fu = iu as f32 / 3.0;
                            let fv = iv as f32 / 3.0;
                            let idx = grid_index_5d(&spec, ix, iy, iz, iu, iv);
                            data[idx] = [fx + 0.5 * fu, fy + 0.5 * fv, fz, 1.0];
                        }
                    }
                }
            }
        }
        let uvw = Vec3::new(0.27, 0.63, 0.81);
        let oct = Vec2::new(0.42, 0.77);
        let val = sample_grid_5d_oct(&data, 0, &spec, uvw, oct);
        assert!((val.x - (uvw.x + 0.5 * oct.x)).abs() < 1e-4);
        assert!((val.y - (uvw.y + 0.5 * oct.y)).abs() < 1e-4);
        assert!((val.z - uvw.z).abs() < 1e-4);
    }

    #[test]
    fn gpu_header_alignment() {
        assert_eq!(std::mem::size_of::<GridLevelGpu>(), 32);
        assert_eq!(std::mem::size_of::<CacheHeaderGpu>() % 16, 0);
    }
}
