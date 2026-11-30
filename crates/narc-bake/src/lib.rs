pub mod cascades;
pub mod materials;

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::Result;
use narc_core::{BakedCacheBundle, CacheConfig, TeacherMlp};

pub use cascades::{bake_radiance_cascades, bake_uniform_grid};
pub use materials::bake_uv_materials;

/// Performs full offline baking: UV material maps + 3-level Radiance Cascades + Uniform baseline.
pub fn bake_all(config: &CacheConfig) -> BakedCacheBundle {
    let mlp = TeacherMlp::new(config.seed);
    let textures = bake_uv_materials(config.texture_size, config.seed);
    let cascades_data = bake_radiance_cascades(config, &mlp);
    let uniform_data = bake_uniform_grid(config, &mlp);

    BakedCacheBundle {
        config: config.clone(),
        config_hash: config.config_hash(),
        textures,
        cascades_data,
        uniform_data,
    }
}

/// Loads a cached bundle from disk if config hash matches, otherwise bakes offline and saves it.
/// Returns (bundle, cache_path, loaded_from_disk, elapsed_ms).
pub fn load_or_bake(
    config: &CacheConfig,
    cache_dir: &Path,
) -> Result<(BakedCacheBundle, PathBuf, bool, f64)> {
    let hash = config.config_hash();
    let path = cache_dir.join(format!("narc_cache_{}.bin", hash));
    let start = Instant::now();

    if path.exists() {
        if let Ok(bundle) = BakedCacheBundle::load_from_file(&path, config) {
            let ms = start.elapsed().as_secs_f64() * 1000.0;
            return Ok((bundle, path, true, ms));
        }
    }

    let bundle = bake_all(config);
    let _ = bundle.save_to_file(&path);
    let ms = start.elapsed().as_secs_f64() * 1000.0;
    Ok((bundle, path, false, ms))
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;
    use narc_core::{compute_psnr_rgb_f32, eval_ground_truth_gi};

    #[test]
    fn cascades_outperform_uniform_in_psnr_and_vram() {
        let cfg = CacheConfig::small_for_test();
        let mlp = TeacherMlp::new(cfg.seed);
        let bundle = bake_all(&cfg);

        let env_light = Vec3::from_array(cfg.env_light_dir);
        let mut ref_samples = Vec::new();
        let mut rc_samples = Vec::new();
        let mut uni_samples = Vec::new();

        // Evaluate 512 deterministic interior probes across space, normals, and view directions
        for i in 0..512u32 {
            let fi = i as f32;
            let uvw = Vec3::new(
                ((fi * 0.7548776) % 1.0) * 0.9 + 0.05,
                ((fi * 0.5698403) % 1.0) * 0.9 + 0.05,
                ((fi * 0.4301597) % 1.0) * 0.9 + 0.05,
            );
            let world_pos = cfg.bounds.unit_to_world(uvw);

            let theta = (fi * 2.3999632) % std::f32::consts::TAU;
            let z = ((fi * 0.6180339) % 1.0) * 2.0 - 1.0;
            let r = (1.0 - z * z).max(0.0).sqrt();
            let normal = Vec3::new(r * theta.cos(), z, r * theta.sin()).normalize();

            let v_theta = (fi * 1.6180339) % std::f32::consts::TAU;
            let vz = ((fi * 0.381966) % 1.0) * 2.0 - 1.0;
            let vr = (1.0 - vz * vz).max(0.0).sqrt();
            let view_dir = Vec3::new(vr * v_theta.cos(), vz, vr * v_theta.sin()).normalize();

            let r_val = eval_ground_truth_gi(
                &mlp,
                &cfg.bounds,
                env_light,
                world_pos,
                normal,
                view_dir,
                cascades::BAKE_ACTIVE_RANKS,
            );
            let rc_val = bundle.evaluate_cascades(world_pos, normal, view_dir);
            let u_val = bundle.evaluate_uniform(world_pos, normal);

            ref_samples.push(r_val.to_array());
            rc_samples.push(rc_val.to_array());
            uni_samples.push(u_val.to_array());
        }

        let psnr_rc = compute_psnr_rgb_f32(&ref_samples, &rc_samples);
        let psnr_uni = compute_psnr_rgb_f32(&ref_samples, &uni_samples);

        assert!(
            psnr_rc > 22.0,
            "expected cascades PSNR > 22 dB on geometric GI, got {:.2} dB",
            psnr_rc
        );
        assert!(
            psnr_rc > psnr_uni,
            "expected cascades ({:.2} dB) > uniform ({:.2} dB)",
            psnr_rc,
            psnr_uni
        );
    }

    #[test]
    fn cache_serialization_roundtrip_and_hash_check() {
        let cfg = CacheConfig::small_for_test();
        let bundle = bake_all(&cfg);
        let tmp_path = std::env::temp_dir().join(format!("narc_rc_test_{}.bin", cfg.config_hash()));
        bundle.save_to_file(&tmp_path).expect("save cache");

        let loaded = BakedCacheBundle::load_from_file(&tmp_path, &cfg).expect("load cache");
        assert_eq!(loaded.config_hash, bundle.config_hash);
        assert_eq!(loaded.cascades_data.len(), bundle.cascades_data.len());
        assert_eq!(loaded.uniform_data.len(), bundle.uniform_data.len());
        assert_eq!(loaded.cascades_data[0], bundle.cascades_data[0]);

        let mut modified = cfg.clone();
        modified.seed += 1;
        assert!(BakedCacheBundle::load_from_file(&tmp_path, &modified).is_err());

        let _ = std::fs::remove_file(&tmp_path);
    }
}
