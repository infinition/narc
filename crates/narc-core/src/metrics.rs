use serde::{Deserialize, Serialize};

/// Computes mean squared error between two RGBA8 images (RGB channels normalized to [0, 1]).
pub fn compute_mse_rgba8(reference: &[u8], candidate: &[u8]) -> f64 {
    assert_eq!(reference.len(), candidate.len());
    assert_eq!(reference.len() % 4, 0);
    let pixel_count = reference.len() / 4;
    if pixel_count == 0 {
        return 0.0;
    }

    let mut sum_sq = 0.0_f64;
    for i in 0..pixel_count {
        let base = i * 4;
        for c in 0..3 {
            let r = reference[base + c] as f64 / 255.0;
            let t = candidate[base + c] as f64 / 255.0;
            let diff = r - t;
            sum_sq += diff * diff;
        }
    }
    sum_sq / (pixel_count as f64 * 3.0)
}

/// Computes PSNR in decibels (dB) between two RGBA8 images.
pub fn compute_psnr_rgba8(reference: &[u8], candidate: &[u8]) -> f64 {
    let mse = compute_mse_rgba8(reference, candidate);
    if mse <= 1e-12 {
        return 99.99;
    }
    10.0 * (1.0 / mse).log10()
}

/// Computes PSNR in decibels (dB) between two linear RGB float buffers in [0, 1].
pub fn compute_psnr_rgb_f32(reference: &[[f32; 3]], candidate: &[[f32; 3]]) -> f64 {
    assert_eq!(reference.len(), candidate.len());
    if reference.is_empty() {
        return 99.99;
    }
    let mut sum_sq = 0.0_f64;
    for (r, t) in reference.iter().zip(candidate.iter()) {
        for c in 0..3 {
            let diff = (r[c].clamp(0.0, 1.0) as f64) - (t[c].clamp(0.0, 1.0) as f64);
            sum_sq += diff * diff;
        }
    }
    let mse = sum_sq / (reference.len() as f64 * 3.0);
    if mse <= 1e-12 {
        return 99.99;
    }
    10.0 * (1.0 / mse).log10()
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct PassTimingsMs {
    pub gbuffer_ms: f64,
    pub radiance_ms: f64,
    pub composite_ms: f64,
    pub total_ms: f64,
    pub gpu_timestamps_used: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TimingSummary {
    pub mean_ms: f64,
    pub median_ms: f64,
    pub p95_ms: f64,
    pub fps: f64,
}

impl TimingSummary {
    pub fn from_samples(samples: &[f64]) -> Self {
        if samples.is_empty() {
            return Self {
                mean_ms: 0.0,
                median_ms: 0.0,
                p95_ms: 0.0,
                fps: 0.0,
            };
        }
        let mut sorted = samples.to_vec();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let mean_ms = sorted.iter().sum::<f64>() / sorted.len() as f64;
        let median_ms = sorted[sorted.len() / 2];
        let p95_idx = ((sorted.len() as f64 * 0.95) as usize).min(sorted.len() - 1);
        let p95_ms = sorted[p95_idx];
        let fps = if mean_ms > 1e-6 { 1000.0 / mean_ms } else { 0.0 };
        Self {
            mean_ms,
            median_ms,
            p95_ms,
            fps,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn psnr_identical_images_is_capped_high() {
        let img = vec![128u8, 64, 200, 255, 30, 90, 150, 255];
        let psnr = compute_psnr_rgba8(&img, &img);
        assert!(psnr > 90.0);
    }

    #[test]
    fn psnr_known_error_matches_formula() {
        // Difference of 1/255 on all RGB channels -> MSE = (1/255)^2 -> PSNR = 20*log10(255) ~= 48.1308 dB
        let a = vec![100u8, 100, 100, 255, 50, 50, 50, 255];
        let b = vec![101u8, 101, 101, 255, 51, 51, 51, 255];
        let psnr = compute_psnr_rgba8(&a, &b);
        let expected = 20.0 * 255.0_f64.log10();
        assert!((psnr - expected).abs() < 1e-4, "psnr={} expected={}", psnr, expected);
    }

    #[test]
    fn psnr_f32_matches_expected() {
        let a = [[0.5f32, 0.5, 0.5]; 4];
        let b = [[0.6f32, 0.6, 0.6]; 4];
        // diff = 0.1 -> mse = 0.01 -> PSNR = 20.0 dB
        let psnr = compute_psnr_rgb_f32(&a, &b);
        assert!((psnr - 20.0).abs() < 1e-3, "psnr={}", psnr);
    }
}
