use std::fs;
use std::path::Path;

use anyhow::Result;
use narc_core::{
    compute_psnr_rgba8, BakedCacheBundle, CameraState, I18n, RenderMode, TimingSummary,
};
use narc_render::{create_headless_device, GpuProfiler, NarcRenderer, RenderParams};
use serde::Serialize;

#[derive(Debug, Serialize)]
pub struct ModeBenchmarkResult {
    pub mode_id: String,
    pub mode_label: String,
    pub gpu_timestamps_used: bool,
    pub mean_gpu_ms: f64,
    pub median_gpu_ms: f64,
    pub p95_gpu_ms: f64,
    pub mean_gbuffer_ms: f64,
    pub mean_radiance_ms: f64,
    pub mean_composite_ms: f64,
    pub fps: f64,
    pub speedup_vs_reference: f64,
    pub cache_vram_mb: f64,
    pub psnr_db: Option<f64>,
}

#[derive(Debug, Serialize)]
pub struct BenchmarkReport {
    pub adapter_name: String,
    pub adapter_backend: String,
    pub width: u32,
    pub height: u32,
    pub frames: usize,
    pub pillar_count: u32,
    pub config_hash: String,
    pub gpu_timestamps_used: bool,
    pub timestamp_period_ns: f64,
    pub baked_uv_textures_mb: f64,
    pub cascades_vram_mb: f64,
    pub uniform_vram_mb: f64,
    pub cache_uploads_per_frame: u32,
    pub results: Vec<ModeBenchmarkResult>,
}

fn deterministic_params(
    mode: RenderMode,
    frame_idx: usize,
    total_frames: usize,
    pillar_count: u32,
) -> RenderParams {
    let denom = total_frames.max(1) as f32;
    let t = (frame_idx as f32 / denom) * 14.0;
    let mut camera = CameraState::default();
    camera.set_from_trajectory(t);
    RenderParams {
        mode,
        pillar_count,
        demodulate: true,
        shadows_enabled: true,
        split_screen: false,
        split_x: 0.5,
        exposure: 1.15,
        heatmap_gain: 12.0,
        light_speed: 0.9,
        time_seconds: t,
        camera,
    }
}

pub fn run_benchmark(
    bundle: &BakedCacheBundle,
    width: u32,
    height: u32,
    frames: usize,
    pillar_count: u32,
    output_json: &Path,
    output_csv: Option<&Path>,
    i18n: &I18n,
) -> Result<()> {
    let ctx = pollster::block_on(create_headless_device())?;
    let backend_str = format!("{:?}", ctx.adapter_info.backend);
    println!(
        "{}",
        i18n.t_fmt(
            "log.adapter_selected",
            &[
                ("name", ctx.adapter_info.name.clone()),
                ("backend", backend_str.clone()),
            ]
        )
    );

    let mut profiler = GpuProfiler::new(&ctx.device, &ctx.queue);
    if profiler.is_gpu_enabled() {
        println!(
            "{}",
            i18n.t_fmt(
                "log.timestamps_enabled",
                &[("period", format!("{:.2}", profiler.timestamp_period_ns()))]
            )
        );
    } else {
        println!("{}", i18n.t("log.timestamps_fallback"));
    }

    let renderer = NarcRenderer::new(
        &ctx.device,
        &ctx.queue,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        width,
        height,
        bundle,
    );

    // Select up to 8 evenly spaced checkpoint frames for exact full-resolution PSNR comparison
    let psnr_sample_count = frames.min(8).max(1);
    let mut psnr_checkpoints = Vec::with_capacity(psnr_sample_count);
    for k in 0..psnr_sample_count {
        let idx = if psnr_sample_count == 1 {
            0
        } else {
            (k * (frames.saturating_sub(1))) / (psnr_sample_count - 1)
        };
        if psnr_checkpoints.last().copied() != Some(idx) {
            psnr_checkpoints.push(idx);
        }
    }

    let modes = [
        (RenderMode::Reference, "reference", i18n.t("bench.mode.reference")),
        (RenderMode::NarcUniform, "narc_uniform", i18n.t("bench.mode.uniform")),
        (RenderMode::NarcCascades, "narc_rc", i18n.t("bench.mode.cascades")),
    ];

    let mut ref_captures: Vec<Vec<u8>> = Vec::new();
    let mut uniform_captures: Vec<Vec<u8>> = Vec::new();
    let mut cascades_captures: Vec<Vec<u8>> = Vec::new();

    struct RawModeRun {
        mode: RenderMode,
        mode_id: &'static str,
        label: String,
        totals: Vec<f64>,
        gbuffers: Vec<f64>,
        radiances: Vec<f64>,
        composites: Vec<f64>,
    }

    let mut runs = Vec::with_capacity(modes.len());
    let warmup_frames = 5usize;

    for (mode, mode_id, label) in modes {
        println!(
            "{}",
            i18n.t_fmt(
                "bench.progress",
                &[("mode", label.clone()), ("frames", frames.to_string())]
            )
        );

        // Warmup frames (excluded from stats)
        for w in 0..warmup_frames {
            let p = deterministic_params(mode, w, frames, pillar_count);
            let _ = renderer.render_offscreen_sync(&ctx.device, &ctx.queue, &p, &mut profiler, false);
        }

        let mut totals = Vec::with_capacity(frames);
        let mut gbuffers = Vec::with_capacity(frames);
        let mut radiances = Vec::with_capacity(frames);
        let mut composites = Vec::with_capacity(frames);

        for f in 0..frames {
            let p = deterministic_params(mode, f, frames, pillar_count);
            let capture = psnr_checkpoints.contains(&f);
            let (timings, img) =
                renderer.render_offscreen_sync(&ctx.device, &ctx.queue, &p, &mut profiler, capture);
            totals.push(timings.total_ms);
            gbuffers.push(timings.gbuffer_ms);
            radiances.push(timings.radiance_ms);
            composites.push(timings.composite_ms);

            if let Some(bytes) = img {
                match mode {
                    RenderMode::Reference => ref_captures.push(bytes),
                    RenderMode::NarcUniform => uniform_captures.push(bytes),
                    RenderMode::NarcCascades => cascades_captures.push(bytes),
                    RenderMode::ErrorHeatmap => {}
                }
            }
        }

        runs.push(RawModeRun {
            mode,
            mode_id,
            label,
            totals,
            gbuffers,
            radiances,
            composites,
        });
    }

    // Compute exact average PSNR across checkpoint frames
    let mean_psnr = |candidates: &[Vec<u8>]| -> f64 {
        if ref_captures.is_empty() || candidates.len() != ref_captures.len() {
            return 0.0;
        }
        let sum: f64 = ref_captures
            .iter()
            .zip(candidates.iter())
            .map(|(r, c)| compute_psnr_rgba8(r, c))
            .sum();
        sum / ref_captures.len() as f64
    };

    let psnr_uniform = mean_psnr(&uniform_captures);
    let psnr_cascades = mean_psnr(&cascades_captures);

    let ref_summary = TimingSummary::from_samples(&runs[0].totals);
    let ref_mean_ms = ref_summary.mean_ms.max(1e-6);

    let cascades_vram_mb = bundle.config.cascades_bytes() as f64 / (1024.0 * 1024.0);
    let uniform_vram_mb = bundle.config.uniform_bytes() as f64 / (1024.0 * 1024.0);
    let textures_mb = bundle.config.textures_bytes() as f64 / (1024.0 * 1024.0);
    let mlp_vram_mb =
        std::mem::size_of::<narc_core::MlpWeightsGpu>() as f64 / (1024.0 * 1024.0);

    let mut results = Vec::with_capacity(runs.len());
    for run in runs {
        let sum_total = TimingSummary::from_samples(&run.totals);
        let mean_gb = run.gbuffers.iter().sum::<f64>() / run.gbuffers.len().max(1) as f64;
        let mean_rad = run.radiances.iter().sum::<f64>() / run.radiances.len().max(1) as f64;
        let mean_comp = run.composites.iter().sum::<f64>() / run.composites.len().max(1) as f64;
        let speedup = ref_mean_ms / sum_total.mean_ms.max(1e-6);

        let (cache_vram_mb, psnr_db) = match run.mode {
            RenderMode::Reference => (mlp_vram_mb, None),
            RenderMode::NarcUniform => (uniform_vram_mb, Some(psnr_uniform)),
            RenderMode::NarcCascades => (cascades_vram_mb, Some(psnr_cascades)),
            RenderMode::ErrorHeatmap => (cascades_vram_mb, None),
        };

        results.push(ModeBenchmarkResult {
            mode_id: run.mode_id.to_string(),
            mode_label: run.label,
            gpu_timestamps_used: profiler.is_gpu_enabled(),
            mean_gpu_ms: sum_total.mean_ms,
            median_gpu_ms: sum_total.median_ms,
            p95_gpu_ms: sum_total.p95_ms,
            mean_gbuffer_ms: mean_gb,
            mean_radiance_ms: mean_rad,
            mean_composite_ms: mean_comp,
            fps: sum_total.fps,
            speedup_vs_reference: speedup,
            cache_vram_mb,
            psnr_db,
        });
    }

    // Print Markdown summary table
    let res_str = format!("{}x{}", width, height);
    println!();
    println!(
        "### {}",
        i18n.t_fmt(
            "bench.header",
            &[
                ("resolution", res_str),
                ("frames", frames.to_string()),
                ("pillars", pillar_count.to_string()),
            ]
        )
    );
    println!();
    println!(
        "| {} | {} | {} | {} | {} | {} |",
        i18n.t("bench.col.mode"),
        i18n.t("bench.col.gpu_ms"),
        i18n.t("bench.col.fps"),
        i18n.t("bench.col.speedup"),
        i18n.t("bench.col.vram_mb"),
        i18n.t("bench.col.psnr_db"),
    );
    println!("|---|---:|---:|---:|---:|---:|");
    for r in &results {
        let psnr_cell = match r.psnr_db {
            Some(v) => format!("{:.2}", v),
            None => "Ref".to_string(),
        };
        println!(
            "| {} | {:.3} | {:.1} | {:.2}x | {:.2} | {} |",
            r.mode_label,
            r.mean_gpu_ms,
            r.fps,
            r.speedup_vs_reference,
            r.cache_vram_mb,
            psnr_cell
        );
    }
    println!();

    let report = BenchmarkReport {
        adapter_name: ctx.adapter_info.name,
        adapter_backend: backend_str,
        width,
        height,
        frames,
        pillar_count,
        config_hash: bundle.config_hash.clone(),
        gpu_timestamps_used: profiler.is_gpu_enabled(),
        timestamp_period_ns: profiler.timestamp_period_ns(),
        baked_uv_textures_mb: textures_mb,
        cascades_vram_mb,
        uniform_vram_mb,
        cache_uploads_per_frame: 0,
        results,
    };

    if let Some(parent) = output_json.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    fs::write(output_json, serde_json::to_string_pretty(&report)?)?;
    println!(
        "{}",
        i18n.t_fmt("bench.exported", &[("path", output_json.display().to_string())])
    );

    if let Some(csv_path) = output_csv {
        if let Some(parent) = csv_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let mut csv = String::from(
            "mode_id,mean_gpu_ms,median_gpu_ms,p95_gpu_ms,gbuffer_ms,radiance_ms,composite_ms,fps,speedup,cache_vram_mb,psnr_db\n",
        );
        for r in &report.results {
            let psnr_s = r.psnr_db.map(|v| format!("{:.4}", v)).unwrap_or_default();
            csv.push_str(&format!(
                "{},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.2},{:.4},{:.4},{}\n",
                r.mode_id,
                r.mean_gpu_ms,
                r.median_gpu_ms,
                r.p95_gpu_ms,
                r.mean_gbuffer_ms,
                r.mean_radiance_ms,
                r.mean_composite_ms,
                r.fps,
                r.speedup_vs_reference,
                r.cache_vram_mb,
                psnr_s
            ));
        }
        fs::write(csv_path, csv)?;
        println!(
            "{}",
            i18n.t_fmt("bench.exported", &[("path", csv_path.display().to_string())])
        );
    }

    Ok(())
}
