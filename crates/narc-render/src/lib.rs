pub mod profiler;
pub mod renderer;
pub mod targets;

use anyhow::{anyhow, Result};

pub use profiler::GpuProfiler;
pub use renderer::{NarcRenderer, ReferenceBaselineMeasurement, RenderParams};
pub use targets::RenderTargets;

pub struct GpuDeviceContext {
    pub adapter_info: wgpu::AdapterInfo,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
}

/// Requests a high-performance wgpu device (Metal on macOS) with TIMESTAMP_QUERY when supported.
pub async fn request_device_for_adapter(adapter: &wgpu::Adapter) -> Result<GpuDeviceContext> {
    let adapter_info = adapter.get_info();
    let mut required_features = wgpu::Features::empty();
    if adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
        required_features |= wgpu::Features::TIMESTAMP_QUERY;
    }

    let (device, queue) = adapter
        .request_device(
            &wgpu::DeviceDescriptor {
                label: Some("narc_rc_device"),
                required_features,
                required_limits: adapter.limits(),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        )
        .await
        .map_err(|e| anyhow!("request_device failed: {}", e))?;

    Ok(GpuDeviceContext {
        adapter_info,
        device,
        queue,
    })
}

/// Creates a headless GPU device context for automated benchmarking.
pub async fn create_headless_device() -> Result<GpuDeviceContext> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::all(),
        ..Default::default()
    });
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        })
        .await
        .ok_or_else(|| anyhow!("no compatible GPU adapter found"))?;
    request_device_for_adapter(&adapter).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use narc_bake::bake_all;
    use narc_core::{CacheConfig, CameraState, RenderMode};

    #[test]
    fn all_four_modes_render_valid_pixels_when_gpu_available() {
        let Ok(ctx) = pollster::block_on(create_headless_device()) else {
            // Gracefully skip in environments where GPU enumeration is blocked.
            return;
        };
        let cfg = CacheConfig::small_for_test();
        let bundle = bake_all(&cfg);
        let renderer = NarcRenderer::new(
            &ctx.device,
            &ctx.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            256,
            144,
            &bundle,
        );
        let mut profiler = GpuProfiler::new(&ctx.device, &ctx.queue);

        let mut camera = CameraState::default();
        camera.set_from_trajectory(1.5);

        for mode in [
            RenderMode::Reference,
            RenderMode::NarcCascades,
            RenderMode::NarcUniform,
            RenderMode::ErrorHeatmap,
        ] {
            let params = RenderParams {
                mode,
                pillar_count: 512,
                demodulate: true,
                shadows_enabled: true,
                split_screen: false,
                split_x: 0.5,
                exposure: 1.15,
                heatmap_gain: 12.0,
                light_speed: 0.9,
                time_seconds: 1.5,
                camera: camera.clone(),
            };
            let (_timings, pixels) =
                renderer.render_offscreen_sync(&ctx.device, &ctx.queue, &params, &mut profiler, true);
            let bytes = pixels.expect("readback pixels");
            assert_eq!(bytes.len(), 256 * 144 * 4);
            let mean_luma: f64 = bytes
                .chunks_exact(4)
                .map(|px| (px[0] as f64 + px[1] as f64 + px[2] as f64) / (3.0 * 255.0))
                .sum::<f64>()
                / (256.0 * 144.0);
            assert!(
                mean_luma > 0.02 && mean_luma < 0.98,
                "mode {:?} unexpected mean luminance {:.4}",
                mode,
                mean_luma
            );
        }
    }
}

