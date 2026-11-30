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
