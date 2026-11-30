/// Offscreen G-Buffer and Compute Irradiance render targets resized dynamically with the viewport.
pub struct RenderTargets {
    pub width: u32,
    pub height: u32,
    pub pos_rough_view: wgpu::TextureView,
    pub normal_mask_view: wgpu::TextureView,
    pub albedo_ao_view: wgpu::TextureView,
    pub depth_view: wgpu::TextureView,
    pub active_irr_view: wgpu::TextureView,
    pub ref_irr_view: wgpu::TextureView,
    // Keep textures alive alongside views
    _textures: Vec<wgpu::Texture>,
}

impl RenderTargets {
    pub fn new(device: &wgpu::Device, width: u32, height: u32) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        let size = wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        };

        let create_2d = |label: &str, format: wgpu::TextureFormat, usage: wgpu::TextureUsages| {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            (tex, view)
        };

        let gbuf_usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
        let irr_usage = wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING;

        let (t0, pos_rough_view) = create_2d("gb_pos_rough", wgpu::TextureFormat::Rgba16Float, gbuf_usage);
        let (t1, normal_mask_view) = create_2d("gb_normal_mask", wgpu::TextureFormat::Rgba16Float, gbuf_usage);
        let (t2, albedo_ao_view) = create_2d("gb_albedo_ao", wgpu::TextureFormat::Rgba8Unorm, gbuf_usage);
        let (t3, depth_view) = create_2d(
            "gb_depth",
            wgpu::TextureFormat::Depth32Float,
            wgpu::TextureUsages::RENDER_ATTACHMENT,
        );
        let (t4, active_irr_view) = create_2d("active_irradiance", wgpu::TextureFormat::Rgba16Float, irr_usage);
        let (t5, ref_irr_view) = create_2d("ref_irradiance", wgpu::TextureFormat::Rgba16Float, irr_usage);

        Self {
            width: w,
            height: h,
            pos_rough_view,
            normal_mask_view,
            albedo_ao_view,
            depth_view,
            active_irr_view,
            ref_irr_view,
            _textures: vec![t0, t1, t2, t3, t4, t5],
        }
    }
}
