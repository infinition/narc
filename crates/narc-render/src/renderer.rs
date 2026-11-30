use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};

use glam::{Mat4, Vec3};
use narc_core::{
    compute_psnr_rgba8, generate_hall_mesh, generate_pillar_instances, generate_pillar_mesh,
    BakedCacheBundle, CacheHeaderGpu, CameraState, CascadeLevelSpec, DynamicLight,
    FrameUniformsGpu, InstanceRaw, PassTimingsMs, RenderMode, TeacherMlp, Vertex, MAX_PILLARS,
};
use wgpu::util::DeviceExt;

use crate::profiler::GpuProfiler;
use crate::targets::RenderTargets;

#[derive(Debug, Clone)]
pub struct RenderParams {
    pub mode: RenderMode,
    pub pillar_count: u32,
    pub demodulate: bool,
    pub shadows_enabled: bool,
    pub split_screen: bool,
    pub split_x: f32,
    pub exposure: f32,
    pub heatmap_gain: f32,
    pub light_speed: f32,
    pub time_seconds: f32,
    pub camera: CameraState,
}

#[derive(Debug, Clone, Copy)]
pub struct ReferenceBaselineMeasurement {
    pub ref_total_ms: f64,
    pub narc_total_ms: f64,
    pub uniform_total_ms: f64,
    pub psnr_cascades_db: f64,
    pub psnr_uniform_db: f64,
}

/// Core NARC-RC wgpu rendering engine (v2: Hardware FP16 3D Textures + Raytraced GI + Dynamic Shadows).
/// All baked UV textures, instance transforms, MLP weights, and FP16 3D Radiance Cascades textures
/// are uploaded to GPU memory ONCE during initialization. Zero cache uploads occur per frame.
pub struct NarcRenderer {
    width: u32,
    height: u32,
    color_format: wgpu::TextureFormat,

    // Geometry & instancing buffers (uploaded ONCE)
    pillar_vb: wgpu::Buffer,
    pillar_ib: wgpu::Buffer,
    pillar_index_count: u32,
    pillar_instance_buf: wgpu::Buffer,

    hall_vb: wgpu::Buffer,
    hall_ib: wgpu::Buffer,
    hall_index_count: u32,
    hall_instance_buf: wgpu::Buffer,

    // Uniforms & GPU-resident caches (caches uploaded ONCE)
    frame_uniform_buf: wgpu::Buffer,
    cache_header_buf: wgpu::Buffer,
    mlp_weights_buf: wgpu::Buffer,

    // Hardware-filtered Rgba16Float 3D textures for the 3 Radiance Cascades + Uniform baseline (uploaded ONCE)
    _cascade0_tex: wgpu::Texture,
    _cascade1_tex: wgpu::Texture,
    _cascade2_tex: wgpu::Texture,
    _uniform_tex: wgpu::Texture,
    cascade0_view: wgpu::TextureView,
    cascade1_view: wgpu::TextureView,
    cascade2_view: wgpu::TextureView,
    uniform_view: wgpu::TextureView,
    cache_sampler: wgpu::Sampler,

    // Baked UV material textures (uploaded ONCE)
    _albedo_tex: wgpu::Texture,
    _normal_tex: wgpu::Texture,
    _roughness_tex: wgpu::Texture,
    gbuffer_bg: wgpu::BindGroup,

    // Pipelines & layouts
    gbuffer_pipeline: wgpu::RenderPipeline,
    ref_mlp_pipeline: wgpu::ComputePipeline,
    ref_mlp_bgl: wgpu::BindGroupLayout,
    cascades_pipeline: wgpu::ComputePipeline,
    uniform_pipeline: wgpu::ComputePipeline,
    narc_bgl: wgpu::BindGroupLayout,
    composite_pipeline: wgpu::RenderPipeline,
    composite_bgl: wgpu::BindGroupLayout,

    // Size-dependent targets & bind groups
    targets: RenderTargets,
    ref_mlp_bg_to_active: wgpu::BindGroup,
    ref_mlp_bg_to_ref: wgpu::BindGroup,
    narc_bg: wgpu::BindGroup,
    composite_bg: wgpu::BindGroup,

    // Offscreen target for headless benchmarking and on-demand PSNR measurement
    offscreen_tex: wgpu::Texture,
    offscreen_view: wgpu::TextureView,
    readback_buf: wgpu::Buffer,
    padded_bytes_per_row: u32,
}

impl NarcRenderer {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        color_format: wgpu::TextureFormat,
        width: u32,
        height: u32,
        bundle: &BakedCacheBundle,
    ) -> Self {
        let w = width.max(1);
        let h = height.max(1);

        // 1. Static meshes & all MAX_PILLARS instances uploaded ONCE
        let pillar_mesh = generate_pillar_mesh();
        let pillar_vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("pillar_vb"),
            contents: bytemuck::cast_slice(&pillar_mesh.vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let pillar_ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("pillar_ib"),
            contents: bytemuck::cast_slice(&pillar_mesh.indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        let pillar_instances = generate_pillar_instances(MAX_PILLARS);
        let pillar_instance_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("pillar_instances"),
            contents: bytemuck::cast_slice(&pillar_instances),
            usage: wgpu::BufferUsages::VERTEX,
        });

        let hall_mesh = generate_hall_mesh();
        let hall_vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("hall_vb"),
            contents: bytemuck::cast_slice(&hall_mesh.vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let hall_ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("hall_ib"),
            contents: bytemuck::cast_slice(&hall_mesh.indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        let hall_instance = [InstanceRaw::from_transform(Mat4::IDENTITY, Vec3::ONE, 0.0)];
        let hall_instance_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("hall_instance"),
            contents: bytemuck::cast_slice(&hall_instance),
            usage: wgpu::BufferUsages::VERTEX,
        });

        // 2. Frame uniform buffer (160-byte per-frame camera/light params)
        let frame_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("frame_uniforms"),
            size: std::mem::size_of::<FrameUniformsGpu>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // 3. GPU-resident metadata & Teacher MLP weights uploaded ONCE
        let cache_header = CacheHeaderGpu::from_config(&bundle.config);
        let cache_header_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("cache_header"),
            contents: bytemuck::bytes_of(&cache_header),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let teacher_mlp = TeacherMlp::new(bundle.config.seed);
        let mlp_weights_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("teacher_mlp_weights"),
            contents: bytemuck::bytes_of(&*teacher_mlp.gpu),
            usage: wgpu::BufferUsages::STORAGE,
        });

        // 4. Hardware FP16 3D Textures for Radiance Cascades (levels 0..2) & Uniform Baseline (uploaded ONCE)
        let cascade0_tex = upload_fp16_3d_cache(
            device,
            queue,
            "cascade0_fp16_3d",
            &bundle.cascades_data,
            bundle.cascades_offset(0),
            &bundle.config.cascades[0],
        );
        let cascade1_tex = upload_fp16_3d_cache(
            device,
            queue,
            "cascade1_fp16_3d",
            &bundle.cascades_data,
            bundle.cascades_offset(1),
            &bundle.config.cascades[1],
        );
        let cascade2_tex = upload_fp16_3d_cache(
            device,
            queue,
            "cascade2_fp16_3d",
            &bundle.cascades_data,
            bundle.cascades_offset(2),
            &bundle.config.cascades[2],
        );
        let uniform_tex = upload_fp16_3d_cache(
            device,
            queue,
            "uniform_fp16_3d",
            &bundle.uniform_data,
            0,
            &bundle.config.uniform_grid,
        );

        let cascade0_view = cascade0_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let cascade1_view = cascade1_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let cascade2_view = cascade2_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let uniform_view = uniform_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let cache_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("cache_trilinear_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        // 5. Shared baked UV textures uploaded ONCE
        let tex_size = bundle.textures.size;
        let albedo_tex = upload_rgba8_texture(
            device,
            queue,
            "baked_albedo",
            tex_size,
            wgpu::TextureFormat::Rgba8Unorm,
            &bundle.textures.albedo_rgba8,
        );
        let normal_tex = upload_rgba8_texture(
            device,
            queue,
            "baked_normal",
            tex_size,
            wgpu::TextureFormat::Rgba8Unorm,
            &bundle.textures.normal_rgba8,
        );
        let roughness_tex = upload_rgba8_texture(
            device,
            queue,
            "baked_roughness",
            tex_size,
            wgpu::TextureFormat::Rgba8Unorm,
            &bundle.textures.roughness_rgba8,
        );
        let mat_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("baked_mat_sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        // 6. Shaders
        let gbuffer_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gbuffer_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../../../shaders/gbuffer.wgsl").into()),
        });
        let ref_mlp_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("reference_mlp_wgsl"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("../../../shaders/reference_mlp.wgsl").into(),
            ),
        });
        let narc_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("narc_cascades_wgsl"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("../../../shaders/narc_cascades.wgsl").into(),
            ),
        });
        let composite_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("composite_wgsl"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("../../../shaders/composite.wgsl").into(),
            ),
        });

        // 7. G-Buffer Pipeline
        let gbuffer_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gbuffer_bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT),
                tex2d_entry(1, wgpu::ShaderStages::FRAGMENT, true),
                tex2d_entry(2, wgpu::ShaderStages::FRAGMENT, true),
                tex2d_entry(3, wgpu::ShaderStages::FRAGMENT, true),
                sampler_entry(4, wgpu::ShaderStages::FRAGMENT),
            ],
        });

        let gbuffer_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gbuffer_bg"),
            layout: &gbuffer_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: frame_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(
                        &albedo_tex.create_view(&wgpu::TextureViewDescriptor::default()),
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(
                        &normal_tex.create_view(&wgpu::TextureViewDescriptor::default()),
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(
                        &roughness_tex.create_view(&wgpu::TextureViewDescriptor::default()),
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Sampler(&mat_sampler),
                },
            ],
        });

        let gbuffer_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gbuffer_pl"),
            bind_group_layouts: &[&gbuffer_bgl],
            push_constant_ranges: &[],
        });

        let vertex_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Vertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: 16,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: 32,
                    shader_location: 2,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: 48,
                    shader_location: 3,
                    format: wgpu::VertexFormat::Float32x4,
                },
            ],
        };

        let instance_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<InstanceRaw>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 4,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: 16,
                    shader_location: 5,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: 32,
                    shader_location: 6,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: 48,
                    shader_location: 7,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: 64,
                    shader_location: 8,
                    format: wgpu::VertexFormat::Float32x4,
                },
            ],
        };

        let gbuffer_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("gbuffer_pipeline"),
            layout: Some(&gbuffer_pl),
            vertex: wgpu::VertexState {
                module: &gbuffer_shader,
                entry_point: "vs_main",
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[vertex_layout, instance_layout],
            },
            fragment: Some(wgpu::FragmentState {
                module: &gbuffer_shader,
                entry_point: "fs_main",
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[
                    Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba16Float,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba16Float,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                ],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        // 8. Reference MLP + Raytraced GI Compute Pipeline
        let ref_mlp_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ref_mlp_bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::COMPUTE),
                uniform_entry(1, wgpu::ShaderStages::COMPUTE),
                storage_ro_entry(2, wgpu::ShaderStages::COMPUTE),
                tex2d_entry(3, wgpu::ShaderStages::COMPUTE, false),
                tex2d_entry(4, wgpu::ShaderStages::COMPUTE, false),
                storage_tex_wo_entry(5, wgpu::TextureFormat::Rgba16Float),
            ],
        });
        let ref_mlp_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ref_mlp_pl"),
            bind_group_layouts: &[&ref_mlp_bgl],
            push_constant_ranges: &[],
        });
        let ref_mlp_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("ref_mlp_pipeline"),
            layout: Some(&ref_mlp_pl),
            module: &ref_mlp_shader,
            entry_point: "cs_reference",
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        // 9. Hardware FP16 3D-Texture NARC Cascades & Uniform Compute Pipelines
        let narc_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("narc_fp16_3d_bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::COMPUTE),
                uniform_entry(1, wgpu::ShaderStages::COMPUTE),
                tex3d_entry(2, wgpu::ShaderStages::COMPUTE),
                tex3d_entry(3, wgpu::ShaderStages::COMPUTE),
                tex3d_entry(4, wgpu::ShaderStages::COMPUTE),
                tex3d_entry(5, wgpu::ShaderStages::COMPUTE),
                sampler_entry(6, wgpu::ShaderStages::COMPUTE),
                tex2d_entry(7, wgpu::ShaderStages::COMPUTE, false),
                tex2d_entry(8, wgpu::ShaderStages::COMPUTE, false),
                storage_tex_wo_entry(9, wgpu::TextureFormat::Rgba16Float),
            ],
        });
        let narc_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("narc_pl"),
            bind_group_layouts: &[&narc_bgl],
            push_constant_ranges: &[],
        });
        let cascades_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("narc_cascades_pipeline"),
            layout: Some(&narc_pl),
            module: &narc_shader,
            entry_point: "cs_cascades",
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let uniform_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("narc_uniform_pipeline"),
            layout: Some(&narc_pl),
            module: &narc_shader,
            entry_point: "cs_uniform",
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        // 10. Composite Render Pipeline
        let composite_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("composite_bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT),
                tex2d_entry(1, wgpu::ShaderStages::FRAGMENT, false),
                tex2d_entry(2, wgpu::ShaderStages::FRAGMENT, false),
                tex2d_entry(3, wgpu::ShaderStages::FRAGMENT, false),
                tex2d_entry(4, wgpu::ShaderStages::FRAGMENT, false),
                tex2d_entry(5, wgpu::ShaderStages::FRAGMENT, false),
            ],
        });
        let composite_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("composite_pl"),
            bind_group_layouts: &[&composite_bgl],
            push_constant_ranges: &[],
        });
        let composite_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("composite_pipeline"),
            layout: Some(&composite_pl),
            vertex: wgpu::VertexState {
                module: &composite_shader,
                entry_point: "vs_main",
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &composite_shader,
                entry_point: "fs_main",
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let targets = RenderTargets::new(device, w, h);
        let (ref_mlp_bg_to_active, ref_mlp_bg_to_ref, narc_bg, composite_bg) =
            build_target_bind_groups(
                device,
                &frame_uniform_buf,
                &cache_header_buf,
                &mlp_weights_buf,
                &cascade0_view,
                &cascade1_view,
                &cascade2_view,
                &uniform_view,
                &cache_sampler,
                &ref_mlp_bgl,
                &narc_bgl,
                &composite_bgl,
                &targets,
            );

        let (offscreen_tex, offscreen_view, readback_buf, padded_bytes_per_row) =
            create_offscreen_resources(device, color_format, w, h);

        Self {
            width: w,
            height: h,
            color_format,
            pillar_vb,
            pillar_ib,
            pillar_index_count: pillar_mesh.indices.len() as u32,
            pillar_instance_buf,
            hall_vb,
            hall_ib,
            hall_index_count: hall_mesh.indices.len() as u32,
            hall_instance_buf,
            frame_uniform_buf,
            cache_header_buf,
            mlp_weights_buf,
            _cascade0_tex: cascade0_tex,
            _cascade1_tex: cascade1_tex,
            _cascade2_tex: cascade2_tex,
            _uniform_tex: uniform_tex,
            cascade0_view,
            cascade1_view,
            cascade2_view,
            uniform_view,
            cache_sampler,
            _albedo_tex: albedo_tex,
            _normal_tex: normal_tex,
            _roughness_tex: roughness_tex,
            gbuffer_bg,
            gbuffer_pipeline,
            ref_mlp_pipeline,
            ref_mlp_bgl,
            cascades_pipeline,
            uniform_pipeline,
            narc_bgl,
            composite_pipeline,
            composite_bgl,
            targets,
            ref_mlp_bg_to_active,
            ref_mlp_bg_to_ref,
            narc_bg,
            composite_bg,
            offscreen_tex,
            offscreen_view,
            readback_buf,
            padded_bytes_per_row,
        }
    }

    pub fn resolution(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    pub fn resize(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        let w = width.max(1);
        let h = height.max(1);
        if w == self.width && h == self.height {
            return;
        }
        self.width = w;
        self.height = h;
        self.targets = RenderTargets::new(device, w, h);
        let (b1, b2, b3, b4) = build_target_bind_groups(
            device,
            &self.frame_uniform_buf,
            &self.cache_header_buf,
            &self.mlp_weights_buf,
            &self.cascade0_view,
            &self.cascade1_view,
            &self.cascade2_view,
            &self.uniform_view,
            &self.cache_sampler,
            &self.ref_mlp_bgl,
            &self.narc_bgl,
            &self.composite_bgl,
            &self.targets,
        );
        self.ref_mlp_bg_to_active = b1;
        self.ref_mlp_bg_to_ref = b2;
        self.narc_bg = b3;
        self.composite_bg = b4;

        let (tex, view, buf, padded) = create_offscreen_resources(device, self.color_format, w, h);
        self.offscreen_tex = tex;
        self.offscreen_view = view;
        self.readback_buf = buf;
        self.padded_bytes_per_row = padded;
    }

    fn write_frame_uniforms(&self, queue: &wgpu::Queue, params: &RenderParams) {
        let aspect = self.width as f32 / self.height.max(1) as f32;
        let view_proj = params.camera.view_proj(aspect);
        let light = DynamicLight::at_time(params.time_seconds, params.light_speed);

        let ubo = FrameUniformsGpu {
            view_proj: view_proj.to_cols_array_2d(),
            camera_pos: [
                params.camera.position.x,
                params.camera.position.y,
                params.camera.position.z,
                1.0,
            ],
            light_pos_intensity: [
                light.position.x,
                light.position.y,
                light.position.z,
                light.intensity,
            ],
            light_color_exposure: [
                light.color.x,
                light.color.y,
                light.color.z,
                params.exposure,
            ],
            flags: [
                params.mode.as_u32(),
                u32::from(params.demodulate),
                self.width,
                self.height,
            ],
            flags2: [
                params.pillar_count.clamp(1, MAX_PILLARS),
                u32::from(params.shadows_enabled),
                u32::from(params.split_screen),
                0,
            ],
            params: [params.heatmap_gain, params.time_seconds, params.split_x, 0.0],
        };
        queue.write_buffer(&self.frame_uniform_buf, 0, bytemuck::bytes_of(&ubo));
    }

    /// Encodes G-Buffer -> Radiance Compute -> Composite into the provided CommandEncoder.
    pub fn encode_frame(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target_view: &wgpu::TextureView,
        params: &RenderParams,
        profiler: &mut GpuProfiler,
    ) -> Option<usize> {
        profiler.begin_frame();
        self.write_frame_uniforms(queue, params);

        let pillar_count = params.pillar_count.clamp(1, MAX_PILLARS);

        // Pass 1: Instanced G-Buffer Rasterization
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("gbuffer_pass"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: &self.targets.pos_rough_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &self.targets.normal_mask_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &self.targets.albedo_ao_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                ],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.targets.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: profiler.render_pass_timestamps(0, 1),
                occlusion_query_set: None,
            });

            rpass.set_pipeline(&self.gbuffer_pipeline);
            rpass.set_bind_group(0, &self.gbuffer_bg, &[]);

            rpass.set_vertex_buffer(0, self.hall_vb.slice(..));
            rpass.set_vertex_buffer(1, self.hall_instance_buf.slice(..));
            rpass.set_index_buffer(self.hall_ib.slice(..), wgpu::IndexFormat::Uint32);
            rpass.draw_indexed(0..self.hall_index_count, 0, 0..1);

            rpass.set_vertex_buffer(0, self.pillar_vb.slice(..));
            rpass.set_vertex_buffer(1, self.pillar_instance_buf.slice(..));
            rpass.set_index_buffer(self.pillar_ib.slice(..), wgpu::IndexFormat::Uint32);
            rpass.draw_indexed(0..self.pillar_index_count, 0, 0..pillar_count);
        }

        // Pass 2: Indirect Radiance Compute
        let wg_x = self.width.div_ceil(8);
        let wg_y = self.height.div_ceil(8);
        let mut has_second_radiance = false;

        let need_both = params.split_screen || params.mode == RenderMode::ErrorHeatmap;
        if need_both {
            has_second_radiance = true;
            {
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("dual_reference_mlp_pass"),
                    timestamp_writes: profiler.compute_pass_timestamps(2, 3),
                });
                cpass.set_pipeline(&self.ref_mlp_pipeline);
                cpass.set_bind_group(0, &self.ref_mlp_bg_to_ref, &[]);
                cpass.dispatch_workgroups(wg_x, wg_y, 1);
            }
            {
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("dual_narc_cascades_pass"),
                    timestamp_writes: profiler.compute_pass_timestamps(4, 5),
                });
                cpass.set_pipeline(&self.cascades_pipeline);
                cpass.set_bind_group(0, &self.narc_bg, &[]);
                cpass.dispatch_workgroups(wg_x, wg_y, 1);
            }
        } else {
            match params.mode {
                RenderMode::Reference => {
                    let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("reference_mlp_pass"),
                        timestamp_writes: profiler.compute_pass_timestamps(2, 3),
                    });
                    cpass.set_pipeline(&self.ref_mlp_pipeline);
                    cpass.set_bind_group(0, &self.ref_mlp_bg_to_active, &[]);
                    cpass.dispatch_workgroups(wg_x, wg_y, 1);
                }
                RenderMode::NarcCascades => {
                    let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("narc_cascades_pass"),
                        timestamp_writes: profiler.compute_pass_timestamps(2, 3),
                    });
                    cpass.set_pipeline(&self.cascades_pipeline);
                    cpass.set_bind_group(0, &self.narc_bg, &[]);
                    cpass.dispatch_workgroups(wg_x, wg_y, 1);
                }
                RenderMode::NarcUniform => {
                    let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("narc_uniform_pass"),
                        timestamp_writes: profiler.compute_pass_timestamps(2, 3),
                    });
                    cpass.set_pipeline(&self.uniform_pipeline);
                    cpass.set_bind_group(0, &self.narc_bg, &[]);
                    cpass.dispatch_workgroups(wg_x, wg_y, 1);
                }
                RenderMode::ErrorHeatmap => unreachable!(),
            }
        }

        // Pass 3: Demodulated Composite + Dynamic Soft Shadows + Tonemapping
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("composite_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: profiler.render_pass_timestamps(6, 7),
                occlusion_query_set: None,
            });
            rpass.set_pipeline(&self.composite_pipeline);
            rpass.set_bind_group(0, &self.composite_bg, &[]);
            rpass.draw(0..3, 0..1);
        }

        profiler.resolve_into_encoder(encoder, has_second_radiance)
    }

    /// Renders a single frame offscreen synchronously, returning exact timings and optional RGBA8 image.
    pub fn render_offscreen_sync(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        params: &RenderParams,
        profiler: &mut GpuProfiler,
        readback_pixels: bool,
    ) -> (PassTimingsMs, Option<Vec<u8>>) {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("offscreen_frame_encoder"),
        });

        let slot = self.encode_frame(queue, &mut encoder, &self.offscreen_view, params, profiler);

        if readback_pixels {
            encoder.copy_texture_to_buffer(
                wgpu::ImageCopyTexture {
                    texture: &self.offscreen_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::ImageCopyBuffer {
                    buffer: &self.readback_buf,
                    layout: wgpu::ImageDataLayout {
                        offset: 0,
                        bytes_per_row: Some(self.padded_bytes_per_row),
                        rows_per_image: Some(self.height),
                    },
                },
                wgpu::Extent3d {
                    width: self.width,
                    height: self.height,
                    depth_or_array_layers: 1,
                },
            );
        }

        queue.submit(Some(encoder.finish()));
        let timings = profiler.post_submit_sync(device, slot);

        let pixels = if readback_pixels {
            let mapped = Arc::new(AtomicBool::new(false));
            let flag = Arc::clone(&mapped);
            self.readback_buf
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |res| {
                    if res.is_ok() {
                        flag.store(true, Ordering::Release);
                    }
                });
            device.poll(wgpu::Maintain::Wait);

            let mut tightly_packed = vec![0u8; (self.width * self.height * 4) as usize];
            if mapped.load(Ordering::Acquire) {
                let data = self.readback_buf.slice(..).get_mapped_range();
                let row_bytes = (self.width * 4) as usize;
                let padded = self.padded_bytes_per_row as usize;
                for y in 0..(self.height as usize) {
                    let src = &data[y * padded..y * padded + row_bytes];
                    let dst = &mut tightly_packed[y * row_bytes..(y + 1) * row_bytes];
                    dst.copy_from_slice(src);
                }
                drop(data);
                self.readback_buf.unmap();
            }
            Some(tightly_packed)
        } else {
            None
        };

        (timings, pixels)
    }

    /// Runs a synchronized 3-mode comparison on the current view to compute exact Reference baseline & PSNR.
    pub fn measure_reference_and_psnr(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        base_params: &RenderParams,
        profiler: &mut GpuProfiler,
    ) -> ReferenceBaselineMeasurement {
        let mut p_ref = base_params.clone();
        p_ref.mode = RenderMode::Reference;
        p_ref.split_screen = false;
        let (t_ref, img_ref) = self.render_offscreen_sync(device, queue, &p_ref, profiler, true);

        let mut p_rc = base_params.clone();
        p_rc.mode = RenderMode::NarcCascades;
        p_rc.split_screen = false;
        let (t_rc, img_rc) = self.render_offscreen_sync(device, queue, &p_rc, profiler, true);

        let mut p_uni = base_params.clone();
        p_uni.mode = RenderMode::NarcUniform;
        p_uni.split_screen = false;
        let (t_uni, img_uni) = self.render_offscreen_sync(device, queue, &p_uni, profiler, true);

        let ref_bytes = img_ref.unwrap_or_default();
        let rc_bytes = img_rc.unwrap_or_default();
        let uni_bytes = img_uni.unwrap_or_default();

        let psnr_cascades_db = if !ref_bytes.is_empty() && ref_bytes.len() == rc_bytes.len() {
            compute_psnr_rgba8(&ref_bytes, &rc_bytes)
        } else {
            0.0
        };
        let psnr_uniform_db = if !ref_bytes.is_empty() && ref_bytes.len() == uni_bytes.len() {
            compute_psnr_rgba8(&ref_bytes, &uni_bytes)
        } else {
            0.0
        };

        ReferenceBaselineMeasurement {
            ref_total_ms: t_ref.total_ms,
            narc_total_ms: t_rc.total_ms,
            uniform_total_ms: t_uni.total_ms,
            psnr_cascades_db,
            psnr_uniform_db,
        }
    }
}

fn upload_fp16_3d_cache(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    data: &[[f32; 4]],
    base_offset: usize,
    spec: &CascadeLevelSpec,
) -> wgpu::Texture {
    let (w, h, d, fp16_words) = BakedCacheBundle::pack_level_rgba16f_3d(data, base_offset, spec);
    let extent = wgpu::Extent3d {
        width: w,
        height: h,
        depth_or_array_layers: d,
    };
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: extent,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::ImageCopyTexture {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        bytemuck::cast_slice(&fp16_words),
        wgpu::ImageDataLayout {
            offset: 0,
            bytes_per_row: Some(w * 8),
            rows_per_image: Some(h),
        },
        extent,
    );
    tex
}

fn upload_rgba8_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    size: u32,
    format: wgpu::TextureFormat,
    data: &[u8],
) -> wgpu::Texture {
    let extent = wgpu::Extent3d {
        width: size,
        height: size,
        depth_or_array_layers: 1,
    };
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: extent,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::ImageCopyTexture {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        data,
        wgpu::ImageDataLayout {
            offset: 0,
            bytes_per_row: Some(size * 4),
            rows_per_image: Some(size),
        },
        extent,
    );
    tex
}

fn create_offscreen_resources(
    device: &wgpu::Device,
    color_format: wgpu::TextureFormat,
    width: u32,
    height: u32,
) -> (wgpu::Texture, wgpu::TextureView, wgpu::Buffer, u32) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("offscreen_color_target"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: color_format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let padded_bytes_per_row = (width * 4).div_ceil(align) * align;
    let readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("offscreen_readback"),
        size: (padded_bytes_per_row as u64) * (height as u64),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    (tex, view, readback_buf, padded_bytes_per_row)
}

#[allow(clippy::too_many_arguments)]
fn build_target_bind_groups(
    device: &wgpu::Device,
    frame_uniform_buf: &wgpu::Buffer,
    cache_header_buf: &wgpu::Buffer,
    mlp_weights_buf: &wgpu::Buffer,
    cascade0_view: &wgpu::TextureView,
    cascade1_view: &wgpu::TextureView,
    cascade2_view: &wgpu::TextureView,
    uniform_view: &wgpu::TextureView,
    cache_sampler: &wgpu::Sampler,
    ref_mlp_bgl: &wgpu::BindGroupLayout,
    narc_bgl: &wgpu::BindGroupLayout,
    composite_bgl: &wgpu::BindGroupLayout,
    targets: &RenderTargets,
) -> (wgpu::BindGroup, wgpu::BindGroup, wgpu::BindGroup, wgpu::BindGroup) {
    let ref_mlp_bg_to_active = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("ref_mlp_bg_active"),
        layout: ref_mlp_bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: frame_uniform_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: cache_header_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: mlp_weights_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(&targets.pos_rough_view),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::TextureView(&targets.normal_mask_view),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: wgpu::BindingResource::TextureView(&targets.active_irr_view),
            },
        ],
    });

    let ref_mlp_bg_to_ref = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("ref_mlp_bg_ref"),
        layout: ref_mlp_bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: frame_uniform_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: cache_header_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: mlp_weights_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(&targets.pos_rough_view),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::TextureView(&targets.normal_mask_view),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: wgpu::BindingResource::TextureView(&targets.ref_irr_view),
            },
        ],
    });

    let narc_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("narc_fp16_3d_bg"),
        layout: narc_bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: frame_uniform_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: cache_header_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(cascade0_view),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(cascade1_view),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::TextureView(cascade2_view),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: wgpu::BindingResource::TextureView(uniform_view),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: wgpu::BindingResource::Sampler(cache_sampler),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: wgpu::BindingResource::TextureView(&targets.pos_rough_view),
            },
            wgpu::BindGroupEntry {
                binding: 8,
                resource: wgpu::BindingResource::TextureView(&targets.normal_mask_view),
            },
            wgpu::BindGroupEntry {
                binding: 9,
                resource: wgpu::BindingResource::TextureView(&targets.active_irr_view),
            },
        ],
    });

    let composite_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("composite_bg"),
        layout: composite_bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: frame_uniform_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&targets.pos_rough_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(&targets.normal_mask_view),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(&targets.albedo_ao_view),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::TextureView(&targets.active_irr_view),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: wgpu::BindingResource::TextureView(&targets.ref_irr_view),
            },
        ],
    });

    (ref_mlp_bg_to_active, ref_mlp_bg_to_ref, narc_bg, composite_bg)
}

fn uniform_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn storage_ro_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn tex2d_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
    filterable: bool,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn tex3d_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D3,
            multisampled: false,
        },
        count: None,
    }
}

fn sampler_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    }
}

fn storage_tex_wo_entry(binding: u32, format: wgpu::TextureFormat) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format,
            view_dimension: wgpu::TextureViewDimension::D2,
        },
        count: None,
    }
}
