use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
use std::time::Instant;

use anyhow::{anyhow, Result};
use bytemuck::Zeroable;
use glam::Vec3;
use wgpu::util::DeviceExt;

use crate::bvh::build_scene_bvh;
use crate::types::{
    cascades_vram_mb, BlenderLightGpu, BlenderSceneUniformsGpu, BlenderVertexGpu, BvhNodeGpu,
    BvhTriGpu, NarcBlenderRenderConfig, NarcBlenderStats, C0_DIMS, C1_DIMS, C2_DIMS, MAX_LIGHTS,
};

struct ViewportTargets {
    width: u32,
    height: u32,
    pos_rough_view: wgpu::TextureView,
    normal_metal_view: wgpu::TextureView,
    albedo_mask_view: wgpu::TextureView,
    emission_ao_view: wgpu::TextureView,
    depth_view: wgpu::TextureView,
    active_diff_view: wgpu::TextureView,
    active_glossy_view: wgpu::TextureView,
    ref_diff_view: wgpu::TextureView,
    ref_glossy_view: wgpu::TextureView,
    color_tex: wgpu::Texture,
    color_view: wgpu::TextureView,
    readback_buf: wgpu::Buffer,
    padded_bytes_per_row: u32,
    _textures: Vec<wgpu::Texture>,
}

impl ViewportTargets {
    fn new(device: &wgpu::Device, width: u32, height: u32) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        let size = wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        };

        let make = |label: &str, format: wgpu::TextureFormat, usage: wgpu::TextureUsages| {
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

        let gb = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
        let gi = wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING;

        let (t0, pos_rough_view) = make("bl_gb_pos", wgpu::TextureFormat::Rgba16Float, gb);
        let (t1, normal_metal_view) = make("bl_gb_norm", wgpu::TextureFormat::Rgba16Float, gb);
        let (t2, albedo_mask_view) = make("bl_gb_alb", wgpu::TextureFormat::Rgba8Unorm, gb);
        let (t3, emission_ao_view) = make("bl_gb_emis", wgpu::TextureFormat::Rgba16Float, gb);
        let (t4, depth_view) = make(
            "bl_gb_depth",
            wgpu::TextureFormat::Depth32Float,
            wgpu::TextureUsages::RENDER_ATTACHMENT,
        );
        let (t5, active_diff_view) = make("bl_active_diff", wgpu::TextureFormat::Rgba16Float, gi);
        let (t6, active_glossy_view) = make("bl_active_gloss", wgpu::TextureFormat::Rgba16Float, gi);
        let (t7, ref_diff_view) = make("bl_ref_diff", wgpu::TextureFormat::Rgba16Float, gi);
        let (t8, ref_glossy_view) = make("bl_ref_gloss", wgpu::TextureFormat::Rgba16Float, gi);

        let (color_tex, color_view) = make(
            "bl_color_out",
            wgpu::TextureFormat::Rgba8UnormSrgb,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        );

        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bytes_per_row = (w * 4).div_ceil(align) * align;
        let readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bl_readback"),
            size: (padded_bytes_per_row as u64) * (h as u64),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Self {
            width: w,
            height: h,
            pos_rough_view,
            normal_metal_view,
            albedo_mask_view,
            emission_ao_view,
            depth_view,
            active_diff_view,
            active_glossy_view,
            ref_diff_view,
            ref_glossy_view,
            color_tex,
            color_view,
            readback_buf,
            padded_bytes_per_row,
            _textures: vec![t0, t1, t2, t3, t4, t5, t6, t7, t8],
        }
    }
}

pub struct BlenderNarcEngine {
    device: wgpu::Device,
    queue: wgpu::Queue,
    timestamps_enabled: bool,
    timestamp_period_ns: f64,
    query_set: Option<wgpu::QuerySet>,
    query_resolve: Option<wgpu::Buffer>,
    query_readback: Option<wgpu::Buffer>,

    // Staging CPU scene buffers during sync
    staging_verts: Vec<BlenderVertexGpu>,
    staging_tris: Vec<BvhTriGpu>,
    staging_lights: Vec<BlenderLightGpu>,

    // GPU scene buffers (chunked vertex buffers prevent hitting Metal max_buffer_size on 10M+ tri scenes)
    vertex_chunks: Vec<(wgpu::Buffer, u32)>,
    bvh_nodes_buf: wgpu::Buffer,
    bvh_node_count: u32,
    bvh_tris_buf: wgpu::Buffer,
    bvh_tri_count: u32,
    lights_buf: wgpu::Buffer,
    light_count: u32,
    scene_uniform_buf: wgpu::Buffer,
    bounds_min: Vec3,
    bounds_max: Vec3,
    max_storage_bytes: u64,
    max_buffer_bytes: u64,

    // GPU-resident FP16 3D Radiance Cascades textures (baked directly on GPU!)
    _c0_tex: wgpu::Texture,
    _c1_tex: wgpu::Texture,
    _c2_tex: wgpu::Texture,
    _dummy_3d: wgpu::Texture,
    c0_view: wgpu::TextureView,
    c1_view: wgpu::TextureView,
    c2_view: wgpu::TextureView,
    dummy_3d_view: wgpu::TextureView,
    cache_sampler: wgpu::Sampler,

    // Pipelines & layouts
    gbuffer_pipeline: wgpu::RenderPipeline,
    gbuffer_bg: wgpu::BindGroup,

    bake_c0_pipeline: wgpu::ComputePipeline,
    bake_c1_pipeline: wgpu::ComputePipeline,
    bake_c2_pipeline: wgpu::ComputePipeline,
    bake_bgl: wgpu::BindGroupLayout,
    bake_bg_c0: wgpu::BindGroup,
    bake_bg_c1: wgpu::BindGroup,
    bake_bg_c2: wgpu::BindGroup,

    cascades_pipeline: wgpu::ComputePipeline,
    reference_pipeline: wgpu::ComputePipeline,
    radiance_bgl: wgpu::BindGroupLayout,

    composite_pipeline: wgpu::RenderPipeline,
    composite_bgl: wgpu::BindGroupLayout,

    // Viewport-sized targets & bind groups
    targets: ViewportTargets,
    rad_bg_active: wgpu::BindGroup,
    rad_bg_ref: wgpu::BindGroup,
    composite_bg: wgpu::BindGroup,

    stats: NarcBlenderStats,
    cascades_valid: bool,
}

impl BlenderNarcEngine {
    pub fn new() -> Result<Self> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::all(),
            ..Default::default()
        });
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .ok_or_else(|| anyhow!("no compatible GPU adapter found"))?;

        let mut features = wgpu::Features::empty();
        if adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            features |= wgpu::Features::TIMESTAMP_QUERY;
        }

        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("narc_blender_device"),
                required_features: features,
                required_limits: adapter.limits(),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .map_err(|e| anyhow!("request_device failed: {}", e))?;

        // Never abort Blender host process on any wgpu validation/OOM error
        device.on_uncaptured_error(Box::new(|err| {
            eprintln!("[narc-blender] wgpu error: {}", err);
        }));

        let limits = device.limits();
        let max_storage_bytes = limits.max_storage_buffer_binding_size as u64;
        let max_buffer_bytes = limits.max_buffer_size;

        let timestamps_enabled = device.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        let timestamp_period_ns = queue.get_timestamp_period() as f64;
        let (query_set, query_resolve, query_readback) = if timestamps_enabled {
            let qs = device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("bl_timestamps"),
                ty: wgpu::QueryType::Timestamp,
                count: 6,
            });
            let res = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("bl_ts_resolve"),
                size: 48,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let rb = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("bl_ts_readback"),
                size: 48,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            (Some(qs), Some(res), Some(rb))
        } else {
            (None, None, None)
        };

        // Initial dummy scene buffers
        let vertex_chunks: Vec<(wgpu::Buffer, u32)> = Vec::new();
        let dummy_node = [BvhNodeGpu::zeroed()];
        let bvh_nodes_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("bl_bvh_nodes"),
            contents: bytemuck::cast_slice(&dummy_node),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let dummy_tri = [BvhTriGpu::zeroed()];
        let bvh_tris_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("bl_bvh_tris"),
            contents: bytemuck::cast_slice(&dummy_tri),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let init_lights = vec![BlenderLightGpu::zeroed(); MAX_LIGHTS];
        let lights_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("bl_lights"),
            contents: bytemuck::cast_slice(&init_lights),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let scene_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bl_scene_ubo"),
            size: std::mem::size_of::<BlenderSceneUniformsGpu>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Create GPU-resident FP16 3D textures for Cascades 0, 1, 2
        let (c0_tex, c0_view) = create_cascade_3d(&device, "bl_c0_fp16", C0_DIMS);
        let (c1_tex, c1_view) = create_cascade_3d(&device, "bl_c1_fp16", C1_DIMS);
        let (c2_tex, c2_view) = create_cascade_3d(&device, "bl_c2_fp16", C2_DIMS);
        let (dummy_3d, dummy_3d_view) = create_cascade_3d(&device, "bl_dummy_3d", [1, 1, 1, 1]);

        let cache_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("bl_cache_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        // Shaders
        let gb_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("blender_gbuffer_wgsl"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("../../../shaders/blender_gbuffer.wgsl").into(),
            ),
        });
        let bake_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("blender_bake_cascades_wgsl"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("../../../shaders/blender_bake_cascades.wgsl").into(),
            ),
        });
        let rad_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("blender_radiance_wgsl"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("../../../shaders/blender_radiance.wgsl").into(),
            ),
        });
        let comp_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("blender_composite_wgsl"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("../../../shaders/blender_composite.wgsl").into(),
            ),
        });

        // G-Buffer Pipeline
        let gbuffer_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bl_gb_bgl"),
            entries: &[uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT)],
        });
        let gbuffer_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bl_gb_bg"),
            layout: &gbuffer_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: scene_uniform_buf.as_entire_binding(),
            }],
        });
        let gbuffer_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("bl_gb_pl"),
            bind_group_layouts: &[&gbuffer_bgl],
            push_constant_ranges: &[],
        });
        let v_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<BlenderVertexGpu>() as u64,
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
                    format: wgpu::VertexFormat::Uint32x4,
                },
            ],
        };
        let gbuffer_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("bl_gb_pipeline"),
            layout: Some(&gbuffer_pl),
            vertex: wgpu::VertexState {
                module: &gb_shader,
                entry_point: "vs_main",
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[v_layout],
            },
            fragment: Some(wgpu::FragmentState {
                module: &gb_shader,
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
                    Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba16Float,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                ],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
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

        // GPU Bake Cascades Pipelines
        let bake_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bl_bake_bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::COMPUTE),
                storage_ro_entry(1, wgpu::ShaderStages::COMPUTE),
                storage_ro_entry(2, wgpu::ShaderStages::COMPUTE),
                storage_ro_entry(3, wgpu::ShaderStages::COMPUTE),
                tex3d_entry(4, wgpu::ShaderStages::COMPUTE),
                tex3d_entry(5, wgpu::ShaderStages::COMPUTE),
                sampler_entry(6, wgpu::ShaderStages::COMPUTE),
                storage_tex3d_wo_entry(7, wgpu::TextureFormat::Rgba16Float),
            ],
        });
        let bake_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("bl_bake_pl"),
            bind_group_layouts: &[&bake_bgl],
            push_constant_ranges: &[],
        });
        let bake_c0_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("bl_bake_c0"),
            layout: Some(&bake_pl),
            module: &bake_shader,
            entry_point: "cs_bake_c0",
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let bake_c1_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("bl_bake_c1"),
            layout: Some(&bake_pl),
            module: &bake_shader,
            entry_point: "cs_bake_c1",
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let bake_c2_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("bl_bake_c2"),
            layout: Some(&bake_pl),
            module: &bake_shader,
            entry_point: "cs_bake_c2",
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        // Radiance Pipelines (Cascades lookup + Reference BVH Path Tracer)
        let radiance_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bl_rad_bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::COMPUTE),
                storage_ro_entry(1, wgpu::ShaderStages::COMPUTE),
                storage_ro_entry(2, wgpu::ShaderStages::COMPUTE),
                storage_ro_entry(3, wgpu::ShaderStages::COMPUTE),
                tex3d_entry(4, wgpu::ShaderStages::COMPUTE),
                tex3d_entry(5, wgpu::ShaderStages::COMPUTE),
                tex3d_entry(6, wgpu::ShaderStages::COMPUTE),
                sampler_entry(7, wgpu::ShaderStages::COMPUTE),
                tex2d_entry(8, wgpu::ShaderStages::COMPUTE),
                tex2d_entry(9, wgpu::ShaderStages::COMPUTE),
                tex2d_entry(10, wgpu::ShaderStages::COMPUTE),
                storage_tex2d_wo_entry(11, wgpu::TextureFormat::Rgba16Float),
                storage_tex2d_wo_entry(12, wgpu::TextureFormat::Rgba16Float),
            ],
        });
        let rad_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("bl_rad_pl"),
            bind_group_layouts: &[&radiance_bgl],
            push_constant_ranges: &[],
        });
        let cascades_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("bl_cascades_pipe"),
            layout: Some(&rad_pl),
            module: &rad_shader,
            entry_point: "cs_cascades",
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let reference_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("bl_reference_pipe"),
            layout: Some(&rad_pl),
            module: &rad_shader,
            entry_point: "cs_reference",
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        // Composite Pipeline
        let composite_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bl_comp_bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT),
                storage_ro_entry(1, wgpu::ShaderStages::FRAGMENT),
                storage_ro_entry(2, wgpu::ShaderStages::FRAGMENT),
                storage_ro_entry(3, wgpu::ShaderStages::FRAGMENT),
                tex2d_entry(4, wgpu::ShaderStages::FRAGMENT),
                tex2d_entry(5, wgpu::ShaderStages::FRAGMENT),
                tex2d_entry(6, wgpu::ShaderStages::FRAGMENT),
                tex2d_entry(7, wgpu::ShaderStages::FRAGMENT),
                tex2d_entry(8, wgpu::ShaderStages::FRAGMENT),
                tex2d_entry(9, wgpu::ShaderStages::FRAGMENT),
                tex2d_entry(10, wgpu::ShaderStages::FRAGMENT),
                tex2d_entry(11, wgpu::ShaderStages::FRAGMENT),
            ],
        });
        let composite_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("bl_comp_pl"),
            bind_group_layouts: &[&composite_bgl],
            push_constant_ranges: &[],
        });
        let composite_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("bl_comp_pipe"),
            layout: Some(&composite_pl),
            vertex: wgpu::VertexState {
                module: &comp_shader,
                entry_point: "vs_main",
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &comp_shader,
                entry_point: "fs_main",
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8UnormSrgb,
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

        let targets = ViewportTargets::new(&device, 640, 480);

        let (bake_bg_c0, bake_bg_c1, bake_bg_c2) = build_bake_bgs(
            &device,
            &bake_bgl,
            &scene_uniform_buf,
            &bvh_nodes_buf,
            &bvh_tris_buf,
            &lights_buf,
            &c0_view,
            &c1_view,
            &c2_view,
            &dummy_3d_view,
            &cache_sampler,
        );
        let (rad_bg_active, rad_bg_ref, composite_bg) = build_render_bgs(
            &device,
            &radiance_bgl,
            &composite_bgl,
            &scene_uniform_buf,
            &bvh_nodes_buf,
            &bvh_tris_buf,
            &lights_buf,
            &c0_view,
            &c1_view,
            &c2_view,
            &cache_sampler,
            &targets,
        );

        let stats = NarcBlenderStats {
            cache_vram_mb: cascades_vram_mb(),
            gpu_timestamps_used: u32::from(timestamps_enabled),
            ..Default::default()
        };

        Ok(Self {
            device,
            queue,
            timestamps_enabled,
            timestamp_period_ns,
            query_set,
            query_resolve,
            query_readback,
            staging_verts: Vec::new(),
            staging_tris: Vec::new(),
            staging_lights: Vec::new(),
            vertex_chunks,
            bvh_nodes_buf,
            bvh_node_count: 0,
            bvh_tris_buf,
            bvh_tri_count: 0,
            lights_buf,
            light_count: 0,
            scene_uniform_buf,
            bounds_min: Vec3::splat(-5.0),
            bounds_max: Vec3::splat(5.0),
            max_storage_bytes,
            max_buffer_bytes,
            _c0_tex: c0_tex,
            _c1_tex: c1_tex,
            _c2_tex: c2_tex,
            _dummy_3d: dummy_3d,
            c0_view,
            c1_view,
            c2_view,
            dummy_3d_view,
            cache_sampler,
            gbuffer_pipeline,
            gbuffer_bg,
            bake_c0_pipeline,
            bake_c1_pipeline,
            bake_c2_pipeline,
            bake_bgl,
            bake_bg_c0,
            bake_bg_c1,
            bake_bg_c2,
            cascades_pipeline,
            reference_pipeline,
            radiance_bgl,
            composite_pipeline,
            composite_bgl,
            targets,
            rad_bg_active,
            rad_bg_ref,
            composite_bg,
            stats,
            cascades_valid: false,
        })
    }

    pub fn begin_scene(&mut self) {
        self.staging_verts.clear();
        self.staging_tris.clear();
    }

    /// Appends pre-transformed world-space triangles from a Blender mesh.
    /// `positions` = 3*tri_count*3 floats, `normals` = 3*tri_count*3 floats.
    pub fn push_triangles(
        &mut self,
        positions: &[f32],
        normals: &[f32],
        base_color: [f32; 3],
        roughness: f32,
        metallic: f32,
        emission: [f32; 3],
    ) {
        let tri_count = positions.len() / 9;
        if normals.len() < tri_count * 9 {
            return;
        }
        self.staging_verts.reserve(tri_count * 3);
        self.staging_tris.reserve(tri_count);

        for t in 0..tri_count {
            let b = t * 9;
            let p0 = Vec3::new(positions[b], positions[b + 1], positions[b + 2]);
            let p1 = Vec3::new(positions[b + 3], positions[b + 4], positions[b + 5]);
            let p2 = Vec3::new(positions[b + 6], positions[b + 7], positions[b + 8]);

            let n0 = Vec3::new(normals[b], normals[b + 1], normals[b + 2]).normalize_or_zero();
            let n1 = Vec3::new(normals[b + 3], normals[b + 4], normals[b + 5]).normalize_or_zero();
            let n2 = Vec3::new(normals[b + 6], normals[b + 7], normals[b + 8]).normalize_or_zero();

            let packed_mat = BlenderVertexGpu::pack_mat(base_color, emission);
            for (p, n) in [(p0, n0), (p1, n1), (p2, n2)] {
                self.staging_verts.push(BlenderVertexGpu {
                    pos_rough: [p.x, p.y, p.z, roughness],
                    normal_metal: [n.x, n.y, n.z, metallic],
                    packed_mat,
                });
            }

            let e1 = p1 - p0;
            let e2 = p2 - p0;
            self.staging_tris.push(BvhTriGpu {
                v0_pad: [p0.x, p0.y, p0.z, 0.0],
                e1_pad: [e1.x, e1.y, e1.z, 0.0],
                e2_pad: [e2.x, e2.y, e2.z, 0.0],
                albedo_rough: [base_color[0], base_color[1], base_color[2], roughness],
                emissive_metal: [emission[0], emission[1], emission[2], metallic],
            });
        }
    }

    pub fn clear_lights(&mut self) {
        self.staging_lights.clear();
    }

    pub fn push_light(
        &mut self,
        kind: u32,
        pos: [f32; 3],
        dir: [f32; 3],
        color: [f32; 3],
        power: f32,
        radius: f32,
        spot_cos_outer: f32,
        spot_cos_inner: f32,
    ) {
        if self.staging_lights.len() >= MAX_LIGHTS {
            return;
        }
        let d = Vec3::from_array(dir).normalize_or_zero();
        self.staging_lights.push(BlenderLightGpu {
            pos_kind: [pos[0], pos[1], pos[2], kind as f32],
            dir_radius: [d.x, d.y, d.z, radius],
            color_power: [color[0], color[1], color[2], power],
            spot_params: [spot_cos_outer, spot_cos_inner, 0.0, 0.0],
        });
    }

    pub fn upload_lights(&mut self) {
        let mut padded = vec![BlenderLightGpu::zeroed(); MAX_LIGHTS];
        let count = self.staging_lights.len().min(MAX_LIGHTS);
        padded[..count].copy_from_slice(&self.staging_lights[..count]);
        self.queue
            .write_buffer(&self.lights_buf, 0, bytemuck::cast_slice(&padded));
        self.light_count = count as u32;
        self.stats.light_count = self.light_count;
    }

    /// Uploads chunked geometry, builds size-safe proxy BVH, and bakes 3-level FP16 Radiance Cascades on GPU.
    pub fn commit_scene_and_bake(
        &mut self,
        sky_horizon: [f32; 3],
        sky_zenith: [f32; 3],
        sky_strength: f32,
        gi_intensity: f32,
        bake_spp: u32,
    ) {
        self.upload_lights();

        // 1. Upload rasterization geometry in chunks (<= 64 MiB each, strictly within Metal max_buffer_size)
        self.vertex_chunks.clear();
        let vert_size = std::mem::size_of::<BlenderVertexGpu>() as u64;
        let max_chunk_bytes = self.max_buffer_bytes.min(64 * 1024 * 1024);
        // Align chunk vertex count to a multiple of 3 (complete triangles)
        let verts_per_chunk = (((max_chunk_bytes / vert_size) as usize) / 3) * 3;
        if verts_per_chunk >= 3 && !self.staging_verts.is_empty() {
            for (ci, slice) in self.staging_verts.chunks(verts_per_chunk).enumerate() {
                let buf = self
                    .device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some(&format!("bl_vb_chunk_{}", ci)),
                        contents: bytemuck::cast_slice(slice),
                        usage: wgpu::BufferUsages::VERTEX,
                    });
                self.vertex_chunks.push((buf, slice.len() as u32));
            }
        }

        // 2. Cap BVH triangles to stay strictly inside max_storage_buffer_binding_size AND keep GPU bake interactive
        let tri_stride = std::mem::size_of::<BvhTriGpu>() as u64;
        let node_stride = std::mem::size_of::<BvhNodeGpu>() as u64;
        let limit_by_tri_ssbo = (self.max_storage_bytes / tri_stride) as usize;
        let limit_by_node_ssbo = (self.max_storage_bytes / (node_stride * 2)) as usize;
        let max_bvh_tris = limit_by_tri_ssbo.min(limit_by_node_ssbo).min(250_000);

        let bvh_input: Vec<BvhTriGpu> = if self.staging_tris.len() > max_bvh_tris && max_bvh_tris > 0 {
            // Deterministic uniform stratified subsampling across all meshes for GI & shadow BVH
            let total = self.staging_tris.len();
            let mut sub = Vec::with_capacity(max_bvh_tris);
            for i in 0..max_bvh_tris {
                let idx = (i * total) / max_bvh_tris;
                sub.push(self.staging_tris[idx]);
            }
            sub
        } else {
            self.staging_tris.clone()
        };

        let (nodes, ordered_tris, bmin, bmax) = build_scene_bvh(&bvh_input);
        self.bounds_min = bmin;
        self.bounds_max = bmax;
        self.bvh_node_count = if bvh_input.is_empty() {
            0
        } else {
            nodes.len() as u32
        };
        self.bvh_tri_count = bvh_input.len() as u32;

        self.bvh_nodes_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("bl_bvh_nodes"),
                contents: bytemuck::cast_slice(&nodes),
                usage: wgpu::BufferUsages::STORAGE,
            });
        self.bvh_tris_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("bl_bvh_tris"),
                contents: bytemuck::cast_slice(&ordered_tris),
                usage: wgpu::BufferUsages::STORAGE,
            });

        self.rebuild_all_bind_groups();

        // Free large CPU staging buffers once uploaded to GPU
        let total_scene_tris = self.staging_tris.len() as u32;
        self.staging_verts.clear();
        self.staging_verts.shrink_to_fit();
        self.staging_tris.clear();
        self.staging_tris.shrink_to_fit();

        self.stats.triangle_count = total_scene_tris;
        self.stats.bvh_node_count = self.bvh_node_count;

        self.rebake_cascades_only(sky_horizon, sky_zenith, sky_strength, gi_intensity, bake_spp);
    }

    pub fn rebake_cascades_only(
        &mut self,
        sky_horizon: [f32; 3],
        sky_zenith: [f32; 3],
        sky_strength: f32,
        gi_intensity: f32,
        bake_spp: u32,
    ) {
        let ubo = BlenderSceneUniformsGpu {
            view_proj: [[0.0; 4]; 4],
            inv_view_proj: [[0.0; 4]; 4],
            camera_pos_exposure: [0.0, 0.0, 0.0, 1.0],
            bounds_min_lights: [
                self.bounds_min.x,
                self.bounds_min.y,
                self.bounds_min.z,
                self.light_count as f32,
            ],
            bounds_max_bounces: [
                self.bounds_max.x,
                self.bounds_max.y,
                self.bounds_max.z,
                gi_intensity,
            ],
            sky_horizon: [sky_horizon[0], sky_horizon[1], sky_horizon[2], sky_strength],
            sky_zenith: [sky_zenith[0], sky_zenith[1], sky_zenith[2], 0.5],
            flags: [0, 1, 1, 0],
            dims: [
                self.targets.width,
                self.targets.height,
                self.bvh_node_count,
                self.bvh_tri_count,
            ],
            c0_dims: C0_DIMS,
            c1_dims: C1_DIMS,
            c2_dims: C2_DIMS,
            params: [10.0, 0.0, 8.0, bake_spp.clamp(4, 32) as f32],
        };
        self.queue
            .write_buffer(&self.scene_uniform_buf, 0, bytemuck::bytes_of(&ubo));

        let start = Instant::now();
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("bl_bake_encoder"),
            });

        // Cascade 0
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("bl_bake_c0"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.bake_c0_pipeline);
            cpass.set_bind_group(0, &self.bake_bg_c0, &[]);
            cpass.dispatch_workgroups(
                (C0_DIMS[0] * C0_DIMS[3]).div_ceil(4),
                (C0_DIMS[1] * C0_DIMS[3]).div_ceil(4),
                C0_DIMS[2].div_ceil(4),
            );
        }
        // Cascade 1 (reads C0, writes residual to C1)
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("bl_bake_c1"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.bake_c1_pipeline);
            cpass.set_bind_group(0, &self.bake_bg_c1, &[]);
            cpass.dispatch_workgroups(
                (C1_DIMS[0] * C1_DIMS[3]).div_ceil(4),
                (C1_DIMS[1] * C1_DIMS[3]).div_ceil(4),
                C1_DIMS[2].div_ceil(4),
            );
        }
        // Cascade 2 (glossy directional probes)
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("bl_bake_c2"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.bake_c2_pipeline);
            cpass.set_bind_group(0, &self.bake_bg_c2, &[]);
            cpass.dispatch_workgroups(
                (C2_DIMS[0] * C2_DIMS[3]).div_ceil(4),
                (C2_DIMS[1] * C2_DIMS[3]).div_ceil(4),
                C2_DIMS[2].div_ceil(4),
            );
        }

        self.queue.submit(Some(encoder.finish()));
        self.device.poll(wgpu::Maintain::Wait);
        self.stats.last_bake_ms = (start.elapsed().as_secs_f64() * 1000.0) as f32;
        self.cascades_valid = true;
    }

    fn rebuild_all_bind_groups(&mut self) {
        let (b0, b1, b2) = build_bake_bgs(
            &self.device,
            &self.bake_bgl,
            &self.scene_uniform_buf,
            &self.bvh_nodes_buf,
            &self.bvh_tris_buf,
            &self.lights_buf,
            &self.c0_view,
            &self.c1_view,
            &self.c2_view,
            &self.dummy_3d_view,
            &self.cache_sampler,
        );
        self.bake_bg_c0 = b0;
        self.bake_bg_c1 = b1;
        self.bake_bg_c2 = b2;

        let (ra, rr, comp) = build_render_bgs(
            &self.device,
            &self.radiance_bgl,
            &self.composite_bgl,
            &self.scene_uniform_buf,
            &self.bvh_nodes_buf,
            &self.bvh_tris_buf,
            &self.lights_buf,
            &self.c0_view,
            &self.c1_view,
            &self.c2_view,
            &self.cache_sampler,
            &self.targets,
        );
        self.rad_bg_active = ra;
        self.rad_bg_ref = rr;
        self.composite_bg = comp;
    }

    fn ensure_size(&mut self, width: u32, height: u32) {
        let w = width.max(1);
        let h = height.max(1);
        if self.targets.width == w && self.targets.height == h {
            return;
        }
        self.targets = ViewportTargets::new(&self.device, w, h);
        self.rebuild_all_bind_groups();
    }

    /// Renders a frame to RGBA8 (bottom-up row order ready for Blender gpu.types.GPUTexture & RenderPass).
    pub fn render_rgba8(
        &mut self,
        width: u32,
        height: u32,
        cfg: &NarcBlenderRenderConfig,
        out_rgba8: &mut [u8],
    ) {
        let w = width.max(1);
        let h = height.max(1);
        if out_rgba8.len() < (w as usize * h as usize * 4) {
            return;
        }
        self.ensure_size(w, h);

        let vp = [
            [
                cfg.view_proj_col_major[0],
                cfg.view_proj_col_major[1],
                cfg.view_proj_col_major[2],
                cfg.view_proj_col_major[3],
            ],
            [
                cfg.view_proj_col_major[4],
                cfg.view_proj_col_major[5],
                cfg.view_proj_col_major[6],
                cfg.view_proj_col_major[7],
            ],
            [
                cfg.view_proj_col_major[8],
                cfg.view_proj_col_major[9],
                cfg.view_proj_col_major[10],
                cfg.view_proj_col_major[11],
            ],
            [
                cfg.view_proj_col_major[12],
                cfg.view_proj_col_major[13],
                cfg.view_proj_col_major[14],
                cfg.view_proj_col_major[15],
            ],
        ];
        let ivp = [
            [
                cfg.inv_view_proj_col_major[0],
                cfg.inv_view_proj_col_major[1],
                cfg.inv_view_proj_col_major[2],
                cfg.inv_view_proj_col_major[3],
            ],
            [
                cfg.inv_view_proj_col_major[4],
                cfg.inv_view_proj_col_major[5],
                cfg.inv_view_proj_col_major[6],
                cfg.inv_view_proj_col_major[7],
            ],
            [
                cfg.inv_view_proj_col_major[8],
                cfg.inv_view_proj_col_major[9],
                cfg.inv_view_proj_col_major[10],
                cfg.inv_view_proj_col_major[11],
            ],
            [
                cfg.inv_view_proj_col_major[12],
                cfg.inv_view_proj_col_major[13],
                cfg.inv_view_proj_col_major[14],
                cfg.inv_view_proj_col_major[15],
            ],
        ];

        let ubo = BlenderSceneUniformsGpu {
            view_proj: vp,
            inv_view_proj: ivp,
            camera_pos_exposure: [
                cfg.camera_pos[0],
                cfg.camera_pos[1],
                cfg.camera_pos[2],
                cfg.exposure,
            ],
            bounds_min_lights: [
                self.bounds_min.x,
                self.bounds_min.y,
                self.bounds_min.z,
                self.light_count as f32,
            ],
            bounds_max_bounces: [
                self.bounds_max.x,
                self.bounds_max.y,
                self.bounds_max.z,
                cfg.gi_intensity,
            ],
            sky_horizon: [
                cfg.sky_horizon[0],
                cfg.sky_horizon[1],
                cfg.sky_horizon[2],
                cfg.sky_strength,
            ],
            sky_zenith: [
                cfg.sky_zenith[0],
                cfg.sky_zenith[1],
                cfg.sky_zenith[2],
                cfg.split_x,
            ],
            flags: [
                cfg.render_mode,
                cfg.demodulate,
                cfg.shadows_enabled,
                cfg.split_screen,
            ],
            dims: [w, h, self.bvh_node_count, self.bvh_tri_count],
            c0_dims: C0_DIMS,
            c1_dims: C1_DIMS,
            c2_dims: C2_DIMS,
            params: [
                cfg.heatmap_gain,
                cfg.frame_seed as f32,
                cfg.ref_spp.clamp(1, 32) as f32,
                cfg.bake_spp.clamp(4, 32) as f32,
            ],
        };
        self.queue
            .write_buffer(&self.scene_uniform_buf, 0, bytemuck::bytes_of(&ubo));

        let cpu_start = Instant::now();
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("bl_frame_encoder"),
            });

        // Pass 1: G-Buffer
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("bl_gbuffer"),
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
                        view: &self.targets.normal_metal_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &self.targets.albedo_mask_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &self.targets.emission_ao_view,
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
                timestamp_writes: self.query_set.as_ref().map(|qs| {
                    wgpu::RenderPassTimestampWrites {
                        query_set: qs,
                        beginning_of_pass_write_index: Some(0),
                        end_of_pass_write_index: Some(1),
                    }
                }),
                occlusion_query_set: None,
            });
            if !self.vertex_chunks.is_empty() {
                rpass.set_pipeline(&self.gbuffer_pipeline);
                rpass.set_bind_group(0, &self.gbuffer_bg, &[]);
                for (buf, vcount) in &self.vertex_chunks {
                    if *vcount > 0 {
                        rpass.set_vertex_buffer(0, buf.slice(..));
                        rpass.draw(0..*vcount, 0..1);
                    }
                }
            }
        }

        // Pass 2: Indirect GI (NARC-RC FP16 3D Cascades or Reference BVH Path Tracer or Both)
        let wg_x = w.div_ceil(8);
        let wg_y = h.div_ceil(8);
        let need_both = cfg.split_screen != 0 || cfg.render_mode == 3;
        if need_both {
            {
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("bl_ref_gi"),
                    timestamp_writes: self.query_set.as_ref().map(|qs| {
                        wgpu::ComputePassTimestampWrites {
                            query_set: qs,
                            beginning_of_pass_write_index: Some(2),
                            end_of_pass_write_index: None,
                        }
                    }),
                });
                cpass.set_pipeline(&self.reference_pipeline);
                cpass.set_bind_group(0, &self.rad_bg_ref, &[]);
                cpass.dispatch_workgroups(wg_x, wg_y, 1);
            }
            {
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("bl_cascades_gi"),
                    timestamp_writes: self.query_set.as_ref().map(|qs| {
                        wgpu::ComputePassTimestampWrites {
                            query_set: qs,
                            beginning_of_pass_write_index: None,
                            end_of_pass_write_index: Some(3),
                        }
                    }),
                });
                cpass.set_pipeline(&self.cascades_pipeline);
                cpass.set_bind_group(0, &self.rad_bg_active, &[]);
                cpass.dispatch_workgroups(wg_x, wg_y, 1);
            }
        } else if cfg.render_mode == 1 {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("bl_ref_gi"),
                timestamp_writes: self.query_set.as_ref().map(|qs| {
                    wgpu::ComputePassTimestampWrites {
                        query_set: qs,
                        beginning_of_pass_write_index: Some(2),
                        end_of_pass_write_index: Some(3),
                    }
                }),
            });
            cpass.set_pipeline(&self.reference_pipeline);
            cpass.set_bind_group(0, &self.rad_bg_active, &[]);
            cpass.dispatch_workgroups(wg_x, wg_y, 1);
        } else {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("bl_cascades_gi"),
                timestamp_writes: self.query_set.as_ref().map(|qs| {
                    wgpu::ComputePassTimestampWrites {
                        query_set: qs,
                        beginning_of_pass_write_index: Some(2),
                        end_of_pass_write_index: Some(3),
                    }
                }),
            });
            cpass.set_pipeline(&self.cascades_pipeline);
            cpass.set_bind_group(0, &self.rad_bg_active, &[]);
            cpass.dispatch_workgroups(wg_x, wg_y, 1);
        }

        // Pass 3: Composite + Dynamic Lights + Live BVH Shadows
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("bl_composite"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.targets.color_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: self.query_set.as_ref().map(|qs| {
                    wgpu::RenderPassTimestampWrites {
                        query_set: qs,
                        beginning_of_pass_write_index: Some(4),
                        end_of_pass_write_index: Some(5),
                    }
                }),
                occlusion_query_set: None,
            });
            rpass.set_pipeline(&self.composite_pipeline);
            rpass.set_bind_group(0, &self.composite_bg, &[]);
            rpass.draw(0..3, 0..1);
        }

        if let (Some(qs), Some(res), Some(rb)) = (
            self.query_set.as_ref(),
            self.query_resolve.as_ref(),
            self.query_readback.as_ref(),
        ) {
            encoder.resolve_query_set(qs, 0..6, res, 0);
            encoder.copy_buffer_to_buffer(res, 0, rb, 0, 48);
        }

        encoder.copy_texture_to_buffer(
            wgpu::ImageCopyTexture {
                texture: &self.targets.color_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::ImageCopyBuffer {
                buffer: &self.targets.readback_buf,
                layout: wgpu::ImageDataLayout {
                    offset: 0,
                    bytes_per_row: Some(self.targets.padded_bytes_per_row),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );

        self.queue.submit(Some(encoder.finish()));

        // Map color readback + optional timestamp readback in one poll
        let img_ready = Arc::new(AtomicBool::new(false));
        let img_flag = Arc::clone(&img_ready);
        self.targets
            .readback_buf
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |r| {
                if r.is_ok() {
                    img_flag.store(true, Ordering::Release);
                }
            });

        let ts_ready = Arc::new(AtomicBool::new(false));
        if let Some(rb) = self.query_readback.as_ref() {
            let ts_flag = Arc::clone(&ts_ready);
            rb.slice(..).map_async(wgpu::MapMode::Read, move |r| {
                if r.is_ok() {
                    ts_flag.store(true, Ordering::Release);
                }
            });
        }

        self.device.poll(wgpu::Maintain::Wait);

        if img_ready.load(Ordering::Acquire) {
            let data = self.targets.readback_buf.slice(..).get_mapped_range();
            let row_bytes = (w * 4) as usize;
            let padded = self.targets.padded_bytes_per_row as usize;
            // Flip Y so row 0 is bottom of image (Blender OpenGL/Metal texture & RenderPass convention)
            for y in 0..(h as usize) {
                let src_y = (h as usize - 1) - y;
                let src = &data[src_y * padded..src_y * padded + row_bytes];
                let dst = &mut out_rgba8[y * row_bytes..(y + 1) * row_bytes];
                dst.copy_from_slice(src);
            }
            drop(data);
            self.targets.readback_buf.unmap();
        }

        if let Some(rb) = self.query_readback.as_ref() {
            if ts_ready.load(Ordering::Acquire) {
                let data = rb.slice(..).get_mapped_range();
                let ticks: &[u64] = bytemuck::cast_slice(&data);
                if ticks.len() >= 6 {
                    let span = |a: u64, b: u64| -> f64 {
                        if b >= a {
                            ((b - a) as f64) * self.timestamp_period_ns * 1e-6
                        } else {
                            0.0
                        }
                    };
                    let total = span(ticks[0], ticks[1])
                        + span(ticks[2], ticks[3])
                        + span(ticks[4], ticks[5]);
                    self.stats.last_frame_ms = total as f32;
                }
                drop(data);
                rb.unmap();
            }
        } else if !self.timestamps_enabled {
            self.stats.last_frame_ms = (cpu_start.elapsed().as_secs_f64() * 1000.0) as f32;
        }
    }

    pub fn stats(&self) -> NarcBlenderStats {
        self.stats
    }
}

fn create_cascade_3d(
    device: &wgpu::Device,
    label: &str,
    dims: [u32; 4],
) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: dims[0] * dims[3],
            height: dims[1] * dims[3],
            depth_or_array_layers: dims[2],
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

#[allow(clippy::too_many_arguments)]
fn build_bake_bgs(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    ubo: &wgpu::Buffer,
    nodes: &wgpu::Buffer,
    tris: &wgpu::Buffer,
    lights: &wgpu::Buffer,
    c0: &wgpu::TextureView,
    c1: &wgpu::TextureView,
    c2: &wgpu::TextureView,
    dummy: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
) -> (wgpu::BindGroup, wgpu::BindGroup, wgpu::BindGroup) {
    let make = |label: &str,
                b0: &wgpu::TextureView,
                b1: &wgpu::TextureView,
                out: &wgpu::TextureView| {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ubo.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: nodes.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: tris.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: lights.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(b0),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(b1),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(out),
                },
            ],
        })
    };

    (
        make("bl_bake_bg_c0", dummy, dummy, c0),
        make("bl_bake_bg_c1", c0, dummy, c1),
        make("bl_bake_bg_c2", c0, c1, c2),
    )
}

#[allow(clippy::too_many_arguments)]
fn build_render_bgs(
    device: &wgpu::Device,
    rad_bgl: &wgpu::BindGroupLayout,
    comp_bgl: &wgpu::BindGroupLayout,
    ubo: &wgpu::Buffer,
    nodes: &wgpu::Buffer,
    tris: &wgpu::Buffer,
    lights: &wgpu::Buffer,
    c0: &wgpu::TextureView,
    c1: &wgpu::TextureView,
    c2: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
    targets: &ViewportTargets,
) -> (wgpu::BindGroup, wgpu::BindGroup, wgpu::BindGroup) {
    let make_rad = |label: &str, out_d: &wgpu::TextureView, out_g: &wgpu::TextureView| {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: rad_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ubo.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: nodes.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: tris.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: lights.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(c0),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(c1),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(c2),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::TextureView(&targets.pos_rough_view),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: wgpu::BindingResource::TextureView(&targets.normal_metal_view),
                },
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: wgpu::BindingResource::TextureView(&targets.albedo_mask_view),
                },
                wgpu::BindGroupEntry {
                    binding: 11,
                    resource: wgpu::BindingResource::TextureView(out_d),
                },
                wgpu::BindGroupEntry {
                    binding: 12,
                    resource: wgpu::BindingResource::TextureView(out_g),
                },
            ],
        })
    };

    let rad_active = make_rad(
        "bl_rad_bg_active",
        &targets.active_diff_view,
        &targets.active_glossy_view,
    );
    let rad_ref = make_rad(
        "bl_rad_bg_ref",
        &targets.ref_diff_view,
        &targets.ref_glossy_view,
    );

    let comp = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("bl_comp_bg"),
        layout: comp_bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: ubo.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: nodes.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: tris.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: lights.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::TextureView(&targets.pos_rough_view),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: wgpu::BindingResource::TextureView(&targets.normal_metal_view),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: wgpu::BindingResource::TextureView(&targets.albedo_mask_view),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: wgpu::BindingResource::TextureView(&targets.emission_ao_view),
            },
            wgpu::BindGroupEntry {
                binding: 8,
                resource: wgpu::BindingResource::TextureView(&targets.active_diff_view),
            },
            wgpu::BindGroupEntry {
                binding: 9,
                resource: wgpu::BindingResource::TextureView(&targets.active_glossy_view),
            },
            wgpu::BindGroupEntry {
                binding: 10,
                resource: wgpu::BindingResource::TextureView(&targets.ref_diff_view),
            },
            wgpu::BindGroupEntry {
                binding: 11,
                resource: wgpu::BindingResource::TextureView(&targets.ref_glossy_view),
            },
        ],
    });

    (rad_active, rad_ref, comp)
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

fn tex2d_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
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

fn storage_tex2d_wo_entry(binding: u32, format: wgpu::TextureFormat) -> wgpu::BindGroupLayoutEntry {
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

fn storage_tex3d_wo_entry(binding: u32, format: wgpu::TextureFormat) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format,
            view_dimension: wgpu::TextureViewDimension::D3,
        },
        count: None,
    }
}
