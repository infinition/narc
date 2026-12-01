use std::path::Path;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
use std::time::Instant;

use anyhow::{anyhow, Result};
use bytemuck::Zeroable;
use glam::{Mat4, Vec3};
use narc_core::{f16_to_f32, pack_rgba16f};
use narc_shader::{
    compile_material_graphs_wgsl, compile_world_bake_wgsl, MaterialGraphSet, WorldGraphIr,
};
use wgpu::util::DeviceExt;

use crate::bvh::build_scene_bvh;
use crate::mesh::{build_indexed_vertices_with_tangents, resample_rgba8_to_layer};
use crate::types::{
    cascades_vram_mb, BlenderInstanceGpu, BlenderLightGpu, BlenderSceneUniformsGpu,
    BlenderVertexGpu, BvhNodeGpu, BvhTriGpu, MaterialGpu, NarcBlenderRenderConfig,
    NarcBlenderStats, NarcMaterialDesc, C0_DIMS, C1_DIMS, C2_DIMS, MAX_LIGHTS, MAX_TEX_LAYERS,
    TEX_ARRAY_SIZE,
};

struct GpuMesh {
    vb: wgpu::Buffer,
    ib: wgpu::Buffer,
    index_count: u32,
}

struct DrawBatch {
    mesh_idx: usize,
    first_instance: u32,
    instance_count: u32,
    world_aabb_min: Vec3,
    world_aabb_max: Vec3,
}

struct StagingMesh {
    verts: Vec<BlenderVertexGpu>,
    indices: Vec<u32>,
    local_min: Vec3,
    local_max: Vec3,
    instances: Vec<BlenderInstanceGpu>,
}

struct ViewportTargets {
    width: u32,
    height: u32,
    pos_rough_view: wgpu::TextureView,
    normal_metal_tex: wgpu::Texture,
    normal_metal_view: wgpu::TextureView,
    albedo_sss_view: wgpu::TextureView,
    emission_mask_view: wgpu::TextureView,
    local_mat_view: wgpu::TextureView,
    uv_depth_tex: wgpu::Texture,
    uv_depth_view: wgpu::TextureView,
    depth_view: wgpu::TextureView,
    active_diff_view: wgpu::TextureView,
    active_glossy_view: wgpu::TextureView,
    ref_diff_view: wgpu::TextureView,
    ref_glossy_view: wgpu::TextureView,
    shadows_ao_half_view: wgpu::TextureView,
    accum_tex: wgpu::Texture,
    accum_view: wgpu::TextureView,
    prev_accum_tex: wgpu::Texture,
    prev_accum_view: wgpu::TextureView,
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
        let gb_copy = gb | wgpu::TextureUsages::COPY_SRC;
        let gi = wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING;

        let (t0, pos_rough_view) = make("bl_gb_pos", wgpu::TextureFormat::Rgba16Float, gb);
        let (normal_metal_tex, normal_metal_view) =
            make("bl_gb_norm", wgpu::TextureFormat::Rgba16Float, gb_copy);
        let (t2, albedo_sss_view) = make("bl_gb_alb", wgpu::TextureFormat::Rgba8Unorm, gb);
        let (t3, emission_mask_view) = make("bl_gb_emis", wgpu::TextureFormat::Rgba16Float, gb);
        let (t_local, local_mat_view) =
            make("bl_gb_local_mat", wgpu::TextureFormat::Rgba32Float, gb);
        let (uv_depth_tex, uv_depth_view) =
            make("bl_gb_uv_depth", wgpu::TextureFormat::Rgba32Float, gb_copy);
        let (t4, depth_view) = make(
            "bl_gb_depth",
            wgpu::TextureFormat::Depth32Float,
            wgpu::TextureUsages::RENDER_ATTACHMENT,
        );
        let (t5, active_diff_view) = make("bl_active_diff", wgpu::TextureFormat::Rgba16Float, gi);
        let (t6, active_glossy_view) = make("bl_active_gloss", wgpu::TextureFormat::Rgba16Float, gi);
        let (t7, ref_diff_view) = make("bl_ref_diff", wgpu::TextureFormat::Rgba16Float, gi);
        let (t8, ref_glossy_view) = make("bl_ref_gloss", wgpu::TextureFormat::Rgba16Float, gi);

        let half_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("bl_shadows_ao_half"),
            size: wgpu::Extent3d {
                width: w.div_ceil(2),
                height: h.div_ceil(2),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: gi,
            view_formats: &[],
        });
        let shadows_ao_half_view = half_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let (accum_tex, accum_view) = make(
            "bl_accum_hdr",
            wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        );
        let (prev_accum_tex, prev_accum_view) = make(
            "bl_prev_accum_hdr",
            wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        );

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
            normal_metal_tex,
            normal_metal_view,
            albedo_sss_view,
            emission_mask_view,
            local_mat_view,
            uv_depth_tex,
            uv_depth_view,
            depth_view,
            active_diff_view,
            active_glossy_view,
            ref_diff_view,
            ref_glossy_view,
            shadows_ao_half_view,
            accum_tex,
            accum_view,
            prev_accum_tex,
            prev_accum_view,
            color_tex,
            color_view,
            readback_buf,
            padded_bytes_per_row,
            _textures: vec![t0, t2, t3, t_local, t4, t5, t6, t7, t8, half_tex],
        }
    }
}

fn halton(mut index: u32, base: u32) -> f32 {
    let mut f = 1.0_f32;
    let mut r = 0.0_f32;
    let inv = 1.0 / base as f32;
    while index > 0 {
        f *= inv;
        r += f * (index % base) as f32;
        index /= base;
    }
    r
}

pub struct BlenderNarcEngine {
    device: wgpu::Device,
    queue: wgpu::Queue,
    timestamps_enabled: bool,
    timestamp_period_ns: f64,
    query_set: Option<wgpu::QuerySet>,
    query_resolve: Option<wgpu::Buffer>,
    query_readback: Option<wgpu::Buffer>,
    max_storage_bytes: u64,
    max_buffer_bytes: u64,

    // Staging CPU scene data during sync
    staging_meshes: Vec<StagingMesh>,
    staging_materials: Vec<MaterialGpu>,
    staging_color_layers: Vec<Vec<u8>>,
    staging_data_layers: Vec<Vec<u8>>,
    staging_lights: Vec<BlenderLightGpu>,
    staging_hdri: Option<(u32, u32, Vec<u16>)>,
    staging_material_graphs_json: Option<String>,
    staging_world_graph_json: Option<String>,
    last_compiled_materials_wgsl: String,
    last_compiled_world_wgsl: String,

    // GPU scene resources
    gpu_meshes: Vec<GpuMesh>,
    draw_batches: Vec<DrawBatch>,
    instance_buf: wgpu::Buffer,
    materials_buf: wgpu::Buffer,
    bvh_nodes_buf: wgpu::Buffer,
    bvh_node_count: u32,
    bvh_tris_buf: wgpu::Buffer,
    bvh_tri_count: u32,
    lights_buf: wgpu::Buffer,
    light_count: u32,
    scene_uniform_buf: wgpu::Buffer,
    bounds_min: Vec3,
    bounds_max: Vec3,

    // Material texture arrays + World HDRI
    _color_tex_arr: wgpu::Texture,
    color_tex_arr_view: wgpu::TextureView,
    _data_tex_arr: wgpu::Texture,
    data_tex_arr_view: wgpu::TextureView,
    _env_hdri_tex: wgpu::Texture,
    env_hdri_view: wgpu::TextureView,
    has_hdri: bool,
    world_baked_procedural: bool,
    mat_sampler: wgpu::Sampler,

    // GPU-resident FP16 3D Radiance Cascades textures
    _c0_raw_tex: wgpu::Texture,
    _c0_tex: wgpu::Texture,
    _c1_tex: wgpu::Texture,
    _c2_tex: wgpu::Texture,
    _dummy_3d: wgpu::Texture,
    c0_raw_view: wgpu::TextureView,
    c0_view: wgpu::TextureView,
    c1_view: wgpu::TextureView,
    c2_view: wgpu::TextureView,
    dummy_3d_view: wgpu::TextureView,
    cache_sampler: wgpu::Sampler,

    // Pipelines & layouts
    gbuffer_pipeline: wgpu::RenderPipeline,
    gbuffer_bgl: wgpu::BindGroupLayout,
    gbuffer_bg: wgpu::BindGroup,

    bake_c0_pipeline: wgpu::ComputePipeline,
    smooth_c0_pipeline: wgpu::ComputePipeline,
    bake_c1_pipeline: wgpu::ComputePipeline,
    bake_c2_pipeline: wgpu::ComputePipeline,
    bake_bgl: wgpu::BindGroupLayout,
    bake_bg_c0: wgpu::BindGroup,
    smooth_bg_c0: wgpu::BindGroup,
    bake_bg_c1: wgpu::BindGroup,
    bake_bg_c2: wgpu::BindGroup,

    shadows_ao_pipeline: wgpu::ComputePipeline,
    shadows_ao_bgl: wgpu::BindGroupLayout,
    shadows_ao_bg: wgpu::BindGroup,

    cascades_pipeline: wgpu::ComputePipeline,
    reference_pipeline: wgpu::ComputePipeline,
    radiance_bgl: wgpu::BindGroupLayout,

    composite_pipeline: wgpu::RenderPipeline,
    composite_pl: wgpu::PipelineLayout,
    composite_bgl: wgpu::BindGroupLayout,

    // Viewport-sized targets & bind groups
    targets: ViewportTargets,
    rad_bg_active: wgpu::BindGroup,
    rad_bg_ref: wgpu::BindGroup,
    composite_bg: wgpu::BindGroup,

    // Temporal motion-vector history
    prev_view_proj: [[f32; 4]; 4],
    prev_dims: (u32, u32),

    stats: NarcBlenderStats,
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
                count: 8,
            });
            let res = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("bl_ts_resolve"),
                size: 64,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let rb = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("bl_ts_readback"),
                size: 64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            (Some(qs), Some(res), Some(rb))
        } else {
            (None, None, None)
        };

        // Initial placeholder buffers
        let instance_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("bl_instances"),
            contents: bytemuck::bytes_of(&BlenderInstanceGpu::zeroed()),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let materials_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("bl_materials"),
            contents: bytemuck::bytes_of(&MaterialGpu::default()),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let bvh_nodes_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("bl_bvh_nodes"),
            contents: bytemuck::bytes_of(&BvhNodeGpu::zeroed()),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let bvh_tris_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("bl_bvh_tris"),
            contents: bytemuck::bytes_of(&BvhTriGpu::zeroed()),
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

        let (color_tex_arr, color_tex_arr_view) = create_tex_array(
            &device,
            &queue,
            "bl_color_tex_arr",
            wgpu::TextureFormat::Rgba8UnormSrgb,
            &[],
        );
        let (data_tex_arr, data_tex_arr_view) = create_tex_array(
            &device,
            &queue,
            "bl_data_tex_arr",
            wgpu::TextureFormat::Rgba8Unorm,
            &[],
        );
        let (env_hdri_tex, env_hdri_view) = create_hdri_tex(&device, &queue, 1, 1, &[0u16; 4]);

        let mat_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("bl_mat_sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        // GPU-resident FP16 3D textures for Cascades 0 (raw + smoothed), 1, 2
        let (c0_raw_tex, c0_raw_view) = create_cascade_3d(&device, "bl_c0_raw_fp16", C0_DIMS);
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
        let shadows_ao_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("blender_shadows_ao_wgsl"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("../../../shaders/blender_shadows_ao.wgsl").into(),
            ),
        });

        // G-Buffer Pipeline (indexed geometry + GPU instancing + texture arrays)
        let gbuffer_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bl_gb_bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT),
                storage_ro_entry(1, wgpu::ShaderStages::FRAGMENT),
                tex2d_array_entry(2, wgpu::ShaderStages::FRAGMENT),
                tex2d_array_entry(3, wgpu::ShaderStages::FRAGMENT),
                sampler_entry(4, wgpu::ShaderStages::FRAGMENT),
            ],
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
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: 48,
                    shader_location: 3,
                    format: wgpu::VertexFormat::Float32x4,
                },
            ],
        };
        let inst_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<BlenderInstanceGpu>() as u64,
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
                buffers: &[v_layout, inst_layout],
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
                    Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba32Float,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba32Float,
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
                tex2d_filterable_entry(6, wgpu::ShaderStages::COMPUTE),
                sampler_entry(7, wgpu::ShaderStages::COMPUTE),
                storage_tex3d_wo_entry(8, wgpu::TextureFormat::Rgba16Float),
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
        let smooth_c0_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("bl_smooth_c0"),
            layout: Some(&bake_pl),
            module: &bake_shader,
            entry_point: "cs_smooth_c0",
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

        // Radiance Pipelines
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
                tex2d_filterable_entry(7, wgpu::ShaderStages::COMPUTE),
                sampler_entry(8, wgpu::ShaderStages::COMPUTE),
                tex2d_entry(9, wgpu::ShaderStages::COMPUTE),
                tex2d_entry(10, wgpu::ShaderStages::COMPUTE),
                tex2d_entry(11, wgpu::ShaderStages::COMPUTE),
                storage_tex2d_wo_entry(12, wgpu::TextureFormat::Rgba16Float),
                storage_tex2d_wo_entry(13, wgpu::TextureFormat::Rgba16Float),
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

        // Half-Res Coherent Soft BVH Shadows + GTAO Compute Pipeline
        let shadows_ao_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bl_shadows_ao_bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::COMPUTE),
                storage_ro_entry(1, wgpu::ShaderStages::COMPUTE),
                storage_ro_entry(2, wgpu::ShaderStages::COMPUTE),
                storage_ro_entry(3, wgpu::ShaderStages::COMPUTE),
                tex2d_entry(4, wgpu::ShaderStages::COMPUTE),
                tex2d_entry(5, wgpu::ShaderStages::COMPUTE),
                tex2d_entry(6, wgpu::ShaderStages::COMPUTE),
                storage_tex2d_wo_entry(7, wgpu::TextureFormat::Rgba16Float),
            ],
        });
        let shadows_ao_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("bl_shadows_ao_pl"),
            bind_group_layouts: &[&shadows_ao_bgl],
            push_constant_ranges: &[],
        });
        let shadows_ao_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("bl_shadows_ao_pipe"),
            layout: Some(&shadows_ao_pl),
            module: &shadows_ao_shader,
            entry_point: "cs_shadows_ao",
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        // Composite Pipeline (outputs sRGB color + linear HDR accumulation MRT)
        let composite_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bl_comp_bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT),
                storage_ro_entry(1, wgpu::ShaderStages::FRAGMENT),
                tex2d_entry(2, wgpu::ShaderStages::FRAGMENT),
                tex2d_entry(3, wgpu::ShaderStages::FRAGMENT),
                tex2d_entry(4, wgpu::ShaderStages::FRAGMENT),
                tex2d_entry(5, wgpu::ShaderStages::FRAGMENT),
                tex2d_entry(6, wgpu::ShaderStages::FRAGMENT),
                tex2d_entry(7, wgpu::ShaderStages::FRAGMENT),
                tex2d_entry(8, wgpu::ShaderStages::FRAGMENT),
                tex2d_entry(9, wgpu::ShaderStages::FRAGMENT),
                tex2d_filterable_entry(10, wgpu::ShaderStages::FRAGMENT),
                sampler_entry(11, wgpu::ShaderStages::FRAGMENT),
                tex2d_entry(12, wgpu::ShaderStages::FRAGMENT),
                tex2d_entry(13, wgpu::ShaderStages::FRAGMENT),
                tex2d_entry(14, wgpu::ShaderStages::FRAGMENT),
                tex2d_entry(15, wgpu::ShaderStages::FRAGMENT),
                tex2d_array_entry(16, wgpu::ShaderStages::FRAGMENT),
                tex2d_array_entry(17, wgpu::ShaderStages::FRAGMENT),
                sampler_entry(18, wgpu::ShaderStages::FRAGMENT),
            ],
        });
        let composite_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("bl_comp_pl"),
            bind_group_layouts: &[&composite_bgl],
            push_constant_ranges: &[],
        });
        let composite_pipeline = build_composite_pipeline(&device, &composite_pl, &comp_shader);

        let targets = ViewportTargets::new(&device, 640, 480);

        let gbuffer_bg = build_gbuffer_bg(
            &device,
            &gbuffer_bgl,
            &scene_uniform_buf,
            &materials_buf,
            &color_tex_arr_view,
            &data_tex_arr_view,
            &mat_sampler,
        );
        let (bake_bg_c0, smooth_bg_c0, bake_bg_c1, bake_bg_c2) = build_bake_bgs(
            &device,
            &bake_bgl,
            &scene_uniform_buf,
            &bvh_nodes_buf,
            &bvh_tris_buf,
            &lights_buf,
            &c0_raw_view,
            &c0_view,
            &c1_view,
            &c2_view,
            &dummy_3d_view,
            &env_hdri_view,
            &cache_sampler,
        );
        let (shadows_ao_bg, rad_bg_active, rad_bg_ref, composite_bg) = build_render_bgs(
            &device,
            &shadows_ao_bgl,
            &radiance_bgl,
            &composite_bgl,
            &scene_uniform_buf,
            &bvh_nodes_buf,
            &bvh_tris_buf,
            &lights_buf,
            &c0_view,
            &c1_view,
            &c2_view,
            &env_hdri_view,
            &cache_sampler,
            &color_tex_arr_view,
            &data_tex_arr_view,
            &mat_sampler,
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
            max_storage_bytes,
            max_buffer_bytes,
            staging_meshes: Vec::new(),
            staging_materials: Vec::new(),
            staging_color_layers: Vec::new(),
            staging_data_layers: Vec::new(),
            staging_lights: Vec::new(),
            staging_hdri: None,
            staging_material_graphs_json: None,
            staging_world_graph_json: None,
            last_compiled_materials_wgsl: String::new(),
            last_compiled_world_wgsl: String::new(),
            gpu_meshes: Vec::new(),
            draw_batches: Vec::new(),
            instance_buf,
            materials_buf,
            bvh_nodes_buf,
            bvh_node_count: 0,
            bvh_tris_buf,
            bvh_tri_count: 0,
            lights_buf,
            light_count: 0,
            scene_uniform_buf,
            bounds_min: Vec3::splat(-5.0),
            bounds_max: Vec3::splat(5.0),
            _color_tex_arr: color_tex_arr,
            color_tex_arr_view,
            _data_tex_arr: data_tex_arr,
            data_tex_arr_view,
            _env_hdri_tex: env_hdri_tex,
            env_hdri_view,
            has_hdri: false,
            world_baked_procedural: false,
            mat_sampler,
            _c0_raw_tex: c0_raw_tex,
            _c0_tex: c0_tex,
            _c1_tex: c1_tex,
            _c2_tex: c2_tex,
            _dummy_3d: dummy_3d,
            c0_raw_view,
            c0_view,
            c1_view,
            c2_view,
            dummy_3d_view,
            cache_sampler,
            gbuffer_pipeline,
            gbuffer_bgl,
            gbuffer_bg,
            bake_c0_pipeline,
            smooth_c0_pipeline,
            bake_c1_pipeline,
            bake_c2_pipeline,
            bake_bgl,
            bake_bg_c0,
            smooth_bg_c0,
            bake_bg_c1,
            bake_bg_c2,
            shadows_ao_pipeline,
            shadows_ao_bgl,
            shadows_ao_bg,
            cascades_pipeline,
            reference_pipeline,
            radiance_bgl,
            composite_pipeline,
            composite_pl,
            composite_bgl,
            targets,
            rad_bg_active,
            rad_bg_ref,
            composite_bg,
            prev_view_proj: Mat4::IDENTITY.to_cols_array_2d(),
            prev_dims: (0, 0),
            stats,
        })
    }

    pub fn begin_scene(&mut self) {
        self.staging_meshes.clear();
        self.staging_materials.clear();
        self.staging_color_layers.clear();
        self.staging_data_layers.clear();
        self.staging_hdri = None;
        self.staging_material_graphs_json = None;
        self.staging_world_graph_json = None;
    }

    pub fn set_material_graphs_json(&mut self, json: &str) {
        if json.trim().is_empty() {
            self.staging_material_graphs_json = None;
        } else {
            self.staging_material_graphs_json = Some(json.to_string());
        }
    }

    pub fn set_world_graph_json(&mut self, json: &str) {
        if json.trim().is_empty() {
            self.staging_world_graph_json = None;
        } else {
            self.staging_world_graph_json = Some(json.to_string());
        }
    }

    pub fn push_color_texture(&mut self, width: u32, height: u32, rgba8: &[u8]) -> i32 {
        if self.staging_color_layers.len() >= MAX_TEX_LAYERS {
            return -1;
        }
        let layer = resample_rgba8_to_layer(rgba8, width, height);
        let idx = self.staging_color_layers.len() as i32;
        self.staging_color_layers.push(layer);
        idx
    }

    pub fn push_data_texture(&mut self, width: u32, height: u32, rgba8: &[u8]) -> i32 {
        if self.staging_data_layers.len() >= MAX_TEX_LAYERS {
            return -1;
        }
        let layer = resample_rgba8_to_layer(rgba8, width, height);
        let idx = self.staging_data_layers.len() as i32;
        self.staging_data_layers.push(layer);
        idx
    }

    pub fn set_env_hdri(&mut self, width: u32, height: u32, rgba32f: &[f32]) {
        if width == 0 || height == 0 || rgba32f.len() < (width as usize * height as usize * 4) {
            return;
        }
        // Cap equirectangular HDRI at 1024x512 FP16 (4 MiB) for fast GPU sampling
        let dst_w = width.min(1024) as usize;
        let dst_h = height.min(512) as usize;
        let sw = width as usize;
        let sh = height as usize;
        let mut out = vec![0u16; dst_w * dst_h * 4];
        for y in 0..dst_h {
            let sy = (y * sh) / dst_h;
            for x in 0..dst_w {
                let sx = (x * sw) / dst_w;
                let si = (sy * sw + sx) * 4;
                let packed = pack_rgba16f([
                    rgba32f[si],
                    rgba32f[si + 1],
                    rgba32f[si + 2],
                    1.0,
                ]);
                let di = (y * dst_w + x) * 4;
                out[di..di + 4].copy_from_slice(&packed);
            }
        }
        self.staging_hdri = Some((dst_w as u32, dst_h as u32, out));
    }

    pub fn push_material(&mut self, desc: &NarcMaterialDesc) -> u32 {
        let id = self.staging_materials.len() as u32;
        self.staging_materials.push(MaterialGpu::from(desc));
        id
    }

    /// Registers a unique indexed mesh (returns mesh_id) for true GPU instancing.
    pub fn push_mesh_data(
        &mut self,
        positions: &[f32],
        normals: &[f32],
        uvs: &[f32],
        colors: &[f32],
        indices: &[u32],
    ) -> i32 {
        if positions.len() < 9 || indices.len() < 3 {
            return -1;
        }
        let (verts, local_min, local_max) =
            build_indexed_vertices_with_tangents(positions, normals, uvs, colors, indices);
        let mesh_id = self.staging_meshes.len() as i32;
        self.staging_meshes.push(StagingMesh {
            verts,
            indices: indices.to_vec(),
            local_min,
            local_max,
            instances: Vec::new(),
        });
        mesh_id
    }

    /// Adds a world-space instance of an existing indexed mesh with a material ID and object color.
    pub fn push_mesh_instance(
        &mut self,
        mesh_id: i32,
        mat_id: u32,
        model_col_major: &[f32; 16],
        obj_color: [f32; 3],
    ) {
        if mesh_id < 0 || (mesh_id as usize) >= self.staging_meshes.len() {
            return;
        }
        let to_u8 = |v: f32| -> u32 { (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u32 };
        let packed_col = to_u8(obj_color[0])
            | (to_u8(obj_color[1]) << 8)
            | (to_u8(obj_color[2]) << 16)
            | (255u32 << 24);

        let inst = BlenderInstanceGpu {
            model_c0: [
                model_col_major[0],
                model_col_major[1],
                model_col_major[2],
                model_col_major[3],
            ],
            model_c1: [
                model_col_major[4],
                model_col_major[5],
                model_col_major[6],
                model_col_major[7],
            ],
            model_c2: [
                model_col_major[8],
                model_col_major[9],
                model_col_major[10],
                model_col_major[11],
            ],
            model_c3: [
                model_col_major[12],
                model_col_major[13],
                model_col_major[14],
                model_col_major[15],
            ],
            meta_ids: [mat_id, packed_col, 0, 0],
        };
        self.staging_meshes[mesh_id as usize].instances.push(inst);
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

    /// Uploads indexed meshes, GPU instances, materials, texture arrays, HDRI, builds proxy BVH,
    /// and bakes 3-level FP16 3D Radiance Cascades on Metal GPU.
    pub fn commit_scene_and_bake(
        &mut self,
        sky_horizon: [f32; 3],
        sky_zenith: [f32; 3],
        sky_strength: f32,
        gi_intensity: f32,
        bake_spp: u32,
    ) {
        self.upload_lights();

        // 1. Upload materials SSBO
        if self.staging_materials.is_empty() {
            self.staging_materials.push(MaterialGpu::default());
        }
        self.materials_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("bl_materials"),
                contents: bytemuck::cast_slice(&self.staging_materials),
                usage: wgpu::BufferUsages::STORAGE,
            });

        // 2. Upload sRGB color & linear data texture arrays
        let (ctex, cview) = create_tex_array(
            &self.device,
            &self.queue,
            "bl_color_tex_arr",
            wgpu::TextureFormat::Rgba8UnormSrgb,
            &self.staging_color_layers,
        );
        self._color_tex_arr = ctex;
        self.color_tex_arr_view = cview;

        let (dtex, dview) = create_tex_array(
            &self.device,
            &self.queue,
            "bl_data_tex_arr",
            wgpu::TextureFormat::Rgba8Unorm,
            &self.staging_data_layers,
        );
        self._data_tex_arr = dtex;
        self.data_tex_arr_view = dview;
        self.stats.texture_count =
            (self.staging_color_layers.len() + self.staging_data_layers.len()) as u32;

        // 3. Upload World HDRI if provided, or bake procedural World shader graph on GPU (< 2 ms)
        self.world_baked_procedural = false;
        self.last_compiled_world_wgsl.clear();
        if let Some((hw, hh, ref words)) = self.staging_hdri {
            let (htex, hview) = create_hdri_tex(&self.device, &self.queue, hw, hh, words);
            self._env_hdri_tex = htex;
            self.env_hdri_view = hview;
            self.has_hdri = true;
        } else if let Some(world_json) = self.staging_world_graph_json.take() {
            if let Some((htex, hview, wgsl)) = self.bake_procedural_world_hdri(&world_json) {
                self._env_hdri_tex = htex;
                self.env_hdri_view = hview;
                self.has_hdri = true;
                self.world_baked_procedural = true;
                self.last_compiled_world_wgsl = wgsl;
            } else {
                let (htex, hview) = create_hdri_tex(&self.device, &self.queue, 1, 1, &[0u16; 4]);
                self._env_hdri_tex = htex;
                self.env_hdri_view = hview;
                self.has_hdri = false;
            }
        } else {
            let (htex, hview) = create_hdri_tex(&self.device, &self.queue, 1, 1, &[0u16; 4]);
            self._env_hdri_tex = htex;
            self.env_hdri_view = hview;
            self.has_hdri = false;
        }

        // 3b. Dynamically compile custom Blender/portable Shader Node graphs into WGSL pipeline
        self.last_compiled_materials_wgsl.clear();
        if let Some(mat_json) = self.staging_material_graphs_json.take() {
            self.compile_and_apply_material_graphs(&mat_json);
        } else {
            self.reset_to_default_composite_pipeline();
        }

        // 4. Upload indexed meshes + consolidated instance buffer, and collect stratified BVH triangles
        self.gpu_meshes.clear();
        self.draw_batches.clear();
        let mut all_instances: Vec<BlenderInstanceGpu> = Vec::new();
        let mut total_scene_tris: usize = 0;

        for sm in &self.staging_meshes {
            if sm.instances.is_empty() || sm.verts.is_empty() || sm.indices.len() < 3 {
                continue;
            }
            let vb_bytes = (sm.verts.len() * std::mem::size_of::<BlenderVertexGpu>()) as u64;
            let ib_bytes = (sm.indices.len() * std::mem::size_of::<u32>()) as u64;
            if vb_bytes > self.max_buffer_bytes || ib_bytes > self.max_buffer_bytes {
                continue;
            }
            let vb = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("bl_mesh_vb"),
                    contents: bytemuck::cast_slice(&sm.verts),
                    usage: wgpu::BufferUsages::VERTEX,
                });
            let ib = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("bl_mesh_ib"),
                    contents: bytemuck::cast_slice(&sm.indices),
                    usage: wgpu::BufferUsages::INDEX,
                });
            let mesh_idx = self.gpu_meshes.len();
            self.gpu_meshes.push(GpuMesh {
                vb,
                ib,
                index_count: sm.indices.len() as u32,
            });
            let first = all_instances.len() as u32;
            let count = sm.instances.len() as u32;
            let mut batch_min = Vec3::splat(f32::INFINITY);
            let mut batch_max = Vec3::splat(f32::NEG_INFINITY);
            for inst in &sm.instances {
                let model = Mat4::from_cols_array_2d(&[
                    inst.model_c0,
                    inst.model_c1,
                    inst.model_c2,
                    inst.model_c3,
                ]);
                let (wmin, wmax) = transform_aabb(model, sm.local_min, sm.local_max);
                batch_min = batch_min.min(wmin);
                batch_max = batch_max.max(wmax);
            }
            all_instances.extend_from_slice(&sm.instances);
            self.draw_batches.push(DrawBatch {
                mesh_idx,
                first_instance: first,
                instance_count: count,
                world_aabb_min: batch_min,
                world_aabb_max: batch_max,
            });
            total_scene_tris += (sm.indices.len() / 3) * sm.instances.len();
        }

        if all_instances.is_empty() {
            all_instances.push(BlenderInstanceGpu::zeroed());
        }
        self.instance_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("bl_instances"),
                contents: bytemuck::cast_slice(&all_instances),
                usage: wgpu::BufferUsages::VERTEX,
            });

        // 5. Build size-safe stratified proxy BVH (<= 420,000 triangles for fast GPU bake & soft shadows)
        let tri_stride = std::mem::size_of::<BvhTriGpu>() as u64;
        let node_stride = std::mem::size_of::<BvhNodeGpu>() as u64;
        let max_bvh_tris = ((self.max_storage_bytes / tri_stride) as usize)
            .min((self.max_storage_bytes / (node_stride * 2)) as usize)
            .min(420_000);

        let step = if total_scene_tris > max_bvh_tris && max_bvh_tris > 0 {
            total_scene_tris.div_ceil(max_bvh_tris)
        } else {
            1
        };

        let mut bvh_tris_in = Vec::with_capacity(total_scene_tris.min(max_bvh_tris));
        let mut tri_cursor = 0usize;

        for sm in &self.staging_meshes {
            let tri_len = sm.indices.len() / 3;
            for inst in &sm.instances {
                let model = Mat4::from_cols_array_2d(&[
                    inst.model_c0,
                    inst.model_c1,
                    inst.model_c2,
                    inst.model_c3,
                ]);
                let mat_id = (inst.meta_ids[0] as usize).min(self.staging_materials.len() - 1);
                let mat = self.staging_materials[mat_id];
                let use_vcol = mat.tex_ids1[2] != 0;

                let mut t = (step - (tri_cursor % step)) % step;
                while t < tri_len {
                    let i0 = sm.indices[t * 3] as usize;
                    let i1 = sm.indices[t * 3 + 1] as usize;
                    let i2 = sm.indices[t * 3 + 2] as usize;
                    if i0 < sm.verts.len() && i1 < sm.verts.len() && i2 < sm.verts.len() {
                        let p0 = model.transform_point3(Vec3::from_slice(&sm.verts[i0].pos_u[..3]));
                        let p1 = model.transform_point3(Vec3::from_slice(&sm.verts[i1].pos_u[..3]));
                        let p2 = model.transform_point3(Vec3::from_slice(&sm.verts[i2].pos_u[..3]));
                        let e1 = p1 - p0;
                        let e2 = p2 - p0;
                        let mut alb = [
                            mat.base_color_alpha[0],
                            mat.base_color_alpha[1],
                            mat.base_color_alpha[2],
                        ];
                        if use_vcol {
                            let c0 = sm.verts[i0].color;
                            alb[0] *= c0[0];
                            alb[1] *= c0[1];
                            alb[2] *= c0[2];
                        }
                        bvh_tris_in.push(BvhTriGpu {
                            v0_pad: [p0.x, p0.y, p0.z, 0.0],
                            e1_pad: [e1.x, e1.y, e1.z, 0.0],
                            e2_pad: [e2.x, e2.y, e2.z, 0.0],
                            albedo_rough: [alb[0], alb[1], alb[2], mat.pbr_params[0]],
                            emissive_metal: [
                                mat.emission_pad[0],
                                mat.emission_pad[1],
                                mat.emission_pad[2],
                                mat.pbr_params[1],
                            ],
                        });
                    }
                    t += step;
                }
                tri_cursor += tri_len;
            }
        }

        let (nodes, ordered_tris, bmin, bmax) = build_scene_bvh(&bvh_tris_in);
        self.bounds_min = bmin;
        self.bounds_max = bmax;
        self.bvh_node_count = if bvh_tris_in.is_empty() {
            0
        } else {
            nodes.len() as u32
        };
        self.bvh_tri_count = bvh_tris_in.len() as u32;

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

        // Free CPU staging memory immediately after GPU upload
        self.staging_meshes.clear();
        self.staging_meshes.shrink_to_fit();
        self.staging_color_layers.clear();
        self.staging_color_layers.shrink_to_fit();
        self.staging_data_layers.clear();
        self.staging_data_layers.shrink_to_fit();
        self.staging_hdri = None;

        self.stats.triangle_count = total_scene_tris as u32;
        self.stats.bvh_node_count = self.bvh_node_count;
        self.stats.draw_calls = self.draw_batches.len() as u32;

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
        let eff_sky_strength = if self.world_baked_procedural {
            1.0
        } else {
            sky_strength
        };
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
            sky_horizon: [sky_horizon[0], sky_horizon[1], sky_horizon[2], eff_sky_strength],
            sky_zenith: [sky_zenith[0], sky_zenith[1], sky_zenith[2], 0.5],
            flags: [0, 1, 1, 0],
            dims: [
                self.targets.width,
                self.targets.height,
                self.bvh_node_count,
                self.bvh_tri_count,
            ],
            flags2: [1, u32::from(self.has_hdri), 1, 2],
            c0_dims: C0_DIMS,
            c1_dims: C1_DIMS,
            c2_dims: C2_DIMS,
            params: [10.0, 0.0, 8.0, bake_spp.clamp(4, 32) as f32],
            post_params: [0.0, 0.0, 0.6, 0.7],
            prev_view_proj: Mat4::IDENTITY.to_cols_array_2d(),
        };
        self.queue
            .write_buffer(&self.scene_uniform_buf, 0, bytemuck::bytes_of(&ubo));

        let start = Instant::now();
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("bl_bake_encoder"),
            });

        // Cascade 0 raw bake -> 7-tap 3D intra-tile spatial smooth -> clean Cascade 0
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
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("bl_smooth_c0"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.smooth_c0_pipeline);
            cpass.set_bind_group(0, &self.smooth_bg_c0, &[]);
            cpass.dispatch_workgroups(
                (C0_DIMS[0] * C0_DIMS[3]).div_ceil(4),
                (C0_DIMS[1] * C0_DIMS[3]).div_ceil(4),
                C0_DIMS[2].div_ceil(4),
            );
        }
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
    }

    fn rebuild_all_bind_groups(&mut self) {
        self.gbuffer_bg = build_gbuffer_bg(
            &self.device,
            &self.gbuffer_bgl,
            &self.scene_uniform_buf,
            &self.materials_buf,
            &self.color_tex_arr_view,
            &self.data_tex_arr_view,
            &self.mat_sampler,
        );
        let (b0, s0, b1, b2) = build_bake_bgs(
            &self.device,
            &self.bake_bgl,
            &self.scene_uniform_buf,
            &self.bvh_nodes_buf,
            &self.bvh_tris_buf,
            &self.lights_buf,
            &self.c0_raw_view,
            &self.c0_view,
            &self.c1_view,
            &self.c2_view,
            &self.dummy_3d_view,
            &self.env_hdri_view,
            &self.cache_sampler,
        );
        self.bake_bg_c0 = b0;
        self.smooth_bg_c0 = s0;
        self.bake_bg_c1 = b1;
        self.bake_bg_c2 = b2;

        let (sao, ra, rr, comp) = build_render_bgs(
            &self.device,
            &self.shadows_ao_bgl,
            &self.radiance_bgl,
            &self.composite_bgl,
            &self.scene_uniform_buf,
            &self.bvh_nodes_buf,
            &self.bvh_tris_buf,
            &self.lights_buf,
            &self.c0_view,
            &self.c1_view,
            &self.c2_view,
            &self.env_hdri_view,
            &self.cache_sampler,
            &self.color_tex_arr_view,
            &self.data_tex_arr_view,
            &self.mat_sampler,
            &self.targets,
        );
        self.shadows_ao_bg = sao;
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

        let allow_reproj = cfg.accum_count == 0 && self.prev_dims == (w, h);
        let accum_count = if allow_reproj {
            0
        } else {
            cfg.accum_count.max(1)
        };
        let (jx, jy) = if accum_count > 1 {
            let idx = (accum_count % 32) + 1;
            (
                (halton(idx, 2) - 0.5) * 2.0 / w as f32,
                (halton(idx, 3) - 0.5) * 2.0 / h as f32,
            )
        } else {
            (0.0, 0.0)
        };

        // Scale AO radius gently to scene size (3.5% of bounding diagonal, clamped to [0.15, 1.8])
        let scene_diag = (self.bounds_max - self.bounds_min).length();
        let ao_radius = (scene_diag * 0.035).clamp(0.15, 1.8);
        let eff_sky_strength = if self.world_baked_procedural {
            1.0
        } else {
            cfg.sky_strength
        };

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
                eff_sky_strength,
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
            flags2: [
                accum_count,
                u32::from(self.has_hdri),
                cfg.ao_enabled,
                cfg.shadow_samples.clamp(1, 4),
            ],
            c0_dims: C0_DIMS,
            c1_dims: C1_DIMS,
            c2_dims: C2_DIMS,
            params: [
                cfg.heatmap_gain,
                cfg.frame_seed as f32,
                cfg.ref_spp.clamp(1, 32) as f32,
                cfg.bake_spp.clamp(4, 32) as f32,
            ],
            post_params: [jx, jy, ao_radius, cfg.ao_strength.clamp(0.0, 2.0)],
            prev_view_proj: self.prev_view_proj,
        };
        self.queue
            .write_buffer(&self.scene_uniform_buf, 0, bytemuck::bytes_of(&ubo));

        let cpu_start = Instant::now();
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("bl_frame_encoder"),
            });

        // Pass 1: Indexed + Instanced G-Buffer Rasterization (6 MRT targets)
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
                        view: &self.targets.albedo_sss_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &self.targets.emission_mask_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &self.targets.local_mat_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &self.targets.uv_depth_view,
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
            if !self.draw_batches.is_empty() {
                let vp_mat = Mat4::from_cols_array_2d(&vp);
                let planes = extract_frustum_planes(vp_mat);
                rpass.set_pipeline(&self.gbuffer_pipeline);
                rpass.set_bind_group(0, &self.gbuffer_bg, &[]);
                rpass.set_vertex_buffer(1, self.instance_buf.slice(..));
                for batch in &self.draw_batches {
                    if !aabb_in_frustum(&planes, batch.world_aabb_min, batch.world_aabb_max) {
                        continue;
                    }
                    let mesh = &self.gpu_meshes[batch.mesh_idx];
                    rpass.set_vertex_buffer(0, mesh.vb.slice(..));
                    rpass.set_index_buffer(mesh.ib.slice(..), wgpu::IndexFormat::Uint32);
                    let end = batch.first_instance + batch.instance_count;
                    rpass.draw_indexed(0..mesh.index_count, 0, batch.first_instance..end);
                }
            }
        }

        // Pass 2: Half-Resolution Coherent Soft BVH Shadows + GTAO Contact AO
        {
            let half_wg_x = w.div_ceil(2).div_ceil(8);
            let half_wg_y = h.div_ceil(2).div_ceil(8);
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("bl_shadows_ao_half"),
                timestamp_writes: self.query_set.as_ref().map(|qs| {
                    wgpu::ComputePassTimestampWrites {
                        query_set: qs,
                        beginning_of_pass_write_index: Some(2),
                        end_of_pass_write_index: Some(3),
                    }
                }),
            });
            cpass.set_pipeline(&self.shadows_ao_pipeline);
            cpass.set_bind_group(0, &self.shadows_ao_bg, &[]);
            cpass.dispatch_workgroups(half_wg_x, half_wg_y, 1);
        }

        // Pass 3: Indirect GI (FP16 3D Cascades or Reference BVH Path Tracer)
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
                            beginning_of_pass_write_index: Some(4),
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
                            end_of_pass_write_index: Some(5),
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
                        beginning_of_pass_write_index: Some(4),
                        end_of_pass_write_index: Some(5),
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
                        beginning_of_pass_write_index: Some(4),
                        end_of_pass_write_index: Some(5),
                    }
                }),
            });
            cpass.set_pipeline(&self.cascades_pipeline);
            cpass.set_bind_group(0, &self.rad_bg_active, &[]);
            cpass.dispatch_workgroups(wg_x, wg_y, 1);
        }

        // Pass 4: Composite + Joint Bilateral Upsample + EnvBRDF + SSS + AgX + TAA
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("bl_composite"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: &self.targets.color_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &self.targets.accum_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                ],
                depth_stencil_attachment: None,
                timestamp_writes: self.query_set.as_ref().map(|qs| {
                    wgpu::RenderPassTimestampWrites {
                        query_set: qs,
                        beginning_of_pass_write_index: Some(6),
                        end_of_pass_write_index: Some(7),
                    }
                }),
                occlusion_query_set: None,
            });
            rpass.set_pipeline(&self.composite_pipeline);
            rpass.set_bind_group(0, &self.composite_bg, &[]);
            rpass.draw(0..3, 0..1);
        }

        // Copy accumulated HDR frame to prev_accum_tex for next progressive TAA frame
        encoder.copy_texture_to_texture(
            wgpu::ImageCopyTexture {
                texture: &self.targets.accum_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::ImageCopyTexture {
                texture: &self.targets.prev_accum_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );

        if let (Some(qs), Some(res), Some(rb)) = (
            self.query_set.as_ref(),
            self.query_resolve.as_ref(),
            self.query_readback.as_ref(),
        ) {
            encoder.resolve_query_set(qs, 0..8, res, 0);
            encoder.copy_buffer_to_buffer(res, 0, rb, 0, 64);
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
                if ticks.len() >= 8 {
                    let span = |a: u64, b: u64| -> f64 {
                        if b >= a {
                            ((b - a) as f64) * self.timestamp_period_ns * 1e-6
                        } else {
                            0.0
                        }
                    };
                    let total = span(ticks[0], ticks[1])
                        + span(ticks[2], ticks[3])
                        + span(ticks[4], ticks[5])
                        + span(ticks[6], ticks[7]);
                    self.stats.last_frame_ms = total as f32;
                }
                drop(data);
                rb.unmap();
            }
        } else if !self.timestamps_enabled {
            self.stats.last_frame_ms = (cpu_start.elapsed().as_secs_f64() * 1000.0) as f32;
        }
        self.prev_view_proj = vp;
        self.prev_dims = (w, h);
        self.stats.accum_samples = accum_count;
    }

    /// Reads back the linear scene-referred HDR Combined pass, linear camera Depth pass, and World Normal pass
    /// from the most recently rendered frame (zero double-tonemap for F12 + Blender Compositor).
    pub fn readback_hdr_and_aov_passes(
        &self,
        out_hdr_rgba32f: &mut [f32],
        out_depth_f32: Option<&mut [f32]>,
        out_normal_rgb32f: Option<&mut [f32]>,
    ) {
        let w = self.targets.width;
        let h = self.targets.height;
        let pix_count = (w as usize) * (h as usize);
        if out_hdr_rgba32f.len() < pix_count * 4 {
            return;
        }
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let hdr_padded = (w * 8).div_ceil(align) * align;
        let hdr_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bl_hdr_readback"),
            size: (hdr_padded as u64) * (h as u64),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let depth_padded = (w * 16).div_ceil(align) * align;
        let depth_buf = out_depth_f32.as_ref().map(|_| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("bl_depth_readback"),
                size: (depth_padded as u64) * (h as u64),
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });

        let norm_padded = (w * 8).div_ceil(align) * align;
        let norm_buf = out_normal_rgb32f.as_ref().map(|_| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("bl_norm_readback"),
                size: (norm_padded as u64) * (h as u64),
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("bl_aov_readback_enc"),
            });
        let extent = wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        };
        encoder.copy_texture_to_buffer(
            wgpu::ImageCopyTexture {
                texture: &self.targets.accum_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::ImageCopyBuffer {
                buffer: &hdr_buf,
                layout: wgpu::ImageDataLayout {
                    offset: 0,
                    bytes_per_row: Some(hdr_padded),
                    rows_per_image: Some(h),
                },
            },
            extent,
        );
        if let Some(ref db) = depth_buf {
            encoder.copy_texture_to_buffer(
                wgpu::ImageCopyTexture {
                    texture: &self.targets.uv_depth_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::ImageCopyBuffer {
                    buffer: db,
                    layout: wgpu::ImageDataLayout {
                        offset: 0,
                        bytes_per_row: Some(depth_padded),
                        rows_per_image: Some(h),
                    },
                },
                extent,
            );
        }
        if let Some(ref nb) = norm_buf {
            encoder.copy_texture_to_buffer(
                wgpu::ImageCopyTexture {
                    texture: &self.targets.normal_metal_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::ImageCopyBuffer {
                    buffer: nb,
                    layout: wgpu::ImageDataLayout {
                        offset: 0,
                        bytes_per_row: Some(norm_padded),
                        rows_per_image: Some(h),
                    },
                },
                extent,
            );
        }
        self.queue.submit(Some(encoder.finish()));

        let f_hdr = Arc::new(AtomicBool::new(false));
        let fh = Arc::clone(&f_hdr);
        hdr_buf.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            if r.is_ok() {
                fh.store(true, Ordering::Release);
            }
        });
        let f_depth = Arc::new(AtomicBool::new(false));
        if let Some(ref db) = depth_buf {
            let fd = Arc::clone(&f_depth);
            db.slice(..).map_async(wgpu::MapMode::Read, move |r| {
                if r.is_ok() {
                    fd.store(true, Ordering::Release);
                }
            });
        }
        let f_norm = Arc::new(AtomicBool::new(false));
        if let Some(ref nb) = norm_buf {
            let fnm = Arc::clone(&f_norm);
            nb.slice(..).map_async(wgpu::MapMode::Read, move |r| {
                if r.is_ok() {
                    fnm.store(true, Ordering::Release);
                }
            });
        }
        self.device.poll(wgpu::Maintain::Wait);

        if f_hdr.load(Ordering::Acquire) {
            let data = hdr_buf.slice(..).get_mapped_range();
            let stride = hdr_padded as usize;
            for y in 0..(h as usize) {
                let src_y = (h as usize - 1) - y;
                let row = &data[src_y * stride..src_y * stride + (w as usize) * 8];
                let words: &[u16] = bytemuck::cast_slice(row);
                let dst_base = y * (w as usize) * 4;
                for x in 0..(w as usize) {
                    let s = x * 4;
                    let d = dst_base + s;
                    out_hdr_rgba32f[d] = f16_to_f32(words[s]).max(0.0);
                    out_hdr_rgba32f[d + 1] = f16_to_f32(words[s + 1]).max(0.0);
                    out_hdr_rgba32f[d + 2] = f16_to_f32(words[s + 2]).max(0.0);
                    out_hdr_rgba32f[d + 3] = 1.0;
                }
            }
            drop(data);
            hdr_buf.unmap();
        }

        if let (Some(db), Some(out_d)) = (depth_buf, out_depth_f32) {
            if f_depth.load(Ordering::Acquire) && out_d.len() >= pix_count {
                let data = db.slice(..).get_mapped_range();
                let stride = depth_padded as usize;
                for y in 0..(h as usize) {
                    let src_y = (h as usize - 1) - y;
                    let row = &data[src_y * stride..src_y * stride + (w as usize) * 16];
                    let floats: &[f32] = bytemuck::cast_slice(row);
                    let dst_base = y * (w as usize);
                    for x in 0..(w as usize) {
                        let mask = floats[x * 4 + 3];
                        out_d[dst_base + x] = if mask > 0.5 { floats[x * 4 + 2] } else { 1e10 };
                    }
                }
                drop(data);
                db.unmap();
            }
        }

        if let (Some(nb), Some(out_n)) = (norm_buf, out_normal_rgb32f) {
            if f_norm.load(Ordering::Acquire) && out_n.len() >= pix_count * 3 {
                let data = nb.slice(..).get_mapped_range();
                let stride = norm_padded as usize;
                for y in 0..(h as usize) {
                    let src_y = (h as usize - 1) - y;
                    let row = &data[src_y * stride..src_y * stride + (w as usize) * 8];
                    let words: &[u16] = bytemuck::cast_slice(row);
                    let dst_base = y * (w as usize) * 3;
                    for x in 0..(w as usize) {
                        out_n[dst_base + x * 3] = f16_to_f32(words[x * 4]);
                        out_n[dst_base + x * 3 + 1] = f16_to_f32(words[x * 4 + 1]);
                        out_n[dst_base + x * 3 + 2] = f16_to_f32(words[x * 4 + 2]);
                    }
                }
                drop(data);
                nb.unmap();
            }
        }
    }

    fn reset_to_default_composite_pipeline(&mut self) {
        let base_src = include_str!("../../../shaders/blender_composite.wgsl");
        let module = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("bl_comp_default_reset"),
                source: wgpu::ShaderSource::Wgsl(base_src.into()),
            });
        self.composite_pipeline =
            build_composite_pipeline(&self.device, &self.composite_pl, &module);
    }

    fn compile_and_apply_material_graphs(&mut self, json: &str) {
        let parsed: MaterialGraphSet = match serde_json::from_str(json) {
            Ok(v) => v,
            Err(err) => {
                eprintln!("[narc-blender] material graph JSON parse error: {}", err);
                self.reset_to_default_composite_pipeline();
                return;
            }
        };
        if parsed.materials.is_empty() {
            self.reset_to_default_composite_pipeline();
            return;
        }
        let generated = match compile_material_graphs_wgsl(&parsed) {
            Ok(wgsl) => wgsl,
            Err(err) => {
                eprintln!("[narc-blender] material graph WGSL codegen error: {}", err);
                self.reset_to_default_composite_pipeline();
                return;
            }
        };

        let base_src = include_str!("../../../shaders/blender_composite.wgsl");
        let begin_tag = "// @NARC_CUSTOM_MATERIALS_BEGIN";
        let end_tag = "// @NARC_CUSTOM_MATERIALS_END";
        let (Some(b_idx), Some(e_idx)) = (base_src.find(begin_tag), base_src.find(end_tag)) else {
            self.reset_to_default_composite_pipeline();
            return;
        };
        let mut full_wgsl = String::with_capacity(base_src.len() + generated.len());
        full_wgsl.push_str(&base_src[..b_idx]);
        full_wgsl.push_str(&generated);
        full_wgsl.push_str(&base_src[e_idx + end_tag.len()..]);

        self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("bl_comp_custom_mats"),
                source: wgpu::ShaderSource::Wgsl(full_wgsl.clone().into()),
            });
        let pipe = build_composite_pipeline(&self.device, &self.composite_pl, &module);
        let err = pollster::block_on(self.device.pop_error_scope());
        if let Some(val_err) = err {
            eprintln!(
                "[narc-blender] custom material WGSL validation error (falling back to PBR): {}",
                val_err
            );
            self.reset_to_default_composite_pipeline();
        } else {
            self.composite_pipeline = pipe;
            self.last_compiled_materials_wgsl = generated;
            eprintln!(
                "[narc-blender] compiled {} custom WGSL material shader(s) on Metal",
                parsed.materials.len()
            );
        }
    }

    fn bake_procedural_world_hdri(
        &self,
        json: &str,
    ) -> Option<(wgpu::Texture, wgpu::TextureView, String)> {
        let parsed: WorldGraphIr = match serde_json::from_str(json) {
            Ok(v) => v,
            Err(err) => {
                eprintln!("[narc-blender] world graph JSON parse error: {}", err);
                return None;
            }
        };
        let wgsl = match compile_world_bake_wgsl(&parsed) {
            Ok(s) => s,
            Err(err) => {
                eprintln!("[narc-blender] world graph WGSL codegen error: {}", err);
                return None;
            }
        };

        self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("bl_world_bake_wgsl"),
                source: wgpu::ShaderSource::Wgsl(wgsl.clone().into()),
            });
        let bgl = self
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("bl_world_bake_bgl"),
                entries: &[storage_tex2d_wo_entry(0, wgpu::TextureFormat::Rgba16Float)],
            });
        let pl = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("bl_world_bake_pl"),
                bind_group_layouts: &[&bgl],
                push_constant_ranges: &[],
            });
        let pipe = self
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("bl_world_bake_pipe"),
                layout: Some(&pl),
                module: &module,
                entry_point: "cs_bake_world",
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });
        if let Some(val_err) = pollster::block_on(self.device.pop_error_scope()) {
            eprintln!("[narc-blender] world WGSL validation error: {}", val_err);
            return None;
        }

        let (w, h) = (2048u32, 1024u32);
        let tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("bl_env_procedural_hdri"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bl_world_bake_bg"),
            layout: &bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&view),
            }],
        });

        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("bl_world_bake_enc"),
            });
        {
            let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("bl_world_bake_pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&pipe);
            cpass.set_bind_group(0, &bg, &[]);
            cpass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
        }
        self.queue.submit(Some(enc.finish()));
        self.device.poll(wgpu::Maintain::Wait);
        eprintln!("[narc-blender] baked procedural 2048x1024 FP16 World HDRI on Metal");
        Some((tex, view, wgsl))
    }

    /// Exports a portable, engine-agnostic NARC-RC bundle (manifest + WebGPU/Metal WGSL shaders)
    /// ready to embed in game engines (Bevy/Godot/Unity/C++) or WebGPU web runtimes.
    pub fn export_portable_bundle(&self, dir_path: &str) -> Result<()> {
        let dir = Path::new(dir_path);
        std::fs::create_dir_all(dir)?;
        let manifest = serde_json::json!({
            "format": "narc-rc-portable-v1",
            "bounds_min": self.bounds_min.to_array(),
            "bounds_max": self.bounds_max.to_array(),
            "cascades": {
                "c0_dims": C0_DIMS,
                "c1_dims": C1_DIMS,
                "c2_dims": C2_DIMS,
                "vram_mb_fp16": cascades_vram_mb(),
            },
            "stats": {
                "triangles": self.stats.triangle_count,
                "draw_calls": self.stats.draw_calls,
                "textures": self.stats.texture_count,
                "bvh_nodes": self.stats.bvh_node_count,
                "last_bake_ms": self.stats.last_bake_ms,
                "last_frame_ms": self.stats.last_frame_ms,
            },
            "shaders": {
                "materials_wgsl": if self.last_compiled_materials_wgsl.is_empty() { None } else { Some("compiled_materials.wgsl") },
                "world_wgsl": if self.last_compiled_world_wgsl.is_empty() { None } else { Some("compiled_world.wgsl") },
                "gbuffer_wgsl": "blender_gbuffer.wgsl",
                "cascades_wgsl": "blender_radiance.wgsl",
                "composite_wgsl": "blender_composite.wgsl",
            }
        });
        std::fs::write(
            dir.join("manifest.json"),
            serde_json::to_string_pretty(&manifest)?,
        )?;
        if !self.last_compiled_materials_wgsl.is_empty() {
            std::fs::write(
                dir.join("compiled_materials.wgsl"),
                &self.last_compiled_materials_wgsl,
            )?;
        }
        if !self.last_compiled_world_wgsl.is_empty() {
            std::fs::write(dir.join("compiled_world.wgsl"), &self.last_compiled_world_wgsl)?;
        }
        std::fs::write(
            dir.join("blender_gbuffer.wgsl"),
            include_str!("../../../shaders/blender_gbuffer.wgsl"),
        )?;
        std::fs::write(
            dir.join("blender_radiance.wgsl"),
            include_str!("../../../shaders/blender_radiance.wgsl"),
        )?;
        std::fs::write(
            dir.join("blender_composite.wgsl"),
            include_str!("../../../shaders/blender_composite.wgsl"),
        )?;
        Ok(())
    }

    pub fn stats(&self) -> NarcBlenderStats {
        self.stats
    }
}

fn transform_aabb(m: Mat4, bmin: Vec3, bmax: Vec3) -> (Vec3, Vec3) {
    let corners = [
        Vec3::new(bmin.x, bmin.y, bmin.z),
        Vec3::new(bmax.x, bmin.y, bmin.z),
        Vec3::new(bmin.x, bmax.y, bmin.z),
        Vec3::new(bmax.x, bmax.y, bmin.z),
        Vec3::new(bmin.x, bmin.y, bmax.z),
        Vec3::new(bmax.x, bmin.y, bmax.z),
        Vec3::new(bmin.x, bmax.y, bmax.z),
        Vec3::new(bmax.x, bmax.y, bmax.z),
    ];
    let mut omin = Vec3::splat(f32::INFINITY);
    let mut omax = Vec3::splat(f32::NEG_INFINITY);
    for c in corners {
        let p = m.transform_point3(c);
        omin = omin.min(p);
        omax = omax.max(p);
    }
    (omin, omax)
}

/// Extracts 6 Gribb-Hartmann frustum planes for WebGPU/Metal clip space (x,y in [-w,w], z in [0,w]).
fn extract_frustum_planes(vp: Mat4) -> [[f32; 4]; 6] {
    let r0 = vp.row(0);
    let r1 = vp.row(1);
    let r2 = vp.row(2);
    let r3 = vp.row(3);
    [
        (r3 + r0).to_array(), // left
        (r3 - r0).to_array(), // right
        (r3 + r1).to_array(), // bottom
        (r3 - r1).to_array(), // top
        r2.to_array(),        // near (z >= 0)
        (r3 - r2).to_array(), // far  (z <= w)
    ]
}

fn aabb_in_frustum(planes: &[[f32; 4]; 6], bmin: Vec3, bmax: Vec3) -> bool {
    for p in planes {
        let px = if p[0] >= 0.0 { bmax.x } else { bmin.x };
        let py = if p[1] >= 0.0 { bmax.y } else { bmin.y };
        let pz = if p[2] >= 0.0 { bmax.z } else { bmin.z };
        if p[0] * px + p[1] * py + p[2] * pz + p[3] < 0.0 {
            return false;
        }
    }
    true
}

fn create_tex_array(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    format: wgpu::TextureFormat,
    layers: &[Vec<u8>],
) -> (wgpu::Texture, wgpu::TextureView) {
    let layer_count = layers.len().max(1) as u32;
    let size = if layers.is_empty() { 1 } else { TEX_ARRAY_SIZE };
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: layer_count,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });

    if layers.is_empty() {
        let white = [255u8, 255, 255, 255];
        queue.write_texture(
            wgpu::ImageCopyTexture {
                texture: &tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &white,
            wgpu::ImageDataLayout {
                offset: 0,
                bytes_per_row: Some(4),
                rows_per_image: Some(1),
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
    } else {
        for (idx, data) in layers.iter().enumerate() {
            queue.write_texture(
                wgpu::ImageCopyTexture {
                    texture: &tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d {
                        x: 0,
                        y: 0,
                        z: idx as u32,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                data,
                wgpu::ImageDataLayout {
                    offset: 0,
                    bytes_per_row: Some(size * 4),
                    rows_per_image: Some(size),
                },
                wgpu::Extent3d {
                    width: size,
                    height: size,
                    depth_or_array_layers: 1,
                },
            );
        }
    }

    let view = tex.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        base_array_layer: 0,
        array_layer_count: Some(layer_count),
        ..Default::default()
    });
    (tex, view)
}

fn create_hdri_tex(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    width: u32,
    height: u32,
    fp16_words: &[u16],
) -> (wgpu::Texture, wgpu::TextureView) {
    let extent = wgpu::Extent3d {
        width: width.max(1),
        height: height.max(1),
        depth_or_array_layers: 1,
    };
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("bl_env_hdri"),
        size: extent,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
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
        bytemuck::cast_slice(fp16_words),
        wgpu::ImageDataLayout {
            offset: 0,
            bytes_per_row: Some(extent.width * 8),
            rows_per_image: Some(extent.height),
        },
        extent,
    );
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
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

fn build_gbuffer_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    ubo: &wgpu::Buffer,
    materials: &wgpu::Buffer,
    color_arr: &wgpu::TextureView,
    data_arr: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("bl_gb_bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: ubo.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: materials.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(color_arr),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(data_arr),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    })
}

#[allow(clippy::too_many_arguments)]
fn build_bake_bgs(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    ubo: &wgpu::Buffer,
    nodes: &wgpu::Buffer,
    tris: &wgpu::Buffer,
    lights: &wgpu::Buffer,
    c0_raw: &wgpu::TextureView,
    c0: &wgpu::TextureView,
    c1: &wgpu::TextureView,
    c2: &wgpu::TextureView,
    dummy: &wgpu::TextureView,
    hdri: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
) -> (wgpu::BindGroup, wgpu::BindGroup, wgpu::BindGroup, wgpu::BindGroup) {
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
                    resource: wgpu::BindingResource::TextureView(hdri),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::TextureView(out),
                },
            ],
        })
    };

    (
        make("bl_bake_bg_c0", dummy, dummy, c0_raw),
        make("bl_smooth_bg_c0", c0_raw, dummy, c0),
        make("bl_bake_bg_c1", c0, dummy, c1),
        make("bl_bake_bg_c2", c0, c1, c2),
    )
}

#[allow(clippy::too_many_arguments)]
fn build_render_bgs(
    device: &wgpu::Device,
    shadows_ao_bgl: &wgpu::BindGroupLayout,
    rad_bgl: &wgpu::BindGroupLayout,
    comp_bgl: &wgpu::BindGroupLayout,
    ubo: &wgpu::Buffer,
    nodes: &wgpu::Buffer,
    tris: &wgpu::Buffer,
    lights: &wgpu::Buffer,
    c0: &wgpu::TextureView,
    c1: &wgpu::TextureView,
    c2: &wgpu::TextureView,
    hdri: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
    color_tex_arr: &wgpu::TextureView,
    data_tex_arr: &wgpu::TextureView,
    mat_sampler: &wgpu::Sampler,
    targets: &ViewportTargets,
) -> (wgpu::BindGroup, wgpu::BindGroup, wgpu::BindGroup, wgpu::BindGroup) {
    let shadows_ao_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("bl_shadows_ao_bg"),
        layout: shadows_ao_bgl,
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
                resource: wgpu::BindingResource::TextureView(&targets.emission_mask_view),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: wgpu::BindingResource::TextureView(&targets.shadows_ao_half_view),
            },
        ],
    });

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
                    resource: wgpu::BindingResource::TextureView(hdri),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: wgpu::BindingResource::TextureView(&targets.pos_rough_view),
                },
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: wgpu::BindingResource::TextureView(&targets.normal_metal_view),
                },
                wgpu::BindGroupEntry {
                    binding: 11,
                    resource: wgpu::BindingResource::TextureView(&targets.emission_mask_view),
                },
                wgpu::BindGroupEntry {
                    binding: 12,
                    resource: wgpu::BindingResource::TextureView(out_d),
                },
                wgpu::BindGroupEntry {
                    binding: 13,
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
                resource: lights.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(&targets.pos_rough_view),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(&targets.normal_metal_view),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::TextureView(&targets.albedo_sss_view),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: wgpu::BindingResource::TextureView(&targets.emission_mask_view),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: wgpu::BindingResource::TextureView(&targets.active_diff_view),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: wgpu::BindingResource::TextureView(&targets.active_glossy_view),
            },
            wgpu::BindGroupEntry {
                binding: 8,
                resource: wgpu::BindingResource::TextureView(&targets.ref_diff_view),
            },
            wgpu::BindGroupEntry {
                binding: 9,
                resource: wgpu::BindingResource::TextureView(&targets.ref_glossy_view),
            },
            wgpu::BindGroupEntry {
                binding: 10,
                resource: wgpu::BindingResource::TextureView(hdri),
            },
            wgpu::BindGroupEntry {
                binding: 11,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
            wgpu::BindGroupEntry {
                binding: 12,
                resource: wgpu::BindingResource::TextureView(&targets.prev_accum_view),
            },
            wgpu::BindGroupEntry {
                binding: 13,
                resource: wgpu::BindingResource::TextureView(&targets.shadows_ao_half_view),
            },
            wgpu::BindGroupEntry {
                binding: 14,
                resource: wgpu::BindingResource::TextureView(&targets.local_mat_view),
            },
            wgpu::BindGroupEntry {
                binding: 15,
                resource: wgpu::BindingResource::TextureView(&targets.uv_depth_view),
            },
            wgpu::BindGroupEntry {
                binding: 16,
                resource: wgpu::BindingResource::TextureView(color_tex_arr),
            },
            wgpu::BindGroupEntry {
                binding: 17,
                resource: wgpu::BindingResource::TextureView(data_tex_arr),
            },
            wgpu::BindGroupEntry {
                binding: 18,
                resource: wgpu::BindingResource::Sampler(mat_sampler),
            },
        ],
    });

    (shadows_ao_bg, rad_active, rad_ref, comp)
}

fn build_composite_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("bl_comp_pipe"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: "vs_main",
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: "fs_main",
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[
                Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8UnormSrgb,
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
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    })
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

fn tex2d_filterable_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn tex2d_array_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2Array,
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
