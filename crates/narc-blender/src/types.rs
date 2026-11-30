use bytemuck::{Pod, Zeroable};

pub const MAX_LIGHTS: usize = 32;

/// Cascade 0: 24x16x24 spatial x 4x4 angular = 147,456 texels (1.125 MiB FP16)
pub const C0_DIMS: [u32; 4] = [24, 16, 24, 4];
/// Cascade 1: 12x8x12 spatial x 8x8 angular = 73,728 texels (0.5625 MiB FP16)
pub const C1_DIMS: [u32; 4] = [12, 8, 12, 8];
/// Cascade 2: 6x4x6 spatial x 16x16 angular = 36,864 texels (0.28125 MiB FP16)
pub const C2_DIMS: [u32; 4] = [6, 4, 6, 16];

pub fn cascades_vram_mb() -> f32 {
    let count = |d: [u32; 4]| -> usize {
        d[0] as usize * d[1] as usize * d[2] as usize * d[3] as usize * d[3] as usize
    };
    let total_texels = count(C0_DIMS) + count(C1_DIMS) + count(C2_DIMS);
    (total_texels * 8) as f32 / (1024.0 * 1024.0)
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct BlenderSceneUniformsGpu {
    pub view_proj: [[f32; 4]; 4],
    pub inv_view_proj: [[f32; 4]; 4],
    pub camera_pos_exposure: [f32; 4],
    pub bounds_min_lights: [f32; 4],
    pub bounds_max_bounces: [f32; 4],
    pub sky_horizon: [f32; 4],
    pub sky_zenith: [f32; 4],
    pub flags: [u32; 4],
    pub dims: [u32; 4],
    pub c0_dims: [u32; 4],
    pub c1_dims: [u32; 4],
    pub c2_dims: [u32; 4],
    pub params: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct BlenderLightGpu {
    pub pos_kind: [f32; 4],
    pub dir_radius: [f32; 4],
    pub color_power: [f32; 4],
    pub spot_params: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct BvhNodeGpu {
    pub aabb_min: [f32; 3],
    pub left_or_first: u32,
    pub aabb_max: [f32; 3],
    pub tri_count: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct BvhTriGpu {
    pub v0_pad: [f32; 4],
    pub e1_pad: [f32; 4],
    pub e2_pad: [f32; 4],
    pub albedo_rough: [f32; 4],
    pub emissive_metal: [f32; 4],
}

/// Compact 48-byte GPU vertex (saves 40% VRAM on multi-million triangle Blender scenes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct BlenderVertexGpu {
    pub pos_rough: [f32; 4],
    pub normal_metal: [f32; 4],
    /// [pack4x8unorm(albedo, 1), pack2x16float(emis.r, emis.g), pack2x16float(emis.b, 1), 0]
    pub packed_mat: [u32; 4],
}

impl BlenderVertexGpu {
    #[inline]
    pub fn pack_mat(base_color: [f32; 3], emission: [f32; 3]) -> [u32; 4] {
        let to_u8 = |v: f32| -> u32 { (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u32 };
        let alb = to_u8(base_color[0])
            | (to_u8(base_color[1]) << 8)
            | (to_u8(base_color[2]) << 16)
            | (255u32 << 24);
        let er = narc_core::f32_to_f16(emission[0]) as u32;
        let eg = narc_core::f32_to_f16(emission[1]) as u32;
        let eb = narc_core::f32_to_f16(emission[2]) as u32;
        let one = narc_core::f32_to_f16(1.0) as u32;
        [alb, er | (eg << 16), eb | (one << 16), 0]
    }
}

/// C-ABI stats structure queried by Blender's viewport header & UI panel.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct NarcBlenderStats {
    pub last_frame_ms: f32,
    pub last_bake_ms: f32,
    pub cache_vram_mb: f32,
    pub triangle_count: u32,
    pub bvh_node_count: u32,
    pub light_count: u32,
    pub gpu_timestamps_used: u32,
    pub pad: u32,
}

/// C-ABI per-frame render parameters passed from Blender Python.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct NarcBlenderRenderConfig {
    pub view_proj_col_major: [f32; 16],
    pub inv_view_proj_col_major: [f32; 16],
    pub camera_pos: [f32; 3],
    pub exposure: f32,
    pub sky_horizon: [f32; 3],
    pub sky_strength: f32,
    pub sky_zenith: [f32; 3],
    pub gi_intensity: f32,
    pub render_mode: u32, // 0=NARC-RC, 1=Reference BVH PT, 2=GI Cache Only, 3=Error Heatmap
    pub demodulate: u32,
    pub shadows_enabled: u32,
    pub split_screen: u32,
    pub split_x: f32,
    pub heatmap_gain: f32,
    pub ref_spp: u32,
    pub bake_spp: u32,
    pub frame_seed: u32,
    pub pad: u32,
}
