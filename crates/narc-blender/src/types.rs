use bytemuck::{Pod, Zeroable};

pub const MAX_LIGHTS: usize = 32;
pub const TEX_ARRAY_SIZE: u32 = 1024;
pub const MAX_TEX_LAYERS: usize = 256;

/// Cascade 0: 28x20x28 spatial x 4x4 angular = 250,880 texels (1.91 MiB FP16)
pub const C0_DIMS: [u32; 4] = [28, 20, 28, 4];
/// Cascade 1: 14x10x14 spatial x 8x8 angular = 125,440 texels (0.96 MiB FP16)
pub const C1_DIMS: [u32; 4] = [14, 10, 14, 8];
/// Cascade 2: 7x5x7 spatial x 16x16 angular = 62,720 texels (0.48 MiB FP16)
pub const C2_DIMS: [u32; 4] = [7, 5, 7, 16];

pub fn cascades_vram_mb() -> f32 {
    let count = |d: [u32; 4]| -> usize {
        d[0] as usize * d[1] as usize * d[2] as usize * d[3] as usize * d[3] as usize
    };
    let total_texels = count(C0_DIMS) + count(C1_DIMS) + count(C2_DIMS);
    (total_texels * 8) as f32 / (1024.0 * 1024.0)
}

/// 16-byte aligned scene uniform buffer shared across all 4 Blender WGSL shaders.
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
    /// [render_mode, demodulate, shadows_enabled, split_screen]
    pub flags: [u32; 4],
    /// [width, height, bvh_node_count, bvh_tri_count]
    pub dims: [u32; 4],
    /// [accum_count, has_hdri, ao_enabled, shadow_samples]
    pub flags2: [u32; 4],
    pub c0_dims: [u32; 4],
    pub c1_dims: [u32; 4],
    pub c2_dims: [u32; 4],
    /// [heatmap_gain, frame_seed, ref_spp, bake_spp]
    pub params: [f32; 4],
    /// [jitter_ndc_x, jitter_ndc_y, ao_radius, ao_strength]
    pub post_params: [f32; 4],
    /// Previous frame view-projection matrix for motion-vector temporal reprojection.
    pub prev_view_proj: [[f32; 4]; 4],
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

/// 64-byte indexed vertex (position + UV + normal + tangent + linear vertex color).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct BlenderVertexGpu {
    pub pos_u: [f32; 4],
    pub normal_v: [f32; 4],
    pub tangent: [f32; 4],
    pub color: [f32; 4],
}

/// 80-byte per-instance GPU transform + material ID + packed object color.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct BlenderInstanceGpu {
    pub model_c0: [f32; 4],
    pub model_c1: [f32; 4],
    pub model_c2: [f32; 4],
    pub model_c3: [f32; 4],
    /// [mat_id, packed_obj_color_rgba8, pad, pad]
    pub meta_ids: [u32; 4],
}

/// 80-byte GPU material record supporting Principled BSDF + image textures + vertex colors + SSS + alpha cutout.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct MaterialGpu {
    pub base_color_alpha: [f32; 4],
    pub emission_pad: [f32; 4],
    /// [roughness, metallic, normal_strength, alpha_cutoff]
    pub pbr_params: [f32; 4],
    /// [albedo_tex, normal_tex, roughness_tex, metallic_tex] (-1 = none)
    pub tex_ids0: [i32; 4],
    /// [emission_tex, alpha_tex, use_vcolor, use_obj_color]
    pub tex_ids1: [i32; 4],
}

impl Default for MaterialGpu {
    fn default() -> Self {
        Self {
            base_color_alpha: [0.72, 0.72, 0.72, 1.0],
            emission_pad: [0.0, 0.0, 0.0, 0.0],
            pbr_params: [0.45, 0.0, 1.0, 0.0],
            tex_ids0: [-1, -1, -1, -1],
            tex_ids1: [-1, -1, 0, 0],
        }
    }
}

/// C-ABI material descriptor passed from Blender Python.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct NarcMaterialDesc {
    pub base_color: [f32; 3],
    pub alpha: f32,
    pub emission: [f32; 3],
    pub sss_weight: f32,
    pub roughness: f32,
    pub metallic: f32,
    pub normal_strength: f32,
    pub alpha_cutoff: f32,
    pub albedo_tex: i32,
    pub normal_tex: i32,
    pub roughness_tex: i32,
    pub metallic_tex: i32,
    pub emission_tex: i32,
    pub alpha_tex: i32,
    pub use_vcolor: i32,
    pub use_obj_color: i32,
}

impl From<&NarcMaterialDesc> for MaterialGpu {
    fn from(d: &NarcMaterialDesc) -> Self {
        Self {
            base_color_alpha: [d.base_color[0], d.base_color[1], d.base_color[2], d.alpha],
            emission_pad: [
                d.emission[0],
                d.emission[1],
                d.emission[2],
                d.sss_weight.clamp(0.0, 1.0),
            ],
            pbr_params: [
                d.roughness.clamp(0.04, 1.0),
                d.metallic.clamp(0.0, 1.0),
                d.normal_strength.clamp(0.0, 4.0),
                d.alpha_cutoff.clamp(0.0, 0.99),
            ],
            tex_ids0: [d.albedo_tex, d.normal_tex, d.roughness_tex, d.metallic_tex],
            tex_ids1: [d.emission_tex, d.alpha_tex, d.use_vcolor, d.use_obj_color],
        }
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
    pub texture_count: u32,
    pub accum_samples: u32,
    pub draw_calls: u32,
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
    pub ao_enabled: u32,
    pub ao_strength: f32,
    pub shadow_samples: u32,
    pub accum_count: u32,
    pub pad: u32,
}
