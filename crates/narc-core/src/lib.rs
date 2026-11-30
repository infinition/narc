pub mod cache;
pub mod config;
pub mod fp16;
pub mod i18n;
pub mod metrics;
pub mod mlp;
pub mod octahedral;
pub mod raytrace;
pub mod scene;

pub use cache::{
    grid_index_5d, sample_grid_5d, sample_grid_5d_oct, BakedCacheBundle, BakedTextures,
    CacheHeaderGpu, GridLevelGpu,
};
pub use config::{CacheConfig, CascadeLevelSpec, RenderMode, WorldBounds};
pub use fp16::{f16_to_f32, f32_to_f16, pack_rgba16f};
pub use i18n::{I18n, Locale};
pub use metrics::{
    compute_mse_rgba8, compute_psnr_rgb_f32, compute_psnr_rgba8, PassTimingsMs, TimingSummary,
};
pub use mlp::{MlpWeightsGpu, TeacherMlp};
pub use octahedral::{decode_octahedral, encode_octahedral};
pub use raytrace::{eval_colonnade_gi, eval_gi_ray, eval_ground_truth_gi};
pub use scene::{
    generate_hall_mesh, generate_pillar_instances, generate_pillar_mesh, CameraState,
    DynamicLight, FrameUniformsGpu, InstanceRaw, MeshData, Vertex, DEFAULT_PILLARS, MAX_PILLARS,
    MIN_PILLARS,
};
