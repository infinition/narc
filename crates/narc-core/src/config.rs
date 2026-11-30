use glam::Vec3;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u32)]
pub enum RenderMode {
    Reference = 0,
    NarcCascades = 1,
    NarcUniform = 2,
    ErrorHeatmap = 3,
}

impl RenderMode {
    pub fn as_u32(self) -> u32 {
        self as u32
    }

    pub fn i18n_key(self) -> &'static str {
        match self {
            RenderMode::Reference => "hud.mode.reference",
            RenderMode::NarcCascades => "hud.mode.cascades",
            RenderMode::NarcUniform => "hud.mode.uniform",
            RenderMode::ErrorHeatmap => "hud.mode.heatmap",
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct WorldBounds {
    pub min: [f32; 3],
    pub max: [f32; 3],
}

impl Default for WorldBounds {
    fn default() -> Self {
        Self {
            min: [-30.0, 0.0, -30.0],
            max: [30.0, 12.0, 30.0],
        }
    }
}

impl WorldBounds {
    pub fn min_vec(&self) -> Vec3 {
        Vec3::from_array(self.min)
    }

    pub fn max_vec(&self) -> Vec3 {
        Vec3::from_array(self.max)
    }

    /// Maps world position to [0, 1]^3.
    pub fn world_to_unit(&self, pos: Vec3) -> Vec3 {
        let min = self.min_vec();
        let max = self.max_vec();
        ((pos - min) / (max - min)).clamp(Vec3::ZERO, Vec3::ONE)
    }

    /// Maps world position to [-1, 1]^3 for Teacher MLP input.
    pub fn world_to_mlp_norm(&self, pos: Vec3) -> Vec3 {
        self.world_to_unit(pos) * 2.0 - Vec3::ONE
    }

    /// Maps [0, 1]^3 back to world space.
    pub fn unit_to_world(&self, uvw: Vec3) -> Vec3 {
        let min = self.min_vec();
        let max = self.max_vec();
        min + uvw * (max - min)
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct CascadeLevelSpec {
    pub spatial_dims: [u32; 3],
    pub angular_res: u32,
}

impl CascadeLevelSpec {
    pub fn entry_count(&self) -> usize {
        self.spatial_dims[0] as usize
            * self.spatial_dims[1] as usize
            * self.spatial_dims[2] as usize
            * self.angular_res as usize
            * self.angular_res as usize
    }

    pub fn byte_size(&self) -> usize {
        self.entry_count() * std::mem::size_of::<[f32; 4]>()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CacheConfig {
    pub version: u32,
    pub seed: u64,
    pub texture_size: u32,
    pub bounds: WorldBounds,
    pub env_light_dir: [f32; 3],
    pub cascades: [CascadeLevelSpec; 3],
    pub uniform_grid: CascadeLevelSpec,
}

impl Default for CacheConfig {
    fn default() -> Self {
        let light = Vec3::new(0.35, 0.85, 0.40).normalize();
        Self {
            version: 1,
            seed: 0x4E41_5243_5243_0001,
            texture_size: 512,
            bounds: WorldBounds::default(),
            env_light_dir: light.to_array(),
            // 3-level Radiance Cascades:
            // C0: high spatial (28x14x28), coarse angular (4x4) -> 175,616 entries (2.68 MiB)
            // C1: mid spatial  (14x7x14),  mid angular    (8x8) ->  87,808 entries (1.34 MiB)
            // C2: coarse spatial (7x4x7),  fine angular (16x16) ->  50,176 entries (0.77 MiB)
            // Total Cascades: 313,600 entries (5.02 MB / 4.79 MiB)
            cascades: [
                CascadeLevelSpec {
                    spatial_dims: [28, 14, 28],
                    angular_res: 4,
                },
                CascadeLevelSpec {
                    spatial_dims: [14, 7, 14],
                    angular_res: 8,
                },
                CascadeLevelSpec {
                    spatial_dims: [7, 4, 7],
                    angular_res: 16,
                },
            ],
            // Uniform 5D grid baseline:
            // 16x8x16 spatial x 16x16 angular -> 524,288 entries (8.39 MB / 8.00 MiB)
            uniform_grid: CascadeLevelSpec {
                spatial_dims: [16, 8, 16],
                angular_res: 16,
            },
        }
    }
}

impl CacheConfig {
    pub fn small_for_test() -> Self {
        let mut cfg = Self::default();
        cfg.texture_size = 64;
        cfg.cascades = [
            CascadeLevelSpec {
                spatial_dims: [8, 4, 8],
                angular_res: 4,
            },
            CascadeLevelSpec {
                spatial_dims: [4, 3, 4],
                angular_res: 8,
            },
            CascadeLevelSpec {
                spatial_dims: [3, 2, 3],
                angular_res: 12,
            },
        ];
        cfg.uniform_grid = CascadeLevelSpec {
            spatial_dims: [5, 3, 5],
            angular_res: 12,
        };
        cfg
    }

    pub fn cascades_total_entries(&self) -> usize {
        self.cascades.iter().map(|c| c.entry_count()).sum()
    }

    pub fn cascades_bytes(&self) -> usize {
        self.cascades.iter().map(|c| c.byte_size()).sum()
    }

    pub fn uniform_bytes(&self) -> usize {
        self.uniform_grid.byte_size()
    }

    pub fn textures_bytes(&self) -> usize {
        // 3 RGBA8 textures: Albedo, Normal, Roughness
        3 * (self.texture_size as usize) * (self.texture_size as usize) * 4
    }

    pub fn config_hash(&self) -> String {
        let serialized = serde_json::to_vec(self).expect("serialize CacheConfig");
        let mut hasher = Sha256::new();
        hasher.update(&serialized);
        let digest = hasher.finalize();
        digest[..8]
            .iter()
            .map(|b| format!("{:02x}", b))
            .collect::<String>()
    }
}
