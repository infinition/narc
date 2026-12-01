use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// Portable, host-agnostic Material Graph collection.
/// Can be produced by Blender, glTF/MaterialX loaders, game engines, or WebGPU tools.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MaterialGraphSet {
    pub materials: Vec<MaterialGraphIr>,
}

/// Flattened single-material shader node graph ready for WGSL codegen.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MaterialGraphIr {
    pub mat_id: u32,
    pub name: String,
    pub output_node: usize,
    pub nodes: Vec<ShaderNodeIr>,
}

/// Flattened World / Sky shader node graph compiled to a GPU HDRI bake compute shader.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorldGraphIr {
    pub output_node: usize,
    pub nodes: Vec<ShaderNodeIr>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShaderNodeIr {
    pub id: usize,
    pub kind: String,
    #[serde(default)]
    pub params: NodeParams,
    #[serde(default)]
    pub inputs: BTreeMap<String, InputBinding>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum InputBinding {
    Const { values: Vec<f32> },
    Link { node: usize, socket: String },
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct NodeParams {
    #[serde(default)]
    pub operation: String,
    #[serde(default)]
    pub blend_type: String,
    #[serde(default)]
    pub data_type: String,
    #[serde(default)]
    pub interpolation: String,
    #[serde(default)]
    pub vector_type: String,
    #[serde(default)]
    pub rotation_type: String,
    #[serde(default)]
    pub wave_type: String,
    #[serde(default)]
    pub wave_profile: String,
    #[serde(default)]
    pub use_clamp: bool,
    #[serde(default)]
    pub clamp_factor: bool,
    #[serde(default)]
    pub clamp_result: bool,
    #[serde(default = "default_neg_one")]
    pub tex_id: i32,
    #[serde(default)]
    pub is_data_tex: bool,
    #[serde(default)]
    pub color: [f32; 4],
    #[serde(default)]
    pub scalar: f32,
    /// ColorRamp stops sorted by position: [pos, r, g, b, a].
    #[serde(default)]
    pub ramp_stops: Vec<[f32; 5]>,
    #[serde(default)]
    pub ramp_interp: String,
    #[serde(default)]
    pub mapping_loc: [f32; 3],
    #[serde(default)]
    pub mapping_rot: [f32; 3],
    #[serde(default = "default_ones3")]
    pub mapping_scale: [f32; 3],
    #[serde(default)]
    pub sun_dir: [f32; 3],
}

fn default_neg_one() -> i32 {
    -1
}

fn default_ones3() -> [f32; 3] {
    [1.0, 1.0, 1.0]
}
