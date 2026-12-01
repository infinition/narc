pub mod compiler;
pub mod ir;
pub mod wgsl_lib;

pub use compiler::{compile_material_graphs_wgsl, compile_world_bake_wgsl};
pub use ir::{InputBinding, MaterialGraphIr, MaterialGraphSet, NodeParams, ShaderNodeIr, WorldGraphIr};
pub use wgsl_lib::WGSL_NODE_RUNTIME_LIB;

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;

    #[test]
    fn compiles_npr_shader_to_rgb_material_to_wgsl() {
        let mut nodes = Vec::new();
        nodes.push(ShaderNodeIr {
            id: 0,
            kind: "BSDF_DIFFUSE".into(),
            params: NodeParams::default(),
            inputs: BTreeMap::from([(
                "Color".into(),
                InputBinding::Const {
                    values: vec![1.0, 1.0, 1.0],
                },
            )]),
        });
        nodes.push(ShaderNodeIr {
            id: 1,
            kind: "SHADERTORGB".into(),
            params: NodeParams::default(),
            inputs: BTreeMap::from([(
                "Shader".into(),
                InputBinding::Link {
                    node: 0,
                    socket: "BSDF".into(),
                },
            )]),
        });
        nodes.push(ShaderNodeIr {
            id: 2,
            kind: "RGBTOBW".into(),
            params: NodeParams::default(),
            inputs: BTreeMap::from([(
                "Color".into(),
                InputBinding::Link {
                    node: 1,
                    socket: "Color".into(),
                },
            )]),
        });
        nodes.push(ShaderNodeIr {
            id: 3,
            kind: "VALTORGB".into(),
            params: NodeParams {
                ramp_stops: vec![
                    [0.0, 0.1, 0.12, 0.2, 1.0],
                    [0.5, 0.4, 0.5, 0.7, 1.0],
                    [1.0, 0.95, 0.9, 0.8, 1.0],
                ],
                ..Default::default()
            },
            inputs: BTreeMap::from([(
                "Fac".into(),
                InputBinding::Link {
                    node: 2,
                    socket: "Val".into(),
                },
            )]),
        });
        nodes.push(ShaderNodeIr {
            id: 4,
            kind: "EMISSION".into(),
            params: NodeParams::default(),
            inputs: BTreeMap::from([(
                "Color".into(),
                InputBinding::Link {
                    node: 3,
                    socket: "Color".into(),
                },
            )]),
        });
        nodes.push(ShaderNodeIr {
            id: 5,
            kind: "OUTPUT_MATERIAL".into(),
            params: NodeParams::default(),
            inputs: BTreeMap::from([(
                "Surface".into(),
                InputBinding::Link {
                    node: 4,
                    socket: "Emission".into(),
                },
            )]),
        });

        let set = MaterialGraphSet {
            materials: vec![MaterialGraphIr {
                mat_id: 2,
                name: "StylizedTest".into(),
                output_node: 5,
                nodes,
            }],
        };

        let wgsl = compile_material_graphs_wgsl(&set).expect("material compile must succeed");
        assert!(wgsl.contains("fn narc_eval_mat_2"));
        assert!(wgsl.contains("narc_eval_diffuse_lit"));
        assert!(wgsl.contains("case 2u:"));
    }

    #[test]
    fn compiles_procedural_world_sky_to_compute_wgsl() {
        let nodes = vec![
            ShaderNodeIr {
                id: 0,
                kind: "TEX_COORD".into(),
                params: NodeParams::default(),
                inputs: BTreeMap::new(),
            },
            ShaderNodeIr {
                id: 1,
                kind: "SEPXYZ".into(),
                params: NodeParams::default(),
                inputs: BTreeMap::from([(
                    "Vector".into(),
                    InputBinding::Link {
                        node: 0,
                        socket: "Generated".into(),
                    },
                )]),
            },
            ShaderNodeIr {
                id: 2,
                kind: "MIX".into(),
                params: NodeParams {
                    data_type: "RGBA".into(),
                    blend_type: "MIX".into(),
                    clamp_factor: true,
                    ..Default::default()
                },
                inputs: BTreeMap::from([
                    (
                        "Factor".into(),
                        InputBinding::Link {
                            node: 1,
                            socket: "Z".into(),
                        },
                    ),
                    (
                        "A".into(),
                        InputBinding::Const {
                            values: vec![0.4, 0.5, 0.6],
                        },
                    ),
                    (
                        "B".into(),
                        InputBinding::Const {
                            values: vec![0.1, 0.15, 0.3],
                        },
                    ),
                ]),
            },
            ShaderNodeIr {
                id: 3,
                kind: "BACKGROUND".into(),
                params: NodeParams::default(),
                inputs: BTreeMap::from([
                    (
                        "Color".into(),
                        InputBinding::Link {
                            node: 2,
                            socket: "Result".into(),
                        },
                    ),
                    (
                        "Strength".into(),
                        InputBinding::Const { values: vec![1.0] },
                    ),
                ]),
            },
            ShaderNodeIr {
                id: 4,
                kind: "OUTPUT_WORLD".into(),
                params: NodeParams::default(),
                inputs: BTreeMap::from([(
                    "Surface".into(),
                    InputBinding::Link {
                        node: 3,
                        socket: "Background".into(),
                    },
                )]),
            },
        ];

        let world = WorldGraphIr {
            output_node: 4,
            nodes,
        };
        let wgsl = compile_world_bake_wgsl(&world).expect("world compile must succeed");
        assert!(wgsl.contains("fn cs_bake_world"));
        assert!(wgsl.contains("narc_blend_rgba"));
    }
}
