use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;

use anyhow::{anyhow, Result};

use crate::ir::{InputBinding, MaterialGraphSet, ShaderNodeIr, WorldGraphIr};
use crate::wgsl_lib::WGSL_NODE_RUNTIME_LIB;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ValType {
    F32,
    Vec3,
    Vec4,
}

#[derive(Debug, Clone)]
struct TypedExpr {
    code: String,
    ty: ValType,
}

impl TypedExpr {
    fn as_f32(&self) -> String {
        match self.ty {
            ValType::F32 => self.code.clone(),
            ValType::Vec3 => format!("narc_rgb_to_bw({})", self.code),
            ValType::Vec4 => format!("narc_rgb_to_bw(({}).xyz)", self.code),
        }
    }

    fn as_vec3(&self) -> String {
        match self.ty {
            ValType::F32 => format!("vec3<f32>({})", self.code),
            ValType::Vec3 => self.code.clone(),
            ValType::Vec4 => format!("({}).xyz", self.code),
        }
    }
}

fn fmt_f32(v: f32) -> String {
    let clean = if v.is_finite() { v } else { 0.0 };
    let s = format!("{:.6}", clean);
    if s.contains('.') {
        s
    } else {
        format!("{}.0", s)
    }
}

fn const_to_expr(values: &[f32]) -> TypedExpr {
    match values.len() {
        0 => TypedExpr {
            code: "0.0".to_string(),
            ty: ValType::F32,
        },
        1 => TypedExpr {
            code: fmt_f32(values[0]),
            ty: ValType::F32,
        },
        2 => TypedExpr {
            code: format!("vec3<f32>({}, {}, 0.0)", fmt_f32(values[0]), fmt_f32(values[1])),
            ty: ValType::Vec3,
        },
        3 => TypedExpr {
            code: format!(
                "vec3<f32>({}, {}, {})",
                fmt_f32(values[0]),
                fmt_f32(values[1]),
                fmt_f32(values[2])
            ),
            ty: ValType::Vec3,
        },
        _ => TypedExpr {
            code: format!(
                "vec4<f32>({}, {}, {}, {})",
                fmt_f32(values[0]),
                fmt_f32(values[1]),
                fmt_f32(values[2]),
                fmt_f32(values[3])
            ),
            ty: ValType::Vec4,
        },
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GraphMode {
    Material,
    World,
}

struct GraphEmitter<'a> {
    nodes: HashMap<usize, &'a ShaderNodeIr>,
    mode: GraphMode,
    emitted: HashSet<usize>,
    visiting: HashSet<usize>,
    /// Maps node_id -> (var_name, ValType) for its primary variable, plus socket overrides.
    node_vars: HashMap<usize, (String, ValType)>,
    body: String,
}

impl<'a> GraphEmitter<'a> {
    fn new(nodes_slice: &'a [ShaderNodeIr], mode: GraphMode) -> Self {
        let mut nodes = HashMap::with_capacity(nodes_slice.len());
        for n in nodes_slice {
            nodes.insert(n.id, n);
        }
        Self {
            nodes,
            mode,
            emitted: HashSet::new(),
            visiting: HashSet::new(),
            node_vars: HashMap::new(),
            body: String::new(),
        }
    }

    fn resolve_input(&mut self, node: &'a ShaderNodeIr, keys: &[&str], default: TypedExpr) -> TypedExpr {
        for key in keys {
            if let Some(binding) = node.inputs.get(*key) {
                return self.eval_binding(binding, default);
            }
        }
        default
    }

    fn eval_binding(&mut self, binding: &InputBinding, default: TypedExpr) -> TypedExpr {
        match binding {
            InputBinding::Const { values } => const_to_expr(values),
            InputBinding::Link { node, socket } => {
                self.ensure_node(*node);
                self.read_socket(*node, socket).unwrap_or(default)
            }
        }
    }

    fn read_socket(&self, node_id: usize, socket: &str) -> Option<TypedExpr> {
        let node = self.nodes.get(&node_id)?;
        let (var, ty) = self.node_vars.get(&node_id)?;
        let s = socket.to_lowercase();
        match node.kind.as_str() {
            "TEX_IMAGE" => {
                if s == "alpha" {
                    Some(TypedExpr {
                        code: format!("{}.a", var),
                        ty: ValType::F32,
                    })
                } else {
                    Some(TypedExpr {
                        code: format!("{}.rgb", var),
                        ty: ValType::Vec3,
                    })
                }
            }
            "TEX_NOISE" => {
                if s.contains("col") {
                    Some(TypedExpr {
                        code: format!("{}.yzw", var),
                        ty: ValType::Vec3,
                    })
                } else {
                    Some(TypedExpr {
                        code: format!("{}.x", var),
                        ty: ValType::F32,
                    })
                }
            }
            "TEX_VORONOI" => {
                if s.contains("col") {
                    Some(TypedExpr {
                        code: format!("{}.yzw", var),
                        ty: ValType::Vec3,
                    })
                } else {
                    Some(TypedExpr {
                        code: format!("{}.x", var),
                        ty: ValType::F32,
                    })
                }
            }
            "VALTORGB" => {
                if s == "alpha" {
                    Some(TypedExpr {
                        code: format!("{}.a", var),
                        ty: ValType::F32,
                    })
                } else {
                    Some(TypedExpr {
                        code: format!("{}.rgb", var),
                        ty: ValType::Vec3,
                    })
                }
            }
            "SEPXYZ" => {
                let comp = match s.as_str() {
                    "y" => "y",
                    "z" => "z",
                    _ => "x",
                };
                Some(TypedExpr {
                    code: format!("{}.{}", var, comp),
                    ty: ValType::F32,
                })
            }
            "SEPARATE_COLOR" | "SEPRGB" => {
                let comp = if s.starts_with('g') || s == "saturation" {
                    "g"
                } else if s.starts_with('b') || s == "value" {
                    "b"
                } else {
                    "r"
                };
                Some(TypedExpr {
                    code: format!("{}.{}", var, comp),
                    ty: ValType::F32,
                })
            }
            "LAYER_WEIGHT" => {
                let comp = if s.contains("fac") { "y" } else { "x" };
                Some(TypedExpr {
                    code: format!("{}.{}", var, comp),
                    ty: ValType::F32,
                })
            }
            "AMBIENT_OCCLUSION" => {
                if s == "ao" {
                    Some(TypedExpr {
                        code: format!("{}.a", var),
                        ty: ValType::F32,
                    })
                } else {
                    Some(TypedExpr {
                        code: format!("{}.rgb", var),
                        ty: ValType::Vec3,
                    })
                }
            }
            "TEX_COORD" => {
                if self.mode == GraphMode::World {
                    Some(TypedExpr {
                        code: "ctx.world_dir".to_string(),
                        ty: ValType::Vec3,
                    })
                } else if s == "uv" {
                    Some(TypedExpr {
                        code: "vec3<f32>(ctx.uv, 0.0)".to_string(),
                        ty: ValType::Vec3,
                    })
                } else if s == "normal" {
                    Some(TypedExpr {
                        code: "ctx.world_normal".to_string(),
                        ty: ValType::Vec3,
                    })
                } else {
                    // Object / Generated
                    Some(TypedExpr {
                        code: "ctx.local_pos".to_string(),
                        ty: ValType::Vec3,
                    })
                }
            }
            "NEW_GEOMETRY" => {
                if self.mode == GraphMode::World {
                    let code = if s == "incoming" {
                        "-ctx.world_dir".to_string()
                    } else {
                        "ctx.world_dir".to_string()
                    };
                    Some(TypedExpr {
                        code,
                        ty: ValType::Vec3,
                    })
                } else if s == "position" {
                    Some(TypedExpr {
                        code: "ctx.world_pos".to_string(),
                        ty: ValType::Vec3,
                    })
                } else if s == "incoming" {
                    Some(TypedExpr {
                        code: "ctx.view_dir".to_string(),
                        ty: ValType::Vec3,
                    })
                } else if s == "true normal" {
                    Some(TypedExpr {
                        code: "ctx.geom_normal".to_string(),
                        ty: ValType::Vec3,
                    })
                } else {
                    Some(TypedExpr {
                        code: "ctx.world_normal".to_string(),
                        ty: ValType::Vec3,
                    })
                }
            }
            "VERTEX_COLOR" | "ATTRIBUTE" => {
                if s == "alpha" || s == "fac" {
                    Some(TypedExpr {
                        code: "ctx.vcolor.a".to_string(),
                        ty: ValType::F32,
                    })
                } else {
                    Some(TypedExpr {
                        code: "ctx.vcolor.rgb".to_string(),
                        ty: ValType::Vec3,
                    })
                }
            }
            "OBJECT_INFO" => {
                if s == "color" {
                    Some(TypedExpr {
                        code: "ctx.obj_color.rgb".to_string(),
                        ty: ValType::Vec3,
                    })
                } else {
                    Some(TypedExpr {
                        code: "0.0".to_string(),
                        ty: ValType::F32,
                    })
                }
            }
            "SHADERTORGB" => {
                if s == "alpha" {
                    Some(TypedExpr {
                        code: "1.0".to_string(),
                        ty: ValType::F32,
                    })
                } else {
                    Some(TypedExpr {
                        code: var.clone(),
                        ty: *ty,
                    })
                }
            }
            _ => Some(TypedExpr {
                code: var.clone(),
                ty: *ty,
            }),
        }
    }

    fn ensure_node(&mut self, node_id: usize) {
        if self.emitted.contains(&node_id) || self.visiting.contains(&node_id) {
            return;
        }
        let Some(&node) = self.nodes.get(&node_id) else {
            return;
        };
        self.visiting.insert(node_id);

        let var = format!("n_{}", node_id);
        let ty = self.emit_node(node, &var);

        self.visiting.remove(&node_id);
        self.emitted.insert(node_id);
        self.node_vars.insert(node_id, (var, ty));
    }

    fn emit_node(&mut self, node: &'a ShaderNodeIr, var: &str) -> ValType {
        let p = &node.params;
        match node.kind.as_str() {
            "VALUE" => {
                let _ = writeln!(self.body, "    let {}: f32 = {};", var, fmt_f32(p.scalar));
                ValType::F32
            }
            "RGB" => {
                let _ = writeln!(
                    self.body,
                    "    let {}: vec3<f32> = vec3<f32>({}, {}, {});",
                    var,
                    fmt_f32(p.color[0]),
                    fmt_f32(p.color[1]),
                    fmt_f32(p.color[2])
                );
                ValType::Vec3
            }
            "TEX_COORD" | "NEW_GEOMETRY" | "VERTEX_COLOR" | "ATTRIBUTE" | "OBJECT_INFO" => {
                // Resolved directly from ctx in read_socket
                let _ = writeln!(self.body, "    let {}: f32 = 0.0;", var);
                ValType::F32
            }
            "UVMAP" => {
                if self.mode == GraphMode::World {
                    let _ = writeln!(self.body, "    let {}: vec3<f32> = ctx.world_dir;", var);
                } else {
                    let _ = writeln!(self.body, "    let {}: vec3<f32> = vec3<f32>(ctx.uv, 0.0);", var);
                }
                ValType::Vec3
            }
            "MAPPING" => {
                let def_vec = if self.mode == GraphMode::World {
                    "ctx.world_dir"
                } else {
                    "vec3<f32>(ctx.uv, 0.0)"
                };
                let v = self
                    .resolve_input(
                        node,
                        &["Vector", "Vector_0"],
                        TypedExpr {
                            code: def_vec.to_string(),
                            ty: ValType::Vec3,
                        },
                    )
                    .as_vec3();
                let loc = self
                    .resolve_input(node, &["Location"], const_to_expr(&p.mapping_loc))
                    .as_vec3();
                let rot = self
                    .resolve_input(node, &["Rotation"], const_to_expr(&p.mapping_rot))
                    .as_vec3();
                let scl = self
                    .resolve_input(node, &["Scale"], const_to_expr(&p.mapping_scale))
                    .as_vec3();
                if p.vector_type == "TEXTURE" {
                    let _ = writeln!(
                        self.body,
                        "    let {}_t = ({} - {});",
                        var, v, loc
                    );
                    let _ = writeln!(
                        self.body,
                        "    let {}_r = narc_vec_rotate_axis({}_t, vec3<f32>(0.0), vec3<f32>(0.0, 0.0, 1.0), -({}).z);",
                        var, var, rot
                    );
                    let _ = writeln!(
                        self.body,
                        "    let {}: vec3<f32> = {}_r / max(abs({}), vec3<f32>(1e-5)) * sign(select(vec3<f32>(1.0), {}, abs({}) > vec3<f32>(1e-5)));",
                        var, var, scl, scl, scl
                    );
                } else {
                    let _ = writeln!(self.body, "    let {}_s = ({}) * ({});", var, v, scl);
                    let _ = writeln!(
                        self.body,
                        "    let {}_r = narc_vec_rotate_axis({}_s, vec3<f32>(0.0), vec3<f32>(0.0, 0.0, 1.0), ({}).z);",
                        var, var, rot
                    );
                    if p.vector_type == "VECTOR" || p.vector_type == "NORMAL" {
                        let _ = writeln!(self.body, "    let {}: vec3<f32> = {}_r;", var, var);
                    } else {
                        let _ = writeln!(self.body, "    let {}: vec3<f32> = {}_r + ({});", var, var, loc);
                    }
                }
                ValType::Vec3
            }
            "TEX_IMAGE" => {
                if self.mode == GraphMode::Material && p.tex_id >= 0 {
                    let uv_expr = self
                        .resolve_input(
                            node,
                            &["Vector"],
                            TypedExpr {
                                code: "vec3<f32>(ctx.uv, 0.0)".to_string(),
                                ty: ValType::Vec3,
                            },
                        )
                        .as_vec3();
                    let arr_name = if p.is_data_tex {
                        "data_tex_arr"
                    } else {
                        "color_tex_arr"
                    };
                    let _ = writeln!(
                        self.body,
                        "    let {}: vec4<f32> = textureSampleLevel({}, mat_sampler, ({}).xy, {}i, 0.0);",
                        var, arr_name, uv_expr, p.tex_id
                    );
                } else {
                    let _ = writeln!(
                        self.body,
                        "    let {}: vec4<f32> = vec4<f32>({}, {}, {}, 1.0);",
                        var,
                        fmt_f32(p.color[0]),
                        fmt_f32(p.color[1]),
                        fmt_f32(p.color[2])
                    );
                }
                ValType::Vec4
            }
            "TEX_NOISE" => {
                let def_p = if self.mode == GraphMode::World {
                    "ctx.world_dir"
                } else {
                    "ctx.local_pos"
                };
                let pos = self
                    .resolve_input(
                        node,
                        &["Vector"],
                        TypedExpr {
                            code: def_p.to_string(),
                            ty: ValType::Vec3,
                        },
                    )
                    .as_vec3();
                let scale = self
                    .resolve_input(node, &["Scale"], const_to_expr(&[5.0]))
                    .as_f32();
                let detail = self
                    .resolve_input(node, &["Detail"], const_to_expr(&[2.0]))
                    .as_f32();
                let rough = self
                    .resolve_input(node, &["Roughness"], const_to_expr(&[0.5]))
                    .as_f32();
                let _ = writeln!(
                    self.body,
                    "    let {}: vec4<f32> = narc_tex_noise({}, {}, {}, {});",
                    var, pos, scale, detail, rough
                );
                ValType::Vec4
            }
            "TEX_WAVE" => {
                let def_p = if self.mode == GraphMode::World {
                    "ctx.world_dir"
                } else {
                    "ctx.local_pos"
                };
                let pos = self
                    .resolve_input(
                        node,
                        &["Vector"],
                        TypedExpr {
                            code: def_p.to_string(),
                            ty: ValType::Vec3,
                        },
                    )
                    .as_vec3();
                let scale = self
                    .resolve_input(node, &["Scale"], const_to_expr(&[5.0]))
                    .as_f32();
                let dist = self
                    .resolve_input(node, &["Distortion"], const_to_expr(&[0.0]))
                    .as_f32();
                let detail = self
                    .resolve_input(node, &["Detail"], const_to_expr(&[2.0]))
                    .as_f32();
                let phase = self
                    .resolve_input(node, &["Phase Offset"], const_to_expr(&[0.0]))
                    .as_f32();
                let is_rings = p.wave_type == "RINGS";
                let _ = writeln!(
                    self.body,
                    "    let {}: f32 = narc_tex_wave({}, {}, {}, {}, {}, {});",
                    var, pos, scale, dist, detail, phase, is_rings
                );
                ValType::F32
            }
            "TEX_VORONOI" => {
                let def_p = if self.mode == GraphMode::World {
                    "ctx.world_dir"
                } else {
                    "ctx.local_pos"
                };
                let pos = self
                    .resolve_input(
                        node,
                        &["Vector"],
                        TypedExpr {
                            code: def_p.to_string(),
                            ty: ValType::Vec3,
                        },
                    )
                    .as_vec3();
                let scale = self
                    .resolve_input(node, &["Scale"], const_to_expr(&[5.0]))
                    .as_f32();
                let rand = self
                    .resolve_input(node, &["Randomness"], const_to_expr(&[1.0]))
                    .as_f32();
                let _ = writeln!(
                    self.body,
                    "    let {}: vec4<f32> = narc_tex_voronoi({}, {}, {});",
                    var, pos, scale, rand
                );
                ValType::Vec4
            }
            "TEX_SKY" => {
                let def_p = if self.mode == GraphMode::World {
                    "ctx.world_dir"
                } else {
                    "ctx.world_normal"
                };
                let rd = self
                    .resolve_input(
                        node,
                        &["Vector"],
                        TypedExpr {
                            code: def_p.to_string(),
                            ty: ValType::Vec3,
                        },
                    )
                    .as_vec3();
                let _ = writeln!(
                    self.body,
                    "    let {}: vec3<f32> = narc_tex_sky_nishita({}, vec3<f32>({}, {}, {}));",
                    var,
                    rd,
                    fmt_f32(p.sun_dir[0]),
                    fmt_f32(p.sun_dir[1]),
                    fmt_f32(p.sun_dir[2])
                );
                ValType::Vec3
            }
            "MATH" => {
                let a = self
                    .resolve_input(node, &["Value_0", "Value"], const_to_expr(&[0.5]))
                    .as_f32();
                let b = self
                    .resolve_input(node, &["Value_1"], const_to_expr(&[0.5]))
                    .as_f32();
                let c = self
                    .resolve_input(node, &["Value_2"], const_to_expr(&[0.5]))
                    .as_f32();
                let raw = match p.operation.as_str() {
                    "ADD" => format!("(({}) + ({}))", a, b),
                    "SUBTRACT" => format!("(({}) - ({}))", a, b),
                    "MULTIPLY" => format!("(({}) * ({}))", a, b),
                    "DIVIDE" => format!("narc_safe_div({}, {})", a, b),
                    "MULTIPLY_ADD" => format!("(({}) * ({}) + ({}))", a, b, c),
                    "POWER" => format!("narc_safe_pow({}, {})", a, b),
                    "SQRT" => format!("sqrt(max({}, 0.0))", a),
                    "INVERSE_SQRT" => format!("inverseSqrt(max({}, 1e-6))", a),
                    "ABSOLUTE" => format!("abs({})", a),
                    "EXPONENT" => format!("exp(clamp({}, -20.0, 20.0))", a),
                    "MINIMUM" => format!("min({}, {})", a, b),
                    "MAXIMUM" => format!("max({}, {})", a, b),
                    "LESS_THAN" => format!("select(0.0, 1.0, ({}) < ({}))", a, b),
                    "GREATER_THAN" => format!("select(0.0, 1.0, ({}) > ({}))", a, b),
                    "SIGN" => format!("sign({})", a),
                    "ROUND" => format!("round({})", a),
                    "FLOOR" => format!("floor({})", a),
                    "CEIL" => format!("ceil({})", a),
                    "TRUNC" => format!("trunc({})", a),
                    "FRACT" => format!("fract({})", a),
                    "MODULO" => format!("(({}) - ({}) * floor(narc_safe_div({}, {})))", a, b, a, b),
                    "SINE" => format!("sin({})", a),
                    "COSINE" => format!("cos({})", a),
                    "TANGENT" => format!("tan({})", a),
                    "ARCSINE" => format!("asin(clamp({}, -1.0, 1.0))", a),
                    "ARCCOSINE" => format!("acos(clamp({}, -1.0, 1.0))", a),
                    "ARCTANGENT" => format!("atan({})", a),
                    "ARCTAN2" => format!("atan2({}, {})", a, b),
                    "RADIANS" => format!("(({}) * (NARC_PI / 180.0))", a),
                    "DEGREES" => format!("(({}) * (180.0 / NARC_PI))", a),
                    "SMOOTH_MIN" => format!("min({}, {})", a, b),
                    "SMOOTH_MAX" => format!("max({}, {})", a, b),
                    _ => format!("(({}) + ({}))", a, b),
                };
                if p.use_clamp {
                    let _ = writeln!(self.body, "    let {}: f32 = clamp({}, 0.0, 1.0);", var, raw);
                } else {
                    let _ = writeln!(self.body, "    let {}: f32 = {};", var, raw);
                }
                ValType::F32
            }
            "VECT_MATH" => {
                let a = self
                    .resolve_input(node, &["Vector_0", "Vector"], const_to_expr(&[0.0, 0.0, 0.0]))
                    .as_vec3();
                let b = self
                    .resolve_input(node, &["Vector_1"], const_to_expr(&[0.0, 0.0, 0.0]))
                    .as_vec3();
                let s = self
                    .resolve_input(node, &["Scale"], const_to_expr(&[1.0]))
                    .as_f32();
                match p.operation.as_str() {
                    "DOT_PRODUCT" => {
                        let _ = writeln!(self.body, "    let {}: f32 = dot({}, {});", var, a, b);
                        ValType::F32
                    }
                    "LENGTH" => {
                        let _ = writeln!(self.body, "    let {}: f32 = length({});", var, a);
                        ValType::F32
                    }
                    "DISTANCE" => {
                        let _ = writeln!(self.body, "    let {}: f32 = distance({}, {});", var, a, b);
                        ValType::F32
                    }
                    "ADD" => {
                        let _ = writeln!(self.body, "    let {}: vec3<f32> = ({}) + ({});", var, a, b);
                        ValType::Vec3
                    }
                    "SUBTRACT" => {
                        let _ = writeln!(self.body, "    let {}: vec3<f32> = ({}) - ({});", var, a, b);
                        ValType::Vec3
                    }
                    "MULTIPLY" => {
                        let _ = writeln!(self.body, "    let {}: vec3<f32> = ({}) * ({});", var, a, b);
                        ValType::Vec3
                    }
                    "DIVIDE" => {
                        let _ = writeln!(
                            self.body,
                            "    let {}: vec3<f32> = vec3<f32>(narc_safe_div(({}).x, ({}).x), narc_safe_div(({}).y, ({}).y), narc_safe_div(({}).z, ({}).z));",
                            var, a, b, a, b, a, b
                        );
                        ValType::Vec3
                    }
                    "CROSS_PRODUCT" => {
                        let _ = writeln!(self.body, "    let {}: vec3<f32> = cross({}, {});", var, a, b);
                        ValType::Vec3
                    }
                    "NORMALIZE" => {
                        let _ = writeln!(
                            self.body,
                            "    let {}_len = length({}); let {}: vec3<f32> = select(vec3<f32>(0.0, 0.0, 1.0), ({}) / {}_len, {}_len > 1e-6);",
                            var, a, var, a, var, var
                        );
                        ValType::Vec3
                    }
                    "SCALE" => {
                        let _ = writeln!(self.body, "    let {}: vec3<f32> = ({}) * ({});", var, a, s);
                        ValType::Vec3
                    }
                    "REFLECT" => {
                        let _ = writeln!(self.body, "    let {}: vec3<f32> = reflect({}, {});", var, a, b);
                        ValType::Vec3
                    }
                    "ABSOLUTE" => {
                        let _ = writeln!(self.body, "    let {}: vec3<f32> = abs({});", var, a);
                        ValType::Vec3
                    }
                    "MINIMUM" => {
                        let _ = writeln!(self.body, "    let {}: vec3<f32> = min({}, {});", var, a, b);
                        ValType::Vec3
                    }
                    "MAXIMUM" => {
                        let _ = writeln!(self.body, "    let {}: vec3<f32> = max({}, {});", var, a, b);
                        ValType::Vec3
                    }
                    _ => {
                        let _ = writeln!(self.body, "    let {}: vec3<f32> = ({}) + ({});", var, a, b);
                        ValType::Vec3
                    }
                }
            }
            "VECTOR_ROTATE" => {
                let v = self
                    .resolve_input(node, &["Vector"], const_to_expr(&[0.0, 0.0, 0.0]))
                    .as_vec3();
                let center = self
                    .resolve_input(node, &["Center"], const_to_expr(&[0.0, 0.0, 0.0]))
                    .as_vec3();
                let angle = self
                    .resolve_input(node, &["Angle"], const_to_expr(&[0.0]))
                    .as_f32();
                let axis = match p.rotation_type.as_str() {
                    "X_AXIS" => "vec3<f32>(1.0, 0.0, 0.0)".to_string(),
                    "Y_AXIS" => "vec3<f32>(0.0, 1.0, 0.0)".to_string(),
                    "Z_AXIS" => "vec3<f32>(0.0, 0.0, 1.0)".to_string(),
                    _ => self
                        .resolve_input(node, &["Axis"], const_to_expr(&[0.0, 0.0, 1.0]))
                        .as_vec3(),
                };
                let _ = writeln!(
                    self.body,
                    "    let {}: vec3<f32> = narc_vec_rotate_axis({}, {}, {}, {});",
                    var, v, center, axis, angle
                );
                ValType::Vec3
            }
            "MAP_RANGE" => {
                let val = self
                    .resolve_input(node, &["Value"], const_to_expr(&[1.0]))
                    .as_f32();
                let fmin = self
                    .resolve_input(node, &["From Min"], const_to_expr(&[0.0]))
                    .as_f32();
                let fmax = self
                    .resolve_input(node, &["From Max"], const_to_expr(&[1.0]))
                    .as_f32();
                let tmin = self
                    .resolve_input(node, &["To Min"], const_to_expr(&[0.0]))
                    .as_f32();
                let tmax = self
                    .resolve_input(node, &["To Max"], const_to_expr(&[1.0]))
                    .as_f32();
                let smooth_mode: u32 = match p.interpolation.as_str() {
                    "SMOOTHSTEP" => 1,
                    "SMOOTHERSTEP" => 2,
                    _ => 0,
                };
                let _ = writeln!(
                    self.body,
                    "    let {}: f32 = narc_map_range({}, {}, {}, {}, {}, {}u, {});",
                    var, val, fmin, fmax, tmin, tmax, smooth_mode, p.use_clamp
                );
                ValType::F32
            }
            "CLAMP" => {
                let val = self
                    .resolve_input(node, &["Value"], const_to_expr(&[1.0]))
                    .as_f32();
                let lo = self
                    .resolve_input(node, &["Min"], const_to_expr(&[0.0]))
                    .as_f32();
                let hi = self
                    .resolve_input(node, &["Max"], const_to_expr(&[1.0]))
                    .as_f32();
                let _ = writeln!(self.body, "    let {}: f32 = clamp({}, {}, {});", var, val, lo, hi);
                ValType::F32
            }
            "MIX" | "MIX_RGB" => {
                let dtype = if node.kind == "MIX_RGB" || p.data_type.is_empty() {
                    "RGBA"
                } else {
                    p.data_type.as_str()
                };
                let fac = self
                    .resolve_input(node, &["Factor", "Fac"], const_to_expr(&[0.5]))
                    .as_f32();
                if dtype == "FLOAT" {
                    let a = self
                        .resolve_input(node, &["A", "A_Float"], const_to_expr(&[0.0]))
                        .as_f32();
                    let b = self
                        .resolve_input(node, &["B", "B_Float"], const_to_expr(&[0.0]))
                        .as_f32();
                    let f_expr = if p.clamp_factor {
                        format!("clamp({}, 0.0, 1.0)", fac)
                    } else {
                        fac
                    };
                    let raw = format!("mix({}, {}, {})", a, b, f_expr);
                    if p.clamp_result {
                        let _ = writeln!(self.body, "    let {}: f32 = clamp({}, 0.0, 1.0);", var, raw);
                    } else {
                        let _ = writeln!(self.body, "    let {}: f32 = {};", var, raw);
                    }
                    ValType::F32
                } else if dtype == "VECTOR" {
                    let a = self
                        .resolve_input(node, &["A", "A_Vector"], const_to_expr(&[0.0, 0.0, 0.0]))
                        .as_vec3();
                    let b = self
                        .resolve_input(node, &["B", "B_Vector"], const_to_expr(&[0.0, 0.0, 0.0]))
                        .as_vec3();
                    let f_expr = if p.clamp_factor {
                        format!("clamp({}, 0.0, 1.0)", fac)
                    } else {
                        fac
                    };
                    let _ = writeln!(self.body, "    let {}: vec3<f32> = mix({}, {}, {});", var, a, b, f_expr);
                    ValType::Vec3
                } else {
                    let a = self
                        .resolve_input(node, &["A", "A_Color", "Color1"], const_to_expr(&[0.5, 0.5, 0.5]))
                        .as_vec3();
                    let b = self
                        .resolve_input(node, &["B", "B_Color", "Color2"], const_to_expr(&[0.5, 0.5, 0.5]))
                        .as_vec3();
                    let mode: u32 = match p.blend_type.as_str() {
                        "MULTIPLY" => 1,
                        "ADD" => 2,
                        "SUBTRACT" => 3,
                        "SCREEN" => 4,
                        "OVERLAY" => 5,
                        "DARKEN" => 6,
                        "LIGHTEN" => 7,
                        "COLOR" => 8,
                        "DIFFERENCE" => 9,
                        _ => 0,
                    };
                    let _ = writeln!(
                        self.body,
                        "    let {}: vec3<f32> = narc_blend_rgba({}u, {}, {}, {}, {}, {});",
                        var, mode, fac, a, b, p.clamp_factor, p.clamp_result
                    );
                    ValType::Vec3
                }
            }
            "HUE_SAT" => {
                let h = self.resolve_input(node, &["Hue"], const_to_expr(&[0.5])).as_f32();
                let s = self.resolve_input(node, &["Saturation"], const_to_expr(&[1.0])).as_f32();
                let v = self.resolve_input(node, &["Value"], const_to_expr(&[1.0])).as_f32();
                let fac = self.resolve_input(node, &["Fac"], const_to_expr(&[1.0])).as_f32();
                let col = self
                    .resolve_input(node, &["Color"], const_to_expr(&[0.8, 0.8, 0.8]))
                    .as_vec3();
                let _ = writeln!(
                    self.body,
                    "    let {}: vec3<f32> = narc_hue_sat({}, {}, {}, {}, {});",
                    var, h, s, v, fac, col
                );
                ValType::Vec3
            }
            "BRIGHTCONTRAST" => {
                let col = self
                    .resolve_input(node, &["Color"], const_to_expr(&[1.0, 1.0, 1.0]))
                    .as_vec3();
                let br = self.resolve_input(node, &["Bright"], const_to_expr(&[0.0])).as_f32();
                let ct = self.resolve_input(node, &["Contrast"], const_to_expr(&[0.0])).as_f32();
                let _ = writeln!(
                    self.body,
                    "    let {}: vec3<f32> = max(({} - vec3<f32>(0.5)) * (1.0 + {}) + vec3<f32>(0.5 + {}), vec3<f32>(0.0));",
                    var, col, ct, br
                );
                ValType::Vec3
            }
            "GAMMA" => {
                let col = self
                    .resolve_input(node, &["Color"], const_to_expr(&[1.0, 1.0, 1.0]))
                    .as_vec3();
                let gm = self.resolve_input(node, &["Gamma"], const_to_expr(&[1.0])).as_f32();
                let _ = writeln!(
                    self.body,
                    "    let {}: vec3<f32> = pow(max({}, vec3<f32>(1e-6)), vec3<f32>(max({}, 0.01)));",
                    var, col, gm
                );
                ValType::Vec3
            }
            "INVERT" => {
                let fac = self.resolve_input(node, &["Fac"], const_to_expr(&[1.0])).as_f32();
                let col = self
                    .resolve_input(node, &["Color"], const_to_expr(&[0.0, 0.0, 0.0]))
                    .as_vec3();
                let _ = writeln!(
                    self.body,
                    "    let {}: vec3<f32> = mix({}, vec3<f32>(1.0) - {}, clamp({}, 0.0, 1.0));",
                    var, col, col, fac
                );
                ValType::Vec3
            }
            "RGBTOBW" => {
                let col = self
                    .resolve_input(node, &["Color"], const_to_expr(&[0.5, 0.5, 0.5]))
                    .as_vec3();
                let _ = writeln!(self.body, "    let {}: f32 = narc_rgb_to_bw({});", var, col);
                ValType::F32
            }
            "VALTORGB" => {
                let fac = self
                    .resolve_input(node, &["Fac", "Factor"], const_to_expr(&[0.5]))
                    .as_f32();
                if p.ramp_stops.is_empty() {
                    let _ = writeln!(self.body, "    let {}: vec4<f32> = vec4<f32>(vec3<f32>({}), 1.0);", var, fac);
                } else {
                    let first = p.ramp_stops[0];
                    let _ = writeln!(self.body, "    let {}_t = clamp({}, 0.0, 1.0);", var, fac);
                    let _ = writeln!(
                        self.body,
                        "    var {}: vec4<f32> = vec4<f32>({}, {}, {}, {});",
                        var,
                        fmt_f32(first[1]),
                        fmt_f32(first[2]),
                        fmt_f32(first[3]),
                        fmt_f32(first[4])
                    );
                    let is_const = p.ramp_interp == "CONSTANT";
                    for i in 1..p.ramp_stops.len() {
                        let prev = p.ramp_stops[i - 1];
                        let cur = p.ramp_stops[i];
                        let c_cur = format!(
                            "vec4<f32>({}, {}, {}, {})",
                            fmt_f32(cur[1]),
                            fmt_f32(cur[2]),
                            fmt_f32(cur[3]),
                            fmt_f32(cur[4])
                        );
                        if is_const {
                            let _ = writeln!(
                                self.body,
                                "    if ({}_t >= {}) {{ {} = {}; }}",
                                var,
                                fmt_f32(cur[0]),
                                var,
                                c_cur
                            );
                        } else {
                            let span = (cur[0] - prev[0]).max(1e-5);
                            let _ = writeln!(
                                self.body,
                                "    if ({}_t > {}) {{ let {}_w = clamp(({}_t - {}) / {}, 0.0, 1.0); {} = mix({}, {}, {}_w); }}",
                                var,
                                fmt_f32(prev[0]),
                                var,
                                var,
                                fmt_f32(prev[0]),
                                fmt_f32(span),
                                var,
                                var,
                                c_cur,
                                var
                            );
                        }
                    }
                }
                ValType::Vec4
            }
            "COMBXYZ" | "COMBINE_COLOR" => {
                let x = self
                    .resolve_input(node, &["X", "Red"], const_to_expr(&[0.0]))
                    .as_f32();
                let y = self
                    .resolve_input(node, &["Y", "Green"], const_to_expr(&[0.0]))
                    .as_f32();
                let z = self
                    .resolve_input(node, &["Z", "Blue"], const_to_expr(&[0.0]))
                    .as_f32();
                let _ = writeln!(self.body, "    let {}: vec3<f32> = vec3<f32>({}, {}, {});", var, x, y, z);
                ValType::Vec3
            }
            "SEPXYZ" => {
                let v = self
                    .resolve_input(node, &["Vector"], const_to_expr(&[0.0, 0.0, 0.0]))
                    .as_vec3();
                let _ = writeln!(self.body, "    let {}: vec3<f32> = {};", var, v);
                ValType::Vec3
            }
            "SEPARATE_COLOR" | "SEPRGB" => {
                let c = self
                    .resolve_input(node, &["Color", "Image"], const_to_expr(&[0.0, 0.0, 0.0]))
                    .as_vec3();
                let _ = writeln!(self.body, "    let {}: vec3<f32> = {};", var, c);
                ValType::Vec3
            }
            "LAYER_WEIGHT" => {
                let blend = self
                    .resolve_input(node, &["Blend"], const_to_expr(&[0.5]))
                    .as_f32();
                if self.mode == GraphMode::World {
                    let _ = writeln!(self.body, "    let {}: vec2<f32> = vec2<f32>(0.0, 0.0);", var);
                } else {
                    let nrm = self
                        .resolve_input(
                            node,
                            &["Normal"],
                            TypedExpr {
                                code: "ctx.world_normal".to_string(),
                                ty: ValType::Vec3,
                            },
                        )
                        .as_vec3();
                    let _ = writeln!(
                        self.body,
                        "    let {}: vec2<f32> = narc_layer_weight({}, ctx.view_dir, {});",
                        var, nrm, blend
                    );
                }
                ValType::F32
            }
            "FRESNEL" => {
                let ior = self.resolve_input(node, &["IOR"], const_to_expr(&[1.45])).as_f32();
                if self.mode == GraphMode::World {
                    let _ = writeln!(self.body, "    let {}: f32 = 0.04;", var);
                } else {
                    let nrm = self
                        .resolve_input(
                            node,
                            &["Normal"],
                            TypedExpr {
                                code: "ctx.world_normal".to_string(),
                                ty: ValType::Vec3,
                            },
                        )
                        .as_vec3();
                    let _ = writeln!(
                        self.body,
                        "    let {}_r0 = pow((1.0 - {}) / (1.0 + {}), 2.0); let {}: f32 = {}_r0 + (1.0 - {}_r0) * pow(1.0 - clamp(dot(normalize({}), ctx.view_dir), 0.0, 1.0), 5.0);",
                        var, ior, ior, var, var, var, nrm
                    );
                }
                ValType::F32
            }
            "AMBIENT_OCCLUSION" => {
                let col = self
                    .resolve_input(node, &["Color"], const_to_expr(&[1.0, 1.0, 1.0]))
                    .as_vec3();
                if self.mode == GraphMode::World {
                    let _ = writeln!(self.body, "    let {}: vec4<f32> = vec4<f32>({}, 1.0);", var, col);
                } else {
                    let _ = writeln!(
                        self.body,
                        "    let {}: vec4<f32> = vec4<f32>(({}) * ctx.shadows_ao.a, ctx.shadows_ao.a);",
                        var, col
                    );
                }
                ValType::Vec4
            }
            "NORMAL_MAP" => {
                if self.mode == GraphMode::World {
                    let _ = writeln!(self.body, "    let {}: vec3<f32> = ctx.world_dir;", var);
                } else {
                    // Normal map tangent-space perturbation is already baked into ctx.world_normal by G-Buffer
                    let _ = writeln!(self.body, "    let {}: vec3<f32> = ctx.world_normal;", var);
                }
                ValType::Vec3
            }
            "BSDF_DIFFUSE" | "BSDF_TOON" => {
                let col = self
                    .resolve_input(node, &["Color"], const_to_expr(&[0.8, 0.8, 0.8]))
                    .as_vec3();
                let rough = self
                    .resolve_input(node, &["Roughness"], const_to_expr(&[0.5]))
                    .as_f32();
                let nrm = self
                    .resolve_input(
                        node,
                        &["Normal"],
                        TypedExpr {
                            code: "ctx.world_normal".to_string(),
                            ty: ValType::Vec3,
                        },
                    )
                    .as_vec3();
                if self.mode == GraphMode::World {
                    let _ = writeln!(self.body, "    let {}: vec3<f32> = {};", var, col);
                } else {
                    let _ = writeln!(
                        self.body,
                        "    let {}: vec3<f32> = narc_eval_diffuse_lit(ctx, {}, {}, {});",
                        var, col, rough, nrm
                    );
                }
                ValType::Vec3
            }
            "BSDF_GLOSSY" => {
                let col = self
                    .resolve_input(node, &["Color"], const_to_expr(&[0.8, 0.8, 0.8]))
                    .as_vec3();
                let rough = self
                    .resolve_input(node, &["Roughness"], const_to_expr(&[0.25]))
                    .as_f32();
                let nrm = self
                    .resolve_input(
                        node,
                        &["Normal"],
                        TypedExpr {
                            code: "ctx.world_normal".to_string(),
                            ty: ValType::Vec3,
                        },
                    )
                    .as_vec3();
                if self.mode == GraphMode::World {
                    let _ = writeln!(self.body, "    let {}: vec3<f32> = {};", var, col);
                } else {
                    let _ = writeln!(
                        self.body,
                        "    let {}: vec3<f32> = narc_eval_glossy_lit(ctx, {}, {}, {});",
                        var, col, rough, nrm
                    );
                }
                ValType::Vec3
            }
            "BSDF_PRINCIPLED" => {
                let col = self
                    .resolve_input(node, &["Base Color"], const_to_expr(&[0.8, 0.8, 0.8]))
                    .as_vec3();
                let met = self
                    .resolve_input(node, &["Metallic"], const_to_expr(&[0.0]))
                    .as_f32();
                let rough = self
                    .resolve_input(node, &["Roughness"], const_to_expr(&[0.5]))
                    .as_f32();
                let sss = self
                    .resolve_input(node, &["Subsurface Weight", "Subsurface"], const_to_expr(&[0.0]))
                    .as_f32();
                let em_col = self
                    .resolve_input(node, &["Emission Color", "Emission"], const_to_expr(&[0.0, 0.0, 0.0]))
                    .as_vec3();
                let em_str = self
                    .resolve_input(node, &["Emission Strength"], const_to_expr(&[0.0]))
                    .as_f32();
                let nrm = self
                    .resolve_input(
                        node,
                        &["Normal"],
                        TypedExpr {
                            code: "ctx.world_normal".to_string(),
                            ty: ValType::Vec3,
                        },
                    )
                    .as_vec3();
                if self.mode == GraphMode::World {
                    let _ = writeln!(self.body, "    let {}: vec3<f32> = {};", var, col);
                } else {
                    let _ = writeln!(
                        self.body,
                        "    let {}: vec3<f32> = narc_eval_principled_lit(ctx, {}, {}, {}, {}, ({}) * ({}), {});",
                        var, col, met, rough, nrm, em_col, em_str, sss
                    );
                }
                ValType::Vec3
            }
            "SHADERTORGB" => {
                let sh = self
                    .resolve_input(node, &["Shader"], const_to_expr(&[0.0, 0.0, 0.0]))
                    .as_vec3();
                let _ = writeln!(self.body, "    let {}: vec3<f32> = max({}, vec3<f32>(0.0));", var, sh);
                ValType::Vec3
            }
            "EMISSION" | "BACKGROUND" => {
                let col = self
                    .resolve_input(node, &["Color"], const_to_expr(&[1.0, 1.0, 1.0]))
                    .as_vec3();
                let st = self
                    .resolve_input(node, &["Strength"], const_to_expr(&[1.0]))
                    .as_f32();
                let _ = writeln!(self.body, "    let {}: vec3<f32> = ({}) * max({}, 0.0);", var, col, st);
                ValType::Vec3
            }
            "BSDF_TRANSPARENT" => {
                let _ = writeln!(self.body, "    let {}: vec3<f32> = vec3<f32>(0.0);", var);
                ValType::Vec3
            }
            "MIX_SHADER" => {
                let fac = self
                    .resolve_input(node, &["Fac", "Factor"], const_to_expr(&[0.5]))
                    .as_f32();
                let s0 = self
                    .resolve_input(node, &["Shader_0", "Shader"], const_to_expr(&[0.0, 0.0, 0.0]))
                    .as_vec3();
                let s1 = self
                    .resolve_input(node, &["Shader_1"], const_to_expr(&[0.0, 0.0, 0.0]))
                    .as_vec3();
                let _ = writeln!(
                    self.body,
                    "    let {}: vec3<f32> = mix({}, {}, clamp({}, 0.0, 1.0));",
                    var, s0, s1, fac
                );
                ValType::Vec3
            }
            "ADD_SHADER" => {
                let s0 = self
                    .resolve_input(node, &["Shader_0", "Shader"], const_to_expr(&[0.0, 0.0, 0.0]))
                    .as_vec3();
                let s1 = self
                    .resolve_input(node, &["Shader_1"], const_to_expr(&[0.0, 0.0, 0.0]))
                    .as_vec3();
                let _ = writeln!(self.body, "    let {}: vec3<f32> = ({}) + ({});", var, s0, s1);
                ValType::Vec3
            }
            "OUTPUT_MATERIAL" | "OUTPUT_WORLD" => {
                let surf = self
                    .resolve_input(node, &["Surface"], const_to_expr(&[0.0, 0.0, 0.0]))
                    .as_vec3();
                let _ = writeln!(self.body, "    let {}: vec3<f32> = max({}, vec3<f32>(0.0));", var, surf);
                ValType::Vec3
            }
            _ => {
                let _ = writeln!(self.body, "    let {}: vec3<f32> = vec3<f32>(0.0);", var);
                ValType::Vec3
            }
        }
    }
}

/// Compiles a set of custom material graphs into WGSL functions + dispatcher
/// meant to be injected into the NARC-RC deferred shading shader.
pub fn compile_material_graphs_wgsl(set: &MaterialGraphSet) -> Result<String> {
    let mut out = String::new();
    out.push_str(WGSL_NODE_RUNTIME_LIB);
    out.push('\n');

    let mut active_ids: Vec<u32> = Vec::new();
    for mat in &set.materials {
        if mat.nodes.is_empty() {
            continue;
        }
        let mut emitter = GraphEmitter::new(&mat.nodes, GraphMode::Material);
        emitter.ensure_node(mat.output_node);
        let Some((res_var, res_ty)) = emitter.node_vars.get(&mat.output_node).cloned() else {
            continue;
        };
        let res_vec3 = TypedExpr {
            code: res_var,
            ty: res_ty,
        }
        .as_vec3();
        let _ = writeln!(
            out,
            "fn narc_eval_mat_{}(ctx: NarcShaderCtx) -> vec3<f32> {{",
            mat.mat_id
        );
        out.push_str(&emitter.body);
        let _ = writeln!(out, "    return max({}, vec3<f32>(0.0));", res_vec3);
        out.push_str("}\n\n");
        active_ids.push(mat.mat_id);
    }

    out.push_str("fn narc_eval_custom_material(mat_id: u32, ctx: NarcShaderCtx) -> vec4<f32> {\n");
    if !active_ids.is_empty() {
        out.push_str("    switch (mat_id) {\n");
        for id in &active_ids {
            let _ = writeln!(
                out,
                "        case {}u: {{ return vec4<f32>(narc_eval_mat_{}(ctx), 1.0); }}",
                id, id
            );
        }
        out.push_str("        default: { return vec4<f32>(0.0, 0.0, 0.0, 0.0); }\n");
        out.push_str("    }\n");
    } else {
        out.push_str("    return vec4<f32>(0.0, 0.0, 0.0, 0.0);\n");
    }
    out.push_str("}\n");
    Ok(out)
}

/// Compiles a procedural World node graph into a standalone WebGPU/Metal WGSL compute shader
/// that bakes a 512x256 FP16 equirectangular HDRI environment texture in < 2 ms.
pub fn compile_world_bake_wgsl(world: &WorldGraphIr) -> Result<String> {
    if world.nodes.is_empty() {
        return Err(anyhow!("empty world graph"));
    }
    let mut emitter = GraphEmitter::new(&world.nodes, GraphMode::World);
    emitter.ensure_node(world.output_node);
    let Some((res_var, res_ty)) = emitter.node_vars.get(&world.output_node).cloned() else {
        return Err(anyhow!("world output node {} missing", world.output_node));
    };
    let res_vec3 = TypedExpr {
        code: res_var,
        ty: res_ty,
    }
    .as_vec3();

    let mut out = String::new();
    out.push_str(WGSL_NODE_RUNTIME_LIB);
    out.push_str(
        r#"
struct WorldShaderCtx {
    world_dir: vec3<f32>,
};

@group(0) @binding(0) var world_hdri_out: texture_storage_2d<rgba16float, write>;

fn narc_eval_world_dir(ctx: WorldShaderCtx) -> vec3<f32> {
"#,
    );
    out.push_str(&emitter.body);
    let _ = writeln!(out, "    return max({}, vec3<f32>(0.0));", res_vec3);
    out.push_str(
        r#"}

@compute @workgroup_size(8, 8, 1)
fn cs_bake_world(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(world_hdri_out);
    if (gid.x >= dims.x || gid.y >= dims.y) {
        return;
    }
    let u = (f32(gid.x) + 0.5) / f32(dims.x);
    let v = (f32(gid.y) + 0.5) / f32(dims.y);
    let phi = (u - 0.5) * NARC_TAU;
    let theta = (v - 0.5) * NARC_PI;
    let cos_t = cos(theta);
    let rd = normalize(vec3<f32>(cos_t * cos(phi), cos_t * sin(phi), sin(theta)));
    var ctx: WorldShaderCtx;
    ctx.world_dir = rd;
    let col = clamp(narc_eval_world_dir(ctx), vec3<f32>(0.0), vec3<f32>(64.0));
    textureStore(world_hdri_out, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(col, 1.0));
}
"#,
    );
    Ok(out)
}
