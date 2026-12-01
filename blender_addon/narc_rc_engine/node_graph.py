import json
import math


_CUSTOM_MATERIAL_TRIGGERS = {
    "GROUP",
    "SHADERTORGB",
    "TEX_NOISE",
    "TEX_WAVE",
    "TEX_VORONOI",
    "VALTORGB",
    "HUE_SAT",
    "BRIGHTCONTRAST",
    "GAMMA",
    "INVERT",
    "MATH",
    "VECT_MATH",
    "VECTOR_ROTATE",
    "MAP_RANGE",
    "CLAMP",
    "LAYER_WEIGHT",
    "FRESNEL",
    "AMBIENT_OCCLUSION",
    "MIX",
    "MIX_RGB",
    "RGBTOBW",
    "COMBXYZ",
    "SEPXYZ",
    "COMBINE_COLOR",
    "BSDF_TOON",
}


def _socket_default_values(sock):
    if not hasattr(sock, "default_value"):
        return [0.0]
    val = sock.default_value
    if isinstance(val, (int, float)):
        return [float(val)]
    try:
        return [float(x) for x in val]
    except Exception:
        return [0.0]


def material_needs_custom_shader(mat) -> bool:
    """Returns True if a Blender material uses procedural, NPR, ShaderToRGB, or NodeGroup shading
    that benefits from dynamic WGSL compilation via narc-shader."""
    if mat is None or not getattr(mat, "use_nodes", False) or mat.node_tree is None:
        return False
    for n in mat.node_tree.nodes:
        if n.type in _CUSTOM_MATERIAL_TRIGGERS:
            return True
    return False


def world_needs_procedural_bake(world) -> bool:
    """Returns True if a Blender World uses procedural/group nodes (e.g. CYM_Sky_Group, Sky Texture)
    rather than a plain Background color or Environment Image."""
    if world is None or not getattr(world, "use_nodes", False) or world.node_tree is None:
        return False
    for n in world.node_tree.nodes:
        if n.type == "TEX_ENVIRONMENT" and n.image is not None:
            return False
    for n in world.node_tree.nodes:
        if n.type == "BACKGROUND":
            col_in = n.inputs.get("Color")
            if col_in is not None and col_in.is_linked:
                return True
    return False


class _GraphFlattener:
    """Flattens a Blender ShaderNodeTree (including nested ShaderNodeGroups and Reroutes)
    into a portable narc-shader IR node list."""

    def __init__(self, mat_reg=None, baked_uv_mapping=None):
        self.mat_reg = mat_reg
        self.baked_uv_mapping = baked_uv_mapping
        self.nodes = []
        self.key_to_id = {}

    def _alloc_node(self, kind: str, params: dict, inputs: dict) -> int:
        nid = len(self.nodes)
        self.nodes.append(
            {
                "id": nid,
                "kind": kind,
                "params": params,
                "inputs": inputs,
            }
        )
        return nid

    def _trace_socket(self, sock, group_stack, depth=0):
        if sock is None or depth > 48:
            return {"type": "const", "values": [0.0]}
        if not sock.is_linked:
            return {"type": "const", "values": _socket_default_values(sock)}

        link = sock.links[0]
        from_node = link.from_node
        from_sock = link.from_socket
        if from_node is None:
            return {"type": "const", "values": _socket_default_values(sock)}

        # Pass transparently through Reroute nodes
        if from_node.type == "REROUTE":
            return self._trace_socket(from_node.inputs[0], group_stack, depth + 1)

        # Exit ShaderNodeGroup via Group Input -> outer group's matching input socket
        if from_node.type == "GROUP_INPUT" and len(group_stack) > 0:
            outer_group = group_stack[-1]
            parent_stack = group_stack[:-1]
            outer_sock = outer_group.inputs.get(from_sock.name)
            if outer_sock is not None:
                return self._trace_socket(outer_sock, parent_stack, depth + 1)
            return {"type": "const", "values": _socket_default_values(sock)}

        # Enter ShaderNodeGroup via matching Group Output inside group.node_tree
        if from_node.type == "GROUP" and from_node.node_tree is not None:
            child_stack = group_stack + (from_node,)
            for gn in from_node.node_tree.nodes:
                if gn.type == "GROUP_OUTPUT":
                    gsock = gn.inputs.get(from_sock.name)
                    if gsock is not None:
                        return self._trace_socket(gsock, child_stack, depth + 1)
            return {"type": "const", "values": _socket_default_values(sock)}

        nid = self._emit_node(from_node, group_stack, depth + 1)
        return {"type": "link", "node": nid, "socket": from_sock.name}

    def _mapping_matches_baked(self, loc, rot, scl, vtype) -> bool:
        if self.baked_uv_mapping is None:
            return False
        blx, bly, brz, bsx, bsy, bvtype = self.baked_uv_mapping
        return (
            bvtype == vtype
            and abs(loc[0] - blx) < 1e-3
            and abs(loc[1] - bly) < 1e-3
            and abs(rot[2] - brz) < 1e-3
            and abs(scl[0] - bsx) < 1e-3
            and abs(scl[1] - bsy) < 1e-3
        )

    def _emit_node(self, node, group_stack, depth=0) -> int:
        key = (node.as_pointer(), tuple(g.as_pointer() for g in group_stack))
        if key in self.key_to_id:
            return self.key_to_id[key]

        # Reserve node slot first to break any unexpected cycles safely
        nid = len(self.nodes)
        self.key_to_id[key] = nid
        self.nodes.append({"id": nid, "kind": node.type, "params": {}, "inputs": {}})

        ntype = node.type
        params = {}
        inputs = {}

        if ntype == "VALUE":
            params["scalar"] = float(node.outputs[0].default_value)
        elif ntype == "RGB":
            c = node.outputs[0].default_value
            params["color"] = [float(c[0]), float(c[1]), float(c[2]), float(c[3]) if len(c) > 3 else 1.0]
        elif ntype == "MATH":
            params["operation"] = str(getattr(node, "operation", "ADD"))
            params["use_clamp"] = bool(getattr(node, "use_clamp", False))
            v_idx = 0
            for inp in node.inputs:
                inputs[f"Value_{v_idx}"] = self._trace_socket(inp, group_stack, depth + 1)
                v_idx += 1
        elif ntype == "VECT_MATH":
            params["operation"] = str(getattr(node, "operation", "ADD"))
            v_idx = 0
            for inp in node.inputs:
                if inp.name == "Scale":
                    inputs["Scale"] = self._trace_socket(inp, group_stack, depth + 1)
                else:
                    inputs[f"Vector_{v_idx}"] = self._trace_socket(inp, group_stack, depth + 1)
                    v_idx += 1
        elif ntype == "VECTOR_ROTATE":
            params["rotation_type"] = str(getattr(node, "rotation_type", "AXIS_ANGLE"))
            for inp in node.inputs:
                inputs[inp.name] = self._trace_socket(inp, group_stack, depth + 1)
        elif ntype == "MAP_RANGE":
            params["interpolation"] = str(getattr(node, "interpolation_type", "LINEAR"))
            params["use_clamp"] = bool(getattr(node, "clamp", True))
            for inp in node.inputs:
                if inp.type == "VALUE":
                    inputs[inp.name] = self._trace_socket(inp, group_stack, depth + 1)
        elif ntype == "MIX":
            dtype = str(getattr(node, "data_type", "RGBA"))
            params["data_type"] = dtype
            params["blend_type"] = str(getattr(node, "blend_type", "MIX"))
            params["clamp_factor"] = bool(getattr(node, "clamp_factor", True))
            params["clamp_result"] = bool(getattr(node, "clamp_result", False))
            # Blender 3.4+/5.x ShaderNodeMix keeps typed sockets at known positions/types
            fac_sock = None
            a_sock = None
            b_sock = None
            target_type = {"FLOAT": "VALUE", "VECTOR": "VECTOR", "RGBA": "RGBA"}.get(dtype, "RGBA")
            for inp in node.inputs:
                if inp.name in {"Factor", "Fac"} and fac_sock is None:
                    fac_sock = inp
                elif inp.name == "A" and inp.type == target_type and a_sock is None:
                    a_sock = inp
                elif inp.name == "B" and inp.type == target_type and b_sock is None:
                    b_sock = inp
            if fac_sock is not None:
                inputs["Factor"] = self._trace_socket(fac_sock, group_stack, depth + 1)
            if a_sock is not None:
                inputs["A"] = self._trace_socket(a_sock, group_stack, depth + 1)
            if b_sock is not None:
                inputs["B"] = self._trace_socket(b_sock, group_stack, depth + 1)
        elif ntype == "MIX_RGB":
            params["data_type"] = "RGBA"
            params["blend_type"] = str(getattr(node, "blend_type", "MIX"))
            params["clamp_factor"] = True
            params["clamp_result"] = bool(getattr(node, "use_clamp", False))
            for inp in node.inputs:
                inputs[inp.name] = self._trace_socket(inp, group_stack, depth + 1)
        elif ntype == "VALTORGB":
            ramp = getattr(node, "color_ramp", None)
            if ramp is not None:
                params["ramp_interp"] = str(getattr(ramp, "interpolation", "LINEAR"))
                stops = []
                for el in ramp.elements:
                    c = el.color
                    stops.append([float(el.position), float(c[0]), float(c[1]), float(c[2]), float(c[3])])
                stops.sort(key=lambda s: s[0])
                params["ramp_stops"] = stops
            fac_in = node.inputs.get("Fac") or (node.inputs[0] if len(node.inputs) > 0 else None)
            if fac_in is not None:
                inputs["Fac"] = self._trace_socket(fac_in, group_stack, depth + 1)
        elif ntype == "TEX_IMAGE":
            img = getattr(node, "image", None)
            cs = getattr(getattr(img, "colorspace_settings", None), "name", "sRGB") if img is not None else "sRGB"
            is_data = cs in {"Non-Color", "Raw"}
            tex_id = -1
            if img is not None and self.mat_reg is not None:
                tex_id = self.mat_reg._upload_data_tex(img) if is_data else self.mat_reg._upload_color_tex(img)
            params["tex_id"] = int(tex_id)
            params["is_data_tex"] = bool(is_data)
            params["color"] = [0.8, 0.8, 0.8, 1.0]
            vec_in = node.inputs.get("Vector")
            if vec_in is not None and vec_in.is_linked:
                inputs["Vector"] = self._trace_socket(vec_in, group_stack, depth + 1)
        elif ntype == "MAPPING":
            loc = list(node.inputs["Location"].default_value) if "Location" in node.inputs else [0.0, 0.0, 0.0]
            rot = list(node.inputs["Rotation"].default_value) if "Rotation" in node.inputs else [0.0, 0.0, 0.0]
            scl = list(node.inputs["Scale"].default_value) if "Scale" in node.inputs else [1.0, 1.0, 1.0]
            vtype = str(getattr(node, "vector_type", "POINT"))
            if self._mapping_matches_baked(loc, rot, scl, vtype):
                # Vertex UVs already have this Mapping transform baked in; emit identity to avoid double-scale
                params["vector_type"] = "POINT"
                params["mapping_loc"] = [0.0, 0.0, 0.0]
                params["mapping_rot"] = [0.0, 0.0, 0.0]
                params["mapping_scale"] = [1.0, 1.0, 1.0]
                vec_in = node.inputs.get("Vector")
                if vec_in is not None and vec_in.is_linked:
                    inputs["Vector"] = self._trace_socket(vec_in, group_stack, depth + 1)
            else:
                params["vector_type"] = vtype
                params["mapping_loc"] = [float(loc[0]), float(loc[1]), float(loc[2])]
                params["mapping_rot"] = [float(rot[0]), float(rot[1]), float(rot[2])]
                params["mapping_scale"] = [float(scl[0]), float(scl[1]), float(scl[2])]
                for inp in node.inputs:
                    inputs[inp.name] = self._trace_socket(inp, group_stack, depth + 1)
        elif ntype == "TEX_WAVE":
            params["wave_type"] = str(getattr(node, "wave_type", "BANDS"))
            params["wave_profile"] = str(getattr(node, "wave_profile", "SIN"))
            for inp in node.inputs:
                inputs[inp.name] = self._trace_socket(inp, group_stack, depth + 1)
        elif ntype == "TEX_SKY":
            elev = float(getattr(node, "sun_elevation", 0.4))
            rot = float(getattr(node, "sun_rotation", 0.0))
            params["sun_dir"] = [
                math.cos(elev) * math.sin(rot),
                math.cos(elev) * math.cos(rot),
                math.sin(elev),
            ]
            vec_in = node.inputs.get("Vector")
            if vec_in is not None and vec_in.is_linked:
                inputs["Vector"] = self._trace_socket(vec_in, group_stack, depth + 1)
        elif ntype in {"MIX_SHADER", "ADD_SHADER"}:
            s_idx = 0
            for inp in node.inputs:
                if inp.type == "SHADER":
                    inputs[f"Shader_{s_idx}"] = self._trace_socket(inp, group_stack, depth + 1)
                    s_idx += 1
                else:
                    inputs[inp.name] = self._trace_socket(inp, group_stack, depth + 1)
        else:
            for inp in node.inputs:
                if inp.is_linked or inp.type in {"VALUE", "RGBA", "VECTOR", "INT"}:
                    inputs[inp.name] = self._trace_socket(inp, group_stack, depth + 1)

        self.nodes[nid] = {
            "id": nid,
            "kind": ntype,
            "params": params,
            "inputs": inputs,
        }
        return nid


def serialize_material_graph(mat, mat_id: int, mat_reg, baked_uv_mapping=None):
    """Flattens a Blender Material node tree into a MaterialGraphIr dict, or None."""
    if not material_needs_custom_shader(mat):
        return None
    nt = mat.node_tree
    outputs = [n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"]
    if not outputs:
        return None
    outputs.sort(key=lambda n: 0 if getattr(n, "is_active_output", False) else 1)
    out_node = outputs[0]
    surf = out_node.inputs.get("Surface")
    if surf is None or not surf.is_linked:
        return None

    flattener = _GraphFlattener(mat_reg=mat_reg, baked_uv_mapping=baked_uv_mapping)
    out_id = flattener._emit_node(out_node, ())
    return {
        "mat_id": int(mat_id),
        "name": mat.name,
        "output_node": out_id,
        "nodes": flattener.nodes,
    }


def serialize_world_graph(world):
    """Flattens a Blender World node tree into a WorldGraphIr JSON string, or None."""
    if not world_needs_procedural_bake(world):
        return None
    nt = world.node_tree
    outputs = [n for n in nt.nodes if n.type == "OUTPUT_WORLD"]
    if not outputs:
        return None
    outputs.sort(key=lambda n: 0 if getattr(n, "is_active_output", False) else 1)
    out_node = outputs[0]
    surf = out_node.inputs.get("Surface")
    if surf is None or not surf.is_linked:
        return None

    flattener = _GraphFlattener(mat_reg=None, baked_uv_mapping=None)
    out_id = flattener._emit_node(out_node, ())
    return json.dumps({"output_node": out_id, "nodes": flattener.nodes})
