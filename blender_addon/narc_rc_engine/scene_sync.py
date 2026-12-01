import ctypes
import json
import math
import os
import bpy
import numpy as np
from mathutils import Vector

from .bridge import NarcMaterialDesc
from .node_graph import serialize_material_graph, serialize_world_graph


_NON_ALBEDO_IMG_KEYWORDS = (
    "normal",
    "_nrm",
    "_nor",
    "norm",
    "rough",
    "_rgh",
    "metal",
    "_met",
    "bump",
    "disp",
    "height",
    "_ao",
    "ambient",
    "mask",
    "alpha",
    "opacity",
    "spec",
    "gloss",
    "orm",
    "arm",
)
_ALBEDO_IMG_KEYWORDS = ("base", "albedo", "diff", "color", "colour", "_col", "_bc", "_d.", "tex")
_BSDF_TYPES = {
    "BSDF_PRINCIPLED",
    "BSDF_DIFFUSE",
    "BSDF_GLOSSY",
    "BSDF_TOON",
    "BSDF_TRANSLUCENT",
    "BSDF_SHEEN",
    "BSDF_VELVET",
    "SUBSURFACE_SCATTERING",
    "EMISSION",
}


def _trace_uv_info(vec_socket, visited=None, max_depth=8, group_stack=()):
    """Traces a TEX_IMAGE Vector socket upstream to find (uv_attr_name, uv_mapping).
    uv_mapping is (loc_x, loc_y, rot_z, scale_x, scale_y, vector_type) when a Mapping node is present.
    """
    uv_name = None
    uv_mapping = None
    if vec_socket is None or not vec_socket.is_linked or max_depth <= 0:
        return None, None
    if visited is None:
        visited = set()

    for link in vec_socket.links:
        node = link.from_node
        if node is None:
            continue
        key = (node.as_pointer(), getattr(link.from_socket, "name", ""), len(group_stack))
        if key in visited:
            continue
        visited.add(key)

        if node.type == "MAPPING":
            loc = node.inputs["Location"].default_value if "Location" in node.inputs else (0.0, 0.0, 0.0)
            rot = node.inputs["Rotation"].default_value if "Rotation" in node.inputs else (0.0, 0.0, 0.0)
            scl = node.inputs["Scale"].default_value if "Scale" in node.inputs else (1.0, 1.0, 1.0)
            vtype = getattr(node, "vector_type", "POINT")
            uv_mapping = (
                float(loc[0]),
                float(loc[1]),
                float(rot[2]),
                float(scl[0]),
                float(scl[1]),
                str(vtype),
            )
            vec_in = node.inputs.get("Vector")
            if vec_in is not None and vec_in.is_linked:
                sub_name, _ = _trace_uv_info(vec_in, visited, max_depth - 1, group_stack)
                if sub_name:
                    uv_name = sub_name
            return uv_name, uv_mapping

        if node.type == "UVMAP":
            name = getattr(node, "uv_map", "")
            if name:
                return name, None
            continue

        if node.type == "ATTRIBUTE":
            name = getattr(node, "attribute_name", "")
            if name:
                return name, None
            continue

        if node.type == "GROUP_INPUT" and len(group_stack) > 0:
            outer_group = group_stack[-1]
            parent_stack = group_stack[:-1]
            in_name = getattr(link.from_socket, "name", "")
            outer_sock = outer_group.inputs.get(in_name)
            if outer_sock is not None and outer_sock.is_linked:
                sub_name, sub_map = _trace_uv_info(outer_sock, visited, max_depth - 1, parent_stack)
                if sub_name is not None or sub_map is not None:
                    return sub_name, sub_map
            continue

        if node.type == "GROUP" and node.node_tree is not None:
            out_name = getattr(link.from_socket, "name", "")
            child_stack = group_stack + (node,)
            for gn in node.node_tree.nodes:
                if gn.type == "GROUP_OUTPUT":
                    gsock = gn.inputs.get(out_name)
                    if gsock is not None and gsock.is_linked:
                        sub_name, sub_map = _trace_uv_info(gsock, visited, max_depth - 1, child_stack)
                        if sub_name is not None or sub_map is not None:
                            return sub_name, sub_map
            continue

        for inp in node.inputs:
            if inp.is_linked and inp.type in {"VECTOR", "RGBA"}:
                sub_name, sub_map = _trace_uv_info(inp, visited, max_depth - 1, group_stack)
                if sub_name is not None or sub_map is not None:
                    return sub_name, sub_map
    return uv_name, uv_mapping


def _trace_uv_attr_name(vec_socket, visited=None, max_depth=8, group_stack=()):
    """Returns a hashable (uv_name, uv_mapping) spec tuple or None."""
    uv_name, uv_mapping = _trace_uv_info(vec_socket, visited, max_depth, group_stack)
    if uv_name is None and uv_mapping is None:
        return None
    return (uv_name, uv_mapping)


def _select_color_inputs(node):
    """Returns ordered candidate inputs to traverse for color tracing, skipping scalar Factor/Mask inputs."""
    ntype = node.type
    if ntype in {"MIX", "MIX_RGB"}:
        # Never traverse Factor/Fac (index 0) as a color source; only inspect RGBA color sockets
        rgba_ins = [inp for inp in node.inputs if inp.type == "RGBA"]
        if rgba_ins:
            return rgba_ins
        return [inp for inp in node.inputs if inp.name not in {"Factor", "Fac"}]
    if ntype in {"HUE_SAT", "BRIGHTCONTRAST", "GAMMA", "RGBCURVE", "INVERT"}:
        col_in = node.inputs.get("Color")
        return [col_in] if col_in is not None else []
    if ntype == "VALTORGB":
        fac_in = node.inputs.get("Fac")
        return [fac_in] if fac_in is not None else []
    if ntype == "REROUTE":
        return list(node.inputs)
    # Default: prefer RGBA / SHADER / VECTOR inputs before scalar FLOAT inputs
    rgba = [inp for inp in node.inputs if inp.type in {"RGBA", "SHADER"}]
    others = [
        inp
        for inp in node.inputs
        if inp.type not in {"RGBA", "SHADER"} and inp.name.lower() not in {"fac", "factor", "alpha", "mask"}
    ]
    return rgba + others


def _merge_source_info(dst, sub):
    if dst["image"] is None and sub["image"] is not None:
        dst["image"] = sub["image"]
        dst["uv_attr"] = sub["uv_attr"]
    if dst["vcolor_attr"] is None and sub["vcolor_attr"] is not None:
        dst["vcolor_attr"] = sub["vcolor_attr"]
    if sub["use_obj_color"]:
        dst["use_obj_color"] = True
    if dst["fallback_rgb"] is None and sub["fallback_rgb"] is not None:
        dst["fallback_rgb"] = sub["fallback_rgb"]


def _trace_socket_sources(socket, visited=None, max_depth=32, group_stack=None):
    """Recursively traces a shader socket upstream (including entering and exiting ShaderNodeGroups).
    Returns dict with keys: image, uv_attr, vcolor_attr, use_obj_color, fallback_rgb.
    """
    info = {
        "image": None,
        "uv_attr": None,
        "vcolor_attr": None,
        "use_obj_color": False,
        "fallback_rgb": None,
    }
    if socket is None or not socket.is_linked or max_depth <= 0:
        return info
    if visited is None:
        visited = set()
    if group_stack is None:
        group_stack = ()

    for link in socket.links:
        node = link.from_node
        if node is None:
            continue
        key = (node.as_pointer(), getattr(link.from_socket, "name", ""), len(group_stack))
        if key in visited:
            continue
        visited.add(key)

        if node.type == "TEX_IMAGE" and node.image is not None:
            info["image"] = node.image
            info["uv_attr"] = _trace_uv_attr_name(node.inputs.get("Vector"), None, 8, group_stack)
            return info

        if node.type == "VERTEX_COLOR":
            info["vcolor_attr"] = getattr(node, "layer_name", "") or "__ACTIVE__"
            return info

        if node.type == "ATTRIBUTE":
            attr_name = getattr(node, "attribute_name", "")
            if attr_name:
                info["vcolor_attr"] = attr_name
                return info

        if node.type == "OBJECT_INFO" and getattr(link.from_socket, "name", "") == "Color":
            info["use_obj_color"] = True
            return info

        if node.type == "GROUP_INPUT" and len(group_stack) > 0:
            outer_group = group_stack[-1]
            parent_stack = group_stack[:-1]
            in_name = getattr(link.from_socket, "name", "")
            outer_sock = outer_group.inputs.get(in_name)
            if outer_sock is not None:
                if outer_sock.is_linked:
                    sub = _trace_socket_sources(outer_sock, visited, max_depth - 1, parent_stack)
                    _merge_source_info(info, sub)
                    if info["image"] is not None:
                        return info
                elif outer_sock.type == "RGBA" and info["fallback_rgb"] is None:
                    c = outer_sock.default_value
                    info["fallback_rgb"] = (float(c[0]), float(c[1]), float(c[2]))
            continue

        if node.type == "RGB":
            c = node.outputs[0].default_value
            info["fallback_rgb"] = (float(c[0]), float(c[1]), float(c[2]))

        if node.type == "VALTORGB" and hasattr(node, "color_ramp"):
            elems = node.color_ramp.elements
            if len(elems) > 0:
                mid = elems[len(elems) // 2].color
                info["fallback_rgb"] = (float(mid[0]), float(mid[1]), float(mid[2]))

        if node.type == "GROUP" and node.node_tree is not None:
            out_name = link.from_socket.name
            child_stack = group_stack + (node,)
            for gn in node.node_tree.nodes:
                if gn.type == "GROUP_OUTPUT":
                    gsock = gn.inputs.get(out_name)
                    if gsock is not None and gsock.is_linked:
                        sub = _trace_socket_sources(gsock, visited, max_depth - 1, child_stack)
                        _merge_source_info(info, sub)
                        if info["image"] is not None:
                            return info
            # Prioritize RGBA inputs of the outer group node before other inputs
            ordered_group_ins = sorted(
                node.inputs,
                key=lambda s: (
                    0 if s.type == "RGBA" else 1,
                    0 if any(k in s.name.lower() for k in ("color", "albedo", "base", "diff", "tex")) else 1,
                ),
            )
            for inp in ordered_group_ins:
                lname = inp.name.lower()
                if any(bad in lname for bad in ("normal", "rough", "metal", "bump", "alpha", "mask", "factor", "fac")):
                    continue
                if inp.is_linked:
                    sub = _trace_socket_sources(inp, visited, max_depth - 1, group_stack)
                    _merge_source_info(info, sub)
                    if info["image"] is not None:
                        return info
                elif inp.type == "RGBA" and info["fallback_rgb"] is None:
                    c = inp.default_value
                    info["fallback_rgb"] = (float(c[0]), float(c[1]), float(c[2]))
            continue

        for inp in _select_color_inputs(node):
            if inp.is_linked:
                sub = _trace_socket_sources(inp, visited, max_depth - 1, group_stack)
                _merge_source_info(info, sub)
                if info["image"] is not None:
                    return info
            elif inp.type == "RGBA" and node.type in {"MIX", "MIX_RGB"} and info["fallback_rgb"] is None:
                c = inp.default_value
                info["fallback_rgb"] = (float(c[0]), float(c[1]), float(c[2]))

    return info


def _find_upstream_image(socket, visited=None, max_depth=12, group_stack=None):
    return _trace_socket_sources(socket, visited, max_depth, group_stack)["image"]


def _scan_node_tree_fallback_image(node_tree, visited=None, depth=0):
    """Fallback scan across a material node tree (and up to 2 group levels) for the best color TEX_IMAGE."""
    if node_tree is None or depth > 2:
        return None, None
    if visited is None:
        visited = set()
    ptr = node_tree.as_pointer()
    if ptr in visited:
        return None, None
    visited.add(ptr)

    best_score = -999
    best_img = None
    best_uv = None

    for n in node_tree.nodes:
        if n.type == "TEX_IMAGE" and n.image is not None:
            img = n.image
            cs = getattr(getattr(img, "colorspace_settings", None), "name", "sRGB")
            lname = (img.name + " " + (n.label or "") + " " + (n.name or "")).lower()
            score = 0
            if cs in {"sRGB", "sRGB - Texture", "Filmic sRGB"}:
                score += 20
            elif cs in {"Non-Color", "Raw"}:
                score -= 25
            if any(k in lname for k in _ALBEDO_IMG_KEYWORDS):
                score += 15
            if any(k in lname for k in _NON_ALBEDO_IMG_KEYWORDS):
                score -= 30
            # Check if Color output is actually linked downstream
            col_out = n.outputs.get("Color")
            if col_out is not None and col_out.is_linked:
                score += 10
            if score > best_score:
                best_score = score
                best_img = img
                best_uv = _trace_uv_attr_name(n.inputs.get("Vector"), None, 6, ())
        elif n.type == "GROUP" and n.node_tree is not None:
            sub_img, sub_uv = _scan_node_tree_fallback_image(n.node_tree, visited, depth + 1)
            if sub_img is not None and best_img is None:
                best_img, best_uv = sub_img, sub_uv
                best_score = 5

    if best_img is not None and best_score >= -5:
        return best_img, best_uv
    return None, None


def _is_pbr_surface_group(node) -> bool:
    """Returns True if a ShaderNodeGroup exposes PBR surface inputs (e.g. Base Color / Albedo)
    or implements an EEVEE NPR ShaderToRGB->Emission pipeline internally."""
    if node.type != "GROUP" or node.node_tree is None:
        return False
    pbr_color_names = {"base color", "albedo", "diffuse color", "basecolor"}
    has_pbr_color = any(inp.name.lower() in pbr_color_names for inp in node.inputs)
    if has_pbr_color:
        return True
    has_shader_to_rgb = any(n.type == "SHADERTORGB" for n in node.node_tree.nodes)
    if has_shader_to_rgb and any(inp.type == "RGBA" for inp in node.inputs):
        return True
    return False


def _find_primary_shader_node(node_tree, visited=None, max_depth=16, group_stack=()):
    """Walks backward from Material Output -> Surface through Mix/Add/Group/ShaderToRGB nodes.
    Returns (shader_node, group_stack, alpha_mask_image).
    """
    if node_tree is None or max_depth <= 0:
        return None, (), None
    if visited is None:
        visited = set()

    def walk_socket(sock, depth, gstack):
        if sock is None or not sock.is_linked or depth <= 0:
            return None, (), None
        for link in sock.links:
            node = link.from_node
            if node is None or node.as_pointer() in visited:
                continue
            visited.add(node.as_pointer())
            if node.type in _BSDF_TYPES:
                return node, gstack, None
            if node.type == "GROUP" and node.node_tree is not None:
                if _is_pbr_surface_group(node):
                    return node, gstack, None
                res, rgstack, ralpha = _find_primary_shader_node(
                    node.node_tree, visited, depth - 1, gstack + (node,)
                )
                if res is not None:
                    return res, rgstack, ralpha
            if node.type == "MIX_SHADER":
                has_transp = False
                for inp in node.inputs:
                    if inp.type == "SHADER" and inp.is_linked:
                        if inp.links[0].from_node.type == "BSDF_TRANSPARENT":
                            has_transp = True
                alpha_img = None
                if has_transp:
                    fac_in = node.inputs.get("Fac") or (node.inputs[0] if len(node.inputs) > 0 else None)
                    alpha_img = _find_upstream_image(fac_in, None, 8, gstack)
                for inp in node.inputs:
                    if inp.is_linked and inp.type == "SHADER":
                        res, rgstack, ralpha = walk_socket(inp, depth - 1, gstack)
                        if res is not None:
                            return res, rgstack, ralpha or alpha_img
            if node.type == "ADD_SHADER":
                for inp in node.inputs:
                    if inp.is_linked and inp.type == "SHADER":
                        res, rgstack, ralpha = walk_socket(inp, depth - 1, gstack)
                        if res is not None:
                            return res, rgstack, ralpha
            for inp in node.inputs:
                if inp.is_linked:
                    res, rgstack, ralpha = walk_socket(inp, depth - 1, gstack)
                    if res is not None:
                        return res, rgstack, ralpha
        return None, (), None

    outputs = [n for n in node_tree.nodes if n.type in {"OUTPUT_MATERIAL", "GROUP_OUTPUT"}]
    outputs.sort(key=lambda n: 0 if getattr(n, "is_active_output", False) else 1)
    for n in outputs:
        surf = n.inputs.get("Surface") or (n.inputs[0] if len(n.inputs) > 0 else None)
        found, fgstack, falpha = walk_socket(surf, max_depth, group_stack)
        if found is not None:
            return found, fgstack, falpha

    for n in node_tree.nodes:
        if n.type in _BSDF_TYPES:
            return n, group_stack, None
    return None, (), None


def _find_normal_strength(normal_socket) -> float:
    if normal_socket is None or not normal_socket.is_linked:
        return 1.0
    node = normal_socket.links[0].from_node
    if node is not None and node.type == "NORMAL_MAP":
        st = node.inputs.get("Strength")
        if st is not None:
            return float(st.default_value)
    return 1.0


def _ensure_image_loaded(img):
    """Forces Blender to decode packed or lazy-loaded external/UDIM images into img.pixels."""
    if img is None:
        return None
    w, h = img.size[0], img.size[1]
    if w > 0 and h > 0:
        return img
    # Accessing len(img.pixels) decodes packed files and lazy disk images cleanly
    try:
        if len(img.pixels) > 0 and img.size[0] > 0 and img.size[1] > 0:
            return img
    except Exception:
        pass
    # Only reload from disk if not packed
    if getattr(img, "packed_file", None) is None:
        try:
            img.reload()
            if img.size[0] > 0 and img.size[1] > 0:
                return img
        except Exception:
            pass
    # UDIM tiled image fallback: try tile 1001 if present on disk
    if getattr(img, "source", "") == "TILED" and getattr(img, "filepath", ""):
        try:
            abs_fp = bpy.path.abspath(img.filepath)
            tile_fp = abs_fp.replace("<UDIM>", "1001")
            if tile_fp != abs_fp and os.path.exists(tile_fp):
                tile_img = bpy.data.images.load(tile_fp, check_existing=True)
                if tile_img.size[0] > 0 and tile_img.size[1] > 0:
                    return tile_img
        except Exception:
            pass
    return None


def _extract_image_rgba8(img, is_color: bool = True):
    """Extracts a Blender Image to compact (w, h, uint8 RGBA) array via vectorized NumPy."""
    img = _ensure_image_loaded(img)
    if img is None:
        return None
    w, h = img.size[0], img.size[1]
    if w <= 0 or h <= 0:
        return None
    try:
        pix_len = w * h * 4
        if len(img.pixels) != pix_len:
            return None
        buf = np.empty(pix_len, dtype=np.float32)
        img.pixels.foreach_get(buf)
        arr = buf.reshape((h, w, 4))
        if w > 1024 or h > 1024:
            sx = max(1, w // 1024)
            sy = max(1, h // 1024)
            arr = arr[::sy, ::sx, :]
            h, w = arr.shape[0], arr.shape[1]
        # Float/EXR color textures in linear colorspace need linear->sRGB before Rgba8UnormSrgb upload
        cs = getattr(getattr(img, "colorspace_settings", None), "name", "sRGB")
        if is_color and getattr(img, "is_float", False) and cs in {"Linear", "Linear Rec.709", "Raw", "Non-Color"}:
            rgb = np.clip(arr[:, :, :3], 0.0, 1.0)
            srgb = np.where(rgb <= 0.0031308, rgb * 12.92, 1.055 * np.power(rgb, 1.0 / 2.4) - 0.055)
            arr = np.concatenate([srgb, np.clip(arr[:, :, 3:4], 0.0, 1.0)], axis=2)
        rgba8 = np.clip(arr * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
        return w, h, rgba8
    except Exception:
        return None


def _extract_image_rgba32f(img):
    """Extracts an HDRI Environment Image to (w, h, float32 RGBA)."""
    img = _ensure_image_loaded(img)
    if img is None:
        return None
    w, h = img.size[0], img.size[1]
    if w <= 0 or h <= 0:
        return None
    try:
        buf = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(buf)
        arr = buf.reshape((h, w, 4))
        if w > 1024 or h > 512:
            sx = max(1, w // 1024)
            sy = max(1, h // 512)
            arr = arr[::sy, ::sx, :]
            h, w = arr.shape[0], arr.shape[1]
        return w, h, np.ascontiguousarray(arr, dtype=np.float32)
    except Exception:
        return None


class _MaterialRegistry:
    def __init__(self, engine_handle):
        self.eng = engine_handle
        self.color_tex_cache = {}
        self.data_tex_cache = {}
        self.mat_cache = {}
        self.compiled_graphs = []
        self.diag_textured = 0
        self.diag_vcolor = 0
        self.diag_solid = 0
        self.diag_failed_imgs = []

    def _upload_color_tex(self, img) -> int:
        if img is None:
            return -1
        key = img.as_pointer()
        if key in self.color_tex_cache:
            return self.color_tex_cache[key]
        extracted = _extract_image_rgba8(img, is_color=True)
        if extracted is None:
            self.color_tex_cache[key] = -1
            if len(self.diag_failed_imgs) < 8:
                self.diag_failed_imgs.append(
                    f"{img.name}(size={img.size[0]}x{img.size[1]},src={img.source},packed={img.packed_file is not None})"
                )
            return -1
        w, h, rgba8 = extracted
        idx = self.eng.push_color_texture(w, h, rgba8)
        self.color_tex_cache[key] = idx
        return idx

    def _upload_data_tex(self, img) -> int:
        if img is None:
            return -1
        key = img.as_pointer()
        if key in self.data_tex_cache:
            return self.data_tex_cache[key]
        extracted = _extract_image_rgba8(img, is_color=False)
        if extracted is None:
            self.data_tex_cache[key] = -1
            return -1
        w, h, rgba8 = extracted
        idx = self.eng.push_data_texture(w, h, rgba8)
        self.data_tex_cache[key] = idx
        return idx

    def _apply_albedo_source(self, desc, src, default_rgba=None):
        vcolor_attr_name = None
        uv_attr_name = None
        if src["image"] is not None:
            tex_idx = self._upload_color_tex(src["image"])
            if tex_idx >= 0:
                desc.albedo_tex = tex_idx
                desc.base_color = (ctypes.c_float * 3)(1.0, 1.0, 1.0)
                uv_attr_name = src["uv_attr"]
                return vcolor_attr_name, uv_attr_name
        if src["vcolor_attr"] is not None:
            desc.use_vcolor = 1
            vcolor_attr_name = src["vcolor_attr"]
            desc.base_color = (ctypes.c_float * 3)(1.0, 1.0, 1.0)
            return vcolor_attr_name, uv_attr_name
        if src["use_obj_color"]:
            desc.use_obj_color = 1
            desc.base_color = (ctypes.c_float * 3)(1.0, 1.0, 1.0)
            return vcolor_attr_name, uv_attr_name
        if src["fallback_rgb"] is not None:
            desc.base_color = (ctypes.c_float * 3)(*src["fallback_rgb"])
            return vcolor_attr_name, uv_attr_name
        if default_rgba is not None:
            desc.base_color = (ctypes.c_float * 3)(
                float(default_rgba[0]), float(default_rgba[1]), float(default_rgba[2])
            )
        return vcolor_attr_name, uv_attr_name

    def get_or_register(self, mat):
        """Registers a Blender material and returns (mat_id, vcolor_attr_name, uv_attr_name)."""
        key = mat.as_pointer() if mat is not None else 0
        if key in self.mat_cache:
            return self.mat_cache[key]

        desc = NarcMaterialDesc()
        desc.base_color = (ctypes.c_float * 3)(0.72, 0.72, 0.72)
        desc.alpha = 1.0
        desc.emission = (ctypes.c_float * 3)(0.0, 0.0, 0.0)
        desc.sss_weight = 0.0
        desc.roughness = 0.45
        desc.metallic = 0.0
        desc.normal_strength = 1.0
        desc.alpha_cutoff = 0.0
        desc.albedo_tex = -1
        desc.normal_tex = -1
        desc.roughness_tex = -1
        desc.metallic_tex = -1
        desc.emission_tex = -1
        desc.alpha_tex = -1
        desc.use_vcolor = 0
        desc.use_obj_color = 0

        vcolor_attr_name = None
        uv_attr_name = None

        if mat is not None and mat.use_nodes and mat.node_tree is not None:
            shader, gstack, mix_alpha_img = _find_primary_shader_node(mat.node_tree)

            if mix_alpha_img is not None:
                desc.alpha_tex = self._upload_data_tex(mix_alpha_img)
                if desc.alpha_tex >= 0:
                    desc.alpha_cutoff = 0.35

            if shader is not None and shader.type in {"BSDF_PRINCIPLED", "GROUP"}:
                bc_in = (
                    shader.inputs.get("Base Color")
                    or shader.inputs.get("Albedo")
                    or shader.inputs.get("Diffuse Color")
                    or shader.inputs.get("Color")
                )
                if bc_in is not None:
                    src = _trace_socket_sources(bc_in, group_stack=gstack)
                    vcolor_attr_name, uv_attr_name = self._apply_albedo_source(
                        desc, src, bc_in.default_value if bc_in.type == "RGBA" else None
                    )

                rg_in = shader.inputs.get("Roughness")
                if rg_in is not None:
                    desc.roughness = float(rg_in.default_value)
                    img = _find_upstream_image(rg_in, group_stack=gstack)
                    if img is not None:
                        desc.roughness_tex = self._upload_data_tex(img)

                mt_in = shader.inputs.get("Metallic")
                if mt_in is None and shader.type == "GROUP":
                    for sib in mat.node_tree.nodes:
                        if sib.type == "BSDF_PRINCIPLED":
                            mt_in = sib.inputs.get("Metallic")
                            break
                if mt_in is not None:
                    desc.metallic = float(mt_in.default_value)
                    img = _find_upstream_image(mt_in, group_stack=gstack)
                    if img is not None:
                        desc.metallic_tex = self._upload_data_tex(img)

                nm_in = shader.inputs.get("Normal")
                if nm_in is not None and nm_in.is_linked:
                    img = _find_upstream_image(nm_in, group_stack=gstack)
                    if img is not None:
                        desc.normal_tex = self._upload_data_tex(img)
                        desc.normal_strength = _find_normal_strength(nm_in)

                al_in = shader.inputs.get("Alpha")
                if al_in is not None:
                    desc.alpha = float(al_in.default_value)
                    img = _find_upstream_image(al_in, group_stack=gstack)
                    if img is not None:
                        desc.alpha_tex = self._upload_data_tex(img)
                        desc.alpha_cutoff = 0.35
                    elif desc.alpha < 0.99:
                        desc.alpha_cutoff = 0.35

                sss_in = shader.inputs.get("Subsurface Weight") or shader.inputs.get("Subsurface")
                if sss_in is not None:
                    desc.sss_weight = float(sss_in.default_value)

                em_col = shader.inputs.get("Emission Color") or shader.inputs.get("Emission")
                em_str = shader.inputs.get("Emission Strength")
                st = float(em_str.default_value) if em_str is not None else 0.0
                if em_col is not None and st > 0.0:
                    img = _find_upstream_image(em_col, group_stack=gstack)
                    if img is not None:
                        desc.emission_tex = self._upload_color_tex(img)
                        desc.emission = (ctypes.c_float * 3)(st, st, st)
                    else:
                        ec = em_col.default_value
                        desc.emission = (ctypes.c_float * 3)(
                            float(ec[0]) * st, float(ec[1]) * st, float(ec[2]) * st
                        )
            elif shader is not None and shader.type in {
                "BSDF_DIFFUSE",
                "BSDF_TOON",
                "BSDF_GLOSSY",
                "BSDF_TRANSLUCENT",
                "BSDF_SHEEN",
                "BSDF_VELVET",
                "SUBSURFACE_SCATTERING",
            }:
                c_in = shader.inputs.get("Color")
                if c_in is not None:
                    src = _trace_socket_sources(c_in, group_stack=gstack)
                    vcolor_attr_name, uv_attr_name = self._apply_albedo_source(
                        desc, src, c_in.default_value
                    )
                rg_in = shader.inputs.get("Roughness")
                if rg_in is not None:
                    desc.roughness = float(rg_in.default_value)
                if shader.type == "BSDF_GLOSSY":
                    desc.metallic = 0.85
            elif shader is not None and shader.type == "EMISSION":
                c_in = shader.inputs.get("Color")
                st_in = shader.inputs.get("Strength")
                st = float(st_in.default_value) if st_in is not None else 1.0
                if c_in is not None:
                    src = _trace_socket_sources(c_in, group_stack=gstack)
                    if src["image"] is not None:
                        tex_idx = self._upload_color_tex(src["image"])
                        if tex_idx >= 0:
                            desc.emission_tex = tex_idx
                            desc.emission = (ctypes.c_float * 3)(st, st, st)
                            uv_attr_name = src["uv_attr"]
                    elif src["vcolor_attr"] is not None:
                        desc.use_vcolor = 1
                        vcolor_attr_name = src["vcolor_attr"]
                        desc.base_color = (ctypes.c_float * 3)(1.0, 1.0, 1.0)
                    else:
                        c = c_in.default_value
                        desc.base_color = (ctypes.c_float * 3)(0.05, 0.05, 0.05)
                        desc.emission = (ctypes.c_float * 3)(
                            float(c[0]) * st, float(c[1]) * st, float(c[2]) * st
                        )
            else:
                # No BSDF found (e.g. Color/Image/ColorRamp plugged directly into Material Output -> Surface)
                for n in mat.node_tree.nodes:
                    if n.type == "OUTPUT_MATERIAL":
                        surf = n.inputs.get("Surface")
                        if surf is not None and surf.is_linked:
                            src = _trace_socket_sources(surf)
                            vcolor_attr_name, uv_attr_name = self._apply_albedo_source(desc, src, None)
                            break

            # Final smart fallback: if custom/NPR node graph still yielded no image/vcolor/objcolor,
            # look for a color TEX_IMAGE anywhere in the material's node tree or sub-groups.
            if (
                desc.albedo_tex < 0
                and desc.emission_tex < 0
                and desc.use_vcolor == 0
                and desc.use_obj_color == 0
            ):
                fb_img, fb_uv = _scan_node_tree_fallback_image(mat.node_tree)
                if fb_img is not None:
                    tex_idx = self._upload_color_tex(fb_img)
                    if tex_idx >= 0:
                        desc.albedo_tex = tex_idx
                        desc.base_color = (ctypes.c_float * 3)(1.0, 1.0, 1.0)
                        desc.emission = (ctypes.c_float * 3)(0.0, 0.0, 0.0)
                        uv_attr_name = fb_uv
        elif mat is not None:
            dc = getattr(mat, "diffuse_color", (0.72, 0.72, 0.72, 1.0))
            desc.base_color = (ctypes.c_float * 3)(float(dc[0]), float(dc[1]), float(dc[2]))
            desc.roughness = float(getattr(mat, "roughness", 0.45))
            desc.metallic = float(getattr(mat, "metallic", 0.0))

        if desc.albedo_tex >= 0 or desc.emission_tex >= 0:
            self.diag_textured += 1
        elif desc.use_vcolor or desc.use_obj_color:
            self.diag_vcolor += 1
        else:
            self.diag_solid += 1

        mat_id = self.eng.push_material(desc)
        if mat is not None:
            baked_uv_map = uv_attr_name[1] if isinstance(uv_attr_name, tuple) else None
            graph_ir = serialize_material_graph(mat, mat_id, self, baked_uv_mapping=baked_uv_map)
            if graph_ir is not None:
                self.compiled_graphs.append(graph_ir)
        self.mat_cache[key] = (mat_id, vcolor_attr_name, uv_attr_name)
        return mat_id, vcolor_attr_name, uv_attr_name


def extract_world_sky(scene):
    """Returns (horizon_rgb, zenith_rgb, strength, env_image_or_none)."""
    horizon = (0.14, 0.16, 0.22)
    zenith = (0.28, 0.36, 0.52)
    strength = 0.65
    env_img = None

    world = scene.world
    if world is None:
        return horizon, zenith, strength, None

    if world.use_nodes and world.node_tree is not None:
        for node in world.node_tree.nodes:
            if node.type == "TEX_ENVIRONMENT" and node.image is not None:
                env_img = node.image
        for node in world.node_tree.nodes:
            if node.type == "BACKGROUND":
                col_in = node.inputs["Color"]
                st = float(node.inputs["Strength"].default_value)
                # If Background.Color is driven by a procedural Sky Group (e.g. CYM_Sky_Group),
                # extract its Horizon / Zenith RGB nodes and Strength value instead of flat gray default.
                if col_in.is_linked:
                    src_node = col_in.links[0].from_node
                    if src_node is not None and src_node.type == "GROUP" and src_node.node_tree is not None:
                        g_hor = None
                        g_zen = None
                        g_str = None
                        for gn in src_node.node_tree.nodes:
                            lname = (gn.name + " " + (gn.label or "")).lower()
                            if gn.type == "RGB" and len(gn.outputs) > 0:
                                c = gn.outputs[0].default_value
                                rgb = (float(c[0]), float(c[1]), float(c[2]))
                                if "horizon" in lname:
                                    g_hor = rgb
                                elif "zenith" in lname:
                                    g_zen = rgb
                            elif gn.type == "VALUE" and "strength" in lname and len(gn.outputs) > 0:
                                g_str = float(gn.outputs[0].default_value)
                        if g_hor is not None or g_zen is not None:
                            hor = g_hor or g_zen
                            zen = g_zen or g_hor
                            eff_st = max(st * (g_str if g_str is not None else 1.0), 0.0)
                            return hor, zen, eff_st, env_img

                col = col_in.default_value
                r, g, b = float(col[0]), float(col[1]), float(col[2])
                horizon = (r * 0.85, g * 0.88, b * 0.92)
                zenith = (min(r * 1.15 + 0.03, 1.5), min(g * 1.18 + 0.04, 1.5), min(b * 1.25 + 0.06, 1.5))
                return horizon, zenith, max(st, 0.0), env_img

    c = getattr(world, "color", (0.12, 0.14, 0.18))
    return (float(c[0]), float(c[1]), float(c[2])), (float(c[0]) * 1.2, float(c[1]) * 1.25, float(c[2]) * 1.35), 0.8, env_img


def sync_lights(engine_handle, depsgraph):
    """Uploads all visible Blender lights to the GPU dynamic light buffer."""
    engine_handle.clear_lights()
    for inst in depsgraph.object_instances:
        obj = inst.object
        if obj.type != "LIGHT":
            continue
        ldata = obj.data
        if ldata is None:
            continue

        mat = inst.matrix_world
        pos = mat.translation
        direction = (mat.to_3x3() @ Vector((0.0, 0.0, -1.0))).normalized()
        col = ldata.color
        energy = float(ldata.energy)

        ltype = ldata.type
        if ltype == "SUN":
            kind = 1
            power = energy
            radius = float(getattr(ldata, "angle", 0.05)) * 10.0
            cos_out, cos_in = 0.0, 1.0
        elif ltype == "SPOT":
            kind = 3
            power = energy
            radius = float(getattr(ldata, "shadow_soft_size", 0.25))
            half_angle = float(getattr(ldata, "spot_size", math.radians(45.0))) * 0.5
            blend = float(getattr(ldata, "spot_blend", 0.15))
            cos_out = math.cos(half_angle)
            cos_in = math.cos(half_angle * max(0.0, 1.0 - blend))
        elif ltype == "AREA":
            kind = 2
            power = energy
            radius = float(getattr(ldata, "size", 1.0)) * 0.5
            cos_out, cos_in = 0.0, 1.0
        else:
            kind = 0
            power = energy
            radius = float(getattr(ldata, "shadow_soft_size", 0.25))
            cos_out, cos_in = 0.0, 1.0

        engine_handle.push_light(
            kind,
            (pos.x, pos.y, pos.z),
            (direction.x, direction.y, direction.z),
            (col.r, col.g, col.b),
            power,
            max(radius, 0.05),
            cos_out,
            cos_in,
        )

    engine_handle.upload_lights()


def _apply_uv_mapping(uv_arr: np.ndarray, uv_mapping):
    """Applies a Blender ShaderNodeMapping 2D UV transform (loc, rot_z, scale, vector_type)."""
    if uv_arr is None or uv_mapping is None:
        return uv_arr
    lx, ly, rz, sx, sy, vtype = uv_mapping
    is_identity = (
        abs(lx) < 1e-6
        and abs(ly) < 1e-6
        and abs(rz) < 1e-6
        and abs(sx - 1.0) < 1e-6
        and abs(sy - 1.0) < 1e-6
    )
    if is_identity:
        return uv_arr
    u = uv_arr[:, 0]
    v = uv_arr[:, 1]
    if vtype == "TEXTURE":
        u = u - lx
        v = v - ly
        if abs(rz) > 1e-6:
            c, s = math.cos(-rz), math.sin(-rz)
            u, v = u * c - v * s, u * s + v * c
        u = u / (sx if abs(sx) > 1e-6 else 1.0)
        v = v / (sy if abs(sy) > 1e-6 else 1.0)
    else:
        u = u * sx
        v = v * sy
        if abs(rz) > 1e-6:
            c, s = math.cos(rz), math.sin(rz)
            u, v = u * c - v * s, u * s + v * c
        if vtype == "POINT":
            u = u + lx
            v = v + ly
    out = np.empty_like(uv_arr)
    out[:, 0] = u
    out[:, 1] = v
    return out


def _extract_uv_attribute(mesh, num_verts: int, num_loops: int, preferred_spec=None):
    """Returns (domain_str, uv_float32_array) from mesh.uv_layers or Geometry Nodes mesh.attributes,
    applying any ShaderNodeMapping transform encoded in preferred_spec.
    """
    preferred_name = None
    uv_mapping = None
    if isinstance(preferred_spec, tuple):
        preferred_name, uv_mapping = preferred_spec
    elif isinstance(preferred_spec, str):
        preferred_name = preferred_spec

    def _read_uv_layer(layer):
        if layer is None or num_loops <= 0:
            return None, None
        try:
            buf = np.empty(num_loops * 2, dtype=np.float32)
            layer.data.foreach_get("uv", buf)
            return "CORNER", buf.reshape((num_loops, 2))
        except Exception:
            return None, None

    def _read_generic_attr(attr):
        if attr is None:
            return None, None
        try:
            n = len(attr.data)
            dtype = getattr(attr, "data_type", "")
            if dtype == "FLOAT2":
                buf = np.empty(n * 2, dtype=np.float32)
                attr.data.foreach_get("vector", buf)
                uv = buf.reshape((n, 2))
            elif dtype == "FLOAT_VECTOR":
                buf = np.empty(n * 3, dtype=np.float32)
                attr.data.foreach_get("vector", buf)
                uv = buf.reshape((n, 3))[:, :2].copy()
            else:
                return None, None
            if attr.domain == "CORNER" and n == num_loops:
                return "CORNER", uv
            if attr.domain == "POINT" and n == num_verts:
                return "POINT", uv
        except Exception:
            return None, None
        return None, None

    uv_layers = getattr(mesh, "uv_layers", None)
    all_attrs = getattr(mesh, "attributes", None)

    def _finish(dom, arr):
        if dom is not None and arr is not None and uv_mapping is not None:
            arr = _apply_uv_mapping(arr, uv_mapping)
        return dom, arr

    # 1. Explicit UVMap / Attribute name referenced by the shader
    if preferred_name:
        if uv_layers is not None:
            dom, arr = _read_uv_layer(uv_layers.get(preferred_name))
            if dom is not None:
                return _finish(dom, arr)
        if all_attrs is not None:
            dom, arr = _read_generic_attr(all_attrs.get(preferred_name))
            if dom is not None:
                return _finish(dom, arr)

    # 2. Active UV layer (or any non-zero UV layer)
    fallback_dom, fallback_arr = None, None
    if uv_layers is not None and len(uv_layers) > 0:
        active = uv_layers.active
        dom, arr = _read_uv_layer(active)
        if dom is not None:
            if np.any(arr):
                return _finish(dom, arr)
            fallback_dom, fallback_arr = dom, arr
        for layer in uv_layers:
            if layer == active:
                continue
            dom, arr = _read_uv_layer(layer)
            if dom is not None and np.any(arr):
                return _finish(dom, arr)

    # 3. Geometry Nodes FLOAT2 attributes (e.g. UVMap, uv_map, SurfaceUV stored via Store Named Attribute)
    if all_attrs is not None and len(all_attrs) > 0:
        candidates = []
        for attr in all_attrs:
            if getattr(attr, "data_type", "") == "FLOAT2" and attr.domain in {"CORNER", "POINT"}:
                prio = 0 if "uv" in attr.name.lower() else 1
                candidates.append((prio, attr))
        candidates.sort(key=lambda item: item[0])
        for _, attr in candidates:
            dom, arr = _read_generic_attr(attr)
            if dom is not None and np.any(arr):
                return _finish(dom, arr)

    return _finish(fallback_dom, fallback_arr)


def _extract_color_attribute(mesh, num_verts: int, num_loops: int, preferred_name=None):
    """Returns (domain_str, rgba_float32_array) from mesh.color_attributes or mesh.attributes."""
    attr = None
    attrs = getattr(mesh, "color_attributes", None)
    if attrs is not None and len(attrs) > 0:
        if preferred_name and preferred_name != "__ACTIVE__":
            attr = attrs.get(preferred_name)
        if attr is None:
            attr = attrs.active_color or attrs[0]

    # Fallback: Geometry Nodes Store Named Attribute (may live in mesh.attributes as FLOAT_COLOR/BYTE_COLOR/FLOAT_VECTOR)
    if attr is None and preferred_name and preferred_name != "__ACTIVE__":
        all_attrs = getattr(mesh, "attributes", None)
        if all_attrs is not None:
            cand = all_attrs.get(preferred_name)
            if cand is not None and cand.data_type in {"FLOAT_COLOR", "BYTE_COLOR", "FLOAT_VECTOR"}:
                attr = cand

    if attr is None:
        return None, None

    try:
        n = len(attr.data)
        dtype = getattr(attr, "data_type", "FLOAT_COLOR")
        if dtype == "FLOAT_VECTOR":
            buf = np.empty(n * 3, dtype=np.float32)
            attr.data.foreach_get("vector", buf)
            rgb = buf.reshape((n, 3))
            rgba = np.ones((n, 4), dtype=np.float32)
            rgba[:, :3] = rgb
        else:
            buf = np.empty(n * 4, dtype=np.float32)
            attr.data.foreach_get("color", buf)
            rgba = buf.reshape((n, 4))

        if attr.domain == "POINT" and n == num_verts:
            return "POINT", rgba
        if attr.domain == "CORNER" and n == num_loops:
            return "CORNER", rgba
        if attr.domain == "FACE" and n == len(mesh.polygons):
            return "FACE", rgba
    except Exception:
        return None, None
    return None, None


def _extract_mesh_slots(mesh, engine_handle, slot_vcol_names=None, slot_uv_names=None):
    """Extracts indexed geometry per material slot with seam-accurate UVs, vertex colors, and normals.
    Returns dict[slot_idx -> mesh_id].
    """
    mesh.calc_loop_triangles()
    num_tris = len(mesh.loop_triangles)
    num_verts = len(mesh.vertices)
    if num_tris == 0 or num_verts == 0:
        return {}

    if slot_vcol_names is None:
        slot_vcol_names = {}
    if slot_uv_names is None:
        slot_uv_names = {}

    v_co = np.empty(num_verts * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", v_co)
    v_co = v_co.reshape((num_verts, 3))

    v_nrm = np.empty(num_verts * 3, dtype=np.float32)
    mesh.vertices.foreach_get("normal", v_nrm)
    v_nrm = v_nrm.reshape((num_verts, 3))

    tri_verts = np.empty(num_tris * 3, dtype=np.uint32)
    mesh.loop_triangles.foreach_get("vertices", tri_verts)
    tri_verts = tri_verts.reshape((num_tris, 3))

    mat_indices = np.empty(num_tris, dtype=np.int32)
    mesh.loop_triangles.foreach_get("material_index", mat_indices)

    num_loops = len(mesh.loops)
    uv_cache = {}
    col_cache = {}

    def get_uv_for_slot(s_idx: int):
        pref = slot_uv_names.get(int(s_idx))
        if pref not in uv_cache:
            uv_cache[pref] = _extract_uv_attribute(mesh, num_verts, num_loops, pref)
        return uv_cache[pref]

    def get_col_for_slot(s_idx: int):
        pref = slot_vcol_names.get(int(s_idx))
        if pref not in col_cache:
            col_cache[pref] = _extract_color_attribute(mesh, num_verts, num_loops, pref)
        return col_cache[pref]

    slot_to_mesh_id = {}
    unique_slots = np.unique(mat_indices)

    # For massive sculpted meshes (> 300k tris), stay strictly vertex-indexed (5x less memory)
    if num_tris > 300_000:
        loop_verts = None
        poly_idx_hi = None

        def ensure_loop_verts():
            nonlocal loop_verts
            if loop_verts is None and num_loops > 0:
                loop_verts = np.empty(num_loops, dtype=np.uint32)
                mesh.loops.foreach_get("vertex_index", loop_verts)
            return loop_verts

        for slot_idx in unique_slots:
            s_int = int(slot_idx)
            mask = mat_indices == slot_idx
            slot_tris = tri_verts[mask]
            if slot_tris.size == 0:
                continue

            uv_dom, uv_data = get_uv_for_slot(s_int)
            col_dom, col_data = get_col_for_slot(s_int)

            v_uv = np.zeros((num_verts, 2), dtype=np.float32)
            if uv_dom == "POINT":
                v_uv = uv_data
            elif uv_dom == "CORNER":
                lv = ensure_loop_verts()
                if lv is not None:
                    v_uv[lv] = uv_data

            v_col = None
            if col_dom == "POINT":
                v_col = col_data
            elif col_dom == "CORNER":
                lv = ensure_loop_verts()
                if lv is not None:
                    v_col = np.ones((num_verts, 4), dtype=np.float32)
                    v_col[lv] = col_data
            elif col_dom == "FACE":
                if poly_idx_hi is None:
                    poly_idx_hi = np.empty(num_tris, dtype=np.int32)
                    mesh.loop_triangles.foreach_get("polygon_index", poly_idx_hi)
                v_col = np.ones((num_verts, 4), dtype=np.float32)
                tri_fc = col_data[np.clip(poly_idx_hi, 0, len(col_data) - 1)]
                v_col[tri_verts[:, 0]] = tri_fc
                v_col[tri_verts[:, 1]] = tri_fc
                v_col[tri_verts[:, 2]] = tri_fc

            used_verts, inv_idx = np.unique(slot_tris.ravel(), return_inverse=True)
            sub_pos = v_co[used_verts]
            sub_nrm = v_nrm[used_verts]
            sub_uv = v_uv[used_verts]
            sub_col = v_col[used_verts].ravel() if v_col is not None else None
            mid = engine_handle.push_mesh_data(
                sub_pos.ravel(), sub_nrm.ravel(), sub_uv.ravel(), inv_idx.astype(np.uint32), sub_col
            )
            if mid >= 0:
                slot_to_mesh_id[s_int] = mid
        return slot_to_mesh_id

    # For standard meshes (<= 300k tris): exact per-loop UV seams + vertex colors + smooth/flat normals
    tri_loops = np.empty(num_tris * 3, dtype=np.uint32)
    mesh.loop_triangles.foreach_get("loops", tri_loops)
    tri_loops = tri_loops.reshape((num_tris, 3))

    poly_indices = np.empty(num_tris, dtype=np.int32)
    mesh.loop_triangles.foreach_get("polygon_index", poly_indices)
    num_polys = len(mesh.polygons)
    if num_polys > 0:
        poly_smooth = np.empty(num_polys, dtype=bool)
        mesh.polygons.foreach_get("use_smooth", poly_smooth)
        tri_smooth = poly_smooth[np.clip(poly_indices, 0, num_polys - 1)]
    else:
        tri_smooth = np.ones(num_tris, dtype=bool)

    for slot_idx in unique_slots:
        s_int = int(slot_idx)
        mask = mat_indices == slot_idx
        t_v = tri_verts[mask]
        t_l = tri_loops[mask]
        t_sm = tri_smooth[mask]
        n_t = t_v.shape[0]
        if n_t == 0:
            continue

        pos = v_co[t_v]
        nrm = v_nrm[t_v]

        uv_dom, uv_data = get_uv_for_slot(s_int)
        if uv_dom == "CORNER":
            uv = uv_data[t_l]
        elif uv_dom == "POINT":
            uv = uv_data[t_v]
        else:
            uv = np.zeros((n_t, 3, 2), dtype=np.float32)

        col_dom, col_data = get_col_for_slot(s_int)
        if col_dom == "POINT":
            col = col_data[t_v].ravel()
        elif col_dom == "CORNER":
            col = col_data[t_l].ravel()
        elif col_dom == "FACE":
            t_p = np.clip(poly_indices[mask], 0, len(col_data) - 1)
            col = np.repeat(col_data[t_p][:, np.newaxis, :], 3, axis=1).ravel()
        else:
            col = None

        if not np.all(t_sm):
            e1 = pos[:, 1, :] - pos[:, 0, :]
            e2 = pos[:, 2, :] - pos[:, 0, :]
            fn = np.cross(e1, e2)
            fn_len = np.linalg.norm(fn, axis=1, keepdims=True)
            fn = np.divide(fn, np.maximum(fn_len, 1e-6))
            flat_mask = ~t_sm
            nrm[flat_mask] = fn[flat_mask, np.newaxis, :]

        idx = np.arange(n_t * 3, dtype=np.uint32)
        mid = engine_handle.push_mesh_data(pos.ravel(), nrm.ravel(), uv.ravel(), idx, col)
        if mid >= 0:
            slot_to_mesh_id[s_int] = mid

    return slot_to_mesh_id


def _resolve_slot_materials(obj, mesh, mat_reg):
    """Resolves materials per slot from evaluated mesh.materials (captures GeoNodes Set Material)
    with fallback to obj.material_slots and obj.active_material.
    Returns (slot_mat_ids, slot_vcol_names, slot_uv_names).
    """
    mesh_mats = list(getattr(mesh, "materials", [])) if mesh is not None else []
    obj_slots = list(getattr(obj, "material_slots", []))
    n_slots = max(len(mesh_mats), len(obj_slots))

    slot_mat_ids = {}
    slot_vcol_names = {}
    slot_uv_names = {}

    for s_idx in range(n_slots):
        mat = None
        if s_idx < len(mesh_mats) and mesh_mats[s_idx] is not None:
            mat = mesh_mats[s_idx]
        elif s_idx < len(obj_slots) and obj_slots[s_idx].material is not None:
            mat = obj_slots[s_idx].material
        mid_val, vcol_name, uv_name = mat_reg.get_or_register(mat)
        slot_mat_ids[s_idx] = mid_val
        if vcol_name:
            slot_vcol_names[s_idx] = vcol_name
        if uv_name:
            slot_uv_names[s_idx] = uv_name

    if n_slots == 0 and getattr(obj, "active_material", None) is not None:
        mid_val, vcol_name, uv_name = mat_reg.get_or_register(obj.active_material)
        slot_mat_ids[0] = mid_val
        if vcol_name:
            slot_vcol_names[0] = vcol_name
        if uv_name:
            slot_uv_names[0] = uv_name

    return slot_mat_ids, slot_vcol_names, slot_uv_names


def sync_geometry_and_bake(engine_handle, depsgraph, scene, bake_spp: int, gi_intensity: float):
    """Synchronizes indexed meshes, GPU instances, image textures, HDRI, lights, and bakes FP16 Cascades."""
    engine_handle.begin_scene()
    mat_reg = _MaterialRegistry(engine_handle)

    # Deduplicate shared mesh data blocks across Blender instances (true GPU instancing)
    mesh_data_cache = {}  # (data_ptr, uv_sig, vcol_sig) -> dict[slot_idx -> mesh_id]
    obj_count = 0

    for inst in depsgraph.object_instances:
        obj = inst.object
        if obj.type not in {"MESH", "CURVE", "SURFACE", "FONT", "META"}:
            continue
        if obj.display_type in {"WIRE", "BOUNDS"}:
            continue

        data_ptr = obj.data.as_pointer() if obj.data is not None else 0
        is_unmodified_mesh = (obj.type == "MESH") and (len(obj.modifiers) == 0) and (data_ptr != 0)

        if is_unmodified_mesh:
            slot_mat_ids, slot_vcol_names, slot_uv_names = _resolve_slot_materials(obj, obj.data, mat_reg)
            cache_key = (
                data_ptr,
                tuple(sorted(slot_uv_names.items())),
                tuple(sorted(slot_vcol_names.items())),
            )
            if cache_key in mesh_data_cache:
                slot_meshes = mesh_data_cache[cache_key]
            else:
                try:
                    mesh = obj.to_mesh(preserve_all_data_layers=True, depsgraph=depsgraph)
                except Exception:
                    continue
                if mesh is None:
                    continue
                try:
                    slot_meshes = _extract_mesh_slots(mesh, engine_handle, slot_vcol_names, slot_uv_names)
                finally:
                    obj.to_mesh_clear()
                mesh_data_cache[cache_key] = slot_meshes
        else:
            # Modified / Geometry Nodes / Curve / Instanced object: evaluate mesh first so
            # mesh.materials captures GeoNodes Set Material and preserve_all_data_layers keeps UVs/attributes.
            try:
                mesh = obj.to_mesh(preserve_all_data_layers=True, depsgraph=depsgraph)
            except Exception:
                continue
            if mesh is None:
                continue
            try:
                slot_mat_ids, slot_vcol_names, slot_uv_names = _resolve_slot_materials(obj, mesh, mat_reg)
                slot_meshes = _extract_mesh_slots(mesh, engine_handle, slot_vcol_names, slot_uv_names)
            finally:
                obj.to_mesh_clear()

        if not slot_meshes:
            continue

        obj_count += 1
        mat_np = np.array(inst.matrix_world, dtype=np.float32)
        model_col_major = np.ascontiguousarray(mat_np.T.reshape(16), dtype=np.float32)
        oc = getattr(obj, "color", (1.0, 1.0, 1.0, 1.0))
        obj_color = (float(oc[0]), float(oc[1]), float(oc[2]))

        for slot_idx, mesh_id in slot_meshes.items():
            if slot_idx in slot_mat_ids:
                mat_id = slot_mat_ids[slot_idx]
            else:
                mat_id, _, _ = mat_reg.get_or_register(None)
            engine_handle.push_mesh_instance(mesh_id, mat_id, model_col_major, obj_color)

    sync_lights(engine_handle, depsgraph)

    sky_h, sky_z, sky_str, env_img = extract_world_sky(scene)
    has_env_img = False
    if env_img is not None:
        hdri = _extract_image_rgba32f(env_img)
        if hdri is not None:
            hw, hh, h_arr = hdri
            engine_handle.set_env_hdri(hw, hh, h_arr)
            has_env_img = True

    if not has_env_img and scene.world is not None:
        world_json = serialize_world_graph(scene.world)
        if world_json:
            engine_handle.set_world_graph(world_json)

    if mat_reg.compiled_graphs:
        engine_handle.set_material_graphs(json.dumps({"materials": mat_reg.compiled_graphs}))
    else:
        engine_handle.set_material_graphs("")

    engine_handle.commit_scene_and_bake(sky_h, sky_z, sky_str, gi_intensity, bake_spp)

    color_tex_n = sum(1 for v in mat_reg.color_tex_cache.values() if v >= 0)
    data_tex_n = sum(1 for v in mat_reg.data_tex_cache.values() if v >= 0)
    print(
        f"[NARC-RC] sync: objs={obj_count}, mats={len(mat_reg.mat_cache)} "
        f"(tex={mat_reg.diag_textured}, vcol={mat_reg.diag_vcolor}, solid={mat_reg.diag_solid}, "
        f"wgsl={len(mat_reg.compiled_graphs)}), color_tex={color_tex_n}, data_tex={data_tex_n}"
    )
    if mat_reg.diag_failed_imgs:
        print(f"[NARC-RC] failed images: {', '.join(mat_reg.diag_failed_imgs)}")


def _create_marble_texture_set():
    """Generates packed procedural veined marble Albedo, Normal, and Roughness Blender Images."""
    size = 256
    y, x = np.mgrid[0:size, 0:size].astype(np.float32) / float(size)
    tau = 2.0 * math.pi
    warp = 0.25 * np.sin(x * tau * 2.0 + np.cos(y * tau * 3.0)) + 0.14 * np.cos(y * tau * 4.0 - x * tau * 2.0)
    vein1 = np.power(1.0 - np.abs(np.sin((x * 3.0 + y * 2.0 + warp) * tau)), 5.0)
    vein2 = np.power(1.0 - np.abs(np.sin((x * 5.0 - y * 3.0 - warp * 1.4) * tau)), 7.0)
    grain = 0.5 + 0.5 * np.sin(x * tau * 16.0) * np.cos(y * tau * 16.0)

    # Tileable carved architectural grooves
    groove_y = np.where((np.mod(y * 4.0, 1.0) < 0.03) | (np.mod(y * 4.0, 1.0) > 0.97), 1.0, 0.0)
    groove_x = np.where((np.mod(x * 4.0, 1.0) < 0.02) | (np.mod(x * 4.0, 1.0) > 0.98), 0.7, 0.0)
    groove = np.maximum(groove_y, groove_x)

    r = np.clip(0.84 - 0.52 * vein1 - 0.16 * vein2 - 0.35 * groove + 0.04 * grain, 0.08, 0.96)
    g = np.clip(0.80 - 0.50 * vein1 - 0.26 * vein2 - 0.34 * groove + 0.03 * grain, 0.08, 0.95)
    b = np.clip(0.75 - 0.46 * vein1 - 0.38 * vein2 - 0.32 * groove + 0.03 * grain, 0.08, 0.94)
    a = np.ones_like(r)

    height = 0.7 - 0.14 * vein1 - 0.08 * vein2 - 0.32 * groove + 0.04 * grain
    dx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * 4.5
    dy = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) * 4.5
    nx = -dx
    ny = -dy
    nz = np.ones_like(dx)
    nlen = np.sqrt(nx * nx + ny * ny + nz * nz)
    nx = nx / nlen * 0.5 + 0.5
    ny = ny / nlen * 0.5 + 0.5
    nz = nz / nlen * 0.5 + 0.5

    rough = np.clip(0.18 + 0.28 * vein1 + 0.45 * groove + 0.06 * grain, 0.10, 0.90)

    def make_img(name, ch0, ch1, ch2, ch3, colorspace):
        img = bpy.data.images.new(name, width=size, height=size, alpha=True)
        img.colorspace_settings.name = colorspace
        rgba = np.stack([ch0, ch1, ch2, ch3], axis=-1).astype(np.float32)
        img.pixels.foreach_set(rgba.ravel())
        img.pack()
        return img

    alb_img = make_img("NARC_Marble_Albedo", r, g, b, a, "sRGB")
    nrm_img = make_img("NARC_Marble_Normal", nx, ny, nz, a, "Non-Color")
    rgh_img = make_img("NARC_Marble_Roughness", rough, rough, rough, a, "Non-Color")
    return alb_img, nrm_img, rgh_img


def _make_textured_marble_mat(name, alb_img, nrm_img, rgh_img, normal_strength=0.85):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")

    tex_alb = nt.nodes.new("ShaderNodeTexImage")
    tex_alb.image = alb_img
    nt.links.new(tex_alb.outputs["Color"], bsdf.inputs["Base Color"])

    tex_rgh = nt.nodes.new("ShaderNodeTexImage")
    tex_rgh.image = rgh_img
    nt.links.new(tex_rgh.outputs["Color"], bsdf.inputs["Roughness"])

    tex_nrm = nt.nodes.new("ShaderNodeTexImage")
    tex_nrm.image = nrm_img
    nrm_map = nt.nodes.new("ShaderNodeNormalMap")
    nrm_map.inputs["Strength"].default_value = normal_strength
    nt.links.new(tex_nrm.outputs["Color"], nrm_map.inputs["Color"])
    nt.links.new(nrm_map.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def _make_principled_mat(
    name, base_color, roughness=0.45, metallic=0.0, sss=0.0, emission=None, emission_strength=0.0
):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = None
    for node in mat.node_tree.nodes:
        if node.type == "BSDF_PRINCIPLED":
            bsdf = node
            break
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = (*base_color, 1.0)
        bsdf.inputs["Roughness"].default_value = roughness
        bsdf.inputs["Metallic"].default_value = metallic
        sss_in = bsdf.inputs.get("Subsurface Weight") or bsdf.inputs.get("Subsurface")
        if sss_in is not None:
            sss_in.default_value = sss
        if emission is not None and emission_strength > 0.0:
            em_in = bsdf.inputs.get("Emission Color") or bsdf.inputs.get("Emission")
            if em_in is not None:
                em_in.default_value = (*emission, 1.0)
            st_in = bsdf.inputs.get("Emission Strength")
            if st_in is not None:
                st_in.default_value = emission_strength
    return mat


def create_narc_test_scene(context):
    """Creates a Cornell-Colonnade architectural GI showcase directly inside Blender."""
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)

    scene = context.scene
    scene.render.engine = "NARC_RC"

    if scene.world is None:
        scene.world = bpy.data.worlds.new("NARC_World")
    scene.world.use_nodes = True
    for n in scene.world.node_tree.nodes:
        if n.type == "BACKGROUND":
            n.inputs["Color"].default_value = (0.14, 0.18, 0.28, 1.0)
            n.inputs["Strength"].default_value = 0.6

    alb_img, nrm_img, rgh_img = _create_marble_texture_set()
    mat_floor = _make_textured_marble_mat("NARC_Floor_Marble", alb_img, nrm_img, rgh_img, normal_strength=0.65)
    mat_marble = _make_textured_marble_mat("NARC_Column_Marble", alb_img, nrm_img, rgh_img, normal_strength=0.95)
    mat_jade_sss = _make_principled_mat("NARC_WarmMarbleSSS", (0.86, 0.74, 0.65), roughness=0.30, sss=0.50)
    mat_terracotta = _make_principled_mat("NARC_WarmWall", (0.78, 0.24, 0.14), roughness=0.72)
    mat_cobalt = _make_principled_mat("NARC_CoolWall", (0.16, 0.36, 0.78), roughness=0.72)
    mat_back = _make_principled_mat("NARC_BackWall", (0.76, 0.74, 0.70), roughness=0.68)
    mat_brass = _make_principled_mat("NARC_Brass", (0.88, 0.68, 0.34), roughness=0.16, metallic=0.94)
    mat_skylight = _make_principled_mat(
        "NARC_Skylight", (0.95, 0.96, 1.0), roughness=0.5, emission=(1.0, 0.96, 0.88), emission_strength=6.5
    )

    def add_box(name, loc, scale, mat):
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
        ob = context.active_object
        ob.name = name
        ob.scale = scale
        ob.data.materials.append(mat)
        return ob

    add_box("Hall_Floor", (0.0, 0.0, -0.1), (12.0, 16.0, 0.2), mat_floor)
    add_box("Hall_Ceiling", (0.0, 0.0, 5.6), (12.0, 16.0, 0.2), mat_back)
    add_box("Hall_Wall_Left_Warm", (-6.0, 0.0, 2.75), (0.2, 16.0, 5.5), mat_terracotta)
    add_box("Hall_Wall_Right_Cool", (6.0, 0.0, 2.75), (0.2, 16.0, 5.5), mat_cobalt)
    add_box("Hall_Wall_Back", (0.0, 8.0, 2.75), (12.0, 0.2, 5.5), mat_back)

    for y in (-3.5, 0.5, 4.5):
        add_box(f"Skylight_{y:.1f}", (0.0, y, 5.42), (3.2, 2.2, 0.08), mat_skylight)

    # 16 true GPU-instanced colonnade columns (sharing 1 single mesh data block!)
    bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.34, depth=5.5, location=(-3.2, -5.0, 2.75))
    col_template = context.active_object
    col_template.name = "Colonnade_Pillar_0"
    col_template.data.materials.append(mat_marble)
    bpy.ops.object.shade_smooth()

    idx = 1
    for side in (-1.0, 1.0):
        for iy in range(8):
            y = -5.0 + iy * 1.75
            if side < 0.0 and iy == 0:
                continue
            ob = col_template.copy()
            ob.name = f"Colonnade_Pillar_{idx}"
            ob.location = (side * 3.2, y, 2.75)
            context.collection.objects.link(ob)
            idx += 1

    add_box("Hero_Plinth", (0.0, 1.5, 0.45), (2.2, 2.2, 0.9), mat_marble)

    bpy.ops.mesh.primitive_monkey_add(size=1.35, location=(-0.45, 1.4, 1.55))
    suzanne = context.active_object
    suzanne.name = "Hero_Suzanne"
    suzanne.rotation_euler = (math.radians(15.0), 0.0, math.radians(-22.0))
    suzanne.data.materials.append(mat_jade_sss)
    bpy.ops.object.shade_smooth()

    bpy.ops.mesh.primitive_uv_sphere_add(segments=36, ring_count=18, radius=0.55, location=(0.85, 1.7, 1.45))
    sphere = context.active_object
    sphere.name = "Hero_Brass_Sphere"
    sphere.data.materials.append(mat_brass)
    bpy.ops.object.shade_smooth()

    bpy.ops.object.light_add(type="AREA", location=(1.8, -1.6, 3.4))
    key_light = context.active_object
    key_light.name = "NARC_Key_Light"
    key_light.data.energy = 680.0
    key_light.data.size = 0.85
    key_light.data.color = (1.0, 0.86, 0.68)

    bpy.ops.object.camera_add(location=(0.0, -6.2, 2.3), rotation=(math.radians(81.0), 0.0, 0.0))
    cam = context.active_object
    cam.name = "NARC_Camera"
    cam.data.lens = 28.0
    scene.camera = cam

    for area in context.screen.areas:
        if area.type == "VIEW_3D":
            for space in area.spaces:
                if space.type == "VIEW_3D":
                    space.shading.type = "RENDERED"
