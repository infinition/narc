import ctypes
import math
import bpy
import numpy as np
from mathutils import Vector

from .bridge import NarcMaterialDesc


def _find_upstream_image(socket, visited=None, max_depth=8):
    """Recursively traces shader links upstream to find a Blender Image Texture node."""
    if socket is None or not socket.is_linked or max_depth <= 0:
        return None
    if visited is None:
        visited = set()
    for link in socket.links:
        node = link.from_node
        if node is None or node in visited:
            continue
        visited.add(node)
        if node.type == "TEX_IMAGE" and node.image is not None:
            return node.image
        for inp in node.inputs:
            if inp.is_linked:
                img = _find_upstream_image(inp, visited, max_depth - 1)
                if img is not None:
                    return img
    return None


def _find_normal_strength(normal_socket) -> float:
    if normal_socket is None or not normal_socket.is_linked:
        return 1.0
    node = normal_socket.links[0].from_node
    if node is not None and node.type == "NORMAL_MAP":
        st = node.inputs.get("Strength")
        if st is not None:
            return float(st.default_value)
    return 1.0


def _extract_image_rgba8(img):
    """Extracts a Blender Image to compact (w, h, uint8 RGBA) array via vectorized NumPy."""
    if img is None:
        return None
    w, h = img.size[0], img.size[1]
    if w <= 0 or h <= 0:
        return None
    try:
        pix_len = w * h * 4
        buf = np.empty(pix_len, dtype=np.float32)
        img.pixels.foreach_get(buf)
        arr = buf.reshape((h, w, 4))
        # Fast stride downsample in NumPy if source texture > 1024px to keep scene sync snappy
        if w > 1024 or h > 1024:
            sx = max(1, w // 512)
            sy = max(1, h // 512)
            arr = arr[::sy, ::sx, :]
            h, w = arr.shape[0], arr.shape[1]
        rgba8 = np.clip(arr * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
        return w, h, rgba8
    except Exception:
        return None


def _extract_image_rgba32f(img):
    """Extracts an HDRI Environment Image to (w, h, float32 RGBA)."""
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

    def _upload_color_tex(self, img) -> int:
        if img is None:
            return -1
        key = img.as_pointer()
        if key in self.color_tex_cache:
            return self.color_tex_cache[key]
        extracted = _extract_image_rgba8(img)
        if extracted is None:
            self.color_tex_cache[key] = -1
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
        extracted = _extract_image_rgba8(img)
        if extracted is None:
            self.data_tex_cache[key] = -1
            return -1
        w, h, rgba8 = extracted
        idx = self.eng.push_data_texture(w, h, rgba8)
        self.data_tex_cache[key] = idx
        return idx

    def get_or_register(self, mat) -> int:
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

        if mat is not None and mat.use_nodes and mat.node_tree is not None:
            bsdf = None
            emis_node = None
            for node in mat.node_tree.nodes:
                if node.type == "BSDF_PRINCIPLED":
                    bsdf = node
                    break
                if node.type == "EMISSION":
                    emis_node = node

            if bsdf is not None:
                bc_in = bsdf.inputs.get("Base Color")
                if bc_in is not None:
                    img = _find_upstream_image(bc_in)
                    if img is not None:
                        desc.albedo_tex = self._upload_color_tex(img)
                        desc.base_color = (ctypes.c_float * 3)(1.0, 1.0, 1.0)
                    else:
                        c = bc_in.default_value
                        desc.base_color = (ctypes.c_float * 3)(float(c[0]), float(c[1]), float(c[2]))

                rg_in = bsdf.inputs.get("Roughness")
                if rg_in is not None:
                    desc.roughness = float(rg_in.default_value)
                    img = _find_upstream_image(rg_in)
                    if img is not None:
                        desc.roughness_tex = self._upload_data_tex(img)

                mt_in = bsdf.inputs.get("Metallic")
                if mt_in is not None:
                    desc.metallic = float(mt_in.default_value)
                    img = _find_upstream_image(mt_in)
                    if img is not None:
                        desc.metallic_tex = self._upload_data_tex(img)

                nm_in = bsdf.inputs.get("Normal")
                if nm_in is not None and nm_in.is_linked:
                    img = _find_upstream_image(nm_in)
                    if img is not None:
                        desc.normal_tex = self._upload_data_tex(img)
                        desc.normal_strength = _find_normal_strength(nm_in)

                al_in = bsdf.inputs.get("Alpha")
                if al_in is not None:
                    desc.alpha = float(al_in.default_value)
                    img = _find_upstream_image(al_in)
                    if img is not None:
                        desc.alpha_tex = self._upload_data_tex(img)
                        desc.alpha_cutoff = 0.35
                    elif desc.alpha < 0.99:
                        desc.alpha_cutoff = 0.35

                sss_in = bsdf.inputs.get("Subsurface Weight") or bsdf.inputs.get("Subsurface")
                if sss_in is not None:
                    desc.sss_weight = float(sss_in.default_value)

                em_col = bsdf.inputs.get("Emission Color") or bsdf.inputs.get("Emission")
                em_str = bsdf.inputs.get("Emission Strength")
                st = float(em_str.default_value) if em_str is not None else 0.0
                if em_col is not None and st > 0.0:
                    img = _find_upstream_image(em_col)
                    if img is not None:
                        desc.emission_tex = self._upload_color_tex(img)
                        desc.emission = (ctypes.c_float * 3)(st, st, st)
                    else:
                        ec = em_col.default_value
                        desc.emission = (ctypes.c_float * 3)(
                            float(ec[0]) * st, float(ec[1]) * st, float(ec[2]) * st
                        )
            elif emis_node is not None:
                c = emis_node.inputs["Color"].default_value
                st = float(emis_node.inputs["Strength"].default_value)
                desc.base_color = (ctypes.c_float * 3)(0.05, 0.05, 0.05)
                desc.emission = (ctypes.c_float * 3)(float(c[0]) * st, float(c[1]) * st, float(c[2]) * st)
        elif mat is not None:
            dc = getattr(mat, "diffuse_color", (0.72, 0.72, 0.72, 1.0))
            desc.base_color = (ctypes.c_float * 3)(float(dc[0]), float(dc[1]), float(dc[2]))
            desc.roughness = float(getattr(mat, "roughness", 0.45))
            desc.metallic = float(getattr(mat, "metallic", 0.0))

        mat_id = self.eng.push_material(desc)
        self.mat_cache[key] = mat_id
        return mat_id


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
                col = node.inputs["Color"].default_value
                st = float(node.inputs["Strength"].default_value)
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


def _extract_mesh_slots(mesh, engine_handle):
    """Extracts indexed geometry per material slot with seam-accurate UVs and flat/smooth normals.
    Returns dict[slot_idx -> mesh_id].
    """
    mesh.calc_loop_triangles()
    num_tris = len(mesh.loop_triangles)
    num_verts = len(mesh.vertices)
    if num_tris == 0 or num_verts == 0:
        return {}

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

    uv_layer = mesh.uv_layers.active
    num_loops = len(mesh.loops)
    has_uv = uv_layer is not None and num_loops > 0

    slot_to_mesh_id = {}
    unique_slots = np.unique(mat_indices)

    # For massive sculpted meshes (> 300k tris), stay strictly vertex-indexed (5x less memory!)
    if num_tris > 300_000:
        v_uv = np.zeros((num_verts, 2), dtype=np.float32)
        if has_uv:
            loop_verts = np.empty(num_loops, dtype=np.uint32)
            mesh.loops.foreach_get("vertex_index", loop_verts)
            loop_uv = np.empty(num_loops * 2, dtype=np.float32)
            uv_layer.data.foreach_get("uv", loop_uv)
            v_uv[loop_verts] = loop_uv.reshape((num_loops, 2))

        for slot_idx in unique_slots:
            mask = mat_indices == slot_idx
            slot_tris = tri_verts[mask]
            if slot_tris.size == 0:
                continue
            used_verts, inv_idx = np.unique(slot_tris.ravel(), return_inverse=True)
            sub_pos = v_co[used_verts]
            sub_nrm = v_nrm[used_verts]
            sub_uv = v_uv[used_verts]
            mid = engine_handle.push_mesh_data(
                sub_pos.ravel(), sub_nrm.ravel(), sub_uv.ravel(), inv_idx.astype(np.uint32)
            )
            if mid >= 0:
                slot_to_mesh_id[int(slot_idx)] = mid
        return slot_to_mesh_id

    # For standard meshes (<= 300k tris): exact per-loop UV seams + exact smooth/flat normals!
    tri_loops = np.empty(num_tris * 3, dtype=np.uint32)
    mesh.loop_triangles.foreach_get("loops", tri_loops)
    tri_loops = tri_loops.reshape((num_tris, 3))

    if has_uv:
        loop_uv = np.empty(num_loops * 2, dtype=np.float32)
        uv_layer.data.foreach_get("uv", loop_uv)
        loop_uv = loop_uv.reshape((num_loops, 2))
    else:
        loop_uv = np.zeros((max(num_loops, 1), 2), dtype=np.float32)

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
        mask = mat_indices == slot_idx
        t_v = tri_verts[mask]
        t_l = tri_loops[mask]
        t_sm = tri_smooth[mask]
        n_t = t_v.shape[0]
        if n_t == 0:
            continue

        pos = v_co[t_v]  # (T, 3, 3)
        nrm = v_nrm[t_v]  # (T, 3, 3)
        uv = loop_uv[t_l] if has_uv else np.zeros((n_t, 3, 2), dtype=np.float32)

        if not np.all(t_sm):
            e1 = pos[:, 1, :] - pos[:, 0, :]
            e2 = pos[:, 2, :] - pos[:, 0, :]
            fn = np.cross(e1, e2)
            fn_len = np.linalg.norm(fn, axis=1, keepdims=True)
            fn = np.divide(fn, np.maximum(fn_len, 1e-6))
            flat_mask = ~t_sm
            nrm[flat_mask] = fn[flat_mask, np.newaxis, :]

        idx = np.arange(n_t * 3, dtype=np.uint32)
        mid = engine_handle.push_mesh_data(pos.ravel(), nrm.ravel(), uv.ravel(), idx)
        if mid >= 0:
            slot_to_mesh_id[int(slot_idx)] = mid

    return slot_to_mesh_id


def sync_geometry_and_bake(engine_handle, depsgraph, scene, bake_spp: int, gi_intensity: float):
    """Synchronizes indexed meshes, GPU instances, image textures, HDRI, lights, and bakes FP16 Cascades."""
    engine_handle.begin_scene()
    mat_reg = _MaterialRegistry(engine_handle)

    # Deduplicate shared mesh data blocks across Blender instances (true GPU instancing!)
    mesh_data_cache = {}  # data_ptr -> dict[slot_idx -> mesh_id]

    for inst in depsgraph.object_instances:
        obj = inst.object
        if obj.type not in {"MESH", "CURVE", "SURFACE", "FONT", "META"}:
            continue
        if obj.display_type in {"WIRE", "BOUNDS"}:
            continue

        data_ptr = obj.data.as_pointer() if obj.data is not None else 0
        use_cache = (obj.type == "MESH") and (len(obj.modifiers) == 0) and (data_ptr != 0)

        if use_cache and data_ptr in mesh_data_cache:
            slot_meshes = mesh_data_cache[data_ptr]
        else:
            try:
                mesh = obj.to_mesh()
            except Exception:
                continue
            if mesh is None:
                continue
            try:
                slot_meshes = _extract_mesh_slots(mesh, engine_handle)
            finally:
                obj.to_mesh_clear()
            if use_cache:
                mesh_data_cache[data_ptr] = slot_meshes

        if not slot_meshes:
            continue

        mat_np = np.array(inst.matrix_world, dtype=np.float32)
        model_col_major = np.ascontiguousarray(mat_np.T.reshape(16), dtype=np.float32)
        slots = obj.material_slots

        for slot_idx, mesh_id in slot_meshes.items():
            mat = slots[slot_idx].material if 0 <= slot_idx < len(slots) else None
            mat_id = mat_reg.get_or_register(mat)
            engine_handle.push_mesh_instance(mesh_id, mat_id, model_col_major)

    sync_lights(engine_handle, depsgraph)

    sky_h, sky_z, sky_str, env_img = extract_world_sky(scene)
    if env_img is not None:
        hdri = _extract_image_rgba32f(env_img)
        if hdri is not None:
            hw, hh, h_arr = hdri
            engine_handle.set_env_hdri(hw, hh, h_arr)

    engine_handle.commit_scene_and_bake(sky_h, sky_z, sky_str, gi_intensity, bake_spp)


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
