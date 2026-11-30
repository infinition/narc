import math
import bpy
import numpy as np
from mathutils import Vector


def extract_material_params(mat):
    """Returns (base_color_rgb, roughness, metallic, emission_rgb) from a Blender material."""
    base = (0.72, 0.72, 0.72)
    roughness = 0.45
    metallic = 0.0
    emission = (0.0, 0.0, 0.0)

    if mat is None:
        return base, roughness, metallic, emission

    if mat.use_nodes and mat.node_tree is not None:
        for node in mat.node_tree.nodes:
            if node.type == "BSDF_PRINCIPLED":
                bc = node.inputs.get("Base Color")
                if bc is not None:
                    c = bc.default_value
                    base = (float(c[0]), float(c[1]), float(c[2]))
                rg = node.inputs.get("Roughness")
                if rg is not None:
                    roughness = float(rg.default_value)
                mt = node.inputs.get("Metallic")
                if mt is not None:
                    metallic = float(mt.default_value)
                em_col = node.inputs.get("Emission Color") or node.inputs.get("Emission")
                em_str = node.inputs.get("Emission Strength")
                if em_col is not None:
                    ec = em_col.default_value
                    st = float(em_str.default_value) if em_str is not None else 0.0
                    emission = (float(ec[0]) * st, float(ec[1]) * st, float(ec[2]) * st)
                return base, roughness, metallic, emission
            if node.type == "EMISSION":
                c = node.inputs["Color"].default_value
                st = float(node.inputs["Strength"].default_value)
                return (0.05, 0.05, 0.05), 0.5, 0.0, (float(c[0]) * st, float(c[1]) * st, float(c[2]) * st)

    dc = getattr(mat, "diffuse_color", (0.72, 0.72, 0.72, 1.0))
    return (float(dc[0]), float(dc[1]), float(dc[2])), float(getattr(mat, "roughness", 0.45)), float(getattr(mat, "metallic", 0.0)), emission


def extract_world_sky(scene):
    """Returns (horizon_rgb, zenith_rgb, strength)."""
    horizon = (0.14, 0.16, 0.22)
    zenith = (0.28, 0.36, 0.52)
    strength = 0.65

    world = scene.world
    if world is None:
        return horizon, zenith, strength

    if world.use_nodes and world.node_tree is not None:
        for node in world.node_tree.nodes:
            if node.type == "BACKGROUND":
                col = node.inputs["Color"].default_value
                st = float(node.inputs["Strength"].default_value)
                r, g, b = float(col[0]), float(col[1]), float(col[2])
                horizon = (r * 0.85, g * 0.88, b * 0.92)
                zenith = (min(r * 1.15 + 0.03, 1.5), min(g * 1.18 + 0.04, 1.5), min(b * 1.25 + 0.06, 1.5))
                return horizon, zenith, max(st, 0.0)

    c = getattr(world, "color", (0.12, 0.14, 0.18))
    return (float(c[0]), float(c[1]), float(c[2])), (float(c[0]) * 1.2, float(c[1]) * 1.25, float(c[2]) * 1.35), 0.8


def sync_lights(engine_handle, depsgraph):
    """Uploads all visible Blender lights to the GPU dynamic light buffer."""
    engine_handle.clear_lights()
    light_sig = []

    for inst in depsgraph.object_instances:
        obj = inst.object
        if obj.type != "LIGHT":
            continue
        ldata = obj.data
        if ldata is None:
            continue

        mat = inst.matrix_world
        pos = mat.translation
        # Blender lights point along local -Z
        direction = (mat.to_3x3() @ Vector((0.0, 0.0, -1.0))).normalized()
        col = ldata.color
        energy = float(ldata.energy)

        ltype = ldata.type
        if ltype == "SUN":
            kind = 1
            power = energy
            radius = 0.1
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
            radius,
            cos_out,
            cos_in,
        )
        light_sig.append((
            kind,
            round(pos.x, 3), round(pos.y, 3), round(pos.z, 3),
            round(direction.x, 3), round(direction.y, 3), round(direction.z, 3),
            round(col.r, 3), round(col.g, 3), round(col.b, 3),
            round(power, 2),
        ))

    engine_handle.upload_lights()
    return tuple(light_sig)


def sync_geometry_and_bake(engine_handle, depsgraph, scene, bake_spp: int, gi_intensity: float):
    """Extracts evaluated Blender meshes via NumPy, builds GPU BVH, and bakes FP16 Radiance Cascades."""
    engine_handle.begin_scene()

    for inst in depsgraph.object_instances:
        obj = inst.object
        if obj.type not in {"MESH", "CURVE", "SURFACE", "FONT", "META"}:
            continue
        if obj.display_type == "WIRE" or obj.display_type == "BOUNDS":
            continue

        eval_obj = obj
        try:
            mesh = eval_obj.to_mesh()
        except Exception:
            continue
        if mesh is None:
            continue

        try:
            mesh.calc_loop_triangles()
            num_tris = len(mesh.loop_triangles)
            num_verts = len(mesh.vertices)
            if num_tris == 0 or num_verts == 0:
                continue

            # Extract vertex positions & normals in vectorized NumPy
            v_co = np.empty(num_verts * 3, dtype=np.float32)
            mesh.vertices.foreach_get("co", v_co)
            v_co = v_co.reshape((num_verts, 3))

            v_nrm = np.empty(num_verts * 3, dtype=np.float32)
            mesh.vertices.foreach_get("normal", v_nrm)
            v_nrm = v_nrm.reshape((num_verts, 3))

            mat_np = np.array(inst.matrix_world, dtype=np.float32)
            rot3 = mat_np[:3, :3]
            trans = mat_np[:3, 3]
            world_co = v_co @ rot3.T + trans

            # Normal matrix = inverse-transpose of upper 3x3
            try:
                nrm_mat = np.linalg.inv(rot3).T
            except np.linalg.LinAlgError:
                nrm_mat = rot3
            world_nrm = v_nrm @ nrm_mat.T
            lengths = np.linalg.norm(world_nrm, axis=1, keepdims=True)
            world_nrm = np.divide(world_nrm, np.maximum(lengths, 1e-6))

            tri_verts = np.empty(num_tris * 3, dtype=np.int32)
            mesh.loop_triangles.foreach_get("vertices", tri_verts)
            tri_verts = tri_verts.reshape((num_tris, 3))

            mat_indices = np.empty(num_tris, dtype=np.int32)
            mesh.loop_triangles.foreach_get("material_index", mat_indices)

            # Use polygon flat normals when face is flat shaded
            poly_indices = np.empty(num_tris, dtype=np.int32)
            mesh.loop_triangles.foreach_get("polygon_index", poly_indices)
            num_polys = len(mesh.polygons)
            if num_polys > 0:
                poly_smooth = np.empty(num_polys, dtype=bool)
                mesh.polygons.foreach_get("use_smooth", poly_smooth)
                tri_smooth = poly_smooth[np.clip(poly_indices, 0, num_polys - 1)]
            else:
                tri_smooth = np.ones(num_tris, dtype=bool)

            tri_pos = world_co[tri_verts]  # (T, 3, 3)
            tri_nrm = world_nrm[tri_verts]  # (T, 3, 3)

            if not np.all(tri_smooth):
                e1 = tri_pos[:, 1, :] - tri_pos[:, 0, :]
                e2 = tri_pos[:, 2, :] - tri_pos[:, 0, :]
                flat_n = np.cross(e1, e2)
                fn_len = np.linalg.norm(flat_n, axis=1, keepdims=True)
                flat_n = np.divide(flat_n, np.maximum(fn_len, 1e-6))
                flat_mask = ~tri_smooth
                tri_nrm[flat_mask] = flat_n[flat_mask, np.newaxis, :]

            materials = eval_obj.material_slots
            unique_slots = np.unique(mat_indices)
            for slot_idx in unique_slots:
                mask = mat_indices == slot_idx
                mat = materials[slot_idx].material if 0 <= slot_idx < len(materials) else None
                base, rough, metal, emis = extract_material_params(mat)
                engine_handle.push_triangles(
                    tri_pos[mask].reshape(-1),
                    tri_nrm[mask].reshape(-1),
                    base,
                    rough,
                    metal,
                    emis,
                )
        finally:
            eval_obj.to_mesh_clear()

    sync_lights(engine_handle, depsgraph)
    sky_h, sky_z, sky_str = extract_world_sky(scene)
    engine_handle.commit_scene_and_bake(sky_h, sky_z, sky_str, gi_intensity, bake_spp)


def _make_principled_mat(name, base_color, roughness=0.45, metallic=0.0, emission=None, emission_strength=0.0):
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

    # World sky
    if scene.world is None:
        scene.world = bpy.data.worlds.new("NARC_World")
    scene.world.use_nodes = True
    for n in scene.world.node_tree.nodes:
        if n.type == "BACKGROUND":
            n.inputs["Color"].default_value = (0.14, 0.18, 0.28, 1.0)
            n.inputs["Strength"].default_value = 0.6

    mat_floor = _make_principled_mat("NARC_Floor", (0.58, 0.56, 0.53), roughness=0.22)
    mat_marble = _make_principled_mat("NARC_Marble", (0.82, 0.79, 0.74), roughness=0.28)
    mat_terracotta = _make_principled_mat("NARC_WarmWall", (0.78, 0.24, 0.14), roughness=0.72)
    mat_cobalt = _make_principled_mat("NARC_CoolWall", (0.16, 0.36, 0.78), roughness=0.72)
    mat_back = _make_principled_mat("NARC_BackWall", (0.76, 0.74, 0.70), roughness=0.68)
    mat_brass = _make_principled_mat("NARC_Brass", (0.88, 0.68, 0.34), roughness=0.18, metallic=0.92)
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

    # Architectural hall (Z-up: X in [-6, 6], Y in [-8, 8], Z in [0, 5.5])
    add_box("Hall_Floor", (0.0, 0.0, -0.1), (12.0, 16.0, 0.2), mat_floor)
    add_box("Hall_Ceiling", (0.0, 0.0, 5.6), (12.0, 16.0, 0.2), mat_back)
    add_box("Hall_Wall_Left_Warm", (-6.0, 0.0, 2.75), (0.2, 16.0, 5.5), mat_terracotta)
    add_box("Hall_Wall_Right_Cool", (6.0, 0.0, 2.75), (0.2, 16.0, 5.5), mat_cobalt)
    add_box("Hall_Wall_Back", (0.0, 8.0, 2.75), (12.0, 0.2, 5.5), mat_back)

    # Emissive ceiling skylight panels for soft bounced GI
    for y in (-3.5, 0.5, 4.5):
        add_box(f"Skylight_{y:.1f}", (0.0, y, 5.42), (3.2, 2.2, 0.08), mat_skylight)

    # 16 instanced colonnade columns flanking the nave
    bpy.ops.mesh.primitive_cylinder_add(vertices=20, radius=0.34, depth=5.5, location=(-3.2, -5.0, 2.75))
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

    # Central hero Suzanne + metallic brass sphere on pedestal
    add_box("Hero_Plinth", (0.0, 1.5, 0.45), (2.2, 2.2, 0.9), mat_marble)

    bpy.ops.mesh.primitive_monkey_add(size=1.35, location=(-0.45, 1.4, 1.55))
    suzanne = context.active_object
    suzanne.name = "Hero_Suzanne"
    suzanne.rotation_euler = (math.radians(15.0), 0.0, math.radians(-22.0))
    suzanne.data.materials.append(mat_marble)
    bpy.ops.object.shade_smooth()

    bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, radius=0.55, location=(0.85, 1.7, 1.45))
    sphere = context.active_object
    sphere.name = "Hero_Brass_Sphere"
    sphere.data.materials.append(mat_brass)
    bpy.ops.object.shade_smooth()

    # Dynamic warm key light casting live BVH ray-traced shadows
    bpy.ops.object.light_add(type="POINT", location=(1.8, -1.6, 3.4))
    key_light = context.active_object
    key_light.name = "NARC_Key_Light"
    key_light.data.energy = 650.0
    key_light.data.color = (1.0, 0.86, 0.68)

    # Camera framing the colonnade and hero objects
    bpy.ops.object.camera_add(location=(0.0, -6.2, 2.3), rotation=(math.radians(81.0), 0.0, 0.0))
    cam = context.active_object
    cam.name = "NARC_Camera"
    cam.data.lens = 28.0
    scene.camera = cam

    # Switch any active 3D viewport to RENDERED shading
    for area in context.screen.areas:
        if area.type == "VIEW_3D":
            for space in area.spaces:
                if space.type == "VIEW_3D":
                    space.shading.type = "RENDERED"
