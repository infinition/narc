bl_info = {
    "name": "NARC-RC (Metal Radiance Cascades)",
    "author": "infinition",
    "version": (0, 3, 0),
    "blender": (4, 2, 0),
    "location": "Render Properties > Render Engine > NARC-RC",
    "description": "Real-time GPU Radiance Cascades (FP16 3D Textures, UV Textures & Normal Maps, HDRI IBL, GTAO, Soft BVH Shadows, TAA) on Apple Silicon Metal via Rust/wgpu.",
    "category": "Render",
}

import ctypes
import bpy
import gpu
from gpu_extras.presets import draw_texture_2d
from mathutils import Matrix
import numpy as np

from .bridge import NarcBlenderRenderConfig, NarcEngineHandle
from .i18n import tr
from .scene_sync import create_narc_test_scene, extract_world_sky, sync_geometry_and_bake, sync_lights


# OpenGL NDC z in [-1, 1] -> WebGPU/Metal NDC z in [0, 1]
_GL_TO_WGPU = Matrix((
    (1.0, 0.0, 0.0, 0.0),
    (0.0, 1.0, 0.0, 0.0),
    (0.0, 0.0, 0.5, 0.5),
    (0.0, 0.0, 0.0, 1.0),
))

_MODE_MAP = {
    "NARC_RC": 0,
    "REFERENCE": 1,
    "GI_CACHE": 2,
    "HEATMAP": 3,
}


def _tag_redraw(self, context):
    if NarcEngineHandle._instance is not None:
        NarcEngineHandle._instance.accum_count = 0
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()


def _on_bake_param_changed(self, context):
    try:
        eng = NarcEngineHandle.get()
        with eng.lock:
            if eng.scene_synced and context.scene is not None:
                sky_h, sky_z, sky_str, _ = extract_world_sky(context.scene)
                eng.rebake_cascades(sky_h, sky_z, sky_str, self.gi_intensity, self.bake_spp)
    except Exception:
        pass
    _tag_redraw(self, context)


class NarcRcSceneSettings(bpy.types.PropertyGroup):
    render_mode: bpy.props.EnumProperty(
        name="Mode",
        items=[
            ("NARC_RC", "NARC-RC (3D FP16 Cascades)", "Hardware FP16 3D Radiance Cascades lookup"),
            ("REFERENCE", "Reference (BVH Path Tracer)", "Live per-pixel GPU BVH path-traced GI"),
            ("GI_CACHE", "GI Cache Only", "Raw demodulated irradiance cache visualization"),
            ("HEATMAP", "Error Heatmap", "Amplified |Reference - NARC-RC| error"),
        ],
        default="NARC_RC",
        update=_tag_redraw,
    )
    demodulate: bpy.props.BoolProperty(
        name="Demodulate",
        default=True,
        update=_tag_redraw,
    )
    shadows_enabled: bpy.props.BoolProperty(
        name="Dynamic BVH Soft Shadows",
        default=True,
        update=_tag_redraw,
    )
    shadow_samples: bpy.props.IntProperty(
        name="Shadow Rays",
        default=1,
        min=1,
        max=4,
        update=_tag_redraw,
    )
    ao_enabled: bpy.props.BoolProperty(
        name="Contact SSAO (GTAO)",
        default=True,
        update=_tag_redraw,
    )
    ao_strength: bpy.props.FloatProperty(
        name="AO Strength",
        default=0.75,
        min=0.0,
        max=2.0,
        update=_tag_redraw,
    )
    split_screen: bpy.props.BoolProperty(
        name="Split Compare",
        default=False,
        update=_tag_redraw,
    )
    split_x: bpy.props.FloatProperty(
        name="Split Curtain",
        default=0.5,
        min=0.05,
        max=0.95,
        subtype="FACTOR",
        update=_tag_redraw,
    )
    gi_intensity: bpy.props.FloatProperty(
        name="GI Intensity",
        default=1.0,
        min=0.0,
        max=4.0,
        update=_on_bake_param_changed,
    )
    exposure: bpy.props.FloatProperty(
        name="Exposure",
        default=1.0,
        min=0.1,
        max=4.0,
        update=_tag_redraw,
    )
    taa_samples: bpy.props.IntProperty(
        name="Viewport TAA Samples",
        default=16,
        min=1,
        max=64,
        update=_tag_redraw,
    )
    f12_samples: bpy.props.IntProperty(
        name="F12 Samples",
        default=16,
        min=1,
        max=64,
    )
    bake_spp: bpy.props.IntProperty(
        name="Bake Rays",
        default=12,
        min=4,
        max=32,
        update=_on_bake_param_changed,
    )
    ref_spp: bpy.props.IntProperty(
        name="Ref Rays",
        default=8,
        min=1,
        max=32,
        update=_tag_redraw,
    )
    heatmap_gain: bpy.props.FloatProperty(
        name="Heatmap Gain",
        default=10.0,
        min=1.0,
        max=30.0,
        update=_tag_redraw,
    )
    viewport_scale: bpy.props.FloatProperty(
        name="Viewport Scale",
        default=1.0,
        min=0.25,
        max=1.0,
        subtype="FACTOR",
        update=_tag_redraw,
    )
    adaptive_motion: bpy.props.BoolProperty(
        name="Adaptive Motion Resolution",
        default=True,
        update=_tag_redraw,
    )
    ui_lang: bpy.props.EnumProperty(
        name="Language",
        items=[
            ("AUTO", "Auto", "Match Blender UI locale"),
            ("FR", "FR", "Francais"),
            ("EN", "EN", "English"),
        ],
        default="AUTO",
        update=_tag_redraw,
    )


def _matrix_to_col_major_cfloat16(m: Matrix):
    arr = np.array(m, dtype=np.float32)
    flat_col = np.ascontiguousarray(arr.T.reshape(16), dtype=np.float32)
    return (ctypes.c_float * 16)(*flat_col.tolist())


def _build_render_config(
    scene, view_mat: Matrix, proj_mat: Matrix, frame_seed: int, accum_count: int
) -> NarcBlenderRenderConfig:
    vp = _GL_TO_WGPU @ proj_mat @ view_mat
    inv_vp = vp.inverted_safe()
    cam_pos = view_mat.inverted_safe().translation
    sky_h, sky_z, sky_str, _ = extract_world_sky(scene)
    props = scene.narc_rc

    cfg = NarcBlenderRenderConfig()
    cfg.view_proj_col_major = _matrix_to_col_major_cfloat16(vp)
    cfg.inv_view_proj_col_major = _matrix_to_col_major_cfloat16(inv_vp)
    cfg.camera_pos = (ctypes.c_float * 3)(cam_pos.x, cam_pos.y, cam_pos.z)
    cfg.exposure = float(props.exposure)
    cfg.sky_horizon = (ctypes.c_float * 3)(*sky_h)
    cfg.sky_strength = float(sky_str)
    cfg.sky_zenith = (ctypes.c_float * 3)(*sky_z)
    cfg.gi_intensity = float(props.gi_intensity)
    cfg.render_mode = _MODE_MAP.get(props.render_mode, 0)
    cfg.demodulate = 1 if props.demodulate else 0
    cfg.shadows_enabled = 1 if props.shadows_enabled else 0
    cfg.split_screen = 1 if props.split_screen else 0
    cfg.split_x = float(props.split_x)
    cfg.heatmap_gain = float(props.heatmap_gain)
    cfg.ref_spp = int(props.ref_spp)
    cfg.bake_spp = int(props.bake_spp)
    cfg.frame_seed = int(frame_seed & 0xFFFF)
    cfg.ao_enabled = 1 if props.ao_enabled else 0
    cfg.ao_strength = float(props.ao_strength)
    cfg.shadow_samples = int(props.shadow_samples)
    cfg.accum_count = max(0, int(accum_count))
    cfg.pad = 0
    return cfg


def _camera_signature(view_mat: Matrix, proj_mat: Matrix, rw: int, rh: int):
    v = tuple(round(x, 4) for row in view_mat for x in row)
    p = tuple(round(x, 4) for row in proj_mat for x in row)
    return (rw, rh, v, p)


class NarcRcRenderEngine(bpy.types.RenderEngine):
    bl_idname = "NARC_RC"
    bl_label = "NARC-RC (Metal Radiance Cascades)"
    bl_use_preview = False
    bl_use_shading_nodes_custom = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._rgba_buf = None
        self._float_buf = None
        self._buf_dims = (0, 0)
        self._frame_counter = 0
        self._last_cam_sig = None

    def _ensure_rgba_buf(self, width: int, height: int):
        if self._rgba_buf is None or self._buf_dims != (width, height):
            self._rgba_buf = np.empty((height, width, 4), dtype=np.uint8)
            self._float_buf = np.empty((height, width, 4), dtype=np.float32)
            self._buf_dims = (width, height)
        return self._rgba_buf

    def render(self, depsgraph):
        scene = depsgraph.scene
        scale = scene.render.resolution_percentage / 100.0
        width = max(1, int(scene.render.resolution_x * scale))
        height = max(1, int(scene.render.resolution_y * scale))

        eng = NarcEngineHandle.get()
        props = scene.narc_rc

        cam = scene.camera
        if cam is None:
            view_mat = Matrix.Translation((0.0, -6.0, 2.2)).inverted()
            proj_mat = Matrix.Identity(4)
        else:
            view_mat = cam.matrix_world.inverted()
            proj_mat = cam.calc_matrix_camera(
                depsgraph,
                x=width,
                y=height,
                scale_x=scene.render.pixel_aspect_x,
                scale_y=scene.render.pixel_aspect_y,
            )

        rgba8 = self._ensure_rgba_buf(width, height)
        hdr_f32 = np.empty((height * width, 4), dtype=np.float32)
        depth_f32 = np.empty(height * width, dtype=np.float32)
        normal_f32 = np.empty((height * width, 3), dtype=np.float32)
        total_spp = max(1, int(props.f12_samples))
        with eng.lock:
            sync_geometry_and_bake(eng, depsgraph, scene, props.bake_spp, props.gi_intensity)
            for s in range(1, total_spp + 1):
                if self.test_break():
                    break
                self._frame_counter += 1
                cfg = _build_render_config(scene, view_mat, proj_mat, self._frame_counter, s)
                eng.render_rgba8(width, height, cfg, rgba8)
                self.update_progress(s / total_spp)
            eng.readback_hdr_passes(hdr_f32.ravel(), depth_f32, normal_f32.ravel())
            eng.accum_count = 0

        # Scale linear HDR by user exposure; Blender's native Color Management (AgX/Filmic) applies once cleanly.
        exp_val = float(props.exposure)
        if abs(exp_val - 1.0) > 1e-4:
            hdr_f32[:, :3] *= exp_val
        hdr_f32[:, 3] = 1.0

        result = self.begin_result(0, 0, width, height)
        layer = result.layers[0]
        layer.passes["Combined"].rect.foreach_set(hdr_f32.ravel())
        depth_pass = layer.passes.get("Depth")
        if depth_pass is not None:
            depth_pass.rect.foreach_set(depth_f32)
        mist_pass = layer.passes.get("Mist")
        if mist_pass is not None:
            ms = getattr(scene.world, "mist_settings", None) if scene.world else None
            m_start = float(getattr(ms, "start", 5.0)) if ms else 5.0
            m_depth = max(float(getattr(ms, "depth", 25.0)) if ms else 25.0, 1e-4)
            m_falloff = str(getattr(ms, "falloff", "QUADRATIC")) if ms else "QUADRATIC"
            mist = np.clip((depth_f32 - m_start) / m_depth, 0.0, 1.0)
            if m_falloff == "QUADRATIC":
                mist = mist * mist
            elif m_falloff == "INVERSE_QUADRATIC":
                mist = np.sqrt(mist)
            mist_pass.rect.foreach_set(mist.astype(np.float32))
        norm_pass = layer.passes.get("Normal")
        if norm_pass is not None:
            norm_pass.rect.foreach_set(normal_f32.ravel())
        self.end_result(result)

    def update_render_passes(self, scene=None, renderlayer=None):
        self.register_pass(scene, renderlayer, "Combined", 4, "RGBA", "COLOR")
        if renderlayer is not None:
            if getattr(renderlayer, "use_pass_z", False):
                self.register_pass(scene, renderlayer, "Depth", 1, "Z", "VALUE")
            if getattr(renderlayer, "use_pass_mist", False):
                self.register_pass(scene, renderlayer, "Mist", 1, "Z", "VALUE")
            if getattr(renderlayer, "use_pass_normal", False):
                self.register_pass(scene, renderlayer, "Normal", 3, "XYZ", "VECTOR")

    def view_update(self, context, depsgraph):
        eng = NarcEngineHandle.get()
        scene = depsgraph.scene
        props = scene.narc_rc

        need_full_rebuild = not eng.scene_synced
        only_lights_dirty = False

        if not need_full_rebuild:
            for update in depsgraph.updates:
                id_data = update.id
                if isinstance(id_data, (bpy.types.Object, bpy.types.Mesh, bpy.types.Material, bpy.types.Image)):
                    if isinstance(id_data, bpy.types.Object) and id_data.type in {"LIGHT", "CAMERA"}:
                        if id_data.type == "LIGHT":
                            only_lights_dirty = True
                    else:
                        need_full_rebuild = True
                        break
                elif isinstance(id_data, bpy.types.Light):
                    only_lights_dirty = True
                elif isinstance(id_data, bpy.types.World):
                    need_full_rebuild = True
                    break

        with eng.lock:
            if need_full_rebuild:
                sync_geometry_and_bake(eng, depsgraph, scene, props.bake_spp, props.gi_intensity)
            elif only_lights_dirty:
                sync_lights(eng, depsgraph)
                eng.accum_count = 0

    def view_draw(self, context, depsgraph):
        region = context.region
        rv3d = context.region_data
        if region is None or rv3d is None:
            return

        scene = depsgraph.scene
        props = scene.narc_rc
        eng = NarcEngineHandle.get()
        base_scale = float(props.viewport_scale)
        cam_sig = _camera_signature(rv3d.view_matrix, rv3d.window_matrix, region.width, region.height)
        is_moving = cam_sig != self._last_cam_sig

        # Adaptive motion resolution: render fast at 0.55x while orbiting heavy scenes,
        # then snap cleanly to full native resolution + TAA as soon as the camera pauses!
        if props.adaptive_motion and is_moving:
            eff_scale = max(0.35, base_scale * 0.55)
        else:
            eff_scale = base_scale

        rw = max(64, int(region.width * eff_scale))
        rh = max(64, int(region.height * eff_scale))

        # Non-blocking lock in viewport: if F12 render thread currently owns the GPU engine,
        # reuse last viewport buffer instead of stalling or racing on mapped buffers.
        acquired = eng.lock.acquire(blocking=False)
        if not acquired:
            if self._rgba_buf is not None and self._buf_dims[0] > 0:
                bw, bh = self._buf_dims
                gpu_buf = gpu.types.Buffer("FLOAT", bw * bh * 4, self._float_buf.ravel())
                tex = gpu.types.GPUTexture((bw, bh), format="RGBA8", data=gpu_buf)
                gpu.state.blend_set("NONE")
                draw_texture_2d(tex, (0.0, 0.0), float(region.width), float(region.height))
            return

        try:
            if not eng.scene_synced:
                sync_geometry_and_bake(eng, depsgraph, scene, props.bake_spp, props.gi_intensity)

            if is_moving or self._buf_dims != (rw, rh):
                eng.accum_count = 0
                self._last_cam_sig = cam_sig

            max_taa = max(1, int(props.taa_samples))
            if props.render_mode == "HEATMAP":
                eng.accum_count = 1
                cfg_accum = 1
            elif is_moving:
                # Signal motion-vector temporal reprojection (0) while camera orbits smoothly
                eng.accum_count = 0
                cfg_accum = 0
            else:
                eng.accum_count = min(eng.accum_count + 1, max_taa)
                cfg_accum = eng.accum_count

            self._frame_counter += 1
            cfg = _build_render_config(
                scene, rv3d.view_matrix, rv3d.window_matrix, self._frame_counter, cfg_accum
            )
            rgba8 = self._ensure_rgba_buf(rw, rh)
            eng.render_rgba8(rw, rh, cfg, rgba8)
            stats = eng.get_stats()
            cur_accum = max(1, int(eng.accum_count))
        finally:
            eng.lock.release()

        # Blit directly into Blender 3D Viewport via gpu.types.GPUTexture (Blender 5.2 requires FLOAT buffer)
        np.multiply(rgba8, np.float32(1.0 / 255.0), out=self._float_buf)
        gpu_buf = gpu.types.Buffer("FLOAT", rw * rh * 4, self._float_buf.ravel())
        tex = gpu.types.GPUTexture((rw, rh), format="RGBA8", data=gpu_buf)
        gpu.state.blend_set("NONE")
        draw_texture_2d(tex, (0.0, 0.0), float(region.width), float(region.height))

        ms = max(float(stats.last_frame_ms), 0.01)
        fps = 1000.0 / ms
        header_msg = tr(
            "status.viewport",
            scene=scene,
            ms=ms,
            fps=fps,
            spp=cur_accum,
            max_spp=max_taa,
            bake=float(stats.last_bake_ms),
            vram=float(stats.cache_vram_mb),
            tex=int(stats.texture_count),
            tris=int(stats.triangle_count),
        )
        self.update_stats(header_msg, "")

        # Continue progressive TAA + soft-shadow convergence while camera is still
        if cur_accum < max_taa and props.render_mode != "HEATMAP":
            self.tag_redraw()


class NARC_OT_rebake_cascades(bpy.types.Operator):
    bl_idname = "narc_rc.rebake_cascades"
    bl_label = "Rebake Radiance Cascades"

    def execute(self, context):
        eng = NarcEngineHandle.get()
        depsgraph = context.evaluated_depsgraph_get()
        scene = context.scene
        props = scene.narc_rc
        with eng.lock:
            sync_geometry_and_bake(eng, depsgraph, scene, props.bake_spp, props.gi_intensity)
        _tag_redraw(self, context)
        return {"FINISHED"}


class NARC_OT_create_demo_scene(bpy.types.Operator):
    bl_idname = "narc_rc.create_demo_scene"
    bl_label = "Create NARC-RC GI Test Scene"

    def execute(self, context):
        create_narc_test_scene(context)
        eng = NarcEngineHandle.get()
        eng.scene_synced = False
        eng.accum_count = 0
        _tag_redraw(self, context)
        return {"FINISHED"}


class NARC_OT_export_bundle(bpy.types.Operator):
    bl_idname = "narc_rc.export_bundle"
    bl_label = "Export Portable WGSL / Engine Bundle"

    directory: bpy.props.StringProperty(subtype="DIR_PATH")

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        if not self.directory:
            return {"CANCELLED"}
        eng = NarcEngineHandle.get()
        depsgraph = context.evaluated_depsgraph_get()
        scene = context.scene
        props = scene.narc_rc
        with eng.lock:
            if not eng.scene_synced:
                sync_geometry_and_bake(eng, depsgraph, scene, props.bake_spp, props.gi_intensity)
            ok = eng.export_bundle(bpy.path.abspath(self.directory))
        if ok:
            self.report({"INFO"}, tr("msg.export_ok", scene, path=self.directory))
            return {"FINISHED"}
        self.report({"ERROR"}, tr("msg.export_fail", scene))
        return {"CANCELLED"}


class NARC_PT_render_settings(bpy.types.Panel):
    bl_label = "NARC-RC Radiance Cascades"
    bl_space_type = "PROPERTIES"
    bl_region_type = "WINDOW"
    bl_context = "render"
    COMPAT_ENGINES = {"NARC_RC"}

    @classmethod
    def poll(cls, context):
        return context.engine in cls.COMPAT_ENGINES

    def draw(self, context):
        layout = self.layout
        scene = context.scene
        props = scene.narc_rc

        layout.prop(props, "ui_lang", text=tr("prop.lang", scene))
        layout.separator()

        layout.prop(props, "render_mode", text=tr("prop.mode", scene))
        layout.prop(props, "demodulate", text=tr("prop.demodulate", scene))
        layout.prop(props, "shadows_enabled", text=tr("prop.shadows", scene))
        if props.shadows_enabled:
            layout.prop(props, "shadow_samples", text=tr("prop.shadow_samples", scene))
        layout.prop(props, "ao_enabled", text=tr("prop.ao_enabled", scene))
        if props.ao_enabled:
            layout.prop(props, "ao_strength", text=tr("prop.ao_strength", scene))
        layout.prop(props, "split_screen", text=tr("prop.split_screen", scene))
        if props.split_screen:
            layout.prop(props, "split_x", text=tr("prop.split_x", scene), slider=True)

        layout.separator()
        col = layout.column(align=True)
        col.prop(props, "gi_intensity", text=tr("prop.gi_intensity", scene))
        col.prop(props, "exposure", text=tr("prop.exposure", scene))
        col.prop(props, "viewport_scale", text=tr("prop.viewport_scale", scene), slider=True)
        col.prop(props, "adaptive_motion", text=tr("prop.adaptive_motion", scene))
        col.prop(props, "taa_samples", text=tr("prop.taa_samples", scene))
        col.prop(props, "f12_samples", text=tr("prop.f12_samples", scene))
        col.prop(props, "bake_spp", text=tr("prop.bake_spp", scene))
        col.prop(props, "ref_spp", text=tr("prop.ref_spp", scene))
        if props.render_mode == "HEATMAP":
            col.prop(props, "heatmap_gain", text=tr("prop.heatmap_gain", scene))

        layout.separator()
        layout.label(text=tr("panel.actions_title", scene))
        layout.operator("narc_rc.rebake_cascades", text=tr("op.rebake", scene), icon="FILE_REFRESH")
        layout.operator("narc_rc.create_demo_scene", text=tr("op.create_demo", scene), icon="SCENE_DATA")
        layout.operator("narc_rc.export_bundle", text=tr("op.export_bundle", scene), icon="EXPORT")

        try:
            if NarcEngineHandle._instance is not None:
                stats = NarcEngineHandle._instance.get_stats()
                box = layout.box()
                box.label(text=tr("panel.stats_title", scene), icon="PREFERENCES")
                fps = 1000.0 / max(float(stats.last_frame_ms), 0.01)
                box.label(text=f"{tr('stat.gpu_frame', scene)}: {stats.last_frame_ms:.2f} ms ({fps:.0f} FPS)")
                box.label(text=f"{tr('stat.gpu_bake', scene)}: {stats.last_bake_ms:.1f} ms")
                box.label(text=f"{tr('stat.vram', scene)}: {stats.cache_vram_mb:.2f} MiB")
                box.label(text=f"{tr('stat.tris', scene)}: {stats.triangle_count}")
                box.label(text=f"{tr('stat.textures', scene)}: {stats.texture_count}")
                box.label(text=f"{tr('stat.draws', scene)}: {stats.draw_calls}")
                box.label(text=f"{tr('stat.lights', scene)}: {stats.light_count}")
                box.label(text=f"{tr('stat.samples', scene)}: {stats.accum_samples}")
        except Exception:
            pass


def _get_compat_panels():
    exclude = {
        "RENDER_PT_eevee_sampling",
        "RENDER_PT_eevee_shadows",
        "RENDER_PT_eevee_raytracing",
        "RENDER_PT_eevee_volumes",
        "RENDER_PT_eevee_motion_blur",
        "RENDER_PT_eevee_depth_of_field",
        "RENDER_PT_eevee_performance",
    }
    panels = []
    for panel in bpy.types.Panel.__subclasses__():
        if hasattr(panel, "COMPAT_ENGINES") and "BLENDER_RENDER" in panel.COMPAT_ENGINES:
            if panel.__name__ not in exclude:
                panels.append(panel)
        elif hasattr(panel, "COMPAT_ENGINES") and "BLENDER_EEVEE" in panel.COMPAT_ENGINES:
            if panel.__name__.startswith(
                ("DATA_PT_", "MATERIAL_PT_", "WORLD_PT_", "EEVEE_MATERIAL_PT_", "EEVEE_WORLD_PT_")
            ):
                panels.append(panel)
    return panels


_CLASSES = (
    NarcRcSceneSettings,
    NarcRcRenderEngine,
    NARC_OT_rebake_cascades,
    NARC_OT_create_demo_scene,
    NARC_OT_export_bundle,
    NARC_PT_render_settings,
)


@bpy.app.handlers.persistent
def _on_blend_load_post(_dummy):
    if NarcEngineHandle._instance is not None:
        NarcEngineHandle._instance.scene_synced = False
        NarcEngineHandle._instance.accum_count = 0


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.narc_rc = bpy.props.PointerProperty(type=NarcRcSceneSettings)
    for panel in _get_compat_panels():
        panel.COMPAT_ENGINES.add("NARC_RC")
    if _on_blend_load_post not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(_on_blend_load_post)


def unregister():
    if _on_blend_load_post in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(_on_blend_load_post)
    for panel in _get_compat_panels():
        panel.COMPAT_ENGINES.discard("NARC_RC")
    if hasattr(bpy.types.Scene, "narc_rc"):
        del bpy.types.Scene.narc_rc
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
    NarcEngineHandle.shutdown()
