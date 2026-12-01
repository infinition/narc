import ctypes
import threading
from pathlib import Path
import numpy as np


class NarcMaterialDesc(ctypes.Structure):
    _fields_ = [
        ("base_color", ctypes.c_float * 3),
        ("alpha", ctypes.c_float),
        ("emission", ctypes.c_float * 3),
        ("sss_weight", ctypes.c_float),
        ("roughness", ctypes.c_float),
        ("metallic", ctypes.c_float),
        ("normal_strength", ctypes.c_float),
        ("alpha_cutoff", ctypes.c_float),
        ("albedo_tex", ctypes.c_int32),
        ("normal_tex", ctypes.c_int32),
        ("roughness_tex", ctypes.c_int32),
        ("metallic_tex", ctypes.c_int32),
        ("emission_tex", ctypes.c_int32),
        ("alpha_tex", ctypes.c_int32),
        ("use_vcolor", ctypes.c_int32),
        ("use_obj_color", ctypes.c_int32),
    ]


class NarcBlenderRenderConfig(ctypes.Structure):
    _fields_ = [
        ("view_proj_col_major", ctypes.c_float * 16),
        ("inv_view_proj_col_major", ctypes.c_float * 16),
        ("camera_pos", ctypes.c_float * 3),
        ("exposure", ctypes.c_float),
        ("sky_horizon", ctypes.c_float * 3),
        ("sky_strength", ctypes.c_float),
        ("sky_zenith", ctypes.c_float * 3),
        ("gi_intensity", ctypes.c_float),
        ("render_mode", ctypes.c_uint32),
        ("demodulate", ctypes.c_uint32),
        ("shadows_enabled", ctypes.c_uint32),
        ("split_screen", ctypes.c_uint32),
        ("split_x", ctypes.c_float),
        ("heatmap_gain", ctypes.c_float),
        ("ref_spp", ctypes.c_uint32),
        ("bake_spp", ctypes.c_uint32),
        ("frame_seed", ctypes.c_uint32),
        ("ao_enabled", ctypes.c_uint32),
        ("ao_strength", ctypes.c_float),
        ("shadow_samples", ctypes.c_uint32),
        ("accum_count", ctypes.c_uint32),
        ("pad", ctypes.c_uint32),
    ]


class NarcBlenderStats(ctypes.Structure):
    _fields_ = [
        ("last_frame_ms", ctypes.c_float),
        ("last_bake_ms", ctypes.c_float),
        ("cache_vram_mb", ctypes.c_float),
        ("triangle_count", ctypes.c_uint32),
        ("bvh_node_count", ctypes.c_uint32),
        ("light_count", ctypes.c_uint32),
        ("gpu_timestamps_used", ctypes.c_uint32),
        ("texture_count", ctypes.c_uint32),
        ("accum_samples", ctypes.c_uint32),
        ("draw_calls", ctypes.c_uint32),
    ]


def _find_dylib() -> Path:
    here = Path(__file__).resolve().parent
    candidates = [
        here / "libnarc_blender.dylib",
        here.parent.parent / "target" / "release" / "libnarc_blender.dylib",
        Path("/Users/infinition/Coding/NARC/target/release/libnarc_blender.dylib"),
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(
        "libnarc_blender.dylib not found. Build with: cargo build --release -p narc-blender"
    )


class NarcEngineHandle:
    _instance = None

    @classmethod
    def get(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @classmethod
    def shutdown(cls):
        if cls._instance is not None:
            cls._instance.destroy()
            cls._instance = None

    def __init__(self):
        lib_path = _find_dylib()
        self.lib = ctypes.CDLL(str(lib_path))
        self._bind_signatures()
        self.ptr = self.lib.narc_blender_create()
        if not self.ptr:
            raise RuntimeError("Failed to initialize Metal GPU device in libnarc_blender.dylib")
        self.scene_synced = False
        self.accum_count = 0
        self.lock = threading.RLock()

    def _bind_signatures(self):
        c_vp = ctypes.c_void_p
        c_f = ctypes.c_float
        c_u32 = ctypes.c_uint32
        c_i32 = ctypes.c_int32
        c_fp = ctypes.POINTER(ctypes.c_float)
        c_u32p = ctypes.POINTER(ctypes.c_uint32)
        c_u8p = ctypes.POINTER(ctypes.c_uint8)

        self.lib.narc_blender_create.argtypes = []
        self.lib.narc_blender_create.restype = c_vp

        self.lib.narc_blender_destroy.argtypes = [c_vp]
        self.lib.narc_blender_destroy.restype = None

        self.lib.narc_blender_begin_scene.argtypes = [c_vp]
        self.lib.narc_blender_begin_scene.restype = None

        self.lib.narc_blender_push_color_texture.argtypes = [c_vp, c_u32, c_u32, c_u8p]
        self.lib.narc_blender_push_color_texture.restype = c_i32

        self.lib.narc_blender_push_data_texture.argtypes = [c_vp, c_u32, c_u32, c_u8p]
        self.lib.narc_blender_push_data_texture.restype = c_i32

        self.lib.narc_blender_set_env_hdri.argtypes = [c_vp, c_u32, c_u32, c_fp]
        self.lib.narc_blender_set_env_hdri.restype = None

        self.lib.narc_blender_push_material.argtypes = [c_vp, ctypes.POINTER(NarcMaterialDesc)]
        self.lib.narc_blender_push_material.restype = c_u32

        self.lib.narc_blender_push_mesh_data.argtypes = [
            c_vp, c_fp, c_fp, c_fp, c_fp, c_u32, c_u32p, c_u32
        ]
        self.lib.narc_blender_push_mesh_data.restype = c_i32

        self.lib.narc_blender_push_mesh_instance.argtypes = [
            c_vp, c_i32, c_u32, c_fp, c_f, c_f, c_f
        ]
        self.lib.narc_blender_push_mesh_instance.restype = None

        self.lib.narc_blender_clear_lights.argtypes = [c_vp]
        self.lib.narc_blender_clear_lights.restype = None

        self.lib.narc_blender_push_light.argtypes = [
            c_vp, c_u32,
            c_f, c_f, c_f,
            c_f, c_f, c_f,
            c_f, c_f, c_f,
            c_f, c_f, c_f, c_f,
        ]
        self.lib.narc_blender_push_light.restype = None

        self.lib.narc_blender_upload_lights.argtypes = [c_vp]
        self.lib.narc_blender_upload_lights.restype = None

        self.lib.narc_blender_commit_scene_and_bake.argtypes = [
            c_vp, c_f, c_f, c_f, c_f, c_f, c_f, c_f, c_f, c_u32,
        ]
        self.lib.narc_blender_commit_scene_and_bake.restype = None

        self.lib.narc_blender_rebake_cascades.argtypes = [
            c_vp, c_f, c_f, c_f, c_f, c_f, c_f, c_f, c_f, c_u32,
        ]
        self.lib.narc_blender_rebake_cascades.restype = None

        self.lib.narc_blender_render_rgba8.argtypes = [
            c_vp, c_u32, c_u32,
            ctypes.POINTER(NarcBlenderRenderConfig),
            c_u8p, c_u32,
        ]
        self.lib.narc_blender_render_rgba8.restype = None

        self.lib.narc_blender_get_stats.argtypes = [
            c_vp, ctypes.POINTER(NarcBlenderStats),
        ]
        self.lib.narc_blender_get_stats.restype = None

        self.lib.narc_blender_set_material_graphs.argtypes = [c_vp, c_u8p, c_u32]
        self.lib.narc_blender_set_material_graphs.restype = None

        self.lib.narc_blender_set_world_graph.argtypes = [c_vp, c_u8p, c_u32]
        self.lib.narc_blender_set_world_graph.restype = None

        self.lib.narc_blender_readback_hdr_passes.argtypes = [
            c_vp, c_fp, c_u32, c_fp, c_u32, c_fp, c_u32
        ]
        self.lib.narc_blender_readback_hdr_passes.restype = None

        self.lib.narc_blender_export_bundle.argtypes = [c_vp, c_u8p, c_u32]
        self.lib.narc_blender_export_bundle.restype = c_i32

    def destroy(self):
        if self.ptr:
            self.lib.narc_blender_destroy(self.ptr)
            self.ptr = None

    def begin_scene(self):
        self.lib.narc_blender_begin_scene(self.ptr)

    def push_color_texture(self, width: int, height: int, rgba8: np.ndarray) -> int:
        arr = np.ascontiguousarray(rgba8, dtype=np.uint8)
        return int(
            self.lib.narc_blender_push_color_texture(
                self.ptr, int(width), int(height), arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
            )
        )

    def push_data_texture(self, width: int, height: int, rgba8: np.ndarray) -> int:
        arr = np.ascontiguousarray(rgba8, dtype=np.uint8)
        return int(
            self.lib.narc_blender_push_data_texture(
                self.ptr, int(width), int(height), arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
            )
        )

    def set_env_hdri(self, width: int, height: int, rgba32f: np.ndarray):
        arr = np.ascontiguousarray(rgba32f, dtype=np.float32)
        self.lib.narc_blender_set_env_hdri(
            self.ptr, int(width), int(height), arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        )

    def push_material(self, desc: NarcMaterialDesc) -> int:
        return int(self.lib.narc_blender_push_material(self.ptr, ctypes.byref(desc)))

    def push_mesh_data(
        self,
        positions: np.ndarray,
        normals: np.ndarray,
        uvs: np.ndarray,
        indices: np.ndarray,
        colors: np.ndarray = None,
    ) -> int:
        pos_c = np.ascontiguousarray(positions, dtype=np.float32)
        nrm_c = np.ascontiguousarray(normals, dtype=np.float32)
        idx_c = np.ascontiguousarray(indices, dtype=np.uint32)
        vcount = pos_c.size // 3
        if vcount == 0 or idx_c.size < 3:
            return -1
        if uvs is not None and uvs.size >= vcount * 2:
            uv_c = np.ascontiguousarray(uvs, dtype=np.float32)
            uv_ptr = uv_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        else:
            uv_ptr = ctypes.POINTER(ctypes.c_float)()
        if colors is not None and colors.size >= vcount * 4:
            col_c = np.ascontiguousarray(colors, dtype=np.float32)
            col_ptr = col_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        else:
            col_ptr = ctypes.POINTER(ctypes.c_float)()
        return int(
            self.lib.narc_blender_push_mesh_data(
                self.ptr,
                pos_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                nrm_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                uv_ptr,
                col_ptr,
                vcount,
                idx_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                idx_c.size,
            )
        )

    def push_mesh_instance(
        self, mesh_id: int, mat_id: int, model_col_major: np.ndarray, obj_color=(1.0, 1.0, 1.0)
    ):
        m = np.ascontiguousarray(model_col_major, dtype=np.float32)
        self.lib.narc_blender_push_mesh_instance(
            self.ptr,
            int(mesh_id),
            int(mat_id),
            m.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            float(obj_color[0]),
            float(obj_color[1]),
            float(obj_color[2]),
        )

    def clear_lights(self):
        self.lib.narc_blender_clear_lights(self.ptr)

    def push_light(
        self,
        kind: int,
        pos,
        direction,
        color,
        power: float,
        radius: float,
        spot_cos_outer: float,
        spot_cos_inner: float,
    ):
        self.lib.narc_blender_push_light(
            self.ptr,
            int(kind),
            float(pos[0]), float(pos[1]), float(pos[2]),
            float(direction[0]), float(direction[1]), float(direction[2]),
            float(color[0]), float(color[1]), float(color[2]),
            float(power), float(radius),
            float(spot_cos_outer), float(spot_cos_inner),
        )

    def upload_lights(self):
        self.lib.narc_blender_upload_lights(self.ptr)

    def commit_scene_and_bake(
        self, sky_horizon, sky_zenith, sky_strength: float, gi_intensity: float, bake_spp: int
    ):
        self.lib.narc_blender_commit_scene_and_bake(
            self.ptr,
            float(sky_horizon[0]), float(sky_horizon[1]), float(sky_horizon[2]),
            float(sky_zenith[0]), float(sky_zenith[1]), float(sky_zenith[2]),
            float(sky_strength), float(gi_intensity), int(bake_spp),
        )
        self.scene_synced = True
        self.accum_count = 0

    def rebake_cascades(
        self, sky_horizon, sky_zenith, sky_strength: float, gi_intensity: float, bake_spp: int
    ):
        self.lib.narc_blender_rebake_cascades(
            self.ptr,
            float(sky_horizon[0]), float(sky_horizon[1]), float(sky_horizon[2]),
            float(sky_zenith[0]), float(sky_zenith[1]), float(sky_zenith[2]),
            float(sky_strength), float(gi_intensity), int(bake_spp),
        )
        self.accum_count = 0

    def render_rgba8(self, width: int, height: int, cfg: NarcBlenderRenderConfig, out_buf: np.ndarray):
        self.lib.narc_blender_render_rgba8(
            self.ptr,
            int(width),
            int(height),
            ctypes.byref(cfg),
            out_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            int(out_buf.nbytes),
        )

    def get_stats(self) -> NarcBlenderStats:
        stats = NarcBlenderStats()
        self.lib.narc_blender_get_stats(self.ptr, ctypes.byref(stats))
        return stats

    def set_material_graphs(self, json_str: str):
        if not json_str:
            self.lib.narc_blender_set_material_graphs(self.ptr, None, 0)
            return
        raw = json_str.encode("utf-8")
        buf = (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)
        self.lib.narc_blender_set_material_graphs(self.ptr, buf, len(raw))

    def set_world_graph(self, json_str: str):
        if not json_str:
            self.lib.narc_blender_set_world_graph(self.ptr, None, 0)
            return
        raw = json_str.encode("utf-8")
        buf = (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)
        self.lib.narc_blender_set_world_graph(self.ptr, buf, len(raw))

    def readback_hdr_passes(
        self, hdr_rgba32f: np.ndarray, depth_f32: np.ndarray = None, normal_rgb32f: np.ndarray = None
    ):
        hdr_c = np.ascontiguousarray(hdr_rgba32f, dtype=np.float32)
        d_ptr = ctypes.POINTER(ctypes.c_float)()
        d_len = 0
        if depth_f32 is not None:
            d_ptr = depth_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            d_len = int(depth_f32.size)
        n_ptr = ctypes.POINTER(ctypes.c_float)()
        n_len = 0
        if normal_rgb32f is not None:
            n_ptr = normal_rgb32f.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            n_len = int(normal_rgb32f.size)
        self.lib.narc_blender_readback_hdr_passes(
            self.ptr,
            hdr_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(hdr_c.size),
            d_ptr,
            d_len,
            n_ptr,
            n_len,
        )
        if hdr_c is not hdr_rgba32f:
            hdr_rgba32f[...] = hdr_c

    def export_bundle(self, dir_path: str) -> bool:
        raw = dir_path.encode("utf-8")
        buf = (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)
        return int(self.lib.narc_blender_export_bundle(self.ptr, buf, len(raw))) == 0
