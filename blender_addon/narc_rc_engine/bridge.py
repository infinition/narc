import ctypes
from pathlib import Path
import numpy as np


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
        ("pad", ctypes.c_uint32),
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
        self.last_geom_hash = None
        self.last_light_hash = None

    def _bind_signatures(self):
        c_void_p = ctypes.c_void_p
        c_f = ctypes.c_float
        c_u32 = ctypes.c_uint32
        c_fp = ctypes.POINTER(ctypes.c_float)
        c_u8p = ctypes.POINTER(ctypes.c_uint8)

        self.lib.narc_blender_create.argtypes = []
        self.lib.narc_blender_create.restype = c_void_p

        self.lib.narc_blender_destroy.argtypes = [c_void_p]
        self.lib.narc_blender_destroy.restype = None

        self.lib.narc_blender_begin_scene.argtypes = [c_void_p]
        self.lib.narc_blender_begin_scene.restype = None

        self.lib.narc_blender_push_triangles.argtypes = [
            c_void_p, c_fp, c_fp, c_u32,
            c_f, c_f, c_f, c_f, c_f, c_f, c_f, c_f,
        ]
        self.lib.narc_blender_push_triangles.restype = None

        self.lib.narc_blender_clear_lights.argtypes = [c_void_p]
        self.lib.narc_blender_clear_lights.restype = None

        self.lib.narc_blender_push_light.argtypes = [
            c_void_p, c_u32,
            c_f, c_f, c_f,
            c_f, c_f, c_f,
            c_f, c_f, c_f,
            c_f, c_f, c_f, c_f,
        ]
        self.lib.narc_blender_push_light.restype = None

        self.lib.narc_blender_upload_lights.argtypes = [c_void_p]
        self.lib.narc_blender_upload_lights.restype = None

        self.lib.narc_blender_commit_scene_and_bake.argtypes = [
            c_void_p, c_f, c_f, c_f, c_f, c_f, c_f, c_f, c_f, c_u32,
        ]
        self.lib.narc_blender_commit_scene_and_bake.restype = None

        self.lib.narc_blender_rebake_cascades.argtypes = [
            c_void_p, c_f, c_f, c_f, c_f, c_f, c_f, c_f, c_f, c_u32,
        ]
        self.lib.narc_blender_rebake_cascades.restype = None

        self.lib.narc_blender_render_rgba8.argtypes = [
            c_void_p, c_u32, c_u32,
            ctypes.POINTER(NarcBlenderRenderConfig),
            c_u8p, c_u32,
        ]
        self.lib.narc_blender_render_rgba8.restype = None

        self.lib.narc_blender_get_stats.argtypes = [
            c_void_p, ctypes.POINTER(NarcBlenderStats),
        ]
        self.lib.narc_blender_get_stats.restype = None

    def destroy(self):
        if self.ptr:
            self.lib.narc_blender_destroy(self.ptr)
            self.ptr = None

    def begin_scene(self):
        self.lib.narc_blender_begin_scene(self.ptr)

    def push_triangles(
        self,
        positions: np.ndarray,
        normals: np.ndarray,
        base_color,
        roughness: float,
        metallic: float,
        emission,
    ):
        pos_c = np.ascontiguousarray(positions, dtype=np.float32)
        nrm_c = np.ascontiguousarray(normals, dtype=np.float32)
        tri_count = pos_c.size // 9
        if tri_count == 0:
            return
        self.lib.narc_blender_push_triangles(
            self.ptr,
            pos_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            nrm_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            tri_count,
            float(base_color[0]), float(base_color[1]), float(base_color[2]),
            float(roughness), float(metallic),
            float(emission[0]), float(emission[1]), float(emission[2]),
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

    def rebake_cascades(
        self, sky_horizon, sky_zenith, sky_strength: float, gi_intensity: float, bake_spp: int
    ):
        self.lib.narc_blender_rebake_cascades(
            self.ptr,
            float(sky_horizon[0]), float(sky_horizon[1]), float(sky_horizon[2]),
            float(sky_zenith[0]), float(sky_zenith[1]), float(sky_zenith[2]),
            float(sky_strength), float(gi_intensity), int(bake_spp),
        )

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
