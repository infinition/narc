import os
import sys
from pathlib import Path
import bpy

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
addon_parent = str(REPO_ROOT / "blender_addon")
if addon_parent not in sys.path:
    sys.path.insert(0, addon_parent)

import narc_rc_engine
narc_rc_engine.register()

bpy.ops.narc_rc.create_demo_scene()
scene = bpy.context.scene
scene.render.resolution_x = 1280
scene.render.resolution_y = 720
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"

os.makedirs(RESULTS_DIR, exist_ok=True)

# 1. Render NARC-RC (3D FP16 Cascades + 16-sample TAA + Soft Shadows + GTAO)
scene.narc_rc.render_mode = "NARC_RC"
scene.narc_rc.split_screen = False
scene.narc_rc.f12_samples = 16
scene.render.filepath = str(RESULTS_DIR / "blender_narc_rc.png")
bpy.ops.render.render(write_still=True)

eng = narc_rc_engine.bridge.NarcEngineHandle.get()
st_narc = eng.get_stats()
print(
    f"[NARC-RC] frame={st_narc.last_frame_ms:.3f} ms, bake={st_narc.last_bake_ms:.2f} ms, "
    f"vram={st_narc.cache_vram_mb:.2f} MiB, tris={st_narc.triangle_count}, draws={st_narc.draw_calls}, "
    f"tex={st_narc.texture_count}, bvh_nodes={st_narc.bvh_node_count}"
)

# 2. Render Reference (Live GPU BVH Path Tracer, 1 sample)
scene.narc_rc.render_mode = "REFERENCE"
scene.narc_rc.ref_spp = 12
scene.narc_rc.f12_samples = 1
scene.render.filepath = str(RESULTS_DIR / "blender_reference.png")
bpy.ops.render.render(write_still=True)
st_ref = eng.get_stats()
print(f"[REFERENCE] frame={st_ref.last_frame_ms:.3f} ms (speedup={st_ref.last_frame_ms / max(st_narc.last_frame_ms, 0.001):.2f}x)")

# 3. Render Split-Screen (Left=Ref, Right=NARC-RC)
scene.narc_rc.render_mode = "NARC_RC"
scene.narc_rc.split_screen = True
scene.narc_rc.split_x = 0.5
scene.narc_rc.f12_samples = 2
scene.render.filepath = str(RESULTS_DIR / "blender_split.png")
bpy.ops.render.render(write_still=True)

narc_rc_engine.unregister()
print("BLENDER_VERIFICATION_OK")
