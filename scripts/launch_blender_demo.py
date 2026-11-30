import bpy

# Ensure the NARC-RC add-on is enabled and launch directly into the GI test scene in Rendered mode
bpy.ops.preferences.addon_enable(module="narc_rc_engine")
bpy.ops.wm.save_userpref()
bpy.ops.narc_rc.create_demo_scene()

for area in bpy.context.screen.areas:
    if area.type == "VIEW_3D":
        for space in area.spaces:
            if space.type == "VIEW_3D":
                space.region_3d.view_perspective = "CAMERA"
                space.shading.type = "RENDERED"

