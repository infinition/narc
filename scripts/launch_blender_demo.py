import bpy

# Ensure the NARC-RC add-on is enabled and launch directly into the GI test scene in Rendered mode
bpy.ops.preferences.addon_enable(module="narc_rc_engine")
bpy.ops.wm.save_userpref()
bpy.ops.narc_rc.create_demo_scene()
