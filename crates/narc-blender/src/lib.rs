pub mod bvh;
pub mod engine;
pub mod mesh;
pub mod types;

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;
use std::sync::Mutex;

use engine::BlenderNarcEngine;
use types::{NarcBlenderRenderConfig, NarcBlenderStats, NarcMaterialDesc};

/// Thread-safe FFI handle: Blender invokes view_draw on the UI thread and F12 render()
/// on a background worker thread concurrently. Serializing access via Mutex prevents
/// concurrent wgpu buffer mapping races.
pub struct LockedBlenderEngine {
    inner: Mutex<BlenderNarcEngine>,
}

fn with_engine<R: Copy, F: FnOnce(&mut BlenderNarcEngine) -> R>(
    ptr: *mut LockedBlenderEngine,
    default: R,
    f: F,
) -> R {
    catch_unwind(AssertUnwindSafe(|| {
        let Some(locked) = (unsafe { ptr.as_ref() }) else {
            return default;
        };
        let Ok(mut guard) = locked.inner.lock() else {
            return default;
        };
        f(&mut guard)
    }))
    .unwrap_or(default)
}

#[no_mangle]
pub extern "C" fn narc_blender_create() -> *mut LockedBlenderEngine {
    catch_unwind(|| match BlenderNarcEngine::new() {
        Ok(eng) => Box::into_raw(Box::new(LockedBlenderEngine {
            inner: Mutex::new(eng),
        })),
        Err(e) => {
            eprintln!("[narc-blender] init error: {}", e);
            std::ptr::null_mut()
        }
    })
    .unwrap_or(std::ptr::null_mut())
}

#[no_mangle]
pub unsafe extern "C" fn narc_blender_destroy(ptr: *mut LockedBlenderEngine) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !ptr.is_null() {
            drop(Box::from_raw(ptr));
        }
    }));
}

#[no_mangle]
pub unsafe extern "C" fn narc_blender_begin_scene(ptr: *mut LockedBlenderEngine) {
    with_engine(ptr, (), |eng| eng.begin_scene());
}

#[no_mangle]
pub unsafe extern "C" fn narc_blender_push_color_texture(
    ptr: *mut LockedBlenderEngine,
    width: u32,
    height: u32,
    rgba8_ptr: *const u8,
) -> i32 {
    if rgba8_ptr.is_null() || width == 0 || height == 0 {
        return -1;
    }
    let data = slice::from_raw_parts(rgba8_ptr, (width as usize) * (height as usize) * 4);
    with_engine(ptr, -1, |eng| eng.push_color_texture(width, height, data))
}

#[no_mangle]
pub unsafe extern "C" fn narc_blender_push_data_texture(
    ptr: *mut LockedBlenderEngine,
    width: u32,
    height: u32,
    rgba8_ptr: *const u8,
) -> i32 {
    if rgba8_ptr.is_null() || width == 0 || height == 0 {
        return -1;
    }
    let data = slice::from_raw_parts(rgba8_ptr, (width as usize) * (height as usize) * 4);
    with_engine(ptr, -1, |eng| eng.push_data_texture(width, height, data))
}

#[no_mangle]
pub unsafe extern "C" fn narc_blender_set_env_hdri(
    ptr: *mut LockedBlenderEngine,
    width: u32,
    height: u32,
    rgba32f_ptr: *const f32,
) {
    if rgba32f_ptr.is_null() || width == 0 || height == 0 {
        return;
    }
    let data = slice::from_raw_parts(rgba32f_ptr, (width as usize) * (height as usize) * 4);
    with_engine(ptr, (), |eng| eng.set_env_hdri(width, height, data));
}

#[no_mangle]
pub unsafe extern "C" fn narc_blender_push_material(
    ptr: *mut LockedBlenderEngine,
    mat_ptr: *const NarcMaterialDesc,
) -> u32 {
    if mat_ptr.is_null() {
        return 0;
    }
    let desc = &*mat_ptr;
    with_engine(ptr, 0, |eng| eng.push_material(desc))
}

#[no_mangle]
pub unsafe extern "C" fn narc_blender_push_mesh_data(
    ptr: *mut LockedBlenderEngine,
    positions_ptr: *const f32,
    normals_ptr: *const f32,
    uvs_ptr: *const f32,
    colors_ptr: *const f32,
    vert_count: u32,
    indices_ptr: *const u32,
    index_count: u32,
) -> i32 {
    if positions_ptr.is_null()
        || normals_ptr.is_null()
        || indices_ptr.is_null()
        || vert_count == 0
        || index_count < 3
    {
        return -1;
    }
    let vc = vert_count as usize;
    let ic = index_count as usize;
    let positions = slice::from_raw_parts(positions_ptr, vc * 3);
    let normals = slice::from_raw_parts(normals_ptr, vc * 3);
    let uvs = if uvs_ptr.is_null() {
        &[]
    } else {
        slice::from_raw_parts(uvs_ptr, vc * 2)
    };
    let colors = if colors_ptr.is_null() {
        &[]
    } else {
        slice::from_raw_parts(colors_ptr, vc * 4)
    };
    let indices = slice::from_raw_parts(indices_ptr, ic);
    with_engine(ptr, -1, |eng| {
        eng.push_mesh_data(positions, normals, uvs, colors, indices)
    })
}

#[no_mangle]
pub unsafe extern "C" fn narc_blender_push_mesh_instance(
    ptr: *mut LockedBlenderEngine,
    mesh_id: i32,
    mat_id: u32,
    model_col_major_ptr: *const f32,
    obj_r: f32,
    obj_g: f32,
    obj_b: f32,
) {
    if model_col_major_ptr.is_null() {
        return;
    }
    let arr: &[f32; 16] = &*(model_col_major_ptr as *const [f32; 16]);
    with_engine(ptr, (), |eng| {
        eng.push_mesh_instance(mesh_id, mat_id, arr, [obj_r, obj_g, obj_b])
    });
}

#[no_mangle]
pub unsafe extern "C" fn narc_blender_clear_lights(ptr: *mut LockedBlenderEngine) {
    with_engine(ptr, (), |eng| eng.clear_lights());
}

#[no_mangle]
pub unsafe extern "C" fn narc_blender_push_light(
    ptr: *mut LockedBlenderEngine,
    kind: u32,
    px: f32,
    py: f32,
    pz: f32,
    dx: f32,
    dy: f32,
    dz: f32,
    cr: f32,
    cg: f32,
    cb: f32,
    power: f32,
    radius: f32,
    spot_cos_outer: f32,
    spot_cos_inner: f32,
) {
    with_engine(ptr, (), |eng| {
        eng.push_light(
            kind,
            [px, py, pz],
            [dx, dy, dz],
            [cr, cg, cb],
            power,
            radius,
            spot_cos_outer,
            spot_cos_inner,
        );
    });
}

#[no_mangle]
pub unsafe extern "C" fn narc_blender_upload_lights(ptr: *mut LockedBlenderEngine) {
    with_engine(ptr, (), |eng| eng.upload_lights());
}

#[no_mangle]
pub unsafe extern "C" fn narc_blender_commit_scene_and_bake(
    ptr: *mut LockedBlenderEngine,
    sky_h_r: f32,
    sky_h_g: f32,
    sky_h_b: f32,
    sky_z_r: f32,
    sky_z_g: f32,
    sky_z_b: f32,
    sky_strength: f32,
    gi_intensity: f32,
    bake_spp: u32,
) {
    with_engine(ptr, (), |eng| {
        eng.commit_scene_and_bake(
            [sky_h_r, sky_h_g, sky_h_b],
            [sky_z_r, sky_z_g, sky_z_b],
            sky_strength,
            gi_intensity,
            bake_spp,
        );
    });
}

#[no_mangle]
pub unsafe extern "C" fn narc_blender_rebake_cascades(
    ptr: *mut LockedBlenderEngine,
    sky_h_r: f32,
    sky_h_g: f32,
    sky_h_b: f32,
    sky_z_r: f32,
    sky_z_g: f32,
    sky_z_b: f32,
    sky_strength: f32,
    gi_intensity: f32,
    bake_spp: u32,
) {
    with_engine(ptr, (), |eng| {
        eng.rebake_cascades_only(
            [sky_h_r, sky_h_g, sky_h_b],
            [sky_z_r, sky_z_g, sky_z_b],
            sky_strength,
            gi_intensity,
            bake_spp,
        );
    });
}

#[no_mangle]
pub unsafe extern "C" fn narc_blender_render_rgba8(
    ptr: *mut LockedBlenderEngine,
    width: u32,
    height: u32,
    cfg_ptr: *const NarcBlenderRenderConfig,
    out_ptr: *mut u8,
    out_len: u32,
) {
    if cfg_ptr.is_null() || out_ptr.is_null() {
        return;
    }
    let cfg = &*cfg_ptr;
    let out_slice = slice::from_raw_parts_mut(out_ptr, out_len as usize);
    with_engine(ptr, (), |eng| {
        eng.render_rgba8(width, height, cfg, out_slice);
    });
}

#[no_mangle]
pub unsafe extern "C" fn narc_blender_get_stats(
    ptr: *mut LockedBlenderEngine,
    out_stats: *mut NarcBlenderStats,
) {
    if out_stats.is_null() {
        return;
    }
    let out = &mut *out_stats;
    with_engine(ptr, (), |eng| {
        *out = eng.stats();
    });
}
