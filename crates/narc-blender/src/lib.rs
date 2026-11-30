pub mod bvh;
pub mod engine;
pub mod types;

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;

use engine::BlenderNarcEngine;
use types::{NarcBlenderRenderConfig, NarcBlenderStats};

#[no_mangle]
pub extern "C" fn narc_blender_create() -> *mut BlenderNarcEngine {
    catch_unwind(|| match BlenderNarcEngine::new() {
        Ok(eng) => Box::into_raw(Box::new(eng)),
        Err(e) => {
            eprintln!("[narc-blender] init error: {}", e);
            std::ptr::null_mut()
        }
    })
    .unwrap_or(std::ptr::null_mut())
}

#[no_mangle]
pub unsafe extern "C" fn narc_blender_destroy(ptr: *mut BlenderNarcEngine) {
    if !ptr.is_null() {
        drop(Box::from_raw(ptr));
    }
}

#[no_mangle]
pub unsafe extern "C" fn narc_blender_begin_scene(ptr: *mut BlenderNarcEngine) {
    if let Some(eng) = ptr.as_mut() {
        eng.begin_scene();
    }
}

#[no_mangle]
pub unsafe extern "C" fn narc_blender_push_triangles(
    ptr: *mut BlenderNarcEngine,
    positions_ptr: *const f32,
    normals_ptr: *const f32,
    tri_count: u32,
    base_r: f32,
    base_g: f32,
    base_b: f32,
    roughness: f32,
    metallic: f32,
    emis_r: f32,
    emis_g: f32,
    emis_b: f32,
) {
    let Some(eng) = ptr.as_mut() else {
        return;
    };
    if positions_ptr.is_null() || normals_ptr.is_null() || tri_count == 0 {
        return;
    }
    let float_len = (tri_count as usize) * 9;
    let positions = slice::from_raw_parts(positions_ptr, float_len);
    let normals = slice::from_raw_parts(normals_ptr, float_len);
    eng.push_triangles(
        positions,
        normals,
        [base_r, base_g, base_b],
        roughness,
        metallic,
        [emis_r, emis_g, emis_b],
    );
}

#[no_mangle]
pub unsafe extern "C" fn narc_blender_clear_lights(ptr: *mut BlenderNarcEngine) {
    if let Some(eng) = ptr.as_mut() {
        eng.clear_lights();
    }
}

#[no_mangle]
pub unsafe extern "C" fn narc_blender_push_light(
    ptr: *mut BlenderNarcEngine,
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
    if let Some(eng) = ptr.as_mut() {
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
    }
}

#[no_mangle]
pub unsafe extern "C" fn narc_blender_upload_lights(ptr: *mut BlenderNarcEngine) {
    if let Some(eng) = ptr.as_mut() {
        eng.upload_lights();
    }
}

#[no_mangle]
pub unsafe extern "C" fn narc_blender_commit_scene_and_bake(
    ptr: *mut BlenderNarcEngine,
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
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if let Some(eng) = ptr.as_mut() {
            eng.commit_scene_and_bake(
                [sky_h_r, sky_h_g, sky_h_b],
                [sky_z_r, sky_z_g, sky_z_b],
                sky_strength,
                gi_intensity,
                bake_spp,
            );
        }
    }));
}

#[no_mangle]
pub unsafe extern "C" fn narc_blender_rebake_cascades(
    ptr: *mut BlenderNarcEngine,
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
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if let Some(eng) = ptr.as_mut() {
            eng.rebake_cascades_only(
                [sky_h_r, sky_h_g, sky_h_b],
                [sky_z_r, sky_z_g, sky_z_b],
                sky_strength,
                gi_intensity,
                bake_spp,
            );
        }
    }));
}

#[no_mangle]
pub unsafe extern "C" fn narc_blender_render_rgba8(
    ptr: *mut BlenderNarcEngine,
    width: u32,
    height: u32,
    cfg_ptr: *const NarcBlenderRenderConfig,
    out_ptr: *mut u8,
    out_len: u32,
) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let Some(eng) = ptr.as_mut() else {
            return;
        };
        if cfg_ptr.is_null() || out_ptr.is_null() {
            return;
        }
        let cfg = &*cfg_ptr;
        let out_slice = slice::from_raw_parts_mut(out_ptr, out_len as usize);
        eng.render_rgba8(width, height, cfg, out_slice);
    }));
}

#[no_mangle]
pub unsafe extern "C" fn narc_blender_get_stats(
    ptr: *mut BlenderNarcEngine,
    out_stats: *mut NarcBlenderStats,
) {
    if let (Some(eng), Some(out)) = (ptr.as_ref(), out_stats.as_mut()) {
        *out = eng.stats();
    }
}
