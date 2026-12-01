use glam::{Vec2, Vec3};

use crate::types::{BlenderVertexGpu, TEX_ARRAY_SIZE};

/// Builds indexed BlenderVertexGpu array with per-vertex tangents, optional vertex colors, and local AABB.
pub fn build_indexed_vertices_with_tangents(
    positions: &[f32],
    normals: &[f32],
    uvs: &[f32],
    colors: &[f32],
    indices: &[u32],
) -> (Vec<BlenderVertexGpu>, Vec3, Vec3) {
    let vcount = positions.len() / 3;
    let mut tan1 = vec![Vec3::ZERO; vcount];
    let mut tan2 = vec![Vec3::ZERO; vcount];

    let has_uvs = uvs.len() >= vcount * 2;
    let has_colors = colors.len() >= vcount * 4;

    for tri in indices.chunks_exact(3) {
        let i0 = tri[0] as usize;
        let i1 = tri[1] as usize;
        let i2 = tri[2] as usize;
        if i0 >= vcount || i1 >= vcount || i2 >= vcount {
            continue;
        }
        let p0 = Vec3::new(positions[i0 * 3], positions[i0 * 3 + 1], positions[i0 * 3 + 2]);
        let p1 = Vec3::new(positions[i1 * 3], positions[i1 * 3 + 1], positions[i1 * 3 + 2]);
        let p2 = Vec3::new(positions[i2 * 3], positions[i2 * 3 + 1], positions[i2 * 3 + 2]);

        let (w0, w1, w2) = if has_uvs {
            (
                Vec2::new(uvs[i0 * 2], uvs[i0 * 2 + 1]),
                Vec2::new(uvs[i1 * 2], uvs[i1 * 2 + 1]),
                Vec2::new(uvs[i2 * 2], uvs[i2 * 2 + 1]),
            )
        } else {
            (Vec2::ZERO, Vec2::X, Vec2::Y)
        };

        let e1 = p1 - p0;
        let e2 = p2 - p0;
        let d1 = w1 - w0;
        let d2 = w2 - w0;
        let det = d1.x * d2.y - d2.x * d1.y;
        if det.abs() > 1e-8 {
            let inv = 1.0 / det;
            let sdir = (e1 * d2.y - e2 * d1.y) * inv;
            let tdir = (e2 * d1.x - e1 * d2.x) * inv;
            tan1[i0] += sdir;
            tan1[i1] += sdir;
            tan1[i2] += sdir;
            tan2[i0] += tdir;
            tan2[i1] += tdir;
            tan2[i2] += tdir;
        }
    }

    let mut bmin = Vec3::splat(f32::INFINITY);
    let mut bmax = Vec3::splat(f32::NEG_INFINITY);
    let mut out = Vec::with_capacity(vcount);
    for i in 0..vcount {
        let p = Vec3::new(positions[i * 3], positions[i * 3 + 1], positions[i * 3 + 2]);
        bmin = bmin.min(p);
        bmax = bmax.max(p);

        let n = if normals.len() >= (i + 1) * 3 {
            Vec3::new(normals[i * 3], normals[i * 3 + 1], normals[i * 3 + 2]).normalize_or_zero()
        } else {
            Vec3::Z
        };
        let n = if n.length_squared() < 1e-4 { Vec3::Z } else { n };
        let (u, v) = if has_uvs {
            (uvs[i * 2], uvs[i * 2 + 1])
        } else {
            (0.0, 0.0)
        };

        let t_raw = tan1[i] - n * n.dot(tan1[i]);
        let (t_vec, handedness) = if t_raw.length_squared() > 1e-6 {
            let t_norm = t_raw.normalize();
            let sign = if n.cross(t_norm).dot(tan2[i]) < 0.0 {
                -1.0
            } else {
                1.0
            };
            (t_norm, sign)
        } else {
            let up = if n.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
            (up.cross(n).normalize_or_zero(), 1.0)
        };

        let col = if has_colors {
            [
                colors[i * 4],
                colors[i * 4 + 1],
                colors[i * 4 + 2],
                colors[i * 4 + 3],
            ]
        } else {
            [1.0, 1.0, 1.0, 1.0]
        };

        out.push(BlenderVertexGpu {
            pos_u: [p.x, p.y, p.z, u],
            normal_v: [n.x, n.y, n.z, v],
            tangent: [t_vec.x, t_vec.y, t_vec.z, handedness],
            color: col,
        });
    }
    if vcount == 0 {
        bmin = Vec3::ZERO;
        bmax = Vec3::ZERO;
    }
    (out, bmin, bmax)
}

/// Fast bilinear resize of an arbitrary RGBA8 Blender image to TEX_ARRAY_SIZE x TEX_ARRAY_SIZE.
/// Also flips V vertically from Blender's bottom-up image storage to standard top-down UV lookup.
pub fn resample_rgba8_to_layer(src: &[u8], src_w: u32, src_h: u32) -> Vec<u8> {
    let dst_size = TEX_ARRAY_SIZE as usize;
    let byte_len = dst_size * dst_size * 4;
    if src_w == TEX_ARRAY_SIZE && src_h == TEX_ARRAY_SIZE && src.len() >= byte_len {
        return src[..byte_len].to_vec();
    }
    let mut dst = vec![255u8; byte_len];
    if src_w == 0 || src_h == 0 || src.len() < (src_w as usize * src_h as usize * 4) {
        return dst;
    }

    let sw = src_w as usize;
    let sh = src_h as usize;

    for dy in 0..dst_size {
        // Flip Y so UV v=0 (bottom in Blender) samples correctly with standard WGSL UV (u, 1-v)
        let fy = ((dy as f32 + 0.5) / dst_size as f32) * (sh as f32) - 0.5;
        let y0 = (fy.floor() as isize).clamp(0, sh as isize - 1) as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let wy = (fy - fy.floor()).clamp(0.0, 1.0);

        for dx in 0..dst_size {
            let fx = ((dx as f32 + 0.5) / dst_size as f32) * (sw as f32) - 0.5;
            let x0 = (fx.floor() as isize).clamp(0, sw as isize - 1) as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let wx = (fx - fx.floor()).clamp(0.0, 1.0);

            let i00 = (y0 * sw + x0) * 4;
            let i10 = (y0 * sw + x1) * 4;
            let i01 = (y1 * sw + x0) * 4;
            let i11 = (y1 * sw + x1) * 4;
            let out_i = (dy * dst_size + dx) * 4;

            for c in 0..4 {
                let c00 = src[i00 + c] as f32;
                let c10 = src[i10 + c] as f32;
                let c01 = src[i01 + c] as f32;
                let c11 = src[i11 + c] as f32;
                let top = c00 + (c10 - c00) * wx;
                let bot = c01 + (c11 - c01) * wx;
                let val = top + (bot - top) * wy;
                dst[out_i + c] = val.clamp(0.0, 255.0) as u8;
            }
        }
    }

    dst
}
