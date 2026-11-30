use glam::Vec3;

use crate::types::{BvhNodeGpu, BvhTriGpu};

const MAX_LEAF_TRIS: usize = 4;
const MAX_DEPTH: usize = 24;

#[derive(Clone, Copy)]
struct TriBounds {
    aabb_min: Vec3,
    aabb_max: Vec3,
    centroid: Vec3,
    tri: BvhTriGpu,
}

fn build_recursive(
    items: &mut [TriBounds],
    nodes: &mut Vec<BvhNodeGpu>,
    out_tris: &mut Vec<BvhTriGpu>,
    node_idx: usize,
    depth: usize,
) {
    let mut bmin = Vec3::splat(f32::INFINITY);
    let mut bmax = Vec3::splat(f32::NEG_INFINITY);
    let mut cmin = Vec3::splat(f32::INFINITY);
    let mut cmax = Vec3::splat(f32::NEG_INFINITY);

    for it in items.iter() {
        bmin = bmin.min(it.aabb_min);
        bmax = bmax.max(it.aabb_max);
        cmin = cmin.min(it.centroid);
        cmax = cmax.max(it.centroid);
    }

    // Pad slightly against zero-thickness planar geometry
    let eps = Vec3::splat(1e-4);
    bmin -= eps;
    bmax += eps;

    let extent = cmax - cmin;
    let axis = if extent.x >= extent.y && extent.x >= extent.z {
        0
    } else if extent.y >= extent.z {
        1
    } else {
        2
    };

    if items.len() <= MAX_LEAF_TRIS || depth >= MAX_DEPTH || extent[axis] < 1e-5 {
        let first = out_tris.len() as u32;
        for it in items.iter() {
            out_tris.push(it.tri);
        }
        nodes[node_idx] = BvhNodeGpu {
            aabb_min: bmin.to_array(),
            left_or_first: first,
            aabb_max: bmax.to_array(),
            tri_count: items.len() as u32,
        };
        return;
    }

    let mid = items.len() / 2;
    items.select_nth_unstable_by(mid, |a, b| {
        a.centroid[axis]
            .partial_cmp(&b.centroid[axis])
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let left_idx = nodes.len();
    nodes.push(BvhNodeGpu {
        aabb_min: [0.0; 3],
        left_or_first: 0,
        aabb_max: [0.0; 3],
        tri_count: 0,
    });
    nodes.push(BvhNodeGpu {
        aabb_min: [0.0; 3],
        left_or_first: 0,
        aabb_max: [0.0; 3],
        tri_count: 0,
    });

    nodes[node_idx] = BvhNodeGpu {
        aabb_min: bmin.to_array(),
        left_or_first: left_idx as u32,
        aabb_max: bmax.to_array(),
        tri_count: 0,
    };

    let (left_slice, right_slice) = items.split_at_mut(mid);
    build_recursive(left_slice, nodes, out_tris, left_idx, depth + 1);
    build_recursive(right_slice, nodes, out_tris, left_idx + 1, depth + 1);
}

/// Builds a compact linear BVH over arbitrary Blender scene triangles.
/// Returns (nodes, ordered_tris, world_aabb_min, world_aabb_max).
pub fn build_scene_bvh(tris: &[BvhTriGpu]) -> (Vec<BvhNodeGpu>, Vec<BvhTriGpu>, Vec3, Vec3) {
    if tris.is_empty() {
        let dummy_node = BvhNodeGpu {
            aabb_min: [-5.0, -5.0, -5.0],
            left_or_first: 0,
            aabb_max: [5.0, 5.0, 5.0],
            tri_count: 0,
        };
        let dummy_tri = BvhTriGpu {
            v0_pad: [0.0; 4],
            e1_pad: [0.0; 4],
            e2_pad: [0.0; 4],
            albedo_rough: [0.0; 4],
            emissive_metal: [0.0; 4],
        };
        return (
            vec![dummy_node],
            vec![dummy_tri],
            Vec3::splat(-5.0),
            Vec3::splat(5.0),
        );
    }

    let mut items = Vec::with_capacity(tris.len());
    let mut scene_min = Vec3::splat(f32::INFINITY);
    let mut scene_max = Vec3::splat(f32::NEG_INFINITY);

    for &tri in tris {
        let v0 = Vec3::from_slice(&tri.v0_pad[..3]);
        let v1 = v0 + Vec3::from_slice(&tri.e1_pad[..3]);
        let v2 = v0 + Vec3::from_slice(&tri.e2_pad[..3]);
        let aabb_min = v0.min(v1).min(v2);
        let aabb_max = v0.max(v1).max(v2);
        let centroid = (v0 + v1 + v2) * (1.0 / 3.0);
        scene_min = scene_min.min(aabb_min);
        scene_max = scene_max.max(aabb_max);
        items.push(TriBounds {
            aabb_min,
            aabb_max,
            centroid,
            tri,
        });
    }

    // Add 10% margin around scene bounds for clean probe interpolation on outer surfaces
    let diag = (scene_max - scene_min).max(Vec3::splat(1.0));
    let pad = diag * 0.10 + Vec3::splat(0.25);
    scene_min -= pad;
    scene_max += pad;

    let mut nodes = Vec::with_capacity(tris.len() * 2);
    nodes.push(BvhNodeGpu {
        aabb_min: [0.0; 3],
        left_or_first: 0,
        aabb_max: [0.0; 3],
        tri_count: 0,
    });
    let mut out_tris = Vec::with_capacity(tris.len());
    build_recursive(&mut items, &mut nodes, &mut out_tris, 0, 0);

    (nodes, out_tris, scene_min, scene_max)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bvh_builds_valid_tree_for_triangles() {
        let mut tris = Vec::new();
        for i in 0..32 {
            let x = i as f32 * 0.5;
            tris.push(BvhTriGpu {
                v0_pad: [x, 0.0, 0.0, 0.0],
                e1_pad: [0.4, 0.0, 0.0, 0.0],
                e2_pad: [0.0, 0.4, 0.1, 0.0],
                albedo_rough: [0.8, 0.8, 0.8, 0.5],
                emissive_metal: [0.0, 0.0, 0.0, 0.0],
            });
        }
        let (nodes, out_tris, bmin, bmax) = build_scene_bvh(&tris);
        assert!(!nodes.is_empty());
        assert_eq!(out_tris.len(), 32);
        assert!(bmin.x < 0.0 && bmax.x > 15.0);
    }
}
