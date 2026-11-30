use glam::{Vec2, Vec3};

#[inline]
fn sign_not_zero(v: Vec2) -> Vec2 {
    Vec2::new(
        if v.x >= 0.0 { 1.0 } else { -1.0 },
        if v.y >= 0.0 { 1.0 } else { -1.0 },
    )
}

/// Encodes a unit 3D direction into octahedral coordinates in [0, 1]^2.
/// Must match WGSL `oct_encode` identically.
#[inline]
pub fn encode_octahedral(dir: Vec3) -> Vec2 {
    let n = dir.normalize_or_zero();
    let denom = n.x.abs() + n.y.abs() + n.z.abs();
    if denom < 1e-6 {
        return Vec2::splat(0.5);
    }
    let mut p = Vec2::new(n.x, n.y) / denom;
    if n.z < 0.0 {
        let sx = sign_not_zero(p);
        p = Vec2::new((1.0 - p.y.abs()) * sx.x, (1.0 - p.x.abs()) * sx.y);
    }
    (p * 0.5 + Vec2::splat(0.5)).clamp(Vec2::ZERO, Vec2::ONE)
}

/// Decodes octahedral coordinates in [0, 1]^2 back to a unit 3D vector.
#[inline]
pub fn decode_octahedral(uv: Vec2) -> Vec3 {
    let f = uv * 2.0 - Vec2::ONE;
    let mut n = Vec3::new(f.x, f.y, 1.0 - f.x.abs() - f.y.abs());
    let t = (-n.z).max(0.0);
    n.x += if n.x >= 0.0 { -t } else { t };
    n.y += if n.y >= 0.0 { -t } else { t };
    n.normalize_or_zero()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn octahedral_roundtrip_accuracy() {
        let samples = [
            Vec3::X,
            Vec3::NEG_X,
            Vec3::Y,
            Vec3::NEG_Y,
            Vec3::Z,
            Vec3::NEG_Z,
            Vec3::new(0.3, 0.7, -0.6).normalize(),
            Vec3::new(-0.8, -0.2, -0.5).normalize(),
            Vec3::new(0.4, -0.9, 0.25).normalize(),
        ];
        for dir in samples {
            let uv = encode_octahedral(dir);
            assert!(uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0);
            let decoded = decode_octahedral(uv);
            assert!(
                (decoded - dir).length() < 1e-4,
                "dir={:?} decoded={:?}",
                dir,
                decoded
            );
        }
    }
}
