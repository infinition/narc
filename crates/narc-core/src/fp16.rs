/// IEEE 754 binary16 (FP16) conversion helpers for packing GPU Rgba16Float 3D textures.
/// Clamps overflow to finite max (+-65504.0) so radiance caches never contain Inf or NaN.
#[inline]
pub fn f32_to_f16(value: f32) -> u16 {
    if !value.is_finite() {
        return if value.is_nan() {
            0
        } else if value.is_sign_negative() {
            0xFBFF // -65504.0
        } else {
            0x7BFF // +65504.0
        };
    }

    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 0 {
        return sign;
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        // Clamp to max finite f16 (65504.0)
        return sign | 0x7BFF;
    }
    if unbiased < -14 {
        // Subnormal or underflow to zero
        let shift = -14 - unbiased;
        if shift > 10 {
            return sign;
        }
        let full_mant = mant | 0x0080_0000;
        let half_mant = (full_mant >> (13 + shift)) as u16;
        return sign | half_mant;
    }

    let half_exp = ((unbiased + 15) as u16) << 10;
    // Round to nearest even
    let round_bit = 0x0000_1000;
    let rounded = mant + round_bit;
    if rounded >= 0x0080_0000 {
        let next_exp = unbiased + 16;
        if next_exp >= 31 {
            return sign | 0x7BFF;
        }
        return sign | ((next_exp as u16) << 10);
    }
    let half_mant = (rounded >> 13) as u16;
    sign | half_exp | half_mant
}

#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as i32;
    let mant = (bits & 0x03FF) as u32;

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal
        let mut m = mant;
        let mut e = -14i32;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        let f_exp = ((e + 127) as u32) << 23;
        let f_mant = m << 13;
        return f32::from_bits(sign | f_exp | f_mant);
    }
    if exp == 31 {
        let f_exp = 0xFFu32 << 23;
        return f32::from_bits(sign | f_exp | (mant << 13));
    }

    let f_exp = ((exp - 15 + 127) as u32) << 23;
    let f_mant = mant << 13;
    f32::from_bits(sign | f_exp | f_mant)
}

#[inline]
pub fn pack_rgba16f(rgba: [f32; 4]) -> [u16; 4] {
    [
        f32_to_f16(rgba[0]),
        f32_to_f16(rgba[1]),
        f32_to_f16(rgba[2]),
        f32_to_f16(rgba[3]),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fp16_roundtrip_signed_and_normal_values() {
        let cases = [0.0_f32, 1.0, -1.0, 0.5, -0.125, 0.0025, 3.14159, -42.5, 512.0];
        for v in cases {
            let h = f32_to_f16(v);
            let back = f16_to_f32(h);
            let tol = (v.abs() * 2e-3).max(1e-4);
            assert!(
                (back - v).abs() <= tol,
                "v={} back={} diff={}",
                v,
                back,
                (back - v).abs()
            );
        }
    }

    #[test]
    fn fp16_clamps_non_finite_safely() {
        assert_eq!(f16_to_f32(f32_to_f16(f32::NAN)), 0.0);
        assert!(f16_to_f32(f32_to_f16(f32::INFINITY)).is_finite());
        assert!(f16_to_f32(f32_to_f16(1e9)).is_finite());
    }
}
