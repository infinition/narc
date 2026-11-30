use bytemuck::{Pod, Zeroable};
use glam::{Vec3, Vec4};

pub const MLP_IN_DIM: usize = 12;
pub const MLP_HIDDEN: usize = 64;
pub const MLP_OUT_DIM: usize = 3;

/// Packed 16-byte aligned Teacher MLP weights (12 -> 64 -> 64 -> 64 -> 3).
/// Every matrix row is stored as an exact multiple of vec4<f32> so WGSL can use dot(vec4, vec4).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct MlpWeightsGpu {
    /// 64 rows x 3 vec4s (= 12 floats per row)
    pub w1: [[f32; 4]; 192],
    /// 64 floats = 16 vec4s
    pub b1: [[f32; 4]; 16],
    /// 64 rows x 16 vec4s (= 64 floats per row)
    pub w2: [[f32; 4]; 1024],
    /// 64 floats = 16 vec4s
    pub b2: [[f32; 4]; 16],
    /// 64 rows x 16 vec4s (= 64 floats per row)
    pub w3: [[f32; 4]; 1024],
    /// 64 floats = 16 vec4s
    pub b3: [[f32; 4]; 16],
    /// 3 rows x 16 vec4s (= 64 floats per row)
    pub w4: [[f32; 4]; 48],
    /// 3 floats + pad
    pub b4: [f32; 4],
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Approximate normal-like value in [-1, 1] using sum of uniforms (Irwin-Hall).
    fn next_signed(&mut self) -> f32 {
        let mut acc = 0.0_f32;
        for _ in 0..3 {
            let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
            acc += u * 2.0 - 1.0;
        }
        acc / 1.7320508
    }
}

#[inline]
fn silu(x: f32) -> f32 {
    let xc = x.clamp(-12.0, 12.0);
    xc / (1.0 + (-xc).exp())
}

#[inline]
fn soft_pos(x: f32) -> f32 {
    0.5 * (x + (x * x + 0.09).sqrt())
}

pub struct TeacherMlp {
    pub gpu: Box<MlpWeightsGpu>,
}

impl TeacherMlp {
    pub fn new(seed: u64) -> Self {
        let mut rng = SplitMix64::new(seed);
        let mut gpu = Box::new(MlpWeightsGpu::zeroed());

        // Layer 1: 12 -> 64
        // Inputs: [pos_norm.xyz, normal.xyz, view_dir.xyz, env_light_dir.xyz]
        let input_scales = [
            0.48, 0.42, 0.48, // pos_norm
            0.72, 0.85, 0.72, // normal
            0.26, 0.26, 0.26, // view_dir (smooth view-dependent indirect component)
            0.30, 0.30, 0.30, // env_light_dir
        ];

        for row in 0..MLP_HIDDEN {
            let mut row_vals = [0.0_f32; 12];
            for col in 0..MLP_IN_DIM {
                row_vals[col] = rng.next_signed() * input_scales[col] * 0.65;
            }
            // Structured architectural lighting basis embedded cleanly in early neurons
            match row {
                0 => {
                    // Skylight upward hemisphere channel
                    row_vals[4] += 1.35; // +normal.y
                    row_vals[1] += 0.35; // +pos.y
                }
                1 => {
                    // Warm floor bounce downward hemisphere channel
                    row_vals[4] -= 1.25; // -normal.y
                    row_vals[1] -= 0.40; // -pos.y
                }
                2 => {
                    // Nave directional skylight corridor channel
                    row_vals[3] += 0.70; // normal.x
                    row_vals[5] += 0.55; // normal.z
                    row_vals[0] -= 0.28; // spatial gradient X
                }
                3 => {
                    // Subtle view-dependent grazing sheen channel
                    row_vals[6] += 0.55;
                    row_vals[7] += 0.35;
                    row_vals[8] += 0.55;
                }
                _ => {}
            }
            for chunk in 0..3 {
                gpu.w1[row * 3 + chunk] = [
                    row_vals[chunk * 4],
                    row_vals[chunk * 4 + 1],
                    row_vals[chunk * 4 + 2],
                    row_vals[chunk * 4 + 3],
                ];
            }
            let b = rng.next_signed() * 0.18;
            gpu.b1[row / 4][row % 4] = b;
        }

        // Layer 2: 64 -> 64 (smooth residual-like matrix)
        let s2 = 0.78 / (MLP_HIDDEN as f32).sqrt();
        for row in 0..MLP_HIDDEN {
            for col in 0..MLP_HIDDEN {
                let mut v = rng.next_signed() * s2;
                if row == col {
                    v += 0.42;
                }
                gpu.w2[row * 16 + col / 4][col % 4] = v;
            }
            gpu.b2[row / 4][row % 4] = rng.next_signed() * 0.08;
        }

        // Layer 3: 64 -> 64 (smooth residual-like matrix)
        let s3 = 0.75 / (MLP_HIDDEN as f32).sqrt();
        for row in 0..MLP_HIDDEN {
            for col in 0..MLP_HIDDEN {
                let mut v = rng.next_signed() * s3;
                if row == col {
                    v += 0.42;
                }
                gpu.w3[row * 16 + col / 4][col % 4] = v;
            }
            gpu.b3[row / 4][row % 4] = rng.next_signed() * 0.08;
        }

        // Layer 4: 64 -> 3 (RGB irradiance)
        let s4 = 0.52 / (MLP_HIDDEN as f32).sqrt();
        for ch in 0..MLP_OUT_DIM {
            for col in 0..MLP_HIDDEN {
                let mut v = rng.next_signed() * s4;
                // Couple the early structured GI pathways to warm/cool architectural hues
                match (ch, col) {
                    // Cool sky blue tint on neuron 0
                    (0, 0) => v += 0.24,
                    (1, 0) => v += 0.36,
                    (2, 0) => v += 0.56,
                    // Warm stone/terracotta floor bounce on neuron 1
                    (0, 1) => v += 0.52,
                    (1, 1) => v += 0.33,
                    (2, 1) => v += 0.18,
                    // Warm golden nave bounce on neuron 2
                    (0, 2) => v += 0.36,
                    (1, 2) => v += 0.30,
                    (2, 2) => v += 0.20,
                    // Subtle cool-white indirect view sheen on neuron 3
                    (0, 3) => v += 0.14,
                    (1, 3) => v += 0.15,
                    (2, 3) => v += 0.18,
                    _ => {}
                }
                gpu.w4[ch * 16 + col / 4][col % 4] = v;
            }
        }
        gpu.b4 = [0.34, 0.32, 0.30, 0.0];

        Self { gpu }
    }

    /// Evaluates the Teacher MLP identically to shaders/reference_mlp.wgsl.
    pub fn evaluate(
        &self,
        pos_norm: Vec3,
        normal: Vec3,
        view_dir: Vec3,
        env_light_dir: Vec3,
    ) -> Vec3 {
        let g = &*self.gpu;
        let in0 = Vec4::new(pos_norm.x, pos_norm.y, pos_norm.z, normal.x);
        let in1 = Vec4::new(normal.y, normal.z, view_dir.x, view_dir.y);
        let in2 = Vec4::new(view_dir.z, env_light_dir.x, env_light_dir.y, env_light_dir.z);

        let mut h1 = [Vec4::ZERO; 16];
        for row in 0..MLP_HIDDEN {
            let base = row * 3;
            let sum = Vec4::from_array(g.w1[base]).dot(in0)
                + Vec4::from_array(g.w1[base + 1]).dot(in1)
                + Vec4::from_array(g.w1[base + 2]).dot(in2)
                + g.b1[row / 4][row % 4];
            let a = silu(sum);
            match row % 4 {
                0 => h1[row / 4].x = a,
                1 => h1[row / 4].y = a,
                2 => h1[row / 4].z = a,
                _ => h1[row / 4].w = a,
            }
        }

        let mut h2 = [Vec4::ZERO; 16];
        for row in 0..MLP_HIDDEN {
            let base = row * 16;
            let mut sum = g.b2[row / 4][row % 4];
            for k in 0..16 {
                sum += Vec4::from_array(g.w2[base + k]).dot(h1[k]);
            }
            let a = silu(sum);
            match row % 4 {
                0 => h2[row / 4].x = a,
                1 => h2[row / 4].y = a,
                2 => h2[row / 4].z = a,
                _ => h2[row / 4].w = a,
            }
        }

        let mut h3 = [Vec4::ZERO; 16];
        for row in 0..MLP_HIDDEN {
            let base = row * 16;
            let mut sum = g.b3[row / 4][row % 4];
            for k in 0..16 {
                sum += Vec4::from_array(g.w3[base + k]).dot(h2[k]);
            }
            let a = silu(sum);
            match row % 4 {
                0 => h3[row / 4].x = a,
                1 => h3[row / 4].y = a,
                2 => h3[row / 4].z = a,
                _ => h3[row / 4].w = a,
            }
        }

        let mut out = [0.0_f32; 3];
        for ch in 0..MLP_OUT_DIM {
            let base = ch * 16;
            let mut sum = g.b4[ch];
            for k in 0..16 {
                sum += Vec4::from_array(g.w4[base + k]).dot(h3[k]);
            }
            out[ch] = soft_pos(sum);
        }

        Vec3::from_array(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mlp_weights_alignment_and_determinism() {
        assert_eq!(std::mem::size_of::<MlpWeightsGpu>() % 16, 0);
        let a = TeacherMlp::new(42);
        let b = TeacherMlp::new(42);
        let va = a.evaluate(
            Vec3::new(0.1, 0.2, -0.3),
            Vec3::Y,
            Vec3::Z,
            Vec3::new(0.3, 0.9, 0.3).normalize(),
        );
        let vb = b.evaluate(
            Vec3::new(0.1, 0.2, -0.3),
            Vec3::Y,
            Vec3::Z,
            Vec3::new(0.3, 0.9, 0.3).normalize(),
        );
        assert_eq!(va, vb);
        assert!(va.x > 0.0 && va.y > 0.0 && va.z > 0.0);
        assert!(va.is_finite());
    }
}
