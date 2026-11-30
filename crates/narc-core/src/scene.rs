use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec2, Vec3};
use std::f32::consts::{PI, TAU};

pub const MIN_PILLARS: u32 = 256;
pub const DEFAULT_PILLARS: u32 = 512;
pub const MAX_PILLARS: u32 = 1024;

/// 64-byte aligned mesh vertex (matches WGSL VertexInput).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct Vertex {
    pub position: [f32; 3],
    pub ao: f32,
    pub normal: [f32; 3],
    pub mat_id: f32,
    pub tangent: [f32; 4],
    pub uv: [f32; 2],
    pub _pad: [f32; 2],
}

/// 80-byte per-instance GPU transform + material variation (matches WGSL InstanceInput).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct InstanceRaw {
    pub model_col0: [f32; 4],
    pub model_col1: [f32; 4],
    pub model_col2: [f32; 4],
    pub model_col3: [f32; 4],
    /// [tint_r, tint_g, tint_b, uv_offset]
    pub tint_uv: [f32; 4],
}

impl InstanceRaw {
    pub fn from_transform(model: Mat4, tint: Vec3, uv_offset: f32) -> Self {
        let cols = model.to_cols_array_2d();
        Self {
            model_col0: cols[0],
            model_col1: cols[1],
            model_col2: cols[2],
            model_col3: cols[3],
            tint_uv: [tint.x, tint.y, tint.z, uv_offset],
        }
    }
}

pub struct MeshData {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
}

/// Generates a single shared architectural fluted pillar mesh (instanced up to 1024 times).
pub fn generate_pillar_mesh() -> MeshData {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();

    // Profile rings: (y, base_radius, flute_amp, ao, v_coord)
    let profile: &[(f32, f32, f32, f32, f32)] = &[
        (0.00, 0.50, 0.000, 0.52, 0.00),
        (0.06, 0.50, 0.000, 0.62, 0.05),
        (0.42, 0.48, 0.000, 0.78, 0.20),
        (0.50, 0.42, 0.000, 0.72, 0.25),
        (0.65, 0.44, 0.000, 0.84, 0.32),
        (0.80, 0.36, 0.012, 0.90, 0.40),
        (2.20, 0.35, 0.026, 0.98, 0.90),
        (4.50, 0.335, 0.026, 1.00, 1.70),
        (6.80, 0.315, 0.024, 0.98, 2.50),
        (8.15, 0.305, 0.012, 0.88, 3.00),
        (8.35, 0.36, 0.000, 0.76, 3.12),
        (8.62, 0.45, 0.000, 0.72, 3.26),
        (9.05, 0.52, 0.000, 0.66, 3.45),
        (9.20, 0.52, 0.000, 0.58, 3.55),
    ];

    let radial_segs: u32 = 24;
    let flutes: f32 = 12.0;

    let sample_pos = |ring_idx: usize, seg: u32| -> (Vec3, Vec2, f32) {
        let (y, base_r, flute_amp, ao, v) = profile[ring_idx];
        let u = seg as f32 / radial_segs as f32;
        let theta = u * TAU;
        let flute = (flutes * theta).cos();
        let r = base_r - flute_amp * (0.5 - 0.5 * flute);
        let pos = Vec3::new(r * theta.cos(), y, r * theta.sin());
        (pos, Vec2::new(u * 2.0, v), ao)
    };

    // Build side surface vertices
    for ring_idx in 0..profile.len() {
        for seg in 0..=radial_segs {
            let (pos, uv, ao) = sample_pos(ring_idx, seg);
            let prev_seg = if seg == 0 { radial_segs - 1 } else { seg - 1 };
            let next_seg = if seg == radial_segs { 1 } else { seg + 1 };
            let (p_prev, _, _) = sample_pos(ring_idx, prev_seg);
            let (p_next, _, _) = sample_pos(ring_idx, next_seg);
            let tangent = (p_next - p_prev).normalize_or_zero();

            let r_prev = ring_idx.saturating_sub(1);
            let r_next = (ring_idx + 1).min(profile.len() - 1);
            let (p_down, _, _) = sample_pos(r_prev, seg);
            let (p_up, _, _) = sample_pos(r_next, seg);
            let bitangent = (p_up - p_down).normalize_or_zero();

            let normal = bitangent.cross(tangent).normalize_or_zero();
            let normal = if normal.length_squared() < 0.1 {
                Vec3::new(pos.x, 0.0, pos.z).normalize_or_zero()
            } else {
                normal
            };

            vertices.push(Vertex {
                position: pos.to_array(),
                ao,
                normal: normal.to_array(),
                mat_id: 0.0,
                tangent: [tangent.x, tangent.y, tangent.z, 1.0],
                uv: uv.to_array(),
                _pad: [0.0; 2],
            });
        }
    }

    let stride = radial_segs + 1;
    for ring_idx in 0..(profile.len() as u32 - 1) {
        for seg in 0..radial_segs {
            let i0 = ring_idx * stride + seg;
            let i1 = i0 + 1;
            let i2 = (ring_idx + 1) * stride + seg;
            let i3 = i2 + 1;
            // Counter-clockwise outward winding
            indices.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
        }
    }

    // Top cap at y = 9.20
    let top_center_idx = vertices.len() as u32;
    vertices.push(Vertex {
        position: [0.0, 9.20, 0.0],
        ao: 0.65,
        normal: [0.0, 1.0, 0.0],
        mat_id: 0.0,
        tangent: [1.0, 0.0, 0.0, 1.0],
        uv: [0.5, 0.5],
        _pad: [0.0; 2],
    });
    for seg in 0..=radial_segs {
        let theta = (seg as f32 / radial_segs as f32) * TAU;
        let r = 0.52;
        vertices.push(Vertex {
            position: [r * theta.cos(), 9.20, r * theta.sin()],
            ao: 0.60,
            normal: [0.0, 1.0, 0.0],
            mat_id: 0.0,
            tangent: [1.0, 0.0, 0.0, 1.0],
            uv: [0.5 + 0.5 * theta.cos(), 0.5 + 0.5 * theta.sin()],
            _pad: [0.0; 2],
        });
    }
    for seg in 0..radial_segs {
        let a = top_center_idx;
        let b = top_center_idx + 1 + seg;
        let c = top_center_idx + 2 + seg;
        indices.extend_from_slice(&[a, c, b]);
    }

    MeshData { vertices, indices }
}

/// Generates the enclosing architectural hall (floor, 4 walls, vaulted ceiling & nave lintels).
pub fn generate_hall_mesh() -> MeshData {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();

    let mut push_quad = |p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3, n: Vec3, t: Vec3, uv_scale: Vec2, mat_id: f32, ao: [f32; 4]| {
        let base = vertices.len() as u32;
        let pts = [
            (p0, Vec2::new(0.0, 0.0), ao[0]),
            (p1, Vec2::new(uv_scale.x, 0.0), ao[1]),
            (p2, Vec2::new(uv_scale.x, uv_scale.y), ao[2]),
            (p3, Vec2::new(0.0, uv_scale.y), ao[3]),
        ];
        for (p, uv, v_ao) in pts {
            vertices.push(Vertex {
                position: p.to_array(),
                ao: v_ao,
                normal: n.to_array(),
                mat_id,
                tangent: [t.x, t.y, t.z, 1.0],
                uv: uv.to_array(),
                _pad: [0.0; 2],
            });
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    };

    let half = 30.0_f32;
    let height = 12.0_f32;

    // Floor (y = 0, normal +Y)
    push_quad(
        Vec3::new(-half, 0.0, half),
        Vec3::new(half, 0.0, half),
        Vec3::new(half, 0.0, -half),
        Vec3::new(-half, 0.0, -half),
        Vec3::Y,
        Vec3::X,
        Vec2::new(14.0, 14.0),
        1.0,
        [0.82, 0.82, 0.82, 0.82],
    );

    // Ceiling (y = 12, normal -Y)
    push_quad(
        Vec3::new(-half, height, -half),
        Vec3::new(half, height, -half),
        Vec3::new(half, height, half),
        Vec3::new(-half, height, half),
        Vec3::NEG_Y,
        Vec3::X,
        Vec2::new(10.0, 10.0),
        2.0,
        [0.72, 0.72, 0.72, 0.72],
    );

    // North wall (z = -half, normal +Z)
    push_quad(
        Vec3::new(-half, 0.0, -half),
        Vec3::new(half, 0.0, -half),
        Vec3::new(half, height, -half),
        Vec3::new(-half, height, -half),
        Vec3::Z,
        Vec3::X,
        Vec2::new(12.0, 3.0),
        2.0,
        [0.68, 0.68, 0.92, 0.92],
    );

    // South wall (z = +half, normal -Z)
    push_quad(
        Vec3::new(half, 0.0, half),
        Vec3::new(-half, 0.0, half),
        Vec3::new(-half, height, half),
        Vec3::new(half, height, half),
        Vec3::NEG_Z,
        Vec3::NEG_X,
        Vec2::new(12.0, 3.0),
        2.0,
        [0.68, 0.68, 0.92, 0.92],
    );

    // West wall (x = -half, normal +X)
    push_quad(
        Vec3::new(-half, 0.0, half),
        Vec3::new(-half, 0.0, -half),
        Vec3::new(-half, height, -half),
        Vec3::new(-half, height, half),
        Vec3::X,
        Vec3::NEG_Z,
        Vec2::new(12.0, 3.0),
        2.0,
        [0.68, 0.68, 0.92, 0.92],
    );

    // East wall (x = +half, normal -X)
    push_quad(
        Vec3::new(half, 0.0, -half),
        Vec3::new(half, 0.0, half),
        Vec3::new(half, height, half),
        Vec3::new(half, height, -half),
        Vec3::NEG_X,
        Vec3::Z,
        Vec2::new(12.0, 3.0),
        2.0,
        [0.68, 0.68, 0.92, 0.92],
    );

    // Longitudinal entablature beams running at y = 9.2..11.2 flanking the nave
    for &bx in &[-3.2_f32, 3.2_f32] {
        let bw = 0.65_f32;
        let y0 = 9.20_f32;
        let y1 = 10.40_f32;
        // Underside
        push_quad(
            Vec3::new(bx - bw, y0, -half),
            Vec3::new(bx + bw, y0, -half),
            Vec3::new(bx + bw, y0, half),
            Vec3::new(bx - bw, y0, half),
            Vec3::NEG_Y,
            Vec3::X,
            Vec2::new(1.0, 14.0),
            2.0,
            [0.75, 0.75, 0.75, 0.75],
        );
        // Inner face toward nave
        let inner_x = if bx < 0.0 { bx + bw } else { bx - bw };
        let inner_n = if bx < 0.0 { Vec3::X } else { Vec3::NEG_X };
        let inner_t = if bx < 0.0 { Vec3::NEG_Z } else { Vec3::Z };
        if bx < 0.0 {
            push_quad(
                Vec3::new(inner_x, y0, half),
                Vec3::new(inner_x, y0, -half),
                Vec3::new(inner_x, y1, -half),
                Vec3::new(inner_x, y1, half),
                inner_n,
                inner_t,
                Vec2::new(14.0, 0.6),
                2.0,
                [0.85, 0.85, 0.95, 0.95],
            );
        } else {
            push_quad(
                Vec3::new(inner_x, y0, -half),
                Vec3::new(inner_x, y0, half),
                Vec3::new(inner_x, y1, half),
                Vec3::new(inner_x, y1, -half),
                inner_n,
                inner_t,
                Vec2::new(14.0, 0.6),
                2.0,
                [0.85, 0.85, 0.95, 0.95],
            );
        }
    }

    MeshData { vertices, indices }
}

/// Generates up to MAX_PILLARS (1024) instanced pillar transforms arranged in a grand colonnade.
/// Ordered from the inner nave colonnade outward so any count in [256, 1024] looks balanced.
pub fn generate_pillar_instances(count: u32) -> Vec<InstanceRaw> {
    let clamped = count.clamp(1, MAX_PILLARS) as usize;
    let cols = 32usize;
    let rows = 32usize;

    struct Candidate {
        sort_key: f32,
        x: f32,
        z: f32,
        rot_y: f32,
        scale_xz: f32,
        tint: Vec3,
        uv_offset: f32,
    }

    let mut candidates = Vec::with_capacity(cols * rows);
    for r in 0..rows {
        let vz = (r as f32 + 0.5) / rows as f32;
        let z = -27.2 + vz * 54.4;
        for c in 0..cols {
            let side = if c < cols / 2 { -1.0_f32 } else { 1.0_f32 };
            let rank = if c < cols / 2 {
                (cols / 2 - 1 - c) as f32
            } else {
                (c - cols / 2) as f32
            };
            // Nave starts at |x| = 3.2, successive ranks step outward by 1.62 units
            let x = side * (3.2 + rank * 1.62);

            // Deterministic subtle hash per pillar for rotation, slight marble hue variation, UV offset
            let h = ((r * 73856093) ^ (c * 19349663) ^ 0x5A17) as u32;
            let hf1 = (h & 0xFF) as f32 / 255.0;
            let hf2 = ((h >> 8) & 0xFF) as f32 / 255.0;
            let hf3 = ((h >> 16) & 0xFF) as f32 / 255.0;

            let rot_y = hf1 * TAU;
            let scale_xz = if rank < 0.5 { 1.08 } else { 0.90 + 0.14 * hf2 };
            let tint = Vec3::new(
                0.93 + 0.12 * hf1,
                0.91 + 0.12 * hf2,
                0.88 + 0.12 * hf3,
            );

            // Sort primarily by rank (nave columns first), interleaved along Z so partial counts fill the full hall length
            let z_interleave = ((r % 4) as f32) * 0.15 + (z.abs() / 30.0) * 0.05;
            let sort_key = rank * 1.0 + z_interleave;

            candidates.push(Candidate {
                sort_key,
                x,
                z,
                rot_y,
                scale_xz,
                tint,
                uv_offset: hf3,
            });
        }
    }

    candidates.sort_by(|a, b| {
        a.sort_key
            .partial_cmp(&b.sort_key)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    candidates
        .into_iter()
        .take(clamped)
        .map(|p| {
            let model = Mat4::from_translation(Vec3::new(p.x, 0.0, p.z))
                * Mat4::from_rotation_y(p.rot_y)
                * Mat4::from_scale(Vec3::new(p.scale_xz, 1.0, p.scale_xz));
            InstanceRaw::from_transform(model, p.tint, p.uv_offset)
        })
        .collect()
}

#[derive(Debug, Clone)]
pub struct CameraState {
    pub position: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub fov_y_rad: f32,
    pub near: f32,
    pub far: f32,
    pub auto_orbit: bool,
}

impl Default for CameraState {
    fn default() -> Self {
        Self {
            position: Vec3::new(0.0, 3.6, 18.5),
            yaw: -PI * 0.5,
            pitch: -0.08,
            fov_y_rad: 58.0_f32.to_radians(),
            near: 0.1,
            far: 120.0,
            auto_orbit: true,
        }
    }
}

impl CameraState {
    pub fn forward(&self) -> Vec3 {
        let cp = self.pitch.cos();
        Vec3::new(self.yaw.cos() * cp, self.pitch.sin(), self.yaw.sin() * cp).normalize()
    }

    pub fn right(&self) -> Vec3 {
        self.forward().cross(Vec3::Y).normalize_or_zero()
    }

    pub fn view_matrix(&self) -> Mat4 {
        Mat4::look_at_rh(self.position, self.position + self.forward(), Vec3::Y)
    }

    pub fn proj_matrix(&self, aspect: f32) -> Mat4 {
        Mat4::perspective_rh(self.fov_y_rad, aspect.max(0.1), self.near, self.far)
    }

    pub fn view_proj(&self, aspect: f32) -> Mat4 {
        self.proj_matrix(aspect) * self.view_matrix()
    }

    /// Deterministic flythrough camera along the architectural colonnade nave.
    pub fn set_from_trajectory(&mut self, t_seconds: f32) {
        let phase = t_seconds * 0.24;
        let z = 19.0 * phase.cos();
        let x = 1.85 * (phase * 1.5).sin();
        let y = 3.2 + 1.4 * (phase * 0.7).sin();
        self.position = Vec3::new(x, y, z);

        let look_z = z - 8.5 * phase.cos().signum() * 0.35 - 7.0 * (phase + 0.35).sin();
        let look_x = 4.2 * (phase * 1.1).cos();
        let look_y = 3.6 + 0.8 * (phase * 0.5).cos();
        let target = Vec3::new(look_x, look_y, look_z.clamp(-24.0, 24.0));
        let dir = (target - self.position).normalize_or_zero();
        self.yaw = dir.z.atan2(dir.x);
        self.pitch = dir.y.clamp(-0.95, 0.95).asin();
    }

    pub fn orbit_delta(&mut self, dx: f32, dy: f32) {
        self.yaw += dx * 0.005;
        self.pitch = (self.pitch - dy * 0.005).clamp(-1.35, 1.35);
    }

    pub fn move_local(&mut self, forward: f32, right: f32, up: f32, speed: f32) {
        let fwd = self.forward();
        let rgt = self.right();
        self.position += (fwd * forward + rgt * right + Vec3::Y * up) * speed;
        self.position.x = self.position.x.clamp(-28.5, 28.5);
        self.position.y = self.position.y.clamp(0.8, 11.2);
        self.position.z = self.position.z.clamp(-28.5, 28.5);
    }
}

#[derive(Debug, Clone, Copy)]
pub struct DynamicLight {
    pub position: Vec3,
    pub color: Vec3,
    pub intensity: f32,
}

impl DynamicLight {
    /// Deterministic moving dynamic light weaving through the colonnade.
    pub fn at_time(t_seconds: f32, speed: f32) -> Self {
        let a = t_seconds * speed;
        let x = 4.6 * (a * 0.85).sin();
        let y = 4.6 + 2.1 * (a * 1.3).cos();
        let z = 14.0 * (a * 0.55).cos();

        // Smooth warm-amber to cool-gold spectral modulation
        let hue_mix = 0.5 + 0.5 * (a * 0.45).sin();
        let warm = Vec3::new(1.0, 0.72, 0.42);
        let accent = Vec3::new(0.62, 0.84, 1.0);
        let color = warm.lerp(accent, hue_mix * 0.55);

        Self {
            position: Vec3::new(x, y, z),
            color,
            intensity: 48.0,
        }
    }
}

/// 16-byte aligned frame uniform buffer shared across G-Buffer, Compute, and Composite shaders.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct FrameUniformsGpu {
    pub view_proj: [[f32; 4]; 4],
    pub camera_pos: [f32; 4],
    pub light_pos_intensity: [f32; 4],
    pub light_color_exposure: [f32; 4],
    /// [render_mode, demodulate_flag, width, height]
    pub flags: [u32; 4],
    /// [heatmap_gain, time_seconds, pad0, pad1]
    pub params: [f32; 4],
}

impl FrameUniformsGpu {
    pub fn size_is_aligned() -> bool {
        std::mem::size_of::<Self>() % 16 == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_structs_are_16_byte_aligned() {
        assert_eq!(std::mem::size_of::<Vertex>(), 64);
        assert_eq!(std::mem::size_of::<InstanceRaw>(), 80);
        assert!(FrameUniformsGpu::size_is_aligned());
    }

    #[test]
    fn pillar_instances_respect_bounds_and_count() {
        let insts = generate_pillar_instances(512);
        assert_eq!(insts.len(), 512);
        let max_insts = generate_pillar_instances(1024);
        assert_eq!(max_insts.len(), 1024);
        for inst in &max_insts {
            let tx = inst.model_col3[0];
            let tz = inst.model_col3[2];
            assert!(tx.abs() >= 3.0 && tx.abs() <= 29.0);
            assert!(tz.abs() <= 29.0);
        }
    }

    #[test]
    fn meshes_have_valid_indices() {
        let pillar = generate_pillar_mesh();
        assert!(!pillar.vertices.is_empty());
        assert!(pillar.indices.iter().all(|&i| (i as usize) < pillar.vertices.len()));

        let hall = generate_hall_mesh();
        assert!(!hall.vertices.is_empty());
        assert!(hall.indices.iter().all(|&i| (i as usize) < hall.vertices.len()));
    }
}
