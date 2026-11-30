struct FrameUniforms {
    view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    light_pos_intensity: vec4<f32>,
    light_color_exposure: vec4<f32>,
    flags: vec4<u32>,
    flags2: vec4<u32>,
    params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var gb_pos_rough: texture_2d<f32>;
@group(0) @binding(2) var gb_normal_mask: texture_2d<f32>;
@group(0) @binding(3) var gb_albedo_ao: texture_2d<f32>;
@group(0) @binding(4) var active_irradiance: texture_2d<f32>;
@group(0) @binding(5) var ref_irradiance: texture_2d<f32>;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -3.0),
        vec2<f32>(3.0, 1.0),
        vec2<f32>(-1.0, 1.0),
    );
    let p = positions[vid];
    var out: VsOut;
    out.clip_pos = vec4<f32>(p, 0.0, 1.0);
    out.uv = p * 0.5 + vec2<f32>(0.5);
    return out;
}

const PI: f32 = 3.14159265359;
const PILLAR_HEIGHT: f32 = 9.2;
const PILLAR_RADIUS: f32 = 0.37;
const PILLAR_FIRST_X: f32 = 3.2;
const PILLAR_STEP_X: f32 = 1.62;
const PILLAR_START_Z: f32 = -27.2;
const PILLAR_STEP_Z: f32 = 1.70;
const PILLAR_ROWS: i32 = 32;

fn distribution_ggx(n_dot_h: f32, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let denom = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 1e-5);
}

fn geometry_schlick_ggx(n_dot_v: f32, roughness: f32) -> f32 {
    let r = roughness + 1.0;
    let k = (r * r) * 0.125;
    return n_dot_v / max(n_dot_v * (1.0 - k) + k, 1e-5);
}

fn geometry_smith(n_dot_v: f32, n_dot_l: f32, roughness: f32) -> f32 {
    return geometry_schlick_ggx(n_dot_v, roughness) * geometry_schlick_ggx(n_dot_l, roughness);
}

fn fresnel_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    let p = pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
    return f0 + (vec3<f32>(1.0) - f0) * p;
}

fn aces_tonemap(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn inferno_ramp(t: f32) -> vec3<f32> {
    let x = clamp(t, 0.0, 1.0);
    let c0 = vec3<f32>(0.02, 0.02, 0.10);
    let c1 = vec3<f32>(0.34, 0.06, 0.43);
    let c2 = vec3<f32>(0.78, 0.22, 0.24);
    let c3 = vec3<f32>(0.98, 0.62, 0.09);
    let c4 = vec3<f32>(0.99, 0.98, 0.72);

    if (x < 0.25) {
        return mix(c0, c1, x * 4.0);
    } else if (x < 0.5) {
        return mix(c1, c2, (x - 0.25) * 4.0);
    } else if (x < 0.75) {
        return mix(c2, c3, (x - 0.5) * 4.0);
    }
    return mix(c3, c4, (x - 0.75) * 4.0);
}

/// Real-time analytical soft shadow raycaster against the active colonnade pillar lattice.
fn eval_dynamic_pillar_shadow(world_pos: vec3<f32>, normal: vec3<f32>, light_pos: vec3<f32>) -> f32 {
    if (frame.flags2.y == 0u) {
        return 1.0;
    }
    let active_ranks = clamp(i32((frame.flags2.x + 63u) / 64u), 1, 16);
    let ro = world_pos + normal * 0.06;
    let to_light = light_pos - ro;
    let dist = length(to_light);
    if (dist < 0.25) {
        return 1.0;
    }
    let rd = to_light / dist;
    let rd_xz_len_sq = rd.x * rd.x + rd.z * rd.z;
    if (rd_xz_len_sq < 1e-5) {
        return 1.0;
    }

    var vis = 1.0;
    let max_t = min(dist - 0.12, 24.0);
    let steps = 16;
    let dt = max_t / f32(steps);

    for (var s: i32 = 0; s < steps; s = s + 1) {
        let t_sample = (f32(s) + 0.5) * dt;
        let px = ro.x + rd.x * t_sample;
        let py = ro.y + rd.y * t_sample;
        let pz = ro.z + rd.z * t_sample;
        if (py < -0.2 || py > PILLAR_HEIGHT + 0.5) {
            continue;
        }
        if (abs(px) < PILLAR_FIRST_X - 1.1) {
            continue;
        }

        let side = select(-1.0, 1.0, px >= 0.0);
        let rank_f = (abs(px) - PILLAR_FIRST_X) / PILLAR_STEP_X;
        let r0 = clamp(i32(floor(rank_f)), 0, active_ranks - 1);
        let row_f = (pz - PILLAR_START_Z) / PILLAR_STEP_Z - 0.5;
        let z0 = clamp(i32(floor(row_f)), 0, PILLAR_ROWS - 1);

        for (var dr: i32 = 0; dr <= 1; dr = dr + 1) {
            let rk = r0 + dr;
            if (rk < 0 || rk >= active_ranks) {
                continue;
            }
            let cx = side * (PILLAR_FIRST_X + f32(rk) * PILLAR_STEP_X);
            for (var dz: i32 = 0; dz <= 1; dz = dz + 1) {
                let rw = z0 + dz;
                if (rw < 0 || rw >= PILLAR_ROWS) {
                    continue;
                }
                let cz = PILLAR_START_Z + (f32(rw) + 0.5) * PILLAR_STEP_Z;

                // Closest point on ray to pillar axis in XZ
                let oc_x = cx - ro.x;
                let oc_z = cz - ro.z;
                let t_proj = clamp((oc_x * rd.x + oc_z * rd.z) / rd_xz_len_sq, 0.08, max_t);
                let hit_y = ro.y + rd.y * t_proj;
                if (hit_y >= 0.0 && hit_y <= PILLAR_HEIGHT) {
                    let dx = (ro.x + rd.x * t_proj) - cx;
                    let dz_err = (ro.z + rd.z * t_proj) - cz;
                    let perp_dist = sqrt(dx * dx + dz_err * dz_err);
                    // Physically plausible penumbra widening with distance from occluder
                    let penumbra = 0.04 + 0.025 * t_proj;
                    let local_vis = smoothstep(PILLAR_RADIUS - penumbra * 0.5, PILLAR_RADIUS + penumbra, perp_dist);
                    vis = min(vis, local_vis);
                    if (vis < 0.02) {
                        return 0.0;
                    }
                }
            }
        }
    }
    return vis;
}

fn shade_pixel(
    world_pos: vec3<f32>,
    normal: vec3<f32>,
    albedo: vec3<f32>,
    roughness: f32,
    ao: f32,
    irradiance: vec3<f32>,
    demodulate: bool,
    shadow_vis: f32,
) -> vec3<f32> {
    let view_vec = frame.camera_pos.xyz - world_pos;
    let view_dist = length(view_vec);
    let v = view_vec / max(view_dist, 1e-4);

    // Visible glowing skylight apertures along the nave ceiling
    if (world_pos.y > 11.85 && abs(world_pos.x) < 3.1) {
        let bay = fract((world_pos.z + 30.0) / 8.5);
        if (bay > 0.18 && bay < 0.82) {
            let exposure = frame.light_color_exposure.w;
            return aces_tonemap(vec3<f32>(2.1, 2.25, 2.65) * exposure);
        }
    }

    // Demodulated indirect GI vs non-demodulated baseline
    let mean_albedo = vec3<f32>(0.58, 0.55, 0.51);
    let eff_albedo = select(mean_albedo, albedo, demodulate);
    let indirect = eff_albedo * irradiance * ao;

    // Residual Control Variate pass: dynamic moving point light with live soft pillar shadows
    let light_pos = frame.light_pos_intensity.xyz;
    let light_intensity = frame.light_pos_intensity.w;
    let light_color = frame.light_color_exposure.xyz;

    let to_light = light_pos - world_pos;
    let dist_sq = dot(to_light, to_light);
    let dist = sqrt(max(dist_sq, 1e-4));
    let l = to_light / dist;
    let h = normalize(v + l);

    let n_dot_l = max(dot(normal, l), 0.0);
    let n_dot_v = max(dot(normal, v), 1e-4);
    let n_dot_h = max(dot(normal, h), 0.0);
    let h_dot_v = max(dot(h, v), 0.0);

    let atten = light_intensity / (1.0 + 0.075 * dist + 0.028 * dist_sq);
    let radiance = light_color * atten * shadow_vis;

    let f0 = vec3<f32>(0.04);
    let ndf = distribution_ggx(n_dot_h, roughness);
    let geom = geometry_smith(n_dot_v, n_dot_l, roughness);
    let fresnel = fresnel_schlick(h_dot_v, f0);

    let spec = (ndf * geom * fresnel) / max(4.0 * n_dot_v * n_dot_l, 1e-4);
    let kd = vec3<f32>(1.0) - fresnel;
    let direct_diffuse = (kd * eff_albedo / PI) * radiance * n_dot_l;
    let direct_spec = spec * radiance * n_dot_l;

    // Subtle atmospheric depth fog in the monumental colonnade
    let fog_t = 1.0 - exp(-view_dist * 0.011);
    let fog_col = vec3<f32>(0.10, 0.12, 0.16);

    var color = indirect + direct_diffuse + direct_spec;
    color = mix(color, fog_col, clamp(fog_t, 0.0, 0.50));

    // Glowing visual orb around dynamic light source along the view ray
    let ray_dir = -v;
    let oc = frame.camera_pos.xyz - light_pos;
    let b_proj = dot(oc, ray_dir);
    let t_closest = clamp(-b_proj, 0.0, view_dist);
    let closest_pt = frame.camera_pos.xyz + ray_dir * t_closest;
    let d_orb = length(closest_pt - light_pos);
    let orb_glow = exp(-d_orb * d_orb * 7.5) * 2.4;
    color = color + light_color * orb_glow;

    let exposure = frame.light_color_exposure.w;
    return aces_tonemap(color * exposure);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let coord = vec2<i32>(i32(in.clip_pos.x), i32(in.clip_pos.y));
    let n_mask = textureLoad(gb_normal_mask, coord, 0);
    let render_mode = frame.flags.x;
    let split_enabled = frame.flags2.z != 0u;

    if (n_mask.w < 0.5) {
        if (render_mode == 3u && !split_enabled) {
            return vec4<f32>(0.02, 0.02, 0.10, 1.0);
        }
        return vec4<f32>(0.04, 0.05, 0.08, 1.0);
    }

    let pos_r = textureLoad(gb_pos_rough, coord, 0);
    let alb_ao = textureLoad(gb_albedo_ao, coord, 0);
    let active_irr = textureLoad(active_irradiance, coord, 0).rgb;

    let world_pos = pos_r.xyz;
    let roughness = clamp(pos_r.w, 0.08, 0.98);
    let normal = normalize(n_mask.xyz);
    let albedo = alb_ao.rgb;
    let ao = alb_ao.a;
    let demodulate = frame.flags.y != 0u;

    let shadow_vis = eval_dynamic_pillar_shadow(world_pos, normal, frame.light_pos_intensity.xyz);

    if (split_enabled) {
        let split_px = frame.params.z * f32(frame.flags.z);
        if (abs(in.clip_pos.x - split_px) < 1.5) {
            return vec4<f32>(0.95, 0.96, 1.0, 1.0);
        }
        let use_ref = in.clip_pos.x < split_px;
        let irr = select(active_irr, textureLoad(ref_irradiance, coord, 0).rgb, use_ref);
        return vec4<f32>(shade_pixel(world_pos, normal, albedo, roughness, ao, irr, demodulate, shadow_vis), 1.0);
    }

    let shaded_active = shade_pixel(world_pos, normal, albedo, roughness, ao, active_irr, demodulate, shadow_vis);

    if (render_mode == 3u) {
        let ref_irr = textureLoad(ref_irradiance, coord, 0).rgb;
        let shaded_ref = shade_pixel(world_pos, normal, albedo, roughness, ao, ref_irr, demodulate, shadow_vis);
        let err = length(shaded_ref - shaded_active) * frame.params.x;
        return vec4<f32>(inferno_ramp(err), 1.0);
    }

    return vec4<f32>(shaded_active, 1.0);
}
