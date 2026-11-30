struct FrameUniforms {
    view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    light_pos_intensity: vec4<f32>,
    light_color_exposure: vec4<f32>,
    flags: vec4<u32>,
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

fn shade_pixel(
    world_pos: vec3<f32>,
    normal: vec3<f32>,
    albedo: vec3<f32>,
    roughness: f32,
    ao: f32,
    irradiance: vec3<f32>,
    demodulate: bool,
) -> vec3<f32> {
    let view_vec = frame.camera_pos.xyz - world_pos;
    let view_dist = length(view_vec);
    let v = view_vec / max(view_dist, 1e-4);

    // Demodulated indirect GI vs non-demodulated baseline
    let mean_albedo = vec3<f32>(0.58, 0.55, 0.51);
    let eff_albedo = select(mean_albedo, albedo, demodulate);
    let indirect = eff_albedo * irradiance * ao;

    // Residual Control Variate pass: dynamic moving point light (diffuse + GGX specular)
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

    let atten = light_intensity / (1.0 + 0.08 * dist + 0.032 * dist_sq);
    let radiance = light_color * atten;

    let f0 = vec3<f32>(0.04);
    let ndf = distribution_ggx(n_dot_h, roughness);
    let geom = geometry_smith(n_dot_v, n_dot_l, roughness);
    let fresnel = fresnel_schlick(h_dot_v, f0);

    let spec = (ndf * geom * fresnel) / max(4.0 * n_dot_v * n_dot_l, 1e-4);
    let kd = vec3<f32>(1.0) - fresnel;
    let direct_diffuse = (kd * eff_albedo / PI) * radiance * n_dot_l;
    let direct_spec = spec * radiance * n_dot_l;

    // Subtle atmospheric depth fog in the monumental colonnade
    let fog_t = 1.0 - exp(-view_dist * 0.012);
    let fog_col = vec3<f32>(0.11, 0.13, 0.17);

    var color = indirect + direct_diffuse + direct_spec;
    color = mix(color, fog_col, clamp(fog_t, 0.0, 0.55));

    // Glowing visual orb around dynamic light source along the view ray
    let ray_dir = -v;
    let oc = frame.camera_pos.xyz - light_pos;
    let b_proj = dot(oc, ray_dir);
    let t_closest = clamp(-b_proj, 0.0, view_dist);
    let closest_pt = frame.camera_pos.xyz + ray_dir * t_closest;
    let d_orb = length(closest_pt - light_pos);
    let orb_glow = exp(-d_orb * d_orb * 7.5) * 2.2;
    color = color + light_color * orb_glow;

    let exposure = frame.light_color_exposure.w;
    return aces_tonemap(color * exposure);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let coord = vec2<i32>(i32(in.clip_pos.x), i32(in.clip_pos.y));
    let n_mask = textureLoad(gb_normal_mask, coord, 0);
    let render_mode = frame.flags.x;

    if (n_mask.w < 0.5) {
        if (render_mode == 3u) {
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

    let shaded_active = shade_pixel(world_pos, normal, albedo, roughness, ao, active_irr, demodulate);

    if (render_mode == 3u) {
        let ref_irr = textureLoad(ref_irradiance, coord, 0).rgb;
        let shaded_ref = shade_pixel(world_pos, normal, albedo, roughness, ao, ref_irr, demodulate);
        let err = length(shaded_ref - shaded_active) * frame.params.x;
        return vec4<f32>(inferno_ramp(err), 1.0);
    }

    return vec4<f32>(shaded_active, 1.0);
}
