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
@group(0) @binding(1) var albedo_tex: texture_2d<f32>;
@group(0) @binding(2) var normal_tex: texture_2d<f32>;
@group(0) @binding(3) var roughness_tex: texture_2d<f32>;
@group(0) @binding(4) var mat_sampler: sampler;

struct VertexInput {
    @location(0) pos_ao: vec4<f32>,
    @location(1) normal_mat: vec4<f32>,
    @location(2) tangent: vec4<f32>,
    @location(3) uv_pad: vec4<f32>,
};

struct InstanceInput {
    @location(4) model_c0: vec4<f32>,
    @location(5) model_c1: vec4<f32>,
    @location(6) model_c2: vec4<f32>,
    @location(7) model_c3: vec4<f32>,
    @location(8) tint_uv: vec4<f32>,
};

struct VertexOutput {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) world_tangent: vec3<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) tint: vec3<f32>,
    @location(5) ao_mat: vec2<f32>,
};

@vertex
fn vs_main(v: VertexInput, inst: InstanceInput) -> VertexOutput {
    let model = mat4x4<f32>(
        inst.model_c0,
        inst.model_c1,
        inst.model_c2,
        inst.model_c3,
    );
    let model_3x3 = mat3x3<f32>(
        inst.model_c0.xyz,
        inst.model_c1.xyz,
        inst.model_c2.xyz,
    );

    let world_pos4 = model * vec4<f32>(v.pos_ao.xyz, 1.0);
    let world_normal = normalize(model_3x3 * v.normal_mat.xyz);
    let world_tangent = normalize(model_3x3 * v.tangent.xyz);

    var out: VertexOutput;
    out.clip_pos = frame.view_proj * world_pos4;
    out.world_pos = world_pos4.xyz;
    out.world_normal = world_normal;
    out.world_tangent = world_tangent;
    out.uv = v.uv_pad.xy + vec2<f32>(inst.tint_uv.w, inst.tint_uv.w * 0.5);
    out.tint = inst.tint_uv.xyz;
    out.ao_mat = vec2<f32>(v.pos_ao.w, v.normal_mat.w);
    return out;
}

struct GBufferOutput {
    @location(0) pos_roughness: vec4<f32>,
    @location(1) normal_mask: vec4<f32>,
    @location(2) albedo_ao: vec4<f32>,
};

@fragment
fn fs_main(in: VertexOutput) -> GBufferOutput {
    let sampled_albedo = textureSample(albedo_tex, mat_sampler, in.uv).rgb;
    let sampled_normal = textureSample(normal_tex, mat_sampler, in.uv).xyz * 2.0 - vec3<f32>(1.0);
    let sampled_rough = textureSample(roughness_tex, mat_sampler, in.uv).r;

    let n = normalize(in.world_normal);
    let t_raw = in.world_tangent - n * dot(in.world_tangent, n);
    let t_len = length(t_raw);
    let t = select(vec3<f32>(1.0, 0.0, 0.0), t_raw / t_len, t_len > 1e-4);
    let b = normalize(cross(n, t));

    let perturbed_n = normalize(
        t * sampled_normal.x * 0.85 +
        b * sampled_normal.y * 0.85 +
        n * max(sampled_normal.z, 0.2)
    );

    // Subtle material differentiation between pillars (mat_id=0), floor (1), walls/ceiling (2)
    let mat_id = in.ao_mat.y;
    var final_albedo = sampled_albedo * in.tint;
    var final_rough = sampled_rough;
    if (mat_id > 0.5 && mat_id < 1.5) {
        // Polished dark-travertine floor tiles
        final_albedo = final_albedo * vec3<f32>(0.68, 0.66, 0.64);
        final_rough = clamp(sampled_rough * 0.72, 0.12, 0.75);
    } else if (mat_id >= 1.5) {
        // Architectural limestone walls and ceiling
        final_albedo = final_albedo * vec3<f32>(0.82, 0.79, 0.75);
        final_rough = clamp(sampled_rough * 1.15, 0.28, 0.92);
    }

    var out: GBufferOutput;
    out.pos_roughness = vec4<f32>(in.world_pos, final_rough);
    out.normal_mask = vec4<f32>(perturbed_n, 1.0);
    out.albedo_ao = vec4<f32>(clamp(final_albedo, vec3<f32>(0.02), vec3<f32>(0.98)), in.ao_mat.x);
    return out;
}
