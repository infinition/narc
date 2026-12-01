struct BlenderSceneUniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    camera_pos_exposure: vec4<f32>,
    bounds_min_lights: vec4<f32>,
    bounds_max_bounces: vec4<f32>,
    sky_horizon: vec4<f32>,
    sky_zenith: vec4<f32>,
    flags: vec4<u32>,
    dims: vec4<u32>,
    flags2: vec4<u32>,
    c0_dims: vec4<u32>,
    c1_dims: vec4<u32>,
    c2_dims: vec4<u32>,
    params: vec4<f32>,
    post_params: vec4<f32>,
    prev_view_proj: mat4x4<f32>,
};

struct MaterialGpu {
    base_color_alpha: vec4<f32>,
    emission_sss: vec4<f32>,
    pbr_params: vec4<f32>,
    tex_ids0: vec4<i32>,
    tex_ids1: vec4<i32>,
};

@group(0) @binding(0) var<uniform> scene: BlenderSceneUniforms;
@group(0) @binding(1) var<storage, read> materials: array<MaterialGpu>;
@group(0) @binding(2) var color_tex_arr: texture_2d_array<f32>;
@group(0) @binding(3) var data_tex_arr: texture_2d_array<f32>;
@group(0) @binding(4) var mat_sampler: sampler;

struct VertexInput {
    @location(0) pos_u: vec4<f32>,
    @location(1) normal_v: vec4<f32>,
    @location(2) tangent: vec4<f32>,
    @location(3) vcolor: vec4<f32>,
};

struct InstanceInput {
    @location(4) model_c0: vec4<f32>,
    @location(5) model_c1: vec4<f32>,
    @location(6) model_c2: vec4<f32>,
    @location(7) model_c3: vec4<f32>,
    @location(8) mat_ids: vec4<u32>,
};

struct VertexOutput {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) world_tangent: vec4<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) vcolor: vec4<f32>,
    @location(5) obj_color: vec4<f32>,
    @location(6) @interpolate(flat) mat_id: u32,
    @location(7) local_pos: vec3<f32>,
};

@vertex
fn vs_main(v: VertexInput, inst: InstanceInput) -> VertexOutput {
    let model = mat4x4<f32>(
        inst.model_c0,
        inst.model_c1,
        inst.model_c2,
        inst.model_c3,
    );
    let m3 = mat3x3<f32>(
        inst.model_c0.xyz,
        inst.model_c1.xyz,
        inst.model_c2.xyz,
    );

    let world_p4 = model * vec4<f32>(v.pos_u.xyz, 1.0);
    var clip = scene.view_proj * world_p4;
    clip.x = clip.x + scene.post_params.x * clip.w;
    clip.y = clip.y + scene.post_params.y * clip.w;

    let sx = max(dot(m3[0], m3[0]), 1e-6);
    let sy = max(dot(m3[1], m3[1]), 1e-6);
    let sz = max(dot(m3[2], m3[2]), 1e-6);
    let n_local = v.normal_v.xyz;
    let world_n = normalize(
        m3[0] * (n_local.x / sx) +
        m3[1] * (n_local.y / sy) +
        m3[2] * (n_local.z / sz)
    );
    let world_t = normalize(m3 * v.tangent.xyz);

    var out: VertexOutput;
    out.clip_pos = clip;
    out.world_pos = world_p4.xyz;
    out.world_normal = world_n;
    out.world_tangent = vec4<f32>(world_t, v.tangent.w);
    out.uv = vec2<f32>(v.pos_u.w, v.normal_v.w);
    out.vcolor = v.vcolor;
    out.obj_color = unpack4x8unorm(inst.mat_ids.y);
    out.mat_id = inst.mat_ids.x;
    out.local_pos = v.pos_u.xyz;
    return out;
}

struct GBufferOutput {
    @location(0) pos_rough: vec4<f32>,
    @location(1) normal_metal: vec4<f32>,
    @location(2) albedo_sss: vec4<f32>,
    @location(3) emission_mask: vec4<f32>,
    @location(4) local_mat: vec4<f32>,
    @location(5) uv_depth: vec4<f32>,
};

@fragment
fn fs_main(in: VertexOutput, @builtin(front_facing) is_front: bool) -> GBufferOutput {
    let mat = materials[in.mat_id];
    let uv = in.uv;

    var albedo = mat.base_color_alpha.rgb;
    var alpha = mat.base_color_alpha.a;
    if (mat.tex_ids1.z != 0) {
        albedo = albedo * in.vcolor.rgb;
        alpha = alpha * in.vcolor.a;
    }
    if (mat.tex_ids1.w != 0) {
        albedo = albedo * in.obj_color.rgb;
    }
    if (mat.tex_ids0.x >= 0) {
        let s = textureSampleLevel(color_tex_arr, mat_sampler, uv, mat.tex_ids0.x, 0.0);
        albedo = albedo * s.rgb;
        alpha = alpha * s.a;
    }
    if (mat.tex_ids1.y >= 0) {
        let a_tex = textureSampleLevel(data_tex_arr, mat_sampler, uv, mat.tex_ids1.y, 0.0).r;
        alpha = alpha * a_tex;
    }
    if (mat.pbr_params.w > 0.001 && alpha < mat.pbr_params.w) {
        discard;
    }

    // Normal + Tangent-space Normal Map
    var n = normalize(in.world_normal);
    if (!is_front) {
        n = -n;
    }
    if (mat.tex_ids0.y >= 0 && mat.pbr_params.z > 0.001) {
        let map_n = textureSampleLevel(data_tex_arr, mat_sampler, uv, mat.tex_ids0.y, 0.0).xyz * 2.0 - vec3<f32>(1.0);
        let t_raw = in.world_tangent.xyz - n * dot(in.world_tangent.xyz, n);
        let t_len = length(t_raw);
        let t = select(vec3<f32>(1.0, 0.0, 0.0), t_raw / t_len, t_len > 1e-4);
        let b = normalize(cross(n, t)) * in.world_tangent.w;
        let strength = mat.pbr_params.z;
        n = normalize(t * (map_n.x * strength) + b * (map_n.y * strength) + n * max(map_n.z, 0.05));
    }

    // Roughness & Metallic
    var roughness = mat.pbr_params.x;
    if (mat.tex_ids0.z >= 0) {
        roughness = textureSampleLevel(data_tex_arr, mat_sampler, uv, mat.tex_ids0.z, 0.0).g;
    }
    var metallic = mat.pbr_params.y;
    if (mat.tex_ids0.w >= 0) {
        metallic = textureSampleLevel(data_tex_arr, mat_sampler, uv, mat.tex_ids0.w, 0.0).b;
    }

    // Emission
    var emission = mat.emission_sss.rgb;
    if (mat.tex_ids1.x >= 0) {
        let e_tex = textureSampleLevel(color_tex_arr, mat_sampler, uv, mat.tex_ids1.x, 0.0).rgb;
        emission = emission * e_tex;
    }

    let cam_dist = length(in.world_pos - scene.camera_pos_exposure.xyz);
    var out: GBufferOutput;
    out.pos_rough = vec4<f32>(in.world_pos, clamp(roughness, 0.04, 0.99));
    out.normal_metal = vec4<f32>(n, clamp(metallic, 0.0, 1.0));
    out.albedo_sss = vec4<f32>(clamp(albedo, vec3<f32>(0.01), vec3<f32>(0.99)), mat.emission_sss.w);
    out.emission_mask = vec4<f32>(max(emission, vec3<f32>(0.0)), 1.0);
    out.local_mat = vec4<f32>(in.local_pos, bitcast<f32>(in.mat_id));
    out.uv_depth = vec4<f32>(uv.x, uv.y, cam_dist, 1.0);
    return out;
}
