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
    c0_dims: vec4<u32>,
    c1_dims: vec4<u32>,
    c2_dims: vec4<u32>,
    params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> scene: BlenderSceneUniforms;

struct VertexInput {
    @location(0) pos_rough: vec4<f32>,
    @location(1) normal_metal: vec4<f32>,
    @location(2) packed_mat: vec4<u32>,
};

struct VertexOutput {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) albedo_ao: vec4<f32>,
    @location(3) emission_rough: vec4<f32>,
    @location(4) metallic: f32,
};

@vertex
fn vs_main(v: VertexInput) -> VertexOutput {
    let alb = unpack4x8unorm(v.packed_mat.x);
    let em_rg = unpack2x16float(v.packed_mat.y);
    let em_ba = unpack2x16float(v.packed_mat.z);

    var out: VertexOutput;
    out.clip_pos = scene.view_proj * vec4<f32>(v.pos_rough.xyz, 1.0);
    out.world_pos = v.pos_rough.xyz;
    out.world_normal = v.normal_metal.xyz;
    out.albedo_ao = vec4<f32>(alb.rgb, 1.0);
    out.emission_rough = vec4<f32>(em_rg.x, em_rg.y, em_ba.x, v.pos_rough.w);
    out.metallic = v.normal_metal.w;
    return out;
}

struct GBufferOutput {
    @location(0) pos_rough: vec4<f32>,
    @location(1) normal_metal: vec4<f32>,
    @location(2) albedo_mask: vec4<f32>,
    @location(3) emission_ao: vec4<f32>,
};

@fragment
fn fs_main(in: VertexOutput, @builtin(front_facing) is_front: bool) -> GBufferOutput {
    var n = normalize(in.world_normal);
    if (!is_front) {
        n = -n;
    }

    var out: GBufferOutput;
    out.pos_rough = vec4<f32>(in.world_pos, clamp(in.emission_rough.w, 0.05, 0.99));
    out.normal_metal = vec4<f32>(n, clamp(in.metallic, 0.0, 1.0));
    out.albedo_mask = vec4<f32>(clamp(in.albedo_ao.rgb, vec3<f32>(0.01), vec3<f32>(0.99)), 1.0);
    out.emission_ao = vec4<f32>(max(in.emission_rough.xyz, vec3<f32>(0.0)), in.albedo_ao.w);
    return out;
}
