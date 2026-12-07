struct FrameUniform {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    sun_dir: vec4<f32>,
    sky_zenith: vec4<f32>,
    sky_horizon: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> frame: FrameUniform;

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VertexOut {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    let p = positions[vid];
    var out: VertexOut;
    out.clip_pos = vec4<f32>(p, 1.0, 1.0);
    out.ndc = p;
    return out;
}

fn aces_tonemap(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    // Reconstruct world-space ray from NDC
    let far_clip = vec4<f32>(in.ndc, 1.0, 1.0);
    let far_world = frame.inv_view_proj * far_clip;
    let world_pos = far_world.xyz / far_world.w;
    let dir = normalize(world_pos - frame.camera_pos.xyz);

    let sun_dir = normalize(frame.sun_dir.xyz);
    let sun_elevation = clamp(sun_dir.y, -0.1, 1.0);

    // Smooth atmospheric vertical gradient
    let elev = clamp(dir.y, 0.0, 1.0);
    let sky_t = pow(elev, 0.52);
    var col = mix(frame.sky_horizon.rgb, frame.sky_zenith.rgb, sky_t);

    // Subtle warm horizon haze band
    let horizon_band = exp(-abs(dir.y) * 9.5);
    let warm_tint = mix(vec3<f32>(1.0, 0.58, 0.30), vec3<f32>(0.96, 0.90, 0.80), smoothstep(0.05, 0.45, sun_elevation));
    col = mix(col, warm_tint * 0.92, horizon_band * 0.28);

    // Mie forward scattering + solar halo + crisp sun disc
    let sun_dot = max(dot(dir, sun_dir), 0.0);
    let sun_vis = smoothstep(-0.04, 0.06, sun_dir.y);
    let wide_glow = pow(sun_dot, 7.0) * 0.38;
    let tight_halo = pow(sun_dot, 96.0) * 1.15;
    let sun_disc = smoothstep(0.99935, 0.99972, sun_dot) * 6.0;
    let sun_col = mix(vec3<f32>(1.0, 0.55, 0.22), vec3<f32>(1.0, 0.96, 0.88), smoothstep(0.05, 0.45, sun_elevation));
    col += sun_col * (wide_glow + tight_halo + sun_disc) * sun_vis;

    // Ground bounce below horizon
    if dir.y < 0.0 {
        let ground_t = smoothstep(0.0, -0.25, dir.y);
        let under_col = frame.sky_horizon.rgb * 0.48;
        col = mix(col, under_col, ground_t);
    }

    return vec4<f32>(aces_tonemap(col), 1.0);
}
