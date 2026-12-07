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
    @location(0) world_pos: vec3<f32>,
};

// Large flat ground plane (2 triangles) snapped to 10m steps around camera XZ for an infinite test space.
@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VertexOut {
    let extent = 640.0;
    var quad = array<vec2<f32>, 6>(
        vec2<f32>(-extent, -extent),
        vec2<f32>(-extent,  extent),
        vec2<f32>( extent,  extent),
        vec2<f32>(-extent, -extent),
        vec2<f32>( extent,  extent),
        vec2<f32>( extent, -extent),
    );
    let snap = floor(frame.camera_pos.xz / 10.0) * 10.0;
    let xz = quad[vid] + snap;
    let world = vec3<f32>(xz.x, 0.0, xz.y);

    var out: VertexOut;
    out.clip_pos = frame.view_proj * vec4<f32>(world, 1.0);
    out.world_pos = world;
    return out;
}

fn grid_factor(coord: vec2<f32>, scale: f32, line_width: f32) -> f32 {
    let scaled = coord / scale;
    let deriv = fwidth(scaled);
    let grid = abs(fract(scaled - 0.5) - 0.5) / max(deriv, vec2<f32>(0.0001));
    let line = min(grid.x, grid.y);
    return 1.0 - smoothstep(line_width - 0.5, line_width + 0.5, line);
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
    let p = in.world_pos;
    let view_vec = frame.camera_pos.xyz - p;
    let dist = length(view_vec);
    let view_dir = view_vec / max(dist, 0.0001);
    let sun_dir = normalize(frame.sun_dir.xyz);
    let sun_vis = smoothstep(-0.04, 0.08, sun_dir.y);

    // Subtle matte stone base color with gentle checker variation per 10m tile
    let tile = floor(p.xz / 10.0);
    let checker = ((tile.x + tile.y) - 2.0 * floor((tile.x + tile.y) * 0.5));
    var albedo = mix(vec3<f32>(0.42, 0.43, 0.44), vec3<f32>(0.45, 0.46, 0.47), checker);

    // Anti-aliased 1m minor & 10m major metric grid fading smoothly with distance
    let grazing_fade = smoothstep(0.02, 0.14, view_dir.y);
    let minor_fade = exp(-dist * 0.024) * grazing_fade;
    let major_fade = exp(-dist * 0.0065) * grazing_fade;

    let g1 = grid_factor(p.xz, 1.0, 0.9) * minor_fade * 0.24;
    let g10 = grid_factor(p.xz, 10.0, 1.25) * major_fade * 0.48;

    albedo = mix(albedo, vec3<f32>(0.24, 0.26, 0.29), g1);
    albedo = mix(albedo, vec3<f32>(0.18, 0.20, 0.24), g10);

    // Subtle origin world axes (+X warm red, +Z cool blue) for clear spatial orientation
    let dx = abs(p.z) / max(fwidth(p.z), 0.0001);
    let dz = abs(p.x) / max(fwidth(p.x), 0.0001);
    let x_axis = (1.0 - smoothstep(0.7, 1.9, dx)) * major_fade * 0.85;
    let z_axis = (1.0 - smoothstep(0.7, 1.9, dz)) * major_fade * 0.85;
    albedo = mix(albedo, vec3<f32>(0.76, 0.26, 0.24), x_axis);
    albedo = mix(albedo, vec3<f32>(0.22, 0.44, 0.78), z_axis);

    // Directional sun + sky hemisphere lighting + subtle grazing fresnel sheen
    let n = vec3<f32>(0.0, 1.0, 0.0);
    let ndotl = max(dot(n, sun_dir), 0.0) * sun_vis;
    let sun_col = mix(vec3<f32>(1.0, 0.58, 0.28), vec3<f32>(1.0, 0.95, 0.86), smoothstep(0.05, 0.45, sun_dir.y));
    let sky_ambient = mix(frame.sky_horizon.rgb, frame.sky_zenith.rgb, 0.35) * 0.42;

    let half_vec = normalize(sun_dir + view_dir);
    let spec = pow(max(dot(n, half_vec), 0.0), 48.0) * 0.14 * sun_vis;
    let fresnel = pow(1.0 - max(dot(n, view_dir), 0.0), 4.0) * 0.12;

    var lit = albedo * (sky_ambient + sun_col * ndotl * 1.15)
        + sun_col * spec
        + frame.sky_horizon.rgb * fresnel;

    // Seamless aerial perspective fog into sky horizon
    let fog_t = 1.0 - exp(-pow(dist / 260.0, 1.65));
    let sun_dot = max(dot(-view_dir, sun_dir), 0.0);
    let fog_col = frame.sky_horizon.rgb + sun_col * pow(sun_dot, 7.0) * 0.32 * sun_vis;
    lit = mix(lit, fog_col, clamp(fog_t, 0.0, 1.0));

    return vec4<f32>(aces_tonemap(lit), 1.0);
}
