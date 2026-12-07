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

struct VertexIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) terrain_data: vec4<f32>, // [moisture, elevation_norm, mineral_mix, cavity_ao]
};

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) terrain_data: vec4<f32>,
};

@vertex
fn vs_main(in: VertexIn) -> VertexOut {
    var out: VertexOut;
    out.clip_pos = frame.view_proj * vec4<f32>(in.position, 1.0);
    out.world_pos = in.position;
    out.normal = in.normal;
    out.terrain_data = in.terrain_data;
    return out;
}

// Fast smooth 2D & 3D value noise for procedural rock strata, grain, and meadow variation
fn hash2(p: vec2<f32>) -> f32 {
    let q = fract(p * vec2<f32>(123.34, 456.21));
    let r = q + dot(q, q + 45.32);
    return fract(r.x * r.y);
}

fn value_noise2(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = hash2(i);
    let b = hash2(i + vec2<f32>(1.0, 0.0));
    let c = hash2(i + vec2<f32>(0.0, 1.0));
    let d = hash2(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn fbm2(p: vec2<f32>) -> f32 {
    var v = 0.0;
    var amp = 0.5;
    var q = p;
    for (var i = 0; i < 3; i = i + 1) {
        v += value_noise2(q) * amp;
        q = q * 2.07 + vec2<f32>(17.3, 9.2);
        amp *= 0.5;
    }
    return v;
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
    let base_n = normalize(in.normal);
    let view_vec = frame.camera_pos.xyz - p;
    let dist = length(view_vec);
    let view_dir = view_vec / max(dist, 0.0001);

    let moisture = in.terrain_data.x;
    let mineral_mix = in.terrain_data.z;
    let cavity_ao = in.terrain_data.w;

    // Multi-scale procedural surface detail
    let macro_var = fbm2(p.xz * 0.045);
    let mid_detail = fbm2(p.xz * 0.35);
    let fine_grain = value_noise2(p.xz * 2.6) - 0.5;

    // Slope weights (0 = vertical cliff, 1 = flat)
    let up_dot = clamp(base_n.y, 0.0, 1.0);
    let grass_mask = smoothstep(0.68, 0.86, up_dot + (macro_var - 0.5) * 0.08);
    let cliff_mask = 1.0 - smoothstep(0.46, 0.74, up_dot);
    let shore_mask = 1.0 - smoothstep(1.2, 4.4, p.y + (macro_var - 0.5) * 1.4);
    let peak_mask = smoothstep(28.0, 42.0, p.y + (macro_var - 0.5) * 5.0);

    // 1. Alpine meadow grass (warm dry olive <-> deep highland moss)
    let dry_grass = vec3<f32>(0.36, 0.39, 0.19);
    let lush_grass = vec3<f32>(0.15, 0.28, 0.13);
    var grass_col = mix(dry_grass, lush_grass, clamp(moisture * 0.85 + macro_var * 0.25, 0.0, 1.0));
    grass_col *= 0.88 + mid_detail * 0.24;

    // 2. Transitional earthy soil / weathered clay
    var soil_col = mix(vec3<f32>(0.34, 0.26, 0.19), vec3<f32>(0.26, 0.21, 0.16), mid_detail);

    // 3. Geological cliff rock: Basalt & Granite with sedimentary strata bands
    let strata_wave = sin(p.y * 1.75 + macro_var * 4.2 + mid_detail * 1.6);
    let strata_band = smoothstep(-0.6, 0.7, strata_wave);
    let basalt = vec3<f32>(0.17, 0.18, 0.20);
    let granite = vec3<f32>(0.37, 0.34, 0.30);
    var rock_col = mix(basalt, granite, clamp(mineral_mix * 0.7 + strata_band * 0.35, 0.0, 1.0));
    rock_col *= 0.85 + mid_detail * 0.28 + fine_grain * 0.08;

    // 4. Pale Quartz / high-altitude alpine scree
    let quartz_col = mix(vec3<f32>(0.56, 0.57, 0.60), vec3<f32>(0.72, 0.73, 0.76), mid_detail);

    // 5. Damp valley shore / river silt
    let shore_col = mix(vec3<f32>(0.29, 0.26, 0.21), vec3<f32>(0.22, 0.21, 0.18), mid_detail);

    // Layer materials naturally
    var albedo = mix(soil_col, grass_col, grass_mask);
    albedo = mix(albedo, rock_col, cliff_mask);
    albedo = mix(albedo, quartz_col, peak_mask * (0.45 + cliff_mask * 0.40));
    albedo = mix(albedo, shore_col, shore_mask * (1.0 - cliff_mask * 0.6));

    // Distance-attenuated procedural micro-bump normal for sculpted rock relief
    let detail_fade = exp(-dist * 0.018);
    let bump_strength = mix(0.08, 0.34, cliff_mask) * detail_fade;
    let eps = 0.22;
    let h0 = fbm2(p.xz * 0.85 + vec2<f32>(p.y * 0.35, 0.0));
    let hx = fbm2((p.xz + vec2<f32>(eps, 0.0)) * 0.85 + vec2<f32>(p.y * 0.35, 0.0));
    let hz = fbm2((p.xz + vec2<f32>(0.0, eps)) * 0.85 + vec2<f32>(p.y * 0.35, 0.0));
    let bump_grad = vec3<f32>(h0 - hx, 0.0, h0 - hz) * (bump_strength / eps);
    let n = normalize(base_n + bump_grad);

    // Directional sun + hemisphere sky/ground bounce + baked cavity AO
    let sun_dir = normalize(frame.sun_dir.xyz);
    let sun_vis = smoothstep(-0.04, 0.08, sun_dir.y);
    let sun_col = mix(
        vec3<f32>(1.0, 0.56, 0.26),
        vec3<f32>(1.0, 0.95, 0.87),
        smoothstep(0.05, 0.45, sun_dir.y),
    );

    let ndotl = max(dot(n, sun_dir), 0.0);
    let wrap_diffuse = clamp((dot(n, sun_dir) + 0.18) / 1.18, 0.0, 1.0);
    let direct_light = sun_col * (ndotl * 1.12 + wrap_diffuse * 0.12) * sun_vis;

    let sky_hemi = mix(frame.sky_horizon.rgb * 0.55, frame.sky_zenith.rgb * 0.85, n.y * 0.5 + 0.5);
    let ground_bounce = vec3<f32>(0.24, 0.21, 0.17) * clamp(-n.y * 0.5 + 0.5, 0.0, 1.0) * 0.25;
    let ambient_light = (sky_hemi * 0.52 + ground_bounce) * cavity_ao;

    // Subtle mineral specular on rock & quartz
    let half_vec = normalize(sun_dir + view_dir);
    let spec_weight = mix(0.04, 0.22, cliff_mask + peak_mask * 0.4);
    let spec_pow = mix(18.0, 44.0, cliff_mask);
    let spec = pow(max(dot(n, half_vec), 0.0), spec_pow) * spec_weight * sun_vis * cavity_ao;

    var lit = albedo * (ambient_light + direct_light * (0.45 + 0.55 * cavity_ao)) + sun_col * spec;

    // Atmospheric aerial perspective fog matched to sky.wgsl horizon
    let fog_t = 1.0 - exp(-pow(dist / 235.0, 1.50));
    let sun_dot = max(dot(-view_dir, sun_dir), 0.0);
    let fog_col = frame.sky_horizon.rgb + sun_col * pow(sun_dot, 7.0) * 0.34 * sun_vis;
    lit = mix(lit, fog_col, clamp(fog_t, 0.0, 0.96));

    return vec4<f32>(aces_tonemap(lit), 1.0);
}
