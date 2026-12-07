use glam::Vec3;
use noise::{NoiseFn, Perlin};

/// Continuous procedural terrain field: domain-warped valleys, ridged mountains,
/// moisture, mineral variation, smooth central-difference normals, and cavity AO.
#[derive(Debug, Clone)]
pub struct TerrainField {
    pub seed: u64,
    warp_x: Perlin,
    warp_z: Perlin,
    continent: Perlin,
    ridge: Perlin,
    detail: Perlin,
    moisture: Perlin,
    mineral: Perlin,
}

#[derive(Debug, Clone, Copy)]
pub struct TerrainSample {
    pub height: f32,
    pub moisture: f32,
    pub mineral_mix: f32,
    pub cavity_ao: f32,
}

impl TerrainField {
    pub fn new(seed: u64) -> Self {
        let s = (seed & 0xFFFF_FFFF) as u32;
        Self {
            seed,
            warp_x: Perlin::new(s.wrapping_add(11)),
            warp_z: Perlin::new(s.wrapping_add(23)),
            continent: Perlin::new(s.wrapping_add(37)),
            ridge: Perlin::new(s.wrapping_add(53)),
            detail: Perlin::new(s.wrapping_add(71)),
            moisture: Perlin::new(s.wrapping_add(97)),
            mineral: Perlin::new(s.wrapping_add(131)),
        }
    }

    #[inline]
    fn fbm(noise: &Perlin, x: f64, z: f64, octaves: usize, lacunarity: f64, gain: f64) -> f64 {
        let mut sum = 0.0;
        let mut amp = 1.0;
        let mut freq = 1.0;
        let mut norm = 0.0;
        for _ in 0..octaves {
            sum += noise.get([x * freq, z * freq]) * amp;
            norm += amp;
            freq *= lacunarity;
            amp *= gain;
        }
        sum / norm
    }

    #[inline]
    fn ridged_fbm(noise: &Perlin, x: f64, z: f64, octaves: usize) -> f64 {
        let mut sum = 0.0;
        let mut amp = 0.55;
        let mut freq = 1.0;
        let mut weight = 1.0;
        let mut norm = 0.0;
        for _ in 0..octaves {
            let n = noise.get([x * freq, z * freq]);
            let mut signal = 1.0 - n.abs();
            signal *= signal;
            signal *= weight;
            weight = (signal * 1.8).clamp(0.15, 1.0);
            sum += signal * amp;
            norm += amp;
            freq *= 2.08;
            amp *= 0.48;
        }
        sum / norm
    }

    /// Evaluates continuous terrain elevation (in metres, +Y up) at world `(x, z)`.
    pub fn height_at(&self, x: f32, z: f32) -> f32 {
        let xf = x as f64;
        let zf = z as f64;

        // 1. Subtle domain warp so valleys and ridges curve organically
        let wx = Self::fbm(&self.warp_x, xf * 0.0045, zf * 0.0045, 2, 2.0, 0.5) * 26.0;
        let wz = Self::fbm(&self.warp_z, xf * 0.0045, zf * 0.0045, 2, 2.0, 0.5) * 26.0;
        let px = xf + wx;
        let pz = zf + wz;

        // 2. Macro rolling valleys & highland mask
        let macro_h = Self::fbm(&self.continent, px * 0.0042, pz * 0.0042, 4, 2.05, 0.48);
        let highland_mask = smoothstep(-0.12, 0.52, macro_h);

        // 3. Sculpted ridged mountain spines
        let ridges = Self::ridged_fbm(&self.ridge, px * 0.0068, pz * 0.0068, 4);

        // 4. Medium hills & fine rock contours
        let rolling = Self::fbm(&self.detail, px * 0.018, pz * 0.018, 3, 2.1, 0.45);
        let micro = self.detail.get([xf * 0.065, zf * 0.065]) * 0.45;

        // Compose elevation: valleys dip near 0..4m, rolling hills 6..18m, ridged peaks up to ~48m
        let base_valleys = 7.5 + macro_h * 14.0 + rolling * 4.2;
        let mountain_lift = ridges * highland_mask * 36.0;
        let mut h = base_valleys + mountain_lift + micro;

        // Subtle natural rock terracing on mid-high slopes
        if h > 12.0 {
            let step = 4.5;
            let phase = (h / step).fract();
            let terrace = smoothstep(0.15, 0.85, phase) * step + (h / step).floor() * step;
            let terrace_blend = smoothstep(12.0, 26.0, h) * 0.22;
            h = h * (1.0 - terrace_blend) + terrace * terrace_blend;
        }

        h as f32
    }

    /// Evaluates smooth central-difference surface normal at world `(x, z)`.
    pub fn normal_at(&self, x: f32, z: f32) -> Vec3 {
        let eps = 0.55;
        let h_l = self.height_at(x - eps, z);
        let h_r = self.height_at(x + eps, z);
        let h_d = self.height_at(x, z - eps);
        let h_u = self.height_at(x, z + eps);
        Vec3::new(h_l - h_r, 2.0 * eps, h_d - h_u).normalize()
    }

    /// Evaluates full terrain attributes (height, moisture, mineral mix, baked cavity AO).
    pub fn sample_at(&self, x: f32, z: f32) -> TerrainSample {
        let height = self.height_at(x, z);
        let xf = x as f64;
        let zf = z as f64;

        let moist_raw = Self::fbm(&self.moisture, xf * 0.007, zf * 0.007, 3, 2.0, 0.5);
        let moisture = ((moist_raw * 0.5 + 0.5) as f32).clamp(0.0, 1.0);

        let min_raw = Self::fbm(&self.mineral, xf * 0.011, zf * 0.011, 2, 2.1, 0.5);
        let mineral_mix = ((min_raw * 0.5 + 0.5) as f32).clamp(0.0, 1.0);

        // Two-ring cavity ambient occlusion (valleys and cliff bases darken gently)
        let r1 = 2.5;
        let avg1 = 0.25
            * (self.height_at(x + r1, z)
                + self.height_at(x - r1, z)
                + self.height_at(x, z + r1)
                + self.height_at(x, z - r1));
        let r2 = 7.5;
        let avg2 = 0.25
            * (self.height_at(x + r2, z)
                + self.height_at(x - r2, z)
                + self.height_at(x, z + r2)
                + self.height_at(x, z - r2));

        let occ1 = ((avg1 - height) * 0.16).clamp(-0.1, 0.45);
        let occ2 = ((avg2 - height) * 0.07).clamp(-0.1, 0.40);
        let cavity_ao = (1.0 - (occ1 + occ2)).clamp(0.32, 1.0);

        TerrainSample {
            height,
            moisture,
            mineral_mix,
            cavity_ao,
        }
    }

    /// Finds a scenic vantage point near the origin overlooking varied elevation.
    pub fn scenic_spawn(&self) -> Vec3 {
        let mut best_pos = Vec3::new(0.0, self.height_at(0.0, 0.0) + 8.0, 0.0);
        let mut best_score = f32::NEG_INFINITY;

        for iz in -4..=4 {
            for ix in -4..=4 {
                let x = ix as f32 * 12.0;
                let z = iz as f32 * 12.0;
                let h = self.height_at(x, z);
                let ahead = self.height_at(x, z - 28.0);
                // Prefer elevated ridge looking down into a lower valley
                let view_drop = (h - ahead).clamp(-10.0, 20.0);
                let score = h * 0.6 + view_drop * 1.2;
                if score > best_score {
                    best_score = score;
                    best_pos = Vec3::new(x, h + 6.5, z);
                }
            }
        }
        best_pos
    }
}

#[inline]
fn smoothstep(edge0: f64, edge1: f64, x: f64) -> f64 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}
