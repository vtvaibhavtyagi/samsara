use glam::{Mat4, Vec3};

/// Velocity-damped free-fly camera for smooth 3D viewport navigation (+Y up, 1 unit = 1m).
#[derive(Debug, Clone)]
pub struct FlyCamera {
    pub position: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    target_yaw: f32,
    target_pitch: f32,
    velocity: Vec3,
    pub fovy_rad: f32,
    pub aspect: f32,
    pub z_near: f32,
    pub z_far: f32,
}

impl FlyCamera {
    pub fn new(aspect: f32) -> Self {
        let mut cam = Self {
            position: Vec3::ZERO,
            yaw: 0.0,
            pitch: 0.0,
            target_yaw: 0.0,
            target_pitch: 0.0,
            velocity: Vec3::ZERO,
            fovy_rad: 55.0_f32.to_radians(),
            aspect: aspect.max(0.01),
            z_near: 0.1,
            z_far: 1200.0,
        };
        cam.reset();
        cam
    }

    pub fn reset_at(&mut self, pos: Vec3) {
        self.position = pos;
        self.yaw = -std::f32::consts::FRAC_PI_2;
        self.pitch = -0.18;
        self.target_yaw = self.yaw;
        self.target_pitch = self.pitch;
        self.velocity = Vec3::ZERO;
    }

    pub fn reset(&mut self) {
        self.reset_at(Vec3::new(0.0, 2.4, 10.0));
    }

    pub fn rotate_delta(&mut self, dx: f32, dy: f32) {
        self.target_yaw += dx;
        self.target_pitch = (self.target_pitch - dy).clamp(-1.48, 1.48);
    }

    pub fn forward(&self) -> Vec3 {
        let (sin_y, cos_y) = self.yaw.sin_cos();
        let (sin_p, cos_p) = self.pitch.sin_cos();
        Vec3::new(cos_y * cos_p, sin_p, sin_y * cos_p).normalize()
    }

    pub fn forward_xz(&self) -> Vec3 {
        let f = self.forward();
        Vec3::new(f.x, 0.0, f.z).normalize_or_zero()
    }

    pub fn right_xz(&self) -> Vec3 {
        self.forward_xz().cross(Vec3::Y).normalize_or_zero()
    }

    pub fn is_moving(&self) -> bool {
        self.velocity.length_squared() > 1e-4
            || (self.target_yaw - self.yaw).abs() > 1e-4
            || (self.target_pitch - self.pitch).abs() > 1e-4
    }

    /// Advances smooth look and movement damping by `dt` seconds with terrain clearance `min_y`.
    pub fn update(&mut self, dt: f32, desired_dir: Vec3, speed_mult: f32, min_y: f32) {
        let dt = dt.clamp(0.0001, 0.05);

        // Exponential look smoothing
        let look_alpha = 1.0 - (-24.0 * dt).exp();
        self.yaw += (self.target_yaw - self.yaw) * look_alpha;
        self.pitch += (self.target_pitch - self.pitch) * look_alpha;

        // Exponential movement smoothing
        let base_speed = 14.0 * speed_mult;
        let target_vel = desired_dir.normalize_or_zero() * base_speed;
        let move_alpha = 1.0 - (-12.0 * dt).exp();
        self.velocity += (target_vel - self.velocity) * move_alpha;
        self.position += self.velocity * dt;

        // Keep eye comfortably above the sculpted terrain surface
        if self.position.y < min_y {
            self.position.y = min_y;
            if self.velocity.y < 0.0 {
                self.velocity.y = 0.0;
            }
        }
    }

    pub fn view_matrix(&self) -> Mat4 {
        Mat4::look_to_rh(self.position, self.forward(), Vec3::Y)
    }

    pub fn proj_matrix(&self) -> Mat4 {
        Mat4::perspective_rh(self.fovy_rad, self.aspect, self.z_near, self.z_far)
    }

    pub fn view_proj(&self) -> Mat4 {
        self.proj_matrix() * self.view_matrix()
    }
}
