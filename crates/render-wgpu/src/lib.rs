//! Step 2: Atmospheric sky, smooth sculpted streaming terrain, directional lighting, and smooth camera.

pub mod app;
pub mod camera;
pub mod renderer;

pub use app::{run_app, SculptedWorldApp};
pub use camera::FlyCamera;
pub use renderer::{LightingState, Renderer};

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;

    #[test]
    fn camera_moves_smoothly_and_respects_terrain_clearance() {
        let mut cam = FlyCamera::new(16.0 / 9.0);
        let start = cam.position;
        for _ in 0..30 {
            cam.update(1.0 / 60.0, Vec3::new(0.0, -1.0, -1.0), 1.0, 4.0);
        }
        assert!(cam.position.z < start.z);
        assert!(cam.position.y >= 4.0);
    }

    #[test]
    fn step2_wgsl_shaders_validate_if_adapter_available() {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
        let Some(adapter) =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                compatible_surface: None,
                force_fallback_adapter: false,
            }))
        else {
            return;
        };
        let Ok((device, _queue)) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default(), None))
        else {
            return;
        };

        for (label, src) in [
            ("sky", include_str!("shaders/sky.wgsl")),
            ("terrain", include_str!("shaders/terrain.wgsl")),
        ] {
            device.push_error_scope(wgpu::ErrorFilter::Validation);
            let _module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            });
            let err = pollster::block_on(device.pop_error_scope());
            assert!(err.is_none(), "WGSL validation error in {label}: {err:?}");
        }
    }
}
