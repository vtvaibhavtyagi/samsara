use std::collections::HashSet;
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use glam::{IVec2, Vec3};
use persistence::TerrainField;
use proc_geom::{build_terrain_chunk_mesh, TerrainPoint, TERRAIN_CHUNK_SIZE};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

use crate::camera::FlyCamera;
use crate::renderer::{LightingState, Renderer};

const INITIAL_SYNC_RADIUS: i32 = 3;
const STREAM_LOAD_RADIUS: i32 = 5;
const STREAM_UNLOAD_RADIUS: i32 = 7;

struct Runtime {
    window: Arc<Window>,
    renderer: Renderer,
    camera: FlyCamera,
    lighting: LightingState,
    terrain: TerrainField,
    spawn_pos: Vec3,
    keys: HashSet<KeyCode>,
    dragging: bool,
    idle: bool,
    pending_chunks: bool,
    last_cursor: Option<(f64, f64)>,
    start_time: Instant,
    last_frame: Instant,
}

impl Runtime {
    fn new(window: Arc<Window>) -> Self {
        let size = window.inner_size();
        let aspect = size.width as f32 / size.height.max(1) as f32;
        let renderer = Renderer::new(window.clone());
        let seed = parse_cli_seed().unwrap_or(2026);
        let terrain = TerrainField::new(seed);
        let spawn_pos = terrain.scenic_spawn();

        let mut camera = FlyCamera::new(aspect);
        camera.reset_at(spawn_pos);

        let now = Instant::now();
        let mut rt = Self {
            window,
            renderer,
            camera,
            lighting: LightingState::default(),
            terrain,
            spawn_pos,
            keys: HashSet::new(),
            dragging: false,
            idle: false,
            pending_chunks: false,
            last_cursor: None,
            start_time: now,
            last_frame: now,
        };
        rt.update_window_title();
        rt.populate_initial_chunks();
        rt
    }

    fn update_window_title(&self) {
        self.window.set_title(&format!(
            "Samsara — Step 2: Sculpted Terrain (Seed {})",
            self.terrain.seed
        ));
    }

    fn camera_chunk(&self) -> IVec2 {
        IVec2::new(
            (self.camera.position.x / TERRAIN_CHUNK_SIZE).floor() as i32,
            (self.camera.position.z / TERRAIN_CHUNK_SIZE).floor() as i32,
        )
    }

    fn build_and_upload_chunk(&mut self, coord: IVec2) {
        let field = &self.terrain;
        let mesh = build_terrain_chunk_mesh(coord, |wx, wz| {
            let s = field.sample_at(wx, wz);
            let n = field.normal_at(wx, wz);
            TerrainPoint {
                height: s.height,
                normal: n,
                moisture: s.moisture,
                mineral_mix: s.mineral_mix,
                cavity_ao: s.cavity_ao,
            }
        });
        self.renderer.upload_terrain_chunk(&mesh);
    }

    fn populate_initial_chunks(&mut self) {
        let center = self.camera_chunk();
        let mut coords = Vec::new();
        for dz in -INITIAL_SYNC_RADIUS..=INITIAL_SYNC_RADIUS {
            for dx in -INITIAL_SYNC_RADIUS..=INITIAL_SYNC_RADIUS {
                coords.push(IVec2::new(center.x + dx, center.y + dz));
            }
        }
        coords.sort_by_key(|c| (c.x - center.x).pow(2) + (c.y - center.y).pow(2));
        for coord in coords {
            self.build_and_upload_chunk(coord);
        }
    }

    fn stream_chunks(&mut self, max_per_frame: usize) {
        let center = self.camera_chunk();
        let mut missing = Vec::new();
        for dz in -STREAM_LOAD_RADIUS..=STREAM_LOAD_RADIUS {
            for dx in -STREAM_LOAD_RADIUS..=STREAM_LOAD_RADIUS {
                let c = IVec2::new(center.x + dx, center.y + dz);
                if !self.renderer.has_terrain_chunk(c) {
                    missing.push(c);
                }
            }
        }
        missing.sort_by_key(|c| (c.x - center.x).pow(2) + (c.y - center.y).pow(2));

        for coord in missing.iter().copied().take(max_per_frame) {
            self.build_and_upload_chunk(coord);
        }
        self.pending_chunks = missing.len() > max_per_frame;

        let loaded = self.renderer.loaded_chunk_coords();
        for coord in loaded {
            let dist = (coord.x - center.x).abs().max((coord.y - center.y).abs());
            if dist > STREAM_UNLOAD_RADIUS {
                self.renderer.remove_terrain_chunk(coord);
            }
        }
    }

    fn needs_redraw(&self) -> bool {
        !self.keys.is_empty() || self.dragging || self.camera.is_moving() || self.pending_chunks
    }

    fn wake(&mut self) {
        if self.idle {
            self.last_frame = Instant::now();
            self.idle = false;
        }
        self.window.request_redraw();
    }

    fn regenerate_random_terrain(&mut self) {
        let next_seed = random_seed();
        self.terrain = TerrainField::new(next_seed);
        self.spawn_pos = self.terrain.scenic_spawn();
        self.camera.reset_at(self.spawn_pos);
        self.renderer.clear_terrain_chunks();
        self.update_window_title();
        self.populate_initial_chunks();
    }

    fn update_and_render(&mut self) {
        let now = Instant::now();
        let dt = (now - self.last_frame).as_secs_f32().clamp(0.0001, 0.05);
        self.last_frame = now;

        // Keyboard look fallback (arrow keys)
        let look_speed = 1.6 * dt;
        if self.keys.contains(&KeyCode::ArrowLeft) {
            self.camera.rotate_delta(-look_speed, 0.0);
        }
        if self.keys.contains(&KeyCode::ArrowRight) {
            self.camera.rotate_delta(look_speed, 0.0);
        }
        if self.keys.contains(&KeyCode::ArrowUp) {
            self.camera.rotate_delta(0.0, -look_speed);
        }
        if self.keys.contains(&KeyCode::ArrowDown) {
            self.camera.rotate_delta(0.0, look_speed);
        }

        // Live sun elevation adjustment ([ / ])
        if self.keys.contains(&KeyCode::BracketLeft) {
            self.lighting.adjust_elevation(-0.65 * dt);
        }
        if self.keys.contains(&KeyCode::BracketRight) {
            self.lighting.adjust_elevation(0.65 * dt);
        }

        // Smooth free-fly movement
        let mut dir = Vec3::ZERO;
        let fwd = self.camera.forward_xz();
        let right = self.camera.right_xz();
        if self.keys.contains(&KeyCode::KeyW) {
            dir += fwd;
        }
        if self.keys.contains(&KeyCode::KeyS) {
            dir -= fwd;
        }
        if self.keys.contains(&KeyCode::KeyD) {
            dir += right;
        }
        if self.keys.contains(&KeyCode::KeyA) {
            dir -= right;
        }
        if self.keys.contains(&KeyCode::Space) || self.keys.contains(&KeyCode::KeyE) {
            dir += Vec3::Y;
        }
        if self.keys.contains(&KeyCode::KeyQ)
            || self.keys.contains(&KeyCode::ControlLeft)
            || self.keys.contains(&KeyCode::ControlRight)
        {
            dir -= Vec3::Y;
        }

        let speed_mult = if self.keys.contains(&KeyCode::ShiftLeft)
            || self.keys.contains(&KeyCode::ShiftRight)
        {
            3.0
        } else if self.keys.contains(&KeyCode::AltLeft) || self.keys.contains(&KeyCode::AltRight) {
            0.35
        } else {
            1.0
        };

        let ground_y = self
            .terrain
            .height_at(self.camera.position.x, self.camera.position.z);
        self.camera.update(dt, dir, speed_mult, ground_y + 1.8);

        // Stream outer sculpted terrain chunks smoothly as you explore
        self.stream_chunks(3);

        let elapsed = (now - self.start_time).as_secs_f32();
        match self.renderer.render(&self.camera, &self.lighting, elapsed) {
            Ok(()) => {}
            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                let s = self.window.inner_size();
                self.renderer.resize(s.width, s.height);
            }
            Err(wgpu::SurfaceError::OutOfMemory) => {
                log::error!("wgpu surface out of memory");
            }
            Err(e) => {
                log::warn!("surface frame error: {e:?}");
            }
        }
    }
}

#[derive(Default)]
pub struct SculptedWorldApp {
    runtime: Option<Runtime>,
}

impl ApplicationHandler for SculptedWorldApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.runtime.is_some() {
            return;
        }
        let attrs = Window::default_attributes()
            .with_title("Samsara — Step 2: Sculpted Terrain")
            .with_inner_size(LogicalSize::new(1280.0, 800.0));
        let window = Arc::new(event_loop.create_window(attrs).expect("create window"));
        self.runtime = Some(Runtime::new(window));
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        let Some(rt) = self.runtime.as_mut() else {
            return;
        };

        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => {
                rt.renderer.resize(size.width, size.height);
                rt.camera.aspect = size.width as f32 / size.height.max(1) as f32;
                rt.wake();
            }
            WindowEvent::KeyboardInput { event: key_ev, .. } => {
                if let PhysicalKey::Code(code) = key_ev.physical_key {
                    match key_ev.state {
                        ElementState::Pressed => {
                            rt.keys.insert(code);
                            match code {
                                KeyCode::KeyR => {
                                    rt.camera.reset_at(rt.spawn_pos);
                                    rt.lighting = LightingState::default();
                                }
                                KeyCode::KeyG => {
                                    rt.regenerate_random_terrain();
                                }
                                KeyCode::Escape => event_loop.exit(),
                                _ => {}
                            }
                            rt.wake();
                        }
                        ElementState::Released => {
                            rt.keys.remove(&code);
                            rt.wake();
                        }
                    }
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                if matches!(button, MouseButton::Left | MouseButton::Right) {
                    rt.dragging = state == ElementState::Pressed;
                    if !rt.dragging {
                        rt.last_cursor = None;
                    }
                    rt.wake();
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                if rt.dragging {
                    if let Some((lx, ly)) = rt.last_cursor {
                        let dx = (position.x - lx) as f32;
                        let dy = (position.y - ly) as f32;
                        rt.camera.rotate_delta(dx * 0.0045, dy * 0.0045);
                    }
                    rt.last_cursor = Some((position.x, position.y));
                    rt.wake();
                }
            }
            WindowEvent::RedrawRequested => {
                rt.update_and_render();
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(rt) = self.runtime.as_mut() {
            if rt.needs_redraw() {
                rt.wake();
            } else {
                rt.idle = true;
            }
        }
    }
}

pub fn run_app() {
    env_logger::init();
    let event_loop = EventLoop::new().expect("create event loop");
    event_loop.set_control_flow(ControlFlow::Wait);
    let mut app = SculptedWorldApp::default();
    event_loop.run_app(&mut app).expect("run event loop");
}

fn parse_cli_seed() -> Option<u64> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    args.windows(2)
        .find(|w| w[0] == "--seed")
        .and_then(|w| w[1].parse::<u64>().ok())
}

fn random_seed() -> u64 {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(2026);
    let mut z = nanos.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}
