//! Window, OpenGL context, ImGui and the frame loop.

use std::error::Error;
use std::num::NonZeroU32;
use std::path::PathBuf;
use std::time::Instant;

use glow::HasContext;
use glutin::config::{Config, ConfigTemplateBuilder, GlConfig};
use glutin::context::{
    ContextApi, ContextAttributesBuilder, GlProfile, NotCurrentGlContext, PossiblyCurrentContext,
    Version,
};
use glutin::display::{GetGlDisplay, GlDisplay};
use glutin::surface::{GlSurface, Surface, SurfaceAttributesBuilder, SwapInterval, WindowSurface};
use glutin_winit::DisplayBuilder;
use imgui_winit_support::{HiDpiMode, WinitPlatform};
use raw_window_handle::HasWindowHandle;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{Event, WindowEvent};
use winit::keyboard::KeyCode;
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::window::{Window, WindowAttributes, WindowId};

use super::constants::{GUI_BASE_FONT_SIZE, GUI_SCALE};
use super::camera::{OrbitCamera, OrbitStyle, Projection, ViewPreset};
use super::grid::Grid;
use super::input::{CameraInput, DragAction};
use super::gpu_demo::{self, GpuDemo};
use super::mesh_renderer::{MeshLighting, MeshRenderer, MeshStyle};
use super::skybox::Skybox;
use super::terrain_renderer::TerrainRenderer;
use super::drive_view::DriveView;
use super::planner_view::PlannerView;
use super::training_view::TrainingView;
use super::walk_view::{self, Recording, WalkView};
use crate::gpu_physics::GpuSolver;
use crate::gpu_physics::SpiderMech;
use crate::terrain::{HeightField, Terrain};
use crate::training::{Driver, TrainingRun};
use crate::walking::WalkSimulation;

const TITLE: &str = "Mechanical Spider";
const INITIAL_SIZE: (u32, u32) = (1280, 720);

fn sky_texture_path() -> PathBuf {
    // Prefer the crate's own assets folder so `cargo run` works from anywhere,
    // and fall back to ./assets next to wherever the binary is started.
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("assets/sky.png");
    if manifest.exists() { manifest } else { PathBuf::from("assets/sky.png") }
}

/// Opens the window and runs until it is closed. The spider stands on
/// `terrain`, which is both drawn and used by the physics.
pub fn run(terrain: HeightField) -> Result<(), Box<dyn Error>> {
    run_app(App { terrain: Some(terrain), ..App::default() })
}

/// Opens the window while `training` runs in the background, and replays
/// each round's winner as it arrives, on the terrain it walked on.
pub fn run_training(training: TrainingRun) -> Result<(), Box<dyn Error>> {
    let terrain = training.terrains[0].clone();
    run_app(App { terrain: Some(terrain), training: Some(training), ..App::default() })
}

/// Opens the window with `driver`'s spider, steered with WASD relative to the camera.
pub fn run_drive(driver: Driver) -> Result<(), Box<dyn Error>> {
    let terrain = driver.terrain().clone();
    run_app(App { terrain: Some(terrain), drive: Some(driver), ..App::default() })
}

/// Opens the window with the real robot of `simulation` on `terrain`, walked
/// with WASD and turned with Q and E, or following a script while `recording`.
pub fn run_walk(simulation: WalkSimulation, terrain: HeightField, recording: Option<Recording>) -> Result<(), Box<dyn Error>> {
    if let Some(recording) = &recording {
        std::fs::create_dir_all(&recording.folder)?;
    }
    let mut view = WalkView::new(simulation, terrain.clone());
    view.recording = recording;
    run_app(App { terrain: Some(terrain), walk: Some(view), ..App::default() })
}

/// Opens the window with the robot of `view`, walked by a trained planner.
pub fn run_planner(view: PlannerView) -> Result<(), Box<dyn Error>> {
    if let Some(recording) = &view.recording {
        std::fs::create_dir_all(&recording.folder)?;
    }
    run_app(App { terrain: Some(view.watch.terrain.clone()), planner: Some(view), ..App::default() })
}

fn run_app(mut app: App) -> Result<(), Box<dyn Error>> {
    let event_loop = EventLoop::new()?;
    event_loop.set_control_flow(ControlFlow::Poll);
    event_loop.run_app(&mut app)?;
    match app.error.take() {
        Some(err) => Err(err.into()),
        None => Ok(()),
    }
}

#[derive(Default)]
struct App {
    display: Option<Display>,
    error: Option<String>,
    /// Handed to the display when the window opens.
    terrain: Option<HeightField>,
    /// Handed to the display when the window opens, in training mode.
    training: Option<TrainingRun>,
    /// Handed to the display when the window opens, in drive mode.
    drive: Option<Driver>,
    /// Handed to the display when the window opens, in walk mode.
    walk: Option<WalkView>,
    /// A trained planner walking the real robot.
    planner: Option<PlannerView>,
}

/// Everything that only exists while the window is open.
struct Display {
    // GL objects first so they are dropped before the context.
    skybox: Skybox,
    grid: Grid,
    terrain_renderer: TerrainRenderer,
    mesh_renderer: MeshRenderer,
    renderer: imgui_glow_renderer::AutoRenderer,
    platform: WinitPlatform,
    imgui: imgui::Context,
    surface: Surface<WindowSurface>,
    context: PossiblyCurrentContext,
    window: Window,

    camera: OrbitCamera,
    input: CameraInput,
    last_frame: Instant,

    /// The ground, as the physics sees it (the renderer has its own copy as a mesh).
    terrain: HeightField,
    /// The demo spider and the GPU physics that moves it.
    demo: DemoSpider,
    /// Whether the physics runs (with zero torques the spider is a ragdoll).
    simulate: bool,
    mesh_style: MeshStyle,
    show_mesh: bool,
    /// A field of GPU spiders, to show many simulated at once (None until started).
    gpu_demo: Option<GpuDemo>,
    /// Whether the GPU spiders are being simulated.
    gpu_running: bool,
    /// Why the GPU demo could not start, if it failed.
    gpu_error: Option<String>,
    /// In training mode: the winner replay and training stats.
    training: Option<TrainingView>,
    /// When the training view was last advanced.
    training_clock: Instant,
    /// In drive mode: the hand-steered spider.
    drive: Option<DriveView>,
    /// In walk mode: the real robot and its walking controller.
    walk: Option<WalkView>,
    /// A trained planner walking the real robot.
    planner: Option<PlannerView>,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.display.is_some() {
            return;
        }
        let terrain = self.terrain.take().expect("the terrain is handed over once, when the window opens");
        let training = self.training.take();
        let drive = self.drive.take();
        let walk = self.walk.take();
        let planner = self.planner.take();
        match Display::new(event_loop, terrain, training, drive, walk, planner) {
            Ok(display) => self.display = Some(display),
            Err(err) => {
                self.error = Some(err.to_string());
                event_loop.exit();
            }
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, window_id: WindowId, event: WindowEvent) {
        let Some(display) = self.display.as_mut() else { return };

        // Camera input first, using ImGui's capture flags from the last frame.
        let io = display.imgui.io();
        display
            .input
            .handle_window_event(&event, io.want_capture_mouse, io.want_capture_keyboard);

        match &event {
            WindowEvent::CloseRequested => {
                event_loop.exit();
                return;
            }
            WindowEvent::Resized(size) => {
                if let (Some(w), Some(h)) = (NonZeroU32::new(size.width), NonZeroU32::new(size.height)) {
                    display.surface.resize(&display.context, w, h);
                }
            }
            WindowEvent::RedrawRequested => {
                display.render_frame();
                if display.recording_finished() {
                    event_loop.exit();
                    return;
                }
            }
            _ => {}
        }

        let wrapped: Event<()> = Event::WindowEvent { window_id, event };
        display.platform.handle_event(display.imgui.io_mut(), &display.window, &wrapped);
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(display) = self.display.as_mut() {
            let now = Instant::now();
            display.imgui.io_mut().update_delta_time(now - display.last_frame);
            display.last_frame = now;
            if let Err(err) = display.platform.prepare_frame(display.imgui.io_mut(), &display.window) {
                eprintln!("imgui prepare_frame failed: {err}");
            }
            display.window.request_redraw();
        }
    }

    fn exiting(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(display) = self.display.take() {
            let gl = display.renderer.gl_context();
            display.skybox.destroy(gl);
            display.grid.destroy(gl);
            display.terrain_renderer.destroy(gl);
            display.mesh_renderer.destroy(gl);
        }
    }
}

impl Display {
    fn new(
        event_loop: &ActiveEventLoop,
        terrain: HeightField,
        training: Option<TrainingRun>,
        drive: Option<Driver>,
        walk: Option<WalkView>,
        planner: Option<PlannerView>,
    ) -> Result<Self, Box<dyn Error>> {
        let window_attributes = WindowAttributes::default()
            .with_title(TITLE)
            .with_inner_size(LogicalSize::new(INITIAL_SIZE.0, INITIAL_SIZE.1));

        // 24-bit depth buffer for the scene that will be drawn over the sky.
        let template = ConfigTemplateBuilder::new().with_depth_size(24);
        let (window, config) = DisplayBuilder::new()
            .with_window_attributes(Some(window_attributes))
            .build(event_loop, template, pick_config)?;
        let window = window.ok_or("glutin did not create a window")?;
        let raw_handle = window.window_handle()?.as_raw();

        let gl_display = config.display();
        let core_33 = ContextAttributesBuilder::new()
            .with_context_api(ContextApi::OpenGl(Some(Version::new(3, 3))))
            .with_profile(GlProfile::Core)
            .build(Some(raw_handle));
        let fallback = ContextAttributesBuilder::new().build(Some(raw_handle));
        let not_current = unsafe {
            gl_display
                .create_context(&config, &core_33)
                .or_else(|_| gl_display.create_context(&config, &fallback))?
        };

        let size = window.inner_size();
        let surface_attributes = SurfaceAttributesBuilder::<WindowSurface>::new().build(
            raw_handle,
            NonZeroU32::new(size.width.max(1)).unwrap(),
            NonZeroU32::new(size.height.max(1)).unwrap(),
        );
        let surface = unsafe { gl_display.create_window_surface(&config, &surface_attributes)? };
        let context = not_current.make_current(&surface)?;
        // V-sync; not fatal if the driver refuses.
        let _ = surface.set_swap_interval(&context, SwapInterval::Wait(NonZeroU32::new(1).unwrap()));

        let gl = unsafe {
            glow::Context::from_loader_function_cstr(|s| gl_display.get_proc_address(s).cast())
        };

        // ImGui
        let mut imgui = imgui::Context::create();
        imgui.set_ini_filename(None);
        let mut platform = WinitPlatform::new(&mut imgui);
        platform.attach_window(imgui.io_mut(), &window, HiDpiMode::Rounded);
        // Rasterise the font at its final on-screen size so scaled text stays sharp,
        // then size padding, spacing, rounding etc. to match.
        let hidpi = platform.hidpi_factor() as f32;
        imgui.fonts().add_font(&[imgui::FontSource::DefaultFontData {
            config: Some(imgui::FontConfig {
                size_pixels: GUI_BASE_FONT_SIZE * GUI_SCALE * hidpi,
                ..imgui::FontConfig::default()
            }),
        }]);
        imgui.io_mut().font_global_scale = 1.0 / hidpi;
        imgui.style_mut().scale_all_sizes(GUI_SCALE);

        let skybox = Skybox::new(&gl, &sky_texture_path())?;
        let mut grid = Grid::new(&gl)?;
        grid.visible = false; // the terrain is the floor now; the grid can be turned back on
        let terrain_renderer = TerrainRenderer::new(&gl, &terrain)?;
        let mesh_renderer = MeshRenderer::new(&gl)?;
        // The renderer takes ownership of the GL context; everything else borrows it back.
        let renderer = imgui_glow_renderer::AutoRenderer::new(gl, &mut imgui)
            .map_err(|e| format!("failed to create ImGui renderer: {e}"))?;

        let mut camera = OrbitCamera::default();
        // The planner trains the real robot, which is a fifteenth of the demo spider.
        let small = training.as_ref().is_some_and(|t| t.spider.physics.leg_radius < 0.02);
        if walk.is_some() || planner.is_some() || small {
            // The robot is 0.28 m long and walks along +X: see it from its front left, close by.
            camera.distance = walk_view::CAMERA_DISTANCE;
            camera.rotate_world_z(125f32.to_radians());
            camera.rotate_local_x(-15f32.to_radians());
        }

        Ok(Self {
            skybox,
            grid,
            terrain_renderer,
            mesh_renderer,
            renderer,
            platform,
            imgui,
            surface,
            context,
            window,
            camera,
            input: CameraInput::new(),
            last_frame: Instant::now(),
            demo: DemoSpider::new(&terrain),
            terrain,
            simulate: false,
            mesh_style: match &training {
                Some(training) if small => walk_view::robot_style(&training.spider),
                _ => MeshStyle::default(),
            },
            show_mesh: true,
            gpu_demo: None,
            gpu_running: false,
            gpu_error: None,
            training: training.map(TrainingView::new),
            training_clock: Instant::now(),
            drive: drive.map(DriveView::new),
            walk,
            planner,
        })
    }

    fn render_frame(&mut self) {
        let size = self.window.inner_size();
        if size.width == 0 || size.height == 0 {
            return; // minimised
        }
        let aspect = size.width as f32 / size.height as f32;

        self.input.drive_camera(&mut self.camera, size.height as f32);
        if self.simulate {
            // No controller: zero torques, so the spider falls like a ragdoll.
            self.demo.step(&self.terrain);
        }
        if let (Some(demo), true) = (self.gpu_demo.as_mut(), self.gpu_running) {
            demo.step();
        }
        let now = Instant::now();
        let dt = (now - self.training_clock).as_secs_f32();
        self.training_clock = now;
        let mut new_level = None;
        if let Some(view) = self.training.as_mut() {
            new_level = view.update(dt);
            if view.follow && view.winner.is_some() {
                self.camera.target = view.spider.head_position();
            }
        }

        // WASD on the ground plane, relative to where the camera looks.
        let direction = {
            let flat = |v: glam::Vec3| glam::Vec2::new(v.x, v.y).normalize_or_zero();
            let mut forward = flat(self.camera.forward());
            if forward == glam::Vec2::ZERO {
                forward = flat(self.camera.up()); // looking straight down
            }
            let right = glam::Vec2::new(forward.y, -forward.x);
            let keys = [(KeyCode::KeyW, forward), (KeyCode::KeyS, -forward), (KeyCode::KeyD, right), (KeyCode::KeyA, -right)];
            let sum: glam::Vec2 = keys.iter().filter(|(key, _)| self.input.is_held(*key)).map(|(_, d)| *d).sum();
            (sum != glam::Vec2::ZERO).then_some(sum)
        };
        if let Some(view) = self.drive.as_mut() {
            view.update(dt, direction);
            if view.follow {
                self.camera.target = view.spider.head_position();
            }
        }
        if let Some(view) = self.planner.as_mut() {
            view.update(dt, direction);
            if view.follow && view.frame.is_some() {
                self.camera.target = view.robot.head_position() - glam::Vec3::Z * 0.05;
            }
        }

        if let Some(view) = self.walk.as_mut() {
            let axis = |plus, minus| f32::from(self.input.is_held(plus)) - f32::from(self.input.is_held(minus));
            view.update(dt, [axis(KeyCode::KeyW, KeyCode::KeyS), axis(KeyCode::KeyA, KeyCode::KeyD), axis(KeyCode::KeyQ, KeyCode::KeyE)]);
            if view.follow {
                self.camera.target = view.robot.head_position() - glam::Vec3::Z * 0.05;
            }
        }

        let gl = self.renderer.gl_context().clone();
        if let (Some(level), Some(view)) = (new_level, &self.training) {
            // The winner walked on another curriculum level: show its terrain.
            match TerrainRenderer::new(&gl, &view.run.terrains[level]) {
                Ok(mut renderer) => {
                    renderer.visible = self.terrain_renderer.visible;
                    self.terrain_renderer.destroy(&gl);
                    self.terrain_renderer = renderer;
                    self.terrain = view.run.terrains[level].clone();
                }
                Err(err) => eprintln!("could not build the terrain mesh: {err}"),
            }
        }
        unsafe {
            gl.viewport(0, 0, size.width as i32, size.height as i32);
            gl.clear_color(0.0, 0.0, 0.0, 1.0);
            gl.clear(glow::COLOR_BUFFER_BIT | glow::DEPTH_BUFFER_BIT);
        }

        // 1. Sky, behind everything.
        self.skybox.draw(&gl, &self.camera, aspect);

        // 2. Scene geometry, depth-tested against each other but always in front of the sky.
        let view_proj = self.camera.view_projection(aspect);
        let lighting = MeshLighting {
            view_proj,
            eye: self.camera.eye(),
            light_dir: sun_direction(self.skybox.sun_azimuth),
        };
        self.terrain_renderer.draw(&gl, &lighting);
        self.grid.draw(&gl, view_proj);
        if let Some(view) = &self.training {
            // Training mode: only the round winner's replay, and its target.
            if let Some(winner) = &view.winner {
                self.mesh_renderer.draw(&gl, &view.spider, &self.mesh_style, &lighting);
                // The marker is as large as the goal is wide, near enough.
                let radius = if view.spider.physics.leg_radius < 0.02 { 0.015 } else { 0.15 };
                let target = glam::Vec3::from_array(winner.target) + glam::Vec3::Z * radius;
                self.mesh_renderer.draw_balls(&gl, &[(target, radius, [0.2, 0.9, 0.3])], &lighting);
            }
        } else if let Some(view) = &self.drive {
            self.mesh_renderer.draw(&gl, &view.spider, &self.mesh_style, &lighting);
            let target = view.driver.target() + glam::Vec3::Z * 0.15;
            self.mesh_renderer.draw_balls(&gl, &[(target, 0.15, [0.2, 0.9, 0.3])], &lighting);
        } else if let Some(view) = &self.walk {
            let ground = self.terrain_renderer.visible.then_some(&self.terrain);
            draw_robot(&mut self.mesh_renderer, &gl, &view.robot, &view.style, ground, &lighting);
            if view.recording.is_some() {
                self.record_frame(&gl, size.width, size.height);
                return;
            }
        } else if let Some(view) = &self.planner {
            if let Some(frame) = &view.frame {
                let ground = self.terrain_renderer.visible.then_some(&self.terrain);
                draw_robot(&mut self.mesh_renderer, &gl, &view.robot, &view.style, ground, &lighting);
                self.mesh_renderer.draw_balls(&gl, &[(frame.target + glam::Vec3::Z * 0.015, 0.015, [0.2, 0.9, 0.3])], &lighting);
            }
            if view.recording.is_some() {
                self.record_frame(&gl, size.width, size.height);
                return;
            }
        } else if let Some(demo) = &self.gpu_demo {
            // The GPU spiders replace the demo spider.
            let gpu_style = gpu_demo::gpu_style(&self.mesh_style);
            for spider in demo.gpu_spiders() {
                self.mesh_renderer.draw(&gl, spider, &gpu_style, &lighting);
            }
        } else if self.show_mesh {
            self.mesh_renderer.draw(&gl, &self.demo.spider, &self.mesh_style, &lighting);
        }

        // 3. UI on top.
        let ui = self.imgui.frame();
        draw_camera_panel(ui, &mut self.camera, &mut self.skybox, &mut self.grid, self.input.current_drag());
        // The mesh panel's sizes and ragdoll belong to the demo spider.
        let reset = self.walk.is_none()
            && self.planner.is_none()
            && draw_mesh_panel(
                ui,
                &mut self.show_mesh,
                &mut self.terrain_renderer.visible,
                &mut self.simulate,
                &mut self.mesh_style,
            );
        if reset {
            self.demo = DemoSpider::new(&self.terrain);
        }
        let gpu_action = match (self.training.as_mut(), self.drive.as_mut()) {
            _ if self.planner.is_some() => {
                self.planner.as_mut().expect("just checked").draw_panel(ui, GUI_SCALE);
                GpuAction::None
            }
            _ if self.walk.is_some() => {
                self.walk.as_mut().expect("just checked").draw_panel(ui, GUI_SCALE);
                GpuAction::None
            }
            (Some(view), _) => {
                view.draw_panel(ui, GUI_SCALE);
                GpuAction::None
            }
            (None, Some(view)) => {
                view.draw_panel(ui, GUI_SCALE);
                GpuAction::None
            }
            (None, None) => draw_gpu_panel(ui, self.gpu_demo.as_mut(), &mut self.gpu_running, self.gpu_error.as_deref()),
        };
        match gpu_action {
            GpuAction::None => {}
            GpuAction::Start => {
                // Starting fails (panics inside wgpu) when there is no usable GPU.
                let terrain = &self.terrain;
                match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| GpuDemo::new(terrain))) {
                    Ok(demo) => {
                        self.gpu_demo = Some(demo);
                        self.gpu_running = true;
                        self.gpu_error = None;
                    }
                    Err(panic) => {
                        let message = panic
                            .downcast_ref::<String>()
                            .cloned()
                            .or_else(|| panic.downcast_ref::<&str>().map(|s| s.to_string()))
                            .unwrap_or_else(|| "unknown error".into());
                        self.gpu_error = Some(message);
                    }
                }
            }
            GpuAction::Stop => {
                self.gpu_demo = None;
                self.gpu_running = false;
            }
        }
        self.platform.prepare_render(ui, &self.window);
        let draw_data = self.imgui.render();
        // imgui 0.12 builds a slice from a null pointer when there are no draw
        // lists (e.g. the very first frame), which debug builds abort on.
        let ui_result = match draw_data.draw_lists_count() {
            0 => Ok(()),
            _ => self.renderer.render(draw_data),
        };
        if let Err(err) = ui_result {
            eprintln!("imgui render failed: {err}");
        }

        if let Err(err) = self.surface.swap_buffers(&self.context) {
            eprintln!("swap_buffers failed: {err}");
        }
    }
}

impl Display {
    /// Saves the scene just drawn (without panels) as the recording's next frame.
    fn record_frame(&mut self, gl: &glow::Context, width: u32, height: u32) {
        let mut pixels = vec![0u8; (width * height * 4) as usize];
        unsafe {
            gl.pixel_store_i32(glow::PACK_ALIGNMENT, 1);
            gl.read_pixels(
                0,
                0,
                width as i32,
                height as i32,
                glow::RGBA,
                glow::UNSIGNED_BYTE,
                glow::PixelPackData::Slice(&mut pixels),
            );
        }
        let walk = self.walk.as_mut().and_then(|view| view.recording.as_mut());
        let Some(recording) = walk.or(self.planner.as_mut().and_then(|view| view.recording.as_mut())) else { return };
        let mut image = image::RgbaImage::from_raw(width, height, pixels).expect("one byte per channel");
        image::imageops::flip_vertical_in_place(&mut image); // OpenGL's first row is the bottom one
        let path = recording.folder.join(format!("frame_{:05}.png", recording.frame));
        if let Err(err) = image::DynamicImage::ImageRgba8(image).to_rgb8().save(&path) {
            eprintln!("could not write {}: {err}", path.display());
        }
        recording.frame += 1;
        if let Err(err) = self.surface.swap_buffers(&self.context) {
            eprintln!("swap_buffers failed: {err}");
        }
    }

    fn recording_finished(&self) -> bool {
        let walk = self.walk.as_ref().and_then(|view| view.recording.as_ref());
        walk.or(self.planner.as_ref().and_then(|view| view.recording.as_ref())).is_some_and(|r| r.frame >= r.frames)
    }
}

/// The real robot, its body's outline, and lines on the ground under it if there is any to show.
fn draw_robot(
    renderer: &mut MeshRenderer,
    gl: &glow::Context,
    robot: &SpiderMech,
    style: &MeshStyle,
    ground: Option<&HeightField>,
    lighting: &MeshLighting,
) {
    renderer.draw(gl, robot, style, lighting);
    let mut sticks: Vec<_> = walk_view::body_outline(robot).into_iter().map(|(a, b)| (a, b, 0.010, style.root_color)).collect();
    if let Some(terrain) = ground {
        sticks.extend(walk_view::ground_lines(robot, terrain).into_iter().map(|(a, b)| (a, b, 0.0012, [0.75, 0.70, 0.62])));
    }
    renderer.draw_sticks(gl, &sticks, lighting);
}

/// Prefer multisampled configs, then whatever comes first.
fn pick_config(configs: Box<dyn Iterator<Item = Config> + '_>) -> Config {
    configs
        .reduce(|best, c| if c.num_samples() > best.num_samples() { c } else { best })
        .expect("no OpenGL config available")
}

fn draw_camera_panel(
    ui: &imgui::Ui,
    camera: &mut OrbitCamera,
    skybox: &mut Skybox,
    grid: &mut Grid,
    drag: Option<DragAction>,
) {
    ui.window("Camera")
        .position([10.0 * GUI_SCALE, 10.0 * GUI_SCALE], imgui::Condition::FirstUseEver)
        .size([300.0 * GUI_SCALE, 0.0], imgui::Condition::FirstUseEver)
        .build(|| {
            ui.text(format!("{:.0} FPS", ui.io().framerate));
            ui.text(match drag {
                Some(DragAction::Orbit) => "Orbiting",
                Some(DragAction::Pan) => "Panning",
                Some(DragAction::Zoom) => "Zooming",
                None => " ",
            });
            ui.separator();

            let t = camera.target;
            ui.text(format!("Pivot  {:.2}, {:.2}, {:.2}", t.x, t.y, t.z));
            ui.text(format!("Distance {:.2}", camera.distance));

            let mut perspective = camera.projection == Projection::Perspective;
            if ui.checkbox("Perspective (Numpad 5)", &mut perspective) {
                camera.toggle_projection();
            }
            let mut trackball = camera.orbit_style == OrbitStyle::Trackball;
            if ui.checkbox("Trackball orbit", &mut trackball) {
                camera.orbit_style = if trackball { OrbitStyle::Trackball } else { OrbitStyle::Turntable };
            }
            let mut fov_deg = camera.fov_y.to_degrees();
            if ui.slider("Field of view", 10.0, 120.0, &mut fov_deg) {
                camera.fov_y = fov_deg.to_radians();
            }
            let mut sun_deg = skybox.sun_azimuth.to_degrees();
            if ui.slider("Sun azimuth", -180.0, 180.0, &mut sun_deg) {
                skybox.sun_azimuth = sun_deg.to_radians();
            }
            ui.checkbox("Floor grid", &mut grid.visible);

            ui.separator();
            ui.text("Views");
            for (label, preset) in [
                ("Front", ViewPreset::Front),
                ("Right", ViewPreset::Right),
                ("Top", ViewPreset::Top),
            ] {
                if ui.button(label) {
                    camera.set_view(preset);
                }
                ui.same_line();
            }
            if ui.button("Reset") {
                camera.reset();
            }

            if ui.collapsing_header("Controls", imgui::TreeNodeFlags::empty()) {
                ui.text_wrapped(
                    "MMB drag: orbit\n\
                     Shift+MMB: pan\n\
                     Ctrl+MMB / wheel: zoom\n\
                     Ctrl/Shift+wheel: pan\n\
                     Numpad 1/3/7: front/right/top (Ctrl: opposite)\n\
                     Numpad 2/4/6/8: orbit 15 deg\n\
                     Numpad 9: flip, 5: ortho, .: centre\n\
                     Home: reset view",
                );
            }
        });
}

/// Light direction for the mesh: towards the sky texture's sun (world +Y,
/// spun by the sky's azimuth), raised a little so tops of balls catch light
/// even though the painted sun sits on the horizon.
fn sun_direction(sun_azimuth: f32) -> glam::Vec3 {
    glam::Quat::from_rotation_z(sun_azimuth) * glam::Vec3::new(0.0, 1.0, 0.6).normalize()
}

/// Returns whether "Reset" was pressed.
fn draw_mesh_panel(
    ui: &imgui::Ui,
    show: &mut bool,
    show_terrain: &mut bool,
    simulate: &mut bool,
    style: &mut MeshStyle,
) -> bool {
    let mut reset = false;
    ui.window("Mesh")
        .position([10.0 * GUI_SCALE, 330.0 * GUI_SCALE], imgui::Condition::FirstUseEver)
        .size([300.0 * GUI_SCALE, 0.0], imgui::Condition::FirstUseEver)
        .build(|| {
            ui.checkbox("Show demo mesh", show);
            ui.checkbox("Show terrain", show_terrain);
            ui.checkbox("Simulate (ragdoll)", simulate);
            ui.same_line();
            reset = ui.button("Reset");
            ui.slider("Root radius", 0.02, 0.6, &mut style.root_radius);
            ui.slider("Ball radius", 0.02, 0.3, &mut style.ball_radius);
            ui.slider("Foot radius", 0.02, 0.3, &mut style.foot_radius);
            ui.slider("Stick radius", 0.005, 0.2, &mut style.stick_radius);
            ui.color_edit3("Root", &mut style.root_color);
            ui.color_edit3("Joints", &mut style.ball_color);
            ui.color_edit3("Feet", &mut style.foot_color);
            ui.color_edit3("Sticks", &mut style.stick_color);
        });
    reset
}

/// What the GPU panel asked for this frame.
enum GpuAction {
    None,
    Start,
    Stop,
}

fn draw_gpu_panel(ui: &imgui::Ui, demo: Option<&mut GpuDemo>, running: &mut bool, error: Option<&str>) -> GpuAction {
    let mut action = GpuAction::None;
    ui.window("GPU physics")
        .position([320.0 * GUI_SCALE, 10.0 * GUI_SCALE], imgui::Condition::FirstUseEver)
        .size([300.0 * GUI_SCALE, 0.0], imgui::Condition::FirstUseEver)
        .build(|| match demo {
            None => {
                ui.text_wrapped("Simulate a grid of spiders on the GPU, each waving its legs out of step.");
                if ui.button("Start GPU spiders") {
                    action = GpuAction::Start;
                }
                if let Some(error) = error {
                    ui.text_wrapped(format!("Could not start: {error}"));
                }
            }
            Some(demo) => {
                ui.checkbox("Run", running);
                ui.same_line();
                ui.checkbox("Wave legs", &mut demo.wave);
                ui.same_line();
                if ui.button("Stop") {
                    action = GpuAction::Stop;
                }
                ui.text(format!("{} spiders, {:.1} ms per GPU step", demo.count(), demo.step_ms));
            }
        });
    action
}

/// The demo spider, simulated as a single GPU environment. The GPU solver is
/// made the first time the physics runs, so the viewer opens quickly and
/// still shows the spider on a machine where the GPU cannot start.
struct DemoSpider {
    /// The spider as drawn, posed from the last physics step.
    spider: SpiderMech,
    gpu: Option<GpuSolver>,
    /// Set once making the GPU solver has failed, so it is not retried every frame.
    gpu_failed: bool,
}

impl DemoSpider {
    /// The demo spider standing on `terrain`: its demo pose is lifted by the
    /// ground height under the head.
    fn new(terrain: &HeightField) -> Self {
        let mut spider = SpiderMech::demo();
        let lift = glam::Vec3::Z * terrain.height(0.0, 0.0);
        spider.set_head_pose(spider.head_position() + lift, spider.head_orientation());
        spider.update_kinematics();
        Self { spider, gpu: None, gpu_failed: false }
    }

    /// One physics step with zero torques: the spider falls like a ragdoll.
    fn step(&mut self, terrain: &HeightField) {
        if self.gpu.is_none() && !self.gpu_failed {
            let spider = &self.spider;
            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| GpuSolver::new(spider, 1, terrain))) {
                Ok(gpu) => self.gpu = Some(gpu),
                Err(_) => {
                    eprintln!("could not start the GPU physics; the demo spider stays still");
                    self.gpu_failed = true;
                }
            }
        }
        if let Some(gpu) = self.gpu.as_mut() {
            let torques = vec![0.0; gpu.torque_count()];
            gpu.step(&torques);
            gpu.download();
            gpu.apply_pose(0, &mut self.spider);
        }
    }
}
