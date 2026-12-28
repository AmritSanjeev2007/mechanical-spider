//! The display's side of steering the real robot's simulation: keys and
//! panel settings become a [`WalkCommand`], stepped in real time. No network
//! is involved; this is the walking controller by itself.

use std::path::PathBuf;
use std::time::Instant;

use glam::Vec3;

use crate::gpu_physics::SpiderMech;
use crate::terrain::{HeightField, Terrain};
use crate::walking::{Gait, WalkCommand, WalkSimulation, JOINTS, LEGS};

use super::mesh_renderer::MeshStyle;

/// Most control steps per drawn frame. When the GPU cannot keep up, the
/// robot moves in slow motion instead of the window freezing.
const MAX_STEPS_PER_FRAME: usize = 6;
/// Control steps per recorded frame, for 25 frames per simulated second.
const STEPS_PER_RECORDED_FRAME: usize = 4;
/// Camera distance the robot is first shown from, in m.
pub const CAMERA_DISTANCE: f32 = 0.40;
/// Lines on the ground around the robot, this far apart and this far out, in m.
const LINE_SPACING: f32 = 0.05;
const LINE_REACH: i32 = 10;

/// What the held keys ask for, each in −1..1: forwards, left, counter-clockwise.
pub type Steering = [f32; 3];

pub struct WalkView {
    simulation: WalkSimulation,
    terrain: HeightField,
    pub robot: SpiderMech,
    pub style: MeshStyle,
    pub follow: bool,
    /// The settings from the panel; the keys fill in the velocities.
    command: WalkCommand,
    /// Share of the gait's top speed the keys ask for.
    speed: f32,
    time_step: f32,
    owed: f32,
    steps: u64,
    rate: f32,
    rate_steps: u64,
    rate_clock: Instant,
    /// Largest torque and voltage use of any servo, fading over about a second.
    torque: f32,
    line_use: f32,
    pub recording: Option<Recording>,
}

/// A scripted walk written as numbered PNG frames.
pub struct Recording {
    pub folder: PathBuf,
    pub frame: usize,
    pub frames: usize,
}

impl WalkView {
    /// Shows robot 0 of `simulation`, which stands on `terrain`.
    pub fn new(simulation: WalkSimulation, terrain: HeightField) -> Self {
        let style = robot_style(&simulation.robot(0));
        Self {
            robot: simulation.robot(0),
            time_step: simulation.config().time_step,
            simulation,
            terrain,
            style,
            follow: true,
            command: WalkCommand::default(),
            speed: 0.8,
            owed: 0.0,
            steps: 0,
            rate: 0.0,
            rate_steps: 0,
            rate_clock: Instant::now(),
            torque: 0.0,
            line_use: 0.0,
            recording: None,
        }
    }

    pub fn terrain(&self) -> &HeightField {
        &self.terrain
    }

    /// Advances the robot by `dt` seconds of real time, or by one frame of
    /// the script when recording.
    pub fn update(&mut self, dt: f32, steering: Steering) {
        let (steps, steering) = match &self.recording {
            Some(recording) => (STEPS_PER_RECORDED_FRAME, script(recording.frame as f32 / recording.frames as f32)),
            None => {
                self.owed = (self.owed + dt).min(MAX_STEPS_PER_FRAME as f32 * self.time_step);
                let steps = (self.owed / self.time_step) as usize;
                self.owed -= steps as f32 * self.time_step;
                (steps, steering)
            }
        };
        if steps == 0 {
            return;
        }
        let config = self.simulation.config();
        let limits = if self.command.gait == Gait::Ripple { config.ripple_limits } else { config.tetrapod_limits };
        self.command.velocity = [steering[0] * self.speed * limits[0], steering[1] * self.speed * limits[1]];
        self.command.yaw_rate = steering[2] * self.speed * limits[2];
        for _ in 0..steps {
            self.simulation.step(&[self.command]);
        }
        self.steps += steps as u64;
        self.simulation.solver.download();
        self.robot = self.simulation.robot(0);

        let fade = (-(steps as f32) * self.time_step).exp();
        self.torque *= fade;
        self.line_use *= fade;
        for joint in 0..JOINTS {
            let load = self.simulation.solver.load(0, joint);
            self.torque = self.torque.max(load.peak);
            self.line_use = self.line_use.max(load.line_use);
        }
        let elapsed = self.rate_clock.elapsed().as_secs_f32();
        if elapsed >= 1.0 {
            self.rate = (self.steps - self.rate_steps) as f32 / elapsed;
            self.rate_steps = self.steps;
            self.rate_clock = Instant::now();
        }
    }

    /// The edge of the body: lines between neighbouring hips.
    pub fn body_outline(&self) -> Vec<(Vec3, Vec3)> {
        let hips: Vec<Vec3> = self.robot.children(self.robot.root()).map(|id| self.robot.ball(id).position()).collect();
        // L1–L4 run front to back, then R1–R4 do.
        let half = LEGS / 2;
        let around: Vec<usize> = (0..half).chain((half..LEGS).rev()).collect();
        (0..LEGS).map(|i| (hips[around[i]], hips[around[(i + 1) % LEGS]])).collect()
    }

    /// A 5 cm grid lying on the ground around the robot, so its motion shows.
    pub fn ground_lines(&self) -> Vec<(Vec3, Vec3)> {
        let centre = (self.robot.head_position() / LINE_SPACING).round();
        let point = |i: i32, j: i32| {
            let (x, y) = ((centre.x + i as f32) * LINE_SPACING, (centre.y + j as f32) * LINE_SPACING);
            Vec3::new(x, y, self.terrain.height(x, y))
        };
        let along = -LINE_REACH..LINE_REACH;
        let across = -LINE_REACH..=LINE_REACH;
        across
            .flat_map(|k| along.clone().map(move |i| (i, k)))
            .flat_map(|(i, k)| [(point(i, k), point(i + 1, k)), (point(k, i), point(k, i + 1))])
            .collect()
    }

    pub fn draw_panel(&mut self, ui: &imgui::Ui, scale: f32) {
        ui.window("Walk")
            .position([320.0 * scale, 10.0 * scale], imgui::Condition::FirstUseEver)
            .always_auto_resize(true)
            .build(|| {
                ui.text("W S: forwards, back    A D: left, right    Q E: turn");
                ui.text("The walking controller by itself, without a network.");
                ui.separator();
                for (label, gait) in [("Tetrapod", Gait::Tetrapod), ("Ripple", Gait::Ripple)] {
                    if ui.radio_button_bool(label, self.command.gait == gait) {
                        self.command.gait = gait;
                    }
                    ui.same_line();
                }
                ui.new_line();
                ui.slider_config("Speed", 0.1, 1.0).display_format("%.2f of top").build(&mut self.speed);
                ui.slider_config("Height (m)", 0.055, 0.070).display_format("%.3f").build(&mut self.command.height);
                ui.slider_config("Step height (m)", 0.008, 0.022).display_format("%.3f").build(&mut self.command.step_height);
                ui.slider_config("Steps per second", 0.4, 1.5).display_format("%.2f").build(&mut self.command.frequency);
                ui.separator();
                let velocity = self.simulation.solver.velocities(0).head_linear;
                let position = self.robot.head_position();
                let hip_height = position.z - self.terrain.height(position.x, position.y);
                ui.text(format!("{:.3} m/s, hips {:.0} mm above the ground", velocity.length(), 1000.0 * hip_height));
                ui.text(format!(
                    "Hardest working servo: {:.3} N m (rated {:.3}), {:.0}% of its voltage",
                    self.torque,
                    self.simulation.servo.rated(),
                    100.0 * self.line_use
                ));
                ui.text(format!("{:.0}% of real time", 100.0 * self.rate * self.time_step));
                ui.checkbox("Camera follows the robot", &mut self.follow);
            });
    }
}

/// The recorded walk, over `t` from 0 to 1: forwards, turning, sideways, standing.
fn script(t: f32) -> Steering {
    match t {
        t if t < 0.45 => [1.0, 0.0, 0.0],
        t if t < 0.70 => [0.0, 0.0, 0.9],
        t if t < 0.92 => [0.0, 1.0, 0.0],
        _ => [0.0, 0.0, 0.0],
    }
}

/// Ball and stick sizes for `robot`, which is a fifteenth of the demo spider's size.
pub fn robot_style(robot: &SpiderMech) -> MeshStyle {
    MeshStyle {
        root_radius: 0.018,
        ball_radius: 0.008,
        foot_radius: robot.ids().map(|id| robot.contact_radius(id)).fold(f32::INFINITY, f32::min),
        stick_radius: 0.75 * robot.physics.leg_radius,
        ..MeshStyle::default()
    }
}
