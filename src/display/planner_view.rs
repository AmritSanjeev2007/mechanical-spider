//! The display's side of watching a trained planner: plays the poses its
//! simulation sends (`training::watch`) in real time and shows what the
//! network is deciding.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

use glam::{Quat, Vec2, Vec3};

use crate::gpu_physics::SpiderMech;
use crate::training::watch::{Frame, Watch, AHEAD};
use crate::walking::controller::{CMD_FREQUENCY, CMD_GAIT, CMD_HEIGHT, CMD_OFFSETS, CMD_STEP_HEIGHT, CMD_VX, CMD_VY, CMD_YAW_RATE};
use crate::walking::LEGS;

use super::mesh_renderer::MeshStyle;
use super::walk_view::{robot_style, Recording, STEPS_PER_RECORDED_FRAME};

/// Seconds per pose the simulation sends.
const TIME_STEP: f32 = 0.01;
/// Shortest time between drawn frames: 30 per second. One robot's physics takes
/// a laptop's GPU nearly all of real time, and every frame drawn holds it up.
const FRAME_TIME: Duration = Duration::from_millis(33);

pub struct PlannerView {
    pub watch: Watch,
    pub robot: SpiderMech,
    pub style: MeshStyle,
    pub follow: bool,
    pub frame: Option<Frame>,
    pub recording: Option<Recording>,
    /// What is walking, and on what, for the panel.
    title: String,
    /// Poses received and not shown yet.
    waiting: VecDeque<Frame>,
    owed: f32,
    /// Share of real time the simulation keeps up with, averaged over about a second.
    rate: f32,
    drawn: Instant,
}

impl PlannerView {
    pub fn new(watch: Watch, title: String) -> Self {
        let robot = watch.design.spider();
        Self { style: robot_style(&robot), robot, watch, follow: true, frame: None, recording: None, title, waiting: VecDeque::new(), owed: 0.0, rate: 1.0, drawn: Instant::now() }
    }

    /// Shows the next `dt` seconds, or the next frame when recording.
    /// `direction` is where the held keys point on the ground.
    pub fn update(&mut self, dt: f32, direction: Option<Vec2>) {
        *self.watch.steering.lock().unwrap() = direction.map(|d| d.normalize_or_zero()).filter(|d| *d != Vec2::ZERO);
        if self.recording.is_some() {
            for _ in 0..STEPS_PER_RECORDED_FRAME {
                self.frame = self.watch.frames.recv().ok().or(self.frame.take());
            }
        } else {
            std::thread::sleep(FRAME_TIME.saturating_sub(self.drawn.elapsed()));
            self.drawn = Instant::now();
            while self.waiting.len() < AHEAD {
                let Ok(frame) = self.watch.frames.try_recv() else { break };
                self.waiting.push_back(frame);
            }
            // Poses come ten at a time. When the simulation is behind, few are waiting:
            // play them slower, so the robot moves in even slow motion instead of jerks.
            let speed = (self.waiting.len() as f32 / AHEAD as f32).clamp(0.1, 1.0);
            self.owed = (self.owed + speed * dt).min(0.1);
            let shown = ((self.owed / TIME_STEP) as usize).min(self.waiting.len());
            self.frame = self.waiting.drain(..shown).next_back().or(self.frame.take());
            self.owed -= shown as f32 * TIME_STEP;
            if dt > 0.0 && self.frame.is_some() {
                self.rate += (shown as f32 * TIME_STEP / dt - self.rate) * dt.min(1.0);
            }
        }
        if let Some(frame) = &self.frame {
            let q = &frame.pose;
            self.robot.set_head_pose(Vec3::from_slice(&q[0..3]), Quat::from_slice(&q[3..7]));
            self.robot.set_joint_angles(&q[7..]);
        }
    }

    pub fn draw_panel(&mut self, ui: &imgui::Ui, scale: f32) {
        ui.window("Planner")
            .position([320.0 * scale, 10.0 * scale], imgui::Condition::FirstUseEver)
            .always_auto_resize(true)
            .build(|| {
                ui.text(&self.title);
                ui.text("It walks to the green ball, then to the next.");
                ui.text("W A S D: send it away from, left of, towards, right of the camera");
                ui.separator();
                let Some(frame) = &self.frame else {
                    ui.text("Preparing the GPU programs: up to a minute...");
                    return;
                };
                let c = &frame.command;
                let distance = Vec3::from_slice(&frame.pose).truncate().distance(frame.target.truncate());
                ui.text(format!("Reached {} targets, fell {} times; {:.2} m to go", frame.arrivals, frame.falls, distance));
                ui.separator();
                ui.text("Decided ten times a second:");
                ui.text(format!("Speed {:+.0} mm/s ahead, {:+.0} mm/s left, turn {:+.2} rad/s", 1e3 * c[CMD_VX], 1e3 * c[CMD_VY], c[CMD_YAW_RATE]));
                ui.text(format!("Body height {:.0} mm, step height {:.0} mm", 1e3 * c[CMD_HEIGHT], 1e3 * c[CMD_STEP_HEIGHT]));
                ui.text(format!("{}, {:.2} steps per second", if c[CMD_GAIT] > 0.0 { "Ripple" } else { "Tetrapod" }, c[CMD_FREQUENCY]));
                let shift = c[CMD_OFFSETS..][..2 * LEGS].chunks(2).map(|o| Vec2::from_slice(o).length()).sum::<f32>() / LEGS as f32;
                ui.text(format!("Footholds moved by {:.1} mm on average", 1e3 * shift));
                ui.separator();
                ui.text(format!("{:.0}% of real time", 100.0 * self.rate));
                ui.checkbox("Camera follows the robot", &mut self.follow);
            });
    }
}
