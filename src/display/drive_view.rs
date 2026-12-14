//! The display's side of driving a trained spider: steps the policy in real
//! time with the direction the player holds, and shows how it is going.

use std::time::Instant;

use glam::{Quat, Vec2, Vec3};

use crate::gpu_physics::SpiderMech;
use crate::training::Driver;

/// Policy steps per second of simulated time.
const STEP_RATE: f32 = 60.0;
/// Most policy steps per drawn frame. When the GPU cannot keep up, the
/// spider moves in slow motion instead of the window freezing.
const MAX_STEPS_PER_FRAME: usize = 4;

pub struct DriveView {
    pub driver: Driver,
    pub spider: SpiderMech,
    /// Whether the camera follows the spider.
    pub follow: bool,
    /// Simulated time owed to real time, in s.
    owed: f32,
    /// Policy steps per real second, measured over the last second.
    rate: f32,
    rate_steps: u64,
    rate_clock: Instant,
    /// Whether a key is held.
    steering: bool,
}

impl DriveView {
    pub fn new(driver: Driver) -> Self {
        let mut view = Self {
            driver,
            spider: SpiderMech::demo(),
            follow: true,
            owed: 0.0,
            rate: 0.0,
            rate_steps: 0,
            rate_clock: Instant::now(),
            steering: false,
        };
        view.show_pose();
        view
    }

    /// Advances the spider by `dt` seconds of real time, steering towards
    /// `direction` on the ground (or stopping if `None`).
    pub fn update(&mut self, dt: f32, direction: Option<Vec2>) {
        self.steering = direction.is_some();
        self.owed = (self.owed + dt).min(MAX_STEPS_PER_FRAME as f32 / STEP_RATE);
        let mut steps = 0;
        while self.owed >= 1.0 / STEP_RATE && steps < MAX_STEPS_PER_FRAME {
            self.driver.step(direction);
            self.owed -= 1.0 / STEP_RATE;
            steps += 1;
        }
        self.show_pose();

        let elapsed = self.rate_clock.elapsed().as_secs_f32();
        if elapsed >= 1.0 {
            self.rate = (self.driver.steps - self.rate_steps) as f32 / elapsed;
            self.rate_steps = self.driver.steps;
            self.rate_clock = Instant::now();
        }
    }

    fn show_pose(&mut self) {
        let q = self.driver.pose();
        self.spider.set_head_pose(Vec3::from_slice(&q[0..3]), Quat::from_slice(&q[3..7]));
        self.spider.set_joint_angles(&q[7..]);
    }

    pub fn draw_panel(&mut self, ui: &imgui::Ui, scale: f32) {
        ui.window("Drive")
            .position([320.0 * scale, 10.0 * scale], imgui::Condition::FirstUseEver)
            .always_auto_resize(true)
            .build(|| {
                ui.text("W A S D: walk away from, left of, towards, right of the camera");
                ui.text("Let go to stop. The green ball is where it is walking to.");
                ui.separator();
                ui.text(format!("Policy {}", self.driver.policy.display()));
                ui.text(format!("Normaliser {}", self.driver.normalizer_source));
                ui.text(format!(
                    "{:.1} s simulated, {:.0} steps/s ({:.0}% of real time)",
                    self.driver.steps as f32 / STEP_RATE,
                    self.rate,
                    100.0 * self.rate / STEP_RATE
                ));
                let head = self.spider.head_position();
                let ground = crate::terrain::Terrain::height(self.driver.terrain(), head.x, head.y);
                ui.text(format!("Head {:.2} m above the ground, falls {}", head.z - ground, self.driver.falls));
                ui.text(if self.steering { "Walking" } else { "Standing" });
                ui.checkbox("Camera follows the spider", &mut self.follow);
            });
    }
}
