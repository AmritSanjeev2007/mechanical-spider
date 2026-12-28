//! The display's side of a training run: replays the latest round winner on
//! its terrain, with the target marked, and shows how training is going.
//!
//! Training itself runs on its own thread and is never drawn: only the
//! winners it sends are.

use glam::{Quat, Vec3};

use crate::gpu_physics::SpiderMech;
use crate::training::{IterationReport, TrainingMessage, TrainingRun, Winner};

/// Pause on the last frame before the replay starts again, in s.
const END_PAUSE: f32 = 1.0;

pub struct TrainingView {
    pub run: TrainingRun,
    pub report: Option<IterationReport>,
    pub winner: Option<Winner>,
    pub winners_seen: usize,
    pub scan_side: Option<usize>,
    pub error: Option<String>,
    /// Seconds into the current replay.
    time: f32,
    pub spider: SpiderMech,
    /// Whether the camera follows the spider.
    pub follow: bool,
}

impl TrainingView {
    pub fn new(run: TrainingRun) -> Self {
        Self {
            spider: run.spider.clone(),
            run,
            report: None,
            winner: None,
            winners_seen: 0,
            scan_side: None,
            error: None,
            time: 0.0,
            follow: true,
        }
    }

    /// Takes in the training thread's messages and advances the replay by
    /// `dt` seconds. Returns the terrain level to show if a new winner
    /// arrived on a different one.
    pub fn update(&mut self, dt: f32) -> Option<usize> {
        let mut new_level = None;
        while let Ok(message) = self.run.messages.try_recv() {
            match message {
                TrainingMessage::Started { scan_side } => self.scan_side = Some(scan_side),
                TrainingMessage::Progress(report) => self.report = Some(report),
                TrainingMessage::Winner(winner) => {
                    if self.winner.as_ref().is_none_or(|w| w.level != winner.level) {
                        new_level = Some(winner.level);
                    }
                    self.winner = Some(*winner);
                    self.winners_seen += 1;
                    self.time = 0.0;
                }
                TrainingMessage::Failed(error) => self.error = Some(error),
            }
        }

        if let Some(winner) = &self.winner {
            let frames = winner.frame_count();
            if frames > 0 {
                self.time += dt;
                let rate = winner.frames_per_second();
                let length = frames as f32 / rate + END_PAUSE;
                if self.time > length {
                    self.time %= length;
                }
                // Between two frames: the planner's are only 10 per second.
                let at = (self.time * rate).min((frames - 1) as f32);
                let (a, b) = (winner.frame(at as usize), winner.frame((at as usize + 1).min(frames - 1)));
                let t = at.fract();
                let position = Vec3::from_slice(&a[0..3]).lerp(Vec3::from_slice(&b[0..3]), t);
                let orientation = Quat::from_slice(&a[3..7]).slerp(Quat::from_slice(&b[3..7]), t);
                let angles: Vec<f32> = a[7..].iter().zip(&b[7..]).map(|(a, b)| a + (b - a) * t).collect();
                self.spider.set_head_pose(position, orientation);
                self.spider.set_joint_angles(&angles);
            }
        }
        new_level
    }

    /// Which frame of how many is showing.
    pub fn frame(&self) -> Option<(usize, usize)> {
        self.winner.as_ref().map(|w| {
            let frames = w.frame_count();
            (((self.time * w.frames_per_second()) as usize).min(frames.saturating_sub(1)), frames)
        })
    }

    pub fn draw_panel(&mut self, ui: &imgui::Ui, scale: f32) {
        ui.window("Training")
            .position([320.0 * scale, 10.0 * scale], imgui::Condition::FirstUseEver)
            .always_auto_resize(true)
            .build(|| {
                ui.text(format!("Saving to {}", self.run.directory.display()));
                if let Some(side) = self.scan_side {
                    ui.text(format!("Height scan {side} x {side}"));
                }
                if let Some(error) = &self.error {
                    ui.text_wrapped(format!("Training stopped: {error}"));
                }
                match &self.report {
                    None => ui.text("Starting (the first iteration compiles the GPU kernels)..."),
                    Some(r) => {
                        ui.text(format!("Iteration {}, {} steps, {:.0} steps/s", r.iteration, r.total_steps, r.steps_per_second));
                        if r.episodes > 0 {
                            ui.text(format!(
                                "{} episodes: return {:.1}, success {:.0}%, falls {:.0}%",
                                r.episodes,
                                r.mean_return,
                                100.0 * r.success_rate,
                                100.0 * r.fall_rate
                            ));
                            ui.text(format!("Mean height {:.3} m", r.mean_height));
                        }
                        ui.text(format!("Mean level {:.2}, exploration {:.2}", r.mean_level, r.mean_std));
                        ui.text(format!("KL {:.4}, learning rate {:.1e}", r.kl, r.learning_rate));
                    }
                }
                ui.separator();
                match (&self.winner, self.frame()) {
                    (Some(w), Some((frame, frames))) => {
                        ui.text(format!("Winner of round {} (iteration {})", w.round, w.iteration));
                        ui.text(format!(
                            "{} on terrain {}, return {:.1}, {:.1} s",
                            w.outcome,
                            w.level,
                            w.episode_return,
                            w.seconds()
                        ));
                        ui.text(format!("Mean height {:.3} m, frame {}/{}", w.mean_height, frame + 1, frames));
                    }
                    _ => ui.text_wrapped("The first winner arrives after one round (one episode length of simulated time)."),
                }
                ui.checkbox("Camera follows the spider", &mut self.follow);
            });
    }
}
