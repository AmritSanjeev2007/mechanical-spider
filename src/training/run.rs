//! A training run in the background: the trainer works on its own thread,
//! saves every round's winner and policy, and reports to the display.
//!
//! ```text
//! runs/<start time>/
//!     winners/round_00001.json    the round's best episode, pose by pose
//!     policies/policy_round_00001.bpk   the actor at the end of that round
//! ```

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::gpu_physics::SpiderMech;
use crate::robot::RobotDesign;
use crate::terrain::HeightField;

use super::environment::EnvConfig;
use super::planner::{self, PlannerConfig};
use super::ppo::{curriculum_terrains, IterationReport, TrainConfig, Trainer};
use super::winners::Winner;

/// What the training thread tells the display.
pub enum TrainingMessage {
    Started { scan_side: usize },
    Progress(IterationReport),
    Winner(Box<Winner>),
    Failed(String),
}

/// What to train.
#[derive(Clone)]
pub enum Task {
    /// The planner network of the real robot, over its walking controller.
    Planner(PlannerConfig, RobotDesign),
    /// The demo spider's end-to-end policy.
    Demo(EnvConfig),
}

/// The display's end of a training run.
pub struct TrainingRun {
    pub messages: Receiver<TrainingMessage>,
    /// The terrain of every curriculum level, the same the trainer uses.
    pub terrains: Vec<HeightField>,
    pub directory: PathBuf,
    /// What is being trained, to draw.
    pub spider: SpiderMech,
    stop: Arc<AtomicBool>,
}

impl TrainingRun {
    /// Asks the training thread to stop after its current iteration.
    pub fn stop(&self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

impl Drop for TrainingRun {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Starts training on a new thread.
///
/// `iterations` ends it after so many iterations.
pub fn start(config: TrainConfig, task: Task, iterations: Option<usize>) -> TrainingRun {
    let (size, spacing, seed) = (config.terrain_size, config.terrain_spacing, config.seed);
    let (terrains, spider) = match &task {
        Task::Planner(c, design) => (planner::terrains(c.levels, size, spacing, seed), design.spider()),
        Task::Demo(c) => (curriculum_terrains(c.levels, size, spacing, seed), SpiderMech::demo()),
    };
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    let directory = PathBuf::from("runs").join(stamp.to_string());
    let stop = Arc::new(AtomicBool::new(false));
    let (sender, messages) = mpsc::channel();

    let thread_terrains = terrains.clone();
    let thread_directory = directory.clone();
    let thread_stop = stop.clone();
    std::thread::Builder::new()
        .name("training".into())
        .spawn(move || {
            let failed = sender.clone();
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                train(config, task, iterations, thread_terrains, thread_directory, thread_stop, sender)
            }));
            let message = match outcome {
                Ok(Ok(())) => return,
                Ok(Err(error)) => error.to_string(),
                Err(panic) => panic
                    .downcast_ref::<String>()
                    .cloned()
                    .or_else(|| panic.downcast_ref::<&str>().map(|s| s.to_string()))
                    .unwrap_or_else(|| "training panicked".into()),
            };
            eprintln!("training stopped: {message}");
            let _ = failed.send(TrainingMessage::Failed(message));
        })
        .expect("failed to start the training thread");

    TrainingRun { messages, terrains, directory, spider, stop }
}

fn train(
    config: TrainConfig,
    task: Task,
    iterations: Option<usize>,
    terrains: Vec<HeightField>,
    directory: PathBuf,
    stop: Arc<AtomicBool>,
    sender: Sender<TrainingMessage>,
) -> std::io::Result<()> {
    let environments = config.environments;
    let mut trainer = match task {
        Task::Planner(c, design) => Trainer::for_planner(config, c, design, terrains),
        Task::Demo(c) => Trainer::with_terrains(config, c, terrains),
    };
    println!("training {environments} robots, height scan {0}×{0}; saving to {1}", trainer.scan_side(), directory.display());
    let _ = sender.send(TrainingMessage::Started { scan_side: trainer.scan_side() });
    std::fs::create_dir_all(directory.join("winners"))?;

    let mut done = 0;
    while !stop.load(Ordering::Relaxed) && iterations.is_none_or(|n| done < n) {
        let (report, winners) = trainer.iterate();
        done += 1;
        println!(
            "iteration {:>5}  {:>7.0} steps/s  return {:>7.2}  success {:>5.1}%  falls {:>5.1}%  height {:.3} m  level {:.2}  kl {:.4}  lr {:.1e}",
            report.iteration,
            report.steps_per_second,
            report.mean_return,
            100.0 * report.success_rate,
            100.0 * report.fall_rate,
            report.mean_height,
            report.mean_level,
            report.kl,
            report.learning_rate,
        );
        let _ = sender.send(TrainingMessage::Progress(report));
        for winner in winners {
            let path = directory.join("winners").join(format!("round_{:05}.json", winner.round));
            std::fs::write(&path, serde_json::to_string(&winner).map_err(std::io::Error::other)?)?;
            trainer.save_policy(&directory.join("policies"), winner.round)?;
            println!(
                "round {} winner: {} on level {}, return {:.1}, {:.1} s, saved {}",
                winner.round,
                winner.outcome,
                winner.level,
                winner.episode_return,
                winner.seconds(),
                path.display()
            );
            if sender.send(TrainingMessage::Winner(Box::new(winner))).is_err() {
                return Ok(()); // the display has closed
            }
        }
    }
    Ok(())
}
