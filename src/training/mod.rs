//! Training with PPO: the planner network of the real robot
//! (`network/planner-training.typ`), and the demo spider's older end-to-end
//! policy (`network/goal.typ`, `network/training.typ`). Both go through the
//! same [`Trainer`], as an [`Environment`].
//!
//! * [`planner`]     – [`PlannerEnvironment`]: the real robot, its walking controller and random servos.
//! * [`evaluate`]    – compares a trained planner with the plain walking code.
//! * [`watch`]       – one robot walking from target to target under a trained planner, for the display.
//! * [`planner_kernel`] – the GPU kernels that score its decisions and observe.
//!
//! * [`env_kernel`]  – the demo spider's GPU kernel that scores steps, restarts episodes and observes.
//! * [`environment`] – [`GpuEnvironment`]: physics plus that kernel, for many spiders at once.
//! * [`scan`]        – the height scan, sampled on the GPU with Burn.
//! * [`model`]       – the scan encoder, actor and critic.
//! * [`ppo`]         – [`Trainer`]: rollouts, advantages and updates.
//! * [`winners`]     – each round's best episode, recorded for replay.
//! * [`run`]         – training on a background thread, saving, reporting to the display.

pub mod drive;
pub mod env_kernel;
pub mod environment;
pub mod model;
pub mod evaluate;
pub mod planner;
pub mod planner_kernel;
pub mod ppo;
pub mod run;
pub mod scan;
pub mod watch;
pub mod winners;

pub use drive::Driver;
pub use environment::{EnvConfig, Environment, GpuEnvironment};
pub use planner::{PlannerConfig, PlannerEnvironment};
pub use ppo::{IterationReport, TrainConfig, Trainer};
pub use run::{TrainingMessage, TrainingRun};
pub use winners::Winner;
