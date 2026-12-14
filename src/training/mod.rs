//! Training the network of `network/goal.typ` with PPO, as planned in
//! `network/training.typ`.
//!
//! * [`env_kernel`]  – the GPU kernel that scores steps, restarts episodes and observes.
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
pub mod ppo;
pub mod run;
pub mod scan;
pub mod winners;

pub use drive::Driver;
pub use environment::{EnvConfig, GpuEnvironment};
pub use ppo::{IterationReport, TrainConfig, Trainer};
pub use run::{TrainingMessage, TrainingRun};
pub use winners::Winner;
