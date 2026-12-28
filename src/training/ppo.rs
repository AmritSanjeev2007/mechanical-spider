//! PPO (`network/training.typ` §4): collect a rollout from every spider,
//! then learn from it, again and again.
//!
//! Per policy step of the rollout:
//! 1. Burn samples the height scans and runs the actor and critic (GPU);
//! 2. the physics and environment kernels step every spider (GPU);
//! 3. small arrays (observations, rewards, poses) come back for the rollout
//!    buffer and the winner recorder.
//!
//! Then advantages are computed (GAE) and both networks are trained for a
//! few epochs on minibatches, recomputing each minibatch's scans on the GPU.

use std::f32::consts::{E, PI};
use std::path::{Path, PathBuf};
use std::time::Instant;

use burn::grad_clipping::GradientClippingConfig;
use burn::optim::{AdamConfig, GradientsAccumulator, GradientsParams, ModuleOptimizer};
use burn::prelude::*;
use burn::tensor::Distribution;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;

use crate::gpu_physics::SpiderMech;
use crate::robot::RobotDesign;
use crate::terrain::{Generator, Grid, HeightField};

use super::env_kernel::{DONE_NO, DONE_TIME_OUT, FINISHED_FLAG, FINISHED_FLOATS, FINISHED_MEAN_HEIGHT, FINISHED_OUTCOME, FINISHED_RETURN, SCAN_POSE};
use super::environment::{EnvConfig, Environment, GpuEnvironment, Observation};
use super::model::{ActorCritic, ModelConfig};
use super::planner::{self, PlannerConfig, PlannerEnvironment, MAP_SIDE};
use super::scan::HeightScan;
use super::winners::{Winner, WinnerRecorder};

/// Every setting of a training run that is not part of the task.
#[derive(Debug, Clone)]
pub struct TrainConfig {
    /// Spiders simulated side by side.
    pub environments: usize,
    /// Policy steps per spider per iteration.
    pub horizon: usize,
    pub epochs: usize,
    pub minibatches: usize,
    pub gamma: f32,
    pub lambda: f32,
    pub clip: f32,
    /// Starting learning rate; adapted to keep the KL divergence near `target_kl`.
    pub learning_rate: f64,
    pub target_kl: f32,
    pub value_weight: f32,
    pub entropy_weight: f32,
    pub max_gradient_norm: f32,
    /// Starting exploration spread σ of the actions.
    pub initial_std: f32,
    /// Height scan: this many times the spider's wingspan across...
    pub scan_scale: f32,
    /// ...with points this far apart, in m (the terrains' spacing).
    pub scan_spacing: f32,
    /// Size of each terrain, in m, and its grid spacing.
    pub terrain_size: f32,
    pub terrain_spacing: f32,
    pub seed: u64,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            environments: 1024,
            horizon: 24,
            epochs: 5,
            minibatches: 8,
            gamma: 0.99,
            lambda: 0.95,
            clip: 0.2,
            learning_rate: 3e-4,
            target_kl: 0.01,
            value_weight: 1.0,
            entropy_weight: 0.005,
            max_gradient_norm: 1.0,
            initial_std: 0.5,
            scan_scale: 1.5,
            scan_spacing: 0.05,
            terrain_size: 20.0,
            terrain_spacing: 0.05,
            seed: 0,
        }
    }
}

/// The terrain of each curriculum level: flat at level 0, then hills and
/// rough ground that grow evenly to their full size at the last level.
pub fn curriculum_terrains(levels: usize, size: f32, spacing: f32, seed: u64) -> Vec<HeightField> {
    (0..levels).map(|level| curriculum_terrain(level, levels, size, spacing, seed)).collect()
}

/// The terrain of one curriculum level out of `levels`.
pub fn curriculum_terrain(level: usize, levels: usize, size: f32, spacing: f32, seed: u64) -> HeightField {
    let grid = Grid::new(glam::Vec2::splat(size), spacing);
    let f = level as f32 / (levels.max(2) - 1) as f32;
    let seed = seed.wrapping_add(level as u64 * 1000);
    Generator::Layered(vec![
        Generator::Noise { amplitude: 0.3 * f, wavelength: 6.0, octaves: 3, roughness: 0.4, seed },
        Generator::Noise { amplitude: 0.05 * f, wavelength: 0.5, octaves: 4, roughness: 0.5, seed: seed + 1 },
    ])
    .generate(&grid)
}

/// The planner's height map on `terrains`: [`MAP_SIDE`] points across, zero
/// on level ground under a robot standing at its nominal height, 1 for ground
/// 2 cm higher.
pub fn planner_map(terrains: &[HeightField], design: &RobotDesign, spacing: f32, device: &Device) -> HeightScan {
    let mut map = HeightScan::new(terrains, MAP_SIDE, spacing, device);
    map.offset = design.stance.hip_plane_height_above_foot_centre + design.foot.radius;
    map.gain = 50.0;
    map
}

/// Where the normaliser of the policy file `policy` is saved:
/// `policy_round_N.bpk` → `normalizer_round_N.json`.
pub fn normalizer_path(policy: &Path) -> PathBuf {
    let name = policy.file_stem().and_then(|s| s.to_str()).unwrap_or("policy");
    policy.with_file_name(format!("{}.json", name.replacen("policy", "normalizer", 1)))
}

/// What one iteration did, for the log and the display.
#[derive(Debug, Clone, Default)]
pub struct IterationReport {
    pub iteration: usize,
    /// Policy steps simulated so far, over all spiders.
    pub total_steps: u64,
    pub steps_per_second: f32,
    /// Over the episodes that ended in this iteration (if any did).
    pub episodes: usize,
    pub mean_return: f32,
    pub success_rate: f32,
    pub fall_rate: f32,
    pub mean_height: f32,
    /// Mean curriculum level of the spiders now.
    pub mean_level: f32,
    pub policy_loss: f32,
    pub value_loss: f32,
    pub kl: f32,
    pub learning_rate: f64,
    pub mean_std: f32,
}

/// Running mean and variance of the body observation, to normalise it.
/// A policy only works with the normaliser it was trained with, so it is
/// saved next to every policy file.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Normalizer {
    count: f64,
    mean: Vec<f64>,
    m2: Vec<f64>,
}

impl Normalizer {
    pub fn new(size: usize) -> Self {
        Self { count: 0.0, mean: vec![0.0; size], m2: vec![0.0; size] }
    }

    /// Adds a batch of rows (Chan et al.'s parallel update).
    pub fn update(&mut self, rows: &[f32]) {
        let size = self.mean.len();
        let n = (rows.len() / size) as f64;
        for i in 0..size {
            let column = rows.iter().skip(i).step_by(size).map(|&v| v as f64);
            let batch_mean = column.clone().sum::<f64>() / n;
            let batch_m2: f64 = column.map(|v| (v - batch_mean).powi(2)).sum();
            let delta = batch_mean - self.mean[i];
            let total = self.count + n;
            self.mean[i] += delta * n / total;
            self.m2[i] += batch_m2 + delta * delta * self.count * n / total;
        }
        self.count += n;
    }

    pub fn apply(&self, rows: &[f32]) -> Vec<f32> {
        let size = self.mean.len();
        rows.iter()
            .enumerate()
            .map(|(i, &v)| {
                let k = i % size;
                let std = (self.m2[k] / self.count.max(1.0)).sqrt().max(1e-4);
                (((v as f64 - self.mean[k]) / std) as f32).clamp(-5.0, 5.0)
            })
            .collect()
    }
}

/// One iteration's experience, on the CPU.
#[derive(Default)]
struct Rollout {
    body: Vec<f32>,
    scan_poses: Vec<f32>,
    levels: Vec<f32>,
    actions: Vec<f32>,
    log_probs: Vec<f32>,
    values: Vec<f32>,
    rewards: Vec<f32>,
    dones: Vec<f32>,
    last_values: Vec<f32>,
}

pub struct Trainer {
    pub config: TrainConfig,
    pub terrains: Vec<HeightField>,
    environment: Box<dyn Environment>,
    scan: HeightScan,
    model: ActorCritic,
    optimizer: ModuleOptimizer,
    device: Device,
    normalizer: Normalizer,
    observation: Observation,
    recorder: WinnerRecorder,
    rng: StdRng,
    learning_rate: f64,
    iteration: usize,
    total_steps: u64,
    actions: usize,
    /// Values per spider in an observation, without the height scan.
    observed: usize,
}

impl Trainer {
    /// A trainer on [`curriculum_terrains`] for `config`.
    pub fn new(config: TrainConfig, env_config: EnvConfig) -> Self {
        let terrains = curriculum_terrains(env_config.levels, config.terrain_size, config.terrain_spacing, config.seed);
        Self::with_terrains(config, env_config, terrains)
    }

    /// A trainer on `terrains`, one per curriculum level, all the same grid.
    pub fn with_terrains(config: TrainConfig, env_config: EnvConfig, terrains: Vec<HeightField>) -> Self {
        let device = Device::default().autodiff();
        let round_steps = env_config.max_steps as usize;
        let environment = GpuEnvironment::new(config.environments, &terrains, env_config, config.seed);
        let scan = HeightScan::for_spider(&SpiderMech::demo(), config.scan_scale, &terrains, config.scan_spacing, &device);
        Self::with_environment(config, Box::new(environment), scan, terrains, round_steps, device)
    }

    /// A trainer of the planner network for the robot `design`, on the
    /// planner's terrains (see [`planner::terrains`]).
    pub fn for_planner(config: TrainConfig, planner_config: PlannerConfig, design: RobotDesign, terrains: Vec<HeightField>) -> Self {
        let device = Device::default().autodiff();
        let round_steps = planner_config.max_steps as usize;
        let scan = planner_map(&terrains, &design, config.scan_spacing, &device);
        let environment = PlannerEnvironment::new(design, config.environments, &terrains, planner_config, config.seed);
        Self::with_environment(config, Box::new(environment), scan, terrains, round_steps, device)
    }

    fn with_environment(
        config: TrainConfig,
        environment: Box<dyn Environment>,
        scan: HeightScan,
        terrains: Vec<HeightField>,
        round_steps: usize,
        device: Device,
    ) -> Self {
        let actions = environment.action_count();
        let observed = environment.observation_count();
        let model = ModelConfig::new(observed, scan.side, actions).with_initial_std(config.initial_std).init(&device);
        let optimizer =
            AdamConfig::new().with_grad_clipping(Some(GradientClippingConfig::Norm(config.max_gradient_norm))).init();
        let observation = environment.observe();
        let recorder =
            WinnerRecorder::new(config.environments, environment.pose_len(), round_steps, environment.steps_per_second(), &observation);
        let mut normalizer = Normalizer::new(observed);
        normalizer.update(&observation.body);
        Self {
            rng: StdRng::seed_from_u64(config.seed),
            learning_rate: config.learning_rate,
            config,
            terrains,
            environment,
            scan,
            model,
            optimizer,
            device,
            normalizer,
            observation,
            recorder,
            iteration: 0,
            total_steps: 0,
            actions,
            observed,
        }
    }

    /// Points along each side of the height scan.
    pub fn scan_side(&self) -> usize {
        self.scan.side
    }

    /// One collect-and-learn iteration. Also returns the winner of the round
    /// if this iteration ended one.
    pub fn iterate(&mut self) -> (IterationReport, Vec<Winner>) {
        let started = Instant::now();
        self.iteration += 1;
        let (rollout, finished, winners) = self.collect();
        let (policy_loss, value_loss, kl) = self.learn(&rollout);
        let samples = rollout.rewards.len();
        self.total_steps += samples as u64;

        let episodes = finished.len();
        let mean = |f: &dyn Fn(&[f32]) -> f32| {
            if episodes == 0 { 0.0 } else { finished.iter().map(|e| f(e)).sum::<f32>() / episodes as f32 }
        };
        let log_std: Vec<f32> = self.model.actor.log_std().into_data().try_into_vec().unwrap();
        let report = IterationReport {
            iteration: self.iteration,
            total_steps: self.total_steps,
            steps_per_second: samples as f32 / started.elapsed().as_secs_f32(),
            episodes,
            mean_return: mean(&|e| e[FINISHED_RETURN]),
            success_rate: mean(&|e| (e[FINISHED_OUTCOME] == 1.0) as u8 as f32),
            fall_rate: mean(&|e| (e[FINISHED_OUTCOME] == 2.0) as u8 as f32),
            mean_height: mean(&|e| e[FINISHED_MEAN_HEIGHT]),
            mean_level: self.observation.terrain_index.iter().map(|&l| self.environment.level(l as usize) as f32).sum::<f32>()
                / self.observation.terrain_index.len() as f32,
            policy_loss,
            value_loss,
            kl,
            learning_rate: self.learning_rate,
            mean_std: log_std.iter().map(|l| l.exp()).sum::<f32>() / log_std.len() as f32,
        };
        (report, winners)
    }

    /// Most spiders or transitions sent through the networks at once. Each
    /// scan sample makes a dozen temporary tensors of its `side²` values per
    /// row, so a larger batch overflows GPU buffers (wgpu caps a single buffer,
    /// often at 128 MB or 2 GB, and the card's memory runs out soon after).
    /// That is 512 rows of the demo spider's 127 × 127 scan.
    fn chunk(&self) -> usize {
        (512 * 127 * 127 / (self.scan.side * self.scan.side)).clamp(1, 4096)
    }

    /// Body observations (normalised) and scan inputs as tensors on `device`.
    fn inputs(&self, body: &[f32], scan_poses: &[f32], levels: &[f32], device: &Device) -> (Tensor<2>, Tensor<4>) {
        let n = levels.len();
        let body = Tensor::from_data(TensorData::new(body.to_vec(), [n, self.observed]), device);
        let poses = Tensor::from_data(TensorData::new(scan_poses.to_vec(), [n, SCAN_POSE]), device);
        let levels = Tensor::from_data(TensorData::new(levels.to_vec(), [n]), device);
        (body, self.scan.sample(poses, levels, device))
    }

    fn collect(&mut self) -> (Rollout, Vec<Vec<f32>>, Vec<Winner>) {
        let model = self.model.valid();
        let device = self.device.clone().inner();
        let n = self.config.environments;
        let a = self.actions;
        let chunk = self.chunk();
        let mut rollout = Rollout::default();
        let mut finished = Vec::new();
        let mut winners = Vec::new();
        let log_std = model.actor.log_std();

        for _ in 0..self.config.horizon {
            self.normalizer.update(&self.observation.body);
            let body = self.normalizer.apply(&self.observation.body);
            let levels: Vec<f32> = self.observation.terrain_index.iter().map(|&l| l as f32).collect();
            let mut means = Vec::new();
            let mut values: Vec<f32> = Vec::with_capacity(n);
            for start in (0..n).step_by(chunk) {
                let end = (start + chunk).min(n);
                let (body_t, scan_t) = self.inputs(
                    &body[start * self.observed..end * self.observed],
                    &self.observation.scan_poses[start * SCAN_POSE..end * SCAN_POSE],
                    &levels[start..end],
                    &device,
                );
                means.push(model.actor.forward(body_t.clone(), scan_t.clone()));
                values.extend(model.critic.forward(body_t, scan_t).into_data().try_into_vec::<f32>().unwrap());
            }
            let means = Tensor::cat(means, 0);
            // a = μ + σ ε, and log N(a; μ, σ²).
            let noise = Tensor::<2>::random([n, a], Distribution::Normal(0.0, 1.0), &device);
            let std = log_std.clone().exp().unsqueeze::<2>();
            let sampled = means + noise.clone() * std;
            let log_probs = (noise.powi_scalar(2) * -0.5 - log_std.clone().unsqueeze::<2>()).sum_dim(1).squeeze_dim::<1>(1)
                - 0.5 * a as f32 * (2.0 * PI).ln();
            let actions: Vec<f32> = sampled.into_data().try_into_vec().unwrap();
            let log_probs: Vec<f32> = log_probs.into_data().try_into_vec().unwrap();

            let applied: Vec<f32> = actions.iter().map(|x| x.clamp(-1.0, 1.0)).collect();
            let result = self.environment.step(&applied);
            let next = self.environment.observe();

            // A time-out cuts an episode short: credit what the critic expects it would still earn.
            let mut rewards = result.rewards.clone();
            for i in 0..n {
                if result.dones[i] == DONE_TIME_OUT {
                    rewards[i] += self.config.gamma * values[i];
                }
            }
            for env in 0..n {
                let f = &result.finished[env * FINISHED_FLOATS..(env + 1) * FINISHED_FLOATS];
                if f[FINISHED_FLAG] > 0.5 {
                    finished.push(f.to_vec());
                }
            }
            winners.extend(self.recorder.record(&result, &next, self.iteration));

            rollout.body.extend(body);
            rollout.scan_poses.extend_from_slice(&self.observation.scan_poses);
            rollout.levels.extend(levels);
            rollout.actions.extend(actions);
            rollout.log_probs.extend(log_probs);
            rollout.values.extend(values);
            rollout.rewards.extend(rewards);
            rollout.dones.extend(result.dones.iter().map(|&d| if d == DONE_NO { 0.0 } else { 1.0 }));
            self.observation = next;
        }

        let body = self.normalizer.apply(&self.observation.body);
        let levels: Vec<f32> = self.observation.terrain_index.iter().map(|&l| l as f32).collect();
        for start in (0..n).step_by(chunk) {
            let end = (start + chunk).min(n);
            let (body_t, scan_t) = self.inputs(
                &body[start * self.observed..end * self.observed],
                &self.observation.scan_poses[start * SCAN_POSE..end * SCAN_POSE],
                &levels[start..end],
                &device,
            );
            rollout.last_values.extend(model.critic.forward(body_t, scan_t).into_data().try_into_vec::<f32>().unwrap());
        }
        (rollout, finished, winners)
    }

    /// Generalised advantage estimation, backwards over the rollout.
    fn advantages(&self, rollout: &Rollout) -> (Vec<f32>, Vec<f32>) {
        let n = self.config.environments;
        let h = self.config.horizon;
        let (gamma, lambda) = (self.config.gamma, self.config.lambda);
        let mut advantages = vec![0.0; n * h];
        for env in 0..n {
            let mut running = 0.0;
            for t in (0..h).rev() {
                let i = t * n + env;
                let next_value = if t + 1 < h { rollout.values[(t + 1) * n + env] } else { rollout.last_values[env] };
                let alive = 1.0 - rollout.dones[i];
                let delta = rollout.rewards[i] + gamma * next_value * alive - rollout.values[i];
                running = delta + gamma * lambda * alive * running;
                advantages[i] = running;
            }
        }
        let returns = advantages.iter().zip(&rollout.values).map(|(a, v)| a + v).collect();
        (advantages, returns)
    }

    fn learn(&mut self, rollout: &Rollout) -> (f32, f32, f32) {
        let (mut advantages, returns) = self.advantages(rollout);
        let count = advantages.len() as f32;
        let mean = advantages.iter().sum::<f32>() / count;
        let std = (advantages.iter().map(|a| (a - mean).powi(2)).sum::<f32>() / count).sqrt() + 1e-8;
        advantages.iter_mut().for_each(|a| *a = (*a - mean) / std);

        let total = rollout.rewards.len();
        let size = total / self.config.minibatches;
        let mut order: Vec<usize> = (0..total).collect();
        let (mut policy_losses, mut value_losses, mut kls) = (Vec::new(), Vec::new(), Vec::new());
        let a = self.actions;
        let chunk = self.chunk();

        for _ in 0..self.config.epochs {
            order.shuffle(&mut self.rng);
            for minibatch in order.chunks_exact(size) {
                // The minibatch goes through the networks in chunks; their gradients add up
                // to the minibatch's, since each chunk's loss is weighted by its share.
                let mut accumulator = GradientsAccumulator::<ActorCritic>::new();
                let (mut policy_sum, mut value_sum, mut kl_sum) = (0.0, 0.0, 0.0);
                for indices in minibatch.chunks(chunk) {
                    let share = indices.len() as f32 / minibatch.len() as f32;
                    let rows = |data: &[f32], width: usize| -> Vec<f32> {
                        indices.iter().flat_map(|&i| data[i * width..(i + 1) * width].iter().copied()).collect()
                    };
                    let device = self.device.clone();
                    let (body, scan) = self.inputs(
                        &rows(&rollout.body, self.observed),
                        &rows(&rollout.scan_poses, SCAN_POSE),
                        &rows(&rollout.levels, 1),
                        &device,
                    );
                    let m = indices.len();
                    let actions = Tensor::<2>::from_data(TensorData::new(rows(&rollout.actions, a), [m, a]), &device);
                    let old_log_probs = Tensor::<1>::from_data(TensorData::new(rows(&rollout.log_probs, 1), [m]), &device);
                    let batch_advantages = Tensor::<1>::from_data(TensorData::new(rows(&advantages, 1), [m]), &device);
                    let batch_returns = Tensor::<1>::from_data(TensorData::new(rows(&returns, 1), [m]), &device);

                    // log π_new(a|o) for a diagonal Gaussian.
                    let log_std = self.model.actor.log_std();
                    let means = self.model.actor.forward(body.clone(), scan.clone());
                    let row_log_std = log_std.clone().unsqueeze::<2>();
                    let z = (actions - means) / row_log_std.clone().exp();
                    let log_probs = (z.powi_scalar(2) * -0.5 - row_log_std).sum_dim(1).squeeze_dim::<1>(1)
                        - 0.5 * a as f32 * (2.0 * PI).ln();

                    let log_ratio = log_probs - old_log_probs;
                    let ratio = log_ratio.clone().exp();
                    let unclipped = ratio.clone() * batch_advantages.clone();
                    let clipped = ratio.clone().clamp(1.0 - self.config.clip, 1.0 + self.config.clip) * batch_advantages;
                    let policy_loss = -unclipped.min_pair(clipped).mean();
                    let values = self.model.critic.forward(body, scan);
                    let value_loss = (values - batch_returns).powi_scalar(2).mean();
                    let entropy = (log_std + 0.5 * (2.0 * PI * E).ln()).sum();
                    // KL(old ‖ new) estimate: mean((r − 1) − ln r).
                    let kl: f32 = ((ratio - 1.0) - log_ratio).mean().into_scalar::<f32>();

                    policy_sum += share * policy_loss.clone().into_scalar::<f32>();
                    value_sum += share * value_loss.clone().into_scalar::<f32>();
                    kl_sum += share * kl;

                    let loss = (policy_loss + value_loss * self.config.value_weight - entropy * self.config.entropy_weight) * share;
                    accumulator.accumulate(&self.model, GradientsParams::from_grads(loss.backward(), &self.model));
                }
                policy_losses.push(policy_sum);
                value_losses.push(value_sum);
                kls.push(kl_sum);
                self.model = self.optimizer.step(self.learning_rate, self.model.clone(), accumulator.grads());
            }

            // Adaptive learning rate, once per epoch: keep the policy's change near the target.
            let epoch_kl = kls[kls.len() - self.config.minibatches..].iter().sum::<f32>() / self.config.minibatches as f32;
            if epoch_kl > 2.0 * self.config.target_kl {
                self.learning_rate = (self.learning_rate / 1.5).max(1e-5);
            } else if epoch_kl < 0.5 * self.config.target_kl {
                self.learning_rate = (self.learning_rate * 1.5).min(1e-2);
            }
        }
        let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len().max(1) as f32;
        (mean(&policy_losses), mean(&value_losses), mean(&kls))
    }

    /// Saves the actor as `policy_round_<round>.bpk` in `directory`, and the
    /// observation normaliser it needs as `normalizer_round_<round>.json`.
    pub fn save_policy(&self, directory: &Path, round: usize) -> std::io::Result<PathBuf> {
        std::fs::create_dir_all(directory)?;
        let path = directory.join(format!("policy_round_{round:05}.bpk"));
        self.model.actor.valid().save_file(&path).map_err(|e| std::io::Error::other(format!("{e:?}")))?;
        let normalizer = serde_json::to_string(&self.normalizer).map_err(std::io::Error::other)?;
        std::fs::write(normalizer_path(&path), normalizer)?;
        Ok(path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The default size (1024 spiders, full-resolution scans) through one
    /// iteration: GPU buffers must stay within wgpu's limits. Slow on a
    /// software GPU, so not run by default.
    #[test]
    #[ignore]
    fn a_full_size_iteration_fits_on_the_gpu() {
        let config = TrainConfig { horizon: 3, epochs: 1, minibatches: 1, ..TrainConfig::default() };
        let mut trainer = Trainer::new(config, EnvConfig::default());
        let (report, _) = trainer.iterate();
        assert!(report.policy_loss.is_finite() && report.value_loss.is_finite(), "{report:?}");
    }

    #[test]
    fn a_tiny_planner_run_learns_and_records() {
        let config = TrainConfig { environments: 5, horizon: 4, epochs: 1, minibatches: 2, ..planner::train_config() };
        let planner_config = PlannerConfig { levels: 1, max_steps: 4, ..PlannerConfig::default() };
        let grounds = planner::terrains(1, 2.4, 0.01, 1);
        let mut trainer = Trainer::for_planner(config, planner_config, RobotDesign::bundled(), grounds);
        assert_eq!(trainer.scan_side(), MAP_SIDE);
        let (report, winners) = trainer.iterate();
        assert!(report.policy_loss.is_finite() && report.value_loss.is_finite(), "{report:?}");
        assert_eq!((report.episodes, winners.len()), (5, 1));
        assert_eq!(winners[0].steps_per_second, 10.0);
    }

    #[test]
    fn a_tiny_run_learns_and_records() {
        let config = TrainConfig {
            environments: 4,
            horizon: 8,
            epochs: 1,
            minibatches: 2,
            terrain_size: 12.0,
            terrain_spacing: 0.1,
            scan_spacing: 0.1,
            ..TrainConfig::default()
        };
        let env_config = EnvConfig { levels: 2, max_steps: 8, ..EnvConfig::default() };
        let mut trainer = Trainer::new(config, env_config);
        let (report, winners) = trainer.iterate();
        assert!(report.policy_loss.is_finite() && report.value_loss.is_finite(), "{report:?}");
        // Episodes last 8 steps, a round is 8 steps: every spider timed out, and one won.
        assert_eq!(report.episodes, 4);
        assert_eq!(winners.len(), 1);
        assert_eq!(winners[0].frame_count(), 4);
    }
}
