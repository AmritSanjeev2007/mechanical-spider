//! Driving a trained policy by hand: one spider on the GPU physics, whose
//! target point is moved by the player instead of being picked at random.
//!
//! The policy only ever learned "walk to the target", so steering is done by
//! putting the target a few metres away in the direction the player wants.
//! When the player lets go, the target stays where the spider is, and it
//! stands.
//!
//! Everything else is exactly as in training: the same GPU environment
//! computes the physics and the observation (only the target part of the
//! observation is replaced), and the policy's mean action is applied, without
//! exploration noise.

use std::path::{Path, PathBuf};

use burn::prelude::*;
use burn::tensor::Distribution;
use glam::{Vec2, Vec3};

use crate::gpu_physics::SpiderMech;
use crate::terrain::{HeightField, Terrain};

use super::env_kernel::{DONE_TERMINAL, OBSERVATION, SCAN_POSE};
use super::environment::{EnvConfig, Environment, GpuEnvironment, Observation};
use super::model::{Actor, ModelConfig};
use super::ppo::{Normalizer, TrainConfig, normalizer_path};
use super::scan::HeightScan;

/// Where the target values start in the observation (`goal.typ` §2):
/// direction in the heading frame (2), then distance.
const TARGET_OBSERVATION: usize = OBSERVATION - 4;
/// How far ahead of the spider the target goes while a key is held, in m.
const STEER_DISTANCE: f32 = 3.0;

/// Spiders and steps used to rebuild a normaliser for policies saved without one.
const CALIBRATION_SPIDERS: usize = 256;

pub struct Driver {
    environment: GpuEnvironment,
    actor: Actor,
    scan: HeightScan,
    normalizer: Normalizer,
    device: Device,
    terrain: HeightField,
    observation: Observation,
    /// Pose of the spider after the last step.
    pose: Vec<f32>,
    target: Vec2,
    steering: bool,
    pub policy: PathBuf,
    /// Where the normaliser came from, for the display.
    pub normalizer_source: String,
    pub falls: usize,
    pub steps: u64,
}

impl Driver {
    /// Loads the policy file `policy` and puts one spider on `terrain`. A
    /// policy saved before normalisers were saved with it gets one rebuilt by
    /// running it for `calibration_steps` steps (see [`calibrate`]).
    pub fn load(policy: &Path, terrain: HeightField, calibration_steps: usize) -> Result<Self, String> {
        let device = Device::default();
        let train = TrainConfig::default();
        // Two copies: the environment wants at least two curriculum levels.
        let terrains = vec![terrain.clone(), terrain.clone()];
        let scan = HeightScan::for_spider(&SpiderMech::demo(), train.scan_scale, &terrains, train.scan_spacing, &device);

        let config = EnvConfig {
            levels: terrains.len(),
            // Never arrive and never time out: only a fall restarts the spider.
            goal_radius: 0.0,
            max_steps: 1_000_000_000,
            ..EnvConfig::default()
        };
        let mut environment = GpuEnvironment::new(1, &terrains, config, rand::random());
        let actions = environment.action_count();
        let actor = ModelConfig::new(OBSERVATION, scan.side, actions)
            .init(&device)
            .actor
            .try_load_file(policy)
            .map_err(|e| format!("could not load {}: {e:?}", policy.display()))?;

        let saved = normalizer_path(policy);
        let (normalizer, normalizer_source) = match std::fs::read_to_string(&saved) {
            Ok(text) => (
                serde_json::from_str(&text).map_err(|e| format!("could not read {}: {e}", saved.display()))?,
                format!("loaded from {}", saved.display()),
            ),
            Err(_) => {
                println!(
                    "{} has no saved normaliser: rebuilding one from {CALIBRATION_SPIDERS} spiders x {calibration_steps} steps...",
                    policy.display()
                );
                let normalizer = calibrate(&actor, &scan, &terrains, &device, calibration_steps);
                (normalizer, format!("rebuilt ({CALIBRATION_SPIDERS} spiders x {calibration_steps} steps)"))
            }
        };

        // One standing step to learn where the spider started.
        let result = environment.step(&vec![0.0; actions]);
        let observation = environment.observe();
        let target = Vec2::new(observation.scan_poses[0], observation.scan_poses[1]);
        Ok(Self {
            environment,
            actor,
            scan,
            normalizer,
            device,
            terrain,
            observation,
            pose: result.final_poses,
            target,
            steering: false,
            policy: policy.to_path_buf(),
            normalizer_source,
            falls: 0,
            steps: 0,
        })
    }

    /// One policy step (1/60 s). `direction` is where the player wants to go,
    /// on the ground plane (any length), or `None` to stop.
    pub fn step(&mut self, direction: Option<Vec2>) {
        let head = self.head();
        match direction.map(|d| d.normalize_or_zero()).filter(|d| *d != Vec2::ZERO) {
            Some(d) => {
                self.target = head + d * STEER_DISTANCE;
                self.steering = true;
            }
            None if self.steering => {
                // Let go: stay here.
                self.target = head;
                self.steering = false;
            }
            None => {}
        }

        let mut body = self.observation.body.clone();
        write_target(&mut body, &self.observation.scan_poses, self.target);
        let levels: Vec<f32> = self.observation.terrain_index.iter().map(|&l| l as f32).collect();
        let means = mean_actions(&self.actor, &self.scan, &self.normalizer, &body, &self.observation.scan_poses, &levels, &self.device);
        let actions: Vec<f32> = means.into_data().try_into_vec::<f32>().unwrap().iter().map(|a| a.clamp(-1.0, 1.0)).collect();

        let result = self.environment.step(&actions);
        self.pose = result.final_poses;
        self.observation = self.environment.observe();
        self.steps += 1;
        if result.dones[0] == DONE_TERMINAL {
            // Fell and was put back somewhere else: wait there.
            self.falls += 1;
            self.target = self.head();
            self.steering = false;
        }
    }

    /// Head position (3), orientation (x, y, z, w) and joint angles.
    pub fn pose(&self) -> &[f32] {
        &self.pose
    }

    /// The target point, on the ground.
    pub fn target(&self) -> Vec3 {
        Vec3::new(self.target.x, self.target.y, self.terrain.height(self.target.x, self.target.y))
    }

    pub fn terrain(&self) -> &HeightField {
        &self.terrain
    }

    fn head(&self) -> Vec2 {
        Vec2::new(self.observation.scan_poses[0], self.observation.scan_poses[1])
    }
}

/// Replaces the target direction and distance in one spider's observation,
/// computed as `env_kernel` does from its scan pose (head x, y, z, heading x, y).
fn write_target(body: &mut [f32], scan_pose: &[f32], target: Vec2) {
    let (x, y, fx, fy) = (scan_pose[0], scan_pose[1], scan_pose[3], scan_pose[4]);
    let (dx, dy) = (target.x - x, target.y - y);
    let distance = (dx * dx + dy * dy).sqrt();
    let inv = 1.0 / distance.max(1e-6);
    body[TARGET_OBSERVATION] = (dx * fx + dy * fy) * inv;
    body[TARGET_OBSERVATION + 1] = (-dx * fy + dy * fx) * inv;
    body[TARGET_OBSERVATION + 2] = distance.min(5.0);
}

/// The policy's mean actions `[n, actions]` for raw body observations.
pub(crate) fn mean_actions(
    actor: &Actor,
    scan: &HeightScan,
    normalizer: &Normalizer,
    body: &[f32],
    scan_poses: &[f32],
    levels: &[f32],
    device: &Device,
) -> Tensor<2> {
    let n = levels.len();
    let body = Tensor::<2>::from_data(TensorData::new(normalizer.apply(body), [n, body.len() / levels.len()]), device);
    let poses = Tensor::<2>::from_data(TensorData::new(scan_poses.to_vec(), [n, SCAN_POSE]), device);
    let levels = Tensor::<1>::from_data(TensorData::new(levels.to_vec(), [n]), device);
    actor.forward(body, scan.sample(poses, levels, device))
}

/// Rebuilds an observation normaliser for a policy saved without one, the
/// way training builds it: run the policy (with its exploration noise) on
/// ordinary episodes and keep running statistics of what it observes. It
/// approximates the lost one; it is not identical to it.
fn calibrate(actor: &Actor, scan: &HeightScan, terrains: &[HeightField], device: &Device, steps: usize) -> Normalizer {
    let config = EnvConfig { levels: terrains.len(), ..EnvConfig::default() };
    let mut environment = GpuEnvironment::new(CALIBRATION_SPIDERS, terrains, config, rand::random());
    let actions = environment.action_count();
    let std = actor.log_std().exp().unsqueeze::<2>();
    let mut normalizer = Normalizer::new(OBSERVATION);
    let mut observation = environment.observe();
    for step in 0..steps {
        normalizer.update(&observation.body);
        let levels: Vec<f32> = observation.terrain_index.iter().map(|&l| l as f32).collect();
        let means = mean_actions(actor, scan, &normalizer, &observation.body, &observation.scan_poses, &levels, device);
        let noise = Tensor::<2>::random([CALIBRATION_SPIDERS, actions], Distribution::Normal(0.0, 1.0), device);
        let sampled: Vec<f32> = (means + noise * std.clone()).into_data().try_into_vec().unwrap();
        let applied: Vec<f32> = sampled.iter().map(|a| a.clamp(-1.0, 1.0)).collect();
        environment.step(&applied);
        observation = environment.observe();
        if (step + 1) % 60 == 0 || step + 1 == steps {
            println!("  calibrated {} of {steps} steps", step + 1);
        }
    }
    normalizer
}
