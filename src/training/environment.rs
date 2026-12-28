//! The training environments: [`GpuSolver`] physics plus the environment
//! kernel, for many spiders at once, all on the GPU.
//!
//! One [`step`](GpuEnvironment::step) runs two kernels: the physics (PD
//! control and 20 sub-steps) and the environment kernel (reward, episode
//! end and restart, next observation). Only small arrays come back to the
//! CPU: observations, rewards, and the poses the winners are recorded from.

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::gpu_physics::kernel::{ANCHOR_FLOATS, TERRAIN_HEADER};
use crate::gpu_physics::solver::{pose_of, WORKGROUP};
use crate::gpu_physics::{GpuSolver, PdGains};
use crate::gpu_physics::SpiderMech;
use crate::terrain::HeightField;

use super::env_kernel::{self, *};

/// The task and reward settings of `network/goal.typ`.
#[derive(Debug, Clone)]
pub struct EnvConfig {
    /// Standing height of the head above the ground, `h*`, in m. The demo
    /// spider's PD stance holds its head at about 0.45 m (it stands on
    /// 7 cm feet, see `gpu_physics::constants::FOOT_RADIUS`).
    pub height_target: f32,
    /// Width `σ_h` of the height score, in m.
    pub height_sigma: f32,
    /// Weight `w_h` of the height score, per step.
    pub w_height: f32,
    /// Weight `w_p` of the progress towards the target, per m.
    pub w_progress: f32,
    /// Distance from the target that counts as arriving, in m.
    pub goal_radius: f32,
    /// Reward for arriving, `R_goal`.
    pub goal_bonus: f32,
    /// Weight of the effort penalty.
    pub w_effort: f32,
    /// Weight of the smoothness penalty (change of action between steps).
    pub w_smooth: f32,
    /// Weight of the joint speed penalty, per (rad/s)² averaged over joints:
    /// what stops the legs flailing.
    pub w_joint_speed: f32,
    /// Penalty for falling, `R_fall`.
    pub fall_penalty: f32,
    /// Head height below which the spider has fallen, in m.
    pub fall_height: f32,
    /// Largest tilt of the body from the ground's normal before it has fallen, in rad.
    pub fall_tilt: f32,
    /// Episode time limit, in policy steps (60 per s).
    pub max_steps: u32,
    /// Curriculum levels: one terrain each, flat to roughest.
    pub levels: usize,
    /// Friction coefficient of the ground.
    pub friction: f32,
    /// Spiders start within this distance of the terrain's centre along X and Y, in m.
    pub spawn_range: f32,
    /// Random offset added to each starting joint angle, in rad.
    pub joint_noise: f32,
    /// PD controller gains.
    pub gains: PdGains,
}

impl Default for EnvConfig {
    fn default() -> Self {
        Self {
            height_target: 0.45,
            height_sigma: 0.1,
            w_height: 0.05,
            w_progress: 10.0,
            goal_radius: 0.3,
            goal_bonus: 100.0,
            w_effort: 0.02,
            w_smooth: 0.05,
            w_joint_speed: 0.0005,
            fall_penalty: 50.0,
            fall_height: 0.15,
            fall_tilt: 60f32.to_radians(),
            max_steps: 1200,
            levels: 10,
            friction: 0.8,
            spawn_range: 3.0,
            joint_noise: 0.05,
            gains: PdGains::default(),
        }
    }
}

/// What one step of every environment produced, copied back to the CPU.
#[derive(Debug, Clone)]
pub struct StepResult {
    /// `[count]`.
    pub rewards: Vec<f32>,
    /// `[count]`: [`DONE_NO`], [`DONE_TERMINAL`] or [`DONE_TIME_OUT`].
    pub dones: Vec<f32>,
    /// `[count * FINISHED_FLOATS]`, see `env_kernel::FINISHED_*`.
    pub finished: Vec<f32>,
    /// `[count * pose_len]`: each spider's pose at the end of the step,
    /// before any restart (for recording episodes).
    pub final_poses: Vec<f32>,
}

/// The next observation of every environment.
#[derive(Debug, Clone)]
pub struct Observation {
    /// `[count * OBSERVATION]`.
    pub body: Vec<f32>,
    /// `[count * SCAN_POSE]`: where each height scan is taken.
    pub scan_poses: Vec<f32>,
    /// `[count]`: which terrain each spider stands on.
    pub terrain_index: Vec<u32>,
    /// `[count * 3]`: each spider's target.
    pub targets: Vec<f32>,
}

/// Many robots or spiders learning side by side: what [`Trainer`](super::Trainer) needs of them.
pub trait Environment {
    fn count(&self) -> usize;
    /// Actions per robot.
    fn action_count(&self) -> usize;
    /// Values per robot in [`Observation::body`].
    fn observation_count(&self) -> usize;
    /// Length of a pose in [`StepResult::final_poses`].
    fn pose_len(&self) -> usize;
    fn steps_per_second(&self) -> f32;
    /// The curriculum level terrain number `terrain` belongs to.
    fn level(&self, terrain: usize) -> usize {
        terrain
    }
    /// Steps every robot with `actions` (`[count * action_count]`, in −1 to 1).
    fn step(&mut self, actions: &[f32]) -> StepResult;
    /// The observation every robot is in now.
    fn observe(&self) -> Observation;
}

/// A different, non-zero random generator state for every environment.
pub(crate) fn seeds(count: usize, seed: u64) -> Vec<u32> {
    (0..count as u64)
        .map(|i| {
            let mut z = seed.wrapping_add((i + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((z ^ (z >> 31)) as u32) | 1
        })
        .collect()
}

pub struct GpuEnvironment {
    solver: GpuSolver,
    pub config: EnvConfig,
    count: usize,
    feet: usize,
    config_buffer: Handle,
    stance: Handle,
    feet_buffer: Handle,
    targets: Handle,
    state: Handle,
    rng: Handle,
    previous_actions: Handle,
    rewards: Handle,
    dones: Handle,
    finished: Handle,
    final_poses: Handle,
    observations: Handle,
    scan_poses: Handle,
}

impl GpuEnvironment {
    /// `count` demo spiders on `terrains` (one per curriculum level, all
    /// the same grid), each starting a fresh episode.
    pub fn new(count: usize, terrains: &[HeightField], config: EnvConfig, seed: u64) -> Self {
        assert_eq!(terrains.len(), config.levels, "one terrain per curriculum level");
        let spider = SpiderMech::demo();
        let mut solver = GpuSolver::with_terrains(&spider, count, terrains);
        solver.friction = config.friction;
        let client = solver.client.clone();
        let topology = solver.topology().clone();

        // Feet: the bodies with no children.
        let feet: Vec<u32> = (0..topology.bodies)
            .filter(|&b| !(1..topology.bodies).any(|c| topology.ints[c * crate::gpu_physics::topology::BODY_INTS] as usize == b))
            .map(|b| b as u32)
            .collect();

        let mut cfg = [0.0f32; CFG_COUNT];
        cfg[CFG_HEIGHT_TARGET] = config.height_target;
        cfg[CFG_HEIGHT_SIGMA] = config.height_sigma;
        cfg[CFG_W_HEIGHT] = config.w_height;
        cfg[CFG_W_PROGRESS] = config.w_progress;
        cfg[CFG_GOAL_RADIUS] = config.goal_radius;
        cfg[CFG_GOAL_BONUS] = config.goal_bonus;
        cfg[CFG_W_EFFORT] = config.w_effort;
        cfg[CFG_W_SMOOTH] = config.w_smooth;
        cfg[CFG_W_JOINT_SPEED] = config.w_joint_speed;
        cfg[CFG_FALL_PENALTY] = config.fall_penalty;
        cfg[CFG_FALL_HEIGHT] = config.fall_height;
        cfg[CFG_FALL_COS_TILT] = config.fall_tilt.cos();
        cfg[CFG_MAX_STEPS] = config.max_steps as f32;
        cfg[CFG_LEVELS] = config.levels as f32;
        cfg[CFG_FRICTION] = config.friction;
        cfg[CFG_SPAWN_RANGE] = config.spawn_range;
        cfg[CFG_STANCE_HEIGHT] = spider.head_position().z;
        cfg[CFG_JOINT_NOISE] = config.joint_noise;

        let rng = seeds(count, seed);
        let dofs = topology.dofs;
        let pose_len = topology.pose_len();
        let zeros = |n: usize| client.create_from_slice(f32::as_bytes(&vec![0.0f32; n]));
        let mut environment = Self {
            config_buffer: client.create_from_slice(f32::as_bytes(&cfg)),
            stance: client.create_from_slice(f32::as_bytes(&pose_of(&spider))),
            feet_buffer: client.create_from_slice(u32::as_bytes(&feet)),
            targets: zeros(count * 3),
            state: zeros(count * STATE_FLOATS),
            rng: client.create_from_slice(u32::as_bytes(&rng)),
            previous_actions: zeros(count * dofs),
            rewards: zeros(count),
            dones: zeros(count),
            finished: zeros(count * FINISHED_FLOATS),
            final_poses: zeros(count * pose_len),
            observations: zeros(count * OBSERVATION),
            scan_poses: zeros(count * SCAN_POSE),
            feet: feet.len(),
            solver,
            config,
            count,
        };
        let no_actions = zeros(count * dofs);
        environment.run_env_kernel(no_actions, true);
        environment
    }

    fn read_f32(&self, handle: &Handle) -> Vec<f32> {
        f32::from_bytes(&self.solver.client.read_one_unchecked(handle.clone())).to_vec()
    }

    fn run_env_kernel(&mut self, actions: Handle, init: bool) {
        let topology = self.solver.topology();
        let (bodies, dofs, pose_len) = (topology.bodies, topology.dofs, topology.pose_len());
        let n = self.count;
        let s = &self.solver;
        let groups = (n as u32).div_ceil(WORKGROUP);
        unsafe {
            env_kernel::env_kernel::launch(
                &s.client,
                CubeCount::Static(groups, 1, 1),
                CubeDim::new_1d(WORKGROUP),
                BufferArg::from_raw_parts(self.config_buffer.clone(), CFG_COUNT),
                BufferArg::from_raw_parts(s.terrain_header.clone(), TERRAIN_HEADER),
                BufferArg::from_raw_parts(s.heights.clone(), s.heights_len),
                BufferArg::from_raw_parts(self.stance.clone(), pose_len),
                BufferArg::from_raw_parts(self.feet_buffer.clone(), self.feet),
                BufferArg::from_raw_parts(actions, n * dofs),
                BufferArg::from_raw_parts(s.effort.clone(), n),
                BufferArg::from_raw_parts(s.poses.clone(), n * pose_len),
                BufferArg::from_raw_parts(s.velocities.clone(), n * (6 + dofs)),
                BufferArg::from_raw_parts(s.anchors.clone(), n * bodies * ANCHOR_FLOATS),
                BufferArg::from_raw_parts(s.terrain_index.clone(), n),
                BufferArg::from_raw_parts(self.targets.clone(), n * 3),
                BufferArg::from_raw_parts(self.state.clone(), n * STATE_FLOATS),
                BufferArg::from_raw_parts(self.rng.clone(), n),
                BufferArg::from_raw_parts(self.previous_actions.clone(), n * dofs),
                BufferArg::from_raw_parts(self.rewards.clone(), n),
                BufferArg::from_raw_parts(self.dones.clone(), n),
                BufferArg::from_raw_parts(self.finished.clone(), n * FINISHED_FLOATS),
                BufferArg::from_raw_parts(self.final_poses.clone(), n * pose_len),
                BufferArg::from_raw_parts(self.observations.clone(), n * OBSERVATION),
                BufferArg::from_raw_parts(self.scan_poses.clone(), n * SCAN_POSE),
                n as u32,
                bodies,
                dofs,
                self.feet,
                init,
            );
        }
    }
}

impl Environment for GpuEnvironment {
    fn count(&self) -> usize {
        self.count
    }

    /// Actions per environment.
    fn action_count(&self) -> usize {
        self.solver.torque_count()
    }

    /// Length of a pose in [`StepResult::final_poses`].
    fn pose_len(&self) -> usize {
        self.solver.topology().pose_len()
    }

    fn observation_count(&self) -> usize {
        OBSERVATION
    }

    fn steps_per_second(&self) -> f32 {
        60.0
    }

    /// Steps every environment with `actions` (`[count * action_count]`, in `[-1, 1]`).
    fn step(&mut self, actions: &[f32]) -> StepResult {
        assert_eq!(actions.len(), self.count * self.action_count());
        let actions = self.solver.client.create_from_slice(f32::as_bytes(actions));
        self.solver.step_pd_handle(actions.clone(), self.config.gains);
        self.run_env_kernel(actions, false);
        StepResult {
            rewards: self.read_f32(&self.rewards),
            dones: self.read_f32(&self.dones),
            finished: self.read_f32(&self.finished),
            final_poses: self.read_f32(&self.final_poses),
        }
    }

    /// The observation every environment is in now.
    fn observe(&self) -> Observation {
        Observation {
            body: self.read_f32(&self.observations),
            scan_poses: self.read_f32(&self.scan_poses),
            terrain_index: u32::from_bytes(&self.solver.client.read_one_unchecked(self.solver.terrain_index.clone())).to_vec(),
            targets: self.read_f32(&self.targets),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec2;

    fn flat_levels(levels: usize) -> Vec<HeightField> {
        (0..levels).map(|_| HeightField::flat(Vec2::new(20.0, 20.0), 0.1, 0.0)).collect()
    }

    #[test]
    fn standing_still_scores_height_and_times_out() {
        let config = EnvConfig { levels: 2, max_steps: 30, ..EnvConfig::default() };
        let mut env = GpuEnvironment::new(4, &flat_levels(2), config, 1);
        let start = env.observe();
        assert_eq!(start.body.len(), 4 * OBSERVATION);
        // Gravity points down in the head frame, the target is 1–2 m away on level 0.
        assert!((start.body[2] + 1.0).abs() < 1e-3, "{:?}", &start.body[0..3]);
        let distance = start.body[92];
        assert!((1.0..=2.0).contains(&distance), "{distance}");

        let actions = vec![0.0; 4 * env.action_count()];
        let mut total = vec![0.0; 4];
        let mut ended = None;
        for step in 0..30 {
            let result = env.step(&actions);
            for (t, r) in total.iter_mut().zip(&result.rewards) {
                *t += r;
            }
            if result.dones[0] != DONE_NO {
                ended = Some((step, result.dones[0], result.finished[FINISHED_OUTCOME]));
            }
        }
        // Thirty steps standing: no fall, a time-out at the end, height reward along the way.
        assert_eq!(ended, Some((29, DONE_TIME_OUT, 3.0)));
        assert!(total.iter().all(|&t| t > 0.0 && t < 30.0 * 0.05 + 1.0), "{total:?}");
    }

    #[test]
    fn flailing_scores_less_than_standing() {
        let config = EnvConfig { levels: 2, max_steps: 1000, fall_tilt: 3.0, fall_height: -1.0, ..EnvConfig::default() };
        let run = |flail: bool| -> f32 {
            let mut env = GpuEnvironment::new(4, &flat_levels(2), config.clone(), 7);
            let n = env.action_count();
            let mut total = 0.0;
            for step in 0..90 {
                // Every joint slammed from one end to the other, three times a second.
                let a = if flail && (step / 10) % 2 == 0 { 1.0 } else if flail { -1.0 } else { 0.0 };
                let actions: Vec<f32> = (0..4 * n).map(|k| if k % 2 == 0 { a } else { -a }).collect();
                total += env.step(&actions).rewards.iter().sum::<f32>();
            }
            total
        };
        let (standing, flailing) = (run(false), run(true));
        assert!(flailing < standing - 1.0, "standing {standing}, flailing {flailing}");
    }
}
