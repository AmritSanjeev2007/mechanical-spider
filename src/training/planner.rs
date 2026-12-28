//! Training the planner network: the walking controller does the walking, and
//! the network decides ten times a second where the body goes and where the
//! feet land (`network/planner-training.typ`).
//!
//! One [`step`](Environment::step) is one decision: ten control steps of
//! 0.01 s, each running the walking controller, the servos and physics, and
//! [`measure_kernel`]; then [`decide_kernel`]. The walking controller runs
//! exactly as on the robot, **without a map**: a foot comes down on the plane
//! of the standing feet and feels for the ground from there.
//!
//! This is the *teacher*. It sees what only the simulation knows: the true
//! ground around it, the true state, and how strong, stiff and slow its
//! servos are this time. The robot gets a *student* that learns to act like
//! it from the robot's own sensors.

use cubecl::prelude::*;
use cubecl::server::Handle;
use glam::Vec2;

use crate::gpu_physics::kernel::{ANCHOR_FLOATS, CONTROL_COUNT, LOAD_FLOATS, TERRAIN_HEADER};
use crate::gpu_physics::solver::{pose_of, servo_control, WORKGROUP};
use crate::gpu_physics::ServoModel;
use crate::robot::RobotDesign;
use crate::terrain::{Generator, Grid, HeightField};
use crate::walking::controller::{
    CMD_FREQUENCY, CMD_GAIT, CMD_HEIGHT, CMD_OFFSETS, CMD_STEP_HEIGHT, CMD_VX, CMD_VY, CMD_YAW_RATE, COMMAND_FLOATS, CONFIG_FLOATS, JOINTS, LEGS,
    STATE_FLOATS as WALK_FLOATS,
};
use crate::walking::simulation::LEG_BODIES;
use crate::walking::{WalkConfig, WalkSimulation};

use super::env_kernel::{FINISHED_FLOATS, SCAN_POSE};
use super::environment::{seeds, Environment, Observation, StepResult};
use super::planner_kernel::{self, *};
use super::ppo::TrainConfig;

/// Control steps per decision.
pub const CONTROL_STEPS: usize = 10;
/// Decisions per second.
pub const DECISION_RATE: f32 = 10.0;

/// What the ground of a terrain is like. Each kind has its own curriculum.
pub const KINDS: [&str; 5] = ["bumps", "steps", "gaps", "blocks", "slope"];

/// The outputs' ranges: what −1, 0 and 1 mean. An output of 0 is the walking
/// controller's own default, so an untrained network stands and steps
/// sensibly. The gait and the foothold offsets are handled apart.
const VELOCITY: [f32; 3] = [0.05, 0.04, 0.5];
const HEIGHT: [f32; 3] = [0.055, 0.060, 0.070];
const FREQUENCY: [f32; 3] = [0.4, 0.6, 1.5];
const STEP_HEIGHT: [f32; 3] = [0.008, 0.018, 0.022];
const FOOTHOLD: f32 = 0.008;

/// Turns the network's 23 outputs, each in −1 to 1, into a
/// [`WalkCommand`](crate::walking::WalkCommand) as the controller reads it.
pub fn command(action: &[f32]) -> [f32; COMMAND_FLOATS] {
    let between = |a: f32, [low, middle, high]: [f32; 3]| if a < 0.0 { middle + a * (middle - low) } else { middle + a * (high - middle) };
    let mut c = [0.0; COMMAND_FLOATS];
    c[CMD_VX] = action[0] * VELOCITY[0];
    c[CMD_VY] = action[1] * VELOCITY[1];
    c[CMD_YAW_RATE] = action[2] * VELOCITY[2];
    c[CMD_HEIGHT] = between(action[3], HEIGHT);
    c[CMD_GAIT] = action[4];
    c[CMD_FREQUENCY] = between(action[5], FREQUENCY);
    c[CMD_STEP_HEIGHT] = between(action[6], STEP_HEIGHT);
    for i in 0..2 * LEGS {
        c[CMD_OFFSETS + i] = action[7 + i] * FOOTHOLD;
    }
    c
}

/// The plain walking code, to compare the network with: face the target and
/// walk to it, in one gait, everything else at its default. Reads the same
/// observation, but only the direction and distance of the target.
pub fn walk_to_target(observation: &[f32], ripple: bool) -> [f32; ACTIONS] {
    let (ahead, left, distance) = (observation[OBS_TARGET], observation[OBS_TARGET + 1], observation[OBS_TARGET + 2]);
    let speed = (distance / 0.05).min(1.0);
    let mut action = [0.0; ACTIONS];
    // Sideways at the same speed as forwards, then turn while walking.
    action[0] = ahead * speed;
    action[1] = left * speed;
    action[2] = (2.0 * left.atan2(ahead) / VELOCITY[2]).clamp(-1.0, 1.0) * 0.5;
    action[4] = if ripple { 1.0 } else { -1.0 };
    action
}

/// The task, reward and randomisation settings.
#[derive(Debug, Clone)]
pub struct PlannerConfig {
    /// Reward per m closer to the target.
    pub w_progress: f32,
    /// Distance that counts as arriving, in m, and the reward for it.
    pub goal_radius: f32,
    pub goal_bonus: f32,
    /// Penalty for falling, walking off the terrain, or a servo shutting itself down.
    pub fall_penalty: f32,
    /// Largest tilt of the body before it has fallen, in rad.
    pub fall_tilt: f32,
    /// Penalties: per m the standing feet slip...
    pub w_slip: f32,
    /// ...per foot landing on an edge or a steep spot...
    pub w_landing: f32,
    /// ...per m a foothold had to be pulled back into reach...
    pub w_pull: f32,
    /// ...for the servos' heat, `(τ/τ_rated)²` averaged over the joints...
    pub w_heat: f32,
    /// ...for each joint that has worked above its rating for some seconds...
    pub w_hot: f32,
    /// ...per joint above 80 % of its stall torque...
    pub w_overload: f32,
    /// ...for the body lying on the ground...
    pub w_touch: f32,
    /// ...per A above what the regulator gives for long...
    pub w_current: f32,
    /// ...for rolling and pitching, per (rad/s)²...
    pub w_rocking: f32,
    /// ...and for changing the plan, per mean squared change of the outputs.
    pub w_change: f32,
    /// Time over which a joint's heat is averaged, in s.
    pub heat_time: f32,
    /// How long a servo stands more than 80 % of its stall torque, in s.
    pub overload_time: f32,
    /// What the 6 V regulator gives for long, in A.
    pub regulator: f32,
    /// Episode time limit, in decisions.
    pub max_steps: u32,
    /// Difficulty levels of each kind of ground.
    pub levels: usize,
    /// Whether robots move up and down the levels. Without it each keeps its own.
    pub curriculum: bool,
    /// Robots start within this distance of the terrain's centre along x and y, in m.
    pub spawn_range: f32,
    /// Nearest and farthest target, in m: at the first level and at the last.
    pub targets: [[f32; 2]; 2],
    /// Chance per decision of a shove, and its largest speed in m/s.
    pub push: [f32; 2],
    /// Bounds of everything that is random, in the order of `RANDOM_*`.
    pub ranges: [[f32; 2]; RANDOMS],
}

impl Default for PlannerConfig {
    fn default() -> Self {
        let mut ranges = [[0.0; 2]; RANDOMS];
        // The servo's unknowns, widely, until the leg test measures them.
        ranges[RANDOM_KP] = [6.0, 18.0];
        ranges[RANDOM_KD] = [0.10, 0.35];
        ranges[RANDOM_FRICTION] = [0.004, 0.030];
        ranges[RANDOM_ARMATURE] = [0.0010, 0.0045];
        ranges[RANDOM_DELAY] = [2.0, 12.0]; // 3 to 20 ms
        ranges[RANDOM_DEAD_BAND] = [0.0051, 0.0051 + 0.0087]; // up to twice 0.5° of play
        ranges[RANDOM_STRENGTH] = [0.85, 1.10];
        ranges[RANDOM_SUPPLY] = [5.6, 6.0];
        ranges[RANDOM_SAG] = [0.0, 0.05];
        ranges[RANDOM_GRIP] = [0.5, 1.0];
        ranges[RANDOM_BODY_MASS] = [0.85, 1.25];
        ranges[RANDOM_LEG_MASS] = [0.85, 1.15];
        Self {
            w_progress: 20.0,
            goal_radius: 0.03,
            goal_bonus: 8.0,
            fall_penalty: 10.0,
            fall_tilt: 55f32.to_radians(),
            w_slip: 1.0,
            w_landing: 0.01,
            w_pull: 1.0,
            w_heat: 0.01,
            w_hot: 0.005,
            w_overload: 0.01,
            w_touch: 0.02,
            w_current: 0.005,
            w_rocking: 0.005,
            w_change: 0.01,
            heat_time: 10.0,
            overload_time: 2.0,
            regulator: 6.0,
            max_steps: 300,
            levels: 8,
            curriculum: true,
            spawn_range: 0.5,
            targets: [[0.2, 0.4], [0.4, 0.8]],
            push: [0.01, 0.10],
            ranges,
        }
    }
}

impl PlannerConfig {
    fn to_array(&self, design: &RobotDesign) -> [f32; PLANNER_CONFIG] {
        let mut a = [0.0; PLANNER_CONFIG];
        a[PC_DT] = 0.01;
        a[PC_CONTROL_STEPS] = CONTROL_STEPS as f32;
        a[PC_RATED] = design.actuator.rated_torque;
        a[PC_NOMINAL_VOLTAGE] = ServoModel::NOMINAL_VOLTAGE;
        a[PC_IDLE_CURRENT] = ServoModel::IDLE_CURRENT;
        a[PC_TORQUE_PER_AMP] = ServoModel::TORQUE_PER_AMP;
        a[PC_REGULATOR] = self.regulator;
        a[PC_HEAT_TIME] = self.heat_time;
        a[PC_OVERLOAD_TIME] = self.overload_time;
        a[PC_W_PROGRESS] = self.w_progress;
        a[PC_GOAL_RADIUS] = self.goal_radius;
        a[PC_GOAL_BONUS] = self.goal_bonus;
        a[PC_FALL_PENALTY] = self.fall_penalty;
        a[PC_FALL_UP] = self.fall_tilt.cos();
        a[PC_W_SLIP] = self.w_slip;
        a[PC_W_LANDING] = self.w_landing;
        a[PC_W_PULL] = self.w_pull;
        a[PC_W_HEAT] = self.w_heat;
        a[PC_W_HOT] = self.w_hot;
        a[PC_W_OVERLOAD] = self.w_overload;
        a[PC_W_TOUCH] = self.w_touch;
        a[PC_W_CURRENT] = self.w_current;
        a[PC_W_ROCKING] = self.w_rocking;
        a[PC_W_CHANGE] = self.w_change;
        a[PC_MAX_STEPS] = self.max_steps as f32;
        a[PC_LEVELS] = self.levels as f32;
        a[PC_CURRICULUM] = if self.curriculum { 1.0 } else { 0.0 };
        a[PC_SPAWN] = self.spawn_range;
        a[PC_STANCE_HEIGHT] = design.stance.hip_plane_height_above_foot_centre + design.foot.radius;
        let [first, last] = self.targets;
        a[PC_TARGETS..][..4].copy_from_slice(&[first[0], first[1], last[0] - first[0], last[1] - first[1]]);
        a[PC_PUSH_CHANCE] = self.push[0];
        a[PC_PUSH_SPEED] = self.push[1];
        for (i, range) in self.ranges.iter().enumerate() {
            a[PC_RANGES + 2 * i..][..2].copy_from_slice(range);
        }
        a
    }
}

/// Training settings for the planner: few decisions, each worth 0.1 s.
pub fn train_config() -> TrainConfig {
    TrainConfig {
        environments: 2048,
        horizon: 24,
        epochs: 3,
        minibatches: 4,
        entropy_weight: 0.002,
        initial_std: 0.4,
        // 1 cm between points, 0.36 m across: the ground under and around the feet.
        scan_spacing: 0.010,
        terrain_size: 2.4,
        terrain_spacing: 0.005,
        ..TrainConfig::default()
    }
}

/// Points along each side of the teacher's map.
pub const MAP_SIDE: usize = 37;

/// Every kind of ground at every level: number `kind * levels + level`.
///
/// The first level is nearly flat. The last is a little beyond what the plain
/// walking code crossed in the MuJoCo simulation of the CAD model: bumps of
/// 45 mm, steps of 25 mm, gaps of 45 mm, blocks of 27 mm, slopes of 20°.
pub fn terrains(levels: usize, size: f32, spacing: f32, seed: u64) -> Vec<HeightField> {
    let grid = Grid::new(Vec2::splat(size), spacing);
    (0..KINDS.len() * levels).map(|i| ground(i / levels, i % levels, levels, seed.wrapping_add(1000 * i as u64)).generate(&grid)).collect()
}

/// The terrain of one kind at one level: the same as [`terrains`] makes.
pub fn ground_terrain(kind: usize, level: usize, levels: usize, size: f32, spacing: f32, seed: u64) -> HeightField {
    ground(kind, level, levels, seed.wrapping_add(1000 * (kind * levels + level) as u64)).generate(&Grid::new(Vec2::splat(size), spacing))
}

fn ground(kind: usize, level: usize, levels: usize, seed: u64) -> Generator {
    let f = (level + 1) as f32 / levels as f32;
    let texture = Generator::Noise { amplitude: 0.003 * f, wavelength: 0.09, octaves: 2, roughness: 0.45, seed };
    let shape = match KINDS[kind] {
        "bumps" => return Generator::Noise { amplitude: 0.040 * f, wavelength: 0.12, octaves: 3, roughness: 0.45, seed },
        "steps" => Generator::Stairs { direction: Vec2::X, step_height: 0.030 * f, step_depth: 0.14 },
        // No deeper than wide: on a 5 mm grid a narrow, deep gap would have sloping
        // walls that wedge a foot which the real gap's edges would hold up.
        "gaps" => Generator::Gaps { direction: Vec2::X, width: 0.050 * f, pitch: 0.14, depth: 0.04f32.min(0.050 * f) },
        "blocks" => Generator::Blocks { side: 0.032, height: 0.035 * f, seed },
        _ => Generator::Slope { uphill: Vec2::X, angle: (22.0 * f).to_radians() },
    };
    Generator::Layered(vec![shape, texture])
}

pub struct PlannerEnvironment {
    simulation: WalkSimulation,
    pub config: PlannerConfig,
    config_buffer: Handle,
    walk_initial: Handle,
    control_initial: Handle,
    stance: Handle,
    controls: Handle,
    state: Handle,
    targets: Handle,
    rng: Handle,
    previous_actions: Handle,
    rewards: Handle,
    dones: Handle,
    finished: Handle,
    final_poses: Handle,
    observations: Handle,
    scan_poses: Handle,
    /// When set, [`trace`](Self::trace) gets this robot's pose after every control step.
    pub traced: Option<usize>,
    pub trace: Vec<f32>,
    /// The same on the GPU, for one decision, so that it takes one read and not one per control step.
    trace_buffer: Handle,
}

impl PlannerEnvironment {
    /// `count` robots on `terrains` (see [`terrains`]), each starting an
    /// episode. Robot `i` always walks ground of kind `i % 5`; without a
    /// curriculum, level `(i / 5) % levels`.
    pub fn new(design: RobotDesign, count: usize, terrains: &[HeightField], config: PlannerConfig, seed: u64) -> Self {
        assert_eq!(terrains.len(), KINDS.len() * config.levels, "one terrain per kind and level");
        let walk_config = WalkConfig::new(design);
        let design = &walk_config.design;
        let initial = walk_config.initial_state();
        let stance = pose_of(&design.spider());
        let config_array = config.to_array(design);
        let servo = design.servo(ServoModel::NOMINAL_VOLTAGE);
        let mut simulation = WalkSimulation::new(walk_config.clone(), count, terrains, ServoModel::NOMINAL_VOLTAGE);
        simulation.use_map = false;
        // The ground friction is drawn per robot, as a share of this.
        simulation.solver.friction = 1.0;
        let substep = simulation.solver.physics.time_step / simulation.solver.physics.substeps as f32;

        let mut state = vec![0.0f32; count * PLANNER_STATE];
        for (i, s) in state.chunks_mut(PLANNER_STATE).enumerate() {
            s[PS_KIND] = (i % KINDS.len()) as f32;
            s[PS_LEVEL] = if config.curriculum { 0.0 } else { ((i / KINDS.len()) % config.levels) as f32 };
        }
        let client = simulation.solver.client.clone();
        let floats = |data: &[f32]| client.create_from_slice(f32::as_bytes(data));
        let zeros = |n: usize| client.create_from_slice(f32::as_bytes(&vec![0.0f32; n]));
        let mut environment = Self {
            config_buffer: floats(&config_array),
            walk_initial: floats(&initial),
            control_initial: floats(&servo_control(&servo, substep)),
            stance: floats(&stance),
            controls: zeros(count * CONTROL_COUNT),
            state: floats(&state),
            targets: zeros(count * 3),
            rng: client.create_from_slice(u32::as_bytes(&seeds(count, seed))),
            previous_actions: zeros(count * ACTIONS),
            rewards: zeros(count),
            dones: zeros(count),
            finished: zeros(count * FINISHED_FLOATS),
            final_poses: zeros(count * stance.len()),
            observations: zeros(count * PLANNER_OBSERVATION),
            scan_poses: zeros(count * SCAN_POSE),
            traced: None,
            trace: Vec::new(),
            trace_buffer: zeros(CONTROL_STEPS * (7 + JOINTS)),
            simulation,
            config,
        };
        let no_actions = zeros(count * ACTIONS);
        environment.decide(no_actions, true);
        environment
    }

    fn read_f32(&self, handle: &Handle) -> Vec<f32> {
        f32::from_bytes(&self.simulation.solver.client.read_one_unchecked(handle.clone())).to_vec()
    }

    /// Several buffers in one go: every separate read waits for the GPU.
    fn read_all<const N: usize>(&self, handles: [&Handle; N]) -> [Vec<f32>; N] {
        let bytes = self.simulation.solver.client.read(handles.into_iter().cloned().collect()).expect("the GPU answers");
        std::array::from_fn(|i| f32::from_bytes(&bytes[i]).to_vec())
    }

    /// Every robot's state, `PLANNER_STATE` each.
    pub fn read_state(&self) -> Vec<f32> {
        self.read_f32(&self.state)
    }

    fn measure(&self) {
        let s = &self.simulation.solver;
        let n = s.count();
        let bodies = s.topology().bodies;
        unsafe {
            planner_kernel::measure_kernel::launch(
                &s.client,
                CubeCount::Static((n as u32).div_ceil(WORKGROUP), 1, 1),
                CubeDim::new_1d(WORKGROUP),
                BufferArg::from_raw_parts(self.config_buffer.clone(), PLANNER_CONFIG),
                BufferArg::from_raw_parts(s.terrain_header.clone(), TERRAIN_HEADER),
                BufferArg::from_raw_parts(s.heights.clone(), s.heights_len),
                BufferArg::from_raw_parts(s.terrain_index.clone(), n),
                BufferArg::from_raw_parts(s.velocities.clone(), n * (6 + JOINTS)),
                BufferArg::from_raw_parts(s.anchors.clone(), n * bodies * ANCHOR_FLOATS),
                BufferArg::from_raw_parts(s.load.clone(), n * JOINTS * LOAD_FLOATS),
                BufferArg::from_raw_parts(self.simulation.states.clone(), n * WALK_FLOATS),
                BufferArg::from_raw_parts(self.controls.clone(), n * CONTROL_COUNT),
                BufferArg::from_raw_parts(self.state.clone(), n * PLANNER_STATE),
                n as u32,
                bodies,
                LEG_BODIES,
            );
        }
    }

    fn decide(&mut self, actions: Handle, init: bool) {
        let s = &self.simulation.solver;
        let n = s.count();
        let bodies = s.topology().bodies;
        let pose_len = 7 + JOINTS;
        unsafe {
            planner_kernel::decide_kernel::launch(
                &s.client,
                CubeCount::Static((n as u32).div_ceil(WORKGROUP), 1, 1),
                CubeDim::new_1d(WORKGROUP),
                BufferArg::from_raw_parts(self.config_buffer.clone(), PLANNER_CONFIG),
                BufferArg::from_raw_parts(self.simulation.config_buffer.clone(), CONFIG_FLOATS),
                BufferArg::from_raw_parts(self.walk_initial.clone(), WALK_FLOATS),
                BufferArg::from_raw_parts(self.control_initial.clone(), CONTROL_COUNT),
                BufferArg::from_raw_parts(self.stance.clone(), pose_len),
                BufferArg::from_raw_parts(s.terrain_header.clone(), TERRAIN_HEADER),
                BufferArg::from_raw_parts(s.heights.clone(), s.heights_len),
                BufferArg::from_raw_parts(actions, n * ACTIONS),
                BufferArg::from_raw_parts(s.poses.clone(), n * pose_len),
                BufferArg::from_raw_parts(s.velocities.clone(), n * (6 + JOINTS)),
                BufferArg::from_raw_parts(s.anchors.clone(), n * bodies * ANCHOR_FLOATS),
                BufferArg::from_raw_parts(s.sent.clone(), n * JOINTS * 2),
                BufferArg::from_raw_parts(self.simulation.states.clone(), n * WALK_FLOATS),
                BufferArg::from_raw_parts(self.controls.clone(), n * CONTROL_COUNT),
                BufferArg::from_raw_parts(s.terrain_index.clone(), n),
                BufferArg::from_raw_parts(self.targets.clone(), n * 3),
                BufferArg::from_raw_parts(self.state.clone(), n * PLANNER_STATE),
                BufferArg::from_raw_parts(self.rng.clone(), n),
                BufferArg::from_raw_parts(self.previous_actions.clone(), n * ACTIONS),
                BufferArg::from_raw_parts(self.rewards.clone(), n),
                BufferArg::from_raw_parts(self.dones.clone(), n),
                BufferArg::from_raw_parts(self.finished.clone(), n * FINISHED_FLOATS),
                BufferArg::from_raw_parts(self.final_poses.clone(), n * pose_len),
                BufferArg::from_raw_parts(self.observations.clone(), n * PLANNER_OBSERVATION),
                BufferArg::from_raw_parts(self.scan_poses.clone(), n * SCAN_POSE),
                n as u32,
                bodies,
                LEG_BODIES,
                init,
            );
        }
    }
}

impl Environment for PlannerEnvironment {
    fn count(&self) -> usize {
        self.simulation.count()
    }

    fn action_count(&self) -> usize {
        ACTIONS
    }

    fn observation_count(&self) -> usize {
        PLANNER_OBSERVATION
    }

    fn pose_len(&self) -> usize {
        7 + JOINTS
    }

    fn steps_per_second(&self) -> f32 {
        DECISION_RATE
    }

    fn level(&self, terrain: usize) -> usize {
        terrain % self.config.levels
    }

    /// One decision of every robot: `[count * 23]`, in −1 to 1.
    fn step(&mut self, actions: &[f32]) -> StepResult {
        assert_eq!(actions.len(), self.count() * ACTIONS);
        let client = self.simulation.solver.client.clone();
        let commands: Vec<f32> = actions.chunks(ACTIONS).flat_map(command).collect();
        let commands = client.create_from_slice(f32::as_bytes(&commands));
        for step in 0..CONTROL_STEPS {
            self.simulation.control(commands.clone());
            self.simulation.solver.step_servos_handle(self.simulation.targets.clone(), self.controls.clone());
            self.measure();
            if let Some(robot) = self.traced {
                unsafe {
                    planner_kernel::trace_kernel::launch(
                        &client,
                        CubeCount::Static(1, 1, 1),
                        CubeDim::new_1d(WORKGROUP),
                        BufferArg::from_raw_parts(self.simulation.solver.poses.clone(), self.count() * self.pose_len()),
                        BufferArg::from_raw_parts(self.trace_buffer.clone(), CONTROL_STEPS * self.pose_len()),
                        robot as u32,
                        step as u32,
                    );
                }
            }
        }
        self.decide(client.create_from_slice(f32::as_bytes(actions)), false);
        let [rewards, dones, finished, final_poses, trace] =
            self.read_all([&self.rewards, &self.dones, &self.finished, &self.final_poses, &self.trace_buffer]);
        if self.traced.is_some() {
            self.trace.extend(trace);
        }
        StepResult { rewards, dones, finished, final_poses }
    }

    fn observe(&self) -> Observation {
        let solver = &self.simulation.solver;
        let handles = vec![self.observations.clone(), self.scan_poses.clone(), self.targets.clone(), solver.terrain_index.clone()];
        let bytes = solver.client.read(handles).expect("the GPU answers");
        let floats = |i: usize| f32::from_bytes(&bytes[i]).to_vec();
        Observation { body: floats(0), scan_poses: floats(1), targets: floats(2), terrain_index: u32::from_bytes(&bytes[3]).to_vec() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::training::env_kernel::{DONE_NO, FINISHED_FLAG, FINISHED_LEVEL, FINISHED_OUTCOME};
    use crate::walking::WalkCommand;

    fn environment(count: usize, config: PlannerConfig) -> PlannerEnvironment {
        let grounds = terrains(config.levels, 2.4, 0.005, 5);
        PlannerEnvironment::new(RobotDesign::bundled(), count, &grounds, config, 3)
    }

    #[test]
    fn zero_outputs_are_the_controllers_defaults() {
        let expected = WalkCommand { frequency: FREQUENCY[1], ..WalkCommand::default() }.to_array();
        let got = command(&[0.0; ACTIONS]);
        // The gait's sign decides, and 0 is a tetrapod like −1.
        for (i, (a, b)) in got.iter().zip(&expected).enumerate().filter(|(i, _)| *i != CMD_GAIT) {
            assert!((a - b).abs() < 1e-7, "{i}: {a} {b}");
        }
        assert!(got[CMD_GAIT] <= 0.0);
        let most = command(&[1.0; ACTIONS]);
        assert_eq!((most[CMD_HEIGHT], most[CMD_STEP_HEIGHT], most[CMD_FREQUENCY]), (0.070, 0.022, 1.5));
    }

    /// On the easiest level the plain walking code must arrive, so the task can be done and is scored.
    #[test]
    fn the_plain_walking_code_arrives_on_easy_ground() {
        let config = PlannerConfig { levels: 8, curriculum: false, push: [0.0, 0.0], ..PlannerConfig::default() };
        let mut env = environment(5, config);
        let mut outcomes = [0.0f32; 5];
        let mut returns = [0.0f32; 5];
        for _ in 0..200 {
            let observation = env.observe();
            let actions: Vec<f32> = observation.body.chunks(PLANNER_OBSERVATION).flat_map(|o| walk_to_target(o, false)).collect();
            let result = env.step(&actions);
            for i in 0..5 {
                let f = &result.finished[i * FINISHED_FLOATS..];
                if outcomes[i] == 0.0 {
                    returns[i] += result.rewards[i];
                    if f[FINISHED_FLAG] > 0.5 {
                        outcomes[i] = f[FINISHED_OUTCOME];
                        assert_eq!(f[FINISHED_LEVEL] as usize, i * 8);
                    }
                }
            }
        }
        assert_eq!(outcomes, [1.0; 5], "returns {returns:?}");
        assert!(returns.iter().all(|r| *r > 3.0), "{returns:?}");
    }

    /// Standing still: nothing is random about the outcome, and no servo gets hot.
    #[test]
    fn standing_stays_up_and_cool() {
        let config = PlannerConfig { levels: 2, curriculum: false, push: [0.0, 0.0], ..PlannerConfig::default() };
        let mut env = environment(10, config);
        let first = env.observe();
        for o in first.body.chunks(PLANNER_OBSERVATION) {
            assert!(o.iter().all(|v| v.is_finite()));
            assert!(o[OBS_GRAVITY + 2] < -0.9 && (0.04..0.12).contains(&o[OBS_HEIGHT]), "{:?}", &o[..13]);
        }
        for _ in 0..50 {
            let result = env.step(&[0.0; 10 * ACTIONS]);
            assert!(result.dones.iter().all(|&d| d == DONE_NO));
        }
        for (i, s) in env.read_state().chunks(PLANNER_STATE).enumerate() {
            let hottest = s[PS_HEAT..PS_HEAT + JOINTS].iter().fold(0.0f32, |a, &b| a.max(b));
            assert!(hottest < 1.0, "robot {i}: {hottest}");
            assert!((2.0..6.0).contains(&s[PS_CURRENT]), "robot {i}: {} A", s[PS_CURRENT]);
        }
    }

    /// Where the time of a decision goes: `cargo test --release planner::tests::throughput -- --ignored --nocapture`.
    #[test]
    #[ignore = "a measurement, not a check"]
    fn throughput() {
        let grounds = terrains(8, 2.4, 0.005, 5);
        for count in [256, 1024, 2048] {
            let mut env = PlannerEnvironment::new(RobotDesign::bundled(), count, &grounds, PlannerConfig::default(), 3);
            let actions = vec![0.0; count * ACTIONS];
            env.step(&actions); // compiles the kernels
            let commands = env.simulation.solver.client.create_from_slice(f32::as_bytes(&vec![0.0f32; count * COMMAND_FLOATS]));
            let time = |env: &PlannerEnvironment, run: &dyn Fn()| {
                let start = std::time::Instant::now();
                for _ in 0..10 {
                    run();
                }
                env.read_f32(&env.rewards); // waits for the GPU
                start.elapsed().as_secs_f32() * 100.0
            };
            let walk = time(&env, &|| env.simulation.control(commands.clone()));
            let measure = time(&env, &|| env.measure());
            let start = std::time::Instant::now();
            for _ in 0..3 {
                env.step(&actions);
            }
            let step = start.elapsed().as_secs_f32() / 3.0;
            let start = std::time::Instant::now();
            env.observe();
            let observe = start.elapsed().as_secs_f32() * 1e3;
            eprintln!(
                "{count} robots: walking {walk:.2} ms and measuring {measure:.2} ms per control step; a decision {:.0} ms ({:.0} decisions/s), observing {observe:.0} ms",
                step * 1e3,
                count as f32 / step
            );
        }
    }
}
