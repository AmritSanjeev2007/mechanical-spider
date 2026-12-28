//! The CPU side of the GPU solver: owns the GPU buffers, launches the kernel,
//! and reads the state back.

use cubecl::__private::Runtime;
use cubecl::client::Client;
use cubecl::prelude::*;
use cubecl::server::Handle;
use cubecl::wgpu::{AutoCompiler, WgpuDevice, WgpuRuntime};
use glam::{Quat, Vec3};

use super::kernel::{
    self, ANCHOR_FLOATS, CONTROL_ARMATURE, CONTROL_BACK_EMF, CONTROL_BODY_MASS, CONTROL_COUNT, CONTROL_DEAD_BAND, CONTROL_DELAY, CONTROL_FRICTION,
    CONTROL_FRICTION_SPEED, CONTROL_GRIP, CONTROL_KD, CONTROL_KP, CONTROL_LEG_MASS, CONTROL_MAX_DUTY, CONTROL_MAX_TORQUE, CONTROL_STALL,
    LOAD_FLOATS, MODE_PD, MODE_SERVO, MODE_TORQUE, PARAM_CONTACT_DAMPING, PARAM_CONTACT_STIFFNESS, PARAM_CONTROL_STRIDE, PARAM_COUNT, PARAM_DT,
    PARAM_FRICTION, PARAM_FRICTION_DAMPING, PARAM_FRICTION_STIFFNESS, PARAM_GRAVITY, PARAM_GROUND, PARAM_JOINT_DAMPING,
    PARAM_LEG_DAMPING, PARAM_LEG_RADIUS, PARAM_LEG_STIFFNESS, PARAM_LIMIT_DAMPING, PARAM_LIMIT_STIFFNESS, TERRAIN_HEADER,
};
use super::physics_params::PhysicsParams;
use super::servo::ServoModel;
use super::topology::Topology;
use crate::gpu_physics::constants::GRAVITY;
use crate::gpu_physics::SpiderMech;
use crate::terrain::HeightField;

/// The runtime used: `wgpu`, which picks Vulkan, Metal or DirectX 12.
pub type Gpu = WgpuRuntime<AutoCompiler>;

/// Threads per workgroup.
pub const WORKGROUP: u32 = 64;

/// A `control` buffer without a controller: the design's masses and friction.
const NO_CONTROL: [f32; CONTROL_COUNT] = {
    let mut control = [0.0; CONTROL_COUNT];
    control[CONTROL_GRIP] = 1.0;
    control[CONTROL_BODY_MASS] = 1.0;
    control[CONTROL_LEG_MASS] = 1.0;
    control
};

/// `servo` as the kernel's `control` buffer, with sub-steps of `substep` s.
pub(crate) fn servo_control(servo: &ServoModel, substep: f32) -> [f32; CONTROL_COUNT] {
    let mut control = NO_CONTROL;
    control[CONTROL_KP] = servo.kp;
    control[CONTROL_KD] = servo.kd;
    control[CONTROL_MAX_TORQUE] = servo.rated();
    control[CONTROL_STALL] = servo.stall();
    control[CONTROL_BACK_EMF] = servo.back_emf();
    control[CONTROL_MAX_DUTY] = servo.max_duty;
    control[CONTROL_DEAD_BAND] = servo.dead_band;
    control[CONTROL_FRICTION] = servo.friction;
    control[CONTROL_FRICTION_SPEED] = ServoModel::FRICTION_SPEED;
    control[CONTROL_ARMATURE] = servo.armature;
    control[CONTROL_DELAY] = (servo.delay / substep).round();
    control
}

/// Gains of the PD controller that turns actions into torques
/// (see `network/goal.typ` §3).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PdGains {
    /// Stiffness, in N·m/rad.
    pub kp: f32,
    /// Damping, in N·m·s/rad.
    pub kd: f32,
    /// Torque limit of every motor, in N·m.
    pub max_torque: f32,
}

impl Default for PdGains {
    /// Stiff enough for the demo spider (about 70 kg, most of it in its
    /// sticks) to hold its stance; see the `pd_holds_the_stance` test.
    fn default() -> Self {
        Self { kp: 800.0, kd: 40.0, max_torque: 400.0 }
    }
}

impl PdGains {
    /// The gains as the kernel's `control` buffer.
    fn control(&self) -> [f32; CONTROL_COUNT] {
        let mut control = NO_CONTROL;
        control[CONTROL_KP] = self.kp;
        control[CONTROL_KD] = self.kd;
        control[CONTROL_MAX_TORQUE] = self.max_torque;
        control
    }
}

/// The generalized velocities `q̇` of one spider.
#[derive(Debug, Clone, PartialEq)]
pub struct Velocities {
    /// Head linear velocity, world frame, in m/s.
    pub head_linear: Vec3,
    /// Head angular velocity, world frame, in rad/s.
    pub head_angular: Vec3,
    /// Joint angle rates, in [`SpiderMech::dofs`] order, in rad/s.
    pub joints: Vec<f32>,
}

impl Velocities {
    /// All zero, for a spider with `joint_count` degrees of freedom.
    pub fn zero(joint_count: usize) -> Self {
        Self { head_linear: Vec3::ZERO, head_angular: Vec3::ZERO, joints: vec![0.0; joint_count] }
    }
}

/// Simulates `count` independent spiders of the same shape on the GPU, with
/// the physics of `gpu_physics/fbd.typ` (see [`kernel`]).
///
/// Every spider stands on one of a stack of terrains (all of the same grid
/// size), chosen per spider with [`set_terrain_index`](Self::set_terrain_index).
///
/// The state lives on the GPU. [`step`](Self::step) advances every spider by
/// one [`PhysicsParams::time_step`]; [`download`](Self::download) copies the state back so
/// [`pose`](Self::pose) and [`velocities`](Self::velocities) can read it.
pub struct GpuSolver {
    pub(crate) client: Client,
    topology: Topology,
    count: usize,
    pub(crate) topo_f: Handle,
    pub(crate) topo_u: Handle,
    pub(crate) terrain_header: Handle,
    pub(crate) heights: Handle,
    pub(crate) heights_len: usize,
    pub(crate) terrain_index: Handle,
    pub(crate) poses: Handle,
    pub(crate) velocities: Handle,
    pub(crate) anchors: Handle,
    pub(crate) effort: Handle,
    /// The last two steps' servo targets, for the servos' delay.
    pub(crate) sent: Handle,
    /// How hard each servo worked in the last step.
    pub(crate) load: Handle,
    /// The last downloaded (or uploaded) state, `count` entries each.
    host_poses: Vec<f32>,
    host_velocities: Vec<f32>,
    host_anchors: Vec<f32>,
    host_load: Vec<f32>,
    host_terrain_index: Vec<u32>,
    /// Gravitational acceleration; defaults to [`GRAVITY`].
    pub gravity: Vec3,
    /// Time step and contact tuning, from the spider.
    pub physics: PhysicsParams,
    /// Friction coefficient; defaults to [`PhysicsParams::friction`].
    pub friction: f32,
    /// Whether the ground pushes back; on by default.
    pub ground_enabled: bool,
}

impl GpuSolver {
    /// `count` copies of `spider`, all in its current pose and at rest, on `terrain`.
    pub fn new(spider: &SpiderMech, count: usize, terrain: &HeightField) -> Self {
        Self::with_terrains(spider, count, std::slice::from_ref(terrain))
    }

    /// `count` copies of `spider`, all in its current pose and at rest, on
    /// `terrains[0]`. Every terrain must have the same grid size.
    pub fn with_terrains(spider: &SpiderMech, count: usize, terrains: &[HeightField]) -> Self {
        assert!(count > 0, "at least one environment");
        assert!(!terrains.is_empty(), "at least one terrain");
        let client = Gpu::client(&WgpuDevice::default());
        let topology = Topology::new(spider);

        let first = &terrains[0];
        let (columns, rows) = first.dimensions();
        let header = [columns as f32, rows as f32, first.cell().x, first.cell().y, first.size().x, first.size().y];
        debug_assert_eq!(header.len(), TERRAIN_HEADER);
        let mut heights = Vec::with_capacity(terrains.len() * columns * rows);
        for terrain in terrains {
            assert_eq!(terrain.dimensions(), (columns, rows), "every terrain has the same grid");
            for row in 0..rows {
                for column in 0..columns {
                    heights.push(terrain.get(column, row));
                }
            }
        }

        let one_pose = pose_of(spider);
        let host_poses: Vec<f32> = (0..count).flat_map(|_| one_pose.iter().copied()).collect();
        let host_velocities = vec![0.0; count * topology.velocity_len()];
        let host_anchors = vec![0.0; count * topology.bodies * ANCHOR_FLOATS];
        let host_terrain_index = vec![0u32; count];
        let host_load = vec![0.0; count * topology.dofs * LOAD_FLOATS];
        let sent = sent_from(&host_poses, &topology);

        Self {
            topo_f: client.create_from_slice(f32::as_bytes(&topology.floats)),
            topo_u: client.create_from_slice(u32::as_bytes(&topology.ints)),
            terrain_header: client.create_from_slice(f32::as_bytes(&header)),
            heights: client.create_from_slice(f32::as_bytes(&heights)),
            heights_len: heights.len(),
            terrain_index: client.create_from_slice(u32::as_bytes(&host_terrain_index)),
            poses: client.create_from_slice(f32::as_bytes(&host_poses)),
            velocities: client.create_from_slice(f32::as_bytes(&host_velocities)),
            anchors: client.create_from_slice(f32::as_bytes(&host_anchors)),
            effort: client.empty(count * 4),
            sent: client.create_from_slice(f32::as_bytes(&sent)),
            load: client.create_from_slice(f32::as_bytes(&host_load)),
            client,
            topology,
            count,
            host_poses,
            host_velocities,
            host_anchors,
            host_load,
            host_terrain_index,
            gravity: GRAVITY,
            physics: spider.physics,
            friction: spider.physics.friction,
            ground_enabled: true,
        }
    }

    /// Number of environments.
    pub fn count(&self) -> usize {
        self.count
    }

    /// Torques (or actions) per environment for a step: one per joint degree of freedom.
    pub fn torque_count(&self) -> usize {
        self.topology.dofs
    }

    pub fn topology(&self) -> &Topology {
        &self.topology
    }

    /// Advances every environment by one time step. `torques` holds
    /// [`torque_count`](Self::torque_count) values per environment, one
    /// environment after another, held constant over the step.
    pub fn step(&mut self, torques: &[f32]) {
        assert_eq!(torques.len(), self.count * self.topology.dofs, "one torque per degree of freedom per environment");
        let commands = self.client.create_from_slice(f32::as_bytes(torques));
        self.launch_shared(commands, NO_CONTROL, MODE_TORQUE);
    }

    /// Like [`step`](Self::step), but with actions in `[-1, 1]` that a PD
    /// controller with `gains` turns into torques at every sub-step: an
    /// action sets a target angle across its joint's range.
    pub fn step_pd(&mut self, actions: &[f32], gains: PdGains) {
        assert_eq!(actions.len(), self.count * self.topology.dofs, "one action per degree of freedom per environment");
        let commands = self.client.create_from_slice(f32::as_bytes(actions));
        self.launch_shared(commands, gains.control(), MODE_PD);
    }

    /// Like [`step_pd`](Self::step_pd), with the actions already on the GPU.
    pub(crate) fn step_pd_handle(&mut self, actions: Handle, gains: PdGains) {
        self.launch_shared(actions, gains.control(), MODE_PD);
    }

    /// Like [`step`](Self::step), but with target angles in rad for `servo`
    /// in every joint.
    pub fn step_servo(&mut self, targets: &[f32], servo: &ServoModel) {
        assert_eq!(targets.len(), self.count * self.topology.dofs, "one target per degree of freedom per environment");
        let commands = self.client.create_from_slice(f32::as_bytes(targets));
        self.step_servo_handle(commands, servo);
    }

    /// Like [`step_servo`](Self::step_servo), with the targets already on the GPU.
    pub(crate) fn step_servo_handle(&mut self, targets: Handle, servo: &ServoModel) {
        let substep = self.physics.time_step / self.physics.substeps as f32;
        self.launch_shared(targets, servo_control(servo, substep), MODE_SERVO);
    }

    /// Like [`step_servo_handle`](Self::step_servo_handle), but every
    /// environment has its own servos, ground friction and masses:
    /// `[count * CONTROL_COUNT]` in `controls`.
    pub(crate) fn step_servos_handle(&mut self, targets: Handle, controls: Handle) {
        self.launch(targets, controls, self.count, MODE_SERVO);
    }

    fn launch_shared(&mut self, commands: Handle, control: [f32; CONTROL_COUNT], mode: u32) {
        let control = self.client.create_from_slice(f32::as_bytes(&control));
        self.launch(commands, control, 1, mode);
    }

    /// `control` holds `controls` layouts: one for all, or one per environment.
    fn launch(&mut self, commands: Handle, control: Handle, controls: usize, mode: u32) {
        let dofs = self.topology.dofs;
        let mut params = [0.0f32; PARAM_COUNT];
        params[PARAM_GRAVITY..PARAM_GRAVITY + 3].copy_from_slice(&self.gravity.to_array());
        params[PARAM_FRICTION] = self.friction;
        params[PARAM_GROUND] = if self.ground_enabled { 1.0 } else { 0.0 };
        let physics = &self.physics;
        params[PARAM_DT] = physics.time_step / physics.substeps as f32;
        params[PARAM_CONTACT_STIFFNESS] = physics.contact_stiffness;
        params[PARAM_CONTACT_DAMPING] = physics.contact_damping;
        params[PARAM_FRICTION_STIFFNESS] = physics.friction_stiffness;
        params[PARAM_FRICTION_DAMPING] = physics.friction_damping;
        params[PARAM_LEG_RADIUS] = physics.leg_radius;
        params[PARAM_LEG_STIFFNESS] = physics.leg_contact_stiffness;
        params[PARAM_LEG_DAMPING] = physics.leg_contact_damping;
        params[PARAM_LIMIT_STIFFNESS] = physics.joint_limit_stiffness;
        params[PARAM_LIMIT_DAMPING] = physics.joint_limit_damping;
        params[PARAM_JOINT_DAMPING] = physics.joint_damping;
        params[PARAM_CONTROL_STRIDE] = if controls > 1 { CONTROL_COUNT as f32 } else { 0.0 };
        let params = self.client.create_from_slice(f32::as_bytes(&params));

        let bodies = self.topology.bodies;
        let groups = (self.count as u32).div_ceil(WORKGROUP);
        let pose_len = self.count * self.topology.pose_len();
        let velocity_len = self.count * self.topology.velocity_len();
        let anchor_len = self.count * bodies * ANCHOR_FLOATS;
        unsafe {
            kernel::step_kernel::launch(
                &self.client,
                CubeCount::Static(groups, 1, 1),
                CubeDim::new_1d(WORKGROUP),
                BufferArg::from_raw_parts(self.topo_f.clone(), self.topology.floats.len()),
                BufferArg::from_raw_parts(self.topo_u.clone(), self.topology.ints.len()),
                BufferArg::from_raw_parts(params, PARAM_COUNT),
                BufferArg::from_raw_parts(control, controls * CONTROL_COUNT),
                BufferArg::from_raw_parts(self.terrain_header.clone(), TERRAIN_HEADER),
                BufferArg::from_raw_parts(self.heights.clone(), self.heights_len),
                BufferArg::from_raw_parts(self.terrain_index.clone(), self.count),
                BufferArg::from_raw_parts(commands, self.count * dofs),
                BufferArg::from_raw_parts(self.poses.clone(), pose_len),
                BufferArg::from_raw_parts(self.velocities.clone(), velocity_len),
                BufferArg::from_raw_parts(self.anchors.clone(), anchor_len),
                BufferArg::from_raw_parts(self.effort.clone(), self.count),
                BufferArg::from_raw_parts(self.sent.clone(), self.count * dofs * 2),
                BufferArg::from_raw_parts(self.load.clone(), self.count * dofs * LOAD_FLOATS),
                self.count as u32,
                bodies,
                dofs,
                self.physics.substeps as usize,
                mode,
            );
        }
    }

    /// Copies the state of every environment back from the GPU. Waits for
    /// the steps launched so far to finish.
    pub fn download(&mut self) {
        let read = |handle: &Handle| f32::from_bytes(&self.client.read_one_unchecked(handle.clone())).to_vec();
        self.host_poses = read(&self.poses);
        self.host_velocities = read(&self.velocities);
        self.host_anchors = read(&self.anchors);
        self.host_load = read(&self.load);
    }

    /// Puts environment `env` in `spider`'s pose with `velocities`, its feet
    /// off the ground (they find their anchors again on the next step).
    /// Uses the last downloaded state for the other environments, so call
    /// [`download`](Self::download) first if they have moved.
    pub fn set_state(&mut self, env: usize, spider: &SpiderMech, velocities: &Velocities) {
        let (pose_len, velocity_len) = (self.topology.pose_len(), self.topology.velocity_len());
        self.host_poses[env * pose_len..(env + 1) * pose_len].copy_from_slice(&pose_of(spider));
        let v = &mut self.host_velocities[env * velocity_len..(env + 1) * velocity_len];
        v[0..3].copy_from_slice(&velocities.head_linear.to_array());
        v[3..6].copy_from_slice(&velocities.head_angular.to_array());
        v[6..].copy_from_slice(&velocities.joints);
        let anchor_len = self.topology.bodies * ANCHOR_FLOATS;
        self.host_anchors[env * anchor_len..(env + 1) * anchor_len].fill(0.0);
        self.upload();
        // Its servos hold the pose they start in; the others' recent targets are
        // replaced by their present angles, which only matters for one delay.
        self.sent = self.client.create_from_slice(f32::as_bytes(&sent_from(&self.host_poses, &self.topology)));
    }

    /// Puts environment `env` on terrain number `index` of the stack.
    pub fn set_terrain_index(&mut self, env: usize, index: u32) {
        self.host_terrain_index[env] = index;
        self.terrain_index = self.client.create_from_slice(u32::as_bytes(&self.host_terrain_index));
    }

    fn upload(&mut self) {
        self.poses = self.client.create_from_slice(f32::as_bytes(&self.host_poses));
        self.velocities = self.client.create_from_slice(f32::as_bytes(&self.host_velocities));
        self.anchors = self.client.create_from_slice(f32::as_bytes(&self.host_anchors));
    }

    /// Environment `env`'s head position, orientation and joint angles, as last downloaded.
    pub fn pose(&self, env: usize) -> (Vec3, Quat, &[f32]) {
        let q = &self.host_poses[env * self.topology.pose_len()..(env + 1) * self.topology.pose_len()];
        (Vec3::from_slice(&q[0..3]), Quat::from_slice(&q[3..7]), &q[7..])
    }

    /// Moves `spider` (of the same shape) into environment `env`'s pose, as last downloaded.
    pub fn apply_pose(&self, env: usize, spider: &mut SpiderMech) {
        let (position, orientation, angles) = self.pose(env);
        spider.set_head_pose(position, orientation);
        spider.set_joint_angles(angles);
    }

    /// Environment `env`'s velocities, as last downloaded.
    pub fn velocities(&self, env: usize) -> Velocities {
        let v = &self.host_velocities[env * self.topology.velocity_len()..(env + 1) * self.topology.velocity_len()];
        Velocities { head_linear: Vec3::from_slice(&v[0..3]), head_angular: Vec3::from_slice(&v[3..6]), joints: v[6..].to_vec() }
    }

    /// Whether body `body` (numbered as in [`Topology::balls`]) of
    /// environment `env` touches the ground, as last downloaded.
    pub fn is_touching(&self, env: usize, body: usize) -> bool {
        self.host_anchors[(env * self.topology.bodies + body) * ANCHOR_FLOATS + 3] > 0.5
    }

    /// How hard joint `joint` of environment `env` worked in the last servo
    /// step, as last downloaded.
    pub fn load(&self, env: usize, joint: usize) -> ServoLoad {
        let l = &self.host_load[(env * self.topology.dofs + joint) * LOAD_FLOATS..];
        ServoLoad { mean_square: l[kernel::LOAD_SQUARE], peak: l[kernel::LOAD_PEAK], line_use: l[kernel::LOAD_USE] }
    }
}

/// How hard one servo worked during one step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ServoLoad {
    /// Mean of the motor torque squared, in (N·m)²: what heats the servo.
    pub mean_square: f32,
    /// Largest motor torque, in N·m.
    pub peak: f32,
    /// Largest share of the available voltage used, `|τ / τ_stall + ω / ω₀|` over
    /// the servo's highest duty: at 1 it is on its torque–speed line and has
    /// nothing left. (Braking a moving joint takes little.)
    pub line_use: f32,
}

/// Servo targets that hold every environment's present joint angles, twice
/// over (for the last two steps).
fn sent_from(poses: &[f32], topology: &Topology) -> Vec<f32> {
    poses.chunks(topology.pose_len()).flat_map(|q| q[7..].iter().chain(&q[7..]).copied()).collect()
}

/// `spider`'s pose as the kernel stores it.
pub fn pose_of(spider: &SpiderMech) -> Vec<f32> {
    let mut q = Vec::with_capacity(7 + spider.dofs().len());
    q.extend(spider.head_position().to_array());
    q.extend(spider.head_orientation().to_array());
    q.extend(spider.joint_angles());
    q
}
