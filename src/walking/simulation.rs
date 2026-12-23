//! The real robot walking in simulation: [`GpuSolver`] physics, the servo
//! model and the walking controller, for many robots at once on the GPU.

use cubecl::prelude::*;
use cubecl::server::Handle;
use glam::{Quat, Vec3};

use crate::gpu_physics::kernel::{ANCHOR_FLOATS, TERRAIN_HEADER};
use crate::gpu_physics::solver::WORKGROUP;
use crate::gpu_physics::{GpuSolver, ServoModel, SpiderMech, Velocities};
use crate::terrain::{HeightField, Terrain};

use super::controller::{COMMAND_FLOATS, CONFIG_FLOATS, JOINTS, LEGS, STATE_FLOATS};
use super::kernel::walk_kernel;
use super::{WalkCommand, WalkConfig};

/// Bodies per leg: hip, coxa, femur, tibia. The last ends in the foot.
const LEG_BODIES: usize = 4;

pub struct WalkSimulation {
    pub solver: GpuSolver,
    pub servo: ServoModel,
    config: WalkConfig,
    /// The robot in its nominal stance on `z = 0`.
    robot: SpiderMech,
    config_buffer: Handle,
    states: Handle,
    targets: Handle,
    /// Whether feet aim for the terrain's true height, as a perfect height map would tell.
    pub use_map: bool,
}

impl WalkSimulation {
    /// `count` robots with servos on a supply of `voltage`, standing at the
    /// middle of `terrains[0]`.
    pub fn new(config: WalkConfig, count: usize, terrains: &[HeightField], voltage: f32) -> Self {
        let robot = config.design.spider();
        let solver = GpuSolver::with_terrains(&robot, count, terrains);
        assert_eq!(solver.topology().bodies, 1 + LEGS * LEG_BODIES, "a leg is a hip, a coxa, a femur and a tibia");
        assert_eq!(solver.torque_count(), JOINTS);
        assert!((config.time_step - robot.physics.time_step).abs() < 1e-6, "one control step per physics step");
        let states: Vec<f32> = config.initial_state().repeat(count);
        let targets: Vec<f32> = config.design.nominal_angles().repeat(count);
        let mut simulation = Self {
            config_buffer: solver.client.create_from_slice(f32::as_bytes(&config.to_array())),
            states: solver.client.create_from_slice(f32::as_bytes(&states)),
            targets: solver.client.create_from_slice(f32::as_bytes(&targets)),
            servo: config.design.servo(voltage),
            solver,
            config,
            robot,
            use_map: true,
        };
        for env in 0..count {
            simulation.solver.set_terrain_index(env, 0);
        }
        if terrains[0].height(0.0, 0.0) != 0.0 {
            for env in 0..count {
                simulation.place(env, 0, &terrains[0], Vec3::ZERO, 0.0);
            }
        }
        simulation
    }

    pub fn count(&self) -> usize {
        self.solver.count()
    }

    pub fn config(&self) -> &WalkConfig {
        &self.config
    }

    /// Puts robot `env` on `terrain` (number `index` of the stack) at `at`
    /// (its z is ignored), facing `yaw`, standing on the surface and tilted
    /// with it. Call before the first step: the walking state is not reset.
    pub fn place(&mut self, env: usize, index: u32, terrain: &HeightField, at: Vec3, yaw: f32) {
        let up = terrain.normal(at.x, at.y);
        let tilt = Quat::from_rotation_arc(Vec3::Z, up) * Quat::from_rotation_z(yaw);
        let ground = Vec3::new(at.x, at.y, terrain.height(at.x, at.y));
        let mut robot = self.robot.clone();
        robot.set_head_pose(ground + up * self.robot.head_position().z, tilt);
        robot.update_kinematics();
        self.solver.set_terrain_index(env, index);
        self.solver.set_state(env, &robot, &Velocities::zero(JOINTS));
    }

    /// One control step (0.01 s): the controller, then the servos and the physics.
    pub fn step(&mut self, commands: &[WalkCommand]) {
        assert_eq!(commands.len(), self.count(), "one command per robot");
        let commands: Vec<f32> = commands.iter().flat_map(|c| c.to_array()).collect();
        let commands = self.solver.client.create_from_slice(f32::as_bytes(&commands));
        let n = self.count();
        let s = &self.solver;
        let bodies = s.topology().bodies;
        unsafe {
            walk_kernel::launch(
                &s.client,
                CubeCount::Static((n as u32).div_ceil(WORKGROUP), 1, 1),
                CubeDim::new_1d(WORKGROUP),
                BufferArg::from_raw_parts(self.config_buffer.clone(), CONFIG_FLOATS),
                BufferArg::from_raw_parts(commands, n * COMMAND_FLOATS),
                BufferArg::from_raw_parts(self.states.clone(), n * STATE_FLOATS),
                BufferArg::from_raw_parts(s.poses.clone(), n * s.topology().pose_len()),
                BufferArg::from_raw_parts(s.velocities.clone(), n * s.topology().velocity_len()),
                BufferArg::from_raw_parts(s.anchors.clone(), n * bodies * ANCHOR_FLOATS),
                BufferArg::from_raw_parts(s.terrain_header.clone(), TERRAIN_HEADER),
                BufferArg::from_raw_parts(s.heights.clone(), s.heights_len),
                BufferArg::from_raw_parts(s.terrain_index.clone(), n),
                BufferArg::from_raw_parts(self.targets.clone(), n * JOINTS),
                n as u32,
                bodies,
                LEG_BODIES,
                LEG_BODIES,
                self.use_map,
            );
        }
        self.solver.step_servo_handle(self.targets.clone(), &self.servo);
    }

    /// The controllers' states, `STATE_FLOATS` per robot.
    pub fn read_states(&self) -> Vec<f32> {
        f32::from_bytes(&self.solver.client.read_one_unchecked(self.states.clone())).to_vec()
    }

    /// Whether leg `leg`'s foot of robot `env` touches the ground, as last downloaded.
    pub fn foot_down(&self, env: usize, leg: usize) -> bool {
        self.solver.is_touching(env, LEG_BODIES * (leg + 1))
    }

    /// Robot `env` posed as last downloaded.
    pub fn robot(&self, env: usize) -> SpiderMech {
        let mut robot = self.robot.clone();
        self.solver.apply_pose(env, &mut robot);
        robot
    }
}
