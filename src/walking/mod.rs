//! Walking: the classical controller under the planner network
//! (`network/planner-training.typ` §4), and a simulation of the real robot
//! walking with it.
//!
//! ```text
//! command (10 Hz) ─► walking controller (100 Hz) ─► 24 target angles ─► servos ─► robot
//! ```
//!
//! The planner network will give the command; until it exists, a person or a
//! test does. A command of all defaults already walks, which is what the
//! network starts from.
//!
//! * [`controller`] – the control law, one source for GPU and CPU.
//! * [`kernel`]     – running it on the GPU for many robots.
//! * [`simulation`] – [`WalkSimulation`]: robots, servos and controller together.
//! * [`trials`]     – the design's walking cases, measured in the simulation.

pub mod controller;
pub mod kernel;
pub mod simulation;
pub mod trials;

use glam::Vec3;

use crate::gpu_physics::kernel::{v3, Q4};
use crate::gpu_physics::ServoModel;
use crate::robot::RobotDesign;

use controller::*;

pub use controller::{JOINTS, LEGS};
pub use simulation::WalkSimulation;

/// Which legs step when.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gait {
    /// Two groups of four take turns. Up to 0.05 m/s.
    Tetrapod,
    /// Two legs swing at a time. Up to 0.02 m/s and very stable, for rough ground and slopes.
    Ripple,
}

/// What the walking controller is asked to do: the planner network's output,
/// in physical units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WalkCommand {
    /// Forwards and to the left, in m/s.
    pub velocity: [f32; 2],
    /// Counter-clockwise, in rad/s.
    pub yaw_rate: f32,
    /// Height of the hip plane above the foot centres, in m.
    pub height: f32,
    pub gait: Gait,
    /// Gait cycles per second. Raised when a stride would be too long.
    pub frequency: f32,
    /// How high a swinging foot lifts, in m.
    pub step_height: f32,
    /// Shift of each leg's next foothold, in the body frame, in m.
    pub foothold_offsets: [[f32; 2]; LEGS],
}

impl Default for WalkCommand {
    /// Standing at the nominal height.
    fn default() -> Self {
        Self {
            velocity: [0.0, 0.0],
            yaw_rate: 0.0,
            height: 0.060,
            gait: Gait::Tetrapod,
            frequency: 0.4,
            step_height: 0.018,
            foothold_offsets: [[0.0; 2]; LEGS],
        }
    }
}

impl WalkCommand {
    /// Walking at `(vx, vy)` m/s and turning at `yaw_rate` rad/s.
    pub fn walk(vx: f32, vy: f32, yaw_rate: f32) -> Self {
        Self { velocity: [vx, vy], yaw_rate, ..Self::default() }
    }

    pub fn to_array(&self) -> [f32; COMMAND_FLOATS] {
        let mut a = [0.0; COMMAND_FLOATS];
        a[CMD_VX] = self.velocity[0];
        a[CMD_VY] = self.velocity[1];
        a[CMD_YAW_RATE] = self.yaw_rate;
        a[CMD_HEIGHT] = self.height;
        a[CMD_GAIT] = if self.gait == Gait::Ripple { 1.0 } else { -1.0 };
        a[CMD_FREQUENCY] = self.frequency;
        a[CMD_STEP_HEIGHT] = self.step_height;
        for (leg, offset) in self.foothold_offsets.iter().enumerate() {
            a[CMD_OFFSETS + 2 * leg..][..2].copy_from_slice(offset);
        }
        a
    }
}

/// The robot's geometry and the controller's tuning.
#[derive(Debug, Clone, PartialEq)]
pub struct WalkConfig {
    pub design: RobotDesign,
    /// Time between control steps, in s.
    pub time_step: f32,
    /// Fastest a joint target moves, in rad/s: just under the servo's
    /// no-load speed at the lowest battery voltage.
    pub max_joint_speed: f32,
    /// Top speed forwards (m/s), sideways (m/s) and turning (rad/s).
    pub tetrapod_limits: [f32; 3],
    pub ripple_limits: [f32; 3],
    /// Share of the cycle a foot is on the ground: tetrapod when slow and at
    /// top speed, and ripple.
    pub duty: [f32; 3],
    /// Longest stride, in m. The design allows 32 mm, but there the middle
    /// legs touched in the CAD simulation once the servos' lag was included.
    pub max_stride: f32,
    /// How far from its nominal place a foot may land, along and across its way, in m.
    pub envelope: [f32; 2],
    /// How fast the walking velocity changes, in m/s² and rad/s².
    pub acceleration: [f32; 2],
    /// Highest vertical acceleration of a swinging foot, in m/s². It lowers the
    /// steps when swings are short.
    pub lift_acceleration: f32,
    /// How fast errors in the body's height and tilt are corrected, in 1/s.
    pub body_gain: f32,
    /// 0 keeps the body parallel to the ground under its feet, 1 keeps it level.
    pub levelling: f32,
    /// How much of a velocity error shifts the next foothold, in s.
    pub velocity_gain: f32,
    /// How fast (m/s) and how far (m) a standing foot reaches down for missing ground.
    pub probe: [f32; 2],
}

impl WalkConfig {
    pub fn new(design: RobotDesign) -> Self {
        Self {
            max_joint_speed: 0.95 * design.actuator.no_load_speed * design.actuator.design_voltage_for_checks / ServoModel::NOMINAL_VOLTAGE,
            design,
            time_step: 0.01,
            tetrapod_limits: [0.05, 0.04, 0.5],
            ripple_limits: [0.02, 0.02, 0.2],
            duty: [0.55, 0.50, 0.75],
            max_stride: 0.028,
            envelope: [0.014, 0.010],
            acceleration: [0.075, 0.8],
            lift_acceleration: 1.8,
            body_gain: 4.0,
            levelling: 0.0,
            velocity_gain: 0.02,
            probe: [0.03, 0.015],
        }
    }

    pub fn to_array(&self) -> Vec<f32> {
        // Tetrapod: L1 R2 L3 R4 against R1 L2 R3 L4. Ripple: pairs L1 R3, L2 R4,
        // L3 R1, L4 R2, a quarter cycle apart. As in the MATLAB tests of the design.
        const TETRAPOD: [f32; LEGS] = [0.0, 0.5, 0.0, 0.5, 0.5, 0.0, 0.5, 0.0];
        const RIPPLE: [f32; LEGS] = [0.0, 0.25, 0.5, 0.75, 0.5, 0.75, 0.0, 0.25];
        let d = &self.design;
        let limits = &d.joints.limits_rad;
        let mut a = vec![0.0; CONFIG_FLOATS];
        a[CFG_DT] = self.time_step;
        a[CFG_COXA] = d.legs.coxa_length;
        a[CFG_FEMUR] = d.legs.femur_length;
        a[CFG_TIBIA] = d.legs.tibia_length;
        a[CFG_FOOT_RADIUS] = d.foot.radius;
        for (joint, range) in [limits.coxa, limits.femur, limits.knee].iter().enumerate() {
            a[CFG_LIMITS + 2 * joint..][..2].copy_from_slice(range);
        }
        a[CFG_MAX_JOINT_SPEED] = self.max_joint_speed;
        a[CFG_TETRAPOD..][..3].copy_from_slice(&self.tetrapod_limits);
        a[CFG_RIPPLE..][..3].copy_from_slice(&self.ripple_limits);
        a[CFG_DUTY_SLOW..][..3].copy_from_slice(&self.duty);
        a[CFG_MAX_STRIDE] = self.max_stride;
        a[CFG_ENVELOPE_ALONG] = self.envelope[0];
        a[CFG_ENVELOPE_ACROSS] = self.envelope[1];
        a[CFG_ACCELERATION] = self.acceleration[0];
        a[CFG_YAW_ACCELERATION] = self.acceleration[1];
        a[CFG_BODY_GAIN] = self.body_gain;
        a[CFG_LEVELLING] = self.levelling;
        a[CFG_VELOCITY_GAIN] = self.velocity_gain;
        a[CFG_PROBE_SPEED] = self.probe[0];
        a[CFG_MAX_PROBE] = self.probe[1];
        a[CFG_HEIGHT_LOW..][..2].copy_from_slice(&d.stance.height_range_tested);
        a[CFG_LIFT_ACCELERATION] = self.lift_acceleration;
        a[CFG_REACH] = d.stance.foot_radial_distance_from_yaw_axis;
        for (leg, hip) in d.legs.hips.iter().enumerate() {
            let at = CFG_LEGS + leg * CFG_LEG_FLOATS;
            a[at + CFG_LEG_HIP..][..3].copy_from_slice(&hip.yaw_axis_position);
            a[at + CFG_LEG_YAW] = hip.rest_yaw;
            a[at + CFG_LEG_TETRAPOD] = TETRAPOD[leg];
            a[at + CFG_LEG_RIPPLE] = RIPPLE[leg];
        }
        a
    }

    /// The controller's state for a robot standing still in its nominal stance.
    pub fn initial_state(&self) -> Vec<f32> {
        let config = self.to_array();
        let mut state = vec![0.0; STATE_FLOATS];
        let reach = v3(config[CFG_REACH], 0.0, -self.design.stance.hip_plane_height_above_foot_centre);
        for leg in 0..LEGS {
            let foot = from_hip(&config, leg, &reach);
            for part in [LEG_FOOT, LEG_LANDING, LEG_MEASURED] {
                state[ST_LEGS + leg * LEG_FLOATS + part..][..3].copy_from_slice(&[foot.x, foot.y, foot.z]);
            }
        }
        state[ST_TARGETS..].copy_from_slice(&self.design.nominal_angles());
        state
    }
}

/// What the robot senses, for one control step on the CPU.
#[derive(Debug, Clone, PartialEq)]
pub struct Sensed {
    pub angles: Vec<f32>,
    pub contacts: [bool; LEGS],
    /// Direction of gravity in the body frame.
    pub gravity: Vec3,
    /// Velocity of the body, in the body frame, in m/s.
    pub velocity: Vec3,
}

/// The walking controller on the CPU, for one robot: what will run on the
/// Pi. The same code as on the GPU, without a height map.
pub struct Walker {
    config: Vec<f32>,
    state: Vec<f32>,
}

impl Walker {
    pub fn new(config: &WalkConfig) -> Self {
        Self { config: config.to_array(), state: config.initial_state() }
    }

    /// One control step: the 24 joint targets, in rad.
    pub fn step(&mut self, command: &WalkCommand, sensed: &Sensed) -> &[f32] {
        let contacts = sensed.contacts.map(|c| if c { 1.0f32 } else { 0.0 });
        let (g, v) = (sensed.gravity, sensed.velocity);
        walk_step(
            &self.config,
            &command.to_array(),
            0,
            &mut self.state,
            0,
            &sensed.angles,
            0,
            &contacts,
            0,
            1,
            &v3(g.x, g.y, g.z),
            &v3(v.x, v.y, v.z),
            false,
            &[],
            &[],
            0,
            &v3(0.0, 0.0, 0.0),
            &Q4 { x: 0.0, y: 0.0, z: 0.0, w: 1.0 },
        );
        &self.state[ST_TARGETS..]
    }

    pub fn state(&self) -> &[f32] {
        &self.state
    }
}

#[cfg(test)]
mod tests;
