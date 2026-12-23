//! The tuning of the simulation that depends on the size of the robot: time
//! step, ground contact, leg contact and joint limits.
//!
//! The demo spider (about 70 kg) and the real robot (2.6 kg) need very
//! different contact springs, so these belong to a spider rather than being
//! constants of the kernel. [`PhysicsParams::demo`] is made of the values in
//! [`constants`](super::constants).

use super::constants::*;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PhysicsParams {
    /// Length of one step (one call to `GpuSolver::step*`), in s.
    pub time_step: f32,
    /// Sub-steps per step.
    pub substeps: u32,
    /// Normal stiffness (N/m) and damping (N·s/m) of the ground.
    pub contact_stiffness: f32,
    pub contact_damping: f32,
    /// Stiffness and damping of the friction anchor spring.
    pub friction_stiffness: f32,
    pub friction_damping: f32,
    /// Friction coefficient a solver starts with.
    pub friction: f32,
    /// Radius of a leg bone as a capsule, in m.
    pub leg_radius: f32,
    /// Stiffness and damping of the push between two touching bones.
    pub leg_contact_stiffness: f32,
    pub leg_contact_damping: f32,
    /// Spring (N·m/rad) and damper (N·m·s/rad) of a joint past its limits.
    pub joint_limit_stiffness: f32,
    pub joint_limit_damping: f32,
    /// Damping every joint always has, in N·m·s/rad.
    pub joint_damping: f32,
}

impl PhysicsParams {
    /// The values the demo spider has always used.
    pub const fn demo() -> Self {
        Self {
            time_step: TIME_STEP,
            substeps: SUBSTEPS,
            contact_stiffness: CONTACT_STIFFNESS,
            contact_damping: CONTACT_DAMPING,
            friction_stiffness: FRICTION_STIFFNESS,
            friction_damping: FRICTION_DAMPING,
            friction: FRICTION_COEFFICIENT,
            leg_radius: LEG_RADIUS,
            leg_contact_stiffness: LEG_CONTACT_STIFFNESS,
            leg_contact_damping: LEG_CONTACT_DAMPING,
            joint_limit_stiffness: JOINT_LIMIT_STIFFNESS,
            joint_limit_damping: JOINT_LIMIT_DAMPING,
            joint_damping: JOINT_DAMPING,
        }
    }

    /// For the real robot: 100 Hz steps (the walking controller's rate) of
    /// 6 sub-steps. Twice as many give the same results in the walking tests.
    ///
    /// Standing on four feet, each carries 6.3 N: 8 kN/m gives by 0.8 mm,
    /// about what the TPU foot does. The servos' reflected rotor inertia
    /// (see [`ServoModel::armature`](super::ServoModel::armature)) makes a
    /// foot feel like at least 1 kg, so these springs are far from the
    /// stability limit of the sub-step (about `4 m / dt²` = 1.4 MN/m).
    pub const fn robot() -> Self {
        Self {
            time_step: 0.01,
            substeps: 6,
            contact_stiffness: 8_000.0,
            contact_damping: 80.0,
            friction_stiffness: 5_000.0,
            friction_damping: 50.0,
            friction: 0.6,
            leg_radius: 0.012,
            leg_contact_stiffness: 5_000.0,
            leg_contact_damping: 20.0,
            joint_limit_stiffness: 60.0,
            joint_limit_damping: 1.0,
            // The servo model has its own friction and back-EMF.
            joint_damping: 0.0,
        }
    }
}
