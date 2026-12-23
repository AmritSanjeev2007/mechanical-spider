//! The spider and its physics, simulated on the GPU.
//!
//! **The spider.** A [`SpiderMech`] is the body: its head has a world
//! position and orientation, and it owns a tree of [`Ball`]s (an
//! [`indextree::Arena`], so every ball is wrapped in a generic tree node).
//! Every ball is stored as a transform relative to its parent: a [`Joint`]
//! (rest orientation, bone length, limits) plus its current [`JointAngles`].
//!
//! **The solver.** Training needs thousands of spiders simulated at once (see
//! `network/training.typ`). [`GpuSolver`] runs many independent copies of the
//! same spider in one GPU kernel, one thread per spider, written in CubeCL
//! and run through `wgpu` (Vulkan, Metal or DirectX 12). It flattens a
//! [`SpiderMech`] into arrays ([`Topology`]) and integrates the equations of
//! `fbd.typ`. It is the only solver: the viewer, training and drive mode all
//! use it.
//!
//! Conventions (same as the display, and as Blender bones):
//!
//! * World is right-handed and **Z up**.
//! * A bone's local frame has **+Y along the bone** (parent -> ball). Local
//!   **X** and **Z** are the two bend (swing) axes and **Y** is roll (twist).
//!
//! The maths is written up next to this file: `constraints.typ` (how joint
//! limits are measured) and `fbd.typ` (forces, torques and the equations of
//! motion the kernel integrates).
//!
//! * [`ball`]        – [`Ball`], [`Joint`], [`JointAngles`] and [`Axis`].
//! * [`body`]        – mass and inertia tensors of the head, joints and sticks.
//! * [`constants`]   – the demo spider's masses, sizes, ground and joint tuning, time step.
//! * [`physics_params`] – the tuning that depends on a spider's size.
//! * [`servo`]       – [`ServoModel`], the real robot's actuators.
//! * [`constraints`] – angle ranges and swing/twist maths.
//! * [`spider_mech`] – [`SpiderMech`], the ball tree and forward kinematics.
//! * [`topology`]    – the spider's shape as flat arrays.
//! * [`kernel`]      – the solver, a CubeCL kernel.
//! * [`solver`]      – [`GpuSolver`]: buffers, launching, reading back.
//!
//! The tests check the kernel against physical laws (free fall, conserved
//! momentum and energy, resting on the ground, friction on slopes) rather
//! than against a second implementation.

pub mod ball;
pub mod body;
pub mod constants;
pub mod constraints;
pub mod kernel;
pub mod physics_params;
pub mod servo;
pub mod solver;
pub mod spider_mech;
pub mod topology;

pub use ball::{Axis, Ball, Joint, JointAngles};
pub use body::MassProperties;
pub use constraints::{AngleRange, SwingLimit, TwistLimit};
pub use physics_params::PhysicsParams;
pub use servo::ServoModel;
pub use solver::{GpuSolver, PdGains, ServoLoad, Velocities};
pub use spider_mech::{BallId, Dof, SpiderMech};
pub use topology::Topology;

#[cfg(test)]
mod tests;
