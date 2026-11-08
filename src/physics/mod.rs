//! Physics body for the mechanical spider.
//!
//! A [`SpiderMech`] is the body: its head has a world position and
//! orientation, and it owns a tree of [`Ball`]s (an [`indextree::Arena`], so
//! every ball is wrapped in a generic tree node). Every ball is stored as a
//! transform relative to its parent: a [`Joint`] (rest orientation, bone
//! length, limits) plus its current [`JointAngles`].
//!
//! The [`Solver`] owns a spider and moves it: it keeps the generalized
//! coordinates `q` and velocities `q̇`, and each [`Solver::step`] takes only
//! the network's joint torques.
//!
//! Conventions (same as the display, and as Blender bones):
//!
//! * World is right-handed and **Z up**.
//! * A bone's local frame has **+Y along the bone** (parent -> ball). Local
//!   **X** and **Z** are the two bend (swing) axes and **Y** is roll (twist).
//!
//! The maths is written up next to this file: `constraints.typ` (how joint
//! limits are measured) and `fbd.typ` (forces, torques and the equations of
//! motion the solver integrates).
//!
//! * [`ball`]        – [`Ball`], [`Joint`], [`JointAngles`] and [`Axis`].
//! * [`body`]        – mass and inertia tensors of the head, joints and sticks.
//! * [`constants`]   – masses, sizes, ground and joint tuning, time step.
//! * [`constraints`] – angle ranges and swing/twist maths.
//! * [`contact`]     – the spring-damper ground model.
//! * [`spider_mech`] – [`SpiderMech`], the ball tree and forward kinematics.
//! * [`solver`]      – [`Solver`], the forward dynamics.

pub mod ball;
pub mod body;
pub mod constants;
pub mod constraints;
pub mod contact;
pub mod solver;
pub mod spider_mech;

pub use ball::{Axis, Ball, Joint, JointAngles};
pub use body::MassProperties;
pub use constraints::{AngleRange, SwingLimit, TwistLimit};
pub use solver::{Solver, Velocities};
pub use spider_mech::{BallId, Dof, SpiderMech};
