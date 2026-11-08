//! Physical constants and tuning values for the spider simulation.
//!
//! Units are SI throughout: metres, kilograms, seconds, newtons, radians.

use glam::Vec3;

// ---------------------------------------------------------------------------
// Bodies
// ---------------------------------------------------------------------------

/// Mass of the head (the root ball), in kg.
pub const HEAD_MASS: f32 = 5.0;
/// Radius of the head, treated as a solid sphere for its inertia, in m.
pub const HEAD_RADIUS: f32 = 0.25;

/// Mass of every joint (non-root ball), treated as a point mass, in kg.
pub const JOINT_MASS: f32 = 0.2;

/// Density of the stick material, in kg/m³ (roughly a hard plastic).
pub const STICK_DENSITY: f32 = 1200.0;
/// Radius of every stick, in m. Sticks are solid cylinders.
pub const STICK_RADIUS: f32 = 0.03;

// ---------------------------------------------------------------------------
// World
// ---------------------------------------------------------------------------

/// Gravitational acceleration (world is Z up), in m/s².
pub const GRAVITY: Vec3 = Vec3::new(0.0, 0.0, -9.81);

// ---------------------------------------------------------------------------
// Ground contact (spring-damper model, see fbd.typ)
// ---------------------------------------------------------------------------

/// Normal stiffness of the ground, in N/m.
pub const CONTACT_STIFFNESS: f32 = 20_000.0;
/// Normal damping of the ground, in N·s/m.
pub const CONTACT_DAMPING: f32 = 150.0;
/// Stiffness of the tangential "anchor" spring that models static friction, in N/m.
pub const FRICTION_STIFFNESS: f32 = 10_000.0;
/// Damping of the tangential anchor spring, in N·s/m.
pub const FRICTION_DAMPING: f32 = 100.0;
/// Default friction coefficient between a ball and the ground
/// ([`Solver::friction`](super::solver::Solver::friction) can change it).
pub const FRICTION_COEFFICIENT: f32 = 0.8;

// ---------------------------------------------------------------------------
// Joints
// ---------------------------------------------------------------------------

/// Stiffness of the spring that pushes a joint back inside its limits, in N·m/rad.
pub const JOINT_LIMIT_STIFFNESS: f32 = 500.0;
/// Damping applied only while a joint is past its limits, in N·m·s/rad.
pub const JOINT_LIMIT_DAMPING: f32 = 10.0;
/// Damping every joint always has, so a limp leg settles, in N·m·s/rad.
pub const JOINT_DAMPING: f32 = 0.5;

// ---------------------------------------------------------------------------
// Time stepping
// ---------------------------------------------------------------------------

/// Length of one simulation step (one call to `Solver::step`), in s.
pub const TIME_STEP: f32 = 1.0 / 60.0;
/// Sub-steps per step. The ground is stiff, so each sub-step must be short.
pub const SUBSTEPS: u32 = 20;
