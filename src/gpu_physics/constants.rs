//! Physical constants and tuning values for the spider simulation.
//!
//! Units are SI throughout: metres, kilograms, seconds, newtons, radians.

use glam::Vec3;

// ---------------------------------------------------------------------------
// Bodies
// ---------------------------------------------------------------------------

/// Mass of the head (the root ball), in kg.
pub const HEAD_MASS: f32 = 5.0;
/// Radius of the head, in m: a solid sphere for its inertia, and the size of
/// the ball that touches the ground.
pub const HEAD_RADIUS: f32 = 0.25;

/// Mass of every joint (non-root ball), treated as a point mass, in kg.
pub const JOINT_MASS: f32 = 0.2;
/// Radius of a joint ball (neither the head nor a foot) for ground contact, in m.
pub const JOINT_RADIUS: f32 = 0.09;
/// Radius of a foot (a ball with no children) for ground contact, in m.
pub const FOOT_RADIUS: f32 = 0.07;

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
/// Points along each leg bone where it is tested against the ground as a
/// capsule of radius [`LEG_RADIUS`], evenly spaced: point `k` (from 1) is at
/// the fraction `k / (n + 1)`, so 0.25, 0.5 and 0.75 for 3. The ends are
/// balls, which have their own contact.
pub const BONE_GROUND_SAMPLES: usize = 3;
/// Default friction coefficient between a ball and the ground
/// ([`GpuSolver::friction`](crate::gpu_physics::GpuSolver::friction) can change it).
pub const FRICTION_COEFFICIENT: f32 = 0.8;

// ---------------------------------------------------------------------------
// Contact between the legs (see contact.rs, `closest_points_on_segments`)
// ---------------------------------------------------------------------------

/// Radius of a leg bone as a capsule, in m: two bones touch closer than twice this.
pub const LEG_RADIUS: f32 = 0.05;
/// Stiffness of the push between two touching bones, in N/m.
pub const LEG_CONTACT_STIFFNESS: f32 = 20_000.0;
/// Damping of that push, in N·s/m.
pub const LEG_CONTACT_DAMPING: f32 = 150.0;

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

/// Length of one simulation step (one call to `GpuSolver::step`), in s.
pub const TIME_STEP: f32 = 1.0 / 60.0;
/// Sub-steps per step. The ground is stiff, so each sub-step must be short.
pub const SUBSTEPS: u32 = 20;
