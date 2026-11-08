//! Forward dynamics: moves the spider under gravity, ground contact and the
//! network's joint torques.
//!
//! The solver integrates the equations of motion derived in `fbd.typ`,
//!
//! ```text
//! M(q) q̈ + h(q, q̇) = τ + J_cᵀ c
//! ```
//!
//! in generalized coordinates `q`: the head's pose plus every joint angle.
//! Forces inside the sticks and joints never appear, because they do no work
//! on motions the joints allow.
//!
//! # Layout of the generalized vectors
//!
//! Every vector indexed by generalized coordinate (velocities, accelerations,
//! forces) uses this layout, with `n` = [`SpiderMech::dofs`]`.len()`:
//!
//! | index      | meaning                                         |
//! |------------|-------------------------------------------------|
//! | `0..3`     | head linear velocity (world x, y, z)            |
//! | `3..6`     | head angular velocity (world x, y, z)           |
//! | `6..6 + n` | joint angle rates, in [`SpiderMech::dofs`] order |
//!
//! The head's orientation is a quaternion in `q`, but its rate is an angular
//! velocity, so `q` has one more number than `q̇` for the head.

use std::collections::HashMap;

use glam::{Quat, Vec3};
use nalgebra::{DMatrix, DVector};

use super::ball::Ball;
use super::body::MassProperties;
use super::constants::{
    FRICTION_COEFFICIENT, GRAVITY, JOINT_DAMPING, JOINT_LIMIT_DAMPING, JOINT_LIMIT_STIFFNESS, SUBSTEPS, TIME_STEP,
};
use super::contact::Ground;
use super::spider_mech::{BallId, SpiderMech};
use crate::terrain::{FlatGround, Terrain};

/// Index of the head's linear velocity in a generalized vector.
const HEAD_LINEAR: usize = 0;
/// Index of the head's angular velocity in a generalized vector.
const HEAD_ANGULAR: usize = 3;
/// Index of the first joint in a generalized vector.
const FIRST_JOINT: usize = 6;

/// The generalized velocities `q̇`.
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

    fn get(&self, index: usize) -> f32 {
        match index {
            0..3 => self.head_linear[index - HEAD_LINEAR],
            3..6 => self.head_angular[index - HEAD_ANGULAR],
            _ => self.joints[index - FIRST_JOINT],
        }
    }
}

/// Simulates one spider.
///
/// It keeps the state `q` (inside the [`SpiderMech`]: head pose and joint
/// angles) and `q̇` ([`Velocities`]), and advances both with
/// [`step`](Self::step), whose only input is the network's joint torques.
/// With all torques zero the spider falls like a ragdoll.
pub struct Solver {
    spider: SpiderMech,
    velocities: Velocities,
    ground: Ground,
    terrain: Box<dyn Terrain>,
    time: f32,
    /// Gravitational acceleration; defaults to [`GRAVITY`].
    pub gravity: Vec3,
    /// Friction coefficient μ between the balls and the terrain; defaults
    /// to [`FRICTION_COEFFICIENT`].
    pub friction: f32,
    /// Whether the ground pushes back; on by default.
    pub ground_enabled: bool,
}

impl Solver {
    /// A solver for `spider`, starting at rest in its current pose.
    pub fn new(spider: SpiderMech) -> Self {
        let velocities = Velocities::zero(spider.dofs().len());
        Self {
            spider,
            velocities,
            ground: Ground::new(),
            terrain: Box::new(FlatGround::default()),
            time: 0.0,
            gravity: GRAVITY,
            friction: FRICTION_COEFFICIENT,
            ground_enabled: true,
        }
    }

    /// The surface the spider stands on; a [`FlatGround`] by default.
    pub fn terrain(&self) -> &dyn Terrain {
        self.terrain.as_ref()
    }

    /// Replaces the surface. Feet that were touching the old one forget
    /// where they touched down.
    pub fn set_terrain(&mut self, terrain: impl Terrain + 'static) {
        self.terrain = Box::new(terrain);
        self.ground = Ground::new();
    }

    /// The spider in its current pose (`q`).
    pub fn spider(&self) -> &SpiderMech {
        &self.spider
    }

    /// The current generalized velocities (`q̇`).
    pub fn velocities(&self) -> &Velocities {
        &self.velocities
    }

    /// Replaces the generalized velocities, for example to start with a push.
    pub fn set_velocities(&mut self, velocities: Velocities) {
        assert_eq!(velocities.joints.len(), self.spider.dofs().len(), "one rate per degree of freedom");
        self.velocities = velocities;
    }

    /// Whether `ball` is touching the ground right now.
    pub fn is_touching(&self, ball: BallId) -> bool {
        self.ground.is_touching(ball)
    }

    /// Simulated time so far, in s.
    pub fn time(&self) -> f32 {
        self.time
    }

    /// How many torques [`step`](Self::step) expects: one per joint degree of freedom.
    pub fn torque_count(&self) -> usize {
        self.spider.dofs().len()
    }

    /// Advances the simulation by [`TIME_STEP`] under the network's joint
    /// torques (in N·m, one per [`SpiderMech::dofs`] entry). The torques are
    /// held constant over the step.
    pub fn step(&mut self, network_torques: &[f32]) {
        assert_eq!(network_torques.len(), self.torque_count(), "one torque per degree of freedom");
        let dt = TIME_STEP / SUBSTEPS as f32;
        for _ in 0..SUBSTEPS {
            self.substep(network_torques, dt);
        }
    }

    /// One short step of semi-implicit Euler: velocities first, then
    /// positions with the new velocities. This is stable for stiff contacts,
    /// unlike plain Euler, and cheaper than RK4 across contact events.
    fn substep(&mut self, network_torques: &[f32], dt: f32) {
        let motions = self.body_motions();
        let contact_forces = self.contact_forces(&motions);
        let joint_torques = self.joint_torques(network_torques);
        let accelerations = self.accelerations(&motions, &contact_forces, &joint_torques);

        // q̇ <- q̇ + q̈ dt
        let v = &mut self.velocities;
        v.head_linear += dt * Vec3::new(accelerations[0], accelerations[1], accelerations[2]);
        v.head_angular += dt * Vec3::new(accelerations[3], accelerations[4], accelerations[5]);
        for (rate, acceleration) in v.joints.iter_mut().zip(&accelerations[FIRST_JOINT..]) {
            *rate += dt * acceleration;
        }

        // q <- q + q̇ dt  (the head turns by the rotation vector ω dt)
        let position = self.spider.head_position() + dt * v.head_linear;
        let orientation = Quat::from_scaled_axis(dt * v.head_angular) * self.spider.head_orientation();
        self.spider.set_head_pose(position, orientation);
        let angles: Vec<f32> =
            self.spider.joint_angles().iter().zip(&v.joints).map(|(angle, rate)| angle + dt * rate).collect();
        self.spider.set_joint_angles(&angles); // also updates the kinematics

        self.time += dt;
    }

    // -- Kinematics of motion -------------------------------------------------

    /// Velocity state of every body (the head, and each bone with its ball),
    /// walking down from the head. See [`BodyMotion`].
    fn body_motions(&self) -> HashMap<BallId, BodyMotion> {
        let spider = &self.spider;
        let mut motions = HashMap::with_capacity(spider.len());
        motions.insert(spider.head(), BodyMotion::head(spider, &self.velocities));

        for id in spider.ids().skip(1) {
            let parent = spider.parent(id).expect("every ball but the head has a parent");
            let parent_motion = &motions[&parent];
            let pivot = spider.ball(parent).position();

            // The bone starts where the parent body is at the pivot, then adds
            // each of its own joint rotations in turn.
            let mut motion = BodyMotion {
                origin: pivot,
                origin_velocity: parent_motion.point_velocity(pivot),
                origin_bias: parent_motion.point_bias(pivot),
                angular_velocity: parent_motion.angular_velocity,
                angular_bias: parent_motion.angular_bias,
                columns: parent_motion.columns.clone(),
            };
            for (index, &dof) in spider.dofs().iter().enumerate().filter(|(_, dof)| dof.ball == id) {
                let (axis, _) = spider.dof_axis(dof);
                let column = FIRST_JOINT + index;
                let spin = axis * self.velocities.get(column);
                // The axis is carried around by everything turning before it,
                // which accelerates the bone even at constant joint rate.
                motion.angular_bias += motion.angular_velocity.cross(spin);
                motion.angular_velocity += spin;
                motion.columns.push(Column::Rotation { index: column, axis, pivot });
            }
            motions.insert(id, motion);
        }
        motions
    }

    // -- Forces ----------------------------------------------------------------

    /// Ground contact force on every ball (zero while it is in the air).
    fn contact_forces(&mut self, motions: &HashMap<BallId, BodyMotion>) -> HashMap<BallId, Vec3> {
        let ids: Vec<BallId> = self.spider.ids().collect();
        ids.into_iter()
            .map(|id| {
                let position = self.spider.ball(id).position();
                let force = if self.ground_enabled {
                    let velocity = motions[&id].point_velocity(position);
                    self.ground.contact_force(id, position, velocity, self.terrain.as_ref(), self.friction)
                } else {
                    Vec3::ZERO
                };
                (id, force)
            })
            .collect()
    }

    /// Total torque at each joint degree of freedom: the network's command
    /// plus the passive joint damping and joint-limit springs.
    fn joint_torques(&self, network_torques: &[f32]) -> Vec<f32> {
        self.spider
            .dofs()
            .iter()
            .enumerate()
            .map(|(index, &dof)| {
                let angle = self.spider.angle(dof);
                let rate = self.velocities.joints[index];
                let range = self.spider.ball(dof.ball).joint.range(dof.axis);

                let damping = -JOINT_DAMPING * rate;
                let overshoot = angle - range.clamp(angle);
                let limit = if overshoot == 0.0 {
                    0.0
                } else {
                    -JOINT_LIMIT_STIFFNESS * overshoot - JOINT_LIMIT_DAMPING * rate
                };
                network_torques[index] + damping + limit
            })
            .collect()
    }

    // -- Dynamics ----------------------------------------------------------------

    /// Solves `M q̈ = τ + J_cᵀ c - h` for the generalized accelerations `q̈`.
    ///
    /// `M` and the right-hand side are built body part by body part, exactly
    /// as in `fbd.typ`:
    ///
    /// ```text
    /// M   += m J_vᵀ J_v + J_ωᵀ I J_ω
    /// rhs += J_vᵀ (m g + contact - m a_bias) - J_ωᵀ (I α_bias + ω × I ω)
    /// ```
    ///
    /// where `a_bias`, `α_bias` are the accelerations the part has even when
    /// `q̈ = 0` (centripetal and Coriolis). The `- m a_bias` and the
    /// `ω × I ω` terms together are the velocity part of `h`; `- m g` is its
    /// gravity part.
    fn accelerations(
        &self,
        motions: &HashMap<BallId, BodyMotion>,
        contact_forces: &HashMap<BallId, Vec3>,
        joint_torques: &[f32],
    ) -> Vec<f32> {
        let size = FIRST_JOINT + joint_torques.len();
        let mut mass_matrix = DMatrix::<f64>::zeros(size, size);
        let mut rhs = DVector::<f64>::zeros(size);

        for (index, &torque) in joint_torques.iter().enumerate() {
            rhs[FIRST_JOINT + index] += torque as f64;
        }

        for id in self.spider.ids() {
            let motion = &motions[&id];
            for part in body_parts(self.spider.ball(id), &self.spider, id) {
                let inertia = part.mass.world_inertia(part.orientation);
                let mass = part.mass.mass;
                let omega = motion.angular_velocity;

                // Mass matrix: every pair of columns this part depends on.
                for a in &motion.columns {
                    let (va, wa) = (a.linear(part.center), a.angular());
                    for b in &motion.columns {
                        let (vb, wb) = (b.linear(part.center), b.angular());
                        let entry = mass * va.dot(vb) + wa.dot(inertia * wb);
                        mass_matrix[(a.index(), b.index())] += entry as f64;
                    }
                }

                // Right-hand side: gravity, minus the velocity terms.
                let force = mass * (self.gravity - motion.point_bias(part.center));
                let torque = -(inertia * motion.angular_bias + omega.cross(inertia * omega));
                for column in &motion.columns {
                    let generalized = column.linear(part.center).dot(force) + column.angular().dot(torque);
                    rhs[column.index()] += generalized as f64;
                }
            }

            // Contact force, applied at the ball: J_cᵀ c.
            let position = self.spider.ball(id).position();
            let contact = contact_forces[&id];
            for column in &motion.columns {
                rhs[column.index()] += column.linear(position).dot(contact) as f64;
            }
        }

        let q_ddot = match mass_matrix.clone().cholesky() {
            Some(cholesky) => cholesky.solve(&rhs),
            None => mass_matrix.lu().solve(&rhs).expect("the mass matrix is singular"),
        };
        q_ddot.iter().map(|&x| x as f32).collect()
    }

    /// Kinetic plus gravitational potential energy, in J. Handy for checking
    /// the integrator: with no damping, torques or contact it stays nearly constant.
    pub fn energy(&self) -> f32 {
        let motions = self.body_motions();
        let mut energy = 0.0;
        for id in self.spider.ids() {
            let motion = &motions[&id];
            for part in body_parts(self.spider.ball(id), &self.spider, id) {
                let velocity = motion.point_velocity(part.center);
                let omega = motion.angular_velocity;
                let inertia = part.mass.world_inertia(part.orientation);
                energy += 0.5 * part.mass.mass * velocity.length_squared();
                energy += 0.5 * omega.dot(inertia * omega);
                energy -= part.mass.mass * self.gravity.dot(part.center);
            }
        }
        energy
    }

    /// Centre of mass of the whole spider, in world space.
    pub fn centre_of_mass(&self) -> Vec3 {
        let (mut weighted, mut total) = (Vec3::ZERO, 0.0);
        for id in self.spider.ids() {
            for part in body_parts(self.spider.ball(id), &self.spider, id) {
                weighted += part.mass.mass * part.center;
                total += part.mass.mass;
            }
        }
        weighted / total
    }
}

/// One rigid piece of mass on a body, placed in the world.
struct BodyPart {
    center: Vec3,
    orientation: Quat,
    mass: MassProperties,
}

/// The pieces of mass that move with ball `id`'s body: the head sphere for
/// the head; otherwise the ball's point mass and the stick from its parent.
fn body_parts(ball: &Ball, spider: &SpiderMech, id: BallId) -> Vec<BodyPart> {
    let mut parts = vec![BodyPart { center: ball.position(), orientation: ball.frame(), mass: ball.ball_mass }];
    if let (Some(stick), Some(parent)) = (ball.stick_mass, spider.parent(id)) {
        let center = 0.5 * (ball.position() + spider.ball(parent).position());
        parts.push(BodyPart { center, orientation: ball.frame(), mass: stick });
    }
    parts
}

/// How one body (the head, or one bone) is moving, plus its Jacobian.
///
/// A point `x` fixed on the body moves with
///
/// ```text
/// velocity     = origin_velocity + ω × (x - origin)
/// acceleration = J q̈ + bias,  bias = origin_bias + α_bias × (x - origin) + ω × (ω × (x - origin))
/// ```
///
/// The bias is the acceleration the point has when `q̈ = 0`: the `J̇ q̇` term.
#[derive(Debug, Clone)]
struct BodyMotion {
    origin: Vec3,
    origin_velocity: Vec3,
    origin_bias: Vec3,
    angular_velocity: Vec3,
    angular_bias: Vec3,
    /// The generalized coordinates that move this body, as Jacobian columns.
    columns: Vec<Column>,
}

impl BodyMotion {
    /// The head: its velocity is its own coordinates' rate, with no bias.
    fn head(spider: &SpiderMech, velocities: &Velocities) -> Self {
        let center = spider.head_position();
        let mut columns = Vec::with_capacity(6);
        for (i, direction) in [Vec3::X, Vec3::Y, Vec3::Z].into_iter().enumerate() {
            columns.push(Column::Translation { index: HEAD_LINEAR + i, direction });
        }
        for (i, axis) in [Vec3::X, Vec3::Y, Vec3::Z].into_iter().enumerate() {
            columns.push(Column::Rotation { index: HEAD_ANGULAR + i, axis, pivot: center });
        }
        Self {
            origin: center,
            origin_velocity: velocities.head_linear,
            origin_bias: Vec3::ZERO,
            angular_velocity: velocities.head_angular,
            angular_bias: Vec3::ZERO,
            columns,
        }
    }

    fn point_velocity(&self, point: Vec3) -> Vec3 {
        self.origin_velocity + self.angular_velocity.cross(point - self.origin)
    }

    fn point_bias(&self, point: Vec3) -> Vec3 {
        let arm = point - self.origin;
        let omega = self.angular_velocity;
        self.origin_bias + self.angular_bias.cross(arm) + omega.cross(omega.cross(arm))
    }
}

/// One column of a body's Jacobian: how the body moves when one generalized
/// coordinate moves at unit rate.
#[derive(Debug, Clone, Copy)]
enum Column {
    /// The whole body slides along `direction` (the head's position coordinates).
    Translation { index: usize, direction: Vec3 },
    /// The body turns about `axis` through `pivot` (a joint, or the head's orientation).
    Rotation { index: usize, axis: Vec3, pivot: Vec3 },
}

impl Column {
    fn index(&self) -> usize {
        match *self {
            Column::Translation { index, .. } | Column::Rotation { index, .. } => index,
        }
    }

    /// Velocity of `point` per unit rate: the column of the linear Jacobian `J_v`.
    fn linear(&self, point: Vec3) -> Vec3 {
        match *self {
            Column::Translation { direction, .. } => direction,
            Column::Rotation { axis, pivot, .. } => axis.cross(point - pivot),
        }
    }

    /// Angular velocity per unit rate: the column of the angular Jacobian `J_ω`.
    fn angular(&self) -> Vec3 {
        match *self {
            Column::Translation { .. } => Vec3::ZERO,
            Column::Rotation { axis, .. } => axis,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::physics::ball::Joint;
    use crate::physics::constraints::{AngleRange, SwingLimit};
    use std::f32::consts::FRAC_PI_4;

    /// A head with two hinged legs, one on each side.
    fn two_legged(height: f32) -> SpiderMech {
        let mut spider = SpiderMech::new(Vec3::new(0.0, 0.0, height), Quat::IDENTITY);
        for side in [1.0f32, -1.0] {
            let rest = Joint::rest_from_forward_up(Vec3::new(side, 0.0, 0.0), Vec3::Z);
            let coxa = spider.attach(spider.head(), Joint::new(rest, 0.4, SwingLimit::hinge_z(AngleRange::symmetric(FRAC_PI_4))));
            let femur = spider.attach(coxa, Joint::new(Quat::from_rotation_x(0.6), 0.6, SwingLimit::hinge_x(AngleRange::symmetric(1.5))));
            spider.attach(femur, Joint::new(Quat::from_rotation_x(-1.8), 0.8, SwingLimit::hinge_x(AngleRange::symmetric(1.5))));
        }
        spider
    }

    fn zero_torques(solver: &Solver) -> Vec<f32> {
        vec![0.0; solver.torque_count()]
    }

    #[test]
    fn rigid_free_fall_accelerates_at_g() {
        let mut solver = Solver::new(two_legged(10.0));
        solver.ground_enabled = false;
        solver.step(&zero_torques(&solver));
        let v = solver.velocities();
        assert!((v.head_linear - GRAVITY * TIME_STEP).length() < 1e-3, "{:?}", v.head_linear);
        assert!(v.joints.iter().all(|rate| rate.abs() < 1e-3), "joints stay still: {:?}", v.joints);
    }

    #[test]
    fn momentum_is_conserved_without_external_forces() {
        let mut solver = Solver::new(two_legged(10.0));
        solver.ground_enabled = false;
        solver.gravity = Vec3::ZERO;
        let centroid_before = solver.spider().centroid();
        let com_before = solver.centre_of_mass();
        // Drive one joint; internal motion alone must not move the centre of mass.
        let mut torques = zero_torques(&solver);
        torques[1] = 5.0;
        for _ in 0..30 {
            solver.step(&torques);
        }
        assert!((solver.centre_of_mass() - com_before).length() < 1e-3);
        assert!((solver.spider().centroid() - centroid_before).length() > 1e-3, "the legs did move");
    }

    #[test]
    fn energy_is_conserved_in_free_flight() {
        // No gravity, no ground: only kinetic energy, lost only to joint damping.
        let mut solver = Solver::new(two_legged(10.0));
        solver.ground_enabled = false;
        solver.gravity = Vec3::ZERO;
        let mut velocities = Velocities::zero(solver.torque_count());
        velocities.joints = (0..solver.torque_count()).map(|i| if i % 2 == 0 { 0.5 } else { -0.3 }).collect();
        velocities.head_angular = Vec3::new(0.1, 0.0, 0.2);
        solver.set_velocities(velocities);

        let start = solver.energy();
        let mut dissipated = 0.0;
        for _ in 0..30 {
            let rates_before: f32 = solver.velocities().joints.iter().map(|r| r * r).sum();
            solver.step(&zero_torques(&solver));
            let rates_after: f32 = solver.velocities().joints.iter().map(|r| r * r).sum();
            // Damping power b θ̇², integrated with the trapezoid rule.
            dissipated += JOINT_DAMPING * 0.5 * (rates_before + rates_after) * TIME_STEP;
        }
        let error = (solver.energy() + dissipated - start).abs() / start;
        assert!(error < 1e-3, "energy balance off by {error}");
    }

    #[test]
    fn ragdoll_comes_to_rest_on_the_ground() {
        let mut solver = Solver::new(two_legged(0.6));
        for _ in 0..240 {
            solver.step(&zero_torques(&solver));
        }
        let spider = solver.spider();
        for id in spider.ids() {
            assert!(spider.ball(id).position().z > -0.02, "nothing sinks through the floor");
        }
        assert!(solver.velocities().head_linear.length() < 0.05, "settled: {:?}", solver.velocities().head_linear);
    }

    #[test]
    fn ragdoll_lands_on_the_terrain_it_is_given() {
        // A raised floor: the spider starts 0.6 m above it, not above z = 0.
        let mut solver = Solver::new(two_legged(1.6));
        solver.set_terrain(crate::terrain::FlatGround { height: 1.0 });
        for _ in 0..240 {
            solver.step(&zero_torques(&solver));
        }
        let spider = solver.spider();
        for id in spider.ids() {
            assert!(spider.ball(id).position().z > 0.98, "nothing sinks through the raised floor");
        }
        assert!(solver.velocities().head_linear.length() < 0.05, "settled: {:?}", solver.velocities().head_linear);
    }
}
