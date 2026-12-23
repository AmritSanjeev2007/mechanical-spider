//! The spider: its head's world pose plus the tree of balls it owns.

use glam::{Quat, Vec3};
use indextree::{Arena, NodeId};

use super::ball::{Axis, Ball, Joint};
use super::constraints::{AngleRange, SwingLimit};
use super::body::MassProperties;
use super::constants::{FOOT_RADIUS, HEAD_RADIUS, JOINT_RADIUS};
use super::physics_params::PhysicsParams;

/// Handle to a ball inside a [`SpiderMech`].
pub type BallId = NodeId;

/// One degree of freedom of a joint: ball `ball` turning about `axis`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Dof {
    pub ball: BallId,
    pub axis: Axis,
}

/// What a bone and the ball at its end are made of, for
/// [`SpiderMech::attach_bone`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bone {
    /// Mass of the ball.
    pub ball: MassProperties,
    /// Mass of the bone itself.
    pub stick: MassProperties,
    /// Radius of the ball for ground contact, in m.
    pub radius: f32,
    /// Whether the bone touches the ground and other legs (as a capsule of
    /// [`PhysicsParams::leg_radius`]).
    pub collides: bool,
}

/// The spider's body.
///
/// The head (the root ball) has a global position and orientation. Every
/// other ball is a transform relative to its parent: the first ball of each
/// leg relative to the head, every later one relative to the ball before it.
/// World positions and frames are derived from that by
/// [`update_kinematics`](Self::update_kinematics).
///
/// Together, the head pose and all joint angles are the generalized
/// coordinates `q` of the equations of motion (see `fbd.typ`).
#[derive(Debug, Clone)]
pub struct SpiderMech {
    head_position: Vec3,
    head_orientation: Quat,
    balls: Arena<Ball>,
    head: BallId,
    dofs: Vec<Dof>,
    /// Time step, contact springs and so on, suited to this spider's size.
    pub physics: PhysicsParams,
}

impl SpiderMech {
    /// A spider that is only a head, at the given pose.
    pub fn new(head_position: Vec3, head_orientation: Quat) -> Self {
        Self::with_body(head_position, head_orientation, MassProperties::head(), HEAD_RADIUS, PhysicsParams::demo())
    }

    /// Like [`new`](Self::new), with a head of the given mass and ground
    /// contact radius, simulated with `physics`.
    pub fn with_body(head_position: Vec3, head_orientation: Quat, mass: MassProperties, radius: f32, physics: PhysicsParams) -> Self {
        let mut balls = Arena::new();
        let mut root = Ball::new(Joint::root(), mass, None);
        root.radius = Some(radius);
        let head = balls.new_node(root);
        let mut spider = Self {
            head_position,
            head_orientation: head_orientation.normalize(),
            balls,
            head,
            dofs: Vec::new(),
            physics,
        };
        spider.update_kinematics();
        spider
    }

    // -- Building ----------------------------------------------------------

    /// Adds a ball at the end of a new bone from `parent`. The ball starts at
    /// its rest pose (all angles zero); the stick's mass follows from its length.
    pub fn attach(&mut self, parent: BallId, joint: Joint) -> BallId {
        let mut ball = Ball::new(joint, MassProperties::joint(), Some(MassProperties::stick(joint.length)));
        // Bones on the head overlap there, so they are left out of the contacts.
        ball.collides = parent != self.head;
        self.add(parent, ball)
    }

    /// Adds a ball at the end of a new bone from `parent`, made of `bone`.
    pub fn attach_bone(&mut self, parent: BallId, joint: Joint, bone: Bone) -> BallId {
        let mut ball = Ball::new(joint, bone.ball, Some(bone.stick));
        ball.radius = Some(bone.radius);
        ball.collides = bone.collides;
        self.add(parent, ball)
    }

    fn add(&mut self, parent: BallId, ball: Ball) -> BallId {
        let joint = ball.joint;
        let id = parent.append_value(ball, &mut self.balls);
        self.dofs.extend(joint.free_axes().map(|axis| Dof { ball: id, axis }));
        self.update_kinematics();
        id
    }

    // -- The tree -----------------------------------------------------------

    /// The head (root ball).
    pub fn head(&self) -> BallId {
        self.head
    }

    /// Same as [`head`](Self::head); the root of the ball tree.
    pub fn root(&self) -> BallId {
        self.head
    }

    pub fn ball(&self, id: BallId) -> &Ball {
        self.balls[id].get()
    }

    pub fn parent(&self, id: BallId) -> Option<BallId> {
        self.balls[id].parent()
    }

    pub fn children(&self, id: BallId) -> impl Iterator<Item = BallId> + '_ {
        id.children(&self.balls)
    }

    /// Radius of `id` as a sphere touching the ground: its own
    /// [`radius`](Ball::radius) if it has one, else [`HEAD_RADIUS`] for
    /// the head, [`FOOT_RADIUS`] for a ball with no children, and
    /// [`JOINT_RADIUS`] for every other ball. The display draws these sizes.
    pub fn contact_radius(&self, id: BallId) -> f32 {
        if let Some(radius) = self.ball(id).radius {
            radius
        } else if id == self.head() {
            HEAD_RADIUS
        } else if self.children(id).next().is_none() {
            FOOT_RADIUS
        } else {
            JOINT_RADIUS
        }
    }

    /// Every ball, parents before children (pre-order from the head).
    pub fn ids(&self) -> impl Iterator<Item = BallId> + '_ {
        self.head.descendants(&self.balls)
    }

    pub fn len(&self) -> usize {
        self.balls.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The underlying generic tree, for traversals not wrapped here.
    pub fn tree(&self) -> &Arena<Ball> {
        &self.balls
    }

    // -- Pose (the generalized coordinates q) --------------------------------

    pub fn head_position(&self) -> Vec3 {
        self.head_position
    }

    pub fn head_orientation(&self) -> Quat {
        self.head_orientation
    }

    /// Every joint degree of freedom, in the order the solver's torque and
    /// angle vectors use. Parents come before children.
    pub fn dofs(&self) -> &[Dof] {
        &self.dofs
    }

    /// Current angle of one degree of freedom.
    pub fn angle(&self, dof: Dof) -> f32 {
        self.ball(dof.ball).angles.get(dof.axis)
    }

    /// Current angles of all degrees of freedom, in [`dofs`](Self::dofs) order.
    pub fn joint_angles(&self) -> Vec<f32> {
        self.dofs.iter().map(|&dof| self.angle(dof)).collect()
    }

    /// Moves the head. Call [`update_kinematics`](Self::update_kinematics) afterwards.
    pub fn set_head_pose(&mut self, position: Vec3, orientation: Quat) {
        self.head_position = position;
        self.head_orientation = orientation.normalize();
    }

    /// Sets one joint angle. Call [`update_kinematics`](Self::update_kinematics) afterwards.
    pub fn set_angle(&mut self, dof: Dof, angle: f32) {
        self.balls[dof.ball].get_mut().angles.set(dof.axis, angle);
    }

    /// Sets all joint angles, in [`dofs`](Self::dofs) order, and updates the kinematics.
    pub fn set_joint_angles(&mut self, angles: &[f32]) {
        assert_eq!(angles.len(), self.dofs.len(), "one angle per degree of freedom");
        for (i, &angle) in angles.iter().enumerate() {
            self.set_angle(self.dofs[i], angle);
        }
        self.update_kinematics();
    }

    // -- The demo spider -------------------------------------------------------

    /// A rough eight-legged body: a head with coxa -> femur -> tibia legs,
    /// four down each side, front legs pointing towards -Y (Blender front).
    /// The coxa yaws; the femur and tibia hinge up and down. 24 joint
    /// degrees of freedom, 8 feet. The display shows it and training uses it.
    pub fn demo() -> SpiderMech {
        let yaw = SwingLimit::hinge_z(AngleRange::symmetric(0.6));
        let bend = SwingLimit::hinge_x(AngleRange::symmetric(1.4));
        let mut spider = SpiderMech::new(Vec3::new(0.0, 0.0, 0.6), Quat::IDENTITY);
        let head = spider.head();
        for side in [1.0f32, -1.0] {
            for k in 0..4 {
                // -60 deg (forward) to +60 deg (back) around the body.
                let a = (-60.0 + 40.0 * k as f32).to_radians();
                let out = Vec3::new(side * a.cos(), a.sin(), 0.0);
                let coxa = spider.attach(head, Joint::new(Joint::rest_from_forward_up(out, Vec3::Z), 0.35, yaw));
                // Femur rises (+X rotation tilts the bone towards its local +Z, i.e. up)...
                let femur = spider.attach(coxa, Joint::new(Quat::from_rotation_x(0.7), 0.8, bend));
                // ...and the tibia comes back down to the ground.
                spider.attach(femur, Joint::new(Quat::from_rotation_x(-1.9), 1.0, bend));
            }
        }
        spider
    }

    // -- Kinematics ----------------------------------------------------------

    /// Recomputes every ball's world frame and position from the head pose
    /// and the joint angles (forward kinematics), walking down from the head.
    pub fn update_kinematics(&mut self) {
        let order: Vec<BallId> = self.ids().collect();
        let head = self.head;
        self.balls[head].get_mut().set_world(self.head_orientation, self.head_position);

        for id in order.into_iter().skip(1) {
            let parent = self.parent(id).expect("every ball but the head has a parent");
            let (parent_frame, parent_position) = (self.ball(parent).frame(), self.ball(parent).position());
            let ball = self.ball(id);
            let frame = parent_frame * ball.joint.rest * ball.angles.rotation();
            let position = parent_position + frame * Vec3::Y * ball.joint.length;
            self.balls[id].get_mut().set_world(frame, position);
        }
    }

    /// World direction of one degree of freedom's rotation axis, and the point
    /// it turns about (the parent ball's position).
    ///
    /// A joint's axes are applied in [`Axis::ORDER`], so each axis is taken in
    /// the frame left by the rotations before it.
    pub fn dof_axis(&self, dof: Dof) -> (Vec3, Vec3) {
        let ball = self.ball(dof.ball);
        let parent = self.ball(self.parent(dof.ball).expect("the head has no joint"));
        let mut frame = parent.frame() * ball.joint.rest;
        for axis in Axis::ORDER {
            if axis == dof.axis {
                break;
            }
            frame *= Quat::from_axis_angle(axis.unit(), ball.angles.get(axis));
        }
        (frame * dof.axis.unit(), parent.position())
    }

    /// Mean position of all balls.
    pub fn centroid(&self) -> Vec3 {
        let sum: Vec3 = self.ids().map(|id| self.ball(id).position()).sum();
        sum / self.len() as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu_physics::constraints::{AngleRange, SwingLimit};
    use std::f32::consts::{FRAC_PI_2, FRAC_PI_4};

    /// Head at the origin, one leg pointing +X: a coxa that yaws, then a femur that hinges up and down.
    fn one_leg() -> (SpiderMech, BallId, BallId) {
        let mut spider = SpiderMech::new(Vec3::ZERO, Quat::IDENTITY);
        let coxa_rest = Joint::rest_from_forward_up(Vec3::X, Vec3::Z);
        let coxa = spider.attach(spider.head(), Joint::new(coxa_rest, 1.0, SwingLimit::hinge_z(AngleRange::symmetric(FRAC_PI_4))));
        let femur = spider.attach(coxa, Joint::new(Quat::IDENTITY, 2.0, SwingLimit::hinge_x(AngleRange::symmetric(FRAC_PI_2))));
        (spider, coxa, femur)
    }

    #[test]
    fn rest_pose_lies_along_the_bones() {
        let (spider, coxa, femur) = one_leg();
        assert!(spider.ball(coxa).position().abs_diff_eq(Vec3::X, 1e-5));
        assert!(spider.ball(femur).position().abs_diff_eq(Vec3::X * 3.0, 1e-5));
        assert_eq!(spider.dofs().len(), 2);
        assert_eq!(spider.parent(femur), Some(coxa));
    }

    #[test]
    fn angles_are_relative_to_the_parent() {
        let (mut spider, coxa, femur) = one_leg();
        // Yawing the coxa carries the femur with it.
        spider.set_joint_angles(&[FRAC_PI_2, 0.0]);
        assert!(spider.ball(coxa).position().abs_diff_eq(Vec3::Y, 1e-5));
        assert!(spider.ball(femur).position().abs_diff_eq(Vec3::Y * 3.0, 1e-5));
        // Lifting the femur bends it up about its own hinge.
        spider.set_joint_angles(&[0.0, FRAC_PI_2]);
        assert!(spider.ball(femur).position().abs_diff_eq(Vec3::new(1.0, 0.0, 2.0), 1e-5));
    }

    #[test]
    fn head_pose_moves_everything() {
        let (mut spider, _, femur) = one_leg();
        spider.set_head_pose(Vec3::new(0.0, 0.0, 5.0), Quat::from_rotation_z(FRAC_PI_2));
        spider.update_kinematics();
        assert!(spider.ball(femur).position().abs_diff_eq(Vec3::new(0.0, 3.0, 5.0), 1e-4));
    }

    #[test]
    fn dof_axes_follow_earlier_rotations() {
        let (mut spider, coxa, femur) = one_leg();
        spider.set_joint_angles(&[FRAC_PI_2, 0.0]);
        let (coxa_axis, coxa_pivot) = spider.dof_axis(Dof { ball: coxa, axis: Axis::Z });
        assert!(coxa_axis.abs_diff_eq(Vec3::Z, 1e-5) && coxa_pivot == Vec3::ZERO);
        // The femur's hinge axis has yawed with the coxa: it was -Y, now +X.
        let (femur_axis, femur_pivot) = spider.dof_axis(Dof { ball: femur, axis: Axis::X });
        assert!(femur_axis.abs_diff_eq(Vec3::X, 1e-5), "{femur_axis}");
        assert!(femur_pivot.abs_diff_eq(Vec3::Y, 1e-5));
    }
}
