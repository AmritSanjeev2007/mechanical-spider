//! A ball: one joint of the body, stored as a transform relative to its parent.

use glam::{Quat, Vec3};

use super::body::MassProperties;
use super::constraints::{AngleRange, SwingLimit, TwistLimit};

/// One of the three rotation axes a joint can turn about, in the bone's frame.
///
/// They are applied in the order [`Axis::ORDER`]: first X, then Z, then Y.
/// X and Z bend the bone (swing); Y rolls it about itself (twist).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Axis {
    X,
    Z,
    Y,
}

impl Axis {
    /// The order the joint rotations are applied in.
    pub const ORDER: [Axis; 3] = [Axis::X, Axis::Z, Axis::Y];

    pub fn unit(self) -> Vec3 {
        match self {
            Axis::X => Vec3::X,
            Axis::Y => Vec3::Y,
            Axis::Z => Vec3::Z,
        }
    }
}

/// The current angles of a joint, one per [`Axis`], in radians.
/// Axes the joint does not allow stay at zero.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct JointAngles {
    pub x: f32,
    pub z: f32,
    pub y: f32,
}

impl JointAngles {
    pub fn get(&self, axis: Axis) -> f32 {
        match axis {
            Axis::X => self.x,
            Axis::Z => self.z,
            Axis::Y => self.y,
        }
    }

    pub fn set(&mut self, axis: Axis, angle: f32) {
        match axis {
            Axis::X => self.x = angle,
            Axis::Z => self.z = angle,
            Axis::Y => self.y = angle,
        }
    }

    /// The joint's rotation: X, then Z, then Y, each about the frame left by the previous one.
    pub fn rotation(&self) -> Quat {
        Axis::ORDER
            .iter()
            .fold(Quat::IDENTITY, |rotation, &axis| rotation * Quat::from_axis_angle(axis.unit(), self.get(axis)))
    }
}

/// The fixed description of the bone from a ball's parent to the ball.
///
/// The bone's frame is `parent frame * rest * angles.rotation()`; its local +Y
/// points along the bone, and the ball sits `length` along it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Joint {
    /// Rest orientation of this bone relative to its parent's frame.
    pub rest: Quat,
    /// Bone length (parent to ball), in m.
    pub length: f32,
    /// Allowed bend about local X and local Z.
    pub swing: SwingLimit,
    /// Allowed roll about the bone.
    pub twist: TwistLimit,
}

impl Joint {
    /// A bone of `length` whose rest frame is `rest` (relative to the parent's
    /// frame), bending within `swing` and with no twist.
    pub fn new(rest: Quat, length: f32, swing: SwingLimit) -> Self {
        Self { rest, length, swing, twist: TwistLimit::LOCKED }
    }

    /// The joint of the root ball: no bone at all.
    pub fn root() -> Self {
        Self::new(Quat::IDENTITY, 0.0, SwingLimit::LOCKED)
    }

    /// The range allowed about one axis.
    pub fn range(&self, axis: Axis) -> AngleRange {
        match axis {
            Axis::X => self.swing.x,
            Axis::Z => self.swing.z,
            Axis::Y => self.twist.0,
        }
    }

    /// Whether the joint can turn about `axis` at all. A locked axis is not a
    /// degree of freedom.
    pub fn allows(&self, axis: Axis) -> bool {
        self.range(axis) != AngleRange::LOCKED
    }

    /// The axes this joint can turn about, in application order.
    pub fn free_axes(&self) -> impl Iterator<Item = Axis> + '_ {
        Axis::ORDER.into_iter().filter(|&axis| self.allows(axis))
    }

    /// Rest frame from a rest direction and a reference up vector, both in the
    /// parent's frame. `up` is made perpendicular to `forward`; it becomes the
    /// bone's local Z. Falls back to any perpendicular if they are parallel.
    pub fn rest_from_forward_up(forward: Vec3, up: Vec3) -> Quat {
        let y = forward.normalize();
        let mut z = up - y * up.dot(y);
        if z.length_squared() < 1e-8 {
            z = y.any_orthonormal_vector();
        }
        let z = z.normalize();
        let x = y.cross(z);
        Quat::from_mat3(&glam::Mat3::from_cols(x, y, z))
    }
}

/// One joint of the body, stored as a node of the spider's ball tree.
///
/// A ball is described *relative to its parent*: its [`Joint`] says where the
/// bone sits at rest and how it may move, and `angles` says how far it has
/// moved. Its world frame and position are derived from those by
/// [`SpiderMech::update_kinematics`](super::SpiderMech::update_kinematics)
/// and cached here for reading.
#[derive(Debug, Clone, PartialEq)]
pub struct Ball {
    pub joint: Joint,
    pub angles: JointAngles,
    /// Mass of the ball itself (a point mass at its position).
    pub ball_mass: MassProperties,
    /// Mass of the stick from the parent to this ball (none on the root).
    pub stick_mass: Option<MassProperties>,
    /// Radius of the ball for ground contact, if it is not the size the
    /// constants give its kind of ball.
    pub radius: Option<f32>,
    /// Whether the bone to this ball touches the ground and other legs.
    pub collides: bool,
    frame: Quat,
    position: Vec3,
}

impl Ball {
    pub(super) fn new(joint: Joint, ball_mass: MassProperties, stick_mass: Option<MassProperties>) -> Self {
        Self {
            joint,
            angles: JointAngles::default(),
            ball_mass,
            stick_mass,
            radius: None,
            collides: false,
            frame: Quat::IDENTITY,
            position: Vec3::ZERO,
        }
    }

    /// World-space position (as of the last kinematics update).
    pub fn position(&self) -> Vec3 {
        self.position
    }

    /// World frame of the bone ending at this ball: local +Y along the bone.
    pub fn frame(&self) -> Quat {
        self.frame
    }

    pub(super) fn set_world(&mut self, frame: Quat, position: Vec3) {
        self.frame = frame;
        self.position = position;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::FRAC_PI_2;

    #[test]
    fn rotations_apply_x_then_z() {
        let angles = JointAngles { x: FRAC_PI_2, z: FRAC_PI_2, y: 0.0 };
        // X first takes the bone (Y) to Z; then Z about the turned frame sends it to -X.
        let along = angles.rotation() * Vec3::Y;
        assert!(along.abs_diff_eq(-Vec3::X, 1e-5), "{along}");
    }

    #[test]
    fn hinge_has_one_free_axis() {
        let hinge = Joint::new(Quat::IDENTITY, 1.0, SwingLimit::hinge_x(AngleRange::symmetric(1.0)));
        assert_eq!(hinge.free_axes().collect::<Vec<_>>(), vec![Axis::X]);
        assert_eq!(Joint::root().free_axes().count(), 0);
    }
}
