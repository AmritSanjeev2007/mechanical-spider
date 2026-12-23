//! Mass properties of the parts the spider is built from.
//!
//! Each part is a rigid body described by its mass and its inertia tensor in
//! its own local frame, about its centre of mass.

use glam::{Mat3, Quat, Vec3};

use super::constants::{HEAD_MASS, HEAD_RADIUS, JOINT_MASS, STICK_DENSITY, STICK_RADIUS};

/// Mass and local inertia tensor of one rigid part.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MassProperties {
    /// Mass, in kg.
    pub mass: f32,
    /// Inertia tensor about the centre of mass, in the part's local frame, in kg·m².
    pub local_inertia: Mat3,
    /// Centre of mass, from the ball the part belongs to, in the bone's frame
    /// (+Y along the bone, towards the ball), in m.
    pub offset: Vec3,
}

impl MassProperties {
    /// A point mass: no rotational inertia.
    pub fn point(mass: f32) -> Self {
        Self { mass, local_inertia: Mat3::ZERO, offset: Vec3::ZERO }
    }

    /// A solid sphere of uniform density: `I = 2/5 m r²` about every axis.
    pub fn sphere(mass: f32, radius: f32) -> Self {
        let i = 2.0 / 5.0 * mass * radius * radius;
        Self { mass, local_inertia: Mat3::from_diagonal(Vec3::splat(i)), offset: Vec3::ZERO }
    }

    /// A solid cylinder (rod) of uniform density along local +Y, ending at its ball.
    ///
    /// * about its own axis (Y): `I = 1/2 m r²`
    /// * about the two axes across it (X and Z): `I = 1/12 m (3 r² + L²)`
    pub fn rod(mass: f32, radius: f32, length: f32) -> Self {
        let along = 0.5 * mass * radius * radius;
        let across = mass * (3.0 * radius * radius + length * length) / 12.0;
        Self { mass, local_inertia: Mat3::from_diagonal(Vec3::new(across, along, across)), offset: Vec3::NEG_Y * 0.5 * length }
    }

    /// The head, from the constants.
    pub fn head() -> Self {
        Self::sphere(HEAD_MASS, HEAD_RADIUS)
    }

    /// A joint ball, from the constants.
    pub fn joint() -> Self {
        Self::point(JOINT_MASS)
    }

    /// A stick of the given length, from the constants. Its mass follows from
    /// its volume: `m = ρ π r² L`.
    pub fn stick(length: f32) -> Self {
        let volume = std::f32::consts::PI * STICK_RADIUS * STICK_RADIUS * length;
        Self::rod(STICK_DENSITY * volume, STICK_RADIUS, length)
    }

    /// Inertia tensor in world axes for a part whose local frame is `orientation`:
    /// `I_world = R I_local Rᵀ`.
    pub fn world_inertia(&self, orientation: Quat) -> Mat3 {
        let rotation = Mat3::from_quat(orientation);
        rotation * self.local_inertia * rotation.transpose()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thin_rod_matches_textbook() {
        // With r -> 0 the cross inertia is the classic m L² / 12.
        let rod = MassProperties::rod(3.0, 0.0, 2.0);
        assert!((rod.local_inertia.x_axis.x - 1.0).abs() < 1e-6);
        assert_eq!(rod.local_inertia.y_axis.y, 0.0);
    }

    #[test]
    fn stick_mass_follows_density() {
        let stick = MassProperties::stick(1.0);
        let expected = STICK_DENSITY * std::f32::consts::PI * STICK_RADIUS * STICK_RADIUS;
        assert!((stick.mass - expected).abs() < 1e-4);
    }

    #[test]
    fn world_inertia_rotates_the_axes() {
        // A rod along local Y, turned to lie along world X, is easy to spin about X.
        let rod = MassProperties::rod(1.0, 0.1, 1.0);
        let world = rod.world_inertia(Quat::from_rotation_z(-std::f32::consts::FRAC_PI_2));
        assert!((world.x_axis.x - rod.local_inertia.y_axis.y).abs() < 1e-5);
    }
}
