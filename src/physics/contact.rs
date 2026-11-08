//! Ground contact: a spring-damper model of a frictional surface.
//!
//! Each ball below the [`Terrain`] gets a contact force (see `fbd.typ`,
//! "Contact forces from a ground model"). With `n` the terrain's upward
//! normal under the ball:
//!
//! * **Normal:** `c_n = max(0, k d + b ḋ)`, with `d` the depth below the
//!   surface measured along `n`, and `ḋ` the speed it is sinking at. The
//!   `max` keeps the ground from pulling a ball down.
//! * **Tangential:** a spring to an *anchor*, the point where the ball touched
//!   down: `c_t = -k_t s - b_t ṡ`, with `s` the slide from the anchor and `ṡ`
//!   the velocity, both in the surface's tangent plane, capped at
//!   `|c_t| <= μ c_n`. Inside the cap the ball sticks; at the cap it slips and
//!   the anchor slides along with it.
//!
//! Every contact force is a function of the current state, which is what
//! removes the static indeterminacy of a spider standing on several feet.

use std::collections::HashMap;

use glam::Vec3;

use super::constants::{CONTACT_DAMPING, CONTACT_STIFFNESS, FRICTION_DAMPING, FRICTION_STIFFNESS};
use super::spider_mech::BallId;
use crate::terrain::Terrain;

/// The contact state: where each touching ball first touched down.
#[derive(Debug, Clone, Default)]
pub struct Ground {
    anchors: HashMap<BallId, Vec3>,
}

impl Ground {
    pub fn new() -> Self {
        Self::default()
    }

    /// Whether `ball` is currently touching the ground.
    pub fn is_touching(&self, ball: BallId) -> bool {
        self.anchors.contains_key(&ball)
    }

    /// The contact force on `ball`, given its world position and velocity,
    /// the surface, and the friction coefficient `friction` (μ).
    /// Updates the ball's anchor (touch-down, slip or lift-off).
    pub fn contact_force(
        &mut self,
        ball: BallId,
        position: Vec3,
        velocity: Vec3,
        terrain: &dyn Terrain,
        friction: f32,
    ) -> Vec3 {
        // The surface point straight below (or above) the ball, and its normal.
        let surface_height = terrain.height(position.x, position.y);
        let surface_point = Vec3::new(position.x, position.y, surface_height);
        let normal = terrain.normal(position.x, position.y);

        // Depth below the surface along the normal (exact for a plane).
        let depth = (surface_point - position).dot(normal);
        if depth <= 0.0 {
            self.anchors.remove(&ball);
            return Vec3::ZERO;
        }

        // Normal: a spring-damper pushing the ball back out.
        let sinking_speed = -velocity.dot(normal);
        let push = (CONTACT_STIFFNESS * depth + CONTACT_DAMPING * sinking_speed).max(0.0);

        // Tangential: a spring-damper back towards the touch-down point,
        // keeping only the parts that lie along the surface.
        let along_surface = |v: Vec3| v - v.dot(normal) * normal;
        let anchor = *self.anchors.entry(ball).or_insert(surface_point);
        let slide = along_surface(surface_point - anchor);
        let slide_speed = along_surface(velocity);
        let mut grip = -FRICTION_STIFFNESS * slide - FRICTION_DAMPING * slide_speed;

        // Coulomb's limit: past it the ball slips, and the anchor follows so
        // the spring alone gives exactly the limiting force.
        let limit = friction * push;
        if grip.length() > limit {
            grip = grip.normalize_or_zero() * limit;
            self.anchors.insert(ball, surface_point + grip / FRICTION_STIFFNESS);
        }

        grip + normal * push
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::physics::constants::FRICTION_COEFFICIENT;
    use crate::terrain::{FlatGround, Slope};
    use glam::Vec2;
    use indextree::Arena;

    const FLAT: FlatGround = FlatGround { height: 0.0 };
    const MU: f32 = FRICTION_COEFFICIENT;

    fn some_ball() -> BallId {
        Arena::new().new_node(())
    }

    #[test]
    fn no_force_above_the_ground() {
        let mut ground = Ground::new();
        let ball = some_ball();
        assert_eq!(ground.contact_force(ball, Vec3::new(0.0, 0.0, 0.1), Vec3::ZERO, &FLAT, MU), Vec3::ZERO);
        assert!(!ground.is_touching(ball));
    }

    #[test]
    fn pushes_out_and_damps_sinking() {
        let mut ground = Ground::new();
        let ball = some_ball();
        let resting = ground.contact_force(ball, Vec3::new(0.0, 0.0, -0.01), Vec3::ZERO, &FLAT, MU);
        assert!((resting.z - CONTACT_STIFFNESS * 0.01).abs() < 1e-3);
        let sinking = ground.contact_force(ball, Vec3::new(0.0, 0.0, -0.01), Vec3::new(0.0, 0.0, -1.0), &FLAT, MU);
        assert!(sinking.z > resting.z);
        assert!(ground.is_touching(ball));
    }

    #[test]
    fn sticks_then_slips() {
        let mut ground = Ground::new();
        let ball = some_ball();
        ground.contact_force(ball, Vec3::new(0.0, 0.0, -0.01), Vec3::ZERO, &FLAT, MU);
        // A small slide is resisted by the anchor spring.
        let small = ground.contact_force(ball, Vec3::new(0.001, 0.0, -0.01), Vec3::ZERO, &FLAT, MU);
        assert!(small.x < 0.0 && small.x.abs() < MU * small.z);
        // A large slide hits Coulomb's limit.
        let large = ground.contact_force(ball, Vec3::new(1.0, 0.0, -0.01), Vec3::ZERO, &FLAT, MU);
        assert!((large.x.abs() - MU * large.z).abs() < 1e-2);
    }

    #[test]
    fn slope_pushes_along_its_normal() {
        let slope = Slope { height: 0.0, uphill: Vec2::X, angle: 0.3 };
        let normal = slope.normal(0.0, 0.0);
        let mut ground = Ground::new();
        let ball = some_ball();
        // Just inside the slope, at rest: the force is the normal push only.
        let force = ground.contact_force(ball, -0.01 * normal, Vec3::ZERO, &slope, MU);
        assert!(force.normalize().abs_diff_eq(normal, 1e-3), "{force}");
        assert!((force.length() - CONTACT_STIFFNESS * 0.01).abs() < 1.0);
    }

    #[test]
    fn friction_scales_the_slip_limit() {
        let mut ground = Ground::new();
        let ball = some_ball();
        ground.contact_force(ball, Vec3::new(0.0, 0.0, -0.01), Vec3::ZERO, &FLAT, 0.2);
        let slipping = ground.contact_force(ball, Vec3::new(1.0, 0.0, -0.01), Vec3::ZERO, &FLAT, 0.2);
        assert!((slipping.x.abs() - 0.2 * slipping.z).abs() < 1e-2);
    }
}
