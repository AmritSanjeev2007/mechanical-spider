//! The spider's shape, flattened into fixed arrays the GPU kernel can read.
//!
//! On the CPU a [`SpiderMech`] is a tree of balls. The kernel cannot walk a
//! tree of pointers, but it does not need to: the shape never changes, so the
//! bodies are numbered once, parents before children, and every body stores
//! its parent's number. One [`Topology`] is shared by every environment.
//!
//! # Layout
//!
//! Two buffers, `floats` and `ints`. With `B` bodies and `D` degrees of
//! freedom:
//!
//! | buffer   | range                     | per entry                                                     |
//! |----------|---------------------------|---------------------------------------------------------------|
//! | `floats` | `0 .. B * BODY_FLOATS`    | rest rotation (x, y, z, w), bone length, two mass parts (the ball, then the stick), ground contact radius |
//! | `floats` | then `D * DOF_FLOATS`     | lower and upper angle limit                                   |
//! | `ints`   | `0 .. B * BODY_INTS`      | parent body, first degree of freedom, number of them, whether its bone collides |
//! | `ints`   | then `D`                  | axis of the degree of freedom: 0 = X, 1 = Y, 2 = Z            |
//!
//! A mass part is a mass, an inertia diagonal (3) and the centre of mass from
//! the ball, in the bone's frame (3).
//!
//! Body 0 is the head. Inertias are stored as diagonals because every mass in
//! the spider (sphere, point, rod along its local Y) is diagonal in its own
//! frame.

use std::collections::HashMap;

use glam::Mat3;

use crate::gpu_physics::{Axis, BallId, MassProperties, SpiderMech};

/// Floats per body in [`Topology::floats`].
pub const BODY_FLOATS: usize = 20;
/// Where a body's two mass parts start among its floats.
pub const BODY_PARTS: usize = 5;
/// Floats per mass part: mass, inertia diagonal (3), centre of mass (3).
pub const PART_FLOATS: usize = 7;
/// Where a body's ground contact radius ([`SpiderMech::contact_radius`]) sits among its floats.
pub const BODY_RADIUS: usize = BODY_PARTS + 2 * PART_FLOATS;
/// Floats per degree of freedom, after the bodies.
pub const DOF_FLOATS: usize = 2;
/// Ints per body in [`Topology::ints`].
pub const BODY_INTS: usize = 4;
/// Where the flag for a bone that touches things sits among a body's ints.
pub const BODY_COLLIDES: usize = 3;

/// The spider's shape as flat arrays. See the module docs for the layout.
#[derive(Debug, Clone)]
pub struct Topology {
    /// Number of bodies (balls), the head first.
    pub bodies: usize,
    /// Number of joint degrees of freedom, in [`SpiderMech::dofs`] order.
    pub dofs: usize,
    pub floats: Vec<f32>,
    pub ints: Vec<u32>,
    /// The ball each body number stands for.
    pub balls: Vec<BallId>,
}

impl Topology {
    /// Flattens `spider`. Its pose does not matter, only its shape.
    pub fn new(spider: &SpiderMech) -> Self {
        let balls: Vec<BallId> = spider.ids().collect();
        let number: HashMap<BallId, usize> = balls.iter().enumerate().map(|(i, &id)| (id, i)).collect();
        let dofs = spider.dofs();

        let mut floats = Vec::with_capacity(balls.len() * BODY_FLOATS + dofs.len() * DOF_FLOATS);
        let mut ints = Vec::with_capacity(balls.len() * BODY_INTS + dofs.len());

        for (index, &id) in balls.iter().enumerate() {
            let ball = spider.ball(id);
            let parent = spider.parent(id).map(|p| number[&p]);
            assert!(parent.is_none_or(|p| p < index), "parents come before children");

            let stick = ball.stick_mass.unwrap_or(MassProperties::point(0.0));
            floats.extend(ball.joint.rest.to_array());
            floats.push(ball.joint.length);
            for part in [ball.ball_mass, stick] {
                floats.push(part.mass);
                floats.extend(diagonal(&part.local_inertia));
                floats.extend(part.offset.to_array());
            }
            floats.push(spider.contact_radius(id));

            // This body's degrees of freedom must be consecutive in the dof list.
            let own: Vec<usize> = dofs.iter().enumerate().filter(|(_, d)| d.ball == id).map(|(i, _)| i).collect();
            let first = own.first().copied().unwrap_or(0);
            assert!(own.iter().enumerate().all(|(k, &i)| i == first + k), "a ball's degrees of freedom are consecutive");
            ints.extend([parent.unwrap_or(0) as u32, first as u32, own.len() as u32, ball.collides as u32]);
        }

        for dof in dofs {
            let range = spider.ball(dof.ball).joint.range(dof.axis);
            floats.extend([range.min, range.max]);
        }
        for dof in dofs {
            ints.push(match dof.axis {
                Axis::X => 0,
                Axis::Y => 1,
                Axis::Z => 2,
            });
        }

        Self { bodies: balls.len(), dofs: dofs.len(), floats, ints, balls }
    }

    /// Length of a generalized velocity: 6 for the head plus one per joint.
    pub fn velocity_len(&self) -> usize {
        6 + self.dofs
    }

    /// Length of a pose `q`: head position (3), orientation (4), joint angles.
    pub fn pose_len(&self) -> usize {
        7 + self.dofs
    }
}

fn diagonal(m: &Mat3) -> [f32; 3] {
    let off = m.x_axis.y.abs() + m.x_axis.z.abs() + m.y_axis.x.abs() + m.y_axis.z.abs() + m.z_axis.x.abs() + m.z_axis.y.abs();
    assert!(off < 1e-9, "the GPU solver expects inertias diagonal in their own frame");
    [m.x_axis.x, m.y_axis.y, m.z_axis.z]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn demo_spider_flattens() {
        let spider = SpiderMech::demo();
        let topology = Topology::new(&spider);
        assert_eq!(topology.bodies, 25);
        assert_eq!(topology.dofs, 24);
        assert_eq!(topology.floats.len(), 25 * BODY_FLOATS + 24 * DOF_FLOATS);
        assert_eq!(topology.ints.len(), 25 * BODY_INTS + 24);
        // Contact radii: the head, then a coxa, femur and tibia (a foot) per leg.
        let radius = |body: usize| topology.floats[body * BODY_FLOATS + BODY_RADIUS];
        assert_eq!(radius(0), crate::gpu_physics::constants::HEAD_RADIUS);
        assert_eq!(radius(1), crate::gpu_physics::constants::JOINT_RADIUS);
        assert_eq!(radius(3), crate::gpu_physics::constants::FOOT_RADIUS);
        // Every leg body has one degree of freedom; the head has none.
        assert_eq!(topology.ints[2], 0);
        for body in 1..25 {
            assert_eq!(topology.ints[body * BODY_INTS + 2], 1);
            assert!((topology.ints[body * BODY_INTS] as usize) < body);
        }
    }
}
