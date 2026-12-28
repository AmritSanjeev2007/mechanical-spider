//! The real robot: reads the design file and builds the simulated spider
//! from it.
//!
//! The numbers live in `Design/spider_design_params_v4.json`, which the
//! design's MATLAB model writes: the half-size robot, 0.71 kg on 24 SCS0009
//! servos. [`RobotDesign::load`] reads
//! the one in the `Design` folder next to this repository if it is there, so
//! a new design version needs no code change, and otherwise the copy bundled
//! in `assets/`.
//!
//! The body frame is the design's: **x forward, y left, z up**, with its
//! origin at the centre of the hip plane (the plane of the femur axes).
//!
//! In the ball tree, every leg is four balls: a *hip* at the yaw axis, held
//! to the head by a massless bone that cannot turn, then the femur axis, the
//! knee and the foot. So the joints are coxa yaw, femur and knee, with the
//! design's zeros and signs.

use std::path::Path;

use glam::{Mat3, Quat, Vec3};
use serde::Deserialize;

use crate::gpu_physics::spider_mech::Bone;
use crate::gpu_physics::{AngleRange, BallId, Joint, MassProperties, PhysicsParams, ServoModel, SpiderMech, SwingLimit};

/// Number of legs, in the design's order: L1–L4, then R1–R4, front to back.
pub const LEGS: usize = 8;

/// The copy of the design file kept in this repository.
const BUNDLED: &str = include_str!("../assets/spider_design_params.json");
/// Where the design's own file is, from the crate's folder.
const DESIGN_FILE: &str = "../Design/spider_design_params_v4.json";

/// The parts of the design file the simulation uses.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct RobotDesign {
    pub status: String,
    pub legs: Legs,
    pub joints: Joints,
    pub mass: Mass,
    pub actuator: Actuator,
    pub stance: Stance,
    pub foot: Foot,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Legs {
    pub coxa_length: f32,
    pub femur_length: f32,
    pub tibia_length: f32,
    pub hips: Vec<Hip>,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Hip {
    pub name: String,
    pub yaw_axis_position: [f32; 3],
    pub rest_yaw: f32,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Joints {
    pub limits_rad: Limits,
    pub nominal_stance_q: [f32; 3],
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Limits {
    pub coxa: [f32; 2],
    pub femur: [f32; 2],
    pub knee: [f32; 2],
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Mass {
    pub total: f32,
    pub body_incl_coxa_servos_battery_electronics: f32,
    pub body_com: [f32; 3],
    pub body_inertia_about_com: [[f32; 3]; 3],
    pub links: Links,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Links {
    pub coxa: Link,
    pub femur: Link,
    pub tibia: Link,
}

/// One leg link with the servo it carries. Link axes: x along the link.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Link {
    pub mass: f32,
    pub com_along_link: f32,
    pub inertia_about_com_link_axes: [[f32; 3]; 3],
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Actuator {
    #[serde(rename = "stall_torque_at_6V")]
    pub stall_torque: f32,
    #[serde(rename = "rated_torque_at_6V")]
    pub rated_torque: f32,
    #[serde(rename = "no_load_speed_at_6V")]
    pub no_load_speed: f32,
    pub design_voltage_for_checks: f32,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Stance {
    pub hip_plane_height_above_foot_centre: f32,
    pub foot_radial_distance_from_yaw_axis: f32,
    pub ground_clearance_under_body: f32,
    pub height_range_tested: [f32; 2],
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Foot {
    pub radius: f32,
    pub friction_assumed_min: f32,
}

impl RobotDesign {
    /// The design folder's file if it exists, else the bundled copy.
    pub fn load() -> Result<Self, String> {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(DESIGN_FILE);
        match std::fs::read_to_string(&path) {
            Ok(text) => Self::parse(&text).map_err(|e| format!("{}: {e}", path.display())),
            Err(_) => Ok(Self::bundled()),
        }
    }

    /// The copy in this repository.
    pub fn bundled() -> Self {
        Self::parse(BUNDLED).expect("the bundled design file is valid")
    }

    pub fn parse(text: &str) -> Result<Self, String> {
        let design: Self = serde_json::from_str(text).map_err(|e| e.to_string())?;
        if design.legs.hips.len() != LEGS {
            return Err(format!("{} legs, but the simulation needs {LEGS}", design.legs.hips.len()));
        }
        Ok(design)
    }

    /// The servo in every joint, on a supply of `voltage`.
    pub fn servo(&self, voltage: f32) -> ServoModel {
        let a = &self.actuator;
        ServoModel::scs0009(a.stall_torque, a.no_load_speed, a.rated_torque, voltage)
    }

    /// Radius of the sphere standing in for the body around its centre and
    /// each hip: how far the body reaches below the hip plane.
    pub fn body_radius(&self) -> f32 {
        let above_ground = self.stance.hip_plane_height_above_foot_centre + self.foot.radius;
        above_ground - self.stance.ground_clearance_under_body
    }

    /// The simulated robot in its nominal stance, its feet touching `z = 0`.
    pub fn spider(&self) -> SpiderMech {
        let m = &self.mass;
        let height = self.stance.hip_plane_height_above_foot_centre + self.foot.radius;
        let i = &m.body_inertia_about_com;
        // The products of inertia are under 5 % of the moments: left out.
        let body = MassProperties {
            mass: m.body_incl_coxa_servos_battery_electronics,
            local_inertia: Mat3::from_diagonal(Vec3::new(i[0][0], i[1][1], i[2][2])),
            offset: Vec3::from_array(m.body_com),
        };
        let mut spider =
            SpiderMech::with_body(Vec3::Z * height, Quat::IDENTITY, body, self.body_radius(), PhysicsParams::robot());

        let limits = &self.joints.limits_rad;
        let range = |r: [f32; 2]| AngleRange::new(r[0], r[1]);
        let head = spider.head();
        let massless = Bone { ball: MassProperties::point(0.0), stick: MassProperties::point(0.0), radius: self.body_radius(), collides: false };
        for hip in &self.legs.hips {
            let position = Vec3::from_array(hip.yaw_axis_position);
            let hip_rest = Joint::rest_from_forward_up(position, Vec3::Z);
            let hip_ball = spider.attach_bone(head, Joint::new(hip_rest, position.length(), SwingLimit::LOCKED), massless);
            // The hip bone never turns, so the leg's rest direction is undone by its fixed frame.
            let out = Vec3::new(hip.rest_yaw.cos(), hip.rest_yaw.sin(), 0.0);
            let coxa_rest = hip_rest.inverse() * Joint::rest_from_forward_up(out, Vec3::Z);

            let coxa = Joint::new(coxa_rest, self.legs.coxa_length, SwingLimit::hinge_z(range(limits.coxa)));
            let femur = Joint::new(Quat::IDENTITY, self.legs.femur_length, SwingLimit::hinge_x(range(limits.femur)));
            let tibia = Joint::new(Quat::IDENTITY, self.legs.tibia_length, SwingLimit::hinge_x(range(limits.knee)));
            // The joints' own housings are about 2 cm across.
            let coxa = spider.attach_bone(hip_ball, coxa, link(&m.links.coxa, self.legs.coxa_length, 0.010, false));
            let femur = spider.attach_bone(coxa, femur, link(&m.links.femur, self.legs.femur_length, 0.010, true));
            spider.attach_bone(femur, tibia, link(&m.links.tibia, self.legs.tibia_length, self.foot.radius, true));
        }
        spider.set_joint_angles(&self.nominal_angles());
        spider
    }

    /// The nominal stance's 24 joint angles.
    pub fn nominal_angles(&self) -> Vec<f32> {
        self.joints.nominal_stance_q.repeat(LEGS)
    }

    /// The foot balls of a spider made by [`spider`](Self::spider), in leg order.
    pub fn feet(spider: &SpiderMech) -> Vec<BallId> {
        spider.ids().filter(|&id| spider.children(id).next().is_none()).collect()
    }
}

/// A leg link as a bone: all its mass in the "stick", at its own centre of mass.
fn link(link: &Link, length: f32, radius: f32, collides: bool) -> Bone {
    let i = &link.inertia_about_com_link_axes;
    Bone {
        ball: MassProperties::point(0.0),
        stick: MassProperties {
            mass: link.mass,
            // Link x is the bone's y; the other two are across it.
            local_inertia: Mat3::from_diagonal(Vec3::new(i[1][1], i[0][0], i[2][2])),
            // Measured from the ball at the bone's far end.
            offset: Vec3::Y * (link.com_along_link - length),
        },
        radius,
        collides,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_bundled_design_is_the_design_folders() {
        // Only where the Design folder is checked out next to this repository.
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(DESIGN_FILE);
        if let Ok(text) = std::fs::read_to_string(path) {
            assert_eq!(RobotDesign::parse(&text).unwrap(), RobotDesign::bundled(), "copy the new design file to assets/");
        }
    }

    #[test]
    fn the_spider_stands_on_its_feet_at_the_designs_positions() {
        let design = RobotDesign::bundled();
        let spider = design.spider();
        assert_eq!(spider.dofs().len(), 24);
        let feet = RobotDesign::feet(&spider);
        assert_eq!(feet.len(), LEGS);
        for (hip, foot) in design.legs.hips.iter().zip(feet) {
            let reach = design.stance.foot_radial_distance_from_yaw_axis;
            let expected = Vec3::from_array(hip.yaw_axis_position)
                + Vec3::new(reach * hip.rest_yaw.cos(), reach * hip.rest_yaw.sin(), 0.0);
            let p = spider.ball(foot).position();
            assert!((p.x - expected.x).abs() < 1e-4 && (p.y - expected.y).abs() < 1e-4, "{}: {p} not {expected}", hip.name);
            assert!((p.z - design.foot.radius).abs() < 1e-4, "{}: the foot is at {} m", hip.name, p.z);
        }
    }

    #[test]
    fn the_masses_add_up_to_the_designs() {
        let design = RobotDesign::bundled();
        let spider = design.spider();
        let total: f32 = spider.ids().map(|id| spider.ball(id)).map(|b| b.ball_mass.mass + b.stick_mass.map_or(0.0, |s| s.mass)).sum();
        assert!((total - design.mass.total).abs() < 1e-4, "{total} kg, not {}", design.mass.total);
    }

    #[test]
    fn positive_yaw_turns_every_leg_counter_clockwise() {
        let design = RobotDesign::bundled();
        let mut spider = design.spider();
        let feet = RobotDesign::feet(&spider);
        let before: Vec<Vec3> = feet.iter().map(|&f| spider.ball(f).position()).collect();
        let angles: Vec<f32> = [0.1, 0.0, 0.0].iter().zip(design.joints.nominal_stance_q).map(|(a, b)| a + b).collect();
        spider.set_joint_angles(&angles.repeat(LEGS));
        for ((&foot, before), hip) in feet.iter().zip(before).zip(&design.legs.hips) {
            let pivot = Vec3::from_array(hip.yaw_axis_position);
            let turn = (before - pivot).cross(spider.ball(foot).position() - pivot).z;
            assert!(turn > 0.0, "{} turned the wrong way", hip.name);
        }
    }
}
