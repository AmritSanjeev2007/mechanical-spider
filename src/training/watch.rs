//! Lets one robot walk from target to target under a trained planner, for the
//! display to show as it happens.
//!
//! The simulation runs in its own thread and sends every control step's pose.
//! It is the training's own environment, so what is seen is what was trained:
//! only the target is moved from here, because in training an arrival ends
//! the episode and here the robot goes on to the next target.

use std::sync::mpsc::{sync_channel, Receiver};
use std::sync::{Arc, Mutex};

use burn::prelude::*;
use glam::{Vec2, Vec3};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

use crate::robot::RobotDesign;
use crate::terrain::{HeightField, Terrain};
use crate::walking::controller::COMMAND_FLOATS;

use super::env_kernel::DONE_NO;
use super::environment::Environment;
use super::evaluate::Decider;
use super::planner::{self, PlannerConfig, PlannerEnvironment, KINDS};
use super::planner_kernel::OBS_TARGET;
use super::ppo::planner_map;

/// Poses the simulation may run ahead of the display: 0.2 s.
pub const AHEAD: usize = 20;
/// Distance that counts as arriving, in m, as in training.
const ARRIVED: f32 = 0.03;
/// Nearest and farthest target the robot picks itself, and how far ahead a held key puts it, in m.
const TARGETS: [f32; 2] = [0.3, 0.7];
const STEER_DISTANCE: f32 = 0.4;
/// Targets stay this far from the terrain's edge, in m.
const MARGIN: f32 = 0.35;

/// The robot after one control step (0.01 s).
#[derive(Debug, Clone)]
pub struct Frame {
    /// Body position (3), orientation (x, y, z, w) and joint angles.
    pub pose: Vec<f32>,
    pub target: Vec3,
    /// What the planner asked the walking controller for.
    pub command: [f32; COMMAND_FLOATS],
    pub arrivals: usize,
    pub falls: usize,
}

pub struct Watch {
    pub frames: Receiver<Frame>,
    /// Where the held keys point, on the ground plane, or `None` to let the robot choose.
    pub steering: Arc<Mutex<Option<Vec2>>>,
    pub terrain: HeightField,
    pub design: RobotDesign,
}

/// Starts the simulation on `terrain`. It ends when the [`Watch`] is dropped.
pub fn start(design: RobotDesign, decider: Decider, terrain: HeightField, seed: u64) -> Watch {
    let (sender, frames) = sync_channel(AHEAD);
    let steering = Arc::new(Mutex::new(None));
    let watch = Watch { frames, steering: steering.clone(), terrain: terrain.clone(), design: design.clone() };
    std::thread::spawn(move || {
        let device = Device::default();
        let grounds = vec![terrain.clone(); KINDS.len()];
        let map = planner_map(&grounds, &design, planner::train_config().scan_spacing, &device);
        // Never arrive and never time out: only a fall puts the robot back.
        let config =
            PlannerConfig { levels: 1, curriculum: false, goal_radius: 0.0, max_steps: 1_000_000_000, push: [0.0, 0.0], ..PlannerConfig::default() };
        let mut environment = PlannerEnvironment::new(design, 1, &grounds, config, seed);
        environment.traced = Some(0);
        let mut rng = StdRng::seed_from_u64(seed);
        let half = 0.5 * terrain.size() - Vec2::splat(MARGIN);
        let (mut arrivals, mut falls) = (0, 0);

        let mut observation = environment.observe();
        let mut target = next_target(&mut rng, at(&observation.scan_poses), half);
        loop {
            let here = at(&observation.scan_poses);
            if let Some(direction) = *steering.lock().unwrap() {
                target = (here + STEER_DISTANCE * direction).clamp(-half, half);
            } else if here.distance(target) < ARRIVED {
                arrivals += 1;
                target = next_target(&mut rng, here, half);
            }
            let (ahead, left, distance) = towards(&observation.scan_poses, target);
            observation.body[OBS_TARGET..][..3].copy_from_slice(&[ahead, left, distance]);

            let action = decider.decide(&observation, &map, &device);
            let result = environment.step(&action);
            let command = planner::command(&action);
            let ground = Vec3::new(target.x, target.y, terrain.height(target.x, target.y));
            for pose in environment.trace.chunks(environment.pose_len()) {
                let frame = Frame { pose: pose.to_vec(), target: ground, command, arrivals, falls };
                if sender.send(frame).is_err() {
                    return; // the display has closed
                }
            }
            environment.trace.clear();
            observation = environment.observe();
            if result.dones[0] != DONE_NO {
                falls += 1;
                target = next_target(&mut rng, at(&observation.scan_poses), half);
            }
        }
    });
    watch
}

fn at(scan_pose: &[f32]) -> Vec2 {
    Vec2::new(scan_pose[0], scan_pose[1])
}

fn next_target(rng: &mut StdRng, here: Vec2, half: Vec2) -> Vec2 {
    loop {
        let angle = rng.random_range(0.0..std::f32::consts::TAU);
        let target = here + rng.random_range(TARGETS[0]..TARGETS[1]) * Vec2::from_angle(angle);
        if target.abs().cmple(half).all() {
            return target;
        }
        // From outside the margin some draws never fit: head back to the middle.
        if !here.abs().cmple(half).all() {
            return here.clamp(-half, half) * 0.5;
        }
    }
}

/// Direction (ahead, left) and distance of `target`, as `decide_kernel` works
/// them out from the scan pose (x, y, z, heading x, y).
fn towards(scan_pose: &[f32], target: Vec2) -> (f32, f32, f32) {
    let to = target - at(scan_pose);
    let (fx, fy) = (scan_pose[3], scan_pose[4]);
    let distance = to.length();
    let inv = 1.0 / distance.max(1e-6);
    ((to.x * fx + to.y * fy) * inv, (to.y * fx - to.x * fy) * inv, distance)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_target_reads_the_same_as_in_training() {
        let grounds = planner::terrains(1, 2.4, 0.01, 1);
        let config = PlannerConfig { levels: 1, ..PlannerConfig::default() };
        let environment = PlannerEnvironment::new(RobotDesign::bundled(), 1, &grounds, config, 9);
        let o = environment.observe();
        let (ahead, left, distance) = towards(&o.scan_poses, Vec2::new(o.targets[0], o.targets[1]));
        for (got, expected) in [ahead, left, distance].iter().zip(&o.body[OBS_TARGET..]) {
            assert!((got - expected).abs() < 1e-4, "{got} {expected}");
        }
    }

    #[test]
    fn targets_stay_on_the_terrain() {
        let mut rng = StdRng::seed_from_u64(1);
        let half = Vec2::splat(0.85);
        let mut here = Vec2::new(1.0, -1.0);
        for _ in 0..200 {
            here = next_target(&mut rng, here, half);
            assert!(here.abs().cmple(half).all(), "{here}");
        }
    }

    /// The plain walking code gets somewhere, and steering moves the target.
    #[test]
    fn the_robot_walks_where_it_is_steered() {
        let terrain = planner::ground_terrain(4, 0, 8, 2.4, 0.01, 1);
        let watch = start(RobotDesign::bundled(), Decider::Plain { ripple: false }, terrain, 2);
        *watch.steering.lock().unwrap() = Some(Vec2::Y);
        let frames: Vec<Frame> = watch.frames.iter().take(400).collect();
        let (first, last) = (&frames[40], &frames[399]);
        assert!(last.pose[1] > first.pose[1] + 0.05, "{} {}", first.pose[1], last.pose[1]);
        assert!(last.target.y > last.pose[1] + 0.2 && last.falls == 0);
    }
}
