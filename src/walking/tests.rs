//! The plan's checks of the controller before any training
//! (`network/planner-training.typ` §4).

use glam::{Quat, Vec2, Vec3};

use crate::gpu_physics::kernel::v3;
use crate::robot::RobotDesign;
use crate::terrain::{Generator, Grid, Terrain};

use super::trials::{passing, run, too_fast, LOW_BATTERY};
use super::*;

fn config() -> WalkConfig {
    WalkConfig::new(RobotDesign::bundled())
}

fn flat() -> crate::terrain::HeightField {
    Generator::Slope { uphill: Vec2::X, angle: 0.0 }.generate(&Grid::new(Vec2::splat(6.0), 0.1))
}

#[test]
fn inverse_kinematics_round_trips() {
    let c = config().to_array();
    let mut checked = 0;
    for i in 0..4000 {
        // A spread of joint angles inside the limits, knee up and foot below the hip.
        let pick = |k: u32, low: f32, high: f32| low + (high - low) * ((i as f32 * [0.618_034, 0.754_878, 0.569_84][k as usize]) % 1.0);
        let q = [pick(0, -0.6, 0.6), pick(1, -0.7, 1.4), pick(2, -2.3, -0.1)];
        let p = leg_forward(&c, q[0], q[1], q[2]);
        let out = Vec2::new(p.x, p.y).length();
        if out < 0.055 || p.x < 0.0 || p.x * q[0].cos() + p.y * q[0].sin() < 0.0 {
            continue; // folded back over the hip, where the yaw is ambiguous
        }
        let back = leg_inverse(&c, &p);
        let again = leg_forward(&c, back.x, back.y, back.z);
        let error = Vec3::new(again.x - p.x, again.y - p.y, again.z - p.z).length();
        assert!(error < 1e-4, "{q:?}: {error} m");
        checked += 1;
    }
    assert!(checked > 1000);
}

#[test]
fn out_of_reach_points_give_a_straight_leg() {
    let c = config().to_array();
    let q = leg_inverse(&c, &v3(0.5, 0.1, -0.1));
    assert!(q.z.abs() < 0.03 && [q.x, q.y, q.z].iter().all(|a| a.is_finite()));
}

#[test]
fn kinematics_agree_with_the_simulated_robot() {
    let design = RobotDesign::bundled();
    let c = config().to_array();
    let robot = design.spider();
    let head = robot.head_position();
    let feet: Vec<Vec3> = RobotDesign::feet(&robot).iter().map(|&id| robot.ball(id).position() - head).collect();
    let q = design.nominal_angles();
    for leg in 0..LEGS {
        let p = from_hip(&c, leg, &leg_forward(&c, q[3 * leg], q[3 * leg + 1], q[3 * leg + 2]));
        assert!(feet[leg].distance(Vec3::new(p.x, p.y, p.z)) < 1e-4, "leg {leg}: {} {} {} {}", feet[leg], p.x, p.y, p.z);
    }
}

/// The same cases the MATLAB model passed, in the full physics.
#[test]
fn the_design_cases_walk() {
    let design = RobotDesign::bundled();
    let config = config();
    let results = run(&config, &passing(), LOW_BATTERY);
    println!("{}", super::trials::table(&results));
    let servo = design.servo(LOW_BATTERY);
    for r in &results {
        assert!(!r.fell, "{} fell", r.name);
        assert!(r.speed_error() < 0.2, "{}: {:?} rad/s {}", r.name, r.velocity, r.yaw_rate);
        assert!(r.rms_torque < servo.rated(), "{} overheats: {} N m", r.name, r.rms_torque);
        assert!(r.over_80 < 0.05, "{} is short of servo speed {} of the time", r.name, r.over_80);
        assert!(r.leg_gap > 2.0 * design.spider().physics.leg_radius, "{}: legs {} m apart", r.name, r.leg_gap);
    }
    // Forwards at a walk, every servo keeps the 20 % reserve the design asks for
    // (it is right at it). The faster cases do not: the design's own check left
    // out the inertia of the servos' rotors.
    assert!(results[1].line_use <= 0.82, "{}", results[1].line_use);
}

/// 0.12 m/s with full steps must be too much for the servos; otherwise the servo model is too optimistic.
#[test]
fn faster_than_the_design_is_too_fast() {
    let (config, trial) = too_fast(&RobotDesign::bundled());
    let r = &run(&config, &[trial], LOW_BATTERY)[0];
    println!("{}", super::trials::table(std::slice::from_ref(r)));
    assert!(r.line_use > 0.99 && r.over_80 > 0.1, "{} {}", r.line_use, r.over_80);
}

#[test]
fn stops_and_stands_again() {
    let mut simulation = WalkSimulation::new(config(), 1, &[flat()], 12.0);
    for step in 0..700 {
        simulation.step(&[if step < 300 { WalkCommand::walk(0.08, 0.0, 0.0) } else { WalkCommand::default() }]);
    }
    simulation.solver.download();
    let before = simulation.solver.pose(0).0;
    for _ in 0..100 {
        simulation.step(&[WalkCommand::default()]);
    }
    simulation.solver.download();
    let after = simulation.solver.pose(0).0;
    assert!(before.x > 0.12, "it walked: {before}");
    assert!(before.distance(after) < 0.001, "it stands still: {before} -> {after}");
    assert!((0..LEGS).all(|leg| simulation.foot_down(0, leg)), "on all feet");
}

/// Feet land wherever the gait puts them, so higher stairs (20 mm) catch a
/// shin sooner or later: choosing footholds beside the edges is the planner's job.
#[test]
fn walks_over_bumps_and_low_stairs() {
    let grid = Grid::new(Vec2::splat(6.0), 0.02);
    let terrains = [
        Generator::Noise { amplitude: 0.03, wavelength: 0.5, octaves: 3, roughness: 0.4, seed: 3 }.generate(&grid),
        Generator::Stairs { direction: Vec2::X, step_height: 0.015, step_depth: 0.20 }.generate(&grid),
    ];
    let mut simulation = WalkSimulation::new(config(), 2, &terrains, 12.0);
    for (env, terrain) in terrains.iter().enumerate() {
        simulation.place(env, env as u32, terrain, Vec3::ZERO, 0.0);
    }
    let command = WalkCommand { gait: Gait::Ripple, ..WalkCommand::walk(0.04, 0.0, 0.0) };
    for _ in 0..1200 {
        simulation.step(&[command; 2]);
    }
    simulation.solver.download();
    for (env, terrain) in terrains.iter().enumerate() {
        let (p, q, _) = simulation.solver.pose(env);
        let clearance = p.z - terrain.height(p.x, p.y);
        assert!(p.x > 0.3, "terrain {env}: only reached {p}");
        assert!(clearance > 0.08, "terrain {env}: hip plane {clearance} m above the ground");
        assert!((q * Vec3::Z).z > 0.9, "terrain {env}: tilted");
    }
}

/// The robot's controller (CPU) and the simulation's (GPU) are one source;
/// this checks they also compute the same.
#[test]
fn cpu_and_gpu_agree() {
    let config = config();
    let mut simulation = WalkSimulation::new(config.clone(), 1, &[flat()], 12.0);
    simulation.use_map = false;
    let mut walker = Walker::new(&config);
    let command = WalkCommand::walk(0.05, 0.02, 0.1);
    for step in 0..150 {
        simulation.solver.download();
        let (_, orientation, angles) = simulation.solver.pose(0);
        let to_body: Quat = orientation.inverse();
        let sensed = Sensed {
            angles: angles.to_vec(),
            contacts: std::array::from_fn(|leg| simulation.foot_down(0, leg)),
            gravity: to_body * Vec3::NEG_Z,
            velocity: to_body * simulation.solver.velocities(0).head_linear,
        };
        let cpu = walker.step(&command, &sensed).to_vec();
        simulation.step(&[command]);
        let gpu = simulation.read_states();
        for (joint, (a, b)) in cpu.iter().zip(&gpu[ST_TARGETS..]).enumerate() {
            assert!((a - b).abs() < 2e-3, "step {step}, joint {joint}: {a} on the CPU, {b} on the GPU");
        }
    }
}
