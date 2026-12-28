//! The GPU solver against the laws of physics. These need a GPU (or a
//! software Vulkan driver such as lavapipe).
//!
//! There is no second solver to compare against, so each test sets up a case
//! whose answer is known: free fall at `g`, momentum and energy conserved in
//! flight, coming to rest on the ground, a bump or a slope pushing back.

use std::collections::HashMap;
use std::f32::consts::FRAC_PI_4;

use glam::{Quat, Vec2, Vec3};

use super::{GpuSolver, PdGains, Velocities};
use crate::gpu_physics::constants::{FOOT_RADIUS, GRAVITY, JOINT_DAMPING, LEG_RADIUS, TIME_STEP};
use crate::gpu_physics::{AngleRange, BallId, Joint, MassProperties, SpiderMech, SwingLimit};
use crate::terrain::{Generator, Grid, HeightField, Terrain};

// -- Helpers -------------------------------------------------------------------

/// The demo spider standing on `terrain`, as the display places it.
fn spider_on(terrain: &HeightField) -> SpiderMech {
    let mut spider = SpiderMech::demo();
    let lift = Vec3::Z * terrain.height(0.0, 0.0);
    spider.set_head_pose(spider.head_position() + lift, spider.head_orientation());
    spider.update_kinematics();
    spider
}

/// A head with two hinged legs, one on each side, its head at `height`.
fn two_legged(height: f32) -> SpiderMech {
    let mut spider = SpiderMech::new(Vec3::new(0.0, 0.0, height), Quat::IDENTITY);
    for side in [1.0f32, -1.0] {
        let rest = Joint::rest_from_forward_up(Vec3::new(side, 0.0, 0.0), Vec3::Z);
        let coxa = spider.attach(spider.head(), Joint::new(rest, 0.4, SwingLimit::hinge_z(AngleRange::symmetric(FRAC_PI_4))));
        let femur = spider.attach(coxa, Joint::new(Quat::from_rotation_x(0.6), 0.6, SwingLimit::hinge_x(AngleRange::symmetric(1.5))));
        spider.attach(femur, Joint::new(Quat::from_rotation_x(-1.8), 0.8, SwingLimit::hinge_x(AngleRange::symmetric(1.5))));
    }
    spider.update_kinematics();
    spider
}

/// A flat floor at `height`, big enough for every test.
fn floor(height: f32) -> HeightField {
    HeightField::flat(Vec2::new(8.0, 8.0), 0.1, height)
}

/// Joint torques that make every joint wave back and forth.
fn wave(dofs: usize, time: f32, phase: f32) -> Vec<f32> {
    (0..dofs).map(|k| 15.0 * (3.0 * time + 0.7 * k as f32 + phase).sin()).collect()
}

/// Environment `env` of `gpu` as a posed spider (`shape` gives the shape).
fn posed(gpu: &GpuSolver, env: usize, shape: &SpiderMech) -> SpiderMech {
    let mut spider = shape.clone();
    gpu.apply_pose(env, &mut spider);
    spider
}

/// Velocity of a body: its origin (the parent ball, or the head's centre),
/// that origin's velocity, and its angular velocity.
struct Motion {
    origin: Vec3,
    velocity: Vec3,
    omega: Vec3,
}

impl Motion {
    fn at(&self, point: Vec3) -> Vec3 {
        self.velocity + self.omega.cross(point - self.origin)
    }
}

/// Every body's motion, from the generalized velocities, walking down from the head.
fn motions(spider: &SpiderMech, velocities: &Velocities) -> HashMap<BallId, Motion> {
    let mut out = HashMap::new();
    out.insert(
        spider.head(),
        Motion { origin: spider.head_position(), velocity: velocities.head_linear, omega: velocities.head_angular },
    );
    for id in spider.ids().skip(1) {
        let parent_id = spider.parent(id).unwrap();
        let parent = &out[&parent_id];
        let pivot = spider.ball(parent_id).position();
        let mut omega = parent.omega;
        for (k, &dof) in spider.dofs().iter().enumerate().filter(|(_, d)| d.ball == id) {
            omega += spider.dof_axis(dof).0 * velocities.joints[k];
        }
        let motion = Motion { origin: pivot, velocity: parent.at(pivot), omega };
        out.insert(id, motion);
    }
    out
}

/// Every piece of mass: (body, centre, orientation, mass properties). The
/// head sphere; then each ball's point mass and the stick from its parent.
fn mass_parts(spider: &SpiderMech) -> Vec<(BallId, Vec3, Quat, MassProperties)> {
    let mut parts = Vec::new();
    for id in spider.ids() {
        let ball = spider.ball(id);
        parts.push((id, ball.position() + ball.frame() * ball.ball_mass.offset, ball.frame(), ball.ball_mass));
        if let Some(stick) = ball.stick_mass {
            parts.push((id, ball.position() + ball.frame() * stick.offset, ball.frame(), stick));
        }
    }
    parts
}

fn centre_of_mass(spider: &SpiderMech) -> Vec3 {
    let (mut weighted, mut total) = (Vec3::ZERO, 0.0);
    for (_, centre, _, mass) in mass_parts(spider) {
        weighted += mass.mass * centre;
        total += mass.mass;
    }
    weighted / total
}

/// Kinetic plus gravitational potential energy, in J.
fn energy(spider: &SpiderMech, velocities: &Velocities, gravity: Vec3) -> f32 {
    let motions = motions(spider, velocities);
    let mut energy = 0.0;
    for (id, centre, frame, mass) in mass_parts(spider) {
        let motion = &motions[&id];
        let omega = motion.omega;
        energy += 0.5 * mass.mass * motion.at(centre).length_squared();
        energy += 0.5 * omega.dot(mass.world_inertia(frame) * omega);
        energy -= mass.mass * gravity.dot(centre);
    }
    energy
}

/// The height of each ball's lowest point above `terrain` (straight below
/// its centre: right for the flat floors it is used on).
fn ball_clearances(spider: &SpiderMech, terrain: &dyn Terrain) -> Vec<f32> {
    spider
        .ids()
        .map(|id| {
            let p = spider.ball(id).position();
            p.z - spider.contact_radius(id) - terrain.height(p.x, p.y)
        })
        .collect()
}

/// Closest points between the segments `p1`–`q1` and `p2`–`q2`, as the
/// fractions `(s, t)` along each: the kernel's `closest_points_on_segments`.
fn closest_points_on_segments(p1: Vec3, q1: Vec3, p2: Vec3, q2: Vec3) -> (f32, f32) {
    let (d1, d2, r) = (q1 - p1, q2 - p2, p1 - p2);
    let (a, e, f) = (d1.dot(d1), d2.dot(d2), d2.dot(r));
    let (b, c) = (d1.dot(d2), d1.dot(r));
    let denominator = a * e - b * b;
    let mut s = if denominator > 1e-9 { ((b * f - c * e) / denominator).clamp(0.0, 1.0) } else { 0.0 };
    let mut t = (b * s + f) / e;
    if t < 0.0 {
        t = 0.0;
        s = (-c / a).clamp(0.0, 1.0);
    } else if t > 1.0 {
        t = 1.0;
        s = ((b - c) / a).clamp(0.0, 1.0);
    }
    (s, t)
}

/// Closest distance between bones of different legs (femurs and tibias).
fn closest_legs(spider: &SpiderMech) -> f32 {
    let head = spider.head();
    let bones: Vec<_> = spider.ids().filter_map(|id| spider.parent(id).filter(|&p| p != head).map(|p| (p, id))).collect();
    let mut closest = f32::INFINITY;
    for (i, &(pa, a)) in bones.iter().enumerate() {
        for &(pb, b) in &bones[i + 1..] {
            if pa == b || pb == a || pa == pb {
                continue;
            }
            let (p1, q1) = (spider.ball(pa).position(), spider.ball(a).position());
            let (p2, q2) = (spider.ball(pb).position(), spider.ball(b).position());
            let (s, t) = closest_points_on_segments(p1, q1, p2, q2);
            closest = closest.min(p1.lerp(q1, s).distance(p2.lerp(q2, t)));
        }
    }
    closest
}

// -- In flight -------------------------------------------------------------------

#[test]
fn free_fall_accelerates_at_g() {
    let spider = two_legged(5.0);
    let mut gpu = GpuSolver::new(&spider, 1, &floor(0.0));
    gpu.ground_enabled = false;
    gpu.step(&vec![0.0; gpu.torque_count()]);
    gpu.download();
    let v = gpu.velocities(0);
    assert!((v.head_linear - GRAVITY * TIME_STEP).length() < 1e-3, "{:?}", v.head_linear);
    assert!(v.joints.iter().all(|rate| rate.abs() < 1e-3), "joints stay still: {:?}", v.joints);
}

#[test]
fn momentum_is_conserved_without_external_forces() {
    let spider = two_legged(5.0);
    let mut gpu = GpuSolver::new(&spider, 1, &floor(0.0));
    gpu.ground_enabled = false;
    gpu.gravity = Vec3::ZERO;
    // Drive one joint; internal motion alone must not move the centre of mass.
    let mut torques = vec![0.0; gpu.torque_count()];
    torques[1] = 5.0;
    for _ in 0..30 {
        gpu.step(&torques);
    }
    gpu.download();
    let after = posed(&gpu, 0, &spider);
    let moved = (centre_of_mass(&after) - centre_of_mass(&spider)).length();
    assert!(moved < 1e-3, "the centre of mass moved {moved} m");
    assert!((after.centroid() - spider.centroid()).length() > 1e-3, "the legs did move");
}

#[test]
fn energy_is_conserved_in_free_flight() {
    // No gravity, no ground: only kinetic energy, lost only to joint damping.
    let spider = two_legged(5.0);
    let mut gpu = GpuSolver::new(&spider, 1, &floor(0.0));
    gpu.ground_enabled = false;
    gpu.gravity = Vec3::ZERO;
    let mut velocities = Velocities::zero(gpu.torque_count());
    velocities.joints = (0..gpu.torque_count()).map(|i| if i % 2 == 0 { 0.5 } else { -0.3 }).collect();
    velocities.head_angular = Vec3::new(0.1, 0.0, 0.2);
    gpu.set_state(0, &spider, &velocities);

    let start = energy(&spider, &velocities, Vec3::ZERO);
    let zero = vec![0.0; gpu.torque_count()];
    let mut dissipated = 0.0;
    let mut rates_before: f32 = velocities.joints.iter().map(|r| r * r).sum();
    for _ in 0..30 {
        gpu.step(&zero);
        gpu.download();
        let rates_after: f32 = gpu.velocities(0).joints.iter().map(|r| r * r).sum();
        // Damping power b θ̇², integrated with the trapezoid rule.
        dissipated += JOINT_DAMPING * 0.5 * (rates_before + rates_after) * TIME_STEP;
        rates_before = rates_after;
    }
    let end = energy(&posed(&gpu, 0, &spider), &gpu.velocities(0), Vec3::ZERO);
    let error = (end + dissipated - start).abs() / start;
    eprintln!("energy: {start} J at the start, {end} J at the end, {dissipated} J damped");
    assert!(error < 1e-3, "energy balance off by {error}");
}

#[test]
fn environments_are_independent() {
    let terrain = floor(0.0);
    let spider = spider_on(&terrain);
    let count = 100;
    let mut gpu = GpuSolver::new(&spider, count, &terrain);
    let dofs = gpu.torque_count();
    // Environment 0 waves its legs, every other one is limp.
    for step in 0..20 {
        let mut torques = vec![0.0; count * dofs];
        torques[..dofs].copy_from_slice(&wave(dofs, step as f32 / 60.0, 0.0));
        gpu.step(&torques);
    }
    gpu.download();
    let limp = gpu.pose(1).2.to_vec();
    for env in 2..count {
        assert_eq!(gpu.pose(env).2, &limp[..], "identical inputs give identical spiders");
    }
    assert_ne!(gpu.pose(0).2, &limp[..], "different torques move the spider differently");
}

// -- On the ground ----------------------------------------------------------------

#[test]
fn ragdoll_comes_to_rest_on_its_balls() {
    // Two floors, one raised: each spider lands on its own, on the balls' surfaces.
    let spider = two_legged(0.6);
    let floors = [floor(0.0), floor(1.0)];
    let mut gpu = GpuSolver::with_terrains(&spider, 2, &floors);
    gpu.set_terrain_index(1, 1);
    let mut raised = spider.clone();
    raised.set_head_pose(spider.head_position() + Vec3::Z, Quat::IDENTITY);
    raised.update_kinematics();
    gpu.set_state(1, &raised, &Velocities::zero(gpu.torque_count()));
    // 6 s: the legs splay and slip for a while before the head settles on the floor.
    for _ in 0..360 {
        gpu.step(&vec![0.0; 2 * gpu.torque_count()]);
    }
    gpu.download();
    for (env, ground) in floors.iter().enumerate() {
        let lowest = ball_clearances(&posed(&gpu, env, &spider), ground).into_iter().fold(f32::INFINITY, f32::min);
        // The spring gives a little, but nothing sinks through.
        assert!(lowest > -0.02, "floor {env}: a ball's bottom is {lowest} m into it");
        let speed = gpu.velocities(env).head_linear.length();
        assert!(speed < 0.05, "floor {env}: settled, but the head moves at {speed} m/s");
    }
}

#[test]
fn pd_holds_the_stance_on_its_feet() {
    // Zero actions = every joint aims for the middle of its range, which is
    // the demo pose. The spider drops onto its feet and should stay standing.
    let terrain = floor(0.0);
    let spider = spider_on(&terrain);
    let mut gpu = GpuSolver::new(&spider, 1, &terrain);
    let actions = vec![0.0; gpu.torque_count()];
    for _ in 0..180 {
        gpu.step_pd(&actions, PdGains::default());
    }
    gpu.download();
    let (position, _, angles) = gpu.pose(0);
    let speed = gpu.velocities(0).head_linear.length();
    eprintln!("after 3 s: head at {position}, speed {speed}, joints within {:?}", angles.iter().map(|a| a.abs()).fold(0.0f32, f32::max));
    assert!(position.z > 0.4, "still standing: head at {position}");
    assert!(speed < 0.05, "settled: {speed}");
    // The feet carry the spider on their surfaces: their centres sit about a
    // radius up, less the few mm the ground spring gives.
    let standing = posed(&gpu, 0, &spider);
    let feet: Vec<f32> =
        standing.ids().filter(|&id| standing.children(id).next().is_none()).map(|id| standing.ball(id).position().z).collect();
    assert_eq!(feet.len(), 8);
    for z in feet {
        assert!(z > FOOT_RADIUS - 0.02 && z < FOOT_RADIUS, "a foot's centre is at {z} m");
    }
}

#[test]
fn standing_on_rough_ground_nothing_sinks_in() {
    let terrain = Generator::rough(7).generate(&Grid::new(Vec2::new(8.0, 8.0), 0.05));
    let spider = spider_on(&terrain);
    let mut gpu = GpuSolver::new(&spider, 1, &terrain);
    for step in 0..120 {
        let actions: Vec<f32> = wave(gpu.torque_count(), step as f32 / 60.0, 0.0).iter().map(|t| t / 30.0).collect();
        gpu.step_pd(&actions, PdGains::default());
    }
    // The waving makes it hop, and a hard landing dents the soft ground: let it stand first.
    for _ in 0..180 {
        gpu.step_pd(&vec![0.0; gpu.torque_count()], PdGains::default());
    }
    gpu.download();
    let after = posed(&gpu, 0, &spider);
    assert!(after.head_position().z - terrain.height(0.0, 0.0) > 0.3, "still standing: head at {}", after.head_position());
    for id in after.ids() {
        let p = after.ball(id).position();
        // How far the nearest point of the ground is inside the ball.
        let r = after.contact_radius(id);
        let nearest = (0..61 * 61)
            .map(|i| {
                let (x, y) = (p.x + r * ((i % 61) as f32 / 30.0 - 1.0), p.y + r * ((i / 61) as f32 / 30.0 - 1.0));
                Vec3::new(x, y, terrain.height(x, y)).distance(p)
            })
            .fold(f32::INFINITY, f32::min);
        let depth = r - nearest;
        assert!(p.z > terrain.height(p.x, p.y), "a ball's centre is under the ground");
        assert!(depth < 0.02, "a ball is {depth} m into the rough ground");
    }
    let touching = (0..gpu.topology().bodies).filter(|&b| gpu.is_touching(0, b)).count();
    assert!(touching >= 3, "standing on at least three balls, not {touching}");
}

#[test]
fn a_ball_beside_a_steep_bump_feels_it() {
    // Nothing but a steep ramp next to one foot. Straight below the foot's
    // centre the ramp is 10 cm clear of it, but one radius out to the side
    // the ramp reaches into the ball: the ground is probed there too.
    let spider = spider_on(&floor(0.0));
    let foot_body = 3; // the first leg's tibia ends in a foot
    let foot = super::Topology::new(&spider).balls[foot_body];
    let f = spider.ball(foot).position();
    let ramp = HeightField::from_fn(Vec2::new(8.0, 8.0), 0.01, move |x, y| {
        let near = (x - f.x).powi(2) + (y - f.y).powi(2) < 0.15f32.powi(2);
        if near { f.z - 0.08 + 3.0 * (x - f.x - 0.03) } else { -5.0 }
    });
    let mut gpu = GpuSolver::new(&spider, 1, &ramp);
    gpu.step(&vec![0.0; gpu.torque_count()]);
    gpu.download();
    assert!(gpu.is_touching(0, foot_body), "the foot touches the ramp beside it");
    let touching = (0..gpu.topology().bodies).filter(|&b| gpu.is_touching(0, b)).count();
    assert_eq!(touching, 1, "and nothing else touches anything");
}

#[test]
fn a_leg_pressed_into_a_bump_is_pushed_up() {
    // A narrow bump right under the middle of one tibia, reaching 2 cm into
    // the bone's capsule; the balls are far from it, so only the bone's own
    // ground contact can feel it. Environment 0 has the bump, 1 is flat.
    let flat = HeightField::flat(Vec2::new(4.0, 4.0), 0.02, 0.0);
    let spider = spider_on(&flat);
    let topology = super::Topology::new(&spider);
    let (femur, tibia) = (topology.balls[2], topology.balls[3]);
    let middle = |s: &SpiderMech| 0.5 * (s.ball(femur).position() + s.ball(tibia).position());
    let start = middle(&spider);
    let top = start.z - LEG_RADIUS + 0.02;
    let bump = HeightField::from_fn(Vec2::new(4.0, 4.0), 0.02, |x, y| {
        let r2 = (x - start.x).powi(2) + (y - start.y).powi(2);
        top * (-r2 / (0.06f32 * 0.06)).exp()
    });
    let mut gpu = GpuSolver::with_terrains(&spider, 2, &[bump, flat]);
    gpu.set_terrain_index(1, 1);
    for _ in 0..10 {
        gpu.step(&vec![0.0; 2 * gpu.torque_count()]);
    }
    gpu.download();
    let (pushed, free) = (middle(&posed(&gpu, 0, &spider)).z, middle(&posed(&gpu, 1, &spider)).z);
    eprintln!("tibia middle: {} at the start, {pushed} on the bump, {free} without it", start.z);
    assert!(pushed > free + 0.01, "the bump pushes the tibia up: {pushed} m against {free} m");
}

#[test]
fn friction_holds_on_a_gentle_slope_and_slips_when_low() {
    // A 0.2 rad slope: tan 0.2 ≈ 0.2, so μ = 0.8 holds the spider and μ = 0.05 does not.
    let slope = HeightField::from_fn(Vec2::new(8.0, 8.0), 0.05, |x, _| 0.2f32.tan() * x);
    let mut spider = spider_on(&slope);
    spider.set_head_pose(spider.head_position() + Vec3::Z * 0.25, spider.head_orientation());
    spider.update_kinematics();
    let drift = |friction: f32| {
        let mut gpu = GpuSolver::new(&spider, 1, &slope);
        gpu.friction = friction;
        let actions = vec![0.0; gpu.torque_count()];
        // Settle for 1 s, then measure how far the head goes in the next 2 s.
        for _ in 0..60 {
            gpu.step_pd(&actions, PdGains::default());
        }
        gpu.download();
        let settled = gpu.pose(0).0;
        for _ in 0..120 {
            gpu.step_pd(&actions, PdGains::default());
        }
        gpu.download();
        (gpu.pose(0).0 - settled).truncate().length()
    };
    let (held, slipped) = (drift(0.8), drift(0.05));
    eprintln!("on the slope: {held} m with μ = 0.8, {slipped} m with μ = 0.05");
    assert!(held < 0.02, "μ = 0.8 holds: the head moved {held} m");
    assert!(slipped > 0.1, "μ = 0.05 slips: the head moved only {slipped} m");
}

#[test]
fn crossed_legs_push_apart() {
    // Neighbouring legs swung towards each other until their bones overlap.
    let mut spider = SpiderMech::demo();
    spider.set_head_pose(Vec3::new(0.0, 0.0, 3.0), Quat::IDENTITY);
    let dofs = spider.dofs().len();
    let mut found = None;
    'search: for i in 0..41 {
        for j in 0..41 {
            let mut angles = vec![0.0; dofs];
            // Leg 0 and leg 1: coxa yaw (first dof of each leg, 3 per leg).
            angles[0] = -0.55 + 1.1 * i as f32 / 40.0;
            angles[3] = -0.55 + 1.1 * j as f32 / 40.0;
            spider.set_joint_angles(&angles);
            let gap = closest_legs(&spider);
            if gap < 0.07 && gap > 0.03 {
                found = Some(angles);
                break 'search;
            }
        }
    }
    let angles = found.expect("some yaw angles make neighbouring legs overlap");
    spider.set_joint_angles(&angles);
    let start = closest_legs(&spider);

    let mut gpu = GpuSolver::new(&spider, 1, &floor(0.0));
    gpu.ground_enabled = false;
    gpu.gravity = Vec3::ZERO;
    let before = centre_of_mass(&spider);
    for _ in 0..12 {
        gpu.step(&vec![0.0; dofs]);
    }
    gpu.download();
    let after = posed(&gpu, 0, &spider);
    let end = closest_legs(&after);
    assert!(end > start + 0.01, "the legs should have pushed apart: {start} m, then {end} m");
    // The push is internal: equal and opposite, so the spider as a whole stays put.
    let moved = (centre_of_mass(&after) - before).length();
    assert!(moved < 1e-3, "the centre of mass moved {moved} m");
}

/// Steps per second for many environments; prints, never fails.
/// `cargo test --release throughput -- --ignored --nocapture`
#[test]
#[ignore]
fn throughput() {
    let terrain = Generator::rough(7).generate(&Grid::new(Vec2::new(20.0, 20.0), 0.05));
    let spider = spider_on(&terrain);
    for count in [64, 1024, 4096] {
        let mut gpu = GpuSolver::new(&spider, count, &terrain);
        let torques = vec![0.0; count * gpu.torque_count()];
        gpu.step(&torques);
        gpu.download();
        let steps = 10;
        let start = std::time::Instant::now();
        for _ in 0..steps {
            gpu.step(&torques);
        }
        gpu.download();
        let seconds = start.elapsed().as_secs_f32();
        eprintln!(
            "{count} spiders: {:.0} spider-steps/s ({:.1} ms per step)",
            (count * steps) as f32 / seconds,
            1000.0 * seconds / steps as f32
        );
    }
}
