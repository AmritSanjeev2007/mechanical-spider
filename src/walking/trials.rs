//! The design's walking cases, run in the full physics.
//!
//! The design was checked with a quasi-static MATLAB model
//! (`Design/model/spider_analysis.m`): twelve cases, all at the lowest
//! battery voltage, of which 0.12 m/s must fail. [`run_all`] walks the same
//! cases in the GPU simulation, with the servo model and the real
//! controller, and measures what the MATLAB model could only assume.

use glam::{Vec2, Vec3};

use crate::gpu_physics::kernel::{closest_points_on_segments, v3};
use crate::gpu_physics::{ServoLoad, SpiderMech};
use crate::robot::RobotDesign;
use crate::terrain::{Generator, Grid, HeightField};

use super::{Gait, WalkCommand, WalkConfig, WalkSimulation, JOINTS, LEGS};

/// One case: a command on a slope.
#[derive(Debug, Clone)]
pub struct Trial {
    pub name: &'static str,
    pub command: WalkCommand,
    /// Slope of the ground in rad, and the direction it rises in.
    pub slope: f32,
    pub uphill: Vec2,
}

/// How a trial went.
#[derive(Debug, Clone)]
pub struct TrialResult {
    pub name: &'static str,
    /// Mean velocity along the surface in the body's frame (forwards, left), in m/s, and turning rate, in rad/s.
    pub velocity: [f32; 2],
    pub yaw_rate: f32,
    /// The same as commanded.
    pub wanted: [f32; 3],
    /// Largest motor torque of any coxa, femur and knee, in N·m.
    pub peak_torque: [f32; 3],
    /// Root mean square torque of the hardest working joint, in N·m.
    pub rms_torque: f32,
    /// Use of the torque–speed line: the share of joint-steps above 80 %, and
    /// the level that 99 % of the worst joint's steps stay under.
    pub over_80: f32,
    pub line_use: f32,
    /// Smallest distance between the centre lines of two legs, in m.
    pub leg_gap: f32,
    /// Largest tilt of the body from the surface, in rad.
    pub tilt: f32,
    /// Range of the hip plane's height above the foot centres' surface, in m.
    pub height: [f32; 2],
    pub fell: bool,
}

impl TrialResult {
    /// The velocity error as a fraction of the commanded speed (0 if standing).
    pub fn speed_error(&self) -> f32 {
        let wanted = Vec2::new(self.wanted[0], self.wanted[1]);
        if wanted.length() > 0.0 {
            (Vec2::from_array(self.velocity) - wanted).length() / wanted.length()
        } else if self.wanted[2] != 0.0 {
            (self.yaw_rate / self.wanted[2] - 1.0).abs()
        } else {
            0.0
        }
    }
}

/// The voltage the design was checked at: a 3S battery about to be cut off.
pub const LOW_BATTERY: f32 = 10.5;
/// Steps left out while the robot starts walking, and steps measured.
const SETTLE: usize = 200;
const MEASURE: usize = 600;

/// The eleven cases the design passed, in its order.
pub fn passing() -> Vec<Trial> {
    let tetrapod = |vx, vy, w| WalkCommand { frequency: 0.4, ..WalkCommand::walk(vx, vy, w) };
    let ripple = |vx, vy, w| WalkCommand { gait: Gait::Ripple, ..tetrapod(vx, vy, w) };
    let flat = |name, command| Trial { name, command, slope: 0.0, uphill: Vec2::X };
    let hill = |name, command, degrees: f32, uphill| Trial { name, command, slope: degrees.to_radians(), uphill };
    vec![
        flat("Stand", tetrapod(0.0, 0.0, 0.0)),
        flat("Tetrapod 0.06 m/s", tetrapod(0.06, 0.0, 0.0)),
        flat("Tetrapod 0.10 m/s (top speed)", tetrapod(0.10, 0.0, 0.0)),
        flat("Tetrapod sideways 0.08 m/s", tetrapod(0.0, 0.08, 0.0)),
        flat("Tetrapod turning 0.5 rad/s", tetrapod(0.0, 0.0, 0.5)),
        flat("Ripple 0.04 m/s", ripple(0.04, 0.0, 0.0)),
        hill("Ripple up 20 deg, 0.03 m/s", ripple(0.03, 0.0, 0.0), 20.0, Vec2::X),
        hill("Ripple across 20 deg, 0.03 m/s", ripple(0.03, 0.0, 0.0), 20.0, Vec2::Y),
        hill("Tetrapod up 15 deg, 0.06 m/s", tetrapod(0.06, 0.0, 0.0), 15.0, Vec2::X),
        flat("Crouched (90 mm) 0.06 m/s", WalkCommand { height: 0.090, ..tetrapod(0.06, 0.0, 0.0) }),
        flat("Tall (135 mm) 0.06 m/s", WalkCommand { height: 0.135, ..tetrapod(0.06, 0.0, 0.0) }),
    ]
}

/// The case that is too fast for the servos: 0.12 m/s with the full step
/// height, which the controller's own limits would not allow.
pub fn too_fast(design: &RobotDesign) -> (WalkConfig, Trial) {
    let mut config = WalkConfig::new(design.clone());
    config.tetrapod_limits[0] = 0.12;
    config.duty[1] = config.duty[0];
    config.lift_acceleration = f32::INFINITY;
    let command = WalkCommand { frequency: 0.4, ..WalkCommand::walk(0.12, 0.0, 0.0) };
    (config, Trial { name: "Tetrapod 0.12 m/s (should fail)", command, slope: 0.0, uphill: Vec2::X })
}

/// Runs every case, the failing one last.
pub fn run_all(design: &RobotDesign) -> Vec<TrialResult> {
    let mut results = run(&WalkConfig::new(design.clone()), &passing(), LOW_BATTERY);
    let (config, trial) = too_fast(design);
    results.extend(run(&config, &[trial], LOW_BATTERY));
    results
}

/// Runs `trials` side by side, one robot each, with servos on `voltage`.
pub fn run(config: &WalkConfig, trials: &[Trial], voltage: f32) -> Vec<TrialResult> {
    let grid = Grid::new(Vec2::splat(6.0), 0.1);
    let terrains: Vec<HeightField> =
        trials.iter().map(|t| Generator::Slope { uphill: t.uphill, angle: t.slope }.generate(&grid)).collect();
    let mut simulation = WalkSimulation::new(config.clone(), trials.len(), &terrains, voltage);
    for (env, terrain) in terrains.iter().enumerate() {
        simulation.place(env, env as u32, terrain, Vec3::ZERO, 0.0);
    }
    let commands: Vec<WalkCommand> = trials.iter().map(|t| t.command).collect();
    let mut meters: Vec<Meter> = trials.iter().map(Meter::new).collect();
    for step in 0..SETTLE + MEASURE {
        simulation.step(&commands);
        if step >= SETTLE {
            simulation.solver.download();
            for (env, meter) in meters.iter_mut().enumerate() {
                meter.read(&simulation, env);
            }
        }
    }
    meters.into_iter().zip(trials).map(|(m, t)| m.finish(t, config.time_step)).collect()
}

/// Gathers one robot's measurements.
struct Meter {
    up: Vec3,
    steps: usize,
    travelled: Vec2,
    turned: f32,
    last: Option<(Vec3, f32)>,
    peak: [f32; 3],
    squares: Vec<f32>,
    uses: Vec<Vec<f32>>,
    leg_gap: f32,
    tilt: f32,
    height: [f32; 2],
}

impl Meter {
    fn new(trial: &Trial) -> Self {
        let rise = trial.slope.tan();
        Self {
            up: Vec3::new(-trial.uphill.x * rise, -trial.uphill.y * rise, 1.0).normalize(),
            steps: 0,
            travelled: Vec2::ZERO,
            turned: 0.0,
            last: None,
            peak: [0.0; 3],
            squares: vec![0.0; JOINTS],
            uses: vec![Vec::new(); JOINTS],
            leg_gap: f32::INFINITY,
            tilt: 0.0,
            height: [f32::INFINITY, f32::NEG_INFINITY],
        }
    }

    fn read(&mut self, simulation: &WalkSimulation, env: usize) {
        let (position, orientation, _) = simulation.solver.pose(env);
        let forward = orientation * Vec3::X;
        let yaw = forward.y.atan2(forward.x);
        if let Some((from, before)) = self.last {
            let moved = orientation.inverse() * (position - from);
            self.travelled += Vec2::new(moved.x, moved.y);
            self.turned += crate::gpu_physics::constraints::wrap_angle(yaw - before);
            self.steps += 1;
        }
        self.last = Some((position, yaw));
        for joint in 0..JOINTS {
            let ServoLoad { mean_square, peak, line_use } = simulation.solver.load(env, joint);
            self.peak[joint % 3] = self.peak[joint % 3].max(peak);
            self.squares[joint] += mean_square;
            self.uses[joint].push(line_use);
        }
        let foot_radius = simulation.config().design.foot.radius;
        let height = position.dot(self.up) - foot_radius;
        self.height = [self.height[0].min(height), self.height[1].max(height)];
        self.tilt = self.tilt.max((orientation * Vec3::Z).dot(self.up).clamp(-1.0, 1.0).acos());
        self.leg_gap = self.leg_gap.min(leg_gap(&simulation.robot(env)));
    }

    fn finish(self, trial: &Trial, dt: f32) -> TrialResult {
        let time = self.steps as f32 * dt;
        let samples = self.uses[0].len();
        let over = self.uses.iter().flatten().filter(|&&u| u > 0.8).count();
        let worst = self.uses.into_iter().map(|mut u| {
            u.sort_by(f32::total_cmp);
            u[samples * 99 / 100]
        });
        TrialResult {
            name: trial.name,
            velocity: (self.travelled / time).to_array(),
            yaw_rate: self.turned / time,
            wanted: [trial.command.velocity[0], trial.command.velocity[1], trial.command.yaw_rate],
            peak_torque: self.peak,
            rms_torque: (self.squares.iter().copied().fold(0.0, f32::max) / samples as f32).sqrt(),
            over_80: over as f32 / (samples * JOINTS) as f32,
            line_use: worst.fold(0.0, f32::max),
            leg_gap: self.leg_gap,
            tilt: self.tilt,
            height: self.height,
            fell: !(self.height[0] > 0.06 && self.tilt < 0.5),
        }
    }
}

/// Smallest distance between the centre lines of two different legs' femurs
/// and tibias, in m.
pub fn leg_gap(robot: &SpiderMech) -> f32 {
    let balls: Vec<Vec3> = robot.ids().skip(1).map(|id| robot.ball(id).position()).collect();
    let bones = balls.len() / LEGS;
    // Of each leg's balls (hip, coxa, femur, tibia), the last three bound its two moving bones.
    let segments: Vec<(usize, Vec3, Vec3)> = (0..LEGS)
        .flat_map(|leg| {
            let at = (leg + 1) * bones;
            [(leg, balls[at - 3], balls[at - 2]), (leg, balls[at - 2], balls[at - 1])]
        })
        .collect();
    let c = |p: Vec3| v3(p.x, p.y, p.z);
    let mut closest = f32::INFINITY;
    for (i, &(leg, p1, q1)) in segments.iter().enumerate() {
        for &(other, p2, q2) in &segments[i + 1..] {
            if other != leg {
                let (s, t) = closest_points_on_segments(&c(p1), &c(q1), &c(p2), &c(q2));
                closest = closest.min(p1.lerp(q1, s).distance(p2.lerp(q2, t)));
            }
        }
    }
    closest
}

/// The results as a table.
pub fn table(results: &[TrialResult]) -> String {
    let mut out = format!(
        "{:<33}{:>16}{:>8}{:>18}{:>6}{:>7}{:>6}{:>9}{:>6}{:>12}\n",
        "case", "vx vy (mm/s)", "rad/s", "peak C F K (N m)", "RMS", "99% u", ">80%", "leg gap", "tilt", "height (mm)"
    );
    for r in results {
        out += &format!(
            "{:<33}{:>9.1}{:>7.1}{:>8.3}{:>6.2}{:>6.2}{:>6.2}{:>6.2}{:>7.2}{:>5.1}%{:>6.0} mm{:>5.1}°{:>6.0}-{:.0}{}\n",
            r.name,
            1000.0 * r.velocity[0],
            1000.0 * r.velocity[1],
            r.yaw_rate,
            r.peak_torque[0],
            r.peak_torque[1],
            r.peak_torque[2],
            r.rms_torque,
            r.line_use,
            100.0 * r.over_80,
            1000.0 * r.leg_gap,
            r.tilt.to_degrees(),
            1000.0 * r.height[0],
            1000.0 * r.height[1],
            if r.fell { "  FELL" } else { "" }
        );
    }
    out
}
