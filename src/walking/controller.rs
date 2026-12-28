//! The walking controller itself: one 100 Hz step for one robot
//! (`network/planner-training.typ` §4).
//!
//! It is ordinary code, not a network. From a [command](WalkCommand) it
//! runs the gait's clock, picks where each foot lands, moves the feet along
//! smooth curves and turns foot positions into 24 joint targets.
//!
//! **One source for simulation and robot.** Everything here is written in
//! CubeCL's subset of Rust. The GPU kernel ([`super::kernel`]) and the CPU
//! ([`super::Walker`]) call the same [`walk_step`], so what is trained
//! against is what will run on the robot. That is why the state is a flat
//! array and structs are updated with `v_set`.
//!
//! **What it senses.** Only what the robot can measure: joint angles, the
//! direction of gravity, foot contacts, body velocity (from the estimator)
//! and a height map of the ground.
//!
//! **Frame.** Feet are tracked in the body frame: x forward, y left, z up,
//! origin at the centre of the hip plane. A foot on the ground is fixed in the world, so in
//! this frame it moves backwards at the commanded velocity, and that is what
//! carries the body forwards.

use cubecl::prelude::*;

use crate::gpu_physics::kernel::{q_rotate, terrain_sample, v3, v_add, v_cross, v_dot, v_scale, Q4, V3};

/// Legs, in the design's order: L1–L4, then R1–R4, front to back.
pub const LEGS: usize = 8;
/// Joints per leg: coxa yaw, femur, knee.
pub const LEG_JOINTS: usize = 3;
pub const JOINTS: usize = LEGS * LEG_JOINTS;

// -- Command layout -------------------------------------------------------------

pub const CMD_VX: usize = 0; // m/s, forwards
pub const CMD_VY: usize = 1; // m/s, left
pub const CMD_YAW_RATE: usize = 2; // rad/s, counter-clockwise
pub const CMD_HEIGHT: usize = 3; // hip plane above the foot centres, m
pub const CMD_GAIT: usize = 4; // > 0: ripple, else tetrapod
pub const CMD_FREQUENCY: usize = 5; // cycles per s
pub const CMD_STEP_HEIGHT: usize = 6; // m
pub const CMD_OFFSETS: usize = 7; // 8 × (x, y): shift of each leg's next foothold, m
pub const COMMAND_FLOATS: usize = CMD_OFFSETS + 2 * LEGS;

// -- State layout ---------------------------------------------------------------

pub const ST_PHASE: usize = 0; // of the gait cycle, in [0, 1)
pub const ST_RIPPLE: usize = 1; // 1 while the ripple gait runs
pub const ST_VX: usize = 2; // the velocity being walked at now
pub const ST_VY: usize = 3;
pub const ST_YAW_RATE: usize = 4;
pub const ST_PULL: usize = 5; // how far footholds were pulled back this step, m
pub const ST_SAG: usize = 6; // how far stance feet sit above their targets, m
pub const ST_LEGS: usize = 7;
/// Per leg, from `ST_LEGS + leg * LEG_FLOATS`:
pub const LEG_FOOT: usize = 0; // 3: stance target, or the lift-off point while swinging
pub const LEG_LANDING: usize = 3; // 3: where the swing ends (z: height of the foot centre)
pub const LEG_SWINGING: usize = 6;
pub const LEG_LIFTED: usize = 7; // 1 once the leg has swung in this cycle
pub const LEG_PROBE: usize = 8; // how far a stance foot has reached down for the ground, m
pub const LEG_MEASURED: usize = 9; // 3: where the joint angles say the foot is
pub const LEG_FLOATS: usize = 12;
pub const ST_TARGETS: usize = ST_LEGS + LEGS * LEG_FLOATS; // the last joint targets
pub const STATE_FLOATS: usize = ST_TARGETS + JOINTS;

// -- Configuration layout (made by `WalkConfig::to_array`) ------------------------

pub const CFG_DT: usize = 0;
pub const CFG_COXA: usize = 1;
pub const CFG_FEMUR: usize = 2;
pub const CFG_TIBIA: usize = 3;
pub const CFG_FOOT_RADIUS: usize = 4;
pub const CFG_LIMITS: usize = 5; // 3 × (low, high)
pub const CFG_MAX_JOINT_SPEED: usize = 11;
pub const CFG_TETRAPOD: usize = 12; // top vx, vy, yaw rate
pub const CFG_RIPPLE: usize = 15; // top vx, vy, yaw rate
pub const CFG_DUTY_SLOW: usize = 18; // tetrapod duty factor when slow...
pub const CFG_DUTY_FAST: usize = 19; // ...and at top speed
pub const CFG_DUTY_RIPPLE: usize = 20;
pub const CFG_MAX_STRIDE: usize = 21;
pub const CFG_ENVELOPE_ALONG: usize = 22;
pub const CFG_ENVELOPE_ACROSS: usize = 23;
pub const CFG_ACCELERATION: usize = 24;
pub const CFG_YAW_ACCELERATION: usize = 25;
pub const CFG_BODY_GAIN: usize = 26;
pub const CFG_LEVELLING: usize = 27;
pub const CFG_VELOCITY_GAIN: usize = 28;
pub const CFG_PROBE_SPEED: usize = 29;
pub const CFG_MAX_PROBE: usize = 30;
pub const CFG_HEIGHT_LOW: usize = 31;
pub const CFG_HEIGHT_HIGH: usize = 32;
pub const CFG_REACH: usize = 33; // nominal foot distance from the yaw axis
pub const CFG_LIFT_ACCELERATION: usize = 34; // of a foot while swinging, m/s²
pub const CFG_LEGS: usize = 35;
/// Per leg, from `CFG_LEGS + leg * CFG_LEG_FLOATS`:
pub const CFG_LEG_HIP: usize = 0; // 3
pub const CFG_LEG_YAW: usize = 3;
pub const CFG_LEG_TETRAPOD: usize = 4; // phase offset
pub const CFG_LEG_RIPPLE: usize = 5; // phase offset
pub const CFG_LEG_FLOATS: usize = 6;
pub const CONFIG_FLOATS: usize = CFG_LEGS + LEGS * CFG_LEG_FLOATS;

/// Speeds below this count as standing still, in m/s.
const STILL: f32 = 0.002;
/// A standing foot farther than this from its nominal place takes a step, in m.
const DISPLACED: f32 = 0.004;
/// Range the foot's height below the hip plane is kept in, in m.
const FOOT_LOW: f32 = -0.100;
const FOOT_HIGH: f32 = -0.018;
/// A landing height read from the map may differ this much from the plane of the standing feet, in m.
const MAX_STEP: f32 = 0.035;
/// Most the stance targets may lead the measured feet, in m.
const MAX_LEAD: f32 = 0.012;
const TAU: f32 = std::f32::consts::TAU;

/// Position of a foot in its hip's frame (x along the leg's rest direction)
/// from the three joint angles.
#[cube]
pub fn leg_forward(config: &[f32], q1: f32, q2: f32, q3: f32) -> V3 {
    let out = config[CFG_COXA] + config[CFG_FEMUR] * f32::cos(q2) + config[CFG_TIBIA] * f32::cos(q2 + q3);
    let z = config[CFG_FEMUR] * f32::sin(q2) + config[CFG_TIBIA] * f32::sin(q2 + q3);
    v3(out * f32::cos(q1), out * f32::sin(q1), z)
}

/// The joint angles that put a foot at `p` in its hip's frame, knee up. A
/// point out of reach gives the nearest straight or folded leg.
#[cube]
pub fn leg_inverse(config: &[f32], p: &V3) -> V3 {
    let lf = config[CFG_FEMUR];
    let lt = config[CFG_TIBIA];
    let q1 = f32::atan2(p.y, p.x);
    let r = f32::sqrt(p.x * p.x + p.y * p.y) - config[CFG_COXA];
    let d = f32::clamp((r * r + p.z * p.z - lf * lf - lt * lt) / (2.0 * lf * lt), -0.9999, 0.9999);
    let q3 = -f32::acos(d);
    let q2 = f32::atan2(p.z, r) - f32::atan2(lt * f32::sin(q3), lf + lt * f32::cos(q3));
    v3(q1, q2, q3)
}

/// Turns the body-frame point `p` into leg `leg`'s hip frame.
#[cube]
pub fn to_hip(config: &[f32], leg: usize, p: &V3) -> V3 {
    let at = CFG_LEGS + leg * CFG_LEG_FLOATS;
    let x = p.x - config[at + CFG_LEG_HIP];
    let y = p.y - config[at + CFG_LEG_HIP + 1];
    let c = f32::cos(config[at + CFG_LEG_YAW]);
    let s = f32::sin(config[at + CFG_LEG_YAW]);
    v3(c * x + s * y, c * y - s * x, p.z - config[at + CFG_LEG_HIP + 2])
}

/// The inverse of [`to_hip`].
#[cube]
pub fn from_hip(config: &[f32], leg: usize, p: &V3) -> V3 {
    let at = CFG_LEGS + leg * CFG_LEG_FLOATS;
    let c = f32::cos(config[at + CFG_LEG_YAW]);
    let s = f32::sin(config[at + CFG_LEG_YAW]);
    v3(
        config[at + CFG_LEG_HIP] + c * p.x - s * p.y,
        config[at + CFG_LEG_HIP + 1] + s * p.x + c * p.y,
        config[at + CFG_LEG_HIP + 2] + p.z,
    )
}

/// `now` moved towards `goal` by at most `most`.
#[cube]
fn approach(now: f32, goal: f32, most: f32) -> f32 {
    now + f32::clamp(goal - now, -most, most)
}

/// One control step of one robot.
///
/// * `command[c0 ..]`, `state[s0 ..]`, `angles[a0 ..]` (measured joint
///   angles), `contacts[k0 + leg * contact_stride]` (> 0.5: that foot carries load);
/// * `gravity`: unit vector, body frame; `velocity`: of the body, body frame;
/// * `position` and `orientation` place the body in the height map
///   (`header`, `heights` from `map_offset`), if `use_map`. Without a map,
///   feet land on the plane of the feet that stand.
///
/// The joint targets end up in `state[s0 + ST_TARGETS ..]`.
#[cube]
#[allow(clippy::too_many_arguments)]
pub fn walk_step(
    config: &[f32],
    command: &[f32],
    c0: usize,
    state: &mut [f32],
    s0: usize,
    angles: &[f32],
    a0: usize,
    contacts: &[f32],
    k0: usize,
    contact_stride: usize,
    gravity: &V3,
    velocity: &V3,
    use_map: bool,
    header: &[f32],
    heights: &[f32],
    map_offset: usize,
    position: &V3,
    orientation: &Q4,
) {
    let dt = config[CFG_DT];
    let l0 = s0 + ST_LEGS;

    // -- Velocity: the command within the gait's limits, approached gently -------
    let wants_ripple = command[c0 + CMD_GAIT] > 0.0;
    // Before changing to the ripple gait the robot slows down to its limits.
    let slow = wants_ripple || state[s0 + ST_RIPPLE] > 0.5;
    let limits = if slow { CFG_RIPPLE } else { CFG_TETRAPOD };
    let nx = command[c0 + CMD_VX] / config[limits];
    let ny = command[c0 + CMD_VY] / config[limits + 1];
    let nw = command[c0 + CMD_YAW_RATE] / config[limits + 2];
    let excess = f32::max(f32::sqrt(nx * nx + ny * ny + nw * nw), 1.0);
    let goal_x = command[c0 + CMD_VX] / excess;
    let goal_y = command[c0 + CMD_VY] / excess;
    let goal_w = command[c0 + CMD_YAW_RATE] / excess;
    let vx = approach(state[s0 + ST_VX], goal_x, config[CFG_ACCELERATION] * dt);
    let vy = approach(state[s0 + ST_VY], goal_y, config[CFG_ACCELERATION] * dt);
    let w = approach(state[s0 + ST_YAW_RATE], goal_w, config[CFG_YAW_ACCELERATION] * dt);
    state[s0 + ST_VX] = vx;
    state[s0 + ST_VY] = vy;
    state[s0 + ST_YAW_RATE] = w;
    let linear = v3(vx, vy, 0.0);
    let turning = v3(0.0, 0.0, w);

    // -- The feet as measured, and the plane through the standing ones ------------
    let mut fastest = 0.0f32;
    let mut displaced = false;
    let mut swinging = false;
    let mut n = 0.0f32;
    let mut mx = 0.0f32;
    let mut my = 0.0f32;
    let mut mz = 0.0f32;
    let mut mg = 0.0f32;
    let mut sag = 0.0f32;
    let reach = v3(config[CFG_REACH], 0.0, 0.0);
    for leg in 0..LEGS {
        let at = l0 + leg * LEG_FLOATS;
        let a = a0 + leg * LEG_JOINTS;
        let foot = from_hip(config, leg, &leg_forward(config, angles[a], angles[a + 1], angles[a + 2]));
        state[at + LEG_MEASURED] = foot.x;
        state[at + LEG_MEASURED + 1] = foot.y;
        state[at + LEG_MEASURED + 2] = foot.z;

        let nominal = from_hip(config, leg, &reach);
        let speed = v_add(&linear, &v_cross(&turning, &nominal));
        fastest = f32::max(fastest, f32::sqrt(v_dot(&speed, &speed)));
        if state[at + LEG_SWINGING] > 0.5 {
            swinging = true;
        } else {
            let dx = state[at + LEG_FOOT] - nominal.x;
            let dy = state[at + LEG_FOOT + 1] - nominal.y;
            if dx * dx + dy * dy > DISPLACED * DISPLACED {
                displaced = true;
            }
            n += 1.0;
            mx += foot.x;
            my += foot.y;
            mz += foot.z;
            mg += v_dot(gravity, &foot);
            sag += foot.z - state[at + LEG_FOOT + 2];
        }
    }
    let inv = 1.0 / f32::max(n, 1.0);
    mx *= inv;
    my *= inv;
    mz *= inv;
    mg *= inv;
    sag = f32::clamp(sag * inv, 0.0, 0.005);
    state[s0 + ST_SAG] = sag;

    let mut xx = 0.0f32;
    let mut xy = 0.0f32;
    let mut yy = 0.0f32;
    let mut xz = 0.0f32;
    let mut yz = 0.0f32;
    for leg in 0..LEGS {
        let at = l0 + leg * LEG_FLOATS;
        if state[at + LEG_SWINGING] < 0.5 {
            let x = state[at + LEG_MEASURED] - mx;
            let y = state[at + LEG_MEASURED + 1] - my;
            let z = state[at + LEG_MEASURED + 2] - mz;
            xx += x * x;
            xy += x * y;
            yy += y * y;
            xz += x * z;
            yz += y * z;
        }
    }
    // Ground plane z = mz + slope_x (x − mx) + slope_y (y − my).
    let determinant = xx * yy - xy * xy;
    let mut slope_x = 0.0f32;
    let mut slope_y = 0.0f32;
    if determinant > 1e-7 {
        slope_x = (xz * yy - yz * xy) / determinant;
        slope_y = (yz * xx - xz * xy) / determinant;
    }

    // -- The gait's clock -----------------------------------------------------------
    let walking = fastest > STILL;
    let active = walking || displaced || swinging;
    let running_ripple = state[s0 + ST_RIPPLE] > 0.5;
    let mut duty = config[CFG_DUTY_RIPPLE];
    if !running_ripple {
        // Faster than 80 % of top speed the feet spend less time on the ground.
        let blend = f32::clamp((fastest / config[CFG_TETRAPOD] - 0.8) * 5.0, 0.0, 1.0);
        duty = config[CFG_DUTY_SLOW] + (config[CFG_DUTY_FAST] - config[CFG_DUTY_SLOW]) * blend;
    }
    // Raised if a stride would otherwise be too long.
    let frequency = f32::max(command[c0 + CMD_FREQUENCY], fastest * duty / config[CFG_MAX_STRIDE]);
    let mut phase = 0.0f32;
    let mut wrapped = true;
    if active {
        phase = state[s0 + ST_PHASE] + frequency * dt;
        wrapped = phase >= 1.0;
        if wrapped {
            phase -= 1.0;
        }
    }
    state[s0 + ST_PHASE] = phase;
    let mut ripple = running_ripple;
    if wrapped {
        // The gait changes only between cycles, and into ripple only once slow enough.
        let slow_enough = fastest <= 1.1 * config[CFG_RIPPLE];
        if wants_ripple && slow_enough {
            ripple = true;
        }
        if !wants_ripple {
            ripple = false;
        }
        if ripple != running_ripple {
            duty = if ripple { config[CFG_DUTY_RIPPLE] } else { config[CFG_DUTY_SLOW] };
        }
    }
    state[s0 + ST_RIPPLE] = if ripple { 1.0f32 } else { 0.0f32 };
    let swing_time = (1.0 - duty) / frequency;
    let stance_time = duty / frequency;

    // -- Every leg --------------------------------------------------------------------
    let height = f32::clamp(command[c0 + CMD_HEIGHT], config[CFG_HEIGHT_LOW], config[CFG_HEIGHT_HIGH]);
    // The servos must also accelerate their own geared-up rotors, so a short
    // swing cannot lift as high as a long one.
    let highest = config[CFG_LIFT_ACCELERATION] * swing_time * swing_time * 2.0 / (TAU * TAU);
    let lift = f32::min(command[c0 + CMD_STEP_HEIGHT], highest);
    let mut pull = 0.0f32;
    for leg in 0..LEGS {
        let at = l0 + leg * LEG_FLOATS;
        let cfg = CFG_LEGS + leg * CFG_LEG_FLOATS;
        let contact = contacts[k0 + leg * contact_stride] > 0.5;
        let offset = if ripple { config[cfg + CFG_LEG_RIPPLE] } else { config[cfg + CFG_LEG_TETRAPOD] };
        let shifted = phase + offset;
        let leg_phase = shifted - f32::floor(shifted);
        let u = (leg_phase - duty) / (1.0 - duty); // how far through its swing
        let nominal = from_hip(config, leg, &reach);

        // A point fixed in the world moves backwards in the body frame.
        let mut foot = v3(state[at + LEG_FOOT], state[at + LEG_FOOT + 1], state[at + LEG_FOOT + 2]);
        let drift = v_add(&linear, &v_cross(&turning, &foot));
        foot.x -= drift.x * dt;
        foot.y -= drift.y * dt;

        // Swing over: the foot stands where it was sent.
        if u < 0.0 {
            state[at + LEG_LIFTED] = 0.0;
            if state[at + LEG_SWINGING] > 0.5 {
                state[at + LEG_SWINGING] = 0.0;
                foot.x = state[at + LEG_LANDING];
                foot.y = state[at + LEG_LANDING + 1];
                foot.z = state[at + LEG_LANDING + 2] - sag;
                state[at + LEG_PROBE] = 0.0;
            }
        }

        // Swing starts: choose the foothold.
        let ex = foot.x - nominal.x;
        let ey = foot.y - nominal.y;
        let needs_step = walking || ex * ex + ey * ey > DISPLACED * DISPLACED;
        if u >= 0.0 && u < 0.25 && needs_step && state[at + LEG_LIFTED] < 0.5 && state[at + LEG_SWINGING] < 0.5 {
            state[at + LEG_SWINGING] = 1.0;
            state[at + LEG_LIFTED] = 1.0;
            // Raibert: half a stance ahead of the nominal place, plus a correction
            // for moving faster or slower than commanded, plus the planner's offset.
            let ahead = v_add(&linear, &v_cross(&turning, &nominal));
            let kv = config[CFG_VELOCITY_GAIN];
            let sx = ahead.x * 0.5 * stance_time + kv * (velocity.x - vx) + command[c0 + CMD_OFFSETS + 2 * leg];
            let sy = ahead.y * 0.5 * stance_time + kv * (velocity.y - vy) + command[c0 + CMD_OFFSETS + 2 * leg + 1];
            // Kept in the box where neighbouring legs cannot touch: `along` the
            // foot's way and `across` it.
            let speed = f32::sqrt(v_dot(&ahead, &ahead));
            let mut tx = 1.0f32;
            let mut ty = 0.0f32;
            if speed > STILL {
                tx = ahead.x / speed;
                ty = ahead.y / speed;
            }
            let along = sx * tx + sy * ty;
            let across = sy * tx - sx * ty;
            let kept_along = f32::clamp(along, -config[CFG_ENVELOPE_ALONG], config[CFG_ENVELOPE_ALONG]);
            let kept_across = f32::clamp(across, -config[CFG_ENVELOPE_ACROSS], config[CFG_ENVELOPE_ACROSS]);
            pull += f32::abs(along - kept_along) + f32::abs(across - kept_across);
            state[at + LEG_LANDING] = nominal.x + kept_along * tx - kept_across * ty;
            state[at + LEG_LANDING + 1] = nominal.y + kept_along * ty + kept_across * tx;
        }

        let mut target = v3(foot.x, foot.y, foot.z);
        if state[at + LEG_SWINGING] > 0.5 {
            // -- Swing ----------------------------------------------------------------
            // The landing point is fixed in the world too: now it is still ahead by
            // what the body has left to travel.
            let left = (1.0 - u) * swing_time;
            let landing = v3(state[at + LEG_LANDING], state[at + LEG_LANDING + 1], 0.0);
            let still = v_scale(&v_add(&linear, &v_cross(&turning, &landing)), left);
            let gx = landing.x + still.x;
            let gy = landing.y + still.y;
            if u < 0.7 {
                // The ground there: the plane of the standing feet, corrected by the map.
                let plane = mz + slope_x * (gx - mx) + slope_y * (gy - my);
                let mut ground = plane;
                if use_map {
                    let world = v_add(position, &q_rotate(orientation, &v3(gx, gy, plane)));
                    let (surface, _normal) = terrain_sample(header, heights, map_offset, world.x, world.y);
                    ground = plane + f32::clamp(surface + config[CFG_FOOT_RADIUS] - world.z, -MAX_STEP, MAX_STEP);
                }
                state[at + LEG_LANDING + 2] = f32::clamp(ground, FOOT_LOW, FOOT_HIGH);
            }
            // Raised cosines: start and end at rest relative to the ground, and need
            // little joint speed in between, which is what the servos lack.
            let s = 0.5 * (1.0 - f32::cos(0.5 * TAU * u));
            let hump = 0.5 * (1.0 - f32::cos(TAU * u));
            target.x = foot.x + (gx - foot.x) * s;
            target.y = foot.y + (gy - foot.y) * s;
            // Onto higher ground the foot climbs first and then moves over the edge;
            // onto lower ground it moves first and then comes down.
            let climb = state[at + LEG_LANDING + 2] - sag - foot.z;
            let part = if climb > 0.0 { f32::min(2.0 * u, 1.0) } else { f32::max(2.0 * u - 1.0, 0.0) };
            target.z = foot.z + climb * 0.5 * (1.0 - f32::cos(0.5 * TAU * part)) + lift * hump;
            if u > 0.6 && contact {
                // Touched down early: stand here.
                state[at + LEG_SWINGING] = 0.0;
                state[at + LEG_PROBE] = 0.0;
                foot.x = target.x;
                foot.y = target.y;
                foot.z = target.z;
            }
        } else {
            // -- Stance ---------------------------------------------------------------
            // Hold the body at its height, parallel to the ground under the feet, or
            // (by the levelling fraction) level.
            let z = state[at + LEG_MEASURED + 2];
            let x = state[at + LEG_MEASURED];
            let y = state[at + LEG_MEASURED + 1];
            let off_plane = z - (mz + slope_x * (x - mx) + slope_y * (y - my));
            let up = mg - v_dot(gravity, &v3(x, y, z)); // height above the mean foot, along gravity
            let level = config[CFG_LEVELLING];
            let wanted = (1.0 - level) * off_plane + level * up - height;
            foot.z += config[CFG_BODY_GAIN] * (wanted - z) * dt;
            // A foot that found no ground reaches down for it.
            if !contact && state[at + LEG_PROBE] < config[CFG_MAX_PROBE] {
                let reachdown = config[CFG_PROBE_SPEED] * dt;
                state[at + LEG_PROBE] += reachdown;
                foot.z -= reachdown;
            }
            foot.z = f32::clamp(foot.z, z - MAX_LEAD, z + MAX_LEAD);
            foot.z = f32::clamp(foot.z, FOOT_LOW, FOOT_HIGH);
            target.x = foot.x;
            target.y = foot.y;
            target.z = foot.z;
        }
        state[at + LEG_FOOT] = foot.x;
        state[at + LEG_FOOT + 1] = foot.y;
        state[at + LEG_FOOT + 2] = foot.z;

        // -- Inverse kinematics, joint limits and the rate limit ------------------------
        let q = leg_inverse(config, &to_hip(config, leg, &target));
        let most = config[CFG_MAX_JOINT_SPEED] * dt;
        let t = s0 + ST_TARGETS + leg * LEG_JOINTS;
        let q1 = f32::clamp(q.x, config[CFG_LIMITS], config[CFG_LIMITS + 1]);
        let q2 = f32::clamp(q.y, config[CFG_LIMITS + 2], config[CFG_LIMITS + 3]);
        let q3 = f32::clamp(q.z, config[CFG_LIMITS + 4], config[CFG_LIMITS + 5]);
        state[t] = approach(state[t], q1, most);
        state[t + 1] = approach(state[t + 1], q2, most);
        state[t + 2] = approach(state[t + 2], q3, most);
    }
    state[s0 + ST_PULL] = pull;
}
