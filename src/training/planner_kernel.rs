//! The planner's two GPU kernels (`network/planner-training.typ` §3 and §5):
//!
//! * [`measure_kernel`] runs after every control step (100 Hz) and gathers
//!   what the reward needs: servo heat and overload, slipping feet, footholds,
//!   the current drawn. It also lets the supply sag with that current.
//! * [`decide_kernel`] runs once per planner decision (10 Hz). It scores the
//!   decision, ends and restarts episodes with new random servo values, and
//!   writes the teacher's observation.

use cubecl::prelude::*;

use crate::gpu_physics::kernel::*;
use crate::walking::controller::{
    from_hip, CFG_REACH, JOINTS, LEGS, LEG_FLOATS, LEG_JOINTS, LEG_MEASURED, LEG_SWINGING, STATE_FLOATS as WALK_FLOATS, ST_LEGS, ST_PHASE, ST_PULL,
    ST_RIPPLE, ST_VX,
};

use super::env_kernel::{
    uniform, DONE_TERMINAL, DONE_TIME_OUT, FINISHED_FLAG, FINISHED_FLOATS, FINISHED_LEVEL, FINISHED_MEAN_HEIGHT, FINISHED_OUTCOME,
    FINISHED_RETURN, FINISHED_STEPS, SCAN_POSE,
};

/// Numbers the planner outputs.
pub const ACTIONS: usize = 23;

/// What is random from one episode to the next, each drawn evenly between
/// two bounds (see `PlannerConfig::ranges`).
pub const RANDOM_KP: usize = 0; // duty per rad
pub const RANDOM_KD: usize = 1; // duty per rad/s
pub const RANDOM_FRICTION: usize = 2; // of the gears, N·m
pub const RANDOM_ARMATURE: usize = 3; // kg·m²
pub const RANDOM_DELAY: usize = 4; // sub-steps
pub const RANDOM_DEAD_BAND: usize = 5; // rad, with half the gears' play added
pub const RANDOM_STRENGTH: usize = 6; // stall torque, as a share of the datasheet's
pub const RANDOM_SUPPLY: usize = 7; // V
pub const RANDOM_SAG: usize = 8; // V lost per A
pub const RANDOM_GRIP: usize = 9; // friction coefficient of the ground
pub const RANDOM_BODY_MASS: usize = 10; // as a share of the design's
pub const RANDOM_LEG_MASS: usize = 11;
pub const RANDOMS: usize = 12;

/// The teacher's observation, in order.
pub const OBS_GRAVITY: usize = 0; // 3, body frame
pub const OBS_TURNING: usize = 3; // 3, body frame
pub const OBS_VELOCITY: usize = 6; // 3, heading frame
pub const OBS_HEIGHT: usize = 9; // hip plane above the ground under the centre
pub const OBS_TARGET: usize = 10; // direction in the heading frame (2), distance
pub const OBS_FEET: usize = 13; // 8 × 3, body frame
pub const OBS_CONTACTS: usize = 37; // 8
pub const OBS_SWINGING: usize = 45; // 8
pub const OBS_PHASE: usize = 53; // sine and cosine
pub const OBS_RIPPLE: usize = 55;
pub const OBS_WALKING: usize = 56; // 3, the velocity being walked at
pub const OBS_ACTION: usize = 59; // 23, the previous one
// From here on only the simulation knows.
pub const OBS_HEAT: usize = 82; // 8, the hottest joint of each leg
pub const OBS_OVERLOAD: usize = 90; // 8, the longest overload in each leg
pub const OBS_CURRENT: usize = 98;
pub const OBS_RANDOM: usize = 99; // 12, each −1 to 1 across its range
pub const PLANNER_OBSERVATION: usize = OBS_RANDOM + RANDOMS;

/// Per-robot state.
pub const PS_STEP: usize = 0; // decisions so far
pub const PS_RETURN: usize = 1;
pub const PS_DISTANCE: usize = 2;
pub const PS_START_DISTANCE: usize = 3;
pub const PS_LEVEL: usize = 4;
pub const PS_KIND: usize = 5;
pub const PS_HEIGHT_SUM: usize = 6;
pub const PS_STALL: usize = 7; // stall torque at the nominal voltage
pub const PS_SUPPLY: usize = 8;
pub const PS_SAG: usize = 9;
pub const PS_CURRENT: usize = 10; // drawn in the last control step, A
/// Summed over the control steps of one decision, then cleared:
pub const PS_SUMS: usize = 11;
pub const SUM_SLIP: usize = 0; // m
pub const SUM_LANDING: usize = 1; // bad footholds, 0 to 1 each
pub const SUM_HEAT: usize = 2; // mean (τ/τ_rated)² over the joints
pub const SUM_OVERLOAD: usize = 3; // joints above 80 % of stall
pub const SUM_TOUCH: usize = 4; // the body on the ground
pub const SUM_CURRENT: usize = 5; // A above the regulator's rating
pub const SUM_PULL: usize = 6; // m a foothold was pulled back
pub const SUM_ROCKING: usize = 7; // rolling and pitching speed squared
pub const SUMS: usize = 8;
pub const PS_RANDOM: usize = PS_SUMS + SUMS; // the draws, −1 to 1
pub const PS_HEAT: usize = PS_RANDOM + RANDOMS; // per joint: (τ/τ_rated)² averaged over the last seconds
pub const PS_OVERLOAD: usize = PS_HEAT + JOINTS; // per joint: s spent above 80 % of stall without a break
pub const PS_FEET: usize = PS_OVERLOAD + JOINTS; // per foot: where it stood (x, y) and whether it did
/// Where the reward came from, summed since the environment was made, and the
/// decisions it is summed over. Only read by `evaluate`.
pub const PS_TERMS: usize = PS_FEET + 3 * LEGS;
pub const TERMS: usize = 13;
pub const TERM_NAMES: [&str; TERMS] =
    ["progress", "goal", "fall", "slip", "landing", "pull", "heat", "hot", "overload", "touch", "current", "rocking", "change"];
pub const PS_STEPS_TAKEN: usize = PS_TERMS + TERMS;
pub const PLANNER_STATE: usize = PS_STEPS_TAKEN + 1;

/// Layout of the configuration buffer (see `PlannerConfig`).
pub const PC_DT: usize = 0;
pub const PC_CONTROL_STEPS: usize = 1;
pub const PC_RATED: usize = 2;
pub const PC_NOMINAL_VOLTAGE: usize = 3;
pub const PC_IDLE_CURRENT: usize = 4;
pub const PC_TORQUE_PER_AMP: usize = 5;
pub const PC_REGULATOR: usize = 6;
pub const PC_HEAT_TIME: usize = 7;
pub const PC_OVERLOAD_TIME: usize = 8;
pub const PC_W_PROGRESS: usize = 9;
pub const PC_GOAL_RADIUS: usize = 10;
pub const PC_GOAL_BONUS: usize = 11;
pub const PC_FALL_PENALTY: usize = 12;
pub const PC_FALL_UP: usize = 13; // cosine of the largest tilt
pub const PC_W_SLIP: usize = 14;
pub const PC_W_LANDING: usize = 15;
pub const PC_W_PULL: usize = 16;
pub const PC_W_HEAT: usize = 17;
pub const PC_W_HOT: usize = 18;
pub const PC_W_OVERLOAD: usize = 19;
pub const PC_W_TOUCH: usize = 20;
pub const PC_W_CURRENT: usize = 21;
pub const PC_W_ROCKING: usize = 22;
pub const PC_W_CHANGE: usize = 23;
pub const PC_MAX_STEPS: usize = 24;
pub const PC_LEVELS: usize = 25;
pub const PC_CURRICULUM: usize = 26; // 0: every robot keeps its level
pub const PC_SPAWN: usize = 27;
pub const PC_STANCE_HEIGHT: usize = 28;
pub const PC_TARGETS: usize = 29; // nearest and farthest target: at the first level, then what the last adds
pub const PC_PUSH_CHANCE: usize = 33;
pub const PC_PUSH_SPEED: usize = 34;
pub const PC_RANGES: usize = 35; // RANDOMS × (low, high)
pub const PLANNER_CONFIG: usize = PC_RANGES + 2 * RANDOMS;

/// Share of the stall torque above which the servo's overload clock runs.
const OVERLOAD_SHARE: f32 = 0.8;
/// How far around a landing point the ground is judged, in m, and the height
/// difference over that distance that is still a good foothold (a 22° slope).
const LANDING_REACH: f32 = 0.010;
const LANDING_FREE: f32 = 0.004;
/// How far from the centre the ground's slope is read when a robot is placed, in m.
const STANCE_REACH: f32 = 0.1;

/// Gathers what one control step did. `bodies` per robot, of which every
/// `leg_bodies`-th is a foot.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
pub fn measure_kernel(
    config: &[f32],
    terrain_header: &[f32],
    heights: &[f32],
    terrain_index: &[u32],
    velocities: &[f32],
    anchors: &[f32],
    load: &[f32],
    walk_states: &[f32],
    control: &mut [f32],
    state: &mut [f32],
    count: u32,
    #[comptime] bodies: usize,
    #[comptime] leg_bodies: usize,
) {
    let env = ABSOLUTE_POS;
    if env < count as usize {
        let s0 = env * PLANNER_STATE;
        let sums = s0 + PS_SUMS;
        let c0 = env * CONTROL_COUNT;
        let dt = config[PC_DT];
        let grid = (terrain_header[TERRAIN_COLUMNS] as usize) * (terrain_header[TERRAIN_ROWS] as usize);
        let offset = (terrain_index[env] as usize) * grid;

        // -- Servos: heat, overload and current ------------------------------------
        let stall = control[c0 + CONTROL_STALL];
        let rated = config[PC_RATED];
        let mut current = 0.0f32;
        let mut heat = 0.0f32;
        for k in 0..JOINTS {
            let square = load[(env * JOINTS + k) * LOAD_FLOATS + LOAD_SQUARE];
            let torque = f32::sqrt(square);
            let share = square / (rated * rated);
            heat += share / (JOINTS as f32);
            let h = s0 + PS_HEAT + k;
            state[h] += (share - state[h]) * dt / config[PC_HEAT_TIME];
            let o = s0 + PS_OVERLOAD + k;
            if torque > OVERLOAD_SHARE * stall {
                state[o] += dt;
                state[sums + SUM_OVERLOAD] += 1.0;
            } else {
                state[o] = 0.0;
            }
            current += config[PC_IDLE_CURRENT] + torque / config[PC_TORQUE_PER_AMP];
        }
        state[sums + SUM_HEAT] += heat;
        state[s0 + PS_CURRENT] = current;
        state[sums + SUM_CURRENT] += f32::max(current - config[PC_REGULATOR], 0.0);
        let volts = state[s0 + PS_SUPPLY] - state[s0 + PS_SAG] * current;
        control[c0 + CONTROL_STALL] = state[s0 + PS_STALL] * volts / config[PC_NOMINAL_VOLTAGE];

        // -- Feet: slipping, and what they landed on ----------------------------------
        for leg in 0..LEGS {
            let a = (env * bodies + leg_bodies * (leg + 1)) * ANCHOR_FLOATS;
            let f = s0 + PS_FEET + 3 * leg;
            let down = anchors[a + 3] > 0.5;
            if down {
                // A foot that holds keeps its friction anchor; one that slips drags it along.
                let x = anchors[a];
                let y = anchors[a + 1];
                if state[f + 2] > 0.5 {
                    let dx = x - state[f];
                    let dy = y - state[f + 1];
                    state[sums + SUM_SLIP] += f32::min(f32::sqrt(dx * dx + dy * dy), 0.005);
                } else {
                    let (here, _n) = terrain_sample(terrain_header, heights, offset, x, y);
                    let mut worst = 0.0f32;
                    for k in 0..4u32 {
                        let mut ox = 0.0f32;
                        let mut oy = 0.0f32;
                        if k == 0 {
                            ox = LANDING_REACH;
                        }
                        if k == 1 {
                            ox = -LANDING_REACH;
                        }
                        if k == 2 {
                            oy = LANDING_REACH;
                        }
                        if k == 3 {
                            oy = -LANDING_REACH;
                        }
                        let (near, _m) = terrain_sample(terrain_header, heights, offset, x + ox, y + oy);
                        worst = f32::max(worst, f32::abs(near - here));
                    }
                    state[sums + SUM_LANDING] += f32::clamp((worst - LANDING_FREE) / LANDING_REACH, 0.0, 1.0);
                }
                state[f] = x;
                state[f + 1] = y;
                state[f + 2] = 1.0;
            } else {
                state[f + 2] = 0.0;
            }
        }

        // -- Body -----------------------------------------------------------------------
        let mut touching = anchors[env * bodies * ANCHOR_FLOATS + 3];
        for leg in 0..LEGS {
            touching = f32::max(touching, anchors[(env * bodies + leg_bodies * leg + 1) * ANCHOR_FLOATS + 3]);
        }
        state[sums + SUM_TOUCH] += touching;
        state[sums + SUM_PULL] += walk_states[env * WALK_FLOATS + ST_PULL];
        let v0 = env * (6 + JOINTS);
        state[sums + SUM_ROCKING] += velocities[v0 + 3] * velocities[v0 + 3] + velocities[v0 + 4] * velocities[v0 + 4];
    }
}

/// Copies the pose of `robot` to place number `at` of `trace`.
#[cube(launch)]
pub fn trace_kernel(poses: &[f32], trace: &mut [f32], robot: u32, at: u32) {
    let i = ABSOLUTE_POS;
    if i < 7 + JOINTS {
        trace[at as usize * (7 + JOINTS) + i] = poses[robot as usize * (7 + JOINTS) + i];
    }
}

/// Scores the decision every robot just carried out and prepares the next one.
/// With `init`, every robot starts an episode and nothing is scored.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
pub fn decide_kernel(
    config: &[f32],
    walk_config: &[f32],
    walk_initial: &[f32],
    control_initial: &[f32],
    stance: &[f32],
    terrain_header: &[f32],
    heights: &[f32],
    actions: &[f32],
    poses: &mut [f32],
    velocities: &mut [f32],
    anchors: &mut [f32],
    sent: &mut [f32],
    walk_states: &mut [f32],
    control: &mut [f32],
    terrain_index: &mut [u32],
    targets: &mut [f32],
    state: &mut [f32],
    rng: &mut [u32],
    previous_actions: &mut [f32],
    rewards: &mut [f32],
    dones: &mut [f32],
    finished: &mut [f32],
    final_poses: &mut [f32],
    observations: &mut [f32],
    scan_poses: &mut [f32],
    count: u32,
    #[comptime] bodies: usize,
    #[comptime] leg_bodies: usize,
    #[comptime] init: bool,
) {
    let env = ABSOLUTE_POS;
    if env < count as usize {
        let pose_len = 7 + JOINTS;
        let nv = 6 + JOINTS;
        let p0 = env * pose_len;
        let v0 = env * nv;
        let s0 = env * PLANNER_STATE;
        let w0 = env * WALK_FLOATS;
        let c0 = env * CONTROL_COUNT;
        let a0 = env * ACTIONS;
        let sums = s0 + PS_SUMS;
        let grid = (terrain_header[TERRAIN_COLUMNS] as usize) * (terrain_header[TERRAIN_ROWS] as usize);
        let half_x = terrain_header[TERRAIN_SIZE] * 0.5;
        let half_y = terrain_header[TERRAIN_SIZE + 1] * 0.5;
        let levels = config[PC_LEVELS];
        let mut seed = rng[env];

        for i in 0..pose_len {
            final_poses[p0 + i] = poses[p0 + i];
        }
        for i in 0..FINISHED_FLOATS {
            finished[env * FINISHED_FLOATS + i] = 0.0;
        }

        let mut reset = false;
        if init {
            reset = true;
        }
        let mut reward = 0.0f32;
        let mut done = 0.0f32;

        if !init {
            // -- Score the decision (planner-training.typ §5) ---------------------------
            let offset = (terrain_index[env] as usize) * grid;
            let x = poses[p0];
            let y = poses[p0 + 1];
            let (ground, _n) = terrain_sample(terrain_header, heights, offset, x, y);
            let orientation = Q4 { x: poses[p0 + 3], y: poses[p0 + 4], z: poses[p0 + 5], w: poses[p0 + 6] };
            let up = q_rotate(&orientation, &v3(0.0, 0.0, 1.0));
            let dx = targets[env * 3] - x;
            let dy = targets[env * 3 + 1] - y;
            let distance = f32::sqrt(dx * dx + dy * dy);
            let step = state[s0 + PS_STEP] + 1.0;
            state[s0 + PS_STEP] = step;
            state[s0 + PS_HEIGHT_SUM] += poses[p0 + 2] - ground;
            let progress = state[s0 + PS_DISTANCE] - distance;
            state[s0 + PS_DISTANCE] = distance;

            let mut change = 0.0f32;
            for k in 0..ACTIONS {
                let d = actions[a0 + k] - previous_actions[a0 + k];
                change += d * d / (ACTIONS as f32);
            }
            let mut hot = 0.0f32;
            let mut longest = 0.0f32;
            for k in 0..JOINTS {
                hot += f32::max(state[s0 + PS_HEAT + k] - 1.0, 0.0);
                longest = f32::max(longest, state[s0 + PS_OVERLOAD + k]);
            }
            let each = 1.0 / config[PC_CONTROL_STEPS];
            let mut terms = Array::<f32>::new(TERMS);
            terms[0] = config[PC_W_PROGRESS] * progress;
            terms[1] = 0.0;
            terms[2] = 0.0;
            terms[3] = -config[PC_W_SLIP] * state[sums + SUM_SLIP];
            terms[4] = -config[PC_W_LANDING] * state[sums + SUM_LANDING];
            terms[5] = -config[PC_W_PULL] * state[sums + SUM_PULL];
            terms[6] = -config[PC_W_HEAT] * state[sums + SUM_HEAT] * each;
            terms[7] = -config[PC_W_HOT] * f32::min(hot, 10.0);
            terms[8] = -config[PC_W_OVERLOAD] * state[sums + SUM_OVERLOAD] * each;
            terms[9] = -config[PC_W_TOUCH] * state[sums + SUM_TOUCH] * each;
            terms[10] = -config[PC_W_CURRENT] * state[sums + SUM_CURRENT] * each;
            terms[11] = -config[PC_W_ROCKING] * f32::min(state[sums + SUM_ROCKING] * each, 10.0);
            terms[12] = -config[PC_W_CHANGE] * change;

            let mut outcome = 0.0f32;
            // Not a number means the physics broke: count it as a fall.
            let fine = up.z > config[PC_FALL_UP] && distance < 100.0;
            if !fine || f32::abs(x) > half_x - 0.15 || f32::abs(y) > half_y - 0.15 || longest > config[PC_OVERLOAD_TIME] {
                // Fallen, off the edge, or a servo has shut itself down.
                for k in 0..TERMS {
                    terms[k] = 0.0; // the physics may have broken, and these with it
                }
                terms[2] = -config[PC_FALL_PENALTY];
                done = DONE_TERMINAL;
                outcome = 2.0;
            } else if distance < config[PC_GOAL_RADIUS] {
                terms[1] = config[PC_GOAL_BONUS];
                done = DONE_TERMINAL;
                outcome = 1.0;
            } else if step >= config[PC_MAX_STEPS] {
                done = DONE_TIME_OUT;
                outcome = 3.0;
            }
            for k in 0..TERMS {
                reward += terms[k];
                state[s0 + PS_TERMS + k] += terms[k];
            }
            state[s0 + PS_STEPS_TAKEN] += 1.0;
            state[s0 + PS_RETURN] += reward;

            if outcome > 0.0 {
                let f0 = env * FINISHED_FLOATS;
                finished[f0 + FINISHED_FLAG] = 1.0;
                finished[f0 + FINISHED_RETURN] = state[s0 + PS_RETURN];
                finished[f0 + FINISHED_STEPS] = step;
                finished[f0 + FINISHED_OUTCOME] = outcome;
                finished[f0 + FINISHED_MEAN_HEIGHT] = state[s0 + PS_HEIGHT_SUM] / step;
                finished[f0 + FINISHED_LEVEL] = terrain_index[env] as f32;

                if config[PC_CURRICULUM] > 0.5 {
                    let mut level = state[s0 + PS_LEVEL];
                    if outcome == 1.0 {
                        level += 1.0;
                        if level > levels - 0.5 {
                            // Through the last level: anywhere again, so easy ground is not forgotten.
                            let (next, u) = uniform(seed);
                            seed = next;
                            level = f32::floor(u * levels);
                        }
                    } else if outcome == 2.0 || distance > 0.5 * state[s0 + PS_START_DISTANCE] {
                        level = f32::max(level - 1.0, 0.0);
                    }
                    state[s0 + PS_LEVEL] = level;
                }
                reset = true;
            } else {
                // A shove now and then.
                let (n1, chance) = uniform(seed);
                let (n2, angle) = uniform(n1);
                let (n3, size) = uniform(n2);
                seed = n3;
                if chance < config[PC_PUSH_CHANCE] {
                    velocities[v0] += size * config[PC_PUSH_SPEED] * f32::cos(angle * 6.2831855);
                    velocities[v0 + 1] += size * config[PC_PUSH_SPEED] * f32::sin(angle * 6.2831855);
                }
            }
        }
        for i in 0..SUMS {
            state[sums + i] = 0.0;
        }
        rewards[env] = reward;
        dones[env] = done;

        if reset {
            // -- New episode ---------------------------------------------------------------
            let level = state[s0 + PS_LEVEL];
            let index = (state[s0 + PS_KIND] * levels + level) as u32;
            terrain_index[env] = index;
            let offset = (index as usize) * grid;

            // This robot's servos, supply, weight and ground.
            for i in 0..RANDOMS {
                let (next, u) = uniform(seed);
                seed = next;
                state[s0 + PS_RANDOM + i] = 2.0 * u - 1.0;
            }
            for i in 0..CONTROL_COUNT {
                control[c0 + i] = control_initial[i];
            }
            let stall = control_initial[CONTROL_STALL] * drawn(config, state[s0 + PS_RANDOM + RANDOM_STRENGTH], RANDOM_STRENGTH);
            state[s0 + PS_STALL] = stall;
            state[s0 + PS_SUPPLY] = drawn(config, state[s0 + PS_RANDOM + RANDOM_SUPPLY], RANDOM_SUPPLY);
            state[s0 + PS_SAG] = drawn(config, state[s0 + PS_RANDOM + RANDOM_SAG], RANDOM_SAG);
            state[s0 + PS_CURRENT] = 0.0;
            control[c0 + CONTROL_KP] = drawn(config, state[s0 + PS_RANDOM + RANDOM_KP], RANDOM_KP);
            control[c0 + CONTROL_KD] = drawn(config, state[s0 + PS_RANDOM + RANDOM_KD], RANDOM_KD);
            control[c0 + CONTROL_FRICTION] = drawn(config, state[s0 + PS_RANDOM + RANDOM_FRICTION], RANDOM_FRICTION);
            control[c0 + CONTROL_ARMATURE] = drawn(config, state[s0 + PS_RANDOM + RANDOM_ARMATURE], RANDOM_ARMATURE);
            control[c0 + CONTROL_DELAY] = f32::floor(drawn(config, state[s0 + PS_RANDOM + RANDOM_DELAY], RANDOM_DELAY) + 0.5);
            control[c0 + CONTROL_DEAD_BAND] = drawn(config, state[s0 + PS_RANDOM + RANDOM_DEAD_BAND], RANDOM_DEAD_BAND);
            control[c0 + CONTROL_STALL] = stall * state[s0 + PS_SUPPLY] / config[PC_NOMINAL_VOLTAGE];
            control[c0 + CONTROL_GRIP] = drawn(config, state[s0 + PS_RANDOM + RANDOM_GRIP], RANDOM_GRIP);
            control[c0 + CONTROL_BODY_MASS] = drawn(config, state[s0 + PS_RANDOM + RANDOM_BODY_MASS], RANDOM_BODY_MASS);
            control[c0 + CONTROL_LEG_MASS] = drawn(config, state[s0 + PS_RANDOM + RANDOM_LEG_MASS], RANDOM_LEG_MASS);

            // Where it stands: parallel to the ground across its stance, high
            // enough that no foot starts inside it.
            let (s1, ux) = uniform(seed);
            let (s2, uy) = uniform(s1);
            let (s3, uyaw) = uniform(s2);
            seed = s3;
            let x = (2.0 * ux - 1.0) * config[PC_SPAWN];
            let y = (2.0 * uy - 1.0) * config[PC_SPAWN];
            let yaw = uyaw * 6.2831855;
            let (centre, _a) = terrain_sample(terrain_header, heights, offset, x, y);
            let (east, _b) = terrain_sample(terrain_header, heights, offset, x + STANCE_REACH, y);
            let (west, _c) = terrain_sample(terrain_header, heights, offset, x - STANCE_REACH, y);
            let (north, _d) = terrain_sample(terrain_header, heights, offset, x, y + STANCE_REACH);
            let (south, _e) = terrain_sample(terrain_header, heights, offset, x, y - STANCE_REACH);
            let slope_x = (east - west) / (2.0 * STANCE_REACH);
            let slope_y = (north - south) / (2.0 * STANCE_REACH);
            let inv = 1.0 / f32::sqrt(slope_x * slope_x + slope_y * slope_y + 1.0);
            // The shortest turn from straight up to the ground's normal, after the yaw.
            let lean = q_normalize(&Q4 { x: slope_y * inv, y: -slope_x * inv, z: 0.0, w: 1.0 + inv });
            let turned = q_mul(&lean, &Q4 { x: 0.0, y: 0.0, z: f32::sin(0.5 * yaw), w: f32::cos(0.5 * yaw) });
            let mut rise = centre;
            let reach = v3(walk_config[CFG_REACH], 0.0, 0.0);
            for leg in 0..LEGS {
                let foot = q_rotate(&turned, &from_hip(walk_config, leg, &reach));
                let (h, _f) = terrain_sample(terrain_header, heights, offset, x + foot.x, y + foot.y);
                rise = f32::max(rise, h - slope_x * foot.x - slope_y * foot.y);
            }
            let tall = config[PC_STANCE_HEIGHT];
            poses[p0] = x - slope_x * inv * tall;
            poses[p0 + 1] = y - slope_y * inv * tall;
            poses[p0 + 2] = rise + inv * tall;
            poses[p0 + 3] = turned.x;
            poses[p0 + 4] = turned.y;
            poses[p0 + 5] = turned.z;
            poses[p0 + 6] = turned.w;
            for k in 0..JOINTS {
                poses[p0 + 7 + k] = stance[7 + k];
                sent[env * JOINTS * 2 + k] = stance[7 + k];
                sent[env * JOINTS * 2 + JOINTS + k] = stance[7 + k];
                state[s0 + PS_HEAT + k] = 0.0;
                state[s0 + PS_OVERLOAD + k] = 0.0;
            }
            for i in 0..nv {
                velocities[v0 + i] = 0.0;
            }
            for i in 0..bodies * ANCHOR_FLOATS {
                anchors[env * bodies * ANCHOR_FLOATS + i] = 0.0;
            }
            for i in 0..WALK_FLOATS {
                walk_states[w0 + i] = walk_initial[i];
            }
            for i in 0..3 * LEGS {
                state[s0 + PS_FEET + i] = 0.0;
            }

            // The target: farther as the level rises, well inside the terrain.
            let fraction = level / f32::max(levels - 1.0, 1.0);
            let near = config[PC_TARGETS] + fraction * config[PC_TARGETS + 2];
            let far = config[PC_TARGETS + 1] + fraction * config[PC_TARGETS + 3];
            let mut tx = 0.0f32;
            let mut ty = 0.0f32;
            let mut found = false;
            for _ in 0..16 {
                if !found {
                    let (n1, ua) = uniform(seed);
                    let (n2, ud) = uniform(n1);
                    seed = n2;
                    let d = near + ud * (far - near);
                    let cx = x + d * f32::cos(ua * 6.2831855);
                    let cy = y + d * f32::sin(ua * 6.2831855);
                    if f32::abs(cx) < half_x - 0.25 && f32::abs(cy) < half_y - 0.25 {
                        tx = cx;
                        ty = cy;
                        found = true;
                    }
                }
            }
            let (target_ground, _g) = terrain_sample(terrain_header, heights, offset, tx, ty);
            targets[env * 3] = tx;
            targets[env * 3 + 1] = ty;
            targets[env * 3 + 2] = target_ground;
            let dx = tx - poses[p0];
            let dy = ty - poses[p0 + 1];
            let start = f32::sqrt(dx * dx + dy * dy);
            state[s0 + PS_STEP] = 0.0;
            state[s0 + PS_RETURN] = 0.0;
            state[s0 + PS_DISTANCE] = start;
            state[s0 + PS_START_DISTANCE] = start;
            state[s0 + PS_HEIGHT_SUM] = 0.0;
        }
        for k in 0..ACTIONS {
            previous_actions[a0 + k] = if reset { 0.0f32 } else { actions[a0 + k] };
        }
        rng[env] = seed;

        // -- Observation of the (possibly new) state ------------------------------------
        let offset = (terrain_index[env] as usize) * grid;
        let o = env * PLANNER_OBSERVATION;
        let orientation = Q4 { x: poses[p0 + 3], y: poses[p0 + 4], z: poses[p0 + 5], w: poses[p0 + 6] };
        let x = poses[p0];
        let y = poses[p0 + 1];
        let z = poses[p0 + 2];
        let (ground, _g) = terrain_sample(terrain_header, heights, offset, x, y);
        // Heading frame: the robot's front (+x) flattened onto the ground.
        let front = q_rotate(&orientation, &v3(1.0, 0.0, 0.0));
        let flat = f32::max(f32::sqrt(front.x * front.x + front.y * front.y), 1e-6);
        let fx = front.x / flat;
        let fy = front.y / flat;

        let gravity = q_rotate_inverse(&orientation, &v3(0.0, 0.0, -1.0));
        observations[o + OBS_GRAVITY] = gravity.x;
        observations[o + OBS_GRAVITY + 1] = gravity.y;
        observations[o + OBS_GRAVITY + 2] = gravity.z;
        let turning = q_rotate_inverse(&orientation, &v3(velocities[v0 + 3], velocities[v0 + 4], velocities[v0 + 5]));
        observations[o + OBS_TURNING] = turning.x;
        observations[o + OBS_TURNING + 1] = turning.y;
        observations[o + OBS_TURNING + 2] = turning.z;
        observations[o + OBS_VELOCITY] = velocities[v0] * fx + velocities[v0 + 1] * fy;
        observations[o + OBS_VELOCITY + 1] = velocities[v0 + 1] * fx - velocities[v0] * fy;
        observations[o + OBS_VELOCITY + 2] = velocities[v0 + 2];
        observations[o + OBS_HEIGHT] = z - ground;
        let dx = targets[env * 3] - x;
        let dy = targets[env * 3 + 1] - y;
        let distance = f32::sqrt(dx * dx + dy * dy);
        let inv = 1.0 / f32::max(distance, 1e-6);
        observations[o + OBS_TARGET] = (dx * fx + dy * fy) * inv;
        observations[o + OBS_TARGET + 1] = (dy * fx - dx * fy) * inv;
        observations[o + OBS_TARGET + 2] = distance;
        for leg in 0..LEGS {
            let l = w0 + ST_LEGS + leg * LEG_FLOATS;
            let mut heat = 0.0f32;
            let mut overload = 0.0f32;
            for k in 0..3 {
                observations[o + OBS_FEET + 3 * leg + k] = walk_states[l + LEG_MEASURED + k];
                heat = f32::max(heat, state[s0 + PS_HEAT + LEG_JOINTS * leg + k]);
                overload = f32::max(overload, state[s0 + PS_OVERLOAD + LEG_JOINTS * leg + k]);
            }
            observations[o + OBS_CONTACTS + leg] = anchors[(env * bodies + leg_bodies * (leg + 1)) * ANCHOR_FLOATS + 3];
            observations[o + OBS_SWINGING + leg] = walk_states[l + LEG_SWINGING];
            observations[o + OBS_HEAT + leg] = heat;
            observations[o + OBS_OVERLOAD + leg] = overload;
        }
        let phase = walk_states[w0 + ST_PHASE] * 6.2831855;
        observations[o + OBS_PHASE] = f32::sin(phase);
        observations[o + OBS_PHASE + 1] = f32::cos(phase);
        observations[o + OBS_RIPPLE] = walk_states[w0 + ST_RIPPLE];
        for k in 0..3 {
            observations[o + OBS_WALKING + k] = walk_states[w0 + ST_VX + k];
        }
        for k in 0..ACTIONS {
            observations[o + OBS_ACTION + k] = previous_actions[a0 + k];
        }
        observations[o + OBS_CURRENT] = state[s0 + PS_CURRENT];
        for i in 0..RANDOMS {
            observations[o + OBS_RANDOM + i] = state[s0 + PS_RANDOM + i];
        }

        let c = env * SCAN_POSE;
        scan_poses[c] = x;
        scan_poses[c + 1] = y;
        scan_poses[c + 2] = z;
        scan_poses[c + 3] = fx;
        scan_poses[c + 4] = fy;
    }
}

/// The value that `draw`, −1 to 1, stands for in the range of `which`.
#[cube]
fn drawn(config: &[f32], draw: f32, which: usize) -> f32 {
    let low = config[PC_RANGES + 2 * which];
    let high = config[PC_RANGES + 2 * which + 1];
    low + 0.5 * (draw + 1.0) * (high - low)
}
