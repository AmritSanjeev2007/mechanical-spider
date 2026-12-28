//! The environment kernel: after each physics step, one GPU thread per
//! spider scores the step, ends and restarts episodes, and writes the next
//! observation. This is the "evaluate" kernel of `network/training.typ` §4.
//!
//! Everything here follows `network/goal.typ`: the task (§1), the
//! observation (§2) and the reward (§4).

use cubecl::prelude::*;

use crate::gpu_physics::kernel::{
    q_rotate, Q4, q_rotate_inverse, terrain_sample, v3, v_dot, ANCHOR_FLOATS, TERRAIN_COLUMNS, TERRAIN_ROWS,
    TERRAIN_SIZE,
};

/// Length of the body-and-task part of an observation (`goal.typ` §2).
pub const OBSERVATION: usize = 94;
/// Floats per environment describing where its height scan is taken:
/// head x, y, z and the heading direction (x, y).
pub const SCAN_POSE: usize = 5;

/// Per-environment episode state, in the `state` buffer.
pub const STATE_STEP: usize = 0;
pub const STATE_RETURN: usize = 1;
pub const STATE_DISTANCE: usize = 2;
pub const STATE_LEVEL: usize = 3;
pub const STATE_START_DISTANCE: usize = 4;
pub const STATE_HEIGHT_SUM: usize = 5;
pub const STATE_FLOATS: usize = 6;

/// Written for every environment every step, in the `finished` buffer:
/// whether an episode ended, and if so how it went.
pub const FINISHED_FLAG: usize = 0; // 1 if an episode ended on this step
pub const FINISHED_RETURN: usize = 1;
pub const FINISHED_STEPS: usize = 2;
pub const FINISHED_OUTCOME: usize = 3; // 1 success, 2 fall, 3 time-out
pub const FINISHED_MEAN_HEIGHT: usize = 4;
pub const FINISHED_LEVEL: usize = 5;
pub const FINISHED_FLOATS: usize = 6;

/// `done` values.
pub const DONE_NO: f32 = 0.0;
pub const DONE_TERMINAL: f32 = 1.0;
pub const DONE_TIME_OUT: f32 = 2.0;

/// Layout of the `config` buffer (see [`EnvConfig`](super::environment::EnvConfig)).
pub const CFG_HEIGHT_TARGET: usize = 0;
pub const CFG_HEIGHT_SIGMA: usize = 1;
pub const CFG_W_HEIGHT: usize = 2;
pub const CFG_W_PROGRESS: usize = 3;
pub const CFG_GOAL_RADIUS: usize = 4;
pub const CFG_GOAL_BONUS: usize = 5;
pub const CFG_W_EFFORT: usize = 6;
pub const CFG_W_SMOOTH: usize = 7;
pub const CFG_FALL_PENALTY: usize = 8;
pub const CFG_FALL_HEIGHT: usize = 9;
pub const CFG_FALL_COS_TILT: usize = 10;
pub const CFG_MAX_STEPS: usize = 11;
pub const CFG_LEVELS: usize = 12;
pub const CFG_FRICTION: usize = 13;
pub const CFG_SPAWN_RANGE: usize = 14;
pub const CFG_STANCE_HEIGHT: usize = 15;
pub const CFG_JOINT_NOISE: usize = 16;
pub const CFG_W_JOINT_SPEED: usize = 17;
pub const CFG_COUNT: usize = 18;

/// One step of a 32-bit xorshift generator.
#[cube]
fn xorshift(state: u32) -> u32 {
    let mut x = state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    x
}

/// Uniform in `[0, 1)` from a generator state; returns (new state, value).
#[cube]
pub fn uniform(state: u32) -> (u32, f32) {
    let next = xorshift(state);
    (next, ((next >> 8) as f32) / 16777216.0)
}

/// Scores the step every environment just took and prepares the next one.
///
/// With `init`, every environment is reset and only observed (used once,
/// before the first step).
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
pub fn env_kernel(
    config: &[f32],
    terrain_header: &[f32],
    heights: &[f32],
    stance: &[f32],
    feet: &[u32],
    actions: &[f32],
    effort: &[f32],
    poses: &mut [f32],
    velocities: &mut [f32],
    anchors: &mut [f32],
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
    #[comptime] dofs: usize,
    #[comptime] foot_count: usize,
    #[comptime] init: bool,
) {
    let env = ABSOLUTE_POS;
    if env < count as usize {
        let pose_len = 7 + dofs;
        let nv = 6 + dofs;
        let p0 = env * pose_len;
        let v0 = env * nv;
        let s0 = env * STATE_FLOATS;
        let grid = (terrain_header[TERRAIN_COLUMNS] as usize) * (terrain_header[TERRAIN_ROWS] as usize);
        let half_x = terrain_header[TERRAIN_SIZE] * 0.5;
        let half_y = terrain_header[TERRAIN_SIZE + 1] * 0.5;
        let max_steps = config[CFG_MAX_STEPS];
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
            // -- Score the step (goal.typ §4) -------------------------------
            let offset = (terrain_index[env] as usize) * grid;
            let head_x = poses[p0];
            let head_y = poses[p0 + 1];
            let (ground, normal) = terrain_sample(terrain_header, heights, offset, head_x, head_y);
            let height = poses[p0 + 2] - ground;
            let orientation = Q4 { x: poses[p0 + 3], y: poses[p0 + 4], z: poses[p0 + 5], w: poses[p0 + 6] };
            let up = q_rotate(&orientation, &v3(0.0, 0.0, 1.0));

            let dx = targets[env * 3] - head_x;
            let dy = targets[env * 3 + 1] - head_y;
            let distance = f32::sqrt(dx * dx + dy * dy);
            let step = state[s0 + STATE_STEP] + 1.0;
            state[s0 + STATE_STEP] = step;
            state[s0 + STATE_HEIGHT_SUM] += height;

            let error = (height - config[CFG_HEIGHT_TARGET]) / config[CFG_HEIGHT_SIGMA];
            let height_score = f32::exp(-error * error);
            let progress = state[s0 + STATE_DISTANCE] - distance;
            state[s0 + STATE_DISTANCE] = distance;
            let mut smooth = 0.0f32;
            for k in 0..dofs {
                let change = actions[env * dofs + k] - previous_actions[env * dofs + k];
                smooth += change * change;
            }
            // Flailing: fast joints cost, whatever the torque that drives them.
            let mut joint_speed = 0.0f32;
            for k in 0..dofs {
                let rate = velocities[v0 + 6 + k];
                joint_speed += rate * rate;
            }
            reward = config[CFG_W_HEIGHT] * height_score + config[CFG_W_PROGRESS] * progress
                - config[CFG_W_EFFORT] * effort[env]
                - config[CFG_W_SMOOTH] * smooth / (dofs as f32)
                - config[CFG_W_JOINT_SPEED] * joint_speed / (dofs as f32);

            let mut outcome = 0.0f32;
            if distance < config[CFG_GOAL_RADIUS] {
                // Arrived: the bonus, plus the height reward for the time left.
                reward += config[CFG_GOAL_BONUS] + config[CFG_W_HEIGHT] * (max_steps - step);
                done = DONE_TERMINAL;
                outcome = 1.0;
            } else if height < config[CFG_FALL_HEIGHT]
                || v_dot(&up, &normal) < config[CFG_FALL_COS_TILT]
                || f32::abs(head_x) > half_x - 0.5
                || f32::abs(head_y) > half_y - 0.5
            {
                reward -= config[CFG_FALL_PENALTY];
                done = DONE_TERMINAL;
                outcome = 2.0;
            } else if step >= max_steps {
                done = DONE_TIME_OUT;
                outcome = 3.0;
            }
            state[s0 + STATE_RETURN] += reward;

            if outcome > 0.0 {
                let f0 = env * FINISHED_FLOATS;
                finished[f0 + FINISHED_FLAG] = 1.0;
                finished[f0 + FINISHED_RETURN] = state[s0 + STATE_RETURN];
                finished[f0 + FINISHED_STEPS] = step;
                finished[f0 + FINISHED_OUTCOME] = outcome;
                finished[f0 + FINISHED_MEAN_HEIGHT] = state[s0 + STATE_HEIGHT_SUM] / step;
                finished[f0 + FINISHED_LEVEL] = state[s0 + STATE_LEVEL];

                // Curriculum: up a level after a success, down after a fall or
                // a time-out that got less than halfway.
                let levels = config[CFG_LEVELS];
                let mut level = state[s0 + STATE_LEVEL];
                if outcome == 1.0 {
                    level = f32::min(level + 1.0, levels - 1.0);
                } else if outcome == 2.0 || distance > 0.5 * state[s0 + STATE_START_DISTANCE] {
                    level = f32::max(level - 1.0, 0.0);
                }
                state[s0 + STATE_LEVEL] = level;
                reset = true;
            }
        }
        rewards[env] = reward;
        dones[env] = done;

        if reset {
            // -- New episode (goal.typ §1) ----------------------------------
            let level = state[s0 + STATE_LEVEL];
            let index = level as u32;
            terrain_index[env] = index;
            let offset = (index as usize) * grid;

            let spawn = config[CFG_SPAWN_RANGE];
            let (s1, ux) = uniform(seed);
            let (s2, uy) = uniform(s1);
            let (s3, uyaw) = uniform(s2);
            seed = s3;
            let x = (2.0 * ux - 1.0) * spawn;
            let y = (2.0 * uy - 1.0) * spawn;
            let yaw = uyaw * 6.2831855;
            let (ground, _n) = terrain_sample(terrain_header, heights, offset, x, y);

            poses[p0] = x;
            poses[p0 + 1] = y;
            poses[p0 + 2] = ground + config[CFG_STANCE_HEIGHT];
            poses[p0 + 3] = 0.0;
            poses[p0 + 4] = 0.0;
            poses[p0 + 5] = f32::sin(0.5 * yaw);
            poses[p0 + 6] = f32::cos(0.5 * yaw);
            for k in 0..dofs {
                let (next, u) = uniform(seed);
                seed = next;
                poses[p0 + 7 + k] = stance[7 + k] + (2.0 * u - 1.0) * config[CFG_JOINT_NOISE];
            }
            for i in 0..nv {
                velocities[v0 + i] = 0.0;
            }
            for i in 0..bodies * ANCHOR_FLOATS {
                anchors[env * bodies * ANCHOR_FLOATS + i] = 0.0;
            }

            // Target: farther as the level rises; resampled until it is well inside the terrain.
            let fraction = level / f32::max(config[CFG_LEVELS] - 1.0, 1.0);
            let near = 1.0 + fraction;
            let far = 2.0 + 6.0 * fraction;
            let mut tx = x;
            let mut ty = y;
            let mut found = false;
            for _ in 0..16 {
                if !found {
                    let (n1, ua) = uniform(seed);
                    let (n2, ud) = uniform(n1);
                    seed = n2;
                    let angle = ua * 6.2831855;
                    let d = near + ud * (far - near);
                    let cx = x + d * f32::cos(angle);
                    let cy = y + d * f32::sin(angle);
                    if f32::abs(cx) < half_x - 1.0 && f32::abs(cy) < half_y - 1.0 {
                        tx = cx;
                        ty = cy;
                        found = true;
                    }
                }
            }
            if !found {
                tx = 0.0;
                ty = 0.0;
            }
            let (target_ground, _m) = terrain_sample(terrain_header, heights, offset, tx, ty);
            targets[env * 3] = tx;
            targets[env * 3 + 1] = ty;
            targets[env * 3 + 2] = target_ground;
            let start = f32::sqrt((tx - x) * (tx - x) + (ty - y) * (ty - y));
            state[s0 + STATE_STEP] = 0.0;
            state[s0 + STATE_RETURN] = 0.0;
            state[s0 + STATE_DISTANCE] = start;
            state[s0 + STATE_START_DISTANCE] = start;
            state[s0 + STATE_HEIGHT_SUM] = 0.0;
            for k in 0..dofs {
                previous_actions[env * dofs + k] = 0.0;
            }
        } else {
            for k in 0..dofs {
                previous_actions[env * dofs + k] = actions[env * dofs + k];
            }
        }
        rng[env] = seed;

        // -- Observation of the (possibly new) state (goal.typ §2) ---------
        let offset = (terrain_index[env] as usize) * grid;
        let o0 = env * OBSERVATION;
        let orientation = Q4 { x: poses[p0 + 3], y: poses[p0 + 4], z: poses[p0 + 5], w: poses[p0 + 6] };
        let head_x = poses[p0];
        let head_y = poses[p0 + 1];
        let head_z = poses[p0 + 2];
        let (ground, _g) = terrain_sample(terrain_header, heights, offset, head_x, head_y);

        // Heading frame: the spider's front (-Y of the head) flattened onto the ground.
        let front = q_rotate(&orientation, &v3(0.0, -1.0, 0.0));
        let flat = f32::sqrt(front.x * front.x + front.y * front.y);
        let mut fx = 1.0f32;
        let mut fy = 0.0f32;
        if flat > 1e-6 {
            fx = front.x / flat;
            fy = front.y / flat;
        }
        // Left of the heading: (-fy, fx).

        let gravity = q_rotate_inverse(&orientation, &v3(0.0, 0.0, -1.0));
        observations[o0] = gravity.x;
        observations[o0 + 1] = gravity.y;
        observations[o0 + 2] = gravity.z;
        let vx = velocities[v0];
        let vy = velocities[v0 + 1];
        observations[o0 + 3] = vx * fx + vy * fy;
        observations[o0 + 4] = -vx * fy + vy * fx;
        observations[o0 + 5] = velocities[v0 + 2];
        let wx = velocities[v0 + 3];
        let wy = velocities[v0 + 4];
        observations[o0 + 6] = wx * fx + wy * fy;
        observations[o0 + 7] = -wx * fy + wy * fx;
        observations[o0 + 8] = velocities[v0 + 5];
        observations[o0 + 9] = head_z - ground;
        for k in 0..dofs {
            observations[o0 + 10 + k] = poses[p0 + 7 + k];
            observations[o0 + 10 + dofs + k] = velocities[v0 + 6 + k];
            observations[o0 + 10 + 2 * dofs + foot_count + k] = previous_actions[env * dofs + k];
        }
        for f in 0..foot_count {
            let body = feet[f] as usize;
            observations[o0 + 10 + 2 * dofs + f] = anchors[(env * bodies + body) * ANCHOR_FLOATS + 3];
        }
        let t0 = o0 + 10 + 3 * dofs + foot_count;
        let dx = targets[env * 3] - head_x;
        let dy = targets[env * 3 + 1] - head_y;
        let distance = f32::sqrt(dx * dx + dy * dy);
        let inv = 1.0 / f32::max(distance, 1e-6);
        observations[t0] = (dx * fx + dy * fy) * inv;
        observations[t0 + 1] = (-dx * fy + dy * fx) * inv;
        observations[t0 + 2] = f32::min(distance, 5.0);
        observations[t0 + 3] = config[CFG_FRICTION];

        let c0 = env * SCAN_POSE;
        scan_poses[c0] = head_x;
        scan_poses[c0 + 1] = head_y;
        scan_poses[c0 + 2] = head_z;
        scan_poses[c0 + 3] = fx;
        scan_poses[c0 + 4] = fy;
    }
}
