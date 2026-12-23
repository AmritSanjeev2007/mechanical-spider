//! The walking controller on the GPU: one thread per robot, from the
//! simulated state to 24 joint targets.
//!
//! It only gathers what the robot would sense and hands it to
//! [`walk_step`](super::controller::walk_step), the code the robot runs. The
//! simulation knows all of it exactly; noise and estimation come with the
//! training of the student network.

use cubecl::prelude::*;

use crate::gpu_physics::kernel::{q_rotate_inverse, v3, Q4, ANCHOR_FLOATS, TERRAIN_COLUMNS, TERRAIN_ROWS};

use super::controller::{walk_step, COMMAND_FLOATS, JOINTS, LEGS, STATE_FLOATS, ST_TARGETS};

/// Runs one control step for every robot.
///
/// * `commands[e * COMMAND_FLOATS ..]`, `states[e * STATE_FLOATS ..]`: see [`super::controller`];
/// * `poses`, `velocities`, `anchors`, `terrain_index`: the solver's state;
/// * `targets[e * JOINTS ..]`: written, the servos' targets in rad.
///
/// `first_foot` is the first leg's foot among the bodies and `foot_stride`
/// the bodies per leg.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
pub fn walk_kernel(
    config: &[f32],
    commands: &[f32],
    states: &mut [f32],
    poses: &[f32],
    velocities: &[f32],
    anchors: &[f32],
    terrain_header: &[f32],
    heights: &[f32],
    terrain_index: &[u32],
    targets: &mut [f32],
    count: u32,
    #[comptime] bodies: usize,
    #[comptime] first_foot: usize,
    #[comptime] foot_stride: usize,
    #[comptime] use_map: bool,
) {
    let env = ABSOLUTE_POS;
    if env < count as usize {
        let p0 = env * (7 + JOINTS);
        let v0 = env * (6 + JOINTS);
        let s0 = env * STATE_FLOATS;
        let position = v3(poses[p0], poses[p0 + 1], poses[p0 + 2]);
        let orientation = Q4 { x: poses[p0 + 3], y: poses[p0 + 4], z: poses[p0 + 5], w: poses[p0 + 6] };
        let gravity = q_rotate_inverse(&orientation, &v3(0.0, 0.0, -1.0));
        let velocity = q_rotate_inverse(&orientation, &v3(velocities[v0], velocities[v0 + 1], velocities[v0 + 2]));
        let map = (terrain_index[env] as usize) * (terrain_header[TERRAIN_COLUMNS] as usize) * (terrain_header[TERRAIN_ROWS] as usize);
        walk_step(
            config,
            commands,
            env * COMMAND_FLOATS,
            states,
            s0,
            poses,
            p0 + 7,
            anchors,
            (env * bodies + first_foot) * ANCHOR_FLOATS + 3, // the touching flag
            foot_stride * ANCHOR_FLOATS,
            &gravity,
            &velocity,
            use_map,
            terrain_header,
            heights,
            map,
            &position,
            &orientation,
        );
        for k in 0..LEGS * 3 {
            targets[env * JOINTS + k] = states[s0 + ST_TARGETS + k];
        }
    }
}
