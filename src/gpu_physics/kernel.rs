//! The CubeCL kernel: one GPU thread advances one spider by one policy step.
//!
//! It integrates the equations of motion of `gpu_physics/fbd.typ` for one
//! spider, working on the flat arrays of [`Topology`](super::topology::Topology)
//! in place of the ball tree, in `f32` throughout. Each sub-step:
//!
//! 1. forward kinematics: every body's frame and position from `q`;
//! 2. body motions: every body's velocity and bias acceleration, head first;
//! 3. contact forces: balls on the ground (updating each ball's friction
//!    anchor), legs on legs, and leg bones on the ground;
//! 4. joint torques: the command plus damping and limit springs;
//! 5. the mass matrix `M` and right-hand side, body part by body part;
//! 6. `q̈` from a Cholesky solve of `M q̈ = rhs`;
//! 7. semi-implicit Euler: `q̇` first, then `q` with the new `q̇`.
//!
//! All sub-steps of a policy step run inside one launch, so a spider's state
//! is loaded from GPU memory once and stored once per step.
//!
//! CubeCL notes: small structs ([`V3`], [`Q4`]) are passed by reference and
//! updated with `set_*` helpers, because the kernel language does not allow
//! reassigning a struct variable.

use cubecl::prelude::*;

use crate::gpu_physics::constants::BONE_GROUND_SAMPLES;

use super::topology::{BODY_COLLIDES, BODY_FLOATS, BODY_INTS, BODY_PARTS, BODY_RADIUS, DOF_FLOATS, PART_FLOATS};

/// Floats per ball in the anchor buffer: anchor point (3) and a touching flag.
pub const ANCHOR_FLOATS: usize = 4;

/// Layout of the `params` buffer.
pub const PARAM_GRAVITY: usize = 0; // 3 floats
pub const PARAM_FRICTION: usize = 3;
pub const PARAM_GROUND: usize = 4; // 1.0 = ground on
pub const PARAM_DT: usize = 5; // length of one sub-step, in s
pub const PARAM_CONTACT_STIFFNESS: usize = 6; // from here on, see PhysicsParams
pub const PARAM_CONTACT_DAMPING: usize = 7;
pub const PARAM_FRICTION_STIFFNESS: usize = 8;
pub const PARAM_FRICTION_DAMPING: usize = 9;
pub const PARAM_LEG_RADIUS: usize = 10;
pub const PARAM_LEG_STIFFNESS: usize = 11;
pub const PARAM_LEG_DAMPING: usize = 12;
pub const PARAM_LIMIT_STIFFNESS: usize = 13;
pub const PARAM_LIMIT_DAMPING: usize = 14;
pub const PARAM_JOINT_DAMPING: usize = 15;
pub const PARAM_CONTROL_STRIDE: usize = 16; // 0: one `control` for all, else each environment has its own
pub const PARAM_COUNT: usize = 17;

/// What the commands of a step mean.
pub const MODE_TORQUE: u32 = 0; // torques, in N·m
pub const MODE_PD: u32 = 1; // actions in [-1, 1], for a PD controller
pub const MODE_SERVO: u32 = 2; // target angles in rad, for the servo model

/// Layout of the `control` buffer: the PD controller's gains, once for all
/// environments or once for each (see [`PARAM_CONTROL_STRIDE`]).
/// Torque `τ = clamp(K_p (θ* − θ) − K_d θ̇, ±τ_max)`.
/// In [`MODE_SERVO`] it holds the [`ServoModel`](super::ServoModel) instead,
/// its gains in the same places.
pub const CONTROL_KP: usize = 0;
pub const CONTROL_KD: usize = 1;
pub const CONTROL_MAX_TORQUE: usize = 2;
pub const CONTROL_STALL: usize = 3; // N·m, at the supply voltage
pub const CONTROL_BACK_EMF: usize = 4; // N·m·s/rad
pub const CONTROL_MAX_DUTY: usize = 5;
pub const CONTROL_DEAD_BAND: usize = 6; // rad
pub const CONTROL_FRICTION: usize = 7; // N·m
pub const CONTROL_FRICTION_SPEED: usize = 8; // rad/s
pub const CONTROL_ARMATURE: usize = 9; // kg·m²; 0 without a servo
pub const CONTROL_DELAY: usize = 10; // sub-steps
pub const CONTROL_GRIP: usize = 11; // ground friction, as a share of `params[PARAM_FRICTION]`
pub const CONTROL_BODY_MASS: usize = 12; // mass of the head and what is fixed to it, as a share of the design's
pub const CONTROL_LEG_MASS: usize = 13; // the same for everything else
pub const CONTROL_COUNT: usize = 14;

/// Per joint in the `load` buffer, over the last servo step:
pub const LOAD_SQUARE: usize = 0; // mean of the motor torque squared, (N·m)²
pub const LOAD_PEAK: usize = 1; // largest motor torque, N·m
pub const LOAD_USE: usize = 2; // largest share of the available voltage used: how close to the torque–speed line
pub const LOAD_FLOATS: usize = 3;

/// Layout of the `terrain` header buffer.
pub const TERRAIN_COLUMNS: usize = 0;
pub const TERRAIN_ROWS: usize = 1;
pub const TERRAIN_CELL: usize = 2; // 2 floats
pub const TERRAIN_SIZE: usize = 4; // 2 floats
pub const TERRAIN_HEADER: usize = 6;

// -- Small vector and quaternion helpers ----------------------------------

#[derive(CubeType, Clone)]
pub struct V3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

#[derive(CubeType, Clone)]
pub struct Q4 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub w: f32,
}

#[cube]
pub fn v3(x: f32, y: f32, z: f32) -> V3 {
    V3 { x, y, z }
}

#[cube]
pub fn v_add(a: &V3, b: &V3) -> V3 {
    V3 { x: a.x + b.x, y: a.y + b.y, z: a.z + b.z }
}

#[cube]
pub fn v_sub(a: &V3, b: &V3) -> V3 {
    V3 { x: a.x - b.x, y: a.y - b.y, z: a.z - b.z }
}

#[cube]
pub fn v_scale(a: &V3, s: f32) -> V3 {
    V3 { x: a.x * s, y: a.y * s, z: a.z * s }
}

#[cube]
pub fn v_mul(a: &V3, b: &V3) -> V3 {
    V3 { x: a.x * b.x, y: a.y * b.y, z: a.z * b.z }
}

#[cube]
pub fn v_dot(a: &V3, b: &V3) -> f32 {
    a.x * b.x + a.y * b.y + a.z * b.z
}

#[cube]
pub fn v_cross(a: &V3, b: &V3) -> V3 {
    V3 { x: a.y * b.z - a.z * b.y, y: a.z * b.x - a.x * b.z, z: a.x * b.y - a.y * b.x }
}

#[cube]
pub fn v_copy(a: &V3) -> V3 {
    V3 { x: a.x, y: a.y, z: a.z }
}

#[cube]
pub fn v_set(a: &mut V3, b: &V3) {
    a.x = b.x;
    a.y = b.y;
    a.z = b.z;
}

#[cube]
pub fn v_load(a: &Array<f32>, i: usize) -> V3 {
    V3 { x: a[i], y: a[i + 1], z: a[i + 2] }
}

#[cube]
pub fn v_store(a: &mut Array<f32>, i: usize, v: &V3) {
    a[i] = v.x;
    a[i + 1] = v.y;
    a[i + 2] = v.z;
}

/// Unit vector along axis `code` (0 = X, 1 = Y, 2 = Z).
#[cube]
pub fn v_unit(code: u32) -> V3 {
    let x = if code == 0 { 1.0f32 } else { 0.0f32 };
    let y = if code == 1 { 1.0f32 } else { 0.0f32 };
    let z = if code == 2 { 1.0f32 } else { 0.0f32 };
    V3 { x, y, z }
}

#[cube]
pub fn q_load(a: &Array<f32>, i: usize) -> Q4 {
    Q4 { x: a[i], y: a[i + 1], z: a[i + 2], w: a[i + 3] }
}

#[cube]
pub fn q_store(a: &mut Array<f32>, i: usize, q: &Q4) {
    a[i] = q.x;
    a[i + 1] = q.y;
    a[i + 2] = q.z;
    a[i + 3] = q.w;
}

#[cube]
pub fn q_set(a: &mut Q4, b: &Q4) {
    a.x = b.x;
    a.y = b.y;
    a.z = b.z;
    a.w = b.w;
}

/// Hamilton product `a * b` (apply `b`, then `a`), as glam's `Quat * Quat`.
#[cube]
pub fn q_mul(a: &Q4, b: &Q4) -> Q4 {
    Q4 {
        x: a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        y: a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        z: a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        w: a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
    }
}

/// Rotates `v` by the unit quaternion `q`.
#[cube]
pub fn q_rotate(q: &Q4, v: &V3) -> V3 {
    let u = v3(q.x, q.y, q.z);
    let t = v_scale(&v_cross(&u, v), 2.0);
    v_add(&v_add(v, &v_scale(&t, q.w)), &v_cross(&u, &t))
}

/// Rotates `v` by the inverse of the unit quaternion `q`.
#[cube]
pub fn q_rotate_inverse(q: &Q4, v: &V3) -> V3 {
    let conjugate = Q4 { x: -q.x, y: -q.y, z: -q.z, w: q.w };
    q_rotate(&conjugate, v)
}

/// Rotation by `angle` about the unit axis `axis`.
#[cube]
pub fn q_axis_angle(axis: &V3, angle: f32) -> Q4 {
    let half = angle * 0.5;
    let s = f32::sin(half);
    Q4 { x: axis.x * s, y: axis.y * s, z: axis.z * s, w: f32::cos(half) }
}

/// Rotation by the rotation vector `v` (axis times angle), as glam's
/// `Quat::from_scaled_axis`.
#[cube]
pub fn q_scaled_axis(v: &V3) -> Q4 {
    let angle = f32::sqrt(v_dot(v, v));
    let mut q = Q4 { x: 0.0, y: 0.0, z: 0.0, w: 1.0 };
    if angle > 0.0 {
        let r = q_axis_angle(&v_scale(v, 1.0 / angle), angle);
        q_set(&mut q, &r);
    }
    q
}

#[cube]
pub fn q_normalize(q: &Q4) -> Q4 {
    let inv = 1.0 / f32::sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
    Q4 { x: q.x * inv, y: q.y * inv, z: q.z * inv, w: q.w * inv }
}

/// `I v` for an inertia that is `diagonal` in the frame `frame`:
/// `R diag(d) Rᵀ v`.
#[cube]
pub fn inertia_times(frame: &Q4, diagonal: &V3, v: &V3) -> V3 {
    let local = q_rotate_inverse(frame, v);
    q_rotate(frame, &v_mul(diagonal, &local))
}

// -- Terrain ------------------------------------------------------------------

/// Bilinear height and exact normal of the height field at `(x, y)`, as
/// `HeightField::height` and `HeightField::normal`. Returns (height, normal).
/// `offset` is where this terrain's heights start in `heights`, which may
/// hold several terrains of the same grid one after another.
#[cube]
pub fn terrain_sample(header: &[f32], heights: &[f32], offset: usize, x: f32, y: f32) -> (f32, V3) {
    let columns = header[TERRAIN_COLUMNS];
    let rows = header[TERRAIN_ROWS];
    let cell_x = header[TERRAIN_CELL];
    let cell_y = header[TERRAIN_CELL + 1];
    let half_x = header[TERRAIN_SIZE] * 0.5;
    let half_y = header[TERRAIN_SIZE + 1] * 0.5;

    let gx = f32::clamp((x + half_x) / cell_x, 0.0, columns - 1.0);
    let gy = f32::clamp((y + half_y) / cell_y, 0.0, rows - 1.0);
    let column = f32::min(f32::floor(gx), columns - 2.0);
    let row = f32::min(f32::floor(gy), rows - 2.0);
    let u = gx - column;
    let v = gy - row;

    let width = columns as usize;
    let i00 = offset + (row as usize) * width + (column as usize);
    let h00 = heights[i00];
    let h10 = heights[i00 + 1];
    let h01 = heights[i00 + width];
    let h11 = heights[i00 + width + 1];

    let bottom = h00 + (h10 - h00) * u;
    let top = h01 + (h11 - h01) * u;
    let height = bottom + (top - bottom) * v;

    let mut dx = 0.0;
    let mut dy = 0.0;
    if f32::abs(x) <= half_x {
        dx = ((h10 - h00) * (1.0 - v) + (h11 - h01) * v) / cell_x;
    }
    if f32::abs(y) <= half_y {
        dy = ((h01 - h00) * (1.0 - u) + (h11 - h10) * u) / cell_y;
    }
    let inv = 1.0 / f32::sqrt(dx * dx + dy * dy + 1.0);
    (height, v3(-dx * inv, -dy * inv, inv))
}

/// How far a sphere of `radius` at `centre` sinks into the terrain
/// (`fbd.typ`, "Probing the ground"). The deepest of five contacts wins:
///
/// * the ground under the centre, taken as its tangent plane. A plane read off
///   one grid cell says nothing about the ground beyond that cell, so when the
///   sphere is large or high enough to touch the plane outside it, the ground
///   straight below counts as a point instead;
/// * four points of the ground around it (`+x`, `-x`, `+y`, `-y`, at 0.7 of the
///   radius). Ground that rises above the centre there is a wall, touched at
///   the centre's height.
///
/// Returns (depth, normal, point), with `point` where it touches.
#[cube]
pub fn ground_probe(header: &[f32], heights: &[f32], offset: usize, centre: &V3, radius: f32) -> (f32, V3, V3) {
    let cell = f32::min(header[TERRAIN_CELL], header[TERRAIN_CELL + 1]);
    let (below, normal) = terrain_sample(header, heights, offset, centre.x, centre.y);
    let gap = centre.z - below;
    let across = f32::sqrt(f32::max(1.0 - normal.z * normal.z, 0.0));
    let mut best_depth = radius - gap;
    let mut best_normal = v3(0.0, 0.0, 1.0);
    if gap * normal.z * across <= cell {
        best_depth = radius - gap * normal.z;
        v_set(&mut best_normal, &normal);
    }
    let out = 0.7 * radius;
    for k in 0..4u32 {
        let mut dx = 0.0;
        let mut dy = 0.0;
        if k == 0 {
            dx = out;
        }
        if k == 1 {
            dx = -out;
        }
        if k == 2 {
            dy = out;
        }
        if k == 3 {
            dy = -out;
        }
        let (height, _normal) = terrain_sample(header, heights, offset, centre.x + dx, centre.y + dy);
        let up = f32::max(centre.z - height, 0.0);
        let distance = f32::sqrt(out * out + up * up);
        let depth = radius - distance;
        if depth > best_depth {
            best_depth = depth;
            let away = v3(-dx / distance, -dy / distance, up / distance);
            v_set(&mut best_normal, &away);
        }
    }
    let best_point = v_add(centre, &v_scale(&best_normal, best_depth - radius));
    (best_depth, best_normal, best_point)
}

// -- The kernel -----------------------------------------------------------------

/// Advances every environment by `substeps` sub-steps of `params[PARAM_DT]`.
///
/// Per environment `e`, with `B` bodies and `D` degrees of freedom:
/// * `poses[e * (7 + D) ..]`: head position, orientation (x, y, z, w), joint angles;
/// * `velocities[e * (6 + D) ..]`: head linear and angular velocity, joint rates;
/// * `anchors[e * B * 4 ..]`: per ball, friction anchor and touching flag;
/// * `commands[e * D ..]`: per joint, what `mode` says: a torque in N·m, an
///   action in `[-1, 1]` that a PD controller turns into a torque at every
///   sub-step (see [`CONTROL_KP`]), or a target angle for the servo model;
/// * `sent[e * 2D ..]`: the target angles of the last two servo steps, newest
///   first, for the servos' delay;
/// * `terrain_index[e]`: which terrain of `heights` the environment stands on;
/// * `effort[e]`: the mean of `(τ / τ_max)²` over joints and sub-steps, for
///   the effort penalty (0 when the commands are torques);
/// * `load[e * D * 3 ..]`: written with servos: how hard each worked, see
///   [`LOAD_SQUARE`].
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
pub fn step_kernel(
    topo_f: &[f32],
    topo_u: &[u32],
    params: &[f32],
    control: &[f32],
    terrain_header: &[f32],
    heights: &[f32],
    terrain_index: &[u32],
    commands: &[f32],
    poses: &mut [f32],
    velocities: &mut [f32],
    anchors: &mut [f32],
    effort: &mut [f32],
    sent: &mut [f32],
    load: &mut [f32],
    count: u32,
    #[comptime] bodies: usize,
    #[comptime] dofs: usize,
    #[comptime] substeps: usize,
    #[comptime] mode: u32,
) {
    let env = ABSOLUTE_POS;
    if env < count as usize {
        let nv = 6 + dofs; // generalized velocity length
        let pose_len = 7 + dofs;
        let dof_floats_at = bodies * BODY_FLOATS;
        let dof_ints_at = bodies * BODY_INTS;

        // -- Load this environment's state ----------------------------------
        let mut q = Array::<f32>::new(7 + dofs);
        let mut qd = Array::<f32>::new(6 + dofs);
        let mut anchor = Array::<f32>::new(bodies * ANCHOR_FLOATS);
        for i in 0..pose_len {
            q[i] = poses[env * pose_len + i];
        }
        for i in 0..nv {
            qd[i] = velocities[env * nv + i];
        }
        for i in 0..bodies * ANCHOR_FLOATS {
            anchor[i] = anchors[env * bodies * ANCHOR_FLOATS + i];
        }

        let gravity = v3(params[PARAM_GRAVITY], params[PARAM_GRAVITY + 1], params[PARAM_GRAVITY + 2]);
        let mine = env * (params[PARAM_CONTROL_STRIDE] as usize); // where this environment's control starts
        let friction = params[PARAM_FRICTION] * control[mine + CONTROL_GRIP];
        let ground_on = params[PARAM_GROUND] > 0.5;
        let dt = params[PARAM_DT];
        let terrain_offset = (terrain_index[env] as usize)
            * (terrain_header[TERRAIN_COLUMNS] as usize)
            * (terrain_header[TERRAIN_ROWS] as usize);
        let kp = control[mine + CONTROL_KP];
        let kd = control[mine + CONTROL_KD];
        let max_torque = control[mine + CONTROL_MAX_TORQUE];
        let mut effort_sum = 0.0f32;
        let contact_stiffness = params[PARAM_CONTACT_STIFFNESS];
        let contact_damping = params[PARAM_CONTACT_DAMPING];
        let friction_stiffness = params[PARAM_FRICTION_STIFFNESS];
        let friction_damping = params[PARAM_FRICTION_DAMPING];
        let leg_radius = params[PARAM_LEG_RADIUS];
        if mode == MODE_SERVO {
            for i in 0..dofs * LOAD_FLOATS {
                load[env * dofs * LOAD_FLOATS + i] = 0.0;
            }
        }

        // Scratch space, reused every sub-step.
        let mut frame = Array::<f32>::new(bodies * 4);
        let mut position = Array::<f32>::new(bodies * 3);
        let mut axis = Array::<f32>::new(dofs * 3);
        let mut origin_velocity = Array::<f32>::new(bodies * 3);
        let mut origin_bias = Array::<f32>::new(bodies * 3);
        let mut omega = Array::<f32>::new(bodies * 3);
        let mut omega_bias = Array::<f32>::new(bodies * 3);
        let mut contact = Array::<f32>::new(bodies * 3);
        let mut mass = Array::<f32>::new((6 + dofs) * (6 + dofs));
        let mut rhs = Array::<f32>::new(6 + dofs);
        // One body's Jacobian columns: index, axis, pivot, and whether it slides.
        let mut col_index = Array::<u32>::new(6 + dofs);
        let mut col_axis = Array::<f32>::new((6 + dofs) * 3);
        let mut col_pivot = Array::<f32>::new((6 + dofs) * 3);
        let mut col_slides = Array::<u32>::new(6 + dofs);
        // Those columns evaluated for one body part: J_v, J_ω and I J_ω.
        let mut col_lin = Array::<f32>::new((6 + dofs) * 3);
        let mut col_ang = Array::<f32>::new((6 + dofs) * 3);
        let mut col_iang = Array::<f32>::new((6 + dofs) * 3);

        for substep in 0..substeps {
            // -- 1. Forward kinematics --------------------------------------
            for i in 0..3 {
                position[i] = q[i];
            }
            for i in 0..4 {
                frame[i] = q[3 + i];
            }
            for b in 1..bodies {
                let parent = topo_u[b * BODY_INTS] as usize;
                let first = topo_u[b * BODY_INTS + 1] as usize;
                let own = topo_u[b * BODY_INTS + 2] as usize;
                let rest = q_load_slice(topo_f, b * BODY_FLOATS);
                let mut f = q_mul(&q_load(&frame, parent * 4), &rest);
                for j in 0..own {
                    let k = first + j;
                    let unit = v_unit(topo_u[dof_ints_at + k]);
                    // The axis is taken in the frame left by this ball's earlier rotations.
                    v_store(&mut axis, k * 3, &q_rotate(&f, &unit));
                    let turned = q_mul(&f, &q_axis_angle(&unit, q[7 + k]));
                    q_set(&mut f, &turned);
                }
                q_store(&mut frame, b * 4, &f);
                let length = topo_f[b * BODY_FLOATS + 4];
                let bone = q_rotate(&f, &v3(0.0, length, 0.0));
                let placed = v_add(&v_load(&position, parent * 3), &bone);
                v_store(&mut position, b * 3, &placed);
            }

            // -- 2. Body motions --------------------------------------------
            // A body's origin is its parent's position (the pivot); the head's is its own.
            for i in 0..3 {
                origin_velocity[i] = qd[i];
                omega[i] = qd[3 + i];
                origin_bias[i] = 0.0;
                omega_bias[i] = 0.0;
            }
            for b in 1..bodies {
                let parent = topo_u[b * BODY_INTS] as usize;
                let first = topo_u[b * BODY_INTS + 1] as usize;
                let own = topo_u[b * BODY_INTS + 2] as usize;
                let pivot = v_load(&position, parent * 3);
                let arm = v_sub(&pivot, &body_origin(&position, topo_u, parent));
                let w_p = v_load(&omega, parent * 3);
                let wb_p = v_load(&omega_bias, parent * 3);

                let velocity = v_add(&v_load(&origin_velocity, parent * 3), &v_cross(&w_p, &arm));
                let bias = v_add(
                    &v_add(&v_load(&origin_bias, parent * 3), &v_cross(&wb_p, &arm)),
                    &v_cross(&w_p, &v_cross(&w_p, &arm)),
                );
                v_store(&mut origin_velocity, b * 3, &velocity);
                v_store(&mut origin_bias, b * 3, &bias);

                let mut w = v_copy(&w_p);
                let mut wb = v_copy(&wb_p);
                for j in 0..own {
                    let k = first + j;
                    let spin = v_scale(&v_load(&axis, k * 3), qd[6 + k]);
                    // The axis is carried around by everything turning before it.
                    let new_wb = v_add(&wb, &v_cross(&w, &spin));
                    v_set(&mut wb, &new_wb);
                    let new_w = v_add(&w, &spin);
                    v_set(&mut w, &new_w);
                }
                v_store(&mut omega, b * 3, &w);
                v_store(&mut omega_bias, b * 3, &wb);
            }

            // -- 3. Contact forces ------------------------------------------
            for b in 0..bodies {
                let p = v_load(&position, b * 3);
                let mut force = v3(0.0, 0.0, 0.0);
                let a = b * ANCHOR_FLOATS;
                if ground_on {
                    let arm = v_sub(&p, &body_origin(&position, topo_u, b));
                    let velocity = v_add(&v_load(&origin_velocity, b * 3), &v_cross(&v_load(&omega, b * 3), &arm));
                    // `surface` is the touch-down point friction is measured from.
                    let radius = topo_f[b * BODY_FLOATS + BODY_RADIUS];
                    let (depth, normal, surface) = ground_probe(terrain_header, heights, terrain_offset, &p, radius);
                    if depth <= 0.0 {
                        anchor[a + 3] = 0.0;
                    } else {
                        let sinking = -v_dot(&velocity, &normal);
                        let push = f32::max(contact_stiffness * depth + contact_damping * sinking, 0.0);
                        if anchor[a + 3] < 0.5 {
                            v_store(&mut anchor, a, &surface);
                            anchor[a + 3] = 1.0;
                        }
                        let offset = v_sub(&surface, &v_load(&anchor, a));
                        let slide = v_sub(&offset, &v_scale(&normal, v_dot(&offset, &normal)));
                        let slide_speed = v_sub(&velocity, &v_scale(&normal, v_dot(&velocity, &normal)));
                        let mut grip =
                            v_sub(&v_scale(&slide, -friction_stiffness), &v_scale(&slide_speed, friction_damping));
                        let limit = friction * push;
                        let length = f32::sqrt(v_dot(&grip, &grip));
                        if length > limit {
                            let capped = v_scale(&grip, limit / length);
                            v_set(&mut grip, &capped);
                            // Slipping: the anchor follows, so the spring holds at the limit.
                            v_store(&mut anchor, a, &v_add(&surface, &v_scale(&grip, 1.0 / friction_stiffness)));
                        }
                        let total = v_add(&grip, &v_scale(&normal, push));
                        v_set(&mut force, &total);
                    }
                }
                v_store(&mut contact, b * 3, &force);
            }

            // -- 3b. Contact between the legs ---------------------------------
            // Every bone that collides is a capsule from its parent ball to its ball.
            for b1 in 1..bodies {
                let pa = topo_u[b1 * BODY_INTS] as usize;
                if topo_u[b1 * BODY_INTS + BODY_COLLIDES] != 0 {
                    for b2 in b1 + 1..bodies {
                        let pb = topo_u[b2 * BODY_INTS] as usize;
                        if topo_u[b2 * BODY_INTS + BODY_COLLIDES] != 0 && pa != b2 && pb != b1 && pa != pb {
                            let p1 = v_load(&position, pa * 3);
                            let q1 = v_load(&position, b1 * 3);
                            let p2 = v_load(&position, pb * 3);
                            let q2 = v_load(&position, b2 * 3);
                            let (s, t) = closest_points_on_segments(&p1, &q1, &p2, &q2);
                            let c1 = v_add(&p1, &v_scale(&v_sub(&q1, &p1), s));
                            let c2 = v_add(&p2, &v_scale(&v_sub(&q2, &p2), t));
                            let gap = v_sub(&c1, &c2);
                            let distance = f32::sqrt(v_dot(&gap, &gap));
                            if distance < 2.0 * leg_radius && distance > 1e-6 {
                                let normal = v_scale(&gap, 1.0 / distance);
                                // A bone's origin is its parent ball, so this is the velocity of c on it.
                                let v1 = v_add(&v_load(&origin_velocity, b1 * 3), &v_cross(&v_load(&omega, b1 * 3), &v_sub(&c1, &p1)));
                                let v2 = v_add(&v_load(&origin_velocity, b2 * 3), &v_cross(&v_load(&omega, b2 * 3), &v_sub(&c2, &p2)));
                                let closing = -v_dot(&normal, &v_sub(&v1, &v2));
                                let push = f32::max(
                                    params[PARAM_LEG_STIFFNESS] * (2.0 * leg_radius - distance) + params[PARAM_LEG_DAMPING] * closing,
                                    0.0,
                                );
                                let force = v_scale(&normal, push);
                                let new_pa = v_add(&v_load(&contact, pa * 3), &v_scale(&force, 1.0 - s));
                                v_store(&mut contact, pa * 3, &new_pa);
                                let new_b1 = v_add(&v_load(&contact, b1 * 3), &v_scale(&force, s));
                                v_store(&mut contact, b1 * 3, &new_b1);
                                let new_pb = v_sub(&v_load(&contact, pb * 3), &v_scale(&force, 1.0 - t));
                                v_store(&mut contact, pb * 3, &new_pb);
                                let new_b2 = v_sub(&v_load(&contact, b2 * 3), &v_scale(&force, t));
                                v_store(&mut contact, b2 * 3, &new_b2);
                            }
                        }
                    }
                }
            }

            // -- 3c. Leg bones on the ground -----------------------------------
            // Each bone that collides is a capsule, probed at evenly spaced points.
            if ground_on {
                for b in 1..bodies {
                    let pa = topo_u[b * BODY_INTS] as usize;
                    if topo_u[b * BODY_INTS + BODY_COLLIDES] != 0 {
                        let start = v_load(&position, pa * 3);
                        let end = v_load(&position, b * 3);
                        for j in 0..BONE_GROUND_SAMPLES {
                            let s = (j + 1) as f32 / (BONE_GROUND_SAMPLES + 1) as f32;
                            let point = v_add(&start, &v_scale(&v_sub(&end, &start), s));
                            let (depth, normal, _touch) =
                                ground_probe(terrain_header, heights, terrain_offset, &point, leg_radius);
                            if depth > 0.0 {
                                // A bone's origin is its parent ball.
                                let velocity = v_add(
                                    &v_load(&origin_velocity, b * 3),
                                    &v_cross(&v_load(&omega, b * 3), &v_sub(&point, &start)),
                                );
                                let push = f32::max(
                                    contact_stiffness * depth - contact_damping * v_dot(&velocity, &normal),
                                    0.0,
                                );
                                // Friction: a damper along the surface, capped by Coulomb's limit.
                                let slide_speed = v_sub(&velocity, &v_scale(&normal, v_dot(&velocity, &normal)));
                                let mut grip = v_scale(&slide_speed, -friction_damping);
                                let limit = friction * push;
                                let length = f32::sqrt(v_dot(&grip, &grip));
                                if length > limit {
                                    let capped = v_scale(&grip, limit / length);
                                    v_set(&mut grip, &capped);
                                }
                                let force = v_add(&grip, &v_scale(&normal, push));
                                let new_pa = v_add(&v_load(&contact, pa * 3), &v_scale(&force, 1.0 - s));
                                v_store(&mut contact, pa * 3, &new_pa);
                                let new_b = v_add(&v_load(&contact, b * 3), &v_scale(&force, s));
                                v_store(&mut contact, b * 3, &new_b);
                            }
                        }
                    }
                }
            }

            // -- 4 and 5. Mass matrix and right-hand side -------------------
            for i in 0..nv * nv {
                mass[i] = 0.0;
            }
            for i in 0..6 {
                rhs[i] = 0.0;
            }
            for k in 0..dofs {
                // Joint torque: command, damping, and the limit spring.
                let angle = q[7 + k];
                let rate = qd[6 + k];
                let low = topo_f[dof_floats_at + k * DOF_FLOATS];
                let high = topo_f[dof_floats_at + k * DOF_FLOATS + 1];
                let overshoot = angle - f32::clamp(angle, low, high);
                let mut limit = 0.0;
                if overshoot != 0.0 {
                    limit = -params[PARAM_LIMIT_STIFFNESS] * overshoot - params[PARAM_LIMIT_DAMPING] * rate;
                }
                let mut command = commands[env * dofs + k];
                if mode == MODE_PD {
                    // Action -> target angle across the joint's range -> PD torque.
                    let target = 0.5 * (low + high) + command * 0.5 * (high - low);
                    let torque = f32::clamp(kp * (target - angle) - kd * rate, -max_torque, max_torque);
                    effort_sum += (torque / max_torque) * (torque / max_torque);
                    command = torque;
                }
                if mode == MODE_SERVO {
                    // The target sent `delay` sub-steps ago (at most two steps).
                    let delay = control[mine + CONTROL_DELAY];
                    let now = substep as f32;
                    if now < delay {
                        command = sent[env * dofs * 2 + k];
                    }
                    if now + (substeps as f32) < delay {
                        command = sent[env * dofs * 2 + dofs + k];
                    }
                    let mut error = command - angle;
                    if f32::abs(error) < control[mine + CONTROL_DEAD_BAND] {
                        error = 0.0;
                    }
                    let most = control[mine + CONTROL_MAX_DUTY];
                    let duty = f32::clamp(kp * error - kd * rate, -most, most);
                    let stall = control[mine + CONTROL_STALL];
                    let motor = stall * duty - control[mine + CONTROL_BACK_EMF] * rate;
                    let friction_share = f32::clamp(rate / control[mine + CONTROL_FRICTION_SPEED], -1.0, 1.0);
                    command = motor - control[mine + CONTROL_FRICTION] * friction_share;

                    effort_sum += (motor / max_torque) * (motor / max_torque);
                    let l = (env * dofs + k) * LOAD_FLOATS;
                    load[l + LOAD_SQUARE] += motor * motor / (substeps as f32);
                    load[l + LOAD_PEAK] = f32::max(load[l + LOAD_PEAK], f32::abs(motor));
                    load[l + LOAD_USE] = f32::max(load[l + LOAD_USE], f32::abs(duty) / most);
                    // The rotor, seen through the gears.
                    mass[(6 + k) * nv + 6 + k] = control[mine + CONTROL_ARMATURE];
                }
                rhs[6 + k] = command - params[PARAM_JOINT_DAMPING] * rate + limit;
            }

            for b in 0..bodies {
                // Columns that move body b: its own and its ancestors' joints, then the head's 6.
                let mut columns = 0usize;
                let mut c = b;
                for _ in 0..bodies {
                    if c != 0 {
                        let parent = topo_u[c * BODY_INTS] as usize;
                        let first = topo_u[c * BODY_INTS + 1] as usize;
                        let own = topo_u[c * BODY_INTS + 2] as usize;
                        for j in 0..own {
                            let k = first + j;
                            col_index[columns] = (6 + k) as u32;
                            col_slides[columns] = 0u32;
                            for i in 0..3 {
                                col_axis[columns * 3 + i] = axis[k * 3 + i];
                                col_pivot[columns * 3 + i] = position[parent * 3 + i];
                            }
                            columns += 1;
                        }
                        c = parent;
                    }
                }
                for i in 0..6 {
                    let unit = v_unit((i % 3) as u32);
                    col_index[columns] = i as u32;
                    col_slides[columns] = if i < 3 { 1u32 } else { 0u32 };
                    v_store(&mut col_axis, columns * 3, &unit);
                    for j in 0..3 {
                        col_pivot[columns * 3 + j] = position[j];
                    }
                    columns += 1;
                }

                let f = q_load(&frame, b * 4);
                let w = v_load(&omega, b * 3);
                let wb = v_load(&omega_bias, b * 3);
                let origin = body_origin(&position, topo_u, b);
                let p = v_load(&position, b * 3);

                // Two parts: the ball itself, and the stick from its parent (none for the head).
                for part in 0..2 {
                    let at = b * BODY_FLOATS + BODY_PARTS + part * PART_FLOATS;
                    let share = if b == 0 { control[mine + CONTROL_BODY_MASS] } else { control[mine + CONTROL_LEG_MASS] };
                    let m = topo_f[at] * share;
                    if m > 0.0 {
                        let diagonal = v3(topo_f[at + 1] * share, topo_f[at + 2] * share, topo_f[at + 3] * share);
                        let offset = v3(topo_f[at + 4], topo_f[at + 5], topo_f[at + 6]);
                        let center = v_add(&p, &q_rotate(&f, &offset));

                        for a in 0..columns {
                            let ax = v_load(&col_axis, a * 3);
                            let mut lin = v_copy(&ax);
                            let mut ang = v3(0.0, 0.0, 0.0);
                            if col_slides[a] == 0u32 {
                                let l = v_cross(&ax, &v_sub(&center, &v_load(&col_pivot, a * 3)));
                                v_set(&mut lin, &l);
                                v_set(&mut ang, &ax);
                            }
                            v_store(&mut col_lin, a * 3, &lin);
                            v_store(&mut col_ang, a * 3, &ang);
                            v_store(&mut col_iang, a * 3, &inertia_times(&f, &diagonal, &ang));
                        }

                        // M += m J_vᵀ J_v + J_ωᵀ I J_ω
                        for a in 0..columns {
                            let ia = col_index[a] as usize;
                            let la = v_load(&col_lin, a * 3);
                            let wa = v_load(&col_ang, a * 3);
                            for c2 in 0..columns {
                                let ib = col_index[c2] as usize;
                                let entry = m * v_dot(&la, &v_load(&col_lin, c2 * 3))
                                    + v_dot(&wa, &v_load(&col_iang, c2 * 3));
                                mass[ia * nv + ib] += entry;
                            }
                        }

                        // rhs += J_vᵀ m (g - a_bias) - J_ωᵀ (I α_bias + ω × I ω)
                        let arm = v_sub(&center, &origin);
                        let bias = v_add(
                            &v_add(&v_load(&origin_bias, b * 3), &v_cross(&wb, &arm)),
                            &v_cross(&w, &v_cross(&w, &arm)),
                        );
                        let force = v_scale(&v_sub(&gravity, &bias), m);
                        let torque = v_scale(
                            &v_add(&inertia_times(&f, &diagonal, &wb), &v_cross(&w, &inertia_times(&f, &diagonal, &w))),
                            -1.0,
                        );
                        for a in 0..columns {
                            let ia = col_index[a] as usize;
                            rhs[ia] += v_dot(&v_load(&col_lin, a * 3), &force) + v_dot(&v_load(&col_ang, a * 3), &torque);
                        }
                    }
                }

                // Contact force at the ball: J_cᵀ c.
                let c_force = v_load(&contact, b * 3);
                for a in 0..columns {
                    let ia = col_index[a] as usize;
                    let ax = v_load(&col_axis, a * 3);
                    let mut lin = v_copy(&ax);
                    if col_slides[a] == 0u32 {
                        let l = v_cross(&ax, &v_sub(&p, &v_load(&col_pivot, a * 3)));
                        v_set(&mut lin, &l);
                    }
                    rhs[ia] += v_dot(&lin, &c_force);
                }
            }

            // -- 6. Solve M q̈ = rhs (rhs becomes q̈) --------------------------
            cholesky_solve(&mut mass, &mut rhs, nv);

            // -- 7. Semi-implicit Euler -------------------------------------
            for i in 0..nv {
                qd[i] += dt * rhs[i];
            }
            for i in 0..3 {
                q[i] += dt * qd[i];
            }
            let turn = q_scaled_axis(&v3(dt * qd[3], dt * qd[4], dt * qd[5]));
            let orientation = q_normalize(&q_mul(&turn, &q_load(&q, 3)));
            q_store(&mut q, 3, &orientation);
            for k in 0..dofs {
                q[7 + k] += dt * qd[6 + k];
            }
        }

        // -- Store ------------------------------------------------------------
        effort[env] = effort_sum / ((substeps * dofs) as f32);
        if mode == MODE_SERVO {
            for k in 0..dofs {
                sent[env * dofs * 2 + dofs + k] = sent[env * dofs * 2 + k];
                sent[env * dofs * 2 + k] = commands[env * dofs + k];
            }
        }
        for i in 0..pose_len {
            poses[env * pose_len + i] = q[i];
        }
        for i in 0..nv {
            velocities[env * nv + i] = qd[i];
        }
        for i in 0..bodies * ANCHOR_FLOATS {
            anchors[env * bodies * ANCHOR_FLOATS + i] = anchor[i];
        }
    }
}

/// Closest points between the segments `p1`–`q1` and `p2`–`q2`, as the
/// fractions `(s, t)` along each (Ericson, *Real-Time Collision Detection*
/// §5.1.9). Both segments must have a length.
#[cube]
pub fn closest_points_on_segments(p1: &V3, q1: &V3, p2: &V3, q2: &V3) -> (f32, f32) {
    let d1 = v_sub(q1, p1);
    let d2 = v_sub(q2, p2);
    let r = v_sub(p1, p2);
    let a = v_dot(&d1, &d1);
    let e = v_dot(&d2, &d2);
    let f = v_dot(&d2, &r);
    let b = v_dot(&d1, &d2);
    let c = v_dot(&d1, &r);
    let denominator = a * e - b * b;
    let mut s = 0.0f32;
    if denominator > 1e-9 {
        s = f32::clamp((b * f - c * e) / denominator, 0.0, 1.0);
    }
    let mut t = (b * s + f) / e;
    if t < 0.0 {
        t = 0.0;
        s = f32::clamp(-c / a, 0.0, 1.0);
    } else if t > 1.0 {
        t = 1.0;
        s = f32::clamp((b - c) / a, 0.0, 1.0);
    }
    (s, t)
}

/// A body's origin: its parent's position, or its own for the head.
#[cube]
pub fn body_origin(position: &Array<f32>, topo_u: &[u32], b: usize) -> V3 {
    let mut source = 0usize;
    if b != 0 {
        source = topo_u[b * BODY_INTS] as usize;
    }
    v_load(position, source * 3)
}

#[cube]
pub fn q_load_slice(a: &[f32], i: usize) -> Q4 {
    Q4 { x: a[i], y: a[i + 1], z: a[i + 2], w: a[i + 3] }
}

/// Solves `M x = b` for symmetric positive definite `M` (`n × n`, row-major)
/// by Cholesky factorisation in place; `b` becomes `x`.
#[cube]
fn cholesky_solve(m: &mut Array<f32>, b: &mut Array<f32>, n: usize) {
    for j in 0..n {
        let mut d = m[j * n + j];
        for k in 0..j {
            d -= m[j * n + k] * m[j * n + k];
        }
        let d = f32::sqrt(f32::max(d, 1e-12));
        m[j * n + j] = d;
        for i in j + 1..n {
            let mut s = m[i * n + j];
            for k in 0..j {
                s -= m[i * n + k] * m[j * n + k];
            }
            m[i * n + j] = s / d;
        }
    }
    // L y = b, then Lᵀ x = y.
    for i in 0..n {
        let mut s = b[i];
        for k in 0..i {
            s -= m[i * n + k] * b[k];
        }
        b[i] = s / m[i * n + i];
    }
    for r in 0..n {
        let i = n - 1 - r;
        let mut s = b[i];
        for k in i + 1..n {
            s -= m[k * n + i] * b[k];
        }
        b[i] = s / m[i * n + i];
    }
}
