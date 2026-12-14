//! A field of spiders simulated by [`GpuSolver`], standing in a grid, each
//! waving its legs out of step with the others, to show many environments
//! running at once.

use std::time::Instant;

use glam::Vec2;

use crate::gpu_physics::GpuSolver;
use crate::gpu_physics::Velocities;
use crate::gpu_physics::SpiderMech;
use crate::terrain::{HeightField, Terrain};

use super::mesh_renderer::MeshStyle;

/// Spiders per side of the grid; spider 0 is the one in the middle.
const GRID_SIDE: usize = 5;
/// Distance between neighbouring spiders, in m.
const GRID_SPACING: f32 = 3.5;
/// Peak torque of the leg-waving pattern, in N·m.
const WAVE_TORQUE: f32 = 15.0;

pub struct GpuDemo {
    gpu: GpuSolver,
    /// One spider per GPU environment, posed from the last download, for drawing.
    spiders: Vec<SpiderMech>,
    time: f32,
    /// Whether the legs wave (otherwise all torques are zero: ragdolls).
    pub wave: bool,
    /// Wall time of the last GPU step and download, in ms.
    pub step_ms: f32,
}

impl GpuDemo {
    pub fn new(terrain: &HeightField) -> Self {
        let count = GRID_SIDE * GRID_SIDE;
        let starts: Vec<SpiderMech> = grid_offsets().map(|offset| spider_at(terrain, offset)).collect();

        let mut gpu = GpuSolver::new(&starts[0], count, terrain);
        let rest = Velocities::zero(gpu.torque_count());
        for (env, spider) in starts.iter().enumerate().skip(1) {
            gpu.set_state(env, spider, &rest);
        }

        Self { gpu, spiders: starts, time: 0.0, wave: true, step_ms: 0.0 }
    }

    pub fn count(&self) -> usize {
        self.gpu.count()
    }

    /// Advances every spider by one physics step.
    pub fn step(&mut self) {
        let dofs = self.gpu.torque_count();
        let mut torques = vec![0.0; self.gpu.count() * dofs];
        if self.wave {
            for (env, chunk) in torques.chunks_mut(dofs).enumerate() {
                wave(chunk, self.time, env as f32 * 0.9);
            }
        }

        let start = Instant::now();
        self.gpu.step(&torques);
        self.gpu.download();
        self.step_ms = 1000.0 * start.elapsed().as_secs_f32();

        self.time += crate::gpu_physics::constants::TIME_STEP;

        for (env, spider) in self.spiders.iter_mut().enumerate() {
            self.gpu.apply_pose(env, spider);
        }
    }

    /// The GPU spiders, to draw.
    pub fn gpu_spiders(&self) -> &[SpiderMech] {
        &self.spiders
    }
}

/// Colours for the GPU spiders, so they read apart from the default style.
pub fn gpu_style(base: &MeshStyle) -> MeshStyle {
    MeshStyle { root_color: [0.55, 0.35, 0.85], ..base.clone() }
}

/// Grid offsets in XY, the middle one (offset zero) first.
fn grid_offsets() -> impl Iterator<Item = Vec2> {
    let half = (GRID_SIDE / 2) as i32;
    let mut offsets: Vec<Vec2> = (-half..=half)
        .flat_map(|i| (-half..=half).map(move |j| Vec2::new(i as f32, j as f32) * GRID_SPACING))
        .collect();
    offsets.sort_by(|a, b| a.length_squared().total_cmp(&b.length_squared()));
    offsets.into_iter()
}

/// The demo spider moved by `offset` and lifted onto the terrain there.
fn spider_at(terrain: &HeightField, offset: Vec2) -> SpiderMech {
    let mut spider = SpiderMech::demo();
    let position = spider.head_position() + offset.extend(terrain.height(offset.x, offset.y));
    spider.set_head_pose(position, spider.head_orientation());
    spider.update_kinematics();
    spider
}

/// Joint torques that wave every joint back and forth.
fn wave(torques: &mut [f32], time: f32, phase: f32) {
    for (k, torque) in torques.iter_mut().enumerate() {
        *torque = WAVE_TORQUE * (3.0 * time + 0.7 * k as f32 + phase).sin();
    }
}
