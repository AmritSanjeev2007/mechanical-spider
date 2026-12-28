//! The height scan (`network/goal.typ` §2): a square grid of terrain heights
//! around the head, turned with its heading, relative to the head.
//!
//! It is sampled on the GPU with Burn tensor operations, straight from a
//! copy of the terrains held as one tensor, so the 16 129 values per spider
//! never pass through the CPU. The same function serves the rollout and the
//! update (which recomputes scans instead of storing them, `training.typ` §2).

use burn::prelude::*;
use glam::{Vec2, Vec3};

use crate::gpu_physics::SpiderMech;
use crate::terrain::HeightField;

use super::env_kernel::SCAN_POSE;

/// The scan's grid, and the terrains it samples.
pub struct HeightScan {
    /// Points along each side (odd, so the head sits on the middle point).
    pub side: usize,
    /// Distance between points, in m.
    pub spacing: f32,
    /// Every terrain's heights, one after another, `[levels * rows * columns]`.
    terrains: Tensor<1>,
    columns: usize,
    rows: usize,
    cell: Vec2,
    half: Vec2,
    /// Offsets of the scan points along the heading and to its left, `[1, side²]`.
    forward: Tensor<2>,
    left: Tensor<2>,
    /// The network gets `gain * (height − head + offset)`, so that the values
    /// are of ordinary size for a small robot too.
    pub offset: f32,
    pub gain: f32,
}

impl HeightScan {
    /// A scan `side` points across, `spacing` apart, over `terrains` (all the same grid).
    pub fn new(terrains: &[HeightField], side: usize, spacing: f32, device: &Device) -> Self {
        assert!(side % 2 == 1, "an odd number of points, so the head is in the middle");
        let (columns, rows) = terrains[0].dimensions();
        let mut heights = Vec::with_capacity(terrains.len() * rows * columns);
        for terrain in terrains {
            for row in 0..rows {
                for column in 0..columns {
                    heights.push(terrain.get(column, row));
                }
            }
        }
        let half_side = (side / 2) as f32;
        let mut forward = Vec::with_capacity(side * side);
        let mut left = Vec::with_capacity(side * side);
        // Row-major image: rows run along the heading (far rows first), columns to the left.
        for i in 0..side {
            for j in 0..side {
                forward.push((half_side - i as f32) * spacing);
                left.push((half_side - j as f32) * spacing);
            }
        }
        let n = heights.len();
        assert!(n < 1 << 24, "point numbers are worked out in f32, exact only up to 2^24");
        Self {
            side,
            spacing,
            terrains: Tensor::from_data(TensorData::new(heights, [n]), device),
            columns,
            rows,
            cell: terrains[0].cell(),
            half: terrains[0].size() / 2.0,
            forward: Tensor::from_data(TensorData::new(forward, [1, side * side]), device),
            left: Tensor::from_data(TensorData::new(left, [1, side * side]), device),
            offset: 0.0,
            gain: 1.0,
        }
    }

    /// A scan for `spider`: `scale` times its wingspan across (see
    /// [`wingspan`]), `spacing` apart.
    pub fn for_spider(spider: &SpiderMech, scale: f32, terrains: &[HeightField], spacing: f32, device: &Device) -> Self {
        let width = scale * wingspan(spider);
        let half_points = (0.5 * width / spacing).ceil() as usize;
        Self::new(terrains, 2 * half_points + 1, spacing, device)
    }

    /// The scans at `poses` (`[m, SCAN_POSE]`: head x, y, z, heading x, y)
    /// on terrains `levels` (`[m]`, as floats), as `[m, 1, side, side]` images.
    pub fn sample(&self, poses: Tensor<2>, levels: Tensor<1>, device: &Device) -> Tensor<4> {
        let [m, width] = poses.dims();
        assert_eq!(width, SCAN_POSE);
        let points = self.side * self.side;
        let column = |i: usize| poses.clone().slice([0..m, i..i + 1]);
        let (x, y, z, fx, fy) = (column(0), column(1), column(2), column(3), column(4));

        // World position of every point: head + forward · f + left · (-fy, fx).
        let forward = self.forward.clone().to_device(device);
        let left = self.left.clone().to_device(device);
        let px = x + forward.clone() * fx.clone() - left.clone() * fy.clone();
        let py = y + forward * fy + left * fx;

        // Bilinear interpolation, edges clamped, exactly as HeightField::height.
        let (columns, rows) = (self.columns as f32, self.rows as f32);
        let gx = ((px + self.half.x) / self.cell.x).clamp(0.0, columns - 1.0);
        let gy = ((py + self.half.y) / self.cell.y).clamp(0.0, rows - 1.0);
        let cx = gx.clone().floor().clamp_max(columns - 2.0);
        let cy = gy.clone().floor().clamp_max(rows - 2.0);
        let u = gx - cx.clone();
        let v = gy - cy.clone();
        let base = levels.reshape([m, 1]) * (rows * columns) + cy * columns + cx;
        let base = base.reshape([m * points]).int();

        let terrains = self.terrains.clone().to_device(device);
        let fetch = |offset: i64| terrains.clone().select(0, base.clone() + offset).reshape([m, points]);
        let (h00, h10) = (fetch(0), fetch(1));
        let (h01, h11) = (fetch(self.columns as i64), fetch(self.columns as i64 + 1));
        let bottom = h00.clone() + (h10 - h00) * u.clone();
        let top = h01.clone() + (h11 - h01) * u;
        let heights = bottom.clone() + (top - bottom) * v;

        ((heights - z + self.offset) * self.gain).reshape([m, 1, self.side, self.side])
    }
}

/// The widest the spider can spread its feet, tip to tip, in m: twice the
/// farthest horizontal reach of any foot from the head, over its joint
/// limits (searched on a grid of angles).
pub fn wingspan(spider: &SpiderMech) -> f32 {
    let mut probe = spider.clone();
    probe.set_head_pose(Vec3::ZERO, glam::Quat::IDENTITY);
    probe.set_joint_angles(&vec![0.0; probe.dofs().len()]);
    let dofs = probe.dofs().to_vec();
    let head = probe.head();
    let mut reach = 0.0f32;

    // Each foot (a ball with no children) and the degrees of freedom on its way from the head.
    let feet: Vec<_> = probe.ids().filter(|&id| probe.children(id).next().is_none() && id != head).collect();
    for foot in feet {
        let mut chain = Vec::new();
        let mut ball = foot;
        while ball != head {
            chain.extend(dofs.iter().enumerate().filter(|(_, d)| d.ball == ball).map(|(i, _)| i));
            ball = probe.parent(ball).expect("a non-head ball has a parent");
        }
        const STEPS: usize = 15;
        let total = STEPS.pow(chain.len() as u32);
        for combination in 0..total {
            let mut angles = vec![0.0; dofs.len()];
            let mut rest = combination;
            for &k in &chain {
                let range = probe.ball(dofs[k].ball).joint.range(dofs[k].axis);
                let t = (rest % STEPS) as f32 / (STEPS - 1) as f32;
                rest /= STEPS;
                angles[k] = range.min + t * (range.max - range.min);
            }
            probe.set_joint_angles(&angles);
            reach = reach.max(probe.ball(foot).position().truncate().length());
        }
    }
    2.0 * reach
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn demo_wingspan_matches_goal_typ() {
        // goal.typ §2: a foot reaches about 2.09 m, so the wingspan is about 4.19 m.
        let span = wingspan(&SpiderMech::demo());
        assert!((span - 4.19).abs() < 0.03, "{span}");
    }

    #[test]
    fn scan_reads_the_terrain_around_the_head() {
        let device = Device::default();
        // A plane rising along +X: height = 0.1 x.
        let terrain = HeightField::from_fn(Vec2::new(10.0, 10.0), 0.05, |x, _| 0.1 * x);
        let scan = HeightScan::new(std::slice::from_ref(&terrain), 5, 0.5, &device);
        // Head at (1, 2, 0.5), heading along +X.
        let poses = Tensor::<2>::from_data(TensorData::new(vec![1.0, 2.0, 0.5, 1.0, 0.0], [1, 5]), &device);
        let levels = Tensor::<1>::zeros([1], &device);
        let image: Vec<f32> = scan.sample(poses, levels, &device).into_data().try_into_vec().unwrap();
        assert_eq!(image.len(), 25);
        // Middle point: ground under the head (0.1) minus the head (0.5).
        assert!((image[12] - (0.1 - 0.5)).abs() < 1e-4, "{}", image[12]);
        // First row is 1 m ahead along +X: 0.1 higher. Columns (to the left) don't change it.
        assert!((image[2] - (0.2 - 0.5)).abs() < 1e-4, "{}", image[2]);
        assert!((image[0] - image[4]).abs() < 1e-4);
    }
}
