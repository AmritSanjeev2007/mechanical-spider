//! A height field: terrain stored as a grid of heights.
//!
//! The grid covers a rectangle centred on the origin. Between grid points the
//! height is interpolated bilinearly, and outside the rectangle the edge
//! heights carry on, so the terrain is defined everywhere.
//!
//! ```text
//!  y ▲   row 1  •───•───•───•
//!    │          │   │   │   │      • a grid point, spacing `cell` apart
//!    │   row 0  •───•───•───•
//!    └──────────────────────► x
//!           column 0  1   2   3
//! ```

use std::fmt::Write as _;
use std::path::Path;

use glam::{Vec2, Vec3};

use super::Terrain;

/// Heights on a regular grid over a rectangle centred on the origin.
#[derive(Debug, Clone, PartialEq)]
pub struct HeightField {
    /// Grid points along X.
    columns: usize,
    /// Grid points along Y.
    rows: usize,
    /// Distance between neighbouring grid points along X and Y, in m.
    cell: Vec2,
    /// Heights in m, row by row: point `(column, row)` is at `row * columns + column`.
    heights: Vec<f32>,
}

impl HeightField {
    /// A grid covering `size` (metres along X and Y), with grid points about
    /// `spacing` apart (adjusted slightly so they land exactly on the edges),
    /// every height set by `height(x, y)`.
    pub fn from_fn(size: Vec2, spacing: f32, height: impl Fn(f32, f32) -> f32) -> Self {
        assert!(size.x > 0.0 && size.y > 0.0 && spacing > 0.0, "size and spacing must be positive");
        let columns = ((size.x / spacing).round() as usize).max(1) + 1;
        let rows = ((size.y / spacing).round() as usize).max(1) + 1;
        let cell = Vec2::new(size.x / (columns - 1) as f32, size.y / (rows - 1) as f32);
        let mut field = Self { columns, rows, cell, heights: vec![0.0; columns * rows] };
        for row in 0..rows {
            for column in 0..columns {
                let p = field.point(column, row);
                field.heights[row * columns + column] = height(p.x, p.y);
            }
        }
        field
    }

    /// A level grid at height `height`.
    pub fn flat(size: Vec2, spacing: f32, height: f32) -> Self {
        Self::from_fn(size, spacing, |_, _| height)
    }

    /// The rectangle covered, in m.
    pub fn size(&self) -> Vec2 {
        Vec2::new((self.columns - 1) as f32, (self.rows - 1) as f32) * self.cell
    }

    /// Distance between grid points along X and Y, in m.
    pub fn cell(&self) -> Vec2 {
        self.cell
    }

    /// Number of grid points along X and along Y.
    pub fn dimensions(&self) -> (usize, usize) {
        (self.columns, self.rows)
    }

    /// World XY position of grid point `(column, row)`.
    pub fn point(&self, column: usize, row: usize) -> Vec2 {
        Vec2::new(column as f32, row as f32) * self.cell - self.size() / 2.0
    }

    /// Height at grid point `(column, row)`, in m.
    pub fn get(&self, column: usize, row: usize) -> f32 {
        self.heights[row * self.columns + column]
    }

    /// Sets the height at grid point `(column, row)`, in m.
    pub fn set(&mut self, column: usize, row: usize, height: f32) {
        self.heights[row * self.columns + column] = height;
    }

    /// Lowest and highest grid heights, in m.
    pub fn height_range(&self) -> (f32, f32) {
        self.heights.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), &h| (lo.min(h), hi.max(h)))
    }

    /// The cell containing `(x, y)` (clamped to the grid), and where in that
    /// cell the point lies, as fractions `(u, v)` in `[0, 1]`.
    fn locate(&self, x: f32, y: f32) -> (usize, usize, f32, f32) {
        let grid = (Vec2::new(x, y) + self.size() / 2.0) / self.cell;
        let gx = grid.x.clamp(0.0, (self.columns - 1) as f32);
        let gy = grid.y.clamp(0.0, (self.rows - 1) as f32);
        let column = (gx.floor() as usize).min(self.columns - 2);
        let row = (gy.floor() as usize).min(self.rows - 2);
        (column, row, gx - column as f32, gy - row as f32)
    }

    /// Writes the terrain as a Wavefront `.obj` mesh (two triangles per
    /// cell, Z up), for a look in Blender or any mesh viewer. In Blender's
    /// OBJ import, set "Up Axis" to Z.
    pub fn write_obj(&self, path: impl AsRef<Path>) -> std::io::Result<()> {
        let mut obj = String::new();
        writeln!(obj, "# Mechanical Spider terrain: {} x {} grid points", self.columns, self.rows).unwrap();
        for row in 0..self.rows {
            for column in 0..self.columns {
                let p = self.point(column, row);
                writeln!(obj, "v {} {} {}", p.x, p.y, self.get(column, row)).unwrap();
            }
        }
        // OBJ vertex numbers start at 1.
        let index = |column: usize, row: usize| row * self.columns + column + 1;
        for row in 0..self.rows - 1 {
            for column in 0..self.columns - 1 {
                let (a, b) = (index(column, row), index(column + 1, row));
                let (c, d) = (index(column + 1, row + 1), index(column, row + 1));
                writeln!(obj, "f {a} {b} {c}\nf {a} {c} {d}").unwrap();
            }
        }
        std::fs::write(path, obj)
    }
}

impl Terrain for HeightField {
    /// Bilinear interpolation between the four grid points around `(x, y)`.
    fn height(&self, x: f32, y: f32) -> f32 {
        let (column, row, u, v) = self.locate(x, y);
        let h00 = self.get(column, row);
        let h10 = self.get(column + 1, row);
        let h01 = self.get(column, row + 1);
        let h11 = self.get(column + 1, row + 1);
        let bottom = h00 + (h10 - h00) * u;
        let top = h01 + (h11 - h01) * u;
        bottom + (top - bottom) * v
    }

    /// The exact normal of the bilinear surface. Outside the grid, where the
    /// edge heights carry on unchanged, the slope across the edge is zero.
    fn normal(&self, x: f32, y: f32) -> Vec3 {
        let (column, row, u, v) = self.locate(x, y);
        let h00 = self.get(column, row);
        let h10 = self.get(column + 1, row);
        let h01 = self.get(column, row + 1);
        let h11 = self.get(column + 1, row + 1);
        let half = self.size() / 2.0;
        let inside_x = x.abs() <= half.x;
        let inside_y = y.abs() <= half.y;
        let dx = if inside_x { ((h10 - h00) * (1.0 - v) + (h11 - h01) * v) / self.cell.x } else { 0.0 };
        let dy = if inside_y { ((h01 - h00) * (1.0 - u) + (h11 - h10) * u) / self.cell.y } else { 0.0 };
        Vec3::new(-dx, -dy, 1.0).normalize()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_covers_the_size_centred_on_the_origin() {
        let field = HeightField::flat(Vec2::new(4.0, 2.0), 0.5, 0.0);
        assert_eq!(field.dimensions(), (9, 5));
        assert!(field.size().abs_diff_eq(Vec2::new(4.0, 2.0), 1e-6));
        assert!(field.point(0, 0).abs_diff_eq(Vec2::new(-2.0, -1.0), 1e-6));
        assert!(field.point(8, 4).abs_diff_eq(Vec2::new(2.0, 1.0), 1e-6));
    }

    #[test]
    fn a_planar_field_matches_the_plane_everywhere() {
        let plane = |x: f32, y: f32| 0.3 * x - 0.2 * y + 1.0;
        let field = HeightField::from_fn(Vec2::new(4.0, 4.0), 0.5, plane);
        for &(x, y) in &[(0.1, 0.2), (-1.3, 1.7), (1.99, -1.99)] {
            assert!((field.height(x, y) - plane(x, y)).abs() < 1e-5);
        }
        let expected = Vec3::new(-0.3, 0.2, 1.0).normalize();
        assert!(field.normal(0.3, -0.4).abs_diff_eq(expected, 1e-5));
    }

    #[test]
    fn edges_carry_on_outside_the_grid() {
        let field = HeightField::from_fn(Vec2::new(2.0, 2.0), 1.0, |x, _| x);
        assert!((field.height(5.0, 0.0) - 1.0).abs() < 1e-6);
        assert!((field.height(-5.0, 0.0) + 1.0).abs() < 1e-6);
        assert!(field.normal(5.0, 0.0).abs_diff_eq(Vec3::Z, 1e-6));
    }

    #[test]
    fn writes_an_obj() {
        let field = HeightField::flat(Vec2::new(1.0, 1.0), 0.5, 0.0);
        let path = std::env::temp_dir().join(format!("terrain_test_{}.obj", std::process::id()));
        field.write_obj(&path).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        assert_eq!(text.lines().filter(|l| l.starts_with("v ")).count(), 9);
        assert_eq!(text.lines().filter(|l| l.starts_with("f ")).count(), 8);
        std::fs::remove_file(path).ok();
    }
}
