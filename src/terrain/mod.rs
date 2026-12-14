//! Terrain: the surface the spider walks on.
//!
//! Every terrain is a [`Terrain`]: a height above each point of the XY plane
//! (world is Z up), plus the surface normal there. The GPU solver's ground
//! contact (`gpu_physics/kernel.rs`) pushes the spider out of it.
//!
//! There are three ways to get one:
//!
//! * **Exact shapes**: [`FlatGround`] and [`Slope`], cheap and exact.
//! * **Generated**: a [`Generator`] (slopes, stairs, noise hills, rough
//!   ground, or layers of these) sampled onto a [`HeightField`] of a given
//!   size.
//! * **From a mesh**: a [`TriangleMesh`] (for example an `.obj` exported from
//!   Blender) fitted to a given size and turned into a [`HeightField`] with
//!   [`HeightField::from_mesh`].
//!
//! A height field holds one height per point of the plane, so it describes
//! slopes, steps, hills and rough ground, but not overhangs, caves or
//! vertical walls: a mesh with those is reduced to its top surface.
//!
//! * [`analytic`]     – [`FlatGround`] and [`Slope`].
//! * [`height_field`] – [`HeightField`], a grid of heights, and its OBJ export.
//! * [`generate`]     – [`Generator`] and [`Grid`]: terrain from an algorithm.
//! * [`mesh`]         – [`TriangleMesh`], OBJ loading, and [`MeshFit`].

pub mod analytic;
pub mod generate;
pub mod height_field;
pub mod mesh;

use glam::Vec3;

pub use analytic::{FlatGround, Slope};
pub use generate::{Generator, Grid};
pub use height_field::HeightField;
pub use mesh::{MeshFit, TriangleMesh, UpAxis};

/// A surface given as a height above every point of the XY plane.
///
/// `Send + Sync` so that simulations using it can run on several threads.
pub trait Terrain: Send + Sync {
    /// Height of the surface above the point `(x, y)`, in m.
    fn height(&self, x: f32, y: f32) -> f32;

    /// Upward unit normal of the surface at `(x, y)`.
    ///
    /// The default takes the slope by central differences, which is exact
    /// for planes and close enough for smooth ground. Override it when the
    /// normal is known exactly.
    fn normal(&self, x: f32, y: f32) -> Vec3 {
        let h = 0.01;
        let dx = (self.height(x + h, y) - self.height(x - h, y)) / (2.0 * h);
        let dy = (self.height(x, y + h) - self.height(x, y - h)) / (2.0 * h);
        Vec3::new(-dx, -dy, 1.0).normalize()
    }
}
