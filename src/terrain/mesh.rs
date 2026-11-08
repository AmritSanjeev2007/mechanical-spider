//! Terrain from a mesh: load triangles, fit them to a size, and turn them
//! into a [`HeightField`].
//!
//! ```ignore
//! let mesh = TriangleMesh::load_obj("assets/canyon.obj")?;
//! let fit = MeshFit { size: Vec2::new(30.0, 30.0), height: Some(4.0), up: UpAxis::Y, spacing: 0.1 };
//! let canyon = HeightField::from_mesh(&mesh, &fit)?;
//! ```
//!
//! The mesh is stretched so its footprint covers `size` exactly, centred on
//! the origin, with its lowest point at z = 0. The terrain is the *top*
//! surface seen from above: for each grid point, the highest triangle above
//! or below it. Overhangs and caves are therefore filled in, and grid points
//! no triangle covers get the mesh's lowest height.

use std::path::Path;

use glam::{Vec2, Vec3};

use super::height_field::HeightField;

/// Which axis is "up" in the mesh file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum UpAxis {
    /// Y up, as Blender's OBJ export writes by default (−Z forward).
    #[default]
    Y,
    /// Z up, as in this simulation.
    Z,
}

/// How to place a mesh in the world.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeshFit {
    /// Footprint size along world X and Y, in m.
    pub size: Vec2,
    /// Height from the lowest to the highest point, in m. `None` keeps the
    /// mesh's proportions: heights are scaled by the mean of the X and Y
    /// stretch.
    pub height: Option<f32>,
    /// Which axis is up in the mesh.
    pub up: UpAxis,
    /// Distance between height samples, in m.
    pub spacing: f32,
}

/// A triangle mesh: corner positions and triangles indexing into them.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TriangleMesh {
    pub vertices: Vec<Vec3>,
    pub triangles: Vec<[usize; 3]>,
}

impl TriangleMesh {
    /// Reads a Wavefront `.obj` file. See [`parse_obj`](Self::parse_obj).
    pub fn load_obj(path: impl AsRef<Path>) -> Result<Self, String> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::parse_obj(&text).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// Parses the text of a Wavefront `.obj` file. Only vertex positions
    /// (`v`) and faces (`f`) are read; faces with more than three corners are
    /// split into a fan of triangles. Everything else (normals, texture
    /// coordinates, materials, groups) is ignored.
    pub fn parse_obj(text: &str) -> Result<Self, String> {
        let mut mesh = TriangleMesh::default();
        for (number, line) in text.lines().enumerate() {
            let fail = |what: &str| format!("line {}: {what}: {line:?}", number + 1);
            let mut words = line.split_whitespace();
            match words.next() {
                Some("v") => {
                    let xyz: Vec<f32> = words.take(3).map(|w| w.parse::<f32>()).collect::<Result<_, _>>()
                        .map_err(|_| fail("bad vertex"))?;
                    let [x, y, z] = xyz[..] else { return Err(fail("a vertex needs three numbers")) };
                    mesh.vertices.push(Vec3::new(x, y, z));
                }
                Some("f") => {
                    // A corner is "v", "v/vt", "v//vn" or "v/vt/vn"; only v matters.
                    // Indices start at 1, and negative ones count back from the last vertex.
                    let corners: Vec<usize> = words
                        .map(|corner| {
                            let index: i64 = corner.split('/').next().unwrap_or("").parse().map_err(|_| fail("bad face"))?;
                            let count = mesh.vertices.len() as i64;
                            let resolved = if index < 0 { count + index } else { index - 1 };
                            if (0..count).contains(&resolved) {
                                Ok(resolved as usize)
                            } else {
                                Err(fail("face refers to a vertex that does not exist"))
                            }
                        })
                        .collect::<Result<_, _>>()?;
                    if corners.len() < 3 {
                        return Err(fail("a face needs at least three corners"));
                    }
                    for i in 1..corners.len() - 1 {
                        mesh.triangles.push([corners[0], corners[i], corners[i + 1]]);
                    }
                }
                _ => {} // comments, normals, texture coordinates, materials...
            }
        }
        if mesh.triangles.is_empty() {
            return Err("the file has no faces".to_string());
        }
        Ok(mesh)
    }

    /// Smallest box holding every vertex: `(min, max)` corners.
    pub fn bounds(&self) -> (Vec3, Vec3) {
        self.vertices.iter().fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(lo, hi), &v| (lo.min(v), hi.max(v)))
    }
}

impl HeightField {
    /// Turns `mesh` into a height field placed as `fit` says (see the
    /// [module documentation](self)).
    pub fn from_mesh(mesh: &TriangleMesh, fit: &MeshFit) -> Result<Self, String> {
        let placed = place(mesh, fit)?;
        let mut field = HeightField::flat(fit.size, fit.spacing, f32::NEG_INFINITY);
        for &[a, b, c] in &placed.triangles {
            rasterize(&mut field, [placed.vertices[a], placed.vertices[b], placed.vertices[c]]);
        }
        // Points no triangle covered sit at the mesh's lowest height (z = 0).
        let (columns, rows) = field.dimensions();
        for row in 0..rows {
            for column in 0..columns {
                if field.get(column, row) == f32::NEG_INFINITY {
                    field.set(column, row, 0.0);
                }
            }
        }
        Ok(field)
    }
}

/// The mesh turned Z up, stretched to `fit.size`, centred on the origin,
/// with its lowest point at z = 0.
fn place(mesh: &TriangleMesh, fit: &MeshFit) -> Result<TriangleMesh, String> {
    let z_up: Vec<Vec3> = mesh
        .vertices
        .iter()
        .map(|&v| match fit.up {
            UpAxis::Z => v,
            // Y up, −Z forward (Blender's OBJ default) → Z up, +Y forward.
            UpAxis::Y => Vec3::new(v.x, -v.z, v.y),
        })
        .collect();
    let (lo, hi) = TriangleMesh { vertices: z_up.clone(), triangles: vec![] }.bounds();
    let extent = hi - lo;
    if extent.x <= 0.0 || extent.y <= 0.0 {
        return Err("the mesh is flat seen from above (no width or depth): is `up` right?".to_string());
    }

    let stretch_xy = fit.size / extent.truncate();
    let stretch_z = match fit.height {
        Some(height) if extent.z > 0.0 => height / extent.z,
        Some(_) => 1.0, // a flat mesh stays flat
        None => (stretch_xy.x + stretch_xy.y) / 2.0,
    };
    let centre = (lo + hi).truncate() / 2.0;
    let vertices = z_up
        .iter()
        .map(|&v| ((v.truncate() - centre) * stretch_xy).extend((v.z - lo.z) * stretch_z))
        .collect();
    Ok(TriangleMesh { vertices, triangles: mesh.triangles.clone() })
}

/// Raises every grid point under `triangle` to the triangle's height there,
/// if that is higher than what the point already has.
fn rasterize(field: &mut HeightField, [a, b, c]: [Vec3; 3]) {
    let (pa, pb, pc) = (a.truncate(), b.truncate(), c.truncate());
    let area = cross(pb - pa, pc - pa);
    if area.abs() < 1e-12 {
        return; // edge-on from above (a vertical wall): no area to cover
    }

    // Only grid points inside the triangle's bounding box can be under it.
    let (lo, hi) = (pa.min(pb).min(pc), pa.max(pb).max(pc));
    let Some(columns) = grid_range(lo.x, hi.x, field.size().x, field.cell().x, field.dimensions().0) else { return };
    let Some(rows) = grid_range(lo.y, hi.y, field.size().y, field.cell().y, field.dimensions().1) else { return };
    for row in rows {
        for column in columns.clone() {
            let p = field.point(column, row);
            // Barycentric weights of p; all ≥ 0 means p is inside (edges included).
            let wa = cross(pb - p, pc - p) / area;
            let wb = cross(pc - p, pa - p) / area;
            let wc = 1.0 - wa - wb;
            let tolerance = -1e-5;
            if wa >= tolerance && wb >= tolerance && wc >= tolerance {
                let z = wa * a.z + wb * b.z + wc * c.z;
                if z > field.get(column, row) {
                    field.set(column, row, z);
                }
            }
        }
    }
}

/// Indices of the grid points (out of `count`, `cell` apart, spanning
/// `size` centred on 0) that lie between `lo` and `hi`; `None` if there are none.
fn grid_range(lo: f32, hi: f32, size: f32, cell: f32, count: usize) -> Option<std::ops::RangeInclusive<usize>> {
    let first = ((lo + size / 2.0) / cell).ceil().max(0.0);
    let last = ((hi + size / 2.0) / cell).floor().min((count - 1) as f32);
    (first <= last).then(|| first as usize..=last as usize)
}

/// The Z component of the 3D cross product of two XY vectors.
fn cross(u: Vec2, v: Vec2) -> f32 {
    u.x * v.y - u.y * v.x
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::terrain::Terrain;

    /// A unit square ramp, written Z up: rises 1 along +X.
    const RAMP_OBJ: &str = "\
# a ramp
v 0 0 0
v 1 0 1
v 1 1 1
v 0 1 0
vn 0 0 1
f 1//1 2//1 3//1 4//1
";

    fn fit(size: Vec2, height: Option<f32>) -> MeshFit {
        MeshFit { size, height, up: UpAxis::Z, spacing: 0.25 }
    }

    #[test]
    fn parses_quads_into_triangles() {
        let mesh = TriangleMesh::parse_obj(RAMP_OBJ).unwrap();
        assert_eq!(mesh.vertices.len(), 4);
        assert_eq!(mesh.triangles, vec![[0, 1, 2], [0, 2, 3]]);
    }

    #[test]
    fn reports_bad_files() {
        assert!(TriangleMesh::parse_obj("v 0 0 0\n").is_err(), "no faces");
        assert!(TriangleMesh::parse_obj("v 0 0 0\nf 1 2 3\n").is_err(), "missing vertices");
        assert!(TriangleMesh::parse_obj("v 0 zero 0\n").is_err(), "not a number");
    }

    #[test]
    fn ramp_is_stretched_to_the_size() {
        let mesh = TriangleMesh::parse_obj(RAMP_OBJ).unwrap();
        let field = HeightField::from_mesh(&mesh, &fit(Vec2::new(4.0, 2.0), Some(0.5))).unwrap();
        assert!(field.size().abs_diff_eq(Vec2::new(4.0, 2.0), 1e-6));
        // Low edge at x = -2, high edge at x = +2, 0.5 m above.
        assert!(field.height(-2.0, 0.0).abs() < 1e-5);
        assert!((field.height(2.0, 0.3) - 0.5).abs() < 1e-5);
        assert!((field.height(0.0, -0.5) - 0.25).abs() < 1e-5);
    }

    #[test]
    fn keeps_proportions_without_a_height() {
        let mesh = TriangleMesh::parse_obj(RAMP_OBJ).unwrap();
        let field = HeightField::from_mesh(&mesh, &fit(Vec2::new(3.0, 3.0), None)).unwrap();
        assert!((field.height(1.5, 0.0) - 3.0).abs() < 1e-5, "a 45° ramp stays 45°");
    }

    #[test]
    fn y_up_meshes_are_turned_z_up() {
        // The same ramp written Y up (Blender's default): (x, y, z) → (x, z, -y).
        let y_up = "v 0 0 0\nv 1 1 0\nv 1 1 -1\nv 0 0 -1\nf 1 2 3 4\n";
        let mesh = TriangleMesh::parse_obj(y_up).unwrap();
        let fit = MeshFit { up: UpAxis::Y, ..fit(Vec2::new(4.0, 2.0), Some(0.5)) };
        let field = HeightField::from_mesh(&mesh, &fit).unwrap();
        assert!((field.height(2.0, 0.0) - 0.5).abs() < 1e-5);
    }

    #[test]
    fn overhangs_keep_the_top_surface() {
        // Two stacked horizontal squares: the terrain is the upper one.
        let obj = "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nv 0 0 2\nv 1 0 2\nv 1 1 2\nv 0 1 2\nf 1 2 3 4\nf 5 6 7 8\n";
        let field = HeightField::from_mesh(&TriangleMesh::parse_obj(obj).unwrap(), &fit(Vec2::ONE, Some(2.0))).unwrap();
        assert_eq!(field.height_range(), (2.0, 2.0));
    }

    #[test]
    fn uncovered_points_sit_at_the_bottom() {
        // A single triangle covers only half the square footprint.
        let obj = "v 0 0 1\nv 1 0 1\nv 0 1 1\nv 1 1 0\nf 1 2 3\n";
        let mesh = TriangleMesh::parse_obj(obj).unwrap();
        let field = HeightField::from_mesh(&mesh, &fit(Vec2::ONE, Some(1.0))).unwrap();
        assert!((field.height(-0.4, -0.4) - 1.0).abs() < 1e-5, "under the triangle");
        assert_eq!(field.height(0.5, 0.5), 0.0, "uncovered corner");
    }
}
