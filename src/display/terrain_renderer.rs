//! Draws a terrain [`HeightField`] as a lit triangle mesh.
//!
//! The mesh is built once, when the renderer is created: one vertex per grid
//! point and two triangles per cell. Each vertex carries its normal (from its
//! neighbours' heights) and a colour that shifts from darker in the hollows
//! to lighter on the crests, so the shape reads even under flat light.
//!
//! Shaders (loaded from `./shaders/` like the others):
//! * `terrain.vert`  – passes the world-space vertex through.
//! * `mesh_lit.frag` – the same sky/ground ambient + sun lighting as the spider.

use glam::{Vec2, Vec3};
use glow::HasContext;

use super::gl_util::{as_bytes, compile_program_from_files};
use super::mesh_renderer::MeshLighting;
use crate::terrain::HeightField;

const VERTEX_SHADER: &str = "./shaders/terrain.vert";
const FRAGMENT_SHADER: &str = "./shaders/mesh_lit.frag";

/// Floats per vertex: position xyz, normal xyz, colour rgb.
const VERTEX_FLOATS: usize = 9;

/// Colour of the lowest and highest ground (display RGB, 0..1).
const LOW_COLOR: Vec3 = Vec3::new(0.36, 0.30, 0.24);
const HIGH_COLOR: Vec3 = Vec3::new(0.62, 0.56, 0.45);

pub struct TerrainRenderer {
    program: glow::Program,
    vao: glow::VertexArray,
    vertex_buffer: glow::Buffer,
    index_buffer: glow::Buffer,
    index_count: i32,
    view_proj: Option<glow::UniformLocation>,
    light_dir: Option<glow::UniformLocation>,
    eye: Option<glow::UniformLocation>,
    pub visible: bool,
}

impl TerrainRenderer {
    /// Builds the mesh for `terrain` and uploads it.
    pub fn new(gl: &glow::Context, terrain: &HeightField) -> Result<Self, String> {
        let program = compile_program_from_files(gl, VERTEX_SHADER, FRAGMENT_SHADER)?;
        let (vertices, indices) = terrain_mesh(terrain);
        unsafe {
            let vao = gl.create_vertex_array()?;
            let vertex_buffer = gl.create_buffer()?;
            let index_buffer = gl.create_buffer()?;
            gl.bind_vertex_array(Some(vao));

            gl.bind_buffer(glow::ARRAY_BUFFER, Some(vertex_buffer));
            gl.buffer_data_u8_slice(glow::ARRAY_BUFFER, as_bytes(&vertices), glow::STATIC_DRAW);
            let stride = (VERTEX_FLOATS * 4) as i32;
            for (location, offset) in [(0, 0), (1, 12), (2, 24)] {
                gl.enable_vertex_attrib_array(location);
                gl.vertex_attrib_pointer_f32(location, 3, glow::FLOAT, false, stride, offset);
            }

            gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(index_buffer));
            gl.buffer_data_u8_slice(glow::ELEMENT_ARRAY_BUFFER, as_bytes(&indices), glow::STATIC_DRAW);

            gl.bind_vertex_array(None);
            gl.bind_buffer(glow::ARRAY_BUFFER, None);
            gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, None);

            Ok(Self {
                view_proj: gl.get_uniform_location(program, "u_view_proj"),
                light_dir: gl.get_uniform_location(program, "u_light_dir"),
                eye: gl.get_uniform_location(program, "u_eye"),
                program,
                vao,
                vertex_buffer,
                index_buffer,
                index_count: indices.len() as i32,
                visible: true,
            })
        }
    }

    /// Draws the terrain. Call after the skybox, with depth testing on.
    pub fn draw(&self, gl: &glow::Context, lighting: &MeshLighting) {
        if !self.visible {
            return;
        }
        unsafe {
            gl.enable(glow::DEPTH_TEST);
            gl.depth_mask(true);
            gl.use_program(Some(self.program));
            gl.uniform_matrix_4_f32_slice(self.view_proj.as_ref(), false, &lighting.view_proj.to_cols_array());
            gl.uniform_3_f32_slice(self.light_dir.as_ref(), &lighting.light_dir.to_array());
            gl.uniform_3_f32_slice(self.eye.as_ref(), &lighting.eye.to_array());
            gl.bind_vertex_array(Some(self.vao));
            gl.draw_elements(glow::TRIANGLES, self.index_count, glow::UNSIGNED_INT, 0);
            gl.bind_vertex_array(None);
            gl.use_program(None);
        }
    }

    pub fn destroy(&self, gl: &glow::Context) {
        unsafe {
            gl.delete_vertex_array(self.vao);
            gl.delete_buffer(self.vertex_buffer);
            gl.delete_buffer(self.index_buffer);
            gl.delete_program(self.program);
        }
    }
}

/// Interleaved vertices (see [`VERTEX_FLOATS`]) and triangle indices for
/// `terrain`: one vertex per grid point, two triangles per cell.
fn terrain_mesh(terrain: &HeightField) -> (Vec<f32>, Vec<u32>) {
    let (columns, rows) = terrain.dimensions();
    let (low, high) = terrain.height_range();
    let span = (high - low).max(1e-6);
    let cell = terrain.cell();

    let mut vertices = Vec::with_capacity(columns * rows * VERTEX_FLOATS);
    for row in 0..rows {
        for column in 0..columns {
            let height = terrain.get(column, row);
            let position = terrain.point(column, row).extend(height);
            let normal = grid_normal(terrain, column, row, cell);
            let color = LOW_COLOR.lerp(HIGH_COLOR, (height - low) / span);
            vertices.extend(position.to_array());
            vertices.extend(normal.to_array());
            vertices.extend(color.to_array());
        }
    }

    let index = |column: usize, row: usize| (row * columns + column) as u32;
    let mut indices = Vec::with_capacity((columns - 1) * (rows - 1) * 6);
    for row in 0..rows - 1 {
        for column in 0..columns - 1 {
            let (a, b) = (index(column, row), index(column + 1, row));
            let (c, d) = (index(column + 1, row + 1), index(column, row + 1));
            // Counter-clockwise seen from above.
            indices.extend([a, b, c, a, c, d]);
        }
    }
    (vertices, indices)
}

/// Upward unit normal at a grid point, from the heights of its neighbours
/// (central differences inside the grid, one-sided at the edges).
fn grid_normal(terrain: &HeightField, column: usize, row: usize, cell: Vec2) -> Vec3 {
    let (columns, rows) = terrain.dimensions();
    let (left, right) = (column.saturating_sub(1), (column + 1).min(columns - 1));
    let (down, up) = (row.saturating_sub(1), (row + 1).min(rows - 1));
    let dx = (terrain.get(right, row) - terrain.get(left, row)) / ((right - left) as f32 * cell.x);
    let dy = (terrain.get(column, up) - terrain.get(column, down)) / ((up - down) as f32 * cell.y);
    Vec3::new(-dx, -dy, 1.0).normalize()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mesh_has_a_vertex_per_point_and_two_triangles_per_cell() {
        let terrain = HeightField::from_fn(Vec2::new(2.0, 1.0), 0.5, |x, _| 0.5 * x);
        let (vertices, indices) = terrain_mesh(&terrain);
        assert_eq!(vertices.len(), 5 * 3 * VERTEX_FLOATS);
        assert_eq!(indices.len(), 4 * 2 * 6);
        // A plane rising along +X has its normal leaning towards -X everywhere.
        let expected = Vec3::new(-0.5, 0.0, 1.0).normalize();
        for vertex in vertices.chunks(VERTEX_FLOATS) {
            assert!(Vec3::from_slice(&vertex[3..6]).abs_diff_eq(expected, 1e-5));
        }
    }
}
