//! Terrain from an algorithm: a [`Generator`] sampled onto a [`Grid`].
//!
//! ```ignore
//! let grid = Grid::new(Vec2::new(20.0, 20.0), 0.1); // 20 m × 20 m, a point every 10 cm
//! let hills = Generator::hills(42).generate(&grid);
//! let rough_hills = Generator::Layered(vec![Generator::hills(1), Generator::rough(2)]).generate(&grid);
//! ```

use glam::Vec2;

use super::height_field::HeightField;
use noise::{Fbm, MultiFractal, NoiseFn, Perlin};

/// The area a generator fills, and how finely.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Grid {
    /// Size of the area along X and Y, in m, centred on the origin.
    pub size: Vec2,
    /// Distance between height samples, in m. Features smaller than about
    /// twice this are lost, and steps become slopes one sample wide.
    pub spacing: f32,
}

impl Grid {
    pub fn new(size: Vec2, spacing: f32) -> Self {
        Self { size, spacing }
    }
}

/// A recipe for a terrain. Heights are in m, positions in world XY.
#[derive(Debug, Clone, PartialEq)]
pub enum Generator {
    /// Level ground.
    Flat { height: f32 },
    /// A plane rising along `uphill` (a unit XY direction) at `angle` rad.
    Slope { uphill: Vec2, angle: f32 },
    /// A staircase climbing along `direction` (a unit XY direction): flat
    /// treads `step_depth` deep, each `step_height` higher than the last.
    Stairs { direction: Vec2, step_height: f32, step_depth: f32 },
    /// Fractal Perlin noise (fBm, from the `noise` crate): hills of height
    /// about `±amplitude` and width about `wavelength`, with `octaves`
    /// layers of finer detail, each twice as fine and `roughness` times as
    /// tall as the last.
    Noise { amplitude: f32, wavelength: f32, octaves: u32, roughness: f32, seed: u64 },
    /// Trenches across `direction` (a unit XY direction), `width` wide and
    /// `depth` deep, one every `pitch`.
    Gaps { direction: Vec2, width: f32, pitch: f32, depth: f32 },
    /// Square blocks with sides of `side`, their tops anywhere from 0 to `height`.
    Blocks { side: f32, height: f32, seed: u64 },
    /// The heights of several generators added together, for example rough
    /// ground on top of hills on top of a slope.
    Layered(Vec<Generator>),
}

impl Generator {
    /// Rolling hills, about ±0.5 m high and 6 m across.
    pub fn hills(seed: u64) -> Self {
        Generator::Noise { amplitude: 0.5, wavelength: 6.0, octaves: 3, roughness: 0.4, seed }
    }

    /// Rough, bumpy ground, about ±5 cm with bumps about 0.5 m across.
    pub fn rough(seed: u64) -> Self {
        Generator::Noise { amplitude: 0.05, wavelength: 0.5, octaves: 4, roughness: 0.5, seed }
    }

    /// Fills `grid` with this terrain.
    pub fn generate(&self, grid: &Grid) -> HeightField {
        let sampler = Sampler::new(self);
        HeightField::from_fn(grid.size, grid.spacing, |x, y| sampler.height(Vec2::new(x, y)))
    }
}

/// A generator ready to sample: its noise source built once, not per point.
enum Sampler<'a> {
    Plain(&'a Generator),
    Noise { amplitude: f32, wavelength: f32, noise: Fbm<Perlin> },
    Layered(Vec<Sampler<'a>>),
}

impl<'a> Sampler<'a> {
    fn new(generator: &'a Generator) -> Self {
        match generator {
            &Generator::Noise { amplitude, wavelength, octaves, roughness, seed } => Sampler::Noise {
                amplitude,
                wavelength,
                noise: Fbm::<Perlin>::new(fold_seed(seed))
                    .set_octaves(octaves.max(1) as usize)
                    .set_frequency(1.0)
                    .set_lacunarity(2.0)
                    .set_persistence(f64::from(roughness)),
            },
            Generator::Layered(layers) => Sampler::Layered(layers.iter().map(Sampler::new).collect()),
            _ => Sampler::Plain(generator),
        }
    }

    fn height(&self, p: Vec2) -> f32 {
        match self {
            Sampler::Layered(layers) => layers.iter().map(|layer| layer.height(p)).sum(),
            Sampler::Noise { amplitude, wavelength, noise } => {
                let q = p / *wavelength;
                amplitude * noise.get([f64::from(q.x), f64::from(q.y)]) as f32
            }
            Sampler::Plain(generator) => match generator {
                Generator::Flat { height } => *height,
                Generator::Slope { uphill, angle } => angle.tan() * uphill.dot(p),
                Generator::Stairs { direction, step_height, step_depth } => {
                    step_height * (direction.dot(p) / step_depth).floor()
                }
                Generator::Gaps { direction, width, pitch, depth } => {
                    if direction.dot(p).rem_euclid(*pitch) < *width { -depth } else { 0.0 }
                }
                Generator::Blocks { side, height, seed } => {
                    let cell = (p / *side).floor();
                    height * hash(cell.x as i32, cell.y as i32, *seed)
                }
                Generator::Noise { .. } | Generator::Layered(_) => unreachable!("built as their own samplers"),
            },
        }
    }
}

/// An even draw from 0 to 1 that is always the same for the same cell and seed.
fn hash(x: i32, y: i32, seed: u64) -> f32 {
    let mut z = seed ^ ((x as u32 as u64) << 32 | y as u32 as u64);
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32
}

/// The `noise` crate takes a 32-bit seed; fold both halves of ours into it
/// so every bit of the seed still counts.
fn fold_seed(seed: u64) -> u32 {
    (seed ^ (seed >> 32)) as u32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::terrain::Terrain;

    fn grid() -> Grid {
        Grid::new(Vec2::new(10.0, 6.0), 0.1)
    }

    #[test]
    fn makes_a_field_of_the_given_size() {
        let field = Generator::Flat { height: 0.2 }.generate(&grid());
        assert!(field.size().abs_diff_eq(Vec2::new(10.0, 6.0), 1e-5));
        assert_eq!(field.dimensions(), (101, 61));
        assert_eq!(field.height_range(), (0.2, 0.2));
    }

    #[test]
    fn slope_rises_at_its_angle() {
        let field = Generator::Slope { uphill: Vec2::Y, angle: 0.2 }.generate(&grid());
        let rise = field.height(0.0, 2.0) - field.height(0.0, -2.0);
        assert!((rise - 4.0 * 0.2f32.tan()).abs() < 1e-4);
    }

    #[test]
    fn stairs_have_flat_treads() {
        let stairs = Generator::Stairs { direction: Vec2::X, step_height: 0.15, step_depth: 0.3 };
        let field = stairs.generate(&grid());
        // Mid-tread points of neighbouring steps are one step apart, and a tread is flat.
        assert!((field.height(0.45, 0.0) - field.height(0.15, 0.0) - 0.15).abs() < 1e-5);
        assert!((field.height(0.12, 0.0) - field.height(0.18, 0.0)).abs() < 1e-5);
    }

    #[test]
    fn gaps_are_as_wide_as_asked() {
        let field = Generator::Gaps { direction: Vec2::X, width: 0.3, pitch: 1.0, depth: 0.2 }.generate(&grid());
        assert!((field.height(1.15, 0.0) + 0.2).abs() < 1e-5 && (field.height(-0.85, 2.0) + 0.2).abs() < 1e-5);
        assert_eq!(field.height(1.6, 0.0), 0.0);
    }

    #[test]
    fn blocks_have_flat_tops_of_different_heights() {
        let field = Generator::Blocks { side: 0.5, height: 0.1, seed: 4 }.generate(&grid());
        assert!((field.height(0.12, 0.1) - field.height(0.38, 0.3)).abs() < 1e-6);
        let (lo, hi) = field.height_range();
        assert!(lo >= 0.0 && lo < 0.02 && hi <= 0.1 && hi > 0.08, "{lo} {hi}");
    }

    #[test]
    fn hills_stay_within_their_amplitude_and_repeat_by_seed() {
        let a = Generator::hills(5).generate(&grid());
        let (lo, hi) = a.height_range();
        assert!(lo >= -0.51 && hi <= 0.51 && hi - lo > 0.1, "{lo} {hi}");
        assert_eq!(a, Generator::hills(5).generate(&grid()));
        assert_ne!(a, Generator::hills(6).generate(&grid()));
    }

    #[test]
    fn layers_add_up() {
        let layered = Generator::Layered(vec![Generator::Flat { height: 1.0 }, Generator::rough(1)]);
        let rough = Generator::rough(1).generate(&grid());
        let field = layered.generate(&grid());
        assert!((field.height(1.23, -0.7) - rough.height(1.23, -0.7) - 1.0).abs() < 1e-5);
    }
}
