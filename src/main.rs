mod display;
// Not every part is used by the display yet; the tests exercise the rest.
#[allow(dead_code, unused_imports)]
mod physics;
#[allow(dead_code, unused_imports)]
mod terrain;

use glam::Vec2;

use terrain::{Generator, Grid};

/// Size of the ground shown, in m, and the distance between its height samples.
const TERRAIN_SIZE: Vec2 = Vec2::new(20.0, 20.0);
const TERRAIN_SPACING: f32 = 0.05;

fn main() {
    // Rough ground, different every run. Print the seed so a terrain can be recreated.
    let seed: u64 = rand::random();
    println!("rough terrain seed: {seed}");
    let ground = Generator::Noise{ amplitude: 0.5, wavelength: 2.0, octaves: 4, roughness: 0.5, seed }.generate(&Grid::new(TERRAIN_SIZE, TERRAIN_SPACING));

    if let Err(err) = display::run(ground) {
        eprintln!("display error: {err}");
        std::process::exit(1);
    }


}
