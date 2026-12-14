// The modules live in the library (src/lib.rs), so src/bin/* can use them too.
use spider_mech::{display, terrain, training};

use glam::Vec2;

use terrain::{Generator, Grid};

/// Size of the ground shown, in m, and the distance between its height samples.
const TERRAIN_SIZE: Vec2 = Vec2::new(20.0, 20.0);
const TERRAIN_SPACING: f32 = 0.05;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "--train") {
        train(&args);
        return;
    }

    // Rough ground, different every run. Print the seed so a terrain can be recreated.
    let seed: u64 = rand::random();
    println!("rough terrain seed: {seed}");
    let ground = Generator::Noise{ amplitude: 0.5, wavelength: 2.0, octaves: 4, roughness: 0.5, seed }.generate(&Grid::new(TERRAIN_SIZE, TERRAIN_SPACING));

    if let Err(err) = display::run(ground) {
        eprintln!("display error: {err}");
        std::process::exit(1);
    }


}

/// `--train [--envs N] [--episode-seconds S]`: trains in the background and
/// replays each round's winner in the window. A round lasts one episode.
fn train(args: &[String]) {
    let number = |flag: &str| -> Option<f32> {
        let i = args.iter().position(|a| a == flag)?;
        match args.get(i + 1).and_then(|n| n.parse().ok()) {
            Some(n) => Some(n),
            None => {
                eprintln!("{flag} needs a number");
                std::process::exit(2);
            }
        }
    };
    let mut config = training::TrainConfig::default();
    let mut env_config = training::EnvConfig::default();
    if let Some(n) = number("--envs") {
        config.environments = n as usize;
    }
    if let Some(seconds) = number("--episode-seconds") {
        env_config.max_steps = (seconds * 60.0).round().max(1.0) as u32;
    }
    config.seed = rand::random();
    let run = training::run::start(config, env_config);
    if let Err(err) = display::run_training(run) {
        eprintln!("display error: {err}");
        std::process::exit(1);
    }
}
