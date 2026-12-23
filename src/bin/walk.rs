//! Walk the real robot in simulation, with the walking controller alone.
//!
//! ```text
//! cargo run --release --bin walk -- [--terrain flat|bumps|stairs|slope] [--voltage V]
//! cargo run --release --bin walk -- --check
//! cargo run --release --bin walk -- --record FOLDER [--seconds S]
//! ```
//!
//! Opens the window with the robot from `Design/spider_design_params.json`:
//! W, A, S, D walk it and Q, E turn it. `--check` instead walks the design's
//! twelve test cases without a window and prints how each went. `--record`
//! writes a scripted walk as PNG frames, 25 per simulated second.

use std::path::PathBuf;

use glam::Vec2;

use spider_mech::display::{self, walk_view::Recording};
use spider_mech::robot::RobotDesign;
use spider_mech::terrain::{Generator, Grid};
use spider_mech::walking::{trials, WalkConfig, WalkSimulation};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let value = |flag: &str| -> Option<&str> {
        let i = args.iter().position(|a| a == flag)?;
        Some(args.get(i + 1).unwrap_or_else(|| fail(&format!("{flag} needs a value"))))
    };
    let number = |flag: &str, default: f32| -> f32 {
        value(flag).map_or(default, |v| v.parse().unwrap_or_else(|_| fail(&format!("{flag} needs a number"))))
    };
    let design = RobotDesign::load().unwrap_or_else(|e| fail(&e));

    if args.iter().any(|a| a == "--check") {
        let results = trials::run_all(&design);
        println!("Servos on {} V. u: share of the available voltage used.\n", trials::LOW_BATTERY);
        println!("{}", trials::table(&results));
        return;
    }

    let ground = match value("--terrain").unwrap_or("flat") {
        "flat" => Generator::Flat { height: 0.0 },
        "bumps" => Generator::Noise { amplitude: 0.03, wavelength: 0.5, octaves: 3, roughness: 0.4, seed: 3 },
        "stairs" => Generator::Stairs { direction: Vec2::X, step_height: 0.015, step_depth: 0.20 },
        "slope" => Generator::Slope { uphill: Vec2::X, angle: 15f32.to_radians() },
        other => fail(&format!("no terrain called {other}: use flat, bumps, stairs or slope")),
    };
    let terrain = ground.generate(&Grid::new(Vec2::splat(8.0), 0.02));
    let simulation = WalkSimulation::new(WalkConfig::new(design), 1, std::slice::from_ref(&terrain), number("--voltage", 12.0));
    let recording = value("--record").map(|folder| Recording {
        folder: PathBuf::from(folder),
        frame: 0,
        frames: (25.0 * number("--seconds", 16.0)) as usize,
    });
    if let Err(err) = display::run_walk(simulation, terrain, recording) {
        fail(&format!("display error: {err}"));
    }
}

fn fail(message: &str) -> ! {
    eprintln!("{message}");
    std::process::exit(1);
}
