//! Watch a trained planner walk the real robot.
//!
//! ```text
//! cargo run --release --bin watch -- [POLICY.bpk] [--ground bumps|steps|gaps|blocks|slope]
//!                                    [--level 1-8] [--seed S] [--plain]
//! cargo run --release --bin watch -- --record FOLDER [--seconds S]
//! ```
//!
//! Opens the window with one robot, which walks from target to target; W, A,
//! S and D send it where you want. Without a policy it takes the last one of
//! the latest training run. The ground is new: not what it trained on.
//! `--plain` shows the plain walking code instead, to compare. `--record`
//! writes the walk as PNG frames, 25 per simulated second.

use std::path::{Path, PathBuf};

use spider_mech::display::{self, planner_view::PlannerView, walk_view::Recording};
use spider_mech::robot::RobotDesign;
use spider_mech::training::evaluate::{Decider, HELD_OUT_SEED};
use spider_mech::training::planner::{self, KINDS};
use spider_mech::training::watch;
use spider_mech::training::winners::{latest_winner, policy_of, Task, Winner};

const LEVELS: usize = 8;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let value = |flag: &str| -> Option<&str> {
        let i = args.iter().position(|a| a == flag)?;
        Some(args.get(i + 1).unwrap_or_else(|| fail(&format!("{flag} needs a value"))))
    };
    let number = |flag: &str, default: u64| -> u64 {
        value(flag).map_or(default, |v| v.parse().unwrap_or_else(|_| fail(&format!("{flag} needs a whole number"))))
    };
    let ground = value("--ground").unwrap_or("blocks");
    let kind = KINDS.iter().position(|k| *k == ground).unwrap_or_else(|| fail(&format!("no ground called {ground}: use {}", KINDS.join(", "))));
    let level = number("--level", 5);
    if !(1..=LEVELS as u64).contains(&level) {
        fail(&format!("--level goes from 1 to {LEVELS}"));
    }
    let seed = number("--seed", 1);

    let (decider, who) = if args.iter().any(|a| a == "--plain") {
        (Decider::Plain { ripple: false }, "Plain walking code".to_string())
    } else {
        let policy = args.first().filter(|a| !a.starts_with("--")).map(PathBuf::from).unwrap_or_else(latest_policy);
        println!("policy: {}", policy.display());
        let name = policy.file_stem().unwrap_or_default().to_string_lossy().into_owned();
        (Decider::load(&policy).unwrap_or_else(|e| fail(&e)), format!("Network {name}"))
    };
    let design = RobotDesign::load().unwrap_or_else(|e| fail(&e));
    let settings = planner::train_config();
    let terrain =
        planner::ground_terrain(kind, level as usize - 1, LEVELS, settings.terrain_size, settings.terrain_spacing, HELD_OUT_SEED + seed);
    let mut view = PlannerView::new(watch::start(design, decider, terrain, seed), format!("{who} on {ground}, level {level} of {LEVELS}"));
    view.recording = value("--record").map(|folder| Recording {
        folder: PathBuf::from(folder),
        frame: 0,
        frames: 25 * number("--seconds", 16) as usize,
    });
    if let Err(err) = display::run_planner(view) {
        fail(&format!("display error: {err}"));
    }
}

fn latest_policy() -> PathBuf {
    let path = latest_winner(Path::new("runs"), Task::Planner)
        .unwrap_or_else(|| fail("no trained planner found under runs/: train one with `cargo run --release -- --train`"));
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| fail(&format!("could not read {}: {e}", path.display())));
    let winner: Winner = serde_json::from_str(&text).unwrap_or_else(|e| fail(&format!("{} is not a winner file: {e}", path.display())));
    policy_of(&path, &winner)
}

fn fail(message: &str) -> ! {
    eprintln!("{message}");
    std::process::exit(1);
}
