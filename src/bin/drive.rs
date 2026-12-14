//! Drive a trained spider with W A S D.
//!
//! ```text
//! cargo run --release --bin drive -- [WINNER.json] [--level N] [--seed S] [--calibration-steps K]
//! ```
//!
//! Loads the policy of the latest round winner under `runs/` (or of the
//! winner file given) and opens the window with one spider on the GPU
//! physics. W, A, S and D walk it away from, left of, towards and right of
//! the camera; letting go makes it stand.
//!
//! The ground is a curriculum terrain of the winner's level (`--level`
//! overrides it): the same kind of ground it trained on, not the same hills,
//! since a run's terrains are not saved. `--seed` picks the hills.

use std::path::{Path, PathBuf};

use spider_mech::display;
use spider_mech::training::ppo::curriculum_terrain;
use spider_mech::training::{Driver, EnvConfig, TrainConfig, Winner};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let number = |flag: &str| -> Option<u64> {
        let i = args.iter().position(|a| a == flag)?;
        match args.get(i + 1).and_then(|n| n.parse().ok()) {
            Some(n) => Some(n),
            None => fail(&format!("{flag} needs a whole number")),
        }
    };
    let flags_with_values = ["--level", "--seed", "--calibration-steps"];
    let positional = args
        .iter()
        .enumerate()
        .find(|(i, a)| !a.starts_with("--") && (*i == 0 || !flags_with_values.contains(&args[i - 1].as_str())))
        .map(|(_, a)| PathBuf::from(a));

    let winner_path = match positional {
        Some(path) => path,
        None => latest_winner(Path::new("runs")).unwrap_or_else(|| fail("no winners found under runs/: train first with `cargo run --release -- --train`")),
    };
    let text = std::fs::read_to_string(&winner_path).unwrap_or_else(|e| fail(&format!("could not read {}: {e}", winner_path.display())));
    let winner: Winner = serde_json::from_str(&text).unwrap_or_else(|e| fail(&format!("{} is not a winner file: {e}", winner_path.display())));
    // runs/<stamp>/winners/round_N.json → runs/<stamp>/policies/policy_round_N.bpk
    let run = winner_path.parent().and_then(Path::parent).unwrap_or(Path::new("."));
    let policy = run.join("policies").join(format!("policy_round_{:05}.bpk", winner.round));

    let levels = EnvConfig::default().levels;
    let level = number("--level").map(|l| l as usize).unwrap_or(winner.level).min(levels - 1);
    let seed = number("--seed").unwrap_or(1);
    let calibration_steps = number("--calibration-steps").unwrap_or(600) as usize;
    println!(
        "winner of round {} ({}, return {:.1}, level {}): driving {} on level {level}, terrain seed {seed}",
        winner.round,
        winner.outcome,
        winner.episode_return,
        winner.level,
        policy.display()
    );

    let train = TrainConfig::default();
    let terrain = curriculum_terrain(level, levels, train.terrain_size, train.terrain_spacing, seed);
    let driver = Driver::load(&policy, terrain, calibration_steps).unwrap_or_else(|e| fail(&e));
    if let Err(err) = display::run_drive(driver) {
        fail(&format!("display error: {err}"));
    }
}

/// The highest-numbered winner of the most recent run that has any.
fn latest_winner(runs: &Path) -> Option<PathBuf> {
    let mut stamps: Vec<PathBuf> = std::fs::read_dir(runs).ok()?.filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.is_dir()).collect();
    // Run folders are named by their start time in seconds: newest is largest.
    stamps.sort_by_key(|p| (p.file_name().and_then(|n| n.to_str()).and_then(|n| n.parse::<u64>().ok()), p.clone()));
    stamps.iter().rev().find_map(|run| {
        let mut winners: Vec<PathBuf> = std::fs::read_dir(run.join("winners"))
            .ok()?
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "json"))
            .collect();
        winners.sort();
        winners.pop()
    })
}

fn fail(message: &str) -> ! {
    eprintln!("{message}");
    std::process::exit(1);
}
