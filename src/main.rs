// The modules live in the library (src/lib.rs), so src/bin/* can use them too.
use spider_mech::robot::RobotDesign;
use spider_mech::training::run::Task;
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
    if let Some(at) = args.iter().position(|a| a == "--evaluate") {
        evaluate(args.get(at + 1).filter(|a| !a.starts_with("--")), number(&args, "--each").map_or(8, |n| n as usize), number(&args, "--seed").map_or(0, |n| n as u64));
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

/// `--train [--demo] [--envs N] [--episode-seconds S] [--headless] [--iterations N]`:
/// trains the real robot's planner network (or, with `--demo`, the demo
/// spider's end-to-end policy) in the background and replays each round's
/// winner in the window. A round lasts one episode. `--headless` opens no
/// window.
fn train(args: &[String]) {
    let number = |flag: &str| number(args, flag);
    let has = |flag: &str| args.iter().any(|a| a == flag);
    let mut config = if has("--demo") { training::TrainConfig::default() } else { training::planner::train_config() };
    let mut env_config = training::EnvConfig::default();
    let mut planner_config = training::PlannerConfig::default();
    if let Some(n) = number("--envs") {
        config.environments = n as usize;
    }
    if let Some(seconds) = number("--episode-seconds") {
        env_config.max_steps = (seconds * 60.0).round().max(1.0) as u32;
        planner_config.max_steps = (seconds * training::planner::DECISION_RATE).round().max(1.0) as u32;
    }
    config.seed = rand::random::<u32>() as u64;
    let task = if has("--demo") {
        Task::Demo(env_config)
    } else {
        Task::Planner(planner_config, load_design())
    };
    let run = training::run::start(config, task, number("--iterations").map(|n| n as usize));
    if has("--headless") {
        // The training thread prints as it goes; this ends when it does.
        for message in &run.messages {
            if let training::TrainingMessage::Failed(_) = message {
                std::process::exit(1);
            }
        }
        return;
    }
    if let Err(err) = display::run_training(run) {
        eprintln!("display error: {err}");
        std::process::exit(1);
    }
}

/// `--evaluate [policy.bpk] [--each N] [--seed S]`: compares that planner with
/// the plain walking code on ground neither has seen, N robots per kind and
/// level. Another seed gives other ground.
fn evaluate(policy: Option<&String>, each: usize, seed: u64) {
    use training::evaluate::{evaluate, Decider};
    let design = load_design();
    let mut deciders =
        vec![("plain walking code, tetrapod", Decider::Plain { ripple: false }), ("plain walking code, ripple", Decider::Plain { ripple: true })];
    if let Some(policy) = policy {
        let network = Decider::load(policy.as_ref()).unwrap_or_else(|e| {
            eprintln!("{e}");
            std::process::exit(1);
        });
        deciders.push((policy, network));
    }
    for (name, decider) in &deciders {
        evaluate(&design, decider, training::PlannerConfig::default(), each, seed).print(name);
    }
}

/// The number after `flag`, if the flag is there.
fn number(args: &[String], flag: &str) -> Option<f32> {
    let i = args.iter().position(|a| a == flag)?;
    match args.get(i + 1).and_then(|n| n.parse().ok()) {
        Some(n) => Some(n),
        None => {
            eprintln!("{flag} needs a number");
            std::process::exit(2);
        }
    }
}

fn load_design() -> RobotDesign {
    RobotDesign::load().unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(1);
    })
}
