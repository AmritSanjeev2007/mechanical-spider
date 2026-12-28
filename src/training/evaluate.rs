//! Compares a trained planner with the plain walking code, on ground that
//! neither has seen: `--evaluate [policy.bpk]`.
//!
//! Every kind of ground at every level gets the same robots with the same
//! starts, targets and servos, whoever walks them. Only each robot's first
//! episode counts, so quick failures do not weigh more than long walks.

use std::path::Path;

use burn::prelude::*;

use crate::robot::RobotDesign;

use super::drive::mean_actions;
use super::env_kernel::{FINISHED_FLAG, FINISHED_FLOATS, FINISHED_OUTCOME, FINISHED_RETURN, FINISHED_STEPS};
use super::environment::{Environment, Observation};
use super::model::{Actor, ModelConfig};
use super::planner::{self, walk_to_target, PlannerConfig, PlannerEnvironment, KINDS, MAP_SIDE};
use super::planner_kernel::{ACTIONS, PLANNER_OBSERVATION, PLANNER_STATE, PS_STEPS_TAKEN, PS_TERMS, TERMS, TERM_NAMES};
use super::ppo::{normalizer_path, planner_map, Normalizer};
use super::scan::HeightScan;

/// Ground the training never uses (its seeds are 32-bit).
pub const HELD_OUT_SEED: u64 = 7_000_000_000;

/// Who decides.
pub enum Decider {
    /// The plain walking code, heading for the target in one gait.
    Plain { ripple: bool },
    /// A trained network, without exploration noise.
    Network { actor: Box<Actor>, normalizer: Normalizer },
}

impl Decider {
    pub fn load(policy: &Path) -> Result<Self, String> {
        let actor = ModelConfig::new(PLANNER_OBSERVATION, MAP_SIDE, ACTIONS)
            .init(&Device::default())
            .actor
            .try_load_file(policy)
            .map_err(|e| format!("could not load {}: {e:?}", policy.display()))?;
        let saved = normalizer_path(policy);
        let text = std::fs::read_to_string(&saved).map_err(|e| format!("could not read {}: {e}", saved.display()))?;
        let normalizer = serde_json::from_str(&text).map_err(|e| format!("could not read {}: {e}", saved.display()))?;
        Ok(Self::Network { actor: Box::new(actor), normalizer })
    }

    /// Every robot's outputs, `ACTIONS` each. `map` is of the terrains they stand on.
    pub fn decide(&self, observation: &Observation, map: &HeightScan, device: &Device) -> Vec<f32> {
        match self {
            Self::Plain { ripple } => observation.body.chunks(PLANNER_OBSERVATION).flat_map(|o| walk_to_target(o, *ripple)).collect(),
            Self::Network { actor, normalizer } => {
                let on: Vec<f32> = observation.terrain_index.iter().map(|&t| t as f32).collect();
                let means = mean_actions(actor, map, normalizer, &observation.body, &observation.scan_poses, &on, device);
                means.into_data().try_into_vec::<f32>().unwrap().iter().map(|a| a.clamp(-1.0, 1.0)).collect()
            }
        }
    }
}

/// How one kind of ground at one level went.
#[derive(Debug, Clone, Copy, Default)]
pub struct Score {
    pub robots: usize,
    pub arrived: usize,
    pub fell: usize,
    /// Mean time of those that arrived, in s.
    pub seconds: f32,
    pub mean_return: f32,
}

pub struct Evaluation {
    /// Number `kind * levels + level`.
    pub scores: Vec<Score>,
    pub levels: usize,
    /// Mean reward per decision from each of [`TERM_NAMES`].
    pub terms: [f32; TERMS],
}

/// Walks `each` robots per kind and level for one episode.
pub fn evaluate(design: &RobotDesign, decider: &Decider, config: PlannerConfig, each: usize, seed: u64) -> Evaluation {
    let device = Device::default();
    let settings = planner::train_config();
    let levels = config.levels;
    let steps = config.max_steps;
    let grounds = planner::terrains(levels, settings.terrain_size, settings.terrain_spacing, HELD_OUT_SEED + seed);
    let map: HeightScan = planner_map(&grounds, design, settings.scan_spacing, &device);
    let count = KINDS.len() * levels * each;
    let config = PlannerConfig { curriculum: false, ..config };
    let mut environment = PlannerEnvironment::new(design.clone(), count, &grounds, config, HELD_OUT_SEED + seed);

    let mut outcome: Vec<Option<[f32; FINISHED_FLOATS]>> = vec![None; count];
    let mut observation = environment.observe();
    let ground: Vec<usize> = observation.terrain_index.iter().map(|&t| t as usize).collect();
    for _ in 0..steps {
        let actions = decider.decide(&observation, &map, &device);
        let result = environment.step(&actions);
        for (o, f) in outcome.iter_mut().zip(result.finished.chunks(FINISHED_FLOATS)) {
            if o.is_none() && f[FINISHED_FLAG] > 0.5 {
                *o = Some(f.try_into().unwrap());
            }
        }
        observation = environment.observe();
    }

    let mut scores = vec![Score::default(); KINDS.len() * levels];
    for (o, &g) in outcome.iter().zip(&ground) {
        let o = o.expect("every episode ends within the time limit");
        let s = &mut scores[g];
        s.robots += 1;
        s.mean_return += o[FINISHED_RETURN];
        if o[FINISHED_OUTCOME] == 1.0 {
            s.arrived += 1;
            s.seconds += o[FINISHED_STEPS] / planner::DECISION_RATE;
        } else if o[FINISHED_OUTCOME] == 2.0 {
            s.fell += 1;
        }
    }
    for s in &mut scores {
        s.seconds /= s.arrived.max(1) as f32;
        s.mean_return /= s.robots.max(1) as f32;
    }
    let mut terms = [0.0; TERMS];
    let state = environment.read_state();
    let taken: f32 = state.chunks(PLANNER_STATE).map(|s| s[PS_STEPS_TAKEN]).sum();
    for s in state.chunks(PLANNER_STATE) {
        for (total, term) in terms.iter_mut().zip(&s[PS_TERMS..]) {
            *total += term / taken;
        }
    }
    Evaluation { scores, levels, terms }
}

impl Evaluation {
    pub fn arrived(&self) -> f32 {
        let (a, n) = self.scores.iter().fold((0, 0), |(a, n), s| (a + s.arrived, n + s.robots));
        a as f32 / n as f32
    }

    pub fn fell(&self) -> f32 {
        let (a, n) = self.scores.iter().fold((0, 0), |(a, n), s| (a + s.fell, n + s.robots));
        a as f32 / n as f32
    }

    /// Shares that arrived (and that fell) in %, one row per kind of ground.
    pub fn print(&self, name: &str) {
        println!("\n{name}: {:.0}% arrived, {:.0}% fell", 100.0 * self.arrived(), 100.0 * self.fell());
        print!("{:8}", "level");
        (1..=self.levels).for_each(|l| print!("{l:>10}"));
        println!("{:>10}{:>10}", "time", "return");
        for (kind, row) in KINDS.iter().zip(self.scores.chunks(self.levels)) {
            print!("{kind:8}");
            for s in row {
                let share = |n: usize| 100.0 * n as f32 / s.robots.max(1) as f32;
                print!("{:>10}", format!("{:.0} ({:.0})", share(s.arrived), share(s.fell)));
            }
            let arrived: usize = row.iter().map(|s| s.arrived).sum();
            let time = row.iter().map(|s| s.seconds * s.arrived as f32).sum::<f32>() / arrived.max(1) as f32;
            println!("{time:>8.1} s{:>10.2}", row.iter().map(|s| s.mean_return).sum::<f32>() / row.len() as f32);
        }
        print!("reward per decision:");
        TERM_NAMES.iter().zip(self.terms).for_each(|(n, t)| print!("  {n} {t:.4}"));
        println!();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::training::{TrainConfig, Trainer};

    #[test]
    fn a_saved_planner_can_be_evaluated() {
        let design = RobotDesign::bundled();
        let config = PlannerConfig { levels: 1, max_steps: 3, ..PlannerConfig::default() };
        let settings = TrainConfig { environments: 5, horizon: 2, epochs: 1, minibatches: 1, ..planner::train_config() };
        let trainer = Trainer::for_planner(settings, config.clone(), design.clone(), planner::terrains(1, 2.4, 0.01, 1));
        let directory = std::env::temp_dir().join(format!("spider_mech_evaluate_{}", std::process::id()));
        let decider = Decider::load(&trainer.save_policy(&directory, 1).unwrap()).unwrap();
        // The weights are read from the file when they are first used, so it goes last.
        let result = evaluate(&design, &decider, config, 2, 0);
        std::fs::remove_dir_all(&directory).unwrap();
        assert!(result.scores.iter().all(|s| s.robots == 2 && s.mean_return.is_finite()));
    }
}
