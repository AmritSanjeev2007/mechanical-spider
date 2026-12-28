//! The winner of each round: the best episode any spider finished during
//! it, recorded pose by pose so the display can replay exactly what happened.
//!
//! A *round* is one episode length (`max_steps` policy steps: 20 s of
//! simulated time for the demo spider, 30 s for the planner): long enough for every spider to finish at least
//! one episode. Each spider's current episode is recorded as it runs; when
//! an episode ends with the best return of the round so far, its recording
//! is kept. At the end of the round the kept episode is the winner.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use super::env_kernel::{
    FINISHED_FLAG, FINISHED_FLOATS, FINISHED_LEVEL, FINISHED_MEAN_HEIGHT, FINISHED_OUTCOME, FINISHED_RETURN,
    FINISHED_STEPS,
};
use super::environment::{Observation, StepResult};

/// Most frames per second recorded.
const FRAME_RATE: f32 = 30.0;

/// One recorded episode.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Winner {
    /// Round number, from 1.
    pub round: usize,
    /// Training iteration the round ended on.
    pub iteration: usize,
    pub episode_return: f32,
    /// "success", "fall" or "time-out".
    pub outcome: String,
    /// Episode length in policy steps.
    pub steps: usize,
    #[serde(default = "demo_rate")]
    pub steps_per_second: f32,
    /// Mean head height above the ground, in m.
    pub mean_height: f32,
    /// Curriculum level, which is also the terrain number.
    pub level: usize,
    /// The target point.
    pub target: [f32; 3],
    /// Policy steps between frames.
    pub frame_stride: usize,
    /// Floats per frame: head position (3), orientation (x, y, z, w), joint angles.
    pub pose_len: usize,
    /// The frames, one after another.
    pub frames: Vec<f32>,
}

/// Winners saved before the planner are all the demo spider's.
fn demo_rate() -> f32 {
    60.0
}

impl Winner {
    /// Length of the episode, in s.
    pub fn seconds(&self) -> f32 {
        self.steps as f32 / self.steps_per_second
    }

    pub fn frames_per_second(&self) -> f32 {
        self.steps_per_second / self.frame_stride as f32
    }

    pub fn frame_count(&self) -> usize {
        self.frames.len() / self.pose_len
    }

    pub fn frame(&self, i: usize) -> &[f32] {
        &self.frames[i * self.pose_len..(i + 1) * self.pose_len]
    }
}

/// An episode in progress.
#[derive(Default, Clone)]
struct Recording {
    target: [f32; 3],
    level: usize,
    steps: usize,
    frames: Vec<f32>,
}

/// Records every spider's episode and keeps the best of each round.
pub struct WinnerRecorder {
    pose_len: usize,
    round_steps: usize,
    steps_per_second: f32,
    frame_stride: usize,
    steps_this_round: usize,
    round: usize,
    recordings: Vec<Recording>,
    best: Option<Winner>,
}

impl WinnerRecorder {
    /// For `count` spiders starting in `start`.
    pub fn new(count: usize, pose_len: usize, round_steps: usize, steps_per_second: f32, start: &Observation) -> Self {
        let mut recorder = Self {
            pose_len,
            round_steps,
            steps_per_second,
            frame_stride: (steps_per_second / FRAME_RATE).round().max(1.0) as usize,
            steps_this_round: 0,
            round: 1,
            recordings: vec![Recording::default(); count],
            best: None,
        };
        for env in 0..count {
            recorder.begin(env, start);
        }
        recorder
    }

    fn begin(&mut self, env: usize, observation: &Observation) {
        let recording = &mut self.recordings[env];
        recording.target = [observation.targets[env * 3], observation.targets[env * 3 + 1], observation.targets[env * 3 + 2]];
        recording.level = observation.terrain_index[env] as usize;
        recording.steps = 0;
        recording.frames.clear();
    }

    /// Takes in one step of every spider. `next` is the observation after
    /// it (with new targets for spiders that restarted). Returns the round's
    /// winner when the step ends a round.
    pub fn record(&mut self, result: &StepResult, next: &Observation, iteration: usize) -> Option<Winner> {
        let pose_len = self.pose_len;
        for env in 0..self.recordings.len() {
            let recording = &mut self.recordings[env];
            if recording.steps % self.frame_stride == 0 {
                recording.frames.extend_from_slice(&result.final_poses[env * pose_len..(env + 1) * pose_len]);
            }
            recording.steps += 1;

            let f = &result.finished[env * FINISHED_FLOATS..(env + 1) * FINISHED_FLOATS];
            if f[FINISHED_FLAG] > 0.5 {
                let episode_return = f[FINISHED_RETURN];
                if self.best.as_ref().is_none_or(|b| episode_return > b.episode_return) {
                    self.best = Some(Winner {
                        round: self.round,
                        iteration,
                        episode_return,
                        outcome: match f[FINISHED_OUTCOME] as u32 {
                            1 => "success",
                            2 => "fall",
                            _ => "time-out",
                        }
                        .to_string(),
                        steps: f[FINISHED_STEPS] as usize,
                        mean_height: f[FINISHED_MEAN_HEIGHT],
                        level: f[FINISHED_LEVEL] as usize,
                        target: recording.target,
                        frame_stride: self.frame_stride,
                        steps_per_second: self.steps_per_second,
                        pose_len,
                        frames: std::mem::take(&mut recording.frames),
                    });
                }
                self.begin(env, next);
            }
        }

        self.steps_this_round += 1;
        if self.steps_this_round < self.round_steps {
            return None;
        }
        self.steps_this_round = 0;
        let winner = self.best.take().map(|mut w| {
            w.iteration = iteration;
            w
        });
        self.round += 1;
        winner
    }
}

/// What a winner was trained for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Task {
    /// The planner of the real robot.
    Planner,
    /// The demo spider's end-to-end policy.
    Demo,
}

impl Winner {
    /// Told by the pace of its decisions, which tells every winner file apart.
    pub fn task(&self) -> Task {
        if self.steps_per_second == demo_rate() { Task::Demo } else { Task::Planner }
    }
}

/// The highest-numbered winner of the most recent run of `task` that has any.
pub fn latest_winner(runs: &Path, task: Task) -> Option<PathBuf> {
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
        let last = winners.pop()?;
        let winner: Winner = serde_json::from_str(&std::fs::read_to_string(&last).ok()?).ok()?;
        (winner.task() == task).then_some(last)
    })
}

/// The policy that `winner`, read from `path`, was walking with:
/// `runs/<stamp>/winners/round_N.json` belongs to `runs/<stamp>/policies/policy_round_N.bpk`.
pub fn policy_of(path: &Path, winner: &Winner) -> PathBuf {
    let run = path.parent().and_then(Path::parent).unwrap_or(Path::new("."));
    run.join("policies").join(format!("policy_round_{:05}.bpk", winner.round))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_latest_winner_is_of_the_task_asked_for() {
        let runs = std::env::temp_dir().join(format!("spider_mech_runs_{}", std::process::id()));
        let save = |run: &str, extra: &str| {
            let directory = runs.join(run).join("winners");
            std::fs::create_dir_all(&directory).unwrap();
            let text = format!(
                r#"{{"round":3,"iteration":1,"episode_return":1.0,"outcome":"success","steps":10,{extra}"mean_height":0.1,"level":0,"target":[0,0,0],"frame_stride":1,"pose_len":31,"frames":[]}}"#
            );
            std::fs::write(directory.join("round_00003.json"), text).unwrap();
        };
        save("10", ""); // before planners, files did not say how fast the steps were
        save("20", r#""steps_per_second":10.0,"#);
        let run = |task| latest_winner(&runs, task).unwrap().parent().unwrap().parent().unwrap().file_name().unwrap().to_owned();
        assert_eq!((run(Task::Demo), run(Task::Planner)), ("10".into(), "20".into()));
        std::fs::remove_dir_all(&runs).unwrap();
    }
}
