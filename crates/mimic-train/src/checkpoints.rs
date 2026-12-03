use crate::{Assets, ITERATIONS, directory_for_checkpoint};
use anyhow::{Context, Result, ensure};
use clap::Args;
use serde::{Deserialize, Serialize};
use std::{
    collections::VecDeque,
    fs,
    num::NonZeroUsize,
    path::{Path, PathBuf},
    process::Command,
    time::{Duration, Instant},
};

#[derive(Args, Clone, Copy, Serialize)]
pub struct CheckpointOptions {
    /// Run the 40-clip evaluation every N iterations. Use 0 for a separate evaluation run.
    #[arg(long, default_value_t = 4000)]
    evaluate_every: u64,
    /// Keep the newest N full checkpoints in addition to the best evaluated checkpoint.
    #[arg(long,default_value_t=NonZeroUsize::new(2).expect("two is nonzero"))]
    keep_checkpoints: NonZeroUsize,
}

#[derive(Deserialize)]
struct Evaluation {
    mean_normalized_return: f64,
}

pub struct Checkpoints {
    output: PathBuf,
    options: CheckpointOptions,
    recent: VecDeque<u64>,
    best: Option<(u64, f64)>,
}
impl Checkpoints {
    pub fn new(output: &Path, options: CheckpointOptions) -> Result<Self> {
        ensure!(
            options.evaluate_every == 0
                || (options.evaluate_every >= 4000 && options.evaluate_every.is_multiple_of(1000)),
            "--evaluate-every must be 0 or a multiple of 1000 at least 4000"
        );
        Ok(Self {
            output: output.to_owned(),
            options,
            recent: VecDeque::new(),
            best: None,
        })
    }
    fn evaluate(&self, assets: &Assets, iteration: u64) -> Result<f64> {
        let logs = self.output.join("evaluations");
        fs::create_dir_all(&logs)?;
        let report = logs.join(format!("step-{iteration:06}.json"));
        let checkpoint = directory_for_checkpoint(&self.output, iteration);
        let status = Command::new(std::env::current_exe()?)
            .arg("evaluate")
            .arg("--model")
            .arg(&assets.model)
            .arg("--motions")
            .arg(&assets.motions)
            .arg("--checkpoint")
            .arg(&checkpoint)
            .arg("--output")
            .arg(&report)
            .status()
            .context("launch isolated checkpoint evaluation")?;
        ensure!(
            status.success(),
            "evaluation of {} failed with {status}",
            checkpoint.display()
        );
        let score: Evaluation = serde_json::from_reader(fs::File::open(report)?)?;
        ensure!(
            score.mean_normalized_return.is_finite(),
            "nonfinite checkpoint score"
        );
        Ok(score.mean_normalized_return)
    }
    pub fn record(&mut self, assets: &Assets, iteration: u64) -> Result<Duration> {
        let mut elapsed = Duration::ZERO;
        let score = if self.options.evaluate_every != 0
            && (iteration == ITERATIONS || iteration.is_multiple_of(self.options.evaluate_every))
        {
            let start = Instant::now();
            let r = self.evaluate(assets, iteration)?;
            elapsed = start.elapsed();
            Some(r)
        } else {
            None
        };
        self.retain(iteration, score)?;
        Ok(elapsed)
    }
    fn retain(&mut self, iteration: u64, score: Option<f64>) -> Result<()> {
        self.recent.push_back(iteration);
        let mut expired = Vec::new();
        if let Some(score) = score
            && self.best.is_none_or(|(_, best)| score > best)
        {
            let tmp = self.output.join(".best-checkpoint.pending");
            let info = serde_json::json!({"checkpoint":format!("step-{iteration:06}"),"mean_normalized_return":score});
            fs::write(&tmp, serde_json::to_vec_pretty(&info)?)?;
            fs::rename(tmp, self.output.join("best-checkpoint.json"))?;
            if let Some((former, _)) = self.best.replace((iteration, score)) {
                expired.push(former);
            }
        }
        if self.recent.len() > self.options.keep_checkpoints.get()
            && let Some(old) = self.recent.pop_front()
        {
            expired.push(old);
        }
        expired.sort_unstable();
        expired.dedup();
        for old in expired {
            if self.best.is_none_or(|(best, _)| best != old) && !self.recent.contains(&old) {
                fs::remove_dir_all(directory_for_checkpoint(&self.output, old))?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn keeps_recent_and_best_separately() -> Result<()> {
        let tmp = std::env::temp_dir().join(format!("mimic-retention-{}", std::process::id()));
        fs::create_dir(&tmp)?;
        let mut c = Checkpoints::new(
            &tmp,
            CheckpointOptions {
                evaluate_every: 4000,
                keep_checkpoints: NonZeroUsize::new(2).unwrap(),
            },
        )?;
        for (it, score) in [
            (4000, Some(0.7)),
            (5000, None),
            (6000, None),
            (7000, None),
            (8000, Some(0.6)),
            (9000, None),
        ] {
            fs::create_dir(directory_for_checkpoint(&tmp, it))?;
            c.retain(it, score)?;
        }
        assert!(directory_for_checkpoint(&tmp, 4000).exists());
        assert!(!directory_for_checkpoint(&tmp, 7000).exists());
        fs::create_dir(directory_for_checkpoint(&tmp, 12000))?;
        c.retain(12000, Some(0.8))?;
        assert!(!directory_for_checkpoint(&tmp, 4000).exists());
        assert!(directory_for_checkpoint(&tmp, 9000).exists());
        fs::remove_dir_all(tmp)?;
        Ok(())
    }
}
