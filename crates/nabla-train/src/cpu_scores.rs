use crate::training::{actor_name, put_json};
use anyhow::{Context, Result, ensure};
use serde_json::Value;
use std::{
    fs::{self, File},
    path::{Path, PathBuf},
    process::{Child, Command},
};
use tempfile::TempDir;

const CPU_EVAL: [&str; 5] = ["evaluate", "--physics", "warp-cpu", "--device", "cpu"];

struct Job {
    child: Child,
    snapshot: TempDir,
    update: usize,
}

impl Drop for Job {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

pub fn resolve_evaluator(path: &Path) -> Result<PathBuf> {
    let binary = path
        .canonicalize()
        .with_context(|| format!("CPU evaluator {}", path.display()))?;
    let help = Command::new(&binary)
        .args(CPU_EVAL)
        .arg("--help")
        .output()
        .with_context(|| format!("execute CPU evaluator {}", binary.display()))?;
    ensure!(
        help.status.success() && String::from_utf8_lossy(&help.stdout).contains("--checkpoint"),
        "{} must be a nabla binary built with warp-oracle",
        binary.display()
    );
    Ok(binary)
}

pub struct CpuScorer<'a> {
    binary: &'a Path,
    data: &'a Path,
    run: &'a Path,
    scores: PathBuf,
    active: Option<Job>,
    best: Option<f64>,
}

impl<'a> CpuScorer<'a> {
    pub fn new(binary: &'a Path, data: &'a Path, run: &'a Path) -> Result<Self> {
        let scores = run.join("scores");
        fs::create_dir(&scores)?;
        Ok(Self {
            binary,
            data,
            run,
            scores,
            active: None,
            best: None,
        })
    }

    pub fn poll(&mut self) {
        self.finish_previous(false);
    }

    pub fn checkpoint(&mut self, update: usize, final_update: bool) -> Result<()> {
        self.finish_previous(final_update);
        if self.active.is_some() {
            return Ok(());
        }
        let evaluation = self.start(update).and_then(|()| {
            if final_update {
                self.reap(true)
            } else {
                Ok(())
            }
        });
        if let Err(error) = evaluation {
            self.failure(update, &error);
            if final_update {
                return Err(error)
                    .with_context(|| format!("final CPU evaluation of update {update}"));
            }
        }
        Ok(())
    }

    fn finish_previous(&mut self, wait: bool) {
        if let Some(update) = self.active.as_ref().map(|job| job.update)
            && let Err(error) = self.reap(wait)
        {
            self.failure(update, &error);
        }
    }

    fn failure(&self, update: usize, error: &anyhow::Error) {
        eprintln!("CPU evaluation of update {update} failed: {error:#}");
        let report = serde_json::json!({"update":update, "error":format!("{error:#}")});
        if let Err(e) = put_json(
            &self.scores.join(format!("warp-{update:06}.error.json")),
            &report,
        ) {
            eprintln!("Could not record CPU evaluation error for update {update}: {e:#}");
        }
    }

    fn start(&mut self, update: usize) -> Result<()> {
        let snapshot = tempfile::Builder::new()
            .prefix(".scoring-")
            .tempdir_in(&self.scores)?;
        let name = actor_name(update);
        let policy = snapshot.path().join(&name);
        fs::hard_link(self.run.join("ckpt").join(name), &policy)?;
        let child = Command::new(self.binary)
            .args(CPU_EVAL)
            .arg("--data")
            .arg(self.data)
            .arg("--checkpoint")
            .arg(policy)
            .arg("--output")
            .arg(snapshot.path().join("report.json"))
            .env("CANDLE_NUM_THREADS", "1")
            .env("RAYON_NUM_THREADS", "1")
            .spawn()
            .with_context(|| format!("start CPU evaluation of update {update}"))?;
        self.active = Some(Job {
            child,
            snapshot,
            update,
        });
        Ok(())
    }

    fn reap(&mut self, wait: bool) -> Result<()> {
        let Some(mut job) = self.active.take() else {
            return Ok(());
        };
        let status = if wait {
            job.child.wait()?
        } else if let Some(status) = job.child.try_wait()? {
            status
        } else {
            self.active = Some(job);
            return Ok(());
        };
        let update = job.update;
        ensure!(
            status.success(),
            "CPU evaluation of update {update} exited with {status}"
        );
        let report = job.snapshot.path().join("report.json");
        let result: Value =
            serde_json::from_reader(File::open(&report).with_context(|| {
                format!("CPU evaluation of update {update} produced no report")
            })?)?;
        let name = actor_name(update);
        ensure!(
            result["checkpoint"].as_str() == Some(name.as_str())
                && result["device"] == "cpu"
                && result["backend"] == "MuJoCo Warp CPU"
                && result["solver_iterations"] == 10
                && result["protocol"] == "lafan1_nominal_origin"
                && result["scores"]["per_clip"]
                    .as_array()
                    .is_some_and(|clips| clips.len() == 40),
            "unexpected CPU evaluation report for update {update}"
        );
        let score = result["scores"]["full_norm_return"]
            .as_f64()
            .with_context(|| format!("missing full-clip return for update {update}"))?;
        fs::rename(report, self.scores.join(format!("warp-{update:06}.json")))?;
        if self.best.is_none_or(|old| score > old) {
            fs::rename(job.snapshot.path().join(name), self.scores.join("best.npz"))?;
            self.best = Some(score);
        }
        Ok(())
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    fn binary(dir: &Path, script: &str) -> Result<PathBuf> {
        let path = dir.join("evaluator");
        fs::write(&path, format!("#!/bin/sh\nset -eu\n{script}\n"))?;
        fs::set_permissions(&path, fs::Permissions::from_mode(0o755))?;
        Ok(path)
    }

    fn actor(run: &Path, update: usize) -> Result<PathBuf> {
        let path = run.join("ckpt").join(actor_name(update));
        fs::write(&path, update.to_string())?;
        Ok(path)
    }

    fn report(path: &Path, update: usize, score: f64) -> Result<()> {
        put_json(
            path,
            &serde_json::json!({
                "checkpoint": actor_name(update), "device": "cpu", "protocol": "lafan1_nominal_origin",
                "backend": "MuJoCo Warp CPU", "solver_iterations": 10, "scores": {"full_norm_return": score, "per_clip": vec![0; 40]}
            }),
        )
    }

    #[test]
    fn rejects_an_incompatible_evaluator_before_training() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = binary(dir.path(), "echo 'possible values: metal'")?;
        assert!(resolve_evaluator(&path).is_err());
        fs::set_permissions(&path, fs::Permissions::from_mode(0o644))?;
        assert!(resolve_evaluator(&path).is_err());
        Ok(())
    }

    #[test]
    fn scores_rotated_and_final_checkpoints_and_keeps_the_winner() -> Result<()> {
        let run = tempfile::tempdir()?;
        let root = run.path();
        fs::create_dir(root.join("ckpt"))?;
        let bin = binary(
            root,
            r#"
test "$1 $2 $3 $4 $5 $6" = 'evaluate --physics warp-cpu --device cpu --data'
test "$8" = '--checkpoint' && test "${10}" = '--output' && test "$RAYON_NUM_THREADS" = 1 && test "$CANDLE_NUM_THREADS" = 1
while ! test -f "$7/ready"; do sleep 0.02; done
cp "$7/$(cat "$9").json" "${11}"
"#,
        )?;
        let mut scorer = CpuScorer::new(&bin, root, root)?;
        for (update, score) in [(1, 0.3), (3, 0.7), (4, 0.4)] {
            report(&root.join(format!("{update}.json")), update, score)?;
        }
        let first = actor(root, 1)?;
        scorer.checkpoint(1, false)?;
        scorer.checkpoint(2, false)?;
        fs::remove_file(first)?;
        fs::write(root.join("ready"), "")?;
        actor(root, 3)?;
        scorer.checkpoint(3, true)?;
        ensure!(scorer.scores.join("warp-000001.json").is_file());
        ensure!(!scorer.scores.join("warp-000002.json").exists());
        ensure!(scorer.scores.join("warp-000003.json").is_file());
        actor(root, 4)?;
        scorer.checkpoint(4, true)?;
        ensure!(scorer.scores.join("warp-000004.json").is_file());
        assert_eq!(fs::read(scorer.scores.join("best.npz"))?, b"3");
        assert_eq!(fs::read_dir(&scorer.scores)?.count(), 4);
        Ok(())
    }

    #[test]
    fn failed_intermediate_evaluation_still_scores_final_actor() -> Result<()> {
        let run = tempfile::tempdir()?;
        let root = run.path();
        fs::create_dir(root.join("ckpt"))?;
        let bin = binary(
            root,
            r#"
test "$(cat "$9")" != 1 || exit 12
cp "$7/final.json" "${11}"
"#,
        )?;
        report(&root.join("final.json"), 2, 0.5)?;
        let mut scorer = CpuScorer::new(&bin, root, root)?;
        actor(root, 1)?;
        scorer.checkpoint(1, false)?;
        actor(root, 2)?;
        scorer.checkpoint(2, true)?;
        let error = fs::read_to_string(scorer.scores.join("warp-000001.error.json"))?;
        assert!(error.contains("exit status: 12"));
        assert!(scorer.scores.join("warp-000002.json").is_file());
        assert_eq!(fs::read(scorer.scores.join("best.npz"))?, b"2");
        Ok(())
    }

    #[test]
    fn surfaces_nonzero_exit_missing_report_and_invalid_report() -> Result<()> {
        for (script, message) in [
            ("exit 7", "exited with"),
            ("exit 0", "produced no report"),
            (r#"echo '{}' > "${11}""#, "unexpected CPU evaluation report"),
        ] {
            let run = tempfile::tempdir()?;
            let root = run.path();
            fs::create_dir(root.join("ckpt"))?;
            let bin = binary(root, script)?;
            let mut scorer = CpuScorer::new(&bin, root, root)?;
            actor(root, 1)?;
            let error = scorer.checkpoint(1, true).unwrap_err();
            assert!(format!("{error:#}").contains(message), "{error:#}");
            assert!(scorer.scores.join("warp-000001.error.json").is_file());
            assert_eq!(fs::read_dir(&scorer.scores)?.count(), 1);
        }
        Ok(())
    }
}
