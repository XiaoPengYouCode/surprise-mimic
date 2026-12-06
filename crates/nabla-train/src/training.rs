use crate::{continuation, evaluate, rollout::Window};
use anyhow::{Context, Result, ensure};
use burn::tensor::Device;
use nabla_engine::Engine;
use nabla_mimic::{Mode, TrackingTask};
use nabla_po::{HORIZON, Learner, UPDATES, WORLDS};
use nabla_random::Key;
use nabla_train::{
    checkpoint::put_json,
    sampler::{PROBE_STEPS, ProbeSchedule, Sampler},
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{
    fs::{self, File},
    io::Write,
    path::Path,
    time::{Duration, Instant},
};

#[derive(Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Dimensions {
    pub worlds: usize,
    horizon: usize,
    regression_rows: u32,
}

impl Default for Dimensions {
    fn default() -> Self {
        Self {
            worlds: WORLDS,
            horizon: HORIZON,
            regression_rows: 16384,
        }
    }
}

#[derive(Serialize, Deserialize)]
pub struct Cursor {
    seed: u64,
    pub update: usize,
    pub seconds: f64,
    sampler: Sampler,
    #[serde(default)]
    pub dimensions: Dimensions,
}

pub struct Schedule<'a> {
    pub seed: u64,
    pub chunk_rows: usize,
    pub resume: Option<&'a Path>,
    pub init_policy: Option<&'a Path>,
    pub until_update: Option<usize>,
    pub checkpoint_seconds: Option<&'a str>,
    pub worlds: Option<usize>,
    pub horizon: Option<usize>,
    pub regression_rows: Option<u32>,
}

impl Schedule<'_> {
    fn dimensions(&self, base: Dimensions) -> Result<Dimensions> {
        let dims = Dimensions {
            worlds: self.worlds.unwrap_or(base.worlds),
            horizon: self.horizon.unwrap_or(base.horizon),
            regression_rows: self.regression_rows.unwrap_or(base.regression_rows),
        };
        let rows = dims
            .worlds
            .checked_mul(dims.horizon)
            .context("window size overflow")?;
        ensure!(
            rows >= 4 && rows.is_multiple_of(4) && u32::try_from(rows).is_ok(),
            "window must fit u32 and contain four equal nonempty critic minibatches"
        );
        ensure!(
            dims.regression_rows > 0,
            "actor regression rows must be positive"
        );
        Ok(dims)
    }
}

pub fn run(
    task: &TrackingTask,
    engine: &Engine,
    d: &Device,
    out: &Path,
    schedule: Schedule<'_>,
) -> Result<()> {
    ensure!(
        (1..=16384).contains(&schedule.chunk_rows),
        "chunk rows must be 1..=16384"
    );
    let valid = task.library().valid_frames();
    let (mut learner, mut state, mut cursor) = if let Some(p) = schedule.resume {
        let (learner, state, cursor) = continuation::restore(p, d)?;
        ensure!(
            schedule.dimensions(cursor.dimensions)? == cursor.dimensions,
            "resume requires the checkpoint window and actor regression dimensions"
        );
        for &f in &state.frames {
            task.library().clip_end(f)?;
        }
        (learner, state, cursor)
    } else {
        let dimensions = schedule.dimensions(Dimensions::default())?;
        let kr = Key::seed(schedule.seed).child(0).child(0).child(1);
        let sampler = Sampler::new(&valid)?;
        let starts = sampler.draw(&valid, dimensions.worlds, kr.child(0), d)?;
        let mut state = task.reset(&starts, Mode::Train, kr.child(1))?;
        state.steps = kr
            .child(1)
            .randints(u32::try_from(dimensions.worlds)?, 500)
            .collect();
        let cursor = Cursor {
            seed: schedule.seed,
            update: 0,
            seconds: 0.,
            sampler,
            dimensions,
        };
        let mut learner = Learner::new(schedule.seed, d)?;
        if let Some(policy) = schedule.init_policy {
            learner
                .load_policy(policy)
                .with_context(|| format!("loading initial policy {}", policy.display()))?;
        }
        (learner, state, cursor)
    };
    let mut deadlines = Vec::new();
    if let Some(times) = schedule.checkpoint_seconds {
        for time in times.split(',') {
            let time: u32 = time
                .trim()
                .parse()
                .context("expected integer checkpoint seconds")?;
            ensure!(
                time > deadlines.last().copied().unwrap_or(0),
                "checkpoint seconds must be positive and increasing"
            );
            deadlines.push(time);
        }
        ensure!(
            deadlines
                .last()
                .is_some_and(|&t| f64::from(t) > cursor.seconds),
            "all checkpoint deadlines have passed"
        );
    }
    let resumed_seconds = cursor.seconds;
    let mut pending = deadlines
        .iter()
        .copied()
        .filter(|&t| f64::from(t) > resumed_seconds)
        .peekable();
    let until = schedule.until_update.unwrap_or(UPDATES);
    ensure!(
        until > cursor.update && until <= UPDATES,
        "last update must follow the checkpoint and be at most {UPDATES}"
    );
    if let Some(parent) = out.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    fs::create_dir(out)
        .with_context(|| format!("training needs a new output directory: {}", out.display()))?;
    let ckpt = out.join("ckpt");
    fs::create_dir(&ckpt)?;
    let Dimensions {
        worlds,
        horizon,
        regression_rows,
    } = cursor.dimensions;
    let config = include_str!("../assets/lafan1.toml")
        .replace(
            "hidden = [2048, 1024, 512, 256]",
            &format!("hidden = {:?}", nabla_po::ACTOR_HIDDEN),
        )
        .replace("seed = 0\n", &format!("seed = {}\n", cursor.seed))
        .replace("num_envs = 2048\n", &format!("num_envs = {worlds}\n"))
        .replace("horizon = 64\n", &format!("horizon = {horizon}\n"))
        .replace("batch = 16384\n", &format!("batch = {regression_rows}\n"));
    fs::write(out.join("config.resolved.toml"), config)?;
    put_json(
        &out.join("run.json"),
        &json!({"seed":cursor.seed,"training_physics":"NablaEngine G1 CubeCL Metal",
        "learner":"Burn", "updates":UPDATES,"worlds":worlds,"horizon":horizon,"regression_rows":regression_rows,
        "chunk_rows":schedule.chunk_rows,"reference_frame_hz":50,"resume_at_update":cursor.update,
        "actor_hidden":nabla_po::ACTOR_HIDDEN,"linear_frames":cfg!(feature = "linear-frames"),
        "checkpoint_seconds":deadlines,"init_policy":schedule.init_policy}),
    )?;
    let mut log = File::create(out.join("training.jsonl"))?;
    let mut last_save = Instant::now();
    let gmax = 0.1 * (1. - 0.99f64.powi(500)) / (1. - 0.99);
    let mut probes = ProbeSchedule::new(&task.library().clips, cursor.seed)?;
    // Reconstruct the upstream probe stream at full-checkpoint restart.
    for _ in (300..cursor.update).step_by(150) {
        probes.draw(worlds);
    }
    for it in cursor.update..until {
        let start = Instant::now();
        let key = learner.actor_step_key();
        let kr = key.child(0);
        let frames = cursor.sampler.draw(&valid, worlds, kr.child(0), d)?;
        let reset = task.reset(&frames, Mode::Train, kr.child(1))?;
        let window = Window {
            engine,
            task,
            learner: &learner,
        };
        let rollout = window.run(state, &reset, horizon, key.child(1))?;
        let optimizer = Instant::now();
        let update = learner.update_with_regression_rows(
            &rollout.batch,
            &task.action_scale(),
            schedule.chunk_rows,
            regression_rows,
        )?;
        d.sync()?;
        let optimizer_s = optimizer.elapsed().as_secs_f64();
        let reward = rollout.batch.reward.clone().mean().into_scalar::<f32>();
        ensure!(
            [rollout.loss, update.actor_loss, update.critic_loss, reward]
                .iter()
                .all(|x| x.is_finite()),
            "non-finite update {}",
            it + 1
        );
        let targets = (update.targets / gmax)
            .try_into_data()?
            .try_into_vec::<f32>()?;
        state = rollout.state;
        cursor.sampler.update(&rollout.frames, &targets, &valid)?;
        drop(rollout.batch);
        if it >= 300 && (it - 300).is_multiple_of(150) {
            let probes = probes.draw(worlds);
            let starts = probes.iter().map(|p| p.0).collect::<Vec<_>>();
            let trials = evaluate::run(
                evaluate::Backend::CubeCl(engine),
                task,
                &learner,
                &starts,
                PROBE_STEPS,
                None,
            )?;
            cursor
                .sampler
                .record_probes(&probes, &trials.steps, &trials.fell)?;
        }
        let seconds = start.elapsed().as_secs_f64();
        cursor.seconds += seconds;
        cursor.update = it + 1;
        writeln!(
            log,
            "{}",
            json!({"update":cursor.update,"update_s":seconds,"training_s":cursor.seconds,
            "forward_s":rollout.forward_s,"backward_s":rollout.backward_s,"optimizer_s":optimizer_s,
            "env_steps":cursor.update as u64 * worlds as u64 * horizon as u64,"actor_loss":rollout.loss,
            "actor_regression_loss":update.actor_loss,"critic_loss":update.critic_loss,"reward":reward})
        )?;
        log.flush()?;
        if !deadlines.is_empty() {
            while let Some(time) = pending.next_if(|&time| cursor.seconds >= f64::from(time)) {
                let milestone = out.join("milestones").join(format!("{time}s"));
                fs::create_dir_all(milestone.join("ckpt"))?;
                continuation::save(&milestone, &learner, &state, &cursor)?;
            }
            if pending.peek().is_none() {
                break;
            }
        } else if cursor.update == 1
            || cursor.update.is_multiple_of(1000)
            || cursor.update == until
            || last_save.elapsed() >= Duration::from_secs(900)
        {
            continuation::save(out, &learner, &state, &cursor)?;
            last_save = Instant::now();
        } else if cursor.update.is_multiple_of(250) {
            learner.save_policy_at(
                ckpt.join(format!("actor_{:06}.npz", cursor.update)),
                cursor.seconds,
            )?;
        }
    }
    ensure!(
        pending.peek().is_none(),
        "update limit reached before final timed checkpoint"
    );
    if cursor.update == UPDATES || !deadlines.is_empty() {
        put_json(
            &out.join("complete.json"),
            &json!({"updates":cursor.update,"training_s":cursor.seconds}),
        )?;
    }
    Ok(())
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;
    use crate::runtime;

    #[test]
    #[ignore = "requires the 40 G1 LAFAN1 clips and an Apple Metal GPU"]
    fn initial_frames_match_upstream_jit_choice() -> Result<()> {
        let (d, _, task) = runtime(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data"))?;
        let valid = task.library().valid_frames();
        let kr = Key::seed(42).child(0).child(0).child(1);
        let frames = Sampler::new(&valid)?.draw(&valid, 2048, kr.child(0), &d)?;
        // FNV-1a of little-endian indices from jitted BinResetSampler.probs and jax.random.choice.
        let digest = frames
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .fold(0xcbf29ce484222325u64, |acc, b| {
                (acc ^ u64::from(b)).wrapping_mul(0x100000001b3)
            });
        assert_eq!(digest, 0x38f495fad84ed59e);
        Ok(())
    }
}
