mod agent;
mod env;
mod transition;

use crate::{
    Error, Result,
    checkpoint::put_json,
    sampler::{PROBE_STEPS, ProbeSchedule, Sampler},
};
use crate::{continuation::TrainingRun, evaluate, rollout::Window};
use agent::{Agent, TrackingPolicy};
use burn::{
    data::dataloader::Progress,
    rl::PolicyLearner,
    train::{
        EvaluationItem, EventProcessorTraining, RLComponents, RLComponentsMarker, RLEvent,
        RLEventProcessorType, RLStrategies, RLStrategy, RLTraining,
    },
};
use env::{TrackingEnv, TrackingWorlds};
use nabla_mimic::Mode;
use nabla_po::{HORIZON, Learner, UPDATES, WORLDS};
use nabla_random::Key;
use serde_json::json;
use std::{
    fs::{self, File},
    io::Write,
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, Instant},
};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct Dimensions {
    pub worlds: usize,
    pub horizon: usize,
    pub regression_rows: u32,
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
            .ok_or_else(|| Error::Invalid("window size overflow".into()))?;
        if rows < 4 || !rows.is_multiple_of(4) || u32::try_from(rows).is_err() {
            return Err(Error::Invalid(
                "window must fit u32 and contain four equal nonempty critic minibatches".into(),
            ));
        }
        if dims.regression_rows == 0 {
            return Err(Error::Invalid(
                "actor regression rows must be positive".into(),
            ));
        }
        Ok(dims)
    }
}

/// Train or resume the tracking policy in a new output directory.
pub fn train(data: &Path, out: &Path, schedule: Schedule<'_>) -> Result<()> {
    let (device, engine, task) = crate::runtime(data)?;
    if !(1..=16384).contains(&schedule.chunk_rows) {
        return Err(Error::Invalid("chunk rows must be 1..=16384".into()));
    }
    let valid = task.library().valid_frames();
    let run = if let Some(path) = schedule.resume {
        let run = TrainingRun::restore(path, &device)?;
        if schedule.dimensions(run.dimensions)? != run.dimensions {
            return Err(Error::Invalid(
                "resume requires the checkpoint window and actor regression dimensions".into(),
            ));
        }
        run
    } else {
        let dimensions = schedule.dimensions(Dimensions::default())?;
        let mut learner = Learner::new(schedule.seed, &device)?;
        if let Some(policy) = schedule.init_policy {
            learner
                .load_policy(policy)
                .map_err(|source| Error::file("loading initial policy", policy, source))?;
        }
        TrainingRun {
            learner,
            sampler: Sampler::new(&valid)?,
            dimensions,
            seconds: 0.,
        }
    };
    let seed = run.learner.seed();
    let start_update = usize::try_from(run.learner.iteration())?;
    let mut deadlines = Vec::new();
    if let Some(times) = schedule.checkpoint_seconds {
        for time in times.split(',') {
            let time: u32 = time.trim().parse().map_err(Error::CheckpointSeconds)?;
            if time <= deadlines.last().copied().unwrap_or(0) {
                return Err(Error::Invalid(
                    "checkpoint seconds must be positive and increasing".into(),
                ));
            }
            deadlines.push(time);
        }
        if !deadlines
            .last()
            .is_some_and(|&t| f64::from(t) > run.seconds)
        {
            return Err(Error::Invalid(
                "all checkpoint deadlines have passed".into(),
            ));
        }
    }
    let until = schedule.until_update.unwrap_or(UPDATES);
    if until <= start_update || until > UPDATES {
        return Err(Error::Invalid(format!(
            "last update must follow the checkpoint and be at most {UPDATES}"
        )));
    }
    let Dimensions {
        worlds,
        horizon,
        regression_rows,
    } = run.dimensions;
    let kr = Key::seed(seed).child(0).child(0).child(1);
    if let Some(parent) = out.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    fs::create_dir(out)
        .map_err(|source| Error::file("training needs a new output directory at", out, source))?;
    let ckpt = out.join("ckpt");
    fs::create_dir(&ckpt)?;
    let config = include_str!("../assets/lafan1.toml")
        .replace(
            "hidden = [2048, 1024, 512, 256]",
            &format!("hidden = {:?}", nabla_po::ACTOR_HIDDEN),
        )
        .replace("seed = 0\n", &format!("seed = {seed}\n"))
        .replace("num_envs = 2048\n", &format!("num_envs = {worlds}\n"))
        .replace("horizon = 64\n", &format!("horizon = {horizon}\n"))
        .replace("batch = 16384\n", &format!("batch = {regression_rows}\n"));
    fs::write(out.join("config.resolved.toml"), config)?;
    put_json(
        &out.join("run.json"),
        &json!({"seed":seed,"training_physics":"NablaEngine G1 CubeCL Metal",
        "learner":"Burn", "updates":UPDATES,"worlds":worlds,"horizon":horizon,"regression_rows":regression_rows,
        "chunk_rows":schedule.chunk_rows,"reference_frame_hz":50,"resume_at_update":start_update,
        "actor_hidden":nabla_po::ACTOR_HIDDEN,"linear_frames":cfg!(feature = "linear-frames"),
        "checkpoint_seconds":deadlines,"init_policy":schedule.init_policy}),
    )?;
    let agent = Agent {
        scale: task.action_scale(),
        run,
        chunk_rows: schedule.chunk_rows,
    };
    let worlds_init = TrackingWorlds {
        task: Arc::new(task),
        engine,
        seed: kr,
    };
    let strategy = WindowStrategy {
        out: out.into(),
        deadlines,
        valid,
    };
    let window_steps = worlds * horizon;
    let num_steps = until
        .checked_mul(window_steps)
        .ok_or_else(|| Error::Invalid("environment step limit overflow".into()))?;
    let result = RLTraining::<Components>::new(out, worlds_init)
        .with_application_logger(None)
        .with_inference_device(device)
        .with_learning_strategy(RLStrategies::Custom(Arc::new(strategy)))
        .checkpoint(start_update * window_steps)
        .num_steps(num_steps)
        .label("NablaPO")
        .launch(agent);
    if let Some(e) = result.error {
        return Err(Error::Invalid(e.to_string()));
    }
    if let Some(stop) = result.interrupted {
        return Err(Error::Invalid(
            stop.reason.unwrap_or_else(|| "training interrupted".into()),
        ));
    }
    Ok(())
}

type Components = RLComponentsMarker<TrackingEnv, TrackingWorlds, Agent>;

struct WindowStrategy {
    out: PathBuf,
    deadlines: Vec<u32>,
    valid: Vec<bool>,
}

impl RLStrategy<Components> for WindowStrategy {
    fn train_loop(
        &self,
        mut components: RLComponents<Components>,
        agent: &mut Agent,
        first_step: usize,
        worlds: TrackingWorlds,
    ) -> (TrackingPolicy, RLEventProcessorType<Components>) {
        if let Err(error) = self.train_windows(&mut components, agent, first_step, worlds) {
            components.interrupter.stop(Some(&error.to_string()));
        }
        (agent.policy(), components.event_processor)
    }
}

impl WindowStrategy {
    fn train_windows(
        &self,
        components: &mut RLComponents<Components>,
        agent: &mut Agent,
        first_step: usize,
        init: TrackingWorlds,
    ) -> Result<()> {
        let out = &self.out;
        let deadlines = &self.deadlines;
        let valid = &self.valid;
        let engine = init.engine.as_ref();
        let task = init.task.as_ref();
        let d = &components.inference_device;
        let kr = init.seed;
        let Dimensions {
            worlds, horizon, ..
        } = agent.run.dimensions;
        let window_steps = worlds * horizon;
        let until = components.num_steps / window_steps;
        let seed = agent.run.learner.seed();
        let resumed_seconds = agent.run.seconds;
        let mut pending = deadlines
            .iter()
            .copied()
            .filter(|&t| f64::from(t) > resumed_seconds)
            .peekable();
        let starts = agent.run.sampler.draw(valid, worlds, kr.child(0), d)?;
        let mut state = task.reset(&starts, Mode::Train, kr.child(1))?;
        state.steps = kr.child(1).randints(u32::try_from(worlds)?, 500).collect();
        let mut log = File::create(out.join("training.jsonl"))?;
        let mut last_save = Instant::now();
        let gmax = 0.1 * (1. - 0.99f64.powi(500)) / (1. - 0.99);
        let mut probes = ProbeSchedule::new(&task.library().clips, seed)?;
        let completed_updates = (first_step - 1) / window_steps;
        for it in completed_updates..until {
            if components.interrupter.should_stop() {
                return Ok(());
            }
            let iteration = it + 1;
            let start = Instant::now();
            let key = agent.run.learner.actor_step_key();
            let kr = key.child(0);
            let frames = agent.run.sampler.draw(valid, worlds, kr.child(0), d)?;
            let reset = task.reset(&frames, Mode::Train, kr.child(1))?;
            let window = Window {
                engine,
                task,
                learner: &agent.run.learner,
            };
            let rollout = window.run(state, &reset, horizon, key.child(1))?;
            let optimizer = Instant::now();
            let rewards = rollout.batch.reward.clone();
            let output = agent.train(transition::transitions(rollout.batch));
            let update = output
                .item
                .0
                .as_ref()
                .map_err(|e| Error::Invalid(e.clone()))?;
            d.sync()?;
            let optimizer_s = optimizer.elapsed().as_secs_f64();
            let reward = rewards.mean().into_scalar::<f32>();
            if [rollout.loss, update.actor_loss, update.critic_loss, reward]
                .iter()
                .any(|x| !x.is_finite())
            {
                return Err(Error::Invalid(format!("non-finite update {iteration}")));
            }
            let targets = (update.targets.clone() / gmax)
                .try_into_data()?
                .try_into_vec::<f32>()?;
            state = rollout.state;
            agent.run.sampler.update(&rollout.frames, &targets, valid)?;

            if it >= 300 && (it - 300).is_multiple_of(150) {
                let probes = probes.draw(worlds);
                let starts = probes.iter().map(|p| p.0).collect::<Vec<_>>();
                let trials =
                    evaluate::run(engine, task, &agent.run.learner, &starts, PROBE_STEPS, None)?;
                agent
                    .run
                    .sampler
                    .record_probes(&probes, &trials.steps, &trials.fell)?;
            }
            let seconds = start.elapsed().as_secs_f64();
            agent.run.seconds += seconds;
            let progress = Progress::new(iteration * window_steps, components.num_steps, None);
            components
                .interrupter
                .fail_on_error(components.event_processor.process_train(RLEvent::EnvStep(
                    EvaluationItem::new((), progress.clone(), Some(iteration)),
                )));
            components
                .interrupter
                .fail_on_error(components.event_processor.process_train(RLEvent::TrainStep(
                    EvaluationItem::new(output.item.clone(), progress, Some(iteration)),
                )));
            writeln!(
                log,
                "{}",
                json!({"update":iteration,"update_s":seconds,"training_s":agent.run.seconds,
            "forward_s":rollout.forward_s,"backward_s":rollout.backward_s,"optimizer_s":optimizer_s,
            "env_steps":iteration as u64 * worlds as u64 * horizon as u64,"actor_loss":rollout.loss,
            "actor_regression_loss":update.actor_loss,"critic_loss":update.critic_loss,"reward":reward})
            )?;
            log.flush()?;
            if !deadlines.is_empty() {
                while let Some(time) = pending.next_if(|&time| agent.run.seconds >= f64::from(time))
                {
                    let milestone = out.join("milestones").join(format!("{time}s"));
                    fs::create_dir_all(milestone.join("ckpt"))?;
                    agent.run.save(&milestone)?;
                }
                if pending.peek().is_none() {
                    break;
                }
            } else if iteration == 1
                || iteration.is_multiple_of(1000)
                || iteration == until
                || last_save.elapsed() >= Duration::from_secs(900)
            {
                agent.run.save(out)?;
                last_save = Instant::now();
            } else if iteration.is_multiple_of(250) {
                agent.run.learner.save_policy_at(
                    out.join("ckpt").join(format!("actor_{iteration:06}.npz")),
                    agent.run.seconds,
                )?;
            }
        }
        if pending.peek().is_some() {
            return Err(Error::Invalid(
                "update limit reached before final timed checkpoint".into(),
            ));
        }
        if usize::try_from(agent.run.learner.iteration())? == UPDATES || !deadlines.is_empty() {
            put_json(
                &out.join("complete.json"),
                &json!({"updates":agent.run.learner.iteration(),"training_s":agent.run.seconds}),
            )?;
        }
        Ok(())
    }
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
