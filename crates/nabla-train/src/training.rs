use crate::{
    cpu_scores::CpuScorer,
    evaluate,
    rollout::Window,
    sampler::{PROBE_STEPS, Sampler, probe_starts},
};
use anyhow::{Context, Result, ensure};
use candle_core::{Device, Tensor, safetensors};
use nabla_engine::Engine;
use nabla_mimic::{Mode, State, TrackingTask};
use nabla_po::{HORIZON, Learner, UPDATES, WORLDS};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{
    collections::HashMap,
    fs::{self, File},
    io::Write,
    path::Path,
    time::{Duration, Instant},
};

#[derive(Serialize, Deserialize)]
struct Cursor {
    seed: u64,
    update: usize,
    seconds: f64,
    sampler: Sampler,
    rng: ChaCha8Rng,
    probe_rng: ChaCha8Rng,
}

pub fn put_json(path: &Path, object: &impl Serialize) -> Result<()> {
    let dir = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut tmp = tempfile::NamedTempFile::new_in(dir)?;
    serde_json::to_writer_pretty(tmp.as_file_mut(), object)?;
    writeln!(tmp)?;
    tmp.persist(path)?;
    Ok(())
}

pub(crate) fn actor_name(update: usize) -> String {
    format!("actor_{update:06}.npz")
}

fn save(out: &Path, learner: &Learner, state: &State, cursor: &Cursor) -> Result<()> {
    let dir = out.join("ckpt");
    let stage = tempfile::Builder::new()
        .prefix(".pending-")
        .tempdir_in(&dir)?;
    learner.save(stage.path().join("learner.safetensors"))?;
    let d = state.qpos.device();
    let data = HashMap::from([
        ("qpos", state.qpos.clone()),
        ("qvel", state.qvel.clone()),
        ("warm", state.warm.clone()),
        ("history", state.history.clone()),
        ("previous", state.previous.clone()),
        ("friction", state.friction.clone()),
        ("bias", state.bias.clone()),
        ("com", state.com.clone()),
        (
            "frames",
            Tensor::from_slice(&state.frames, state.frames.len(), d)?,
        ),
        (
            "steps",
            Tensor::from_slice(&state.steps, state.steps.len(), d)?,
        ),
    ]);
    safetensors::save(&data, stage.path().join("continuation.safetensors"))?;
    put_json(&stage.path().join("cursor.json"), cursor)?;
    put_json(&stage.path().join("sensor-seeds.json"), &state.noise_keys)?;
    let name = actor_name(cursor.update);
    learner.save_policy_at(stage.path().join(&name), cursor.seconds)?;
    nabla_po::export_tracking_policy(stage.path().join(&name), stage.path().join("deployment"))?;
    let to = dir.join(format!("full_{:06}", cursor.update));
    fs::rename(stage.path(), &to)?;
    fs::hard_link(to.join(name.as_str()), dir.join(name))?;
    let mut previous = fs::read_dir(&dir)?.collect::<std::io::Result<Vec<_>>>()?;
    previous.retain(|e| e.file_name().to_string_lossy().starts_with("full_") && e.path().is_dir());
    previous.sort_by_key(|e| e.file_name());
    let remove = previous.len().saturating_sub(2);
    for entry in previous.into_iter().take(remove) {
        let filename = entry.file_name();
        let number: usize = filename
            .to_str()
            .and_then(|s| s.strip_prefix("full_"))
            .context("invalid full checkpoint name")?
            .parse()?;
        if number != 1 && !number.is_multiple_of(250) {
            fs::remove_file(dir.join(actor_name(number)))?;
        }
        fs::remove_dir_all(entry.path())?;
    }
    Ok(())
}

fn restore(path: &Path, d: &Device) -> Result<(Learner, State, Cursor)> {
    let learner = Learner::load(path.join("learner.safetensors"), d)?;
    let mut map = safetensors::load(path.join("continuation.safetensors"), d)?;
    let mut get = |key: &str| {
        map.remove(key)
            .with_context(|| format!("checkpoint missing {key}"))
    };
    let state = State {
        noise_keys: serde_json::from_reader(File::open(path.join("sensor-seeds.json"))?)?,
        qpos: get("qpos")?,
        qvel: get("qvel")?,
        warm: get("warm")?,
        history: get("history")?,
        previous: get("previous")?,
        friction: get("friction")?,
        com: get("com")?,
        bias: get("bias")?,
        frames: get("frames")?.to_vec1()?,
        steps: get("steps")?.to_vec1()?,
    };
    let cursor: Cursor = serde_json::from_reader(File::open(path.join("cursor.json"))?)?;
    ensure!(
        state.frames.len() == WORLDS
            && state.steps.len() == WORLDS
            && state.noise_keys.len() == WORLDS,
        "checkpoint environment count differs"
    );
    Ok((learner, state, cursor))
}

pub struct Schedule<'a> {
    pub resume: Option<&'a Path>,
    pub until: Option<usize>,
    pub cpu_evaluation: Option<(&'a Path, &'a Path)>,
}

pub fn run(
    task: &TrackingTask,
    engine: &Engine,
    d: &Device,
    out: &Path,
    seed: u64,
    chunk: usize,
    schedule: Schedule<'_>,
) -> Result<()> {
    ensure!(
        (1..=16_384).contains(&chunk),
        "chunk rows must be 1..=16384"
    );
    let valid = task.library().valid_frames();
    let (mut learner, mut state, mut cursor) = match schedule.resume {
        Some(p) => restore(p, d)?,
        None => {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            let sampler = Sampler::new(&valid)?;
            let initial = sampler.draw(&valid, WORLDS, &mut rng)?;
            let mut state = task.reset(&initial, Mode::Train, &mut rng)?;
            for age in &mut state.steps {
                *age = rng.random_range(0..500);
            }
            let learner = Learner::new(seed, d)?;
            (
                learner,
                state,
                Cursor {
                    seed,
                    update: 0,
                    seconds: 0.,
                    sampler,
                    rng,
                    probe_rng: ChaCha8Rng::seed_from_u64(seed.wrapping_add(77)),
                },
            )
        }
    };
    let until = schedule.until.unwrap_or(UPDATES);
    ensure!(
        until > cursor.update && until <= UPDATES,
        "last update must follow the checkpoint and be at most {UPDATES}"
    );
    if let Some(parent) = out.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    fs::create_dir(out)
        .with_context(|| format!("training needs a new output directory: {}", out.display()))?;
    fs::create_dir(out.join("ckpt"))?;
    let config = include_str!("../assets/lafan1.toml")
        .replace("seed = 0\n", &format!("seed = {}\n", cursor.seed));
    fs::write(out.join("config.resolved.toml"), config)?;
    put_json(
        &out.join("run.json"),
        &json!({"seed":cursor.seed,"training_physics":"NablaEngine G1 tree, Metal","updates":UPDATES,"worlds":WORLDS,
        "horizon":HORIZON,"chunk_rows":chunk,"reference_frame_hz":50,"resume_at_update":cursor.update,
        "engine_source":"8050a65daa71fbbcfe84b1b74d85443c2db960fa","learner_source":"55ba53a86121ddcceec908cc233bd3335ce92a48",
        "tracking_source":"9d6bf3a86fb99940f46ef9f3b696b306b6fd7262"}),
    )?;
    let mut log = File::create(out.join("training.jsonl"))?;
    let mut scorer = schedule
        .cpu_evaluation
        .map(|(binary, data)| CpuScorer::new(binary, data, out))
        .transpose()?;
    let mut last_save = Instant::now();
    let gmax = 0.1 * (1. - 0.99f64.powi(500)) / (1. - 0.99);
    for it in cursor.update..until {
        if let Some(s) = &mut scorer {
            s.poll();
        }
        let start = Instant::now();
        let frames = cursor.sampler.draw(&valid, WORLDS, &mut cursor.rng)?;
        let reset = task.reset(&frames, Mode::Train, &mut cursor.rng)?;
        let window = Window {
            engine,
            task,
            learner: &learner,
        };
        let rollout = window.run(state, &reset, HORIZON, &mut cursor.rng)?;
        let optimizer_started = Instant::now();
        let update = crate::scope(|| learner.update(&rollout.batch, task.action_scale(), chunk))?;
        d.synchronize()?;
        let optimizer_s = optimizer_started.elapsed().as_secs_f64();
        ensure!(
            update.actor_loss.is_finite() && update.critic_loss.is_finite(),
            "non-finite update {}",
            it + 1
        );
        let reward = rollout.batch.reward.mean_all()?.to_scalar::<f32>()?;
        let targets = update
            .targets
            .affine(1. / gmax, 0.)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        state = rollout.state;
        cursor.sampler.update(&rollout.frames, &targets, &valid)?;
        drop((rollout.batch, targets, update.targets));
        if it >= 300 && (it - 300) % 150 == 0 {
            let probes = probe_starts(&task.library().clips, WORLDS, &mut cursor.probe_rng)?;
            let starts = probes.iter().map(|p| p.0).collect::<Vec<_>>();
            let result = evaluate::run(
                evaluate::Backend::Metal(engine),
                task,
                &learner,
                &starts,
                PROBE_STEPS,
                None,
            )?;
            cursor
                .sampler
                .record_probes(&probes, &result.steps, &result.fell)?;
        }
        d.synchronize()?;
        let seconds = start.elapsed().as_secs_f64();
        cursor.seconds += seconds;
        cursor.update = it + 1;
        writeln!(
            log,
            "{}",
            json!({"update":cursor.update,"update_s":seconds,"training_s":cursor.seconds,
            "forward_s":rollout.forward_s,"backward_s":rollout.backward_s,"optimizer_s":optimizer_s,
            "env_steps":cursor.update*WORLDS*HORIZON,"actor_loss":rollout.loss,"actor_regression_loss":update.actor_loss,"critic_loss":update.critic_loss,"reward":reward})
        )?;
        log.flush()?;
        if cursor.update == 1
            || cursor.update % 1000 == 0
            || cursor.update == until
            || last_save.elapsed() >= Duration::from_secs(900)
        {
            save(out, &learner, &state, &cursor)?;
            last_save = Instant::now();
        } else if cursor.update % 250 == 0 {
            let rel = out.join("ckpt");
            let tmp = tempfile::NamedTempFile::new_in(&rel)?;
            learner.save_policy_at(tmp.path(), cursor.seconds)?;
            tmp.persist(rel.join(actor_name(cursor.update)))?;
        } else {
            continue;
        }
        if let Some(s) = &mut scorer {
            s.checkpoint(cursor.update, cursor.update == until)?;
        }
    }
    if cursor.update < UPDATES {
        return Ok(());
    }
    put_json(
        &out.join("complete.json"),
        &json!({"updates":cursor.update,"training_s":cursor.seconds}),
    )
}
