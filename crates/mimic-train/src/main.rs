mod checkpoints;
mod corpus;
mod learning;
mod progress;
mod replay;
mod sampler;
mod task;

use anyhow::{Context, Result, ensure};
use candle_core::{DType, Device, Tensor};
use checkpoints::{CheckpointOptions, Checkpoints};
use clap::{Args, Parser, Subcommand};
use corpus::{Corpus, reset_frame};
use khal::backend::GpuBackend;
use learning::{AB, BODIES, Learners, System, Update, WB, append, rows};
use mimic_gencoord::{GenCoord, Kinematics};
use mimic_learn::{Actor, autoreleasepool};
use mimic_nexus::{
    env::{Env, Randomization},
    motion::{CONTROL_DECIMATION, DT, NAMES, PHYSICS_DT},
};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use replay::{End, Replay, Row};
use sampler::ReturnSampler;
use serde_json::json;
use std::{
    fs,
    path::{Path, PathBuf},
    time::Instant,
};

const ENVS: usize = 4096;
const ITERATIONS: u64 = 320_000;
const CAPACITY: usize = 1000;
const MAX_REWARD: f64 = 0.1;
const EPISODE_STEPS: usize = 500;

#[derive(Parser)]
#[command(
    name = "surprise-mimic",
    about = "Train and evaluate the SuperMimic G1 tracker in Nexus"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}
#[derive(Subcommand)]
enum Command {
    Preflight,
    Train {
        #[command(flatten)]
        assets: Assets,
        #[arg(long)]
        output: PathBuf,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long, default_value_t = 128)]
        actor_chunk: usize,
        #[arg(long, default_value_t = 256)]
        world_chunk: usize,
        #[arg(long)]
        warm_start: Option<PathBuf>,
        #[command(flatten)]
        checkpoints: CheckpointOptions,
    },
    Evaluate {
        #[command(flatten)]
        assets: Assets,
        #[arg(long)]
        checkpoint: PathBuf,
        #[arg(long)]
        output: PathBuf,
    },
}
#[derive(Args)]
struct Assets {
    #[arg(long)]
    model: PathBuf,
    #[arg(long)]
    motions: PathBuf,
}

fn devices() -> Result<(GpuBackend, Device)> {
    #[cfg(feature = "cuda")]
    {
        return Ok((
            GpuBackend::Cuda(khal::backend::Cuda::new(0)?),
            Device::new_cuda(0)?,
        ));
    }
    #[cfg(all(not(feature = "cuda"), feature = "metal"))]
    {
        Ok((
            GpuBackend::Metal(khal::backend::Metal::new()?),
            Device::new_metal(0)?,
        ))
    }
    #[cfg(all(not(feature = "cuda"), not(feature = "metal")))]
    {
        Ok((GpuBackend::Cpu, Device::Cpu))
    }
}

fn system(assets: &Assets, e: &Env, d: &Device) -> Result<System> {
    let coord = GenCoord::new(29, f64::from(DT), CONTROL_DECIMATION)?;
    let fk = Kinematics::from_mjcf(&assets.model, &NAMES, &BODIES, d)?;
    let bounds = |i: bool| {
        Tensor::from_vec(
            e.limits
                .iter()
                .map(|&(lo, hi)| if i { hi } else { lo })
                .collect(),
            (1, 29),
            d,
        )
    };
    let objective = task::Tracking::new(bounds(false)?, bounds(true)?);
    let offset = Tensor::from_slice(&e.offset, (1, 29), d)?;
    let widths: Vec<_> = [(3, 0.05f32), (3, 0.2), (29, 0.01), (29, 0.5), (29, 0.)]
        .into_iter()
        .flat_map(|(n, w)| std::iter::repeat_n(w, n))
        .collect();
    Ok(System {
        coord,
        fk,
        objective,
        offset,
        noise: Tensor::from_vec(widths, (1, 93), d)?,
    })
}
fn flatten(t: &Tensor) -> Result<Vec<f32>> {
    Ok(t.flatten_all()?.to_vec1()?)
}
fn preflight() -> serde_json::Value {
    let replay_bytes = ENVS
        * CAPACITY
        * ((71 + 29 + 29) * size_of::<f32>() + size_of::<usize>() + size_of::<End>());
    json!({"environments":ENVS,"control_hz":DT.recip().round() as u32,"sim_hz":PHYSICS_DT.recip().round() as u32,"physics_steps_per_action":CONTROL_DECIMATION,"iterations":ITERATIONS,
        "transitions":ITERATIONS*ENVS as u64,"replay_capacity_per_env":CAPACITY,
        "replay_host_bytes_before_allocator_overhead":replay_bytes,
        "world_batch":WB,"world_batches_per_update":10,"world_horizon":8,
        "actor_batch":AB,"actor_horizon":32,"sim_steps_per_update_group":2.5,
        "reference_hardware":"NVIDIA H100 80 GB SXM5","max_step_reward":MAX_REWARD})
}
fn on_training_thread<T: Send + 'static>(
    f: impl FnOnce() -> Result<T> + Send + 'static,
) -> Result<T> {
    // Nexus validates deeply nested shaders; Candle also walks the 32-step graph recursively.
    std::thread::Builder::new()
        .name("mimic".into())
        .stack_size(64 * 1024 * 1024)
        .spawn(f)?
        .join()
        .map_err(|_| anyhow::anyhow!("training thread panicked"))?
}
async fn scoped_metal_work<T>(work: impl Future<Output = T>) -> T {
    let mut work = std::pin::pin!(work);
    std::future::poll_fn(|cx| autoreleasepool(|| work.as_mut().poll(cx))).await
}

fn main() -> Result<()> {
    on_training_thread(|| autoreleasepool(run))
}
fn run() -> Result<()> {
    pollster::block_on(async {
        match Cli::parse().command {
            Command::Preflight => println!("{}", serde_json::to_string_pretty(&preflight())?),
            Command::Train {
                assets,
                output,
                seed,
                actor_chunk,
                world_chunk,
                warm_start,
                checkpoints,
            } => {
                ensure!(
                    (1..=AB).contains(&actor_chunk) && (1..=WB).contains(&world_chunk),
                    "invalid minibatch chunk size"
                );
                train(
                    &assets,
                    &output,
                    seed,
                    actor_chunk,
                    world_chunk,
                    warm_start.as_deref(),
                    checkpoints,
                )
                .await?
            }
            Command::Evaluate {
                assets,
                checkpoint,
                output,
            } => evaluate(&assets, &checkpoint, &output).await?,
        }
        Ok(())
    })
}

struct Simulation {
    training: bool,
    env: Env,
    frame: Vec<usize>,
    elapsed: Vec<usize>,
    full: Tensor,
    previous: Tensor,
    ctx: Tensor,
    history: Tensor,
}
impl Simulation {
    async fn reset(
        mut env: Env,
        system: &System,
        corpus: &Corpus,
        ids: Vec<usize>,
        training: bool,
        rng: &mut ChaCha8Rng,
        d: &Device,
    ) -> Result<Self> {
        let resets: Vec<_> = ids
            .iter()
            .enumerate()
            .map(|(i, &f)| {
                (
                    i,
                    reset_frame(&corpus.frames[f], &env.limits, rng, training),
                )
            })
            .collect();
        let full = rows(&env.reset_batch(&resets).await?, d)?;
        let n = ids.len();
        let ctx = rows(env.contexts(), d)?;
        let previous = Tensor::zeros((n, 29), DType::F32, d)?;
        let clean = system.sensor(&system.coord.represent(&full)?, &ctx, &previous)?;
        let sensed = if training {
            system.with_noise(&clean)?
        } else {
            clean
        };
        let history = sensed.unsqueeze(1)?.repeat((1, 10, 1))?;
        Ok(Self {
            training,
            env,
            frame: ids.into_iter().map(|f| corpus.advance(f)).collect(),
            elapsed: vec![0; n],
            full,
            previous,
            ctx,
            history,
        })
    }
    async fn advance(
        &mut self,
        task: &System,
        corpus: &Corpus,
        actions: &Tensor,
    ) -> Result<Outcome> {
        let device = actions.device();
        let scale = Tensor::from_slice(&self.env.scale, (1, 29), device)?;
        let targets = actions
            .broadcast_mul(&scale)?
            .broadcast_add(&task.offset)?
            .to_vec2()?;
        let next = rows(&self.env.step(&targets).await?, device)?;
        let state = task.coord.represent(&next)?;
        let goal = task.coord.represent(&corpus.reference(&self.frame)?)?;
        let actual = task.fk.world_frame_bodies(&state)?;
        let reference = task.fk.world_frame_bodies(&goal)?;
        let reward = flatten(&task.objective.reward(
            &state,
            &actual,
            &reference,
            actions,
            &self.previous,
        )?)?;
        let errors = flatten(&task::termination(&state, &goal.aux)?)?;
        let mut ending = Vec::with_capacity(self.frame.len());
        for (i, &f) in self.frame.iter().enumerate() {
            self.elapsed[i] += 1;
            ending.push(
                episode_end(
                    errors[i],
                    reward[i],
                    f == corpus.last(f),
                    self.training.then_some(self.elapsed[i]),
                )
                .with_context(|| {
                    format!("invalid transition in environment {i} at motion frame {f}")
                })?,
            );
        }
        Ok(Outcome {
            next,
            ending,
            reward,
        })
    }
    async fn commit(
        &mut self,
        task: &System,
        corpus: &Corpus,
        outcome: &Outcome,
        actions: &Tensor,
        resets: Vec<(usize, usize)>,
        rng: &mut ChaCha8Rng,
    ) -> Result<()> {
        let training = self.training;
        let device = actions.device();
        for f in &mut self.frame {
            *f = corpus.advance(*f);
        }
        let n = self.frame.len();
        let mut reset_rows = Vec::new();
        let mut reset_mask = vec![0u8; n];
        for (i, f) in resets {
            reset_rows.push((
                i,
                reset_frame(&corpus.frames[f], &self.env.limits, rng, training),
            ));
            reset_mask[i] = 1;
            self.elapsed[i] = 0;
            self.frame[i] = corpus.advance(f);
        }
        self.full = if reset_rows.is_empty() {
            outcome.next.clone()
        } else {
            let mut states = outcome.next.to_vec2::<f32>()?;
            for ((i, _), v) in reset_rows
                .iter()
                .zip(self.env.reset_batch(&reset_rows).await?)
            {
                states[*i] = v;
            }
            rows(&states, device)?
        };
        let mask = Tensor::from_vec(reset_mask, (n, 1), device)?;
        let reset = mask.broadcast_as((n, 29))?;
        self.previous = reset.where_cond(&actions.zeros_like()?, actions)?.detach();
        let clean = task
            .sensor(
                &task.coord.represent(&self.full)?,
                &self.ctx,
                &self.previous,
            )?
            .detach();
        let sensed = if training {
            task.with_noise(&clean)?
        } else {
            clean
        };
        let old = append(&self.history, &sensed)?;
        self.history = mask
            .unsqueeze(2)?
            .broadcast_as((n, 10, 93))?
            .where_cond(&sensed.unsqueeze(1)?.repeat((1, 10, 1))?, &old)?
            .detach();
        Ok(())
    }
}
fn episode_end(
    error: f32,
    reward: f32,
    at_last: bool,
    training_steps: Option<usize>,
) -> Result<End> {
    ensure!(
        error.is_finite() && reward.is_finite(),
        "nonfinite tracking error or reward"
    );
    Ok(match training_steps {
        Some(_) if at_last => End::Clip,
        Some(steps) if steps >= EPISODE_STEPS => End::Timeout,
        _ if error > 1. => End::Terminated,
        _ if at_last => End::Clip,
        _ => End::Continue,
    })
}

struct Outcome {
    next: Tensor,
    reward: Vec<f32>,
    ending: Vec<End>,
}
fn directory_for_checkpoint(output: &Path, iteration: u64) -> PathBuf {
    output.join(format!("step-{iteration:06}"))
}
fn save(learn: &Learners, sampler: &ReturnSampler, output: &Path, iteration: u64) -> Result<()> {
    let to = directory_for_checkpoint(output, iteration);
    let tmp = output.join(format!(".step-{iteration:06}.pending"));
    fs::create_dir(&tmp)?;
    learn.save(&tmp)?;
    serde_json::to_writer(fs::File::create(tmp.join("reset-sampler.json"))?, sampler)?;
    fs::write(tmp.join("iteration"), format!("{iteration}\n"))?;
    fs::rename(&tmp, &to)?;
    Ok(())
}
async fn train(
    assets: &Assets,
    output: &Path,
    seed: u64,
    actor_chunk: usize,
    world_chunk: usize,
    warm_start: Option<&Path>,
    checkpoint_options: CheckpointOptions,
) -> Result<()> {
    let mut checkpoints = Checkpoints::new(output, checkpoint_options)?;
    let (backend, d) = devices()?;
    if !matches!(d, Device::Cpu) {
        d.set_seed(seed)?;
    }
    let learner_backend = if cfg!(all(target_os = "macos", feature = "metal-graph")) && d.is_metal()
    {
        "MPSGraph and Candle"
    } else {
        "Candle"
    };
    let corpus = Corpus::load(&assets.motions, &d)?;
    fs::create_dir(output).with_context(|| format!("new run directory {}", output.display()))?;
    let progress = progress::Progress::start(output)?;
    fs::write(
        output.join("configuration.json"),
        serde_json::to_vec_pretty(
            &json!({"profile":preflight(),"seed":seed,"warm_start":warm_start,"actor_chunk":actor_chunk,"world_chunk":world_chunk,"learner_backend":learner_backend,"checkpoint_options":checkpoint_options}),
        )?,
    )?;
    let env = Env::new(&assets.model, backend, ENVS, Randomization::Training(seed)).await?;
    let system = system(assets, &env, &d)?;
    let scale = Tensor::from_slice(&env.scale, (1, 29), &d)?;
    let mut model = Learners::new(&scale, &system.offset, &d)?;
    let (last_iteration, mut sampler) = if let Some(dir) = warm_start {
        let it: u64 = fs::read_to_string(dir.join("iteration"))?.trim().parse()?;
        ensure!(it < ITERATIONS, "checkpoint already completed training");
        let sampler: ReturnSampler =
            serde_json::from_reader(fs::File::open(dir.join("reset-sampler.json"))?)?;
        ensure!(
            sampler.matches_corpus(corpus.frames.len()),
            "checkpoint corpus mismatch"
        );
        model.restore(dir)?;
        (it, sampler)
    } else {
        (0, ReturnSampler::new(corpus.frames.len()))
    };
    let run_seed = seed.wrapping_add(last_iteration);
    if !matches!(d, Device::Cpu) {
        d.set_seed(run_seed)?;
    }
    let mut rng = ChaCha8Rng::seed_from_u64(run_seed);
    let sample_reset = |sampler: &ReturnSampler, rng: &mut ChaCha8Rng| {
        let f = sampler.draw(rng);
        if f == corpus.last(f) { f - 1 } else { f }
    };
    let ids = (0..ENVS)
        .map(|_| sample_reset(&sampler, &mut rng))
        .collect();
    let mut sim = Simulation::reset(env, &system, &corpus, ids, true, &mut rng, &d).await?;
    let mut pool = Replay::new(ENVS, CAPACITY);
    let mut last_loss = None;
    let start = Instant::now();
    let mut evaluation_time = std::time::Duration::ZERO;
    use std::io::Write;
    let mut log = fs::File::create(output.join("training.jsonl"))?;
    let mut last_checkpoint = Instant::now();
    for iteration in last_iteration + 1..=ITERATIONS {
        progress.set(iteration, "collection", 0, ENVS);
        let mean_reward = scoped_metal_work(async {
            let state = system.coord.represent(&sim.full)?;
            let goals = corpus.goals(&sim.frame, &state.aux)?;
            let policy = model.actor.forward(&sim.history, &goals.actor)?.detach();
            let actions = (&policy + policy.randn_like(0., 0.1)?)?;
            let outcome = sim.advance(&system, &corpus, &actions).await?;
            let mean_reward = outcome.reward.iter().sum::<f32>() / ENVS as f32;
            ensure!(mean_reward.is_finite(), "nonfinite real simulator rewards");
            pool.push(Row {
                full: flatten(&sim.full)?,
                previous: flatten(&sim.previous)?,
                action: flatten(&actions)?,
                frame: sim.frame.clone(),
                ending: outcome.ending.clone(),
            });
            let resets = outcome
                .ending
                .iter()
                .enumerate()
                .filter(|(_, e)| **e != End::Continue)
                .map(|(i, _)| (i, sample_reset(&sampler, &mut rng)))
                .collect();
            sampler.record(&sim.frame, outcome.reward.clone(), &outcome.ending);
            model.world.update_normalizers(&state.rep, &actions)?;
            model.actor.update_normalizers(&sim.history, &goals.actor)?;
            sim.commit(&system, &corpus, &outcome, &actions, resets, &mut rng)
                .await?;
            Ok::<_, anyhow::Error>(mean_reward)
        })
        .await?;
        let mut first_update = false;
        if pool.len() >= 9 && (iteration * 2) / 5 != ((iteration - 1) * 2) / 5 {
            let loss = autoreleasepool(|| {
                model.update(
                    &Update {
                        progress: &progress,
                        system: &system,
                        corpus: &corpus,
                        pool: &pool,
                        ctx: sim.env.contexts(),
                        d: &d,
                        iteration,
                        world_chunk,
                        actor_chunk,
                    },
                    &mut rng,
                )
            })?;
            ensure!(loss.is_finite(), "nonfinite dynamics loss");
            first_update = last_loss.is_none();
            last_loss = Some(loss);
        }
        if iteration % 10 == 0 || iteration == 1 {
            writeln!(
                log,
                "{}",
                json!({"iteration":iteration,"elapsed_s":start.elapsed().as_secs_f64(),"training_s":start.elapsed().saturating_sub(evaluation_time).as_secs_f64(),"real_reward":mean_reward,"dynamics_loss":last_loss})
            )?;
            log.flush()?;
        }
        if checkpoint_due(
            iteration,
            first_update,
            last_loss.is_some(),
            last_checkpoint.elapsed(),
        ) {
            progress.set(iteration, "checkpoint", 0, 1);
            autoreleasepool(|| save(&model, &sampler, output, iteration))?;
            last_checkpoint = Instant::now();
            progress.set(iteration, "checkpoint_retention_and_evaluation", 0, 1);
            evaluation_time += checkpoints.record(assets, iteration)?;
        }
    }
    progress.set(ITERATIONS, "complete", 1, 1);
    Ok(())
}
fn checkpoint_due(
    iteration: u64,
    first_update: bool,
    trained: bool,
    since_save: std::time::Duration,
) -> bool {
    first_update
        || iteration.is_multiple_of(1000)
        || (trained && since_save >= std::time::Duration::from_secs(900))
}
async fn evaluate(assets: &Assets, checkpoint: &Path, output: &Path) -> Result<()> {
    ensure!(!output.exists(), "evaluation output already exists");
    let (backend, d) = devices()?;
    let corpus = Corpus::load(&assets.motions, &d)?;
    let env = Env::new(
        &assets.model,
        backend,
        corpus.clips.len(),
        Randomization::Evaluation,
    )
    .await?;
    let system = system(assets, &env, &d)?;
    let mut actor = Actor::new(93, &d)?;
    actor.load(checkpoint.join("actor.safetensors"))?;
    let ids = corpus.clips.iter().map(|clip| clip.start).collect();
    let mut rng = ChaCha8Rng::seed_from_u64(0);
    let mut sim = Simulation::reset(env, &system, &corpus, ids, false, &mut rng, &d).await?;
    let n = corpus.clips.len();
    let mut active = vec![true; n];
    let mut total = vec![0f64; n];
    let mut completed = vec![false; n];
    let mut steps = vec![0usize; n];
    while active.contains(&true) {
        scoped_metal_work(async {
            let state = system.coord.represent(&sim.full)?;
            let goals = corpus.goals(&sim.frame, &state.aux)?;
            let actions = actor.forward(&sim.history, &goals.actor)?.detach();
            let outcome = sim.advance(&system, &corpus, &actions).await?;
            for i in 0..n {
                if active[i] {
                    total[i] += f64::from(outcome.reward[i]);
                    steps[i] += 1;
                    if outcome.ending[i] != End::Continue {
                        active[i] = false;
                        completed[i] = outcome.ending[i] == End::Clip;
                    }
                }
            }
            sim.commit(&system, &corpus, &outcome, &actions, vec![], &mut rng)
                .await
        })
        .await?;
    }
    let normalized: Vec<_> = corpus
        .clips
        .iter()
        .zip(total)
        .map(|(c, r)| r / (MAX_REWARD * (c.end - c.start - 1) as f64))
        .collect();
    ensure!(
        normalized.iter().all(|v| v.is_finite()),
        "nonfinite normalized clip return"
    );
    let mean_return = normalized.iter().sum::<f64>() / n as f64;
    ensure!(mean_return.is_finite(), "nonfinite mean normalized return");
    let clips:Vec<_>=corpus.clips.iter().enumerate().map(|(i,c)|json!({"clip":c.name,"steps":steps[i],"reference_steps":c.end-c.start-1,"completed":completed[i],"normalized_return":normalized[i]})).collect();
    let report = json!({"checkpoint":checkpoint.file_name().and_then(|n|n.to_str()),"clips":clips,"mean_normalized_return":mean_return,"completion_rate":completed.iter().filter(|&&v|v).count() as f64/n as f64});
    let mut file = fs::File::create_new(output)?;
    serde_json::to_writer_pretty(&mut file, &report)?;
    println!("{report}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn checkpoint_schedule_uses_complete_update_and_wall_time() {
        use std::time::Duration;
        assert!(checkpoint_due(10, true, true, Duration::ZERO));
        assert!(!checkpoint_due(11, false, true, Duration::from_secs(899)));
        assert!(checkpoint_due(11, false, true, Duration::from_secs(900)));
        assert!(!checkpoint_due(5, false, false, Duration::from_secs(1800)));
        assert!(checkpoint_due(1000, false, true, Duration::ZERO));
    }
    #[test]
    fn final_frame_failure_is_not_a_completed_clip() -> Result<()> {
        assert_eq!(episode_end(1.01, 0.01, true, None)?, End::Terminated);
        assert_eq!(episode_end(1., 0.1, true, None)?, End::Clip);
        for (e, r) in [(f32::NAN, 0.), (1., f32::NAN), (f32::INFINITY, 0.)] {
            assert!(episode_end(e, r, true, None).is_err());
            assert!(episode_end(e, r, true, Some(EPISODE_STEPS)).is_err());
        }
        Ok(())
    }

    #[test]
    fn training_sampler_prioritizes_clip_end_then_timeout_over_fall() -> Result<()> {
        let limit = Some(EPISODE_STEPS);
        let earlier = Some(EPISODE_STEPS - 1);
        assert_eq!(episode_end(2., 0.01, true, earlier)?, End::Clip);
        assert_eq!(episode_end(2., 0.01, true, limit)?, End::Clip);
        assert_eq!(episode_end(2., 0.01, false, limit)?, End::Timeout);
        assert_eq!(episode_end(2., 0.01, false, earlier)?, End::Terminated);
        assert_eq!(episode_end(1., 0.01, false, earlier)?, End::Continue);
        Ok(())
    }
}
