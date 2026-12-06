use crate::rollout::{domain, flags, physics};
use anyhow::{Context, Result, ensure};
use burn::tensor::Tensor;
use nabla_engine::{Engine, State as Physics};
use nabla_mimic::{Evaluation, Mode, Scores, State, TrackingTask};
use nabla_po::Learner;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::path::Path;

/// Tracking duration and reason for termination for the adaptive sampler.
pub struct Trials {
    pub steps: Vec<u32>,
    pub fell: Vec<bool>,
}

pub enum Backend<'a> {
    CubeCl(&'a Engine),
    #[cfg(feature = "warp-oracle")]
    WarpCpu(&'a mut nabla_engine::WarpOracle),
}

impl Backend<'_> {
    fn forward(&mut self, state: &State, ctrl: &Tensor<2>) -> Result<Physics> {
        match self {
            Self::CubeCl(engine) => Ok(engine.forward(&physics(state), ctrl, &domain(state))?),
            #[cfg(feature = "warp-oracle")]
            Self::WarpCpu(oracle) => Ok(oracle.forward(&physics(state), ctrl)?),
        }
    }
}

pub fn run(
    backend: Backend<'_>,
    task: &TrackingTask,
    policy: &Learner,
    starts: &[u32],
    horizon: usize,
    scores: Option<&mut Evaluation>,
) -> Result<Trials> {
    run_observed(
        backend,
        task,
        policy,
        starts,
        horizon,
        scores,
        |_, _| Ok(()),
    )
}

fn run_observed(
    mut backend: Backend<'_>,
    task: &TrackingTask,
    policy: &Learner,
    starts: &[u32],
    horizon: usize,
    mut scores: Option<&mut Evaluation>,
    mut observe: impl FnMut(&State, &[bool]) -> Result<()>,
) -> Result<Trials> {
    let n = starts.len();
    ensure!(n > 0 && horizon > 0, "no evaluation steps");
    let mut rng = ChaCha8Rng::seed_from_u64(1);
    let mut state = task.reset(starts, Mode::Eval, &mut rng)?;
    let mut live = vec![true; n];
    let mut result = Trials {
        steps: vec![0; n],
        fell: vec![false; n],
    };
    observe(&state, &live)?;
    for _ in 0..horizon {
        let (history, goal) = task.eval_actor_inputs(&state)?;
        let action = if scores.is_some() {
            policy.eval_act(&history, &goal)?
        } else {
            policy.ema_act(&history, &goal)?
        };
        let ctrl = task.control(&state, &action)?;
        let p = backend.forward(&state, &ctrl)?;
        let next = task.advance(&state, &action, (p.qpos, p.qvel, p.warm), Mode::Eval)?;
        let (term, trunc) = if let Some(ev) = scores.as_deref_mut() {
            let terms = task
                .reward(&state, &next, &action)?
                .values
                .try_into_data()?
                .try_into_vec::<f32>()?;
            let (joints, fall) = task.eval_errors(&next)?;
            let joints = joints.try_into_data()?.try_into_vec::<f32>()?;
            for (i, &active) in live.iter().enumerate() {
                if active {
                    ev.record(
                        i,
                        terms[i * 8..(i + 1) * 8].try_into()?,
                        joints[i * 29..(i + 1) * 29].try_into()?,
                        fall[i],
                    )?;
                }
            }
            let trunc = next
                .frames
                .iter()
                .map(|&f| Ok(f >= task.library().clip_end(f)?))
                .collect::<Result<Vec<_>>>()?;
            (fall.iter().map(Option::is_some).collect(), trunc)
        } else {
            let (term, trunc) = task.ends(&next)?;
            (flags(&term)?, flags(&trunc)?)
        };
        observe(&next, &live)?;
        for (i, active) in live.iter_mut().enumerate().filter(|(_, active)| **active) {
            result.steps[i] += 1;
            result.fell[i] = term[i];
            *active = !term[i] && !trunc[i];
        }
        state = next;
        if !live.iter().any(|&v| v) {
            break;
        }
    }
    Ok(result)
}

pub fn all(backend: Backend<'_>, task: &TrackingTask, policy: &Learner) -> Result<Scores> {
    let clips = &task.library().clips;
    ensure!(clips.len() == 40, "expected all 40 LAFAN1 clips");
    let starts = clips.iter().map(|c| c.start).collect::<Vec<_>>();
    let horizon = clips.iter().map(|c| c.frames - 1).max().unwrap_or(0);
    let mut scores = Evaluation::new(clips)?;
    run(
        backend,
        task,
        policy,
        &starts,
        usize::try_from(horizon)?,
        Some(&mut scores),
    )?;
    scores.finish()
}

pub fn record(
    engine: &Engine,
    task: &TrackingTask,
    policy: &Learner,
    names: &str,
    output: &Path,
) -> Result<()> {
    let mut clips = Vec::new();
    for name in names.split(',').map(str::trim) {
        let clip = task
            .library()
            .clips
            .iter()
            .find(|clip| clip.name == name)
            .with_context(|| format!("unknown clip {name}"))?;
        ensure!(
            !clips
                .iter()
                .any(|other: &nabla_mimic::Clip| other.name == name),
            "duplicate clip {name}"
        );
        clips.push(clip.clone());
    }
    let starts = clips.iter().map(|clip| clip.start).collect::<Vec<_>>();
    let horizon = clips
        .iter()
        .map(|clip| clip.frames - 1)
        .max()
        .context("empty clip list")?;
    let mut scores = Evaluation::new(&clips)?;
    let mut poses = vec![Vec::<[f32; 36]>::new(); clips.len()];
    run_observed(
        Backend::CubeCl(engine),
        task,
        policy,
        &starts,
        usize::try_from(horizon)?,
        Some(&mut scores),
        |state, live| {
            let rows = state.qpos.clone().try_into_data()?.try_into_vec::<f32>()?;
            for ((active, output), row) in live.iter().zip(&mut poses).zip(rows.as_chunks::<36>().0)
            {
                if *active {
                    output.push(*row);
                }
            }
            Ok(())
        },
    )?;
    std::fs::create_dir_all(output)?;
    for ((clip, actual), score) in clips.iter().zip(poses).zip(scores.finish()?.per_clip) {
        ensure!(
            actual.len() == usize::try_from(score.steps)? + 1,
            "missing recorded pose"
        );
        let start = usize::try_from(clip.start)?;
        let reference = task
            .library()
            .qpos
            .clone()
            .slice_dim(0, start..start + actual.len())
            .try_into_data()?
            .try_into_vec::<f32>()?;
        let reference: Vec<&[f32]> = reference
            .as_chunks::<36>()
            .0
            .iter()
            .map(<[_; 36]>::as_slice)
            .collect();
        let actual: Vec<&[f32]> = actual.iter().map(<[_; 36]>::as_slice).collect();
        nabla_train::checkpoint::put_json(
            &output.join(format!("{}.json", clip.name)),
            &serde_json::json!({
                "hz":50, "score":score, "reference":reference, "actual":actual
            }),
        )?;
    }
    Ok(())
}
