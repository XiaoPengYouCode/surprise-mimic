use crate::rollout::{domain, physics};
use anyhow::{Result, ensure};
use nabla_engine::Engine;
use nabla_mimic::{Evaluation, Mode, Scores, TrackingTask};
use nabla_po::Learner;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

pub struct Trials {
    pub steps: Vec<u32>,
    pub fell: Vec<bool>,
}

pub enum Backend<'a> {
    Metal(&'a Engine),
    #[cfg(feature = "warp-oracle")]
    WarpCpu(&'a mut nabla_engine::WarpOracle),
}

pub fn run(
    mut backend: Backend<'_>,
    task: &TrackingTask,
    policy: &Learner,
    starts: &[u32],
    horizon: usize,
    mut scores: Option<&mut Evaluation>,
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
    for _ in 0..horizon {
        state = crate::scope(|| -> Result<_> {
            let a = if scores.is_some() {
                let (history, goal) = task.eval_actor_inputs(&state)?;
                policy.eval_act(&history, &goal)?
            } else {
                let obs = task.observe(&state, Mode::Eval, &mut rng)?;
                policy.ema_act(&obs.history, &obs.goal)?
            };
            let ctrl = task.control(&state, &a)?;
            let p = match &mut backend {
                Backend::Metal(engine) => {
                    engine.forward(&physics(&state), &ctrl, &domain(&state))?
                }
                #[cfg(feature = "warp-oracle")]
                Backend::WarpCpu(oracle) => oracle.forward(&physics(&state), &ctrl)?,
            };
            let next = task.advance(&state, &a, (p.qpos, p.qvel, p.warm), Mode::Eval)?;
            let (term, trunc) = if let Some(ev) = scores.as_deref_mut() {
                let terms = task.reward(&state, &next, &a)?.values.to_vec2::<f32>()?;
                let (joints, fall) = task.eval_errors(&next)?;
                let joints = joints.to_vec2::<f32>()?;
                for (i, &active) in live.iter().enumerate() {
                    if active {
                        ev.record(
                            i,
                            terms[i].as_slice().try_into()?,
                            joints[i].as_slice().try_into()?,
                            fall[i],
                        )?;
                    }
                }
                let term = fall.iter().map(|f| u8::from(f.is_some())).collect();
                let trunc = next
                    .frames
                    .iter()
                    .map(|&f| Ok(u8::from(f >= task.library().clip_end(f)?)))
                    .collect::<Result<Vec<_>>>()?;
                (term, trunc)
            } else {
                let (term, trunc) = task.ends(&next)?;
                (term.to_vec1::<u8>()?, trunc.to_vec1::<u8>()?)
            };
            for (i, active) in live.iter_mut().enumerate() {
                if *active {
                    result.steps[i] += 1;
                    result.fell[i] = term[i] != 0;
                    *active = term[i] == 0 && trunc[i] == 0;
                }
            }
            Ok(next)
        })?;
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
    let mut evaluation = Evaluation::new(clips)?;
    run(
        backend,
        task,
        policy,
        &starts,
        usize::try_from(horizon)?,
        Some(&mut evaluation),
    )?;
    evaluation.finish()
}
