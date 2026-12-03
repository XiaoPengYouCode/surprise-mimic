use super::{Corpus, Imagination, trajectory_scores};
use anyhow::{Context, Result};
use candle_core::{Tensor, Var};
use mimic_learn::{Actor, Critic, Dynamics, HORIZON as STEPS, Rollout};
use mimic_metal::{STEPS as SEGMENT, Segment, SegmentInput, SegmentOutput, Weights};
use std::collections::BTreeMap;

pub(super) fn weights(actor: &Actor, world: &Dynamics) -> Weights {
    let mut weights = super::metal_world::weights(world);
    weights.extend(
        actor
            .named_tensors()
            .filter(|(name, _)| !name.ends_with(".count"))
            .map(|(name, value)| (format!("actor.{name}"), value.clone())),
    );
    weights
}

pub(super) fn rollout(
    segment: &Segment,
    weights: &Weights,
    init: Imagination<'_>,
    critic: &Critic,
    vmax: f64,
) -> Result<(Rollout, BTreeMap<String, Tensor>)> {
    let batch = init.frames.len();
    let noise = Tensor::rand(-1f32, 1f32, (STEPS, batch, 93), init.history.device())?
        .broadcast_mul(&init.system.noise)?;
    rollout_with_noise(segment, weights, init, critic, vmax, &noise)
}

fn rollout_with_noise(
    segment: &Segment,
    weights: &Weights,
    init: Imagination<'_>,
    critic: &Critic,
    vmax: f64,
    noise: &Tensor,
) -> Result<(Rollout, BTreeMap<String, Tensor>)> {
    let batch = init.frames.len();
    let mut references = Vec::with_capacity((STEPS + 1) * batch);
    let mut frames = init.frames;
    for _ in 0..=STEPS {
        references.extend_from_slice(&frames);
        for frame in &mut frames {
            *frame = init.corpus.advance(*frame);
        }
    }
    let windows = init
        .corpus
        .windows(&references)?
        .reshape((STEPS + 1, batch, 10, 71))?;
    let mut aux = init.state.aux.clone();
    let mut rep = init.state.rep.clone();
    let mut history = init.history;
    let mut pieces = Vec::with_capacity(STEPS / SEGMENT);
    for t in (0..STEPS).step_by(SEGMENT) {
        let input = SegmentInput {
            aux,
            rep,
            history,
            context: init.context.clone(),
            windows: windows.narrow(0, t, SEGMENT)?,
            noise: noise.narrow(0, t, SEGMENT)?,
        };
        let output = segment.forward(weights, &input)?;
        aux = output.aux.get(SEGMENT - 1)?;
        rep = output.rep.get(SEGMENT - 1)?;
        history = output.history.clone();
        pieces.push((input, output));
    }

    let states = |f: fn(&SegmentOutput) -> &Tensor| -> Result<Var> {
        let tensors: Vec<_> = pieces.iter().map(|(_, o)| f(o)).collect();
        Ok(Var::from_tensor(&Tensor::cat(&tensors, 0)?)?)
    };
    let aux = states(|p| &p.aux)?;
    let rep = states(|p| &p.rep)?;
    let actions = states(|p| &p.actions)?;
    let (reward, done) = trajectory_scores(
        init.system,
        init.corpus,
        &aux,
        &rep,
        &actions,
        &init.trajectory.first_previous,
        &references[..STEPS * batch],
    )?;
    let initial_and_predicted =
        |first: &Tensor, next: &Tensor| Tensor::cat(&[first.unsqueeze(0)?, next.clone()], 0);
    let poses = initial_and_predicted(&init.state.aux, &aux)?.flatten_to(1)?;
    let goals = Corpus::window_goals(&poses, &windows.flatten_to(1)?)?;
    let world_goals = goals.world.reshape((STEPS + 1, batch, 670))?;
    let represented = initial_and_predicted(&init.state.rep, &rep)?;
    let context = init
        .context
        .unsqueeze(0)?
        .broadcast_as((STEPS + 1, batch, 33))?;
    let inputs = Tensor::cat(&[represented, world_goals, context], 2)?;
    let result = Rollout::from_scores(
        critic,
        inputs.narrow(0, 0, STEPS)?,
        &inputs.get(STEPS)?,
        &reward,
        &done,
        vmax,
    )?;
    let loss = result.returns.mean_all()?.neg()?;
    let score_grad = loss.backward()?;
    let gradient = |v: &Var| {
        score_grad
            .get(v)
            .context("missing derivative of trajectory score")
    };
    let da = gradient(&aux)?;
    let dr = gradient(&rep)?;
    let du = gradient(&actions)?;
    let mut next_aux = aux.get(STEPS - 1)?.zeros_like()?;
    let mut next_rep = rep.get(STEPS - 1)?.zeros_like()?;
    let mut next_history = history.zeros_like()?;
    let mut parameters = BTreeMap::<String, Tensor>::new();
    for (part, (input, _)) in pieces.iter().enumerate().rev() {
        let start = part * SEGMENT;
        // Each boundary receives both the instantaneous score gradient and the next segment's VJP.
        let with_next = |score: &Tensor, next: &Tensor| -> Result<Tensor> {
            let last = (score.get(start + SEGMENT - 1)? + next)?.unsqueeze(0)?;
            Ok(Tensor::cat(
                &[score.narrow(0, start, SEGMENT - 1)?, last],
                0,
            )?)
        };
        let cotangent = SegmentOutput {
            aux: with_next(da, &next_aux)?,
            rep: with_next(dr, &next_rep)?,
            actions: du.narrow(0, start, SEGMENT)?,
            history: next_history,
        };
        let grad = segment.reverse(weights, input, &cotangent)?;
        next_aux = grad.aux;
        next_rep = grad.rep;
        next_history = grad.history;
        for (name, value) in grad.parameters {
            match parameters.entry(name) {
                std::collections::btree_map::Entry::Vacant(entry) => {
                    entry.insert(value);
                }
                std::collections::btree_map::Entry::Occupied(mut entry) => {
                    let sum = entry.get().add(&value)?;
                    entry.insert(sum);
                }
            }
        }
    }
    Ok((result, parameters))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::learning::{Batch, Learners};
    use crate::replay::{End, Index, Replay, Row};
    use crate::{Assets, devices, flatten, on_training_thread, system};
    use anyhow::ensure;
    use candle_core::DType;
    use mimic_nexus::env::{Env, Randomization};
    use std::path::Path;

    #[test]
    #[ignore = "requires Metal and downloaded G1 and LAFAN1 assets"]
    fn compiled_rollout_matches_eager_returns_and_all_actor_gradients() -> Result<()> {
        on_training_thread(|| {
            mimic_learn::autoreleasepool(|| pollster::block_on(compare_gradients()))
        })
    }

    async fn compare_gradients() -> Result<()> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let assets = Assets {
            model: root
                .join("upstream/mjlab_research/src/mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml"),
            motions: root.join("data"),
        };
        let (backend, d) = devices()?;
        d.set_seed(89)?;
        let corpus = Corpus::from_files(vec![assets.motions.join("walk1_subject1.csv")], &d)?;
        let env = Env::new(&assets.model, backend, 2, Randomization::Evaluation).await?;
        let mut task = system(&assets, &env, &d)?;
        task.noise = task.noise.zeros_like()?;
        let scale = Tensor::from_slice(&env.scale, (1, 29), &d)?;
        let model = Learners::new(&scale, &task.offset, &d)?;
        let previous = vec![0.04; 2 * 29];
        let mut replay = Replay::new(2, 10);
        for t in 0..10 {
            let frames = vec![110 + t, 240 + t];
            replay.push(Row {
                full: flatten(&corpus.reference(&frames)?)?,
                frame: frames,
                previous: previous.clone(),
                action: previous.clone(),
                ending: vec![End::Continue; 2],
            });
        }
        let indices = [Index { time: 8, env: 0 }, Index { time: 8, env: 1 }];
        let seed = Batch {
            replay: &replay,
            indices: &indices,
            contexts: env.contexts(),
            device: &d,
        };
        let world = model.world.frozen();
        let critic = model.critic.frozen();
        let init = || Imagination::new(&seed, &task, &corpus, &world);
        let weights = weights(&model.actor, &model.world);
        let graph = Segment::new(&d, &task.coord, 2, &weights)?;
        let noise = Tensor::zeros((STEPS, 2, 93), DType::F32, &d)?;
        let (compiled, actual) =
            rollout_with_noise(&graph, &weights, init()?, &critic, 10., &noise)?;
        let eager = mimic_learn::imagine(&model.actor, &critic, init()?, 10.)?;
        let delta = (&compiled.returns - &eager.returns)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        ensure!(delta < 5e-5, "return mismatch {delta}");
        let relative = super::super::tests::compare_adam(
            "actor",
            &eager.returns.mean_all()?.neg()?,
            &actual,
            model.actor.optimizer()?,
            model.actor.optimizer()?,
        )?;
        eprintln!("compiled return max error {delta}, first Adam moment relative L2 {relative}");
        Ok(())
    }
}
