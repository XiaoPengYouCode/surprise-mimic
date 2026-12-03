use crate::{
    Weights,
    executable::{Executable, Runtime, Symbols},
    graph::Graph,
    model::Model,
};
use anyhow::{Context, Result, ensure};
use candle_core::{Device, Tensor};
use mimic_gencoord::{
    GenCoord, State,
    graph::{Ops, world_error},
};
use objc2::rc::autoreleasepool;

pub struct World {
    runtime: Runtime,
    loss_and_grad: Executable,
}

impl World {
    pub fn new(
        device: &Device,
        coord: &GenCoord,
        weights: &Weights,
        batch: usize,
        steps: usize,
    ) -> Result<Self> {
        ensure!(batch > 0 && steps > 0, "empty world-model batch");
        let frames = steps
            .checked_add(1)
            .context("world sequence length overflow")?;
        autoreleasepool(|_| {
            let runtime = Runtime::new(device, coord)?;
            let g = Graph::new();
            let poses = g.input(&[frames, batch, 7]);
            let states = g.input(&[frames, batch, 68]);
            let actions = g.input(&[steps, batch, 29]);
            let context = g.input(&[batch, 33]);
            let inputs = Symbols::from([
                ("poses".into(), poses.clone()),
                ("states".into(), states.clone()),
                ("actions".into(), actions.clone()),
                ("context".into(), context.clone()),
            ]);
            let mut model = Model {
                graph: &g,
                weights,
                inputs,
            };
            let mut aux = g.frame(&poses, 0, &[batch, 7])?;
            let mut rep = g.frame(&states, 0, &[batch, 68])?;
            let mut losses = Vec::with_capacity(steps);
            for t in 0..steps {
                let a = g.frame(&actions, t, &[batch, 29])?;
                let delta = model.prediction(&rep, &a, &context)?;
                (aux, rep) = coord.apply_with(&g, &aux, &rep, &delta)?;
                let target_aux = g.frame(&poses, t + 1, &[batch, 7])?;
                let target_rep = g.frame(&states, t + 1, &[batch, 68])?;
                losses.push(g.mean(
                    &world_error(&g, &aux, &rep, &target_aux, &target_rep, 29)?,
                    0,
                ));
            }
            let (first, tail) = losses.split_first().context("empty world-model sequence")?;
            let sum = tail
                .iter()
                .try_fold(first.clone(), |sum, loss| g.add(&sum, loss))?;
            let loss = g.reshape(&g.affine(&sum, 1. / steps as f64, 0.)?, &[1])?;
            let parameters = model
                .inputs
                .iter()
                .filter_map(|(name, value)| {
                    let suffix = name.strip_prefix("dynamics.mlp.")?;
                    Some((format!("mlp.{suffix}"), value.clone()))
                })
                .collect();
            let mut outputs = g.gradients(&loss, parameters)?;
            outputs.insert("loss".into(), loss);
            let loss_and_grad = Executable::compile(&runtime, &g, &model.inputs, &outputs)?;
            Ok(Self {
                runtime,
                loss_and_grad,
            })
        })
    }

    /// States include the initial frame, followed by one target frame per action.
    pub fn loss_gradient(
        &self,
        weights: &Weights,
        states: &State,
        actions: &Tensor,
        context: &Tensor,
    ) -> Result<(Tensor, Weights)> {
        autoreleasepool(|_| {
            let mut grads = self.loss_and_grad.run(&self.runtime, |name| match name {
                "poses" => Some(&states.aux),
                "states" => Some(&states.rep),
                "actions" => Some(actions),
                "context" => Some(context),
                _ => weights.get(name),
            })?;
            let loss = grads
                .remove("loss")
                .context("missing world-model loss")?
                .squeeze(0)?;
            Ok((loss, grads))
        })
    }
}
