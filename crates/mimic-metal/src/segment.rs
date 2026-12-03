use crate::model::Model;
use crate::{
    STEPS, Weights,
    executable::{Executable, Runtime, Symbols},
    graph::{Graph, Value, dimensions},
};
use anyhow::{Context, Result, ensure};
use mimic_gencoord::{GenCoord, graph::Ops};
use std::collections::BTreeMap;

pub(crate) fn compile(
    runtime: &Runtime,
    coord: &GenCoord,
    weights: &Weights,
    batch: usize,
) -> Result<(Executable, Executable)> {
    ensure!(
        batch > 0 && batch.checked_mul(930).is_some(),
        "invalid segment batch size"
    );
    let g = Graph::new();
    let aux = g.input(&[batch, 7]);
    let rep = g.input(&[batch, 68]);
    let history = g.input(&[batch, 10, 93]);
    let context = g.input(&[batch, 33]);
    let windows = g.input(&[STEPS, batch, 10, 71]);
    let noise = g.input(&[STEPS, batch, 93]);
    let inputs = BTreeMap::from([
        ("aux".into(), aux.clone()),
        ("rep".into(), rep.clone()),
        ("history".into(), history.clone()),
        ("context".into(), context.clone()),
        ("windows".into(), windows.clone()),
        ("noise".into(), noise.clone()),
    ]);
    let mut model = Model {
        graph: &g,
        weights,
        inputs,
    };
    let offset = model.weight("dynamics.action_offset", &[1, 29])?;
    let bias = g.affine(&g.part(&context, 4, 29)?, 0.01, 0.)?;
    let (mut aux, mut rep, mut history) = (aux, rep, history);
    let mut poses = Vec::with_capacity(STEPS);
    let mut states = Vec::with_capacity(STEPS);
    let mut actions = Vec::with_capacity(STEPS);
    for t in 0..STEPS {
        let window = g.frame(&windows, t, &[batch, 10, 71])?;
        let action = model.action(&aux, &history, &window, batch)?;
        let prediction = model.prediction(&rep, &action, &context)?;
        (aux, rep) = coord.apply_with(&g, &aux, &rep, &prediction)?;
        let q = g.add(&g.sub(&g.part(&rep, 10, 29)?, &offset)?, &bias)?;
        let sensor = g.cat(&[
            g.part(&rep, 1, 3)?,
            g.part(&rep, 7, 3)?,
            q,
            g.part(&rep, 39, 29)?,
            action.clone(),
        ])?;
        let sensor = g.add(&sensor, &g.frame(&noise, t, &[batch, 93])?)?;
        history = g.join(
            &[
                g.slice(&history, 1, 1, 9)?,
                g.reshape(&sensor, &[batch, 1, 93])?,
            ],
            1,
        );
        poses.push(aux.clone());
        states.push(rep.clone());
        actions.push(action);
    }
    let stack = |values: &[Value], width| g.reshape(&g.join(values, 0), &[STEPS, batch, width]);
    let outputs = Symbols::from([
        ("aux".into(), stack(&poses, 7)?),
        ("rep".into(), stack(&states, 68)?),
        ("actions".into(), stack(&actions, 29)?),
        ("history".into(), history),
    ]);
    let forward = Executable::compile(runtime, &g, &model.inputs, &outputs)?;
    let mut terms = Vec::with_capacity(outputs.len());
    for (name, value) in &outputs {
        let cotangent = g.input(&dimensions(value)?);
        terms.push(g.dot(value, &cotangent)?);
        model.inputs.insert(format!("cot.{name}"), cotangent);
    }
    let (first, rest) = terms.split_first().context("missing segment outputs")?;
    let loss = rest
        .iter()
        .try_fold(first.clone(), |sum, term| g.add(&sum, term))?;
    let wrt: Symbols = model
        .inputs
        .iter()
        .filter(|(name, _)| {
            matches!(name.as_str(), "aux" | "rep" | "history")
                || name.starts_with("actor.encoders.")
                || name.starts_with("actor.decoder.")
        })
        .map(|(name, value)| (name.clone(), value.clone()))
        .collect();
    let result = g.gradients(&loss, wrt)?;
    Ok((
        forward,
        Executable::compile(runtime, &g, &model.inputs, &result)?,
    ))
}
