use super::{Batch, PREDICTIONS};
use anyhow::Result;
use candle_core::Tensor;
use mimic_gencoord::GenCoord;
use mimic_learn::Dynamics;
use mimic_metal::{Weights, World};

pub(super) fn weights(model: &Dynamics) -> Weights {
    model
        .named_tensors()
        .filter(|(name, _)| !name.ends_with(".count"))
        .map(|(name, value)| (format!("dynamics.{name}"), value.clone()))
        .collect()
}

pub(super) fn loss_gradient(
    graph: &World,
    weights: &Weights,
    batch: &Batch<'_>,
    coord: &GenCoord,
) -> Result<(Tensor, Weights)> {
    let size = batch.indices.len();
    let full = batch
        .sequence(0..PREDICTIONS + 1, 71, |row| &row.full)?
        .reshape((PREDICTIONS + 1, size, 71))?;
    let actions = batch
        .sequence(0..PREDICTIONS, 29, |row| &row.action)?
        .reshape((PREDICTIONS, size, 29))?;
    graph.loss_gradient(weights, &coord.represent(&full)?, &actions, &batch.ctx()?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        corpus::Corpus,
        flatten,
        learning::tests::compare_adam,
        replay::{End, Index, Replay, Row},
    };
    use anyhow::ensure;
    use candle_core::{DType, Device};
    use std::path::Path;

    #[test]
    #[ignore = "requires Metal and the downloaded G1 LAFAN1 walking clip"]
    fn compiled_world_matches_eight_step_loss_and_all_gradients() -> Result<()> {
        crate::on_training_thread(|| {
            mimic_learn::autoreleasepool(|| {
                let device = Device::new_metal(0)?;
                device.set_seed(54)?;
                let path =
                    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/walk1_subject1.csv");
                let corpus = Corpus::from_files(vec![path], &device)?;
                let mut replay = Replay::new(2, 12);
                for t in 0..12 {
                    let frames = vec![300 + t, 100 + t];
                    replay.push(Row {
                        full: flatten(&corpus.reference(&frames)?)?,
                        frame: frames,
                        previous: vec![],
                        action: (0..58).map(|j| (0.13 * (j + 3 * t) as f32).sin()).collect(),
                        ending: vec![End::Continue; 2],
                    });
                }
                let indices = [Index { time: 2, env: 1 }, Index { time: 1, env: 0 }];
                let batch = Batch {
                    replay: &replay,
                    indices: &indices,
                    contexts: &[vec![0.5; 33], vec![0.7; 33]],
                    device: &device,
                };
                let scale = Tensor::ones((1, 29), DType::F32, &device)?;
                let world = Dynamics::new(33, &scale, &scale.zeros_like()?)?;
                let coord = GenCoord::new(29, f64::from(0.02f32), 4)?;
                let weights = weights(&world);
                let graph = World::new(&device, &coord, &weights, indices.len(), PREDICTIONS)?;
                let (observed, grads) = loss_gradient(&graph, &weights, &batch, &coord)?;
                let eager = batch.world_loss(&coord, &world)?;
                let relative =
                    ((observed.to_scalar::<f32>()? / eager.to_scalar::<f32>()?) - 1.).abs();
                ensure!(relative < 2e-5, "world loss relative error {relative}");
                let gradient_error = compare_adam(
                    "world",
                    &eager,
                    &grads,
                    world.optimizer()?,
                    world.optimizer()?,
                )?;
                eprintln!(
                    "world loss relative error {relative}, first Adam moment relative L2 {gradient_error}"
                );
                Ok(())
            })
        })
    }
}
