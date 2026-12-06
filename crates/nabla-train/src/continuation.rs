//! Environment state and training cursor for an exact checkpoint restart.
use crate::training::Cursor;
use anyhow::{Result, ensure};
use burn::tensor::{Device, Tensor, TensorData};
use nabla_mimic::State;
use nabla_po::Learner;
use nabla_random::Keys;
use nabla_train::checkpoint::{publish, put_json};
use safetensors::{Dtype, SafeTensors, tensor::TensorView};
use std::{fs, fs::File, path::Path};

struct Field {
    dtype: Dtype,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

impl Field {
    fn floats<const D: usize>(tensor: &Tensor<D>) -> Result<Self> {
        let values = tensor.clone().try_into_data()?.try_into_vec::<f32>()?;
        Ok(Self {
            dtype: Dtype::F32,
            shape: tensor.dims().to_vec(),
            bytes: values.into_iter().flat_map(f32::to_le_bytes).collect(),
        })
    }

    fn indices(values: &[u32]) -> Self {
        Self {
            dtype: Dtype::U32,
            shape: vec![values.len()],
            bytes: values.iter().flat_map(|x| x.to_le_bytes()).collect(),
        }
    }

    fn view(&self) -> Result<TensorView<'_>> {
        Ok(TensorView::new(
            self.dtype,
            self.shape.clone(),
            &self.bytes,
        )?)
    }
}

pub fn save(out: &Path, learner: &Learner, state: &State, cursor: &Cursor) -> Result<()> {
    publish(out, cursor.update, |stage, name| {
        learner.save(stage.join("learner.safetensors"))?;
        let fields = [
            ("qpos", Field::floats(&state.qpos)?),
            ("qvel", Field::floats(&state.qvel)?),
            ("warm", Field::floats(&state.warm)?),
            ("history", Field::floats(&state.history)?),
            ("previous", Field::floats(&state.previous)?),
            ("friction", Field::floats(&state.friction)?),
            ("bias", Field::floats(&state.bias)?),
            ("com", Field::floats(&state.com)?),
            ("frames", Field::indices(&state.frames)),
            ("steps", Field::indices(&state.steps)),
        ];
        let views = fields
            .iter()
            .map(|(k, v)| Ok((*k, v.view()?)))
            .collect::<Result<Vec<_>>>()?;
        safetensors::serialize_to_file(views, None, &stage.join("continuation.safetensors"))?;
        put_json(&stage.join("cursor.json"), cursor)?;
        put_json(&stage.join("sensor-seeds.json"), &state.noise_keys.words()?)?;
        learner.save_policy_at(stage.join(name), cursor.seconds)?;
        nabla_po::export_tracking_policy(stage.join(name), stage.join("deployment"))?;
        Ok(())
    })
}

pub fn restore(path: &Path, d: &Device) -> Result<(Learner, State, Cursor)> {
    let cursor: Cursor = serde_json::from_reader(File::open(path.join("cursor.json"))?)?;
    let n = cursor.dimensions.worlds;
    let learner = Learner::load(path.join("learner.safetensors"), d)?;
    ensure!(
        usize::try_from(learner.iteration())? == cursor.update,
        "checkpoint has conflicting update numbers"
    );
    let contents = fs::read(path.join("continuation.safetensors"))?;
    let tensors = SafeTensors::deserialize(&contents)?;
    let words = |key: &str, shape: &[usize], dtype| -> Result<&[[u8; 4]]> {
        let view = tensors.tensor(key)?;
        ensure!(
            view.dtype() == dtype && view.shape() == shape,
            "invalid {key}: expected {dtype:?} {shape:?}, found {:?} {:?}",
            view.dtype(),
            view.shape()
        );
        Ok(view.data().as_chunks::<4>().0)
    };
    let floats = |key: &str, shape: &[usize]| -> Result<TensorData> {
        let values = words(key, shape, Dtype::F32)?
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect();
        Ok(TensorData::new(values, shape))
    };
    let indices = |key: &str| -> Result<Vec<u32>> {
        Ok(words(key, &[n], Dtype::U32)?
            .iter()
            .copied()
            .map(u32::from_le_bytes)
            .collect())
    };
    #[derive(serde::Deserialize)]
    #[serde(untagged)]
    enum SensorKeys {
        Threefry(Vec<[u32; 2]>),
        Legacy(Vec<u64>),
    }
    let seeds = match serde_json::from_reader(File::open(path.join("sensor-seeds.json"))?)? {
        SensorKeys::Threefry(keys) => keys,
        SensorKeys::Legacy(seeds) => seeds
            .into_iter()
            .map(|s| [(s >> 32) as u32, s as u32])
            .collect(),
    };
    ensure!(seeds.len() == n, "invalid sensor seed count");
    let state = State {
        qpos: Tensor::from_data(floats("qpos", &[n, 36])?, d),
        qvel: Tensor::from_data(floats("qvel", &[n, 35])?, d),
        warm: Tensor::from_data(floats("warm", &[n, 35])?, d),
        history: Tensor::from_data(floats("history", &[n, 10, 93])?, d),
        previous: Tensor::from_data(floats("previous", &[n, 29])?, d),
        friction: Tensor::from_data(floats("friction", &[n])?, d),
        com: Tensor::from_data(floats("com", &[n, 3])?, d),
        bias: Tensor::from_data(floats("bias", &[n, 29])?, d),
        frames: indices("frames")?,
        steps: indices("steps")?,
        noise_keys: Keys::from_words(&seeds, d),
    };
    Ok((learner, state, cursor))
}
