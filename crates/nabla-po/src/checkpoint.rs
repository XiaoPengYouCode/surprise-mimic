use std::{fs, path::Path};

use burn::tensor::{DType, Device, Tensor, TensorData};
use safetensors::{Dtype, SafeTensors, tensor::TensorView};

use crate::npz::{self, StoredTensor};

use crate::network::Parameter;
use crate::optim::{Moment, Optimizer};
use crate::{Error, Learner, Result};

fn atomic_write(path: &Path, write: impl FnOnce(&Path) -> Result<()>) -> Result<()> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let file = tempfile::NamedTempFile::new_in(parent)?;
    write(file.path())?;
    file.persist(path).map_err(|e| e.error)?;
    Ok(())
}

fn to_file<const D: usize>(tensor: &Tensor<D>, shape: &[usize]) -> Result<StoredTensor> {
    let data = tensor
        .clone()
        .try_into_data()
        .map_err(|error| Error::TensorData(error.to_string()))?
        .try_into_vec::<f32>()
        .map_err(|error| Error::TensorData(error.to_string()))?;
    Ok(StoredTensor {
        dtype: Dtype::F32,
        shape: shape.to_vec(),
        bytes: data.into_iter().flat_map(f32::to_le_bytes).collect(),
    })
}

fn from_file<'data, const D: usize>(
    get: &impl Fn(&str) -> Result<TensorView<'data>>,
    name: &str,
    shape: &[usize],
    like: &Tensor<D>,
) -> Result<Tensor<D>> {
    let file = get(name)?;
    if file.shape() != shape || file.dtype() != Dtype::F32 {
        return Err(Error::Invalid(format!("invalid checkpoint tensor {name}")));
    }
    let (words, remainder) = file.data().as_chunks::<4>();
    if !remainder.is_empty() {
        return Err(Error::Invalid(format!("unaligned FP32 tensor {name}")));
    }
    let data = words.iter().copied().map(f32::from_le_bytes).collect();
    Ok(Tensor::from_data(
        TensorData::new(data, like.dims()),
        (&like.device(), DType::F32),
    ))
}

fn param_shape<'a>(param: &Parameter, dims: &'a [usize; 2]) -> &'a [usize] {
    if param.is_matrix { dims } else { &dims[1..] }
}

fn store_params<'a>(
    files: &mut Vec<(String, StoredTensor)>,
    prefix: &str,
    params: impl Iterator<Item = &'a Parameter>,
) -> Result<()> {
    for param in params {
        let name = format!("{prefix}/{}", param.name);
        let dims = param.value.dims();
        files.push((name, to_file(&param.value, param_shape(param, &dims))?));
    }
    Ok(())
}

fn load_params<'a, 'data>(
    get: &impl Fn(&str) -> Result<TensorView<'data>>,
    prefix: &str,
    params: impl Iterator<Item = &'a mut Parameter>,
) -> Result<()> {
    for param in params {
        let name = format!("{prefix}/{}", param.name);
        let dims = param.value.dims();
        param.value = from_file(get, &name, param_shape(param, &dims), &param.value)?;
    }
    Ok(())
}

fn store_optimizer<'a>(
    files: &mut Vec<(String, StoredTensor)>,
    prefix: &str,
    optimizer: &Optimizer,
    params: impl Iterator<Item = &'a Parameter>,
) -> Result<()> {
    for (param, moment) in params.zip(&optimizer.state) {
        let name = format!("{prefix}/{}", param.name);
        let dims = param.value.dims();
        let shape = param_shape(param, &dims);
        match moment {
            Moment::Muon(m) => files.push((format!("{name}/m"), to_file(m, shape)?)),
            Moment::Adam(m, v) => {
                files.push((format!("{name}/m"), to_file(m, shape)?));
                files.push((format!("{name}/v"), to_file(v, shape)?));
            }
        }
    }
    Ok(())
}

fn load_optimizer<'a, 'data>(
    get: &impl Fn(&str) -> Result<TensorView<'data>>,
    prefix: &str,
    optimizer: &mut Optimizer,
    params: impl Iterator<Item = &'a Parameter>,
) -> Result<()> {
    for (param, moment) in params.zip(&mut optimizer.state) {
        let name = format!("{prefix}/{}", param.name);
        let dims = param.value.dims();
        let shape = param_shape(param, &dims);
        match moment {
            Moment::Muon(m) => *m = from_file(get, &format!("{name}/m"), shape, m)?,
            Moment::Adam(m, v) => {
                *m = from_file(get, &format!("{name}/m"), shape, m)?;
                **v = from_file(get, &format!("{name}/v"), shape, v)?;
            }
        }
    }
    Ok(())
}

impl Learner {
    /// Saves the EMA policy in the reference NPZ format.
    pub fn save_policy_at(&self, path: impl AsRef<Path>, wall_seconds: f64) -> Result<()> {
        if !wall_seconds.is_finite() || wall_seconds < 0. {
            return Err(Error::Invalid("invalid training duration".into()));
        }
        let mut files = Vec::new();
        store_params(&mut files, "actor", self.ema.params())?;
        let meta = serde_json::json!({"format":"nablapo.ckpt/1","update":self.iteration,"actor":"ema","wall_s":wall_seconds,"env_steps":self.env_steps});
        let meta = meta.to_string().into_bytes();
        files.push((
            "__meta__".into(),
            StoredTensor {
                dtype: Dtype::U8,
                shape: vec![meta.len()],
                bytes: meta,
            },
        ));
        atomic_write(path.as_ref(), |path| npz::write(&files, path))
    }

    /// Loads live and EMA actor weights from a reference NPZ policy.
    pub fn load_policy(&mut self, path: impl AsRef<Path>) -> Result<()> {
        let files = npz::read(path.as_ref())?;
        let get = |name: &str| {
            files
                .get(name)
                .ok_or_else(|| Error::Invalid(format!("missing checkpoint tensor {name}")))?
                .view()
        };
        let mut actor = self.actor.clone();
        load_params(&get, "actor", actor.params_mut())?;
        self.ema = actor.clone();
        self.actor = actor;
        Ok(())
    }

    /// Saves a full, resumable learner checkpoint in the reference SafeTensors format.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        let mut files = Vec::new();
        store_params(&mut files, "actor", self.actor.params())?;
        store_params(&mut files, "ema", self.ema.params())?;
        store_params(&mut files, "critic", self.critic.net.params())?;
        for (name, tensor) in [
            ("critic.mean", &self.critic.mean),
            ("critic.var", &self.critic.var),
        ] {
            files.push((name.into(), to_file(tensor, &tensor.dims())?));
        }
        store_optimizer(
            &mut files,
            "actor_opt",
            &self.actor_opt,
            self.actor.params(),
        )?;
        store_optimizer(
            &mut files,
            "critic_opt",
            &self.critic_opt,
            self.critic.net.params(),
        )?;
        files.extend([
            (
                "seed".into(),
                StoredTensor {
                    dtype: Dtype::U8,
                    shape: vec![8],
                    bytes: self.seed.to_le_bytes().to_vec(),
                },
            ),
            (
                "env_steps".into(),
                StoredTensor {
                    dtype: Dtype::U8,
                    shape: vec![8],
                    bytes: self.env_steps.to_le_bytes().to_vec(),
                },
            ),
            (
                "iteration".into(),
                StoredTensor {
                    dtype: Dtype::U32,
                    shape: vec![],
                    bytes: self.iteration.to_le_bytes().to_vec(),
                },
            ),
        ]);
        let views = files
            .iter()
            .map(|(name, array)| Ok((name, array.view()?)))
            .collect::<Result<Vec<_>>>()?;
        let path = path.as_ref();
        // SafeTensors atomically writes beside its destination. A bare filename
        // needs an explicit current directory for its temporary file.
        if path.parent().is_some_and(|p| p.as_os_str().is_empty()) {
            return Ok(safetensors::serialize_to_file(
                views,
                None,
                &Path::new(".").join(path),
            )?);
        }
        Ok(safetensors::serialize_to_file(views, None, path)?)
    }

    /// Restores the model, optimizer, and sampling state from a full learner checkpoint.
    pub fn load(path: impl AsRef<Path>, device: &Device) -> Result<Self> {
        let bytes = fs::read(path)?;
        let files = SafeTensors::deserialize(&bytes)?;
        let get = |name: &str| Ok(files.tensor(name)?);
        let read_counter = |name| {
            let tensor = get(name)?;
            if tensor.dtype() != Dtype::U8 || tensor.shape() != [8] {
                return Err(Error::Invalid(format!("invalid checkpoint counter {name}")));
            }
            let bytes = tensor
                .data()
                .try_into()
                .map_err(|_| Error::Invalid(format!("invalid checkpoint counter {name}")))?;
            Ok(u64::from_le_bytes(bytes))
        };
        let iteration = get("iteration")?;
        if iteration.dtype() != Dtype::U32 || !iteration.shape().is_empty() {
            return Err(Error::Invalid("invalid checkpoint iteration".into()));
        }
        let iteration = u32::from_le_bytes(
            iteration
                .data()
                .try_into()
                .map_err(|_| Error::Invalid("invalid checkpoint iteration".into()))?,
        );
        let mut learner = Self::new(read_counter("seed")?, device)?;
        learner.actor_opt.count = iteration
            .checked_mul(8)
            .ok_or_else(|| Error::Invalid("invalid actor step count".into()))?;
        learner.critic_opt.count = iteration
            .checked_mul(20)
            .ok_or_else(|| Error::Invalid("invalid critic step count".into()))?;
        learner.iteration = iteration;
        learner.env_steps = read_counter("env_steps")?;
        load_params(&get, "actor", learner.actor.params_mut())?;
        load_params(&get, "ema", learner.ema.params_mut())?;
        load_params(&get, "critic", learner.critic.net.params_mut())?;
        learner.critic.mean = from_file(
            &get,
            "critic.mean",
            &learner.critic.mean.dims(),
            &learner.critic.mean,
        )?;
        learner.critic.var = from_file(
            &get,
            "critic.var",
            &learner.critic.var.dims(),
            &learner.critic.var,
        )?;
        load_optimizer(
            &get,
            "actor_opt",
            &mut learner.actor_opt,
            learner.actor.params(),
        )?;
        load_optimizer(
            &get,
            "critic_opt",
            &mut learner.critic_opt,
            learner.critic.net.params(),
        )?;
        for _ in 0..iteration {
            learner.key = learner.key.child(0);
        }
        Ok(learner)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{GOAL_DIM, HISTORY_DIM};

    #[test]
    fn checkpoint_round_trip_and_policy_archive() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let full = dir.path().join("learner.safetensors");
        let policy = dir.path().join("actor.npz");
        let restored_policy = dir.path().join("restored.npz");
        let device = &Device::flex();
        let mut before = Learner::new(42, device)?;
        before.iteration = 3;
        before.env_steps = 17;
        let output = before
            .ema
            .params_mut()
            .find(|parameter| parameter.name == "['dec'][4][0]")
            .unwrap();
        let shape = output.value.dims();
        let data = (0..shape.into_iter().product::<usize>())
            .map(|i| (i as f32 * 0.73).sin() * 0.01)
            .collect();
        output.value = Tensor::from_data(TensorData::new(data, shape), device);

        before.save(&full)?;
        before.save_policy_at(&policy, 12.5)?;
        let mut after = Learner::load(&full, device)?;
        assert_eq!(after.iteration(), before.iteration());
        assert_eq!(after.env_steps, before.env_steps);
        assert_eq!(after.actor_opt.count, 24);
        assert_eq!(after.critic_opt.count, 60);
        after.save_policy_at(&restored_policy, 12.5)?;
        assert_eq!(fs::read(&policy)?, fs::read(&restored_policy)?);
        crate::export_tracking_policy(&policy, dir.path().join("deployment"))?;

        let history = Tensor::from_data(
            TensorData::new(
                (0..HISTORY_DIM).map(|i| (i as f32 * 0.023).sin()).collect(),
                [1, HISTORY_DIM],
            ),
            device,
        );
        let goal = Tensor::from_data(
            TensorData::new(
                (0..GOAL_DIM).map(|i| (i as f32 * 0.031).cos()).collect(),
                [1, GOAL_DIM],
            ),
            device,
        );
        let expected = before.ema.apply(&history, &goal, DType::F32).into_data();
        after.load_policy(&policy)?;
        let actual = after.eval_act(&history, &goal)?.into_data();
        assert!(
            expected
                .as_slice::<f32>()
                .unwrap()
                .iter()
                .any(|value| value.abs() > 1e-3)
        );
        assert_eq!(actual, expected);
        Ok(())
    }
}
