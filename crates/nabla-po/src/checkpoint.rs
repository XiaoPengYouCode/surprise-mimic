use burn::store::{
    bridge,
    burn_pack::{Reader, Scalar, Tensor as PackTensor, Writer},
};
use std::{collections::BTreeMap, path::Path};

use burn::tensor::{DType, Device, Tensor, TensorData};

use crate::npz::{self, StoredTensor};

use crate::network::Parameter;
use crate::optim::{Moment, Optimizer};
use crate::{ActorPolicy, Error, Learner, Result};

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
        dtype: DType::F32,
        shape: shape.to_vec(),
        bytes: data.into_iter().flat_map(f32::to_le_bytes).collect(),
    })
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

fn entry<'a>(files: &'a BTreeMap<String, PackTensor>, name: &str) -> Result<&'a PackTensor> {
    files
        .get(name)
        .ok_or_else(|| Error::Invalid(format!("missing checkpoint tensor {name}")))
}

/// A Burnpack's header fields and lazily read, named tensors.
pub struct Checkpoint {
    scalars: BTreeMap<String, Scalar>,
    pub tensors: BTreeMap<String, PackTensor>,
}

impl Checkpoint {
    fn new(tensors: Vec<PackTensor>) -> Self {
        Self {
            scalars: BTreeMap::new(),
            tensors: tensors.into_iter().map(|t| (t.name.clone(), t)).collect(),
        }
    }

    pub fn with_scalar(mut self, key: &str, value: Scalar) -> Self {
        self.scalars.insert(key.into(), value);
        self
    }

    pub fn into_writer(self) -> Writer {
        self.scalars.into_iter().fold(
            Writer::new(self.tensors.into_values().collect()).auto_extension(false),
            |writer, (key, value)| writer.with_scalar(&key, value),
        )
    }

    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_reader(Reader::from_file_exact(path)?)
    }

    pub fn from_reader(reader: Reader) -> Result<Self> {
        let scalars = reader.scalars().clone();
        let tensors = reader
            .into_tensors()?
            .into_iter()
            .map(|t| (t.name.clone(), t))
            .collect();
        Ok(Self { scalars, tensors })
    }

    pub fn scalar<T: TryFrom<Scalar>>(&self, name: &str) -> Result<T> {
        let value = self
            .scalars
            .get(name)
            .ok_or_else(|| Error::Invalid(format!("missing checkpoint scalar {name}")))?;
        T::try_from(*value).map_err(|_| Error::Invalid(format!("invalid checkpoint scalar {name}")))
    }
}

fn restore_weight<const D: usize>(
    files: &BTreeMap<String, PackTensor>,
    name: &str,
    target: &mut Tensor<D>,
) -> Result<()> {
    let tensor = entry(files, name)?;
    if tensor.dtype != target.dtype() || tensor.shape != target.shape() {
        return Err(Error::Invalid(format!("invalid shape or dtype for {name}")));
    }
    *target = Tensor::from_data(bridge::to_data(tensor)?, (&target.device(), tensor.dtype));
    Ok(())
}

fn pack_optimizer<'a>(
    files: &mut Vec<PackTensor>,
    prefix: &str,
    opt: &Optimizer,
    params: impl Iterator<Item = &'a Parameter>,
) {
    for (param, moment) in params.zip(&opt.state) {
        let name = format!("{prefix}/{}", param.name);
        let m = match moment {
            Moment::Muon(m) => m,
            Moment::Adam(m, v) => {
                files.push(bridge::from_tensor(v, format!("{name}/v"), None));
                m
            }
        };
        files.push(bridge::from_tensor(m, format!("{name}/m"), None));
    }
}

fn restore_optimizer<'a>(
    files: &BTreeMap<String, PackTensor>,
    prefix: &str,
    opt: &mut Optimizer,
    params: impl Iterator<Item = &'a Parameter>,
) -> Result<()> {
    for (param, moment) in params.zip(&mut opt.state) {
        let name = format!("{prefix}/{}", param.name);
        let m = match moment {
            Moment::Muon(m) => m,
            Moment::Adam(m, v) => {
                restore_weight(files, &format!("{name}/v"), v)?;
                m
            }
        };
        restore_weight(files, &format!("{name}/m"), m)?;
    }
    Ok(())
}

impl ActorPolicy {
    pub fn checkpoint(&self) -> Checkpoint {
        Checkpoint::new(
            self.actor
                .params()
                .map(|p| bridge::from_tensor(&p.value, format!("actor/{}", p.name), None))
                .collect(),
        )
    }

    pub fn load_checkpoint(mut self, record: &Checkpoint) -> Result<Self> {
        for p in self.actor.params_mut() {
            restore_weight(&record.tensors, &format!("actor/{}", p.name), &mut p.value)?;
        }
        Ok(self)
    }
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
                dtype: DType::U8,
                shape: vec![meta.len()],
                bytes: meta,
            },
        ));
        atomic_write(path.as_ref(), |path| npz::write(&files, path))
    }

    /// Loads live and EMA actor weights from a reference NPZ policy.
    pub fn load_policy(&mut self, path: impl AsRef<Path>) -> Result<()> {
        let files = npz::read(path.as_ref())?;
        let mut actor = self.actor.clone();
        for param in actor.params_mut() {
            let name = format!("actor/{}", param.name);
            let tensor = files
                .get(&name)
                .ok_or_else(|| Error::Invalid(format!("missing checkpoint tensor {name}")))?;
            let dims = param.value.dims();
            if tensor.dtype != DType::F32 || tensor.shape != param_shape(param, &dims) {
                return Err(Error::Invalid(format!("invalid policy tensor {name}")));
            }
            let values = tensor
                .bytes
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(f32::from_le_bytes)
                .collect();
            param.value = Tensor::from_data(
                TensorData::new(values, dims),
                (&param.value.device(), DType::F32),
            );
        }
        self.ema = actor.clone();
        self.actor = actor;
        Ok(())
    }

    /// Saves the learner and optimizer state in a Burnpack file.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        Ok(self.checkpoint_writer(Vec::new()).write_to_file(path)?)
    }

    /// Builds the Burnpack writer so the caller can attach training metadata before publishing.
    pub fn checkpoint_writer(&self, tensors: Vec<PackTensor>) -> Writer {
        self.checkpoint(tensors).into_writer()
    }

    pub fn checkpoint(&self, mut tensors: Vec<PackTensor>) -> Checkpoint {
        for (prefix, param) in self
            .actor
            .params()
            .map(|p| ("actor", p))
            .chain(self.ema.params().map(|p| ("ema", p)))
            .chain(self.critic.net.params().map(|p| ("critic", p)))
        {
            tensors.push(bridge::from_tensor(
                &param.value,
                format!("{prefix}/{}", param.name),
                None,
            ));
        }
        for (name, tensor) in [
            ("critic.mean", &self.critic.mean),
            ("critic.var", &self.critic.var),
        ] {
            tensors.push(bridge::from_tensor(tensor, name.into(), None));
        }
        pack_optimizer(
            &mut tensors,
            "actor_opt",
            &self.actor_opt,
            self.actor.params(),
        );
        pack_optimizer(
            &mut tensors,
            "critic_opt",
            &self.critic_opt,
            self.critic.net.params(),
        );
        Checkpoint::new(tensors)
            .with_scalar("seed", self.seed.into())
            .with_scalar("env_steps", self.env_steps.into())
            .with_scalar("iteration", self.iteration.into())
            .with_scalar("actor_opt.count", self.actor_opt.count.into())
            .with_scalar("critic_opt.count", self.critic_opt.count.into())
    }

    pub fn load(path: impl AsRef<Path>, device: &Device) -> Result<Self> {
        Self::from_checkpoint(&Checkpoint::open(path)?, device)
    }

    pub fn from_checkpoint(checkpoint: &Checkpoint, device: &Device) -> Result<Self> {
        let files = &checkpoint.tensors;
        let mut learner = Self::new(checkpoint.scalar("seed")?, device)?;
        learner.iteration = checkpoint.scalar("iteration")?;
        learner.env_steps = checkpoint.scalar("env_steps")?;
        learner.actor_opt.count = checkpoint.scalar("actor_opt.count")?;
        learner.critic_opt.count = checkpoint.scalar("critic_opt.count")?;
        for (prefix, param) in learner
            .actor
            .params_mut()
            .map(|p| ("actor", p))
            .chain(learner.ema.params_mut().map(|p| ("ema", p)))
            .chain(learner.critic.net.params_mut().map(|p| ("critic", p)))
        {
            restore_weight(files, &format!("{prefix}/{}", param.name), &mut param.value)?;
        }
        restore_weight(files, "critic.mean", &mut learner.critic.mean)?;
        restore_weight(files, "critic.var", &mut learner.critic.var)?;
        restore_optimizer(
            files,
            "actor_opt",
            &mut learner.actor_opt,
            learner.actor.params(),
        )?;
        restore_optimizer(
            files,
            "critic_opt",
            &mut learner.critic_opt,
            learner.critic.net.params(),
        )?;
        Ok(learner)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{GOAL_DIM, HISTORY_DIM};
    use std::fs;

    #[test]
    fn checkpoint_round_trip_and_policy_archive() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let full = dir.path().join("learner.bpk");
        let policy = dir.path().join("actor.npz");
        let restored_policy = dir.path().join("restored.npz");
        let device = &Device::flex();
        let mut before = Learner::new(42, device)?;
        let initial_key = before.actor_step_key();
        before.iteration = 3;
        before.env_steps = 17;
        before.actor_opt.count = 7;
        before.critic_opt.count = 13;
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
        assert_eq!(after.actor_step_key(), initial_key);
        assert_eq!(after.iteration(), before.iteration());
        assert_eq!(after.env_steps, before.env_steps);
        assert_eq!(after.actor_opt.count, before.actor_opt.count);
        assert_eq!(after.critic_opt.count, before.critic_opt.count);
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
