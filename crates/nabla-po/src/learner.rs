use std::collections::HashMap;
use std::path::Path;

use crate::random::Key;
use candle_core::{DType, Device, Result, Tensor, Var};

use crate::network::{Actor, Critic, Forward, Parameter};
use crate::optim::{Accumulator, Optimizer, ema};
use crate::window::{action_targets, indices};
use crate::{CRITIC_DIM, GOAL_DIM, HISTORY_DIM, JOINTS, scoped, td_lambda};

pub struct WindowBatch {
    pub history: Tensor,
    pub goal: Tensor,
    pub action: Tensor,
    pub raw_loss_action_grad: Tensor,
    pub critic_pre: Tensor,
    pub critic_post: Tensor,
    pub reward: Tensor,
    pub terminal: Tensor,
    pub done: Tensor,
    pub next_value: Tensor,
}

impl WindowBatch {
    fn shape(&self) -> Result<(usize, usize)> {
        let (h, n) = self.reward.dims2()?;
        if h == 0 || n == 0 || h * n < 4 || !(h * n).is_multiple_of(4) {
            candle_core::bail!("window must contain four equal nonempty critic minibatches")
        }
        for (x, d) in [
            (&self.history, HISTORY_DIM),
            (&self.goal, GOAL_DIM),
            (&self.action, JOINTS),
            (&self.raw_loss_action_grad, JOINTS),
            (&self.critic_pre, CRITIC_DIM),
            (&self.critic_post, CRITIC_DIM),
        ] {
            if x.dims() != [h, n, d] {
                candle_core::bail!("expected [{h},{n},{d}], got {:?}", x.dims())
            }
        }
        for x in [&self.terminal, &self.done, &self.next_value] {
            if x.dims() != [h, n] {
                candle_core::bail!("expected scalar per window transition")
            }
        }
        Ok((h, n))
    }
}

pub struct Update {
    pub targets: Tensor,
    pub actor_loss: f32,
    pub critic_loss: f32,
}

pub struct Learner {
    actor: Actor,
    ema: Actor,
    critic: Critic,
    actor_opt: Optimizer,
    critic_opt: Optimizer,
    seed: u64,
    key: Key,
    iteration: u32,
    env_steps: u64,
}

fn copy_params<'a>(
    dst: impl Iterator<Item = &'a Parameter>,
    src: impl Iterator<Item = &'a Parameter>,
) -> Result<()> {
    for (d, s) in dst.zip(src) {
        d.value.set(&s.value)?;
    }
    Ok(())
}

fn atomic_write(path: &Path, write: impl FnOnce(&Path) -> Result<()>) -> Result<()> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let temp = tempfile::NamedTempFile::new_in(parent)?;
    write(temp.path())?;
    temp.persist(path)
        .map_err(|e| candle_core::Error::wrap(e.error))?;
    Ok(())
}

impl Learner {
    pub fn new(seed: u64, device: &Device) -> Result<Self> {
        let root = Key::seed(seed);
        let actor = Actor::new(root.child(1), device)?;
        let critic = Critic::new(root.child(2), device)?;
        let ema = actor.copy()?;
        let actor_opt = Optimizer::new(&actor.params().collect::<Vec<_>>(), true)?;
        let critic_opt = Optimizer::new(&critic.net.params().collect::<Vec<_>>(), false)?;
        Ok(Self {
            actor,
            ema,
            critic,
            actor_opt,
            critic_opt,
            seed,
            key: root.child(0).child(0).child(0),
            iteration: 0,
            env_steps: 0,
        })
    }
    pub fn iteration(&self) -> u32 {
        self.iteration
    }
    pub fn act(&self, history: &Tensor, goal: &Tensor) -> Result<Tensor> {
        self.actor.apply(history, goal, Forward::Rollout)
    }
    pub fn ema_act(&self, history: &Tensor, goal: &Tensor) -> Result<Tensor> {
        self.ema.apply(history, goal, Forward::Rollout)
    }
    pub fn eval_act(&self, history: &Tensor, goal: &Tensor) -> Result<Tensor> {
        self.ema.apply(history, goal, Forward::Evaluate)
    }
    pub fn value(&self, obs: &Tensor) -> Result<Tensor> {
        self.critic.value(obs, Forward::Rollout)
    }
    pub fn encode(&self, static_goal: &Tensor) -> Result<Tensor> {
        self.actor.encode(static_goal, Forward::Rollout)
    }
    pub fn decode(&self, z: &Tensor, history: &Tensor, tail: &Tensor) -> Result<Tensor> {
        self.actor.decode(z, history, tail, Forward::Rollout)
    }

    pub fn actor_vjp(
        &self,
        history: &Tensor,
        goal: &Tensor,
        cot: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        let h = Var::from_tensor(&history.detach())?;
        let g = Var::from_tensor(&goal.detach())?;
        let backward = (self.act(&h, &g)? * cot.detach())?.sum_all()?.backward()?;
        let input_grad = |x: &Tensor| {
            backward
                .get(x)
                .cloned()
                .ok_or_else(|| candle_core::Error::Msg("missing actor observation gradient".into()))
        };
        Ok((input_grad(&h)?, input_grad(&g)?))
    }

    pub fn update(
        &mut self,
        batch: &WindowBatch,
        action_scale: &Tensor,
        chunk_rows: usize,
    ) -> Result<Update> {
        let (h, n) = batch.shape()?;
        if chunk_rows == 0 {
            candle_core::bail!("optimizer chunk_rows must be positive")
        }
        let m = h * n;
        let m32 = u32::try_from(m).map_err(candle_core::Error::wrap)?;
        let dev = batch.action.device();
        let (tgt, weights) = scoped(|| {
            action_targets(
                &batch.action.reshape((m, JOINTS))?,
                &batch.raw_loss_action_grad.reshape((m, JOINTS))?,
                action_scale,
                self.iteration,
            )
        })?;
        let hist = batch
            .history
            .detach()
            .reshape((m, HISTORY_DIM))?
            .to_dtype(DType::BF16)?;
        let goal = batch
            .goal
            .detach()
            .reshape((m, GOAL_DIM))?
            .to_dtype(DType::BF16)?;
        let reg_key = self.key.child(1).child(2);
        let critic_key = self.key.child(2);
        let actor_params = self.actor.params().collect::<Vec<_>>();
        let mut losses = Vec::new();
        let frames = u32::try_from(h).map_err(candle_core::Error::wrap)?;
        let worlds = u32::try_from(n).map_err(candle_core::Error::wrap)?;
        for step in 0..8 {
            let matrices = self.actor.training_weights()?;
            let ids = reg_key
                .child(step)
                .regression_indices(16384, frames, worlds);
            let mask = weights.index_select(&indices(&ids, dev)?, 0)?;
            let sum = mask.sum_all()?.maximum(1f32)?;
            let mut gr = Accumulator::new();
            for (j, subset) in ids.chunks(chunk_rows).enumerate() {
                let loss = scoped(|| -> Result<Tensor> {
                    let ix = indices(subset, dev)?;
                    let x = hist.index_select(&ix, 0)?.to_dtype(DType::F32)?;
                    let g = goal.index_select(&ix, 0)?.to_dtype(DType::F32)?;
                    let y = tgt.index_select(&ix, 0)?;
                    let out = self.actor.apply(&x, &g, Forward::Optimize(&matrices))?;
                    let err = (out - y)?.broadcast_mul(action_scale)?.sqr()?.mean(1)?;
                    let loss = (err * mask.narrow(0, j * chunk_rows, subset.len())?)?
                        .sum_all()?
                        .div(&sum)?;
                    gr.add(&loss, &actor_params)?;
                    Ok(loss.detach())
                })?;
                losses.push(loss);
            }
            scoped(|| self.actor_opt.step(&actor_params, gr))?;
        }
        let actor_loss = (Tensor::stack(&losses, 0)?.sum_all()? / 8.)?;
        let decay =
            0.999f64.min((1. + f64::from(self.iteration)) / (10. + f64::from(self.iteration)));
        scoped(|| -> Result<()> {
            for (old, new) in self.ema.params().zip(&actor_params) {
                old.value.set(&ema(
                    &old.value.as_detached_tensor(),
                    &new.value.as_detached_tensor(),
                    decay,
                )?)?;
            }
            Ok(())
        })?;

        let targets = td_lambda(
            &batch.reward,
            &batch.terminal,
            &batch.done,
            &batch.next_value,
        )?
        .detach();
        let y = targets.flatten_all()?;
        let pre = self.critic.training_inputs(
            &batch.critic_pre.detach().reshape((m, CRITIC_DIM))?,
            chunk_rows,
        )?;
        let post = batch.critic_post.reshape((m, CRITIC_DIM))?;
        let params = self.critic.net.params().collect::<Vec<_>>();
        let mini = m / 4;
        let mut losses = Vec::new();
        for epoch in 0..5 {
            let perm = critic_key.child(epoch).permutation(m32);
            for ids in perm.chunks_exact(mini) {
                let matrices = self.critic.net.training_weights()?;
                let mut gr = Accumulator::new();
                for ids in ids.chunks(chunk_rows) {
                    let loss = scoped(|| -> Result<Tensor> {
                        let ix = indices(ids, dev)?;
                        let pred = self
                            .critic
                            .predict(&pre.index_select(&ix, 0)?, Forward::Optimize(&matrices))?;
                        let loss =
                            ((pred - y.index_select(&ix, 0)?)?.sqr()?.sum_all()? / (mini as f64))?;
                        gr.add(&loss, &params)?;
                        Ok(loss.detach())
                    })?;
                    losses.push(loss);
                }
                scoped(|| self.critic_opt.step(&params, gr))?;
            }
        }
        let critic_loss = (Tensor::stack(&losses, 0)?.sum_all()? / 20.)?;
        let mut mean = self.critic.mean.zeros_like()?;
        let mut square = mean.clone();
        for off in (0..m).step_by(chunk_rows) {
            scoped(|| -> Result<()> {
                let x = post.narrow(0, off, chunk_rows.min(m - off))?;
                mean = (&mean + x.sum(0)?)?;
                square = (&square + x.sqr()?.sum(0)?)?;
                Ok(())
            })?;
        }
        mean = (mean / m as f64)?;
        let var = ((square / m as f64)? - mean.sqr()?)?.maximum(1e-6f32)?;
        self.critic.mean = ema(&self.critic.mean, &mean, 0.99)?;
        self.critic.var = ema(&self.critic.var, &var, 0.99)?;
        let metrics = Tensor::stack(&[actor_loss, critic_loss], 0)?.to_vec1::<f32>()?;
        self.key = self.key.child(0);
        self.iteration += 1;
        self.env_steps += u64::from(m32);
        Ok(Update {
            targets,
            actor_loss: metrics[0],
            critic_loss: metrics[1],
        })
    }

    pub fn save_policy_at(&self, path: impl AsRef<Path>, wall_seconds: f64) -> Result<()> {
        if !wall_seconds.is_finite() || wall_seconds < 0. {
            candle_core::bail!("invalid training duration")
        }
        let mut trees: Vec<_> = self
            .ema
            .params()
            .map(|p| (format!("actor/{}", p.name), p.value.as_detached_tensor()))
            .collect();
        let meta = serde_json::json!({"format":"nablapo.ckpt/1","update":self.iteration,"actor":"ema","wall_s":wall_seconds,"env_steps":self.env_steps});
        let meta = meta.to_string().into_bytes();
        let len = meta.len();
        trees.push((
            "__meta__".into(),
            Tensor::from_vec(meta, len, &Device::Cpu)?,
        ));
        atomic_write(path.as_ref(), |f| crate::npz::write(&trees, f))
    }

    pub fn load_policy(&mut self, path: impl AsRef<Path>) -> Result<()> {
        let mut arrays: HashMap<_, _> = Tensor::read_npz(path)?.into_iter().collect();
        let mut weights = Vec::new();
        for p in self.ema.params() {
            let key = format!("actor/{}", p.name);
            let source = arrays
                .remove(&key)
                .ok_or_else(|| candle_core::Error::Msg(format!("missing {key}")))?;
            if source.dims() != p.value.dims() || source.dtype() != p.value.dtype() {
                candle_core::bail!("invalid policy parameter {key}")
            }
            weights.push((p, source.to_device(p.value.device())?));
        }
        for (p, value) in weights {
            p.value.set(&value)?;
        }
        copy_params(self.actor.params(), self.ema.params())
    }

    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        let mut tensors = HashMap::new();
        for (prefix, params) in [
            ("actor", self.actor.params().collect::<Vec<_>>()),
            ("ema", self.ema.params().collect()),
            ("critic", self.critic.net.params().collect()),
        ] {
            for p in params {
                tensors.insert(format!("{prefix}/{}", p.name), p.value.as_detached_tensor());
            }
        }
        tensors.insert(
            "env_steps".into(),
            Tensor::from_slice(&self.env_steps.to_le_bytes(), 8, &Device::Cpu)?,
        );
        tensors.insert("critic.mean".into(), self.critic.mean.clone());
        tensors.insert("critic.var".into(), self.critic.var.clone());
        tensors.extend(
            self.actor_opt
                .tensors("actor_opt", &self.actor.params().collect::<Vec<_>>()),
        );
        tensors.extend(
            self.critic_opt
                .tensors("critic_opt", &self.critic.net.params().collect::<Vec<_>>()),
        );
        tensors.insert(
            "seed".into(),
            Tensor::from_slice(&self.seed.to_le_bytes(), 8, &Device::Cpu)?,
        );
        tensors.insert(
            "iteration".into(),
            Tensor::new(self.iteration, &Device::Cpu)?,
        );
        atomic_write(path.as_ref(), |f| {
            candle_core::safetensors::save(&tensors, f)
        })
    }

    pub fn load(path: impl AsRef<Path>, device: &Device) -> Result<Self> {
        let tensors = candle_core::safetensors::load(path, &Device::Cpu)?;
        let get = |k: &str| {
            tensors
                .get(k)
                .ok_or_else(|| candle_core::Error::Msg(format!("missing tensor {k}")))
        };
        let bytes = get("seed")?.to_vec1::<u8>()?;
        let seed = u64::from_le_bytes(bytes.try_into().map_err(|_| {
            candle_core::Error::Msg("checkpoint seed must have eight bytes".into())
        })?);
        let iteration = get("iteration")?.to_scalar::<u32>()?;
        let mut learner = Self::new(seed, device)?;
        let load = |k: &str, like: &Tensor| -> Result<Tensor> {
            let t = get(k)?;
            if t.dims() != like.dims() || t.dtype() != like.dtype() {
                candle_core::bail!("invalid checkpoint tensor {k}")
            }
            t.to_device(device)
        };
        for (prefix, params) in [
            ("actor", learner.actor.params().collect::<Vec<_>>()),
            ("ema", learner.ema.params().collect()),
            ("critic", learner.critic.net.params().collect()),
        ] {
            for p in params {
                p.value
                    .set(&load(&format!("{prefix}/{}", p.name), &p.value)?)?;
            }
        }
        learner.critic.mean = load("critic.mean", &learner.critic.mean)?;
        learner.critic.var = load("critic.var", &learner.critic.var)?;
        learner.actor_opt.restore(
            "actor_opt",
            &learner.actor.params().collect::<Vec<_>>(),
            &load,
        )?;
        learner.critic_opt.restore(
            "critic_opt",
            &learner.critic.net.params().collect::<Vec<_>>(),
            &load,
        )?;
        learner.actor_opt.count = iteration
            .checked_mul(8)
            .ok_or_else(|| candle_core::Error::Msg("invalid actor step count".into()))?;
        learner.critic_opt.count = iteration
            .checked_mul(20)
            .ok_or_else(|| candle_core::Error::Msg("invalid critic step count".into()))?;
        for _ in 0..iteration {
            learner.key = learner.key.child(0);
        }
        let sample_bytes = get("env_steps")?.to_vec1::<u8>()?;
        learner.env_steps = u64::from_le_bytes(sample_bytes.try_into().map_err(|_| {
            candle_core::Error::Msg("checkpoint sample count must have eight bytes".into())
        })?);
        learner.iteration = iteration;
        Ok(learner)
    }
}
