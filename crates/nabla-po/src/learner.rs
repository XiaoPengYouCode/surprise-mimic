use crate::random::Key;
use burn::tensor::{Bool, DType, Device, Tensor};

use crate::network::{Actor, Critic, LATENT, TAIL};
use crate::optim::{Accumulator, Optimizer, ema};
use crate::window::{action_targets, indices};
use crate::{CRITIC_DIM, Error, GOAL_DIM, HISTORY_DIM, JOINTS, Result, td_lambda};

const REGRESSION_ROWS: u32 = 16384;
const ACTOR_STEPS: u32 = 8;
const CRITIC_EPOCHS: u32 = 5;
const CRITIC_MINIBATCHES: usize = 4;

/// A time-major rollout consumed by one learner update.
pub struct WindowBatch {
    pub history: Tensor<3>,
    pub goal: Tensor<3>,
    pub action: Tensor<3>,
    pub raw_loss_action_grad: Tensor<3>,
    pub critic_pre: Tensor<3>,
    pub critic_post: Tensor<3>,
    pub reward: Tensor<2>,
    pub terminal: Tensor<2, Bool>,
    pub done: Tensor<2, Bool>,
    pub next_value: Tensor<2>,
}

impl WindowBatch {
    fn shape(&self) -> Result<(usize, usize, u32)> {
        let [h, n] = self.reward.dims();
        let rows = h
            .checked_mul(n)
            .and_then(|m| u32::try_from(m).ok())
            .filter(|m| *m > 0 && m.is_multiple_of(CRITIC_MINIBATCHES as u32))
            .ok_or_else(|| {
                Error::Invalid("window must contain four equal nonempty critic minibatches".into())
            })?;
        for (tensor, width) in [
            (&self.history, HISTORY_DIM),
            (&self.goal, GOAL_DIM),
            (&self.action, JOINTS),
            (&self.raw_loss_action_grad, JOINTS),
            (&self.critic_pre, CRITIC_DIM),
            (&self.critic_post, CRITIC_DIM),
        ] {
            if tensor.dims() != [h, n, width] {
                return Err(Error::Invalid(format!(
                    "expected [{h},{n},{width}], got {:?}",
                    tensor.dims()
                )));
            }
        }
        if [
            self.terminal.dims(),
            self.done.dims(),
            self.next_value.dims(),
        ]
        .iter()
        .any(|shape| *shape != [h, n])
        {
            return Err(Error::Invalid(
                "expected scalar per window transition".into(),
            ));
        }
        Ok((h, n, rows))
    }
}

/// The TD targets and mean losses for a complete window.
#[derive(Clone)]
pub struct Update {
    pub targets: Tensor<2>,
    pub actor_loss: f32,
    pub critic_loss: f32,
}

/// Live inference weights, without the critic, EMA or optimizer moments.
#[derive(Clone)]
pub struct ActorPolicy {
    pub(crate) actor: Actor,
    precision: DType,
}

impl ActorPolicy {
    pub fn act(&self, history: &Tensor<2>, goal: &Tensor<2>) -> Result<Tensor<2>> {
        Learner::check_actor_inputs(history, goal)?;
        Ok(self.actor.apply(history, goal, self.precision))
    }

    pub fn to_device(mut self, device: &Device) -> Self {
        let device = device.clone().without_autodiff();
        for param in self.actor.params_mut() {
            param.value = param.value.clone().to_device(&device);
        }
        self.precision = rollout_precision(&device);
        self
    }
}

fn rollout_precision(device: &Device) -> DType {
    if device.supports_dtype(DType::BF16) {
        DType::BF16
    } else {
        DType::F32
    }
}

/// Owns the live actor, its evaluation EMA, and the critic and optimizer states.
#[derive(Clone)]
pub struct Learner {
    pub(crate) actor: Actor,
    pub(crate) ema: Actor,
    pub(crate) critic: Critic,
    pub(crate) actor_opt: Optimizer,
    pub(crate) critic_opt: Optimizer,
    pub(crate) seed: u64,
    pub(crate) key: Key,
    pub(crate) iteration: u32,
    pub(crate) env_steps: u64,
    precision: DType,
}

impl Learner {
    /// Initializes the actor and critic using the reference Threefry initialization.
    pub fn new(seed: u64, device: &Device) -> Result<Self> {
        let device = device.clone().without_autodiff();
        let precision = rollout_precision(&device);
        let root = Key::seed(seed);
        let actor = Actor::new(root.child(1), &device)?;
        let critic = Critic::new(root.child(2), &device)?;
        let ema = actor.clone();
        let actor_opt = Optimizer::new(actor.params(), true);
        let critic_opt = Optimizer::new(critic.net.params(), false);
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
            precision,
        })
    }

    /// Key passed to the upstream actor step for the upcoming update.
    pub fn actor_step_key(&self) -> Key {
        self.key.child(1)
    }

    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Returns the number of completed learner updates.
    pub fn iteration(&self) -> u32 {
        self.iteration
    }

    pub fn actor_policy(&self) -> ActorPolicy {
        ActorPolicy {
            actor: self.actor.clone(),
            precision: self.precision,
        }
    }

    pub fn set_actor_policy(&mut self, policy: ActorPolicy) {
        self.actor = policy.actor;
    }

    fn check_actor_inputs(history: &Tensor<2>, goal: &Tensor<2>) -> Result<()> {
        let [rows, width] = history.dims();
        if width != HISTORY_DIM || goal.dims() != [rows, GOAL_DIM] {
            return Err(Error::Invalid(format!(
                "expected history [B,{HISTORY_DIM}] and goal [B,{GOAL_DIM}]"
            )));
        }
        Ok(())
    }

    /// Runs the live actor at rollout precision.
    pub fn act(&self, history: &Tensor<2>, goal: &Tensor<2>) -> Result<Tensor<2>> {
        Self::check_actor_inputs(history, goal)?;
        Ok(self.actor.apply(history, goal, self.precision))
    }

    /// Runs the EMA actor at rollout precision.
    pub fn ema_act(&self, history: &Tensor<2>, goal: &Tensor<2>) -> Result<Tensor<2>> {
        Self::check_actor_inputs(history, goal)?;
        Ok(self.ema.apply(history, goal, self.precision))
    }

    /// Runs the EMA actor with FP32 matrices for official evaluation.
    pub fn eval_act(&self, history: &Tensor<2>, goal: &Tensor<2>) -> Result<Tensor<2>> {
        Self::check_actor_inputs(history, goal)?;
        Ok(self.ema.apply(history, goal, DType::F32))
    }

    /// Estimates values for critic observations.
    pub fn value(&self, obs: &Tensor<2>) -> Result<Tensor<1>> {
        if obs.dims()[1] != CRITIC_DIM {
            return Err(Error::Invalid(format!(
                "expected critic observation [B,{CRITIC_DIM}]"
            )));
        }
        Ok(self.critic.value(obs, self.precision))
    }

    /// Encodes the static portion of an actor goal at rollout precision.
    pub fn encode(&self, static_goal: &Tensor<2>) -> Result<Tensor<2>> {
        if static_goal.dims()[1] != GOAL_DIM - TAIL {
            return Err(Error::Invalid(format!(
                "expected static goal [B,{}]",
                GOAL_DIM - TAIL
            )));
        }
        Ok(self.actor.encode(static_goal, self.precision))
    }

    /// Decodes an action from cached goal latents and current actor observations.
    pub fn decode(
        &self,
        latent: &Tensor<2>,
        history: &Tensor<2>,
        tail: &Tensor<2>,
    ) -> Result<Tensor<2>> {
        let [rows, width] = history.dims();
        if width != HISTORY_DIM || latent.dims() != [rows, LATENT] || tail.dims() != [rows, TAIL] {
            return Err(Error::Invalid(
                "invalid actor decoder input dimensions".into(),
            ));
        }
        Ok(self.actor.decode(latent, history, tail, self.precision))
    }

    /// Returns the action cotangent projected into both actor observation inputs.
    pub fn actor_vjp(
        &self,
        history: &Tensor<2>,
        goal: &Tensor<2>,
        cotangent: &Tensor<2>,
    ) -> Result<(Tensor<2>, Tensor<2>)> {
        if cotangent.dims() != [history.dims()[0], JOINTS] {
            return Err(Error::Invalid(format!(
                "expected actor cotangent [B,{JOINTS}]"
            )));
        }
        let h = history.clone().without_autodiff().autodiff().require_grad();
        let g = goal.clone().without_autodiff().autodiff().require_grad();
        let mut grads = (self.act(&h, &g)? * cotangent.clone().without_autodiff())
            .sum()
            .backward();
        let observation_grad = |grads: &mut _, leaf: &Tensor<2>, name: &str| {
            leaf.grad_remove(grads)
                .ok_or_else(|| Error::MissingGradient(name.into()))
        };
        Ok((
            observation_grad(&mut grads, &h, "actor history")?,
            observation_grad(&mut grads, &g, "actor goal")?,
        ))
    }

    /// Fits the actor and critic with the reference per-update regression sample count.
    pub fn update(
        &mut self,
        batch: &WindowBatch,
        action_scale: &Tensor<1>,
        chunk_rows: usize,
    ) -> Result<Update> {
        self.update_with_regression_rows(batch, action_scale, chunk_rows, REGRESSION_ROWS)
    }

    /// Fits the actor and critic with a caller-selected actor sample count.
    pub fn update_with_regression_rows(
        &mut self,
        batch: &WindowBatch,
        action_scale: &Tensor<1>,
        chunk_rows: usize,
        regression_rows: u32,
    ) -> Result<Update> {
        let mut candidate = self.clone();
        let update = candidate.fit_window(batch, action_scale, chunk_rows, regression_rows)?;
        *self = candidate;
        Ok(update)
    }

    fn fit_window(
        &mut self,
        batch: &WindowBatch,
        action_scale: &Tensor<1>,
        chunk_rows: usize,
        regression_rows: u32,
    ) -> Result<Update> {
        let (history, worlds, rows) = batch.shape()?;
        if chunk_rows == 0 || regression_rows == 0 {
            return Err(Error::Invalid(
                "optimizer chunk and regression rows must be positive".into(),
            ));
        }
        if self.iteration >= u32::MAX / (CRITIC_EPOCHS * CRITIC_MINIBATCHES as u32) {
            return Err(Error::Invalid("learner step count exhausted".into()));
        }
        let env_steps = self
            .env_steps
            .checked_add(u64::from(rows))
            .ok_or_else(|| Error::Invalid("environment step count exhausted".into()))?;
        let m = history * worlds;
        let t =
            u32::try_from(history).map_err(|_| Error::Invalid("too many rollout frames".into()))?;
        let w =
            u32::try_from(worlds).map_err(|_| Error::Invalid("too many rollout worlds".into()))?;
        let device = batch.action.device().without_autodiff();
        let scale = action_scale.clone().without_autodiff();
        let (target, live) = action_targets(
            &batch.action.clone().without_autodiff().reshape([m, JOINTS]),
            &batch
                .raw_loss_action_grad
                .clone()
                .without_autodiff()
                .reshape([m, JOINTS]),
            &scale,
            self.iteration,
        )?;
        let history = batch
            .history
            .clone()
            .without_autodiff()
            .reshape([m, HISTORY_DIM])
            .cast(self.precision);
        let goal = batch
            .goal
            .clone()
            .without_autodiff()
            .reshape([m, GOAL_DIM])
            .cast(self.precision);
        let reg_key = self.key.child(1).child(2);
        let mut losses = Vec::new();
        for step in 0..ACTOR_STEPS {
            let model = self.actor.trainable(self.precision);
            let ids = reg_key
                .child(step)
                .regression_indices(regression_rows, t, w);
            let mask = live.clone().select(0, indices(&ids, &device));
            let divisor = mask.clone().sum().clamp_min(1.);
            let mut gradients = Accumulator::default();
            for (chunk, subset) in ids.chunks(chunk_rows).enumerate() {
                let ix = indices(subset, &device);
                let x = history.clone().select(0, ix.clone()).cast(DType::F32);
                let g = goal.clone().select(0, ix.clone()).cast(DType::F32);
                let y = target.clone().select(0, ix);
                let err = ((model.apply(&x, &g, self.precision) - y)
                    * scale.clone().unsqueeze_dim(0))
                .square()
                .mean_dim(1)
                .squeeze_dim::<1>(1);
                let row = chunk * chunk_rows;
                let loss = (err * mask.clone().slice_dim(0, row..row + subset.len())).sum()
                    / divisor.clone();
                gradients.add(&loss, model.params())?;
                losses.push(loss.without_autodiff());
            }
            self.actor_opt.step(self.actor.params_mut(), gradients)?;
        }
        let actor_loss = mean_loss(losses, f64::from(ACTOR_STEPS));
        let decay =
            0.999f64.min((1. + f64::from(self.iteration)) / (10. + f64::from(self.iteration)));
        for (old, new) in self.ema.params_mut().zip(self.actor.params()) {
            old.value = ema(&old.value, &new.value, decay);
        }

        let targets = td_lambda(
            &batch.reward.clone().without_autodiff(),
            &batch.terminal.clone().without_autodiff(),
            &batch.done.clone().without_autodiff(),
            &batch.next_value.clone().without_autodiff(),
        )?;
        let y = targets.clone().reshape([m]);
        let pre = batch
            .critic_pre
            .clone()
            .without_autodiff()
            .reshape([m, CRITIC_DIM]);
        let post = batch
            .critic_post
            .clone()
            .without_autodiff()
            .reshape([m, CRITIC_DIM]);
        let critic_key = self.key.child(2);
        let mini = m / CRITIC_MINIBATCHES;
        let divisor = f64::from(rows) / CRITIC_MINIBATCHES as f64;
        let mut losses = Vec::new();
        for epoch in 0..CRITIC_EPOCHS {
            let perm = critic_key.child(epoch).permutation(rows);
            for ids in perm.chunks_exact(mini) {
                let model = self.critic.trainable(self.precision);
                let mut gradients = Accumulator::default();
                for subset in ids.chunks(chunk_rows) {
                    let ix = indices(subset, &device);
                    let pred = model.value(&pre.clone().select(0, ix.clone()), self.precision);
                    let loss = (pred - y.clone().select(0, ix)).square().sum() / divisor;
                    gradients.add(&loss, model.net.params())?;
                    losses.push(loss.without_autodiff());
                }
                self.critic_opt
                    .step(self.critic.net.params_mut(), gradients)?;
            }
        }
        let critic_loss = mean_loss(losses, f64::from(CRITIC_EPOCHS) * CRITIC_MINIBATCHES as f64);
        let mut mean = self.critic.mean.zeros_like();
        let mut square = mean.clone();
        for offset in (0..m).step_by(chunk_rows) {
            let values = post
                .clone()
                .slice_dim(0, offset..offset + chunk_rows.min(m - offset));
            mean = mean + values.clone().sum_dim(0).squeeze_dim(0);
            square = square + values.square().sum_dim(0).squeeze_dim(0);
        }
        let mean = mean / f64::from(rows);
        let var = (square / f64::from(rows) - mean.clone().square()).clamp_min(1e-6);
        self.critic.mean = ema(&self.critic.mean, &mean, 0.99);
        self.critic.var = ema(&self.critic.var, &var, 0.99);
        self.key = self.key.child(0);
        self.iteration += 1;
        self.env_steps = env_steps;
        Ok(Update {
            targets,
            actor_loss,
            critic_loss,
        })
    }
}

fn mean_loss(losses: Vec<Tensor<1>>, count: f64) -> f32 {
    (Tensor::cat(losses, 0).sum() / count).into_scalar()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn updates_with_multiple_chunks_and_reuses_actor_for_vjps() -> Result<()> {
        exercise_update(&Device::flex())
    }

    #[cfg(all(target_os = "macos", feature = "metal"))]
    #[test]
    fn metal_updates_with_multiple_chunks_and_reuses_actor_for_vjps() -> Result<()> {
        exercise_update(&Device::metal(Default::default()))
    }

    fn exercise_update(d: &Device) -> Result<()> {
        let root = Key::seed(1);
        let actor = Actor::small_for_test(root.child(1), d)?;
        let ema = actor.clone();
        let critic = Critic::new(root.child(2), d)?;
        let actor_opt = Optimizer::new(actor.params(), true);
        let critic_opt = Optimizer::new(critic.net.params(), false);
        let mut learner = Learner {
            actor,
            ema,
            critic,
            actor_opt,
            critic_opt,
            seed: 1,
            key: root.child(0).child(0).child(0),
            iteration: 0,
            env_steps: 0,
            precision: DType::BF16,
        };
        let batch = WindowBatch {
            history: Tensor::ones([2, 2, HISTORY_DIM], d) * 0.1,
            goal: Tensor::ones([2, 2, GOAL_DIM], d) * 0.2,
            action: Tensor::zeros([2, 2, JOINTS], d),
            raw_loss_action_grad: Tensor::ones([2, 2, JOINTS], d),
            critic_pre: Tensor::ones([2, 2, CRITIC_DIM], d) * 0.1,
            critic_post: Tensor::ones([2, 2, CRITIC_DIM], d) * 0.2,
            reward: Tensor::ones([2, 2], d),
            terminal: Tensor::zeros([2, 2], d),
            done: Tensor::zeros([2, 2], d),
            next_value: Tensor::zeros([2, 2], d),
        };
        let scale = Tensor::ones([JOINTS], d);
        let update = learner.update_with_regression_rows(&batch, &scale, 2, 4)?;
        assert!(update.actor_loss > 0. && update.actor_loss.is_finite());
        assert!(update.critic_loss > 0. && update.critic_loss.is_finite());
        assert_eq!(learner.iteration(), 1);
        assert_eq!(learner.actor_opt.count, ACTOR_STEPS);
        assert_eq!(
            learner.critic_opt.count,
            CRITIC_EPOCHS * u32::try_from(CRITIC_MINIBATCHES).unwrap()
        );
        assert_eq!(learner.env_steps, 4);
        let h = batch.history.reshape([4, HISTORY_DIM]);
        let g = batch.goal.reshape([4, GOAL_DIM]);
        let cotangent = Tensor::ones([4, JOINTS], d);
        let action = learner.act(&h, &g)?;
        let eval = learner.eval_act(&h, &g)?;
        let latent = learner.encode(&g.clone().slice_dim(1, 0..GOAL_DIM - TAIL))?;
        let tail = g.clone().slice_dim(1, GOAL_DIM - TAIL..GOAL_DIM);
        let decoded = learner.decode(&latent, &h, &tail)?;
        assert!((action.clone() - decoded).abs().max().into_scalar::<f32>() < 1e-6);
        assert!(action.clone().abs().max().into_scalar::<f32>() > 0.);
        assert!(eval.abs().max().into_scalar::<f32>() > 0.);
        for _ in 0..2 {
            let (dh, dg) = learner.actor_vjp(&h, &g, &cotangent)?;
            assert!(dh.abs().max().into_scalar::<f32>() > 0.);
            assert!(dg.abs().max().into_scalar::<f32>() > 0.);
        }
        Ok(())
    }
}
