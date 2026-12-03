use crate::{Actor, Critic, Optimizer};
use anyhow::{Result, ensure};
use candle_core::{DType, Tensor};
use rand::{Rng, seq::SliceRandom};
use std::{collections::BTreeMap, ops::Range};

pub const HORIZON: usize = 32;
const GAMMA: f64 = 0.99;
const LAMBDA: f64 = 0.95;

pub struct Observation {
    pub sensor: Tensor,
    pub goal: Tensor,
    pub critic: Tensor,
}
pub trait ImaginedEnvironment {
    fn observation(&self) -> Result<Observation>;
    fn advance(&mut self, action: &Tensor) -> Result<Observation>;
    fn scores(self) -> Result<(Tensor, Tensor)>;
}
pub struct UpdateStats {
    pub mean_return: Tensor,
    pub critic_loss: Tensor,
    pub grad_norm: Tensor,
}
pub struct Rollout {
    pub returns: Tensor,
    inputs: Tensor,
    targets: Tensor,
}

fn gae(
    values: &[Tensor],
    last: &Tensor,
    rewards: &[Tensor],
    dones: &[Tensor],
    vmax: f64,
) -> Result<Tensor> {
    let mut advantage = last.zeros_like()?;
    let mut next = last.clone();
    let mut targets = Vec::with_capacity(values.len());
    for t in (0..values.len()).rev() {
        let live = ((1. - &dones[t])? * GAMMA)?;
        let delta = ((&rewards[t] + (&live * &next)?)? - &values[t])?;
        advantage = (delta + ((&live * LAMBDA)? * &advantage)?)?;
        targets.push((&values[t] + &advantage)?.clamp(f32::MIN as f64, vmax)?);
        next = values[t].clone();
    }
    targets.reverse();
    Ok(Tensor::stack(&targets, 0)?.detach())
}

pub fn imagine(
    actor: &Actor,
    frozen: &Critic,
    mut env: impl ImaginedEnvironment,
    vmax: f64,
) -> Result<Rollout> {
    let mut obs = env.observation()?;
    let mut inputs = Vec::with_capacity(HORIZON);
    for _ in 0..HORIZON {
        inputs.push(obs.critic.detach());
        let action = actor.forward(&obs.sensor, &obs.goal)?;
        obs = env.advance(&action)?;
    }
    let (scores, probabilities) = env.scores()?;
    Rollout::from_scores(
        frozen,
        Tensor::stack(&inputs, 0)?,
        &obs.critic,
        &scores,
        &probabilities,
        vmax,
    )
}

impl Rollout {
    /// Inputs are pre-action critic observations. Rewards, termination probabilities and
    /// the final observation retain their gradient paths through the predicted return.
    pub fn from_scores(
        frozen: &Critic,
        inputs: Tensor,
        final_input: &Tensor,
        scores: &Tensor,
        probabilities: &Tensor,
        vmax: f64,
    ) -> Result<Self> {
        let (horizon, b, features) = inputs.dims3()?;
        ensure!(
            horizon == HORIZON && b > 0 && final_input.dims() == [b, features] && vmax.is_finite(),
            "invalid rollout inputs"
        );
        let inputs = inputs.detach();
        let mut survive = Tensor::ones((b, 1), DType::F32, inputs.device())?;
        let mut returns = survive.zeros_like()?;
        let mut discount = 1.;
        let mut rewards = Vec::with_capacity(HORIZON);
        let mut dones = Vec::with_capacity(HORIZON);
        ensure!(
            scores.dims() == [HORIZON, b, 1] && probabilities.dims() == [HORIZON, b, 1],
            "rollout rewards and termination probabilities must be time-major batch columns"
        );
        for t in 0..HORIZON {
            let reward = scores.get(t)?;
            let done = probabilities.get(t)?;
            returns = (returns + ((&survive * &reward)? * discount)?)?;
            survive = (survive * (1. - &done)?)?;
            discount *= GAMMA;
            rewards.push(reward.detach());
            dones.push(done.detach());
        }
        let last = frozen.forward(final_input)?;
        returns = (returns + ((survive * last.clamp(f32::MIN as f64, vmax)?)? * discount)?)?;
        let values = frozen
            .forward(&inputs.flatten_to(1)?)?
            .reshape((HORIZON, b, 1))?;
        let values = (0..HORIZON)
            .map(|i| values.get(i))
            .collect::<candle_core::Result<Vec<_>>>()?;
        Ok(Rollout {
            returns,
            inputs,
            targets: gae(&values, &last.detach(), &rewards, &dones, vmax)?,
        })
    }
}

#[derive(Copy, Clone)]
pub enum UpdateStage {
    Actor,
    Critic,
}

pub struct ActorCritic<'a> {
    pub actor: &'a Actor,
    pub critic: &'a Critic,
    pub actor_opt: &'a mut Optimizer,
    pub critic_opt: &'a mut Optimizer,
}

impl ActorCritic<'_> {
    pub fn update_chunks<I, F, S>(
        &mut self,
        chunks: I,
        mut start: F,
        max_step_reward: f64,
        rng: &mut impl Rng,
        report: impl FnMut(UpdateStage, usize, usize),
    ) -> Result<UpdateStats>
    where
        I: IntoIterator<Item = Range<usize>>,
        F: FnMut(Range<usize>) -> Result<S>,
        S: ImaginedEnvironment,
    {
        let actor = self.actor;
        self.update(
            chunks,
            |range, frozen, vmax| Ok((imagine(actor, frozen, start(range)?, vmax)?, None)),
            max_step_reward,
            rng,
            report,
        )
    }

    /// Each chunk supplies gradients of its negative mean return, before batch weighting.
    pub fn update_external_chunks<I, F>(
        &mut self,
        chunks: I,
        mut produce: F,
        max_step_reward: f64,
        rng: &mut impl Rng,
        report: impl FnMut(UpdateStage, usize, usize),
    ) -> Result<UpdateStats>
    where
        I: IntoIterator<Item = Range<usize>>,
        F: FnMut(Range<usize>, &Critic, f64) -> Result<(Rollout, BTreeMap<String, Tensor>)>,
    {
        self.update(
            chunks,
            |range, frozen, vmax| {
                let (rollout, gradients) = produce(range, frozen, vmax)?;
                Ok((rollout, Some(gradients)))
            },
            max_step_reward,
            rng,
            report,
        )
    }

    fn update<I, F>(
        &mut self,
        chunks: I,
        mut produce: F,
        max_step_reward: f64,
        rng: &mut impl Rng,
        mut report: impl FnMut(UpdateStage, usize, usize),
    ) -> Result<UpdateStats>
    where
        I: IntoIterator<Item = Range<usize>>,
        F: FnMut(Range<usize>, &Critic, f64) -> Result<(Rollout, Option<BTreeMap<String, Tensor>>)>,
    {
        let chunks: Vec<_> = chunks.into_iter().collect();
        let mut total = 0;
        for range in &chunks {
            ensure!(
                range.start == total && !range.is_empty(),
                "microbatches must partition the entire policy batch"
            );
            total = range.end;
        }
        ensure!(
            total > 0 && max_step_reward.is_finite() && max_step_reward > 0.,
            "invalid policy batch"
        );
        let micro = chunks[0].len();
        let vmax = max_step_reward / (1. - GAMMA);
        let frozen = self.critic.frozen();
        let mut inputs = Vec::new();
        let mut targets = Vec::new();
        let mut means = Vec::new();
        let count = chunks.len();
        report(UpdateStage::Actor, 0, count);
        for (chunk, range) in chunks.into_iter().enumerate() {
            let result = crate::autoreleasepool(|| -> Result<()> {
                let n = range.len();
                let (rollout, gradients) = produce(range, &frozen, vmax)?;
                ensure!(rollout.returns.dim(0)? == n, "wrong policy batch length");
                let batch_mean = rollout.returns.mean_all()?;
                let weight = n as f64 / total as f64;
                match gradients {
                    Some(gradients) => self.actor_opt.accumulate_named(&gradients, weight)?,
                    None => self.actor_opt.accumulate(&batch_mean.neg()?, weight)?,
                }
                means.push((batch_mean.detach() * weight)?);
                inputs.push(rollout.inputs);
                targets.push(rollout.targets);
                Ok(())
            });
            if let Err(error) = result {
                self.actor_opt.discard_accumulated();
                return Err(error);
            }
            report(UpdateStage::Actor, chunk + 1, count);
        }
        let grad_norm = crate::autoreleasepool(|| self.actor_opt.apply_accumulated())?;
        let mean_return = Tensor::stack(&means, 0)?.sum_all()?;
        let inputs = Tensor::cat(&inputs, 1)?.flatten_to(1)?;
        let targets = Tensor::cat(&targets, 1)?.flatten_to(1)?;
        let critic_loss = fit_critic(
            self.critic,
            self.critic_opt,
            &inputs,
            &targets,
            micro,
            rng,
            &mut report,
        )?;
        Ok(UpdateStats {
            mean_return,
            critic_loss,
            grad_norm,
        })
    }
}

fn fit_critic(
    critic: &Critic,
    opt: &mut Optimizer,
    inputs: &Tensor,
    targets: &Tensor,
    micro: usize,
    rng: &mut impl Rng,
    report: &mut impl FnMut(UpdateStage, usize, usize),
) -> Result<Tensor> {
    let n = inputs.dim(0)?;
    ensure!(
        n.is_multiple_of(4),
        "critic requires four equal minibatches"
    );
    let mut permutation = (0..u32::try_from(n)?).collect::<Vec<_>>();
    permutation.shuffle(rng);
    let mut losses = Vec::with_capacity(20);
    let total = 20 * (n / 4).div_ceil((HORIZON / 4) * micro);
    let mut submitted = 0;
    report(UpdateStage::Critic, submitted, total);
    for _ in 0..5 {
        for indices in permutation.chunks_exact(n / 4) {
            let mut partials = Vec::new();
            for slice in indices.chunks((HORIZON / 4) * micro) {
                let partial = crate::autoreleasepool(|| -> Result<Tensor> {
                    let ids = Tensor::from_slice(slice, slice.len(), inputs.device())?;
                    let pred = critic.forward(&inputs.index_select(&ids, 0)?)?;
                    let loss = (pred - targets.index_select(&ids, 0)?)?.sqr()?.mean_all()?;
                    let weight = slice.len() as f64 / indices.len() as f64;
                    opt.accumulate(&loss, weight)?;
                    Ok((loss.detach() * weight)?)
                })?;
                partials.push(partial);
                submitted += 1;
                report(UpdateStage::Critic, submitted, total);
            }
            crate::autoreleasepool(|| opt.apply_accumulated())?;
            losses.push(Tensor::stack(&partials, 0)?.sum_all()?);
        }
    }
    Ok(Tensor::stack(&losses, 0)?.mean_all()?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;
    #[test]
    fn trajectory_gradients_include_soft_survival_and_terminal_bootstrap() -> Result<()> {
        use candle_core::Var;
        let d = Device::Cpu;
        let critic = Critic::new(0, &d)?.frozen();
        let inputs = Var::zeros((HORIZON, 1, 738), DType::F32, &d)?;
        let terminal = Var::ones((1, 738), DType::F32, &d)?;
        let rewards = Var::ones((HORIZON, 1, 1), DType::F32, &d)?;
        let done = Var::from_tensor(&(&rewards.detach() * 0.02)?)?;
        let rollout = Rollout::from_scores(
            &critic,
            inputs.as_tensor().clone(),
            &terminal,
            &rewards,
            &done,
            100.,
        )?;
        let grad = rollout.returns.sum_all()?.backward()?;
        assert!(grad.get(&inputs).is_none());
        let r = grad
            .get(&rewards)
            .unwrap()
            .flatten_all()?
            .to_vec1::<f32>()?;
        let p = GAMMA * 0.98;
        for (t, actual) in r.iter().enumerate() {
            assert!((*actual as f64 - p.powi(t as i32)).abs() < 2e-6);
        }
        let last = critic.forward(&terminal)?.sum_all()?;
        let value = last.to_scalar::<f32>()? as f64;
        let last_d = grad.get(&done).unwrap().flatten_all()?.to_vec1::<f32>()?[HORIZON - 1];
        assert!((last_d as f64 + p.powi((HORIZON - 1) as i32) * GAMMA * value).abs() < 2e-6);
        let direct = last.backward()?;
        let expected = (direct.get(&terminal).unwrap() * p.powi(HORIZON as i32))?;
        let error = (grad.get(&terminal).unwrap() - expected)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(error < 1e-5, "terminal adjoint error {error}");
        let targets = rollout.targets.sum_all()?.backward()?;
        assert!(
            targets.get(&terminal).is_none()
                && targets.get(&rewards).is_none()
                && targets.get(&done).is_none()
        );
        Ok(())
    }

    #[test]
    fn gae_cuts_terminal_bootstrap_and_discounts_soft_done() -> Result<()> {
        let t = |v: f32| Tensor::new(&[[v]], &Device::Cpu);
        let targets = gae(
            &[t(1.)?, t(2.)?],
            &t(9.)?,
            &[t(3.)?, t(4.)?],
            &[t(0.5)?, t(1.)?],
            100.,
        )?;
        let actual = targets.flatten_all()?.to_vec1::<f32>()?;
        assert!((actual[0] - (3. + 0.5 * 0.99 * 2. + 0.5 * 0.99 * 0.95 * 2.)).abs() < 1e-5);
        assert_eq!(actual[1], 4.);
        Ok(())
    }
}
