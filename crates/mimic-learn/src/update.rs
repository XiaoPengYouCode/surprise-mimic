use crate::{Actor, Critic, Optimizer};
use anyhow::{Result, ensure};
use candle_core::{DType, Tensor};
use rand::{Rng, seq::SliceRandom};
use std::ops::Range;

const HORIZON: usize = 32;
const GAMMA: f64 = 0.99;
const LAMBDA: f64 = 0.95;

pub struct Observation {
    pub sensor: Tensor,
    pub goal: Tensor,
    pub critic: Tensor,
}
pub struct Step {
    pub observation: Observation,
    pub reward: Tensor,
    pub done: Tensor,
}
pub struct UpdateStats {
    pub mean_return: Tensor,
    pub critic_loss: Tensor,
    pub grad_norm: Tensor,
}
struct Rollout {
    returns: Tensor,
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

fn imagine(
    actor: &Actor,
    frozen: &Critic,
    mut obs: Observation,
    mut step: impl FnMut(usize, &Tensor) -> Result<Step>,
    vmax: f64,
) -> Result<Rollout> {
    let b = obs.critic.dim(0)?;
    let mut survive = Tensor::ones((b, 1), DType::F32, obs.critic.device())?;
    let mut returns = survive.zeros_like()?;
    let mut discount = 1.;
    let mut inputs = Vec::with_capacity(HORIZON);
    let mut rewards = Vec::with_capacity(HORIZON);
    let mut dones = Vec::with_capacity(HORIZON);
    for t in 0..HORIZON {
        inputs.push(obs.critic.detach());
        let action = actor.forward(&obs.sensor, &obs.goal)?;
        let transition = step(t, &action)?;
        ensure!(
            transition.reward.dims() == [b, 1] && transition.done.dims() == [b, 1],
            "reward and termination probability must be batch columns"
        );
        returns = (returns + ((&survive * &transition.reward)? * discount)?)?;
        survive = (survive * (1. - &transition.done)?)?;
        discount *= GAMMA;
        rewards.push(transition.reward.detach());
        dones.push(transition.done.detach());
        obs = transition.observation;
    }
    let last = frozen.forward(&obs.critic)?;
    returns = (returns + ((survive * last.clamp(f32::MIN as f64, vmax)?)? * discount)?)?;
    let inputs = Tensor::stack(&inputs, 0)?;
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
        mut report: impl FnMut(UpdateStage, usize, usize),
    ) -> Result<UpdateStats>
    where
        I: IntoIterator<Item = Range<usize>>,
        F: FnMut(Range<usize>) -> Result<(Observation, S)>,
        S: FnMut(usize, &Tensor) -> Result<Step>,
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
            let n = range.len();
            let (obs, step) = start(range)?;
            ensure!(obs.sensor.dim(0)? == n, "wrong initial batch length");
            let rollout = imagine(self.actor, &frozen, obs, step, vmax)?;
            let batch_mean = rollout.returns.mean_all()?;
            let weight = n as f64 / total as f64;
            self.actor_opt.accumulate(&batch_mean.neg()?, weight)?;
            means.push((batch_mean.detach() * weight)?);
            inputs.push(rollout.inputs);
            targets.push(rollout.targets);
            report(UpdateStage::Actor, chunk + 1, count);
        }
        let grad_norm = self.actor_opt.apply_accumulated()?;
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
                let ids = Tensor::from_slice(slice, slice.len(), inputs.device())?;
                let pred = critic.forward(&inputs.index_select(&ids, 0)?)?;
                let loss = (pred - targets.index_select(&ids, 0)?)?.sqr()?.mean_all()?;
                let weight = slice.len() as f64 / indices.len() as f64;
                opt.accumulate(&loss, weight)?;
                partials.push((loss.detach() * weight)?);
                submitted += 1;
                report(UpdateStage::Critic, submitted, total);
            }
            opt.apply_accumulated()?;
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
