use anyhow::{Result, ensure};
#[cfg(test)]
use candle_core::Device;
use candle_core::{DType, Tensor, Var, backprop::GradStore};
use nabla_engine::{Domain, Engine, State as Physics, Tape};
#[cfg(test)]
use nabla_mimic::Mode;
use nabla_mimic::{State, TrackingTask};
use nabla_po::{Learner, WindowBatch, clip_cotangents};
use rand::Rng;
#[cfg(test)]
use rand::SeedableRng;
#[cfg(test)]
use rand_chacha::ChaCha8Rng;
#[cfg(test)]
use rand_distr::{Distribution, StandardNormal};

pub(crate) fn physics(s: &State) -> Physics {
    Physics {
        qpos: s.qpos.clone(),
        qvel: s.qvel.clone(),
        warm: s.warm.clone(),
    }
}

pub(crate) fn domain(s: &State) -> Domain {
    Domain {
        friction: s.friction.clone(),
        com: s.com.clone(),
    }
}

fn choose(mask: &Tensor, yes: &Tensor, no: &Tensor) -> Result<Tensor> {
    let mut shape = vec![1; yes.rank()];
    shape[0] = yes.dim(0)?;
    Ok(mask
        .reshape(shape)?
        .broadcast_as(yes.shape())?
        .where_cond(yes, no)?)
}

fn masked(mask: &Tensor, tensor: &Tensor) -> Result<Tensor> {
    choose(mask, tensor, &tensor.zeros_like()?)
}

fn splice(done: &Tensor, values: &[u8], reset: &State, next: &State) -> Result<State> {
    if values.iter().all(|v| *v == 0) {
        return Ok(next.clone());
    }
    let mut out = next.clone();
    for (i, &mask) in values.iter().enumerate() {
        if mask != 0 {
            out.frames[i] = reset.frames[i];
            out.steps[i] = reset.steps[i];
            out.noise_keys[i] = reset.noise_keys[i];
        }
    }
    out.qpos = choose(done, &reset.qpos, &next.qpos)?;
    out.qvel = choose(done, &reset.qvel, &next.qvel)?;
    out.warm = choose(done, &reset.warm, &next.warm)?;
    out.history = choose(done, &reset.history, &next.history)?;
    out.previous = choose(done, &reset.previous, &next.previous)?;
    out.friction = choose(done, &reset.friction, &next.friction)?;
    out.com = choose(done, &reset.com, &next.com)?;
    out.bias = choose(done, &reset.bias, &next.bias)?;
    Ok(out)
}

fn leaf(t: &Tensor) -> Result<Tensor> {
    Ok(Var::from_tensor(&t.detach())?.into_inner())
}

fn gradient(g: &GradStore, t: &Tensor) -> Result<Tensor> {
    match g.get(t) {
        Some(v) => Ok(v.detach()),
        None => Ok(t.zeros_like()?),
    }
}

fn dot(x: &Tensor, y: &Tensor) -> Result<Tensor> {
    Ok((x * y)?.sum_all()?)
}

struct Cotangent {
    qpos: Tensor,
    qvel: Tensor,
    history: Tensor,
    previous: Tensor,
}
impl Cotangent {
    fn leaves(s: &State) -> Result<State> {
        Ok(State {
            qpos: leaf(&s.qpos)?,
            qvel: leaf(&s.qvel)?,
            history: leaf(&s.history)?,
            previous: leaf(&s.previous)?,
            ..s.clone()
        })
    }
    fn contribute(&self, s: &State, alive: &Tensor) -> Result<Tensor> {
        let mut acc = dot(&s.qpos, &masked(alive, &self.qpos)?)?;
        for (x, g) in [
            (&s.qvel, &self.qvel),
            (&s.history, &self.history),
            (&s.previous, &self.previous),
        ] {
            acc = (&acc + dot(x, &masked(alive, g)?)?)?;
        }
        Ok(acc)
    }
}

struct Step {
    state: State,
    reached: Physics,
    tape: Tape,
    actual: Tensor,
    latent: Tensor,
    discount: Tensor,
    term: Tensor,
    done: Tensor,
}

struct Record {
    history: Tensor,
    goal: Tensor,
    action: Tensor,
    critic_pre: Tensor,
    critic_post: Tensor,
    reward: Tensor,
    terminal: Tensor,
    done: Tensor,
    next_value: Tensor,
}

pub struct Rollout {
    pub loss: f32,
    pub random_cpu_s: f64,
    pub random_wait_s: f64,
    pub done_readback_s: f64,
    pub forward_s: f64,
    pub backward_s: f64,
    pub state: State,
    pub batch: WindowBatch,
    pub frames: Vec<u32>,
}

pub struct Window<'a> {
    pub engine: &'a Engine,
    pub task: &'a TrackingTask,
    pub learner: &'a Learner,
}

#[cfg(test)]
fn noise(shape: (usize, usize), d: &Device, rng: &mut impl Rng) -> Result<Tensor> {
    let values = (0..shape.0 * shape.1)
        .map(|_| {
            let x: f32 = StandardNormal.sample(rng);
            x * 0.1
        })
        .collect::<Vec<_>>();
    Ok(Tensor::from_vec(values, shape, d)?)
}

fn sanitize(t: &Tensor) -> Result<Tensor> {
    Ok(t.abs()?.le(f32::MAX)?.where_cond(t, &t.zeros_like()?)?)
}

impl Window<'_> {
    pub fn run(
        &self,
        state: State,
        reset: &State,
        horizon: usize,
        rng: &mut impl Rng,
    ) -> Result<Rollout> {
        ensure!(horizon > 0, "empty rollout window");
        crate::prefetch::window(horizon, state.frames.len(), rng, |inputs| {
            self.run_prepared(state, reset, horizon, inputs)
        })
    }
    fn run_prepared(
        &self,
        mut state: State,
        reset: &State,
        horizon: usize,
        inputs: &mut crate::prefetch::Prefetch,
    ) -> Result<Rollout> {
        let n = state.frames.len();
        let d = state.qpos.device().clone();
        let mut discount = Tensor::ones(n, DType::F32, &d)?;
        let mut returns = discount.zeros_like()?;
        let mut done_readback = std::time::Duration::ZERO;
        let mut tape = Vec::with_capacity(horizon);
        let mut records = Vec::with_capacity(horizon);
        let mut frames = Vec::with_capacity(horizon * n);
        let timer = std::time::Instant::now();
        for _ in 0..horizon {
            let (next, next_discount, row, record, reached_frames) =
                crate::scope(|| -> Result<_> {
                    let noise = inputs.policy(&state.noise_keys)?;
                    let obs = self
                        .task
                        .observe_with_noise(&state, Some(noise.orientation))?;
                    let latent = self.learner.encode(&obs.goal.narrow(1, 0, 680)?)?.detach();
                    let action = self
                        .learner
                        .decode(&latent, &obs.history, &obs.goal.narrow(1, 680, 6)?)?
                        .detach();
                    let actual = (&action + Tensor::from_vec(noise.action, action.dims2()?, &d)?)?;
                    let ctrl = self.task.control(&state, &actual)?;
                    let (reached, tape) =
                        self.engine.step(&physics(&state), &ctrl, &domain(&state))?;
                    let next = self.task.advance_with_noise(
                        &state,
                        &actual,
                        (
                            reached.qpos.clone(),
                            reached.qvel.clone(),
                            reached.warm.clone(),
                        ),
                        inputs.sensors()?,
                    )?;
                    let reward = sanitize(
                        &(self.task.reward(&state, &next, &actual)?.total()?
                            + self.task.penalty(&next)?)?,
                    )?;
                    let (terminal, truncated) = self.task.ends(&next)?;
                    let timeout = Tensor::from_vec(
                        next.steps.iter().map(|&t| u8::from(t >= 500)).collect(),
                        n,
                        &d,
                    )?;
                    let done = terminal.maximum(&truncated)?.maximum(&timeout)?;
                    let critic_post = self.task.critic_obs(&next)?;
                    let next_value = sanitize(&self.learner.value(&critic_post)?)?;
                    let new_discount =
                        done.where_cond(&discount.ones_like()?, &discount.affine(0.99, 0.)?)?;
                    let reached_frames = next.frames.clone();
                    let start = std::time::Instant::now();
                    let masks = done.to_vec1::<u8>()?;
                    done_readback += start.elapsed();
                    let next = splice(&done, &masks, reset, &next)?;
                    let record = Record {
                        history: obs.history.to_dtype(DType::BF16)?,
                        goal: obs.goal.to_dtype(DType::BF16)?,
                        action,
                        critic_pre: obs.critic,
                        critic_post,
                        reward,
                        terminal: terminal.clone(),
                        done: done.clone(),
                        next_value,
                    };
                    let step = Step {
                        state,
                        reached,
                        tape,
                        actual,
                        latent,
                        discount,
                        term: terminal,
                        done,
                    };
                    Ok((next, new_discount, step, record, reached_frames))
                })?;
            let bootstrap = record.done.minimum(&record.terminal.eq(0u8)?)?;
            let boot = masked(&bootstrap, &record.next_value.affine(0.99, 0.)?)?;
            returns = (returns + (&row.discount * (&record.reward + boot)?)?)?;
            state = next;
            discount = next_discount;
            frames.extend(reached_frames);
            tape.push(row);
            records.push(record);
        }
        d.synchronize()?;
        let final_value = sanitize(&self.learner.value(&self.task.critic_obs(&state)?)?)?;
        let loss = (returns + (&discount * final_value)?)?
            .mean_all()?
            .neg()?
            .to_scalar::<f32>()?;
        let forward_s = timer.elapsed().as_secs_f64();
        let back_timer = std::time::Instant::now();
        let mut carry = None;
        let mut raw = Vec::with_capacity(horizon);
        for (t, row) in tape.into_iter().enumerate().rev() {
            let (prev, ga) =
                crate::scope(|| self.backward(row, carry.as_ref(), t + 1 == horizon, inputs))?;
            carry = Some(prev);
            raw.push(ga);
        }
        raw.reverse();
        fn stack(
            records: &[Record],
            f: impl Fn(&Record) -> &Tensor,
        ) -> candle_core::Result<Tensor> {
            Tensor::stack(&records.iter().map(f).collect::<Vec<_>>(), 0)
        }
        let batch = WindowBatch {
            history: stack(&records, |r| &r.history)?,
            goal: stack(&records, |r| &r.goal)?,
            action: stack(&records, |r| &r.action)?,
            raw_loss_action_grad: Tensor::stack(&raw, 0)?,
            critic_pre: stack(&records, |r| &r.critic_pre)?,
            critic_post: stack(&records, |r| &r.critic_post)?,
            reward: stack(&records, |r| &r.reward)?,
            terminal: stack(&records, |r| &r.terminal)?,
            done: stack(&records, |r| &r.done)?,
            next_value: stack(&records, |r| &r.next_value)?,
        };
        d.synchronize()?;
        Ok(Rollout {
            loss,
            random_cpu_s: inputs.cpu.as_secs_f64(),
            random_wait_s: inputs.wait.as_secs_f64(),
            done_readback_s: done_readback.as_secs_f64(),
            forward_s,
            backward_s: back_timer.elapsed().as_secs_f64(),
            state,
            batch,
            frames,
        })
    }

    fn backward(
        &self,
        row: Step,
        carry: Option<&Cotangent>,
        last: bool,
        inputs: &mut crate::prefetch::Prefetch,
    ) -> Result<(Cotangent, Tensor)> {
        let noise = inputs.policy(&row.state.noise_keys)?;
        let s = Cotangent::leaves(&row.state)?;
        let a = leaf(&row.actual)?;
        let q = leaf(&row.reached.qpos)?;
        let v = leaf(&row.reached.qvel)?;
        let orientation = self
            .task
            .actor_orientation_with_noise(&s, Some(noise.orientation))?;
        let history = s.history.reshape((s.frames.len(), nabla_po::HISTORY_DIM))?;
        let policy = self.learner.decode(&row.latent, &history, &orientation)?;
        let next = self.task.advance_with_noise(
            &s,
            &a,
            (q.clone(), v.clone(), row.reached.warm),
            inputs.sensors()?,
        )?;
        let r =
            sanitize(&(self.task.reward(&s, &next, &a)?.total()? + self.task.penalty(&next)?)?)?;
        let mut has_bootstrap = last || next.steps.iter().any(|&age| age >= 500);
        if !has_bootstrap {
            for &frame in &next.frames {
                if frame == self.task.library().clip_end(frame)? {
                    has_bootstrap = true;
                    break;
                }
            }
        }
        let target = if has_bootstrap {
            let bootstrap = if last {
                row.term.eq(0u8)?
            } else {
                row.done.minimum(&row.term.eq(0u8)?)?
            };
            let value = sanitize(&self.learner.value(&self.task.critic_obs(&next)?)?)?;
            (r + masked(&bootstrap, &value.affine(0.99, 0.)?)?)?
        } else {
            r
        };
        let mut obj = (&row.discount * target)?.mean_all()?.neg()?;
        if let Some(g) = carry {
            obj = (obj + g.contribute(&next, &row.done.eq(0u8)?)?)?;
        }
        let direct = obj.backward()?;
        let (dq, dv, du) = self.engine.vjp(
            &row.tape,
            &domain(&s),
            &gradient(&direct, &q)?,
            &gradient(&direct, &v)?,
        )?;
        let control = dot(&self.task.control(&s, &a)?, &du.detach())?.backward()?;
        let ga = (gradient(&direct, &a)? + gradient(&control, &a)?)?.detach();
        let feedback = dot(&policy, &clip_cotangents(&ga)?.detach())?.backward()?;
        let sum = |x: &Tensor| -> Result<Tensor> {
            Ok((gradient(&direct, x)? + gradient(&control, x)?)?
                .add(&gradient(&feedback, x)?)?
                .detach())
        };
        Ok((
            Cotangent {
                qpos: (sum(&s.qpos)? + dq)?.detach(),
                qvel: (sum(&s.qvel)? + dv)?.detach(),
                history: sum(&s.history)?,
                previous: sum(&s.previous)?,
            },
            ga,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nabla_mimic::MotionLibrary;
    use std::path::Path;

    fn loss(
        w: &Window<'_>,
        mut state: State,
        reset: &State,
        seed: u64,
        direction: &Tensor,
        epsilon: f64,
    ) -> Result<f64> {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut cost = 0.;
        let mut discount = 1.;
        for t in 0..3 {
            let mut step_rng = ChaCha8Rng::seed_from_u64(rng.random());
            let obs = w.task.observe(&state, Mode::Train, &mut step_rng)?;
            let action = w.learner.act(&obs.history, &obs.goal)?;
            let mut a = (&action + noise(action.dims2()?, action.device(), &mut step_rng)?)?;
            if t == 0 {
                a = (&a + direction.affine(epsilon, 0.)?)?;
            }
            let p = w.engine.forward(
                &physics(&state),
                &w.task.control(&state, &a)?,
                &domain(&state),
            )?;
            let next = w
                .task
                .advance(&state, &a, (p.qpos, p.qvel, p.warm), Mode::Train)?;
            let r = (w.task.reward(&state, &next, &a)?.total()? + w.task.penalty(&next)?)?
                .to_vec1::<f32>()?[0];
            cost -= discount * f64::from(r);
            discount *= 0.99;
            let (term, trunc) = w.task.ends(&next)?;
            let term = term.to_vec1::<u8>()?[0] != 0;
            let trunc = trunc.to_vec1::<u8>()?[0] != 0 || next.steps[0] >= 500;
            if !term && trunc {
                cost -= discount
                    * f64::from(
                        w.learner
                            .value(&w.task.critic_obs(&next)?)?
                            .to_vec1::<f32>()?[0],
                    );
            }
            state = if term || trunc {
                discount = 1.;
                reset.clone()
            } else {
                next
            };
        }
        Ok(cost
            - discount
                * f64::from(
                    w.learner
                        .value(&w.task.critic_obs(&state)?)?
                        .to_vec1::<f32>()?[0],
                ))
    }

    #[test]
    #[ignore = "requires the G1 LAFAN1 files and an Apple Metal GPU"]
    fn rollout_action_gradient_matches_independent_perturbation() -> Result<()> {
        let d = Device::new_metal(0)?;
        let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data");
        let engine = std::sync::Arc::new(Engine::new(&d)?);
        let task = TrackingTask::new(MotionLibrary::load(&data)?, &d)?.with_engine(engine.clone());
        let learner = Learner::new(0, &d)?;
        let window = Window {
            task: &task,
            engine: &engine,
            learner: &learner,
        };
        let mut rng = ChaCha8Rng::seed_from_u64(7);
        let mut s = task.reset(&[123], Mode::Eval, &mut rng)?;
        let mut q = s.qpos.to_vec2::<f32>()?.remove(0);
        q[2] += 0.12;
        s.qpos = Tensor::from_vec(q, (1, 36), &d)?;
        let reset = task.reset(&[250], Mode::Eval, &mut rng)?;
        for age in [0, 499] {
            s.steps[0] = age;
            let r = window.run(s.clone(), &reset, 3, &mut ChaCha8Rng::seed_from_u64(19))?;
            let grad = r.batch.raw_loss_action_grad.get(0)?;
            let norm = grad.sqr()?.sum_all()?.sqrt()?.to_scalar::<f32>()?;
            ensure!(
                norm.is_finite() && norm > 1e-6,
                "invalid action gradient {norm}"
            );
            let v = grad.affine(1. / f64::from(norm), 0.)?;
            let e = 0.005;
            let numerical = (loss(&window, s.clone(), &reset, 19, &v, e)?
                - loss(&window, s.clone(), &reset, 19, &v, -e)?)
                / (2. * e);
            eprintln!(
                "G1 three-step action directional derivative: age {age}, analytic {norm}, central difference {numerical}"
            );
            ensure!(
                (f64::from(norm) - numerical).abs() <= 0.05 * f64::from(norm) + 1e-4,
                "window derivative mismatch"
            );
        }
        Ok(())
    }
}
