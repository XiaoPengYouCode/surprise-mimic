use anyhow::{Result, ensure};
use candle_core::{DType, Device, Tensor, Var, backprop::GradStore};
use nabla_engine::{Domain, Engine, State as Physics, Tape};
use nabla_mimic::{Mode, State, TrackingTask};
use nabla_po::{Learner, WindowBatch, clip_cotangents};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, StandardNormal};

pub(crate) fn physics<F, K>(s: &State<F, K>) -> Physics {
    Physics {
        qpos: s.qpos.clone(),
        qvel: s.qvel.clone(),
        warm: s.warm.clone(),
    }
}

pub(crate) fn domain<F, K>(s: &State<F, K>) -> Domain {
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

mod metadata;
use metadata::{WindowFrames, WindowState};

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
    fn leaves<F: Clone, K: Clone>(s: &State<F, K>) -> Result<State<F, K>> {
        Ok(State {
            qpos: leaf(&s.qpos)?,
            qvel: leaf(&s.qvel)?,
            history: leaf(&s.history)?,
            previous: leaf(&s.previous)?,
            ..s.clone()
        })
    }
    fn contribute<F, K>(&self, s: &State<F, K>, alive: &Tensor) -> Result<Tensor> {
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

struct Step<F: WindowFrames> {
    state: WindowState<F>,
    reached: Physics,
    tape: Tape,
    actual: Tensor,
    latent: Tensor,
    discount: Tensor,
    term: Tensor,
    done: Tensor,
    seed: u64,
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
        #[cfg(feature = "device-window")]
        {
            self.run_with_frames(
                metadata::upload(&state)?,
                &metadata::upload(reset)?,
                horizon,
                rng,
            )
        }
        #[cfg(not(feature = "device-window"))]
        self.run_with_frames(state, reset, horizon, rng)
    }

    fn run_with_frames<F: WindowFrames>(
        &self,
        mut state: WindowState<F>,
        reset: &WindowState<F>,
        horizon: usize,
        rng: &mut impl Rng,
    ) -> Result<Rollout> {
        ensure!(horizon > 0, "empty rollout window");
        let n = state.qpos.dim(0)?;
        let d = state.qpos.device().clone();
        let mut discount = Tensor::ones(n, DType::F32, &d)?;
        let mut returns = discount.zeros_like()?;
        let mut tape = Vec::with_capacity(horizon);
        let mut records = Vec::with_capacity(horizon);
        let mut frames = Vec::with_capacity(horizon);
        let mut bootstrap = Vec::with_capacity(horizon);
        let timer = std::time::Instant::now();
        for _ in 0..horizon {
            let seed = rng.random();
            let (next, next_discount, row, record, reached_frames, has_bootstrap) =
                crate::scope(|| -> Result<_> {
                    let mut step_rng = ChaCha8Rng::seed_from_u64(seed);
                    let obs = self.task.observe(&state, Mode::Train, &mut step_rng)?;
                    let latent = self.learner.encode(&obs.goal.narrow(1, 0, 680)?)?.detach();
                    let action = self
                        .learner
                        .decode(&latent, &obs.history, &obs.goal.narrow(1, 680, 6)?)?
                        .detach();
                    let actual = (&action + noise(action.dims2()?, &d, &mut step_rng)?)?;
                    let ctrl = self.task.control(&state, &actual)?;
                    let (reached, tape) =
                        self.engine.step(&physics(&state), &ctrl, &domain(&state))?;
                    let next = F::advance(
                        self,
                        &state,
                        &actual,
                        (
                            reached.qpos.clone(),
                            reached.qvel.clone(),
                            reached.warm.clone(),
                        ),
                    )?;
                    let reward = sanitize(
                        &(self.task.reward(&state, &next, &actual)?.total()?
                            + self.task.penalty(&next)?)?,
                    )?;
                    let (terminal, truncated) = self.task.ends(&next)?;
                    let (truncated, has_bootstrap) = F::truncation(self.task, &next, &truncated)?;
                    let done = terminal.maximum(&truncated)?;
                    let critic_post = self.task.critic_obs(&next)?;
                    let next_value = sanitize(&self.learner.value(&critic_post)?)?;
                    let new_discount =
                        done.where_cond(&discount.ones_like()?, &discount.affine(0.99, 0.)?)?;
                    let reached_frames = next.frames.clone();
                    let next = F::splice(&done, reset, next)?;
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
                        seed,
                    };
                    Ok((
                        next,
                        new_discount,
                        step,
                        record,
                        reached_frames,
                        has_bootstrap,
                    ))
                })?;
            let eligible = record.done.minimum(&record.terminal.eq(0u8)?)?;
            let boot = masked(&eligible, &record.next_value.affine(0.99, 0.)?)?;
            returns = (returns + (&row.discount * (&record.reward + boot)?)?)?;
            state = next;
            discount = next_discount;
            frames.push(reached_frames);
            bootstrap.push(has_bootstrap);
            tape.push(row);
            records.push(record);
        }
        d.synchronize()?;
        let final_value = sanitize(&self.learner.value(&self.task.critic_obs(&state)?)?)?;
        let loss = (returns + (&discount * final_value)?)?
            .mean_all()?
            .neg()?
            .to_scalar::<f32>()?;
        let (state, frames, bootstrap) = F::finish(state, frames, bootstrap)?;
        let forward_s = timer.elapsed().as_secs_f64();
        let back_timer = std::time::Instant::now();
        let mut carry = None;
        let mut raw = Vec::with_capacity(horizon);
        for (t, row) in tape.into_iter().enumerate().rev() {
            let (prev, ga) = crate::scope(|| {
                self.backward(row, carry.as_ref(), t + 1 == horizon, bootstrap[t])
            })?;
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
            forward_s,
            backward_s: back_timer.elapsed().as_secs_f64(),
            state,
            batch,
            frames,
        })
    }

    fn backward<F: WindowFrames>(
        &self,
        row: Step<F>,
        carry: Option<&Cotangent>,
        last: bool,
        has_bootstrap: bool,
    ) -> Result<(Cotangent, Tensor)> {
        let s = Cotangent::leaves(&row.state)?;
        let a = leaf(&row.actual)?;
        let q = leaf(&row.reached.qpos)?;
        let v = leaf(&row.reached.qvel)?;
        let mut rng = ChaCha8Rng::seed_from_u64(row.seed);
        let orientation = self.task.actor_orientation(&s, Mode::Train, &mut rng)?;
        let history = s.history.reshape((s.qpos.dim(0)?, nabla_po::HISTORY_DIM))?;
        let policy = self.learner.decode(&row.latent, &history, &orientation)?;
        let next = F::advance(self, &s, &a, (q.clone(), v.clone(), row.reached.warm))?;
        let r =
            sanitize(&(self.task.reward(&s, &next, &a)?.total()? + self.task.penalty(&next)?)?)?;
        let target = if last || has_bootstrap {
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

    #[cfg(feature = "device-window")]
    #[test]
    #[ignore = "requires the G1 LAFAN1 files and an Apple Metal GPU"]
    fn device_window_preserves_resets_and_action_gradients() -> Result<()> {
        let device = Device::new_metal(0)?;
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data");
        let engine = std::sync::Arc::new(Engine::new(&device)?);
        let task =
            TrackingTask::new(MotionLibrary::load(&dir)?, &device)?.with_engine(engine.clone());
        let learner = Learner::new(0, &device)?;
        let window = Window {
            task: &task,
            engine: &engine,
            learner: &learner,
        };
        let mut rng = ChaCha8Rng::seed_from_u64(71);
        let end = task.library().clip_end(0)?;
        let mut initial = task.reset(&[123, 240, end - 1, 340], Mode::Train, &mut rng)?;
        initial.steps[1] = 499;
        let mut q = initial.qpos.flatten_all()?.to_vec1::<f32>()?;
        q[3 * 36 + 2] += 1.;
        initial.qpos = Tensor::from_vec(q, (4, 36), &device)?;
        let reset = task.reset(&[355, 955, 456, 555], Mode::Train, &mut rng)?;
        let mut other_rng = rng.clone();
        let expected = window.run_with_frames(initial.clone(), &reset, 5, &mut rng)?;
        let actual = window.run(initial, &reset, 5, &mut other_rng)?;
        assert_eq!(rng.random::<u64>(), other_rng.random::<u64>());
        assert_eq!(expected.frames, actual.frames);
        assert_eq!(expected.state.frames, actual.state.frames);
        assert_eq!(expected.state.steps, actual.state.steps);
        assert_eq!(expected.state.noise_keys, actual.state.noise_keys);
        assert_eq!(expected.loss.to_bits(), actual.loss.to_bits());
        let first_done = expected.batch.done.get(0)?.to_vec1::<u8>()?;
        assert_eq!(first_done[1..], [1, 1, 1]);
        assert_eq!(expected.frames[2], end);
        let b = &expected.batch;
        let a = &actual.batch;
        for (name, lhs, rhs) in [
            ("qpos", &expected.state.qpos, &actual.state.qpos),
            ("qvel", &expected.state.qvel, &actual.state.qvel),
            ("warm", &expected.state.warm, &actual.state.warm),
            (
                "state history",
                &expected.state.history,
                &actual.state.history,
            ),
            ("previous", &expected.state.previous, &actual.state.previous),
            ("friction", &expected.state.friction, &actual.state.friction),
            ("com", &expected.state.com, &actual.state.com),
            ("bias", &expected.state.bias, &actual.state.bias),
            ("history", &b.history, &a.history),
            ("goal", &b.goal, &a.goal),
            ("action", &b.action, &a.action),
            (
                "action gradient",
                &b.raw_loss_action_grad,
                &a.raw_loss_action_grad,
            ),
            ("critic pre", &b.critic_pre, &a.critic_pre),
            ("critic post", &b.critic_post, &a.critic_post),
            ("reward", &b.reward, &a.reward),
            ("terminal", &b.terminal, &a.terminal),
            ("done", &b.done, &a.done),
            ("next value", &b.next_value, &a.next_value),
        ] {
            ensure!(
                lhs.eq(rhs)?.min_all()?.to_scalar::<u8>()? != 0,
                "{name} differs"
            );
        }
        Ok(())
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
