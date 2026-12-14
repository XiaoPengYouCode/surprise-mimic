//! Each control step records the simulator tape. Reverse traversal combines its
//! explicit adjoint with Burn gradients for reward, feedback and PD control.
use crate::{Error, Result, SimEngine, SimTape};
use burn::tensor::{Bool, Device, FloatDType, Gradients, Tensor, TensorData};
use nabla_engine::{Domain, Kinematics, State as Physics};
use nabla_mimic::{Mode, State, TrackingTask};
use nabla_po::{Learner, WindowBatch, clip_cotangents_grouped};
use nabla_random::{Key, Keys};
use std::time::Instant;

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

pub fn flags(mask: &Tensor<1, Bool>) -> Result<Vec<bool>> {
    Ok(mask
        .clone()
        .try_into_data_as::<bool>()?
        .try_into_vec::<bool>()?)
}

fn splice(done: &Tensor<1, Bool>, reset: &State, mut next: State) -> Result<State> {
    let ended = flags(done)?;
    if !ended.iter().any(|v| *v) {
        return Ok(next);
    }
    for (i, _) in ended.into_iter().enumerate().filter(|(_, done)| *done) {
        next.frames[i] = reset.frames[i];
        next.steps[i] = reset.steps[i];
    }
    next.noise_keys = next.noise_keys.replace(done.clone(), &reset.noise_keys);
    let rows = done.clone().unsqueeze_dim::<2>(1);
    let choose = |no: Tensor<2>, yes: &Tensor<2>| no.mask_where(rows.clone(), yes.clone());
    next.qpos = choose(next.qpos, &reset.qpos);
    next.qvel = choose(next.qvel, &reset.qvel);
    next.warm = choose(next.warm, &reset.warm);
    next.previous = choose(next.previous, &reset.previous);
    next.com = choose(next.com, &reset.com);
    next.bias = choose(next.bias, &reset.bias);
    next.friction = next
        .friction
        .mask_where(done.clone(), reset.friction.clone());
    next.history = next
        .history
        .mask_where(rows.clone().unsqueeze_dim(2), reset.history.clone());
    if let (Some(n_bc), Some(r_bc)) = (next.base_ctrl.take(), &reset.base_ctrl) {
        next.base_ctrl = Some(choose(n_bc, r_bc));
    }
    if let (Some(n_bh), Some(r_bh)) = (next.base_hidden.take(), &reset.base_hidden) {
        next.base_hidden = Some(choose(n_bh, r_bh));
    }
    if let (Some(n_ba), Some(r_ba)) = (next.base_last_action.take(), &reset.base_last_action) {
        next.base_last_action = Some(choose(n_ba, r_ba));
    }
    Ok(next)
}

fn leaf<const D: usize>(t: &Tensor<D>) -> Tensor<D> {
    t.clone().inner().autodiff().require_grad()
}

fn gradient<const D: usize>(t: &Tensor<D>, g: &Gradients) -> Tensor<D> {
    t.grad(g).unwrap_or_else(|| t.zeros_like().inner())
}

fn dot<const D: usize>(lhs: Tensor<D>, rhs: Tensor<D>) -> Tensor<1> {
    (lhs * rhs).sum()
}

struct Cotangent {
    qpos: Tensor<2>,
    qvel: Tensor<2>,
    history: Tensor<3>,
    previous: Tensor<2>,
}

impl Cotangent {
    fn leaves(s: &State) -> State {
        State {
            qpos: leaf(&s.qpos),
            qvel: leaf(&s.qvel),
            history: leaf(&s.history),
            previous: leaf(&s.previous),
            ..s.clone()
        }
    }

    fn contribute(&self, s: &State, done: Tensor<1, Bool>) -> Tensor<1> {
        let rows = done.unsqueeze_dim::<2>(1);
        dot(
            s.qpos.clone(),
            self.qpos.clone().mask_fill(rows.clone(), 0.),
        ) + dot(
            s.qvel.clone(),
            self.qvel.clone().mask_fill(rows.clone(), 0.),
        ) + dot(
            s.previous.clone(),
            self.previous.clone().mask_fill(rows.clone(), 0.),
        ) + dot(
            s.history.clone(),
            self.history.clone().mask_fill(rows.unsqueeze_dim(2), 0.),
        )
    }
}

struct Step {
    state: State,
    reached: Physics,
    tape: SimTape,
    actual: Tensor<2>,
    latent: Tensor<2>,
    discount: Tensor<1>,
    term: Tensor<1, Bool>,
    done: Tensor<1, Bool>,
    key: Key,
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
    pub engine: &'a SimEngine,
    pub task: &'a TrackingTask,
    pub learner: &'a Learner,
}

pub(crate) fn noise(shape: [usize; 2], d: &Device, key: Key) -> Result<Tensor<2>> {
    Ok(Keys::root(key.child(7), d)
        .normal(shape[0] * shape[1])?
        .reshape(shape)
        * 0.1)
}

fn sanitize(t: Tensor<1>) -> Tensor<1> {
    let invalid = t.clone().is_finite().bool_not();
    t.mask_fill(invalid, 0.)
}

pub(crate) struct TrackingStep {
    pub state: State,
    pub reward: Tensor<1>,
    pub terminal: Tensor<1, Bool>,
    pub truncated: Tensor<1, Bool>,
}

/// Finish a forward simulator step for either a Burn environment or a taped rollout.
pub(crate) fn tracking_step(
    task: &TrackingTask,
    state: &State,
    action: &Tensor<2>,
    reached: &Physics,
) -> Result<TrackingStep> {
    let next = task.advance(
        state,
        action,
        (
            reached.qpos.clone(),
            reached.qvel.clone(),
            reached.warm.clone(),
        ),
        Mode::Train,
    )?;
    let reward = sanitize(task.reward(state, &next, action)?.total()? + task.penalty(&next)?);
    let (terminal, truncated) = task.ends(&next)?;
    let max_steps = task.max_episode_steps();
    let timeout = Tensor::from_data(
        TensorData::new(
            next.steps.iter().map(|s| *s >= max_steps).collect(),
            [next.steps.len()],
        ),
        &next.qpos.device(),
    );
    Ok(TrackingStep {
        state: next,
        reward,
        terminal,
        truncated: truncated.bool_or(timeout),
    })
}

impl Window<'_> {
    pub fn run(
        &self,
        mut state: State,
        reset: &State,
        horizon: usize,
        window_key: Key,
    ) -> Result<Rollout> {
        if horizon == 0 {
            return Err(Error::Invalid("empty rollout window".into()));
        }
        let n = state.frames.len();
        let d = state.qpos.device();
        let storage = if d.supports_dtype(FloatDType::BF16) {
            FloatDType::BF16
        } else {
            FloatDType::F32
        };
        let mut discount = Tensor::ones([n], &d);
        let mut returns = discount.zeros_like();
        let mut tape = Vec::with_capacity(horizon);
        let mut frames = Vec::with_capacity(horizon * n);
        let mut history = Vec::with_capacity(horizon);
        let mut goal = Vec::with_capacity(horizon);
        let mut actions = Vec::with_capacity(horizon);
        let mut critic_pre = Vec::with_capacity(horizon);
        let mut critic_post = Vec::with_capacity(horizon);
        let mut rewards = Vec::with_capacity(horizon);
        let mut terminals = Vec::with_capacity(horizon);
        let mut dones = Vec::with_capacity(horizon);
        let mut next_values = Vec::with_capacity(horizon);
        let timer = Instant::now();
        let static_goal_dim = self.learner.spec().static_goal_dim();
        for t in 0..horizon {
            let key = window_key.child(u32::try_from(t)?);
            let obs = self.task.observe(&state, Mode::Train, key)?;
            let latent = self
                .learner
                .encode(&obs.goal.clone().narrow(1, 0, static_goal_dim))?
                .inner();
            let action = self
                .learner
                .decode(
                    &latent,
                    &obs.history,
                    &obs.goal.clone().narrow(1, static_goal_dim, 6),
                )?
                .inner();
            let actual = action.clone() + noise(action.dims(), &d, key)?;
            let ctrl = self.task.control(&state, &actual)?;
            let (reached, physics_tape) =
                self.engine.step(&physics(&state), &ctrl, &domain(&state))?;
            let TrackingStep {
                state: next,
                reward,
                terminal: term,
                truncated,
            } = tracking_step(self.task, &state, &actual, &reached)?;
            let done = term.clone().bool_or(truncated);
            let post = self.task.critic_obs(&next)?;
            let value = sanitize(self.learner.value(&post)?.inner());
            let bootstrap = done.clone().bool_and(term.clone().bool_not());
            let boot = (value.clone() * 0.99).mask_fill(bootstrap.bool_not(), 0.);
            returns = returns + discount.clone() * (reward.clone() + boot);
            frames.extend_from_slice(&next.frames);
            history.push(obs.history.cast(storage));
            goal.push(obs.goal.cast(storage));
            actions.push(action);
            critic_pre.push(obs.critic);
            critic_post.push(post);
            rewards.push(reward);
            terminals.push(term.clone());
            dones.push(done.clone());
            next_values.push(value);
            let new_discount = (discount.clone() * 0.99).mask_fill(done.clone(), 1.);
            let next = splice(&done, reset, next)?;
            let next = if t + 1 < horizon {
                self.task.apply_interval_events(next, &done, key)?
            } else {
                next
            };
            tape.push(Step {
                state,
                reached,
                tape: physics_tape,
                actual,
                latent,
                discount,
                term,
                done,
                key,
            });
            state = next;
            discount = new_discount;
        }
        let value = sanitize(self.learner.value(&self.task.critic_obs(&state)?)?.inner());
        let loss = (returns + discount * value)
            .mean()
            .neg()
            .into_scalar::<f32>();
        let forward_s = timer.elapsed().as_secs_f64();
        let timer = Instant::now();
        let mut raw = Vec::with_capacity(horizon);
        let mut carry = None;
        for (t, row) in tape.into_iter().enumerate().rev() {
            let (prev, ga) = self.backward(row, carry.as_ref(), t)?;
            carry = prev;
            raw.push(ga);
        }
        raw.reverse();
        let batch = WindowBatch {
            history: Tensor::stack(history, 0),
            goal: Tensor::stack(goal, 0),
            action: Tensor::stack(actions, 0),
            raw_loss_action_grad: Tensor::stack(raw, 0),
            critic_pre: Tensor::stack(critic_pre, 0),
            critic_post: Tensor::stack(critic_post, 0),
            reward: Tensor::stack(rewards, 0),
            terminal: Tensor::stack(terminals, 0),
            done: Tensor::stack(dones, 0),
            next_value: Tensor::stack(next_values, 0),
        };
        d.sync()?;
        Ok(Rollout {
            loss,
            forward_s,
            backward_s: timer.elapsed().as_secs_f64(),
            state,
            batch,
            frames,
        })
    }

    fn backward(
        &self,
        row: Step,
        carry: Option<&Cotangent>,
        t: usize,
    ) -> Result<(Option<Cotangent>, Tensor<2>)> {
        let s = Cotangent::leaves(&row.state);
        let a = leaf(&row.actual);
        let q = leaf(&row.reached.qpos);
        let v = leaf(&row.reached.qvel);
        let next = self.task.advance(
            &s,
            &a,
            (q.clone(), v.clone(), row.reached.warm.clone()),
            Mode::Train,
        )?;
        let domain = domain(&row.state);
        let k = self.engine.kinematics(&row.reached, &domain)?;
        let pos = leaf(&k.xpos);
        let rot = leaf(&k.xquat);
        let vel = leaf(&k.cvel);
        let com = leaf(&k.subtree_com);
        let bodies = self
            .task
            .tracked_bodies(pos.clone(), rot.clone(), vel.clone(), com.clone());
        let mut target = sanitize(
            self.task
                .reward_from_bodies(&s, &next, &a, bodies)?
                .total()?
                + self.task.penalty(&next)?,
        );
        let max_steps = self.task.max_episode_steps();
        let timeout = next.steps.iter().any(|age| *age >= max_steps);
        let clip_end = next.frames.iter().try_fold(false, |end, &f| {
            Ok::<_, Error>(end || f == self.task.library().clip_end(f)?)
        })?;
        let last = carry.is_none();
        if last || timeout || clip_end {
            let skip = if last {
                row.term.clone()
            } else {
                row.term.clone().bool_or(row.done.clone().bool_not())
            };
            let value = sanitize(self.learner.value(&self.task.critic_obs(&next)?)?);
            target = target + (value * 0.99).mask_fill(skip, 0.);
        }
        let mut objective = (row.discount * target).mean().neg();
        if let Some(carry) = carry {
            objective = objective + carry.contribute(&next, row.done);
        }
        let direct = objective.backward();
        let (body_q, body_v) = self.engine.kinematics_vjp(
            &row.reached,
            &domain,
            &Kinematics {
                qpos: k.qpos.zeros_like(),
                xpos: gradient(&pos, &direct),
                xquat: gradient(&rot, &direct),
                cvel: gradient(&vel, &direct),
                subtree_com: gradient(&com, &direct),
            },
        )?;
        let (dq, dv, du) = self.engine.vjp(
            &row.tape,
            &domain,
            &(gradient(&q, &direct) + body_q),
            &(gradient(&v, &direct) + body_v),
        )?;
        let control = dot(self.task.control(&s, &a)?, du.inner()).backward();
        let ga = gradient(&a, &direct) + gradient(&a, &control);
        if t == 0 {
            // The window objective needs the first action gradient, but no initial-state gradient.
            return Ok((None, ga));
        }
        let orient = self.task.actor_orientation(&s, Mode::Train, row.key)?;
        let history = s
            .history
            .clone()
            .reshape([s.frames.len(), self.learner.spec().history_dim]);
        let policy = self.learner.decode(&row.latent, &history, &orient)?;
        let feedback = dot(
            policy,
            clip_cotangents_grouped(&ga, self.learner.action_layout())?.inner(),
        )
        .backward();
        fn sum<const D: usize>(
            x: &Tensor<D>,
            a: &Gradients,
            b: &Gradients,
            c: &Gradients,
        ) -> Tensor<D> {
            gradient(x, a) + gradient(x, b) + gradient(x, c)
        }
        Ok((
            Some(Cotangent {
                qpos: sum(&s.qpos, &direct, &control, &feedback) + dq,
                qvel: sum(&s.qvel, &direct, &control, &feedback) + dv,
                history: sum(&s.history, &direct, &control, &feedback),
                previous: sum(&s.previous, &direct, &control, &feedback),
            }),
            ga,
        ))
    }
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;
    use crate::runtime;
    use std::path::Path;

    // Independent objective using untaped dynamics and a perturbation of the first action.
    fn perturbed_loss(
        window: &Window<'_>,
        mut state: State,
        reset: &State,
        perturbation: Tensor<2>,
        horizon: usize,
    ) -> Result<f64> {
        let window_key = Key::seed(19);
        let mut cost = 0.;
        let mut discount = 1.;
        for t in 0..horizon {
            let key = window_key.child(u32::try_from(t)?);
            let obs = window.task.observe(&state, Mode::Train, key)?;
            let policy = window.learner.act(&obs.history, &obs.goal)?;
            let mut a = policy.clone() + noise(policy.dims(), &policy.device(), key)?;
            if t == 0 {
                a = a + perturbation.clone();
            }
            let p = window.engine.forward(
                &physics(&state),
                &window.task.control(&state, &a)?,
                &domain(&state),
            )?;
            let next = window
                .task
                .advance(&state, &a, (p.qpos, p.qvel, p.warm), Mode::Train)?;
            let reward =
                window.task.reward(&state, &next, &a)?.total()? + window.task.penalty(&next)?;
            cost -= discount * f64::from(reward.into_scalar::<f32>());
            discount *= 0.99;
            let (term, trunc) = window.task.ends(&next)?;
            let term = flags(&term)?[0];
            let trunc = flags(&trunc)?[0] || next.steps[0] >= 500;
            if trunc && !term {
                cost -= discount
                    * f64::from(
                        window
                            .learner
                            .value(&window.task.critic_obs(&next)?)?
                            .into_scalar::<f32>(),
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
                    window
                        .learner
                        .value(&window.task.critic_obs(&state)?)?
                        .into_scalar::<f32>(),
                ))
    }

    #[test]
    #[ignore = "requires the 40 G1 LAFAN1 clips and an Apple Metal GPU"]
    fn rollout_directional_derivative() -> Result<()> {
        let (d, engine, task) = runtime(
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data"),
            crate::RobotConfig::default(),
        )?;
        let learner = Learner::with_spec(0, crate::policy_spec_for_task(&task), &d)?
            .with_action_layout(crate::action_layout_for_task(&task)?)?;
        let window = Window {
            engine: &engine,
            task: &task,
            learner: &learner,
        };
        let key = Key::seed(7);
        let mut state = task.reset(&[123], Mode::Eval, key)?;
        let nq = task.model().qpos();
        let mut q = state.qpos.try_into_data()?.try_into_vec::<f32>()?;
        q[2] += 0.12;
        state.qpos = Tensor::from_data(TensorData::new(q, [1, nq]), &d);
        let reset = task.reset(&[250], Mode::Eval, key)?;
        for (age, horizon) in [(0, 1), (0, 3), (499, 3)] {
            state.steps[0] = age;
            let rollout = window.run(state.clone(), &reset, horizon, Key::seed(19))?;
            let gradient: Tensor<2> = rollout
                .batch
                .raw_loss_action_grad
                .narrow(0, 0, 1)
                .squeeze_dim(0);
            let analytic = gradient.clone().square().sum().sqrt().into_scalar::<f32>();
            if !analytic.is_finite() || analytic <= 1e-6 {
                return Err(Error::Invalid(format!("invalid gradient {analytic}")));
            }
            let epsilon = 0.005;
            let delta = gradient * (epsilon / f64::from(analytic));
            let plus = perturbed_loss(&window, state.clone(), &reset, delta.clone(), horizon)?;
            let minus = perturbed_loss(&window, state.clone(), &reset, -delta, horizon)?;
            let numerical = (plus - minus) / (2. * epsilon);
            assert!(
                (f64::from(analytic) - numerical).abs() < f64::from(analytic) * 0.05 + 1e-4,
                "age {age}, horizon {horizon}, analytic {analytic}, finite difference {numerical}"
            );
        }
        Ok(())
    }
}
