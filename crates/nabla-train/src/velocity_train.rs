//! Differentiable BPTT training and deterministic evaluation for
//! zero-mocap [`nabla_env::TaskFamily::VelocityLocomotion`] and
//! [`nabla_env::TaskFamily::ManagerBased`] tasks (`VelocityTask` +
//! `PolicyArch::FeedForward` / `PolicyArch::Recurrent`).

use crate::checkpoint::put_json;
use crate::registry::ResolvedTask;
use crate::rollout::{flags, noise};
use crate::training::{Dimensions, Schedule};
use crate::{Error, Result, RobotConfig, SimEngine, SimTape};
use burn::tensor::{Bool, Device, FloatDType, Gradients, Tensor, TensorData};
use nabla_engine::{Domain, PhysicsDr, State as Physics};
use nabla_env::{CommandTerm, GeneratedTerrain, TaskFamily, TerrainCfg};
use nabla_mimic::{
    ActionManager, ActionState, ContactReading, CurriculumManager, EpisodeTerrainStats, ImuReading,
    MetricsManager, Mode, ObsHistory, PhysicsDrBatch, SensorManager, SensorReadings, SensorState,
    StepMetricSample, TerrainSampler, VelocityState, VelocityTask,
};
use nabla_po::{
    ActionKind, FeedForwardBatch, Learner, PolicyArch, RecurrentBatch, UPDATES,
    clip_cotangents_grouped,
};
use nabla_random::{Key, Keys};
use serde_json::json;
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;
use std::time::Instant;

fn v_physics(s: &VelocityState) -> Physics {
    Physics {
        qpos: s.qpos.clone(),
        qvel: s.qvel.clone(),
        warm: s.warm.clone(),
    }
}

fn v_domain(s: &VelocityState) -> Domain {
    Domain {
        friction: s.friction.clone(),
        com: s.com.clone(),
    }
}

fn sanitize(t: Tensor<1>) -> Tensor<1> {
    let invalid = t.clone().is_finite().bool_not();
    t.mask_fill(invalid, 0.0)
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

fn splice_velocity(
    done: &Tensor<1, Bool>,
    reset: &VelocityState,
    mut next: VelocityState,
) -> Result<VelocityState> {
    let ended = flags(done)?;
    if !ended.iter().any(|v| *v) {
        return Ok(next);
    }
    for (i, _) in ended.into_iter().enumerate().filter(|(_, done)| *done) {
        next.steps[i] = reset.steps[i];
    }
    next.noise_keys = next.noise_keys.replace(done.clone(), &reset.noise_keys);
    let rows = done.clone().unsqueeze_dim::<2>(1);
    let choose = |no: Tensor<2>, yes: &Tensor<2>| no.mask_where(rows.clone(), yes.clone());
    next.qpos = choose(next.qpos, &reset.qpos);
    next.qvel = choose(next.qvel, &reset.qvel);
    next.warm = choose(next.warm, &reset.warm);
    next.previous = choose(next.previous, &reset.previous);
    next.commands = choose(next.commands, &reset.commands);
    next.jump_state = choose(next.jump_state, &reset.jump_state);
    next.com = choose(next.com, &reset.com);
    next.bias = choose(next.bias, &reset.bias);
    next.friction = next
        .friction
        .mask_where(done.clone(), reset.friction.clone());
    Ok(next)
}

struct VelocityCotangent {
    qpos: Tensor<2>,
    qvel: Tensor<2>,
    previous: Tensor<2>,
    hidden: Option<Tensor<2>>,
    action_last_filtered: Tensor<2>,
    action_delay_buffer: Vec<Tensor<2>>,
}

impl VelocityCotangent {
    fn leaves(s: &VelocityState) -> VelocityState {
        VelocityState {
            qpos: leaf(&s.qpos),
            qvel: leaf(&s.qvel),
            previous: leaf(&s.previous),
            ..s.clone()
        }
    }

    fn contribute(&self, s: &VelocityState, done: Tensor<1, Bool>) -> Tensor<1> {
        let rows = done.unsqueeze_dim::<2>(1);
        dot(
            s.qpos.clone(),
            self.qpos.clone().mask_fill(rows.clone(), 0.0),
        ) + dot(
            s.qvel.clone(),
            self.qvel.clone().mask_fill(rows.clone(), 0.0),
        ) + dot(
            s.previous.clone(),
            self.previous.clone().mask_fill(rows, 0.0),
        )
    }
}

fn family_label(family: TaskFamily) -> &'static str {
    match family {
        TaskFamily::VelocityLocomotion => "velocity_locomotion",
        TaskFamily::ManagerBased => "manager_based",
        _ => "motion_tracking",
    }
}

fn policy_arch_label(arch: PolicyArch) -> &'static str {
    match arch {
        PolicyArch::FeedForward => "feed_forward",
        PolicyArch::Recurrent => "recurrent",
        _ => "mimic_dual_stream",
    }
}

fn stack_obs_step(history: &ObsHistory, frame: Tensor<2>) -> (Option<Tensor<2>>, Tensor<2>) {
    if history.history_len() <= 1 {
        (None, frame)
    } else {
        let prefix = Tensor::cat(history.frames()[1..].to_vec(), 1).inner();
        let stacked = Tensor::cat(vec![prefix.clone(), frame], 1);
        (Some(prefix), stacked)
    }
}

fn append_prefix(prefix: Option<&Tensor<2>>, frame: Tensor<2>) -> Tensor<2> {
    match prefix {
        Some(p) => Tensor::cat(vec![p.clone(), frame], 1),
        None => frame,
    }
}

fn detach_sensor_readings(readings: &SensorReadings) -> SensorReadings {
    SensorReadings {
        contact: readings.contact.as_ref().map(|c| ContactReading {
            forces: c.forces.clone().inner(),
            in_contact: c.in_contact.clone().inner(),
            air_time: c.air_time.clone().inner(),
            contact_time: c.contact_time.clone().inner(),
        }),
        imu: readings.imu.as_ref().map(|imu| ImuReading {
            lin_acc: imu.lin_acc.clone().inner(),
            ang_vel: imu.ang_vel.clone().inner(),
            projected_gravity: imu.projected_gravity.clone().inner(),
        }),
        height_scan: readings.height_scan.as_ref().map(|h| h.clone().inner()),
    }
}

fn init_hidden_opt(learner: &Learner, batch: usize, device: &Device) -> Result<Option<Tensor<2>>> {
    if learner.spec().arch() == PolicyArch::Recurrent {
        Ok(Some(learner.init_hidden(batch, device)?))
    } else {
        Ok(None)
    }
}

fn mask_done_hidden(hidden: Option<Tensor<2>>, done: &Tensor<1, Bool>) -> Option<Tensor<2>> {
    hidden.map(|h| {
        let mask = done.clone().unsqueeze_dim::<2>(1).expand(h.dims());
        h.mask_fill(mask, 0.0)
    })
}

fn eval_act_step(
    learner: &Learner,
    obs: &Tensor<2>,
    hidden: &mut Option<Tensor<2>>,
) -> Result<Tensor<2>> {
    match learner.spec().arch() {
        PolicyArch::FeedForward => Ok(learner.eval_act_obs(obs)?),
        PolicyArch::Recurrent => {
            let h = hidden
                .as_ref()
                .ok_or_else(|| Error::Invalid("missing recurrent hidden state".into()))?;
            let (action, next_h) = learner.eval_act_recurrent(obs, h)?;
            *hidden = Some(next_h);
            Ok(action)
        }
        arch => Err(Error::Invalid(format!(
            "unsupported policy architecture {arch:?} in velocity rollout"
        ))),
    }
}

fn compile_managers(
    task: &VelocityTask,
    device: &Device,
) -> Result<(ActionManager, SensorManager)> {
    let env_cfg = task.env_cfg();
    let actions = ActionManager::compile(&env_cfg.actions, task.model(), device)?;
    let terrain_sampler = task
        .generated_terrain()
        .map(|t| TerrainSampler::from_generated(t, device));
    let sensors = SensorManager::compile(
        &env_cfg.sensors,
        task.model(),
        terrain_sampler,
        env_cfg.sim.control_dt,
        device,
    )?;
    Ok((actions, sensors))
}

fn terrain_grid_dims(cfg: &TerrainCfg) -> (usize, usize) {
    match cfg {
        TerrainCfg::Generator(g) => (g.num_rows, g.num_cols),
        _ => (1, 1),
    }
}

fn place_worlds_on_curriculum(
    qpos: &mut Tensor<2>,
    terrain: &GeneratedTerrain,
    curriculum: &CurriculumManager,
    only_mask: Option<&[bool]>,
    device: &Device,
) -> Result<()> {
    let n_spawns = terrain.spawns.len();
    if n_spawns == 0 {
        return Ok(());
    }
    let [n, nq] = qpos.dims();
    if nq < 3 {
        return Ok(());
    }
    let mut vals = qpos.clone().try_into_data()?.try_into_vec::<f32>()?;
    for w in 0..n {
        if let Some(mask) = only_mask
            && !mask[w]
        {
            continue;
        }
        let tile_idx = curriculum.spawn_tile_index(w).min(n_spawns - 1);
        let old_sp = terrain.spawns[w % n_spawns];
        let new_sp = terrain.spawns[tile_idx];
        let base = w * nq;
        vals[base] += (new_sp[0] - old_sp[0]) as f32;
        vals[base + 1] += (new_sp[1] - old_sp[1]) as f32;
        vals[base + 2] += (new_sp[2] - old_sp[2]) as f32;
    }
    *qpos = Tensor::from_data(TensorData::new(vals, [n, nq]), device);
    Ok(())
}

fn sample_physics_dr(
    params: &nabla_env::PhysicsRandomizationParams,
    worlds: usize,
    dr_scale: f32,
    key: Key,
    device: &Device,
) -> Result<Option<PhysicsDr>> {
    if !params.is_active() {
        return Ok(None);
    }
    let keys = Keys::root(key, device).split(worlds)?;
    let batch = PhysicsDrBatch::sample(&keys, params, dr_scale, device)?;
    Ok(Some(PhysicsDr {
        params: batch.params,
    }))
}

fn splice_physics_dr(
    done: &Tensor<1, Bool>,
    reset: Option<&PhysicsDr>,
    current: Option<PhysicsDr>,
) -> Option<PhysicsDr> {
    match (current, reset) {
        (Some(curr), Some(res)) => {
            let rows = done.clone().unsqueeze_dim::<2>(1);
            Some(PhysicsDr {
                params: curr.params.mask_where(rows, res.params.clone()),
            })
        }
        _ => None,
    }
}

fn build_step_metric_sample(
    reward_terms: std::collections::BTreeMap<String, f64>,
    lin_vel_err: f64,
    ang_vel_err: f64,
    sensor_state: &SensorState,
    rel_z: &Tensor<1>,
    jump_active_frac: Option<f64>,
    action_rate_sq: f64,
) -> StepMetricSample {
    let (contact_force_mean, contact_frac, feet_air_time_mean) =
        if let Some(contact) = &sensor_state.readings.contact {
            (
                Some(f64::from(
                    contact.forces.clone().mean().into_scalar::<f32>(),
                )),
                Some(f64::from(
                    contact.in_contact.clone().mean().into_scalar::<f32>(),
                )),
                Some(f64::from(
                    contact.air_time.clone().mean().into_scalar::<f32>(),
                )),
            )
        } else {
            (None, None, None)
        };
    StepMetricSample {
        reward_terms,
        lin_vel_err: Some(lin_vel_err),
        ang_vel_err: Some(ang_vel_err),
        contact_force_mean,
        contact_frac,
        feet_air_time_mean,
        root_height_mean: Some(f64::from(rel_z.clone().mean().into_scalar::<f32>())),
        root_height_max: Some(f64::from(rel_z.clone().max().into_scalar::<f32>())),
        jump_active_frac,
        action_rate_sq: Some(action_rate_sq),
        ..Default::default()
    }
}

struct EpisodeTracker {
    spawn_xy: Vec<[f32; 2]>,
    commanded_dist: Vec<f32>,
}

impl EpisodeTracker {
    fn from_qpos(qpos: &Tensor<2>, nq: usize) -> Result<Self> {
        let [n, _] = qpos.dims();
        let vals = qpos.clone().try_into_data()?.try_into_vec::<f32>()?;
        let spawn_xy = (0..n).map(|w| [vals[w * nq], vals[w * nq + 1]]).collect();
        Ok(Self {
            spawn_xy,
            commanded_dist: vec![0.0; n],
        })
    }
}

struct VelocityStep {
    state: VelocityState,
    action_state: ActionState,
    sensor_readings: SensorReadings,
    next_sensor_readings: SensorReadings,
    policy_prefix: Option<Tensor<2>>,
    post_critic_prefix: Option<Tensor<2>>,
    hidden: Option<Tensor<2>>,
    reached: Physics,
    tape: SimTape,
    dr: Option<PhysicsDr>,
    actual: Tensor<2>,
    discount: Tensor<1>,
    term: Tensor<1, Bool>,
    done: Tensor<1, Bool>,
    key: Key,
}

enum RolloutBatch {
    FeedForward(Box<FeedForwardBatch>),
    Recurrent(Box<RecurrentBatch>),
}

impl RolloutBatch {
    fn reward(&self) -> &Tensor<2> {
        match self {
            Self::FeedForward(b) => &b.reward,
            Self::Recurrent(b) => &b.reward,
        }
    }
}

struct VelocityRollout {
    loss: f32,
    forward_s: f64,
    backward_s: f64,
    state: VelocityState,
    action_state: ActionState,
    sensor_state: SensorState,
    policy_history: ObsHistory,
    critic_history: ObsHistory,
    hidden: Option<Tensor<2>>,
    physics_dr: Option<PhysicsDr>,
    batch: RolloutBatch,
    mean_lin_err: f32,
    done_frac: f32,
}

struct VelocityWindow<'a> {
    engine: &'a SimEngine,
    task: &'a VelocityTask,
    learner: &'a Learner,
    actions: &'a ActionManager,
    sensors: &'a SensorManager,
    curriculum: &'a mut CurriculumManager,
    metrics: &'a mut MetricsManager,
    tracker: &'a mut EpisodeTracker,
}

impl VelocityWindow<'_> {
    #[allow(clippy::too_many_arguments)]
    fn run(
        &mut self,
        mut state: VelocityState,
        mut action_state: ActionState,
        mut sensor_state: SensorState,
        mut policy_history: ObsHistory,
        mut critic_history: ObsHistory,
        mut hidden: Option<Tensor<2>>,
        mut physics_dr: Option<PhysicsDr>,
        reset: &VelocityState,
        reset_action_state: &ActionState,
        reset_sensor_state: &SensorState,
        reset_policy_history: &ObsHistory,
        reset_critic_history: &ObsHistory,
        reset_dr: Option<&PhysicsDr>,
        horizon: usize,
        window_key: Key,
    ) -> Result<VelocityRollout> {
        if horizon == 0 {
            return Err(Error::Invalid("empty rollout window".into()));
        }
        let n = state.steps.len();
        let nq = self.task.model().qpos();
        let dt = self.task.env_cfg().sim.control_dt as f32;
        let d = state.qpos.device();
        let storage = if d.supports_dtype(FloatDType::BF16) {
            FloatDType::BF16
        } else {
            FloatDType::F32
        };
        let is_recurrent = self.learner.spec().arch() == PolicyArch::Recurrent;
        let initial_hidden = hidden.clone();
        let mut discount = Tensor::ones([n], &d);
        let mut returns = discount.zeros_like();
        let mut tape = Vec::with_capacity(horizon);
        let mut policy_obs_seq = Vec::with_capacity(horizon);
        let mut actions = Vec::with_capacity(horizon);
        let mut critic_pre = Vec::with_capacity(horizon);
        let mut critic_post = Vec::with_capacity(horizon);
        let mut rewards = Vec::with_capacity(horizon);
        let mut terminals = Vec::with_capacity(horizon);
        let mut dones = Vec::with_capacity(horizon);
        let mut next_values = Vec::with_capacity(horizon);
        let mut lin_err_sum = 0.0f32;
        let mut done_sum = 0.0f32;
        let timer = Instant::now();
        for t in 0..horizon {
            let key = window_key.child(u32::try_from(t)?);
            let pre_sensor_readings = detach_sensor_readings(&sensor_state.readings);
            let obs = self.task.observe_with_sensors(
                &state,
                Some(&sensor_state.readings),
                Mode::Train,
                key,
            )?;
            let (policy_prefix, stacked_policy) =
                stack_obs_step(&policy_history, obs.policy.clone());
            let (_, stacked_critic_pre) = stack_obs_step(&critic_history, obs.critic.clone());
            let next_policy_history = policy_history.push(obs.policy);
            let next_critic_history = critic_history.push(obs.critic);
            let prev_hidden = hidden.clone();
            let (action, next_hidden) = if is_recurrent {
                let h = hidden
                    .as_ref()
                    .ok_or_else(|| Error::Invalid("missing recurrent hidden state".into()))?;
                let (act, next_h) = self.learner.act_recurrent(&stacked_policy, h)?;
                (act.inner(), Some(next_h.inner()))
            } else {
                (self.learner.act_obs(&stacked_policy)?.inner(), None)
            };
            let actual = action.clone() + noise(action.dims(), &d, key)?;
            let prev_action_state = action_state.clone();
            let (ctrl, next_action_state) = self.actions.process(&action_state, &actual)?;
            let step_dr = physics_dr.clone();
            let (step_res, physics_tape) = self.engine.step_with_dr(
                &v_physics(&state),
                &ctrl,
                &v_domain(&state),
                step_dr.as_ref(),
            )?;
            let reached = step_res.state;
            let next = self.task.advance(
                &state,
                &actual,
                (
                    reached.qpos.clone(),
                    reached.qvel.clone(),
                    reached.warm.clone(),
                ),
            )?;
            let next_sensor_state = self.sensors.update(
                &sensor_state,
                &reached.qpos,
                &reached.qvel,
                Some(&step_res.contact_forces),
                Mode::Train,
                key,
            )?;
            let post_sensor_readings = detach_sensor_readings(&next_sensor_state.readings);
            let (raw_reward, reward_terms) = self.task.reward_with_curriculum_and_sensors(
                &state,
                &next,
                &actual,
                Some(self.curriculum),
                Some(&next_sensor_state.readings),
            )?;
            let reward = sanitize(raw_reward);
            let (term, trunc) = self
                .task
                .ends_with_sensors(&next, Some(&next_sensor_state.readings))?;
            let done = term.clone().bool_or(trunc);
            let (v_xy, wz) = self.task.base_velocity_2d(&next);
            let cmd_xy = next.commands.clone().slice_dim(1, 0..2);
            let cmd_wz = next.commands.clone().slice_dim(1, 2..3).squeeze_dim::<1>(1);
            let lin_err = (v_xy - cmd_xy)
                .square()
                .sum_dim(1)
                .sqrt()
                .mean()
                .into_scalar::<f32>();
            let ang_err = (wz - cmd_wz).abs().mean().into_scalar::<f32>();
            lin_err_sum += lin_err;
            done_sum += done.clone().float().mean().into_scalar::<f32>();

            let rel_z = self.task.root_height_above_ground(&next);
            let jump_active_frac = if self.task.has_jump() {
                Some(f64::from(
                    next.jump_state
                        .clone()
                        .slice_dim(1, 0..1)
                        .mean()
                        .into_scalar::<f32>(),
                ))
            } else {
                None
            };
            let action_rate_sq = f64::from(
                (actual.clone() - state.previous.clone())
                    .square()
                    .mean()
                    .into_scalar::<f32>(),
            );
            self.metrics.record(&build_step_metric_sample(
                reward_terms,
                f64::from(lin_err),
                f64::from(ang_err),
                &next_sensor_state,
                &rel_z,
                jump_active_frac,
                action_rate_sq,
            ));

            let cmd_vals = state
                .commands
                .clone()
                .try_into_data()?
                .try_into_vec::<f32>()?;
            for (w, dist) in self.tracker.commanded_dist.iter_mut().enumerate() {
                *dist += cmd_vals[w * 3].hypot(cmd_vals[w * 3 + 1]) * dt;
            }
            let done_flags = flags(&done)?;
            let any_done = done_flags.iter().any(|&v| v);
            if any_done {
                let term_flags = flags(&term)?;
                let next_q = next.qpos.clone().try_into_data()?.try_into_vec::<f32>()?;
                let mut completed = Vec::new();
                for w in 0..n {
                    if done_flags[w] {
                        let dx = next_q[w * nq] - self.tracker.spawn_xy[w][0];
                        let dy = next_q[w * nq + 1] - self.tracker.spawn_xy[w][1];
                        completed.push((
                            w,
                            EpisodeTerrainStats {
                                distance_traveled: dx.hypot(dy),
                                commanded_distance: self.tracker.commanded_dist[w],
                                fell: term_flags[w],
                            },
                        ));
                    }
                }
                if !completed.is_empty() {
                    self.curriculum.on_episode_end(&completed);
                }
            }

            let post_frame = self
                .task
                .critic_obs_with_sensors(&next, Some(&next_sensor_state.readings))?;
            let (post_critic_prefix, post) = stack_obs_step(&next_critic_history, post_frame);
            let value = sanitize(self.learner.value(&post)?.inner());
            let bootstrap = done.clone().bool_and(term.clone().bool_not());
            let boot = (value.clone() * 0.99).mask_fill(bootstrap.bool_not(), 0.0);
            returns = returns + discount.clone() * (reward.clone() + boot);
            policy_obs_seq.push(stacked_policy.cast(storage));
            actions.push(action);
            critic_pre.push(stacked_critic_pre);
            critic_post.push(post);
            rewards.push(reward);
            terminals.push(term.clone());
            dones.push(done.clone());
            next_values.push(value);
            let new_discount = (discount.clone() * 0.99).mask_fill(done.clone(), 1.0);
            let mut next = splice_velocity(&done, reset, next)?;
            action_state = self
                .actions
                .splice(&done, reset_action_state, next_action_state)?;
            sensor_state = self
                .sensors
                .splice(&done, reset_sensor_state, next_sensor_state)?;
            physics_dr = splice_physics_dr(&done, reset_dr, physics_dr);
            policy_history = next_policy_history.splice(&done, reset_policy_history);
            critic_history = next_critic_history.splice(&done, reset_critic_history);
            hidden = mask_done_hidden(next_hidden, &done);
            if any_done {
                if let Some(terrain) = self.task.generated_terrain() {
                    place_worlds_on_curriculum(
                        &mut next.qpos,
                        terrain,
                        self.curriculum,
                        Some(&done_flags),
                        &d,
                    )?;
                }
                let reset_q = next.qpos.clone().try_into_data()?.try_into_vec::<f32>()?;
                for w in 0..n {
                    if done_flags[w] {
                        self.tracker.spawn_xy[w] = [reset_q[w * nq], reset_q[w * nq + 1]];
                        self.tracker.commanded_dist[w] = 0.0;
                    }
                }
            }
            let next = if t + 1 < horizon {
                let prev_cmds = next.commands.clone();
                let mut next = self.task.resample_commands(next, &done, key)?;
                let vel_scale = self.curriculum.command_vel_scale();
                if (vel_scale - 1.0).abs() > 1e-6 {
                    let changed = next.commands.clone().equal(prev_cmds).bool_not();
                    let scaled = next.commands.clone() * f64::from(vel_scale);
                    next.commands = next.commands.mask_where(changed, scaled);
                }
                self.task.apply_interval_events(next, &done, key)?
            } else {
                next
            };
            tape.push(VelocityStep {
                state,
                action_state: prev_action_state,
                sensor_readings: pre_sensor_readings,
                next_sensor_readings: post_sensor_readings,
                policy_prefix,
                post_critic_prefix,
                hidden: prev_hidden,
                reached,
                tape: physics_tape,
                dr: step_dr,
                actual,
                discount,
                term,
                done,
                key,
            });
            state = next;
            discount = new_discount;
        }
        let tail_frame = self
            .task
            .critic_obs_with_sensors(&state, Some(&sensor_state.readings))?;
        let (_, tail_obs) = stack_obs_step(&critic_history, tail_frame);
        let tail_value = sanitize(self.learner.value(&tail_obs)?.inner());
        let loss = (returns + discount * tail_value)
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
        let obs = Tensor::stack(policy_obs_seq, 0);
        let action = Tensor::stack(actions, 0);
        let raw_loss_action_grad = Tensor::stack(raw, 0);
        let critic_pre = Tensor::stack(critic_pre, 0);
        let critic_post = Tensor::stack(critic_post, 0);
        let reward = Tensor::stack(rewards, 0);
        let terminal = Tensor::stack(terminals, 0);
        let done = Tensor::stack(dones, 0);
        let next_value = Tensor::stack(next_values, 0);
        let batch = if is_recurrent {
            let initial_hidden = initial_hidden
                .ok_or_else(|| Error::Invalid("missing initial recurrent hidden state".into()))?;
            RolloutBatch::Recurrent(Box::new(RecurrentBatch {
                obs,
                initial_hidden,
                action,
                raw_loss_action_grad,
                critic_pre,
                critic_post,
                reward,
                terminal,
                done,
                next_value,
            }))
        } else {
            RolloutBatch::FeedForward(Box::new(FeedForwardBatch {
                obs,
                action,
                raw_loss_action_grad,
                critic_pre,
                critic_post,
                reward,
                terminal,
                done,
                next_value,
            }))
        };
        d.sync()?;
        Ok(VelocityRollout {
            loss,
            forward_s,
            backward_s: timer.elapsed().as_secs_f64(),
            state,
            action_state,
            sensor_state,
            policy_history,
            critic_history,
            hidden,
            physics_dr,
            batch,
            mean_lin_err: lin_err_sum / horizon as f32,
            done_frac: done_sum / horizon as f32,
        })
    }

    fn backward(
        &self,
        row: VelocityStep,
        carry: Option<&VelocityCotangent>,
        t: usize,
    ) -> Result<(Option<VelocityCotangent>, Tensor<2>)> {
        let s = VelocityCotangent::leaves(&row.state);
        let a = leaf(&row.actual);
        let q = leaf(&row.reached.qpos);
        let v = leaf(&row.reached.qvel);
        let next = self
            .task
            .advance(&s, &a, (q.clone(), v.clone(), row.reached.warm.clone()))?;
        let domain = v_domain(&row.state);
        let (raw_target, _) = self.task.reward_with_curriculum_and_sensors(
            &s,
            &next,
            &a,
            Some(self.curriculum),
            Some(&row.next_sensor_readings),
        )?;
        let mut target = sanitize(raw_target);
        let max_steps = self.task.max_episode_steps();
        let timeout = next.steps.iter().any(|&age| age >= max_steps);
        let last = carry.is_none();
        if last || timeout {
            let skip = if last {
                row.term.clone()
            } else {
                row.term.clone().bool_or(row.done.clone().bool_not())
            };
            let post_frame = self
                .task
                .critic_obs_with_sensors(&next, Some(&row.next_sensor_readings))?;
            let post_obs = append_prefix(row.post_critic_prefix.as_ref(), post_frame);
            let value = sanitize(self.learner.value(&post_obs)?);
            target = target + (value * 0.99).mask_fill(skip, 0.0);
        }
        let mut objective = (row.discount * target).mean().neg()
            + (a.clone().sum() + q.clone().sum() + v.clone().sum()) * 0.0;
        if let Some(carry) = carry {
            objective = objective + carry.contribute(&next, row.done.clone());
        }
        let direct = objective.backward();
        let (dq, dv, du) = self.engine.vjp_with_dr(
            &row.tape,
            &domain,
            row.dr.as_ref(),
            &gradient(&q, &direct),
            &gradient(&v, &direct),
        )?;
        let act_leaves = ActionState {
            last_filtered: leaf(&row.action_state.last_filtered),
            delay_buffer: row.action_state.delay_buffer.iter().map(leaf).collect(),
            world_delays: row.action_state.world_delays.clone(),
        };
        let (ctrl, next_act_state) = self.actions.process(&act_leaves, &a)?;
        let mut control_obj = dot(ctrl, du.inner())
            + (a.clone().sum() + act_leaves.last_filtered.clone().sum()) * 0.0;
        if let Some(carry) = carry {
            let rows = row.done.clone().unsqueeze_dim::<2>(1);
            control_obj = control_obj
                + dot(
                    next_act_state.last_filtered,
                    carry
                        .action_last_filtered
                        .clone()
                        .mask_fill(rows.clone(), 0.0),
                );
            for (buf_t, dbuf) in next_act_state
                .delay_buffer
                .into_iter()
                .zip(carry.action_delay_buffer.iter())
            {
                control_obj = control_obj + dot(buf_t, dbuf.clone().mask_fill(rows.clone(), 0.0));
            }
        }
        let control = control_obj.backward();
        let ga = gradient(&a, &direct) + gradient(&a, &control);
        if t == 0 {
            return Ok((None, ga));
        }
        let action_last_filtered = gradient(&act_leaves.last_filtered, &control);
        let action_delay_buffer = act_leaves
            .delay_buffer
            .iter()
            .map(|b| gradient(b, &control))
            .collect();
        let pol_frame = self.task.policy_obs_with_sensors(
            &s,
            Some(&row.sensor_readings),
            Mode::Train,
            row.key,
        )?;
        let stacked_policy = append_prefix(row.policy_prefix.as_ref(), pol_frame);
        let clipped_ga = clip_cotangents_grouped(&ga, self.learner.action_layout())?.inner();
        let (feedback, d_hidden) = if self.learner.spec().arch() == PolicyArch::Recurrent {
            let h_in = row.hidden.as_ref().ok_or_else(|| {
                Error::Invalid("missing recurrent hidden state in backward".into())
            })?;
            let h_leaf = leaf(h_in);
            let (policy, next_h) = self.learner.act_recurrent(&stacked_policy, &h_leaf)?;
            let mut feedback_obj =
                dot(policy, clipped_ga) + (s.qpos.clone().sum() + h_leaf.clone().sum()) * 0.0;
            if let Some(d_next_h) = carry.and_then(|c| c.hidden.as_ref()) {
                let rows = row.done.unsqueeze_dim::<2>(1).expand(d_next_h.dims());
                feedback_obj = feedback_obj + dot(next_h, d_next_h.clone().mask_fill(rows, 0.0));
            }
            let feedback = feedback_obj.backward();
            let d_h = gradient(&h_leaf, &feedback);
            (feedback, Some(d_h))
        } else {
            let policy = self.learner.act_obs(&stacked_policy)?;
            let feedback = (dot(policy, clipped_ga) + s.qpos.clone().sum() * 0.0).backward();
            (feedback, None)
        };
        fn sum<const D: usize>(
            x: &Tensor<D>,
            a: &Gradients,
            b: &Gradients,
            c: &Gradients,
        ) -> Tensor<D> {
            gradient(x, a) + gradient(x, b) + gradient(x, c)
        }
        Ok((
            Some(VelocityCotangent {
                qpos: sum(&s.qpos, &direct, &control, &feedback) + dq,
                qvel: sum(&s.qvel, &direct, &control, &feedback) + dv,
                previous: sum(&s.previous, &direct, &control, &feedback),
                hidden: d_hidden,
                action_last_filtered,
                action_delay_buffer,
            }),
            ga,
        ))
    }
}

/// Trains a zero-mocap `VelocityLocomotion` or `ManagerBased` policy on Metal via differentiable BPTT.
pub(crate) fn train_velocity(
    output_root: &Path,
    schedule: Schedule<'_>,
    resolved: ResolvedTask,
) -> Result<()> {
    let started = chrono::Local::now();
    if !(1..=16384).contains(&schedule.chunk_rows) {
        return Err(Error::Invalid("chunk rows must be 1..=16384".into()));
    }
    let default_dims = Dimensions {
        worlds: resolved.runner_cfg.worlds,
        horizon: resolved.runner_cfg.horizon,
        regression_rows: resolved.runner_cfg.regression_rows,
    };
    let dims = schedule.dimensions(default_dims)?;
    let (device, engine, task) = crate::velocity_runtime_with_env_cfg(
        schedule.robot,
        Some(resolved.env_cfg.clone()),
        false,
    )?;
    let policy_spec = resolved.runner_cfg.policy_spec(
        task.policy_dim(),
        task.critic_dim(),
        task.model().num_actions(),
    );
    let family = family_label(resolved.env_cfg.family);
    let policy_arch = policy_arch_label(policy_spec.arch());
    let policy_history_len = task.policy_history_len();
    let action_layout = crate::action_layout_for_model(task.model())?;
    let robot_meta = engine.robot_metadata();
    let mut learner = if let Some(path) = schedule.resume {
        Learner::load_for_robot(path, policy_spec, Some(&robot_meta), &device)?
    } else {
        let mut learner = Learner::with_spec(schedule.seed, policy_spec, &device)?
            .with_robot_metadata(robot_meta.clone());
        if let Some(policy) = schedule.init_policy {
            learner
                .load_policy(policy)
                .map_err(|source| Error::file("loading initial policy", policy, source))?;
        }
        learner
    };
    learner.set_action_layout(action_layout.clone())?;
    learner.set_lr_schedule(resolved.runner_cfg.lr_schedule)?;
    let seed = learner.seed();
    let start_update = usize::try_from(learner.iteration())?;
    let until = schedule.until_update.unwrap_or(resolved.runner_cfg.updates);
    if until <= start_update || until > UPDATES {
        return Err(Error::Invalid(format!(
            "last update must follow the checkpoint and be at most {UPDATES}"
        )));
    }

    let checkpoints = output_root.join("ckpt");
    fs::create_dir_all(&checkpoints)?;
    let out = checkpoints.join(started.format("%Y%m%d_%H%M%S").to_string());
    fs::create_dir(&out).map_err(|source| Error::file("creating training run", &out, source))?;
    eprintln!(
        "Training run: {} (task: {}, family: {}, policy_arch: {}, obs_normalization: {}, actor_hidden: {:?}, critic_hidden: {:?}, recurrent_hidden: {}, policy_history_len: {}, obs: policy={} critic={}, actions={}/{})",
        out.display(),
        resolved.task_id,
        family,
        policy_arch,
        policy_spec.obs_norm,
        policy_spec.actor_hidden,
        policy_spec.critic_hidden,
        policy_spec.recurrent_hidden,
        policy_history_len,
        policy_spec.history_dim,
        policy_spec.critic_dim,
        policy_spec.joints,
        task.model().num_actuators(),
    );
    let action_groups_json: Vec<_> = action_layout
        .groups()
        .iter()
        .map(|g| {
            let kind = match g.kind() {
                ActionKind::Position => "position",
                ActionKind::Velocity => "velocity",
                _ => "other",
            };
            json!({
                "kind": kind,
                "indices": g.indices(),
                "delta": g.delta(),
            })
        })
        .collect();
    fs::write(
        out.join("env_cfg.resolved.txt"),
        format!("{:#?}\n", resolved.env_cfg),
    )?;
    put_json(
        &out.join("run.json"),
        &json!({
            "seed": seed,
            "task_id": resolved.task_id,
            "family": family,
            "policy_arch": policy_arch,
            "obs_normalization": policy_spec.obs_norm,
            "actor_hidden": policy_spec.actor_hidden,
            "critic_hidden": policy_spec.critic_hidden,
            "recurrent_hidden": policy_spec.recurrent_hidden,
            "policy_history_len": policy_history_len,
            "robot_id": robot_meta.robot_id,
            "model_hash": robot_meta.model_hash,
            "layout_hash": robot_meta.layout_hash,
            "substeps": robot_meta.substeps,
            "joints": policy_spec.joints,
            "policy_obs_dim": policy_spec.history_dim,
            "critic_obs_dim": policy_spec.critic_dim,
            "nominal_z": task.nominal_z(),
            "training_physics": engine.backend_label(),
            "learner": "Burn",
            "updates": until,
            "worlds": dims.worlds,
            "horizon": dims.horizon,
            "regression_rows": dims.regression_rows,
            "chunk_rows": schedule.chunk_rows,
            "resume_at_update": start_update,
            "init_policy": schedule.init_policy,
            "lr_schedule": resolved.runner_cfg.lr_schedule,
            "action_groups": action_groups_json
        }),
    )?;

    let env_cfg = task.env_cfg();
    let (actions, sensors) = compile_managers(&task, &device)?;
    let (num_rows, num_cols) = terrain_grid_dims(&env_cfg.terrain);
    let mut curriculum =
        CurriculumManager::new(&env_cfg.curriculum, dims.worlds, num_rows, num_cols)?;
    let mut metrics = MetricsManager::new(&env_cfg.metrics)?;
    let physics_params = env_cfg.events.reset_params().physics;

    let kr = Key::seed(seed).child(0).child(0).child(1);
    let mut state = task.reset(dims.worlds, Mode::Train, kr.child(1))?;
    if let Some(terrain) = task.generated_terrain() {
        place_worlds_on_curriculum(&mut state.qpos, terrain, &curriculum, None, &device)?;
    }
    let init_vel_scale = curriculum.command_vel_scale();
    if (init_vel_scale - 1.0).abs() > 1e-6 {
        state.commands = state.commands * f64::from(init_vel_scale);
    }
    let max_steps = task.max_episode_steps();
    state.steps = kr
        .child(1)
        .randints(u32::try_from(dims.worlds)?, max_steps)
        .collect();
    let mut action_state = actions.reset(dims.worlds, kr.child(2))?;
    let mut sensor_state = sensors.reset(&state.qpos, &state.qvel, Mode::Train, kr.child(3))?;
    let init_obs = task.observe_with_sensors(
        &state,
        Some(&sensor_state.readings),
        Mode::Train,
        kr.child(5),
    )?;
    let mut policy_history = ObsHistory::reset(init_obs.policy, task.policy_history_len())?;
    let mut critic_history = ObsHistory::reset(init_obs.critic, task.critic_history_len())?;
    let mut hidden = init_hidden_opt(&learner, dims.worlds, &device)?;
    let mut physics_dr = sample_physics_dr(
        &physics_params,
        dims.worlds,
        curriculum.dr_scale(),
        kr.child(4),
        &device,
    )?;
    let mut tracker = EpisodeTracker::from_qpos(&state.qpos, task.model().qpos())?;
    let scale = task.action_scale();
    let mut log = File::create(out.join("training.jsonl"))?;
    let mut seconds = 0.0f64;

    for it in start_update..until {
        let start = Instant::now();
        let key = learner.actor_step_key();
        let mut reset = task.reset(dims.worlds, Mode::Train, key.child(0).child(1))?;
        let vel_scale = curriculum.command_vel_scale();
        if (vel_scale - 1.0).abs() > 1e-6 {
            reset.commands = reset.commands * f64::from(vel_scale);
        }
        let reset_action_state = actions.reset(dims.worlds, key.child(0).child(2))?;
        let reset_sensor_state =
            sensors.reset(&reset.qpos, &reset.qvel, Mode::Train, key.child(0).child(3))?;
        let reset_obs = task.observe_with_sensors(
            &reset,
            Some(&reset_sensor_state.readings),
            Mode::Train,
            key.child(0).child(5),
        )?;
        let reset_policy_history = ObsHistory::reset(reset_obs.policy, task.policy_history_len())?;
        let reset_critic_history = ObsHistory::reset(reset_obs.critic, task.critic_history_len())?;
        let reset_dr = sample_physics_dr(
            &physics_params,
            dims.worlds,
            curriculum.dr_scale(),
            key.child(0).child(4),
            &device,
        )?;
        let rollout = {
            let mut window = VelocityWindow {
                engine: &engine,
                task: &task,
                learner: &learner,
                actions: &actions,
                sensors: &sensors,
                curriculum: &mut curriculum,
                metrics: &mut metrics,
                tracker: &mut tracker,
            };
            window.run(
                state,
                action_state,
                sensor_state,
                policy_history,
                critic_history,
                hidden,
                physics_dr,
                &reset,
                &reset_action_state,
                &reset_sensor_state,
                &reset_policy_history,
                &reset_critic_history,
                reset_dr.as_ref(),
                dims.horizon,
                key.child(1),
            )?
        };
        let opt_start = Instant::now();
        let rewards = rollout.batch.reward().clone();
        let update = match rollout.batch {
            RolloutBatch::FeedForward(batch) => learner.update_feedforward(
                &batch,
                &scale,
                schedule.chunk_rows,
                dims.regression_rows,
            )?,
            RolloutBatch::Recurrent(batch) => learner.update_recurrent(
                &batch,
                &scale,
                schedule.chunk_rows,
                dims.regression_rows,
            )?,
        };
        device.sync()?;
        let optimizer_s = opt_start.elapsed().as_secs_f64();
        let reward = rewards.mean().into_scalar::<f32>();
        if [rollout.loss, update.actor_loss, update.critic_loss, reward]
            .iter()
            .any(|v| !v.is_finite())
        {
            return Err(Error::Invalid(format!(
                "non-finite training metric at update {it}"
            )));
        }
        let curr_snap = curriculum.on_update(it as u64, rollout.mean_lin_err);
        metrics.record(&StepMetricSample {
            curriculum: Some(curr_snap),
            ..Default::default()
        });
        let drained_metrics = metrics.drain();
        let step_s = start.elapsed().as_secs_f64();
        seconds += step_s;
        state = rollout.state;
        action_state = rollout.action_state;
        sensor_state = rollout.sensor_state;
        policy_history = rollout.policy_history;
        critic_history = rollout.critic_history;
        hidden = rollout.hidden;
        physics_dr = rollout.physics_dr;

        let record = json!({
            "update": it,
            "env_steps": learner.env_steps(),
            "loss": rollout.loss,
            "reward": reward,
            "lin_vel_err": rollout.mean_lin_err,
            "done_frac": rollout.done_frac,
            "actor_loss": update.actor_loss,
            "critic_loss": update.critic_loss,
            "forward_s": rollout.forward_s,
            "backward_s": rollout.backward_s,
            "optimizer_s": optimizer_s,
            "step_s": step_s,
            "elapsed_s": seconds,
            "curriculum": {
                "mean_terrain_level": curr_snap.mean_terrain_level,
                "max_terrain_level": curr_snap.max_terrain_level,
                "command_vel_scale": curr_snap.command_vel_scale,
                "dr_scale": curr_snap.dr_scale,
            },
            "metrics": drained_metrics,
        });
        writeln!(log, "{record}")?;
        log.flush()?;
        if it == start_update || (it + 1).is_multiple_of(10) || it + 1 == until {
            eprintln!(
                "upd {:4}/{:<4} rew={:+.4} v_err={:.3} done={:.3} act_l={:.4} crit_l={:.4} ({:.2}s)",
                it + 1,
                until,
                reward,
                rollout.mean_lin_err,
                rollout.done_frac,
                update.actor_loss,
                update.critic_loss,
                step_s,
            );
        }
        if it == 0 || (it + 1).is_multiple_of(500) || it + 1 == until {
            let ckpt_path = out.join(format!("model_{it}.bpk"));
            learner.save(&ckpt_path)?;
        }
    }
    Ok(())
}

fn eval_command_grid(task: &VelocityTask) -> Vec<(&'static str, [f32; 3])> {
    let Some(CommandTerm::Velocity2D {
        lin_vel_x: vx,
        lin_vel_y: vy,
        ang_vel_z: wz,
        ..
    }) = task.env_cfg().commands.velocity_2d()
    else {
        return vec![("nominal", [0.0, 0.0, 0.0])];
    };
    let mut cmds = vec![
        ("stand", [0.0, 0.0, 0.0]),
        ("fwd_slow", [vx[1] * 0.4, 0.0, 0.0]),
        ("fwd_fast", [vx[1] * 0.75, 0.0, 0.0]),
        ("backward", [vx[0] * 0.5, 0.0, 0.0]),
        ("turn_left", [0.0, 0.0, wz[1] * 0.6]),
        ("turn_right", [0.0, 0.0, wz[0] * 0.6]),
        ("arc_left", [vx[1] * 0.5, 0.0, wz[1] * 0.5]),
        ("arc_right", [vx[1] * 0.5, 0.0, wz[0] * 0.5]),
    ];
    if (vy[1] - vy[0]).abs() > 1e-3 {
        cmds.push(("strafe_left", [0.0, vy[1] * 0.6, 0.0]));
        cmds.push(("strafe_right", [0.0, vy[0] * 0.6, 0.0]));
    }
    cmds
}

/// Evaluates a saved velocity locomotion or manager-based policy on a deterministic command grid.
pub(crate) fn evaluate_velocity(
    checkpoint: &Path,
    output: &Path,
    robot: RobotConfig<'_>,
    resolved: ResolvedTask,
) -> Result<()> {
    let (device, engine, task) =
        crate::velocity_runtime_with_env_cfg(robot, Some(resolved.env_cfg), true)?;
    let spec = resolved.runner_cfg.policy_spec(
        task.policy_dim(),
        task.critic_dim(),
        task.model().num_actions(),
    );
    let mut learner =
        Learner::with_spec(0, spec, &device)?.with_robot_metadata(engine.robot_metadata());
    learner.load_policy(checkpoint)?;

    let (actions, sensors) = compile_managers(&task, &device)?;
    let mut metrics = MetricsManager::new(&task.env_cfg().metrics)?;

    let grid = eval_command_grid(&task);
    let n = grid.len();
    let flat: Vec<f32> = grid.iter().flat_map(|(_, c)| *c).collect();
    let cmd_tensor = Tensor::from_data(TensorData::new(flat, [n, 3]), &device);
    let mut state = task.reset_with_commands(cmd_tensor, Mode::Eval, Key::seed(1))?;
    let mut action_state = actions.reset(n, Key::seed(1))?;
    let mut sensor_state = sensors.reset(&state.qpos, &state.qvel, Mode::Eval, Key::seed(1))?;
    let init_obs = task.policy_obs_with_sensors(
        &state,
        Some(&sensor_state.readings),
        Mode::Eval,
        Key::seed(1),
    )?;
    let mut policy_history = ObsHistory::reset(init_obs, task.policy_history_len())?;
    let mut hidden = init_hidden_opt(&learner, n, &device)?;

    let horizon = 250usize;
    let mut live = vec![true; n];
    let mut steps = vec![0usize; n];
    let mut fell = vec![false; n];
    let mut reward_sum = vec![0.0f64; n];
    let mut lin_sq_sum = vec![0.0f64; n];
    let mut ang_sq_sum = vec![0.0f64; n];

    for step in 0..horizon {
        let obs_frame = task.policy_obs_with_sensors(
            &state,
            Some(&sensor_state.readings),
            Mode::Eval,
            Key::seed(step as u64),
        )?;
        let (_, stacked_obs) = stack_obs_step(&policy_history, obs_frame.clone());
        let action = eval_act_step(&learner, &stacked_obs, &mut hidden)?;
        let (ctrl, next_action_state) = actions.process(&action_state, &action)?;
        let step_res =
            engine.forward_with_dr(&v_physics(&state), &ctrl, &v_domain(&state), None)?;
        let p = step_res.state;
        let next = task.advance(&state, &action, (p.qpos, p.qvel, p.warm))?;
        sensor_state = sensors.update(
            &sensor_state,
            &next.qpos,
            &next.qvel,
            Some(&step_res.contact_forces),
            Mode::Eval,
            Key::seed(step as u64),
        )?;
        action_state = next_action_state;
        policy_history = policy_history.push(obs_frame);
        let (rew_t, reward_terms) = task.reward_with_curriculum_and_sensors(
            &state,
            &next,
            &action,
            None,
            Some(&sensor_state.readings),
        )?;
        let rew = rew_t.try_into_data()?.try_into_vec::<f32>()?;
        let (v_xy, wz) = task.base_velocity_2d(&next);
        let v_xy = v_xy.try_into_data()?.try_into_vec::<f32>()?;
        let wz = wz.try_into_data()?.try_into_vec::<f32>()?;
        let (term, trunc) = task.ends_with_sensors(&next, Some(&sensor_state.readings))?;
        let term = flags(&term)?;
        let trunc = flags(&trunc)?;

        let mut step_lin_err_sum = 0.0f64;
        let mut step_ang_err_sum = 0.0f64;
        let mut live_cnt = 0usize;
        for i in 0..n {
            if !live[i] {
                continue;
            }
            live_cnt += 1;
            steps[i] += 1;
            reward_sum[i] += f64::from(rew[i]);
            let cmd = grid[i].1;
            let dx = f64::from(v_xy[2 * i] - cmd[0]);
            let dy = f64::from(v_xy[2 * i + 1] - cmd[1]);
            let dw = f64::from(wz[i] - cmd[2]);
            let lin_sq = dx * dx + dy * dy;
            lin_sq_sum[i] += lin_sq;
            ang_sq_sum[i] += dw * dw;
            step_lin_err_sum += lin_sq.sqrt();
            step_ang_err_sum += dw.abs();
            if term[i] {
                fell[i] = true;
                live[i] = false;
            } else if trunc[i] {
                live[i] = false;
            }
        }
        if live_cnt > 0 {
            let rel_z = task.root_height_above_ground(&next);
            let jump_active_frac = if task.has_jump() {
                Some(f64::from(
                    next.jump_state
                        .clone()
                        .slice_dim(1, 0..1)
                        .mean()
                        .into_scalar::<f32>(),
                ))
            } else {
                None
            };
            let action_rate_sq = f64::from(
                (action.clone() - state.previous.clone())
                    .square()
                    .mean()
                    .into_scalar::<f32>(),
            );
            metrics.record(&build_step_metric_sample(
                reward_terms,
                step_lin_err_sum / live_cnt as f64,
                step_ang_err_sum / live_cnt as f64,
                &sensor_state,
                &rel_z,
                jump_active_frac,
                action_rate_sq,
            ));
        }
        state = next;
        if !live.iter().any(|&v| v) {
            break;
        }
    }
    let eval_metrics = metrics.drain();

    let per_command: Vec<_> = (0..n)
        .map(|i| {
            let denom = steps[i].max(1) as f64;
            json!({
                "name": grid[i].0,
                "command": grid[i].1,
                "steps": steps[i],
                "fell": fell[i],
                "mean_step_reward": reward_sum[i] / denom,
                "lin_vel_rmse": (lin_sq_sum[i] / denom).sqrt(),
                "ang_vel_rmse": (ang_sq_sum[i] / denom).sqrt(),
            })
        })
        .collect();
    let survived = fell.iter().filter(|&&f| !f).count();
    let total_steps: usize = steps.iter().sum();
    let denom = total_steps.max(1) as f64;
    let jump_eval = if task.has_jump() {
        let scenarios: [(&str, [f32; 3], usize, f32, usize); 4] = [
            ("stand_jump_025", [0.0, 0.0, 0.0], 25, 0.25, 120),
            ("stand_jump_038", [0.0, 0.0, 0.0], 25, 0.38, 120),
            ("run_jump_032", [0.70, 0.0, 0.0], 40, 0.32, 140),
            ("back_jump_025", [-0.50, 0.0, 0.0], 40, 0.25, 140),
        ];
        let mut results = Vec::with_capacity(scenarios.len());
        let dur = task.jump_duration_steps().unwrap_or(50) as usize;
        for (name, cmd, trigger_step, target_h, total_h) in scenarios {
            let cmd_t = Tensor::from_data(TensorData::new(cmd.to_vec(), [1, 3]), &device);
            let mut st = task.reset_with_commands(cmd_t, Mode::Eval, Key::seed(7))?;
            let mut j_action_state = actions.reset(1, Key::seed(7))?;
            let mut j_sensor_state = sensors.reset(&st.qpos, &st.qvel, Mode::Eval, Key::seed(7))?;
            let j_init_obs = task.policy_obs_with_sensors(
                &st,
                Some(&j_sensor_state.readings),
                Mode::Eval,
                Key::seed(7),
            )?;
            let mut j_policy_history = ObsHistory::reset(j_init_obs, task.policy_history_len())?;
            let mut j_hidden = init_hidden_opt(&learner, 1, &device)?;
            let mut min_crouch_z = f64::INFINITY;
            let mut peak_z = f64::NEG_INFINITY;
            let mut max_foot_clear = f64::NEG_INFINITY;
            let mut airborne_steps = 0usize;
            let mut post_z_sum = 0.0f64;
            let mut post_z_cnt = 0usize;
            let mut did_fall = false;
            for step in 0..total_h {
                if step == trigger_step {
                    st.jump_state = Tensor::from_data(
                        TensorData::new(vec![1.0f32, target_h, 0.0], [1, 3]),
                        &device,
                    );
                }
                let obs_frame = task.policy_obs_with_sensors(
                    &st,
                    Some(&j_sensor_state.readings),
                    Mode::Eval,
                    Key::seed(step as u64),
                )?;
                let (_, stacked_obs) = stack_obs_step(&j_policy_history, obs_frame.clone());
                let act = eval_act_step(&learner, &stacked_obs, &mut j_hidden)?;
                let (ctrl, next_j_action_state) = actions.process(&j_action_state, &act)?;
                let step_res =
                    engine.forward_with_dr(&v_physics(&st), &ctrl, &v_domain(&st), None)?;
                let p = step_res.state;
                let next = task.advance(&st, &act, (p.qpos, p.qvel, p.warm))?;
                j_sensor_state = sensors.update(
                    &j_sensor_state,
                    &next.qpos,
                    &next.qvel,
                    Some(&step_res.contact_forces),
                    Mode::Eval,
                    Key::seed(step as u64),
                )?;
                j_action_state = next_j_action_state;
                j_policy_history = j_policy_history.push(obs_frame);
                let rel_z = task
                    .root_height_above_ground(&next)
                    .try_into_data()?
                    .try_into_vec::<f32>()?;
                let z = f64::from(rel_z[0]);
                if step >= trigger_step && step < trigger_step + (dur * 2 / 5) {
                    min_crouch_z = min_crouch_z.min(z);
                }
                if step >= trigger_step && step < trigger_step + dur {
                    peak_z = peak_z.max(z);
                    if let Some(clear_t) = task.foot_clearance(&next) {
                        let c = f64::from(clear_t.try_into_data()?.try_into_vec::<f32>()?[0]);
                        max_foot_clear = max_foot_clear.max(c);
                        if c > 0.015 {
                            airborne_steps += 1;
                        }
                    }
                }
                if step >= trigger_step + dur + 15 {
                    post_z_sum += z;
                    post_z_cnt += 1;
                }
                let (term, _) = task.ends_with_sensors(&next, Some(&j_sensor_state.readings))?;
                if flags(&term)?[0] {
                    did_fall = true;
                    break;
                }
                st = next;
            }
            let target_z = task.nominal_z() + f64::from(target_h);
            results.push(json!({
                "name": name,
                "command": cmd,
                "target_height": target_h,
                "target_z": target_z,
                "pre_crouch_min_z": if min_crouch_z.is_finite() { min_crouch_z } else { 0.0 },
                "peak_z": if peak_z.is_finite() { peak_z } else { 0.0 },
                "max_foot_clearance_m": if max_foot_clear.is_finite() { max_foot_clear } else { 0.0 },
                "airborne_steps": airborne_steps,
                "apex_z_err": if peak_z.is_finite() { (peak_z - target_z).abs() } else { target_z },
                "post_land_z": if post_z_cnt > 0 { post_z_sum / post_z_cnt as f64 } else { 0.0 },
                "fell": did_fall,
            }));
        }
        Some(results)
    } else {
        None
    };
    let meta = engine.robot_metadata();
    let mut report = json!({
        "backend": engine.backend_label(),
        "device": "metal",
        "task_id": task.env_cfg().task_id,
        "family": family_label(task.env_cfg().family),
        "policy_arch": policy_arch_label(learner.spec().arch()),
        "robot_id": meta.robot_id,
        "model_hash": meta.model_hash,
        "layout_hash": meta.layout_hash,
        "substeps": meta.substeps,
        "horizon": horizon,
        "checkpoint": checkpoint.file_name().and_then(|p| p.to_str()),
        "summary": {
            "commands": n,
            "survived": survived,
            "alive_frac": survived as f64 / n as f64,
            "mean_steps": total_steps as f64 / n as f64,
            "mean_step_reward": reward_sum.iter().sum::<f64>() / denom,
            "lin_vel_rmse": (lin_sq_sum.iter().sum::<f64>() / denom).sqrt(),
            "ang_vel_rmse": (ang_sq_sum.iter().sum::<f64>() / denom).sqrt(),
        },
        "per_command": per_command,
        "metrics": eval_metrics,
    });
    if let Some(jumps) = jump_eval {
        report["jump_eval"] = json!(jumps);
    }
    put_json(output, &report)
}

fn jump_showcase_schedule() -> (Vec<[f32; 3]>, Vec<Option<f32>>) {
    // 13.9 s continuous standing + running jump choreography ending in a 2.0 s stand tail.
    let mut cmds = Vec::with_capacity(695);
    cmds.extend(std::iter::repeat_n([0.0, 0.0, 0.0], 325)); // 0.0..6.5s: stand + 2 jumps
    cmds.extend(std::iter::repeat_n([0.75, 0.0, 0.0], 160)); // 6.5..9.7s: run + running jump
    cmds.extend(std::iter::repeat_n([0.0, 0.0, 0.0], 210)); // 9.7..13.9s: brake + jump + 2.0s stand tail
    let mut triggers = vec![None; cmds.len()];
    triggers[75] = Some(0.25); // t = 1.5s: standing jump +0.25 m (apex 0.47 m)
    triggers[200] = Some(0.38); // t = 4.0s: standing high jump +0.38 m (apex 0.60 m)
    triggers[400] = Some(0.32); // t = 8.0s: running jump +0.32 m (apex 0.54 m)
    triggers[550] = Some(0.30); // t = 11.0s: standing jump +0.30 m (apex 0.52 m)
    (cmds, triggers)
}

fn showcase_schedule(task: &VelocityTask) -> Vec<(&'static str, usize, [f32; 3])> {
    let Some(CommandTerm::Velocity2D {
        lin_vel_x: vx,
        ang_vel_z: wz,
        ..
    }) = task.env_cfg().commands.velocity_2d()
    else {
        return vec![("nominal", 250, [0.0, 0.0, 0.0])];
    };
    vec![
        ("stand_init", 100, [0.0, 0.0, 0.0]),
        ("fwd_fast", 175, [vx[1] * 0.75, 0.0, 0.0]),
        ("brake_stand", 100, [0.0, 0.0, 0.0]),
        ("backward", 150, [vx[0] * 0.55, 0.0, 0.0]),
        ("turn_left", 100, [0.0, 0.0, wz[1] * 0.75]),
        ("turn_right", 100, [0.0, 0.0, wz[0] * 0.75]),
        ("arc_left", 175, [vx[1] * 0.60, 0.0, wz[1] * 0.60]),
        ("arc_right", 175, [vx[1] * 0.60, 0.0, wz[0] * 0.60]),
        ("final_brake_tail", 100, [0.0, 0.0, 0.0]),
    ]
}

/// Records live-physics trajectories (`qpos`, commands, actual body velocity) for a
/// [`nabla_env::TaskFamily::VelocityLocomotion`] or [`nabla_env::TaskFamily::ManagerBased`] policy.
///
/// Accepts `showcase` (continuous multi-maneuver choreography ending in a 2.0 s live-physics
/// zero-command stand tail) and/or individual command names from [`eval_command_grid`] (each
/// running 3.0 s active command + 2.0 s live-physics braking tail).
pub(crate) fn record_velocity(
    checkpoint: &Path,
    names: &str,
    output: &Path,
    follow: bool,
    robot: RobotConfig<'_>,
    resolved: ResolvedTask,
) -> Result<()> {
    let (device, engine, task) =
        crate::velocity_runtime_with_env_cfg(robot, Some(resolved.env_cfg), true)?;
    let spec = resolved.runner_cfg.policy_spec(
        task.policy_dim(),
        task.critic_dim(),
        task.model().num_actions(),
    );
    let mut learner =
        Learner::with_spec(0, spec, &device)?.with_robot_metadata(engine.robot_metadata());
    learner.load_policy(checkpoint)?;
    let (actions, sensors) = compile_managers(&task, &device)?;

    let grid = eval_command_grid(&task);
    // (clip_name, per_step_vel_cmds, tile_override, per_step_jump_triggers: Option<target_h>)
    type RecordSeq = (String, Vec<[f32; 3]>, Option<usize>, Vec<Option<f32>>);
    let mut sequences: Vec<RecordSeq> = Vec::new();
    for raw in names.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        if raw.eq_ignore_ascii_case("showcase") {
            let mut cmds = Vec::new();
            for (_, len, cmd) in showcase_schedule(&task) {
                cmds.extend(std::iter::repeat_n(cmd, len));
            }
            let triggers = vec![None; cmds.len()];
            sequences.push(("showcase".into(), cmds, Some(13), triggers));
        } else if raw.eq_ignore_ascii_case("jump_showcase") {
            let (cmds, triggers) = jump_showcase_schedule();
            sequences.push(("jump_showcase".into(), cmds, None, triggers));
        } else if raw.eq_ignore_ascii_case("rough_jump_all") {
            let (cmds, triggers) = jump_showcase_schedule();
            if let nabla_env::TerrainCfg::Generator(gen_cfg) = &task.env_cfg().terrain {
                let last_row = gen_cfg.num_rows.saturating_sub(1);
                let total_prop: f32 = gen_cfg.sub_terrains.iter().map(|s| s.proportion).sum();
                for col in 0..gen_cfg.num_cols {
                    let frac = (col as f32 + 0.5) / (gen_cfg.num_cols as f32);
                    let mut acc = 0.0f32;
                    let mut label = gen_cfg.sub_terrains[0].name.as_str();
                    for entry in &gen_cfg.sub_terrains {
                        acc += entry.proportion / total_prop;
                        if frac <= acc + 1e-6 {
                            label = entry.name.as_str();
                            break;
                        }
                    }
                    let tile_idx = last_row * gen_cfg.num_cols + col;
                    sequences.push((
                        format!("{:02}_{label}", col + 1),
                        cmds.clone(),
                        Some(tile_idx),
                        triggers.clone(),
                    ));
                }
            } else {
                sequences.push(("01_flat".into(), cmds, None, triggers));
            }
        } else if raw.eq_ignore_ascii_case("rough_all") {
            let mut cmds = Vec::new();
            for (_, len, cmd) in showcase_schedule(&task) {
                cmds.extend(std::iter::repeat_n(cmd, len));
            }
            let triggers = vec![None; cmds.len()];
            if let nabla_env::TerrainCfg::Generator(gen_cfg) = &task.env_cfg().terrain {
                let last_row = gen_cfg.num_rows.saturating_sub(1);
                let total_prop: f32 = gen_cfg.sub_terrains.iter().map(|s| s.proportion).sum();
                for col in 0..gen_cfg.num_cols {
                    let frac = (col as f32 + 0.5) / (gen_cfg.num_cols as f32);
                    let mut acc = 0.0f32;
                    let mut label = gen_cfg.sub_terrains[0].name.as_str();
                    for entry in &gen_cfg.sub_terrains {
                        acc += entry.proportion / total_prop;
                        if frac <= acc + 1e-6 {
                            label = entry.name.as_str();
                            break;
                        }
                    }
                    let tile_idx = last_row * gen_cfg.num_cols + col;
                    sequences.push((
                        format!("{:02}_{label}", col + 1),
                        cmds.clone(),
                        Some(tile_idx),
                        triggers.clone(),
                    ));
                }
            } else {
                sequences.push(("01_flat".into(), cmds, None, triggers));
            }
        } else if let Some((_, cmd)) = grid.iter().find(|(n, _)| n.eq_ignore_ascii_case(raw)) {
            let mut cmds = vec![*cmd; 150];
            cmds.extend(std::iter::repeat_n([0.0, 0.0, 0.0], 100));
            let triggers = vec![None; cmds.len()];
            sequences.push((raw.to_owned(), cmds, None, triggers));
        } else {
            let available: Vec<&str> = ["showcase", "jump_showcase", "rough_all", "rough_jump_all"]
                .into_iter()
                .chain(grid.iter().map(|(n, _)| *n))
                .collect();
            return Err(Error::Invalid(format!(
                "unknown velocity clip `{raw}`; expected one of {available:?}"
            )));
        }
    }
    if sequences.is_empty() {
        return Err(Error::Invalid("empty clip list".into()));
    }

    fs::create_dir_all(output)?;
    if let Some(terrain) = task.generated_terrain() {
        put_json(
            &output.join("terrain.json"),
            &json!({
                "nrow": terrain.nrow,
                "ncol": terrain.ncol,
                "size": terrain.size,
                "pos": terrain.pos,
                "spawns": terrain.spawns,
                "data": terrain.data,
            }),
        )?;
    }
    let meta = engine.robot_metadata();
    for (clip_name, cmds, tile_override, triggers) in sequences {
        let horizon = cmds.len();
        let init_cmd = Tensor::from_data(TensorData::new(cmds[0].to_vec(), [1, 3]), &device);
        let mut state = task.reset_with_commands(init_cmd, Mode::Eval, Key::seed(1))?;
        if let Some(tile_idx) = tile_override
            && let Some(terrain) = task.generated_terrain()
            && !terrain.spawns.is_empty()
        {
            let sp = terrain.spawns[tile_idx.min(terrain.spawns.len() - 1)];
            let mut q = state.qpos.clone().try_into_data()?.try_into_vec::<f32>()?;
            q[0] = sp[0] as f32;
            q[1] = sp[1] as f32;
            q[2] = (sp[2] + task.nominal_z()) as f32;
            let dims = state.qpos.dims();
            state.qpos = Tensor::from_data(TensorData::new(q, dims), &device);
        }
        let mut action_state = actions.reset(1, Key::seed(1))?;
        let mut sensor_state = sensors.reset(&state.qpos, &state.qvel, Mode::Eval, Key::seed(1))?;
        let init_obs = task.policy_obs_with_sensors(
            &state,
            Some(&sensor_state.readings),
            Mode::Eval,
            Key::seed(0),
        )?;
        let mut policy_history = ObsHistory::reset(init_obs, task.policy_history_len())?;
        let mut hidden = init_hidden_opt(&learner, 1, &device)?;
        let mut actual_poses = Vec::with_capacity(horizon + 1);
        let mut recorded_cmds = Vec::with_capacity(horizon + 1);
        let mut recorded_vels = Vec::with_capacity(horizon + 1);
        let mut recorded_jumps = Vec::with_capacity(horizon + 1);
        let push_frame = |s: &VelocityState,
                          cmd: [f32; 3],
                          poses: &mut Vec<Vec<f32>>,
                          cs: &mut Vec<[f32; 3]>,
                          vs: &mut Vec<[f32; 3]>,
                          js: &mut Vec<[f32; 3]>|
         -> Result<()> {
            let q = s.qpos.clone().try_into_data()?.try_into_vec::<f32>()?;
            let (v_xy, wz) = task.base_velocity_2d(s);
            let v_xy = v_xy.try_into_data()?.try_into_vec::<f32>()?;
            let wz = wz.try_into_data()?.try_into_vec::<f32>()?;
            let j = s
                .jump_state
                .clone()
                .try_into_data()?
                .try_into_vec::<f32>()?;
            poses.push(q);
            cs.push(cmd);
            vs.push([v_xy[0], v_xy[1], wz[0]]);
            js.push([j[0], j[1], j[2]]);
            Ok(())
        };
        push_frame(
            &state,
            cmds[0],
            &mut actual_poses,
            &mut recorded_cmds,
            &mut recorded_vels,
            &mut recorded_jumps,
        )?;
        let mut fell = false;
        let mut steps_completed = 0usize;
        let mut reward_sum = 0.0f64;
        let mut lin_sq_sum = 0.0f64;
        let mut ang_sq_sum = 0.0f64;

        for (step, &cmd) in cmds.iter().enumerate() {
            state.commands = Tensor::from_data(TensorData::new(cmd.to_vec(), [1, 3]), &device);
            if let Some(target_h) = triggers[step] {
                state.jump_state = Tensor::from_data(
                    TensorData::new(vec![1.0f32, target_h, 0.0], [1, 3]),
                    &device,
                );
            }
            let obs_frame = task.policy_obs_with_sensors(
                &state,
                Some(&sensor_state.readings),
                Mode::Eval,
                Key::seed(step as u64),
            )?;
            let (_, stacked_obs) = stack_obs_step(&policy_history, obs_frame.clone());
            let action = eval_act_step(&learner, &stacked_obs, &mut hidden)?;
            let (ctrl, next_action_state) = actions.process(&action_state, &action)?;
            let step_res =
                engine.forward_with_dr(&v_physics(&state), &ctrl, &v_domain(&state), None)?;
            let p = step_res.state;
            let next = task.advance(&state, &action, (p.qpos, p.qvel, p.warm))?;
            sensor_state = sensors.update(
                &sensor_state,
                &next.qpos,
                &next.qvel,
                Some(&step_res.contact_forces),
                Mode::Eval,
                Key::seed(step as u64),
            )?;
            action_state = next_action_state;
            policy_history = policy_history.push(obs_frame);
            let (rew_t, _) = task.reward_with_curriculum_and_sensors(
                &state,
                &next,
                &action,
                None,
                Some(&sensor_state.readings),
            )?;
            let rew = rew_t.try_into_data()?.try_into_vec::<f32>()?[0];
            let (term, _) = task.ends_with_sensors(&next, Some(&sensor_state.readings))?;
            let did_fall = flags(&term)?[0];
            push_frame(
                &next,
                cmd,
                &mut actual_poses,
                &mut recorded_cmds,
                &mut recorded_vels,
                &mut recorded_jumps,
            )?;
            let v = recorded_vels.last().copied().unwrap_or([0.0; 3]);
            steps_completed += 1;
            reward_sum += f64::from(rew);
            let dx = f64::from(v[0] - cmd[0]);
            let dy = f64::from(v[1] - cmd[1]);
            let dw = f64::from(v[2] - cmd[2]);
            lin_sq_sum += dx * dx + dy * dy;
            ang_sq_sum += dw * dw;
            state = next;
            if did_fall {
                fell = true;
                if !follow {
                    break;
                }
            }
        }
        let denom = steps_completed.max(1) as f64;
        let mut payload = json!({
            "hz": 50,
            "task_id": task.env_cfg().task_id,
            "robot_id": meta.robot_id,
            "nominal_z": task.nominal_z(),
            "summary": {
                "steps": steps_completed,
                "fell": fell,
                "mean_step_reward": reward_sum / denom,
                "lin_vel_rmse": (lin_sq_sum / denom).sqrt(),
                "ang_vel_rmse": (ang_sq_sum / denom).sqrt(),
            },
            "commands": recorded_cmds,
            "velocity": recorded_vels,
            "actual": actual_poses,
        });
        if task.has_jump() {
            payload["jump_state"] = json!(recorded_jumps);
        }
        put_json(&output.join(format!("{clip_name}.json")), &payload)?;
    }
    Ok(())
}
