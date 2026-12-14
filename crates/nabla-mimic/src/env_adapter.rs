//! Unified [`nabla_env::VecEnv`] and [`nabla_env::DiffVecEnv`] implementations wrapping
//! [`VelocityTask`] and [`TrackingTask`] together with [`ActionManager`], [`SensorManager`],
//! [`CurriculumManager`], [`MetricsManager`], and a pluggable differentiable physics step closure.

use crate::geometry::{cat, part};
use crate::{
    ActionManager, ActionState, ContactReading, CurriculumManager, EpisodeTerrainStats, ImuReading,
    MetricsManager, Mode, ObsHistory, PhysicsDrBatch, Result, SensorManager, SensorReadings,
    SensorState, State as TrackingState, StepMetricSample, TerrainSampler, TrackingTask,
    VelocityObs, VelocityState, VelocityTask,
};
use burn::tensor::{Bool, Gradients, Tensor, TensorData};
use nabla_env::{
    ActionSpec, CurriculumSnapshot, DiffVecEnv, ObsBatch, ObsGroupsSpec, StepGrads, StepOutput,
    VecEnv,
};
use nabla_random::{Key, Keys};
use std::collections::BTreeMap;

pub use nabla_engine::{Domain, PhysicsDr, State as Physics, StepResult};

/// Minimal physics engine abstraction allowing [`VelocityEnv`] and [`TrackingEnv`] to run
/// identically against Metal [`nabla_engine::ForestEngine`] or CPU test doubles.
pub trait PhysicsBackend {
    type Tape;

    fn forward_with_dr(
        &self,
        state: &Physics,
        ctrl: &Tensor<2>,
        domain: &Domain,
        dr: Option<&PhysicsDr>,
    ) -> Result<StepResult>;

    fn step_with_dr(
        &self,
        state: &Physics,
        ctrl: &Tensor<2>,
        domain: &Domain,
        dr: Option<&PhysicsDr>,
    ) -> Result<(StepResult, Self::Tape)>;

    fn vjp_with_dr(
        &self,
        tape: &Self::Tape,
        domain: &Domain,
        dr: Option<&PhysicsDr>,
        dq_out: &Tensor<2>,
        dv_out: &Tensor<2>,
    ) -> Result<(Tensor<2>, Tensor<2>, Tensor<2>)>;
}

fn env_err(err: crate::Error) -> nabla_env::Error {
    nabla_env::Error::Runtime(err.to_string())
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

fn epoch_key(seed: u64, salt: u32, counter: u64) -> Key {
    Key::seed(seed)
        .child(salt)
        .child((counter >> 32) as u32)
        .child(counter as u32)
}

fn bool_vec(mask: &Tensor<1, Bool>) -> Result<Vec<bool>> {
    Ok(mask.clone().try_into_data()?.try_into_vec_as::<bool>()?)
}

fn read_xy(qpos: &Tensor<2>) -> Result<Vec<[f32; 2]>> {
    let [n, _] = qpos.dims();
    let flat = part(qpos, 0, 2).try_into_data()?.try_into_vec_as::<f32>()?;
    Ok((0..n).map(|w| [flat[w * 2], flat[w * 2 + 1]]).collect())
}

fn splice_tensor_2(mask: &Tensor<1, Bool>, fresh: &Tensor<2>, current: Tensor<2>) -> Tensor<2> {
    let m = mask.clone().unsqueeze_dim::<2>(1).expand(current.dims());
    current.mask_where(m, fresh.clone())
}

fn splice_tensor_3(mask: &Tensor<1, Bool>, fresh: &Tensor<3>, current: Tensor<3>) -> Tensor<3> {
    let m = mask
        .clone()
        .unsqueeze_dim::<2>(1)
        .unsqueeze_dim::<3>(2)
        .expand(current.dims());
    current.mask_where(m, fresh.clone())
}

fn detach_tensor<const D: usize>(t: &Tensor<D>) -> Tensor<D> {
    t.clone().inner().autodiff()
}

fn detach_sensor_readings(readings: &SensorReadings) -> SensorReadings {
    SensorReadings {
        contact: readings.contact.as_ref().map(|c| ContactReading {
            forces: detach_tensor(&c.forces),
            in_contact: detach_tensor(&c.in_contact),
            air_time: detach_tensor(&c.air_time),
            contact_time: detach_tensor(&c.contact_time),
        }),
        imu: readings.imu.as_ref().map(|imu| ImuReading {
            lin_acc: detach_tensor(&imu.lin_acc),
            ang_vel: detach_tensor(&imu.ang_vel),
            projected_gravity: detach_tensor(&imu.projected_gravity),
        }),
        height_scan: readings.height_scan.as_ref().map(detach_tensor),
    }
}

fn history_lens_for(task: &VelocityTask) -> (usize, usize) {
    let spec = task.obs_spec();
    let pol = spec.get("policy").map_or(1, |g| g.history_len.max(1));
    let crit = spec.get("critic").map_or(1, |g| g.history_len.max(1));
    (pol, crit)
}

fn apply_curriculum_spawns(
    task: &VelocityTask,
    curriculum: &CurriculumManager,
    qpos: &Tensor<2>,
) -> Result<Tensor<2>> {
    let Some(terrain) = task.generated_terrain() else {
        return Ok(qpos.clone());
    };
    if terrain.spawns.is_empty() {
        return Ok(qpos.clone());
    }
    let [n, nq] = qpos.dims();
    let n_spawns = terrain.spawns.len();
    let mut delta = Vec::with_capacity(n * 3);
    for w in 0..n {
        let old_sp = terrain.spawns[w % n_spawns];
        let tile = curriculum.spawn_tile_index(w) % n_spawns;
        let new_sp = terrain.spawns[tile];
        delta.push((new_sp[0] - old_sp[0]) as f32);
        delta.push((new_sp[1] - old_sp[1]) as f32);
        delta.push((new_sp[2] - old_sp[2]) as f32);
    }
    let delta_t = Tensor::from_data(TensorData::new(delta, [n, 3]), &qpos.device());
    let xyz = part(qpos, 0, 3) + delta_t;
    Ok(cat(vec![xyz, part(qpos, 3, nq - 3)]))
}

fn scale_commands(
    mode: Mode,
    curriculum: &CurriculumManager,
    commands: &Tensor<2>,
) -> Option<Tensor<2>> {
    if mode != Mode::Train {
        return None;
    }
    let scale = curriculum.command_vel_scale();
    if (scale - 1.0).abs() < 1e-6 {
        return None;
    }
    Some(commands.clone() * f64::from(scale))
}

fn sample_dr(
    task: &VelocityTask,
    curriculum: &CurriculumManager,
    num_envs: usize,
    mode: Mode,
    key: Key,
) -> Result<Option<PhysicsDr>> {
    let physics = task.env_cfg().events.reset_params().physics;
    if mode != Mode::Train || !physics.is_active() {
        return Ok(None);
    }
    let d = task.device();
    let keys = Keys::root(key, d).split(num_envs)?;
    let batch = PhysicsDrBatch::sample(&keys, &physics, curriculum.dr_scale(), d)?;
    Ok(Some(PhysicsDr {
        params: batch.params,
    }))
}

fn newest_grad_slice(grad: &Tensor<2>, history_len: usize, frame_dim: usize) -> Tensor<2> {
    if history_len <= 1 {
        return grad.clone();
    }
    let start = (history_len - 1) * frame_dim;
    grad.clone().slice_dim(1, start..start + frame_dim)
}

fn splice_velocity_state(
    done: &Tensor<1, Bool>,
    done_vec: &[bool],
    reset: &VelocityState,
    mut next: VelocityState,
) -> VelocityState {
    for (i, &is_done) in done_vec.iter().enumerate() {
        if is_done {
            next.steps[i] = reset.steps[i];
        }
    }
    next.noise_keys = next.noise_keys.replace(done.clone(), &reset.noise_keys);
    next.qpos = splice_tensor_2(done, &reset.qpos, next.qpos);
    next.qvel = splice_tensor_2(done, &reset.qvel, next.qvel);
    next.warm = splice_tensor_2(done, &reset.warm, next.warm);
    next.previous = splice_tensor_2(done, &reset.previous, next.previous);
    next.commands = splice_tensor_2(done, &reset.commands, next.commands);
    next.jump_state = splice_tensor_2(done, &reset.jump_state, next.jump_state);
    next.com = splice_tensor_2(done, &reset.com, next.com);
    next.bias = splice_tensor_2(done, &reset.bias, next.bias);
    next.friction = next
        .friction
        .mask_where(done.clone(), reset.friction.clone());
    next
}

fn splice_tracking_state(
    done: &Tensor<1, Bool>,
    done_vec: &[bool],
    reset: &TrackingState,
    mut next: TrackingState,
) -> TrackingState {
    for (i, &is_done) in done_vec.iter().enumerate() {
        if is_done {
            next.frames[i] = reset.frames[i];
            next.steps[i] = reset.steps[i];
        }
    }
    next.noise_keys = next.noise_keys.replace(done.clone(), &reset.noise_keys);
    next.qpos = splice_tensor_2(done, &reset.qpos, next.qpos);
    next.qvel = splice_tensor_2(done, &reset.qvel, next.qvel);
    next.warm = splice_tensor_2(done, &reset.warm, next.warm);
    next.previous = splice_tensor_2(done, &reset.previous, next.previous);
    next.com = splice_tensor_2(done, &reset.com, next.com);
    next.bias = splice_tensor_2(done, &reset.bias, next.bias);
    next.friction = next
        .friction
        .mask_where(done.clone(), reset.friction.clone());
    next.history = splice_tensor_3(done, &reset.history, next.history);
    if let (Some(n_bc), Some(r_bc)) = (next.base_ctrl.take(), &reset.base_ctrl) {
        next.base_ctrl = Some(splice_tensor_2(done, r_bc, n_bc));
    }
    if let (Some(n_bh), Some(r_bh)) = (next.base_hidden.take(), &reset.base_hidden) {
        next.base_hidden = Some(splice_tensor_2(done, r_bh, n_bh));
    }
    if let (Some(n_ba), Some(r_ba)) = (next.base_last_action.take(), &reset.base_last_action) {
        next.base_last_action = Some(splice_tensor_2(done, r_ba, n_ba));
    }
    next
}

/// Tape recorded by [`VelocityEnv::step_diff`] for [`DiffVecEnv::step_vjp`].
pub struct VelocityEnvTape<T> {
    pub prev_state: VelocityState,
    pub prev_action_state: ActionState,
    pub prev_sensor_state: SensorState,
    pub next_sensor_readings: SensorReadings,
    pub raw_action: Tensor<2>,
    pub reached: Physics,
    pub physics_tape: T,
    pub dr: Option<PhysicsDr>,
    pub step_key: Key,
}

/// Manager-based vectorized locomotion/jumping environment implementing [`VecEnv`] + [`DiffVecEnv`].
pub struct VelocityEnv<B: PhysicsBackend> {
    pub backend: B,
    pub task: VelocityTask,
    pub actions: ActionManager,
    pub sensors: SensorManager,
    pub curriculum: CurriculumManager,
    pub metrics: MetricsManager,
    pub state: VelocityState,
    pub action_state: ActionState,
    pub sensor_state: SensorState,
    pub mode: Mode,
    pub num_envs: usize,
    pub seed: u64,
    pub step_count: u64,
    pub policy_history: ObsHistory,
    pub critic_history: ObsHistory,
    pub episode_spawn_xy: Vec<[f32; 2]>,
    pub episode_cmd_dist: Vec<f32>,
    pub dr: Option<PhysicsDr>,
    reset_epoch: u64,
}

impl<B: PhysicsBackend> VelocityEnv<B> {
    pub fn new(
        backend: B,
        task: VelocityTask,
        num_envs: usize,
        mode: Mode,
        seed: u64,
    ) -> Result<Self> {
        let cfg = task.env_cfg().clone();
        let device = task.device().clone();
        let actions = ActionManager::compile(&cfg.actions, task.model(), &device)?;
        let terrain_sampler = task
            .generated_terrain()
            .map(|t| TerrainSampler::from_generated(t, &device));
        let sensors = SensorManager::compile(
            &cfg.sensors,
            task.model(),
            terrain_sampler,
            cfg.sim.control_dt,
            &device,
        )?;
        let (rows, cols) = match &cfg.terrain {
            nabla_env::TerrainCfg::Generator(g) => (g.num_rows, g.num_cols),
            _ => (1, 1),
        };
        let curriculum = CurriculumManager::new(&cfg.curriculum, num_envs, rows, cols)?;
        let metrics = MetricsManager::new(&cfg.metrics)?;
        let key = Key::seed(seed);
        let mut state = task.reset(num_envs, mode, key.child(0))?;
        state.qpos = apply_curriculum_spawns(&task, &curriculum, &state.qpos)?;
        if let Some(scaled) = scale_commands(mode, &curriculum, &state.commands) {
            state.commands = scaled;
        }
        let action_state = actions.reset(num_envs, key.child(1))?;
        let sensor_state = sensors.reset(&state.qpos, &state.qvel, mode, key.child(2))?;
        let dr = sample_dr(&task, &curriculum, num_envs, mode, key.child(3))?;
        let episode_spawn_xy = read_xy(&state.qpos)?;
        let obs =
            task.observe_with_sensors(&state, Some(&sensor_state.readings), mode, key.child(4))?;
        let (pol_len, crit_len) = history_lens_for(&task);
        let policy_history = ObsHistory::reset(obs.policy, pol_len)?;
        let critic_history = ObsHistory::reset(obs.critic, crit_len)?;
        Ok(Self {
            backend,
            task,
            actions,
            sensors,
            curriculum,
            metrics,
            state,
            action_state,
            sensor_state,
            mode,
            num_envs,
            seed,
            step_count: 0,
            policy_history,
            critic_history,
            episode_spawn_xy,
            episode_cmd_dist: vec![0.0; num_envs],
            dr,
            reset_epoch: 0,
        })
    }

    fn history_lens(&self) -> (usize, usize) {
        history_lens_for(&self.task)
    }

    fn obs_batch_from_buffers(&self) -> ObsBatch {
        let mut batch = BTreeMap::new();
        batch.insert("policy".into(), self.policy_history.flatten());
        batch.insert("critic".into(), self.critic_history.flatten());
        batch
    }

    fn reset_all(&mut self, reset_key: Key) -> Result<ObsBatch> {
        let mut fresh = self
            .task
            .reset(self.num_envs, self.mode, reset_key.child(0))?;
        fresh.qpos = apply_curriculum_spawns(&self.task, &self.curriculum, &fresh.qpos)?;
        if let Some(scaled) = scale_commands(self.mode, &self.curriculum, &fresh.commands) {
            fresh.commands = scaled;
        }
        self.state = fresh;
        self.action_state = self.actions.reset(self.num_envs, reset_key.child(1))?;
        self.sensor_state = self.sensors.reset(
            &self.state.qpos,
            &self.state.qvel,
            self.mode,
            reset_key.child(2),
        )?;
        self.dr = sample_dr(
            &self.task,
            &self.curriculum,
            self.num_envs,
            self.mode,
            reset_key.child(3),
        )?;
        self.episode_spawn_xy = read_xy(&self.state.qpos)?;
        self.episode_cmd_dist.fill(0.0);
        let obs = self.task.observe_with_sensors(
            &self.state,
            Some(&self.sensor_state.readings),
            self.mode,
            reset_key.child(4),
        )?;
        let (pol_len, crit_len) = self.history_lens();
        self.policy_history = ObsHistory::reset(obs.policy, pol_len)?;
        self.critic_history = ObsHistory::reset(obs.critic, crit_len)?;
        Ok(self.obs_batch_from_buffers())
    }

    fn apply_masked_reset(
        &mut self,
        mask: &Tensor<1, Bool>,
        done_vec: &[bool],
        fell_flags: Option<&[bool]>,
        reset_key: Key,
    ) -> Result<ObsBatch> {
        if !done_vec.iter().any(|&d| d) {
            return Ok(self.obs_batch_from_buffers());
        }
        let cur_xy = read_xy(&self.state.qpos)?;
        let fell_owned;
        let fell_slice = match fell_flags {
            Some(f) => f,
            None => {
                let (term, _) = self
                    .task
                    .ends_with_sensors(&self.state, Some(&self.sensor_state.readings))?;
                fell_owned = bool_vec(&term)?;
                &fell_owned
            }
        };
        let mut completed = Vec::new();
        for (w, &is_done) in done_vec.iter().enumerate() {
            if is_done {
                let dx = cur_xy[w][0] - self.episode_spawn_xy[w][0];
                let dy = cur_xy[w][1] - self.episode_spawn_xy[w][1];
                completed.push((
                    w,
                    EpisodeTerrainStats {
                        distance_traveled: (dx * dx + dy * dy).sqrt(),
                        commanded_distance: self.episode_cmd_dist[w],
                        fell: fell_slice.get(w).copied().unwrap_or(false),
                    },
                ));
            }
        }
        if !completed.is_empty() {
            self.curriculum.on_episode_end(&completed);
        }

        let mut fresh_state = self
            .task
            .reset(self.num_envs, self.mode, reset_key.child(0))?;
        fresh_state.qpos =
            apply_curriculum_spawns(&self.task, &self.curriculum, &fresh_state.qpos)?;
        if let Some(scaled) = scale_commands(self.mode, &self.curriculum, &fresh_state.commands) {
            fresh_state.commands = scaled;
        }
        let fresh_action = self.actions.reset(self.num_envs, reset_key.child(1))?;
        let fresh_sensor = self.sensors.reset(
            &fresh_state.qpos,
            &fresh_state.qvel,
            self.mode,
            reset_key.child(2),
        )?;

        self.state = splice_velocity_state(mask, done_vec, &fresh_state, self.state.clone());
        self.action_state = self
            .actions
            .splice(mask, &fresh_action, self.action_state.clone())?;
        self.sensor_state = self
            .sensors
            .splice(mask, &fresh_sensor, self.sensor_state.clone())?;

        if let Some(fresh_dr) = sample_dr(
            &self.task,
            &self.curriculum,
            self.num_envs,
            self.mode,
            reset_key.child(3),
        )? {
            match &mut self.dr {
                Some(cur_dr) => {
                    cur_dr.params = splice_tensor_2(mask, &fresh_dr.params, cur_dr.params.clone());
                }
                None => self.dr = Some(fresh_dr),
            }
        } else {
            self.dr = None;
        }

        let fresh_xy = read_xy(&fresh_state.qpos)?;
        for (w, &is_done) in done_vec.iter().enumerate() {
            if is_done {
                self.episode_spawn_xy[w] = fresh_xy[w];
                self.episode_cmd_dist[w] = 0.0;
            }
        }

        let obs = self.task.observe_with_sensors(
            &self.state,
            Some(&self.sensor_state.readings),
            self.mode,
            reset_key.child(4),
        )?;
        let (pol_len, crit_len) = self.history_lens();
        let fresh_policy = ObsHistory::reset(obs.policy, pol_len)?;
        let fresh_critic = ObsHistory::reset(obs.critic, crit_len)?;
        self.policy_history = self.policy_history.splice(mask, &fresh_policy);
        self.critic_history = self.critic_history.splice(mask, &fresh_critic);
        Ok(self.obs_batch_from_buffers())
    }

    fn record_step_metrics(
        &mut self,
        next_state: &VelocityState,
        next_sensor_state: &SensorState,
        actions: &Tensor<2>,
        reward_terms: BTreeMap<String, f64>,
    ) -> Result<BTreeMap<String, f64>> {
        let (v_body, wz) = self.task.base_velocity_2d(next_state);
        let cmd_xy = part(&next_state.commands, 0, 2);
        let cmd_wz = part(&next_state.commands, 2, 1).squeeze_dim::<1>(1);
        let lin_vel_err = f64::from(
            (v_body - cmd_xy)
                .square()
                .sum_dim(1)
                .sqrt()
                .mean()
                .inner()
                .into_scalar::<f32>(),
        );
        let ang_vel_err = f64::from((wz - cmd_wz).abs().mean().inner().into_scalar::<f32>());
        let root_h = self.task.root_height_above_ground(next_state);
        let root_height_mean = f64::from(root_h.clone().mean().inner().into_scalar::<f32>());
        let root_height_max = f64::from(root_h.max().inner().into_scalar::<f32>());
        let jump_active_frac = if self.task.has_jump() {
            Some(f64::from(
                part(&next_state.jump_state, 0, 1)
                    .mean()
                    .inner()
                    .into_scalar::<f32>(),
            ))
        } else {
            None
        };
        let action_rate_sq = f64::from(
            (actions.clone() - self.state.previous.clone())
                .square()
                .mean()
                .inner()
                .into_scalar::<f32>(),
        );
        let (contact_force_mean, contact_frac, feet_air_time_mean) =
            if let Some(c) = &next_sensor_state.readings.contact {
                (
                    Some(f64::from(
                        c.forces.clone().mean().inner().into_scalar::<f32>(),
                    )),
                    Some(f64::from(
                        c.in_contact.clone().mean().inner().into_scalar::<f32>(),
                    )),
                    Some(f64::from(
                        c.air_time.clone().mean().inner().into_scalar::<f32>(),
                    )),
                )
            } else {
                (None, None, None)
            };

        let sample = StepMetricSample {
            reward_terms,
            lin_vel_err: Some(lin_vel_err),
            ang_vel_err: Some(ang_vel_err),
            contact_force_mean,
            contact_frac,
            feet_air_time_mean,
            root_height_mean: Some(root_height_mean),
            root_height_max: Some(root_height_max),
            jump_active_frac,
            action_rate_sq: Some(action_rate_sq),
            curriculum: Some(self.curriculum.snapshot()),
        };
        self.metrics.record(&sample);
        Ok(self.metrics.summary())
    }

    fn finish_step(
        &mut self,
        actions: &Tensor<2>,
        next_action_state: ActionState,
        step_res: StepResult,
        step_key: Key,
    ) -> Result<(StepOutput, SensorReadings)> {
        let next_state = self.task.advance(
            &self.state,
            actions,
            (
                step_res.state.qpos,
                step_res.state.qvel,
                step_res.state.warm,
            ),
        )?;
        let next_sensor_state = self.sensors.update(
            &self.sensor_state,
            &next_state.qpos,
            &next_state.qvel,
            Some(&step_res.contact_forces),
            self.mode,
            step_key.child(0),
        )?;
        let next_sensor_readings = detach_sensor_readings(&next_sensor_state.readings);
        let (reward, reward_terms) = self.task.reward_with_curriculum_and_sensors(
            &self.state,
            &next_state,
            actions,
            Some(&self.curriculum),
            Some(&next_sensor_state.readings),
        )?;
        let (terminated, truncated) = self
            .task
            .ends_with_sensors(&next_state, Some(&next_sensor_state.readings))?;

        let dt = self.task.env_cfg().sim.control_dt as f32;
        let cmd_flat = part(&next_state.commands, 0, 2)
            .try_into_data()?
            .try_into_vec_as::<f32>()?;
        for (w, dist) in self.episode_cmd_dist.iter_mut().enumerate() {
            let vx = cmd_flat[w * 2];
            let vy = cmd_flat[w * 2 + 1];
            *dist += (vx * vx + vy * vy).sqrt() * dt;
        }

        let metrics =
            self.record_step_metrics(&next_state, &next_sensor_state, actions, reward_terms)?;
        self.state = next_state;
        self.action_state = next_action_state;
        self.sensor_state = next_sensor_state;

        let done = terminated.clone().bool_or(truncated.clone());
        if self.mode == Mode::Train {
            let cmd_before = self.state.commands.clone();
            let mut next =
                self.task
                    .resample_commands(self.state.clone(), &done, step_key.child(1))?;
            if let Some(scaled) = scale_commands(self.mode, &self.curriculum, &next.commands) {
                let changed = next.commands.clone().not_equal(cmd_before);
                next.commands = next.commands.mask_where(changed, scaled);
            }
            self.state = self
                .task
                .apply_interval_events(next, &done, step_key.child(2))?;
        }

        let done_vec = bool_vec(&done)?;
        let term_vec = bool_vec(&terminated)?;
        let VelocityObs { policy, critic } = self.task.observe_with_sensors(
            &self.state,
            Some(&self.sensor_state.readings),
            self.mode,
            step_key.child(4),
        )?;
        self.policy_history = self.policy_history.push(policy);
        self.critic_history = self.critic_history.push(critic);
        let obs = if done_vec.iter().any(|&d| d) {
            self.apply_masked_reset(&done, &done_vec, Some(&term_vec), step_key.child(3))?
        } else {
            self.obs_batch_from_buffers()
        };

        Ok((
            StepOutput {
                obs,
                reward,
                terminated,
                truncated,
                metrics,
            },
            next_sensor_readings,
        ))
    }
}

impl<B: PhysicsBackend> VecEnv for VelocityEnv<B> {
    fn num_envs(&self) -> usize {
        self.num_envs
    }

    fn obs_spec(&self) -> &ObsGroupsSpec {
        self.task.obs_spec()
    }

    fn action_spec(&self) -> &ActionSpec {
        self.task.action_spec()
    }

    fn reset(&mut self, env_mask: Option<&Tensor<1, Bool>>) -> nabla_env::Result<ObsBatch> {
        self.reset_epoch = self.reset_epoch.wrapping_add(1);
        let reset_key = epoch_key(self.seed, 1000, self.reset_epoch);
        match env_mask {
            None => self.reset_all(reset_key).map_err(env_err),
            Some(mask) => {
                let done_vec = bool_vec(mask).map_err(env_err)?;
                self.apply_masked_reset(mask, &done_vec, None, reset_key)
                    .map_err(env_err)
            }
        }
    }

    fn step(&mut self, actions: &Tensor<2>) -> nabla_env::Result<StepOutput> {
        self.step_count = self.step_count.wrapping_add(1);
        let step_key = epoch_key(self.seed, 2000, self.step_count);
        let domain = Domain {
            friction: self.state.friction.clone(),
            com: self.state.com.clone(),
        };
        let phys = Physics {
            qpos: self.state.qpos.clone(),
            qvel: self.state.qvel.clone(),
            warm: self.state.warm.clone(),
        };
        let (ctrl, next_action_state) = self
            .actions
            .process(&self.action_state, actions)
            .map_err(env_err)?;
        let step_res = self
            .backend
            .forward_with_dr(&phys, &ctrl, &domain, self.dr.as_ref())
            .map_err(env_err)?;
        let (out, _) = self
            .finish_step(actions, next_action_state, step_res, step_key)
            .map_err(env_err)?;
        Ok(out)
    }

    fn update_curriculum(&mut self, update_idx: u64, mean_lin_vel_err: f32) -> CurriculumSnapshot {
        self.curriculum.on_update(update_idx, mean_lin_vel_err)
    }

    fn drain_metrics(&mut self) -> BTreeMap<String, f64> {
        self.metrics.drain()
    }
}

impl<B: PhysicsBackend> DiffVecEnv for VelocityEnv<B> {
    type Tape = VelocityEnvTape<B::Tape>;

    fn step_diff(&mut self, actions: &Tensor<2>) -> nabla_env::Result<(StepOutput, Self::Tape)> {
        self.step_count = self.step_count.wrapping_add(1);
        let step_key = epoch_key(self.seed, 2000, self.step_count);
        let prev_state = self.state.clone();
        let prev_action_state = self.action_state.clone();
        let prev_sensor_state = self.sensor_state.clone();
        let dr = self.dr.clone();
        let domain = Domain {
            friction: prev_state.friction.clone(),
            com: prev_state.com.clone(),
        };
        let phys = Physics {
            qpos: prev_state.qpos.clone(),
            qvel: prev_state.qvel.clone(),
            warm: prev_state.warm.clone(),
        };
        let (ctrl, next_action_state) = self
            .actions
            .process(&prev_action_state, actions)
            .map_err(env_err)?;
        let (step_res, physics_tape) = self
            .backend
            .step_with_dr(&phys, &ctrl, &domain, dr.as_ref())
            .map_err(env_err)?;
        let reached = step_res.state.clone();
        let (out, next_sensor_readings) = self
            .finish_step(actions, next_action_state, step_res, step_key)
            .map_err(env_err)?;
        let tape = VelocityEnvTape {
            prev_state,
            prev_action_state,
            prev_sensor_state,
            next_sensor_readings,
            raw_action: actions.clone(),
            reached,
            physics_tape,
            dr,
            step_key,
        };
        Ok((out, tape))
    }

    fn step_vjp(&self, tape: &Self::Tape, grads: &StepGrads) -> nabla_env::Result<Tensor<2>> {
        let a = leaf(&tape.raw_action);
        let q = leaf(&tape.reached.qpos);
        let v = leaf(&tape.reached.qvel);
        let next = self
            .task
            .advance(
                &tape.prev_state,
                &a,
                (q.clone(), v.clone(), tape.reached.warm.clone()),
            )
            .map_err(env_err)?;
        let (rew, _) = self
            .task
            .reward_with_curriculum_and_sensors(
                &tape.prev_state,
                &next,
                &a,
                Some(&self.curriculum),
                Some(&tape.next_sensor_readings),
            )
            .map_err(env_err)?;
        let mut objective = dot(rew, grads.d_reward.clone().inner())
            + (a.clone().sum() + q.clone().sum() + v.clone().sum()) * 0.0;

        let (pol_len, crit_len) = self.history_lens();
        if let Some(d_pol) = grads.d_obs.get("policy") {
            let pol = self
                .task
                .policy_obs_with_sensors(
                    &next,
                    Some(&tape.next_sensor_readings),
                    self.mode,
                    tape.step_key.child(4),
                )
                .map_err(env_err)?;
            let d_pol_newest = newest_grad_slice(d_pol, pol_len, self.task.policy_frame_dim());
            objective = objective + dot(pol, d_pol_newest.inner());
        }
        if let Some(d_crit) = grads.d_obs.get("critic") {
            let crit = self
                .task
                .critic_obs_with_sensors(&next, Some(&tape.next_sensor_readings))
                .map_err(env_err)?;
            let d_crit_newest = newest_grad_slice(d_crit, crit_len, self.task.critic_frame_dim());
            objective = objective + dot(crit, d_crit_newest.inner());
        }

        let direct = objective.backward();
        let d_qpos = gradient(&q, &direct);
        let d_qvel = gradient(&v, &direct);
        let d_action_direct = gradient(&a, &direct);

        let domain = Domain {
            friction: tape.prev_state.friction.clone(),
            com: tape.prev_state.com.clone(),
        };
        let (_dq_in, _dv_in, d_ctrl) = self
            .backend
            .vjp_with_dr(
                &tape.physics_tape,
                &domain,
                tape.dr.as_ref(),
                &d_qpos,
                &d_qvel,
            )
            .map_err(env_err)?;

        let a_ctrl = leaf(&tape.raw_action);
        let (ctrl, _) = self
            .actions
            .process(&tape.prev_action_state, &a_ctrl)
            .map_err(env_err)?;
        let ctrl_grads = (dot(ctrl, d_ctrl.inner()) + a_ctrl.clone().sum() * 0.0).backward();
        Ok(d_action_direct + gradient(&a_ctrl, &ctrl_grads))
    }
}

/// Tape recorded by [`TrackingEnv::step_diff`] for [`DiffVecEnv::step_vjp`].
pub struct TrackingEnvTape<T> {
    pub prev_state: TrackingState,
    pub raw_action: Tensor<2>,
    pub reached: Physics,
    pub physics_tape: T,
    pub step_key: Key,
}

/// Manager-based vectorized motion-tracking environment implementing [`VecEnv`] + [`DiffVecEnv`].
pub struct TrackingEnv<B: PhysicsBackend> {
    pub backend: B,
    pub task: TrackingTask,
    pub obs_spec: ObsGroupsSpec,
    pub action_spec: ActionSpec,
    pub state: TrackingState,
    pub mode: Mode,
    pub num_envs: usize,
    pub seed: u64,
    pub step_count: u64,
    pub starts: Vec<u32>,
    reset_epoch: u64,
}

impl<B: PhysicsBackend> TrackingEnv<B> {
    pub fn new(
        backend: B,
        task: TrackingTask,
        starts: &[u32],
        mode: Mode,
        seed: u64,
    ) -> Result<Self> {
        let model = task.model();
        let obs_spec = ObsGroupsSpec {
            groups: vec![
                nabla_env::ObsGroupSpec {
                    name: "history".into(),
                    dim: model.history_dim(),
                    history_len: 10,
                },
                nabla_env::ObsGroupSpec {
                    name: "goal".into(),
                    dim: model.goal_dim(),
                    history_len: 10,
                },
                nabla_env::ObsGroupSpec {
                    name: "critic".into(),
                    dim: model.critic_dim(),
                    history_len: 1,
                },
            ],
        };
        let action_spec = ActionSpec {
            dim: model.joints(),
        };
        let state = task.reset(starts, mode, Key::seed(seed))?;
        Ok(Self {
            backend,
            task,
            obs_spec,
            action_spec,
            state,
            mode,
            num_envs: starts.len(),
            seed,
            step_count: 0,
            starts: starts.to_vec(),
            reset_epoch: 0,
        })
    }

    fn observe_batch(&self, key: Key) -> Result<ObsBatch> {
        let obs = self.task.observe(&self.state, self.mode, key)?;
        let mut batch = BTreeMap::new();
        batch.insert("history".into(), obs.history);
        batch.insert("goal".into(), obs.goal);
        batch.insert("critic".into(), obs.critic);
        Ok(batch)
    }

    fn finish_step(
        &mut self,
        actions: &Tensor<2>,
        step_res: StepResult,
        step_key: Key,
    ) -> Result<StepOutput> {
        let next = self.task.advance(
            &self.state,
            actions,
            (
                step_res.state.qpos,
                step_res.state.qvel,
                step_res.state.warm,
            ),
            self.mode,
        )?;
        let reward =
            self.task.reward(&self.state, &next, actions)?.total()? + self.task.penalty(&next)?;
        let (terminated, clip_truncated) = self.task.ends(&next)?;
        let max_steps = self.task.max_episode_steps();
        let timeout = Tensor::from_data(
            TensorData::new(
                next.steps.iter().map(|&s| s >= max_steps).collect(),
                [next.steps.len()],
            ),
            &next.qpos.device(),
        );
        let truncated = clip_truncated.bool_or(timeout);
        let done = terminated.clone().bool_or(truncated.clone());

        self.state = if self.mode == Mode::Train {
            self.task
                .apply_interval_events(next, &done, step_key.child(1))?
        } else {
            next
        };

        let done_vec = bool_vec(&done)?;
        if done_vec.iter().any(|&d| d) {
            let fresh = self
                .task
                .reset(&self.starts, self.mode, step_key.child(2))?;
            self.state = splice_tracking_state(&done, &done_vec, &fresh, self.state.clone());
        }

        let obs = self.observe_batch(step_key.child(4))?;
        Ok(StepOutput {
            obs,
            reward,
            terminated,
            truncated,
            metrics: BTreeMap::new(),
        })
    }
}

impl<B: PhysicsBackend> VecEnv for TrackingEnv<B> {
    fn num_envs(&self) -> usize {
        self.num_envs
    }

    fn obs_spec(&self) -> &ObsGroupsSpec {
        &self.obs_spec
    }

    fn action_spec(&self) -> &ActionSpec {
        &self.action_spec
    }

    fn reset(&mut self, env_mask: Option<&Tensor<1, Bool>>) -> nabla_env::Result<ObsBatch> {
        self.reset_epoch = self.reset_epoch.wrapping_add(1);
        let reset_key = epoch_key(self.seed, 3000, self.reset_epoch);
        match env_mask {
            None => {
                self.state = self
                    .task
                    .reset(&self.starts, self.mode, reset_key)
                    .map_err(env_err)?;
            }
            Some(mask) => {
                let done_vec = bool_vec(mask).map_err(env_err)?;
                if done_vec.iter().any(|&d| d) {
                    let fresh = self
                        .task
                        .reset(&self.starts, self.mode, reset_key)
                        .map_err(env_err)?;
                    self.state = splice_tracking_state(mask, &done_vec, &fresh, self.state.clone());
                }
            }
        }
        self.observe_batch(reset_key.child(1)).map_err(env_err)
    }

    fn step(&mut self, actions: &Tensor<2>) -> nabla_env::Result<StepOutput> {
        self.step_count = self.step_count.wrapping_add(1);
        let step_key = epoch_key(self.seed, 4000, self.step_count);
        let domain = Domain {
            friction: self.state.friction.clone(),
            com: self.state.com.clone(),
        };
        let phys = Physics {
            qpos: self.state.qpos.clone(),
            qvel: self.state.qvel.clone(),
            warm: self.state.warm.clone(),
        };
        let ctrl = self.task.control(&self.state, actions).map_err(env_err)?;
        let step_res = self
            .backend
            .forward_with_dr(&phys, &ctrl, &domain, None)
            .map_err(env_err)?;
        self.finish_step(actions, step_res, step_key)
            .map_err(env_err)
    }
}

impl<B: PhysicsBackend> DiffVecEnv for TrackingEnv<B> {
    type Tape = TrackingEnvTape<B::Tape>;

    fn step_diff(&mut self, actions: &Tensor<2>) -> nabla_env::Result<(StepOutput, Self::Tape)> {
        self.step_count = self.step_count.wrapping_add(1);
        let step_key = epoch_key(self.seed, 4000, self.step_count);
        let prev_state = self.state.clone();
        let domain = Domain {
            friction: prev_state.friction.clone(),
            com: prev_state.com.clone(),
        };
        let phys = Physics {
            qpos: prev_state.qpos.clone(),
            qvel: prev_state.qvel.clone(),
            warm: prev_state.warm.clone(),
        };
        let ctrl = self.task.control(&prev_state, actions).map_err(env_err)?;
        let (step_res, physics_tape) = self
            .backend
            .step_with_dr(&phys, &ctrl, &domain, None)
            .map_err(env_err)?;
        let reached = step_res.state.clone();
        let out = self
            .finish_step(actions, step_res, step_key)
            .map_err(env_err)?;
        let tape = TrackingEnvTape {
            prev_state,
            raw_action: actions.clone(),
            reached,
            physics_tape,
            step_key,
        };
        Ok((out, tape))
    }

    fn step_vjp(&self, tape: &Self::Tape, grads: &StepGrads) -> nabla_env::Result<Tensor<2>> {
        let a = leaf(&tape.raw_action);
        let q = leaf(&tape.reached.qpos);
        let v = leaf(&tape.reached.qvel);
        let next = self
            .task
            .advance(
                &tape.prev_state,
                &a,
                (q.clone(), v.clone(), tape.reached.warm.clone()),
                self.mode,
            )
            .map_err(env_err)?;
        let rew = self
            .task
            .reward(&tape.prev_state, &next, &a)
            .map_err(env_err)?
            .total()
            .map_err(env_err)?
            + self.task.penalty(&next).map_err(env_err)?;

        let mut objective = dot(rew, grads.d_reward.clone().inner())
            + (a.clone().sum() + q.clone().sum() + v.clone().sum()) * 0.0;

        if grads.d_obs.contains_key("history")
            || grads.d_obs.contains_key("goal")
            || grads.d_obs.contains_key("critic")
        {
            let obs = self
                .task
                .observe(&next, self.mode, tape.step_key.child(4))
                .map_err(env_err)?;
            if let Some(d_hist) = grads.d_obs.get("history") {
                objective = objective + dot(obs.history, d_hist.clone().inner());
            }
            if let Some(d_goal) = grads.d_obs.get("goal") {
                objective = objective + dot(obs.goal, d_goal.clone().inner());
            }
            if let Some(d_crit) = grads.d_obs.get("critic") {
                objective = objective + dot(obs.critic, d_crit.clone().inner());
            }
        }

        let direct = objective.backward();
        let d_qpos = gradient(&q, &direct);
        let d_qvel = gradient(&v, &direct);
        let d_action_direct = gradient(&a, &direct);

        let domain = Domain {
            friction: tape.prev_state.friction.clone(),
            com: tape.prev_state.com.clone(),
        };
        let (_dq_in, _dv_in, d_ctrl) = self
            .backend
            .vjp_with_dr(&tape.physics_tape, &domain, None, &d_qpos, &d_qvel)
            .map_err(env_err)?;

        let a_ctrl = leaf(&tape.raw_action);
        let ctrl = self
            .task
            .control(&tape.prev_state, &a_ctrl)
            .map_err(env_err)?;
        let ctrl_grads = (dot(ctrl, d_ctrl.inner()) + a_ctrl.clone().sum() * 0.0).backward();
        Ok(d_action_direct + gradient(&a_ctrl, &ctrl_grads))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Model;
    use crate::fixture::fixture;
    use burn::tensor::Device;
    use nabla_env::ManagerBasedRlEnvCfg;

    #[derive(Clone)]
    struct MockLinearTape {
        w_ctrl: Tensor<2>,
        a_qv: Tensor<2>,
        motor_scale: Option<Tensor<2>>,
    }

    #[derive(Clone, Copy)]
    struct MockPhysicsBackend {
        dt: f32,
        vel_decay: f32,
    }

    impl MockPhysicsBackend {
        fn build_mats(
            nq: usize,
            nv: usize,
            nu: usize,
            dt: f32,
            device: &Device,
        ) -> (Tensor<2>, Tensor<2>) {
            let mut w = vec![0.0f32; nu * nv];
            for u in 0..nu {
                let j = u % (nv - 6).max(1);
                w[u * nv + 6 + j] = 0.25;
                // Couple actuator torques subtly into root linear/angular velocity.
                w[u * nv] = 0.015 * if u % 2 == 0 { 1.0 } else { -0.5 };
                w[u * nv + 1] = 0.01 * if u % 3 == 0 { 1.0 } else { -0.4 };
                w[u * nv + 5] = 0.02 * if u % 2 == 0 { 1.0 } else { -1.0 };
            }
            let mut a = vec![0.0f32; nv * nq];
            for c in 0..3.min(nv).min(nq) {
                a[c * nq + c] = dt;
            }
            let nj = (nv.saturating_sub(6)).min(nq.saturating_sub(7));
            for j in 0..nj {
                a[(6 + j) * nq + 7 + j] = dt;
            }
            (
                Tensor::from_data(TensorData::new(w, [nu, nv]), device),
                Tensor::from_data(TensorData::new(a, [nv, nq]), device),
            )
        }
    }

    impl PhysicsBackend for MockPhysicsBackend {
        type Tape = MockLinearTape;

        fn forward_with_dr(
            &self,
            state: &Physics,
            ctrl: &Tensor<2>,
            domain: &Domain,
            dr: Option<&PhysicsDr>,
        ) -> Result<StepResult> {
            let (res, _) = self.step_with_dr(state, ctrl, domain, dr)?;
            Ok(res)
        }

        fn step_with_dr(
            &self,
            state: &Physics,
            ctrl: &Tensor<2>,
            _domain: &Domain,
            dr: Option<&PhysicsDr>,
        ) -> Result<(StepResult, Self::Tape)> {
            let [n, nq] = state.qpos.dims();
            let [_, nv] = state.qvel.dims();
            let [_, nu] = ctrl.dims();
            let device = ctrl.device();
            let (w_ctrl, a_qv) = Self::build_mats(nq, nv, nu, self.dt, &device);
            let motor_scale = dr.map(|d| part(&d.params, 3, 1));
            let eff_ctrl = match &motor_scale {
                Some(s) => ctrl.clone() * s.clone(),
                None => ctrl.clone(),
            };
            let qvel_next =
                state.qvel.clone() * f64::from(self.vel_decay) + eff_ctrl.matmul(w_ctrl.clone());
            let qpos_next = state.qpos.clone() + qvel_next.clone().matmul(a_qv.clone());
            Ok((
                StepResult {
                    state: Physics {
                        qpos: qpos_next,
                        qvel: qvel_next,
                        warm: state.warm.clone(),
                    },
                    contact_forces: Tensor::ones([n, 2], &device),
                },
                MockLinearTape {
                    w_ctrl,
                    a_qv,
                    motor_scale,
                },
            ))
        }

        fn vjp_with_dr(
            &self,
            tape: &Self::Tape,
            _domain: &Domain,
            _dr: Option<&PhysicsDr>,
            dq_out: &Tensor<2>,
            dv_out: &Tensor<2>,
        ) -> Result<(Tensor<2>, Tensor<2>, Tensor<2>)> {
            let dv_total = dv_out.clone() + dq_out.clone().matmul(tape.a_qv.clone().transpose());
            let dq_in = dq_out.clone();
            let dv_in = dv_total.clone() * f64::from(self.vel_decay);
            let mut d_ctrl = dv_total.matmul(tape.w_ctrl.clone().transpose());
            if let Some(s) = &tape.motor_scale {
                d_ctrl = d_ctrl * s.clone();
            }
            Ok((dq_in, dv_in, d_ctrl))
        }
    }

    fn floats<const D: usize>(t: Tensor<D>) -> Result<Vec<f32>> {
        Ok(t.try_into_data()?.try_into_vec_as::<f32>()?)
    }

    fn deterministic_weights(shape: [usize; 2], scale: f32, device: &Device) -> Tensor<2> {
        let count = shape[0] * shape[1];
        let vals: Vec<f32> = (0..count)
            .map(|i| (((i * 17 + 5) % 19) as f32 - 9.0) * 0.1 * scale)
            .collect();
        Tensor::from_data(TensorData::new(vals, shape), device)
    }

    #[test]
    fn velocity_env_reset_step_and_vjp_match_finite_differences() -> Result<()> {
        let d = Device::flex();
        let model = Model::new()?;
        let cfg = ManagerBasedRlEnvCfg::velocity_flat().into_play();
        let task = VelocityTask::from_model_with_cfg(model, cfg, &d)?;
        let backend = MockPhysicsBackend {
            dt: 0.02,
            vel_decay: 0.95,
        };
        let mut env = VelocityEnv::new(backend, task, 2, Mode::Eval, 7)?;
        let init_obs = env
            .reset(None)
            .map_err(|e| crate::Error::Invalid(e.to_string()))?;
        let pol_dim = env.task.policy_dim();
        let crit_dim = env.task.critic_dim();
        let act_dim = env.action_spec().dim;
        assert_eq!(init_obs["policy"].dims(), [2, pol_dim]);
        assert_eq!(init_obs["critic"].dims(), [2, crit_dim]);

        // Verify partial reset via mask and step() advance.
        let zero_act = Tensor::zeros([2, act_dim], &d);
        let step_out = env
            .step(&zero_act)
            .map_err(|e| crate::Error::Invalid(e.to_string()))?;
        assert_eq!(step_out.reward.dims(), [2]);
        assert_eq!(env.state.steps, vec![1, 1]);
        let mask = Tensor::from_data(TensorData::new(vec![true, false], [2]), &d);
        let masked_obs = env
            .reset(Some(&mask))
            .map_err(|e| crate::Error::Invalid(e.to_string()))?;
        assert_eq!(masked_obs["policy"].dims(), [2, pol_dim]);
        assert_eq!(env.state.steps, vec![0, 1]);
        let _ = env.update_curriculum(1, 0.25);
        let _ = env.drain_metrics();

        // Snapshot clean state via reset(None) and verify step_diff + step_vjp vs finite differences.
        let _ = env
            .reset(None)
            .map_err(|e| crate::Error::Invalid(e.to_string()))?;
        let saved_state = env.state.clone();
        let saved_action_state = env.action_state.clone();
        let saved_sensor_state = env.sensor_state.clone();
        let saved_step_count = env.step_count;

        let actions_vec: Vec<f32> = (0..2 * act_dim)
            .map(|i| ((i as f32) * 0.37).sin() * 0.15)
            .collect();
        let actions = Tensor::from_data(TensorData::new(actions_vec.clone(), [2, act_dim]), &d);

        let w_pol = deterministic_weights([2, pol_dim], 0.25, &d);
        let w_crit = deterministic_weights([2, crit_dim], 0.15, &d);
        let w_rew = Tensor::from_data(TensorData::new(vec![1.2f32, -0.7], [2]), &d);

        let (diff_out, tape) = env
            .step_diff(&actions)
            .map_err(|e| crate::Error::Invalid(e.to_string()))?;
        assert_eq!(floats(diff_out.terminated.clone().float())?, vec![0.0, 0.0]);
        assert_eq!(floats(diff_out.truncated.clone().float())?, vec![0.0, 0.0]);

        let mut d_obs = BTreeMap::new();
        d_obs.insert("policy".into(), w_pol.clone());
        d_obs.insert("critic".into(), w_crit.clone());
        let grads = StepGrads {
            d_obs,
            d_reward: w_rew.clone(),
        };
        let analytic = floats(
            env.step_vjp(&tape, &grads)
                .map_err(|e| crate::Error::Invalid(e.to_string()))?,
        )?;
        assert!(analytic.iter().all(|v| v.is_finite()));

        let eval_obj = |a_vec: Vec<f32>| -> Result<f32> {
            let mut probe = VelocityEnv::new(
                backend,
                VelocityTask::from_model_with_cfg(
                    Model::new()?,
                    ManagerBasedRlEnvCfg::velocity_flat().into_play(),
                    &d,
                )?,
                2,
                Mode::Eval,
                7,
            )?;
            probe.state = saved_state.clone();
            probe.action_state = saved_action_state.clone();
            probe.sensor_state = saved_sensor_state.clone();
            probe.step_count = saved_step_count;
            let a_t = Tensor::from_data(TensorData::new(a_vec, [2, act_dim]), &d);
            let out = probe
                .step(&a_t)
                .map_err(|e| crate::Error::Invalid(e.to_string()))?;
            let scalar = (out.obs["policy"].clone() * w_pol.clone()).sum()
                + (out.obs["critic"].clone() * w_crit.clone()).sum()
                + (out.reward * w_rew.clone()).sum();
            Ok(scalar.into_scalar::<f32>())
        };

        let eps = 1e-3f32;
        for idx in [0usize, 3, 12, act_dim + 2, act_dim + 15] {
            let mut ap = actions_vec.clone();
            let mut am = actions_vec.clone();
            ap[idx] += eps;
            am[idx] -= eps;
            let fd = (eval_obj(ap)? - eval_obj(am)?) / (2.0 * eps);
            assert!(
                (analytic[idx] - fd).abs() < 5e-3,
                "VelocityEnv step_vjp[{idx}] analytic={} fd={fd}",
                analytic[idx]
            );
        }
        Ok(())
    }

    #[test]
    fn tracking_env_reset_step_and_vjp_match_finite_differences() -> Result<()> {
        let d = Device::flex();
        let lib = fixture(&d)?;
        let model = Model::new()?;
        let cfg = ManagerBasedRlEnvCfg::humanoid_mimic_flat().into_play();
        let task = TrackingTask::from_model_with_cfg(lib, model, cfg, &d)?;
        let backend = MockPhysicsBackend {
            dt: 0.02,
            vel_decay: 0.95,
        };
        let starts = [2u32, 5];
        let mut env = TrackingEnv::new(backend, task, &starts, Mode::Eval, 13)?;
        let init_obs = env
            .reset(None)
            .map_err(|e| crate::Error::Invalid(e.to_string()))?;
        let hist_dim = env
            .obs_spec()
            .get("history")
            .ok_or(crate::Error::Invalid("missing history".into()))?
            .dim;
        let goal_dim = env
            .obs_spec()
            .get("goal")
            .ok_or(crate::Error::Invalid("missing goal".into()))?
            .dim;
        let crit_dim = env
            .obs_spec()
            .get("critic")
            .ok_or(crate::Error::Invalid("missing critic".into()))?
            .dim;
        let act_dim = env.action_spec().dim;
        assert_eq!(init_obs["history"].dims(), [2, hist_dim]);
        assert_eq!(init_obs["goal"].dims(), [2, goal_dim]);
        assert_eq!(init_obs["critic"].dims(), [2, crit_dim]);

        // Verify partial reset via mask and step() advance.
        let zero_act = Tensor::zeros([2, act_dim], &d);
        let step_out = env
            .step(&zero_act)
            .map_err(|e| crate::Error::Invalid(e.to_string()))?;
        assert_eq!(step_out.reward.dims(), [2]);
        assert_eq!(env.state.steps, vec![1, 1]);
        let mask = Tensor::from_data(TensorData::new(vec![false, true], [2]), &d);
        let _ = env
            .reset(Some(&mask))
            .map_err(|e| crate::Error::Invalid(e.to_string()))?;
        assert_eq!(env.state.steps, vec![1, 0]);

        let _ = env
            .reset(None)
            .map_err(|e| crate::Error::Invalid(e.to_string()))?;
        let saved_state = env.state.clone();
        let saved_step_count = env.step_count;

        let actions_vec: Vec<f32> = (0..2 * act_dim)
            .map(|i| ((i as f32) * 0.29).cos() * 0.08)
            .collect();
        let actions = Tensor::from_data(TensorData::new(actions_vec.clone(), [2, act_dim]), &d);

        let w_hist = deterministic_weights([2, hist_dim], 0.05, &d);
        let w_goal = deterministic_weights([2, goal_dim], 0.05, &d);
        let w_crit = deterministic_weights([2, crit_dim], 0.05, &d);
        let w_rew = Tensor::from_data(TensorData::new(vec![1.0f32, 0.6], [2]), &d);

        let (diff_out, tape) = env
            .step_diff(&actions)
            .map_err(|e| crate::Error::Invalid(e.to_string()))?;
        assert_eq!(floats(diff_out.terminated.clone().float())?, vec![0.0, 0.0]);
        assert_eq!(floats(diff_out.truncated.clone().float())?, vec![0.0, 0.0]);

        let mut d_obs = BTreeMap::new();
        d_obs.insert("history".into(), w_hist.clone());
        d_obs.insert("goal".into(), w_goal.clone());
        d_obs.insert("critic".into(), w_crit.clone());
        let grads = StepGrads {
            d_obs,
            d_reward: w_rew.clone(),
        };
        let analytic = floats(
            env.step_vjp(&tape, &grads)
                .map_err(|e| crate::Error::Invalid(e.to_string()))?,
        )?;
        assert!(analytic.iter().all(|v| v.is_finite()));

        let eval_obj = |a_vec: Vec<f32>| -> Result<f32> {
            let mut probe = TrackingEnv::new(
                backend,
                TrackingTask::from_model_with_cfg(
                    fixture(&d)?,
                    Model::new()?,
                    ManagerBasedRlEnvCfg::humanoid_mimic_flat().into_play(),
                    &d,
                )?,
                &starts,
                Mode::Eval,
                13,
            )?;
            probe.state = saved_state.clone();
            probe.step_count = saved_step_count;
            let a_t = Tensor::from_data(TensorData::new(a_vec, [2, act_dim]), &d);
            let out = probe
                .step(&a_t)
                .map_err(|e| crate::Error::Invalid(e.to_string()))?;
            let scalar = (out.obs["history"].clone() * w_hist.clone()).sum()
                + (out.obs["goal"].clone() * w_goal.clone()).sum()
                + (out.obs["critic"].clone() * w_crit.clone()).sum()
                + (out.reward * w_rew.clone()).sum();
            Ok(scalar.into_scalar::<f32>())
        };

        let eps = 1e-3f32;
        for idx in [0usize, 4, 14, act_dim + 3, act_dim + 18] {
            let mut ap = actions_vec.clone();
            let mut am = actions_vec.clone();
            ap[idx] += eps;
            am[idx] -= eps;
            let fd = (eval_obj(ap)? - eval_obj(am)?) / (2.0 * eps);
            assert!(
                (analytic[idx] - fd).abs() < 5e-3,
                "TrackingEnv step_vjp[{idx}] analytic={} fd={fd}",
                analytic[idx]
            );
        }
        Ok(())
    }

    #[test]
    fn velocity_env_train_mode_dr_and_auto_reset() -> Result<()> {
        let d = Device::flex();
        let model = Model::new()?;
        let mut cfg = ManagerBasedRlEnvCfg::velocity_flat();
        cfg.events.upsert(nabla_env::EventTermCfg {
            name: "phys_dr".into(),
            mode: nabla_env::EventMode::Reset,
            term: nabla_env::EventTerm::RandomizePhysics {
                mass_scale: [0.9, 1.1],
                kp_scale: [0.9, 1.1],
                kv_scale: [0.9, 1.1],
                motor_strength_scale: [0.85, 1.15],
                joint_friction_scale: [0.8, 1.2],
                restitution_range: [0.0, 0.1],
            },
        });
        let task = VelocityTask::from_model_with_cfg(model, cfg, &d)?;
        let backend = MockPhysicsBackend {
            dt: 0.02,
            vel_decay: 0.95,
        };
        let mut env = VelocityEnv::new(backend, task, 2, Mode::Train, 42)?;
        assert!(env.dr.is_some());
        let act_dim = env.action_spec().dim;
        let obs = env
            .reset(None)
            .map_err(|e| crate::Error::Invalid(e.to_string()))?;
        assert_eq!(obs["policy"].dims(), [2, env.task.policy_dim()]);

        // Force world 0 to fall below base_height_below threshold on next step to test auto-reset.
        let nq = env.task.model().qpos();
        let mut q = floats(env.state.qpos.clone())?;
        q[2] = 0.05;
        env.state.qpos = Tensor::from_data(TensorData::new(q, [2, nq]), &d);

        let zero_act = Tensor::zeros([2, act_dim], &d);
        let (out, tape) = env
            .step_diff(&zero_act)
            .map_err(|e| crate::Error::Invalid(e.to_string()))?;
        let term = floats(out.terminated.float())?;
        assert_eq!(term, vec![1.0, 0.0]);
        // World 0 auto-reset to step 0; world 1 advanced to step 1.
        assert_eq!(env.state.steps, vec![0, 1]);

        let mut d_obs = BTreeMap::new();
        d_obs.insert(
            "policy".into(),
            Tensor::ones([2, env.task.policy_dim()], &d),
        );
        let grads = StepGrads {
            d_obs,
            d_reward: Tensor::ones([2], &d),
        };
        let da = env
            .step_vjp(&tape, &grads)
            .map_err(|e| crate::Error::Invalid(e.to_string()))?;
        assert!(floats(da)?.iter().all(|v| v.is_finite()));
        Ok(())
    }

    fn with_history_lens(
        mut cfg: ManagerBasedRlEnvCfg,
        history_len: usize,
    ) -> ManagerBasedRlEnvCfg {
        for group in &mut cfg.observations.groups {
            if group.name == "policy" || group.name == "critic" {
                group.history_len = history_len;
            }
        }
        cfg
    }

    #[test]
    fn velocity_env_history_len_4_step_vjp_matches_finite_differences() -> Result<()> {
        let d = Device::flex();
        let make_cfg = || with_history_lens(ManagerBasedRlEnvCfg::velocity_flat().into_play(), 4);
        let model = Model::new()?;
        let task = VelocityTask::from_model_with_cfg(model, make_cfg(), &d)?;
        let backend = MockPhysicsBackend {
            dt: 0.02,
            vel_decay: 0.95,
        };
        let mut env = VelocityEnv::new(backend, task, 2, Mode::Eval, 19)?;
        let pol_frame = env.task.policy_frame_dim();
        let crit_frame = env.task.critic_frame_dim();
        let pol_dim = env.task.policy_dim();
        let crit_dim = env.task.critic_dim();
        let act_dim = env.action_spec().dim;
        assert_eq!(pol_dim, 4 * pol_frame);
        assert_eq!(crit_dim, 4 * crit_frame);

        let init_obs = env
            .reset(None)
            .map_err(|e| crate::Error::Invalid(e.to_string()))?;
        assert_eq!(init_obs["policy"].dims(), [2, pol_dim]);
        assert_eq!(init_obs["critic"].dims(), [2, crit_dim]);

        // Advance two warmup steps so history slots hold distinct frames prior to step_diff.
        for step_idx in 1..=2 {
            let warm_act_vec: Vec<f32> = (0..2 * act_dim)
                .map(|i| (((i + step_idx * 5) as f32) * 0.21).sin() * 0.12)
                .collect();
            let warm_act = Tensor::from_data(TensorData::new(warm_act_vec, [2, act_dim]), &d);
            let _ = env
                .step(&warm_act)
                .map_err(|e| crate::Error::Invalid(e.to_string()))?;
        }

        let saved_state = env.state.clone();
        let saved_action_state = env.action_state.clone();
        let saved_sensor_state = env.sensor_state.clone();
        let saved_policy_history = env.policy_history.clone();
        let saved_critic_history = env.critic_history.clone();
        let saved_step_count = env.step_count;

        let actions_vec: Vec<f32> = (0..2 * act_dim)
            .map(|i| ((i as f32) * 0.41).cos() * 0.14)
            .collect();
        let actions = Tensor::from_data(TensorData::new(actions_vec.clone(), [2, act_dim]), &d);

        // Non-zero weights across all 4 stacked history frames (including older frames).
        let w_pol = deterministic_weights([2, pol_dim], 0.2, &d);
        let w_crit = deterministic_weights([2, crit_dim], 0.15, &d);
        let w_rew = Tensor::from_data(TensorData::new(vec![1.1f32, -0.8], [2]), &d);

        let (diff_out, tape) = env
            .step_diff(&actions)
            .map_err(|e| crate::Error::Invalid(e.to_string()))?;
        assert_eq!(diff_out.obs["policy"].dims(), [2, pol_dim]);
        assert_eq!(diff_out.obs["critic"].dims(), [2, crit_dim]);

        let mut d_obs = BTreeMap::new();
        d_obs.insert("policy".into(), w_pol.clone());
        d_obs.insert("critic".into(), w_crit.clone());
        let grads = StepGrads {
            d_obs,
            d_reward: w_rew.clone(),
        };
        let analytic = floats(
            env.step_vjp(&tape, &grads)
                .map_err(|e| crate::Error::Invalid(e.to_string()))?,
        )?;
        assert!(analytic.iter().all(|v| v.is_finite()));

        let eval_obj = |a_vec: Vec<f32>| -> Result<f32> {
            let mut probe = VelocityEnv::new(
                backend,
                VelocityTask::from_model_with_cfg(Model::new()?, make_cfg(), &d)?,
                2,
                Mode::Eval,
                19,
            )?;
            probe.state = saved_state.clone();
            probe.action_state = saved_action_state.clone();
            probe.sensor_state = saved_sensor_state.clone();
            probe.policy_history = saved_policy_history.clone();
            probe.critic_history = saved_critic_history.clone();
            probe.step_count = saved_step_count;
            let a_t = Tensor::from_data(TensorData::new(a_vec, [2, act_dim]), &d);
            let out = probe
                .step(&a_t)
                .map_err(|e| crate::Error::Invalid(e.to_string()))?;
            let scalar = (out.obs["policy"].clone() * w_pol.clone()).sum()
                + (out.obs["critic"].clone() * w_crit.clone()).sum()
                + (out.reward * w_rew.clone()).sum();
            Ok(scalar.into_scalar::<f32>())
        };

        let eps = 1e-3f32;
        for idx in [0usize, 4, 11, act_dim + 1, act_dim + 14] {
            let mut ap = actions_vec.clone();
            let mut am = actions_vec.clone();
            ap[idx] += eps;
            am[idx] -= eps;
            let fd = (eval_obj(ap)? - eval_obj(am)?) / (2.0 * eps);
            assert!(
                (analytic[idx] - fd).abs() < 5e-3,
                "VelocityEnv(history_len=4) step_vjp[{idx}] analytic={} fd={fd}",
                analytic[idx]
            );
        }
        Ok(())
    }

    #[test]
    fn velocity_env_history_and_delay_shift_on_sibling_reset() -> Result<()> {
        let d = Device::flex();
        let model = Model::new()?;
        let mut cfg = with_history_lens(ManagerBasedRlEnvCfg::velocity_flat().into_play(), 3);
        cfg.actions.delay = nabla_env::ActionDelayCfg::fixed(1);

        let task = VelocityTask::from_model_with_cfg(model, cfg, &d)?;
        let backend = MockPhysicsBackend {
            dt: 0.02,
            vel_decay: 0.95,
        };
        let mut env = VelocityEnv::new(backend, task, 2, Mode::Eval, 29)?;
        let pol_frame = env.task.policy_frame_dim();
        let crit_frame = env.task.critic_frame_dim();
        let pol_dim = env.task.policy_dim();
        let crit_dim = env.task.critic_dim();
        let act_dim = env.action_spec().dim;
        assert_eq!(pol_dim, 3 * pol_frame);
        assert_eq!(crit_dim, 3 * crit_frame);

        let _ = env
            .reset(None)
            .map_err(|e| crate::Error::Invalid(e.to_string()))?;

        // Step 1: non-zero action pushes frame1 into both worlds and primes the 1-step delay buffer.
        let a1_vec: Vec<f32> = (0..2 * act_dim)
            .map(|i| ((i as f32) * 0.19).sin() * 0.2 + 0.05)
            .collect();
        let a1 = Tensor::from_data(TensorData::new(a1_vec, [2, act_dim]), &d);
        let out1 = env
            .step(&a1)
            .map_err(|e| crate::Error::Invalid(e.to_string()))?;
        let pol1 = floats(out1.obs["policy"].clone())?;
        let crit1 = floats(out1.obs["critic"].clone())?;
        // World 1 slots after step 1: [frame0, frame0, frame1].
        let w1_pol_slot1_before = pol1[pol_dim + pol_frame..pol_dim + 2 * pol_frame].to_vec();
        let w1_pol_slot2_before = pol1[pol_dim + 2 * pol_frame..2 * pol_dim].to_vec();
        let w1_crit_slot1_before = crit1[crit_dim + crit_frame..crit_dim + 2 * crit_frame].to_vec();
        let w1_crit_slot2_before = crit1[crit_dim + 2 * crit_frame..2 * crit_dim].to_vec();

        // Force world 0 to fall on step 2 while world 1 stays healthy.
        let nq = env.task.model().qpos();
        let mut q = floats(env.state.qpos.clone())?;
        q[2] = 0.05;
        env.state.qpos = Tensor::from_data(TensorData::new(q, [2, nq]), &d);

        // Step 2 via step_diff: world 0 resets, world 1 must push frame2 & shift its history.
        let a2_vec: Vec<f32> = (0..2 * act_dim)
            .map(|i| ((i as f32) * 0.31).cos() * 0.25 - 0.1)
            .collect();
        let a2 = Tensor::from_data(TensorData::new(a2_vec, [2, act_dim]), &d);
        let (out2, tape2) = env
            .step_diff(&a2)
            .map_err(|e| crate::Error::Invalid(e.to_string()))?;
        assert_eq!(floats(out2.terminated.float())?, vec![1.0, 0.0]);
        assert_eq!(env.state.steps, vec![0, 2]);

        let pol2 = floats(out2.obs["policy"].clone())?;
        let crit2 = floats(out2.obs["critic"].clone())?;

        // World 0 reset: all 3 policy & critic slots match the fresh reset frame.
        for slot in 1..3 {
            for j in 0..pol_frame {
                assert!(
                    (pol2[slot * pol_frame + j] - pol2[j]).abs() < 1e-6,
                    "world 0 reset policy slot {slot}[{j}] did not match slot 0"
                );
            }
            for j in 0..crit_frame {
                assert!(
                    (crit2[slot * crit_frame + j] - crit2[j]).abs() < 1e-6,
                    "world 0 reset critic slot {slot}[{j}] did not match slot 0"
                );
            }
        }

        // World 1 non-done: slot0 == previous slot1, slot1 == previous slot2, slot2 == new frame2.
        let w1_pol_slot0_after = &pol2[pol_dim..pol_dim + pol_frame];
        let w1_pol_slot1_after = &pol2[pol_dim + pol_frame..pol_dim + 2 * pol_frame];
        let w1_pol_slot2_after = &pol2[pol_dim + 2 * pol_frame..2 * pol_dim];
        for j in 0..pol_frame {
            assert!((w1_pol_slot0_after[j] - w1_pol_slot1_before[j]).abs() < 1e-6);
            assert!((w1_pol_slot1_after[j] - w1_pol_slot2_before[j]).abs() < 1e-6);
        }
        let pol_diff: f32 = w1_pol_slot2_after
            .iter()
            .zip(w1_pol_slot1_after.iter())
            .map(|(a, b)| (a - b).abs())
            .sum();
        assert!(
            pol_diff > 1e-3,
            "world 1 policy newest slot did not advance on sibling reset"
        );

        let w1_crit_slot0_after = &crit2[crit_dim..crit_dim + crit_frame];
        let w1_crit_slot1_after = &crit2[crit_dim + crit_frame..crit_dim + 2 * crit_frame];
        let w1_crit_slot2_after = &crit2[crit_dim + 2 * crit_frame..2 * crit_dim];
        for j in 0..crit_frame {
            assert!((w1_crit_slot0_after[j] - w1_crit_slot1_before[j]).abs() < 1e-6);
            assert!((w1_crit_slot1_after[j] - w1_crit_slot2_before[j]).abs() < 1e-6);
        }
        let crit_diff: f32 = w1_crit_slot2_after
            .iter()
            .zip(w1_crit_slot1_after.iter())
            .map(|(a, b)| (a - b).abs())
            .sum();
        assert!(
            crit_diff > 1e-3,
            "world 1 critic newest slot did not advance on sibling reset"
        );

        // Step VJP runs cleanly on delayed + stacked config (including follow-up step_diff/step_vjp).
        let mut d_obs = BTreeMap::new();
        d_obs.insert(
            "policy".into(),
            deterministic_weights([2, pol_dim], 0.2, &d),
        );
        d_obs.insert(
            "critic".into(),
            deterministic_weights([2, crit_dim], 0.15, &d),
        );
        let grads = StepGrads {
            d_obs,
            d_reward: Tensor::ones([2], &d),
        };
        let da2 = env
            .step_vjp(&tape2, &grads)
            .map_err(|e| crate::Error::Invalid(e.to_string()))?;
        assert_eq!(da2.dims(), [2, act_dim]);
        assert!(floats(da2)?.iter().all(|v| v.is_finite()));

        let (_, tape3) = env
            .step_diff(&a1)
            .map_err(|e| crate::Error::Invalid(e.to_string()))?;
        let da3 = env
            .step_vjp(&tape3, &grads)
            .map_err(|e| crate::Error::Invalid(e.to_string()))?;
        assert_eq!(da3.dims(), [2, act_dim]);
        assert!(floats(da3)?.iter().all(|v| v.is_finite()));
        Ok(())
    }
}
