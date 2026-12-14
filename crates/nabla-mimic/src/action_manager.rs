//! Composable, differentiable action manager (`ActionManager`) driven by
//! [`nabla_env::ActionManagerCfg`].
//!
//! Partitions policy output vectors `[N, action_dim]` across ordered [`nabla_env::ActionTerm`]
//! slices (`JointPosition`, `JointVelocity`, `JointEffort`), applies optional exponential
//! low-pass filtering and sim-to-real step delay ring buffers, and maps onto simulator
//! actuator slots `[N, nu]`.

use crate::{Error, Model, Result};
use burn::tensor::{Bool, Device, Tensor, TensorData};
use nabla_env::{ActionManagerCfg, ActionTerm, JointMask};
use nabla_random::Key;

/// Per-environment differentiable action filter and communication delay state.
#[derive(Clone)]
pub struct ActionState {
    /// Last filtered policy action `[N, action_dim]` (used by exponential low-pass filter).
    pub last_filtered: Tensor<2>,
    /// FIFO ring buffer of raw actions (oldest at index `0`, newest at `len - 1`) for step delay.
    pub delay_buffer: Vec<Tensor<2>>,
    /// Per-world active delay step count (`0..=max_steps`).
    pub world_delays: Vec<u32>,
}

#[derive(Clone)]
struct ClipSpec {
    lo: Tensor<2>,
    hi: Tensor<2>,
    /// `None` when every action dimension has a clip bound; `Some([1, action_dim])` otherwise.
    mask: Option<Tensor<2, Bool>>,
}

struct CompiledEntry {
    slot: usize,
    scale: f64,
    offset: f64,
    ctrl_lo: f64,
    ctrl_hi: f64,
    clip: Option<[f32; 2]>,
}

/// Compiled, differentiable action processor for arbitrary robots.
#[derive(Clone)]
pub struct ActionManager {
    cfg: ActionManagerCfg,
    action_dim: usize,
    num_actuators: usize,
    device: Device,
    scale: Tensor<2>,
    offset: Tensor<2>,
    ctrl_lo: Tensor<2>,
    ctrl_hi: Tensor<2>,
    clip: Option<ClipSpec>,
    scatter_mat: Option<Tensor<2>>,
}

fn param_row(values: &[f64], device: &Device) -> Tensor<2> {
    let data: Vec<f32> = values.iter().map(|&v| v as f32).collect();
    Tensor::from_data(TensorData::new(data, [1, values.len()]), device)
}

fn resolve_mask_entries(mask: JointMask, model: &Model) -> Result<Vec<(usize, usize)>> {
    let nj = model.joints();
    let pairs = model
        .actuated_joint_indices
        .iter()
        .copied()
        .zip(model.actuator_slots.iter().copied());

    let mut selected = Vec::new();
    for (j, slot) in pairs {
        if j >= nj {
            return Err(Error::Invalid(format!(
                "actuated joint index {j} out of range (joints={nj})"
            )));
        }
        let keep = match mask {
            JointMask::All | JointMask::ActuatedAll => true,
            JointMask::PositionOnly | JointMask::ActuatedPositionOnly => !model.velocity_joints[j],
            JointMask::VelocityOnly => model.velocity_joints[j],
            _ => {
                return Err(Error::Invalid(format!(
                    "unsupported JointMask variant in ActionManager: {mask:?}"
                )));
            }
        };
        if keep {
            selected.push((j, slot));
        }
    }
    Ok(selected)
}

impl ActionManager {
    /// Compiles an [`ActionManagerCfg`] against a robot [`Model`] on `device`.
    pub fn compile(cfg: &ActionManagerCfg, model: &Model, device: &Device) -> Result<Self> {
        cfg.validate().map_err(|e| Error::Invalid(e.to_string()))?;
        if model.actuated_joint_indices.len() != model.actuator_slots.len() {
            return Err(Error::Invalid(format!(
                "model actuator_slots len {} != actuated_joint_indices len {}",
                model.actuator_slots.len(),
                model.actuated_joint_indices.len()
            )));
        }
        let num_actuators = model.num_actuators();
        let nj = model.joints();
        let mut used_slots = vec![false; num_actuators];
        let mut entries = Vec::new();

        let mut push_entry = |entry: CompiledEntry, term_name: &str| -> Result<()> {
            if entry.slot >= num_actuators {
                return Err(Error::Invalid(format!(
                    "actuator slot {} out of range (num_actuators={num_actuators}) in `{term_name}`",
                    entry.slot
                )));
            }
            if used_slots[entry.slot] {
                return Err(Error::Invalid(format!(
                    "duplicate actuator slot {} in action term `{term_name}`",
                    entry.slot
                )));
            }
            used_slots[entry.slot] = true;
            entries.push(entry);
            Ok(())
        };

        if cfg.terms.is_empty() {
            let scales = model.action_scales_actuated();
            for ((&j, &slot), &scale) in model
                .actuated_joint_indices
                .iter()
                .zip(model.actuator_slots.iter())
                .zip(scales.iter())
            {
                if j >= nj {
                    return Err(Error::Invalid(format!(
                        "actuated joint index {j} out of range (joints={nj})"
                    )));
                }
                push_entry(
                    CompiledEntry {
                        slot,
                        scale,
                        offset: model.offset[j],
                        ctrl_lo: model.control[0][j],
                        ctrl_hi: model.control[1][j],
                        clip: None,
                    },
                    "model_default",
                )?;
            }
        } else {
            for term_cfg in &cfg.terms {
                match term_cfg.term {
                    ActionTerm::JointPosition {
                        mask,
                        scale,
                        use_default_offset,
                        clip,
                    } => {
                        for (j, slot) in resolve_mask_entries(mask, model)? {
                            push_entry(
                                CompiledEntry {
                                    slot,
                                    scale: scale.map_or(model.scale[j], f64::from),
                                    offset: if use_default_offset {
                                        model.offset[j]
                                    } else {
                                        0.0
                                    },
                                    ctrl_lo: model.control[0][j],
                                    ctrl_hi: model.control[1][j],
                                    clip,
                                },
                                &term_cfg.name,
                            )?;
                        }
                    }
                    ActionTerm::JointVelocity { mask, scale, clip } => {
                        for (j, slot) in resolve_mask_entries(mask, model)? {
                            push_entry(
                                CompiledEntry {
                                    slot,
                                    scale: scale.map_or(model.scale[j], f64::from),
                                    offset: 0.0,
                                    ctrl_lo: -1.0e6,
                                    ctrl_hi: 1.0e6,
                                    clip,
                                },
                                &term_cfg.name,
                            )?;
                        }
                    }
                    ActionTerm::JointEffort { mask, scale, clip } => {
                        for (_j, slot) in resolve_mask_entries(mask, model)? {
                            push_entry(
                                CompiledEntry {
                                    slot,
                                    scale: f64::from(scale),
                                    offset: 0.0,
                                    ctrl_lo: -1.0e6,
                                    ctrl_hi: 1.0e6,
                                    clip,
                                },
                                &term_cfg.name,
                            )?;
                        }
                    }
                    _ => {
                        return Err(Error::Invalid(format!(
                            "unsupported ActionTerm variant in `{}`: {:?}",
                            term_cfg.name, term_cfg.term
                        )));
                    }
                }
            }
        }

        let action_dim = entries.len();
        if action_dim == 0 {
            return Err(Error::Invalid(
                "ActionManager compiled zero action dimensions".into(),
            ));
        }

        let scales: Vec<f64> = entries.iter().map(|e| e.scale).collect();
        let offsets: Vec<f64> = entries.iter().map(|e| e.offset).collect();
        let ctrl_los: Vec<f64> = entries.iter().map(|e| e.ctrl_lo).collect();
        let ctrl_his: Vec<f64> = entries.iter().map(|e| e.ctrl_hi).collect();

        let any_clip = entries.iter().any(|e| e.clip.is_some());
        let clip = if any_clip {
            let all_clipped = entries.iter().all(|e| e.clip.is_some());
            let mut clip_lo_vals = Vec::with_capacity(action_dim);
            let mut clip_hi_vals = Vec::with_capacity(action_dim);
            let mut clip_flags = Vec::with_capacity(action_dim);
            for e in &entries {
                if let Some([lo, hi]) = e.clip {
                    clip_lo_vals.push(lo);
                    clip_hi_vals.push(hi);
                    clip_flags.push(true);
                } else {
                    clip_lo_vals.push(0.0);
                    clip_hi_vals.push(0.0);
                    clip_flags.push(false);
                }
            }
            let mask = if all_clipped {
                None
            } else {
                Some(Tensor::from_data(
                    TensorData::new(clip_flags, [1, action_dim]),
                    device,
                ))
            };
            Some(ClipSpec {
                lo: Tensor::from_data(TensorData::new(clip_lo_vals, [1, action_dim]), device),
                hi: Tensor::from_data(TensorData::new(clip_hi_vals, [1, action_dim]), device),
                mask,
            })
        } else {
            None
        };

        let identity_ctrl = action_dim == num_actuators
            && entries
                .iter()
                .enumerate()
                .all(|(action_idx, entry)| action_idx == entry.slot);
        let scatter_mat = if identity_ctrl {
            None
        } else {
            let mut mat = vec![0.0f32; action_dim * num_actuators];
            for (action_idx, entry) in entries.iter().enumerate() {
                mat[action_idx * num_actuators + entry.slot] = 1.0;
            }
            Some(Tensor::from_data(
                TensorData::new(mat, [action_dim, num_actuators]),
                device,
            ))
        };

        Ok(Self {
            cfg: cfg.clone(),
            action_dim,
            num_actuators,
            device: device.clone(),
            scale: param_row(&scales, device),
            offset: param_row(&offsets, device),
            ctrl_lo: param_row(&ctrl_los, device),
            ctrl_hi: param_row(&ctrl_his, device),
            clip,
            scatter_mat,
        })
    }

    #[must_use]
    pub fn action_dim(&self) -> usize {
        self.action_dim
    }

    #[must_use]
    pub fn num_actuators(&self) -> usize {
        self.num_actuators
    }

    #[must_use]
    pub fn cfg(&self) -> &ActionManagerCfg {
        &self.cfg
    }

    /// Initializes zero action filter and delay ring buffers for `count` worlds.
    pub fn reset(&self, count: usize, key: Key) -> Result<ActionState> {
        if count == 0 {
            return Err(Error::Invalid(
                "ActionManager::reset requires count >= 1".into(),
            ));
        }
        let zeros = Tensor::zeros([count, self.action_dim], &self.device);
        let depth = (self.cfg.delay.max_steps as usize).max(1);
        let min_steps = self.cfg.delay.min_steps;
        let max_steps = self.cfg.delay.max_steps;
        let world_delays = if min_steps == max_steps {
            vec![min_steps; count]
        } else {
            let size = u32::try_from(count)?;
            let span = max_steps - min_steps + 1;
            key.randints(size, span).map(|r| min_steps + r).collect()
        };
        Ok(ActionState {
            last_filtered: zeros.clone(),
            delay_buffer: vec![zeros; depth],
            world_delays,
        })
    }

    /// Splices reset environments into `next` according to `done` mask.
    pub fn splice(
        &self,
        done: &Tensor<1, Bool>,
        reset: &ActionState,
        next: ActionState,
    ) -> Result<ActionState> {
        let [n] = done.dims();
        if reset.last_filtered.dims() != [n, self.action_dim]
            || next.last_filtered.dims() != [n, self.action_dim]
        {
            return Err(Error::Invalid(format!(
                "ActionManager::splice shape mismatch: done=[{n}], reset={:?}, next={:?}, action_dim={}",
                reset.last_filtered.dims(),
                next.last_filtered.dims(),
                self.action_dim
            )));
        }
        if reset.delay_buffer.len() != next.delay_buffer.len() {
            return Err(Error::Invalid(format!(
                "ActionManager::splice delay_buffer len mismatch: reset={}, next={}",
                reset.delay_buffer.len(),
                next.delay_buffer.len()
            )));
        }
        if reset.world_delays.len() != n || next.world_delays.len() != n {
            return Err(Error::Invalid(format!(
                "ActionManager::splice world_delays len mismatch: done={n}, reset={}, next={}",
                reset.world_delays.len(),
                next.world_delays.len()
            )));
        }

        let mask = done
            .clone()
            .unsqueeze_dim::<2>(1)
            .expand([n, self.action_dim]);
        let last_filtered = next
            .last_filtered
            .mask_where(mask.clone(), reset.last_filtered.clone());
        let mut delay_buffer = Vec::with_capacity(next.delay_buffer.len());
        for (n_slot, r_slot) in next.delay_buffer.into_iter().zip(reset.delay_buffer.iter()) {
            if n_slot.dims() != [n, self.action_dim] || r_slot.dims() != [n, self.action_dim] {
                return Err(Error::Invalid(format!(
                    "ActionManager::splice delay slot dims mismatch: expected [{n}, {}], got next={:?}, reset={:?}",
                    self.action_dim,
                    n_slot.dims(),
                    r_slot.dims()
                )));
            }
            delay_buffer.push(n_slot.mask_where(mask.clone(), r_slot.clone()));
        }

        let fixed_delay = self.cfg.delay.min_steps == self.cfg.delay.max_steps
            && next
                .world_delays
                .iter()
                .all(|&d| d == self.cfg.delay.min_steps)
            && reset
                .world_delays
                .iter()
                .all(|&d| d == self.cfg.delay.min_steps);
        let world_delays = if fixed_delay {
            next.world_delays
        } else {
            let done_flags = done.clone().try_into_data()?.try_into_vec_as::<bool>()?;
            next.world_delays
                .into_iter()
                .zip(reset.world_delays.iter().copied())
                .zip(done_flags)
                .map(|((n_d, r_d), is_done)| if is_done { r_d } else { n_d })
                .collect()
        };

        Ok(ActionState {
            last_filtered,
            delay_buffer,
            world_delays,
        })
    }

    /// Processes a policy action `[N, action_dim]` through delay, low-pass filter, and
    /// registered [`ActionTerm`] slices into simulator controls `[N, nu]` + updated [`ActionState`].
    pub fn process(
        &self,
        state: &ActionState,
        raw_action: &Tensor<2>,
    ) -> Result<(Tensor<2>, ActionState)> {
        let [n, action_cols] = raw_action.dims();
        if n == 0 {
            return Err(Error::Invalid(
                "ActionManager::process requires batch size >= 1".into(),
            ));
        }
        if action_cols != self.action_dim {
            return Err(Error::Invalid(format!(
                "action dim mismatch: expected {}, got {action_cols}",
                self.action_dim
            )));
        }
        if state.last_filtered.dims() != [n, self.action_dim] {
            return Err(Error::Invalid(format!(
                "ActionState::last_filtered dims {:?} != [{n}, {}]",
                state.last_filtered.dims(),
                self.action_dim
            )));
        }
        let max_steps = self.cfg.delay.max_steps as usize;
        let expected_depth = max_steps.max(1);
        if state.delay_buffer.len() != expected_depth {
            return Err(Error::Invalid(format!(
                "ActionState::delay_buffer len {} != expected {expected_depth}",
                state.delay_buffer.len()
            )));
        }
        if state.world_delays.len() != n {
            return Err(Error::Invalid(format!(
                "ActionState::world_delays len {} != batch size {n}",
                state.world_delays.len()
            )));
        }

        let (delayed, next_delay_buffer) = if max_steps == 0 {
            (raw_action.clone(), vec![raw_action.clone()])
        } else {
            for slot in &state.delay_buffer {
                if slot.dims() != [n, self.action_dim] {
                    return Err(Error::Invalid(format!(
                        "ActionState::delay_buffer slot dims {:?} != [{n}, {}]",
                        slot.dims(),
                        self.action_dim
                    )));
                }
            }
            for &wd in &state.world_delays {
                if (wd as usize) > max_steps {
                    return Err(Error::Invalid(format!(
                        "world delay {wd} exceeds max_steps {max_steps}"
                    )));
                }
            }

            let first_delay = state.world_delays[0];
            let delayed = if state.world_delays.iter().all(|&wd| wd == first_delay) {
                let d = first_delay as usize;
                if d == 0 {
                    raw_action.clone()
                } else {
                    state.delay_buffer[max_steps - d].clone()
                }
            } else {
                let dev = raw_action.device();
                let mut acc: Option<Tensor<2>> = None;
                for d in 0..=max_steps {
                    let d_u32 = u32::try_from(d)?;
                    let mut weights = Vec::with_capacity(n);
                    let mut any_active = false;
                    for &wd in &state.world_delays {
                        if wd == d_u32 {
                            weights.push(1.0f32);
                            any_active = true;
                        } else {
                            weights.push(0.0f32);
                        }
                    }
                    if !any_active {
                        continue;
                    }
                    let candidate = if d == 0 {
                        raw_action
                    } else {
                        &state.delay_buffer[max_steps - d]
                    };
                    let w = Tensor::from_data(TensorData::new(weights, [n, 1]), &dev);
                    let weighted = candidate.clone() * w;
                    acc = Some(match acc {
                        Some(prev) => prev + weighted,
                        None => weighted,
                    });
                }
                acc.unwrap_or_else(|| Tensor::zeros([n, self.action_dim], &raw_action.device()))
            };

            let mut next_buf = Vec::with_capacity(max_steps);
            next_buf.extend(state.delay_buffer.iter().skip(1).cloned());
            next_buf.push(raw_action.clone());
            (delayed, next_buf)
        };

        let alpha = f64::from(self.cfg.filter.alpha);
        let filtered = if alpha < 1.0 {
            delayed * alpha + state.last_filtered.clone() * (1.0 - alpha)
        } else {
            delayed
        };

        let clipped = if let Some(clip) = &self.clip {
            let clamped = filtered
                .clone()
                .max_pair(clip.lo.clone())
                .min_pair(clip.hi.clone());
            match &clip.mask {
                Some(mask) => filtered
                    .clone()
                    .mask_where(mask.clone().expand([n, self.action_dim]), clamped),
                None => clamped,
            }
        } else {
            filtered.clone()
        };

        let scaled = (clipped * self.scale.clone() + self.offset.clone())
            .max_pair(self.ctrl_lo.clone())
            .min_pair(self.ctrl_hi.clone());
        let ctrl = match &self.scatter_mat {
            Some(mat) => scaled.matmul(mat.clone()),
            None => scaled,
        };

        let next_state = ActionState {
            last_filtered: filtered,
            delay_buffer: next_delay_buffer,
            world_delays: state.world_delays.clone(),
        };
        Ok((ctrl, next_state))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Link, Mode, RobotSpec, VelocityTask};
    use nabla_env::{ActionDelayCfg, ActionFilterCfg, ActionTermCfg, ManagerBasedRlEnvCfg};

    fn underactuated_wheel_legged_model() -> Result<Model> {
        let mut links = vec![Link {
            name: "base".into(),
            parent: 0,
            offset: [0.0; 3],
            rotation: [1.0, 0.0, 0.0, 0.0],
            axis: [0.0, 0.0, 1.0],
            joint: String::new(),
            limit: [0.0, 0.0],
            stiffness: 0.0,
            damping: 0.0,
            effort: 0.0,
            armature: 0.0,
        }];
        for i in 1..=10 {
            links.push(Link {
                name: format!("link_{i}"),
                parent: 0,
                offset: [0.0, 0.0, -0.05],
                rotation: [1.0, 0.0, 0.0, 0.0],
                axis: [0.0, 1.0, 0.0],
                joint: format!("j_{i}"),
                limit: [-2.0, 2.0],
                stiffness: 40.0,
                damping: 2.0,
                effort: 20.0,
                armature: 0.01,
            });
        }
        let default_pose = vec![-0.17, 0.34, 0.0, -0.34, 0.17, -0.17, 0.34, 0.0, -0.34, 0.17];
        let mut vel = vec![false; 10];
        vel[2] = true;
        vel[7] = true;
        let spec = RobotSpec {
            id: "test_underactuated_wl".into(),
            name: "Test Underactuated Wheel-Legged".into(),
            joints: 10,
            qpos: 17,
            qvel: 16,
            links,
            feet: vec![crate::FootCapsule {
                body: 3,
                points: [[0.0; 3]; 2],
                radius: 0.05,
            }],
            tracked: vec![0],
            tracked_bodies: vec!["base".into()],
            joint_names: (1..=10).map(|i| format!("j_{i}")).collect(),
            joint_limits: vec![[-2.0, 2.0]; 10],
            torso: 0,
            default_pose,
            velocity_joints: vel,
            action_scales: Some(vec![
                0.25, 0.25, 15.0, 0.25, 0.25, 0.25, 0.25, 15.0, 0.25, 0.25,
            ]),
            position_step_delta: None,
            velocity_step_delta: None,
            clearance_boxes: Vec::new(),
            actuated_joint_indices: vec![0, 2, 3, 5, 7, 8],
            actuator_slots: vec![0, 1, 2, 3, 4, 5],
            num_actuators: 8,
            init_root_z: Some(0.22),
            has_closed_chain: true,
        };
        Model::from_spec(&spec)
    }

    #[test]
    fn default_model_mapping_matches_velocity_task_control_on_underactuated_robot() -> Result<()> {
        let d = &Device::flex();
        let model = underactuated_wheel_legged_model()?;
        let task = VelocityTask::from_model_with_cfg(
            model.clone(),
            ManagerBasedRlEnvCfg::velocity_serialleg(),
            d,
        )?;
        let am = ActionManager::compile(&ActionManagerCfg::model_default(), &model, d)?;
        assert_eq!(am.action_dim(), 6);
        assert_eq!(am.num_actuators(), 8);

        let task_state = task.reset(2, Mode::Eval, Key::seed(1))?;
        let am_state = am.reset(2, Key::seed(2))?;
        let raw = Tensor::from_data(
            TensorData::new(
                vec![
                    1.0f32, -0.5, 0.4, -0.2, 0.8, 0.6, // world 0
                    -0.3, 1.0, 0.0, 0.5, -1.0, -0.4, // world 1
                ],
                [2, 6],
            ),
            d,
        );

        let expected = task
            .control(&task_state, &raw)?
            .try_into_data()?
            .try_into_vec_as::<f32>()?;
        let (actual_t, _) = am.process(&am_state, &raw)?;
        assert_eq!(actual_t.dims(), [2, 8]);
        let actual = actual_t.try_into_data()?.try_into_vec_as::<f32>()?;

        for (i, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
            assert!(
                (a - e).abs() < 1e-6,
                "mismatch at flat index {i}: actual={a}, expected={e}"
            );
        }
        // Passive actuator slots 6 & 7 must stay 0.0 for both worlds.
        assert_eq!(actual[6], 0.0);
        assert_eq!(actual[7], 0.0);
        assert_eq!(actual[8 + 6], 0.0);
        assert_eq!(actual[8 + 7], 0.0);
        Ok(())
    }

    #[test]
    fn multi_term_wheel_legged_and_custom_joint_effort_with_clip() -> Result<()> {
        let d = &Device::flex();
        let model = underactuated_wheel_legged_model()?;

        // First test standard wheel_legged() split: 4 leg_pos + 2 wheel_vel -> scattered into 8 slots.
        let wl_am = ActionManager::compile(&ActionManagerCfg::wheel_legged(), &model, d)?;
        assert_eq!(wl_am.action_dim(), 6);
        assert_eq!(wl_am.num_actuators(), 8);
        let wl_state = wl_am.reset(1, Key::seed(3))?;
        // Policy layout: [leg0(j0->s0), leg1(j3->s2), leg2(j5->s3), leg3(j8->s5), wh0(j2->s1), wh1(j7->s4)]
        let raw_wl = Tensor::from_data(
            TensorData::new(vec![1.0f32, 0.5, -0.5, 2.0, 1.0, -0.5], [1, 6]),
            d,
        );
        let (ctrl_wl, _) = wl_am.process(&wl_state, &raw_wl)?;
        let c_wl = ctrl_wl.try_into_data()?.try_into_vec_as::<f32>()?;
        assert_eq!(c_wl.len(), 8);
        // slot 0 (j0): -0.17 + 1.0 * 0.25 = 0.08
        assert!((c_wl[0] - 0.08).abs() < 1e-5);
        // slot 1 (j2, wheel): 1.0 * 15.0 = 15.0
        assert!((c_wl[1] - 15.0).abs() < 1e-5);
        // slot 2 (j3): -0.34 + 0.5 * 0.25 = -0.215
        assert!((c_wl[2] - (-0.215)).abs() < 1e-5);
        // slot 3 (j5): -0.17 + (-0.5) * 0.25 = -0.295
        assert!((c_wl[3] - (-0.295)).abs() < 1e-5);
        // slot 4 (j7, wheel): -0.5 * 15.0 = -7.5
        assert!((c_wl[4] - (-7.5)).abs() < 1e-5);
        // slot 5 (j8): -0.34 + 2.0 * 0.25 = 0.16
        assert!((c_wl[5] - 0.16).abs() < 1e-5);
        assert_eq!(c_wl[6], 0.0);
        assert_eq!(c_wl[7], 0.0);

        // Now test custom wheel_legged + JointEffort replacement on wheels with clip.
        let mut custom_cfg = ActionManagerCfg::wheel_legged();
        custom_cfg.terms.pop();
        custom_cfg.upsert(ActionTermCfg {
            name: "leg_pos".into(),
            term: ActionTerm::JointPosition {
                mask: JointMask::ActuatedPositionOnly,
                scale: Some(0.5),
                use_default_offset: false,
                clip: Some([-1.0, 1.0]),
            },
        });
        custom_cfg.upsert(ActionTermCfg {
            name: "wheel_effort".into(),
            term: ActionTerm::JointEffort {
                mask: JointMask::VelocityOnly,
                scale: 12.0,
                clip: Some([-0.5, 0.5]),
            },
        });
        let custom_am = ActionManager::compile(&custom_cfg, &model, d)?;
        assert_eq!(custom_am.action_dim(), 6);
        let st = custom_am.reset(1, Key::seed(4))?;
        let raw = Tensor::from_data(
            TensorData::new(vec![3.0f32, -2.0, 0.4, -0.8, 2.0, -1.5], [1, 6]),
            d,
        );
        let (ctrl_custom, _) = custom_am.process(&st, &raw)?;
        let c = ctrl_custom.try_into_data()?.try_into_vec_as::<f32>()?;
        // legs clipped to [-1, 1], use_default_offset=false, scale=0.5
        assert!((c[0] - 0.5).abs() < 1e-5); // clip(3.0)=1.0 * 0.5
        assert!((c[2] - (-0.5)).abs() < 1e-5); // clip(-2.0)=-1.0 * 0.5
        assert!((c[3] - 0.2).abs() < 1e-5); // clip(0.4)=0.4 * 0.5
        assert!((c[5] - (-0.4)).abs() < 1e-5); // clip(-0.8)=-0.8 * 0.5
        // wheels clipped to [-0.5, 0.5], effort scale=12.0
        assert!((c[1] - 6.0).abs() < 1e-5); // clip(2.0)=0.5 * 12.0
        assert!((c[4] - (-6.0)).abs() < 1e-5); // clip(-1.5)=-0.5 * 12.0
        assert_eq!(c[6], 0.0);
        assert_eq!(c[7], 0.0);
        Ok(())
    }

    #[test]
    fn fixed_two_step_delay_buffers_and_resets_on_splice() -> Result<()> {
        let d = &Device::flex();
        let model = underactuated_wheel_legged_model()?;
        let mut cfg = ActionManagerCfg::model_default();
        cfg.delay = ActionDelayCfg::fixed(2);
        let am = ActionManager::compile(&cfg, &model, d)?;
        let mut state = am.reset(2, Key::seed(7))?;
        assert_eq!(state.delay_buffer.len(), 2);
        assert_eq!(state.world_delays, vec![2, 2]);

        let mk_act = |v0: f32, v1: f32| {
            let mut vals = vec![v0; 6];
            vals.extend(vec![v1; 6]);
            Tensor::from_data(TensorData::new(vals, [2, 6]), d)
        };

        // Step 0: delayed is 0.0 -> output matches raw=0.0 (default offset on legs, 0 on wheels).
        let (c0, s0) = am.process(&state, &mk_act(1.0, -1.0))?;
        state = s0;
        let v0 = c0.try_into_data()?.try_into_vec_as::<f32>()?;
        assert!((v0[1] - 0.0).abs() < 1e-5);
        assert!((v0[8 + 1] - 0.0).abs() < 1e-5);

        // Step 1: still sees 0.0 (from initial buffer).
        let (c1, s1) = am.process(&state, &mk_act(2.0, -2.0))?;
        state = s1;
        let v1 = c1.try_into_data()?.try_into_vec_as::<f32>()?;
        assert!((v1[1] - 0.0).abs() < 1e-5);
        assert!((v1[8 + 1] - 0.0).abs() < 1e-5);

        // Step 2: sees step 0 action (1.0, -1.0) -> wheel slot 1 gets +-15.0.
        let (c2, s2) = am.process(&state, &mk_act(3.0, -3.0))?;
        state = s2;
        let v2 = c2.try_into_data()?.try_into_vec_as::<f32>()?;
        assert!((v2[1] - 15.0).abs() < 1e-5);
        assert!((v2[8 + 1] - (-15.0)).abs() < 1e-5);

        // Splice world 0 back to reset (zeros), keep world 1 running.
        let reset_state = am.reset(2, Key::seed(99))?;
        let done = Tensor::from_data(TensorData::new(vec![true, false], [2]), d);
        state = am.splice(&done, &reset_state, state)?;

        // Step 3: world 0 was reset so its buffer is zeros -> wheel slot 1 = 0.0;
        // world 1 was NOT reset so it sees step 1 action (-2.0) -> wheel slot 1 = -30.0.
        let (c3, _) = am.process(&state, &mk_act(4.0, -4.0))?;
        let v3 = c3.try_into_data()?.try_into_vec_as::<f32>()?;
        assert!((v3[1] - 0.0).abs() < 1e-5);
        assert!((v3[8 + 1] - (-30.0)).abs() < 1e-5);
        Ok(())
    }

    #[test]
    fn ema_filter_matches_analytical_and_autodiff_gradients() -> Result<()> {
        let d = &Device::flex();
        let model = underactuated_wheel_legged_model()?;
        let mut cfg = ActionManagerCfg::model_default();
        cfg.filter = ActionFilterCfg { alpha: 0.5 };
        let am = ActionManager::compile(&cfg, &model, d)?;

        // Analytical EMA check across 3 steps with constant input u = 1.0:
        // filt[0] = 0.5, filt[1] = 0.75, filt[2] = 0.875.
        let mut st = am.reset(1, Key::seed(10))?;
        let ones = Tensor::from_data(TensorData::new(vec![1.0f32; 6], [1, 6]), d);
        for expected_filt in [0.5f32, 0.75, 0.875] {
            let (ctrl, next) = am.process(&st, &ones)?;
            st = next;
            let c = ctrl.try_into_data()?.try_into_vec_as::<f32>()?;
            // slot 1 is wheel with scale 15.0, offset 0.0
            assert!((c[1] - expected_filt * 15.0).abs() < 1e-5);
            // slot 0 is leg with scale 0.25, offset -0.17
            assert!((c[0] - (-0.17 + expected_filt * 0.25)).abs() < 1e-5);
        }

        // Autodiff check through 2 unrolled steps with delay + EMA filter.
        let mut diff_cfg = ActionManagerCfg::model_default();
        diff_cfg.delay = ActionDelayCfg {
            min_steps: 0,
            max_steps: 1,
        };
        diff_cfg.filter = ActionFilterCfg { alpha: 0.5 };
        let diff_am = ActionManager::compile(&diff_cfg, &model, d)?;
        let base_state = ActionState {
            last_filtered: Tensor::from_data(TensorData::new(vec![0.2f32; 12], [2, 6]), d),
            delay_buffer: vec![Tensor::zeros([2, 6], d)],
            world_delays: vec![0, 1],
        };
        let a0_data = vec![
            0.4f32, -0.2, 0.1, 0.3, -0.5, 0.2, -0.1, 0.6, 0.2, -0.4, 0.3, 0.1,
        ];
        let a1_data = vec![
            -0.3f32, 0.5, 0.2, -0.1, 0.4, -0.2, 0.2, -0.3, 0.1, 0.5, -0.2, 0.4,
        ];
        let weights = vec![
            0.7f32, -1.1, 0.3, 0.5, -0.4, 0.9, 0.2, -0.6, // world 0
            -0.5, 0.8, -0.2, 0.4, 1.2, -0.7, 0.1, 0.3, // world 1
        ];
        let w_t = Tensor::from_data(TensorData::new(weights, [2, 8]), d);

        let a0_leaf = Tensor::from_data(TensorData::new(a0_data.clone(), [2, 6]), d)
            .inner()
            .autodiff()
            .require_grad();
        let a1_leaf = Tensor::from_data(TensorData::new(a1_data.clone(), [2, 6]), d)
            .inner()
            .autodiff()
            .require_grad();
        let (c0, s1) = diff_am.process(&base_state, &a0_leaf)?;
        let (c1, _) = diff_am.process(&s1, &a1_leaf)?;
        let loss = ((c0 + c1) * w_t.clone()).sum();
        let grads = loss.backward();
        let g_a0 = a0_leaf
            .grad(&grads)
            .ok_or_else(|| Error::Invalid("missing grad for a0".into()))?
            .try_into_data()?
            .try_into_vec_as::<f32>()?;
        let g_a1 = a1_leaf
            .grad(&grads)
            .ok_or_else(|| Error::Invalid("missing grad for a1".into()))?
            .try_into_data()?
            .try_into_vec_as::<f32>()?;

        let eval = |v0: &[f32], v1: &[f32]| -> Result<f32> {
            let t0 = Tensor::from_data(TensorData::new(v0.to_vec(), [2, 6]), d);
            let t1 = Tensor::from_data(TensorData::new(v1.to_vec(), [2, 6]), d);
            let (oc0, os1) = diff_am.process(&base_state, &t0)?;
            let (oc1, _) = diff_am.process(&os1, &t1)?;
            Ok(((oc0 + oc1) * w_t.clone()).sum().into_scalar::<f32>())
        };

        let eps = 1e-3f32;
        for i in 0..12 {
            let mut p0 = a0_data.clone();
            let mut m0 = a0_data.clone();
            p0[i] += eps;
            m0[i] -= eps;
            let fd0 = (eval(&p0, &a1_data)? - eval(&m0, &a1_data)?) / (2.0 * eps);
            assert!(
                (g_a0[i] - fd0).abs() < 1e-3,
                "a0 grad mismatch at {i}: autodiff={}, fd={fd0}",
                g_a0[i]
            );

            let mut p1 = a1_data.clone();
            let mut m1 = a1_data.clone();
            p1[i] += eps;
            m1[i] -= eps;
            let fd1 = (eval(&a0_data, &p1)? - eval(&a0_data, &m1)?) / (2.0 * eps);
            assert!(
                (g_a1[i] - fd1).abs() < 1e-3,
                "a1 grad mismatch at {i}: autodiff={}, fd={fd1}",
                g_a1[i]
            );
        }
        // World 1 has delay=1, so step 1 never reads a1[world 1]: its gradient w.r.t. a1[6..12] is 0.
        for g in &g_a1[6..12] {
            assert!(
                g.abs() < 1e-6,
                "expected zero grad for delayed world 1, got {g}"
            );
        }
        Ok(())
    }

    #[test]
    fn randomized_delay_sampling_and_validation_checks() -> Result<()> {
        let d = &Device::flex();
        let model = underactuated_wheel_legged_model()?;

        let mut cfg = ActionManagerCfg::model_default();
        cfg.delay = ActionDelayCfg {
            min_steps: 1,
            max_steps: 3,
        };
        let am = ActionManager::compile(&cfg, &model, d)?;
        let st = am.reset(32, Key::seed(42))?;
        assert_eq!(st.delay_buffer.len(), 3);
        assert_eq!(st.world_delays.len(), 32);
        assert!(st.world_delays.iter().all(|&wd| (1..=3).contains(&wd)));
        // With 32 samples over 3 values, should see more than 1 distinct delay.
        let mut seen = std::collections::BTreeSet::new();
        for &wd in &st.world_delays {
            seen.insert(wd);
        }
        assert!(seen.len() > 1);

        // Duplicate actuator slot must fail compile.
        let dup_cfg = ActionManagerCfg {
            terms: vec![
                ActionTermCfg {
                    name: "all".into(),
                    term: ActionTerm::JointPosition {
                        mask: JointMask::ActuatedAll,
                        scale: None,
                        use_default_offset: true,
                        clip: None,
                    },
                },
                ActionTermCfg {
                    name: "wheels".into(),
                    term: ActionTerm::JointVelocity {
                        mask: JointMask::VelocityOnly,
                        scale: None,
                        clip: None,
                    },
                },
            ],
            ..Default::default()
        };
        assert!(ActionManager::compile(&dup_cfg, &model, d).is_err());

        // Zero action_dim (e.g. VelocityOnly on humanoid with no velocity joints) must fail compile.
        let g1 = Model::new()?;
        let empty_cfg = ActionManagerCfg {
            terms: vec![ActionTermCfg {
                name: "wheels_only".into(),
                term: ActionTerm::JointVelocity {
                    mask: JointMask::VelocityOnly,
                    scale: None,
                    clip: None,
                },
            }],
            ..Default::default()
        };
        assert!(ActionManager::compile(&empty_cfg, &g1, d).is_err());
        Ok(())
    }
}
