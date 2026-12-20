//! Composable, differentiable action manager (`ActionManager`) driven by
//! [`crate::managers::ActionManagerCfg`].
//!
//! Partitions policy output vectors `[N, action_dim]` across ordered [`crate::managers::ActionTerm`]
//! slices (`JointPosition`, `JointVelocity`, `JointEffort`), applies optional exponential
//! low-pass filtering and sim-to-real step delay ring buffers, and maps onto simulator
//! actuator slots `[N, nu]`.

use crate::assets::Model;
use crate::envs::{ActionSpec, JointMask};
use crate::managers::command_manager::{CommandManager, CommandSnapshot};
use crate::managers::{ActionManagerCfg, ActionTerm};
use crate::{Error, Result};
use burn::tensor::{Bool, Device, Tensor, TensorData};
use surprise_random::Key;

/// Pluggable frozen/residual base controller (e.g., pretrained ONNX standing/locomotion policy)
/// supplying a dynamic per-step PD setpoint offset `[N, action_dim]` to [`ActionManager`].
pub trait BaseController: Send + Sync {
    /// Initializes controller state for all environments and returns the initial base control
    /// `[N, action_dim]`.
    fn reset_all(
        &mut self,
        qpos: &Tensor<2>,
        qvel: &Tensor<2>,
        commands: &CommandManager,
        device: &Device,
    ) -> Result<Tensor<2>>;

    /// Resets controller state on worlds where `mask` / `done_vec` is `true` and returns the
    /// updated base control `[N, action_dim]`.
    fn reset_masked(
        &mut self,
        mask: &Tensor<1, Bool>,
        done_vec: &[bool],
        qpos: &Tensor<2>,
        qvel: &Tensor<2>,
        commands: &CommandManager,
        device: &Device,
    ) -> Result<Tensor<2>>;

    /// Advances controller state by one control step and returns the next base control
    /// `[N, action_dim]`.
    fn step(
        &mut self,
        qpos: &Tensor<2>,
        qvel: &Tensor<2>,
        commands: &CommandManager,
        device: &Device,
    ) -> Result<Tensor<2>>;

    /// Returns the most recently computed base control `[N, action_dim]`, if initialized.
    fn current_base_ctrl(&self) -> Option<&Tensor<2>>;

    /// Captures an immutable opaque snapshot of controller state for BPTT tape replay.
    fn snapshot(&self) -> CommandSnapshot;

    /// Clones this controller restored to a previously captured [`CommandSnapshot`].
    fn clone_with_snapshot(&self, snap: &CommandSnapshot) -> Result<Box<dyn BaseController>>;

    /// Returns `true` when [`Self::splice_from_snapshot`] can update controller state purely on
    /// GPU without requiring a host `done_vec`.
    fn supports_gpu_splice(&self) -> bool {
        false
    }

    /// Optional zero-sync pure-GPU splice from a pre-sampled [`CommandSnapshot`].
    /// Returns `Ok(true)` when handled completely on-device.
    fn splice_from_snapshot(
        &mut self,
        _mask: &Tensor<1, Bool>,
        _snap: &CommandSnapshot,
        _device: &Device,
    ) -> Result<bool> {
        Ok(false)
    }
}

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
    joint: usize,
    slot: usize,
    scale: f64,
    offset: f64,
    ctrl_lo: f64,
    ctrl_hi: f64,
    is_velocity: bool,
    clip: Option<[f32; 2]>,
}

/// Compiled, differentiable action processor for arbitrary robots.
#[derive(Clone)]
pub struct ActionManager {
    cfg: ActionManagerCfg,
    action_dim: usize,
    num_actuators: usize,
    action_scales: Vec<f64>,
    action_velocity_flags: Vec<bool>,
    action_joint_indices: Vec<usize>,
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

fn resolve_mask_entries(
    mask: &JointMask,
    model: &Model,
    active_entity_name: &str,
) -> Result<Vec<(usize, usize)>> {
    let nj = model.joints();
    if let JointMask::Entity(entity_cfg) = mask {
        let joint_ids = entity_cfg.resolve_joints_for_entity(model, active_entity_name)?;
        let mut selected = Vec::with_capacity(joint_ids.len());
        for j in joint_ids {
            if j >= nj {
                return Err(Error::IndexOutOfRange {
                    context: "ActionManager entity joint",
                    index: j,
                    len: nj,
                });
            }
            let slot = model
                .actuated_joint_indices
                .iter()
                .zip(model.actuator_slots.iter())
                .find_map(|(&act_j, &slot)| (act_j == j).then_some(slot))
                .ok_or_else(|| Error::InvalidConfig {
                    field: "actions.mask",
                    reason: format!(
                        "selected joint `{}` (index {j}) in entity `{}` is not actuated in `{}`",
                        model.joint_name(j),
                        entity_cfg.name,
                        model.id
                    ),
                })?;
            selected.push((j, slot));
        }
        return Ok(selected);
    }

    let pairs = model
        .actuated_joint_indices
        .iter()
        .copied()
        .zip(model.actuator_slots.iter().copied());

    let mut selected = Vec::new();
    for (j, slot) in pairs {
        if j >= nj {
            return Err(Error::IndexOutOfRange {
                context: "ActionManager actuated joint",
                index: j,
                len: nj,
            });
        }
        let keep = match mask {
            JointMask::All | JointMask::ActuatedAll => true,
            JointMask::PositionOnly | JointMask::ActuatedPositionOnly => !model.velocity_joints[j],
            JointMask::VelocityOnly => model.velocity_joints[j],
            JointMask::Entity(_) => unreachable!("JointMask::Entity handled above"),
        };
        if keep {
            selected.push((j, slot));
        }
    }
    Ok(selected)
}

impl ActionManager {
    /// Compiles an [`ActionManagerCfg`] against a robot [`Model`] on `device` assuming
    /// the default `"robot"` articulation.
    pub fn compile(cfg: &ActionManagerCfg, model: &Model, device: &Device) -> Result<Self> {
        Self::compile_for_entity(cfg, model, "robot", device)
    }

    /// Compiles an [`ActionManagerCfg`] against a robot [`Model`] for `active_entity_name`
    /// on `device`.
    pub fn compile_for_entity(
        cfg: &ActionManagerCfg,
        model: &Model,
        active_entity_name: &str,
        device: &Device,
    ) -> Result<Self> {
        cfg.validate()?;
        if model.actuated_joint_indices.len() != model.actuator_slots.len() {
            return Err(Error::ShapeMismatch {
                context: "ActionManager::compile actuator_slots",
                expected: format!("len {}", model.actuated_joint_indices.len()),
                actual: format!("len {}", model.actuator_slots.len()),
            });
        }
        let num_actuators = model.num_actuators();
        let nj = model.joints();
        let mut used_slots = vec![false; num_actuators];
        let mut entries = Vec::new();

        let mut push_entry = |entry: CompiledEntry| -> Result<()> {
            if entry.slot >= num_actuators {
                return Err(Error::IndexOutOfRange {
                    context: "ActionManager actuator slot",
                    index: entry.slot,
                    len: num_actuators,
                });
            }
            if used_slots[entry.slot] {
                return Err(Error::DuplicateName {
                    kind: "actuator slot",
                    name: entry.slot.to_string(),
                });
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
                    return Err(Error::IndexOutOfRange {
                        context: "ActionManager actuated joint",
                        index: j,
                        len: nj,
                    });
                }
                push_entry(CompiledEntry {
                    joint: j,
                    slot,
                    scale,
                    offset: model.offset[j],
                    ctrl_lo: model.control[0][j],
                    ctrl_hi: model.control[1][j],
                    is_velocity: model.velocity_joints[j],
                    clip: None,
                })?;
            }
        } else {
            for term_cfg in &cfg.terms {
                match &term_cfg.term {
                    ActionTerm::JointPosition {
                        mask,
                        scale,
                        use_default_offset,
                        clip,
                    } => {
                        for (j, slot) in resolve_mask_entries(mask, model, active_entity_name)? {
                            if model.velocity_joints[j] {
                                return Err(Error::IncompatibleActuatorMode {
                                    term: term_cfg.name.clone(),
                                    joint: model.joint_name(j).into_owned(),
                                    reason: "JointPosition cannot drive a velocity-mode actuator",
                                });
                            }
                            push_entry(CompiledEntry {
                                joint: j,
                                slot,
                                scale: scale.map_or(model.scale[j], f64::from),
                                offset: if *use_default_offset {
                                    model.offset[j]
                                } else {
                                    0.0
                                },
                                ctrl_lo: model.control[0][j],
                                ctrl_hi: model.control[1][j],
                                is_velocity: false,
                                clip: *clip,
                            })?;
                        }
                    }
                    ActionTerm::JointVelocity { mask, scale, clip } => {
                        for (j, slot) in resolve_mask_entries(mask, model, active_entity_name)? {
                            if !model.velocity_joints[j] {
                                return Err(Error::IncompatibleActuatorMode {
                                    term: term_cfg.name.clone(),
                                    joint: model.joint_name(j).into_owned(),
                                    reason: "JointVelocity cannot drive a position-mode actuator",
                                });
                            }
                            push_entry(CompiledEntry {
                                joint: j,
                                slot,
                                scale: scale.map_or(model.scale[j], f64::from),
                                offset: 0.0,
                                ctrl_lo: -1.0e6,
                                ctrl_hi: 1.0e6,
                                is_velocity: true,
                                clip: *clip,
                            })?;
                        }
                    }
                    ActionTerm::JointEffort { mask, scale, clip } => {
                        for (j, slot) in resolve_mask_entries(mask, model, active_entity_name)? {
                            if model.links.get(j + 1).is_some_and(|l| l.stiffness > 0.0) {
                                return Err(Error::IncompatibleActuatorMode {
                                    term: term_cfg.name.clone(),
                                    joint: model.joint_name(j).into_owned(),
                                    reason: "JointEffort cannot drive a PD position servo (stiffness > 0)",
                                });
                            }
                            push_entry(CompiledEntry {
                                joint: j,
                                slot,
                                scale: f64::from(*scale),
                                offset: 0.0,
                                ctrl_lo: -1.0e6,
                                ctrl_hi: 1.0e6,
                                is_velocity: false,
                                clip: *clip,
                            })?;
                        }
                    }
                }
            }
        }

        let action_dim = entries.len();
        if action_dim == 0 {
            return Err(Error::InvalidConfig {
                field: "actions.terms",
                reason: "ActionManager compiled zero action dimensions".into(),
            });
        }

        let action_scales: Vec<f64> = entries.iter().map(|e| e.scale).collect();
        let action_velocity_flags: Vec<bool> = entries.iter().map(|e| e.is_velocity).collect();
        let action_joint_indices: Vec<usize> = entries.iter().map(|e| e.joint).collect();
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

        let scale_tensor = param_row(&action_scales, device);
        Ok(Self {
            cfg: cfg.clone(),
            action_dim,
            num_actuators,
            action_scales,
            action_velocity_flags,
            action_joint_indices,
            device: device.clone(),
            scale: scale_tensor,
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
    pub fn action_spec(&self) -> ActionSpec {
        ActionSpec {
            dim: self.action_dim,
        }
    }

    #[must_use]
    pub fn action_scales(&self) -> &[f64] {
        &self.action_scales
    }

    #[must_use]
    pub fn action_scale_tensor(&self) -> Tensor<1> {
        self.scale.clone().squeeze_dim(0)
    }

    #[must_use]
    pub fn action_velocity_flags(&self) -> &[bool] {
        &self.action_velocity_flags
    }

    #[must_use]
    pub fn action_joint_indices(&self) -> &[usize] {
        &self.action_joint_indices
    }

    #[must_use]
    pub fn num_actuators(&self) -> usize {
        self.num_actuators
    }

    #[must_use]
    pub fn cfg(&self) -> &ActionManagerCfg {
        &self.cfg
    }

    /// Returns `true` when step delay (`max_steps == 0`) and low-pass filtering
    /// (`filter.alpha == 1.0`) are both inactive, so [`Self::process_with_base`] reduces
    /// to a stateless [`Self::map_action_with_base`] whose exact VJP is given by
    /// [`Self::vjp_direct_with_base`].
    #[must_use]
    pub fn is_direct_linear(&self) -> bool {
        self.cfg.delay.max_steps == 0 && (self.cfg.filter.alpha - 1.0).abs() <= f32::EPSILON
    }

    /// Exact analytical VJP of [`Self::map_action_with_base`] with respect to `raw_action`
    /// (`[N, action_dim]`), avoiding Burn autodiff graph construction while matching Burn's
    /// `max_pair`/`min_pair` boundary subgradients identically.
    pub fn vjp_direct_with_base(
        &self,
        raw_action: &Tensor<2>,
        base_ctrl: Option<&Tensor<2>>,
        d_ctrl: &Tensor<2>,
    ) -> Result<Tensor<2>> {
        let [n, action_cols] = raw_action.dims();
        if action_cols != self.action_dim {
            return Err(Error::ShapeMismatch {
                context: "ActionManager::vjp_direct_with_base raw_action",
                expected: format!("[{n}, {}]", self.action_dim),
                actual: format!("[{n}, {action_cols}]"),
            });
        }
        let [dn, du] = d_ctrl.dims();
        if dn != n || du != self.num_actuators {
            return Err(Error::ShapeMismatch {
                context: "ActionManager::vjp_direct_with_base d_ctrl",
                expected: format!("[{n}, {}]", self.num_actuators),
                actual: format!("[{dn}, {du}]"),
            });
        }
        if let Some(bc) = base_ctrl {
            let [bn, bd] = bc.dims();
            if bn != n || bd != self.action_dim {
                return Err(Error::ShapeMismatch {
                    context: "ActionManager::vjp_direct_with_base base_ctrl",
                    expected: format!("[{n}, {}]", self.action_dim),
                    actual: format!("[{bn}, {bd}]"),
                });
            }
        }

        let raw = raw_action.clone().inner();
        let d_ctrl_inner = d_ctrl.clone().inner();

        let (clipped, clip_zero_mask) = if let Some(clip) = &self.clip {
            let lo = clip.lo.clone().expand([n, self.action_dim]);
            let hi = clip.hi.clone().expand([n, self.action_dim]);
            let below = raw.clone().lower(lo.clone());
            let u = raw.clone().mask_where(below.clone(), lo);
            let above = hi.clone().lower(u.clone());
            let clamped = u.mask_where(above.clone(), hi);
            let clipped_zero = below.bool_or(above);
            match &clip.mask {
                Some(mask) => {
                    let m = mask.clone().expand([n, self.action_dim]);
                    (
                        raw.mask_where(m.clone(), clamped),
                        Some(clipped_zero.bool_and(m)),
                    )
                }
                None => (clamped, Some(clipped_zero)),
            }
        } else {
            (raw, None)
        };

        let offset = match base_ctrl {
            Some(bc) => bc.clone().inner(),
            None => self.offset.clone(),
        };
        let pre_ctrl = clipped * self.scale.clone() + offset;

        let d_scaled = match &self.scatter_mat {
            Some(mat) => d_ctrl_inner.matmul(mat.clone().transpose()),
            None => d_ctrl_inner,
        };

        let ctrl_lo = self.ctrl_lo.clone().expand([n, self.action_dim]);
        let ctrl_hi = self.ctrl_hi.clone().expand([n, self.action_dim]);
        let ctrl_below = pre_ctrl.clone().lower(ctrl_lo.clone());
        let ctrl_u = pre_ctrl.mask_where(ctrl_below.clone(), ctrl_lo);
        let ctrl_above = ctrl_hi.lower(ctrl_u);
        let ctrl_clamped = ctrl_below.bool_or(ctrl_above);
        let d_pre_ctrl = d_scaled.mask_fill(ctrl_clamped, 0.0);

        let d_clipped = d_pre_ctrl * self.scale.clone();
        let d_raw = match clip_zero_mask {
            Some(zero_mask) => d_clipped.mask_fill(zero_mask, 0.0),
            None => d_clipped,
        };
        Ok(d_raw)
    }

    fn apply_clip(&self, filtered: &Tensor<2>) -> Tensor<2> {
        let [n, _] = filtered.dims();
        if let Some(clip) = &self.clip {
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
        }
    }

    /// Maps an already-filtered action `[N, action_dim]` through clip, scale/offset, ctrl limits,
    /// and actuator-slot scatter into `[N, nu]`.
    #[must_use]
    pub fn map_action(&self, filtered: &Tensor<2>) -> Tensor<2> {
        let clipped = self.apply_clip(filtered);
        let scaled = (clipped * self.scale.clone() + self.offset.clone())
            .max_pair(self.ctrl_lo.clone())
            .min_pair(self.ctrl_hi.clone());
        match &self.scatter_mat {
            Some(mat) => scaled.matmul(mat.clone()),
            None => scaled,
        }
    }

    /// Maps an already-filtered action `[N, action_dim]` through clip, scale, dynamic `base_ctrl`
    /// offset (detached from autodiff when `Some`, otherwise static default offset), actuator
    /// limits, and actuator-slot scatter into `[N, nu]`.
    pub fn map_action_with_base(
        &self,
        filtered: &Tensor<2>,
        base_ctrl: Option<&Tensor<2>>,
    ) -> Result<Tensor<2>> {
        let Some(bc) = base_ctrl else {
            return Ok(self.map_action(filtered));
        };
        let [n, action_cols] = filtered.dims();
        if action_cols != self.action_dim {
            return Err(Error::ShapeMismatch {
                context: "ActionManager::map_action_with_base filtered",
                expected: format!("[{n}, {}]", self.action_dim),
                actual: format!("[{n}, {action_cols}]"),
            });
        }
        let [bn, bd] = bc.dims();
        if bn != n || bd != self.action_dim {
            return Err(Error::ShapeMismatch {
                context: "ActionManager::map_action_with_base base_ctrl",
                expected: format!("[{n}, {}]", self.action_dim),
                actual: format!("[{bn}, {bd}]"),
            });
        }
        let clipped = self.apply_clip(filtered);
        let scaled = (clipped * self.scale.clone() + bc.clone().inner())
            .max_pair(self.ctrl_lo.clone())
            .min_pair(self.ctrl_hi.clone());
        Ok(match &self.scatter_mat {
            Some(mat) => scaled.matmul(mat.clone()),
            None => scaled,
        })
    }

    /// Initializes zero action filter and delay ring buffers for `count` worlds.
    pub fn reset(&self, count: usize, key: Key) -> Result<ActionState> {
        if count == 0 {
            return Err(Error::InvalidConfig {
                field: "actions.reset.count",
                reason: "ActionManager::reset requires count >= 1".into(),
            });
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
            return Err(Error::ShapeMismatch {
                context: "ActionManager::splice last_filtered",
                expected: format!("[{n}, {}]", self.action_dim),
                actual: format!(
                    "reset={:?}, next={:?}",
                    reset.last_filtered.dims(),
                    next.last_filtered.dims()
                ),
            });
        }
        if reset.delay_buffer.len() != next.delay_buffer.len() {
            return Err(Error::ShapeMismatch {
                context: "ActionManager::splice delay_buffer",
                expected: format!("len {}", reset.delay_buffer.len()),
                actual: format!("len {}", next.delay_buffer.len()),
            });
        }
        if reset.world_delays.len() != n || next.world_delays.len() != n {
            return Err(Error::ShapeMismatch {
                context: "ActionManager::splice world_delays",
                expected: format!("len {n}"),
                actual: format!(
                    "reset={}, next={}",
                    reset.world_delays.len(),
                    next.world_delays.len()
                ),
            });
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
                return Err(Error::ShapeMismatch {
                    context: "ActionManager::splice delay slot",
                    expected: format!("[{n}, {}]", self.action_dim),
                    actual: format!("next={:?}, reset={:?}", n_slot.dims(), r_slot.dims()),
                });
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

    fn process_delay_and_filter(
        &self,
        state: &ActionState,
        raw_action: &Tensor<2>,
    ) -> Result<(Tensor<2>, ActionState)> {
        let [n, action_cols] = raw_action.dims();
        if n == 0 {
            return Err(Error::ShapeMismatch {
                context: "ActionManager::process raw_action",
                expected: format!("[>=1, {}]", self.action_dim),
                actual: format!("[0, {action_cols}]"),
            });
        }
        if action_cols != self.action_dim {
            return Err(Error::ShapeMismatch {
                context: "ActionManager::process raw_action",
                expected: format!("[{n}, {}]", self.action_dim),
                actual: format!("[{n}, {action_cols}]"),
            });
        }
        if state.last_filtered.dims() != [n, self.action_dim] {
            return Err(Error::ShapeMismatch {
                context: "ActionState::last_filtered",
                expected: format!("[{n}, {}]", self.action_dim),
                actual: format!("{:?}", state.last_filtered.dims()),
            });
        }
        let max_steps = self.cfg.delay.max_steps as usize;
        let expected_depth = max_steps.max(1);
        if state.delay_buffer.len() != expected_depth {
            return Err(Error::ShapeMismatch {
                context: "ActionState::delay_buffer",
                expected: format!("len {expected_depth}"),
                actual: format!("len {}", state.delay_buffer.len()),
            });
        }
        if state.world_delays.len() != n {
            return Err(Error::ShapeMismatch {
                context: "ActionState::world_delays",
                expected: format!("len {n}"),
                actual: format!("len {}", state.world_delays.len()),
            });
        }

        let (delayed, next_delay_buffer) = if max_steps == 0 {
            (raw_action.clone(), vec![raw_action.clone()])
        } else {
            for slot in &state.delay_buffer {
                if slot.dims() != [n, self.action_dim] {
                    return Err(Error::ShapeMismatch {
                        context: "ActionState::delay_buffer slot",
                        expected: format!("[{n}, {}]", self.action_dim),
                        actual: format!("{:?}", slot.dims()),
                    });
                }
            }
            for &wd in &state.world_delays {
                if (wd as usize) > max_steps {
                    return Err(Error::IndexOutOfRange {
                        context: "ActionState::world_delays",
                        index: wd as usize,
                        len: max_steps + 1,
                    });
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

        let next_state = ActionState {
            last_filtered: filtered.clone(),
            delay_buffer: next_delay_buffer,
            world_delays: state.world_delays.clone(),
        };
        Ok((filtered, next_state))
    }

    /// Processes a policy action `[N, action_dim]` through delay, low-pass filter, and
    /// registered [`ActionTerm`] slices into simulator controls `[N, nu]` + updated [`ActionState`].
    pub fn process(
        &self,
        state: &ActionState,
        raw_action: &Tensor<2>,
    ) -> Result<(Tensor<2>, ActionState)> {
        self.process_with_base(state, raw_action, None)
    }

    /// Processes a policy action `[N, action_dim]` through delay, low-pass filter, and
    /// registered [`ActionTerm`] slices using an optional dynamic base setpoint `base_ctrl`
    /// (`[N, action_dim]`, detached from autodiff) instead of the static default pose offset.
    pub fn process_with_base(
        &self,
        state: &ActionState,
        raw_action: &Tensor<2>,
        base_ctrl: Option<&Tensor<2>>,
    ) -> Result<(Tensor<2>, ActionState)> {
        let (filtered, next_state) = self.process_delay_and_filter(state, raw_action)?;
        let ctrl = self.map_action_with_base(&filtered, base_ctrl)?;
        Ok((ctrl, next_state))
    }

    /// Applies delay, low-pass filter, scaling, optional dynamic `base_ctrl` offset (detached),
    /// actuator control limits, and slot scatter, returning simulator controls `[N, nu]`.
    pub fn apply_with_base(
        &self,
        state: &ActionState,
        raw_action: &Tensor<2>,
        base_ctrl: Option<&Tensor<2>>,
    ) -> Result<Tensor<2>> {
        let (ctrl, _) = self.process_with_base(state, raw_action, base_ctrl)?;
        Ok(ctrl)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assets::{FootCapsule, Link, RobotSpec};
    use crate::managers::{ActionDelayCfg, ActionFilterCfg, ActionTermCfg};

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
            let is_wheel = i == 3 || i == 8;
            links.push(Link {
                name: format!("link_{i}"),
                parent: 0,
                offset: [0.0, 0.0, -0.05],
                rotation: [1.0, 0.0, 0.0, 0.0],
                axis: [0.0, 1.0, 0.0],
                joint: format!("j_{i}"),
                limit: [-2.0, 2.0],
                stiffness: if is_wheel { 0.0 } else { 40.0 },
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
            feet: vec![FootCapsule {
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
            ctrl_limit_scale_margin: None,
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
    fn default_model_mapping_handles_underactuated_robot_and_passive_slots() -> Result<()> {
        let d = &Device::flex();
        let model = underactuated_wheel_legged_model()?;
        let am = ActionManager::compile(&ActionManagerCfg::model_default(), &model, d)?;
        assert_eq!(am.action_dim(), 6);
        assert_eq!(am.num_actuators(), 8);

        let am_state = am.reset(2, Key::seed(2))?;
        let raw_vals = vec![
            1.0f32, -0.5, 0.4, -0.2, 0.8, 0.6, // world 0
            -0.3, 1.0, 0.0, 0.5, -1.0, -0.4, // world 1
        ];
        let raw = Tensor::from_data(TensorData::new(raw_vals.clone(), [2, 6]), d);

        let (actual_t, _) = am.process(&am_state, &raw)?;
        assert_eq!(actual_t.dims(), [2, 8]);
        let actual = actual_t.try_into_data()?.try_into_vec_as::<f32>()?;

        let scales = am.action_scales();
        let vel_flags = am.action_velocity_flags();
        let actuated: Vec<usize> = (0..model.joints())
            .filter(|&j| model.is_actuated_joint(j))
            .collect();
        for w in 0..2 {
            for (j, &joint_idx) in actuated.iter().enumerate() {
                let raw_val = raw_vals[w * 6 + j];
                let expected = if vel_flags[j] {
                    raw_val * scales[j] as f32
                } else {
                    (model.offset[joint_idx] as f32 + raw_val * scales[j] as f32).clamp(-2.0, 2.0)
                };
                let got = actual[w * 8 + j];
                assert!(
                    (got - expected).abs() < 1e-5,
                    "world {w} action {j} (joint {joint_idx}): got={got}, expected={expected}"
                );
            }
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

    #[test]
    fn rejects_incompatible_actuator_modes_and_exposes_metadata() -> Result<()> {
        let d = &Device::flex();
        let model = underactuated_wheel_legged_model()?;

        // JointEffort on PD position joints (stiffness > 0) must fail with IncompatibleActuatorMode.
        let bad_effort = ActionManagerCfg {
            terms: vec![ActionTermCfg {
                name: "bad_effort".into(),
                term: ActionTerm::JointEffort {
                    mask: JointMask::ActuatedPositionOnly,
                    scale: 10.0,
                    clip: None,
                },
            }],
            ..Default::default()
        };
        assert!(matches!(
            ActionManager::compile(&bad_effort, &model, d),
            Err(Error::IncompatibleActuatorMode { ref term, .. }) if term == "bad_effort"
        ));

        // JointVelocity on position joints must fail with IncompatibleActuatorMode.
        let bad_vel = ActionManagerCfg {
            terms: vec![ActionTermCfg {
                name: "bad_vel".into(),
                term: ActionTerm::JointVelocity {
                    mask: JointMask::ActuatedPositionOnly,
                    scale: None,
                    clip: None,
                },
            }],
            ..Default::default()
        };
        assert!(matches!(
            ActionManager::compile(&bad_vel, &model, d),
            Err(Error::IncompatibleActuatorMode { ref term, .. }) if term == "bad_vel"
        ));

        // JointPosition on velocity wheels must fail with IncompatibleActuatorMode.
        let bad_pos = ActionManagerCfg {
            terms: vec![ActionTermCfg {
                name: "bad_pos".into(),
                term: ActionTerm::JointPosition {
                    mask: JointMask::VelocityOnly,
                    scale: None,
                    use_default_offset: true,
                    clip: None,
                },
            }],
            ..Default::default()
        };
        assert!(matches!(
            ActionManager::compile(&bad_pos, &model, d),
            Err(Error::IncompatibleActuatorMode { ref term, .. }) if term == "bad_pos"
        ));

        // Duplicate actuator slot must fail with DuplicateName.
        let dup_pos = ActionManagerCfg {
            terms: vec![
                ActionTermCfg {
                    name: "legs_a".into(),
                    term: ActionTerm::JointPosition {
                        mask: JointMask::ActuatedPositionOnly,
                        scale: None,
                        use_default_offset: true,
                        clip: None,
                    },
                },
                ActionTermCfg {
                    name: "legs_b".into(),
                    term: ActionTerm::JointPosition {
                        mask: JointMask::ActuatedPositionOnly,
                        scale: None,
                        use_default_offset: true,
                        clip: None,
                    },
                },
            ],
            ..Default::default()
        };
        assert!(matches!(
            ActionManager::compile(&dup_pos, &model, d),
            Err(Error::DuplicateName {
                kind: "actuator slot",
                ..
            })
        ));

        // Valid wheel_legged exposes accurate action_spec, scales, velocity flags, and joint indices.
        let wl = ActionManager::compile(&ActionManagerCfg::wheel_legged(), &model, d)?;
        assert_eq!(wl.action_spec(), ActionSpec { dim: 6 });
        assert_eq!(wl.action_joint_indices(), &[0, 3, 5, 8, 2, 7]);
        assert_eq!(
            wl.action_velocity_flags(),
            &[false, false, false, false, true, true]
        );
        assert_eq!(wl.action_scales(), &[0.25, 0.25, 0.25, 0.25, 15.0, 15.0]);
        assert_eq!(wl.action_scale_tensor().dims(), [6]);
        Ok(())
    }

    #[test]
    fn scene_entity_mask_preserves_order_and_rejects_passive_joints() -> Result<()> {
        use crate::scene::SceneEntityCfg;

        let d = &Device::flex();
        let model = underactuated_wheel_legged_model()?;

        // Select actuated position joints j_9 (idx 8 -> slot 5) before j_1 (idx 0 -> slot 0)
        // with preserve_order = true.
        let ordered_cfg = ActionManagerCfg {
            terms: vec![ActionTermCfg {
                name: "ordered_legs".into(),
                term: ActionTerm::JointPosition {
                    mask: JointMask::Entity(
                        SceneEntityCfg::joints(["j_9", "j_1"]).preserve_order(true),
                    ),
                    scale: Some(1.0),
                    use_default_offset: false,
                    clip: None,
                },
            }],
            ..Default::default()
        };
        let am = ActionManager::compile(&ordered_cfg, &model, d)?;
        assert_eq!(am.action_joint_indices(), &[8, 0]);
        let st = am.reset(1, Key::seed(12))?;
        let raw = Tensor::from_data(TensorData::new(vec![0.75f32, -0.25], [1, 2]), d);
        let (ctrl, _) = am.process(&st, &raw)?;
        let c = ctrl.try_into_data()?.try_into_vec_as::<f32>()?;
        assert!((c[5] - 0.75).abs() < 1e-5);
        assert!((c[0] - (-0.25)).abs() < 1e-5);

        // Selecting a passive joint (j_2 = index 1, not in actuated_joint_indices) must fail.
        let passive_cfg = ActionManagerCfg {
            terms: vec![ActionTermCfg {
                name: "passive_leg".into(),
                term: ActionTerm::JointPosition {
                    mask: JointMask::Entity(SceneEntityCfg::joints(["j_2"])),
                    scale: None,
                    use_default_offset: true,
                    clip: None,
                },
            }],
            ..Default::default()
        };
        assert!(matches!(
            ActionManager::compile(&passive_cfg, &model, d),
            Err(Error::InvalidConfig {
                field: "actions.mask",
                ..
            })
        ));
        Ok(())
    }

    #[test]
    fn apply_with_base_overrides_offset_detaches_base_and_clamps() -> Result<()> {
        let d = &Device::flex();
        let model = Model::new()?;
        let am = ActionManager::compile(&ActionManagerCfg::model_default(), &model, d)?;
        let st = am.reset(2, Key::seed(55))?;
        let dim = am.action_dim();

        let raw = Tensor::from_data(TensorData::new(vec![0.5f32; 2 * dim], [2, dim]), d)
            .inner()
            .autodiff()
            .require_grad();
        let base_leaf = Tensor::from_data(TensorData::new(vec![0.25f32; 2 * dim], [2, dim]), d)
            .inner()
            .autodiff()
            .require_grad();

        let ctrl = am.apply_with_base(&st, &raw, Some(&base_leaf))?;
        let vals = ctrl.clone().try_into_data()?.try_into_vec_as::<f32>()?;
        let scales = am.action_scales();
        for j in 0..dim {
            let expected =
                (0.5 * scales[j] + 0.25).clamp(model.control[0][j], model.control[1][j]) as f32;
            assert!(
                (vals[j] - expected).abs() < 1e-5,
                "joint {j}: got {}, expected {expected}",
                vals[j]
            );
        }

        // Gradients must flow into `raw` and MUST NOT flow into detached `base_leaf`.
        let grads = ctrl.sum().backward();
        assert!(raw.grad(&grads).is_some());
        assert!(base_leaf.grad(&grads).is_none());

        // Mismatched base_ctrl shape returns ShapeMismatch cleanly.
        let bad_base = Tensor::zeros([2, dim + 1], d);
        assert!(matches!(
            am.apply_with_base(&st, &raw.inner(), Some(&bad_base)),
            Err(Error::ShapeMismatch { .. })
        ));
        Ok(())
    }

    #[test]
    fn vjp_direct_with_base_matches_autodiff_across_interior_clamped_scattered_and_base()
    -> Result<()> {
        let d = &Device::flex();
        let model = underactuated_wheel_legged_model()?;

        // Partial clip + scattered actuators (6 action dims -> 8 actuator slots), no delay/filter.
        let mut cfg = ActionManagerCfg::wheel_legged();
        cfg.terms.pop();
        cfg.upsert(ActionTermCfg {
            name: "leg_pos".into(),
            term: ActionTerm::JointPosition {
                mask: JointMask::ActuatedPositionOnly,
                scale: Some(1.5),
                use_default_offset: true,
                clip: Some([-1.0, 1.0]),
            },
        });
        cfg.upsert(ActionTermCfg {
            name: "wheel_vel".into(),
            term: ActionTerm::JointVelocity {
                mask: JointMask::VelocityOnly,
                scale: Some(15.0),
                clip: None,
            },
        });
        let am = ActionManager::compile(&cfg, &model, d)?;
        assert!(am.is_direct_linear());

        let mut delayed_cfg = cfg.clone();
        delayed_cfg.delay = ActionDelayCfg::fixed(1);
        assert!(!ActionManager::compile(&delayed_cfg, &model, d)?.is_direct_linear());
        let mut filtered_cfg = cfg;
        filtered_cfg.filter = ActionFilterCfg { alpha: 0.8 };
        assert!(!ActionManager::compile(&filtered_cfg, &model, d)?.is_direct_linear());

        // Covers: below clip (-2.0), exact clip lo (-1.0), interior (0.3), exact clip hi (1.0),
        // above clip (2.5), ctrl_lo/ctrl_hi saturation, and unclipped velocity slots.
        let raw_vals = vec![
            -2.0f32, -1.0, 0.3, 1.0, 0.5, -0.8, // world 0
            2.5, -0.2, 0.9, -0.9, -1.5, 2.0, // world 1
        ];
        let base_vals = vec![
            0.0f32, 0.0, 0.2, 1.8, 0.0, 0.0, // world 0 (j3 hits ctrl_hi=2.0)
            0.0, -1.9, 1.2, -1.5, 0.1, -0.1, // world 1 (j1 hits ctrl_lo=-2.0)
        ];
        let d_ctrl_vals = vec![
            0.7f32, -1.2, 0.4, -0.9, 1.5, 0.3, 9.0, -4.0, // world 0 (slots 6,7 passive)
            -0.5, 0.8, 1.1, -0.6, -0.4, 1.3, 3.0, 2.0, // world 1
        ];
        let raw = Tensor::from_data(TensorData::new(raw_vals, [2, 6]), d);
        let base = Tensor::from_data(TensorData::new(base_vals, [2, 6]), d);
        let d_ctrl = Tensor::from_data(TensorData::new(d_ctrl_vals, [2, 8]), d);

        for use_base in [false, true] {
            let base_opt = use_base.then_some(&base);
            let analytic = am
                .vjp_direct_with_base(&raw, base_opt, &d_ctrl)?
                .try_into_data()?
                .try_into_vec_as::<f32>()?;

            let leaf_raw = raw.clone().inner().autodiff().require_grad();
            let ctrl = am.map_action_with_base(&leaf_raw, base_opt)?;
            let grads = (ctrl * d_ctrl.clone().inner()).sum().backward();
            let autodiff = leaf_raw
                .grad(&grads)
                .ok_or_else(|| Error::Invalid("missing autodiff grad".into()))?
                .try_into_data()?
                .try_into_vec_as::<f32>()?;

            assert_eq!(analytic.len(), autodiff.len());
            for (i, (a, b)) in analytic.iter().zip(autodiff.iter()).enumerate() {
                assert!(
                    (a - b).abs() < 1e-6,
                    "vjp_direct_with_base(use_base={use_base})[{i}] analytic={a} autodiff={b}"
                );
            }
        }
        Ok(())
    }
}
