//! Zero-mocap differentiable velocity-command locomotion task (`VelocityTask`).
//!
//! Powered entirely by [`nabla_env::ManagerBasedRlEnvCfg`] and [`crate::ObsManager`]:
//! - Derives the nominal standing pose directly from [`Model::offset`] + [`Model::nominal_standing_z`].
//! - Generates body-frame 2D velocity commands `[vx, vy, wz]` via [`CommandTerm::Velocity2D`].
//! - Evaluates composable policy/critic observation groups (including 360-degree `sin/cos`
//!   wheel encoding) and fully differentiable locomotion rewards & terminations on Burn tensors.

use crate::curriculum_manager::CurriculumManager;
use crate::custom_terms::{
    CustomObsContext, CustomObsEntry, CustomObsFn, CustomObsTarget, CustomRewardEntry,
    CustomRewardFn, CustomStepContext, CustomTerminationEntry, CustomTerminationFn, CustomTerms,
};
use crate::geometry::{
    ChainStep, Kinematics, cat, conjugate, gravity, part, rotate, unit_root, yaw,
};
use crate::obs_manager::{JointSelection, ObsContext, ObsManager, TerrainSampler};
use crate::randomization::Randomization;
use crate::sensor_manager::SensorReadings;
use crate::{Error, Mode, Model, Result};
use burn::tensor::{Bool, Device, Tensor, TensorData, activation::relu};
use nabla_env::{
    ActionSpec, CommandTerm, GeneratedTerrain, JointMask, ManagerBasedRlEnvCfg, ObsGroupsSpec,
    PushEventSpec, PushGate, ResetRandomizationParams, RewardTerm, TaskFamily, TerminationKind,
    TerminationTerm,
};
use nabla_random::{Key, Keys};
use std::collections::BTreeMap;

/// Batched simulation state for [`VelocityTask`].
#[derive(Clone)]
pub struct VelocityState {
    pub qpos: Tensor<2>,
    pub qvel: Tensor<2>,
    pub warm: Tensor<2>,
    pub previous: Tensor<2>,
    pub commands: Tensor<2>,
    /// Optional per-world jump command state `[N, 3]`: `[active, target_height, phase]`.
    pub jump_state: Tensor<2>,
    pub friction: Tensor<1>,
    pub com: Tensor<2>,
    pub bias: Tensor<2>,
    pub steps: Vec<u32>,
    pub noise_keys: Keys,
}

/// Policy and critic observations emitted by [`VelocityTask::observe`].
pub struct VelocityObs {
    pub policy: Tensor<2>,
    pub critic: Tensor<2>,
}

struct ClearanceTarget {
    chain: Vec<ChainStep>,
    center: Tensor<2>,
    axes: [Tensor<2>; 3],
    radius: f32,
}

struct FootTarget {
    chain: Vec<ChainStep>,
    mid: Tensor<2>,
    radius: f64,
}

struct PdActuatorSpec {
    kp: Tensor<2>,
    kv: Tensor<2>,
    effort_limit: Tensor<2>,
    is_vel: Tensor<2>,
    is_pos: Tensor<2>,
    actuated_sel: JointSelection,
}

struct CompiledReward {
    name: String,
    kind: CompiledRewardKind,
}

enum CompiledRewardKind {
    TrackLinVelXY {
        weight: f64,
        inv_std_sq: f64,
    },
    TrackAngVelZ {
        weight: f64,
        inv_std_sq: f64,
    },
    BaseHeightTarget {
        weight: f64,
        target_z: f64,
        inv_std_sq: f64,
    },
    FlatOrientation {
        weight: f64,
    },
    LinVelZPenalty {
        weight: f64,
    },
    AngVelXYPenalty {
        weight: f64,
    },
    JointPosDefaultPenalty {
        weight: f64,
        sel: JointSelection,
    },
    ActionSmoothness {
        weight: f64,
    },
    ActionRate {
        weight: f64,
    },
    JointLimit {
        weight: f64,
    },
    AliveBonus {
        weight: f64,
    },
    TorsoClearancePenalty {
        weight: f64,
        margin: f64,
        linear: f64,
        quadratic: f64,
    },
    JumpApexHeight {
        weight: f64,
        inv_broad_sq: f64,
        inv_sharp_sq: f64,
    },
    FeetAirTime {
        weight: f64,
        threshold: f64,
    },
    FeetSlide {
        weight: f64,
    },
    UndesiredContacts {
        weight: f64,
        force_threshold: f64,
    },
    ActionL2 {
        weight: f64,
    },
    TorqueL2 {
        weight: f64,
    },
    JointAccL2 {
        weight: f64,
    },
}

#[derive(Clone, Copy)]
struct VelocityCommandSpec {
    lin_vel_x: [f32; 2],
    lin_vel_y: [f32; 2],
    ang_vel_z: [f32; 2],
    resample_prob: f32,
    standing_prob: f32,
}

#[derive(Clone, Copy)]
struct JumpCommandSpec {
    height_range: [f32; 2],
    duration_steps: u32,
    trigger_prob: f32,
    apex_phase: f64,
    apex_phase_std: f64,
}

fn data<const D: usize>(v: Vec<f32>, dims: [usize; D], d: &Device) -> Tensor<D> {
    Tensor::from_data(TensorData::new(v, dims), d)
}

fn record_breakdown_mean(
    breakdown: &mut BTreeMap<String, f64>,
    name: &str,
    contrib: &Tensor<1>,
) -> Result<()> {
    let mean_vec = contrib
        .clone()
        .inner()
        .mean()
        .try_into_data()?
        .try_into_vec_as::<f32>()?;
    let mean_scalar = f64::from(mean_vec.first().copied().unwrap_or(0.0));
    *breakdown.entry(name.to_owned()).or_insert(0.0) += mean_scalar;
    Ok(())
}

fn apply_termination_mask(
    kind: TerminationKind,
    mask: Tensor<1, Bool>,
    terminated: Tensor<1, Bool>,
    truncated: Tensor<1, Bool>,
) -> (Tensor<1, Bool>, Tensor<1, Bool>) {
    match kind {
        TerminationKind::Failure => (terminated.bool_or(mask), truncated),
        TerminationKind::TimeOut => (terminated, truncated.bool_or(mask)),
        _ => (terminated.bool_or(mask), truncated),
    }
}

/// Differentiable zero-mocap velocity locomotion & manager-based RL task.
pub struct VelocityTask {
    env_cfg: ManagerBasedRlEnvCfg,
    reset_params: ResetRandomizationParams,
    interval_pushes: Vec<PushEventSpec>,
    command_spec: Option<VelocityCommandSpec>,
    jump_spec: Option<JumpCommandSpec>,
    policy_obs: ObsManager,
    critic_obs: ObsManager,
    obs_spec: ObsGroupsSpec,
    action_spec: ActionSpec,
    model: Model,
    device: Device,
    nominal_z: f64,
    nominal_qpos: Tensor<2>,
    offset: Tensor<2>,
    action_offset: Tensor<2>,
    action_scale: Tensor<2>,
    action_lo: Tensor<2>,
    action_hi: Tensor<2>,
    action_to_ctrl: Option<Tensor<2>>,
    soft_lo: Tensor<2>,
    soft_hi: Tensor<2>,
    rewards: Vec<CompiledReward>,
    clearance_targets: Vec<ClearanceTarget>,
    foot_targets: Vec<FootTarget>,
    pd_actuators: Option<PdActuatorSpec>,
    custom: CustomTerms,
    terrain: Option<GeneratedTerrain>,
    terrain_sampler: Option<TerrainSampler>,
}

impl VelocityTask {
    /// Builds a [`VelocityTask`] for any robot [`Model`] driven by `env_cfg`.
    pub fn from_model_with_cfg(
        model: Model,
        env_cfg: ManagerBasedRlEnvCfg,
        device: &Device,
    ) -> Result<Self> {
        env_cfg
            .validate()
            .map_err(|e| Error::Invalid(e.to_string()))?;
        if !matches!(
            env_cfg.family,
            TaskFamily::VelocityLocomotion | TaskFamily::ManagerBased
        ) {
            return Err(Error::Invalid(format!(
                "VelocityTask requires TaskFamily::VelocityLocomotion or TaskFamily::ManagerBased, got {:?} (`{}`)",
                env_cfg.family, env_cfg.task_id
            )));
        }
        let command_spec = match env_cfg.commands.velocity_2d() {
            Some(CommandTerm::Velocity2D {
                lin_vel_x,
                lin_vel_y,
                ang_vel_z,
                resample_prob,
                standing_prob,
            }) => Some(VelocityCommandSpec {
                lin_vel_x,
                lin_vel_y,
                ang_vel_z,
                resample_prob,
                standing_prob,
            }),
            _ if env_cfg.family == TaskFamily::ManagerBased => None,
            _ => {
                return Err(Error::Invalid(
                    "VelocityTask requires a Velocity2D command term".into(),
                ));
            }
        };
        let jump_spec = match env_cfg.commands.jump() {
            Some(CommandTerm::Jump {
                height_range,
                duration_steps,
                trigger_prob,
                apex_phase,
                apex_phase_std,
            }) => Some(JumpCommandSpec {
                height_range,
                duration_steps,
                trigger_prob,
                apex_phase: f64::from(apex_phase),
                apex_phase_std: f64::from(apex_phase_std),
            }),
            _ => None,
        };
        let policy_group = env_cfg
            .observations
            .group("policy")
            .ok_or_else(|| Error::Invalid("missing `policy` observation group".into()))?;
        let critic_group = env_cfg
            .observations
            .group("critic")
            .ok_or_else(|| Error::Invalid("missing `critic` observation group".into()))?;
        let sensor_probe = crate::SensorManager::compile(
            &env_cfg.sensors,
            &model,
            None,
            env_cfg.sim.control_dt,
            device,
        )?;
        let contact_dim = sensor_probe.contact_dim().max(model.feet().len().max(1));
        let height_scan_dim = sensor_probe.height_scan_dim();
        let policy_obs = ObsManager::compile_with_sensors(
            policy_group,
            &model,
            contact_dim,
            height_scan_dim,
            env_cfg.observations.enable_corruption,
            device,
        )?;
        let critic_obs = ObsManager::compile_with_sensors(
            critic_group,
            &model,
            contact_dim,
            height_scan_dim,
            env_cfg.observations.enable_corruption,
            device,
        )?;
        let obs_spec = ObsGroupsSpec {
            groups: vec![policy_obs.spec(), critic_obs.spec()],
        };
        let action_spec = ActionSpec {
            dim: model.num_actions(),
        };
        let nominal_z = model.nominal_standing_z();
        let nj = model.joints();
        let mut q0 = vec![0.0f32; model.qpos()];
        q0[2] = nominal_z as f32;
        q0[3] = 1.0;
        for (dst, &src) in q0[7..].iter_mut().zip(&model.offset) {
            *dst = src as f32;
        }
        let nominal_qpos = data(q0, [1, model.qpos()], device);
        let parameter = |xs: &[f64]| {
            data(
                xs.iter().map(|&x| x as f32).collect(),
                [1, xs.len()],
                device,
            )
        };

        let mut rewards = Vec::with_capacity(env_cfg.rewards.terms.len());
        for entry in &env_cfg.rewards.terms {
            let kind = match entry.term {
                RewardTerm::TrackLinVelXY { std } => CompiledRewardKind::TrackLinVelXY {
                    weight: entry.weight,
                    inv_std_sq: 1.0 / (std * std),
                },
                RewardTerm::TrackAngVelZ { std } => CompiledRewardKind::TrackAngVelZ {
                    weight: entry.weight,
                    inv_std_sq: 1.0 / (std * std),
                },
                RewardTerm::BaseHeightTarget { target, std } => {
                    CompiledRewardKind::BaseHeightTarget {
                        weight: entry.weight,
                        target_z: if target > 0.0 { target } else { nominal_z },
                        inv_std_sq: 1.0 / (std * std),
                    }
                }
                RewardTerm::FlatOrientation => CompiledRewardKind::FlatOrientation {
                    weight: entry.weight,
                },
                RewardTerm::LinVelZPenalty => CompiledRewardKind::LinVelZPenalty {
                    weight: entry.weight,
                },
                RewardTerm::AngVelXYPenalty => CompiledRewardKind::AngVelXYPenalty {
                    weight: entry.weight,
                },
                RewardTerm::JointPosDefaultPenalty { mask } => {
                    CompiledRewardKind::JointPosDefaultPenalty {
                        weight: entry.weight,
                        sel: JointSelection::compile(mask, &model, device)?,
                    }
                }
                RewardTerm::ActionSmoothness => CompiledRewardKind::ActionSmoothness {
                    weight: entry.weight,
                },
                RewardTerm::ActionRate => CompiledRewardKind::ActionRate {
                    weight: entry.weight,
                },
                RewardTerm::JointLimit => CompiledRewardKind::JointLimit {
                    weight: entry.weight,
                },
                RewardTerm::AliveBonus => CompiledRewardKind::AliveBonus {
                    weight: entry.weight,
                },
                RewardTerm::TorsoClearancePenalty {
                    margin,
                    linear,
                    quadratic,
                } => CompiledRewardKind::TorsoClearancePenalty {
                    weight: entry.weight,
                    margin,
                    linear,
                    quadratic,
                },
                RewardTerm::JumpApexHeight {
                    broad_std,
                    sharp_std,
                } => {
                    if jump_spec.is_none() {
                        return Err(Error::Invalid(format!(
                            "reward `{}` requires a CommandTerm::Jump command",
                            entry.name
                        )));
                    }
                    CompiledRewardKind::JumpApexHeight {
                        weight: entry.weight,
                        inv_broad_sq: 1.0 / (broad_std * broad_std),
                        inv_sharp_sq: 1.0 / (sharp_std * sharp_std),
                    }
                }
                RewardTerm::FeetAirTime { threshold } => CompiledRewardKind::FeetAirTime {
                    weight: entry.weight,
                    threshold,
                },
                RewardTerm::FeetSlide => CompiledRewardKind::FeetSlide {
                    weight: entry.weight,
                },
                RewardTerm::UndesiredContacts { force_threshold } => {
                    CompiledRewardKind::UndesiredContacts {
                        weight: entry.weight,
                        force_threshold,
                    }
                }
                RewardTerm::ActionL2 => CompiledRewardKind::ActionL2 {
                    weight: entry.weight,
                },
                RewardTerm::TorqueL2 => CompiledRewardKind::TorqueL2 {
                    weight: entry.weight,
                },
                RewardTerm::JointAccL2 => CompiledRewardKind::JointAccL2 {
                    weight: entry.weight,
                },
                other => {
                    return Err(Error::Invalid(format!(
                        "unsupported VelocityTask reward term `{}`: {other:?}",
                        entry.name
                    )));
                }
            };
            rewards.push(CompiledReward {
                name: entry.name.clone(),
                kind,
            });
        }

        let clearance_targets = if env_cfg.uses_torso_clearance() {
            model
                .clearance_boxes
                .iter()
                .map(|cb| ClearanceTarget {
                    chain: Kinematics::chain(&model, cb.body, device),
                    center: parameter(&cb.center),
                    axes: [
                        parameter(&cb.axes[0]),
                        parameter(&cb.axes[1]),
                        parameter(&cb.axes[2]),
                    ],
                    radius: cb.radius as f32,
                })
                .collect()
        } else {
            Vec::new()
        };
        let uses_feet = jump_spec.is_some()
            || env_cfg
                .rewards
                .terms
                .iter()
                .any(|t| matches!(t.term, RewardTerm::FeetSlide));
        let foot_targets = if uses_feet {
            model
                .feet()
                .iter()
                .map(|foot| {
                    let mid = [
                        0.5 * (foot.points[0][0] + foot.points[1][0]),
                        0.5 * (foot.points[0][1] + foot.points[1][1]),
                        0.5 * (foot.points[0][2] + foot.points[1][2]),
                    ];
                    FootTarget {
                        chain: Kinematics::chain(&model, foot.body, device),
                        mid: parameter(&mid),
                        radius: foot.radius,
                    }
                })
                .collect()
        } else {
            Vec::new()
        };

        let reset_params = env_cfg.events.reset_params();
        let interval_pushes = env_cfg.events.interval_pushes();
        let offset = parameter(&model.offset);
        let act_offset_vals: Vec<f64> = model
            .actuated_joint_indices
            .iter()
            .map(|&j| model.offset[j])
            .collect();
        let act_scale_vals = model.action_scales_actuated();
        let act_lo_vals: Vec<f64> = model
            .actuated_joint_indices
            .iter()
            .map(|&j| model.control[0][j])
            .collect();
        let act_hi_vals: Vec<f64> = model
            .actuated_joint_indices
            .iter()
            .map(|&j| model.control[1][j])
            .collect();
        let action_offset = parameter(&act_offset_vals);
        let action_scale = parameter(&act_scale_vals);
        let action_lo = parameter(&act_lo_vals);
        let action_hi = parameter(&act_hi_vals);
        let num_actions = model.num_actions();
        let num_actuators = model.num_actuators();
        let identity_ctrl = num_actions == num_actuators
            && model
                .actuator_slots
                .iter()
                .enumerate()
                .all(|(a, &slot)| a == slot);
        let action_to_ctrl = if identity_ctrl {
            None
        } else {
            let mut mat = vec![0.0f32; num_actions * num_actuators];
            for (a, &slot) in model.actuator_slots.iter().enumerate() {
                mat[a * num_actuators + slot] = 1.0;
            }
            Some(data(mat, [num_actions, num_actuators], device))
        };
        let soft_lo = parameter(&model.soft[0]);
        let soft_hi = parameter(&model.soft[1]);
        debug_assert_eq!(offset.dims(), [1, nj]);

        let pd_actuators = if model.actuated_joint_indices.is_empty() {
            None
        } else {
            let mut kp_vals = Vec::with_capacity(num_actions);
            let mut kv_vals = Vec::with_capacity(num_actions);
            let mut effort_vals = Vec::with_capacity(num_actions);
            let mut is_vel_vals = Vec::with_capacity(num_actions);
            let mut is_pos_vals = Vec::with_capacity(num_actions);
            for &j in &model.actuated_joint_indices {
                let link = &model.links[j + 1];
                let is_vel = model.velocity_joints[j];
                kp_vals.push(link.stiffness);
                kv_vals.push(link.damping);
                effort_vals.push(link.effort);
                is_vel_vals.push(if is_vel { 1.0 } else { 0.0 });
                is_pos_vals.push(if is_vel { 0.0 } else { 1.0 });
            }
            Some(PdActuatorSpec {
                kp: parameter(&kp_vals),
                kv: parameter(&kv_vals),
                effort_limit: parameter(&effort_vals),
                is_vel: parameter(&is_vel_vals),
                is_pos: parameter(&is_pos_vals),
                actuated_sel: JointSelection::compile(JointMask::ActuatedAll, &model, device)?,
            })
        };

        let terrain = env_cfg
            .terrain
            .generate()
            .map_err(|e| Error::Invalid(e.to_string()))?;
        let terrain_sampler = terrain
            .as_ref()
            .map(|t| TerrainSampler::from_generated(t, device));

        Ok(Self {
            env_cfg,
            reset_params,
            interval_pushes,
            command_spec,
            jump_spec,
            policy_obs,
            critic_obs,
            obs_spec,
            action_spec,
            model,
            device: device.clone(),
            nominal_z,
            nominal_qpos,
            offset,
            action_offset,
            action_scale,
            action_lo,
            action_hi,
            action_to_ctrl,
            soft_lo,
            soft_hi,
            rewards,
            clearance_targets,
            foot_targets,
            pd_actuators,
            custom: CustomTerms::default(),
            terrain,
            terrain_sampler,
        })
    }

    #[must_use]
    pub fn env_cfg(&self) -> &ManagerBasedRlEnvCfg {
        &self.env_cfg
    }

    #[must_use]
    pub fn model(&self) -> &Model {
        &self.model
    }

    #[must_use]
    pub fn device(&self) -> &Device {
        &self.device
    }

    #[must_use]
    pub fn nominal_z(&self) -> f64 {
        self.nominal_z
    }

    #[must_use]
    pub fn generated_terrain(&self) -> Option<&GeneratedTerrain> {
        self.terrain.as_ref()
    }

    #[must_use]
    pub fn has_velocity_command(&self) -> bool {
        self.command_spec.is_some()
    }

    #[must_use]
    pub fn has_jump(&self) -> bool {
        self.jump_spec.is_some()
    }

    #[must_use]
    pub fn jump_duration_steps(&self) -> Option<u32> {
        self.jump_spec.map(|s| s.duration_steps)
    }

    /// Appends a custom differentiable observation closure to `policy` and/or `critic`.
    pub fn with_custom_obs(
        mut self,
        name: impl Into<String>,
        dim: usize,
        target: CustomObsTarget,
        func: CustomObsFn,
    ) -> Result<Self> {
        let name = name.into();
        if name.trim().is_empty() {
            return Err(Error::Invalid(
                "custom observation name must be non-empty".into(),
            ));
        }
        if dim == 0 {
            return Err(Error::Invalid(format!(
                "custom observation `{name}` dim must be > 0"
            )));
        }
        self.custom.obs.push(CustomObsEntry {
            name,
            dim,
            target,
            func,
        });
        let policy_dim = self.policy_dim();
        let critic_dim = self.critic_dim();
        for group in &mut self.obs_spec.groups {
            if group.name == "policy" {
                group.dim = policy_dim;
            } else if group.name == "critic" {
                group.dim = critic_dim;
            }
        }
        Ok(self)
    }

    /// Appends a custom differentiable reward closure (scaled by `weight * dt` and optional curriculum).
    pub fn with_custom_reward(
        mut self,
        name: impl Into<String>,
        weight: f64,
        func: CustomRewardFn,
    ) -> Result<Self> {
        let name = name.into();
        if name.trim().is_empty() {
            return Err(Error::Invalid(
                "custom reward name must be non-empty".into(),
            ));
        }
        if !weight.is_finite() {
            return Err(Error::Invalid(format!(
                "custom reward `{name}` weight must be finite, got {weight}"
            )));
        }
        self.custom
            .rewards
            .push(CustomRewardEntry { name, weight, func });
        Ok(self)
    }

    /// Appends a custom termination closure OR-ed into `terminated` (`Failure`) or `truncated` (`TimeOut`).
    pub fn with_custom_termination(
        mut self,
        name: impl Into<String>,
        kind: TerminationKind,
        func: CustomTerminationFn,
    ) -> Result<Self> {
        let name = name.into();
        if name.trim().is_empty() {
            return Err(Error::Invalid(
                "custom termination name must be non-empty".into(),
            ));
        }
        self.custom
            .terminations
            .push(CustomTerminationEntry { name, kind, func });
        Ok(self)
    }

    #[must_use]
    pub fn obs_spec(&self) -> &ObsGroupsSpec {
        &self.obs_spec
    }

    #[must_use]
    pub fn action_spec(&self) -> &ActionSpec {
        &self.action_spec
    }

    #[must_use]
    pub fn policy_dim(&self) -> usize {
        self.policy_frame_dim() * self.policy_history_len()
    }

    #[must_use]
    pub fn policy_frame_dim(&self) -> usize {
        self.policy_obs.frame_dim() + self.custom.policy_extra_dim()
    }

    #[must_use]
    pub fn policy_history_len(&self) -> usize {
        self.policy_obs.history_len()
    }

    #[must_use]
    pub fn critic_dim(&self) -> usize {
        self.critic_frame_dim() * self.critic_history_len()
    }

    #[must_use]
    pub fn critic_frame_dim(&self) -> usize {
        self.critic_obs.frame_dim() + self.custom.critic_extra_dim()
    }

    #[must_use]
    pub fn critic_history_len(&self) -> usize {
        self.critic_obs.history_len()
    }

    #[must_use]
    pub fn max_episode_steps(&self) -> u32 {
        self.env_cfg
            .terminations
            .max_episode_steps()
            .unwrap_or(self.env_cfg.sim.episode_max_steps)
    }

    #[must_use]
    pub fn action_scale(&self) -> Tensor<1> {
        self.action_scale.clone().squeeze_dim(0)
    }

    fn sample_commands_scaled(
        &self,
        spec: VelocityCommandSpec,
        keys: &Keys,
        vel_scale: f32,
    ) -> Result<Tensor<2>> {
        let u = keys.child(0)?.uniform(3)?;
        let lo = data(
            vec![
                spec.lin_vel_x[0] * vel_scale,
                spec.lin_vel_y[0] * vel_scale,
                spec.ang_vel_z[0] * vel_scale,
            ],
            [1, 3],
            &self.device,
        );
        let span = data(
            vec![
                (spec.lin_vel_x[1] - spec.lin_vel_x[0]) * vel_scale,
                (spec.lin_vel_y[1] - spec.lin_vel_y[0]) * vel_scale,
                (spec.ang_vel_z[1] - spec.ang_vel_z[0]) * vel_scale,
            ],
            [1, 3],
            &self.device,
        );
        let cmd = lo + u * span;
        if spec.standing_prob <= 0.0 {
            return Ok(cmd);
        }
        let stand = keys
            .child(1)?
            .uniform(1)?
            .lower_elem(f64::from(spec.standing_prob))
            .expand(cmd.dims());
        Ok(cmd.mask_fill(stand, 0.0))
    }

    fn reset_with_tile_indices(
        &self,
        count: usize,
        tile_indices: Option<&[usize]>,
        mode: Mode,
        key: Key,
    ) -> Result<VelocityState> {
        if count == 0 {
            return Err(Error::Invalid(
                "VelocityTask::reset requires count >= 1".into(),
            ));
        }
        let d = &self.device;
        let joints = self.model.joints();
        let num_actions = self.model.num_actions();
        let qpos = if let Some(terrain) = &self.terrain
            && !terrain.spawns.is_empty()
        {
            let nq = self.model.qpos();
            let mut rows = Vec::with_capacity(count * nq);
            let n_spawns = terrain.spawns.len();
            for i in 0..count {
                let tile = tile_indices.map_or(i, |tiles| tiles[i]);
                let sp = terrain.spawns[tile % n_spawns];
                rows.push(sp[0] as f32);
                rows.push(sp[1] as f32);
                rows.push((sp[2] + self.nominal_z) as f32);
                rows.push(1.0);
                rows.push(0.0);
                rows.push(0.0);
                rows.push(0.0);
                for &v in &self.model.offset {
                    rows.push(v as f32);
                }
            }
            data(rows, [count, nq], d)
        } else {
            self.nominal_qpos.clone().repeat_dim(0, count)
        };
        let qvel = Tensor::zeros([count, self.model.qvel()], d);
        let keys = Keys::root(key, d).split(count)?;
        let (qpos, qvel, friction, com, bias, commands) = match mode {
            Mode::Train => {
                let mut params = self.reset_params;
                if self.model.has_closed_chain {
                    // Preserve exact closed-chain joint closure on reset; root pose/vel/DR still randomize.
                    params.joints = 0.0;
                }
                let r = Randomization::sample(
                    &keys,
                    qpos,
                    qvel,
                    &self.soft_lo,
                    &self.soft_hi,
                    self.model.height_scale as f32,
                    &params,
                )?;
                let cmd = match self.command_spec {
                    Some(spec) => self.sample_commands_scaled(spec, &keys.child(6)?, 1.0)?,
                    None => Tensor::zeros([count, 3], d),
                };
                (r.qpos, r.qvel, r.friction, r.com, r.bias, cmd)
            }
            Mode::Eval => (
                qpos,
                qvel,
                Tensor::ones([count], d) * 0.75,
                Tensor::zeros([count, 3], d),
                Tensor::zeros([count, joints], d),
                Tensor::zeros([count, 3], d),
            ),
        };
        Ok(VelocityState {
            qpos,
            qvel,
            warm: Tensor::zeros([count, self.model.qvel()], d),
            previous: Tensor::zeros([count, num_actions], d),
            commands,
            jump_state: Tensor::zeros([count, 3], d),
            friction,
            com,
            bias,
            steps: vec![0; count],
            noise_keys: keys.child(5)?,
        })
    }

    /// Resets `count` environments to nominal standing + optional training domain randomization
    /// and freshly sampled velocity commands.
    pub fn reset(&self, count: usize, mode: Mode, key: Key) -> Result<VelocityState> {
        self.reset_with_tile_indices(count, None, mode, key)
    }

    /// Resets `tile_indices.len()` environments, spawning each world `i` on terrain tile
    /// `terrain.spawns[tile_indices[i] % n_spawns]` (or flat nominal ground if no terrain exists).
    pub fn reset_on_tiles(
        &self,
        tile_indices: &[usize],
        mode: Mode,
        key: Key,
    ) -> Result<VelocityState> {
        if tile_indices.is_empty() {
            return Err(Error::Invalid(
                "VelocityTask::reset_on_tiles requires tile_indices.len() >= 1".into(),
            ));
        }
        self.reset_with_tile_indices(tile_indices.len(), Some(tile_indices), mode, key)
    }

    /// Resets environments with an explicit `[N, 3]` command table (`[vx, vy, wz]`).
    pub fn reset_with_commands(
        &self,
        commands: Tensor<2>,
        mode: Mode,
        key: Key,
    ) -> Result<VelocityState> {
        let [count, cols] = commands.dims();
        if cols != 3 {
            return Err(Error::Invalid(format!(
                "expected commands [N, 3], got [{count}, {cols}]"
            )));
        }
        let mut state = self.reset(count, mode, key)?;
        state.commands = commands;
        Ok(state)
    }

    fn action_targets(&self, action: &Tensor<2>) -> Tensor<2> {
        (action.clone() * self.action_scale.clone() + self.action_offset.clone())
            .max_pair(self.action_lo.clone())
            .min_pair(self.action_hi.clone())
    }

    /// Maps normalized policy actions `[N, num_actions]` into simulator actuator controls `[N, nu]`.
    pub fn control(&self, _state: &VelocityState, action: &Tensor<2>) -> Result<Tensor<2>> {
        let cmd = self.action_targets(action);
        Ok(match &self.action_to_ctrl {
            Some(map) => cmd.matmul(map.clone()),
            None => cmd,
        })
    }

    /// Differentiable post-physics state update.
    pub fn advance(
        &self,
        state: &VelocityState,
        action: &Tensor<2>,
        physics: (Tensor<2>, Tensor<2>, Tensor<2>),
    ) -> Result<VelocityState> {
        let (qpos, qvel, warm) = physics;
        let jump_state = if let Some(spec) = self.jump_spec {
            let [n, _] = state.jump_state.dims();
            let active = part(&state.jump_state, 0, 1);
            let target_h = part(&state.jump_state, 1, 1);
            let phase = part(&state.jump_state, 2, 1);
            let next_phase = phase + active.clone() * (1.0 / f64::from(spec.duration_steps));
            let keep = active
                .clone()
                .greater_elem(0.5)
                .bool_and(next_phase.clone().lower_elem(1.0));
            cat(vec![active, target_h, next_phase]).mask_fill(keep.bool_not().expand([n, 3]), 0.0)
        } else {
            state.jump_state.clone()
        };
        Ok(VelocityState {
            qpos,
            qvel,
            warm,
            previous: action.clone(),
            commands: state.commands.clone(),
            jump_state,
            friction: state.friction.clone(),
            com: state.com.clone(),
            bias: state.bias.clone(),
            steps: state.steps.iter().map(|s| s + 1).collect(),
            noise_keys: state.noise_keys.child(0)?,
        })
    }

    /// Stochastically resamples velocity and jump commands for non-reset worlds between steps,
    /// scaling sampled `Velocity2D` command bounds by `vel_scale`.
    pub fn resample_commands_scaled(
        &self,
        mut state: VelocityState,
        done: &Tensor<1, Bool>,
        vel_scale: f32,
        key: Key,
    ) -> Result<VelocityState> {
        if !vel_scale.is_finite() || vel_scale < 0.0 {
            return Err(Error::Invalid(format!(
                "resample_commands_scaled requires finite vel_scale >= 0, got {vel_scale}"
            )));
        }
        let n = state.steps.len();
        let not_done = done.clone().bool_not();
        if let Some(spec) = self.command_spec
            && spec.resample_prob > 0.0
        {
            let keys = Keys::root(key.child(81), &self.device).split(n)?;
            let trigger = keys
                .child(0)?
                .uniform(1)?
                .squeeze_dim::<1>(1)
                .lower_elem(f64::from(spec.resample_prob))
                .bool_and(not_done.clone());
            let fresh = self.sample_commands_scaled(spec, &keys.child(1)?, vel_scale)?;
            let mask = trigger.unsqueeze_dim::<2>(1).expand([n, 3]);
            state.commands = state.commands.mask_where(mask, fresh);
        }
        if let Some(spec) = self.jump_spec
            && spec.trigger_prob > 0.0
        {
            let keys = Keys::root(key.child(83), &self.device).split(n)?;
            let active = part(&state.jump_state, 0, 1)
                .squeeze_dim::<1>(1)
                .greater_elem(0.5);
            let can_trigger = not_done.bool_and(active.bool_not());
            let fire = keys
                .child(0)?
                .uniform(1)?
                .squeeze_dim::<1>(1)
                .lower_elem(f64::from(spec.trigger_prob))
                .bool_and(can_trigger);
            let u = keys.child(1)?.uniform(1)?;
            let lo = f64::from(spec.height_range[0]);
            let span = f64::from(spec.height_range[1] - spec.height_range[0]);
            let target_h = u * span + lo;
            let fresh = cat(vec![
                Tensor::ones([n, 1], &self.device),
                target_h,
                Tensor::zeros([n, 1], &self.device),
            ]);
            let mask = fire.unsqueeze_dim::<2>(1).expand([n, 3]);
            state.jump_state = state.jump_state.mask_where(mask, fresh);
        }
        Ok(state)
    }

    /// Stochastically resamples velocity and jump commands for non-reset worlds between steps.
    pub fn resample_commands(
        &self,
        state: VelocityState,
        done: &Tensor<1, Bool>,
        key: Key,
    ) -> Result<VelocityState> {
        self.resample_commands_scaled(state, done, 1.0, key)
    }

    /// Applies configured `EventMode::Interval` pushes between control steps.
    pub fn apply_interval_events(
        &self,
        mut state: VelocityState,
        done: &Tensor<1, Bool>,
        key: Key,
    ) -> Result<VelocityState> {
        if self.interval_pushes.is_empty() {
            return Ok(state);
        }
        let n = state.steps.len();
        let [_, nv] = state.qvel.dims();
        let d = &self.device;
        let not_done = done.clone().bool_not();
        let keys = Keys::root(key.child(97), d).split(n)?;
        for (idx, push) in self.interval_pushes.iter().enumerate() {
            let push_keys = keys.child(u32::try_from(idx)?)?;
            let mut active = push_keys
                .child(0)?
                .uniform(1)?
                .squeeze_dim::<1>(1)
                .lower_elem(f64::from(push.prob_per_step))
                .bool_and(not_done.clone());
            if let PushGate::UprightGrounded {
                min_up_z,
                min_z,
                max_z,
            } = push.gate
            {
                let up_z = -part(&gravity(&unit_root(&state.qpos)), 2, 1).squeeze_dim::<1>(1);
                let rel_z = self.relative_root_z(&state.qpos);
                let gate = up_z
                    .greater_elem(f64::from(min_up_z))
                    .bool_and(rel_z.clone().greater_elem(f64::from(min_z)))
                    .bool_and(rel_z.lower_elem(f64::from(max_z)));
                active = active.bool_and(gate);
            }
            let s = self.model.height_scale as f32;
            let s_sqrt = s.sqrt();
            let lim = data(
                vec![
                    push.lin_vel[0] * s,
                    push.lin_vel[1] * s,
                    push.lin_vel[2] * s,
                    push.ang_vel[0] * s_sqrt,
                    push.ang_vel[1] * s_sqrt,
                    push.ang_vel[2] * s_sqrt,
                ],
                [1, 6],
                d,
            );
            let impulse = (push_keys.child(1)?.uniform(6)? * 2.0 - 1.0) * lim;
            let mask = active.unsqueeze_dim::<2>(1).expand([n, 6]);
            let delta_root = impulse.mask_fill(mask.bool_not(), 0.0);
            let new_root = part(&state.qvel, 0, 6) + delta_root;
            state.qvel = cat(vec![new_root, part(&state.qvel, 6, nv - 6)]);
        }
        Ok(state)
    }

    fn relative_root_z(&self, qpos: &Tensor<2>) -> Tensor<1> {
        let z = part(qpos, 2, 1);
        match &self.terrain_sampler {
            Some(t) => (z - t.root_ground_z(qpos)).squeeze_dim::<1>(1),
            None => z.squeeze_dim::<1>(1),
        }
    }

    fn jump_obs_features(&self, state: &VelocityState) -> Tensor<2> {
        let active = part(&state.jump_state, 0, 1);
        let target_h = part(&state.jump_state, 1, 1);
        let phase = part(&state.jump_state, 2, 1);
        let angle = phase * std::f64::consts::PI;
        cat(vec![
            active.clone(),
            target_h,
            angle.clone().sin() * active.clone(),
            angle.cos() * active,
        ])
    }

    fn context<'a>(
        &'a self,
        state: &'a VelocityState,
        jump_cmd: Option<&'a Tensor<2>>,
        sensors: Option<&'a SensorReadings>,
    ) -> ObsContext<'a> {
        ObsContext {
            qpos: &state.qpos,
            qvel: &state.qvel,
            previous: &state.previous,
            commands: &state.commands,
            jump_cmd,
            friction: &state.friction,
            com: &state.com,
            bias: &state.bias,
            terrain: self.terrain_sampler.as_ref(),
            sensors,
        }
    }

    fn append_custom_obs(
        &self,
        base: Tensor<2>,
        state: &VelocityState,
        sensors: Option<&SensorReadings>,
        mode: Mode,
        is_policy: bool,
    ) -> Result<Tensor<2>> {
        if self.custom.obs.is_empty() {
            return Ok(base);
        }
        let matching: Vec<&CustomObsEntry> = self
            .custom
            .obs
            .iter()
            .filter(|e| {
                if is_policy {
                    e.target.includes_policy()
                } else {
                    e.target.includes_critic()
                }
            })
            .collect();
        if matching.is_empty() {
            return Ok(base);
        }
        let [n, _] = base.dims();
        let ctx = CustomObsContext {
            state,
            sensors,
            mode,
        };
        let mut parts = Vec::with_capacity(1 + matching.len());
        parts.push(base);
        for entry in matching {
            let extra = (entry.func)(&ctx)?;
            let [rows, cols] = extra.dims();
            if rows != n || cols != entry.dim {
                return Err(Error::Invalid(format!(
                    "custom observation `{}` expected shape [{n}, {}], got [{rows}, {cols}]",
                    entry.name, entry.dim
                )));
            }
            parts.push(extra);
        }
        Ok(cat(parts))
    }

    /// Evaluates the differentiable policy observation frame `[N, policy_frame_dim]` with optional sensor readings.
    pub fn policy_obs_with_sensors(
        &self,
        state: &VelocityState,
        sensors: Option<&SensorReadings>,
        mode: Mode,
        key: Key,
    ) -> Result<Tensor<2>> {
        let jump_obs = self.jump_spec.map(|_| self.jump_obs_features(state));
        let base = self.policy_obs.eval_frame(
            &self.context(state, jump_obs.as_ref(), sensors),
            mode,
            Some(key.child(11)),
        )?;
        self.append_custom_obs(base, state, sensors, mode, true)
    }

    /// Evaluates the differentiable policy observation vector `[N, policy_frame_dim]`.
    pub fn policy_obs(&self, state: &VelocityState, mode: Mode, key: Key) -> Result<Tensor<2>> {
        self.policy_obs_with_sensors(state, None, mode, key)
    }

    /// Evaluates the privileged critic observation frame `[N, critic_frame_dim]` with optional sensor readings.
    pub fn critic_obs_with_sensors(
        &self,
        state: &VelocityState,
        sensors: Option<&SensorReadings>,
    ) -> Result<Tensor<2>> {
        let jump_obs = self.jump_spec.map(|_| self.jump_obs_features(state));
        let base = self.critic_obs.eval_frame(
            &self.context(state, jump_obs.as_ref(), sensors),
            Mode::Eval,
            None,
        )?;
        self.append_custom_obs(base, state, sensors, Mode::Eval, false)
    }

    /// Evaluates the privileged critic observation vector `[N, critic_frame_dim]`.
    pub fn critic_obs(&self, state: &VelocityState) -> Result<Tensor<2>> {
        self.critic_obs_with_sensors(state, None)
    }

    /// Evaluates both policy and critic observations with optional sensor readings.
    pub fn observe_with_sensors(
        &self,
        state: &VelocityState,
        sensors: Option<&SensorReadings>,
        mode: Mode,
        key: Key,
    ) -> Result<VelocityObs> {
        let jump_obs = self.jump_spec.map(|_| self.jump_obs_features(state));
        let ctx = self.context(state, jump_obs.as_ref(), sensors);
        let policy_base = self
            .policy_obs
            .eval_frame(&ctx, mode, Some(key.child(11)))?;
        let critic_base = self.critic_obs.eval_frame(&ctx, Mode::Eval, None)?;
        Ok(VelocityObs {
            policy: self.append_custom_obs(policy_base, state, sensors, mode, true)?,
            critic: self.append_custom_obs(critic_base, state, sensors, Mode::Eval, false)?,
        })
    }

    /// Evaluates both policy and critic observations.
    pub fn observe(&self, state: &VelocityState, mode: Mode, key: Key) -> Result<VelocityObs> {
        self.observe_with_sensors(state, None, mode, key)
    }

    /// Body-frame horizontal linear velocity `[N, 2]` and body yaw rate `[N]`.
    pub fn base_velocity_2d(&self, state: &VelocityState) -> (Tensor<2>, Tensor<1>) {
        let q = unit_root(&state.qpos);
        let v_body = rotate(&conjugate(&yaw(&q)), &part(&state.qvel, 0, 3));
        let wz = part(&state.qvel, 5, 1).squeeze_dim::<1>(1);
        (part(&v_body, 0, 2), wz)
    }

    fn min_foot_clearance(&self, qpos: &Tensor<2>) -> Option<Tensor<1>> {
        if self.foot_targets.is_empty() {
            return None;
        }
        let ground_z = self
            .terrain_sampler
            .as_ref()
            .map(|t| t.root_ground_z(qpos).squeeze_dim::<1>(1));
        let mut min_z: Option<Tensor<1>> = None;
        for foot in &self.foot_targets {
            let (pos, q) = Kinematics::eval_chain(qpos, &foot.chain);
            let world_pt = pos + rotate(&q, &foot.mid);
            let mut clear = part(&world_pt, 2, 1).squeeze_dim::<1>(1) - foot.radius;
            if let Some(gz) = &ground_z {
                clear = clear - gz.clone();
            }
            min_z = Some(match min_z {
                Some(prev) => prev.min_pair(clear),
                None => clear,
            });
        }
        min_z
    }

    /// Differentiable per-world root Z height above local terrain surface `[N]`.
    pub fn root_height_above_ground(&self, state: &VelocityState) -> Tensor<1> {
        self.relative_root_z(&state.qpos)
    }

    /// Differentiable per-world minimum foot/wheel-to-ground clearance `[N]` in meters
    /// (`None` when the robot has no configured foot geoms or the task has no jump command).
    pub fn foot_clearance(&self, state: &VelocityState) -> Option<Tensor<1>> {
        self.min_foot_clearance(&state.qpos)
    }

    fn torso_clearance(&self, state: &VelocityState) -> Option<Tensor<1>> {
        if self.clearance_targets.is_empty() {
            return None;
        }
        let mut min_z: Option<Tensor<1>> = None;
        for target in &self.clearance_targets {
            let (pos, q) = Kinematics::eval_chain(&state.qpos, &target.chain);
            let rz = -gravity(&q);
            let cz = (rz.clone() * target.center.clone()).sum_dim(1);
            let mut ext =
                ((rz.clone() * target.axes[0].clone()).sum_dim(1).square() + 1e-10).sqrt();
            ext = ext + ((rz.clone() * target.axes[1].clone()).sum_dim(1).square() + 1e-10).sqrt();
            ext = ext + ((rz * target.axes[2].clone()).sum_dim(1).square() + 1e-10).sqrt();
            let z = (part(&pos, 2, 1) + cz - ext - target.radius).squeeze_dim(1);
            min_z = Some(match min_z {
                Some(prev) => prev.min_pair(z),
                None => z,
            });
        }
        min_z
    }

    fn eval_rewards<F>(
        &self,
        prev: &VelocityState,
        next: &VelocityState,
        action: &Tensor<2>,
        sensors: Option<&SensorReadings>,
        weight_scale: F,
        collect_breakdown: bool,
    ) -> Result<(Tensor<1>, BTreeMap<String, f64>)>
    where
        F: Fn(&str) -> f64,
    {
        let [n, _] = next.qpos.dims();
        let nj = self.model.joints();
        let dt = self.env_cfg.sim.control_dt;
        let q_root = unit_root(&next.qpos);
        let g = gravity(&q_root);
        let v_body = rotate(&conjugate(&yaw(&q_root)), &part(&next.qvel, 0, 3));
        let q_joints = part(&next.qpos, 7, nj);
        let keep_loco = self.jump_spec.map(|_| {
            let active = part(&next.jump_state, 0, 1).squeeze_dim::<1>(1);
            let phase = part(&next.jump_state, 2, 1).squeeze_dim::<1>(1);
            let in_jump_flight = active.greater_elem(0.5).bool_and(phase.lower_elem(0.80));
            in_jump_flight.bool_not().float()
        });
        let mut total = Tensor::zeros([n], &next.qpos.device());
        let mut breakdown = BTreeMap::new();

        for term in &self.rewards {
            let scale = weight_scale(&term.name);
            let raw: Option<Tensor<1>> = match &term.kind {
                CompiledRewardKind::TrackLinVelXY { weight, inv_std_sq } => {
                    let err_sq = (part(&v_body, 0, 2) - part(&next.commands, 0, 2))
                        .square()
                        .sum_dim(1)
                        .squeeze_dim::<1>(1);
                    Some((err_sq * (-inv_std_sq)).exp() * (*weight * dt))
                }
                CompiledRewardKind::TrackAngVelZ { weight, inv_std_sq } => {
                    let err_sq = (part(&next.qvel, 5, 1) - part(&next.commands, 2, 1))
                        .square()
                        .squeeze_dim::<1>(1);
                    Some((err_sq * (-inv_std_sq)).exp() * (*weight * dt))
                }
                CompiledRewardKind::BaseHeightTarget {
                    weight,
                    target_z,
                    inv_std_sq,
                } => {
                    let err_sq = (self.relative_root_z(&next.qpos) - *target_z).square();
                    let raw = (err_sq * (-inv_std_sq)).exp() * (*weight * dt);
                    Some(match &keep_loco {
                        Some(mask) => raw * mask.clone(),
                        None => raw,
                    })
                }
                CompiledRewardKind::FlatOrientation { weight } => {
                    Some(part(&g, 0, 2).square().sum_dim(1).squeeze_dim::<1>(1) * (*weight * dt))
                }
                CompiledRewardKind::LinVelZPenalty { weight } => {
                    let raw = part(&next.qvel, 2, 1).square().squeeze_dim::<1>(1) * (*weight * dt);
                    Some(match &keep_loco {
                        Some(mask) => raw * mask.clone(),
                        None => raw,
                    })
                }
                CompiledRewardKind::AngVelXYPenalty { weight } => Some(
                    part(&next.qvel, 3, 2)
                        .square()
                        .sum_dim(1)
                        .squeeze_dim::<1>(1)
                        * (*weight * dt),
                ),
                CompiledRewardKind::JointPosDefaultPenalty { weight, sel } => {
                    let diff = q_joints.clone() - self.offset.clone();
                    sel.apply(&diff).map(|selected| {
                        let raw =
                            selected.square().mean_dim(1).squeeze_dim::<1>(1) * (*weight * dt);
                        match &keep_loco {
                            Some(mask) => raw * mask.clone(),
                            None => raw,
                        }
                    })
                }
                CompiledRewardKind::ActionSmoothness { weight } => {
                    let raw = (action.clone() - prev.previous.clone())
                        .square()
                        .mean_dim(1)
                        .squeeze_dim::<1>(1)
                        * (*weight * dt);
                    Some(match &keep_loco {
                        Some(mask) => raw * (mask.clone() * 0.85 + 0.15),
                        None => raw,
                    })
                }
                CompiledRewardKind::ActionRate { weight } => Some(
                    ((action.clone() - prev.previous.clone()) * self.action_scale.clone())
                        .square()
                        .mean_dim(1)
                        .squeeze_dim::<1>(1)
                        * (*weight * dt),
                ),
                CompiledRewardKind::JointLimit { weight } => Some(
                    (relu(q_joints.clone() - self.soft_hi.clone())
                        + relu(self.soft_lo.clone() - q_joints.clone()))
                    .sum_dim(1)
                    .squeeze_dim::<1>(1)
                        * (*weight * dt),
                ),
                CompiledRewardKind::AliveBonus { weight } => {
                    Some(Tensor::ones([n], &next.qpos.device()) * (*weight * dt))
                }
                CompiledRewardKind::TorsoClearancePenalty {
                    weight,
                    margin,
                    linear,
                    quadratic,
                } => self.torso_clearance(next).map(|clear| {
                    let violation = relu(clear.mul_scalar(-1.0).add_scalar(*margin)) / *margin;
                    (violation.clone() * *linear + violation.square() * *quadratic) * (*weight * dt)
                }),
                CompiledRewardKind::JumpApexHeight {
                    weight,
                    inv_broad_sq,
                    inv_sharp_sq,
                } => self.jump_spec.map(|spec| {
                    let active = part(&next.jump_state, 0, 1).squeeze_dim::<1>(1);
                    let target_h = part(&next.jump_state, 1, 1).squeeze_dim::<1>(1);
                    let phase = part(&next.jump_state, 2, 1).squeeze_dim::<1>(1);
                    let w_apex = ((phase.clone() - spec.apex_phase) / spec.apex_phase_std)
                        .square()
                        .neg()
                        .exp();
                    let z_goal = target_h.clone() + self.nominal_z;
                    let err_sq = (self.relative_root_z(&next.qpos) - z_goal).square();
                    let apex_score = (err_sq.clone() * (-inv_broad_sq)).exp() * 0.5
                        + (err_sq * (-inv_sharp_sq)).exp() * 0.5;
                    let clear_score = if let Some(clear) = self.min_foot_clearance(&next.qpos) {
                        let target_clear = relu(target_h.clone() - 0.16) + 0.06;
                        let ratio = relu(clear) / target_clear;
                        (ratio * (-2.5)).exp().neg() + 1.0
                    } else {
                        Tensor::zeros([n], &next.qpos.device())
                    };
                    let launch_phase = (spec.apex_phase - 0.18).max(0.20);
                    let w_launch = ((phase - launch_phase) / 0.08).square().neg().exp();
                    let vz = part(&next.qvel, 2, 1).squeeze_dim::<1>(1);
                    let v_goal = (relu(target_h - 0.12) * (2.0 * 9.81) + 0.5).sqrt();
                    let raw_launch = ((vz - v_goal.clone()) / 1.1).square().neg().exp();
                    let base_launch = (v_goal / 1.1).square().neg().exp();
                    let launch_score = relu(raw_launch - base_launch);
                    active
                        * (w_apex * (apex_score * 0.40 + clear_score * 0.35)
                            + w_launch * launch_score * 0.35)
                        * (*weight * dt)
                }),
                CompiledRewardKind::FeetAirTime { weight, threshold } => {
                    sensors.and_then(|s| s.contact.as_ref()).map(|contact| {
                        let air = relu(contact.air_time.clone() - *threshold)
                            .mean_dim(1)
                            .squeeze_dim::<1>(1);
                        let gated = if self.command_spec.is_some() {
                            let moving = part(&next.commands, 0, 2)
                                .square()
                                .sum_dim(1)
                                .squeeze_dim::<1>(1)
                                .greater_elem(0.0025)
                                .float();
                            air * moving
                        } else {
                            air
                        };
                        gated * (*weight * dt)
                    })
                }
                CompiledRewardKind::FeetSlide { weight } => {
                    if self.foot_targets.is_empty() {
                        None
                    } else {
                        let contact_in = sensors
                            .and_then(|s| s.contact.as_ref())
                            .filter(|c| c.in_contact.dims() == [n, self.foot_targets.len()]);
                        let mut slide_sum = Tensor::zeros([n], &next.qpos.device());
                        for (i, foot) in self.foot_targets.iter().enumerate() {
                            let (pos_next, q_next) =
                                Kinematics::eval_chain(&next.qpos, &foot.chain);
                            let world_next = pos_next + rotate(&q_next, &foot.mid);
                            let (pos_prev, q_prev) =
                                Kinematics::eval_chain(&prev.qpos, &foot.chain);
                            let world_prev = pos_prev + rotate(&q_prev, &foot.mid);
                            let v_xy_sq = ((part(&world_next, 0, 2) - part(&world_prev, 0, 2))
                                / dt)
                                .square()
                                .sum_dim(1)
                                .squeeze_dim::<1>(1);
                            let in_contact = match contact_in {
                                Some(c) => part(&c.in_contact, i, 1).squeeze_dim::<1>(1),
                                None => {
                                    let wz = part(&world_next, 2, 1);
                                    let clear = match &self.terrain_sampler {
                                        Some(t) => {
                                            let wx = part(&world_next, 0, 1);
                                            let wy = part(&world_next, 1, 1);
                                            wz - t.sample_xy(wx, wy) - foot.radius
                                        }
                                        None => wz - foot.radius,
                                    };
                                    relu(
                                        clear.squeeze_dim::<1>(1).mul_scalar(-1.0).add_scalar(0.02)
                                            / 0.02,
                                    )
                                }
                            };
                            slide_sum = slide_sum + v_xy_sq * in_contact;
                        }
                        let num_feet = self.foot_targets.len() as f64;
                        Some((slide_sum / num_feet) * (*weight * dt))
                    }
                }
                CompiledRewardKind::UndesiredContacts {
                    weight,
                    force_threshold,
                } => sensors.and_then(|s| s.contact.as_ref()).map(|contact| {
                    relu(contact.forces.clone() - *force_threshold)
                        .mean_dim(1)
                        .squeeze_dim::<1>(1)
                        * (*weight * dt)
                }),
                CompiledRewardKind::ActionL2 { weight } => {
                    Some(action.clone().square().mean_dim(1).squeeze_dim::<1>(1) * (*weight * dt))
                }
                CompiledRewardKind::TorqueL2 { weight } => {
                    self.pd_actuators.as_ref().and_then(|pd| {
                        let q_act = pd.actuated_sel.apply(&q_joints)?;
                        let qd_act = pd.actuated_sel.apply(&part(&next.qvel, 6, nj))?;
                        let target = self.action_targets(action);
                        let tau_pos = pd.kp.clone() * (target.clone() - q_act)
                            - pd.kv.clone() * qd_act.clone();
                        let tau_vel = pd.kv.clone() * (target - qd_act);
                        let tau_raw = tau_pos * pd.is_pos.clone() + tau_vel * pd.is_vel.clone();
                        let tau = tau_raw
                            .max_pair(-pd.effort_limit.clone())
                            .min_pair(pd.effort_limit.clone());
                        Some(tau.square().mean_dim(1).squeeze_dim::<1>(1) * (*weight * dt))
                    })
                }
                CompiledRewardKind::JointAccL2 { weight } => Some(
                    ((part(&next.qvel, 6, nj) - part(&prev.qvel, 6, nj)) / dt)
                        .square()
                        .mean_dim(1)
                        .squeeze_dim::<1>(1)
                        * (*weight * dt),
                ),
            };
            let Some(raw) = raw else {
                if collect_breakdown {
                    breakdown.entry(term.name.clone()).or_insert(0.0);
                }
                continue;
            };
            let contrib = if scale != 1.0 { raw * scale } else { raw };
            if collect_breakdown {
                record_breakdown_mean(&mut breakdown, &term.name, &contrib)?;
            }
            total = total + contrib;
        }
        if !self.custom.rewards.is_empty() {
            let step_ctx = CustomStepContext {
                prev,
                next,
                action,
                sensors,
                dt,
            };
            for entry in &self.custom.rewards {
                let val = (entry.func)(&step_ctx)?;
                let [rows] = val.dims();
                if rows != n {
                    return Err(Error::Invalid(format!(
                        "custom reward `{}` expected shape [{n}], got [{rows}]",
                        entry.name
                    )));
                }
                let raw = val * (entry.weight * dt);
                let scale = weight_scale(&entry.name);
                let contrib = if scale != 1.0 { raw * scale } else { raw };
                if collect_breakdown {
                    record_breakdown_mean(&mut breakdown, &entry.name, &contrib)?;
                }
                total = total + contrib;
            }
        }
        Ok((total, breakdown))
    }

    /// Fully differentiable per-step reward `[N]` assembled from `env_cfg.rewards`.
    pub fn reward(
        &self,
        prev: &VelocityState,
        next: &VelocityState,
        action: &Tensor<2>,
    ) -> Result<Tensor<1>> {
        let (total, _) = self.eval_rewards(prev, next, action, None, |_| 1.0, false)?;
        Ok(total)
    }

    /// Fully differentiable per-step reward `[N]` with optional curriculum weight scaling
    /// and a detached per-term mean breakdown (`term_name -> mean_scalar`) for `MetricsManager`.
    pub fn reward_with_curriculum(
        &self,
        prev: &VelocityState,
        next: &VelocityState,
        action: &Tensor<2>,
        curriculum: Option<&CurriculumManager>,
    ) -> Result<(Tensor<1>, BTreeMap<String, f64>)> {
        self.reward_with_curriculum_and_sensors(prev, next, action, curriculum, None)
    }

    /// Fully differentiable per-step reward `[N]` with optional curriculum weight scaling,
    /// sensor readings (for contact-backed MDP terms & custom closures), and per-term breakdown.
    pub fn reward_with_curriculum_and_sensors(
        &self,
        prev: &VelocityState,
        next: &VelocityState,
        action: &Tensor<2>,
        curriculum: Option<&CurriculumManager>,
        sensors: Option<&SensorReadings>,
    ) -> Result<(Tensor<1>, BTreeMap<String, f64>)> {
        self.eval_rewards(
            prev,
            next,
            action,
            sensors,
            |name| curriculum.map_or(1.0, |c| c.reward_weight_scale(name)),
            true,
        )
    }

    /// Evaluates `(terminal, truncated)` masks driven by `env_cfg.terminations` with optional
    /// sensor readings (for [`TerminationTerm::IllegalContact`] and custom termination hooks).
    pub fn ends_with_sensors(
        &self,
        state: &VelocityState,
        sensors: Option<&SensorReadings>,
    ) -> Result<(Tensor<1, Bool>, Tensor<1, Bool>)> {
        let n = state.steps.len();
        let d = &self.device;
        let mut terminated = Tensor::<1, Bool>::from_data(TensorData::new(vec![false; n], [n]), d);
        let mut truncated = Tensor::<1, Bool>::from_data(TensorData::new(vec![false; n], [n]), d);
        let up_z = -part(&gravity(&unit_root(&state.qpos)), 2, 1).squeeze_dim::<1>(1);
        let root_z = self.relative_root_z(&state.qpos);

        for entry in &self.env_cfg.terminations.terms {
            let triggered: Option<Tensor<1, Bool>> = match entry.term {
                TerminationTerm::BaseHeightBelow { min_height_ratio } => {
                    Some(root_z.clone().lower_elem(min_height_ratio * self.nominal_z))
                }
                TerminationTerm::BaseTiltExceeds { max_cos_drop } => {
                    Some(up_z.clone().lower_elem(1.0 - max_cos_drop))
                }
                TerminationTerm::NonFiniteState => Some(self.finite(state).bool_not()),
                TerminationTerm::TorsoClearance { min_clearance } => self
                    .torso_clearance(state)
                    .map(|clear| clear.lower_elem(min_clearance)),
                TerminationTerm::MaxEpisodeSteps { max_steps } => Some(Tensor::from_data(
                    TensorData::new(state.steps.iter().map(|&s| s >= max_steps).collect(), [n]),
                    d,
                )),
                TerminationTerm::IllegalContact { force_threshold } => {
                    sensors.and_then(|s| s.contact.as_ref()).map(|contact| {
                        contact
                            .forces
                            .clone()
                            .greater_elem(force_threshold)
                            .any_dim(1)
                            .squeeze_dim::<1>(1)
                    })
                }
                _ => None,
            };
            if let Some(mask) = triggered {
                (terminated, truncated) =
                    apply_termination_mask(entry.kind, mask, terminated, truncated);
            }
        }
        for entry in &self.custom.terminations {
            let mask = (entry.func)(state, sensors)?;
            let [rows] = mask.dims();
            if rows != n {
                return Err(Error::Invalid(format!(
                    "custom termination `{}` expected shape [{n}], got [{rows}]",
                    entry.name
                )));
            }
            (terminated, truncated) =
                apply_termination_mask(entry.kind, mask, terminated, truncated);
        }
        Ok((terminated, truncated))
    }

    fn finite(&self, state: &VelocityState) -> Tensor<1, Bool> {
        cat(vec![state.qpos.clone(), state.qvel.clone()])
            .is_finite()
            .all_dim(1)
            .squeeze_dim(1)
    }

    /// Evaluates `(terminal, truncated)` masks driven by `env_cfg.terminations`.
    pub fn ends(&self, state: &VelocityState) -> Result<(Tensor<1, Bool>, Tensor<1, Bool>)> {
        self.ends_with_sensors(state, None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Link, RobotSpec};

    fn synthetic_wheel_legged_model() -> Model {
        let mut links = Vec::with_capacity(8);
        links.push(Link {
            name: "base".into(),
            parent: 0,
            offset: [0.0; 3],
            rotation: [1.0, 0.0, 0.0, 0.0],
            axis: [0.0, 0.0, 1.0],
            joint: "root".into(),
            limit: [-1.0, 1.0],
            stiffness: 0.0,
            damping: 0.0,
            effort: 0.0,
            armature: 0.01,
        });
        for i in 1..=7 {
            links.push(Link {
                name: format!("link_{i}"),
                parent: 0,
                offset: [0.0, if i % 2 == 0 { 0.1 } else { -0.1 }, -0.15],
                rotation: [1.0, 0.0, 0.0, 0.0],
                axis: [0.0, 1.0, 0.0],
                joint: format!("joint_{i}"),
                limit: [-1.5, 1.5],
                stiffness: 40.0,
                damping: 2.0,
                effort: 20.0,
                armature: 0.01,
            });
        }
        let spec = RobotSpec {
            id: "test_wheel_legged".into(),
            name: "Test Wheel-Legged".into(),
            joints: 7,
            qpos: 14,
            qvel: 13,
            links,
            feet: vec![crate::FootCapsule {
                body: 6,
                points: [[0.0, 0.0, 0.0], [0.0, 0.0, -0.02]],
                radius: 0.04,
            }],
            tracked: vec![0],
            tracked_bodies: vec!["base".into()],
            joint_names: (1..=7).map(|i| format!("joint_{i}")).collect(),
            joint_limits: vec![[-1.5, 1.5]; 7],
            torso: 0,
            default_pose: vec![0.0; 7],
            velocity_joints: vec![false, false, false, false, false, true, true],
            action_scales: None,
            position_step_delta: None,
            velocity_step_delta: None,
            clearance_boxes: Vec::new(),
            actuated_joint_indices: (0..7).collect(),
            actuator_slots: (0..7).collect(),
            num_actuators: 7,
            init_root_z: None,
            has_closed_chain: false,
        };
        Model::from_spec(&spec).unwrap()
    }

    #[test]
    fn obs_manager_compiles_humanoid_and_wheel_legged_sincos() -> Result<()> {
        let d = &Device::flex();
        // G1: 29 position joints, 0 velocity joints.
        let g1 = Model::new()?;
        let g1_task =
            VelocityTask::from_model_with_cfg(g1, ManagerBasedRlEnvCfg::velocity_flat(), d)?;
        // policy = gravity(3) + ang_vel(3) + pos_rel(29) + jvel(29) + last_act(29) + cmd(3) = 96
        assert_eq!(g1_task.policy_dim(), 96);
        // critic = 96 + lin_vel(3) + height(1) + domain(4 + 29) = 133
        assert_eq!(g1_task.critic_dim(), 133);
        assert!(g1_task.nominal_z() > 0.65 && g1_task.nominal_z() < 0.90);

        // Wheel-legged: 5 position joints, 2 velocity wheel joints.
        let wl = synthetic_wheel_legged_model();
        let wl_task = VelocityTask::from_model_with_cfg(
            wl,
            ManagerBasedRlEnvCfg::velocity_wheel_legged(),
            d,
        )?;
        // policy = gravity(3) + ang_vel(3) + pos_rel(5) + wheel_sincos(2*2=4) + jvel(7) + last_act(7) + cmd(3) = 32
        assert_eq!(wl_task.policy_dim(), 32);
        // critic = 32 + lin_vel(3) + height(1) + domain(4 + 7) = 47
        assert_eq!(wl_task.critic_dim(), 47);

        let mut state = wl_task.reset(2, Mode::Eval, Key::seed(7))?;
        let mut q = state
            .qpos
            .clone()
            .try_into_data()?
            .try_into_vec_as::<f32>()?;
        // Set wheel joints to pi and -pi to verify continuous sin/cos encoding.
        let nq = wl_task.model().qpos();
        q[7 + 5] = std::f32::consts::PI;
        q[7 + 6] = -std::f32::consts::PI;
        q[nq + 7 + 5] = 0.0;
        q[nq + 7 + 6] = std::f32::consts::FRAC_PI_2;
        state.qpos = Tensor::from_data(TensorData::new(q, [2, nq]), d);
        let obs = wl_task.observe(&state, Mode::Eval, Key::seed(9))?;
        let data = obs.policy.try_into_data()?.try_into_vec_as::<f32>()?;
        // wheel_sincos starts at offset 3 + 3 + 5 = 11: [sin(w0), sin(w1), cos(w0), cos(w1)].
        let row0 = &data[11..15];
        assert!(row0[0].abs() < 1e-5);
        assert!(row0[1].abs() < 1e-5);
        assert!((row0[2] + 1.0).abs() < 1e-5);
        assert!((row0[3] + 1.0).abs() < 1e-5);
        let row1 = &data[32 + 11..32 + 15];
        assert!((row1[0] * row1[0] + row1[2] * row1[2] - 1.0).abs() < 1e-5);
        assert!((row1[1] * row1[1] + row1[3] * row1[3] - 1.0).abs() < 1e-5);
        Ok(())
    }

    #[test]
    fn velocity_reward_and_obs_autodiff_matches_finite_difference() -> Result<()> {
        let d = &Device::flex();
        let model = synthetic_wheel_legged_model();
        let task = VelocityTask::from_model_with_cfg(
            model,
            ManagerBasedRlEnvCfg::velocity_wheel_legged().into_play(),
            d,
        )?;
        let prev = task.reset(2, Mode::Train, Key::seed(3))?;
        let action_base = Tensor::from_data(
            TensorData::new((0..14).map(|i| (i as f32 - 6.0) * 0.04).collect(), [2, 7]),
            d,
        );
        let q_leaf = prev.qpos.clone().inner().autodiff().require_grad();
        let v_leaf = prev.qvel.clone().inner().autodiff().require_grad();
        let a_leaf = action_base.clone().inner().autodiff().require_grad();
        let next = task.advance(
            &prev,
            &a_leaf,
            (q_leaf.clone(), v_leaf.clone(), prev.warm.clone()),
        )?;
        let rew = task.reward(&prev, &next, &a_leaf)?;
        let obs = task.policy_obs(&next, Mode::Eval, Key::seed(5))?;
        let objective = rew.sum() + obs.sum() * 0.1;
        let grads = objective.backward();
        let grad_v = v_leaf
            .grad(&grads)
            .unwrap()
            .try_into_data()?
            .try_into_vec_as::<f32>()?;
        let grad_a = a_leaf
            .grad(&grads)
            .unwrap()
            .try_into_data()?
            .try_into_vec_as::<f32>()?;

        let eval_scalar = |v_vec: Vec<f32>, a_vec: Vec<f32>| -> Result<f32> {
            let v_t = Tensor::from_data(TensorData::new(v_vec, prev.qvel.dims()), d);
            let a_t = Tensor::from_data(TensorData::new(a_vec, [2, 7]), d);
            let n = task.advance(&prev, &a_t, (prev.qpos.clone(), v_t, prev.warm.clone()))?;
            let r = task.reward(&prev, &n, &a_t)?;
            let o = task.policy_obs(&n, Mode::Eval, Key::seed(5))?;
            Ok((r.sum() + o.sum() * 0.1).into_scalar::<f32>())
        };
        let eps = 1e-3f32;
        let v0 = prev
            .qvel
            .clone()
            .try_into_data()?
            .try_into_vec_as::<f32>()?;
        let a0 = action_base.try_into_data()?.try_into_vec_as::<f32>()?;
        for idx in [0usize, 1, 2, 5, 6] {
            let mut vp = v0.clone();
            let mut vm = v0.clone();
            vp[idx] += eps;
            vm[idx] -= eps;
            let fd = (eval_scalar(vp, a0.clone())? - eval_scalar(vm, a0.clone())?) / (2.0 * eps);
            assert!(
                (grad_v[idx] - fd).abs() < 2e-3,
                "qvel[{idx}] autodiff={} fd={fd}",
                grad_v[idx]
            );
        }
        for idx in [0usize, 3, 6] {
            let mut ap = a0.clone();
            let mut am = a0.clone();
            ap[idx] += eps;
            am[idx] -= eps;
            let fd = (eval_scalar(v0.clone(), ap)? - eval_scalar(v0.clone(), am)?) / (2.0 * eps);
            assert!(
                (grad_a[idx] - fd).abs() < 2e-3,
                "action[{idx}] autodiff={} fd={fd}",
                grad_a[idx]
            );
        }
        Ok(())
    }

    fn synthetic_serialleg_spec(with_feet: bool) -> RobotSpec {
        let mut links = Vec::with_capacity(11);
        links.push(Link {
            name: "base_link".into(),
            parent: 0,
            offset: [0.0; 3],
            rotation: [1.0, 0.0, 0.0, 0.0],
            axis: [0.0, 0.0, 1.0],
            joint: "root".into(),
            limit: [-1.0, 1.0],
            stiffness: 0.0,
            damping: 0.0,
            effort: 0.0,
            armature: 0.01,
        });
        for i in 1..=10 {
            links.push(Link {
                name: format!("link_{i}"),
                parent: 0,
                offset: [0.0, if i <= 5 { 0.12 } else { -0.12 }, -0.1],
                rotation: [1.0, 0.0, 0.0, 0.0],
                axis: [0.0, 1.0, 0.0],
                joint: format!("j_{i}"),
                limit: [-2.0, 2.0],
                stiffness: 60.0,
                damping: 3.0,
                effort: 20.0,
                armature: 0.01,
            });
        }
        // Mirror serialleg: 10 hinge joints, 6 actuated (0,2,3,5,7,8), 2 velocity wheels (2,7), 8 total actuators (2 gas springs at slots 6,7).
        let default_pose = vec![-0.17, -1.23, 0.0, -1.47, 1.38, 0.17, 1.23, 0.0, 1.47, -1.38];
        let mut vel = vec![false; 10];
        vel[2] = true;
        vel[7] = true;
        let feet = if with_feet {
            vec![
                crate::FootCapsule {
                    body: 3,
                    points: [[0.0, 0.0, 0.0], [0.0, 0.0, -0.02]],
                    radius: 0.04,
                },
                crate::FootCapsule {
                    body: 8,
                    points: [[0.0, 0.0, 0.0], [0.0, 0.0, -0.02]],
                    radius: 0.04,
                },
            ]
        } else {
            Vec::new()
        };
        RobotSpec {
            id: "test_serialleg".into(),
            name: "Test SerialLeg".into(),
            joints: 10,
            qpos: 17,
            qvel: 16,
            links,
            feet,
            tracked: vec![0],
            tracked_bodies: vec!["base_link".into()],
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
        }
    }

    #[test]
    fn underactuated_closed_chain_maps_6_actions_to_8_actuators_and_preserves_reset_pose()
    -> Result<()> {
        let d = &Device::flex();
        let spec = synthetic_serialleg_spec(false);
        let default_pose = spec.default_pose.clone();
        let model = Model::from_spec(&spec)?;
        let task = VelocityTask::from_model_with_cfg(
            model,
            ManagerBasedRlEnvCfg::velocity_serialleg(),
            d,
        )?;
        // policy = grav(3) + ang(3) + act_pos(4) + wheel_sincos(4) + act_vel(6) + last_act(6) + cmd(3) = 29
        assert_eq!(task.policy_dim(), 29);
        assert_eq!(task.action_spec().dim, 6);
        assert!((task.nominal_z() - 0.22).abs() < 1e-6);

        let state = task.reset(2, Mode::Train, Key::seed(11))?;
        let q = state
            .qpos
            .clone()
            .try_into_data()?
            .try_into_vec_as::<f32>()?;
        // Closed-chain joints must stay bit-exact at default_pose on reset (not torn apart by noise).
        for (j, &expected) in default_pose.iter().enumerate() {
            assert!(
                (f64::from(q[7 + j]) - expected).abs() < 1e-5,
                "joint {j} perturbed on closed-chain reset: got {}, expected {expected}",
                q[7 + j]
            );
        }

        let act = Tensor::from_data(TensorData::new(vec![1.0f32; 12], [2, 6]), d);
        let ctrl = task.control(&state, &act)?;
        assert_eq!(ctrl.dims(), [2, 8]);
        let c = ctrl.try_into_data()?.try_into_vec_as::<f32>()?;
        // Slots 6 and 7 (gas springs) must stay 0.0.
        assert_eq!(c[6], 0.0);
        assert_eq!(c[7], 0.0);
        // Wheel slots (1 and 4) must equal 1.0 * 15.0 = 15.0.
        assert!((c[1] - 15.0).abs() < 1e-5);
        assert!((c[4] - 15.0).abs() < 1e-5);
        // Active leg slot 0 must equal -0.17 + 0.25 = 0.08.
        assert!((c[0] - 0.08).abs() < 1e-5);

        // Verify rough terrain task compiles HeightScan and spawns above local terrain surface.
        let rough_cfg = ManagerBasedRlEnvCfg::velocity_serialleg_rough();
        let rough_task = VelocityTask::from_model_with_cfg(Model::from_spec(&spec)?, rough_cfg, d)?;
        assert!(rough_task.generated_terrain().is_some());
        // policy stays blind (29 dims), critic gains 6x4=24 HeightScan dims (57 + 24 = 81).
        assert_eq!(rough_task.policy_dim(), 29);
        assert_eq!(rough_task.critic_dim(), 81);
        let rough_state = rough_task.reset(4, Mode::Eval, Key::seed(13))?;
        let rough_obs = rough_task.observe(&rough_state, Mode::Eval, Key::seed(15))?;
        assert_eq!(rough_obs.policy.dims(), [4, 29]);
        assert_eq!(rough_obs.critic.dims(), [4, 81]);
        let crit_vals = rough_obs.critic.try_into_data()?.try_into_vec_as::<f32>()?;
        assert!(crit_vals.iter().all(|v| v.is_finite()));

        // Verify jump_serialleg compiles JumpCommand (33 policy, 61 critic), ticks phase,
        // and delivers positive upward height gradient ∂r/∂z at apex_phase.
        let jump_task = VelocityTask::from_model_with_cfg(
            Model::from_spec(&spec)?,
            ManagerBasedRlEnvCfg::jump_serialleg().into_play(),
            d,
        )?;
        assert!(jump_task.has_jump());
        assert_eq!(jump_task.jump_duration_steps(), Some(50));
        assert_eq!(jump_task.policy_dim(), 33);
        assert_eq!(jump_task.critic_dim(), 61);
        let mut jump_state = jump_task.reset(2, Mode::Eval, Key::seed(19))?;
        // World 0: active jump at phase=0.54 (next phase = 0.56, right at apex_phase=0.56)
        // World 1: idle (no jump active)
        jump_state.jump_state = Tensor::from_data(
            TensorData::new(vec![1.0f32, 0.35, 0.54, 0.0, 0.0, 0.0], [2, 3]),
            d,
        );
        let q_leaf = jump_state.qpos.clone().inner().autodiff().require_grad();
        let a_zero = Tensor::zeros([2, 6], d);
        let next = jump_task.advance(
            &jump_state,
            &a_zero,
            (
                q_leaf.clone(),
                jump_state.qvel.clone(),
                jump_state.warm.clone(),
            ),
        )?;
        let rew = jump_task.reward(&jump_state, &next, &a_zero)?;
        let grads = rew.sum().backward();
        let grad_q = q_leaf
            .grad(&grads)
            .unwrap()
            .try_into_data()?
            .try_into_vec_as::<f32>()?;
        // World 0 at z=0.22 with z_goal=0.57 must have strong positive ∂r/∂z (> 0.1).
        assert!(
            grad_q[2] > 0.1,
            "expected positive upward jump gradient ∂r/∂z, got {}",
            grad_q[2]
        );
        // World 1 (idle at nominal_z=0.22) must have ~0 height gradient.
        let nq = jump_task.model().qpos();
        assert!(
            grad_q[nq + 2].abs() < 1e-4,
            "idle world at nominal_z should have ~0 ∂r/∂z, got {}",
            grad_q[nq + 2]
        );
        // Verify phase resets cleanly to 0 when crossing 1.0.
        jump_state.jump_state = Tensor::from_data(
            TensorData::new(vec![1.0f32, 0.35, 0.99, 0.0, 0.0, 0.0], [2, 3]),
            d,
        );
        let finished = jump_task.advance(
            &jump_state,
            &a_zero,
            (
                jump_state.qpos.clone(),
                jump_state.qvel.clone(),
                jump_state.warm.clone(),
            ),
        )?;
        let js = finished
            .jump_state
            .try_into_data()?
            .try_into_vec_as::<f32>()?;
        assert_eq!(js, vec![0.0; 6]);
        Ok(())
    }

    #[test]
    fn reward_with_curriculum_breakdown_and_weight_schedule() -> Result<()> {
        use nabla_env::{CurriculumManagerCfg, CurriculumTerm, CurriculumTermCfg, RewardStage};

        let d = &Device::flex();
        let model = synthetic_wheel_legged_model();
        let cfg = ManagerBasedRlEnvCfg::velocity_wheel_legged();
        let task = VelocityTask::from_model_with_cfg(model, cfg, d)?;

        let prev = task.reset(4, Mode::Train, Key::seed(31))?;
        let action = Tensor::from_data(
            TensorData::new((0..28).map(|i| (i as f32 - 14.0) * 0.03).collect(), [4, 7]),
            d,
        );
        let q_leaf = prev.qpos.clone().inner().autodiff().require_grad();
        let v_leaf = prev.qvel.clone().inner().autodiff().require_grad();
        let a_leaf = action.clone().inner().autodiff().require_grad();
        let next = task.advance(&prev, &a_leaf, (q_leaf, v_leaf, prev.warm.clone()))?;

        let (base_total, base_breakdown) =
            task.reward_with_curriculum(&prev, &next, &a_leaf, None)?;
        let base_total_mean = f64::from(
            base_total
                .clone()
                .inner()
                .mean()
                .try_into_data()?
                .try_into_vec_as::<f32>()?[0],
        );
        let base_sum: f64 = base_breakdown.values().sum();
        assert!(
            (base_sum - base_total_mean).abs() < 1e-5,
            "breakdown sum {base_sum} != total mean {base_total_mean}"
        );
        assert_eq!(base_breakdown.len(), task.rewards.len());

        // Fast path `reward()` must match `reward_with_curriculum(..., None)`.
        let fast_total = task.reward(&prev, &next, &a_leaf)?;
        let diff = (fast_total.inner() - base_total.clone().inner())
            .abs()
            .max()
            .try_into_data()?
            .try_into_vec_as::<f32>()?[0];
        assert!(diff < 1e-6, "fast reward diverged by {diff}");

        // Verify autodiff still flows through `reward_with_curriculum`.
        let grads = base_total.sum().backward();
        assert!(a_leaf.grad(&grads).is_some());

        // Verify RewardWeightSchedule integration with CurriculumManager and direct 2.5x scaling.
        let target_name = task.rewards[0].name.clone();
        let mut curr_cfg = CurriculumManagerCfg::default();
        curr_cfg.upsert(CurriculumTermCfg {
            name: "boost_first_term".into(),
            term: CurriculumTerm::RewardWeightSchedule {
                reward_name: target_name.clone(),
                stages: vec![RewardStage {
                    after_update: 5,
                    weight_scale: 2.5,
                }],
            },
        });
        let mut curriculum = CurriculumManager::new(&curr_cfg, 4, 1, 1)?;
        curriculum.on_update(5, 0.0);
        let (curr_total, curr_breakdown) =
            task.reward_with_curriculum(&prev, &next, &a_leaf, Some(&curriculum))?;
        let curr_mean = f64::from(
            curr_total
                .inner()
                .mean()
                .try_into_data()?
                .try_into_vec_as::<f32>()?[0],
        );
        let curr_sum: f64 = curr_breakdown.values().sum();
        assert!((curr_sum - curr_mean).abs() < 1e-5);
        let curr_scale = curriculum.reward_weight_scale(&target_name);
        assert!(
            (curr_breakdown[&target_name] - base_breakdown[&target_name] * curr_scale).abs() < 1e-5
        );

        // Directly verify non-unit scale factor (2.5x) scales the named term & total sum.
        let (scaled_total, scaled_breakdown) = task.eval_rewards(
            &prev,
            &next,
            &a_leaf,
            None,
            |name| if name == target_name { 2.5 } else { 1.0 },
            true,
        )?;
        let scaled_mean = f64::from(
            scaled_total
                .inner()
                .mean()
                .try_into_data()?
                .try_into_vec_as::<f32>()?[0],
        );
        let scaled_sum: f64 = scaled_breakdown.values().sum();
        assert!((scaled_sum - scaled_mean).abs() < 1e-5);
        assert!(
            (scaled_breakdown[&target_name] - base_breakdown[&target_name] * 2.5).abs() < 1e-5,
            "expected 2.5x scaling for `{target_name}`: base={} scaled={}",
            base_breakdown[&target_name],
            scaled_breakdown[&target_name]
        );
        let expected_delta = base_breakdown[&target_name] * 1.5;
        assert!(((scaled_mean - base_total_mean) - expected_delta).abs() < 1e-5);
        Ok(())
    }

    #[test]
    fn resample_commands_scaled_halves_bounds_and_respects_done_mask() -> Result<()> {
        let d = &Device::flex();
        let model = synthetic_wheel_legged_model();
        let mut cfg = ManagerBasedRlEnvCfg::velocity_wheel_legged();
        for entry in &mut cfg.commands.terms {
            if let CommandTerm::Velocity2D {
                lin_vel_x,
                lin_vel_y,
                ang_vel_z,
                resample_prob,
                standing_prob,
            } = &mut entry.term
            {
                *lin_vel_x = [-2.0, 4.0];
                *lin_vel_y = [-1.0, 1.0];
                *ang_vel_z = [-2.0, 2.0];
                *resample_prob = 1.0;
                *standing_prob = 0.0;
            }
        }
        let task = VelocityTask::from_model_with_cfg(model, cfg, d)?;
        let mut base_state = task.reset(8, Mode::Eval, Key::seed(41))?;
        let sentinel = Tensor::from_data(TensorData::new(vec![9.0f32; 24], [8, 3]), d);
        base_state.commands = sentinel.clone();

        // Mark world 0 and world 7 as done -> must retain sentinel commands.
        let done = Tensor::<1, Bool>::from_data(
            TensorData::new(
                vec![true, false, false, false, false, false, false, true],
                [8],
            ),
            d,
        );
        let full = task.resample_commands_scaled(base_state.clone(), &done, 1.0, Key::seed(77))?;
        let half = task.resample_commands_scaled(base_state, &done, 0.5, Key::seed(77))?;

        let full_vals = full.commands.try_into_data()?.try_into_vec_as::<f32>()?;
        let half_vals = half
            .commands
            .clone()
            .try_into_data()?
            .try_into_vec_as::<f32>()?;

        for w in [0usize, 7] {
            for c in 0..3 {
                assert_eq!(full_vals[w * 3 + c], 9.0);
                assert_eq!(half_vals[w * 3 + c], 9.0);
            }
        }
        for w in 1..7 {
            let hx = half_vals[w * 3];
            let hy = half_vals[w * 3 + 1];
            let hz = half_vals[w * 3 + 2];
            assert!((hx - 0.5 * full_vals[w * 3]).abs() < 1e-5);
            assert!((hy - 0.5 * full_vals[w * 3 + 1]).abs() < 1e-5);
            assert!((hz - 0.5 * full_vals[w * 3 + 2]).abs() < 1e-5);
            assert!((-1.0 - 1e-5..=2.0 + 1e-5).contains(&hx));
            assert!((-0.5 - 1e-5..=0.5 + 1e-5).contains(&hy));
            assert!((-1.0 - 1e-5..=1.0 + 1e-5).contains(&hz));
        }
        assert!(
            task.resample_commands_scaled(half, &done, -0.1, Key::seed(1))
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn reset_on_tiles_and_history_and_sensors() -> Result<()> {
        let d = &Device::flex();
        let mut cfg = ManagerBasedRlEnvCfg::velocity_flat();
        // Verify history_len > 1 compiles cleanly without error gate.
        if let Some(policy) = cfg
            .observations
            .groups
            .iter_mut()
            .find(|g| g.name == "policy")
        {
            policy.history_len = 4;
        }
        let g1_hist = VelocityTask::from_model_with_cfg(Model::new()?, cfg, d)?;
        assert_eq!(g1_hist.policy_frame_dim(), 96);
        assert_eq!(g1_hist.policy_history_len(), 4);
        assert_eq!(g1_hist.policy_dim(), 96 * 4);
        let hist_state = g1_hist.reset(2, Mode::Eval, Key::seed(3))?;
        let sensors = SensorReadings::default();
        let obs_none = g1_hist.observe(&hist_state, Mode::Eval, Key::seed(5))?;
        let obs_sens =
            g1_hist.observe_with_sensors(&hist_state, Some(&sensors), Mode::Eval, Key::seed(5))?;
        assert_eq!(obs_none.policy.dims(), [2, 96]);
        assert_eq!(obs_sens.policy.dims(), [2, 96]);
        assert_eq!(obs_sens.critic.dims(), [2, 133]);

        // Verify reset_on_tiles places each world on exact requested terrain spawn (modulo n_spawns).
        let mut rough_cfg = ManagerBasedRlEnvCfg::velocity_flat();
        rough_cfg.terrain = ManagerBasedRlEnvCfg::velocity_serialleg_rough().terrain;
        let rough_task = VelocityTask::from_model_with_cfg(Model::new()?, rough_cfg, d)?;
        let terrain = rough_task
            .generated_terrain()
            .expect("rough config must generate terrain");
        let n_spawns = terrain.spawns.len();
        assert!(n_spawns >= 4);
        let tiles = [3usize, 0, n_spawns + 2, 5];
        let tile_state = rough_task.reset_on_tiles(&tiles, Mode::Eval, Key::seed(17))?;
        let nq = rough_task.model().qpos();
        let q = tile_state.qpos.try_into_data()?.try_into_vec_as::<f32>()?;
        for (w, &tile_idx) in tiles.iter().enumerate() {
            let expected = terrain.spawns[tile_idx % n_spawns];
            assert!((q[w * nq] - expected[0] as f32).abs() < 1e-5);
            assert!((q[w * nq + 1] - expected[1] as f32).abs() < 1e-5);
            assert!((q[w * nq + 2] - (expected[2] + rough_task.nominal_z()) as f32).abs() < 1e-5);
        }
        assert!(
            rough_task
                .reset_on_tiles(&[], Mode::Eval, Key::seed(1))
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn manager_based_standup_serialleg_null_command_resets_observes_and_differentiates()
    -> Result<()> {
        let d = &Device::flex();
        let model = Model::from_spec(&synthetic_serialleg_spec(false))?;
        let task = VelocityTask::from_model_with_cfg(
            model,
            ManagerBasedRlEnvCfg::standup_serialleg().into_play(),
            d,
        )?;
        assert!(!task.has_velocity_command());
        assert!(!task.has_jump());
        // No 3-dim velocity command in standup_serialleg policy obs: 29 - 3 = 26.
        assert_eq!(task.policy_dim(), 26);
        assert_eq!(task.action_spec().dim, 6);

        let prev = task.reset(2, Mode::Train, Key::seed(101))?;
        let cmd_init = prev
            .commands
            .clone()
            .try_into_data()?
            .try_into_vec_as::<f32>()?;
        assert_eq!(cmd_init, vec![0.0; 6]);

        let done_none = Tensor::<1, Bool>::from_data(TensorData::new(vec![false, false], [2]), d);
        let resampled =
            task.resample_commands_scaled(prev.clone(), &done_none, 1.0, Key::seed(9))?;
        let cmd_after = resampled
            .commands
            .try_into_data()?
            .try_into_vec_as::<f32>()?;
        assert_eq!(cmd_after, vec![0.0; 6]);

        let q_leaf = prev.qpos.clone().inner().autodiff().require_grad();
        let v_leaf = prev.qvel.clone().inner().autodiff().require_grad();
        let action_vals: Vec<f32> = (0..12).map(|i| (i as f32 - 5.5) * 0.08).collect();
        let a_leaf = Tensor::from_data(TensorData::new(action_vals, [2, 6]), d)
            .inner()
            .autodiff()
            .require_grad();
        let next = task.advance(
            &prev,
            &a_leaf,
            (q_leaf.clone(), v_leaf.clone(), prev.warm.clone()),
        )?;
        let obs = task.observe(&next, Mode::Eval, Key::seed(103))?;
        assert_eq!(obs.policy.dims(), [2, 26]);
        assert_eq!(obs.critic.dims(), [2, task.critic_dim()]);

        let (rew, breakdown) =
            task.reward_with_curriculum_and_sensors(&prev, &next, &a_leaf, None, None)?;
        assert!(breakdown.contains_key("action_l2"));
        assert!(breakdown.contains_key("torque_l2"));
        assert!(breakdown.contains_key("joint_acc_l2"));
        let grads = (rew.sum() + obs.policy.sum() * 0.05).backward();
        assert!(q_leaf.grad(&grads).is_some());
        assert!(v_leaf.grad(&grads).is_some());
        assert!(a_leaf.grad(&grads).is_some());
        Ok(())
    }

    #[test]
    fn locomotion_serialleg_rma_compiles_history_rewards_and_illegal_contact() -> Result<()> {
        use crate::ContactReading;

        let d = &Device::flex();
        let model = Model::from_spec(&synthetic_serialleg_spec(true))?;
        let task = VelocityTask::from_model_with_cfg(
            model,
            ManagerBasedRlEnvCfg::locomotion_serialleg_rma().into_play(),
            d,
        )?;
        assert!(task.has_velocity_command());
        assert_eq!(task.policy_history_len(), 5);
        assert_eq!(task.policy_frame_dim(), 29);
        assert_eq!(task.policy_dim(), 5 * 29);
        assert_eq!(task.obs_spec().get("policy").unwrap().dim, 5 * 29);

        let mut prev = task.reset(2, Mode::Eval, Key::seed(201))?;
        // World 0 moving (vx = 0.8), world 1 stationary (vx = 0.0).
        prev.commands = Tensor::from_data(
            TensorData::new(vec![0.8f32, 0.0, 0.0, 0.0, 0.0, 0.0], [2, 3]),
            d,
        );
        let action = Tensor::from_data(TensorData::new(vec![0.25f32; 12], [2, 6]), d);
        let next = task.advance(
            &prev,
            &action,
            (prev.qpos.clone(), prev.qvel.clone(), prev.warm.clone()),
        )?;

        let (rew_none, breakdown_none) =
            task.reward_with_curriculum_and_sensors(&prev, &next, &action, None, None)?;
        assert_eq!(breakdown_none["feet_air_time"], 0.0);
        assert!(breakdown_none["action_l2"] < 0.0);
        assert!(breakdown_none["torque_l2"] < 0.0);

        let sensors = SensorReadings {
            contact: Some(ContactReading {
                forces: Tensor::from_data(
                    TensorData::new(vec![10.0f32, 20.0, 3000.0, 5.0], [2, 2]),
                    d,
                ),
                in_contact: Tensor::from_data(
                    TensorData::new(vec![0.0f32, 0.0, 0.0, 0.0], [2, 2]),
                    d,
                ),
                air_time: Tensor::from_data(
                    TensorData::new(vec![0.35f32, 0.35, 0.35, 0.35], [2, 2]),
                    d,
                ),
                contact_time: Tensor::zeros([2, 2], d),
            }),
            ..Default::default()
        };
        let (rew_sens, breakdown_sens) =
            task.reward_with_curriculum_and_sensors(&prev, &next, &action, None, Some(&sensors))?;
        assert!(breakdown_sens["feet_air_time"] > 0.0);
        let r_none = rew_none.try_into_data()?.try_into_vec_as::<f32>()?;
        let r_sens = rew_sens.try_into_data()?.try_into_vec_as::<f32>()?;
        // World 0 (moving) gets positive air-time bonus; world 1 (standing still) is gated to 0.
        assert!(r_sens[0] > r_none[0]);
        assert!((r_sens[1] - r_none[1]).abs() < 1e-6);

        let (term_none, trunc_none) = task.ends_with_sensors(&next, None)?;
        assert_eq!(
            term_none.try_into_data()?.try_into_vec_as::<bool>()?,
            vec![false, false]
        );
        assert_eq!(
            trunc_none.try_into_data()?.try_into_vec_as::<bool>()?,
            vec![false, false]
        );

        let (term_sens, _) = task.ends_with_sensors(&next, Some(&sensors))?;
        // World 0 forces=[10, 20] <= 2500 -> false; World 1 forces=[3000, 5] > 2500 -> true.
        assert_eq!(
            term_sens.try_into_data()?.try_into_vec_as::<bool>()?,
            vec![false, true]
        );
        Ok(())
    }

    #[test]
    fn mdp_rewards_feet_slide_undesired_contacts_and_autodiff_finite_diff() -> Result<()> {
        use crate::ContactReading;
        use nabla_env::RewardTermCfg;

        let d = &Device::flex();
        let model = synthetic_wheel_legged_model();
        let mut cfg = ManagerBasedRlEnvCfg::velocity_wheel_legged().into_play();
        cfg.rewards.terms = vec![
            RewardTermCfg {
                name: "action_l2".into(),
                weight: -0.5,
                term: RewardTerm::ActionL2,
            },
            RewardTermCfg {
                name: "torque_l2".into(),
                weight: -1e-2,
                term: RewardTerm::TorqueL2,
            },
            RewardTermCfg {
                name: "joint_acc_l2".into(),
                weight: -2e-3,
                term: RewardTerm::JointAccL2,
            },
            RewardTermCfg {
                name: "feet_slide".into(),
                weight: -0.25,
                term: RewardTerm::FeetSlide,
            },
            RewardTermCfg {
                name: "undesired_contacts".into(),
                weight: -0.1,
                term: RewardTerm::UndesiredContacts {
                    force_threshold: 50.0,
                },
            },
        ];
        let task = VelocityTask::from_model_with_cfg(model, cfg, d)?;
        let prev = task.reset(2, Mode::Eval, Key::seed(301))?;
        let action_base = Tensor::from_data(
            TensorData::new((0..14).map(|i| (i as f32 - 6.5) * 0.05).collect(), [2, 7]),
            d,
        );
        let mut q_next_init = prev
            .qpos
            .clone()
            .try_into_data()?
            .try_into_vec_as::<f32>()?;
        let nq = task.model().qpos();
        // Shift X position so foot slides horizontally relative to prev.
        q_next_init[0] += 0.05;
        q_next_init[nq] -= 0.04;
        // Shift joint angles slightly so PD torque is non-zero and strictly inside effort_limit.
        q_next_init[7] += 0.05;
        q_next_init[nq + 8] -= 0.05;
        let q_next_base = Tensor::from_data(TensorData::new(q_next_init.clone(), [2, nq]), d);
        let v_next_base = Tensor::from_data(
            TensorData::new((0..26).map(|i| (i as f32 - 12.0) * 0.03).collect(), [2, 13]),
            d,
        );

        let sensors = SensorReadings {
            contact: Some(ContactReading {
                forces: Tensor::from_data(TensorData::new(vec![120.0f32, 20.0], [2, 1]), d),
                in_contact: Tensor::from_data(TensorData::new(vec![1.0f32, 0.0], [2, 1]), d),
                air_time: Tensor::zeros([2, 1], d),
                contact_time: Tensor::zeros([2, 1], d),
            }),
            ..Default::default()
        };
        let next_tmp = task.advance(
            &prev,
            &action_base,
            (q_next_base.clone(), v_next_base.clone(), prev.warm.clone()),
        )?;
        let (rew_sens, bd_sens) = task.reward_with_curriculum_and_sensors(
            &prev,
            &next_tmp,
            &action_base,
            None,
            Some(&sensors),
        )?;
        assert!(bd_sens["undesired_contacts"] < 0.0);
        assert!(bd_sens["feet_slide"] < 0.0);
        let r_sens = rew_sens.try_into_data()?.try_into_vec_as::<f32>()?;
        // World 0 has contact force 120 > 50 and in_contact=1, world 1 has force 20 <= 50 and in_contact=0.
        assert!(r_sens[0] < r_sens[1]);

        let (_, bd_no_sens) =
            task.reward_with_curriculum_and_sensors(&prev, &next_tmp, &action_base, None, None)?;
        assert_eq!(bd_no_sens["undesired_contacts"], 0.0);
        // Proximity proxy activates near z=0 nominal stance so feet_slide remains negative without sensors.
        assert!(bd_no_sens["feet_slide"] < 0.0);

        // Finite-difference autodiff check across ActionL2, TorqueL2, JointAccL2, and FeetSlide (with proxy).
        let q_leaf = q_next_base.clone().inner().autodiff().require_grad();
        let v_leaf = v_next_base.clone().inner().autodiff().require_grad();
        let a_leaf = action_base.clone().inner().autodiff().require_grad();
        let next = task.advance(
            &prev,
            &a_leaf,
            (q_leaf.clone(), v_leaf.clone(), prev.warm.clone()),
        )?;
        let rew = task.reward(&prev, &next, &a_leaf)?;
        let grads = rew.sum().backward();
        let grad_q = q_leaf
            .grad(&grads)
            .unwrap()
            .try_into_data()?
            .try_into_vec_as::<f32>()?;
        let grad_v = v_leaf
            .grad(&grads)
            .unwrap()
            .try_into_data()?
            .try_into_vec_as::<f32>()?;
        let grad_a = a_leaf
            .grad(&grads)
            .unwrap()
            .try_into_data()?
            .try_into_vec_as::<f32>()?;

        let eval_scalar = |q_vec: Vec<f32>, v_vec: Vec<f32>, a_vec: Vec<f32>| -> Result<f32> {
            let q_t = Tensor::from_data(TensorData::new(q_vec, [2, nq]), d);
            let v_t = Tensor::from_data(TensorData::new(v_vec, [2, 13]), d);
            let a_t = Tensor::from_data(TensorData::new(a_vec, [2, 7]), d);
            let n_st = task.advance(&prev, &a_t, (q_t, v_t, prev.warm.clone()))?;
            Ok(task.reward(&prev, &n_st, &a_t)?.sum().into_scalar::<f32>())
        };
        let eps = 1e-3f32;
        let v0 = v_next_base.try_into_data()?.try_into_vec_as::<f32>()?;
        let a0 = action_base.try_into_data()?.try_into_vec_as::<f32>()?;
        for idx in [0usize, 2, 7] {
            let mut qp = q_next_init.clone();
            let mut qm = q_next_init.clone();
            qp[idx] += eps;
            qm[idx] -= eps;
            let fd = (eval_scalar(qp, v0.clone(), a0.clone())?
                - eval_scalar(qm, v0.clone(), a0.clone())?)
                / (2.0 * eps);
            assert!(
                (grad_q[idx] - fd).abs() < 5e-3,
                "qpos[{idx}] autodiff={} fd={fd}",
                grad_q[idx]
            );
        }
        for idx in [6usize, 11] {
            let mut vp = v0.clone();
            let mut vm = v0.clone();
            vp[idx] += eps;
            vm[idx] -= eps;
            let fd = (eval_scalar(q_next_init.clone(), vp, a0.clone())?
                - eval_scalar(q_next_init.clone(), vm, a0.clone())?)
                / (2.0 * eps);
            assert!(
                (grad_v[idx] - fd).abs() < 5e-3,
                "qvel[{idx}] autodiff={} fd={fd}",
                grad_v[idx]
            );
        }
        for idx in [0usize, 5, 6] {
            let mut ap = a0.clone();
            let mut am = a0.clone();
            ap[idx] += eps;
            am[idx] -= eps;
            let fd = (eval_scalar(q_next_init.clone(), v0.clone(), ap)?
                - eval_scalar(q_next_init.clone(), v0.clone(), am)?)
                / (2.0 * eps);
            assert!(
                (grad_a[idx] - fd).abs() < 5e-3,
                "action[{idx}] autodiff={} fd={fd}",
                grad_a[idx]
            );
        }
        Ok(())
    }

    #[test]
    fn custom_terms_obs_reward_autodiff_and_termination_end_to_end() -> Result<()> {
        use nabla_env::{CurriculumManagerCfg, CurriculumTerm, CurriculumTermCfg, RewardStage};
        use std::sync::Arc;

        let d = &Device::flex();
        let make_cfg = || {
            let mut cfg = ManagerBasedRlEnvCfg::standup_serialleg().into_play();
            if let Some(policy) = cfg
                .observations
                .groups
                .iter_mut()
                .find(|g| g.name == "policy")
            {
                policy.history_len = 3;
            }
            cfg
        };
        let spec = synthetic_serialleg_spec(false);

        // Validation guards on builder hooks.
        assert!(
            VelocityTask::from_model_with_cfg(Model::from_spec(&spec)?, make_cfg(), d)?
                .with_custom_obs(
                    "   ",
                    2,
                    CustomObsTarget::Policy,
                    Arc::new(|ctx| Ok(part(&ctx.state.qpos, 0, 2))),
                )
                .is_err()
        );
        assert!(
            VelocityTask::from_model_with_cfg(Model::from_spec(&spec)?, make_cfg(), d)?
                .with_custom_obs(
                    "zero_dim",
                    0,
                    CustomObsTarget::Policy,
                    Arc::new(|ctx| Ok(part(&ctx.state.qpos, 0, 1))),
                )
                .is_err()
        );
        assert!(
            VelocityTask::from_model_with_cfg(Model::from_spec(&spec)?, make_cfg(), d)?
                .with_custom_reward(
                    "bad_weight",
                    f64::NAN,
                    Arc::new(|ctx| Ok(part(&ctx.next.qpos, 2, 1).squeeze_dim::<1>(1))),
                )
                .is_err()
        );
        assert!(
            VelocityTask::from_model_with_cfg(Model::from_spec(&spec)?, make_cfg(), d)?
                .with_custom_termination(
                    "",
                    TerminationKind::Failure,
                    Arc::new(|state, _| {
                        Ok(part(&state.qpos, 2, 1).squeeze_dim::<1>(1).lower_elem(0.0))
                    }),
                )
                .is_err()
        );

        let base_task = VelocityTask::from_model_with_cfg(Model::from_spec(&spec)?, make_cfg(), d)?;
        let base_pol_frame = base_task.policy_frame_dim();
        let base_crit_frame = base_task.critic_frame_dim();

        let task = base_task
            .with_custom_obs(
                "root_xy",
                2,
                CustomObsTarget::Policy,
                Arc::new(|ctx| Ok(part(&ctx.state.qpos, 0, 2))),
            )?
            .with_custom_obs(
                "root_z",
                1,
                CustomObsTarget::Critic,
                Arc::new(|ctx| Ok(part(&ctx.state.qpos, 2, 1))),
            )?
            .with_custom_obs(
                "shared_cmd_x",
                1,
                CustomObsTarget::Both,
                Arc::new(|ctx| Ok(part(&ctx.state.commands, 0, 1))),
            )?
            .with_custom_reward(
                "custom_height_track",
                2.0,
                Arc::new(|ctx| {
                    let z = part(&ctx.next.qpos, 2, 1).squeeze_dim::<1>(1);
                    Ok(-(z - 0.30).square())
                }),
            )?
            .with_custom_termination(
                "custom_oob_x",
                TerminationKind::Failure,
                Arc::new(|state, _| {
                    Ok(part(&state.qpos, 0, 1)
                        .squeeze_dim::<1>(1)
                        .greater_elem(5.0))
                }),
            )?
            .with_custom_termination(
                "custom_timeout_y",
                TerminationKind::TimeOut,
                Arc::new(|state, _| {
                    Ok(part(&state.qpos, 1, 1)
                        .squeeze_dim::<1>(1)
                        .greater_elem(5.0))
                }),
            )?;

        assert_eq!(task.policy_frame_dim(), base_pol_frame + 3);
        assert_eq!(task.policy_dim(), (base_pol_frame + 3) * 3);
        assert_eq!(task.critic_frame_dim(), base_crit_frame + 2);
        assert_eq!(task.critic_dim(), base_crit_frame + 2);
        assert_eq!(
            task.obs_spec().get("policy").unwrap().dim,
            (base_pol_frame + 3) * 3
        );
        assert_eq!(
            task.obs_spec().get("critic").unwrap().dim,
            base_crit_frame + 2
        );

        let mut prev = task.reset(2, Mode::Eval, Key::seed(401))?;
        let nq = task.model().qpos();
        let mut q_vals = prev
            .qpos
            .clone()
            .try_into_data()?
            .try_into_vec_as::<f32>()?;
        // World 0: x = 6.0 (custom Failure), y = 0.0, z = 0.22
        // World 1: x = 1.5, y = 6.0 (custom TimeOut), z = 0.22
        q_vals[0] = 6.0;
        q_vals[nq] = 1.5;
        q_vals[nq + 1] = 6.0;
        prev.qpos = Tensor::from_data(TensorData::new(q_vals, [2, nq]), d);
        prev.commands = Tensor::from_data(
            TensorData::new(vec![0.4f32, 0.0, 0.0, -0.3, 0.0, 0.0], [2, 3]),
            d,
        );

        let obs_p = task.policy_obs_with_sensors(&prev, None, Mode::Eval, Key::seed(403))?;
        let obs_c = task.critic_obs_with_sensors(&prev, None)?;
        let obs_both = task.observe_with_sensors(&prev, None, Mode::Eval, Key::seed(403))?;
        assert_eq!(obs_p.dims(), [2, base_pol_frame + 3]);
        assert_eq!(obs_c.dims(), [2, base_crit_frame + 2]);
        assert_eq!(obs_both.policy.dims(), [2, base_pol_frame + 3]);
        assert_eq!(obs_both.critic.dims(), [2, base_crit_frame + 2]);

        let p_vec = obs_both.policy.try_into_data()?.try_into_vec_as::<f32>()?;
        let pol_w = base_pol_frame + 3;
        // Policy tail for world 0: [x=6.0, y=0.0, shared_cmd_x=0.4]
        assert!((p_vec[base_pol_frame] - 6.0).abs() < 1e-5);
        assert!((p_vec[base_pol_frame + 1] - 0.0).abs() < 1e-5);
        assert!((p_vec[base_pol_frame + 2] - 0.4).abs() < 1e-5);
        // Policy tail for world 1: [x=1.5, y=6.0, shared_cmd_x=-0.3]
        assert!((p_vec[pol_w + base_pol_frame] - 1.5).abs() < 1e-5);
        assert!((p_vec[pol_w + base_pol_frame + 1] - 6.0).abs() < 1e-5);
        assert!((p_vec[pol_w + base_pol_frame + 2] + 0.3).abs() < 1e-5);

        let c_vec = obs_both.critic.try_into_data()?.try_into_vec_as::<f32>()?;
        assert!((c_vec[base_crit_frame] - 0.22).abs() < 1e-5);
        assert!((c_vec[base_crit_frame + 1] - 0.4).abs() < 1e-5);

        // Verify custom terminations route Failure -> terminated and TimeOut -> truncated.
        let (terminated, truncated) = task.ends_with_sensors(&prev, None)?;
        assert_eq!(
            terminated.try_into_data()?.try_into_vec_as::<bool>()?,
            vec![true, false]
        );
        assert_eq!(
            truncated.try_into_data()?.try_into_vec_as::<bool>()?,
            vec![false, true]
        );

        // Verify custom reward breakdown, curriculum weight scaling, and autodiff gradient flow.
        let q_leaf = prev.qpos.clone().inner().autodiff().require_grad();
        let a_zero = Tensor::zeros([2, 6], d);
        let next = task.advance(
            &prev,
            &a_zero,
            (q_leaf.clone(), prev.qvel.clone(), prev.warm.clone()),
        )?;
        let (rew_base, bd_base) =
            task.reward_with_curriculum_and_sensors(&prev, &next, &a_zero, None, None)?;
        assert!(bd_base.contains_key("custom_height_track"));
        // custom_height_track = -2.0 * dt * (0.22 - 0.30)^2 = -2.0 * 0.02 * 0.0064 = -0.000256
        assert!((bd_base["custom_height_track"] + 0.000256).abs() < 1e-6);
        let grads = rew_base.sum().backward();
        let grad_q = q_leaf
            .grad(&grads)
            .unwrap()
            .try_into_data()?
            .try_into_vec_as::<f32>()?;
        assert!(
            grad_q[2] > 0.0,
            "expected positive ∂r/∂z from custom_height_track at z=0.22 < 0.30, got {}",
            grad_q[2]
        );

        let mut curr_cfg = CurriculumManagerCfg::default();
        curr_cfg.upsert(CurriculumTermCfg {
            name: "boost_custom".into(),
            term: CurriculumTerm::RewardWeightSchedule {
                reward_name: "custom_height_track".into(),
                stages: vec![RewardStage {
                    after_update: 1,
                    weight_scale: 3.0,
                }],
            },
        });
        let mut curriculum = CurriculumManager::new(&curr_cfg, 2, 1, 1)?;
        curriculum.on_update(1, 0.0);
        let (_, bd_curr) = task.reward_with_curriculum_and_sensors(
            &prev,
            &next,
            &a_zero,
            Some(&curriculum),
            None,
        )?;
        assert!(
            (bd_curr["custom_height_track"] - bd_base["custom_height_track"] * 3.0).abs() < 1e-7
        );

        // Shape mismatch errors on custom hooks are caught cleanly.
        let bad_obs_task =
            VelocityTask::from_model_with_cfg(Model::from_spec(&spec)?, make_cfg(), d)?
                .with_custom_obs(
                    "wrong_cols",
                    4,
                    CustomObsTarget::Policy,
                    Arc::new(|ctx| Ok(part(&ctx.state.qpos, 0, 2))),
                )?;
        assert!(
            bad_obs_task
                .policy_obs_with_sensors(&prev, None, Mode::Eval, Key::seed(1))
                .is_err()
        );
        Ok(())
    }
}
