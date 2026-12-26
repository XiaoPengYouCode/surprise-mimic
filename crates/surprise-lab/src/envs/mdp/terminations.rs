//! Built-in framework-general termination terms (`"lab::*"`).
//!
//! Each term registers a [`crate::managers::term_registry::TerminationFactory`] and exposes a typed
//! config builder returning [`crate::envs::manager_based_rl_env_cfg::TerminationTermCfg`].

use crate::envs::env_view::EnvView;
use crate::envs::manager_based_rl_env_cfg::{TerminationKind, TerminationTermCfg};
use crate::envs::mdp::{
    relative_root_z, resolve_contact_reading, validate_contact_sensor, validate_opt_sensor_name,
};
use crate::error::{Error, Result};
use crate::managers::term_registry::{TerminationFactory, parse_params, register_termination_term};
use crate::utils::geometry::{cat, gravity_z, unit_root};
use burn::tensor::{Bool, Tensor, TensorData};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// Registry function ID for non-finite state (`qpos`/`qvel` NaN or Inf) failure.
pub const FUNC_NON_FINITE_STATE: &str = "lab::non_finite_state";
/// Registry function ID for maximum episode step timeout truncation.
pub const FUNC_TIME_OUT: &str = "lab::time_out";
/// Registry function ID for root height dropping below threshold.
pub const FUNC_BASE_HEIGHT_BELOW: &str = "lab::base_height_below";
/// Registry function ID for base tilt exceeding upright cosine drop threshold.
pub const FUNC_BASE_TILT_EXCEEDS: &str = "lab::base_tilt_exceeds";
/// Registry function ID for upper-body torso tilt exceeding upright cosine drop threshold.
pub const FUNC_TORSO_TILT_EXCEEDS: &str = "lab::torso_tilt_exceeds";
/// Registry function ID for upper-body / torso collision floor clearance violation.
pub const FUNC_TORSO_CLEARANCE: &str = "lab::torso_clearance";
/// Registry function ID for illegal contact sensor force threshold violation.
pub const FUNC_ILLEGAL_CONTACT: &str = "lab::illegal_contact";

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct EmptyParams {}

/// Parameters for `"lab::time_out"`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TimeOutParams {
    /// Optional explicit step cap; `None` defaults to `view.max_episode_steps`.
    #[serde(default)]
    pub max_steps: Option<u32>,
}

/// Parameters for `"lab::base_height_below"`.
///
/// Specify either an absolute height threshold `min_z` (meters above local ground) or a
/// robot-agnostic `min_height_ratio` multiplied by `model.nominal_standing_z()`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BaseHeightBelowParams {
    #[serde(default)]
    pub min_z: Option<f64>,
    #[serde(default)]
    pub min_height_ratio: Option<f64>,
}

impl BaseHeightBelowParams {
    fn validate(&self) -> Result<()> {
        match (self.min_z, self.min_height_ratio) {
            (Some(min_z), None) => {
                if !min_z.is_finite() || min_z <= 0.0 {
                    return Err(Error::InvalidConfig {
                        field: "terminations.threshold",
                        reason: format!("min_z must be finite and > 0, got {min_z}"),
                    });
                }
                Ok(())
            }
            (None, Some(ratio)) => {
                if !ratio.is_finite() || ratio <= 0.0 {
                    return Err(Error::InvalidConfig {
                        field: "terminations.threshold",
                        reason: format!("min_height_ratio must be finite and > 0, got {ratio}"),
                    });
                }
                Ok(())
            }
            (Some(_), Some(_)) => Err(Error::InvalidConfig {
                field: "terminations.threshold",
                reason: "specify either `min_z` or `min_height_ratio`, not both".into(),
            }),
            (None, None) => Err(Error::InvalidConfig {
                field: "terminations.threshold",
                reason: "lab::base_height_below requires `min_z` or `min_height_ratio`".into(),
            }),
        }
    }
}

/// Parameters for `"lab::base_tilt_exceeds"`.
///
/// Triggers when `1.0 - up_z > max_cos_drop` (equivalently `up_z < 1.0 - max_cos_drop`),
/// where `up_z = -gravity_z` is the cosine of the root tilt angle from vertical.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BaseTiltExceedsParams {
    #[serde(alias = "max_cos_tilt")]
    pub max_cos_drop: f64,
}

/// Parameters for `"lab::torso_clearance"`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TorsoClearanceTermParams {
    pub min_clearance: f64,
}

/// Parameters for `"lab::illegal_contact"`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct IllegalContactParams {
    pub force_threshold: f32,
    #[serde(default)]
    pub sensor: Option<String>,
}

// ---------------------------------------------------------------------------
// Standalone evaluation functions
// ---------------------------------------------------------------------------

/// Returns `true` for any world whose `qpos` or `qvel` contains NaN or Inf.
pub fn eval_non_finite_state(view: &EnvView<'_>) -> Result<Tensor<1, Bool>> {
    let finite = cat(vec![view.next.qpos.clone(), view.next.qvel.clone()])
        .is_finite()
        .all_dim(1)
        .squeeze_dim::<1>(1);
    Ok(finite.bool_not())
}

// ---------------------------------------------------------------------------
// Declarative config builders
// ---------------------------------------------------------------------------

/// Builds a [`TerminationTermCfg`] (`Failure`) for `"lab::non_finite_state"`.
#[must_use]
pub fn non_finite_state(name: impl Into<String>) -> TerminationTermCfg {
    TerminationTermCfg::new(
        name,
        TerminationKind::Failure,
        FUNC_NON_FINITE_STATE,
        serde_json::json!({}),
    )
}

/// Builds a [`TerminationTermCfg`] (`TimeOut`) for `"lab::time_out"`.
#[must_use]
pub fn time_out(name: impl Into<String>, max_steps: Option<u32>) -> TerminationTermCfg {
    TerminationTermCfg::new(
        name,
        TerminationKind::TimeOut,
        FUNC_TIME_OUT,
        serde_json::json!({ "max_steps": max_steps }),
    )
}

/// Builds a [`TerminationTermCfg`] (`Failure`) for `"lab::base_height_below"` with an absolute
/// height threshold `min_z` (meters above local ground).
#[must_use]
pub fn base_height_below(name: impl Into<String>, min_z: f64) -> TerminationTermCfg {
    TerminationTermCfg::new(
        name,
        TerminationKind::Failure,
        FUNC_BASE_HEIGHT_BELOW,
        serde_json::json!({ "min_z": min_z }),
    )
}

/// Builds a [`TerminationTermCfg`] (`Failure`) for `"lab::base_height_below"` scaled by
/// `min_height_ratio * model.nominal_standing_z()`.
#[must_use]
pub fn base_height_below_ratio(
    name: impl Into<String>,
    min_height_ratio: f64,
) -> TerminationTermCfg {
    TerminationTermCfg::new(
        name,
        TerminationKind::Failure,
        FUNC_BASE_HEIGHT_BELOW,
        serde_json::json!({ "min_height_ratio": min_height_ratio }),
    )
}

/// Builds a [`TerminationTermCfg`] (`Failure`) for `"lab::base_tilt_exceeds"`.
///
/// Triggers when `1.0 - up_z > max_cos_drop` (e.g., `0.6` ≈ 66° tilt).
#[must_use]
pub fn base_tilt_exceeds(name: impl Into<String>, max_cos_drop: f64) -> TerminationTermCfg {
    TerminationTermCfg::new(
        name,
        TerminationKind::Failure,
        FUNC_BASE_TILT_EXCEEDS,
        serde_json::json!({ "max_cos_drop": max_cos_drop }),
    )
}

/// Builds a [`TerminationTermCfg`] (`Failure`) for `"lab::torso_tilt_exceeds"`.
///
/// Triggers when `1.0 - torso_up_z > max_cos_drop` (e.g., `0.35` ≈ 49.5° torso tilt).
#[must_use]
pub fn torso_tilt_exceeds(name: impl Into<String>, max_cos_drop: f64) -> TerminationTermCfg {
    TerminationTermCfg::new(
        name,
        TerminationKind::Failure,
        FUNC_TORSO_TILT_EXCEEDS,
        serde_json::json!({ "max_cos_drop": max_cos_drop }),
    )
}

/// Builds a [`TerminationTermCfg`] (`Failure`) for `"lab::torso_clearance"`.
#[must_use]
pub fn torso_clearance(name: impl Into<String>, min_clearance: f64) -> TerminationTermCfg {
    TerminationTermCfg::new(
        name,
        TerminationKind::Failure,
        FUNC_TORSO_CLEARANCE,
        serde_json::json!({ "min_clearance": min_clearance }),
    )
}

/// Builds a [`TerminationTermCfg`] (`Failure`) for `"lab::illegal_contact"`.
#[must_use]
pub fn illegal_contact(
    name: impl Into<String>,
    force_threshold: f32,
    sensor: Option<String>,
) -> TerminationTermCfg {
    TerminationTermCfg::new(
        name,
        TerminationKind::Failure,
        FUNC_ILLEGAL_CONTACT,
        serde_json::json!({ "force_threshold": force_threshold, "sensor": sensor }),
    )
}

// ---------------------------------------------------------------------------
// Registration
// ---------------------------------------------------------------------------

pub(crate) fn register_terms() {
    register_termination_term(
        FUNC_NON_FINITE_STATE,
        TerminationFactory {
            validate: |raw| {
                let _: EmptyParams = parse_params(FUNC_NON_FINITE_STATE, raw)?;
                Ok(())
            },
            compile: Arc::new(|_ctx, _raw| Ok(Arc::new(eval_non_finite_state))),
            needs_kinematics: false,
        },
    );

    register_termination_term(
        FUNC_TIME_OUT,
        TerminationFactory {
            validate: |raw| {
                let p: TimeOutParams = parse_params(FUNC_TIME_OUT, raw)?;
                if matches!(p.max_steps, Some(0)) {
                    return Err(Error::InvalidConfig {
                        field: "terminations.max_steps",
                        reason: "max_steps must be >= 1".into(),
                    });
                }
                Ok(())
            },
            compile: Arc::new(|_ctx, raw| {
                let p: TimeOutParams = parse_params(FUNC_TIME_OUT, raw)?;
                let explicit = p.max_steps;
                Ok(Arc::new(move |view| {
                    let limit = explicit.unwrap_or(view.max_episode_steps);
                    if let Ok(limit_i32) = i32::try_from(limit) {
                        Ok(view
                            .next
                            .steps
                            .clone()
                            .greater_equal_elem(i64::from(limit_i32)))
                    } else {
                        Ok(Tensor::<1>::zeros([view.num_envs()], view.device).greater_elem(0.0))
                    }
                }))
            }),
            needs_kinematics: false,
        },
    );

    register_termination_term(
        FUNC_BASE_HEIGHT_BELOW,
        TerminationFactory {
            validate: |raw| {
                let p: BaseHeightBelowParams = parse_params(FUNC_BASE_HEIGHT_BELOW, raw)?;
                p.validate()
            },
            compile: Arc::new(|ctx, raw| {
                let p: BaseHeightBelowParams = parse_params(FUNC_BASE_HEIGHT_BELOW, raw)?;
                p.validate()?;
                let threshold = match (p.min_z, p.min_height_ratio) {
                    (Some(min_z), None) => min_z,
                    (None, Some(ratio)) => ratio * ctx.model.nominal_standing_z(),
                    _ => {
                        return Err(Error::InvalidConfig {
                            field: "terminations.threshold",
                            reason: "invalid lab::base_height_below parameters".into(),
                        });
                    }
                };
                Ok(Arc::new(move |view| {
                    Ok(relative_root_z(view).lower_elem(threshold))
                }))
            }),
            needs_kinematics: false,
        },
    );

    register_termination_term(
        FUNC_BASE_TILT_EXCEEDS,
        TerminationFactory {
            validate: |raw| {
                let p: BaseTiltExceedsParams = parse_params(FUNC_BASE_TILT_EXCEEDS, raw)?;
                if !p.max_cos_drop.is_finite() || p.max_cos_drop <= 0.0 {
                    return Err(Error::InvalidConfig {
                        field: "terminations.threshold",
                        reason: format!(
                            "max_cos_drop must be finite and > 0, got {}",
                            p.max_cos_drop
                        ),
                    });
                }
                Ok(())
            },
            compile: Arc::new(|_ctx, raw| {
                let p: BaseTiltExceedsParams = parse_params(FUNC_BASE_TILT_EXCEEDS, raw)?;
                let min_up_z = 1.0 - p.max_cos_drop;
                Ok(Arc::new(move |view| {
                    let up_z = -gravity_z(&unit_root(&view.next.qpos)).squeeze_dim::<1>(1);
                    Ok(up_z.lower_elem(min_up_z))
                }))
            }),
            needs_kinematics: false,
        },
    );

    register_termination_term(
        FUNC_TORSO_TILT_EXCEEDS,
        TerminationFactory {
            validate: |raw| {
                let p: BaseTiltExceedsParams = parse_params(FUNC_TORSO_TILT_EXCEEDS, raw)?;
                if !p.max_cos_drop.is_finite() || p.max_cos_drop <= 0.0 {
                    return Err(Error::InvalidConfig {
                        field: "terminations.threshold",
                        reason: format!(
                            "max_cos_drop must be finite and > 0, got {}",
                            p.max_cos_drop
                        ),
                    });
                }
                Ok(())
            },
            compile: Arc::new(|_ctx, raw| {
                let p: BaseTiltExceedsParams = parse_params(FUNC_TORSO_TILT_EXCEEDS, raw)?;
                let min_up_z = 1.0 - p.max_cos_drop;
                Ok(Arc::new(move |view| {
                    let (_, q_torso) = view.torso_pose()?;
                    let up_z = -gravity_z(&q_torso).squeeze_dim::<1>(1);
                    Ok(up_z.lower_elem(min_up_z))
                }))
            }),
            needs_kinematics: true,
        },
    );

    register_termination_term(
        FUNC_TORSO_CLEARANCE,
        TerminationFactory {
            validate: |raw| {
                let p: TorsoClearanceTermParams = parse_params(FUNC_TORSO_CLEARANCE, raw)?;
                if !p.min_clearance.is_finite() || p.min_clearance < 0.0 {
                    return Err(Error::InvalidConfig {
                        field: "terminations.torso_clearance",
                        reason: format!(
                            "min_clearance must be finite and >= 0, got {}",
                            p.min_clearance
                        ),
                    });
                }
                Ok(())
            },
            compile: Arc::new(|_ctx, raw| {
                let p: TorsoClearanceTermParams = parse_params(FUNC_TORSO_CLEARANCE, raw)?;
                let min_clearance = p.min_clearance;
                Ok(Arc::new(move |view| match view.torso_clearance() {
                    Some(clear) => Ok(clear.lower_elem(min_clearance)),
                    None => Ok(Tensor::<1, Bool>::from_data(
                        TensorData::new(vec![false; view.num_envs()], [view.num_envs()]),
                        view.device,
                    )),
                }))
            }),
            needs_kinematics: false,
        },
    );

    register_termination_term(
        FUNC_ILLEGAL_CONTACT,
        TerminationFactory {
            validate: |raw| {
                let p: IllegalContactParams = parse_params(FUNC_ILLEGAL_CONTACT, raw)?;
                if !p.force_threshold.is_finite() || p.force_threshold <= 0.0 {
                    return Err(Error::InvalidConfig {
                        field: "terminations.threshold",
                        reason: format!(
                            "force_threshold must be finite and > 0, got {}",
                            p.force_threshold
                        ),
                    });
                }
                validate_opt_sensor_name(
                    "terminations.illegal_contact.sensor",
                    p.sensor.as_deref(),
                    FUNC_ILLEGAL_CONTACT,
                )
            },
            compile: Arc::new(|ctx, raw| {
                let p: IllegalContactParams = parse_params(FUNC_ILLEGAL_CONTACT, raw)?;
                validate_contact_sensor(ctx.sensors, p.sensor.as_deref(), Some("contact_illegal"))?;
                let force_threshold = f64::from(p.force_threshold);
                let sensor = p.sensor;
                Ok(Arc::new(move |view| {
                    match resolve_contact_reading(
                        view.sensors,
                        sensor.as_deref(),
                        Some("contact_illegal"),
                    ) {
                        Some(contact) => Ok(contact
                            .forces
                            .clone()
                            .greater_elem(force_threshold)
                            .any_dim(1)
                            .squeeze_dim::<1>(1)),
                        None => Ok(Tensor::<1, Bool>::from_data(
                            TensorData::new(vec![false; view.num_envs()], [view.num_envs()]),
                            view.device,
                        )),
                    }
                }))
            }),
            needs_kinematics: false,
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assets::model::Model;
    use crate::envs::env_state::EnvState;
    use crate::envs::vec_env::Mode;
    use crate::managers::action_cfg::ActionManagerCfg;
    use crate::managers::action_manager::ActionManager;
    use crate::managers::command_manager::CommandManager;
    use crate::managers::term_registry::{CompileContext, TermRegistry};
    use crate::managers::termination_manager::{CompiledTerminationTerm, TerminationManager};
    use crate::sensors::{SensorManager, SensorManagerCfg};
    use crate::utils::geometry::Kinematics;
    use burn::tensor::Device;
    use std::collections::BTreeMap;
    use surprise_kernel::random::Key;

    #[test]
    fn builtin_terminations_evaluate_height_tilt_nonfinite_and_timeout() -> Result<()> {
        let d = Device::flex();
        let model = Model::new()?;
        let actions = ActionManager::compile(&ActionManagerCfg::model_default(), &model, &d)?;
        let sensors = SensorManager::compile(&SensorManagerCfg::default(), &model, None, 0.02, &d)?;
        let commands = CommandManager::new();
        let extras = BTreeMap::new();
        let ctx = CompileContext {
            model: &model,
            device: &d,
            active_entity_name: "robot",
            actions: &actions,
            sensors: &sensors,
            terrain: None,
            commands: &commands,
            dt: 0.02,
            extras: &extras,
        };

        let specs = vec![
            base_height_below("low_z", 0.50),
            base_tilt_exceeds("tilt", 0.60),
            non_finite_state("non_finite"),
            time_out("timeout", Some(10)),
        ];
        let mut compiled = Vec::with_capacity(specs.len());
        for entry in &specs {
            let (func, _) =
                TermRegistry::compile_termination_term(&ctx, &entry.func, &entry.params)?;
            compiled.push(CompiledTerminationTerm {
                name: entry.name.clone(),
                kind: entry.kind,
                func,
            });
        }
        let mgr = TerminationManager::new(compiled)?;

        let nq = model.qpos();
        let mut qpos = vec![0.0f32; 3 * nq];
        // world 0: healthy upright, step 5
        qpos[2] = 0.78;
        qpos[3] = 1.0;
        // world 1: fallen height 0.20, step 5
        qpos[nq + 2] = 0.20;
        qpos[nq + 3] = 1.0;
        // world 2: healthy upright, step 10 (timeout)
        qpos[2 * nq + 2] = 0.78;
        qpos[2 * nq + 3] = 1.0;

        let state = EnvState {
            qpos: Tensor::from_data(TensorData::new(qpos, [3, nq]), &d),
            qvel: Tensor::zeros([3, model.qvel()], &d),
            warm: Tensor::zeros([3, model.qvel()], &d),
            previous: Tensor::zeros([3, actions.action_dim()], &d),
            prev_previous: Tensor::zeros([3, actions.action_dim()], &d),
            friction: Tensor::ones([3], &d),
            com: Tensor::zeros([3, 3], &d),
            bias: Tensor::zeros([3, model.joints()], &d),
            terrain_tiles: vec![0; 3],
            steps: Tensor::from_data(TensorData::new(vec![5i32, 5, 10], [3]), &d),
        };
        let act = Tensor::zeros([3, actions.action_dim()], &d);
        let ctrl = Tensor::zeros([3, actions.num_actuators()], &d);
        let kin = Kinematics::new(&model, &d)?;
        let view = EnvView::new(
            &model,
            &d,
            Mode::Eval,
            0.02,
            10,
            &state,
            &state,
            &act,
            &ctrl,
            &actions,
            &commands,
            None,
            None,
            Key::seed(1),
            &[],
            None,
            None,
            &kin,
        );
        let (terminated, truncated) = mgr.compute(&view)?;
        assert_eq!(
            terminated.try_into_data()?.try_into_vec_as::<bool>()?,
            vec![false, true, false]
        );
        assert_eq!(
            truncated.try_into_data()?.try_into_vec_as::<bool>()?,
            vec![false, false, true]
        );

        let (inf_fn, _) = TermRegistry::compile_termination_term(
            &ctx,
            FUNC_TIME_OUT,
            &serde_json::json!({ "max_steps": u32::MAX }),
        )?;
        assert_eq!(
            inf_fn(&view)?.try_into_data()?.try_into_vec_as::<bool>()?,
            vec![false, false, false]
        );
        Ok(())
    }
}
