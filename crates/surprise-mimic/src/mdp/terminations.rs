//! Motion-tracking termination MDP terms (`"mimic::height_error"`, `"mimic::tilt_error"`,
//! `"mimic::clip_end"`).
//!
//! Non-finite state (`"lab::non_finite_state"`), episode timeout (`"lab::time_out"`),
//! and torso floor clearance (`"lab::torso_clearance"`) are reused directly from
//! `surprise_lab::envs::mdp::terminations` without duplication.

use crate::mdp::commands::MotionCommand;
use burn::tensor::{Bool, Tensor, TensorData};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use surprise_lab::envs::{EnvView, TerminationKind, TerminationTermCfg};
use surprise_lab::managers::{
    CompileContext, TerminationFactory, parse_params, register_termination_term,
};
use surprise_lab::{Error as LabError, Result as LabResult};

/// Registry function ID for reference root height error termination (`|z - z_ref| > threshold`).
pub const FUNC_HEIGHT_ERROR: &str = "mimic::height_error";
/// Registry function ID for reference root tilt error termination (`|g_z - g_ref_z| > threshold`).
pub const FUNC_TILT_ERROR: &str = "mimic::tilt_error";
/// Registry function ID for reaching the end of the active reference motion clip (`TimeOut`).
pub const FUNC_CLIP_END: &str = "mimic::clip_end";

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct EmptyParams {}

/// Threshold parameter (`threshold > 0`) for `"mimic::height_error"` and `"mimic::tilt_error"`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ThresholdParams {
    pub threshold: f64,
}

fn validate_threshold(func: &str, raw: &serde_json::Value) -> LabResult<()> {
    let p: ThresholdParams = parse_params(func, raw)?;
    if !p.threshold.is_finite() || p.threshold <= 0.0 {
        return Err(LabError::InvalidConfig {
            field: "terminations.threshold",
            reason: format!(
                "threshold must be finite and > 0 for `{func}` (got {})",
                p.threshold
            ),
        });
    }
    Ok(())
}

fn ensure_motion_cmd(ctx: &CompileContext<'_>, func: &str) -> LabResult<()> {
    if ctx.commands.first_of_type::<MotionCommand>().is_none() {
        return Err(LabError::InvalidConfig {
            field: "commands",
            reason: format!("termination `{func}` requires a MotionCommand term"),
        });
    }
    Ok(())
}

fn resolve_motion_cmd<'a>(view: &'a EnvView<'_>, func: &str) -> LabResult<&'a MotionCommand> {
    view.first_command::<MotionCommand>()
        .ok_or_else(|| LabError::InvalidConfig {
            field: "commands",
            reason: format!("termination `{func}` requires a MotionCommand term"),
        })
}

/// Builds a [`TerminationTermCfg`] (`Failure`) for `"mimic::height_error"`.
#[must_use]
pub fn height_error(name: impl Into<String>, threshold: f64) -> TerminationTermCfg {
    TerminationTermCfg::new(
        name,
        TerminationKind::Failure,
        FUNC_HEIGHT_ERROR,
        serde_json::json!({ "threshold": threshold }),
    )
}

/// Builds a [`TerminationTermCfg`] (`Failure`) for `"mimic::tilt_error"`.
#[must_use]
pub fn tilt_error(name: impl Into<String>, threshold: f64) -> TerminationTermCfg {
    TerminationTermCfg::new(
        name,
        TerminationKind::Failure,
        FUNC_TILT_ERROR,
        serde_json::json!({ "threshold": threshold }),
    )
}

/// Builds a [`TerminationTermCfg`] (`TimeOut`) for `"mimic::clip_end"`.
#[must_use]
pub fn clip_end(name: impl Into<String>) -> TerminationTermCfg {
    TerminationTermCfg::new(
        name,
        TerminationKind::TimeOut,
        FUNC_CLIP_END,
        serde_json::json!({}),
    )
}

pub(crate) fn register_terms() {
    register_termination_term(
        FUNC_HEIGHT_ERROR,
        TerminationFactory {
            validate: |raw| validate_threshold(FUNC_HEIGHT_ERROR, raw),
            compile: Arc::new(|ctx, raw| {
                ensure_motion_cmd(ctx, FUNC_HEIGHT_ERROR)?;
                let p: ThresholdParams = parse_params(FUNC_HEIGHT_ERROR, raw)?;
                let threshold = p.threshold;
                Ok(Arc::new(move |view| {
                    let cmd = resolve_motion_cmd(view, FUNC_HEIGHT_ERROR)?;
                    let (z, _) = cmd.term_errors(view)?;
                    Ok(z.greater_elem(threshold))
                }))
            }),
            needs_kinematics: false,
        },
    );

    register_termination_term(
        FUNC_TILT_ERROR,
        TerminationFactory {
            validate: |raw| validate_threshold(FUNC_TILT_ERROR, raw),
            compile: Arc::new(|ctx, raw| {
                ensure_motion_cmd(ctx, FUNC_TILT_ERROR)?;
                let p: ThresholdParams = parse_params(FUNC_TILT_ERROR, raw)?;
                let threshold = p.threshold;
                Ok(Arc::new(move |view| {
                    let cmd = resolve_motion_cmd(view, FUNC_TILT_ERROR)?;
                    let (_, tilt) = cmd.term_errors(view)?;
                    Ok(tilt.greater_elem(threshold))
                }))
            }),
            needs_kinematics: false,
        },
    );

    register_termination_term(
        FUNC_CLIP_END,
        TerminationFactory {
            validate: |raw| {
                let _: EmptyParams = parse_params(FUNC_CLIP_END, raw)?;
                Ok(())
            },
            compile: Arc::new(|ctx, _raw| {
                ensure_motion_cmd(ctx, FUNC_CLIP_END)?;
                Ok(Arc::new(|view| {
                    let cmd = resolve_motion_cmd(view, FUNC_CLIP_END)?;
                    let target_frames = cmd.target_frames_for_view(view)?;
                    let flags = target_frames
                        .iter()
                        .map(|&f| {
                            let end = cmd
                                .library()
                                .clip_end(f)
                                .map_err(|err| LabError::Backend(Box::new(err)))?;
                            Ok(f >= end)
                        })
                        .collect::<LabResult<Vec<bool>>>()?;
                    Ok(Tensor::<1, Bool>::from_data(
                        TensorData::new(flags, [target_frames.len()]),
                        view.device,
                    ))
                }))
            }),
            needs_kinematics: false,
        },
    );
}
