//! Unified physics engine dispatch supporting both the generic multi-robot
//! [`ForestEngine`] and the legacy G1-only [`Engine`].

use crate::{Error, Result};
use burn::tensor::Tensor;
use nabla_engine::{Domain, Engine, Kinematics, State as Physics, Tape};
#[cfg(target_os = "macos")]
use nabla_engine::{ForestEngine, ForestTape};
use nabla_po::RobotMetadata;
use std::sync::Arc;

/// Selects which Metal physics backend runs training and evaluation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EngineKind {
    /// Generic multi-robot differentiable engine (`ForestEngine`).
    #[default]
    Forest,
    /// Legacy hardcoded Unitree G1 engine (`Engine`).
    Legacy,
}

impl EngineKind {
    pub fn parse(value: &str) -> std::result::Result<Self, String> {
        match value {
            "forest" => Ok(Self::Forest),
            "legacy" => Ok(Self::Legacy),
            other => Err(format!(
                "invalid --engine {other:?}: expected \"forest\" or \"legacy\""
            )),
        }
    }
}

/// Device-resident reverse-mode tape for either engine backend.
pub enum SimTape {
    Legacy(Tape),
    #[cfg(target_os = "macos")]
    Forest(ForestTape),
}

/// Differentiable Metal physics engine used by rollouts, training, and evaluation.
#[derive(Clone)]
pub enum SimEngine {
    Legacy(Arc<Engine>),
    #[cfg(target_os = "macos")]
    Forest(Arc<ForestEngine>),
}

impl SimEngine {
    pub fn step(
        &self,
        state: &Physics,
        ctrl: &Tensor<2>,
        domain: &Domain,
    ) -> Result<(Physics, SimTape)> {
        match self {
            Self::Legacy(e) => {
                let (next, tape) = e.step(state, ctrl, domain)?;
                Ok((next, SimTape::Legacy(tape)))
            }
            #[cfg(target_os = "macos")]
            Self::Forest(e) => {
                let (next, tape) = e.step(state, ctrl, domain)?;
                Ok((next, SimTape::Forest(tape)))
            }
        }
    }

    pub fn forward(&self, state: &Physics, ctrl: &Tensor<2>, domain: &Domain) -> Result<Physics> {
        match self {
            Self::Legacy(e) => Ok(e.forward(state, ctrl, domain)?),
            #[cfg(target_os = "macos")]
            Self::Forest(e) => Ok(e.forward(state, ctrl, domain)?),
        }
    }

    pub fn vjp(
        &self,
        tape: &SimTape,
        domain: &Domain,
        dq_out: &Tensor<2>,
        dv_out: &Tensor<2>,
    ) -> Result<(Tensor<2>, Tensor<2>, Tensor<2>)> {
        match (self, tape) {
            (Self::Legacy(e), SimTape::Legacy(t)) => Ok(e.vjp(t, domain, dq_out, dv_out)?),
            #[cfg(target_os = "macos")]
            (Self::Forest(e), SimTape::Forest(t)) => Ok(e.vjp(t, domain, dq_out, dv_out)?),
            #[cfg(target_os = "macos")]
            _ => Err(Error::Invalid(
                "mismatched simulator engine and reverse-mode tape".into(),
            )),
        }
    }

    pub fn kinematics(&self, state: &Physics, domain: &Domain) -> Result<Kinematics> {
        match self {
            Self::Legacy(e) => Ok(e.kinematics(state, domain)?),
            #[cfg(target_os = "macos")]
            Self::Forest(e) => Ok(e.kinematics(state, domain)?),
        }
    }

    pub fn kinematics_vjp(
        &self,
        state: &Physics,
        domain: &Domain,
        grad: &Kinematics,
    ) -> Result<(Tensor<2>, Tensor<2>)> {
        match self {
            Self::Legacy(e) => Ok(e.kinematics_vjp(state, domain, grad)?),
            #[cfg(target_os = "macos")]
            Self::Forest(e) => Ok(e.kinematics_vjp(state, domain, grad)?),
        }
    }

    pub fn backend_label(&self) -> String {
        match self {
            Self::Legacy(_) => "NablaEngine G1 CubeCL Metal (legacy)".into(),
            #[cfg(target_os = "macos")]
            Self::Forest(e) => format!("NablaEngine Forest CubeCL Metal ({})", e.robot_id()),
        }
    }

    pub fn robot_metadata(&self) -> RobotMetadata {
        match self {
            Self::Legacy(_) => RobotMetadata {
                robot_id: "g1".into(),
                model_hash: "legacy_g1".into(),
                layout_hash: "legacy_g1".into(),
                substeps: 4,
            },
            #[cfg(target_os = "macos")]
            Self::Forest(e) => RobotMetadata {
                robot_id: e.robot_id().to_owned(),
                model_hash: e.model_hash().to_owned(),
                layout_hash: e.layout_hash().to_owned(),
                substeps: e.substeps(),
            },
        }
    }
}
