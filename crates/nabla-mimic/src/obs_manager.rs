//! Composable, differentiable observation manager (`ObsManager`) driven by
//! `nabla_env::ObsGroupCfg`.
//!
//! Each configured [`ObsTerm`] is compiled once against a robot [`Model`] into
//! precomputed joint selection masks and exact feature widths so rollout and
//! BPTT backward passes pay zero per-step metadata or dispatch overhead.

use crate::geometry::{cat, conjugate, gravity, part, rotate, unit_root, yaw};
use crate::{Error, Mode, Model, Result};
use burn::tensor::{Device, Int, Tensor, TensorData};
use nabla_env::{JointMask, ObsGroupCfg, ObsGroupSpec, ObsTerm};
use nabla_random::{Key, Keys};

/// Batched environment signals consumed by [`ObsManager::eval_frame`].
pub struct ObsContext<'a> {
    pub qpos: &'a Tensor<2>,
    pub qvel: &'a Tensor<2>,
    pub previous: &'a Tensor<2>,
    pub commands: &'a Tensor<2>,
    pub friction: &'a Tensor<1>,
    pub com: &'a Tensor<2>,
    pub bias: &'a Tensor<2>,
}

#[derive(Clone)]
pub(crate) enum JointSelection {
    All(usize),
    Subset {
        indices: Box<Tensor<1, Int>>,
        count: usize,
    },
    Empty,
}

impl JointSelection {
    pub(crate) fn compile(mask: JointMask, model: &Model, device: &Device) -> Result<Self> {
        let nj = model.joints();
        let selected: Vec<i32> = match mask {
            JointMask::All => return Ok(Self::All(nj)),
            JointMask::PositionOnly => model
                .velocity_joints
                .iter()
                .enumerate()
                .filter_map(|(i, &is_vel)| (!is_vel).then_some(i))
                .map(|i| i32::try_from(i).map_err(Error::from))
                .collect::<Result<_>>()?,
            JointMask::VelocityOnly => model
                .velocity_joints
                .iter()
                .enumerate()
                .filter_map(|(i, &is_vel)| is_vel.then_some(i))
                .map(|i| i32::try_from(i).map_err(Error::from))
                .collect::<Result<_>>()?,
            JointMask::ActuatedAll => model
                .actuated_joint_indices
                .iter()
                .copied()
                .map(|i| i32::try_from(i).map_err(Error::from))
                .collect::<Result<_>>()?,
            JointMask::ActuatedPositionOnly => model
                .actuated_joint_indices
                .iter()
                .copied()
                .filter(|&i| !model.velocity_joints[i])
                .map(|i| i32::try_from(i).map_err(Error::from))
                .collect::<Result<_>>()?,
            _ => {
                return Err(Error::Invalid(format!(
                    "unsupported JointMask variant: {mask:?}"
                )));
            }
        };
        if selected.is_empty() {
            Ok(Self::Empty)
        } else if selected.len() == nj {
            Ok(Self::All(nj))
        } else {
            let count = selected.len();
            let indices = Box::new(Tensor::from_data(
                TensorData::new(selected, [count]),
                device,
            ));
            Ok(Self::Subset { indices, count })
        }
    }

    #[must_use]
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::All(n) => *n,
            Self::Subset { count, .. } => *count,
            Self::Empty => 0,
        }
    }

    pub(crate) fn apply(&self, values: &Tensor<2>) -> Option<Tensor<2>> {
        match self {
            Self::All(_) => Some(values.clone()),
            Self::Subset { indices, .. } => Some(values.clone().select(1, (**indices).clone())),
            Self::Empty => None,
        }
    }
}

#[derive(Clone)]
enum CompiledKind {
    ProjectedGravity,
    BaseAngVel { scale: f64 },
    BaseLinVel { scale: f64 },
    JointPosRel { sel: JointSelection },
    JointPosSinCos { sel: JointSelection },
    JointVel { scale: f64, sel: JointSelection },
    LastAction,
    VelocityCommand2D,
    RootHeight,
    DomainContext,
}

#[derive(Clone)]
struct CompiledTerm {
    kind: CompiledKind,
    dim: usize,
    noise: f64,
}

/// Compiled, differentiable observation group evaluator.
#[derive(Clone)]
pub struct ObsManager {
    name: String,
    history_len: usize,
    enable_corruption: bool,
    joints: usize,
    offset: Tensor<2>,
    terms: Vec<CompiledTerm>,
    frame_dim: usize,
}

impl ObsManager {
    /// Compiles an [`ObsGroupCfg`] against a robot [`Model`] on `device`.
    pub fn compile(
        group: &ObsGroupCfg,
        model: &Model,
        global_corruption: bool,
        device: &Device,
    ) -> Result<Self> {
        if group.history_len == 0 {
            return Err(Error::Invalid(format!(
                "observation group `{}` history_len must be >= 1",
                group.name
            )));
        }
        let joints = model.joints();
        let num_actions = model.num_actions();
        let offset = Tensor::from_data(
            TensorData::new(
                model.offset.iter().map(|&v| v as f32).collect(),
                [1, joints],
            ),
            device,
        );
        let mut terms = Vec::with_capacity(group.terms.len());
        let mut frame_dim = 0usize;
        for entry in &group.terms {
            let (kind, dim) = match entry.term {
                ObsTerm::ProjectedGravity => (CompiledKind::ProjectedGravity, 3),
                ObsTerm::BaseAngVel { scale } => (
                    CompiledKind::BaseAngVel {
                        scale: f64::from(scale),
                    },
                    3,
                ),
                ObsTerm::BaseLinVel { scale } => (
                    CompiledKind::BaseLinVel {
                        scale: f64::from(scale),
                    },
                    3,
                ),
                ObsTerm::JointPosRel { mask } => {
                    let sel = JointSelection::compile(mask, model, device)?;
                    let d = sel.len();
                    (CompiledKind::JointPosRel { sel }, d)
                }
                ObsTerm::JointPosSinCos { mask } => {
                    let sel = JointSelection::compile(mask, model, device)?;
                    let d = sel.len() * 2;
                    (CompiledKind::JointPosSinCos { sel }, d)
                }
                ObsTerm::JointVel { scale, mask } => {
                    let sel = JointSelection::compile(mask, model, device)?;
                    let d = sel.len();
                    (
                        CompiledKind::JointVel {
                            scale: f64::from(scale),
                            sel,
                        },
                        d,
                    )
                }
                ObsTerm::LastAction => (CompiledKind::LastAction, num_actions),
                ObsTerm::VelocityCommand2D => (CompiledKind::VelocityCommand2D, 3),
                ObsTerm::RootHeight => (CompiledKind::RootHeight, 1),
                ObsTerm::DomainContext => (CompiledKind::DomainContext, 4 + joints),
                other => {
                    return Err(Error::Invalid(format!(
                        "unsupported ObsTerm `{}`: {other:?}",
                        entry.name
                    )));
                }
            };
            frame_dim += dim;
            terms.push(CompiledTerm {
                kind,
                dim,
                noise: f64::from(entry.noise),
            });
        }
        if frame_dim == 0 {
            return Err(Error::Invalid(format!(
                "observation group `{}` resolved to 0 features for robot `{}`",
                group.name, model.id
            )));
        }
        Ok(Self {
            name: group.name.clone(),
            history_len: group.history_len,
            enable_corruption: global_corruption && group.enable_corruption,
            joints,
            offset,
            terms,
            frame_dim,
        })
    }

    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    #[must_use]
    pub fn frame_dim(&self) -> usize {
        self.frame_dim
    }

    #[must_use]
    pub fn history_len(&self) -> usize {
        self.history_len
    }

    #[must_use]
    pub fn total_dim(&self) -> usize {
        self.frame_dim * self.history_len
    }

    #[must_use]
    pub fn spec(&self) -> ObsGroupSpec {
        ObsGroupSpec {
            name: self.name.clone(),
            dim: self.total_dim(),
            history_len: self.history_len,
        }
    }

    /// Evaluates one frame `[N, frame_dim]` (fully differentiable w.r.t. inputs).
    pub fn eval_frame(
        &self,
        ctx: &ObsContext<'_>,
        mode: Mode,
        key: Option<Key>,
    ) -> Result<Tensor<2>> {
        let [n, _] = ctx.qpos.dims();
        let d = ctx.qpos.device();
        let add_noise = mode == Mode::Train && self.enable_corruption;
        let split_keys = if add_noise {
            key.map(|k| Keys::root(k, &d).split(n)).transpose()?
        } else {
            None
        };
        let q_root = unit_root(ctx.qpos);
        let mut parts = Vec::with_capacity(self.terms.len());
        for (idx, term) in self.terms.iter().enumerate() {
            if term.dim == 0 {
                continue;
            }
            let block = match &term.kind {
                CompiledKind::ProjectedGravity => gravity(&q_root),
                CompiledKind::BaseAngVel { scale } => part(ctx.qvel, 3, 3) * *scale,
                CompiledKind::BaseLinVel { scale } => {
                    rotate(&conjugate(&yaw(&q_root)), &part(ctx.qvel, 0, 3)) * *scale
                }
                CompiledKind::JointPosRel { sel } => {
                    let rel =
                        part(ctx.qpos, 7, self.joints) - self.offset.clone() + ctx.bias.clone();
                    let Some(selected) = sel.apply(&rel) else {
                        continue;
                    };
                    selected
                }
                CompiledKind::JointPosSinCos { sel } => {
                    let q = part(ctx.qpos, 7, self.joints) + ctx.bias.clone();
                    let Some(selected) = sel.apply(&q) else {
                        continue;
                    };
                    cat(vec![selected.clone().sin(), selected.cos()])
                }
                CompiledKind::JointVel { scale, sel } => {
                    let qd = part(ctx.qvel, 6, self.joints) * *scale;
                    let Some(selected) = sel.apply(&qd) else {
                        continue;
                    };
                    selected
                }
                CompiledKind::LastAction => ctx.previous.clone(),
                CompiledKind::VelocityCommand2D => ctx.commands.clone(),
                CompiledKind::RootHeight => part(ctx.qpos, 2, 1),
                CompiledKind::DomainContext => {
                    let fric = ((ctx.friction.clone() - 0.75) / 0.25).unsqueeze_dim::<2>(1);
                    cat(vec![fric, ctx.com.clone() * 20.0, ctx.bias.clone() * 100.0])
                }
            };
            let block = if let Some(keys) = &split_keys
                && term.noise > 0.0
            {
                let eps =
                    (keys.child(u32::try_from(idx)?)?.uniform(term.dim)? * 2.0 - 1.0) * term.noise;
                block + eps
            } else {
                block
            };
            parts.push(block);
        }
        Ok(cat(parts))
    }
}
