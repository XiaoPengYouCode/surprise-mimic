//! Composable, formula-free, differentiable observation manager (`ObsManager`) driven by
//! [`crate::envs::manager_based_rl_env_cfg::ObservationManagerCfg`].
//!
//! Compiles arbitrary named observation groups (e.g. `"policy"`, `"critic"`, `"history"`,
//! `"goal"`, `"privileged"`) via [`crate::managers::term_registry::TermRegistry`], preserving full Burn
//! autodiff connectivity and evaluating only requested groups during `obs_vjp`.

use crate::assets::model::Model;
use crate::envs::env_view::EnvView;
use crate::envs::manager_based_rl_env_cfg::{
    JointMask, ObsGroupCfg, ObsTermCfg, ObservationManagerCfg,
};
use crate::envs::vec_env::{Mode, ObsBatch, ObsGroupSpec, ObsGroupsSpec};
use crate::error::{Error, Result};
use crate::managers::term_registry::{CompileContext, ObsFn, ObsVjpDotFn, TermRegistry};
use crate::terrains::{GeneratedTerrain, TerrainGeometry};
use crate::utils::geometry::{cat, part};
use burn::tensor::{Bool, Device, Int, Tensor, TensorData};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use surprise_kernel::random::{Key, Keys};

/// On-device differentiable heightfield sampler (`[N, P]` world `(x, y)` -> `[N, P]` surface Z).
#[derive(Clone)]
pub struct TerrainSampler {
    flat_z: Tensor<1>,
    flat_z_raw: Tensor<1>,
    nrow: usize,
    ncol: usize,
    rx: f64,
    ry: f64,
    inv_dx: f64,
    inv_dy: f64,
}

impl TerrainSampler {
    pub fn from_generated(terrain: &GeneratedTerrain, device: &Device) -> Result<Self> {
        match &terrain.geometry {
            TerrainGeometry::HeightField {
                nrow,
                ncol,
                size,
                pos,
                data,
            } => {
                if *nrow < 2 || *ncol < 2 {
                    return Err(Error::InvalidConfig {
                        field: "terrain.grid",
                        reason: format!(
                            "TerrainSampler requires nrow >= 2 and ncol >= 2, got {}x{}",
                            nrow, ncol
                        ),
                    });
                }
                let expected_len = nrow.saturating_mul(*ncol);
                if data.len() != expected_len {
                    return Err(Error::ShapeMismatch {
                        context: "TerrainSampler::from_generated",
                        expected: format!("len {expected_len} ({nrow}x{ncol})"),
                        actual: format!("len {}", data.len()),
                    });
                }
                let min_z = pos[2];
                let elev_z = size[2];
                let world_z: Vec<f32> = data
                    .iter()
                    .map(|&v| (min_z + f64::from(v) * elev_z) as f32)
                    .collect();
                let rx = size[0].max(1e-12);
                let ry = size[1].max(1e-12);
                let inv_dx = ((*ncol - 1) as f64) / (2.0 * rx);
                let inv_dy = ((*nrow - 1) as f64) / (2.0 * ry);
                let len = world_z.len();
                let flat_z = Tensor::from_data(TensorData::new(world_z, [len]), device);
                let flat_z_raw = flat_z.clone().without_autodiff();
                Ok(Self {
                    flat_z,
                    flat_z_raw,
                    nrow: *nrow,
                    ncol: *ncol,
                    rx,
                    ry,
                    inv_dx,
                    inv_dy,
                })
            }
            TerrainGeometry::Boxes {
                boxes,
                half_extents_xy,
                min_z,
                sampler_resolution,
                ..
            } => {
                let rx = half_extents_xy[0];
                let ry = half_extents_xy[1];
                if !rx.is_finite() || !ry.is_finite() || rx <= 0.0 || ry <= 0.0 {
                    return Err(Error::InvalidConfig {
                        field: "terrain.half_extents_xy",
                        reason: format!(
                            "TerrainSampler requires finite positive half_extents_xy, got {half_extents_xy:?}"
                        ),
                    });
                }
                if !sampler_resolution.is_finite() || *sampler_resolution <= 0.0 {
                    return Err(Error::InvalidConfig {
                        field: "terrain.sampler_resolution",
                        reason: format!(
                            "TerrainSampler requires finite positive sampler_resolution, got {sampler_resolution}"
                        ),
                    });
                }
                let res = sampler_resolution.max(0.01);
                let ncol = ((2.0 * rx / res).round() as usize + 1).max(2);
                let nrow = ((2.0 * ry / res).round() as usize + 1).max(2);
                let inv_dx = ((ncol - 1) as f64) / (2.0 * rx);
                let inv_dy = ((nrow - 1) as f64) / (2.0 * ry);
                let mut world_z = vec![*min_z as f32; nrow * ncol];
                const EPS: f64 = 1e-9;
                for b in boxes {
                    let [x0, y0, _, x1, y1, z_top] = b.to_aabb();
                    let c_lo_f = ((x0 + rx) * inv_dx - EPS).ceil();
                    let c_hi_f = ((x1 + rx) * inv_dx + EPS).floor();
                    let r_lo_f = ((y0 + ry) * inv_dy - EPS).ceil();
                    let r_hi_f = ((y1 + ry) * inv_dy + EPS).floor();
                    if c_hi_f < 0.0 || r_hi_f < 0.0 {
                        continue;
                    }
                    let c_lo = (c_lo_f.max(0.0) as usize).min(ncol);
                    let c_hi = (c_hi_f.max(0.0) as usize).min(ncol - 1);
                    let r_lo = (r_lo_f.max(0.0) as usize).min(nrow);
                    let r_hi = (r_hi_f.max(0.0) as usize).min(nrow - 1);
                    if c_lo > c_hi || r_lo > r_hi {
                        continue;
                    }
                    let z_top_f32 = z_top as f32;
                    for r in r_lo..=r_hi {
                        let row_off = r * ncol;
                        for c in c_lo..=c_hi {
                            let cell = &mut world_z[row_off + c];
                            if z_top_f32 > *cell {
                                *cell = z_top_f32;
                            }
                        }
                    }
                }
                let len = world_z.len();
                let flat_z = Tensor::from_data(TensorData::new(world_z, [len]), device);
                let flat_z_raw = flat_z.clone().without_autodiff();
                Ok(Self {
                    flat_z,
                    flat_z_raw,
                    nrow,
                    ncol,
                    rx,
                    ry,
                    inv_dx,
                    inv_dy,
                })
            }
        }
    }

    fn sample_xy_with_grid(&self, flat_z: &Tensor<1>, x: Tensor<2>, y: Tensor<2>) -> Tensor<2> {
        let [n, p] = x.dims();
        let m = n * p;
        let max_c = (self.ncol.saturating_sub(1)) as f64 - 1e-4;
        let max_r = (self.nrow.saturating_sub(1)) as f64 - 1e-4;
        let fx =
            ((x.reshape([m]).clamp(-self.rx, self.rx) + self.rx) * self.inv_dx).clamp(0.0, max_c);
        let fy =
            ((y.reshape([m]).clamp(-self.ry, self.ry) + self.ry) * self.inv_dy).clamp(0.0, max_r);
        let c = fx
            .clone()
            .int()
            .clamp(0, i64::try_from(self.ncol.saturating_sub(2)).unwrap_or(0));
        let r = fy
            .clone()
            .int()
            .clamp(0, i64::try_from(self.nrow.saturating_sub(2)).unwrap_or(0));
        let u = fx - c.clone().float();
        let v = fy - r.clone().float();
        let ncol_i = i64::try_from(self.ncol).unwrap_or(1);
        let idx00 = r * ncol_i + c;
        let z00 = flat_z.clone().select(0, idx00.clone());
        let z10 = flat_z.clone().select(0, idx00.clone() + 1);
        let z01 = flat_z.clone().select(0, idx00.clone() + ncol_i);
        let z11 = flat_z.clone().select(0, idx00 + (ncol_i + 1));
        let hx0 = z00.clone() + u.clone() * (z10 - z00);
        let hx1 = z01.clone() + u * (z11 - z01);
        (hx0.clone() + v * (hx1 - hx0)).reshape([n, p])
    }

    /// Samples world surface Z at batched `(x, y)` coordinates of shape `[N, P]` on-device.
    pub fn sample_xy(&self, x: Tensor<2>, y: Tensor<2>) -> Tensor<2> {
        self.sample_xy_with_grid(&self.flat_z, x, y)
    }

    /// Non-differentiable fast path sampling world surface Z strictly outside Burn's autodiff
    /// backend (zero autodiff dispatch/tape overhead). Always returns a non-autodiff tensor.
    pub fn sample_xy_raw(&self, x: Tensor<2>, y: Tensor<2>) -> Tensor<2> {
        self.sample_xy_with_grid(&self.flat_z_raw, x.without_autodiff(), y.without_autodiff())
    }

    /// Fast nearest-neighbor non-differentiable terrain height lookup strictly outside Burn's
    /// autodiff backend (1 gather instead of 4-corner bilinear interpolation).
    pub fn sample_xy_nearest_raw(&self, x: Tensor<2>, y: Tensor<2>) -> Tensor<2> {
        let [n, p] = x.dims();
        let m = n * p;
        let max_c = i64::try_from(self.ncol.saturating_sub(1)).unwrap_or(0);
        let max_r = i64::try_from(self.nrow.saturating_sub(1)).unwrap_or(0);
        let ncol_i = i64::try_from(self.ncol).unwrap_or(1);
        let c = ((x.without_autodiff().reshape([m]) + self.rx) * self.inv_dx + 0.5)
            .int()
            .clamp(0, max_c);
        let r = ((y.without_autodiff().reshape([m]) + self.ry) * self.inv_dy + 0.5)
            .int()
            .clamp(0, max_r);
        let idx = r * ncol_i + c;
        self.flat_z_raw.clone().select(0, idx).reshape([n, p])
    }

    /// Samples world surface Z directly underneath each robot root `[N, 1]`.
    pub fn root_ground_z(&self, qpos: &Tensor<2>) -> Tensor<2> {
        self.sample_xy(part(qpos, 0, 1), part(qpos, 1, 1))
    }
}

/// Precompiled joint index selector shared by observation and reward MDP terms.
#[derive(Clone)]
pub enum JointSelection {
    All(usize),
    Subset {
        indices: Box<Tensor<1, Int>>,
        count: usize,
    },
    Empty,
}

impl JointSelection {
    /// Compiles a [`JointMask`] against `model` assuming the default `"robot"` articulation.
    pub fn compile(mask: &JointMask, model: &Model, device: &Device) -> Result<Self> {
        Self::compile_for_entity(mask, model, "robot", device)
    }

    /// Compiles a [`JointMask`] against `model` for `active_entity_name`.
    pub fn compile_for_entity(
        mask: &JointMask,
        model: &Model,
        active_entity_name: &str,
        device: &Device,
    ) -> Result<Self> {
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
            JointMask::Entity(entity_cfg) => {
                let joint_ids = entity_cfg.resolve_joints_for_entity(model, active_entity_name)?;
                joint_ids
                    .into_iter()
                    .map(|i| {
                        if i >= nj {
                            return Err(Error::IndexOutOfRange {
                                context: "ObsManager entity joint",
                                index: i,
                                len: nj,
                            });
                        }
                        i32::try_from(i).map_err(Error::from)
                    })
                    .collect::<Result<_>>()?
            }
        };
        if selected.is_empty() {
            Ok(Self::Empty)
        } else if selected.len() == nj
            && selected
                .iter()
                .enumerate()
                .all(|(pos, &idx)| usize::try_from(idx).is_ok_and(|u| u == pos))
        {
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
    pub fn len(&self) -> usize {
        match self {
            Self::All(n) => *n,
            Self::Subset { count, .. } => *count,
            Self::Empty => 0,
        }
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[must_use]
    pub fn apply(&self, values: &Tensor<2>) -> Option<Tensor<2>> {
        match self {
            Self::All(_) => Some(values.clone()),
            Self::Subset { indices, .. } => Some(values.clone().select(1, (**indices).clone())),
            Self::Empty => None,
        }
    }
}

/// Fixed-length ring buffer of observation frames `[N, frame_dim]` stored contiguously as
/// `[N, history_len * frame_dim]` ordered oldest-to-newest.
#[derive(Clone)]
pub struct ObsHistory {
    stacked: Tensor<2>,
    history_len: usize,
    frame_dim: usize,
}

impl ObsHistory {
    /// Initializes a history buffer by filling all `history_len` slots with `initial_frame`.
    pub fn reset(initial_frame: Tensor<2>, history_len: usize) -> Result<Self> {
        if history_len == 0 {
            return Err(Error::InvalidConfig {
                field: "observations.history_len",
                reason: "ObsHistory history_len must be >= 1".into(),
            });
        }
        let [_, frame_dim] = initial_frame.dims();
        let stacked = if history_len == 1 {
            initial_frame
        } else {
            initial_frame.repeat_dim(1, history_len)
        };
        Ok(Self {
            stacked,
            history_len,
            frame_dim,
        })
    }

    /// Shifts out the oldest frame (index 0) and appends `frame` at the newest slot,
    /// preserving the Burn autodiff graph through `frame` and retained frames.
    #[must_use]
    pub fn push(&self, frame: Tensor<2>) -> Self {
        if self.history_len == 1 {
            return Self {
                stacked: frame,
                history_len: 1,
                frame_dim: self.frame_dim,
            };
        }
        let stacked =
            if let Some(fast) = surprise_engine::obs_history_shift_push(&self.stacked, &frame) {
                fast
            } else {
                let total_dim = self.history_len * self.frame_dim;
                let kept = self.stacked.clone().slice_dim(1, self.frame_dim..total_dim);
                cat(vec![kept, frame])
            };
        Self {
            stacked,
            history_len: self.history_len,
            frame_dim: self.frame_dim,
        }
    }

    /// Replaces only the newest frame slot while preserving all older history frames.
    #[must_use]
    pub fn replace_latest(&self, frame: Tensor<2>) -> Self {
        if self.history_len == 1 {
            return Self {
                stacked: frame,
                history_len: 1,
                frame_dim: self.frame_dim,
            };
        }
        let prefix_dim = (self.history_len - 1) * self.frame_dim;
        let prefix = self.stacked.clone().slice_dim(1, 0..prefix_dim);
        Self {
            stacked: cat(vec![prefix, frame]),
            history_len: self.history_len,
            frame_dim: self.frame_dim,
        }
    }

    /// Splices every history slot per world using `done` (`true` selects `reset`, `false` keeps `self`).
    #[must_use]
    pub fn splice(&self, done: &Tensor<1, Bool>, reset: &ObsHistory) -> Self {
        let mask_2d = done
            .clone()
            .unsqueeze_dim::<2>(1)
            .expand(self.stacked.dims());
        Self {
            stacked: self
                .stacked
                .clone()
                .mask_where(mask_2d, reset.stacked.clone()),
            history_len: self.history_len,
            frame_dim: self.frame_dim,
        }
    }

    /// Returns all stacked frames concatenated along feature dim 1 (`[N, history_len * frame_dim]`).
    #[must_use]
    pub fn flatten(&self) -> Tensor<2> {
        self.stacked.clone()
    }

    #[must_use]
    pub fn history_len(&self) -> usize {
        self.history_len
    }
}

trait ClipBounds {
    fn into_pair(self) -> (f32, f32);
}

impl ClipBounds for [f32; 2] {
    fn into_pair(self) -> (f32, f32) {
        (self[0], self[1])
    }
}

impl ClipBounds for (f32, f32) {
    fn into_pair(self) -> (f32, f32) {
        self
    }
}

/// Single compiled observation term inside a [`CompiledObsGroup`].
#[derive(Clone)]
pub struct CompiledObsTerm {
    pub name: String,
    pub dim: usize,
    pub noise: f32,
    pub scale: f32,
    pub clip: Option<(f32, f32)>,
    pub func: ObsFn,
    pub vjp_dot: Option<ObsVjpDotFn>,
}

/// Compiled named observation group (e.g., `"policy"`, `"critic"`, `"history"`, `"goal"`).
#[derive(Clone)]
pub struct CompiledObsGroup {
    pub name: String,
    pub history_len: usize,
    pub enable_corruption: bool,
    pub step_dim: usize,
    pub total_dim: usize,
    pub terms: Vec<CompiledObsTerm>,
    pub needs_kinematics: bool,
}

/// Analytical gradients returned by [`FusedObsEvaluator::vjp`].
pub struct FusedObsVjp {
    pub d_qpos: Tensor<2>,
    pub d_qvel: Tensor<2>,
    pub d_previous: Tensor<2>,
    pub d_xpos: Option<Tensor<3>>,
    pub d_xquat: Option<Tensor<3>>,
    pub d_cvel: Option<Tensor<3>>,
    pub d_subtree_com: Option<Tensor<3>>,
}

/// Optional plugin-provided fused evaluator and analytical VJP backend for [`ObsManager`].
///
/// Returning `Ok(None)` signals that the fused path does not apply to the given view/device/groups,
/// causing [`ObsManager`] and `ManagerBasedRlEnv` to fall back seamlessly to term-by-term Burn
/// evaluation and autodiff.
pub trait FusedObsEvaluator: Send + Sync {
    /// Evaluates single-frame observations `[N, step_dim]` for every compiled group except
    /// an optional `skip_group`.
    fn compute_filtered(
        &self,
        view: &EnvView<'_>,
        key: Key,
        skip_group: Option<&str>,
    ) -> Result<Option<BTreeMap<String, Tensor<2>>>>;

    /// Computes exact analytical VJP of `sum_{g in d_frames} <obs_g(view), d_frames[g]>`
    /// with respect to `(next.qpos, next.qvel, next.previous, fk_leaves)`.
    fn vjp(
        &self,
        view: &EnvView<'_>,
        d_frames: &BTreeMap<String, Tensor<2>>,
    ) -> Result<Option<FusedObsVjp>>;
}

/// Formula-free multi-group observation manager driven by [`ObservationManagerCfg`] and
/// [`TermRegistry`].
#[derive(Clone)]
pub struct ObsManager {
    groups: BTreeMap<String, CompiledObsGroup>,
    group_order: Vec<String>,
    enable_corruption: bool,
    spec: ObsGroupsSpec,
    needs_kinematics: bool,
    fused: Option<Arc<dyn FusedObsEvaluator>>,
}

fn compile_term(
    entry: &ObsTermCfg,
    group_name: &str,
    ctx: &CompileContext<'_>,
) -> Result<(CompiledObsTerm, bool)> {
    if entry.name.trim().is_empty() {
        return Err(Error::InvalidConfig {
            field: "observations.groups.terms.name",
            reason: format!("observation term name must be non-empty in `{group_name}`"),
        });
    }
    if !entry.noise.is_finite() || entry.noise < 0.0 {
        return Err(Error::InvalidConfig {
            field: "observations.groups.terms.noise",
            reason: format!(
                "noise must be finite and >= 0 for `{}` (got {})",
                entry.name, entry.noise
            ),
        });
    }
    if !entry.scale.is_finite() || entry.scale <= 0.0 {
        return Err(Error::InvalidConfig {
            field: "observations.groups.terms.scale",
            reason: format!(
                "scale must be finite and > 0 for `{}` (got {})",
                entry.name, entry.scale
            ),
        });
    }
    let clip = entry.clip.map(ClipBounds::into_pair);
    if let Some((lo, hi)) = clip
        && (!lo.is_finite() || !hi.is_finite() || lo >= hi)
    {
        return Err(Error::InvalidConfig {
            field: "observations.groups.terms.clip",
            reason: format!("invalid clip [{lo}, {hi}] for `{}`", entry.name),
        });
    }
    let (func, vjp_dot, dim, needs_kinematics) =
        TermRegistry::compile_obs_term_full(ctx, &entry.func, &entry.params)?;
    Ok((
        CompiledObsTerm {
            name: entry.name.clone(),
            dim,
            noise: entry.noise,
            scale: entry.scale,
            clip,
            func,
            vjp_dot,
        },
        needs_kinematics,
    ))
}

fn compile_group(
    group: &ObsGroupCfg,
    global_corruption: bool,
    ctx: &CompileContext<'_>,
) -> Result<CompiledObsGroup> {
    if group.name.trim().is_empty() {
        return Err(Error::InvalidConfig {
            field: "observations.groups.name",
            reason: "observation group name must be non-empty".into(),
        });
    }
    if group.history_len == 0 {
        return Err(Error::InvalidConfig {
            field: "observations.groups.history_len",
            reason: format!("history_len must be >= 1 for `{}`", group.name),
        });
    }
    if group.terms.is_empty() {
        return Err(Error::InvalidConfig {
            field: "observations.groups.terms",
            reason: format!(
                "observation group `{}` must contain at least one term",
                group.name
            ),
        });
    }

    let mut seen_terms = BTreeSet::new();
    let mut terms = Vec::with_capacity(group.terms.len());
    let mut step_dim = 0usize;
    let mut needs_kinematics = false;

    for entry in &group.terms {
        if !seen_terms.insert(entry.name.as_str()) {
            return Err(Error::DuplicateName {
                kind: "observation term",
                name: entry.name.clone(),
            });
        }
        let (compiled, term_needs_kin) = compile_term(entry, &group.name, ctx)?;
        step_dim += compiled.dim;
        needs_kinematics |= term_needs_kin;
        terms.push(compiled);
    }

    if step_dim == 0 {
        return Err(Error::InvalidConfig {
            field: "observations.groups.terms",
            reason: format!(
                "observation group `{}` resolved to 0 features for robot `{}`",
                group.name, ctx.model.id
            ),
        });
    }

    let total_dim =
        step_dim
            .checked_mul(group.history_len)
            .ok_or_else(|| Error::InvalidConfig {
                field: "observations.groups.history_len",
                reason: format!(
                    "observation group `{}` total_dim overflow ({step_dim} * {})",
                    group.name, group.history_len
                ),
            })?;

    Ok(CompiledObsGroup {
        name: group.name.clone(),
        history_len: group.history_len,
        enable_corruption: global_corruption && group.enable_corruption,
        step_dim,
        total_dim,
        terms,
        needs_kinematics,
    })
}

impl ObsManager {
    /// Creates an empty [`ObsManager`] with no compiled groups.
    #[must_use]
    pub fn empty(enable_corruption: bool) -> Self {
        Self {
            groups: BTreeMap::new(),
            group_order: Vec::new(),
            enable_corruption,
            spec: ObsGroupsSpec::default(),
            needs_kinematics: false,
            fused: None,
        }
    }

    /// Compiles every observation group in `cfg.groups` via [`TermRegistry::compile_obs_term`].
    ///
    /// Rejects duplicate group names, empty groups, and zero-feature groups.
    pub fn compile(cfg: &ObservationManagerCfg, ctx: &CompileContext<'_>) -> Result<Self> {
        cfg.validate()?;
        let mut groups = BTreeMap::new();
        let mut group_order = Vec::with_capacity(cfg.groups.len());
        let mut spec_groups = Vec::with_capacity(cfg.groups.len());
        let mut needs_kinematics = false;

        for group_cfg in &cfg.groups {
            if groups.contains_key(&group_cfg.name) {
                return Err(Error::DuplicateName {
                    kind: "observation group",
                    name: group_cfg.name.clone(),
                });
            }
            let compiled = compile_group(group_cfg, cfg.enable_corruption, ctx)?;
            needs_kinematics |= compiled.needs_kinematics;
            spec_groups.push(ObsGroupSpec {
                name: compiled.name.clone(),
                dim: compiled.total_dim,
                history_len: compiled.history_len,
            });
            group_order.push(compiled.name.clone());
            groups.insert(compiled.name.clone(), compiled);
        }

        Ok(Self {
            groups,
            group_order,
            enable_corruption: cfg.enable_corruption,
            spec: ObsGroupsSpec {
                groups: spec_groups,
            },
            needs_kinematics,
            fused: None,
        })
    }

    /// Attaches an optional plugin-compiled fused observation evaluator / analytical VJP backend.
    pub fn set_fused_evaluator(&mut self, evaluator: Arc<dyn FusedObsEvaluator>) {
        self.fused = Some(evaluator);
    }

    /// Returns `true` when a fused observation evaluator / analytical VJP backend is attached.
    #[must_use]
    pub fn has_fused_evaluator(&self) -> bool {
        self.fused.is_some()
    }

    /// Computes exact analytical observation VJP when a fused backend is attached and applicable.
    pub fn compute_vjp(
        &self,
        view: &EnvView<'_>,
        d_frames: &BTreeMap<String, Tensor<2>>,
    ) -> Result<Option<FusedObsVjp>> {
        match &self.fused {
            Some(fused) => fused.vjp(view, d_frames),
            None => Ok(None),
        }
    }

    /// Appends a custom compiled observation closure to an existing named `group`, updating
    /// `step_dim`, `total_dim`, and [`ObsGroupsSpec`] cleanly.
    pub fn add_custom_term(
        &mut self,
        group: &str,
        name: String,
        dim: usize,
        func: ObsFn,
    ) -> Result<()> {
        if name.trim().is_empty() {
            return Err(Error::InvalidConfig {
                field: "observations.custom.name",
                reason: "custom observation term name must be non-empty".into(),
            });
        }
        if dim == 0 {
            return Err(Error::InvalidConfig {
                field: "observations.custom.dim",
                reason: format!("custom observation term `{name}` dim must be > 0"),
            });
        }
        let grp = self
            .groups
            .get_mut(group)
            .ok_or_else(|| Error::InvalidConfig {
                field: "observations.groups",
                reason: format!("unknown observation group `{group}`"),
            })?;
        if grp.terms.iter().any(|existing| existing.name == name) {
            return Err(Error::DuplicateName {
                kind: "observation term",
                name,
            });
        }
        let new_step_dim = grp
            .step_dim
            .checked_add(dim)
            .ok_or_else(|| Error::InvalidConfig {
                field: "observations.custom.dim",
                reason: format!("step_dim overflow adding `{name}` to group `{group}`"),
            })?;
        let new_total_dim =
            new_step_dim
                .checked_mul(grp.history_len)
                .ok_or_else(|| Error::InvalidConfig {
                    field: "observations.custom.dim",
                    reason: format!("total_dim overflow adding `{name}` to group `{group}`"),
                })?;
        grp.terms.push(CompiledObsTerm {
            name,
            dim,
            noise: 0.0,
            scale: 1.0,
            clip: None,
            func,
            vjp_dot: None,
        });
        grp.step_dim = new_step_dim;
        grp.total_dim = new_total_dim;
        if let Some(spec_entry) = self.spec.groups.iter_mut().find(|g| g.name == group) {
            spec_entry.dim = new_total_dim;
        }
        self.fused = None;
        Ok(())
    }

    /// Evaluates a single frame `[N, step_dim]` for ONLY the requested `group_name`.
    ///
    /// Preserves full Burn autodiff connectivity and performs zero work on other groups
    /// (critical for fast `obs_vjp` backpropagation).
    pub fn compute_group(
        &self,
        group_name: &str,
        view: &EnvView<'_>,
        key: Key,
    ) -> Result<Tensor<2>> {
        let grp = self
            .groups
            .get(group_name)
            .ok_or_else(|| Error::InvalidConfig {
                field: "observations.groups",
                reason: format!("unknown observation group `{group_name}`"),
            })?;
        let n = view.num_envs();
        let add_noise = view.mode == Mode::Train && self.enable_corruption && grp.enable_corruption;
        let split_keys = if add_noise && grp.terms.iter().any(|t| t.noise > 0.0) {
            Some(Keys::root(key, view.device).split(n)?)
        } else {
            None
        };

        let mut parts = Vec::with_capacity(grp.terms.len());
        for (idx, term) in grp.terms.iter().enumerate() {
            if term.dim == 0 {
                continue;
            }
            let block = (term.func)(view)?;
            let [rows, cols] = block.dims();
            if rows != n || cols != term.dim {
                return Err(Error::ShapeMismatch {
                    context: "ObsManager::compute_group term output",
                    expected: format!("[{n}, {}] (`{group_name}.{}`)", term.dim, term.name),
                    actual: format!("[{rows}, {cols}]"),
                });
            }
            let block = if let Some(keys) = &split_keys
                && term.noise > 0.0
            {
                let eps = (keys.child(u32::try_from(idx)?)?.uniform(term.dim)? * 2.0 - 1.0)
                    * f64::from(term.noise);
                block + eps
            } else {
                block
            };
            let scale = f64::from(term.scale);
            let block = if (scale - 1.0).abs() > 1e-6 {
                block * scale
            } else {
                block
            };
            let block = if let Some((lo, hi)) = term.clip {
                block.clamp(f64::from(lo), f64::from(hi))
            } else {
                block
            };
            parts.push(block);
        }

        if parts.is_empty() {
            return Err(Error::InvalidConfig {
                field: "observations.groups.terms",
                reason: format!("observation group `{group_name}` produced zero features"),
            });
        }
        if parts.len() == 1 {
            return parts
                .into_iter()
                .next()
                .ok_or_else(|| Error::InvalidConfig {
                    field: "observations.groups.terms",
                    reason: format!("observation group `{group_name}` produced zero features"),
                });
        }
        Ok(cat(parts))
    }

    /// Computes `<frame, d_frame>` (`[1]` scalar) for `group_name`, dispatching to each term's
    /// optional [`CompiledObsTerm::vjp_dot`] hook whenever the term has no non-linear `clip`.
    ///
    /// Falls back cleanly to `(compute_group(...) * d_frame).sum()` when no term in the group
    /// has an eligible `vjp_dot` hook.
    pub fn compute_group_vjp_dot(
        &self,
        group_name: &str,
        view: &EnvView<'_>,
        key: Key,
        d_frame: Tensor<2>,
    ) -> Result<Tensor<1>> {
        let grp = self
            .groups
            .get(group_name)
            .ok_or_else(|| Error::InvalidConfig {
                field: "observations.groups",
                reason: format!("unknown observation group `{group_name}`"),
            })?;
        let n = view.num_envs();
        let [dn, dd] = d_frame.dims();
        if dn != n || dd != grp.step_dim {
            return Err(Error::ShapeMismatch {
                context: "ObsManager::compute_group_vjp_dot d_frame",
                expected: format!("[{n}, {}] (`{group_name}`)", grp.step_dim),
                actual: format!("[{dn}, {dd}]"),
            });
        }

        let any_vjp_dot = grp
            .terms
            .iter()
            .any(|t| t.dim > 0 && t.vjp_dot.is_some() && t.clip.is_none());
        if !any_vjp_dot {
            let frame = self.compute_group(group_name, view, key)?;
            return Ok((frame * d_frame).sum());
        }

        let add_noise = view.mode == Mode::Train && self.enable_corruption && grp.enable_corruption;
        let split_keys = if add_noise
            && grp
                .terms
                .iter()
                .any(|t| t.noise > 0.0 && (t.vjp_dot.is_none() || t.clip.is_some()))
        {
            Some(Keys::root(key, view.device).split(n)?)
        } else {
            None
        };

        let mut col_offset = 0usize;
        let mut acc: Option<Tensor<1>> = None;
        for (idx, term) in grp.terms.iter().enumerate() {
            if term.dim == 0 {
                continue;
            }
            let d_term = if col_offset == 0 && term.dim == grp.step_dim {
                d_frame.clone()
            } else {
                d_frame
                    .clone()
                    .slice_dim(1, col_offset..col_offset + term.dim)
            };
            col_offset += term.dim;

            let contrib = if let Some(vjp_dot) = &term.vjp_dot
                && term.clip.is_none()
            {
                let scale = f64::from(term.scale);
                let d_scaled = if (scale - 1.0).abs() > 1e-6 {
                    d_term * scale
                } else {
                    d_term
                };
                (vjp_dot)(view, d_scaled)?
            } else {
                let block = (term.func)(view)?;
                let [rows, cols] = block.dims();
                if rows != n || cols != term.dim {
                    return Err(Error::ShapeMismatch {
                        context: "ObsManager::compute_group_vjp_dot term output",
                        expected: format!("[{n}, {}] (`{group_name}.{}`)", term.dim, term.name),
                        actual: format!("[{rows}, {cols}]"),
                    });
                }
                let block = if let Some(keys) = &split_keys
                    && term.noise > 0.0
                {
                    let eps = (keys.child(u32::try_from(idx)?)?.uniform(term.dim)? * 2.0 - 1.0)
                        * f64::from(term.noise);
                    block + eps
                } else {
                    block
                };
                let scale = f64::from(term.scale);
                let block = if (scale - 1.0).abs() > 1e-6 {
                    block * scale
                } else {
                    block
                };
                let block = if let Some((lo, hi)) = term.clip {
                    block.clamp(f64::from(lo), f64::from(hi))
                } else {
                    block
                };
                (block * d_term).sum()
            };

            acc = Some(match acc {
                Some(prev) => prev + contrib,
                None => contrib,
            });
        }

        acc.ok_or_else(|| Error::InvalidConfig {
            field: "observations.groups.terms",
            reason: format!("observation group `{group_name}` produced zero features"),
        })
    }

    /// Evaluates single-frame observations `[N, step_dim]` for every compiled group except
    /// an optional `skip_group` (e.g., skipping `"critic"` during evaluation).
    pub fn compute_filtered(
        &self,
        view: &EnvView<'_>,
        key: Key,
        skip_group: Option<&str>,
    ) -> Result<BTreeMap<String, Tensor<2>>> {
        if let Some(fused) = &self.fused
            && let Some(batch) = fused.compute_filtered(view, key, skip_group)?
        {
            return Ok(batch);
        }
        let mut batch = BTreeMap::new();
        for (idx, name) in self.group_order.iter().enumerate() {
            if skip_group == Some(name.as_str()) {
                continue;
            }
            let grp_key = key.child(u32::try_from(idx)?);
            batch.insert(name.clone(), self.compute_group(name, view, grp_key)?);
        }
        Ok(batch)
    }

    /// Evaluates single-frame observations `[N, step_dim]` for every compiled group.
    pub fn compute_all(&self, view: &EnvView<'_>, key: Key) -> Result<ObsBatch> {
        self.compute_filtered(view, key, None)
    }

    /// Ordered [`ObsGroupsSpec`] describing all compiled observation groups and their stacked dims.
    #[must_use]
    pub fn spec(&self) -> &ObsGroupsSpec {
        &self.spec
    }

    /// Looks up a compiled observation group by name.
    #[must_use]
    pub fn group(&self, name: &str) -> Option<&CompiledObsGroup> {
        self.groups.get(name)
    }

    /// Group names in deterministic declaration order.
    #[must_use]
    pub fn group_names(&self) -> &[String] {
        &self.group_order
    }

    /// Returns `true` if any compiled observation term requires rigid-body kinematics.
    #[must_use]
    pub fn needs_kinematics(&self) -> bool {
        self.needs_kinematics
    }

    /// Returns `true` if observation corruption (training noise) is globally enabled.
    #[must_use]
    pub fn enable_corruption(&self) -> bool {
        self.enable_corruption
    }

    /// Returns `true` when no observation groups are compiled.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.groups.is_empty()
    }

    /// Number of compiled observation groups.
    #[must_use]
    pub fn len(&self) -> usize {
        self.groups.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::envs::env_state::EnvState;
    use crate::managers::action_cfg::ActionManagerCfg;
    use crate::managers::action_manager::ActionManager;
    use crate::managers::command_manager::CommandManager;
    use crate::managers::term_registry::{
        ObsFactory, register_obs_term, register_obs_term_with_vjp_dot,
    };
    use crate::sensors::{SensorManager, SensorManagerCfg};
    use crate::utils::geometry::Kinematics;
    use std::sync::Arc;

    fn floats_2d(t: Tensor<2>) -> Result<Vec<f32>> {
        Ok(t.try_into_data()?.try_into_vec_as::<f32>()?)
    }

    #[test]
    fn obs_history_ring_buffer_reset_push_splice_flatten() -> Result<()> {
        let d = &Device::flex();
        let frame = |vals: [f32; 12]| Tensor::from_data(TensorData::new(vals.to_vec(), [3, 4]), d);

        let f0 = frame([1.0; 12]);
        let h0 = ObsHistory::reset(f0, 3)?;
        assert_eq!(h0.history_len(), 3);
        let flat0 = h0.flatten();
        assert_eq!(flat0.dims(), [3, 12]);
        assert!(floats_2d(flat0)?.iter().all(|&v| (v - 1.0).abs() < 1e-6));

        // Push f1, f2, f3 -> FIFO drops f0 after 3rd push -> [f1, f2, f3]
        let f1 = frame([2.0; 12]);
        let f2 = frame([3.0; 12]);
        let f3 = frame([4.0; 12]);
        let h1 = h0.push(f1);
        let h2 = h1.push(f2);
        let h3 = h2.push(f3);
        let flat3 = floats_2d(h3.flatten())?;
        for w in 0..3 {
            let row = &flat3[w * 12..(w + 1) * 12];
            assert!(row[0..4].iter().all(|&v| (v - 2.0).abs() < 1e-6));
            assert!(row[4..8].iter().all(|&v| (v - 3.0).abs() < 1e-6));
            assert!(row[8..12].iter().all(|&v| (v - 4.0).abs() < 1e-6));
        }

        // Splice with done = [true, false, true] against reset filled with 9.0
        let rst = ObsHistory::reset(frame([9.0; 12]), 3)?;
        let done = Tensor::<1, Bool>::from_bool(TensorData::new(vec![true, false, true], [3]), d);
        let spliced = h3.splice(&done, &rst);
        let flat_spliced = floats_2d(spliced.flatten())?;
        for w in [0usize, 2] {
            assert!(
                flat_spliced[w * 12..(w + 1) * 12]
                    .iter()
                    .all(|&v| (v - 9.0).abs() < 1e-6)
            );
        }
        let row1 = &flat_spliced[12..24];
        assert!(row1[0..4].iter().all(|&v| (v - 2.0).abs() < 1e-6));
        assert!(row1[4..8].iter().all(|&v| (v - 3.0).abs() < 1e-6));
        assert!(row1[8..12].iter().all(|&v| (v - 4.0).abs() < 1e-6));
        Ok(())
    }

    #[test]
    fn obs_manager_compiles_arbitrary_groups_custom_terms_and_postprocessing() -> Result<()> {
        register_obs_term(
            "test::obs_ang_vel",
            ObsFactory {
                validate: |_| Ok(()),
                compile: Arc::new(|_ctx, _params| {
                    Ok((Arc::new(|view| Ok(part(&view.next.qvel, 3, 3) * 0.5)), 3))
                }),
                needs_kinematics: false,
            },
        );
        register_obs_term(
            "test::obs_kin_flag",
            ObsFactory {
                validate: |_| Ok(()),
                compile: Arc::new(|_ctx, _params| {
                    Ok((Arc::new(|view| Ok(part(&view.next.qpos, 0, 2))), 2))
                }),
                needs_kinematics: true,
            },
        );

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

        #[allow(clippy::needless_update)]
        let cfg = ObservationManagerCfg {
            enable_corruption: true,
            groups: vec![
                ObsGroupCfg {
                    name: "policy".into(),
                    history_len: 2,
                    enable_corruption: true,
                    terms: vec![ObsTermCfg {
                        name: "ang_vel".into(),
                        func: "test::obs_ang_vel".into(),
                        params: serde_json::json!({}),
                        noise: 0.1,
                        scale: 2.0,
                        clip: None,
                    }],
                },
                ObsGroupCfg {
                    name: "goal".into(),
                    history_len: 1,
                    enable_corruption: false,
                    terms: vec![ObsTermCfg {
                        name: "xy".into(),
                        func: "test::obs_kin_flag".into(),
                        params: serde_json::json!({}),
                        noise: 0.0,
                        scale: 1.0,
                        clip: None,
                    }],
                },
            ],
            ..ObservationManagerCfg::default()
        };

        let mut mgr = ObsManager::compile(&cfg, &ctx)?;
        assert!(mgr.needs_kinematics());
        assert_eq!(mgr.group_names(), &["policy", "goal"]);
        assert_eq!(mgr.spec().get("policy").map(|g| g.dim), Some(6));
        assert_eq!(mgr.spec().get("goal").map(|g| g.dim), Some(2));

        // Attach clip on policy.ang_vel and a custom term on policy.
        if let Some(pol) = mgr.groups.get_mut("policy") {
            pol.terms[0].clip = Some((-1.5, 1.5));
        }
        mgr.add_custom_term(
            "policy",
            "const_one".into(),
            1,
            Arc::new(|view| Ok(Tensor::ones([view.num_envs(), 1], view.device))),
        )?;
        assert_eq!(mgr.group("policy").map(|g| g.step_dim), Some(4));
        assert_eq!(mgr.group("policy").map(|g| g.total_dim), Some(8));
        assert_eq!(mgr.spec().get("policy").map(|g| g.dim), Some(8));

        let nv = model.qvel();
        let mut qvel_vec = vec![0.0f32; 2 * nv];
        qvel_vec[3] = 0.2;
        qvel_vec[4] = 1.0;
        qvel_vec[5] = -2.0;
        qvel_vec[nv + 3] = 3.0;
        qvel_vec[nv + 4] = -0.4;
        qvel_vec[nv + 5] = 0.5;
        let qvel = Tensor::from_data(TensorData::new(qvel_vec, [2, nv]), &d);
        let state = EnvState {
            qpos: Tensor::zeros([2, model.qpos()], &d),
            qvel,
            warm: Tensor::zeros([2, nv], &d),
            previous: Tensor::zeros([2, actions.action_dim()], &d),
            prev_previous: Tensor::zeros([2, actions.action_dim()], &d),
            friction: Tensor::ones([2], &d),
            com: Tensor::zeros([2, 3], &d),
            bias: Tensor::zeros([2, model.joints()], &d),
            terrain_tiles: vec![0, 0],
            steps: Tensor::zeros([2], &d),
        };
        let act = Tensor::zeros([2, actions.action_dim()], &d);
        let ctrl = Tensor::zeros([2, actions.num_actuators()], &d);
        let kin = Kinematics::new(&model, &d)?;
        let view = EnvView::new(
            &model,
            &d,
            Mode::Eval,
            0.02,
            100,
            &state,
            &state,
            &act,
            &ctrl,
            &actions,
            &commands,
            None,
            None,
            Key::seed(7),
            &[],
            None,
            None,
            &kin,
        );

        let batch = mgr.compute_all(&view, Key::seed(7))?;
        let pol_vals = floats_2d(batch["policy"].clone())?;
        let expected = [0.2f32, 1.0, -1.5, 1.0, 1.5, -0.4, 0.5, 1.0];
        for (got, exp) in pol_vals.iter().zip(expected.iter()) {
            assert!((got - exp).abs() < 1e-5, "got {got}, expected {exp}");
        }
        Ok(())
    }

    #[test]
    fn compute_group_vjp_dot_uses_custom_hook_and_matches_full_autodiff() -> Result<()> {
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let calls_hook = Arc::clone(&calls);
        register_obs_term_with_vjp_dot(
            "test::obs_partial_const",
            ObsFactory {
                validate: |_| Ok(()),
                compile: Arc::new(|_ctx, _params| {
                    Ok((
                        Arc::new(|view| {
                            let const_part = Tensor::ones([view.num_envs(), 4], view.device) * 7.0;
                            let dyn_part = part(&view.next.qvel, 0, 2);
                            Ok(cat(vec![const_part, dyn_part]))
                        }),
                        6,
                    ))
                }),
                needs_kinematics: false,
            },
            Arc::new(move |_ctx, _params| {
                let counter = Arc::clone(&calls_hook);
                Ok(Arc::new(move |view, d_term| {
                    counter.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    // Only differentiate the trailing 2 dynamic dims, skipping the 4 constant ones.
                    let dyn_part = part(&view.next.qvel, 0, 2);
                    let d_dyn = part(&d_term, 4, 2);
                    Ok((dyn_part * d_dyn).sum())
                }))
            }),
        );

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
        #[allow(clippy::needless_update)]
        let cfg = ObservationManagerCfg {
            enable_corruption: false,
            groups: vec![ObsGroupCfg {
                name: "goal".into(),
                history_len: 1,
                enable_corruption: false,
                terms: vec![ObsTermCfg {
                    name: "partial".into(),
                    func: "test::obs_partial_const".into(),
                    params: serde_json::json!({}),
                    noise: 0.0,
                    scale: 2.5,
                    clip: None,
                }],
            }],
            ..ObservationManagerCfg::default()
        };
        let mgr = ObsManager::compile(&cfg, &ctx)?;
        let nv = model.qvel();
        let qvel_leaf_a = Tensor::ones([2, nv], &d).inner().autodiff().require_grad();
        let qvel_leaf_b = Tensor::ones([2, nv], &d).inner().autodiff().require_grad();
        let make_state = |qvel: Tensor<2>| EnvState {
            qpos: Tensor::zeros([2, model.qpos()], &d),
            qvel,
            warm: Tensor::zeros([2, nv], &d),
            previous: Tensor::zeros([2, actions.action_dim()], &d),
            prev_previous: Tensor::zeros([2, actions.action_dim()], &d),
            friction: Tensor::ones([2], &d),
            com: Tensor::zeros([2, 3], &d),
            bias: Tensor::zeros([2, model.joints()], &d),
            terrain_tiles: vec![0, 0],
            steps: Tensor::zeros([2], &d),
        };
        let state_a = make_state(qvel_leaf_a.clone());
        let state_b = make_state(qvel_leaf_b.clone());
        let act = Tensor::zeros([2, actions.action_dim()], &d);
        let ctrl = Tensor::zeros([2, actions.num_actuators()], &d);
        let kin = Kinematics::new(&model, &d)?;
        let view_a = EnvView::new(
            &model,
            &d,
            Mode::Eval,
            0.02,
            100,
            &state_a,
            &state_a,
            &act,
            &ctrl,
            &actions,
            &commands,
            None,
            None,
            Key::seed(3),
            &[],
            None,
            None,
            &kin,
        );
        let view_b = EnvView::new(
            &model,
            &d,
            Mode::Eval,
            0.02,
            100,
            &state_b,
            &state_b,
            &act,
            &ctrl,
            &actions,
            &commands,
            None,
            None,
            Key::seed(3),
            &[],
            None,
            None,
            &kin,
        );
        let d_frame = Tensor::from_data(
            TensorData::new(
                vec![
                    0.5f32, -0.2, 0.3, 0.4, 1.5, -2.0, 0.1, 0.2, -0.3, 0.4, -0.7, 3.2,
                ],
                [2, 6],
            ),
            &d,
        );
        let dot_fast = mgr.compute_group_vjp_dot("goal", &view_a, Key::seed(3), d_frame.clone())?;
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);
        let g_fast = qvel_leaf_a
            .grad(&dot_fast.backward())
            .ok_or_else(|| Error::Invalid("missing fast grad".into()))?;

        let full = mgr.compute_group("goal", &view_b, Key::seed(3))?;
        let g_full = qvel_leaf_b
            .grad(&(full * d_frame).sum().backward())
            .ok_or_else(|| Error::Invalid("missing full grad".into()))?;

        let fa = floats_2d(g_fast)?;
        let fb = floats_2d(g_full)?;
        for (i, (a, b)) in fa.iter().zip(fb.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-6,
                "vjp_dot grad[{i}] mismatch: fast={a} full={b}"
            );
        }
        Ok(())
    }

    #[test]
    fn terrain_sampler_rasterizes_box_stairs_accurately() -> Result<()> {
        use crate::terrains::TerrainCfg;

        let dev = Device::flex();
        let terrain = TerrainCfg::stairs_locomotion()
            .generate()?
            .ok_or_else(|| Error::Invalid("expected stairs terrain".into()))?;
        let sampler = TerrainSampler::from_generated(&terrain, &dev)?;
        assert_eq!(sampler.ncol, 4201);
        assert_eq!(sampler.nrow, 3401);

        let n = terrain.spawns.len();
        let xs: Vec<f32> = terrain.spawns.iter().map(|s| s[0] as f32).collect();
        let ys: Vec<f32> = terrain.spawns.iter().map(|s| s[1] as f32).collect();
        let x_t = Tensor::from_data(TensorData::new(xs, [n, 1]), &dev);
        let y_t = Tensor::from_data(TensorData::new(ys, [n, 1]), &dev);
        let sampled = floats_2d(sampler.sample_xy(x_t, y_t))?;
        for (i, (got, sp)) in sampled.iter().zip(&terrain.spawns).enumerate() {
            assert!(
                (f64::from(*got) - sp[2]).abs() < 1e-5,
                "spawn[{i}] mismatch: sampled={got}, exact={}",
                sp[2]
            );
        }

        // Verify step tread interiors on row 7, col 4 (stairs_down, sh=0.18, top half-width=1.08, step_width=0.32).
        let sp_down = terrain.spawns[7 * 10 + 4];
        let offsets = [0.0f64, 1.00, 1.24, 1.56, 3.50];
        let expected = [7.0 * 0.18, 7.0 * 0.18, 6.0 * 0.18, 5.0 * 0.18, 0.0];
        let ox: Vec<f32> = offsets.iter().map(|d| (sp_down[0] + d) as f32).collect();
        let oy = vec![sp_down[1] as f32; offsets.len()];
        let got_steps = floats_2d(sampler.sample_xy(
            Tensor::from_data(TensorData::new(ox, [1, offsets.len()]), &dev),
            Tensor::from_data(TensorData::new(oy, [1, offsets.len()]), &dev),
        ))?;
        for (k, (got, exp)) in got_steps.iter().zip(expected).enumerate() {
            assert!(
                (f64::from(*got) - exp).abs() < 1e-4,
                "step sample {k}: got={got}, exp={exp}"
            );
        }
        Ok(())
    }
}
