//! Pure, formula-free Isaac Lab-style reward manager (`RewardManager`).
//!
//! Evaluates an ordered list of compiled [`CompiledRewardTerm`] closures against an
//! [`EnvView`], applying per-term weights, optional curriculum weight multipliers, and
//! `dt` scaling while preserving full Burn autodiff differentiability.

use crate::envs::env_view::EnvView;
use crate::error::{Error, Result};
use burn::tensor::Tensor;
use std::collections::BTreeMap;
use std::sync::Arc;

/// Compiled differentiable reward evaluation closure returning `[N]` unscaled per-world values.
pub type RewardFn = Arc<dyn Fn(&EnvView<'_>) -> Result<Tensor<1>> + Send + Sync>;

/// Single compiled reward term owned by [`RewardManager`].
#[derive(Clone)]
pub struct CompiledRewardTerm {
    /// Unique diagnostic name of the reward term.
    pub name: String,
    /// Base scalar weight (negative for penalties).
    pub weight: f64,
    /// When `true`, multiplies the term contribution by `view.dt`.
    pub scale_by_dt: bool,
    /// Compiled differentiable evaluation closure.
    pub func: RewardFn,
}

/// Output of [`RewardManager::compute`].
pub struct RewardOutput {
    /// Differentiable total per-world reward `[N]`.
    pub total: Tensor<1>,
    /// Optional detached per-term weighted contributions `(term_name, [N])` for logging.
    pub breakdown: Vec<(String, Tensor<1>)>,
}

/// Analytical gradients returned by [`FusedRewardEvaluator::vjp`].
pub struct FusedRewardVjp {
    pub d_xpos: Tensor<3>,
    pub d_xquat: Tensor<3>,
    pub d_cvel: Tensor<3>,
    pub d_subtree_com: Tensor<3>,
    pub d_qpos: Tensor<2>,
    pub d_action: Tensor<2>,
    pub d_prev_action: Tensor<2>,
}

/// Optional plugin-provided fused evaluator and analytical VJP backend for [`RewardManager`].
///
/// Returning `Ok(None)` signals that the fused path does not apply to the given view/device,
/// causing [`RewardManager`] and `ManagerBasedRlEnv` to fall back seamlessly to term-by-term
/// Burn evaluation and autodiff.
pub trait FusedRewardEvaluator: Send + Sync {
    /// Evaluates raw total reward `[N]` and optional detached per-term breakdown.
    fn compute(
        &self,
        view: &EnvView<'_>,
        curriculum_scales: Option<&BTreeMap<String, f64>>,
        collect_breakdown: bool,
    ) -> Result<Option<RewardOutput>>;

    /// Computes exact analytical VJP of `sum(sanitize(reward(view)) * d_reward)` with respect to
    /// `(fk_leaves, next.qpos, action, prev.previous)`.
    fn vjp(
        &self,
        view: &EnvView<'_>,
        curriculum_scales: Option<&BTreeMap<String, f64>>,
        d_reward: &Tensor<1>,
    ) -> Result<Option<FusedRewardVjp>>;
}

/// Formula-free reward manager executing compiled [`CompiledRewardTerm`] closures.
#[derive(Clone, Default)]
pub struct RewardManager {
    terms: Vec<CompiledRewardTerm>,
    fused: Option<Arc<dyn FusedRewardEvaluator>>,
}

impl RewardManager {
    /// Creates a validated [`RewardManager`] from an ordered list of compiled terms.
    ///
    /// Rejects empty names, non-finite weights, and duplicate term names with
    /// [`Error::InvalidConfig`] / [`Error::DuplicateName`].
    pub fn new(terms: Vec<CompiledRewardTerm>) -> Result<Self> {
        let mut mgr = Self {
            terms: Vec::with_capacity(terms.len()),
            fused: None,
        };
        for term in terms {
            mgr.add_term(term)?;
        }
        Ok(mgr)
    }

    /// Attaches an optional plugin-compiled fused evaluator / analytical VJP fast path.
    pub fn set_fused_evaluator(&mut self, evaluator: Arc<dyn FusedRewardEvaluator>) {
        self.fused = Some(evaluator);
    }

    /// Returns `true` when a fused evaluator / analytical VJP backend is attached.
    #[must_use]
    pub fn has_fused_evaluator(&self) -> bool {
        self.fused.is_some()
    }

    /// Computes exact analytical reward VJP when a fused backend is attached and applicable.
    pub fn compute_vjp(
        &self,
        view: &EnvView<'_>,
        curriculum_scales: Option<&BTreeMap<String, f64>>,
        d_reward: &Tensor<1>,
    ) -> Result<Option<FusedRewardVjp>> {
        match &self.fused {
            Some(fused) => fused.vjp(view, curriculum_scales, d_reward),
            None => Ok(None),
        }
    }

    /// Appends a [`CompiledRewardTerm`], rejecting duplicate names with [`Error::DuplicateName`].
    pub fn add_term(&mut self, term: CompiledRewardTerm) -> Result<()> {
        if term.name.trim().is_empty() {
            return Err(Error::InvalidConfig {
                field: "rewards.name",
                reason: "reward term name must be non-empty".into(),
            });
        }
        if !term.weight.is_finite() {
            return Err(Error::InvalidConfig {
                field: "rewards.weight",
                reason: format!(
                    "reward term `{}` weight must be finite, got {}",
                    term.name, term.weight
                ),
            });
        }
        if self.terms.iter().any(|existing| existing.name == term.name) {
            return Err(Error::DuplicateName {
                kind: "reward term",
                name: term.name,
            });
        }
        self.terms.push(term);
        Ok(())
    }

    /// Returns all compiled reward terms in evaluation order.
    #[must_use]
    pub fn terms(&self) -> &[CompiledRewardTerm] {
        &self.terms
    }

    /// Returns `true` when no reward terms are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.terms.is_empty()
    }

    /// Evaluates all compiled reward terms against `view`.
    ///
    /// - Multiplies each term's weight by `curriculum_scales[term.name]` (defaulting to `1.0`).
    /// - Skips invoking `term.func` when the effective weight is `0.0` (pushing detached zeros
    ///   into `breakdown` when `collect_breakdown` is `true`).
    /// - Preserves full Burn autodiff connectivity on `total` while detaching `breakdown` entries.
    pub fn compute(
        &self,
        view: &EnvView<'_>,
        curriculum_scales: Option<&BTreeMap<String, f64>>,
        collect_breakdown: bool,
    ) -> Result<RewardOutput> {
        // Use the fused non-autodiff fast path when attached and inputs are not Burn-tracked.
        if let Some(fused) = &self.fused
            && !view.next.qpos.is_tracked()
            && !view.next.qvel.is_tracked()
            && !view.action.is_tracked()
            && !view.prev.previous.is_tracked()
            && let Some(out) = fused.compute(view, curriculum_scales, collect_breakdown)?
        {
            return Ok(out);
        }

        let n = view.num_envs();
        let dev = view.next.qpos.device();
        let mut total: Option<Tensor<1>> = None;
        let mut breakdown = if collect_breakdown {
            Vec::with_capacity(self.terms.len())
        } else {
            Vec::new()
        };

        for term in &self.terms {
            let scale = curriculum_scales
                .and_then(|scales| scales.get(&term.name).copied())
                .unwrap_or(1.0);
            if !scale.is_finite() {
                return Err(Error::InvalidConfig {
                    field: "rewards.curriculum_scale",
                    reason: format!(
                        "non-finite curriculum scale {scale} for reward term `{}`",
                        term.name
                    ),
                });
            }
            let effective_weight = term.weight * scale;
            if effective_weight == 0.0 {
                if collect_breakdown {
                    breakdown.push((term.name.clone(), Tensor::zeros([n], view.device).inner()));
                }
                continue;
            }
            let raw = (term.func)(view)?;
            let [rows] = raw.dims();
            if rows != n {
                return Err(Error::ShapeMismatch {
                    context: "RewardManager::compute term output",
                    expected: format!("[{n}] (`{}`)", term.name),
                    actual: format!("[{rows}]"),
                });
            }
            let factor = if term.scale_by_dt {
                effective_weight * view.dt
            } else {
                effective_weight
            };
            let weighted = raw * factor;
            if collect_breakdown {
                breakdown.push((term.name.clone(), weighted.clone().inner()));
            }
            total = Some(match total {
                Some(acc) => acc + weighted,
                None => weighted,
            });
        }

        let total = total.unwrap_or_else(|| Tensor::zeros([n], &dev));
        Ok(RewardOutput { total, breakdown })
    }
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
    use crate::utils::geometry::Kinematics;
    use burn::tensor::{Device, TensorData};
    use surprise_kernel::random::Key;

    fn make_state(model: &Model, n: usize, qpos_z: f32, device: &Device) -> EnvState {
        let mut qpos = vec![0.0f32; n * model.qpos()];
        for i in 0..n {
            qpos[i * model.qpos() + 2] = qpos_z;
            qpos[i * model.qpos() + 3] = 1.0;
        }
        EnvState {
            qpos: Tensor::from_data(TensorData::new(qpos, [n, model.qpos()]), device),
            qvel: Tensor::zeros([n, model.qvel()], device),
            warm: Tensor::zeros([n, model.qvel()], device),
            previous: Tensor::zeros([n, model.num_actions()], device),
            prev_previous: Tensor::zeros([n, model.num_actions()], device),
            friction: Tensor::ones([n], device),
            com: Tensor::zeros([n, 3], device),
            bias: Tensor::zeros([n, model.joints()], device),
            terrain_tiles: vec![0; n],
            steps: Tensor::zeros([n], device),
        }
    }

    #[test]
    fn reward_manager_rejects_duplicates_and_applies_dt_and_curriculum_scales() -> Result<()> {
        let d = Device::flex();
        let model = Model::new()?;
        let actions = ActionManager::compile(&ActionManagerCfg::model_default(), &model, &d)?;
        let commands = CommandManager::new();
        let kin = Kinematics::new(&model, &d)?;
        let prev = make_state(&model, 2, 0.8, &d);
        let next = make_state(&model, 2, 0.8, &d);
        let act = Tensor::zeros([2, actions.action_dim()], &d);
        let ctrl = Tensor::zeros([2, actions.num_actuators()], &d);

        let mut mgr = RewardManager::new(vec![CompiledRewardTerm {
            name: "scaled".into(),
            weight: 2.0,
            scale_by_dt: true,
            func: Arc::new(|v| Ok(Tensor::ones([v.num_envs()], v.device) * 5.0)),
        }])?;
        assert!(matches!(
            mgr.add_term(CompiledRewardTerm {
                name: "scaled".into(),
                weight: 1.0,
                scale_by_dt: false,
                func: Arc::new(|v| Ok(Tensor::ones([v.num_envs()], v.device))),
            }),
            Err(Error::DuplicateName {
                kind: "reward term",
                ..
            })
        ));
        mgr.add_term(CompiledRewardTerm {
            name: "unscaled".into(),
            weight: -1.5,
            scale_by_dt: false,
            func: Arc::new(|v| Ok(Tensor::ones([v.num_envs()], v.device) * 2.0)),
        })?;

        let view = EnvView::new(
            &model,
            &d,
            Mode::Eval,
            0.02,
            100,
            &prev,
            &next,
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

        let mut scales = BTreeMap::new();
        scales.insert("scaled".into(), 0.5);
        // scaled: 5.0 * (2.0 * 0.5 * 0.02) = 0.1
        // unscaled: 2.0 * (-1.5) = -3.0
        // total = -2.9
        let out = mgr.compute(&view, Some(&scales), true)?;
        let vals = out.total.try_into_data()?.try_into_vec_as::<f32>()?;
        assert_eq!(vals.len(), 2);
        assert!((vals[0] - (-2.9)).abs() < 1e-5);
        assert!((vals[1] - (-2.9)).abs() < 1e-5);
        assert_eq!(out.breakdown.len(), 2);
        assert_eq!(out.breakdown[0].0, "scaled");
        assert_eq!(out.breakdown[1].0, "unscaled");
        Ok(())
    }
}
