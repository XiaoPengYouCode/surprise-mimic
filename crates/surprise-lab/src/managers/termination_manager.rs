//! Pure, formula-free Isaac Lab-style termination manager (`TerminationManager`).
//!
//! Evaluates an ordered list of compiled [`CompiledTerminationTerm`] closures against
//! an [`EnvView`], combining [`TerminationKind::Failure`] masks into `terminated` and
//! [`TerminationKind::TimeOut`] masks into `truncated`.

use crate::envs::env_view::EnvView;
use crate::envs::manager_based_rl_env_cfg::TerminationKind;
use crate::error::{Error, Result};
use burn::tensor::{Bool, Tensor, TensorData};
use std::sync::Arc;

/// Compiled termination evaluation closure returning a `[N]` boolean trigger mask.
pub type TerminationFn = Arc<dyn Fn(&EnvView<'_>) -> Result<Tensor<1, Bool>> + Send + Sync>;

/// Single compiled termination term owned by [`TerminationManager`].
#[derive(Clone)]
pub struct CompiledTerminationTerm {
    /// Unique diagnostic name of the termination term.
    pub name: String,
    /// Whether triggering indicates physical failure or a bootstrap-preserving timeout.
    pub kind: TerminationKind,
    /// Compiled evaluation closure.
    pub func: TerminationFn,
}

/// Formula-free termination manager executing compiled [`CompiledTerminationTerm`] closures.
#[derive(Clone, Default)]
pub struct TerminationManager {
    terms: Vec<CompiledTerminationTerm>,
}

impl TerminationManager {
    /// Creates a validated [`TerminationManager`] from an ordered list of compiled terms.
    ///
    /// Rejects empty names and duplicate term names with [`Error::InvalidConfig`] /
    /// [`Error::DuplicateName`].
    pub fn new(terms: Vec<CompiledTerminationTerm>) -> Result<Self> {
        let mut mgr = Self {
            terms: Vec::with_capacity(terms.len()),
        };
        for term in terms {
            mgr.add_term(term)?;
        }
        Ok(mgr)
    }

    /// Appends a [`CompiledTerminationTerm`], rejecting duplicate names with
    /// [`Error::DuplicateName`].
    pub fn add_term(&mut self, term: CompiledTerminationTerm) -> Result<()> {
        if term.name.trim().is_empty() {
            return Err(Error::InvalidConfig {
                field: "terminations.name",
                reason: "termination term name must be non-empty".into(),
            });
        }
        if self.terms.iter().any(|existing| existing.name == term.name) {
            return Err(Error::DuplicateName {
                kind: "termination term",
                name: term.name,
            });
        }
        self.terms.push(term);
        Ok(())
    }

    /// Returns all compiled termination terms in evaluation order.
    #[must_use]
    pub fn terms(&self) -> &[CompiledTerminationTerm] {
        &self.terms
    }

    /// Returns `true` when no termination terms are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.terms.is_empty()
    }

    /// Evaluates all compiled termination terms against `view`, returning `(terminated, truncated)`.
    pub fn compute(&self, view: &EnvView<'_>) -> Result<(Tensor<1, Bool>, Tensor<1, Bool>)> {
        let n = view.num_envs();
        let mut terminated: Option<Tensor<1, Bool>> = None;
        let mut truncated: Option<Tensor<1, Bool>> = None;

        for term in &self.terms {
            let mask = (term.func)(view)?;
            let [rows] = mask.dims();
            if rows != n {
                return Err(Error::ShapeMismatch {
                    context: "TerminationManager::compute term output",
                    expected: format!("[{n}] (`{}`)", term.name),
                    actual: format!("[{rows}]"),
                });
            }
            match term.kind {
                TerminationKind::Failure => {
                    terminated = Some(match terminated {
                        Some(acc) => acc.bool_or(mask),
                        None => mask,
                    });
                }
                TerminationKind::TimeOut => {
                    truncated = Some(match truncated {
                        Some(acc) => acc.bool_or(mask),
                        None => mask,
                    });
                }
            }
        }

        let all_false =
            || Tensor::<1, Bool>::from_data(TensorData::new(vec![false; n], [n]), view.device);
        let terminated = terminated.unwrap_or_else(all_false);
        let truncated = truncated.unwrap_or_else(all_false);
        Ok((terminated, truncated))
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
    use burn::tensor::Device;
    use surprise_random::Key;

    #[test]
    fn termination_manager_separates_failure_and_timeout_and_rejects_duplicates() -> Result<()> {
        let d = Device::flex();
        let model = Model::new()?;
        let actions = ActionManager::compile(&ActionManagerCfg::model_default(), &model, &d)?;
        let commands = CommandManager::new();
        let kin = Kinematics::new(&model, &d)?;
        let state = EnvState {
            qpos: Tensor::zeros([3, model.qpos()], &d),
            qvel: Tensor::zeros([3, model.qvel()], &d),
            warm: Tensor::zeros([3, model.qvel()], &d),
            previous: Tensor::zeros([3, model.num_actions()], &d),
            friction: Tensor::ones([3], &d),
            com: Tensor::zeros([3, 3], &d),
            bias: Tensor::zeros([3, model.joints()], &d),
            terrain_tiles: vec![0; 3],
            steps: vec![0, 5, 10],
        };
        let act = Tensor::zeros([3, actions.action_dim()], &d);
        let ctrl = Tensor::zeros([3, actions.num_actuators()], &d);

        let mut mgr = TerminationManager::new(vec![CompiledTerminationTerm {
            name: "fall".into(),
            kind: TerminationKind::Failure,
            func: Arc::new(|v| {
                Ok(Tensor::<1, Bool>::from_data(
                    TensorData::new(vec![true, false, false], [v.num_envs()]),
                    v.device,
                ))
            }),
        }])?;
        assert!(matches!(
            mgr.add_term(CompiledTerminationTerm {
                name: "fall".into(),
                kind: TerminationKind::Failure,
                func: Arc::new(|v| {
                    Ok(Tensor::<1, Bool>::from_data(
                        TensorData::new(vec![false; v.num_envs()], [v.num_envs()]),
                        v.device,
                    ))
                }),
            }),
            Err(Error::DuplicateName {
                kind: "termination term",
                ..
            })
        ));
        mgr.add_term(CompiledTerminationTerm {
            name: "timeout".into(),
            kind: TerminationKind::TimeOut,
            func: Arc::new(|v| {
                let flags: Vec<bool> = v
                    .next
                    .steps
                    .iter()
                    .map(|&s| s >= v.max_episode_steps)
                    .collect();
                Ok(Tensor::<1, Bool>::from_data(
                    TensorData::new(flags, [v.num_envs()]),
                    v.device,
                ))
            }),
        })?;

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
        let term_vec = terminated.try_into_data()?.try_into_vec_as::<bool>()?;
        let trunc_vec = truncated.try_into_data()?.try_into_vec_as::<bool>()?;
        assert_eq!(term_vec, vec![true, false, false]);
        assert_eq!(trunc_vec, vec![false, false, true]);
        Ok(())
    }
}
