//! Polymorphic Isaac Lab-style command manager (`CommandManager` & `CommandTerm`).
//!
//! Decouples task-specific command generators (2D velocity targets, jump triggers,
//! motion-capture reference trajectories, custom goals) from the core environment loop.
//! Supports opaque snapshots (`CommandSnapshot`) so differentiable BPTT rollouts can
//! replay exact historical command state during `step_vjp` and `obs_vjp`.

use crate::assets::model::Model;
use crate::envs::env_state::EnvState;
use crate::envs::vec_env::Mode;
use crate::error::{Error, Result};
use crate::managers::metrics_manager::{DeferredMetrics, MetricsManager};
use burn::tensor::{Bool, Device, Tensor};
use std::any::Any;
use std::collections::BTreeMap;
use surprise_kernel::random::Key;

/// Opaque thread-safe snapshot of a [`CommandTerm`]'s internal state for BPTT tape replay.
pub type CommandSnapshot = Box<dyn Any + Send + Sync>;

/// Optional initial `(qpos, qvel)` pose override returned by a [`CommandTerm`] on reset
/// (e.g., motion-tracking reference frame initialization).
#[derive(Clone)]
pub struct CommandResetPose {
    /// Initial generalized positions `[N, nq]`.
    pub qpos: Tensor<2>,
    /// Initial generalized velocities `[N, nv]`.
    pub qvel: Tensor<2>,
}

/// Polymorphic command generator managed by [`CommandManager`].
pub trait CommandTerm: Send + Sync {
    /// Downcast hook for immutable typed access via [`CommandManager::get`].
    fn as_any(&self) -> &dyn Any;

    /// Downcast hook for mutable typed access via [`CommandManager::get_mut`].
    fn as_any_mut(&mut self) -> &mut dyn Any;

    /// Resets command state for all `num_envs` parallel worlds, optionally returning a
    /// reset pose override.
    #[allow(clippy::too_many_arguments)]
    fn reset_all(
        &mut self,
        num_envs: usize,
        model: &Model,
        mode: Mode,
        scale: f32,
        key: Key,
        device: &Device,
    ) -> Result<Option<CommandResetPose>>;

    /// Resets command state only for worlds where `mask` / `done_vec` is `true`, optionally
    /// returning a full-batch pose override to be spliced by the caller on `mask`.
    #[allow(clippy::too_many_arguments)]
    fn reset_masked(
        &mut self,
        mask: &Tensor<1, Bool>,
        done_vec: &[bool],
        model: &Model,
        mode: Mode,
        scale: f32,
        key: Key,
        device: &Device,
    ) -> Result<Option<CommandResetPose>>;

    /// Advances command state by one control step (e.g., periodic resampling or frame advance).
    fn step(
        &mut self,
        done: &Tensor<1, Bool>,
        mode: Mode,
        scale: f32,
        key: Key,
        device: &Device,
    ) -> Result<()>;

    /// Advances command state by one control step with read-only access to peer command tensors
    /// captured before the tick (e.g., velocity-adaptive gait phase frequency).
    fn step_with_commands(
        &mut self,
        done: &Tensor<1, Bool>,
        mode: Mode,
        scale: f32,
        key: Key,
        device: &Device,
        _peer_commands: &BTreeMap<String, Tensor<2>>,
    ) -> Result<()> {
        self.step(done, mode, scale, key, device)
    }

    /// Synchronizes command-owned world-frame references (e.g., integrated heading / carrot anchor)
    /// against the freshly reset robot pose `qpos` (`mask == None` syncs all worlds).
    fn sync_post_reset(
        &mut self,
        _qpos: &Tensor<2>,
        _mask: Option<&Tensor<1, Bool>>,
    ) -> Result<()> {
        Ok(())
    }

    /// Advances command state by one control step with post-step robot pose `qpos` and `dt`.
    #[allow(clippy::too_many_arguments)]
    fn step_with_state(
        &mut self,
        done: &Tensor<1, Bool>,
        mode: Mode,
        scale: f32,
        key: Key,
        device: &Device,
        peer_commands: &BTreeMap<String, Tensor<2>>,
        _qpos: &Tensor<2>,
        _dt: f64,
    ) -> Result<()> {
        self.step_with_commands(done, mode, scale, key, device, peer_commands)
    }

    /// Captures an opaque snapshot of the term's current state.
    fn snapshot(&self) -> CommandSnapshot;

    /// Clones this command term restored to a previously captured [`CommandSnapshot`].
    fn clone_with_snapshot(&self, snapshot: &CommandSnapshot) -> Result<Box<dyn CommandTerm>>;

    /// Returns `true` when this command term supports zero-sync pure-GPU splicing from a
    /// previously captured [`CommandSnapshot`] via [`Self::splice_from_snapshot`].
    fn supports_gpu_splice(&self) -> bool {
        false
    }

    /// Splices reset worlds (`mask == true`) from `snapshot` directly on `device` without host
    /// readbacks. Returns `Ok(true)` if spliced, or `Ok(false)` when unsupported.
    fn splice_from_snapshot(
        &mut self,
        _mask: &Tensor<1, Bool>,
        _snapshot: &CommandSnapshot,
        _device: &Device,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Optional primary command tensor `[N, C]` exposed directly to observation/reward terms.
    fn command_tensor(&self) -> Option<Tensor<2>> {
        None
    }

    /// Optional zero-gradient diagnostic metrics hook invoked after each rollout step.
    fn record_metrics(
        &self,
        _state: &EnvState,
        _active_mask: Option<&Tensor<1, Bool>>,
        _metrics: &MetricsManager,
        _deferred: &mut DeferredMetrics,
    ) {
    }
}

/// Ordered collection of named [`CommandTerm`] instances owned by an environment.
#[derive(Default)]
pub struct CommandManager {
    terms: BTreeMap<String, Box<dyn CommandTerm>>,
}

impl CommandManager {
    /// Creates an empty [`CommandManager`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            terms: BTreeMap::new(),
        }
    }

    /// Inserts or replaces a named [`CommandTerm`], returning any previous term under `name`.
    pub fn insert(
        &mut self,
        name: impl Into<String>,
        term: Box<dyn CommandTerm>,
    ) -> Option<Box<dyn CommandTerm>> {
        self.terms.insert(name.into(), term)
    }

    /// Returns `true` when no command terms are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.terms.is_empty()
    }

    /// Number of registered command terms.
    #[must_use]
    pub fn len(&self) -> usize {
        self.terms.len()
    }

    /// Deterministic sorted iterator over registered command term names.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.terms.keys().map(String::as_str)
    }

    /// Returns `true` if a command term with `name` is registered.
    #[must_use]
    pub fn contains(&self, name: &str) -> bool {
        self.terms.contains_key(name)
    }

    /// Returns a dynamic reference to a named command term, if present.
    #[must_use]
    pub fn get_dyn(&self, name: &str) -> Option<&dyn CommandTerm> {
        self.terms.get(name).map(Box::as_ref)
    }

    /// Returns the primary command tensor for `name`, if present and provided by the term.
    #[must_use]
    pub fn command_tensor(&self, name: &str) -> Option<Tensor<2>> {
        self.terms.get(name).and_then(|t| t.command_tensor())
    }

    /// Retrieves an immutable typed reference to the named command term.
    ///
    /// Returns [`Error::InvalidConfig`] when `name` is missing or has a different concrete type.
    pub fn get<T: CommandTerm + 'static>(&self, name: &str) -> Result<&T> {
        let term = self.terms.get(name).ok_or_else(|| Error::InvalidConfig {
            field: "commands",
            reason: format!("missing command term `{name}`"),
        })?;
        term.as_any()
            .downcast_ref::<T>()
            .ok_or_else(|| Error::InvalidConfig {
                field: "commands",
                reason: format!(
                    "command term `{name}` does not match expected type `{}`",
                    std::any::type_name::<T>()
                ),
            })
    }

    /// Retrieves a mutable typed reference to the named command term.
    ///
    /// Returns [`Error::InvalidConfig`] when `name` is missing or has a different concrete type.
    pub fn get_mut<T: CommandTerm + 'static>(&mut self, name: &str) -> Result<&mut T> {
        let term = self
            .terms
            .get_mut(name)
            .ok_or_else(|| Error::InvalidConfig {
                field: "commands",
                reason: format!("missing command term `{name}`"),
            })?;
        term.as_any_mut()
            .downcast_mut::<T>()
            .ok_or_else(|| Error::InvalidConfig {
                field: "commands",
                reason: format!(
                    "command term `{name}` does not match expected type `{}`",
                    std::any::type_name::<T>()
                ),
            })
    }

    /// Returns the first registered command term matching concrete type `T`, along with its name.
    #[must_use]
    pub fn first_of_type<T: CommandTerm + 'static>(&self) -> Option<(&str, &T)> {
        self.terms.iter().find_map(|(name, term)| {
            term.as_any()
                .downcast_ref::<T>()
                .map(|t| (name.as_str(), t))
        })
    }

    /// Returns a mutable reference to the first registered command term matching concrete type `T`.
    #[must_use]
    pub fn first_of_type_mut<T: CommandTerm + 'static>(&mut self) -> Option<(&str, &mut T)> {
        self.terms.iter_mut().find_map(|(name, term)| {
            term.as_any_mut()
                .downcast_mut::<T>()
                .map(|t| (name.as_str(), t))
        })
    }

    /// Resets every registered command term for all `num_envs` worlds.
    ///
    /// Returns a [`CommandResetPose`] if a command term supplies an initial pose override.
    #[allow(clippy::too_many_arguments)]
    pub fn reset_all(
        &mut self,
        num_envs: usize,
        model: &Model,
        mode: Mode,
        scale: f32,
        key: Key,
        device: &Device,
    ) -> Result<Option<CommandResetPose>> {
        let mut pose_override = None;
        for (idx, term) in self.terms.values_mut().enumerate() {
            let term_key = key.child(u32::try_from(idx)?);
            if let Some(pose) = term.reset_all(num_envs, model, mode, scale, term_key, device)? {
                pose_override = Some(pose);
            }
        }
        Ok(pose_override)
    }

    /// Resets every registered command term on worlds where `mask` / `done_vec` is `true`.
    ///
    /// Returns a [`CommandResetPose`] if a command term supplies a pose override.
    #[allow(clippy::too_many_arguments)]
    pub fn reset_masked(
        &mut self,
        mask: &Tensor<1, Bool>,
        done_vec: &[bool],
        model: &Model,
        mode: Mode,
        scale: f32,
        key: Key,
        device: &Device,
    ) -> Result<Option<CommandResetPose>> {
        let mut pose_override = None;
        for (idx, term) in self.terms.values_mut().enumerate() {
            let term_key = key.child(u32::try_from(idx)?);
            if let Some(pose) =
                term.reset_masked(mask, done_vec, model, mode, scale, term_key, device)?
            {
                pose_override = Some(pose);
            }
        }
        Ok(pose_override)
    }

    /// Synchronizes world-frame command references against `qpos` after a full or masked reset.
    pub fn sync_post_reset(
        &mut self,
        qpos: &Tensor<2>,
        mask: Option<&Tensor<1, Bool>>,
    ) -> Result<()> {
        for term in self.terms.values_mut() {
            term.sync_post_reset(qpos, mask)?;
        }
        Ok(())
    }

    /// Advances every registered command term by one control step.
    pub fn step(
        &mut self,
        done: &Tensor<1, Bool>,
        mode: Mode,
        scale: f32,
        key: Key,
        device: &Device,
    ) -> Result<()> {
        let peer_commands: BTreeMap<String, Tensor<2>> = self
            .terms
            .iter()
            .filter_map(|(name, term)| term.command_tensor().map(|t| (name.clone(), t)))
            .collect();
        for (idx, term) in self.terms.values_mut().enumerate() {
            let term_key = key.child(u32::try_from(idx)?);
            term.step_with_commands(done, mode, scale, term_key, device, &peer_commands)?;
        }
        Ok(())
    }

    /// Advances every registered command term by one control step with post-step `qpos` and `dt`.
    #[allow(clippy::too_many_arguments)]
    pub fn step_with_state(
        &mut self,
        done: &Tensor<1, Bool>,
        mode: Mode,
        scale: f32,
        key: Key,
        device: &Device,
        qpos: &Tensor<2>,
        dt: f64,
    ) -> Result<()> {
        let peer_commands: BTreeMap<String, Tensor<2>> = self
            .terms
            .iter()
            .filter_map(|(name, term)| term.command_tensor().map(|t| (name.clone(), t)))
            .collect();
        for (idx, term) in self.terms.values_mut().enumerate() {
            let term_key = key.child(u32::try_from(idx)?);
            term.step_with_state(
                done,
                mode,
                scale,
                term_key,
                device,
                &peer_commands,
                qpos,
                dt,
            )?;
        }
        Ok(())
    }

    /// Captures snapshots for all registered command terms keyed by term name.
    #[must_use]
    pub fn snapshot(&self) -> BTreeMap<String, CommandSnapshot> {
        self.terms
            .iter()
            .map(|(name, term)| (name.clone(), term.snapshot()))
            .collect()
    }

    /// Reconstructs a [`CommandManager`] with every term restored to `snap`.
    pub fn at_snapshot(&self, snap: &BTreeMap<String, CommandSnapshot>) -> Result<Self> {
        let mut terms = BTreeMap::new();
        for (name, term) in &self.terms {
            let term_snap = snap.get(name).ok_or_else(|| Error::InvalidConfig {
                field: "commands.snapshot",
                reason: format!("missing snapshot for command term `{name}`"),
            })?;
            terms.insert(name.clone(), term.clone_with_snapshot(term_snap)?);
        }
        Ok(Self { terms })
    }

    /// Returns `true` when every registered command term supports zero-sync GPU snapshot splicing.
    #[must_use]
    pub fn supports_gpu_splice(&self) -> bool {
        self.terms.values().all(|term| term.supports_gpu_splice())
    }

    /// Splices reset worlds (`mask == true`) for every registered command term from `snap`
    /// directly on `device` without host readbacks.
    pub fn splice_from_snapshot(
        &mut self,
        mask: &Tensor<1, Bool>,
        snap: &BTreeMap<String, CommandSnapshot>,
        device: &Device,
    ) -> Result<()> {
        for (name, term) in &mut self.terms {
            let term_snap = snap.get(name).ok_or_else(|| Error::InvalidConfig {
                field: "commands.snapshot",
                reason: format!("missing snapshot for command term `{name}`"),
            })?;
            if !term.splice_from_snapshot(mask, term_snap, device)? {
                return Err(Error::InvalidConfig {
                    field: "commands.splice_from_snapshot",
                    reason: format!("command term `{name}` does not support GPU snapshot splice"),
                });
            }
        }
        Ok(())
    }

    /// Invokes [`CommandTerm::record_metrics`] on every registered command term.
    pub fn record_metrics(
        &self,
        state: &EnvState,
        active_mask: Option<&Tensor<1, Bool>>,
        metrics: &MetricsManager,
        deferred: &mut DeferredMetrics,
    ) {
        for term in self.terms.values() {
            term.record_metrics(state, active_mask, metrics, deferred);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone)]
    struct CounterCmd {
        value: i32,
    }

    impl CommandTerm for CounterCmd {
        fn as_any(&self) -> &dyn Any {
            self
        }

        fn as_any_mut(&mut self) -> &mut dyn Any {
            self
        }

        fn reset_all(
            &mut self,
            _num_envs: usize,
            _model: &Model,
            _mode: Mode,
            _scale: f32,
            _key: Key,
            _device: &Device,
        ) -> Result<Option<CommandResetPose>> {
            self.value = 10;
            Ok(None)
        }

        fn reset_masked(
            &mut self,
            _mask: &Tensor<1, Bool>,
            _done_vec: &[bool],
            _model: &Model,
            _mode: Mode,
            _scale: f32,
            _key: Key,
            _device: &Device,
        ) -> Result<Option<CommandResetPose>> {
            self.value += 100;
            Ok(None)
        }

        fn step(
            &mut self,
            _done: &Tensor<1, Bool>,
            _mode: Mode,
            _scale: f32,
            _key: Key,
            _device: &Device,
        ) -> Result<()> {
            self.value += 1;
            Ok(())
        }

        fn snapshot(&self) -> CommandSnapshot {
            Box::new(self.value)
        }

        fn clone_with_snapshot(&self, snapshot: &CommandSnapshot) -> Result<Box<dyn CommandTerm>> {
            let value = *snapshot
                .downcast_ref::<i32>()
                .ok_or_else(|| Error::InvalidConfig {
                    field: "commands.snapshot",
                    reason: "invalid CounterCmd snapshot type".into(),
                })?;
            Ok(Box::new(Self { value }))
        }
    }

    #[derive(Clone)]
    struct OtherCmd;

    impl CommandTerm for OtherCmd {
        fn as_any(&self) -> &dyn Any {
            self
        }

        fn as_any_mut(&mut self) -> &mut dyn Any {
            self
        }

        fn reset_all(
            &mut self,
            _num_envs: usize,
            _model: &Model,
            _mode: Mode,
            _scale: f32,
            _key: Key,
            _device: &Device,
        ) -> Result<Option<CommandResetPose>> {
            Ok(None)
        }

        fn reset_masked(
            &mut self,
            _mask: &Tensor<1, Bool>,
            _done_vec: &[bool],
            _model: &Model,
            _mode: Mode,
            _scale: f32,
            _key: Key,
            _device: &Device,
        ) -> Result<Option<CommandResetPose>> {
            Ok(None)
        }

        fn step(
            &mut self,
            _done: &Tensor<1, Bool>,
            _mode: Mode,
            _scale: f32,
            _key: Key,
            _device: &Device,
        ) -> Result<()> {
            Ok(())
        }

        fn snapshot(&self) -> CommandSnapshot {
            Box::new(())
        }

        fn clone_with_snapshot(&self, _snapshot: &CommandSnapshot) -> Result<Box<dyn CommandTerm>> {
            Ok(Box::new(Self))
        }
    }

    #[test]
    fn command_manager_typed_lookup_and_snapshot_roundtrip() -> Result<()> {
        let d = Device::flex();
        let model = Model::new()?;
        let mut mgr = CommandManager::new();
        assert!(mgr.is_empty());

        mgr.insert("counter", Box::new(CounterCmd { value: 0 }));
        mgr.insert("other", Box::new(OtherCmd));
        assert_eq!(mgr.len(), 2);
        assert!(mgr.contains("counter"));

        mgr.reset_all(2, &model, Mode::Eval, 1.0, Key::seed(1), &d)?;
        assert_eq!(mgr.get::<CounterCmd>("counter")?.value, 10);

        let snap = mgr.snapshot();
        let done = Tensor::<1, Bool>::from_data(
            burn::tensor::TensorData::new(vec![false, false], [2]),
            &d,
        );
        mgr.step(&done, Mode::Eval, 1.0, Key::seed(2), &d)?;
        assert_eq!(mgr.get::<CounterCmd>("counter")?.value, 11);

        let restored = mgr.at_snapshot(&snap)?;
        assert_eq!(restored.get::<CounterCmd>("counter")?.value, 10);
        assert_eq!(
            restored
                .first_of_type::<CounterCmd>()
                .map(|(n, c)| (n, c.value)),
            Some(("counter", 10))
        );

        assert!(matches!(
            mgr.get::<CounterCmd>("missing"),
            Err(Error::InvalidConfig {
                field: "commands",
                ..
            })
        ));
        assert!(matches!(
            mgr.get::<OtherCmd>("counter"),
            Err(Error::InvalidConfig {
                field: "commands",
                ..
            })
        ));
        Ok(())
    }
}
