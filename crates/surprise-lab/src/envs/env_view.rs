//! Per-step read-only environment view (`EnvView`) with lazy `OnceCell` caches.
//!
//! Passed to every compiled observation, reward, and termination closure so shared
//! expensive intermediates (torso collision clearance, action-rate squared, Metal
//! forward kinematics, or pure-Burn kinematics) are computed at most once per step.

use crate::assets::model::Model;
use crate::envs::env_state::EnvState;
use crate::envs::vec_env::Mode;
use crate::error::{Error, Result};
use crate::managers::action_manager::ActionManager;
use crate::managers::command_manager::{CommandManager, CommandTerm};
use crate::managers::observation_manager::TerrainSampler;
use crate::sensors::ray_caster::{RayCasterCameraData, RayCasterData};
use crate::sensors::sensor_manager::{ContactReading, ImuReading, SensorReadings};
use crate::utils::geometry::{ChainStep, Kinematics, cat, conjugate, cross, gravity, part, rotate};
use burn::tensor::{Device, Int, Tensor, TensorData};
use std::cell::OnceCell;
use std::sync::Arc;
use surprise_kernel::random::Key;

/// Thread-safe cache of detached, non-autodiff per-step intermediates (terrain lookups,
/// sole-edge cut-off grids, winning 3D obstacle columns) computed during `step_diff` and reused
/// verbatim during `step_vjp` so backward replay skips redundant detached terrain queries.
#[derive(Clone, Default)]
pub struct DetachedStepCache {
    entries: std::collections::BTreeMap<std::any::TypeId, Arc<dyn std::any::Any + Send + Sync>>,
}

/// Batched rigid-body forward kinematics tensors produced by `ForestEngine::kinematics`
/// or injected as autodiff leaves during `step_vjp` / `obs_vjp`.
#[derive(Clone)]
pub struct KinematicsLeaves {
    /// World-frame body positions `[N, nb, 3]`.
    pub xpos: Tensor<3>,
    /// World-frame body unit quaternions `[N, nb, 4]` (`wxyz`).
    pub xquat: Tensor<3>,
    /// Spatial body velocities `[N, nb, 6]` (`[ang_vel(3), lin_vel_at_root_com(3)]`).
    pub cvel: Tensor<3>,
    /// Subtree center-of-mass world positions `[N, nb, 3]`.
    pub subtree_com: Tensor<3>,
}

/// Precompiled upper-body / torso collision primitive for floor clearance evaluation.
///
/// Shared by both `mdp::rewards::torso_clearance_penalty` and
/// `mdp::terminations::torso_clearance`.
pub struct ClearanceTarget {
    body: usize,
    chain: Vec<ChainStep>,
    center: Tensor<2>,
    axes: [Tensor<2>; 3],
    radius: f32,
}

/// Compiles all [`Model::clearance_boxes`] into device-resident [`ClearanceTarget`] entries.
#[must_use]
pub fn compile_clearance_targets(model: &Model, device: &Device) -> Vec<ClearanceTarget> {
    let param = |xs: &[f64]| {
        Tensor::from_data(
            TensorData::new(xs.iter().map(|&x| x as f32).collect(), [1, xs.len()]),
            device,
        )
    };
    model
        .clearance_boxes
        .iter()
        .map(|cb| ClearanceTarget {
            body: cb.body,
            chain: Kinematics::chain(model, cb.body, device),
            center: param(&cb.center),
            axes: [param(&cb.axes[0]), param(&cb.axes[1]), param(&cb.axes[2])],
            radius: cb.radius as f32,
        })
        .collect()
}

fn eval_target_clearance(pos: &Tensor<2>, q: &Tensor<2>, target: &ClearanceTarget) -> Tensor<1> {
    // Third row of R_body in local coordinates: R^T * [0, 0, +1] = -gravity(q).
    let rz = -gravity(q);
    let cz = (rz.clone() * target.center.clone()).sum_dim(1);
    let mut ext = ((rz.clone() * target.axes[0].clone()).sum_dim(1).square() + 1e-10).sqrt();
    ext = ext + ((rz.clone() * target.axes[1].clone()).sum_dim(1).square() + 1e-10).sqrt();
    ext = ext + ((rz * target.axes[2].clone()).sum_dim(1).square() + 1e-10).sqrt();
    (part(pos, 2, 1) + cz - ext - target.radius).squeeze_dim(1)
}

/// Evaluates minimum world-Z clearance `[N]` across all compiled `targets`.
///
/// Returns `None` when `targets` is empty.
#[must_use]
pub fn eval_clearance(qpos: &Tensor<2>, targets: &[ClearanceTarget]) -> Option<Tensor<1>> {
    if targets.is_empty() {
        return None;
    }
    let mut min_z: Option<Tensor<1>> = None;
    for target in targets {
        let (pos, q) = Kinematics::eval_chain(qpos, &target.chain);
        let z = eval_target_clearance(&pos, &q, target);
        min_z = Some(match min_z {
            Some(prev) => prev.min_pair(z),
            None => z,
        });
    }
    min_z
}

/// Per-step read-only view over environment state, commands, sensors, actions, and kinematics.
///
/// Lazy `OnceCell` caches guarantee that shared intermediates (`torso_clearance`,
/// `action_rate_sq`, forward kinematics) are evaluated at most once per step regardless of
/// how many observation, reward, or termination terms request them.
pub struct EnvView<'a> {
    pub model: &'a Model,
    pub device: &'a Device,
    pub mode: Mode,
    pub dt: f64,
    pub max_episode_steps: u32,
    pub prev: &'a EnvState,
    pub next: &'a EnvState,
    pub action: &'a Tensor<2>,
    pub ctrl: &'a Tensor<2>,
    pub actions: &'a ActionManager,
    pub commands: &'a CommandManager,
    pub sensors: Option<&'a SensorReadings>,
    pub terrain: Option<&'a TerrainSampler>,
    pub obs_key: Key,
    pub clearance_targets: &'a [ClearanceTarget],
    pub forest: Option<&'a Arc<surprise_engine::ForestEngine>>,
    pub fk_leaves: Option<&'a KinematicsLeaves>,
    pub kin: &'a Kinematics,
    /// `true` when `next` holds the post-physics state prior to `commands.step()`
    /// (reward / termination evaluation in `finish_step` and `step_vjp`), and `false`
    /// when `prev` and `next` share the same step and command frame.
    pub is_post_step: bool,
    clearance_cache: OnceCell<Option<Tensor<1>>>,
    action_rate_sq_cache: OnceCell<Tensor<1>>,
    raw_fk_cache: OnceCell<KinematicsLeaves>,
    burn_bodies_cache: OnceCell<Tensor<3>>,
    step_cache:
        std::cell::RefCell<std::collections::BTreeMap<std::any::TypeId, Box<dyn std::any::Any>>>,
    detached_cache: std::cell::RefCell<DetachedStepCache>,
}

impl<'a> EnvView<'a> {
    /// Constructs a fresh per-step [`EnvView`] with empty lazy caches (`is_post_step = false`).
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn new(
        model: &'a Model,
        device: &'a Device,
        mode: Mode,
        dt: f64,
        max_episode_steps: u32,
        prev: &'a EnvState,
        next: &'a EnvState,
        action: &'a Tensor<2>,
        ctrl: &'a Tensor<2>,
        actions: &'a ActionManager,
        commands: &'a CommandManager,
        sensors: Option<&'a SensorReadings>,
        terrain: Option<&'a TerrainSampler>,
        obs_key: Key,
        clearance_targets: &'a [ClearanceTarget],
        forest: Option<&'a Arc<surprise_engine::ForestEngine>>,
        fk_leaves: Option<&'a KinematicsLeaves>,
        kin: &'a Kinematics,
    ) -> Self {
        Self {
            model,
            device,
            mode,
            dt,
            max_episode_steps,
            prev,
            next,
            action,
            ctrl,
            actions,
            commands,
            sensors,
            terrain,
            obs_key,
            clearance_targets,
            forest,
            fk_leaves,
            kin,
            is_post_step: false,
            clearance_cache: OnceCell::new(),
            action_rate_sq_cache: OnceCell::new(),
            raw_fk_cache: OnceCell::new(),
            burn_bodies_cache: OnceCell::new(),
            step_cache: std::cell::RefCell::new(std::collections::BTreeMap::new()),
            detached_cache: std::cell::RefCell::new(DetachedStepCache::default()),
        }
    }

    /// Sets [`Self::is_post_step`] in builder style.
    #[must_use]
    pub fn with_post_step(mut self, is_post_step: bool) -> Self {
        self.is_post_step = is_post_step;
        self
    }

    /// Attaches a pre-populated [`DetachedStepCache`] (for example from `step_diff`'s tape
    /// into `step_vjp`'s reward view) so detached terrain intermediates are reused verbatim.
    #[must_use]
    pub fn with_detached_cache(mut self, cache: DetachedStepCache) -> Self {
        self.detached_cache = std::cell::RefCell::new(cache);
        self
    }

    /// Extracts all detached intermediates cached on this view so the caller can store them
    /// in a BPTT tape and pass them back into `step_vjp`.
    #[must_use]
    pub fn take_detached_cache(&mut self) -> DetachedStepCache {
        std::mem::take(self.detached_cache.get_mut())
    }

    /// Lazily computes and caches a detached, non-autodiff step-scoped intermediate so both
    /// independent terms on this step and the subsequent `step_vjp` replay share one evaluation.
    ///
    /// Callers must only store detached (`without_autodiff`) tensors in `T`.
    pub fn get_or_try_detached_cache<T: Clone + Send + Sync + 'static, F>(
        &self,
        init: F,
    ) -> Result<T>
    where
        F: FnOnce() -> Result<T>,
    {
        let tid = std::any::TypeId::of::<T>();
        if let Some(existing) = self.detached_cache.borrow().entries.get(&tid)
            && let Some(val) = existing.downcast_ref::<T>()
        {
            return Ok(val.clone());
        }
        let val = init()?;
        self.detached_cache
            .borrow_mut()
            .entries
            .insert(tid, Arc::new(val.clone()));
        Ok(val)
    }

    /// Lazily computes and caches any plugin-defined step-scoped intermediate on this [`EnvView`],
    /// so independent `mdp` functions invoked on the same step share one tensor/autograd evaluation.
    pub fn get_or_try_cache<T: Clone + 'static, F>(&self, init: F) -> Result<T>
    where
        F: FnOnce() -> Result<T>,
    {
        let tid = std::any::TypeId::of::<T>();
        if let Some(existing) = self.step_cache.borrow().get(&tid)
            && let Some(val) = existing.downcast_ref::<T>()
        {
            return Ok(val.clone());
        }
        let val = init()?;
        self.step_cache
            .borrow_mut()
            .insert(tid, Box::new(val.clone()));
        Ok(val)
    }

    /// Number of parallel environments in this step batch.
    #[must_use]
    pub fn num_envs(&self) -> usize {
        self.next.num_envs()
    }

    /// Retrieves a typed command term by `name` from [`Self::commands`].
    pub fn command<T: CommandTerm + 'static>(&self, name: &str) -> Result<&T> {
        self.commands.get::<T>(name)
    }

    /// Retrieves the first command term of concrete type `T` from [`Self::commands`].
    #[must_use]
    pub fn first_command<T: CommandTerm + 'static>(&self) -> Option<&T> {
        self.commands.first_of_type::<T>().map(|(_, term)| term)
    }

    /// Lazily cached minimum world-Z clearance `[N]` across [`Self::clearance_targets`].
    ///
    /// Reuses [`Self::kinematics_leaves`] when available instead of re-evaluating pure-Burn
    /// kinematic chains per box, falling back to [`eval_clearance`] otherwise.
    #[must_use]
    pub fn torso_clearance(&self) -> Option<Tensor<1>> {
        self.clearance_cache
            .get_or_init(|| {
                if self.clearance_targets.is_empty() {
                    return None;
                }
                if let Some(fk) = self.kinematics_leaves().ok().flatten() {
                    let mut min_z: Option<Tensor<1>> = None;
                    for target in self.clearance_targets {
                        let idx = target.body + 1;
                        let pos = fk
                            .xpos
                            .clone()
                            .slice_dim(1, idx..idx + 1)
                            .squeeze_dim::<2>(1);
                        let q = fk
                            .xquat
                            .clone()
                            .slice_dim(1, idx..idx + 1)
                            .squeeze_dim::<2>(1);
                        let z = eval_target_clearance(&pos, &q, target);
                        min_z = Some(match min_z {
                            Some(prev) => prev.min_pair(z),
                            None => z,
                        });
                    }
                    min_z
                } else {
                    eval_clearance(&self.next.qpos, self.clearance_targets)
                }
            })
            .clone()
    }

    /// Extracts cached forward kinematics leaves so a subsequent [`EnvView`] on the same physics
    /// state can reuse them without re-running `ForestEngine::kinematics`.
    #[must_use]
    pub fn take_kinematics_leaves(&mut self) -> Option<KinematicsLeaves> {
        self.raw_fk_cache.take().or_else(|| self.fk_leaves.cloned())
    }

    /// Returns world-frame torso position `[N, 3]` and unit orientation quaternion `[N, 4]` (`wxyz`).
    ///
    /// Reuses [`Self::kinematics_leaves`] when available, falling back to
    /// [`Kinematics::torso_pose`] otherwise.
    pub fn torso_pose(&self) -> Result<(Tensor<2>, Tensor<2>)> {
        if let Some(fk) = self.kinematics_leaves()? {
            let idx = self.model.torso + 1;
            let pos = fk
                .xpos
                .clone()
                .slice_dim(1, idx..idx + 1)
                .squeeze_dim::<2>(1);
            let ori = fk
                .xquat
                .clone()
                .slice_dim(1, idx..idx + 1)
                .squeeze_dim::<2>(1);
            return Ok((pos, ori));
        }
        Ok(self.kin.torso_pose(&self.next.qpos))
    }

    pub fn torso_ang_vel_body(&self) -> Result<Tensor<2>> {
        if let Some(fk) = self.kinematics_leaves()? {
            let idx = self.model.torso + 1;
            let q = fk
                .xquat
                .clone()
                .slice_dim(1, idx..idx + 1)
                .squeeze_dim::<2>(1);
            let w_world = part(
                &fk.cvel
                    .clone()
                    .slice_dim(1, idx..idx + 1)
                    .squeeze_dim::<2>(1),
                0,
                3,
            );
            return Ok(rotate(&conjugate(&q), &w_world));
        }
        Ok(self
            .kin
            .torso_ang_vel_body(&self.next.qpos, &self.next.qvel))
    }

    /// Lazily cached per-world squared action delta `sum_j (a_t - a_{t-1})^2` (`[N]`).
    #[must_use]
    pub fn action_rate_sq(&self) -> Tensor<1> {
        self.action_rate_sq_cache
            .get_or_init(|| {
                (self.action.clone() - self.prev.previous.clone())
                    .square()
                    .sum_dim(1)
                    .squeeze_dim(1)
            })
            .clone()
    }

    /// Returns rigid-body kinematics leaves `[N, nb, ...]` when available.
    ///
    /// Prefers pre-injected `self.fk_leaves` (used during differentiable `step_vjp` / `obs_vjp`),
    /// otherwise lazily runs `ForestEngine::kinematics` once when `next.qpos`/`next.qvel` are
    /// non-tracked, or returns `Ok(None)` so callers can fall back to pure-Burn kinematics.
    pub fn kinematics_leaves(&self) -> Result<Option<&KinematicsLeaves>> {
        if let Some(leaves) = self.fk_leaves {
            return Ok(Some(leaves));
        }
        if let Some(cached) = self.raw_fk_cache.get() {
            return Ok(Some(cached));
        }
        if let Some(forest) = self.forest
            && !self.next.qpos.is_tracked()
            && !self.next.qvel.is_tracked()
        {
            let phys = surprise_engine::State {
                qpos: self.next.qpos.clone().inner(),
                qvel: self.next.qvel.clone().inner(),
                warm: self.next.warm.clone().inner(),
            };
            let domain = surprise_engine::Domain {
                friction: self.next.friction.clone().inner(),
                com: self.next.com.clone().inner(),
            };
            let k = forest
                .kinematics(&phys, &domain)
                .map_err(|err| Error::Backend(Box::new(err)))?;
            let leaves = KinematicsLeaves {
                xpos: k.xpos,
                xquat: k.xquat,
                cvel: k.cvel,
                subtree_com: k.subtree_com,
            };
            let _ = self.raw_fk_cache.set(leaves);
            return Ok(self.raw_fk_cache.get());
        }
        Ok(None)
    }

    /// Returns tracked body states `[N, B, 13]` (`[pos(3), quat(4), lin_vel(3), ang_vel(3)]`).
    ///
    /// When [`Self::kinematics_leaves`] is `Some`, selects `tracked_ids` and transforms spatial
    /// velocities identically to `ForestEngine::kinematics_vjp`. Otherwise computes and caches
    /// pure-Burn [`Kinematics::bodies`].
    pub fn tracked_bodies(&self, tracked_ids: &Tensor<1, Int>) -> Result<Tensor<3>> {
        if let Some(fk) = self.kinematics_leaves()? {
            let root_com = fk.subtree_com.clone().slice_dim(1, 1..2);
            let pos = fk.xpos.clone().select(1, tracked_ids.clone());
            let q = fk.xquat.clone().select(1, tracked_ids.clone());
            let cvel = fk.cvel.clone().select(1, tracked_ids.clone());
            let w = part(&cvel, 0, 3);
            let v = part(&cvel, 3, 3) - cross(&(pos.clone() - root_com), &w);
            return Ok(cat(vec![pos, q, v, w]));
        }
        Ok(self
            .burn_bodies_cache
            .get_or_init(|| self.kin.bodies(&self.next.qpos, &self.next.qvel))
            .clone())
    }

    /// Looks up a named contact sensor reading (or default `"contact_feet"` / first entry).
    #[must_use]
    pub fn sensor_contact(&self, name: Option<&str>) -> Option<&ContactReading> {
        self.sensors.and_then(|s| s.contact(name))
    }

    /// Looks up a named IMU sensor reading (or default `"imu"` / first entry).
    #[must_use]
    pub fn sensor_imu(&self, name: Option<&str>) -> Option<&ImuReading> {
        self.sensors.and_then(|s| s.imu(name))
    }

    /// Looks up a named height-scan sensor reading (or default `"height_scan"` / first entry).
    #[must_use]
    pub fn sensor_height_scan(&self, name: Option<&str>) -> Option<&Tensor<2>> {
        self.sensors.and_then(|s| s.height_scan(name))
    }

    #[must_use]
    pub fn sensor_ray_caster(&self, name: Option<&str>) -> Option<&RayCasterData> {
        self.sensors.and_then(|s| s.ray_caster(name))
    }

    #[must_use]
    pub fn sensor_ray_caster_camera(&self, name: Option<&str>) -> Option<&RayCasterCameraData> {
        self.sensors.and_then(|s| s.ray_caster_camera(name))
    }
}
