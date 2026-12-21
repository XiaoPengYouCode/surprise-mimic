//! Fluent Rust builder API for [`ManagerBasedRlEnvCfg`] and its manager sub-configs.
//!
//! Provides ergonomic, chainable task authoring comparable to Isaac Lab / `mjlab` `@configclass`
//! definitions while keeping open `func + params` extensibility and boundary validation.

use crate::envs::manager_based_rl_env_cfg::{
    CommandManagerCfg, CommandTermCfg, EventManagerCfg, EventMode, EventTerm, EventTermCfg,
    ManagerBasedRlEnvCfg, ObsGroupCfg, ObsTermCfg, ObservationManagerCfg, RewardManagerCfg,
    RewardTermCfg, SimCfg, TerminationKind, TerminationManagerCfg, TerminationTermCfg,
};
use crate::error::Result;
use crate::managers::action_cfg::{
    ActionDelayCfg, ActionFilterCfg, ActionManagerCfg, ActionTerm, ActionTermCfg,
};
use crate::managers::curriculum_cfg::{CurriculumManagerCfg, CurriculumTerm, CurriculumTermCfg};
use crate::managers::metrics_cfg::{MetricKind, MetricTermCfg, MetricsManagerCfg};
use crate::scene::{ArticulationCfg, InteractiveSceneCfg, RigidObjectCfg};
use crate::sensors::{SensorKind, SensorManagerCfg, SensorTermCfg};
use crate::terrains::TerrainCfg;

/// Fluent builder for [`ObsGroupCfg`].
#[derive(Clone, Debug)]
pub struct ObsGroupBuilder {
    group: ObsGroupCfg,
}

impl ObsGroupBuilder {
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            group: ObsGroupCfg {
                name: name.into(),
                history_len: 1,
                enable_corruption: false,
                terms: Vec::new(),
            },
        }
    }

    #[must_use]
    pub const fn history_len(mut self, len: usize) -> Self {
        self.group.history_len = len;
        self
    }

    #[must_use]
    pub const fn corruption(mut self, enable: bool) -> Self {
        self.group.enable_corruption = enable;
        self
    }

    /// Appends an [`ObsTermCfg`] directly.
    #[must_use]
    pub fn term(mut self, cfg: ObsTermCfg) -> Self {
        self.group.terms.push(cfg);
        self
    }

    /// Appends an [`ObsTermCfg`] with uniform training noise amplitude `noise`.
    #[must_use]
    pub fn noisy_term(mut self, cfg: ObsTermCfg, noise: f32) -> Self {
        self.group.terms.push(cfg.with_noise(noise));
        self
    }

    /// Appends an [`ObsTermCfg`] with a post-processing scale factor.
    #[must_use]
    pub fn scaled_term(mut self, cfg: ObsTermCfg, scale: f32) -> Self {
        self.group.terms.push(cfg.with_scale(scale));
        self
    }

    /// Appends an [`ObsTermCfg`] clamped to `[lo, hi]`.
    #[must_use]
    pub fn clipped_term(mut self, cfg: ObsTermCfg, lo: f32, hi: f32) -> Self {
        self.group.terms.push(cfg.with_clip(lo, hi));
        self
    }

    /// Alias for [`Self::term`].
    #[must_use]
    pub fn term_cfg(mut self, cfg: ObsTermCfg) -> Self {
        self.group.terms.push(cfg);
        self
    }

    #[must_use]
    pub fn extend_terms(mut self, terms: impl IntoIterator<Item = ObsTermCfg>) -> Self {
        self.group.terms.extend(terms);
        self
    }

    #[must_use]
    pub fn build(self) -> ObsGroupCfg {
        self.group
    }
}

/// Fluent builder for [`RewardManagerCfg`].
#[derive(Clone, Debug, Default)]
pub struct RewardManagerBuilder {
    cfg: RewardManagerCfg,
}

impl RewardManagerBuilder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn from_cfg(cfg: RewardManagerCfg) -> Self {
        Self { cfg }
    }

    /// Upserts a declarative [`RewardTermCfg`].
    #[must_use]
    pub fn term(mut self, cfg: RewardTermCfg) -> Self {
        self.cfg.upsert(cfg);
        self
    }

    #[must_use]
    pub fn remove(mut self, name: &str) -> Self {
        self.cfg.remove(name);
        self
    }

    #[must_use]
    pub fn build(self) -> RewardManagerCfg {
        self.cfg
    }
}

/// Fluent builder for [`TerminationManagerCfg`].
#[derive(Clone, Debug, Default)]
pub struct TerminationManagerBuilder {
    cfg: TerminationManagerCfg,
}

impl TerminationManagerBuilder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn from_cfg(cfg: TerminationManagerCfg) -> Self {
        Self { cfg }
    }

    /// Upserts a declarative [`TerminationTermCfg`].
    #[must_use]
    pub fn term(mut self, cfg: TerminationTermCfg) -> Self {
        self.cfg.upsert(cfg);
        self
    }

    /// Upserts a [`TerminationKind::Failure`] term by `name`, `func`, and `params`.
    #[must_use]
    pub fn failure(
        mut self,
        name: impl Into<String>,
        func: impl Into<String>,
        params: serde_json::Value,
    ) -> Self {
        self.cfg.upsert(TerminationTermCfg::new(
            name,
            TerminationKind::Failure,
            func,
            params,
        ));
        self
    }

    /// Upserts a [`TerminationKind::TimeOut`] term by `name`, `func`, and `params`.
    #[must_use]
    pub fn timeout(
        mut self,
        name: impl Into<String>,
        func: impl Into<String>,
        params: serde_json::Value,
    ) -> Self {
        self.cfg.upsert(TerminationTermCfg::new(
            name,
            TerminationKind::TimeOut,
            func,
            params,
        ));
        self
    }

    #[must_use]
    pub fn remove(mut self, name: &str) -> Self {
        self.cfg.remove(name);
        self
    }

    #[must_use]
    pub fn build(self) -> TerminationManagerCfg {
        self.cfg
    }
}

/// Fluent builder for [`EventManagerCfg`].
#[derive(Clone, Debug, Default)]
pub struct EventManagerBuilder {
    cfg: EventManagerCfg,
}

impl EventManagerBuilder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn from_cfg(cfg: EventManagerCfg) -> Self {
        Self { cfg }
    }

    #[must_use]
    pub fn standard_reset_dr() -> Self {
        Self {
            cfg: EventManagerCfg::standard_reset_dr(),
        }
    }

    #[must_use]
    pub fn on_startup(mut self, name: impl Into<String>, term: EventTerm) -> Self {
        self.cfg
            .upsert(EventTermCfg::new(name, EventMode::Startup, term));
        self
    }

    #[must_use]
    pub fn on_reset(mut self, name: impl Into<String>, term: EventTerm) -> Self {
        self.cfg
            .upsert(EventTermCfg::new(name, EventMode::Reset, term));
        self
    }

    /// Upserts a reset-time event preserved during evaluation / playback (`preserve_on_play = true`).
    #[must_use]
    pub fn on_reset_preserve_on_play(mut self, name: impl Into<String>, term: EventTerm) -> Self {
        self.cfg
            .upsert(EventTermCfg::new(name, EventMode::Reset, term).with_preserve_on_play(true));
        self
    }

    #[must_use]
    pub fn on_interval(
        mut self,
        name: impl Into<String>,
        prob_per_step: f32,
        term: EventTerm,
    ) -> Self {
        self.cfg.upsert(EventTermCfg::new(
            name,
            EventMode::Interval { prob_per_step },
            term,
        ));
        self
    }

    #[must_use]
    pub fn remove(mut self, name: &str) -> Self {
        self.cfg.remove(name);
        self
    }

    #[must_use]
    pub fn build(self) -> EventManagerCfg {
        self.cfg
    }
}

/// Fluent builder for [`ManagerBasedRlEnvCfg`].
#[derive(Clone, Debug)]
pub struct EnvCfgBuilder {
    cfg: ManagerBasedRlEnvCfg,
}

impl EnvCfgBuilder {
    /// Starts a new environment configuration with clean defaults for `task_id`.
    #[must_use]
    pub fn new(task_id: impl Into<String>) -> Self {
        Self {
            cfg: ManagerBasedRlEnvCfg {
                task_id: task_id.into(),
                sim: SimCfg::default(),
                scene: InteractiveSceneCfg::default(),
                terrain: TerrainCfg::Plane,
                actions: ActionManagerCfg::model_default(),
                sensors: SensorManagerCfg::default(),
                observations: ObservationManagerCfg::default(),
                commands: CommandManagerCfg::default(),
                events: EventManagerCfg::default(),
                rewards: RewardManagerCfg::default(),
                terminations: TerminationManagerCfg::default(),
                curriculum: CurriculumManagerCfg::default(),
                metrics: MetricsManagerCfg::default(),
            },
        }
    }

    /// Starts a builder cloned from an existing [`ManagerBasedRlEnvCfg`] preset.
    #[must_use]
    pub fn from_cfg(cfg: ManagerBasedRlEnvCfg) -> Self {
        Self { cfg }
    }

    #[must_use]
    pub fn task_id(mut self, task_id: impl Into<String>) -> Self {
        self.cfg.task_id = task_id.into();
        self
    }

    #[must_use]
    pub const fn sim(mut self, sim: SimCfg) -> Self {
        self.cfg.sim = sim;
        self
    }

    /// Sets the evaluation rollout horizon in control steps (`SimCfg::eval_horizon`).
    #[must_use]
    pub const fn eval_horizon(mut self, steps: usize) -> Self {
        self.cfg.sim.eval_horizon = Some(steps);
        self
    }

    /// Replaces the declarative [`InteractiveSceneCfg`].
    #[must_use]
    pub fn scene(mut self, scene: InteractiveSceneCfg) -> Self {
        self.cfg.scene = scene;
        self
    }

    /// Inserts or replaces an articulation in the scene by name.
    #[must_use]
    pub fn add_articulation(mut self, cfg: ArticulationCfg) -> Self {
        self.cfg.scene.upsert_articulation(cfg);
        self
    }

    /// Inserts or replaces a rigid object in the scene by name.
    #[must_use]
    pub fn add_rigid_object(mut self, cfg: RigidObjectCfg) -> Self {
        self.cfg.scene.upsert_rigid_object(cfg);
        self
    }

    #[must_use]
    pub fn terrain(mut self, terrain: TerrainCfg) -> Self {
        self.cfg.terrain = terrain;
        self
    }

    #[must_use]
    pub fn actions(mut self, actions: ActionManagerCfg) -> Self {
        self.cfg.actions = actions;
        self
    }

    #[must_use]
    pub fn action_term(mut self, name: impl Into<String>, term: ActionTerm) -> Self {
        self.cfg.actions.upsert(ActionTermCfg {
            name: name.into(),
            term,
        });
        self
    }

    #[must_use]
    pub const fn action_delay(mut self, delay: ActionDelayCfg) -> Self {
        self.cfg.actions.delay = delay;
        self
    }

    #[must_use]
    pub const fn action_filter(mut self, alpha: f32) -> Self {
        self.cfg.actions.filter = ActionFilterCfg { alpha };
        self
    }

    #[must_use]
    pub fn sensors(mut self, sensors: SensorManagerCfg) -> Self {
        self.cfg.sensors = sensors;
        self
    }

    #[must_use]
    pub fn sensor(mut self, name: impl Into<String>, kind: SensorKind) -> Self {
        self.cfg.sensors.upsert(SensorTermCfg {
            name: name.into(),
            kind,
        });
        self
    }

    #[must_use]
    pub fn commands(mut self, commands: CommandManagerCfg) -> Self {
        self.cfg.commands = commands;
        self
    }

    #[must_use]
    pub fn command(mut self, cfg: CommandTermCfg) -> Self {
        self.cfg.commands.upsert(cfg);
        self
    }

    #[must_use]
    pub fn remove_command(mut self, name: &str) -> Self {
        let _ = self.cfg.commands.remove(name);
        self
    }

    #[must_use]
    pub fn obs_group(mut self, group: ObsGroupCfg) -> Self {
        if let Some(slot) = self.cfg.observations.group_mut(&group.name) {
            *slot = group;
        } else {
            self.cfg.observations.groups.push(group);
        }
        self
    }

    #[must_use]
    pub const fn obs_corruption(mut self, enable: bool) -> Self {
        self.cfg.observations.enable_corruption = enable;
        self
    }

    /// Updates `history_len` on the matching observation group, if present.
    #[must_use]
    pub fn with_history_len(mut self, group_name: &str, len: usize) -> Self {
        if let Some(group) = self.cfg.observations.group_mut(group_name) {
            group.history_len = len;
        }
        self
    }

    #[must_use]
    pub fn events(mut self, events: EventManagerCfg) -> Self {
        self.cfg.events = events;
        self
    }

    #[must_use]
    pub fn event(mut self, cfg: EventTermCfg) -> Self {
        self.cfg.events.upsert(cfg);
        self
    }

    /// Removes an event term by `name`, if present.
    #[must_use]
    pub fn remove_event(mut self, name: &str) -> Self {
        let _ = self.cfg.events.remove(name);
        self
    }

    #[must_use]
    pub fn rewards(mut self, rewards: RewardManagerCfg) -> Self {
        self.cfg.rewards = rewards;
        self
    }

    #[must_use]
    pub fn reward(mut self, cfg: RewardTermCfg) -> Self {
        self.cfg.rewards.upsert(cfg);
        self
    }

    /// Removes a reward term by `name`, if present.
    #[must_use]
    pub fn remove_reward(mut self, name: &str) -> Self {
        let _ = self.cfg.rewards.remove(name);
        self
    }

    #[must_use]
    pub fn terminations(mut self, terminations: TerminationManagerCfg) -> Self {
        self.cfg.terminations = terminations;
        self
    }

    #[must_use]
    pub fn termination(mut self, cfg: TerminationTermCfg) -> Self {
        self.cfg.terminations.upsert(cfg);
        self
    }

    /// Removes a termination term by `name`, if present.
    #[must_use]
    pub fn remove_termination(mut self, name: &str) -> Self {
        let _ = self.cfg.terminations.remove(name);
        self
    }

    #[must_use]
    pub fn curriculum(mut self, curriculum: CurriculumManagerCfg) -> Self {
        self.cfg.curriculum = curriculum;
        self
    }

    #[must_use]
    pub fn curriculum_term(mut self, name: impl Into<String>, term: CurriculumTerm) -> Self {
        self.cfg.curriculum.upsert(CurriculumTermCfg {
            name: name.into(),
            term,
        });
        self
    }

    #[must_use]
    pub fn metrics(mut self, metrics: MetricsManagerCfg) -> Self {
        self.cfg.metrics = metrics;
        self
    }

    #[must_use]
    pub fn metric(mut self, name: impl Into<String>, kind: MetricKind) -> Self {
        self.cfg.metrics.upsert(MetricTermCfg {
            name: name.into(),
            kind,
        });
        self
    }

    /// Returns the unvalidated [`ManagerBasedRlEnvCfg`] (useful inside preset constructors).
    #[must_use]
    pub fn build_unchecked(self) -> ManagerBasedRlEnvCfg {
        self.cfg
    }

    /// Validates all manager sub-configs and returns the finalized [`ManagerBasedRlEnvCfg`].
    pub fn build(self) -> Result<ManagerBasedRlEnvCfg> {
        self.cfg.validate()?;
        Ok(self.cfg)
    }
}

impl ManagerBasedRlEnvCfg {
    /// Starts a fluent [`EnvCfgBuilder`] for authoring a new task in Rust code.
    #[must_use]
    pub fn builder(task_id: impl Into<String>) -> EnvCfgBuilder {
        EnvCfgBuilder::new(task_id)
    }

    /// Converts an existing [`ManagerBasedRlEnvCfg`] into a fluent [`EnvCfgBuilder`] for override chaining.
    #[must_use]
    pub fn into_builder(self) -> EnvCfgBuilder {
        EnvCfgBuilder::from_cfg(self)
    }
}
