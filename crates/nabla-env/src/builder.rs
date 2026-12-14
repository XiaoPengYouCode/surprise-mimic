//! Fluent Rust builder API for [`ManagerBasedRlEnvCfg`] and its manager sub-configs.
//!
//! Provides ergonomic, chainable task authoring comparable to Isaac Lab / `mjlab` `@configclass`
//! definitions while keeping compile-time Rust type safety and boundary validation.

use crate::{
    ActionDelayCfg, ActionFilterCfg, ActionManagerCfg, ActionTerm, ActionTermCfg,
    CommandManagerCfg, CommandTerm, CommandTermCfg, CurriculumManagerCfg, CurriculumTerm,
    CurriculumTermCfg, EventManagerCfg, EventMode, EventTerm, EventTermCfg, ManagerBasedRlEnvCfg,
    MetricKind, MetricTermCfg, MetricsManagerCfg, ObsGroupCfg, ObsTerm, ObsTermCfg,
    ObservationManagerCfg, Result, RewardManagerCfg, RewardTerm, RewardTermCfg, SensorKind,
    SensorManagerCfg, SensorTermCfg, SimCfg, TaskFamily, TerminationKind, TerminationManagerCfg,
    TerminationTerm, TerminationTermCfg, TerrainCfg,
};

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

    #[must_use]
    pub fn term(mut self, name: impl Into<String>, term: ObsTerm) -> Self {
        self.group.terms.push(ObsTermCfg::new(name, term));
        self
    }

    #[must_use]
    pub fn noisy_term(mut self, name: impl Into<String>, term: ObsTerm, noise: f32) -> Self {
        self.group
            .terms
            .push(ObsTermCfg::new(name, term).with_noise(noise));
        self
    }

    /// Appends an observation term with a custom post-processing scale factor.
    #[must_use]
    pub fn scaled_term(mut self, name: impl Into<String>, term: ObsTerm, scale: f32) -> Self {
        self.group
            .terms
            .push(ObsTermCfg::new(name, term).with_scale(scale));
        self
    }

    /// Appends an observation term clamped to `[lo, hi]`.
    #[must_use]
    pub fn clipped_term(
        mut self,
        name: impl Into<String>,
        term: ObsTerm,
        lo: f32,
        hi: f32,
    ) -> Self {
        self.group
            .terms
            .push(ObsTermCfg::new(name, term).with_clip(lo, hi));
        self
    }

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

    #[must_use]
    pub fn term(mut self, name: impl Into<String>, weight: f64, term: RewardTerm) -> Self {
        self.cfg.upsert(RewardTermCfg {
            name: name.into(),
            weight,
            term,
        });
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

    #[must_use]
    pub fn failure(mut self, name: impl Into<String>, term: TerminationTerm) -> Self {
        self.cfg.upsert(TerminationTermCfg {
            name: name.into(),
            kind: TerminationKind::Failure,
            term,
        });
        self
    }

    #[must_use]
    pub fn timeout(mut self, name: impl Into<String>, term: TerminationTerm) -> Self {
        self.cfg.upsert(TerminationTermCfg {
            name: name.into(),
            kind: TerminationKind::TimeOut,
            term,
        });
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
    pub fn standard_mimic() -> Self {
        Self {
            cfg: EventManagerCfg::standard_mimic(),
        }
    }

    #[must_use]
    pub fn on_startup(mut self, name: impl Into<String>, term: EventTerm) -> Self {
        self.cfg.upsert(EventTermCfg {
            name: name.into(),
            mode: EventMode::Startup,
            term,
        });
        self
    }

    #[must_use]
    pub fn on_reset(mut self, name: impl Into<String>, term: EventTerm) -> Self {
        self.cfg.upsert(EventTermCfg {
            name: name.into(),
            mode: EventMode::Reset,
            term,
        });
        self
    }

    #[must_use]
    pub fn on_interval(
        mut self,
        name: impl Into<String>,
        prob_per_step: f32,
        term: EventTerm,
    ) -> Self {
        self.cfg.upsert(EventTermCfg {
            name: name.into(),
            mode: EventMode::Interval { prob_per_step },
            term,
        });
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
    /// Starts a new environment configuration with clean defaults for `task_id` and `family`.
    #[must_use]
    pub fn new(task_id: impl Into<String>, family: TaskFamily) -> Self {
        Self {
            cfg: ManagerBasedRlEnvCfg {
                task_id: task_id.into(),
                family,
                sim: SimCfg::default(),
                terrain: TerrainCfg::Plane,
                actions: ActionManagerCfg::model_default(),
                sensors: SensorManagerCfg::default(),
                commands: CommandManagerCfg::default(),
                observations: ObservationManagerCfg::default(),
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
    pub const fn family(mut self, family: TaskFamily) -> Self {
        self.cfg.family = family;
        self
    }

    #[must_use]
    pub const fn sim(mut self, sim: SimCfg) -> Self {
        self.cfg.sim = sim;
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
    pub fn command(mut self, name: impl Into<String>, term: CommandTerm) -> Self {
        self.cfg.commands.terms.push(CommandTermCfg {
            name: name.into(),
            term,
        });
        self
    }

    #[must_use]
    pub fn obs_group(mut self, group: ObsGroupCfg) -> Self {
        if let Some(slot) = self
            .cfg
            .observations
            .groups
            .iter_mut()
            .find(|g| g.name == group.name)
        {
            *slot = group;
        } else {
            self.cfg.observations.groups.push(group);
        }
        self
    }

    #[must_use]
    pub fn obs_corruption(mut self, enable: bool) -> Self {
        self.cfg.observations.enable_corruption = enable;
        self
    }

    /// Updates `history_len` on the matching observation group, if present.
    #[must_use]
    pub fn with_history_len(mut self, group_name: &str, len: usize) -> Self {
        if let Some(group) = self
            .cfg
            .observations
            .groups
            .iter_mut()
            .find(|g| g.name == group_name)
        {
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
    pub fn reward(mut self, name: impl Into<String>, weight: f64, term: RewardTerm) -> Self {
        self.cfg.rewards.upsert(RewardTermCfg {
            name: name.into(),
            weight,
            term,
        });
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
    pub fn termination(
        mut self,
        name: impl Into<String>,
        kind: TerminationKind,
        term: TerminationTerm,
    ) -> Self {
        self.cfg.terminations.upsert(TerminationTermCfg {
            name: name.into(),
            kind,
            term,
        });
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

    /// Returns the unvalidated [`ManagerBasedRlEnvCfg`] (useful inside const-like preset constructors).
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
    pub fn builder(task_id: impl Into<String>, family: TaskFamily) -> EnvCfgBuilder {
        EnvCfgBuilder::new(task_id, family)
    }

    /// Converts an existing [`ManagerBasedRlEnvCfg`] into a fluent [`EnvCfgBuilder`] for override chaining.
    #[must_use]
    pub fn into_builder(self) -> EnvCfgBuilder {
        EnvCfgBuilder::from_cfg(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Error, JointMask, PushGate};

    fn minimal_obs_group(name: &str, corruption: bool) -> ObsGroupCfg {
        ObsGroupBuilder::new(name)
            .corruption(corruption)
            .term("gravity", ObsTerm::ProjectedGravity)
            .build()
    }

    #[test]
    fn obs_group_builder_supports_scaled_and_clipped_terms() {
        let group = ObsGroupBuilder::new("policy")
            .history_len(4)
            .corruption(true)
            .term("gravity", ObsTerm::ProjectedGravity)
            .noisy_term("ang_vel", ObsTerm::BaseAngVel { scale: 0.5 }, 0.1)
            .scaled_term("lin_vel", ObsTerm::BaseLinVel { scale: 1.0 }, 2.0)
            .clipped_term("last_action", ObsTerm::LastAction, -1.0, 1.0)
            .build();

        assert_eq!(group.name, "policy");
        assert_eq!(group.history_len, 4);
        assert!(group.enable_corruption);
        assert_eq!(group.terms.len(), 4);
        assert_eq!(group.terms[1].noise, 0.1);
        assert_eq!(group.terms[2].scale, 2.0);
        assert_eq!(group.terms[2].clip, None);
        assert_eq!(group.terms[3].scale, 1.0);
        assert_eq!(group.terms[3].clip, Some([-1.0, 1.0]));
    }

    #[test]
    fn fluent_builder_constructs_manager_based_task_with_null_command_and_into_play() {
        let cfg = ManagerBasedRlEnvCfg::builder("custom-standup", TaskFamily::ManagerBased)
            .command("null", CommandTerm::Null)
            .obs_corruption(true)
            .obs_group(
                ObsGroupBuilder::new("policy")
                    .history_len(2)
                    .corruption(true)
                    .noisy_term("gravity", ObsTerm::ProjectedGravity, 0.05)
                    .scaled_term("ang_vel", ObsTerm::BaseAngVel { scale: 1.0 }, 0.5)
                    .clipped_term(
                        "joints",
                        ObsTerm::JointPosRel {
                            mask: JointMask::ActuatedPositionOnly,
                        },
                        -std::f32::consts::PI,
                        std::f32::consts::PI,
                    )
                    .build(),
            )
            .obs_group(minimal_obs_group("critic", false))
            .events(
                EventManagerBuilder::new()
                    .on_reset(
                        "friction",
                        EventTerm::RandomizeFriction { min: 0.4, max: 1.1 },
                    )
                    .on_interval(
                        "push_robot",
                        0.02,
                        EventTerm::PushRobot {
                            lin_vel: [0.3, 0.3, 0.0],
                            ang_vel: [0.2, 0.2, 0.2],
                            gate: PushGate::Always,
                        },
                    )
                    .build(),
            )
            .reward("alive", 1.0, RewardTerm::AliveBonus)
            .termination(
                "non_finite",
                TerminationKind::Failure,
                TerminationTerm::NonFiniteState,
            )
            .build()
            .expect("valid ManagerBased task with CommandTerm::Null");

        assert_eq!(cfg.family, TaskFamily::ManagerBased);
        assert!(cfg.commands.velocity_2d().is_none());
        assert!(
            cfg.commands
                .terms
                .iter()
                .any(|c| matches!(c.term, CommandTerm::Null))
        );
        assert!(cfg.observations.enable_corruption);
        assert_eq!(cfg.events.interval_pushes().len(), 1);

        let play_cfg = cfg.into_play();
        assert!(play_cfg.validate().is_ok());
        assert!(!play_cfg.observations.enable_corruption);
        assert!(
            play_cfg
                .observations
                .groups
                .iter()
                .all(|g| !g.enable_corruption)
        );
        assert!(play_cfg.events.interval_pushes().is_empty());
        assert!(
            !play_cfg
                .events
                .terms
                .iter()
                .any(|t| matches!(t.mode, EventMode::Interval { .. }))
        );
        assert_eq!(play_cfg.events.terms.len(), 1);
    }

    #[test]
    fn env_cfg_builder_remove_and_history_len_helpers_work() {
        let cfg = ManagerBasedRlEnvCfg::velocity_serialleg()
            .into_builder()
            .with_history_len("policy", 5)
            .with_history_len("nonexistent", 99)
            .remove_reward("alive")
            .remove_event("push_robot")
            .remove_termination("base_tilt")
            .build()
            .expect("modified config remains valid");

        assert_eq!(
            cfg.observations
                .group("policy")
                .expect("policy group")
                .history_len,
            5
        );
        assert_eq!(
            cfg.observations
                .group("critic")
                .expect("critic group")
                .history_len,
            1
        );
        assert!(!cfg.rewards.terms.iter().any(|r| r.name == "alive"));
        assert!(!cfg.events.terms.iter().any(|e| e.name == "push_robot"));
        assert!(!cfg.terminations.terms.iter().any(|t| t.name == "base_tilt"));
    }

    #[test]
    fn builder_rejects_missing_velocity_2d_and_missing_obs_groups() {
        let err = ManagerBasedRlEnvCfg::builder("bad-vel", TaskFamily::VelocityLocomotion)
            .command("null", CommandTerm::Null)
            .obs_group(minimal_obs_group("policy", true))
            .obs_group(minimal_obs_group("critic", false))
            .build()
            .expect_err("VelocityLocomotion must reject missing Velocity2D");
        assert!(matches!(
            err,
            Error::InvalidConfig {
                field: "commands",
                ..
            }
        ));

        let err_missing_critic =
            ManagerBasedRlEnvCfg::builder("missing-critic", TaskFamily::ManagerBased)
                .command("null", CommandTerm::Null)
                .obs_group(minimal_obs_group("policy", true))
                .build()
                .expect_err("ManagerBased must reject missing critic group");
        assert!(matches!(
            err_missing_critic,
            Error::InvalidConfig {
                field: "observations.groups",
                ..
            }
        ));

        let err_missing_policy =
            ManagerBasedRlEnvCfg::builder("missing-policy", TaskFamily::ManagerBased)
                .command("null", CommandTerm::Null)
                .obs_group(minimal_obs_group("critic", false))
                .build()
                .expect_err("ManagerBased must reject missing policy group");
        assert!(matches!(
            err_missing_policy,
            Error::InvalidConfig {
                field: "observations.groups",
                ..
            }
        ));
    }
}
