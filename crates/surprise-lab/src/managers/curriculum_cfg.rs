//! Declarative curriculum manager configuration (`CurriculumManagerCfg`).
//!
//! Mirrors Isaac Lab `CurriculumManager` and `mjlab` staged curricula (and prepares
//! the progressive domain-randomization schedule required for RMA):
//! - [`CurriculumTerm::TerrainLevels`]: promotes/demotes per-world terrain difficulty rows.
//! - [`CurriculumTerm::CommandVelRange`]: expands velocity command bounds over training.
//! - [`CurriculumTerm::RewardWeightSchedule`]: piecewise-staged reward weight multipliers.
//! - [`CurriculumTerm::DomainRandScale`]: progressive DR amplitude ramp `0.0 -> 1.0`.

use crate::{Error, Result};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

fn default_unit_scale() -> f32 {
    1.0
}

/// Serializable runtime snapshot of [`crate::managers::CurriculumManager`] progression for checkpointing.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CurriculumState {
    #[serde(default)]
    pub terrain_levels: Vec<usize>,
    #[serde(default = "default_unit_scale")]
    pub command_vel_scale: f32,
    #[serde(default = "default_unit_scale")]
    pub dr_scale: f32,
    #[serde(default)]
    pub reward_multipliers: BTreeMap<String, f64>,
    #[serde(default)]
    pub last_update: u64,
}

impl Default for CurriculumState {
    fn default() -> Self {
        Self {
            terrain_levels: Vec::new(),
            command_vel_scale: 1.0,
            dr_scale: 1.0,
            reward_multipliers: BTreeMap::new(),
            last_update: 0,
        }
    }
}

/// One stage in a [`CurriculumTerm::RewardWeightSchedule`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RewardStage {
    /// Update index at which this multiplier becomes active.
    pub after_update: u64,
    /// Multiplier applied to the configured base weight of `reward_name`.
    pub weight_scale: f64,
}

/// Curriculum rule dynamically adjusting task difficulty during training.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
#[non_exhaustive]
pub enum CurriculumTerm {
    /// Isaac Lab `terrain_levels`: promotes worlds that travel at least `promote_frac`
    /// of their commanded horizontal distance in an episode, and demotes worlds below
    /// `demote_frac` across discrete terrain difficulty rows `0..num_rows`.
    TerrainLevels {
        /// Minimum distance fraction of commanded travel required to level up (`(0, 1]`).
        promote_frac: f32,
        /// Distance fraction below which a world levels down (`[0, promote_frac)`).
        demote_frac: f32,
        /// Maximum terrain level (0-based inclusive). `None` infers `num_rows - 1` from terrain.
        max_level: Option<usize>,
    },
    /// Progressively expands `Velocity2D` linear and angular command limits from
    /// `initial_scale` to `1.0` over `[start_update, end_update]`, optionally gated
    /// by tracking RMSE below `max_lin_vel_err`.
    CommandVelRange {
        initial_scale: f32,
        start_update: u64,
        end_update: u64,
        max_lin_vel_err: Option<f32>,
        /// Optional diagnostic metric key consulted when `max_lin_vel_err` is set
        /// (defaults to `"vel/lin_err"`).
        #[serde(default)]
        metric_key: Option<String>,
    },
    /// Piecewise-constant staged multiplier applied to a named reward term
    /// (mirrors `mjlab`'s `reward_curriculum`).
    RewardWeightSchedule {
        reward_name: String,
        stages: Vec<RewardStage>,
    },
    /// RMA-ready progressive domain-randomization scale ramping linearly from
    /// `initial_scale` to `1.0` across `[start_update, end_update]`.
    DomainRandScale {
        initial_scale: f32,
        start_update: u64,
        end_update: u64,
    },
}

/// Named curriculum term inside [`CurriculumManagerCfg`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CurriculumTermCfg {
    pub name: String,
    pub term: CurriculumTerm,
}

/// Collection of active curriculum terms (`CurriculumManagerCfg`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CurriculumManagerCfg {
    #[serde(default)]
    pub terms: Vec<CurriculumTermCfg>,
}

impl CurriculumManagerCfg {
    /// Default rough-terrain locomotion curriculum: `terrain_levels` + RMA DR ramp.
    #[must_use]
    pub fn rough_locomotion() -> Self {
        Self {
            terms: vec![
                CurriculumTermCfg {
                    name: "terrain_levels".into(),
                    term: CurriculumTerm::TerrainLevels {
                        promote_frac: 0.65,
                        demote_frac: 0.35,
                        max_level: None,
                    },
                },
                CurriculumTermCfg {
                    name: "dr_ramp".into(),
                    term: CurriculumTerm::DomainRandScale {
                        initial_scale: 0.25,
                        start_update: 0,
                        end_update: 400,
                    },
                },
            ],
        }
    }

    pub fn upsert(&mut self, entry: CurriculumTermCfg) {
        if let Some(slot) = self.terms.iter_mut().find(|t| t.name == entry.name) {
            *slot = entry;
        } else {
            self.terms.push(entry);
        }
    }

    #[must_use]
    pub fn has_terrain_levels(&self) -> bool {
        self.terms
            .iter()
            .any(|t| matches!(t.term, CurriculumTerm::TerrainLevels { .. }))
    }

    pub fn validate(&self) -> Result<()> {
        let mut seen_names = BTreeSet::new();
        let mut has_terrain_levels = false;
        let mut has_command_vel_range = false;
        let mut has_domain_rand_scale = false;

        for entry in &self.terms {
            if entry.name.trim().is_empty() {
                return Err(Error::InvalidConfig {
                    field: "curriculum.name",
                    reason: "curriculum term name must be non-empty".into(),
                });
            }
            if !seen_names.insert(entry.name.as_str()) {
                return Err(Error::DuplicateName {
                    kind: "curriculum term",
                    name: entry.name.clone(),
                });
            }
            match &entry.term {
                CurriculumTerm::TerrainLevels {
                    promote_frac,
                    demote_frac,
                    ..
                } => {
                    if std::mem::replace(&mut has_terrain_levels, true) {
                        return Err(Error::InvalidConfig {
                            field: "curriculum.terrain_levels",
                            reason: "at most one TerrainLevels curriculum term is supported".into(),
                        });
                    }
                    if !promote_frac.is_finite()
                        || !demote_frac.is_finite()
                        || *demote_frac < 0.0
                        || *promote_frac <= *demote_frac
                        || *promote_frac > 1.0
                    {
                        return Err(Error::InvalidConfig {
                            field: "curriculum.terrain_levels",
                            reason: format!(
                                "require 0 <= demote_frac ({demote_frac}) < promote_frac ({promote_frac}) <= 1"
                            ),
                        });
                    }
                }
                CurriculumTerm::CommandVelRange {
                    initial_scale,
                    start_update,
                    end_update,
                    max_lin_vel_err,
                    metric_key,
                } => {
                    if std::mem::replace(&mut has_command_vel_range, true) {
                        return Err(Error::InvalidConfig {
                            field: "curriculum.command_vel_range",
                            reason: "at most one CommandVelRange curriculum term is supported"
                                .into(),
                        });
                    }
                    if !initial_scale.is_finite() || !(0.0..=1.0).contains(initial_scale) {
                        return Err(Error::InvalidConfig {
                            field: "curriculum.command_vel_range.initial_scale",
                            reason: format!("expected [0, 1], got {initial_scale}"),
                        });
                    }
                    if end_update <= start_update {
                        return Err(Error::InvalidConfig {
                            field: "curriculum.command_vel_range",
                            reason: format!(
                                "end_update ({end_update}) must be > start_update ({start_update})"
                            ),
                        });
                    }
                    if let Some(err) = max_lin_vel_err
                        && (!err.is_finite() || *err <= 0.0)
                    {
                        return Err(Error::InvalidConfig {
                            field: "curriculum.command_vel_range.max_lin_vel_err",
                            reason: format!("expected finite > 0, got {err}"),
                        });
                    }
                    if let Some(key) = metric_key
                        && key.trim().is_empty()
                    {
                        return Err(Error::InvalidConfig {
                            field: "curriculum.command_vel_range.metric_key",
                            reason: "metric_key must be non-empty when specified".into(),
                        });
                    }
                }
                CurriculumTerm::RewardWeightSchedule {
                    reward_name,
                    stages,
                } => {
                    if reward_name.trim().is_empty() {
                        return Err(Error::InvalidConfig {
                            field: "curriculum.reward_weight_schedule.reward_name",
                            reason: "reward_name must be non-empty".into(),
                        });
                    }
                    if stages.is_empty() {
                        return Err(Error::InvalidConfig {
                            field: "curriculum.reward_weight_schedule.stages",
                            reason: "stages must be non-empty".into(),
                        });
                    }
                    for stage in stages {
                        if !stage.weight_scale.is_finite() || stage.weight_scale < 0.0 {
                            return Err(Error::InvalidConfig {
                                field: "curriculum.reward_weight_schedule.weight_scale",
                                reason: format!(
                                    "weight_scale must be finite >= 0, got {}",
                                    stage.weight_scale
                                ),
                            });
                        }
                    }
                }
                CurriculumTerm::DomainRandScale {
                    initial_scale,
                    start_update,
                    end_update,
                } => {
                    if std::mem::replace(&mut has_domain_rand_scale, true) {
                        return Err(Error::InvalidConfig {
                            field: "curriculum.domain_rand_scale",
                            reason: "at most one DomainRandScale curriculum term is supported"
                                .into(),
                        });
                    }
                    if !initial_scale.is_finite() || !(0.0..=1.0).contains(initial_scale) {
                        return Err(Error::InvalidConfig {
                            field: "curriculum.domain_rand_scale.initial_scale",
                            reason: format!("expected [0, 1], got {initial_scale}"),
                        });
                    }
                    if end_update <= start_update {
                        return Err(Error::InvalidConfig {
                            field: "curriculum.domain_rand_scale",
                            reason: format!(
                                "end_update ({end_update}) must be > start_update ({start_update})"
                            ),
                        });
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn curriculum_state_defaults_scales_to_unit_in_rust_and_serde() {
        let def = CurriculumState::default();
        assert_eq!(def.command_vel_scale, 1.0);
        assert_eq!(def.dr_scale, 1.0);
        assert!(def.terrain_levels.is_empty());
        assert!(def.reward_multipliers.is_empty());
        assert_eq!(def.last_update, 0);

        let from_empty_json: CurriculumState =
            serde_json::from_str("{}").expect("empty JSON deserializes with unit scales");
        assert_eq!(from_empty_json, def);
    }

    #[test]
    fn curriculum_validate_rejects_duplicate_names_singletons_and_empty_metric_key() {
        let dup_name = CurriculumManagerCfg {
            terms: vec![
                CurriculumTermCfg {
                    name: "sched".into(),
                    term: CurriculumTerm::RewardWeightSchedule {
                        reward_name: "a".into(),
                        stages: vec![RewardStage {
                            after_update: 0,
                            weight_scale: 1.0,
                        }],
                    },
                },
                CurriculumTermCfg {
                    name: "sched".into(),
                    term: CurriculumTerm::RewardWeightSchedule {
                        reward_name: "b".into(),
                        stages: vec![RewardStage {
                            after_update: 10,
                            weight_scale: 0.5,
                        }],
                    },
                },
            ],
        };
        assert!(matches!(
            dup_name.validate(),
            Err(Error::DuplicateName {
                kind: "curriculum term",
                ..
            })
        ));

        let dup_singleton = CurriculumManagerCfg {
            terms: vec![
                CurriculumTermCfg {
                    name: "dr_a".into(),
                    term: CurriculumTerm::DomainRandScale {
                        initial_scale: 0.2,
                        start_update: 0,
                        end_update: 100,
                    },
                },
                CurriculumTermCfg {
                    name: "dr_b".into(),
                    term: CurriculumTerm::DomainRandScale {
                        initial_scale: 0.5,
                        start_update: 0,
                        end_update: 200,
                    },
                },
            ],
        };
        assert!(matches!(
            dup_singleton.validate(),
            Err(Error::InvalidConfig {
                field: "curriculum.domain_rand_scale",
                ..
            })
        ));

        let bad_metric_key = CurriculumManagerCfg {
            terms: vec![CurriculumTermCfg {
                name: "vel_range".into(),
                term: CurriculumTerm::CommandVelRange {
                    initial_scale: 0.5,
                    start_update: 0,
                    end_update: 100,
                    max_lin_vel_err: Some(0.25),
                    metric_key: Some("   ".into()),
                },
            }],
        };
        assert!(matches!(
            bad_metric_key.validate(),
            Err(Error::InvalidConfig {
                field: "curriculum.command_vel_range.metric_key",
                ..
            })
        ));
    }
}
