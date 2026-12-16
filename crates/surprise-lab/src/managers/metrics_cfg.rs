//! Declarative zero-weight diagnostic metrics configuration (`MetricsManagerCfg`).
//!
//! Mirrors `mjlab`'s `MetricsManager`: computes auxiliary episode and step diagnostics
//! outside the autodiff graph (zero gradient impact) for structured logging into
//! `training.jsonl` and evaluation reports.

use crate::{Error, Result};
use serde::{Deserialize, Serialize};

/// Built-in diagnostic metric families tracked by `MetricsManager`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum MetricKind {
    /// Per-reward-term mean contribution (`reward/<term_name>`).
    RewardBreakdown,
    /// Body-frame linear and angular velocity tracking errors (`vel/lin_err`, `vel/ang_err`).
    VelocityTracking,
    /// Contact force mean, active contact fraction, and mean foot air time (`contact/*`).
    ContactStats,
    /// Mean/max terrain difficulty level, command scale, and DR ramp (`curriculum/*`).
    CurriculumState,
    /// Mean root height above ground, peak height, and jump active fraction (`jump/*`).
    JumpStats,
    /// Mean squared action rate and actuator effort proxy (`energy/*`).
    ActionEnergy,
    /// Motion-tracking joint position error diagnostics (`tracking/*`).
    TrackingStats,
}

/// Named diagnostic metric entry inside [`MetricsManagerCfg`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MetricTermCfg {
    pub name: String,
    pub kind: MetricKind,
}

/// Collection of zero-gradient diagnostic metrics (`MetricsManagerCfg`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MetricsManagerCfg {
    #[serde(default)]
    pub terms: Vec<MetricTermCfg>,
}

impl MetricsManagerCfg {
    /// Standard locomotion diagnostics (per-term rewards, velocity errors, contact, curriculum, energy).
    #[must_use]
    pub fn standard_locomotion() -> Self {
        Self {
            terms: vec![
                MetricTermCfg {
                    name: "rewards".into(),
                    kind: MetricKind::RewardBreakdown,
                },
                MetricTermCfg {
                    name: "velocity".into(),
                    kind: MetricKind::VelocityTracking,
                },
                MetricTermCfg {
                    name: "contact".into(),
                    kind: MetricKind::ContactStats,
                },
                MetricTermCfg {
                    name: "curriculum".into(),
                    kind: MetricKind::CurriculumState,
                },
                MetricTermCfg {
                    name: "energy".into(),
                    kind: MetricKind::ActionEnergy,
                },
            ],
        }
    }

    /// Standard motion-tracking diagnostics (per-term rewards, joint tracking errors, action energy).
    #[must_use]
    pub fn standard_motion_tracking() -> Self {
        Self {
            terms: vec![
                MetricTermCfg {
                    name: "rewards".into(),
                    kind: MetricKind::RewardBreakdown,
                },
                MetricTermCfg {
                    name: "tracking".into(),
                    kind: MetricKind::TrackingStats,
                },
                MetricTermCfg {
                    name: "energy".into(),
                    kind: MetricKind::ActionEnergy,
                },
            ],
        }
    }

    pub fn upsert(&mut self, entry: MetricTermCfg) {
        if let Some(slot) = self.terms.iter_mut().find(|t| t.name == entry.name) {
            *slot = entry;
        } else {
            self.terms.push(entry);
        }
    }

    pub fn validate(&self) -> Result<()> {
        let mut seen = std::collections::BTreeSet::new();
        for entry in &self.terms {
            if entry.name.trim().is_empty() {
                return Err(Error::InvalidConfig {
                    field: "metrics.name",
                    reason: "metric term name must be non-empty".into(),
                });
            }
            if !seen.insert(entry.name.as_str()) {
                return Err(Error::DuplicateName {
                    kind: "metric term",
                    name: entry.name.clone(),
                });
            }
        }
        Ok(())
    }
}
