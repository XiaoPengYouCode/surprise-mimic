//! Declarative zero-weight diagnostic metrics configuration (`MetricsManagerCfg`).
//!
//! Mirrors `mjlab`'s `MetricsManager`: computes auxiliary episode and step diagnostics
//! outside the autodiff graph (zero gradient impact) for structured logging into
//! `training.jsonl` and evaluation reports.

use crate::{Error, Result};

/// Built-in diagnostic metric families tracked by `MetricsManager`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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
}

/// Named diagnostic metric entry inside [`MetricsManagerCfg`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MetricTermCfg {
    pub name: String,
    pub kind: MetricKind,
}

/// Collection of zero-gradient diagnostic metrics (`MetricsManagerCfg`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MetricsManagerCfg {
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

    pub fn upsert(&mut self, entry: MetricTermCfg) {
        if let Some(slot) = self.terms.iter_mut().find(|t| t.name == entry.name) {
            *slot = entry;
        } else {
            self.terms.push(entry);
        }
    }

    pub fn validate(&self) -> Result<()> {
        for entry in &self.terms {
            if entry.name.trim().is_empty() {
                return Err(Error::InvalidConfig {
                    field: "metrics.name",
                    reason: "metric term name must be non-empty".into(),
                });
            }
        }
        Ok(())
    }
}
