//! Zero-gradient diagnostic metrics manager (`MetricsManager`) driven by
//! [`nabla_env::MetricsManagerCfg`].
//!
//! Accumulates per-step and per-window auxiliary statistics (per-reward-term breakdown,
//! velocity tracking RMSE, contact forces / air time, curriculum progression, jump height,
//! and action energy) completely outside the Burn autodiff graph.

use crate::Result;
use nabla_env::{CurriculumSnapshot, MetricKind, MetricsManagerCfg};
use std::collections::BTreeMap;

/// Detached scalar diagnostic sample recorded for one control step.
#[derive(Clone, Debug, Default)]
pub struct StepMetricSample {
    pub reward_terms: BTreeMap<String, f64>,
    pub lin_vel_err: Option<f64>,
    pub ang_vel_err: Option<f64>,
    pub contact_force_mean: Option<f64>,
    pub contact_frac: Option<f64>,
    pub feet_air_time_mean: Option<f64>,
    pub root_height_mean: Option<f64>,
    pub root_height_max: Option<f64>,
    pub jump_active_frac: Option<f64>,
    pub action_rate_sq: Option<f64>,
    pub curriculum: Option<CurriculumSnapshot>,
}

/// Zero-weight metric aggregator emitting structured `BTreeMap<String, f64>` summaries.
#[derive(Clone, Debug)]
pub struct MetricsManager {
    cfg: MetricsManagerCfg,
    sums: BTreeMap<String, f64>,
    counts: BTreeMap<String, u64>,
    maxes: BTreeMap<String, f64>,
}

impl MetricsManager {
    pub fn new(cfg: &MetricsManagerCfg) -> Result<Self> {
        cfg.validate()
            .map_err(|e| crate::Error::Invalid(e.to_string()))?;
        Ok(Self {
            cfg: cfg.clone(),
            sums: BTreeMap::new(),
            counts: BTreeMap::new(),
            maxes: BTreeMap::new(),
        })
    }

    #[must_use]
    pub fn cfg(&self) -> &MetricsManagerCfg {
        &self.cfg
    }

    /// Return `true` when no finite metric samples have been accumulated since the last drain.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.sums.is_empty() && self.maxes.is_empty()
    }

    /// Record an ad-hoc finite scalar diagnostic into the mean accumulator.
    pub fn record_scalar(&mut self, key: impl Into<String>, value: f64) {
        if !value.is_finite() {
            return;
        }
        let key = key.into();
        *self.sums.entry(key.clone()).or_insert(0.0) += value;
        *self.counts.entry(key).or_insert(0) += 1;
    }

    fn accumulate_mean(&mut self, key: &str, value: f64) {
        if !value.is_finite() {
            return;
        }
        if let Some(sum) = self.sums.get_mut(key) {
            *sum += value;
        } else {
            self.sums.insert(key.to_owned(), value);
        }
        if let Some(count) = self.counts.get_mut(key) {
            *count += 1;
        } else {
            self.counts.insert(key.to_owned(), 1);
        }
    }

    fn accumulate_opt_mean(&mut self, key: &str, value: Option<f64>) {
        if let Some(v) = value {
            self.accumulate_mean(key, v);
        }
    }

    fn accumulate_max(&mut self, key: &str, value: f64) {
        if !value.is_finite() {
            return;
        }
        if let Some(curr) = self.maxes.get_mut(key) {
            *curr = curr.max(value);
        } else {
            self.maxes.insert(key.to_owned(), value);
        }
    }

    fn accumulate_opt_max(&mut self, key: &str, value: Option<f64>) {
        if let Some(v) = value {
            self.accumulate_max(key, v);
        }
    }

    /// Record one control step of detached diagnostic statistics.
    pub fn record(&mut self, sample: &StepMetricSample) {
        let mut has_reward = false;
        let mut has_vel = false;
        let mut has_contact = false;
        let mut has_curriculum = false;
        let mut has_jump = false;
        let mut has_energy = false;

        for term in &self.cfg.terms {
            match term.kind {
                MetricKind::RewardBreakdown => has_reward = true,
                MetricKind::VelocityTracking => has_vel = true,
                MetricKind::ContactStats => has_contact = true,
                MetricKind::CurriculumState => has_curriculum = true,
                MetricKind::JumpStats => has_jump = true,
                MetricKind::ActionEnergy => has_energy = true,
                _ => {}
            }
        }

        if has_reward {
            for (k, &v) in &sample.reward_terms {
                self.record_scalar(format!("reward/{k}"), v);
            }
        }
        if has_vel {
            self.accumulate_opt_mean("vel/lin_err", sample.lin_vel_err);
            self.accumulate_opt_mean("vel/ang_err", sample.ang_vel_err);
        }
        if has_contact {
            self.accumulate_opt_mean("contact/force_mean", sample.contact_force_mean);
            self.accumulate_opt_mean("contact/frac", sample.contact_frac);
            self.accumulate_opt_mean("contact/air_time_mean", sample.feet_air_time_mean);
        }
        if has_curriculum && let Some(c) = sample.curriculum {
            self.accumulate_mean("curriculum/mean_terrain_level", c.mean_terrain_level);
            self.accumulate_mean("curriculum/command_vel_scale", c.command_vel_scale);
            self.accumulate_mean("curriculum/dr_scale", c.dr_scale);
            self.accumulate_max("curriculum/max_terrain_level", c.max_terrain_level as f64);
        }
        if has_jump {
            self.accumulate_opt_mean("jump/root_height_mean", sample.root_height_mean);
            self.accumulate_opt_mean("jump/active_frac", sample.jump_active_frac);
            self.accumulate_opt_max("jump/root_height_max", sample.root_height_max);
        }
        if has_energy {
            self.accumulate_opt_mean("energy/action_rate_sq", sample.action_rate_sq);
        }
    }

    /// Compute averaged metrics for all accumulated steps without clearing buffers.
    #[must_use]
    pub fn summary(&self) -> BTreeMap<String, f64> {
        let mut out = BTreeMap::new();
        for (key, &sum) in &self.sums {
            if let Some(&count) = self.counts.get(key)
                && count > 0
            {
                let mean = sum / (count as f64);
                if mean.is_finite() {
                    out.insert(key.clone(), mean);
                }
            }
        }
        for (key, &max) in &self.maxes {
            if max.is_finite() {
                out.insert(key.clone(), max);
            }
        }
        out
    }

    /// Drain and return averaged metrics for the finished rollout window, resetting accumulators.
    pub fn drain(&mut self) -> BTreeMap<String, f64> {
        let out = self.summary();
        self.sums.clear();
        self.counts.clear();
        self.maxes.clear();
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nabla_env::MetricTermCfg;

    fn full_cfg() -> MetricsManagerCfg {
        let mut cfg = MetricsManagerCfg::standard_locomotion();
        cfg.upsert(MetricTermCfg {
            name: "jump".into(),
            kind: MetricKind::JumpStats,
        });
        cfg
    }

    fn full_sample(step: usize) -> StepMetricSample {
        let mut reward_terms = BTreeMap::new();
        reward_terms.insert("track_lin_vel".into(), 1.0 + step as f64);
        reward_terms.insert("action_rate".into(), -0.1 * (step as f64 + 1.0));

        StepMetricSample {
            reward_terms,
            lin_vel_err: Some(0.2 * (step as f64 + 1.0)),
            ang_vel_err: Some(0.05 * (step as f64 + 1.0)),
            contact_force_mean: Some(120.0 + 30.0 * step as f64),
            contact_frac: Some(0.5 + 0.25 * step as f64),
            feet_air_time_mean: Some(0.1 + 0.05 * step as f64),
            root_height_mean: Some(0.8 + 0.1 * step as f64),
            root_height_max: Some(1.4 - 0.2 * step as f64),
            jump_active_frac: Some(0.25 + 0.5 * step as f64),
            action_rate_sq: Some(0.4 + 0.2 * step as f64),
            curriculum: Some(CurriculumSnapshot {
                mean_terrain_level: 1.0 + 2.0 * step as f64,
                max_terrain_level: 5 - 2 * step,
                command_vel_scale: 0.5 + 0.5 * step as f64,
                dr_scale: 0.2 + 0.4 * step as f64,
            }),
        }
    }

    fn assert_close(actual: Option<&f64>, expected: f64) {
        let val = actual.expect("expected metric key to be present");
        assert!(
            (val - expected).abs() < 1e-12,
            "expected {expected}, got {val}"
        );
    }

    #[test]
    fn empty_config_omits_all_sample_families() {
        let mut mgr = MetricsManager::new(&MetricsManagerCfg::default()).expect("valid empty cfg");
        assert!(mgr.is_empty());

        mgr.record(&full_sample(0));
        assert!(mgr.is_empty());
        assert!(mgr.summary().is_empty());
        assert!(mgr.drain().is_empty());
    }

    #[test]
    fn respects_enabled_metric_kind_filters() {
        // standard_locomotion enables everything except JumpStats.
        let mut std_mgr =
            MetricsManager::new(&MetricsManagerCfg::standard_locomotion()).expect("valid std cfg");
        std_mgr.record(&full_sample(0));
        let std_summary = std_mgr.summary();

        assert!(std_summary.contains_key("reward/track_lin_vel"));
        assert!(std_summary.contains_key("vel/lin_err"));
        assert!(std_summary.contains_key("contact/force_mean"));
        assert!(std_summary.contains_key("curriculum/mean_terrain_level"));
        assert!(std_summary.contains_key("energy/action_rate_sq"));
        assert!(!std_summary.contains_key("jump/root_height_mean"));
        assert!(!std_summary.contains_key("jump/active_frac"));
        assert!(!std_summary.contains_key("jump/root_height_max"));

        // Single-kind config only records that kind, even with duplicate entries.
        let vel_only_cfg = MetricsManagerCfg {
            terms: vec![
                MetricTermCfg {
                    name: "vel_a".into(),
                    kind: MetricKind::VelocityTracking,
                },
                MetricTermCfg {
                    name: "vel_b".into(),
                    kind: MetricKind::VelocityTracking,
                },
            ],
        };
        let mut vel_mgr = MetricsManager::new(&vel_only_cfg).expect("valid vel cfg");
        vel_mgr.record(&full_sample(0));
        vel_mgr.record(&full_sample(1));
        let vel_summary = vel_mgr.summary();

        assert_eq!(vel_summary.len(), 2);
        assert_close(vel_summary.get("vel/lin_err"), 0.3);
        assert_close(vel_summary.get("vel/ang_err"), 0.075);
    }

    #[test]
    fn averages_multiple_steps_and_tracks_maxes() {
        let mut mgr = MetricsManager::new(&full_cfg()).expect("valid full cfg");
        mgr.record(&full_sample(0));
        mgr.record(&full_sample(1));
        mgr.record_scalar("custom/loss", 2.0);
        mgr.record_scalar("custom/loss", 4.0);
        assert!(!mgr.is_empty());

        let summary = mgr.summary();
        assert_close(summary.get("reward/track_lin_vel"), 1.5);
        assert_close(summary.get("reward/action_rate"), -0.15);
        assert_close(summary.get("vel/lin_err"), 0.3);
        assert_close(summary.get("vel/ang_err"), 0.075);
        assert_close(summary.get("contact/force_mean"), 135.0);
        assert_close(summary.get("contact/frac"), 0.625);
        assert_close(summary.get("contact/air_time_mean"), 0.125);
        assert_close(summary.get("curriculum/mean_terrain_level"), 2.0);
        assert_close(summary.get("curriculum/command_vel_scale"), 0.75);
        assert_close(summary.get("curriculum/dr_scale"), 0.4);
        // Step 0 max = 5, step 1 max = 3 -> overall max = 5.
        assert_close(summary.get("curriculum/max_terrain_level"), 5.0);
        assert_close(summary.get("jump/root_height_mean"), 0.85);
        assert_close(summary.get("jump/active_frac"), 0.5);
        // Step 0 max = 1.4, step 1 max = 1.2 -> overall max = 1.4.
        assert_close(summary.get("jump/root_height_max"), 1.4);
        assert_close(summary.get("energy/action_rate_sq"), 0.5);
        assert_close(summary.get("custom/loss"), 3.0);
    }

    #[test]
    fn ignores_non_finite_values_in_means_and_maxes() {
        let mut mgr = MetricsManager::new(&full_cfg()).expect("valid full cfg");

        let mut bad_rewards = BTreeMap::new();
        bad_rewards.insert("good".into(), 2.0);
        bad_rewards.insert("nan_term".into(), f64::NAN);
        bad_rewards.insert("inf_term".into(), f64::INFINITY);
        bad_rewards.insert("neg_inf_term".into(), f64::NEG_INFINITY);

        let bad_sample = StepMetricSample {
            reward_terms: bad_rewards,
            lin_vel_err: Some(f64::NAN),
            ang_vel_err: Some(f64::INFINITY),
            contact_force_mean: Some(f64::NEG_INFINITY),
            contact_frac: Some(0.5),
            feet_air_time_mean: Some(f64::NAN),
            root_height_mean: Some(f64::INFINITY),
            root_height_max: Some(f64::NAN),
            jump_active_frac: Some(f64::NEG_INFINITY),
            action_rate_sq: Some(f64::NAN),
            curriculum: Some(CurriculumSnapshot {
                mean_terrain_level: f64::NAN,
                max_terrain_level: 3,
                command_vel_scale: f64::INFINITY,
                dr_scale: f64::NEG_INFINITY,
            }),
        };
        mgr.record(&bad_sample);
        mgr.record_scalar("custom/bad", f64::NAN);
        mgr.record_scalar("custom/bad_inf", f64::INFINITY);
        mgr.record_scalar("custom/mixed", 10.0);
        mgr.record_scalar("custom/mixed", f64::NAN);

        let mut good_rewards = BTreeMap::new();
        good_rewards.insert("good".into(), 4.0);
        good_rewards.insert("nan_term".into(), 1.5);
        let good_sample = StepMetricSample {
            reward_terms: good_rewards,
            lin_vel_err: Some(0.4),
            ang_vel_err: None,
            contact_force_mean: Some(100.0),
            contact_frac: Some(1.0),
            feet_air_time_mean: None,
            root_height_mean: Some(0.9),
            root_height_max: Some(1.25),
            jump_active_frac: Some(0.0),
            action_rate_sq: Some(0.6),
            curriculum: Some(CurriculumSnapshot {
                mean_terrain_level: 2.0,
                max_terrain_level: 2,
                command_vel_scale: 0.8,
                dr_scale: 0.3,
            }),
        };
        mgr.record(&good_sample);

        let summary = mgr.summary();
        assert!(summary.values().all(|v| v.is_finite()));
        assert_close(summary.get("reward/good"), 3.0);
        assert_close(summary.get("reward/nan_term"), 1.5);
        assert!(!summary.contains_key("reward/inf_term"));
        assert!(!summary.contains_key("reward/neg_inf_term"));
        assert_close(summary.get("vel/lin_err"), 0.4);
        assert!(!summary.contains_key("vel/ang_err"));
        assert_close(summary.get("contact/force_mean"), 100.0);
        assert_close(summary.get("contact/frac"), 0.75);
        assert!(!summary.contains_key("contact/air_time_mean"));
        assert_close(summary.get("jump/root_height_mean"), 0.9);
        assert_close(summary.get("jump/root_height_max"), 1.25);
        assert_close(summary.get("jump/active_frac"), 0.0);
        assert_close(summary.get("energy/action_rate_sq"), 0.6);
        assert_close(summary.get("curriculum/mean_terrain_level"), 2.0);
        assert_close(summary.get("curriculum/max_terrain_level"), 3.0);
        assert_close(summary.get("curriculum/command_vel_scale"), 0.8);
        assert_close(summary.get("curriculum/dr_scale"), 0.3);
        assert!(!summary.contains_key("custom/bad"));
        assert!(!summary.contains_key("custom/bad_inf"));
        assert_close(summary.get("custom/mixed"), 10.0);
    }

    #[test]
    fn drain_clears_accumulators_and_allows_fresh_window() {
        let mut mgr = MetricsManager::new(&full_cfg()).expect("valid full cfg");
        mgr.record(&full_sample(0));
        mgr.record_scalar("custom/metric", 5.0);

        let peek = mgr.summary();
        assert!(!mgr.is_empty());
        assert_close(peek.get("vel/lin_err"), 0.2);
        assert_close(peek.get("jump/root_height_max"), 1.4);
        assert_close(peek.get("custom/metric"), 5.0);

        let drained = mgr.drain();
        assert_eq!(drained, peek);
        assert!(mgr.is_empty());
        assert!(mgr.summary().is_empty());
        assert!(mgr.drain().is_empty());

        // Second rollout window only reflects post-drain samples.
        mgr.record(&full_sample(1));
        let next = mgr.drain();
        assert_close(next.get("vel/lin_err"), 0.4);
        assert_close(next.get("jump/root_height_max"), 1.2);
        assert_close(next.get("curriculum/max_terrain_level"), 3.0);
        assert!(!next.contains_key("custom/metric"));
        assert!(mgr.is_empty());
    }
}
