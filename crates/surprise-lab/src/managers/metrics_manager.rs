//! Zero-gradient diagnostic metrics manager (`MetricsManager`) driven by
//! [`crate::managers::MetricsManagerCfg`].
//!
//! Accumulates per-step and per-window auxiliary statistics (per-reward-term breakdown,
//! velocity tracking RMSE, contact forces / air time, curriculum progression, jump height,
//! action energy, and motion-tracking joint errors) completely outside the Burn autodiff graph.

use crate::Result;
use crate::envs::CurriculumSnapshot;
use crate::managers::{MetricKind, MetricsManagerCfg};
use burn::tensor::{Bool, Tensor};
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
    pub joint_abs_err: Option<f64>,
    pub joint_signed_err: Option<f64>,
    pub curriculum: Option<CurriculumSnapshot>,
}

/// Zero-weight metric aggregator emitting structured `BTreeMap<String, f64>` summaries.
#[derive(Clone, Debug)]
pub struct MetricsManager {
    cfg: MetricsManagerCfg,
    has_reward: bool,
    has_vel: bool,
    has_contact: bool,
    has_curriculum: bool,
    has_jump: bool,
    has_energy: bool,
    has_tracking: bool,
    sums: BTreeMap<String, f64>,
    counts: BTreeMap<String, u64>,
    maxes: BTreeMap<String, f64>,
}

impl MetricsManager {
    pub fn new(cfg: &MetricsManagerCfg) -> Result<Self> {
        cfg.validate()?;
        let mut has_reward = false;
        let mut has_vel = false;
        let mut has_contact = false;
        let mut has_curriculum = false;
        let mut has_jump = false;
        let mut has_energy = false;
        let mut has_tracking = false;

        for term in &cfg.terms {
            match term.kind {
                MetricKind::RewardBreakdown => has_reward = true,
                MetricKind::VelocityTracking => has_vel = true,
                MetricKind::ContactStats => has_contact = true,
                MetricKind::CurriculumState => has_curriculum = true,
                MetricKind::JumpStats => has_jump = true,
                MetricKind::ActionEnergy => has_energy = true,
                MetricKind::TrackingStats => has_tracking = true,
            }
        }

        Ok(Self {
            cfg: cfg.clone(),
            has_reward,
            has_vel,
            has_contact,
            has_curriculum,
            has_jump,
            has_energy,
            has_tracking,
            sums: BTreeMap::new(),
            counts: BTreeMap::new(),
            maxes: BTreeMap::new(),
        })
    }

    #[must_use]
    pub fn cfg(&self) -> &MetricsManagerCfg {
        &self.cfg
    }

    /// Return `true` when per-reward-term breakdown metrics (`reward/*`) are enabled.
    #[must_use]
    pub fn tracks_reward_breakdown(&self) -> bool {
        self.has_reward
    }

    /// Return `true` when velocity tracking metrics (`vel/*`) are enabled.
    #[must_use]
    pub fn tracks_velocity(&self) -> bool {
        self.has_vel
    }

    /// Return `true` when contact statistics metrics (`contact/*`) are enabled.
    #[must_use]
    pub fn tracks_contact(&self) -> bool {
        self.has_contact
    }

    /// Return `true` when curriculum progression metrics (`curriculum/*`) are enabled.
    #[must_use]
    pub fn tracks_curriculum(&self) -> bool {
        self.has_curriculum
    }

    /// Return `true` when jump height / activity metrics (`jump/*`) are enabled.
    #[must_use]
    pub fn tracks_jump(&self) -> bool {
        self.has_jump
    }

    /// Return `true` when motion-tracking joint error metrics (`tracking/*`) are enabled.
    #[must_use]
    pub fn tracks_tracking_stats(&self) -> bool {
        self.has_tracking
    }

    /// Return `true` when action energy metrics (`energy/*`) are enabled.
    #[must_use]
    pub fn tracks_action_energy(&self) -> bool {
        self.has_energy
    }

    /// Return `true` when no finite metric samples have been accumulated since the last drain.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.sums.is_empty() && self.maxes.is_empty()
    }

    /// Reset all accumulated mean and max buffers without returning a summary.
    pub fn clear(&mut self) {
        self.sums.clear();
        self.counts.clear();
        self.maxes.clear();
    }

    /// Record an ad-hoc finite scalar diagnostic into the mean accumulator.
    pub fn record_scalar(&mut self, key: impl AsRef<str>, value: f64) {
        self.accumulate_mean(key.as_ref(), value);
    }

    /// Record an ad-hoc finite scalar diagnostic into the maximum accumulator.
    pub fn record_max_scalar(&mut self, key: impl AsRef<str>, value: f64) {
        self.accumulate_max(key.as_ref(), value);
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
        if self.has_reward {
            for (k, &v) in &sample.reward_terms {
                self.record_scalar(format!("reward/{k}"), v);
            }
        }
        if self.has_vel {
            self.accumulate_opt_mean("vel/lin_err", sample.lin_vel_err);
            self.accumulate_opt_mean("vel/ang_err", sample.ang_vel_err);
        }
        if self.has_contact {
            self.accumulate_opt_mean("contact/force_mean", sample.contact_force_mean);
            self.accumulate_opt_mean("contact/frac", sample.contact_frac);
            self.accumulate_opt_mean("contact/air_time_mean", sample.feet_air_time_mean);
        }
        if self.has_curriculum
            && let Some(c) = sample.curriculum
        {
            self.accumulate_mean("curriculum/mean_terrain_level", c.mean_terrain_level);
            self.accumulate_mean("curriculum/command_vel_scale", c.command_vel_scale);
            self.accumulate_mean("curriculum/dr_scale", c.dr_scale);
            self.accumulate_max("curriculum/max_terrain_level", c.max_terrain_level as f64);
        }
        if self.has_jump {
            self.accumulate_opt_mean("jump/root_height_mean", sample.root_height_mean);
            self.accumulate_opt_mean("jump/active_frac", sample.jump_active_frac);
            self.accumulate_opt_max("jump/root_height_max", sample.root_height_max);
        }
        if self.has_energy {
            self.accumulate_opt_mean("energy/action_rate_sq", sample.action_rate_sq);
        }
        if self.has_tracking {
            self.accumulate_opt_mean("tracking/joint_abs_err", sample.joint_abs_err);
            self.accumulate_opt_mean("tracking/joint_signed_err", sample.joint_signed_err);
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
        self.clear();
        out
    }
}

/// GPU-batched diagnostic metric queue that defers device-to-host synchronization until
/// [`flush_into`](Self::flush_into) is called (once per rollout window or evaluation summary).
#[derive(Clone, Debug, Default)]
pub struct DeferredMetrics {
    mean_batches: Vec<(Vec<String>, Tensor<1>)>,
    max_entries: Vec<(String, Tensor<1>)>,
}

impl DeferredMetrics {
    /// Queue a 1-element scalar tensor (`[1]`) for mean accumulation without host sync.
    pub fn record_mean_tensor(&mut self, key: impl Into<String>, scalar_1d: Tensor<1>) {
        self.mean_batches
            .push((vec![key.into()], scalar_1d.inner().reshape([1])));
    }

    /// Queue a `[K]` tensor of per-metric means alongside its `K` metric keys without host sync.
    pub fn record_mean_batch(&mut self, keys: Vec<String>, values_1d: Tensor<1>) {
        if keys.is_empty() {
            return;
        }
        let [len] = values_1d.dims();
        assert_eq!(
            keys.len(),
            len,
            "DeferredMetrics::record_mean_batch key count ({}) != tensor length ({len})",
            keys.len(),
        );
        self.mean_batches.push((keys, values_1d.inner()));
    }

    /// Queue a 1-element scalar tensor (`[1]`) for maximum accumulation without host sync.
    pub fn record_max_tensor(&mut self, key: impl Into<String>, scalar_1d: Tensor<1>) {
        self.max_entries
            .push((key.into(), scalar_1d.inner().reshape([1])));
    }

    /// Return the number of queued GPU tensors awaiting host readback.
    #[must_use]
    pub fn pending_tensors(&self) -> usize {
        self.mean_batches.len() + self.max_entries.len()
    }

    /// Return `true` when no deferred scalar tensors are queued.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.mean_batches.is_empty() && self.max_entries.is_empty()
    }

    /// Drop all queued tensors without synchronizing to the host.
    pub fn clear(&mut self) {
        self.mean_batches.clear();
        self.max_entries.clear();
    }

    /// Concatenate all queued `Tensor<1>` entries into a single GPU tensor, perform one single
    /// device-to-host readback, feed finite entries into `manager`, and clear the queue.
    pub fn flush_into(&mut self, manager: &mut MetricsManager) -> Result<()> {
        if self.is_empty() {
            return Ok(());
        }
        let mean_batches = std::mem::take(&mut self.mean_batches);
        let max_entries = std::mem::take(&mut self.max_entries);
        let mean_len: usize = mean_batches.iter().map(|(ks, _)| ks.len()).sum();
        let total_keys = mean_len + max_entries.len();
        let total_tensors = mean_batches.len() + max_entries.len();

        let mut keys = Vec::with_capacity(total_keys);
        let mut tensors = Vec::with_capacity(total_tensors);
        for (batch_keys, tensor) in mean_batches {
            keys.extend(batch_keys);
            tensors.push(tensor);
        }
        for (key, tensor) in max_entries {
            keys.push(key);
            tensors.push(tensor);
        }

        let vals = Tensor::cat(tensors, 0)
            .try_into_data()?
            .try_into_vec::<f32>()?;
        for (idx, (key, val)) in keys.into_iter().zip(vals).enumerate() {
            let v = f64::from(val);
            if idx < mean_len {
                manager.record_scalar(key, v);
            } else {
                manager.record_max_scalar(key, v);
            }
        }
        Ok(())
    }
}

/// NaN-safe GPU-side mean reduction over `[N]` values, optionally restricted to `active_mask`.
///
/// Clears inactive worlds (including any `NaN`/`Inf` entries in inactive slots) before summing.
/// When zero worlds are active, returns `[NaN]` so [`MetricsManager`] skips the step instead of
/// biasing averages toward `0.0`.
#[must_use]
pub fn masked_mean_1d(values: &Tensor<1>, active_mask: Option<&Tensor<1, Bool>>) -> Tensor<1> {
    match active_mask {
        None => values.clone().inner().mean(),
        Some(mask) => {
            let inactive = mask.clone().bool_not();
            let safe = values.clone().inner().mask_fill(inactive, 0.0);
            let count = mask.clone().float().sum();
            let zero_alive = count.clone().equal_elem(0.0);
            let mean = safe.sum() / count.clamp_min(1.0);
            mean.mask_fill(zero_alive, f32::NAN)
        }
    }
}

/// NaN-safe GPU-side per-row mean reduction over `[K, N]` values, optionally restricted to
/// `active_mask` (`[N]`).
///
/// Clears inactive worlds (including any `NaN`/`Inf` entries in inactive slots) before summing
/// each row. When zero worlds are active, returns `[K]` filled with `NaN` so [`MetricsManager`]
/// skips the step instead of biasing averages toward `0.0`.
#[must_use]
pub fn masked_mean_rows(values: &Tensor<2>, active_mask: Option<&Tensor<1, Bool>>) -> Tensor<1> {
    match active_mask {
        None => values.clone().inner().mean_dim(1).squeeze_dim::<1>(1),
        Some(mask) => {
            let [k, _] = values.dims();
            let inactive = mask
                .clone()
                .bool_not()
                .unsqueeze_dim::<2>(0)
                .repeat_dim(0, k);
            let safe = values.clone().inner().mask_fill(inactive, 0.0);
            let active_count = mask.clone().float().sum();
            let all_dead = active_count.clone().equal_elem(0.0).repeat_dim(0, k);
            let mean = safe.sum_dim(1).squeeze_dim::<1>(1) / active_count.clamp_min(1.0);
            mean.mask_fill(all_dead, f32::NAN)
        }
    }
}

/// NaN-safe GPU-side max reduction over `[N]` values, optionally restricted to `active_mask`.
///
/// Replaces inactive worlds with `-inf` before reducing so dead/NaN worlds never dominate the
/// maximum. When all worlds are inactive, returns `[-inf]`, which is non-finite and skipped by
/// [`MetricsManager`].
#[must_use]
pub fn masked_max_1d(values: &Tensor<1>, active_mask: Option<&Tensor<1, Bool>>) -> Tensor<1> {
    match active_mask {
        None => values.clone().inner().max(),
        Some(mask) => {
            let inactive = mask.clone().bool_not();
            let safe = values
                .clone()
                .inner()
                .mask_fill(inactive, f32::NEG_INFINITY);
            safe.max()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::managers::MetricTermCfg;

    fn full_cfg() -> MetricsManagerCfg {
        let mut cfg = MetricsManagerCfg::standard_locomotion();
        cfg.upsert(MetricTermCfg {
            name: "jump".into(),
            kind: MetricKind::JumpStats,
        });
        cfg.upsert(MetricTermCfg {
            name: "tracking".into(),
            kind: MetricKind::TrackingStats,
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
            joint_abs_err: Some(0.1 + 0.05 * step as f64),
            joint_signed_err: Some(-0.02 + 0.06 * step as f64),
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
        // standard_locomotion enables everything except JumpStats and TrackingStats.
        let mut std_mgr =
            MetricsManager::new(&MetricsManagerCfg::standard_locomotion()).expect("valid std cfg");
        assert!(std_mgr.tracks_reward_breakdown());
        assert!(!std_mgr.tracks_tracking_stats());
        assert!(std_mgr.tracks_action_energy());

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
        assert!(!std_summary.contains_key("tracking/joint_abs_err"));
        assert!(!std_summary.contains_key("tracking/joint_signed_err"));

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
        assert_close(summary.get("tracking/joint_abs_err"), 0.125);
        assert_close(summary.get("tracking/joint_signed_err"), 0.01);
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
            joint_abs_err: Some(f64::NAN),
            joint_signed_err: Some(f64::INFINITY),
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
            joint_abs_err: Some(0.08),
            joint_signed_err: None,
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
        assert_close(summary.get("tracking/joint_abs_err"), 0.08);
        assert!(!summary.contains_key("tracking/joint_signed_err"));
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

    #[test]
    fn standard_motion_tracking_records_rewards_tracking_and_energy() {
        let mut mgr = MetricsManager::new(&MetricsManagerCfg::standard_motion_tracking())
            .expect("valid standard_motion_tracking cfg");
        assert!(mgr.tracks_reward_breakdown());
        assert!(mgr.tracks_tracking_stats());
        assert!(mgr.tracks_action_energy());

        let mut step0_rewards = BTreeMap::new();
        step0_rewards.insert("body_pos".into(), 0.8);
        step0_rewards.insert("action_rate".into(), -0.05);
        mgr.record(&StepMetricSample {
            reward_terms: step0_rewards,
            lin_vel_err: Some(0.5),
            contact_force_mean: Some(200.0),
            root_height_mean: Some(0.9),
            action_rate_sq: Some(0.2),
            joint_abs_err: Some(0.12),
            joint_signed_err: Some(-0.04),
            ..Default::default()
        });

        let mut step1_rewards = BTreeMap::new();
        step1_rewards.insert("body_pos".into(), 1.0);
        step1_rewards.insert("action_rate".into(), -0.15);
        mgr.record(&StepMetricSample {
            reward_terms: step1_rewards,
            lin_vel_err: Some(0.7),
            contact_force_mean: Some(250.0),
            root_height_mean: Some(1.1),
            action_rate_sq: Some(0.4),
            joint_abs_err: Some(0.08),
            joint_signed_err: Some(0.02),
            ..Default::default()
        });

        let summary = mgr.summary();
        assert_eq!(summary.len(), 5);
        assert_close(summary.get("reward/body_pos"), 0.9);
        assert_close(summary.get("reward/action_rate"), -0.1);
        assert_close(summary.get("tracking/joint_abs_err"), 0.1);
        assert_close(summary.get("tracking/joint_signed_err"), -0.01);
        assert_close(summary.get("energy/action_rate_sq"), 0.3);
        assert!(!summary.contains_key("vel/lin_err"));
        assert!(!summary.contains_key("contact/force_mean"));
        assert!(!summary.contains_key("jump/root_height_mean"));
    }

    #[test]
    fn tracks_flags_clear_and_record_max_scalar_behave_as_expected() {
        let mut std_mgr =
            MetricsManager::new(&MetricsManagerCfg::standard_locomotion()).expect("valid std cfg");
        assert!(std_mgr.tracks_reward_breakdown());
        assert!(std_mgr.tracks_velocity());
        assert!(std_mgr.tracks_contact());
        assert!(std_mgr.tracks_curriculum());
        assert!(!std_mgr.tracks_jump());
        assert!(std_mgr.tracks_action_energy());
        assert!(!std_mgr.tracks_tracking_stats());

        std_mgr.record_scalar("custom/mean", 2.0);
        std_mgr.record_max_scalar("custom/peak", 3.5);
        std_mgr.record_max_scalar("custom/peak", 1.5);
        std_mgr.record_max_scalar("custom/peak", f64::NAN);
        assert_close(std_mgr.summary().get("custom/peak"), 3.5);

        std_mgr.clear();
        assert!(std_mgr.is_empty());
        assert!(std_mgr.summary().is_empty());

        let full_mgr = MetricsManager::new(&full_cfg()).expect("valid full cfg");
        assert!(full_mgr.tracks_jump());
        assert!(full_mgr.tracks_tracking_stats());
    }

    #[test]
    fn deferred_metrics_flush_into_batches_means_and_maxes_and_skips_non_finite() -> Result<()> {
        use burn::tensor::{Device, TensorData};

        let d = Device::flex();
        let mut mgr = MetricsManager::new(&full_cfg())?;
        let mut deferred = DeferredMetrics::default();
        assert!(deferred.is_empty());

        let s = |v: f32| Tensor::<1>::from_data(TensorData::new(vec![v], [1]), &d);
        deferred.record_mean_tensor("vel/lin_err", s(0.2));
        deferred.record_mean_tensor("vel/lin_err", s(0.6));
        deferred.record_mean_tensor("vel/lin_err", s(f32::NAN));
        deferred.record_mean_tensor("vel/nan_only", s(f32::INFINITY));
        deferred.record_max_tensor("jump/root_height_max", s(1.1));
        deferred.record_max_tensor("jump/root_height_max", s(1.7));
        deferred.record_max_tensor("jump/root_height_max", s(f32::NEG_INFINITY));
        deferred.record_max_tensor("jump/all_dead", s(f32::NEG_INFINITY));
        assert!(!deferred.is_empty());

        deferred.flush_into(&mut mgr)?;
        assert!(deferred.is_empty());

        let drained = mgr.drain();
        assert!(drained.values().all(|v| v.is_finite()));
        assert!((drained["vel/lin_err"] - 0.4).abs() < 1e-6);
        assert!((drained["jump/root_height_max"] - 1.7).abs() < 1e-6);
        assert!(!drained.contains_key("vel/nan_only"));
        assert!(!drained.contains_key("jump/all_dead"));

        // Flushing an empty queue is a clean no-op.
        deferred.flush_into(&mut mgr)?;
        assert!(mgr.is_empty());
        Ok(())
    }

    #[test]
    fn masked_mean_and_max_1d_ignore_inactive_nan_and_huge_worlds() -> Result<()> {
        use burn::tensor::{Device, TensorData};

        let d = Device::flex();
        let vals = Tensor::<1>::from_data(TensorData::new(vec![f32::NAN, 2.0, 4.0, 1e9], [4]), &d);
        let mask =
            Tensor::<1, Bool>::from_data(TensorData::new(vec![false, true, true, false], [4]), &d);

        let mean = masked_mean_1d(&vals, Some(&mask))
            .try_into_data()?
            .try_into_vec::<f32>()?;
        let max = masked_max_1d(&vals, Some(&mask))
            .try_into_data()?
            .try_into_vec::<f32>()?;
        assert_eq!(mean.len(), 1);
        assert_eq!(max.len(), 1);
        assert!((mean[0] - 3.0).abs() < 1e-6, "got mean={}", mean[0]);
        assert!((max[0] - 4.0).abs() < 1e-6, "got max={}", max[0]);

        // Unmasked path reduces over all worlds.
        let clean = Tensor::<1>::from_data(TensorData::new(vec![2.0f32, 4.0, 6.0], [3]), &d);
        let mean_all = masked_mean_1d(&clean, None)
            .try_into_data()?
            .try_into_vec::<f32>()?;
        let max_all = masked_max_1d(&clean, None)
            .try_into_data()?
            .try_into_vec::<f32>()?;
        assert!((mean_all[0] - 4.0).abs() < 1e-6);
        assert!((max_all[0] - 6.0).abs() < 1e-6);
        Ok(())
    }

    #[test]
    fn masked_reductions_skip_all_inactive_steps_without_biasing_metrics() -> Result<()> {
        use burn::tensor::{Device, TensorData};

        let d = Device::flex();
        let mut mgr = MetricsManager::new(&full_cfg())?;
        let mut deferred = DeferredMetrics::default();

        // Step 0: all worlds active -> mean = 5.0, max = 6.0.
        let active_vals = Tensor::<1>::from_data(TensorData::new(vec![4.0f32, 6.0], [2]), &d);
        let all_alive = Tensor::<1, Bool>::from_data(TensorData::new(vec![true, true], [2]), &d);
        deferred.record_mean_tensor(
            "jump/root_height_mean",
            masked_mean_1d(&active_vals, Some(&all_alive)),
        );
        deferred.record_max_tensor(
            "jump/root_height_max",
            masked_max_1d(&active_vals, Some(&all_alive)),
        );

        // Step 1: all worlds dead (with NaN / huge values) -> must be skipped completely.
        let dead_vals = Tensor::<1>::from_data(TensorData::new(vec![f32::NAN, 999.0], [2]), &d);
        let all_dead = Tensor::<1, Bool>::from_data(TensorData::new(vec![false, false], [2]), &d);
        let dead_mean = masked_mean_1d(&dead_vals, Some(&all_dead));
        let dead_max = masked_max_1d(&dead_vals, Some(&all_dead));
        assert!(dead_mean.clone().try_into_data()?.try_into_vec::<f32>()?[0].is_nan());
        assert!(dead_max.clone().try_into_data()?.try_into_vec::<f32>()?[0].is_infinite());

        deferred.record_mean_tensor("jump/root_height_mean", dead_mean.clone());
        deferred.record_max_tensor("jump/root_height_max", dead_max.clone());
        deferred.record_mean_tensor("only_dead/mean", dead_mean);
        deferred.record_max_tensor("only_dead/max", dead_max);

        deferred.flush_into(&mut mgr)?;
        let drained = mgr.drain();
        // Mean must be 5.0 (NOT diluted to 2.5 by the all-dead step!).
        assert!((drained["jump/root_height_mean"] - 5.0).abs() < 1e-6);
        assert!((drained["jump/root_height_max"] - 6.0).abs() < 1e-6);
        assert!(!drained.contains_key("only_dead/mean"));
        assert!(!drained.contains_key("only_dead/max"));
        Ok(())
    }

    #[test]
    fn masked_mean_rows_handles_unmasked_partially_masked_and_all_inactive() -> Result<()> {
        use burn::tensor::{Device, TensorData};

        let d = Device::flex();
        // Unmasked [3, 4] -> exact per-row means.
        let clean = Tensor::<2>::from_data(
            TensorData::new(
                vec![
                    1.0f32, 3.0, 5.0, 7.0, // mean = 4.0
                    -2.0, 0.0, 2.0, 4.0, // mean = 1.0
                    10.0, 20.0, 30.0, 40.0, // mean = 25.0
                ],
                [3, 4],
            ),
            &d,
        );
        let unmasked = masked_mean_rows(&clean, None)
            .try_into_data()?
            .try_into_vec::<f32>()?;
        assert_eq!(unmasked.len(), 3);
        assert!((unmasked[0] - 4.0).abs() < 1e-6);
        assert!((unmasked[1] - 1.0).abs() < 1e-6);
        assert!((unmasked[2] - 25.0).abs() < 1e-6);

        // Partially masked with NaN / Inf / huge values in inactive slots (indices 0 and 3).
        let dirty = Tensor::<2>::from_data(
            TensorData::new(
                vec![
                    f32::NAN,
                    2.0,
                    6.0,
                    1e9, // active mean = 4.0
                    f32::INFINITY,
                    -3.0,
                    1.0,
                    f32::NEG_INFINITY, // active mean = -1.0
                ],
                [2, 4],
            ),
            &d,
        );
        let mask =
            Tensor::<1, Bool>::from_data(TensorData::new(vec![false, true, true, false], [4]), &d);
        let masked = masked_mean_rows(&dirty, Some(&mask))
            .try_into_data()?
            .try_into_vec::<f32>()?;
        assert_eq!(masked.len(), 2);
        assert!((masked[0] - 4.0).abs() < 1e-6, "got {}", masked[0]);
        assert!((masked[1] - (-1.0)).abs() < 1e-6, "got {}", masked[1]);

        // All inactive -> every row must be NaN.
        let all_dead = Tensor::<1, Bool>::from_data(TensorData::new(vec![false; 4], [4]), &d);
        let dead = masked_mean_rows(&dirty, Some(&all_dead))
            .try_into_data()?
            .try_into_vec::<f32>()?;
        assert_eq!(dead.len(), 2);
        assert!(
            dead.iter().all(|v| v.is_nan()),
            "expected NaN, got {dead:?}"
        );
        Ok(())
    }

    #[test]
    fn deferred_metrics_record_mean_batch_batches_keys_and_tracks_pending_tensors() -> Result<()> {
        use burn::tensor::{Device, TensorData};

        let d = Device::flex();
        let mut mgr = MetricsManager::new(&full_cfg())?;
        let mut deferred = DeferredMetrics::default();
        assert_eq!(deferred.pending_tensors(), 0);

        // Empty batch is a clean no-op.
        deferred.record_mean_batch(
            Vec::new(),
            Tensor::<1>::from_data(TensorData::new(vec![0.0f32], [1]), &d),
        );
        assert!(deferred.is_empty());
        assert_eq!(deferred.pending_tensors(), 0);

        // Step 0 batch (3 keys in 1 GPU tensor) + 1 max tensor.
        let b0 = Tensor::<1>::from_data(TensorData::new(vec![1.0f32, 0.5, f32::NAN], [3]), &d);
        deferred.record_mean_batch(
            vec![
                "reward/a".into(),
                "contact/frac".into(),
                "reward/nan_only".into(),
            ],
            b0,
        );
        deferred.record_max_tensor(
            "jump/root_height_max",
            Tensor::<1>::from_data(TensorData::new(vec![1.2f32], [1]), &d),
        );
        assert_eq!(deferred.pending_tensors(), 2);

        // Step 1 batch + single mean tensor + another max tensor.
        let b1 = Tensor::<1>::from_data(TensorData::new(vec![3.0f32, 0.7, f32::INFINITY], [3]), &d);
        deferred.record_mean_batch(
            vec![
                "reward/a".into(),
                "contact/frac".into(),
                "reward/nan_only".into(),
            ],
            b1,
        );
        deferred.record_mean_tensor(
            "energy/action_rate_sq",
            Tensor::<1>::from_data(TensorData::new(vec![0.25f32], [1]), &d),
        );
        deferred.record_max_tensor(
            "jump/root_height_max",
            Tensor::<1>::from_data(TensorData::new(vec![1.8f32], [1]), &d),
        );
        assert_eq!(deferred.pending_tensors(), 5);

        deferred.flush_into(&mut mgr)?;
        assert!(deferred.is_empty());
        assert_eq!(deferred.pending_tensors(), 0);

        let drained = mgr.drain();
        assert!((drained["reward/a"] - 2.0).abs() < 1e-6);
        assert!((drained["contact/frac"] - 0.6).abs() < 1e-6);
        assert!((drained["energy/action_rate_sq"] - 0.25).abs() < 1e-6);
        assert!((drained["jump/root_height_max"] - 1.8).abs() < 1e-6);
        assert!(!drained.contains_key("reward/nan_only"));
        Ok(())
    }
}
