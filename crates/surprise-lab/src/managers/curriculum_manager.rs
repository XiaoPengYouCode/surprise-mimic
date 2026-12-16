//! Dynamic curriculum manager (`CurriculumManager`) driven by
//! [`crate::managers::CurriculumManagerCfg`].
//!
//! Tracks per-world terrain difficulty levels (`terrain_levels`), velocity command
//! range expansion (`command_vel_range`), staged reward weight multipliers
//! (`reward_weight_schedule`), and RMA-ready progressive domain randomization scaling
//! (`domain_rand_scale`).

use crate::Result;
use crate::envs::CurriculumSnapshot;
use crate::managers::{CurriculumManagerCfg, CurriculumState, CurriculumTerm, RewardStage};
use std::collections::BTreeMap;

/// Minimum commanded horizontal distance (m) required before an episode updates terrain levels.
const MIN_COMMANDED_DISTANCE: f32 = 0.25;

/// Per-world episode summary fed to [`CurriculumManager::on_episode_end`].
#[derive(Clone, Copy, Debug, Default)]
pub struct EpisodeTerrainStats {
    /// Horizontal distance actually traveled from episode spawn (m).
    pub distance_traveled: f32,
    /// Expected horizontal distance implied by velocity commands over episode duration (m).
    pub commanded_distance: f32,
    /// True if the episode ended in a physical failure (fall).
    pub fell: bool,
}

/// Stateful curriculum controller tracking training progression and per-world difficulty.
#[derive(Clone, Debug)]
pub struct CurriculumManager {
    cfg: CurriculumManagerCfg,
    terrain_levels: Vec<usize>,
    terrain_cols: Vec<usize>,
    num_rows: usize,
    num_cols: usize,
    command_vel_scale: f32,
    dr_scale: f32,
    reward_multipliers: BTreeMap<String, f64>,
    last_update: u64,
}

impl CurriculumManager {
    /// Initializes a [`CurriculumManager`] for `num_worlds` parallel environments and
    /// terrain grid `(num_rows, num_cols)` (use `(1, 1)` for flat ground).
    pub fn new(
        cfg: &CurriculumManagerCfg,
        num_worlds: usize,
        num_rows: usize,
        num_cols: usize,
    ) -> Result<Self> {
        cfg.validate()?;
        let rows = num_rows.max(1);
        let cols = num_cols.max(1);
        let terrain_cols = (0..num_worlds).map(|w| w % cols).collect();

        let mut command_vel_scale = 1.0_f32;
        let mut dr_scale = 1.0_f32;
        let mut reward_multipliers = BTreeMap::new();

        for entry in &cfg.terms {
            match &entry.term {
                CurriculumTerm::CommandVelRange { initial_scale, .. } => {
                    command_vel_scale = *initial_scale;
                }
                CurriculumTerm::DomainRandScale { initial_scale, .. } => {
                    dr_scale = *initial_scale;
                }
                CurriculumTerm::RewardWeightSchedule {
                    reward_name,
                    stages,
                } => {
                    reward_multipliers.insert(reward_name.clone(), eval_reward_schedule(stages, 0));
                }
                CurriculumTerm::TerrainLevels { .. } => {}
            }
        }

        Ok(Self {
            cfg: cfg.clone(),
            terrain_levels: vec![0; num_worlds],
            terrain_cols,
            num_rows: rows,
            num_cols: cols,
            command_vel_scale,
            dr_scale,
            reward_multipliers,
            last_update: 0,
        })
    }

    /// Updates time- and performance-driven schedules after optimizer update `update_idx`.
    ///
    /// Reads each `CommandVelRange` term's `metric_key` (defaulting to `"vel/lin_err"`) from
    /// `metrics` when evaluating a gated schedule.
    pub fn on_update(
        &mut self,
        update_idx: u64,
        metrics: &BTreeMap<String, f64>,
    ) -> CurriculumSnapshot {
        self.last_update = update_idx;
        for entry in &self.cfg.terms {
            match &entry.term {
                CurriculumTerm::CommandVelRange {
                    initial_scale,
                    start_update,
                    end_update,
                    max_lin_vel_err,
                    metric_key,
                } => {
                    let scale = linear_ramp(*initial_scale, *start_update, *end_update, update_idx);
                    match max_lin_vel_err {
                        Some(thresh) => {
                            let key = metric_key.as_deref().unwrap_or("vel/lin_err");
                            if let Some(err) = metrics.get(key).map(|&v| v as f32)
                                && err.is_finite()
                                && err <= *thresh
                            {
                                self.command_vel_scale = self.command_vel_scale.max(scale);
                            }
                        }
                        None => {
                            self.command_vel_scale = scale;
                        }
                    }
                }
                CurriculumTerm::DomainRandScale {
                    initial_scale,
                    start_update,
                    end_update,
                } => {
                    self.dr_scale =
                        linear_ramp(*initial_scale, *start_update, *end_update, update_idx);
                }
                CurriculumTerm::RewardWeightSchedule {
                    reward_name,
                    stages,
                } => {
                    self.reward_multipliers.insert(
                        reward_name.clone(),
                        eval_reward_schedule(stages, update_idx),
                    );
                }
                CurriculumTerm::TerrainLevels { .. } => {}
            }
        }
        self.snapshot()
    }

    fn effective_max_row(&self) -> usize {
        let grid_max = self.num_rows.saturating_sub(1);
        self.cfg
            .terms
            .iter()
            .find_map(|entry| match &entry.term {
                CurriculumTerm::TerrainLevels { max_level, .. } => {
                    Some(max_level.map_or(grid_max, |m| m.min(grid_max)))
                }
                _ => None,
            })
            .unwrap_or(grid_max)
    }

    /// Captures full mutable curriculum progression for checkpoint persistence.
    #[must_use]
    pub fn state_dict(&self) -> CurriculumState {
        CurriculumState {
            terrain_levels: self.terrain_levels.clone(),
            command_vel_scale: self.command_vel_scale,
            dr_scale: self.dr_scale,
            reward_multipliers: self.reward_multipliers.clone(),
            last_update: self.last_update,
        }
    }

    /// Restores mutable curriculum progression from a saved [`CurriculumState`].
    ///
    /// Validates scalar bounds and reward multiplier keys atomically, clamps `terrain_levels` to
    /// the configured effective max row (or `0` when no `TerrainLevels` term is configured), and
    /// backfills any newly configured `RewardWeightSchedule` missing from the checkpoint.
    pub fn load_state_dict(&mut self, state: &CurriculumState) -> Result<()> {
        if !state.command_vel_scale.is_finite() || !(0.0..=1.0).contains(&state.command_vel_scale) {
            return Err(crate::Error::InvalidConfig {
                field: "curriculum_state.command_vel_scale",
                reason: format!(
                    "expected finite value in [0, 1], got {}",
                    state.command_vel_scale
                ),
            });
        }
        if !state.dr_scale.is_finite() || !(0.0..=1.0).contains(&state.dr_scale) {
            return Err(crate::Error::InvalidConfig {
                field: "curriculum_state.dr_scale",
                reason: format!("expected finite value in [0, 1], got {}", state.dr_scale),
            });
        }
        let mut configured_schedules: BTreeMap<&str, &[RewardStage]> = BTreeMap::new();
        for entry in &self.cfg.terms {
            if let CurriculumTerm::RewardWeightSchedule {
                reward_name,
                stages,
            } = &entry.term
            {
                configured_schedules.insert(reward_name.as_str(), stages.as_slice());
            }
        }
        for (name, &mult) in &state.reward_multipliers {
            if name.trim().is_empty() {
                return Err(crate::Error::InvalidConfig {
                    field: "curriculum_state.reward_multipliers",
                    reason: "reward multiplier key must be non-empty".into(),
                });
            }
            if !configured_schedules.contains_key(name.as_str()) {
                return Err(crate::Error::InvalidConfig {
                    field: "curriculum_state.reward_multipliers",
                    reason: format!(
                        "reward multiplier `{name}` does not match any configured RewardWeightSchedule"
                    ),
                });
            }
            if !mult.is_finite() || mult < 0.0 {
                return Err(crate::Error::InvalidConfig {
                    field: "curriculum_state.reward_multipliers",
                    reason: format!("multiplier for `{name}` must be finite and >= 0, got {mult}"),
                });
            }
        }

        let mut restored_multipliers = state.reward_multipliers.clone();
        for (&reward_name, &stages) in &configured_schedules {
            restored_multipliers
                .entry(reward_name.to_owned())
                .or_insert_with(|| eval_reward_schedule(stages, state.last_update));
        }

        let num_worlds = self.terrain_levels.len();
        let resized_levels = if !self.cfg.has_terrain_levels() || state.terrain_levels.is_empty() {
            vec![0; num_worlds]
        } else {
            let max_row = self.effective_max_row();
            (0..num_worlds)
                .map(|w| state.terrain_levels[w % state.terrain_levels.len()].min(max_row))
                .collect()
        };

        self.terrain_levels = resized_levels;
        self.command_vel_scale = state.command_vel_scale;
        self.dr_scale = state.dr_scale;
        self.reward_multipliers = restored_multipliers;
        self.last_update = state.last_update;
        Ok(())
    }

    /// Promotes or demotes terrain difficulty rows for environments that just ended an episode.
    pub fn on_episode_end(&mut self, completed: &[(usize, EpisodeTerrainStats)]) {
        let Some((promote_frac, demote_frac)) =
            self.cfg.terms.iter().find_map(|entry| match &entry.term {
                CurriculumTerm::TerrainLevels {
                    promote_frac,
                    demote_frac,
                    ..
                } => Some((*promote_frac, *demote_frac)),
                _ => None,
            })
        else {
            return;
        };

        let max_row = self.effective_max_row();

        for &(world_idx, stats) in completed {
            let Some(level) = self.terrain_levels.get_mut(world_idx) else {
                continue;
            };
            if !stats.commanded_distance.is_finite()
                || stats.commanded_distance <= MIN_COMMANDED_DISTANCE
            {
                continue;
            }
            if stats.fell {
                *level = level.saturating_sub(1);
            } else {
                let ratio = stats.distance_traveled / stats.commanded_distance;
                if ratio >= promote_frac {
                    *level = level.saturating_add(1).min(max_row);
                } else if ratio < demote_frac {
                    *level = level.saturating_sub(1);
                }
            }
        }
    }

    /// Replaces per-world terrain difficulty levels after validating length and effective max row.
    pub fn reset_world_levels(&mut self, levels: Vec<usize>) -> Result<()> {
        if levels.len() != self.terrain_levels.len() {
            return Err(crate::Error::ShapeMismatch {
                context: "CurriculumManager::reset_world_levels",
                expected: format!("len {}", self.terrain_levels.len()),
                actual: format!("len {}", levels.len()),
            });
        }
        let max_row = self.effective_max_row();
        if let Some(&lvl) = levels.iter().find(|&&lvl| lvl > max_row) {
            return Err(crate::Error::IndexOutOfRange {
                context: "CurriculumManager::reset_world_levels terrain row",
                index: lvl,
                len: max_row + 1,
            });
        }
        self.terrain_levels = levels;
        Ok(())
    }

    /// Returns the flat terrain spawn tile index `row * num_cols + col` for world `world_idx`.
    #[must_use]
    pub fn spawn_tile_index(&self, world_idx: usize) -> usize {
        let row = self.terrain_levels.get(world_idx).copied().unwrap_or(0);
        let col = self.terrain_cols.get(world_idx).copied().unwrap_or(0);
        row * self.num_cols + col
    }

    #[must_use]
    pub fn terrain_levels(&self) -> &[usize] {
        &self.terrain_levels
    }

    #[must_use]
    pub fn command_vel_scale(&self) -> f32 {
        self.command_vel_scale
    }

    #[must_use]
    pub fn dr_scale(&self) -> f32 {
        self.dr_scale
    }

    #[must_use]
    pub fn last_update(&self) -> u64 {
        self.last_update
    }

    /// Active curriculum multiplier for reward term `name` (`1.0` when unscheduled).
    #[must_use]
    pub fn reward_weight_scale(&self, name: &str) -> f64 {
        self.reward_multipliers.get(name).copied().unwrap_or(1.0)
    }

    #[must_use]
    pub fn reward_multipliers(&self) -> &BTreeMap<String, f64> {
        &self.reward_multipliers
    }

    #[must_use]
    pub fn snapshot(&self) -> CurriculumSnapshot {
        let mean_level = if self.terrain_levels.is_empty() {
            0.0
        } else {
            self.terrain_levels.iter().sum::<usize>() as f64 / self.terrain_levels.len() as f64
        };
        let max_level = self.terrain_levels.iter().copied().max().unwrap_or(0);
        CurriculumSnapshot {
            mean_terrain_level: mean_level,
            max_terrain_level: max_level,
            command_vel_scale: f64::from(self.command_vel_scale),
            dr_scale: f64::from(self.dr_scale),
        }
    }
}

fn linear_ramp(initial_scale: f32, start_update: u64, end_update: u64, update_idx: u64) -> f32 {
    if update_idx <= start_update {
        return initial_scale;
    }
    if update_idx >= end_update || end_update <= start_update {
        return 1.0;
    }
    let elapsed = (update_idx - start_update) as f64;
    let span = (end_update - start_update) as f64;
    let t = (elapsed / span).clamp(0.0, 1.0);
    let init = f64::from(initial_scale);
    (init + t * (1.0 - init)) as f32
}

fn eval_reward_schedule(stages: &[RewardStage], update_idx: u64) -> f64 {
    stages
        .iter()
        .filter(|stage| stage.after_update <= update_idx)
        .max_by_key(|stage| stage.after_update)
        .map_or(1.0, |stage| stage.weight_scale)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::managers::CurriculumTermCfg;

    fn terrain_cfg(max_level: Option<usize>) -> CurriculumManagerCfg {
        CurriculumManagerCfg {
            terms: vec![CurriculumTermCfg {
                name: "terrain_levels".into(),
                term: CurriculumTerm::TerrainLevels {
                    promote_frac: 0.7,
                    demote_frac: 0.3,
                    max_level,
                },
            }],
        }
    }

    #[test]
    fn new_validates_cfg_and_sets_defaults() {
        let invalid = CurriculumManagerCfg {
            terms: vec![CurriculumTermCfg {
                name: "bad".into(),
                term: CurriculumTerm::DomainRandScale {
                    initial_scale: 1.5,
                    start_update: 0,
                    end_update: 10,
                },
            }],
        };
        assert!(CurriculumManager::new(&invalid, 4, 2, 2).is_err());

        let mgr = CurriculumManager::new(&CurriculumManagerCfg::default(), 4, 3, 2).unwrap();
        assert_eq!(mgr.terrain_levels(), &[0, 0, 0, 0]);
        assert!((mgr.command_vel_scale() - 1.0).abs() < 1e-6);
        assert!((mgr.dr_scale() - 1.0).abs() < 1e-6);
        assert!(mgr.reward_multipliers().is_empty());
        assert_eq!(mgr.reward_weight_scale("anything"), 1.0);
        // terrain_cols[w] = w % 2 -> [0, 1, 0, 1] at row 0.
        assert_eq!(mgr.spawn_tile_index(0), 0);
        assert_eq!(mgr.spawn_tile_index(1), 1);
        assert_eq!(mgr.spawn_tile_index(2), 0);
        assert_eq!(mgr.spawn_tile_index(3), 1);
    }

    #[test]
    fn terrain_levels_promotes_demotes_clamps_and_updates_tiles() {
        let cfg = terrain_cfg(Some(2));
        let mut mgr = CurriculumManager::new(&cfg, 4, 4, 3).unwrap();

        // World 0: high travel ratio -> promote (0 -> 1)
        // World 1: mid travel ratio -> hold (0 -> 0)
        // World 2: fell with sufficient command -> demote clamped at 0
        // World 3: tiny commanded_distance -> ignored even if fell
        // World 99: out of bounds -> ignored
        mgr.on_episode_end(&[
            (
                0,
                EpisodeTerrainStats {
                    distance_traveled: 7.5,
                    commanded_distance: 10.0,
                    fell: false,
                },
            ),
            (
                1,
                EpisodeTerrainStats {
                    distance_traveled: 5.0,
                    commanded_distance: 10.0,
                    fell: false,
                },
            ),
            (
                2,
                EpisodeTerrainStats {
                    distance_traveled: 1.0,
                    commanded_distance: 10.0,
                    fell: true,
                },
            ),
            (
                3,
                EpisodeTerrainStats {
                    distance_traveled: 0.0,
                    commanded_distance: 0.25,
                    fell: true,
                },
            ),
            (
                99,
                EpisodeTerrainStats {
                    distance_traveled: 10.0,
                    commanded_distance: 10.0,
                    fell: false,
                },
            ),
        ]);
        assert_eq!(mgr.terrain_levels(), &[1, 0, 0, 0]);
        assert_eq!(mgr.spawn_tile_index(0), 3); // row 1 * 3 cols + (0 % 3)

        // Promote world 0 to max_level = 2, then try promoting past 2 (stays at 2).
        for _ in 0..3 {
            mgr.on_episode_end(&[(
                0,
                EpisodeTerrainStats {
                    distance_traveled: 7.0,
                    commanded_distance: 10.0,
                    fell: false,
                },
            )]);
        }
        assert_eq!(mgr.terrain_levels(), &[2, 0, 0, 0]);
        assert_eq!(mgr.spawn_tile_index(0), 6); // row 2 * 3 + 0

        let snap = mgr.snapshot();
        assert!((snap.mean_terrain_level - 0.5).abs() < 1e-12);
        assert_eq!(snap.max_terrain_level, 2);

        // Low ratio demotes world 0 (2 -> 1); falling demotes again (1 -> 0).
        mgr.on_episode_end(&[(
            0,
            EpisodeTerrainStats {
                distance_traveled: 2.9,
                commanded_distance: 10.0,
                fell: false,
            },
        )]);
        assert_eq!(mgr.terrain_levels()[0], 1);

        mgr.on_episode_end(&[(
            0,
            EpisodeTerrainStats {
                distance_traveled: 9.0,
                commanded_distance: 10.0,
                fell: true,
            },
        )]);
        assert_eq!(mgr.terrain_levels()[0], 0);
    }

    #[test]
    fn terrain_levels_absent_is_noop_and_reset_validates() {
        let mut no_terrain =
            CurriculumManager::new(&CurriculumManagerCfg::default(), 3, 4, 2).unwrap();
        no_terrain.on_episode_end(&[(
            0,
            EpisodeTerrainStats {
                distance_traveled: 10.0,
                commanded_distance: 10.0,
                fell: false,
            },
        )]);
        assert_eq!(no_terrain.terrain_levels(), &[0, 0, 0]);

        // Length mismatch and out-of-bounds level fail without mutating state.
        assert!(no_terrain.reset_world_levels(vec![1, 2]).is_err());
        assert!(no_terrain.reset_world_levels(vec![0, 4, 1]).is_err());
        assert_eq!(no_terrain.terrain_levels(), &[0, 0, 0]);

        no_terrain.reset_world_levels(vec![1, 3, 2]).unwrap();
        assert_eq!(no_terrain.terrain_levels(), &[1, 3, 2]);
        assert_eq!(no_terrain.spawn_tile_index(1), 3 * 2 + 1);
    }

    fn vel_metrics(err: f64) -> BTreeMap<String, f64> {
        BTreeMap::from([("vel/lin_err".into(), err)])
    }

    #[test]
    fn command_vel_range_ramps_linearly_and_respects_error_gate() {
        let ungated = CurriculumManagerCfg {
            terms: vec![CurriculumTermCfg {
                name: "cmd_vel".into(),
                term: CurriculumTerm::CommandVelRange {
                    initial_scale: 0.2,
                    start_update: 10,
                    end_update: 30,
                    max_lin_vel_err: None,
                    metric_key: None,
                },
            }],
        };
        let mut mgr = CurriculumManager::new(&ungated, 2, 1, 1).unwrap();
        assert!((mgr.command_vel_scale() - 0.2).abs() < 1e-6);

        assert!((mgr.on_update(5, &vel_metrics(99.0)).command_vel_scale - 0.2).abs() < 1e-6);
        assert!((mgr.on_update(20, &vel_metrics(99.0)).command_vel_scale - 0.6).abs() < 1e-6);
        assert!((mgr.on_update(40, &vel_metrics(99.0)).command_vel_scale - 1.0).abs() < 1e-6);

        let gated = CurriculumManagerCfg {
            terms: vec![CurriculumTermCfg {
                name: "cmd_vel".into(),
                term: CurriculumTerm::CommandVelRange {
                    initial_scale: 0.2,
                    start_update: 10,
                    end_update: 30,
                    max_lin_vel_err: Some(0.25),
                    metric_key: None,
                },
            }],
        };
        let mut gated_mgr = CurriculumManager::new(&gated, 2, 1, 1).unwrap();
        assert!((gated_mgr.command_vel_scale() - 0.2).abs() < 1e-6);

        // Missing metric, error above threshold, or non-finite holds current scale.
        assert!((gated_mgr.on_update(20, &BTreeMap::new()).command_vel_scale - 0.2).abs() < 1e-6);
        assert!(
            (gated_mgr
                .on_update(20, &vel_metrics(0.30))
                .command_vel_scale
                - 0.2)
                .abs()
                < 1e-6
        );
        assert!(
            (gated_mgr
                .on_update(20, &vel_metrics(f64::NAN))
                .command_vel_scale
                - 0.2)
                .abs()
                < 1e-6
        );
        assert!(
            (gated_mgr
                .on_update(20, &vel_metrics(f64::INFINITY))
                .command_vel_scale
                - 0.2)
                .abs()
                < 1e-6
        );

        // Error <= threshold advances to 0.6.
        assert!(
            (gated_mgr
                .on_update(20, &vel_metrics(0.25))
                .command_vel_scale
                - 0.6)
                .abs()
                < 1e-6
        );

        // Error above threshold holds at 0.6; earlier update does not regress below 0.6.
        assert!(
            (gated_mgr
                .on_update(25, &vel_metrics(0.40))
                .command_vel_scale
                - 0.6)
                .abs()
                < 1e-6
        );
        assert!(
            (gated_mgr
                .on_update(15, &vel_metrics(0.10))
                .command_vel_scale
                - 0.6)
                .abs()
                < 1e-6
        );

        // Advances to 1.0 once gate passes again.
        assert!(
            (gated_mgr
                .on_update(30, &vel_metrics(0.10))
                .command_vel_scale
                - 1.0)
                .abs()
                < 1e-6
        );

        // Custom metric_key consults the configured metric instead of "vel/lin_err".
        let custom_key_cfg = CurriculumManagerCfg {
            terms: vec![CurriculumTermCfg {
                name: "cmd_vel".into(),
                term: CurriculumTerm::CommandVelRange {
                    initial_scale: 0.2,
                    start_update: 0,
                    end_update: 20,
                    max_lin_vel_err: Some(0.15),
                    metric_key: Some("track/vel_err".into()),
                },
            }],
        };
        let mut custom_mgr = CurriculumManager::new(&custom_key_cfg, 2, 1, 1).unwrap();
        // Default "vel/lin_err" alone does NOT unlock custom key.
        assert!(
            (custom_mgr
                .on_update(10, &vel_metrics(0.01))
                .command_vel_scale
                - 0.2)
                .abs()
                < 1e-6
        );
        let custom_metrics = BTreeMap::from([("track/vel_err".into(), 0.10)]);
        assert!((custom_mgr.on_update(10, &custom_metrics).command_vel_scale - 0.6).abs() < 1e-6);
    }

    #[test]
    fn domain_rand_scale_ramps_for_rma() {
        let cfg = CurriculumManagerCfg {
            terms: vec![CurriculumTermCfg {
                name: "dr_ramp".into(),
                term: CurriculumTerm::DomainRandScale {
                    initial_scale: 0.25,
                    start_update: 100,
                    end_update: 500,
                },
            }],
        };
        let mut mgr = CurriculumManager::new(&cfg, 2, 1, 1).unwrap();
        assert!((mgr.dr_scale() - 0.25).abs() < 1e-6);

        let empty = BTreeMap::new();
        assert!((mgr.on_update(0, &empty).dr_scale - 0.25).abs() < 1e-6);
        assert!((mgr.on_update(100, &empty).dr_scale - 0.25).abs() < 1e-6);
        assert!((mgr.on_update(300, &empty).dr_scale - 0.625).abs() < 1e-6);
        assert!((mgr.on_update(500, &empty).dr_scale - 1.0).abs() < 1e-6);
        assert!((mgr.on_update(900, &empty).dr_scale - 1.0).abs() < 1e-6);
        assert_eq!(mgr.last_update(), 900);
    }

    #[test]
    fn reward_weight_schedule_switches_at_boundaries_even_when_unsorted() {
        let cfg = CurriculumManagerCfg {
            terms: vec![
                CurriculumTermCfg {
                    name: "pose_sched".into(),
                    term: CurriculumTerm::RewardWeightSchedule {
                        reward_name: "pose_err".into(),
                        stages: vec![
                            RewardStage {
                                after_update: 200,
                                weight_scale: 0.25,
                            },
                            RewardStage {
                                after_update: 50,
                                weight_scale: 1.5,
                            },
                            RewardStage {
                                after_update: 100,
                                weight_scale: 0.75,
                            },
                        ],
                    },
                },
                CurriculumTermCfg {
                    name: "energy_sched".into(),
                    term: CurriculumTerm::RewardWeightSchedule {
                        reward_name: "energy".into(),
                        stages: vec![
                            RewardStage {
                                after_update: 10,
                                weight_scale: 2.0,
                            },
                            RewardStage {
                                after_update: 0,
                                weight_scale: 0.5,
                            },
                        ],
                    },
                },
            ],
        };

        let mut mgr = CurriculumManager::new(&cfg, 2, 1, 1).unwrap();
        assert!((mgr.reward_weight_scale("pose_err") - 1.0).abs() < 1e-12);
        assert!((mgr.reward_weight_scale("energy") - 0.5).abs() < 1e-12);
        assert_eq!(mgr.reward_multipliers().get("pose_err"), Some(&1.0));
        assert_eq!(mgr.reward_multipliers().get("energy"), Some(&0.5));

        let empty = BTreeMap::new();
        mgr.on_update(10, &empty);
        assert!((mgr.reward_weight_scale("pose_err") - 1.0).abs() < 1e-12);
        assert!((mgr.reward_weight_scale("energy") - 2.0).abs() < 1e-12);

        mgr.on_update(49, &empty);
        assert!((mgr.reward_weight_scale("pose_err") - 1.0).abs() < 1e-12);

        mgr.on_update(50, &empty);
        assert!((mgr.reward_weight_scale("pose_err") - 1.5).abs() < 1e-12);

        mgr.on_update(99, &empty);
        assert!((mgr.reward_weight_scale("pose_err") - 1.5).abs() < 1e-12);

        mgr.on_update(100, &empty);
        assert!((mgr.reward_weight_scale("pose_err") - 0.75).abs() < 1e-12);

        mgr.on_update(199, &empty);
        assert!((mgr.reward_weight_scale("pose_err") - 0.75).abs() < 1e-12);

        mgr.on_update(200, &empty);
        assert!((mgr.reward_weight_scale("pose_err") - 0.25).abs() < 1e-12);

        mgr.on_update(500, &empty);
        assert!((mgr.reward_weight_scale("pose_err") - 0.25).abs() < 1e-12);
    }

    #[test]
    fn curriculum_state_dict_json_roundtrip_and_resize_clamp() {
        let mut cfg = CurriculumManagerCfg::rough_locomotion();
        cfg.upsert(CurriculumTermCfg {
            name: "cmd_vel".into(),
            term: CurriculumTerm::CommandVelRange {
                initial_scale: 0.3,
                start_update: 0,
                end_update: 100,
                max_lin_vel_err: Some(0.5),
                metric_key: None,
            },
        });
        cfg.upsert(CurriculumTermCfg {
            name: "rew_sched".into(),
            term: CurriculumTerm::RewardWeightSchedule {
                reward_name: "action_l2".into(),
                stages: vec![RewardStage {
                    after_update: 10,
                    weight_scale: 2.25,
                }],
            },
        });

        // Default CurriculumState has unit scales (1.0) so uninitialized restores don't zero DR/cmd.
        let default_state = CurriculumState::default();
        assert!((default_state.command_vel_scale - 1.0).abs() < 1e-6);
        assert!((default_state.dr_scale - 1.0).abs() < 1e-6);

        let mut src = CurriculumManager::new(&cfg, 3, 5, 2).unwrap();
        src.reset_world_levels(vec![1, 4, 2]).unwrap();
        src.on_update(50, &vel_metrics(0.2));

        let saved = src.state_dict();
        let json = serde_json::to_string(&saved).expect("serialize CurriculumState");
        let restored: CurriculumState =
            serde_json::from_str(&json).expect("deserialize CurriculumState");
        assert_eq!(restored, saved);

        // Exact restore into identical geometry.
        let mut dst = CurriculumManager::new(&cfg, 3, 5, 2).unwrap();
        dst.load_state_dict(&restored).unwrap();
        assert_eq!(dst.state_dict(), saved);

        // Resume with different num_worlds (5) and fewer terrain rows (3 -> max row = 2):
        // tiles [1, 4, 2] -> [1, 4, 2, 1, 4], clamped to 2 -> [1, 2, 2, 1, 2].
        let mut resized = CurriculumManager::new(&cfg, 5, 3, 2).unwrap();
        resized.load_state_dict(&restored).unwrap();
        assert_eq!(resized.terrain_levels(), &[1, 2, 2, 1, 2]);
        assert!((resized.command_vel_scale() - saved.command_vel_scale).abs() < 1e-6);
        assert!((resized.dr_scale() - saved.dr_scale).abs() < 1e-6);
        assert_eq!(resized.last_update(), 50);
        assert!((resized.reward_weight_scale("action_l2") - 2.25).abs() < 1e-12);

        // Explicit TerrainLevels::max_level is enforced in load_state_dict and reset_world_levels.
        let mut capped_cfg = cfg.clone();
        capped_cfg.upsert(CurriculumTermCfg {
            name: "terrain_levels".into(),
            term: CurriculumTerm::TerrainLevels {
                promote_frac: 0.65,
                demote_frac: 0.35,
                max_level: Some(1),
            },
        });
        let mut capped = CurriculumManager::new(&capped_cfg, 3, 5, 2).unwrap();
        capped.load_state_dict(&restored).unwrap();
        assert_eq!(capped.terrain_levels(), &[1, 1, 1]);
        assert!(capped.reset_world_levels(vec![0, 2, 1]).is_err());

        // Missing configured RewardWeightSchedule key is deterministically backfilled at last_update.
        let mut partial = restored.clone();
        partial.reward_multipliers.clear();
        capped.load_state_dict(&partial).unwrap();
        assert!((capped.reward_weight_scale("action_l2") - 2.25).abs() < 1e-12);

        // Empty and unknown stale reward keys are rejected atomically.
        let mut empty_key = restored.clone();
        empty_key.reward_multipliers.insert("   ".into(), 1.0);
        assert!(resized.load_state_dict(&empty_key).is_err());

        let mut stale_key = restored.clone();
        stale_key
            .reward_multipliers
            .insert("unknown_reward".into(), 1.0);
        assert!(resized.load_state_dict(&stale_key).is_err());

        // Invalid scalar fails atomically without mutating state.
        let mut bad = restored.clone();
        bad.dr_scale = 1.5;
        assert!(resized.load_state_dict(&bad).is_err());
        assert!((resized.dr_scale() - saved.dr_scale).abs() < 1e-6);
    }
}
