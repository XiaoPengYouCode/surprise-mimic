//! Dynamic curriculum manager (`CurriculumManager`) driven by
//! [`nabla_env::CurriculumManagerCfg`].
//!
//! Tracks per-world terrain difficulty levels (`terrain_levels`), velocity command
//! range expansion (`command_vel_range`), staged reward weight multipliers
//! (`reward_weight_schedule`), and RMA-ready progressive domain randomization scaling
//! (`domain_rand_scale`).

use crate::Result;
use nabla_env::{CurriculumManagerCfg, CurriculumSnapshot, CurriculumTerm, RewardStage};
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
        cfg.validate()
            .map_err(|e| crate::Error::Invalid(e.to_string()))?;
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
                _ => {}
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
    pub fn on_update(&mut self, update_idx: u64, mean_lin_vel_err: f32) -> CurriculumSnapshot {
        self.last_update = update_idx;
        for entry in &self.cfg.terms {
            match &entry.term {
                CurriculumTerm::CommandVelRange {
                    initial_scale,
                    start_update,
                    end_update,
                    max_lin_vel_err,
                } => {
                    let scale = linear_ramp(*initial_scale, *start_update, *end_update, update_idx);
                    match max_lin_vel_err {
                        Some(thresh) => {
                            if mean_lin_vel_err.is_finite() && mean_lin_vel_err <= *thresh {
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
                _ => {}
            }
        }
        self.snapshot()
    }

    /// Promotes or demotes terrain difficulty rows for environments that just ended an episode.
    pub fn on_episode_end(&mut self, completed: &[(usize, EpisodeTerrainStats)]) {
        let Some((promote_frac, demote_frac, max_level)) =
            self.cfg.terms.iter().find_map(|entry| match &entry.term {
                CurriculumTerm::TerrainLevels {
                    promote_frac,
                    demote_frac,
                    max_level,
                } => Some((*promote_frac, *demote_frac, *max_level)),
                _ => None,
            })
        else {
            return;
        };

        let max_row = max_level.map_or(self.num_rows.saturating_sub(1), |m| {
            m.min(self.num_rows.saturating_sub(1))
        });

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

    /// Replaces per-world terrain difficulty levels after validating length and grid bounds.
    pub fn reset_world_levels(&mut self, levels: Vec<usize>) -> Result<()> {
        if levels.len() != self.terrain_levels.len() {
            return Err(crate::Error::Invalid(format!(
                "expected {} terrain levels, got {}",
                self.terrain_levels.len(),
                levels.len()
            )));
        }
        if let Some((idx, &lvl)) = levels
            .iter()
            .enumerate()
            .find(|(_, lvl)| **lvl >= self.num_rows)
        {
            return Err(crate::Error::Invalid(format!(
                "terrain level {lvl} at world {idx} out of bounds for {} rows",
                self.num_rows
            )));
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
    use nabla_env::CurriculumTermCfg;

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
                },
            }],
        };
        let mut mgr = CurriculumManager::new(&ungated, 2, 1, 1).unwrap();
        assert!((mgr.command_vel_scale() - 0.2).abs() < 1e-6);

        assert!((mgr.on_update(5, 99.0).command_vel_scale - 0.2).abs() < 1e-6);
        assert!((mgr.on_update(20, 99.0).command_vel_scale - 0.6).abs() < 1e-6);
        assert!((mgr.on_update(40, 99.0).command_vel_scale - 1.0).abs() < 1e-6);

        let gated = CurriculumManagerCfg {
            terms: vec![CurriculumTermCfg {
                name: "cmd_vel".into(),
                term: CurriculumTerm::CommandVelRange {
                    initial_scale: 0.2,
                    start_update: 10,
                    end_update: 30,
                    max_lin_vel_err: Some(0.25),
                },
            }],
        };
        let mut gated_mgr = CurriculumManager::new(&gated, 2, 1, 1).unwrap();
        assert!((gated_mgr.command_vel_scale() - 0.2).abs() < 1e-6);

        // Error above threshold or non-finite holds current scale.
        assert!((gated_mgr.on_update(20, 0.30).command_vel_scale - 0.2).abs() < 1e-6);
        assert!((gated_mgr.on_update(20, f32::NAN).command_vel_scale - 0.2).abs() < 1e-6);
        assert!((gated_mgr.on_update(20, f32::INFINITY).command_vel_scale - 0.2).abs() < 1e-6);

        // Error <= threshold advances to 0.6.
        assert!((gated_mgr.on_update(20, 0.25).command_vel_scale - 0.6).abs() < 1e-6);

        // Error above threshold holds at 0.6; earlier update does not regress below 0.6.
        assert!((gated_mgr.on_update(25, 0.40).command_vel_scale - 0.6).abs() < 1e-6);
        assert!((gated_mgr.on_update(15, 0.10).command_vel_scale - 0.6).abs() < 1e-6);

        // Advances to 1.0 once gate passes again.
        assert!((gated_mgr.on_update(30, 0.10).command_vel_scale - 1.0).abs() < 1e-6);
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

        assert!((mgr.on_update(0, 0.0).dr_scale - 0.25).abs() < 1e-6);
        assert!((mgr.on_update(100, 0.0).dr_scale - 0.25).abs() < 1e-6);
        assert!((mgr.on_update(300, 0.0).dr_scale - 0.625).abs() < 1e-6);
        assert!((mgr.on_update(500, 0.0).dr_scale - 1.0).abs() < 1e-6);
        assert!((mgr.on_update(900, 0.0).dr_scale - 1.0).abs() < 1e-6);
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

        mgr.on_update(10, 0.0);
        assert!((mgr.reward_weight_scale("pose_err") - 1.0).abs() < 1e-12);
        assert!((mgr.reward_weight_scale("energy") - 2.0).abs() < 1e-12);

        mgr.on_update(49, 0.0);
        assert!((mgr.reward_weight_scale("pose_err") - 1.0).abs() < 1e-12);

        mgr.on_update(50, 0.0);
        assert!((mgr.reward_weight_scale("pose_err") - 1.5).abs() < 1e-12);

        mgr.on_update(99, 0.0);
        assert!((mgr.reward_weight_scale("pose_err") - 1.5).abs() < 1e-12);

        mgr.on_update(100, 0.0);
        assert!((mgr.reward_weight_scale("pose_err") - 0.75).abs() < 1e-12);

        mgr.on_update(199, 0.0);
        assert!((mgr.reward_weight_scale("pose_err") - 0.75).abs() < 1e-12);

        mgr.on_update(200, 0.0);
        assert!((mgr.reward_weight_scale("pose_err") - 0.25).abs() < 1e-12);

        mgr.on_update(500, 0.0);
        assert!((mgr.reward_weight_scale("pose_err") - 0.25).abs() < 1e-12);
    }
}
