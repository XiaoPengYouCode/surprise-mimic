//! Strongly-typed motion-tracking environment configuration and plugin registration,
//! mirroring BeyondMimic's `whole_body_tracking/tasks/tracking/tracking_env_cfg.py`.
//!
//! Declares [`TrackingEnvCfg`], [`TrackingRewardsCfg`], and [`TrackingTerminationsCfg`] for
//! compile-time-checked task composition and field-level customization, registers all `"mimic::*"`
//! MDP terms and the four `Surprise-Mimic-*` presets into `surprise_lab`, and constructs
//! [`EnvBuildOptions`] wiring a [`MotionLibrary`] and base controller into
//! [`surprise_lab::envs::ManagerBasedRlEnv`].

use crate::base_policy::{BeniOnnxBase, BeniOnnxBaseController};
use crate::error::Result;
use crate::mdp;
use crate::mdp::commands::{
    EXTRA_MOTION_LIBRARY, IntraGroupBalance, MotionCommandParams, MotionReferenceBaseController,
    MotionSamplingCfg, MotionSamplingGroup,
};
use crate::mdp::rewards::{
    FootLandingImpactParams, SoftLandingAbsorptionParams, StdParams, TermBarrierParams,
};
use crate::motion::MotionLibrary;
use burn::tensor::Device;
use serde::{Deserialize, Serialize};
use std::sync::{Arc, Once};
use surprise_lab::assets::Model;
use surprise_lab::envs::mdp::rewards::TorsoClearanceParams;
use surprise_lab::envs::{
    CommandManagerCfg, EnvBuildOptions, EventManagerCfg, EventMode, EventTerm, EventTermCfg,
    ManagerBasedRlEnvCfg, ObsGroupCfg, ObservationManagerCfg, PushGate, RewardManagerCfg,
    RewardTermCfg, SimCfg, TerminationManagerCfg, TerminationTermCfg, WeightedTerm,
};
use surprise_lab::managers::{
    ActionManagerCfg, BaseController, CurriculumManagerCfg, MetricsManagerCfg,
};
use surprise_lab::registry::register_env_task;
use surprise_lab::scene::InteractiveSceneCfg;
use surprise_lab::sensors::SensorManagerCfg;
use surprise_lab::terrains::TerrainCfg;

/// Default clean humanoid whole-body motion tracking task on flat ground.
pub const TASK_HUMANOID_FLAT: &str = "Surprise-Mimic-Humanoid-Flat-v0";
/// Humanoid whole-body motion tracking with pelvis orientation and foot contact/landing shaping.
pub const TASK_HUMANOID_GROUNDED: &str = "Surprise-Mimic-Humanoid-Grounded-v0";
/// Humanoid whole-body motion tracking with BeyondMimic-style upright periodic push recovery.
pub const TASK_HUMANOID_PUSH: &str = "Surprise-Mimic-Humanoid-Push-v0";
/// RoboParty RP1 whole-body motion tracking (grounded shaping, 50% mirroring, 70:30 LAFAN1:OmniXtreme).
pub const TASK_RP1_GROUNDED: &str = "Surprise-Mimic-RP1-Grounded-v0";
/// Wheeled-legged Beni stunt tracking with upper-body clearance guard and soft-landing absorption.
pub const TASK_BENI_STUNTS: &str = "Surprise-Mimic-Beni-Stunts-v0";

fn humanoid_default_sampling() -> MotionSamplingCfg {
    MotionSamplingCfg::weighted_groups([
        MotionSamplingGroup::new("lafan1", ["lafan1/*"], 0.70),
        MotionSamplingGroup::new("omnixtreme", ["omnixtreme/*"], 0.30)
            .with_intra_group(IntraGroupBalance::UniformClips),
    ])
    .with_unmatched_weight(1.0)
}

static PLUGIN_INIT: Once = Once::new();

/// Strongly-typed motion-tracking reward configuration mirroring BeyondMimic's `RewardsCfg`.
///
/// Setting any field to `None` disables that reward term; mutating `.weight` or `.params` directly
/// customizes it without string-keyed lookups.
#[derive(Clone, Debug, PartialEq, Default, Serialize, Deserialize)]
pub struct TrackingRewardsCfg {
    #[serde(default)]
    pub body_pos: Option<WeightedTerm<StdParams>>,
    #[serde(default)]
    pub body_ori: Option<WeightedTerm<StdParams>>,
    #[serde(default)]
    pub body_lin_vel: Option<WeightedTerm<StdParams>>,
    #[serde(default)]
    pub body_ang_vel: Option<WeightedTerm<StdParams>>,
    #[serde(default)]
    pub root_pos: Option<WeightedTerm<StdParams>>,
    #[serde(default)]
    pub root_ori: Option<WeightedTerm<StdParams>>,
    #[serde(default)]
    pub action_rate: Option<f64>,
    #[serde(default)]
    pub joint_limit: Option<f64>,
    #[serde(default)]
    pub term_barrier: Option<WeightedTerm<TermBarrierParams>>,
    #[serde(default)]
    pub pelvis_ori: Option<WeightedTerm<StdParams>>,
    #[serde(default)]
    pub foot_pos: Option<WeightedTerm<StdParams>>,
    #[serde(default)]
    pub foot_ori: Option<WeightedTerm<StdParams>>,
    #[serde(default)]
    pub foot_landing_impact: Option<WeightedTerm<FootLandingImpactParams>>,
    #[serde(default)]
    pub torso_clearance: Option<WeightedTerm<TorsoClearanceParams>>,
    #[serde(default)]
    pub soft_landing: Option<WeightedTerm<SoftLandingAbsorptionParams>>,
    #[serde(default)]
    pub extra: Vec<RewardTermCfg>,
}

impl TrackingRewardsCfg {
    /// Lowers this typed reward configuration into a declarative [`RewardManagerCfg`].
    #[must_use]
    pub fn into_manager_cfg(self) -> RewardManagerCfg {
        let mut terms = Vec::with_capacity(15 + self.extra.len());
        if let Some(t) = self.body_pos {
            terms.push(mdp::rewards::body_pos("body_pos", t.weight, t.params.std));
        }
        if let Some(t) = self.body_ori {
            terms.push(mdp::rewards::body_ori("body_ori", t.weight, t.params.std));
        }
        if let Some(t) = self.body_lin_vel {
            terms.push(mdp::rewards::body_lin_vel(
                "body_lin_vel",
                t.weight,
                t.params.std,
            ));
        }
        if let Some(t) = self.body_ang_vel {
            terms.push(mdp::rewards::body_ang_vel(
                "body_ang_vel",
                t.weight,
                t.params.std,
            ));
        }
        if let Some(t) = self.root_pos {
            terms.push(mdp::rewards::root_pos("root_pos", t.weight, t.params.std));
        }
        if let Some(t) = self.root_ori {
            terms.push(mdp::rewards::root_ori("root_ori", t.weight, t.params.std));
        }
        if let Some(weight) = self.action_rate {
            terms.push(surprise_lab::envs::mdp::rewards::action_rate_sum_l2(
                "action_rate",
                weight,
            ));
        }
        if let Some(weight) = self.joint_limit {
            terms.push(surprise_lab::envs::mdp::rewards::joint_pos_limits(
                "joint_limit",
                weight,
            ));
        }
        if let Some(t) = self.term_barrier {
            terms.push(mdp::rewards::term_barrier(
                "term_barrier",
                t.weight,
                t.params.height_margin,
                t.params.height_scale,
                t.params.tilt_margin,
                t.params.tilt_scale,
            ));
        }
        if let Some(t) = self.pelvis_ori {
            terms.push(mdp::rewards::pelvis_ori(
                "pelvis_ori",
                t.weight,
                t.params.std,
            ));
        }
        if let Some(t) = self.foot_pos {
            terms.push(mdp::rewards::foot_pos("foot_pos", t.weight, t.params.std));
        }
        if let Some(t) = self.foot_ori {
            terms.push(mdp::rewards::foot_ori("foot_ori", t.weight, t.params.std));
        }
        if let Some(t) = self.foot_landing_impact {
            terms.push(mdp::rewards::foot_landing_impact(
                "foot_landing_impact",
                t.weight,
                t.params.height,
                t.params.height_scale,
                t.params.vel_tol,
            ));
        }
        if let Some(t) = self.torso_clearance {
            terms.push(surprise_lab::envs::mdp::rewards::torso_clearance_penalty(
                "torso_clearance",
                t.weight,
                t.params.margin,
                t.params.linear,
                t.params.quadratic,
            ));
        }
        if let Some(t) = self.soft_landing {
            terms.push(mdp::rewards::soft_landing_absorption(
                "soft_landing",
                t.weight,
                t.params,
            ));
        }
        let mut cfg = RewardManagerCfg { terms };
        for term in self.extra {
            cfg.upsert(term);
        }
        cfg
    }
}

/// Strongly-typed motion-tracking termination configuration mirroring BeyondMimic's
/// `TerminationsCfg`.
///
/// Setting an `Option` threshold to `None` or a `bool` flag to `false` disables that termination.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrackingTerminationsCfg {
    #[serde(default)]
    pub height_error: Option<f64>,
    #[serde(default)]
    pub tilt_error: Option<f64>,
    #[serde(default)]
    pub non_finite: bool,
    #[serde(default)]
    pub clip_end: bool,
    #[serde(default)]
    pub time_out: Option<u32>,
    #[serde(default)]
    pub torso_clearance: Option<f64>,
    #[serde(default)]
    pub extra: Vec<TerminationTermCfg>,
}

impl TrackingTerminationsCfg {
    /// Lowers this typed termination configuration into a declarative [`TerminationManagerCfg`].
    #[must_use]
    pub fn into_manager_cfg(self) -> TerminationManagerCfg {
        let mut terms = Vec::with_capacity(6 + self.extra.len());
        if let Some(threshold) = self.height_error {
            terms.push(mdp::terminations::height_error("height_error", threshold));
        }
        if let Some(threshold) = self.tilt_error {
            terms.push(mdp::terminations::tilt_error("tilt_error", threshold));
        }
        if self.non_finite {
            terms.push(surprise_lab::envs::mdp::terminations::non_finite_state(
                "non_finite",
            ));
        }
        if self.clip_end {
            terms.push(mdp::terminations::clip_end("clip_end"));
        }
        if let Some(max_steps) = self.time_out {
            terms.push(surprise_lab::envs::mdp::terminations::time_out(
                "time_out",
                Some(max_steps),
            ));
        }
        if let Some(min_clearance) = self.torso_clearance {
            terms.push(surprise_lab::envs::mdp::terminations::torso_clearance(
                "torso_clearance",
                min_clearance,
            ));
        }
        let mut cfg = TerminationManagerCfg { terms };
        for term in self.extra {
            cfg.upsert(term);
        }
        cfg
    }
}

/// Strongly-typed whole-body motion-tracking environment configuration, mirroring BeyondMimic's
/// `@configclass TrackingEnvCfg` (`whole_body_tracking/tasks/tracking/tracking_env_cfg.py`).
///
/// Prefer mutating fields directly or composing helpers (`enable_grounded_shaping`,
/// `enable_upright_push`) and lowering via [`Self::into_env_cfg`] / `From<TrackingEnvCfg>` instead
/// of string-keyed patching.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrackingEnvCfg {
    pub task_id: String,
    pub sim: SimCfg,
    #[serde(default)]
    pub scene: InteractiveSceneCfg,
    pub terrain: TerrainCfg,
    pub actions: ActionManagerCfg,
    pub sensors: SensorManagerCfg,
    pub motion: MotionCommandParams,
    pub history_len: usize,
    pub enable_corruption: bool,
    pub events: EventManagerCfg,
    pub rewards: TrackingRewardsCfg,
    pub terminations: TrackingTerminationsCfg,
    pub curriculum: CurriculumManagerCfg,
    pub metrics: MetricsManagerCfg,
}

impl TrackingEnvCfg {
    /// Clean humanoid whole-body motion tracking on flat ground (`Surprise-Mimic-Humanoid-Flat-v0`).
    #[must_use]
    pub fn flat() -> Self {
        let sim = SimCfg::default();
        Self {
            task_id: TASK_HUMANOID_FLAT.into(),
            sim,
            scene: InteractiveSceneCfg::default(),
            terrain: TerrainCfg::Plane,
            actions: ActionManagerCfg::model_default(),
            sensors: SensorManagerCfg::default(),
            motion: MotionCommandParams {
                mirror_prob: 0.5,
                sampling: humanoid_default_sampling(),
                ..MotionCommandParams::default()
            },
            history_len: 10,
            enable_corruption: true,
            events: EventManagerCfg::standard_reset_dr(),
            rewards: TrackingRewardsCfg {
                body_pos: Some(WeightedTerm::new(1.0, StdParams { std: 0.3 })),
                body_ori: Some(WeightedTerm::new(1.0, StdParams { std: 0.4 })),
                body_lin_vel: Some(WeightedTerm::new(1.0, StdParams { std: 1.0 })),
                body_ang_vel: Some(WeightedTerm::new(1.0, StdParams { std: 314.0 / 100.0 })),
                root_pos: Some(WeightedTerm::new(0.5, StdParams { std: 0.3 })),
                root_ori: Some(WeightedTerm::new(0.5, StdParams { std: 0.4 })),
                action_rate: Some(-0.1),
                joint_limit: Some(-2.0),
                term_barrier: Some(WeightedTerm::new(-2.0, TermBarrierParams::default())),
                pelvis_ori: None,
                foot_pos: None,
                foot_ori: None,
                foot_landing_impact: None,
                torso_clearance: None,
                soft_landing: None,
                extra: Vec::new(),
            },
            terminations: TrackingTerminationsCfg {
                height_error: Some(0.25),
                tilt_error: Some(0.8),
                non_finite: true,
                clip_end: true,
                time_out: Some(sim.episode_max_steps),
                torso_clearance: None,
                extra: Vec::new(),
            },
            curriculum: CurriculumManagerCfg::default(),
            metrics: MetricsManagerCfg::standard_motion_tracking(),
        }
    }

    /// Humanoid whole-body motion tracking with pelvis and foot orientation shaping
    /// (`Surprise-Mimic-Humanoid-Grounded-v0`).
    #[must_use]
    pub fn grounded() -> Self {
        let mut cfg = Self::flat();
        cfg.task_id = TASK_HUMANOID_GROUNDED.into();
        cfg.enable_grounded_shaping();
        cfg
    }

    /// Humanoid motion tracking with BeyondMimic-style upright periodic push recovery
    /// (`Surprise-Mimic-Humanoid-Push-v0`).
    #[must_use]
    pub fn push() -> Self {
        let mut cfg = Self::flat();
        cfg.task_id = TASK_HUMANOID_PUSH.into();
        cfg.enable_upright_push();
        cfg
    }

    /// RoboParty RP1 whole-body motion tracking with pelvis/foot orientation shaping,
    /// 50% on-the-fly sagittal mirroring, and 70:30 LAFAN1:OmniXtreme group sampling
    /// (`Surprise-Mimic-RP1-Grounded-v0`).
    #[must_use]
    pub fn rp1_grounded() -> Self {
        let mut cfg = Self::grounded();
        cfg.task_id = TASK_RP1_GROUNDED.into();
        cfg
    }

    /// Wheeled-legged Beni stunt tracking with upper-body clearance guard and soft-landing bonuses
    /// (`Surprise-Mimic-Beni-Stunts-v0`).
    #[must_use]
    pub fn beni_stunts() -> Self {
        let mut cfg = Self::flat();
        cfg.task_id = TASK_BENI_STUNTS.into();
        cfg.motion.mirror_prob = 0.0;
        cfg.motion.sampling = MotionSamplingCfg::default();
        cfg.motion.compute_settle_mask = true;
        cfg.rewards.joint_limit = Some(-3.0);
        cfg.rewards.torso_clearance = Some(WeightedTerm::new(
            -1.0,
            TorsoClearanceParams {
                margin: 0.014,
                linear: 0.08,
                quadratic: 0.16,
            },
        ));
        cfg.rewards.soft_landing = Some(WeightedTerm::new(
            1.0,
            SoftLandingAbsorptionParams::default(),
        ));
        cfg.terminations.torso_clearance = Some(0.002);
        cfg
    }

    /// Enables pelvis and foot orientation shaping rewards.
    pub fn enable_grounded_shaping(&mut self) {
        self.rewards.pelvis_ori = Some(WeightedTerm::new(0.5, StdParams { std: 0.25 }));
        self.rewards.foot_ori = Some(WeightedTerm::new(0.4, StdParams { std: 0.25 }));
    }

    /// Upserts the BeyondMimic-style upright periodic `push_robot` interval event.
    pub fn enable_upright_push(&mut self) {
        self.events.upsert(EventTermCfg::new(
            "push_robot",
            EventMode::Interval {
                prob_per_step: 0.01,
            },
            EventTerm::PushRobot {
                lin_vel: [0.45, 0.45, 0.10],
                ang_vel: [0.40, 0.40, 0.50],
                gate: PushGate::UprightGrounded {
                    min_up_z: 0.85,
                    min_z: 0.58,
                    max_z: 0.92,
                },
            },
        ));
    }

    /// Enables 50% on-the-fly sagittal-plane trajectory mirroring (1× `MotionLibrary` VRAM,
    /// robot-agnostic) during training resets. Stripped automatically by [`Self::into_play`].
    pub fn enable_motion_mirroring(&mut self) {
        self.motion.mirror_prob = 0.5;
    }

    /// Sets an explicit sagittal-plane trajectory mirroring probability in `[0.0, 1.0]`.
    /// Stripped automatically by [`Self::into_play`].
    pub fn set_motion_mirror_prob(&mut self, prob: f32) {
        self.motion.mirror_prob = prob;
    }

    /// Configures the motion sampling prior strategy (`UniformBins`, `UniformClips`, or
    /// `WeightedGroups`) on `self.motion.sampling`.
    pub fn set_motion_sampling(&mut self, sampling: MotionSamplingCfg) {
        self.motion.sampling = sampling;
    }

    /// Configures named weighted sampling groups across heterogeneous datasets (e.g. LAFAN1,
    /// OmniXtreme, stand-balance) directly in the task definition.
    pub fn set_motion_sampling_groups(
        &mut self,
        groups: impl IntoIterator<Item = MotionSamplingGroup>,
    ) {
        self.motion.sampling = MotionSamplingCfg::weighted_groups(groups);
    }

    /// Lowers this typed tracking configuration into a unified [`ManagerBasedRlEnvCfg`].
    #[must_use]
    pub fn into_env_cfg(self) -> ManagerBasedRlEnvCfg {
        mdp::register_terms();
        ManagerBasedRlEnvCfg {
            task_id: self.task_id,
            sim: self.sim,
            scene: self.scene,
            terrain: self.terrain,
            actions: self.actions,
            sensors: self.sensors,
            commands: CommandManagerCfg {
                terms: vec![mdp::commands::motion("motion", self.motion)],
            },
            observations: ObservationManagerCfg {
                enable_corruption: self.enable_corruption,
                groups: vec![
                    ObsGroupCfg {
                        name: "history".into(),
                        history_len: self.history_len,
                        enable_corruption: self.enable_corruption,
                        terms: vec![mdp::observations::proprio("proprio")],
                    },
                    ObsGroupCfg {
                        name: "goal".into(),
                        history_len: 1,
                        enable_corruption: self.enable_corruption,
                        terms: vec![mdp::observations::motion_goal("goal")],
                    },
                    ObsGroupCfg {
                        name: "critic".into(),
                        history_len: 1,
                        enable_corruption: false,
                        terms: vec![mdp::observations::motion_critic("critic")],
                    },
                ],
            },
            events: self.events,
            rewards: self.rewards.into_manager_cfg(),
            terminations: self.terminations.into_manager_cfg(),
            curriculum: self.curriculum,
            metrics: self.metrics,
        }
    }

    /// Lowers this typed tracking configuration into a clean evaluation/play
    /// [`ManagerBasedRlEnvCfg`] with observation noise, interval pushes, and training-only
    /// random trajectory mirroring stripped.
    #[must_use]
    pub fn into_play(mut self) -> ManagerBasedRlEnvCfg {
        self.motion.mirror_prob = 0.0;
        self.into_env_cfg().into_play()
    }
}

impl From<TrackingEnvCfg> for ManagerBasedRlEnvCfg {
    fn from(cfg: TrackingEnvCfg) -> Self {
        cfg.into_env_cfg()
    }
}

/// Registers all `"mimic::*"` MDP term factories and built-in `Surprise-Mimic-*` task presets
/// into `surprise_lab`. Idempotent and thread-safe.
pub fn register_plugin() {
    PLUGIN_INIT.call_once(|| {
        mdp::register_terms();
        let _ = register_env_task(
            TASK_HUMANOID_FLAT,
            "Humanoid whole-body motion tracking on flat ground (50% mirroring, 70:30 LAFAN1:OmniXtreme)",
            "g1",
            |play| {
                let cfg = TrackingEnvCfg::flat();
                Ok(if play { cfg.into_play() } else { cfg.into_env_cfg() })
            },
        );
        let _ = register_env_task(
            TASK_HUMANOID_GROUNDED,
            "Humanoid whole-body motion tracking with pelvis/foot orientation shaping (50% mirroring, 70:30 LAFAN1:OmniXtreme)",
            "g1",
            |play| {
                let cfg = TrackingEnvCfg::grounded();
                Ok(if play { cfg.into_play() } else { cfg.into_env_cfg() })
            },
        );
        let _ = register_env_task(
            TASK_HUMANOID_PUSH,
            "Humanoid whole-body tracking with BeyondMimic-style upright periodic push_robot recovery (50% mirroring, 70:30 LAFAN1:OmniXtreme)",
            "g1",
            |play| {
                let cfg = TrackingEnvCfg::push();
                Ok(if play { cfg.into_play() } else { cfg.into_env_cfg() })
            },
        );
        let _ = register_env_task(
            TASK_RP1_GROUNDED,
            "RoboParty RP1 whole-body motion tracking with pelvis/foot orientation shaping (50% mirroring, 70:30 LAFAN1:OmniXtreme)",
            "rp1",
            |play| {
                let cfg = TrackingEnvCfg::rp1_grounded();
                Ok(if play { cfg.into_play() } else { cfg.into_env_cfg() })
            },
        );
        let _ = register_env_task(
            TASK_BENI_STUNTS,
            "Wheeled-legged Beni stunt tracking with upper-body floor clearance guard and soft-landing absorption",
            "beni",
            |play| {
                let cfg = TrackingEnvCfg::beni_stunts();
                Ok(if play { cfg.into_play() } else { cfg.into_env_cfg() })
            },
        );
    });
}

/// Clean humanoid whole-body motion tracking on flat ground (`Surprise-Mimic-Humanoid-Flat-v0`).
#[must_use]
pub fn humanoid_mimic_flat() -> ManagerBasedRlEnvCfg {
    TrackingEnvCfg::flat().into_env_cfg()
}

/// Humanoid whole-body motion tracking with pelvis and foot orientation shaping
/// (`Surprise-Mimic-Humanoid-Grounded-v0`).
#[must_use]
pub fn humanoid_mimic_grounded() -> ManagerBasedRlEnvCfg {
    TrackingEnvCfg::grounded().into_env_cfg()
}

/// Humanoid motion tracking with BeyondMimic-style upright periodic push recovery
/// (`Surprise-Mimic-Humanoid-Push-v0`).
#[must_use]
pub fn humanoid_mimic_push() -> ManagerBasedRlEnvCfg {
    TrackingEnvCfg::push().into_env_cfg()
}

/// RoboParty RP1 whole-body motion tracking with pelvis/foot orientation shaping,
/// 50% on-the-fly mirroring, and 70:30 LAFAN1:OmniXtreme sampling (`Surprise-Mimic-RP1-Grounded-v0`).
#[must_use]
pub fn rp1_mimic_grounded() -> ManagerBasedRlEnvCfg {
    TrackingEnvCfg::rp1_grounded().into_env_cfg()
}

/// Wheeled-legged Beni stunt tracking with upper-body clearance guard and soft-landing bonuses
/// (`Surprise-Mimic-Beni-Stunts-v0`).
#[must_use]
pub fn beni_stunts() -> ManagerBasedRlEnvCfg {
    TrackingEnvCfg::beni_stunts().into_env_cfg()
}

/// Builds [`EnvBuildOptions`] for constructing a motion-tracking [`surprise_lab::envs::ManagerBasedRlEnv`],
/// registering the plugin, injecting `library` under [`EXTRA_MOTION_LIBRARY`], attaching either
/// [`BeniOnnxBaseController`] or [`MotionReferenceBaseController`], and forwarding `forest`.
pub fn build_mimic_env_options(
    library: Arc<MotionLibrary>,
    model: &Model,
    device: &Device,
    base_policy: Option<Arc<BeniOnnxBase>>,
    forest: Option<Arc<surprise_engine::ForestEngine>>,
) -> Result<EnvBuildOptions> {
    register_plugin();
    let mut options = EnvBuildOptions {
        forest,
        ..EnvBuildOptions::default()
    };
    options
        .extras
        .insert(EXTRA_MOTION_LIBRARY.to_owned(), library);
    let controller: Box<dyn BaseController> = match base_policy {
        Some(policy) => Box::new(BeniOnnxBaseController::new(policy, model, device)),
        None => Box::new(MotionReferenceBaseController::new(model, device)),
    };
    options.base_controller = Some(controller);
    Ok(options)
}

#[cfg(test)]
mod tests {
    use super::*;

    type TestResult<T> = std::result::Result<T, Box<dyn std::error::Error>>;

    #[test]
    fn tracking_env_cfg_direct_field_mutation() -> TestResult<()> {
        let mut cfg = TrackingEnvCfg::flat();
        cfg.rewards.pelvis_ori = Some(WeightedTerm::new(1.25, StdParams { std: 0.12 }));
        cfg.rewards.term_barrier = None;
        cfg.motion.compute_settle_mask = true;
        cfg.terminations.tilt_error = None;
        cfg.history_len = 6;

        let env_cfg = ManagerBasedRlEnvCfg::from(cfg);
        env_cfg.validate()?;

        let pelvis_ori_term = env_cfg
            .rewards
            .terms
            .iter()
            .find(|t| t.name == "pelvis_ori")
            .ok_or("missing pelvis_ori reward")?;
        assert_eq!(pelvis_ori_term.weight, 1.25);
        assert_eq!(pelvis_ori_term.params["std"], serde_json::json!(0.12));
        assert!(
            !env_cfg
                .rewards
                .terms
                .iter()
                .any(|t| t.name == "term_barrier")
        );
        assert!(
            !env_cfg
                .terminations
                .terms
                .iter()
                .any(|t| t.name == "tilt_error")
        );
        assert_eq!(
            env_cfg.observations.group("history").map(|g| g.history_len),
            Some(6)
        );
        let motion_term = env_cfg
            .commands
            .terms
            .iter()
            .find(|t| t.name == "motion")
            .ok_or("missing motion command")?;
        assert_eq!(
            motion_term.params["compute_settle_mask"],
            serde_json::json!(true)
        );
        Ok(())
    }

    #[test]
    fn tracking_env_cfg_compose_grounded_and_push_with_into_play() -> TestResult<()> {
        let mut cfg = TrackingEnvCfg::flat();
        cfg.task_id = "Surprise-Mimic-Humanoid-GroundedPush-v0".into();
        cfg.enable_grounded_shaping();
        cfg.enable_upright_push();

        let train_cfg = cfg.clone().into_env_cfg();
        train_cfg.validate()?;
        assert_eq!(train_cfg.events.interval_pushes().len(), 1);
        assert!(train_cfg.observations.enable_corruption);

        let play_cfg = cfg.into_play();
        play_cfg.validate()?;
        assert_eq!(play_cfg.rewards.terms, train_cfg.rewards.terms);
        assert!(play_cfg.events.interval_pushes().is_empty());
        assert!(!play_cfg.observations.enable_corruption);
        assert!(
            play_cfg
                .observations
                .groups
                .iter()
                .all(|g| !g.enable_corruption)
        );
        Ok(())
    }

    #[test]
    fn tracking_env_cfg_all_four_presets_validate_and_roundtrip_json() -> TestResult<()> {
        let presets = [
            (TrackingEnvCfg::flat(), humanoid_mimic_flat()),
            (TrackingEnvCfg::grounded(), humanoid_mimic_grounded()),
            (TrackingEnvCfg::push(), humanoid_mimic_push()),
            (TrackingEnvCfg::rp1_grounded(), rp1_mimic_grounded()),
            (TrackingEnvCfg::beni_stunts(), beni_stunts()),
        ];

        for (typed, delegated) in presets {
            let typed_json = serde_json::to_string(&typed)?;
            let decoded_typed: TrackingEnvCfg = serde_json::from_str(&typed_json)?;
            assert_eq!(decoded_typed, typed);

            let lowered = decoded_typed.into_env_cfg();
            assert_eq!(lowered, delegated);
            lowered.validate()?;

            let lowered_json = serde_json::to_string(&lowered)?;
            let decoded_lowered: ManagerBasedRlEnvCfg = serde_json::from_str(&lowered_json)?;
            assert_eq!(decoded_lowered, lowered);
            decoded_lowered.validate()?;

            let play = lowered.into_play();
            play.validate()?;
            assert!(play.events.interval_pushes().is_empty());
            assert!(!play.observations.enable_corruption);
        }
        Ok(())
    }

    #[test]
    fn tracking_env_cfg_mirroring_and_sampling_groups_roundtrip_and_into_play() -> TestResult<()> {
        use crate::mdp::commands::{IntraGroupBalance, MotionSamplingPrior};

        let mut cfg = TrackingEnvCfg::flat();
        cfg.task_id = "Surprise-Mimic-RP1-All-v0".into();
        cfg.enable_motion_mirroring();
        cfg.set_motion_sampling_groups([
            MotionSamplingGroup::new("lafan1", ["lafan1/*"], 0.70),
            MotionSamplingGroup::new("omnixtreme", ["omnixtreme/*"], 0.20)
                .with_intra_group(IntraGroupBalance::UniformClips),
            MotionSamplingGroup::new("stand_balance", ["stand_balance/*"], 0.10),
        ]);
        assert_eq!(cfg.motion.mirror_prob, 0.5);
        assert!(matches!(
            cfg.motion.sampling.prior,
            MotionSamplingPrior::WeightedGroups { .. }
        ));

        let json = serde_json::to_string(&cfg)?;
        let roundtripped: TrackingEnvCfg = serde_json::from_str(&json)?;
        assert_eq!(roundtripped, cfg);

        let train_cfg = cfg.clone().into_env_cfg();
        train_cfg.validate()?;
        let train_motion = train_cfg
            .commands
            .terms
            .iter()
            .find(|t| t.name == "motion")
            .ok_or("missing motion command")?;
        assert_eq!(train_motion.params["mirror_prob"], serde_json::json!(0.5));
        assert_eq!(
            train_motion.params["sampling"]["prior"]["kind"],
            serde_json::json!("weighted_groups")
        );

        let play_cfg = cfg.into_play();
        play_cfg.validate()?;
        let play_motion = play_cfg
            .commands
            .terms
            .iter()
            .find(|t| t.name == "motion")
            .ok_or("missing motion command")?;
        assert_eq!(play_motion.params["mirror_prob"], serde_json::json!(0.0));
        Ok(())
    }
}
