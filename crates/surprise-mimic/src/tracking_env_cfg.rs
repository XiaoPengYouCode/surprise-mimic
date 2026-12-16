//! Motion-tracking task presets and plugin registration (mirroring BeyondMimic's
//! `tasks/tracking/tracking_env_cfg.py`).
//!
//! Declares the four `Surprise-Mimic-*` [`ManagerBasedRlEnvCfg`] presets, registers all
//! `"mimic::*"` MDP terms and task presets into `surprise_lab`, and constructs the
//! [`EnvBuildOptions`] wiring a [`MotionLibrary`] and base controller into
//! [`surprise_lab::envs::ManagerBasedRlEnv`].

use crate::base_policy::{BeniOnnxBase, BeniOnnxBaseController};
use crate::error::Result;
use crate::mdp;
use crate::mdp::commands::{
    EXTRA_MOTION_LIBRARY, MotionCommandParams, MotionReferenceBaseController,
};
use crate::mdp::rewards::SoftLandingAbsorptionParams;
use crate::motion::MotionLibrary;
use burn::tensor::Device;
use std::sync::{Arc, Once};
use surprise_lab::assets::Model;
use surprise_lab::envs::{
    CommandManagerCfg, EnvBuildOptions, EventManagerCfg, EventMode, EventTerm, EventTermCfg,
    ManagerBasedRlEnvCfg, ObsGroupCfg, ObservationManagerCfg, PushGate, RewardManagerCfg, SimCfg,
    TerminationManagerCfg,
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
/// Wheeled-legged Beni stunt tracking with upper-body clearance guard and soft-landing absorption.
pub const TASK_BENI_STUNTS: &str = "Surprise-Mimic-Beni-Stunts-v0";

static PLUGIN_INIT: Once = Once::new();

/// Registers all `"mimic::*"` MDP term factories and all four `Surprise-Mimic-*` task presets
/// into `surprise_lab`. Idempotent and thread-safe.
pub fn register_plugin() {
    PLUGIN_INIT.call_once(|| {
        mdp::register_terms();
        let _ = register_env_task(
            TASK_HUMANOID_FLAT,
            "Humanoid whole-body motion tracking on flat ground (clean tracking rewards, no torso-clearance kill)",
            "g1",
            |play| {
                let cfg = humanoid_mimic_flat();
                Ok(if play { cfg.into_play() } else { cfg })
            },
        );
        let _ = register_env_task(
            TASK_HUMANOID_GROUNDED,
            "Humanoid whole-body motion tracking with pelvis orientation and foot contact/landing shaping",
            "g1",
            |play| {
                let cfg = humanoid_mimic_grounded();
                Ok(if play { cfg.into_play() } else { cfg })
            },
        );
        let _ = register_env_task(
            TASK_HUMANOID_PUSH,
            "Humanoid whole-body tracking with BeyondMimic-style upright periodic push_robot recovery",
            "g1",
            |play| {
                let cfg = humanoid_mimic_push();
                Ok(if play { cfg.into_play() } else { cfg })
            },
        );
        let _ = register_env_task(
            TASK_BENI_STUNTS,
            "Wheeled-legged Beni stunt tracking with upper-body floor clearance guard and soft-landing absorption",
            "beni",
            |play| {
                let cfg = beni_stunts();
                Ok(if play { cfg.into_play() } else { cfg })
            },
        );
    });
}

/// Clean humanoid whole-body motion tracking on flat ground (`Surprise-Mimic-Humanoid-Flat-v0`).
#[must_use]
pub fn humanoid_mimic_flat() -> ManagerBasedRlEnvCfg {
    mdp::register_terms();
    let sim = SimCfg::default();
    ManagerBasedRlEnvCfg {
        task_id: TASK_HUMANOID_FLAT.into(),
        sim,
        scene: InteractiveSceneCfg::default(),
        terrain: TerrainCfg::Plane,
        actions: ActionManagerCfg::model_default(),
        sensors: SensorManagerCfg::default(),
        commands: CommandManagerCfg {
            terms: vec![mdp::commands::motion(
                "motion",
                MotionCommandParams::default(),
            )],
        },
        observations: ObservationManagerCfg {
            enable_corruption: true,
            groups: vec![
                ObsGroupCfg {
                    name: "history".into(),
                    history_len: 10,
                    enable_corruption: true,
                    terms: vec![mdp::observations::proprio("proprio")],
                },
                ObsGroupCfg {
                    name: "goal".into(),
                    history_len: 1,
                    enable_corruption: true,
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
        events: EventManagerCfg::standard_reset_dr(),
        rewards: RewardManagerCfg {
            terms: vec![
                mdp::rewards::body_pos("body_pos", 1.0, 0.3),
                mdp::rewards::body_ori("body_ori", 1.0, 0.4),
                mdp::rewards::body_lin_vel("body_lin_vel", 1.0, 1.0),
                mdp::rewards::body_ang_vel("body_ang_vel", 1.0, 314.0 / 100.0),
                mdp::rewards::root_pos("root_pos", 0.5, 0.3),
                mdp::rewards::root_ori("root_ori", 0.5, 0.4),
                surprise_lab::envs::mdp::rewards::action_rate_sum_l2("action_rate", -0.1),
                surprise_lab::envs::mdp::rewards::joint_pos_limits("joint_limit", -2.0),
                mdp::rewards::term_barrier("term_barrier", -2.0, 0.08, 0.17, 0.10, 0.70),
            ],
        },
        terminations: TerminationManagerCfg {
            terms: vec![
                mdp::terminations::height_error("height_error", 0.25),
                mdp::terminations::tilt_error("tilt_error", 0.8),
                surprise_lab::envs::mdp::terminations::non_finite_state("non_finite"),
                mdp::terminations::clip_end("clip_end"),
                surprise_lab::envs::mdp::terminations::time_out(
                    "time_out",
                    Some(sim.episode_max_steps),
                ),
            ],
        },
        curriculum: CurriculumManagerCfg::default(),
        metrics: MetricsManagerCfg::standard_motion_tracking(),
    }
}

/// Humanoid whole-body motion tracking with pelvis orientation and foot contact/landing shaping
/// (`Surprise-Mimic-Humanoid-Grounded-v0`).
#[must_use]
pub fn humanoid_mimic_grounded() -> ManagerBasedRlEnvCfg {
    let mut cfg = humanoid_mimic_flat();
    cfg.task_id = TASK_HUMANOID_GROUNDED.into();
    cfg.rewards
        .upsert(mdp::rewards::pelvis_ori("pelvis_ori", 0.5, 0.25));
    cfg.rewards
        .upsert(mdp::rewards::foot_pos("foot_pos", 0.8, 0.08));
    cfg.rewards
        .upsert(mdp::rewards::foot_ori("foot_ori", 0.4, 0.25));
    cfg.rewards.upsert(mdp::rewards::foot_landing_impact(
        "foot_landing_impact",
        -1.5,
        0.06,
        0.015,
        0.15,
    ));
    cfg
}

/// Humanoid motion tracking with BeyondMimic-style upright periodic push recovery
/// (`Surprise-Mimic-Humanoid-Push-v0`).
#[must_use]
pub fn humanoid_mimic_push() -> ManagerBasedRlEnvCfg {
    let mut cfg = humanoid_mimic_flat();
    cfg.task_id = TASK_HUMANOID_PUSH.into();
    cfg.events.upsert(EventTermCfg::new(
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
    cfg
}

/// Wheeled-legged Beni stunt tracking with upper-body clearance guard and soft-landing bonuses
/// (`Surprise-Mimic-Beni-Stunts-v0`).
#[must_use]
pub fn beni_stunts() -> ManagerBasedRlEnvCfg {
    let mut cfg = humanoid_mimic_flat();
    cfg.task_id = TASK_BENI_STUNTS.into();
    cfg.commands.upsert(mdp::commands::motion(
        "motion",
        MotionCommandParams {
            compute_settle_mask: true,
            ..MotionCommandParams::default()
        },
    ));
    cfg.rewards
        .upsert(surprise_lab::envs::mdp::rewards::joint_pos_limits(
            "joint_limit",
            -3.0,
        ));
    cfg.rewards
        .upsert(surprise_lab::envs::mdp::rewards::torso_clearance_penalty(
            "torso_clearance",
            -1.0,
            0.014,
            0.08,
            0.16,
        ));
    cfg.rewards.upsert(mdp::rewards::soft_landing_absorption(
        "soft_landing",
        1.0,
        SoftLandingAbsorptionParams {
            rebound_v: 0.05,
            rebound_std: 0.25,
            rebound_w: 0.025,
            overshoot_z: 0.118,
            overshoot_std: 0.020,
            overshoot_w: 0.020,
            calm_std: 0.35,
            calm_w: 0.015,
            leg_speed_limit: 28.0,
            leg_speed_scale: 12.0,
            leg_speed_w: -0.008,
        },
    ));
    cfg.terminations
        .upsert(surprise_lab::envs::mdp::terminations::torso_clearance(
            "torso_clearance",
            0.002,
        ));
    cfg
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
