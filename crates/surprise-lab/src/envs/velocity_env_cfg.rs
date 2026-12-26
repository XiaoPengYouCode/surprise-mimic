//! Strongly-typed Isaac Lab-aligned locomotion velocity task configuration
//! ([`LocomotionVelocityEnvCfg`]) mirroring upstream
//! `isaaclab_tasks/manager_based/locomotion/velocity/velocity_env_cfg.py`.
//!
//! Task authors can start from any built-in preset constructor (e.g.
//! [`LocomotionVelocityEnvCfg::velocity_flat`] or [`LocomotionVelocityEnvCfg::velocity_serialleg`]),
//! mutate typed command, reward, or termination fields directly (setting any `Option<...>` field
//! to `None` disables that term), and convert into [`ManagerBasedRlEnvCfg`] via
//! [`LocomotionVelocityEnvCfg::into_env_cfg`] or [`From`].

use crate::envs::manager_based_rl_env_cfg::{
    CommandManagerCfg, CommandTermCfg, EventManagerCfg, EventMode, EventTerm, EventTermCfg,
    JointMask, ManagerBasedRlEnvCfg, ObsGroupCfg, ObservationManagerCfg, PushGate,
    RewardManagerCfg, RewardTermCfg, SimCfg, TerminationManagerCfg, TerminationTermCfg,
};
use crate::envs::mdp;
use crate::envs::mdp::commands::{
    GaitPhaseCommandParams, JumpCommandParams, VelocityCommandParams,
};
use crate::envs::mdp::rewards::{
    BaseHeightAboveSupportParams, BaseHeightTargetParams, FeetAirTimeParams, FootImpactVelParams,
    FootUnsafeEdgeParams, GaitPhaseClearanceParams, GaitPhaseContactParams, GaitStepOverParams,
    IdlePenaltyParams, JumpApexHeightParams, TorsoClearanceParams, TrackCarrotParams,
    TrackVelParams, UndesiredContactsParams,
};
use crate::envs::mdp::terminations::IllegalContactParams;
use crate::managers::action_cfg::{ActionDelayCfg, ActionManagerCfg};
use crate::managers::curriculum_cfg::CurriculumManagerCfg;
use crate::managers::metrics_cfg::{MetricKind, MetricTermCfg, MetricsManagerCfg};
use crate::scene::{InteractiveSceneCfg, SceneEntityCfg};
use crate::sensors::{
    CameraDataType, CameraOffsetCfg, DepthClippingBehavior, GridOrdering, GridPatternCfg,
    OffsetCfg, PinholeCameraPatternCfg, RayAlignment, RayCasterCameraCfg, RayCasterCfg,
    RayCasterTarget, RayPatternCfg, SensorManagerCfg,
};
use crate::terrains::TerrainCfg;
use serde::{Deserialize, Serialize};

/// Strongly-typed weighted MDP reward term combining a scalar `weight` with typed `params`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct WeightedTerm<P = ()> {
    pub weight: f64,
    pub params: P,
}

impl<P> WeightedTerm<P> {
    /// Constructs a [`WeightedTerm`] from a scalar reward `weight` and typed `params`.
    #[must_use]
    pub const fn new(weight: f64, params: P) -> Self {
        Self { weight, params }
    }
}

/// Strongly-typed command manager configuration for locomotion tasks.
///
/// Converts into [`CommandManagerCfg`], emitting [`mdp::commands::null`] (`"null"`) when all
/// command slots and `extra` are empty.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LocomotionCommandsCfg {
    pub base_velocity: Option<VelocityCommandParams>,
    pub jump: Option<JumpCommandParams>,
    #[serde(default)]
    pub gait_phase: Option<GaitPhaseCommandParams>,
    #[serde(default)]
    pub extra: Vec<CommandTermCfg>,
}

impl LocomotionCommandsCfg {
    /// Converts typed locomotion command fields into a [`CommandManagerCfg`].
    #[must_use]
    pub fn into_command_manager_cfg(self) -> CommandManagerCfg {
        let mut terms = Vec::new();
        if let Some(params) = self.base_velocity {
            terms.push(mdp::commands::velocity_2d("base_velocity", params));
        }
        if let Some(params) = self.jump {
            terms.push(mdp::commands::jump("jump", params));
        }
        if let Some(params) = self.gait_phase {
            terms.push(mdp::commands::gait_phase("gait_phase", params));
        }
        terms.extend(self.extra);
        if terms.is_empty() {
            terms.push(mdp::commands::null("null"));
        }
        CommandManagerCfg { terms }
    }
}

impl From<LocomotionCommandsCfg> for CommandManagerCfg {
    fn from(cfg: LocomotionCommandsCfg) -> Self {
        cfg.into_command_manager_cfg()
    }
}

/// Strongly-typed reward manager configuration for locomotion tasks.
///
/// Setting any `Option<...>` field to `None` disables that reward term. Additional custom or
/// plugin reward terms can be appended via [`Self::extra`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LocomotionRewardsCfg {
    pub track_lin_vel_xy: Option<WeightedTerm<TrackVelParams>>,
    pub track_ang_vel_z: Option<WeightedTerm<TrackVelParams>>,
    pub base_height: Option<WeightedTerm<BaseHeightTargetParams>>,
    pub flat_orientation: Option<f64>,
    pub lin_vel_z: Option<f64>,
    pub ang_vel_xy: Option<f64>,
    pub joint_posture: Option<WeightedTerm<JointMask>>,
    pub action_smoothness: Option<f64>,
    pub action_l2: Option<f64>,
    pub torque_l2: Option<f64>,
    pub joint_acc_l2: Option<f64>,
    pub joint_limit: Option<f64>,
    pub alive: Option<f64>,
    pub torso_clearance: Option<WeightedTerm<TorsoClearanceParams>>,
    pub jump_apex_height: Option<WeightedTerm<JumpApexHeightParams>>,
    pub feet_air_time: Option<WeightedTerm<FeetAirTimeParams>>,
    pub undesired_contacts: Option<WeightedTerm<UndesiredContactsParams>>,
    #[serde(default)]
    pub extra: Vec<RewardTermCfg>,
}

impl LocomotionRewardsCfg {
    /// Converts typed locomotion reward fields into a deterministic [`RewardManagerCfg`].
    #[must_use]
    pub fn into_reward_manager_cfg(self) -> RewardManagerCfg {
        let mut terms = Vec::new();
        if let Some(term) = self.track_lin_vel_xy {
            terms.push(mdp::rewards::track_lin_vel_xy(
                "track_lin_vel_xy",
                term.weight,
                term.params.std,
                term.params.command_name,
            ));
        }
        if let Some(term) = self.track_ang_vel_z {
            terms.push(mdp::rewards::track_ang_vel_z(
                "track_ang_vel_z",
                term.weight,
                term.params.std,
                term.params.command_name,
            ));
        }
        if let Some(term) = self.base_height {
            terms.push(mdp::rewards::base_height_target(
                "base_height",
                term.weight,
                term.params.target_z,
                term.params.std,
            ));
        }
        if let Some(weight) = self.flat_orientation {
            terms.push(mdp::rewards::flat_orientation_l2(
                "flat_orientation",
                weight,
            ));
        }
        if let Some(weight) = self.lin_vel_z {
            terms.push(mdp::rewards::lin_vel_z_l2("lin_vel_z", weight));
        }
        if let Some(weight) = self.ang_vel_xy {
            terms.push(mdp::rewards::ang_vel_xy_l2("ang_vel_xy", weight));
        }
        if let Some(term) = self.joint_posture {
            terms.push(mdp::rewards::joint_pos_default_l2(
                "joint_posture",
                term.weight,
                term.params,
            ));
        }
        if let Some(weight) = self.action_smoothness {
            terms.push(mdp::rewards::action_smoothness_l2(
                "action_smoothness",
                weight,
            ));
        }
        if let Some(weight) = self.action_l2 {
            terms.push(mdp::rewards::action_l2("action_l2", weight));
        }
        if let Some(weight) = self.torque_l2 {
            terms.push(mdp::rewards::torque_l2("torque_l2", weight));
        }
        if let Some(weight) = self.joint_acc_l2 {
            terms.push(mdp::rewards::joint_acc_l2("joint_acc_l2", weight));
        }
        if let Some(weight) = self.joint_limit {
            terms.push(mdp::rewards::joint_pos_limits("joint_limit", weight));
        }
        if let Some(weight) = self.alive {
            terms.push(mdp::rewards::alive_bonus("alive", weight));
        }
        if let Some(term) = self.torso_clearance {
            terms.push(mdp::rewards::torso_clearance_penalty(
                "torso_clearance",
                term.weight,
                term.params.margin,
                term.params.linear,
                term.params.quadratic,
            ));
        }
        if let Some(term) = self.jump_apex_height {
            if term.params.std.is_some() {
                terms.push(RewardTermCfg::new(
                    "jump_apex_height",
                    term.weight,
                    mdp::rewards::FUNC_JUMP_APEX_HEIGHT,
                    serde_json::json!({
                        "broad_std": term.params.broad_std,
                        "sharp_std": term.params.sharp_std,
                        "std": term.params.std,
                        "command_name": term.params.command_name,
                    }),
                ));
            } else {
                terms.push(mdp::rewards::jump_apex_height(
                    "jump_apex_height",
                    term.weight,
                    term.params.broad_std.unwrap_or(0.28),
                    term.params.sharp_std.unwrap_or(0.09),
                    term.params.command_name,
                ));
            }
        }
        if let Some(term) = self.feet_air_time {
            terms.push(mdp::rewards::feet_air_time(
                "feet_air_time",
                term.weight,
                term.params.threshold,
                term.params.sensor,
            ));
        }
        if let Some(term) = self.undesired_contacts {
            terms.push(mdp::rewards::undesired_contacts(
                "undesired_contacts",
                term.weight,
                term.params.force_threshold,
                term.params.sensor,
            ));
        }
        terms.extend(self.extra);
        RewardManagerCfg { terms }
    }
}

impl From<LocomotionRewardsCfg> for RewardManagerCfg {
    fn from(cfg: LocomotionRewardsCfg) -> Self {
        cfg.into_reward_manager_cfg()
    }
}

/// Strongly-typed termination manager configuration for locomotion tasks.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LocomotionTerminationsCfg {
    pub base_height_below_ratio: Option<f64>,
    pub base_tilt: Option<f64>,
    #[serde(default)]
    pub torso_tilt: Option<f64>,
    pub non_finite: bool,
    pub time_out: Option<u32>,
    pub torso_clearance: Option<f64>,
    pub illegal_contact: Option<IllegalContactParams>,
    #[serde(default)]
    pub extra: Vec<TerminationTermCfg>,
}

impl LocomotionTerminationsCfg {
    /// Converts typed locomotion termination fields into a [`TerminationManagerCfg`].
    #[must_use]
    pub fn into_termination_manager_cfg(self) -> TerminationManagerCfg {
        let mut terms = Vec::new();
        if let Some(ratio) = self.base_height_below_ratio {
            terms.push(mdp::terminations::base_height_below_ratio(
                "base_height_below",
                ratio,
            ));
        }
        if let Some(max_cos_drop) = self.base_tilt {
            terms.push(mdp::terminations::base_tilt_exceeds(
                "base_tilt",
                max_cos_drop,
            ));
        }
        if let Some(max_cos_drop) = self.torso_tilt {
            terms.push(mdp::terminations::torso_tilt_exceeds(
                "torso_tilt",
                max_cos_drop,
            ));
        }
        if self.non_finite {
            terms.push(mdp::terminations::non_finite_state("non_finite"));
        }
        if let Some(steps) = self.time_out {
            terms.push(mdp::terminations::time_out("time_out", Some(steps)));
        }
        if let Some(min_clearance) = self.torso_clearance {
            terms.push(mdp::terminations::torso_clearance(
                "torso_clearance",
                min_clearance,
            ));
        }
        if let Some(params) = self.illegal_contact {
            terms.push(mdp::terminations::illegal_contact(
                "illegal_contact",
                params.force_threshold,
                params.sensor,
            ));
        }
        terms.extend(self.extra);
        TerminationManagerCfg { terms }
    }
}

impl From<LocomotionTerminationsCfg> for TerminationManagerCfg {
    fn from(cfg: LocomotionTerminationsCfg) -> Self {
        cfg.into_termination_manager_cfg()
    }
}

/// Strongly-typed Isaac Lab-aligned locomotion environment configuration.
///
/// Mirrors upstream `LocomotionVelocityRoughEnvCfg` / `velocity_env_cfg.py` so every built-in
/// locomotion preset and downstream task override can mutate typed command, reward, and
/// termination fields directly before lowering to [`ManagerBasedRlEnvCfg`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LocomotionVelocityEnvCfg {
    pub task_id: String,
    pub sim: SimCfg,
    #[serde(default)]
    pub scene: InteractiveSceneCfg,
    pub terrain: TerrainCfg,
    pub actions: ActionManagerCfg,
    pub sensors: SensorManagerCfg,
    pub commands: LocomotionCommandsCfg,
    pub observations: ObservationManagerCfg,
    pub events: EventManagerCfg,
    pub rewards: LocomotionRewardsCfg,
    pub terminations: LocomotionTerminationsCfg,
    pub curriculum: CurriculumManagerCfg,
    pub metrics: MetricsManagerCfg,
}

fn serialleg_observations(include_velocity_command: bool) -> ObservationManagerCfg {
    let mut policy_terms = vec![
        mdp::observations::projected_gravity("projected_gravity").with_noise(0.05),
        mdp::observations::base_ang_vel("base_ang_vel", 0.5).with_noise(0.10),
        mdp::observations::joint_pos_rel("actuated_leg_pos", JointMask::ActuatedPositionOnly)
            .with_noise(0.01),
        mdp::observations::joint_pos_sin_cos("wheel_pos_sincos", JointMask::VelocityOnly),
        mdp::observations::joint_vel("actuated_joint_vel", 0.2, JointMask::ActuatedAll)
            .with_noise(0.10),
        mdp::observations::last_action("last_action"),
    ];
    if include_velocity_command {
        policy_terms.push(mdp::observations::velocity_command(
            "velocity_command",
            None,
        ));
    }

    let mut critic_terms = vec![
        mdp::observations::projected_gravity("projected_gravity"),
        mdp::observations::base_ang_vel("base_ang_vel", 0.5),
        mdp::observations::joint_pos_rel("all_joint_pos", JointMask::All),
        mdp::observations::joint_pos_sin_cos("wheel_pos_sincos", JointMask::VelocityOnly),
        mdp::observations::joint_vel("all_joint_vel", 0.2, JointMask::All),
        mdp::observations::last_action("last_action"),
    ];
    if include_velocity_command {
        critic_terms.push(mdp::observations::velocity_command(
            "velocity_command",
            None,
        ));
    }
    critic_terms.extend([
        mdp::observations::base_lin_vel("base_lin_vel", 1.0),
        mdp::observations::root_height("root_height"),
        mdp::observations::domain_context("domain_context"),
    ]);

    ObservationManagerCfg {
        enable_corruption: true,
        groups: vec![
            ObsGroupCfg {
                name: "policy".into(),
                history_len: 1,
                enable_corruption: true,
                terms: policy_terms,
            },
            ObsGroupCfg {
                name: "critic".into(),
                history_len: 1,
                enable_corruption: false,
                terms: critic_terms,
            },
        ],
    }
}

impl LocomotionVelocityEnvCfg {
    /// Lowers this strongly-typed locomotion config into a declarative [`ManagerBasedRlEnvCfg`].
    #[must_use]
    pub fn into_env_cfg(self) -> ManagerBasedRlEnvCfg {
        ManagerBasedRlEnvCfg {
            task_id: self.task_id,
            sim: self.sim,
            scene: self.scene,
            terrain: self.terrain,
            actions: self.actions,
            sensors: self.sensors,
            observations: self.observations,
            commands: self.commands.into_command_manager_cfg(),
            events: self.events,
            rewards: self.rewards.into_reward_manager_cfg(),
            terminations: self.terminations.into_termination_manager_cfg(),
            curriculum: self.curriculum,
            metrics: self.metrics,
        }
    }

    /// Lowers into a clean evaluation / playback [`ManagerBasedRlEnvCfg`] (`play = true`),
    /// stripping interval push events and observation noise.
    #[must_use]
    pub fn into_play(self) -> ManagerBasedRlEnvCfg {
        self.into_env_cfg().into_play()
    }

    /// Zero-mocap body-frame velocity command locomotion on flat ground for any humanoid
    /// (`Surprise-Velocity-Flat-v0`).
    #[must_use]
    pub fn velocity_flat() -> Self {
        let sim = SimCfg::default();
        let policy_terms = vec![
            mdp::observations::projected_gravity("projected_gravity").with_noise(0.05),
            mdp::observations::base_ang_vel("base_ang_vel", 0.5).with_noise(0.10),
            mdp::observations::joint_pos_rel("joint_pos", JointMask::PositionOnly).with_noise(0.01),
            mdp::observations::joint_vel("joint_vel", 0.2, JointMask::All).with_noise(0.10),
            mdp::observations::last_action("last_action"),
            mdp::observations::velocity_command("velocity_command", None),
        ];
        let mut critic_terms = policy_terms.clone();
        for term in &mut critic_terms {
            term.noise = 0.0;
        }
        critic_terms.extend([
            mdp::observations::base_lin_vel("base_lin_vel", 1.0),
            mdp::observations::root_height("root_height"),
            mdp::observations::domain_context("domain_context"),
        ]);
        let mut events = EventManagerCfg::standard_reset_dr();
        events.upsert(EventTermCfg::new(
            "push_robot",
            EventMode::Interval {
                prob_per_step: 0.008,
            },
            EventTerm::PushRobot {
                lin_vel: [0.40, 0.40, 0.08],
                ang_vel: [0.35, 0.35, 0.40],
                gate: PushGate::UprightGrounded {
                    min_up_z: 0.80,
                    min_z: 0.10,
                    max_z: 1.50,
                },
            },
        ));
        Self {
            task_id: crate::registry::TASK_VELOCITY_FLAT.into(),
            sim,
            scene: InteractiveSceneCfg::default(),
            terrain: TerrainCfg::Plane,
            actions: ActionManagerCfg::model_default(),
            sensors: SensorManagerCfg::standard_locomotion(),
            commands: LocomotionCommandsCfg {
                base_velocity: Some(VelocityCommandParams {
                    lin_vel_x: [-0.8, 1.2],
                    lin_vel_y: [-0.4, 0.4],
                    ang_vel_z: [-1.0, 1.0],
                    resample_prob: 0.005,
                    standing_prob: 0.15,
                }),
                ..Default::default()
            },
            observations: ObservationManagerCfg {
                enable_corruption: true,
                groups: vec![
                    ObsGroupCfg {
                        name: "policy".into(),
                        history_len: 1,
                        enable_corruption: true,
                        terms: policy_terms,
                    },
                    ObsGroupCfg {
                        name: "critic".into(),
                        history_len: 1,
                        enable_corruption: false,
                        terms: critic_terms,
                    },
                ],
            },
            events,
            rewards: LocomotionRewardsCfg {
                track_lin_vel_xy: Some(WeightedTerm::new(
                    2.0,
                    TrackVelParams {
                        std: 0.5,
                        command_name: None,
                    },
                )),
                track_ang_vel_z: Some(WeightedTerm::new(
                    1.0,
                    TrackVelParams {
                        std: 0.5,
                        command_name: None,
                    },
                )),
                base_height: Some(WeightedTerm::new(
                    1.0,
                    BaseHeightTargetParams {
                        target_z: 0.0,
                        std: 0.15,
                    },
                )),
                flat_orientation: Some(-2.0),
                lin_vel_z: Some(-0.5),
                ang_vel_xy: Some(-0.05),
                joint_posture: Some(WeightedTerm::new(-0.25, JointMask::PositionOnly)),
                action_smoothness: Some(-0.05),
                joint_limit: Some(-2.0),
                alive: Some(0.5),
                ..Default::default()
            },
            terminations: LocomotionTerminationsCfg {
                base_height_below_ratio: Some(0.55),
                base_tilt: Some(0.6),
                non_finite: true,
                time_out: Some(sim.episode_max_steps),
                ..Default::default()
            },
            curriculum: CurriculumManagerCfg::default(),
            metrics: MetricsManagerCfg::standard_locomotion(),
        }
    }

    /// Zero-mocap wheel-legged velocity locomotion with 360-degree `sin/cos` wheel joint encoding
    /// and upper-body floor clearance guard (`Surprise-Velocity-WheelLegged-v0`).
    #[must_use]
    pub fn velocity_wheel_legged() -> Self {
        let mut cfg = Self::velocity_flat();
        cfg.task_id = crate::registry::TASK_VELOCITY_WHEEL_LEGGED.into();
        cfg.commands.base_velocity = Some(VelocityCommandParams {
            lin_vel_x: [-1.5, 1.5],
            lin_vel_y: [0.0, 0.0],
            ang_vel_z: [-2.0, 2.0],
            resample_prob: 0.005,
            standing_prob: 0.15,
        });
        for group in &mut cfg.observations.groups {
            group.terms.insert(
                3,
                mdp::observations::joint_pos_sin_cos("wheel_pos_sincos", JointMask::VelocityOnly),
            );
        }
        cfg.rewards.torso_clearance = Some(WeightedTerm::new(
            -1.0,
            TorsoClearanceParams {
                margin: 0.014,
                linear: 0.08,
                quadratic: 0.16,
            },
        ));
        cfg.terminations.torso_clearance = Some(0.002);
        cfg
    }

    /// Zero-mocap closed-chain wheel-legged velocity locomotion for SE3 SerialLeg
    /// (`Surprise-Velocity-SerialLeg-v0`): policy observes only encoder-equipped actuated joints
    /// + 360-degree wheel `sin/cos`, while critic observes all joints including passive knees/couplers.
    #[must_use]
    pub fn velocity_serialleg() -> Self {
        let sim = SimCfg::default();
        let mut events = EventManagerCfg::standard_reset_dr();
        events.upsert(EventTermCfg::new(
            "push_robot",
            EventMode::Interval {
                prob_per_step: 0.008,
            },
            EventTerm::PushRobot {
                lin_vel: [0.35, 0.35, 0.05],
                ang_vel: [0.30, 0.30, 0.35],
                gate: PushGate::UprightGrounded {
                    min_up_z: 0.80,
                    min_z: 0.14,
                    max_z: 0.40,
                },
            },
        ));
        Self {
            task_id: crate::registry::TASK_VELOCITY_SERIALLEG.into(),
            sim,
            scene: InteractiveSceneCfg::default(),
            terrain: TerrainCfg::Plane,
            actions: ActionManagerCfg::model_default(),
            sensors: SensorManagerCfg::standard_locomotion(),
            commands: LocomotionCommandsCfg {
                base_velocity: Some(VelocityCommandParams {
                    lin_vel_x: [-1.5, 1.5],
                    lin_vel_y: [0.0, 0.0],
                    ang_vel_z: [-2.0, 2.0],
                    resample_prob: 0.005,
                    standing_prob: 0.15,
                }),
                ..Default::default()
            },
            observations: serialleg_observations(true),
            events,
            rewards: LocomotionRewardsCfg {
                track_lin_vel_xy: Some(WeightedTerm::new(
                    2.5,
                    TrackVelParams {
                        std: 0.5,
                        command_name: None,
                    },
                )),
                track_ang_vel_z: Some(WeightedTerm::new(
                    1.2,
                    TrackVelParams {
                        std: 0.5,
                        command_name: None,
                    },
                )),
                base_height: Some(WeightedTerm::new(
                    1.5,
                    BaseHeightTargetParams {
                        target_z: 0.0,
                        std: 0.08,
                    },
                )),
                flat_orientation: Some(-3.0),
                lin_vel_z: Some(-0.5),
                ang_vel_xy: Some(-0.08),
                joint_posture: Some(WeightedTerm::new(-0.30, JointMask::ActuatedPositionOnly)),
                action_smoothness: Some(-0.05),
                joint_limit: Some(-2.0),
                alive: Some(0.5),
                ..Default::default()
            },
            terminations: LocomotionTerminationsCfg {
                base_height_below_ratio: Some(0.55),
                base_tilt: Some(0.80),
                non_finite: true,
                time_out: Some(sim.episode_max_steps),
                ..Default::default()
            },
            curriculum: CurriculumManagerCfg::default(),
            metrics: MetricsManagerCfg::standard_locomotion(),
        }
    }

    /// Zero-mocap rough-terrain velocity locomotion for humanoids (`Surprise-Velocity-Rough-v0`):
    /// uses Isaac Lab-style multi-tile curriculum heightfield + asymmetric `HeightScan` critic.
    #[must_use]
    pub fn velocity_rough() -> Self {
        let mut cfg = Self::velocity_flat();
        cfg.task_id = crate::registry::TASK_VELOCITY_ROUGH.into();
        cfg.terrain = TerrainCfg::rough_locomotion();
        cfg.curriculum = CurriculumManagerCfg::rough_locomotion();
        if let Some(critic) = cfg.observations.group_mut("critic") {
            critic.terms.push(mdp::observations::height_scan(
                "height_scan",
                [1.2, 0.8],
                0.2,
                0.75,
                true,
            ));
        }
        cfg
    }

    #[must_use]
    pub fn stairs_perceptive() -> Self {
        let mut cfg = Self::velocity_flat();
        cfg.task_id = crate::registry::TASK_STAIRS_PERCEPTIVE.into();
        cfg.terrain = TerrainCfg::stairs_locomotion();
        cfg.curriculum = CurriculumManagerCfg::stairs_locomotion();
        cfg.commands.base_velocity = Some(VelocityCommandParams {
            lin_vel_x: [-0.3, 1.0],
            lin_vel_y: [-0.3, 0.3],
            ang_vel_z: [-0.8, 0.8],
            resample_prob: 0.003,
            standing_prob: 0.15,
        });
        cfg.commands.gait_phase = Some(GaitPhaseCommandParams {
            frequency: 0.85,
            stance_ratio: 0.55,
            phase_offset: 0.5,
            adaptive_step_length: Some(0.33),
            min_frequency: 0.65,
            max_frequency: 1.15,
        });
        cfg.terminations.base_tilt = Some(0.45);
        cfg.terminations.torso_tilt = Some(0.30);
        cfg.rewards.track_lin_vel_xy = Some(WeightedTerm::new(
            2.5,
            TrackVelParams {
                std: 0.35,
                command_name: None,
            },
        ));
        cfg.rewards.track_ang_vel_z = Some(WeightedTerm::new(
            2.0,
            TrackVelParams {
                std: 0.45,
                command_name: None,
            },
        ));
        cfg.rewards.alive = Some(0.3);
        cfg.rewards.flat_orientation = Some(-1.0);
        cfg.rewards.lin_vel_z = Some(-0.5);
        cfg.rewards.ang_vel_xy = Some(-0.05);
        cfg.rewards.joint_posture = None;
        cfg.rewards.action_smoothness = Some(-1.5);
        cfg.rewards.torque_l2 = Some(-2.0e-4);
        cfg.rewards.joint_acc_l2 = Some(-7.0e-6);
        cfg.rewards.joint_limit = Some(-5.0);
        cfg.rewards.base_height = None;
        cfg.rewards.feet_air_time = None;
        cfg.rewards.undesired_contacts = Some(WeightedTerm::new(
            -1.0,
            UndesiredContactsParams {
                force_threshold: 1.0,
                sensor: Some("contact_illegal".into()),
            },
        ));
        cfg.rewards.extra.extend([
            mdp::rewards::base_height_above_support(
                "base_height",
                1.5,
                BaseHeightAboveSupportParams {
                    target_z: 0.0,
                    std: 0.12,
                    contact_height: 0.025,
                    contact_temp: 0.01,
                },
            ),
            mdp::rewards::idle_penalty(
                "idle_penalty",
                -3.0,
                IdlePenaltyParams {
                    cmd_threshold: 0.20,
                    min_vel_ratio: 0.50,
                    command_name: None,
                },
            ),
            mdp::rewards::torso_orientation_l2("torso_orientation", -4.0),
            mdp::rewards::torso_ang_vel_xy_l2("torso_ang_vel_xy", -0.12),
            mdp::rewards::action_acc_l2("action_acc", -0.5),
            mdp::rewards::joint_vel_l2("joint_vel", -0.02, JointMask::All),
            mdp::rewards::feet_slide("feet_slide", -0.4, None),
            mdp::rewards::gait_phase_contact(
                "gait_phase_contact",
                1.2,
                GaitPhaseContactParams {
                    contact_height: 0.025,
                    contact_temp: 0.01,
                    command_name: None,
                    velocity_command_name: None,
                },
            ),
            mdp::rewards::gait_phase_clearance(
                "gait_phase_clearance",
                -40.0,
                GaitPhaseClearanceParams {
                    flat_height: 0.06,
                    stair_height: 0.11,
                    terrain_probe_radius: 0.24,
                    lower_margin: 0.01,
                    upper_margin: 0.03,
                    stance_weight: 2.0,
                    upper_weight: 0.5,
                    command_name: None,
                    velocity_command_name: None,
                },
            ),
            mdp::rewards::gait_step_over(
                "gait_step_over",
                -15.0,
                GaitStepOverParams {
                    edge_step_threshold: None,
                    ..GaitStepOverParams::default()
                },
            ),
            mdp::rewards::foot_impact_vel("foot_impact_vel", -0.5, FootImpactVelParams::default()),
            mdp::rewards::feet_too_near("feet_too_near", -2.0, 0.18),
            mdp::rewards::feet_orientation_l2("feet_orientation", -0.3),
            mdp::rewards::stand_still("stand_still", -1.5, None),
            mdp::rewards::foot_unsafe_edge(
                "foot_unsafe_edge",
                -0.35,
                FootUnsafeEdgeParams::default(),
            ),
            mdp::rewards::track_heading("track_heading", -1.5, None),
            mdp::rewards::track_carrot("track_carrot", -1.5, TrackCarrotParams::default()),
            mdp::rewards::joint_deviation_l1(
                "joint_deviation_hip",
                -1.0,
                JointMask::Entity(
                    SceneEntityCfg::robot()
                        .with_joint_names([".*_hip_yaw_joint", ".*_hip_roll_joint"]),
                ),
            ),
            mdp::rewards::joint_deviation_l1(
                "joint_deviation_torso",
                -1.2,
                JointMask::Entity(SceneEntityCfg::robot().with_joint_names(["waist_.*"])),
            ),
            mdp::rewards::joint_deviation_l1(
                "joint_deviation_arms",
                -0.20,
                JointMask::Entity(SceneEntityCfg::robot().with_joint_names([
                    ".*_shoulder_.*",
                    ".*_elbow_.*",
                    ".*_wrist_.*",
                ])),
            ),
        ]);
        cfg.sensors = SensorManagerCfg::standard_locomotion()
            .with_illegal_contact(1.0)
            .ray_caster_camera(
                "depth_front",
                RayCasterCameraCfg {
                    body_name: None,
                    camera_name: Some("d435_depth".into()),
                    offset: CameraOffsetCfg::default(),
                    pattern: PinholeCameraPatternCfg {
                        focal_length: 1.0,
                        horizontal_aperture: 1.865_03,
                        vertical_aperture: Some(1.085_911),
                        horizontal_aperture_offset: 0.0,
                        vertical_aperture_offset: 0.0,
                        height: 48,
                        width: 64,
                    },
                    data_types: vec![CameraDataType::DistanceToImagePlane],
                    min_distance: 0.30,
                    max_distance: 4.0,
                    depth_clipping_behavior: DepthClippingBehavior::Max,
                    drift_range: [-0.02, 0.02],
                    rot_noise_deg: [1.5, 2.0, 1.5],
                    depth_noise: 0.015,
                    dropout_prob: 0.03,
                    delay_steps: 1,
                    update_period: 0.04,
                    exclude_self_body: true,
                    target: RayCasterTarget::TerrainAndStatic,
                },
            )
            .ray_caster(
                "terrain_scan",
                RayCasterCfg {
                    body_name: None,
                    camera_name: None,
                    offset: OffsetCfg {
                        pos: [0.25, 0.0, 0.0],
                        rot: [1.0, 0.0, 0.0, 0.0],
                    },
                    ray_alignment: RayAlignment::Yaw,
                    pattern: RayPatternCfg::Grid(GridPatternCfg {
                        resolution: 0.16,
                        size: [1.6, 0.96],
                        direction: [0.0, 0.0, -1.0],
                        ordering: GridOrdering::Xy,
                    }),
                    max_distance: 5.0,
                    drift_range: [0.0, 0.0],
                    update_period: 0.0,
                    exclude_self_body: true,
                    compute_normals: false,
                    target: RayCasterTarget::TerrainAndStatic,
                },
            );
        if let Some(policy) = cfg.observations.group_mut("policy") {
            policy
                .terms
                .push(mdp::observations::gait_phase("gait_phase", None, None));
            policy.terms.push(
                mdp::observations::ray_caster_camera_depth(
                    "depth_front",
                    false,
                    Some("depth_front".into()),
                )
                .with_scale(0.25)
                .with_clip(0.0, 1.0),
            );
        }
        if let Some(critic) = cfg.observations.group_mut("critic") {
            critic
                .terms
                .push(mdp::observations::gait_phase("gait_phase", None, None));
            critic.terms.push(
                mdp::observations::ray_caster_height_scan(
                    "terrain_scan",
                    0.75,
                    Some("terrain_scan".into()),
                )
                .with_clip(-1.5, 1.5),
            );
        }
        cfg
    }

    /// Zero-mocap rough-terrain closed-chain velocity locomotion for SE3 SerialLeg
    /// (`Surprise-Velocity-SerialLeg-Rough-v0`): blind proprioceptive policy +
    /// asymmetric `HeightScan` critic across random cobbles, waves, 14° slopes, and bumps.
    #[must_use]
    pub fn velocity_serialleg_rough() -> Self {
        let mut cfg = Self::velocity_serialleg();
        cfg.task_id = crate::registry::TASK_VELOCITY_SERIALLEG_ROUGH.into();
        cfg.terrain = TerrainCfg::serialleg_rough();
        cfg.curriculum = CurriculumManagerCfg::rough_locomotion();
        cfg.rewards.action_smoothness = Some(-0.15);
        if let Some(critic) = cfg.observations.group_mut("critic") {
            critic.terms.push(mdp::observations::height_scan(
                "height_scan",
                [1.0, 0.6],
                0.2,
                0.22,
                true,
            ));
        }
        cfg
    }

    /// Zero-TO differentiable jumping + locomotion for SE3 SerialLeg (`Surprise-Jump-SerialLeg-v0`).
    #[must_use]
    pub fn jump_serialleg() -> Self {
        let mut cfg = Self::velocity_serialleg();
        cfg.task_id = crate::registry::TASK_JUMP_SERIALLEG.into();
        cfg.commands.base_velocity = Some(VelocityCommandParams {
            lin_vel_x: [-0.9, 1.0],
            lin_vel_y: [0.0, 0.0],
            ang_vel_z: [-1.5, 1.5],
            resample_prob: 0.005,
            standing_prob: 0.35,
        });
        cfg.commands.jump = Some(JumpCommandParams {
            target_apex_height: [0.22, 0.42],
            active_steps: 50,
            trigger_prob: 0.03,
            min_cooldown_steps: 0,
            apex_phase: 0.56,
            apex_phase_std: 0.09,
        });
        for group in &mut cfg.observations.groups {
            group
                .terms
                .push(mdp::observations::jump_command("jump_command", None));
        }
        cfg.rewards.jump_apex_height = Some(WeightedTerm::new(
            35.0,
            JumpApexHeightParams {
                broad_std: Some(0.28),
                sharp_std: Some(0.09),
                std: None,
                command_name: None,
            },
        ));
        cfg.rewards.action_smoothness = Some(-0.10);
        // Allow deep pre-jump crouching (~0.10 m) without triggering a false fall kill.
        cfg.terminations.base_height_below_ratio = Some(0.42);
        cfg
    }

    /// Zero-TO rough-terrain running + jumping for SE3 SerialLeg (`Surprise-Jump-SerialLeg-Rough-v0`).
    #[must_use]
    pub fn jump_serialleg_rough() -> Self {
        let mut cfg = Self::jump_serialleg();
        cfg.task_id = crate::registry::TASK_JUMP_SERIALLEG_ROUGH.into();
        cfg.terrain = TerrainCfg::serialleg_rough();
        cfg.curriculum = CurriculumManagerCfg::rough_locomotion();
        cfg.metrics.upsert(MetricTermCfg {
            name: "jump".into(),
            kind: MetricKind::JumpStats,
        });
        cfg.rewards.action_smoothness = Some(-0.12);
        if let Some(critic) = cfg.observations.group_mut("critic") {
            critic.terms.push(mdp::observations::height_scan(
                "height_scan",
                [1.0, 0.6],
                0.2,
                0.22,
                true,
            ));
        }
        cfg
    }

    /// Command-free upright stand-up & balance recovery task for SE3 SerialLeg
    /// (`Surprise-StandUp-SerialLeg-v0`).
    #[must_use]
    pub fn standup_serialleg() -> Self {
        let sim = SimCfg {
            control_dt: 0.02,
            episode_max_steps: 250,
            eval_horizon: None,
        };
        let mut events = EventManagerCfg::standard_reset_dr();
        events.upsert(
            EventTermCfg::new(
                "reset_pose",
                EventMode::Reset,
                EventTerm::ResetPoseNoise {
                    pos: [0.05, 0.05, 0.02],
                    rot_axis: [0.45, 0.45, 0.40],
                    joints: 0.0,
                },
            )
            .with_preserve_on_play(true),
        );
        events.upsert(EventTermCfg::new(
            "push_robot",
            EventMode::Interval {
                prob_per_step: 0.01,
            },
            EventTerm::PushRobot {
                lin_vel: [0.35, 0.35, 0.05],
                ang_vel: [0.35, 0.35, 0.35],
                gate: PushGate::Always,
            },
        ));
        Self {
            task_id: crate::registry::TASK_STANDUP_SERIALLEG.into(),
            sim,
            scene: InteractiveSceneCfg::default(),
            terrain: TerrainCfg::Plane,
            actions: ActionManagerCfg::model_default(),
            sensors: SensorManagerCfg::standard_locomotion(),
            commands: LocomotionCommandsCfg::default(),
            observations: serialleg_observations(false),
            events,
            rewards: LocomotionRewardsCfg {
                base_height: Some(WeightedTerm::new(
                    2.5,
                    BaseHeightTargetParams {
                        target_z: 0.0,
                        std: 0.08,
                    },
                )),
                flat_orientation: Some(-4.0),
                lin_vel_z: Some(-0.5),
                ang_vel_xy: Some(-0.1),
                joint_posture: Some(WeightedTerm::new(-0.4, JointMask::ActuatedPositionOnly)),
                action_smoothness: Some(-0.08),
                action_l2: Some(-0.02),
                torque_l2: Some(-1e-4),
                joint_acc_l2: Some(-2e-4),
                joint_limit: Some(-2.0),
                alive: Some(1.0),
                ..Default::default()
            },
            terminations: LocomotionTerminationsCfg {
                base_height_below_ratio: Some(0.30),
                base_tilt: Some(0.92),
                non_finite: true,
                time_out: Some(sim.episode_max_steps),
                ..Default::default()
            },
            curriculum: CurriculumManagerCfg::default(),
            metrics: MetricsManagerCfg::standard_locomotion(),
        }
    }

    /// Isaac Lab / `mjlab` sim-to-real RMA locomotion showcase for SE3 SerialLeg
    /// (`Surprise-Locomotion-SerialLeg-Rma-v0`).
    #[must_use]
    pub fn locomotion_serialleg_rma() -> Self {
        let mut cfg = Self::velocity_serialleg_rough();
        cfg.task_id = crate::registry::TASK_LOCOMOTION_SERIALLEG_RMA.into();
        cfg.sensors = SensorManagerCfg::standard_locomotion().with_illegal_contact(1.0);
        cfg.actions.delay = ActionDelayCfg::fixed(1);
        cfg.events.upsert(EventTermCfg::new(
            "randomize_physics",
            EventMode::Reset,
            EventTerm::RandomizePhysics {
                mass_scale: [0.85, 1.15],
                kp_scale: [0.85, 1.15],
                kv_scale: [0.85, 1.15],
                motor_strength_scale: [0.85, 1.15],
                joint_friction_scale: [0.5, 1.5],
                restitution_range: [0.0, 0.05],
            },
        ));
        cfg.rewards.feet_air_time = Some(WeightedTerm::new(
            0.25,
            FeetAirTimeParams {
                threshold: 0.15,
                sensor: None,
            },
        ));
        cfg.rewards.action_l2 = Some(-0.01);
        cfg.rewards.torque_l2 = Some(-1e-4);
        cfg.rewards.joint_acc_l2 = Some(-1e-4);
        cfg.terminations.illegal_contact = Some(IllegalContactParams {
            force_threshold: 2500.0,
            sensor: Some("contact_illegal".into()),
        });
        if let Some(policy) = cfg.observations.group_mut("policy") {
            policy.history_len = 5;
        }
        cfg
    }
}

impl From<LocomotionVelocityEnvCfg> for ManagerBasedRlEnvCfg {
    fn from(cfg: LocomotionVelocityEnvCfg) -> Self {
        cfg.into_env_cfg()
    }
}
