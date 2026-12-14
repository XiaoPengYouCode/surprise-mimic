//! Declarative, Isaac Lab-inspired manager-based RL environment configuration.
//!
//! Each task composes modular manager configurations ([`EventManagerCfg`],
//! [`RewardManagerCfg`], [`TerminationManagerCfg`], [`ObservationManagerCfg`])
//! on top of [`SimCfg`]. Robot-body properties stay in `configs/robots/<id>.toml`;
//! task logic (rewards, terminations, perturbations) lives here so different tasks
//! never leak into one another.

use crate::{
    ActionManagerCfg, CurriculumManagerCfg, Error, MetricsManagerCfg, Result, SensorManagerCfg,
    TerrainCfg,
};
use serde::{Deserialize, Serialize};

/// High-level task family selecting which environment engine executes [`ManagerBasedRlEnvCfg`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum TaskFamily {
    /// Reference motion-capture tracking (`TrackingTask` + dual-stream policy).
    #[default]
    MotionTracking,
    /// Zero-mocap body-frame velocity command locomotion (`VelocityTask` + `ObsManager` + MLP/GRU policy).
    VelocityLocomotion,
    /// General manager-based RL task without requiring a `Velocity2D` command (e.g., stand-up,
    /// balancing, reaching, or custom tasks with `CommandTerm::Null`).
    ManagerBased,
}

/// Joint subset selector for composable [`ObsTerm`] and [`RewardTerm`] blocks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum JointMask {
    /// All hinge/slide joints (including passive closed-chain joints).
    #[default]
    All,
    /// Only position-controlled joints (excludes continuous velocity wheels).
    PositionOnly,
    /// Only velocity-controlled continuous joints (e.g., wheel drives).
    VelocityOnly,
    /// Only actuated joints driven by policy motors (excludes passive closed-chain joints).
    ActuatedAll,
    /// Only actuated position-controlled joints (excludes both velocity wheels and passive joints).
    ActuatedPositionOnly,
}

/// Composable observation building block assembled by `ObsManager` (Isaac Lab `ObsTermCfg`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
#[non_exhaustive]
pub enum ObsTerm {
    /// Gravity unit vector projected into the robot root frame (3 dims).
    ProjectedGravity,
    /// Root angular velocity in body frame scaled by `scale` (3 dims).
    BaseAngVel { scale: f32 },
    /// Privileged root linear velocity in body heading frame scaled by `scale` (3 dims).
    BaseLinVel { scale: f32 },
    /// Joint positions relative to default pose (`q - q_default`) on masked joints.
    JointPosRel { mask: JointMask },
    /// Continuous 360-degree joint encoding `[sin(q), cos(q)]` on masked joints (2 * K dims).
    JointPosSinCos { mask: JointMask },
    /// Joint velocities scaled by `scale` on masked joints.
    JointVel { scale: f32, mask: JointMask },
    /// Previous normalized action vector (`nu` dims).
    LastAction,
    /// Active 2D body-frame velocity command `[vx_cmd, vy_cmd, wz_cmd]` (3 dims).
    VelocityCommand2D,
    /// World-frame root height relative to local terrain surface `qpos.z - z_ground(x, y)` (1 dim).
    RootHeight,
    /// Privileged domain-randomization context `[friction_norm(1), com*20(3), bias*100(nu)]`.
    DomainContext,
    /// Isaac Lab `height_scan` grid in body heading frame: `root_z - z_ground(p_ij) - offset`
    /// over `(nx * ny)` points spanning `[-size[0]/2, +size[0]/2] × [-size[1]/2, +size[1]/2]`.
    HeightScan {
        size: [f32; 2],
        resolution: f32,
        offset: f32,
    },
    /// Active jump command `[jump_active, target_height, sin(pi * phase), cos(pi * phase)]` (4 dims).
    JumpCommand,
    /// Per-foot/body normal contact force magnitudes from [`SensorKind::Contact`] (`B` dims).
    ContactForces { scale: f32 },
    /// Binary per-foot/body contact mask `{0.0, 1.0}` from [`SensorKind::Contact`] (`B` dims).
    ContactMask,
    /// Continuous foot/body air time in seconds from [`SensorKind::Contact`] (`B` dims).
    FeetAirTime,
    /// Virtual IMU body-frame linear acceleration (m/s²) from [`SensorKind::Imu`] (3 dims).
    ImuLinAcc { scale: f32 },
    /// Virtual IMU body-frame angular velocity (rad/s) from [`SensorKind::Imu`] (3 dims).
    ImuAngVel { scale: f32 },
    /// Virtual IMU projected gravity vector from [`SensorKind::Imu`] (3 dims).
    ImuProjectedGravity,
    /// Terrain height-scan grid read from [`SensorKind::HeightScan`] via `SensorManager`.
    SensorHeightScan,
}

fn default_obs_scale() -> f32 {
    1.0
}

/// Named observation term entry with optional post-processing (`scale`, `clip`) and uniform noise.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ObsTermCfg {
    pub name: String,
    pub term: ObsTerm,
    #[serde(default)]
    pub noise: f32,
    #[serde(default = "default_obs_scale")]
    pub scale: f32,
    #[serde(default)]
    pub clip: Option<[f32; 2]>,
}

impl ObsTermCfg {
    /// Construct an observation term with unit scale, no clipping, and zero noise.
    #[must_use]
    pub fn new(name: impl Into<String>, term: ObsTerm) -> Self {
        Self {
            name: name.into(),
            term,
            noise: 0.0,
            scale: 1.0,
            clip: None,
        }
    }

    #[must_use]
    pub const fn with_noise(mut self, noise: f32) -> Self {
        self.noise = noise;
        self
    }

    #[must_use]
    pub const fn with_scale(mut self, scale: f32) -> Self {
        self.scale = scale;
        self
    }

    #[must_use]
    pub const fn with_clip(mut self, lo: f32, hi: f32) -> Self {
        self.clip = Some([lo, hi]);
        self
    }
}

/// Named observation group (e.g., `"policy"`, `"critic"`) with optional frame stacking.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ObsGroupCfg {
    pub name: String,
    pub history_len: usize,
    pub enable_corruption: bool,
    pub terms: Vec<ObsTermCfg>,
}

/// Command generator term (`CommandManagerCfg`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
#[non_exhaustive]
pub enum CommandTerm {
    /// Null command generator for command-free manager-based tasks (e.g., stand-up recovery, balancing).
    Null,
    /// Body-frame 2D velocity command `[vx, vy, wz]` with periodic resampling and standing fraction.
    Velocity2D {
        lin_vel_x: [f32; 2],
        lin_vel_y: [f32; 2],
        ang_vel_z: [f32; 2],
        resample_prob: f32,
        standing_prob: f32,
    },
    /// Periodic jump command `[jump_active, target_height, phase]` layered over locomotion.
    /// Zero offline trajectory: only specifies target apex height above nominal standing height
    /// and jump window duration, letting BPTT discover crouching, launch, flight, and landing.
    Jump {
        height_range: [f32; 2],
        duration_steps: u32,
        trigger_prob: f32,
        apex_phase: f32,
        apex_phase_std: f32,
    },
}

/// Named command entry inside [`CommandManagerCfg`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CommandTermCfg {
    pub name: String,
    pub term: CommandTerm,
}

/// Command manager configuration (`CommandManagerCfg`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CommandManagerCfg {
    #[serde(default)]
    pub terms: Vec<CommandTermCfg>,
}

impl CommandManagerCfg {
    #[must_use]
    pub fn velocity_2d(&self) -> Option<CommandTerm> {
        self.terms
            .iter()
            .find(|t| matches!(t.term, CommandTerm::Velocity2D { .. }))
            .map(|t| t.term)
    }

    #[must_use]
    pub fn jump(&self) -> Option<CommandTerm> {
        self.terms
            .iter()
            .find(|t| matches!(t.term, CommandTerm::Jump { .. }))
            .map(|t| t.term)
    }

    pub fn validate(&self) -> Result<()> {
        for entry in &self.terms {
            if entry.name.trim().is_empty() {
                return Err(Error::InvalidConfig {
                    field: "commands.name",
                    reason: "command term name must be non-empty".into(),
                });
            }
            match entry.term {
                CommandTerm::Null => {}
                CommandTerm::Velocity2D {
                    lin_vel_x,
                    lin_vel_y,
                    ang_vel_z,
                    resample_prob,
                    standing_prob,
                } => {
                    for (field, pair) in [
                        ("commands.lin_vel_x", lin_vel_x),
                        ("commands.lin_vel_y", lin_vel_y),
                        ("commands.ang_vel_z", ang_vel_z),
                    ] {
                        if !pair[0].is_finite() || !pair[1].is_finite() || pair[0] > pair[1] {
                            return Err(Error::InvalidConfig {
                                field,
                                reason: format!("invalid range [{}, {}]", pair[0], pair[1]),
                            });
                        }
                    }
                    if !resample_prob.is_finite() || !(0.0..=1.0).contains(&resample_prob) {
                        return Err(Error::InvalidConfig {
                            field: "commands.resample_prob",
                            reason: format!("expected [0, 1], got {resample_prob}"),
                        });
                    }
                    if !standing_prob.is_finite() || !(0.0..=1.0).contains(&standing_prob) {
                        return Err(Error::InvalidConfig {
                            field: "commands.standing_prob",
                            reason: format!("expected [0, 1], got {standing_prob}"),
                        });
                    }
                }
                CommandTerm::Jump {
                    height_range,
                    duration_steps,
                    trigger_prob,
                    apex_phase,
                    apex_phase_std,
                } => {
                    if !height_range[0].is_finite()
                        || !height_range[1].is_finite()
                        || height_range[0] <= 0.0
                        || height_range[0] > height_range[1]
                    {
                        return Err(Error::InvalidConfig {
                            field: "commands.jump.height_range",
                            reason: format!("invalid height_range {height_range:?}"),
                        });
                    }
                    if duration_steps < 5 {
                        return Err(Error::InvalidConfig {
                            field: "commands.jump.duration_steps",
                            reason: format!("duration_steps must be >= 5, got {duration_steps}"),
                        });
                    }
                    if !trigger_prob.is_finite() || !(0.0..=1.0).contains(&trigger_prob) {
                        return Err(Error::InvalidConfig {
                            field: "commands.jump.trigger_prob",
                            reason: format!("expected [0, 1], got {trigger_prob}"),
                        });
                    }
                    if !apex_phase.is_finite()
                        || !(0.1..=0.9).contains(&apex_phase)
                        || !apex_phase_std.is_finite()
                        || apex_phase_std <= 0.0
                    {
                        return Err(Error::InvalidConfig {
                            field: "commands.jump.apex_phase",
                            reason: format!(
                                "invalid apex_phase={apex_phase}, std={apex_phase_std}"
                            ),
                        });
                    }
                }
            }
        }
        Ok(())
    }
}

/// Simulation timing and episode budget parameters.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SimCfg {
    /// Control step period in seconds (default `0.02` s = 50 Hz).
    pub control_dt: f64,
    /// Maximum control steps per episode before a `TimeOut` truncation.
    pub episode_max_steps: u32,
}

impl Default for SimCfg {
    fn default() -> Self {
        Self {
            control_dt: 0.02,
            episode_max_steps: 500,
        }
    }
}

impl SimCfg {
    pub fn validate(&self) -> Result<()> {
        if !self.control_dt.is_finite() || self.control_dt <= 0.0 {
            return Err(Error::InvalidConfig {
                field: "sim.control_dt",
                reason: format!("expected finite positive seconds, got {}", self.control_dt),
            });
        }
        if self.episode_max_steps == 0 {
            return Err(Error::InvalidConfig {
                field: "sim.episode_max_steps",
                reason: "must be >= 1".into(),
            });
        }
        Ok(())
    }
}

/// Uniform half-widths for proprioceptive sensor corruption during training.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SensorNoiseCfg {
    pub joint_pos: f32,
    pub joint_vel_and_ang_vel: f32,
    pub gravity: f32,
    pub previous_action: f32,
}

impl Default for SensorNoiseCfg {
    fn default() -> Self {
        Self {
            joint_pos: 0.01,
            joint_vel_and_ang_vel: 0.10,
            gravity: 0.05,
            previous_action: 0.0,
        }
    }
}

/// Observation manager configuration (`ObservationManagerCfg`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ObservationManagerCfg {
    /// Whether observation noise is enabled (automatically `false` in `play` mode).
    pub enable_corruption: bool,
    /// Half-width of uniform noise added to the actor's 6D torso anchor orientation (Mimic).
    pub anchor_ori_noise: f32,
    /// Proprioceptive channel noise half-widths (Mimic).
    pub sensor_noise: SensorNoiseCfg,
    /// Composable observation groups assembled by `ObsManager` (used by non-Mimic tasks).
    #[serde(default)]
    pub groups: Vec<ObsGroupCfg>,
}

impl Default for ObservationManagerCfg {
    fn default() -> Self {
        Self {
            enable_corruption: true,
            anchor_ori_noise: 0.05,
            sensor_noise: SensorNoiseCfg::default(),
            groups: Vec::new(),
        }
    }
}

impl ObservationManagerCfg {
    #[must_use]
    pub fn group(&self, name: &str) -> Option<&ObsGroupCfg> {
        self.groups.iter().find(|g| g.name == name)
    }

    pub fn validate(&self) -> Result<()> {
        for (field, val) in [
            ("observations.anchor_ori_noise", self.anchor_ori_noise),
            (
                "observations.sensor_noise.joint_pos",
                self.sensor_noise.joint_pos,
            ),
            (
                "observations.sensor_noise.joint_vel_and_ang_vel",
                self.sensor_noise.joint_vel_and_ang_vel,
            ),
            (
                "observations.sensor_noise.gravity",
                self.sensor_noise.gravity,
            ),
            (
                "observations.sensor_noise.previous_action",
                self.sensor_noise.previous_action,
            ),
        ] {
            if !val.is_finite() || val < 0.0 {
                return Err(Error::InvalidConfig {
                    field,
                    reason: format!("expected finite value >= 0, got {val}"),
                });
            }
        }
        for group in &self.groups {
            if group.name.trim().is_empty() {
                return Err(Error::InvalidConfig {
                    field: "observations.groups.name",
                    reason: "observation group name must be non-empty".into(),
                });
            }
            if group.history_len == 0 {
                return Err(Error::InvalidConfig {
                    field: "observations.groups.history_len",
                    reason: format!("history_len must be >= 1 for `{}`", group.name),
                });
            }
            if group.terms.is_empty() {
                return Err(Error::InvalidConfig {
                    field: "observations.groups.terms",
                    reason: format!("group `{}` must contain at least one ObsTerm", group.name),
                });
            }
            for term in &group.terms {
                if !term.noise.is_finite() || term.noise < 0.0 {
                    return Err(Error::InvalidConfig {
                        field: "observations.groups.terms.noise",
                        reason: format!("noise must be finite and >= 0 for `{}`", term.name),
                    });
                }
                if !term.scale.is_finite() || term.scale <= 0.0 {
                    return Err(Error::InvalidConfig {
                        field: "observations.groups.terms.scale",
                        reason: format!("scale must be finite and > 0 for `{}`", term.name),
                    });
                }
                if let Some([lo, hi]) = term.clip
                    && (!lo.is_finite() || !hi.is_finite() || lo >= hi)
                {
                    return Err(Error::InvalidConfig {
                        field: "observations.groups.terms.clip",
                        reason: format!("invalid clip [{lo}, {hi}] for `{}`", term.name),
                    });
                }
                if let ObsTerm::HeightScan {
                    size,
                    resolution,
                    offset,
                } = term.term
                    && (!size[0].is_finite()
                        || !size[1].is_finite()
                        || size[0] <= 0.0
                        || size[1] <= 0.0
                        || !resolution.is_finite()
                        || resolution <= 0.0
                        || !offset.is_finite())
                {
                    return Err(Error::InvalidConfig {
                        field: "observations.groups.terms.height_scan",
                        reason: format!(
                            "invalid HeightScan params for `{}`: size={size:?} resolution={resolution} offset={offset}",
                            term.name
                        ),
                    });
                }
            }
        }
        Ok(())
    }
}

/// Execution lifecycle trigger for an event term (mirrors Isaac Lab `EventTermCfg.mode`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
#[non_exhaustive]
pub enum EventMode {
    /// Applied once when environments are initialized.
    Startup,
    /// Applied whenever an environment resets.
    Reset,
    /// Applied stochastically between control steps during training rollouts.
    Interval {
        /// Per-step trigger probability in `(0.0, 1.0]` (e.g., `0.01` at 50 Hz = 2.0 s mean interval).
        prob_per_step: f32,
    },
}

/// Physical gating condition for [`EventTerm::PushRobot`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
#[non_exhaustive]
pub enum PushGate {
    /// Apply regardless of robot pose.
    Always,
    /// Only push when upright and within grounded standing/locomotion root height,
    /// leaving mid-air flips, rolls, and handstands undisturbed.
    UprightGrounded {
        min_up_z: f32,
        min_z: f32,
        max_z: f32,
    },
}

/// Concrete event operation managed by [`EventManagerCfg`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
#[non_exhaustive]
pub enum EventTerm {
    /// Uniform pose perturbation on reset (root position, axis-angle orientation, joint positions).
    ResetPoseNoise {
        pos: [f32; 3],
        rot_axis: [f32; 3],
        joints: f32,
    },
    /// Uniform root linear/angular velocity perturbation on reset.
    ResetVelocityNoise { linear: [f32; 3], angular: [f32; 3] },
    /// Uniform ground/foot friction randomization.
    RandomizeFriction { min: f32, max: f32 },
    /// Uniform torso center-of-mass offset randomization.
    RandomizeComOffset { range: [f32; 3] },
    /// Uniform joint encoder bias randomization.
    RandomizeEncoderBias { range: f32 },
    /// BeyondMimic-style additive 6-DoF root velocity impulse (`push_by_setting_velocity`).
    PushRobot {
        lin_vel: [f32; 3],
        ang_vel: [f32; 3],
        gate: PushGate,
    },
    /// Sim-to-real per-world physical parameter randomization (mass/inertia, PD kp/kv,
    /// motor torque limits, joint friction/armature, ground restitution).
    RandomizePhysics {
        mass_scale: [f32; 2],
        kp_scale: [f32; 2],
        kv_scale: [f32; 2],
        motor_strength_scale: [f32; 2],
        joint_friction_scale: [f32; 2],
        restitution_range: [f32; 2],
    },
}

/// Named event entry inside [`EventManagerCfg`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EventTermCfg {
    pub name: String,
    pub mode: EventMode,
    pub term: EventTerm,
}

/// Event manager configuration (`EventManagerCfg`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct EventManagerCfg {
    pub terms: Vec<EventTermCfg>,
}

/// Sim-to-real physical parameter randomization ranges (`[min, max]`) resolved from
/// [`EventTerm::RandomizePhysics`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhysicsRandomizationParams {
    pub mass_scale: [f32; 2],
    pub kp_scale: [f32; 2],
    pub kv_scale: [f32; 2],
    pub motor_strength_scale: [f32; 2],
    pub joint_friction_scale: [f32; 2],
    pub restitution_range: [f32; 2],
}

impl Default for PhysicsRandomizationParams {
    fn default() -> Self {
        Self {
            mass_scale: [1.0, 1.0],
            kp_scale: [1.0, 1.0],
            kv_scale: [1.0, 1.0],
            motor_strength_scale: [1.0, 1.0],
            joint_friction_scale: [1.0, 1.0],
            restitution_range: [0.0, 0.0],
        }
    }
}

impl PhysicsRandomizationParams {
    /// True when any physical parameter has a non-degenerate randomization range.
    #[must_use]
    pub fn is_active(&self) -> bool {
        (self.mass_scale[1] - self.mass_scale[0]).abs() > 1e-6
            || (self.mass_scale[0] - 1.0).abs() > 1e-6
            || (self.kp_scale[1] - self.kp_scale[0]).abs() > 1e-6
            || (self.kp_scale[0] - 1.0).abs() > 1e-6
            || (self.kv_scale[1] - self.kv_scale[0]).abs() > 1e-6
            || (self.kv_scale[0] - 1.0).abs() > 1e-6
            || (self.motor_strength_scale[1] - self.motor_strength_scale[0]).abs() > 1e-6
            || (self.motor_strength_scale[0] - 1.0).abs() > 1e-6
            || (self.joint_friction_scale[1] - self.joint_friction_scale[0]).abs() > 1e-6
            || (self.joint_friction_scale[0] - 1.0).abs() > 1e-6
            || self.restitution_range[1].abs() > 1e-6
    }
}

/// Resolved reset-time randomization parameters extracted from [`EventManagerCfg`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResetRandomizationParams {
    pub pos: [f32; 3],
    pub rot_axis: [f32; 3],
    pub joints: f32,
    pub lin_vel: [f32; 3],
    pub ang_vel: [f32; 3],
    pub friction: (f32, f32),
    pub com: [f32; 3],
    pub encoder_bias: f32,
    pub physics: PhysicsRandomizationParams,
}

impl Default for ResetRandomizationParams {
    fn default() -> Self {
        Self {
            pos: [0.0; 3],
            rot_axis: [0.0; 3],
            joints: 0.0,
            lin_vel: [0.0; 3],
            ang_vel: [0.0; 3],
            friction: (0.75, 0.75),
            com: [0.0; 3],
            encoder_bias: 0.0,
            physics: PhysicsRandomizationParams::default(),
        }
    }
}

/// Resolved interval push specification extracted from [`EventManagerCfg`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PushEventSpec {
    pub prob_per_step: f32,
    pub lin_vel: [f32; 3],
    pub ang_vel: [f32; 3],
    pub gate: PushGate,
}

impl EventManagerCfg {
    /// Standard BeyondMimic/NablaPO reset & domain randomization events (no interval push).
    #[must_use]
    pub fn standard_mimic() -> Self {
        Self {
            terms: vec![
                EventTermCfg {
                    name: "reset_pose".into(),
                    mode: EventMode::Reset,
                    term: EventTerm::ResetPoseNoise {
                        pos: [0.05, 0.05, 0.01],
                        rot_axis: [0.1, 0.1, 0.2],
                        joints: 0.1,
                    },
                },
                EventTermCfg {
                    name: "reset_velocity".into(),
                    mode: EventMode::Reset,
                    term: EventTerm::ResetVelocityNoise {
                        linear: [0.5, 0.5, 0.2],
                        angular: [0.52, 0.52, 0.78],
                    },
                },
                EventTermCfg {
                    name: "foot_friction".into(),
                    mode: EventMode::Reset,
                    term: EventTerm::RandomizeFriction { min: 0.3, max: 1.2 },
                },
                EventTermCfg {
                    name: "base_com".into(),
                    mode: EventMode::Reset,
                    term: EventTerm::RandomizeComOffset {
                        range: [0.025, 0.05, 0.05],
                    },
                },
                EventTermCfg {
                    name: "encoder_bias".into(),
                    mode: EventMode::Reset,
                    term: EventTerm::RandomizeEncoderBias { range: 0.01 },
                },
            ],
        }
    }

    /// Insert or replace an event term by name.
    pub fn upsert(&mut self, cfg: EventTermCfg) {
        if let Some(slot) = self.terms.iter_mut().find(|t| t.name == cfg.name) {
            *slot = cfg;
        } else {
            self.terms.push(cfg);
        }
    }

    /// Remove an event term by name, returning whether one existed.
    pub fn remove(&mut self, name: &str) -> bool {
        let before = self.terms.len();
        self.terms.retain(|t| t.name != name);
        self.terms.len() != before
    }

    /// Strip interval perturbation events for clean evaluation / playback (`play = true`).
    pub fn strip_interval_events(&mut self) {
        self.terms
            .retain(|t| !matches!(t.mode, EventMode::Interval { .. }));
    }

    /// Resolve reset-time DR parameters from registered terms.
    #[must_use]
    pub fn reset_params(&self) -> ResetRandomizationParams {
        let mut p = ResetRandomizationParams::default();
        for entry in &self.terms {
            match entry.term {
                EventTerm::ResetPoseNoise {
                    pos,
                    rot_axis,
                    joints,
                } => {
                    p.pos = pos;
                    p.rot_axis = rot_axis;
                    p.joints = joints;
                }
                EventTerm::ResetVelocityNoise { linear, angular } => {
                    p.lin_vel = linear;
                    p.ang_vel = angular;
                }
                EventTerm::RandomizeFriction { min, max } => {
                    p.friction = (min, max);
                }
                EventTerm::RandomizeComOffset { range } => {
                    p.com = range;
                }
                EventTerm::RandomizeEncoderBias { range } => {
                    p.encoder_bias = range;
                }
                EventTerm::RandomizePhysics {
                    mass_scale,
                    kp_scale,
                    kv_scale,
                    motor_strength_scale,
                    joint_friction_scale,
                    restitution_range,
                } => {
                    p.physics = PhysicsRandomizationParams {
                        mass_scale,
                        kp_scale,
                        kv_scale,
                        motor_strength_scale,
                        joint_friction_scale,
                        restitution_range,
                    };
                }
                EventTerm::PushRobot { .. } => {}
            }
        }
        p
    }

    /// Collect active interval push events.
    #[must_use]
    pub fn interval_pushes(&self) -> Vec<PushEventSpec> {
        self.terms
            .iter()
            .filter_map(|entry| match (entry.mode, entry.term) {
                (
                    EventMode::Interval { prob_per_step },
                    EventTerm::PushRobot {
                        lin_vel,
                        ang_vel,
                        gate,
                    },
                ) => Some(PushEventSpec {
                    prob_per_step,
                    lin_vel,
                    ang_vel,
                    gate,
                }),
                _ => None,
            })
            .collect()
    }

    pub fn validate(&self) -> Result<()> {
        for entry in &self.terms {
            if entry.name.trim().is_empty() {
                return Err(Error::InvalidConfig {
                    field: "events.name",
                    reason: "event name must be non-empty".into(),
                });
            }
            if let EventMode::Interval { prob_per_step } = entry.mode
                && (!prob_per_step.is_finite() || prob_per_step <= 0.0 || prob_per_step > 1.0)
            {
                return Err(Error::InvalidConfig {
                    field: "events.mode.prob_per_step",
                    reason: format!("expected value in (0, 1], got {prob_per_step}"),
                });
            }
            match entry.term {
                EventTerm::RandomizeFriction { min, max }
                    if !min.is_finite() || !max.is_finite() || min <= 0.0 || min > max =>
                {
                    return Err(Error::InvalidConfig {
                        field: "events.foot_friction",
                        reason: format!("invalid friction range [{min}, {max}]"),
                    });
                }
                EventTerm::RandomizePhysics {
                    mass_scale,
                    kp_scale,
                    kv_scale,
                    motor_strength_scale,
                    joint_friction_scale,
                    restitution_range,
                } => {
                    for (field, pair, min_allowed) in [
                        ("events.physics.mass_scale", mass_scale, 0.1f32),
                        ("events.physics.kp_scale", kp_scale, 0.1f32),
                        ("events.physics.kv_scale", kv_scale, 0.1f32),
                        (
                            "events.physics.motor_strength_scale",
                            motor_strength_scale,
                            0.1f32,
                        ),
                        (
                            "events.physics.joint_friction_scale",
                            joint_friction_scale,
                            0.0f32,
                        ),
                    ] {
                        if !pair[0].is_finite()
                            || !pair[1].is_finite()
                            || pair[0] < min_allowed
                            || pair[0] > pair[1]
                        {
                            return Err(Error::InvalidConfig {
                                field,
                                reason: format!("invalid scale range {pair:?}"),
                            });
                        }
                    }
                    if !restitution_range[0].is_finite()
                        || !restitution_range[1].is_finite()
                        || restitution_range[0] < 0.0
                        || restitution_range[1] > 1.0
                        || restitution_range[0] > restitution_range[1]
                    {
                        return Err(Error::InvalidConfig {
                            field: "events.physics.restitution_range",
                            reason: format!("invalid restitution range {restitution_range:?}"),
                        });
                    }
                }
                EventTerm::PushRobot {
                    gate:
                        PushGate::UprightGrounded {
                            min_up_z,
                            min_z,
                            max_z,
                        },
                    ..
                } if !min_up_z.is_finite()
                    || !min_z.is_finite()
                    || !max_z.is_finite()
                    || !(-1.0..=1.0).contains(&min_up_z)
                    || min_z >= max_z =>
                {
                    return Err(Error::InvalidConfig {
                        field: "events.push_robot.gate",
                        reason: format!(
                            "invalid upright_grounded bounds min_up_z={min_up_z}, z=[{min_z}, {max_z}]"
                        ),
                    });
                }
                _ => {}
            }
        }
        Ok(())
    }
}

/// Differentiable reward / shaping term managed by [`RewardManagerCfg`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
#[non_exhaustive]
pub enum RewardTerm {
    /// Re-anchored tracked body positions: `weight * exp(-mse / std^2)`.
    BodyPos { std: f64 },
    /// Re-anchored tracked body orientations: `weight * exp(-rot_err / std^2)`.
    BodyOri { std: f64 },
    /// Tracked body linear velocities: `weight * exp(-mse / std^2)`.
    BodyLinVel { std: f64 },
    /// Tracked body angular velocities: `weight * exp(-mse / std^2)`.
    BodyAngVel { std: f64 },
    /// Global root/torso position: `weight * exp(-sq_err / std^2)`.
    RootPos { std: f64 },
    /// Global root/torso orientation: `weight * exp(-rot_err / std^2)`.
    RootOri { std: f64 },
    /// L2 setpoint action rate penalty.
    ActionRate,
    /// Soft joint limit excess penalty.
    JointLimit,
    /// Smooth quadratic barrier approaching height/tilt termination thresholds.
    TermBarrier {
        height_margin: f64,
        height_scale: f64,
        tilt_margin: f64,
        tilt_scale: f64,
    },
    /// Penalize upper-body / torso collision primitives approaching the floor
    /// (used by wheeled-legged tasks like Beni; omitted for acrobatic humanoids).
    TorsoClearancePenalty {
        margin: f64,
        linear: f64,
        quadratic: f64,
    },
    /// Post-jump touchdown & soft-landing absorption bonuses + high-speed leg guard
    /// (used by wheel-legged stunt tasks like Beni).
    SoftLandingAbsorption {
        rebound_v: f64,
        rebound_std: f64,
        rebound_w: f64,
        overshoot_z: f64,
        overshoot_std: f64,
        overshoot_w: f64,
        calm_std: f64,
        calm_w: f64,
        leg_speed_limit: f64,
        leg_speed_scale: f64,
        leg_speed_w: f64,
    },
    /// Exponential horizontal linear velocity tracking in body heading frame:
    /// `weight * exp(-((vx - vx_cmd)^2 + (vy - vy_cmd)^2) / std^2)`.
    TrackLinVelXY { std: f64 },
    /// Exponential yaw angular velocity tracking: `weight * exp(-(wz - wz_cmd)^2 / std^2)`.
    TrackAngVelZ { std: f64 },
    /// Penalize roll/pitch tilt away from upright: `weight * (g_x^2 + g_y^2)`.
    FlatOrientation,
    /// Penalize vertical root velocity bouncing: `weight * vz^2`.
    LinVelZPenalty,
    /// Penalize roll/pitch root angular velocity: `weight * (wx^2 + wy^2)`.
    AngVelXYPenalty,
    /// Exponential root height target (`target <= 0.0` auto-uses robot nominal standing height).
    BaseHeightTarget { target: f64, std: f64 },
    /// Mean squared deviation from default joint pose on masked joints.
    JointPosDefaultPenalty { mask: JointMask },
    /// L2 step-to-step action smoothness penalty: `weight * mean((a_t - a_{t-1})^2)`.
    ActionSmoothness,
    /// Constant survival reward per alive step (`weight * dt`).
    AliveBonus,
    /// Zero-TO time-localized apex height reward for [`CommandTerm::Jump`]:
    /// combines a broad gradient basin (`broad_std`) with a sharp peak (`sharp_std`)
    /// around `rel_z = nominal_z + target_height` near `phase = apex_phase`.
    JumpApexHeight { broad_std: f64, sharp_std: f64 },
    /// Isaac Lab / `mjlab` `feet_air_time` gait reward using [`SensorKind::Contact`] air-time
    /// tracking: rewards sustained swing duration above `threshold` seconds when moving.
    FeetAirTime { threshold: f64 },
    /// Isaac Lab / `mjlab` `feet_slide` penalty: penalizes horizontal foot velocity while in contact.
    FeetSlide,
    /// Isaac Lab / `mjlab` `undesired_contacts` penalty: penalizes body contact forces above
    /// `force_threshold` (Newtons) on tracked contact sensor bodies.
    UndesiredContacts { force_threshold: f64 },
    /// L2 action magnitude penalty: `weight * mean(a_t^2)`.
    ActionL2,
    /// L2 actuator torque / effort penalty: `weight * mean(tau_t^2)` derived from PD motor law.
    TorqueL2,
    /// L2 joint acceleration penalty: `weight * mean(((qd_t - qd_{t-1}) / dt)^2)`.
    JointAccL2,
}

/// Named weighted reward term inside [`RewardManagerCfg`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RewardTermCfg {
    pub name: String,
    pub weight: f64,
    pub term: RewardTerm,
}

/// Reward manager configuration (`RewardManagerCfg`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RewardManagerCfg {
    pub terms: Vec<RewardTermCfg>,
}

impl RewardManagerCfg {
    /// Standard BeyondMimic / NablaPO tracking rewards + soft termination barrier.
    #[must_use]
    pub fn standard_mimic() -> Self {
        Self {
            terms: vec![
                RewardTermCfg {
                    name: "body_pos".into(),
                    weight: 1.0,
                    term: RewardTerm::BodyPos { std: 0.3 },
                },
                RewardTermCfg {
                    name: "body_ori".into(),
                    weight: 1.0,
                    term: RewardTerm::BodyOri { std: 0.4 },
                },
                RewardTermCfg {
                    name: "body_lin_vel".into(),
                    weight: 1.0,
                    term: RewardTerm::BodyLinVel { std: 1.0 },
                },
                RewardTermCfg {
                    name: "body_ang_vel".into(),
                    weight: 1.0,
                    term: RewardTerm::BodyAngVel { std: 314.0 / 100.0 },
                },
                RewardTermCfg {
                    name: "root_pos".into(),
                    weight: 0.5,
                    term: RewardTerm::RootPos { std: 0.3 },
                },
                RewardTermCfg {
                    name: "root_ori".into(),
                    weight: 0.5,
                    term: RewardTerm::RootOri { std: 0.4 },
                },
                RewardTermCfg {
                    name: "action_rate".into(),
                    weight: -0.1,
                    term: RewardTerm::ActionRate,
                },
                RewardTermCfg {
                    name: "joint_limit".into(),
                    weight: -2.0,
                    term: RewardTerm::JointLimit,
                },
                RewardTermCfg {
                    name: "term_barrier".into(),
                    weight: -2.0,
                    term: RewardTerm::TermBarrier {
                        height_margin: 0.08,
                        height_scale: 0.17,
                        tilt_margin: 0.10,
                        tilt_scale: 0.70,
                    },
                },
            ],
        }
    }

    pub fn upsert(&mut self, cfg: RewardTermCfg) {
        if let Some(slot) = self.terms.iter_mut().find(|t| t.name == cfg.name) {
            *slot = cfg;
        } else {
            self.terms.push(cfg);
        }
    }

    pub fn remove(&mut self, name: &str) -> bool {
        let before = self.terms.len();
        self.terms.retain(|t| t.name != name);
        self.terms.len() != before
    }

    /// True if any registered reward term requires upper-body floor clearance kinematics.
    #[must_use]
    pub fn uses_torso_clearance(&self) -> bool {
        self.terms
            .iter()
            .any(|t| matches!(t.term, RewardTerm::TorsoClearancePenalty { .. }))
    }

    pub fn validate(&self) -> Result<()> {
        for entry in &self.terms {
            if entry.name.trim().is_empty() {
                return Err(Error::InvalidConfig {
                    field: "rewards.name",
                    reason: "reward term name must be non-empty".into(),
                });
            }
            if !entry.weight.is_finite() {
                return Err(Error::InvalidConfig {
                    field: "rewards.weight",
                    reason: format!("non-finite weight for `{}`", entry.name),
                });
            }
            match entry.term {
                RewardTerm::BodyPos { std }
                | RewardTerm::BodyOri { std }
                | RewardTerm::BodyLinVel { std }
                | RewardTerm::BodyAngVel { std }
                | RewardTerm::RootPos { std }
                | RewardTerm::RootOri { std }
                | RewardTerm::TrackLinVelXY { std }
                | RewardTerm::TrackAngVelZ { std }
                | RewardTerm::BaseHeightTarget { std, .. }
                    if !std.is_finite() || std <= 0.0 =>
                {
                    return Err(Error::InvalidConfig {
                        field: "rewards.std",
                        reason: format!("std must be finite and > 0 for `{}`", entry.name),
                    });
                }
                RewardTerm::JumpApexHeight {
                    broad_std,
                    sharp_std,
                } if !broad_std.is_finite()
                    || broad_std <= 0.0
                    || !sharp_std.is_finite()
                    || sharp_std <= 0.0 =>
                {
                    return Err(Error::InvalidConfig {
                        field: "rewards.jump_apex_height",
                        reason: format!("broad_std and sharp_std must be > 0 for `{}`", entry.name),
                    });
                }
                RewardTerm::TorsoClearancePenalty { margin, .. }
                    if !margin.is_finite() || margin <= 0.0 =>
                {
                    return Err(Error::InvalidConfig {
                        field: "rewards.torso_clearance.margin",
                        reason: format!("margin must be finite and > 0, got {margin}"),
                    });
                }
                RewardTerm::FeetAirTime { threshold }
                    if !threshold.is_finite() || threshold < 0.0 =>
                {
                    return Err(Error::InvalidConfig {
                        field: "rewards.feet_air_time.threshold",
                        reason: format!("threshold must be finite and >= 0, got {threshold}"),
                    });
                }
                RewardTerm::UndesiredContacts { force_threshold }
                    if !force_threshold.is_finite() || force_threshold < 0.0 =>
                {
                    return Err(Error::InvalidConfig {
                        field: "rewards.undesired_contacts.force_threshold",
                        reason: format!(
                            "force_threshold must be finite and >= 0, got {force_threshold}"
                        ),
                    });
                }
                _ => {}
            }
        }
        Ok(())
    }
}

/// Whether a termination condition represents an episode failure or a bootstrap-preserving timeout.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum TerminationKind {
    /// Physical fall / illegal contact / numerical divergence (`terminal = true`, no bootstrap).
    Failure,
    /// Clip end / step horizon reached (`truncated = true`, value bootstrapped).
    TimeOut,
}

/// Concrete termination condition managed by [`TerminationManagerCfg`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
#[non_exhaustive]
pub enum TerminationTerm {
    /// Terminate when `|root_z - ref_z| > threshold`.
    HeightError { threshold: f64 },
    /// Terminate when `|g_z - ref_g_z| > threshold`.
    TiltError { threshold: f64 },
    /// Terminate when any state coordinate or velocity becomes NaN/Inf.
    NonFiniteState,
    /// Terminate when minimum upper-body/torso collision clearance drops below `min_clearance`.
    TorsoClearance { min_clearance: f64 },
    /// Truncate at the last frame of the active reference clip.
    ClipEnd,
    /// Truncate once episode age reaches `max_steps`.
    MaxEpisodeSteps { max_steps: u32 },
    /// Failure when root height drops below `min_height_ratio * nominal_z` (non-Mimic locomotion).
    BaseHeightBelow { min_height_ratio: f64 },
    /// Failure when upright cosine drop `1 - up_z > max_cos_drop` (e.g., `0.5` ≈ 60° tilt).
    BaseTiltExceeds { max_cos_drop: f64 },
    /// Failure when any contact sensor force exceeds `force_threshold` (Newtons),
    /// matching Isaac Lab / `mjlab` `illegal_contact`.
    IllegalContact { force_threshold: f64 },
}

/// Named termination entry inside [`TerminationManagerCfg`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TerminationTermCfg {
    pub name: String,
    pub kind: TerminationKind,
    pub term: TerminationTerm,
}

/// Termination manager configuration (`TerminationManagerCfg`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TerminationManagerCfg {
    pub terms: Vec<TerminationTermCfg>,
}

impl TerminationManagerCfg {
    /// Standard BeyondMimic / NablaPO humanoid tracking terminations (no torso clearance check).
    #[must_use]
    pub fn standard_mimic(max_steps: u32) -> Self {
        Self {
            terms: vec![
                TerminationTermCfg {
                    name: "height_error".into(),
                    kind: TerminationKind::Failure,
                    term: TerminationTerm::HeightError { threshold: 0.25 },
                },
                TerminationTermCfg {
                    name: "tilt_error".into(),
                    kind: TerminationKind::Failure,
                    term: TerminationTerm::TiltError { threshold: 0.8 },
                },
                TerminationTermCfg {
                    name: "non_finite".into(),
                    kind: TerminationKind::Failure,
                    term: TerminationTerm::NonFiniteState,
                },
                TerminationTermCfg {
                    name: "clip_end".into(),
                    kind: TerminationKind::TimeOut,
                    term: TerminationTerm::ClipEnd,
                },
                TerminationTermCfg {
                    name: "time_out".into(),
                    kind: TerminationKind::TimeOut,
                    term: TerminationTerm::MaxEpisodeSteps { max_steps },
                },
            ],
        }
    }

    pub fn upsert(&mut self, cfg: TerminationTermCfg) {
        if let Some(slot) = self.terms.iter_mut().find(|t| t.name == cfg.name) {
            *slot = cfg;
        } else {
            self.terms.push(cfg);
        }
    }

    pub fn remove(&mut self, name: &str) -> bool {
        let before = self.terms.len();
        self.terms.retain(|t| t.name != name);
        self.terms.len() != before
    }

    /// True if any registered termination requires upper-body floor clearance kinematics.
    #[must_use]
    pub fn uses_torso_clearance(&self) -> bool {
        self.terms
            .iter()
            .any(|t| matches!(t.term, TerminationTerm::TorsoClearance { .. }))
    }

    #[must_use]
    pub fn max_episode_steps(&self) -> Option<u32> {
        self.terms.iter().find_map(|t| match t.term {
            TerminationTerm::MaxEpisodeSteps { max_steps } => Some(max_steps),
            _ => None,
        })
    }

    pub fn validate(&self) -> Result<()> {
        for entry in &self.terms {
            if entry.name.trim().is_empty() {
                return Err(Error::InvalidConfig {
                    field: "terminations.name",
                    reason: "termination term name must be non-empty".into(),
                });
            }
            match entry.term {
                TerminationTerm::HeightError { threshold }
                | TerminationTerm::TiltError { threshold }
                | TerminationTerm::BaseHeightBelow {
                    min_height_ratio: threshold,
                }
                | TerminationTerm::BaseTiltExceeds {
                    max_cos_drop: threshold,
                }
                | TerminationTerm::IllegalContact {
                    force_threshold: threshold,
                } if !threshold.is_finite() || threshold <= 0.0 => {
                    return Err(Error::InvalidConfig {
                        field: "terminations.threshold",
                        reason: format!("threshold must be finite and > 0 for `{}`", entry.name),
                    });
                }
                TerminationTerm::TorsoClearance { min_clearance }
                    if !min_clearance.is_finite() || min_clearance < 0.0 =>
                {
                    return Err(Error::InvalidConfig {
                        field: "terminations.torso_clearance",
                        reason: format!(
                            "min_clearance must be finite and >= 0, got {min_clearance}"
                        ),
                    });
                }
                TerminationTerm::MaxEpisodeSteps { max_steps: 0 } => {
                    return Err(Error::InvalidConfig {
                        field: "terminations.max_steps",
                        reason: "max_steps must be >= 1".into(),
                    });
                }
                _ => {}
            }
        }
        Ok(())
    }
}

/// Complete Isaac Lab / `mjlab`-style manager-based RL environment configuration (`ManagerBasedRlEnvCfg`).
///
/// Defined purely in Rust code (no TOML task deserialization).
#[derive(Clone, Debug, PartialEq)]
pub struct ManagerBasedRlEnvCfg {
    pub task_id: String,
    pub family: TaskFamily,
    pub sim: SimCfg,
    pub terrain: TerrainCfg,
    pub actions: ActionManagerCfg,
    pub sensors: SensorManagerCfg,
    pub commands: CommandManagerCfg,
    pub observations: ObservationManagerCfg,
    pub events: EventManagerCfg,
    pub rewards: RewardManagerCfg,
    pub terminations: TerminationManagerCfg,
    pub curriculum: CurriculumManagerCfg,
    pub metrics: MetricsManagerCfg,
}

impl ManagerBasedRlEnvCfg {
    /// Clean humanoid whole-body motion tracking (`Nabla-Mimic-Humanoid-Flat-v0`).
    #[must_use]
    pub fn humanoid_mimic_flat() -> Self {
        let sim = SimCfg::default();
        Self {
            task_id: crate::registry::TASK_HUMANOID_FLAT.into(),
            family: TaskFamily::MotionTracking,
            sim,
            terrain: TerrainCfg::Plane,
            actions: ActionManagerCfg::model_default(),
            sensors: SensorManagerCfg::default(),
            commands: CommandManagerCfg::default(),
            observations: ObservationManagerCfg::default(),
            events: EventManagerCfg::standard_mimic(),
            rewards: RewardManagerCfg::standard_mimic(),
            terminations: TerminationManagerCfg::standard_mimic(sim.episode_max_steps),
            curriculum: CurriculumManagerCfg::default(),
            metrics: MetricsManagerCfg::default(),
        }
    }

    /// Humanoid motion tracking + BeyondMimic-style upright periodic push recovery
    /// (`Nabla-Mimic-Humanoid-Push-v0`).
    #[must_use]
    pub fn humanoid_mimic_push() -> Self {
        let mut cfg = Self::humanoid_mimic_flat();
        cfg.task_id = crate::registry::TASK_HUMANOID_PUSH.into();
        cfg.events.upsert(EventTermCfg {
            name: "push_robot".into(),
            mode: EventMode::Interval {
                prob_per_step: 0.01,
            },
            term: EventTerm::PushRobot {
                lin_vel: [0.45, 0.45, 0.10],
                ang_vel: [0.40, 0.40, 0.50],
                gate: PushGate::UprightGrounded {
                    min_up_z: 0.85,
                    min_z: 0.58,
                    max_z: 0.92,
                },
            },
        });
        cfg
    }

    /// Wheeled-legged Beni stunt tracking with upper-body clearance guard & soft-landing bonuses
    /// (`Nabla-Mimic-Beni-Stunts-v0`).
    #[must_use]
    pub fn beni_stunts() -> Self {
        let mut cfg = Self::humanoid_mimic_flat();
        cfg.task_id = crate::registry::TASK_BENI_STUNTS.into();
        cfg.rewards.upsert(RewardTermCfg {
            name: "joint_limit".into(),
            weight: -3.0,
            term: RewardTerm::JointLimit,
        });
        cfg.rewards.upsert(RewardTermCfg {
            name: "torso_clearance".into(),
            weight: -1.0,
            term: RewardTerm::TorsoClearancePenalty {
                margin: 0.014,
                linear: 0.08,
                quadratic: 0.16,
            },
        });
        cfg.rewards.upsert(RewardTermCfg {
            name: "soft_landing".into(),
            weight: 1.0,
            term: RewardTerm::SoftLandingAbsorption {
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
        });
        cfg.terminations.upsert(TerminationTermCfg {
            name: "torso_clearance".into(),
            kind: TerminationKind::Failure,
            term: TerminationTerm::TorsoClearance {
                min_clearance: 0.002,
            },
        });
        cfg
    }

    /// Zero-mocap body-frame velocity command locomotion on flat ground for any humanoid
    /// (`Nabla-Velocity-Flat-v0`).
    #[must_use]
    pub fn velocity_flat() -> Self {
        let sim = SimCfg::default();
        let policy_terms = vec![
            ObsTermCfg {
                name: "projected_gravity".into(),
                term: ObsTerm::ProjectedGravity,
                noise: 0.05,
                scale: 1.0,
                clip: None,
            },
            ObsTermCfg {
                name: "base_ang_vel".into(),
                term: ObsTerm::BaseAngVel { scale: 0.5 },
                noise: 0.10,
                scale: 1.0,
                clip: None,
            },
            ObsTermCfg {
                name: "joint_pos".into(),
                term: ObsTerm::JointPosRel {
                    mask: JointMask::PositionOnly,
                },
                noise: 0.01,
                scale: 1.0,
                clip: None,
            },
            ObsTermCfg {
                name: "joint_vel".into(),
                term: ObsTerm::JointVel {
                    scale: 0.2,
                    mask: JointMask::All,
                },
                noise: 0.10,
                scale: 1.0,
                clip: None,
            },
            ObsTermCfg {
                name: "last_action".into(),
                term: ObsTerm::LastAction,
                noise: 0.0,
                scale: 1.0,
                clip: None,
            },
            ObsTermCfg {
                name: "velocity_command".into(),
                term: ObsTerm::VelocityCommand2D,
                noise: 0.0,
                scale: 1.0,
                clip: None,
            },
        ];
        let mut critic_terms = policy_terms.clone();
        for t in &mut critic_terms {
            t.noise = 0.0;
        }
        critic_terms.extend([
            ObsTermCfg {
                name: "base_lin_vel".into(),
                term: ObsTerm::BaseLinVel { scale: 1.0 },
                noise: 0.0,
                scale: 1.0,
                clip: None,
            },
            ObsTermCfg {
                name: "root_height".into(),
                term: ObsTerm::RootHeight,
                noise: 0.0,
                scale: 1.0,
                clip: None,
            },
            ObsTermCfg {
                name: "domain_context".into(),
                term: ObsTerm::DomainContext,
                noise: 0.0,
                scale: 1.0,
                clip: None,
            },
        ]);
        let mut events = EventManagerCfg::standard_mimic();
        events.upsert(EventTermCfg {
            name: "push_robot".into(),
            mode: EventMode::Interval {
                prob_per_step: 0.008,
            },
            term: EventTerm::PushRobot {
                lin_vel: [0.40, 0.40, 0.08],
                ang_vel: [0.35, 0.35, 0.40],
                gate: PushGate::UprightGrounded {
                    min_up_z: 0.80,
                    min_z: 0.10,
                    max_z: 1.50,
                },
            },
        });
        Self {
            task_id: crate::registry::TASK_VELOCITY_FLAT.into(),
            family: TaskFamily::VelocityLocomotion,
            sim,
            terrain: TerrainCfg::Plane,
            actions: ActionManagerCfg::model_default(),
            sensors: SensorManagerCfg::standard_locomotion(),
            commands: CommandManagerCfg {
                terms: vec![CommandTermCfg {
                    name: "base_velocity".into(),
                    term: CommandTerm::Velocity2D {
                        lin_vel_x: [-0.8, 1.2],
                        lin_vel_y: [-0.4, 0.4],
                        ang_vel_z: [-1.0, 1.0],
                        resample_prob: 0.005,
                        standing_prob: 0.15,
                    },
                }],
            },
            observations: ObservationManagerCfg {
                enable_corruption: true,
                anchor_ori_noise: 0.0,
                sensor_noise: SensorNoiseCfg::default(),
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
            rewards: RewardManagerCfg {
                terms: vec![
                    RewardTermCfg {
                        name: "track_lin_vel_xy".into(),
                        weight: 2.0,
                        term: RewardTerm::TrackLinVelXY { std: 0.5 },
                    },
                    RewardTermCfg {
                        name: "track_ang_vel_z".into(),
                        weight: 1.0,
                        term: RewardTerm::TrackAngVelZ { std: 0.5 },
                    },
                    RewardTermCfg {
                        name: "base_height".into(),
                        weight: 1.0,
                        term: RewardTerm::BaseHeightTarget {
                            target: 0.0,
                            std: 0.15,
                        },
                    },
                    RewardTermCfg {
                        name: "flat_orientation".into(),
                        weight: -2.0,
                        term: RewardTerm::FlatOrientation,
                    },
                    RewardTermCfg {
                        name: "lin_vel_z".into(),
                        weight: -0.5,
                        term: RewardTerm::LinVelZPenalty,
                    },
                    RewardTermCfg {
                        name: "ang_vel_xy".into(),
                        weight: -0.05,
                        term: RewardTerm::AngVelXYPenalty,
                    },
                    RewardTermCfg {
                        name: "joint_posture".into(),
                        weight: -0.25,
                        term: RewardTerm::JointPosDefaultPenalty {
                            mask: JointMask::PositionOnly,
                        },
                    },
                    RewardTermCfg {
                        name: "action_smoothness".into(),
                        weight: -0.05,
                        term: RewardTerm::ActionSmoothness,
                    },
                    RewardTermCfg {
                        name: "joint_limit".into(),
                        weight: -2.0,
                        term: RewardTerm::JointLimit,
                    },
                    RewardTermCfg {
                        name: "alive".into(),
                        weight: 0.5,
                        term: RewardTerm::AliveBonus,
                    },
                ],
            },
            terminations: TerminationManagerCfg {
                terms: vec![
                    TerminationTermCfg {
                        name: "base_height_below".into(),
                        kind: TerminationKind::Failure,
                        term: TerminationTerm::BaseHeightBelow {
                            min_height_ratio: 0.55,
                        },
                    },
                    TerminationTermCfg {
                        name: "base_tilt".into(),
                        kind: TerminationKind::Failure,
                        term: TerminationTerm::BaseTiltExceeds { max_cos_drop: 0.6 },
                    },
                    TerminationTermCfg {
                        name: "non_finite".into(),
                        kind: TerminationKind::Failure,
                        term: TerminationTerm::NonFiniteState,
                    },
                    TerminationTermCfg {
                        name: "time_out".into(),
                        kind: TerminationKind::TimeOut,
                        term: TerminationTerm::MaxEpisodeSteps {
                            max_steps: sim.episode_max_steps,
                        },
                    },
                ],
            },
            curriculum: CurriculumManagerCfg::default(),
            metrics: MetricsManagerCfg::standard_locomotion(),
        }
    }

    /// Zero-mocap wheel-legged velocity locomotion with 360-degree `sin/cos` wheel joint encoding
    /// and upper-body floor clearance guard (`Nabla-Velocity-WheelLegged-v0`).
    #[must_use]
    pub fn velocity_wheel_legged() -> Self {
        let mut cfg = Self::velocity_flat();
        cfg.task_id = crate::registry::TASK_VELOCITY_WHEEL_LEGGED.into();
        cfg.commands = CommandManagerCfg {
            terms: vec![CommandTermCfg {
                name: "base_velocity".into(),
                term: CommandTerm::Velocity2D {
                    lin_vel_x: [-1.5, 1.5],
                    lin_vel_y: [0.0, 0.0],
                    ang_vel_z: [-2.0, 2.0],
                    resample_prob: 0.005,
                    standing_prob: 0.15,
                },
            }],
        };
        // Insert 360-degree continuous sin/cos encoding for wheel joints into both policy and critic.
        for group in &mut cfg.observations.groups {
            group.terms.insert(
                3,
                ObsTermCfg {
                    name: "wheel_pos_sincos".into(),
                    term: ObsTerm::JointPosSinCos {
                        mask: JointMask::VelocityOnly,
                    },
                    noise: 0.0,
                    scale: 1.0,
                    clip: None,
                },
            );
        }
        cfg.rewards.upsert(RewardTermCfg {
            name: "torso_clearance".into(),
            weight: -1.0,
            term: RewardTerm::TorsoClearancePenalty {
                margin: 0.014,
                linear: 0.08,
                quadratic: 0.16,
            },
        });
        cfg.terminations.upsert(TerminationTermCfg {
            name: "torso_clearance".into(),
            kind: TerminationKind::Failure,
            term: TerminationTerm::TorsoClearance {
                min_clearance: 0.002,
            },
        });
        cfg
    }

    /// Zero-mocap closed-chain wheel-legged velocity locomotion for SE3 SerialLeg
    /// (`Nabla-Velocity-SerialLeg-v0`): policy observes only encoder-equipped actuated joints
    /// + 360-degree wheel `sin/cos`, while critic observes all joints including passive knees/couplers.
    #[must_use]
    pub fn velocity_serialleg() -> Self {
        let sim = SimCfg::default();
        let policy_terms = vec![
            ObsTermCfg {
                name: "projected_gravity".into(),
                term: ObsTerm::ProjectedGravity,
                noise: 0.05,
                scale: 1.0,
                clip: None,
            },
            ObsTermCfg {
                name: "base_ang_vel".into(),
                term: ObsTerm::BaseAngVel { scale: 0.5 },
                noise: 0.10,
                scale: 1.0,
                clip: None,
            },
            ObsTermCfg {
                name: "actuated_leg_pos".into(),
                term: ObsTerm::JointPosRel {
                    mask: JointMask::ActuatedPositionOnly,
                },
                noise: 0.01,
                scale: 1.0,
                clip: None,
            },
            ObsTermCfg {
                name: "wheel_pos_sincos".into(),
                term: ObsTerm::JointPosSinCos {
                    mask: JointMask::VelocityOnly,
                },
                noise: 0.0,
                scale: 1.0,
                clip: None,
            },
            ObsTermCfg {
                name: "actuated_joint_vel".into(),
                term: ObsTerm::JointVel {
                    scale: 0.2,
                    mask: JointMask::ActuatedAll,
                },
                noise: 0.10,
                scale: 1.0,
                clip: None,
            },
            ObsTermCfg {
                name: "last_action".into(),
                term: ObsTerm::LastAction,
                noise: 0.0,
                scale: 1.0,
                clip: None,
            },
            ObsTermCfg {
                name: "velocity_command".into(),
                term: ObsTerm::VelocityCommand2D,
                noise: 0.0,
                scale: 1.0,
                clip: None,
            },
        ];
        let critic_terms = vec![
            ObsTermCfg {
                name: "projected_gravity".into(),
                term: ObsTerm::ProjectedGravity,
                noise: 0.0,
                scale: 1.0,
                clip: None,
            },
            ObsTermCfg {
                name: "base_ang_vel".into(),
                term: ObsTerm::BaseAngVel { scale: 0.5 },
                noise: 0.0,
                scale: 1.0,
                clip: None,
            },
            ObsTermCfg {
                name: "all_joint_pos".into(),
                term: ObsTerm::JointPosRel {
                    mask: JointMask::All,
                },
                noise: 0.0,
                scale: 1.0,
                clip: None,
            },
            ObsTermCfg {
                name: "wheel_pos_sincos".into(),
                term: ObsTerm::JointPosSinCos {
                    mask: JointMask::VelocityOnly,
                },
                noise: 0.0,
                scale: 1.0,
                clip: None,
            },
            ObsTermCfg {
                name: "all_joint_vel".into(),
                term: ObsTerm::JointVel {
                    scale: 0.2,
                    mask: JointMask::All,
                },
                noise: 0.0,
                scale: 1.0,
                clip: None,
            },
            ObsTermCfg {
                name: "last_action".into(),
                term: ObsTerm::LastAction,
                noise: 0.0,
                scale: 1.0,
                clip: None,
            },
            ObsTermCfg {
                name: "velocity_command".into(),
                term: ObsTerm::VelocityCommand2D,
                noise: 0.0,
                scale: 1.0,
                clip: None,
            },
            ObsTermCfg {
                name: "base_lin_vel".into(),
                term: ObsTerm::BaseLinVel { scale: 1.0 },
                noise: 0.0,
                scale: 1.0,
                clip: None,
            },
            ObsTermCfg {
                name: "root_height".into(),
                term: ObsTerm::RootHeight,
                noise: 0.0,
                scale: 1.0,
                clip: None,
            },
            ObsTermCfg {
                name: "domain_context".into(),
                term: ObsTerm::DomainContext,
                noise: 0.0,
                scale: 1.0,
                clip: None,
            },
        ];
        let mut events = EventManagerCfg::standard_mimic();
        events.upsert(EventTermCfg {
            name: "push_robot".into(),
            mode: EventMode::Interval {
                prob_per_step: 0.008,
            },
            term: EventTerm::PushRobot {
                lin_vel: [0.35, 0.35, 0.05],
                ang_vel: [0.30, 0.30, 0.35],
                gate: PushGate::UprightGrounded {
                    min_up_z: 0.80,
                    min_z: 0.14,
                    max_z: 0.40,
                },
            },
        });
        Self {
            task_id: crate::registry::TASK_VELOCITY_SERIALLEG.into(),
            family: TaskFamily::VelocityLocomotion,
            sim,
            terrain: TerrainCfg::Plane,
            actions: ActionManagerCfg::model_default(),
            sensors: SensorManagerCfg::standard_locomotion(),
            commands: CommandManagerCfg {
                terms: vec![CommandTermCfg {
                    name: "base_velocity".into(),
                    term: CommandTerm::Velocity2D {
                        lin_vel_x: [-1.5, 1.5],
                        lin_vel_y: [0.0, 0.0],
                        ang_vel_z: [-2.0, 2.0],
                        resample_prob: 0.005,
                        standing_prob: 0.15,
                    },
                }],
            },
            observations: ObservationManagerCfg {
                enable_corruption: true,
                anchor_ori_noise: 0.0,
                sensor_noise: SensorNoiseCfg::default(),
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
            rewards: RewardManagerCfg {
                terms: vec![
                    RewardTermCfg {
                        name: "track_lin_vel_xy".into(),
                        weight: 2.5,
                        term: RewardTerm::TrackLinVelXY { std: 0.5 },
                    },
                    RewardTermCfg {
                        name: "track_ang_vel_z".into(),
                        weight: 1.2,
                        term: RewardTerm::TrackAngVelZ { std: 0.5 },
                    },
                    RewardTermCfg {
                        name: "base_height".into(),
                        weight: 1.5,
                        term: RewardTerm::BaseHeightTarget {
                            target: 0.0,
                            std: 0.08,
                        },
                    },
                    RewardTermCfg {
                        name: "flat_orientation".into(),
                        weight: -3.0,
                        term: RewardTerm::FlatOrientation,
                    },
                    RewardTermCfg {
                        name: "lin_vel_z".into(),
                        weight: -0.5,
                        term: RewardTerm::LinVelZPenalty,
                    },
                    RewardTermCfg {
                        name: "ang_vel_xy".into(),
                        weight: -0.08,
                        term: RewardTerm::AngVelXYPenalty,
                    },
                    RewardTermCfg {
                        name: "joint_posture".into(),
                        weight: -0.30,
                        term: RewardTerm::JointPosDefaultPenalty {
                            mask: JointMask::ActuatedPositionOnly,
                        },
                    },
                    RewardTermCfg {
                        name: "action_smoothness".into(),
                        weight: -0.05,
                        term: RewardTerm::ActionSmoothness,
                    },
                    RewardTermCfg {
                        name: "joint_limit".into(),
                        weight: -2.0,
                        term: RewardTerm::JointLimit,
                    },
                    RewardTermCfg {
                        name: "alive".into(),
                        weight: 0.5,
                        term: RewardTerm::AliveBonus,
                    },
                ],
            },
            terminations: TerminationManagerCfg {
                terms: vec![
                    TerminationTermCfg {
                        name: "base_height_below".into(),
                        kind: TerminationKind::Failure,
                        term: TerminationTerm::BaseHeightBelow {
                            min_height_ratio: 0.55,
                        },
                    },
                    TerminationTermCfg {
                        name: "base_tilt".into(),
                        kind: TerminationKind::Failure,
                        term: TerminationTerm::BaseTiltExceeds { max_cos_drop: 0.80 },
                    },
                    TerminationTermCfg {
                        name: "non_finite".into(),
                        kind: TerminationKind::Failure,
                        term: TerminationTerm::NonFiniteState,
                    },
                    TerminationTermCfg {
                        name: "time_out".into(),
                        kind: TerminationKind::TimeOut,
                        term: TerminationTerm::MaxEpisodeSteps {
                            max_steps: sim.episode_max_steps,
                        },
                    },
                ],
            },
            curriculum: CurriculumManagerCfg::default(),
            metrics: MetricsManagerCfg::standard_locomotion(),
        }
    }

    /// Zero-mocap rough-terrain velocity locomotion for humanoids (`Nabla-Velocity-Rough-v0`):
    /// uses Isaac Lab-style multi-tile curriculum heightfield + asymmetric `HeightScan` critic.
    #[must_use]
    pub fn velocity_rough() -> Self {
        let mut cfg = Self::velocity_flat();
        cfg.task_id = crate::registry::TASK_VELOCITY_ROUGH.into();
        cfg.terrain = TerrainCfg::rough_locomotion();
        cfg.curriculum = CurriculumManagerCfg::rough_locomotion();
        if let Some(critic) = cfg
            .observations
            .groups
            .iter_mut()
            .find(|g| g.name == "critic")
        {
            critic.terms.push(ObsTermCfg {
                name: "height_scan".into(),
                term: ObsTerm::HeightScan {
                    size: [1.2, 0.8],
                    resolution: 0.2,
                    offset: 0.75,
                },
                noise: 0.0,
                scale: 1.0,
                clip: None,
            });
        }
        cfg
    }

    /// Zero-mocap rough-terrain closed-chain velocity locomotion for SE3 SerialLeg
    /// (`Nabla-Velocity-SerialLeg-Rough-v0`): blind 29-dim proprioceptive policy +
    /// asymmetric `HeightScan` critic across random cobbles, waves, 14° slopes, and bumps.
    #[must_use]
    pub fn velocity_serialleg_rough() -> Self {
        let mut cfg = Self::velocity_serialleg();
        cfg.task_id = crate::registry::TASK_VELOCITY_SERIALLEG_ROUGH.into();
        cfg.terrain = TerrainCfg::serialleg_rough();
        cfg.curriculum = CurriculumManagerCfg::rough_locomotion();
        cfg.rewards.upsert(RewardTermCfg {
            name: "action_smoothness".into(),
            weight: -0.15,
            term: RewardTerm::ActionSmoothness,
        });
        if let Some(critic) = cfg
            .observations
            .groups
            .iter_mut()
            .find(|g| g.name == "critic")
        {
            critic.terms.push(ObsTermCfg {
                name: "height_scan".into(),
                term: ObsTerm::HeightScan {
                    size: [1.0, 0.6],
                    resolution: 0.2,
                    offset: 0.22,
                },
                noise: 0.0,
                scale: 1.0,
                clip: None,
            });
        }
        cfg
    }

    /// Zero-TO differentiable jumping + locomotion for SE3 SerialLeg (`Nabla-Jump-SerialLeg-v0`).
    ///
    /// Specifies ONLY the target apex height `[0.22, 0.42] m` above nominal standing height and a
    /// `45`-step (`0.90 s`) jump window — NO crouch trajectory or reference joint angles.
    /// Differentiable BPTT (`horizon = 48`) discovers deep crouching, 300 N spring-assisted launch,
    /// level mid-air flight, and soft cushioned landing purely from physics gradients.
    #[must_use]
    pub fn jump_serialleg() -> Self {
        let mut cfg = Self::velocity_serialleg();
        cfg.task_id = crate::registry::TASK_JUMP_SERIALLEG.into();
        cfg.commands = CommandManagerCfg {
            terms: vec![
                CommandTermCfg {
                    name: "base_velocity".into(),
                    term: CommandTerm::Velocity2D {
                        lin_vel_x: [-0.9, 1.0],
                        lin_vel_y: [0.0, 0.0],
                        ang_vel_z: [-1.5, 1.5],
                        resample_prob: 0.005,
                        standing_prob: 0.35,
                    },
                },
                CommandTermCfg {
                    name: "jump".into(),
                    term: CommandTerm::Jump {
                        height_range: [0.22, 0.42],
                        duration_steps: 50,
                        trigger_prob: 0.03,
                        apex_phase: 0.56,
                        apex_phase_std: 0.09,
                    },
                },
            ],
        };
        for group in &mut cfg.observations.groups {
            group.terms.push(ObsTermCfg {
                name: "jump_command".into(),
                term: ObsTerm::JumpCommand,
                noise: 0.0,
                scale: 1.0,
                clip: None,
            });
        }
        cfg.rewards.upsert(RewardTermCfg {
            name: "jump_apex_height".into(),
            weight: 35.0,
            term: RewardTerm::JumpApexHeight {
                broad_std: 0.28,
                sharp_std: 0.09,
            },
        });
        cfg.rewards.upsert(RewardTermCfg {
            name: "action_smoothness".into(),
            weight: -0.10,
            term: RewardTerm::ActionSmoothness,
        });
        // Allow deep pre-jump crouching (~0.10 m) without triggering a false fall kill.
        cfg.terminations.upsert(TerminationTermCfg {
            name: "base_height_below".into(),
            kind: TerminationKind::Failure,
            term: TerminationTerm::BaseHeightBelow {
                min_height_ratio: 0.42,
            },
        });
        cfg
    }

    /// Zero-TO rough-terrain running + jumping for SE3 SerialLeg (`Nabla-Jump-SerialLeg-Rough-v0`):
    /// blind 33-dim proprioceptive + jump-command policy paired with an asymmetric 85-dim
    /// `HeightScan` critic across random cobbles, smooth waves, 14° slopes, and Gaussian bumps.
    #[must_use]
    pub fn jump_serialleg_rough() -> Self {
        let mut cfg = Self::jump_serialleg();
        cfg.task_id = crate::registry::TASK_JUMP_SERIALLEG_ROUGH.into();
        cfg.terrain = TerrainCfg::serialleg_rough();
        cfg.curriculum = CurriculumManagerCfg::rough_locomotion();
        cfg.metrics.upsert(crate::MetricTermCfg {
            name: "jump".into(),
            kind: crate::MetricKind::JumpStats,
        });
        cfg.rewards.upsert(RewardTermCfg {
            name: "action_smoothness".into(),
            weight: -0.12,
            term: RewardTerm::ActionSmoothness,
        });
        if let Some(critic) = cfg
            .observations
            .groups
            .iter_mut()
            .find(|g| g.name == "critic")
        {
            critic.terms.push(ObsTermCfg {
                name: "height_scan".into(),
                term: ObsTerm::HeightScan {
                    size: [1.0, 0.6],
                    resolution: 0.2,
                    offset: 0.22,
                },
                noise: 0.0,
                scale: 1.0,
                clip: None,
            });
        }
        cfg
    }

    /// Command-free upright stand-up & balance recovery task for SE3 SerialLeg
    /// (`Nabla-StandUp-SerialLeg-v0`), authored via the fluent [`crate::EnvCfgBuilder`]
    /// using [`TaskFamily::ManagerBased`] and [`CommandTerm::Null`].
    #[must_use]
    pub fn standup_serialleg() -> Self {
        use crate::builder::{
            EventManagerBuilder, ObsGroupBuilder, RewardManagerBuilder, TerminationManagerBuilder,
        };
        let sim = SimCfg {
            control_dt: 0.02,
            episode_max_steps: 250,
        };
        let policy_group = ObsGroupBuilder::new("policy")
            .history_len(1)
            .corruption(true)
            .noisy_term("projected_gravity", ObsTerm::ProjectedGravity, 0.05)
            .noisy_term("base_ang_vel", ObsTerm::BaseAngVel { scale: 0.5 }, 0.10)
            .noisy_term(
                "actuated_leg_pos",
                ObsTerm::JointPosRel {
                    mask: JointMask::ActuatedPositionOnly,
                },
                0.01,
            )
            .term(
                "wheel_pos_sincos",
                ObsTerm::JointPosSinCos {
                    mask: JointMask::VelocityOnly,
                },
            )
            .noisy_term(
                "actuated_joint_vel",
                ObsTerm::JointVel {
                    scale: 0.2,
                    mask: JointMask::ActuatedAll,
                },
                0.10,
            )
            .term("last_action", ObsTerm::LastAction)
            .build();
        let critic_group = ObsGroupBuilder::new("critic")
            .history_len(1)
            .corruption(false)
            .term("projected_gravity", ObsTerm::ProjectedGravity)
            .term("base_ang_vel", ObsTerm::BaseAngVel { scale: 0.5 })
            .term(
                "all_joint_pos",
                ObsTerm::JointPosRel {
                    mask: JointMask::All,
                },
            )
            .term(
                "wheel_pos_sincos",
                ObsTerm::JointPosSinCos {
                    mask: JointMask::VelocityOnly,
                },
            )
            .term(
                "all_joint_vel",
                ObsTerm::JointVel {
                    scale: 0.2,
                    mask: JointMask::All,
                },
            )
            .term("last_action", ObsTerm::LastAction)
            .term("base_lin_vel", ObsTerm::BaseLinVel { scale: 1.0 })
            .term("root_height", ObsTerm::RootHeight)
            .term("domain_context", ObsTerm::DomainContext)
            .build();

        Self::builder(
            crate::registry::TASK_STANDUP_SERIALLEG,
            TaskFamily::ManagerBased,
        )
        .sim(sim)
        .terrain(TerrainCfg::Plane)
        .actions(ActionManagerCfg::model_default())
        .sensors(SensorManagerCfg::standard_locomotion())
        .command("null", CommandTerm::Null)
        .obs_corruption(true)
        .obs_group(policy_group)
        .obs_group(critic_group)
        .events(
            EventManagerBuilder::standard_mimic()
                .on_reset(
                    "reset_pose",
                    EventTerm::ResetPoseNoise {
                        pos: [0.05, 0.05, 0.02],
                        rot_axis: [0.45, 0.45, 0.40],
                        joints: 0.0,
                    },
                )
                .on_interval(
                    "push_robot",
                    0.01,
                    EventTerm::PushRobot {
                        lin_vel: [0.35, 0.35, 0.05],
                        ang_vel: [0.35, 0.35, 0.35],
                        gate: PushGate::Always,
                    },
                )
                .build(),
        )
        .rewards(
            RewardManagerBuilder::new()
                .term(
                    "base_height",
                    2.5,
                    RewardTerm::BaseHeightTarget {
                        target: 0.0,
                        std: 0.08,
                    },
                )
                .term("flat_orientation", -4.0, RewardTerm::FlatOrientation)
                .term("lin_vel_z", -0.5, RewardTerm::LinVelZPenalty)
                .term("ang_vel_xy", -0.1, RewardTerm::AngVelXYPenalty)
                .term(
                    "joint_posture",
                    -0.4,
                    RewardTerm::JointPosDefaultPenalty {
                        mask: JointMask::ActuatedPositionOnly,
                    },
                )
                .term("action_smoothness", -0.08, RewardTerm::ActionSmoothness)
                .term("action_l2", -0.02, RewardTerm::ActionL2)
                .term("torque_l2", -1e-4, RewardTerm::TorqueL2)
                .term("joint_acc_l2", -2e-4, RewardTerm::JointAccL2)
                .term("joint_limit", -2.0, RewardTerm::JointLimit)
                .term("alive", 1.0, RewardTerm::AliveBonus)
                .build(),
        )
        .terminations(
            TerminationManagerBuilder::new()
                .failure(
                    "base_height_below",
                    TerminationTerm::BaseHeightBelow {
                        min_height_ratio: 0.30,
                    },
                )
                .failure(
                    "base_tilt",
                    TerminationTerm::BaseTiltExceeds { max_cos_drop: 0.92 },
                )
                .failure("non_finite", TerminationTerm::NonFiniteState)
                .timeout(
                    "time_out",
                    TerminationTerm::MaxEpisodeSteps {
                        max_steps: sim.episode_max_steps,
                    },
                )
                .build(),
        )
        .metrics(MetricsManagerCfg::standard_locomotion())
        .build_unchecked()
    }

    /// Isaac Lab / `mjlab` sim-to-real RMA locomotion showcase for SE3 SerialLeg
    /// (`Nabla-Locomotion-SerialLeg-Rma-v0`): blind 5-frame stacked proprioception (`history_len = 5`),
    /// 1-step actuator delay, 6-dim physics DR + curriculum ramp, asymmetric `HeightScan` critic,
    /// and standard contact/energy MDP terms (`FeetAirTime`, `TorqueL2`, `ActionL2`, `JointAccL2`,
    /// `IllegalContact`).
    #[must_use]
    pub fn locomotion_serialleg_rma() -> Self {
        let mut cfg = Self::velocity_serialleg_rough()
            .into_builder()
            .task_id(crate::registry::TASK_LOCOMOTION_SERIALLEG_RMA)
            .action_delay(crate::ActionDelayCfg::fixed(1))
            .event(EventTermCfg {
                name: "randomize_physics".into(),
                mode: EventMode::Reset,
                term: EventTerm::RandomizePhysics {
                    mass_scale: [0.85, 1.15],
                    kp_scale: [0.85, 1.15],
                    kv_scale: [0.85, 1.15],
                    motor_strength_scale: [0.85, 1.15],
                    joint_friction_scale: [0.5, 1.5],
                    restitution_range: [0.0, 0.05],
                },
            })
            .reward(
                "feet_air_time",
                0.25,
                RewardTerm::FeetAirTime { threshold: 0.15 },
            )
            .reward("action_l2", -0.01, RewardTerm::ActionL2)
            .reward("torque_l2", -1e-4, RewardTerm::TorqueL2)
            .reward("joint_acc_l2", -1e-4, RewardTerm::JointAccL2)
            .termination(
                "illegal_contact",
                TerminationKind::Failure,
                TerminationTerm::IllegalContact {
                    force_threshold: 2500.0,
                },
            )
            .build_unchecked();
        if let Some(policy) = cfg
            .observations
            .groups
            .iter_mut()
            .find(|g| g.name == "policy")
        {
            policy.history_len = 5;
        }
        cfg
    }

    /// Transform a training env config into a clean evaluation / playback config (`play = true`),
    /// stripping interval push events and observation noise (matching Isaac Lab / `mjlab`).
    #[must_use]
    pub fn into_play(mut self) -> Self {
        self.observations.enable_corruption = false;
        for group in &mut self.observations.groups {
            group.enable_corruption = false;
        }
        self.events.strip_interval_events();
        self
    }

    /// True when either rewards or terminations require computing upper-body floor clearance.
    #[must_use]
    pub fn uses_torso_clearance(&self) -> bool {
        self.rewards.uses_torso_clearance() || self.terminations.uses_torso_clearance()
    }

    /// Validate all manager configurations at the boundary.
    pub fn validate(&self) -> Result<()> {
        if self.task_id.trim().is_empty() {
            return Err(Error::InvalidConfig {
                field: "task_id",
                reason: "task_id must be non-empty".into(),
            });
        }
        self.sim.validate()?;
        self.terrain.validate()?;
        self.actions.validate()?;
        self.sensors.validate()?;
        self.commands.validate()?;
        self.observations.validate()?;
        self.events.validate()?;
        self.rewards.validate()?;
        self.terminations.validate()?;
        self.curriculum.validate()?;
        self.metrics.validate()?;
        match self.family {
            TaskFamily::VelocityLocomotion => {
                if self.commands.velocity_2d().is_none() {
                    return Err(Error::InvalidConfig {
                        field: "commands",
                        reason: "VelocityLocomotion requires a Velocity2D command term".into(),
                    });
                }
                if self.observations.group("policy").is_none()
                    || self.observations.group("critic").is_none()
                {
                    return Err(Error::InvalidConfig {
                        field: "observations.groups",
                        reason:
                            "VelocityLocomotion requires `policy` and `critic` observation groups"
                                .into(),
                    });
                }
            }
            TaskFamily::ManagerBased => {
                if self.observations.group("policy").is_none()
                    || self.observations.group("critic").is_none()
                {
                    return Err(Error::InvalidConfig {
                        field: "observations.groups",
                        reason: "ManagerBased requires `policy` and `critic` observation groups"
                            .into(),
                    });
                }
            }
            TaskFamily::MotionTracking => {}
        }
        Ok(())
    }
}
