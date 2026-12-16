//! Declarative, Isaac Lab-inspired manager-based RL environment configuration.
//!
//! Each task composes modular manager configurations ([`EventManagerCfg`],
//! [`RewardManagerCfg`], [`TerminationManagerCfg`], [`ObservationManagerCfg`],
//! [`CommandManagerCfg`]) on top of [`SimCfg`]. Observation, command, reward, and
//! termination terms use an open `func + params` plugin schema validated against
//! [`crate::managers::term_registry::TermRegistry`] so downstream task plugins
//! can register domain-specific MDP terms without modifying `surprise-lab`.

use crate::envs::mdp;
use crate::envs::mdp::commands::{JumpCommandParams, VelocityCommandParams};
use crate::error::{Error, Result};
use crate::managers::action_cfg::{ActionManagerCfg, ActionTerm};
use crate::managers::curriculum_cfg::{CurriculumManagerCfg, CurriculumTerm};
use crate::managers::metrics_cfg::{MetricKind, MetricTermCfg, MetricsManagerCfg};
use crate::managers::term_registry;
use crate::scene::{InteractiveSceneCfg, SceneEntityCfg};
use crate::sensors::{ContactBodyFilter, SensorKind, SensorManagerCfg};
use crate::terrains::TerrainCfg;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// Joint subset selector for composable observation, action, and reward MDP terms.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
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
    /// Explicit scene entity and joint-name glob/regex subset ([`SceneEntityCfg`]).
    Entity(SceneEntityCfg),
}

fn default_one() -> f32 {
    1.0
}

/// Declarative observation term entry (`func + params`) with optional uniform noise,
/// post-processing scale, and clamping.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ObsTermCfg {
    pub name: String,
    pub func: String,
    #[serde(default)]
    pub params: serde_json::Value,
    #[serde(default)]
    pub noise: f32,
    #[serde(default = "default_one")]
    pub scale: f32,
    #[serde(default)]
    pub clip: Option<(f32, f32)>,
}

impl ObsTermCfg {
    /// Constructs an observation term with unit scale, no clipping, and zero noise.
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        func: impl Into<String>,
        params: serde_json::Value,
    ) -> Self {
        Self {
            name: name.into(),
            func: func.into(),
            params,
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
        self.clip = Some((lo, hi));
        self
    }
}

/// Named observation group (e.g., `"policy"`, `"critic"`, `"history"`, `"goal"`)
/// with optional frame stacking.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ObsGroupCfg {
    pub name: String,
    pub history_len: usize,
    pub enable_corruption: bool,
    pub terms: Vec<ObsTermCfg>,
}

impl ObsGroupCfg {
    /// Validates group metadata and all constituent observation terms via [`term_registry`].
    pub fn validate(&self) -> Result<()> {
        if self.name.trim().is_empty() {
            return Err(Error::InvalidConfig {
                field: "observations.groups.name",
                reason: "observation group name must be non-empty".into(),
            });
        }
        if self.history_len == 0 {
            return Err(Error::InvalidConfig {
                field: "observations.groups.history_len",
                reason: format!("history_len must be >= 1 for `{}`", self.name),
            });
        }
        if self.terms.is_empty() {
            return Err(Error::InvalidConfig {
                field: "observations.groups.terms",
                reason: format!("group `{}` must contain at least one ObsTermCfg", self.name),
            });
        }
        let mut seen_terms = BTreeSet::new();
        for term in &self.terms {
            if term.name.trim().is_empty() {
                return Err(Error::InvalidConfig {
                    field: "observations.groups.terms.name",
                    reason: format!("observation term name must be non-empty in `{}`", self.name),
                });
            }
            if !seen_terms.insert(term.name.as_str()) {
                return Err(Error::DuplicateName {
                    kind: "observation term",
                    name: term.name.clone(),
                });
            }
            if term.func.trim().is_empty() {
                return Err(Error::InvalidConfig {
                    field: "observations.groups.terms.func",
                    reason: format!(
                        "observation term `{}` in `{}` must specify a non-empty func",
                        term.name, self.name
                    ),
                });
            }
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
            if let Some((lo, hi)) = term.clip
                && (!lo.is_finite() || !hi.is_finite() || lo >= hi)
            {
                return Err(Error::InvalidConfig {
                    field: "observations.groups.terms.clip",
                    reason: format!("invalid clip [{lo}, {hi}] for `{}`", term.name),
                });
            }
            term_registry::validate_obs_term(&term.func, &term.params)?;
        }
        Ok(())
    }
}

/// Declarative command term entry inside [`CommandManagerCfg`] (`func + params`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CommandTermCfg {
    pub name: String,
    pub func: String,
    #[serde(default)]
    pub params: serde_json::Value,
}

impl CommandTermCfg {
    /// Constructs a declarative command term configuration.
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        func: impl Into<String>,
        params: serde_json::Value,
    ) -> Self {
        Self {
            name: name.into(),
            func: func.into(),
            params,
        }
    }
}

/// Command manager configuration (`CommandManagerCfg`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CommandManagerCfg {
    #[serde(default)]
    pub terms: Vec<CommandTermCfg>,
}

impl CommandManagerCfg {
    /// Insert or replace a command term by `entry.name`.
    pub fn upsert(&mut self, entry: CommandTermCfg) {
        if let Some(slot) = self.terms.iter_mut().find(|t| t.name == entry.name) {
            *slot = entry;
        } else {
            self.terms.push(entry);
        }
    }

    /// Removes a command term by `name`, returning whether one existed.
    pub fn remove(&mut self, name: &str) -> bool {
        let before = self.terms.len();
        self.terms.retain(|t| t.name != name);
        self.terms.len() != before
    }

    /// Looks up a command term by `name`.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&CommandTermCfg> {
        self.terms.iter().find(|t| t.name == name)
    }

    /// Returns `true` if any command term is registered with function ID `func`.
    #[must_use]
    pub fn has_func(&self, func: &str) -> bool {
        self.terms.iter().any(|t| t.func == func)
    }

    /// Validates all command terms via [`term_registry::validate_command_term`].
    pub fn validate(&self) -> Result<()> {
        let mut seen = BTreeSet::new();
        for entry in &self.terms {
            if entry.name.trim().is_empty() {
                return Err(Error::InvalidConfig {
                    field: "commands.name",
                    reason: "command term name must be non-empty".into(),
                });
            }
            if !seen.insert(entry.name.as_str()) {
                return Err(Error::DuplicateName {
                    kind: "command term",
                    name: entry.name.clone(),
                });
            }
            if entry.func.trim().is_empty() {
                return Err(Error::InvalidConfig {
                    field: "commands.func",
                    reason: format!(
                        "command term `{}` must specify a non-empty func",
                        entry.name
                    ),
                });
            }
            term_registry::validate_command_term(&entry.func, &entry.params)?;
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
    /// Optional evaluation rollout horizon in control steps (`None` defaults to `min(episode_max_steps, 250)`).
    #[serde(default)]
    pub eval_horizon: Option<usize>,
}

impl Default for SimCfg {
    fn default() -> Self {
        Self {
            control_dt: 0.02,
            episode_max_steps: 500,
            eval_horizon: None,
        }
    }
}

impl SimCfg {
    /// Effective evaluation rollout horizon in control steps (at least `1`).
    #[must_use]
    pub fn resolved_eval_horizon(&self) -> usize {
        self.eval_horizon
            .unwrap_or_else(|| {
                usize::try_from(self.episode_max_steps)
                    .unwrap_or(usize::MAX)
                    .min(250)
            })
            .max(1)
    }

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
        if matches!(self.eval_horizon, Some(0)) {
            return Err(Error::InvalidConfig {
                field: "sim.eval_horizon",
                reason: "must be >= 1 when specified".into(),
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
    /// Composable observation groups assembled by `ObsManager`.
    #[serde(default)]
    pub groups: Vec<ObsGroupCfg>,
    /// Whether observation noise is enabled (automatically `false` in `play` mode).
    pub enable_corruption: bool,
}

impl Default for ObservationManagerCfg {
    fn default() -> Self {
        Self {
            groups: Vec::new(),
            enable_corruption: true,
        }
    }
}

impl ObservationManagerCfg {
    /// Looks up a configured observation group by `name`.
    #[must_use]
    pub fn group(&self, name: &str) -> Option<&ObsGroupCfg> {
        self.groups.iter().find(|g| g.name == name)
    }

    /// Looks up a mutable configured observation group by `name`.
    #[must_use]
    pub fn group_mut(&mut self, name: &str) -> Option<&mut ObsGroupCfg> {
        self.groups.iter_mut().find(|g| g.name == name)
    }

    /// Validates all observation groups and rejects duplicate group names.
    pub fn validate(&self) -> Result<()> {
        let mut seen_groups = BTreeSet::new();
        for group in &self.groups {
            group.validate()?;
            if !seen_groups.insert(group.name.as_str()) {
                return Err(Error::DuplicateName {
                    kind: "observation group",
                    name: group.name.clone(),
                });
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
    /// Additive 6-DoF root velocity impulse (`push_by_setting_velocity`).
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
    /// When `true`, this `EventMode::Reset` term stays active during evaluation / playback
    /// (`Mode::Eval` / `play = true`), e.g. StandUp initial tilted/fallen reset pose distribution.
    #[serde(default)]
    pub preserve_on_play: bool,
}

impl EventTermCfg {
    /// Construct an event term with `preserve_on_play = false`.
    #[must_use]
    pub fn new(name: impl Into<String>, mode: EventMode, term: EventTerm) -> Self {
        Self {
            name: name.into(),
            mode,
            term,
            preserve_on_play: false,
        }
    }

    /// Sets whether this reset event is preserved during evaluation / playback (`play = true`).
    #[must_use]
    pub const fn with_preserve_on_play(mut self, preserve: bool) -> Self {
        self.preserve_on_play = preserve;
        self
    }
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

/// Resolved startup-time randomization parameters extracted from `EventMode::Startup` terms.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StartupRandomizationParams {
    pub friction: Option<(f32, f32)>,
    pub com: Option<[f32; 3]>,
    pub encoder_bias: Option<f32>,
    pub physics: Option<PhysicsRandomizationParams>,
}

impl StartupRandomizationParams {
    /// True when at least one startup-time domain randomization field is configured.
    #[must_use]
    pub fn is_active(&self) -> bool {
        self.friction.is_some()
            || self.com.is_some()
            || self.encoder_bias.is_some()
            || self.physics.is_some_and(|p| p.is_active())
    }

    /// Scales startup randomization ranges by `dr_scale` clamped to `[0.0, 1.0]`,
    /// lerping friction toward nominal `0.75`.
    #[must_use]
    pub fn scaled(&self, dr_scale: f32) -> Self {
        let s = dr_scale.clamp(0.0, 1.0);
        Self {
            friction: self
                .friction
                .map(|(min, max)| (0.75 + (min - 0.75) * s, 0.75 + (max - 0.75) * s)),
            com: self.com.map(|[x, y, z]| [x * s, y * s, z * s]),
            encoder_bias: self.encoder_bias.map(|b| b * s),
            physics: self.physics,
        }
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

impl ResetRandomizationParams {
    /// True when any reset-time domain randomization amplitude is non-trivial.
    #[must_use]
    pub fn is_active(&self) -> bool {
        self.pos.iter().any(|&v| v.abs() > 1e-6)
            || self.rot_axis.iter().any(|&v| v.abs() > 1e-6)
            || self.joints.abs() > 1e-6
            || self.lin_vel.iter().any(|&v| v.abs() > 1e-6)
            || self.ang_vel.iter().any(|&v| v.abs() > 1e-6)
            || (self.friction.1 - self.friction.0).abs() > 1e-6
            || (self.friction.0 - 0.75).abs() > 1e-6
            || self.com.iter().any(|&v| v.abs() > 1e-6)
            || self.encoder_bias.abs() > 1e-6
            || self.physics.is_active()
    }

    /// Scales all reset-time DR amplitudes by `dr_scale` clamped to `[0.0, 1.0]`,
    /// lerping friction bounds toward nominal `0.75`.
    #[must_use]
    pub fn scaled(&self, dr_scale: f32) -> Self {
        let s = dr_scale.clamp(0.0, 1.0);
        let (f_min, f_max) = self.friction;
        Self {
            pos: [self.pos[0] * s, self.pos[1] * s, self.pos[2] * s],
            rot_axis: [
                self.rot_axis[0] * s,
                self.rot_axis[1] * s,
                self.rot_axis[2] * s,
            ],
            joints: self.joints * s,
            lin_vel: [
                self.lin_vel[0] * s,
                self.lin_vel[1] * s,
                self.lin_vel[2] * s,
            ],
            ang_vel: [
                self.ang_vel[0] * s,
                self.ang_vel[1] * s,
                self.ang_vel[2] * s,
            ],
            friction: (0.75 + (f_min - 0.75) * s, 0.75 + (f_max - 0.75) * s),
            com: [self.com[0] * s, self.com[1] * s, self.com[2] * s],
            encoder_bias: self.encoder_bias * s,
            physics: self.physics,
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
    /// Standard reset & domain randomization events (no interval push).
    #[must_use]
    pub fn standard_reset_dr() -> Self {
        Self {
            terms: vec![
                EventTermCfg::new(
                    "reset_pose",
                    EventMode::Reset,
                    EventTerm::ResetPoseNoise {
                        pos: [0.05, 0.05, 0.01],
                        rot_axis: [0.1, 0.1, 0.2],
                        joints: 0.1,
                    },
                ),
                EventTermCfg::new(
                    "reset_velocity",
                    EventMode::Reset,
                    EventTerm::ResetVelocityNoise {
                        linear: [0.5, 0.5, 0.2],
                        angular: [0.52, 0.52, 0.78],
                    },
                ),
                EventTermCfg::new(
                    "foot_friction",
                    EventMode::Reset,
                    EventTerm::RandomizeFriction { min: 0.3, max: 1.2 },
                ),
                EventTermCfg::new(
                    "base_com",
                    EventMode::Reset,
                    EventTerm::RandomizeComOffset {
                        range: [0.025, 0.05, 0.05],
                    },
                ),
                EventTermCfg::new(
                    "encoder_bias",
                    EventMode::Reset,
                    EventTerm::RandomizeEncoderBias { range: 0.01 },
                ),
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

    /// Resolve startup-time DR parameters from `EventMode::Startup` terms only.
    #[must_use]
    pub fn startup_params(&self) -> StartupRandomizationParams {
        let mut p = StartupRandomizationParams::default();
        for entry in &self.terms {
            if !matches!(entry.mode, EventMode::Startup) {
                continue;
            }
            match entry.term {
                EventTerm::RandomizeFriction { min, max } => {
                    p.friction = Some((min, max));
                }
                EventTerm::RandomizeComOffset { range } => {
                    p.com = Some(range);
                }
                EventTerm::RandomizeEncoderBias { range } => {
                    p.encoder_bias = Some(range);
                }
                EventTerm::RandomizePhysics { .. } => {
                    p.physics = physics_from_event_term(entry.term);
                }
                EventTerm::ResetPoseNoise { .. }
                | EventTerm::ResetVelocityNoise { .. }
                | EventTerm::PushRobot { .. } => {}
            }
        }
        p
    }

    fn collect_reset_params(&self, only_preserved: bool) -> Option<ResetRandomizationParams> {
        let mut p = ResetRandomizationParams::default();
        let mut any = false;
        for entry in &self.terms {
            if !matches!(entry.mode, EventMode::Reset)
                || (only_preserved && !entry.preserve_on_play)
            {
                continue;
            }
            any = true;
            apply_reset_term(&mut p, entry.term);
        }
        any.then_some(p)
    }

    /// Resolve reset-time DR parameters from `EventMode::Reset` terms only.
    #[must_use]
    pub fn reset_params(&self) -> ResetRandomizationParams {
        self.collect_reset_params(false).unwrap_or_default()
    }

    /// Resolve reset-time parameters preserved during evaluation / playback (`EventMode::Reset`
    /// entries with `preserve_on_play == true`), returning `None` if no such entries exist.
    #[must_use]
    pub fn eval_reset_params(&self) -> Option<ResetRandomizationParams> {
        self.collect_reset_params(true)
    }

    /// True if any Startup, Reset, or Interval domain randomization term is present and active.
    #[must_use]
    pub fn has_any_domain_randomization(&self) -> bool {
        self.startup_params().is_active()
            || self.reset_params().is_active()
            || self.terms.iter().any(|entry| {
                matches!(
                    (entry.mode, entry.term),
                    (EventMode::Interval { .. }, EventTerm::PushRobot { .. })
                )
            })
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
        let mut seen = BTreeSet::new();
        let mut startup_channels = BTreeSet::new();
        let mut reset_channels = BTreeSet::new();
        for entry in &self.terms {
            if entry.name.trim().is_empty() {
                return Err(Error::InvalidConfig {
                    field: "events.name",
                    reason: "event name must be non-empty".into(),
                });
            }
            if !seen.insert(entry.name.as_str()) {
                return Err(Error::DuplicateName {
                    kind: "event term",
                    name: entry.name.clone(),
                });
            }
            let mode_label = match entry.mode {
                EventMode::Startup => "startup",
                EventMode::Reset => "reset",
                EventMode::Interval { prob_per_step } => {
                    if !prob_per_step.is_finite() || prob_per_step <= 0.0 || prob_per_step > 1.0 {
                        return Err(Error::InvalidConfig {
                            field: "events.mode.prob_per_step",
                            reason: format!("expected value in (0, 1], got {prob_per_step}"),
                        });
                    }
                    "interval"
                }
            };
            match (entry.mode, entry.term) {
                (EventMode::Startup | EventMode::Reset, EventTerm::PushRobot { .. }) => {
                    return Err(Error::UnsupportedEventMode {
                        name: entry.name.clone(),
                        mode: mode_label,
                        term: "push_robot",
                    });
                }
                (
                    EventMode::Startup | EventMode::Interval { .. },
                    EventTerm::ResetPoseNoise { .. },
                ) => {
                    return Err(Error::UnsupportedEventMode {
                        name: entry.name.clone(),
                        mode: mode_label,
                        term: "reset_pose_noise",
                    });
                }
                (
                    EventMode::Startup | EventMode::Interval { .. },
                    EventTerm::ResetVelocityNoise { .. },
                ) => {
                    return Err(Error::UnsupportedEventMode {
                        name: entry.name.clone(),
                        mode: mode_label,
                        term: "reset_velocity_noise",
                    });
                }
                (EventMode::Interval { .. }, EventTerm::RandomizeFriction { .. }) => {
                    return Err(Error::UnsupportedEventMode {
                        name: entry.name.clone(),
                        mode: mode_label,
                        term: "randomize_friction",
                    });
                }
                (EventMode::Interval { .. }, EventTerm::RandomizeComOffset { .. }) => {
                    return Err(Error::UnsupportedEventMode {
                        name: entry.name.clone(),
                        mode: mode_label,
                        term: "randomize_com_offset",
                    });
                }
                (EventMode::Interval { .. }, EventTerm::RandomizeEncoderBias { .. }) => {
                    return Err(Error::UnsupportedEventMode {
                        name: entry.name.clone(),
                        mode: mode_label,
                        term: "randomize_encoder_bias",
                    });
                }
                (EventMode::Interval { .. }, EventTerm::RandomizePhysics { .. }) => {
                    return Err(Error::UnsupportedEventMode {
                        name: entry.name.clone(),
                        mode: mode_label,
                        term: "randomize_physics",
                    });
                }
                (EventMode::Reset, EventTerm::ResetPoseNoise { .. })
                | (EventMode::Reset, EventTerm::ResetVelocityNoise { .. })
                | (EventMode::Startup | EventMode::Reset, EventTerm::RandomizeFriction { .. })
                | (EventMode::Startup | EventMode::Reset, EventTerm::RandomizeComOffset { .. })
                | (EventMode::Startup | EventMode::Reset, EventTerm::RandomizeEncoderBias { .. })
                | (EventMode::Startup | EventMode::Reset, EventTerm::RandomizePhysics { .. })
                | (EventMode::Interval { .. }, EventTerm::PushRobot { .. }) => {}
            }
            if entry.preserve_on_play {
                if !matches!(entry.mode, EventMode::Reset) {
                    return Err(Error::InvalidConfig {
                        field: "events.preserve_on_play",
                        reason: format!(
                            "event `{}` sets preserve_on_play=true, which is only supported for EventMode::Reset (got `{mode_label}`)",
                            entry.name
                        ),
                    });
                }
                if matches!(entry.term, EventTerm::RandomizePhysics { .. }) {
                    return Err(Error::InvalidConfig {
                        field: "events.preserve_on_play",
                        reason: format!(
                            "event `{}` sets preserve_on_play=true on RandomizePhysics, which is not supported during play",
                            entry.name
                        ),
                    });
                }
            }
            if let Some(channel) = dr_channel_of(entry.term) {
                match entry.mode {
                    EventMode::Startup => {
                        startup_channels.insert(channel);
                    }
                    EventMode::Reset => {
                        reset_channels.insert(channel);
                    }
                    EventMode::Interval { .. } => {}
                }
                if startup_channels.contains(&channel) && reset_channels.contains(&channel) {
                    return Err(Error::InvalidConfig {
                        field: "events.mode",
                        reason: format!(
                            "conflicting Startup and Reset event terms both target `{}` (Startup would shadow Reset)",
                            channel.label()
                        ),
                    });
                }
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

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum DrChannel {
    Friction,
    ComOffset,
    EncoderBias,
    Physics,
}

impl DrChannel {
    const fn label(self) -> &'static str {
        match self {
            Self::Friction => "randomize_friction",
            Self::ComOffset => "randomize_com_offset",
            Self::EncoderBias => "randomize_encoder_bias",
            Self::Physics => "randomize_physics",
        }
    }
}

const fn dr_channel_of(term: EventTerm) -> Option<DrChannel> {
    match term {
        EventTerm::RandomizeFriction { .. } => Some(DrChannel::Friction),
        EventTerm::RandomizeComOffset { .. } => Some(DrChannel::ComOffset),
        EventTerm::RandomizeEncoderBias { .. } => Some(DrChannel::EncoderBias),
        EventTerm::RandomizePhysics { .. } => Some(DrChannel::Physics),
        EventTerm::ResetPoseNoise { .. }
        | EventTerm::ResetVelocityNoise { .. }
        | EventTerm::PushRobot { .. } => None,
    }
}

fn physics_from_event_term(term: EventTerm) -> Option<PhysicsRandomizationParams> {
    match term {
        EventTerm::RandomizePhysics {
            mass_scale,
            kp_scale,
            kv_scale,
            motor_strength_scale,
            joint_friction_scale,
            restitution_range,
        } => Some(PhysicsRandomizationParams {
            mass_scale,
            kp_scale,
            kv_scale,
            motor_strength_scale,
            joint_friction_scale,
            restitution_range,
        }),
        EventTerm::ResetPoseNoise { .. }
        | EventTerm::ResetVelocityNoise { .. }
        | EventTerm::RandomizeFriction { .. }
        | EventTerm::RandomizeComOffset { .. }
        | EventTerm::RandomizeEncoderBias { .. }
        | EventTerm::PushRobot { .. } => None,
    }
}

fn apply_reset_term(p: &mut ResetRandomizationParams, term: EventTerm) {
    match term {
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
        EventTerm::RandomizePhysics { .. } => {
            if let Some(physics) = physics_from_event_term(term) {
                p.physics = physics;
            }
        }
        EventTerm::PushRobot { .. } => {}
    }
}

/// Declarative weighted reward term entry inside [`RewardManagerCfg`] (`func + params`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RewardTermCfg {
    pub name: String,
    pub weight: f64,
    pub func: String,
    #[serde(default)]
    pub params: serde_json::Value,
}

impl RewardTermCfg {
    /// Constructs a declarative reward term configuration.
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        weight: f64,
        func: impl Into<String>,
        params: serde_json::Value,
    ) -> Self {
        Self {
            name: name.into(),
            weight,
            func: func.into(),
            params,
        }
    }
}

/// Reward manager configuration (`RewardManagerCfg`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RewardManagerCfg {
    #[serde(default)]
    pub terms: Vec<RewardTermCfg>,
}

impl RewardManagerCfg {
    /// Insert or replace a reward term by `cfg.name`.
    pub fn upsert(&mut self, cfg: RewardTermCfg) {
        if let Some(slot) = self.terms.iter_mut().find(|t| t.name == cfg.name) {
            *slot = cfg;
        } else {
            self.terms.push(cfg);
        }
    }

    /// Remove a reward term by `name`, returning whether one existed.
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
            .any(|t| t.func == mdp::rewards::FUNC_TORSO_CLEARANCE_PENALTY)
    }

    /// Validates all reward terms via [`term_registry::validate_reward_term`].
    pub fn validate(&self) -> Result<()> {
        let mut seen = BTreeSet::new();
        for entry in &self.terms {
            if entry.name.trim().is_empty() {
                return Err(Error::InvalidConfig {
                    field: "rewards.name",
                    reason: "reward term name must be non-empty".into(),
                });
            }
            if !seen.insert(entry.name.as_str()) {
                return Err(Error::DuplicateName {
                    kind: "reward term",
                    name: entry.name.clone(),
                });
            }
            if !entry.weight.is_finite() {
                return Err(Error::InvalidConfig {
                    field: "rewards.weight",
                    reason: format!("non-finite weight for `{}`", entry.name),
                });
            }
            if entry.func.trim().is_empty() {
                return Err(Error::InvalidConfig {
                    field: "rewards.func",
                    reason: format!("reward term `{}` must specify a non-empty func", entry.name),
                });
            }
            term_registry::validate_reward_term(&entry.func, &entry.params)?;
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

/// Declarative termination term entry inside [`TerminationManagerCfg`] (`func + params`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TerminationTermCfg {
    pub name: String,
    pub kind: TerminationKind,
    pub func: String,
    #[serde(default)]
    pub params: serde_json::Value,
}

impl TerminationTermCfg {
    /// Constructs a declarative termination term configuration.
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        kind: TerminationKind,
        func: impl Into<String>,
        params: serde_json::Value,
    ) -> Self {
        Self {
            name: name.into(),
            kind,
            func: func.into(),
            params,
        }
    }
}

/// Termination manager configuration (`TerminationManagerCfg`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TerminationManagerCfg {
    #[serde(default)]
    pub terms: Vec<TerminationTermCfg>,
}

impl TerminationManagerCfg {
    /// Insert or replace a termination term by `cfg.name`.
    pub fn upsert(&mut self, cfg: TerminationTermCfg) {
        if let Some(slot) = self.terms.iter_mut().find(|t| t.name == cfg.name) {
            *slot = cfg;
        } else {
            self.terms.push(cfg);
        }
    }

    /// Remove a termination term by `name`, returning whether one existed.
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
            .any(|t| t.func == mdp::terminations::FUNC_TORSO_CLEARANCE)
    }

    /// Returns the explicit `max_steps` configured on any `"lab::time_out"` term, if present.
    #[must_use]
    pub fn max_episode_steps(&self) -> Option<u32> {
        self.terms.iter().find_map(|t| {
            if t.func == mdp::terminations::FUNC_TIME_OUT {
                t.params
                    .get("max_steps")
                    .and_then(serde_json::Value::as_u64)
                    .and_then(|v| u32::try_from(v).ok())
            } else {
                None
            }
        })
    }

    /// Validates all termination terms via [`term_registry::validate_termination_term`].
    pub fn validate(&self) -> Result<()> {
        let mut seen = BTreeSet::new();
        for entry in &self.terms {
            if entry.name.trim().is_empty() {
                return Err(Error::InvalidConfig {
                    field: "terminations.name",
                    reason: "termination term name must be non-empty".into(),
                });
            }
            if !seen.insert(entry.name.as_str()) {
                return Err(Error::DuplicateName {
                    kind: "termination term",
                    name: entry.name.clone(),
                });
            }
            if entry.func.trim().is_empty() {
                return Err(Error::InvalidConfig {
                    field: "terminations.func",
                    reason: format!(
                        "termination term `{}` must specify a non-empty func",
                        entry.name
                    ),
                });
            }
            term_registry::validate_termination_term(&entry.func, &entry.params)?;
        }
        Ok(())
    }
}

/// Complete Isaac Lab / `mjlab`-style manager-based RL environment configuration (`ManagerBasedRlEnvCfg`).
///
/// Authored in Rust code via built-in presets or [`crate::envs::builder::EnvCfgBuilder`] and
/// serializable via `serde` for checkpoint metadata and reproducible experiment snapshots.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ManagerBasedRlEnvCfg {
    pub task_id: String,
    pub sim: SimCfg,
    #[serde(default)]
    pub scene: InteractiveSceneCfg,
    pub terrain: TerrainCfg,
    pub actions: ActionManagerCfg,
    pub sensors: SensorManagerCfg,
    pub observations: ObservationManagerCfg,
    pub commands: CommandManagerCfg,
    pub events: EventManagerCfg,
    pub rewards: RewardManagerCfg,
    pub terminations: TerminationManagerCfg,
    pub curriculum: CurriculumManagerCfg,
    pub metrics: MetricsManagerCfg,
}

impl ManagerBasedRlEnvCfg {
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
        for t in &mut critic_terms {
            t.noise = 0.0;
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
            commands: CommandManagerCfg {
                terms: vec![mdp::commands::velocity_2d(
                    "base_velocity",
                    VelocityCommandParams {
                        lin_vel_x: [-0.8, 1.2],
                        lin_vel_y: [-0.4, 0.4],
                        ang_vel_z: [-1.0, 1.0],
                        resample_prob: 0.005,
                        standing_prob: 0.15,
                    },
                )],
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
            rewards: RewardManagerCfg {
                terms: vec![
                    mdp::rewards::track_lin_vel_xy("track_lin_vel_xy", 2.0, 0.5, None),
                    mdp::rewards::track_ang_vel_z("track_ang_vel_z", 1.0, 0.5, None),
                    mdp::rewards::base_height_target("base_height", 1.0, 0.0, 0.15),
                    mdp::rewards::flat_orientation_l2("flat_orientation", -2.0),
                    mdp::rewards::lin_vel_z_l2("lin_vel_z", -0.5),
                    mdp::rewards::ang_vel_xy_l2("ang_vel_xy", -0.05),
                    mdp::rewards::joint_pos_default_l2(
                        "joint_posture",
                        -0.25,
                        JointMask::PositionOnly,
                    ),
                    mdp::rewards::action_smoothness_l2("action_smoothness", -0.05),
                    mdp::rewards::joint_pos_limits("joint_limit", -2.0),
                    mdp::rewards::alive_bonus("alive", 0.5),
                ],
            },
            terminations: TerminationManagerCfg {
                terms: vec![
                    mdp::terminations::base_height_below_ratio("base_height_below", 0.55),
                    mdp::terminations::base_tilt_exceeds("base_tilt", 0.6),
                    mdp::terminations::non_finite_state("non_finite"),
                    mdp::terminations::time_out("time_out", Some(sim.episode_max_steps)),
                ],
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
        cfg.commands = CommandManagerCfg {
            terms: vec![mdp::commands::velocity_2d(
                "base_velocity",
                VelocityCommandParams {
                    lin_vel_x: [-1.5, 1.5],
                    lin_vel_y: [0.0, 0.0],
                    ang_vel_z: [-2.0, 2.0],
                    resample_prob: 0.005,
                    standing_prob: 0.15,
                },
            )],
        };
        for group in &mut cfg.observations.groups {
            group.terms.insert(
                3,
                mdp::observations::joint_pos_sin_cos("wheel_pos_sincos", JointMask::VelocityOnly),
            );
        }
        cfg.rewards.upsert(mdp::rewards::torso_clearance_penalty(
            "torso_clearance",
            -1.0,
            0.014,
            0.08,
            0.16,
        ));
        cfg.terminations
            .upsert(mdp::terminations::torso_clearance("torso_clearance", 0.002));
        cfg
    }

    /// Zero-mocap closed-chain wheel-legged velocity locomotion for SE3 SerialLeg
    /// (`Surprise-Velocity-SerialLeg-v0`): policy observes only encoder-equipped actuated joints
    /// + 360-degree wheel `sin/cos`, while critic observes all joints including passive knees/couplers.
    #[must_use]
    pub fn velocity_serialleg() -> Self {
        let sim = SimCfg::default();
        let policy_terms = vec![
            mdp::observations::projected_gravity("projected_gravity").with_noise(0.05),
            mdp::observations::base_ang_vel("base_ang_vel", 0.5).with_noise(0.10),
            mdp::observations::joint_pos_rel("actuated_leg_pos", JointMask::ActuatedPositionOnly)
                .with_noise(0.01),
            mdp::observations::joint_pos_sin_cos("wheel_pos_sincos", JointMask::VelocityOnly),
            mdp::observations::joint_vel("actuated_joint_vel", 0.2, JointMask::ActuatedAll)
                .with_noise(0.10),
            mdp::observations::last_action("last_action"),
            mdp::observations::velocity_command("velocity_command", None),
        ];
        let critic_terms = vec![
            mdp::observations::projected_gravity("projected_gravity"),
            mdp::observations::base_ang_vel("base_ang_vel", 0.5),
            mdp::observations::joint_pos_rel("all_joint_pos", JointMask::All),
            mdp::observations::joint_pos_sin_cos("wheel_pos_sincos", JointMask::VelocityOnly),
            mdp::observations::joint_vel("all_joint_vel", 0.2, JointMask::All),
            mdp::observations::last_action("last_action"),
            mdp::observations::velocity_command("velocity_command", None),
            mdp::observations::base_lin_vel("base_lin_vel", 1.0),
            mdp::observations::root_height("root_height"),
            mdp::observations::domain_context("domain_context"),
        ];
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
            commands: CommandManagerCfg {
                terms: vec![mdp::commands::velocity_2d(
                    "base_velocity",
                    VelocityCommandParams {
                        lin_vel_x: [-1.5, 1.5],
                        lin_vel_y: [0.0, 0.0],
                        ang_vel_z: [-2.0, 2.0],
                        resample_prob: 0.005,
                        standing_prob: 0.15,
                    },
                )],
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
            rewards: RewardManagerCfg {
                terms: vec![
                    mdp::rewards::track_lin_vel_xy("track_lin_vel_xy", 2.5, 0.5, None),
                    mdp::rewards::track_ang_vel_z("track_ang_vel_z", 1.2, 0.5, None),
                    mdp::rewards::base_height_target("base_height", 1.5, 0.0, 0.08),
                    mdp::rewards::flat_orientation_l2("flat_orientation", -3.0),
                    mdp::rewards::lin_vel_z_l2("lin_vel_z", -0.5),
                    mdp::rewards::ang_vel_xy_l2("ang_vel_xy", -0.08),
                    mdp::rewards::joint_pos_default_l2(
                        "joint_posture",
                        -0.30,
                        JointMask::ActuatedPositionOnly,
                    ),
                    mdp::rewards::action_smoothness_l2("action_smoothness", -0.05),
                    mdp::rewards::joint_pos_limits("joint_limit", -2.0),
                    mdp::rewards::alive_bonus("alive", 0.5),
                ],
            },
            terminations: TerminationManagerCfg {
                terms: vec![
                    mdp::terminations::base_height_below_ratio("base_height_below", 0.55),
                    mdp::terminations::base_tilt_exceeds("base_tilt", 0.80),
                    mdp::terminations::non_finite_state("non_finite"),
                    mdp::terminations::time_out("time_out", Some(sim.episode_max_steps)),
                ],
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

    /// Zero-mocap rough-terrain closed-chain velocity locomotion for SE3 SerialLeg
    /// (`Surprise-Velocity-SerialLeg-Rough-v0`): blind proprioceptive policy +
    /// asymmetric `HeightScan` critic across random cobbles, waves, 14° slopes, and bumps.
    #[must_use]
    pub fn velocity_serialleg_rough() -> Self {
        let mut cfg = Self::velocity_serialleg();
        cfg.task_id = crate::registry::TASK_VELOCITY_SERIALLEG_ROUGH.into();
        cfg.terrain = TerrainCfg::serialleg_rough();
        cfg.curriculum = CurriculumManagerCfg::rough_locomotion();
        cfg.rewards.upsert(mdp::rewards::action_smoothness_l2(
            "action_smoothness",
            -0.15,
        ));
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
        cfg.commands = CommandManagerCfg {
            terms: vec![
                mdp::commands::velocity_2d(
                    "base_velocity",
                    VelocityCommandParams {
                        lin_vel_x: [-0.9, 1.0],
                        lin_vel_y: [0.0, 0.0],
                        ang_vel_z: [-1.5, 1.5],
                        resample_prob: 0.005,
                        standing_prob: 0.35,
                    },
                ),
                mdp::commands::jump(
                    "jump",
                    JumpCommandParams {
                        target_apex_height: [0.22, 0.42],
                        active_steps: 50,
                        trigger_prob: 0.03,
                        min_cooldown_steps: 0,
                        apex_phase: 0.56,
                        apex_phase_std: 0.09,
                    },
                ),
            ],
        };
        for group in &mut cfg.observations.groups {
            group
                .terms
                .push(mdp::observations::jump_command("jump_command", None));
        }
        cfg.rewards.upsert(mdp::rewards::jump_apex_height(
            "jump_apex_height",
            35.0,
            0.28,
            0.09,
            None,
        ));
        cfg.rewards.upsert(mdp::rewards::action_smoothness_l2(
            "action_smoothness",
            -0.10,
        ));
        // Allow deep pre-jump crouching (~0.10 m) without triggering a false fall kill.
        cfg.terminations
            .upsert(mdp::terminations::base_height_below_ratio(
                "base_height_below",
                0.42,
            ));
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
        cfg.rewards.upsert(mdp::rewards::action_smoothness_l2(
            "action_smoothness",
            -0.12,
        ));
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
    /// (`Surprise-StandUp-SerialLeg-v0`), authored via [`crate::envs::builder::EnvCfgBuilder`].
    #[must_use]
    pub fn standup_serialleg() -> Self {
        use crate::envs::builder::{
            EventManagerBuilder, ObsGroupBuilder, RewardManagerBuilder, TerminationManagerBuilder,
        };
        let sim = SimCfg {
            control_dt: 0.02,
            episode_max_steps: 250,
            eval_horizon: None,
        };
        let policy_group = ObsGroupBuilder::new("policy")
            .history_len(1)
            .corruption(true)
            .noisy_term(
                mdp::observations::projected_gravity("projected_gravity"),
                0.05,
            )
            .noisy_term(mdp::observations::base_ang_vel("base_ang_vel", 0.5), 0.10)
            .noisy_term(
                mdp::observations::joint_pos_rel(
                    "actuated_leg_pos",
                    JointMask::ActuatedPositionOnly,
                ),
                0.01,
            )
            .term(mdp::observations::joint_pos_sin_cos(
                "wheel_pos_sincos",
                JointMask::VelocityOnly,
            ))
            .noisy_term(
                mdp::observations::joint_vel("actuated_joint_vel", 0.2, JointMask::ActuatedAll),
                0.10,
            )
            .term(mdp::observations::last_action("last_action"))
            .build();
        let critic_group = ObsGroupBuilder::new("critic")
            .history_len(1)
            .corruption(false)
            .term(mdp::observations::projected_gravity("projected_gravity"))
            .term(mdp::observations::base_ang_vel("base_ang_vel", 0.5))
            .term(mdp::observations::joint_pos_rel(
                "all_joint_pos",
                JointMask::All,
            ))
            .term(mdp::observations::joint_pos_sin_cos(
                "wheel_pos_sincos",
                JointMask::VelocityOnly,
            ))
            .term(mdp::observations::joint_vel(
                "all_joint_vel",
                0.2,
                JointMask::All,
            ))
            .term(mdp::observations::last_action("last_action"))
            .term(mdp::observations::base_lin_vel("base_lin_vel", 1.0))
            .term(mdp::observations::root_height("root_height"))
            .term(mdp::observations::domain_context("domain_context"))
            .build();

        Self::builder(crate::registry::TASK_STANDUP_SERIALLEG)
            .sim(sim)
            .terrain(TerrainCfg::Plane)
            .actions(ActionManagerCfg::model_default())
            .sensors(SensorManagerCfg::standard_locomotion())
            .command(mdp::commands::null("null"))
            .obs_corruption(true)
            .obs_group(policy_group)
            .obs_group(critic_group)
            .events(
                EventManagerBuilder::standard_reset_dr()
                    .on_reset_preserve_on_play(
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
                    .term(mdp::rewards::base_height_target(
                        "base_height",
                        2.5,
                        0.0,
                        0.08,
                    ))
                    .term(mdp::rewards::flat_orientation_l2("flat_orientation", -4.0))
                    .term(mdp::rewards::lin_vel_z_l2("lin_vel_z", -0.5))
                    .term(mdp::rewards::ang_vel_xy_l2("ang_vel_xy", -0.1))
                    .term(mdp::rewards::joint_pos_default_l2(
                        "joint_posture",
                        -0.4,
                        JointMask::ActuatedPositionOnly,
                    ))
                    .term(mdp::rewards::action_smoothness_l2(
                        "action_smoothness",
                        -0.08,
                    ))
                    .term(mdp::rewards::action_l2("action_l2", -0.02))
                    .term(mdp::rewards::torque_l2("torque_l2", -1e-4))
                    .term(mdp::rewards::joint_acc_l2("joint_acc_l2", -2e-4))
                    .term(mdp::rewards::joint_pos_limits("joint_limit", -2.0))
                    .term(mdp::rewards::alive_bonus("alive", 1.0))
                    .build(),
            )
            .terminations(
                TerminationManagerBuilder::new()
                    .term(mdp::terminations::base_height_below_ratio(
                        "base_height_below",
                        0.30,
                    ))
                    .term(mdp::terminations::base_tilt_exceeds("base_tilt", 0.92))
                    .term(mdp::terminations::non_finite_state("non_finite"))
                    .term(mdp::terminations::time_out(
                        "time_out",
                        Some(sim.episode_max_steps),
                    ))
                    .build(),
            )
            .metrics(MetricsManagerCfg::standard_locomotion())
            .build_unchecked()
    }

    /// Isaac Lab / `mjlab` sim-to-real RMA locomotion showcase for SE3 SerialLeg
    /// (`Surprise-Locomotion-SerialLeg-Rma-v0`).
    #[must_use]
    pub fn locomotion_serialleg_rma() -> Self {
        let mut cfg = Self::velocity_serialleg_rough()
            .into_builder()
            .task_id(crate::registry::TASK_LOCOMOTION_SERIALLEG_RMA)
            .sensors(SensorManagerCfg::standard_locomotion().with_illegal_contact(1.0))
            .action_delay(crate::managers::action_cfg::ActionDelayCfg::fixed(1))
            .event(EventTermCfg::new(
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
            ))
            .reward(mdp::rewards::feet_air_time(
                "feet_air_time",
                0.25,
                0.15,
                None,
            ))
            .reward(mdp::rewards::action_l2("action_l2", -0.01))
            .reward(mdp::rewards::torque_l2("torque_l2", -1e-4))
            .reward(mdp::rewards::joint_acc_l2("joint_acc_l2", -1e-4))
            .termination(mdp::terminations::illegal_contact(
                "illegal_contact",
                2500.0,
                Some("contact_illegal".into()),
            ))
            .build_unchecked();
        if let Some(policy) = cfg.observations.group_mut("policy") {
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

    /// Validate all manager configurations and cross-references at the boundary.
    pub fn validate(&self) -> Result<()> {
        if self.task_id.trim().is_empty() {
            return Err(Error::InvalidConfig {
                field: "task_id",
                reason: "task_id must be non-empty".into(),
            });
        }
        self.sim.validate()?;
        self.scene.validate()?;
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
        {
            let mut seen_metrics = BTreeSet::new();
            for entry in &self.metrics.terms {
                if !seen_metrics.insert(entry.name.as_str()) {
                    return Err(Error::DuplicateName {
                        kind: "metric term",
                        name: entry.name.clone(),
                    });
                }
            }
        }
        self.validate_scene_entity_refs()?;
        self.validate_curriculum_refs()?;
        self.validate_sensor_refs()?;
        Ok(())
    }

    fn validate_scene_entity_refs(&self) -> Result<()> {
        for entry in &self.actions.terms {
            let mask = match &entry.term {
                ActionTerm::JointPosition { mask, .. }
                | ActionTerm::JointVelocity { mask, .. }
                | ActionTerm::JointEffort { mask, .. } => mask,
            };
            if let JointMask::Entity(entity) = mask
                && !self.scene.has_articulation(&entity.name)
            {
                return Err(Error::InvalidConfig {
                    field: "actions.mask",
                    reason: format!(
                        "action term `{}` references unknown scene articulation `{}`",
                        entry.name, entity.name
                    ),
                });
            }
        }
        for group in &self.observations.groups {
            for term in &group.terms {
                if let Some(mask_val) = term.params.get("mask")
                    && let Ok(JointMask::Entity(entity)) =
                        serde_json::from_value::<JointMask>(mask_val.clone())
                    && !self.scene.has_articulation(&entity.name)
                {
                    return Err(Error::InvalidConfig {
                        field: "observations.groups.terms.mask",
                        reason: format!(
                            "observation term `{}` in group `{}` references unknown scene articulation `{}`",
                            term.name, group.name, entity.name
                        ),
                    });
                }
            }
        }
        for sensor in &self.sensors.sensors {
            if let SensorKind::Contact {
                bodies: ContactBodyFilter::Entity(entity),
                ..
            } = &sensor.kind
                && !self.scene.has_articulation(&entity.name)
            {
                return Err(Error::InvalidConfig {
                    field: "sensors.contact.bodies",
                    reason: format!(
                        "sensor `{}` references unknown scene articulation `{}`",
                        sensor.name, entity.name
                    ),
                });
            }
        }
        for entry in &self.rewards.terms {
            if let Some(mask_val) = entry.params.get("mask")
                && let Ok(JointMask::Entity(entity)) =
                    serde_json::from_value::<JointMask>(mask_val.clone())
                && !self.scene.has_articulation(&entity.name)
            {
                return Err(Error::InvalidConfig {
                    field: "rewards.mask",
                    reason: format!(
                        "reward term `{}` references unknown scene articulation `{}`",
                        entry.name, entity.name
                    ),
                });
            }
        }
        Ok(())
    }

    fn validate_curriculum_refs(&self) -> Result<()> {
        for entry in &self.curriculum.terms {
            match &entry.term {
                CurriculumTerm::DomainRandScale { .. } => {
                    if !self.events.has_any_domain_randomization() {
                        return Err(Error::InvalidConfig {
                            field: "curriculum.domain_rand_scale",
                            reason:
                                "DomainRandScale requires at least one domain randomization event"
                                    .into(),
                        });
                    }
                }
                CurriculumTerm::RewardWeightSchedule { reward_name, .. } => {
                    if !self.rewards.terms.iter().any(|r| r.name == *reward_name) {
                        return Err(Error::InvalidConfig {
                            field: "curriculum.reward_weight_schedule.reward_name",
                            reason: format!(
                                "curriculum term `{}` references unknown reward term `{reward_name}`",
                                entry.name
                            ),
                        });
                    }
                }
                CurriculumTerm::CommandVelRange { .. } => {
                    if !self.commands.has_func(mdp::commands::FUNC_VELOCITY_2D) {
                        return Err(Error::InvalidConfig {
                            field: "curriculum.command_vel_range",
                            reason: format!(
                                "curriculum term `{}` requires a `{}` command term",
                                entry.name,
                                mdp::commands::FUNC_VELOCITY_2D
                            ),
                        });
                    }
                }
                CurriculumTerm::TerrainLevels { .. } => {}
            }
        }
        Ok(())
    }

    fn validate_named_sensor(
        &self,
        sensor_name: &str,
        expected: ExpectedSensorKind,
        consumer_field: &'static str,
        consumer_label: &str,
    ) -> Result<()> {
        let Some(sensor) = self.sensors.get(sensor_name) else {
            let kind = match expected {
                ExpectedSensorKind::Contact { .. } => "contact sensor",
                ExpectedSensorKind::Imu => "imu sensor",
                ExpectedSensorKind::HeightScan => "height_scan sensor",
            };
            return Err(Error::UnknownSensor {
                kind,
                name: sensor_name.to_owned(),
            });
        };
        match (expected, &sensor.kind) {
            (
                ExpectedSensorKind::Contact { require_air_time },
                SensorKind::Contact { track_air_time, .. },
            ) => {
                if require_air_time && !*track_air_time {
                    return Err(Error::InvalidConfig {
                        field: consumer_field,
                        reason: format!(
                            "{consumer_label} requires contact sensor `{sensor_name}` to set `track_air_time = true`"
                        ),
                    });
                }
                Ok(())
            }
            (ExpectedSensorKind::Imu, SensorKind::Imu { .. })
            | (ExpectedSensorKind::HeightScan, SensorKind::HeightScan { .. }) => Ok(()),
            (expected, actual) => {
                let expected_label = match expected {
                    ExpectedSensorKind::Contact { .. } => "contact",
                    ExpectedSensorKind::Imu => "imu",
                    ExpectedSensorKind::HeightScan => "height_scan",
                };
                let actual_label = match actual {
                    SensorKind::Contact { .. } => "contact",
                    SensorKind::Imu { .. } => "imu",
                    SensorKind::HeightScan { .. } => "height_scan",
                };
                Err(Error::InvalidConfig {
                    field: consumer_field,
                    reason: format!(
                        "{consumer_label} expects a `{expected_label}` sensor, but `{sensor_name}` is `{actual_label}`"
                    ),
                })
            }
        }
    }

    fn validate_sensor_refs(&self) -> Result<()> {
        for group in &self.observations.groups {
            for term in &group.terms {
                let Some(sensor_name) = term
                    .params
                    .get("sensor")
                    .and_then(serde_json::Value::as_str)
                else {
                    continue;
                };
                let expected = match term.func.as_str() {
                    mdp::observations::FUNC_CONTACT_FORCES
                    | mdp::observations::FUNC_CONTACT_MASK => Some(ExpectedSensorKind::Contact {
                        require_air_time: false,
                    }),
                    mdp::observations::FUNC_FEET_AIR_TIME => Some(ExpectedSensorKind::Contact {
                        require_air_time: true,
                    }),
                    mdp::observations::FUNC_IMU_LIN_ACC
                    | mdp::observations::FUNC_IMU_ANG_VEL
                    | mdp::observations::FUNC_IMU_PROJECTED_GRAVITY => {
                        Some(ExpectedSensorKind::Imu)
                    }
                    mdp::observations::FUNC_SENSOR_HEIGHT_SCAN => {
                        Some(ExpectedSensorKind::HeightScan)
                    }
                    _ => None,
                };
                if let Some(expected) = expected {
                    self.validate_named_sensor(
                        sensor_name,
                        expected,
                        "observations.groups.terms.sensor",
                        &format!("observation term `{}` in group `{}`", term.name, group.name),
                    )?;
                }
            }
        }
        for entry in &self.rewards.terms {
            let Some(sensor_name) = entry
                .params
                .get("sensor")
                .and_then(serde_json::Value::as_str)
            else {
                continue;
            };
            let check = match entry.func.as_str() {
                mdp::rewards::FUNC_FEET_AIR_TIME => Some((
                    ExpectedSensorKind::Contact {
                        require_air_time: true,
                    },
                    "rewards.feet_air_time.sensor",
                )),
                mdp::rewards::FUNC_FEET_SLIDE => Some((
                    ExpectedSensorKind::Contact {
                        require_air_time: false,
                    },
                    "rewards.feet_slide.sensor",
                )),
                mdp::rewards::FUNC_UNDESIRED_CONTACTS => Some((
                    ExpectedSensorKind::Contact {
                        require_air_time: false,
                    },
                    "rewards.undesired_contacts.sensor",
                )),
                _ => None,
            };
            if let Some((expected, field)) = check {
                self.validate_named_sensor(
                    sensor_name,
                    expected,
                    field,
                    &format!("reward term `{}`", entry.name),
                )?;
            }
        }
        for entry in &self.terminations.terms {
            if entry.func == mdp::terminations::FUNC_ILLEGAL_CONTACT
                && let Some(sensor_name) = entry
                    .params
                    .get("sensor")
                    .and_then(serde_json::Value::as_str)
            {
                self.validate_named_sensor(
                    sensor_name,
                    ExpectedSensorKind::Contact {
                        require_air_time: false,
                    },
                    "terminations.illegal_contact.sensor",
                    &format!("termination term `{}`", entry.name),
                )?;
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
enum ExpectedSensorKind {
    Contact { require_air_time: bool },
    Imu,
    HeightScan,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::managers::curriculum_cfg::{CurriculumTermCfg, RewardStage};
    use crate::sensors::SensorTermCfg;

    #[test]
    fn event_validate_rejects_duplicate_names_invalid_preserve_on_play_and_startup_reset_conflicts()
    {
        let dup = EventManagerCfg {
            terms: vec![
                EventTermCfg::new(
                    "friction",
                    EventMode::Reset,
                    EventTerm::RandomizeFriction { min: 0.4, max: 1.0 },
                ),
                EventTermCfg::new(
                    "friction",
                    EventMode::Reset,
                    EventTerm::RandomizeFriction { min: 0.5, max: 1.2 },
                ),
            ],
        };
        assert!(matches!(
            dup.validate(),
            Err(Error::DuplicateName {
                kind: "event term",
                ..
            })
        ));

        let startup_preserved = EventManagerCfg {
            terms: vec![
                EventTermCfg::new(
                    "friction",
                    EventMode::Startup,
                    EventTerm::RandomizeFriction { min: 0.4, max: 1.0 },
                )
                .with_preserve_on_play(true),
            ],
        };
        assert!(matches!(
            startup_preserved.validate(),
            Err(Error::InvalidConfig {
                field: "events.preserve_on_play",
                ..
            })
        ));

        let physics_preserved = EventManagerCfg {
            terms: vec![
                EventTermCfg::new(
                    "phys",
                    EventMode::Reset,
                    EventTerm::RandomizePhysics {
                        mass_scale: [0.9, 1.1],
                        kp_scale: [1.0, 1.0],
                        kv_scale: [1.0, 1.0],
                        motor_strength_scale: [1.0, 1.0],
                        joint_friction_scale: [1.0, 1.0],
                        restitution_range: [0.0, 0.0],
                    },
                )
                .with_preserve_on_play(true),
            ],
        };
        assert!(matches!(
            physics_preserved.validate(),
            Err(Error::InvalidConfig {
                field: "events.preserve_on_play",
                ..
            })
        ));

        let conflict = EventManagerCfg {
            terms: vec![
                EventTermCfg::new(
                    "friction_startup",
                    EventMode::Startup,
                    EventTerm::RandomizeFriction { min: 0.4, max: 1.0 },
                ),
                EventTermCfg::new(
                    "friction_reset",
                    EventMode::Reset,
                    EventTerm::RandomizeFriction { min: 0.5, max: 1.2 },
                ),
            ],
        };
        assert!(matches!(
            conflict.validate(),
            Err(Error::InvalidConfig {
                field: "events.mode",
                ..
            })
        ));
    }

    #[test]
    fn obs_group_validate_checks_inner_scales_and_duplicate_groups() {
        let bad_inner = ObsGroupCfg {
            name: "policy".into(),
            history_len: 1,
            enable_corruption: false,
            terms: vec![ObsTermCfg::new(
                "ang",
                mdp::observations::FUNC_BASE_ANG_VEL,
                serde_json::json!({ "scale": "not_a_number" }),
            )],
        };
        assert!(bad_inner.validate().is_err());

        let good_group = ObsGroupCfg {
            name: "policy".into(),
            history_len: 1,
            enable_corruption: false,
            terms: vec![mdp::observations::projected_gravity("grav")],
        };
        let dup_groups = ObservationManagerCfg {
            groups: vec![good_group.clone(), good_group],
            enable_corruption: true,
        };
        assert!(matches!(
            dup_groups.validate(),
            Err(Error::DuplicateName {
                kind: "observation group",
                ..
            })
        ));
    }

    #[test]
    fn env_validate_cross_checks_curriculum_and_named_sensors() {
        let mut bad_sched = ManagerBasedRlEnvCfg::velocity_flat();
        bad_sched.curriculum.upsert(CurriculumTermCfg {
            name: "bad_sched".into(),
            term: CurriculumTerm::RewardWeightSchedule {
                reward_name: "does_not_exist".into(),
                stages: vec![RewardStage {
                    after_update: 10,
                    weight_scale: 0.5,
                }],
            },
        });
        assert!(matches!(
            bad_sched.validate(),
            Err(Error::InvalidConfig {
                field: "curriculum.reward_weight_schedule.reward_name",
                ..
            })
        ));

        let mut bad_cmd_curr = ManagerBasedRlEnvCfg::standup_serialleg();
        bad_cmd_curr.curriculum.upsert(CurriculumTermCfg {
            name: "vel_ramp".into(),
            term: CurriculumTerm::CommandVelRange {
                initial_scale: 0.25,
                start_update: 0,
                end_update: 100,
                max_lin_vel_err: None,
                metric_key: None,
            },
        });
        assert!(matches!(
            bad_cmd_curr.validate(),
            Err(Error::InvalidConfig {
                field: "curriculum.command_vel_range",
                ..
            })
        ));

        let mut wrong_kind = ManagerBasedRlEnvCfg::velocity_flat();
        wrong_kind
            .rewards
            .upsert(mdp::rewards::feet_slide("slide", -0.1, Some("imu".into())));
        assert!(matches!(
            wrong_kind.validate(),
            Err(Error::InvalidConfig {
                field: "rewards.feet_slide.sensor",
                ..
            })
        ));

        let mut no_air_time = ManagerBasedRlEnvCfg::velocity_flat();
        no_air_time.sensors.upsert(SensorTermCfg {
            name: "contact_no_air".into(),
            kind: SensorKind::Contact {
                bodies: ContactBodyFilter::Feet,
                force_threshold: 1.0,
                track_air_time: false,
            },
        });
        no_air_time.rewards.upsert(mdp::rewards::feet_air_time(
            "air_time",
            0.2,
            0.1,
            Some("contact_no_air".into()),
        ));
        assert!(matches!(
            no_air_time.validate(),
            Err(Error::InvalidConfig {
                field: "rewards.feet_air_time.sensor",
                ..
            })
        ));

        let mut missing_sensor = ManagerBasedRlEnvCfg::velocity_flat();
        missing_sensor
            .terminations
            .upsert(mdp::terminations::illegal_contact(
                "illegal",
                100.0,
                Some("nonexistent_contact".into()),
            ));
        assert!(matches!(
            missing_sensor.validate(),
            Err(Error::UnknownSensor {
                kind: "contact sensor",
                ref name,
            }) if name == "nonexistent_contact"
        ));
    }

    #[test]
    fn all_nine_lab_presets_validate_and_roundtrip_json() -> Result<()> {
        let presets = [
            ManagerBasedRlEnvCfg::velocity_flat(),
            ManagerBasedRlEnvCfg::velocity_rough(),
            ManagerBasedRlEnvCfg::velocity_wheel_legged(),
            ManagerBasedRlEnvCfg::velocity_serialleg(),
            ManagerBasedRlEnvCfg::velocity_serialleg_rough(),
            ManagerBasedRlEnvCfg::jump_serialleg(),
            ManagerBasedRlEnvCfg::jump_serialleg_rough(),
            ManagerBasedRlEnvCfg::standup_serialleg(),
            ManagerBasedRlEnvCfg::locomotion_serialleg_rma(),
        ];
        for cfg in presets {
            cfg.validate()?;
            let play = cfg.clone().into_play();
            play.validate()?;
            let json = serde_json::to_string(&cfg)?;
            let decoded: ManagerBasedRlEnvCfg = serde_json::from_str(&json)?;
            assert_eq!(decoded, cfg);
        }
        Ok(())
    }
}
