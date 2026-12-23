//! Motion-tracking command generator (`MotionCommand`) and reference base controller
//! (`MotionReferenceBaseController`) for `surprise-lab`.

use crate::mirror::{GpuMirrorTables, MirrorMap};
use crate::motion::MotionLibrary;
use burn::tensor::{Bool, Device, Int, Tensor, TensorData};
use serde::{Deserialize, Serialize};
use std::any::Any;
use std::sync::{Arc, OnceLock};
use surprise_lab::assets::Model;
use surprise_lab::envs::{CommandTermCfg, EnvState, EnvView, Mode, SensorNoiseCfg};
use surprise_lab::managers::{
    BaseController, CommandFactory, CommandManager, CommandResetPose, CommandSnapshot, CommandTerm,
    DeferredMetrics, MetricsManager, masked_mean_rows, parse_params, register_command_term,
};
use surprise_lab::utils::geometry::{
    angle_squared, cat, columns, conjugate, gravity, multiply, part, rotate, yaw,
};
use surprise_lab::{Error as LabError, Result as LabResult};
use surprise_random::{Key, Keys};

/// Key inside [`surprise_lab::managers::CompileContext::extras`] / [`surprise_lab::envs::EnvBuildOptions::extras`]
/// storing the `Arc<MotionLibrary>` consumed by [`MotionCommand`].
pub const EXTRA_MOTION_LIBRARY: &str = "mimic::motion_library";

/// Registry function ID for [`MotionCommand`].
pub const FUNC_MOTION: &str = "mimic::motion";

fn default_anchor_ori_noise() -> f32 {
    0.02
}

fn mimic_err(err: crate::Error) -> LabError {
    LabError::Backend(Box::new(err))
}

fn param_row(xs: &[f64], device: &Device) -> Tensor<2> {
    Tensor::from_data(
        TensorData::new(xs.iter().map(|&x| x as f32).collect(), [1, xs.len()]),
        device,
    )
}

fn canonical_params(value: serde_json::Value) -> serde_json::Value {
    serde_json::to_string(&value)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or(value)
}

/// How prior mass within a single [`MotionSamplingGroup`] is distributed across its matched clips.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum IntraGroupBalance {
    /// Uniform over 1-second bins within the group (proportional to clip duration).
    #[default]
    UniformBins,
    /// Equal prior mass per clip within the group (prevents short stunts from being overshadowed
    /// by longer clips in the same group).
    UniformClips,
}

/// One named clip group inside [`MotionSamplingPrior::WeightedGroups`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MotionSamplingGroup {
    /// Human-readable group name (for logs, `env_cfg.resolved.json`, and diagnostics).
    pub name: String,
    /// Case-insensitive clip-name glob patterns supporting `*` and `?` (e.g. `["lafan1/*"]` or
    /// `["easy_*", "medium_*", "hard_*"]`). First matching group wins.
    pub patterns: Vec<String>,
    /// Positive relative prior weight for this group (normalized across active matched groups).
    pub weight: f32,
    /// How this group's weight is split across its matched clips (defaults to `UniformBins`).
    #[serde(default)]
    pub intra_group: IntraGroupBalance,
}

impl MotionSamplingGroup {
    /// Creates a named sampling group with `UniformBins` intra-group weighting.
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        patterns: impl IntoIterator<Item = impl Into<String>>,
        weight: f32,
    ) -> Self {
        Self {
            name: name.into(),
            patterns: patterns.into_iter().map(Into::into).collect(),
            weight,
            intra_group: IntraGroupBalance::UniformBins,
        }
    }

    /// Sets how this group's weight is distributed across its matched clips.
    #[must_use]
    pub fn with_intra_group(mut self, intra_group: IntraGroupBalance) -> Self {
        self.intra_group = intra_group;
        self
    }

    /// Returns `true` when `clip_name` matches any pattern in this group.
    #[must_use]
    pub fn matches(&self, clip_name: &str) -> bool {
        self.patterns
            .iter()
            .any(|pat| glob_match_ci(pat, clip_name))
    }
}

/// Prior distribution across clips and 1-second bins used by the motion-tracking sampler.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
#[non_exhaustive]
pub enum MotionSamplingPrior {
    /// Default XMimic/BeyondMimic prior: uniform over all 1-second bins (proportional to duration).
    #[default]
    UniformBins,
    /// Equal prior probability per clip regardless of clip length.
    UniformClips,
    /// Explicit relative mixture weights across named clip groups (e.g. `70% lafan1`,
    /// `20% omnixtreme`, `10% stand_balance`). First matching group wins.
    WeightedGroups {
        groups: Vec<MotionSamplingGroup>,
        /// Optional relative weight for clips matching none of `groups`. When `None`, any
        /// unmatched clip is rejected at startup so typos in group patterns fail fast.
        #[serde(default)]
        unmatched_weight: Option<f32>,
    },
}

/// Declarative motion sampling configuration attached to [`MotionCommandParams`].
///
/// Configures the prior distribution over heterogeneous clip libraries (such as mixing full LAFAN1,
/// OmniXtreme stunts, and stand-balance clips) without modifying dataset files on disk.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct MotionSamplingCfg {
    #[serde(default)]
    pub prior: MotionSamplingPrior,
}

impl MotionSamplingCfg {
    /// Classic uniform-over-1s-bins prior (default).
    #[must_use]
    pub fn uniform_bins() -> Self {
        Self {
            prior: MotionSamplingPrior::UniformBins,
        }
    }

    /// Equal prior weight per clip regardless of duration.
    #[must_use]
    pub fn uniform_clips() -> Self {
        Self {
            prior: MotionSamplingPrior::UniformClips,
        }
    }

    /// Explicit weighted mixture over named clip groups (fails fast if any clip is unmatched).
    #[must_use]
    pub fn weighted_groups(groups: impl IntoIterator<Item = MotionSamplingGroup>) -> Self {
        Self {
            prior: MotionSamplingPrior::WeightedGroups {
                groups: groups.into_iter().collect(),
                unmatched_weight: None,
            },
        }
    }

    /// Sets an explicit relative weight for clips matching none of the declared groups.
    #[must_use]
    pub fn with_unmatched_weight(mut self, weight: f32) -> Self {
        if let MotionSamplingPrior::WeightedGroups {
            unmatched_weight, ..
        } = &mut self.prior
        {
            *unmatched_weight = Some(weight);
        }
        self
    }

    /// Validates group names, patterns, and weights at configuration boundaries.
    pub fn validate(&self) -> LabResult<()> {
        match &self.prior {
            MotionSamplingPrior::UniformBins | MotionSamplingPrior::UniformClips => Ok(()),
            MotionSamplingPrior::WeightedGroups {
                groups,
                unmatched_weight,
            } => {
                if groups.is_empty() {
                    return Err(LabError::InvalidConfig {
                        field: "commands.motion.sampling.prior.groups",
                        reason: "weighted_groups requires at least one sampling group".into(),
                    });
                }
                for g in groups {
                    if g.name.trim().is_empty() {
                        return Err(LabError::InvalidConfig {
                            field: "commands.motion.sampling.prior.groups.name",
                            reason: "sampling group name must be non-empty".into(),
                        });
                    }
                    if g.patterns.is_empty() || g.patterns.iter().any(|p| p.trim().is_empty()) {
                        return Err(LabError::InvalidConfig {
                            field: "commands.motion.sampling.prior.groups.patterns",
                            reason: format!(
                                "sampling group `{}` must specify at least one non-empty pattern",
                                g.name
                            ),
                        });
                    }
                    if !g.weight.is_finite() || g.weight <= 0.0 {
                        return Err(LabError::InvalidConfig {
                            field: "commands.motion.sampling.prior.groups.weight",
                            reason: format!(
                                "sampling group `{}` weight must be finite and > 0, got {}",
                                g.name, g.weight
                            ),
                        });
                    }
                }
                if let Some(w) = *unmatched_weight
                    && (!w.is_finite() || w <= 0.0)
                {
                    return Err(LabError::InvalidConfig {
                        field: "commands.motion.sampling.prior.unmatched_weight",
                        reason: format!("unmatched_weight must be finite and > 0, got {w}"),
                    });
                }
                Ok(())
            }
        }
    }

    /// Resolves a normalized per-1s-bin prior (`len == ceil(frames / bin_size)`, summing to `1.0`)
    /// for `library`, or `Ok(None)` when [`MotionSamplingPrior::UniformBins`] is configured.
    pub fn resolve_bin_prior(
        &self,
        library: &MotionLibrary,
        bin_size: usize,
    ) -> LabResult<Option<Vec<f32>>> {
        self.validate()?;
        if bin_size == 0 {
            return Err(LabError::InvalidConfig {
                field: "commands.motion.sampling.bin_size",
                reason: "bin_size must be > 0".into(),
            });
        }
        let valid = library.valid_frames();
        let total_frames = valid.len();
        if total_frames == 0 {
            return Err(LabError::Invalid("motion library has 0 frames".into()));
        }
        let num_bins = total_frames.div_ceil(bin_size);

        let mut frame_prior = vec![0.0_f64; total_frames];
        match &self.prior {
            MotionSamplingPrior::UniformBins => return Ok(None),
            MotionSamplingPrior::UniformClips => {
                let mut valid_clips = Vec::new();
                for clip in &library.clips {
                    let start = usize::try_from(clip.start)?;
                    let end = (start + usize::try_from(clip.frames)?).min(total_frames);
                    let count = valid[start..end].iter().filter(|&&ok| ok).count();
                    if count > 0 {
                        valid_clips.push((start, end, count));
                    }
                }
                if valid_clips.is_empty() {
                    return Err(LabError::Invalid("no valid reset frames in library".into()));
                }
                let clip_mass = 1.0 / valid_clips.len() as f64;
                for (start, end, count) in valid_clips {
                    let per_frame = clip_mass / count as f64;
                    for f in start..end {
                        if valid[f] {
                            frame_prior[f] = per_frame;
                        }
                    }
                }
            }
            MotionSamplingPrior::WeightedGroups {
                groups,
                unmatched_weight,
            } => {
                struct ClipSpan {
                    start: usize,
                    end: usize,
                    valid_count: usize,
                }
                struct ActiveGroup {
                    weight: f64,
                    balance: IntraGroupBalance,
                    clips: Vec<ClipSpan>,
                }

                // Assign each clip to its first matching group (or the unmatched bucket).
                let mut group_clips: Vec<Vec<ClipSpan>> =
                    (0..groups.len()).map(|_| Vec::new()).collect();
                let mut unmatched: Vec<ClipSpan> = Vec::new();
                let mut unmatched_names: Vec<&str> = Vec::new();

                for clip in &library.clips {
                    let start = usize::try_from(clip.start)?;
                    let end = (start + usize::try_from(clip.frames)?).min(total_frames);
                    let valid_count = valid[start..end].iter().filter(|&&ok| ok).count();
                    if valid_count == 0 {
                        continue;
                    }
                    let span = ClipSpan {
                        start,
                        end,
                        valid_count,
                    };
                    if let Some(g_idx) = groups.iter().position(|g| g.matches(&clip.name)) {
                        group_clips[g_idx].push(span);
                    } else {
                        unmatched.push(span);
                        unmatched_names.push(clip.name.as_str());
                    }
                }

                if !unmatched.is_empty() && unmatched_weight.is_none() {
                    let sample: Vec<&str> = unmatched_names.iter().copied().take(5).collect();
                    return Err(LabError::InvalidConfig {
                        field: "commands.motion.sampling.prior",
                        reason: format!(
                            "{} clip(s) matched no sampling group (e.g. {:?}); add a matching group, a catch-all `\"*\"` group, or set `unmatched_weight`",
                            unmatched.len(),
                            sample
                        ),
                    });
                }

                let mut active: Vec<ActiveGroup> = Vec::new();
                for (g, clips) in groups.iter().zip(group_clips) {
                    if !clips.is_empty() {
                        active.push(ActiveGroup {
                            weight: f64::from(g.weight),
                            balance: g.intra_group,
                            clips,
                        });
                    }
                }
                if !unmatched.is_empty()
                    && let Some(uw) = *unmatched_weight
                {
                    active.push(ActiveGroup {
                        weight: f64::from(uw),
                        balance: IntraGroupBalance::UniformBins,
                        clips: unmatched,
                    });
                }
                let weight_sum: f64 = active.iter().map(|g| g.weight).sum();
                if weight_sum <= 0.0 || !weight_sum.is_finite() {
                    return Err(LabError::InvalidConfig {
                        field: "commands.motion.sampling.prior",
                        reason: "no motion clips matched any sampling group".into(),
                    });
                }

                for g in active {
                    let group_mass = g.weight / weight_sum;
                    match g.balance {
                        IntraGroupBalance::UniformBins => {
                            let group_frames: usize = g.clips.iter().map(|c| c.valid_count).sum();
                            let per_frame = group_mass / group_frames as f64;
                            for c in g.clips {
                                for f in c.start..c.end {
                                    if valid[f] {
                                        frame_prior[f] = per_frame;
                                    }
                                }
                            }
                        }
                        IntraGroupBalance::UniformClips => {
                            let clip_mass = group_mass / g.clips.len() as f64;
                            for c in g.clips {
                                let per_frame = clip_mass / c.valid_count as f64;
                                for f in c.start..c.end {
                                    if valid[f] {
                                        frame_prior[f] = per_frame;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        let mut bin_prior = vec![0.0_f64; num_bins];
        for (i, &p) in frame_prior.iter().enumerate() {
            bin_prior[i / bin_size] += p;
        }
        let sum: f64 = bin_prior.iter().sum();
        if sum <= 0.0 || !sum.is_finite() {
            return Err(LabError::Invalid(
                "resolved sampling prior sum is non-positive".into(),
            ));
        }
        Ok(Some(
            bin_prior.into_iter().map(|p| (p / sum) as f32).collect(),
        ))
    }
}

/// Case-insensitive wildcard matcher supporting `*` (any sequence, including `/`) and `?` (one char).
fn glob_match_ci(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.chars().map(|c| c.to_ascii_lowercase()).collect();
    let t: Vec<char> = text.chars().map(|c| c.to_ascii_lowercase()).collect();
    let (mut pi, mut ti) = (0usize, 0usize);
    let mut star_pi: Option<usize> = None;
    let mut star_ti = 0usize;

    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star_pi = Some(pi);
            pi += 1;
            star_ti = ti;
        } else if let Some(sp) = star_pi {
            pi = sp + 1;
            star_ti += 1;
            ti = star_ti;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

/// Typed parameters for [`MotionCommand`] (`"mimic::motion"`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MotionCommandParams {
    /// Uniform half-width for actor anchor-orientation noise during training (default `0.02`).
    #[serde(default = "default_anchor_ori_noise")]
    pub anchor_ori_noise: f32,
    /// Per-channel proprioceptive sensor noise half-widths during training.
    #[serde(default)]
    pub sensor_noise: SensorNoiseCfg,
    /// Precompute per-frame post-jump touchdown/settle mask for `soft_landing_absorption`
    /// (`true` for `beni_stunts`).
    #[serde(default)]
    pub compute_settle_mask: bool,
    /// Probability in `[0.0, 1.0]` of sampling a sagittal-plane (XZ) mirrored reference trajectory
    /// on environment reset (`0.0` disables runtime mirroring with zero overhead; `0.5` gives
    /// balanced left/right training; `1.0` mirrors every trajectory, e.g. for mirrored evaluation).
    #[serde(default)]
    pub mirror_prob: f32,
    /// Prior sampling strategy across clips and heterogeneous dataset groups (`UniformBins` by
    /// default, or `UniformClips` / `WeightedGroups`).
    #[serde(default)]
    pub sampling: MotionSamplingCfg,
}

impl Default for MotionCommandParams {
    fn default() -> Self {
        Self {
            anchor_ori_noise: default_anchor_ori_noise(),
            sensor_noise: SensorNoiseCfg::default(),
            compute_settle_mask: false,
            mirror_prob: 0.0,
            sampling: MotionSamplingCfg::default(),
        }
    }
}

impl MotionCommandParams {
    /// Validates noise half-widths, mirror probability, and sampling configuration at config and
    /// compile boundaries.
    pub fn validate(&self) -> LabResult<()> {
        if !self.mirror_prob.is_finite() || !(0.0..=1.0).contains(&self.mirror_prob) {
            return Err(LabError::InvalidConfig {
                field: "commands.motion.mirror_prob",
                reason: format!(
                    "mirror_prob must be finite and within [0.0, 1.0], got {}",
                    self.mirror_prob
                ),
            });
        }
        self.sampling.validate()?;
        if !self.anchor_ori_noise.is_finite() || self.anchor_ori_noise < 0.0 {
            return Err(LabError::InvalidConfig {
                field: "commands.motion.anchor_ori_noise",
                reason: format!(
                    "anchor_ori_noise must be finite and >= 0, got {}",
                    self.anchor_ori_noise
                ),
            });
        }
        let sn = &self.sensor_noise;
        for (field, val) in [
            ("commands.motion.sensor_noise.joint_pos", sn.joint_pos),
            (
                "commands.motion.sensor_noise.joint_vel_and_ang_vel",
                sn.joint_vel_and_ang_vel,
            ),
            ("commands.motion.sensor_noise.gravity", sn.gravity),
            (
                "commands.motion.sensor_noise.previous_action",
                sn.previous_action,
            ),
        ] {
            if !val.is_finite() || val < 0.0 {
                return Err(LabError::InvalidConfig {
                    field,
                    reason: format!("expected finite value >= 0, got {val}"),
                });
            }
        }
        Ok(())
    }
}

/// Yaw-aligned tracked body states for motion-tracking reward terms.
#[derive(Clone)]
pub struct AlignedBodies {
    pub actual: Tensor<3>,
    pub reference: Tensor<3>,
    pub ap: Tensor<3>,
    pub aq: Tensor<3>,
    pub av: Tensor<3>,
    pub rv: Tensor<3>,
    pub pa: Tensor<3>,
    pub pr: Tensor<3>,
    pub qa: Tensor<3>,
    pub qr: Tensor<3>,
    pub delta: Tensor<3>,
    pub pos: Tensor<3>,
    pub rot: Tensor<3>,
}

/// Geodesic squared rotation error `[N, B, 1]` between quaternions `q` and `r`,
/// dispatching to `ForestEngine::rotation_error` on untracked forward passes when available.
pub fn rotation_error(view: &EnvView<'_>, q: &Tensor<3>, r: &Tensor<3>) -> LabResult<Tensor<3>> {
    if !q.is_tracked()
        && !r.is_tracked()
        && let Some(forest) = view.forest
    {
        let [n, bodies, _] = q.dims();
        let q_flat = q.clone().reshape([n * bodies, 4]).inner();
        let r_flat = r.clone().reshape([n * bodies, 4]).inner();
        return Ok(forest
            .rotation_error(&q_flat, &r_flat)
            .map_err(|err| LabError::Backend(Box::new(err)))?
            .reshape([n, bodies, 1]));
    }
    Ok(angle_squared(q, r))
}

#[derive(Clone)]
struct MotionCommandSnapshot {
    frames_gpu: Tensor<1, Int>,
    mirrored_gpu: Option<Tensor<1, Int>>,
    num_envs: usize,
    noise_keys: Keys,
}

/// Reference motion trajectory command term (`"mimic::motion"`).
///
/// Tracks per-world clip frame indices purely on-device, optional per-world sagittal mirror flags,
/// per-world reproducible noise keys, tracked body indices, optional post-jump settle masks, and
/// pre-step frame tensors for BPTT/prioritized sampling.
pub struct MotionCommand {
    library: Arc<MotionLibrary>,
    frames_gpu: Tensor<1, Int>,
    mirrored_gpu: Option<Tensor<1, Int>>,
    mirror_prob: f32,
    mirror_tables: Option<Arc<GpuMirrorTables>>,
    sampling: MotionSamplingCfg,
    num_envs: usize,
    clip_end_table: Tensor<1, Int>,
    goal_offsets: Tensor<2, Int>,
    cached_static_goal: OnceLock<Tensor<2>>,
    starts: Vec<u32>,
    starts_gpu: Option<Tensor<1, Int>>,
    starts_mirrored: Option<Vec<bool>>,
    starts_mirrored_gpu: Option<Tensor<1, Int>>,
    window_frame_tensors: Vec<Tensor<1, Int>>,
    window_mirrored_tensors: Vec<Tensor<1, Int>>,
    reset_pool_frames: Option<Vec<u32>>,
    reset_pool_frames_gpu: Option<Tensor<1, Int>>,
    reset_pool_mirrored: Option<Vec<bool>>,
    reset_pool_mirrored_gpu: Option<Tensor<1, Int>>,
    tracked_ids: Tensor<1, Int>,
    torso_tracked: usize,
    pelvis_tracked: Option<usize>,
    foot_tracked: Vec<(usize, f32)>,
    settle_mask: Tensor<1>,
    noise_keys: Keys,
    anchor_ori_noise: f32,
    sensor_noise: SensorNoiseCfg,
    device: Device,
    model_joints: usize,
    vel_mask: Tensor<2>,
    pos_mask: Tensor<2>,
    vel_slot0: Tensor<2>,
    vel_slot1: Tensor<2>,
    has_vel_joints: bool,
}

impl MotionCommand {
    /// Compiles a [`MotionCommand`] from a [`MotionLibrary`], [`Model`], and [`MotionCommandParams`].
    pub fn new(
        library: Arc<MotionLibrary>,
        model: &Model,
        params: &MotionCommandParams,
        device: &Device,
    ) -> LabResult<Self> {
        params.validate()?;
        if library.frames == 0 {
            return Err(LabError::InvalidConfig {
                field: "commands.motion.library",
                reason: "MotionLibrary must contain at least one frame".into(),
            });
        }
        let library = if library.qpos.device() != *device {
            match Arc::try_unwrap(library) {
                Ok(lib) => Arc::new(lib.into_device(device)),
                Err(shared) => Arc::new(MotionLibrary {
                    clips: shared.clips.clone(),
                    frames: shared.frames,
                    qpos: shared.qpos.clone().to_device(device),
                    qvel: shared.qvel.clone().to_device(device),
                    bodies: shared.bodies.clone().to_device(device),
                    goal: shared.goal.clone().to_device(device),
                    last: shared.last.clone(),
                }),
            }
        } else {
            library
        };
        let qpos_cols = library.qpos.dims()[1];
        if qpos_cols != model.qpos() {
            return Err(LabError::ShapeMismatch {
                context: "MotionCommand::new library.qpos",
                expected: format!("[{}, {}]", library.frames, model.qpos()),
                actual: format!("[{}, {qpos_cols}]", library.qpos.dims()[0]),
            });
        }
        let qvel_cols = library.qvel.dims()[1];
        if qvel_cols != model.qvel() {
            return Err(LabError::ShapeMismatch {
                context: "MotionCommand::new library.qvel",
                expected: format!("[{}, {}]", library.frames, model.qvel()),
                actual: format!("[{}, {qvel_cols}]", library.qvel.dims()[0]),
            });
        }

        let torso_tracked = model
            .tracked
            .iter()
            .position(|&id| id == model.torso)
            .ok_or_else(|| LabError::Invalid("torso link is not tracked".into()))?;
        let pelvis_tracked = model.tracked.iter().position(|&id| id == 0);
        let tracked_ids = {
            let ids = model
                .tracked
                .iter()
                .map(|id| i32::try_from(id + 1))
                .collect::<std::result::Result<Vec<_>, _>>()?;
            Tensor::from_data(TensorData::new(ids, [model.tracked.len()]), device)
        };
        let foot_tracked: Vec<(usize, f32)> = model
            .tracked
            .iter()
            .enumerate()
            .filter_map(|(ti, &body_id)| {
                let has_foot = model.feet().iter().any(|f| f.body == body_id);
                if !has_foot {
                    return None;
                }
                let sole_offset = model
                    .feet()
                    .iter()
                    .filter(|f| f.body == body_id)
                    .flat_map(|f| f.points.iter().map(move |p| f.radius - p[2]))
                    .fold(0.0_f64, f64::max) as f32;
                Some((ti, sole_offset))
            })
            .collect();

        let model_joints = model.joints();
        let has_vel_joints = model.velocity_joints.iter().any(|&v| v);
        let pos_mask_vals: Vec<f64> = model
            .velocity_joints
            .iter()
            .map(|&v| if v { 0.0 } else { 1.0 })
            .collect();
        let vel_mask_vals: Vec<f64> = model
            .velocity_joints
            .iter()
            .map(|&v| if v { 1.0 } else { 0.0 })
            .collect();
        let vel_indices: Vec<usize> = model
            .velocity_joints
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| v.then_some(i))
            .collect();
        let mut vel_slot0_vals = vec![0.0; model_joints];
        let mut vel_slot1_vals = vec![0.0; model_joints];
        if let Some(&i0) = vel_indices.first() {
            vel_slot0_vals[i0] = 1.0;
        }
        if let Some(&i1) = vel_indices.get(1) {
            vel_slot1_vals[i1] = 1.0;
        }

        let settle_mask = {
            let total = usize::try_from(library.frames)?;
            let mut mask = vec![0.0f32; total];
            if params.compute_settle_mask && total > 0 {
                let ref_z: Vec<f32> = part(&library.qpos, 2, 1)
                    .squeeze_dim::<1>(1)
                    .try_into_data()?
                    .try_into_vec_as::<f32>()?;
                for clip in &library.clips {
                    let start = usize::try_from(clip.start)?;
                    let end = (start + usize::try_from(clip.frames)?).min(total);
                    let mut seen_airborne = false;
                    for f in start..end {
                        if ref_z[f] > 0.22 {
                            seen_airborne = true;
                        }
                        if !seen_airborne {
                            continue;
                        }
                        let look_end = (f + 15).min(end);
                        let future_max = ref_z[f..look_end]
                            .iter()
                            .copied()
                            .fold(f32::NEG_INFINITY, f32::max);
                        if ref_z[f] < 0.155 && future_max < 0.165 {
                            mask[f] = 1.0;
                        }
                    }
                }
            }
            Tensor::from_data(TensorData::new(mask, [total]), device)
        };

        let total_frames = usize::try_from(library.frames)?;
        // Ensure `frame + 9` never overflows `i32` on GPU index arithmetic.
        let _ = i32::try_from(library.frames.saturating_add(10))?;
        let clip_end_table = {
            let mut ends = Vec::with_capacity(total_frames);
            for f in 0..library.frames {
                let end = library.clip_end(f).map_err(mimic_err)?;
                ends.push(i32::try_from(end)?);
            }
            Tensor::from_data(TensorData::new(ends, [total_frames]), device)
        };
        let mirror_tables = if params.mirror_prob > 0.0 {
            let map = MirrorMap::from_model(model).map_err(mimic_err)?;
            Some(Arc::new(map.to_gpu(device).map_err(mimic_err)?))
        } else {
            None
        };
        // Validate sampling group patterns against the loaded motion library at compile time so
        // typos fail immediately before training starts.
        let _ = params.sampling.resolve_bin_prior(&library, 50)?;
        let goal_offsets = Tensor::from_data(TensorData::new(vec![0i32, 3, 6, 9], [1, 4]), device);
        let frames_gpu = Tensor::zeros([1], device);
        let noise_keys = Keys::root(Key::seed(0), device).split(1)?;

        Ok(Self {
            library,
            frames_gpu,
            mirrored_gpu: None,
            mirror_prob: params.mirror_prob,
            mirror_tables,
            sampling: params.sampling.clone(),
            num_envs: 0,
            clip_end_table,
            goal_offsets,
            cached_static_goal: OnceLock::new(),
            starts: Vec::new(),
            starts_gpu: None,
            starts_mirrored: None,
            starts_mirrored_gpu: None,
            window_frame_tensors: Vec::new(),
            window_mirrored_tensors: Vec::new(),
            reset_pool_frames: None,
            reset_pool_frames_gpu: None,
            reset_pool_mirrored: None,
            reset_pool_mirrored_gpu: None,
            tracked_ids,
            torso_tracked,
            pelvis_tracked,
            foot_tracked,
            settle_mask,
            noise_keys,
            anchor_ori_noise: params.anchor_ori_noise,
            sensor_noise: params.sensor_noise,
            device: device.clone(),
            model_joints,
            vel_mask: param_row(&vel_mask_vals, device),
            pos_mask: param_row(&pos_mask_vals, device),
            vel_slot0: param_row(&vel_slot0_vals, device),
            vel_slot1: param_row(&vel_slot1_vals, device),
            has_vel_joints,
        })
    }

    fn frame_ids(frames: &[u32], device: &Device) -> LabResult<Tensor<1, Int>> {
        let ids = frames
            .iter()
            .map(|&f| i32::try_from(f))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(Tensor::from_data(
            TensorData::new(ids, [frames.len()]),
            device,
        ))
    }

    fn mirror_flags_tensor(flags: &[bool], device: &Device) -> Tensor<1, Int> {
        let vals: Vec<i32> = flags.iter().map(|&m| i32::from(m)).collect();
        Tensor::from_data(TensorData::new(vals, [flags.len()]), device)
    }

    fn sample_mirror_flags(
        mirror_prob: f32,
        n: usize,
        key: Key,
        device: &Device,
    ) -> LabResult<Tensor<1, Int>> {
        if mirror_prob >= 1.0 {
            Ok(Tensor::ones([n], device))
        } else if mirror_prob <= 0.0 {
            Ok(Tensor::zeros([n], device))
        } else {
            let u = Keys::root(key.child(6), device).uniform(n)?.reshape([n]);
            Ok(u.lower_elem(mirror_prob).int())
        }
    }

    fn tensor_to_u32_vec(frames: &Tensor<1, Int>) -> LabResult<Vec<u32>> {
        let raw = frames.clone().try_into_data()?.try_into_vec_as::<i64>()?;
        raw.into_iter()
            .map(|f| u32::try_from(f).map_err(LabError::from))
            .collect()
    }

    /// Reference motion library backing this command term.
    #[must_use]
    pub fn library(&self) -> &Arc<MotionLibrary> {
        &self.library
    }

    /// Authoritative device-resident per-world reference frame indices (`[N]`).
    #[must_use]
    pub fn frames_tensor(&self) -> &Tensor<1, Int> {
        &self.frames_gpu
    }

    /// Reads active per-world reference frame indices back to host memory (tests and diagnostics).
    pub fn frames_vec(&self) -> LabResult<Vec<u32>> {
        if self.num_envs == 0 {
            return Ok(Vec::new());
        }
        Self::tensor_to_u32_vec(&self.frames_gpu)
    }

    /// Advances each active frame index by 1 on-device, clamped to its clip end.
    #[must_use]
    pub fn next_frames_tensor(&self) -> Tensor<1, Int> {
        let ends = self
            .clip_end_table
            .clone()
            .select(0, self.frames_gpu.clone());
        (self.frames_gpu.clone() + 1).min_pair(ends)
    }

    /// Advances each active frame index by 1, clamped to its clip end, and reads back to host.
    pub fn next_frames(&self) -> LabResult<Vec<u32>> {
        if self.num_envs == 0 {
            return Ok(Vec::new());
        }
        Self::tensor_to_u32_vec(&self.next_frames_tensor())
    }

    /// Reference frames aligned with `view.next` on-device: during a physics step transition
    /// (`view.is_post_step`, i.e., `finish_step` / `step_vjp` before `CommandManager::step` runs),
    /// returns `next_frames_tensor()`; otherwise returns `frames_gpu.clone()`.
    #[must_use]
    pub fn target_frames_tensor_for_view(&self, view: &EnvView<'_>) -> Tensor<1, Int> {
        if view.is_post_step {
            self.next_frames_tensor()
        } else {
            self.frames_gpu.clone()
        }
    }

    /// Reference frames aligned with `view.next` read back to host memory.
    pub fn target_frames_for_view(&self, view: &EnvView<'_>) -> LabResult<Vec<u32>> {
        if view.is_post_step {
            self.next_frames()
        } else {
            self.frames_vec()
        }
    }

    /// Per-world boolean mask indicating whether each frame has reached its clip end.
    #[must_use]
    pub fn at_end_mask(&self, frames: &Tensor<1, Int>) -> Tensor<1, Bool> {
        let ends = self.clip_end_table.clone().select(0, frames.clone());
        frames.clone().equal(ends)
    }

    /// Configures start frames for subsequent resets, invalidating any prepared reset pool.
    pub fn set_starts(&mut self, frames: Vec<u32>) -> LabResult<()> {
        if frames.is_empty() {
            return Err(LabError::InvalidConfig {
                field: "commands.motion.starts",
                reason: "start frames must be non-empty".into(),
            });
        }
        if self.num_envs > 0 && frames.len() != self.num_envs {
            return Err(LabError::ShapeMismatch {
                context: "MotionCommand::set_starts",
                expected: format!("len {}", self.num_envs),
                actual: format!("len {}", frames.len()),
            });
        }
        for &f in &frames {
            self.library.clip_end(f).map_err(mimic_err)?;
        }
        let tensor = Self::frame_ids(&frames, &self.device)?;
        self.starts = frames;
        self.starts_gpu = Some(tensor);
        self.starts_mirrored = None;
        self.starts_mirrored_gpu = None;
        self.reset_pool_frames = None;
        self.reset_pool_frames_gpu = None;
        self.reset_pool_mirrored = None;
        self.reset_pool_mirrored_gpu = None;
        Ok(())
    }

    /// Configures start frames together with explicit per-world mirror flags for subsequent resets.
    pub fn set_starts_with_mirror(
        &mut self,
        frames: Vec<u32>,
        mirrored: Vec<bool>,
    ) -> LabResult<()> {
        if frames.len() != mirrored.len() {
            return Err(LabError::ShapeMismatch {
                context: "MotionCommand::set_starts_with_mirror",
                expected: format!("mirrored len {}", frames.len()),
                actual: format!("len {}", mirrored.len()),
            });
        }
        if mirrored.iter().any(|&m| m) && self.mirror_tables.is_none() {
            return Err(LabError::InvalidConfig {
                field: "commands.motion.mirror_prob",
                reason: "mirrored starts requested while runtime mirroring is disabled".into(),
            });
        }
        self.set_starts(frames)?;
        if self.mirror_tables.is_some() {
            let m_gpu = Self::mirror_flags_tensor(&mirrored, &self.device);
            self.starts_mirrored = Some(mirrored);
            self.starts_mirrored_gpu = Some(m_gpu);
        }
        Ok(())
    }

    /// Pre-stages reset frame indices for subsequent `reset_all` and `reset_masked` splices.
    pub fn prepare_reset_frames(&mut self, frames: &[u32]) -> LabResult<()> {
        if frames.is_empty() {
            return Err(LabError::InvalidConfig {
                field: "commands.motion.reset_pool_frames",
                reason: "reset pool frames must be non-empty".into(),
            });
        }
        if self.num_envs > 0 && frames.len() != self.num_envs {
            return Err(LabError::ShapeMismatch {
                context: "MotionCommand::prepare_reset_frames",
                expected: format!("len {}", self.num_envs),
                actual: format!("len {}", frames.len()),
            });
        }
        for &f in frames {
            self.library.clip_end(f).map_err(mimic_err)?;
        }
        let tensor = Self::frame_ids(frames, &self.device)?;
        let cloned = frames.to_vec();
        self.reset_pool_frames = Some(cloned.clone());
        self.reset_pool_frames_gpu = Some(tensor.clone());
        self.reset_pool_mirrored = None;
        self.reset_pool_mirrored_gpu = None;
        self.starts = cloned;
        self.starts_gpu = Some(tensor);
        self.starts_mirrored = None;
        self.starts_mirrored_gpu = None;
        Ok(())
    }

    /// Pre-stages reset frame indices and per-world mirror flags for subsequent `reset_all` and
    /// `reset_masked` splices.
    pub fn prepare_reset_samples(&mut self, frames: &[u32], mirrored: &[bool]) -> LabResult<()> {
        if frames.len() != mirrored.len() {
            return Err(LabError::ShapeMismatch {
                context: "MotionCommand::prepare_reset_samples",
                expected: format!("mirrored len {}", frames.len()),
                actual: format!("len {}", mirrored.len()),
            });
        }
        if mirrored.iter().any(|&m| m) && self.mirror_tables.is_none() {
            return Err(LabError::InvalidConfig {
                field: "commands.motion.mirror_prob",
                reason: "mirrored reset samples requested while runtime mirroring is disabled"
                    .into(),
            });
        }
        self.prepare_reset_frames(frames)?;
        if self.mirror_tables.is_some() {
            let m_gpu = Self::mirror_flags_tensor(mirrored, &self.device);
            let m_vec = mirrored.to_vec();
            self.reset_pool_mirrored = Some(m_vec.clone());
            self.reset_pool_mirrored_gpu = Some(m_gpu.clone());
            self.starts_mirrored = Some(m_vec);
            self.starts_mirrored_gpu = Some(m_gpu);
        }
        Ok(())
    }

    /// Drains pre-step reference frame indices accumulated across `CommandTerm::step` calls
    /// with a single concatenated GPU->host readback.
    pub fn drain_window_frames(&mut self) -> Vec<u32> {
        self.drain_window_samples().0
    }

    /// Drains pre-step `(frames, mirrored)` accumulated across `CommandTerm::step` calls.
    pub fn drain_window_samples(&mut self) -> (Vec<u32>, Vec<bool>) {
        let tensors = std::mem::take(&mut self.window_frame_tensors);
        let mir_tensors = std::mem::take(&mut self.window_mirrored_tensors);
        if tensors.is_empty() {
            return (Vec::new(), Vec::new());
        }
        let combined = if tensors.len() == 1 {
            match tensors.into_iter().next() {
                Some(t) => t,
                None => return (Vec::new(), Vec::new()),
            }
        } else {
            Tensor::cat(tensors, 0)
        };
        let Ok(data) = combined.try_into_data() else {
            return (Vec::new(), Vec::new());
        };
        let Ok(raw) = data.try_into_vec_as::<i64>() else {
            return (Vec::new(), Vec::new());
        };
        let frames: Vec<u32> = raw
            .into_iter()
            .filter_map(|v| u32::try_from(v).ok())
            .collect();

        let mirrored = if mir_tensors.is_empty() {
            vec![false; frames.len()]
        } else {
            let mir_combined = if mir_tensors.len() == 1 {
                match mir_tensors.into_iter().next() {
                    Some(t) => t,
                    None => return (frames, Vec::new()),
                }
            } else {
                Tensor::cat(mir_tensors, 0)
            };
            match mir_combined
                .try_into_data()
                .ok()
                .and_then(|d| d.try_into_vec_as::<i64>().ok())
            {
                Some(mraw) => mraw.into_iter().map(|v| v != 0).collect(),
                None => vec![false; frames.len()],
            }
        };
        (frames, mirrored)
    }

    #[must_use]
    pub fn tracked_ids(&self) -> &Tensor<1, Int> {
        &self.tracked_ids
    }

    #[must_use]
    pub fn frames_gpu(&self) -> &Tensor<1, Int> {
        &self.frames_gpu
    }

    /// Configured probability of sampling a sagittal-plane mirrored trajectory on reset.
    #[must_use]
    pub fn mirror_prob(&self) -> f32 {
        self.mirror_prob
    }

    /// Configured prior sampling strategy across clips and heterogeneous dataset groups.
    #[must_use]
    pub fn sampling_cfg(&self) -> &MotionSamplingCfg {
        &self.sampling
    }

    /// Resolves normalized per-1s-bin prior weights for the underlying [`MotionLibrary`], or
    /// `Ok(None)` when uniform-over-bins sampling is active.
    pub fn resolve_bin_prior(&self, bin_size: usize) -> LabResult<Option<Vec<f32>>> {
        self.sampling.resolve_bin_prior(&self.library, bin_size)
    }

    /// True when runtime on-the-fly mirroring tables are compiled and active.
    #[must_use]
    pub fn mirror_enabled(&self) -> bool {
        self.mirror_tables.is_some()
    }

    /// Compiled GPU mirror lookup tables when runtime mirroring is active.
    #[must_use]
    pub fn mirror_tables(&self) -> Option<&GpuMirrorTables> {
        self.mirror_tables.as_deref()
    }

    /// Device-resident per-world mirror flags (`[N]` `I32`, `0` or `1`) when mirroring is active.
    #[must_use]
    pub fn mirrored_gpu(&self) -> Option<&Tensor<1, Int>> {
        self.mirrored_gpu.as_ref()
    }

    /// Reads active per-world mirror flags back to host memory (tests and diagnostics).
    pub fn mirrored_vec(&self) -> LabResult<Vec<bool>> {
        if self.num_envs == 0 {
            return Ok(Vec::new());
        }
        let Some(mir) = &self.mirrored_gpu else {
            return Ok(vec![false; self.num_envs]);
        };
        let raw = mir.clone().try_into_data()?.try_into_vec_as::<i64>()?;
        Ok(raw.into_iter().map(|v| v != 0).collect())
    }

    #[must_use]
    pub fn clip_end_table(&self) -> &Tensor<1, Int> {
        &self.clip_end_table
    }

    #[must_use]
    pub fn torso_tracked(&self) -> usize {
        self.torso_tracked
    }

    #[must_use]
    pub fn pelvis_tracked(&self) -> Option<usize> {
        self.pelvis_tracked
    }

    #[must_use]
    pub fn foot_tracked(&self) -> &[(usize, f32)] {
        &self.foot_tracked
    }

    #[must_use]
    pub fn settle_mask(&self) -> &Tensor<1> {
        &self.settle_mask
    }

    /// Gathers per-world settle indicators `[N]` at device-resident `frames`.
    #[must_use]
    pub fn settle_mask_at_tensor(&self, frames: &Tensor<1, Int>) -> Tensor<1> {
        self.settle_mask.clone().select(0, frames.clone())
    }

    /// Gathers per-world settle indicators `[N]` at `frames`.
    pub fn settle_mask_at(&self, frames: &[u32], device: &Device) -> LabResult<Tensor<1>> {
        let ids = Self::frame_ids(frames, device)?;
        Ok(self.settle_mask_at_tensor(&ids))
    }

    #[must_use]
    pub fn pos_mask(&self) -> &Tensor<2> {
        &self.pos_mask
    }

    #[must_use]
    pub fn vel_mask(&self) -> &Tensor<2> {
        &self.vel_mask
    }

    #[must_use]
    pub fn vel_slot0(&self) -> &Tensor<2> {
        &self.vel_slot0
    }

    #[must_use]
    pub fn vel_slot1(&self) -> &Tensor<2> {
        &self.vel_slot1
    }

    #[must_use]
    pub fn has_vel_joints(&self) -> bool {
        self.has_vel_joints
    }

    #[must_use]
    pub fn model_joints(&self) -> usize {
        self.model_joints
    }

    #[must_use]
    pub fn device(&self) -> &Device {
        &self.device
    }

    #[must_use]
    pub fn noise_keys(&self) -> &Keys {
        &self.noise_keys
    }

    #[must_use]
    pub fn anchor_ori_noise(&self) -> f32 {
        self.anchor_ori_noise
    }

    #[must_use]
    pub fn sensor_noise(&self) -> &SensorNoiseCfg {
        &self.sensor_noise
    }

    fn apply_qpos_opt(&self, qpos: Tensor<2>, mirrored: Option<&Tensor<1, Int>>) -> Tensor<2> {
        match (&self.mirror_tables, mirrored) {
            (Some(tables), Some(mir)) if mir.dims() == [qpos.dims()[0]] => {
                tables.apply_qpos(qpos, mir)
            }
            _ => qpos,
        }
    }

    fn apply_qvel_opt(&self, qvel: Tensor<2>, mirrored: Option<&Tensor<1, Int>>) -> Tensor<2> {
        match (&self.mirror_tables, mirrored) {
            (Some(tables), Some(mir)) if mir.dims() == [qvel.dims()[0]] => {
                tables.apply_qvel(qvel, mir)
            }
            _ => qvel,
        }
    }

    fn apply_bodies_opt(&self, bodies: Tensor<3>, mirrored: Option<&Tensor<1, Int>>) -> Tensor<3> {
        match (&self.mirror_tables, mirrored) {
            (Some(tables), Some(mir)) if mir.dims() == [bodies.dims()[0]] => {
                tables.apply_bodies(bodies, mir)
            }
            _ => bodies,
        }
    }

    fn apply_goal_window_opt(
        &self,
        goal: Tensor<2>,
        mirrored: Option<&Tensor<1, Int>>,
    ) -> Tensor<2> {
        match (&self.mirror_tables, mirrored) {
            (Some(tables), Some(mir)) if mir.dims() == [goal.dims()[0]] => {
                tables.apply_goal_window(goal, mir)
            }
            _ => goal,
        }
    }

    /// Gathers tracked reference body kinematics `[N, B, 13]` at active `frames`.
    #[must_use]
    pub fn reference_bodies(&self, _device: &Device) -> Tensor<3> {
        self.reference_bodies_at_tensor(&self.frames_gpu)
    }

    /// Gathers tracked reference body kinematics `[N, B, 13]` at device-resident `frames`.
    #[must_use]
    pub fn reference_bodies_at_tensor(&self, frames: &Tensor<1, Int>) -> Tensor<3> {
        let raw = self.library.bodies.clone().select(0, frames.clone());
        self.apply_bodies_opt(raw, self.mirrored_gpu.as_ref())
    }

    /// Gathers tracked reference body kinematics `[N, B, 13]` at arbitrary `frames`.
    pub fn reference_bodies_at(&self, frames: &[u32], device: &Device) -> LabResult<Tensor<3>> {
        let ids = Self::frame_ids(frames, device)?;
        Ok(self.reference_bodies_at_tensor(&ids))
    }

    /// Gathers reference generalized positions `[N, nq]` at active `frames`.
    #[must_use]
    pub fn reference_qpos(&self, _device: &Device) -> Tensor<2> {
        self.reference_qpos_at_tensor(&self.frames_gpu)
    }

    /// Gathers reference generalized positions `[N, nq]` at device-resident `frames`.
    #[must_use]
    pub fn reference_qpos_at_tensor(&self, frames: &Tensor<1, Int>) -> Tensor<2> {
        let raw = self.library.qpos.clone().select(0, frames.clone());
        self.apply_qpos_opt(raw, self.mirrored_gpu.as_ref())
    }

    /// Gathers reference generalized positions `[N, nq]` at arbitrary `frames`.
    pub fn reference_qpos_at(&self, frames: &[u32], device: &Device) -> LabResult<Tensor<2>> {
        let ids = Self::frame_ids(frames, device)?;
        Ok(self.reference_qpos_at_tensor(&ids))
    }

    /// Gathers reference generalized velocities `[N, nv]` at active `frames`.
    #[must_use]
    pub fn reference_qvel(&self, _device: &Device) -> Tensor<2> {
        self.reference_qvel_at_tensor(&self.frames_gpu)
    }

    /// Gathers reference generalized velocities `[N, nv]` at device-resident `frames`.
    #[must_use]
    pub fn reference_qvel_at_tensor(&self, frames: &Tensor<1, Int>) -> Tensor<2> {
        let raw = self.library.qvel.clone().select(0, frames.clone());
        self.apply_qvel_opt(raw, self.mirrored_gpu.as_ref())
    }

    /// Gathers reference generalized velocities `[N, nv]` at arbitrary `frames`.
    pub fn reference_qvel_at(&self, frames: &[u32], device: &Device) -> LabResult<Tensor<2>> {
        let ids = Self::frame_ids(frames, device)?;
        Ok(self.reference_qvel_at_tensor(&ids))
    }

    /// Reference PD base setpoint `[N, joints]` at device-resident `frames`: position joints take
    /// `ref_q_joints`, while continuous velocity joints (wheels) take `ref_v_joints`.
    #[must_use]
    pub fn base_setpoint_at_tensor(&self, frames: &Tensor<1, Int>) -> Tensor<2> {
        let q = part(&self.reference_qpos_at_tensor(frames), 7, self.model_joints);
        if self.has_vel_joints {
            let v = part(&self.reference_qvel_at_tensor(frames), 6, self.model_joints);
            q * self.pos_mask.clone() + v * self.vel_mask.clone()
        } else {
            q
        }
    }

    /// Reference PD base setpoint `[N, joints]` at `frames`: position joints take `ref_q_joints`,
    /// while continuous velocity joints (wheels) take `ref_v_joints`.
    pub fn base_setpoint_at(&self, frames: &[u32], device: &Device) -> LabResult<Tensor<2>> {
        let ids = Self::frame_ids(frames, device)?;
        Ok(self.base_setpoint_at_tensor(&ids))
    }

    /// Four knot future reference goal frames (`[0, 3, 6, 9]`, `[N, 4 * goal_channels]`),
    /// padded at each clip's end.
    pub fn static_actor_goal(&self, _device: &Device) -> LabResult<Tensor<2>> {
        Ok(self
            .cached_static_goal
            .get_or_init(|| self.static_actor_goal_at_tensor(&self.frames_gpu))
            .clone())
    }

    /// Four knot future reference goal frames (`[0, 3, 6, 9]`, `[N, 4 * goal_channels]`)
    /// for device-resident `frames`, padded purely on-device at each clip's end.
    #[must_use]
    pub fn static_actor_goal_at_tensor(&self, frames: &Tensor<1, Int>) -> Tensor<2> {
        let gathered = if let Some(fast) = surprise_engine::gather_goal_window(
            &self.library.goal,
            &self.clip_end_table,
            frames,
            4,
            3,
        ) {
            fast
        } else {
            let [n] = frames.dims();
            let ends = self
                .clip_end_table
                .clone()
                .select(0, frames.clone())
                .unsqueeze_dim::<2>(1)
                .expand([n, 4]);
            let raw_ids = frames.clone().unsqueeze_dim::<2>(1) + self.goal_offsets.clone();
            let flat_ids = raw_ids.min_pair(ends).reshape([n * 4]);
            let goal_channels = self.library.goal.dims()[1];
            self.library
                .goal
                .clone()
                .select(0, flat_ids)
                .reshape([n, 4 * goal_channels])
        };
        self.apply_goal_window_opt(gathered, self.mirrored_gpu.as_ref())
    }

    /// Four knot future reference goal frames (`[0, 3, 6, 9]`, `[N, 4 * goal_channels]`)
    /// for explicit `frames`.
    pub fn static_actor_goal_at(&self, frames: &[u32], device: &Device) -> LabResult<Tensor<2>> {
        for &frame in frames {
            self.library.clip_end(frame).map_err(mimic_err)?;
        }
        let ids = Self::frame_ids(frames, device)?;
        Ok(self.static_actor_goal_at_tensor(&ids))
    }

    /// Extracts `(torso_pos [N, 3], torso_quat [N, 4])` from tracked bodies `[N, B, 13]`.
    #[must_use]
    pub fn torso_pose_from_bodies(&self, actual: &Tensor<3>) -> (Tensor<2>, Tensor<2>) {
        let torso = actual
            .clone()
            .slice_dim(1, self.torso_tracked..self.torso_tracked + 1)
            .squeeze_dim::<2>(1);
        (part(&torso, 0, 3), part(&torso, 3, 4))
    }

    /// Computes torso-frame anchor `[rel_pos(3), ori_6d(6)]` (`[N, 9]`) at active `frames`.
    #[must_use]
    pub fn anchor_from_torso(
        &self,
        position: Tensor<2>,
        orientation: Tensor<2>,
        device: &Device,
    ) -> Tensor<2> {
        let reference = self
            .reference_bodies(device)
            .slice_dim(1, self.torso_tracked..self.torso_tracked + 1)
            .squeeze_dim::<2>(1);
        let inv = conjugate(&orientation);
        cat(vec![
            rotate(&inv, &(part(&reference, 0, 3) - position)),
            columns(&multiply(&inv, &part(&reference, 3, 4))),
        ])
    }

    /// Computes torso-frame anchor 6D orientation (`[N, 6]`) at active `frames`, matching
    /// `part(&self.anchor_from_torso(pos, ori, device), 3, 6)` without touching `position`.
    #[must_use]
    pub fn anchor_ori_from_torso(&self, orientation: &Tensor<2>) -> Tensor<2> {
        let reference = self
            .reference_bodies_at_tensor(&self.frames_gpu)
            .slice_dim(1, self.torso_tracked..self.torso_tracked + 1)
            .squeeze_dim::<2>(1);
        let inv = conjugate(orientation);
        columns(&multiply(&inv, &part(&reference, 3, 4)))
    }

    /// Computes (and caches per [`EnvView`] step) yaw-aligned actual and reference tracked body
    /// kinematics using [`EnvView::tracked_bodies`] (100% `ForestEngine::kinematics_vjp`-compatible).
    pub fn anchor_aligned_bodies(&self, view: &EnvView<'_>) -> LabResult<AlignedBodies> {
        view.get_or_try_cache(|| {
            let target_frames = self.target_frames_tensor_for_view(view);
            let actual = view.tracked_bodies(&self.tracked_ids)?;
            let reference = self.reference_bodies_at_tensor(&target_frames);
            let (ap, aq) = (part(&actual, 0, 3), part(&actual, 3, 4));
            let (rp, rq) = (part(&reference, 0, 3), part(&reference, 3, 4));
            let av = part(&actual, 7, 3);
            let rv = part(&reference, 7, 3);
            let ti = self.torso_tracked;
            let torso = |x: &Tensor<3>| x.clone().slice_dim(1, ti..ti + 1);
            let (pa, pr) = (torso(&ap), torso(&rp));
            let (qa, qr) = (torso(&aq), torso(&rq));
            let delta = yaw(&multiply(&qa, &conjugate(&qr)));
            let origin = cat(vec![part(&pa, 0, 2), part(&pr, 2, 1)]);
            let pos = rotate(&delta, &(rp - pr.clone())) + origin;
            let rot = multiply(&delta, &rq);
            Ok(AlignedBodies {
                actual,
                reference,
                ap,
                aq,
                av,
                rv,
                pa,
                pr,
                qa,
                qr,
                delta,
                pos,
                rot,
            })
        })
    }

    /// Computes (and caches per [`EnvView`] step) `(z_err [N], tilt_err [N])` between
    /// `view.next.qpos` and the target reference frame.
    pub fn term_errors(&self, view: &EnvView<'_>) -> LabResult<(Tensor<1>, Tensor<1>)> {
        #[derive(Clone)]
        struct CachedTermErrors(Tensor<1>, Tensor<1>);
        let cached = view.get_or_try_cache(|| {
            let (z, tilt) = self.compute_term_errors(view)?;
            Ok(CachedTermErrors(z, tilt))
        })?;
        Ok((cached.0, cached.1))
    }

    fn compute_term_errors(&self, view: &EnvView<'_>) -> LabResult<(Tensor<1>, Tensor<1>)> {
        let target_frames = self.target_frames_tensor_for_view(view);
        let reference = self.reference_qpos_at_tensor(&target_frames);
        let z = (part(&view.next.qpos, 2, 1) - part(&reference, 2, 1))
            .abs()
            .squeeze_dim(1);
        let tilt = (part(&gravity(&part(&view.next.qpos, 3, 4)), 2, 1)
            - part(&gravity(&part(&reference, 3, 4)), 2, 1))
        .abs()
        .squeeze_dim(1);
        Ok((z, tilt))
    }

    /// Computes per-world signed joint tracking errors `q_actual - q_ref` (`[N, joints]`) at
    /// device-resident `frames`, masking continuous velocity joints to zero.
    #[must_use]
    pub fn joint_tracking_errors_at_tensor(
        &self,
        qpos: &Tensor<2>,
        frames: &Tensor<1, Int>,
    ) -> Tensor<2> {
        let reference = self.reference_qpos_at_tensor(frames);
        let joint_err = part(qpos, 7, self.model_joints) - part(&reference, 7, self.model_joints);
        if self.has_vel_joints {
            joint_err * self.pos_mask.clone()
        } else {
            joint_err
        }
    }

    /// Computes per-world signed joint tracking errors `q_actual - q_ref` (`[N, joints]`),
    /// masking continuous velocity joints to zero.
    pub fn joint_tracking_errors(
        &self,
        qpos: &Tensor<2>,
        frames: &[u32],
        device: &Device,
    ) -> LabResult<Tensor<2>> {
        let ids = Self::frame_ids(frames, device)?;
        Ok(self.joint_tracking_errors_at_tensor(qpos, &ids))
    }
}

impl CommandTerm for MotionCommand {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn reset_all(
        &mut self,
        num_envs: usize,
        _model: &Model,
        _mode: Mode,
        _scale: f32,
        key: Key,
        device: &Device,
    ) -> LabResult<Option<CommandResetPose>> {
        if num_envs == 0 {
            return Err(LabError::InvalidConfig {
                field: "commands.num_envs",
                reason: "MotionCommand::reset_all requires num_envs >= 1".into(),
            });
        }
        let starts_tensor = if self.starts.len() != num_envs {
            self.starts = vec![0; num_envs];
            let zeros = Tensor::zeros([num_envs], device);
            self.starts_gpu = Some(zeros.clone());
            zeros
        } else {
            for &f in &self.starts {
                self.library.clip_end(f).map_err(mimic_err)?;
            }
            match &self.starts_gpu {
                Some(t) if t.dims() == [num_envs] && t.device() == *device => t.clone(),
                _ => {
                    let t = Self::frame_ids(&self.starts, device)?;
                    self.starts_gpu = Some(t.clone());
                    t
                }
            }
        };
        let mirrored_tensor = if self.mirror_tables.is_some() {
            let m = if let Some(t) = &self.starts_mirrored_gpu
                && t.dims() == [num_envs]
                && t.device() == *device
            {
                t.clone()
            } else if let Some(flags) = &self.starts_mirrored
                && flags.len() == num_envs
            {
                let t = Self::mirror_flags_tensor(flags, device);
                self.starts_mirrored_gpu = Some(t.clone());
                t
            } else {
                Self::sample_mirror_flags(self.mirror_prob, num_envs, key, device)?
            };
            Some(m)
        } else {
            None
        };
        self.frames_gpu = starts_tensor;
        self.mirrored_gpu = mirrored_tensor;
        self.window_frame_tensors.clear();
        self.window_mirrored_tensors.clear();
        self.cached_static_goal = OnceLock::new();
        self.num_envs = num_envs;
        self.noise_keys = Keys::root(key.child(5), device).split(num_envs)?;
        let qpos = self.reference_qpos_at_tensor(&self.frames_gpu);
        let qvel = self.reference_qvel_at_tensor(&self.frames_gpu);
        Ok(Some(CommandResetPose { qpos, qvel }))
    }

    fn reset_masked(
        &mut self,
        mask: &Tensor<1, Bool>,
        done_vec: &[bool],
        _model: &Model,
        _mode: Mode,
        _scale: f32,
        key: Key,
        device: &Device,
    ) -> LabResult<Option<CommandResetPose>> {
        let [n] = mask.dims();
        if self.num_envs != n || done_vec.len() != n {
            return Err(LabError::ShapeMismatch {
                context: "MotionCommand::reset_masked",
                expected: format!("len {}", self.num_envs),
                actual: format!("mask={n}, done_vec={}", done_vec.len()),
            });
        }
        let source_tensor = if let Some(pool_gpu) = &self.reset_pool_frames_gpu
            && pool_gpu.dims() == [n]
            && pool_gpu.device() == *device
        {
            pool_gpu.clone()
        } else if let Some(pool) = &self.reset_pool_frames {
            if pool.len() != n {
                return Err(LabError::ShapeMismatch {
                    context: "MotionCommand::reset_masked starts",
                    expected: format!("len {n}"),
                    actual: format!("len {}", pool.len()),
                });
            }
            let t = Self::frame_ids(pool, device)?;
            self.reset_pool_frames_gpu = Some(t.clone());
            t
        } else if let Some(starts_gpu) = &self.starts_gpu
            && starts_gpu.dims() == [n]
            && starts_gpu.device() == *device
        {
            starts_gpu.clone()
        } else {
            if self.starts.len() != n {
                return Err(LabError::ShapeMismatch {
                    context: "MotionCommand::reset_masked starts",
                    expected: format!("len {n}"),
                    actual: format!("len {}", self.starts.len()),
                });
            }
            let t = Self::frame_ids(&self.starts, device)?;
            self.starts_gpu = Some(t.clone());
            t
        };
        let source_mirrored = if self.mirror_tables.is_some() {
            let m = if let Some(pool_gpu) = &self.reset_pool_mirrored_gpu
                && pool_gpu.dims() == [n]
                && pool_gpu.device() == *device
            {
                pool_gpu.clone()
            } else if let Some(pool) = &self.reset_pool_mirrored
                && pool.len() == n
            {
                let t = Self::mirror_flags_tensor(pool, device);
                self.reset_pool_mirrored_gpu = Some(t.clone());
                t
            } else if let Some(starts_gpu) = &self.starts_mirrored_gpu
                && starts_gpu.dims() == [n]
                && starts_gpu.device() == *device
            {
                starts_gpu.clone()
            } else if let Some(starts) = &self.starts_mirrored
                && starts.len() == n
            {
                let t = Self::mirror_flags_tensor(starts, device);
                self.starts_mirrored_gpu = Some(t.clone());
                t
            } else {
                Self::sample_mirror_flags(self.mirror_prob, n, key, device)?
            };
            Some(m)
        } else {
            None
        };
        self.frames_gpu = self
            .frames_gpu
            .clone()
            .mask_where(mask.clone(), source_tensor.clone());
        if let Some(src_m) = &source_mirrored {
            self.mirrored_gpu = Some(match &self.mirrored_gpu {
                Some(cur) if cur.dims() == [n] => {
                    cur.clone().mask_where(mask.clone(), src_m.clone())
                }
                _ => src_m.clone(),
            });
        }
        self.cached_static_goal = OnceLock::new();
        let fresh_keys = Keys::root(key.child(5), device).split(n)?;
        self.noise_keys = self.noise_keys.replace(mask.clone(), &fresh_keys);
        let qpos_raw = self.library.qpos.clone().select(0, source_tensor.clone());
        let qvel_raw = self.library.qvel.clone().select(0, source_tensor);
        let qpos = self.apply_qpos_opt(qpos_raw, source_mirrored.as_ref());
        let qvel = self.apply_qvel_opt(qvel_raw, source_mirrored.as_ref());
        Ok(Some(CommandResetPose { qpos, qvel }))
    }

    fn step(
        &mut self,
        _done: &Tensor<1, Bool>,
        mode: Mode,
        _scale: f32,
        _key: Key,
        _device: &Device,
    ) -> LabResult<()> {
        if mode == Mode::Train {
            self.window_frame_tensors.push(self.frames_gpu.clone());
            if let Some(mir) = &self.mirrored_gpu {
                self.window_mirrored_tensors.push(mir.clone());
            }
        }
        self.frames_gpu = self.next_frames_tensor();
        self.cached_static_goal = OnceLock::new();
        self.noise_keys = self.noise_keys.child(0)?;
        Ok(())
    }

    fn snapshot(&self) -> CommandSnapshot {
        Box::new(MotionCommandSnapshot {
            frames_gpu: self.frames_gpu.clone(),
            mirrored_gpu: self.mirrored_gpu.clone(),
            num_envs: self.num_envs,
            noise_keys: self.noise_keys.clone(),
        })
    }

    fn clone_with_snapshot(&self, snapshot: &CommandSnapshot) -> LabResult<Box<dyn CommandTerm>> {
        let snap = snapshot
            .downcast_ref::<MotionCommandSnapshot>()
            .ok_or_else(|| LabError::InvalidConfig {
                field: "commands.snapshot",
                reason: "invalid MotionCommand snapshot type".into(),
            })?;
        Ok(Box::new(Self {
            library: Arc::clone(&self.library),
            frames_gpu: snap.frames_gpu.clone(),
            mirrored_gpu: snap.mirrored_gpu.clone(),
            mirror_prob: self.mirror_prob,
            mirror_tables: self.mirror_tables.clone(),
            sampling: self.sampling.clone(),
            num_envs: snap.num_envs,
            clip_end_table: self.clip_end_table.clone(),
            goal_offsets: self.goal_offsets.clone(),
            cached_static_goal: OnceLock::new(),
            starts: self.starts.clone(),
            starts_gpu: self.starts_gpu.clone(),
            starts_mirrored: self.starts_mirrored.clone(),
            starts_mirrored_gpu: self.starts_mirrored_gpu.clone(),
            window_frame_tensors: Vec::new(),
            window_mirrored_tensors: Vec::new(),
            reset_pool_frames: self.reset_pool_frames.clone(),
            reset_pool_frames_gpu: self.reset_pool_frames_gpu.clone(),
            reset_pool_mirrored: self.reset_pool_mirrored.clone(),
            reset_pool_mirrored_gpu: self.reset_pool_mirrored_gpu.clone(),
            tracked_ids: self.tracked_ids.clone(),
            torso_tracked: self.torso_tracked,
            pelvis_tracked: self.pelvis_tracked,
            foot_tracked: self.foot_tracked.clone(),
            settle_mask: self.settle_mask.clone(),
            noise_keys: snap.noise_keys.clone(),
            anchor_ori_noise: self.anchor_ori_noise,
            sensor_noise: self.sensor_noise,
            device: self.device.clone(),
            model_joints: self.model_joints,
            vel_mask: self.vel_mask.clone(),
            pos_mask: self.pos_mask.clone(),
            vel_slot0: self.vel_slot0.clone(),
            vel_slot1: self.vel_slot1.clone(),
            has_vel_joints: self.has_vel_joints,
        }))
    }

    fn supports_gpu_splice(&self) -> bool {
        true
    }

    fn splice_from_snapshot(
        &mut self,
        mask: &Tensor<1, Bool>,
        snapshot: &CommandSnapshot,
        _device: &Device,
    ) -> LabResult<bool> {
        let snap = snapshot
            .downcast_ref::<MotionCommandSnapshot>()
            .ok_or_else(|| LabError::InvalidConfig {
                field: "commands.snapshot",
                reason: "invalid MotionCommand snapshot type".into(),
            })?;
        let [n] = mask.dims();
        if self.num_envs != n
            || snap.num_envs != n
            || self.frames_gpu.dims() != [n]
            || snap.frames_gpu.dims() != [n]
        {
            return Err(LabError::ShapeMismatch {
                context: "MotionCommand::splice_from_snapshot",
                expected: format!("[{n}]"),
                actual: format!(
                    "cur={:?} (num_envs={}), snap={:?} (num_envs={})",
                    self.frames_gpu.dims(),
                    self.num_envs,
                    snap.frames_gpu.dims(),
                    snap.num_envs
                ),
            });
        }
        self.frames_gpu = self
            .frames_gpu
            .clone()
            .mask_where(mask.clone(), snap.frames_gpu.clone());
        match (&self.mirrored_gpu, &snap.mirrored_gpu) {
            (Some(cur), Some(src)) if cur.dims() == [n] && src.dims() == [n] => {
                self.mirrored_gpu = Some(cur.clone().mask_where(mask.clone(), src.clone()));
            }
            (None, Some(src)) if src.dims() == [n] => {
                self.mirrored_gpu = Some(src.clone());
            }
            _ => {}
        }
        self.cached_static_goal = OnceLock::new();
        self.noise_keys = self.noise_keys.replace(mask.clone(), &snap.noise_keys);
        Ok(true)
    }

    fn record_metrics(
        &self,
        state: &EnvState,
        active_mask: Option<&Tensor<1, Bool>>,
        metrics: &MetricsManager,
        deferred: &mut DeferredMetrics,
    ) {
        if !metrics.tracks_tracking_stats() {
            return;
        }
        if self.num_envs != state.num_envs() {
            return;
        }
        let target_frames = self.next_frames_tensor();
        let jerr = self
            .joint_tracking_errors_at_tensor(&state.qpos, &target_frames)
            .inner();
        let jerr_abs = jerr.clone().abs().mean_dim(1).squeeze_dim::<1>(1);
        let jerr_signed = jerr.mean_dim(1).squeeze_dim::<1>(1);
        let stacked: Tensor<2> = Tensor::stack(vec![jerr_abs, jerr_signed], 0);
        let means = masked_mean_rows(&stacked, active_mask);
        deferred.record_mean_batch(
            vec![
                "tracking/joint_abs_err".into(),
                "tracking/joint_signed_err".into(),
            ],
            means,
        );
    }
}

/// Default motion-tracking [`BaseController`] supplying the next reference frame's joint
/// setpoints (`ref_q_joints` for position joints, `ref_v_joints` for velocity joints) so the
/// policy predicts residual corrections on top of the reference clip.
#[derive(Clone)]
pub struct MotionReferenceBaseController {
    base_ctrl: Option<Tensor<2>>,
    model_offset: Tensor<2>,
}

impl MotionReferenceBaseController {
    /// Creates a new [`MotionReferenceBaseController`] bound to `model` on `device`.
    #[must_use]
    pub fn new(model: &Model, device: &Device) -> Self {
        Self {
            base_ctrl: None,
            model_offset: param_row(&model.offset, device),
        }
    }

    fn compute_ctrl(
        &self,
        num_envs: usize,
        commands: &CommandManager,
        _device: &Device,
    ) -> LabResult<Tensor<2>> {
        if let Some((_, cmd)) = commands.first_of_type::<MotionCommand>() {
            let next_frames = cmd.next_frames_tensor();
            Ok(cmd.base_setpoint_at_tensor(&next_frames).inner())
        } else {
            Ok(self.model_offset.clone().repeat_dim(0, num_envs).inner())
        }
    }
}

impl BaseController for MotionReferenceBaseController {
    fn reset_all(
        &mut self,
        qpos: &Tensor<2>,
        _qvel: &Tensor<2>,
        commands: &CommandManager,
        device: &Device,
    ) -> LabResult<Tensor<2>> {
        let ctrl = self.compute_ctrl(qpos.dims()[0], commands, device)?;
        self.base_ctrl = Some(ctrl.clone());
        Ok(ctrl)
    }

    fn reset_masked(
        &mut self,
        _mask: &Tensor<1, Bool>,
        _done_vec: &[bool],
        qpos: &Tensor<2>,
        _qvel: &Tensor<2>,
        commands: &CommandManager,
        device: &Device,
    ) -> LabResult<Tensor<2>> {
        let ctrl = self.compute_ctrl(qpos.dims()[0], commands, device)?;
        self.base_ctrl = Some(ctrl.clone());
        Ok(ctrl)
    }

    fn step(
        &mut self,
        qpos: &Tensor<2>,
        _qvel: &Tensor<2>,
        commands: &CommandManager,
        device: &Device,
    ) -> LabResult<Tensor<2>> {
        let ctrl = self.compute_ctrl(qpos.dims()[0], commands, device)?;
        self.base_ctrl = Some(ctrl.clone());
        Ok(ctrl)
    }

    fn current_base_ctrl(&self) -> Option<&Tensor<2>> {
        self.base_ctrl.as_ref()
    }

    fn snapshot(&self) -> CommandSnapshot {
        Box::new(self.base_ctrl.as_ref().map(|t| t.clone().inner()))
    }

    fn clone_with_snapshot(&self, snap: &CommandSnapshot) -> LabResult<Box<dyn BaseController>> {
        let base_ctrl =
            snap.downcast_ref::<Option<Tensor<2>>>()
                .ok_or_else(|| LabError::InvalidConfig {
                    field: "base_controller.snapshot",
                    reason: "invalid MotionReferenceBaseController snapshot type".into(),
                })?;
        Ok(Box::new(Self {
            base_ctrl: base_ctrl.clone(),
            model_offset: self.model_offset.clone(),
        }))
    }

    fn supports_gpu_splice(&self) -> bool {
        true
    }

    fn splice_from_snapshot(
        &mut self,
        mask: &Tensor<1, Bool>,
        snap: &CommandSnapshot,
        _device: &Device,
    ) -> LabResult<bool> {
        let pool_ctrl =
            snap.downcast_ref::<Option<Tensor<2>>>()
                .ok_or_else(|| LabError::InvalidConfig {
                    field: "base_controller.snapshot",
                    reason: "invalid MotionReferenceBaseController snapshot type".into(),
                })?;
        match (&self.base_ctrl, pool_ctrl) {
            (Some(cur), Some(fresh)) => {
                let [n, d] = cur.dims();
                let m = mask.clone().unsqueeze_dim::<2>(1).expand([n, d]);
                self.base_ctrl = Some(cur.clone().mask_where(m, fresh.clone()));
            }
            (None, Some(fresh)) => {
                self.base_ctrl = Some(fresh.clone());
            }
            _ => {}
        }
        Ok(true)
    }
}

/// Builds a declarative [`CommandTermCfg`] for [`MotionCommand`] (`"mimic::motion"`).
#[must_use]
pub fn motion(name: impl Into<String>, params: MotionCommandParams) -> CommandTermCfg {
    let raw = serde_json::to_value(&params).unwrap_or(serde_json::Value::Null);
    CommandTermCfg::new(name, FUNC_MOTION, canonical_params(raw))
}

pub(crate) fn register_terms() {
    register_command_term(
        FUNC_MOTION,
        CommandFactory {
            validate: |raw| {
                let p: MotionCommandParams = parse_params(FUNC_MOTION, raw)?;
                p.validate()
            },
            compile: Arc::new(|ctx, raw| {
                let p: MotionCommandParams = parse_params(FUNC_MOTION, raw)?;
                let library = ctx.extra_arc::<MotionLibrary>(EXTRA_MOTION_LIBRARY)?;
                Ok(Box::new(MotionCommand::new(
                    library, ctx.model, &p, ctx.device,
                )?))
            }),
        },
    );
}
