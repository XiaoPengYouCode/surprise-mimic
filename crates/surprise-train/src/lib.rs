//! Training, evaluation, and recording on the unified Surprise Lab runtime.

pub mod checkpoint;
mod continuation;
pub mod error;
pub mod on_policy_runner;
mod probe_random;
pub mod registry;
pub mod sampler;
pub mod signal;
pub mod sim_engine;
pub mod tracker;

pub use error::{Error, Result};
pub use tracker::{TrackerConfig, TrackerMode};

use crate::registry::{RunnerCfg, RunnerOverrides};
use crate::sim_engine::SimEngine;
use burn::tensor::Device;
use std::{
    fs,
    path::{Path, PathBuf},
    sync::Arc,
};
use surprise_engine::ForestEngine;
use surprise_lab::assets::{Model, RobotSpec};
use surprise_lab::envs::mdp::observations::{
    FUNC_RAY_CASTER_CAMERA_DEPTH, RayCasterCameraDepthParams,
};
use surprise_lab::envs::{
    EnvBuildOptions, ManagerBasedRlEnv, ManagerBasedRlEnvCfg, Mode, PhysicsBackend, VecEnv,
};
use surprise_lab::managers::CustomTerms;
use surprise_lab::terrains::{GeneratedTerrain, TerrainGeometry};
use surprise_layout::Layout;
use surprise_mimic::base_policy::BeniOnnxBase;
use surprise_mimic::motion::MotionLibrary;
use surprise_mimic::tracking_env_cfg::build_mimic_env_options;
use surprise_model::{BoxTerrainData, EngineModel, GeomType, HFieldData, RobotProfile};
use surprise_po::{ActionKind, ActionLayout, PolicySpec};

/// Robot and task selection for training, evaluation, and recording.
#[derive(Clone, Copy, Debug, Default)]
pub struct RobotConfig<'a> {
    /// Registered Surprise Lab task ID (e.g., `Surprise-Mimic-Unitree-G1-Grounded-v0`).
    /// When omitted, defaults to `Surprise-Mimic-Beni-Stunts-v0` for `beni`,
    /// `Surprise-Velocity-SerialLeg-v0` for `serialleg`,
    /// `Surprise-Mimic-Robo-Party-RP1-Grounded-v0` for `rp1`, and
    /// `Surprise-Mimic-Unitree-G1-Grounded-v0` otherwise.
    pub task: Option<&'a str>,
    /// Robot identifier (`"g1"` by default, or any robot id matching `model_json`).
    pub robot: Option<&'a str>,
    /// Optional path to an exported [`EngineModel`] JSON file (`OUT.json`).
    pub model_json: Option<&'a Path>,
    /// Optional path to a declarative per-robot TOML profile (`configs/robots/<id>.toml`).
    pub robot_config: Option<&'a Path>,
    /// Optional path to a pretrained upright base policy ONNX file (e.g. Open-Beni `policy.onnx`)
    /// used for Residual RL.
    pub base_policy: Option<&'a Path>,
    /// Optional runner/policy overrides (`--recurrent-hidden`, `--obs-norm`, `--actor-hidden`, `--critic-hidden`).
    pub runner_overrides: RunnerOverrides,
}

impl RobotConfig<'_> {
    #[must_use]
    pub fn robot_name(&self) -> &str {
        self.robot.unwrap_or("g1")
    }
}

/// Derives the [`PolicySpec`] directly from a compiled [`ManagerBasedRlEnv`]'s observation
/// groups and action dimensions:
/// - Dual-stream `MimicDualStream` when both `"history"` and `"goal"` groups exist.
/// - Single-stream `FeedForward` or `Recurrent` (honoring `runner_cfg`) using `"policy"`.
pub(crate) fn policy_spec_for_env<B: PhysicsBackend>(
    env: &ManagerBasedRlEnv<B>,
    runner_cfg: &RunnerCfg,
) -> Result<PolicySpec> {
    let critic_dim = env
        .obs()
        .group("critic")
        .ok_or_else(|| {
            Error::Invalid("environment missing required `critic` observation group".into())
        })?
        .total_dim;
    let act_dim = env.action_spec().dim;
    if let (Some(history), Some(goal)) = (env.obs().group("history"), env.obs().group("goal")) {
        Ok(PolicySpec::mimic(
            history.total_dim,
            goal.total_dim,
            critic_dim,
            act_dim,
        ))
    } else {
        let policy_group = env.obs().group("policy").ok_or_else(|| {
            Error::Invalid(
                "environment must define either (`history`, `goal`) or `policy` observation group"
                    .into(),
            )
        })?;
        let policy_dim = policy_group.total_dim;
        let spec = runner_cfg.policy_spec(policy_dim, critic_dim, act_dim);
        if let Some(latent_dim) = runner_cfg.depth_latent_dim.filter(|&d| d > 0) {
            if runner_cfg.recurrent_hidden.unwrap_or(0) == 0 {
                return Err(Error::Invalid(
                    "depth_latent_dim requires recurrent_hidden > 0 (pass --depth-latent 0 to disable the depth CNN)".into(),
                ));
            }
            let policy_group_cfg = env.env_cfg().observations.group("policy").ok_or_else(|| {
                Error::Invalid("environment config missing `policy` observation group".into())
            })?;
            if policy_group_cfg.history_len != 1 || policy_group.history_len != 1 {
                return Err(Error::Invalid(format!(
                    "depth CNN requires `policy` history_len == 1 (got cfg={}, compiled={})",
                    policy_group_cfg.history_len, policy_group.history_len
                )));
            }
            let depth_indices: Vec<usize> = policy_group_cfg
                .terms
                .iter()
                .enumerate()
                .filter_map(|(idx, term)| {
                    (term.func == FUNC_RAY_CASTER_CAMERA_DEPTH).then_some(idx)
                })
                .collect();
            if depth_indices.len() != 1 {
                return Err(Error::Invalid(format!(
                    "depth CNN requires exactly 1 `{FUNC_RAY_CASTER_CAMERA_DEPTH}` term in `policy` (found {})",
                    depth_indices.len()
                )));
            }
            let depth_idx = depth_indices[0];
            if depth_idx + 1 != policy_group_cfg.terms.len()
                || policy_group.terms.len() != policy_group_cfg.terms.len()
            {
                return Err(Error::Invalid(format!(
                    "`{FUNC_RAY_CASTER_CAMERA_DEPTH}` must be the last term in `policy` observation group"
                )));
            }
            let depth_term = &policy_group_cfg.terms[depth_idx];
            let params: RayCasterCameraDepthParams =
                serde_json::from_value(depth_term.params.clone()).map_err(|e| {
                    Error::Invalid(format!(
                        "invalid `{FUNC_RAY_CASTER_CAMERA_DEPTH}` params: {e}"
                    ))
                })?;
            let [h, w] = env
                .sensors()
                .ray_caster_camera_shape(params.sensor.as_deref())
                .ok_or_else(|| {
                    Error::Invalid(format!(
                        "missing ray_caster_camera sensor {:?} for depth CNN",
                        params.sensor
                    ))
                })?;
            if h < 4 || w < 4 {
                return Err(Error::Invalid(format!(
                    "invalid depth image shape [{h}, {w}] for depth CNN (expected >= 4x4)"
                )));
            }
            let depth_dim = h
                .checked_mul(w)
                .ok_or_else(|| Error::Invalid("depth image dimensions overflow".into()))?;
            if policy_group.terms.last().map(|t| t.dim) != Some(depth_dim) {
                return Err(Error::Invalid(format!(
                    "compiled trailing `policy` obs dim {:?} does not match depth image dim {depth_dim} ({h}x{w})",
                    policy_group.terms.last().map(|t| t.dim)
                )));
            }
            if depth_dim >= policy_dim {
                return Err(Error::Invalid(format!(
                    "depth image dim {depth_dim} ({h}x{w}) must be < policy obs dim {policy_dim}"
                )));
            }
            return Ok(spec.with_depth_cnn(h, w, latent_dim));
        }
        Ok(spec)
    }
}

fn action_layout_from_parts(
    vel_flags: &[bool],
    scales: &[f64],
    model: &Model,
) -> Result<ActionLayout> {
    let kinds: Vec<ActionKind> = vel_flags
        .iter()
        .map(|&is_vel| {
            if is_vel {
                ActionKind::Velocity
            } else {
                ActionKind::Position
            }
        })
        .collect();
    Ok(ActionLayout::from_kinds_and_scales(
        &kinds,
        scales,
        model.position_step_delta,
        model.velocity_step_delta,
    )?)
}

/// Derives the SurprisePO [`ActionLayout`] directly from a compiled [`ManagerBasedRlEnv`].
pub(crate) fn action_layout_for_env<B: PhysicsBackend>(
    env: &ManagerBasedRlEnv<B>,
) -> Result<ActionLayout> {
    action_layout_from_parts(
        env.action_velocity_flags(),
        env.action_scales(),
        env.model(),
    )
}

const DEFAULT_CONTROL_DT: f64 = 0.02;

fn normalize_control_substeps(model: &mut EngineModel, control_dt: f64) -> Result<()> {
    let dt = model.options.timestep;
    if !dt.is_finite() || dt <= 0.0 {
        return Err(Error::Invalid(format!("invalid model timestep {dt}")));
    }
    if !control_dt.is_finite() || control_dt <= 0.0 {
        return Err(Error::Invalid(format!(
            "invalid environment control_dt {control_dt}"
        )));
    }
    let expected = (control_dt / dt).round().max(1.0) as usize;
    if (dt * model.substeps_per_control_step as f64 - control_dt).abs() > 1e-4 {
        model.substeps_per_control_step = expected;
    }
    Ok(())
}

fn find_workspace_path(rel: &Path) -> Option<PathBuf> {
    if rel.exists() {
        return Some(rel.to_path_buf());
    }
    let ws = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(rel);
    ws.exists().then_some(ws)
}

fn load_engine_model_raw(robot: RobotConfig<'_>) -> Result<EngineModel> {
    let model: EngineModel = if let Some(path) = robot.model_json {
        let text = fs::read_to_string(path)
            .map_err(|source| Error::file("reading robot model", path, source))?;
        let mut model: EngineModel = serde_json::from_str(&text)?;
        if let Some(name) = robot.robot {
            model.robot = name.to_owned();
        }
        model
    } else {
        let name = robot.robot_name();
        let canonical = surprise_model::preset(name).map_or(name, |p| p.id);
        let rel_cached = Path::new("runs/models").join(format!("{canonical}.json"));
        if let Some(cached) = find_workspace_path(&rel_cached).filter(|p| p.is_file()) {
            let text = fs::read_to_string(&cached)
                .map_err(|source| Error::file("reading cached robot model", &cached, source))?;
            serde_json::from_str(&text)?
        } else if cfg!(feature = "mujoco")
            && let Some(assets_root) = find_workspace_path(Path::new("assets/robots"))
        {
            surprise_model::export_known_robot(canonical, &assets_root)?
        } else {
            return Err(Error::Invalid(format!(
                "robot {name:?} requires --model PATH or a cached runs/models/{canonical}.json (generate via `cargo x export --robot {canonical}` with --features mujoco)"
            )));
        }
    };
    Ok(model)
}

/// Export one or all known humanoid robots (`g1`, `rp1`, `rpo`, `dr02_std`, `dr02_pro`,
/// `a3`, `pm01`) into `output_dir` as `<id>.json` and `<id>.xml`.
pub fn export_robots(robot: &str, assets_root: &Path, output_dir: &Path) -> Result<Vec<String>> {
    fs::create_dir_all(output_dir)?;
    let targets: Vec<&str> = if robot.eq_ignore_ascii_case("all") {
        surprise_model::KNOWN_ROBOTS.to_vec()
    } else {
        let p = surprise_model::preset(robot).ok_or_else(|| {
            Error::Invalid(format!(
                "unknown robot {robot:?}; expected \"all\" or one of {:?}",
                surprise_model::KNOWN_ROBOTS
            ))
        })?;
        vec![p.id]
    };
    let mut exported = Vec::with_capacity(targets.len());
    for id in targets {
        let model = surprise_model::export_known_robot(id, assets_root)?;
        let json = serde_json::to_string_pretty(&model)?;
        let xml = model.to_mjcf_xml();
        let json_path = output_dir.join(format!("{id}.json"));
        let xml_path = output_dir.join(format!("{id}.xml"));
        fs::write(&json_path, json)
            .map_err(|source| Error::file("writing exported JSON", &json_path, source))?;
        fs::write(&xml_path, xml)
            .map_err(|source| Error::file("writing exported XML", &xml_path, source))?;
        exported.push(format!(
            "{id} ({} DoF, nb={}, npair={}, foot_pairs={})",
            model.nu(),
            model.nbody(),
            model.npair(),
            model.foot_pairs.len()
        ));
    }
    Ok(exported)
}

fn load_robot_profile(robot: RobotConfig<'_>, model: &EngineModel) -> Result<Option<RobotProfile>> {
    if let Some(path) = robot.robot_config {
        Ok(Some(RobotProfile::load_from_path(path)?))
    } else {
        Ok(RobotProfile::load_for_robot(&model.robot)?)
    }
}

/// Generate a standalone compilable per-model Rust/CubeCL solver module (`*.rs`).
pub fn codegen_solver(robot: RobotConfig<'_>, output: &Path) -> Result<String> {
    let mut model = load_engine_model_raw(robot)?;
    normalize_control_substeps(&mut model, DEFAULT_CONTROL_DT)?;
    let profile = load_robot_profile(robot, &model)?;
    let com_body = if let Some(p) = &profile {
        p.robot.com_body.as_str()
    } else {
        default_com_body(&model)?
    };
    let layout = Layout::from_model(&model, com_body)?;
    let src = surprise_codegen::emit_cubecl_solver_module(&model, &layout);
    if let Some(parent) = output.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    fs::write(output, &src)
        .map_err(|source| Error::file("writing generated CubeCL solver", output, source))?;
    Ok(format!(
        "{} (nb={}, nv={}, nnz={}, bytes={})",
        model.robot,
        layout.topology.body_count(),
        layout.nv,
        layout.sparse_pattern().nnz(),
        src.len()
    ))
}

fn default_com_body(model: &EngineModel) -> Result<&str> {
    let preferred = [
        "torso_link",
        "torso",
        "trunk",
        "chest",
        "base_link",
        "pelvis",
    ];
    for candidate in preferred {
        if let Some(body) = model
            .bodies
            .iter()
            .skip(1)
            .find(|b| b.name.split('/').next_back() == Some(candidate))
        {
            return Ok(body.name.split('/').next_back().unwrap_or(&body.name));
        }
    }
    if let Some(body) = model.bodies.iter().skip(1).find(|b| {
        let lower = b.name.to_lowercase();
        lower.contains("torso") || lower.contains("trunk") || lower.contains("chest")
    }) {
        return Ok(body.name.split('/').next_back().unwrap_or(&body.name));
    }
    if let Some(shoulder) = model
        .bodies
        .iter()
        .skip(1)
        .find(|b| b.name.to_lowercase().contains("shoulder"))
        && let Some(parent) = model.bodies.get(shoulder.parent)
        && shoulder.parent > 0
    {
        return Ok(parent.name.split('/').next_back().unwrap_or(&parent.name));
    }
    model
        .bodies
        .get(1)
        .map(|b| b.name.split('/').next_back().unwrap_or(&b.name))
        .ok_or_else(|| Error::Invalid("EngineModel has no movable root body".into()))
}

struct SharedRuntime {
    device: Device,
    engine_model: EngineModel,
    env_cfg: ManagerBasedRlEnvCfg,
    forest: Arc<ForestEngine>,
    model: Model,
}

fn build_shared_runtime(
    robot: RobotConfig<'_>,
    env_cfg: ManagerBasedRlEnvCfg,
    play: bool,
) -> Result<SharedRuntime> {
    if !cfg!(target_os = "macos") {
        return Err(Error::Invalid(
            "Differentiable physics requires an Apple Metal GPU".into(),
        ));
    }
    let device = ForestEngine::default_device()?;
    let mut engine_model = load_engine_model_raw(robot)?;
    let profile = load_robot_profile(robot, &engine_model)?;
    let mut env_cfg = if play { env_cfg.into_play() } else { env_cfg };
    // Re-apply explicit CLI/programmatic env overrides (e.g. `--mirror` on evaluate/record)
    // after `into_play()` strips training-only defaults.
    robot.runner_overrides.apply_env(&mut env_cfg)?;
    normalize_control_substeps(&mut engine_model, env_cfg.sim.control_dt)?;
    if let Some(terrain) = env_cfg.terrain.generate()? {
        inject_terrain(&mut engine_model, &terrain)?;
    }
    if let Some(p) = &profile {
        p.apply_cameras_to_model(&mut engine_model)?;
    }
    let com_body = if let Some(p) = &profile {
        p.robot.com_body.as_str()
    } else {
        default_com_body(&engine_model)?
    };
    let layout = Layout::from_model(&engine_model, com_body)?;
    let forest = Arc::new(ForestEngine::from_model(&device, &engine_model, &layout)?);
    let base = RobotSpec::from_engine_model(&engine_model, &layout, &[])?;
    let spec = if let Some(p) = &profile {
        base.with_profile(p)?
    } else {
        base
    };
    let model = Model::from_spec(&spec)?;
    Ok(SharedRuntime {
        device,
        engine_model,
        env_cfg,
        forest,
        model,
    })
}

/// Builds the single unified [`ManagerBasedRlEnv<SimEngine>`] for any registered task
/// (motion-tracking, velocity locomotion, jump, stand-up, RMA, or custom user tasks),
/// also returning any loaded residual [`BeniOnnxBase`] handle for lightweight probe/eval reuse.
pub(crate) struct MotionEvalRuntime {
    pub(crate) device: Device,
    shared: SharedRuntime,
    pub(crate) library: Arc<MotionLibrary>,
    base_policy: Option<Arc<BeniOnnxBase>>,
}

impl MotionEvalRuntime {
    pub(crate) fn build_env(
        self,
        num_envs: usize,
        seed: u64,
        custom: CustomTerms,
    ) -> Result<(Device, ManagerBasedRlEnv<SimEngine>, Arc<MotionLibrary>)> {
        let mut options = build_mimic_env_options(
            Arc::clone(&self.library),
            &self.shared.model,
            &self.device,
            self.base_policy,
            Some(self.shared.forest.clone()),
        )?;
        options.custom = custom;
        let env = ManagerBasedRlEnv::with_options(
            SimEngine::new(self.shared.forest),
            self.shared.model,
            self.shared.env_cfg,
            num_envs,
            Mode::Eval,
            seed,
            &self.device,
            options,
        )?;
        Ok((self.device, env, self.library))
    }
}

pub(crate) fn load_motion_eval_runtime(
    data: Option<&Path>,
    robot: RobotConfig<'_>,
    env_cfg: ManagerBasedRlEnvCfg,
) -> Result<MotionEvalRuntime> {
    registry::ensure_plugins_registered();
    let shared = build_shared_runtime(robot, env_cfg, true)?;
    let data_dir = data.ok_or_else(|| {
        Error::Invalid(format!(
            "motion-tracking task `{}` requires a motion data directory (--data)",
            shared.env_cfg.task_id
        ))
    })?;
    let library = Arc::new(MotionLibrary::load_for_model(
        data_dir,
        &shared.model,
        &shared.device,
    )?);
    let base_policy = if let Some(onnx_path) = robot.base_policy {
        Some(Arc::new(BeniOnnxBase::load(
            onnx_path,
            &shared.model,
            &shared.engine_model,
            &shared.device,
        )?))
    } else {
        None
    };
    let device = shared.device.clone();
    Ok(MotionEvalRuntime {
        device,
        shared,
        library,
        base_policy,
    })
}

pub(crate) fn build_env_runtime_with_base(
    data: Option<&Path>,
    robot: RobotConfig<'_>,
    env_cfg: ManagerBasedRlEnvCfg,
    num_envs: usize,
    mode: Mode,
    seed: u64,
    custom: CustomTerms,
) -> Result<(
    Device,
    ManagerBasedRlEnv<SimEngine>,
    Option<Arc<BeniOnnxBase>>,
)> {
    registry::ensure_plugins_registered();
    let play = mode == Mode::Eval;
    let shared = build_shared_runtime(robot, env_cfg, play)?;
    let (options, base_policy) = if registry::is_motion_tracking_cfg(&shared.env_cfg) {
        let data_dir = data.ok_or_else(|| {
            Error::Invalid(format!(
                "motion-tracking task `{}` requires a motion data directory (--data)",
                shared.env_cfg.task_id
            ))
        })?;
        let library = MotionLibrary::load_for_model(data_dir, &shared.model, &shared.device)?;
        let base_policy = if let Some(onnx_path) = robot.base_policy {
            Some(Arc::new(BeniOnnxBase::load(
                onnx_path,
                &shared.model,
                &shared.engine_model,
                &shared.device,
            )?))
        } else {
            None
        };
        let mut options = build_mimic_env_options(
            Arc::new(library),
            &shared.model,
            &shared.device,
            base_policy.clone(),
            Some(shared.forest.clone()),
        )?;
        options.custom = custom;
        (options, base_policy)
    } else {
        (
            EnvBuildOptions {
                forest: Some(shared.forest.clone()),
                custom,
                ..EnvBuildOptions::default()
            },
            None,
        )
    };
    let device = shared.device;
    let env = ManagerBasedRlEnv::with_options(
        SimEngine::new(shared.forest),
        shared.model,
        shared.env_cfg,
        num_envs,
        mode,
        seed,
        &device,
        options,
    )?;
    Ok((device, env, base_policy))
}

/// Builds the single unified [`ManagerBasedRlEnv<SimEngine>`] for any registered task.
pub(crate) fn build_env_runtime(
    data: Option<&Path>,
    robot: RobotConfig<'_>,
    env_cfg: ManagerBasedRlEnvCfg,
    num_envs: usize,
    mode: Mode,
    seed: u64,
    custom: CustomTerms,
) -> Result<(Device, ManagerBasedRlEnv<SimEngine>)> {
    let (device, env, _) =
        build_env_runtime_with_base(data, robot, env_cfg, num_envs, mode, seed, custom)?;
    Ok((device, env))
}

fn inject_terrain(model: &mut EngineModel, terrain: &GeneratedTerrain) -> Result<()> {
    let floor = model
        .geoms
        .iter_mut()
        .find(|g| g.body == 0 && g.kind == GeomType::Plane)
        .ok_or_else(|| {
            Error::Invalid("cannot inject terrain: model has no world Plane floor".into())
        })?;
    match &terrain.geometry {
        TerrainGeometry::HeightField {
            nrow,
            ncol,
            size,
            pos,
            data,
        } => {
            let hf_id = model.hfields.len();
            model.hfields.push(HFieldData {
                name: "terrain_hfield".into(),
                nrow: *nrow,
                ncol: *ncol,
                size: *size,
                data: data.iter().map(|&v| f64::from(v)).collect(),
            });
            floor.kind = GeomType::Hfield;
            floor.dataid = i32::try_from(hf_id)?;
            floor.pos = *pos;
            floor.quat = [1.0, 0.0, 0.0, 0.0];
            floor.size = [size[0], size[1], size[2]];
        }
        TerrainGeometry::Boxes {
            boxes,
            half_extents_xy,
            min_z,
            max_z,
            ..
        } => {
            let bt_id = model.box_terrains.len();
            let aabbs: Vec<[f64; 6]> = boxes.iter().map(|b| b.to_aabb()).collect();
            model.box_terrains.push(BoxTerrainData::from_aabbs(
                "terrain_boxes",
                aabbs,
                0.5,
                min_z - 0.5,
            ));
            floor.kind = GeomType::BoxTerrain;
            floor.dataid = i32::try_from(bt_id)?;
            floor.pos = [0.0, 0.0, 0.0];
            floor.quat = [1.0, 0.0, 0.0, 0.0];
            floor.size = [
                half_extents_xy[0],
                half_extents_xy[1],
                (max_z - min_z).max(1.0),
            ];
        }
    }
    Ok(())
}
