//! Data preparation, training and evaluation for multi-robot motion tracking.

mod error;
pub use error::{Error, Result};
pub mod assets;
pub mod checkpoint;
mod continuation;
mod evaluate;
mod probe_random;
pub mod registry;
mod rollout;
pub mod sampler;
mod sim_engine;
mod training;
mod velocity_train;

pub use evaluate::{evaluate, evaluate_with_robot, record, record_with_robot};
pub use nabla_env::{ManagerBasedRlEnvCfg, TaskFamily};
pub use registry::{ResolvedTask, RunnerCfg, TaskSummary, list_tasks, resolve_task};
pub use sim_engine::{SimEngine, SimTape};
pub use training::{Schedule, train};

use burn::tensor::Device;
use nabla_engine::ForestEngine;
use nabla_layout::Layout;
use nabla_mimic::{BeniOnnxBase, Model, MotionLibrary, RobotSpec, TrackingTask, VelocityTask};
use nabla_model::{EngineModel, GeomType, HFieldData, RobotProfile};
use nabla_po::{ActionKind, ActionLayout, PolicySpec};
use std::{fs, path::Path, sync::Arc};

const G1_ENGINE_MODEL_JSON: &str = include_str!("../../nabla-layout/tests/fixtures/g1_model.json");

/// Robot and task selection for training, evaluation, and recording.
#[derive(Clone, Copy, Debug, Default)]
pub struct RobotConfig<'a> {
    /// Registered Isaac Lab-style task ID (e.g., `Nabla-Mimic-Humanoid-Push-v0`).
    /// When omitted, defaults to `Nabla-Mimic-Beni-Stunts-v0` for `beni` and
    /// `Nabla-Mimic-Humanoid-Flat-v0` otherwise.
    pub task: Option<&'a str>,
    /// Optional path to a custom [`ManagerBasedRlEnvCfg`] TOML file overriding the registry.
    pub task_config: Option<&'a Path>,
    /// Robot identifier (`"g1"` by default, or any robot id matching `model_json`).
    pub robot: Option<&'a str>,
    /// Optional path to an exported [`EngineModel`] JSON file (`OUT.json`).
    pub model_json: Option<&'a Path>,
    /// Optional path to a declarative per-robot TOML profile (`configs/robots/<id>.toml`).
    pub robot_config: Option<&'a Path>,
    /// Optional path to a pretrained upright base policy ONNX file (e.g. Open-Beni `policy.onnx`)
    /// used for Residual RL.
    pub base_policy: Option<&'a Path>,
}

impl RobotConfig<'_> {
    pub fn robot_name(&self) -> &str {
        self.robot.unwrap_or("g1")
    }
}

pub(crate) fn policy_spec_for_task(task: &TrackingTask) -> PolicySpec {
    let model = task.model();
    PolicySpec {
        history_dim: model.history_dim(),
        goal_dim: model.goal_dim(),
        critic_dim: model.critic_dim(),
        joints: model.joints(),
    }
}

pub(crate) fn action_layout_for_task(task: &TrackingTask) -> Result<ActionLayout> {
    action_layout_for_model(task.model())
}

pub(crate) fn action_layout_for_model(model: &Model) -> Result<ActionLayout> {
    let vel_flags = model.action_velocity_flags();
    let scales = model.action_scales_actuated();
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
        &scales,
        model.position_step_delta,
        model.velocity_step_delta,
    )?)
}

const CONTROL_DT: f64 = 0.02;

fn normalize_control_substeps(model: &mut EngineModel) -> Result<()> {
    let dt = model.options.timestep;
    if !dt.is_finite() || dt <= 0.0 {
        return Err(Error::Invalid(format!("invalid model timestep {dt}")));
    }
    let expected = (CONTROL_DT / dt).round().max(1.0) as usize;
    if (dt * model.substeps_per_control_step as f64 - CONTROL_DT).abs() > 1e-4 {
        model.substeps_per_control_step = expected;
    }
    Ok(())
}

fn load_engine_model(robot: RobotConfig<'_>) -> Result<EngineModel> {
    let mut model: EngineModel = if let Some(path) = robot.model_json {
        let text = fs::read_to_string(path)
            .map_err(|source| Error::file("reading robot model", path, source))?;
        let mut model: EngineModel = serde_json::from_str(&text)?;
        if let Some(name) = robot.robot {
            model.robot = name.to_owned();
        }
        model
    } else {
        let name = robot.robot_name();
        let canonical = nabla_model::preset(name).map_or(name, |p| p.id);
        let cached = Path::new("runs/models").join(format!("{canonical}.json"));
        if canonical == "g1" {
            serde_json::from_str(G1_ENGINE_MODEL_JSON)?
        } else if cached.is_file() {
            let text = fs::read_to_string(&cached)
                .map_err(|source| Error::file("reading cached robot model", &cached, source))?;
            serde_json::from_str(&text)?
        } else if cfg!(feature = "mujoco") && Path::new("assets/robots").exists() {
            nabla_model::export_known_robot(canonical, Path::new("assets/robots"))?
        } else {
            return Err(Error::Invalid(format!(
                "robot {name:?} requires --model PATH or a cached runs/models/{canonical}.json (generate via `cargo x export --robot {canonical}` with --features mujoco)"
            )));
        }
    };
    normalize_control_substeps(&mut model)?;
    Ok(model)
}

/// Export one or all known humanoid robots (`g1`, `rp1`, `rpo`, `dr02_std`, `dr02_pro`,
/// `a3`, `pm01`) into `output_dir` as `<id>.json` and `<id>.xml`.
pub fn export_robots(robot: &str, assets_root: &Path, output_dir: &Path) -> Result<Vec<String>> {
    fs::create_dir_all(output_dir)?;
    let targets: Vec<&str> = if robot.eq_ignore_ascii_case("all") {
        nabla_model::KNOWN_ROBOTS.to_vec()
    } else {
        let p = nabla_model::preset(robot).ok_or_else(|| {
            Error::Invalid(format!(
                "unknown robot {robot:?}; expected \"all\" or one of {:?}",
                nabla_model::KNOWN_ROBOTS
            ))
        })?;
        vec![p.id]
    };
    let mut exported = Vec::with_capacity(targets.len());
    for id in targets {
        let model = nabla_model::export_known_robot(id, assets_root)?;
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
    let model = load_engine_model(robot)?;
    let profile = load_robot_profile(robot, &model)?;
    let com_body = if let Some(p) = &profile {
        p.robot.com_body.as_str()
    } else {
        default_com_body(&model)?
    };
    let layout = Layout::from_model(&model, com_body)?;
    let src = nabla_codegen::emit_cubecl_solver_module(&model, &layout);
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

#[cfg(test)]
pub(crate) fn runtime(
    data: &Path,
    robot: RobotConfig<'_>,
) -> Result<(Device, SimEngine, TrackingTask)> {
    runtime_with_env_cfg(data, robot, None, false)
}

pub(crate) fn runtime_with_env_cfg(
    data: &Path,
    robot: RobotConfig<'_>,
    env_cfg: Option<ManagerBasedRlEnvCfg>,
    play: bool,
) -> Result<(Device, SimEngine, TrackingTask)> {
    if !cfg!(target_os = "macos") {
        return Err(Error::Invalid(
            "Differentiable physics requires an Apple Metal GPU".into(),
        ));
    }
    let device = ForestEngine::default_device()?;
    let mut engine_model = load_engine_model(robot)?;
    let profile = load_robot_profile(robot, &engine_model)?;
    let env_cfg = match env_cfg {
        Some(cfg) => cfg,
        None => {
            registry::resolve_task(
                robot.task,
                robot.task_config,
                &engine_model.robot,
                play,
                false,
                None,
            )?
            .env_cfg
        }
    };
    if let Some(terrain) = env_cfg.terrain.generate()? {
        inject_hfield_terrain(&mut engine_model, &terrain)?;
    }
    let com_body = if let Some(p) = &profile {
        p.robot.com_body.as_str()
    } else {
        default_com_body(&engine_model)?
    };
    let layout = Layout::from_model(&engine_model, com_body)?;
    let forest = Arc::new(ForestEngine::from_model(&device, &engine_model, &layout)?);
    let is_g1 =
        engine_model.robot == "g1" && robot.model_json.is_none() && robot.robot_config.is_none();
    let spec = if is_g1 {
        RobotSpec::g1()?
    } else {
        let base = RobotSpec::from_engine_model(&engine_model, &layout, &[])?;
        if let Some(p) = &profile {
            base.with_profile(p)?
        } else {
            base
        }
    };
    let model = Model::from_spec(&spec)?;
    let library = if is_g1 {
        MotionLibrary::load(data, &device)?
    } else {
        MotionLibrary::load_for_model(data, &model, &device)?
    };
    let base_policy = if let Some(onnx_path) = robot.base_policy {
        Some(Arc::new(BeniOnnxBase::load(
            onnx_path,
            &model,
            &engine_model,
            &device,
        )?))
    } else {
        None
    };
    let mut task = TrackingTask::from_model_with_cfg(library, model, env_cfg, &device)?;
    if let Some(bp) = base_policy {
        task = task.with_base_policy(bp);
    }
    #[cfg(target_os = "macos")]
    let task = task.with_forest_engine(forest.clone());
    Ok((device, SimEngine::new(forest), task))
}

pub(crate) fn velocity_runtime_with_env_cfg(
    robot: RobotConfig<'_>,
    env_cfg: Option<ManagerBasedRlEnvCfg>,
    play: bool,
) -> Result<(Device, SimEngine, VelocityTask)> {
    if !cfg!(target_os = "macos") {
        return Err(Error::Invalid(
            "Differentiable physics requires an Apple Metal GPU".into(),
        ));
    }
    let device = ForestEngine::default_device()?;
    let mut engine_model = load_engine_model(robot)?;
    let profile = load_robot_profile(robot, &engine_model)?;
    let env_cfg = match env_cfg {
        Some(cfg) => cfg,
        None => {
            registry::resolve_task(
                robot.task,
                robot.task_config,
                &engine_model.robot,
                play,
                false,
                None,
            )?
            .env_cfg
        }
    };
    if let Some(terrain) = env_cfg.terrain.generate()? {
        inject_hfield_terrain(&mut engine_model, &terrain)?;
    }
    let com_body = if let Some(p) = &profile {
        p.robot.com_body.as_str()
    } else {
        default_com_body(&engine_model)?
    };
    let layout = Layout::from_model(&engine_model, com_body)?;
    let forest = Arc::new(ForestEngine::from_model(&device, &engine_model, &layout)?);
    let is_g1 =
        engine_model.robot == "g1" && robot.model_json.is_none() && robot.robot_config.is_none();
    let spec = if is_g1 {
        RobotSpec::g1()?
    } else {
        let base = RobotSpec::from_engine_model(&engine_model, &layout, &[])?;
        if let Some(p) = &profile {
            base.with_profile(p)?
        } else {
            base
        }
    };
    let model = Model::from_spec(&spec)?;
    let task = VelocityTask::from_model_with_cfg(model, env_cfg, &device)?;
    Ok((device, SimEngine::new(forest), task))
}

fn inject_hfield_terrain(
    model: &mut EngineModel,
    terrain: &nabla_env::GeneratedTerrain,
) -> Result<()> {
    let floor = model
        .geoms
        .iter_mut()
        .find(|g| g.body == 0 && g.kind == GeomType::Plane)
        .ok_or_else(|| {
            Error::Invalid(
                "cannot inject heightfield terrain: model has no world Plane floor".into(),
            )
        })?;
    let hf_id = model.hfields.len();
    model.hfields.push(HFieldData {
        name: "terrain_hfield".into(),
        nrow: terrain.nrow,
        ncol: terrain.ncol,
        size: terrain.size,
        data: terrain.data.iter().map(|&v| f64::from(v)).collect(),
    });
    floor.kind = GeomType::Hfield;
    floor.dataid = i32::try_from(hf_id)?;
    floor.pos = terrain.pos;
    floor.quat = [1.0, 0.0, 0.0, 0.0];
    floor.size = [terrain.size[0], terrain.size[1], terrain.size[2]];
    Ok(())
}
