//! Direct runtime assembly bridging [`surprise_model::EngineModel`],
//! [`surprise_engine::ForestEngine`], procedural terrain injection, and [`crate::assets::Model`].

use crate::assets::{Model, RobotSpec};
use crate::envs::ManagerBasedRlEnvCfg;
use crate::terrains::{GeneratedTerrain, TerrainGeometry};
use crate::{Error, Result};
use burn::tensor::Device;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use surprise_engine::ForestEngine;
use surprise_engine::layout::Layout;
use surprise_model::{BoxTerrainData, EngineModel, GeomType, HFieldData, RobotProfile};

/// Default control period (50 Hz) used when normalizing model substeps outside a specific env.
pub const DEFAULT_CONTROL_DT: f64 = 0.02;

/// Robot asset paths and identifier used to load an [`EngineModel`] and optional [`RobotProfile`].
#[derive(Clone, Copy, Debug, Default)]
pub struct RobotLoadSpec<'a> {
    pub robot: Option<&'a str>,
    pub model_json: Option<&'a Path>,
    pub robot_config: Option<&'a Path>,
}

impl RobotLoadSpec<'_> {
    #[must_use]
    pub fn robot_name(&self) -> &str {
        self.robot.unwrap_or("g1")
    }
}

/// Assembled GPU physics engine, robot model, and resolved environment config ready to construct a
/// [`crate::envs::ManagerBasedRlEnv`].
pub struct SharedRuntime {
    pub device: Device,
    pub engine_model: EngineModel,
    pub env_cfg: ManagerBasedRlEnvCfg,
    pub forest: Arc<ForestEngine>,
    pub model: Model,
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

/// Normalizes `model.substeps_per_control_step` to match `control_dt`.
pub fn normalize_control_substeps(model: &mut EngineModel, control_dt: f64) -> Result<()> {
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

/// Loads an [`EngineModel`] from an explicit JSON path, `runs/models/<id>.json`, or (with the
/// `mujoco` feature) directly from `assets/robots`.
pub fn load_engine_model(spec: RobotLoadSpec<'_>) -> Result<EngineModel> {
    let model: EngineModel = if let Some(path) = spec.model_json {
        let text = fs::read_to_string(path)?;
        let mut model: EngineModel = serde_json::from_str(&text)?;
        if let Some(name) = spec.robot {
            model.robot = name.to_owned();
        }
        model
    } else {
        let name = spec.robot_name();
        let canonical = surprise_model::preset(name).map_or(name, |p| p.id);
        let rel_cached = Path::new("runs/models").join(format!("{canonical}.json"));
        if let Some(cached) = find_workspace_path(&rel_cached).filter(|p| p.is_file()) {
            let text = fs::read_to_string(&cached)?;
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

/// Loads a declarative per-robot TOML profile (`configs/robots/<id>.toml`) when available.
pub fn load_robot_profile(
    spec: RobotLoadSpec<'_>,
    model: &EngineModel,
) -> Result<Option<RobotProfile>> {
    if let Some(path) = spec.robot_config {
        Ok(Some(RobotProfile::load_from_path(path)?))
    } else {
        Ok(RobotProfile::load_for_robot(&model.robot)?)
    }
}

/// Picks a sensible default torso / CoM body name when no `RobotProfile` specifies one.
pub fn default_com_body(model: &EngineModel) -> Result<&str> {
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

/// Replaces the world floor `Plane` geom in `model` with a generated procedural terrain.
pub fn inject_terrain(model: &mut EngineModel, terrain: &GeneratedTerrain) -> Result<()> {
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

/// Builds the Metal [`ForestEngine`], robot [`Model`], and terrain-injected [`EngineModel`] for a
/// resolved [`ManagerBasedRlEnvCfg`].
///
/// When `play` is `true`, calls `env_cfg.into_play()` first, then runs `post_play_override` so
/// callers can re-apply explicit eval/record overrides (such as `--mirror`).
pub fn build_shared_runtime(
    spec: RobotLoadSpec<'_>,
    env_cfg: ManagerBasedRlEnvCfg,
    play: bool,
    post_play_override: impl FnOnce(&mut ManagerBasedRlEnvCfg) -> Result<()>,
) -> Result<SharedRuntime> {
    if !cfg!(target_os = "macos") {
        return Err(Error::Invalid(
            "Differentiable physics requires an Apple Metal GPU".into(),
        ));
    }
    let device = ForestEngine::default_device()?;
    let mut engine_model = load_engine_model(spec)?;
    let profile = load_robot_profile(spec, &engine_model)?;
    let mut env_cfg = if play { env_cfg.into_play() } else { env_cfg };
    post_play_override(&mut env_cfg)?;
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
    let robot_spec = if let Some(p) = &profile {
        base.with_profile(p)?
    } else {
        base
    };
    let model = Model::from_spec(&robot_spec)?;
    Ok(SharedRuntime {
        device,
        engine_model,
        env_cfg,
        forest,
        model,
    })
}
