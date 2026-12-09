//! Model import and the metadata written next to an exported engine model.
//!
//! The MuJoCo-backed importer is feature-gated. It reads a compiled `MjModel`
//! and fills [`EngineModel`] without Python. Scene editing (visual removal,
//! actuator reordering, `fusestatic`) follows in Stage A's second half.

use serde::{Deserialize, Serialize};

#[cfg(feature = "mujoco")]
use crate::capability::{self, Scope, UnsupportedModel};
use crate::error::{Error, Result};
use crate::model::*;

#[derive(Clone, Debug)]
pub struct ExportOptions {
    pub robot: String,
    pub foot_geoms: Vec<String>,
    pub com_body: String,
    pub substeps: usize,
    pub key: Option<String>,
    pub feet_only: bool,
    pub locomotion: bool,
    pub servo: Option<[f64; 2]>,
    pub fusestatic: bool,
    pub kp: Option<f64>,
    pub damping: Option<f64>,
    pub timestep: Option<f64>,
}

impl Default for ExportOptions {
    fn default() -> Self {
        Self {
            robot: "robot".into(),
            foot_geoms: Vec::new(),
            com_body: "torso_link".into(),
            substeps: 4,
            key: None,
            feet_only: false,
            locomotion: false,
            servo: None,
            fusestatic: false,
            kp: None,
            damping: None,
            timestep: None,
        }
    }
}

/// The `OUT.json` metadata described by upstream `export_robot.py`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExportMeta {
    pub robot: String,
    pub source: String,
    pub feet_only: bool,
    pub locomotion: bool,
    pub servo: Option<[f64; 2]>,
    pub fusestatic: bool,
    pub init_qpos: Vec<f64>,
    pub foot_pairs: Vec<usize>,
    pub foot_geoms: Vec<String>,
    pub com_body: String,
    pub substeps_per_control_step: usize,
    pub nq: usize,
    pub nv: usize,
    pub nu: usize,
    pub nbody: usize,
    pub npair: usize,
    pub timestep: f64,
    pub mujoco_version: String,
}

impl EngineModel {
    pub fn meta(&self, options: &ExportOptions) -> ExportMeta {
        ExportMeta {
            robot: options.robot.clone(),
            source: self.source.clone(),
            feet_only: options.feet_only,
            locomotion: options.locomotion,
            servo: options.servo,
            fusestatic: options.fusestatic,
            init_qpos: self.init_qpos.clone(),
            foot_pairs: self.foot_pairs.clone(),
            foot_geoms: self.foot_geoms.clone(),
            com_body: self.com_body.clone(),
            substeps_per_control_step: self.substeps_per_control_step,
            nq: self.nq(),
            nv: self.nv(),
            nu: self.nu(),
            nbody: self.nbody(),
            npair: self.npair(),
            timestep: self.options.timestep,
            mujoco_version: self.mujoco_version.clone(),
        }
    }

    /// Drop geoms that are neither collision geoms nor referenced by an
    /// explicit pair. Mirrors the visual-mesh removal in `export_robot.py`.
    pub fn retain_collision_geoms(&mut self) {
        let mut referenced = vec![false; self.geoms.len()];
        for pair in &self.pairs {
            if pair.geom1 < referenced.len() {
                referenced[pair.geom1] = true;
            }
            if pair.geom2 < referenced.len() {
                referenced[pair.geom2] = true;
            }
        }
        let mut remap = vec![usize::MAX; self.geoms.len()];
        let mut kept = Vec::with_capacity(self.geoms.len());
        for (i, geom) in self.geoms.iter().enumerate() {
            if !geom.is_visual() || referenced[i] {
                remap[i] = kept.len();
                kept.push(geom.clone());
            }
        }
        for pair in &mut self.pairs {
            pair.geom1 = remap[pair.geom1];
            pair.geom2 = remap[pair.geom2];
        }
        self.geoms = kept;
    }

    /// Sort actuators by their target joint, as `export_robot.py` does.
    pub fn sort_actuators_by_joint(&mut self) {
        self.actuators
            .sort_by_key(|a| a.target.unwrap_or(usize::MAX));
    }

    /// The foot pairs are the existing explicit pairs between a named foot
    /// geom and the world body. `--feet-only` does not remove the other pairs
    /// when the source already declares explicit pairs.
    pub fn record_foot_pairs(&mut self) {
        self.foot_pairs = self
            .pairs
            .iter()
            .enumerate()
            .filter(|(_, pair)| {
                let g1 = &self.geoms[pair.geom1];
                let g2 = &self.geoms[pair.geom2];
                let is_foot = |name: &str| self.foot_geoms.iter().any(|f| f == name);
                (is_foot(&g1.name) && g2.body == 0) || (is_foot(&g2.name) && g1.body == 0)
            })
            .map(|(i, _)| i)
            .collect();
    }

    /// The locomotion contact model: pyramidal cone, condim <= 3, no margin.
    pub fn apply_locomotion(&mut self) {
        for pair in &mut self.pairs {
            pair.dim = pair.dim.min(3);
            pair.margin = 0.0;
            pair.gap = 0.0;
        }
    }
}

#[cfg(feature = "mujoco")]
mod importer {
    use super::*;
    use mujoco_rs::wrappers::mj_model::{
        MjModel, MjtGeomBase, MjtJoint as MjtJointRaw, MjtObjBase,
    };

    fn joint_type(raw: MjtJointRaw) -> JointType {
        match raw {
            MjtJointRaw::mjJNT_FREE => JointType::Free,
            MjtJointRaw::mjJNT_BALL => JointType::Ball,
            MjtJointRaw::mjJNT_SLIDE => JointType::Slide,
            MjtJointRaw::mjJNT_HINGE => JointType::Hinge,
        }
    }

    fn geom_type(raw: MjtGeomBase) -> GeomType {
        match raw {
            MjtGeomBase::mjGEOM_PLANE => GeomType::Plane,
            MjtGeomBase::mjGEOM_HFIELD => GeomType::Hfield,
            MjtGeomBase::mjGEOM_SPHERE => GeomType::Sphere,
            MjtGeomBase::mjGEOM_CAPSULE => GeomType::Capsule,
            MjtGeomBase::mjGEOM_ELLIPSOID => GeomType::Ellipsoid,
            MjtGeomBase::mjGEOM_CYLINDER => GeomType::Cylinder,
            MjtGeomBase::mjGEOM_BOX => GeomType::Box,
            MjtGeomBase::mjGEOM_MESH => GeomType::Mesh,
            MjtGeomBase::mjGEOM_SDF => GeomType::Sdf,
        }
    }

    fn name(model: &MjModel, kind: MjtObjBase, id: usize, fallback: String) -> String {
        model.id_to_name(kind, id).map_or(fallback, str::to_owned)
    }

    impl EngineModel {
        /// Read a compiled MuJoCo model into the engine representation.
        pub fn from_mujoco(
            model: &MjModel,
            source: impl Into<String>,
            options: &ExportOptions,
        ) -> Result<Self> {
            let source = source.into();
            let nbody = model.nbody() as usize;
            let njnt = model.njnt() as usize;
            let nv = model.nv() as usize;
            let ngeom = model.ngeom() as usize;
            let nu = model.nu() as usize;

            let bodies = (0..nbody)
                .map(|i| Body {
                    name: name(model, MjtObjBase::mjOBJ_BODY, i, format!("body_{i}")),
                    parent: model.body_parentid()[i] as usize,
                    pos: model.body_pos()[i],
                    quat: model.body_quat()[i],
                    ipos: model.body_ipos()[i],
                    iquat: model.body_iquat()[i],
                    mass: model.body_mass()[i],
                    inertia: model.body_inertia()[i],
                    gravcomp: model.body_gravcomp()[i],
                    jntnum: model.body_jntnum()[i] as usize,
                    jntadr: model.body_jntadr()[i] as usize,
                    dofnum: model.body_dofnum()[i] as usize,
                    dofadr: model.body_dofadr()[i] as usize,
                    geomnum: model.body_geomnum()[i] as usize,
                    geomadr: model.body_geomadr()[i] as usize,
                    rootid: model.body_rootid()[i] as usize,
                    weldid: model.body_weldid()[i] as usize,
                })
                .collect();

            let joints = (0..njnt)
                .map(|i| Joint {
                    name: name(model, MjtObjBase::mjOBJ_JOINT, i, format!("joint_{i}")),
                    kind: joint_type(model.jnt_type()[i]),
                    body: model.jnt_bodyid()[i] as usize,
                    qposadr: model.jnt_qposadr()[i] as usize,
                    dofadr: model.jnt_dofadr()[i] as usize,
                    axis: model.jnt_axis()[i],
                    pos: model.jnt_pos()[i],
                    range: model.jnt_range()[i],
                    limited: model.jnt_limited()[i],
                    solref: model.jnt_solref()[i],
                    solimp: model.jnt_solimp()[i],
                    margin: model.jnt_margin()[i],
                    stiffness: model.jnt_stiffness()[i],
                    actfrcrange: model.jnt_actfrcrange()[i],
                    actfrclimited: model.jnt_actfrclimited()[i],
                })
                .collect();

            let dofs = (0..nv)
                .map(|i| Dof {
                    body: model.dof_bodyid()[i] as usize,
                    joint: model.dof_jntid()[i] as usize,
                    parent: model.dof_parentid()[i] as usize,
                    armature: model.dof_armature()[i],
                    damping: model.dof_damping()[i],
                    frictionloss: model.dof_frictionloss()[i],
                    invweight0: [model.dof_invweight0()[i], 0.0],
                    m0: model.dof_m0()[i],
                })
                .collect();

            let geoms = (0..ngeom)
                .map(|i| Geom {
                    name: name(model, MjtObjBase::mjOBJ_GEOM, i, format!("geom_{i}")),
                    kind: geom_type(model.geom_type()[i]),
                    body: model.geom_bodyid()[i] as usize,
                    size: model.geom_size()[i],
                    pos: model.geom_pos()[i],
                    quat: model.geom_quat()[i],
                    rbound: model.geom_rbound()[i],
                    friction: model.geom_friction()[i],
                    condim: model.geom_condim()[i],
                    solmix: model.geom_solmix()[i],
                    solref: model.geom_solref()[i],
                    solimp: model.geom_solimp()[i],
                    margin: model.geom_margin()[i],
                    gap: model.geom_gap()[i],
                    priority: model.geom_priority()[i],
                    contype: model.geom_contype()[i],
                    conaffinity: model.geom_conaffinity()[i],
                    group: model.geom_group()[i],
                    dataid: model.geom_dataid()[i],
                })
                .collect();

            let pairs = (0..model.npair() as usize)
                .map(|i| ContactPair {
                    name: name(model, MjtObjBase::mjOBJ_PAIR, i, format!("pair_{i}")),
                    geom1: model.pair_geom1()[i] as usize,
                    geom2: model.pair_geom2()[i] as usize,
                    dim: model.pair_dim()[i],
                    friction: model.pair_friction()[i],
                    solref: model.pair_solref()[i],
                    solimp: model.pair_solimp()[i],
                    margin: model.pair_margin()[i],
                    gap: model.pair_gap()[i],
                })
                .collect();

            let actuators = (0..nu)
                .map(|i| {
                    let trntype = model.actuator_trntype()[i] as i32;
                    let target = if trntype == 0 {
                        Some(model.actuator_trnid()[i][0] as usize)
                    } else {
                        None
                    };
                    let target_name = target
                        .and_then(|id| {
                            model
                                .id_to_name(MjtObjBase::mjOBJ_JOINT, id)
                                .map(str::to_owned)
                        })
                        .unwrap_or_default();
                    Actuator {
                        name: name(
                            model,
                            MjtObjBase::mjOBJ_ACTUATOR,
                            i,
                            format!("actuator_{i}"),
                        ),
                        trntype,
                        target,
                        target_name,
                        dyntype: model.actuator_dyntype()[i] as i32,
                        gaintype: model.actuator_gaintype()[i] as i32,
                        biastype: model.actuator_biastype()[i] as i32,
                        gainprm: model.actuator_gainprm()[i].to_vec(),
                        biasprm: model.actuator_biasprm()[i].to_vec(),
                        gear: model.actuator_gear()[i],
                        ctrlrange: model.actuator_ctrlrange()[i],
                        ctrllimited: model.actuator_ctrllimited()[i],
                        forcerange: model.actuator_forcerange()[i],
                        forcelimited: model.actuator_forcelimited()[i],
                    }
                })
                .collect();

            let opt = model.opt();
            let options_out = Options {
                timestep: opt.timestep,
                gravity: opt.gravity,
                integrator: opt.integrator,
                solver: opt.solver,
                cone: opt.cone,
                iterations: opt.iterations,
                ls_iterations: opt.ls_iterations,
                tolerance: opt.tolerance,
                ls_tolerance: opt.ls_tolerance,
                impratio: opt.impratio,
                ccd_iterations: opt.ccd_iterations,
                disableflags: opt.disableflags,
                enableflags: opt.enableflags,
            };

            let mut init_qpos = model.qpos0().to_vec();
            if let Some(key) = &options.key {
                let mut found = None;
                for i in 0..model.nkey() as usize {
                    if model
                        .id_to_name(MjtObjBase::mjOBJ_KEY, i)
                        .is_some_and(|name| name == key)
                    {
                        found = Some(i);
                        break;
                    }
                }
                if let Some(i) = found {
                    let nq = model.nq() as usize;
                    init_qpos = model.key_qpos()[i * nq..(i + 1) * nq].to_vec();
                }
            }

            let com_body = options
                .com_body
                .split('/')
                .next_back()
                .unwrap_or("")
                .to_owned();
            let foot_pairs = (0..model.npair() as usize)
                .filter(|&i| {
                    let g1 = model.pair_geom1()[i] as usize;
                    let g2 = model.pair_geom2()[i] as usize;
                    let is_foot = |g: usize| {
                        model
                            .id_to_name(MjtObjBase::mjOBJ_GEOM, g)
                            .is_some_and(|n| options.foot_geoms.iter().any(|f| f == n))
                    };
                    let world = |g: usize| model.geom_bodyid()[g] == 0;
                    (is_foot(g1) && world(g2)) || (is_foot(g2) && world(g1))
                })
                .collect();

            Ok(Self {
                robot: options.robot.clone(),
                source,
                bodies,
                joints,
                dofs,
                geoms,
                pairs,
                actuators,
                options: options_out,
                init_qpos,
                foot_pairs,
                foot_geoms: options.foot_geoms.clone(),
                com_body,
                substeps_per_control_step: options.substeps,
                mujoco_version: "3.17.0".into(),
            })
        }
    }
}

#[cfg(feature = "mujoco")]
pub fn export_mjcf(
    path: impl AsRef<std::path::Path>,
    options: &ExportOptions,
) -> Result<EngineModel> {
    let path = path.as_ref();
    let model = mujoco_rs::wrappers::mj_model::MjModel::from_xml(path)
        .map_err(|e| Error::Mujoco(e.to_string()))?;
    let mut engine = EngineModel::from_mujoco(&model, path.display().to_string(), options)?;
    engine.retain_collision_geoms();
    engine.sort_actuators_by_joint();
    engine.record_foot_pairs();
    if options.locomotion {
        engine.apply_locomotion();
    }
    let report = capability::check(&engine, Scope::Forest);
    if !report.ok() {
        return Err(Error::Unsupported(UnsupportedModel { report }));
    }
    Ok(engine)
}

#[cfg(not(feature = "mujoco"))]
pub fn export_mjcf(
    _path: impl AsRef<std::path::Path>,
    _options: &ExportOptions,
) -> Result<EngineModel> {
    Err(Error::MujocoDisabled(
        "build nabla-model with --features mujoco",
    ))
}
