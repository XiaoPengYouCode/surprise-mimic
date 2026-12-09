use serde::{Deserialize, Serialize};

/// Joint types supported by the engine model class.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum JointType {
    Free,
    Ball,
    Slide,
    Hinge,
}

/// Collision primitive types. `Mesh` is accepted only where the engine has a
/// mesh-vs-plane implementation; the capability layer rejects the rest.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum GeomType {
    Plane,
    Hfield,
    Sphere,
    Capsule,
    Ellipsoid,
    Cylinder,
    Box,
    Mesh,
    Sdf,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Body {
    pub name: String,
    pub parent: usize,
    pub pos: [f64; 3],
    pub quat: [f64; 4],
    pub ipos: [f64; 3],
    pub iquat: [f64; 4],
    pub mass: f64,
    pub inertia: [f64; 3],
    pub gravcomp: f64,
    pub jntnum: usize,
    pub jntadr: usize,
    pub dofnum: usize,
    pub dofadr: usize,
    pub geomnum: usize,
    pub geomadr: usize,
    pub rootid: usize,
    pub weldid: usize,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Joint {
    pub name: String,
    pub kind: JointType,
    pub body: usize,
    pub qposadr: usize,
    pub dofadr: usize,
    pub axis: [f64; 3],
    pub pos: [f64; 3],
    pub range: [f64; 2],
    pub limited: bool,
    pub solref: [f64; 2],
    pub solimp: [f64; 5],
    pub margin: f64,
    pub stiffness: f64,
    pub actfrcrange: [f64; 2],
    pub actfrclimited: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Dof {
    pub body: usize,
    pub joint: usize,
    pub parent: usize,
    pub armature: f64,
    pub damping: f64,
    pub frictionloss: f64,
    pub invweight0: [f64; 2],
    pub m0: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Geom {
    pub name: String,
    pub kind: GeomType,
    pub body: usize,
    pub size: [f64; 3],
    pub pos: [f64; 3],
    pub quat: [f64; 4],
    pub rbound: f64,
    pub friction: [f64; 3],
    pub condim: i32,
    pub solmix: f64,
    pub solref: [f64; 2],
    pub solimp: [f64; 5],
    pub margin: f64,
    pub gap: f64,
    pub priority: i32,
    pub contype: i32,
    pub conaffinity: i32,
    pub group: i32,
    pub dataid: i32,
}

impl Geom {
    /// Visual geoms are the ones excluded from every contact (`contype` and
    /// `conaffinity` are both zero) and not referenced by an explicit pair.
    pub fn is_visual(&self) -> bool {
        self.contype == 0 && self.conaffinity == 0
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ContactPair {
    pub name: String,
    pub geom1: usize,
    pub geom2: usize,
    pub dim: i32,
    pub friction: [f64; 5],
    pub solref: [f64; 2],
    pub solimp: [f64; 5],
    pub margin: f64,
    pub gap: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Actuator {
    pub name: String,
    pub trntype: i32,
    /// Target joint index for joint transmissions, otherwise `None`.
    pub target: Option<usize>,
    pub target_name: String,
    pub dyntype: i32,
    pub gaintype: i32,
    pub biastype: i32,
    pub gainprm: Vec<f64>,
    pub biasprm: Vec<f64>,
    pub gear: [f64; 6],
    pub ctrlrange: [f64; 2],
    pub ctrllimited: bool,
    pub forcerange: [f64; 2],
    pub forcelimited: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Options {
    pub timestep: f64,
    pub gravity: [f64; 3],
    pub integrator: i32,
    pub solver: i32,
    pub cone: i32,
    pub iterations: i32,
    pub ls_iterations: i32,
    pub tolerance: f64,
    pub ls_tolerance: f64,
    pub impratio: f64,
    pub ccd_iterations: i32,
    pub disableflags: i32,
    pub enableflags: i32,
}

/// A compiled model in the shape the engine consumes.
///
/// `bodies[0]` is the world body, as in MuJoCo. `joints` and `dofs` are in
/// MuJoCo address order. `geoms` keeps MuJoCo's ids so that `pairs` can refer to
/// them without a second mapping.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EngineModel {
    pub robot: String,
    pub source: String,
    pub bodies: Vec<Body>,
    pub joints: Vec<Joint>,
    pub dofs: Vec<Dof>,
    pub geoms: Vec<Geom>,
    pub pairs: Vec<ContactPair>,
    pub actuators: Vec<Actuator>,
    pub options: Options,
    pub init_qpos: Vec<f64>,
    pub foot_pairs: Vec<usize>,
    pub foot_geoms: Vec<String>,
    pub com_body: String,
    pub substeps_per_control_step: usize,
    pub mujoco_version: String,
}

impl EngineModel {
    pub fn nq(&self) -> usize {
        self.init_qpos.len()
    }

    pub fn nv(&self) -> usize {
        self.dofs.len()
    }

    pub fn nu(&self) -> usize {
        self.actuators.len()
    }

    pub fn nbody(&self) -> usize {
        self.bodies.len()
    }

    pub fn npair(&self) -> usize {
        self.pairs.len()
    }
}
