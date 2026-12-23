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
    BoxTerrain,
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
    #[serde(default = "default_solref")]
    pub solref: [f64; 2],
    #[serde(default = "default_solimp")]
    pub solimp: [f64; 5],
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
    /// Optional activation/dynamics parameters (e.g. Hill-type muscle `[tau_act, tau_deact]`).
    #[serde(default)]
    pub dynprm: Vec<f64>,
    /// Optional actuator length range `[lmin, lmax]` for Hill-type muscles.
    #[serde(default)]
    pub lengthrange: [f64; 2],
    /// Optional target tendon index when `trntype == 3` (tendon transmission).
    #[serde(default)]
    pub tendon_target: Option<usize>,
}

/// Convex collision mesh asset (vertices and optional faces in mesh-local frame).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MeshData {
    pub name: String,
    pub vert: Vec<[f64; 3]>,
    #[serde(default)]
    pub face: Vec<[usize; 3]>,
}

/// Terrain heightfield grid (`nrow × ncol` normalized elevations in `[0, 1]`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HFieldData {
    pub name: String,
    pub nrow: usize,
    pub ncol: usize,
    /// MuJoCo `hfield_size = [radius_x, radius_y, elevation_z, base_z]`.
    pub size: [f64; 4],
    pub data: Vec<f64>,
}

/// Spatially-indexed static axis-aligned box terrain (`GeomType::BoxTerrain`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BoxTerrainData {
    pub name: String,
    pub origin_xy: [f64; 2],
    pub cell_size: f64,
    pub nx: usize,
    pub ny: usize,
    pub base_z: f64,
    /// Packed world-frame AABBs `[min_x, min_y, min_z, max_x, max_y, max_z]`.
    pub boxes: Vec<[f64; 6]>,
    /// CSR 2D grid: `cell_ptr` len `nx * ny + 1`, `cell_boxes` holds box indices.
    pub cell_ptr: Vec<u32>,
    pub cell_boxes: Vec<u32>,
}

impl BoxTerrainData {
    /// Build a spatially-indexed `BoxTerrainData` from world-frame AABBs
    /// `[min_x, min_y, min_z, max_x, max_y, max_z]`.
    pub fn from_aabbs(
        name: impl Into<String>,
        mut boxes: Vec<[f64; 6]>,
        cell_size: f64,
        base_z: f64,
    ) -> Self {
        let cell_size = if cell_size.is_finite() && cell_size > 1e-6 {
            cell_size
        } else {
            0.5
        };
        if boxes.is_empty() {
            return Self {
                name: name.into(),
                origin_xy: [0.0, 0.0],
                cell_size,
                nx: 1,
                ny: 1,
                base_z,
                boxes,
                cell_ptr: vec![0, 0],
                cell_boxes: Vec::new(),
            };
        }

        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for b in &mut boxes {
            let x0 = b[0].min(b[3]);
            let y0 = b[1].min(b[4]);
            let z0 = b[2].min(b[5]);
            let x1 = b[0].max(b[3]);
            let y1 = b[1].max(b[4]);
            let z1 = b[2].max(b[5]);
            *b = [x0, y0, z0, x1, y1, z1];
            min_x = min_x.min(x0);
            min_y = min_y.min(y0);
            max_x = max_x.max(x1);
            max_y = max_y.max(y1);
        }

        let pad = cell_size;
        let origin_x = min_x - pad;
        let origin_y = min_y - pad;
        let inv_cs = 1.0 / cell_size;
        let nx = (((max_x + pad) - origin_x) * inv_cs).ceil().max(1.0) as usize;
        let ny = (((max_y + pad) - origin_y) * inv_cs).ceil().max(1.0) as usize;
        let ncells = nx * ny;
        let max_cx = (nx - 1) as isize;
        let max_cy = (ny - 1) as isize;

        let cell_range = |b: &[f64; 6]| -> (usize, usize, usize, usize) {
            let cx0 = (((b[0] - origin_x) * inv_cs).floor() as isize).clamp(0, max_cx) as usize;
            let cx1 = (((b[3] - origin_x) * inv_cs).floor() as isize).clamp(0, max_cx) as usize;
            let cy0 = (((b[1] - origin_y) * inv_cs).floor() as isize).clamp(0, max_cy) as usize;
            let cy1 = (((b[4] - origin_y) * inv_cs).floor() as isize).clamp(0, max_cy) as usize;
            (cx0, cx1, cy0, cy1)
        };

        let mut counts = vec![0u32; ncells];
        for b in &boxes {
            let (cx0, cx1, cy0, cy1) = cell_range(b);
            for cy in cy0..=cy1 {
                let row = cy * nx;
                for cx in cx0..=cx1 {
                    counts[row + cx] += 1;
                }
            }
        }

        let mut cell_ptr = Vec::with_capacity(ncells + 1);
        let mut total = 0u32;
        cell_ptr.push(0);
        for &c in &counts {
            total += c;
            cell_ptr.push(total);
        }

        let mut cursor = cell_ptr[..ncells].to_vec();
        let mut cell_boxes = vec![0u32; total as usize];
        for (bi, b) in boxes.iter().enumerate() {
            let bi_u32 = u32::try_from(bi).expect("box terrain box count fits in u32");
            let (cx0, cx1, cy0, cy1) = cell_range(b);
            for cy in cy0..=cy1 {
                let row = cy * nx;
                for cx in cx0..=cx1 {
                    let idx = row + cx;
                    let slot = cursor[idx] as usize;
                    cell_boxes[slot] = bi_u32;
                    cursor[idx] += 1;
                }
            }
        }

        Self {
            name: name.into(),
            origin_xy: [origin_x, origin_y],
            cell_size,
            nx,
            ny,
            base_z,
            boxes,
            cell_ptr,
            cell_boxes,
        }
    }
}

/// Equality constraint classes supported by `forest_engine`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum EqualityType {
    Connect,
    Weld,
    Joint,
}

/// Bilateral equality constraint (`Connect`, `Weld`, or polynomial `Joint` coupling).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Equality {
    pub name: String,
    pub kind: EqualityType,
    pub active: bool,
    /// Primary object index (body ID for `Connect`/`Weld`, joint ID for `Joint`).
    pub obj1: usize,
    /// Secondary object index (body ID for `Connect`/`Weld`, joint ID or `usize::MAX` for `Joint`).
    pub obj2: usize,
    /// MuJoCo `eq_data` payload (anchor/relpose for Connect/Weld; 5-term polycoef for Joint).
    pub data: [f64; 11],
    pub solref: [f64; 2],
    pub solimp: [f64; 5],
}

/// Tendon transmission type.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum TendonType {
    Fixed,
    Spatial,
}

/// Fixed (linear joint combination) or spatial (body-attached polyline) tendon.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Tendon {
    pub name: String,
    pub kind: TendonType,
    /// For `Fixed` tendons: `(joint_index, coefficient)` pairs.
    #[serde(default)]
    pub joints: Vec<(usize, f64)>,
    /// For `Spatial` tendons: ordered `(body_index, local_anchor_xyz)` waypoints.
    #[serde(default)]
    pub sites: Vec<(usize, [f64; 3])>,
    #[serde(default)]
    pub stiffness: f64,
    #[serde(default)]
    pub damping: f64,
    #[serde(default)]
    pub lengthspring: f64,
    #[serde(default)]
    pub limited: bool,
    #[serde(default)]
    pub range: [f64; 2],
    #[serde(default)]
    pub margin: f64,
    #[serde(default = "default_solref")]
    pub solref_lim: [f64; 2],
    #[serde(default = "default_solimp")]
    pub solimp_lim: [f64; 5],
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CameraMode {
    #[default]
    Fixed,
    Track,
    TrackCom,
    TargetBody,
    TargetBodyCom,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CameraProjection {
    #[default]
    Perspective,
    Orthographic,
}

pub(crate) fn default_cam_fovy() -> f64 {
    45.0
}

pub(crate) fn default_cam_ipd() -> f64 {
    0.068
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Camera {
    pub name: String,
    pub body: usize,
    #[serde(default)]
    pub mode: CameraMode,
    #[serde(default)]
    pub target_body: Option<usize>,
    pub pos: [f64; 3],
    pub quat: [f64; 4],
    #[serde(default = "default_cam_fovy")]
    pub fovy: f64,
    #[serde(default)]
    pub projection: CameraProjection,
    #[serde(default)]
    pub resolution: [u32; 2],
    #[serde(default)]
    pub sensorsize: [f64; 2],
    #[serde(default)]
    pub intrinsic: [f64; 4],
    #[serde(default = "default_cam_ipd")]
    pub ipd: f64,
}

fn default_solref() -> [f64; 2] {
    [0.02, 1.0]
}

fn default_solimp() -> [f64; 5] {
    [0.9, 0.95, 0.001, 0.5, 2.0]
}

fn default_noslip_tol() -> f64 {
    1e-6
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
    /// MuJoCo noslip post-processing iterations (`0` disables noslip).
    #[serde(default)]
    pub noslip_iterations: i32,
    #[serde(default = "default_noslip_tol")]
    pub noslip_tolerance: f64,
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
    #[serde(default)]
    pub meshes: Vec<MeshData>,
    #[serde(default)]
    pub hfields: Vec<HFieldData>,
    #[serde(default)]
    pub box_terrains: Vec<BoxTerrainData>,
    #[serde(default)]
    pub equalities: Vec<Equality>,
    #[serde(default)]
    pub tendons: Vec<Tendon>,
    #[serde(default)]
    pub cameras: Vec<Camera>,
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

    pub fn ncam(&self) -> usize {
        self.cameras.len()
    }

    pub fn camera(&self, name: &str) -> Option<&Camera> {
        self.cameras.iter().find(|c| c.name == name)
    }

    pub fn camera_id(&self, name: &str) -> Option<usize> {
        self.cameras.iter().position(|c| c.name == name)
    }

    pub fn body_id(&self, name: &str) -> Option<usize> {
        self.bodies.iter().position(|b| b.name == name)
    }

    pub fn mount_camera(&mut self, cam: Camera) {
        if let Some(existing) = self.cameras.iter_mut().find(|c| c.name == cam.name) {
            *existing = cam;
        } else {
            self.cameras.push(cam);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn box_terrain_from_aabbs_empty_and_grid_csr() {
        let empty = BoxTerrainData::from_aabbs("empty", Vec::new(), 0.25, -0.5);
        assert_eq!(empty.nx, 1);
        assert_eq!(empty.ny, 1);
        assert_eq!(empty.cell_ptr, vec![0, 0]);
        assert!(empty.cell_boxes.is_empty());
        assert_eq!(empty.base_z, -0.5);

        let boxes = vec![
            [0.0, -0.5, 0.0, 0.3, 0.5, 0.15],
            [0.3, -0.5, 0.0, 0.6, 0.5, 0.30],
        ];
        let bt = BoxTerrainData::from_aabbs("stairs", boxes, 0.2, 0.0);
        assert_eq!(bt.cell_ptr.len(), bt.nx * bt.ny + 1);
        assert_eq!(*bt.cell_ptr.last().unwrap() as usize, bt.cell_boxes.len());

        // Query cell containing (0.15, 0.0) -> must include box 0.
        let cx0 = ((0.15 - bt.origin_xy[0]) / bt.cell_size).floor() as usize;
        let cy0 = ((0.0 - bt.origin_xy[1]) / bt.cell_size).floor() as usize;
        let cell0 = cy0 * bt.nx + cx0;
        let slice0 = &bt.cell_boxes[bt.cell_ptr[cell0] as usize..bt.cell_ptr[cell0 + 1] as usize];
        assert!(slice0.contains(&0));

        // Query cell containing (0.45, 0.0) -> must include box 1.
        let cx1 = ((0.45 - bt.origin_xy[0]) / bt.cell_size).floor() as usize;
        let cell1 = cy0 * bt.nx + cx1;
        let slice1 = &bt.cell_boxes[bt.cell_ptr[cell1] as usize..bt.cell_ptr[cell1 + 1] as usize];
        assert!(slice1.contains(&1));
    }
}
