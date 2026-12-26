//! Model import, scene editing, and MJCF/JSON export.
//!
//! Ports the scene-editing pipeline from upstream `scripts/robots/export_robot.py`:
//! - `contype`/`conaffinity` expansion into explicit [`ContactPair`]s with MuJoCo's
//!   exact mixed contact parameters (`condim`, `friction`, `solref`, `solimp`, `margin`, `gap`);
//! - visual geom and unpaired mesh removal (`retain_collision_geoms`, `drop_unpaired_meshes`);
//! - static child-body fusion (`fusestatic`) via parallel-axis inertia composition;
//! - actuator reordering, servo conversion, and actuator force-limit migration onto joints;
//! - `invweight0` validation and `OUT.xml` / `OUT.json` export.

use std::fmt::Write as _;
use std::path::Path;

use nalgebra::{Matrix3, Quaternion, SymmetricEigen, UnitQuaternion, Vector3};
use serde::{Deserialize, Serialize};

#[cfg(feature = "mujoco")]
use crate::capability::{self, Scope, UnsupportedModel};
use crate::error::{Error, Result};
use crate::model::*;

/// MuJoCo's minimum friction coefficient (`mjMINMU`).
const MJ_MIN_MU: f64 = 1e-5;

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
    /// Explicit opt-in override for `options.integrator` (0=Euler, 1=RK4, 2=implicit, 3=implicitfast).
    pub integrator: Option<i32>,
    /// Explicit opt-in override for `options.solver` (0=PGS, 1=CG, 2=Newton).
    pub solver: Option<i32>,
    /// Explicit opt-in upper bound on Newton solver iterations.
    pub max_iterations: Option<i32>,
    /// Explicit opt-in upper bound on Newton line-search iterations.
    pub max_ls_iterations: Option<i32>,
    /// Explicit opt-in minimum rotor armature assigned to hinge/slide DOFs whose source armature is 0.
    pub default_armature: Option<f64>,
    /// Optional declarative per-robot TOML profile applied during export.
    pub profile: Option<crate::profile::RobotProfile>,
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
            integrator: None,
            solver: None,
            max_iterations: None,
            max_ls_iterations: None,
            default_armature: None,
            profile: None,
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

fn quat_from_wxyz(q: [f64; 4]) -> UnitQuaternion<f64> {
    UnitQuaternion::new_normalize(Quaternion::new(q[0], q[1], q[2], q[3]))
}

fn wxyz_from_quat(q: UnitQuaternion<f64>) -> [f64; 4] {
    let q = if q.w < 0.0 {
        -q.into_inner()
    } else {
        q.into_inner()
    };
    [q.w, q.i, q.j, q.k]
}

fn vec3(v: [f64; 3]) -> Vector3<f64> {
    Vector3::new(v[0], v[1], v[2])
}

/// Mix two geoms' contact parameters following MuJoCo's `mj_contactParam` rules.
pub fn mix_contact_params(g1: &Geom, g2: &Geom, geom1: usize, geom2: usize) -> ContactPair {
    let margin = g1.margin.max(g2.margin);
    let gap = g1.gap.max(g2.gap);

    let (dim, friction, solref, solimp) = if g1.priority != g2.priority {
        let hi = if g1.priority > g2.priority { g1 } else { g2 };
        let f = [
            hi.friction[0].max(MJ_MIN_MU),
            hi.friction[0].max(MJ_MIN_MU),
            hi.friction[1].max(MJ_MIN_MU),
            hi.friction[2].max(MJ_MIN_MU),
            hi.friction[2].max(MJ_MIN_MU),
        ];
        (hi.condim, f, hi.solref, hi.solimp)
    } else {
        let dim = g1.condim.max(g2.condim);
        let f0 = g1.friction[0].max(g2.friction[0]).max(MJ_MIN_MU);
        let f1 = g1.friction[1].max(g2.friction[1]).max(MJ_MIN_MU);
        let f2 = g1.friction[2].max(g2.friction[2]).max(MJ_MIN_MU);
        let friction = [f0, f0, f1, f2, f2];

        let mix_sum = g1.solmix + g2.solmix;
        let w = if mix_sum >= 1e-10 {
            g1.solmix / mix_sum
        } else {
            0.5
        };
        let solref = if (g1.solref[0] > 0.0 && g2.solref[0] > 0.0)
            || (g1.solref[0] < 0.0 && g2.solref[0] < 0.0)
        {
            [
                w * g1.solref[0] + (1.0 - w) * g2.solref[0],
                w * g1.solref[1] + (1.0 - w) * g2.solref[1],
            ]
        } else {
            [
                g1.solref[0].min(g2.solref[0]),
                g1.solref[1].min(g2.solref[1]),
            ]
        };
        let mut solimp = [0.0; 5];
        for k in 0..5 {
            solimp[k] = w * g1.solimp[k] + (1.0 - w) * g2.solimp[k];
        }
        (dim, friction, solref, solimp)
    };

    ContactPair {
        name: format!("pair_{}_{}", g1.name, g2.name),
        geom1,
        geom2,
        dim,
        friction,
        solref,
        solimp,
        margin,
        gap,
    }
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

    /// Expand `contype`/`conaffinity` into explicit [`ContactPair`]s when no
    /// explicit pairs are present.
    ///
    /// Mirrors MuJoCo's default collision filtering:
    /// - skip same body or same welded body (`weldid`);
    /// - skip parent-child body pairs (unless one body is world `0`);
    /// - skip world-world pairs and plane-plane pairs;
    /// - require `(g1.contype & g2.conaffinity) != 0 || (g2.contype & g1.conaffinity) != 0`;
    /// - when `feet_only` is true and `foot_geoms` is non-empty, keep only
    ///   pairs between world geoms and named foot geoms.
    pub fn generate_explicit_pairs(&mut self, feet_only: bool) {
        if !self.pairs.is_empty() {
            return;
        }
        let mut pairs = Vec::new();
        let n = self.geoms.len();
        for i in 0..n {
            for j in (i + 1)..n {
                let g1 = &self.geoms[i];
                let g2 = &self.geoms[j];
                if g1.body == g2.body {
                    continue;
                }
                if g1.body == 0 && g2.body == 0 {
                    continue;
                }
                if g1.kind == GeomType::Plane && g2.kind == GeomType::Plane {
                    continue;
                }
                let b1 = &self.bodies[g1.body];
                let b2 = &self.bodies[g2.body];
                if b1.weldid == b2.weldid {
                    continue;
                }
                // Filter parent-child bodies when neither is world (unless FILTERPARENT is disabled).
                let filter_parent = (self.options.disableflags & (1 << 9)) == 0;
                if filter_parent
                    && g1.body != 0
                    && g2.body != 0
                    && (b1.parent == g2.body || b2.parent == g1.body)
                {
                    continue;
                }
                let compatible =
                    ((g1.contype & g2.conaffinity) != 0) || ((g2.contype & g1.conaffinity) != 0);
                if !compatible {
                    continue;
                }
                if feet_only {
                    let is_foot = |name: &str| self.foot_geoms.iter().any(|f| f == name);
                    let world_foot =
                        (g1.body == 0 && is_foot(&g2.name)) || (g2.body == 0 && is_foot(&g1.name));
                    let any_world_pair =
                        self.foot_geoms.is_empty() && (g1.body == 0 || g2.body == 0);
                    if !world_foot && !any_world_pair {
                        continue;
                    }
                }
                // Canonical order: place world/plane geom first if present (matches MuJoCo).
                let (idx1, idx2) = if g2.kind == GeomType::Plane && g1.kind != GeomType::Plane {
                    (j, i)
                } else {
                    (i, j)
                };
                pairs.push(mix_contact_params(
                    &self.geoms[idx1],
                    &self.geoms[idx2],
                    idx1,
                    idx2,
                ));
            }
        }
        self.pairs = pairs;
    }

    /// Drop mesh geoms not referenced by any explicit contact pair and remap indices.
    pub fn drop_unpaired_meshes(&mut self) {
        let mut referenced = vec![false; self.geoms.len()];
        for pair in &self.pairs {
            if pair.geom1 < referenced.len() {
                referenced[pair.geom1] = true;
            }
            if pair.geom2 < referenced.len() {
                referenced[pair.geom2] = true;
            }
        }
        self.filter_geoms(|i, g| g.kind != GeomType::Mesh || referenced[i]);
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
        self.filter_geoms(|i, g| !g.is_visual() || referenced[i]);
    }

    fn filter_geoms(&mut self, keep: impl Fn(usize, &Geom) -> bool) {
        let mut remap = vec![usize::MAX; self.geoms.len()];
        let mut kept = Vec::with_capacity(self.geoms.len());
        for (i, geom) in self.geoms.iter().enumerate() {
            if keep(i, geom) {
                remap[i] = kept.len();
                kept.push(geom.clone());
            }
        }
        for pair in &mut self.pairs {
            pair.geom1 = remap[pair.geom1];
            pair.geom2 = remap[pair.geom2];
        }
        self.geoms = kept;
        self.rebuild_body_geom_ranges();
    }

    fn rebuild_body_geom_ranges(&mut self) {
        for body in &mut self.bodies {
            body.geomnum = 0;
            body.geomadr = 0;
        }
        for (i, geom) in self.geoms.iter().enumerate() {
            if let Some(body) = self.bodies.get_mut(geom.body) {
                if body.geomnum == 0 {
                    body.geomadr = i;
                }
                body.geomnum += 1;
            }
        }
    }

    /// Sort actuators by their target joint, as `export_robot.py` does.
    pub fn sort_actuators_by_joint(&mut self) {
        self.actuators
            .sort_by_key(|a| a.target.unwrap_or(usize::MAX));
    }

    /// Convert all joint actuators into affine PD position servos `(kp, kv)`.
    ///
    /// If an actuator was a pure torque motor (`biastype == 0`) with a `ctrlrange`,
    /// its torque range is migrated to `forcerange` before replacing `ctrlrange`
    /// with the target joint's position range.
    pub fn apply_servo(&mut self, kp: f64, kv: f64) {
        for act in &mut self.actuators {
            let Some(target) = act.target else {
                continue;
            };
            let Some(joint) = self.joints.get(target) else {
                continue;
            };
            // Torque motor -> position servo: preserve torque limits as force limits.
            if act.biastype == 0 && act.ctrllimited && !act.forcelimited {
                act.forcerange = act.ctrlrange;
                act.forcelimited = true;
            }
            act.dyntype = 0;
            act.gaintype = 0;
            act.biastype = 1;
            act.gainprm = vec![kp];
            act.biasprm = vec![0.0, -kp, -kv];
            act.gear = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
            if joint.limited {
                act.ctrlrange = joint.range;
                act.ctrllimited = true;
            } else {
                act.ctrllimited = false;
            }
        }
    }

    /// Apply optional `servo`, `kp`, `damping`, and `timestep` overrides.
    pub fn apply_export_overrides(&mut self, options: &ExportOptions) -> Result<()> {
        if let Some([kp, kv]) = options.servo {
            self.apply_servo(kp, kv);
        }
        if let Some(profile) = &options.profile {
            profile.apply_control_to_model(self);
            profile.apply_cameras_to_model(self)?;
        }
        if let Some(kp) = options.kp {
            for act in &mut self.actuators {
                if !act.gainprm.is_empty() {
                    act.gainprm[0] = kp;
                } else {
                    act.gainprm.push(kp);
                }
                if act.biastype == 1 {
                    if act.biasprm.len() < 2 {
                        act.biasprm.resize(2, 0.0);
                    }
                    act.biasprm[1] = -kp;
                }
            }
        }
        if let Some(arm) = options.default_armature {
            for dof in &mut self.dofs {
                let is_root_free = self
                    .joints
                    .get(dof.joint)
                    .is_some_and(|j| j.kind == JointType::Free);
                if !is_root_free && dof.armature == 0.0 {
                    dof.armature = arm;
                }
            }
        }
        if let Some(damping) = options.damping {
            for dof in &mut self.dofs {
                if dof.body > 1 {
                    dof.damping = damping;
                }
            }
        }
        if let Some(dt) = options.timestep {
            self.options.timestep = dt;
        }
        if let Some(integrator) = options.integrator {
            self.options.integrator = integrator;
        }
        if let Some(solver) = options.solver {
            self.options.solver = solver;
        }
        if let Some(max_iter) = options.max_iterations {
            self.options.iterations = self.options.iterations.clamp(1, max_iter.max(1));
        }
        if let Some(max_ls) = options.max_ls_iterations {
            self.options.ls_iterations = self.options.ls_iterations.clamp(1, max_ls.max(1));
        }
        Ok(())
    }

    /// Copy actuator `forcerange` limits onto the target joint's `actfrcrange`,
    /// mirroring `export_robot.py`'s actuator force-limit migration.
    pub fn move_force_limits_to_joints(&mut self) {
        for act in &self.actuators {
            let Some(target) = act.target else {
                continue;
            };
            if !act.forcelimited {
                continue;
            }
            if let Some(joint) = self.joints.get_mut(target) {
                if !joint.actfrclimited {
                    joint.actfrcrange = act.forcerange;
                    joint.actfrclimited = true;
                } else {
                    joint.actfrcrange = [
                        joint.actfrcrange[0].max(act.forcerange[0]),
                        joint.actfrcrange[1].min(act.forcerange[1]),
                    ];
                }
            }
        }
    }

    /// Fuse static non-world child bodies (`jntnum == 0 && parent > 0`) into
    /// their parent body using exact rigid-body inertia composition, and
    /// transform their geoms into the parent frame.
    pub fn fusestatic(&mut self) {
        // Process leaves-to-root so chains of static bodies collapse cleanly.
        let mut removed = vec![false; self.bodies.len()];
        for b in (1..self.bodies.len()).rev() {
            if self.bodies[b].jntnum != 0 || self.bodies[b].parent == 0 {
                continue;
            }
            let p = self.bodies[b].parent;
            let child = self.bodies[b].clone();
            let parent = self.bodies[p].clone();

            let q_cb = quat_from_wxyz(child.quat);
            let p_cb = vec3(child.pos);

            // Transform child geoms into parent frame.
            for geom in &mut self.geoms {
                if geom.body == b {
                    let g_pos = p_cb + q_cb * vec3(geom.pos);
                    let g_quat = q_cb * quat_from_wxyz(geom.quat);
                    geom.body = p;
                    geom.pos = [g_pos.x, g_pos.y, g_pos.z];
                    geom.quat = wxyz_from_quat(g_quat);
                }
            }
            for cam in &mut self.cameras {
                if cam.body == b {
                    let c_pos = p_cb + q_cb * vec3(cam.pos);
                    let c_quat = q_cb * quat_from_wxyz(cam.quat);
                    cam.body = p;
                    cam.pos = [c_pos.x, c_pos.y, c_pos.z];
                    cam.quat = wxyz_from_quat(c_quat);
                }
                if cam.target_body == Some(b) {
                    cam.target_body = Some(p);
                }
            }
            // Reparent any children of `b` (if any remained, though we iterate bottom-up).
            for other in &mut self.bodies {
                if other.parent == b {
                    let o_pos = p_cb + q_cb * vec3(other.pos);
                    let o_quat = q_cb * quat_from_wxyz(other.quat);
                    other.parent = p;
                    other.pos = [o_pos.x, o_pos.y, o_pos.z];
                    other.quat = wxyz_from_quat(o_quat);
                }
            }

            // Combine inertial properties in parent frame.
            let m1 = parent.mass;
            let m2 = child.mass;
            let m_tot = m1 + m2;
            if m_tot > 0.0 && m2 > 0.0 {
                let c1 = vec3(parent.ipos);
                let c2 = p_cb + q_cb * vec3(child.ipos);
                let c = (c1 * m1 + c2 * m2) / m_tot;

                let r1 = quat_from_wxyz(parent.iquat)
                    .to_rotation_matrix()
                    .into_inner();
                let r2 = (q_cb * quat_from_wxyz(child.iquat))
                    .to_rotation_matrix()
                    .into_inner();
                let i1_local = Matrix3::from_diagonal(&vec3(parent.inertia));
                let i2_local = Matrix3::from_diagonal(&vec3(child.inertia));

                let d1 = c1 - c;
                let d2 = c2 - c;
                let shift = |m: f64, d: Vector3<f64>| {
                    Matrix3::identity() * (m * d.norm_squared()) - (d * d.transpose()) * m
                };
                let i_tot = r1 * i1_local * r1.transpose()
                    + shift(m1, d1)
                    + r2 * i2_local * r2.transpose()
                    + shift(m2, d2);
                let sym = (i_tot + i_tot.transpose()) * 0.5;
                let eigen = SymmetricEigen::new(sym);
                let mut r_eig = eigen.eigenvectors;
                // Ensure right-handed rotation matrix (det = +1).
                if r_eig.determinant() < 0.0 {
                    r_eig.column_mut(2).neg_mut();
                }
                let q_eig = UnitQuaternion::from_rotation_matrix(
                    &nalgebra::Rotation3::from_matrix_unchecked(r_eig),
                );
                let p_body = &mut self.bodies[p];
                p_body.mass = m_tot;
                p_body.ipos = [c.x, c.y, c.z];
                p_body.iquat = wxyz_from_quat(q_eig);
                p_body.inertia = [
                    eigen.eigenvalues[0].max(0.0),
                    eigen.eigenvalues[1].max(0.0),
                    eigen.eigenvalues[2].max(0.0),
                ];
            }
            removed[b] = true;
        }

        if !removed.iter().any(|&r| r) {
            return;
        }

        // Compact bodies and remap all body references.
        let mut remap = vec![0usize; self.bodies.len()];
        let mut kept = Vec::with_capacity(self.bodies.len());
        for (i, body) in self.bodies.iter().enumerate() {
            if !removed[i] {
                remap[i] = kept.len();
                kept.push(body.clone());
            }
        }
        for body in &mut kept {
            body.parent = remap[body.parent];
            body.rootid = remap[body.rootid];
            body.weldid = remap[body.weldid];
        }
        for joint in &mut self.joints {
            joint.body = remap[joint.body];
        }
        for dof in &mut self.dofs {
            dof.body = remap[dof.body];
        }
        for geom in &mut self.geoms {
            geom.body = remap[geom.body];
        }
        for cam in &mut self.cameras {
            cam.body = remap[cam.body];
            cam.target_body = cam.target_body.map(|t| remap[t]);
        }
        self.bodies = kept;
        self.rebuild_body_geom_ranges();
    }

    /// Ensure `dof.invweight0` has finite positive values (preserving MuJoCo's
    /// compiled values when already populated).
    pub fn ensure_invweight(&mut self) {
        for dof in &mut self.dofs {
            if !dof.invweight0[0].is_finite() || dof.invweight0[0] <= 0.0 {
                let m0 = if dof.m0.is_finite() && dof.m0 > 1e-9 {
                    dof.m0
                } else {
                    1.0
                };
                dof.invweight0[0] = 1.0 / m0;
            }
        }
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

    /// The locomotion contact model matching upstream `export_robot.py --locomotion`:
    /// pyramidal cone, `condim <= 3`, and zero contact margin/gap. Does NOT silently
    /// override integrator, solver, or iteration counts (those require explicit opt-in
    /// fields on [`ExportOptions`]).
    pub fn apply_locomotion(&mut self) {
        self.options.cone = 0; // pyramidal
        self.options.noslip_iterations = 0;
        for pair in &mut self.pairs {
            pair.dim = pair.dim.min(3);
            pair.margin = 0.0;
            pair.gap = 0.0;
        }
    }

    /// Emit a canonical, self-contained MJCF XML (`OUT.xml`) representing this
    /// exported `EngineModel` with explicit `<contact><pair .../>` entries.
    pub fn to_mjcf_xml(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "<mujoco model=\"{}\">", xml_escape(&self.robot));
        let _ = writeln!(out, "  <compiler angle=\"radian\"/>");
        let integrator = match self.options.integrator {
            0 => "Euler",
            1 => "RK4",
            2 => "implicit",
            _ => "implicitfast",
        };
        let solver = match self.options.solver {
            0 => "PGS",
            1 => "CG",
            _ => "Newton",
        };
        let cone = if self.options.cone == 1 {
            "elliptic"
        } else {
            "pyramidal"
        };
        let _ = writeln!(
            out,
            "  <option timestep=\"{}\" gravity=\"{} {} {}\" integrator=\"{integrator}\" solver=\"{solver}\" cone=\"{cone}\" iterations=\"{}\" ls_iterations=\"{}\" impratio=\"{}\" noslip_iterations=\"{}\" noslip_tolerance=\"{}\">",
            FmtG(self.options.timestep),
            FmtG(self.options.gravity[0]),
            FmtG(self.options.gravity[1]),
            FmtG(self.options.gravity[2]),
            self.options.iterations,
            self.options.ls_iterations,
            FmtG(self.options.impratio),
            self.options.noslip_iterations,
            FmtG(self.options.noslip_tolerance),
        );
        if (self.options.disableflags & (1 << 16)) != 0 {
            let _ = writeln!(out, "    <flag eulerdamp=\"disable\"/>");
        }
        let _ = writeln!(out, "  </option>");

        if !self.meshes.is_empty() || !self.hfields.is_empty() {
            let _ = writeln!(out, "  <asset>");
            for mesh in &self.meshes {
                let verts: String = mesh
                    .vert
                    .iter()
                    .flat_map(|v| v.iter().copied())
                    .map(|c| format!("{}", FmtG(c)))
                    .collect::<Vec<_>>()
                    .join(" ");
                let _ = write!(
                    out,
                    "    <mesh name=\"{}\" vertex=\"{verts}\"",
                    xml_escape(&mesh.name)
                );
                if !mesh.face.is_empty() {
                    let faces: String = mesh
                        .face
                        .iter()
                        .flat_map(|f| f.iter().copied())
                        .map(|idx| idx.to_string())
                        .collect::<Vec<_>>()
                        .join(" ");
                    let _ = write!(out, " face=\"{faces}\"");
                }
                let _ = writeln!(out, "/>");
            }
            for hf in &self.hfields {
                let _ = writeln!(
                    out,
                    "    <hfield name=\"{}\" nrow=\"{}\" ncol=\"{}\" size=\"{} {} {} {}\"/>",
                    xml_escape(&hf.name),
                    hf.nrow,
                    hf.ncol,
                    FmtG(hf.size[0]),
                    FmtG(hf.size[1]),
                    FmtG(hf.size[2]),
                    FmtG(hf.size[3]),
                );
            }
            let _ = writeln!(out, "  </asset>");
        }

        // Collect per-body spatial tendon sites so they can be emitted inside their parent body.
        let mut body_sites: Vec<Vec<(String, [f64; 3])>> = vec![Vec::new(); self.bodies.len()];
        for (ti, tendon) in self.tendons.iter().enumerate() {
            if tendon.kind == TendonType::Spatial {
                for (si, &(body_idx, pos)) in tendon.sites.iter().enumerate() {
                    if body_idx < body_sites.len() {
                        body_sites[body_idx].push((format!("__t{ti}_s{si}"), pos));
                    }
                }
            }
        }

        // Worldbody and recursive kinematic tree.
        let mut children = vec![Vec::new(); self.bodies.len()];
        for b in 1..self.bodies.len() {
            children[self.bodies[b].parent].push(b);
        }
        let _ = writeln!(out, "  <worldbody>");
        for geom in self.geoms.iter().filter(|g| g.body == 0) {
            write_geom_xml(&mut out, self, geom, 4);
        }
        for (site_name, pos) in &body_sites[0] {
            let _ = writeln!(
                out,
                "    <site name=\"{}\" pos=\"{} {} {}\"/>",
                xml_escape(site_name),
                FmtG(pos[0]),
                FmtG(pos[1]),
                FmtG(pos[2]),
            );
        }
        for cam in self.cameras.iter().filter(|c| c.body == 0) {
            write_camera_xml(&mut out, self, cam, 4);
        }
        for &root in &children[0] {
            write_body_xml(&mut out, self, &children, &body_sites, root, 4);
        }
        let _ = writeln!(out, "  </worldbody>");

        if !self.pairs.is_empty() {
            let _ = writeln!(out, "  <contact>");
            for pair in &self.pairs {
                let g1_names = expanded_geom_names(self, &self.geoms[pair.geom1]);
                let g2_names = expanded_geom_names(self, &self.geoms[pair.geom2]);
                let multi = g1_names.len() * g2_names.len() > 1;
                let mut sub_idx = 0usize;
                for g1 in &g1_names {
                    for g2 in &g2_names {
                        let pair_name = if multi {
                            format!("{}_{}", pair.name, sub_idx)
                        } else {
                            pair.name.clone()
                        };
                        sub_idx += 1;
                        let _ = writeln!(
                            out,
                            "    <pair name=\"{}\" geom1=\"{}\" geom2=\"{}\" condim=\"{}\" friction=\"{} {} {} {} {}\" solref=\"{} {}\" solimp=\"{} {} {} {} {}\" margin=\"{}\" gap=\"{}\"/>",
                            xml_escape(&pair_name),
                            xml_escape(g1),
                            xml_escape(g2),
                            pair.dim,
                            FmtG(pair.friction[0]),
                            FmtG(pair.friction[1]),
                            FmtG(pair.friction[2]),
                            FmtG(pair.friction[3]),
                            FmtG(pair.friction[4]),
                            FmtG(pair.solref[0]),
                            FmtG(pair.solref[1]),
                            FmtG(pair.solimp[0]),
                            FmtG(pair.solimp[1]),
                            FmtG(pair.solimp[2]),
                            FmtG(pair.solimp[3]),
                            FmtG(pair.solimp[4]),
                            FmtG(pair.margin),
                            FmtG(pair.gap),
                        );
                    }
                }
            }
            let _ = writeln!(out, "  </contact>");
        }

        if !self.equalities.is_empty() {
            let _ = writeln!(out, "  <equality>");
            for eq in &self.equalities {
                let active = if eq.active { "true" } else { "false" };
                match eq.kind {
                    EqualityType::Joint => {
                        let j1 = &self.joints[eq.obj1].name;
                        let _ = write!(
                            out,
                            "    <joint name=\"{}\" active=\"{active}\" joint1=\"{}\"",
                            xml_escape(&eq.name),
                            xml_escape(j1),
                        );
                        if eq.obj2 < self.joints.len() {
                            let _ = write!(
                                out,
                                " joint2=\"{}\"",
                                xml_escape(&self.joints[eq.obj2].name)
                            );
                        }
                        let _ = writeln!(
                            out,
                            " polycoef=\"{} {} {} {} {}\" solref=\"{} {}\" solimp=\"{} {} {} {} {}\"/>",
                            FmtG(eq.data[0]),
                            FmtG(eq.data[1]),
                            FmtG(eq.data[2]),
                            FmtG(eq.data[3]),
                            FmtG(eq.data[4]),
                            FmtG(eq.solref[0]),
                            FmtG(eq.solref[1]),
                            FmtG(eq.solimp[0]),
                            FmtG(eq.solimp[1]),
                            FmtG(eq.solimp[2]),
                            FmtG(eq.solimp[3]),
                            FmtG(eq.solimp[4]),
                        );
                    }
                    EqualityType::Connect => {
                        let b1 = &self.bodies[eq.obj1].name;
                        let b2 = &self.bodies[eq.obj2].name;
                        let _ = writeln!(
                            out,
                            "    <connect name=\"{}\" active=\"{active}\" body1=\"{}\" body2=\"{}\" anchor=\"{} {} {}\" solref=\"{} {}\" solimp=\"{} {} {} {} {}\"/>",
                            xml_escape(&eq.name),
                            xml_escape(b1),
                            xml_escape(b2),
                            FmtG(eq.data[0]),
                            FmtG(eq.data[1]),
                            FmtG(eq.data[2]),
                            FmtG(eq.solref[0]),
                            FmtG(eq.solref[1]),
                            FmtG(eq.solimp[0]),
                            FmtG(eq.solimp[1]),
                            FmtG(eq.solimp[2]),
                            FmtG(eq.solimp[3]),
                            FmtG(eq.solimp[4]),
                        );
                    }
                    EqualityType::Weld => {
                        let b1 = &self.bodies[eq.obj1].name;
                        let b2 = &self.bodies[eq.obj2].name;
                        let _ = writeln!(
                            out,
                            "    <weld name=\"{}\" active=\"{active}\" body1=\"{}\" body2=\"{}\" relpose=\"{} {} {} {} {} {} {}\" solref=\"{} {}\" solimp=\"{} {} {} {} {}\"/>",
                            xml_escape(&eq.name),
                            xml_escape(b1),
                            xml_escape(b2),
                            FmtG(eq.data[3]),
                            FmtG(eq.data[4]),
                            FmtG(eq.data[5]),
                            FmtG(eq.data[6]),
                            FmtG(eq.data[7]),
                            FmtG(eq.data[8]),
                            FmtG(eq.data[9]),
                            FmtG(eq.solref[0]),
                            FmtG(eq.solref[1]),
                            FmtG(eq.solimp[0]),
                            FmtG(eq.solimp[1]),
                            FmtG(eq.solimp[2]),
                            FmtG(eq.solimp[3]),
                            FmtG(eq.solimp[4]),
                        );
                    }
                }
            }
            let _ = writeln!(out, "  </equality>");
        }

        if !self.tendons.is_empty() {
            let _ = writeln!(out, "  <tendon>");
            for (ti, tendon) in self.tendons.iter().enumerate() {
                let tag = match tendon.kind {
                    TendonType::Fixed => "fixed",
                    TendonType::Spatial => "spatial",
                };
                let _ = write!(
                    out,
                    "    <{tag} name=\"{}\" stiffness=\"{}\" damping=\"{}\" springlength=\"{}\"",
                    xml_escape(&tendon.name),
                    FmtG(tendon.stiffness),
                    FmtG(tendon.damping),
                    FmtG(tendon.lengthspring),
                );
                if tendon.limited {
                    let _ = write!(
                        out,
                        " limited=\"true\" range=\"{} {}\" margin=\"{}\" solreflimit=\"{} {}\" solimplimit=\"{} {} {} {} {}\"",
                        FmtG(tendon.range[0]),
                        FmtG(tendon.range[1]),
                        FmtG(tendon.margin),
                        FmtG(tendon.solref_lim[0]),
                        FmtG(tendon.solref_lim[1]),
                        FmtG(tendon.solimp_lim[0]),
                        FmtG(tendon.solimp_lim[1]),
                        FmtG(tendon.solimp_lim[2]),
                        FmtG(tendon.solimp_lim[3]),
                        FmtG(tendon.solimp_lim[4]),
                    );
                }
                let _ = writeln!(out, ">");
                match tendon.kind {
                    TendonType::Fixed => {
                        for &(jidx, coef) in &tendon.joints {
                            let _ = writeln!(
                                out,
                                "      <joint joint=\"{}\" coef=\"{}\"/>",
                                xml_escape(&self.joints[jidx].name),
                                FmtG(coef),
                            );
                        }
                    }
                    TendonType::Spatial => {
                        for si in 0..tendon.sites.len() {
                            let _ = writeln!(out, "      <site site=\"__t{ti}_s{si}\"/>");
                        }
                    }
                }
                let _ = writeln!(out, "    </{tag}>");
            }
            let _ = writeln!(out, "  </tendon>");
        }

        if !self.actuators.is_empty() {
            let _ = writeln!(out, "  <actuator>");
            for act in &self.actuators {
                let (target_attr, target_name) = if act.trntype == 3 {
                    let name = act
                        .tendon_target
                        .and_then(|t| self.tendons.get(t))
                        .map_or(act.target_name.as_str(), |t| t.name.as_str());
                    ("tendon", name)
                } else {
                    let name = act
                        .target
                        .and_then(|j| self.joints.get(j))
                        .map_or(act.target_name.as_str(), |j| j.name.as_str());
                    ("joint", name)
                };
                if act.gaintype == 2 && act.biastype == 2 {
                    let fmt_prm = |vals: &[f64]| -> String {
                        vals.iter()
                            .map(|&v| format!("{}", FmtG(v)))
                            .collect::<Vec<_>>()
                            .join(" ")
                    };
                    let dyntype = if act.dyntype == 3 { "muscle" } else { "none" };
                    let _ = write!(
                        out,
                        "    <general name=\"{}\" {target_attr}=\"{}\" dyntype=\"{dyntype}\" gaintype=\"muscle\" biastype=\"muscle\" gainprm=\"{}\" biasprm=\"{}\" gear=\"{}\"",
                        xml_escape(&act.name),
                        xml_escape(target_name),
                        fmt_prm(&act.gainprm),
                        fmt_prm(&act.biasprm),
                        FmtG(act.gear[0]),
                    );
                    if !act.dynprm.is_empty() {
                        let _ = write!(out, " dynprm=\"{}\"", fmt_prm(&act.dynprm));
                    }
                    if act.lengthrange[1] > act.lengthrange[0] {
                        let _ = write!(
                            out,
                            " lengthrange=\"{} {}\"",
                            FmtG(act.lengthrange[0]),
                            FmtG(act.lengthrange[1]),
                        );
                    }
                } else {
                    let gain = act.gainprm.first().copied().unwrap_or(1.0);
                    let bias0 = act.biasprm.first().copied().unwrap_or(0.0);
                    let bias1 = act.biasprm.get(1).copied().unwrap_or(0.0);
                    let bias2 = act.biasprm.get(2).copied().unwrap_or(0.0);
                    let biastype = if act.biastype == 1 { "affine" } else { "none" };
                    let _ = write!(
                        out,
                        "    <general name=\"{}\" {target_attr}=\"{}\" gaintype=\"fixed\" biastype=\"{biastype}\" gainprm=\"{}\" biasprm=\"{} {} {}\" gear=\"{}\"",
                        xml_escape(&act.name),
                        xml_escape(target_name),
                        FmtG(gain),
                        FmtG(bias0),
                        FmtG(bias1),
                        FmtG(bias2),
                        FmtG(act.gear[0]),
                    );
                }
                if act.ctrllimited {
                    let _ = write!(
                        out,
                        " ctrllimited=\"true\" ctrlrange=\"{} {}\"",
                        FmtG(act.ctrlrange[0]),
                        FmtG(act.ctrlrange[1]),
                    );
                }
                if act.forcelimited {
                    let _ = write!(
                        out,
                        " forcelimited=\"true\" forcerange=\"{} {}\"",
                        FmtG(act.forcerange[0]),
                        FmtG(act.forcerange[1]),
                    );
                }
                let _ = writeln!(out, "/>");
            }
            let _ = writeln!(out, "  </actuator>");
        }

        if !self.init_qpos.is_empty() {
            let qpos_str: String = self
                .init_qpos
                .iter()
                .map(|&v| format!("{}", FmtG(v)))
                .collect::<Vec<_>>()
                .join(" ");
            let _ = writeln!(out, "  <keyframe>");
            let _ = writeln!(out, "    <key name=\"home\" qpos=\"{qpos_str}\"/>");
            let _ = writeln!(out, "  </keyframe>");
        }

        let _ = writeln!(out, "</mujoco>");
        out
    }

    /// Write both `OUT.xml` and `OUT.json` to disk.
    pub fn write_exported(
        &self,
        xml_path: impl AsRef<Path>,
        json_path: impl AsRef<Path>,
        options: &ExportOptions,
    ) -> Result<()> {
        std::fs::write(xml_path, self.to_mjcf_xml())?;
        let meta = self.meta(options);
        std::fs::write(json_path, serde_json::to_vec_pretty(&meta)?)?;
        Ok(())
    }
}

struct FmtG(f64);

impl std::fmt::Display for FmtG {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.0 == 0.0 {
            f.write_str("0")
        } else {
            write!(f, "{:.12}", self.0)
        }
    }
}

fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

fn geom_type_xml(kind: GeomType) -> &'static str {
    match kind {
        GeomType::Plane => "plane",
        GeomType::Hfield => "hfield",
        GeomType::Sphere => "sphere",
        GeomType::Capsule => "capsule",
        GeomType::Ellipsoid => "ellipsoid",
        GeomType::Cylinder => "cylinder",
        GeomType::Box => "box",
        GeomType::Mesh => "mesh",
        GeomType::Sdf => "sdf",
        GeomType::BoxTerrain => "box",
    }
}

fn expanded_geom_names(model: &EngineModel, geom: &Geom) -> Vec<String> {
    if geom.kind == GeomType::BoxTerrain
        && geom.dataid >= 0
        && let Some(bt) = model.box_terrains.get(geom.dataid as usize)
    {
        let mut names = Vec::with_capacity(bt.boxes.len() + 1);
        names.push(format!("{}_base", geom.name));
        for i in 0..bt.boxes.len() {
            names.push(format!("{}_b{i}", geom.name));
        }
        return names;
    }
    vec![geom.name.clone()]
}

fn write_geom_xml(out: &mut String, model: &EngineModel, geom: &Geom, indent: usize) {
    let pad = " ".repeat(indent);
    match geom.kind {
        GeomType::Mesh if geom.dataid >= 0 => {
            if let Some(mesh) = model.meshes.get(geom.dataid as usize) {
                let _ = writeln!(
                    out,
                    "{pad}<geom name=\"{}\" type=\"mesh\" mesh=\"{}\" pos=\"{} {} {}\" quat=\"{} {} {} {}\" contype=\"0\" conaffinity=\"0\" group=\"{}\"/>",
                    xml_escape(&geom.name),
                    xml_escape(&mesh.name),
                    FmtG(geom.pos[0]),
                    FmtG(geom.pos[1]),
                    FmtG(geom.pos[2]),
                    FmtG(geom.quat[0]),
                    FmtG(geom.quat[1]),
                    FmtG(geom.quat[2]),
                    FmtG(geom.quat[3]),
                    geom.group,
                );
                return;
            }
        }
        GeomType::Hfield if geom.dataid >= 0 => {
            if let Some(hf) = model.hfields.get(geom.dataid as usize) {
                let _ = writeln!(
                    out,
                    "{pad}<geom name=\"{}\" type=\"hfield\" hfield=\"{}\" pos=\"{} {} {}\" quat=\"{} {} {} {}\" contype=\"0\" conaffinity=\"0\" group=\"{}\"/>",
                    xml_escape(&geom.name),
                    xml_escape(&hf.name),
                    FmtG(geom.pos[0]),
                    FmtG(geom.pos[1]),
                    FmtG(geom.pos[2]),
                    FmtG(geom.quat[0]),
                    FmtG(geom.quat[1]),
                    FmtG(geom.quat[2]),
                    FmtG(geom.quat[3]),
                    geom.group,
                );
                return;
            }
        }
        GeomType::BoxTerrain if geom.dataid >= 0 => {
            if let Some(bt) = model.box_terrains.get(geom.dataid as usize) {
                let _ = writeln!(
                    out,
                    "{pad}<geom name=\"{}_base\" type=\"plane\" pos=\"0 0 {}\" size=\"0 0 1\" contype=\"0\" conaffinity=\"0\" group=\"{}\"/>",
                    xml_escape(&geom.name),
                    FmtG(bt.base_z),
                    geom.group,
                );
                for (i, b) in bt.boxes.iter().enumerate() {
                    let cx = 0.5 * (b[0] + b[3]);
                    let cy = 0.5 * (b[1] + b[4]);
                    let cz = 0.5 * (b[2] + b[5]);
                    let hx = (0.5 * (b[3] - b[0])).max(1e-6);
                    let hy = (0.5 * (b[4] - b[1])).max(1e-6);
                    let hz = (0.5 * (b[5] - b[2])).max(1e-6);
                    let _ = writeln!(
                        out,
                        "{pad}<geom name=\"{}_b{i}\" type=\"box\" pos=\"{} {} {}\" size=\"{} {} {}\" contype=\"0\" conaffinity=\"0\" group=\"{}\"/>",
                        xml_escape(&geom.name),
                        FmtG(cx),
                        FmtG(cy),
                        FmtG(cz),
                        FmtG(hx),
                        FmtG(hy),
                        FmtG(hz),
                        geom.group,
                    );
                }
                return;
            }
        }
        _ => {}
    }
    let size = match geom.kind {
        GeomType::Sphere => format!("{}", FmtG(geom.size[0])),
        GeomType::Capsule | GeomType::Cylinder => {
            format!("{} {}", FmtG(geom.size[0]), FmtG(geom.size[1]))
        }
        _ => format!(
            "{} {} {}",
            FmtG(geom.size[0]),
            FmtG(geom.size[1]),
            FmtG(geom.size[2])
        ),
    };
    let _ = writeln!(
        out,
        "{pad}<geom name=\"{}\" type=\"{}\" pos=\"{} {} {}\" quat=\"{} {} {} {}\" size=\"{size}\" contype=\"0\" conaffinity=\"0\" group=\"{}\"/>",
        xml_escape(&geom.name),
        geom_type_xml(geom.kind),
        FmtG(geom.pos[0]),
        FmtG(geom.pos[1]),
        FmtG(geom.pos[2]),
        FmtG(geom.quat[0]),
        FmtG(geom.quat[1]),
        FmtG(geom.quat[2]),
        FmtG(geom.quat[3]),
        geom.group,
    );
}

fn camera_mode_xml(mode: CameraMode) -> &'static str {
    match mode {
        CameraMode::Fixed => "fixed",
        CameraMode::Track => "track",
        CameraMode::TrackCom => "trackcom",
        CameraMode::TargetBody => "targetbody",
        CameraMode::TargetBodyCom => "targetbodycom",
    }
}

fn write_camera_xml(out: &mut String, model: &EngineModel, cam: &Camera, indent: usize) {
    let pad = " ".repeat(indent);
    let has_intrinsics =
        cam.sensorsize != [0.0, 0.0] || cam.intrinsic[0] != 0.0 || cam.intrinsic[1] != 0.0;
    let _ = write!(
        out,
        "{pad}<camera name=\"{}\" mode=\"{}\" pos=\"{} {} {}\" quat=\"{} {} {} {}\" ipd=\"{}\"",
        xml_escape(&cam.name),
        camera_mode_xml(cam.mode),
        FmtG(cam.pos[0]),
        FmtG(cam.pos[1]),
        FmtG(cam.pos[2]),
        FmtG(cam.quat[0]),
        FmtG(cam.quat[1]),
        FmtG(cam.quat[2]),
        FmtG(cam.quat[3]),
        FmtG(cam.ipd),
    );
    if !has_intrinsics {
        let _ = write!(out, " fovy=\"{}\"", FmtG(cam.fovy));
    }
    if cam.projection == CameraProjection::Orthographic {
        let _ = write!(out, " orthographic=\"true\"");
    }
    if let Some(tb) = cam.target_body
        && let Some(target) = model.bodies.get(tb)
    {
        let _ = write!(out, " target=\"{}\"", xml_escape(&target.name));
    }
    if cam.resolution[0] > 0 && cam.resolution[1] > 0 {
        let _ = write!(
            out,
            " resolution=\"{} {}\"",
            cam.resolution[0], cam.resolution[1]
        );
    }
    if cam.sensorsize != [0.0, 0.0] {
        let _ = write!(
            out,
            " sensorsize=\"{} {}\"",
            FmtG(cam.sensorsize[0]),
            FmtG(cam.sensorsize[1]),
        );
    }
    if cam.intrinsic[0] != 0.0 || cam.intrinsic[1] != 0.0 {
        let attr = if cam.sensorsize != [0.0, 0.0] {
            "focal"
        } else {
            "focalpixel"
        };
        let _ = write!(
            out,
            " {attr}=\"{} {}\"",
            FmtG(cam.intrinsic[0]),
            FmtG(cam.intrinsic[1]),
        );
    }
    if cam.intrinsic[2] != 0.0 || cam.intrinsic[3] != 0.0 {
        let attr = if cam.sensorsize != [0.0, 0.0] {
            "principal"
        } else {
            "principalpixel"
        };
        let _ = write!(
            out,
            " {attr}=\"{} {}\"",
            FmtG(cam.intrinsic[2]),
            FmtG(cam.intrinsic[3]),
        );
    }
    let _ = writeln!(out, "/>");
}

fn write_body_xml(
    out: &mut String,
    model: &EngineModel,
    children: &[Vec<usize>],
    body_sites: &[Vec<(String, [f64; 3])>],
    b: usize,
    indent: usize,
) {
    let pad = " ".repeat(indent);
    let inner = " ".repeat(indent + 2);
    let body = &model.bodies[b];
    let _ = writeln!(
        out,
        "{pad}<body name=\"{}\" pos=\"{} {} {}\" quat=\"{} {} {} {}\" gravcomp=\"{}\">",
        xml_escape(&body.name),
        FmtG(body.pos[0]),
        FmtG(body.pos[1]),
        FmtG(body.pos[2]),
        FmtG(body.quat[0]),
        FmtG(body.quat[1]),
        FmtG(body.quat[2]),
        FmtG(body.quat[3]),
        FmtG(body.gravcomp),
    );
    let _ = writeln!(
        out,
        "{inner}<inertial pos=\"{} {} {}\" quat=\"{} {} {} {}\" mass=\"{}\" diaginertia=\"{} {} {}\"/>",
        FmtG(body.ipos[0]),
        FmtG(body.ipos[1]),
        FmtG(body.ipos[2]),
        FmtG(body.iquat[0]),
        FmtG(body.iquat[1]),
        FmtG(body.iquat[2]),
        FmtG(body.iquat[3]),
        FmtG(body.mass),
        FmtG(body.inertia[0]),
        FmtG(body.inertia[1]),
        FmtG(body.inertia[2]),
    );
    for j in body.jntadr..body.jntadr + body.jntnum {
        if let Some(joint) = model.joints.get(j) {
            match joint.kind {
                JointType::Free => {
                    let _ = writeln!(
                        out,
                        "{inner}<freejoint name=\"{}\"/>",
                        xml_escape(&joint.name)
                    );
                }
                JointType::Hinge | JointType::Slide | JointType::Ball => {
                    let kind = match joint.kind {
                        JointType::Hinge => "hinge",
                        JointType::Slide => "slide",
                        JointType::Ball => "ball",
                        JointType::Free => "free",
                    };
                    let dof = model.dofs.get(joint.dofadr);
                    let armature = dof.map_or(0.0, |d| d.armature);
                    let damping = dof.map_or(0.0, |d| d.damping);
                    let frictionloss = dof.map_or(0.0, |d| d.frictionloss);
                    let _ = write!(
                        out,
                        "{inner}<joint name=\"{}\" type=\"{kind}\" armature=\"{}\" damping=\"{}\"",
                        xml_escape(&joint.name),
                        FmtG(armature),
                        FmtG(damping),
                    );
                    if joint.kind != JointType::Ball {
                        let _ = write!(
                            out,
                            " axis=\"{} {} {}\"",
                            FmtG(joint.axis[0]),
                            FmtG(joint.axis[1]),
                            FmtG(joint.axis[2]),
                        );
                    }
                    if joint.pos != [0.0, 0.0, 0.0] {
                        let _ = write!(
                            out,
                            " pos=\"{} {} {}\"",
                            FmtG(joint.pos[0]),
                            FmtG(joint.pos[1]),
                            FmtG(joint.pos[2]),
                        );
                    }
                    if frictionloss > 0.0
                        && let Some(d) = dof
                    {
                        let _ = write!(
                            out,
                            " frictionloss=\"{}\" solreffriction=\"{} {}\" solimpfriction=\"{} {} {} {} {}\"",
                            FmtG(frictionloss),
                            FmtG(d.solref[0]),
                            FmtG(d.solref[1]),
                            FmtG(d.solimp[0]),
                            FmtG(d.solimp[1]),
                            FmtG(d.solimp[2]),
                            FmtG(d.solimp[3]),
                            FmtG(d.solimp[4]),
                        );
                    }
                    if joint.limited {
                        let _ = write!(
                            out,
                            " limited=\"true\" range=\"{} {}\" solreflimit=\"{} {}\" solimplimit=\"{} {} {} {} {}\"",
                            FmtG(joint.range[0]),
                            FmtG(joint.range[1]),
                            FmtG(joint.solref[0]),
                            FmtG(joint.solref[1]),
                            FmtG(joint.solimp[0]),
                            FmtG(joint.solimp[1]),
                            FmtG(joint.solimp[2]),
                            FmtG(joint.solimp[3]),
                            FmtG(joint.solimp[4]),
                        );
                    }
                    if joint.actfrclimited {
                        let _ = write!(
                            out,
                            " actuatorfrclimited=\"true\" actuatorfrcrange=\"{} {}\"",
                            FmtG(joint.actfrcrange[0]),
                            FmtG(joint.actfrcrange[1]),
                        );
                    }
                    let _ = writeln!(out, "/>");
                }
            }
        }
    }
    for geom in model.geoms.iter().filter(|g| g.body == b) {
        write_geom_xml(out, model, geom, indent + 2);
    }
    for (site_name, pos) in &body_sites[b] {
        let _ = writeln!(
            out,
            "{inner}<site name=\"{}\" pos=\"{} {} {}\"/>",
            xml_escape(site_name),
            FmtG(pos[0]),
            FmtG(pos[1]),
            FmtG(pos[2]),
        );
    }
    for cam in model.cameras.iter().filter(|c| c.body == b) {
        write_camera_xml(out, model, cam, indent + 2);
    }
    for &child in &children[b] {
        write_body_xml(out, model, children, body_sites, child, indent + 2);
    }
    let _ = writeln!(out, "{pad}</body>");
}

/// Inline `<include file="..."/>` directives and strip visual mesh references
/// so raw vendor MJCFs whose visual STL files are not vendored can be compiled
/// by MuJoCo without altering any collision geometry or dynamics.
pub fn preprocess_mjcf_strip_visual_meshes(path: &Path) -> Result<String> {
    let raw = std::fs::read_to_string(path)?;
    let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
    let inlined = inline_includes(&raw, base_dir)?;
    Ok(strip_visual_mesh_tags(&inlined))
}

/// Ensure the MJCF `<worldbody>` contains a ground plane geom when the vendor
/// file only defines the robot without a floor.
pub fn ensure_floor_plane(xml: &str) -> String {
    if xml.contains("type=\"plane\"") || xml.contains("type='plane'") {
        return xml.to_owned();
    }
    if let Some(pos) = xml.find("<worldbody>") {
        let insert_at = pos + "<worldbody>".len();
        let mut out = String::with_capacity(xml.len() + 96);
        out.push_str(&xml[..insert_at]);
        out.push_str(
            "\n    <geom name=\"floor\" type=\"plane\" size=\"0 0 0.05\" condim=\"3\" contype=\"1\" conaffinity=\"1\"/>",
        );
        out.push_str(&xml[insert_at..]);
        return out;
    }
    xml.to_owned()
}

/// Preprocess a raw URDF file so MuJoCo can compile its collision geometry and
/// inertial tree without requiring external visual `.dae`/`.STL` mesh files.
pub fn preprocess_urdf_for_mujoco(path: &Path) -> Result<String> {
    let raw = std::fs::read_to_string(path)?;
    // Strip `<visual>...</visual>` blocks and any `<collision>...</collision>`
    // blocks that reference external mesh files.
    let strip_blocks = |input: &str, tag: &str, only_if_contains: Option<&str>| -> String {
        let open = format!("<{tag}");
        let close = format!("</{tag}>");
        let mut out = String::with_capacity(input.len());
        let mut rest = input;
        while let Some(start) = rest.find(&open) {
            out.push_str(&rest[..start]);
            let after = &rest[start..];
            if let Some(end) = after.find(&close) {
                let block = &after[..end + close.len()];
                if only_if_contains.is_some_and(|needle| !block.contains(needle)) {
                    out.push_str(block);
                }
                rest = &after[end + close.len()..];
            } else {
                out.push_str(after);
                return out;
            }
        }
        out.push_str(rest);
        out
    };
    let stripped = strip_blocks(&raw, "visual", None);
    let stripped = strip_blocks(&stripped, "collision", Some("<mesh"));
    // Inject MuJoCo compiler directives right after `<robot ...>`.
    if !stripped.contains("<mujoco>")
        && let Some(rpos) = stripped.find("<robot")
        && let Some(gt) = stripped[rpos..].find('>')
    {
        let insert_at = rpos + gt + 1;
        let mut out = String::with_capacity(stripped.len() + 128);
        out.push_str(&stripped[..insert_at]);
        out.push_str(
            "\n  <mujoco><compiler balanceinertia=\"true\" discardvisual=\"true\" fusestatic=\"false\"/></mujoco>",
        );
        out.push_str(&stripped[insert_at..]);
        return Ok(out);
    }
    Ok(stripped)
}

fn inline_includes(xml: &str, base_dir: &Path) -> Result<String> {
    let mut out = String::with_capacity(xml.len());
    let mut rest = xml;
    while let Some(pos) = rest.find("<include ") {
        out.push_str(&rest[..pos]);
        let after = &rest[pos..];
        let Some(end) = after.find("/>") else {
            out.push_str(after);
            return Ok(out);
        };
        let tag = &after[..end + 2];
        rest = &after[end + 2..];
        if let Some(file) = extract_xml_attr(tag, "file") {
            let inc_path = base_dir.join(file);
            let inc_raw = std::fs::read_to_string(&inc_path)?;
            let inc_dir = inc_path.parent().unwrap_or(base_dir);
            let inc_inlined = inline_includes(&inc_raw, inc_dir)?;
            // Strip outer `<mujoco ...>` and `</mujoco>` wrapper + `<?xml ...?>`.
            let inner = strip_outer_mujoco_wrapper(&inc_inlined);
            out.push_str(inner);
        }
    }
    out.push_str(rest);
    Ok(out)
}

fn strip_outer_mujoco_wrapper(xml: &str) -> &str {
    let mut s = xml.trim();
    if let Some(end_decl) = s.find("?>") {
        s = s[end_decl + 2..].trim();
    }
    if let Some(start_tag_end) = s
        .find("<mujoco")
        .and_then(|p| s[p..].find('>').map(|e| p + e + 1))
    {
        s = &s[start_tag_end..];
    }
    if let Some(close_pos) = s.rfind("</mujoco>") {
        s = &s[..close_pos];
    }
    s
}

fn extract_xml_attr<'a>(tag: &'a str, attr: &str) -> Option<&'a str> {
    let needle = format!("{attr}=\"");
    let start = tag.find(&needle)? + needle.len();
    let end = tag[start..].find('"')?;
    Some(&tag[start..start + end])
}

/// Remove `<mesh .../>` asset declarations and visual mesh `<geom .../>` tags
/// (either `class="visual"` or `type="mesh"` with `contype="0" conaffinity="0"`).
fn strip_visual_mesh_tags(xml: &str) -> String {
    let mut out = String::with_capacity(xml.len());
    let mut rest = xml;
    while let Some(lt) = rest.find('<') {
        out.push_str(&rest[..lt]);
        let after = &rest[lt..];
        if after.starts_with("<!--")
            && let Some(end) = after.find("-->")
        {
            out.push_str(&after[..end + 3]);
            rest = &after[end + 3..];
            continue;
        }
        let Some(gt) = after.find('>') else {
            out.push_str(after);
            return out;
        };
        let tag = &after[..=gt];
        rest = &after[gt + 1..];

        let is_mesh_asset =
            (tag.starts_with("<mesh ") || tag.starts_with("<hfield ")) && tag.ends_with("/>");
        let is_visual_geom = tag.starts_with("<geom ")
            && tag.ends_with("/>")
            && (tag.contains("class=\"visual\"")
                || (tag.contains("type=\"mesh\"")
                    && (tag.contains("contype=\"0\"") || !tag.contains("contype=")))
                || (tag.contains("mesh=\"")
                    && !tag.contains("class=\"collision\"")
                    && !tag.contains("contype=\"1\"")));
        if is_mesh_asset || is_visual_geom {
            continue;
        }
        out.push_str(tag);
    }
    out.push_str(rest);
    out
}

#[cfg(feature = "mujoco")]
mod importer {
    use super::*;
    use mujoco_rs::wrappers::mj_model::{
        MjModel, MjtCamLight, MjtEq, MjtGeomBase, MjtJoint as MjtJointRaw, MjtObjBase,
        MjtProjection, MjtWrap,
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
                    solref: model.dof_solref()[i],
                    solimp: model.dof_solimp()[i],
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
                        dynprm: model.actuator_dynprm()[i].to_vec(),
                        lengthrange: model.actuator_lengthrange()[i],
                        tendon_target: if trntype == 3 {
                            usize::try_from(model.actuator_trnid()[i][0]).ok()
                        } else {
                            None
                        },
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
                noslip_iterations: opt.noslip_iterations,
                noslip_tolerance: opt.noslip_tolerance,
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

            let meshes = (0..model.nmesh() as usize)
                .map(|i| {
                    let vadr = model.mesh_vertadr()[i] as usize;
                    let vnum = model.mesh_vertnum()[i] as usize;
                    let all_verts = model.mesh_vert();
                    let vert = (vadr..vadr + vnum)
                        .map(|k| {
                            [
                                all_verts[k][0] as f64,
                                all_verts[k][1] as f64,
                                all_verts[k][2] as f64,
                            ]
                        })
                        .collect();
                    let fadr = model.mesh_faceadr()[i] as usize;
                    let fnum = model.mesh_facenum()[i] as usize;
                    let all_faces = model.mesh_face();
                    let face = (fadr..fadr + fnum)
                        .map(|k| {
                            [
                                all_faces[k][0] as usize,
                                all_faces[k][1] as usize,
                                all_faces[k][2] as usize,
                            ]
                        })
                        .collect();
                    MeshData {
                        name: name(model, MjtObjBase::mjOBJ_MESH, i, format!("mesh_{i}")),
                        vert,
                        face,
                    }
                })
                .collect();

            let hfields = (0..model.nhfield() as usize)
                .map(|i| {
                    let nrow = model.hfield_nrow()[i] as usize;
                    let ncol = model.hfield_ncol()[i] as usize;
                    let adr = model.hfield_adr()[i] as usize;
                    let raw = model.hfield_data();
                    let data = raw[adr..adr + nrow * ncol]
                        .iter()
                        .map(|&v| v as f64)
                        .collect();
                    HFieldData {
                        name: name(model, MjtObjBase::mjOBJ_HFIELD, i, format!("hfield_{i}")),
                        nrow,
                        ncol,
                        size: model.hfield_size()[i],
                        data,
                    }
                })
                .collect();

            let site_bodyid = model.site_bodyid();
            let site_pos = model.site_pos();
            let site_quat = model.site_quat();
            let eq_objtype = model.eq_objtype();
            let mut equalities = Vec::new();
            for i in 0..model.neq() as usize {
                let kind = match model.eq_type()[i] {
                    MjtEq::mjEQ_CONNECT => EqualityType::Connect,
                    MjtEq::mjEQ_WELD => EqualityType::Weld,
                    MjtEq::mjEQ_JOINT => EqualityType::Joint,
                    _ => continue,
                };
                let mut obj1 = model.eq_obj1id()[i] as usize;
                let obj2_raw = model.eq_obj2id()[i];
                let mut obj2 = if obj2_raw < 0 {
                    usize::MAX
                } else {
                    obj2_raw as usize
                };
                let mut eq_data = [0.0; 11];
                eq_data.copy_from_slice(&model.eq_data()[i][..11]);

                // MuJoCo allows `connect` and `weld` to reference sites (`mjOBJ_SITE`);
                // unpack them to owning `(body_id, site_pos[, site_relquat])` so the
                // solver operates uniformly on body frames.
                if matches!(kind, EqualityType::Connect | EqualityType::Weld)
                    && eq_objtype[i] == MjtObjBase::mjOBJ_SITE
                {
                    let s1 = obj1;
                    if s1 < site_bodyid.len() {
                        obj1 = site_bodyid[s1] as usize;
                        eq_data[0..3].copy_from_slice(&site_pos[s1]);
                    }
                    if obj2 != usize::MAX && obj2 < site_bodyid.len() {
                        let s2 = obj2;
                        obj2 = site_bodyid[s2] as usize;
                        eq_data[3..6].copy_from_slice(&site_pos[s2]);
                        if kind == EqualityType::Weld {
                            // World site alignment: q_b1 * q_s1 == q_b2 * q_s2
                            // => q_b1 * (q_s1 * conj(q_s2)) == q_b2.
                            let a = site_quat[s1];
                            let b = [
                                site_quat[s2][0],
                                -site_quat[s2][1],
                                -site_quat[s2][2],
                                -site_quat[s2][3],
                            ];
                            eq_data[6] = a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3];
                            eq_data[7] = a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2];
                            eq_data[8] = a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1];
                            eq_data[9] = a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0];
                        }
                    } else if obj2 == usize::MAX {
                        obj2 = 0;
                    }
                }
                equalities.push(Equality {
                    name: name(model, MjtObjBase::mjOBJ_EQUALITY, i, format!("eq_{i}")),
                    kind,
                    active: model.eq_active0()[i],
                    obj1,
                    obj2,
                    data: eq_data,
                    solref: model.eq_solref()[i],
                    solimp: model.eq_solimp()[i],
                });
            }

            let mut tendons = Vec::new();
            let wrap_type = model.wrap_type();
            let wrap_objid = model.wrap_objid();
            let wrap_prm = model.wrap_prm();
            for i in 0..model.ntendon() as usize {
                let adr = model.tendon_adr()[i] as usize;
                let num = model.tendon_num()[i] as usize;
                let mut joints_vec = Vec::new();
                let mut sites_vec = Vec::new();
                for k in adr..adr + num {
                    let oid = wrap_objid[k] as usize;
                    match wrap_type[k] {
                        MjtWrap::mjWRAP_JOINT => {
                            joints_vec.push((oid, wrap_prm[k]));
                        }
                        MjtWrap::mjWRAP_SITE => {
                            if oid < site_bodyid.len() {
                                sites_vec.push((site_bodyid[oid] as usize, site_pos[oid]));
                            }
                        }
                        _ => {}
                    }
                }
                let kind = if !joints_vec.is_empty() {
                    TendonType::Fixed
                } else {
                    TendonType::Spatial
                };
                let ls = model.tendon_lengthspring()[i];
                let lengthspring = if ls[0] >= 0.0 { ls[0] } else { 0.0 };
                tendons.push(Tendon {
                    name: name(model, MjtObjBase::mjOBJ_TENDON, i, format!("tendon_{i}")),
                    kind,
                    joints: joints_vec,
                    sites: sites_vec,
                    stiffness: model.tendon_stiffness()[i],
                    damping: model.tendon_damping()[i],
                    lengthspring,
                    limited: model.tendon_limited()[i],
                    range: model.tendon_range()[i],
                    margin: model.tendon_margin()[i],
                    solref_lim: model.tendon_solref_lim()[i],
                    solimp_lim: model.tendon_solimp_lim()[i],
                });
            }

            let cameras = (0..model.ncam() as usize)
                .map(|i| {
                    let mode = match model.cam_mode()[i] {
                        MjtCamLight::mjCAMLIGHT_FIXED => CameraMode::Fixed,
                        MjtCamLight::mjCAMLIGHT_TRACK => CameraMode::Track,
                        MjtCamLight::mjCAMLIGHT_TRACKCOM => CameraMode::TrackCom,
                        MjtCamLight::mjCAMLIGHT_TARGETBODY => CameraMode::TargetBody,
                        MjtCamLight::mjCAMLIGHT_TARGETBODYCOM => CameraMode::TargetBodyCom,
                    };
                    let projection = match model.cam_projection()[i] {
                        MjtProjection::mjPROJ_PERSPECTIVE => CameraProjection::Perspective,
                        MjtProjection::mjPROJ_ORTHOGRAPHIC => CameraProjection::Orthographic,
                    };
                    let target_raw = model.cam_targetbodyid()[i];
                    let target_body = if target_raw < 0 {
                        None
                    } else {
                        Some(target_raw as usize)
                    };
                    let res = model.cam_resolution()[i];
                    let ss = model.cam_sensorsize()[i];
                    let intr = model.cam_intrinsic()[i];
                    Camera {
                        name: name(model, MjtObjBase::mjOBJ_CAMERA, i, format!("camera_{i}")),
                        body: model.cam_bodyid()[i] as usize,
                        mode,
                        target_body,
                        pos: model.cam_pos()[i],
                        quat: model.cam_quat()[i],
                        fovy: model.cam_fovy()[i],
                        projection,
                        resolution: [res[0].max(0) as u32, res[1].max(0) as u32],
                        sensorsize: [f64::from(ss[0]), f64::from(ss[1])],
                        intrinsic: [
                            f64::from(intr[0]),
                            f64::from(intr[1]),
                            f64::from(intr[2]),
                            f64::from(intr[3]),
                        ],
                        ipd: model.cam_ipd()[i],
                    }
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
                meshes,
                hfields,
                box_terrains: Vec::new(),
                equalities,
                tendons,
                cameras,
            })
        }
    }
}

#[cfg(feature = "mujoco")]
fn finalize_exported(mut engine: EngineModel, options: &ExportOptions) -> Result<EngineModel> {
    if options.fusestatic {
        engine.fusestatic();
    }
    engine.generate_explicit_pairs(options.feet_only);
    engine.drop_unpaired_meshes();
    engine.retain_collision_geoms();
    // Clear implicit bitmasks once explicit pairs have been materialized (matches export_robot.py).
    for geom in &mut engine.geoms {
        geom.contype = 0;
        geom.conaffinity = 0;
    }
    engine.sort_actuators_by_joint();
    engine.apply_export_overrides(options)?;
    engine.move_force_limits_to_joints();
    engine.record_foot_pairs();
    if options.locomotion {
        engine.apply_locomotion();
    }
    engine.ensure_invweight();
    let report = capability::check(&engine, Scope::Forest);
    if !report.ok() {
        return Err(Error::Unsupported(UnsupportedModel { report }));
    }
    Ok(engine)
}

#[cfg(feature = "mujoco")]
pub fn export_mjcf_str(
    xml: &str,
    source: impl Into<String>,
    options: &ExportOptions,
) -> Result<EngineModel> {
    let model = mujoco_rs::wrappers::mj_model::MjModel::from_xml_string(xml)
        .map_err(|e| Error::Mujoco(e.to_string()))?;
    let engine = EngineModel::from_mujoco(&model, source, options)?;
    finalize_exported(engine, options)
}

#[cfg(not(feature = "mujoco"))]
pub fn export_mjcf_str(
    _xml: &str,
    _source: impl Into<String>,
    _options: &ExportOptions,
) -> Result<EngineModel> {
    Err(Error::MujocoDisabled(
        "build surprise-model with --features mujoco",
    ))
}

#[cfg(feature = "mujoco")]
pub fn export_mjcf(path: impl AsRef<Path>, options: &ExportOptions) -> Result<EngineModel> {
    let path = path.as_ref();
    let model = match mujoco_rs::wrappers::mj_model::MjModel::from_xml(path) {
        Ok(m) => m,
        Err(_) => {
            // Retry after stripping visual mesh references (for vendor MJCFs
            // whose visual STLs are not vendored locally).
            let stripped = preprocess_mjcf_strip_visual_meshes(path)?;
            mujoco_rs::wrappers::mj_model::MjModel::from_xml_string(&stripped)
                .map_err(|e| Error::Mujoco(e.to_string()))?
        }
    };
    let engine = EngineModel::from_mujoco(&model, path.display().to_string(), options)?;
    finalize_exported(engine, options)
}

#[cfg(not(feature = "mujoco"))]
pub fn export_mjcf(_path: impl AsRef<Path>, _options: &ExportOptions) -> Result<EngineModel> {
    Err(Error::MujocoDisabled(
        "build surprise-model with --features mujoco",
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_geom(name: &str, kind: GeomType, body: usize, contype: i32, conaffinity: i32) -> Geom {
        Geom {
            name: name.into(),
            kind,
            body,
            size: [0.05, 0.1, 0.0],
            pos: [0.0; 3],
            quat: [1.0, 0.0, 0.0, 0.0],
            rbound: 0.1,
            friction: [0.8, 0.005, 0.0001],
            condim: 3,
            solmix: 1.0,
            solref: [0.02, 1.0],
            solimp: [0.9, 0.95, 0.001, 0.5, 2.0],
            margin: 0.0,
            gap: 0.0,
            priority: 0,
            contype,
            conaffinity,
            group: 3,
            dataid: -1,
        }
    }

    #[test]
    fn contact_param_mixing_matches_mujoco_rules() {
        let mut g1 = test_geom("floor", GeomType::Plane, 0, 1, 1);
        g1.friction = [0.6, 0.005, 0.0001];
        g1.solref = [0.01, 1.0];
        g1.solmix = 1.0;
        g1.condim = 3;

        let mut g2 = test_geom("foot", GeomType::Capsule, 2, 1, 1);
        g2.friction = [1.0, 0.002, 0.0002];
        g2.solref = [0.03, 0.8];
        g2.solmix = 3.0;
        g2.condim = 4;
        g2.margin = 0.002;

        let pair = mix_contact_params(&g1, &g2, 0, 1);
        assert_eq!(pair.dim, 4);
        assert_eq!(pair.friction, [1.0, 1.0, 0.005, 0.0002, 0.0002]);
        assert!((pair.solref[0] - (0.25 * 0.01 + 0.75 * 0.03)).abs() < 1e-12);
        assert!((pair.solref[1] - (0.25 * 1.0 + 0.75 * 0.8)).abs() < 1e-12);
        assert!((pair.margin - 0.002).abs() < 1e-12);

        // Priority override selects higher-priority geom's condim/friction/solref.
        g1.priority = 2;
        let hi = mix_contact_params(&g1, &g2, 0, 1);
        assert_eq!(hi.dim, 3);
        assert_eq!(hi.friction[0], 0.6);
        assert_eq!(hi.solref, [0.01, 1.0]);
        assert!((hi.margin - 0.002).abs() < 1e-12);
    }

    #[test]
    fn fusestatic_preserves_mass_com_and_transforms_geoms() {
        let mk_body = |name: &str, parent: usize, pos: [f64; 3], mass: f64, jntnum: usize| Body {
            name: name.into(),
            parent,
            pos,
            quat: [1.0, 0.0, 0.0, 0.0],
            ipos: [0.0; 3],
            iquat: [1.0, 0.0, 0.0, 0.0],
            mass,
            inertia: [0.1, 0.1, 0.1],
            gravcomp: 0.0,
            jntnum,
            jntadr: 0,
            dofnum: if jntnum == 0 { 0 } else { 6 },
            dofadr: 0,
            geomnum: 0,
            geomadr: 0,
            rootid: if name == "world" { 0 } else { 1 },
            weldid: if name == "world" { 0 } else { 1 },
        };
        let mut model = EngineModel {
            robot: "fuse_test".into(),
            source: "synthetic".into(),
            bodies: vec![
                mk_body("world", 0, [0.0; 3], 0.0, 0),
                mk_body("base", 0, [0.0, 0.0, 1.0], 2.0, 1),
                mk_body("sensor_pod", 1, [0.0, 0.0, 0.5], 2.0, 0),
            ],
            joints: vec![Joint {
                name: "root".into(),
                kind: JointType::Free,
                body: 1,
                qposadr: 0,
                dofadr: 0,
                axis: [0.0, 0.0, 1.0],
                pos: [0.0; 3],
                range: [0.0, 0.0],
                limited: false,
                solref: [0.02, 1.0],
                solimp: [0.9, 0.95, 0.001, 0.5, 2.0],
                margin: 0.0,
                stiffness: 0.0,
                actfrcrange: [0.0, 0.0],
                actfrclimited: false,
            }],
            dofs: Vec::new(),
            geoms: vec![test_geom("pod_sphere", GeomType::Sphere, 2, 1, 1)],
            pairs: Vec::new(),
            actuators: Vec::new(),
            options: Options {
                timestep: 0.004,
                gravity: [0.0, 0.0, -9.81],
                integrator: 0,
                solver: 2,
                cone: 0,
                iterations: 100,
                ls_iterations: 50,
                tolerance: 1e-8,
                ls_tolerance: 0.01,
                impratio: 1.0,
                ccd_iterations: 0,
                disableflags: 0,
                enableflags: 0,
                noslip_iterations: 0,
                noslip_tolerance: 1e-6,
            },
            init_qpos: vec![0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0],
            foot_pairs: Vec::new(),
            foot_geoms: Vec::new(),
            com_body: "base".into(),
            substeps_per_control_step: 1,
            mujoco_version: "3.17.0".into(),
            meshes: Vec::new(),
            hfields: Vec::new(),
            box_terrains: Vec::new(),
            equalities: Vec::new(),
            tendons: Vec::new(),
            cameras: Vec::new(),
        };

        model.fusestatic();
        assert_eq!(model.bodies.len(), 2);
        assert!((model.bodies[1].mass - 4.0).abs() < 1e-12);
        assert!((model.bodies[1].ipos[2] - 0.25).abs() < 1e-12);
        // Parallel axis: I_xx = 0.1 + 2*(0.25^2) + 0.1 + 2*(0.25^2) = 0.45, I_zz = 0.2
        let mut sorted_i = model.bodies[1].inertia;
        sorted_i.sort_by(|a, b| a.total_cmp(b));
        assert!((sorted_i[0] - 0.2).abs() < 1e-10);
        assert!((sorted_i[1] - 0.45).abs() < 1e-10);
        assert!((sorted_i[2] - 0.45).abs() < 1e-10);
        assert_eq!(model.geoms[0].body, 1);
        assert!((model.geoms[0].pos[2] - 0.5).abs() < 1e-12);
    }
}
