//! Generic `#[comptime]`-specialized CubeCL Metal physics forward & analytical
//! reverse-mode adjoint kernels for arbitrary [`EngineModel`] / [`Layout`] robots.
//!
//! Launches 1 32-lane cooperative threadgroup per world (`CubeDim::new_1d(32)`),
//! holding the tree-sparse mass matrix `M(q)` / Cholesky factor `L` (from
//! `nabla-layout::SparsePattern`), Newton Hessian `H`, and DOF vectors in on-chip
//! `Shared<[f32]>` memory (for `nv <= 48`, with seamless device fallback for 64+
//! DOF forests). Supports single-tree and multi-tree forests with free, hinge,
//! and slide joints, Plane/Sphere/Capsule/Box/Cylinder explicit pairs, pyramidal
//! friction, joint limits, primal Newton + line search, `implicitfast`, tape
//! recording, and analytical IFT reverse-mode VJPs.
// CubeCL requires initializing mutable locals with literals before conditional or
// parameter-derived reassignment (to emit `cube.ptr` instead of `cube.index`), and
// explicit `a[i] = a[i] + x` writes instead of compound assignment on slices.
#![allow(
    unused_assignments,
    clippy::assign_op_pattern,
    clippy::manual_swap,
    clippy::too_many_arguments,
    clippy::needless_range_loop
)]

use cubecl::prelude::*;
use cubecl::server::Handle;
use nabla_codegen::deduce_feature_flags;
use nabla_layout::Layout;
use nabla_model::{EngineModel, EqualityType, GeomType, JointType, TendonType};
use nabla_sim::compute_body_invweight0;

use crate::kinematics_dsl::math::{Quat, Vec3};
use crate::{Error, Result};

/// Geom type numeric tags stored in `model_u32`.
const GEOM_PLANE: u32 = 0;
const GEOM_SPHERE: u32 = 1;
const GEOM_CAPSULE: u32 = 2;
const GEOM_BOX: u32 = 3;
const GEOM_CYLINDER: u32 = 4;
const GEOM_ELLIPSOID: u32 = 5;
const GEOM_MESH: u32 = 6;
const GEOM_HFIELD: u32 = 7;

/// Joint type numeric tags stored in `model_u32`.
const JTYPE_FREE: u32 = 0;
const JTYPE_HINGE: u32 = 1;
#[allow(dead_code)]
const JTYPE_SLIDE: u32 = 2;
const JTYPE_BALL: u32 = 3;

/// Sentinel for "no parent" / "no actuator" in `u32` tables.
const NONE_U32: u32 = 0xffff_ffff;

/// Compile-time layout and buffer offsets shared by forward and adjoint kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ForestDims {
    pub nb: usize,
    pub nq: usize,
    pub nv: usize,
    pub nu: usize,
    pub nnz: usize,
    pub ndesc: usize,
    pub ngeom: usize,
    pub npair: usize,
    pub max_con: usize,
    pub max_rows: usize,
    pub max_ec: usize,
    pub neq: usize,
    pub ntendon: usize,
    pub n_extra_act: usize,
    pub noslip_iterations: usize,
    // Static feature specialization flags (CubeCL comptime DCE).
    pub has_ball: bool,
    pub has_ellipsoid: bool,
    pub has_mesh: bool,
    pub has_hfield: bool,
    pub has_elliptic_cone: bool,
    pub has_noslip: bool,
    pub has_equality: bool,
    pub has_tendon: bool,
    pub has_muscle: bool,
    pub torso: usize,
    pub integrator: u32,
    pub iterations: usize,
    pub ls_iterations: usize,
    pub disableflags: u32,
    pub substeps: usize,
    pub tape_stride: usize,
    pub work_stride: usize,
    pub mat_stride: usize,
    pub use_shared: bool,
    pub sh_len: usize,
    pub model_u32_len: usize,
    pub model_f32_len: usize,

    // Offsets into `model_u32`.
    pub u_parent: usize,
    pub u_jtype: usize,
    pub u_qadr: usize,
    pub u_dadr: usize,
    pub u_dof_body: usize,
    pub u_dof_parent: usize,
    pub u_sp_row_ptr: usize,
    pub u_sp_col_ind: usize,
    pub u_sp_desc_ptr: usize,
    pub u_sp_desc_ind: usize,
    pub u_sp_desc_csr: usize,
    pub u_jnt_limited: usize,
    pub u_act_idx: usize,
    pub u_act_qadr: usize,
    pub u_act_flags: usize,
    pub u_geom_body: usize,
    pub u_geom_kind: usize,
    pub u_geom_dataid: usize,
    pub u_pair_g1: usize,
    pub u_pair_g2: usize,
    pub u_pair_dim: usize,
    pub u_mesh_vadr: usize,
    pub u_mesh_vnum: usize,
    pub u_hf_meta: usize,
    pub u_eq_meta: usize,
    pub u_tendon_meta: usize,
    pub u_tendon_item_id: usize,
    pub u_xact_meta: usize,

    // Offsets into `model_f32`.
    pub f_pos: usize,
    pub f_quat: usize,
    pub f_axis: usize,
    pub f_ipos: usize,
    pub f_iquat: usize,
    pub f_mass: usize,
    pub f_inert: usize,
    pub f_gravcomp: usize,
    pub f_body_invw: usize,
    pub f_armature: usize,
    pub f_damping: usize,
    pub f_dof_invw: usize,
    pub f_jnt_range: usize,
    pub f_jnt_solref: usize,
    pub f_jnt_solimp: usize,
    pub f_jnt_margin: usize,
    pub f_act_kp: usize,
    pub f_act_kq: usize,
    pub f_act_kv: usize,
    pub f_act_gear: usize,
    pub f_act_ctrlr: usize,
    pub f_act_afrc: usize,
    pub f_act_frclim: usize,
    pub f_geom_pos: usize,
    pub f_geom_quat: usize,
    pub f_geom_size: usize,
    pub f_geom_rbound: usize,
    pub f_pair_fric: usize,
    pub f_pair_solref: usize,
    pub f_pair_solimp: usize,
    pub f_pair_margin: usize,
    pub f_pair_gap: usize,
    pub f_mesh_verts: usize,
    pub f_hf_size: usize,
    pub f_hf_data: usize,
    pub f_eq_data: usize,
    pub f_eq_solref: usize,
    pub f_eq_solimp: usize,
    pub f_tendon_prm: usize,
    pub f_tendon_item_f: usize,
    pub f_xact_prm: usize,
    pub f_opts: usize, // [gx, gy, gz, dt, impratio, noslip_tol]

    // Offsets into on-chip `Shared<[f32]>` (or `work + w_mat_fallback` when `nv > 48`).
    pub m_sp_mass: usize,  // nnz
    pub m_sp_chol: usize,  // nnz
    pub m_hess: usize,     // nv * nv (holds H and in-place L_H)
    pub m_qacc: usize,     // nv
    pub m_qacc_sm: usize,  // nv
    pub m_qacc_con: usize, // nv
    pub m_rhs: usize,      // nv
    pub m_grad: usize,     // nv
    pub m_dir: usize,      // nv
    pub m_aux: usize,      // 32 scalars (broadcasts: nrow, inv_diag, etc.)

    // Offsets into per-world device scratch `work: &mut [f32]`.
    pub w_xpos: usize,         // nb * 3
    pub w_xquat: usize,        // nb * 4
    pub w_xipos: usize,        // nb * 3
    pub w_ximat: usize,        // nb * 9
    pub w_cvel: usize,         // nb * 6
    pub w_cdof: usize,         // nv * 6
    pub w_cdof_dot: usize,     // nv * 6
    pub w_cinert: usize,       // nb * 36
    pub w_crb: usize,          // nb * 36
    pub w_cacc: usize,         // nb * 6
    pub w_cfrc: usize,         // nb * 6
    pub w_bias: usize,         // nv
    pub w_qacc: usize,         // nv
    pub w_dir: usize,          // nv
    pub w_gpos: usize,         // ngeom * 3
    pub w_gmat: usize,         // ngeom * 9
    pub w_con_pos: usize,      // max_con * 3
    pub w_con_norm: usize,     // max_con * 3
    pub w_con_t1: usize,       // max_con * 3
    pub w_con_t2: usize,       // max_con * 3
    pub w_con_dist: usize,     // max_con
    pub w_con_meta: usize,     // max_con * 4
    pub w_row_j: usize,        // max_rows * nv
    pub w_row_aref: usize,     // max_rows
    pub w_row_d: usize,        // max_rows
    pub w_row_bilat: usize,    // max_rows (1.0 = bilateral equality, 0.0 = unilateral)
    pub w_row_meta: usize,     // max_rows * 6
    pub w_row_aux: usize,      // max_rows * 2
    pub w_ec_j: usize,         // max_ec * 3 * nv
    pub w_ec_meta: usize,      // max_ec * 6 ([aref0, aref1, aref2, d0, mu1, mu2])
    pub w_ec_aux: usize,       // max_ec * 6 ([rb0..2, dr0..2])
    pub w_t_j: usize,          // nv (scratch tendon Jacobian)
    pub w_mat_fallback: usize, // only allocated when !use_shared
    // Extra adjoint scratch (reuses same work buffer in VJP kernel):
    pub w_lam1: usize,     // nv
    pub w_lam2: usize,     // nv
    pub w_qacc_con: usize, // nv
    pub w_bar_cfrc: usize, // nb * 6
    pub w_bar_cacc: usize, // nb * 6
    pub w_bar_cvel: usize, // nb * 6
    pub w_bar_cdof: usize, // nv * 6
    pub w_bar_xpos: usize, // nb * 3
    pub w_bar_trq: usize,  // nb * 3
    pub w_v_u1: usize,     // nb * 6
    pub w_v_u2: usize,     // nb * 6
}

/// Packed device model buffers for `ForestEngine`.
pub(crate) struct PackedForestModel {
    pub dims: ForestDims,
    pub model_u32: Handle,
    pub model_f32: Handle,
}

impl PackedForestModel {
    pub(crate) fn upload(client: &Client, model: &EngineModel, layout: &Layout) -> Self {
        let nb = model.nbody();
        let nq = model.nq();
        let nv = model.nv();
        let nu = model.nu();
        let ngeom = model.geoms.len();
        let npair = model.pairs.len();
        let flags = deduce_feature_flags(model);
        let has_ball = flags.has_ball;
        let has_ellipsoid = flags.has_plane_ellipsoid || flags.has_ellipsoid_pair;
        let has_mesh = flags.has_plane_mesh || flags.has_convex_pair;
        let has_hfield = flags.has_hfield;
        let has_elliptic_cone = flags.has_elliptic_cone;
        let has_noslip = flags.has_noslip;
        let has_equality = flags.has_equality;
        let has_tendon = flags.has_tendon;
        let has_muscle = flags.has_muscle;
        let neq = model.equalities.len();
        let ntendon = model.tendons.len();
        let noslip_iterations = model.options.noslip_iterations.max(0) as usize;

        let max_con = (npair * 4).clamp(16, 160);
        let max_rows = max_con * 4 + nv + neq * 6 + ntendon * 2;
        let max_ec = if has_elliptic_cone { max_con } else { 0 };

        // Pack `model_u32`.
        let mut u = Vec::new();
        let u_parent = u.len();
        u.extend(layout.topology.parents().iter().map(|&x| x as u32));
        let u_jtype = u.len();
        u.extend_from_slice(&layout.jtype);
        let u_qadr = u.len();
        u.extend_from_slice(&layout.qadr);
        let u_dadr = u.len();
        u.extend_from_slice(&layout.dadr);
        let u_dof_body = u.len();
        u.extend(model.dofs.iter().map(|d| d.body as u32));
        let u_dof_parent = u.len();
        let dof_parents = layout.dof_parents();
        u.extend(dof_parents.iter().map(|p| p.map_or(NONE_U32, |v| v as u32)));

        // Pack exact tree-Cholesky sparsity pattern (`nabla-layout::SparsePattern`).
        let sparse = layout.sparse_pattern();
        let nnz = sparse.nnz();
        let u_sp_row_ptr = u.len();
        u.extend(sparse.row_ptr.iter().map(|&v| v as u32));
        let u_sp_col_ind = u.len();
        u.extend(sparse.col_ind.iter().map(|&v| v as u32));
        let mut desc_ptr = Vec::with_capacity(nv + 1);
        let mut desc_ind = Vec::new();
        let mut desc_csr = Vec::new();
        desc_ptr.push(0u32);
        for (j, descs) in sparse.descendants.iter().enumerate() {
            for &i in descs {
                if let Some(csr_idx) = sparse.index_of(i, j) {
                    desc_ind.push(i as u32);
                    desc_csr.push(csr_idx as u32);
                }
            }
            desc_ptr.push(desc_ind.len() as u32);
        }
        let ndesc = desc_ind.len();
        if desc_ind.is_empty() {
            desc_ind.push(0);
            desc_csr.push(0);
        }
        let u_sp_desc_ptr = u.len();
        u.extend_from_slice(&desc_ptr);
        let u_sp_desc_ind = u.len();
        u.extend_from_slice(&desc_ind);
        let u_sp_desc_csr = u.len();
        u.extend_from_slice(&desc_csr);

        let mut jnt_limited = vec![0u32; nv];
        let mut jnt_range = vec![0.0f32; nv * 2];
        let mut jnt_solref = vec![0.02f32; nv * 2];
        let mut jnt_solimp = vec![0.0f32; nv * 5];
        let mut jnt_margin = vec![0.0f32; nv];
        for j in &model.joints {
            if matches!(j.kind, JointType::Hinge | JointType::Slide) && j.dofadr < nv {
                let d = j.dofadr;
                jnt_limited[d] = u32::from(j.limited);
                jnt_range[d * 2] = j.range[0] as f32;
                jnt_range[d * 2 + 1] = j.range[1] as f32;
                jnt_solref[d * 2] = j.solref[0] as f32;
                jnt_solref[d * 2 + 1] = j.solref[1] as f32;
                for k in 0..5 {
                    jnt_solimp[d * 5 + k] = j.solimp[k] as f32;
                }
                jnt_margin[d] = j.margin as f32;
            }
        }
        let u_jnt_limited = u.len();
        u.extend_from_slice(&jnt_limited);

        let mut act_idx = vec![NONE_U32; nv];
        let mut act_qadr = vec![0u32; nv];
        let mut act_flags = vec![0u32; nv];
        let mut act_kp = vec![0.0f32; nv];
        let mut act_kq = vec![0.0f32; nv];
        let mut act_kv = vec![0.0f32; nv];
        let mut act_gear = vec![1.0f32; nv];
        let mut act_ctrlr = vec![-1e30f32; nv * 2];
        for d in 0..nv {
            act_ctrlr[d * 2 + 1] = 1e30;
        }
        let mut act_afrc = vec![1e30f32; nv * 2];
        for d in 0..nv {
            act_afrc[d * 2] = -1e30;
        }
        let mut act_frclim = vec![1e30f32; nv * 2];
        for d in 0..nv {
            act_frclim[d * 2] = -1e30;
        }
        let mut xact_meta: Vec<u32> = Vec::new();
        let mut xact_prm: Vec<f32> = Vec::new();
        for (a, act) in model.actuators.iter().enumerate() {
            let is_extra = act.trntype == 3 || act.gaintype == 2 || act.biastype == 2;
            if is_extra {
                let target_id = if act.trntype == 3 {
                    act.tendon_target.map_or(NONE_U32, |v| v as u32)
                } else {
                    act.target.map_or(NONE_U32, |v| {
                        let j = &model.joints[v];
                        ((j.qposadr as u32) << 16) | (j.dofadr as u32)
                    })
                };
                let mut aflags = 0u32;
                if act.ctrllimited {
                    aflags |= 1;
                }
                if act.forcelimited {
                    aflags |= 2;
                }
                xact_meta.push(a as u32);
                xact_meta.push(act.trntype as u32);
                xact_meta.push(target_id);
                xact_meta.push(act.gaintype as u32);
                xact_meta.push(act.biastype as u32);
                xact_meta.push(aflags);
                // 25 floats: [gear, ctrl_lo, ctrl_hi, frc_lo, frc_hi, lr0, lr1, gainprm[0..9], biasprm[0..9]]
                xact_prm.push(act.gear[0] as f32);
                xact_prm.push(act.ctrlrange[0] as f32);
                xact_prm.push(act.ctrlrange[1] as f32);
                xact_prm.push(act.forcerange[0] as f32);
                xact_prm.push(act.forcerange[1] as f32);
                xact_prm.push(act.lengthrange[0] as f32);
                xact_prm.push(act.lengthrange[1] as f32);
                for k in 0..9 {
                    xact_prm.push(act.gainprm.get(k).copied().unwrap_or(0.0) as f32);
                }
                for k in 0..9 {
                    xact_prm.push(act.biasprm.get(k).copied().unwrap_or(0.0) as f32);
                }
                continue;
            }
            let Some(target) = act.target else { continue };
            let j = &model.joints[target];
            let d = j.dofadr;
            if d >= nv {
                continue;
            }
            act_idx[d] = a as u32;
            act_qadr[d] = j.qposadr as u32;
            let mut flags = 0u32;
            if act.ctrllimited {
                flags |= 1;
                act_ctrlr[d * 2] = act.ctrlrange[0] as f32;
                act_ctrlr[d * 2 + 1] = act.ctrlrange[1] as f32;
            }
            if act.forcelimited {
                flags |= 2;
                act_afrc[d * 2] = act.forcerange[0] as f32;
                act_afrc[d * 2 + 1] = act.forcerange[1] as f32;
            }
            if j.actfrclimited {
                flags |= 4;
                act_frclim[d * 2] = j.actfrcrange[0] as f32;
                act_frclim[d * 2 + 1] = j.actfrcrange[1] as f32;
            }
            if act.biastype == 1 {
                flags |= 8;
            }
            act_flags[d] = flags;
            act_kp[d] = act.gainprm.first().copied().unwrap_or(1.0) as f32;
            act_kq[d] = -act.biasprm.get(1).copied().unwrap_or(0.0) as f32;
            act_kv[d] = -act.biasprm.get(2).copied().unwrap_or(0.0) as f32;
            act_gear[d] = act.gear[0] as f32;
        }
        let n_extra_act = xact_meta.len() / 6;

        let u_act_idx = u.len();
        u.extend_from_slice(&act_idx);
        let u_act_qadr = u.len();
        u.extend_from_slice(&act_qadr);
        let u_act_flags = u.len();
        u.extend_from_slice(&act_flags);

        let u_geom_body = u.len();
        u.extend(model.geoms.iter().map(|g| g.body as u32));
        let u_geom_kind = u.len();
        u.extend(model.geoms.iter().map(|g| match g.kind {
            GeomType::Plane => GEOM_PLANE,
            GeomType::Sphere => GEOM_SPHERE,
            GeomType::Capsule => GEOM_CAPSULE,
            GeomType::Box => GEOM_BOX,
            GeomType::Cylinder => GEOM_CYLINDER,
            GeomType::Ellipsoid => GEOM_ELLIPSOID,
            GeomType::Mesh => GEOM_MESH,
            GeomType::Hfield => GEOM_HFIELD,
            _ => 99,
        }));
        let u_geom_dataid = u.len();
        u.extend(
            model
                .geoms
                .iter()
                .map(|g| u32::try_from(g.dataid).unwrap_or(NONE_U32)),
        );

        let u_pair_g1 = u.len();
        u.extend(model.pairs.iter().map(|p| p.geom1 as u32));
        let u_pair_g2 = u.len();
        u.extend(model.pairs.iter().map(|p| p.geom2 as u32));
        let u_pair_dim = u.len();
        u.extend(model.pairs.iter().map(|p| p.dim.max(1) as u32));

        // Pack mesh vertex ranges, hfield descriptors, equalities, tendons, extra actuators.
        let mut mesh_vadr = Vec::with_capacity(model.meshes.len().max(1));
        let mut mesh_vnum = Vec::with_capacity(model.meshes.len().max(1));
        let mut mesh_verts: Vec<f32> = Vec::new();
        for m in &model.meshes {
            mesh_vadr.push((mesh_verts.len() / 3) as u32);
            mesh_vnum.push(m.vert.len() as u32);
            for v in &m.vert {
                mesh_verts.push(v[0] as f32);
                mesh_verts.push(v[1] as f32);
                mesh_verts.push(v[2] as f32);
            }
        }
        if mesh_vadr.is_empty() {
            mesh_vadr.push(0);
            mesh_vnum.push(0);
        }
        if mesh_verts.is_empty() {
            mesh_verts.extend_from_slice(&[0.0; 3]);
        }
        let u_mesh_vadr = u.len();
        u.extend_from_slice(&mesh_vadr);
        let u_mesh_vnum = u.len();
        u.extend_from_slice(&mesh_vnum);

        let mut hf_meta: Vec<u32> = Vec::new();
        let mut hf_size: Vec<f32> = Vec::new();
        let mut hf_data: Vec<f32> = Vec::new();
        for hf in &model.hfields {
            hf_meta.push(hf.nrow as u32);
            hf_meta.push(hf.ncol as u32);
            hf_meta.push(hf_data.len() as u32);
            for &s in &hf.size {
                hf_size.push(s as f32);
            }
            for &v in &hf.data {
                hf_data.push(v as f32);
            }
        }
        if hf_meta.is_empty() {
            hf_meta.extend_from_slice(&[0, 0, 0]);
            hf_size.extend_from_slice(&[1.0; 4]);
            hf_data.push(0.0);
        }
        let u_hf_meta = u.len();
        u.extend_from_slice(&hf_meta);

        let mut eq_meta: Vec<u32> = Vec::new();
        let mut eq_data: Vec<f32> = Vec::new();
        let mut eq_solref: Vec<f32> = Vec::new();
        let mut eq_solimp: Vec<f32> = Vec::new();
        for eq in &model.equalities {
            let kind_u = match eq.kind {
                EqualityType::Connect => 0u32,
                EqualityType::Weld => 1u32,
                EqualityType::Joint => 2u32,
            };
            let (o1, o2) = match eq.kind {
                EqualityType::Joint => {
                    let p1 = model
                        .joints
                        .get(eq.obj1)
                        .map_or(NONE_U32, |j| ((j.qposadr as u32) << 16) | (j.dofadr as u32));
                    let p2 = if eq.obj2 == usize::MAX {
                        NONE_U32
                    } else {
                        model
                            .joints
                            .get(eq.obj2)
                            .map_or(NONE_U32, |j| ((j.qposadr as u32) << 16) | (j.dofadr as u32))
                    };
                    (p1, p2)
                }
                EqualityType::Connect | EqualityType::Weld => (
                    eq.obj1 as u32,
                    if eq.obj2 == usize::MAX {
                        NONE_U32
                    } else {
                        eq.obj2 as u32
                    },
                ),
            };
            eq_meta.push(kind_u);
            eq_meta.push(u32::from(eq.active));
            eq_meta.push(o1);
            eq_meta.push(o2);
            for &v in &eq.data {
                eq_data.push(v as f32);
            }
            eq_solref.push(eq.solref[0] as f32);
            eq_solref.push(eq.solref[1] as f32);
            for &v in &eq.solimp {
                eq_solimp.push(v as f32);
            }
        }
        if eq_meta.is_empty() {
            eq_meta.extend_from_slice(&[0; 4]);
            eq_data.extend_from_slice(&[0.0; 11]);
            eq_solref.extend_from_slice(&[0.02, 1.0]);
            eq_solimp.extend_from_slice(&[0.9, 0.95, 0.001, 0.5, 2.0]);
        }
        let u_eq_meta = u.len();
        u.extend_from_slice(&eq_meta);

        let mut tendon_meta: Vec<u32> = Vec::new();
        let mut tendon_item_id: Vec<u32> = Vec::new();
        let mut tendon_prm: Vec<f32> = Vec::new();
        let mut tendon_item_f: Vec<f32> = Vec::new();
        for t in &model.tendons {
            let adr = tendon_item_id.len() as u32;
            let (kind_u, num) = match t.kind {
                TendonType::Fixed => {
                    for &(j_idx, coef) in &t.joints {
                        let qadr = model.joints.get(j_idx).map_or(0, |j| j.qposadr);
                        let dadr = model.joints.get(j_idx).map_or(0, |j| j.dofadr);
                        // Pack `(qadr << 16) | dadr` for Fixed tendon items.
                        tendon_item_id.push(((qadr as u32) << 16) | (dadr as u32));
                        tendon_item_f.extend_from_slice(&[coef as f32, 0.0, 0.0]);
                    }
                    (0u32, t.joints.len() as u32)
                }
                TendonType::Spatial => {
                    for &(b_idx, local) in &t.sites {
                        tendon_item_id.push(b_idx as u32);
                        tendon_item_f.extend_from_slice(&[
                            local[0] as f32,
                            local[1] as f32,
                            local[2] as f32,
                        ]);
                    }
                    (1u32, t.sites.len() as u32)
                }
            };
            tendon_meta.extend_from_slice(&[kind_u, adr, num, u32::from(t.limited)]);
            tendon_prm.extend_from_slice(&[
                t.stiffness as f32,
                t.damping as f32,
                t.lengthspring as f32,
                t.range[0] as f32,
                t.range[1] as f32,
                t.margin as f32,
                t.solref_lim[0] as f32,
                t.solref_lim[1] as f32,
                t.solimp_lim[0] as f32,
                t.solimp_lim[1] as f32,
                t.solimp_lim[2] as f32,
                t.solimp_lim[3] as f32,
                t.solimp_lim[4] as f32,
            ]);
        }
        if tendon_meta.is_empty() {
            tendon_meta.extend_from_slice(&[0; 4]);
            tendon_prm.extend_from_slice(&[0.0; 13]);
        }
        if tendon_item_id.is_empty() {
            tendon_item_id.push(0);
            tendon_item_f.extend_from_slice(&[0.0; 3]);
        }
        let u_tendon_meta = u.len();
        u.extend_from_slice(&tendon_meta);
        let u_tendon_item_id = u.len();
        u.extend_from_slice(&tendon_item_id);

        if xact_meta.is_empty() {
            xact_meta.extend_from_slice(&[0; 6]);
            xact_prm.extend_from_slice(&[0.0; 25]);
        }
        let u_xact_meta = u.len();
        u.extend_from_slice(&xact_meta);

        // Pack `model_f32`.
        let body_invw = compute_body_invweight0(model, layout);
        let mut f = Vec::new();
        let f_pos = f.len();
        for b in &model.bodies {
            f.extend(b.pos.iter().map(|&v| v as f32));
        }
        let f_quat = f.len();
        for b in &model.bodies {
            f.extend(b.quat.iter().map(|&v| v as f32));
        }
        let f_axis = f.len();
        for a in &layout.axis {
            f.extend_from_slice(a);
        }
        let f_ipos = f.len();
        for b in &model.bodies {
            f.extend(b.ipos.iter().map(|&v| v as f32));
        }
        let f_iquat = f.len();
        for b in &model.bodies {
            f.extend(b.iquat.iter().map(|&v| v as f32));
        }
        let f_mass = f.len();
        f.extend(model.bodies.iter().map(|b| b.mass as f32));
        let f_inert = f.len();
        for b in &model.bodies {
            f.extend(b.inertia.iter().map(|&v| v as f32));
        }
        let f_gravcomp = f.len();
        f.extend(model.bodies.iter().map(|b| b.gravcomp as f32));
        let f_body_invw = f.len();
        f.extend(body_invw.iter().map(|&v| v as f32));

        let f_armature = f.len();
        f.extend(model.dofs.iter().map(|d| d.armature as f32));
        let f_damping = f.len();
        f.extend(model.dofs.iter().map(|d| d.damping as f32));
        let f_dof_invw = f.len();
        f.extend(model.dofs.iter().map(|d| d.invweight0[0].max(1e-12) as f32));

        let f_jnt_range = f.len();
        f.extend_from_slice(&jnt_range);
        let f_jnt_solref = f.len();
        f.extend_from_slice(&jnt_solref);
        let f_jnt_solimp = f.len();
        f.extend_from_slice(&jnt_solimp);
        let f_jnt_margin = f.len();
        f.extend_from_slice(&jnt_margin);

        let f_act_kp = f.len();
        f.extend_from_slice(&act_kp);
        let f_act_kq = f.len();
        f.extend_from_slice(&act_kq);
        let f_act_kv = f.len();
        f.extend_from_slice(&act_kv);
        let f_act_gear = f.len();
        f.extend_from_slice(&act_gear);
        let f_act_ctrlr = f.len();
        f.extend_from_slice(&act_ctrlr);
        let f_act_afrc = f.len();
        f.extend_from_slice(&act_afrc);
        let f_act_frclim = f.len();
        f.extend_from_slice(&act_frclim);

        let f_geom_pos = f.len();
        for g in &model.geoms {
            f.extend(g.pos.iter().map(|&v| v as f32));
        }
        let f_geom_quat = f.len();
        for g in &model.geoms {
            f.extend(g.quat.iter().map(|&v| v as f32));
        }
        let f_geom_size = f.len();
        for g in &model.geoms {
            f.extend(g.size.iter().map(|&v| v as f32));
        }
        let f_geom_rbound = f.len();
        for g in &model.geoms {
            let rb = if g.rbound.is_finite() && g.rbound > 0.0 {
                g.rbound
            } else {
                match g.kind {
                    GeomType::Plane => 0.0,
                    GeomType::Sphere => g.size[0],
                    GeomType::Capsule => g.size[0] + g.size[1],
                    GeomType::Ellipsoid => g.size[0].max(g.size[1]).max(g.size[2]),
                    GeomType::Cylinder => (g.size[0] * g.size[0] + g.size[1] * g.size[1]).sqrt(),
                    GeomType::Box => {
                        (g.size[0] * g.size[0] + g.size[1] * g.size[1] + g.size[2] * g.size[2])
                            .sqrt()
                    }
                    _ => 1e6,
                }
            };
            f.push(rb as f32);
        }

        let f_pair_fric = f.len();
        for p in &model.pairs {
            f.push(p.friction[0] as f32);
            f.push(p.friction[1] as f32);
        }
        let f_pair_solref = f.len();
        for p in &model.pairs {
            f.push(p.solref[0] as f32);
            f.push(p.solref[1] as f32);
        }
        let f_pair_solimp = f.len();
        for p in &model.pairs {
            for &s in &p.solimp {
                f.push(s as f32);
            }
        }
        let f_pair_margin = f.len();
        f.extend(model.pairs.iter().map(|p| p.margin as f32));
        let f_pair_gap = f.len();
        f.extend(model.pairs.iter().map(|p| p.gap as f32));

        let f_mesh_verts = f.len();
        f.extend_from_slice(&mesh_verts);
        let f_hf_size = f.len();
        f.extend_from_slice(&hf_size);
        let f_hf_data = f.len();
        f.extend_from_slice(&hf_data);
        let f_eq_data = f.len();
        f.extend_from_slice(&eq_data);
        let f_eq_solref = f.len();
        f.extend_from_slice(&eq_solref);
        let f_eq_solimp = f.len();
        f.extend_from_slice(&eq_solimp);
        let f_tendon_prm = f.len();
        f.extend_from_slice(&tendon_prm);
        let f_tendon_item_f = f.len();
        f.extend_from_slice(&tendon_item_f);
        let f_xact_prm = f.len();
        f.extend_from_slice(&xact_prm);

        let f_opts = f.len();
        f.push(model.options.gravity[0] as f32);
        f.push(model.options.gravity[1] as f32);
        f.push(model.options.gravity[2] as f32);
        f.push(model.options.timestep as f32);
        f.push(model.options.impratio.max(1e-12) as f32);
        f.push(model.options.noslip_tolerance.max(1e-12) as f32);

        // Compute hot matrix/vector scratch layout (lives in on-chip Shared<[f32]> when nv <= 48).
        let mut ms = 0usize;
        let mut alloc_m = |len: usize| -> usize {
            let at = ms;
            ms += len;
            at
        };
        let m_sp_mass = alloc_m(nnz.max(1));
        let m_sp_chol = alloc_m(nnz.max(1));
        let m_hess = alloc_m(nv * nv);
        let m_qacc = alloc_m(nv);
        let m_qacc_sm = alloc_m(nv);
        let m_qacc_con = alloc_m(nv);
        let m_rhs = alloc_m(nv);
        let m_grad = alloc_m(nv);
        let m_dir = alloc_m(nv);
        let m_aux = alloc_m(32);
        // Apple Metal threadgroup memory limit is 32 KB (8192 f32s); keep <= 4096 f32s (16 KB)
        // for high GPU core occupancy, and fall back seamlessly to device `work` for 64+ DOF models.
        let use_shared = nv <= 48 && ms <= 4096;
        let sh_len = if use_shared { ms } else { 32 };

        // Compute per-world device scratch offsets.
        let mut ws = 0usize;
        let mut alloc = |len: usize| -> usize {
            let at = ws;
            ws += len;
            at
        };
        let w_xpos = alloc(nb * 3);
        let w_xquat = alloc(nb * 4);
        let w_xipos = alloc(nb * 3);
        let w_ximat = alloc(nb * 9);
        let w_cvel = alloc(nb * 6);
        let w_cdof = alloc(nv * 6);
        let w_cdof_dot = alloc(nv * 6);
        let w_cinert = alloc(nb * 36);
        let w_crb = alloc(nb * 36);
        let w_cacc = alloc(nb * 6);
        let w_cfrc = alloc(nb * 6);
        let w_bias = alloc(nv);
        let w_qacc = alloc(nv);
        let w_dir = alloc(nv);
        let w_gpos = alloc(ngeom.max(1) * 3);
        let w_gmat = alloc(ngeom.max(1) * 9);
        let w_con_pos = alloc(max_con * 3);
        let w_con_norm = alloc(max_con * 3);
        let w_con_t1 = alloc(max_con * 3);
        let w_con_t2 = alloc(max_con * 3);
        let w_con_dist = alloc(max_con);
        let w_con_meta = alloc(max_con * 4);
        let w_row_j = alloc(max_rows * nv);
        let w_row_aref = alloc(max_rows);
        let w_row_d = alloc(max_rows);
        let w_row_bilat = alloc(max_rows);
        let w_row_meta = alloc(max_rows * 6);
        let w_row_aux = alloc(max_rows * 2);
        let w_ec_j = alloc((max_ec * 3 * nv).max(1));
        let w_ec_meta = alloc((max_ec * 6).max(1));
        let w_ec_aux = alloc((max_ec * 6).max(1));
        let w_t_j = alloc(if has_tendon { nv } else { 1 });
        let w_mat_fallback = alloc(if use_shared { 1 } else { ms });
        let w_lam1 = alloc(nv);
        let w_lam2 = alloc(nv);
        let w_qacc_con = alloc(nv);
        let w_bar_cfrc = alloc(nb * 6);
        let w_bar_cacc = alloc(nb * 6);
        let w_bar_cvel = alloc(nb * 6);
        let w_bar_cdof = alloc(nv * 6);
        let w_bar_xpos = alloc(nb * 3);
        let w_bar_trq = alloc(nb * 3);
        let w_v_u1 = alloc(nb * 6);
        let w_v_u2 = alloc(nb * 6);

        // Tape per substep stores: qpos_in(nq) + qvel_in(nv) + ctrl(nu) + qacc(nv) + qacc_con(nv) + qvel_out(nv)
        let tape_stride = nq + nv + nu + nv + nv + nv;

        // Avoid 0-len GPU buffers if empty.
        if u.is_empty() {
            u.push(0);
        }
        if f.is_empty() {
            f.push(0.0);
        }

        let dims = ForestDims {
            nb,
            nq,
            nv,
            nu,
            nnz,
            ndesc,
            ngeom,
            npair,
            max_con,
            max_rows,
            max_ec,
            neq,
            ntendon,
            n_extra_act,
            noslip_iterations,
            has_ball,
            has_ellipsoid,
            has_mesh,
            has_hfield,
            has_elliptic_cone,
            has_noslip,
            has_equality,
            has_tendon,
            has_muscle,
            torso: layout.torso,
            integrator: model.options.integrator as u32,
            iterations: model.options.iterations.clamp(1, 50) as usize,
            ls_iterations: model.options.ls_iterations.clamp(4, 24) as usize,
            disableflags: model.options.disableflags as u32,
            substeps: model.substeps_per_control_step.max(1),
            tape_stride,
            work_stride: ws,
            mat_stride: ms,
            use_shared,
            sh_len,
            model_u32_len: u.len(),
            model_f32_len: f.len(),
            u_parent,
            u_jtype,
            u_qadr,
            u_dadr,
            u_dof_body,
            u_dof_parent,
            u_sp_row_ptr,
            u_sp_col_ind,
            u_sp_desc_ptr,
            u_sp_desc_ind,
            u_sp_desc_csr,
            u_jnt_limited,
            u_act_idx,
            u_act_qadr,
            u_act_flags,
            u_geom_body,
            u_geom_kind,
            u_geom_dataid,
            u_pair_g1,
            u_pair_g2,
            u_pair_dim,
            u_mesh_vadr,
            u_mesh_vnum,
            u_hf_meta,
            u_eq_meta,
            u_tendon_meta,
            u_tendon_item_id,
            u_xact_meta,
            f_pos,
            f_quat,
            f_axis,
            f_ipos,
            f_iquat,
            f_mass,
            f_inert,
            f_gravcomp,
            f_body_invw,
            f_armature,
            f_damping,
            f_dof_invw,
            f_jnt_range,
            f_jnt_solref,
            f_jnt_solimp,
            f_jnt_margin,
            f_act_kp,
            f_act_kq,
            f_act_kv,
            f_act_gear,
            f_act_ctrlr,
            f_act_afrc,
            f_act_frclim,
            f_geom_pos,
            f_geom_quat,
            f_geom_size,
            f_geom_rbound,
            f_pair_fric,
            f_pair_solref,
            f_pair_solimp,
            f_pair_margin,
            f_pair_gap,
            f_mesh_verts,
            f_hf_size,
            f_hf_data,
            f_eq_data,
            f_eq_solref,
            f_eq_solimp,
            f_tendon_prm,
            f_tendon_item_f,
            f_xact_prm,
            f_opts,
            m_sp_mass,
            m_sp_chol,
            m_hess,
            m_qacc,
            m_qacc_sm,
            m_qacc_con,
            m_rhs,
            m_grad,
            m_dir,
            m_aux,
            w_xpos,
            w_xquat,
            w_xipos,
            w_ximat,
            w_cvel,
            w_cdof,
            w_cdof_dot,
            w_cinert,
            w_crb,
            w_cacc,
            w_cfrc,
            w_bias,
            w_qacc,
            w_dir,
            w_gpos,
            w_gmat,
            w_con_pos,
            w_con_norm,
            w_con_t1,
            w_con_t2,
            w_con_dist,
            w_con_meta,
            w_row_j,
            w_row_aref,
            w_row_d,
            w_row_bilat,
            w_row_meta,
            w_row_aux,
            w_ec_j,
            w_ec_meta,
            w_ec_aux,
            w_t_j,
            w_mat_fallback,
            w_lam1,
            w_lam2,
            w_qacc_con,
            w_bar_cfrc,
            w_bar_cacc,
            w_bar_cvel,
            w_bar_cdof,
            w_bar_xpos,
            w_bar_trq,
            w_v_u1,
            w_v_u2,
        };

        let model_u32 = client.create_from_slice(u32::as_bytes(&u));
        let model_f32 = client.create_from_slice(f32::as_bytes(&f));
        Self {
            dims,
            model_u32,
            model_f32,
        }
    }
}

// ---------- Small GPU math helpers ----------

#[cube]
fn store_mat3_from_quat(q: Quat, out: &mut [f32], at: usize) {
    let xx = q.x * q.x;
    let yy = q.y * q.y;
    let zz = q.z * q.z;
    let xy = q.x * q.y;
    let xz = q.x * q.z;
    let yz = q.y * q.z;
    let wx = q.w * q.x;
    let wy = q.w * q.y;
    let wz = q.w * q.z;
    out[at] = 1.0 - 2.0 * (yy + zz);
    out[at + 1] = 2.0 * (xy - wz);
    out[at + 2] = 2.0 * (xz + wy);
    out[at + 3] = 2.0 * (xy + wz);
    out[at + 4] = 1.0 - 2.0 * (xx + zz);
    out[at + 5] = 2.0 * (yz - wx);
    out[at + 6] = 2.0 * (xz - wy);
    out[at + 7] = 2.0 * (yz + wx);
    out[at + 8] = 1.0 - 2.0 * (xx + yy);
}

#[cube]
fn mat3_col(m: &mut [f32], at: usize, col: usize) -> Vec3 {
    Vec3::new(m[at + col], m[at + 3 + col], m[at + 6 + col])
}

#[cube]
fn mat3_mul_vec(m: &mut [f32], at: usize, v: Vec3) -> Vec3 {
    Vec3::new(
        m[at] * v.x + m[at + 1] * v.y + m[at + 2] * v.z,
        m[at + 3] * v.x + m[at + 4] * v.y + m[at + 5] * v.z,
        m[at + 6] * v.x + m[at + 7] * v.y + m[at + 8] * v.z,
    )
}

#[cube]
fn mat3_tmul_vec(m: &mut [f32], at: usize, v: Vec3) -> Vec3 {
    Vec3::new(
        m[at] * v.x + m[at + 3] * v.y + m[at + 6] * v.z,
        m[at + 1] * v.x + m[at + 4] * v.y + m[at + 7] * v.z,
        m[at + 2] * v.x + m[at + 5] * v.y + m[at + 8] * v.z,
    )
}

#[cube]
fn cross_motion_store(work: &mut [f32], a_at: usize, b_at: usize, dst_at: usize) {
    let wa = Vec3::new(work[a_at], work[a_at + 1], work[a_at + 2]);
    let va = Vec3::new(work[a_at + 3], work[a_at + 4], work[a_at + 5]);
    let wb = Vec3::new(work[b_at], work[b_at + 1], work[b_at + 2]);
    let vb = Vec3::new(work[b_at + 3], work[b_at + 4], work[b_at + 5]);
    let w = wa.cross(wb);
    let v = wa.cross(vb).add(va.cross(wb));
    w.store(work, dst_at);
    v.store(work, dst_at + 3);
}

/// Exact zero-fill-in leaves-first tree `L^T D L` factorization (`mj_factorM`)
/// over CSR lower triangle (`nabla-layout::SparsePattern`) in on-chip `Shared<[f32]>`.
///
/// Eliminating leaves-to-root (`i = nv-1..0`) has mathematically ZERO fill-in on
/// arbitrary single-tree and multi-tree forests, and exploits the tree-prefix theorem:
/// for any strict ancestor `j` of `i`, `row(j)` (including diagonal `j`) is an exact
/// contiguous prefix of `row(i)`.
///
/// Storage after factorization:
/// - `mat[dst_at + diag_i] = D[i]` (diagonal pivot, clamped >= 1e-12)
/// - `mat[dst_at + p]      = L[i, j]` for off-diagonal `j < i` (unit-lower factor)
#[cube]
fn sparse_chol_factor_32(
    model_u: &[u32],
    mat: &mut [f32],
    src_at: usize,
    dst_at: usize,
    lane: usize,
    #[comptime] d: ForestDims,
) {
    let mut p = lane;
    while p < d.nnz {
        mat[dst_at + p] = mat[src_at + p];
        p += 32;
    }
    sync_cube();
    if lane == 0 {
        let mut step = 0usize;
        while step < d.nv {
            let i = d.nv - 1 - step;
            let rs = model_u[d.u_sp_row_ptr + i] as usize;
            let diag_idx = (model_u[d.u_sp_row_ptr + i + 1] as usize) - 1;
            let di = max(mat[dst_at + diag_idx], 1e-12f32);
            mat[dst_at + diag_idx] = di;
            let inv_di = 1.0f32 / di;
            let mut p = rs;
            while p < diag_idx {
                let j = model_u[d.u_sp_col_ind + p] as usize;
                let js = model_u[d.u_sp_row_ptr + j] as usize;
                let je = model_u[d.u_sp_row_ptr + j + 1] as usize;
                let len_j = je - js;
                let scale = mat[dst_at + p] * inv_di;
                let mut t = 0usize;
                while t < len_j {
                    mat[dst_at + js + t] = mat[dst_at + js + t] - mat[dst_at + rs + t] * scale;
                    t += 1;
                }
                p += 1;
            }
            let mut p = rs;
            while p < diag_idx {
                mat[dst_at + p] = mat[dst_at + p] * inv_di;
                p += 1;
            }
            step += 1;
        }
    }
    sync_cube();
}

/// Exact `O(nnz)` tree `L^T D L x = rhs` solve (`mj_solveM`) using the CSR
/// leaves-first factor produced by [`sparse_chol_factor_32`].
#[cube]
fn sparse_chol_solve_32(
    model_u: &[u32],
    mat: &mut [f32],
    chol_at: usize,
    rhs_at: usize,
    out_at: usize,
    lane: usize,
    #[comptime] d: ForestDims,
) {
    let mut i = lane;
    while i < d.nv {
        mat[out_at + i] = mat[rhs_at + i];
        i += 32;
    }
    sync_cube();
    if lane == 0 {
        // 1. Solve L^T y = rhs (leaves first, i = nv-1..0).
        let mut step = 0usize;
        while step < d.nv {
            let i = d.nv - 1 - step;
            let rs = model_u[d.u_sp_row_ptr + i] as usize;
            let diag_idx = (model_u[d.u_sp_row_ptr + i + 1] as usize) - 1;
            let xi = mat[out_at + i];
            let mut p = rs;
            while p < diag_idx {
                let j = model_u[d.u_sp_col_ind + p] as usize;
                mat[out_at + j] = mat[out_at + j] - mat[chol_at + p] * xi;
                p += 1;
            }
            step += 1;
        }
        // 2. Solve D z = y.
        let mut i = 0usize;
        while i < d.nv {
            let diag_idx = (model_u[d.u_sp_row_ptr + i + 1] as usize) - 1;
            mat[out_at + i] = mat[out_at + i] / mat[chol_at + diag_idx];
            i += 1;
        }
        // 3. Solve L x = z (roots first, i = 0..nv).
        let mut i = 0usize;
        while i < d.nv {
            let rs = model_u[d.u_sp_row_ptr + i] as usize;
            let diag_idx = (model_u[d.u_sp_row_ptr + i + 1] as usize) - 1;
            let mut xi = mat[out_at + i];
            let mut p = rs;
            while p < diag_idx {
                let j = model_u[d.u_sp_col_ind + p] as usize;
                xi -= mat[chol_at + p] * mat[out_at + j];
                p += 1;
            }
            mat[out_at + i] = xi;
            i += 1;
        }
    }
    sync_cube();
}

/// 32-lane parallel symmetric tree-sparse matrix-vector product `y = M_sp * x`.
#[cube]
fn sparse_matvec_32(
    model_u: &[u32],
    mat: &mut [f32],
    sp_at: usize,
    x_at: usize,
    y_at: usize,
    lane: usize,
    #[comptime] d: ForestDims,
) {
    let mut i = lane;
    while i < d.nv {
        let rs = model_u[d.u_sp_row_ptr + i] as usize;
        let re = model_u[d.u_sp_row_ptr + i + 1] as usize;
        let mut sum = 0.0f32;
        let mut p = rs;
        while p < re {
            let j = model_u[d.u_sp_col_ind + p] as usize;
            sum += mat[sp_at + p] * mat[x_at + j];
            p += 1;
        }
        let ds = model_u[d.u_sp_desc_ptr + i] as usize;
        let de = model_u[d.u_sp_desc_ptr + i + 1] as usize;
        let mut q = ds;
        while q < de {
            let child = model_u[d.u_sp_desc_ind + q] as usize;
            let csr_idx = model_u[d.u_sp_desc_csr + q] as usize;
            sum += mat[sp_at + csr_idx] * mat[x_at + child];
            q += 1;
        }
        mat[y_at + i] = sum;
        i += 32;
    }
    sync_cube();
}

/// 32-lane parallel scatter of symmetric tree-sparse `M_sp` into the lower
/// triangle of `H` (`nv * nv`), zeroing all other entries of `H`.
#[cube]
fn scatter_sparse_to_hess_32(
    model_u: &[u32],
    mat: &mut [f32],
    sp_at: usize,
    h_at: usize,
    lane: usize,
    #[comptime] d: ForestDims,
) {
    let total = d.nv * d.nv;
    let mut idx = lane;
    while idx < total {
        mat[h_at + idx] = 0.0f32;
        idx += 32;
    }
    sync_cube();
    let mut i = lane;
    while i < d.nv {
        let rs = model_u[d.u_sp_row_ptr + i] as usize;
        let re = model_u[d.u_sp_row_ptr + i + 1] as usize;
        let mut p = rs;
        while p < re {
            let j = model_u[d.u_sp_col_ind + p] as usize;
            mat[h_at + i * d.nv + j] = mat[sp_at + p];
            p += 1;
        }
        i += 32;
    }
    sync_cube();
}

/// 32-lane parallel in-place lower-triangular Cholesky `H -> L` in `Shared<[f32]>`.
/// Only reads and writes the lower triangle `j <= i` of `H`.
#[cube]
fn chol_factor_32(mat: &mut [f32], h_at: usize, aux_at: usize, lane: usize, #[comptime] nv: usize) {
    let mut j = 0usize;
    while j < nv {
        if lane == 0 {
            let diag = max(mat[h_at + j * nv + j], 1e-12f32).sqrt();
            mat[h_at + j * nv + j] = diag;
            mat[aux_at + 1] = 1.0f32 / diag;
        }
        sync_cube();
        let inv_d = mat[aux_at + 1];
        let mut i = j + 1 + lane;
        while i < nv {
            mat[h_at + i * nv + j] = mat[h_at + i * nv + j] * inv_d;
            i += 32;
        }
        sync_cube();
        let mut i = j + 1 + lane;
        while i < nv {
            let lij = mat[h_at + i * nv + j];
            if lij != 0.0f32 {
                let mut k = j + 1;
                while k <= i {
                    let lkj = mat[h_at + k * nv + j];
                    if lkj != 0.0f32 {
                        mat[h_at + i * nv + k] = mat[h_at + i * nv + k] - lij * lkj;
                    }
                    k += 1;
                }
            }
            i += 32;
        }
        sync_cube();
        j += 1;
    }
}

/// 32-lane parallel triangular solve `L L^T x = rhs` in `Shared<[f32]>`.
#[cube]
fn chol_solve_32(
    mat: &mut [f32],
    l_at: usize,
    rhs_at: usize,
    out_at: usize,
    lane: usize,
    #[comptime] nv: usize,
) {
    let mut i = lane;
    while i < nv {
        mat[out_at + i] = mat[rhs_at + i];
        i += 32;
    }
    sync_cube();
    // Forward substitution L y = rhs (column-oriented parallel).
    let mut j = 0usize;
    while j < nv {
        if lane == 0 {
            mat[out_at + j] = mat[out_at + j] / mat[l_at + j * nv + j];
        }
        sync_cube();
        let yj = mat[out_at + j];
        let mut i = j + 1 + lane;
        while i < nv {
            mat[out_at + i] = mat[out_at + i] - mat[l_at + i * nv + j] * yj;
            i += 32;
        }
        sync_cube();
        j += 1;
    }
    // Backward substitution L^T x = y (row-oriented with warp plane_sum).
    let mut step = 0usize;
    while step < nv {
        let j = nv - 1 - step;
        let mut partial = 0.0f32;
        let mut i = j + 1 + lane;
        while i < nv {
            partial += mat[l_at + i * nv + j] * mat[out_at + i];
            i += 32;
        }
        let s = plane_sum(partial);
        if lane == 0 {
            mat[out_at + j] = (mat[out_at + j] - s) / mat[l_at + j * nv + j];
        }
        sync_cube();
        step += 1;
    }
}

/// Evaluate MuJoCo's `solimp` impedance + `solref` `(k, b, imp)` stored as `(k, b, imp)`.
#[cube]
fn joint_dof_width(jt: u32, #[comptime] has_ball: bool) -> usize {
    let mut w = 1usize;
    if jt == JTYPE_FREE {
        w = 6usize;
    } else if has_ball && jt == JTYPE_BALL {
        w = 3usize;
    }
    w
}

/// Output of MuJoCo's exact 3-zone primal elliptic friction cone evaluation.
#[derive(CubeType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
struct EllipticEval {
    cost: f32,
    f0: f32,
    f1: f32,
    f2: f32,
    h00: f32,
    h01: f32,
    h02: f32,
    h11: f32,
    h12: f32,
    h22: f32,
}

#[cube]
fn eval_elliptic_gpu(
    r0: f32,
    r1: f32,
    r2: f32,
    d0: f32,
    mu1_in: f32,
    mu2_in: f32,
    impratio_in: f32,
) -> EllipticEval {
    let gamma = max(impratio_in, 1e-12f32);
    let mu1 = max(mu1_in, 1e-5f32);
    let mu2 = max(mu2_in, 1e-5f32);
    let gamma_eff = gamma / (mu1 * mu1);
    let n = r0;
    let t1 = mu1 * r1;
    let t2 = mu2 * r2;
    let t = (t1 * t1 + t2 * t2).sqrt();

    let mut cost = 0.0f32;
    let mut f0 = 0.0f32;
    let mut f1 = 0.0f32;
    let mut f2 = 0.0f32;
    let mut h00 = 0.0f32;
    let mut h01 = 0.0f32;
    let mut h02 = 0.0f32;
    let mut h11 = 0.0f32;
    let mut h12 = 0.0f32;
    let mut h22 = 0.0f32;

    if n < t {
        if n + gamma_eff * t <= 0.0f32 {
            // Zone 2: Sticking (quadratic).
            let d1 = d0 * gamma;
            let ratio = mu2 / mu1;
            let d2 = d0 * gamma * ratio * ratio;
            cost = 0.5f32 * (d0 * r0 * r0 + d1 * r1 * r1 + d2 * r2 * r2);
            f0 = -d0 * r0;
            f1 = -d1 * r1;
            f2 = -d2 * r2;
            h00 = d0;
            h11 = d1;
            h22 = d2;
        } else {
            // Zone 3: Sliding (exact cone boundary projection).
            let dm = d0 * gamma_eff / (gamma_eff + 1.0f32);
            let diff = t - n;
            cost = 0.5f32 * dm * diff * diff;
            let t_safe = max(t, 1e-12f32);
            let u1 = t1 / t_safe;
            let u2 = t2 / t_safe;
            let s = dm * diff;
            f0 = s;
            f1 = -s * mu1 * u1;
            f2 = -s * mu2 * u2;

            let c_curv = dm * diff / t_safe;
            h00 = dm;
            h01 = -dm * u1 * mu1;
            h02 = -dm * u2 * mu2;
            h11 = (dm * u1 * u1 + c_curv * (1.0f32 - u1 * u1)) * mu1 * mu1;
            h12 = (dm - c_curv) * u1 * u2 * mu1 * mu2;
            h22 = (dm * u2 * u2 + c_curv * (1.0f32 - u2 * u2)) * mu2 * mu2;
        }
    }
    EllipticEval {
        cost,
        f0,
        f1,
        f2,
        h00,
        h01,
        h02,
        h11,
        h12,
        h22,
    }
}

#[cube]
fn muscle_bump_gpu(l: f32, a: f32, mid: f32, b: f32) -> f32 {
    let left = 0.5f32 * (a + mid);
    let right = 0.5f32 * (mid + b);
    let mut out = 0.0f32;
    if l > a && l < b {
        if l < left {
            let x = (l - a) / max(left - a, 1e-12f32);
            out = 0.5f32 * x * x;
        } else if l < mid {
            let x = (mid - l) / max(mid - left, 1e-12f32);
            out = 1.0f32 - 0.5f32 * x * x;
        } else if l < right {
            let x = (l - mid) / max(right - mid, 1e-12f32);
            out = 1.0f32 - 0.5f32 * x * x;
        } else {
            let x = (b - l) / max(b - right, 1e-12f32);
            out = 0.5f32 * x * x;
        }
    }
    out
}

#[cube]
fn eval_muscle_gain_gpu(
    model_f: &[f32],
    prm_at: usize,
    lr0: f32,
    lr1: f32,
    length: f32,
    velocity: f32,
) -> f32 {
    let r0_raw = model_f[prm_at];
    let r0 = if r0_raw > 0.0f32 { r0_raw } else { 0.75f32 };
    let r1_raw = model_f[prm_at + 1];
    let r1 = if r1_raw > r0 { r1_raw } else { 1.05f32 };
    let f_raw = model_f[prm_at + 2];
    let sc_raw = model_f[prm_at + 3];
    let scale = if sc_raw > 0.0f32 { sc_raw } else { 200.0f32 };
    let f0 = if f_raw > 0.0f32 { f_raw } else { scale };
    let lmin_r = model_f[prm_at + 4];
    let lmin = if lmin_r > 0.0f32 { lmin_r } else { 0.5f32 };
    let lmax_r = model_f[prm_at + 5];
    let lmax = if lmax_r > 1.0f32 { lmax_r } else { 1.6f32 };
    let vmax_r = model_f[prm_at + 6];
    let vmax = if vmax_r > 0.0f32 { vmax_r } else { 1.5f32 };
    let fvmax_r = model_f[prm_at + 8];
    let fvmax = if fvmax_r > 1.0f32 { fvmax_r } else { 1.2f32 };

    let mut l = 1.0f32 + length;
    let mut v = velocity / vmax;
    if lr1 > lr0 + 1e-9f32 {
        let l0 = (lr1 - lr0) / (r1 - r0);
        l = r0 + (length - lr0) / l0;
        v = velocity / (l0 * vmax);
    }
    let fl = muscle_bump_gpu(l, lmin, 1.0f32, lmax)
        + 0.15f32 * muscle_bump_gpu(l, lmin, 0.5f32 * (lmin + 0.95f32), 0.95f32);
    let y = max(fvmax - 1.0f32, 1e-12f32);
    let mut fv = fvmax;
    if v <= -1.0f32 {
        fv = 0.0f32;
    } else if v <= 0.0f32 {
        fv = (v + 1.0f32) * (v + 1.0f32);
    } else if v <= y {
        fv = fvmax - (y - v) * (y - v) / y;
    }
    -f0 * fl * fv
}

#[cube]
fn eval_muscle_bias_gpu(model_f: &[f32], prm_at: usize, lr0: f32, lr1: f32, length: f32) -> f32 {
    let r0_raw = model_f[prm_at];
    let r0 = if r0_raw > 0.0f32 { r0_raw } else { 0.75f32 };
    let r1_raw = model_f[prm_at + 1];
    let r1 = if r1_raw > r0 { r1_raw } else { 1.05f32 };
    let f_raw = model_f[prm_at + 2];
    let sc_raw = model_f[prm_at + 3];
    let scale = if sc_raw > 0.0f32 { sc_raw } else { 200.0f32 };
    let f0 = if f_raw > 0.0f32 { f_raw } else { scale };
    let lmax_r = model_f[prm_at + 5];
    let lmax = if lmax_r > 1.0f32 { lmax_r } else { 1.6f32 };
    let fpmax_r = model_f[prm_at + 7];
    let fpmax = if fpmax_r >= 0.0f32 { fpmax_r } else { 1.3f32 };

    let mut l = 1.0f32 + length;
    if lr1 > lr0 + 1e-9f32 {
        let l0 = (lr1 - lr0) / (r1 - r0);
        l = r0 + (length - lr0) / l0;
    }
    let b = 0.5f32 * (lmax + 1.0f32);
    let mut fp = 0.0f32;
    if l > 1.0f32 {
        if l <= b {
            let x = (l - 1.0f32) / max(b - 1.0f32, 1e-12f32);
            fp = 0.25f32 * fpmax * x * x * x;
        } else {
            let x = (l - b) / max(b - 1.0f32, 1e-12f32);
            fp = 0.25f32 * fpmax * (1.0f32 + 3.0f32 * x);
        }
    }
    -f0 * fp
}

/// Evaluate tendon `t_idx` on lane 0, storing its `nv`-wide Jacobian into `work[base + d.w_t_j]`
/// and returning `Vec3(length, vel, 0.0)`.
#[cube]
fn eval_tendon_gpu(
    model_u: &[u32],
    model_f: &[f32],
    qpos: &[f32],
    q_off: usize,
    qvel: &[f32],
    v_off: usize,
    work: &mut [f32],
    base: usize,
    t_idx: usize,
    #[comptime] d: ForestDims,
) -> Vec3 {
    let j_at = base + d.w_t_j;
    let mut k = 0usize;
    while k < d.nv {
        work[j_at + k] = 0.0f32;
        k += 1;
    }
    let kind = model_u[d.u_tendon_meta + t_idx * 4];
    let adr = model_u[d.u_tendon_meta + t_idx * 4 + 1] as usize;
    let num = model_u[d.u_tendon_meta + t_idx * 4 + 2] as usize;
    let mut length = 0.0f32;

    if kind == 0u32 {
        // Fixed tendon.
        let mut i = 0usize;
        while i < num {
            let packed = model_u[d.u_tendon_item_id + adr + i];
            let qa = (packed >> 16u32) as usize;
            let da = (packed & 0xffffu32) as usize;
            let coef = model_f[d.f_tendon_item_f + (adr + i) * 3];
            length += coef * qpos[q_off + qa];
            work[j_at + da] = work[j_at + da] + coef;
            i += 1;
        }
    } else if num >= 2 {
        // Spatial polyline tendon.
        let mut i = 0usize;
        while i + 1 < num {
            let b0 = model_u[d.u_tendon_item_id + adr + i] as usize;
            let b1 = model_u[d.u_tendon_item_id + adr + i + 1] as usize;
            let l0 = Vec3::load(model_f, d.f_tendon_item_f + (adr + i) * 3);
            let l1 = Vec3::load(model_f, d.f_tendon_item_f + (adr + i + 1) * 3);
            let p0 = Vec3::load_mut(work, base + d.w_xpos + b0 * 3)
                .add(Quat::load_mut(work, base + d.w_xquat + b0 * 4).rotate(l0));
            let p1 = Vec3::load_mut(work, base + d.w_xpos + b1 * 3)
                .add(Quat::load_mut(work, base + d.w_xquat + b1 * 4).rotate(l1));
            let seg = p1.sub(p0);
            let slen = seg.dot(seg).sqrt();
            length += slen;
            if slen > 1e-10f32 {
                let dir = seg.div(slen);
                let tau1 = p1.cross(dir);
                let mut cur = 0usize;
                cur = b1;
                while cur > 0 {
                    let jt = model_u[d.u_jtype + cur];
                    let da = model_u[d.u_dadr + cur] as usize;
                    let w = joint_dof_width(jt, d.has_ball);
                    let mut kk = 0usize;
                    while kk < w {
                        let cd = base + d.w_cdof + (da + kk) * 6;
                        let val = work[cd] * tau1.x
                            + work[cd + 1] * tau1.y
                            + work[cd + 2] * tau1.z
                            + work[cd + 3] * dir.x
                            + work[cd + 4] * dir.y
                            + work[cd + 5] * dir.z;
                        work[j_at + da + kk] = work[j_at + da + kk] + val;
                        kk += 1;
                    }
                    cur = model_u[d.u_parent + cur] as usize;
                }
                let tau0 = p0.cross(dir);
                let mut cur = 0usize;
                cur = b0;
                while cur > 0 {
                    let jt = model_u[d.u_jtype + cur];
                    let da = model_u[d.u_dadr + cur] as usize;
                    let w = joint_dof_width(jt, d.has_ball);
                    let mut kk = 0usize;
                    while kk < w {
                        let cd = base + d.w_cdof + (da + kk) * 6;
                        let val = work[cd] * tau0.x
                            + work[cd + 1] * tau0.y
                            + work[cd + 2] * tau0.z
                            + work[cd + 3] * dir.x
                            + work[cd + 4] * dir.y
                            + work[cd + 5] * dir.z;
                        work[j_at + da + kk] = work[j_at + da + kk] - val;
                        kk += 1;
                    }
                    cur = model_u[d.u_parent + cur] as usize;
                }
            }
            i += 1;
        }
    }

    let mut vel = 0.0f32;
    let mut k = 0usize;
    while k < d.nv {
        vel += work[j_at + k] * qvel[v_off + k];
        k += 1;
    }
    Vec3::new(length, vel, 0.0f32)
}

/// Sample a heightfield in local coordinates `(lx, ly)`, returning `Quat(valid_z, nx, ny, nz)`
/// where `w` is surface `z` (and `nz == 0` when out of bounds).
#[cube]
fn sample_hfield_gpu(
    model_u: &[u32],
    model_f: &[f32],
    hf_id: usize,
    lx: f32,
    ly: f32,
    #[comptime] d: ForestDims,
) -> Quat {
    let nrow = model_u[d.u_hf_meta + hf_id * 3] as usize;
    let ncol = model_u[d.u_hf_meta + hf_id * 3 + 1] as usize;
    let data_adr = model_u[d.u_hf_meta + hf_id * 3 + 2] as usize;
    let rx = max(model_f[d.f_hf_size + hf_id * 4], 1e-12f32);
    let ry = max(model_f[d.f_hf_size + hf_id * 4 + 1], 1e-12f32);
    let elev_z = model_f[d.f_hf_size + hf_id * 4 + 2];

    let mut out = Quat::from_vector(0.0f32, Vec3::zero());
    if nrow >= 2 && ncol >= 2 && lx >= -rx && lx <= rx && ly >= -ry && ly <= ry {
        let dx = (2.0f32 * rx) / ((ncol - 1) as f32);
        let dy = (2.0f32 * ry) / ((nrow - 1) as f32);
        let fx = min(max((lx + rx) / dx, 0.0f32), ((ncol - 1) as f32) - 1e-6f32);
        let fy = min(max((ly + ry) / dy, 0.0f32), ((nrow - 1) as f32) - 1e-6f32);
        let mut c = fx as usize;
        if c >= ncol - 1 {
            c = ncol - 2;
        }
        let mut r = fy as usize;
        if r >= nrow - 1 {
            r = nrow - 2;
        }
        let u = fx - (c as f32);
        let v = fy - (r as f32);

        let z00 = model_f[d.f_hf_data + data_adr + r * ncol + c] * elev_z;
        let z10 = model_f[d.f_hf_data + data_adr + r * ncol + c + 1] * elev_z;
        let z01 = model_f[d.f_hf_data + data_adr + (r + 1) * ncol + c] * elev_z;
        let z11 = model_f[d.f_hf_data + data_adr + (r + 1) * ncol + c + 1] * elev_z;

        let mut z = 0.0f32;
        let mut dz_dx = 0.0f32;
        let mut dz_dy = 0.0f32;
        if u >= v {
            z = z00 + u * (z10 - z00) + v * (z11 - z10);
            dz_dx = (z10 - z00) / dx;
            dz_dy = (z11 - z10) / dy;
        } else {
            z = z00 + u * (z11 - z01) + v * (z01 - z00);
            dz_dx = (z11 - z01) / dx;
            dz_dy = (z01 - z00) / dy;
        }
        let nn = (dz_dx * dz_dx + dz_dy * dz_dy + 1.0f32).sqrt();
        out = Quat::from_vector(z, Vec3::new(-dz_dx / nn, -dz_dy / nn, 1.0f32 / nn));
    }
    out
}

/// World-space convex support mapping for Sphere/Capsule/Box/Cylinder/Ellipsoid/Mesh.
#[cube]
fn support_world_gpu(
    model_u: &[u32],
    model_f: &[f32],
    work: &mut [f32],
    g: usize,
    kind: u32,
    pos: Vec3,
    m_at: usize,
    sz: Vec3,
    dir: Vec3,
    #[comptime] d: ForestDims,
) -> Vec3 {
    let nrm = dir.dot(dir).sqrt();
    let mut d_hat = Vec3::new(1.0f32, 0.0f32, 0.0f32);
    if nrm > 1e-12f32 {
        d_hat = dir.div(nrm);
    }
    let d_loc = mat3_tmul_vec(work, m_at, d_hat);
    let mut out = pos;
    if kind == GEOM_SPHERE {
        out = pos.add(d_hat.scale(sz.x));
    } else if kind == GEOM_CAPSULE {
        let axis = mat3_col(work, m_at, 2);
        let mut s = -sz.y;
        if d_hat.dot(axis) >= 0.0f32 {
            s = sz.y;
        }
        out = pos.add(axis.scale(s)).add(d_hat.scale(sz.x));
    } else if kind == GEOM_BOX {
        let mut qx = -sz.x;
        if d_loc.x >= 0.0f32 {
            qx = sz.x;
        }
        let mut qy = -sz.y;
        if d_loc.y >= 0.0f32 {
            qy = sz.y;
        }
        let mut qz = -sz.z;
        if d_loc.z >= 0.0f32 {
            qz = sz.z;
        }
        out = pos.add(mat3_mul_vec(work, m_at, Vec3::new(qx, qy, qz)));
    } else if kind == GEOM_CYLINDER {
        let r_xy = (d_loc.x * d_loc.x + d_loc.y * d_loc.y).sqrt();
        let mut cx = sz.x;
        let mut cy = 0.0f32;
        if r_xy > 1e-10f32 {
            cx = sz.x * d_loc.x / r_xy;
            cy = sz.x * d_loc.y / r_xy;
        }
        let mut cz = -sz.y;
        if d_loc.z >= 0.0f32 {
            cz = sz.y;
        }
        out = pos.add(mat3_mul_vec(work, m_at, Vec3::new(cx, cy, cz)));
    } else if d.has_ellipsoid && kind == GEOM_ELLIPSOID {
        let sx = max(sz.x, 1e-12f32);
        let sy = max(sz.y, 1e-12f32);
        let szz = max(sz.z, 1e-12f32);
        let denom = max(
            (sx * d_loc.x * sx * d_loc.x
                + sy * d_loc.y * sy * d_loc.y
                + szz * d_loc.z * szz * d_loc.z)
                .sqrt(),
            1e-12f32,
        );
        let q = Vec3::new(
            sx * sx * d_loc.x / denom,
            sy * sy * d_loc.y / denom,
            szz * szz * d_loc.z / denom,
        );
        out = pos.add(mat3_mul_vec(work, m_at, q));
    } else if d.has_mesh && kind == GEOM_MESH {
        let mid_u = model_u[d.u_geom_dataid + g];
        if mid_u != NONE_U32 {
            let mid = mid_u as usize;
            let vadr = model_u[d.u_mesh_vadr + mid] as usize;
            let vnum = model_u[d.u_mesh_vnum + mid] as usize;
            let mut best_dot = 0.0f32;
            best_dot = -1e30f32;
            let mut best_v = Vec3::zero();
            let mut vi = 0usize;
            while vi < vnum {
                let vv = Vec3::load(model_f, d.f_mesh_verts + (vadr + vi) * 3);
                let dot = vv.dot(d_loc);
                if dot > best_dot {
                    best_dot = dot;
                    best_v = vv;
                }
                vi += 1;
            }
            out = pos.add(mat3_mul_vec(work, m_at, best_v));
        }
    }
    out
}

/// Register-only 3D Minkowski Portal Refinement (MPR) convex-convex penetration detector.
/// Emits a contact if penetrating (`dist < 0`).
#[cube]
#[allow(clippy::too_many_arguments)]
fn convex_mpr_emit(
    model_u: &[u32],
    model_f: &[f32],
    work: &mut [f32],
    base: usize,
    ncon_in: usize,
    pair_idx: usize,
    out_b1: usize,
    out_b2: usize,
    n_sign: f32,
    g1: usize,
    k1: u32,
    p1: Vec3,
    m1_at: usize,
    s1: Vec3,
    g2: usize,
    k2: u32,
    p2: Vec3,
    m2_at: usize,
    s2: Vec3,
    #[comptime] d: ForestDims,
) -> usize {
    let mut ncon = ncon_in;
    // Interior origin of Minkowski difference A - B.
    let v0 = p1.sub(p2);
    let mut dir = Vec3::new(0.0f32, 0.0f32, 1.0f32);
    if v0.dot(v0) > 1e-12f32 {
        dir = v0.scale(-1.0f32);
    }

    let a1 = support_world_gpu(model_u, model_f, work, g1, k1, p1, m1_at, s1, dir, d);
    let b1 = support_world_gpu(
        model_u,
        model_f,
        work,
        g2,
        k2,
        p2,
        m2_at,
        s2,
        dir.scale(-1.0f32),
        d,
    );
    let mut v1 = a1.sub(b1);
    let mut a1_s = a1;
    let mut b1_s = b1;

    if v1.dot(dir) > 0.0f32 {
        // Fast path: origin lies directly on segment v0 -> v1 (collinear centers, e.g. stacked cubes/spheres).
        let dir2 = v1.cross(v0);
        if dir2.dot(dir2) < 1e-10f32 {
            let d_len = max(dir.dot(dir).sqrt(), 1e-12f32);
            let n_hat = dir.div(d_len);
            let depth = v1.dot(n_hat);
            if depth > 0.0f32 {
                let pos = a1_s.add(b1_s).scale(0.5f32);
                ncon = emit_contact(
                    work,
                    base,
                    ncon,
                    pair_idx,
                    out_b1,
                    out_b2,
                    pos,
                    n_hat.scale(n_sign),
                    -depth,
                    d,
                );
            }
        } else {
            let a2 = support_world_gpu(model_u, model_f, work, g1, k1, p1, m1_at, s1, dir2, d);
            let b2 = support_world_gpu(
                model_u,
                model_f,
                work,
                g2,
                k2,
                p2,
                m2_at,
                s2,
                dir2.scale(-1.0f32),
                d,
            );
            let mut v2 = a2.sub(b2);
            let mut a2_s = a2;
            let mut b2_s = b2;

            if v2.dot(dir2) > 0.0f32 {
                let mut dir3 = v1.sub(v0).cross(v2.sub(v0));
                if dir3.dot(v0) > 0.0f32 {
                    // Swap v1, v2 so dir3 points toward origin side.
                    let tv = v1;
                    v1 = v2;
                    v2 = tv;
                    let ta = a1_s;
                    a1_s = a2_s;
                    a2_s = ta;
                    let tb = b1_s;
                    b1_s = b2_s;
                    b2_s = tb;
                    dir3 = dir3.scale(-1.0f32);
                }
                let a3 = support_world_gpu(model_u, model_f, work, g1, k1, p1, m1_at, s1, dir3, d);
                let b3 = support_world_gpu(
                    model_u,
                    model_f,
                    work,
                    g2,
                    k2,
                    p2,
                    m2_at,
                    s2,
                    dir3.scale(-1.0f32),
                    d,
                );
                let mut v3 = a3.sub(b3);
                let mut a3_s = a3;
                let mut b3_s = b3;

                // Discover enclosing portal (up to 12 iterations), preserving winding on swap.
                let mut portal_ok = false;
                let mut p_iter = 0usize;
                while p_iter < 12 {
                    let n_12 = v1.sub(v0).cross(v2.sub(v0));
                    let n_23 = v2.sub(v0).cross(v3.sub(v0));
                    let n_31 = v3.sub(v0).cross(v1.sub(v0));
                    if v1.cross(v2).dot(v0) < 0.0f32 {
                        let sdir = n_12;
                        let an = support_world_gpu(
                            model_u, model_f, work, g1, k1, p1, m1_at, s1, sdir, d,
                        );
                        let bn = support_world_gpu(
                            model_u,
                            model_f,
                            work,
                            g2,
                            k2,
                            p2,
                            m2_at,
                            s2,
                            sdir.scale(-1.0f32),
                            d,
                        );
                        v3 = an.sub(bn);
                        a3_s = an;
                        b3_s = bn;
                        let tv = v1;
                        v1 = v2;
                        v2 = tv;
                        let ta = a1_s;
                        a1_s = a2_s;
                        a2_s = ta;
                        let tb = b1_s;
                        b1_s = b2_s;
                        b2_s = tb;
                    } else if v2.cross(v3).dot(v0) < 0.0f32 {
                        let sdir = n_23;
                        let an = support_world_gpu(
                            model_u, model_f, work, g1, k1, p1, m1_at, s1, sdir, d,
                        );
                        let bn = support_world_gpu(
                            model_u,
                            model_f,
                            work,
                            g2,
                            k2,
                            p2,
                            m2_at,
                            s2,
                            sdir.scale(-1.0f32),
                            d,
                        );
                        v1 = an.sub(bn);
                        a1_s = an;
                        b1_s = bn;
                        let tv = v2;
                        v2 = v3;
                        v3 = tv;
                        let ta = a2_s;
                        a2_s = a3_s;
                        a3_s = ta;
                        let tb = b2_s;
                        b2_s = b3_s;
                        b3_s = tb;
                    } else if v3.cross(v1).dot(v0) < 0.0f32 {
                        let sdir = n_31;
                        let an = support_world_gpu(
                            model_u, model_f, work, g1, k1, p1, m1_at, s1, sdir, d,
                        );
                        let bn = support_world_gpu(
                            model_u,
                            model_f,
                            work,
                            g2,
                            k2,
                            p2,
                            m2_at,
                            s2,
                            sdir.scale(-1.0f32),
                            d,
                        );
                        v2 = an.sub(bn);
                        a2_s = an;
                        b2_s = bn;
                        let tv = v3;
                        v3 = v1;
                        v1 = tv;
                        let ta = a3_s;
                        a3_s = a1_s;
                        a1_s = ta;
                        let tb = b3_s;
                        b3_s = b1_s;
                        b1_s = tb;
                    } else {
                        portal_ok = true;
                        break;
                    }
                    p_iter += 1;
                }

                if portal_ok {
                    // Phase 2: refine portal toward boundary (up to 16 iterations).
                    let mut hit = false;
                    let mut hit_n = Vec3::new(0.0f32, 0.0f32, 1.0f32);
                    let mut hit_depth = 0.0f32;
                    let mut r_iter = 0usize;
                    while r_iter < 16 {
                        let mut n_raw = v2.sub(v1).cross(v3.sub(v1));
                        let n_len = n_raw.dot(n_raw).sqrt();
                        if n_len < 1e-12f32 {
                            break;
                        }
                        if n_raw.dot(v1.sub(v0)) < 0.0f32 {
                            n_raw = n_raw.scale(-1.0f32);
                        }
                        let n_hat = n_raw.div(n_len);
                        let depth = n_hat.dot(v1);
                        if depth >= 0.0f32 {
                            hit = true;
                            hit_n = n_hat;
                            hit_depth = depth;
                        }
                        let a4 = support_world_gpu(
                            model_u, model_f, work, g1, k1, p1, m1_at, s1, n_hat, d,
                        );
                        let b4 = support_world_gpu(
                            model_u,
                            model_f,
                            work,
                            g2,
                            k2,
                            p2,
                            m2_at,
                            s2,
                            n_hat.scale(-1.0f32),
                            d,
                        );
                        let v4 = a4.sub(b4);
                        let ext = v4.dot(n_hat);
                        if ext < 0.0f32 {
                            hit = false;
                            break;
                        }
                        if ext - depth < 1e-5f32 {
                            hit = true;
                            hit_n = n_hat;
                            hit_depth = depth;
                            break;
                        }
                        // Replace portal vertex keeping origin inside sub-tetrahedron.
                        let x = v4.cross(v0);
                        if x.dot(v1) > 0.0f32 {
                            if x.dot(v2) > 0.0f32 {
                                v1 = v4;
                                a1_s = a4;
                                b1_s = b4;
                            } else {
                                v3 = v4;
                                a3_s = a4;
                                b3_s = b4;
                            }
                        } else if x.dot(v3) > 0.0f32 {
                            v2 = v4;
                            a2_s = a4;
                            b2_s = b4;
                        } else {
                            v1 = v4;
                            a1_s = a4;
                            b1_s = b4;
                        }
                        r_iter += 1;
                    }
                    if hit && hit_depth > 0.0f32 {
                        let b_1 = v2.sub(v0).cross(v3.sub(v0)).dot(hit_n);
                        let b_2 = v3.sub(v0).cross(v1.sub(v0)).dot(hit_n);
                        let b_3 = v1.sub(v0).cross(v2.sub(v0)).dot(hit_n);
                        let sum_b = b_1 + b_2 + b_3;
                        let mut pos = p1.add(p2).scale(0.5f32);
                        if f32::abs(sum_b) > 1e-10f32 {
                            let inv_s = 1.0f32 / sum_b;
                            let pa = a1_s
                                .scale(b_1 * inv_s)
                                .add(a2_s.scale(b_2 * inv_s))
                                .add(a3_s.scale(b_3 * inv_s));
                            let pb = b1_s
                                .scale(b_1 * inv_s)
                                .add(b2_s.scale(b_2 * inv_s))
                                .add(b3_s.scale(b_3 * inv_s));
                            pos = pa.add(pb).scale(0.5f32);
                        }
                        ncon = emit_contact(
                            work,
                            base,
                            ncon,
                            pair_idx,
                            out_b1,
                            out_b2,
                            pos,
                            hit_n.scale(n_sign),
                            -hit_depth,
                            d,
                        );
                    }
                }
            }
        }
    }
    ncon
}

#[cube]
fn eval_kbimp_gpu(
    sr0: f32,
    sr1: f32,
    si0: f32,
    si1: f32,
    si2: f32,
    si3: f32,
    si4: f32,
    pos_imp: f32,
    dt: f32,
    refsafe: bool,
) -> Vec3 {
    let dmin = min(max(si0, 1e-4f32), 0.9999f32);
    let dmax = min(max(si1, 1e-4f32), 0.9999f32);
    let width = max(si2, 1e-12f32);
    let mid = min(max(si3, 1e-4f32), 0.9999f32);
    let power = max(si4, 1.0f32);

    let mut k = 0.0f32;
    let mut b = 0.0f32;
    if sr0 > 0.0f32 {
        let mut tc = sr0;
        if refsafe {
            tc = max(sr0, 2.0f32 * dt);
        }
        k = 1.0f32 / max(dmax * dmax * tc * tc * sr1 * sr1, 1e-12f32);
        b = 2.0f32 / max(dmax * tc, 1e-12f32);
    } else {
        k = -sr0 / max(dmax * dmax, 1e-12f32);
        b = -sr1 / max(dmax, 1e-12f32);
    }

    let mut imp = 0.5f32 * (dmin + dmax);
    if f32::abs(dmin - dmax) > 1e-12f32 && si2 > 1e-12f32 {
        let x = f32::abs(pos_imp) / width;
        if x <= 0.0f32 {
            imp = dmin;
        } else if x >= 1.0f32 {
            imp = dmax;
        } else if f32::abs(power - 1.0f32) <= 1e-6f32 {
            imp = dmin + x * (dmax - dmin);
        } else {
            let y = if x <= mid {
                f32::powf(x, power) / f32::powf(mid, power - 1.0f32)
            } else {
                1.0f32 - f32::powf(1.0f32 - x, power) / f32::powf(1.0f32 - mid, power - 1.0f32)
            };
            let lo = min(dmin, dmax);
            let hi = max(dmin, dmax);
            imp = min(max(dmin + y * (dmax - dmin), lo), hi);
        }
    }
    Vec3::new(k, b, imp)
}

/// Derivative `d(imp) / d(pos_imp)` for `pos_imp < 0` (`|pos_imp| = -pos_imp`).
#[cube]
fn eval_dimp_dpos_gpu(si0: f32, si1: f32, si2: f32, si3: f32, si4: f32, pos_imp: f32) -> f32 {
    let dmin = min(max(si0, 1e-4f32), 0.9999f32);
    let dmax = min(max(si1, 1e-4f32), 0.9999f32);
    let mut deriv = 0.0f32;
    if f32::abs(dmin - dmax) > 1e-12f32 && si2 > 1e-12f32 {
        let width = si2;
        let mid = min(max(si3, 1e-4f32), 0.9999f32);
        let power = max(si4, 1.0f32);
        let x = f32::abs(pos_imp) / width;
        if x > 0.0f32 && x < 1.0f32 {
            let dy_dx = if f32::abs(power - 1.0f32) <= 1e-6f32 {
                1.0f32
            } else if x <= mid {
                power * f32::powf(x, power - 1.0f32) / f32::powf(mid, power - 1.0f32)
            } else {
                power * f32::powf(1.0f32 - x, power - 1.0f32)
                    / f32::powf(1.0f32 - mid, power - 1.0f32)
            };
            let sign_r = if pos_imp < 0.0f32 { -1.0f32 } else { 1.0f32 };
            deriv = (dmax - dmin) * dy_dx * (sign_r / width);
        }
    }
    deriv
}

/// Compute kinematics, spatial inertias (at world origin O=0), cdof, cdof_dot,
/// tree-sparse CRBA `M(q)` + `L` into `mat[mat_base..]`, RNEA `bias(q, v)`, and
/// world geom poses into `work[base..]`, cooperating across 32 lanes.
#[cube]
#[allow(clippy::too_many_arguments)]
fn compute_kin_and_dyn(
    model_u: &[u32],
    model_f: &[f32],
    qpos: &[f32],
    q_off: usize,
    qvel: &[f32],
    v_off: usize,
    com: &[f32],
    com_off: usize,
    work: &mut [f32],
    base: usize,
    mat: &mut [f32],
    mat_base: usize,
    lane: usize,
    #[comptime] d: ForestDims,
) {
    if lane == 0 {
        // World body 0.
        Vec3::zero().store(work, base + d.w_xpos);
        Quat::identity().store(work, base + d.w_xquat);
        Vec3::zero().store(work, base + d.w_xipos);
        store_mat3_from_quat(Quat::identity(), work, base + d.w_ximat);
        let mut k0 = 0usize;
        while k0 < 6 {
            work[base + d.w_cvel + k0] = 0.0f32;
            k0 += 1;
        }

        // 1. Forward kinematics + cdof + cdof_dot + cvel (expressed at O = 0).
        let mut b = 1usize;
        while b < d.nb {
            let p = model_u[d.u_parent + b] as usize;
            let jt = model_u[d.u_jtype + b];
            let qa = model_u[d.u_qadr + b] as usize;
            let da = model_u[d.u_dadr + b] as usize;

            let mut xb = Vec3::zero();
            let mut qb = Quat::identity();

            if jt == JTYPE_FREE {
                xb = Vec3::load(qpos, q_off + qa);
                qb = Quat::load(qpos, q_off + qa + 3).normalized();
                xb.store(work, base + d.w_xpos + b * 3);
                qb.store(work, base + d.w_xquat + b * 4);

                // Linear DOFs 0..3: cdof = [0; e_k], cdof_dot = 0.
                let mut k = 0usize;
                while k < 3 {
                    let c_at = base + d.w_cdof + (da + k) * 6;
                    let cd_at = base + d.w_cdof_dot + (da + k) * 6;
                    let mut m = 0usize;
                    while m < 6 {
                        work[c_at + m] = 0.0f32;
                        work[cd_at + m] = 0.0f32;
                        m += 1;
                    }
                    work[c_at + 3 + k] = 1.0f32;
                    k += 1;
                }
                // Angular DOFs 3..6: axis = R_b * e_k, lin = axis × (-xb) = xb × axis.
                let v_lin = Vec3::load(qvel, v_off + da);
                let mut k = 0usize;
                while k < 3 {
                    let mut e = Vec3::new(0.0, 0.0, 1.0);
                    if k == 0 {
                        e = Vec3::new(1.0, 0.0, 0.0);
                    } else if k == 1 {
                        e = Vec3::new(0.0, 1.0, 0.0);
                    }
                    let axis = qb.rotate(e);
                    let lin = xb.cross(axis);
                    let c_at = base + d.w_cdof + (da + 3 + k) * 6;
                    axis.store(work, c_at);
                    lin.store(work, c_at + 3);
                    let cd_at = base + d.w_cdof_dot + (da + 3 + k) * 6;
                    Vec3::zero().store(work, cd_at);
                    v_lin.cross(axis).store(work, cd_at + 3);
                    k += 1;
                }
                // cvel[b] = Σ cdof[da..da+6] * qvel[da..da+6].
                let mut m = 0usize;
                while m < 6 {
                    let mut s = 0.0f32;
                    let mut k = 0usize;
                    while k < 6 {
                        s += work[base + d.w_cdof + (da + k) * 6 + m] * qvel[v_off + da + k];
                        k += 1;
                    }
                    work[base + d.w_cvel + b * 6 + m] = s;
                    m += 1;
                }
            } else if jt == JTYPE_HINGE {
                let qp = Quat::load_mut(work, base + d.w_xquat + p * 4);
                let xp = Vec3::load_mut(work, base + d.w_xpos + p * 3);
                let bpos = Vec3::load(model_f, d.f_pos + b * 3);
                let bquat = Quat::load(model_f, d.f_quat + b * 4);
                let laxis = Vec3::load(model_f, d.f_axis + b * 3);
                let half = 0.5f32 * qpos[q_off + qa];
                let qj = Quat::from_vector(half.cos(), laxis.scale(half.sin()));
                qb = qp.mul(bquat).mul(qj);
                xb = xp.add(qp.rotate(bpos));
                xb.store(work, base + d.w_xpos + b * 3);
                qb.store(work, base + d.w_xquat + b * 4);

                let axis = qb.rotate(laxis);
                let lin = xb.cross(axis);
                let c_at = base + d.w_cdof + da * 6;
                axis.store(work, c_at);
                lin.store(work, c_at + 3);
                cross_motion_store(
                    work,
                    base + d.w_cvel + p * 6,
                    c_at,
                    base + d.w_cdof_dot + da * 6,
                );

                let qd = qvel[v_off + da];
                let mut m = 0usize;
                while m < 6 {
                    work[base + d.w_cvel + b * 6 + m] =
                        work[base + d.w_cvel + p * 6 + m] + work[c_at + m] * qd;
                    m += 1;
                }
            } else if d.has_ball && jt == JTYPE_BALL {
                let qp = Quat::load_mut(work, base + d.w_xquat + p * 4);
                let xp = Vec3::load_mut(work, base + d.w_xpos + p * 3);
                let bpos = Vec3::load(model_f, d.f_pos + b * 3);
                let bquat = Quat::load(model_f, d.f_quat + b * 4);
                let q_ball = Quat::load(qpos, q_off + qa).normalized();
                qb = qp.mul(bquat).mul(q_ball).normalized();
                xb = xp.add(qp.rotate(bpos));
                xb.store(work, base + d.w_xpos + b * 3);
                qb.store(work, base + d.w_xquat + b * 4);

                let mut m = 0usize;
                while m < 6 {
                    work[base + d.w_cvel + b * 6 + m] = work[base + d.w_cvel + p * 6 + m];
                    m += 1;
                }
                let mut k = 0usize;
                while k < 3 {
                    let mut e = Vec3::new(0.0, 0.0, 1.0);
                    if k == 0 {
                        e = Vec3::new(1.0, 0.0, 0.0);
                    } else if k == 1 {
                        e = Vec3::new(0.0, 1.0, 0.0);
                    }
                    let axis = qb.rotate(e);
                    let lin = xb.cross(axis);
                    let c_at = base + d.w_cdof + (da + k) * 6;
                    axis.store(work, c_at);
                    lin.store(work, c_at + 3);
                    cross_motion_store(
                        work,
                        base + d.w_cvel + p * 6,
                        c_at,
                        base + d.w_cdof_dot + (da + k) * 6,
                    );
                    let qd = qvel[v_off + da + k];
                    let mut m2 = 0usize;
                    while m2 < 6 {
                        work[base + d.w_cvel + b * 6 + m2] =
                            work[base + d.w_cvel + b * 6 + m2] + work[c_at + m2] * qd;
                        m2 += 1;
                    }
                    k += 1;
                }
            } else {
                // Slide joint.
                let qp = Quat::load_mut(work, base + d.w_xquat + p * 4);
                let xp = Vec3::load_mut(work, base + d.w_xpos + p * 3);
                let bpos = Vec3::load(model_f, d.f_pos + b * 3);
                let bquat = Quat::load(model_f, d.f_quat + b * 4);
                let laxis = Vec3::load(model_f, d.f_axis + b * 3);
                qb = qp.mul(bquat);
                let axis = qb.rotate(laxis);
                let disp = qpos[q_off + qa];
                xb = xp.add(qp.rotate(bpos)).add(axis.scale(disp));
                xb.store(work, base + d.w_xpos + b * 3);
                qb.store(work, base + d.w_xquat + b * 4);

                let c_at = base + d.w_cdof + da * 6;
                Vec3::zero().store(work, c_at);
                axis.store(work, c_at + 3);
                cross_motion_store(
                    work,
                    base + d.w_cvel + p * 6,
                    c_at,
                    base + d.w_cdof_dot + da * 6,
                );

                let qd = qvel[v_off + da];
                let mut m = 0usize;
                while m < 6 {
                    work[base + d.w_cvel + b * 6 + m] =
                        work[base + d.w_cvel + p * 6 + m] + work[c_at + m] * qd;
                    m += 1;
                }
            }
            b += 1;
        }
    }
    sync_cube();

    // 1b. 32-lane parallel body COM, inertia frame, and 6x6 spatial inertia (cinert + crb).
    let mut b = 1usize + lane;
    while b < d.nb {
        let xb = Vec3::load_mut(work, base + d.w_xpos + b * 3);
        let qb = Quat::load_mut(work, base + d.w_xquat + b * 4);
        let mut ipos = Vec3::load(model_f, d.f_ipos + b * 3);
        if b == d.torso {
            ipos = ipos.add(Vec3::load(com, com_off));
        }
        let xip = xb.add(qb.rotate(ipos));
        xip.store(work, base + d.w_xipos + b * 3);
        let q_inert = qb.mul(Quat::load(model_f, d.f_iquat + b * 4));
        store_mat3_from_quat(q_inert, work, base + d.w_ximat + b * 9);

        let mass = model_f[d.f_mass + b];
        let in0 = model_f[d.f_inert + b * 3];
        let in1 = model_f[d.f_inert + b * 3 + 1];
        let in2 = model_f[d.f_inert + b * 3 + 2];
        let r_at = base + d.w_ximat + b * 9;
        let ci_at = base + d.w_cinert + b * 36;
        let crb_at = base + d.w_crb + b * 36;

        let cx = xip.x;
        let cy = xip.y;
        let cz = xip.z;
        let c2 = cx * cx + cy * cy + cz * cz;

        let mut r = 0usize;
        while r < 3 {
            let mut c = 0usize;
            while c < 3 {
                let rot_i = work[r_at + r * 3] * in0 * work[r_at + c * 3]
                    + work[r_at + r * 3 + 1] * in1 * work[r_at + c * 3 + 1]
                    + work[r_at + r * 3 + 2] * in2 * work[r_at + c * 3 + 2];
                let cr_val = if r == 0 {
                    cx
                } else if r == 1 {
                    cy
                } else {
                    cz
                };
                let cc_val = if c == 0 {
                    cx
                } else if c == 1 {
                    cy
                } else {
                    cz
                };
                let diag_term = if r == c { c2 } else { 0.0f32 };
                let val = rot_i + mass * (diag_term - cr_val * cc_val);
                work[ci_at + r * 6 + c] = val;
                c += 1;
            }
            r += 1;
        }
        let mcx = mass * cx;
        let mcy = mass * cy;
        let mcz = mass * cz;
        work[ci_at + 3] = 0.0;
        work[ci_at + 4] = -mcz;
        work[ci_at + 5] = mcy;
        work[ci_at + 9] = mcz;
        work[ci_at + 10] = 0.0;
        work[ci_at + 11] = -mcx;
        work[ci_at + 15] = -mcy;
        work[ci_at + 16] = mcx;
        work[ci_at + 17] = 0.0;
        work[ci_at + 18] = 0.0;
        work[ci_at + 19] = mcz;
        work[ci_at + 20] = -mcy;
        work[ci_at + 24] = -mcz;
        work[ci_at + 25] = 0.0;
        work[ci_at + 26] = mcx;
        work[ci_at + 30] = mcy;
        work[ci_at + 31] = -mcx;
        work[ci_at + 32] = 0.0;
        work[ci_at + 21] = mass;
        work[ci_at + 22] = 0.0;
        work[ci_at + 23] = 0.0;
        work[ci_at + 27] = 0.0;
        work[ci_at + 28] = mass;
        work[ci_at + 29] = 0.0;
        work[ci_at + 33] = 0.0;
        work[ci_at + 34] = 0.0;
        work[ci_at + 35] = mass;

        let mut idx = 0usize;
        while idx < 36 {
            work[crb_at + idx] = work[ci_at + idx];
            idx += 1;
        }
        b += 32;
    }
    sync_cube();

    // 2a. CRBA: accumulate composite inertias leaves-to-root (tree sequential).
    if lane == 0 {
        let mut bi_step = 0usize;
        while bi_step < d.nb - 1 {
            let body = d.nb - 1 - bi_step;
            let p = model_u[d.u_parent + body] as usize;
            if p > 0 {
                let c_at = base + d.w_crb + body * 36;
                let p_at = base + d.w_crb + p * 36;
                let mut idx = 0usize;
                while idx < 36 {
                    work[p_at + idx] = work[p_at + idx] + (work[c_at + idx]);
                    idx += 1;
                }
            }
            bi_step += 1;
        }
    }
    sync_cube();

    // 2b. 32-lane parallel tree-sparse CRBA assembly directly into CSR `mat[m_sp_mass]`.
    let mut i = lane;
    while i < d.nv {
        let body = model_u[d.u_dof_body + i] as usize;
        let crb_at = base + d.w_crb + body * 36;
        let cd_i = base + d.w_cdof + i * 6;
        let mut buf = Array::<f32>::new(6usize);
        let mut r = 0usize;
        while r < 6 {
            let mut s = 0.0f32;
            let mut c = 0usize;
            while c < 6 {
                s += work[crb_at + r * 6 + c] * work[cd_i + c];
                c += 1;
            }
            buf[r] = s;
            r += 1;
        }
        let rs = model_u[d.u_sp_row_ptr + i] as usize;
        let re = model_u[d.u_sp_row_ptr + i + 1] as usize;
        let mut p = rs;
        while p < re {
            let j = model_u[d.u_sp_col_ind + p] as usize;
            let cd_j = base + d.w_cdof + j * 6;
            let mut val = if j == i {
                model_f[d.f_armature + i]
            } else {
                0.0f32
            };
            let mut r = 0usize;
            while r < 6 {
                val += work[cd_j + r] * buf[r];
                r += 1;
            }
            mat[mat_base + d.m_sp_mass + p] = val;
            p += 1;
        }
        i += 32;
    }
    sync_cube();
    sparse_chol_factor_32(
        model_u,
        mat,
        mat_base + d.m_sp_mass,
        mat_base + d.m_sp_chol,
        lane,
        d,
    );

    // 3. RNEA for bias forces (gravity + Coriolis + centrifugal).
    let grav_disabled = (d.disableflags & (1u32 << 6u32)) != 0u32;
    if lane == 0 {
        work[base + d.w_cacc] = 0.0;
        work[base + d.w_cacc + 1] = 0.0;
        work[base + d.w_cacc + 2] = 0.0;
        if grav_disabled {
            work[base + d.w_cacc + 3] = 0.0;
            work[base + d.w_cacc + 4] = 0.0;
            work[base + d.w_cacc + 5] = 0.0;
        } else {
            work[base + d.w_cacc + 3] = -model_f[d.f_opts];
            work[base + d.w_cacc + 4] = -model_f[d.f_opts + 1];
            work[base + d.w_cacc + 5] = -model_f[d.f_opts + 2];
        }

        let mut b = 1usize;
        while b < d.nb {
            let p = model_u[d.u_parent + b] as usize;
            let jt = model_u[d.u_jtype + b];
            let da = model_u[d.u_dadr + b] as usize;
            let width = joint_dof_width(jt, d.has_ball);

            let mut m = 0usize;
            while m < 6 {
                let mut a_val = work[base + d.w_cacc + p * 6 + m];
                let mut k = 0usize;
                while k < width {
                    a_val += work[base + d.w_cdof_dot + (da + k) * 6 + m] * qvel[v_off + da + k];
                    k += 1;
                }
                work[base + d.w_cacc + b * 6 + m] = a_val;
                m += 1;
            }
            b += 1;
        }
    }
    sync_cube();

    // 3b. 32-lane parallel per-body cfrc[b] = I_b * cacc[b] + cvel[b] x_f (I_b * cvel[b]).
    let mut b = 1usize + lane;
    while b < d.nb {
        let ci_at = base + d.w_cinert + b * 36;
        let ca_at = base + d.w_cacc + b * 6;
        let cv_at = base + d.w_cvel + b * 6;
        let cf_at = base + d.w_cfrc + b * 6;

        let mut pm0 = 0.0f32;
        let mut pm1 = 0.0f32;
        let mut pm2 = 0.0f32;
        let mut pm3 = 0.0f32;
        let mut pm4 = 0.0f32;
        let mut pm5 = 0.0f32;
        let mut c = 0usize;
        while c < 6 {
            let cvc = work[cv_at + c];
            pm0 += work[ci_at + c] * cvc;
            pm1 += work[ci_at + 6 + c] * cvc;
            pm2 += work[ci_at + 12 + c] * cvc;
            pm3 += work[ci_at + 18 + c] * cvc;
            pm4 += work[ci_at + 24 + c] * cvc;
            pm5 += work[ci_at + 30 + c] * cvc;
            c += 1;
        }
        let vw = Vec3::new(work[cv_at], work[cv_at + 1], work[cv_at + 2]);
        let vv = Vec3::new(work[cv_at + 3], work[cv_at + 4], work[cv_at + 5]);
        let p_tau = Vec3::new(pm0, pm1, pm2);
        let p_lin = Vec3::new(pm3, pm4, pm5);
        let xf_tau = vw.cross(p_tau).add(vv.cross(p_lin));
        let xf_lin = vw.cross(p_lin);

        let mut r = 0usize;
        while r < 6 {
            let mut s = 0.0f32;
            let mut c = 0usize;
            while c < 6 {
                s += work[ci_at + r * 6 + c] * work[ca_at + c];
                c += 1;
            }
            work[cf_at + r] = s;
            r += 1;
        }
        work[cf_at] = work[cf_at] + (xf_tau.x);
        work[cf_at + 1] = work[cf_at + 1] + (xf_tau.y);
        work[cf_at + 2] = work[cf_at + 2] + (xf_tau.z);
        work[cf_at + 3] = work[cf_at + 3] + (xf_lin.x);
        work[cf_at + 4] = work[cf_at + 4] + (xf_lin.y);
        work[cf_at + 5] = work[cf_at + 5] + (xf_lin.z);

        let gcomp = model_f[d.f_gravcomp + b];
        if !grav_disabled && gcomp != 0.0f32 {
            let m_body = model_f[d.f_mass + b];
            let f_comp = Vec3::new(
                model_f[d.f_opts] * m_body * gcomp,
                model_f[d.f_opts + 1] * m_body * gcomp,
                model_f[d.f_opts + 2] * m_body * gcomp,
            );
            let t_comp = Vec3::load_mut(work, base + d.w_xipos + b * 3).cross(f_comp);
            work[cf_at] = work[cf_at] + (t_comp.x);
            work[cf_at + 1] = work[cf_at + 1] + (t_comp.y);
            work[cf_at + 2] = work[cf_at + 2] + (t_comp.z);
            work[cf_at + 3] = work[cf_at + 3] + (f_comp.x);
            work[cf_at + 4] = work[cf_at + 4] + (f_comp.y);
            work[cf_at + 5] = work[cf_at + 5] + (f_comp.z);
        }
        b += 32;
    }
    sync_cube();

    if lane == 0 {
        let mut bi_step = 0usize;
        while bi_step < d.nb - 1 {
            let body = d.nb - 1 - bi_step;
            let p = model_u[d.u_parent + body] as usize;
            if p > 0 {
                let mut m = 0usize;
                while m < 6 {
                    work[base + d.w_cfrc + p * 6 + m] =
                        work[base + d.w_cfrc + p * 6 + m] + (work[base + d.w_cfrc + body * 6 + m]);
                    m += 1;
                }
            }
            bi_step += 1;
        }
    }
    sync_cube();

    let mut i = lane;
    while i < d.nv {
        let body = model_u[d.u_dof_body + i] as usize;
        let mut s = 0.0f32;
        let mut m = 0usize;
        while m < 6 {
            s += work[base + d.w_cdof + i * 6 + m] * work[base + d.w_cfrc + body * 6 + m];
            m += 1;
        }
        work[base + d.w_bias + i] = s;
        i += 32;
    }

    // 4. 32-lane parallel world-frame geom poses.
    let mut g = lane;
    while g < d.ngeom {
        let gb = model_u[d.u_geom_body + g] as usize;
        let xb = Vec3::load_mut(work, base + d.w_xpos + gb * 3);
        let qb = Quat::load_mut(work, base + d.w_xquat + gb * 4);
        let gp = xb.add(qb.rotate(Vec3::load(model_f, d.f_geom_pos + g * 3)));
        let gq = qb.mul(Quat::load(model_f, d.f_geom_quat + g * 4));
        gp.store(work, base + d.w_gpos + g * 3);
        store_mat3_from_quat(gq, work, base + d.w_gmat + g * 9);
        g += 32;
    }
    sync_cube();
}

#[cube]
fn emit_contact(
    work: &mut [f32],
    base: usize,
    ncon: usize,
    pair_idx: usize,
    b1: usize,
    b2: usize,
    pos: Vec3,
    normal: Vec3,
    dist: f32,
    #[comptime] d: ForestDims,
) -> usize {
    let mut next_ncon = 0usize;
    next_ncon = ncon;
    if ncon < d.max_con {
        let n_len = max(normal.dot(normal).sqrt(), 1e-12f32);
        let n = normal.div(n_len);
        let ax = f32::abs(n.x);
        let ay = f32::abs(n.y);
        let az = f32::abs(n.z);
        let mut ref_axis = Vec3::new(0.0, 0.0, 1.0);
        if ax <= ay && ax <= az {
            ref_axis = Vec3::new(1.0, 0.0, 0.0);
        } else if ay <= az {
            ref_axis = Vec3::new(0.0, 1.0, 0.0);
        }
        let t1_raw = ref_axis.sub(n.scale(n.dot(ref_axis)));
        let t1 = t1_raw.div(max(t1_raw.dot(t1_raw).sqrt(), 1e-12f32));
        let t2 = n.cross(t1);

        pos.store(work, base + d.w_con_pos + ncon * 3);
        n.store(work, base + d.w_con_norm + ncon * 3);
        t1.store(work, base + d.w_con_t1 + ncon * 3);
        t2.store(work, base + d.w_con_t2 + ncon * 3);
        work[base + d.w_con_dist + ncon] = dist;
        work[base + d.w_con_meta + ncon * 4] = pair_idx as f32;
        work[base + d.w_con_meta + ncon * 4 + 1] = b1 as f32;
        work[base + d.w_con_meta + ncon * 4 + 2] = b2 as f32;
        work[base + d.w_con_meta + ncon * 4 + 3] = 0.0f32;
        next_ncon = ncon + 1;
    }
    next_ncon
}

/// Detect all active contacts across explicit pairs and assemble unilateral constraint rows.
#[cube]
fn detect_and_build_constraints(
    model_u: &[u32],
    model_f: &[f32],
    qpos: &[f32],
    q_off: usize,
    qvel: &[f32],
    v_off: usize,
    friction_scale: f32,
    work: &mut [f32],
    base: usize,
    mat: &mut [f32],
    mat_base: usize,
    #[comptime] d: ForestDims,
) {
    let dt = model_f[d.f_opts + 3];
    let impratio = model_f[d.f_opts + 4];
    let refsafe = (d.disableflags & (1u32 << 11u32)) == 0u32;
    let equality_disabled = (d.disableflags & (1u32 << 1u32)) != 0u32;
    let limits_disabled = (d.disableflags & (1u32 << 3u32)) != 0u32;
    let contacts_disabled = (d.disableflags & (1u32 << 4u32)) != 0u32;

    let mut ncon = 0usize;
    if !contacts_disabled {
        let mut p = 0usize;
        while p < d.npair {
            let mut g1 = model_u[d.u_pair_g1 + p] as usize;
            let mut g2 = model_u[d.u_pair_g2 + p] as usize;
            let mut k1 = model_u[d.u_geom_kind + g1];
            let mut k2 = model_u[d.u_geom_kind + g2];
            let mut swapped = false;
            if k1 > k2 {
                let tg = g1;
                g1 = g2;
                g2 = tg;
                let tk = k1;
                k1 = k2;
                k2 = tk;
                swapped = true;
            }
            let b1 = model_u[d.u_geom_body + g1] as usize;
            let b2 = model_u[d.u_geom_body + g2] as usize;
            let out_b1 = if swapped { b2 } else { b1 };
            let out_b2 = if swapped { b1 } else { b2 };
            let n_sign = if swapped { -1.0f32 } else { 1.0f32 };
            let margin = model_f[d.f_pair_margin + p];

            let p1 = Vec3::load_mut(work, base + d.w_gpos + g1 * 3);
            let p2 = Vec3::load_mut(work, base + d.w_gpos + g2 * 3);
            let m1_at = base + d.w_gmat + g1 * 9;
            let m2_at = base + d.w_gmat + g2 * 9;
            let s1 = Vec3::load(model_f, d.f_geom_size + g1 * 3);
            let s2 = Vec3::load(model_f, d.f_geom_size + g2 * 3);
            let rb1 = model_f[d.f_geom_rbound + g1];
            let rb2 = model_f[d.f_geom_rbound + g2];

            // Bounding-sphere / plane broadphase skip (matches MuJoCo midphase rbound test).
            let mut may_touch = true;
            if k1 == GEOM_PLANE {
                let n = mat3_col(work, m1_at, 2);
                if (!d.has_mesh || k2 != GEOM_MESH) && p2.sub(p1).dot(n) - rb2 >= margin {
                    may_touch = false;
                }
            } else if !d.has_hfield || (k1 != GEOM_HFIELD && k2 != GEOM_HFIELD) {
                let diff = p2.sub(p1);
                let lim = rb1 + rb2 + margin;
                if diff.dot(diff) >= lim * lim {
                    may_touch = false;
                }
            }

            if may_touch {
                if k1 == GEOM_PLANE && k2 == GEOM_SPHERE {
                    let n = mat3_col(work, m1_at, 2);
                    let dist = p2.sub(p1).dot(n) - s2.x;
                    if dist < margin {
                        let pos = p2.sub(n.scale(s2.x + 0.5f32 * dist));
                        ncon = emit_contact(
                            work,
                            base,
                            ncon,
                            p,
                            out_b1,
                            out_b2,
                            pos,
                            n.scale(n_sign),
                            dist,
                            d,
                        );
                    }
                } else if k1 == GEOM_PLANE && k2 == GEOM_CAPSULE {
                    let n = mat3_col(work, m1_at, 2);
                    let axis = mat3_col(work, m2_at, 2);
                    let seg = axis.scale(s2.y);
                    let e0 = p2.sub(seg);
                    let e1 = p2.add(seg);
                    let d0 = e0.sub(p1).dot(n) - s2.x;
                    let d1 = e1.sub(p1).dot(n) - s2.x;
                    if s2.y <= 1e-9f32 {
                        if d0 < margin {
                            let pos = p2.sub(n.scale(s2.x + 0.5f32 * d0));
                            ncon = emit_contact(
                                work,
                                base,
                                ncon,
                                p,
                                out_b1,
                                out_b2,
                                pos,
                                n.scale(n_sign),
                                d0,
                                d,
                            );
                        }
                    } else {
                        if d0 < margin {
                            let pos = e0.sub(n.scale(s2.x + 0.5f32 * d0));
                            ncon = emit_contact(
                                work,
                                base,
                                ncon,
                                p,
                                out_b1,
                                out_b2,
                                pos,
                                n.scale(n_sign),
                                d0,
                                d,
                            );
                        }
                        if d1 < margin {
                            let pos = e1.sub(n.scale(s2.x + 0.5f32 * d1));
                            ncon = emit_contact(
                                work,
                                base,
                                ncon,
                                p,
                                out_b1,
                                out_b2,
                                pos,
                                n.scale(n_sign),
                                d1,
                                d,
                            );
                        }
                    }
                } else if k1 == GEOM_PLANE && k2 == GEOM_BOX {
                    let n = mat3_col(work, m1_at, 2);
                    let mut ci = 0usize;
                    let mut emitted = 0usize;
                    while ci < 8 {
                        let sx = if (ci & 1usize) == 0 { -1.0f32 } else { 1.0f32 };
                        let sy = if (ci & 2usize) == 0 { -1.0f32 } else { 1.0f32 };
                        let sz = if (ci & 4usize) == 0 { -1.0f32 } else { 1.0f32 };
                        let local = Vec3::new(sx * s2.x, sy * s2.y, sz * s2.z);
                        let world = p2.add(mat3_mul_vec(work, m2_at, local));
                        let dist = world.sub(p1).dot(n);
                        if dist < margin && emitted < 4 {
                            let pos = world.sub(n.scale(0.5f32 * dist));
                            ncon = emit_contact(
                                work,
                                base,
                                ncon,
                                p,
                                out_b1,
                                out_b2,
                                pos,
                                n.scale(n_sign),
                                dist,
                                d,
                            );
                            emitted += 1;
                        }
                        ci += 1;
                    }
                } else if k1 == GEOM_PLANE && k2 == GEOM_CYLINDER {
                    let n = mat3_col(work, m1_at, 2);
                    let axis = mat3_col(work, m2_at, 2);
                    let cos_a = axis.dot(n);
                    let radial = axis.scale(cos_a).sub(n);
                    let rad_norm = radial.dot(radial).sqrt();
                    if rad_norm < 1e-5f32 {
                        let sign = if cos_a >= 0.0f32 { -1.0f32 } else { 1.0f32 };
                        let cap = p2.add(axis.scale(sign * s2.y));
                        let u = mat3_col(work, m2_at, 0).scale(s2.x);
                        let v = mat3_col(work, m2_at, 1).scale(s2.x);
                        let mut ri = 0usize;
                        while ri < 4 {
                            let mut pt = cap.sub(v);
                            if ri == 0 {
                                pt = cap.add(u);
                            } else if ri == 1 {
                                pt = cap.sub(u);
                            } else if ri == 2 {
                                pt = cap.add(v);
                            }
                            let dist = pt.sub(p1).dot(n);
                            if dist < margin {
                                let pos = pt.sub(n.scale(0.5f32 * dist));
                                ncon = emit_contact(
                                    work,
                                    base,
                                    ncon,
                                    p,
                                    out_b1,
                                    out_b2,
                                    pos,
                                    n.scale(n_sign),
                                    dist,
                                    d,
                                );
                            }
                            ri += 1;
                        }
                    } else {
                        let dir = radial.div(rad_norm);
                        let mut si = 0usize;
                        while si < 2 {
                            let sign = if si == 0 { -1.0f32 } else { 1.0f32 };
                            let pt = p2.add(axis.scale(sign * s2.y)).add(dir.scale(s2.x));
                            let dist = pt.sub(p1).dot(n);
                            if dist < margin {
                                let pos = pt.sub(n.scale(0.5f32 * dist));
                                ncon = emit_contact(
                                    work,
                                    base,
                                    ncon,
                                    p,
                                    out_b1,
                                    out_b2,
                                    pos,
                                    n.scale(n_sign),
                                    dist,
                                    d,
                                );
                            }
                            si += 1;
                        }
                    }
                } else if k1 == GEOM_SPHERE && k2 == GEOM_SPHERE {
                    let diff = p2.sub(p1);
                    let dist_c = diff.dot(diff).sqrt();
                    let dist = dist_c - (s1.x + s2.x);
                    if dist < margin {
                        let mut n = Vec3::new(0.0, 0.0, 1.0);
                        if dist_c > 1e-10f32 {
                            n = diff.div(dist_c);
                        }
                        let pos = p1.add(n.scale(s1.x + 0.5f32 * dist));
                        ncon = emit_contact(
                            work,
                            base,
                            ncon,
                            p,
                            out_b1,
                            out_b2,
                            pos,
                            n.scale(n_sign),
                            dist,
                            d,
                        );
                    }
                } else if k1 == GEOM_SPHERE && k2 == GEOM_CAPSULE {
                    let axis = mat3_col(work, m2_at, 2);
                    let t = min(max(p1.sub(p2).dot(axis), -s2.y), s2.y);
                    let closest = p2.add(axis.scale(t));
                    let diff = closest.sub(p1);
                    let dist_c = diff.dot(diff).sqrt();
                    let dist = dist_c - (s1.x + s2.x);
                    if dist < margin {
                        let mut n = Vec3::new(0.0, 0.0, 1.0);
                        if dist_c > 1e-10f32 {
                            n = diff.div(dist_c);
                        }
                        let pos = p1.add(n.scale(s1.x + 0.5f32 * dist));
                        ncon = emit_contact(
                            work,
                            base,
                            ncon,
                            p,
                            out_b1,
                            out_b2,
                            pos,
                            n.scale(n_sign),
                            dist,
                            d,
                        );
                    }
                } else if k1 == GEOM_CAPSULE && (k2 == GEOM_CAPSULE || k2 == GEOM_CYLINDER) {
                    let u = mat3_col(work, m1_at, 2);
                    let v = mat3_col(work, m2_at, 2);
                    let w0 = p1.sub(p2);
                    let bv = u.dot(v);
                    let dv = u.dot(w0);
                    let ev = v.dot(w0);
                    let denom = 1.0f32 - bv * bv;
                    let mut s = if denom > 1e-8f32 {
                        (bv * ev - dv) / denom
                    } else {
                        0.0f32
                    };
                    s = min(max(s, -s1.y), s1.y);
                    let t = min(max(ev + bv * s, -s2.y), s2.y);
                    s = min(max(bv * t - dv, -s1.y), s1.y);
                    let c1 = p1.add(u.scale(s));
                    let c2 = p2.add(v.scale(t));
                    let diff = c2.sub(c1);
                    let dist_c = diff.dot(diff).sqrt();
                    let dist = dist_c - (s1.x + s2.x);
                    if dist < margin {
                        let mut n = Vec3::new(0.0, 0.0, 1.0);
                        if dist_c > 1e-10f32 {
                            n = diff.div(dist_c);
                        }
                        let pos = c1.add(n.scale(s1.x + 0.5f32 * dist));
                        ncon = emit_contact(
                            work,
                            base,
                            ncon,
                            p,
                            out_b1,
                            out_b2,
                            pos,
                            n.scale(n_sign),
                            dist,
                            d,
                        );
                    }
                } else if k1 == GEOM_SPHERE && k2 == GEOM_BOX {
                    let local = mat3_tmul_vec(work, m2_at, p1.sub(p2));
                    let clamped = Vec3::new(
                        min(max(local.x, -s2.x), s2.x),
                        min(max(local.y, -s2.y), s2.y),
                        min(max(local.z, -s2.z), s2.z),
                    );
                    let delta = local.sub(clamped);
                    let dist_c = delta.dot(delta).sqrt();
                    if dist_c > 1e-10f32 {
                        let dist = dist_c - s1.x;
                        if dist < margin {
                            let n = mat3_mul_vec(work, m2_at, delta.div(-dist_c));
                            let pos = p1.add(n.scale(s1.x + 0.5f32 * dist));
                            ncon = emit_contact(
                                work,
                                base,
                                ncon,
                                p,
                                out_b1,
                                out_b2,
                                pos,
                                n.scale(n_sign),
                                dist,
                                d,
                            );
                        }
                    }
                } else if d.has_ellipsoid && k1 == GEOM_PLANE && k2 == GEOM_ELLIPSOID {
                    let n = mat3_col(work, m1_at, 2);
                    let n_loc = mat3_tmul_vec(work, m2_at, n);
                    let sx = max(s2.x, 1e-12f32);
                    let sy = max(s2.y, 1e-12f32);
                    let szz = max(s2.z, 1e-12f32);
                    let denom = max(
                        (sx * n_loc.x * sx * n_loc.x
                            + sy * n_loc.y * sy * n_loc.y
                            + szz * n_loc.z * szz * n_loc.z)
                            .sqrt(),
                        1e-12f32,
                    );
                    let q_loc = Vec3::new(
                        -sx * sx * n_loc.x / denom,
                        -sy * sy * n_loc.y / denom,
                        -szz * szz * n_loc.z / denom,
                    );
                    let q_world = p2.add(mat3_mul_vec(work, m2_at, q_loc));
                    let dist = q_world.sub(p1).dot(n);
                    if dist < margin {
                        let pos = q_world.sub(n.scale(0.5f32 * dist));
                        ncon = emit_contact(
                            work,
                            base,
                            ncon,
                            p,
                            out_b1,
                            out_b2,
                            pos,
                            n.scale(n_sign),
                            dist,
                            d,
                        );
                    }
                } else if d.has_mesh && k1 == GEOM_PLANE && k2 == GEOM_MESH {
                    let mid_u = model_u[d.u_geom_dataid + g2];
                    if mid_u != NONE_U32 {
                        let mid = mid_u as usize;
                        let vadr = model_u[d.u_mesh_vadr + mid] as usize;
                        let vnum = model_u[d.u_mesh_vnum + mid] as usize;
                        let n = mat3_col(work, m1_at, 2);
                        // Keep up to 4 deepest penetrating vertices.
                        let mut b_d0 = 1e30f32;
                        let mut b_d1 = 1e30f32;
                        let mut b_d2 = 1e30f32;
                        let mut b_d3 = 1e30f32;
                        let mut b_p0 = Vec3::zero();
                        let mut b_p1 = Vec3::zero();
                        let mut b_p2 = Vec3::zero();
                        let mut b_p3 = Vec3::zero();
                        let mut vi = 0usize;
                        while vi < vnum {
                            let vv = Vec3::load(model_f, d.f_mesh_verts + (vadr + vi) * 3);
                            let world = p2.add(mat3_mul_vec(work, m2_at, vv));
                            let dist = world.sub(p1).dot(n);
                            if dist < margin {
                                if dist < b_d0 {
                                    b_d3 = b_d2;
                                    b_p3 = b_p2;
                                    b_d2 = b_d1;
                                    b_p2 = b_p1;
                                    b_d1 = b_d0;
                                    b_p1 = b_p0;
                                    b_d0 = dist;
                                    b_p0 = world;
                                } else if dist < b_d1 {
                                    b_d3 = b_d2;
                                    b_p3 = b_p2;
                                    b_d2 = b_d1;
                                    b_p2 = b_p1;
                                    b_d1 = dist;
                                    b_p1 = world;
                                } else if dist < b_d2 {
                                    b_d3 = b_d2;
                                    b_p3 = b_p2;
                                    b_d2 = dist;
                                    b_p2 = world;
                                } else if dist < b_d3 {
                                    b_d3 = dist;
                                    b_p3 = world;
                                }
                            }
                            vi += 1;
                        }
                        if b_d0 < margin {
                            ncon = emit_contact(
                                work,
                                base,
                                ncon,
                                p,
                                out_b1,
                                out_b2,
                                b_p0.sub(n.scale(0.5f32 * b_d0)),
                                n.scale(n_sign),
                                b_d0,
                                d,
                            );
                        }
                        if b_d1 < margin {
                            ncon = emit_contact(
                                work,
                                base,
                                ncon,
                                p,
                                out_b1,
                                out_b2,
                                b_p1.sub(n.scale(0.5f32 * b_d1)),
                                n.scale(n_sign),
                                b_d1,
                                d,
                            );
                        }
                        if b_d2 < margin {
                            ncon = emit_contact(
                                work,
                                base,
                                ncon,
                                p,
                                out_b1,
                                out_b2,
                                b_p2.sub(n.scale(0.5f32 * b_d2)),
                                n.scale(n_sign),
                                b_d2,
                                d,
                            );
                        }
                        if b_d3 < margin {
                            ncon = emit_contact(
                                work,
                                base,
                                ncon,
                                p,
                                out_b1,
                                out_b2,
                                b_p3.sub(n.scale(0.5f32 * b_d3)),
                                n.scale(n_sign),
                                b_d3,
                                d,
                            );
                        }
                    }
                } else if d.has_hfield && k2 == GEOM_HFIELD && k1 != GEOM_PLANE {
                    // Since GEOM_HFIELD == 7 is highest enum, normalized pair always has k2 == GEOM_HFIELD
                    // and k1 == other geom; contact normal from geom1->geom2 is -n_hf_world.
                    let hf_u = model_u[d.u_geom_dataid + g2];
                    if hf_u != NONE_U32 {
                        let hf_id = hf_u as usize;
                        let base_z = -model_f[d.f_hf_size + hf_id * 4 + 3];
                        if k1 == GEOM_SPHERE {
                            let loc = mat3_tmul_vec(work, m2_at, p1.sub(p2));
                            let hq = sample_hfield_gpu(model_u, model_f, hf_id, loc.x, loc.y, d);
                            if hq.z > 0.0f32 && loc.z + s1.x >= base_z {
                                let dist = (loc.z - hq.w) * hq.z - s1.x;
                                if dist < margin {
                                    let n_hf =
                                        mat3_mul_vec(work, m2_at, Vec3::new(hq.x, hq.y, hq.z));
                                    let pos = p1.sub(n_hf.scale(s1.x + 0.5f32 * dist));
                                    // Normal from k1(sphere) -> k2(hfield) is -n_hf; n_sign flips if original order was (hfield, sphere).
                                    ncon = emit_contact(
                                        work,
                                        base,
                                        ncon,
                                        p,
                                        out_b1,
                                        out_b2,
                                        pos,
                                        n_hf.scale(-n_sign),
                                        dist,
                                        d,
                                    );
                                }
                            }
                        } else if k1 == GEOM_CAPSULE {
                            let axis = mat3_col(work, m1_at, 2);
                            let mut si = 0usize;
                            while si < 3 {
                                let sc = if si == 0 {
                                    -s1.y
                                } else if si == 1 {
                                    0.0f32
                                } else {
                                    s1.y
                                };
                                let pt = p1.add(axis.scale(sc));
                                let loc = mat3_tmul_vec(work, m2_at, pt.sub(p2));
                                let hq =
                                    sample_hfield_gpu(model_u, model_f, hf_id, loc.x, loc.y, d);
                                if hq.z > 0.0f32 && loc.z + s1.x >= base_z {
                                    let dist = (loc.z - hq.w) * hq.z - s1.x;
                                    if dist < margin {
                                        let n_hf =
                                            mat3_mul_vec(work, m2_at, Vec3::new(hq.x, hq.y, hq.z));
                                        let pos = pt.sub(n_hf.scale(s1.x + 0.5f32 * dist));
                                        ncon = emit_contact(
                                            work,
                                            base,
                                            ncon,
                                            p,
                                            out_b1,
                                            out_b2,
                                            pos,
                                            n_hf.scale(-n_sign),
                                            dist,
                                            d,
                                        );
                                    }
                                }
                                si += 1;
                            }
                        } else if k1 == GEOM_BOX {
                            let mut ci = 0usize;
                            let mut emitted = 0usize;
                            while ci < 8 {
                                let sx = if (ci & 1usize) == 0 { -1.0f32 } else { 1.0f32 };
                                let sy = if (ci & 2usize) == 0 { -1.0f32 } else { 1.0f32 };
                                let sz = if (ci & 4usize) == 0 { -1.0f32 } else { 1.0f32 };
                                let pt = p1.add(mat3_mul_vec(
                                    work,
                                    m1_at,
                                    Vec3::new(sx * s1.x, sy * s1.y, sz * s1.z),
                                ));
                                let loc = mat3_tmul_vec(work, m2_at, pt.sub(p2));
                                let hq =
                                    sample_hfield_gpu(model_u, model_f, hf_id, loc.x, loc.y, d);
                                if hq.z > 0.0f32 && loc.z >= base_z {
                                    let dist = (loc.z - hq.w) * hq.z;
                                    if dist < margin && emitted < 4 {
                                        let n_hf =
                                            mat3_mul_vec(work, m2_at, Vec3::new(hq.x, hq.y, hq.z));
                                        let pos = pt.sub(n_hf.scale(0.5f32 * dist));
                                        ncon = emit_contact(
                                            work,
                                            base,
                                            ncon,
                                            p,
                                            out_b1,
                                            out_b2,
                                            pos,
                                            n_hf.scale(-n_sign),
                                            dist,
                                            d,
                                        );
                                        emitted += 1;
                                    }
                                }
                                ci += 1;
                            }
                        } else if k1 == GEOM_ELLIPSOID {
                            let loc_c = mat3_tmul_vec(work, m2_at, p1.sub(p2));
                            let hq0 =
                                sample_hfield_gpu(model_u, model_f, hf_id, loc_c.x, loc_c.y, d);
                            if hq0.z > 0.0f32 {
                                let n0 = mat3_mul_vec(work, m2_at, Vec3::new(hq0.x, hq0.y, hq0.z));
                                let sup = support_world_gpu(
                                    model_u,
                                    model_f,
                                    work,
                                    g1,
                                    k1,
                                    p1,
                                    m1_at,
                                    s1,
                                    n0.scale(-1.0f32),
                                    d,
                                );
                                let loc = mat3_tmul_vec(work, m2_at, sup.sub(p2));
                                let hq =
                                    sample_hfield_gpu(model_u, model_f, hf_id, loc.x, loc.y, d);
                                if hq.z > 0.0f32 && loc.z >= base_z {
                                    let dist = (loc.z - hq.w) * hq.z;
                                    if dist < margin {
                                        let n_hf =
                                            mat3_mul_vec(work, m2_at, Vec3::new(hq.x, hq.y, hq.z));
                                        let pos = sup.sub(n_hf.scale(0.5f32 * dist));
                                        ncon = emit_contact(
                                            work,
                                            base,
                                            ncon,
                                            p,
                                            out_b1,
                                            out_b2,
                                            pos,
                                            n_hf.scale(-n_sign),
                                            dist,
                                            d,
                                        );
                                    }
                                }
                            }
                        } else if d.has_mesh && k1 == GEOM_MESH {
                            let mid_u = model_u[d.u_geom_dataid + g1];
                            if mid_u != NONE_U32 {
                                let mid = mid_u as usize;
                                let vadr = model_u[d.u_mesh_vadr + mid] as usize;
                                let vnum = model_u[d.u_mesh_vnum + mid] as usize;
                                let mut emitted = 0usize;
                                let mut vi = 0usize;
                                while vi < vnum {
                                    let vv = Vec3::load(model_f, d.f_mesh_verts + (vadr + vi) * 3);
                                    let pt = p1.add(mat3_mul_vec(work, m1_at, vv));
                                    let loc = mat3_tmul_vec(work, m2_at, pt.sub(p2));
                                    let hq =
                                        sample_hfield_gpu(model_u, model_f, hf_id, loc.x, loc.y, d);
                                    if hq.z > 0.0f32 && loc.z >= base_z {
                                        let dist = (loc.z - hq.w) * hq.z;
                                        if dist < margin && emitted < 4 {
                                            let n_hf = mat3_mul_vec(
                                                work,
                                                m2_at,
                                                Vec3::new(hq.x, hq.y, hq.z),
                                            );
                                            let pos = pt.sub(n_hf.scale(0.5f32 * dist));
                                            ncon = emit_contact(
                                                work,
                                                base,
                                                ncon,
                                                p,
                                                out_b1,
                                                out_b2,
                                                pos,
                                                n_hf.scale(-n_sign),
                                                dist,
                                                d,
                                            );
                                            emitted += 1;
                                        }
                                    }
                                    vi += 1;
                                }
                            }
                        }
                    }
                } else if (d.has_ellipsoid || d.has_mesh)
                    && k1 != GEOM_PLANE
                    && k2 != GEOM_HFIELD
                    && (k1 == GEOM_ELLIPSOID
                        || k2 == GEOM_ELLIPSOID
                        || k1 == GEOM_MESH
                        || k2 == GEOM_MESH)
                {
                    ncon = convex_mpr_emit(
                        model_u, model_f, work, base, ncon, p, out_b1, out_b2, n_sign, g1, k1, p1,
                        m1_at, s1, g2, k2, p2, m2_at, s2, d,
                    );
                }
            }
            p += 1;
        }
    }

    // Build constraint rows (equalities + joint/tendon limits + contacts).
    let mut nrow = 0usize;
    let mut nec = 0usize;

    // 0. Bilateral equality constraints (Connect=0, Weld=1, Joint=2).
    if d.has_equality && !equality_disabled {
        let mut ei = 0usize;
        while ei < d.neq {
            let active = model_u[d.u_eq_meta + ei * 4 + 1];
            if active != 0u32 {
                let kind = model_u[d.u_eq_meta + ei * 4];
                let o1 = model_u[d.u_eq_meta + ei * 4 + 2];
                let o2 = model_u[d.u_eq_meta + ei * 4 + 3];
                let d_at = d.f_eq_data + ei * 11;
                let sr0 = model_f[d.f_eq_solref + ei * 2];
                let sr1 = model_f[d.f_eq_solref + ei * 2 + 1];
                let si0 = model_f[d.f_eq_solimp + ei * 5];
                let si1 = model_f[d.f_eq_solimp + ei * 5 + 1];
                let si2 = model_f[d.f_eq_solimp + ei * 5 + 2];
                let si3 = model_f[d.f_eq_solimp + ei * 5 + 3];
                let si4 = model_f[d.f_eq_solimp + ei * 5 + 4];

                if kind == 2u32 {
                    // Joint polynomial equality: q1 - poly(q2) = 0.
                    if o1 != NONE_U32 && nrow < d.max_rows {
                        let qa1 = (o1 >> 16u32) as usize;
                        let da1 = (o1 & 0xffffu32) as usize;
                        let c0 = model_f[d_at];
                        let c1 = model_f[d_at + 1];
                        let c2 = model_f[d_at + 2];
                        let c3 = model_f[d_at + 3];
                        let c4 = model_f[d_at + 4];
                        let j_at = base + d.w_row_j + nrow * d.nv;
                        let mut k = 0usize;
                        while k < d.nv {
                            work[j_at + k] = 0.0f32;
                            k += 1;
                        }
                        work[j_at + da1] = 1.0f32;
                        let mut pos = qpos[q_off + qa1] - c0;
                        let mut iw = model_f[d.f_dof_invw + da1];
                        let mut vel = qvel[v_off + da1];
                        if o2 != NONE_U32 {
                            let qa2 = (o2 >> 16u32) as usize;
                            let da2 = (o2 & 0xffffu32) as usize;
                            let y = qpos[q_off + qa2];
                            let poly = c0 + y * (c1 + y * (c2 + y * (c3 + y * c4)));
                            let dpoly =
                                c1 + y * (2.0f32 * c2 + y * (3.0f32 * c3 + y * 4.0f32 * c4));
                            pos = qpos[q_off + qa1] - poly;
                            work[j_at + da2] = work[j_at + da2] - dpoly;
                            iw += model_f[d.f_dof_invw + da2];
                            vel -= dpoly * qvel[v_off + da2];
                        }
                        let kbi = eval_kbimp_gpu(
                            sr0,
                            sr1,
                            si0,
                            si1,
                            si2,
                            si3,
                            si4,
                            f32::abs(pos),
                            dt,
                            refsafe,
                        );
                        let r_val = max(max(iw, 1e-12f32) * (1.0f32 - kbi.z) / kbi.z, 1e-12f32);
                        work[base + d.w_row_aref + nrow] = -kbi.y * vel - kbi.x * kbi.z * pos;
                        work[base + d.w_row_d + nrow] = 1.0f32 / r_val;
                        work[base + d.w_row_bilat + nrow] = 1.0f32;
                        let m_at = base + d.w_row_meta + nrow * 6;
                        work[m_at] = -10000.0f32; // bilateral equality marker
                        work[m_at + 1] = 0.0f32;
                        work[m_at + 2] = kbi.x;
                        work[m_at + 3] = kbi.y;
                        work[m_at + 4] = kbi.z;
                        work[m_at + 5] = pos;
                        nrow += 1;
                    }
                } else {
                    // Connect (kind == 0) or Weld (kind == 1).
                    let b1 = o1 as usize;
                    let b2 = if o2 == NONE_U32 { 0usize } else { o2 as usize };
                    let q1 = Quat::load_mut(work, base + d.w_xquat + b1 * 4);
                    let q2 = Quat::load_mut(work, base + d.w_xquat + b2 * 4);
                    let p1 = Vec3::load_mut(work, base + d.w_xpos + b1 * 3)
                        .add(q1.rotate(Vec3::load(model_f, d_at)));
                    let p2 = Vec3::load_mut(work, base + d.w_xpos + b2 * 3)
                        .add(q2.rotate(Vec3::load(model_f, d_at + 3)));
                    let err_p = p1.sub(p2);
                    let mut err_r = Vec3::zero();
                    let mut tscale = 1.0f32;
                    let mut pos_imp = err_p.dot(err_p).sqrt();
                    if kind == 1u32 {
                        let ts_raw = model_f[d_at + 10];
                        if ts_raw > 0.0f32 {
                            tscale = ts_raw;
                        }
                        let mut rel = Quat::load(model_f, d_at + 6);
                        let rn = rel.dot(rel).sqrt();
                        if rn > 1e-10f32 {
                            rel = rel.div(rn);
                        } else {
                            rel = Quat::identity();
                        }
                        let q_tgt = q1.mul(rel);
                        let mut q_diff = q2.conjugate().mul(q_tgt);
                        if q_diff.w < 0.0f32 {
                            q_diff = q_diff.scale(-1.0f32);
                        }
                        let vp = Vec3::new(q_diff.x, q_diff.y, q_diff.z);
                        let vn = vp.dot(vp).sqrt();
                        let mut err_r_loc = vp.scale(2.0f32);
                        if vn > 1e-10f32 {
                            err_r_loc = vp.scale(2.0f32 * f32::atan2(vn, q_diff.w) / vn);
                        }
                        err_r = q2.rotate(err_r_loc).scale(tscale);
                        pos_imp = (err_p.dot(err_p) + err_r.dot(err_r)).sqrt();
                    }
                    let kbi =
                        eval_kbimp_gpu(sr0, sr1, si0, si1, si2, si3, si4, pos_imp, dt, refsafe);
                    let iw_p = max(
                        model_f[d.f_body_invw + b1] + model_f[d.f_body_invw + b2],
                        1e-12f32,
                    );
                    let r_p = max(iw_p * (1.0f32 - kbi.z) / kbi.z, 1e-12f32);

                    // 3 translational rows.
                    let mut ax = 0usize;
                    while ax < 3 {
                        if nrow < d.max_rows {
                            let mut axis = Vec3::new(0.0f32, 0.0f32, 1.0f32);
                            let mut err_k = err_p.z;
                            if ax == 0 {
                                axis = Vec3::new(1.0f32, 0.0f32, 0.0f32);
                                err_k = err_p.x;
                            } else if ax == 1 {
                                axis = Vec3::new(0.0f32, 1.0f32, 0.0f32);
                                err_k = err_p.y;
                            }
                            let j_at = base + d.w_row_j + nrow * d.nv;
                            let mut k = 0usize;
                            while k < d.nv {
                                work[j_at + k] = 0.0f32;
                                k += 1;
                            }
                            let tau1 = p1.cross(axis);
                            let mut cur = 0usize;
                            cur = b1;
                            while cur > 0 {
                                let jt = model_u[d.u_jtype + cur];
                                let da = model_u[d.u_dadr + cur] as usize;
                                let w = joint_dof_width(jt, d.has_ball);
                                let mut kk = 0usize;
                                while kk < w {
                                    let cd = base + d.w_cdof + (da + kk) * 6;
                                    let val = work[cd] * tau1.x
                                        + work[cd + 1] * tau1.y
                                        + work[cd + 2] * tau1.z
                                        + work[cd + 3] * axis.x
                                        + work[cd + 4] * axis.y
                                        + work[cd + 5] * axis.z;
                                    work[j_at + da + kk] = work[j_at + da + kk] + val;
                                    kk += 1;
                                }
                                cur = model_u[d.u_parent + cur] as usize;
                            }
                            let tau2 = p2.cross(axis);
                            let mut cur = 0usize;
                            cur = b2;
                            while cur > 0 {
                                let jt = model_u[d.u_jtype + cur];
                                let da = model_u[d.u_dadr + cur] as usize;
                                let w = joint_dof_width(jt, d.has_ball);
                                let mut kk = 0usize;
                                while kk < w {
                                    let cd = base + d.w_cdof + (da + kk) * 6;
                                    let val = work[cd] * tau2.x
                                        + work[cd + 1] * tau2.y
                                        + work[cd + 2] * tau2.z
                                        + work[cd + 3] * axis.x
                                        + work[cd + 4] * axis.y
                                        + work[cd + 5] * axis.z;
                                    work[j_at + da + kk] = work[j_at + da + kk] - val;
                                    kk += 1;
                                }
                                cur = model_u[d.u_parent + cur] as usize;
                            }
                            let mut vel = 0.0f32;
                            let mut k = 0usize;
                            while k < d.nv {
                                vel += work[j_at + k] * qvel[v_off + k];
                                k += 1;
                            }
                            work[base + d.w_row_aref + nrow] = -kbi.y * vel - kbi.x * kbi.z * err_k;
                            work[base + d.w_row_d + nrow] = 1.0f32 / r_p;
                            work[base + d.w_row_bilat + nrow] = 1.0f32;
                            work[base + d.w_row_meta + nrow * 6] = -10000.0f32;
                            work[base + d.w_row_meta + nrow * 6 + 3] = kbi.y;
                            nrow += 1;
                        }
                        ax += 1;
                    }
                    // 3 rotational rows for Weld.
                    if kind == 1u32 {
                        let mut ax = 0usize;
                        while ax < 3 {
                            if nrow < d.max_rows {
                                let mut err_k = err_r.z;
                                if ax == 0 {
                                    err_k = err_r.x;
                                } else if ax == 1 {
                                    err_k = err_r.y;
                                }
                                let j_at = base + d.w_row_j + nrow * d.nv;
                                let mut k = 0usize;
                                while k < d.nv {
                                    work[j_at + k] = 0.0f32;
                                    k += 1;
                                }
                                let mut cur = 0usize;
                                cur = b1;
                                while cur > 0 {
                                    let jt = model_u[d.u_jtype + cur];
                                    let da = model_u[d.u_dadr + cur] as usize;
                                    let w = joint_dof_width(jt, d.has_ball);
                                    let mut kk = 0usize;
                                    while kk < w {
                                        let cd = base + d.w_cdof + (da + kk) * 6;
                                        work[j_at + da + kk] =
                                            work[j_at + da + kk] + work[cd + ax] * tscale;
                                        kk += 1;
                                    }
                                    cur = model_u[d.u_parent + cur] as usize;
                                }
                                let mut cur = 0usize;
                                cur = b2;
                                while cur > 0 {
                                    let jt = model_u[d.u_jtype + cur];
                                    let da = model_u[d.u_dadr + cur] as usize;
                                    let w = joint_dof_width(jt, d.has_ball);
                                    let mut kk = 0usize;
                                    while kk < w {
                                        let cd = base + d.w_cdof + (da + kk) * 6;
                                        work[j_at + da + kk] =
                                            work[j_at + da + kk] - work[cd + ax] * tscale;
                                        kk += 1;
                                    }
                                    cur = model_u[d.u_parent + cur] as usize;
                                }
                                let mut vel = 0.0f32;
                                let mut iw_r = 0.0f32;
                                let mut k = 0usize;
                                while k < d.nv {
                                    let jk = work[j_at + k];
                                    vel += jk * qvel[v_off + k];
                                    iw_r += jk * jk * model_f[d.f_dof_invw + k];
                                    k += 1;
                                }
                                let r_r =
                                    max(max(iw_r, 1e-12f32) * (1.0f32 - kbi.z) / kbi.z, 1e-12f32);
                                work[base + d.w_row_aref + nrow] =
                                    -kbi.y * vel - kbi.x * kbi.z * err_k;
                                work[base + d.w_row_d + nrow] = 1.0f32 / r_r;
                                work[base + d.w_row_bilat + nrow] = 1.0f32;
                                work[base + d.w_row_meta + nrow * 6] = -10000.0f32;
                                work[base + d.w_row_meta + nrow * 6 + 3] = kbi.y;
                                nrow += 1;
                            }
                            ax += 1;
                        }
                    }
                }
            }
            ei += 1;
        }
    }

    if !limits_disabled {
        let mut b = 1usize;
        while b < d.nb {
            let jt = model_u[d.u_jtype + b];
            if jt != JTYPE_FREE && (!d.has_ball || jt != JTYPE_BALL) {
                let da = model_u[d.u_dadr + b] as usize;
                let qa = model_u[d.u_qadr + b] as usize;
                if model_u[d.u_jnt_limited + da] != 0u32 && nrow < d.max_rows {
                    let q = qpos[q_off + qa];
                    let r_lo = model_f[d.f_jnt_range + da * 2];
                    let r_hi = model_f[d.f_jnt_range + da * 2 + 1];
                    let jmargin = model_f[d.f_jnt_margin + da];
                    let mut active = false;
                    let mut dist = 0.0f32;
                    let mut sign = 1.0f32;
                    if q - r_lo < jmargin {
                        active = true;
                        dist = q - r_lo;
                        sign = 1.0f32;
                    } else if r_hi - q < jmargin {
                        active = true;
                        dist = r_hi - q;
                        sign = -1.0f32;
                    }
                    if active {
                        let pos = dist - jmargin;
                        let vel = sign * qvel[v_off + da];
                        let kbi = eval_kbimp_gpu(
                            model_f[d.f_jnt_solref + da * 2],
                            model_f[d.f_jnt_solref + da * 2 + 1],
                            model_f[d.f_jnt_solimp + da * 5],
                            model_f[d.f_jnt_solimp + da * 5 + 1],
                            model_f[d.f_jnt_solimp + da * 5 + 2],
                            model_f[d.f_jnt_solimp + da * 5 + 3],
                            model_f[d.f_jnt_solimp + da * 5 + 4],
                            pos,
                            dt,
                            refsafe,
                        );
                        let iw = model_f[d.f_dof_invw + da];
                        let r_val = max(iw * (1.0f32 - kbi.z) / kbi.z, 1e-12f32);
                        let j_at = base + d.w_row_j + nrow * d.nv;
                        let mut k = 0usize;
                        while k < d.nv {
                            work[j_at + k] = 0.0f32;
                            k += 1;
                        }
                        work[j_at + da] = sign;
                        work[base + d.w_row_aref + nrow] = -kbi.y * vel - kbi.x * kbi.z * pos;
                        work[base + d.w_row_d + nrow] = 1.0f32 / r_val;
                        work[base + d.w_row_bilat + nrow] = 0.0f32;
                        let m_at = base + d.w_row_meta + nrow * 6;
                        work[m_at] = -1.0f32 - (da as f32); // negative marks joint limit on dof `da`
                        work[m_at + 1] = sign;
                        work[m_at + 2] = kbi.x;
                        work[m_at + 3] = kbi.y;
                        work[m_at + 4] = kbi.z;
                        work[m_at + 5] = pos;
                        nrow += 1;
                    }
                }
            }
            b += 1;
        }
        // 1b. Tendon limits.
        if d.has_tendon {
            let mut ti = 0usize;
            while ti < d.ntendon {
                let lim = model_u[d.u_tendon_meta + ti * 4 + 3];
                if lim != 0u32 && nrow < d.max_rows {
                    let tv = eval_tendon_gpu(
                        model_u, model_f, qpos, q_off, qvel, v_off, work, base, ti, d,
                    );
                    let t_len = tv.x;
                    let t_vel = tv.y;
                    let prm = d.f_tendon_prm + ti * 13;
                    let r_lo = model_f[prm + 3];
                    let r_hi = model_f[prm + 4];
                    let tmargin = model_f[prm + 5];
                    let mut active = false;
                    let mut dist = 0.0f32;
                    let mut sign = 1.0f32;
                    if t_len - r_lo < tmargin {
                        active = true;
                        dist = t_len - r_lo;
                        sign = 1.0f32;
                    } else if r_hi - t_len < tmargin {
                        active = true;
                        dist = r_hi - t_len;
                        sign = -1.0f32;
                    }
                    if active {
                        let pos = dist - tmargin;
                        let vel = sign * t_vel;
                        let kbi = eval_kbimp_gpu(
                            model_f[prm + 6],
                            model_f[prm + 7],
                            model_f[prm + 8],
                            model_f[prm + 9],
                            model_f[prm + 10],
                            model_f[prm + 11],
                            model_f[prm + 12],
                            pos,
                            dt,
                            refsafe,
                        );
                        let j_at = base + d.w_row_j + nrow * d.nv;
                        let mut iw = 0.0f32;
                        let mut k = 0usize;
                        while k < d.nv {
                            let jv = work[base + d.w_t_j + k];
                            work[j_at + k] = sign * jv;
                            iw += jv * jv * model_f[d.f_dof_invw + k];
                            k += 1;
                        }
                        let r_val = max(max(iw, 1e-12f32) * (1.0f32 - kbi.z) / kbi.z, 1e-12f32);
                        work[base + d.w_row_aref + nrow] = -kbi.y * vel - kbi.x * kbi.z * pos;
                        work[base + d.w_row_d + nrow] = 1.0f32 / r_val;
                        work[base + d.w_row_bilat + nrow] = 0.0f32;
                        work[base + d.w_row_meta + nrow * 6] = -10000.0f32;
                        work[base + d.w_row_meta + nrow * 6 + 3] = kbi.y;
                        nrow += 1;
                    }
                }
                ti += 1;
            }
        }
    }

    // Contact constraint rows (condim=1 or pyramidal 4-facet condim>=3).
    let mut ci = 0usize;
    while ci < ncon {
        let p = work[base + d.w_con_meta + ci * 4] as usize;
        let b1 = work[base + d.w_con_meta + ci * 4 + 1] as usize;
        let b2 = work[base + d.w_con_meta + ci * 4 + 2] as usize;
        let cpos = Vec3::load_mut(work, base + d.w_con_pos + ci * 3);
        let cn = Vec3::load_mut(work, base + d.w_con_norm + ci * 3);
        let ct1 = Vec3::load_mut(work, base + d.w_con_t1 + ci * 3);
        let ct2 = Vec3::load_mut(work, base + d.w_con_t2 + ci * 3);
        let cdist = work[base + d.w_con_dist + ci];
        let pos_pen = cdist - (model_f[d.f_pair_margin + p] - model_f[d.f_pair_gap + p]);
        if pos_pen < 0.0f32 {
            let dim = model_u[d.u_pair_dim + p];
            let kbi = eval_kbimp_gpu(
                model_f[d.f_pair_solref + p * 2],
                model_f[d.f_pair_solref + p * 2 + 1],
                model_f[d.f_pair_solimp + p * 5],
                model_f[d.f_pair_solimp + p * 5 + 1],
                model_f[d.f_pair_solimp + p * 5 + 2],
                model_f[d.f_pair_solimp + p * 5 + 3],
                model_f[d.f_pair_solimp + p * 5 + 4],
                pos_pen,
                dt,
                refsafe,
            );
            let iw_base = max(
                model_f[d.f_body_invw + b1] + model_f[d.f_body_invw + b2],
                1e-12f32,
            );
            let nfacets = if dim <= 1u32 { 1usize } else { 4usize };
            let mu1 = max(model_f[d.f_pair_fric + p * 2] * friction_scale, 1e-5f32);
            let mu2 = max(model_f[d.f_pair_fric + p * 2 + 1] * friction_scale, 1e-5f32);

            if d.has_elliptic_cone && dim > 1u32 {
                if nec < d.max_ec {
                    let r0 = max(iw_base * (1.0f32 - kbi.z) / kbi.z, 1e-12f32);
                    let ec_j_base = base + d.w_ec_j + nec * 3 * d.nv;
                    let mut ax_i = 0usize;
                    while ax_i < 3 {
                        let mut axis = ct2;
                        if ax_i == 0 {
                            axis = cn;
                        } else if ax_i == 1 {
                            axis = ct1;
                        }
                        let j_at = ec_j_base + ax_i * d.nv;
                        let mut k = 0usize;
                        while k < d.nv {
                            work[j_at + k] = 0.0f32;
                            k += 1;
                        }
                        let f_tau = cpos.cross(axis);
                        let mut cur = 0usize;
                        cur = b2;
                        while cur > 0 {
                            let jt = model_u[d.u_jtype + cur];
                            let da = model_u[d.u_dadr + cur] as usize;
                            let width = joint_dof_width(jt, d.has_ball);
                            let mut k = 0usize;
                            while k < width {
                                let cd = base + d.w_cdof + (da + k) * 6;
                                let val = work[cd] * f_tau.x
                                    + work[cd + 1] * f_tau.y
                                    + work[cd + 2] * f_tau.z
                                    + work[cd + 3] * axis.x
                                    + work[cd + 4] * axis.y
                                    + work[cd + 5] * axis.z;
                                work[j_at + da + k] = work[j_at + da + k] + val;
                                k += 1;
                            }
                            cur = model_u[d.u_parent + cur] as usize;
                        }
                        let mut cur = 0usize;
                        cur = b1;
                        while cur > 0 {
                            let jt = model_u[d.u_jtype + cur];
                            let da = model_u[d.u_dadr + cur] as usize;
                            let width = joint_dof_width(jt, d.has_ball);
                            let mut k = 0usize;
                            while k < width {
                                let cd = base + d.w_cdof + (da + k) * 6;
                                let val = work[cd] * f_tau.x
                                    + work[cd + 1] * f_tau.y
                                    + work[cd + 2] * f_tau.z
                                    + work[cd + 3] * axis.x
                                    + work[cd + 4] * axis.y
                                    + work[cd + 5] * axis.z;
                                work[j_at + da + k] = work[j_at + da + k] - val;
                                k += 1;
                            }
                            cur = model_u[d.u_parent + cur] as usize;
                        }
                        let mut vel = 0.0f32;
                        let mut k = 0usize;
                        while k < d.nv {
                            vel += work[j_at + k] * qvel[v_off + k];
                            k += 1;
                        }
                        let aref_v = if ax_i == 0 {
                            -kbi.y * vel - kbi.x * kbi.z * pos_pen
                        } else {
                            -kbi.y * vel
                        };
                        work[base + d.w_ec_meta + nec * 6 + ax_i] = aref_v;
                        ax_i += 1;
                    }
                    work[base + d.w_ec_meta + nec * 6 + 3] = 1.0f32 / r0;
                    work[base + d.w_ec_meta + nec * 6 + 4] = mu1;
                    work[base + d.w_ec_meta + nec * 6 + 5] = mu2;
                    nec += 1;
                }
            } else {
                let mut fi = 0usize;
                while fi < nfacets {
                    if nrow < d.max_rows {
                        let mut axis = cn;
                        let mut mu_f = 0.0f32;
                        let mut iw = iw_base;
                        if dim > 1u32 {
                            if fi == 0 {
                                axis = cn.add(ct1.scale(mu1));
                                mu_f = mu1;
                            } else if fi == 1 {
                                axis = cn.sub(ct1.scale(mu1));
                                mu_f = -mu1;
                            } else if fi == 2 {
                                axis = cn.add(ct2.scale(mu2));
                                mu_f = mu2;
                            } else {
                                axis = cn.sub(ct2.scale(mu2));
                                mu_f = -mu2;
                            }
                            let mu_abs = f32::abs(mu_f);
                            iw = iw_base * (1.0f32 + mu_abs * mu_abs) * 2.0f32 * mu_abs * mu_abs
                                / impratio;
                        }
                        let r_val = max(iw * (1.0f32 - kbi.z) / kbi.z, 1e-12f32);
                        let j_at = base + d.w_row_j + nrow * d.nv;
                        let mut k = 0usize;
                        while k < d.nv {
                            work[j_at + k] = 0.0f32;
                            k += 1;
                        }
                        // Accumulate body2 (+1) and body1 (-1) into row Jacobian using O=0 cdof.
                        let f_tau = cpos.cross(axis);
                        let mut cur = 0usize;
                        cur = b2;
                        while cur > 0 {
                            let jt = model_u[d.u_jtype + cur];
                            let da = model_u[d.u_dadr + cur] as usize;
                            let width = joint_dof_width(jt, d.has_ball);
                            let mut k = 0usize;
                            while k < width {
                                let cd = base + d.w_cdof + (da + k) * 6;
                                let val = work[cd] * f_tau.x
                                    + work[cd + 1] * f_tau.y
                                    + work[cd + 2] * f_tau.z
                                    + work[cd + 3] * axis.x
                                    + work[cd + 4] * axis.y
                                    + work[cd + 5] * axis.z;
                                work[j_at + da + k] = work[j_at + da + k] + (val);
                                k += 1;
                            }
                            cur = model_u[d.u_parent + cur] as usize;
                        }
                        let mut cur = 0usize;
                        cur = b1;
                        while cur > 0 {
                            let jt = model_u[d.u_jtype + cur];
                            let da = model_u[d.u_dadr + cur] as usize;
                            let width = joint_dof_width(jt, d.has_ball);
                            let mut k = 0usize;
                            while k < width {
                                let cd = base + d.w_cdof + (da + k) * 6;
                                let val = work[cd] * f_tau.x
                                    + work[cd + 1] * f_tau.y
                                    + work[cd + 2] * f_tau.z
                                    + work[cd + 3] * axis.x
                                    + work[cd + 4] * axis.y
                                    + work[cd + 5] * axis.z;
                                work[j_at + da + k] = work[j_at + da + k] - (val);
                                k += 1;
                            }
                            cur = model_u[d.u_parent + cur] as usize;
                        }

                        let mut vel = 0.0f32;
                        let mut k = 0usize;
                        while k < d.nv {
                            vel += work[j_at + k] * qvel[v_off + k];
                            k += 1;
                        }
                        work[base + d.w_row_aref + nrow] = -kbi.y * vel - kbi.x * kbi.z * pos_pen;
                        work[base + d.w_row_d + nrow] = 1.0f32 / r_val;
                        work[base + d.w_row_bilat + nrow] = 0.0f32;
                        let m_at = base + d.w_row_meta + nrow * 6;
                        work[m_at] = ci as f32;
                        work[m_at + 1] = fi as f32;
                        work[m_at + 2] = kbi.x;
                        work[m_at + 3] = kbi.y;
                        work[m_at + 4] = kbi.z;
                        work[m_at + 5] = pos_pen;
                        nrow += 1;
                    }
                    fi += 1;
                }
            }
        }
        ci += 1;
    }

    mat[mat_base + d.m_aux] = nrow as f32;
    mat[mat_base + d.m_aux + 1] = nec as f32;
}

/// Forward physics substep kernel (1 thread per world).
#[cube]
#[allow(clippy::too_many_arguments)]
fn run_forest_substep(
    model_u: &[u32],
    model_f: &[f32],
    qpos_in: &[f32],
    qvel_in: &[f32],
    warm_in: &[f32],
    ctrl: &[f32],
    friction: &[f32],
    com: &[f32],
    work: &mut [f32],
    mat: &mut [f32],
    mat_base: usize,
    qpos_out: &mut [f32],
    qvel_out: &mut [f32],
    warm_out: &mut [f32],
    tape_buf: &mut [f32],
    w: usize,
    lane: usize,
    substep: u32,
    record: u32,
    #[comptime] d: ForestDims,
) {
    let base = w * d.work_stride;
    let q_off = w * d.nq;
    let v_off = w * d.nv;
    let u_off = w * d.nu;
    let com_off = w * 3;
    let dt = model_f[d.f_opts + 3];
    let fric_scale = friction[w];

    compute_kin_and_dyn(
        model_u, model_f, qpos_in, q_off, qvel_in, v_off, com, com_off, work, base, mat, mat_base,
        lane, d,
    );

    // 32-lane parallel actuator + passive forces -> rhs = qfrc_act + qfrc_passive - bias.
    let passive_disabled = (d.disableflags & (1u32 << 5u32)) != 0u32;
    let act_disabled = (d.disableflags & (1u32 << 10u32)) != 0u32;
    let clampctrl_disabled = (d.disableflags & (1u32 << 7u32)) != 0u32;
    let mut i = lane;
    while i < d.nv {
        let mut f_tot = -work[base + d.w_bias + i];
        if !passive_disabled {
            f_tot -= model_f[d.f_damping + i] * qvel_in[v_off + i];
        }
        let act_id = model_u[d.u_act_idx + i];
        if !act_disabled && act_id != NONE_U32 {
            let flags = model_u[d.u_act_flags + i];
            let qa = model_u[d.u_act_qadr + i] as usize;
            let mut u = ctrl[u_off + (act_id as usize)];
            if (flags & 1u32) != 0u32 && !clampctrl_disabled {
                u = min(
                    max(u, model_f[d.f_act_ctrlr + i * 2]),
                    model_f[d.f_act_ctrlr + i * 2 + 1],
                );
            }
            let gear = model_f[d.f_act_gear + i];
            let gain = model_f[d.f_act_kp + i];
            let mut force = gain * u;
            if (flags & 8u32) != 0u32 {
                force -= model_f[d.f_act_kq + i] * (gear * qpos_in[q_off + qa]);
                force -= model_f[d.f_act_kv + i] * (gear * qvel_in[v_off + i]);
            }
            if (flags & 2u32) != 0u32 {
                force = min(
                    max(force, model_f[d.f_act_afrc + i * 2]),
                    model_f[d.f_act_afrc + i * 2 + 1],
                );
            }
            let mut tau = gear * force;
            if (flags & 4u32) != 0u32 {
                tau = min(
                    max(tau, model_f[d.f_act_frclim + i * 2]),
                    model_f[d.f_act_frclim + i * 2 + 1],
                );
            }
            f_tot += tau;
        }
        mat[mat_base + d.m_rhs + i] = f_tot;
        i += 32;
    }
    sync_cube();

    // Passive tendon spring-damper forces and extra (tendon/muscle) actuators (comptime-gated).
    if (d.has_tendon || d.has_muscle) && lane == 0 {
        if d.has_tendon && !passive_disabled {
            let mut ti = 0usize;
            while ti < d.ntendon {
                let prm = d.f_tendon_prm + ti * 13;
                let stiff = model_f[prm];
                let damp = model_f[prm + 1];
                let l0 = model_f[prm + 2];
                if stiff != 0.0f32 || damp != 0.0f32 {
                    let tv = eval_tendon_gpu(
                        model_u, model_f, qpos_in, q_off, qvel_in, v_off, work, base, ti, d,
                    );
                    let f_pass = -stiff * (tv.x - l0) - damp * tv.y;
                    let mut k = 0usize;
                    while k < d.nv {
                        mat[mat_base + d.m_rhs + k] =
                            mat[mat_base + d.m_rhs + k] + f_pass * work[base + d.w_t_j + k];
                        k += 1;
                    }
                }
                ti += 1;
            }
        }
        if d.n_extra_act > 0 && !act_disabled {
            let mut xa = 0usize;
            while xa < d.n_extra_act {
                let act_id = model_u[d.u_xact_meta + xa * 6] as usize;
                let trntype = model_u[d.u_xact_meta + xa * 6 + 1];
                let target = model_u[d.u_xact_meta + xa * 6 + 2];
                let gtype = model_u[d.u_xact_meta + xa * 6 + 3];
                let btype = model_u[d.u_xact_meta + xa * 6 + 4];
                let aflags = model_u[d.u_xact_meta + xa * 6 + 5];
                let p_at = d.f_xact_prm + xa * 25;
                let gear = model_f[p_at];
                let mut u = ctrl[u_off + act_id];
                if (aflags & 1u32) != 0u32 && !clampctrl_disabled {
                    u = min(max(u, model_f[p_at + 1]), model_f[p_at + 2]);
                }
                if gtype == 2u32 {
                    u = min(max(u, 0.0f32), 1.0f32);
                }
                let lr0 = model_f[p_at + 5];
                let lr1 = model_f[p_at + 6];
                let gp_at = p_at + 7;
                let bp_at = p_at + 16;

                let mut length = 0.0f32;
                let mut velocity = 0.0f32;
                let mut valid = false;
                if trntype == 3u32 && target != NONE_U32 && d.has_tendon {
                    let tv = eval_tendon_gpu(
                        model_u,
                        model_f,
                        qpos_in,
                        q_off,
                        qvel_in,
                        v_off,
                        work,
                        base,
                        target as usize,
                        d,
                    );
                    length = gear * tv.x;
                    velocity = gear * tv.y;
                    valid = true;
                } else if trntype == 0u32 && target != NONE_U32 {
                    let qa = (target >> 16u32) as usize;
                    let da = (target & 0xffffu32) as usize;
                    length = gear * qpos_in[q_off + qa];
                    velocity = gear * qvel_in[v_off + da];
                    valid = true;
                }
                if valid {
                    let mut gain = model_f[gp_at];
                    if gtype == 1u32 {
                        gain = model_f[gp_at]
                            + model_f[gp_at + 1] * length
                            + model_f[gp_at + 2] * velocity;
                    } else if gtype == 2u32 {
                        gain = eval_muscle_gain_gpu(model_f, gp_at, lr0, lr1, length, velocity);
                    }
                    let mut bias = 0.0f32;
                    if btype == 1u32 {
                        bias = model_f[bp_at]
                            + model_f[bp_at + 1] * length
                            + model_f[bp_at + 2] * velocity;
                    } else if btype == 2u32 {
                        bias = eval_muscle_bias_gpu(model_f, bp_at, lr0, lr1, length);
                    }
                    let mut force = gain * u + bias;
                    if (aflags & 2u32) != 0u32 {
                        force = min(max(force, model_f[p_at + 3]), model_f[p_at + 4]);
                    }
                    let tau = gear * force;
                    if trntype == 3u32 && d.has_tendon {
                        let mut k = 0usize;
                        while k < d.nv {
                            mat[mat_base + d.m_rhs + k] =
                                mat[mat_base + d.m_rhs + k] + tau * work[base + d.w_t_j + k];
                            k += 1;
                        }
                    } else {
                        let da = (target & 0xffffu32) as usize;
                        mat[mat_base + d.m_rhs + da] = mat[mat_base + d.m_rhs + da] + tau;
                    }
                }
                xa += 1;
            }
        }
    }
    if d.has_tendon || d.has_muscle {
        sync_cube();
    }

    // Smooth unconstrained acceleration qacc_smooth = M^{-1} rhs via tree-sparse Cholesky.
    sparse_chol_solve_32(
        model_u,
        mat,
        mat_base + d.m_sp_chol,
        mat_base + d.m_rhs,
        mat_base + d.m_qacc_sm,
        lane,
        d,
    );

    // Contact detection + constraint rows (lane 0 builds compact row list, broadcasts nrow & nec).
    if lane == 0 {
        detect_and_build_constraints(
            model_u, model_f, qpos_in, q_off, qvel_in, v_off, fric_scale, work, base, mat,
            mat_base, d,
        );
    }
    sync_cube();
    let nrow = mat[mat_base + d.m_aux] as usize;
    let mut nec = 0usize;
    if d.has_elliptic_cone {
        nec = mat[mat_base + d.m_aux + 1] as usize;
    }
    let impratio = model_f[d.f_opts + 4];

    // Initialize qacc from warm start if lower primal cost than qacc_smooth.
    let mut i = lane;
    while i < d.nv {
        mat[mat_base + d.m_qacc + i] = mat[mat_base + d.m_qacc_sm + i];
        i += 32;
    }
    sync_cube();
    if nrow > 0 || nec > 0 {
        let mut cost_sm_p = 0.0f32;
        let mut cost_warm_p = 0.0f32;
        let mut r = lane;
        while r < nrow {
            let j_at = base + d.w_row_j + r * d.nv;
            let aref = work[base + d.w_row_aref + r];
            let dw = work[base + d.w_row_d + r];
            let bilat = work[base + d.w_row_bilat + r] > 0.5f32;
            let mut ja_sm = -aref;
            let mut ja_w = -aref;
            let mut k = 0usize;
            while k < d.nv {
                let jk = work[j_at + k];
                ja_sm += jk * mat[mat_base + d.m_qacc_sm + k];
                ja_w += jk * warm_in[v_off + k];
                k += 1;
            }
            if bilat || ja_sm < 0.0f32 {
                cost_sm_p += 0.5f32 * dw * ja_sm * ja_sm;
            }
            if bilat || ja_w < 0.0f32 {
                cost_warm_p += 0.5f32 * dw * ja_w * ja_w;
            }
            r += 32;
        }
        if d.has_elliptic_cone {
            let mut e = lane;
            while e < nec {
                let j0 = base + d.w_ec_j + e * 3 * d.nv;
                let j1 = j0 + d.nv;
                let j2 = j1 + d.nv;
                let m_at = base + d.w_ec_meta + e * 6;
                let mut rs0 = -work[m_at];
                let mut rs1 = -work[m_at + 1];
                let mut rs2 = -work[m_at + 2];
                let mut rw0 = rs0;
                let mut rw1 = rs1;
                let mut rw2 = rs2;
                let mut k = 0usize;
                while k < d.nv {
                    let as_k = mat[mat_base + d.m_qacc_sm + k];
                    let aw_k = warm_in[v_off + k];
                    rs0 += work[j0 + k] * as_k;
                    rs1 += work[j1 + k] * as_k;
                    rs2 += work[j2 + k] * as_k;
                    rw0 += work[j0 + k] * aw_k;
                    rw1 += work[j1 + k] * aw_k;
                    rw2 += work[j2 + k] * aw_k;
                    k += 1;
                }
                let d0 = work[m_at + 3];
                let mu1 = work[m_at + 4];
                let mu2 = work[m_at + 5];
                cost_sm_p += eval_elliptic_gpu(rs0, rs1, rs2, d0, mu1, mu2, impratio).cost;
                cost_warm_p += eval_elliptic_gpu(rw0, rw1, rw2, d0, mu1, mu2, impratio).cost;
                e += 32;
            }
        }
        let cost_sm = plane_sum(cost_sm_p);
        let mut cost_warm = plane_sum(cost_warm_p);

        // Add 0.5 * (warm - qacc_sm)^T M (warm - qacc_sm) via tree-sparse matvec.
        let mut i = lane;
        while i < d.nv {
            mat[mat_base + d.m_dir + i] = warm_in[v_off + i] - mat[mat_base + d.m_qacc_sm + i];
            i += 32;
        }
        sync_cube();
        sparse_matvec_32(
            model_u,
            mat,
            mat_base + d.m_sp_mass,
            mat_base + d.m_dir,
            mat_base + d.m_grad,
            lane,
            d,
        );
        let mut quad_p = 0.0f32;
        let mut i = lane;
        while i < d.nv {
            quad_p += 0.5f32 * mat[mat_base + d.m_dir + i] * mat[mat_base + d.m_grad + i];
            i += 32;
        }
        cost_warm += plane_sum(quad_p);
        if cost_warm < cost_sm {
            let mut i = lane;
            while i < d.nv {
                mat[mat_base + d.m_qacc + i] = warm_in[v_off + i];
                i += 32;
            }
            sync_cube();
        }

        // 32-lane cooperative primal Newton iterations in Shared<[f32]>.
        let mut iter = 0usize;
        while iter < d.iterations {
            scatter_sparse_to_hess_32(
                model_u,
                mat,
                mat_base + d.m_sp_mass,
                mat_base + d.m_hess,
                lane,
                d,
            );
            let mut i = lane;
            while i < d.nv {
                mat[mat_base + d.m_dir + i] =
                    mat[mat_base + d.m_qacc + i] - mat[mat_base + d.m_qacc_sm + i];
                i += 32;
            }
            sync_cube();
            sparse_matvec_32(
                model_u,
                mat,
                mat_base + d.m_sp_mass,
                mat_base + d.m_dir,
                mat_base + d.m_grad,
                lane,
                d,
            );

            // Accumulate active scalar rows (unilateral & bilateral) into grad & lower triangle of H.
            let mut r = 0usize;
            while r < nrow {
                let j_at = base + d.w_row_j + r * d.nv;
                let mut dot_p = 0.0f32;
                let mut k = lane;
                while k < d.nv {
                    dot_p += work[j_at + k] * mat[mat_base + d.m_qacc + k];
                    k += 32;
                }
                let res = plane_sum(dot_p) - work[base + d.w_row_aref + r];
                let bilat = work[base + d.w_row_bilat + r] > 0.5f32;
                if bilat || res < 0.0f32 {
                    let dw = work[base + d.w_row_d + r];
                    let wr = dw * res;
                    let mut i = lane;
                    while i < d.nv {
                        let ji = work[j_at + i];
                        if ji != 0.0f32 {
                            mat[mat_base + d.m_grad + i] = mat[mat_base + d.m_grad + i] + wr * ji;
                            let wji = dw * ji;
                            let mut j = 0usize;
                            while j <= i {
                                let jj = work[j_at + j];
                                if jj != 0.0f32 {
                                    mat[mat_base + d.m_hess + i * d.nv + j] =
                                        mat[mat_base + d.m_hess + i * d.nv + j] + wji * jj;
                                }
                                j += 1;
                            }
                        }
                        i += 32;
                    }
                }
                r += 1;
            }
            // Accumulate active elliptic friction cones into grad & lower triangle of H.
            if d.has_elliptic_cone {
                let mut e = 0usize;
                while e < nec {
                    let j0 = base + d.w_ec_j + e * 3 * d.nv;
                    let j1 = j0 + d.nv;
                    let j2 = j1 + d.nv;
                    let mut p0 = 0.0f32;
                    let mut p1 = 0.0f32;
                    let mut p2 = 0.0f32;
                    let mut k = lane;
                    while k < d.nv {
                        let ak = mat[mat_base + d.m_qacc + k];
                        p0 += work[j0 + k] * ak;
                        p1 += work[j1 + k] * ak;
                        p2 += work[j2 + k] * ak;
                        k += 32;
                    }
                    let m_at = base + d.w_ec_meta + e * 6;
                    let r0 = plane_sum(p0) - work[m_at];
                    let r1 = plane_sum(p1) - work[m_at + 1];
                    let r2 = plane_sum(p2) - work[m_at + 2];
                    let ev = eval_elliptic_gpu(
                        r0,
                        r1,
                        r2,
                        work[m_at + 3],
                        work[m_at + 4],
                        work[m_at + 5],
                        impratio,
                    );
                    if ev.h00 != 0.0f32 || ev.h11 != 0.0f32 || ev.h22 != 0.0f32 {
                        let mut i = lane;
                        while i < d.nv {
                            let ji0 = work[j0 + i];
                            let ji1 = work[j1 + i];
                            let ji2 = work[j2 + i];
                            if ji0 != 0.0f32 || ji1 != 0.0f32 || ji2 != 0.0f32 {
                                mat[mat_base + d.m_grad + i] = mat[mat_base + d.m_grad + i]
                                    - (ji0 * ev.f0 + ji1 * ev.f1 + ji2 * ev.f2);
                                let h0 = ev.h00 * ji0 + ev.h01 * ji1 + ev.h02 * ji2;
                                let h1 = ev.h01 * ji0 + ev.h11 * ji1 + ev.h12 * ji2;
                                let h2 = ev.h02 * ji0 + ev.h12 * ji1 + ev.h22 * ji2;
                                let mut j = 0usize;
                                while j <= i {
                                    let v =
                                        h0 * work[j0 + j] + h1 * work[j1 + j] + h2 * work[j2 + j];
                                    if v != 0.0f32 {
                                        mat[mat_base + d.m_hess + i * d.nv + j] =
                                            mat[mat_base + d.m_hess + i * d.nv + j] + v;
                                    }
                                    j += 1;
                                }
                            }
                            i += 32;
                        }
                    }
                    e += 1;
                }
            }
            sync_cube();

            let mut g_sq_p = 0.0f32;
            let mut i = lane;
            while i < d.nv {
                let gi = mat[mat_base + d.m_grad + i];
                g_sq_p += gi * gi;
                mat[mat_base + d.m_grad + i] = -gi;
                i += 32;
            }
            let g_sq = plane_sum(g_sq_p);
            sync_cube();
            if g_sq < 1e-12f32 {
                break;
            }

            chol_factor_32(mat, mat_base + d.m_hess, mat_base + d.m_aux, lane, d.nv);
            chol_solve_32(
                mat,
                mat_base + d.m_hess,
                mat_base + d.m_grad,
                mat_base + d.m_dir,
                lane,
                d.nv,
            );

            // 32-lane parallel 1D line search along qacc + alpha * dir.
            sparse_matvec_32(
                model_u,
                mat,
                mat_base + d.m_sp_mass,
                mat_base + d.m_dir,
                mat_base + d.m_rhs,
                lane,
                d,
            );
            let mut g0_p = 0.0f32;
            let mut h0_p = 0.0f32;
            let mut i = lane;
            while i < d.nv {
                let md = mat[mat_base + d.m_rhs + i];
                g0_p += md * (mat[mat_base + d.m_qacc + i] - mat[mat_base + d.m_qacc_sm + i]);
                h0_p += mat[mat_base + d.m_dir + i] * md;
                i += 32;
            }
            let g0 = plane_sum(g0_p);
            let h0 = plane_sum(h0_p);

            let mut r = lane;
            while r < nrow {
                let j_at = base + d.w_row_j + r * d.nv;
                let mut jb = -work[base + d.w_row_aref + r];
                let mut jd = 0.0f32;
                let mut k = 0usize;
                while k < d.nv {
                    let jk = work[j_at + k];
                    jb += jk * mat[mat_base + d.m_qacc + k];
                    jd += jk * mat[mat_base + d.m_dir + k];
                    k += 1;
                }
                work[base + d.w_row_aux + r * 2] = jb;
                work[base + d.w_row_aux + r * 2 + 1] = jd;
                r += 32;
            }
            if d.has_elliptic_cone {
                let mut e = lane;
                while e < nec {
                    let j0 = base + d.w_ec_j + e * 3 * d.nv;
                    let j1 = j0 + d.nv;
                    let j2 = j1 + d.nv;
                    let m_at = base + d.w_ec_meta + e * 6;
                    let mut rb0 = -work[m_at];
                    let mut rb1 = -work[m_at + 1];
                    let mut rb2 = -work[m_at + 2];
                    let mut dr0 = 0.0f32;
                    let mut dr1 = 0.0f32;
                    let mut dr2 = 0.0f32;
                    let mut k = 0usize;
                    while k < d.nv {
                        let ak = mat[mat_base + d.m_qacc + k];
                        let dk = mat[mat_base + d.m_dir + k];
                        let w0 = work[j0 + k];
                        let w1 = work[j1 + k];
                        let w2 = work[j2 + k];
                        rb0 += w0 * ak;
                        rb1 += w1 * ak;
                        rb2 += w2 * ak;
                        dr0 += w0 * dk;
                        dr1 += w1 * dk;
                        dr2 += w2 * dk;
                        k += 1;
                    }
                    let ax_at = base + d.w_ec_aux + e * 6;
                    work[ax_at] = rb0;
                    work[ax_at + 1] = rb1;
                    work[ax_at + 2] = rb2;
                    work[ax_at + 3] = dr0;
                    work[ax_at + 4] = dr1;
                    work[ax_at + 5] = dr2;
                    e += 32;
                }
            }
            sync_cube();

            let mut alpha = 1.0f32;
            let mut ls = 0usize;
            while ls < d.ls_iterations {
                let mut d1_p = 0.0f32;
                let mut d2_p = 0.0f32;
                let mut r = lane;
                while r < nrow {
                    let jb = work[base + d.w_row_aux + r * 2];
                    let jd = work[base + d.w_row_aux + r * 2 + 1];
                    let res = jb + alpha * jd;
                    let bilat = work[base + d.w_row_bilat + r] > 0.5f32;
                    if bilat || res < 0.0f32 {
                        let dw = work[base + d.w_row_d + r];
                        d1_p += dw * res * jd;
                        d2_p += dw * jd * jd;
                    }
                    r += 32;
                }
                if d.has_elliptic_cone {
                    let mut e = lane;
                    while e < nec {
                        let ax_at = base + d.w_ec_aux + e * 6;
                        let m_at = base + d.w_ec_meta + e * 6;
                        let dr0 = work[ax_at + 3];
                        let dr1 = work[ax_at + 4];
                        let dr2 = work[ax_at + 5];
                        let ev = eval_elliptic_gpu(
                            work[ax_at] + alpha * dr0,
                            work[ax_at + 1] + alpha * dr1,
                            work[ax_at + 2] + alpha * dr2,
                            work[m_at + 3],
                            work[m_at + 4],
                            work[m_at + 5],
                            impratio,
                        );
                        d1_p -= ev.f0 * dr0 + ev.f1 * dr1 + ev.f2 * dr2;
                        d2_p += dr0 * (ev.h00 * dr0 + ev.h01 * dr1 + ev.h02 * dr2)
                            + dr1 * (ev.h01 * dr0 + ev.h11 * dr1 + ev.h12 * dr2)
                            + dr2 * (ev.h02 * dr0 + ev.h12 * dr1 + ev.h22 * dr2);
                        e += 32;
                    }
                }
                let d1 = g0 + alpha * h0 + plane_sum(d1_p);
                let d2 = h0 + plane_sum(d2_p);
                if d2 <= 1e-14f32 || f32::abs(d1) < 1e-8f32 {
                    break;
                }
                let step = d1 / d2;
                alpha = min(max(alpha - step, 0.0f32), 2.0f32);
                if f32::abs(step) < 1e-7f32 {
                    break;
                }
                ls += 1;
            }

            let mut step_sq_p = 0.0f32;
            let mut i = lane;
            while i < d.nv {
                let delta = alpha * mat[mat_base + d.m_dir + i];
                mat[mat_base + d.m_qacc + i] = mat[mat_base + d.m_qacc + i] + delta;
                step_sq_p += delta * delta;
                i += 32;
            }
            let step_sq = plane_sum(step_sq_p);
            sync_cube();
            if step_sq < 1e-14f32 {
                break;
            }
            iter += 1;
        }
    }

    // Optional MuJoCo noslip post-processing (`options.noslip_iterations > 0`, elliptic contacts).
    if d.has_noslip && d.has_elliptic_cone && nec > 0 {
        let tol = model_f[d.f_opts + 5];
        // Initialize current tangential forces ft in work[w_ec_aux + e*6 + 0..3] = [fn_cap, f1, f2].
        let mut e = lane;
        while e < nec {
            let j0 = base + d.w_ec_j + e * 3 * d.nv;
            let j1 = j0 + d.nv;
            let j2 = j1 + d.nv;
            let m_at = base + d.w_ec_meta + e * 6;
            let mut r0 = -work[m_at];
            let mut r1 = -work[m_at + 1];
            let mut r2 = -work[m_at + 2];
            let mut vt1 = 0.0f32;
            let mut vt2 = 0.0f32;
            let mut k = 0usize;
            while k < d.nv {
                let ak = mat[mat_base + d.m_qacc + k];
                let vk = qvel_in[v_off + k];
                r0 += work[j0 + k] * ak;
                r1 += work[j1 + k] * ak;
                r2 += work[j2 + k] * ak;
                vt1 += work[j1 + k] * vk;
                vt2 += work[j2 + k] * vk;
                k += 1;
            }
            let ev = eval_elliptic_gpu(
                r0,
                r1,
                r2,
                work[m_at + 3],
                work[m_at + 4],
                work[m_at + 5],
                impratio,
            );
            let ax_at = base + d.w_ec_aux + e * 6;
            work[ax_at] = ev.f0;
            work[ax_at + 1] = ev.f1;
            work[ax_at + 2] = ev.f2;
            work[ax_at + 3] = -vt1 / dt;
            work[ax_at + 4] = -vt2 / dt;
            e += 32;
        }
        sync_cube();
        let mut ns_it = 0usize;
        while ns_it < d.noslip_iterations {
            let mut max_d = 0.0f32;
            let mut e = 0usize;
            while e < nec {
                let ax_at = base + d.w_ec_aux + e * 6;
                let fn_cap = work[ax_at];
                if fn_cap > 1e-10f32 {
                    let j1 = base + d.w_ec_j + e * 3 * d.nv + d.nv;
                    let j2 = j1 + d.nv;
                    // Solve M^{-1} jt1 -> mat[m_grad], M^{-1} jt2 -> mat[m_dir].
                    let mut k = lane;
                    while k < d.nv {
                        mat[mat_base + d.m_rhs + k] = work[j1 + k];
                        k += 32;
                    }
                    sync_cube();
                    sparse_chol_solve_32(
                        model_u,
                        mat,
                        mat_base + d.m_sp_chol,
                        mat_base + d.m_rhs,
                        mat_base + d.m_grad,
                        lane,
                        d,
                    );
                    let mut k = lane;
                    while k < d.nv {
                        mat[mat_base + d.m_rhs + k] = work[j2 + k];
                        k += 32;
                    }
                    sync_cube();
                    sparse_chol_solve_32(
                        model_u,
                        mat,
                        mat_base + d.m_sp_chol,
                        mat_base + d.m_rhs,
                        mat_base + d.m_dir,
                        lane,
                        d,
                    );
                    let mut a11_p = 0.0f32;
                    let mut a12_p = 0.0f32;
                    let mut a22_p = 0.0f32;
                    let mut ja1_p = 0.0f32;
                    let mut ja2_p = 0.0f32;
                    let mut k = lane;
                    while k < d.nv {
                        let w1 = work[j1 + k];
                        let w2 = work[j2 + k];
                        let m1 = mat[mat_base + d.m_grad + k];
                        let m2 = mat[mat_base + d.m_dir + k];
                        let ak = mat[mat_base + d.m_qacc + k];
                        a11_p += w1 * m1;
                        a12_p += w1 * m2;
                        a22_p += w2 * m2;
                        ja1_p += w1 * ak;
                        ja2_p += w2 * ak;
                        k += 32;
                    }
                    let a11 = plane_sum(a11_p);
                    let a12 = plane_sum(a12_p);
                    let a22 = plane_sum(a22_p);
                    let f1_old = work[ax_at + 1];
                    let f2_old = work[ax_at + 2];
                    let r1 = plane_sum(ja1_p) - work[ax_at + 3] - (a11 * f1_old + a12 * f2_old);
                    let r2 = plane_sum(ja2_p) - work[ax_at + 4] - (a12 * f1_old + a22 * f2_old);
                    let det = a11 * a22 - a12 * a12;
                    let mut f1 = 0.0f32;
                    let mut f2 = 0.0f32;
                    if det > 1e-12f32 {
                        f1 = (-a22 * r1 + a12 * r2) / det;
                        f2 = (a12 * r1 - a11 * r2) / det;
                    }
                    let m_at = base + d.w_ec_meta + e * 6;
                    let mu1 = work[m_at + 4];
                    let mu2 = work[m_at + 5];
                    let s1 = f1 / mu1;
                    let s2 = f2 / mu2;
                    let nrm = (s1 * s1 + s2 * s2).sqrt();
                    if nrm > fn_cap {
                        let sc = fn_cap / nrm;
                        f1 *= sc;
                        f2 *= sc;
                    }
                    let df1 = f1 - f1_old;
                    let df2 = f2 - f2_old;
                    max_d = max(max_d, max(f32::abs(df1), f32::abs(df2)));
                    if lane == 0 {
                        work[ax_at + 1] = f1;
                        work[ax_at + 2] = f2;
                    }
                    let mut k = lane;
                    while k < d.nv {
                        mat[mat_base + d.m_qacc + k] = mat[mat_base + d.m_qacc + k]
                            + mat[mat_base + d.m_grad + k] * df1
                            + mat[mat_base + d.m_dir + k] * df2;
                        k += 32;
                    }
                    sync_cube();
                }
                e += 1;
            }
            if max_d < tol {
                break;
            }
            ns_it += 1;
        }
    }

    // Save qacc_con into warm_out and mat[m_qacc_con].
    let mut i = lane;
    while i < d.nv {
        let ac = mat[mat_base + d.m_qacc + i];
        warm_out[v_off + i] = ac;
        mat[mat_base + d.m_qacc_con + i] = ac;
        i += 32;
    }
    sync_cube();

    // Stage 2: implicitfast / eulerdamp post-solve M_eff * qacc_int = M * qacc_con
    // via tree-sparse Cholesky (M_eff adds only diagonal entries -> exact same sparsity!).
    let eulerdamp_disabled = (d.disableflags & (1u32 << 16u32)) != 0u32;
    let implicit_damp = (d.integrator == 3u32) || (d.integrator == 0u32 && !eulerdamp_disabled);
    if implicit_damp {
        sparse_matvec_32(
            model_u,
            mat,
            mat_base + d.m_sp_mass,
            mat_base + d.m_qacc_con,
            mat_base + d.m_rhs,
            lane,
            d,
        );
        // Add implicit damping to diagonal entries of M_sp in-place before sparse Cholesky.
        let mut i = lane;
        while i < d.nv {
            let diag_idx = (model_u[d.u_sp_row_ptr + i + 1] as usize) - 1;
            let mut extra = 0.0f32;
            if !passive_disabled {
                extra += dt * model_f[d.f_damping + i];
            }
            if d.integrator == 3u32 {
                let act_id = model_u[d.u_act_idx + i];
                if act_id != NONE_U32 && (model_u[d.u_act_flags + i] & 8u32) != 0u32 {
                    let kv = model_f[d.f_act_kv + i];
                    let g = model_f[d.f_act_gear + i];
                    if kv > 0.0f32 {
                        extra += dt * kv * g * g;
                    }
                }
            }
            mat[mat_base + d.m_sp_mass + diag_idx] = mat[mat_base + d.m_sp_mass + diag_idx] + extra;
            i += 32;
        }
        sync_cube();
        // Add tree-sparse implicit tendon damping (matches MuJoCo `implicitfast` to 12 digits).
        if d.has_tendon && !passive_disabled && lane == 0 {
            let mut ti = 0usize;
            while ti < d.ntendon {
                let damp = model_f[d.f_tendon_prm + ti * 13 + 1];
                if damp > 0.0f32 {
                    let _tv = eval_tendon_gpu(
                        model_u, model_f, qpos_in, q_off, qvel_in, v_off, work, base, ti, d,
                    );
                    let mut ri = 0usize;
                    while ri < d.nv {
                        let ji = work[base + d.w_t_j + ri];
                        if ji != 0.0f32 {
                            let rs = model_u[d.u_sp_row_ptr + ri] as usize;
                            let re = model_u[d.u_sp_row_ptr + ri + 1] as usize;
                            let mut p = rs;
                            while p < re {
                                let cj = model_u[d.u_sp_col_ind + p] as usize;
                                mat[mat_base + d.m_sp_mass + p] = mat[mat_base + d.m_sp_mass + p]
                                    + dt * damp * ji * work[base + d.w_t_j + cj];
                                p += 1;
                            }
                        }
                        ri += 1;
                    }
                }
                ti += 1;
            }
        }
        if d.has_tendon && !passive_disabled {
            sync_cube();
        }
        sparse_chol_factor_32(
            model_u,
            mat,
            mat_base + d.m_sp_mass,
            mat_base + d.m_sp_chol,
            lane,
            d,
        );
        sparse_chol_solve_32(
            model_u,
            mat,
            mat_base + d.m_sp_chol,
            mat_base + d.m_rhs,
            mat_base + d.m_qacc,
            lane,
            d,
        );
    }

    // 32-lane parallel semi-implicit Euler velocity and position integration.
    let mut i = lane;
    while i < d.nv {
        qvel_out[v_off + i] = qvel_in[v_off + i] + dt * mat[mat_base + d.m_qacc + i];
        i += 32;
    }
    sync_cube();
    let mut b = 1usize + lane;
    while b < d.nb {
        let jt = model_u[d.u_jtype + b];
        let qa = model_u[d.u_qadr + b] as usize;
        let da = model_u[d.u_dadr + b] as usize;
        if jt == JTYPE_FREE {
            let mut k = 0usize;
            while k < 3 {
                qpos_out[q_off + qa + k] = qpos_in[q_off + qa + k] + dt * qvel_out[v_off + da + k];
                k += 1;
            }
            let q = Quat::load(qpos_in, q_off + qa + 3).normalized();
            let wv = Vec3::load_mut(qvel_out, v_off + da + 3);
            let w_norm = wv.dot(wv).sqrt();
            let angle = w_norm * dt;
            let mut dq = Quat::from_vector(1.0f32, wv.scale(0.5f32 * dt)).normalized();
            if angle > 1e-7f32 {
                let half = 0.5f32 * angle;
                dq = Quat::from_vector(half.cos(), wv.scale(half.sin() / w_norm));
            }
            let qn = q.mul(dq).normalized();
            qn.store(qpos_out, q_off + qa + 3);
        } else if d.has_ball && jt == JTYPE_BALL {
            let q = Quat::load(qpos_in, q_off + qa).normalized();
            let wv = Vec3::load_mut(qvel_out, v_off + da);
            let w_norm = wv.dot(wv).sqrt();
            let angle = w_norm * dt;
            let mut dq = Quat::from_vector(1.0f32, wv.scale(0.5f32 * dt)).normalized();
            if angle > 1e-7f32 {
                let half = 0.5f32 * angle;
                dq = Quat::from_vector(half.cos(), wv.scale(half.sin() / w_norm));
            }
            let qn = q.mul(dq).normalized();
            qn.store(qpos_out, q_off + qa);
        } else {
            qpos_out[q_off + qa] = qpos_in[q_off + qa] + dt * qvel_out[v_off + da];
        }
        b += 32;
    }

    // 32-lane parallel tape recording if requested.
    if record != 0u32 {
        let t_at = (w * d.substeps + (substep as usize)) * d.tape_stride;
        let off_v = t_at + d.nq;
        let off_u = off_v + d.nv;
        let off_a = off_u + d.nu;
        let off_ac = off_a + d.nv;
        let off_vo = off_ac + d.nv;
        let mut i = lane;
        while i < d.nq {
            tape_buf[t_at + i] = qpos_in[q_off + i];
            i += 32;
        }
        let mut i = lane;
        while i < d.nv {
            tape_buf[off_v + i] = qvel_in[v_off + i];
            tape_buf[off_a + i] = mat[mat_base + d.m_qacc + i];
            tape_buf[off_ac + i] = mat[mat_base + d.m_qacc_con + i];
            tape_buf[off_vo + i] = qvel_out[v_off + i];
            i += 32;
        }
        let mut i = lane;
        while i < d.nu {
            tape_buf[off_u + i] = ctrl[u_off + i];
            i += 32;
        }
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn k_forest_substep(
    model_u: &[u32],
    model_f: &[f32],
    qpos_in: &[f32],
    qvel_in: &[f32],
    warm_in: &[f32],
    ctrl: &[f32],
    friction: &[f32],
    com: &[f32],
    work: &mut [f32],
    mat_fb: &mut [f32],
    qpos_out: &mut [f32],
    qvel_out: &mut [f32],
    warm_out: &mut [f32],
    tape_buf: &mut [f32],
    nw: u32,
    substep: u32,
    record: u32,
    #[comptime] d: ForestDims,
) {
    let w = CUBE_POS_X as usize;
    let lane = UNIT_POS_X as usize;
    if w >= (nw as usize) {
        terminate!();
    }
    let mut shared_mem = Shared::<[f32]>::new_slice(d.sh_len);
    let shared = shared_mem.as_mut_slice();
    if d.use_shared {
        run_forest_substep(
            model_u, model_f, qpos_in, qvel_in, warm_in, ctrl, friction, com, work, shared, 0usize,
            qpos_out, qvel_out, warm_out, tape_buf, w, lane, substep, record, d,
        );
    } else {
        run_forest_substep(
            model_u,
            model_f,
            qpos_in,
            qvel_in,
            warm_in,
            ctrl,
            friction,
            com,
            work,
            mat_fb,
            w * d.mat_stride,
            qpos_out,
            qvel_out,
            warm_out,
            tape_buf,
            w,
            lane,
            substep,
            record,
            d,
        );
    }
}

/// Analytical reverse-mode RNEA helper accumulating into `(bar_xpos, bar_trq, bar_v)`.
///
/// Differentiates `Σ_d (-lam[d]) * RNEA(q, v_eff, a_eff)[d]` where `use_vel_grav`
/// selects whether `v_eff = qvel_in` and gravity are active (true for `lam1`,
/// false for `lam2` where `M(q)(qacc - qacc_con)` has `v = 0, g = 0`).
#[cube]
#[allow(clippy::too_many_arguments)]
fn accumulate_vjp_rnea(
    model_u: &[u32],
    model_f: &[f32],
    qvel_in: &[f32],
    v_off: usize,
    a_at: usize,
    lam_at: usize,
    work: &mut [f32],
    base: usize,
    bar_v: &mut [f32],
    bv_off: usize,
    use_vel_grav: bool,
    #[comptime] d: ForestDims,
) {
    // 1. Recompute forward RNEA cacc & cfrc for `(v_eff, a_eff)` (using cdof/cinert already in work).
    let grav_disabled = (d.disableflags & (1u32 << 6u32)) != 0u32;
    work[base + d.w_cacc] = 0.0;
    work[base + d.w_cacc + 1] = 0.0;
    work[base + d.w_cacc + 2] = 0.0;
    if use_vel_grav && !grav_disabled {
        work[base + d.w_cacc + 3] = -model_f[d.f_opts];
        work[base + d.w_cacc + 4] = -model_f[d.f_opts + 1];
        work[base + d.w_cacc + 5] = -model_f[d.f_opts + 2];
    } else {
        work[base + d.w_cacc + 3] = 0.0;
        work[base + d.w_cacc + 4] = 0.0;
        work[base + d.w_cacc + 5] = 0.0;
    }

    let mut b = 1usize;
    while b < d.nb {
        let p = model_u[d.u_parent + b] as usize;
        let jt = model_u[d.u_jtype + b];
        let da = model_u[d.u_dadr + b] as usize;
        let width = joint_dof_width(jt, d.has_ball);
        let mut m = 0usize;
        while m < 6 {
            let mut a_val = work[base + d.w_cacc + p * 6 + m];
            let mut k = 0usize;
            while k < width {
                a_val += work[base + d.w_cdof + (da + k) * 6 + m] * work[a_at + da + k];
                if use_vel_grav {
                    a_val += work[base + d.w_cdof_dot + (da + k) * 6 + m] * qvel_in[v_off + da + k];
                }
                k += 1;
            }
            work[base + d.w_cacc + b * 6 + m] = a_val;
            m += 1;
        }

        let ci_at = base + d.w_cinert + b * 36;
        let ca_at = base + d.w_cacc + b * 6;
        let cf_at = base + d.w_cfrc + b * 6;
        let mut r = 0usize;
        while r < 6 {
            let mut s = 0.0f32;
            let mut c = 0usize;
            while c < 6 {
                s += work[ci_at + r * 6 + c] * work[ca_at + c];
                c += 1;
            }
            work[cf_at + r] = s;
            r += 1;
        }
        if use_vel_grav {
            let cv_at = base + d.w_cvel + b * 6;
            let mut pm0 = 0.0f32;
            let mut pm1 = 0.0f32;
            let mut pm2 = 0.0f32;
            let mut pm3 = 0.0f32;
            let mut pm4 = 0.0f32;
            let mut pm5 = 0.0f32;
            let mut c = 0usize;
            while c < 6 {
                let cvc = work[cv_at + c];
                pm0 += work[ci_at + c] * cvc;
                pm1 += work[ci_at + 6 + c] * cvc;
                pm2 += work[ci_at + 12 + c] * cvc;
                pm3 += work[ci_at + 18 + c] * cvc;
                pm4 += work[ci_at + 24 + c] * cvc;
                pm5 += work[ci_at + 30 + c] * cvc;
                c += 1;
            }
            let vw = Vec3::new(work[cv_at], work[cv_at + 1], work[cv_at + 2]);
            let vv = Vec3::new(work[cv_at + 3], work[cv_at + 4], work[cv_at + 5]);
            let p_tau = Vec3::new(pm0, pm1, pm2);
            let p_lin = Vec3::new(pm3, pm4, pm5);
            let xf_tau = vw.cross(p_tau).add(vv.cross(p_lin));
            let xf_lin = vw.cross(p_lin);
            work[cf_at] = work[cf_at] + (xf_tau.x);
            work[cf_at + 1] = work[cf_at + 1] + (xf_tau.y);
            work[cf_at + 2] = work[cf_at + 2] + (xf_tau.z);
            work[cf_at + 3] = work[cf_at + 3] + (xf_lin.x);
            work[cf_at + 4] = work[cf_at + 4] + (xf_lin.y);
            work[cf_at + 5] = work[cf_at + 5] + (xf_lin.z);
        }
        b += 1;
    }

    let mut bi_step = 0usize;
    while bi_step < d.nb - 1 {
        let body = d.nb - 1 - bi_step;
        let p = model_u[d.u_parent + body] as usize;
        if p > 0 {
            let mut m = 0usize;
            while m < 6 {
                work[base + d.w_cfrc + p * 6 + m] =
                    work[base + d.w_cfrc + p * 6 + m] + (work[base + d.w_cfrc + body * 6 + m]);
                m += 1;
            }
        }
        bi_step += 1;
    }

    // 2. Root-to-leaves `bar_cfrc[b] = bar_cfrc[p] - Σ_{d∈b} lam[d] * cdof[d]`,
    //    and `bar_cdof[d] += -lam[d] * cfrc[b]`.
    let mut m = 0usize;
    while m < 6 {
        work[base + d.w_bar_cfrc + m] = 0.0f32;
        work[base + d.w_bar_cacc + m] = 0.0f32;
        work[base + d.w_bar_cvel + m] = 0.0f32;
        m += 1;
    }
    let mut b = 1usize;
    while b < d.nb {
        let p = model_u[d.u_parent + b] as usize;
        let jt = model_u[d.u_jtype + b];
        let da = model_u[d.u_dadr + b] as usize;
        let width = joint_dof_width(jt, d.has_ball);
        let mut m = 0usize;
        while m < 6 {
            let mut bf = work[base + d.w_bar_cfrc + p * 6 + m];
            let mut k = 0usize;
            while k < width {
                let w_tau = -work[lam_at + da + k];
                bf += w_tau * work[base + d.w_cdof + (da + k) * 6 + m];
                work[base + d.w_bar_cdof + (da + k) * 6 + m] = work
                    [base + d.w_bar_cdof + (da + k) * 6 + m]
                    + (w_tau * work[base + d.w_cfrc + b * 6 + m]);
                k += 1;
            }
            work[base + d.w_bar_cfrc + b * 6 + m] = bf;
            work[base + d.w_bar_cvel + b * 6 + m] = 0.0f32;
            m += 1;
        }

        // Spatial inertia adjoint at body `b`.
        let ci_at = base + d.w_cinert + b * 36;
        let bf_at = base + d.w_bar_cfrc + b * 6;
        let ca_at = base + d.w_cacc + b * 6;
        let bca_at = base + d.w_bar_cacc + b * 6;
        let bcv_at = base + d.w_bar_cvel + b * 6;
        let mut r = 0usize;
        while r < 6 {
            let mut s = 0.0f32;
            let mut c = 0usize;
            while c < 6 {
                s += work[ci_at + r * 6 + c] * work[bf_at + c];
                c += 1;
            }
            work[bca_at + r] = s;
            r += 1;
        }

        // Differentiate `bf^T I_b(c, R) cacc[b]` w.r.t. `(xipos[b], ximat[b])`.
        let mass = model_f[d.f_mass + b];
        let xip = Vec3::load_mut(work, base + d.w_xipos + b * 3);
        let xb = Vec3::load_mut(work, base + d.w_xpos + b * 3);
        let r_at = base + d.w_ximat + b * 9;
        let in0 = model_f[d.f_inert + b * 3];
        let in1 = model_f[d.f_inert + b * 3 + 1];
        let in2 = model_f[d.f_inert + b * 3 + 2];

        let uw = Vec3::load_mut(work, bf_at);
        let uv = Vec3::load_mut(work, bf_at + 3);
        let zw = Vec3::load_mut(work, ca_at);
        let zv = Vec3::load_mut(work, ca_at + 3);
        let pu = uv.add(uw.cross(xip));
        let pz = zv.add(zw.cross(xip));
        let mut bar_xip = pz.cross(uw).add(pu.cross(zw)).scale(mass);
        let r0 = mat3_col(work, r_at, 0);
        let r1 = mat3_col(work, r_at, 1);
        let r2 = mat3_col(work, r_at, 2);
        let mut bar_trq_i = r0
            .cross(uw)
            .scale(in0 * zw.dot(r0))
            .add(r0.cross(zw).scale(in0 * uw.dot(r0)))
            .add(r1.cross(uw).scale(in1 * zw.dot(r1)))
            .add(r1.cross(zw).scale(in1 * uw.dot(r1)))
            .add(r2.cross(uw).scale(in2 * zw.dot(r2)))
            .add(r2.cross(zw).scale(in2 * uw.dot(r2)));

        if use_vel_grav {
            let cv_at = base + d.w_cvel + b * 6;
            let vw = Vec3::load_mut(work, cv_at);
            let vv = Vec3::load_mut(work, cv_at + 3);
            // p_mom = I_b * cvel[b]
            let mut pm0 = 0.0f32;
            let mut pm1 = 0.0f32;
            let mut pm2 = 0.0f32;
            let mut pm3 = 0.0f32;
            let mut pm4 = 0.0f32;
            let mut pm5 = 0.0f32;
            let mut c = 0usize;
            while c < 6 {
                let cvc = work[cv_at + c];
                pm0 += work[ci_at + c] * cvc;
                pm1 += work[ci_at + 6 + c] * cvc;
                pm2 += work[ci_at + 12 + c] * cvc;
                pm3 += work[ci_at + 18 + c] * cvc;
                pm4 += work[ci_at + 24 + c] * cvc;
                pm5 += work[ci_at + 30 + c] * cvc;
                c += 1;
            }
            let p_tau = Vec3::new(pm0, pm1, pm2);
            let p_lin = Vec3::new(pm3, pm4, pm5);
            // bar_cvel from cvel x_f p_mom
            let bvw = p_tau.cross(uw).add(p_lin.cross(uv));
            let bvv = p_lin.cross(uw);
            // bar_p_mom = -(cvel x_m bf)
            let bpm_w = uw.cross(vw);
            let bpm_v = uv.cross(vw).add(uw.cross(vv));
            // bar_cvel += I_b * bar_p_mom
            let mut r = 0usize;
            while r < 6 {
                let val = work[ci_at + r * 6] * bpm_w.x
                    + work[ci_at + r * 6 + 1] * bpm_w.y
                    + work[ci_at + r * 6 + 2] * bpm_w.z
                    + work[ci_at + r * 6 + 3] * bpm_v.x
                    + work[ci_at + r * 6 + 4] * bpm_v.y
                    + work[ci_at + r * 6 + 5] * bpm_v.z;
                work[bcv_at + r] = val;
                r += 1;
            }
            work[bcv_at] = work[bcv_at] + (bvw.x);
            work[bcv_at + 1] = work[bcv_at + 1] + (bvw.y);
            work[bcv_at + 2] = work[bcv_at + 2] + (bvw.z);
            work[bcv_at + 3] = work[bcv_at + 3] + (bvv.x);
            work[bcv_at + 4] = work[bcv_at + 4] + (bvv.y);
            work[bcv_at + 5] = work[bcv_at + 5] + (bvv.z);

            // Spatial inertia derivative for `bar_p_mom^T I_b(c, R) cvel[b]`.
            let pu2 = bpm_v.add(bpm_w.cross(xip));
            let pz2 = vv.add(vw.cross(xip));
            bar_xip = bar_xip.add(pz2.cross(bpm_w).add(pu2.cross(vw)).scale(mass));
            bar_trq_i = bar_trq_i
                .add(r0.cross(bpm_w).scale(in0 * vw.dot(r0)))
                .add(r0.cross(vw).scale(in0 * bpm_w.dot(r0)))
                .add(r1.cross(bpm_w).scale(in1 * vw.dot(r1)))
                .add(r1.cross(vw).scale(in1 * bpm_w.dot(r1)))
                .add(r2.cross(bpm_w).scale(in2 * vw.dot(r2)))
                .add(r2.cross(vw).scale(in2 * bpm_w.dot(r2)));
        }

        let old_bx = Vec3::load_mut(work, base + d.w_bar_xpos + b * 3);
        let old_bt = Vec3::load_mut(work, base + d.w_bar_trq + b * 3);
        old_bx.add(bar_xip).store(work, base + d.w_bar_xpos + b * 3);
        old_bt
            .add(xip.sub(xb).cross(bar_xip))
            .add(bar_trq_i)
            .store(work, base + d.w_bar_trq + b * 3);
        b += 1;
    }

    // 3. Leaves-to-root propagation of `bar_cacc` and `bar_cvel`.
    let mut bi_step = 0usize;
    while bi_step < d.nb - 1 {
        let body = d.nb - 1 - bi_step;
        let p = model_u[d.u_parent + body] as usize;
        let jt = model_u[d.u_jtype + body];
        let da = model_u[d.u_dadr + body] as usize;
        let width = joint_dof_width(jt, d.has_ball);
        let bca_at = base + d.w_bar_cacc + body * 6;
        let bcv_at = base + d.w_bar_cvel + body * 6;

        let mut k = 0usize;
        while k < width {
            let dof = da + k;
            let a_val = work[a_at + dof];
            let mut m = 0usize;
            while m < 6 {
                work[base + d.w_bar_cdof + dof * 6 + m] =
                    work[base + d.w_bar_cdof + dof * 6 + m] + (a_val * work[bca_at + m]);
                if use_vel_grav {
                    work[base + d.w_bar_cdof + dof * 6 + m] = work
                        [base + d.w_bar_cdof + dof * 6 + m]
                        + (qvel_in[v_off + dof] * work[bcv_at + m]);
                }
                m += 1;
            }
            if use_vel_grav {
                let mut dv = 0.0f32;
                let mut m = 0usize;
                while m < 6 {
                    dv += work[bca_at + m] * work[base + d.w_cdof_dot + dof * 6 + m]
                        + work[bcv_at + m] * work[base + d.w_cdof + dof * 6 + m];
                    m += 1;
                }
                bar_v[bv_off + dof] = bar_v[bv_off + dof] + (dv);

                // Backprop through cdof_dot[dof] * qvel_in[dof].
                let qd = qvel_in[v_off + dof];
                let bcw = Vec3::load_mut(work, bca_at).scale(qd);
                let bcv = Vec3::load_mut(work, bca_at + 3).scale(qd);
                if jt == JTYPE_FREE {
                    if k >= 3 {
                        let w_d = Vec3::load_mut(work, base + d.w_cdof + dof * 6);
                        let v_lin = Vec3::load(qvel_in, v_off + da);
                        let d_vlin = w_d.cross(bcv);
                        bar_v[bv_off + da] = bar_v[bv_off + da] + (d_vlin.x);
                        bar_v[bv_off + da + 1] = bar_v[bv_off + da + 1] + (d_vlin.y);
                        bar_v[bv_off + da + 2] = bar_v[bv_off + da + 2] + (d_vlin.z);
                        let d_wd = bcv.cross(v_lin);
                        work[base + d.w_bar_cdof + dof * 6] =
                            work[base + d.w_bar_cdof + dof * 6] + (d_wd.x);
                        work[base + d.w_bar_cdof + dof * 6 + 1] =
                            work[base + d.w_bar_cdof + dof * 6 + 1] + (d_wd.y);
                        work[base + d.w_bar_cdof + dof * 6 + 2] =
                            work[base + d.w_bar_cdof + dof * 6 + 2] + (d_wd.z);
                    }
                } else {
                    let wp = Vec3::load_mut(work, base + d.w_cvel + p * 6);
                    let vp = Vec3::load_mut(work, base + d.w_cvel + p * 6 + 3);
                    let w2 = Vec3::load_mut(work, base + d.w_cdof + dof * 6);
                    let v2 = Vec3::load_mut(work, base + d.w_cdof + dof * 6 + 3);
                    let dm1_w = w2.cross(bcw).add(v2.cross(bcv));
                    let dm1_v = w2.cross(bcv);
                    work[base + d.w_bar_cvel + p * 6] =
                        work[base + d.w_bar_cvel + p * 6] + (dm1_w.x);
                    work[base + d.w_bar_cvel + p * 6 + 1] =
                        work[base + d.w_bar_cvel + p * 6 + 1] + (dm1_w.y);
                    work[base + d.w_bar_cvel + p * 6 + 2] =
                        work[base + d.w_bar_cvel + p * 6 + 2] + (dm1_w.z);
                    work[base + d.w_bar_cvel + p * 6 + 3] =
                        work[base + d.w_bar_cvel + p * 6 + 3] + (dm1_v.x);
                    work[base + d.w_bar_cvel + p * 6 + 4] =
                        work[base + d.w_bar_cvel + p * 6 + 4] + (dm1_v.y);
                    work[base + d.w_bar_cvel + p * 6 + 5] =
                        work[base + d.w_bar_cvel + p * 6 + 5] + (dm1_v.z);

                    let dm2_w = bcw.cross(wp).add(bcv.cross(vp));
                    let dm2_v = bcv.cross(wp);
                    work[base + d.w_bar_cdof + dof * 6] =
                        work[base + d.w_bar_cdof + dof * 6] + (dm2_w.x);
                    work[base + d.w_bar_cdof + dof * 6 + 1] =
                        work[base + d.w_bar_cdof + dof * 6 + 1] + (dm2_w.y);
                    work[base + d.w_bar_cdof + dof * 6 + 2] =
                        work[base + d.w_bar_cdof + dof * 6 + 2] + (dm2_w.z);
                    work[base + d.w_bar_cdof + dof * 6 + 3] =
                        work[base + d.w_bar_cdof + dof * 6 + 3] + (dm2_v.x);
                    work[base + d.w_bar_cdof + dof * 6 + 4] =
                        work[base + d.w_bar_cdof + dof * 6 + 4] + (dm2_v.y);
                    work[base + d.w_bar_cdof + dof * 6 + 5] =
                        work[base + d.w_bar_cdof + dof * 6 + 5] + (dm2_v.z);
                }
            }
            k += 1;
        }
        if p > 0 {
            let mut m = 0usize;
            while m < 6 {
                work[base + d.w_bar_cacc + p * 6 + m] =
                    work[base + d.w_bar_cacc + p * 6 + m] + (work[bca_at + m]);
                if use_vel_grav {
                    work[base + d.w_bar_cvel + p * 6 + m] =
                        work[base + d.w_bar_cvel + p * 6 + m] + (work[bcv_at + m]);
                }
                m += 1;
            }
        }
        bi_step += 1;
    }
}

/// Analytical reverse-mode physics substep VJP kernel (1 thread per world).
#[cube]
#[allow(clippy::too_many_arguments)]
fn run_forest_substep_vjp(
    model_u: &[u32],
    model_f: &[f32],
    tape_buf: &[f32],
    friction: &[f32],
    com: &[f32],
    bar_qpos_out: &[f32],
    bar_qvel_out: &[f32],
    work: &mut [f32],
    mat: &mut [f32],
    mat_base: usize,
    bar_qpos_in: &mut [f32],
    bar_qvel_in: &mut [f32],
    bar_ctrl_acc: &mut [f32],
    w: usize,
    lane: usize,
    substep: u32,
    #[comptime] d: ForestDims,
) {
    let base = w * d.work_stride;
    let q_off = w * d.nq;
    let v_off = w * d.nv;
    let u_off = w * d.nu;
    let com_off = w * 3;
    let dt = model_f[d.f_opts + 3];
    let fric_scale = friction[w];

    let t_at = (w * d.substeps + (substep as usize)) * d.tape_stride;
    let t_qpos = t_at;
    let t_qvel = t_qpos + d.nq;
    let t_ctrl = t_qvel + d.nv;
    let t_qacc = t_ctrl + d.nu;
    let t_qacc_con = t_qacc + d.nv;
    let t_qvel_out = t_qacc_con + d.nv;

    // 1. 32-lane parallel reverse semi-implicit Euler integration.
    let mut i = lane;
    while i < d.nq {
        bar_qpos_in[q_off + i] = 0.0f32;
        i += 32;
    }
    let mut i = lane;
    while i < d.nv {
        bar_qvel_in[v_off + i] = bar_qvel_out[v_off + i];
        i += 32;
    }
    sync_cube();

    let mut b = 1usize + lane;
    while b < d.nb {
        let jt = model_u[d.u_jtype + b];
        let qa = model_u[d.u_qadr + b] as usize;
        let da = model_u[d.u_dadr + b] as usize;
        if jt == JTYPE_FREE {
            let mut k = 0usize;
            while k < 3 {
                let bq = bar_qpos_out[q_off + qa + k];
                bar_qpos_in[q_off + qa + k] = bq;
                bar_qvel_in[v_off + da + k] = bar_qvel_in[v_off + da + k] + (dt * bq);
                k += 1;
            }
            let q_raw = Quat::load(tape_buf, t_qpos + qa + 3);
            let q_norm = max(q_raw.dot(q_raw).sqrt(), 1e-12f32);
            let q_in = q_raw.div(q_norm);
            let wv = Vec3::load(tape_buf, t_qvel_out + da + 3);
            let w_norm = wv.dot(wv).sqrt();
            let angle = w_norm * dt;
            let mut dq = Quat::from_vector(1.0f32, wv.scale(0.5f32 * dt));
            if angle > 1e-6f32 {
                let half = 0.5f32 * angle;
                dq = Quat::from_vector(half.cos(), wv.scale(half.sin() / w_norm));
            }
            let prod = q_in.mul(dq);
            let p_norm = max(prod.dot(prod).sqrt(), 1e-12f32);
            let p_unit = prod.div(p_norm);
            let b_out = Quat::load(bar_qpos_out, q_off + qa + 3);
            let b_prod = b_out.sub(p_unit.scale(b_out.dot(p_unit))).div(p_norm);
            let b_q_unit = b_prod.mul(dq.conjugate());
            let b_dq = q_in.conjugate().mul(b_prod);
            let b_q_raw = b_q_unit.sub(q_in.scale(b_q_unit.dot(q_in))).div(q_norm);
            b_q_raw.store(bar_qpos_in, q_off + qa + 3);

            let b_dq_v = b_dq.vector();
            let mut b_w = b_dq_v.scale(0.5f32 * dt);
            if angle > 1e-6f32 {
                let u = wv.div(w_norm);
                let half = 0.5f32 * angle;
                let c = half.cos();
                let s = half.sin();
                let k1 = s / w_norm;
                let k2 = 0.5f32 * dt * c - k1;
                b_w = u
                    .scale(-0.5f32 * dt * s * b_dq.w)
                    .add(b_dq_v.scale(k1))
                    .add(u.scale(k2 * u.dot(b_dq_v)));
            }
            bar_qvel_in[v_off + da + 3] = bar_qvel_in[v_off + da + 3] + (b_w.x);
            bar_qvel_in[v_off + da + 4] = bar_qvel_in[v_off + da + 4] + (b_w.y);
            bar_qvel_in[v_off + da + 5] = bar_qvel_in[v_off + da + 5] + (b_w.z);
        } else if d.has_ball && jt == JTYPE_BALL {
            let q_in_raw = Quat::load(tape_buf, t_qpos + qa);
            let q_in_norm = max(q_in_raw.dot(q_in_raw).sqrt(), 1e-12f32);
            let q_in = q_in_raw.div(q_in_norm);
            let wv = Vec3::load(tape_buf, t_qvel_out + da);
            let w_norm = wv.dot(wv).sqrt();
            let angle = w_norm * dt;
            let mut dq = Quat::from_vector(1.0f32, wv.scale(0.5f32 * dt));
            if angle > 1e-6f32 {
                let half = 0.5f32 * angle;
                dq = Quat::from_vector(half.cos(), wv.scale(half.sin() / w_norm));
            }
            let p_raw = q_in.mul(dq);
            let p_norm = max(p_raw.dot(p_raw).sqrt(), 1e-12f32);
            let p_unit = p_raw.div(p_norm);
            let b_qo = Quat::load(bar_qpos_out, q_off + qa);
            let b_p = b_qo.sub(p_unit.scale(p_unit.dot(b_qo))).div(p_norm);
            let b_qi_u = b_p.mul(dq.conjugate());
            let b_qi = b_qi_u.sub(q_in.scale(q_in.dot(b_qi_u))).div(q_in_norm);
            bar_qpos_in[q_off + qa] = b_qi.w;
            bar_qpos_in[q_off + qa + 1] = b_qi.x;
            bar_qpos_in[q_off + qa + 2] = b_qi.y;
            bar_qpos_in[q_off + qa + 3] = b_qi.z;

            let b_dq = q_in.conjugate().mul(b_p);
            let b_dq_v = Vec3::new(b_dq.x, b_dq.y, b_dq.z);
            let mut b_w = b_dq_v.scale(0.5f32 * dt);
            if angle > 1e-6f32 {
                let u = wv.div(w_norm);
                let half = 0.5f32 * angle;
                let c = half.cos();
                let s = half.sin();
                let k1 = s / w_norm;
                let k2 = 0.5f32 * dt * c - k1;
                b_w = u
                    .scale(-0.5f32 * dt * s * b_dq.w)
                    .add(b_dq_v.scale(k1))
                    .add(u.scale(k2 * u.dot(b_dq_v)));
            }
            bar_qvel_in[v_off + da] = bar_qvel_in[v_off + da] + b_w.x;
            bar_qvel_in[v_off + da + 1] = bar_qvel_in[v_off + da + 1] + b_w.y;
            bar_qvel_in[v_off + da + 2] = bar_qvel_in[v_off + da + 2] + b_w.z;
        } else {
            let bq = bar_qpos_out[q_off + qa];
            bar_qpos_in[q_off + qa] = bq;
            bar_qvel_in[v_off + da] = bar_qvel_in[v_off + da] + (dt * bq);
        }
        b += 32;
    }
    sync_cube();

    // bar_qacc = dt * bar_qvel_out_tot (stored in mat[m_rhs]).
    let mut i = lane;
    while i < d.nv {
        mat[mat_base + d.m_rhs + i] = dt * bar_qvel_in[v_off + i];
        let qa_val = tape_buf[t_qacc + i];
        let qac_val = tape_buf[t_qacc_con + i];
        work[base + d.w_qacc + i] = qa_val;
        work[base + d.w_qacc_con + i] = qac_val;
        mat[mat_base + d.m_qacc_con + i] = qac_val;
        i += 32;
    }
    sync_cube();

    // 2. Reconstruct kinematics, tree-sparse M(q), contacts, and constraint rows.
    compute_kin_and_dyn(
        model_u, model_f, tape_buf, t_qpos, tape_buf, t_qvel, com, com_off, work, base, mat,
        mat_base, lane, d,
    );
    if lane == 0 {
        detect_and_build_constraints(
            model_u, model_f, tape_buf, t_qpos, tape_buf, t_qvel, fric_scale, work, base, mat,
            mat_base, d,
        );
    }
    sync_cube();
    let nrow = mat[mat_base + d.m_aux] as usize;
    let mut nec = 0usize;
    if d.has_elliptic_cone {
        nec = mat[mat_base + d.m_aux + 1] as usize;
    }
    let impratio = model_f[d.f_opts + 4];

    // Solve Stage 2: M_eff * lam2 = bar_qacc via tree-sparse Cholesky (stored in mat[m_qacc_sm]).
    let passive_disabled = (d.disableflags & (1u32 << 5u32)) != 0u32;
    let eulerdamp_disabled = (d.disableflags & (1u32 << 16u32)) != 0u32;
    let implicit_damp = (d.integrator == 3u32) || (d.integrator == 0u32 && !eulerdamp_disabled);
    if implicit_damp {
        // Copy M_sp -> m_sp_chol, add diagonal implicit damping, factor in-place on m_sp_chol.
        let mut p = lane;
        while p < d.nnz {
            mat[mat_base + d.m_sp_chol + p] = mat[mat_base + d.m_sp_mass + p];
            p += 32;
        }
        sync_cube();
        let mut i = lane;
        while i < d.nv {
            let diag_idx = (model_u[d.u_sp_row_ptr + i + 1] as usize) - 1;
            let mut extra = 0.0f32;
            if !passive_disabled {
                extra += dt * model_f[d.f_damping + i];
            }
            if d.integrator == 3u32 {
                let act_id = model_u[d.u_act_idx + i];
                if act_id != NONE_U32 && (model_u[d.u_act_flags + i] & 8u32) != 0u32 {
                    let kv = model_f[d.f_act_kv + i];
                    let g = model_f[d.f_act_gear + i];
                    if kv > 0.0f32 {
                        extra += dt * kv * g * g;
                    }
                }
            }
            mat[mat_base + d.m_sp_chol + diag_idx] = mat[mat_base + d.m_sp_chol + diag_idx] + extra;
            i += 32;
        }
        sync_cube();
        if d.has_tendon && !passive_disabled && lane == 0 {
            let mut ti = 0usize;
            while ti < d.ntendon {
                let damp = model_f[d.f_tendon_prm + ti * 13 + 1];
                if damp > 0.0f32 {
                    let _tv = eval_tendon_gpu(
                        model_u, model_f, tape_buf, t_qpos, tape_buf, t_qvel, work, base, ti, d,
                    );
                    let mut ri = 0usize;
                    while ri < d.nv {
                        let ji = work[base + d.w_t_j + ri];
                        if ji != 0.0f32 {
                            let rs = model_u[d.u_sp_row_ptr + ri] as usize;
                            let re = model_u[d.u_sp_row_ptr + ri + 1] as usize;
                            let mut p = rs;
                            while p < re {
                                let cj = model_u[d.u_sp_col_ind + p] as usize;
                                mat[mat_base + d.m_sp_chol + p] = mat[mat_base + d.m_sp_chol + p]
                                    + dt * damp * ji * work[base + d.w_t_j + cj];
                                p += 1;
                            }
                        }
                        ri += 1;
                    }
                }
                ti += 1;
            }
        }
        if d.has_tendon && !passive_disabled {
            sync_cube();
        }
        sparse_chol_factor_32(
            model_u,
            mat,
            mat_base + d.m_sp_chol,
            mat_base + d.m_sp_chol,
            lane,
            d,
        );
        sparse_chol_solve_32(
            model_u,
            mat,
            mat_base + d.m_sp_chol,
            mat_base + d.m_rhs,
            mat_base + d.m_qacc_sm, // lam2
            lane,
            d,
        );
    } else {
        sparse_chol_solve_32(
            model_u,
            mat,
            mat_base + d.m_sp_chol,
            mat_base + d.m_rhs,
            mat_base + d.m_qacc_sm, // lam2
            lane,
            d,
        );
    }

    // Solve Stage 1: H * lam1 = M * lam2 in Shared<[f32]> across 32 lanes.
    scatter_sparse_to_hess_32(
        model_u,
        mat,
        mat_base + d.m_sp_mass,
        mat_base + d.m_hess,
        lane,
        d,
    );
    sparse_matvec_32(
        model_u,
        mat,
        mat_base + d.m_sp_mass,
        mat_base + d.m_qacc_sm, // lam2
        mat_base + d.m_rhs,
        lane,
        d,
    );

    let mut r = 0usize;
    while r < nrow {
        let j_at = base + d.w_row_j + r * d.nv;
        let mut dot_p = 0.0f32;
        let mut k = lane;
        while k < d.nv {
            dot_p += work[j_at + k] * mat[mat_base + d.m_qacc_con + k];
            k += 32;
        }
        let res = plane_sum(dot_p) - work[base + d.w_row_aref + r];
        let bilat = work[base + d.w_row_bilat + r] > 0.5f32;
        if lane == 0 {
            work[base + d.w_row_aux + r * 2] = res; // save residual for active check
        }
        if bilat || res < 0.0f32 {
            let dw = work[base + d.w_row_d + r];
            let mut i = lane;
            while i < d.nv {
                let ji = work[j_at + i];
                if ji != 0.0f32 {
                    let wji = dw * ji;
                    let mut j = 0usize;
                    while j <= i {
                        let jj = work[j_at + j];
                        if jj != 0.0f32 {
                            mat[mat_base + d.m_hess + i * d.nv + j] =
                                mat[mat_base + d.m_hess + i * d.nv + j] + wji * jj;
                        }
                        j += 1;
                    }
                }
                i += 32;
            }
        }
        r += 1;
    }
    if d.has_elliptic_cone {
        let mut e = 0usize;
        while e < nec {
            let j0 = base + d.w_ec_j + e * 3 * d.nv;
            let j1 = j0 + d.nv;
            let j2 = j1 + d.nv;
            let mut p0 = 0.0f32;
            let mut p1 = 0.0f32;
            let mut p2 = 0.0f32;
            let mut k = lane;
            while k < d.nv {
                let ak = mat[mat_base + d.m_qacc_con + k];
                p0 += work[j0 + k] * ak;
                p1 += work[j1 + k] * ak;
                p2 += work[j2 + k] * ak;
                k += 32;
            }
            let m_at = base + d.w_ec_meta + e * 6;
            let r0 = plane_sum(p0) - work[m_at];
            let r1 = plane_sum(p1) - work[m_at + 1];
            let r2 = plane_sum(p2) - work[m_at + 2];
            let ev = eval_elliptic_gpu(
                r0,
                r1,
                r2,
                work[m_at + 3],
                work[m_at + 4],
                work[m_at + 5],
                impratio,
            );
            if ev.h00 != 0.0f32 || ev.h11 != 0.0f32 || ev.h22 != 0.0f32 {
                let mut i = lane;
                while i < d.nv {
                    let ji0 = work[j0 + i];
                    let ji1 = work[j1 + i];
                    let ji2 = work[j2 + i];
                    if ji0 != 0.0f32 || ji1 != 0.0f32 || ji2 != 0.0f32 {
                        let h0 = ev.h00 * ji0 + ev.h01 * ji1 + ev.h02 * ji2;
                        let h1 = ev.h01 * ji0 + ev.h11 * ji1 + ev.h12 * ji2;
                        let h2 = ev.h02 * ji0 + ev.h12 * ji1 + ev.h22 * ji2;
                        let mut j = 0usize;
                        while j <= i {
                            let v = h0 * work[j0 + j] + h1 * work[j1 + j] + h2 * work[j2 + j];
                            if v != 0.0f32 {
                                mat[mat_base + d.m_hess + i * d.nv + j] =
                                    mat[mat_base + d.m_hess + i * d.nv + j] + v;
                            }
                            j += 1;
                        }
                    }
                    i += 32;
                }
            }
            e += 1;
        }
    }
    sync_cube();

    chol_factor_32(mat, mat_base + d.m_hess, mat_base + d.m_aux, lane, d.nv);
    chol_solve_32(
        mat,
        mat_base + d.m_hess,
        mat_base + d.m_rhs,
        mat_base + d.m_qacc, // lam1
        lane,
        d.nv,
    );

    // Copy lam1 & lam2 into work[w_lam1 / w_lam2] for reverse-RNEA and contact VJP.
    let mut i = lane;
    while i < d.nv {
        work[base + d.w_lam1 + i] = mat[mat_base + d.m_qacc + i];
        work[base + d.w_lam2 + i] = mat[mat_base + d.m_qacc_sm + i];
        i += 32;
    }
    sync_cube();

    // 3. 32-lane parallel analytical actuator & passive force VJPs -> bar_ctrl_acc, bar_qpos_in, bar_qvel_in.
    let act_disabled = (d.disableflags & (1u32 << 10u32)) != 0u32;
    let clampctrl_disabled = (d.disableflags & (1u32 << 7u32)) != 0u32;
    let mut i = lane;
    while i < d.nv {
        let l1 = work[base + d.w_lam1 + i];
        if !passive_disabled {
            bar_qvel_in[v_off + i] = bar_qvel_in[v_off + i] - (model_f[d.f_damping + i] * l1);
        }
        let act_id = model_u[d.u_act_idx + i];
        if !act_disabled && act_id != NONE_U32 {
            let flags = model_u[d.u_act_flags + i];
            let qa = model_u[d.u_act_qadr + i] as usize;
            let raw_u = tape_buf[t_ctrl + (act_id as usize)];
            let mut ctrl_sat = false;
            let mut u = raw_u;
            if (flags & 1u32) != 0u32 && !clampctrl_disabled {
                let lo = model_f[d.f_act_ctrlr + i * 2];
                let hi = model_f[d.f_act_ctrlr + i * 2 + 1];
                if raw_u < lo || raw_u > hi {
                    ctrl_sat = true;
                }
                u = min(max(raw_u, lo), hi);
            }
            let gear = model_f[d.f_act_gear + i];
            let gain = model_f[d.f_act_kp + i];
            let mut raw_force = gain * u;
            if (flags & 8u32) != 0u32 {
                raw_force -= model_f[d.f_act_kq + i] * (gear * tape_buf[t_qpos + qa]);
                raw_force -= model_f[d.f_act_kv + i] * (gear * tape_buf[t_qvel + i]);
            }
            let mut force_sat = false;
            if (flags & 2u32) != 0u32 {
                let lo = model_f[d.f_act_afrc + i * 2];
                let hi = model_f[d.f_act_afrc + i * 2 + 1];
                if raw_force < lo || raw_force > hi {
                    force_sat = true;
                }
                raw_force = min(max(raw_force, lo), hi);
            }
            let raw_tau = gear * raw_force;
            if (flags & 4u32) != 0u32 {
                let lo = model_f[d.f_act_frclim + i * 2];
                let hi = model_f[d.f_act_frclim + i * 2 + 1];
                if raw_tau < lo || raw_tau > hi {
                    force_sat = true;
                }
            }
            if !force_sat {
                if !ctrl_sat {
                    bar_ctrl_acc[u_off + (act_id as usize)] =
                        bar_ctrl_acc[u_off + (act_id as usize)] + (gear * gain * l1);
                }
                if (flags & 8u32) != 0u32 {
                    bar_qpos_in[q_off + qa] =
                        bar_qpos_in[q_off + qa] - (gear * gear * model_f[d.f_act_kq + i] * l1);
                    bar_qvel_in[v_off + i] =
                        bar_qvel_in[v_off + i] - (gear * gear * model_f[d.f_act_kv + i] * l1);
                }
            }
        }
        i += 32;
    }
    // Extra (tendon/muscle) actuator analytical VJP -> bar_ctrl_acc.
    if (d.has_tendon || d.has_muscle) && d.n_extra_act > 0 && !act_disabled && lane == 0 {
        let mut xa = 0usize;
        while xa < d.n_extra_act {
            let act_id = model_u[d.u_xact_meta + xa * 6] as usize;
            let trntype = model_u[d.u_xact_meta + xa * 6 + 1];
            let target = model_u[d.u_xact_meta + xa * 6 + 2];
            let gtype = model_u[d.u_xact_meta + xa * 6 + 3];
            let btype = model_u[d.u_xact_meta + xa * 6 + 4];
            let aflags = model_u[d.u_xact_meta + xa * 6 + 5];
            let p_at = d.f_xact_prm + xa * 25;
            let gear = model_f[p_at];
            let raw_u = tape_buf[t_ctrl + act_id];
            let mut u = raw_u;
            let mut ctrl_sat = false;
            if (aflags & 1u32) != 0u32 && !clampctrl_disabled {
                let lo = model_f[p_at + 1];
                let hi = model_f[p_at + 2];
                if raw_u < lo || raw_u > hi {
                    ctrl_sat = true;
                }
                u = min(max(raw_u, lo), hi);
            }
            if gtype == 2u32 {
                if u < 0.0f32 || u > 1.0f32 {
                    ctrl_sat = true;
                }
                u = min(max(u, 0.0f32), 1.0f32);
            }
            let lr0 = model_f[p_at + 5];
            let lr1 = model_f[p_at + 6];
            let gp_at = p_at + 7;
            let bp_at = p_at + 16;

            let mut length = 0.0f32;
            let mut velocity = 0.0f32;
            let mut j_lam = 0.0f32;
            let mut valid = false;
            if trntype == 3u32 && target != NONE_U32 && d.has_tendon {
                let tv = eval_tendon_gpu(
                    model_u,
                    model_f,
                    tape_buf,
                    t_qpos,
                    tape_buf,
                    t_qvel,
                    work,
                    base,
                    target as usize,
                    d,
                );
                length = gear * tv.x;
                velocity = gear * tv.y;
                let mut k = 0usize;
                while k < d.nv {
                    j_lam += work[base + d.w_t_j + k] * work[base + d.w_lam1 + k];
                    k += 1;
                }
                valid = true;
            } else if trntype == 0u32 && target != NONE_U32 {
                let qa = (target >> 16u32) as usize;
                let da = (target & 0xffffu32) as usize;
                length = gear * tape_buf[t_qpos + qa];
                velocity = gear * tape_buf[t_qvel + da];
                j_lam = work[base + d.w_lam1 + da];
                valid = true;
            }
            if valid && !ctrl_sat {
                let mut gain = model_f[gp_at];
                if gtype == 1u32 {
                    gain = model_f[gp_at]
                        + model_f[gp_at + 1] * length
                        + model_f[gp_at + 2] * velocity;
                } else if gtype == 2u32 {
                    gain = eval_muscle_gain_gpu(model_f, gp_at, lr0, lr1, length, velocity);
                }
                let mut bias = 0.0f32;
                if btype == 1u32 {
                    bias = model_f[bp_at]
                        + model_f[bp_at + 1] * length
                        + model_f[bp_at + 2] * velocity;
                } else if btype == 2u32 {
                    bias = eval_muscle_bias_gpu(model_f, bp_at, lr0, lr1, length);
                }
                let raw_force = gain * u + bias;
                let mut force_sat = false;
                if (aflags & 2u32) != 0u32
                    && (raw_force < model_f[p_at + 3] || raw_force > model_f[p_at + 4])
                {
                    force_sat = true;
                }
                if !force_sat {
                    bar_ctrl_acc[u_off + act_id] =
                        bar_ctrl_acc[u_off + act_id] + gear * gain * j_lam;
                }
            }
            xa += 1;
        }
    }

    // 4. 32-lane parallel zeroing of body/cdof cotangent accumulators.
    let mut b = lane;
    while b < d.nb {
        Vec3::zero().store(work, base + d.w_bar_xpos + b * 3);
        Vec3::zero().store(work, base + d.w_bar_trq + b * 3);
        b += 32;
    }
    let mut k = lane;
    while k < d.nv * 6 {
        work[base + d.w_bar_cdof + k] = 0.0f32;
        k += 32;
    }
    sync_cube();

    // 5..8. Reverse-RNEA, active contact & joint-limit VJP, and tree backward sweep (lane 0).
    if lane == 0 {
        accumulate_vjp_rnea(
            model_u,
            model_f,
            tape_buf,
            t_qvel,
            base + d.w_qacc_con,
            base + d.w_lam1,
            work,
            base,
            bar_qvel_in,
            v_off,
            true,
            d,
        );
        if implicit_damp {
            // Store a_diff = qacc - qacc_con in w_dir.
            let mut i = 0usize;
            while i < d.nv {
                work[base + d.w_dir + i] =
                    work[base + d.w_qacc + i] - work[base + d.w_qacc_con + i];
                i += 1;
            }
            accumulate_vjp_rnea(
                model_u,
                model_f,
                tape_buf,
                t_qvel,
                base + d.w_dir,
                base + d.w_lam2,
                work,
                base,
                bar_qvel_in,
                v_off,
                false,
                d,
            );
        }

        // 6. Analytical active contact & joint-limit VJP.
        if nrow > 0 {
            // Precompute spatial motions V_b(qacc_con) in w_v_u1 and V_b(lam1) in w_v_u2 for contact point VJP.
            let mut m = 0usize;
            while m < 6 {
                work[base + d.w_v_u1 + m] = 0.0f32;
                work[base + d.w_v_u2 + m] = 0.0f32;
                m += 1;
            }
            let mut b = 1usize;
            while b < d.nb {
                let p = model_u[d.u_parent + b] as usize;
                let jt = model_u[d.u_jtype + b];
                let da = model_u[d.u_dadr + b] as usize;
                let width = joint_dof_width(jt, d.has_ball);
                let mut m = 0usize;
                while m < 6 {
                    let mut v1 = work[base + d.w_v_u1 + p * 6 + m];
                    let mut v2 = work[base + d.w_v_u2 + p * 6 + m];
                    let mut k = 0usize;
                    while k < width {
                        let cd = work[base + d.w_cdof + (da + k) * 6 + m];
                        v1 += cd * work[base + d.w_qacc_con + da + k];
                        v2 += cd * work[base + d.w_lam1 + da + k];
                        k += 1;
                    }
                    work[base + d.w_v_u1 + b * 6 + m] = v1;
                    work[base + d.w_v_u2 + b * 6 + m] = v2;
                    m += 1;
                }
                b += 1;
            }

            let mut r = 0usize;
            while r < nrow {
                let res = work[base + d.w_row_aux + r * 2];
                let bilat = work[base + d.w_row_bilat + r] > 0.5f32;
                if bilat || res < 0.0f32 {
                    let j_at = base + d.w_row_j + r * d.nv;
                    let dw = work[base + d.w_row_d + r];
                    let m_at = base + d.w_row_meta + r * 6;
                    let tag = work[m_at];
                    let k_val = work[m_at + 2];
                    let b_val = work[m_at + 3];
                    let imp = work[m_at + 4];
                    let pos_pen = work[m_at + 5];

                    let mut j_lam = 0.0f32;
                    let mut k = 0usize;
                    while k < d.nv {
                        j_lam += work[j_at + k] * work[base + d.w_lam1 + k];
                        k += 1;
                    }

                    // Velocity gradient from aref = -b * (J qvel) - k * imp * pos:
                    let v_coeff = -dw * j_lam * b_val;
                    let mut k = 0usize;
                    while k < d.nv {
                        let jk = work[j_at + k];
                        if jk != 0.0f32 {
                            bar_qvel_in[v_off + k] = bar_qvel_in[v_off + k] + (v_coeff * jk);
                        }
                        k += 1;
                    }

                    if tag > -5000.0f32 && tag < 0.0f32 {
                        // Joint limit row on dof `da = (-tag - 1)`.
                        let da = (-(tag + 1.0f32) + 0.5f32) as usize;
                        let sign = work[m_at + 1];
                        let dimp = eval_dimp_dpos_gpu(
                            model_f[d.f_jnt_solimp + da * 5],
                            model_f[d.f_jnt_solimp + da * 5 + 1],
                            model_f[d.f_jnt_solimp + da * 5 + 2],
                            model_f[d.f_jnt_solimp + da * 5 + 3],
                            model_f[d.f_jnt_solimp + da * 5 + 4],
                            pos_pen,
                        );
                        let dd_dimp = dw / max(imp * (1.0f32 - imp), 1e-12f32);
                        let bar_pos = dw * j_lam * (-k_val * imp - k_val * pos_pen * dimp)
                            - dd_dimp * dimp * res * j_lam;
                        // Look up qposadr for dof `da`:
                        let body = model_u[d.u_dof_body + da] as usize;
                        let qa = model_u[d.u_qadr + body] as usize;
                        bar_qpos_in[q_off + qa] = bar_qpos_in[q_off + qa] + (bar_pos * sign);
                    } else if tag >= 0.0f32 {
                        // Contact row for contact index `ci = tag`, facet `fi = work[m_at + 1]`.
                        let ci = (tag + 0.5f32) as usize;
                        let fi = (work[m_at + 1] + 0.5f32) as usize;
                        let p = work[base + d.w_con_meta + ci * 4] as usize;
                        let b1 = work[base + d.w_con_meta + ci * 4 + 1] as usize;
                        let b2 = work[base + d.w_con_meta + ci * 4 + 2] as usize;
                        let cpos = Vec3::load_mut(work, base + d.w_con_pos + ci * 3);
                        let cn = Vec3::load_mut(work, base + d.w_con_norm + ci * 3);
                        let ct1 = Vec3::load_mut(work, base + d.w_con_t1 + ci * 3);
                        let ct2 = Vec3::load_mut(work, base + d.w_con_t2 + ci * 3);
                        let dim = model_u[d.u_pair_dim + p];
                        let mu1 = model_f[d.f_pair_fric + p * 2] * fric_scale;
                        let mu2 = model_f[d.f_pair_fric + p * 2 + 1] * fric_scale;
                        let mut axis = cn;
                        if dim > 1u32 {
                            if fi == 0 {
                                axis = cn.add(ct1.scale(mu1));
                            } else if fi == 1 {
                                axis = cn.sub(ct1.scale(mu1));
                            } else if fi == 2 {
                                axis = cn.add(ct2.scale(mu2));
                            } else {
                                axis = cn.sub(ct2.scale(mu2));
                            }
                        }

                        // Distance / impedance VJP -> bar_dist.
                        let dimp = eval_dimp_dpos_gpu(
                            model_f[d.f_pair_solimp + p * 5],
                            model_f[d.f_pair_solimp + p * 5 + 1],
                            model_f[d.f_pair_solimp + p * 5 + 2],
                            model_f[d.f_pair_solimp + p * 5 + 3],
                            model_f[d.f_pair_solimp + p * 5 + 4],
                            pos_pen,
                        );
                        let dd_dimp = dw / max(imp * (1.0f32 - imp), 1e-12f32);
                        let bar_dist = dw * j_lam * (-k_val * imp - k_val * pos_pen * dimp)
                            - dd_dimp * dimp * res * j_lam;

                        // Jacobian J_k(q) VJP -> bar_cdof and bar_cpos.
                        let c1 = -dw * j_lam;
                        let c2 = -dw * res;
                        let f_tau = cpos.cross(axis);

                        let mut cur = 0usize;
                        cur = b2;
                        while cur > 0 {
                            let jt = model_u[d.u_jtype + cur];
                            let da = model_u[d.u_dadr + cur] as usize;
                            let width = joint_dof_width(jt, d.has_ball);
                            let mut k = 0usize;
                            while k < width {
                                let dof = da + k;
                                let w_d = c1
                                    * (work[base + d.w_qacc_con + dof]
                                        + b_val * tape_buf[t_qvel + dof])
                                    + c2 * work[base + d.w_lam1 + dof];
                                let bc = base + d.w_bar_cdof + dof * 6;
                                work[bc] = work[bc] + (w_d * f_tau.x);
                                work[bc + 1] = work[bc + 1] + (w_d * f_tau.y);
                                work[bc + 2] = work[bc + 2] + (w_d * f_tau.z);
                                work[bc + 3] = work[bc + 3] + (w_d * axis.x);
                                work[bc + 4] = work[bc + 4] + (w_d * axis.y);
                                work[bc + 5] = work[bc + 5] + (w_d * axis.z);
                                k += 1;
                            }
                            cur = model_u[d.u_parent + cur] as usize;
                        }
                        let mut cur = 0usize;
                        cur = b1;
                        while cur > 0 {
                            let jt = model_u[d.u_jtype + cur];
                            let da = model_u[d.u_dadr + cur] as usize;
                            let width = joint_dof_width(jt, d.has_ball);
                            let mut k = 0usize;
                            while k < width {
                                let dof = da + k;
                                let w_d = -(c1
                                    * (work[base + d.w_qacc_con + dof]
                                        + b_val * tape_buf[t_qvel + dof])
                                    + c2 * work[base + d.w_lam1 + dof]);
                                let bc = base + d.w_bar_cdof + dof * 6;
                                work[bc] = work[bc] + (w_d * f_tau.x);
                                work[bc + 1] = work[bc + 1] + (w_d * f_tau.y);
                                work[bc + 2] = work[bc + 2] + (w_d * f_tau.z);
                                work[bc + 3] = work[bc + 3] + (w_d * axis.x);
                                work[bc + 4] = work[bc + 4] + (w_d * axis.y);
                                work[bc + 5] = work[bc + 5] + (w_d * axis.z);
                                k += 1;
                            }
                            cur = model_u[d.u_parent + cur] as usize;
                        }

                        // Contact point `cpos` derivative through `J_k · u = axis · (v0 + w × cpos)`.
                        let w1_diff = Vec3::load_mut(work, base + d.w_v_u1 + b2 * 6)
                            .sub(Vec3::load_mut(work, base + d.w_v_u1 + b1 * 6))
                            .add(
                                Vec3::load_mut(work, base + d.w_cvel + b2 * 6)
                                    .sub(Vec3::load_mut(work, base + d.w_cvel + b1 * 6))
                                    .scale(b_val),
                            );
                        let w2_diff = Vec3::load_mut(work, base + d.w_v_u2 + b2 * 6)
                            .sub(Vec3::load_mut(work, base + d.w_v_u2 + b1 * 6));
                        let bar_cpos = axis
                            .cross(w1_diff)
                            .scale(c1)
                            .add(axis.cross(w2_diff).scale(c2));

                        // Backprop (bar_dist, bar_cpos) to body2 (+) and body1 (-).
                        let f_pt2 = cn
                            .scale(bar_dist)
                            .add(bar_cpos.sub(cn.scale(0.5f32 * bar_cpos.dot(cn))));
                        if b2 > 0 {
                            let xb2 = Vec3::load_mut(work, base + d.w_xpos + b2 * 3);
                            let old_x = Vec3::load_mut(work, base + d.w_bar_xpos + b2 * 3);
                            let old_t = Vec3::load_mut(work, base + d.w_bar_trq + b2 * 3);
                            old_x.add(f_pt2).store(work, base + d.w_bar_xpos + b2 * 3);
                            old_t
                                .add(cpos.sub(xb2).cross(f_pt2))
                                .store(work, base + d.w_bar_trq + b2 * 3);
                        }
                        if b1 > 0 {
                            let f_pt1 = cn.scale(-bar_dist).add(bar_cpos.scale(0.5f32));
                            let xb1 = Vec3::load_mut(work, base + d.w_xpos + b1 * 3);
                            let old_x = Vec3::load_mut(work, base + d.w_bar_xpos + b1 * 3);
                            let old_t = Vec3::load_mut(work, base + d.w_bar_trq + b1 * 3);
                            old_x.add(f_pt1).store(work, base + d.w_bar_xpos + b1 * 3);
                            old_t
                                .add(cpos.sub(xb1).cross(f_pt1))
                                .store(work, base + d.w_bar_trq + b1 * 3);
                        }
                    }
                }
                r += 1;
            }
        }

        // 7. Convert `bar_cdof` -> `(bar_xpos[b], bar_trq[b])`.
        let mut b = 1usize;
        while b < d.nb {
            let jt = model_u[d.u_jtype + b];
            let da = model_u[d.u_dadr + b] as usize;
            let xb = Vec3::load_mut(work, base + d.w_xpos + b * 3);
            let mut bx = Vec3::load_mut(work, base + d.w_bar_xpos + b * 3);
            let mut bt = Vec3::load_mut(work, base + d.w_bar_trq + b * 3);
            if jt == JTYPE_FREE {
                let mut k = 3usize;
                while k < 6 {
                    let dof = da + k;
                    let w_d = Vec3::load_mut(work, base + d.w_cdof + dof * 6);
                    let bw = Vec3::load_mut(work, base + d.w_bar_cdof + dof * 6);
                    let bv = Vec3::load_mut(work, base + d.w_bar_cdof + dof * 6 + 3);
                    bx = bx.add(w_d.cross(bv));
                    let bar_wd = bw.add(bv.cross(xb));
                    bt = bt.add(w_d.cross(bar_wd));
                    k += 1;
                }
            } else if jt == JTYPE_HINGE {
                let w_d = Vec3::load_mut(work, base + d.w_cdof + da * 6);
                let bw = Vec3::load_mut(work, base + d.w_bar_cdof + da * 6);
                let bv = Vec3::load_mut(work, base + d.w_bar_cdof + da * 6 + 3);
                bx = bx.add(w_d.cross(bv));
                let bar_wd = bw.add(bv.cross(xb));
                bt = bt.add(w_d.cross(bar_wd));
            } else if d.has_ball && jt == JTYPE_BALL {
                let mut k = 0usize;
                while k < 3 {
                    let dof = da + k;
                    let w_d = Vec3::load_mut(work, base + d.w_cdof + dof * 6);
                    let bw = Vec3::load_mut(work, base + d.w_bar_cdof + dof * 6);
                    let bv = Vec3::load_mut(work, base + d.w_bar_cdof + dof * 6 + 3);
                    bx = bx.add(w_d.cross(bv));
                    let bar_wd = bw.add(bv.cross(xb));
                    bt = bt.add(w_d.cross(bar_wd));
                    k += 1;
                }
            } else {
                let v_d = Vec3::load_mut(work, base + d.w_cdof + da * 6 + 3);
                let bv = Vec3::load_mut(work, base + d.w_bar_cdof + da * 6 + 3);
                bt = bt.add(v_d.cross(bv));
            }
            bx.store(work, base + d.w_bar_xpos + b * 3);
            bt.store(work, base + d.w_bar_trq + b * 3);
            b += 1;
        }

        // 8. Tree backward sweep `(bar_xpos[b], bar_trq[b]) -> bar_qpos_in`.
        let mut bi_step = 0usize;
        while bi_step < d.nb - 1 {
            let body = d.nb - 1 - bi_step;
            let p = model_u[d.u_parent + body] as usize;
            let jt = model_u[d.u_jtype + body];
            let qa = model_u[d.u_qadr + body] as usize;
            let da = model_u[d.u_dadr + body] as usize;
            let bx = Vec3::load_mut(work, base + d.w_bar_xpos + body * 3);
            let bt = Vec3::load_mut(work, base + d.w_bar_trq + body * 3);

            if jt == JTYPE_FREE {
                bar_qpos_in[q_off + qa] = bar_qpos_in[q_off + qa] + (bx.x);
                bar_qpos_in[q_off + qa + 1] = bar_qpos_in[q_off + qa + 1] + (bx.y);
                bar_qpos_in[q_off + qa + 2] = bar_qpos_in[q_off + qa + 2] + (bx.z);
                let q_raw = Quat::load(tape_buf, t_qpos + qa + 3);
                let q_norm = max(q_raw.dot(q_raw).sqrt(), 1e-12f32);
                let q_unit = q_raw.div(q_norm);
                let inc = Quat::from_vector(0.0f32, bt).mul(q_unit).scale(2.0f32);
                let dq_raw = inc.sub(q_unit.scale(q_unit.dot(inc))).div(q_norm);
                bar_qpos_in[q_off + qa + 3] = bar_qpos_in[q_off + qa + 3] + (dq_raw.w);
                bar_qpos_in[q_off + qa + 4] = bar_qpos_in[q_off + qa + 4] + (dq_raw.x);
                bar_qpos_in[q_off + qa + 5] = bar_qpos_in[q_off + qa + 5] + (dq_raw.y);
                bar_qpos_in[q_off + qa + 6] = bar_qpos_in[q_off + qa + 6] + (dq_raw.z);
            } else {
                if jt == JTYPE_HINGE {
                    let axis = Vec3::load_mut(work, base + d.w_cdof + da * 6);
                    bar_qpos_in[q_off + qa] = bar_qpos_in[q_off + qa] + (axis.dot(bt));
                } else if d.has_ball && jt == JTYPE_BALL {
                    let qp = Quat::load_mut(work, base + d.w_xquat + p * 4);
                    let bquat = Quat::load(model_f, d.f_quat + body * 4);
                    let q_pref = qp.mul(bquat);
                    let bt_loc = q_pref.conjugate().rotate(bt);
                    let q_raw = Quat::load(tape_buf, t_qpos + qa);
                    let q_norm = max(q_raw.dot(q_raw).sqrt(), 1e-12f32);
                    let q_unit = q_raw.div(q_norm);
                    let inc = Quat::from_vector(0.0f32, bt_loc).mul(q_unit).scale(2.0f32);
                    let dq_raw = inc.sub(q_unit.scale(q_unit.dot(inc))).div(q_norm);
                    bar_qpos_in[q_off + qa] = bar_qpos_in[q_off + qa] + dq_raw.w;
                    bar_qpos_in[q_off + qa + 1] = bar_qpos_in[q_off + qa + 1] + dq_raw.x;
                    bar_qpos_in[q_off + qa + 2] = bar_qpos_in[q_off + qa + 2] + dq_raw.y;
                    bar_qpos_in[q_off + qa + 3] = bar_qpos_in[q_off + qa + 3] + dq_raw.z;
                } else {
                    let axis = Vec3::load_mut(work, base + d.w_cdof + da * 6 + 3);
                    bar_qpos_in[q_off + qa] = bar_qpos_in[q_off + qa] + (axis.dot(bx));
                }
                if p > 0 {
                    let xb = Vec3::load_mut(work, base + d.w_xpos + body * 3);
                    let xp = Vec3::load_mut(work, base + d.w_xpos + p * 3);
                    let lever = xb.sub(xp);
                    let px = Vec3::load_mut(work, base + d.w_bar_xpos + p * 3);
                    let pt = Vec3::load_mut(work, base + d.w_bar_trq + p * 3);
                    px.add(bx).store(work, base + d.w_bar_xpos + p * 3);
                    pt.add(bt)
                        .add(lever.cross(bx))
                        .store(work, base + d.w_bar_trq + p * 3);
                }
            }
            bi_step += 1;
        }
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn k_forest_substep_vjp(
    model_u: &[u32],
    model_f: &[f32],
    tape_buf: &[f32],
    friction: &[f32],
    com: &[f32],
    bar_qpos_out: &[f32],
    bar_qvel_out: &[f32],
    work: &mut [f32],
    mat_fb: &mut [f32],
    bar_qpos_in: &mut [f32],
    bar_qvel_in: &mut [f32],
    bar_ctrl_acc: &mut [f32],
    nw: u32,
    substep: u32,
    #[comptime] d: ForestDims,
) {
    let w = CUBE_POS_X as usize;
    let lane = UNIT_POS_X as usize;
    if w >= (nw as usize) {
        terminate!();
    }
    let mut shared_mem = Shared::<[f32]>::new_slice(d.sh_len);
    let shared = shared_mem.as_mut_slice();
    if d.use_shared {
        run_forest_substep_vjp(
            model_u,
            model_f,
            tape_buf,
            friction,
            com,
            bar_qpos_out,
            bar_qvel_out,
            work,
            shared,
            0usize,
            bar_qpos_in,
            bar_qvel_in,
            bar_ctrl_acc,
            w,
            lane,
            substep,
            d,
        );
    } else {
        run_forest_substep_vjp(
            model_u,
            model_f,
            tape_buf,
            friction,
            com,
            bar_qpos_out,
            bar_qvel_out,
            work,
            mat_fb,
            w * d.mat_stride,
            bar_qpos_in,
            bar_qvel_in,
            bar_ctrl_acc,
            w,
            lane,
            substep,
            d,
        );
    }
}

fn buffer_f32(handle: Handle, len: usize) -> BufferArg {
    // SAFETY: Caller passes the length of a checked or allocated contiguous f32 buffer.
    unsafe { BufferArg::from_raw_parts(handle, len.max(1)) }
}

fn buffer_u32(handle: Handle, len: usize) -> BufferArg {
    // SAFETY: Caller passes the length of a checked or allocated contiguous u32 buffer.
    unsafe { BufferArg::from_raw_parts(handle, len.max(1)) }
}

fn grid_warp(nw: usize) -> Result<(CubeCount, CubeDim)> {
    const LANES: u32 = 32;
    let blocks = u32::try_from(nw).map_err(|_| Error::Invalid("world batch exceeds u32".into()))?;
    Ok((CubeCount::Static(blocks, 1, 1), CubeDim::new_1d(LANES)))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn launch_substep(
    client: &Client,
    packed: &PackedForestModel,
    qpos_in: &Handle,
    qvel_in: &Handle,
    warm_in: &Handle,
    ctrl: &Handle,
    friction: &Handle,
    com: &Handle,
    work: &Handle,
    mat_fb: &Handle,
    qpos_out: &Handle,
    qvel_out: &Handle,
    warm_out: &Handle,
    tape_buf: &Handle,
    nw: usize,
    substep: usize,
    record: bool,
) -> Result<()> {
    let d = packed.dims;
    let (grid, dim) = grid_warp(nw)?;
    let tape_len = if record {
        nw * d.substeps * d.tape_stride
    } else {
        1
    };
    let mat_len = if d.use_shared { 1 } else { nw * d.mat_stride };
    // SAFETY: Caller allocates all device handles to match `nw` and `packed.dims`.
    unsafe {
        k_forest_substep::launch_unchecked(
            client,
            grid,
            dim,
            buffer_u32(packed.model_u32.clone(), d.model_u32_len),
            buffer_f32(packed.model_f32.clone(), d.model_f32_len),
            buffer_f32(qpos_in.clone(), nw * d.nq),
            buffer_f32(qvel_in.clone(), nw * d.nv),
            buffer_f32(warm_in.clone(), nw * d.nv),
            buffer_f32(ctrl.clone(), (nw * d.nu).max(1)),
            buffer_f32(friction.clone(), nw),
            buffer_f32(com.clone(), nw * 3),
            buffer_f32(work.clone(), nw * d.work_stride),
            buffer_f32(mat_fb.clone(), mat_len),
            buffer_f32(qpos_out.clone(), nw * d.nq),
            buffer_f32(qvel_out.clone(), nw * d.nv),
            buffer_f32(warm_out.clone(), nw * d.nv),
            buffer_f32(tape_buf.clone(), tape_len),
            u32::try_from(nw).map_err(|_| Error::Invalid("world batch exceeds u32".into()))?,
            u32::try_from(substep).map_err(|_| Error::Invalid("substep exceeds u32".into()))?,
            u32::from(record),
            d,
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn launch_substep_vjp(
    client: &Client,
    packed: &PackedForestModel,
    tape_buf: &Handle,
    friction: &Handle,
    com: &Handle,
    bar_qpos_out: &Handle,
    bar_qvel_out: &Handle,
    work: &Handle,
    mat_fb: &Handle,
    bar_qpos_in: &Handle,
    bar_qvel_in: &Handle,
    bar_ctrl_acc: &Handle,
    nw: usize,
    substep: usize,
) -> Result<()> {
    let d = packed.dims;
    let (grid, dim) = grid_warp(nw)?;
    let mat_len = if d.use_shared { 1 } else { nw * d.mat_stride };
    // SAFETY: Caller allocates all device handles to match `nw` and `packed.dims`.
    unsafe {
        k_forest_substep_vjp::launch_unchecked(
            client,
            grid,
            dim,
            buffer_u32(packed.model_u32.clone(), d.model_u32_len),
            buffer_f32(packed.model_f32.clone(), d.model_f32_len),
            buffer_f32(tape_buf.clone(), nw * d.substeps * d.tape_stride),
            buffer_f32(friction.clone(), nw),
            buffer_f32(com.clone(), nw * 3),
            buffer_f32(bar_qpos_out.clone(), nw * d.nq),
            buffer_f32(bar_qvel_out.clone(), nw * d.nv),
            buffer_f32(work.clone(), nw * d.work_stride),
            buffer_f32(mat_fb.clone(), mat_len),
            buffer_f32(bar_qpos_in.clone(), nw * d.nq),
            buffer_f32(bar_qvel_in.clone(), nw * d.nv),
            buffer_f32(bar_ctrl_acc.clone(), (nw * d.nu).max(1)),
            u32::try_from(nw).map_err(|_| Error::Invalid("world batch exceeds u32".into()))?,
            u32::try_from(substep).map_err(|_| Error::Invalid("substep exceeds u32".into()))?,
            d,
        );
    }
    Ok(())
}
