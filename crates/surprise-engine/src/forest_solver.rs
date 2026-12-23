//! Generic `#[comptime]`-specialized CubeCL Metal physics forward & analytical
//! reverse-mode adjoint kernels for arbitrary [`EngineModel`] / [`Layout`] robots.
//!
//! Launches 1 32-lane cooperative threadgroup per world (`CubeDim::new_1d(32)`),
//! holding the tree-sparse mass matrix `M(q)` / Cholesky factor `L` (from
//! `surprise-layout::SparsePattern`), Newton Hessian `H`, and DOF vectors in on-chip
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
use surprise_codegen::deduce_feature_flags;
use surprise_layout::Layout;
use surprise_model::{EngineModel, EqualityType, GeomType, JointType, TendonType};
use surprise_sim::{compute_body_invweight0, eval_kbimp};

use crate::math::{Quat, Vec3};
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
const GEOM_BOX_TERRAIN: u32 = 8;

fn geom_kind_tag(kind: GeomType) -> u32 {
    match kind {
        GeomType::Plane => GEOM_PLANE,
        GeomType::Sphere => GEOM_SPHERE,
        GeomType::Capsule => GEOM_CAPSULE,
        GeomType::Box => GEOM_BOX,
        GeomType::Cylinder => GEOM_CYLINDER,
        GeomType::Ellipsoid => GEOM_ELLIPSOID,
        GeomType::Mesh => GEOM_MESH,
        GeomType::Hfield => GEOM_HFIELD,
        GeomType::Sdf => GEOM_MESH,
        GeomType::BoxTerrain => GEOM_BOX_TERRAIN,
    }
}

/// Joint type numeric tags stored in `model_u32`.
const JTYPE_FREE: u32 = 0;
const JTYPE_HINGE: u32 = 1;
// Tag 2 is slide (handled via the fallthrough branch when d.has_slide is true).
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
    pub max_depth: usize,
    pub max_dof_depth: usize,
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
    pub has_slide: bool,
    pub has_ball: bool,
    pub has_jpos: bool,
    pub has_frictionloss: bool,
    pub has_plane_sphere: bool,
    pub has_plane_capsule: bool,
    pub has_plane_box: bool,
    pub has_plane_cylinder: bool,
    pub has_sphere_sphere: bool,
    pub has_sphere_capsule: bool,
    pub has_capsule_capsule: bool,
    pub has_sphere_box: bool,
    pub has_sphere_cylinder: bool,
    pub has_ellipsoid: bool,
    pub has_mesh: bool,
    pub has_hfield: bool,
    pub has_box_terrain: bool,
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
    pub work_fwd_stride: usize,
    pub work_vjp_stride: usize,
    pub mat_stride: usize,
    pub use_shared: bool,
    pub sh_len: usize,
    pub sh_len_step_pre: usize,
    pub sh_len_vjp_pre: usize,
    pub sh_len_vjp_post: usize,
    pub sh_len_vjp_rnea: usize,
    pub use_rnea_shared: bool,
    pub r_cacc: usize,
    pub r_cfrc: usize,
    pub r_bar_cfrc: usize,
    pub r_bar_cacc: usize,
    pub r_bar_cvel: usize,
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
    pub u_sp_csr_map: usize,
    pub u_level_ptr: usize,
    pub u_level_bodies: usize,
    pub u_child_ptr: usize,
    pub u_child_ids: usize,
    pub u_dof_lvl_ptr: usize,
    pub u_dof_lvl_ids: usize,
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
    pub u_bt_meta: usize,
    pub u_bt_cell_ptr: usize,
    pub u_bt_cell_boxes: usize,
    pub u_eq_meta: usize,
    pub u_tendon_meta: usize,
    pub u_tendon_item_id: usize,
    pub u_xact_meta: usize,

    // Offsets into `model_f32`.
    pub f_pos: usize,
    pub f_quat: usize,
    pub f_axis: usize,
    pub f_jpos: usize,
    pub f_ipos: usize,
    pub f_iquat: usize,
    pub f_mass: usize,
    pub f_inert: usize,
    pub f_gravcomp: usize,
    pub f_body_invw: usize,
    pub f_armature: usize,
    pub f_damping: usize,
    pub f_dof_invw: usize,
    pub f_floss: usize,
    pub f_floss_b: usize,
    pub f_floss_dw: usize,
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
    pub f_bt_hdr: usize,
    pub f_bt_boxes: usize,
    pub f_eq_data: usize,
    pub f_eq_solref: usize,
    pub f_eq_solimp: usize,
    pub f_tendon_prm: usize,
    pub f_tendon_item_f: usize,
    pub f_xact_prm: usize,
    pub f_opts: usize, // [gx, gy, gz, dt, impratio, noslip_tol]

    // Offsets into on-chip `Shared<[f32]>` (or `work + w_mat_fallback` when `nv > 64`).
    pub m_sp_mass: usize,  // nnz
    pub m_sp_chol: usize,  // nnz
    pub m_hess: usize,     // nv * (nv + 1) / 2 (packed lower-triangular H and in-place L_H)
    pub m_qacc: usize,     // nv
    pub m_qacc_sm: usize,  // nv
    pub m_qacc_con: usize, // nv
    pub m_rhs: usize,      // nv
    pub m_grad: usize,     // nv
    pub m_dir: usize,      // nv
    pub m_q_cur: usize,    // nq (current substep qpos in Shared)
    pub m_v_cur: usize,    // nv (current substep qvel in Shared)
    pub m_row_buf: usize,  // nv (cached active Jacobian row in Shared)
    pub m_scan: usize,     // 32 (32-lane prefix-sum scan buffer)
    pub m_aux: usize,      // 32 scalars (broadcasts: nrow, inv_diag, etc.)
    pub m_wdir: usize,     // nv (Newton M*(qacc-qacc_sm); aliased as m_bias in k_pre)
    pub m_bias: usize,     // nv (aliased to m_wdir)

    // Offsets into per-world device scratch `work: &mut [f32]`.
    pub w_xpos: usize,            // nb * 3
    pub w_xquat: usize,           // nb * 4
    pub w_xipos: usize,           // nb * 3
    pub w_ximat: usize,           // nb * 9
    pub w_cvel: usize,            // nb * 6
    pub w_cdof: usize,            // nv * 6
    pub w_cdof_dot: usize,        // nv * 6
    pub w_cinert: usize,          // nb * 10 ([Ixx, Iyy, Izz, Ixy, Ixz, Iyz, hx, hy, hz, m])
    pub w_crb: usize,             // nb * 10
    pub w_cacc: usize,            // nb * 6
    pub w_cfrc: usize,            // nb * 6
    pub w_gpos: usize,            // ngeom * 3
    pub w_gmat: usize,            // ngeom * 9
    pub w_con_pos: usize,         // max_con * 3
    pub w_con_norm: usize,        // max_con * 3
    pub w_con_t1: usize,          // max_con * 3
    pub w_con_t2: usize,          // max_con * 3
    pub w_con_dist: usize,        // max_con
    pub w_con_meta: usize,        // max_con * 4
    pub w_row_j: usize,           // max_rows * nv
    pub w_row_aref: usize,        // max_rows
    pub w_row_d: usize,           // max_rows
    pub w_row_bilat: usize,       // max_rows (1.0 = bilateral equality, 0.0 = unilateral)
    pub w_row_meta: usize,        // max_rows * 6
    pub w_row_aux: usize,         // max_rows * 2
    pub w_row_act: usize,         // max_rows (previous Newton active-set flags)
    pub w_floss_act: usize,       // nv when has_frictionloss else 1
    pub w_ec_j: usize,            // max_ec * 3 * nv
    pub w_ec_meta: usize,         // max_ec * 6 ([aref0, aref1, aref2, d0, mu1, mu2])
    pub w_ec_aux: usize,          // max_ec * 6 ([rb0..2, dr0..2])
    pub w_ec_ci: usize,           // max_ec (contact index ci for elliptic contacts)
    pub w_t_j: usize,             // nv (scratch tendon Jacobian)
    pub w_handoff_mass: usize,    // nnz (M_sp handoff k_pre -> k_post)
    pub w_handoff_chol: usize,    // nnz when has_noslip else 1
    pub w_handoff_qacc_sm: usize, // nv (qacc_smooth handoff k_pre -> k_post)
    pub w_handoff_aux: usize,     // 4 ([nrow, nec, 0, 0])
    // Extra adjoint scratch (allocated only in VJP `work_vjp_stride`):
    pub w_dir: usize,      // nv
    pub w_qacc: usize,     // nv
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
        let has_slide = model
            .joints
            .iter()
            .any(|j| matches!(j.kind, JointType::Slide));
        let has_ball = flags.has_ball;
        let mut has_plane_sphere = false;
        let mut has_plane_capsule = false;
        let mut has_plane_box = false;
        let mut has_plane_cylinder = false;
        let mut has_sphere_sphere = false;
        let mut has_sphere_capsule = false;
        let mut has_capsule_capsule = false;
        let mut has_sphere_box = false;
        let mut has_sphere_cylinder = false;
        for pair in &model.pairs {
            let k1 = geom_kind_tag(model.geoms[pair.geom1].kind);
            let k2 = geom_kind_tag(model.geoms[pair.geom2].kind);
            let (a, b) = if k1 <= k2 { (k1, k2) } else { (k2, k1) };
            match (a, b) {
                (GEOM_PLANE, GEOM_SPHERE) => has_plane_sphere = true,
                (GEOM_PLANE, GEOM_CAPSULE) => has_plane_capsule = true,
                (GEOM_PLANE, GEOM_BOX) => has_plane_box = true,
                (GEOM_PLANE, GEOM_CYLINDER) => has_plane_cylinder = true,
                (GEOM_SPHERE, GEOM_SPHERE) => has_sphere_sphere = true,
                (GEOM_SPHERE, GEOM_CAPSULE) => has_sphere_capsule = true,
                (GEOM_CAPSULE, GEOM_CAPSULE | GEOM_CYLINDER) => has_capsule_capsule = true,
                (GEOM_SPHERE, GEOM_BOX) => has_sphere_box = true,
                (GEOM_SPHERE, GEOM_CYLINDER) => has_sphere_cylinder = true,
                _ => {}
            }
        }
        let has_ellipsoid = flags.has_plane_ellipsoid || flags.has_ellipsoid_pair;
        let has_mesh = flags.has_plane_mesh || flags.has_convex_pair;
        let has_hfield = flags.has_hfield;
        let has_box_terrain = flags.has_box_terrain;
        let has_elliptic_cone = flags.has_elliptic_cone;
        let has_noslip = flags.has_noslip;
        let has_equality = flags.has_equality;
        let has_tendon = flags.has_tendon;
        let has_muscle = flags.has_muscle;
        let neq = model.equalities.len();
        let ntendon = model.tendons.len();
        let noslip_iterations = model.options.noslip_iterations.max(0) as usize;

        let max_con = (npair * 2).clamp(16, 64);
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

        // Pack exact tree-Cholesky sparsity pattern (`surprise-layout::SparsePattern`).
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

        // Symmetric CSR index table for `nv <= 64` 32-lane register-resident sparse Cholesky solve:
        // lower `(i, j)` (`i > j`) and upper `(j, i)` (`j < i`) both store `csr_idx(i, j)` so both
        // `L^T y = rhs` and `L x = z` perform O(1) coalesced lane reads with zero Shared writes.
        let u_sp_csr_map = u.len();
        if nv <= 64 {
            let mut sp_map = vec![NONE_U32; nv * nv];
            for i in 0..nv {
                let rs = sparse.row_ptr[i];
                let re = sparse.row_ptr[i + 1];
                for p in rs..re {
                    let j = sparse.col_ind[p];
                    sp_map[i * nv + j] = p as u32;
                    sp_map[j * nv + i] = p as u32;
                }
            }
            u.extend_from_slice(&sp_map);
        } else {
            u.push(NONE_U32);
        }

        // Pack body depth levels and child adjacency for lock-free 32-lane tree sweeps.
        let depths = layout.topology.depths();
        let max_depth = depths.iter().copied().max().unwrap_or(0);
        let mut level_buckets: Vec<Vec<u32>> = vec![Vec::new(); max_depth + 1];
        for (b, &dep) in depths.iter().enumerate() {
            level_buckets[dep].push(b as u32);
        }
        let mut level_ptr = Vec::with_capacity(max_depth + 2);
        let mut level_bodies = Vec::with_capacity(nb);
        level_ptr.push(0u32);
        for bucket in &level_buckets {
            level_bodies.extend_from_slice(bucket);
            level_ptr.push(level_bodies.len() as u32);
        }
        let u_level_ptr = u.len();
        u.extend_from_slice(&level_ptr);
        let u_level_bodies = u.len();
        u.extend_from_slice(&level_bodies);

        let parents = layout.topology.parents();
        let mut child_buckets: Vec<Vec<u32>> = vec![Vec::new(); nb];
        for b in 1..nb {
            child_buckets[parents[b]].push(b as u32);
        }
        let mut child_ptr = Vec::with_capacity(nb + 1);
        let mut child_ids = Vec::with_capacity(nb);
        child_ptr.push(0u32);
        for bucket in &child_buckets {
            child_ids.extend_from_slice(bucket);
            child_ptr.push(child_ids.len() as u32);
        }
        if child_ids.is_empty() {
            child_ids.push(0);
        }
        let u_child_ptr = u.len();
        u.extend_from_slice(&child_ptr);
        let u_child_ids = u.len();
        u.extend_from_slice(&child_ids);

        // Pack DOF depth levels (`depth = row_len - 1`) for parallel tree-sparse L^T D L solves.
        let mut dof_depths = Vec::with_capacity(nv);
        for i in 0..nv {
            let row_len = sparse.row_ptr[i + 1] - sparse.row_ptr[i];
            dof_depths.push(row_len.saturating_sub(1));
        }
        let max_dof_depth = dof_depths.iter().copied().max().unwrap_or(0);
        let mut dof_buckets: Vec<Vec<u32>> = vec![Vec::new(); max_dof_depth + 1];
        for (i, &dep) in dof_depths.iter().enumerate() {
            dof_buckets[dep].push(i as u32);
        }
        let mut dof_lvl_ptr = Vec::with_capacity(max_dof_depth + 2);
        let mut dof_lvl_ids = Vec::with_capacity(nv);
        dof_lvl_ptr.push(0u32);
        for bucket in &dof_buckets {
            dof_lvl_ids.extend_from_slice(bucket);
            dof_lvl_ptr.push(dof_lvl_ids.len() as u32);
        }
        if dof_lvl_ids.is_empty() {
            dof_lvl_ids.push(0);
        }
        let u_dof_lvl_ptr = u.len();
        u.extend_from_slice(&dof_lvl_ptr);
        let u_dof_lvl_ids = u.len();
        u.extend_from_slice(&dof_lvl_ids);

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
            GeomType::BoxTerrain => GEOM_BOX_TERRAIN,
            _ => 99,
        }));
        let u_geom_dataid = u.len();
        u.extend(
            model
                .geoms
                .iter()
                .map(|g| u32::try_from(g.dataid).unwrap_or(NONE_U32)),
        );

        // Sort collision pairs by normalized `(min(k1, k2), max(k1, k2))` so each 32-lane
        // narrowphase wave processes homogeneous geometry pairs without SIMD branch divergence.
        let mut sorted_pair_order: Vec<usize> = (0..model.pairs.len()).collect();
        sorted_pair_order.sort_by_key(|&idx| {
            let p = &model.pairs[idx];
            let k1 = model
                .geoms
                .get(p.geom1)
                .map_or(99u32, |g| geom_kind_tag(g.kind));
            let k2 = model
                .geoms
                .get(p.geom2)
                .map_or(99u32, |g| geom_kind_tag(g.kind));
            (k1.min(k2), k1.max(k2), k1, idx)
        });
        let sorted_pairs: Vec<&_> = sorted_pair_order
            .iter()
            .map(|&idx| &model.pairs[idx])
            .collect();

        let u_pair_g1 = u.len();
        u.extend(sorted_pairs.iter().map(|p| p.geom1 as u32));
        let u_pair_g2 = u.len();
        u.extend(sorted_pairs.iter().map(|p| p.geom2 as u32));
        let u_pair_dim = u.len();
        u.extend(sorted_pairs.iter().map(|p| p.dim.max(1) as u32));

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

        let mut bt_meta: Vec<u32> = Vec::new();
        let mut bt_cell_ptr: Vec<u32> = Vec::new();
        let mut bt_cell_boxes: Vec<u32> = Vec::new();
        let mut bt_hdr: Vec<f32> = Vec::new();
        let mut bt_boxes: Vec<f32> = Vec::new();
        for bt in &model.box_terrains {
            let cell_ptr_off = bt_cell_ptr.len() as u32;
            let cell_boxes_off = bt_cell_boxes.len() as u32;
            let boxes_f32_off = bt_boxes.len() as u32;
            bt_meta.extend_from_slice(&[
                bt.nx as u32,
                bt.ny as u32,
                cell_ptr_off,
                cell_boxes_off,
                boxes_f32_off,
                bt.boxes.len() as u32,
            ]);
            bt_cell_ptr.extend_from_slice(&bt.cell_ptr);
            bt_cell_boxes.extend_from_slice(&bt.cell_boxes);
            let inv_cs = if bt.cell_size.is_finite() && bt.cell_size > 1e-6 {
                1.0 / bt.cell_size
            } else {
                2.0
            };
            bt_hdr.extend_from_slice(&[
                bt.origin_xy[0] as f32,
                bt.origin_xy[1] as f32,
                inv_cs as f32,
                bt.base_z as f32,
            ]);
            for b in &bt.boxes {
                for &v in b {
                    bt_boxes.push(v as f32);
                }
            }
        }
        if bt_meta.is_empty() {
            bt_meta.extend_from_slice(&[0; 6]);
            bt_hdr.extend_from_slice(&[0.0, 0.0, 1.0, 0.0]);
        }
        if bt_cell_ptr.is_empty() {
            bt_cell_ptr.extend_from_slice(&[0, 0]);
        }
        if bt_cell_boxes.is_empty() {
            bt_cell_boxes.push(0);
        }
        if bt_boxes.is_empty() {
            bt_boxes.extend_from_slice(&[0.0; 6]);
        }
        let u_bt_meta = u.len();
        u.extend_from_slice(&bt_meta);
        let u_bt_cell_ptr = u.len();
        u.extend_from_slice(&bt_cell_ptr);
        let u_bt_cell_boxes = u.len();
        u.extend_from_slice(&bt_cell_boxes);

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
        let mut jpos_buf = vec![0.0f32; nb * 3];
        let mut has_jpos = false;
        for (b, info) in model.bodies.iter().enumerate().skip(1) {
            if let Some(j) = model.joints.get(info.jntadr)
                && matches!(j.kind, JointType::Hinge | JointType::Ball)
            {
                for k in 0..3 {
                    let v = j.pos[k] as f32;
                    jpos_buf[b * 3 + k] = v;
                    if v.abs() > 1e-12 {
                        has_jpos = true;
                    }
                }
            }
        }
        let f_jpos = f.len();
        if has_jpos {
            f.extend_from_slice(&jpos_buf);
        } else {
            f.push(0.0);
        }
        let has_frictionloss = (model.options.disableflags & (1 << 2)) == 0
            && model.dofs.iter().any(|dof| dof.frictionloss > 0.0);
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
        let dt_f64 = model.options.timestep;
        let refsafe = (model.options.disableflags & (1 << 11)) == 0;
        let mut floss_buf = Vec::new();
        let mut floss_b_buf = Vec::new();
        let mut floss_dw_buf = Vec::new();
        if has_frictionloss {
            for dof in &model.dofs {
                if dof.frictionloss > 0.0 {
                    let (_, b, imp) = eval_kbimp(dof.solref, dof.solimp, 0.0, dt_f64, refsafe);
                    let iw = dof.invweight0[0].max(1e-12);
                    let r = (iw * (1.0 - imp) / imp).max(1e-15);
                    floss_buf.push(dof.frictionloss as f32);
                    floss_b_buf.push(b as f32);
                    floss_dw_buf.push((1.0 / r) as f32);
                } else {
                    floss_buf.push(0.0);
                    floss_b_buf.push(0.0);
                    floss_dw_buf.push(1.0);
                }
            }
        } else {
            floss_buf.push(0.0);
            floss_b_buf.push(0.0);
            floss_dw_buf.push(1.0);
        }
        let f_floss = f.len();
        f.extend_from_slice(&floss_buf);
        let f_floss_b = f.len();
        f.extend_from_slice(&floss_b_buf);
        let f_floss_dw = f.len();
        f.extend_from_slice(&floss_dw_buf);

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
        for p in &sorted_pairs {
            f.push(p.friction[0] as f32);
            f.push(p.friction[1] as f32);
        }
        let f_pair_solref = f.len();
        for p in &sorted_pairs {
            f.push(p.solref[0] as f32);
            f.push(p.solref[1] as f32);
        }
        let f_pair_solimp = f.len();
        for p in &sorted_pairs {
            for &s in &p.solimp {
                f.push(s as f32);
            }
        }
        let f_pair_margin = f.len();
        f.extend(sorted_pairs.iter().map(|p| p.margin as f32));
        let f_pair_gap = f.len();
        f.extend(sorted_pairs.iter().map(|p| p.gap as f32));

        let f_mesh_verts = f.len();
        f.extend_from_slice(&mesh_verts);
        let f_hf_size = f.len();
        f.extend_from_slice(&hf_size);
        let f_hf_data = f.len();
        f.extend_from_slice(&hf_data);
        let f_bt_hdr = f.len();
        f.extend_from_slice(&bt_hdr);
        let f_bt_boxes = f.len();
        f.extend_from_slice(&bt_boxes);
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

        // Compute hot matrix/vector scratch layout (lives in on-chip Shared<[f32]> when nv <= 64).
        // Ordered by kernel stage so each kernel allocates only the Shared prefix it touches,
        // keeping every stage below Apple GPU threadgroup memory occupancy cliffs:
        //   - For G1 (`nv=35, nnz=341, hess=630, !has_noslip, !has_tendon`):
        //       `m_q_cur` aliases the unused upper tail of `m_hess` (`m_hess[chol_len..]`),
        //       `m_qacc_sm` aliases `m_wdir` (`m_bias`), `m_qacc_con` aliases `m_dir` (VJP) or
        //       `m_wdir` (step_post), and `floss_act` lives in 2 lane registers (`nv <= 64`).
        //       Result: `sh_len_step_pre = sh_len_vjp_pre = 3,308 B` (8 TG/core on M5) and
        //       `sh_len = sh_len_vjp_post = 4,600 B <= 4,608 B` (7 TG/core on M5!).
        let mut ms = 0usize;
        let mut alloc_m = |len: usize| -> usize {
            let at = ms;
            ms += len;
            at
        };
        let m_sp_mass = alloc_m(nnz.max(1));
        let m_v_cur = alloc_m(nv.max(1));
        let m_rhs = alloc_m(nv.max(32));
        // `m_scan` (32 f32) is only used inside `detect_and_build_constraints` (after `m_rhs` is
        // consumed by `sparse_chol_solve_32` in `k_step_pre`, and unused in `k_vjp_pre`).
        let m_scan = m_rhs;
        let m_aux = alloc_m(4);
        let m_wdir = alloc_m(nv.max(1));
        let m_bias = m_wdir;
        // `m_qacc_sm` is only written after `m_bias` is consumed in `k_step_pre`, never used in
        // `k_step_post`, and holds `lam2` in `k_vjp_post` (where `m_wdir` is unused).
        let m_qacc_sm = m_wdir;
        let hess_len = ((nv * (nv + 1)) / 2).max(1);
        let chol_len = nnz.max(1);
        let m_sp_chol = alloc_m(chol_len);
        let alias_q_in_hess = !has_tendon && !has_noslip && hess_len >= chol_len + nq.max(1);
        let m_hess = if has_noslip {
            alloc_m(hess_len)
        } else {
            if hess_len > chol_len {
                let _ = alloc_m(hess_len - chol_len);
            }
            m_sp_chol
        };
        let m_qacc = alloc_m(nv);
        let m_dir = alloc_m(nv);
        // In `k_vjp_post`, `m_dir` is unused so `m_qacc_con` aliases `m_dir`.
        // In `k_step_post`, `qacc_con` (warm start / post-Newton) uses `m_wdir`.
        let m_qacc_con = m_dir;
        // For `nv <= 64 && !has_noslip`, `m_row_buf` and `m_grad` are disjoint from `m_rhs`.
        let m_row_buf = if nv <= 64 && !has_noslip {
            m_rhs
        } else {
            alloc_m(nv.max(32))
        };
        let m_grad = if !has_noslip { m_rhs } else { alloc_m(nv) };
        let m_q_cur = if alias_q_in_hess {
            m_sp_chol + chol_len
        } else {
            alloc_m(nq.max(1))
        };

        let sh_step_pre_ms = if alias_q_in_hess {
            m_q_cur + nq.max(1)
        } else {
            ms
        };
        let sh_vjp_pre_ms = sh_step_pre_ms;
        let sh_vjp_post_ms = ms;
        let r_base = nv.max(32);
        let nb6 = nb * 6;
        let r_cacc = r_base;
        let r_cfrc = r_cacc + nb6;
        let r_bar_cfrc = r_cfrc + nb6;
        let r_bar_cacc = r_bar_cfrc + nb6;
        let r_bar_cvel = r_bar_cacc + nb6;
        let rnea_sh_total = r_bar_cvel + nb6;

        let use_shared = nv <= 64 && ms <= 4096;
        // Promote all 5 hot body-6 RNEA scratch arrays into Shared when total stays <= 4,096 B
        // (Apple M5 8 TG/core maximum occupancy bucket: 3,860 B for G1!).
        let use_rnea_shared = use_shared && !has_tendon && rnea_sh_total <= 1024;
        let sh_vjp_rnea_ms = if use_rnea_shared {
            rnea_sh_total
        } else if has_tendon {
            ms
        } else {
            nv.max(32)
        };
        let sh_len = if use_shared { ms } else { 32 };
        let sh_len_step_pre = if use_shared { sh_step_pre_ms } else { 32 };
        let sh_len_vjp_pre = if use_shared { sh_vjp_pre_ms } else { 32 };
        let sh_len_vjp_post = if use_shared { sh_vjp_post_ms } else { 32 };
        let sh_len_vjp_rnea = if use_shared { sh_vjp_rnea_ms } else { 32 };

        // Compute per-world device scratch offsets (split forward vs VJP stride so forward
        // never allocates or touches the 12 adjoint-only buffers).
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
        let w_cinert = alloc(nb * 10);
        let w_crb = alloc(nb * 10);
        let w_cacc = alloc(nb * 6);
        let w_cfrc = alloc(nb * 6);
        let w_gpos = alloc(ngeom.max(1) * 3);
        let w_gmat = alloc(ngeom.max(1) * 9);
        let w_con_pos = alloc(max_con * 3);
        let w_con_norm = alloc(max_con * 3);
        let w_con_t1 = alloc(max_con * 3);
        let w_con_t2 = alloc(max_con * 3);
        let w_con_dist = alloc(max_con);
        let w_con_meta = alloc(max_con * 4);
        let w_row_j = alloc((max_rows * nv).max(1280));
        let w_row_aref = alloc(max_rows);
        let w_row_d = alloc(max_rows);
        let w_row_bilat = alloc(max_rows);
        let w_row_meta = alloc(max_rows * 6);
        let w_row_aux = alloc(max_rows * 2);
        let w_row_act = alloc(max_rows);
        let w_floss_act = alloc(if has_frictionloss { nv } else { 1 });
        let w_ec_j = alloc((max_ec * 3 * nv).max(1));
        let w_ec_meta = alloc((max_ec * 6).max(1));
        let w_ec_aux = alloc((max_ec * 6).max(1));
        let w_ec_ci = alloc(max_ec.max(1));
        let w_t_j = alloc(if has_tendon { nv } else { 1 });
        let w_handoff_mass = alloc(nnz.max(1));
        let w_handoff_chol = alloc(if has_noslip { nnz.max(1) } else { 1 });
        let w_handoff_qacc_sm = alloc(nv);
        let w_handoff_aux = alloc(4);
        let work_fwd_stride = alloc(0);
        let w_dir = alloc(nv);
        let w_qacc = alloc(nv);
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
        let work_vjp_stride = ws;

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
            max_depth,
            max_dof_depth,
            ngeom,
            npair,
            max_con,
            max_rows,
            max_ec,
            neq,
            ntendon,
            n_extra_act,
            noslip_iterations,
            has_slide,
            has_ball,
            has_jpos,
            has_frictionloss,
            has_plane_sphere,
            has_plane_capsule,
            has_plane_box,
            has_plane_cylinder,
            has_sphere_sphere,
            has_sphere_capsule,
            has_capsule_capsule,
            has_sphere_box,
            has_sphere_cylinder,
            has_ellipsoid,
            has_mesh,
            has_hfield,
            has_box_terrain,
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
            work_fwd_stride,
            work_vjp_stride,
            mat_stride: ms,
            use_shared,
            sh_len,
            sh_len_step_pre,
            sh_len_vjp_pre,
            sh_len_vjp_post,
            sh_len_vjp_rnea,
            use_rnea_shared,
            r_cacc,
            r_cfrc,
            r_bar_cfrc,
            r_bar_cacc,
            r_bar_cvel,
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
            u_sp_csr_map,
            u_level_ptr,
            u_level_bodies,
            u_child_ptr,
            u_child_ids,
            u_dof_lvl_ptr,
            u_dof_lvl_ids,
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
            u_bt_meta,
            u_bt_cell_ptr,
            u_bt_cell_boxes,
            u_eq_meta,
            u_tendon_meta,
            u_tendon_item_id,
            u_xact_meta,
            f_pos,
            f_quat,
            f_axis,
            f_jpos,
            f_ipos,
            f_iquat,
            f_mass,
            f_inert,
            f_gravcomp,
            f_body_invw,
            f_armature,
            f_damping,
            f_dof_invw,
            f_floss,
            f_floss_b,
            f_floss_dw,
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
            f_bt_hdr,
            f_bt_boxes,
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
            m_q_cur,
            m_v_cur,
            m_row_buf,
            m_scan,
            m_aux,
            m_wdir,
            m_bias,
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
            w_row_act,
            w_floss_act,
            w_ec_j,
            w_ec_meta,
            w_ec_aux,
            w_ec_ci,
            w_t_j,
            w_handoff_mass,
            w_handoff_chol,
            w_handoff_qacc_sm,
            w_handoff_aux,
            w_qacc,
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
/// over CSR lower triangle (`surprise-layout::SparsePattern`) in on-chip `Shared<[f32]>`.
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
    if src_at != dst_at {
        let mut p = lane;
        while p < d.nnz {
            mat[dst_at + p] = mat[src_at + p];
            p += 32;
        }
        sync_cube();
    }
    let mut step = 0usize;
    while step < d.nv {
        let i = d.nv - 1 - step;
        let rs = model_u[d.u_sp_row_ptr + i] as usize;
        let diag_idx = (model_u[d.u_sp_row_ptr + i + 1] as usize) - 1;
        let di = max(mat[dst_at + diag_idx], 1e-12f32);
        if lane == 0 {
            mat[dst_at + diag_idx] = di;
        }
        if rs < diag_idx {
            let inv_di = 1.0f32 / di;
            // Every ancestor `j = col_ind[p]` in `rs..diag_idx` is distinct, so
            // lanes update completely disjoint ancestor rows `js..je` with zero conflicts.
            let mut p = rs + lane;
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
                p += 32;
            }
            sync_cube();
            // Scale row `i` in-place; subsequent iterations `i' < i` never read row `i`,
            // so a single barrier after the loop suffices.
            let mut p = rs + lane;
            while p < diag_idx {
                mat[dst_at + p] = mat[dst_at + p] * inv_di;
                p += 32;
            }
        }
        step += 1;
    }
    sync_cube();
}

/// Exact `O(nnz)` 32-lane tree `L^T D L x = rhs` solve (`mj_solveM`)
/// using the CSR leaves-first factor produced by [`sparse_chol_factor_32`].
///
/// For `nv <= 64` (1 register per lane when `nv <= 32`, 2 registers when `32 < nv <= 64`),
/// the solution vector stays resident in registers across all 3 passes and communicates
/// via 1-cycle uniform `plane_shuffle`, collapsing `2 * max_dof_depth + 2` barriers down to 1.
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
    if d.nv <= 32usize {
        let mut y0 = 0.0f32;
        let mut inv_d0 = 0.0f32;
        if lane < d.nv {
            y0 = mat[rhs_at + lane];
            let diag0 = (model_u[d.u_sp_row_ptr + lane + 1] as usize) - 1;
            inv_d0 = 1.0f32 / mat[chol_at + diag0];
        }
        // 1. Solve L^T y = rhs (leaves-to-root, uniform across all 32 lanes, 0 barriers).
        let mut step = 0usize;
        while step < d.nv {
            let i = d.nv - 1 - step;
            let rs = model_u[d.u_sp_row_ptr + i] as usize;
            let diag_i = (model_u[d.u_sp_row_ptr + i + 1] as usize) - 1;
            if rs < diag_i {
                let yi = plane_shuffle(y0, i as u32);
                if lane < i {
                    let p = model_u[d.u_sp_csr_map + i * d.nv + lane];
                    if p != NONE_U32 {
                        y0 -= mat[chol_at + (p as usize)] * yi;
                    }
                }
            }
            step += 1;
        }
        // 2. Solve D z = y (register-only, 0 barriers).
        y0 *= inv_d0;
        // 3. Solve L x = z (root-to-leaves, uniform across all 32 lanes, 0 barriers).
        let mut j = 0usize;
        while j < d.nv {
            if model_u[d.u_sp_desc_ptr + j] < model_u[d.u_sp_desc_ptr + j + 1] {
                let xj = plane_shuffle(y0, j as u32);
                if lane > j && lane < d.nv {
                    let p = model_u[d.u_sp_csr_map + j * d.nv + lane];
                    if p != NONE_U32 {
                        y0 -= mat[chol_at + (p as usize)] * xj;
                    }
                }
            }
            j += 1;
        }
        if lane < d.nv {
            mat[out_at + lane] = y0;
        }
        sync_cube();
    } else if d.nv <= 64usize {
        let lane1 = lane + 32usize;
        let mut y0 = mat[rhs_at + lane];
        let diag0 = (model_u[d.u_sp_row_ptr + lane + 1] as usize) - 1;
        let inv_d0 = 1.0f32 / mat[chol_at + diag0];
        let mut y1 = 0.0f32;
        let mut inv_d1 = 0.0f32;
        if lane1 < d.nv {
            y1 = mat[rhs_at + lane1];
            let diag1 = (model_u[d.u_sp_row_ptr + lane1 + 1] as usize) - 1;
            inv_d1 = 1.0f32 / mat[chol_at + diag1];
        }
        // 1a. L^T y = rhs for upper block i = nv-1..32.
        let hi_cnt = d.nv - 32usize;
        let mut step = 0usize;
        while step < hi_cnt {
            let i = d.nv - 1 - step;
            let rs = model_u[d.u_sp_row_ptr + i] as usize;
            let diag_i = (model_u[d.u_sp_row_ptr + i + 1] as usize) - 1;
            if rs < diag_i {
                let yi = plane_shuffle(y1, (i - 32usize) as u32);
                let row_off = d.u_sp_csr_map + i * d.nv;
                let p0 = model_u[row_off + lane];
                if p0 != NONE_U32 {
                    y0 -= mat[chol_at + (p0 as usize)] * yi;
                }
                if lane1 < i {
                    let p1 = model_u[row_off + lane1];
                    if p1 != NONE_U32 {
                        y1 -= mat[chol_at + (p1 as usize)] * yi;
                    }
                }
            }
            step += 1;
        }
        // 1b. L^T y = rhs for lower block i = 31..0 (y1 is untouched since lane1 >= 32 > i).
        let mut step = 0usize;
        while step < 32usize {
            let i = 31usize - step;
            let rs = model_u[d.u_sp_row_ptr + i] as usize;
            let diag_i = (model_u[d.u_sp_row_ptr + i + 1] as usize) - 1;
            if rs < diag_i {
                let yi = plane_shuffle(y0, i as u32);
                if lane < i {
                    let p0 = model_u[d.u_sp_csr_map + i * d.nv + lane];
                    if p0 != NONE_U32 {
                        y0 -= mat[chol_at + (p0 as usize)] * yi;
                    }
                }
            }
            step += 1;
        }
        // 2. Solve D z = y.
        y0 *= inv_d0;
        y1 *= inv_d1;
        // 3a. L x = z for lower block j = 0..32.
        let mut j = 0usize;
        while j < 32usize {
            if model_u[d.u_sp_desc_ptr + j] < model_u[d.u_sp_desc_ptr + j + 1] {
                let xj = plane_shuffle(y0, j as u32);
                let row_off = d.u_sp_csr_map + j * d.nv;
                if lane > j {
                    let p0 = model_u[row_off + lane];
                    if p0 != NONE_U32 {
                        y0 -= mat[chol_at + (p0 as usize)] * xj;
                    }
                }
                if lane1 < d.nv {
                    let p1 = model_u[row_off + lane1];
                    if p1 != NONE_U32 {
                        y1 -= mat[chol_at + (p1 as usize)] * xj;
                    }
                }
            }
            j += 1;
        }
        // 3b. L x = z for upper block j = 32..nv (y0 is untouched since lane < 32 <= j).
        let mut j = 32usize;
        while j < d.nv {
            if model_u[d.u_sp_desc_ptr + j] < model_u[d.u_sp_desc_ptr + j + 1] {
                let xj = plane_shuffle(y1, (j - 32usize) as u32);
                if lane1 > j && lane1 < d.nv {
                    let p1 = model_u[d.u_sp_csr_map + j * d.nv + lane1];
                    if p1 != NONE_U32 {
                        y1 -= mat[chol_at + (p1 as usize)] * xj;
                    }
                }
            }
            j += 1;
        }
        mat[out_at + lane] = y0;
        if lane1 < d.nv {
            mat[out_at + lane1] = y1;
        }
        sync_cube();
    } else {
        let mut i = lane;
        while i < d.nv {
            mat[out_at + i] = mat[rhs_at + i];
            i += 32;
        }
        sync_cube();
        // 1. Solve L^T y = rhs (level-by-level leaves-to-root).
        let mut step = 1usize;
        while step <= d.max_dof_depth {
            let lv = d.max_dof_depth - step;
            let ls = model_u[d.u_dof_lvl_ptr + lv] as usize;
            let le = model_u[d.u_dof_lvl_ptr + lv + 1] as usize;
            let mut idx = ls + lane;
            while idx < le {
                let j = model_u[d.u_dof_lvl_ids + idx] as usize;
                let ds = model_u[d.u_sp_desc_ptr + j] as usize;
                let de = model_u[d.u_sp_desc_ptr + j + 1] as usize;
                let mut yj = mat[out_at + j];
                let mut q = ds;
                while q < de {
                    let desc = model_u[d.u_sp_desc_ind + q] as usize;
                    let csr = model_u[d.u_sp_desc_csr + q] as usize;
                    yj -= mat[chol_at + csr] * mat[out_at + desc];
                    q += 1;
                }
                mat[out_at + j] = yj;
                idx += 32;
            }
            sync_cube();
            step += 1;
        }
        // 2. Solve D z = y.
        let mut i = lane;
        while i < d.nv {
            let diag_idx = (model_u[d.u_sp_row_ptr + i + 1] as usize) - 1;
            mat[out_at + i] = mat[out_at + i] / mat[chol_at + diag_idx];
            i += 32;
        }
        sync_cube();
        // 3. Solve L x = z (level-by-level root-to-leaves).
        let mut lv = 1usize;
        while lv <= d.max_dof_depth {
            let ls = model_u[d.u_dof_lvl_ptr + lv] as usize;
            let le = model_u[d.u_dof_lvl_ptr + lv + 1] as usize;
            let mut idx = ls + lane;
            while idx < le {
                let i = model_u[d.u_dof_lvl_ids + idx] as usize;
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
                idx += 32;
            }
            sync_cube();
            lv += 1;
        }
    }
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

/// 32-lane parallel scatter of symmetric tree-sparse `M_sp` into packed
/// lower-triangular `H` (`nv * (nv + 1) / 2`), zeroing all other entries of `H`.
#[cube]
fn scatter_sparse_to_hess_32(
    model_u: &[u32],
    mat: &mut [f32],
    sp_at: usize,
    h_at: usize,
    lane: usize,
    #[comptime] d: ForestDims,
) {
    let total = (d.nv * (d.nv + 1)) >> 1usize;
    let mut idx = lane;
    while idx < total {
        mat[h_at + idx] = 0.0f32;
        idx += 32;
    }
    sync_cube();
    let mut i = lane;
    while i < d.nv {
        let row_i = (i * (i + 1)) >> 1usize;
        let rs = model_u[d.u_sp_row_ptr + i] as usize;
        let re = model_u[d.u_sp_row_ptr + i + 1] as usize;
        let mut p = rs;
        while p < re {
            let j = model_u[d.u_sp_col_ind + p] as usize;
            mat[h_at + row_i + j] = mat[sp_at + p];
            p += 1;
        }
        i += 32;
    }
    sync_cube();
}

/// 32-lane zero-barrier rank-1 update `H += dw * j * j^T` into packed lower-triangular `H`
/// from already-loaded Jacobian registers `(j0, j1)` when `nv <= 64`.
#[cube]
fn hess_add_rank1_regs_32(
    mat: &mut [f32],
    h_at: usize,
    dw: f32,
    j0: f32,
    j1: f32,
    lane: usize,
    #[comptime] nv: usize,
) {
    let bit = 1u32 << (lane as u32);
    if nv <= 32usize {
        let mut b0 = 0u32;
        if j0 != 0.0f32 {
            b0 = bit;
        }
        let mut mask0 = plane_sum(b0);
        let row0 = (lane * (lane + 1)) >> 1usize;
        let wj0 = dw * j0;
        while mask0 != 0u32 {
            let j_u32 = mask0.trailing_zeros();
            let j = j_u32 as usize;
            let jj = plane_shuffle(j0, j_u32);
            if wj0 != 0.0f32 && j <= lane {
                mat[h_at + row0 + j] = mat[h_at + row0 + j] + wj0 * jj;
            }
            mask0 &= mask0 - 1u32;
        }
    } else {
        let lane1 = lane + 32usize;
        let mut b0 = 0u32;
        if j0 != 0.0f32 {
            b0 = bit;
        }
        let mut b1 = 0u32;
        if j1 != 0.0f32 {
            b1 = bit;
        }
        let mut mask0 = plane_sum(b0);
        let mut mask1 = plane_sum(b1);
        let row0 = (lane * (lane + 1)) >> 1usize;
        let row1 = (lane1 * (lane1 + 1)) >> 1usize;
        let wj0 = dw * j0;
        let wj1 = dw * j1;
        while mask0 != 0u32 {
            let j_u32 = mask0.trailing_zeros();
            let j = j_u32 as usize;
            let jj = plane_shuffle(j0, j_u32);
            if wj0 != 0.0f32 && j <= lane {
                mat[h_at + row0 + j] = mat[h_at + row0 + j] + wj0 * jj;
            }
            if wj1 != 0.0f32 {
                mat[h_at + row1 + j] = mat[h_at + row1 + j] + wj1 * jj;
            }
            mask0 &= mask0 - 1u32;
        }
        while mask1 != 0u32 {
            let off_u32 = mask1.trailing_zeros();
            let j = 32usize + (off_u32 as usize);
            let jj = plane_shuffle(j1, off_u32);
            if wj1 != 0.0f32 && j <= lane1 {
                mat[h_at + row1 + j] = mat[h_at + row1 + j] + wj1 * jj;
            }
            mask1 &= mask1 - 1u32;
        }
    }
}

/// 32-lane rank-1 update `H += dw * j * j^T` from `work[j_at..j_at+nv]`.
/// Uses register + `plane_shuffle` with 0 barriers for `nv <= 64`, falling back to
/// `m_row_buf` for `nv > 64`.
#[cube]
fn hess_add_rank1_32(
    work: &mut [f32],
    j_at: usize,
    dw: f32,
    mat: &mut [f32],
    h_at: usize,
    row_buf_at: usize,
    lane: usize,
    #[comptime] nv: usize,
) {
    if nv <= 32usize {
        let mut j0 = 0.0f32;
        if lane < nv {
            j0 = work[j_at + lane];
        }
        hess_add_rank1_regs_32(mat, h_at, dw, j0, 0.0f32, lane, nv);
    } else if nv <= 64usize {
        let j0 = work[j_at + lane];
        let lane1 = lane + 32usize;
        let mut j1 = 0.0f32;
        if lane1 < nv {
            j1 = work[j_at + lane1];
        }
        hess_add_rank1_regs_32(mat, h_at, dw, j0, j1, lane, nv);
    } else {
        let mut k = lane;
        while k < nv {
            mat[row_buf_at + k] = work[j_at + k];
            k += 32;
        }
        sync_cube();
        let mut i = lane;
        while i < nv {
            let ji = mat[row_buf_at + i];
            if ji != 0.0f32 {
                let row_i = (i * (i + 1)) >> 1usize;
                let wji = dw * ji;
                let mut j = 0usize;
                while j <= i {
                    let jj = mat[row_buf_at + j];
                    if jj != 0.0f32 {
                        mat[h_at + row_i + j] = mat[h_at + row_i + j] + wji * jj;
                    }
                    j += 1;
                }
            }
            i += 32;
        }
        sync_cube();
    }
}

/// 32-lane parallel in-place packed lower-triangular Cholesky `H -> L` in `Shared<[f32]>`.
/// Entry `(i, j)` (`j <= i`) lives at `h_at + ((i * (i + 1)) >> 1) + j`, cutting Shared
/// memory usage nearly in half to keep Apple Silicon threadgroup occupancy maximal.
///
/// For `nv <= 32`, lane `l` permanently owns row `l` (1 register `c0`), so every `H[row, col]`
/// read/write is lane-private and cross-lane communication (`inv_d`, `L[k, j]`) uses uniform
/// `plane_shuffle` — collapsing `~2 * nv` barriers down to 1. For `nv > 32`, the compact
/// sparse-skipping Shared path is used to preserve Apple Silicon register occupancy.
#[cube]
fn chol_factor_32(
    mat: &mut [f32],
    h_at: usize,
    _aux_at: usize,
    lane: usize,
    #[comptime] nv: usize,
) {
    if nv <= 32usize {
        let row0 = (lane * (lane + 1)) >> 1usize;
        let mut j = 0usize;
        while j < nv {
            let mut inv_d_local = 0.0f32;
            if lane == j {
                let diag = max(mat[h_at + row0 + j], 1e-12f32).sqrt();
                mat[h_at + row0 + j] = diag;
                inv_d_local = 1.0f32 / diag;
            }
            let inv_d = plane_shuffle(inv_d_local, j as u32);
            let mut c0 = 0.0f32;
            let mut col_nz = 0.0f32;
            if lane > j && lane < nv {
                c0 = mat[h_at + row0 + j] * inv_d;
                mat[h_at + row0 + j] = c0;
                if c0 != 0.0f32 {
                    col_nz = 1.0f32;
                }
            }
            if plane_sum(col_nz) > 0.5f32 {
                let mut k = j + 1;
                while k < nv {
                    let lkj = plane_shuffle(c0, k as u32);
                    if lkj != 0.0f32 && c0 != 0.0f32 && k <= lane {
                        mat[h_at + row0 + k] = mat[h_at + row0 + k] - c0 * lkj;
                    }
                    k += 1;
                }
            }
            j += 1;
        }
        sync_cube();
    } else if nv <= 64usize {
        let bit = 1u32 << (lane as u32);
        let lo_mask = 0xffff_ffffu32 >> (31u32 - (lane as u32));
        let mut j = 0usize;
        while j < nv {
            let diag_idx = ((j * (j + 1)) >> 1usize) + j;
            let diag = max(mat[h_at + diag_idx], 1e-12f32).sqrt();
            let inv_d = 1.0f32 / diag;
            if lane == 0 {
                mat[h_at + diag_idx] = diag;
            }
            let i0 = j + 1 + lane;
            let mut b0 = 0u32;
            if i0 < nv {
                let row_i = (i0 * (i0 + 1)) >> 1usize;
                let v = mat[h_at + row_i + j] * inv_d;
                mat[h_at + row_i + j] = v;
                if v != 0.0f32 {
                    b0 = bit;
                }
            }
            let i1 = i0 + 32usize;
            let mut b1 = 0u32;
            if i1 < nv {
                let row_i = (i1 * (i1 + 1)) >> 1usize;
                let v = mat[h_at + row_i + j] * inv_d;
                mat[h_at + row_i + j] = v;
                if v != 0.0f32 {
                    b1 = bit;
                }
            }
            let mask0 = plane_sum(b0);
            let mask1 = plane_sum(b1);
            if (mask0 | mask1) != 0u32 {
                sync_cube();
                if i0 < nv {
                    let row_i = (i0 * (i0 + 1)) >> 1usize;
                    let lij = mat[h_at + row_i + j];
                    if lij != 0.0f32 {
                        let mut m = mask0 & lo_mask;
                        while m != 0u32 {
                            let k = j + 1 + (m.trailing_zeros() as usize);
                            let row_k = (k * (k + 1)) >> 1usize;
                            mat[h_at + row_i + k] =
                                mat[h_at + row_i + k] - lij * mat[h_at + row_k + j];
                            m &= m - 1u32;
                        }
                    }
                }
                if i1 < nv {
                    let row_i = (i1 * (i1 + 1)) >> 1usize;
                    let lij = mat[h_at + row_i + j];
                    if lij != 0.0f32 {
                        let mut m = mask0;
                        while m != 0u32 {
                            let k = j + 1 + (m.trailing_zeros() as usize);
                            let row_k = (k * (k + 1)) >> 1usize;
                            mat[h_at + row_i + k] =
                                mat[h_at + row_i + k] - lij * mat[h_at + row_k + j];
                            m &= m - 1u32;
                        }
                        let mut m1 = mask1 & lo_mask;
                        while m1 != 0u32 {
                            let k = j + 33 + (m1.trailing_zeros() as usize);
                            let row_k = (k * (k + 1)) >> 1usize;
                            mat[h_at + row_i + k] =
                                mat[h_at + row_i + k] - lij * mat[h_at + row_k + j];
                            m1 &= m1 - 1u32;
                        }
                    }
                }
                sync_cube();
            }
            j += 1;
        }
        sync_cube();
    } else {
        let mut j = 0usize;
        while j < nv {
            let diag_idx = ((j * (j + 1)) >> 1usize) + j;
            let diag = max(mat[h_at + diag_idx], 1e-12f32).sqrt();
            let inv_d = 1.0f32 / diag;
            if lane == 0 {
                mat[h_at + diag_idx] = diag;
            }
            let mut col_nz = 0.0f32;
            let mut i = j + 1 + lane;
            while i < nv {
                let row_i = (i * (i + 1)) >> 1usize;
                let v = mat[h_at + row_i + j] * inv_d;
                mat[h_at + row_i + j] = v;
                if v != 0.0f32 {
                    col_nz = 1.0f32;
                }
                i += 32;
            }
            if plane_sum(col_nz) > 0.5f32 {
                sync_cube();
                let mut i = j + 1 + lane;
                while i < nv {
                    let row_i = (i * (i + 1)) >> 1usize;
                    let lij = mat[h_at + row_i + j];
                    if lij != 0.0f32 {
                        let mut k = j + 1;
                        while k <= i {
                            let row_k = (k * (k + 1)) >> 1usize;
                            let lkj = mat[h_at + row_k + j];
                            if lkj != 0.0f32 {
                                mat[h_at + row_i + k] = mat[h_at + row_i + k] - lij * lkj;
                            }
                            k += 1;
                        }
                    }
                    i += 32;
                }
                sync_cube();
            } else {
                sync_cube();
            }
            j += 1;
        }
    }
}

/// 32-lane parallel packed lower-triangular solve `L L^T x = rhs` in `Shared<[f32]>`.
///
/// For `nv <= 64`, `y`/`x` stays in lane registers (`y0`, `y1`) across both forward and
/// coalesced column-wise backward substitution via uniform `plane_shuffle`, collapsing
/// `2 * nv + 1` barriers down to 1.
#[cube]
fn chol_solve_32(
    mat: &mut [f32],
    l_at: usize,
    rhs_at: usize,
    out_at: usize,
    lane: usize,
    #[comptime] nv: usize,
) {
    if nv <= 32usize {
        let row0 = (lane * (lane + 1)) >> 1usize;
        let mut y0 = 0.0f32;
        let mut inv_d0 = 0.0f32;
        if lane < nv {
            y0 = mat[rhs_at + lane];
            inv_d0 = 1.0f32 / mat[l_at + row0 + lane];
        }
        // Forward substitution L y = rhs (0 barriers).
        let mut j = 0usize;
        while j < nv {
            let yj = plane_shuffle(y0 * inv_d0, j as u32);
            if lane == j {
                y0 = yj;
            } else if lane > j && lane < nv {
                y0 -= mat[l_at + row0 + j] * yj;
            }
            j += 1;
        }
        // Coalesced column-wise backward substitution L^T x = y (0 barriers, 0 plane_sum).
        let mut step = 0usize;
        while step < nv {
            let j = nv - 1 - step;
            let xj = plane_shuffle(y0 * inv_d0, j as u32);
            let row_j = (j * (j + 1)) >> 1usize;
            if lane == j {
                y0 = xj;
            } else if lane < j {
                y0 -= mat[l_at + row_j + lane] * xj;
            }
            step += 1;
        }
        if lane < nv {
            mat[out_at + lane] = y0;
        }
        sync_cube();
    } else if nv <= 64usize {
        let lane1 = lane + 32usize;
        let row0 = (lane * (lane + 1)) >> 1usize;
        let row1 = (lane1 * (lane1 + 1)) >> 1usize;
        let mut y0 = mat[rhs_at + lane];
        let inv_d0 = 1.0f32 / mat[l_at + row0 + lane];
        let mut y1 = 0.0f32;
        let mut inv_d1 = 0.0f32;
        if lane1 < nv {
            y1 = mat[rhs_at + lane1];
            inv_d1 = 1.0f32 / mat[l_at + row1 + lane1];
        }
        // Forward substitution L y = rhs: j = 0..32 then j = 32..nv (0 barriers).
        let mut j = 0usize;
        while j < 32usize {
            let yj = plane_shuffle(y0 * inv_d0, j as u32);
            if lane == j {
                y0 = yj;
            } else if lane > j {
                y0 -= mat[l_at + row0 + j] * yj;
            }
            if lane1 < nv {
                y1 -= mat[l_at + row1 + j] * yj;
            }
            j += 1;
        }
        let mut j = 32usize;
        while j < nv {
            let yj = plane_shuffle(y1 * inv_d1, (j - 32usize) as u32);
            if lane1 == j {
                y1 = yj;
            } else if lane1 > j && lane1 < nv {
                y1 -= mat[l_at + row1 + j] * yj;
            }
            j += 1;
        }
        // Coalesced column-wise backward substitution L^T x = y: j = nv-1..32 then j = 31..0.
        let hi_cnt = nv - 32usize;
        let mut step = 0usize;
        while step < hi_cnt {
            let j = nv - 1 - step;
            let xj = plane_shuffle(y1 * inv_d1, (j - 32usize) as u32);
            let row_j = (j * (j + 1)) >> 1usize;
            y0 -= mat[l_at + row_j + lane] * xj;
            if lane1 == j {
                y1 = xj;
            } else if lane1 < j {
                y1 -= mat[l_at + row_j + lane1] * xj;
            }
            step += 1;
        }
        let mut step = 0usize;
        while step < 32usize {
            let j = 31usize - step;
            let xj = plane_shuffle(y0 * inv_d0, j as u32);
            let row_j = (j * (j + 1)) >> 1usize;
            if lane == j {
                y0 = xj;
            } else if lane < j {
                y0 -= mat[l_at + row_j + lane] * xj;
            }
            step += 1;
        }
        mat[out_at + lane] = y0;
        if lane1 < nv {
            mat[out_at + lane1] = y1;
        }
        sync_cube();
    } else {
        let mut i = lane;
        while i < nv {
            mat[out_at + i] = mat[rhs_at + i];
            i += 32;
        }
        sync_cube();
        // Forward substitution L y = rhs (1 barrier per column).
        let mut j = 0usize;
        while j < nv {
            let diag_idx = ((j * (j + 1)) >> 1usize) + j;
            let yj = mat[out_at + j] / mat[l_at + diag_idx];
            if lane == 0 {
                mat[out_at + j] = yj;
            }
            let mut i = j + 1 + lane;
            while i < nv {
                let row_i = (i * (i + 1)) >> 1usize;
                mat[out_at + i] = mat[out_at + i] - mat[l_at + row_i + j] * yj;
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
                let row_i = (i * (i + 1)) >> 1usize;
                partial += mat[l_at + row_i + j] * mat[out_at + i];
                i += 32;
            }
            let s = plane_sum(partial);
            if lane == 0 {
                let diag_idx = ((j * (j + 1)) >> 1usize) + j;
                mat[out_at + j] = (mat[out_at + j] - s) / mat[l_at + diag_idx];
            }
            sync_cube();
            step += 1;
        }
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
    mat: &mut [f32],
    mat_base: usize,
    work: &mut [f32],
    base: usize,
    t_idx: usize,
    #[comptime] d: ForestDims,
) -> Vec3 {
    let q_off = mat_base + d.m_q_cur;
    let v_off = mat_base + d.m_v_cur;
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
            length += coef * mat[q_off + qa];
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
        vel += work[j_at + k] * mat[v_off + k];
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

#[derive(CubeType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
struct AabbHit {
    dist: f32,
    pos: Vec3,
    n_out: Vec3,
}

impl Assign for AabbHitExpand {
    fn __expand_assign_method(&mut self, scope: &Scope, value: Self) {
        self.dist.__expand_assign_method(scope, value.dist);
        self.pos.__expand_assign_method(scope, value.pos);
        self.n_out.__expand_assign_method(scope, value.n_out);
    }
}

#[derive(CubeType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
struct Top4Contacts {
    d0: f32,
    d1: f32,
    d2: f32,
    d3: f32,
    p0: Vec3,
    p1: Vec3,
    p2: Vec3,
    p3: Vec3,
    n0: Vec3,
    n1: Vec3,
    n2: Vec3,
    n3: Vec3,
    k0: u32,
    k1: u32,
    k2: u32,
    k3: u32,
}

impl Assign for Top4ContactsExpand {
    fn __expand_assign_method(&mut self, scope: &Scope, value: Self) {
        self.d0.__expand_assign_method(scope, value.d0);
        self.d1.__expand_assign_method(scope, value.d1);
        self.d2.__expand_assign_method(scope, value.d2);
        self.d3.__expand_assign_method(scope, value.d3);
        self.p0.__expand_assign_method(scope, value.p0);
        self.p1.__expand_assign_method(scope, value.p1);
        self.p2.__expand_assign_method(scope, value.p2);
        self.p3.__expand_assign_method(scope, value.p3);
        self.n0.__expand_assign_method(scope, value.n0);
        self.n1.__expand_assign_method(scope, value.n1);
        self.n2.__expand_assign_method(scope, value.n2);
        self.n3.__expand_assign_method(scope, value.n3);
        self.k0.__expand_assign_method(scope, value.k0);
        self.k1.__expand_assign_method(scope, value.k1);
        self.k2.__expand_assign_method(scope, value.k2);
        self.k3.__expand_assign_method(scope, value.k3);
    }
}

#[cube]
fn top4_empty() -> Top4Contacts {
    Top4Contacts {
        d0: 1e30f32,
        d1: 1e30f32,
        d2: 1e30f32,
        d3: 1e30f32,
        p0: Vec3::zero(),
        p1: Vec3::zero(),
        p2: Vec3::zero(),
        p3: Vec3::zero(),
        n0: Vec3::new(0.0f32, 0.0f32, 1.0f32),
        n1: Vec3::new(0.0f32, 0.0f32, 1.0f32),
        n2: Vec3::new(0.0f32, 0.0f32, 1.0f32),
        n3: Vec3::new(0.0f32, 0.0f32, 1.0f32),
        k0: NONE_U32,
        k1: NONE_U32,
        k2: NONE_U32,
        k3: NONE_U32,
    }
}

#[cube]
fn top4_push(
    cur: Top4Contacts,
    dist: f32,
    pos: Vec3,
    n_out: Vec3,
    key: u32,
    margin: f32,
) -> Top4Contacts {
    let mut d0 = cur.d0;
    let mut d1 = cur.d1;
    let mut d2 = cur.d2;
    let mut d3 = cur.d3;
    let mut p0 = cur.p0;
    let mut p1 = cur.p1;
    let mut p2 = cur.p2;
    let mut p3 = cur.p3;
    let mut n0 = cur.n0;
    let mut n1 = cur.n1;
    let mut n2 = cur.n2;
    let mut n3 = cur.n3;
    let mut k0 = cur.k0;
    let mut k1 = cur.k1;
    let mut k2 = cur.k2;
    let mut k3 = cur.k3;

    if dist < margin && dist < d3 && key != k0 && key != k1 && key != k2 && key != k3 {
        if dist < d0 {
            d3 = d2;
            p3 = p2;
            n3 = n2;
            k3 = k2;
            d2 = d1;
            p2 = p1;
            n2 = n1;
            k2 = k1;
            d1 = d0;
            p1 = p0;
            n1 = n0;
            k1 = k0;
            d0 = dist;
            p0 = pos;
            n0 = n_out;
            k0 = key;
        } else if dist < d1 {
            d3 = d2;
            p3 = p2;
            n3 = n2;
            k3 = k2;
            d2 = d1;
            p2 = p1;
            n2 = n1;
            k2 = k1;
            d1 = dist;
            p1 = pos;
            n1 = n_out;
            k1 = key;
        } else if dist < d2 {
            d3 = d2;
            p3 = p2;
            n3 = n2;
            k3 = k2;
            d2 = dist;
            p2 = pos;
            n2 = n_out;
            k2 = key;
        } else {
            d3 = dist;
            p3 = pos;
            n3 = n_out;
            k3 = key;
        }
    }

    Top4Contacts {
        d0,
        d1,
        d2,
        d3,
        p0,
        p1,
        p2,
        p3,
        n0,
        n1,
        n2,
        n3,
        k0,
        k1,
        k2,
        k3,
    }
}

/// Sphere-vs-AABB returning `(dist, cpos, n_out)` where `n_out` points outward from the box.
#[cube]
fn sphere_vs_aabb_gpu(p: Vec3, r: f32, bmin: Vec3, bmax: Vec3) -> AabbHit {
    let qx = min(max(p.x, bmin.x), bmax.x);
    let qy = min(max(p.y, bmin.y), bmax.y);
    let qz = min(max(p.z, bmin.z), bmax.z);
    let delta = Vec3::new(p.x - qx, p.y - qy, p.z - qz);
    let d_sq = delta.dot(delta);

    let mut dist = 0.0f32;
    let mut n_out = Vec3::new(0.0f32, 0.0f32, 1.0f32);
    if d_sq > 1e-14f32 {
        let d_c = d_sq.sqrt();
        n_out = delta.div(d_c);
        dist = d_c - r;
    } else {
        let dx_lo = p.x - bmin.x;
        let dx_hi = bmax.x - p.x;
        let dy_lo = p.y - bmin.y;
        let dy_hi = bmax.y - p.y;
        let dz_lo = p.z - bmin.z;
        let dz_hi = bmax.z - p.z;
        let mut best_gap = dz_hi;
        if dx_lo < best_gap {
            best_gap = dx_lo;
            n_out = Vec3::new(-1.0f32, 0.0f32, 0.0f32);
        }
        if dx_hi < best_gap {
            best_gap = dx_hi;
            n_out = Vec3::new(1.0f32, 0.0f32, 0.0f32);
        }
        if dy_lo < best_gap {
            best_gap = dy_lo;
            n_out = Vec3::new(0.0f32, -1.0f32, 0.0f32);
        }
        if dy_hi < best_gap {
            best_gap = dy_hi;
            n_out = Vec3::new(0.0f32, 1.0f32, 0.0f32);
        }
        if dz_lo < best_gap {
            best_gap = dz_lo;
            n_out = Vec3::new(0.0f32, 0.0f32, -1.0f32);
        }
        let min_gap = max(best_gap, 0.0f32);
        dist = -(min_gap + r);
    }
    let pos = p.sub(n_out.scale(r + 0.5f32 * dist));
    AabbHit { dist, pos, n_out }
}

/// Closest parameter `t* ∈ [0, 1]` on segment `e0 + t*(e1 - e0)` to world-frame AABB `[bmin, bmax]`.
#[cube]
fn segment_aabb_closest_t_gpu(e0: Vec3, e1: Vec3, bmin: Vec3, bmax: Vec3) -> f32 {
    let seg = e1.sub(e0);
    let mut t_enter = 0.0f32;
    let mut t_exit = 1.0f32;
    let mut hit = true;

    if f32::abs(seg.x) < 1e-8f32 {
        if e0.x < bmin.x || e0.x > bmax.x {
            hit = false;
        }
    } else {
        let inv_d = 1.0f32 / seg.x;
        let t0 = (bmin.x - e0.x) * inv_d;
        let t1 = (bmax.x - e0.x) * inv_d;
        t_enter = max(t_enter, min(t0, t1));
        t_exit = min(t_exit, max(t0, t1));
    }
    if f32::abs(seg.y) < 1e-8f32 {
        if e0.y < bmin.y || e0.y > bmax.y {
            hit = false;
        }
    } else {
        let inv_d = 1.0f32 / seg.y;
        let t0 = (bmin.y - e0.y) * inv_d;
        let t1 = (bmax.y - e0.y) * inv_d;
        t_enter = max(t_enter, min(t0, t1));
        t_exit = min(t_exit, max(t0, t1));
    }
    if f32::abs(seg.z) < 1e-8f32 {
        if e0.z < bmin.z || e0.z > bmax.z {
            hit = false;
        }
    } else {
        let inv_d = 1.0f32 / seg.z;
        let t0 = (bmin.z - e0.z) * inv_d;
        let t1 = (bmax.z - e0.z) * inv_d;
        t_enter = max(t_enter, min(t0, t1));
        t_exit = min(t_exit, max(t0, t1));
    }

    let mut t = 0.5f32;
    if hit && t_enter <= t_exit {
        t = 0.5f32 * (t_enter + t_exit);
    } else {
        let mut lo = 0.0f32;
        let mut hi = 1.0f32;
        let mut it = 0usize;
        while it < 6 {
            let pt = e0.add(seg.scale(t));
            let mut g = 0.0f32;
            let mut h = 0.0f32;
            if pt.x < bmin.x {
                g += (pt.x - bmin.x) * seg.x;
                h += seg.x * seg.x;
            } else if pt.x > bmax.x {
                g += (pt.x - bmax.x) * seg.x;
                h += seg.x * seg.x;
            }
            if pt.y < bmin.y {
                g += (pt.y - bmin.y) * seg.y;
                h += seg.y * seg.y;
            } else if pt.y > bmax.y {
                g += (pt.y - bmax.y) * seg.y;
                h += seg.y * seg.y;
            }
            if pt.z < bmin.z {
                g += (pt.z - bmin.z) * seg.z;
                h += seg.z * seg.z;
            } else if pt.z > bmax.z {
                g += (pt.z - bmax.z) * seg.z;
                h += seg.z * seg.z;
            }
            if f32::abs(g) > 1e-12f32 {
                if g > 0.0f32 {
                    hi = t;
                } else {
                    lo = t;
                }
                let mut next_t = 0.5f32 * (lo + hi);
                if h > 1e-12f32 {
                    let tn = t - g / h;
                    if tn > lo && tn < hi {
                        next_t = tn;
                    }
                }
                t = next_t;
            }
            it += 1;
        }
    }
    t
}

#[cube]
fn capsule_vs_aabb_gpu(
    cur: Top4Contacts,
    e0: Vec3,
    e1: Vec3,
    r: f32,
    bmin: Vec3,
    bmax: Vec3,
    key_base: u32,
    margin: f32,
) -> Top4Contacts {
    let mut top4 = cur;
    let h0 = sphere_vs_aabb_gpu(e0, r, bmin, bmax);
    top4 = top4_push(top4, h0.dist, h0.pos, h0.n_out, key_base, margin);
    let h1 = sphere_vs_aabb_gpu(e1, r, bmin, bmax);
    top4 = top4_push(top4, h1.dist, h1.pos, h1.n_out, key_base | 1u32, margin);
    let t_star = segment_aabb_closest_t_gpu(e0, e1, bmin, bmax);
    if t_star > 0.02f32 && t_star < 0.98f32 {
        let pm = e0.add(e1.sub(e0).scale(t_star));
        let hm = sphere_vs_aabb_gpu(pm, r, bmin, bmax);
        if hm.dist < min(h0.dist, h1.dist) - 1e-5f32
            || (max(h0.dist, h1.dist) >= margin && hm.dist < margin)
        {
            top4 = top4_push(top4, hm.dist, hm.pos, hm.n_out, key_base | 2u32, margin);
        }
    }
    top4
}

/// Narrowphase collision between robot geom `k1` and static `GEOM_BOX_TERRAIN` `bt_id`.
#[cube]
fn collide_box_terrain_gpu(
    model_u: &[u32],
    model_f: &[f32],
    work: &mut [f32],
    base: usize,
    ncon_in: usize,
    pair_idx: usize,
    out_b1: usize,
    out_b2: usize,
    n_sign: f32,
    k1: u32,
    p1: Vec3,
    m1_at: usize,
    s1: Vec3,
    bt_id: usize,
    margin: f32,
    #[comptime] d: ForestDims,
) -> usize {
    let mut ncon = ncon_in;
    let mut rb = 0.0f32;
    let mut supported = true;
    if k1 == GEOM_SPHERE {
        rb = s1.x;
    } else if k1 == GEOM_CAPSULE {
        rb = s1.x + s1.y;
    } else if k1 == GEOM_BOX {
        rb = (s1.x * s1.x + s1.y * s1.y + s1.z * s1.z).sqrt();
    } else if k1 == GEOM_CYLINDER {
        rb = (s1.x * s1.x + s1.y * s1.y).sqrt();
    } else {
        supported = false;
    }

    if supported {
        let reach = rb + max(margin, 0.0f32) + 0.02f32;
        let nx = model_u[d.u_bt_meta + bt_id * 6] as usize;
        let ny = model_u[d.u_bt_meta + bt_id * 6 + 1] as usize;
        let cell_ptr_off = model_u[d.u_bt_meta + bt_id * 6 + 2] as usize;
        let cell_boxes_off = model_u[d.u_bt_meta + bt_id * 6 + 3] as usize;
        let boxes_f32_off = model_u[d.u_bt_meta + bt_id * 6 + 4] as usize;
        let nboxes = model_u[d.u_bt_meta + bt_id * 6 + 5] as usize;
        let origin_x = model_f[d.f_bt_hdr + bt_id * 4];
        let origin_y = model_f[d.f_bt_hdr + bt_id * 4 + 1];
        let inv_cs = model_f[d.f_bt_hdr + bt_id * 4 + 2];
        let base_z = model_f[d.f_bt_hdr + bt_id * 4 + 3];

        let mut top4 = top4_empty();
        let axis = mat3_col(work, m1_at, 2);

        if nboxes > 0 && nx > 0 && ny > 0 {
            let fx0 = (p1.x - reach - origin_x) * inv_cs;
            let fx1 = (p1.x + reach - origin_x) * inv_cs;
            let fy0 = (p1.y - reach - origin_y) * inv_cs;
            let fy1 = (p1.y + reach - origin_y) * inv_cs;
            if fx1 >= 0.0f32 && fy1 >= 0.0f32 && fx0 < (nx as f32) && fy0 < (ny as f32) {
                let cx0 = min(max(f32::floor(fx0), 0.0f32), (nx - 1) as f32) as usize;
                let mut cx1 = min(max(f32::floor(fx1), 0.0f32), (nx - 1) as f32) as usize;
                let cy0 = min(max(f32::floor(fy0), 0.0f32), (ny - 1) as f32) as usize;
                let mut cy1 = min(max(f32::floor(fy1), 0.0f32), (ny - 1) as f32) as usize;
                if cx1 > cx0 + 16 {
                    cx1 = cx0 + 16;
                }
                if cy1 > cy0 + 16 {
                    cy1 = cy0 + 16;
                }

                let mut cy = cy0;
                while cy <= cy1 {
                    let row = cy * nx;
                    let mut cx = cx0;
                    while cx <= cx1 {
                        let cell = row + cx;
                        let start = model_u[d.u_bt_cell_ptr + cell_ptr_off + cell] as usize;
                        let end = model_u[d.u_bt_cell_ptr + cell_ptr_off + cell + 1] as usize;
                        let mut k = start;
                        while k < end {
                            let bi_u32 = model_u[d.u_bt_cell_boxes + cell_boxes_off + k];
                            let bi = bi_u32 as usize;
                            let bo = d.f_bt_boxes + boxes_f32_off + bi * 6;
                            let bmin = Vec3::new(model_f[bo], model_f[bo + 1], model_f[bo + 2]);
                            let bmax = Vec3::new(model_f[bo + 3], model_f[bo + 4], model_f[bo + 5]);
                            if p1.x + reach >= bmin.x
                                && p1.x - reach <= bmax.x
                                && p1.y + reach >= bmin.y
                                && p1.y - reach <= bmax.y
                                && p1.z + reach >= bmin.z
                                && p1.z - reach <= bmax.z
                            {
                                let key_base = bi_u32 << 4u32;
                                if k1 == GEOM_SPHERE {
                                    let h = sphere_vs_aabb_gpu(p1, s1.x, bmin, bmax);
                                    top4 =
                                        top4_push(top4, h.dist, h.pos, h.n_out, key_base, margin);
                                } else if k1 == GEOM_CAPSULE {
                                    if s1.y <= 1e-9f32 {
                                        let h = sphere_vs_aabb_gpu(p1, s1.x, bmin, bmax);
                                        top4 = top4_push(
                                            top4, h.dist, h.pos, h.n_out, key_base, margin,
                                        );
                                    } else {
                                        let seg = axis.scale(s1.y);
                                        top4 = capsule_vs_aabb_gpu(
                                            top4,
                                            p1.sub(seg),
                                            p1.add(seg),
                                            s1.x,
                                            bmin,
                                            bmax,
                                            key_base,
                                            margin,
                                        );
                                    }
                                } else if k1 == GEOM_BOX {
                                    let mut ci = 0usize;
                                    while ci < 8 {
                                        let sx = if (ci & 1usize) == 0 { -1.0f32 } else { 1.0f32 };
                                        let sy = if (ci & 2usize) == 0 { -1.0f32 } else { 1.0f32 };
                                        let sz = if (ci & 4usize) == 0 { -1.0f32 } else { 1.0f32 };
                                        let pt = p1.add(mat3_mul_vec(
                                            work,
                                            m1_at,
                                            Vec3::new(sx * s1.x, sy * s1.y, sz * s1.z),
                                        ));
                                        let h = sphere_vs_aabb_gpu(pt, 0.0f32, bmin, bmax);
                                        top4 = top4_push(
                                            top4,
                                            h.dist,
                                            h.pos,
                                            h.n_out,
                                            key_base | (ci as u32),
                                            margin,
                                        );
                                        ci += 1;
                                    }
                                } else if k1 == GEOM_CYLINDER {
                                    let hc = sphere_vs_aabb_gpu(p1, 0.0f32, bmin, bmax);
                                    let n_box = hc.n_out;
                                    let radial = n_box.sub(axis.scale(n_box.dot(axis)));
                                    let r_norm = radial.dot(radial).sqrt();
                                    if r_norm < 1e-5f32 {
                                        let sign = if axis.dot(n_box) >= 0.0f32 {
                                            -1.0f32
                                        } else {
                                            1.0f32
                                        };
                                        let cap = p1.add(axis.scale(sign * s1.y));
                                        let u_rad = mat3_col(work, m1_at, 0).scale(s1.x);
                                        let v_rad = mat3_col(work, m1_at, 1).scale(s1.x);
                                        let h0 =
                                            sphere_vs_aabb_gpu(cap.add(u_rad), 0.0f32, bmin, bmax);
                                        top4 = top4_push(
                                            top4, h0.dist, h0.pos, h0.n_out, key_base, margin,
                                        );
                                        let h1 =
                                            sphere_vs_aabb_gpu(cap.sub(u_rad), 0.0f32, bmin, bmax);
                                        top4 = top4_push(
                                            top4,
                                            h1.dist,
                                            h1.pos,
                                            h1.n_out,
                                            key_base | 1u32,
                                            margin,
                                        );
                                        let h2 =
                                            sphere_vs_aabb_gpu(cap.add(v_rad), 0.0f32, bmin, bmax);
                                        top4 = top4_push(
                                            top4,
                                            h2.dist,
                                            h2.pos,
                                            h2.n_out,
                                            key_base | 2u32,
                                            margin,
                                        );
                                        let h3 =
                                            sphere_vs_aabb_gpu(cap.sub(v_rad), 0.0f32, bmin, bmax);
                                        top4 = top4_push(
                                            top4,
                                            h3.dist,
                                            h3.pos,
                                            h3.n_out,
                                            key_base | 3u32,
                                            margin,
                                        );
                                    } else {
                                        let down_dir = radial.scale(-1.0f32 / r_norm);
                                        let rim = down_dir.scale(s1.x);
                                        let seg = axis.scale(s1.y);
                                        top4 = capsule_vs_aabb_gpu(
                                            top4,
                                            p1.sub(seg).add(rim),
                                            p1.add(seg).add(rim),
                                            0.0f32,
                                            bmin,
                                            bmax,
                                            key_base,
                                            margin,
                                        );
                                    }
                                }
                            }
                            k += 1;
                        }
                        cx += 1;
                    }
                    cy += 1;
                }
            }
        }

        // Fallback safety ground plane `z = base_z` (outward normal `+Z`).
        let n_up = Vec3::new(0.0f32, 0.0f32, 1.0f32);
        let base_key = 0xffff_ff00u32;
        if k1 == GEOM_SPHERE {
            let dist = (p1.z - base_z) - s1.x;
            let pos = p1.sub(n_up.scale(s1.x + 0.5f32 * dist));
            top4 = top4_push(top4, dist, pos, n_up, base_key, margin);
        } else if k1 == GEOM_CAPSULE {
            if s1.y <= 1e-9f32 {
                let dist = (p1.z - base_z) - s1.x;
                let pos = p1.sub(n_up.scale(s1.x + 0.5f32 * dist));
                top4 = top4_push(top4, dist, pos, n_up, base_key, margin);
            } else {
                let seg = axis.scale(s1.y);
                let e0 = p1.sub(seg);
                let e1 = p1.add(seg);
                let d0 = (e0.z - base_z) - s1.x;
                let d1 = (e1.z - base_z) - s1.x;
                top4 = top4_push(
                    top4,
                    d0,
                    e0.sub(n_up.scale(s1.x + 0.5f32 * d0)),
                    n_up,
                    base_key,
                    margin,
                );
                top4 = top4_push(
                    top4,
                    d1,
                    e1.sub(n_up.scale(s1.x + 0.5f32 * d1)),
                    n_up,
                    base_key | 1u32,
                    margin,
                );
            }
        } else if k1 == GEOM_BOX {
            let mut ci = 0usize;
            while ci < 8 {
                let sx = if (ci & 1usize) == 0 { -1.0f32 } else { 1.0f32 };
                let sy = if (ci & 2usize) == 0 { -1.0f32 } else { 1.0f32 };
                let sz = if (ci & 4usize) == 0 { -1.0f32 } else { 1.0f32 };
                let pt = p1.add(mat3_mul_vec(
                    work,
                    m1_at,
                    Vec3::new(sx * s1.x, sy * s1.y, sz * s1.z),
                ));
                let dist = pt.z - base_z;
                top4 = top4_push(
                    top4,
                    dist,
                    pt.sub(n_up.scale(0.5f32 * dist)),
                    n_up,
                    base_key | (ci as u32),
                    margin,
                );
                ci += 1;
            }
        } else if k1 == GEOM_CYLINDER {
            let cos_a = axis.z;
            let radial = Vec3::new(axis.x * cos_a, axis.y * cos_a, axis.z * cos_a - 1.0f32);
            let rad_norm = radial.dot(radial).sqrt();
            if rad_norm < 1e-6f32 {
                let sign = if cos_a >= 0.0f32 { -1.0f32 } else { 1.0f32 };
                let cap = p1.add(axis.scale(sign * s1.y));
                let u_rad = mat3_col(work, m1_at, 0).scale(s1.x);
                let v_rad = mat3_col(work, m1_at, 1).scale(s1.x);
                let q0 = cap.add(u_rad);
                let q1 = cap.sub(u_rad);
                let q2 = cap.add(v_rad);
                let q3 = cap.sub(v_rad);
                let dd0 = q0.z - base_z;
                let dd1 = q1.z - base_z;
                let dd2 = q2.z - base_z;
                let dd3 = q3.z - base_z;
                top4 = top4_push(
                    top4,
                    dd0,
                    q0.sub(n_up.scale(0.5f32 * dd0)),
                    n_up,
                    base_key,
                    margin,
                );
                top4 = top4_push(
                    top4,
                    dd1,
                    q1.sub(n_up.scale(0.5f32 * dd1)),
                    n_up,
                    base_key | 1u32,
                    margin,
                );
                top4 = top4_push(
                    top4,
                    dd2,
                    q2.sub(n_up.scale(0.5f32 * dd2)),
                    n_up,
                    base_key | 2u32,
                    margin,
                );
                top4 = top4_push(
                    top4,
                    dd3,
                    q3.sub(n_up.scale(0.5f32 * dd3)),
                    n_up,
                    base_key | 3u32,
                    margin,
                );
            } else {
                let rim = radial.scale(s1.x / rad_norm);
                let seg = axis.scale(s1.y);
                let q0 = p1.sub(seg).add(rim);
                let q1 = p1.add(seg).add(rim);
                let dd0 = q0.z - base_z;
                let dd1 = q1.z - base_z;
                top4 = top4_push(
                    top4,
                    dd0,
                    q0.sub(n_up.scale(0.5f32 * dd0)),
                    n_up,
                    base_key,
                    margin,
                );
                top4 = top4_push(
                    top4,
                    dd1,
                    q1.sub(n_up.scale(0.5f32 * dd1)),
                    n_up,
                    base_key | 1u32,
                    margin,
                );
            }
        }

        // Normal from k1 (robot geom) -> k2 (BoxTerrain) is `-n_out`; `n_sign` flips if original order was (BoxTerrain, robot).
        if top4.d0 < margin {
            ncon = emit_contact(
                work,
                base,
                ncon,
                pair_idx,
                out_b1,
                out_b2,
                top4.p0,
                top4.n0.scale(-n_sign),
                top4.d0,
                d,
            );
        }
        if top4.d1 < margin {
            ncon = emit_contact(
                work,
                base,
                ncon,
                pair_idx,
                out_b1,
                out_b2,
                top4.p1,
                top4.n1.scale(-n_sign),
                top4.d1,
                d,
            );
        }
        if top4.d2 < margin {
            ncon = emit_contact(
                work,
                base,
                ncon,
                pair_idx,
                out_b1,
                out_b2,
                top4.p2,
                top4.n2.scale(-n_sign),
                top4.d2,
                d,
            );
        }
        if top4.d3 < margin {
            ncon = emit_contact(
                work,
                base,
                ncon,
                pair_idx,
                out_b1,
                out_b2,
                top4.p3,
                top4.n3.scale(-n_sign),
                top4.d3,
                d,
            );
        }
    }
    ncon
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
    com: &[f32],
    com_off: usize,
    mass_scale: f32,
    work: &mut [f32],
    base: usize,
    mat: &mut [f32],
    mat_base: usize,
    lane: usize,
    #[comptime] for_vjp: bool,
    #[comptime] d: ForestDims,
) {
    let q_off = mat_base + d.m_q_cur;
    let v_off = mat_base + d.m_v_cur;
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
    }
    sync_cube();

    // 1. 32-lane level-parallel forward kinematics + cdof + cdof_dot + cvel (at O = 0).
    let mut lv = 1usize;
    while lv <= d.max_depth {
        let ls = model_u[d.u_level_ptr + lv] as usize;
        let le = model_u[d.u_level_ptr + lv + 1] as usize;
        let mut idx = ls + lane;
        while idx < le {
            let b = model_u[d.u_level_bodies + idx] as usize;
            let p = model_u[d.u_parent + b] as usize;
            let jt = model_u[d.u_jtype + b];
            let qa = model_u[d.u_qadr + b] as usize;
            let da = model_u[d.u_dadr + b] as usize;

            let mut xb = Vec3::zero();
            let mut qb = Quat::identity();

            if jt == JTYPE_FREE {
                xb = Vec3::load_mut(mat, q_off + qa);
                qb = Quat::load_mut(mat, q_off + qa + 3).normalized();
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
                let v_lin = Vec3::load_mut(mat, v_off + da);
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
                        s += work[base + d.w_cdof + (da + k) * 6 + m] * mat[v_off + da + k];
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
                let half = 0.5f32 * mat[q_off + qa];
                let qj = Quat::from_vector(half.cos(), laxis.scale(half.sin()));
                let q_pref = qp.mul(bquat);
                qb = q_pref.mul(qj);
                let mut anchor = xp.add(qp.rotate(bpos));
                if d.has_jpos {
                    let jpos = Vec3::load(model_f, d.f_jpos + b * 3);
                    anchor = anchor.add(q_pref.rotate(jpos));
                    xb = anchor.sub(qb.rotate(jpos));
                } else {
                    xb = anchor;
                }
                xb.store(work, base + d.w_xpos + b * 3);
                qb.store(work, base + d.w_xquat + b * 4);

                let axis = qb.rotate(laxis);
                let lin = anchor.cross(axis);
                let c_at = base + d.w_cdof + da * 6;
                axis.store(work, c_at);
                lin.store(work, c_at + 3);
                cross_motion_store(
                    work,
                    base + d.w_cvel + p * 6,
                    c_at,
                    base + d.w_cdof_dot + da * 6,
                );

                let qd = mat[v_off + da];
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
                let q_pref = qp.mul(bquat);
                let q_ball = Quat::load_mut(mat, q_off + qa).normalized();
                qb = q_pref.mul(q_ball).normalized();
                let mut anchor = xp.add(qp.rotate(bpos));
                if d.has_jpos {
                    let jpos = Vec3::load(model_f, d.f_jpos + b * 3);
                    anchor = anchor.add(q_pref.rotate(jpos));
                    xb = anchor.sub(qb.rotate(jpos));
                } else {
                    xb = anchor;
                }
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
                    let lin = anchor.cross(axis);
                    let c_at = base + d.w_cdof + (da + k) * 6;
                    axis.store(work, c_at);
                    lin.store(work, c_at + 3);
                    cross_motion_store(
                        work,
                        base + d.w_cvel + p * 6,
                        c_at,
                        base + d.w_cdof_dot + (da + k) * 6,
                    );
                    let qd = mat[v_off + da + k];
                    let mut m2 = 0usize;
                    while m2 < 6 {
                        work[base + d.w_cvel + b * 6 + m2] =
                            work[base + d.w_cvel + b * 6 + m2] + work[c_at + m2] * qd;
                        m2 += 1;
                    }
                    k += 1;
                }
            } else if d.has_slide {
                // Slide joint.
                let qp = Quat::load_mut(work, base + d.w_xquat + p * 4);
                let xp = Vec3::load_mut(work, base + d.w_xpos + p * 3);
                let bpos = Vec3::load(model_f, d.f_pos + b * 3);
                let bquat = Quat::load(model_f, d.f_quat + b * 4);
                let laxis = Vec3::load(model_f, d.f_axis + b * 3);
                qb = qp.mul(bquat);
                let axis = qb.rotate(laxis);
                let disp = mat[q_off + qa];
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

                let qd = mat[v_off + da];
                let mut m = 0usize;
                while m < 6 {
                    work[base + d.w_cvel + b * 6 + m] =
                        work[base + d.w_cvel + p * 6 + m] + work[c_at + m] * qd;
                    m += 1;
                }
            }
            idx += 32;
        }
        sync_cube();
        lv += 1;
    }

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

        let mass = model_f[d.f_mass + b] * mass_scale;
        let in0 = model_f[d.f_inert + b * 3] * mass_scale;
        let in1 = model_f[d.f_inert + b * 3 + 1] * mass_scale;
        let in2 = model_f[d.f_inert + b * 3 + 2] * mass_scale;
        let r_at = base + d.w_ximat + b * 9;
        let ci_at = base + d.w_cinert + b * 10;
        let crb_at = base + d.w_crb + b * 10;

        let cx = xip.x;
        let cy = xip.y;
        let cz = xip.z;
        let r00 = work[r_at];
        let r01 = work[r_at + 1];
        let r02 = work[r_at + 2];
        let r10 = work[r_at + 3];
        let r11 = work[r_at + 4];
        let r12 = work[r_at + 5];
        let r20 = work[r_at + 6];
        let r21 = work[r_at + 7];
        let r22 = work[r_at + 8];

        let ixx = r00 * in0 * r00 + r01 * in1 * r01 + r02 * in2 * r02 + mass * (cy * cy + cz * cz);
        let iyy = r10 * in0 * r10 + r11 * in1 * r11 + r12 * in2 * r12 + mass * (cx * cx + cz * cz);
        let izz = r20 * in0 * r20 + r21 * in1 * r21 + r22 * in2 * r22 + mass * (cx * cx + cy * cy);
        let ixy = r00 * in0 * r10 + r01 * in1 * r11 + r02 * in2 * r12 - mass * cx * cy;
        let ixz = r00 * in0 * r20 + r01 * in1 * r21 + r02 * in2 * r22 - mass * cx * cz;
        let iyz = r10 * in0 * r20 + r11 * in1 * r21 + r12 * in2 * r22 - mass * cy * cz;
        let hx = mass * cx;
        let hy = mass * cy;
        let hz = mass * cz;

        work[ci_at] = ixx;
        work[ci_at + 1] = iyy;
        work[ci_at + 2] = izz;
        work[ci_at + 3] = ixy;
        work[ci_at + 4] = ixz;
        work[ci_at + 5] = iyz;
        work[ci_at + 6] = hx;
        work[ci_at + 7] = hy;
        work[ci_at + 8] = hz;
        work[ci_at + 9] = mass;

        work[crb_at] = ixx;
        work[crb_at + 1] = iyy;
        work[crb_at + 2] = izz;
        work[crb_at + 3] = ixy;
        work[crb_at + 4] = ixz;
        work[crb_at + 5] = iyz;
        work[crb_at + 6] = hx;
        work[crb_at + 7] = hy;
        work[crb_at + 8] = hz;
        work[crb_at + 9] = mass;
        b += 32;
    }
    sync_cube();

    // 2a. 32-lane level-parallel CRBA: accumulate packed 10-float composite inertias leaves-to-root.
    if d.max_depth > 1 {
        let mut step = 0usize;
        while step < d.max_depth - 1 {
            let parent_lv = d.max_depth - 1 - step;
            let ls = model_u[d.u_level_ptr + parent_lv] as usize;
            let le = model_u[d.u_level_ptr + parent_lv + 1] as usize;
            let total = (le - ls) * 10;
            let mut idx = lane;
            while idx < total {
                let p = model_u[d.u_level_bodies + ls + (idx / 10)] as usize;
                let elem = idx % 10;
                let cs = model_u[d.u_child_ptr + p] as usize;
                let ce = model_u[d.u_child_ptr + p + 1] as usize;
                if cs < ce {
                    let mut acc = work[base + d.w_crb + p * 10 + elem];
                    let mut ci = cs;
                    while ci < ce {
                        let child = model_u[d.u_child_ids + ci] as usize;
                        acc += work[base + d.w_crb + child * 10 + elem];
                        ci += 1;
                    }
                    work[base + d.w_crb + p * 10 + elem] = acc;
                }
                idx += 32;
            }
            sync_cube();
            step += 1;
        }
    }

    // 2b. 32-lane parallel tree-sparse CRBA assembly directly into CSR `mat[m_sp_mass]`.
    let mut i = lane;
    while i < d.nv {
        let body = model_u[d.u_dof_body + i] as usize;
        let crb_at = base + d.w_crb + body * 10;
        let cd_i = base + d.w_cdof + i * 6;
        let ixx = work[crb_at];
        let iyy = work[crb_at + 1];
        let izz = work[crb_at + 2];
        let ixy = work[crb_at + 3];
        let ixz = work[crb_at + 4];
        let iyz = work[crb_at + 5];
        let hx = work[crb_at + 6];
        let hy = work[crb_at + 7];
        let hz = work[crb_at + 8];
        let mass = work[crb_at + 9];
        let wx = work[cd_i];
        let wy = work[cd_i + 1];
        let wz = work[cd_i + 2];
        let vx = work[cd_i + 3];
        let vy = work[cd_i + 4];
        let vz = work[cd_i + 5];
        let b0 = ixx * wx + ixy * wy + ixz * wz + (hy * vz - hz * vy);
        let b1 = ixy * wx + iyy * wy + iyz * wz + (hz * vx - hx * vz);
        let b2 = ixz * wx + iyz * wy + izz * wz + (hx * vy - hy * vx);
        let b3 = (wy * hz - wz * hy) + mass * vx;
        let b4 = (wz * hx - wx * hz) + mass * vy;
        let b5 = (wx * hy - wy * hx) + mass * vz;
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
            val += work[cd_j] * b0
                + work[cd_j + 1] * b1
                + work[cd_j + 2] * b2
                + work[cd_j + 3] * b3
                + work[cd_j + 4] * b4
                + work[cd_j + 5] * b5;
            mat[mat_base + d.m_sp_mass + p] = val;
            p += 1;
        }
        i += 32;
    }
    sync_cube();
    if !for_vjp {
        sparse_chol_factor_32(
            model_u,
            mat,
            mat_base + d.m_sp_mass,
            mat_base + d.m_sp_chol,
            lane,
            d,
        );

        // 3. 32-lane level-parallel RNEA for bias forces (gravity + Coriolis + centrifugal).
        let grav_disabled = (d.disableflags & (1u32 << 6u32)) != 0u32;
        if lane < 6 {
            let mut v = 0.0f32;
            if lane >= 3 && !grav_disabled {
                v = -model_f[d.f_opts + (lane - 3)];
            }
            work[base + d.w_cacc + lane] = v;
        }
        sync_cube();
        let mut lv = 1usize;
        while lv <= d.max_depth {
            let ls = model_u[d.u_level_ptr + lv] as usize;
            let le = model_u[d.u_level_ptr + lv + 1] as usize;
            let total = (le - ls) * 6;
            let mut idx = lane;
            while idx < total {
                let b = model_u[d.u_level_bodies + ls + (idx / 6)] as usize;
                let m = idx % 6;
                let p = model_u[d.u_parent + b] as usize;
                let jt = model_u[d.u_jtype + b];
                let da = model_u[d.u_dadr + b] as usize;
                let width = joint_dof_width(jt, d.has_ball);
                let mut a_val = work[base + d.w_cacc + p * 6 + m];
                let mut k = 0usize;
                while k < width {
                    a_val += work[base + d.w_cdof_dot + (da + k) * 6 + m] * mat[v_off + da + k];
                    k += 1;
                }
                work[base + d.w_cacc + b * 6 + m] = a_val;
                idx += 32;
            }
            sync_cube();
            lv += 1;
        }

        // 3b. 32-lane parallel per-body cfrc[b] = I_b * cacc[b] + cvel[b] x_f (I_b * cvel[b]).
        let mut b = 1usize + lane;
        while b < d.nb {
            let ci_at = base + d.w_cinert + b * 10;
            let ca_at = base + d.w_cacc + b * 6;
            let cv_at = base + d.w_cvel + b * 6;
            let cf_at = base + d.w_cfrc + b * 6;

            let ixx = work[ci_at];
            let iyy = work[ci_at + 1];
            let izz = work[ci_at + 2];
            let ixy = work[ci_at + 3];
            let ixz = work[ci_at + 4];
            let iyz = work[ci_at + 5];
            let hx = work[ci_at + 6];
            let hy = work[ci_at + 7];
            let hz = work[ci_at + 8];
            let mass = work[ci_at + 9];

            let vwx = work[cv_at];
            let vwy = work[cv_at + 1];
            let vwz = work[cv_at + 2];
            let vvx = work[cv_at + 3];
            let vvy = work[cv_at + 4];
            let vvz = work[cv_at + 5];
            let pm0 = ixx * vwx + ixy * vwy + ixz * vwz + (hy * vvz - hz * vvy);
            let pm1 = ixy * vwx + iyy * vwy + iyz * vwz + (hz * vvx - hx * vvz);
            let pm2 = ixz * vwx + iyz * vwy + izz * vwz + (hx * vvy - hy * vvx);
            let pm3 = (vwy * hz - vwz * hy) + mass * vvx;
            let pm4 = (vwz * hx - vwx * hz) + mass * vvy;
            let pm5 = (vwx * hy - vwy * hx) + mass * vvz;
            let vw = Vec3::new(vwx, vwy, vwz);
            let vv = Vec3::new(vvx, vvy, vvz);
            let p_tau = Vec3::new(pm0, pm1, pm2);
            let p_lin = Vec3::new(pm3, pm4, pm5);
            let xf_tau = vw.cross(p_tau).add(vv.cross(p_lin));
            let xf_lin = vw.cross(p_lin);

            let awx = work[ca_at];
            let awy = work[ca_at + 1];
            let awz = work[ca_at + 2];
            let avx = work[ca_at + 3];
            let avy = work[ca_at + 4];
            let avz = work[ca_at + 5];
            let mut f0 = ixx * awx + ixy * awy + ixz * awz + (hy * avz - hz * avy) + xf_tau.x;
            let mut f1 = ixy * awx + iyy * awy + iyz * awz + (hz * avx - hx * avz) + xf_tau.y;
            let mut f2 = ixz * awx + iyz * awy + izz * awz + (hx * avy - hy * avx) + xf_tau.z;
            let mut f3 = (awy * hz - awz * hy) + mass * avx + xf_lin.x;
            let mut f4 = (awz * hx - awx * hz) + mass * avy + xf_lin.y;
            let mut f5 = (awx * hy - awy * hx) + mass * avz + xf_lin.z;

            let gcomp = model_f[d.f_gravcomp + b];
            if !grav_disabled && gcomp != 0.0f32 {
                let f_comp = Vec3::new(
                    model_f[d.f_opts] * mass * gcomp,
                    model_f[d.f_opts + 1] * mass * gcomp,
                    model_f[d.f_opts + 2] * mass * gcomp,
                );
                let t_comp = Vec3::load_mut(work, base + d.w_xipos + b * 3).cross(f_comp);
                f0 += t_comp.x;
                f1 += t_comp.y;
                f2 += t_comp.z;
                f3 += f_comp.x;
                f4 += f_comp.y;
                f5 += f_comp.z;
            }
            work[cf_at] = f0;
            work[cf_at + 1] = f1;
            work[cf_at + 2] = f2;
            work[cf_at + 3] = f3;
            work[cf_at + 4] = f4;
            work[cf_at + 5] = f5;
            b += 32;
        }
        sync_cube();

        if d.max_depth > 1 {
            let mut step = 0usize;
            while step < d.max_depth - 1 {
                let parent_lv = d.max_depth - 1 - step;
                let ls = model_u[d.u_level_ptr + parent_lv] as usize;
                let le = model_u[d.u_level_ptr + parent_lv + 1] as usize;
                let total = (le - ls) * 6;
                let mut idx = lane;
                while idx < total {
                    let p = model_u[d.u_level_bodies + ls + (idx / 6)] as usize;
                    let m = idx % 6;
                    let cs = model_u[d.u_child_ptr + p] as usize;
                    let ce = model_u[d.u_child_ptr + p + 1] as usize;
                    if cs < ce {
                        let mut acc = work[base + d.w_cfrc + p * 6 + m];
                        let mut ci = cs;
                        while ci < ce {
                            let child = model_u[d.u_child_ids + ci] as usize;
                            acc += work[base + d.w_cfrc + child * 6 + m];
                            ci += 1;
                        }
                        work[base + d.w_cfrc + p * 6 + m] = acc;
                    }
                    idx += 32;
                }
                sync_cube();
                step += 1;
            }
        }

        let mut i = lane;
        while i < d.nv {
            let body = model_u[d.u_dof_body + i] as usize;
            let mut s = 0.0f32;
            let mut m = 0usize;
            while m < 6 {
                s += work[base + d.w_cdof + i * 6 + m] * work[base + d.w_cfrc + body * 6 + m];
                m += 1;
            }
            mat[mat_base + d.m_bias + i] = s;
            i += 32;
        }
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

/// Stage up to 4 contacts per lane into `work[w_row_j + (lane*4 + local_n)*10..+10]`
/// during a 32-lane parallel narrowphase wave.
///
/// Encoding: `ncon = (lane << 3) | local_n` (`local_n <= 4 < 8`), so `ncon >> 3`
/// always identifies the owning lane without altering existing narrowphase call sites.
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
    let local_n = ncon & 7usize;
    if local_n < 4usize {
        let lane_id = ncon >> 3usize;
        let at = base + d.w_row_j + (lane_id * 4 + local_n) * 10;
        pos.store(work, at);
        normal.store(work, at + 3);
        work[at + 6] = dist;
        work[at + 7] = pair_idx as f32;
        work[at + 8] = b1 as f32;
        work[at + 9] = b2 as f32;
        next_ncon = ncon + 1;
    }
    next_ncon
}

/// Exclusive prefix sum over 32 floats in `mat[m_scan..m_scan+32]`; writes total into `mat[m_aux + 2]`.
#[cube]
fn scan_32_lane0(mat: &mut [f32], mat_base: usize, lane: usize, #[comptime] d: ForestDims) {
    if lane == 0 {
        let mut acc = 0.0f32;
        let mut k = 0usize;
        while k < 32 {
            let v = mat[mat_base + d.m_scan + k];
            mat[mat_base + d.m_scan + k] = acc;
            acc += v;
            k += 1;
        }
        mat[mat_base + d.m_aux + 2] = acc;
    }
}

/// Detect all active contacts across explicit pairs and assemble constraint rows
/// cooperatively across all 32 lanes (deterministic order, zero atomics).
#[cube]
fn detect_and_build_constraints(
    model_u: &[u32],
    model_f: &[f32],
    friction_scale: f32,
    restitution: f32,
    work: &mut [f32],
    base: usize,
    mat: &mut [f32],
    mat_base: usize,
    lane: usize,
    #[comptime] d: ForestDims,
) {
    let q_off = mat_base + d.m_q_cur;
    let v_off = mat_base + d.m_v_cur;
    let dt = model_f[d.f_opts + 3];
    let impratio = model_f[d.f_opts + 4];
    let refsafe = (d.disableflags & (1u32 << 11u32)) == 0u32;
    let equality_disabled = (d.disableflags & (1u32 << 1u32)) != 0u32;
    let limits_disabled = (d.disableflags & (1u32 << 3u32)) != 0u32;
    let contacts_disabled = (d.disableflags & (1u32 << 4u32)) != 0u32;

    let mut ncon_total = 0usize;
    if !contacts_disabled {
        let mut p_base = 0usize;
        while p_base < d.npair {
            let mut ncon = lane << 3usize;
            let p = p_base + lane;
            if p < d.npair {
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
                } else if (!d.has_hfield || (k1 != GEOM_HFIELD && k2 != GEOM_HFIELD))
                    && (!d.has_box_terrain || (k1 != GEOM_BOX_TERRAIN && k2 != GEOM_BOX_TERRAIN))
                {
                    let diff = p2.sub(p1);
                    let lim = rb1 + rb2 + margin;
                    if diff.dot(diff) >= lim * lim {
                        may_touch = false;
                    }
                }

                if may_touch {
                    if d.has_plane_sphere && k1 == GEOM_PLANE && k2 == GEOM_SPHERE {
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
                    } else if d.has_plane_capsule && k1 == GEOM_PLANE && k2 == GEOM_CAPSULE {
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
                    } else if d.has_plane_box && k1 == GEOM_PLANE && k2 == GEOM_BOX {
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
                    } else if d.has_plane_cylinder && k1 == GEOM_PLANE && k2 == GEOM_CYLINDER {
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
                    } else if d.has_sphere_sphere && k1 == GEOM_SPHERE && k2 == GEOM_SPHERE {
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
                    } else if d.has_sphere_capsule && k1 == GEOM_SPHERE && k2 == GEOM_CAPSULE {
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
                    } else if d.has_capsule_capsule
                        && k1 == GEOM_CAPSULE
                        && (k2 == GEOM_CAPSULE || k2 == GEOM_CYLINDER)
                    {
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
                    } else if d.has_sphere_box && k1 == GEOM_SPHERE && k2 == GEOM_BOX {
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
                    } else if d.has_sphere_cylinder && k1 == GEOM_SPHERE && k2 == GEOM_CYLINDER {
                        let local = mat3_tmul_vec(work, m2_at, p1.sub(p2));
                        let z_c = min(max(local.z, -s2.y), s2.y);
                        let r_xy = (local.x * local.x + local.y * local.y).sqrt();
                        let mut x_c = local.x;
                        let mut y_c = local.y;
                        if r_xy > s2.x && r_xy > 1e-10f32 {
                            let inv = s2.x / r_xy;
                            x_c = local.x * inv;
                            y_c = local.y * inv;
                        }
                        let closest = p2.add(mat3_mul_vec(work, m2_at, Vec3::new(x_c, y_c, z_c)));
                        let diff = closest.sub(p1);
                        let dist_c = diff.dot(diff).sqrt();
                        let dist = dist_c - s1.x;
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
                                let hq =
                                    sample_hfield_gpu(model_u, model_f, hf_id, loc.x, loc.y, d);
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
                                            let n_hf = mat3_mul_vec(
                                                work,
                                                m2_at,
                                                Vec3::new(hq.x, hq.y, hq.z),
                                            );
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
                                    ci += 1;
                                }
                            } else if k1 == GEOM_CYLINDER {
                                // Smooth rolling-rim contact: project terrain normal perpendicular
                                // to cylinder axis so contact tracks tire bottom at any spin angle.
                                let axis = mat3_col(work, m1_at, 2);
                                let loc_c = mat3_tmul_vec(work, m2_at, p1.sub(p2));
                                let hq0 =
                                    sample_hfield_gpu(model_u, model_f, hf_id, loc_c.x, loc_c.y, d);
                                if hq0.z > 0.0f32 {
                                    let n0 =
                                        mat3_mul_vec(work, m2_at, Vec3::new(hq0.x, hq0.y, hq0.z));
                                    let radial = n0.sub(axis.scale(n0.dot(axis)));
                                    let r_norm = radial.dot(radial).sqrt();
                                    let fb = mat3_col(work, m1_at, 0);
                                    let mut dx = -fb.x;
                                    let mut dy = -fb.y;
                                    let mut dz = -fb.z;
                                    if r_norm > 1e-6f32 {
                                        let inv_r = -1.0f32 / r_norm;
                                        dx = radial.x * inv_r;
                                        dy = radial.y * inv_r;
                                        dz = radial.z * inv_r;
                                    }
                                    let down_dir = Vec3::new(dx, dy, dz);
                                    let mut si = 0usize;
                                    while si < 2 {
                                        let sz = if si == 0 { -s1.y } else { s1.y };
                                        let pt = p1.add(axis.scale(sz)).add(down_dir.scale(s1.x));
                                        let loc = mat3_tmul_vec(work, m2_at, pt.sub(p2));
                                        let hq = sample_hfield_gpu(
                                            model_u, model_f, hf_id, loc.x, loc.y, d,
                                        );
                                        if hq.z > 0.0f32 && loc.z >= base_z {
                                            let dist = (loc.z - hq.w) * hq.z;
                                            if dist < margin {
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
                                            }
                                        }
                                        si += 1;
                                    }
                                }
                            } else if k1 == GEOM_ELLIPSOID {
                                let loc_c = mat3_tmul_vec(work, m2_at, p1.sub(p2));
                                let hq0 =
                                    sample_hfield_gpu(model_u, model_f, hf_id, loc_c.x, loc_c.y, d);
                                if hq0.z > 0.0f32 {
                                    let n0 =
                                        mat3_mul_vec(work, m2_at, Vec3::new(hq0.x, hq0.y, hq0.z));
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
                                            let n_hf = mat3_mul_vec(
                                                work,
                                                m2_at,
                                                Vec3::new(hq.x, hq.y, hq.z),
                                            );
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
                                        let vv =
                                            Vec3::load(model_f, d.f_mesh_verts + (vadr + vi) * 3);
                                        let pt = p1.add(mat3_mul_vec(work, m1_at, vv));
                                        let loc = mat3_tmul_vec(work, m2_at, pt.sub(p2));
                                        let hq = sample_hfield_gpu(
                                            model_u, model_f, hf_id, loc.x, loc.y, d,
                                        );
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
                    } else if d.has_box_terrain && k2 == GEOM_BOX_TERRAIN && k1 != GEOM_PLANE {
                        // Since GEOM_BOX_TERRAIN == 8 is highest tag, normalized pair always has k2 == GEOM_BOX_TERRAIN.
                        let bt_u = model_u[d.u_geom_dataid + g2];
                        if bt_u != NONE_U32 {
                            ncon = collide_box_terrain_gpu(
                                model_u,
                                model_f,
                                work,
                                base,
                                ncon,
                                p,
                                out_b1,
                                out_b2,
                                n_sign,
                                k1,
                                p1,
                                m1_at,
                                s1,
                                bt_u as usize,
                                margin,
                                d,
                            );
                        }
                    } else if (d.has_ellipsoid || d.has_mesh)
                        && k1 != GEOM_PLANE
                        && k2 != GEOM_HFIELD
                        && k2 != GEOM_BOX_TERRAIN
                        && (k1 == GEOM_ELLIPSOID
                            || k2 == GEOM_ELLIPSOID
                            || k1 == GEOM_MESH
                            || k2 == GEOM_MESH)
                    {
                        ncon = convex_mpr_emit(
                            model_u, model_f, work, base, ncon, p, out_b1, out_b2, n_sign, g1, k1,
                            p1, m1_at, s1, g2, k2, p2, m2_at, s2, d,
                        );
                    }
                }
            }
            let local_cnt = ncon & 7usize;
            let wave_any = plane_sum(local_cnt as f32);
            if wave_any >= 0.5f32 {
                mat[mat_base + d.m_scan + lane] = local_cnt as f32;
                sync_cube();
                scan_32_lane0(mat, mat_base, lane, d);
                sync_cube();
                let off = mat[mat_base + d.m_scan + lane] as usize;
                let added = mat[mat_base + d.m_aux + 2] as usize;
                let mut c = 0usize;
                while c < local_cnt {
                    let dst = ncon_total + off + c;
                    if dst < d.max_con {
                        let st = base + d.w_row_j + (lane * 4 + c) * 10;
                        let pos = Vec3::load_mut(work, st);
                        let normal = Vec3::load_mut(work, st + 3);
                        let dist = work[st + 6];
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

                        pos.store(work, base + d.w_con_pos + dst * 3);
                        n.store(work, base + d.w_con_norm + dst * 3);
                        t1.store(work, base + d.w_con_t1 + dst * 3);
                        t2.store(work, base + d.w_con_t2 + dst * 3);
                        work[base + d.w_con_dist + dst] = dist;
                        work[base + d.w_con_meta + dst * 4] = work[st + 7];
                        work[base + d.w_con_meta + dst * 4 + 1] = work[st + 8];
                        work[base + d.w_con_meta + dst * 4 + 2] = work[st + 9];
                        work[base + d.w_con_meta + dst * 4 + 3] = 0.0f32;
                    }
                    c += 1;
                }
                if ncon_total + added < d.max_con {
                    ncon_total += added;
                } else {
                    ncon_total = d.max_con;
                }
                sync_cube();
            }
            p_base += 32;
        }
    }
    let ncon = ncon_total;

    // Build constraint rows (equalities + joint/tendon limits + contacts).
    let mut nrow = 0usize;
    let mut nec = 0usize;

    // 0. Bilateral equality constraints (Connect=0, Weld=1, Joint=2; comptime-gated).
    if d.has_equality && !equality_disabled {
        if lane == 0 {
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
                            let mut pos = mat[q_off + qa1] - c0;
                            let mut iw = model_f[d.f_dof_invw + da1];
                            let mut vel = mat[v_off + da1];
                            if o2 != NONE_U32 {
                                let qa2 = (o2 >> 16u32) as usize;
                                let da2 = (o2 & 0xffffu32) as usize;
                                let y = mat[q_off + qa2];
                                let poly = c0 + y * (c1 + y * (c2 + y * (c3 + y * c4)));
                                let dpoly =
                                    c1 + y * (2.0f32 * c2 + y * (3.0f32 * c3 + y * 4.0f32 * c4));
                                pos = mat[q_off + qa1] - poly;
                                work[j_at + da2] = work[j_at + da2] - dpoly;
                                iw += model_f[d.f_dof_invw + da2];
                                vel -= dpoly * mat[v_off + da2];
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
                                    vel += work[j_at + k] * mat[v_off + k];
                                    k += 1;
                                }
                                work[base + d.w_row_aref + nrow] =
                                    -kbi.y * vel - kbi.x * kbi.z * err_k;
                                work[base + d.w_row_d + nrow] = 1.0f32 / r_p;
                                work[base + d.w_row_bilat + nrow] = 1.0f32;
                                let m_at = base + d.w_row_meta + nrow * 6;
                                work[m_at] = -20000.0f32 - (ei as f32);
                                work[m_at + 1] = ax as f32;
                                work[m_at + 2] = kbi.x;
                                work[m_at + 3] = kbi.y;
                                work[m_at + 4] = kbi.z;
                                work[m_at + 5] = pos_imp;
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
                                        vel += jk * mat[v_off + k];
                                        iw_r += jk * jk * model_f[d.f_dof_invw + k];
                                        k += 1;
                                    }
                                    let r_r = max(
                                        max(iw_r, 1e-12f32) * (1.0f32 - kbi.z) / kbi.z,
                                        1e-12f32,
                                    );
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
            mat[mat_base + d.m_aux] = nrow as f32;
        }
        sync_cube();
        nrow = mat[mat_base + d.m_aux] as usize;
    }

    if !limits_disabled {
        let mut b_base = 1usize;
        while b_base < d.nb {
            let b = b_base + lane;
            let mut active = false;
            let mut da = 0usize;
            let mut dist = 0.0f32;
            let mut sign = 1.0f32;
            let mut jmargin = 0.0f32;
            if b < d.nb {
                let jt = model_u[d.u_jtype + b];
                if jt != JTYPE_FREE && (!d.has_ball || jt != JTYPE_BALL) {
                    da = model_u[d.u_dadr + b] as usize;
                    let qa = model_u[d.u_qadr + b] as usize;
                    if model_u[d.u_jnt_limited + da] != 0u32 {
                        let q = mat[q_off + qa];
                        let r_lo = model_f[d.f_jnt_range + da * 2];
                        let r_hi = model_f[d.f_jnt_range + da * 2 + 1];
                        jmargin = model_f[d.f_jnt_margin + da];
                        if q - r_lo < jmargin {
                            active = true;
                            dist = q - r_lo;
                            sign = 1.0f32;
                        } else if r_hi - q < jmargin {
                            active = true;
                            dist = r_hi - q;
                            sign = -1.0f32;
                        }
                    }
                }
            }
            let act_f = if active { 1.0f32 } else { 0.0f32 };
            let any_lim = plane_sum(act_f);
            if any_lim >= 0.5f32 {
                mat[mat_base + d.m_scan + lane] = act_f;
                sync_cube();
                scan_32_lane0(mat, mat_base, lane, d);
                sync_cube();
                let off = mat[mat_base + d.m_scan + lane] as usize;
                let added = mat[mat_base + d.m_aux + 2] as usize;
                if active {
                    let row_i = nrow + off;
                    if row_i < d.max_rows {
                        let pos = dist - jmargin;
                        let vel = sign * mat[v_off + da];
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
                        let j_at = base + d.w_row_j + row_i * d.nv;
                        let mut k = 0usize;
                        while k < d.nv {
                            work[j_at + k] = 0.0f32;
                            k += 1;
                        }
                        work[j_at + da] = sign;
                        work[base + d.w_row_aref + row_i] = -kbi.y * vel - kbi.x * kbi.z * pos;
                        work[base + d.w_row_d + row_i] = 1.0f32 / r_val;
                        work[base + d.w_row_bilat + row_i] = 0.0f32;
                        let m_at = base + d.w_row_meta + row_i * 6;
                        work[m_at] = -1.0f32 - (da as f32);
                        work[m_at + 1] = sign;
                        work[m_at + 2] = kbi.x;
                        work[m_at + 3] = kbi.y;
                        work[m_at + 4] = kbi.z;
                        work[m_at + 5] = pos;
                    }
                }
                if nrow + added < d.max_rows {
                    nrow += added;
                } else {
                    nrow = d.max_rows;
                }
                sync_cube();
            }
            b_base += 32;
        }
        // 1b. Tendon limits (comptime-gated).
        if d.has_tendon {
            if lane == 0 {
                let mut ti = 0usize;
                while ti < d.ntendon {
                    let lim = model_u[d.u_tendon_meta + ti * 4 + 3];
                    if lim != 0u32 && nrow < d.max_rows {
                        let tv =
                            eval_tendon_gpu(model_u, model_f, mat, mat_base, work, base, ti, d);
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
                mat[mat_base + d.m_aux] = nrow as f32;
            }
            sync_cube();
            nrow = mat[mat_base + d.m_aux] as usize;
        }
    }

    // 2. 32-lane parallel contact constraint rows (1 single ancestor walk per contact).
    let mut c_base = 0usize;
    while c_base < ncon {
        let ci = c_base + lane;
        let mut p = 0usize;
        let mut pos_pen = 1.0f32;
        let mut dim = 1u32;
        let mut row_cnt = 0usize;
        let mut ec_cnt = 0usize;
        if ci < ncon {
            p = work[base + d.w_con_meta + ci * 4] as usize;
            let cdist = work[base + d.w_con_dist + ci];
            pos_pen = cdist - (model_f[d.f_pair_margin + p] - model_f[d.f_pair_gap + p]);
            if pos_pen < 0.0f32 {
                dim = model_u[d.u_pair_dim + p];
                if d.has_elliptic_cone && dim > 1u32 {
                    ec_cnt = 1usize;
                } else if dim <= 1u32 {
                    row_cnt = 1usize;
                } else {
                    row_cnt = 4usize;
                }
            }
        }
        mat[mat_base + d.m_scan + lane] = row_cnt as f32;
        sync_cube();
        scan_32_lane0(mat, mat_base, lane, d);
        sync_cube();
        let row_off = mat[mat_base + d.m_scan + lane] as usize;
        let row_added = mat[mat_base + d.m_aux + 2] as usize;
        let mut ec_off = 0usize;
        let mut ec_added = 0usize;
        if d.has_elliptic_cone {
            sync_cube();
            mat[mat_base + d.m_scan + lane] = ec_cnt as f32;
            sync_cube();
            scan_32_lane0(mat, mat_base, lane, d);
            sync_cube();
            ec_off = mat[mat_base + d.m_scan + lane] as usize;
            ec_added = mat[mat_base + d.m_aux + 2] as usize;
        }

        if row_cnt > 0 || ec_cnt > 0 {
            let b1 = work[base + d.w_con_meta + ci * 4 + 1] as usize;
            let b2 = work[base + d.w_con_meta + ci * 4 + 2] as usize;
            let cpos = Vec3::load_mut(work, base + d.w_con_pos + ci * 3);
            let cn = Vec3::load_mut(work, base + d.w_con_norm + ci * 3);
            let ct1 = Vec3::load_mut(work, base + d.w_con_t1 + ci * 3);
            let ct2 = Vec3::load_mut(work, base + d.w_con_t2 + ci * 3);
            let sr0 = model_f[d.f_pair_solref + p * 2];
            let sr1_raw = model_f[d.f_pair_solref + p * 2 + 1];
            let mut sr1 = 0.0f32;
            sr1 = sr1_raw;
            if sr1_raw > 0.0f32 && restitution != 0.0f32 {
                sr1 = max(sr1_raw * (1.0f32 - 0.5f32 * restitution), 0.1f32);
            }
            let kbi = eval_kbimp_gpu(
                sr0,
                sr1,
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
            let mu1 = max(model_f[d.f_pair_fric + p * 2] * friction_scale, 1e-5f32);
            let mu2 = max(model_f[d.f_pair_fric + p * 2 + 1] * friction_scale, 1e-5f32);

            if d.has_elliptic_cone && ec_cnt > 0 {
                let ec_i = nec + ec_off;
                if ec_i < d.max_ec {
                    let r0 = max(iw_base * (1.0f32 - kbi.z) / kbi.z, 1e-12f32);
                    let j0 = base + d.w_ec_j + ec_i * 3 * d.nv;
                    let j1 = j0 + d.nv;
                    let j2 = j1 + d.nv;
                    let mut k = 0usize;
                    while k < d.nv {
                        work[j0 + k] = 0.0f32;
                        work[j1 + k] = 0.0f32;
                        work[j2 + k] = 0.0f32;
                        k += 1;
                    }
                    let tn = cpos.cross(cn);
                    let tt1 = cpos.cross(ct1);
                    let tt2 = cpos.cross(ct2);
                    let mut v0 = 0.0f32;
                    let mut v1 = 0.0f32;
                    let mut v2 = 0.0f32;
                    let mut cur = 0usize;
                    cur = b2;
                    while cur > 0 {
                        let jt = model_u[d.u_jtype + cur];
                        let da = model_u[d.u_dadr + cur] as usize;
                        let width = joint_dof_width(jt, d.has_ball);
                        let mut k = 0usize;
                        while k < width {
                            let dof = da + k;
                            let cd = base + d.w_cdof + dof * 6;
                            let cw0 = work[cd];
                            let cw1 = work[cd + 1];
                            let cw2 = work[cd + 2];
                            let cv0 = work[cd + 3];
                            let cv1 = work[cd + 4];
                            let cv2 = work[cd + 5];
                            let vn = cw0 * tn.x
                                + cw1 * tn.y
                                + cw2 * tn.z
                                + cv0 * cn.x
                                + cv1 * cn.y
                                + cv2 * cn.z;
                            let vt1 = cw0 * tt1.x
                                + cw1 * tt1.y
                                + cw2 * tt1.z
                                + cv0 * ct1.x
                                + cv1 * ct1.y
                                + cv2 * ct1.z;
                            let vt2 = cw0 * tt2.x
                                + cw1 * tt2.y
                                + cw2 * tt2.z
                                + cv0 * ct2.x
                                + cv1 * ct2.y
                                + cv2 * ct2.z;
                            work[j0 + dof] = work[j0 + dof] + vn;
                            work[j1 + dof] = work[j1 + dof] + vt1;
                            work[j2 + dof] = work[j2 + dof] + vt2;
                            let qd = mat[v_off + dof];
                            v0 += vn * qd;
                            v1 += vt1 * qd;
                            v2 += vt2 * qd;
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
                            let cd = base + d.w_cdof + dof * 6;
                            let cw0 = work[cd];
                            let cw1 = work[cd + 1];
                            let cw2 = work[cd + 2];
                            let cv0 = work[cd + 3];
                            let cv1 = work[cd + 4];
                            let cv2 = work[cd + 5];
                            let vn = cw0 * tn.x
                                + cw1 * tn.y
                                + cw2 * tn.z
                                + cv0 * cn.x
                                + cv1 * cn.y
                                + cv2 * cn.z;
                            let vt1 = cw0 * tt1.x
                                + cw1 * tt1.y
                                + cw2 * tt1.z
                                + cv0 * ct1.x
                                + cv1 * ct1.y
                                + cv2 * ct1.z;
                            let vt2 = cw0 * tt2.x
                                + cw1 * tt2.y
                                + cw2 * tt2.z
                                + cv0 * ct2.x
                                + cv1 * ct2.y
                                + cv2 * ct2.z;
                            work[j0 + dof] = work[j0 + dof] - vn;
                            work[j1 + dof] = work[j1 + dof] - vt1;
                            work[j2 + dof] = work[j2 + dof] - vt2;
                            let qd = mat[v_off + dof];
                            v0 -= vn * qd;
                            v1 -= vt1 * qd;
                            v2 -= vt2 * qd;
                            k += 1;
                        }
                        cur = model_u[d.u_parent + cur] as usize;
                    }
                    let ec_m = base + d.w_ec_meta + ec_i * 6;
                    work[ec_m] = -kbi.y * v0 - kbi.x * kbi.z * pos_pen;
                    work[ec_m + 1] = -kbi.y * v1;
                    work[ec_m + 2] = -kbi.y * v2;
                    work[ec_m + 3] = 1.0f32 / r0;
                    work[ec_m + 4] = mu1;
                    work[ec_m + 5] = mu2;
                    work[base + d.w_ec_ci + ec_i] = ci as f32;
                }
            } else if row_cnt == 1usize {
                let r0 = nrow + row_off;
                if r0 < d.max_rows {
                    let r_val = max(iw_base * (1.0f32 - kbi.z) / kbi.z, 1e-12f32);
                    let j0 = base + d.w_row_j + r0 * d.nv;
                    let mut k = 0usize;
                    while k < d.nv {
                        work[j0 + k] = 0.0f32;
                        k += 1;
                    }
                    let tn = cpos.cross(cn);
                    let mut vel = 0.0f32;
                    let mut cur = 0usize;
                    cur = b2;
                    while cur > 0 {
                        let jt = model_u[d.u_jtype + cur];
                        let da = model_u[d.u_dadr + cur] as usize;
                        let width = joint_dof_width(jt, d.has_ball);
                        let mut k = 0usize;
                        while k < width {
                            let dof = da + k;
                            let cd = base + d.w_cdof + dof * 6;
                            let vn = work[cd] * tn.x
                                + work[cd + 1] * tn.y
                                + work[cd + 2] * tn.z
                                + work[cd + 3] * cn.x
                                + work[cd + 4] * cn.y
                                + work[cd + 5] * cn.z;
                            work[j0 + dof] = work[j0 + dof] + vn;
                            vel += vn * mat[v_off + dof];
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
                            let cd = base + d.w_cdof + dof * 6;
                            let vn = work[cd] * tn.x
                                + work[cd + 1] * tn.y
                                + work[cd + 2] * tn.z
                                + work[cd + 3] * cn.x
                                + work[cd + 4] * cn.y
                                + work[cd + 5] * cn.z;
                            work[j0 + dof] = work[j0 + dof] - vn;
                            vel -= vn * mat[v_off + dof];
                            k += 1;
                        }
                        cur = model_u[d.u_parent + cur] as usize;
                    }
                    work[base + d.w_row_aref + r0] = -kbi.y * vel - kbi.x * kbi.z * pos_pen;
                    work[base + d.w_row_d + r0] = 1.0f32 / r_val;
                    work[base + d.w_row_bilat + r0] = 0.0f32;
                    let m_at = base + d.w_row_meta + r0 * 6;
                    work[m_at] = ci as f32;
                    work[m_at + 1] = 0.0f32;
                    work[m_at + 2] = kbi.x;
                    work[m_at + 3] = kbi.y;
                    work[m_at + 4] = kbi.z;
                    work[m_at + 5] = pos_pen;
                }
            } else if row_cnt == 4usize {
                let r0 = nrow + row_off;
                if r0 + 3 < d.max_rows {
                    let j0 = base + d.w_row_j + r0 * d.nv;
                    let j1 = j0 + d.nv;
                    let j2 = j1 + d.nv;
                    let j3 = j2 + d.nv;
                    let mut k = 0usize;
                    while k < d.nv {
                        work[j0 + k] = 0.0f32;
                        work[j1 + k] = 0.0f32;
                        work[j2 + k] = 0.0f32;
                        work[j3 + k] = 0.0f32;
                        k += 1;
                    }
                    let tn = cpos.cross(cn);
                    let tt1 = cpos.cross(ct1);
                    let tt2 = cpos.cross(ct2);
                    let mut vn_acc = 0.0f32;
                    let mut vt1_acc = 0.0f32;
                    let mut vt2_acc = 0.0f32;
                    let mut cur = 0usize;
                    cur = b2;
                    while cur > 0 {
                        let jt = model_u[d.u_jtype + cur];
                        let da = model_u[d.u_dadr + cur] as usize;
                        let width = joint_dof_width(jt, d.has_ball);
                        let mut k = 0usize;
                        while k < width {
                            let dof = da + k;
                            let cd = base + d.w_cdof + dof * 6;
                            let cw0 = work[cd];
                            let cw1 = work[cd + 1];
                            let cw2 = work[cd + 2];
                            let cv0 = work[cd + 3];
                            let cv1 = work[cd + 4];
                            let cv2 = work[cd + 5];
                            let vn = cw0 * tn.x
                                + cw1 * tn.y
                                + cw2 * tn.z
                                + cv0 * cn.x
                                + cv1 * cn.y
                                + cv2 * cn.z;
                            let vt1 = cw0 * tt1.x
                                + cw1 * tt1.y
                                + cw2 * tt1.z
                                + cv0 * ct1.x
                                + cv1 * ct1.y
                                + cv2 * ct1.z;
                            let vt2 = cw0 * tt2.x
                                + cw1 * tt2.y
                                + cw2 * tt2.z
                                + cv0 * ct2.x
                                + cv1 * ct2.y
                                + cv2 * ct2.z;
                            let m1 = mu1 * vt1;
                            let m2 = mu2 * vt2;
                            work[j0 + dof] = work[j0 + dof] + (vn + m1);
                            work[j1 + dof] = work[j1 + dof] + (vn - m1);
                            work[j2 + dof] = work[j2 + dof] + (vn + m2);
                            work[j3 + dof] = work[j3 + dof] + (vn - m2);
                            let qd = mat[v_off + dof];
                            vn_acc += vn * qd;
                            vt1_acc += vt1 * qd;
                            vt2_acc += vt2 * qd;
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
                            let cd = base + d.w_cdof + dof * 6;
                            let cw0 = work[cd];
                            let cw1 = work[cd + 1];
                            let cw2 = work[cd + 2];
                            let cv0 = work[cd + 3];
                            let cv1 = work[cd + 4];
                            let cv2 = work[cd + 5];
                            let vn = cw0 * tn.x
                                + cw1 * tn.y
                                + cw2 * tn.z
                                + cv0 * cn.x
                                + cv1 * cn.y
                                + cv2 * cn.z;
                            let vt1 = cw0 * tt1.x
                                + cw1 * tt1.y
                                + cw2 * tt1.z
                                + cv0 * ct1.x
                                + cv1 * ct1.y
                                + cv2 * ct1.z;
                            let vt2 = cw0 * tt2.x
                                + cw1 * tt2.y
                                + cw2 * tt2.z
                                + cv0 * ct2.x
                                + cv1 * ct2.y
                                + cv2 * ct2.z;
                            let m1 = mu1 * vt1;
                            let m2 = mu2 * vt2;
                            work[j0 + dof] = work[j0 + dof] - (vn + m1);
                            work[j1 + dof] = work[j1 + dof] - (vn - m1);
                            work[j2 + dof] = work[j2 + dof] - (vn + m2);
                            work[j3 + dof] = work[j3 + dof] - (vn - m2);
                            let qd = mat[v_off + dof];
                            vn_acc -= vn * qd;
                            vt1_acc -= vt1 * qd;
                            vt2_acc -= vt2 * qd;
                            k += 1;
                        }
                        cur = model_u[d.u_parent + cur] as usize;
                    }
                    let iw1 = iw_base * (1.0f32 + mu1 * mu1) * 2.0f32 * mu1 * mu1 / impratio;
                    let iw2 = iw_base * (1.0f32 + mu2 * mu2) * 2.0f32 * mu2 * mu2 / impratio;
                    let d1 = 1.0f32 / max(iw1 * (1.0f32 - kbi.z) / kbi.z, 1e-12f32);
                    let d2 = 1.0f32 / max(iw2 * (1.0f32 - kbi.z) / kbi.z, 1e-12f32);
                    let pen_term = -kbi.x * kbi.z * pos_pen;
                    let vels0 = vn_acc + mu1 * vt1_acc;
                    let vels1 = vn_acc - mu1 * vt1_acc;
                    let vels2 = vn_acc + mu2 * vt2_acc;
                    let vels3 = vn_acc - mu2 * vt2_acc;

                    work[base + d.w_row_aref + r0] = -kbi.y * vels0 + pen_term;
                    work[base + d.w_row_aref + r0 + 1] = -kbi.y * vels1 + pen_term;
                    work[base + d.w_row_aref + r0 + 2] = -kbi.y * vels2 + pen_term;
                    work[base + d.w_row_aref + r0 + 3] = -kbi.y * vels3 + pen_term;
                    work[base + d.w_row_d + r0] = d1;
                    work[base + d.w_row_d + r0 + 1] = d1;
                    work[base + d.w_row_d + r0 + 2] = d2;
                    work[base + d.w_row_d + r0 + 3] = d2;
                    let mut fi = 0usize;
                    while fi < 4 {
                        let ri = r0 + fi;
                        work[base + d.w_row_bilat + ri] = 0.0f32;
                        let m_at = base + d.w_row_meta + ri * 6;
                        work[m_at] = ci as f32;
                        work[m_at + 1] = fi as f32;
                        work[m_at + 2] = kbi.x;
                        work[m_at + 3] = kbi.y;
                        work[m_at + 4] = kbi.z;
                        work[m_at + 5] = pos_pen;
                        fi += 1;
                    }
                }
            }
        }
        if nrow + row_added < d.max_rows {
            nrow += row_added;
        } else {
            nrow = d.max_rows;
        }
        if d.has_elliptic_cone {
            if nec + ec_added < d.max_ec {
                nec += ec_added;
            } else {
                nec = d.max_ec;
            }
        }
        sync_cube();
        c_base += 32;
    }

    if lane == 0 {
        mat[mat_base + d.m_aux] = nrow as f32;
        mat[mat_base + d.m_aux + 1] = nec as f32;
    }
    sync_cube();
}

/// Stage 1 of a forward physics substep: FK, CRBA, RNEA, actuator/passive forces, smooth
/// unconstrained solve, collision narrowphase, and constraint Jacobian assembly.
///
/// Writes handoff state (`M_sp`, `qacc_smooth`, `nrow`, `nec`, plus `L_sp` when `has_noslip`)
/// into `work` so `k_forest_step_post` runs Primal Newton + integration with much lower register
/// pressure and higher Apple GPU occupancy.
#[cube]
#[allow(clippy::too_many_arguments)]
fn run_forest_substep_pre(
    model_u: &[u32],
    model_f: &[f32],
    ctrl: &[f32],
    friction: &[f32],
    com: &[f32],
    dr_params: &[f32],
    work: &mut [f32],
    mat: &mut [f32],
    mat_base: usize,
    tape_buf: &mut [f32],
    w: usize,
    lane: usize,
    substep: u32,
    #[comptime] record: bool,
    #[comptime] d: ForestDims,
) {
    let base = w * d.work_fwd_stride;
    let q_off = mat_base + d.m_q_cur;
    let v_off = mat_base + d.m_v_cur;
    let u_off = w * d.nu;
    let com_off = w * 3;
    let dr_off = w * 6;
    let mass_scale = dr_params[dr_off];
    let kp_scale = dr_params[dr_off + 1];
    let kv_scale = dr_params[dr_off + 2];
    let motor_strength = dr_params[dr_off + 3];
    let jfric_scale = dr_params[dr_off + 4];
    let restitution = dr_params[dr_off + 5];
    let fric_scale = friction[w];

    // Record pre-step qpos/qvel/ctrl into tape before integration overwrites Shared state in-place.
    if record {
        let t_at = (w * d.substeps + (substep as usize)) * d.tape_stride;
        let off_v = t_at + d.nq;
        let off_u = off_v + d.nv;
        let mut i = lane;
        while i < d.nq {
            tape_buf[t_at + i] = mat[q_off + i];
            i += 32;
        }
        let mut i = lane;
        while i < d.nv {
            tape_buf[off_v + i] = mat[v_off + i];
            i += 32;
        }
        let mut i = lane;
        while i < d.nu {
            tape_buf[off_u + i] = ctrl[u_off + i];
            i += 32;
        }
    }

    compute_kin_and_dyn(
        model_u, model_f, com, com_off, mass_scale, work, base, mat, mat_base, lane, false, d,
    );

    // 32-lane parallel actuator + passive forces -> rhs = qfrc_act + qfrc_passive - bias.
    let passive_disabled = (d.disableflags & (1u32 << 5u32)) != 0u32;
    let act_disabled = (d.disableflags & (1u32 << 10u32)) != 0u32;
    let clampctrl_disabled = (d.disableflags & (1u32 << 7u32)) != 0u32;
    let mut i = lane;
    while i < d.nv {
        let mut f_tot = -mat[mat_base + d.m_bias + i];
        if !passive_disabled {
            f_tot -= (model_f[d.f_damping + i] * jfric_scale) * mat[v_off + i];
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
            let gain = model_f[d.f_act_kp + i] * kp_scale;
            let mut force = gain * u;
            if (flags & 8u32) != 0u32 {
                force -= (model_f[d.f_act_kq + i] * kp_scale) * (gear * mat[q_off + qa]);
                force -= (model_f[d.f_act_kv + i] * kv_scale) * (gear * mat[v_off + i]);
            }
            if (flags & 2u32) != 0u32 {
                force = min(
                    max(force, model_f[d.f_act_afrc + i * 2] * motor_strength),
                    model_f[d.f_act_afrc + i * 2 + 1] * motor_strength,
                );
            }
            let mut tau = gear * force;
            if (flags & 4u32) != 0u32 {
                tau = min(
                    max(tau, model_f[d.f_act_frclim + i * 2] * motor_strength),
                    model_f[d.f_act_frclim + i * 2 + 1] * motor_strength,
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
                    let tv = eval_tendon_gpu(model_u, model_f, mat, mat_base, work, base, ti, d);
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
                        mat,
                        mat_base,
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
                    length = gear * mat[q_off + qa];
                    velocity = gear * mat[v_off + da];
                    valid = true;
                }
                if valid {
                    let mut gain = 0.0f32;
                    gain = model_f[gp_at] * kp_scale;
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
                            + (model_f[bp_at + 1] * kp_scale) * length
                            + (model_f[bp_at + 2] * kv_scale) * velocity;
                    } else if btype == 2u32 {
                        bias = eval_muscle_bias_gpu(model_f, bp_at, lr0, lr1, length);
                    }
                    let mut force = gain * u + bias;
                    if (aflags & 2u32) != 0u32 {
                        force = min(
                            max(force, model_f[p_at + 3] * motor_strength),
                            model_f[p_at + 4] * motor_strength,
                        );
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

    // 32-lane parallel contact detection + constraint row assembly.
    detect_and_build_constraints(
        model_u,
        model_f,
        fric_scale,
        restitution,
        work,
        base,
        mat,
        mat_base,
        lane,
        d,
    );

    // Spill compact handoff state (`M_sp`, `qacc_smooth`, `nrow`, `nec`) into L2-resident `work`
    // for `k_forest_step_post`.
    let mut p = lane;
    while p < d.nnz {
        work[base + d.w_handoff_mass + p] = mat[mat_base + d.m_sp_mass + p];
        if d.has_noslip {
            work[base + d.w_handoff_chol + p] = mat[mat_base + d.m_sp_chol + p];
        }
        p += 32;
    }
    let mut i = lane;
    while i < d.nv {
        work[base + d.w_handoff_qacc_sm + i] = mat[mat_base + d.m_qacc_sm + i];
        i += 32;
    }
    if lane == 0 {
        work[base + d.w_handoff_aux] = mat[mat_base + d.m_aux];
        work[base + d.w_handoff_aux + 1] = mat[mat_base + d.m_aux + 1];
    }
    sync_cube();
}

/// Stage 2a of a forward physics substep: warm-start comparison, Primal Newton + Line Search,
/// and optional noslip post-processing. Leaves `qacc_con` in `mat[mat_base + d.m_qacc]`.
#[cube]
#[allow(clippy::too_many_arguments)]
fn run_forest_substep_newton(
    model_u: &[u32],
    model_f: &[f32],
    dr_params: &[f32],
    work: &mut [f32],
    mat: &mut [f32],
    mat_base: usize,
    w: usize,
    lane: usize,
    #[comptime] d: ForestDims,
) {
    let base = w * d.work_fwd_stride;
    let v_off = mat_base + d.m_v_cur;
    let dr_off = w * 6;
    let jfric_scale = dr_params[dr_off + 4];
    let dt = model_f[d.f_opts + 3];

    // Load compact handoff state (`M_sp`, `qacc_smooth`, `nrow`, `nec`) from `work` into Shared.
    // Note: `mat[m_wdir]` holds the warm-start `qacc_con` loaded by the caller, and `mat[m_qacc]`
    // starts at `qacc_smooth`, eliminating dedicated `m_qacc_sm`/`m_qacc_con` slots in Shared.
    let mut p = lane;
    while p < d.nnz {
        mat[mat_base + d.m_sp_mass + p] = work[base + d.w_handoff_mass + p];
        if d.has_noslip {
            mat[mat_base + d.m_sp_chol + p] = work[base + d.w_handoff_chol + p];
        }
        p += 32;
    }
    let mut i = lane;
    while i < d.nv {
        mat[mat_base + d.m_qacc + i] = work[base + d.w_handoff_qacc_sm + i];
        i += 32;
    }
    sync_cube();
    let nrow = work[base + d.w_handoff_aux] as usize;
    let mut nec = 0usize;
    if d.has_elliptic_cone {
        nec = work[base + d.w_handoff_aux + 1] as usize;
    }
    let impratio = model_f[d.f_opts + 4];
    if nrow > 0 || nec > 0 || d.has_frictionloss {
        let mut cost_sm = 0.0f32;
        let mut cost_warm = 0.0f32;
        // Coalesced 32-lane dot products for warm-start vs smooth primal cost,
        // caching `ja_sm` in `w_row_aux[2*r]` and `ja_w` in `w_row_aux[2*r + 1]` for iter 0.
        if d.nv <= 64usize {
            let lane1 = lane + 32usize;
            let mut sm0 = 0.0f32;
            let mut w0 = 0.0f32;
            let mut sm1 = 0.0f32;
            let mut w1 = 0.0f32;
            if lane < d.nv {
                sm0 = mat[mat_base + d.m_qacc + lane];
                w0 = mat[mat_base + d.m_wdir + lane];
            }
            if lane1 < d.nv {
                sm1 = mat[mat_base + d.m_qacc + lane1];
                w1 = mat[mat_base + d.m_wdir + lane1];
            }
            let mut r = 0usize;
            while r < nrow {
                let j_at = base + d.w_row_j + r * d.nv;
                let mut sm_p = 0.0f32;
                let mut w_p = 0.0f32;
                if lane < d.nv {
                    let jk = work[j_at + lane];
                    sm_p += jk * sm0;
                    w_p += jk * w0;
                }
                if lane1 < d.nv {
                    let jk = work[j_at + lane1];
                    sm_p += jk * sm1;
                    w_p += jk * w1;
                }
                let aref = work[base + d.w_row_aref + r];
                let ja_sm = plane_sum(sm_p) - aref;
                let ja_w = plane_sum(w_p) - aref;
                if lane == 0 {
                    work[base + d.w_row_aux + r * 2] = ja_sm;
                    work[base + d.w_row_aux + r * 2 + 1] = ja_w;
                }
                let dw = work[base + d.w_row_d + r];
                let bilat = work[base + d.w_row_bilat + r] > 0.5f32;
                if bilat || ja_sm < 0.0f32 {
                    cost_sm += 0.5f32 * dw * ja_sm * ja_sm;
                }
                if bilat || ja_w < 0.0f32 {
                    cost_warm += 0.5f32 * dw * ja_w * ja_w;
                }
                r += 1;
            }
        } else {
            let mut r = 0usize;
            while r < nrow {
                let j_at = base + d.w_row_j + r * d.nv;
                let mut sm_p = 0.0f32;
                let mut w_p = 0.0f32;
                let mut k = lane;
                while k < d.nv {
                    let jk = work[j_at + k];
                    sm_p += jk * mat[mat_base + d.m_qacc + k];
                    w_p += jk * mat[mat_base + d.m_wdir + k];
                    k += 32;
                }
                let aref = work[base + d.w_row_aref + r];
                let ja_sm = plane_sum(sm_p) - aref;
                let ja_w = plane_sum(w_p) - aref;
                if lane == 0 {
                    work[base + d.w_row_aux + r * 2] = ja_sm;
                    work[base + d.w_row_aux + r * 2 + 1] = ja_w;
                }
                let dw = work[base + d.w_row_d + r];
                let bilat = work[base + d.w_row_bilat + r] > 0.5f32;
                if bilat || ja_sm < 0.0f32 {
                    cost_sm += 0.5f32 * dw * ja_sm * ja_sm;
                }
                if bilat || ja_w < 0.0f32 {
                    cost_warm += 0.5f32 * dw * ja_w * ja_w;
                }
                r += 1;
            }
        }
        if d.has_elliptic_cone {
            let mut cost_sm_e = 0.0f32;
            let mut cost_warm_e = 0.0f32;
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
                    let as_k = mat[mat_base + d.m_qacc + k];
                    let aw_k = mat[mat_base + d.m_wdir + k];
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
                cost_sm_e += eval_elliptic_gpu(rs0, rs1, rs2, d0, mu1, mu2, impratio).cost;
                cost_warm_e += eval_elliptic_gpu(rw0, rw1, rw2, d0, mu1, mu2, impratio).cost;
                e += 32;
            }
            cost_sm += plane_sum(cost_sm_e);
            cost_warm += plane_sum(cost_warm_e);
        }
        if d.has_frictionloss {
            let mut c_sm_f = 0.0f32;
            let mut c_w_f = 0.0f32;
            let mut i = lane;
            while i < d.nv {
                let fl = model_f[d.f_floss + i] * jfric_scale;
                if fl > 0.0f32 {
                    let aref = -model_f[d.f_floss_b + i] * mat[mat_base + d.m_v_cur + i];
                    let dw = model_f[d.f_floss_dw + i];
                    let rf = fl / dw;
                    let rs = mat[mat_base + d.m_qacc + i] - aref;
                    if rs <= -rf {
                        c_sm_f += fl * (-0.5f32 * rf - rs);
                    } else if rs >= rf {
                        c_sm_f += fl * (rs - 0.5f32 * rf);
                    } else {
                        c_sm_f += 0.5f32 * dw * rs * rs;
                    }
                    let rw = mat[mat_base + d.m_wdir + i] - aref;
                    if rw <= -rf {
                        c_w_f += fl * (-0.5f32 * rf - rw);
                    } else if rw >= rf {
                        c_w_f += fl * (rw - 0.5f32 * rf);
                    } else {
                        c_w_f += 0.5f32 * dw * rw * rw;
                    }
                }
                i += 32;
            }
            cost_sm += plane_sum(c_sm_f);
            cost_warm += plane_sum(c_w_f);
        }

        // Add 0.5 * (warm - qacc_sm)^T M (warm - qacc_sm) via tree-sparse matvec.
        let mut i = lane;
        while i < d.nv {
            mat[mat_base + d.m_dir + i] =
                mat[mat_base + d.m_wdir + i] - mat[mat_base + d.m_qacc + i];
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
        // Initialize `mat[m_wdir]` = `M * (qacc - qacc_sm)` and `w_row_aux[2*r]` = initial residual.
        if cost_warm < cost_sm {
            let mut i = lane;
            while i < d.nv {
                mat[mat_base + d.m_qacc + i] = mat[mat_base + d.m_wdir + i];
                mat[mat_base + d.m_wdir + i] = mat[mat_base + d.m_grad + i];
                i += 32;
            }
            let mut r = lane;
            while r < nrow {
                work[base + d.w_row_aux + r * 2] = work[base + d.w_row_aux + r * 2 + 1];
                r += 32;
            }
        } else {
            let mut i = lane;
            while i < d.nv {
                mat[mat_base + d.m_wdir + i] = 0.0f32;
                i += 32;
            }
        }
        sync_cube();

        // 32-lane cooperative incremental primal Newton iterations in Shared<[f32]>.
        // Carries `M*(qacc - qacc_sm)` in `mat[m_wdir]` and `res = J*qacc - aref` in `w_row_aux[2*r]`,
        // skipping inactive rows completely and reusing factored L when active set is unchanged.
        let mut floss_act0 = 0u32;
        let mut floss_act1 = 0u32;
        let mut iter = 0usize;
        while iter < d.iterations {
            if d.nv <= 64usize && !d.has_elliptic_cone {
                let lane1 = lane + 32usize;
                let mut g0 = 0.0f32;
                let mut g1 = 0.0f32;
                if lane < d.nv {
                    g0 = mat[mat_base + d.m_wdir + lane];
                }
                if lane1 < d.nv {
                    g1 = mat[mat_base + d.m_wdir + lane1];
                }
                let mut diff_p = 0.0f32;
                let mut r = lane;
                while r < nrow {
                    let res = work[base + d.w_row_aux + r * 2];
                    let bilat = work[base + d.w_row_bilat + r] > 0.5f32;
                    let act_f = if bilat || res < 0.0f32 {
                        1.0f32
                    } else {
                        0.0f32
                    };
                    if iter > 0 && work[base + d.w_row_act + r] != act_f {
                        diff_p = 1.0f32;
                    }
                    work[base + d.w_row_act + r] = act_f;
                    r += 32;
                }
                if d.has_frictionloss {
                    if lane < d.nv {
                        let fl = model_f[d.f_floss + lane] * jfric_scale;
                        let mut act = 0u32;
                        if fl > 0.0f32 {
                            let aref =
                                -model_f[d.f_floss_b + lane] * mat[mat_base + d.m_v_cur + lane];
                            let dw = model_f[d.f_floss_dw + lane];
                            let rf = fl / dw;
                            let res = mat[mat_base + d.m_qacc + lane] - aref;
                            if res <= -rf {
                                g0 -= fl;
                            } else if res >= rf {
                                g0 += fl;
                            } else {
                                g0 += dw * res;
                                act = 1u32;
                            }
                        }
                        if iter > 0 && floss_act0 != act {
                            diff_p = 1.0f32;
                        }
                        floss_act0 = act;
                    }
                    if lane1 < d.nv {
                        let fl = model_f[d.f_floss + lane1] * jfric_scale;
                        let mut act = 0u32;
                        if fl > 0.0f32 {
                            let aref =
                                -model_f[d.f_floss_b + lane1] * mat[mat_base + d.m_v_cur + lane1];
                            let dw = model_f[d.f_floss_dw + lane1];
                            let rf = fl / dw;
                            let res = mat[mat_base + d.m_qacc + lane1] - aref;
                            if res <= -rf {
                                g1 -= fl;
                            } else if res >= rf {
                                g1 += fl;
                            } else {
                                g1 += dw * res;
                                act = 1u32;
                            }
                        }
                        if iter > 0 && floss_act1 != act {
                            diff_p = 1.0f32;
                        }
                        floss_act1 = act;
                    }
                }
                let set_changed = iter == 0 || plane_sum(diff_p) > 0.5f32;
                if set_changed {
                    scatter_sparse_to_hess_32(
                        model_u,
                        mat,
                        mat_base + d.m_sp_mass,
                        mat_base + d.m_hess,
                        lane,
                        d,
                    );
                } else {
                    sync_cube();
                }

                // Fused Pass 1 + Pass 2: read each active Jacobian row ONCE for both
                // register-accumulated gradient `(g0, g1)` and rank-1 Hessian update.
                let mut r = 0usize;
                while r < nrow {
                    if work[base + d.w_row_act + r] > 0.5f32 {
                        let j_at = base + d.w_row_j + r * d.nv;
                        let dw = work[base + d.w_row_d + r];
                        let wr = dw * work[base + d.w_row_aux + r * 2];
                        let mut j0 = 0.0f32;
                        let mut j1 = 0.0f32;
                        if lane < d.nv {
                            j0 = work[j_at + lane];
                            g0 += wr * j0;
                        }
                        if lane1 < d.nv {
                            j1 = work[j_at + lane1];
                            g1 += wr * j1;
                        }
                        if set_changed {
                            hess_add_rank1_regs_32(
                                mat,
                                mat_base + d.m_hess,
                                dw,
                                j0,
                                j1,
                                lane,
                                d.nv,
                            );
                        }
                    }
                    r += 1;
                }
                let mut g_sq_p = 0.0f32;
                if lane < d.nv {
                    g_sq_p += g0 * g0;
                    mat[mat_base + d.m_grad + lane] = -g0;
                }
                if lane1 < d.nv {
                    g_sq_p += g1 * g1;
                    mat[mat_base + d.m_grad + lane1] = -g1;
                }
                let g_sq = plane_sum(g_sq_p);
                if g_sq < 1e-12f32 {
                    break;
                }
                if set_changed {
                    if d.has_frictionloss {
                        if lane < d.nv && floss_act0 != 0u32 {
                            let diag_i = ((lane * (lane + 1)) >> 1usize) + lane;
                            mat[mat_base + d.m_hess + diag_i] =
                                mat[mat_base + d.m_hess + diag_i] + model_f[d.f_floss_dw + lane];
                        }
                        if lane1 < d.nv && floss_act1 != 0u32 {
                            let diag_i = ((lane1 * (lane1 + 1)) >> 1usize) + lane1;
                            mat[mat_base + d.m_hess + diag_i] =
                                mat[mat_base + d.m_hess + diag_i] + model_f[d.f_floss_dw + lane1];
                        }
                    }
                    sync_cube();
                    chol_factor_32(mat, mat_base + d.m_hess, mat_base + d.m_aux, lane, d.nv);
                } else {
                    sync_cube();
                }
            } else {
                let mut i = lane;
                while i < d.nv {
                    mat[mat_base + d.m_grad + i] = mat[mat_base + d.m_wdir + i];
                    i += 32;
                }
                let mut diff_p = 0.0f32;
                let mut r = lane;
                while r < nrow {
                    let res = work[base + d.w_row_aux + r * 2];
                    let bilat = work[base + d.w_row_bilat + r] > 0.5f32;
                    let act_f = if bilat || res < 0.0f32 {
                        1.0f32
                    } else {
                        0.0f32
                    };
                    if iter > 0 && !d.has_elliptic_cone && work[base + d.w_row_act + r] != act_f {
                        diff_p = 1.0f32;
                    }
                    work[base + d.w_row_act + r] = act_f;
                    r += 32;
                }
                if d.has_frictionloss {
                    if d.nv <= 64usize {
                        if lane < d.nv {
                            let fl = model_f[d.f_floss + lane] * jfric_scale;
                            let mut act = 0u32;
                            if fl > 0.0f32 {
                                let aref =
                                    -model_f[d.f_floss_b + lane] * mat[mat_base + d.m_v_cur + lane];
                                let dw = model_f[d.f_floss_dw + lane];
                                let rf = fl / dw;
                                let res = mat[mat_base + d.m_qacc + lane] - aref;
                                if res > -rf && res < rf {
                                    act = 1u32;
                                }
                            }
                            if iter > 0 && !d.has_elliptic_cone && floss_act0 != act {
                                diff_p = 1.0f32;
                            }
                            floss_act0 = act;
                        }
                        let lane1 = lane + 32usize;
                        if lane1 < d.nv {
                            let fl = model_f[d.f_floss + lane1] * jfric_scale;
                            let mut act = 0u32;
                            if fl > 0.0f32 {
                                let aref = -model_f[d.f_floss_b + lane1]
                                    * mat[mat_base + d.m_v_cur + lane1];
                                let dw = model_f[d.f_floss_dw + lane1];
                                let rf = fl / dw;
                                let res = mat[mat_base + d.m_qacc + lane1] - aref;
                                if res > -rf && res < rf {
                                    act = 1u32;
                                }
                            }
                            if iter > 0 && !d.has_elliptic_cone && floss_act1 != act {
                                diff_p = 1.0f32;
                            }
                            floss_act1 = act;
                        }
                    } else {
                        let mut i = lane;
                        while i < d.nv {
                            let fl = model_f[d.f_floss + i] * jfric_scale;
                            let mut act_f = 0.0f32;
                            if fl > 0.0f32 {
                                let aref =
                                    -model_f[d.f_floss_b + i] * mat[mat_base + d.m_v_cur + i];
                                let dw = model_f[d.f_floss_dw + i];
                                let rf = fl / dw;
                                let res = mat[mat_base + d.m_qacc + i] - aref;
                                if res > -rf && res < rf {
                                    act_f = 1.0f32;
                                }
                            }
                            if iter > 0
                                && !d.has_elliptic_cone
                                && work[base + d.w_floss_act + i] != act_f
                            {
                                diff_p = 1.0f32;
                            }
                            work[base + d.w_floss_act + i] = act_f;
                            i += 32;
                        }
                    }
                }
                let set_changed = iter == 0 || d.has_elliptic_cone || plane_sum(diff_p) > 0.5f32;
                sync_cube();

                // Pass 1: gradient over ONLY active rows (zero global reads for inactive rows).
                let mut r = 0usize;
                while r < nrow {
                    if work[base + d.w_row_act + r] > 0.5f32 {
                        let j_at = base + d.w_row_j + r * d.nv;
                        let wr = work[base + d.w_row_d + r] * work[base + d.w_row_aux + r * 2];
                        let mut k = lane;
                        while k < d.nv {
                            let jk = work[j_at + k];
                            if jk != 0.0f32 {
                                mat[mat_base + d.m_grad + k] =
                                    mat[mat_base + d.m_grad + k] + wr * jk;
                            }
                            k += 32;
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
                                }
                                i += 32;
                            }
                        }
                        e += 1;
                    }
                }
                if d.has_frictionloss {
                    let mut i = lane;
                    while i < d.nv {
                        let fl = model_f[d.f_floss + i] * jfric_scale;
                        if fl > 0.0f32 {
                            let aref = -model_f[d.f_floss_b + i] * mat[mat_base + d.m_v_cur + i];
                            let dw = model_f[d.f_floss_dw + i];
                            let rf = fl / dw;
                            let res = mat[mat_base + d.m_qacc + i] - aref;
                            let mut g_add = dw * res;
                            if res <= -rf {
                                g_add = -fl;
                            } else if res >= rf {
                                g_add = fl;
                            }
                            mat[mat_base + d.m_grad + i] = mat[mat_base + d.m_grad + i] + g_add;
                        }
                        i += 32;
                    }
                }
                let mut g_sq_p = 0.0f32;
                let mut i = lane;
                while i < d.nv {
                    let gi = mat[mat_base + d.m_grad + i];
                    g_sq_p += gi * gi;
                    mat[mat_base + d.m_grad + i] = -gi;
                    i += 32;
                }
                let g_sq = plane_sum(g_sq_p);
                if g_sq < 1e-12f32 {
                    break;
                }

                // Pass 2: rebuild & factor H only if active set changed (or elliptic cone).
                if set_changed {
                    scatter_sparse_to_hess_32(
                        model_u,
                        mat,
                        mat_base + d.m_sp_mass,
                        mat_base + d.m_hess,
                        lane,
                        d,
                    );
                    let mut r = 0usize;
                    while r < nrow {
                        if work[base + d.w_row_act + r] > 0.5f32 {
                            let j_at = base + d.w_row_j + r * d.nv;
                            let dw = work[base + d.w_row_d + r];
                            hess_add_rank1_32(
                                work,
                                j_at,
                                dw,
                                mat,
                                mat_base + d.m_hess,
                                mat_base + d.m_row_buf,
                                lane,
                                d.nv,
                            );
                        }
                        r += 1;
                    }
                    if d.nv > 32usize && d.nv <= 64usize {
                        sync_cube();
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
                                        let row_i = (i * (i + 1)) >> 1usize;
                                        let h0 = ev.h00 * ji0 + ev.h01 * ji1 + ev.h02 * ji2;
                                        let h1 = ev.h01 * ji0 + ev.h11 * ji1 + ev.h12 * ji2;
                                        let h2 = ev.h02 * ji0 + ev.h12 * ji1 + ev.h22 * ji2;
                                        let mut j = 0usize;
                                        while j <= i {
                                            let v = h0 * work[j0 + j]
                                                + h1 * work[j1 + j]
                                                + h2 * work[j2 + j];
                                            if v != 0.0f32 {
                                                mat[mat_base + d.m_hess + row_i + j] =
                                                    mat[mat_base + d.m_hess + row_i + j] + v;
                                            }
                                            j += 1;
                                        }
                                    }
                                    i += 32;
                                }
                            }
                            e += 1;
                        }
                        sync_cube();
                    }
                    if d.has_frictionloss {
                        if d.nv <= 64usize {
                            if lane < d.nv && floss_act0 != 0u32 {
                                let diag_i = ((lane * (lane + 1)) >> 1usize) + lane;
                                mat[mat_base + d.m_hess + diag_i] = mat
                                    [mat_base + d.m_hess + diag_i]
                                    + model_f[d.f_floss_dw + lane];
                            }
                            let lane1 = lane + 32usize;
                            if lane1 < d.nv && floss_act1 != 0u32 {
                                let diag_i = ((lane1 * (lane1 + 1)) >> 1usize) + lane1;
                                mat[mat_base + d.m_hess + diag_i] = mat
                                    [mat_base + d.m_hess + diag_i]
                                    + model_f[d.f_floss_dw + lane1];
                            }
                        } else {
                            let mut i = lane;
                            while i < d.nv {
                                let fl = model_f[d.f_floss + i] * jfric_scale;
                                if fl > 0.0f32 && work[base + d.w_floss_act + i] > 0.5f32 {
                                    let diag_i = ((i * (i + 1)) >> 1usize) + i;
                                    mat[mat_base + d.m_hess + diag_i] = mat
                                        [mat_base + d.m_hess + diag_i]
                                        + model_f[d.f_floss_dw + i];
                                }
                                i += 32;
                            }
                        }
                        sync_cube();
                    }
                    chol_factor_32(mat, mat_base + d.m_hess, mat_base + d.m_aux, lane, d.nv);
                }
            }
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
                let di = mat[mat_base + d.m_dir + i];
                g0_p += di * mat[mat_base + d.m_wdir + i];
                h0_p += di * mat[mat_base + d.m_rhs + i];
                i += 32;
            }
            let g0 = plane_sum(g0_p);
            let h0 = plane_sum(h0_p);

            // Coalesced 32-lane `jd = J_r · dir` (`jb = res` is already stored in `w_row_aux[2*r]`).
            if d.nv <= 64usize {
                let lane1 = lane + 32usize;
                let mut dir0 = 0.0f32;
                let mut dir1 = 0.0f32;
                if lane < d.nv {
                    dir0 = mat[mat_base + d.m_dir + lane];
                }
                if lane1 < d.nv {
                    dir1 = mat[mat_base + d.m_dir + lane1];
                }
                let mut r = 0usize;
                while r < nrow {
                    let j_at = base + d.w_row_j + r * d.nv;
                    let mut jd_p = 0.0f32;
                    if lane < d.nv {
                        jd_p += work[j_at + lane] * dir0;
                    }
                    if lane1 < d.nv {
                        jd_p += work[j_at + lane1] * dir1;
                    }
                    let jd = plane_sum(jd_p);
                    if lane == 0 {
                        work[base + d.w_row_aux + r * 2 + 1] = jd;
                    }
                    r += 1;
                }
            } else {
                let mut r = 0usize;
                while r < nrow {
                    let j_at = base + d.w_row_j + r * d.nv;
                    let mut jd_p = 0.0f32;
                    let mut k = lane;
                    while k < d.nv {
                        jd_p += work[j_at + k] * mat[mat_base + d.m_dir + k];
                        k += 32;
                    }
                    let jd = plane_sum(jd_p);
                    if lane == 0 {
                        work[base + d.w_row_aux + r * 2 + 1] = jd;
                    }
                    r += 1;
                }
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

            // Hoist loop-invariant frictionloss parameters into registers for `nv <= 64` so
            // the 8-iteration line search avoids reloading `model_f` + `Shared` every iteration.
            let mut fl0 = 0.0f32;
            let mut dw0 = 0.0f32;
            let mut rf0 = 0.0f32;
            let mut r0_base = 0.0f32;
            let mut d0 = 0.0f32;
            let mut fl1 = 0.0f32;
            let mut dw1 = 0.0f32;
            let mut rf1 = 0.0f32;
            let mut r1_base = 0.0f32;
            let mut d1_reg = 0.0f32;
            if d.has_frictionloss && d.nv <= 64 {
                if lane < d.nv {
                    fl0 = model_f[d.f_floss + lane] * jfric_scale;
                    if fl0 > 0.0f32 {
                        let aref0 = -model_f[d.f_floss_b + lane] * mat[mat_base + d.m_v_cur + lane];
                        dw0 = model_f[d.f_floss_dw + lane];
                        rf0 = fl0 / dw0;
                        r0_base = mat[mat_base + d.m_qacc + lane] - aref0;
                        d0 = mat[mat_base + d.m_dir + lane];
                    }
                }
                let lane1 = lane + 32;
                if lane1 < d.nv {
                    fl1 = model_f[d.f_floss + lane1] * jfric_scale;
                    if fl1 > 0.0f32 {
                        let aref1 =
                            -model_f[d.f_floss_b + lane1] * mat[mat_base + d.m_v_cur + lane1];
                        dw1 = model_f[d.f_floss_dw + lane1];
                        rf1 = fl1 / dw1;
                        r1_base = mat[mat_base + d.m_qacc + lane1] - aref1;
                        d1_reg = mat[mat_base + d.m_dir + lane1];
                    }
                }
            }

            let mut ls_lo = 0.0f32;
            let mut ls_hi = 2.0f32;
            let mut ls_has_hi = false;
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
                if d.has_frictionloss {
                    if d.nv <= 64 {
                        if fl0 > 0.0f32 {
                            let res = r0_base + alpha * d0;
                            if res <= -rf0 {
                                d1_p -= fl0 * d0;
                            } else if res >= rf0 {
                                d1_p += fl0 * d0;
                            } else {
                                d1_p += dw0 * res * d0;
                                d2_p += dw0 * d0 * d0;
                            }
                        }
                        if fl1 > 0.0f32 {
                            let res = r1_base + alpha * d1_reg;
                            if res <= -rf1 {
                                d1_p -= fl1 * d1_reg;
                            } else if res >= rf1 {
                                d1_p += fl1 * d1_reg;
                            } else {
                                d1_p += dw1 * res * d1_reg;
                                d2_p += dw1 * d1_reg * d1_reg;
                            }
                        }
                    } else {
                        let mut i = lane;
                        while i < d.nv {
                            let fl = model_f[d.f_floss + i] * jfric_scale;
                            if fl > 0.0f32 {
                                let aref =
                                    -model_f[d.f_floss_b + i] * mat[mat_base + d.m_v_cur + i];
                                let dw = model_f[d.f_floss_dw + i];
                                let rf = fl / dw;
                                let di = mat[mat_base + d.m_dir + i];
                                let res = (mat[mat_base + d.m_qacc + i] - aref) + alpha * di;
                                if res <= -rf {
                                    d1_p -= fl * di;
                                } else if res >= rf {
                                    d1_p += fl * di;
                                } else {
                                    d1_p += dw * res * di;
                                    d2_p += dw * di * di;
                                }
                            }
                            i += 32;
                        }
                    }
                }
                let d1 = g0 + alpha * h0 + plane_sum(d1_p);
                let d2 = h0 + plane_sum(d2_p);
                if f32::abs(d1) < 1e-8f32 {
                    break;
                }
                if d1 < 0.0f32 {
                    ls_lo = alpha;
                } else {
                    ls_hi = alpha;
                    ls_has_hi = true;
                }
                let mut next = min(alpha * 2.0f32, 2.0f32);
                if ls_has_hi {
                    next = 0.5f32 * (ls_lo + ls_hi);
                }
                if d2 > 1e-14f32 {
                    let cand = alpha - d1 / d2;
                    if cand > ls_lo && cand < ls_hi {
                        next = cand;
                    }
                }
                let diff = f32::abs(next - alpha);
                alpha = next;
                if diff < 1e-7f32 {
                    break;
                }
                ls += 1;
            }

            let mut step_sq_p = 0.0f32;
            let mut i = lane;
            while i < d.nv {
                let delta = alpha * mat[mat_base + d.m_dir + i];
                mat[mat_base + d.m_qacc + i] = mat[mat_base + d.m_qacc + i] + delta;
                mat[mat_base + d.m_wdir + i] =
                    mat[mat_base + d.m_wdir + i] + alpha * mat[mat_base + d.m_rhs + i];
                step_sq_p += delta * delta;
                i += 32;
            }
            let mut r = lane;
            while r < nrow {
                work[base + d.w_row_aux + r * 2] =
                    work[base + d.w_row_aux + r * 2] + alpha * work[base + d.w_row_aux + r * 2 + 1];
                r += 32;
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
                let vk = mat[v_off + k];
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
    sync_cube();
}

/// Stage 2b of a forward physics substep: `implicitfast` / `eulerdamp` tree-sparse solve,
/// Euler velocity update, optional contact force readout, and optional tape tail.
/// Needs NO `m_hess` in Shared (`3,308 B` for G1 -> max 8 TG/core occupancy).
#[cube]
#[allow(clippy::too_many_arguments)]
fn run_forest_substep_integrate(
    model_u: &[u32],
    model_f: &[f32],
    dr_params: &[f32],
    work: &mut [f32],
    mat: &mut [f32],
    mat_base: usize,
    tape_buf: &mut [f32],
    contact_forces: &mut [f32],
    w: usize,
    lane: usize,
    substep: u32,
    #[comptime] record: bool,
    #[comptime] compute_contact_forces: bool,
    #[comptime] d: ForestDims,
) {
    let base = w * d.work_fwd_stride;
    let v_off = mat_base + d.m_v_cur;
    let dr_off = w * 6;
    let kv_scale = dr_params[dr_off + 2];
    let jfric_scale = dr_params[dr_off + 4];
    let dt = model_f[d.f_opts + 3];
    let impratio = model_f[d.f_opts + 4];
    let passive_disabled = (d.disableflags & (1u32 << 5u32)) != 0u32;

    let nrow = work[base + d.w_handoff_aux] as usize;
    let mut nec = 0usize;
    if d.has_elliptic_cone {
        nec = work[base + d.w_handoff_aux + 1] as usize;
    }

    // Stage 2: implicitfast / eulerdamp post-solve M_eff * qacc_int = M * qacc_con
    // via tree-sparse Cholesky (M_eff adds only diagonal entries -> exact same sparsity!).
    // Result `qacc_int` is written into `mat[mat_base + d.m_rhs]` (in-place solve).
    let eulerdamp_disabled = (d.disableflags & (1u32 << 16u32)) != 0u32;
    let implicit_damp = (d.integrator == 3u32) || (d.integrator == 0u32 && !eulerdamp_disabled);
    if implicit_damp {
        let mut p = lane;
        while p < d.nnz {
            mat[mat_base + d.m_sp_mass + p] = work[base + d.w_handoff_mass + p];
            p += 32;
        }
        sync_cube();
        sparse_matvec_32(
            model_u,
            mat,
            mat_base + d.m_sp_mass,
            mat_base + d.m_wdir,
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
                extra += dt * (model_f[d.f_damping + i] * jfric_scale);
            }
            if d.integrator == 3u32 {
                let act_id = model_u[d.u_act_idx + i];
                if act_id != NONE_U32 && (model_u[d.u_act_flags + i] & 8u32) != 0u32 {
                    let kv = model_f[d.f_act_kv + i] * kv_scale;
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
                    let _tv = eval_tendon_gpu(model_u, model_f, mat, mat_base, work, base, ti, d);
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
            mat_base + d.m_rhs,
            lane,
            d,
        );
    } else {
        let mut i = lane;
        while i < d.nv {
            mat[mat_base + d.m_rhs + i] = mat[mat_base + d.m_wdir + i];
            i += 32;
        }
        sync_cube();
    }

    // 32-lane parallel in-place semi-implicit Euler velocity update in Shared
    // (position integration runs directly into `qpos_out` in `k_forest_step_integrate`).
    let mut i = lane;
    while i < d.nv {
        mat[v_off + i] = mat[v_off + i] + dt * mat[mat_base + d.m_rhs + i];
        i += 32;
    }
    sync_cube();

    // Accumulate per-body normal contact force magnitudes (in Newtons) on the final substep
    // only when requested by the caller (`#[comptime] compute_contact_forces`).
    if compute_contact_forces && (substep as usize) + 1 == d.substeps {
        let mut b_cf = lane;
        while b_cf < d.nb {
            contact_forces[w * d.nb + b_cf] = 0.0f32;
            b_cf += 32;
        }
        sync_cube();
        if !d.has_noslip {
            // Pyramidal residuals `dot(J_r, qacc_con) - aref` are already up to date in
            // `work[w_row_aux + r * 2]` from warm-start + Newton line-search updates.
            if lane == 0 {
                let mut r = 0usize;
                while r < nrow {
                    let tag = work[base + d.w_row_meta + r * 6];
                    if tag >= 0.0f32 {
                        let res = work[base + d.w_row_aux + r * 2];
                        if res < 0.0f32 {
                            let f_n = -work[base + d.w_row_d + r] * res;
                            let ci = (tag + 0.5f32) as usize;
                            let b1 = work[base + d.w_con_meta + ci * 4 + 1] as usize;
                            let b2 = work[base + d.w_con_meta + ci * 4 + 2] as usize;
                            if b1 > 0 {
                                contact_forces[w * d.nb + b1] = contact_forces[w * d.nb + b1] + f_n;
                            }
                            if b2 > 0 {
                                contact_forces[w * d.nb + b2] = contact_forces[w * d.nb + b2] + f_n;
                            }
                        }
                    }
                    r += 1;
                }
            }
        } else {
            let mut r = 0usize;
            while r < nrow {
                let tag = work[base + d.w_row_meta + r * 6];
                if tag >= 0.0f32 {
                    let j_at = base + d.w_row_j + r * d.nv;
                    let mut dot_p = 0.0f32;
                    let mut k = lane;
                    while k < d.nv {
                        dot_p += work[j_at + k] * mat[mat_base + d.m_wdir + k];
                        k += 32;
                    }
                    let res = plane_sum(dot_p) - work[base + d.w_row_aref + r];
                    if lane == 0 && res < 0.0f32 {
                        let f_n = -work[base + d.w_row_d + r] * res;
                        let ci = (tag + 0.5f32) as usize;
                        let b1 = work[base + d.w_con_meta + ci * 4 + 1] as usize;
                        let b2 = work[base + d.w_con_meta + ci * 4 + 2] as usize;
                        if b1 > 0 {
                            contact_forces[w * d.nb + b1] = contact_forces[w * d.nb + b1] + f_n;
                        }
                        if b2 > 0 {
                            contact_forces[w * d.nb + b2] = contact_forces[w * d.nb + b2] + f_n;
                        }
                    }
                }
                r += 1;
            }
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
                    let ak = mat[mat_base + d.m_wdir + k];
                    p0 += work[j0 + k] * ak;
                    p1 += work[j1 + k] * ak;
                    p2 += work[j2 + k] * ak;
                    k += 32;
                }
                let m_at = base + d.w_ec_meta + e * 6;
                let r0 = plane_sum(p0) - work[m_at];
                let r1 = plane_sum(p1) - work[m_at + 1];
                let r2 = plane_sum(p2) - work[m_at + 2];
                if lane == 0 {
                    let ev = eval_elliptic_gpu(
                        r0,
                        r1,
                        r2,
                        work[m_at + 3],
                        work[m_at + 4],
                        work[m_at + 5],
                        impratio,
                    );
                    if ev.f0 > 0.0f32 {
                        let ci = (work[base + d.w_ec_ci + e] + 0.5f32) as usize;
                        let b1 = work[base + d.w_con_meta + ci * 4 + 1] as usize;
                        let b2 = work[base + d.w_con_meta + ci * 4 + 2] as usize;
                        if b1 > 0 {
                            contact_forces[w * d.nb + b1] = contact_forces[w * d.nb + b1] + ev.f0;
                        }
                        if b2 > 0 {
                            contact_forces[w * d.nb + b2] = contact_forces[w * d.nb + b2] + ev.f0;
                        }
                    }
                }
                e += 1;
            }
        }
    }

    // 32-lane parallel post-step tape recording if requested.
    if record {
        let t_at = (w * d.substeps + (substep as usize)) * d.tape_stride;
        let off_a = t_at + d.nq + d.nv + d.nu;
        let off_ac = off_a + d.nv;
        let off_vo = off_ac + d.nv;
        let mut i = lane;
        while i < d.nv {
            tape_buf[off_a + i] = mat[mat_base + d.m_rhs + i];
            tape_buf[off_ac + i] = mat[mat_base + d.m_wdir + i];
            tape_buf[off_vo + i] = mat[v_off + i];
            i += 32;
        }
    }
    sync_cube();
}

/// 32-lane parallel direct semi-implicit Euler `qpos` integration into `qpos_out`
/// (eliminates staging `qpos` through Shared memory in `k_forest_step_post`).
#[cube]
#[allow(clippy::too_many_arguments)]
fn integrate_qpos_32(
    model_u: &[u32],
    qpos_in: &[f32],
    qpos_out: &mut [f32],
    mat: &mut [f32],
    v_off: usize,
    q_off: usize,
    dt: f32,
    lane: usize,
    #[comptime] from_out: bool,
    #[comptime] d: ForestDims,
) {
    let mut b = 1usize + lane;
    while b < d.nb {
        let jt = model_u[d.u_jtype + b];
        let qa = model_u[d.u_qadr + b] as usize;
        let da = model_u[d.u_dadr + b] as usize;
        if jt == JTYPE_FREE {
            let mut k = 0usize;
            while k < 3 {
                let cur = if from_out {
                    qpos_out[q_off + qa + k]
                } else {
                    qpos_in[q_off + qa + k]
                };
                qpos_out[q_off + qa + k] = cur + dt * mat[v_off + da + k];
                k += 1;
            }
            let q = if from_out {
                Quat::load_mut(qpos_out, q_off + qa + 3).normalized()
            } else {
                Quat::load(qpos_in, q_off + qa + 3).normalized()
            };
            let wv = Vec3::load_mut(mat, v_off + da + 3);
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
            let q = if from_out {
                Quat::load_mut(qpos_out, q_off + qa).normalized()
            } else {
                Quat::load(qpos_in, q_off + qa).normalized()
            };
            let wv = Vec3::load_mut(mat, v_off + da);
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
            let cur = if from_out {
                qpos_out[q_off + qa]
            } else {
                qpos_in[q_off + qa]
            };
            qpos_out[q_off + qa] = cur + dt * mat[v_off + da];
        }
        b += 32;
    }
}

/// Stage 1 forward physics kernel (FK + CRBA + RNEA + narrowphase + constraint Jacobian).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn k_forest_step_pre(
    model_u: &[u32],
    model_f: &[f32],
    qpos_src: &[f32],
    qvel_src: &[f32],
    ctrl: &[f32],
    friction: &[f32],
    com: &[f32],
    dr_params: &[f32],
    work: &mut [f32],
    mat_fb: &mut [f32],
    tape_buf: &mut [f32],
    nw: u32,
    substep: u32,
    #[comptime] record: bool,
    #[comptime] d: ForestDims,
) {
    let w = CUBE_POS_X as usize;
    let lane = UNIT_POS_X as usize;
    if w >= (nw as usize) {
        terminate!();
    }
    let q_off = w * d.nq;
    let v_off = w * d.nv;
    let mut shared_mem = Shared::<[f32]>::new_slice(d.sh_len_step_pre);
    let shared = shared_mem.as_mut_slice();
    if d.use_shared {
        let mut i = lane;
        while i < d.nq {
            shared[d.m_q_cur + i] = qpos_src[q_off + i];
            i += 32;
        }
        let mut i = lane;
        while i < d.nv {
            shared[d.m_v_cur + i] = qvel_src[v_off + i];
            i += 32;
        }
        sync_cube();
        run_forest_substep_pre(
            model_u, model_f, ctrl, friction, com, dr_params, work, shared, 0usize, tape_buf, w,
            lane, substep, record, d,
        );
    } else {
        let mat_base = w * d.mat_stride;
        let mut i = lane;
        while i < d.nq {
            mat_fb[mat_base + d.m_q_cur + i] = qpos_src[q_off + i];
            i += 32;
        }
        let mut i = lane;
        while i < d.nv {
            mat_fb[mat_base + d.m_v_cur + i] = qvel_src[v_off + i];
            i += 32;
        }
        sync_cube();
        run_forest_substep_pre(
            model_u, model_f, ctrl, friction, com, dr_params, work, mat_fb, mat_base, tape_buf, w,
            lane, substep, record, d,
        );
    }
}

/// Stage 2a forward physics kernel (warm-start + Primal Newton + Line Search + optional noslip).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn k_forest_step_newton(
    model_u: &[u32],
    model_f: &[f32],
    qvel_src: &[f32],
    warm_in: &[f32],
    dr_params: &[f32],
    work: &mut [f32],
    mat_fb: &mut [f32],
    warm_out: &mut [f32],
    nw: u32,
    #[comptime] from_out: bool,
    #[comptime] d: ForestDims,
) {
    let w = CUBE_POS_X as usize;
    let lane = UNIT_POS_X as usize;
    if w >= (nw as usize) {
        terminate!();
    }
    let v_off = w * d.nv;
    let mut shared_mem = Shared::<[f32]>::new_slice(d.sh_len);
    let shared = shared_mem.as_mut_slice();
    if d.use_shared {
        let mut i = lane;
        while i < d.nv {
            shared[d.m_v_cur + i] = qvel_src[v_off + i];
            shared[d.m_wdir + i] = if from_out {
                warm_out[v_off + i]
            } else {
                warm_in[v_off + i]
            };
            i += 32;
        }
        sync_cube();
        run_forest_substep_newton(
            model_u, model_f, dr_params, work, shared, 0usize, w, lane, d,
        );
        let mut i = lane;
        while i < d.nv {
            warm_out[v_off + i] = shared[d.m_qacc + i];
            i += 32;
        }
    } else {
        let mat_base = w * d.mat_stride;
        let mut i = lane;
        while i < d.nv {
            mat_fb[mat_base + d.m_v_cur + i] = qvel_src[v_off + i];
            mat_fb[mat_base + d.m_wdir + i] = if from_out {
                warm_out[v_off + i]
            } else {
                warm_in[v_off + i]
            };
            i += 32;
        }
        sync_cube();
        run_forest_substep_newton(
            model_u, model_f, dr_params, work, mat_fb, mat_base, w, lane, d,
        );
        let mut i = lane;
        while i < d.nv {
            warm_out[v_off + i] = mat_fb[mat_base + d.m_qacc + i];
            i += 32;
        }
    }
}

/// Stage 2b forward physics kernel (`implicitfast` + Euler integration + contact forces + tape tail).
/// Allocates only `sh_len_step_pre` (`3,308 B` for G1 -> max 8 TG/core occupancy).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn k_forest_step_integrate(
    model_u: &[u32],
    model_f: &[f32],
    qpos_in: &[f32],
    qvel_in: &[f32],
    warm_out: &[f32],
    dr_params: &[f32],
    work: &mut [f32],
    mat_fb: &mut [f32],
    qpos_out: &mut [f32],
    qvel_out: &mut [f32],
    tape_buf: &mut [f32],
    contact_forces: &mut [f32],
    nw: u32,
    substep: u32,
    #[comptime] from_out: bool,
    #[comptime] record: bool,
    #[comptime] compute_contact_forces: bool,
    #[comptime] d: ForestDims,
) {
    let w = CUBE_POS_X as usize;
    let lane = UNIT_POS_X as usize;
    if w >= (nw as usize) {
        terminate!();
    }
    let q_off = w * d.nq;
    let v_off = w * d.nv;
    let mut shared_mem = Shared::<[f32]>::new_slice(d.sh_len_step_pre);
    let shared = shared_mem.as_mut_slice();
    let dt = model_f[d.f_opts + 3];
    if d.use_shared {
        if d.has_tendon {
            let mut i = lane;
            while i < d.nq {
                shared[d.m_q_cur + i] = if from_out {
                    qpos_out[q_off + i]
                } else {
                    qpos_in[q_off + i]
                };
                i += 32;
            }
        }
        let mut i = lane;
        while i < d.nv {
            shared[d.m_v_cur + i] = if from_out {
                qvel_out[v_off + i]
            } else {
                qvel_in[v_off + i]
            };
            shared[d.m_wdir + i] = warm_out[v_off + i];
            i += 32;
        }
        sync_cube();
        run_forest_substep_integrate(
            model_u,
            model_f,
            dr_params,
            work,
            shared,
            0usize,
            tape_buf,
            contact_forces,
            w,
            lane,
            substep,
            record,
            compute_contact_forces,
            d,
        );
        integrate_qpos_32(
            model_u, qpos_in, qpos_out, shared, d.m_v_cur, q_off, dt, lane, from_out, d,
        );
        let mut i = lane;
        while i < d.nv {
            qvel_out[v_off + i] = shared[d.m_v_cur + i];
            i += 32;
        }
    } else {
        let mat_base = w * d.mat_stride;
        if d.has_tendon {
            let mut i = lane;
            while i < d.nq {
                mat_fb[mat_base + d.m_q_cur + i] = if from_out {
                    qpos_out[q_off + i]
                } else {
                    qpos_in[q_off + i]
                };
                i += 32;
            }
        }
        let mut i = lane;
        while i < d.nv {
            mat_fb[mat_base + d.m_v_cur + i] = if from_out {
                qvel_out[v_off + i]
            } else {
                qvel_in[v_off + i]
            };
            mat_fb[mat_base + d.m_wdir + i] = warm_out[v_off + i];
            i += 32;
        }
        sync_cube();
        run_forest_substep_integrate(
            model_u,
            model_f,
            dr_params,
            work,
            mat_fb,
            mat_base,
            tape_buf,
            contact_forces,
            w,
            lane,
            substep,
            record,
            compute_contact_forces,
            d,
        );
        integrate_qpos_32(
            model_u,
            qpos_in,
            qpos_out,
            mat_fb,
            mat_base + d.m_v_cur,
            q_off,
            dt,
            lane,
            from_out,
            d,
        );
        let mut i = lane;
        while i < d.nv {
            qvel_out[v_off + i] = mat_fb[mat_base + d.m_v_cur + i];
            i += 32;
        }
    }
}

#[cube]
fn r_get(
    mat: &mut [f32],
    work: &mut [f32],
    s_at: usize,
    w_at: usize,
    #[comptime] use_sh: bool,
) -> f32 {
    if use_sh { mat[s_at] } else { work[w_at] }
}

#[cube]
fn r_set(
    mat: &mut [f32],
    work: &mut [f32],
    s_at: usize,
    w_at: usize,
    v: f32,
    #[comptime] use_sh: bool,
) {
    if use_sh {
        mat[s_at] = v;
    } else {
        work[w_at] = v;
    }
}

#[cube]
fn r_add(
    mat: &mut [f32],
    work: &mut [f32],
    s_at: usize,
    w_at: usize,
    v: f32,
    #[comptime] use_sh: bool,
) {
    if use_sh {
        mat[s_at] = mat[s_at] + v;
    } else {
        work[w_at] = work[w_at] + v;
    }
}

#[cube]
fn r_vec3(
    mat: &mut [f32],
    work: &mut [f32],
    s_at: usize,
    w_at: usize,
    #[comptime] use_sh: bool,
) -> Vec3 {
    if use_sh {
        Vec3::load_mut(mat, s_at)
    } else {
        Vec3::load_mut(work, w_at)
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
    qvel_in: &mut [f32],
    v_off: usize,
    a_at: usize,
    lam_at: usize,
    mass_scale: f32,
    work: &mut [f32],
    base: usize,
    bar_v: &mut [f32],
    bv_off: usize,
    lane: usize,
    #[comptime] use_vel_grav: bool,
    #[comptime] d: ForestDims,
) {
    let sh = d.use_rnea_shared;
    // 1a. 32-lane level-parallel forward RNEA cacc for `(v_eff, a_eff)`.
    let grav_disabled = (d.disableflags & (1u32 << 6u32)) != 0u32;
    if lane < 6 {
        let mut v = 0.0f32;
        if use_vel_grav && !grav_disabled && lane >= 3 {
            v = -model_f[d.f_opts + (lane - 3)];
        }
        r_set(
            qvel_in,
            work,
            d.r_cacc + lane,
            base + d.w_cacc + lane,
            v,
            sh,
        );
    }
    sync_cube();

    let mut lv = 1usize;
    while lv <= d.max_depth {
        let ls = model_u[d.u_level_ptr + lv] as usize;
        let le = model_u[d.u_level_ptr + lv + 1] as usize;
        let total = (le - ls) * 6;
        let mut idx = lane;
        while idx < total {
            let b = model_u[d.u_level_bodies + ls + (idx / 6)] as usize;
            let m = idx % 6;
            let p = model_u[d.u_parent + b] as usize;
            let jt = model_u[d.u_jtype + b];
            let da = model_u[d.u_dadr + b] as usize;
            let width = joint_dof_width(jt, d.has_ball);
            let mut a_val = r_get(
                qvel_in,
                work,
                d.r_cacc + p * 6 + m,
                base + d.w_cacc + p * 6 + m,
                sh,
            );
            let mut k = 0usize;
            while k < width {
                a_val += work[base + d.w_cdof + (da + k) * 6 + m] * work[a_at + da + k];
                if use_vel_grav {
                    a_val += work[base + d.w_cdof_dot + (da + k) * 6 + m] * qvel_in[v_off + da + k];
                }
                k += 1;
            }
            r_set(
                qvel_in,
                work,
                d.r_cacc + b * 6 + m,
                base + d.w_cacc + b * 6 + m,
                a_val,
                sh,
            );
            idx += 32;
        }
        sync_cube();
        lv += 1;
    }

    // 1b. 32-lane parallel per-body cfrc[b] = I_b * cacc[b] + [cvel[b] x_f (I_b * cvel[b])].
    let mut b = 1usize + lane;
    while b < d.nb {
        let ci_at = base + d.w_cinert + b * 10;
        let ca_s = d.r_cacc + b * 6;
        let ca_w = base + d.w_cacc + b * 6;
        let cf_s = d.r_cfrc + b * 6;
        let cf_w = base + d.w_cfrc + b * 6;
        let ixx = work[ci_at];
        let iyy = work[ci_at + 1];
        let izz = work[ci_at + 2];
        let ixy = work[ci_at + 3];
        let ixz = work[ci_at + 4];
        let iyz = work[ci_at + 5];
        let hx = work[ci_at + 6];
        let hy = work[ci_at + 7];
        let hz = work[ci_at + 8];
        let mass = work[ci_at + 9];

        let awx = r_get(qvel_in, work, ca_s, ca_w, sh);
        let awy = r_get(qvel_in, work, ca_s + 1, ca_w + 1, sh);
        let awz = r_get(qvel_in, work, ca_s + 2, ca_w + 2, sh);
        let avx = r_get(qvel_in, work, ca_s + 3, ca_w + 3, sh);
        let avy = r_get(qvel_in, work, ca_s + 4, ca_w + 4, sh);
        let avz = r_get(qvel_in, work, ca_s + 5, ca_w + 5, sh);
        let mut f0 = ixx * awx + ixy * awy + ixz * awz + (hy * avz - hz * avy);
        let mut f1 = ixy * awx + iyy * awy + iyz * awz + (hz * avx - hx * avz);
        let mut f2 = ixz * awx + iyz * awy + izz * awz + (hx * avy - hy * avx);
        let mut f3 = (awy * hz - awz * hy) + mass * avx;
        let mut f4 = (awz * hx - awx * hz) + mass * avy;
        let mut f5 = (awx * hy - awy * hx) + mass * avz;

        if use_vel_grav {
            let cv_at = base + d.w_cvel + b * 6;
            let vwx = work[cv_at];
            let vwy = work[cv_at + 1];
            let vwz = work[cv_at + 2];
            let vvx = work[cv_at + 3];
            let vvy = work[cv_at + 4];
            let vvz = work[cv_at + 5];
            let pm0 = ixx * vwx + ixy * vwy + ixz * vwz + (hy * vvz - hz * vvy);
            let pm1 = ixy * vwx + iyy * vwy + iyz * vwz + (hz * vvx - hx * vvz);
            let pm2 = ixz * vwx + iyz * vwy + izz * vwz + (hx * vvy - hy * vvx);
            let pm3 = (vwy * hz - vwz * hy) + mass * vvx;
            let pm4 = (vwz * hx - vwx * hz) + mass * vvy;
            let pm5 = (vwx * hy - vwy * hx) + mass * vvz;
            let vw = Vec3::new(vwx, vwy, vwz);
            let vv = Vec3::new(vvx, vvy, vvz);
            let p_tau = Vec3::new(pm0, pm1, pm2);
            let p_lin = Vec3::new(pm3, pm4, pm5);
            let xf_tau = vw.cross(p_tau).add(vv.cross(p_lin));
            let xf_lin = vw.cross(p_lin);
            f0 += xf_tau.x;
            f1 += xf_tau.y;
            f2 += xf_tau.z;
            f3 += xf_lin.x;
            f4 += xf_lin.y;
            f5 += xf_lin.z;
        }
        r_set(qvel_in, work, cf_s, cf_w, f0, sh);
        r_set(qvel_in, work, cf_s + 1, cf_w + 1, f1, sh);
        r_set(qvel_in, work, cf_s + 2, cf_w + 2, f2, sh);
        r_set(qvel_in, work, cf_s + 3, cf_w + 3, f3, sh);
        r_set(qvel_in, work, cf_s + 4, cf_w + 4, f4, sh);
        r_set(qvel_in, work, cf_s + 5, cf_w + 5, f5, sh);
        b += 32;
    }
    sync_cube();

    // 1c. 32-lane level-parallel leaves-to-root cfrc accumulation.
    if d.max_depth > 1 {
        let mut step = 0usize;
        while step < d.max_depth - 1 {
            let parent_lv = d.max_depth - 1 - step;
            let ls = model_u[d.u_level_ptr + parent_lv] as usize;
            let le = model_u[d.u_level_ptr + parent_lv + 1] as usize;
            let total = (le - ls) * 6;
            let mut idx = lane;
            while idx < total {
                let p = model_u[d.u_level_bodies + ls + (idx / 6)] as usize;
                let m = idx % 6;
                let cs = model_u[d.u_child_ptr + p] as usize;
                let ce = model_u[d.u_child_ptr + p + 1] as usize;
                if cs < ce {
                    let mut acc = r_get(
                        qvel_in,
                        work,
                        d.r_cfrc + p * 6 + m,
                        base + d.w_cfrc + p * 6 + m,
                        sh,
                    );
                    let mut ci = cs;
                    while ci < ce {
                        let child = model_u[d.u_child_ids + ci] as usize;
                        acc += r_get(
                            qvel_in,
                            work,
                            d.r_cfrc + child * 6 + m,
                            base + d.w_cfrc + child * 6 + m,
                            sh,
                        );
                        ci += 1;
                    }
                    r_set(
                        qvel_in,
                        work,
                        d.r_cfrc + p * 6 + m,
                        base + d.w_cfrc + p * 6 + m,
                        acc,
                        sh,
                    );
                }
                idx += 32;
            }
            sync_cube();
            step += 1;
        }
    }

    // 2a. 32-lane level-parallel root-to-leaves `bar_cfrc[b]` & `bar_cdof[d]`.
    if lane < 6 {
        r_set(
            qvel_in,
            work,
            d.r_bar_cfrc + lane,
            base + d.w_bar_cfrc + lane,
            0.0f32,
            sh,
        );
        r_set(
            qvel_in,
            work,
            d.r_bar_cacc + lane,
            base + d.w_bar_cacc + lane,
            0.0f32,
            sh,
        );
        r_set(
            qvel_in,
            work,
            d.r_bar_cvel + lane,
            base + d.w_bar_cvel + lane,
            0.0f32,
            sh,
        );
    }
    sync_cube();

    let mut lv = 1usize;
    while lv <= d.max_depth {
        let ls = model_u[d.u_level_ptr + lv] as usize;
        let le = model_u[d.u_level_ptr + lv + 1] as usize;
        let total = (le - ls) * 6;
        let mut idx = lane;
        while idx < total {
            let b = model_u[d.u_level_bodies + ls + (idx / 6)] as usize;
            let m = idx % 6;
            let p = model_u[d.u_parent + b] as usize;
            let jt = model_u[d.u_jtype + b];
            let da = model_u[d.u_dadr + b] as usize;
            let width = joint_dof_width(jt, d.has_ball);
            let mut bf = r_get(
                qvel_in,
                work,
                d.r_bar_cfrc + p * 6 + m,
                base + d.w_bar_cfrc + p * 6 + m,
                sh,
            );
            let cfrc_bm = r_get(
                qvel_in,
                work,
                d.r_cfrc + b * 6 + m,
                base + d.w_cfrc + b * 6 + m,
                sh,
            );
            let mut k = 0usize;
            while k < width {
                let w_tau = -work[lam_at + da + k];
                bf += w_tau * work[base + d.w_cdof + (da + k) * 6 + m];
                work[base + d.w_bar_cdof + (da + k) * 6 + m] =
                    work[base + d.w_bar_cdof + (da + k) * 6 + m] + (w_tau * cfrc_bm);
                k += 1;
            }
            r_set(
                qvel_in,
                work,
                d.r_bar_cfrc + b * 6 + m,
                base + d.w_bar_cfrc + b * 6 + m,
                bf,
                sh,
            );
            r_set(
                qvel_in,
                work,
                d.r_bar_cvel + b * 6 + m,
                base + d.w_bar_cvel + b * 6 + m,
                0.0f32,
                sh,
            );
            idx += 32;
        }
        sync_cube();
        lv += 1;
    }

    // 2b. 32-lane parallel per-body spatial inertia adjoint -> bar_cacc, bar_cvel, bar_xpos, bar_trq.
    let mut b = 1usize + lane;
    while b < d.nb {
        let ci_at = base + d.w_cinert + b * 10;
        let bf_s = d.r_bar_cfrc + b * 6;
        let bf_w = base + d.w_bar_cfrc + b * 6;
        let ca_s = d.r_cacc + b * 6;
        let ca_w = base + d.w_cacc + b * 6;
        let bca_s = d.r_bar_cacc + b * 6;
        let bca_w = base + d.w_bar_cacc + b * 6;
        let bcv_s = d.r_bar_cvel + b * 6;
        let bcv_w = base + d.w_bar_cvel + b * 6;

        let ixx = work[ci_at];
        let iyy = work[ci_at + 1];
        let izz = work[ci_at + 2];
        let ixy = work[ci_at + 3];
        let ixz = work[ci_at + 4];
        let iyz = work[ci_at + 5];
        let hx = work[ci_at + 6];
        let hy = work[ci_at + 7];
        let hz = work[ci_at + 8];
        let mass = work[ci_at + 9];

        let uw = r_vec3(qvel_in, work, bf_s, bf_w, sh);
        let uv = r_vec3(qvel_in, work, bf_s + 3, bf_w + 3, sh);
        r_set(
            qvel_in,
            work,
            bca_s,
            bca_w,
            ixx * uw.x + ixy * uw.y + ixz * uw.z + (hy * uv.z - hz * uv.y),
            sh,
        );
        r_set(
            qvel_in,
            work,
            bca_s + 1,
            bca_w + 1,
            ixy * uw.x + iyy * uw.y + iyz * uw.z + (hz * uv.x - hx * uv.z),
            sh,
        );
        r_set(
            qvel_in,
            work,
            bca_s + 2,
            bca_w + 2,
            ixz * uw.x + iyz * uw.y + izz * uw.z + (hx * uv.y - hy * uv.x),
            sh,
        );
        r_set(
            qvel_in,
            work,
            bca_s + 3,
            bca_w + 3,
            (uw.y * hz - uw.z * hy) + mass * uv.x,
            sh,
        );
        r_set(
            qvel_in,
            work,
            bca_s + 4,
            bca_w + 4,
            (uw.z * hx - uw.x * hz) + mass * uv.y,
            sh,
        );
        r_set(
            qvel_in,
            work,
            bca_s + 5,
            bca_w + 5,
            (uw.x * hy - uw.y * hx) + mass * uv.z,
            sh,
        );

        // Differentiate `bf^T I_b(c, R) cacc[b]` w.r.t. `(xipos[b], ximat[b])`.
        let xip = Vec3::load_mut(work, base + d.w_xipos + b * 3);
        let xb = Vec3::load_mut(work, base + d.w_xpos + b * 3);
        let r_at = base + d.w_ximat + b * 9;
        let in0 = model_f[d.f_inert + b * 3] * mass_scale;
        let in1 = model_f[d.f_inert + b * 3 + 1] * mass_scale;
        let in2 = model_f[d.f_inert + b * 3 + 2] * mass_scale;

        let zw = r_vec3(qvel_in, work, ca_s, ca_w, sh);
        let zv = r_vec3(qvel_in, work, ca_s + 3, ca_w + 3, sh);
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
            let pm0 = ixx * vw.x + ixy * vw.y + ixz * vw.z + (hy * vv.z - hz * vv.y);
            let pm1 = ixy * vw.x + iyy * vw.y + iyz * vw.z + (hz * vv.x - hx * vv.z);
            let pm2 = ixz * vw.x + iyz * vw.y + izz * vw.z + (hx * vv.y - hy * vv.x);
            let pm3 = (vw.y * hz - vw.z * hy) + mass * vv.x;
            let pm4 = (vw.z * hx - vw.x * hz) + mass * vv.y;
            let pm5 = (vw.x * hy - vw.y * hx) + mass * vv.z;
            let p_tau = Vec3::new(pm0, pm1, pm2);
            let p_lin = Vec3::new(pm3, pm4, pm5);
            let bvw = p_tau.cross(uw).add(p_lin.cross(uv));
            let bvv = p_lin.cross(uw);
            let bpm_w = uw.cross(vw);
            let bpm_v = uv.cross(vw).add(uw.cross(vv));
            r_set(
                qvel_in,
                work,
                bcv_s,
                bcv_w,
                ixx * bpm_w.x
                    + ixy * bpm_w.y
                    + ixz * bpm_w.z
                    + (hy * bpm_v.z - hz * bpm_v.y)
                    + bvw.x,
                sh,
            );
            r_set(
                qvel_in,
                work,
                bcv_s + 1,
                bcv_w + 1,
                ixy * bpm_w.x
                    + iyy * bpm_w.y
                    + iyz * bpm_w.z
                    + (hz * bpm_v.x - hx * bpm_v.z)
                    + bvw.y,
                sh,
            );
            r_set(
                qvel_in,
                work,
                bcv_s + 2,
                bcv_w + 2,
                ixz * bpm_w.x
                    + iyz * bpm_w.y
                    + izz * bpm_w.z
                    + (hx * bpm_v.y - hy * bpm_v.x)
                    + bvw.z,
                sh,
            );
            r_set(
                qvel_in,
                work,
                bcv_s + 3,
                bcv_w + 3,
                (bpm_w.y * hz - bpm_w.z * hy) + mass * bpm_v.x + bvv.x,
                sh,
            );
            r_set(
                qvel_in,
                work,
                bcv_s + 4,
                bcv_w + 4,
                (bpm_w.z * hx - bpm_w.x * hz) + mass * bpm_v.y + bvv.y,
                sh,
            );
            r_set(
                qvel_in,
                work,
                bcv_s + 5,
                bcv_w + 5,
                (bpm_w.x * hy - bpm_w.y * hx) + mass * bpm_v.z + bvv.z,
                sh,
            );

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
        b += 32;
    }
    sync_cube();

    // 3. 32-lane level-parallel leaves-to-root propagation of `bar_cacc` and `bar_cvel`.
    if d.max_depth >= 1 {
        let mut step = 0usize;
        while step < d.max_depth {
            let lv = d.max_depth - step;
            let ls = model_u[d.u_level_ptr + lv] as usize;
            let le = model_u[d.u_level_ptr + lv + 1] as usize;
            let mut idx = ls + lane;
            while idx < le {
                let body = model_u[d.u_level_bodies + idx] as usize;
                let p = model_u[d.u_parent + body] as usize;
                let jt = model_u[d.u_jtype + body];
                let da = model_u[d.u_dadr + body] as usize;
                let width = joint_dof_width(jt, d.has_ball);
                let bca_s = d.r_bar_cacc + body * 6;
                let bca_w = base + d.w_bar_cacc + body * 6;
                let bcv_s = d.r_bar_cvel + body * 6;
                let bcv_w = base + d.w_bar_cvel + body * 6;

                let mut dm1_w_sum = Vec3::zero();
                let mut dm1_v_sum = Vec3::zero();
                let mut k = 0usize;
                while k < width {
                    let dof = da + k;
                    let a_val = work[a_at + dof];
                    let mut m = 0usize;
                    while m < 6 {
                        let bca_m = r_get(qvel_in, work, bca_s + m, bca_w + m, sh);
                        work[base + d.w_bar_cdof + dof * 6 + m] =
                            work[base + d.w_bar_cdof + dof * 6 + m] + (a_val * bca_m);
                        if use_vel_grav {
                            let bcv_m = r_get(qvel_in, work, bcv_s + m, bcv_w + m, sh);
                            work[base + d.w_bar_cdof + dof * 6 + m] = work
                                [base + d.w_bar_cdof + dof * 6 + m]
                                + (qvel_in[v_off + dof] * bcv_m);
                        }
                        m += 1;
                    }
                    if use_vel_grav {
                        let mut dv = 0.0f32;
                        let mut m = 0usize;
                        while m < 6 {
                            let bca_m = r_get(qvel_in, work, bca_s + m, bca_w + m, sh);
                            let bcv_m = r_get(qvel_in, work, bcv_s + m, bcv_w + m, sh);
                            dv += bca_m * work[base + d.w_cdof_dot + dof * 6 + m]
                                + bcv_m * work[base + d.w_cdof + dof * 6 + m];
                            m += 1;
                        }
                        bar_v[bv_off + dof] = bar_v[bv_off + dof] + (dv);

                        let qd = qvel_in[v_off + dof];
                        let bcw = r_vec3(qvel_in, work, bca_s, bca_w, sh).scale(qd);
                        let bcv = r_vec3(qvel_in, work, bca_s + 3, bca_w + 3, sh).scale(qd);
                        if jt == JTYPE_FREE {
                            if k >= 3 {
                                let w_d = Vec3::load_mut(work, base + d.w_cdof + dof * 6);
                                let v_lin = Vec3::load_mut(qvel_in, v_off + da);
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
                            dm1_w_sum = dm1_w_sum.add(w2.cross(bcw).add(v2.cross(bcv)));
                            dm1_v_sum = dm1_v_sum.add(w2.cross(bcv));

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
                if use_vel_grav && p > 0 && jt != JTYPE_FREE {
                    r_add(qvel_in, work, bcv_s, bcv_w, dm1_w_sum.x, sh);
                    r_add(qvel_in, work, bcv_s + 1, bcv_w + 1, dm1_w_sum.y, sh);
                    r_add(qvel_in, work, bcv_s + 2, bcv_w + 2, dm1_w_sum.z, sh);
                    r_add(qvel_in, work, bcv_s + 3, bcv_w + 3, dm1_v_sum.x, sh);
                    r_add(qvel_in, work, bcv_s + 4, bcv_w + 4, dm1_v_sum.y, sh);
                    r_add(qvel_in, work, bcv_s + 5, bcv_w + 5, dm1_v_sum.z, sh);
                }
                idx += 32;
            }
            sync_cube();
            // 3b. Parents at `lv - 1` gather children's `bar_cacc` & `bar_cvel` lock-free.
            if lv > 1 {
                let parent_lv = lv - 1;
                let pls = model_u[d.u_level_ptr + parent_lv] as usize;
                let ple = model_u[d.u_level_ptr + parent_lv + 1] as usize;
                let total = (ple - pls) * 6;
                let mut pidx = lane;
                while pidx < total {
                    let p = model_u[d.u_level_bodies + pls + (pidx / 6)] as usize;
                    let m = pidx % 6;
                    let cs = model_u[d.u_child_ptr + p] as usize;
                    let ce = model_u[d.u_child_ptr + p + 1] as usize;
                    if cs < ce {
                        let mut acc_a = r_get(
                            qvel_in,
                            work,
                            d.r_bar_cacc + p * 6 + m,
                            base + d.w_bar_cacc + p * 6 + m,
                            sh,
                        );
                        let mut acc_v = r_get(
                            qvel_in,
                            work,
                            d.r_bar_cvel + p * 6 + m,
                            base + d.w_bar_cvel + p * 6 + m,
                            sh,
                        );
                        let mut ci = cs;
                        while ci < ce {
                            let child = model_u[d.u_child_ids + ci] as usize;
                            acc_a += r_get(
                                qvel_in,
                                work,
                                d.r_bar_cacc + child * 6 + m,
                                base + d.w_bar_cacc + child * 6 + m,
                                sh,
                            );
                            if use_vel_grav {
                                acc_v += r_get(
                                    qvel_in,
                                    work,
                                    d.r_bar_cvel + child * 6 + m,
                                    base + d.w_bar_cvel + child * 6 + m,
                                    sh,
                                );
                            }
                            ci += 1;
                        }
                        r_set(
                            qvel_in,
                            work,
                            d.r_bar_cacc + p * 6 + m,
                            base + d.w_bar_cacc + p * 6 + m,
                            acc_a,
                            sh,
                        );
                        if use_vel_grav {
                            r_set(
                                qvel_in,
                                work,
                                d.r_bar_cvel + p * 6 + m,
                                base + d.w_bar_cvel + p * 6 + m,
                                acc_v,
                                sh,
                            );
                        }
                    }
                    pidx += 32;
                }
                sync_cube();
            }
            step += 1;
        }
    }
}

/// Analytical reverse-mode physics substep VJP helper operating in-place on `(bar_qpos_in, bar_qvel_in)`.
#[cube]
/// Stage 1 of a reverse-mode VJP substep: reverse semi-implicit Euler integration,
/// kinematics/CRBA reconstruction (`for_vjp = true`), and narrowphase + constraint Jacobian
/// reconstruction. Writes compact handoff (`M_sp`, `nrow`, `nec`) into `work` for
/// `k_forest_vjp_post`.
#[allow(clippy::too_many_arguments)]
fn run_forest_substep_vjp_pre(
    model_u: &[u32],
    model_f: &[f32],
    tape_buf: &[f32],
    friction: &[f32],
    com: &[f32],
    dr_params: &[f32],
    work: &mut [f32],
    mat: &mut [f32],
    mat_base: usize,
    bar_qpos_in: &mut [f32],
    bar_qvel_in: &mut [f32],
    w: usize,
    lane: usize,
    substep: u32,
    #[comptime] d: ForestDims,
) {
    let base = w * d.work_vjp_stride;
    let q_off = w * d.nq;
    let v_off = w * d.nv;
    let com_off = w * 3;
    let dr_off = w * 6;
    let mass_scale = dr_params[dr_off];
    let restitution = dr_params[dr_off + 5];
    let dt = model_f[d.f_opts + 3];
    let fric_scale = friction[w];

    let t_at = (w * d.substeps + (substep as usize)) * d.tape_stride;
    let t_qpos = t_at;
    let t_qvel = t_qpos + d.nq;
    let t_ctrl = t_qvel + d.nv;
    let t_qacc = t_ctrl + d.nu;
    let t_qacc_con = t_qacc + d.nv;
    let t_qvel_out = t_qacc_con + d.nv;

    // 1. 32-lane parallel in-place reverse semi-implicit Euler integration
    //    (every body owns disjoint `qa..` and `da..`, so updating `bar_qpos_in`/`bar_qvel_in` in-place is race-free).
    let mut b = 1usize + lane;
    while b < d.nb {
        let jt = model_u[d.u_jtype + b];
        let qa = model_u[d.u_qadr + b] as usize;
        let da = model_u[d.u_dadr + b] as usize;
        if jt == JTYPE_FREE {
            let mut k = 0usize;
            while k < 3 {
                let bq = bar_qpos_in[q_off + qa + k];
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
            let b_out = Quat::load_mut(bar_qpos_in, q_off + qa + 3);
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
            let b_qo = Quat::load_mut(bar_qpos_in, q_off + qa);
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
            let bq = bar_qpos_in[q_off + qa];
            bar_qvel_in[v_off + da] = bar_qvel_in[v_off + da] + (dt * bq);
        }
        b += 32;
    }
    sync_cube();

    // Stage qpos/qvel from tape into Shared `(m_q_cur, m_v_cur)` for 1-cycle access across kin/dyn/constraints.
    let mut i = lane;
    while i < d.nq {
        mat[mat_base + d.m_q_cur + i] = tape_buf[t_qpos + i];
        i += 32;
    }
    let mut i = lane;
    while i < d.nv {
        mat[mat_base + d.m_v_cur + i] = tape_buf[t_qvel + i];
        i += 32;
    }
    sync_cube();

    // 2. Reconstruct kinematics, tree-sparse M(q) (skipping unused RNEA/factor), contacts, and constraint rows.
    compute_kin_and_dyn(
        model_u, model_f, com, com_off, mass_scale, work, base, mat, mat_base, lane, true, d,
    );
    detect_and_build_constraints(
        model_u,
        model_f,
        fric_scale,
        restitution,
        work,
        base,
        mat,
        mat_base,
        lane,
        d,
    );

    // Spill compact handoff (`M_sp`, `nrow`, `nec`) into `work` for `k_forest_vjp_post`.
    let mut p = lane;
    while p < d.nnz {
        work[base + d.w_handoff_mass + p] = mat[mat_base + d.m_sp_mass + p];
        p += 32;
    }
    if lane == 0 {
        work[base + d.w_handoff_aux] = mat[mat_base + d.m_aux];
        work[base + d.w_handoff_aux + 1] = mat[mat_base + d.m_aux + 1];
    }
    sync_cube();
}

/// Stage 2a of a reverse-mode VJP substep: Stage 2 (`M_eff * lam2`) and Stage 1 (`H * lam1`)
/// linear solves plus frictionloss velocity cotangent update.
#[cube]
#[allow(clippy::too_many_arguments)]
fn run_forest_substep_vjp_solve(
    model_u: &[u32],
    model_f: &[f32],
    tape_buf: &[f32],
    dr_params: &[f32],
    work: &mut [f32],
    mat: &mut [f32],
    mat_base: usize,
    bar_qvel_in: &mut [f32],
    w: usize,
    lane: usize,
    substep: u32,
    #[comptime] d: ForestDims,
) {
    let base = w * d.work_vjp_stride;
    let v_off = w * d.nv;
    let dr_off = w * 6;
    let kv_scale = dr_params[dr_off + 2];
    let jfric_scale = dr_params[dr_off + 4];
    let dt = model_f[d.f_opts + 3];

    let t_at = (w * d.substeps + (substep as usize)) * d.tape_stride;
    let t_qpos = t_at;
    let t_qvel = t_qpos + d.nq;
    let t_ctrl = t_qvel + d.nv;
    let t_qacc = t_ctrl + d.nu;
    let t_qacc_con = t_qacc + d.nv;

    // Load handoff `M_sp` + tape state into Shared.
    let mut p = lane;
    while p < d.nnz {
        mat[mat_base + d.m_sp_mass + p] = work[base + d.w_handoff_mass + p];
        p += 32;
    }
    if d.has_tendon {
        let mut i = lane;
        while i < d.nq {
            mat[mat_base + d.m_q_cur + i] = tape_buf[t_qpos + i];
            i += 32;
        }
    }
    let mut i = lane;
    while i < d.nv {
        mat[mat_base + d.m_v_cur + i] = tape_buf[t_qvel + i];
        mat[mat_base + d.m_rhs + i] = dt * bar_qvel_in[v_off + i];
        let qa_val = tape_buf[t_qacc + i];
        let qac_val = tape_buf[t_qacc_con + i];
        work[base + d.w_qacc + i] = qa_val;
        work[base + d.w_qacc_con + i] = qac_val;
        mat[mat_base + d.m_qacc_con + i] = qac_val;
        i += 32;
    }
    sync_cube();

    let nrow = work[base + d.w_handoff_aux] as usize;
    let mut nec = 0usize;
    if d.has_elliptic_cone {
        nec = work[base + d.w_handoff_aux + 1] as usize;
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
                extra += dt * (model_f[d.f_damping + i] * jfric_scale);
            }
            if d.integrator == 3u32 {
                let act_id = model_u[d.u_act_idx + i];
                if act_id != NONE_U32 && (model_u[d.u_act_flags + i] & 8u32) != 0u32 {
                    let kv = model_f[d.f_act_kv + i] * kv_scale;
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
                    let _tv = eval_tendon_gpu(model_u, model_f, mat, mat_base, work, base, ti, d);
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
        if nrow > 0 || nec > 0 || d.has_frictionloss {
            sparse_matvec_32(
                model_u,
                mat,
                mat_base + d.m_sp_mass,
                mat_base + d.m_qacc_sm, // lam2
                mat_base + d.m_rhs,
                lane,
                d,
            );
        }
    }

    // Solve Stage 1: H * lam1 = rhs in Shared<[f32]> across 32 lanes.
    if nrow == 0 && nec == 0 && !d.has_frictionloss {
        if implicit_damp {
            // H == M => M * lam1 = M * lam2 => lam1 = lam2 directly!
            let mut i = lane;
            while i < d.nv {
                mat[mat_base + d.m_qacc + i] = mat[mat_base + d.m_qacc_sm + i];
                i += 32;
            }
            sync_cube();
        } else {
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
                mat_base + d.m_qacc, // lam1
                lane,
                d,
            );
        }
    } else {
        scatter_sparse_to_hess_32(
            model_u,
            mat,
            mat_base + d.m_sp_mass,
            mat_base + d.m_hess,
            lane,
            d,
        );

        if d.nv <= 64usize {
            let lane1 = lane + 32usize;
            let mut qac0 = 0.0f32;
            let mut qac1 = 0.0f32;
            if lane < d.nv {
                qac0 = mat[mat_base + d.m_qacc_con + lane];
            }
            if lane1 < d.nv {
                qac1 = mat[mat_base + d.m_qacc_con + lane1];
            }
            let mut r = 0usize;
            while r < nrow {
                let j_at = base + d.w_row_j + r * d.nv;
                let mut j0 = 0.0f32;
                let mut j1 = 0.0f32;
                let mut dot_p = 0.0f32;
                if lane < d.nv {
                    j0 = work[j_at + lane];
                    dot_p += j0 * qac0;
                }
                if lane1 < d.nv {
                    j1 = work[j_at + lane1];
                    dot_p += j1 * qac1;
                }
                let res = plane_sum(dot_p) - work[base + d.w_row_aref + r];
                let bilat = work[base + d.w_row_bilat + r] > 0.5f32;
                if lane == 0 {
                    work[base + d.w_row_aux + r * 2] = res;
                }
                if bilat || res < 0.0f32 {
                    let dw = work[base + d.w_row_d + r];
                    hess_add_rank1_regs_32(mat, mat_base + d.m_hess, dw, j0, j1, lane, d.nv);
                }
                r += 1;
            }
        } else {
            let mut r = 0usize;
            while r < nrow {
                let j_at = base + d.w_row_j + r * d.nv;
                let mut dot_p = 0.0f32;
                let mut k = lane;
                while k < d.nv {
                    let jk = work[j_at + k];
                    mat[mat_base + d.m_row_buf + k] = jk;
                    dot_p += jk * mat[mat_base + d.m_qacc_con + k];
                    k += 32;
                }
                let res = plane_sum(dot_p) - work[base + d.w_row_aref + r];
                let bilat = work[base + d.w_row_bilat + r] > 0.5f32;
                if lane == 0 {
                    work[base + d.w_row_aux + r * 2] = res; // save residual for active check
                }
                if bilat || res < 0.0f32 {
                    sync_cube();
                    let dw = work[base + d.w_row_d + r];
                    let mut i = lane;
                    while i < d.nv {
                        let ji = mat[mat_base + d.m_row_buf + i];
                        if ji != 0.0f32 {
                            let row_i = (i * (i + 1)) >> 1usize;
                            let wji = dw * ji;
                            let mut j = 0usize;
                            while j <= i {
                                let jj = mat[mat_base + d.m_row_buf + j];
                                if jj != 0.0f32 {
                                    mat[mat_base + d.m_hess + row_i + j] =
                                        mat[mat_base + d.m_hess + row_i + j] + wji * jj;
                                }
                                j += 1;
                            }
                        }
                        i += 32;
                    }
                    sync_cube();
                }
                r += 1;
            }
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
                            let row_i = (i * (i + 1)) >> 1usize;
                            let h0 = ev.h00 * ji0 + ev.h01 * ji1 + ev.h02 * ji2;
                            let h1 = ev.h01 * ji0 + ev.h11 * ji1 + ev.h12 * ji2;
                            let h2 = ev.h02 * ji0 + ev.h12 * ji1 + ev.h22 * ji2;
                            let mut j = 0usize;
                            while j <= i {
                                let v = h0 * work[j0 + j] + h1 * work[j1 + j] + h2 * work[j2 + j];
                                if v != 0.0f32 {
                                    mat[mat_base + d.m_hess + row_i + j] =
                                        mat[mat_base + d.m_hess + row_i + j] + v;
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
        if d.has_frictionloss {
            let mut i = lane;
            while i < d.nv {
                let fl = model_f[d.f_floss + i] * jfric_scale;
                if fl > 0.0f32 {
                    let aref = -model_f[d.f_floss_b + i] * mat[mat_base + d.m_v_cur + i];
                    let dw = model_f[d.f_floss_dw + i];
                    let rf = fl / dw;
                    let res = mat[mat_base + d.m_qacc_con + i] - aref;
                    if res > -rf && res < rf {
                        let diag_i = ((i * (i + 1)) >> 1usize) + i;
                        mat[mat_base + d.m_hess + diag_i] = mat[mat_base + d.m_hess + diag_i] + dw;
                    }
                }
                i += 32;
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
    }

    // Copy lam1 & lam2 into work[w_lam1 / w_lam2] for reverse-RNEA and contact VJP.
    let mut i = lane;
    while i < d.nv {
        work[base + d.w_lam1 + i] = mat[mat_base + d.m_qacc + i];
        work[base + d.w_lam2 + i] = mat[mat_base + d.m_qacc_sm + i];
        if d.has_frictionloss {
            let fl = model_f[d.f_floss + i] * jfric_scale;
            if fl > 0.0f32 {
                let b_val = model_f[d.f_floss_b + i];
                let aref = -b_val * mat[mat_base + d.m_v_cur + i];
                let dw = model_f[d.f_floss_dw + i];
                let rf = fl / dw;
                let res = mat[mat_base + d.m_qacc_con + i] - aref;
                if res > -rf && res < rf {
                    bar_qvel_in[v_off + i] =
                        bar_qvel_in[v_off + i] - dw * mat[mat_base + d.m_qacc + i] * b_val;
                }
            }
        }
        i += 32;
    }
    sync_cube();
}

/// Stage 2b of a reverse-mode VJP substep: actuator/passive VJP, dual reverse-RNEA adjoints,
/// active contact/limit/equality/tendon VJP, and leaves-to-root kinematic propagation.
/// Requires ZERO Hessian/mass matrices in Shared (`140 B` for G1 -> max 8 TG/core occupancy).
#[cube]
#[allow(clippy::too_many_arguments)]
fn run_forest_substep_vjp_rnea(
    model_u: &[u32],
    model_f: &[f32],
    tape_buf: &[f32],
    friction: &[f32],
    dr_params: &[f32],
    work: &mut [f32],
    mat: &mut [f32],
    mat_base: usize,
    v_sh_off: usize,
    bar_qpos_in: &mut [f32],
    bar_qvel_in: &mut [f32],
    bar_ctrl_acc: &mut [f32],
    w: usize,
    lane: usize,
    substep: u32,
    #[comptime] d: ForestDims,
) {
    let base = w * d.work_vjp_stride;
    let q_off = w * d.nq;
    let v_off = w * d.nv;
    let u_off = w * d.nu;
    let dr_off = w * 6;
    let mass_scale = dr_params[dr_off];
    let kp_scale = dr_params[dr_off + 1];
    let kv_scale = dr_params[dr_off + 2];
    let motor_strength = dr_params[dr_off + 3];
    let jfric_scale = dr_params[dr_off + 4];
    let fric_scale = friction[w];

    let t_at = (w * d.substeps + (substep as usize)) * d.tape_stride;
    let t_qpos = t_at;
    let t_qvel = t_qpos + d.nq;
    let t_ctrl = t_qvel + d.nv;

    if d.has_tendon {
        let mut i = lane;
        while i < d.nq {
            mat[mat_base + d.m_q_cur + i] = tape_buf[t_qpos + i];
            i += 32;
        }
    }
    let mut i = lane;
    while i < d.nv {
        mat[v_sh_off + i] = tape_buf[t_qvel + i];
        i += 32;
    }
    sync_cube();

    let nrow = work[base + d.w_handoff_aux] as usize;
    let passive_disabled = (d.disableflags & (1u32 << 5u32)) != 0u32;
    let eulerdamp_disabled = (d.disableflags & (1u32 << 16u32)) != 0u32;
    let implicit_damp = (d.integrator == 3u32) || (d.integrator == 0u32 && !eulerdamp_disabled);

    // 3. 32-lane parallel analytical actuator & passive force VJPs -> bar_ctrl_acc, bar_qpos_in, bar_qvel_in.
    let act_disabled = (d.disableflags & (1u32 << 10u32)) != 0u32;
    let clampctrl_disabled = (d.disableflags & (1u32 << 7u32)) != 0u32;
    let mut i = lane;
    while i < d.nv {
        let l1 = work[base + d.w_lam1 + i];
        if !passive_disabled {
            bar_qvel_in[v_off + i] =
                bar_qvel_in[v_off + i] - ((model_f[d.f_damping + i] * jfric_scale) * l1);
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
            let gain = model_f[d.f_act_kp + i] * kp_scale;
            let kq = model_f[d.f_act_kq + i] * kp_scale;
            let kv = model_f[d.f_act_kv + i] * kv_scale;
            let mut raw_force = gain * u;
            if (flags & 8u32) != 0u32 {
                raw_force -= kq * (gear * tape_buf[t_qpos + qa]);
                raw_force -= kv * (gear * tape_buf[t_qvel + i]);
            }
            let mut force_sat = false;
            if (flags & 2u32) != 0u32 {
                let lo = model_f[d.f_act_afrc + i * 2] * motor_strength;
                let hi = model_f[d.f_act_afrc + i * 2 + 1] * motor_strength;
                if raw_force < lo || raw_force > hi {
                    force_sat = true;
                }
                raw_force = min(max(raw_force, lo), hi);
            }
            let raw_tau = gear * raw_force;
            if (flags & 4u32) != 0u32 {
                let lo = model_f[d.f_act_frclim + i * 2] * motor_strength;
                let hi = model_f[d.f_act_frclim + i * 2 + 1] * motor_strength;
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
                    bar_qpos_in[q_off + qa] = bar_qpos_in[q_off + qa] - (gear * gear * kq * l1);
                    bar_qvel_in[v_off + i] = bar_qvel_in[v_off + i] - (gear * gear * kv * l1);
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
                    mat,
                    mat_base,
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
                let mut gain = 0.0f32;
                gain = model_f[gp_at] * kp_scale;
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
                        + (model_f[bp_at + 1] * kp_scale) * length
                        + (model_f[bp_at + 2] * kv_scale) * velocity;
                } else if btype == 2u32 {
                    bias = eval_muscle_bias_gpu(model_f, bp_at, lr0, lr1, length);
                }
                let raw_force = gain * u + bias;
                let mut force_sat = false;
                if (aflags & 2u32) != 0u32
                    && (raw_force < model_f[p_at + 3] * motor_strength
                        || raw_force > model_f[p_at + 4] * motor_strength)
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

    // 5. 32-lane parallel Reverse-RNEA (reads `qvel` from on-chip Shared `v_sh_off`).
    accumulate_vjp_rnea(
        model_u,
        model_f,
        mat,
        v_sh_off,
        base + d.w_qacc_con,
        base + d.w_lam1,
        mass_scale,
        work,
        base,
        bar_qvel_in,
        v_off,
        lane,
        true,
        d,
    );
    if implicit_damp {
        // Store a_diff = qacc - qacc_con in w_dir.
        let mut i = lane;
        while i < d.nv {
            work[base + d.w_dir + i] = work[base + d.w_qacc + i] - work[base + d.w_qacc_con + i];
            i += 32;
        }
        sync_cube();
        accumulate_vjp_rnea(
            model_u,
            model_f,
            mat,
            v_sh_off,
            base + d.w_dir,
            base + d.w_lam2,
            mass_scale,
            work,
            base,
            bar_qvel_in,
            v_off,
            lane,
            false,
            d,
        );
    }

    // 6. 32-lane parallel analytical active contact & joint-limit VJP.
    //    Reuses dead scratch `cacc`, `cfrc`, `bar_cfrc` (on-chip Shared when `d.use_rnea_shared`)
    //    to accumulate per-body contact wrenches in O(1) per unique contacting body via
    //    ballot-by-body `plane_sum`, then sweeps leaves-to-root ONCE into `bar_cdof`.
    if nrow > 0 || d.has_tendon {
        let sh = d.use_rnea_shared;
        if lane < 6 {
            r_set(
                mat,
                work,
                d.r_bar_cacc + lane,
                base + d.w_v_u1 + lane,
                0.0f32,
                sh,
            );
            r_set(
                mat,
                work,
                d.r_bar_cvel + lane,
                base + d.w_v_u2 + lane,
                0.0f32,
                sh,
            );
        }
        let mut k = lane;
        while k < d.nb * 6 {
            r_set(mat, work, d.r_cacc + k, base + d.w_cacc + k, 0.0f32, sh);
            r_set(mat, work, d.r_cfrc + k, base + d.w_cfrc + k, 0.0f32, sh);
            r_set(
                mat,
                work,
                d.r_bar_cfrc + k,
                base + d.w_bar_cfrc + k,
                0.0f32,
                sh,
            );
            k += 32;
        }
        sync_cube();

        // Precompute spatial motions V_b(qacc_con) (`v_u1` / `r_bar_cacc`) and V_b(lam1) (`v_u2` / `r_bar_cvel`).
        let mut lv = 1usize;
        while lv <= d.max_depth {
            let ls = model_u[d.u_level_ptr + lv] as usize;
            let le = model_u[d.u_level_ptr + lv + 1] as usize;
            let total = (le - ls) * 6;
            let mut idx = lane;
            while idx < total {
                let b = model_u[d.u_level_bodies + ls + (idx / 6)] as usize;
                let m = idx % 6;
                let p = model_u[d.u_parent + b] as usize;
                let jt = model_u[d.u_jtype + b];
                let da = model_u[d.u_dadr + b] as usize;
                let width = joint_dof_width(jt, d.has_ball);
                let mut v1 = r_get(
                    mat,
                    work,
                    d.r_bar_cacc + p * 6 + m,
                    base + d.w_v_u1 + p * 6 + m,
                    sh,
                );
                let mut v2 = r_get(
                    mat,
                    work,
                    d.r_bar_cvel + p * 6 + m,
                    base + d.w_v_u2 + p * 6 + m,
                    sh,
                );
                let mut k = 0usize;
                while k < width {
                    let cd = work[base + d.w_cdof + (da + k) * 6 + m];
                    v1 += cd * work[base + d.w_qacc_con + da + k];
                    v2 += cd * work[base + d.w_lam1 + da + k];
                    k += 1;
                }
                r_set(
                    mat,
                    work,
                    d.r_bar_cacc + b * 6 + m,
                    base + d.w_v_u1 + b * 6 + m,
                    v1,
                    sh,
                );
                r_set(
                    mat,
                    work,
                    d.r_bar_cvel + b * 6 + m,
                    base + d.w_v_u2 + b * 6 + m,
                    v2,
                    sh,
                );
                idx += 32;
            }
            sync_cube();
            lv += 1;
        }

        let mut lam1_0 = 0.0f32;
        let mut lam1_1 = 0.0f32;
        let mut bv0 = 0.0f32;
        let mut bv1 = 0.0f32;
        if d.nv <= 64usize {
            if lane < d.nv {
                lam1_0 = work[base + d.w_lam1 + lane];
            }
            if lane + 32usize < d.nv {
                lam1_1 = work[base + d.w_lam1 + lane + 32usize];
            }
        }
        let mut any_contact_row = false;
        let mut has_parallel_contact = false;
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

                let mut j_lam_p = 0.0f32;
                if d.nv <= 64usize {
                    let lane1 = lane + 32usize;
                    let mut j0 = 0.0f32;
                    let mut j1 = 0.0f32;
                    if lane < d.nv {
                        j0 = work[j_at + lane];
                        j_lam_p += j0 * lam1_0;
                    }
                    if lane1 < d.nv {
                        j1 = work[j_at + lane1];
                        j_lam_p += j1 * lam1_1;
                    }
                    let j_lam = plane_sum(j_lam_p);
                    let v_coeff = -dw * j_lam * b_val;
                    bv0 += v_coeff * j0;
                    bv1 += v_coeff * j1;
                    j_lam_p = j_lam;
                } else {
                    let mut k = lane;
                    while k < d.nv {
                        let jk = work[j_at + k];
                        mat[mat_base + d.m_row_buf + k] = jk;
                        j_lam_p += jk * work[base + d.w_lam1 + k];
                        k += 32;
                    }
                    let j_lam = plane_sum(j_lam_p);
                    let v_coeff = -dw * j_lam * b_val;
                    let mut k = lane;
                    while k < d.nv {
                        let jk = mat[mat_base + d.m_row_buf + k];
                        if jk != 0.0f32 {
                            bar_qvel_in[v_off + k] = bar_qvel_in[v_off + k] + (v_coeff * jk);
                        }
                        k += 32;
                    }
                    j_lam_p = j_lam;
                }
                let j_lam = j_lam_p;

                if tag >= 0.0f32 {
                    any_contact_row = true;
                    has_parallel_contact = true;
                    if lane == 0 {
                        work[base + d.w_row_aux + r * 2 + 1] = j_lam;
                    }
                } else if d.has_equality && tag <= -19999.5f32 {
                    any_contact_row = true;
                    if lane == 0 {
                        let ei = (-(tag + 20000.0f32) + 0.5f32) as usize;
                        let ax = (work[m_at + 1] + 0.5f32) as usize;
                        let o1 = model_u[d.u_eq_meta + ei * 4 + 2];
                        let o2 = model_u[d.u_eq_meta + ei * 4 + 3];
                        let b1 = o1 as usize;
                        let b2 = if o2 == NONE_U32 { 0usize } else { o2 as usize };
                        let d_at = d.f_eq_data + ei * 11;
                        let xb1 = Vec3::load_mut(work, base + d.w_xpos + b1 * 3);
                        let xb2 = Vec3::load_mut(work, base + d.w_xpos + b2 * 3);
                        let q1 = Quat::load_mut(work, base + d.w_xquat + b1 * 4);
                        let q2 = Quat::load_mut(work, base + d.w_xquat + b2 * 4);
                        let p1 = xb1.add(q1.rotate(Vec3::load(model_f, d_at)));
                        let p2 = xb2.add(q2.rotate(Vec3::load(model_f, d_at + 3)));
                        let err = p1.sub(p2);
                        let mut axis = Vec3::new(0.0f32, 0.0f32, 1.0f32);
                        let mut err_k = err.z;
                        if ax == 0 {
                            axis = Vec3::new(1.0f32, 0.0f32, 0.0f32);
                            err_k = err.x;
                        } else if ax == 1 {
                            axis = Vec3::new(0.0f32, 1.0f32, 0.0f32);
                            err_k = err.y;
                        }

                        let c1 = -dw * j_lam;
                        let c1b = c1 * b_val;
                        let c2 = -dw * res;
                        let tau1 = p1.cross(axis);
                        let tau2 = p2.cross(axis);
                        if b1 > 0 {
                            let s1 = b1 * 6;
                            r_add(
                                mat,
                                work,
                                d.r_cacc + s1,
                                base + d.w_cacc + s1,
                                c1 * tau1.x,
                                sh,
                            );
                            r_add(
                                mat,
                                work,
                                d.r_cacc + s1 + 1,
                                base + d.w_cacc + s1 + 1,
                                c1 * tau1.y,
                                sh,
                            );
                            r_add(
                                mat,
                                work,
                                d.r_cacc + s1 + 2,
                                base + d.w_cacc + s1 + 2,
                                c1 * tau1.z,
                                sh,
                            );
                            r_add(
                                mat,
                                work,
                                d.r_cacc + s1 + 3,
                                base + d.w_cacc + s1 + 3,
                                c1 * axis.x,
                                sh,
                            );
                            r_add(
                                mat,
                                work,
                                d.r_cacc + s1 + 4,
                                base + d.w_cacc + s1 + 4,
                                c1 * axis.y,
                                sh,
                            );
                            r_add(
                                mat,
                                work,
                                d.r_cacc + s1 + 5,
                                base + d.w_cacc + s1 + 5,
                                c1 * axis.z,
                                sh,
                            );
                            r_add(
                                mat,
                                work,
                                d.r_cfrc + s1,
                                base + d.w_cfrc + s1,
                                c1b * tau1.x,
                                sh,
                            );
                            r_add(
                                mat,
                                work,
                                d.r_cfrc + s1 + 1,
                                base + d.w_cfrc + s1 + 1,
                                c1b * tau1.y,
                                sh,
                            );
                            r_add(
                                mat,
                                work,
                                d.r_cfrc + s1 + 2,
                                base + d.w_cfrc + s1 + 2,
                                c1b * tau1.z,
                                sh,
                            );
                            r_add(
                                mat,
                                work,
                                d.r_cfrc + s1 + 3,
                                base + d.w_cfrc + s1 + 3,
                                c1b * axis.x,
                                sh,
                            );
                            r_add(
                                mat,
                                work,
                                d.r_cfrc + s1 + 4,
                                base + d.w_cfrc + s1 + 4,
                                c1b * axis.y,
                                sh,
                            );
                            r_add(
                                mat,
                                work,
                                d.r_cfrc + s1 + 5,
                                base + d.w_cfrc + s1 + 5,
                                c1b * axis.z,
                                sh,
                            );
                            r_add(
                                mat,
                                work,
                                d.r_bar_cfrc + s1,
                                base + d.w_bar_cfrc + s1,
                                c2 * tau1.x,
                                sh,
                            );
                            r_add(
                                mat,
                                work,
                                d.r_bar_cfrc + s1 + 1,
                                base + d.w_bar_cfrc + s1 + 1,
                                c2 * tau1.y,
                                sh,
                            );
                            r_add(
                                mat,
                                work,
                                d.r_bar_cfrc + s1 + 2,
                                base + d.w_bar_cfrc + s1 + 2,
                                c2 * tau1.z,
                                sh,
                            );
                            r_add(
                                mat,
                                work,
                                d.r_bar_cfrc + s1 + 3,
                                base + d.w_bar_cfrc + s1 + 3,
                                c2 * axis.x,
                                sh,
                            );
                            r_add(
                                mat,
                                work,
                                d.r_bar_cfrc + s1 + 4,
                                base + d.w_bar_cfrc + s1 + 4,
                                c2 * axis.y,
                                sh,
                            );
                            r_add(
                                mat,
                                work,
                                d.r_bar_cfrc + s1 + 5,
                                base + d.w_bar_cfrc + s1 + 5,
                                c2 * axis.z,
                                sh,
                            );
                        }
                        if b2 > 0 {
                            let s2 = b2 * 6;
                            r_add(
                                mat,
                                work,
                                d.r_cacc + s2,
                                base + d.w_cacc + s2,
                                -c1 * tau2.x,
                                sh,
                            );
                            r_add(
                                mat,
                                work,
                                d.r_cacc + s2 + 1,
                                base + d.w_cacc + s2 + 1,
                                -c1 * tau2.y,
                                sh,
                            );
                            r_add(
                                mat,
                                work,
                                d.r_cacc + s2 + 2,
                                base + d.w_cacc + s2 + 2,
                                -c1 * tau2.z,
                                sh,
                            );
                            r_add(
                                mat,
                                work,
                                d.r_cacc + s2 + 3,
                                base + d.w_cacc + s2 + 3,
                                -c1 * axis.x,
                                sh,
                            );
                            r_add(
                                mat,
                                work,
                                d.r_cacc + s2 + 4,
                                base + d.w_cacc + s2 + 4,
                                -c1 * axis.y,
                                sh,
                            );
                            r_add(
                                mat,
                                work,
                                d.r_cacc + s2 + 5,
                                base + d.w_cacc + s2 + 5,
                                -c1 * axis.z,
                                sh,
                            );
                            r_add(
                                mat,
                                work,
                                d.r_cfrc + s2,
                                base + d.w_cfrc + s2,
                                -c1b * tau2.x,
                                sh,
                            );
                            r_add(
                                mat,
                                work,
                                d.r_cfrc + s2 + 1,
                                base + d.w_cfrc + s2 + 1,
                                -c1b * tau2.y,
                                sh,
                            );
                            r_add(
                                mat,
                                work,
                                d.r_cfrc + s2 + 2,
                                base + d.w_cfrc + s2 + 2,
                                -c1b * tau2.z,
                                sh,
                            );
                            r_add(
                                mat,
                                work,
                                d.r_cfrc + s2 + 3,
                                base + d.w_cfrc + s2 + 3,
                                -c1b * axis.x,
                                sh,
                            );
                            r_add(
                                mat,
                                work,
                                d.r_cfrc + s2 + 4,
                                base + d.w_cfrc + s2 + 4,
                                -c1b * axis.y,
                                sh,
                            );
                            r_add(
                                mat,
                                work,
                                d.r_cfrc + s2 + 5,
                                base + d.w_cfrc + s2 + 5,
                                -c1b * axis.z,
                                sh,
                            );
                            r_add(
                                mat,
                                work,
                                d.r_bar_cfrc + s2,
                                base + d.w_bar_cfrc + s2,
                                -c2 * tau2.x,
                                sh,
                            );
                            r_add(
                                mat,
                                work,
                                d.r_bar_cfrc + s2 + 1,
                                base + d.w_bar_cfrc + s2 + 1,
                                -c2 * tau2.y,
                                sh,
                            );
                            r_add(
                                mat,
                                work,
                                d.r_bar_cfrc + s2 + 2,
                                base + d.w_bar_cfrc + s2 + 2,
                                -c2 * tau2.z,
                                sh,
                            );
                            r_add(
                                mat,
                                work,
                                d.r_bar_cfrc + s2 + 3,
                                base + d.w_bar_cfrc + s2 + 3,
                                -c2 * axis.x,
                                sh,
                            );
                            r_add(
                                mat,
                                work,
                                d.r_bar_cfrc + s2 + 4,
                                base + d.w_bar_cfrc + s2 + 4,
                                -c2 * axis.y,
                                sh,
                            );
                            r_add(
                                mat,
                                work,
                                d.r_bar_cfrc + s2 + 5,
                                base + d.w_bar_cfrc + s2 + 5,
                                -c2 * axis.z,
                                sh,
                            );
                        }

                        let mut f_err = axis.scale(-dw * j_lam * k_val * imp);
                        if pos_pen > 1e-10f32 {
                            let dimp = eval_dimp_dpos_gpu(
                                model_f[d.f_eq_solimp + ei * 5],
                                model_f[d.f_eq_solimp + ei * 5 + 1],
                                model_f[d.f_eq_solimp + ei * 5 + 2],
                                model_f[d.f_eq_solimp + ei * 5 + 3],
                                model_f[d.f_eq_solimp + ei * 5 + 4],
                                pos_pen,
                            );
                            let dd_dimp = dw / max(imp * (1.0f32 - imp), 1e-12f32);
                            let bar_pimp =
                                -dw * j_lam * k_val * err_k * dimp - dd_dimp * dimp * res * j_lam;
                            f_err = f_err.add(err.scale(bar_pimp / pos_pen));
                        }
                        if b1 > 0 {
                            let w1_b1 = r_vec3(
                                mat,
                                work,
                                d.r_bar_cacc + b1 * 6,
                                base + d.w_v_u1 + b1 * 6,
                                sh,
                            )
                            .add(Vec3::load_mut(work, base + d.w_cvel + b1 * 6).scale(b_val));
                            let w2_b1 = r_vec3(
                                mat,
                                work,
                                d.r_bar_cvel + b1 * 6,
                                base + d.w_v_u2 + b1 * 6,
                                sh,
                            );
                            let bar_p1_j =
                                axis.cross(w1_b1).scale(c1).add(axis.cross(w2_b1).scale(c2));
                            let f_pt1 = f_err.add(bar_p1_j);
                            let old_x = Vec3::load_mut(work, base + d.w_bar_xpos + b1 * 3);
                            let old_t = Vec3::load_mut(work, base + d.w_bar_trq + b1 * 3);
                            old_x.add(f_pt1).store(work, base + d.w_bar_xpos + b1 * 3);
                            old_t
                                .add(p1.sub(xb1).cross(f_pt1))
                                .store(work, base + d.w_bar_trq + b1 * 3);
                        }
                        if b2 > 0 {
                            let w1_b2 = r_vec3(
                                mat,
                                work,
                                d.r_bar_cacc + b2 * 6,
                                base + d.w_v_u1 + b2 * 6,
                                sh,
                            )
                            .add(Vec3::load_mut(work, base + d.w_cvel + b2 * 6).scale(b_val));
                            let w2_b2 = r_vec3(
                                mat,
                                work,
                                d.r_bar_cvel + b2 * 6,
                                base + d.w_v_u2 + b2 * 6,
                                sh,
                            );
                            let bar_p2_j = axis
                                .cross(w1_b2)
                                .scale(-c1)
                                .add(axis.cross(w2_b2).scale(-c2));
                            let f_pt2 = bar_p2_j.sub(f_err);
                            let old_x = Vec3::load_mut(work, base + d.w_bar_xpos + b2 * 3);
                            let old_t = Vec3::load_mut(work, base + d.w_bar_trq + b2 * 3);
                            old_x.add(f_pt2).store(work, base + d.w_bar_xpos + b2 * 3);
                            old_t
                                .add(p2.sub(xb2).cross(f_pt2))
                                .store(work, base + d.w_bar_trq + b2 * 3);
                        }
                    }
                } else if tag > -5000.0f32 && tag < 0.0f32 && lane == 0 {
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
                    let body = model_u[d.u_dof_body + da] as usize;
                    let qa = model_u[d.u_qadr + body] as usize;
                    bar_qpos_in[q_off + qa] = bar_qpos_in[q_off + qa] + (bar_pos * sign);
                }
            }
            r += 1;
        }
        if d.nv <= 64usize {
            if lane < d.nv && bv0 != 0.0f32 {
                bar_qvel_in[v_off + lane] = bar_qvel_in[v_off + lane] + bv0;
            }
            let lane1 = lane + 32usize;
            if lane1 < d.nv && bv1 != 0.0f32 {
                bar_qvel_in[v_off + lane1] = bar_qvel_in[v_off + lane1] + bv1;
            }
        }

        // 32-lane parallel active contact derivatives + ballot-by-body `plane_sum` reduction.
        if has_parallel_contact {
            sync_cube();
            let lane_bit = 1u32 << (lane as u32);
            let mut base_r = 0usize;
            while base_r < nrow {
                let rr = base_r + lane;
                let mut b2_u32 = 0u32;
                let mut b1_u32 = 0u32;
                let mut c1 = 0.0f32;
                let mut c1b = 0.0f32;
                let mut c2 = 0.0f32;
                let mut f_tau = Vec3::zero();
                let mut axis = Vec3::zero();
                let mut f_pt2 = Vec3::zero();
                let mut t_pt2 = Vec3::zero();
                let mut f_pt1 = Vec3::zero();
                let mut t_pt1 = Vec3::zero();

                if rr < nrow {
                    let res = work[base + d.w_row_aux + rr * 2];
                    let bilat = work[base + d.w_row_bilat + rr] > 0.5f32;
                    let m_at = base + d.w_row_meta + rr * 6;
                    let tag = work[m_at];
                    if (bilat || res < 0.0f32) && tag >= 0.0f32 {
                        let j_lam = work[base + d.w_row_aux + rr * 2 + 1];
                        let dw = work[base + d.w_row_d + rr];
                        let k_val = work[m_at + 2];
                        let b_val = work[m_at + 3];
                        let imp = work[m_at + 4];
                        let pos_pen = work[m_at + 5];
                        let ci = (tag + 0.5f32) as usize;
                        let fi = (work[m_at + 1] + 0.5f32) as usize;
                        let p = work[base + d.w_con_meta + ci * 4] as usize;
                        let b1 = work[base + d.w_con_meta + ci * 4 + 1] as usize;
                        let b2 = work[base + d.w_con_meta + ci * 4 + 2] as usize;
                        b1_u32 = b1 as u32;
                        b2_u32 = b2 as u32;
                        let cpos = Vec3::load_mut(work, base + d.w_con_pos + ci * 3);
                        let cn = Vec3::load_mut(work, base + d.w_con_norm + ci * 3);
                        let ct1 = Vec3::load_mut(work, base + d.w_con_t1 + ci * 3);
                        let ct2 = Vec3::load_mut(work, base + d.w_con_t2 + ci * 3);
                        let dim = model_u[d.u_pair_dim + p];
                        let mu1 = model_f[d.f_pair_fric + p * 2] * fric_scale;
                        let mu2 = model_f[d.f_pair_fric + p * 2 + 1] * fric_scale;
                        axis = cn;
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

                        c1 = -dw * j_lam;
                        c1b = c1 * b_val;
                        c2 = -dw * res;
                        f_tau = cpos.cross(axis);

                        let w1_diff = r_vec3(
                            mat,
                            work,
                            d.r_bar_cacc + b2 * 6,
                            base + d.w_v_u1 + b2 * 6,
                            sh,
                        )
                        .sub(r_vec3(
                            mat,
                            work,
                            d.r_bar_cacc + b1 * 6,
                            base + d.w_v_u1 + b1 * 6,
                            sh,
                        ))
                        .add(
                            Vec3::load_mut(work, base + d.w_cvel + b2 * 6)
                                .sub(Vec3::load_mut(work, base + d.w_cvel + b1 * 6))
                                .scale(b_val),
                        );
                        let w2_diff = r_vec3(
                            mat,
                            work,
                            d.r_bar_cvel + b2 * 6,
                            base + d.w_v_u2 + b2 * 6,
                            sh,
                        )
                        .sub(r_vec3(
                            mat,
                            work,
                            d.r_bar_cvel + b1 * 6,
                            base + d.w_v_u2 + b1 * 6,
                            sh,
                        ));
                        let bar_cpos = axis
                            .cross(w1_diff)
                            .scale(c1)
                            .add(axis.cross(w2_diff).scale(c2));

                        f_pt2 = cn
                            .scale(bar_dist)
                            .add(bar_cpos.sub(cn.scale(0.5f32 * bar_cpos.dot(cn))));
                        if b2 == 0 {
                            f_pt1 = cn
                                .scale(-bar_dist)
                                .add(bar_cpos.sub(cn.scale(0.5f32 * bar_cpos.dot(cn))));
                        } else {
                            f_pt1 = cn.scale(-bar_dist).add(bar_cpos.scale(0.5f32));
                        }
                        if d.has_sphere_cylinder && b1 > 0 && b2 > 0 {
                            let g1 = model_u[d.u_pair_g1 + p] as usize;
                            let g2 = model_u[d.u_pair_g2 + p] as usize;
                            let k1 = model_u[d.u_geom_kind + g1];
                            let k2 = model_u[d.u_geom_kind + g2];
                            if (k1 == GEOM_SPHERE && k2 == GEOM_CYLINDER)
                                || (k1 == GEOM_CYLINDER && k2 == GEOM_SPHERE)
                            {
                                let v1_diff = r_vec3(
                                    mat,
                                    work,
                                    d.r_bar_cacc + b2 * 6 + 3,
                                    base + d.w_v_u1 + b2 * 6 + 3,
                                    sh,
                                )
                                .sub(r_vec3(
                                    mat,
                                    work,
                                    d.r_bar_cacc + b1 * 6 + 3,
                                    base + d.w_v_u1 + b1 * 6 + 3,
                                    sh,
                                ))
                                .add(
                                    Vec3::load_mut(work, base + d.w_cvel + b2 * 6 + 3)
                                        .sub(Vec3::load_mut(work, base + d.w_cvel + b1 * 6 + 3))
                                        .scale(b_val),
                                )
                                .add(w1_diff.cross(cpos));
                                let v2_diff = r_vec3(
                                    mat,
                                    work,
                                    d.r_bar_cvel + b2 * 6 + 3,
                                    base + d.w_v_u2 + b2 * 6 + 3,
                                    sh,
                                )
                                .sub(r_vec3(
                                    mat,
                                    work,
                                    d.r_bar_cvel + b1 * 6 + 3,
                                    base + d.w_v_u2 + b1 * 6 + 3,
                                    sh,
                                ))
                                .add(w2_diff.cross(cpos));
                                let bar_axis = v1_diff.scale(c1).add(v2_diff.scale(c2));
                                let p1 = Vec3::load_mut(work, base + d.w_gpos + g1 * 3);
                                let p2 = Vec3::load_mut(work, base + d.w_gpos + g2 * 3);
                                let s_r1 = model_f[d.f_geom_size + g1 * 3];
                                let s_r2 = model_f[d.f_geom_size + g2 * 3];
                                let r_sum = max(s_r1 + s_r2, 1e-4f32);
                                let bc_n = cn.scale(0.5f32 * bar_cpos.dot(cn));
                                let bc_t = bar_cpos.sub(cn.scale(bar_cpos.dot(cn)));
                                let frac2 = s_r1 / r_sum;
                                let frac1 = s_r2 / r_sum;
                                let dist_c = max(p2.sub(p1).dot(cn).abs(), s_r1);
                                let ba_t = bar_axis.sub(cn.scale(bar_axis.dot(cn)));
                                let f_curv = ba_t.div(max(dist_c, 1e-3f32));
                                f_pt2 = cn
                                    .scale(bar_dist)
                                    .add(bc_n)
                                    .add(bc_t.scale(frac2))
                                    .add(f_curv);
                                f_pt1 = cn
                                    .scale(-bar_dist)
                                    .add(bc_n)
                                    .add(bc_t.scale(frac1))
                                    .sub(f_curv);
                            }
                        }
                        if b2 > 0 {
                            let xb2 = Vec3::load_mut(work, base + d.w_xpos + b2 * 3);
                            let mut lever2 = cpos.sub(xb2);
                            if d.has_plane_cylinder
                                || d.has_sphere_cylinder
                                || d.has_hfield
                                || d.has_box_terrain
                            {
                                let g1 = model_u[d.u_pair_g1 + p] as usize;
                                let g2 = model_u[d.u_pair_g2 + p] as usize;
                                let k1 = model_u[d.u_geom_kind + g1];
                                let k2 = model_u[d.u_geom_kind + g2];
                                if (k1 == GEOM_PLANE
                                    || k1 == GEOM_SPHERE
                                    || k1 == GEOM_HFIELD
                                    || k1 == GEOM_BOX_TERRAIN)
                                    && k2 == GEOM_CYLINDER
                                {
                                    let p2 = Vec3::load_mut(work, base + d.w_gpos + g2 * 3);
                                    let cyl_ax = mat3_col(work, base + d.w_gmat + g2 * 9, 2);
                                    let rel = cpos.sub(p2);
                                    let axial = cyl_ax.scale(rel.dot(cyl_ax));
                                    lever2 = p2.add(axial).sub(xb2);
                                } else if k1 == GEOM_CYLINDER && k2 == GEOM_SPHERE {
                                    let p2 = Vec3::load_mut(work, base + d.w_gpos + g2 * 3);
                                    lever2 = p2.sub(xb2);
                                }
                            }
                            t_pt2 = lever2.cross(f_pt2);
                        }
                        if b1 > 0 {
                            let xb1 = Vec3::load_mut(work, base + d.w_xpos + b1 * 3);
                            let mut lever1 = cpos.sub(xb1);
                            if d.has_sphere_cylinder || d.has_hfield || d.has_box_terrain {
                                let g1 = model_u[d.u_pair_g1 + p] as usize;
                                let g2 = model_u[d.u_pair_g2 + p] as usize;
                                let k1 = model_u[d.u_geom_kind + g1];
                                let k2 = model_u[d.u_geom_kind + g2];
                                if k1 == GEOM_SPHERE && k2 == GEOM_CYLINDER {
                                    let p1 = Vec3::load_mut(work, base + d.w_gpos + g1 * 3);
                                    lever1 = p1.sub(xb1);
                                } else if k1 == GEOM_CYLINDER
                                    && (k2 == GEOM_SPHERE
                                        || k2 == GEOM_HFIELD
                                        || k2 == GEOM_BOX_TERRAIN)
                                {
                                    let p1 = Vec3::load_mut(work, base + d.w_gpos + g1 * 3);
                                    let cyl_ax = mat3_col(work, base + d.w_gmat + g1 * 9, 2);
                                    let rel = cpos.sub(p1);
                                    let axial = cyl_ax.scale(rel.dot(cyl_ax));
                                    lever1 = p1.add(axial).sub(xb1);
                                }
                            }
                            t_pt1 = lever1.cross(f_pt1);
                        }
                    }
                }

                // Ballot-by-body reduction for `b2 > 0` (typically 1-2 unique foot bodies!).
                let mut pend_b2 = b2_u32 != 0u32;
                let mut mask_b2 = plane_sum(if pend_b2 { lane_bit } else { 0u32 });
                while mask_b2 != 0u32 {
                    let leader = mask_b2.trailing_zeros();
                    let target_b = plane_shuffle(b2_u32, leader);
                    let m = if pend_b2 && b2_u32 == target_b {
                        1.0f32
                    } else {
                        0.0f32
                    };
                    let c1_m = c1 * m;
                    let c1b_m = c1b * m;
                    let c2_m = c2 * m;
                    let sa0 = plane_sum(c1_m * f_tau.x);
                    let sa1 = plane_sum(c1_m * f_tau.y);
                    let sa2 = plane_sum(c1_m * f_tau.z);
                    let sa3 = plane_sum(c1_m * axis.x);
                    let sa4 = plane_sum(c1_m * axis.y);
                    let sa5 = plane_sum(c1_m * axis.z);
                    let sf0 = plane_sum(c1b_m * f_tau.x);
                    let sf1 = plane_sum(c1b_m * f_tau.y);
                    let sf2 = plane_sum(c1b_m * f_tau.z);
                    let sf3 = plane_sum(c1b_m * axis.x);
                    let sf4 = plane_sum(c1b_m * axis.y);
                    let sf5 = plane_sum(c1b_m * axis.z);
                    let sg0 = plane_sum(c2_m * f_tau.x);
                    let sg1 = plane_sum(c2_m * f_tau.y);
                    let sg2 = plane_sum(c2_m * f_tau.z);
                    let sg3 = plane_sum(c2_m * axis.x);
                    let sg4 = plane_sum(c2_m * axis.y);
                    let sg5 = plane_sum(c2_m * axis.z);
                    let sfx = plane_sum(f_pt2.x * m);
                    let sfy = plane_sum(f_pt2.y * m);
                    let sfz = plane_sum(f_pt2.z * m);
                    let stx = plane_sum(t_pt2.x * m);
                    let sty = plane_sum(t_pt2.y * m);
                    let stz = plane_sum(t_pt2.z * m);
                    if lane == 0 {
                        let tb = target_b as usize;
                        let s6 = tb * 6;
                        r_add(mat, work, d.r_cacc + s6, base + d.w_cacc + s6, sa0, sh);
                        r_add(
                            mat,
                            work,
                            d.r_cacc + s6 + 1,
                            base + d.w_cacc + s6 + 1,
                            sa1,
                            sh,
                        );
                        r_add(
                            mat,
                            work,
                            d.r_cacc + s6 + 2,
                            base + d.w_cacc + s6 + 2,
                            sa2,
                            sh,
                        );
                        r_add(
                            mat,
                            work,
                            d.r_cacc + s6 + 3,
                            base + d.w_cacc + s6 + 3,
                            sa3,
                            sh,
                        );
                        r_add(
                            mat,
                            work,
                            d.r_cacc + s6 + 4,
                            base + d.w_cacc + s6 + 4,
                            sa4,
                            sh,
                        );
                        r_add(
                            mat,
                            work,
                            d.r_cacc + s6 + 5,
                            base + d.w_cacc + s6 + 5,
                            sa5,
                            sh,
                        );
                        r_add(mat, work, d.r_cfrc + s6, base + d.w_cfrc + s6, sf0, sh);
                        r_add(
                            mat,
                            work,
                            d.r_cfrc + s6 + 1,
                            base + d.w_cfrc + s6 + 1,
                            sf1,
                            sh,
                        );
                        r_add(
                            mat,
                            work,
                            d.r_cfrc + s6 + 2,
                            base + d.w_cfrc + s6 + 2,
                            sf2,
                            sh,
                        );
                        r_add(
                            mat,
                            work,
                            d.r_cfrc + s6 + 3,
                            base + d.w_cfrc + s6 + 3,
                            sf3,
                            sh,
                        );
                        r_add(
                            mat,
                            work,
                            d.r_cfrc + s6 + 4,
                            base + d.w_cfrc + s6 + 4,
                            sf4,
                            sh,
                        );
                        r_add(
                            mat,
                            work,
                            d.r_cfrc + s6 + 5,
                            base + d.w_cfrc + s6 + 5,
                            sf5,
                            sh,
                        );
                        r_add(
                            mat,
                            work,
                            d.r_bar_cfrc + s6,
                            base + d.w_bar_cfrc + s6,
                            sg0,
                            sh,
                        );
                        r_add(
                            mat,
                            work,
                            d.r_bar_cfrc + s6 + 1,
                            base + d.w_bar_cfrc + s6 + 1,
                            sg1,
                            sh,
                        );
                        r_add(
                            mat,
                            work,
                            d.r_bar_cfrc + s6 + 2,
                            base + d.w_bar_cfrc + s6 + 2,
                            sg2,
                            sh,
                        );
                        r_add(
                            mat,
                            work,
                            d.r_bar_cfrc + s6 + 3,
                            base + d.w_bar_cfrc + s6 + 3,
                            sg3,
                            sh,
                        );
                        r_add(
                            mat,
                            work,
                            d.r_bar_cfrc + s6 + 4,
                            base + d.w_bar_cfrc + s6 + 4,
                            sg4,
                            sh,
                        );
                        r_add(
                            mat,
                            work,
                            d.r_bar_cfrc + s6 + 5,
                            base + d.w_bar_cfrc + s6 + 5,
                            sg5,
                            sh,
                        );
                        let bx_at = base + d.w_bar_xpos + tb * 3;
                        let bt_at = base + d.w_bar_trq + tb * 3;
                        work[bx_at] = work[bx_at] + sfx;
                        work[bx_at + 1] = work[bx_at + 1] + sfy;
                        work[bx_at + 2] = work[bx_at + 2] + sfz;
                        work[bt_at] = work[bt_at] + stx;
                        work[bt_at + 1] = work[bt_at + 1] + sty;
                        work[bt_at + 2] = work[bt_at + 2] + stz;
                    }
                    if pend_b2 && b2_u32 == target_b {
                        pend_b2 = false;
                    }
                    mask_b2 = plane_sum(if pend_b2 { lane_bit } else { 0u32 });
                }

                // Ballot-by-body reduction for `b1 > 0` (0 iterations for ground contacts!).
                let mut pend_b1 = b1_u32 != 0u32;
                let mut mask_b1 = plane_sum(if pend_b1 { lane_bit } else { 0u32 });
                while mask_b1 != 0u32 {
                    let leader = mask_b1.trailing_zeros();
                    let target_b = plane_shuffle(b1_u32, leader);
                    let m = if pend_b1 && b1_u32 == target_b {
                        1.0f32
                    } else {
                        0.0f32
                    };
                    let c1_m = -c1 * m;
                    let c1b_m = -c1b * m;
                    let c2_m = -c2 * m;
                    let sa0 = plane_sum(c1_m * f_tau.x);
                    let sa1 = plane_sum(c1_m * f_tau.y);
                    let sa2 = plane_sum(c1_m * f_tau.z);
                    let sa3 = plane_sum(c1_m * axis.x);
                    let sa4 = plane_sum(c1_m * axis.y);
                    let sa5 = plane_sum(c1_m * axis.z);
                    let sf0 = plane_sum(c1b_m * f_tau.x);
                    let sf1 = plane_sum(c1b_m * f_tau.y);
                    let sf2 = plane_sum(c1b_m * f_tau.z);
                    let sf3 = plane_sum(c1b_m * axis.x);
                    let sf4 = plane_sum(c1b_m * axis.y);
                    let sf5 = plane_sum(c1b_m * axis.z);
                    let sg0 = plane_sum(c2_m * f_tau.x);
                    let sg1 = plane_sum(c2_m * f_tau.y);
                    let sg2 = plane_sum(c2_m * f_tau.z);
                    let sg3 = plane_sum(c2_m * axis.x);
                    let sg4 = plane_sum(c2_m * axis.y);
                    let sg5 = plane_sum(c2_m * axis.z);
                    let sfx = plane_sum(f_pt1.x * m);
                    let sfy = plane_sum(f_pt1.y * m);
                    let sfz = plane_sum(f_pt1.z * m);
                    let stx = plane_sum(t_pt1.x * m);
                    let sty = plane_sum(t_pt1.y * m);
                    let stz = plane_sum(t_pt1.z * m);
                    if lane == 0 {
                        let tb = target_b as usize;
                        let s6 = tb * 6;
                        r_add(mat, work, d.r_cacc + s6, base + d.w_cacc + s6, sa0, sh);
                        r_add(
                            mat,
                            work,
                            d.r_cacc + s6 + 1,
                            base + d.w_cacc + s6 + 1,
                            sa1,
                            sh,
                        );
                        r_add(
                            mat,
                            work,
                            d.r_cacc + s6 + 2,
                            base + d.w_cacc + s6 + 2,
                            sa2,
                            sh,
                        );
                        r_add(
                            mat,
                            work,
                            d.r_cacc + s6 + 3,
                            base + d.w_cacc + s6 + 3,
                            sa3,
                            sh,
                        );
                        r_add(
                            mat,
                            work,
                            d.r_cacc + s6 + 4,
                            base + d.w_cacc + s6 + 4,
                            sa4,
                            sh,
                        );
                        r_add(
                            mat,
                            work,
                            d.r_cacc + s6 + 5,
                            base + d.w_cacc + s6 + 5,
                            sa5,
                            sh,
                        );
                        r_add(mat, work, d.r_cfrc + s6, base + d.w_cfrc + s6, sf0, sh);
                        r_add(
                            mat,
                            work,
                            d.r_cfrc + s6 + 1,
                            base + d.w_cfrc + s6 + 1,
                            sf1,
                            sh,
                        );
                        r_add(
                            mat,
                            work,
                            d.r_cfrc + s6 + 2,
                            base + d.w_cfrc + s6 + 2,
                            sf2,
                            sh,
                        );
                        r_add(
                            mat,
                            work,
                            d.r_cfrc + s6 + 3,
                            base + d.w_cfrc + s6 + 3,
                            sf3,
                            sh,
                        );
                        r_add(
                            mat,
                            work,
                            d.r_cfrc + s6 + 4,
                            base + d.w_cfrc + s6 + 4,
                            sf4,
                            sh,
                        );
                        r_add(
                            mat,
                            work,
                            d.r_cfrc + s6 + 5,
                            base + d.w_cfrc + s6 + 5,
                            sf5,
                            sh,
                        );
                        r_add(
                            mat,
                            work,
                            d.r_bar_cfrc + s6,
                            base + d.w_bar_cfrc + s6,
                            sg0,
                            sh,
                        );
                        r_add(
                            mat,
                            work,
                            d.r_bar_cfrc + s6 + 1,
                            base + d.w_bar_cfrc + s6 + 1,
                            sg1,
                            sh,
                        );
                        r_add(
                            mat,
                            work,
                            d.r_bar_cfrc + s6 + 2,
                            base + d.w_bar_cfrc + s6 + 2,
                            sg2,
                            sh,
                        );
                        r_add(
                            mat,
                            work,
                            d.r_bar_cfrc + s6 + 3,
                            base + d.w_bar_cfrc + s6 + 3,
                            sg3,
                            sh,
                        );
                        r_add(
                            mat,
                            work,
                            d.r_bar_cfrc + s6 + 4,
                            base + d.w_bar_cfrc + s6 + 4,
                            sg4,
                            sh,
                        );
                        r_add(
                            mat,
                            work,
                            d.r_bar_cfrc + s6 + 5,
                            base + d.w_bar_cfrc + s6 + 5,
                            sg5,
                            sh,
                        );
                        let bx_at = base + d.w_bar_xpos + tb * 3;
                        let bt_at = base + d.w_bar_trq + tb * 3;
                        work[bx_at] = work[bx_at] + sfx;
                        work[bx_at + 1] = work[bx_at + 1] + sfy;
                        work[bx_at + 2] = work[bx_at + 2] + sfz;
                        work[bt_at] = work[bt_at] + stx;
                        work[bt_at + 1] = work[bt_at + 1] + sty;
                        work[bt_at + 2] = work[bt_at + 2] + stz;
                    }
                    if pend_b1 && b1_u32 == target_b {
                        pend_b1 = false;
                    }
                    mask_b1 = plane_sum(if pend_b1 { lane_bit } else { 0u32 });
                }

                base_r += 32;
            }
        }
        if d.has_tendon && !act_disabled {
            let mut xa = 0usize;
            while xa < d.n_extra_act {
                let trntype = model_u[d.u_xact_meta + xa * 6 + 1];
                let target = model_u[d.u_xact_meta + xa * 6 + 2];
                if trntype == 3u32 && target != NONE_U32 {
                    let ti = target as usize;
                    let tkind = model_u[d.u_tendon_meta + ti * 4];
                    if tkind != 0u32 {
                        any_contact_row = true;
                        if lane == 0 {
                            let act_id = model_u[d.u_xact_meta + xa * 6] as usize;
                            let gtype = model_u[d.u_xact_meta + xa * 6 + 3];
                            let btype = model_u[d.u_xact_meta + xa * 6 + 4];
                            let aflags = model_u[d.u_xact_meta + xa * 6 + 5];
                            let p_at = d.f_xact_prm + xa * 25;
                            let gear = model_f[p_at];
                            let mut u = tape_buf[t_ctrl + act_id];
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
                            let tv =
                                eval_tendon_gpu(model_u, model_f, mat, mat_base, work, base, ti, d);
                            let length = gear * tv.x;
                            let velocity = gear * tv.y;
                            let mut gain = 0.0f32;
                            gain = model_f[gp_at] * kp_scale;
                            if gtype == 1u32 {
                                gain = model_f[gp_at]
                                    + model_f[gp_at + 1] * length
                                    + model_f[gp_at + 2] * velocity;
                            } else if gtype == 2u32 {
                                gain = eval_muscle_gain_gpu(
                                    model_f, gp_at, lr0, lr1, length, velocity,
                                );
                            }
                            let mut bias = 0.0f32;
                            if btype == 1u32 {
                                bias = model_f[bp_at]
                                    + (model_f[bp_at + 1] * kp_scale) * length
                                    + (model_f[bp_at + 2] * kv_scale) * velocity;
                            } else if btype == 2u32 {
                                bias = eval_muscle_bias_gpu(model_f, bp_at, lr0, lr1, length);
                            }
                            let mut force = gain * u + bias;
                            if (aflags & 2u32) != 0u32 {
                                force = min(
                                    max(force, model_f[p_at + 3] * motor_strength),
                                    model_f[p_at + 4] * motor_strength,
                                );
                            }
                            let tau = gear * force;
                            let adr = model_u[d.u_tendon_meta + ti * 4 + 1] as usize;
                            let num = model_u[d.u_tendon_meta + ti * 4 + 2] as usize;
                            let mut si = 0usize;
                            while si + 1 < num {
                                let b0 = model_u[d.u_tendon_item_id + adr + si] as usize;
                                let b1 = model_u[d.u_tendon_item_id + adr + si + 1] as usize;
                                let xb0 = Vec3::load_mut(work, base + d.w_xpos + b0 * 3);
                                let xb1 = Vec3::load_mut(work, base + d.w_xpos + b1 * 3);
                                let q0 = Quat::load_mut(work, base + d.w_xquat + b0 * 4);
                                let q1 = Quat::load_mut(work, base + d.w_xquat + b1 * 4);
                                let p0 = xb0.add(q0.rotate(Vec3::load(
                                    model_f,
                                    d.f_tendon_item_f + (adr + si) * 3,
                                )));
                                let p1 = xb1.add(q1.rotate(Vec3::load(
                                    model_f,
                                    d.f_tendon_item_f + (adr + si + 1) * 3,
                                )));
                                let diff = p1.sub(p0);
                                let seg_len = diff.dot(diff).sqrt();
                                if seg_len > 1e-10f32 {
                                    let dir = diff.div(seg_len);
                                    let w0 = Vec3::load_mut(work, base + d.w_v_u2 + b0 * 6);
                                    let v0 = Vec3::load_mut(work, base + d.w_v_u2 + b0 * 6 + 3);
                                    let w1 = Vec3::load_mut(work, base + d.w_v_u2 + b1 * 6);
                                    let v1 = Vec3::load_mut(work, base + d.w_v_u2 + b1 * 6 + 3);
                                    let vp0 = v0.add(w0.cross(p0));
                                    let vp1 = v1.add(w1.cross(p1));
                                    let dv = vp1.sub(vp0);
                                    let bar_diff =
                                        dv.sub(dir.scale(dir.dot(dv))).scale(tau / seg_len);
                                    if b1 > 0 {
                                        let tau1 = p1.cross(dir);
                                        let g1 = base + d.w_bar_cfrc + b1 * 6;
                                        work[g1] = work[g1] + tau * tau1.x;
                                        work[g1 + 1] = work[g1 + 1] + tau * tau1.y;
                                        work[g1 + 2] = work[g1 + 2] + tau * tau1.z;
                                        work[g1 + 3] = work[g1 + 3] + tau * dir.x;
                                        work[g1 + 4] = work[g1 + 4] + tau * dir.y;
                                        work[g1 + 5] = work[g1 + 5] + tau * dir.z;
                                        let f_p1 = bar_diff.add(dir.cross(w1).scale(tau));
                                        let ox = Vec3::load_mut(work, base + d.w_bar_xpos + b1 * 3);
                                        let ot = Vec3::load_mut(work, base + d.w_bar_trq + b1 * 3);
                                        ox.add(f_p1).store(work, base + d.w_bar_xpos + b1 * 3);
                                        ot.add(p1.sub(xb1).cross(f_p1))
                                            .store(work, base + d.w_bar_trq + b1 * 3);
                                    }
                                    if b0 > 0 {
                                        let tau0 = p0.cross(dir);
                                        let g0 = base + d.w_bar_cfrc + b0 * 6;
                                        work[g0] = work[g0] - tau * tau0.x;
                                        work[g0 + 1] = work[g0 + 1] - tau * tau0.y;
                                        work[g0 + 2] = work[g0 + 2] - tau * tau0.z;
                                        work[g0 + 3] = work[g0 + 3] - tau * dir.x;
                                        work[g0 + 4] = work[g0 + 4] - tau * dir.y;
                                        work[g0 + 5] = work[g0 + 5] - tau * dir.z;
                                        let f_p0 = dir.cross(w0).scale(-tau).sub(bar_diff);
                                        let ox = Vec3::load_mut(work, base + d.w_bar_xpos + b0 * 3);
                                        let ot = Vec3::load_mut(work, base + d.w_bar_trq + b0 * 3);
                                        ox.add(f_p0).store(work, base + d.w_bar_xpos + b0 * 3);
                                        ot.add(p0.sub(xb0).cross(f_p0))
                                            .store(work, base + d.w_bar_trq + b0 * 3);
                                    }
                                }
                                si += 1;
                            }
                        }
                    }
                }
                xa += 1;
            }
        }
        sync_cube();

        // Sweep accumulated contact wrenches leaves-to-root ONCE (depth-parallel, on-chip Shared when `sh`) -> bar_cdof.
        if any_contact_row {
            if d.max_depth > 1 {
                let mut step = 0usize;
                while step < d.max_depth - 1 {
                    let parent_lv = d.max_depth - 1 - step;
                    let ls = model_u[d.u_level_ptr + parent_lv] as usize;
                    let le = model_u[d.u_level_ptr + parent_lv + 1] as usize;
                    let total = (le - ls) * 6;
                    let mut idx = lane;
                    while idx < total {
                        let p = model_u[d.u_level_bodies + ls + (idx / 6)] as usize;
                        let m = idx % 6;
                        let cs = model_u[d.u_child_ptr + p] as usize;
                        let ce = model_u[d.u_child_ptr + p + 1] as usize;
                        if cs < ce {
                            let mut s1 = r_get(
                                mat,
                                work,
                                d.r_cacc + p * 6 + m,
                                base + d.w_cacc + p * 6 + m,
                                sh,
                            );
                            let mut s2 = r_get(
                                mat,
                                work,
                                d.r_cfrc + p * 6 + m,
                                base + d.w_cfrc + p * 6 + m,
                                sh,
                            );
                            let mut s3 = r_get(
                                mat,
                                work,
                                d.r_bar_cfrc + p * 6 + m,
                                base + d.w_bar_cfrc + p * 6 + m,
                                sh,
                            );
                            let mut ci = cs;
                            while ci < ce {
                                let child = model_u[d.u_child_ids + ci] as usize;
                                s1 += r_get(
                                    mat,
                                    work,
                                    d.r_cacc + child * 6 + m,
                                    base + d.w_cacc + child * 6 + m,
                                    sh,
                                );
                                s2 += r_get(
                                    mat,
                                    work,
                                    d.r_cfrc + child * 6 + m,
                                    base + d.w_cfrc + child * 6 + m,
                                    sh,
                                );
                                s3 += r_get(
                                    mat,
                                    work,
                                    d.r_bar_cfrc + child * 6 + m,
                                    base + d.w_bar_cfrc + child * 6 + m,
                                    sh,
                                );
                                ci += 1;
                            }
                            r_set(
                                mat,
                                work,
                                d.r_cacc + p * 6 + m,
                                base + d.w_cacc + p * 6 + m,
                                s1,
                                sh,
                            );
                            r_set(
                                mat,
                                work,
                                d.r_cfrc + p * 6 + m,
                                base + d.w_cfrc + p * 6 + m,
                                s2,
                                sh,
                            );
                            r_set(
                                mat,
                                work,
                                d.r_bar_cfrc + p * 6 + m,
                                base + d.w_bar_cfrc + p * 6 + m,
                                s3,
                                sh,
                            );
                        }
                        idx += 32;
                    }
                    sync_cube();
                    step += 1;
                }
            }
            let mut dof = lane;
            while dof < d.nv {
                let body = model_u[d.u_dof_body + dof] as usize;
                let qa_c = work[base + d.w_qacc_con + dof];
                let qv = tape_buf[t_qvel + dof];
                let l1 = work[base + d.w_lam1 + dof];
                let bc = base + d.w_bar_cdof + dof * 6;
                let b6 = body * 6;
                let mut m = 0usize;
                while m < 6 {
                    let va = r_get(mat, work, d.r_cacc + b6 + m, base + d.w_cacc + b6 + m, sh);
                    let vf = r_get(mat, work, d.r_cfrc + b6 + m, base + d.w_cfrc + b6 + m, sh);
                    let vg = r_get(
                        mat,
                        work,
                        d.r_bar_cfrc + b6 + m,
                        base + d.w_bar_cfrc + b6 + m,
                        sh,
                    );
                    work[bc + m] = work[bc + m] + qa_c * va + qv * vf + l1 * vg;
                    m += 1;
                }
                dof += 32;
            }
            sync_cube();
        }
    }

    // 7. 32-lane parallel conversion `bar_cdof` -> `(bar_xpos[b], bar_trq[b])`.
    let mut b = 1usize + lane;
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
            let bar_anchor = w_d.cross(bv);
            bx = bx.add(bar_anchor);
            if d.has_jpos {
                let qb = Quat::load_mut(work, base + d.w_xquat + b * 4);
                let r_anchor = qb.rotate(Vec3::load(model_f, d.f_jpos + b * 3));
                let anchor = xb.add(r_anchor);
                let bar_wd = bw.add(bv.cross(anchor));
                bt = bt.add(r_anchor.cross(bar_anchor)).add(w_d.cross(bar_wd));
            } else {
                let bar_wd = bw.add(bv.cross(xb));
                bt = bt.add(w_d.cross(bar_wd));
            }
        } else if d.has_ball && jt == JTYPE_BALL {
            let mut k = 0usize;
            while k < 3 {
                let dof = da + k;
                let w_d = Vec3::load_mut(work, base + d.w_cdof + dof * 6);
                let bw = Vec3::load_mut(work, base + d.w_bar_cdof + dof * 6);
                let bv = Vec3::load_mut(work, base + d.w_bar_cdof + dof * 6 + 3);
                let bar_anchor = w_d.cross(bv);
                bx = bx.add(bar_anchor);
                if d.has_jpos {
                    let qb = Quat::load_mut(work, base + d.w_xquat + b * 4);
                    let r_anchor = qb.rotate(Vec3::load(model_f, d.f_jpos + b * 3));
                    let anchor = xb.add(r_anchor);
                    let bar_wd = bw.add(bv.cross(anchor));
                    bt = bt.add(r_anchor.cross(bar_anchor)).add(w_d.cross(bar_wd));
                } else {
                    let bar_wd = bw.add(bv.cross(xb));
                    bt = bt.add(w_d.cross(bar_wd));
                }
                k += 1;
            }
        } else {
            let v_d = Vec3::load_mut(work, base + d.w_cdof + da * 6 + 3);
            let bv = Vec3::load_mut(work, base + d.w_bar_cdof + da * 6 + 3);
            bt = bt.add(v_d.cross(bv));
        }
        bx.store(work, base + d.w_bar_xpos + b * 3);
        bt.store(work, base + d.w_bar_trq + b * 3);
        b += 32;
    }
    sync_cube();

    // 8a. 32-lane level-parallel leaves-to-root propagation of `(bar_xpos, bar_trq)` (lock-free).
    if d.max_depth > 1 {
        let mut step = 0usize;
        while step < d.max_depth - 1 {
            let parent_lv = d.max_depth - 1 - step;
            let ls = model_u[d.u_level_ptr + parent_lv] as usize;
            let le = model_u[d.u_level_ptr + parent_lv + 1] as usize;
            let mut idx = ls + lane;
            while idx < le {
                let p = model_u[d.u_level_bodies + idx] as usize;
                let cs = model_u[d.u_child_ptr + p] as usize;
                let ce = model_u[d.u_child_ptr + p + 1] as usize;
                if cs < ce {
                    let xp = Vec3::load_mut(work, base + d.w_xpos + p * 3);
                    let mut px = Vec3::load_mut(work, base + d.w_bar_xpos + p * 3);
                    let mut pt = Vec3::load_mut(work, base + d.w_bar_trq + p * 3);
                    let mut ci = cs;
                    while ci < ce {
                        let child = model_u[d.u_child_ids + ci] as usize;
                        let jt_c = model_u[d.u_jtype + child];
                        if jt_c != JTYPE_FREE {
                            let xb = Vec3::load_mut(work, base + d.w_xpos + child * 3);
                            let bx = Vec3::load_mut(work, base + d.w_bar_xpos + child * 3);
                            let bt = Vec3::load_mut(work, base + d.w_bar_trq + child * 3);
                            px = px.add(bx);
                            pt = pt.add(bt).add(xb.sub(xp).cross(bx));
                        }
                        ci += 1;
                    }
                    px.store(work, base + d.w_bar_xpos + p * 3);
                    pt.store(work, base + d.w_bar_trq + p * 3);
                }
                idx += 32;
            }
            sync_cube();
            step += 1;
        }
    }

    // 8b. 32-lane parallel projection of finalized `(bar_xpos[b], bar_trq[b])` -> `bar_qpos_in`.
    let mut body = 1usize + lane;
    while body < d.nb {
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
        } else if jt == JTYPE_HINGE {
            let axis = Vec3::load_mut(work, base + d.w_cdof + da * 6);
            let mut bt_eff = bt;
            if d.has_jpos {
                let qb = Quat::load_mut(work, base + d.w_xquat + body * 4);
                let r_anchor = qb.rotate(Vec3::load(model_f, d.f_jpos + body * 3));
                bt_eff = bt.sub(r_anchor.cross(bx));
            }
            bar_qpos_in[q_off + qa] = bar_qpos_in[q_off + qa] + (axis.dot(bt_eff));
        } else if d.has_ball && jt == JTYPE_BALL {
            let qp = Quat::load_mut(work, base + d.w_xquat + p * 4);
            let bquat = Quat::load(model_f, d.f_quat + body * 4);
            let q_pref = qp.mul(bquat);
            let mut bt_eff = bt;
            if d.has_jpos {
                let qb = Quat::load_mut(work, base + d.w_xquat + body * 4);
                let r_anchor = qb.rotate(Vec3::load(model_f, d.f_jpos + body * 3));
                bt_eff = bt.sub(r_anchor.cross(bx));
            }
            let bt_loc = q_pref.conjugate().rotate(bt_eff);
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
        body += 32;
    }
    sync_cube();
}

/// Stage 1 reverse-mode VJP kernel (reverse Euler + kinematics/CRBA + narrowphase/Jacobians).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn k_forest_vjp_pre(
    model_u: &[u32],
    model_f: &[f32],
    tape_buf: &[f32],
    friction: &[f32],
    com: &[f32],
    dr_params: &[f32],
    bar_qpos_out: &[f32],
    bar_qvel_out: &[f32],
    work: &mut [f32],
    mat_fb: &mut [f32],
    bar_qpos_in: &mut [f32],
    bar_qvel_in: &mut [f32],
    bar_ctrl_acc: &mut [f32],
    nw: u32,
    substep: u32,
    #[comptime] init_grads: bool,
    #[comptime] d: ForestDims,
) {
    let w = CUBE_POS_X as usize;
    let lane = UNIT_POS_X as usize;
    if w >= (nw as usize) {
        terminate!();
    }
    if init_grads {
        let q_off = w * d.nq;
        let v_off = w * d.nv;
        let u_off = w * d.nu;
        let mut i = lane;
        while i < d.nq {
            bar_qpos_in[q_off + i] = bar_qpos_out[q_off + i];
            i += 32;
        }
        let mut i = lane;
        while i < d.nv {
            bar_qvel_in[v_off + i] = bar_qvel_out[v_off + i];
            i += 32;
        }
        let mut i = lane;
        while i < d.nu {
            bar_ctrl_acc[u_off + i] = 0.0f32;
            i += 32;
        }
        sync_cube();
    }

    let mut shared_mem = Shared::<[f32]>::new_slice(d.sh_len_vjp_pre);
    let shared = shared_mem.as_mut_slice();
    if d.use_shared {
        run_forest_substep_vjp_pre(
            model_u,
            model_f,
            tape_buf,
            friction,
            com,
            dr_params,
            work,
            shared,
            0usize,
            bar_qpos_in,
            bar_qvel_in,
            w,
            lane,
            substep,
            d,
        );
    } else {
        run_forest_substep_vjp_pre(
            model_u,
            model_f,
            tape_buf,
            friction,
            com,
            dr_params,
            work,
            mat_fb,
            w * d.mat_stride,
            bar_qpos_in,
            bar_qvel_in,
            w,
            lane,
            substep,
            d,
        );
    }
}

/// Stage 2a reverse-mode VJP kernel (Stage 2 `M_eff * lam2` and Stage 1 `H * lam1` solves).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn k_forest_vjp_solve(
    model_u: &[u32],
    model_f: &[f32],
    tape_buf: &[f32],
    dr_params: &[f32],
    work: &mut [f32],
    mat_fb: &mut [f32],
    bar_qvel_in: &mut [f32],
    nw: u32,
    substep: u32,
    #[comptime] d: ForestDims,
) {
    let w = CUBE_POS_X as usize;
    let lane = UNIT_POS_X as usize;
    if w >= (nw as usize) {
        terminate!();
    }
    let mut shared_mem = Shared::<[f32]>::new_slice(d.sh_len_vjp_post);
    let shared = shared_mem.as_mut_slice();
    if d.use_shared {
        run_forest_substep_vjp_solve(
            model_u,
            model_f,
            tape_buf,
            dr_params,
            work,
            shared,
            0usize,
            bar_qvel_in,
            w,
            lane,
            substep,
            d,
        );
    } else {
        run_forest_substep_vjp_solve(
            model_u,
            model_f,
            tape_buf,
            dr_params,
            work,
            mat_fb,
            w * d.mat_stride,
            bar_qvel_in,
            w,
            lane,
            substep,
            d,
        );
    }
}

/// Stage 2b reverse-mode VJP kernel (dual RNEA adjoints + actuator/contact/limit/leaves-to-root).
/// Allocates only `sh_len_vjp_rnea` (`140 B` for G1) for maximum Apple GPU occupancy.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn k_forest_vjp_rnea(
    model_u: &[u32],
    model_f: &[f32],
    tape_buf: &[f32],
    friction: &[f32],
    dr_params: &[f32],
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
    let mut shared_mem = Shared::<[f32]>::new_slice(d.sh_len_vjp_rnea);
    let shared = shared_mem.as_mut_slice();
    if d.use_shared {
        let v_sh_off = if d.has_tendon { d.m_v_cur } else { 0usize };
        run_forest_substep_vjp_rnea(
            model_u,
            model_f,
            tape_buf,
            friction,
            dr_params,
            work,
            shared,
            0usize,
            v_sh_off,
            bar_qpos_in,
            bar_qvel_in,
            bar_ctrl_acc,
            w,
            lane,
            substep,
            d,
        );
    } else {
        let mat_base = w * d.mat_stride;
        run_forest_substep_vjp_rnea(
            model_u,
            model_f,
            tape_buf,
            friction,
            dr_params,
            work,
            mat_fb,
            mat_base,
            mat_base + d.m_v_cur,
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
pub(crate) fn launch_step(
    client: &Client,
    packed: &PackedForestModel,
    qpos_in: &Handle,
    qvel_in: &Handle,
    warm_in: &Handle,
    ctrl: &Handle,
    friction: &Handle,
    com: &Handle,
    dr_params: &Handle,
    work: &Handle,
    mat_fb: &Handle,
    qpos_out: &Handle,
    qvel_out: &Handle,
    warm_out: &Handle,
    tape_buf: &Handle,
    contact_forces: &Handle,
    nw: usize,
    record: bool,
    compute_contact_forces: bool,
) -> Result<()> {
    let d = packed.dims;
    let (grid, dim) = grid_warp(nw)?;
    let nw_u32 = u32::try_from(nw).map_err(|_| Error::Invalid("world batch exceeds u32".into()))?;
    let tape_len = if record {
        nw * d.substeps * d.tape_stride
    } else {
        1
    };
    let cf_len = if compute_contact_forces { nw * d.nb } else { 1 };
    let mat_len = if d.use_shared { 1 } else { nw * d.mat_stride };
    for sub in 0..d.substeps {
        let sub_u32 = sub as u32;
        let q_src = if sub == 0 { qpos_in } else { qpos_out };
        let v_src = if sub == 0 { qvel_in } else { qvel_out };
        // SAFETY: Caller allocates all device handles to match `nw` and `packed.dims`.
        unsafe {
            k_forest_step_pre::launch_unchecked(
                client,
                grid.clone(),
                dim,
                buffer_u32(packed.model_u32.clone(), d.model_u32_len),
                buffer_f32(packed.model_f32.clone(), d.model_f32_len),
                buffer_f32(q_src.clone(), nw * d.nq),
                buffer_f32(v_src.clone(), nw * d.nv),
                buffer_f32(ctrl.clone(), (nw * d.nu).max(1)),
                buffer_f32(friction.clone(), nw),
                buffer_f32(com.clone(), nw * 3),
                buffer_f32(dr_params.clone(), nw * 6),
                buffer_f32(work.clone(), nw * d.work_fwd_stride),
                buffer_f32(mat_fb.clone(), mat_len),
                buffer_f32(tape_buf.clone(), tape_len),
                nw_u32,
                sub_u32,
                record,
                d,
            );
        }
        // SAFETY: Caller allocates all device handles to match `nw` and `packed.dims`.
        unsafe {
            k_forest_step_newton::launch_unchecked(
                client,
                grid.clone(),
                dim,
                buffer_u32(packed.model_u32.clone(), d.model_u32_len),
                buffer_f32(packed.model_f32.clone(), d.model_f32_len),
                buffer_f32(v_src.clone(), nw * d.nv),
                buffer_f32(warm_in.clone(), nw * d.nv),
                buffer_f32(dr_params.clone(), nw * 6),
                buffer_f32(work.clone(), nw * d.work_fwd_stride),
                buffer_f32(mat_fb.clone(), mat_len),
                buffer_f32(warm_out.clone(), nw * d.nv),
                nw_u32,
                sub > 0,
                d,
            );
        }
        // SAFETY: Caller allocates all device handles to match `nw` and `packed.dims`.
        unsafe {
            k_forest_step_integrate::launch_unchecked(
                client,
                grid.clone(),
                dim,
                buffer_u32(packed.model_u32.clone(), d.model_u32_len),
                buffer_f32(packed.model_f32.clone(), d.model_f32_len),
                buffer_f32(qpos_in.clone(), nw * d.nq),
                buffer_f32(qvel_in.clone(), nw * d.nv),
                buffer_f32(warm_out.clone(), nw * d.nv),
                buffer_f32(dr_params.clone(), nw * 6),
                buffer_f32(work.clone(), nw * d.work_fwd_stride),
                buffer_f32(mat_fb.clone(), mat_len),
                buffer_f32(qpos_out.clone(), nw * d.nq),
                buffer_f32(qvel_out.clone(), nw * d.nv),
                buffer_f32(tape_buf.clone(), tape_len),
                buffer_f32(contact_forces.clone(), cf_len),
                nw_u32,
                sub_u32,
                sub > 0,
                record,
                compute_contact_forces,
                d,
            );
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn launch_vjp(
    client: &Client,
    packed: &PackedForestModel,
    tape_buf: &Handle,
    friction: &Handle,
    com: &Handle,
    dr_params: &Handle,
    bar_qpos_out: &Handle,
    bar_qvel_out: &Handle,
    work: &Handle,
    mat_fb: &Handle,
    bar_qpos_in: &Handle,
    bar_qvel_in: &Handle,
    bar_ctrl_acc: &Handle,
    nw: usize,
) -> Result<()> {
    let d = packed.dims;
    let (grid, dim) = grid_warp(nw)?;
    let nw_u32 = u32::try_from(nw).map_err(|_| Error::Invalid("world batch exceeds u32".into()))?;
    let mat_len = if d.use_shared { 1 } else { nw * d.mat_stride };
    for step_rev in 0..d.substeps {
        let substep = (d.substeps - 1 - step_rev) as u32;
        // SAFETY: Caller allocates all device handles to match `nw` and `packed.dims`.
        unsafe {
            k_forest_vjp_pre::launch_unchecked(
                client,
                grid.clone(),
                dim,
                buffer_u32(packed.model_u32.clone(), d.model_u32_len),
                buffer_f32(packed.model_f32.clone(), d.model_f32_len),
                buffer_f32(tape_buf.clone(), nw * d.substeps * d.tape_stride),
                buffer_f32(friction.clone(), nw),
                buffer_f32(com.clone(), nw * 3),
                buffer_f32(dr_params.clone(), nw * 6),
                buffer_f32(bar_qpos_out.clone(), nw * d.nq),
                buffer_f32(bar_qvel_out.clone(), nw * d.nv),
                buffer_f32(work.clone(), nw * d.work_vjp_stride),
                buffer_f32(mat_fb.clone(), mat_len),
                buffer_f32(bar_qpos_in.clone(), nw * d.nq),
                buffer_f32(bar_qvel_in.clone(), nw * d.nv),
                buffer_f32(bar_ctrl_acc.clone(), (nw * d.nu).max(1)),
                nw_u32,
                substep,
                step_rev == 0,
                d,
            );
        }
        // SAFETY: Caller allocates all device handles to match `nw` and `packed.dims`.
        unsafe {
            k_forest_vjp_solve::launch_unchecked(
                client,
                grid.clone(),
                dim,
                buffer_u32(packed.model_u32.clone(), d.model_u32_len),
                buffer_f32(packed.model_f32.clone(), d.model_f32_len),
                buffer_f32(tape_buf.clone(), nw * d.substeps * d.tape_stride),
                buffer_f32(dr_params.clone(), nw * 6),
                buffer_f32(work.clone(), nw * d.work_vjp_stride),
                buffer_f32(mat_fb.clone(), mat_len),
                buffer_f32(bar_qvel_in.clone(), nw * d.nv),
                nw_u32,
                substep,
                d,
            );
        }
        // SAFETY: Caller allocates all device handles to match `nw` and `packed.dims`.
        unsafe {
            k_forest_vjp_rnea::launch_unchecked(
                client,
                grid.clone(),
                dim,
                buffer_u32(packed.model_u32.clone(), d.model_u32_len),
                buffer_f32(packed.model_f32.clone(), d.model_f32_len),
                buffer_f32(tape_buf.clone(), nw * d.substeps * d.tape_stride),
                buffer_f32(friction.clone(), nw),
                buffer_f32(dr_params.clone(), nw * 6),
                buffer_f32(work.clone(), nw * d.work_vjp_stride),
                buffer_f32(mat_fb.clone(), mat_len),
                buffer_f32(bar_qpos_in.clone(), nw * d.nq),
                buffer_f32(bar_qvel_in.clone(), nw * d.nv),
                buffer_f32(bar_ctrl_acc.clone(), (nw * d.nu).max(1)),
                nw_u32,
                substep,
                d,
            );
        }
    }
    Ok(())
}
