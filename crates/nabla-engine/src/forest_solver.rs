//! Generic `#[comptime]`-specialized CubeCL Metal physics forward & analytical
//! reverse-mode adjoint kernels for arbitrary [`EngineModel`] / [`Layout`] robots.
//!
//! Launches 1 GPU thread per world (`CubeDim::new_1d(64)`), reading packed model
//! tables from device memory and writing per-world scratch into a device work
//! buffer. Supports single-tree and multi-tree forests with free, hinge, and
//! slide joints, Plane/Sphere/Capsule/Box/Cylinder explicit pairs, pyramidal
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
use nabla_layout::Layout;
use nabla_model::{EngineModel, GeomType, JointType};
use nabla_sim::compute_body_invweight0;

use crate::kinematics_dsl::math::{Quat, Vec3};
use crate::{Error, Result};

/// Geom type numeric tags stored in `model_u32`.
const GEOM_PLANE: u32 = 0;
const GEOM_SPHERE: u32 = 1;
const GEOM_CAPSULE: u32 = 2;
const GEOM_BOX: u32 = 3;
const GEOM_CYLINDER: u32 = 4;

/// Joint type numeric tags stored in `model_u32`.
const JTYPE_FREE: u32 = 0;
const JTYPE_HINGE: u32 = 1;
#[allow(dead_code)]
const JTYPE_SLIDE: u32 = 2;

/// Sentinel for "no parent" / "no actuator" in `u32` tables.
const NONE_U32: u32 = 0xffff_ffff;

/// Compile-time layout and buffer offsets shared by forward and adjoint kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ForestDims {
    pub nb: usize,
    pub nq: usize,
    pub nv: usize,
    pub nu: usize,
    pub ngeom: usize,
    pub npair: usize,
    pub max_con: usize,
    pub max_rows: usize,
    pub torso: usize,
    pub integrator: u32,
    pub iterations: usize,
    pub ls_iterations: usize,
    pub disableflags: u32,
    pub substeps: usize,
    pub tape_stride: usize,
    pub work_stride: usize,
    pub model_u32_len: usize,
    pub model_f32_len: usize,

    // Offsets into `model_u32`.
    pub u_parent: usize,
    pub u_jtype: usize,
    pub u_qadr: usize,
    pub u_dadr: usize,
    pub u_dof_body: usize,
    pub u_dof_parent: usize,
    pub u_jnt_limited: usize,
    pub u_act_idx: usize,
    pub u_act_qadr: usize,
    pub u_act_flags: usize,
    pub u_geom_body: usize,
    pub u_geom_kind: usize,
    pub u_pair_g1: usize,
    pub u_pair_g2: usize,
    pub u_pair_dim: usize,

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
    pub f_pair_fric: usize,
    pub f_pair_solref: usize,
    pub f_pair_solimp: usize,
    pub f_pair_margin: usize,
    pub f_pair_gap: usize,
    pub f_opts: usize, // [gx, gy, gz, dt, impratio]

    // Offsets into per-world scratch `work: &mut [f32]`.
    pub w_xpos: usize,     // nb * 3
    pub w_xquat: usize,    // nb * 4
    pub w_xipos: usize,    // nb * 3
    pub w_ximat: usize,    // nb * 9
    pub w_cvel: usize,     // nb * 6
    pub w_cdof: usize,     // nv * 6
    pub w_cdof_dot: usize, // nv * 6
    pub w_cinert: usize,   // nb * 36
    pub w_crb: usize,      // nb * 36
    pub w_cacc: usize,     // nb * 6
    pub w_cfrc: usize,     // nb * 6
    pub w_mass: usize,     // nv * nv
    pub w_chol: usize,     // nv * nv
    pub w_hess: usize,     // nv * nv
    pub w_hchol: usize,    // nv * nv
    pub w_bias: usize,     // nv
    pub w_rhs: usize,      // nv
    pub w_qacc_sm: usize,  // nv
    pub w_qacc: usize,     // nv
    pub w_grad: usize,     // nv
    pub w_dir: usize,      // nv
    pub w_gpos: usize,     // ngeom * 3
    pub w_gmat: usize,     // ngeom * 9
    pub w_con_pos: usize,  // max_con * 3
    pub w_con_norm: usize, // max_con * 3
    pub w_con_t1: usize,   // max_con * 3
    pub w_con_t2: usize,   // max_con * 3
    pub w_con_dist: usize, // max_con
    pub w_con_meta: usize, // max_con * 4 (pair_idx, b1, b2, pt_body2_xyz_stored_separately)
    pub w_row_j: usize,    // max_rows * nv
    pub w_row_aref: usize, // max_rows
    pub w_row_d: usize,    // max_rows
    pub w_row_meta: usize, // max_rows * 6 (con_idx_or_neg, sign_mu, k, b, imp, pos_pen)
    pub w_row_aux: usize,  // max_rows * 2 (ja_base, jd_dir)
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
        let max_con = (npair * 4).clamp(16, 160);
        let max_rows = max_con * 4 + nv;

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
        for (a, act) in model.actuators.iter().enumerate() {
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
            _ => 99,
        }));

        let u_pair_g1 = u.len();
        u.extend(model.pairs.iter().map(|p| p.geom1 as u32));
        let u_pair_g2 = u.len();
        u.extend(model.pairs.iter().map(|p| p.geom2 as u32));
        let u_pair_dim = u.len();
        u.extend(model.pairs.iter().map(|p| p.dim.max(1) as u32));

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

        let f_opts = f.len();
        f.push(model.options.gravity[0] as f32);
        f.push(model.options.gravity[1] as f32);
        f.push(model.options.gravity[2] as f32);
        f.push(model.options.timestep as f32);
        f.push(model.options.impratio.max(1e-12) as f32);

        // Compute per-world scratch offsets.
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
        let w_mass = alloc(nv * nv);
        let w_chol = alloc(nv * nv);
        let w_hess = alloc(nv * nv);
        let w_hchol = alloc(nv * nv);
        let w_bias = alloc(nv);
        let w_rhs = alloc(nv);
        let w_qacc_sm = alloc(nv);
        let w_qacc = alloc(nv);
        let w_grad = alloc(nv);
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
        let w_row_meta = alloc(max_rows * 6);
        let w_row_aux = alloc(max_rows * 2);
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
            ngeom,
            npair,
            max_con,
            max_rows,
            torso: layout.torso,
            integrator: model.options.integrator as u32,
            iterations: model.options.iterations.clamp(1, 50) as usize,
            ls_iterations: model.options.ls_iterations.clamp(4, 24) as usize,
            disableflags: model.options.disableflags as u32,
            substeps: model.substeps_per_control_step.max(1),
            tape_stride,
            work_stride: ws,
            model_u32_len: u.len(),
            model_f32_len: f.len(),
            u_parent,
            u_jtype,
            u_qadr,
            u_dadr,
            u_dof_body,
            u_dof_parent,
            u_jnt_limited,
            u_act_idx,
            u_act_qadr,
            u_act_flags,
            u_geom_body,
            u_geom_kind,
            u_pair_g1,
            u_pair_g2,
            u_pair_dim,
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
            f_pair_fric,
            f_pair_solref,
            f_pair_solimp,
            f_pair_margin,
            f_pair_gap,
            f_opts,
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
            w_mass,
            w_chol,
            w_hess,
            w_hchol,
            w_bias,
            w_rhs,
            w_qacc_sm,
            w_qacc,
            w_grad,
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
            w_row_meta,
            w_row_aux,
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

#[cube]
fn chol_factor_in_place(work: &mut [f32], src_at: usize, dst_at: usize, #[comptime] nv: usize) {
    let mut i = 0usize;
    while i < nv {
        let mut j = 0usize;
        while j <= i {
            let mut sum = work[src_at + i * nv + j];
            let mut k = 0usize;
            while k < j {
                sum -= work[dst_at + i * nv + k] * work[dst_at + j * nv + k];
                k += 1;
            }
            if i == j {
                work[dst_at + i * nv + j] = max(sum, 1e-12f32).sqrt();
            } else {
                work[dst_at + i * nv + j] = sum / work[dst_at + j * nv + j];
            }
            j += 1;
        }
        i += 1;
    }
}

#[cube]
fn chol_solve(
    work: &mut [f32],
    chol_at: usize,
    rhs_at: usize,
    out_at: usize,
    #[comptime] nv: usize,
) {
    // Forward substitution L y = rhs (stored in out_at).
    let mut i = 0usize;
    while i < nv {
        let mut sum = work[rhs_at + i];
        let mut k = 0usize;
        while k < i {
            sum -= work[chol_at + i * nv + k] * work[out_at + k];
            k += 1;
        }
        work[out_at + i] = sum / work[chol_at + i * nv + i];
        i += 1;
    }
    // Backward substitution L^T x = y.
    let mut step = 0usize;
    while step < nv {
        let idx = nv - 1 - step;
        let mut sum = work[out_at + idx];
        let mut k = idx + 1;
        while k < nv {
            sum -= work[chol_at + k * nv + idx] * work[out_at + k];
            k += 1;
        }
        work[out_at + idx] = sum / work[chol_at + idx * nv + idx];
        step += 1;
    }
}

/// Evaluate MuJoCo's `solimp` impedance + `solref` `(k, b, imp)` stored as `(k, b, imp)`.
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
/// CRBA M(q), RNEA bias(q, v), and world geom poses into `work[base..]`.
#[cube]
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
    #[comptime] d: ForestDims,
) {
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

        // Body COM position and inertia frame in world coords.
        let mut ipos = Vec3::load(model_f, d.f_ipos + b * 3);
        if b == d.torso {
            ipos = ipos.add(Vec3::load(com, com_off));
        }
        let xip = xb.add(qb.rotate(ipos));
        xip.store(work, base + d.w_xipos + b * 3);
        let q_inert = qb.mul(Quat::load(model_f, d.f_iquat + b * 4));
        store_mat3_from_quat(q_inert, work, base + d.w_ximat + b * 9);

        // 6x6 spatial inertia at world origin O = 0.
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

        // Upper-left 3x3: R diag(I) R^T + m*(|c|^2 I - c c^T).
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
                work[crb_at + r * 6 + c] = val;
                c += 1;
            }
            r += 1;
        }
        // Upper-right 3x3: m * [c]_x; Lower-left 3x3: -m * [c]_x; Lower-right 3x3: m * I.
        let mcx = mass * cx;
        let mcy = mass * cy;
        let mcz = mass * cz;
        // Row 0..3 cols 3..6
        work[ci_at + 3] = 0.0;
        work[ci_at + 4] = -mcz;
        work[ci_at + 5] = mcy;
        work[ci_at + 9] = mcz;
        work[ci_at + 10] = 0.0;
        work[ci_at + 11] = -mcx;
        work[ci_at + 15] = -mcy;
        work[ci_at + 16] = mcx;
        work[ci_at + 17] = 0.0;
        // Row 3..6 cols 0..3
        work[ci_at + 18] = 0.0;
        work[ci_at + 19] = mcz;
        work[ci_at + 20] = -mcy;
        work[ci_at + 24] = -mcz;
        work[ci_at + 25] = 0.0;
        work[ci_at + 26] = mcx;
        work[ci_at + 30] = mcy;
        work[ci_at + 31] = -mcx;
        work[ci_at + 32] = 0.0;
        // Row 3..6 cols 3..6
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
        b += 1;
    }

    // 2. CRBA: accumulate composite inertias leaves-to-root, assemble M(q).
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

    let mut mn = 0usize;
    while mn < d.nv * d.nv {
        work[base + d.w_mass + mn] = 0.0f32;
        mn += 1;
    }
    let mut i = 0usize;
    while i < d.nv {
        let body = model_u[d.u_dof_body + i] as usize;
        let crb_at = base + d.w_crb + body * 36;
        let cd_i = base + d.w_cdof + i * 6;
        // Use cfrc[0] as 6-element temp buffer `buf = crb[body] * cdof[i]`.
        let buf_at = base + d.w_cfrc;
        let mut r = 0usize;
        while r < 6 {
            let mut s = 0.0f32;
            let mut c = 0usize;
            while c < 6 {
                s += work[crb_at + r * 6 + c] * work[cd_i + c];
                c += 1;
            }
            work[buf_at + r] = s;
            r += 1;
        }
        let mut diag = model_f[d.f_armature + i];
        let mut r = 0usize;
        while r < 6 {
            diag += work[cd_i + r] * work[buf_at + r];
            r += 1;
        }
        work[base + d.w_mass + i * d.nv + i] = diag;

        let mut par = model_u[d.u_dof_parent + i];
        while par != NONE_U32 {
            let j = par as usize;
            let cd_j = base + d.w_cdof + j * 6;
            let mut val = 0.0f32;
            let mut r = 0usize;
            while r < 6 {
                val += work[cd_j + r] * work[buf_at + r];
                r += 1;
            }
            work[base + d.w_mass + i * d.nv + j] = val;
            work[base + d.w_mass + j * d.nv + i] = val;
            par = model_u[d.u_dof_parent + j];
        }
        i += 1;
    }
    chol_factor_in_place(work, base + d.w_mass, base + d.w_chol, d.nv);

    // 3. RNEA for bias forces (gravity + Coriolis + centrifugal).
    let grav_disabled = (d.disableflags & (1u32 << 6u32)) != 0u32;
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
        let width = if jt == JTYPE_FREE { 6usize } else { 1usize };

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

        // cfrc[b] = I_b * cacc[b] + cvel[b] x_f (I_b * cvel[b]).
        let ci_at = base + d.w_cinert + b * 36;
        let ca_at = base + d.w_cacc + b * 6;
        let cv_at = base + d.w_cvel + b * 6;
        let cf_at = base + d.w_cfrc + b * 6;

        // Compute p_mom = I_b * cvel[b] in temporary scalars.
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

    let mut i = 0usize;
    while i < d.nv {
        let body = model_u[d.u_dof_body + i] as usize;
        let mut s = 0.0f32;
        let mut m = 0usize;
        while m < 6 {
            s += work[base + d.w_cdof + i * 6 + m] * work[base + d.w_cfrc + body * 6 + m];
            m += 1;
        }
        work[base + d.w_bias + i] = s;
        i += 1;
    }

    // 4. World-frame geom poses.
    let mut g = 0usize;
    while g < d.ngeom {
        let gb = model_u[d.u_geom_body + g] as usize;
        let xb = Vec3::load_mut(work, base + d.w_xpos + gb * 3);
        let qb = Quat::load_mut(work, base + d.w_xquat + gb * 4);
        let gp = xb.add(qb.rotate(Vec3::load(model_f, d.f_geom_pos + g * 3)));
        let gq = qb.mul(Quat::load(model_f, d.f_geom_quat + g * 4));
        gp.store(work, base + d.w_gpos + g * 3);
        store_mat3_from_quat(gq, work, base + d.w_gmat + g * 9);
        g += 1;
    }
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
    #[comptime] d: ForestDims,
) -> usize {
    let dt = model_f[d.f_opts + 3];
    let impratio = model_f[d.f_opts + 4];
    let refsafe = (d.disableflags & (1u32 << 11u32)) == 0u32;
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
            }
            p += 1;
        }
    }

    // Build constraint rows (joint limits + contacts).
    let mut nrow = 0usize;
    if !limits_disabled {
        let mut b = 1usize;
        while b < d.nb {
            let jt = model_u[d.u_jtype + b];
            if jt != JTYPE_FREE {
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
            let mu1 = model_f[d.f_pair_fric + p * 2] * friction_scale;
            let mu2 = model_f[d.f_pair_fric + p * 2 + 1] * friction_scale;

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
                        let width = if jt == JTYPE_FREE { 6usize } else { 1usize };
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
                        let width = if jt == JTYPE_FREE { 6usize } else { 1usize };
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
        ci += 1;
    }

    nrow
}

/// Forward physics substep kernel (1 thread per world).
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
    qpos_out: &mut [f32],
    qvel_out: &mut [f32],
    warm_out: &mut [f32],
    tape_buf: &mut [f32],
    nw: u32,
    substep: u32,
    record: u32,
    #[comptime] d: ForestDims,
) {
    let w = ABSOLUTE_POS_X as usize;
    if w >= (nw as usize) {
        terminate!();
    }
    let base = w * d.work_stride;
    let q_off = w * d.nq;
    let v_off = w * d.nv;
    let u_off = w * d.nu;
    let com_off = w * 3;
    let dt = model_f[d.f_opts + 3];
    let fric_scale = friction[w];

    compute_kin_and_dyn(
        model_u, model_f, qpos_in, q_off, qvel_in, v_off, com, com_off, work, base, d,
    );

    // Actuator + passive forces -> rhs = qfrc_act + qfrc_passive - bias.
    let passive_disabled = (d.disableflags & (1u32 << 5u32)) != 0u32;
    let act_disabled = (d.disableflags & (1u32 << 10u32)) != 0u32;
    let clampctrl_disabled = (d.disableflags & (1u32 << 7u32)) != 0u32;
    let mut i = 0usize;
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
        work[base + d.w_rhs + i] = f_tot;
        i += 1;
    }

    // Smooth unconstrained acceleration qacc_smooth = M^{-1} rhs.
    chol_solve(
        work,
        base + d.w_chol,
        base + d.w_rhs,
        base + d.w_qacc_sm,
        d.nv,
    );

    // Contact detection + constraint rows.
    let nrow = detect_and_build_constraints(
        model_u, model_f, qpos_in, q_off, qvel_in, v_off, fric_scale, work, base, d,
    );

    // Initialize qacc from warm start if lower primal cost than qacc_smooth.
    let mut i = 0usize;
    while i < d.nv {
        work[base + d.w_qacc + i] = work[base + d.w_qacc_sm + i];
        i += 1;
    }
    if nrow > 0 {
        let mut cost_sm = 0.0f32;
        let mut cost_warm = 0.0f32;
        let mut r = 0usize;
        while r < nrow {
            let j_at = base + d.w_row_j + r * d.nv;
            let aref = work[base + d.w_row_aref + r];
            let dw = work[base + d.w_row_d + r];
            let mut ja_sm = -aref;
            let mut ja_w = -aref;
            let mut k = 0usize;
            while k < d.nv {
                let jk = work[j_at + k];
                ja_sm += jk * work[base + d.w_qacc_sm + k];
                ja_w += jk * warm_in[v_off + k];
                k += 1;
            }
            if ja_sm < 0.0f32 {
                cost_sm += 0.5f32 * dw * ja_sm * ja_sm;
            }
            if ja_w < 0.0f32 {
                cost_warm += 0.5f32 * dw * ja_w * ja_w;
            }
            r += 1;
        }
        let mut i = 0usize;
        while i < d.nv {
            let di = warm_in[v_off + i] - work[base + d.w_qacc_sm + i];
            let mut md = 0.0f32;
            let mut j = 0usize;
            while j < d.nv {
                md += work[base + d.w_mass + i * d.nv + j]
                    * (warm_in[v_off + j] - work[base + d.w_qacc_sm + j]);
                j += 1;
            }
            cost_warm += 0.5f32 * di * md;
            i += 1;
        }
        if cost_warm < cost_sm {
            let mut i = 0usize;
            while i < d.nv {
                work[base + d.w_qacc + i] = warm_in[v_off + i];
                i += 1;
            }
        }

        // Primal Newton iterations with exact 1D piecewise-quadratic line search.
        let mut iter = 0usize;
        while iter < d.iterations {
            let mut i = 0usize;
            while i < d.nv {
                let mut g_val = 0.0f32;
                let mut j = 0usize;
                while j < d.nv {
                    let mij = work[base + d.w_mass + i * d.nv + j];
                    work[base + d.w_hess + i * d.nv + j] = mij;
                    g_val += mij * (work[base + d.w_qacc + j] - work[base + d.w_qacc_sm + j]);
                    j += 1;
                }
                work[base + d.w_grad + i] = g_val;
                i += 1;
            }
            let mut r = 0usize;
            while r < nrow {
                let j_at = base + d.w_row_j + r * d.nv;
                let dw = work[base + d.w_row_d + r];
                let mut res = -work[base + d.w_row_aref + r];
                let mut k = 0usize;
                while k < d.nv {
                    res += work[j_at + k] * work[base + d.w_qacc + k];
                    k += 1;
                }
                if res < 0.0f32 {
                    let wr = dw * res;
                    let mut i = 0usize;
                    while i < d.nv {
                        let ji = work[j_at + i];
                        if ji != 0.0f32 {
                            work[base + d.w_grad + i] = work[base + d.w_grad + i] + (wr * ji);
                            let wji = dw * ji;
                            let mut j = 0usize;
                            while j <= i {
                                let jj = work[j_at + j];
                                if jj != 0.0f32 {
                                    let v = wji * jj;
                                    work[base + d.w_hess + i * d.nv + j] =
                                        work[base + d.w_hess + i * d.nv + j] + (v);
                                    if i != j {
                                        work[base + d.w_hess + j * d.nv + i] =
                                            work[base + d.w_hess + j * d.nv + i] + (v);
                                    }
                                }
                                j += 1;
                            }
                        }
                        i += 1;
                    }
                }
                r += 1;
            }

            let mut g_sq = 0.0f32;
            let mut i = 0usize;
            while i < d.nv {
                let gi = work[base + d.w_grad + i];
                g_sq += gi * gi;
                work[base + d.w_grad + i] = -gi;
                i += 1;
            }
            if g_sq < 1e-12f32 {
                break;
            }
            chol_factor_in_place(work, base + d.w_hess, base + d.w_hchol, d.nv);
            chol_solve(
                work,
                base + d.w_hchol,
                base + d.w_grad,
                base + d.w_dir,
                d.nv,
            );

            // 1D line search along qacc + alpha * dir.
            let mut g0 = 0.0f32;
            let mut h0 = 0.0f32;
            let mut i = 0usize;
            while i < d.nv {
                let mut md = 0.0f32;
                let mut j = 0usize;
                while j < d.nv {
                    md += work[base + d.w_mass + i * d.nv + j] * work[base + d.w_dir + j];
                    j += 1;
                }
                g0 += md * (work[base + d.w_qacc + i] - work[base + d.w_qacc_sm + i]);
                h0 += work[base + d.w_dir + i] * md;
                i += 1;
            }
            let mut r = 0usize;
            while r < nrow {
                let j_at = base + d.w_row_j + r * d.nv;
                let mut jb = -work[base + d.w_row_aref + r];
                let mut jd = 0.0f32;
                let mut k = 0usize;
                while k < d.nv {
                    let jk = work[j_at + k];
                    jb += jk * work[base + d.w_qacc + k];
                    jd += jk * work[base + d.w_dir + k];
                    k += 1;
                }
                work[base + d.w_row_aux + r * 2] = jb;
                work[base + d.w_row_aux + r * 2 + 1] = jd;
                r += 1;
            }
            let mut alpha = 1.0f32;
            let mut ls = 0usize;
            while ls < d.ls_iterations {
                let mut d1 = g0 + alpha * h0;
                let mut d2 = h0;
                let mut r = 0usize;
                while r < nrow {
                    let jb = work[base + d.w_row_aux + r * 2];
                    let jd = work[base + d.w_row_aux + r * 2 + 1];
                    let res = jb + alpha * jd;
                    if res < 0.0f32 {
                        let dw = work[base + d.w_row_d + r];
                        d1 += dw * res * jd;
                        d2 += dw * jd * jd;
                    }
                    r += 1;
                }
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
            let mut step_sq = 0.0f32;
            let mut i = 0usize;
            while i < d.nv {
                let delta = alpha * work[base + d.w_dir + i];
                work[base + d.w_qacc + i] = work[base + d.w_qacc + i] + (delta);
                step_sq += delta * delta;
                i += 1;
            }
            if step_sq < 1e-14f32 {
                break;
            }
            iter += 1;
        }
    }

    // Save qacc_con into warm_out and w_qacc_con.
    let mut i = 0usize;
    while i < d.nv {
        let ac = work[base + d.w_qacc + i];
        warm_out[v_off + i] = ac;
        work[base + d.w_qacc_con + i] = ac;
        i += 1;
    }

    // Stage 2: implicitfast / eulerdamp post-solve M_eff * qacc_int = M * qacc_con.
    let eulerdamp_disabled = (d.disableflags & (1u32 << 16u32)) != 0u32;
    let implicit_damp = (d.integrator == 3u32) || (d.integrator == 0u32 && !eulerdamp_disabled);
    if implicit_damp {
        let mut i = 0usize;
        while i < d.nv {
            let mut qfrc_tot = 0.0f32;
            let mut j = 0usize;
            while j < d.nv {
                let mij = work[base + d.w_mass + i * d.nv + j];
                work[base + d.w_hess + i * d.nv + j] = mij;
                qfrc_tot += mij * work[base + d.w_qacc_con + j];
                j += 1;
            }
            if !passive_disabled {
                work[base + d.w_hess + i * d.nv + i] =
                    work[base + d.w_hess + i * d.nv + i] + (dt * model_f[d.f_damping + i]);
            }
            if d.integrator == 3u32 {
                let act_id = model_u[d.u_act_idx + i];
                if act_id != NONE_U32 && (model_u[d.u_act_flags + i] & 8u32) != 0u32 {
                    let kv = model_f[d.f_act_kv + i];
                    let g = model_f[d.f_act_gear + i];
                    if kv > 0.0f32 {
                        work[base + d.w_hess + i * d.nv + i] =
                            work[base + d.w_hess + i * d.nv + i] + (dt * kv * g * g);
                    }
                }
            }
            work[base + d.w_rhs + i] = qfrc_tot;
            i += 1;
        }
        chol_factor_in_place(work, base + d.w_hess, base + d.w_hchol, d.nv);
        chol_solve(
            work,
            base + d.w_hchol,
            base + d.w_rhs,
            base + d.w_qacc,
            d.nv,
        );
    }

    // Semi-implicit Euler velocity and position integration.
    let mut i = 0usize;
    while i < d.nv {
        qvel_out[v_off + i] = qvel_in[v_off + i] + dt * work[base + d.w_qacc + i];
        i += 1;
    }
    let mut b = 1usize;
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
        } else {
            qpos_out[q_off + qa] = qpos_in[q_off + qa] + dt * qvel_out[v_off + da];
        }
        b += 1;
    }

    // Record tape if requested.
    if record != 0u32 {
        let t_at = (w * d.substeps + (substep as usize)) * d.tape_stride;
        let off_v = t_at + d.nq;
        let off_u = off_v + d.nv;
        let off_a = off_u + d.nu;
        let off_ac = off_a + d.nv;
        let off_vo = off_ac + d.nv;
        let mut i = 0usize;
        while i < d.nq {
            tape_buf[t_at + i] = qpos_in[q_off + i];
            i += 1;
        }
        let mut i = 0usize;
        while i < d.nv {
            tape_buf[off_v + i] = qvel_in[v_off + i];
            i += 1;
        }
        let mut i = 0usize;
        while i < d.nu {
            tape_buf[off_u + i] = ctrl[u_off + i];
            i += 1;
        }
        let mut i = 0usize;
        while i < d.nv {
            tape_buf[off_a + i] = work[base + d.w_qacc + i];
            i += 1;
        }
        let mut i = 0usize;
        while i < d.nv {
            tape_buf[off_ac + i] = work[base + d.w_qacc_con + i];
            i += 1;
        }
        let mut i = 0usize;
        while i < d.nv {
            tape_buf[off_vo + i] = qvel_out[v_off + i];
            i += 1;
        }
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
        let width = if jt == JTYPE_FREE { 6usize } else { 1usize };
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
        let width = if jt == JTYPE_FREE { 6usize } else { 1usize };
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
        let width = if jt == JTYPE_FREE { 6usize } else { 1usize };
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
    bar_qpos_in: &mut [f32],
    bar_qvel_in: &mut [f32],
    bar_ctrl_acc: &mut [f32],
    nw: u32,
    substep: u32,
    #[comptime] d: ForestDims,
) {
    let w = ABSOLUTE_POS_X as usize;
    if w >= (nw as usize) {
        terminate!();
    }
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

    // 1. Reverse semi-implicit Euler integration.
    let mut i = 0usize;
    while i < d.nq {
        bar_qpos_in[q_off + i] = 0.0f32;
        i += 1;
    }
    let mut i = 0usize;
    while i < d.nv {
        bar_qvel_in[v_off + i] = bar_qvel_out[v_off + i];
        i += 1;
    }

    let mut b = 1usize;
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
        } else {
            let bq = bar_qpos_out[q_off + qa];
            bar_qpos_in[q_off + qa] = bq;
            bar_qvel_in[v_off + da] = bar_qvel_in[v_off + da] + (dt * bq);
        }
        b += 1;
    }

    // bar_qacc = dt * bar_qvel_out_tot (stored in w_rhs).
    let mut i = 0usize;
    while i < d.nv {
        work[base + d.w_rhs + i] = dt * bar_qvel_in[v_off + i];
        work[base + d.w_qacc + i] = tape_buf[t_qacc + i];
        work[base + d.w_qacc_con + i] = tape_buf[t_qacc_con + i];
        i += 1;
    }

    // 2. Reconstruct kinematics, M(q), M_eff, contacts, constraint rows, and active Hessian H.
    compute_kin_and_dyn(
        model_u, model_f, tape_buf, t_qpos, tape_buf, t_qvel, com, com_off, work, base, d,
    );
    let nrow = detect_and_build_constraints(
        model_u, model_f, tape_buf, t_qpos, tape_buf, t_qvel, fric_scale, work, base, d,
    );

    // Solve Stage 2: M_eff * lam2 = bar_qacc.
    let passive_disabled = (d.disableflags & (1u32 << 5u32)) != 0u32;
    let eulerdamp_disabled = (d.disableflags & (1u32 << 16u32)) != 0u32;
    let implicit_damp = (d.integrator == 3u32) || (d.integrator == 0u32 && !eulerdamp_disabled);
    if implicit_damp {
        let mut i = 0usize;
        while i < d.nv {
            let mut j = 0usize;
            while j < d.nv {
                work[base + d.w_hess + i * d.nv + j] = work[base + d.w_mass + i * d.nv + j];
                j += 1;
            }
            if !passive_disabled {
                work[base + d.w_hess + i * d.nv + i] =
                    work[base + d.w_hess + i * d.nv + i] + (dt * model_f[d.f_damping + i]);
            }
            if d.integrator == 3u32 {
                let act_id = model_u[d.u_act_idx + i];
                if act_id != NONE_U32 && (model_u[d.u_act_flags + i] & 8u32) != 0u32 {
                    let kv = model_f[d.f_act_kv + i];
                    let g = model_f[d.f_act_gear + i];
                    if kv > 0.0f32 {
                        work[base + d.w_hess + i * d.nv + i] =
                            work[base + d.w_hess + i * d.nv + i] + (dt * kv * g * g);
                    }
                }
            }
            i += 1;
        }
        chol_factor_in_place(work, base + d.w_hess, base + d.w_hchol, d.nv);
        chol_solve(
            work,
            base + d.w_hchol,
            base + d.w_rhs,
            base + d.w_lam2,
            d.nv,
        );
    } else {
        chol_solve(work, base + d.w_chol, base + d.w_rhs, base + d.w_lam2, d.nv);
    }

    // Solve Stage 1: H * lam1 = M * lam2.
    let mut i = 0usize;
    while i < d.nv {
        let mut s = 0.0f32;
        let mut j = 0usize;
        while j < d.nv {
            let mij = work[base + d.w_mass + i * d.nv + j];
            work[base + d.w_hess + i * d.nv + j] = mij;
            s += mij * work[base + d.w_lam2 + j];
            j += 1;
        }
        work[base + d.w_rhs + i] = s;
        i += 1;
    }
    let mut r = 0usize;
    while r < nrow {
        let j_at = base + d.w_row_j + r * d.nv;
        let dw = work[base + d.w_row_d + r];
        let mut res = -work[base + d.w_row_aref + r];
        let mut k = 0usize;
        while k < d.nv {
            res += work[j_at + k] * work[base + d.w_qacc_con + k];
            k += 1;
        }
        work[base + d.w_row_aux + r * 2] = res; // save residual for active check
        if res < 0.0f32 {
            let mut i = 0usize;
            while i < d.nv {
                let ji = work[j_at + i];
                if ji != 0.0f32 {
                    let wji = dw * ji;
                    let mut j = 0usize;
                    while j <= i {
                        let jj = work[j_at + j];
                        if jj != 0.0f32 {
                            let v = wji * jj;
                            work[base + d.w_hess + i * d.nv + j] =
                                work[base + d.w_hess + i * d.nv + j] + (v);
                            if i != j {
                                work[base + d.w_hess + j * d.nv + i] =
                                    work[base + d.w_hess + j * d.nv + i] + (v);
                            }
                        }
                        j += 1;
                    }
                }
                i += 1;
            }
        }
        r += 1;
    }
    chol_factor_in_place(work, base + d.w_hess, base + d.w_hchol, d.nv);
    chol_solve(
        work,
        base + d.w_hchol,
        base + d.w_rhs,
        base + d.w_lam1,
        d.nv,
    );

    // 3. Analytical actuator & passive force VJPs -> bar_ctrl_acc, bar_qpos_in, bar_qvel_in.
    let act_disabled = (d.disableflags & (1u32 << 10u32)) != 0u32;
    let clampctrl_disabled = (d.disableflags & (1u32 << 7u32)) != 0u32;
    let mut i = 0usize;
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
        i += 1;
    }

    // 4. Zero body/cdof cotangent accumulators.
    let mut b = 0usize;
    while b < d.nb {
        Vec3::zero().store(work, base + d.w_bar_xpos + b * 3);
        Vec3::zero().store(work, base + d.w_bar_trq + b * 3);
        b += 1;
    }
    let mut k = 0usize;
    while k < d.nv * 6 {
        work[base + d.w_bar_cdof + k] = 0.0f32;
        k += 1;
    }

    // 5. Analytical reverse-RNEA for Stage 1 (-lam1^T (M qacc_con + bias)) and Stage 2 (-lam2^T M (qacc - qacc_con)).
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
            work[base + d.w_dir + i] = work[base + d.w_qacc + i] - work[base + d.w_qacc_con + i];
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
            let width = if jt == JTYPE_FREE { 6usize } else { 1usize };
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
            if res < 0.0f32 {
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

                if tag < 0.0f32 {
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
                } else {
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
                        let width = if jt == JTYPE_FREE { 6usize } else { 1usize };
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
                        let width = if jt == JTYPE_FREE { 6usize } else { 1usize };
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

fn buffer_f32(handle: Handle, len: usize) -> BufferArg {
    // SAFETY: Caller passes the length of a checked or allocated contiguous f32 buffer.
    unsafe { BufferArg::from_raw_parts(handle, len.max(1)) }
}

fn buffer_u32(handle: Handle, len: usize) -> BufferArg {
    // SAFETY: Caller passes the length of a checked or allocated contiguous u32 buffer.
    unsafe { BufferArg::from_raw_parts(handle, len.max(1)) }
}

fn grid_1d(nw: usize) -> Result<(CubeCount, CubeDim)> {
    const THREADS: u32 = 64;
    let blocks = u32::try_from(nw.div_ceil(THREADS as usize))
        .map_err(|_| Error::Invalid("world batch exceeds u32".into()))?;
    Ok((CubeCount::Static(blocks, 1, 1), CubeDim::new_1d(THREADS)))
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
    qpos_out: &Handle,
    qvel_out: &Handle,
    warm_out: &Handle,
    tape_buf: &Handle,
    nw: usize,
    substep: usize,
    record: bool,
) -> Result<()> {
    let d = packed.dims;
    let (grid, dim) = grid_1d(nw)?;
    let tape_len = if record {
        nw * d.substeps * d.tape_stride
    } else {
        1
    };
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
            buffer_f32(ctrl.clone(), nw * d.nu),
            buffer_f32(friction.clone(), nw),
            buffer_f32(com.clone(), nw * 3),
            buffer_f32(work.clone(), nw * d.work_stride),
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
    bar_qpos_in: &Handle,
    bar_qvel_in: &Handle,
    bar_ctrl_acc: &Handle,
    nw: usize,
    substep: usize,
) -> Result<()> {
    let d = packed.dims;
    let (grid, dim) = grid_1d(nw)?;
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
            buffer_f32(bar_qpos_in.clone(), nw * d.nq),
            buffer_f32(bar_qvel_in.clone(), nw * d.nv),
            buffer_f32(bar_ctrl_acc.clone(), nw * d.nu),
            u32::try_from(nw).map_err(|_| Error::Invalid("world batch exceeds u32".into()))?,
            u32::try_from(substep).map_err(|_| Error::Invalid("substep exceeds u32".into()))?,
            d,
        );
    }
    Ok(())
}
