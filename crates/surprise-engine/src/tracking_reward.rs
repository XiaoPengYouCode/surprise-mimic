//! Fused CubeCL Metal forward and analytical VJP kernels for whole-body motion-tracking rewards.
//!
//! Replaces ~150+ eager Burn forward kernels and ~300+ Burn autodiff backward kernels per step
//! with one fused forward dispatch and one fused analytical VJP dispatch (1 thread per world),
//! covering all 13 standard humanoid tracking reward terms:
//! `body_pos`, `body_ori`, `body_lin_vel`, `body_ang_vel`, `root_pos`, `root_ori`,
//! `pelvis_ori`, `foot_pos`, `foot_ori`, `foot_landing_impact`, `term_barrier`,
//! `action_rate_sum_l2`, and `joint_pos_limits`.

#[cfg(target_os = "macos")]
use burn::backend::Wgpu;
#[cfg(target_os = "macos")]
use burn::tensor::DType;
use burn::tensor::{Int, Tensor};
#[cfg(target_os = "macos")]
use burn_cubecl::{kernel::into_contiguous, tensor::CubeTensor};
#[cfg(target_os = "macos")]
use burn_dispatch::DispatchDevice;
#[cfg(target_os = "macos")]
use cubecl::Device as CubeDevice;
#[cfg(target_os = "macos")]
use cubecl::prelude::*;

/// Number of fixed reward term slots supported by the fused tracking reward kernels.
pub const TRACKING_REWARD_SLOTS: usize = 13;

/// Number of leading header floats in `meta_f32` before `foot_sole_offsets` and `soft_limits`.
///
/// Layout of `meta_f32[0..32]`:
/// - `0..13`: `fac[0..13]` (`effective_weight * dt`, `0.0` disables the slot)
/// - `13..22`: `inv_std2[0..9]` (`1.0 / (std * std)` for the 9 exponential tracking terms)
/// - `22`: `fli_height`
/// - `23`: `fli_inv_hscale` (`1.0 / height_scale`)
/// - `24`: `fli_vel_tol`
/// - `25`: `tb_h_margin`
/// - `26`: `tb_inv_h_scale` (`1.0 / height_scale`)
/// - `27`: `tb_t_margin`
/// - `28`: `tb_inv_t_scale` (`1.0 / tilt_scale`)
/// - `29..32`: reserved padding (`0.0`)
pub const TRACKING_REWARD_HEADER_LEN: usize = 32;

/// Slot index for `mimic::body_pos`.
pub const SLOT_BODY_POS: usize = 0;
/// Slot index for `mimic::body_ori`.
pub const SLOT_BODY_ORI: usize = 1;
/// Slot index for `mimic::body_lin_vel`.
pub const SLOT_BODY_LIN_VEL: usize = 2;
/// Slot index for `mimic::body_ang_vel`.
pub const SLOT_BODY_ANG_VEL: usize = 3;
/// Slot index for `mimic::root_pos`.
pub const SLOT_ROOT_POS: usize = 4;
/// Slot index for `mimic::root_ori`.
pub const SLOT_ROOT_ORI: usize = 5;
/// Slot index for `mimic::pelvis_ori`.
pub const SLOT_PELVIS_ORI: usize = 6;
/// Slot index for `mimic::foot_pos`.
pub const SLOT_FOOT_POS: usize = 7;
/// Slot index for `mimic::foot_ori`.
pub const SLOT_FOOT_ORI: usize = 8;
/// Slot index for `mimic::foot_landing_impact`.
pub const SLOT_FOOT_LANDING_IMPACT: usize = 9;
/// Slot index for `mimic::term_barrier`.
pub const SLOT_TERM_BARRIER: usize = 10;
/// Slot index for `lab::action_rate_sum_l2`.
pub const SLOT_ACTION_RATE_SUM_L2: usize = 11;
/// Slot index for `lab::joint_pos_limits`.
pub const SLOT_JOINT_POS_LIMITS: usize = 12;

/// Device-resident tensor inputs for fused tracking reward evaluation and analytical VJP.
pub struct TrackingRewardInputs<'a> {
    pub xpos: &'a Tensor<3>,
    pub xquat: &'a Tensor<3>,
    pub cvel: &'a Tensor<3>,
    pub subtree_com: &'a Tensor<3>,
    pub qpos: &'a Tensor<2>,
    pub action: &'a Tensor<2>,
    pub prev_action: &'a Tensor<2>,
    pub ref_bodies_lib: &'a Tensor<3>,
    pub ref_qpos_lib: &'a Tensor<2>,
    pub frames: &'a Tensor<1, Int>,
    pub clip_end: &'a Tensor<1, Int>,
    /// Optional per-world sagittal mirror flags (`[N]` `I32`, `0` or `1`).
    pub mirrored: Option<&'a Tensor<1, Int>>,
    /// Packed `[tracked_ids(B), foot_tracked(K)]` (or `[..., mirror_body_perm(B)]` when mirrored) (`I32`).
    pub meta_i32: &'a Tensor<1, Int>,
    /// Packed `[header(32), foot_sole_offsets(K), soft_lo(nj), soft_hi(nj)]` (`F32`).
    pub meta_f32: &'a Tensor<1>,
}

/// Scalar dimensions and indices shared by fused tracking reward forward & VJP launches.
#[derive(Clone, Copy, Debug)]
pub struct TrackingRewardDims {
    pub num_tracked: usize,
    pub num_feet: usize,
    pub torso_tracked: usize,
    pub pelvis_tracked: Option<usize>,
    pub is_post_step: bool,
}

/// Output of [`tracking_reward_forward`].
pub struct TrackingRewardForwardOut {
    /// Raw (un-sanitized) per-world total reward `[N]`.
    pub total: Tensor<1>,
    /// Optional detached per-slot weighted contributions `[TRACKING_REWARD_SLOTS, N]`.
    pub breakdown: Option<Tensor<2>>,
}

/// Analytical gradients returned by [`tracking_reward_vjp`].
pub struct TrackingRewardVjpOut {
    pub d_xpos: Tensor<3>,
    pub d_xquat: Tensor<3>,
    pub d_cvel: Tensor<3>,
    pub d_subtree_com: Tensor<3>,
    pub d_qpos: Tensor<2>,
    pub d_action: Tensor<2>,
    pub d_prev_action: Tensor<2>,
}

// ---------------------------------------------------------------------------
// CubeCL device math helpers
// ---------------------------------------------------------------------------

#[cfg(target_os = "macos")]
mod metal {
    use super::*;

    #[derive(CubeType, Clone, Copy)]
    #[expand(derive(Clone, Copy))]
    struct V3 {
        x: f32,
        y: f32,
        z: f32,
    }

    #[cube]
    impl V3 {
        fn new(x: f32, y: f32, z: f32) -> Self {
            V3 { x, y, z }
        }

        fn load(buf: &[f32], i: usize) -> Self {
            V3::new(buf[i], buf[i + 1], buf[i + 2])
        }

        fn add_to(self, buf: &mut [f32], i: usize) {
            buf[i] += self.x;
            buf[i + 1] += self.y;
            buf[i + 2] += self.z;
        }

        fn add(self, b: Self) -> Self {
            V3::new(self.x + b.x, self.y + b.y, self.z + b.z)
        }

        fn sub(self, b: Self) -> Self {
            V3::new(self.x - b.x, self.y - b.y, self.z - b.z)
        }

        fn scale(self, s: f32) -> Self {
            V3::new(self.x * s, self.y * s, self.z * s)
        }

        fn dot(self, b: Self) -> f32 {
            self.x * b.x + self.y * b.y + self.z * b.z
        }

        fn norm_sq(self) -> f32 {
            self.dot(self)
        }

        fn cross(self, b: Self) -> Self {
            V3::new(
                self.y * b.z - self.z * b.y,
                self.z * b.x - self.x * b.z,
                self.x * b.y - self.y * b.x,
            )
        }
    }

    #[derive(CubeType, Clone, Copy)]
    #[expand(derive(Clone, Copy))]
    struct Q4 {
        w: f32,
        v: V3,
    }

    #[cube]
    impl Q4 {
        fn new(w: f32, v: V3) -> Self {
            Q4 { w, v }
        }

        fn load(buf: &[f32], i: usize) -> Self {
            Q4::new(buf[i], V3::load(buf, i + 1))
        }

        fn add_to(self, buf: &mut [f32], i: usize) {
            buf[i] += self.w;
            self.v.add_to(buf, i + 1);
        }

        fn mul_conj(self, r: Self) -> Self {
            // q * conj(r), where conj(r) = (r.w, -r.v)
            let rv = r.v.scale(-1.0);
            Q4::new(
                self.w * r.w - self.v.dot(rv),
                rv.scale(self.w)
                    .add(self.v.scale(r.w))
                    .add(self.v.cross(rv)),
            )
        }
    }

    #[derive(CubeType, Clone, Copy)]
    #[expand(derive(Clone, Copy))]
    struct YawDelta {
        w: f32,
        z: f32,
    }

    #[cube]
    fn yaw_from_quat(q: Q4) -> YawDelta {
        let a = (q.w * q.v.z + q.v.x * q.v.y) * 2.0;
        let b = 1.0 - 2.0 * (q.v.y * q.v.y + q.v.z * q.v.z);
        let n2 = a * a + b * b;
        let n = f32::sqrt(select(n2 > 1e-30, n2, 1e-30));
        let pos = b >= 0.0;
        let real = select(pos, n + b, a);
        let imag = select(pos, a, n - b);
        let s2 = real * real + imag * imag;
        let norm = f32::sqrt(select(s2 > 1e-30, s2, 1e-30));
        YawDelta {
            w: real / norm,
            z: imag / norm,
        }
    }

    #[cube]
    fn yaw_vjp(q: Q4, g_dw: f32, g_dz: f32) -> Q4 {
        let a = (q.w * q.v.z + q.v.x * q.v.y) * 2.0;
        let b = 1.0 - 2.0 * (q.v.y * q.v.y + q.v.z * q.v.z);
        let n2 = a * a + b * b;
        let n_active = n2 > 1e-30;
        let n = f32::sqrt(select(n_active, n2, 1e-30));
        let pos = b >= 0.0;
        let real = select(pos, n + b, a);
        let imag = select(pos, a, n - b);
        let s2 = real * real + imag * imag;
        let s_active = s2 > 1e-30;
        let norm = f32::sqrt(select(s_active, s2, 1e-30));
        let dw = real / norm;
        let dz = imag / norm;

        let dot_g = g_dw * dw + g_dz * dz;
        let g_real = select(s_active, (g_dw - dw * dot_g) / norm, g_dw / norm);
        let g_imag = select(s_active, (g_dz - dz * dot_g) / norm, g_dz / norm);

        let g_a0 = select(pos, g_imag, g_real);
        let g_n = select(pos, g_real, g_imag);
        let g_b0 = select(pos, g_real, -g_imag);

        let g_a = g_a0 + select(n_active, g_n * (a / n), 0.0);
        let g_b = g_b0 + select(n_active, g_n * (b / n), 0.0);

        Q4::new(
            2.0 * g_a * q.v.z,
            V3::new(
                2.0 * g_a * q.v.y,
                2.0 * g_a * q.v.x - 4.0 * g_b * q.v.y,
                2.0 * g_a * q.w - 4.0 * g_b * q.v.z,
            ),
        )
    }

    #[cube]
    fn mul_conj_vjp_q(g_e: Q4, r: Q4) -> Q4 {
        // d/dq <g_e, q * conj(r)>
        Q4::new(
            g_e.w * r.w - g_e.v.dot(r.v),
            r.v.scale(g_e.w).add(g_e.v.scale(r.w)).sub(r.v.cross(g_e.v)),
        )
    }

    #[cube]
    fn rotate_yaw(d: YawDelta, x: V3) -> V3 {
        let c = 1.0 - 2.0 * d.z * d.z;
        let s = 2.0 * d.w * d.z;
        V3::new(c * x.x - s * x.y, s * x.x + c * x.y, x.z)
    }

    #[cube]
    fn mul_yaw_quat(d: YawDelta, q: Q4) -> Q4 {
        Q4::new(
            d.w * q.w - d.z * q.v.z,
            V3::new(
                d.w * q.v.x - d.z * q.v.y,
                d.w * q.v.y + d.z * q.v.x,
                d.w * q.v.z + d.z * q.w,
            ),
        )
    }

    #[cube]
    fn angle_sq_fwd(q: Q4, r: Q4) -> f32 {
        let e = q.mul_conj(r);
        let b = f32::sqrt(e.v.dot(e.v) + 1e-12);
        let theta = 2.0 * f32::atan2(b, f32::abs(e.w));
        theta * theta
    }

    #[derive(CubeType, Clone, Copy)]
    #[expand(derive(Clone, Copy))]
    struct AngleGradPair {
        dq: Q4,
        dr: Q4,
    }

    #[cube]
    fn angle_sq_bwd(q: Q4, r: Q4, grad: f32) -> AngleGradPair {
        let e = q.mul_conj(r);
        let b = f32::sqrt(e.v.dot(e.v) + 1e-12);
        let a = f32::abs(e.w);
        let scale = grad * 8.0 * f32::atan2(b, a) / (a * a + b * b);
        let w = scale * (-b) * select(e.w >= 0.0, 1.0, -1.0);
        let v = e.v.scale(scale * a / b);
        let dq = Q4::new(
            w * r.w - v.dot(r.v),
            r.v.scale(w).add(v.scale(r.w)).sub(r.v.cross(v)),
        );
        let dr = Q4::new(
            w * q.w + v.dot(q.v),
            q.v.scale(w).sub(v.scale(q.w)).sub(v.cross(q.v)),
        );
        AngleGradPair { dq, dr }
    }

    #[cube]
    fn stable_sigmoid(x: f32) -> f32 {
        let pos = x >= 0.0;
        let ex = f32::exp(select(pos, -x, x));
        select(pos, 1.0 / (1.0 + ex), ex / (1.0 + ex))
    }

    #[cube]
    fn is_finite_f32(x: f32) -> bool {
        let bits = u32::reinterpret(x);
        (bits & 0x7FFF_FFFFu32) < 0x7F80_0000u32
    }

    #[cube]
    fn resolve_target_frame(
        frames: &[i32],
        clip_end: &[i32],
        w: usize,
        is_post_step: u32,
    ) -> usize {
        let f0 = frames[w];
        let f = if is_post_step != 0 {
            let end = clip_end[f0 as usize];
            let f1 = f0 + 1;
            select(f1 < end, f1, end)
        } else {
            f0
        };
        f as usize
    }

    #[cube]
    fn mirror_v3(v: V3, mir: bool) -> V3 {
        V3::new(v.x, select(mir, 0.0f32 - v.y, v.y), v.z)
    }

    #[cube]
    fn mirror_av(v: V3, mir: bool) -> V3 {
        V3::new(
            select(mir, 0.0f32 - v.x, v.x),
            v.y,
            select(mir, 0.0f32 - v.z, v.z),
        )
    }

    #[cube]
    fn mirror_q4(q: Q4, mir: bool) -> Q4 {
        Q4::new(
            q.w,
            V3::new(
                select(mir, 0.0f32 - q.v.x, q.v.x),
                q.v.y,
                select(mir, 0.0f32 - q.v.z, q.v.z),
            ),
        )
    }

    #[cube]
    fn resolve_ref_body(b: usize, b_u: usize, k_u: usize, meta_i32: &[i32], mir: bool) -> usize {
        if mir {
            meta_i32[b_u + k_u + b] as usize
        } else {
            b
        }
    }

    // ---------------------------------------------------------------------------
    // Fused Forward Kernel (1 thread per world)
    // ---------------------------------------------------------------------------

    #[cube(launch)]
    #[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
    fn tracking_reward_fwd_kernel(
        xpos: &[f32],
        xquat: &[f32],
        cvel: &[f32],
        subtree_com: &[f32],
        qpos: &[f32],
        action: &[f32],
        prev_action: &[f32],
        ref_bodies_lib: &[f32],
        ref_qpos_lib: &[f32],
        frames: &[i32],
        clip_end: &[i32],
        mirrored: &[i32],
        meta_i32: &[i32],
        meta_f32: &[f32],
        out_total: &mut [f32],
        out_breakdown: &mut [f32],
        n: u32,
        nb: u32,
        num_bodies: u32,
        nq: u32,
        na: u32,
        num_feet: u32,
        torso_ti: u32,
        pelvis_pi: u32,
        is_post_step: u32,
        write_breakdown: u32,
        use_mirror: u32,
    ) {
        let w = ABSOLUTE_POS;
        if w >= n as usize {
            terminate!();
        }

        let n_u = n as usize;
        let nb_u = nb as usize;
        let b_u = num_bodies as usize;
        let nq_u = nq as usize;
        let na_u = na as usize;
        let k_u = num_feet as usize;
        let ti_u = torso_ti as usize;
        let nj_u = nq_u - 7;
        let mir = use_mirror != 0u32 && mirrored[w] != 0i32;

        let f = resolve_target_frame(frames, clip_end, w, is_post_step);
        let ref_body_base = f * b_u * 13;
        let ref_qpos_base = f * nq_u;

        let xpos_base = w * nb_u * 3;
        let xquat_base = w * nb_u * 4;
        let cvel_base = w * nb_u * 6;
        let root_com = V3::load(subtree_com, (w * nb_u + 1) * 3);

        // Torso actual & reference pose -> yaw alignment delta and origin.
        let torso_id = meta_i32[ti_u] as usize;
        let pa = V3::load(xpos, xpos_base + torso_id * 3);
        let qa = Q4::load(xquat, xquat_base + torso_id * 4);
        let src_ti = resolve_ref_body(ti_u, b_u, k_u, meta_i32, mir);
        let pr = mirror_v3(V3::load(ref_bodies_lib, ref_body_base + src_ti * 13), mir);
        let qr = mirror_q4(
            Q4::load(ref_bodies_lib, ref_body_base + src_ti * 13 + 3),
            mir,
        );
        let delta = yaw_from_quat(qa.mul_conj(qr));
        let origin = V3::new(pa.x, pa.y, pr.z);

        let mut sum_pos = 0.0f32;
        let mut sum_ori = 0.0f32;
        let mut sum_lv = 0.0f32;
        let mut sum_av = 0.0f32;
        let mut pel_ori_err = 0.0f32;

        for b in 0..b_u {
            let id = meta_i32[b] as usize;
            let ap = V3::load(xpos, xpos_base + id * 3);
            let aq = Q4::load(xquat, xquat_base + id * 4);
            let aw = V3::load(cvel, cvel_base + id * 6);
            let cv = V3::load(cvel, cvel_base + id * 6 + 3);
            let av = cv.sub(ap.sub(root_com).cross(aw));

            let src_b = resolve_ref_body(b, b_u, k_u, meta_i32, mir);
            let rb_off = ref_body_base + src_b * 13;
            let rp = mirror_v3(V3::load(ref_bodies_lib, rb_off), mir);
            let rq = mirror_q4(Q4::load(ref_bodies_lib, rb_off + 3), mir);
            let rv = mirror_v3(V3::load(ref_bodies_lib, rb_off + 7), mir);
            let rw = mirror_av(V3::load(ref_bodies_lib, rb_off + 10), mir);

            let pos_b = rotate_yaw(delta, rp.sub(pr)).add(origin);
            let rot_b = mul_yaw_quat(delta, rq);

            sum_pos += ap.sub(pos_b).norm_sq();
            let ori_e = angle_sq_fwd(rot_b, aq);
            sum_ori += ori_e;
            if b as u32 == pelvis_pi {
                pel_ori_err = ori_e;
            }
            sum_lv += av.sub(rv).norm_sq();
            sum_av += aw.sub(rw).norm_sq();
        }

        let inv_b = 1.0 / (num_bodies as f32);
        let mut total = 0.0f32;

        // 0: body_pos
        let fac0 = meta_f32[0];
        let c0 = if fac0 != 0.0 {
            fac0 * f32::exp(-meta_f32[13] * (sum_pos * inv_b))
        } else {
            0.0f32
        };
        total += c0;

        // 1: body_ori
        let fac1 = meta_f32[1];
        let c1 = if fac1 != 0.0 {
            fac1 * f32::exp(-meta_f32[14] * (sum_ori * inv_b))
        } else {
            0.0f32
        };
        total += c1;

        // 2: body_lin_vel
        let fac2 = meta_f32[2];
        let c2 = if fac2 != 0.0 {
            fac2 * f32::exp(-meta_f32[15] * (sum_lv * inv_b))
        } else {
            0.0f32
        };
        total += c2;

        // 3: body_ang_vel
        let fac3 = meta_f32[3];
        let c3 = if fac3 != 0.0 {
            fac3 * f32::exp(-meta_f32[16] * (sum_av * inv_b))
        } else {
            0.0f32
        };
        total += c3;

        // 4: root_pos
        let fac4 = meta_f32[4];
        let c4 = if fac4 != 0.0 {
            fac4 * f32::exp(-meta_f32[17] * pa.sub(pr).norm_sq())
        } else {
            0.0f32
        };
        total += c4;

        // 5: root_ori
        let fac5 = meta_f32[5];
        let c5 = if fac5 != 0.0 {
            fac5 * f32::exp(-meta_f32[18] * angle_sq_fwd(qa, qr))
        } else {
            0.0f32
        };
        total += c5;

        // 6: pelvis_ori
        let fac6 = meta_f32[6];
        let c6 = if fac6 != 0.0 && pelvis_pi < num_bodies {
            fac6 * f32::exp(-meta_f32[19] * pel_ori_err)
        } else {
            0.0f32
        };
        total += c6;

        // Foot terms (7: foot_pos, 8: foot_ori, 9: foot_landing_impact)
        let fac7 = meta_f32[7];
        let fac8 = meta_f32[8];
        let fac9 = meta_f32[9];
        let mut c7 = 0.0f32;
        let mut c8 = 0.0f32;
        let mut c9 = 0.0f32;
        if k_u > 0 && (fac7 != 0.0 || fac8 != 0.0 || fac9 != 0.0) {
            let fli_h = meta_f32[22];
            let fli_inv_hs = meta_f32[23];
            let fli_vtol = meta_f32[24];
            let mut sum_fpos = 0.0f32;
            let mut sum_fori = 0.0f32;
            let mut sum_fli = 0.0f32;
            for k in 0..k_u {
                let fb = meta_i32[b_u + k] as usize;
                let id = meta_i32[fb] as usize;
                let ap = V3::load(xpos, xpos_base + id * 3);
                let aq = Q4::load(xquat, xquat_base + id * 4);
                let src_fb = resolve_ref_body(fb, b_u, k_u, meta_i32, mir);
                let rb_off = ref_body_base + src_fb * 13;
                let rp = mirror_v3(V3::load(ref_bodies_lib, rb_off), mir);
                let rq = mirror_q4(Q4::load(ref_bodies_lib, rb_off + 3), mir);

                if fac7 != 0.0 {
                    let pos_b = rotate_yaw(delta, rp.sub(pr)).add(origin);
                    sum_fpos += ap.sub(pos_b).norm_sq();
                }
                if fac8 != 0.0 {
                    let rot_b = mul_yaw_quat(delta, rq);
                    sum_fori += angle_sq_fwd(rot_b, aq);
                }
                if fac9 != 0.0 {
                    let aw = V3::load(cvel, cvel_base + id * 6);
                    let cv = V3::load(cvel, cvel_base + id * 6 + 3);
                    let av = cv.sub(ap.sub(root_com).cross(aw));
                    let rv_z = ref_bodies_lib[rb_off + 9];
                    let sole_off = meta_f32[32 + k];
                    let z_sole = ap.z - sole_off;
                    let prox = stable_sigmoid((fli_h - z_sole) * fli_inv_hs);
                    let ref_down = select(-rv_z > 0.0, -rv_z, 0.0);
                    let raw_exc = -av.z - ref_down - fli_vtol;
                    let exc = select(raw_exc > 0.0, raw_exc, 0.0);
                    sum_fli += prox * exc * exc;
                }
            }
            let inv_k = 1.0 / (num_feet as f32);
            if fac7 != 0.0 {
                c7 = fac7 * f32::exp(-meta_f32[20] * (sum_fpos * inv_k));
            }
            if fac8 != 0.0 {
                c8 = fac8 * f32::exp(-meta_f32[21] * (sum_fori * inv_k));
            }
            if fac9 != 0.0 {
                c9 = fac9 * (sum_fli * inv_k);
            }
        }
        total += c7 + c8 + c9;

        // 10: term_barrier
        let fac10 = meta_f32[10];
        let q_base = w * nq_u;
        let c10 = if fac10 != 0.0 {
            let z_err = f32::abs(qpos[q_base + 2] - ref_qpos_lib[ref_qpos_base + 2]);
            let qx = qpos[q_base + 4];
            let qy = qpos[q_base + 5];
            let rqx = ref_qpos_lib[ref_qpos_base + 4];
            let rqy = ref_qpos_lib[ref_qpos_base + 5];
            let tilt_err = f32::abs(2.0 * ((qx * qx + qy * qy) - (rqx * rqx + rqy * rqy)));
            let hz_raw = z_err - meta_f32[25];
            let hz = select(hz_raw > 0.0, hz_raw, 0.0) * meta_f32[26];
            let ht_raw = tilt_err - meta_f32[27];
            let ht = select(ht_raw > 0.0, ht_raw, 0.0) * meta_f32[28];
            fac10 * (hz * hz + ht * ht)
        } else {
            0.0f32
        };
        total += c10;

        // 11: action_rate_sum_l2
        let fac11 = meta_f32[11];
        let c11 = if fac11 != 0.0 {
            let a_base = w * na_u;
            let mut ar = 0.0f32;
            for j in 0..na_u {
                let d = action[a_base + j] - prev_action[a_base + j];
                ar += d * d;
            }
            fac11 * ar
        } else {
            0.0f32
        };
        total += c11;

        // 12: joint_pos_limits
        let fac12 = meta_f32[12];
        let c12 = if fac12 != 0.0 {
            let lo_base = 32 + k_u;
            let hi_base = lo_base + nj_u;
            let mut jl = 0.0f32;
            for j in 0..nj_u {
                let qj = qpos[q_base + 7 + j];
                let over = qj - meta_f32[hi_base + j];
                let under = meta_f32[lo_base + j] - qj;
                jl += select(over > 0.0, over, 0.0) + select(under > 0.0, under, 0.0);
            }
            fac12 * jl
        } else {
            0.0f32
        };
        total += c12;

        out_total[w] = total;

        if write_breakdown != 0 {
            out_breakdown[w] = c0;
            out_breakdown[n_u + w] = c1;
            out_breakdown[2 * n_u + w] = c2;
            out_breakdown[3 * n_u + w] = c3;
            out_breakdown[4 * n_u + w] = c4;
            out_breakdown[5 * n_u + w] = c5;
            out_breakdown[6 * n_u + w] = c6;
            out_breakdown[7 * n_u + w] = c7;
            out_breakdown[8 * n_u + w] = c8;
            out_breakdown[9 * n_u + w] = c9;
            out_breakdown[10 * n_u + w] = c10;
            out_breakdown[11 * n_u + w] = c11;
            out_breakdown[12 * n_u + w] = c12;
        }
    }

    // ---------------------------------------------------------------------------
    // Fused Analytical VJP Kernel (1 thread per world)
    // ---------------------------------------------------------------------------

    #[cube(launch)]
    #[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
    fn tracking_reward_bwd_kernel(
        xpos: &[f32],
        xquat: &[f32],
        cvel: &[f32],
        subtree_com: &[f32],
        qpos: &[f32],
        action: &[f32],
        prev_action: &[f32],
        ref_bodies_lib: &[f32],
        ref_qpos_lib: &[f32],
        frames: &[i32],
        clip_end: &[i32],
        mirrored: &[i32],
        meta_i32: &[i32],
        meta_f32: &[f32],
        d_reward: &[f32],
        d_xpos: &mut [f32],
        d_xquat: &mut [f32],
        d_cvel: &mut [f32],
        d_subtree_com: &mut [f32],
        d_qpos: &mut [f32],
        d_action: &mut [f32],
        d_prev_action: &mut [f32],
        n: u32,
        nb: u32,
        num_bodies: u32,
        nq: u32,
        na: u32,
        num_feet: u32,
        torso_ti: u32,
        pelvis_pi: u32,
        is_post_step: u32,
        use_mirror: u32,
    ) {
        let w = ABSOLUTE_POS;
        if w >= n as usize {
            terminate!();
        }

        let nb_u = nb as usize;
        let b_u = num_bodies as usize;
        let nq_u = nq as usize;
        let na_u = na as usize;
        let k_u = num_feet as usize;
        let ti_u = torso_ti as usize;
        let nj_u = nq_u - 7;
        let mir = use_mirror != 0u32 && mirrored[w] != 0i32;

        let xpos_base = w * nb_u * 3;
        let xquat_base = w * nb_u * 4;
        let cvel_base = w * nb_u * 6;
        let q_base = w * nq_u;
        let a_base = w * na_u;

        // Zero all output gradient slices for this world.
        let zero = 0.0f32;
        let n3 = nb_u * 3;
        let n4 = nb_u * 4;
        let n6 = nb_u * 6;
        for i in 0..n3 {
            d_xpos[xpos_base + i] = zero;
            d_subtree_com[xpos_base + i] = zero;
        }
        for i in 0..n4 {
            d_xquat[xquat_base + i] = zero;
        }
        for i in 0..n6 {
            d_cvel[cvel_base + i] = zero;
        }
        for i in 0..nq_u {
            d_qpos[q_base + i] = zero;
        }

        let f = resolve_target_frame(frames, clip_end, w, is_post_step);
        let ref_body_base = f * b_u * 13;
        let ref_qpos_base = f * nq_u;
        let root_com = V3::load(subtree_com, (w * nb_u + 1) * 3);

        // Pass 1: Forward evaluation of scalar reductions + total finite check (matches `sanitize`).
        let torso_id = meta_i32[ti_u] as usize;
        let pa = V3::load(xpos, xpos_base + torso_id * 3);
        let qa = Q4::load(xquat, xquat_base + torso_id * 4);
        let src_ti = resolve_ref_body(ti_u, b_u, k_u, meta_i32, mir);
        let pr = mirror_v3(V3::load(ref_bodies_lib, ref_body_base + src_ti * 13), mir);
        let qr = mirror_q4(
            Q4::load(ref_bodies_lib, ref_body_base + src_ti * 13 + 3),
            mir,
        );
        let q_rel = qa.mul_conj(qr);
        let delta = yaw_from_quat(q_rel);
        let origin = V3::new(pa.x, pa.y, pr.z);

        let mut sum_pos = 0.0f32;
        let mut sum_ori = 0.0f32;
        let mut sum_lv = 0.0f32;
        let mut sum_av = 0.0f32;
        let mut pel_ori_err = 0.0f32;

        for b in 0..b_u {
            let id = meta_i32[b] as usize;
            let ap = V3::load(xpos, xpos_base + id * 3);
            let aq = Q4::load(xquat, xquat_base + id * 4);
            let aw = V3::load(cvel, cvel_base + id * 6);
            let cv = V3::load(cvel, cvel_base + id * 6 + 3);
            let av = cv.sub(ap.sub(root_com).cross(aw));

            let src_b = resolve_ref_body(b, b_u, k_u, meta_i32, mir);
            let rb_off = ref_body_base + src_b * 13;
            let rp = mirror_v3(V3::load(ref_bodies_lib, rb_off), mir);
            let rq = mirror_q4(Q4::load(ref_bodies_lib, rb_off + 3), mir);
            let rv = mirror_v3(V3::load(ref_bodies_lib, rb_off + 7), mir);
            let rw = mirror_av(V3::load(ref_bodies_lib, rb_off + 10), mir);

            let pos_b = rotate_yaw(delta, rp.sub(pr)).add(origin);
            let rot_b = mul_yaw_quat(delta, rq);

            sum_pos += ap.sub(pos_b).norm_sq();
            let ori_e = angle_sq_fwd(rot_b, aq);
            sum_ori += ori_e;
            if b as u32 == pelvis_pi {
                pel_ori_err = ori_e;
            }
            sum_lv += av.sub(rv).norm_sq();
            sum_av += aw.sub(rw).norm_sq();
        }

        let inv_b = 1.0 / (num_bodies as f32);
        let fac0 = meta_f32[0];
        let fac1 = meta_f32[1];
        let fac2 = meta_f32[2];
        let fac3 = meta_f32[3];
        let fac4 = meta_f32[4];
        let fac5 = meta_f32[5];
        let fac6 = meta_f32[6];
        let fac7 = meta_f32[7];
        let fac8 = meta_f32[8];
        let fac9 = meta_f32[9];
        let fac10 = meta_f32[10];
        let fac11 = meta_f32[11];
        let fac12 = meta_f32[12];

        let c0 = if fac0 != 0.0 {
            fac0 * f32::exp(-meta_f32[13] * (sum_pos * inv_b))
        } else {
            0.0f32
        };
        let c1 = if fac1 != 0.0 {
            fac1 * f32::exp(-meta_f32[14] * (sum_ori * inv_b))
        } else {
            0.0f32
        };
        let c2 = if fac2 != 0.0 {
            fac2 * f32::exp(-meta_f32[15] * (sum_lv * inv_b))
        } else {
            0.0f32
        };
        let c3 = if fac3 != 0.0 {
            fac3 * f32::exp(-meta_f32[16] * (sum_av * inv_b))
        } else {
            0.0f32
        };
        let c4 = if fac4 != 0.0 {
            fac4 * f32::exp(-meta_f32[17] * pa.sub(pr).norm_sq())
        } else {
            0.0f32
        };
        let c5 = if fac5 != 0.0 {
            fac5 * f32::exp(-meta_f32[18] * angle_sq_fwd(qa, qr))
        } else {
            0.0f32
        };
        let c6 = if fac6 != 0.0 && pelvis_pi < num_bodies {
            fac6 * f32::exp(-meta_f32[19] * pel_ori_err)
        } else {
            0.0f32
        };

        let fli_h = meta_f32[22];
        let fli_inv_hs = meta_f32[23];
        let fli_vtol = meta_f32[24];
        let mut c7 = 0.0f32;
        let mut c8 = 0.0f32;
        let mut c9 = 0.0f32;
        let mut inv_k = 0.0f32;
        if k_u > 0 && (fac7 != 0.0 || fac8 != 0.0 || fac9 != 0.0) {
            inv_k = 1.0 / (num_feet as f32);
            let mut sum_fpos = 0.0f32;
            let mut sum_fori = 0.0f32;
            let mut sum_fli = 0.0f32;
            for k in 0..k_u {
                let fb = meta_i32[b_u + k] as usize;
                let id = meta_i32[fb] as usize;
                let ap = V3::load(xpos, xpos_base + id * 3);
                let aq = Q4::load(xquat, xquat_base + id * 4);
                let src_fb = resolve_ref_body(fb, b_u, k_u, meta_i32, mir);
                let rb_off = ref_body_base + src_fb * 13;
                let rp = mirror_v3(V3::load(ref_bodies_lib, rb_off), mir);
                let rq = mirror_q4(Q4::load(ref_bodies_lib, rb_off + 3), mir);

                if fac7 != 0.0 {
                    let pos_b = rotate_yaw(delta, rp.sub(pr)).add(origin);
                    sum_fpos += ap.sub(pos_b).norm_sq();
                }
                if fac8 != 0.0 {
                    let rot_b = mul_yaw_quat(delta, rq);
                    sum_fori += angle_sq_fwd(rot_b, aq);
                }
                if fac9 != 0.0 {
                    let aw = V3::load(cvel, cvel_base + id * 6);
                    let cv = V3::load(cvel, cvel_base + id * 6 + 3);
                    let av = cv.sub(ap.sub(root_com).cross(aw));
                    let rv_z = ref_bodies_lib[rb_off + 9];
                    let z_sole = ap.z - meta_f32[32 + k];
                    let prox = stable_sigmoid((fli_h - z_sole) * fli_inv_hs);
                    let ref_down = select(-rv_z > 0.0, -rv_z, 0.0);
                    let raw_exc = -av.z - ref_down - fli_vtol;
                    let exc = select(raw_exc > 0.0, raw_exc, 0.0);
                    sum_fli += prox * exc * exc;
                }
            }
            if fac7 != 0.0 {
                c7 = fac7 * f32::exp(-meta_f32[20] * (sum_fpos * inv_k));
            }
            if fac8 != 0.0 {
                c8 = fac8 * f32::exp(-meta_f32[21] * (sum_fori * inv_k));
            }
            if fac9 != 0.0 {
                c9 = fac9 * (sum_fli * inv_k);
            }
        }

        // 10: term_barrier
        let mut dz = 0.0f32;
        let mut dtilt = 0.0f32;
        let mut hz = 0.0f32;
        let mut ht = 0.0f32;
        let c10 = if fac10 != 0.0 {
            dz = qpos[q_base + 2] - ref_qpos_lib[ref_qpos_base + 2];
            let qx = qpos[q_base + 4];
            let qy = qpos[q_base + 5];
            let rqx = ref_qpos_lib[ref_qpos_base + 4];
            let rqy = ref_qpos_lib[ref_qpos_base + 5];
            dtilt = 2.0 * ((qx * qx + qy * qy) - (rqx * rqx + rqy * rqy));
            let hz_raw = f32::abs(dz) - meta_f32[25];
            hz = select(hz_raw > 0.0, hz_raw, 0.0) * meta_f32[26];
            let ht_raw = f32::abs(dtilt) - meta_f32[27];
            ht = select(ht_raw > 0.0, ht_raw, 0.0) * meta_f32[28];
            fac10 * (hz * hz + ht * ht)
        } else {
            0.0f32
        };

        // 11: action_rate_sum_l2
        let c11 = if fac11 != 0.0 {
            let mut ar = 0.0f32;
            for j in 0..na_u {
                let d = action[a_base + j] - prev_action[a_base + j];
                ar += d * d;
            }
            fac11 * ar
        } else {
            0.0f32
        };

        // 12: joint_pos_limits
        let lo_base = 32 + k_u;
        let hi_base = lo_base + nj_u;
        let c12 = if fac12 != 0.0 {
            let mut jl = 0.0f32;
            for j in 0..nj_u {
                let qj = qpos[q_base + 7 + j];
                let over = qj - meta_f32[hi_base + j];
                let under = meta_f32[lo_base + j] - qj;
                jl += select(over > 0.0, over, 0.0) + select(under > 0.0, under, 0.0);
            }
            fac12 * jl
        } else {
            0.0f32
        };

        let total = c0 + c1 + c2 + c3 + c4 + c5 + c6 + c7 + c8 + c9 + c10 + c11 + c12;
        let total_finite = is_finite_f32(total);
        let dr_w = d_reward[w];
        let g_w = select(total_finite, dr_w, 0.0f32);

        // If incoming cotangent is zero (or total was non-finite), zero d_action/d_prev_action and exit.
        if g_w == 0.0 {
            for j in 0..na_u {
                d_action[a_base + j] = zero;
                d_prev_action[a_base + j] = zero;
            }
            terminate!();
        }
        // Pass 2: Analytical VJP for all active terms.
        let s_body_pos = (0.0f32 - g_w * c0 * meta_f32[13]) * inv_b;
        let s_body_ori = (0.0f32 - g_w * c1 * meta_f32[14]) * inv_b;
        let s_lv = (0.0f32 - g_w * c2 * meta_f32[15]) * inv_b;
        let s_av = (0.0f32 - g_w * c3 * meta_f32[16]) * inv_b;
        let s_rp = 0.0f32 - g_w * c4 * meta_f32[17];
        let s_ro = 0.0f32 - g_w * c5 * meta_f32[18];
        let s_pel = 0.0f32 - g_w * c6 * meta_f32[19];
        let s_foot_pos = (0.0f32 - g_w * c7 * meta_f32[20]) * inv_k;
        let s_foot_ori = (0.0f32 - g_w * c8 * meta_f32[21]) * inv_k;
        let s_fli = g_w * fac9 * inv_k;

        let mut g_dw = 0.0f32;
        let mut g_dz = 0.0f32;
        let mut g_pa_x = 0.0f32;
        let mut g_pa_y = 0.0f32;
        let mut g_rc_x = 0.0f32;
        let mut g_rc_y = 0.0f32;
        let mut g_rc_z = 0.0f32;

        for b in 0..b_u {
            let id = meta_i32[b] as usize;
            let ap = V3::load(xpos, xpos_base + id * 3);
            let aq = Q4::load(xquat, xquat_base + id * 4);
            let aw = V3::load(cvel, cvel_base + id * 6);
            let cv = V3::load(cvel, cvel_base + id * 6 + 3);
            let rel_com = ap.sub(root_com);
            let av = cv.sub(rel_com.cross(aw));

            let src_b = resolve_ref_body(b, b_u, k_u, meta_i32, mir);
            let rb_off = ref_body_base + src_b * 13;
            let rp = mirror_v3(V3::load(ref_bodies_lib, rb_off), mir);
            let rq = mirror_q4(Q4::load(ref_bodies_lib, rb_off + 3), mir);
            let rv = mirror_v3(V3::load(ref_bodies_lib, rb_off + 7), mir);
            let rw = mirror_av(V3::load(ref_bodies_lib, rb_off + 10), mir);

            let mut s_pos_b = s_body_pos;
            let mut s_ori_b = s_body_ori + select(b as u32 == pelvis_pi, s_pel, 0.0f32);
            let mut g_ap_x = 0.0f32;
            let mut g_ap_y = 0.0f32;
            let mut g_ap_z = 0.0f32;
            let mut g_av_x = 0.0f32;
            let mut g_av_y = 0.0f32;
            let mut g_av_z = 0.0f32;
            let mut g_aw_x = 0.0f32;
            let mut g_aw_y = 0.0f32;
            let mut g_aw_z = 0.0f32;
            if s_lv != 0.0 {
                let d = av.sub(rv).scale(2.0 * s_lv);
                g_av_x = d.x;
                g_av_y = d.y;
                g_av_z = d.z;
            }
            if s_av != 0.0 {
                let d = aw.sub(rw).scale(2.0 * s_av);
                g_aw_x = d.x;
                g_aw_y = d.y;
                g_aw_z = d.z;
            }

            // Foot-specific contributions if body `b` is a tracked foot.
            if k_u > 0 && (fac7 != 0.0 || fac8 != 0.0 || fac9 != 0.0) {
                for k in 0..k_u {
                    let fb = meta_i32[b_u + k] as usize;
                    if fb == b {
                        s_pos_b += s_foot_pos;
                        s_ori_b += s_foot_ori;
                        if fac9 != 0.0 {
                            let z_sole = ap.z - meta_f32[32 + k];
                            let prox = stable_sigmoid((fli_h - z_sole) * fli_inv_hs);
                            let neg_rv_z = 0.0f32 - rv.z;
                            let ref_down = select(neg_rv_z > 0.0, neg_rv_z, 0.0f32);
                            let raw_exc = (0.0f32 - av.z) - ref_down - fli_vtol;
                            let exc = select(raw_exc > 0.0, raw_exc, 0.0f32);
                            g_ap_z -= s_fli * exc * exc * prox * (1.0 - prox) * fli_inv_hs;
                            g_av_z -= s_fli * prox * 2.0 * exc;
                        }
                    }
                }
            }

            // Position tracking gradient (body_pos + foot_pos) through `pos_b = rotate_yaw(delta, rp - pr) + origin`.
            if s_pos_b != 0.0 {
                let d_ref = rp.sub(pr);
                let pos_b = rotate_yaw(delta, d_ref).add(origin);
                let diff = ap.sub(pos_b);
                let g_pos_ap = diff.scale(2.0 * s_pos_b);
                g_ap_x += g_pos_ap.x;
                g_ap_y += g_pos_ap.y;
                g_ap_z += g_pos_ap.z;

                // g_pos_b = -g_pos_ap
                let gx = 0.0f32 - g_pos_ap.x;
                let gy = 0.0f32 - g_pos_ap.y;
                g_pa_x += gx;
                g_pa_y += gy;
                g_dw += 2.0 * delta.z * (gy * d_ref.x - gx * d_ref.y);
                g_dz += gx * ((0.0f32 - 4.0 * delta.z * d_ref.x) - 2.0 * delta.w * d_ref.y)
                    + gy * ((0.0f32 - 4.0 * delta.z * d_ref.y) + 2.0 * delta.w * d_ref.x);
            }

            // Orientation tracking gradient (body_ori + pelvis_ori + foot_ori) through `rot_b = mul_yaw_quat(delta, rq)`.
            if s_ori_b != 0.0 {
                let rot_b = mul_yaw_quat(delta, rq);
                let pair = angle_sq_bwd(rot_b, aq, s_ori_b);
                let gr = pair.dq;
                g_dw += gr.w * rq.w + gr.v.x * rq.v.x + gr.v.y * rq.v.y + gr.v.z * rq.v.z;
                g_dz +=
                    (0.0f32 - gr.w * rq.v.z) - gr.v.x * rq.v.y + gr.v.y * rq.v.x + gr.v.z * rq.w;
                pair.dr.add_to(d_xquat, xquat_base + id * 4);
            }

            // Linear velocity spatial conversion VJP: `av = cv - (ap - root_com) x aw`.
            let g_av_v = V3::new(g_av_x, g_av_y, g_av_z);
            let g_r = g_av_v.cross(aw);
            let g_ap_final = V3::new(g_ap_x + g_r.x, g_ap_y + g_r.y, g_ap_z + g_r.z);
            g_rc_x -= g_r.x;
            g_rc_y -= g_r.y;
            g_rc_z -= g_r.z;
            let g_aw_c = rel_com.cross(g_av_v);
            let g_aw_final = V3::new(g_aw_x + g_aw_c.x, g_aw_y + g_aw_c.y, g_aw_z + g_aw_c.z);

            g_ap_final.add_to(d_xpos, xpos_base + id * 3);
            g_aw_final.add_to(d_cvel, cvel_base + id * 6);
            g_av_v.add_to(d_cvel, cvel_base + id * 6 + 3);
        }

        // Accumulate `root_com` gradient into `d_subtree_com[w, 1]`.
        V3::new(g_rc_x, g_rc_y, g_rc_z).add_to(d_subtree_com, (w * nb_u + 1) * 3);

        // Torso anchor origin + root_pos gradient into `d_xpos[w, torso_id]`.
        let mut g_pa_z = 0.0f32;
        if s_rp != 0.0 {
            let d = pa.sub(pr).scale(2.0 * s_rp);
            g_pa_x += d.x;
            g_pa_y += d.y;
            g_pa_z += d.z;
        }
        V3::new(g_pa_x, g_pa_y, g_pa_z).add_to(d_xpos, xpos_base + torso_id * 3);

        // Torso anchor yaw(qa * conj(qr)) + root_ori gradient into `d_xquat[w, torso_id]`.
        let mut g_qa_w = 0.0f32;
        let mut g_qa_x = 0.0f32;
        let mut g_qa_y = 0.0f32;
        let mut g_qa_z = 0.0f32;
        if g_dw != 0.0 || g_dz != 0.0 {
            let g_q_rel = yaw_vjp(q_rel, g_dw, g_dz);
            let gq = mul_conj_vjp_q(g_q_rel, qr);
            g_qa_w += gq.w;
            g_qa_x += gq.v.x;
            g_qa_y += gq.v.y;
            g_qa_z += gq.v.z;
        }
        if s_ro != 0.0 {
            let pair = angle_sq_bwd(qa, qr, s_ro);
            g_qa_w += pair.dq.w;
            g_qa_x += pair.dq.v.x;
            g_qa_y += pair.dq.v.y;
            g_qa_z += pair.dq.v.z;
        }
        Q4::new(g_qa_w, V3::new(g_qa_x, g_qa_y, g_qa_z)).add_to(d_xquat, xquat_base + torso_id * 4);

        // 10: term_barrier -> d_qpos[w, 2], d_qpos[w, 4], d_qpos[w, 5]
        if fac10 != 0.0 {
            let s_tb = g_w * fac10;
            if hz > 0.0 {
                let sign_z = s_tb * 2.0 * hz * meta_f32[26] * select(dz > 0.0, 1.0, -1.0);
                let old_z = d_qpos[q_base + 2];
                d_qpos[q_base + 2] = old_z + sign_z;
            }
            if ht > 0.0 {
                let g_gz = s_tb * 2.0 * ht * meta_f32[28] * select(dtilt > 0.0, 1.0, -1.0);
                let old_qx = d_qpos[q_base + 4];
                let old_qy = d_qpos[q_base + 5];
                d_qpos[q_base + 4] = old_qx + g_gz * 4.0 * qpos[q_base + 4];
                d_qpos[q_base + 5] = old_qy + g_gz * 4.0 * qpos[q_base + 5];
            }
        }

        // 12: joint_pos_limits -> d_qpos[w, 7..nq]
        if fac12 != 0.0 {
            let s_jl = g_w * fac12;
            for j in 0..nj_u {
                let qj = qpos[q_base + 7 + j];
                let mut g_qj = 0.0f32;
                if qj > meta_f32[hi_base + j] {
                    g_qj += s_jl;
                }
                if qj < meta_f32[lo_base + j] {
                    g_qj -= s_jl;
                }
                d_qpos[q_base + 7 + j] = g_qj;
            }
        }

        // 11: action_rate_sum_l2 -> d_action, d_prev_action
        let s_ar = g_w * fac11 * 2.0;
        for j in 0..na_u {
            let g = s_ar * (action[a_base + j] - prev_action[a_base + j]);
            let neg_g = 0.0f32 - g;
            d_action[a_base + j] = g;
            d_prev_action[a_base + j] = neg_g;
        }
    }

    // ---------------------------------------------------------------------------
    // Host launchers
    // ---------------------------------------------------------------------------

    struct ValidatedBuffers {
        client: cubecl::client::Client,
        cube_device: CubeDevice,
        n: usize,
        nb: usize,
        b: usize,
        nq: usize,
        na: usize,
        k: usize,
        f: usize,
        xpos: CubeTensor,
        xquat: CubeTensor,
        cvel: CubeTensor,
        subtree_com: CubeTensor,
        qpos: CubeTensor,
        action: CubeTensor,
        prev_action: CubeTensor,
        ref_bodies_lib: CubeTensor,
        ref_qpos_lib: CubeTensor,
        frames: CubeTensor,
        clip_end: CubeTensor,
        mirrored_handle: cubecl::server::Handle,
        mirrored_len: usize,
        use_mirror: u32,
        meta_i32: CubeTensor,
        meta_i32_len: usize,
        meta_f32: CubeTensor,
    }

    fn validate_and_extract(
        inputs: &TrackingRewardInputs<'_>,
        dims: &TrackingRewardDims,
    ) -> Option<ValidatedBuffers> {
        let [n, nb, xp_c] = inputs.xpos.dims();
        let [f, b, rb_c] = inputs.ref_bodies_lib.dims();
        let [n_q, nq] = inputs.qpos.dims();
        let [n_a, na] = inputs.action.dims();
        let k = dims.num_feet;

        if n == 0
            || nb < 2
            || b == 0
            || b != dims.num_tracked
            || dims.torso_tracked >= b
            || nq < 7
            || na == 0
            || f == 0
            || xp_c != 3
            || rb_c != 13
            || n_q != n
            || n_a != n
        {
            return None;
        }
        let nj = nq - 7;
        let meta_i32_len = inputs.meta_i32.dims()[0];
        let valid_meta_i32 = if inputs.mirrored.is_some() {
            meta_i32_len == 2 * b + k
        } else {
            meta_i32_len == b + k || meta_i32_len == 2 * b + k
        };
        if inputs.xquat.dims() != [n, nb, 4]
            || inputs.cvel.dims() != [n, nb, 6]
            || inputs.subtree_com.dims() != [n, nb, 3]
            || inputs.prev_action.dims() != [n, na]
            || inputs.ref_qpos_lib.dims() != [f, nq]
            || inputs.frames.dims() != [n]
            || inputs.clip_end.dims() != [f]
            || !valid_meta_i32
            || inputs.meta_f32.dims() != [TRACKING_REWARD_HEADER_LEN + k + 2 * nj]
        {
            return None;
        }
        if inputs.xpos.dtype() != DType::F32
            || inputs.xquat.dtype() != DType::F32
            || inputs.cvel.dtype() != DType::F32
            || inputs.subtree_com.dtype() != DType::F32
            || inputs.qpos.dtype() != DType::F32
            || inputs.action.dtype() != DType::F32
            || inputs.prev_action.dtype() != DType::F32
            || inputs.ref_bodies_lib.dtype() != DType::F32
            || inputs.ref_qpos_lib.dtype() != DType::F32
            || inputs.frames.dtype() != DType::I32
            || inputs.clip_end.dtype() != DType::I32
            || inputs.meta_i32.dtype() != DType::I32
            || inputs.meta_f32.dtype() != DType::F32
        {
            return None;
        }

        let device = inputs.xpos.device().without_autodiff();
        let DispatchDevice::Cube(cube_device @ CubeDevice::Metal(_)) = device.as_dispatch() else {
            return None;
        };
        if inputs.xquat.device().without_autodiff() != device
            || inputs.cvel.device().without_autodiff() != device
            || inputs.subtree_com.device().without_autodiff() != device
            || inputs.qpos.device().without_autodiff() != device
            || inputs.action.device().without_autodiff() != device
            || inputs.prev_action.device().without_autodiff() != device
            || inputs.ref_bodies_lib.device().without_autodiff() != device
            || inputs.ref_qpos_lib.device().without_autodiff() != device
            || inputs.frames.device().without_autodiff() != device
            || inputs.clip_end.device().without_autodiff() != device
            || inputs.meta_i32.device().without_autodiff() != device
            || inputs.meta_f32.device().without_autodiff() != device
        {
            return None;
        }

        let to_f32 = |t: &Tensor<3>| {
            t.clone()
                .without_autodiff()
                .try_into_primitive::<Wgpu>()
                .ok()
                .map(into_contiguous)
        };
        let to_f32_2 = |t: &Tensor<2>| {
            t.clone()
                .without_autodiff()
                .try_into_primitive::<Wgpu>()
                .ok()
                .map(into_contiguous)
        };
        let to_f32_1 = |t: &Tensor<1>| {
            t.clone()
                .without_autodiff()
                .try_into_primitive::<Wgpu>()
                .ok()
                .map(into_contiguous)
        };
        let to_i32_1 = |t: &Tensor<1, Int>| {
            t.clone()
                .try_into_primitive::<Wgpu>()
                .ok()
                .map(into_contiguous)
        };

        let xpos = to_f32(inputs.xpos)?;
        let client = xpos.client.clone();
        let frames = to_i32_1(inputs.frames)?;
        let (use_mirror, mirrored_handle, mirrored_len) = if let Some(mir) = inputs.mirrored {
            if mir.dims() != [n]
                || mir.dtype() != DType::I32
                || mir.device().without_autodiff() != device
            {
                return None;
            }
            let mir_c = to_i32_1(mir)?;
            (1u32, mir_c.handle, n)
        } else {
            (0u32, frames.handle.clone(), 1usize)
        };
        Some(ValidatedBuffers {
            client,
            cube_device: cube_device.clone(),
            n,
            nb,
            b,
            nq,
            na,
            k,
            f,
            xpos,
            xquat: to_f32(inputs.xquat)?,
            cvel: to_f32(inputs.cvel)?,
            subtree_com: to_f32(inputs.subtree_com)?,
            qpos: to_f32_2(inputs.qpos)?,
            action: to_f32_2(inputs.action)?,
            prev_action: to_f32_2(inputs.prev_action)?,
            ref_bodies_lib: to_f32(inputs.ref_bodies_lib)?,
            ref_qpos_lib: to_f32_2(inputs.ref_qpos_lib)?,
            frames,
            clip_end: to_i32_1(inputs.clip_end)?,
            mirrored_handle,
            mirrored_len,
            use_mirror,
            meta_i32: to_i32_1(inputs.meta_i32)?,
            meta_i32_len,
            meta_f32: to_f32_1(inputs.meta_f32)?,
        })
    }

    fn wrap_f32<const D: usize>(
        client: &cubecl::client::Client,
        cube_device: &CubeDevice,
        shape: [usize; D],
        handle: cubecl::server::Handle,
    ) -> Tensor<D> {
        Tensor::from_primitive::<Wgpu>(CubeTensor::new_contiguous(
            client.clone(),
            cube_device.clone(),
            shape.into(),
            handle,
            DType::F32,
        ))
    }

    /// Fused single-kernel Metal forward pass for all 13 standard motion-tracking reward terms.
    ///
    /// Returns `None` when tensors are not Metal `F32`/`I32` or dimensions do not match, allowing
    /// callers to fall back to generic Burn evaluation.
    pub fn tracking_reward_forward(
        inputs: &TrackingRewardInputs<'_>,
        dims: &TrackingRewardDims,
        collect_breakdown: bool,
    ) -> Option<TrackingRewardForwardOut> {
        let buf = validate_and_extract(inputs, dims)?;
        let n_u32 = u32::try_from(buf.n).ok()?;
        let nb_u32 = u32::try_from(buf.nb).ok()?;
        let b_u32 = u32::try_from(buf.b).ok()?;
        let nq_u32 = u32::try_from(buf.nq).ok()?;
        let na_u32 = u32::try_from(buf.na).ok()?;
        let k_u32 = u32::try_from(buf.k).ok()?;
        let ti_u32 = u32::try_from(dims.torso_tracked).ok()?;
        let pi_u32 = dims
            .pelvis_tracked
            .and_then(|pi| u32::try_from(pi).ok())
            .unwrap_or(u32::MAX);

        let total_bytes = buf.n.checked_mul(size_of::<f32>())?;
        let total_handle = buf.client.empty(total_bytes.max(4));
        let (bd_elems, bd_handle) = if collect_breakdown {
            let elems = TRACKING_REWARD_SLOTS.checked_mul(buf.n)?;
            let bytes = elems.checked_mul(size_of::<f32>())?;
            (elems, buf.client.empty(bytes.max(4)))
        } else {
            (1, buf.client.empty(4))
        };

        let blocks = n_u32.div_ceil(64);
        let nj = buf.nq - 7;
        // SAFETY: All device buffers are verified contiguous with exact element counts matching
        // the shape checks in `validate_and_extract`, and kernel threads guard `w < n`.
        unsafe {
            tracking_reward_fwd_kernel::launch(
                &buf.client,
                CubeCount::Static(blocks, 1, 1),
                CubeDim::new_1d(64),
                BufferArg::from_raw_parts(buf.xpos.handle, buf.n * buf.nb * 3),
                BufferArg::from_raw_parts(buf.xquat.handle, buf.n * buf.nb * 4),
                BufferArg::from_raw_parts(buf.cvel.handle, buf.n * buf.nb * 6),
                BufferArg::from_raw_parts(buf.subtree_com.handle, buf.n * buf.nb * 3),
                BufferArg::from_raw_parts(buf.qpos.handle, buf.n * buf.nq),
                BufferArg::from_raw_parts(buf.action.handle, buf.n * buf.na),
                BufferArg::from_raw_parts(buf.prev_action.handle, buf.n * buf.na),
                BufferArg::from_raw_parts(buf.ref_bodies_lib.handle, buf.f * buf.b * 13),
                BufferArg::from_raw_parts(buf.ref_qpos_lib.handle, buf.f * buf.nq),
                BufferArg::from_raw_parts(buf.frames.handle, buf.n),
                BufferArg::from_raw_parts(buf.clip_end.handle, buf.f),
                BufferArg::from_raw_parts(buf.mirrored_handle, buf.mirrored_len),
                BufferArg::from_raw_parts(buf.meta_i32.handle, buf.meta_i32_len),
                BufferArg::from_raw_parts(
                    buf.meta_f32.handle,
                    TRACKING_REWARD_HEADER_LEN + buf.k + 2 * nj,
                ),
                BufferArg::from_raw_parts(total_handle.clone(), buf.n),
                BufferArg::from_raw_parts(bd_handle.clone(), bd_elems),
                n_u32,
                nb_u32,
                b_u32,
                nq_u32,
                na_u32,
                k_u32,
                ti_u32,
                pi_u32,
                u32::from(dims.is_post_step),
                u32::from(collect_breakdown),
                buf.use_mirror,
            );
        }

        let total = wrap_f32(&buf.client, &buf.cube_device, [buf.n], total_handle);
        let breakdown = collect_breakdown.then(|| {
            wrap_f32(
                &buf.client,
                &buf.cube_device,
                [TRACKING_REWARD_SLOTS, buf.n],
                bd_handle,
            )
        });
        Some(TrackingRewardForwardOut { total, breakdown })
    }

    /// Fused single-kernel Metal analytical VJP for `sum(sanitize(reward) * d_reward)` with respect to
    /// `(xpos, xquat, cvel, subtree_com, qpos, action, prev_action)`.
    ///
    /// Returns `None` when tensors are not Metal `F32`/`I32` or dimensions do not match.
    pub fn tracking_reward_vjp(
        inputs: &TrackingRewardInputs<'_>,
        dims: &TrackingRewardDims,
        d_reward: &Tensor<1>,
    ) -> Option<TrackingRewardVjpOut> {
        let buf = validate_and_extract(inputs, dims)?;
        if d_reward.dims() != [buf.n] || d_reward.dtype() != DType::F32 {
            return None;
        }
        if d_reward.device().without_autodiff() != inputs.xpos.device().without_autodiff() {
            return None;
        }
        let d_rew_cube = into_contiguous(
            d_reward
                .clone()
                .without_autodiff()
                .try_into_primitive::<Wgpu>()
                .ok()?,
        );

        let n_u32 = u32::try_from(buf.n).ok()?;
        let nb_u32 = u32::try_from(buf.nb).ok()?;
        let b_u32 = u32::try_from(buf.b).ok()?;
        let nq_u32 = u32::try_from(buf.nq).ok()?;
        let na_u32 = u32::try_from(buf.na).ok()?;
        let k_u32 = u32::try_from(buf.k).ok()?;
        let ti_u32 = u32::try_from(dims.torso_tracked).ok()?;
        let pi_u32 = dims
            .pelvis_tracked
            .and_then(|pi| u32::try_from(pi).ok())
            .unwrap_or(u32::MAX);

        let alloc = |elems: usize| -> Option<cubecl::server::Handle> {
            let bytes = elems.checked_mul(size_of::<f32>())?;
            Some(buf.client.empty(bytes.max(4)))
        };

        let n_xpos = buf.n.checked_mul(buf.nb)?.checked_mul(3)?;
        let n_xquat = buf.n.checked_mul(buf.nb)?.checked_mul(4)?;
        let n_cvel = buf.n.checked_mul(buf.nb)?.checked_mul(6)?;
        let n_qpos = buf.n.checked_mul(buf.nq)?;
        let n_act = buf.n.checked_mul(buf.na)?;

        let h_d_xpos = alloc(n_xpos)?;
        let h_d_xquat = alloc(n_xquat)?;
        let h_d_cvel = alloc(n_cvel)?;
        let h_d_sub = alloc(n_xpos)?;
        let h_d_qpos = alloc(n_qpos)?;
        let h_d_act = alloc(n_act)?;
        let h_d_prev = alloc(n_act)?;

        let blocks = n_u32.div_ceil(64);
        let nj = buf.nq - 7;
        // SAFETY: All input and output device buffers are verified contiguous with exact element
        // counts, and each world thread writes exclusively to its own world slice (`w < n`).
        unsafe {
            tracking_reward_bwd_kernel::launch(
                &buf.client,
                CubeCount::Static(blocks, 1, 1),
                CubeDim::new_1d(64),
                BufferArg::from_raw_parts(buf.xpos.handle, n_xpos),
                BufferArg::from_raw_parts(buf.xquat.handle, n_xquat),
                BufferArg::from_raw_parts(buf.cvel.handle, n_cvel),
                BufferArg::from_raw_parts(buf.subtree_com.handle, n_xpos),
                BufferArg::from_raw_parts(buf.qpos.handle, n_qpos),
                BufferArg::from_raw_parts(buf.action.handle, n_act),
                BufferArg::from_raw_parts(buf.prev_action.handle, n_act),
                BufferArg::from_raw_parts(buf.ref_bodies_lib.handle, buf.f * buf.b * 13),
                BufferArg::from_raw_parts(buf.ref_qpos_lib.handle, buf.f * buf.nq),
                BufferArg::from_raw_parts(buf.frames.handle, buf.n),
                BufferArg::from_raw_parts(buf.clip_end.handle, buf.f),
                BufferArg::from_raw_parts(buf.mirrored_handle, buf.mirrored_len),
                BufferArg::from_raw_parts(buf.meta_i32.handle, buf.meta_i32_len),
                BufferArg::from_raw_parts(
                    buf.meta_f32.handle,
                    TRACKING_REWARD_HEADER_LEN + buf.k + 2 * nj,
                ),
                BufferArg::from_raw_parts(d_rew_cube.handle, buf.n),
                BufferArg::from_raw_parts(h_d_xpos.clone(), n_xpos),
                BufferArg::from_raw_parts(h_d_xquat.clone(), n_xquat),
                BufferArg::from_raw_parts(h_d_cvel.clone(), n_cvel),
                BufferArg::from_raw_parts(h_d_sub.clone(), n_xpos),
                BufferArg::from_raw_parts(h_d_qpos.clone(), n_qpos),
                BufferArg::from_raw_parts(h_d_act.clone(), n_act),
                BufferArg::from_raw_parts(h_d_prev.clone(), n_act),
                n_u32,
                nb_u32,
                b_u32,
                nq_u32,
                na_u32,
                k_u32,
                ti_u32,
                pi_u32,
                u32::from(dims.is_post_step),
                buf.use_mirror,
            );
        }

        Some(TrackingRewardVjpOut {
            d_xpos: wrap_f32(&buf.client, &buf.cube_device, [buf.n, buf.nb, 3], h_d_xpos),
            d_xquat: wrap_f32(&buf.client, &buf.cube_device, [buf.n, buf.nb, 4], h_d_xquat),
            d_cvel: wrap_f32(&buf.client, &buf.cube_device, [buf.n, buf.nb, 6], h_d_cvel),
            d_subtree_com: wrap_f32(&buf.client, &buf.cube_device, [buf.n, buf.nb, 3], h_d_sub),
            d_qpos: wrap_f32(&buf.client, &buf.cube_device, [buf.n, buf.nq], h_d_qpos),
            d_action: wrap_f32(&buf.client, &buf.cube_device, [buf.n, buf.na], h_d_act),
            d_prev_action: wrap_f32(&buf.client, &buf.cube_device, [buf.n, buf.na], h_d_prev),
        })
    }
} // mod metal

#[cfg(target_os = "macos")]
pub use metal::{tracking_reward_forward, tracking_reward_vjp};

#[cfg(not(target_os = "macos"))]
pub fn tracking_reward_forward(
    _: &TrackingRewardInputs<'_>,
    _: &TrackingRewardDims,
    _: bool,
) -> Option<TrackingRewardForwardOut> {
    None
}

#[cfg(not(target_os = "macos"))]
pub fn tracking_reward_vjp(
    _: &TrackingRewardInputs<'_>,
    _: &TrackingRewardDims,
    _: &Tensor<1>,
) -> Option<TrackingRewardVjpOut> {
    None
}
