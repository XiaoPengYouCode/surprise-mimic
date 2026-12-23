//! Fused CubeCL Metal forward, analytical VJP, and history-ring kernels for motion-tracking
//! observations (`"history"`, `"goal"`, `"critic"`).
//!
//! Replaces ~200+ eager Burn forward kernels per step, ~120+ Burn autodiff backward kernels
//! per `obs_vjp` step, and ~60 eager Burn history-gradient folding kernels per step with
//! single fused Metal dispatches.

#[cfg(target_os = "macos")]
use burn::backend::Wgpu;
use burn::tensor::{Bool, Int as BurnInt, Tensor};
#[cfg(target_os = "macos")]
use burn::tensor::{BoolStore, DType};
#[cfg(target_os = "macos")]
use burn_cubecl::{kernel::into_contiguous, tensor::CubeTensor};
#[cfg(target_os = "macos")]
use burn_dispatch::DispatchDevice;
#[cfg(target_os = "macos")]
use cubecl::Device as CubeDevice;
#[cfg(target_os = "macos")]
use cubecl::prelude::*;

/// Device-resident tensor inputs for fused motion-tracking observation forward evaluation.
pub struct TrackingObsInputs<'a> {
    pub qpos: &'a Tensor<2>,
    pub qvel: &'a Tensor<2>,
    pub previous: &'a Tensor<2>,
    pub bias: &'a Tensor<2>,
    pub com: &'a Tensor<2>,
    pub friction: &'a Tensor<1>,
    pub xpos: &'a Tensor<3>,
    pub xquat: &'a Tensor<3>,
    pub joint_offset: &'a Tensor<1>,
    pub ref_bodies_lib: &'a Tensor<3>,
    pub ref_qpos_lib: &'a Tensor<2>,
    pub ref_goal_lib: &'a Tensor<2>,
    pub frames: &'a Tensor<1, BurnInt>,
    pub clip_end: &'a Tensor<1, BurnInt>,
    /// Optional `[N, 2]` `U32` per-world Threefry key words (`cmd.noise_keys()`).
    pub noise_keys: Option<&'a Tensor<2, BurnInt>>,
    /// Optional `[N]` `I32` per-world sagittal mirror flags (`0` or `1`).
    pub mirrored: Option<&'a Tensor<1, BurnInt>>,
    /// Optional `[goal_ch]` `I32` goal-channel mirror permutation (required when `mirrored.is_some()`).
    pub mirror_goal_perm: Option<&'a Tensor<1, BurnInt>>,
    /// Optional `[goal_ch]` `F32` goal-channel mirror signs (required when `mirrored.is_some()`).
    pub mirror_goal_sign: Option<&'a Tensor<1>>,
    /// Optional `[goal_ch]` `F32` goal-channel mirror additive biases (required when `mirrored.is_some()`).
    pub mirror_goal_bias: Option<&'a Tensor<1>>,
}

/// Scalar configuration for fused motion-tracking observation forward evaluation.
#[derive(Clone, Copy, Debug)]
pub struct TrackingObsConfig {
    pub nj: usize,
    pub torso_body_id: usize,
    pub torso_tracked: usize,
    pub torso_mirror_tracked: usize,
    pub goal_knots: usize,
    pub goal_stride: usize,
    pub obs_key: [u32; 2],
    pub apply_train_noise: bool,
    pub sn_joint_pos: f32,
    pub sn_joint_vel_ang_vel: f32,
    pub sn_gravity: f32,
    pub sn_prev_action: f32,
    pub anchor_ori_noise: f32,
    pub want_history: bool,
    pub want_goal: bool,
    pub want_critic: bool,
}

/// Outputs produced by [`tracking_obs_forward`].
pub struct TrackingObsForwardOut {
    pub history: Option<Tensor<2>>,
    pub goal: Option<Tensor<2>>,
    pub critic: Option<Tensor<2>>,
}

/// Device-resident inputs for fused analytical observation VJP (`"history"` + `"goal"`).
pub struct TrackingObsVjpInputs<'a> {
    pub qpos: &'a Tensor<2>,
    /// Packed `[chain_len, 8]` f32 root-to-torso chain (`[qpos_idx, rw, rx, ry, rz, ax, ay, az]`).
    /// When `chain_len == 0` (`torso == root`), pass `None`.
    pub torso_chain: Option<&'a Tensor<2>>,
    pub ref_bodies_lib: &'a Tensor<3>,
    pub frames: &'a Tensor<1, BurnInt>,
    pub mirrored: Option<&'a Tensor<1, BurnInt>>,
    pub d_history: Option<&'a Tensor<2>>,
    pub d_goal: Option<&'a Tensor<2>>,
    pub nj: usize,
    pub torso_tracked: usize,
    pub torso_mirror_tracked: usize,
}

/// Exact analytical gradients returned by [`tracking_obs_vjp`].
///
/// The torso orientation gradient from `"goal"` is folded analytically through the short
/// root-to-torso kinematic chain straight into `d_qpos`, avoiding any full-body `kinematics_vjp`
/// call or `[N, nb, 4]` intermediate buffer in `obs_vjp`.
pub struct TrackingObsVjpOut {
    pub d_qpos: Tensor<2>,
    pub d_qvel: Tensor<2>,
    pub d_previous: Tensor<2>,
}

#[cfg(target_os = "macos")]
#[allow(clippy::assign_op_pattern)]
mod metal {
    use super::*;

    #[allow(
        clippy::manual_rotate,
        reason = "CubeCL expresses rotate-left with shifts"
    )]
    #[cube]
    fn tf_mix(a: u32, b: u32, #[comptime] rot: u32) -> (u32, u32) {
        let sum = a + b;
        (sum, ((b << rot) | (b >> (32u32 - rot))) ^ sum)
    }

    #[cube]
    fn threefry_child(k0: u32, k1: u32, idx: u32) -> (u32, u32) {
        let k2 = 0x1bd11bdau32 ^ k0 ^ k1;
        let mut a = k0;
        let mut b = k1 + idx;
        #[unroll]
        for round in 0..5u32 {
            if round % 2u32 == 0u32 {
                (a, b) = tf_mix(a, b, 13u32);
                (a, b) = tf_mix(a, b, 15u32);
                (a, b) = tf_mix(a, b, 26u32);
                (a, b) = tf_mix(a, b, 6u32);
            } else {
                (a, b) = tf_mix(a, b, 17u32);
                (a, b) = tf_mix(a, b, 29u32);
                (a, b) = tf_mix(a, b, 16u32);
                (a, b) = tf_mix(a, b, 24u32);
            }
            if round % 3u32 == 0u32 {
                a += k1;
                b += k2;
            } else if round % 3u32 == 1u32 {
                a += k2;
                b += k0;
            } else {
                a += k0;
                b += k1;
            }
            b += round + 1u32;
        }
        (a, b)
    }

    #[cube]
    fn threefry_sym_unit(k0: u32, k1: u32, idx: u32) -> f32 {
        let (a, b) = threefry_child(k0, k1, idx);
        let mantissa = (a ^ b) >> 9u32;
        f32::cast_from(mantissa) * (1.0f32 / 8388608.0f32) * 2.0f32 - 1.0f32
    }

    #[cube(launch)]
    #[allow(clippy::too_many_arguments)]
    fn tracking_obs_fwd_kernel(
        qpos: &[f32],
        qvel: &[f32],
        previous: &[f32],
        bias: &[f32],
        com: &[f32],
        friction: &[f32],
        xpos: &[f32],
        xquat: &[f32],
        joint_offset: &[f32],
        ref_bodies_lib: &[f32],
        ref_qpos_lib: &[f32],
        ref_goal_lib: &[f32],
        frames: &[i32],
        clip_end: &[i32],
        noise_keys: &[u32],
        mirrored: &[i32],
        mirror_goal_perm: &[i32],
        mirror_goal_sign: &[f32],
        mirror_goal_bias: &[f32],
        out_history: &mut [f32],
        out_goal: &mut [f32],
        out_critic: &mut [f32],
        n: u32,
        nb: u32,
        b_tracked: u32,
        nq: u32,
        nv: u32,
        nj: u32,
        goal_ch: u32,
        goal_knots: u32,
        goal_stride: u32,
        torso_body_id: u32,
        torso_tracked: u32,
        torso_mirror_tracked: u32,
        obs_k0: u32,
        obs_k1: u32,
        use_noise_keys: u32,
        use_mirror: u32,
        apply_proprio_noise: u32,
        apply_goal_noise: u32,
        sn_jpos: f32,
        sn_jvel: f32,
        sn_grav: f32,
        sn_prev: f32,
        anchor_ori_noise: f32,
        want_history: u32,
        want_goal: u32,
        want_critic: u32,
    ) {
        let w = ABSOLUTE_POS;
        if w >= n as usize {
            terminate!();
        }
        let nq_u = nq as usize;
        let nv_u = nv as usize;
        let nj_u = nj as usize;
        let nb_u = nb as usize;
        let b_u = b_tracked as usize;
        let gc_u = goal_ch as usize;
        let gk_u = goal_knots as usize;
        let gs_u = goal_stride as usize;
        let static_goal_dim = gk_u * gc_u;
        let proprio_dim = 3usize * nj_u + 6usize;
        let goal_dim = static_goal_dim + 6usize;
        let critic_dim = proprio_dim + goal_dim + 1usize + 3usize + 9usize + 1usize + nj_u + 3usize;

        let q_base = w * nq_u;
        let v_base = w * nv_u;
        let j_base = w * nj_u;
        let f = frames[w] as usize;
        let end_f = clip_end[f] as usize;

        // Derive Threefry keys lazily only when noise is enabled.
        let mut pk0 = 0u32;
        let mut pk1 = 0u32;
        let mut gk0 = 0u32;
        let mut gk1 = 0u32;
        if apply_goal_noise != 0u32 || (apply_proprio_noise != 0u32 && use_noise_keys == 0u32) {
            (gk0, gk1) = threefry_child(obs_k0, obs_k1, w as u32);
        }
        if apply_proprio_noise != 0u32 {
            if use_noise_keys != 0u32 {
                (pk0, pk1) = threefry_child(
                    noise_keys[w * 2usize],
                    noise_keys[w * 2usize + 1usize],
                    1u32,
                );
            } else {
                (pk0, pk1) = threefry_child(gk0, gk1, 1u32);
            }
        }

        // 1. Proprioceptive frame (`history` + `critic` leading block).
        if want_history != 0u32 || want_critic != 0u32 {
            let h_base = w * proprio_dim;
            let c_base = w * critic_dim;

            // Joint positions: qpos[7..7+nj] - offset + bias
            for j in 0..nj_u {
                let val = qpos[q_base + 7usize + j] - joint_offset[j] + bias[j_base + j];
                if want_history != 0u32 {
                    let mut hv = val;
                    if apply_proprio_noise != 0u32 && sn_jpos > 0.0f32 {
                        hv += threefry_sym_unit(pk0, pk1, j as u32) * sn_jpos;
                    }
                    out_history[h_base + j] = hv;
                }
                if want_critic != 0u32 {
                    out_critic[c_base + j] = val;
                }
            }

            // Joint velocities: qvel[6..6+nj] * 0.2
            for j in 0..nj_u {
                let val = qvel[v_base + 6usize + j] * 0.2f32;
                let ch = nj_u + j;
                if want_history != 0u32 {
                    let mut hv = val;
                    if apply_proprio_noise != 0u32 && sn_jvel > 0.0f32 {
                        hv += threefry_sym_unit(pk0, pk1, ch as u32) * sn_jvel;
                    }
                    out_history[h_base + ch] = hv;
                }
                if want_critic != 0u32 {
                    out_critic[c_base + ch] = val;
                }
            }

            // Root angular velocity: qvel[3..6] * 0.5
            let av_off = 2usize * nj_u;
            for k in 0..3usize {
                let val = qvel[v_base + 3usize + k] * 0.5f32;
                let ch = av_off + k;
                if want_history != 0u32 {
                    let mut hv = val;
                    if apply_proprio_noise != 0u32 && sn_jvel > 0.0f32 {
                        hv += threefry_sym_unit(pk0, pk1, ch as u32) * sn_jvel;
                    }
                    out_history[h_base + ch] = hv;
                }
                if want_critic != 0u32 {
                    out_critic[c_base + ch] = val;
                }
            }

            // Projected gravity: rotate(conj(q_root), (0, 0, -1))
            let qw = qpos[q_base + 3usize];
            let qx = qpos[q_base + 4usize];
            let qy = qpos[q_base + 5usize];
            let qz = qpos[q_base + 6usize];
            let g0 = 2.0f32 * (qw * qy - qx * qz);
            let g1 = -2.0f32 * (qw * qx + qy * qz);
            let g2 = 2.0f32 * (qx * qx + qy * qy) - 1.0f32;
            let g_off = av_off + 3usize;
            if want_history != 0u32 {
                let mut hg0 = g0;
                let mut hg1 = g1;
                let mut hg2 = g2;
                if apply_proprio_noise != 0u32 && sn_grav > 0.0f32 {
                    hg0 += threefry_sym_unit(pk0, pk1, g_off as u32) * sn_grav;
                    hg1 += threefry_sym_unit(pk0, pk1, (g_off + 1usize) as u32) * sn_grav;
                    hg2 += threefry_sym_unit(pk0, pk1, (g_off + 2usize) as u32) * sn_grav;
                }
                out_history[h_base + g_off] = hg0;
                out_history[h_base + g_off + 1usize] = hg1;
                out_history[h_base + g_off + 2usize] = hg2;
            }
            if want_critic != 0u32 {
                out_critic[c_base + g_off] = g0;
                out_critic[c_base + g_off + 1usize] = g1;
                out_critic[c_base + g_off + 2usize] = g2;
            }

            // Previous action
            let prev_off = g_off + 3usize;
            for j in 0..nj_u {
                let val = previous[j_base + j];
                let ch = prev_off + j;
                if want_history != 0u32 {
                    let mut hv = val;
                    if apply_proprio_noise != 0u32 && sn_prev > 0.0f32 {
                        hv += threefry_sym_unit(pk0, pk1, ch as u32) * sn_prev;
                    }
                    out_history[h_base + ch] = hv;
                }
                if want_critic != 0u32 {
                    out_critic[c_base + ch] = val;
                }
            }
        }

        // 2. Goal + torso anchor (`goal` + `critic`).
        if want_goal != 0u32 || want_critic != 0u32 {
            let g_base = w * goal_dim;
            let c_base = w * critic_dim;
            let c_goal_base = c_base + proprio_dim;

            // Static 4-knot reference goal window
            let mir = use_mirror != 0u32 && mirrored[w] != 0i32;
            for knot in 0..gk_u {
                let mut fk = f + knot * gs_u;
                if fk > end_f {
                    fk = end_f;
                }
                let src = fk * gc_u;
                let dst_off = knot * gc_u;
                for c in 0..gc_u {
                    let val = if mir {
                        let sc = mirror_goal_perm[c] as usize;
                        ref_goal_lib[src + sc] * mirror_goal_sign[c] + mirror_goal_bias[c]
                    } else {
                        ref_goal_lib[src + c]
                    };
                    if want_goal != 0u32 {
                        out_goal[g_base + dst_off + c] = val;
                    }
                    if want_critic != 0u32 {
                        out_critic[c_goal_base + dst_off + c] = val;
                    }
                }
            }

            // Torso pose & reference torso pose
            let tb_u = torso_body_id as usize;
            let tt_u = if mir {
                torso_mirror_tracked as usize
            } else {
                torso_tracked as usize
            };
            let tq_at = (w * nb_u + tb_u) * 4usize;
            let tw = xquat[tq_at];
            let tx = xquat[tq_at + 1usize];
            let ty = xquat[tq_at + 2usize];
            let tz = xquat[tq_at + 3usize];
            let rb_at = (f * b_u + tt_u) * 13usize;
            let rw = ref_bodies_lib[rb_at + 3usize];
            let rx_raw = ref_bodies_lib[rb_at + 4usize];
            let ry = ref_bodies_lib[rb_at + 5usize];
            let rz_raw = ref_bodies_lib[rb_at + 6usize];
            let rx = if mir { 0.0f32 - rx_raw } else { rx_raw };
            let rz = if mir { 0.0f32 - rz_raw } else { rz_raw };

            // inv = conj(q_torso) = (tw, -tx, -ty, -tz); e = multiply(inv, q_ref)
            let iw = tw;
            let ix = -tx;
            let iy = -ty;
            let iz = -tz;
            let ew = iw * rw - (ix * rx + iy * ry + iz * rz);
            let ex = iw * rx + rw * ix + (iy * rz - iz * ry);
            let ey = iw * ry + rw * iy + (iz * rx - ix * rz);
            let ez = iw * rz + rw * iz + (ix * ry - iy * rx);

            // columns(e) = [rotate(e, (1,0,0)), rotate(e, (0,1,0))]
            let o0 = 1.0f32 - 2.0f32 * (ey * ey + ez * ez);
            let o1 = 2.0f32 * (ew * ez + ex * ey);
            let o2 = 2.0f32 * (ex * ez - ew * ey);
            let o3 = 2.0f32 * (ex * ey - ew * ez);
            let o4 = 1.0f32 - 2.0f32 * (ex * ex + ez * ez);
            let o5 = 2.0f32 * (ew * ex + ey * ez);

            if want_goal != 0u32 {
                let mut go0 = o0;
                let mut go1 = o1;
                let mut go2 = o2;
                let mut go3 = o3;
                let mut go4 = o4;
                let mut go5 = o5;
                if apply_goal_noise != 0u32 {
                    go0 += threefry_sym_unit(gk0, gk1, 0u32) * anchor_ori_noise;
                    go1 += threefry_sym_unit(gk0, gk1, 1u32) * anchor_ori_noise;
                    go2 += threefry_sym_unit(gk0, gk1, 2u32) * anchor_ori_noise;
                    go3 += threefry_sym_unit(gk0, gk1, 3u32) * anchor_ori_noise;
                    go4 += threefry_sym_unit(gk0, gk1, 4u32) * anchor_ori_noise;
                    go5 += threefry_sym_unit(gk0, gk1, 5u32) * anchor_ori_noise;
                }
                let og = g_base + static_goal_dim;
                out_goal[og] = go0;
                out_goal[og + 1usize] = go1;
                out_goal[og + 2usize] = go2;
                out_goal[og + 3usize] = go3;
                out_goal[og + 4usize] = go4;
                out_goal[og + 5usize] = go5;
            }

            if want_critic != 0u32 {
                // Critic goal trailing 6D orientation (clean, no anchor_ori_noise)
                let cg = c_goal_base + static_goal_dim;
                out_critic[cg] = o0;
                out_critic[cg + 1usize] = o1;
                out_critic[cg + 2usize] = o2;
                out_critic[cg + 3usize] = o3;
                out_critic[cg + 4usize] = o4;
                out_critic[cg + 5usize] = o5;

                // Critic tail after [proprio, goal]:
                let mut cur = c_base + proprio_dim + goal_dim;

                // 1. Root z height error: qpos[2] - ref_qpos[f, 2]
                out_critic[cur] = qpos[q_base + 2usize] - ref_qpos_lib[f * nq_u + 2usize];
                cur += 1usize;

                // 2. Yaw-frame root linear velocity: rotate(conj(yaw(q_root)), qvel[0..3])
                let qw = qpos[q_base + 3usize];
                let qx = qpos[q_base + 4usize];
                let qy = qpos[q_base + 5usize];
                let qz = qpos[q_base + 6usize];
                let ya = (qw * qz + qx * qy) * 2.0f32;
                let yb = (qy * qy + qz * qz) * (-2.0f32) + 1.0f32;
                let yn = max(ya * ya + yb * yb, 1e-40f32).sqrt();
                let real = if yb >= 0.0f32 { yn + yb } else { ya };
                let imag = if yb >= 0.0f32 { ya } else { yn - yb };
                let ynorm = max(real * real + imag * imag, 1e-40f32).sqrt();
                let yw = real / ynorm;
                let yz = -imag / ynorm; // conj(yaw)
                let vx = qvel[v_base];
                let vy = qvel[v_base + 1usize];
                let vz = qvel[v_base + 2usize];
                let tx_y = -2.0f32 * yz * vy;
                let ty_y = 2.0f32 * yz * vx;
                out_critic[cur] = vx + yw * tx_y - yz * ty_y;
                out_critic[cur + 1usize] = vy + yw * ty_y + yz * tx_y;
                out_critic[cur + 2usize] = vz;
                cur += 3usize;

                // 3. Full torso-frame anchor: [rel_pos(3), ori_6d(6)]
                let tp_at = (w * nb_u + tb_u) * 3usize;
                let ref_py_raw = ref_bodies_lib[rb_at + 1usize];
                let ref_py = if mir { 0.0f32 - ref_py_raw } else { ref_py_raw };
                let dx = ref_bodies_lib[rb_at] - xpos[tp_at];
                let dy = ref_py - xpos[tp_at + 1usize];
                let dz = ref_bodies_lib[rb_at + 2usize] - xpos[tp_at + 2usize];
                let rtx = 2.0f32 * (iy * dz - iz * dy);
                let rty = 2.0f32 * (iz * dx - ix * dz);
                let rtz = 2.0f32 * (ix * dy - iy * dx);
                out_critic[cur] = dx + iw * rtx + (iy * rtz - iz * rty);
                out_critic[cur + 1usize] = dy + iw * rty + (iz * rtx - ix * rtz);
                out_critic[cur + 2usize] = dz + iw * rtz + (ix * rty - iy * rtx);
                out_critic[cur + 3usize] = o0;
                out_critic[cur + 4usize] = o1;
                out_critic[cur + 5usize] = o2;
                out_critic[cur + 6usize] = o3;
                out_critic[cur + 7usize] = o4;
                out_critic[cur + 8usize] = o5;
                cur += 9usize;

                // 4. Normalized friction: (friction - 0.75) / 0.45
                out_critic[cur] = (friction[w] - 0.75f32) / 0.45f32;
                cur += 1usize;

                // 5. Scaled encoder bias: bias * 100.0
                for j in 0..nj_u {
                    out_critic[cur + j] = bias[j_base + j] * 100.0f32;
                }
                cur += nj_u;

                // 6. Scaled CoM offset: com * 20.0
                let com_at = w * 3usize;
                out_critic[cur] = com[com_at] * 20.0f32;
                out_critic[cur + 1usize] = com[com_at + 1usize] * 20.0f32;
                out_critic[cur + 2usize] = com[com_at + 2usize] * 20.0f32;
            }
        }
    }

    #[cube]
    fn qmul(
        aw: f32,
        ax: f32,
        ay: f32,
        az: f32,
        bw: f32,
        bx: f32,
        by: f32,
        bz: f32,
    ) -> (f32, f32, f32, f32) {
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        )
    }

    #[cube(launch)]
    #[allow(clippy::too_many_arguments)]
    fn tracking_obs_vjp_kernel(
        qpos: &[f32],
        torso_chain: &[f32],
        ref_bodies_lib: &[f32],
        frames: &[i32],
        mirrored: &[i32],
        d_history: &[f32],
        d_goal: &[f32],
        out_dqpos: &mut [f32],
        out_dqvel: &mut [f32],
        out_dprev: &mut [f32],
        n: u32,
        chain_len: u32,
        b_tracked: u32,
        nq: u32,
        nv: u32,
        nj: u32,
        goal_dim: u32,
        torso_tracked: u32,
        torso_mirror_tracked: u32,
        has_history: u32,
        has_goal: u32,
        use_mirror: u32,
    ) {
        let w = ABSOLUTE_POS;
        if w >= n as usize {
            terminate!();
        }
        let nq_u = nq as usize;
        let nv_u = nv as usize;
        let nj_u = nj as usize;
        let cl_u = chain_len as usize;
        let b_u = b_tracked as usize;
        let gd_u = goal_dim as usize;
        let proprio_dim = 3usize * nj_u + 6usize;

        let q_base = w * nq_u;
        let v_base = w * nv_u;
        let j_base = w * nj_u;

        // Zero root position (0..3) and linear velocity (0..3) always.
        out_dqpos[q_base] = 0.0f32;
        out_dqpos[q_base + 1usize] = 0.0f32;
        out_dqpos[q_base + 2usize] = 0.0f32;
        out_dqvel[v_base] = 0.0f32;
        out_dqvel[v_base + 1usize] = 0.0f32;
        out_dqvel[v_base + 2usize] = 0.0f32;

        if has_history != 0u32 {
            let h_base = w * proprio_dim;

            // d_qpos[3..7] from gravity(qpos[3..7])
            let qw = qpos[q_base + 3usize];
            let qx = qpos[q_base + 4usize];
            let qy = qpos[q_base + 5usize];
            let qz = qpos[q_base + 6usize];
            let g_off = h_base + 2usize * nj_u + 3usize;
            let gx = d_history[g_off];
            let gy = d_history[g_off + 1usize];
            let gz = d_history[g_off + 2usize];
            out_dqpos[q_base + 3usize] = 2.0f32 * (qy * gx - qx * gy);
            out_dqpos[q_base + 4usize] = -2.0f32 * qz * gx - 2.0f32 * qw * gy + 4.0f32 * qx * gz;
            out_dqpos[q_base + 5usize] = 2.0f32 * qw * gx - 2.0f32 * qz * gy + 4.0f32 * qy * gz;
            out_dqpos[q_base + 6usize] = -2.0f32 * (qx * gx + qy * gy);

            // d_qpos[7..7+nj] = d_history[0..nj]
            // d_qvel[6..6+nj] = 0.2 * d_history[nj..2*nj]
            // d_prev[0..nj]   = d_history[2*nj+6..3*nj+6]
            let prev_off = h_base + 2usize * nj_u + 6usize;
            for j in 0..nj_u {
                out_dqpos[q_base + 7usize + j] = d_history[h_base + j];
                out_dqvel[v_base + 6usize + j] = d_history[h_base + nj_u + j] * 0.2f32;
                out_dprev[j_base + j] = d_history[prev_off + j];
            }

            // d_qvel[3..6] = 0.5 * d_history[2*nj..2*nj+3]
            let av_off = h_base + 2usize * nj_u;
            out_dqvel[v_base + 3usize] = d_history[av_off] * 0.5f32;
            out_dqvel[v_base + 4usize] = d_history[av_off + 1usize] * 0.5f32;
            out_dqvel[v_base + 5usize] = d_history[av_off + 2usize] * 0.5f32;
        } else {
            out_dqpos[q_base + 3usize] = 0.0f32;
            out_dqpos[q_base + 4usize] = 0.0f32;
            out_dqpos[q_base + 5usize] = 0.0f32;
            out_dqpos[q_base + 6usize] = 0.0f32;
            out_dqvel[v_base + 3usize] = 0.0f32;
            out_dqvel[v_base + 4usize] = 0.0f32;
            out_dqvel[v_base + 5usize] = 0.0f32;
            for j in 0..nj_u {
                out_dqpos[q_base + 7usize + j] = 0.0f32;
                out_dqvel[v_base + 6usize + j] = 0.0f32;
                out_dprev[j_base + j] = 0.0f32;
            }
        }

        if has_goal != 0u32 {
            // 1. Forward walk along the short root-to-torso chain to compute exact `torso_quat`.
            let raw_w = qpos[q_base + 3usize];
            let raw_x = qpos[q_base + 4usize];
            let raw_y = qpos[q_base + 5usize];
            let raw_z = qpos[q_base + 6usize];
            let r_norm_sq = raw_w * raw_w + raw_x * raw_x + raw_y * raw_y + raw_z * raw_z;
            let inv_r_norm = 1.0f32 / f32::sqrt(f32::max(r_norm_sq, 1.0e-40f32));
            let q0w = raw_w * inv_r_norm;
            let q0x = raw_x * inv_r_norm;
            let q0y = raw_y * inv_r_norm;
            let q0z = raw_z * inv_r_norm;

            let mut cw = q0w;
            let mut cx = q0x;
            let mut cy = q0y;
            let mut cz = q0z;
            for k in 0..cl_u {
                let c_off = k * 8usize;
                let q_idx = torso_chain[c_off] as usize;
                let rot_w = torso_chain[c_off + 1usize];
                let rot_x = torso_chain[c_off + 2usize];
                let rot_y = torso_chain[c_off + 3usize];
                let rot_z = torso_chain[c_off + 4usize];
                let ax = torso_chain[c_off + 5usize];
                let ay = torso_chain[c_off + 6usize];
                let az = torso_chain[c_off + 7usize];
                let (sw, sx, sy, sz) = qmul(cw, cx, cy, cz, rot_w, rot_x, rot_y, rot_z);
                let half = 0.5f32 * qpos[q_base + q_idx];
                let ch = f32::cos(half);
                let sh = f32::sin(half);
                (cw, cx, cy, cz) = qmul(sw, sx, sy, sz, ch, sh * ax, sh * ay, sh * az);
            }

            // 2. Cotangent of `anchor_ori_6d = columns(conj(torso_quat) * ref_torso_quat)`.
            let mir = use_mirror != 0u32 && mirrored[w] != 0i32;
            let tt_u = if mir {
                torso_mirror_tracked as usize
            } else {
                torso_tracked as usize
            };

            let f = frames[w] as usize;
            let rb_at = (f * b_u + tt_u) * 13usize;
            let rw = ref_bodies_lib[rb_at + 3usize];
            let rx_raw = ref_bodies_lib[rb_at + 4usize];
            let ry = ref_bodies_lib[rb_at + 5usize];
            let rz_raw = ref_bodies_lib[rb_at + 6usize];
            let rx = if mir { 0.0f32 - rx_raw } else { rx_raw };
            let rz = if mir { 0.0f32 - rz_raw } else { rz_raw };

            let iw = cw;
            let ix = -cx;
            let iy = -cy;
            let iz = -cz;
            let ew = iw * rw - (ix * rx + iy * ry + iz * rz);
            let ex = iw * rx + rw * ix + (iy * rz - iz * ry);
            let ey = iw * ry + rw * iy + (iz * rx - ix * rz);
            let ez = iw * rz + rw * iz + (ix * ry - iy * rx);

            let dg_at = w * gd_u + (gd_u - 6usize);
            let a0 = d_goal[dg_at];
            let a1 = d_goal[dg_at + 1usize];
            let a2 = d_goal[dg_at + 2usize];
            let b0 = d_goal[dg_at + 3usize];
            let b1 = d_goal[dg_at + 4usize];
            let b2 = d_goal[dg_at + 5usize];

            let dew = 2.0f32 * ez * a1 - 2.0f32 * ey * a2 - 2.0f32 * ez * b0 + 2.0f32 * ex * b2;
            let dex = 2.0f32 * ey * a1 + 2.0f32 * ez * a2 + 2.0f32 * ey * b0 - 4.0f32 * ex * b1
                + 2.0f32 * ew * b2;
            let dey = -4.0f32 * ey * a0 + 2.0f32 * ex * a1 - 2.0f32 * ew * a2
                + 2.0f32 * ex * b0
                + 2.0f32 * ez * b2;
            let dez = -4.0f32 * ez * a0 + 2.0f32 * ew * a1 + 2.0f32 * ex * a2
                - 2.0f32 * ew * b0
                - 4.0f32 * ez * b1
                + 2.0f32 * ey * b2;

            let mut dqw = rw * dew + rx * dex + ry * dey + rz * dez;
            let mut dqx = -(-rx * dew + rw * dex - rz * dey + ry * dez);
            let mut dqy = -(-ry * dew + rz * dex + rw * dey - rx * dez);
            let mut dqz = -(-rz * dew - ry * dex + rx * dey + rw * dez);

            // 3. Reverse walk along the root-to-torso chain using exact unit-quaternion inverses.
            for step in 0..cl_u {
                let k = cl_u - 1usize - step;
                let c_off = k * 8usize;
                let q_idx = torso_chain[c_off] as usize;
                let rot_w = torso_chain[c_off + 1usize];
                let rot_x = torso_chain[c_off + 2usize];
                let rot_y = torso_chain[c_off + 3usize];
                let rot_z = torso_chain[c_off + 4usize];
                let ax = torso_chain[c_off + 5usize];
                let ay = torso_chain[c_off + 6usize];
                let az = torso_chain[c_off + 7usize];

                let half = 0.5f32 * qpos[q_base + q_idx];
                let ch = f32::cos(half);
                let sh = f32::sin(half);
                let lx = sh * ax;
                let ly = sh * ay;
                let lz = sh * az;

                // Recover `s_k = q_{k+1} * conj(l_k)` and pull `dq` into `angle_k` and `q_k`.
                let (sw, sx, sy, sz) = qmul(cw, cx, cy, cz, ch, -lx, -ly, -lz);
                let (dlw, dlx, dly, dlz) = qmul(sw, -sx, -sy, -sz, dqw, dqx, dqy, dqz);
                let d_angle = 0.5f32 * (-sh * dlw + ch * (dlx * ax + dly * ay + dlz * az));
                out_dqpos[q_base + q_idx] += d_angle;

                let (dsw, dsx, dsy, dsz) = qmul(dqw, dqx, dqy, dqz, ch, -lx, -ly, -lz);
                (dqw, dqx, dqy, dqz) = qmul(dsw, dsx, dsy, dsz, rot_w, -rot_x, -rot_y, -rot_z);
                (cw, cx, cy, cz) = qmul(sw, sx, sy, sz, rot_w, -rot_x, -rot_y, -rot_z);
            }

            // 4. Root quaternion normalization VJP: `(dq - q0 * dot(dq, q0)) / ||q_raw||`.
            let q_dot = q0w * dqw + q0x * dqx + q0y * dqy + q0z * dqz;
            out_dqpos[q_base + 3usize] += (dqw - q0w * q_dot) * inv_r_norm;
            out_dqpos[q_base + 4usize] += (dqx - q0x * q_dot) * inv_r_norm;
            out_dqpos[q_base + 5usize] += (dqy - q0y * q_dot) * inv_r_norm;
            out_dqpos[q_base + 6usize] += (dqz - q0z * q_dot) * inv_r_norm;
        }
    }

    /// Single-dispatch shift-left + append kernel for contiguous `[N, L * D]` observation history.
    #[cube(launch)]
    fn obs_history_shift_push_kernel(
        stacked: &[f32],
        frame: &[f32],
        out: &mut [f32],
        n: u32,
        total_dim: u32,
        frame_dim: u32,
    ) {
        let idx = ABSOLUTE_POS;
        let n_u = n as usize;
        let td = total_dim as usize;
        if idx >= n_u * td {
            terminate!();
        }
        let fd = frame_dim as usize;
        let w = idx / td;
        let c = idx - w * td;
        let shift_limit = td - fd;
        if c < shift_limit {
            out[idx] = stacked[w * td + c + fd];
        } else {
            out[idx] = frame[w * fd + (c - shift_limit)];
        }
    }

    /// Single-dispatch history-gradient folder for BPTT `obs_vjp` (`history_len = L > 1`).
    ///
    /// Replaces ~60 eager Burn kernels per step (`split`, 27× `add`, `splice`, 9× `mask_rows_zero`).
    #[cube(launch)]
    #[allow(clippy::too_many_arguments)]
    fn fold_history_grad_kernel<B: Int>(
        incoming: &[f32],
        pending: &[f32],
        was_reset: &[B],
        out_d_frame: &mut [f32],
        out_next_pending: &mut [f32],
        n: u32,
        history_len: u32,
        frame_dim: u32,
        has_incoming: u32,
        has_pending: u32,
        has_reset: u32,
    ) {
        let idx = ABSOLUTE_POS;
        let n_u = n as usize;
        let fd = frame_dim as usize;
        if idx >= n_u * fd {
            terminate!();
        }
        let w = idx / fd;
        let c = idx - w * fd;
        let l = history_len as usize;
        let slots = l - 1usize;
        let inc_row = w * l * fd;
        let pend_row = w * slots * fd;

        let mut is_reset = false;
        if has_reset != 0u32 {
            is_reset = was_reset[w] != B::new(0);
        }

        if is_reset {
            let mut sum = 0.0f32;
            if has_incoming != 0u32 {
                for k in 0..l {
                    sum += incoming[inc_row + k * fd + c];
                }
            }
            if has_pending != 0u32 {
                for k in 0..slots {
                    sum += pending[pend_row + k * fd + c];
                }
            }
            out_d_frame[idx] = sum;
            for k in 0..slots {
                out_next_pending[pend_row + k * fd + c] = 0.0f32;
            }
        } else {
            let mut df = 0.0f32;
            if has_incoming != 0u32 {
                df += incoming[inc_row + slots * fd + c];
            }
            if has_pending != 0u32 {
                df += pending[pend_row + (slots - 1usize) * fd + c];
            }
            out_d_frame[idx] = df;

            for k in 0..slots {
                let mut v = 0.0f32;
                if has_incoming != 0u32 {
                    v += incoming[inc_row + k * fd + c];
                }
                if has_pending != 0u32 && k > 0usize {
                    v += pending[pend_row + (k - 1usize) * fd + c];
                }
                out_next_pending[pend_row + k * fd + c] = v;
            }
        }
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

    fn to_f32<const D: usize>(t: &Tensor<D>) -> Option<CubeTensor> {
        if t.dtype() != DType::F32 {
            return None;
        }
        t.clone()
            .without_autodiff()
            .try_into_primitive::<Wgpu>()
            .ok()
            .map(into_contiguous)
    }

    fn to_i32<const D: usize>(t: &Tensor<D, BurnInt>) -> Option<CubeTensor> {
        if t.dtype() != DType::I32 {
            return None;
        }
        t.clone()
            .try_into_primitive::<Wgpu>()
            .ok()
            .map(into_contiguous)
    }

    fn to_u32<const D: usize>(t: &Tensor<D, BurnInt>) -> Option<CubeTensor> {
        if t.dtype() != DType::U32 {
            return None;
        }
        t.clone()
            .try_into_primitive::<Wgpu>()
            .ok()
            .map(into_contiguous)
    }

    pub fn forward(
        inputs: &TrackingObsInputs<'_>,
        cfg: &TrackingObsConfig,
    ) -> Option<TrackingObsForwardOut> {
        if !cfg.want_history && !cfg.want_goal && !cfg.want_critic {
            return Some(TrackingObsForwardOut {
                history: None,
                goal: None,
                critic: None,
            });
        }
        // Never silently strip Burn autodiff tracking if a caller passes tracked leaves.
        if inputs.qpos.is_tracked()
            || inputs.qvel.is_tracked()
            || inputs.previous.is_tracked()
            || inputs.bias.is_tracked()
            || inputs.com.is_tracked()
            || inputs.friction.is_tracked()
            || inputs.xpos.is_tracked()
            || inputs.xquat.is_tracked()
        {
            return None;
        }

        let [n, nq] = inputs.qpos.dims();
        let [n_v, nv] = inputs.qvel.dims();
        let [n_p, na] = inputs.previous.dims();
        let [n_b, nb_bias] = inputs.bias.dims();
        let [n_c, c3] = inputs.com.dims();
        let [n_f] = inputs.friction.dims();
        let [n_xp, nb, p3] = inputs.xpos.dims();
        let [n_xq, nb_q, q4] = inputs.xquat.dims();
        let [off_len] = inputs.joint_offset.dims();
        let [f_len, b_tracked, b13] = inputs.ref_bodies_lib.dims();
        let [f_q, nq_ref] = inputs.ref_qpos_lib.dims();
        let [f_g, goal_ch] = inputs.ref_goal_lib.dims();
        let [n_fr] = inputs.frames.dims();
        let [f_ce] = inputs.clip_end.dims();

        let nj = cfg.nj;
        if n == 0
            || nj == 0
            || nq != 7 + nj
            || nv != 6 + nj
            || n_v != n
            || n_p != n
            || na != nj
            || n_b != n
            || nb_bias != nj
            || n_c != n
            || c3 != 3
            || n_f != n
            || n_xp != n
            || p3 != 3
            || n_xq != n
            || nb_q != nb
            || q4 != 4
            || off_len != nj
            || cfg.torso_body_id >= nb
            || cfg.torso_tracked >= b_tracked
            || b13 != 13
            || f_len == 0
            || f_q != f_len
            || nq_ref != nq
            || f_g != f_len
            || goal_ch == 0
            || cfg.goal_knots == 0
            || n_fr != n
            || f_ce != f_len
        {
            return None;
        }

        let device = inputs.qpos.device().without_autodiff();
        let DispatchDevice::Cube(cube_device @ CubeDevice::Metal(_)) = device.as_dispatch() else {
            return None;
        };
        if inputs.qvel.device().without_autodiff() != device
            || inputs.previous.device().without_autodiff() != device
            || inputs.bias.device().without_autodiff() != device
            || inputs.com.device().without_autodiff() != device
            || inputs.friction.device().without_autodiff() != device
            || inputs.xpos.device().without_autodiff() != device
            || inputs.xquat.device().without_autodiff() != device
            || inputs.joint_offset.device().without_autodiff() != device
            || inputs.ref_bodies_lib.device().without_autodiff() != device
            || inputs.ref_qpos_lib.device().without_autodiff() != device
            || inputs.ref_goal_lib.device().without_autodiff() != device
            || inputs.frames.device().without_autodiff() != device
            || inputs.clip_end.device().without_autodiff() != device
        {
            return None;
        }

        let qpos_c = to_f32(inputs.qpos)?;
        let client = qpos_c.client.clone();
        let qvel_c = to_f32(inputs.qvel)?;
        let prev_c = to_f32(inputs.previous)?;
        let bias_c = to_f32(inputs.bias)?;
        let com_c = to_f32(inputs.com)?;
        let fric_c = to_f32(inputs.friction)?;
        let xpos_c = to_f32(inputs.xpos)?;
        let xquat_c = to_f32(inputs.xquat)?;
        let off_c = to_f32(inputs.joint_offset)?;
        let rb_c = to_f32(inputs.ref_bodies_lib)?;
        let rq_c = to_f32(inputs.ref_qpos_lib)?;
        let rg_c = to_f32(inputs.ref_goal_lib)?;
        let fr_c = to_i32(inputs.frames)?;
        let ce_c = to_i32(inputs.clip_end)?;

        let apply_proprio_noise = cfg.apply_train_noise
            && (cfg.sn_joint_pos > 0.0
                || cfg.sn_joint_vel_ang_vel > 0.0
                || cfg.sn_gravity > 0.0
                || cfg.sn_prev_action > 0.0);
        let apply_goal_noise = cfg.apply_train_noise && cfg.anchor_ori_noise > 0.0;

        let (use_noise_keys, nk_handle, nk_len) = if apply_proprio_noise
            && let Some(nk) = inputs.noise_keys
            && nk.dims() == [n, 2]
            && nk.device().without_autodiff() == device
            && let Some(nk_c) = to_u32(nk)
        {
            (1u32, nk_c.handle, n * 2)
        } else {
            (0u32, fr_c.handle.clone(), 1usize)
        };

        let (
            use_mirror,
            mir_handle,
            mir_len,
            mgp_handle,
            mgp_len,
            mgs_handle,
            mgs_len,
            mgb_handle,
            mgb_len,
        ) = if let Some(mir) = inputs.mirrored {
            let perm = inputs.mirror_goal_perm?;
            let sign = inputs.mirror_goal_sign?;
            let bias = inputs.mirror_goal_bias?;
            if mir.dims() != [n]
                || perm.dims() != [goal_ch]
                || sign.dims() != [goal_ch]
                || bias.dims() != [goal_ch]
                || cfg.torso_mirror_tracked >= b_tracked
                || mir.device().without_autodiff() != device
                || perm.device().without_autodiff() != device
                || sign.device().without_autodiff() != device
                || bias.device().without_autodiff() != device
            {
                return None;
            }
            let mir_c = to_i32(mir)?;
            let perm_c = to_i32(perm)?;
            let sign_c = to_f32(sign)?;
            let bias_c = to_f32(bias)?;
            (
                1u32,
                mir_c.handle,
                n,
                perm_c.handle,
                goal_ch,
                sign_c.handle,
                goal_ch,
                bias_c.handle,
                goal_ch,
            )
        } else {
            (
                0u32,
                fr_c.handle.clone(),
                1usize,
                fr_c.handle.clone(),
                1usize,
                qpos_c.handle.clone(),
                1usize,
                qpos_c.handle.clone(),
                1usize,
            )
        };

        let proprio_dim = 3 * nj + 6;
        let goal_dim = cfg.goal_knots * goal_ch + 6;
        let critic_dim = proprio_dim + goal_dim + 1 + 3 + 9 + 1 + nj + 3;

        let alloc_f32 = |want: bool, cols: usize| -> Option<(usize, cubecl::server::Handle)> {
            if want {
                let elems = n.checked_mul(cols)?;
                let bytes = elems.checked_mul(size_of::<f32>())?;
                Some((elems, client.empty(bytes.max(4))))
            } else {
                Some((1, client.empty(4)))
            }
        };

        let (h_elems, h_handle) = alloc_f32(cfg.want_history, proprio_dim)?;
        let (g_elems, g_handle) = alloc_f32(cfg.want_goal, goal_dim)?;
        let (c_elems, c_handle) = alloc_f32(cfg.want_critic, critic_dim)?;

        let n_u32 = u32::try_from(n).ok()?;
        let blocks = n_u32.div_ceil(64);
        // SAFETY: All buffers are verified contiguous with exact element lengths matching
        // kernel indexing, and every thread guards `w < n`.
        unsafe {
            tracking_obs_fwd_kernel::launch(
                &client,
                CubeCount::Static(blocks, 1, 1),
                CubeDim::new_1d(64),
                BufferArg::from_raw_parts(qpos_c.handle, n * nq),
                BufferArg::from_raw_parts(qvel_c.handle, n * nv),
                BufferArg::from_raw_parts(prev_c.handle, n * nj),
                BufferArg::from_raw_parts(bias_c.handle, n * nj),
                BufferArg::from_raw_parts(com_c.handle, n * 3),
                BufferArg::from_raw_parts(fric_c.handle, n),
                BufferArg::from_raw_parts(xpos_c.handle, n * nb * 3),
                BufferArg::from_raw_parts(xquat_c.handle, n * nb * 4),
                BufferArg::from_raw_parts(off_c.handle, nj),
                BufferArg::from_raw_parts(rb_c.handle, f_len * b_tracked * 13),
                BufferArg::from_raw_parts(rq_c.handle, f_len * nq),
                BufferArg::from_raw_parts(rg_c.handle, f_len * goal_ch),
                BufferArg::from_raw_parts(fr_c.handle, n),
                BufferArg::from_raw_parts(ce_c.handle, f_len),
                BufferArg::from_raw_parts(nk_handle, nk_len),
                BufferArg::from_raw_parts(mir_handle, mir_len),
                BufferArg::from_raw_parts(mgp_handle, mgp_len),
                BufferArg::from_raw_parts(mgs_handle, mgs_len),
                BufferArg::from_raw_parts(mgb_handle, mgb_len),
                BufferArg::from_raw_parts(h_handle.clone(), h_elems),
                BufferArg::from_raw_parts(g_handle.clone(), g_elems),
                BufferArg::from_raw_parts(c_handle.clone(), c_elems),
                n_u32,
                u32::try_from(nb).ok()?,
                u32::try_from(b_tracked).ok()?,
                u32::try_from(nq).ok()?,
                u32::try_from(nv).ok()?,
                u32::try_from(nj).ok()?,
                u32::try_from(goal_ch).ok()?,
                u32::try_from(cfg.goal_knots).ok()?,
                u32::try_from(cfg.goal_stride).ok()?,
                u32::try_from(cfg.torso_body_id).ok()?,
                u32::try_from(cfg.torso_tracked).ok()?,
                u32::try_from(cfg.torso_mirror_tracked).ok()?,
                cfg.obs_key[0],
                cfg.obs_key[1],
                use_noise_keys,
                use_mirror,
                u32::from(apply_proprio_noise),
                u32::from(apply_goal_noise),
                cfg.sn_joint_pos,
                cfg.sn_joint_vel_ang_vel,
                cfg.sn_gravity,
                cfg.sn_prev_action,
                cfg.anchor_ori_noise,
                u32::from(cfg.want_history),
                u32::from(cfg.want_goal),
                u32::from(cfg.want_critic),
            );
        }

        Some(TrackingObsForwardOut {
            history: cfg
                .want_history
                .then(|| wrap_f32(&client, cube_device, [n, proprio_dim], h_handle)),
            goal: cfg
                .want_goal
                .then(|| wrap_f32(&client, cube_device, [n, goal_dim], g_handle)),
            critic: cfg
                .want_critic
                .then(|| wrap_f32(&client, cube_device, [n, critic_dim], c_handle)),
        })
    }

    pub fn vjp(inputs: &TrackingObsVjpInputs<'_>) -> Option<TrackingObsVjpOut> {
        let has_history = inputs.d_history.is_some();
        let has_goal = inputs.d_goal.is_some();
        if !has_history && !has_goal {
            return None;
        }
        let [n, nq] = inputs.qpos.dims();
        let nj = inputs.nj;
        let nv = 6 + nj;
        let proprio_dim = 3 * nj + 6;
        if n == 0 || nj == 0 || nq != 7 + nj {
            return None;
        }

        let device = inputs.qpos.device().without_autodiff();
        let DispatchDevice::Cube(cube_device @ CubeDevice::Metal(_)) = device.as_dispatch() else {
            return None;
        };

        let qpos_c = to_f32(inputs.qpos)?;
        let client = qpos_c.client.clone();

        let (dh_handle, dh_elems) = if let Some(dh) = inputs.d_history {
            if dh.dims() != [n, proprio_dim] || dh.device().without_autodiff() != device {
                return None;
            }
            let c = to_f32(dh)?;
            (c.handle, n * proprio_dim)
        } else {
            (qpos_c.handle.clone(), 1usize)
        };

        let (
            chain_len,
            b_tracked,
            f_len,
            goal_dim,
            tc_handle,
            tc_elems,
            rb_handle,
            rb_elems,
            fr_handle,
            fr_elems,
            dg_handle,
            dg_elems,
        ) = if let Some(dg) = inputs.d_goal {
            let [f_len, b_tracked, b13] = inputs.ref_bodies_lib.dims();
            let [n_fr] = inputs.frames.dims();
            let [n_dg, goal_dim] = dg.dims();
            if f_len == 0
                || b13 != 13
                || inputs.torso_tracked >= b_tracked
                || n_fr != n
                || n_dg != n
                || goal_dim < 6
                || inputs.ref_bodies_lib.device().without_autodiff() != device
                || inputs.frames.device().without_autodiff() != device
                || dg.device().without_autodiff() != device
            {
                return None;
            }
            let (chain_len, tc_handle, tc_elems) = if let Some(tc) = inputs.torso_chain {
                let [cl, cols] = tc.dims();
                if cols != 8 || tc.device().without_autodiff() != device {
                    return None;
                }
                if cl == 0 {
                    (0usize, qpos_c.handle.clone(), 1usize)
                } else {
                    let tc_c = to_f32(tc)?;
                    (cl, tc_c.handle, cl * 8)
                }
            } else {
                (0usize, qpos_c.handle.clone(), 1usize)
            };
            let rb_c = to_f32(inputs.ref_bodies_lib)?;
            let fr_c = to_i32(inputs.frames)?;
            let dg_c = to_f32(dg)?;
            (
                chain_len,
                b_tracked,
                f_len,
                goal_dim,
                tc_handle,
                tc_elems,
                rb_c.handle,
                f_len * b_tracked * 13,
                fr_c.handle,
                n,
                dg_c.handle,
                n * goal_dim,
            )
        } else {
            (
                0usize,
                1usize,
                1usize,
                6usize,
                qpos_c.handle.clone(),
                1usize,
                qpos_c.handle.clone(),
                1usize,
                qpos_c.handle.clone(),
                1usize,
                qpos_c.handle.clone(),
                1usize,
            )
        };
        let _ = f_len;

        let (use_mirror, mir_handle, mir_len) = if has_goal && let Some(mir) = inputs.mirrored {
            if mir.dims() != [n]
                || inputs.torso_mirror_tracked >= b_tracked
                || mir.device().without_autodiff() != device
            {
                return None;
            }
            let mir_c = to_i32(mir)?;
            (1u32, mir_c.handle, n)
        } else {
            (0u32, qpos_c.handle.clone(), 1usize)
        };

        let dq_elems = n.checked_mul(nq)?;
        let dv_elems = n.checked_mul(nv)?;
        let dp_elems = n.checked_mul(nj)?;
        let dq_handle = client.empty(dq_elems.checked_mul(size_of::<f32>())?.max(4));
        let dv_handle = client.empty(dv_elems.checked_mul(size_of::<f32>())?.max(4));
        let dp_handle = client.empty(dp_elems.checked_mul(size_of::<f32>())?.max(4));

        let n_u32 = u32::try_from(n).ok()?;
        let blocks = n_u32.div_ceil(64);
        // SAFETY: All buffers are verified contiguous with exact element lengths matching
        // kernel indexing, and every thread guards `w < n`.
        unsafe {
            tracking_obs_vjp_kernel::launch(
                &client,
                CubeCount::Static(blocks, 1, 1),
                CubeDim::new_1d(64),
                BufferArg::from_raw_parts(qpos_c.handle, dq_elems),
                BufferArg::from_raw_parts(tc_handle, tc_elems),
                BufferArg::from_raw_parts(rb_handle, rb_elems),
                BufferArg::from_raw_parts(fr_handle, fr_elems),
                BufferArg::from_raw_parts(mir_handle, mir_len),
                BufferArg::from_raw_parts(dh_handle, dh_elems),
                BufferArg::from_raw_parts(dg_handle, dg_elems),
                BufferArg::from_raw_parts(dq_handle.clone(), dq_elems),
                BufferArg::from_raw_parts(dv_handle.clone(), dv_elems),
                BufferArg::from_raw_parts(dp_handle.clone(), dp_elems),
                n_u32,
                u32::try_from(chain_len).ok()?,
                u32::try_from(b_tracked).ok()?,
                u32::try_from(nq).ok()?,
                u32::try_from(nv).ok()?,
                u32::try_from(nj).ok()?,
                u32::try_from(goal_dim).ok()?,
                u32::try_from(inputs.torso_tracked).ok()?,
                u32::try_from(inputs.torso_mirror_tracked).ok()?,
                u32::from(has_history),
                u32::from(has_goal),
                use_mirror,
            );
        }

        Some(TrackingObsVjpOut {
            d_qpos: wrap_f32(&client, cube_device, [n, nq], dq_handle),
            d_qvel: wrap_f32(&client, cube_device, [n, nv], dv_handle),
            d_previous: wrap_f32(&client, cube_device, [n, nj], dp_handle),
        })
    }

    pub fn shift_push(stacked: &Tensor<2>, frame: &Tensor<2>) -> Option<Tensor<2>> {
        if stacked.is_tracked() || frame.is_tracked() {
            return None;
        }
        let [n, total_dim] = stacked.dims();
        let [nf, frame_dim] = frame.dims();
        if n == 0 || nf != n || frame_dim == 0 || total_dim <= frame_dim {
            return None;
        }
        let device = stacked.device().without_autodiff();
        let DispatchDevice::Cube(cube_device @ CubeDevice::Metal(_)) = device.as_dispatch() else {
            return None;
        };
        if frame.device().without_autodiff() != device {
            return None;
        }
        let st_c = to_f32(stacked)?;
        let fr_c = to_f32(frame)?;
        let client = st_c.client.clone();
        let elems = n.checked_mul(total_dim)?;
        let out_handle = client.empty(elems.checked_mul(size_of::<f32>())?.max(4));
        let blocks = u32::try_from(elems).ok()?.div_ceil(256);
        // SAFETY: Buffers are verified contiguous with exact lengths matching kernel bounds.
        unsafe {
            obs_history_shift_push_kernel::launch(
                &client,
                CubeCount::Static(blocks, 1, 1),
                CubeDim::new_1d(256),
                BufferArg::from_raw_parts(st_c.handle, elems),
                BufferArg::from_raw_parts(fr_c.handle, n * frame_dim),
                BufferArg::from_raw_parts(out_handle.clone(), elems),
                u32::try_from(n).ok()?,
                u32::try_from(total_dim).ok()?,
                u32::try_from(frame_dim).ok()?,
            );
        }
        Some(wrap_f32(&client, cube_device, [n, total_dim], out_handle))
    }

    pub fn fold_history_grad(
        incoming: Option<&Tensor<2>>,
        pending: Option<&Tensor<2>>,
        was_reset: Option<&Tensor<1, Bool>>,
        history_len: usize,
        frame_dim: usize,
        num_envs: usize,
    ) -> Option<(Tensor<2>, Tensor<2>)> {
        if history_len <= 1 || frame_dim == 0 || num_envs == 0 {
            return None;
        }
        if incoming.is_none() && pending.is_none() {
            return None;
        }
        let slots = history_len - 1;
        let inc_cols = history_len.checked_mul(frame_dim)?;
        let pend_cols = slots.checked_mul(frame_dim)?;

        let ref_device = incoming
            .map(|t| t.device().without_autodiff())
            .or_else(|| pending.map(|t| t.device().without_autodiff()))?;
        let DispatchDevice::Cube(cube_device @ CubeDevice::Metal(_)) = ref_device.as_dispatch()
        else {
            return None;
        };

        let inc_cube = match incoming {
            Some(t) => {
                if t.dims() != [num_envs, inc_cols]
                    || t.device().without_autodiff() != ref_device
                    || t.is_tracked()
                {
                    return None;
                }
                Some(to_f32(t)?)
            }
            None => None,
        };
        let pend_cube = match pending {
            Some(t) => {
                if t.dims() != [num_envs, pend_cols]
                    || t.device().without_autodiff() != ref_device
                    || t.is_tracked()
                {
                    return None;
                }
                Some(to_f32(t)?)
            }
            None => None,
        };
        let ref_cube = inc_cube.as_ref().or(pend_cube.as_ref())?;
        let client = ref_cube.client.clone();
        let dummy_ro = ref_cube.handle.clone();

        let (has_inc, inc_handle, inc_elems) = match inc_cube {
            Some(c) => (1u32, c.handle, num_envs * inc_cols),
            None => (0u32, dummy_ro.clone(), 1usize),
        };
        let (has_pend, pend_handle, pend_elems) = match pend_cube {
            Some(c) => (1u32, c.handle, num_envs * pend_cols),
            None => (0u32, dummy_ro.clone(), 1usize),
        };

        let (has_reset, reset_is_u32, reset_handle, reset_elems) = match was_reset {
            Some(m) => {
                if m.dims() != [num_envs] || m.device().without_autodiff() != ref_device {
                    return None;
                }
                let is_u32 = match m.dtype() {
                    DType::Bool(BoolStore::U32) => true,
                    DType::Bool(BoolStore::U8) => false,
                    _ => return None,
                };
                let c = into_contiguous(m.clone().try_into_primitive::<Wgpu>().ok()?);
                (1u32, is_u32, c.handle, num_envs)
            }
            None => (0u32, true, dummy_ro, 1usize),
        };

        let df_elems = num_envs.checked_mul(frame_dim)?;
        let np_elems = num_envs.checked_mul(pend_cols)?;
        let df_handle = client.empty(df_elems.checked_mul(size_of::<f32>())?.max(4));
        let np_handle = client.empty(np_elems.checked_mul(size_of::<f32>())?.max(4));
        let blocks = u32::try_from(df_elems).ok()?.div_ceil(256);

        let n_u32 = u32::try_from(num_envs).ok()?;
        let l_u32 = u32::try_from(history_len).ok()?;
        let fd_u32 = u32::try_from(frame_dim).ok()?;

        // SAFETY: All buffers are verified contiguous with exact lengths matching kernel bounds.
        unsafe {
            if reset_is_u32 {
                fold_history_grad_kernel::launch::<u32>(
                    &client,
                    CubeCount::Static(blocks, 1, 1),
                    CubeDim::new_1d(256),
                    BufferArg::from_raw_parts(inc_handle, inc_elems),
                    BufferArg::from_raw_parts(pend_handle, pend_elems),
                    BufferArg::from_raw_parts(reset_handle, reset_elems),
                    BufferArg::from_raw_parts(df_handle.clone(), df_elems),
                    BufferArg::from_raw_parts(np_handle.clone(), np_elems),
                    n_u32,
                    l_u32,
                    fd_u32,
                    has_inc,
                    has_pend,
                    has_reset,
                );
            } else {
                fold_history_grad_kernel::launch::<u8>(
                    &client,
                    CubeCount::Static(blocks, 1, 1),
                    CubeDim::new_1d(256),
                    BufferArg::from_raw_parts(inc_handle, inc_elems),
                    BufferArg::from_raw_parts(pend_handle, pend_elems),
                    BufferArg::from_raw_parts(reset_handle, reset_elems),
                    BufferArg::from_raw_parts(df_handle.clone(), df_elems),
                    BufferArg::from_raw_parts(np_handle.clone(), np_elems),
                    n_u32,
                    l_u32,
                    fd_u32,
                    has_inc,
                    has_pend,
                    has_reset,
                );
            }
        }

        Some((
            wrap_f32(&client, cube_device, [num_envs, frame_dim], df_handle),
            wrap_f32(&client, cube_device, [num_envs, pend_cols], np_handle),
        ))
    }
}

/// Fused single-kernel Metal forward pass for `"history"`, `"goal"`, and `"critic"` tracking
/// observations (with inline bit-exact Threefry training noise).
#[must_use]
pub fn tracking_obs_forward(
    inputs: &TrackingObsInputs<'_>,
    cfg: &TrackingObsConfig,
) -> Option<TrackingObsForwardOut> {
    #[cfg(target_os = "macos")]
    {
        metal::forward(inputs, cfg)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (inputs, cfg);
        None
    }
}

/// Fused single-kernel Metal analytical VJP for `"history"` (`mimic::proprio`) and `"goal"`
/// (`mimic::motion_goal`) observations.
#[must_use]
pub fn tracking_obs_vjp(inputs: &TrackingObsVjpInputs<'_>) -> Option<TrackingObsVjpOut> {
    #[cfg(target_os = "macos")]
    {
        metal::vjp(inputs)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = inputs;
        None
    }
}

/// Single-dispatch Metal shift-left + append for contiguous `[N, L * D]` observation histories.
#[must_use]
pub fn obs_history_shift_push(stacked: &Tensor<2>, frame: &Tensor<2>) -> Option<Tensor<2>> {
    #[cfg(target_os = "macos")]
    {
        metal::shift_push(stacked, frame)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (stacked, frame);
        None
    }
}

/// Single-dispatch Metal history-gradient folder for BPTT `obs_vjp` (`history_len > 1`).
#[must_use]
pub fn fold_history_grad_metal(
    incoming: Option<&Tensor<2>>,
    pending: Option<&Tensor<2>>,
    was_reset: Option<&Tensor<1, Bool>>,
    history_len: usize,
    frame_dim: usize,
    num_envs: usize,
) -> Option<(Tensor<2>, Tensor<2>)> {
    #[cfg(target_os = "macos")]
    {
        metal::fold_history_grad(
            incoming,
            pending,
            was_reset,
            history_len,
            frame_dim,
            num_envs,
        )
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (
            incoming,
            pending,
            was_reset,
            history_len,
            frame_dim,
            num_envs,
        );
        None
    }
}
