//! Batched Burn runner for Open-Beni's pretrained `policy.onnx` upright balance controller,
//! used as a frozen residual base inside [`crate::base_policy::BeniOnnxBaseController`].
//!
//! During upright phases (standing, approach sprint, and post-landing balance), the pretrained
//! GRU+MLP policy provides torque-equivalent servo setpoints for the robot's actuators while
//! `surprise-mimic`'s actor learns residual corrections. During inverted aerial phases (flips),
//! the base smoothly blends out to the reference trajectory and resets its GRU hidden state so
//! it never fights aerial rotations and catches landings cleanly.

use crate::mdp::commands::MotionCommand;
use crate::{Error, Result};
use burn::tensor::{Bool, Device, Tensor, TensorData, activation::sigmoid};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use surprise_lab::assets::Model;
use surprise_lab::managers::{BaseController, CommandManager, CommandSnapshot};
use surprise_lab::utils::geometry::{cat, conjugate, gravity, part, rotate};
use surprise_lab::{Error as LabError, Result as LabResult};
use surprise_model::EngineModel;
use surprise_model::onnx::{load_onnx_f32_initializers, take_onnx_tensor};

const OBS_DIM: usize = 40;
const HIDDEN_DIM: usize = 512;
const ACT_DIM: usize = 7;
const KNEE_DAMPING_SCALE: f32 = 1.2;

/// Joint order expected by `policy.onnx` actions (`ACT_DIM = 7`).
const ACTION_JOINTS: [&str; ACT_DIM] = ["L1", "R1", "L2", "R2", "LW", "RW", "head_yaw_joint"];
/// Joint order expected by `policy.onnx` observations (`OBS_DIM = 40`).
const OBS_JOINTS: [&str; ACT_DIM] = ["L1", "R1", "head_yaw_joint", "L2", "R2", "LW", "RW"];

#[derive(Clone, Copy)]
struct MotorSpec {
    default_q: f32,
    kp: f32,
    kv: f32,
    effort: f32,
    sim_effort: f32,
    spring_scale: f32,
    action_scale: f32,
    is_wheel: bool,
    is_knee: bool,
}

fn motor_spec(joint_name: &str) -> Result<MotorSpec> {
    match joint_name {
        "L1" | "R1" => Ok(MotorSpec {
            default_q: 0.3,
            kp: 0.5,
            kv: 0.02,
            effort: 1.375,
            sim_effort: 1.375,
            spring_scale: 0.0,
            action_scale: 0.25,
            is_wheel: false,
            is_knee: false,
        }),
        "L2" | "R2" => Ok(MotorSpec {
            default_q: 0.5,
            kp: 0.5,
            kv: 0.02,
            effort: 3.6,
            sim_effort: 4.6,
            spring_scale: 1.0,
            action_scale: 0.25,
            is_wheel: false,
            is_knee: true,
        }),
        "LW" | "RW" => Ok(MotorSpec {
            default_q: 0.0,
            kp: 0.0,
            kv: 0.004,
            effort: 0.6,
            sim_effort: 0.6,
            spring_scale: 0.0,
            action_scale: 20.0,
            is_wheel: true,
            is_knee: false,
        }),
        "head_yaw_joint" => Ok(MotorSpec {
            default_q: 0.0,
            kp: 3.0,
            kv: 0.05,
            effort: 0.1,
            sim_effort: 0.1,
            spring_scale: 0.0,
            action_scale: 0.5,
            is_wheel: false,
            is_knee: false,
        }),
        other => Err(Error::Invalid(format!(
            "BeniOnnxBase does not support joint `{other}`"
        ))),
    }
}

fn map_model_err(err: surprise_model::Error) -> Error {
    match err {
        surprise_model::Error::Io(io) => Error::Io(io),
        other => Error::Invalid(other.to_string()),
    }
}

fn transpose(w: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = w[r * cols + c];
        }
    }
    out
}

fn mat(v: Vec<f32>, dims: [usize; 2], device: &Device) -> Tensor<2> {
    Tensor::from_data(TensorData::new(v, dims), device)
}

fn elu(x: Tensor<2>) -> Tensor<2> {
    let pos = x.clone().clamp_min(0.0);
    let neg = x.clamp_max(0.0).exp() - 1.0;
    pos + neg
}

fn smoothstep(x: Tensor<2>, lo: f32, hi: f32) -> Tensor<2> {
    let t = ((x - lo) / (hi - lo)).clamp(0.0, 1.0);
    t.clone() * t.clone() * (t * -2.0 + 3.0)
}

/// GPU-batched Open-Beni pretrained `policy.onnx` upright residual base.
pub struct BeniOnnxBase {
    mean: Tensor<2>,
    inv_std: Tensor<2>,
    gru_w_t: Tensor<2>,
    gru_r_t: Tensor<2>,
    gru_bz: Tensor<2>,
    gru_br: Tensor<2>,
    gru_bn_x: Tensor<2>,
    gru_bn_h: Tensor<2>,
    w0_t: Tensor<2>,
    b0: Tensor<2>,
    w2_t: Tensor<2>,
    b2: Tensor<2>,
    w4_t: Tensor<2>,
    b4: Tensor<2>,
    w6_t: Tensor<2>,
    b6: Tensor<2>,
    /// Joint index (0..7 in model.links[1..]) for each OBS_JOINTS slot.
    obs_joint_idx: [usize; ACT_DIM],
    /// Default joint angle for the first 5 OBS_JOINTS slots (`L1, R1, head_yaw, L2, R2`).
    obs_default_q: [f32; 5],
    /// Head yaw joint index (0..7 in model.links[1..]).
    head_yaw_idx: usize,
    /// For each model joint index `j` in `0..7`: `(onnx_action_slot, MotorSpec, servo_kp, servo_kv)`.
    joint_map: Vec<(usize, MotorSpec, f32, f32)>,
}

impl BeniOnnxBase {
    pub const HIDDEN_DIM: usize = HIDDEN_DIM;
    pub const ACT_DIM: usize = ACT_DIM;

    /// Load `policy.onnx` weights onto `device` and bind them to `model` + `engine_model` servo gains.
    pub fn load(
        onnx_path: &Path,
        model: &Model,
        engine_model: &EngineModel,
        device: &Device,
    ) -> Result<Self> {
        let nj = model.joints();
        if nj != ACT_DIM {
            return Err(Error::Invalid(format!(
                "BeniOnnxBase requires {ACT_DIM} joints, got {nj}"
            )));
        }
        let mut map = load_onnx_f32_initializers(onnx_path).map_err(map_model_err)?;
        let mut take = |key: &str, expected: usize| {
            take_onnx_tensor(&mut map, key, expected).map_err(map_model_err)
        };
        let mean_v = take("obs_normalizer._mean", OBS_DIM)?;
        let std_v = take("onnx::Div_97", OBS_DIM)?;
        let inv_std_v: Vec<f32> = std_v.into_iter().map(|s| 1.0 / s.max(1e-8)).collect();
        let gru_w = take("onnx::GRU_115", 3 * HIDDEN_DIM * OBS_DIM)?;
        let gru_r = take("onnx::GRU_116", 3 * HIDDEN_DIM * HIDDEN_DIM)?;
        let gru_b = take("onnx::GRU_117", 6 * HIDDEN_DIM)?;
        let w0 = take("mlp.0.weight", 512 * 512)?;
        let b0 = take("mlp.0.bias", 512)?;
        let w2 = take("mlp.2.weight", 256 * 512)?;
        let b2 = take("mlp.2.bias", 256)?;
        let w4 = take("mlp.4.weight", 128 * 256)?;
        let b4 = take("mlp.4.bias", 128)?;
        let w6 = take("mlp.6.weight", ACT_DIM * 128)?;
        let b6 = take("mlp.6.bias", ACT_DIM)?;

        let mut gru_bz = vec![0.0f32; HIDDEN_DIM];
        let mut gru_br = vec![0.0f32; HIDDEN_DIM];
        let mut gru_bn_x = vec![0.0f32; HIDDEN_DIM];
        let mut gru_bn_h = vec![0.0f32; HIDDEN_DIM];
        for i in 0..HIDDEN_DIM {
            gru_bz[i] = gru_b[i] + gru_b[3 * HIDDEN_DIM + i];
            gru_br[i] = gru_b[HIDDEN_DIM + i] + gru_b[4 * HIDDEN_DIM + i];
            gru_bn_x[i] = gru_b[2 * HIDDEN_DIM + i];
            gru_bn_h[i] = gru_b[5 * HIDDEN_DIM + i];
        }

        let find_joint = |name: &str| -> Result<usize> {
            model.links[1..]
                .iter()
                .position(|l| l.joint == name)
                .ok_or_else(|| Error::Invalid(format!("missing Beni joint `{name}` in Model")))
        };

        let mut obs_joint_idx = [0usize; ACT_DIM];
        for (i, name) in OBS_JOINTS.iter().enumerate() {
            obs_joint_idx[i] = find_joint(name)?;
        }
        let mut obs_default_q = [0.0f32; 5];
        for (i, name) in OBS_JOINTS[..5].iter().enumerate() {
            obs_default_q[i] = motor_spec(name)?.default_q;
        }
        let head_yaw_idx = find_joint("head_yaw_joint")?;

        // Read actual servo (kp, kv) from EngineModel actuators for exact torque equivalence.
        let mut servo_gains: HashMap<String, (f32, f32)> = HashMap::new();
        for act in &engine_model.actuators {
            if let Some(j_idx) = act.target {
                let jname = &engine_model.joints[j_idx].name;
                let kp = (-act.biasprm.get(1).copied().unwrap_or(0.0)) as f32;
                let kv = (-act.biasprm.get(2).copied().unwrap_or(0.0)) as f32;
                servo_gains.insert(jname.clone(), (kp, kv));
            }
        }

        let mut joint_map = Vec::with_capacity(ACT_DIM);
        for link in &model.links[1..] {
            let onnx_slot = ACTION_JOINTS
                .iter()
                .position(|&n| n == link.joint)
                .ok_or_else(|| {
                    Error::Invalid(format!(
                        "unexpected joint `{}` for BeniOnnxBase",
                        link.joint
                    ))
                })?;
            let spec = motor_spec(&link.joint)?;
            let &(kp, kv) = servo_gains.get(&link.joint).ok_or_else(|| {
                Error::Invalid(format!("missing actuator for joint `{}`", link.joint))
            })?;
            joint_map.push((onnx_slot, spec, kp, kv));
        }

        Ok(Self {
            mean: mat(mean_v, [1, OBS_DIM], device),
            inv_std: mat(inv_std_v, [1, OBS_DIM], device),
            gru_w_t: mat(
                transpose(&gru_w, 3 * HIDDEN_DIM, OBS_DIM),
                [OBS_DIM, 3 * HIDDEN_DIM],
                device,
            ),
            gru_r_t: mat(
                transpose(&gru_r, 3 * HIDDEN_DIM, HIDDEN_DIM),
                [HIDDEN_DIM, 3 * HIDDEN_DIM],
                device,
            ),
            gru_bz: mat(gru_bz, [1, HIDDEN_DIM], device),
            gru_br: mat(gru_br, [1, HIDDEN_DIM], device),
            gru_bn_x: mat(gru_bn_x, [1, HIDDEN_DIM], device),
            gru_bn_h: mat(gru_bn_h, [1, HIDDEN_DIM], device),
            w0_t: mat(transpose(&w0, 512, 512), [512, 512], device),
            b0: mat(b0, [1, 512], device),
            w2_t: mat(transpose(&w2, 256, 512), [512, 256], device),
            b2: mat(b2, [1, 256], device),
            w4_t: mat(transpose(&w4, 128, 256), [256, 128], device),
            b4: mat(b4, [1, 128], device),
            w6_t: mat(transpose(&w6, ACT_DIM, 128), [128, ACT_DIM], device),
            b6: mat(b6, [1, ACT_DIM], device),
            obs_joint_idx,
            obs_default_q,
            head_yaw_idx,
            joint_map,
        })
    }

    /// Run one batched step of the frozen pretrained upright controller.
    ///
    /// Returns `(base_ctrl [N, 7], next_hidden [N, 512], next_last_action [N, 7])` all detached
    /// from autodiff (non-differentiable frozen base).
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &self,
        qpos: &Tensor<2>,
        qvel: &Tensor<2>,
        ref_qpos: &Tensor<2>,
        ref_qvel: &Tensor<2>,
        ref_base: &Tensor<2>,
        hidden: &Tensor<2>,
        last_action: &Tensor<2>,
    ) -> (Tensor<2>, Tensor<2>, Tensor<2>) {
        // Detach inputs so the frozen pretrained base never enters the BPTT autograd graph.
        let qpos = Tensor::from_inner(qpos.clone().inner());
        let qvel = Tensor::from_inner(qvel.clone().inner());
        let ref_qpos = Tensor::from_inner(ref_qpos.clone().inner());
        let ref_qvel = Tensor::from_inner(ref_qvel.clone().inner());
        let ref_base = Tensor::from_inner(ref_base.clone().inner());
        let hidden = Tensor::from_inner(hidden.clone().inner());
        let last_action = Tensor::from_inner(last_action.clone().inner());

        let [n, _] = qpos.dims();
        let d = qpos.device();
        let zeros1 = Tensor::zeros([n, 1], &d);
        let ones1 = Tensor::ones([n, 1], &d);

        // Projected gravity (exact match to Open-Beni's obs[3..6]).
        let g_act = gravity(&part(&qpos, 3, 4));
        let g_ref = gravity(&part(&ref_qpos, 3, 4));
        // Uprightness in [-1, 1]: +1 when upright, -1 when upside-down.
        // Fade out during crouch, takeoff jump, and aerial flips so `policy.onnx`
        // never resists crouching/jumping and only assists calm upright standing/landing.
        let gz_act = -part(&g_act, 2, 1);
        let gz_ref = -part(&g_ref, 2, 1);
        let ref_z = part(&ref_qpos, 2, 1);
        let ref_vz_abs = part(&ref_qvel, 2, 1).abs();
        let calm_z = smoothstep(ref_z.clone(), 0.088, 0.102)
            * (smoothstep(ref_z, 0.135, 0.165) * -1.0 + 1.0);
        let calm_vz = smoothstep(ref_vz_abs, 0.20, 0.45) * -1.0 + 1.0;
        let alpha =
            smoothstep(gz_ref, 0.65, 0.92) * smoothstep(gz_act, 0.40, 0.70) * calm_z * calm_vz;

        // Derive locomotion commands (cmd_vx, cmd_wz, cmd_height) directly from the reference frame.
        let ref_v_body = rotate(&conjugate(&part(&ref_qpos, 3, 4)), &part(&ref_qvel, 0, 3));
        let cmd_vx = part(&ref_v_body, 0, 1).clamp(-0.8, 1.0);
        let cmd_wz = part(&ref_qvel, 5, 1).clamp(-2.0, 2.0);
        let cmd_height = part(&ref_qpos, 2, 1).clamp(0.08, 0.14);

        // Build [N, 40] observation vector in exact Open-Beni channel order.
        let mut cols = Vec::with_capacity(28);
        cols.push(part(&qvel, 3, 3)); // 0..3: base ang vel (body frame)
        cols.push(g_act); // 3..6: projected gravity
        cols.push(cmd_vx); // 6: cmd_vx
        cols.push(zeros1.clone()); // 7: cmd_vy = 0
        cols.push(cmd_wz); // 8: cmd_wz
        for i in 0..5 {
            cols.push(part(&qpos, 7 + self.obs_joint_idx[i], 1) - self.obs_default_q[i]);
        } // 9..14: relative leg + head joint positions
        for &j_idx in &self.obs_joint_idx {
            cols.push(part(&qvel, 6 + j_idx, 1));
        } // 14..21: joint velocities
        cols.push(last_action); // 21..28: previous ONNX action
        cols.push(zeros1.clone()); // 28: cmd_pitch
        cols.push(zeros1.clone()); // 29: cmd_roll
        cols.push(cmd_height); // 30: cmd_height
        cols.push(zeros1.clone()); // 31: gait_sin
        cols.push(ones1); // 32: gait_cos
        let hy_q = part(&qpos, 7 + self.head_yaw_idx, 1);
        let sh = hy_q.clone().sin();
        let ch = hy_q.cos();
        let gx = part(&qvel, 3, 1);
        let gy = part(&qvel, 4, 1);
        let gz = part(&qvel, 5, 1);
        cols.push(ch.clone() * gx.clone() + sh.clone() * gy.clone()); // 33: head gx
        cols.push(-sh * gx + ch * gy); // 34: head gy
        cols.push(gz + part(&qvel, 6 + self.head_yaw_idx, 1)); // 35: head gz
        cols.push(Tensor::zeros([n, 4], &d)); // 36..40: jump command inactive
        let obs = cat(cols);

        // Normalize and advance GRU(512).
        let x = (obs - self.mean.clone()) * self.inv_std.clone();
        let wx = x.matmul(self.gru_w_t.clone());
        let rh = hidden.clone().matmul(self.gru_r_t.clone());
        let z = sigmoid(part(&wx, 0, HIDDEN_DIM) + part(&rh, 0, HIDDEN_DIM) + self.gru_bz.clone());
        let r = sigmoid(
            part(&wx, HIDDEN_DIM, HIDDEN_DIM)
                + part(&rh, HIDDEN_DIM, HIDDEN_DIM)
                + self.gru_br.clone(),
        );
        let n_gate = (part(&wx, 2 * HIDDEN_DIM, HIDDEN_DIM)
            + self.gru_bn_x.clone()
            + r * (part(&rh, 2 * HIDDEN_DIM, HIDDEN_DIM) + self.gru_bn_h.clone()))
        .tanh();
        let h_raw = (z.clone() * -1.0 + 1.0) * n_gate + z * hidden;

        // 4-layer ELU MLP head -> 7-dim ONNX action.
        let h1 = elu(h_raw.clone().matmul(self.w0_t.clone()) + self.b0.clone());
        let h2 = elu(h1.matmul(self.w2_t.clone()) + self.b2.clone());
        let h3 = elu(h2.matmul(self.w4_t.clone()) + self.b4.clone());
        let onnx_act = h3.matmul(self.w6_t.clone()) + self.b6.clone();

        // Convert ONNX actions to torque-equivalent setpoints under EngineModel's servo gains.
        let mut u_cols = Vec::with_capacity(ACT_DIM);
        for (j_idx, &(onnx_slot, spec, servo_kp, servo_kv)) in self.joint_map.iter().enumerate() {
            let a = part(&onnx_act, onnx_slot, 1);
            let q = part(&qpos, 7 + j_idx, 1);
            let qv = part(&qvel, 6 + j_idx, 1);
            let damp_scale = if spec.is_knee {
                KNEE_DAMPING_SCALE
            } else {
                1.0
            };
            let raw_tau = if spec.is_wheel {
                (a * spec.action_scale - qv.clone()) * (spec.kv * damp_scale)
            } else {
                (a * spec.action_scale + spec.default_q - q.clone()) * spec.kp
                    - qv.clone() * (spec.kv * damp_scale)
            };
            let motor_tau = raw_tau.clamp(-spec.effort, spec.effort);
            let tau = if spec.spring_scale != 0.0 {
                let ang = q.clone() - 1.0;
                let spring =
                    (ang.clone().sin() * 0.22 + (ang * 2.0).sin() * 0.15) * spec.spring_scale;
                (motor_tau + spring).clamp(-spec.sim_effort, spec.sim_effort)
            } else {
                motor_tau.clamp(-spec.sim_effort, spec.sim_effort)
            };
            let u = if spec.is_wheel {
                qv + tau / servo_kv.max(1e-6)
            } else {
                q + (tau + qv * servo_kv) / servo_kp.max(1e-6)
            };
            u_cols.push(u);
        }
        let u_onnx = cat(u_cols);

        // Smoothly blend upright ONNX balance base with reference base; zero GRU memory while
        // inverted so aerial flips never poison post-landing recovery.
        let base_ctrl = alpha.clone() * u_onnx + (alpha.clone() * -1.0 + 1.0) * ref_base;
        let active_mask = alpha.greater_elem(0.05);
        let next_hidden =
            h_raw.mask_fill(active_mask.clone().bool_not().expand([n, HIDDEN_DIM]), 0.0);
        let next_last_act = onnx_act.mask_fill(active_mask.bool_not().expand([n, ACT_DIM]), 0.0);
        (base_ctrl, next_hidden, next_last_act)
    }
}

fn splice_tensor_2(mask: &Tensor<1, Bool>, fresh: &Tensor<2>, current: Tensor<2>) -> Tensor<2> {
    let m = mask.clone().unsqueeze_dim::<2>(1).expand(current.dims());
    current.mask_where(m, fresh.clone())
}

#[derive(Clone)]
struct BeniOnnxSnapshot {
    base_ctrl: Option<Tensor<2>>,
    base_hidden: Option<Tensor<2>>,
    base_last_action: Option<Tensor<2>>,
}

/// [`BaseController`] adapter wrapping a frozen pretrained [`BeniOnnxBase`] for Residual RL
/// inside [`surprise_lab::envs::ManagerBasedRlEnv`].
#[derive(Clone)]
pub struct BeniOnnxBaseController {
    policy: Arc<BeniOnnxBase>,
    base_ctrl: Option<Tensor<2>>,
    base_hidden: Option<Tensor<2>>,
    base_last_action: Option<Tensor<2>>,
    model_joints: usize,
    vel_mask: Tensor<2>,
}

impl BeniOnnxBaseController {
    /// Creates a new [`BeniOnnxBaseController`] wrapping `policy` for `model` on `device`.
    #[must_use]
    pub fn new(policy: Arc<BeniOnnxBase>, model: &Model, device: &Device) -> Self {
        let model_joints = model.joints();
        let vel_vals: Vec<f32> = model
            .velocity_joints
            .iter()
            .map(|&v| if v { 1.0 } else { 0.0 })
            .collect();
        let vel_mask = Tensor::from_data(TensorData::new(vel_vals, [1, model_joints]), device);
        Self {
            policy,
            base_ctrl: None,
            base_hidden: None,
            base_last_action: None,
            model_joints,
            vel_mask,
        }
    }

    fn eval_step(
        &self,
        qpos: &Tensor<2>,
        qvel: &Tensor<2>,
        commands: &CommandManager,
        hidden: &Tensor<2>,
        last_action: &Tensor<2>,
        device: &Device,
    ) -> LabResult<(Tensor<2>, Tensor<2>, Tensor<2>)> {
        let (_, cmd) =
            commands
                .first_of_type::<MotionCommand>()
                .ok_or_else(|| LabError::InvalidConfig {
                    field: "commands",
                    reason: "BeniOnnxBaseController requires a MotionCommand term".into(),
                })?;
        let next_frames = cmd.next_frames()?;
        let ref_qpos = cmd.reference_qpos_at(&next_frames, device);
        let ref_qvel = cmd.reference_qvel_at(&next_frames, device);
        let pos_mask = self.vel_mask.clone() * -1.0 + 1.0;
        let ref_base = part(&ref_qpos, 7, self.model_joints) * pos_mask
            + part(&ref_qvel, 6, self.model_joints) * self.vel_mask.clone();
        Ok(self.policy.step(
            qpos,
            qvel,
            &ref_qpos,
            &ref_qvel,
            &ref_base,
            hidden,
            last_action,
        ))
    }
}

impl BaseController for BeniOnnxBaseController {
    fn reset_all(
        &mut self,
        qpos: &Tensor<2>,
        qvel: &Tensor<2>,
        commands: &CommandManager,
        device: &Device,
    ) -> LabResult<Tensor<2>> {
        let n = qpos.dims()[0];
        let h0 = Tensor::zeros([n, BeniOnnxBase::HIDDEN_DIM], device);
        let a0 = Tensor::zeros([n, BeniOnnxBase::ACT_DIM], device);
        let (bc, bh, ba) = self.eval_step(qpos, qvel, commands, &h0, &a0, device)?;
        self.base_ctrl = Some(bc.clone());
        self.base_hidden = Some(bh);
        self.base_last_action = Some(ba);
        Ok(bc)
    }

    fn reset_masked(
        &mut self,
        mask: &Tensor<1, Bool>,
        _done_vec: &[bool],
        qpos: &Tensor<2>,
        qvel: &Tensor<2>,
        commands: &CommandManager,
        device: &Device,
    ) -> LabResult<Tensor<2>> {
        let n = qpos.dims()[0];
        let h0 = Tensor::zeros([n, BeniOnnxBase::HIDDEN_DIM], device);
        let a0 = Tensor::zeros([n, BeniOnnxBase::ACT_DIM], device);
        let (fresh_bc, fresh_bh, fresh_ba) =
            self.eval_step(qpos, qvel, commands, &h0, &a0, device)?;
        let bc = match self.base_ctrl.take() {
            Some(cur) => splice_tensor_2(mask, &fresh_bc, cur),
            None => fresh_bc,
        };
        let bh = match self.base_hidden.take() {
            Some(cur) => splice_tensor_2(mask, &fresh_bh, cur),
            None => fresh_bh,
        };
        let ba = match self.base_last_action.take() {
            Some(cur) => splice_tensor_2(mask, &fresh_ba, cur),
            None => fresh_ba,
        };
        self.base_ctrl = Some(bc.clone());
        self.base_hidden = Some(bh);
        self.base_last_action = Some(ba);
        Ok(bc)
    }

    fn step(
        &mut self,
        qpos: &Tensor<2>,
        qvel: &Tensor<2>,
        commands: &CommandManager,
        device: &Device,
    ) -> LabResult<Tensor<2>> {
        let n = qpos.dims()[0];
        let prev_h = self
            .base_hidden
            .clone()
            .unwrap_or_else(|| Tensor::zeros([n, BeniOnnxBase::HIDDEN_DIM], device));
        let prev_a = self
            .base_last_action
            .clone()
            .unwrap_or_else(|| Tensor::zeros([n, BeniOnnxBase::ACT_DIM], device));
        let (bc, bh, ba) = self.eval_step(qpos, qvel, commands, &prev_h, &prev_a, device)?;
        self.base_ctrl = Some(bc.clone());
        self.base_hidden = Some(bh);
        self.base_last_action = Some(ba);
        Ok(bc)
    }

    fn current_base_ctrl(&self) -> Option<&Tensor<2>> {
        self.base_ctrl.as_ref()
    }

    fn snapshot(&self) -> CommandSnapshot {
        Box::new(BeniOnnxSnapshot {
            base_ctrl: self.base_ctrl.as_ref().map(|t| t.clone().inner()),
            base_hidden: self.base_hidden.as_ref().map(|t| t.clone().inner()),
            base_last_action: self.base_last_action.as_ref().map(|t| t.clone().inner()),
        })
    }

    fn clone_with_snapshot(&self, snap: &CommandSnapshot) -> LabResult<Box<dyn BaseController>> {
        let s = snap
            .downcast_ref::<BeniOnnxSnapshot>()
            .ok_or_else(|| LabError::InvalidConfig {
                field: "base_controller.snapshot",
                reason: "invalid BeniOnnxBaseController snapshot type".into(),
            })?;
        Ok(Box::new(Self {
            policy: Arc::clone(&self.policy),
            base_ctrl: s.base_ctrl.clone(),
            base_hidden: s.base_hidden.clone(),
            base_last_action: s.base_last_action.clone(),
            model_joints: self.model_joints,
            vel_mask: self.vel_mask.clone(),
        }))
    }
}
