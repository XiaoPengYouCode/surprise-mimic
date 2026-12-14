//! Closed-loop sim-to-sim evaluation of Open-Beni's pretrained `policy.onnx`
//! (40-dim obs -> GRU-512 -> ELU MLP -> 7 actions) on Apple Metal [`ForestEngine`].
//!
//! Run from the workspace root after exporting `runs/models/beni.json` and
//! downloading `assets/robots/beni/models/policy.onnx`:
//!
//! ```bash
//! cargo run --release -p nabla-engine --example beni_sim2sim
//! ```

#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("beni_sim2sim requires Apple Metal (macOS)");
}

#[cfg(target_os = "macos")]
mod app {
    use burn::tensor::{Tensor, TensorData};
    use nabla_engine::{Domain, ForestEngine, State};
    use nabla_layout::Layout;
    use nabla_model::{EngineModel, JointType};
    use std::collections::HashMap;
    use std::error::Error;
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::time::Instant;

    const OBS_DIM: usize = 40;
    const HIDDEN_DIM: usize = 512;
    const ACT_DIM: usize = 7;
    const POLICY_STEPS: usize = 1500; // 15.0 s at 100 Hz
    const DECIMATION: usize = 5; // 500 Hz physics (dt = 0.002 s)
    const COMMAND_DELAY_STEPS: usize = 2;
    const KNEE_DAMPING_SCALE: f64 = 1.2;

    const ACTION_JOINTS: [&str; ACT_DIM] = ["L1", "R1", "L2", "R2", "LW", "RW", "head_yaw_joint"];
    const OBS_JOINTS: [&str; ACT_DIM] = ["L1", "R1", "head_yaw_joint", "L2", "R2", "LW", "RW"];

    #[derive(Clone, Copy)]
    struct MotorSpec {
        default_q: f64,
        kp: f64,
        kv: f64,
        effort: f64,
        sim_effort: f64,
        spring_scale: f64,
        action_scale: f64,
        frictionloss: f64,
        is_wheel: bool,
        is_knee: bool,
    }

    fn motor_spec(joint_name: &str) -> Result<MotorSpec, String> {
        match joint_name {
            "L1" | "R1" => Ok(MotorSpec {
                default_q: 0.3,
                kp: 0.5,
                kv: 0.02,
                effort: 1.375,
                sim_effort: 1.375,
                spring_scale: 0.0,
                action_scale: 0.25,
                frictionloss: 0.02,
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
                frictionloss: 0.02,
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
                frictionloss: 0.005,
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
                frictionloss: 0.0,
                is_wheel: false,
                is_knee: false,
            }),
            other => Err(format!("unexpected Beni joint {other:?}")),
        }
    }

    fn compute_motor_torque(spec: MotorSpec, q: f64, qv: f64, action: f64) -> f64 {
        let damp_scale = if spec.is_knee {
            KNEE_DAMPING_SCALE
        } else {
            1.0
        };
        let target_v = if spec.is_wheel {
            action * spec.action_scale
        } else {
            0.0
        };
        let raw = spec.kp * (spec.default_q + action * spec.action_scale - q)
            + spec.kv * damp_scale * (target_v - qv);
        let motor = raw.clamp(-spec.effort, spec.effort);
        let spring = if spec.spring_scale != 0.0 {
            let ang = q - 1.0;
            spec.spring_scale * (0.22 * ang.sin() + 0.15 * (2.0 * ang).sin())
        } else {
            0.0
        };
        (motor + spring).clamp(-spec.sim_effort, spec.sim_effort)
    }

    // --- Minimal protobuf wire reader for Open-Beni's ONNX initializer tensors ---

    fn read_varint(buf: &[u8], pos: &mut usize) -> Result<u64, String> {
        let mut val = 0u64;
        let mut shift = 0u32;
        loop {
            let b = *buf
                .get(*pos)
                .ok_or_else(|| "unexpected EOF in protobuf varint".to_owned())?;
            *pos += 1;
            val |= u64::from(b & 0x7f) << shift;
            if (b & 0x80) == 0 {
                return Ok(val);
            }
            shift += 7;
            if shift >= 64 {
                return Err("protobuf varint overflow".to_owned());
            }
        }
    }

    enum WireField<'a> {
        Varint,
        Bytes(&'a [u8]),
        Fixed32([u8; 4]),
        Fixed64,
    }

    fn parse_proto_fields(buf: &[u8]) -> Result<Vec<(u32, WireField<'_>)>, String> {
        let mut pos = 0usize;
        let mut fields = Vec::new();
        while pos < buf.len() {
            let tag = read_varint(buf, &mut pos)?;
            let field_num = u32::try_from(tag >> 3).map_err(|_| "field number overflow")?;
            let wire_type = tag & 7;
            let field = match wire_type {
                0 => {
                    let _ = read_varint(buf, &mut pos)?;
                    WireField::Varint
                }
                1 => {
                    if pos + 8 > buf.len() {
                        return Err("EOF reading fixed64".to_owned());
                    }
                    pos += 8;
                    WireField::Fixed64
                }
                2 => {
                    let len = usize::try_from(read_varint(buf, &mut pos)?)
                        .map_err(|_| "length overflow")?;
                    let slice = buf
                        .get(pos..pos + len)
                        .ok_or_else(|| "EOF reading length-delimited field".to_owned())?;
                    pos += len;
                    WireField::Bytes(slice)
                }
                5 => {
                    let slice = buf
                        .get(pos..pos + 4)
                        .ok_or_else(|| "EOF reading fixed32".to_owned())?;
                    pos += 4;
                    let mut arr = [0u8; 4];
                    arr.copy_from_slice(slice);
                    WireField::Fixed32(arr)
                }
                other => return Err(format!("unsupported protobuf wire type {other}")),
            };
            fields.push((field_num, field));
        }
        Ok(fields)
    }

    fn load_onnx_f32_initializers(
        path: &Path,
    ) -> Result<HashMap<String, Vec<f32>>, Box<dyn Error>> {
        let data = fs::read(path)?;
        let mut tensors = HashMap::new();
        for (fn_m, fld_m) in parse_proto_fields(&data)? {
            if fn_m != 7 {
                continue;
            }
            let WireField::Bytes(graph_bytes) = fld_m else {
                continue;
            };
            for (fn_g, fld_g) in parse_proto_fields(graph_bytes)? {
                if fn_g != 5 {
                    continue;
                }
                let WireField::Bytes(tensor_bytes) = fld_g else {
                    continue;
                };
                let mut name = String::new();
                let mut raw: Option<&[u8]> = None;
                let mut float_vals = Vec::new();
                for (fn_t, fld_t) in parse_proto_fields(tensor_bytes)? {
                    match (fn_t, fld_t) {
                        (4, WireField::Bytes(b)) => {
                            for &chunk in b.as_chunks::<4>().0 {
                                float_vals.push(f32::from_le_bytes(chunk));
                            }
                        }
                        (4, WireField::Fixed32(b)) => float_vals.push(f32::from_le_bytes(b)),
                        (8, WireField::Bytes(b)) => {
                            name = String::from_utf8(b.to_vec())?;
                        }
                        (9, WireField::Bytes(b)) => raw = Some(b),
                        _ => {}
                    }
                }
                if name.is_empty() {
                    continue;
                }
                let values = if let Some(b) = raw {
                    b.as_chunks::<4>()
                        .0
                        .iter()
                        .map(|&c| f32::from_le_bytes(c))
                        .collect()
                } else {
                    float_vals
                };
                tensors.insert(name, values);
            }
        }
        Ok(tensors)
    }

    struct BeniOnnxPolicy {
        mean: Vec<f32>,
        std: Vec<f32>,
        gru_w: Vec<f32>, // [3*512, 40]
        gru_r: Vec<f32>, // [3*512, 512]
        gru_b: Vec<f32>, // [6*512]
        w0: Vec<f32>,    // [512, 512]
        b0: Vec<f32>,
        w2: Vec<f32>, // [256, 512]
        b2: Vec<f32>,
        w4: Vec<f32>, // [128, 256]
        b4: Vec<f32>,
        w6: Vec<f32>, // [7, 128]
        b6: Vec<f32>,
        hidden: [f32; HIDDEN_DIM],
    }

    fn take_tensor(
        map: &mut HashMap<String, Vec<f32>>,
        key: &str,
        expected_len: usize,
    ) -> Result<Vec<f32>, String> {
        let v = map
            .remove(key)
            .ok_or_else(|| format!("missing ONNX initializer {key:?}"))?;
        if v.len() != expected_len {
            return Err(format!(
                "ONNX tensor {key:?} length {} != expected {expected_len}",
                v.len()
            ));
        }
        Ok(v)
    }

    fn matvec(w: &[f32], x: &[f32], rows: usize, cols: usize, out: &mut [f32]) {
        for r in 0..rows {
            let row = &w[r * cols..(r + 1) * cols];
            let mut sum = 0.0f32;
            for c in 0..cols {
                sum += row[c] * x[c];
            }
            out[r] = sum;
        }
    }

    fn linear_elu(w: &[f32], b: &[f32], x: &[f32], out: &mut [f32]) {
        let rows = b.len();
        let cols = x.len();
        matvec(w, x, rows, cols, out);
        for (y, &bias) in out.iter_mut().zip(b) {
            let v = *y + bias;
            *y = if v > 0.0 { v } else { v.exp() - 1.0 };
        }
    }

    impl BeniOnnxPolicy {
        fn load(path: &Path) -> Result<Self, Box<dyn Error>> {
            let mut map = load_onnx_f32_initializers(path)?;
            Ok(Self {
                mean: take_tensor(&mut map, "obs_normalizer._mean", OBS_DIM)?,
                std: take_tensor(&mut map, "onnx::Div_97", OBS_DIM)?,
                gru_w: take_tensor(&mut map, "onnx::GRU_115", 3 * HIDDEN_DIM * OBS_DIM)?,
                gru_r: take_tensor(&mut map, "onnx::GRU_116", 3 * HIDDEN_DIM * HIDDEN_DIM)?,
                gru_b: take_tensor(&mut map, "onnx::GRU_117", 6 * HIDDEN_DIM)?,
                w0: take_tensor(&mut map, "mlp.0.weight", 512 * 512)?,
                b0: take_tensor(&mut map, "mlp.0.bias", 512)?,
                w2: take_tensor(&mut map, "mlp.2.weight", 256 * 512)?,
                b2: take_tensor(&mut map, "mlp.2.bias", 256)?,
                w4: take_tensor(&mut map, "mlp.4.weight", 128 * 256)?,
                b4: take_tensor(&mut map, "mlp.4.bias", 128)?,
                w6: take_tensor(&mut map, "mlp.6.weight", ACT_DIM * 128)?,
                b6: take_tensor(&mut map, "mlp.6.bias", ACT_DIM)?,
                hidden: [0.0; HIDDEN_DIM],
            })
        }

        fn predict(&mut self, obs: &[f32; OBS_DIM]) -> [f32; ACT_DIM] {
            let mut x = [0.0f32; OBS_DIM];
            for i in 0..OBS_DIM {
                x[i] = (obs[i] - self.mean[i]) / self.std[i];
            }
            let mut wx = [0.0f32; 3 * HIDDEN_DIM];
            let mut rh = [0.0f32; 3 * HIDDEN_DIM];
            matvec(&self.gru_w, &x, 3 * HIDDEN_DIM, OBS_DIM, &mut wx);
            matvec(
                &self.gru_r,
                &self.hidden,
                3 * HIDDEN_DIM,
                HIDDEN_DIM,
                &mut rh,
            );

            let mut h_next = [0.0f32; HIDDEN_DIM];
            for i in 0..HIDDEN_DIM {
                let z_pre = wx[i] + rh[i] + self.gru_b[i] + self.gru_b[3 * HIDDEN_DIM + i];
                let r_pre = wx[HIDDEN_DIM + i]
                    + rh[HIDDEN_DIM + i]
                    + self.gru_b[HIDDEN_DIM + i]
                    + self.gru_b[4 * HIDDEN_DIM + i];
                let z = 1.0 / (1.0 + (-z_pre).exp());
                let r = 1.0 / (1.0 + (-r_pre).exp());
                let n_pre = wx[2 * HIDDEN_DIM + i]
                    + self.gru_b[2 * HIDDEN_DIM + i]
                    + r * (rh[2 * HIDDEN_DIM + i] + self.gru_b[5 * HIDDEN_DIM + i]);
                let n = n_pre.tanh();
                h_next[i] = (1.0 - z) * n + z * self.hidden[i];
            }
            self.hidden = h_next;

            let mut h1 = [0.0f32; 512];
            let mut h2 = [0.0f32; 256];
            let mut h3 = [0.0f32; 128];
            let mut out = [0.0f32; ACT_DIM];
            linear_elu(&self.w0, &self.b0, &self.hidden, &mut h1);
            linear_elu(&self.w2, &self.b2, &h1, &mut h2);
            linear_elu(&self.w4, &self.b4, &h2, &mut h3);
            matvec(&self.w6, &h3, ACT_DIM, 128, &mut out);
            for (y, &bias) in out.iter_mut().zip(&self.b6) {
                *y += bias;
            }
            out
        }
    }

    /// Returns `(vx, wz, pitch, roll, height, trigger_jump)` for the 15 s full-skill showcase.
    fn script_command(step: usize) -> (f64, f64, f64, f64, f64, bool) {
        let t = (step as f64) * 0.01;
        if t < 0.6 {
            (0.0, 0.0, 0.0, 0.0, 0.11, false)
        } else if t < 1.3 {
            // Crouch + nod forward
            (0.0, 0.0, 0.09, 0.0, 0.10, false)
        } else if t < 2.0 {
            // Rise tall + lean roll
            (0.0, 0.0, -0.06, 0.08, 0.12, false)
        } else if t < 2.6 {
            // Return neutral
            (0.0, 0.0, 0.0, -0.08, 0.11, false)
        } else if t < 4.6 {
            // Brisk forward drive
            (0.95, 0.0, 0.0, 0.0, 0.11, false)
        } else if t < 6.4 {
            // Curved spin turn
            (0.45, 2.4, 0.0, 0.0, 0.11, false)
        } else if t < 7.8 {
            // Reverse drive
            (-0.65, 0.0, 0.0, 0.0, 0.11, false)
        } else if t < 8.8 {
            // Brake & stabilize before standing jump
            (0.0, 0.0, 0.0, 0.0, 0.11, false)
        } else if t < 10.6 {
            // Standing jump at t = 8.80 s
            (0.0, 0.0, 0.0, 0.0, 0.11, step == 880)
        } else if t < 13.0 {
            // Forward drive + running jump at t = 11.40 s
            (0.75, 0.0, 0.0, 0.0, 0.11, step == 1140)
        } else {
            // Slow spin & calm balanced finish
            (
                0.0,
                if t < 13.8 { -2.2 } else { 0.0 },
                0.0,
                0.0,
                0.11,
                false,
            )
        }
    }

    fn prepare_torque_model(mut model: EngineModel) -> Result<EngineModel, String> {
        model.options.timestep = 0.002;
        model.options.iterations = 10;
        model.options.ls_iterations = 20;
        model.substeps_per_control_step = 1;
        for joint in &mut model.joints {
            if joint.kind == JointType::Free {
                continue;
            }
            let spec = motor_spec(&joint.name)?;
            joint.actfrclimited = false;
            if let Some(dof) = model.dofs.get_mut(joint.dofadr) {
                dof.frictionloss = spec.frictionloss;
            }
        }
        for act in &mut model.actuators {
            let target = act
                .target
                .ok_or_else(|| format!("actuator {:?} missing joint target", act.name))?;
            let jname = &model.joints[target].name;
            let spec = motor_spec(jname)?;
            act.dyntype = 0;
            act.gaintype = 0;
            act.biastype = 0;
            act.gainprm = vec![1.0];
            act.biasprm = vec![0.0, 0.0, 0.0];
            act.gear = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
            act.ctrllimited = true;
            act.ctrlrange = [-spec.sim_effort, spec.sim_effort];
            act.forcelimited = false;
        }
        Ok(model)
    }

    fn tensor_to_vec(t: &Tensor<2>) -> Result<Vec<f32>, String> {
        t.clone()
            .into_data()
            .try_to_vec::<f32>()
            .map_err(|e| format!("failed to read tensor data: {e:?}"))
    }

    pub fn run() -> Result<(), Box<dyn Error>> {
        let model_path = PathBuf::from("runs/models/beni.json");
        let onnx_path = PathBuf::from("assets/robots/beni/models/policy.onnx");
        let out_path = PathBuf::from("runs/beni_sim2sim/forest_traj.json");

        let raw_model: EngineModel = serde_json::from_str(&fs::read_to_string(&model_path)?)?;
        let model = prepare_torque_model(raw_model)?;
        let layout = Layout::from_model(&model, "base_link")?;
        let device = ForestEngine::default_device()?;
        let forest = ForestEngine::from_model(&device, &model, &layout)?;
        let mut policy = BeniOnnxPolicy::load(&onnx_path)?;

        // Map joint name -> (qposadr, dofadr, actuator_index, MotorSpec)
        let mut jmap: HashMap<String, (usize, usize, usize, MotorSpec)> = HashMap::new();
        for (a_idx, act) in model.actuators.iter().enumerate() {
            let j_idx = act.target.ok_or("actuator without target joint")?;
            let j = &model.joints[j_idx];
            jmap.insert(
                j.name.clone(),
                (j.qposadr, j.dofadr, a_idx, motor_spec(&j.name)?),
            );
        }
        let action_meta: Vec<(usize, usize, usize, MotorSpec)> = ACTION_JOINTS
            .iter()
            .map(|&n| jmap.get(n).copied().ok_or_else(|| format!("missing {n}")))
            .collect::<Result<_, _>>()?;
        let obs_meta: Vec<(usize, usize, usize, MotorSpec)> = OBS_JOINTS
            .iter()
            .map(|&n| jmap.get(n).copied().ok_or_else(|| format!("missing {n}")))
            .collect::<Result<_, _>>()?;
        let (hy_qadr, hy_vadr, _, _) = *jmap.get("head_yaw_joint").ok_or("missing head_yaw")?;

        let nq = model.nq();
        let nv = model.nv();
        let nu = model.nu();
        let init_qpos_f32: Vec<f32> = model.init_qpos.iter().map(|&v| v as f32).collect();
        let mut state = State {
            qpos: Tensor::from_data(TensorData::new(init_qpos_f32, [1, nq]), &device),
            qvel: Tensor::zeros([1, nv], &device),
            warm: Tensor::zeros([1, nv], &device),
        };
        let domain = Domain {
            friction: Tensor::ones([1], &device),
            com: Tensor::zeros([1, 3], &device),
        };

        let mut last_action = [0.0f32; ACT_DIM];
        let mut delay_buf = vec![[0.0f32; ACT_DIM]; COMMAND_DELAY_STEPS];
        let mut cmd_vx = 0.0f64;
        let mut cmd_wz = 0.0f64;
        let mut cmd_pitch = 0.0f64;
        let mut cmd_roll = 0.0f64;
        let mut cmd_height = 0.11f64;
        let mut jump_frame: i32 = -1;

        let mut traj: Vec<Vec<f64>> = Vec::with_capacity(POLICY_STEPS / 2);
        let mut max_z = 0.0f64;
        let mut max_tilt_deg = 0.0f64;
        let t_start = Instant::now();

        let mut qpos = tensor_to_vec(&state.qpos)?;
        let mut qvel = tensor_to_vec(&state.qvel)?;

        for step in 0..POLICY_STEPS {
            let (tvx, twz, tpitch, troll, theight, trig_jump) = script_command(step);
            if trig_jump {
                jump_frame = 0;
            }
            cmd_vx += (tvx - cmd_vx).clamp(-0.03, 0.03);
            cmd_wz += (twz - cmd_wz).clamp(-0.06, 0.06);
            cmd_pitch += (tpitch - cmd_pitch).clamp(-0.005, 0.005);
            cmd_roll += (troll - cmd_roll).clamp(-0.005, 0.005);
            cmd_height += (theight - cmd_height).clamp(-0.001, 0.001);

            let (qw, qx, qy, qz) = (qpos[3], qpos[4], qpos[5], qpos[6]);
            let mut obs = [0.0f32; OBS_DIM];
            obs[0] = qvel[3];
            obs[1] = qvel[4];
            obs[2] = qvel[5];
            obs[3] = 2.0 * (qw * qy - qx * qz);
            obs[4] = -2.0 * (qy * qz + qw * qx);
            obs[5] = -(1.0 - 2.0 * (qx * qx + qy * qy));
            obs[6] = cmd_vx as f32;
            obs[7] = 0.0;
            obs[8] = cmd_wz as f32;
            for (i, &(qa, va, _, spec)) in obs_meta.iter().enumerate() {
                if i < 5 {
                    obs[9 + i] = qpos[qa] - (spec.default_q as f32);
                }
                obs[14 + i] = qvel[va];
            }
            obs[21..28].copy_from_slice(&last_action);
            obs[28] = cmd_pitch as f32;
            obs[29] = cmd_roll as f32;
            obs[30] = cmd_height as f32;
            obs[31] = 0.0;
            obs[32] = 1.0;
            let hy_q = qpos[hy_qadr];
            let (sh, ch) = hy_q.sin_cos();
            let (gx, gy, gz) = (qvel[3], qvel[4], qvel[5]);
            obs[33] = ch * gx + sh * gy;
            obs[34] = -sh * gx + ch * gy;
            obs[35] = gz + qvel[hy_vadr];
            if jump_frame >= 0 {
                obs[36] = 1.0;
                obs[37] = (jump_frame as f32) / 40.0;
                obs[38] = 0.18;
                obs[39] = 0.0;
            }

            let action = policy.predict(&obs);

            for _ in 0..DECIMATION {
                delay_buf.push(action);
                let delayed = delay_buf.remove(0);
                let mut ctrl_vec = vec![0.0f32; nu];
                for (i, &(qa, va, a_idx, spec)) in action_meta.iter().enumerate() {
                    let tau = compute_motor_torque(
                        spec,
                        f64::from(qpos[qa]),
                        f64::from(qvel[va]),
                        f64::from(delayed[i]),
                    );
                    ctrl_vec[a_idx] = tau as f32;
                }
                let ctrl = Tensor::from_data(TensorData::new(ctrl_vec, [1, nu]), &device);
                state = forest.forward(&state, &ctrl, &domain)?;
                qpos = tensor_to_vec(&state.qpos)?;
                qvel = tensor_to_vec(&state.qvel)?;
            }

            last_action = action;
            if jump_frame >= 0 {
                jump_frame += 1;
                if jump_frame >= 41 {
                    jump_frame = -1;
                }
            }

            let cos_tilt = (1.0 - 2.0 * (f64::from(qpos[4]).powi(2) + f64::from(qpos[5]).powi(2)))
                .clamp(-1.0, 1.0);
            let tilt_deg = cos_tilt.acos().to_degrees();
            max_z = max_z.max(f64::from(qpos[2]));
            max_tilt_deg = max_tilt_deg.max(tilt_deg);

            if step % 2 == 0 {
                traj.push(qpos.iter().map(|&v| f64::from(v)).collect());
            }
            if matches!(
                step,
                120 | 190 | 450 | 630 | 770 | 879 | 908 | 1000 | 1139 | 1168 | 1370 | 1499
            ) {
                println!(
                    "t={:5.2}s pos=({:+.3},{:+.3},{:.3}) vx={:+.2} wz={:+.2} tilt={:4.1}deg",
                    (step as f64) * 0.01,
                    qpos[0],
                    qpos[1],
                    qpos[2],
                    qvel[0],
                    qvel[5],
                    tilt_deg
                );
            }
        }

        let elapsed = t_start.elapsed().as_secs_f64();
        println!(
            "ForestEngine Metal summary: max_z={max_z:.4}m, max_tilt={max_tilt_deg:.1}deg, frames={}, wall={elapsed:.2}s ({:.1}x realtime)",
            traj.len(),
            (POLICY_STEPS as f64 * 0.01) / elapsed.max(1e-6),
        );

        if let Some(parent) = out_path.parent() {
            fs::create_dir_all(parent)?;
        }
        let payload = serde_json::json!({ "hz": 50, "qpos": traj });
        fs::write(&out_path, serde_json::to_string(&payload)?)?;
        println!("Saved trajectory -> {}", out_path.display());
        Ok(())
    }
}

#[cfg(target_os = "macos")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    app::run()
}
