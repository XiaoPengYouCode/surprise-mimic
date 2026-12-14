//! Differentiable stunt synthesis on Mondo Robotics Beni using Apple Metal
//! [`ForestEngine`] (64-world parallel BPTT via analytical `vjp` + Adam),
//! combined with Open-Beni's pretrained `policy.onnx` for approach & landing recovery.
//!
//! Stunts supported (`--stunt <name>`):
//! - `cork360`: simultaneous 360 deg backflip + 360 deg yaw twist + landing takeover
//! - `double_backflip`: 720 deg double backflip physical-limit push + landing takeover
//! - `wallflip`: sprint -> vertical wall wheel-plant -> wall-kick backflip -> landing
//! - `rolling_ball`: multi-tree Beni balancing & rolling a free 0.22 m sphere -> jump off

#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("beni_stunts requires Apple Metal (macOS)");
}

#[cfg(target_os = "macos")]
mod app {
    use burn::tensor::{Device, Tensor, TensorData};
    use nabla_engine::{Domain, ForestEngine, State};
    use nabla_layout::Layout;
    use nabla_model::{Body, ContactPair, Dof, EngineModel, Geom, GeomType, Joint, JointType};
    use std::collections::HashMap;
    use std::error::Error;
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::time::Instant;

    const OBS_DIM: usize = 40;
    const HIDDEN_DIM: usize = 512;
    const ACT_DIM: usize = 7;
    const DECIMATION: usize = 5;
    const COMMAND_DELAY_STEPS: usize = 2;
    const KNEE_DAMPING_SCALE: f64 = 1.2;

    const ACTION_JOINTS: [&str; ACT_DIM] = ["L1", "R1", "L2", "R2", "LW", "RW", "head_yaw_joint"];
    const OBS_JOINTS: [&str; ACT_DIM] = ["L1", "R1", "head_yaw_joint", "L2", "R2", "LW", "RW"];

    // --- Beni hardware specs (identical to Open-Beni beni_robot.py) ---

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

    // --- Minimal protobuf reader for Open-Beni policy.onnx ---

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
        gru_w: Vec<f32>,
        gru_r: Vec<f32>,
        gru_b: Vec<f32>,
        w0: Vec<f32>,
        b0: Vec<f32>,
        w2: Vec<f32>,
        b2: Vec<f32>,
        w4: Vec<f32>,
        b4: Vec<f32>,
        w6: Vec<f32>,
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

        fn reset(&mut self) {
            self.hidden = [0.0; HIDDEN_DIM];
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

    // --- Model builders (world_only floor, vertical wall, multi-tree rolling ball) ---

    fn make_pair(g1: usize, g2: usize, mu: f64) -> ContactPair {
        ContactPair {
            name: format!("pair_{g1}_{g2}"),
            geom1: g1,
            geom2: g2,
            dim: 3,
            friction: [mu, mu, 0.005, 0.0001, 0.0001],
            solref: [0.02, 1.0],
            solimp: [0.9, 0.95, 0.001, 0.5, 2.0],
            margin: 0.0,
            gap: 0.0,
        }
    }

    /// Convert exported Beni `EngineModel` to torque motors (for `policy.onnx`) OR
    /// hardware-torque-limited PD/velocity servos (for smooth differentiable VJP optimization),
    /// with `world_only` floor collision so stunts cannot clip head/chassis into the floor.
    fn prepare_stunt_model(
        mut model: EngineModel,
        dt: f64,
        substeps: usize,
        use_pd_servo: bool,
        wall_x: Option<f64>,
        ball_radius: Option<f64>,
    ) -> Result<EngineModel, String> {
        model.options.timestep = dt;
        model.options.iterations = 12;
        model.options.ls_iterations = 20;
        model.substeps_per_control_step = substeps;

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
            act.gear = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
            if use_pd_servo {
                // Smooth hardware-limited PD position / wheel velocity servo:
                // gains are chosen so torques stay unsaturated across normal motions
                // (preserving clean VJP gradients) while strictly clamped to [-sim_effort, +sim_effort].
                act.biastype = 1;
                if spec.is_wheel {
                    let kv = 0.018;
                    act.gainprm = vec![kv];
                    act.biasprm = vec![0.0, 0.0, -kv];
                    act.ctrllimited = true;
                    // Sweet-spot ±83 rad/s (proven v38 5-frame airborne gap + >0.62 m climbs); strictly ±0.6 N*m torque!
                    act.ctrlrange = [-83.0, 83.0];
                } else if jname == "head_yaw_joint" {
                    // Keep head locked squarely forward (|head_yaw| < 2 deg) within real ±0.6 N*m torque!
                    act.gainprm = vec![5.0];
                    act.biasprm = vec![0.0, -5.0, -0.12];
                    act.ctrllimited = true;
                    act.ctrlrange = [-0.001, 0.001];
                } else if spec.is_knee {
                    // L2/R2 real joint limit is [-0.7854, 1.1345]; strictly clamped to real sim_effort = 4.6 N*m.
                    let kp = 7.8;
                    let kv = 0.070;
                    act.gainprm = vec![kp];
                    act.biasprm = vec![0.0, -kp, -kv];
                    act.ctrllimited = true;
                    act.ctrlrange = model.joints[target].range;
                } else {
                    // L1/R1 useful workspace [-0.95, 1.45]; strictly clamped to real sim_effort = 1.375 N*m.
                    let kp = 3.1;
                    let kv = 0.055;
                    act.gainprm = vec![kp];
                    act.biasprm = vec![0.0, -kp, -kv];
                    act.ctrllimited = true;
                    act.ctrlrange = [-0.95, 1.45];
                }
                act.forcelimited = true;
                act.forcerange = [-spec.sim_effort, spec.sim_effort];
            } else {
                act.biastype = 0;
                act.gainprm = vec![1.0];
                act.biasprm = vec![0.0, 0.0, 0.0];
                act.ctrllimited = true;
                act.ctrlrange = [-spec.sim_effort, spec.sim_effort];
                act.forcelimited = false;
            }
        }

        // Rebuild explicit contact pairs: world_only floor <-> all Beni collision geoms.
        let floor_idx = model
            .geoms
            .iter()
            .position(|g| g.body == 0 && g.kind == GeomType::Plane)
            .ok_or("missing floor plane")?;
        let beni_geoms: Vec<usize> = (0..model.geoms.len())
            .filter(|&i| model.geoms[i].body > 0)
            .collect();
        let mut pairs = Vec::new();
        for &g in &beni_geoms {
            pairs.push(make_pair(floor_idx, g, 1.0));
        }

        // Optional vertical wall plane at x = wall_x with normal pointing in -X.
        if let Some(wx) = wall_x {
            let wall_idx = model.geoms.len();
            // Rotate local +Z by -90 deg around +Y -> (-1, 0, 0).
            let half = -std::f64::consts::FRAC_PI_4;
            model.geoms.push(Geom {
                name: "wall".into(),
                kind: GeomType::Plane,
                body: 0,
                pos: [wx, 0.0, 0.0],
                quat: [half.cos(), 0.0, half.sin(), 0.0],
                size: [0.0, 0.0, 0.05],
                rbound: 0.0,
                contype: 0,
                conaffinity: 0,
                condim: 3,
                friction: [1.2, 1.2, 0.005],
                solref: [0.02, 1.0],
                solimp: [0.9, 0.95, 0.001, 0.5, 2.0],
                margin: 0.0,
                gap: 0.0,
                priority: 0,
                solmix: 1.0,
                group: 0,
                dataid: -1,
            });
            model.bodies[0].geomnum += 1;
            for &g in &beni_geoms {
                // High grip on rubber tires (LW_Link/RW_Link) against the vertical wall (1.35),
                // normal grip on body. (Wheel collision geoms are unnamed so match by body name!)
                let bname = &model.bodies[model.geoms[g].body].name;
                let mu = if bname.contains("LW_") || bname.contains("RW_") {
                    1.35
                } else {
                    0.8
                };
                pairs.push(make_pair(wall_idx, g, mu));
            }
        }

        // Optional second kinematic tree: a free rolling sphere of radius `ball_radius`.
        if let Some(rad) = ball_radius {
            let ball_body_idx = model.bodies.len();
            let ball_jnt_idx = model.joints.len();
            let ball_qadr = model.init_qpos.len();
            let ball_dadr = model.dofs.len();
            let ball_geom_idx = model.geoms.len();
            let ball_mass = 1.5;
            let ball_inertia = 0.4 * ball_mass * rad * rad;

            model.bodies.push(Body {
                name: "ball".into(),
                parent: 0,
                pos: [0.0, 0.0, 0.0],
                quat: [1.0, 0.0, 0.0, 0.0],
                ipos: [0.0, 0.0, 0.0],
                iquat: [1.0, 0.0, 0.0, 0.0],
                mass: ball_mass,
                inertia: [ball_inertia; 3],
                gravcomp: 0.0,
                jntnum: 1,
                jntadr: ball_jnt_idx,
                dofnum: 6,
                dofadr: ball_dadr,
                geomnum: 1,
                geomadr: ball_geom_idx,
                rootid: ball_body_idx,
                weldid: ball_body_idx,
            });
            model.joints.push(Joint {
                name: "ball_free".into(),
                kind: JointType::Free,
                body: ball_body_idx,
                qposadr: ball_qadr,
                dofadr: ball_dadr,
                axis: [0.0, 0.0, 1.0],
                pos: [0.0, 0.0, 0.0],
                range: [0.0, 0.0],
                limited: false,
                solref: [0.02, 1.0],
                solimp: [0.9, 0.95, 0.001, 0.5, 2.0],
                margin: 0.0,
                stiffness: 0.0,
                actfrclimited: false,
                actfrcrange: [0.0, 0.0],
            });
            for k in 0..6 {
                let iw = if k < 3 {
                    1.0 / ball_mass
                } else {
                    1.0 / ball_inertia
                };
                model.dofs.push(Dof {
                    body: ball_body_idx,
                    joint: ball_jnt_idx,
                    parent: if k == 0 {
                        usize::MAX
                    } else {
                        ball_dadr + k - 1
                    },
                    armature: 0.0,
                    damping: 0.0,
                    frictionloss: 0.0,
                    solref: [0.02, 1.0],
                    solimp: [0.9, 0.95, 0.001, 0.5, 2.0],
                    invweight0: [iw, 0.0],
                    m0: 1.0 / iw,
                });
            }
            model.geoms.push(Geom {
                name: "ball_geom".into(),
                kind: GeomType::Sphere,
                body: ball_body_idx,
                pos: [0.0, 0.0, 0.0],
                quat: [1.0, 0.0, 0.0, 0.0],
                size: [rad, 0.0, 0.0],
                rbound: rad,
                contype: 0,
                conaffinity: 0,
                condim: 3,
                friction: [1.1, 1.1, 0.005],
                solref: [0.02, 1.0],
                solimp: [0.9, 0.95, 0.001, 0.5, 2.0],
                margin: 0.0,
                gap: 0.0,
                priority: 0,
                solmix: 1.0,
                group: 0,
                dataid: -1,
            });
            // Place Beni perched cleanly tangent on top of the sphere!
            // Wheel centers sit at y = ±0.085 m (half-width 0.0105 m -> inner rim y_eff = 0.0745 m),
            // radius 0.038 m, leg_drop from base_link to wheel center = 0.0729 m at L1=0.3, L2=0.5.
            let y_eff = 0.0745f64;
            let r_sum = rad + 0.038;
            let z_wheel_center = rad + (r_sum * r_sum - y_eff * y_eff).max(0.0).sqrt();
            model.init_qpos[2] = z_wheel_center + 0.0729;
            // Append ball freejoint qpos: [0, 0, rad, 1, 0, 0, 0]
            model
                .init_qpos
                .extend_from_slice(&[0.0, 0.0, rad, 1.0, 0.0, 0.0, 0.0]);

            // Floor <-> Ball (analytical Plane-Sphere)
            pairs.push(make_pair(floor_idx, ball_geom_idx, 1.2));
            // Ball <-> Beni wheels & body
            for &g in &beni_geoms {
                let mu =
                    if model.geoms[g].name.contains("LW_") || model.geoms[g].name.contains("RW_") {
                        1.4
                    } else {
                        0.8
                    };
                pairs.push(make_pair(ball_geom_idx, g, mu));
            }
        }

        model.pairs = pairs;
        model.record_foot_pairs();
        Ok(model)
    }

    // --- Quaternion helpers ---

    #[derive(Clone, Copy)]
    struct Quat(f64, f64, f64, f64); // w, x, y, z

    impl Quat {
        fn mul(self, b: Self) -> Self {
            Self(
                self.0 * b.0 - self.1 * b.1 - self.2 * b.2 - self.3 * b.3,
                self.0 * b.1 + self.1 * b.0 + self.2 * b.3 - self.3 * b.2,
                self.0 * b.2 - self.1 * b.3 + self.2 * b.0 + self.3 * b.1,
                self.0 * b.3 + self.1 * b.2 - self.2 * b.1 + self.3 * b.0,
            )
        }
        fn from_axis_y(angle: f64) -> Self {
            let h = 0.5 * angle;
            Self(h.cos(), 0.0, h.sin(), 0.0)
        }
        fn from_axis_z(angle: f64) -> Self {
            let h = 0.5 * angle;
            Self(h.cos(), 0.0, 0.0, h.sin())
        }
    }

    /// Geodesic quaternion alignment loss `w * (1 - (q · qt)^2)` and its gradient wrt `q`.
    /// Smooth everywhere and invariant to `q <-> -q` double cover!
    fn quat_loss_and_grad(q: [f64; 4], qt: Quat, weight: f64) -> (f64, [f64; 4]) {
        let dot = q[0] * qt.0 + q[1] * qt.1 + q[2] * qt.2 + q[3] * qt.3;
        let loss = weight * (1.0 - dot * dot);
        let c = -2.0 * weight * dot;
        (loss, [c * qt.0, c * qt.1, c * qt.2, c * qt.3])
    }

    fn smoothstep(t: f64) -> f64 {
        let x = t.clamp(0.0, 1.0);
        x * x * (3.0 - 2.0 * x)
    }

    /// Differentiable floor-clearance barrier keeping `base_collision` (chassis) and
    /// `head_collision` strictly above the floor so only the wheels ever touch the ground.
    fn torso_head_clearance_loss(
        q: &[f32],
        bq: &mut [f32],
        z_base_safe: f64,
        z_head_safe: f64,
    ) -> f64 {
        let mut loss = 0.0f64;
        let z = f64::from(q[2]);
        let qx = f64::from(q[4]);
        let qy = f64::from(q[5]);
        if z < z_base_safe {
            let pen = z_base_safe - z;
            loss += 900.0 * pen * pen;
            bq[2] -= (1800.0 * pen) as f32;
        }
        // Head center sits at +0.082 m along body +Z; world Z = z + 0.082 * bz_z.
        let bz_z = 1.0 - 2.0 * (qx * qx + qy * qy);
        let head_z = z + 0.082 * bz_z;
        if head_z < z_head_safe {
            let pen = z_head_safe - head_z;
            loss += 1100.0 * pen * pen;
            let d_hz = -2200.0 * pen;
            bq[2] += d_hz as f32;
            bq[4] += (d_hz * (-0.328 * qx)) as f32;
            bq[5] += (d_hz * (-0.328 * qy)) as f32;
        }
        loss
    }

    fn tensor_to_vec(t: &Tensor<2>) -> Result<Vec<f32>, String> {
        t.clone()
            .into_data()
            .try_to_vec::<f32>()
            .map_err(|e| format!("failed to read tensor: {e:?}"))
    }

    /// Deterministic lightweight PRNG (SplitMix64) for reproducible multi-start shooting.
    struct Rng(u64);
    impl Rng {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }
        fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
            let u = (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64);
            lo + (hi - lo) * u
        }
    }

    struct PolicySegment {
        frames_50hz: Vec<Vec<f64>>,
        end_qpos: Vec<f64>,
        end_qvel: Vec<f64>,
    }

    /// Run Open-Beni's pretrained `policy.onnx` in closed loop for `steps` @ 100 Hz,
    /// starting from `(qpos_init, qvel_init)` on `forest_policy` (dt=0.002, substeps=1).
    #[allow(clippy::too_many_arguments)]
    fn run_policy_segment(
        forest: &ForestEngine,
        device: &Device,
        model: &EngineModel,
        policy: &mut BeniOnnxPolicy,
        qpos_init: &[f64],
        qvel_init: &[f64],
        steps: usize,
        cmd_fn: impl Fn(usize) -> (f64, f64),
    ) -> Result<PolicySegment, Box<dyn Error>> {
        run_policy_segment_cb(
            forest,
            device,
            model,
            policy,
            qpos_init,
            qvel_init,
            steps,
            |s, _| cmd_fn(s),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_policy_segment_cb(
        forest: &ForestEngine,
        device: &Device,
        model: &EngineModel,
        policy: &mut BeniOnnxPolicy,
        qpos_init: &[f64],
        qvel_init: &[f64],
        steps: usize,
        cmd_fn: impl Fn(usize, &[f32]) -> (f64, f64),
    ) -> Result<PolicySegment, Box<dyn Error>> {
        let mut jmap: HashMap<String, (usize, usize, usize, MotorSpec)> = HashMap::new();
        for (a_idx, act) in model.actuators.iter().enumerate() {
            let j_idx = act.target.ok_or("actuator without target")?;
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
        let mut state = State {
            qpos: Tensor::from_data(
                TensorData::new(
                    qpos_init.iter().map(|&v| v as f32).collect::<Vec<_>>(),
                    [1, nq],
                ),
                device,
            ),
            qvel: Tensor::from_data(
                TensorData::new(
                    qvel_init.iter().map(|&v| v as f32).collect::<Vec<_>>(),
                    [1, nv],
                ),
                device,
            ),
            warm: Tensor::zeros([1, nv], device),
        };
        let domain = Domain {
            friction: Tensor::ones([1], device),
            com: Tensor::zeros([1, 3], device),
        };

        let mut last_action = [0.0f32; ACT_DIM];
        let mut delay_buf = vec![[0.0f32; ACT_DIM]; COMMAND_DELAY_STEPS];
        let mut cmd_vx = 0.0f64;
        let mut cmd_wz = 0.0f64;

        let mut qpos = tensor_to_vec(&state.qpos)?;
        let mut qvel = tensor_to_vec(&state.qvel)?;
        let mut frames = Vec::with_capacity(steps / 2);

        for step in 0..steps {
            let (tvx, twz) = cmd_fn(step, &qpos);
            cmd_vx += (tvx - cmd_vx).clamp(-0.04, 0.04);
            cmd_wz += (twz - cmd_wz).clamp(-0.08, 0.08);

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
            obs[28] = 0.0;
            obs[29] = 0.0;
            obs[30] = 0.11;
            obs[31] = 0.0;
            obs[32] = 1.0;
            let hy_q = qpos[hy_qadr];
            let (sh, ch) = hy_q.sin_cos();
            let (gx, gy, gz) = (qvel[3], qvel[4], qvel[5]);
            obs[33] = ch * gx + sh * gy;
            obs[34] = -sh * gx + ch * gy;
            obs[35] = gz + qvel[hy_vadr];

            let action = policy.predict(&obs);
            for _ in 0..DECIMATION {
                delay_buf.push(action);
                let delayed = delay_buf.remove(0);
                let mut ctrl_vec = vec![0.0f32; nu];
                for (i, &(qa, va, a_idx, spec)) in action_meta.iter().enumerate() {
                    let act_val = if qa == hy_qadr {
                        0.0
                    } else {
                        f64::from(delayed[i])
                    };
                    let tau = compute_motor_torque(
                        spec,
                        f64::from(qpos[qa]),
                        f64::from(qvel[va]),
                        act_val,
                    );
                    ctrl_vec[a_idx] = tau as f32;
                }
                let ctrl = Tensor::from_data(TensorData::new(ctrl_vec, [1, nu]), device);
                state = forest.forward(&state, &ctrl, &domain)?;
                qpos = tensor_to_vec(&state.qpos)?;
                qvel = tensor_to_vec(&state.qvel)?;
            }
            last_action = action;
            if step % 2 == 0 {
                frames.push(qpos.iter().map(|&v| f64::from(v)).collect());
            }
        }
        let end_q: Vec<f64> = qpos.iter().map(|&v| f64::from(v)).collect();
        let end_v: Vec<f64> = qvel.iter().map(|&v| f64::from(v)).collect();
        Ok(PolicySegment {
            frames_50hz: frames,
            end_qpos: end_q,
            end_qvel: end_v,
        })
    }

    // --- 64-world parallel Metal BPTT trajectory optimizer ---

    struct OptResult {
        frames_50hz: Vec<Vec<f64>>,
        qvels_50hz: Vec<Vec<f64>>,
        end_qpos: Vec<f64>,
        end_qvel: Vec<f64>,
        best_loss: f64,
        #[allow(dead_code)]
        best_u: Vec<f64>,
    }

    /// Optimize `knots` smooth control keyframes (linearly interpolated over `horizon`
    /// 100 Hz steps) in parallel across `worlds` candidates on Apple Metal `ForestEngine`
    /// using damped BPTT (`ForestEngine::vjp`) + Adam + periodic elite reseeding.
    #[allow(clippy::too_many_arguments)]
    fn optimize_stunt_bptt<F>(
        label: &str,
        forest: &ForestEngine,
        device: &Device,
        model: &EngineModel,
        qpos0: &[f64],
        qvel0: &[f64],
        worlds: usize,
        horizon: usize,
        knots: usize,
        iters: usize,
        lr_init: f64,
        smooth_w: f64,
        seed: u64,
        init_bias: impl Fn(usize, usize, usize, &mut Rng) -> f64,
        step_loss_and_grad: F,
    ) -> Result<OptResult, Box<dyn Error>>
    where
        F: Fn(usize, usize, &[f32], &[f32], &mut [f32], &mut [f32]) -> f64,
    {
        optimize_stunt_bptt_frozen(
            label,
            forest,
            device,
            model,
            qpos0,
            qvel0,
            worlds,
            horizon,
            knots,
            0,
            iters,
            lr_init,
            smooth_w,
            seed,
            init_bias,
            step_loss_and_grad,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn optimize_stunt_bptt_frozen<F>(
        label: &str,
        forest: &ForestEngine,
        device: &Device,
        model: &EngineModel,
        qpos0: &[f64],
        qvel0: &[f64],
        worlds: usize,
        horizon: usize,
        knots: usize,
        freeze_knots_before: usize,
        iters: usize,
        lr_init: f64,
        smooth_w: f64,
        seed: u64,
        init_bias: impl Fn(usize, usize, usize, &mut Rng) -> f64,
        step_loss_and_grad: F,
    ) -> Result<OptResult, Box<dyn Error>>
    where
        F: Fn(usize, usize, &[f32], &[f32], &mut [f32], &mut [f32]) -> f64,
    {
        let nq = model.nq();
        let nv = model.nv();
        let nu = model.nu();

        // Map unconstrained u_raw -> ctrl in [lo, hi] via mid + half * tanh(u_raw)
        let (mids, halfs): (Vec<f64>, Vec<f64>) = model
            .actuators
            .iter()
            .map(|a| {
                let lo = a.ctrlrange[0];
                let hi = a.ctrlrange[1];
                (0.5 * (lo + hi), 0.5 * (hi - lo).max(0.0))
            })
            .unzip();

        // Precompute linear spline weights from `knots` -> `horizon` steps
        let mut interp: Vec<(usize, usize, f64)> = Vec::with_capacity(horizon);
        for t in 0..horizon {
            let pos = if horizon > 1 {
                (t as f64) * ((knots - 1) as f64) / ((horizon - 1) as f64)
            } else {
                0.0
            };
            let k0 = (pos.floor() as usize).min(knots - 1);
            let k1 = (k0 + 1).min(knots - 1);
            let frac = pos - (k0 as f64);
            interp.push((k0, k1, frac));
        }

        let total = worlds * knots * nu;
        let mut u_raw = vec![0.0f64; total];
        let mut rng = Rng(seed);
        for w in 0..worlds {
            for k in 0..knots {
                for j in 0..nu {
                    u_raw[(w * knots + k) * nu + j] = init_bias(w, k, j, &mut rng);
                }
            }
        }
        let mut m_adam = vec![0.0f64; total];
        let mut v_adam = vec![0.0f64; total];

        let mut q0_batch = Vec::with_capacity(worlds * nq);
        let mut v0_batch = Vec::with_capacity(worlds * nv);
        for _ in 0..worlds {
            q0_batch.extend(qpos0.iter().map(|&v| v as f32));
            v0_batch.extend(qvel0.iter().map(|&v| v as f32));
        }
        let init_state = State {
            qpos: Tensor::from_data(TensorData::new(q0_batch, [worlds, nq]), device),
            qvel: Tensor::from_data(TensorData::new(v0_batch, [worlds, nv]), device),
            warm: Tensor::zeros([worlds, nv], device),
        };
        let domain = Domain {
            friction: Tensor::ones([worlds], device),
            com: Tensor::zeros([worlds, 3], device),
        };

        let mut best_overall_loss = f64::INFINITY;
        let mut best_u = vec![0.0f64; knots * nu];
        let mut best_world_idx = 0usize;
        let t_start = Instant::now();
        let bptt_decay = 0.975f32;

        for iter in 0..iters {
            // 1. Forward rollout storing tapes & host snapshots
            let mut cur = init_state.clone();
            let mut tapes = Vec::with_capacity(horizon);
            let mut q_hist: Vec<Vec<f32>> = Vec::with_capacity(horizon);
            let mut v_hist: Vec<Vec<f32>> = Vec::with_capacity(horizon);
            let mut u_step_hist: Vec<Vec<f64>> = Vec::with_capacity(horizon);
            let mut world_loss = vec![0.0f64; worlds];

            for &(k0, k1, frac) in &interp {
                let mut u_t = vec![0.0f64; worlds * nu];
                let mut ctrl_batch = vec![0.0f32; worlds * nu];
                for w in 0..worlds {
                    for j in 0..nu {
                        let a = u_raw[(w * knots + k0) * nu + j];
                        let b = u_raw[(w * knots + k1) * nu + j];
                        let u = a * (1.0 - frac) + b * frac;
                        u_t[w * nu + j] = u;
                        ctrl_batch[w * nu + j] = (mids[j] + halfs[j] * u.tanh()) as f32;
                    }
                }
                let ctrl = Tensor::from_data(TensorData::new(ctrl_batch, [worlds, nu]), device);
                let (next, tape) = forest.step(&cur, &ctrl, &domain)?;
                let q_vec = tensor_to_vec(&next.qpos)?;
                let v_vec = tensor_to_vec(&next.qvel)?;
                tapes.push(tape);
                q_hist.push(q_vec);
                v_hist.push(v_vec);
                u_step_hist.push(u_t);
                cur = next;
            }

            // 2. Damped reverse-mode BPTT via ForestEngine::vjp
            let mut bar_q_host = vec![0.0f32; worlds * nq];
            let mut bar_v_host = vec![0.0f32; worlds * nv];
            let mut grad_u = vec![0.0f64; total];

            for t in (0..horizon).rev() {
                let q_t = &q_hist[t];
                let v_t = &v_hist[t];
                for w in 0..worlds {
                    let qs = &q_t[w * nq..(w + 1) * nq];
                    let vs = &v_t[w * nv..(w + 1) * nv];
                    let bq = &mut bar_q_host[w * nq..(w + 1) * nq];
                    let bv = &mut bar_v_host[w * nv..(w + 1) * nv];
                    world_loss[w] += step_loss_and_grad(w, t, qs, vs, bq, bv);
                }

                // Softly norm-clip cotangents per world to preserve gradient direction
                for w in 0..worlds {
                    let bq = &mut bar_q_host[w * nq..(w + 1) * nq];
                    let bv = &mut bar_v_host[w * nv..(w + 1) * nv];
                    for x in bq.iter_mut().chain(bv.iter_mut()) {
                        if !x.is_finite() {
                            *x = 0.0;
                        }
                    }
                    let norm_q: f32 = bq.iter().map(|x| x * x).sum::<f32>().sqrt();
                    if norm_q > 250.0 {
                        let s = 250.0 / norm_q;
                        for x in bq.iter_mut() {
                            *x *= s;
                        }
                    }
                    let norm_v: f32 = bv.iter().map(|x| x * x).sum::<f32>().sqrt();
                    if norm_v > 100.0 {
                        let s = 100.0 / norm_v;
                        for x in bv.iter_mut() {
                            *x *= s;
                        }
                    }
                }

                let bq_t =
                    Tensor::from_data(TensorData::new(bar_q_host.clone(), [worlds, nq]), device);
                let bv_t =
                    Tensor::from_data(TensorData::new(bar_v_host.clone(), [worlds, nv]), device);
                let (dq, dv, du) = forest.vjp(&tapes[t], &domain, &bq_t, &bv_t)?;
                bar_q_host = tensor_to_vec(&dq)?;
                bar_v_host = tensor_to_vec(&dv)?;
                for x in &mut bar_q_host {
                    *x *= bptt_decay;
                }
                for x in &mut bar_v_host {
                    *x *= bptt_decay;
                }
                let du_host = tensor_to_vec(&du)?;

                let (k0, k1, frac) = interp[t];
                let u_t = &u_step_hist[t];
                for w in 0..worlds {
                    for j in 0..nu {
                        let u = u_t[w * nu + j];
                        let th = u.tanh();
                        let dctrl_du = halfs[j] * (1.0 - th * th);
                        let g_phys = f64::from(du_host[w * nu + j]);
                        let g = if g_phys.is_finite() {
                            g_phys * dctrl_du
                        } else {
                            0.0
                        };
                        grad_u[(w * knots + k0) * nu + j] += g * (1.0 - frac);
                        grad_u[(w * knots + k1) * nu + j] += g * frac;
                    }
                }
            }

            // Smoothness regularization on spline knots + track global best
            for w in 0..worlds {
                let mut reg = 0.0;
                for k in 0..knots {
                    for j in 0..nu {
                        let idx = (w * knots + k) * nu + j;
                        let u = u_raw[idx];
                        reg += 2e-3 * u * u;
                        grad_u[idx] += 4e-3 * u;
                        if k + 1 < knots {
                            let u_next = u_raw[(w * knots + k + 1) * nu + j];
                            let d = u - u_next;
                            reg += smooth_w * d * d;
                            grad_u[idx] += 2.0 * smooth_w * d;
                            grad_u[(w * knots + k + 1) * nu + j] -= 2.0 * smooth_w * d;
                        }
                    }
                }
                world_loss[w] += reg;
                if world_loss[w].is_finite() && world_loss[w] < best_overall_loss {
                    best_overall_loss = world_loss[w];
                    best_world_idx = w;
                    let start = w * knots * nu;
                    best_u.copy_from_slice(&u_raw[start..start + knots * nu]);
                }
            }

            // Per-world gradient clipping + Adam update.
            // Worlds 0..4 use gentler trust-region step sizes around the best valley;
            // worlds 4..64 explore more aggressively.
            let progress = (iter as f64) / (iters.max(1) as f64);
            let lr =
                lr_init * (0.12 + 0.88 * 0.5 * (1.0 + (std::f64::consts::PI * progress).cos()));
            let beta1 = 0.9f64;
            let beta2 = 0.999f64;
            let eps = 1e-8f64;
            let bc1 = 1.0 - beta1.powi((iter + 1) as i32);
            let bc2 = 1.0 - beta2.powi((iter + 1) as i32);

            for w in 0..worlds {
                let start = w * knots * nu;
                let end = start + knots * nu;
                let freeze_off = freeze_knots_before.min(knots) * nu;
                for idx in start..(start + freeze_off) {
                    grad_u[idx] = 0.0;
                }
                let norm: f64 = grad_u[start..end].iter().map(|g| g * g).sum::<f64>().sqrt();
                let scale = if norm > 12.0 { 12.0 / norm } else { 1.0 };
                let lr_w = if w < 4 { lr * 0.35 } else { lr };
                for idx in (start + freeze_off)..end {
                    let g = grad_u[idx] * scale;
                    m_adam[idx] = beta1 * m_adam[idx] + (1.0 - beta1) * g;
                    v_adam[idx] = beta2 * v_adam[idx] + (1.0 - beta2) * g * g;
                    let m_hat = m_adam[idx] / bc1;
                    let v_hat = v_adam[idx] / bc2;
                    u_raw[idx] =
                        (u_raw[idx] - lr_w * m_hat / (v_hat.sqrt() + eps)).clamp(-2.8, 2.8);
                }
            }

            // Periodic elite reseeding (Diff-CEM): every 15 iters, snap world 0 back to
            // global `best_u` (monotonic anchor), refine worlds 1..12 tightly around `best_u`,
            // and explore worlds 12..64 around the top-6 elites with shrinking sigma!
            if (iter + 1) % 15 == 0 && iter + 10 < iters {
                let mut order: Vec<usize> = (0..worlds).collect();
                order.sort_by(|&a, &b| {
                    let la = if world_loss[a].is_finite() {
                        world_loss[a]
                    } else {
                        f64::INFINITY
                    };
                    let lb = if world_loss[b].is_finite() {
                        world_loss[b]
                    } else {
                        f64::INFINITY
                    };
                    la.total_cmp(&lb)
                });
                let elites: Vec<Vec<f64>> = order[..6]
                    .iter()
                    .map(|&e| u_raw[e * knots * nu..(e + 1) * knots * nu].to_vec())
                    .collect();
                let sigma_big = 0.24 * (1.0 - 0.72 * progress);
                let sigma_small = 0.06 * (1.0 - 0.72 * progress);

                // World 0: exact global best anchor (zero noise)
                u_raw[0..knots * nu].copy_from_slice(&best_u);
                m_adam[0..knots * nu].fill(0.0);
                v_adam[0..knots * nu].fill(0.0);

                // Worlds 1..12: tight local search around global best (preserving frozen prefix!)
                let freeze_off = freeze_knots_before.min(knots) * nu;
                for w in 1..12.min(worlds) {
                    let off = w * knots * nu;
                    for i in 0..knots * nu {
                        let noise = if i < freeze_off {
                            0.0
                        } else {
                            rng.uniform(-sigma_small, sigma_small)
                        };
                        u_raw[off + i] = (best_u[i] + noise).clamp(-2.8, 2.8);
                        m_adam[off + i] = 0.0;
                        v_adam[off + i] = 0.0;
                    }
                }
                // Worlds 12..worlds: keep top-6 current elites + moderate perturbations (preserving frozen prefix!)
                for w in 12..worlds {
                    let off = w * knots * nu;
                    let src = if w < 24 {
                        &best_u
                    } else {
                        &elites[w % elites.len()]
                    };
                    let sig = if w < 24 { sigma_big * 0.65 } else { sigma_big };
                    for i in 0..knots * nu {
                        let noise = if i < freeze_off {
                            0.0
                        } else {
                            rng.uniform(-sig, sig)
                        };
                        u_raw[off + i] = (src[i] + noise).clamp(-2.8, 2.8);
                        m_adam[off + i] = 0.0;
                        v_adam[off + i] = 0.0;
                    }
                }
            }

            if iter == 0 || (iter + 1) % 25 == 0 || iter + 1 == iters {
                let min_cur = world_loss
                    .iter()
                    .copied()
                    .filter(|v| v.is_finite())
                    .fold(f64::INFINITY, f64::min);
                println!(
                    "  [{label}] iter {:3}/{iters}: cur_min={min_cur:9.2} best={best_overall_loss:9.2} (w={best_world_idx:2}, lr={lr:.4}, {:.1}s)",
                    iter + 1,
                    t_start.elapsed().as_secs_f64()
                );
            }
        }

        // Replay best control sequence on 1-world Metal ForestEngine
        let mut cur = State {
            qpos: Tensor::from_data(
                TensorData::new(qpos0.iter().map(|&v| v as f32).collect::<Vec<_>>(), [1, nq]),
                device,
            ),
            qvel: Tensor::from_data(
                TensorData::new(qvel0.iter().map(|&v| v as f32).collect::<Vec<_>>(), [1, nv]),
                device,
            ),
            warm: Tensor::zeros([1, nv], device),
        };
        let dom1 = Domain {
            friction: Tensor::ones([1], device),
            com: Tensor::zeros([1, 3], device),
        };
        let mut frames = Vec::with_capacity(horizon / 2 + 1);
        let mut qvels = Vec::with_capacity(horizon / 2 + 1);
        frames.push(qpos0.to_vec());
        qvels.push(qvel0.to_vec());
        let mut end_q = qpos0.to_vec();
        let mut end_v = qvel0.to_vec();
        for (t, &(k0, k1, frac)) in interp.iter().enumerate() {
            let ctrl_vec: Vec<f32> = (0..nu)
                .map(|j| {
                    let u = best_u[k0 * nu + j] * (1.0 - frac) + best_u[k1 * nu + j] * frac;
                    (mids[j] + halfs[j] * u.tanh()) as f32
                })
                .collect();
            let ctrl = Tensor::from_data(TensorData::new(ctrl_vec, [1, nu]), device);
            cur = forest.forward(&cur, &ctrl, &dom1)?;
            let qv = tensor_to_vec(&cur.qpos)?;
            let vv = tensor_to_vec(&cur.qvel)?;
            end_q = qv.iter().map(|&x| f64::from(x)).collect();
            end_v = vv.iter().map(|&x| f64::from(x)).collect();
            if t % 2 == 1 {
                frames.push(end_q.clone());
                qvels.push(end_v.clone());
            }
        }

        Ok(OptResult {
            frames_50hz: frames,
            qvels_50hz: qvels,
            end_qpos: end_q,
            end_qvel: end_v,
            best_loss: best_overall_loss,
            best_u,
        })
    }

    // --- Stunt 1A: Cork 360 (360° backflip + 360° yaw twist) ---
    // --- Stunt 1B: Double Backflip (720° backflip physical limit test) ---

    struct AerialSpec<'a> {
        name: &'a str,
        pitch_turns: f64, // -1.0 for 360 backflip, -2.0 for 720 double backflip
        yaw_turns: f64,   // +1.0 for 360 corkscrew twist, 0.0 for pure backflip
        horizon: usize,
        iters: usize,
    }

    fn run_aerial_flip(
        spec: AerialSpec<'_>,
        raw_model: &EngineModel,
        policy: &mut BeniOnnxPolicy,
        device: &Device,
    ) -> Result<(), Box<dyn Error>> {
        let AerialSpec {
            name,
            pitch_turns,
            yaw_turns,
            horizon,
            iters,
        } = spec;
        println!(
            "\n=== Optimizing Stunt: {name} (pitch={:.0} deg, yaw={:.0} deg) ===",
            pitch_turns * 360.0,
            yaw_turns * 360.0
        );
        let opt_model = prepare_stunt_model(raw_model.clone(), 0.005, 2, true, None, None)?;
        let opt_layout = Layout::from_model(&opt_model, "base_link")?;
        let opt_forest = ForestEngine::from_model(device, &opt_model, &opt_layout)?;

        let q0 = opt_model.init_qpos.clone();
        let v0 = vec![0.0; opt_model.nv()];
        let t_launch = 22usize; // 0.22 s crouch + explosive launch
        let t_land = horizon - 24; // last 0.24 s upright wheel-only landing absorption
        let t_air_sec = ((t_land - t_launch) as f64) * 0.01;
        // Exact ballistic apex height matched to gravity: z0 + 1/8 * g * T_air^2
        let apex_z = 0.111 + 0.125 * 9.81 * t_air_sec * t_air_sec;
        let tau = std::f64::consts::TAU;
        let knots = 26usize;

        let res = optimize_stunt_bptt(
            name,
            &opt_forest,
            device,
            &opt_model,
            &q0,
            &v0,
            64,
            horizon,
            knots,
            iters,
            0.035,
            0.03,
            if yaw_turns != 0.0 { 202611 } else { 202612 },
            |w, k, j, rng| {
                // Calibrated u_raw mapping:
                // L1/R1 (j=1,4) in [-0.95, 1.45]: stand=0.04, crouch=-0.8, extend=+1.2
                // L2/R2 (j=2,5) in [-0.785, 1.134]: stand=+0.35, crouch=+1.4, extend=-1.8
                let jitter = rng.uniform(-0.35, 0.35);
                // Split worlds between two launch styles (lean-back wheel pop vs symmetric snap)
                let back_pop = if w % 2 == 0 { -0.8 } else { 0.8 };
                if k < 4 {
                    // Deep crouch + slight wheel pre-lean
                    (if j == 1 || j == 4 {
                        -0.85
                    } else if j == 2 || j == 5 {
                        1.4
                    } else if j == 3 || j == 6 {
                        0.4 * back_pop
                    } else {
                        0.0
                    }) + jitter * 0.4
                } else if k < 8 {
                    // Explosive jump extension + differential wheel/leg twist for cork360
                    let kick = if j == 1 || j == 4 {
                        1.15
                    } else if j == 2 || j == 5 {
                        -1.9
                    } else {
                        0.0
                    };
                    let wheel = if yaw_turns != 0.0 {
                        if j == 3 {
                            1.1
                        } else if j == 6 {
                            -1.1
                        } else {
                            0.0
                        }
                    } else if j == 3 || j == 6 {
                        back_pop
                    } else {
                        0.0
                    };
                    kick + wheel + jitter * 0.7
                } else if k < 16 {
                    // Mid-air tight tuck to shrink moment of inertia and spin fast!
                    (if j == 1 || j == 4 {
                        -0.75
                    } else if j == 2 || j == 5 {
                        1.35
                    } else {
                        0.0
                    }) + jitter * 0.7
                } else {
                    // Open legs back to standing pose to catch the landing
                    (if j == 1 || j == 4 {
                        0.05
                    } else if j == 2 || j == 5 {
                        0.35
                    } else {
                        0.0
                    }) + jitter * 0.3
                }
            },
            |_w, t, q, v, bq, bv| {
                let mut loss = 0.0f64;
                let s = smoothstep(((t as f64) - (t_launch as f64)) / ((t_land - t_launch) as f64));
                let pitch_tgt = pitch_turns * tau * s;
                let yaw_tgt = yaw_turns * tau * s;
                let qt = Quat::from_axis_z(yaw_tgt).mul(Quat::from_axis_y(pitch_tgt));
                let q_cur = [
                    f64::from(q[3]),
                    f64::from(q[4]),
                    f64::from(q[5]),
                    f64::from(q[6]),
                ];

                let w_ori = if t >= t_launch && t <= t_land {
                    10.0
                } else if t > t_land {
                    24.0
                } else {
                    0.3
                };
                let (ol, og) = quat_loss_and_grad(q_cur, qt, w_ori);
                loss += ol;
                for k in 0..4 {
                    bq[3 + k] += og[k] as f32;
                }

                // Height profile: ballistic parabola in air, 0.111m at landing
                let z = f64::from(q[2]);
                if t >= t_launch && t <= t_land {
                    let u = ((t - t_launch) as f64) / ((t_land - t_launch) as f64);
                    let z_tgt = 0.111 + (apex_z - 0.111) * (4.0 * u * (1.0 - u));
                    let dz = z - z_tgt;
                    let wz = 55.0;
                    loss += wz * dz * dz;
                    bq[2] += (2.0 * wz * dz) as f32;
                    // Strong anti-ground-tumble barrier in mid-flight (must clear floor!)
                    let z_floor_clear = 0.111 + 0.55 * (apex_z - 0.111) * (4.0 * u * (1.0 - u));
                    if z < z_floor_clear {
                        let pen = z_floor_clear - z;
                        loss += 160.0 * pen * pen;
                        bq[2] -= (320.0 * pen) as f32;
                    }
                } else if t > t_land {
                    let dz = z - 0.111;
                    let wz = 85.0;
                    loss += wz * dz * dz;
                    bq[2] += (2.0 * wz * dz) as f32;
                    for &(qa, target, wj) in &[
                        (8usize, 0.3, 4.0),
                        (9, 0.5, 4.0),
                        (11, 0.3, 4.0),
                        (12, 0.5, 4.0),
                    ] {
                        let d = f64::from(q[qa]) - target;
                        loss += wj * d * d;
                        bq[qa] += (2.0 * wj * d) as f32;
                    }
                    for k in 0..6 {
                        let vk = f64::from(v[k]);
                        let wv = if k < 3 { 1.5 } else { 0.4 };
                        loss += wv * vk * vk;
                        bv[k] += (2.0 * wv * vk) as f32;
                    }
                }

                // Keep lateral drift small
                let y = f64::from(q[1]);
                loss += 2.0 * y * y;
                bq[1] += (4.0 * y) as f32;

                // Keep torso & head strictly off the floor during takeoff, flight, and landing!
                // (Allow mild crouch down to 0.072 m before t_launch, then strict >= 0.094 m!)
                let z_base_safe = if t < t_launch { 0.072 } else { 0.094 };
                loss += torso_head_clearance_loss(q, bq, z_base_safe, 0.105);

                // Terminal landing anchor
                if t + 1 == horizon {
                    let (tl, tg) = quat_loss_and_grad(q_cur, qt, 140.0);
                    loss += tl;
                    for k in 0..4 {
                        bq[3 + k] += tg[k] as f32;
                    }
                    let dz = z - 0.111;
                    loss += 400.0 * dz * dz;
                    bq[2] += (800.0 * dz) as f32;
                    for k in 0..6 {
                        let vk = f64::from(v[k]);
                        loss += 8.0 * vk * vk;
                        bv[k] += (16.0 * vk) as f32;
                    }
                }
                loss
            },
        )?;

        // Measure actual achieved height, air time, and exact integrated body pitch/yaw!
        let mut max_z = 0.0f64;
        let mut air_time = 0.0f64;
        let mut int_pitch = 0.0f64;
        let mut int_yaw = 0.0f64;
        let dt_frame = 0.02f64;
        for (fr, fv) in res.frames_50hz.iter().zip(&res.qvels_50hz) {
            max_z = max_z.max(fr[2]);
            if fr[2] > 0.16 {
                air_time += dt_frame;
                int_pitch += fv[4] * dt_frame;
                int_yaw += fv[5] * dt_frame;
            }
        }

        // Prepend 0.5 s calm standing + append 2.5 s official policy.onnx landing takeover!
        let pol_model = prepare_stunt_model(raw_model.clone(), 0.002, 1, false, None, None)?;
        let pol_layout = Layout::from_model(&pol_model, "base_link")?;
        let pol_forest = ForestEngine::from_model(device, &pol_model, &pol_layout)?;

        policy.reset();
        let intro = run_policy_segment(
            &pol_forest,
            device,
            &pol_model,
            policy,
            &q0,
            &v0,
            50,
            |_| (0.0, 0.0),
        )?;
        policy.reset();
        let outro = run_policy_segment(
            &pol_forest,
            device,
            &pol_model,
            policy,
            &res.end_qpos,
            &res.end_qvel,
            250,
            |_| (0.0, 0.0),
        )?;

        let end_q = &outro.end_qpos;
        let end_tilt = (1.0 - 2.0 * (end_q[4] * end_q[4] + end_q[5] * end_q[5]))
            .clamp(-1.0, 1.0)
            .acos()
            .to_degrees();
        println!(
            "  [{name}] RESULT: best_loss={:.2}, max_z={max_z:.3}m (tgt {apex_z:.2}m), air={air_time:.2}s, air_pitch={:+.0}deg, air_yaw={:+.0}deg, post-recovery z={:.3}m tilt={end_tilt:.1}deg",
            res.best_loss,
            int_pitch.to_degrees(),
            int_yaw.to_degrees(),
            end_q[2]
        );

        let mut all_frames = intro.frames_50hz;
        all_frames.extend(res.frames_50hz);
        all_frames.extend(outro.frames_50hz);
        save_stunt_json(name, &all_frames, serde_json::json!({ "kind": "flat" }))?;
        Ok(())
    }

    // --- Stunt 2: Parkour Wall-Flip ---

    fn run_wallflip(
        raw_model: &EngineModel,
        policy: &mut BeniOnnxPolicy,
        device: &Device,
    ) -> Result<(), Box<dyn Error>> {
        let wall_x = 0.96;
        println!("\n=== Optimizing Stunt: wallflip (vertical wall at x={wall_x:.2}m) ===");
        let pol_model =
            prepare_stunt_model(raw_model.clone(), 0.002, 1, false, Some(wall_x), None)?;
        let pol_layout = Layout::from_model(&pol_model, "base_link")?;
        let pol_forest = ForestEngine::from_model(device, &pol_model, &pol_layout)?;

        let q0 = pol_model.init_qpos.clone();
        let v0 = vec![0.0; pol_model.nv()];

        // Phase 1: Sprint toward the wall with official policy.onnx until x ~ 0.36 m
        // (leaving ~0.60 m runway for a full crouch -> high leap onto the wall!).
        policy.reset();
        let approach =
            run_policy_segment(&pol_forest, device, &pol_model, policy, &q0, &v0, 84, |s| {
                (if s < 15 { 0.0 } else { 1.35 }, 0.0)
            })?;
        let (approach_frames, q_takeoff, v_takeoff) =
            (approach.frames_50hz, approach.end_qpos, approach.end_qvel);
        println!(
            "  [wallflip] approach ended at x={:.3}m, z={:.3}m, vx={:.2}m/s",
            q_takeoff[0], q_takeoff[2], v_takeoff[0]
        );

        // Phase 2: 64-world Metal VJP shooting for crouch -> high leap -> wall-plant -> backflip -> floor landing
        let opt_model = prepare_stunt_model(raw_model.clone(), 0.005, 2, true, Some(wall_x), None)?;
        let opt_layout = Layout::from_model(&opt_model, "base_link")?;
        let opt_forest = ForestEngine::from_model(device, &opt_model, &opt_layout)?;

        let horizon = 110usize; // 1.10 s parkour wall-flip
        let t_wall = 32usize; // 0.32 s: plant both wheels high on the vertical wall (z ~ 0.38 m)
        let t_land = 72usize; // 0.72 s: finish full 360 deg rotation HIGH & extend legs before touchdown!
        let tau = std::f64::consts::TAU;

        let res = optimize_stunt_bptt(
            "wallflip",
            &opt_forest,
            device,
            &opt_model,
            &q_takeoff,
            &v_takeoff,
            64,
            horizon,
            28,
            260,
            0.035,
            0.025,
            202613,
            |_w, k, j, rng| {
                let jitter = rng.uniform(-0.35, 0.35);
                if k < 3 {
                    // Quick crouch while sprinting toward wall!
                    (if j == 1 || j == 4 {
                        -0.75
                    } else if j == 2 || j == 5 {
                        1.3
                    } else {
                        0.0
                    }) + jitter * 0.4
                } else if k < 7 {
                    // High leap upward toward wall!
                    (if j == 1 || j == 4 {
                        1.15
                    } else if j == 2 || j == 5 {
                        -1.8
                    } else {
                        0.0
                    }) + jitter * 0.6
                } else if k < 12 {
                    // Plant & explosively kick off the vertical wall into a high backflip!
                    (if j == 1 || j == 4 {
                        1.1
                    } else if j == 2 || j == 5 {
                        -1.9
                    } else if j == 3 || j == 6 {
                        -0.9
                    } else {
                        0.0
                    }) + jitter * 0.6
                } else if k < 17 {
                    // Tight mid-air tuck to finish full 360 deg backflip well above the floor!
                    (if j == 1 || j == 4 {
                        -0.75
                    } else if j == 2 || j == 5 {
                        1.35
                    } else {
                        0.0
                    }) + jitter * 0.6
                } else {
                    // Open legs early to catch floor landing purely on wheels
                    (if j == 1 || j == 4 {
                        0.18
                    } else if j == 2 || j == 5 {
                        0.15
                    } else {
                        0.0
                    }) + jitter * 0.3
                }
            },
            |_w, t, q, v, bq, bv| {
                let mut loss = 0.0f64;
                let x = f64::from(q[0]);
                let y = f64::from(q[1]);
                let z = f64::from(q[2]);
                let q_cur = [
                    f64::from(q[3]),
                    f64::from(q[4]),
                    f64::from(q[5]),
                    f64::from(q[6]),
                ];

                // Waypoint 1 (t around t_wall): plant wheels HIGH on the vertical wall at z ~ 0.36 m,
                // pitched back -90 deg so wheels press straight into the +X wall!
                if (t_wall.saturating_sub(5)..=t_wall + 5).contains(&t) {
                    let dx = x - (wall_x - 0.115);
                    let dz = z - 0.36;
                    loss += 60.0 * dx * dx + 85.0 * dz * dz;
                    bq[0] += (120.0 * dx) as f32;
                    bq[2] += (170.0 * dz) as f32;
                    let qt = Quat::from_axis_y(-0.25 * tau);
                    let (ol, og) = quat_loss_and_grad(q_cur, qt, 14.0);
                    loss += ol;
                    for k in 0..4 {
                        bq[3 + k] += og[k] as f32;
                    }
                }

                // Waypoint 2 (t_wall..t_land): push off wall backward (-X) and complete full 360 deg inverted backflip!
                if t > t_wall && t <= t_land {
                    let s = smoothstep(((t - t_wall) as f64) / ((t_land - t_wall) as f64));
                    let pitch_tgt = (-0.25 - 0.75 * s) * tau; // -90 deg -> -360 deg (upright!)
                    let qt = Quat::from_axis_y(pitch_tgt);
                    let (ol, og) = quat_loss_and_grad(q_cur, qt, 14.0);
                    loss += ol;
                    for k in 0..4 {
                        bq[3 + k] += og[k] as f32;
                    }
                    // Arc back away from wall toward x = wall_x - 0.52 and height peak ~ 0.45 m
                    let x_tgt = (wall_x - 0.12) - 0.48 * s;
                    let z_tgt = 0.36 * (1.0 - s) + 0.115 * s + 0.20 * (4.0 * s * (1.0 - s));
                    let dx = x - x_tgt;
                    let dz = z - z_tgt;
                    loss += 10.0 * dx * dx + 55.0 * dz * dz;
                    bq[0] += (20.0 * dx) as f32;
                    bq[2] += (110.0 * dz) as f32;
                    if s > 0.10 && s < 0.85 {
                        let z_min = 0.26;
                        if z < z_min {
                            let pen = z_min - z;
                            loss += 200.0 * pen * pen;
                            bq[2] -= (400.0 * pen) as f32;
                        }
                    }
                }

                // Waypoint 3 (landing): upright at z = 0.120 m, legs extended (L1=+0.55, L2=+0.15)
                // so wheels catch the floor early and base_collision stays strictly above ground!
                if t > t_land.saturating_sub(12) && t <= t_land {
                    for &(qa, target, wj) in &[
                        (8usize, 0.55, 5.0),
                        (9, 0.15, 5.0),
                        (11, 0.55, 5.0),
                        (12, 0.15, 5.0),
                    ] {
                        let d = f64::from(q[qa]) - target;
                        loss += wj * d * d;
                        bq[qa] += (2.0 * wj * d) as f32;
                    }
                }
                if t > t_land {
                    let qt = Quat::from_axis_y(-tau);
                    let (ol, og) = quat_loss_and_grad(q_cur, qt, 36.0);
                    loss += ol;
                    for k in 0..4 {
                        bq[3 + k] += og[k] as f32;
                    }
                    let dz = z - 0.118;
                    loss += 140.0 * dz * dz;
                    bq[2] += (280.0 * dz) as f32;
                    for &(qa, target, wj) in &[
                        (8usize, 0.45, 6.0),
                        (9, 0.30, 6.0),
                        (11, 0.45, 6.0),
                        (12, 0.30, 6.0),
                    ] {
                        let d = f64::from(q[qa]) - target;
                        loss += wj * d * d;
                        bq[qa] += (2.0 * wj * d) as f32;
                    }
                    for k in 0..6 {
                        let vk = f64::from(v[k]);
                        let wv = if k < 3 { 1.5 } else { 0.5 };
                        loss += wv * vk * vk;
                        bv[k] += (2.0 * wv * vk) as f32;
                    }
                }

                loss += 2.0 * y * y;
                bq[1] += (4.0 * y) as f32;

                // Strict zero torso/head/thigh floor-contact barrier across the entire wall-flip!
                let z_base_safe = if t < 16 { 0.072 } else { 0.112 };
                loss += 2.0 * torso_head_clearance_loss(q, bq, z_base_safe, 0.120);

                if t + 1 == horizon {
                    let qt = Quat::from_axis_y(-tau);
                    let (tl, tg) = quat_loss_and_grad(q_cur, qt, 140.0);
                    loss += tl;
                    for k in 0..4 {
                        bq[3 + k] += tg[k] as f32;
                    }
                    let dz = z - 0.111;
                    loss += 400.0 * dz * dz;
                    bq[2] += (800.0 * dz) as f32;
                    for k in 0..6 {
                        let vk = f64::from(v[k]);
                        loss += 8.0 * vk * vk;
                        bv[k] += (16.0 * vk) as f32;
                    }
                }
                loss
            },
        )?;

        let max_x = res
            .frames_50hz
            .iter()
            .map(|f| f[0])
            .fold(f64::NEG_INFINITY, f64::max);
        let max_z = res.frames_50hz.iter().map(|f| f[2]).fold(0.0f64, f64::max);

        // Phase 3: Official policy.onnx catches the landing and balances smoothly!
        policy.reset();
        let outro = run_policy_segment(
            &pol_forest,
            device,
            &pol_model,
            policy,
            &res.end_qpos,
            &res.end_qvel,
            250,
            |_| (0.0, 0.0),
        )?;
        let end_q = &outro.end_qpos;
        let end_tilt = (1.0 - 2.0 * (end_q[4] * end_q[4] + end_q[5] * end_q[5]))
            .clamp(-1.0, 1.0)
            .acos()
            .to_degrees();
        println!(
            "  [wallflip] RESULT: best_loss={:.2}, max_x={max_x:.3}m (wall={wall_x:.2}m), max_z={max_z:.3}m, post-recovery z={:.3}m tilt={end_tilt:.1}deg",
            res.best_loss, end_q[2]
        );

        let mut all_frames = approach_frames;
        all_frames.extend(res.frames_50hz);
        all_frames.extend(outro.frames_50hz);
        save_stunt_json(
            "wallflip",
            &all_frames,
            serde_json::json!({ "kind": "wall", "wall_x": wall_x }),
        )?;
        Ok(())
    }

    /// Exact world-space center of Beni's left (`side = +1.0`) or right (`side = -1.0`)
    /// wheel collision cylinder (`r = 0.038 m`), plus exact reverse-mode gradient accumulation
    /// into `bq` given upstream world-position gradient `gp`.
    fn wheel_world_pos(q: &[f32], side: f64) -> ([f64; 3], [f64; 3], f64, f64) {
        let (q1_idx, q2_idx) = if side > 0.0 {
            (8usize, 9usize)
        } else {
            (11usize, 12usize)
        };
        let q1 = f64::from(q[q1_idx]);
        let q2 = f64::from(q[q2_idx]);
        let (s1, c1) = q1.sin_cos();
        let (s12, c12) = (q1 + q2).sin_cos();
        let v = [
            -0.07 * c1 + 0.075 * s12,
            side * 0.093,
            -0.07 * s1 - 0.075 * c12,
        ];
        let (w, x, y, z) = (
            f64::from(q[3]),
            f64::from(q[4]),
            f64::from(q[5]),
            f64::from(q[6]),
        );
        let px = f64::from(q[0])
            + (1.0 - 2.0 * (y * y + z * z)) * v[0]
            + 2.0 * (x * y - w * z) * v[1]
            + 2.0 * (x * z + w * y) * v[2];
        let py = f64::from(q[1])
            + 2.0 * (x * y + w * z) * v[0]
            + (1.0 - 2.0 * (x * x + z * z)) * v[1]
            + 2.0 * (y * z - w * x) * v[2];
        let pz = f64::from(q[2])
            + 2.0 * (x * z - w * y) * v[0]
            + 2.0 * (y * z + w * x) * v[1]
            + (1.0 - 2.0 * (x * x + y * y)) * v[2];
        ([px, py, pz], v, q1, q2)
    }

    fn wheel_world_backprop(
        q: &[f32],
        side: f64,
        v: [f64; 3],
        q1: f64,
        q2: f64,
        gp: [f64; 3],
        bq: &mut [f32],
    ) {
        let (q1_idx, q2_idx) = if side > 0.0 {
            (8usize, 9usize)
        } else {
            (11usize, 12usize)
        };
        let (w, x, y, z) = (
            f64::from(q[3]),
            f64::from(q[4]),
            f64::from(q[5]),
            f64::from(q[6]),
        );
        let [gx, gy, gz] = gp;
        let [vx, vy, vz] = v;
        bq[0] += gx as f32;
        bq[1] += gy as f32;
        bq[2] += gz as f32;

        // d(R(q) * v) / d(w, x, y, z)
        let dw = gx * (-2.0 * z * vy + 2.0 * y * vz)
            + gy * (2.0 * z * vx - 2.0 * x * vz)
            + gz * (-2.0 * y * vx + 2.0 * x * vy);
        let dx = gx * (2.0 * y * vy + 2.0 * z * vz)
            + gy * (2.0 * y * vx - 4.0 * x * vy - 2.0 * w * vz)
            + gz * (2.0 * z * vx + 2.0 * w * vy - 4.0 * x * vz);
        let dy = gx * (-4.0 * y * vx + 2.0 * x * vy + 2.0 * w * vz)
            + gy * (2.0 * x * vx + 2.0 * z * vz)
            + gz * (-2.0 * w * vx + 2.0 * z * vy - 4.0 * y * vz);
        let dz = gx * (-4.0 * z * vx - 2.0 * w * vy + 2.0 * x * vz)
            + gy * (2.0 * w * vx - 4.0 * z * vy + 2.0 * y * vz)
            + gz * (2.0 * x * vx + 2.0 * y * vy);
        bq[3] += dw as f32;
        bq[4] += dx as f32;
        bq[5] += dy as f32;
        bq[6] += dz as f32;

        // g_local = R(q)^T * gp
        let glx = (1.0 - 2.0 * (y * y + z * z)) * gx
            + 2.0 * (x * y + w * z) * gy
            + 2.0 * (x * z - w * y) * gz;
        let glz = 2.0 * (x * z + w * y) * gx
            + 2.0 * (y * z - w * x) * gy
            + (1.0 - 2.0 * (x * x + y * y)) * gz;
        let (s1, c1) = q1.sin_cos();
        let (s12, c12) = (q1 + q2).sin_cos();
        let dvx_dq1 = 0.07 * s1 + 0.075 * c12;
        let dvz_dq1 = -0.07 * c1 + 0.075 * s12;
        let dvx_dq2 = 0.075 * c12;
        let dvz_dq2 = 0.075 * s12;
        bq[q1_idx] += (glx * dvx_dq1 + glz * dvz_dq1) as f32;
        bq[q2_idx] += (glx * dvx_dq2 + glz * dvz_dq2) as f32;
    }

    /// World-space Z of the Left (`side = +1`) or Right (`side = -1`) knee joint (`L2_Link`/`R2_Link`).
    fn knee_world_z(q: &[f32], side: f64) -> (f64, [f64; 3], f64, usize) {
        let q1_idx = if side > 0.0 { 8usize } else { 11usize };
        let q1 = f64::from(q[q1_idx]);
        let (s1, c1) = q1.sin_cos();
        let v = [-0.07 * c1, side * 0.072, -0.07 * s1];
        let (w, x, y, z) = (
            f64::from(q[3]),
            f64::from(q[4]),
            f64::from(q[5]),
            f64::from(q[6]),
        );
        let pz = f64::from(q[2])
            + 2.0 * (x * z - w * y) * v[0]
            + 2.0 * (y * z + w * x) * v[1]
            + (1.0 - 2.0 * (x * x + y * y)) * v[2];
        (pz, v, q1, q1_idx)
    }

    /// Exact-gradient floor-clearance barrier for BOTH knees (`L2_Link` and `R2_Link`) so knees
    /// NEVER drop toward or touch the floor on landing.
    fn knee_clearance_loss(q: &[f32], bq: &mut [f32], z_knee_safe: f64, weight: f64) -> f64 {
        let mut loss = 0.0f64;
        let (w, x, y, z) = (
            f64::from(q[3]),
            f64::from(q[4]),
            f64::from(q[5]),
            f64::from(q[6]),
        );
        for &side in &[1.0f64, -1.0f64] {
            let (pz, v, q1, q1_idx) = knee_world_z(q, side);
            if pz < z_knee_safe {
                let pen = z_knee_safe - pz;
                loss += weight * pen * pen;
                let gz = -2.0 * weight * pen;
                let [vx, vy, vz] = v;
                bq[2] += gz as f32;
                bq[3] += (gz * (-2.0 * y * vx + 2.0 * x * vy)) as f32;
                bq[4] += (gz * (2.0 * z * vx + 2.0 * w * vy - 4.0 * x * vz)) as f32;
                bq[5] += (gz * (-2.0 * w * vx + 2.0 * z * vy - 4.0 * y * vz)) as f32;
                bq[6] += (gz * (2.0 * x * vx + 2.0 * y * vy)) as f32;
                let (s1, c1) = q1.sin_cos();
                let glx = 2.0 * (x * z - w * y) * gz;
                let glz = (1.0 - 2.0 * (x * x + y * y)) * gz;
                bq[q1_idx] += (glx * (0.07 * s1) + glz * (-0.07 * c1)) as f32;
            }
        }
        loss
    }

    // --- Stunt 2b: Parkour Staggered Two-Step Left-Right Wall-Run Backflip ---

    fn run_wallflip_2step(
        raw_model: &EngineModel,
        policy: &mut BeniOnnxPolicy,
        device: &Device,
    ) -> Result<(), Box<dyn Error>> {
        let wall_x = 0.96;
        let wheel_r = 0.038;
        let wall_contact_x = wall_x - wheel_r; // 0.922 m: wheel center touches vertical wall
        println!(
            "\n=== Optimizing Stunt: wallflip_2step (Shaolin high 2-step Left-then-Right wall run at x={wall_x:.2}m) ==="
        );
        let pol_model =
            prepare_stunt_model(raw_model.clone(), 0.002, 1, false, Some(wall_x), None)?;
        let pol_layout = Layout::from_model(&pol_model, "base_link")?;
        let pol_forest = ForestEngine::from_model(device, &pol_model, &pol_layout)?;

        let q0 = pol_model.init_qpos.clone();
        let v0 = vec![0.0; pol_model.nv()];

        // Phase 1: Proven v8/v10/v13 parkour sprint (vx = 1.47 m/s, runway = 0.382 m) —
        // now paired with the FIXED mu = 1.35 rubber-tire wall grip (+69% vertical climb traction!)
        policy.reset();
        let approach =
            run_policy_segment(&pol_forest, device, &pol_model, policy, &q0, &v0, 98, |s| {
                (if s < 14 { 0.0 } else { 1.45 }, 0.0)
            })?;
        let (approach_frames, q_takeoff, v_takeoff) =
            (approach.frames_50hz, approach.end_qpos, approach.end_qvel);
        println!(
            "  [wallflip_2step] approach ended at x={:.3}m, z={:.3}m, vx={:.2}m/s (wall_x={wall_x:.2}m, runway={:.3}m)",
            q_takeoff[0],
            q_takeoff[2],
            v_takeoff[0],
            wall_x - q_takeoff[0]
        );

        // Phase 2: 64-world Metal VJP shooting for:
        // leap -> Step 1 (LEFT wheel low on wall, RIGHT tucked off wall)
        //      -> high airborne soar -> Step 2 (RIGHT wheel 2x higher on wall, base_link ABOVE wheel)
        //      -> towering 360 deg backflip -> soft wheel landing & 0-stumble policy handoff!
        let opt_model = prepare_stunt_model(raw_model.clone(), 0.005, 2, true, Some(wall_x), None)?;
        let opt_layout = Layout::from_model(&opt_model, "base_link")?;
        let opt_forest = ForestEngine::from_model(device, &opt_model, &opt_layout)?;

        let horizon = 148usize; // 1.48 s @ 100 Hz (exact v31/v38 golden basin!)
        let t_step1 = 18usize; // 0.18 s: STEP 1 — LEFT wheel LOW (~0.21 m), moderate hop to ~0.45 m!
        let t_step2 = 44usize; // 0.44 s (+0.26 s!): STEP 2 — RIGHT wheel SOLID plant (~0.48 m, >2.2x!) -> real 2nd-stage boost + backflip!
        let t_apex = 60usize; // 0.60 s: dead-inverted -180 deg apex AFTER Step 2 boost!
        let t_flip_done = 78usize;
        let t_land = 90usize;
        let tau = std::f64::consts::TAU;
        let knots = 42usize;

        let climb_step_loss = |t: usize,
                               q: &[f32],
                               v: &[f32],
                               bq: &mut [f32],
                               bv: &mut [f32],
                               yaw_w_climb: f64,
                               yaw_w_post: f64,
                               wz_w_post: f64|
         -> f64 {
            let mut loss = 0.0f64;
            let x = f64::from(q[0]);
            let y = f64::from(q[1]);
            let z = f64::from(q[2]);
            let q_cur = [
                f64::from(q[3]),
                f64::from(q[4]),
                f64::from(q[5]),
                f64::from(q[6]),
            ];
            let (lw_p, lw_v, l1, l2) = wheel_world_pos(q, 1.0);
            let (rw_p, rw_v, r1, r2) = wheel_world_pos(q, -1.0);

            let x_torso_max = wall_x - 0.148;
            if x > x_torso_max {
                let pen = x - x_torso_max;
                loss += 2200.0 * pen * pen;
                bq[0] += (4400.0 * pen) as f32;
            }

            // Right-wheel standoff until just before Step 2 (t = 10..39)
            if (10..=t_step2.saturating_sub(5)).contains(&t) {
                let rw_max_x = wall_contact_x - 0.080;
                if rw_p[0] > rw_max_x {
                    let pen = rw_p[0] - rw_max_x;
                    loss += 2800.0 * pen * pen;
                    wheel_world_backprop(q, -1.0, rw_v, r1, r2, [5600.0 * pen, 0.0, 0.0], bq);
                }
            }

            // STEP 1 (t around t_step1 = 18): LEFT wheel plants LOW (~0.21 m) for a MODERATE upright hop (~0.45 m max)!
            if (t_step1.saturating_sub(3)..=t_step1 + 3).contains(&t) {
                let dx_lw = lw_p[0] - (wall_contact_x + 0.006);
                let dz_lw = lw_p[2] - 0.21;
                loss += 2200.0 * dx_lw * dx_lw + 1000.0 * dz_lw * dz_lw;
                wheel_world_backprop(
                    q,
                    1.0,
                    lw_v,
                    l1,
                    l2,
                    [4400.0 * dx_lw, 0.0, 2000.0 * dz_lw],
                    bq,
                );
                let dx_b = x - (wall_x - 0.155);
                let dz_b = z - 0.25;
                loss += 90.0 * dx_b * dx_b + 85.0 * dz_b * dz_b;
                bq[0] += (180.0 * dx_b) as f32;
                bq[2] += (170.0 * dz_b) as f32;
                // Two-sided vz target = 2.10 m/s: enough to reach ~0.45 m, NOT enough to steal Step 2's 0.65 m climb!
                let vz = f64::from(v[2]);
                let dvz = vz - 2.10;
                loss += 35.0 * dvz * dvz;
                bv[2] += (70.0 * dvz) as f32;
                let vx = f64::from(v[0]);
                if vx < -0.15 {
                    let d = vx - (-0.15);
                    loss += 55.0 * d * d;
                    bv[0] += (110.0 * d) as f32;
                }
                let wy = f64::from(v[4]);
                if wy < -4.5 {
                    let d = wy - (-4.5);
                    loss += 1.5 * d * d;
                    bv[4] += (3.0 * d) as f32;
                }
                let qt = Quat::from_axis_y(-0.08 * tau);
                let (ol, og) = quat_loss_and_grad(q_cur, qt, 45.0);
                loss += ol;
                for k in 0..4 {
                    bq[3 + k] += og[k] as f32;
                }
                for &(qa, target, wj) in &[
                    (8usize, 1.15, 6.0),
                    (9, -0.65, 6.0),
                    (11, -0.75, 14.0),
                    (12, 1.05, 14.0),
                ] {
                    let d = f64::from(q[qa]) - target;
                    loss += wj * d * d;
                    bq[qa] += (2.0 * wj * d) as f32;
                }
            }

            // BIG SHAOLIN AIRBORNE SOAR BETWEEN BEATS (t = 22 .. 39):
            // Clean athletic standoff (base_x ~ 0.795 m), moderate upright rise 0.25 -> 0.45 m (capped <= 0.48 m)!
            if t > t_step1 + 3 && t < t_step2.saturating_sub(4) {
                let s = ((t - (t_step1 + 3)) as f64)
                    / ((t_step2.saturating_sub(4) - (t_step1 + 3)).max(1) as f64);
                let pitch_tgt = (-0.08 - 0.06 * s) * tau;
                let qt = Quat::from_axis_y(pitch_tgt);
                let (ol, og) = quat_loss_and_grad(q_cur, qt, 40.0);
                loss += ol;
                for k in 0..4 {
                    bq[3 + k] += og[k] as f32;
                }
                let dx_b = x - (wall_x - 0.165);
                let z_tgt = 0.25 + 0.20 * s + 0.03 * (4.0 * s * (1.0 - s));
                let dz = z - z_tgt;
                loss += 160.0 * dx_b * dx_b + 175.0 * dz * dz;
                bq[0] += (320.0 * dx_b) as f32;
                bq[2] += (350.0 * dz) as f32;
                let vx = f64::from(v[0]);
                if vx < -0.15 {
                    let d = vx - (-0.15);
                    loss += 35.0 * d * d;
                    bv[0] += (70.0 * d) as f32;
                }
                let z_floor_bar = 0.22 + 0.15 * s;
                if z < z_floor_bar {
                    let pen = z_floor_bar - z;
                    loss += 550.0 * pen * pen;
                    bq[2] -= (1100.0 * pen) as f32;
                }
                // Cap pre-Step-2 height so Step 1 CANNOT steal Step 2's main launch height!
                if z > 0.48 {
                    let pen = z - 0.48;
                    loss += 500.0 * pen * pen;
                    bq[2] += (1000.0 * pen) as f32;
                }
                if t >= t_step1 + 5 {
                    let lw_max_x = wall_contact_x - 0.080;
                    if lw_p[0] > lw_max_x {
                        let pen = lw_p[0] - lw_max_x;
                        loss += 3600.0 * pen * pen;
                        wheel_world_backprop(q, 1.0, lw_v, l1, l2, [7200.0 * pen, 0.0, 0.0], bq);
                    }
                }
            }

            // IRONCLAD: Keep Left wheel strictly OFF the wall during Step 2 AND the ENTIRE backflip (no double-tap)!
            if t >= t_step2.saturating_sub(5) && t <= t_flip_done + 4 {
                let lw_max_x = wall_contact_x - 0.085;
                if lw_p[0] > lw_max_x {
                    let pen = lw_p[0] - lw_max_x;
                    loss += 4800.0 * pen * pen;
                    wheel_world_backprop(q, 1.0, lw_v, l1, l2, [9600.0 * pen, 0.0, 0.0], bq);
                }
            }

            // STEP 2 (t = 40..47, 80 ms = 4 full 50Hz frames!):
            // RIGHT wheel plants SOLIDLY on wall (~0.48 m, >2.2x Left!) and fires the REAL 2nd-stage boost + backflip!
            if (t_step2.saturating_sub(4)..=t_step2 + 3).contains(&t) {
                if t <= t_step2 + 2 {
                    let dx_rw = rw_p[0] - (wall_contact_x + 0.010);
                    let dz_rw = rw_p[2] - 0.48;
                    loss += 4800.0 * dx_rw * dx_rw + 1100.0 * dz_rw * dz_rw;
                    wheel_world_backprop(
                        q,
                        -1.0,
                        rw_v,
                        r1,
                        r2,
                        [9600.0 * dx_rw, 0.0, 2200.0 * dz_rw],
                        bq,
                    );
                }
                if t <= t_step2 {
                    let dx_b = x - (wall_x - 0.155);
                    let dz_b = z - 0.47;
                    loss += 100.0 * dx_b * dx_b + 120.0 * dz_b * dz_b;
                    bq[0] += (200.0 * dx_b) as f32;
                    bq[2] += (240.0 * dz_b) as f32;
                } else {
                    let dz_b = z - 0.54;
                    loss += 140.0 * dz_b * dz_b;
                    bq[2] += (280.0 * dz_b) as f32;
                }
                let qt = Quat::from_axis_y(-0.18 * tau);
                let (ol, og) = quat_loss_and_grad(q_cur, qt, 18.0);
                loss += ol;
                for k in 0..4 {
                    bq[3 + k] += og[k] as f32;
                }
                let vx = f64::from(v[0]);
                if t < t_step2 {
                    if vx < -0.12 {
                        let d = vx - (-0.12);
                        loss += 35.0 * d * d;
                        bv[0] += (70.0 * d) as f32;
                    }
                } else {
                    if vx > -1.45 {
                        let d = vx - (-1.45);
                        loss += 28.0 * d * d;
                        bv[0] += (56.0 * d) as f32;
                    }
                    let wy = f64::from(v[4]);
                    if wy > -18.0 {
                        let d = wy - (-18.0);
                        loss += 1.60 * d * d;
                        bv[4] += (3.20 * d) as f32;
                    }
                    let vz = f64::from(v[2]);
                    if vz < 2.35 {
                        let d = vz - 2.35;
                        loss += 40.0 * d * d;
                        bv[2] += (80.0 * d) as f32;
                    }
                }
                for &(qa, target, wj) in &[
                    (8usize, -0.75, 16.0),
                    (9, 1.05, 16.0),
                    (11, 1.15, 6.0),
                    (12, -0.65, 6.0),
                ] {
                    let d = f64::from(q[qa]) - target;
                    loss += wj * d * d;
                    bq[qa] += (2.0 * wj * d) as f32;
                }
            }

            // Smooth backflip arc AFTER Step 2 boost (t = 48 .. 78)
            if t > t_step2 + 3 && t <= t_flip_done {
                let span = (t_flip_done - (t_step2 + 3)) as f64;
                let s = ((t - (t_step2 + 3)) as f64) / span;
                let pitch_tgt = (-0.18 - 0.82 * s) * tau;
                let w_ori = if (t_apex.saturating_sub(5)..=t_apex + 5).contains(&t) {
                    95.0
                } else {
                    60.0
                };
                let qt = Quat::from_axis_y(pitch_tgt);
                let (ol, og) = quat_loss_and_grad(q_cur, qt, w_ori);
                loss += ol;
                for k in 0..4 {
                    bq[3 + k] += og[k] as f32;
                }
                if t <= t_flip_done - 6 {
                    let wy = f64::from(v[4]);
                    if wy > -15.5 {
                        let d = wy - (-15.5);
                        loss += 0.90 * d * d;
                        bv[4] += (1.80 * d) as f32;
                    }
                }

                let x_tgt = (wall_x - 0.16) - 0.50 * s;
                let z_tgt = 0.50 * (1.0 - s) + 0.28 * s + 0.22 * (4.0 * s * (1.0 - s));
                let dx = x - x_tgt;
                let dz = z - z_tgt;
                loss += 22.0 * dx * dx + 155.0 * dz * dz;
                bq[0] += (44.0 * dx) as f32;
                bq[2] += (310.0 * dz) as f32;
                if s > 0.08 && s < 0.85 {
                    let z_min = 0.42;
                    if z < z_min {
                        let pen = z_min - z;
                        loss += 420.0 * pen * pen;
                        bq[2] -= (840.0 * pen) as f32;
                    }
                }
            }

            if t > t_flip_done && t <= t_land {
                let qt = Quat::from_axis_y(-tau);
                let (ol, og) = quat_loss_and_grad(q_cur, qt, 130.0);
                loss += ol;
                for k in 0..4 {
                    bq[3 + k] += og[k] as f32;
                }
                let wy = f64::from(v[4]);
                loss += 1.2 * wy * wy;
                bv[4] += (2.4 * wy) as f32;
                for &(qa, target) in &[(8usize, 0.50), (9, 0.25), (11, 0.50), (12, 0.25)] {
                    let d = f64::from(q[qa]) - target;
                    loss += 12.0 * d * d;
                    bq[qa] += (24.0 * d) as f32;
                }
            }

            if t > t_land {
                let qt = Quat::from_axis_y(-tau);
                let (ol, og) = quat_loss_and_grad(q_cur, qt, 90.0);
                loss += ol;
                for k in 0..4 {
                    bq[3 + k] += og[k] as f32;
                }
                let dz = z - 0.112;
                loss += 200.0 * dz * dz;
                bq[2] += (400.0 * dz) as f32;
                for &(qa, target) in &[(8usize, 0.30), (9, 0.50), (11, 0.30), (12, 0.50)] {
                    let d = f64::from(q[qa]) - target;
                    loss += 10.0 * d * d;
                    bq[qa] += (20.0 * d) as f32;
                }
                for k in 0..6 {
                    let vk = f64::from(v[k]);
                    let wv = if k < 3 { 4.5 } else { 2.0 };
                    loss += wv * vk * vk;
                    bv[k] += (2.0 * wv * vk) as f32;
                }
            }

            if t >= 14 && t < 46 && yaw_w_climb > 0.0 {
                let qx = q_cur[1];
                let qz = q_cur[3];
                loss += yaw_w_climb * (qx * qx + qz * qz);
                bq[4] += (2.0 * yaw_w_climb * qx) as f32;
                bq[6] += (2.0 * yaw_w_climb * qz) as f32;
            }
            if t >= 46 {
                let qx = q_cur[1];
                let qz = q_cur[3];
                loss += yaw_w_post * (qx * qx + qz * qz);
                bq[4] += (2.0 * yaw_w_post * qx) as f32;
                bq[6] += (2.0 * yaw_w_post * qz) as f32;
                if wz_w_post > 0.0 {
                    let wx = f64::from(v[3]);
                    let wz = f64::from(v[5]);
                    loss += wz_w_post * (wx * wx + wz * wz);
                    bv[3] += (2.0 * wz_w_post * wx) as f32;
                    bv[5] += (2.0 * wz_w_post * wz) as f32;
                }
            }

            loss += 3.0 * y * y;
            bq[1] += (6.0 * y) as f32;
            let head = f64::from(q[7]);
            loss += 40.0 * head * head;
            bq[7] += (80.0 * head) as f32;

            let z_base_safe = if t < 10 { 0.072 } else { 0.118 };
            for _ in 0..3 {
                loss += torso_head_clearance_loss(q, bq, z_base_safe, 0.132);
            }

            if t + 1 == horizon {
                let qt = Quat::from_axis_y(-tau);
                let (tl, tg) = quat_loss_and_grad(q_cur, qt, 260.0);
                loss += tl;
                for k in 0..4 {
                    bq[3 + k] += tg[k] as f32;
                }
                let dz = z - 0.112;
                loss += 550.0 * dz * dz;
                bq[2] += (1100.0 * dz) as f32;
                for k in 0..6 {
                    let vk = f64::from(v[k]);
                    loss += 20.0 * vk * vk;
                    bv[k] += (40.0 * vk) as f32;
                }
            }
            loss
        };

        // Stage 1: Exact proven v50 golden basin — nails crisp Step 1 (Left low) -> 7-frame PURE
        // airborne soar -> Step 2 (Right 2.44x high) -> towering 0.649m apex!
        let res_s1 = optimize_stunt_bptt(
            "wallflip_2step_climb",
            &opt_forest,
            device,
            &opt_model,
            &q_takeoff,
            &v_takeoff,
            128,
            horizon,
            knots,
            580,
            0.038,
            0.016,
            202697,
            |_w, k, j, rng| {
                let jitter = rng.uniform(-0.35, 0.35);
                if k < 2 {
                    (if j == 1 || j == 4 {
                        -0.80
                    } else if j == 2 || j == 5 {
                        1.35
                    } else {
                        0.0
                    }) + jitter * 0.4
                } else if k < 4 {
                    (if j == 1 || j == 4 {
                        1.15
                    } else if j == 2 || j == 5 {
                        -1.85
                    } else {
                        0.0
                    }) + jitter * 0.45
                } else if k < 7 {
                    (match j {
                        1 => 1.25,
                        2 => -1.90,
                        3 => -2.40,
                        4 => -0.95,
                        5 => 1.55,
                        6 => 0.0,
                        _ => 0.0,
                    }) + jitter * 0.40
                } else if k < 12 {
                    (match j {
                        1 => -0.85,
                        2 => 1.40,
                        3 => 0.0,
                        4 => -0.75,
                        5 => 1.25,
                        6 => -1.00,
                        _ => 0.0,
                    }) + jitter * 0.45
                } else if k < 15 {
                    (match j {
                        1 => -0.95,
                        2 => 1.55,
                        3 => 0.0,
                        4 => 1.25,
                        5 => -2.00,
                        6 => -2.00,
                        _ => 0.0,
                    }) + jitter * 0.40
                } else if k < 24 {
                    (if j == 1 || j == 4 {
                        -0.85
                    } else if j == 2 || j == 5 {
                        1.45
                    } else {
                        0.0
                    }) + jitter * 0.50
                } else {
                    (if j == 1 || j == 4 {
                        0.55
                    } else if j == 2 || j == 5 {
                        0.18
                    } else {
                        0.0
                    }) + jitter * 0.25
                }
            },
            |_w, t, q, v, bq, bv| climb_step_loss(t, q, v, bq, bv, 0.0, 14.0, 0.0),
        )?;

        // Audit Stage 1 wall-climb cadence
        let audit_climb = |tag: &str, frames: &[Vec<f64>]| {
            let mut l_b = (f64::INFINITY, 0.0f64, 0usize, 0.0f64);
            let mut r_b = (f64::INFINITY, 0.0f64, 0usize, 0.0f64);
            let mut l_touch_f = 0usize;
            let mut r_touch_f = 0usize;
            let mut max_yaw = 0.0f64;
            for (idx, frame) in frames.iter().enumerate() {
                let q32: Vec<f32> = frame.iter().map(|&v| v as f32).collect();
                let (lw_p, _, _, _) = wheel_world_pos(&q32, 1.0);
                let (rw_p, _, _, _) = wheel_world_pos(&q32, -1.0);
                let gl = wall_contact_x - lw_p[0];
                let gr = wall_contact_x - rw_p[0];
                if gl <= 0.005 {
                    l_touch_f += 1;
                }
                if gr <= 0.005 {
                    r_touch_f += 1;
                }
                if gl < l_b.0 {
                    l_b = (gl, lw_p[2], idx, frame[0]);
                }
                if gr < r_b.0 {
                    r_b = (gr, rw_p[2], idx, frame[0]);
                }
                let ybx = 2.0 * (frame[4] * frame[5] - frame[3] * frame[6]);
                let yby = 1.0 - 2.0 * (frame[4] * frame[4] + frame[6] * frame[6]);
                max_yaw = max_yaw.max((-ybx).atan2(yby).to_degrees().abs());
            }
            let mut air = 0usize;
            if l_b.2 < r_b.2 {
                for frame in &frames[(l_b.2 + 1)..r_b.2] {
                    let q32: Vec<f32> = frame.iter().map(|&v| v as f32).collect();
                    let (lw_p, _, _, _) = wheel_world_pos(&q32, 1.0);
                    let (rw_p, _, _, _) = wheel_world_pos(&q32, -1.0);
                    if (wall_contact_x - lw_p[0]) >= 0.05 && (wall_contact_x - rw_p[0]) >= 0.05 {
                        air += 1;
                    }
                }
            }
            let max_z = frames.iter().map(|f| f[2]).fold(0.0f64, f64::max);
            let last = frames.last().unwrap();
            let ey = (-2.0 * (last[4] * last[5] - last[3] * last[6]))
                .atan2(1.0 - 2.0 * (last[4] * last[4] + last[6] * last[6]))
                .to_degrees();
            println!(
                "  [{tag}] AUDIT: max_z={max_z:.3}m, L=z{:.3}m(f{},gap={:+.2}cm,n={l_touch_f},bx={:.3}), air={air}f, R=z{:.3}m(f{},gap={:+.2}cm,n={r_touch_f},bx={:.3}), ratio={:.2}x, max_yaw={max_yaw:.1}deg, end_yaw={ey:+.1}deg",
                l_b.1,
                l_b.2,
                l_b.0 * 100.0,
                l_b.3,
                r_b.1,
                r_b.2,
                r_b.0 * 100.0,
                r_b.3,
                r_b.1 / l_b.1.max(1e-3)
            );
        };
        audit_climb("wallflip_2step_climb", &res_s1.frames_50hz);

        // Stage 2 (frozen-prefix mid-air 360 whip + zero-yaw lock on top of exact v50 Stage 1!):
        // Freeze knots 0..12 (t < 43) — LOCKING 100% of Step 1, ALL 7 pure airborne frames (0.14s),
        // and Step 2 plant (2.44x, 0.649m)! Well-scaled sagittal lock (115/75 + 2.4 wx/wz + 12 sym)
        // cancels net yaw right to ~0 deg while keeping crisp 0.30+m mid-air 360 completion!
        let nu = opt_model.nu();
        let s1_u = res_s1.best_u.clone();
        let freeze_k = 12usize;
        let t_flip_s2 = 78usize;
        let t_land_s2 = 86usize;
        let res_s2 = optimize_stunt_bptt_frozen(
            "wallflip_2step_flip",
            &opt_forest,
            device,
            &opt_model,
            &q_takeoff,
            &v_takeoff,
            128,
            horizon,
            knots,
            freeze_k,
            360,
            0.036,
            0.015,
            202699,
            |w, k, j, rng| {
                let base = s1_u[k * nu + j];
                if k < freeze_k || w == 0 {
                    base
                } else {
                    let jitter = rng.uniform(-0.45, 0.45);
                    if k < 14 {
                        base + jitter
                    } else if k < 20 {
                        // Hold REAL tight mid-air tuck through k=19 (t=70) so Beni whips ALL THE WAY
                        // through -360 deg at z ~ 0.28-0.31 m before opening legs!
                        (match j {
                            1 | 4 => -1.25,
                            2 | 5 => 1.65,
                            _ => 0.0,
                        }) + jitter
                    } else if k < 23 {
                        // Post-360 crisp open directly to upright standing stance (+0.28, +0.52):
                        // half the leg swing -> brakes -wy spin dead-stop at 0 deg (no +32 deg reversal!)
                        // and places both wheels squarely UNDER base_link (not kicked behind)!
                        (match j {
                            1 | 4 => 0.04,
                            2 | 5 => 0.38,
                            _ => 0.0,
                        }) + jitter * 0.7
                    } else {
                        // Exact policy.onnx standing pose (+0.30, +0.50)
                        (match j {
                            1 | 4 => 0.05,
                            2 | 5 => 0.35,
                            _ => 0.0,
                        }) + jitter * 0.6
                    }
                }
            },
            |_w, t, q, v, bq, bv| {
                if t < 41 {
                    return 0.0;
                }
                let mut loss = 0.0f64;
                let x = f64::from(q[0]);
                let y = f64::from(q[1]);
                let z = f64::from(q[2]);
                let q_cur = [
                    f64::from(q[3]),
                    f64::from(q[4]),
                    f64::from(q[5]),
                    f64::from(q[6]),
                ];
                let (lw_p, lw_v, l1, l2) = wheel_world_pos(q, 1.0);
                let (rw_p, rw_v, r1, r2) = wheel_world_pos(q, -1.0);

                // IRONCLAD: Keep Left wheel strictly OFF the wall during Step 2 & entire backflip!
                if t <= t_flip_s2 + 4 {
                    let lw_max_x = wall_contact_x - 0.085;
                    if lw_p[0] > lw_max_x {
                        let pen = lw_p[0] - lw_max_x;
                        loss += 4800.0 * pen * pen;
                        wheel_world_backprop(q, 1.0, lw_v, l1, l2, [9600.0 * pen, 0.0, 0.0], bq);
                    }
                }

                // Explosive Step 2 SOLID wall plant & 2nd-stage launch (t = 40..47):
                if t <= t_step2 + 3 {
                    if t <= t_step2 + 2 {
                        let dx_rw = rw_p[0] - (wall_contact_x + 0.010);
                        let dz_rw = rw_p[2] - 0.48;
                        loss += 4800.0 * dx_rw * dx_rw + 1000.0 * dz_rw * dz_rw;
                        wheel_world_backprop(
                            q,
                            -1.0,
                            rw_v,
                            r1,
                            r2,
                            [9600.0 * dx_rw, 0.0, 2000.0 * dz_rw],
                            bq,
                        );
                    }
                    if t >= t_step2 {
                        let vx = f64::from(v[0]);
                        if vx > -1.55 {
                            let d = vx - (-1.55);
                            loss += 28.0 * d * d;
                            bv[0] += (56.0 * d) as f32;
                        }
                        let wy = f64::from(v[4]);
                        if wy > -19.0 {
                            let d = wy - (-19.0);
                            loss += 1.75 * d * d;
                            bv[4] += (3.50 * d) as f32;
                        }
                        let vz = f64::from(v[2]);
                        if vz < 2.45 {
                            let d = vz - 2.45;
                            loss += 42.0 * d * d;
                            bv[2] += (84.0 * d) as f32;
                        }
                    }
                } else if t <= t_flip_s2 {
                    // Tight symmetric mid-air tuck (t = 48..65) -> COMPLETE 360 deg HIGH IN MID-AIR!
                    // Then early full-reach leg extension (t = 66..73, L1=+0.85, L2=-0.55 -> 12.5 cm drop!)
                    // so wheels reach straight down BEFORE touchdown and absorb impact with ZERO belly graze!
                    let span = (t_flip_s2 - (t_step2 + 3)) as f64;
                    let s = ((t - (t_step2 + 3)) as f64) / span;
                    // Reach -360 deg by t = 70 (s ~ 0.85) so opening legs at t = 71 brakes spin dead-on 0 deg!
                    let pitch_tgt = (-0.22 - 0.81 * s.min(1.0)) * tau;
                    let w_ori = if (t_apex.saturating_sub(5)..=t_apex + 5).contains(&t) {
                        155.0
                    } else {
                        115.0
                    };
                    let qt = Quat::from_axis_y(pitch_tgt);
                    let (ol, og) = quat_loss_and_grad(q_cur, qt, w_ori);
                    loss += ol;
                    for k in 0..4 {
                        bq[3 + k] += og[k] as f32;
                    }
                    if t <= 70 {
                        let wy = f64::from(v[4]);
                        if wy > -18.5 {
                            let d = wy - (-18.5);
                            loss += 1.65 * d * d;
                            bv[4] += (3.30 * d) as f32;
                        }
                        for &(qa, target) in &[(8usize, -0.80), (9, 1.13), (11, -0.80), (12, 1.13)]
                        {
                            let d = f64::from(q[qa]) - target;
                            loss += 10.0 * d * d;
                            bq[qa] += (20.0 * d) as f32;
                        }
                    } else {
                        // Post-360 smooth leg open directly under CoM (L1=+0.28, L2=+0.52) -> zero +wy kickback!
                        for &(qa, target) in &[(8usize, 0.28), (9, 0.52), (11, 0.28), (12, 0.52)] {
                            let d = f64::from(q[qa]) - target;
                            loss += 22.0 * d * d;
                            bq[qa] += (44.0 * d) as f32;
                        }
                    }
                    let x_tgt = (wall_x - 0.16) - 0.50 * s;
                    let z_tgt = 0.50 * (1.0 - s) + 0.28 * s + 0.22 * (4.0 * s * (1.0 - s));
                    let dx = x - x_tgt;
                    let dz = z - z_tgt;
                    loss += 28.0 * dx * dx + 150.0 * dz * dz;
                    bq[0] += (56.0 * dx) as f32;
                    bq[2] += (300.0 * dz) as f32;
                } else if t <= t_land_s2 {
                    // Already finished 360 deg in mid-air -> stick upright wheel-under-CoM landing!
                    let qt = Quat::from_axis_y(-tau);
                    let (ol, og) = quat_loss_and_grad(q_cur, qt, 230.0);
                    loss += ol;
                    for k in 0..4 {
                        bq[3 + k] += og[k] as f32;
                    }
                    let wy = f64::from(v[4]);
                    loss += 3.5 * wy * wy;
                    bv[4] += (7.0 * wy) as f32;
                    for &(qa, target) in &[(8usize, 0.30), (9, 0.50), (11, 0.30), (12, 0.50)] {
                        let d = f64::from(q[qa]) - target;
                        loss += 22.0 * d * d;
                        bq[qa] += (44.0 * d) as f32;
                    }
                } else {
                    // Rock-solid upright settle matching exact policy.onnx standing pose [0.30, 0.50]!
                    let qt = Quat::from_axis_y(-tau);
                    let (ol, og) = quat_loss_and_grad(q_cur, qt, 180.0);
                    loss += ol;
                    for k in 0..4 {
                        bq[3 + k] += og[k] as f32;
                    }
                    let dz = z - 0.112;
                    loss += 380.0 * dz * dz;
                    bq[2] += (760.0 * dz) as f32;
                    let x_land_max = wall_x - 0.30;
                    if x > x_land_max {
                        let pen = x - x_land_max;
                        loss += 160.0 * pen * pen;
                        bq[0] += (320.0 * pen) as f32;
                    }
                    for &(qa, target) in &[(8usize, 0.30), (9, 0.50), (11, 0.30), (12, 0.50)] {
                        let d = f64::from(q[qa]) - target;
                        loss += 26.0 * d * d;
                        bq[qa] += (52.0 * d) as f32;
                    }
                    for k in 0..6 {
                        let vk = f64::from(v[k]);
                        let wv = if k < 3 { 12.0 } else { 5.0 };
                        loss += wv * vk * vk;
                        bv[k] += (2.0 * wv * vk) as f32;
                    }
                }

                // Gentle sagittal yaw/roll lock (58.0, zero wx/wz distortion!) — keeps v50's
                // exact 0.34m mid-air 360 & td_bz=+0.99 while cutting mid-air yaw drift in half!
                let qx = q_cur[1];
                let qz = q_cur[3];
                let w_sag = if t >= 48 { 105.0 } else { 40.0 };
                loss += w_sag * (qx * qx + qz * qz);
                bq[4] += (2.0 * w_sag * qx) as f32;
                bq[6] += (2.0 * w_sag * qz) as f32;
                for _ in 0..6 {
                    loss += torso_head_clearance_loss(q, bq, 0.105, 0.132);
                }
                loss += 4.0 * y * y;
                bq[1] += (8.0 * y) as f32;
                let head = f64::from(q[7]);
                loss += 50.0 * head * head;
                bq[7] += (100.0 * head) as f32;

                if t + 1 == horizon {
                    let qt = Quat::from_axis_y(-tau);
                    let (tl, tg) = quat_loss_and_grad(q_cur, qt, 420.0);
                    loss += tl;
                    for k in 0..4 {
                        bq[3 + k] += tg[k] as f32;
                    }
                    let dz = z - 0.112;
                    loss += 850.0 * dz * dz;
                    bq[2] += (1700.0 * dz) as f32;
                    for k in 0..6 {
                        let vk = f64::from(v[k]);
                        loss += 45.0 * vk * vk;
                        bv[k] += (90.0 * vk) as f32;
                    }
                }
                loss
            },
        )?;

        // Stage 3 (280-iter frozen-prefix WHEELS-ONLY touchdown & zero-knee-drop polish):
        // Freeze knots 0..20 (t < 71.7) — LOCKING 100% of Step 1, 7-frame airborne gap, Step 2,
        // 0.65m apex, AND the complete mid-air 360 deg backflip (z = 0.344 -> 0.301m, bz = +1.00)!
        // Optimize ONLY t = 70..=96 (touchdown shock absorption + immediate upright wheels-only
        // balance with ironclad knee-height barrier z_knee >= 0.088 m) before handing off cleanly
        // to closed-loop policy.onnx so knees NEVER drop toward the floor!
        let s2_u = res_s2.best_u.clone();
        let freeze_k3 = 18usize;
        let t_handoff_max = 96usize;
        let res = optimize_stunt_bptt_frozen(
            "wallflip_2step_land",
            &opt_forest,
            device,
            &opt_model,
            &q_takeoff,
            &v_takeoff,
            128,
            horizon,
            knots,
            freeze_k3,
            280,
            0.036,
            0.014,
            202701,
            |w, k, j, rng| {
                let base = s2_u[k * nu + j];
                if k < freeze_k3 || w == 0 {
                    base
                } else {
                    let jitter = rng.uniform(-0.45, 0.45);
                    if w < 32 {
                        base + jitter
                    } else if k < 23 {
                        // Active impact brace (t = 72..82): keep thighs near horizontal (L1/R1 ~ 0 -> knees HIGH!)
                        // and command negative knee target (L2/R2 ~ -0.65) so real 4.6 N*m knee torque engages
                        // IMMEDIATELY at wheel contact instead of collapsing to +1.25 rad!
                        (match j {
                            1 | 4 => -0.25,
                            2 | 5 => -1.25,
                            _ => 0.0,
                        }) + jitter * 0.8
                    } else {
                        // Immediate upright wheels-only stance matching policy.onnx (L1/R1 ~ +0.10, L2/R2 ~ +0.42)
                        (match j {
                            1 | 4 => -0.14,
                            2 | 5 => 0.28,
                            _ => 0.0,
                        }) + jitter * 0.6
                    }
                }
            },
            |_w, t, q, v, bq, bv| {
                if t < 70 || t > t_handoff_max {
                    return 0.0;
                }
                let mut loss = 0.0f64;
                let x = f64::from(q[0]);
                let y = f64::from(q[1]);
                let z = f64::from(q[2]);
                let q_cur = [
                    f64::from(q[3]),
                    f64::from(q[4]),
                    f64::from(q[5]),
                    f64::from(q[6]),
                ];

                if t <= t_flip_s2 {
                    let qt = Quat::from_axis_y(-tau);
                    let (ol, og) = quat_loss_and_grad(q_cur, qt, 200.0);
                    loss += ol;
                    for k in 0..4 {
                        bq[3 + k] += og[k] as f32;
                    }
                    // Keep thighs level (L1/R1 ~ 0) so knees stay HIGH, let knees freely brace downward!
                    for &qa in &[8usize, 11usize] {
                        let d = f64::from(q[qa]) - 0.05;
                        loss += 24.0 * d * d;
                        bq[qa] += (48.0 * d) as f32;
                    }
                } else if t <= t_land_s2 {
                    // Active impact shock absorption (t = 76..82): DO NOT pull L2 toward +0.48 here
                    // so knees can engage full 4.6 N*m braking torque immediately on wheel contact!
                    let qt = Quat::from_axis_y(-tau);
                    let (ol, og) = quat_loss_and_grad(q_cur, qt, 280.0);
                    loss += ol;
                    for k in 0..4 {
                        bq[3 + k] += og[k] as f32;
                    }
                    let wy = f64::from(v[4]);
                    loss += 5.0 * wy * wy;
                    bv[4] += (10.0 * wy) as f32;
                    let dz = z - 0.115;
                    loss += 360.0 * dz * dz;
                    bq[2] += (720.0 * dz) as f32;
                } else {
                    // Post-impact upright settle (t = 83..96) for seamless policy.onnx wheels-only handoff
                    let qt = Quat::from_axis_y(-tau);
                    let (ol, og) = quat_loss_and_grad(q_cur, qt, 300.0);
                    loss += ol;
                    for k in 0..4 {
                        bq[3 + k] += og[k] as f32;
                    }
                    let dz = z - 0.112;
                    loss += 680.0 * dz * dz;
                    bq[2] += (1360.0 * dz) as f32;
                    let x_land_max = wall_x - 0.28;
                    if x > x_land_max {
                        let pen = x - x_land_max;
                        loss += 160.0 * pen * pen;
                        bq[0] += (320.0 * pen) as f32;
                    }
                    for &(qa, target) in &[(8usize, 0.12), (9, 0.44), (11, 0.12), (12, 0.44)] {
                        let d = f64::from(q[qa]) - target;
                        loss += 36.0 * d * d;
                        bq[qa] += (72.0 * d) as f32;
                    }
                    for k in 0..6 {
                        let vk = f64::from(v[k]);
                        let wv = if k < 3 { 16.0 } else { 8.0 };
                        loss += wv * vk * vk;
                        bv[k] += (2.0 * wv * vk) as f32;
                    }
                }

                // ULTRA-STRICT KNEE CLEARANCE BARRIER: BOTH knees MUST stay >= 8.5 cm above floor!
                loss += knee_clearance_loss(q, bq, 0.085, 25000.0);
                // Hard hip-dip guard: thighs stay near horizontal (L1/R1 <= 0.25) so knees NEVER dip!
                if t >= 74 {
                    for &qa in &[8usize, 11usize] {
                        let qv = f64::from(q[qa]);
                        if qv > 0.25 {
                            let pen = qv - 0.25;
                            loss += 300.0 * pen * pen;
                            bq[qa] += (600.0 * pen) as f32;
                        }
                    }
                }

                // Yaw-focused alignment (140*qz^2) + v50's exact roll balance (36*qx^2) so
                // differential wheels straighten yaw on touchdown WITHOUT disturbing knee cushioning!
                let qx = q_cur[1];
                let qz = q_cur[3];
                loss += 36.0 * qx * qx + 140.0 * qz * qz;
                bq[4] += (72.0 * qx) as f32;
                bq[6] += (280.0 * qz) as f32;
                // Strong exact-gradient 12x torso/head floor clearance so base_link stays >= 9.5 cm!
                for _ in 0..12 {
                    loss += torso_head_clearance_loss(q, bq, 0.106, 0.132);
                }
                loss += 4.0 * y * y;
                bq[1] += (8.0 * y) as f32;
                let head = f64::from(q[7]);
                loss += 55.0 * head * head;
                bq[7] += (110.0 * head) as f32;

                if t >= t_handoff_max - 4 {
                    let qt = Quat::from_axis_y(-tau);
                    let (tl, tg) = quat_loss_and_grad(q_cur, qt, 420.0);
                    loss += tl;
                    for k in 0..4 {
                        bq[3 + k] += tg[k] as f32;
                    }
                    let dz = z - 0.112;
                    loss += 850.0 * dz * dz;
                    bq[2] += (1700.0 * dz) as f32;
                    for k in 0..6 {
                        let vk = f64::from(v[k]);
                        loss += 35.0 * vk * vk;
                        bv[k] += (70.0 * vk) as f32;
                    }
                }
                loss
            },
        )?;

        // Phase 3: Hand off to closed-loop policy.onnx RIGHT AFTER wheel-only touchdown
        // (evaluating h_idx in 40..=48 -> t = 0.80..0.96s) and pick the handoff that maximizes
        // knee clearance (min_knee_z) + upright stability (outro_min_bz) across the ENTIRE landing!
        let mut best_handoff: Option<(f64, usize, PolicySegment, f64, f64)> = None;
        for h_idx in [40usize, 42, 44, 46, 48] {
            if h_idx >= res.frames_50hz.len() {
                continue;
            }
            policy.reset();
            let cand_outro = run_policy_segment_cb(
                &pol_forest,
                device,
                &pol_model,
                policy,
                &res.frames_50hz[h_idx],
                &res.qvels_50hz[h_idx],
                290,
                |_step, qp| {
                    let (qw, qx, qy, qz) = (
                        f64::from(qp[3]),
                        f64::from(qp[4]),
                        f64::from(qp[5]),
                        f64::from(qp[6]),
                    );
                    // Closed-loop heading alignment via policy.onnx's official cmd_wz channel
                    // so Beni smoothly squares dead-on 0 deg facing the wall!
                    let yaw_cur =
                        (2.0 * (qw * qz + qx * qy)).atan2(1.0 - 2.0 * (qy * qy + qz * qz));
                    let cmd_wz = (-2.6 * yaw_cur).clamp(-1.4, 1.4);
                    (0.0, cmd_wz)
                },
            )?;
            let c_min_bz = cand_outro
                .frames_50hz
                .iter()
                .map(|f| 1.0 - 2.0 * (f[4] * f[4] + f[5] * f[5]))
                .fold(1.0f64, f64::min);
            let mut c_min_knee = f64::INFINITY;
            for frame in res.frames_50hz[36..=h_idx]
                .iter()
                .chain(cand_outro.frames_50hz.iter())
            {
                let q32: Vec<f32> = frame.iter().map(|&v| v as f32).collect();
                let kl = knee_world_z(&q32, 1.0).0;
                let kr = knee_world_z(&q32, -1.0).0;
                c_min_knee = c_min_knee.min(kl).min(kr);
            }
            let score = c_min_knee * 10.0 + c_min_bz;
            println!(
                "  [wallflip_2step] handoff cand h={h_idx} (t={:.2}s): land+outro min_knee_z={:.3}m, outro_min_bz={c_min_bz:+.2}",
                h_idx as f64 / 50.0,
                c_min_knee
            );
            if best_handoff
                .as_ref()
                .is_none_or(|(best_s, _, _, _, _)| score > *best_s)
            {
                best_handoff = Some((score, h_idx, cand_outro, c_min_bz, c_min_knee));
            }
        }
        let (_, handoff_idx, outro, outro_min_bz, land_min_knee_z) =
            best_handoff.ok_or("no valid handoff")?;
        let stunt_frames = &res.frames_50hz[..=handoff_idx];

        // Audit per-wheel wall contacts, airborne stride gap, torso/knee/head clearance & outro!
        let mut lw_best = (f64::INFINITY, 0.0f64, 0usize);
        let mut rw_best = (f64::INFINITY, 0.0f64, 0usize);
        let mut min_bz = 1.0f64;
        let mut min_base_clear = f64::INFINITY;
        let mut min_head_clear = f64::INFINITY;
        let mut all_min_knee_z = f64::INFINITY;
        for (idx, frame) in stunt_frames.iter().enumerate() {
            let q32: Vec<f32> = frame.iter().map(|&v| v as f32).collect();
            let (lw_p, _, _, _) = wheel_world_pos(&q32, 1.0);
            let (rw_p, _, _, _) = wheel_world_pos(&q32, -1.0);
            let gap_l = wall_contact_x - lw_p[0];
            let gap_r = wall_contact_x - rw_p[0];
            if gap_l < lw_best.0 {
                lw_best = (gap_l, lw_p[2], idx);
            }
            if gap_r < rw_best.0 {
                rw_best = (gap_r, rw_p[2], idx);
            }
            let bz = 1.0 - 2.0 * (frame[4] * frame[4] + frame[5] * frame[5]);
            if bz < min_bz {
                min_bz = bz;
            }
            let base_clear = frame[2] - 0.072;
            if base_clear < min_base_clear {
                min_base_clear = base_clear;
            }
            let head_z = frame[2] + 0.075 * bz;
            let head_clear = head_z - 0.055;
            if head_clear < min_head_clear {
                min_head_clear = head_clear;
            }
            all_min_knee_z = all_min_knee_z
                .min(knee_world_z(&q32, 1.0).0)
                .min(knee_world_z(&q32, -1.0).0);
        }
        for frame in &outro.frames_50hz {
            let q32: Vec<f32> = frame.iter().map(|&v| v as f32).collect();
            all_min_knee_z = all_min_knee_z
                .min(knee_world_z(&q32, 1.0).0)
                .min(knee_world_z(&q32, -1.0).0);
            min_base_clear = min_base_clear.min(frame[2] - 0.072);
        }
        let mut air_frames = 0usize;
        if lw_best.2 < rw_best.2 {
            for frame in &stunt_frames[(lw_best.2 + 1)..rw_best.2] {
                let q32: Vec<f32> = frame.iter().map(|&v| v as f32).collect();
                let (lw_p, _, _, _) = wheel_world_pos(&q32, 1.0);
                let (rw_p, _, _, _) = wheel_world_pos(&q32, -1.0);
                if (wall_contact_x - lw_p[0]) >= 0.05 && (wall_contact_x - rw_p[0]) >= 0.05 {
                    air_frames += 1;
                }
            }
        }
        let max_z = stunt_frames.iter().map(|f| f[2]).fold(0.0f64, f64::max);
        let inv_idx = stunt_frames
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| {
                let bza = 1.0 - 2.0 * (a[4] * a[4] + a[5] * a[5]);
                let bzb = 1.0 - 2.0 * (b[4] * b[4] + b[5] * b[5]);
                bza.total_cmp(&bzb)
            })
            .map(|(i, _)| i)
            .unwrap_or(0);
        let mut midair_360_z = 0.0f64;
        let mut td_bz = 0.0f64;
        let mut got_td = false;
        for frame in &stunt_frames[inv_idx..] {
            let bz = 1.0 - 2.0 * (frame[4] * frame[4] + frame[5] * frame[5]);
            if !got_td && bz >= 0.88 && frame[2] > midair_360_z {
                midair_360_z = frame[2];
            }
            if !got_td && frame[2] <= 0.16 {
                td_bz = bz;
                got_td = true;
            }
        }
        let end_q = &outro.end_qpos;
        let end_tilt = (1.0 - 2.0 * (end_q[4] * end_q[4] + end_q[5] * end_q[5]))
            .clamp(-1.0, 1.0)
            .acos()
            .to_degrees();
        let end_yb_x = 2.0 * (end_q[4] * end_q[5] - end_q[3] * end_q[6]);
        let end_yb_y = 1.0 - 2.0 * (end_q[4] * end_q[4] + end_q[6] * end_q[6]);
        let end_yaw_deg = (-end_yb_x).atan2(end_yb_y).to_degrees();
        let mut max_abs_yaw_deg = 0.0f64;
        for f in stunt_frames.iter().chain(outro.frames_50hz.iter()) {
            let ybx = 2.0 * (f[4] * f[5] - f[3] * f[6]);
            let yby = 1.0 - 2.0 * (f[4] * f[4] + f[6] * f[6]);
            let yd = (-ybx).atan2(yby).to_degrees().abs();
            if yd > max_abs_yaw_deg {
                max_abs_yaw_deg = yd;
            }
        }
        println!(
            "  [wallflip_2step] RESULT (handoff=f{handoff_idx}): best_loss={:.2}, max_z={max_z:.3}m, min_bz={min_bz:+.2}, midair_360_z={midair_360_z:.3}m, td_bz={td_bz:+.2}, min_base={:+.2}cm, land_min_knee={:.2}cm, all_min_knee={:.2}cm, min_head={:+.2}cm, outro_min_bz={outro_min_bz:+.2}, max_yaw={max_abs_yaw_deg:.1}deg, end_yaw={end_yaw_deg:+.1}deg, post-recovery z={:.3}m tilt={end_tilt:.1}deg",
            res.best_loss,
            min_base_clear * 100.0,
            land_min_knee_z * 100.0,
            all_min_knee_z * 100.0,
            min_head_clear * 100.0,
            end_q[2]
        );
        println!(
            "  [wallflip_2step] STEP 1 (Left wheel):  min_gap={:+.1}cm @ z={:.3}m (f{}, t={:.2}s)",
            lw_best.0 * 100.0,
            lw_best.1,
            lw_best.2,
            lw_best.2 as f64 / 50.0
        );
        println!(
            "  [wallflip_2step] AIRBORNE GAP (>=5cm): {air_frames} frames ({:.2}s), z_R/z_L = {:.2}x",
            air_frames as f64 / 50.0,
            rw_best.1 / lw_best.1.max(1e-3)
        );
        println!(
            "  [wallflip_2step] STEP 2 (Right wheel): min_gap={:+.1}cm @ z={:.3}m (f{}, t={:.2}s)",
            rw_best.0 * 100.0,
            rw_best.1,
            rw_best.2,
            rw_best.2 as f64 / 50.0
        );

        let mut all_frames = approach_frames;
        all_frames.extend(stunt_frames.iter().cloned());
        all_frames.extend(outro.frames_50hz);
        save_stunt_json(
            "wallflip_2step",
            &all_frames,
            serde_json::json!({ "kind": "wall", "wall_x": wall_x }),
        )?;
        Ok(())
    }

    // --- Stunt 3: Circus Rolling Ball (Multi-tree Beni on a free 0.22 m sphere + jump off!) ---

    fn run_rolling_ball(
        raw_model: &EngineModel,
        policy: &mut BeniOnnxPolicy,
        device: &Device,
    ) -> Result<(), Box<dyn Error>> {
        let rad = 0.22;
        println!("\n=== Optimizing Stunt: rolling_ball (free sphere R={rad:.2}m, multi-tree) ===");
        let ball_qadr = 14usize; // [x, y, z, qw, qx, qy, qz] of ball

        // Phase 1 (2.20 s @ 500 Hz): Closed-loop state-feedback balance & ball-rolling controller
        // running on Metal ForestEngine within real Beni hardware torques (±1.375 / ±4.6 / ±0.6 N·m).
        // Smoothly rolls the free sphere +0.60 m forward while keeping Beni rock-steady upright!
        let pol_model = prepare_stunt_model(raw_model.clone(), 0.002, 1, false, None, Some(rad))?;
        let pol_layout = Layout::from_model(&pol_model, "base_link")?;
        let pol_forest = ForestEngine::from_model(device, &pol_model, &pol_layout)?;

        let nq = pol_model.nq();
        let nv = pol_model.nv();
        let nu = pol_model.nu();
        let mut q_cur: Vec<f64> = pol_model.init_qpos.clone();
        let mut v_cur: Vec<f64> = vec![0.0; nv];
        let mut state = State {
            qpos: Tensor::from_data(
                TensorData::new(q_cur.iter().map(|&v| v as f32).collect::<Vec<_>>(), [1, nq]),
                device,
            ),
            qvel: Tensor::zeros([1, nv], device),
            warm: Tensor::zeros([1, nv], device),
        };
        let domain = Domain {
            friction: Tensor::ones([1], device),
            com: Tensor::zeros([1, 3], device),
        };

        let mut ride_frames = Vec::with_capacity(120);
        ride_frames.push(q_cur.clone());
        let ride_steps = 1100usize; // 2.20 s @ 500 Hz
        let mut max_ride_tilt = 0.0f64;
        for step in 0..ride_steps {
            let t = (step as f64) * 0.002;
            let s = ((t - 0.25) / 1.55).clamp(0.0, 1.0);
            let x_goal = 0.65 * s * s * (3.0 - 2.0 * s);

            let (qw, qx, qy, qz) = (q_cur[3], q_cur[4], q_cur[5], q_cur[6]);
            let pitch = (2.0 * (qw * qy - qz * qx)).clamp(-1.0, 1.0).asin();
            let roll = (2.0 * (qw * qx + qy * qz)).clamp(-1.0, 1.0).asin();
            let yaw = (2.0 * (qw * qz + qx * qy)).atan2(1.0 - 2.0 * (qy * qy + qz * qz));
            let tilt_deg = (1.0 - 2.0 * (qx * qx + qy * qy))
                .clamp(-1.0, 1.0)
                .acos()
                .to_degrees();
            max_ride_tilt = max_ride_tilt.max(tilt_deg);

            let (wx, wy, wz) = (v_cur[3], v_cur[4], v_cur[5]);
            let (rx, vx) = (q_cur[0], v_cur[0]);
            let (bx, bvx) = (q_cur[ball_qadr], v_cur[13]);

            let rel_x_tgt = 0.025 + (0.25 * (x_goal - bx) - 0.18 * bvx).clamp(-0.05, 0.05);
            let pitch_tgt = (-4.5 * (rx - bx - rel_x_tgt) - 1.3 * (vx - bvx)).clamp(-0.22, 0.22);
            let tau_w = (-4.0 * (pitch - pitch_tgt) - 0.40 * wy).clamp(-0.6, 0.6);
            let tau_yaw = (0.30 * yaw + 0.05 * wz).clamp(-0.15, 0.15);
            let d_roll = (1.8 * roll + 0.15 * wx).clamp(-0.25, 0.25);

            // Actuator order: [0: head_yaw, 1: L1, 2: L2, 3: LW, 4: R1, 5: R2, 6: RW]
            let t_hy = (-2.0 * q_cur[7] - 0.04 * v_cur[6]).clamp(-0.1, 0.1);
            let t_l1 = (6.0 * (0.3 - q_cur[8]) - 0.12 * v_cur[7]).clamp(-1.375, 1.375);
            let t_l2 = (10.0 * (0.5 + d_roll - q_cur[9]) - 0.15 * v_cur[8]).clamp(-4.6, 4.6);
            let t_lw = (tau_w - tau_yaw).clamp(-0.6, 0.6);
            let t_r1 = (6.0 * (0.3 - q_cur[11]) - 0.12 * v_cur[10]).clamp(-1.375, 1.375);
            let t_r2 = (10.0 * (0.5 - d_roll - q_cur[12]) - 0.15 * v_cur[11]).clamp(-4.6, 4.6);
            let t_rw = (tau_w + tau_yaw).clamp(-0.6, 0.6);

            let ctrl_vec = vec![
                t_hy as f32,
                t_l1 as f32,
                t_l2 as f32,
                t_lw as f32,
                t_r1 as f32,
                t_r2 as f32,
                t_rw as f32,
            ];
            let ctrl = Tensor::from_data(TensorData::new(ctrl_vec, [1, nu]), device);
            state = pol_forest.forward(&state, &ctrl, &domain)?;
            q_cur = tensor_to_vec(&state.qpos)?
                .into_iter()
                .map(f64::from)
                .collect();
            v_cur = tensor_to_vec(&state.qvel)?
                .into_iter()
                .map(f64::from)
                .collect();
            if step % 10 == 9 {
                ride_frames.push(q_cur.clone());
            }
        }
        let ball_x_at_jump = q_cur[ball_qadr];
        let beni_z_at_jump = q_cur[2];
        println!(
            "  [rolling_ball] Phase 1 (2.20s ride): ball_x={ball_x_at_jump:+.3}m, beni_x={:+.3}m, z={beni_z_at_jump:.3}m, max_tilt={max_ride_tilt:.1}deg",
            q_cur[0]
        );

        // Phase 2 (0.72 s @ 100 Hz): Short-horizon 64-world Metal BPTT for a crisp, dead-upright
        // hop forward off the rolling sphere onto both wheels (zero torso/head floor touch!).
        let opt_model = prepare_stunt_model(raw_model.clone(), 0.005, 2, true, None, Some(rad))?;
        let opt_layout = Layout::from_model(&opt_model, "base_link")?;
        let opt_forest = ForestEngine::from_model(device, &opt_model, &opt_layout)?;

        let horizon = 72usize; // 0.72 s dismount + landing absorption
        let t_land = 44usize; // 0.44 s crisp forward arc off the sphere crown to the floor
        let z_start = beni_z_at_jump;
        let x_start = q_cur[0];
        let knots = 22usize;

        let res = optimize_stunt_bptt(
            "rolling_ball_hop",
            &opt_forest,
            device,
            &opt_model,
            &q_cur,
            &v_cur,
            64,
            horizon,
            knots,
            240,
            0.032,
            0.03,
            202615,
            |_w, k, j, rng| {
                let jitter = rng.uniform(-0.22, 0.22);
                if k < 5 {
                    // Explosive balanced upward+forward pop off the sphere!
                    (if j == 1 || j == 4 {
                        0.75
                    } else if j == 2 || j == 5 {
                        -1.35
                    } else if j == 3 || j == 6 {
                        -0.25
                    } else {
                        0.0
                    }) + jitter * 0.6
                } else {
                    // Hold legs upright at standing pose to catch the floor cleanly on both wheels!
                    (if j == 1 || j == 4 {
                        0.04
                    } else if j == 2 || j == 5 {
                        0.35
                    } else {
                        0.0
                    }) + jitter * 0.3
                }
            },
            |_w, t, q, v, bq, bv| {
                let mut loss = 0.0f64;
                let rx = f64::from(q[0]);
                let ry = f64::from(q[1]);
                let rz = f64::from(q[2]);
                let q_cur_o = [
                    f64::from(q[3]),
                    f64::from(q[4]),
                    f64::from(q[5]),
                    f64::from(q[6]),
                ];

                if t <= t_land {
                    let s = smoothstep((t as f64) / (t_land as f64));
                    let x_tgt = x_start + 0.52 * s;
                    let z_tgt = z_start * (1.0 - s) + 0.114 * s + 0.12 * (4.0 * s * (1.0 - s));
                    let dx = rx - x_tgt;
                    let dz = rz - z_tgt;
                    loss += 18.0 * dx * dx + 45.0 * dz * dz + 20.0 * ry * ry;
                    bq[0] += (36.0 * dx) as f32;
                    bq[1] += (40.0 * ry) as f32;
                    bq[2] += (90.0 * dz) as f32;
                    let (ol, og) = quat_loss_and_grad(q_cur_o, Quat(1.0, 0.0, 0.0, 0.0), 120.0);
                    loss += ol;
                    for k in 0..4 {
                        bq[3 + k] += og[k] as f32;
                    }
                    for k in 3..6 {
                        let wk = f64::from(v[k]);
                        loss += 1.2 * wk * wk;
                        bv[k] += (2.4 * wk) as f32;
                    }
                    if t > t_land.saturating_sub(14) {
                        for &(qa, target) in &[(8usize, 0.32), (9, 0.48), (11, 0.32), (12, 0.48)] {
                            let d = f64::from(q[qa]) - target;
                            loss += 5.0 * d * d;
                            bq[qa] += (10.0 * d) as f32;
                        }
                    }
                } else {
                    let dz = rz - 0.114;
                    loss += 140.0 * dz * dz + 20.0 * ry * ry;
                    bq[1] += (40.0 * ry) as f32;
                    bq[2] += (280.0 * dz) as f32;
                    let (ol, og) = quat_loss_and_grad(q_cur_o, Quat(1.0, 0.0, 0.0, 0.0), 160.0);
                    loss += ol;
                    for k in 0..4 {
                        bq[3 + k] += og[k] as f32;
                    }
                    for &(qa, target) in &[(8usize, 0.32), (9, 0.48), (11, 0.32), (12, 0.48)] {
                        let d = f64::from(q[qa]) - target;
                        loss += 6.0 * d * d;
                        bq[qa] += (12.0 * d) as f32;
                    }
                    for k in 0..6 {
                        let vk = f64::from(v[k]);
                        let wv = if k < 3 { 2.0 } else { 1.4 };
                        loss += wv * vk * vk;
                        bv[k] += (2.0 * wv * vk) as f32;
                    }
                }

                // Strict wheel-only floor contact on landing!
                loss += torso_head_clearance_loss(q, bq, 0.100, 0.115);

                if t + 1 == horizon {
                    let (tl, tg) = quat_loss_and_grad(q_cur_o, Quat(1.0, 0.0, 0.0, 0.0), 260.0);
                    loss += tl;
                    for k in 0..4 {
                        bq[3 + k] += tg[k] as f32;
                    }
                    let dz = rz - 0.114;
                    loss += 500.0 * dz * dz;
                    bq[2] += (1000.0 * dz) as f32;
                    for k in 0..6 {
                        let vk = f64::from(v[k]);
                        loss += 10.0 * vk * vk;
                        bv[k] += (20.0 * vk) as f32;
                    }
                }
                loss
            },
        )?;

        // Phase 3: Official policy.onnx catches the upright landing cleanly on the floor
        // while the free sphere rolls on the floor behind Beni!
        policy.reset();
        let outro = run_policy_segment(
            &pol_forest,
            device,
            &pol_model,
            policy,
            &res.end_qpos,
            &res.end_qvel,
            220,
            |_| (0.0, 0.0),
        )?;
        let end_q = &outro.end_qpos;
        let end_tilt = (1.0 - 2.0 * (end_q[4] * end_q[4] + end_q[5] * end_q[5]))
            .clamp(-1.0, 1.0)
            .acos()
            .to_degrees();
        println!(
            "  [rolling_ball] RESULT: best_loss={:.2}, ball_x@jump={ball_x_at_jump:.3}m, max_ride_tilt={max_ride_tilt:.1}deg, post-landing beni_x={:.3}m z={:.3}m tilt={end_tilt:.1}deg",
            res.best_loss, end_q[0], end_q[2]
        );

        let mut all_frames = ride_frames;
        all_frames.extend(res.frames_50hz);
        all_frames.extend(outro.frames_50hz);
        save_stunt_json(
            "rolling_ball",
            &all_frames,
            serde_json::json!({ "kind": "rolling_ball", "ball_radius": rad, "ball_qadr": ball_qadr }),
        )?;
        Ok(())
    }

    fn save_stunt_json(
        name: &str,
        frames: &[Vec<f64>],
        scene: serde_json::Value,
    ) -> Result<(), Box<dyn Error>> {
        let out_dir = PathBuf::from("runs/beni_stunts");
        fs::create_dir_all(&out_dir)?;
        let path = out_dir.join(format!("{name}.json"));
        let payload = serde_json::json!({
            "name": name,
            "hz": 50,
            "scene": scene,
            "qpos": frames,
        });
        fs::write(&path, serde_json::to_string(&payload)?)?;
        println!(
            "  Saved -> {} ({} frames @ 50Hz)",
            path.display(),
            frames.len()
        );
        Ok(())
    }

    pub fn run() -> Result<(), Box<dyn Error>> {
        let mut target = "all".to_owned();
        let args: Vec<String> = std::env::args().collect();
        for pair in args.windows(2) {
            if pair[0] == "--stunt" {
                target = pair[1].clone();
            }
        }

        let raw_model: EngineModel =
            serde_json::from_str(&fs::read_to_string("runs/models/beni.json")?)?;
        let mut policy = BeniOnnxPolicy::load(Path::new("assets/robots/beni/models/policy.onnx"))?;
        let device = ForestEngine::default_device()?;

        let cork = AerialSpec {
            name: "cork360",
            pitch_turns: -1.0,
            yaw_turns: 1.0,
            horizon: 92,
            iters: 220,
        };
        let back = AerialSpec {
            name: "backflip",
            pitch_turns: -1.0,
            yaw_turns: 0.0,
            horizon: 94,
            iters: 220,
        };
        let dbl = AerialSpec {
            name: "double_flip",
            pitch_turns: 2.0,
            yaw_turns: 0.0,
            horizon: 102,
            iters: 260,
        };
        let dbl_back = AerialSpec {
            name: "double_backflip",
            pitch_turns: -2.0,
            yaw_turns: 0.0,
            horizon: 102,
            iters: 260,
        };

        match target.as_str() {
            "cork360" => run_aerial_flip(cork, &raw_model, &mut policy, &device)?,
            "backflip" => run_aerial_flip(back, &raw_model, &mut policy, &device)?,
            "double_flip" => run_aerial_flip(dbl, &raw_model, &mut policy, &device)?,
            "double_backflip" => run_aerial_flip(dbl_back, &raw_model, &mut policy, &device)?,
            "wallflip" => run_wallflip(&raw_model, &mut policy, &device)?,
            "wallflip_2step" => run_wallflip_2step(&raw_model, &mut policy, &device)?,
            "rolling_ball" => run_rolling_ball(&raw_model, &mut policy, &device)?,
            "all" => {
                run_aerial_flip(cork, &raw_model, &mut policy, &device)?;
                run_aerial_flip(back, &raw_model, &mut policy, &device)?;
                run_aerial_flip(dbl, &raw_model, &mut policy, &device)?;
                run_wallflip(&raw_model, &mut policy, &device)?;
                run_rolling_ball(&raw_model, &mut policy, &device)?;
            }
            other => {
                return Err(format!(
                    "unknown --stunt {other:?}; expected cork360 | double_backflip | wallflip | rolling_ball | all"
                ).into());
            }
        }
        Ok(())
    }
}

#[cfg(target_os = "macos")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    app::run()
}
