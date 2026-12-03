use crate::motion::{CONTROL_DECIMATION, Frame, JOINTS, NAMES, PHYSICS_DT};
use anyhow::{Context, Result, ensure};
use khal::{
    BufferUsages,
    backend::{Backend, Encoder, GpuBackend, GpuBuffer},
};
use nexus3d::rbd::{
    glamx::Vec4,
    shaders::dynamics::{WS_COORDS, WS_LTW, WsAddr},
};
use nexus3d::{prelude::*, rapier::prelude::*};
use rapier3d_mjcf::{MjcfLoaderOptions, MjcfMultibodyOptions, MjcfRobot};
use std::{fmt::Write, fs, path::Path};
use vortx::tensor::Tensor;

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

pub enum Randomization {
    Training(u64),
    Evaluation,
}
pub const FULL_STATE: usize = 13 + 2 * JOINTS;

pub struct Env {
    backend: GpuBackend,
    state: NexusState,
    pipeline: NexusPipeline,
    motor_targets: Tensor<f32>,
    motor_slots: Vec<u32>,
    pose_staging: GpuBuffer<Vec4>,
    velocity_staging: GpuBuffer<f32>,
    contact_staging: GpuBuffer<u32>,
    root: RigidBodyHandle,
    root_slot: usize,
    contexts: Vec<Vec<f32>>,
    biases: Vec<[f32; JOINTS]>,
    pub scale: Vec<f32>,
    pub offset: Vec<f32>,
    first_dof: usize,
    pub limits: Vec<(f32, f32)>,
    slots: Vec<(usize, usize)>,
    assembly: Vec<usize>,
}

// mjlab computes reflected inertia, servo gains and force limits outside the XML.
pub(crate) fn drive(name: &str) -> (f32, f32) {
    let (rotors, gears, effort, mult): ([f32; 3], [f32; 2], f32, f32) =
        if name.ends_with("hip_roll") || name.ends_with("knee") {
            ([0.489, 0.109, 0.738], [4.5, 5.0], 139.0, 1.0)
        } else if name.ends_with("hip_pitch") || name.ends_with("hip_yaw") || name == "waist_yaw" {
            ([0.489, 0.098, 0.533], [4.5, 1.0 + 48.0 / 22.0], 88.0, 1.0)
        } else if name.ends_with("wrist_pitch") || name.ends_with("wrist_yaw") {
            ([0.068, 0.0, 0.0], [5.0, 5.0], 5.0, 1.0)
        } else {
            let m = if name.contains("ankle") || name.starts_with("waist") {
                2.0
            } else {
                1.0
            };
            ([0.139, 0.017, 0.169], [1.0 + 46.0 / 18.0, 4.5], 25.0, m)
        };
    let inertia =
        (rotors[0] * (gears[0] * gears[1]).powi(2) + rotors[1] * gears[1].powi(2) + rotors[2])
            * 1e-4
            * mult;
    (inertia, effort * mult)
}

fn configure_collision_pairs(robot: &mut MjcfRobot) -> Result<()> {
    let mut bits = vec![Group::NONE; robot.bodies.len()];
    let mut index = 0u32;
    for (i, body) in robot.bodies.iter().enumerate() {
        if !body.colliders.is_empty() {
            ensure!(index < 31, "G1 collision group capacity exceeded");
            bits[i] = Group::from_bits_retain(1 << index);
            index += 1;
        }
    }
    let mut allowed = vec![Group::ALL; bits.len()];
    let mut exclude = |a: usize, b: usize| {
        allowed[a].remove(bits[b]);
        allowed[b].remove(bits[a]);
    };
    // MuJoCo skips parent-child pairs and explicit MJCF excludes. Nexus consumes masks on the GPU.
    for j in &robot.joints {
        exclude(j.link1, j.link2);
    }
    for pair in &robot.contact_excludes {
        let a = *robot
            .body_name_to_idx
            .get(&pair.body1)
            .context("missing first excluded G1 body")?;
        let b = *robot
            .body_name_to_idx
            .get(&pair.body2)
            .context("missing second excluded G1 body")?;
        exclude(a, b);
    }
    for (i, body) in robot.bodies.iter_mut().enumerate() {
        for c in &mut body.colliders {
            c.set_collision_groups(InteractionGroups::new(
                bits[i],
                allowed[i],
                InteractionTestMode::And,
            ));
        }
    }
    Ok(())
}

impl Env {
    pub async fn new(
        path: &Path,
        backend: GpuBackend,
        count: usize,
        randomization: Randomization,
    ) -> Result<Self> {
        ensure!(count > 0, "empty environment batch");
        let mut xml = fs::read_to_string(path)?;
        let mut servos = String::from("<actuator>");
        for name in NAMES {
            let (arm, force) = drive(name);
            let freq = std::f32::consts::TAU * 10.0;
            let joint = format!("<joint name=\"{name}_joint\"");
            ensure!(
                xml.matches(&joint).count() == 1,
                "missing or duplicate {name}"
            );
            xml = xml.replace(&joint, &format!("{joint} armature=\"{arm}\""));
            write!(
                servos,
                "<position name=\"{name}\" joint=\"{name}_joint\" kp=\"{}\" kv=\"{}\" forcerange=\"{} {}\"/>",
                arm * freq * freq,
                4.0 * arm * freq,
                -force,
                force
            )?;
        }
        servos.push_str("</actuator></mujoco>");
        let options = MjcfLoaderOptions {
            make_roots_fixed: false,
            create_colliders_from_visual_shapes: false,
            collider_blueprint: ColliderBuilder::default().density(0.0),
            ..Default::default()
        };
        let (mut robot, _) = MjcfRobot::from_str(
            &xml.replace("</mujoco>", &servos),
            options,
            path.parent().context("missing asset directory")?,
        )?;
        configure_collision_pairs(&mut robot)?;
        let (pair_budget, contact_budget) = match randomization {
            Randomization::Training(_) => (64, 256),
            Randomization::Evaluation => (512, 512),
        };
        let mut state = NexusState::new(
            NexusCapacities::default()
                .rbd_batches(count.try_into()?)
                .rbd_bodies(64)
                .rbd_collisions(pair_budget)
                .rbd_mb_contact_constraints(contact_budget),
        );
        let root_id = robot
            .bodies
            .iter()
            .position(|b| b.name.as_deref() == Some("pelvis"))
            .context("pelvis")?;
        let mut specs = Vec::new();

        let mut limits = Vec::new();
        for (name, actuator) in NAMES.iter().zip(&robot.actuators) {
            let joint = &robot.joints[actuator.joint_index.context("unresolved servo")?];
            ensure!(
                joint.name.as_deref() == Some(&format!("{name}_joint")),
                "servo order mismatch at {name}"
            );
            let free = (!joint.joint.locked_axes).bits();
            ensure!(free.count_ones() == 1, "expected a hinge on {name}");
            let bound = joint
                .joint
                .limits
                .get(free.trailing_zeros() as usize)
                .context("hinge range")?;
            let middle = (bound.min + bound.max) * 0.5;
            let half = (bound.max - bound.min) * 0.45;
            limits.push((middle - half, middle + half));
            specs.push((joint.link2, free.trailing_zeros() as usize));
        }
        ensure!(
            specs.len() == JOINTS && robot.actuators.len() == JOINTS,
            "expected 29 actuators"
        );
        let torso = *robot
            .body_name_to_idx
            .get("torso_link")
            .context("missing torso")?;
        let mut foot_shapes = Vec::new();
        for side in ["left", "right"] {
            for index in 1..=7 {
                foot_shapes.push(
                    *robot
                        .geom_name_to_collider
                        .get(&format!("{side}_foot{index}_collision"))
                        .context("missing sole capsule")?,
                );
            }
        }
        let mut contexts = Vec::with_capacity(count);
        let mut biases = Vec::with_capacity(count);
        let mut rng = match randomization {
            Randomization::Training(seed) => Some(ChaCha8Rng::seed_from_u64(seed)),
            Randomization::Evaluation => None,
        };
        let mut roots = Vec::with_capacity(count);
        let mut template_bodies = None;
        for env in 0..count {
            let mut instance = robot.clone();
            let (friction, delta, bias) = if let Some(rng) = &mut rng {
                (
                    rng.random_range(0.3..1.2),
                    Vec3::new(
                        rng.random_range(-0.025..0.025),
                        rng.random_range(-0.05..0.05),
                        rng.random_range(-0.05..0.05),
                    ),
                    std::array::from_fn(|_| rng.random_range(-0.01..0.01)),
                )
            } else {
                (1.0, Vec3::ZERO, [0.; JOINTS])
            };
            for &(b, c) in &foot_shapes {
                let shape = &mut instance.bodies[b].colliders[c];
                shape.set_friction(friction);
                shape.set_friction_combine_rule(CoefficientCombineRule::Multiply);
            }
            let body = &mut instance.bodies[torso].body;
            let Some(RigidBodyAdditionalMassProps::MassProps(mut mass)) = body
                .mass_properties()
                .additional_local_mprops
                .as_deref()
                .copied()
            else {
                anyhow::bail!("G1 torso needs explicit inertial properties");
            };
            mass.local_com += delta;
            body.set_additional_mass_properties(mass, true);
            let mut context = vec![
                (friction - 0.75) / 0.45,
                mass.local_com.x / 0.025,
                mass.local_com.y / 0.05,
                mass.local_com.z / 0.05,
            ];
            context.extend(bias.iter().map(|v| v / 0.01));
            contexts.push(context);
            biases.push(bias);
            if env > 0 {
                state.add_environment();
            }
            let world = state.rbd_world_mut(env);
            let handles = instance.insert_using_multibody_joints(
                &mut world.bodies,
                &mut world.colliders,
                &mut world.multibody_joints,
                &mut world.impulse_joints,
                MjcfMultibodyOptions::empty(),
            );
            handles.apply_controls_multibody(
                &mut world.bodies,
                &mut world.multibody_joints,
                &[0.; JOINTS],
            );
            state.insert_rigid_body_in(
                env,
                RigidBodyBuilder::fixed()
                    .translation(Vec3::new(0., 0., -0.1))
                    .build(),
                ColliderBuilder::cuboid(50., 50., 0.1).friction(1.).build(),
                RbdCoupling::None,
            );
            roots.push(
                handles.bodies[root_id]
                    .as_ref()
                    .context("pelvis handle")?
                    .body,
            );
            if env == 0 {
                template_bodies = Some(handles.bodies);
            }
        }
        let template_bodies = template_bodies.context("missing G1 template")?;
        let root = roots[0];
        state.set_rbd_timestep(PHYSICS_DT, 1);
        state.set_deterministic(&backend, true);
        state.finalize(&backend).await?;
        state.set_rbd_gravity(&backend, [0., 0., -9.81]);
        let (_, info, links) = state
            .multibody_link_slots(0, root)
            .context("G1 not articulated")?;
        for (i, &other_root) in roots.iter().enumerate().skip(1) {
            let (_, _, other) = state
                .multibody_link_slots(i, other_root)
                .context("missing batch slots")?;
            ensure!(
                other_root == root && other == links,
                "heterogeneous G1 batch"
            );
        }
        let slot = |h| {
            links
                .iter()
                .find(|(b, _)| *b == h)
                .map(|(_, s)| *s as usize)
                .context("missing link slot")
        };
        let root_slot = slot(root)?;
        let slots = specs
            .into_iter()
            .map(|(b, axis)| {
                Ok((
                    slot(template_bodies[b].as_ref().context("missing hinge")?.body)?,
                    axis,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        let mut assembly: Vec<_> = (0..JOINTS).collect();
        assembly.sort_by_key(|i| slots[*i].0);
        ensure!(
            slots
                .iter()
                .all(|&(_, axis)| axis == JointAxis::AngX as usize),
            "expected G1 hinge in local X basis"
        );
        let motor_slots = slots
            .iter()
            .map(|&(slot, _)| u32::try_from(slot))
            .collect::<Result<_, _>>()?;
        let motor_targets = Tensor::vector_uninit(
            &backend,
            (JOINTS * count).try_into()?,
            BufferUsages::STORAGE | BufferUsages::COPY_DST,
        )?;
        let staging = BufferUsages::MAP_READ | BufferUsages::COPY_DST;
        let pose_staging = backend.uninit_buffer((JOINTS + 2) * count, staging)?;
        let velocity_staging = backend.uninit_buffer((JOINTS + 6) * count, staging)?;
        let contact_staging = backend.uninit_buffer(2 * CONTROL_DECIMATION, staging)?;
        Ok(Self {
            backend,
            state,
            pipeline: NexusPipeline::default(),
            motor_slots,
            motor_targets,
            pose_staging,
            velocity_staging,
            contact_staging,
            root,
            root_slot,
            contexts,
            biases,
            first_dof: info.first_dof as usize,
            scale: NAMES
                .iter()
                .map(|name| {
                    let (arm, force) = drive(name);
                    0.25 * force / (arm * (10. * std::f32::consts::TAU).powi(2))
                })
                .collect(),
            offset: NAMES
                .iter()
                .map(|name| match *name {
                    "left_hip_pitch" | "right_hip_pitch" => -0.312,
                    "left_knee" | "right_knee" => 0.669,
                    "left_ankle_pitch" | "right_ankle_pitch" => -0.363,
                    "left_elbow" | "right_elbow" => 0.6,
                    "left_shoulder_roll" | "left_shoulder_pitch" | "right_shoulder_pitch" => 0.2,
                    "right_shoulder_roll" => -0.2,
                    _ => 0.,
                })
                .collect(),
            limits,
            slots,
            assembly,
        })
    }

    pub fn count(&self) -> usize {
        self.contexts.len()
    }
    pub fn contexts(&self) -> &[Vec<f32>] {
        &self.contexts
    }
    pub async fn reset_batch(&mut self, resets: &[(usize, Frame)]) -> Result<Vec<Vec<f32>>> {
        if resets.is_empty() {
            return Ok(Vec::new());
        }
        let mut seen = vec![false; self.count()];
        for (env, _) in resets {
            let slot = seen.get_mut(*env).context("invalid sub-environment")?;
            ensure!(!*slot, "duplicate G1 reset");
            *slot = true;
        }
        // Nexus writes each reset link field separately. Limit Metal's outstanding staging buffers.
        for group in resets.chunks(8) {
            for (env, frame) in group {
                self.set_state(*env, frame)?;
            }
            if group.len() == 8 {
                self.backend.synchronize()?;
            }
        }
        let mut states = self.read_states().await?;
        Ok(resets
            .iter()
            .map(|(env, _)| std::mem::take(&mut states[*env]))
            .collect())
    }
    fn set_state(&mut self, env: usize, frame: &Frame) -> Result<()> {
        let orientation = Rotation::from_array(frame.xyzw)
            .normalize()
            .to_scaled_axis();
        let mut pose = vec![
            frame.xyz[0],
            frame.xyz[1],
            frame.xyz[2],
            orientation.x,
            orientation.y,
            orientation.z,
        ];
        pose.extend(self.assembly.iter().map(|&i| frame.q[i]));
        // Rapier composes free-joint rotations. Undo the previous reset in its CPU
        // assembly before uploading the absolute G1 pose.
        let mut neutral = self
            .state
            .multibody_joint_positions(env, self.root)
            .context("missing G1 assembly")?;
        neutral.iter_mut().for_each(|v| *v = -*v);
        let joints = &mut self.state.rbd_world_mut_untracked(env).multibody_joints;
        let id = joints
            .rigid_body_link(self.root)
            .context("missing G1 multibody")?
            .multibody;
        joints
            .get_multibody_mut(id)
            .context("missing G1 assembly")?
            .apply_displacements(&neutral);
        self.state
            .set_multibody_joint_positions(&self.backend, env, self.root, &pose)
            .map_err(|e| anyhow::anyhow!("reset failed {e:?}"))?;
        let (_, info, _) = self
            .state
            .multibody_link_slots(env, self.root)
            .context("missing root DOFs")?;
        let batch = self.count() as u64;
        let velocities = frame
            .linear
            .into_iter()
            .chain(frame.angular)
            .chain(self.assembly.iter().map(|&j| frame.dq[j]));
        let buffer = self
            .state
            .rbd
            .as_mut()
            .context("missing rigid-body state")?
            .multibodies_mut()
            .dof_state_mut()
            .buffer_mut();
        for (i, v) in velocities.enumerate() {
            self.backend.write_buffer(
                buffer,
                (info.first_dof as u64 + i as u64) * batch + env as u64,
                &[v],
            )?;
        }
        Ok(())
    }
    pub async fn step(&mut self, targets: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
        ensure!(
            targets.len() == self.count()
                && targets
                    .iter()
                    .all(|x| x.len() == JOINTS && x.iter().all(|v| v.is_finite())),
            "invalid G1 control batch"
        );
        let mut controls = Vec::with_capacity(JOINTS * self.count());
        for j in 0..JOINTS {
            controls.extend(
                targets
                    .iter()
                    .zip(&self.biases)
                    .map(|(q, bias)| q[j] - bias[j]),
            );
        }
        self.backend
            .write_buffer(self.motor_targets.buffer_mut(), 0, &controls)?;
        let rbd = self
            .state
            .rbd
            .as_mut()
            .context("missing G1 rigid-body state")?;
        rbd.multibodies_mut().scatter_motor_targets(
            &self.backend,
            &self.motor_targets,
            &self.motor_slots,
            JointAxis::AngX as u32,
        )?;
        let limits = [
            rbd.collision_pairs_capacity(),
            rbd.mb_contact_constraints_capacity(),
        ];
        for step in 0..CONTROL_DECIMATION {
            self.pipeline
                .simulate(&self.backend, &mut self.state, None)
                .await?;
            let rbd = self
                .state
                .rbd
                .as_ref()
                .context("missing G1 rigid-body state")?;
            let mut copy = self.backend.begin_encoding();
            copy.copy_buffer_to_buffer(
                rbd.collision_pairs_len_gpu().buffer(),
                0,
                &mut self.contact_staging,
                2 * step,
                1,
            )?;
            copy.copy_buffer_to_buffer(
                rbd.multibodies().mb_cons_demand().buffer(),
                0,
                &mut self.contact_staging,
                2 * step + 1,
                1,
            )?;
            self.backend.submit(copy)?;
        }
        let mut counts = [0; 2 * CONTROL_DECIMATION];
        self.backend
            .read_buffer(&self.contact_staging, &mut counts)
            .await?;
        validate_contacts(&counts, limits)?;
        self.read_states().await
    }

    async fn read_states(&mut self) -> Result<Vec<Vec<f32>>> {
        let n = self.count();
        let mb = self
            .state
            .rbd
            .as_ref()
            .context("missing G1 rigid-body state")?
            .multibodies();
        let layout = WsAddr::new(0, mb.num_batches(), 0);
        let mut copy = self.backend.begin_encoding();
        let ws = mb.links_workspace().buffer();
        copy.copy_buffer_to_buffer(
            ws,
            layout.at(self.root_slot as u32, WS_LTW),
            &mut self.pose_staging,
            0,
            2 * n,
        )?;
        for (j, &(slot, axis)) in self.slots.iter().enumerate() {
            copy.copy_buffer_to_buffer(
                ws,
                layout.at(slot as u32, WS_COORDS + axis as u32 / 4),
                &mut self.pose_staging,
                (j + 2) * n,
                n,
            )?;
        }
        copy.copy_buffer_to_buffer(
            mb.dof_state().buffer(),
            self.first_dof * n,
            &mut self.velocity_staging,
            0,
            (6 + JOINTS) * n,
        )?;
        self.backend.submit(copy)?;
        let mut poses = vec![Vec4::ZERO; (2 + JOINTS) * n];
        let mut dofs = vec![0.; (6 + JOINTS) * n];
        self.backend
            .read_buffer(&self.pose_staging, &mut poses)
            .await?;
        self.backend
            .read_buffer(&self.velocity_staging, &mut dofs)
            .await?;
        let mut states = Vec::with_capacity(n);
        for i in 0..n {
            let [x, y, z, w] = poses[i].to_array();
            let mut state = Vec::with_capacity(FULL_STATE);
            state.extend(poses[n + i].truncate().to_array());
            state.extend([w, x, y, z]);
            state.extend(
                self.slots
                    .iter()
                    .enumerate()
                    .map(|(j, &(_, axis))| poses[(2 + j) * n + i][axis % 4]),
            );
            let vel = |j| dofs[j * n + i];
            state.extend((0..6).map(vel));
            let mut dq = [0.; JOINTS];
            for (k, &j) in self.assembly.iter().enumerate() {
                dq[j] = vel(k + 6);
            }
            state.extend(dq);
            ensure!(
                state.iter().all(|v| v.is_finite()),
                "nonfinite Nexus state in environment {i}"
            );
            states.push(state);
        }
        Ok(states)
    }
}

fn validate_contacts(counts: &[u32; 2 * CONTROL_DECIMATION], limits: [u32; 2]) -> Result<()> {
    for (step, contact) in counts.as_chunks::<2>().0.iter().enumerate() {
        let [pairs, rows] = limits;
        ensure!(
            contact[0] <= pairs,
            "G1 physics step {}: {} broad-phase pairs exceed capacity {pairs}",
            step + 1,
            contact[0]
        );
        ensure!(
            contact[1] <= rows,
            "G1 physics step {}: {} multibody contact rows exceed capacity {rows}",
            step + 1,
            contact[1]
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn contact_capacity_covers_each_physics_step() {
        assert_eq!(PHYSICS_DT, 1.0 / 200.0);
        assert_eq!(PHYSICS_DT * CONTROL_DECIMATION as f32, 1.0 / 50.0);
        let limits = [64, 256];
        assert!(validate_contacts(&[64, 256, 0, 0, 4, 7, 64, 256], limits).is_ok());
        for step in 0..CONTROL_DECIMATION {
            for (field, &limit) in limits.iter().enumerate() {
                let mut counts = [0; 2 * CONTROL_DECIMATION];
                counts[2 * step + field] = limit + 1;
                assert!(validate_contacts(&counts, limits).is_err());
            }
        }
    }
    #[test]
    fn gpu_masks_keep_nonadjacent_self_contacts_and_ground_contacts() -> Result<()> {
        let xml = r#"<mujoco>
            <worldbody><body name="pelvis"><freejoint/><geom type="sphere" size=".1"/>
                <body name="left_hip"><joint/><geom type="sphere" size=".1"/>
                    <body name="left_knee"><joint/><geom type="sphere" size=".1"/></body>
                </body>
                <body name="right_hip"><joint/><geom type="sphere" size=".1"/></body>
            </body></worldbody>
            <contact><exclude body1="pelvis" body2="left_knee"/></contact>
        </mujoco>"#;
        let (mut robot, _) =
            MjcfRobot::from_str(xml, MjcfLoaderOptions::default(), Path::new("."))?;
        configure_collision_pairs(&mut robot)?;
        let groups = |name: &str| -> Result<InteractionGroups> {
            let index = robot
                .body_name_to_idx
                .get(name)
                .context("missing fixture body")?;
            Ok(robot.bodies[*index]
                .colliders
                .first()
                .context("fixture without collider")?
                .collision_groups())
        };
        let pelvis = groups("pelvis")?;
        let hip = groups("left_hip")?;
        let knee = groups("left_knee")?;
        let opposite = groups("right_hip")?;
        assert!(!pelvis.test(hip));
        assert!(!hip.test(knee));
        assert!(!pelvis.test(knee));
        assert!(hip.test(opposite));
        assert!(knee.test(opposite));
        assert!(knee.test(InteractionGroups::all()));
        Ok(())
    }
}
