//! Generic rigid-body kinematics and its reverse pass on CubeCL Metal,
//! parameterized via `#[comptime]` over any [`Layout`] up to 64 bodies.

use cubecl::prelude::*;
use cubecl::server::Handle;
use surprise_layout::Layout;

use crate::math::{Quat, Vec3};
use crate::{Error, Result};

const VECTOR: usize = 3;
const QUATERNION: usize = 4;
const SPATIAL: usize = 6;

/// Compile-time kinematics dimensions derived from a [`Layout`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct KinDims {
    pub nb: usize,
    pub nq: usize,
    pub nv: usize,
    pub max_depth: usize,
    pub torso: usize,
    pub child_width: usize,
    pub off_parent: usize,
    pub off_depth: usize,
    pub off_qadr: usize,
    pub off_dadr: usize,
    pub off_nchild: usize,
    pub off_child: usize,
    pub off_pos: usize,
    pub off_quat: usize,
    pub off_axis: usize,
    pub off_ipos: usize,
    pub off_mass: usize,
    pub table_len: usize,
    pub cube_lanes: u32,
}

impl KinDims {
    pub(crate) fn from_layout(layout: &Layout) -> Self {
        let nb = layout.topology.body_count();
        let cw = layout.topology.child_width();
        let off_parent = 0;
        let off_depth = off_parent + nb;
        let off_qadr = off_depth + nb;
        let off_dadr = off_qadr + nb;
        let off_nchild = off_dadr + nb;
        let off_child = off_nchild + nb;
        let off_pos = off_child + nb * cw;
        let off_quat = off_pos + nb * 3;
        let off_axis = off_quat + nb * 4;
        let off_ipos = off_axis + nb * 3;
        let off_mass = off_ipos + nb * 3;
        let table_len = off_mass + nb;
        let cube_lanes = if nb <= 32 { 32 } else { 64 };
        Self {
            nb,
            nq: layout.nq,
            nv: layout.nv,
            max_depth: layout.max_depth,
            torso: layout.torso,
            child_width: cw,
            off_parent,
            off_depth,
            off_qadr,
            off_dadr,
            off_nchild,
            off_child,
            off_pos,
            off_quat,
            off_axis,
            off_ipos,
            off_mass,
            table_len,
            cube_lanes,
        }
    }

    pub(crate) fn build_table(&self, layout: &Layout) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.table_len);
        out.extend(layout.topology.parents().iter().map(|&x| x as f32));
        out.extend(layout.topology.depths().iter().map(|&x| x as f32));
        out.extend(layout.qadr.iter().map(|&x| x as f32));
        out.extend(layout.dadr.iter().map(|&x| x as f32));
        out.extend(layout.nchild.iter().map(|&x| x as f32));
        out.extend(layout.child.iter().map(|&x| x as f32));
        for v in &layout.pos {
            out.extend_from_slice(v);
        }
        for v in &layout.quat {
            out.extend_from_slice(v);
        }
        for v in &layout.axis {
            out.extend_from_slice(v);
        }
        for v in &layout.ipos {
            out.extend_from_slice(v);
        }
        out.extend_from_slice(&layout.mass);
        debug_assert_eq!(out.len(), self.table_len);
        out
    }
}

#[derive(CubeType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
struct Body {
    index: usize,
    parent: usize,
    depth: usize,
    children: usize,
    qpos: usize,
    qvel: usize,
}

#[cube]
impl Body {
    fn load(model: &[f32], #[comptime] dims: KinDims) -> Self {
        let lane = UNIT_POS_X as usize;
        let mut index = 0usize;
        if lane < dims.nb {
            index = lane;
        }
        Body {
            index,
            parent: model[dims.off_parent + index] as usize,
            depth: model[dims.off_depth + index] as usize,
            children: model[dims.off_nchild + index] as usize,
            qpos: model[dims.off_qadr + index] as usize,
            qvel: model[dims.off_dadr + index] as usize,
        }
    }

    fn child(self, model: &[f32], slot: usize, #[comptime] dims: KinDims) -> usize {
        model[dims.off_child + dims.child_width * self.index + slot] as usize
    }
}

#[derive(CubeType)]
struct KinematicState {
    rotation: Quat,
    position: Vec3,
    angular: Vec3,
    linear: Vec3,
    com_offset: Vec3,
    subtree_mass: f32,
    subtree_com: Vec3,
    root_com: Vec3,
    positions: Shared<[f32]>,
    angular_velocities: Shared<[f32]>,
}

#[cube]
fn kinematic_state(
    model: &[f32],
    qpos: &[f32],
    qvel: &[f32],
    com: &[f32],
    world: usize,
    body: Body,
    #[comptime] dims: KinDims,
) -> KinematicState {
    let b = body.index;
    let q = world * dims.nq;
    let v = world * dims.nv;
    let mut rotations = Shared::new_slice(dims.nb * QUATERNION);
    let mut positions = Shared::new_slice(dims.nb * VECTOR);
    let mut angular_velocities = Shared::new_slice(dims.nb * VECTOR);
    let mut linear_velocities = Shared::new_slice(dims.nb * VECTOR);
    let mut rotation = Quat::identity();
    let mut position = Vec3::zero();
    let mut angular = Vec3::zero();
    let mut linear = Vec3::zero();
    let mut axis = Vec3::zero();
    let mut rest_rotation = Quat::identity();
    let mut rest_position = Vec3::zero();
    let mut hinge_rotation = Quat::identity();
    let mut speed = 0.0f32;
    if b == 1 {
        rotation = Quat::load(qpos, q + VECTOR).normalized();
        position = Vec3::load(qpos, q);
        angular = rotation.rotate_fma(Vec3::load(qvel, v + VECTOR));
        linear = Vec3::load(qvel, v);
        rotation.store(rotations.as_mut_slice(), b * QUATERNION);
        position.store(positions.as_mut_slice(), b * VECTOR);
        angular.store(angular_velocities.as_mut_slice(), b * VECTOR);
        linear.store(linear_velocities.as_mut_slice(), b * VECTOR);
    } else if b >= 2 {
        rest_rotation = Quat::load(model, dims.off_quat + b * QUATERNION);
        rest_position = Vec3::load(model, dims.off_pos + b * VECTOR);
        axis = Vec3::load(model, dims.off_axis + b * VECTOR);
        let half_angle = 0.5f32 * qpos[q + body.qpos];
        hinge_rotation = Quat::from_vector(half_angle.cos(), axis.scale(half_angle.sin()));
        speed = qvel[v + body.qvel];
    }
    sync_cube();

    for level in 2..dims.max_depth + 1 {
        if body.depth == level {
            let p = body.parent;
            let parent_rotation = Quat::load(rotations.as_slice(), p * QUATERNION);
            let parent_position = Vec3::load(positions.as_slice(), p * VECTOR);
            let parent_angular = Vec3::load(angular_velocities.as_slice(), p * VECTOR);
            let parent_linear = Vec3::load(linear_velocities.as_slice(), p * VECTOR);
            let joint_rotation = parent_rotation.mul_fma(rest_rotation);
            let offset = parent_rotation.rotate_fma(rest_position);
            rotation = joint_rotation.mul_fma(hinge_rotation);
            position = parent_position.add(offset);
            angular = parent_angular.add(joint_rotation.rotate_fma(axis).scale(speed));
            linear = parent_linear.add(parent_angular.cross_fma(offset));
            rotation.store(rotations.as_mut_slice(), b * QUATERNION);
            position.store(positions.as_mut_slice(), b * VECTOR);
            angular.store(angular_velocities.as_mut_slice(), b * VECTOR);
            linear.store(linear_velocities.as_mut_slice(), b * VECTOR);
        }
        sync_cube();
    }

    let mut subtree_masses = Shared::new_slice(dims.nb);
    let mut subtree_moments = Shared::new_slice(dims.nb * VECTOR);
    let mut com_offset = Vec3::zero();
    let mut subtree_mass = 0.0f32;
    let mut subtree_moment = Vec3::zero();
    if b > 0 {
        let mut local_com = Vec3::load(model, dims.off_ipos + b * VECTOR);
        if b == dims.torso {
            local_com = local_com.add(Vec3::load(com, world * VECTOR));
        }
        com_offset = rotation.rotate_fma(local_com);
        subtree_mass = model[dims.off_mass + b];
        subtree_moment = position.add(com_offset).scale(subtree_mass);
    }
    for depth_from_leaf in 0..dims.max_depth {
        if body.depth == dims.max_depth - depth_from_leaf {
            for slot in 0..body.children {
                let child = body.child(model, slot, dims);
                subtree_mass += subtree_masses[child];
                subtree_moment =
                    subtree_moment.add(Vec3::load(subtree_moments.as_slice(), child * VECTOR));
            }
            subtree_masses[b] = subtree_mass;
            subtree_moment.store(subtree_moments.as_mut_slice(), b * VECTOR);
        }
        sync_cube();
    }
    let root_com = Vec3::load(subtree_moments.as_slice(), VECTOR).div(subtree_masses[1]);
    let mut subtree_com = Vec3::zero();
    if b > 0 {
        subtree_com = subtree_moment.div(subtree_mass);
    }
    KinematicState {
        rotation,
        position,
        angular,
        linear,
        com_offset,
        subtree_mass,
        subtree_com,
        root_com,
        positions,
        angular_velocities,
    }
}

#[cube(launch_unchecked)]
fn k_gen_kin_fwd(
    model: &[f32],
    qpos: &[f32],
    qvel: &[f32],
    com: &[f32],
    qpos_norm: &mut [f32],
    xpos: &mut [f32],
    xquat: &mut [f32],
    cvel: &mut [f32],
    subtree_com: &mut [f32],
    #[comptime] dims: KinDims,
) {
    let world = CUBE_POS_X as usize;
    let lane = UNIT_POS_X as usize;
    let body = Body::load(model, dims);
    let state = kinematic_state(model, qpos, qvel, com, world, body, dims);
    let q = world * dims.nq;
    if lane < dims.nq {
        let mut idx = lane;
        while idx < dims.nq {
            if idx < VECTOR || idx >= VECTOR + QUATERNION {
                qpos_norm[q + idx] = qpos[q + idx];
            }
            idx += dims.cube_lanes as usize;
        }
    }
    if lane == 1 {
        state.rotation.store(qpos_norm, q + VECTOR);
    }
    if lane < dims.nb {
        let b = lane;
        let row = world * dims.nb + b;
        let mut linear = Vec3::zero();
        let mut center = state.root_com;
        if b > 0 {
            linear = state
                .linear
                .add(state.angular.cross_fma(state.root_com.sub(state.position)));
            center = state.subtree_com;
        }
        state.position.store(xpos, row * VECTOR);
        state.rotation.store(xquat, row * QUATERNION);
        state.angular.store(cvel, row * SPATIAL);
        linear.store(cvel, row * SPATIAL + VECTOR);
        center.store(subtree_com, row * VECTOR);
    }
}

#[cube(launch_unchecked)]
fn k_gen_kin_vjp(
    model: &[f32],
    qpos: &[f32],
    qvel: &[f32],
    com: &[f32],
    gqn: &[f32],
    gxpos: &[f32],
    gxquat: &[f32],
    gcvel: &[f32],
    gsubtree_com: &[f32],
    gq: &mut [f32],
    gv: &mut [f32],
    #[comptime] dims: KinDims,
) {
    let world = CUBE_POS_X as usize;
    let lane = UNIT_POS_X as usize;
    let body = Body::load(model, dims);
    let state = kinematic_state(model, qpos, qvel, com, world, body, dims);
    let b = body.index;
    let row = world * dims.nb + b;
    let mut linear_bar = Vec3::zero();
    let mut angular_bar = Vec3::zero();
    let mut force = Vec3::zero();
    let mut torque = Vec3::zero();
    let mut lever_bar = Vec3::zero();
    let mut subtree_com_bar = Vec3::zero();

    let mut lever_bars = Shared::new_slice(dims.nb * VECTOR);
    if lane < dims.nb && b > 0 {
        linear_bar = Vec3::load(gcvel, row * SPATIAL + VECTOR);
        let lever = state.root_com.sub(state.position);
        angular_bar = Vec3::load(gcvel, row * SPATIAL).add(lever.cross(linear_bar));
        lever_bar = linear_bar.cross(state.angular);
        force = Vec3::load(gxpos, row * VECTOR).sub(lever_bar);
        subtree_com_bar = Vec3::load(gsubtree_com, row * VECTOR);
        if b >= 2 {
            torque = state
                .rotation
                .tangent_cotangent(Quat::load(gxquat, row * QUATERNION));
        }
    }
    if lane < dims.nb {
        lever_bar.store(lever_bars.as_mut_slice(), lane * VECTOR);
    }
    sync_cube();

    if lane == 1 {
        let mut root_com_bar = Vec3::zero();
        for i in 1..dims.nb {
            root_com_bar = root_com_bar.add(Vec3::load(lever_bars.as_slice(), i * VECTOR));
        }
        subtree_com_bar = subtree_com_bar
            .add(Vec3::load(gsubtree_com, world * dims.nb * VECTOR))
            .add(root_com_bar);
    }
    if lane < dims.nb && b > 0 {
        subtree_com_bar = subtree_com_bar.div(state.subtree_mass);
    }

    let mut center_bars = Shared::new_slice(dims.nb * VECTOR);
    for level in 1..dims.max_depth + 1 {
        if lane < dims.nb && body.depth == level {
            if b >= 2 {
                subtree_com_bar =
                    subtree_com_bar.add(Vec3::load(center_bars.as_slice(), body.parent * VECTOR));
            }
            subtree_com_bar.store(center_bars.as_mut_slice(), b * VECTOR);
        }
        sync_cube();
    }
    if lane < dims.nb && b > 0 {
        let center_force = subtree_com_bar.scale(model[dims.off_mass + b]);
        force = force.add(center_force);
        torque = torque.add(state.com_offset.cross(center_force));
    }

    let mut angular_bars = Shared::new_slice(dims.nb * VECTOR);
    let mut linear_bars = Shared::new_slice(dims.nb * VECTOR);
    let mut forces = Shared::new_slice(dims.nb * VECTOR);
    let mut torques = Shared::new_slice(dims.nb * VECTOR);
    let mut relative_position_bars = Shared::new_slice(dims.nb * VECTOR);
    let q = world * dims.nq;
    let v = world * dims.nv;
    let mut axis = Vec3::zero();
    let mut speed = 0.0f32;
    if lane < dims.nb && b >= 2 {
        axis = state
            .rotation
            .rotate(Vec3::load(model, dims.off_axis + b * VECTOR));
        speed = qvel[v + body.qvel];
    }

    for depth_from_leaf in 0..dims.max_depth {
        if lane < dims.nb && body.depth == dims.max_depth - depth_from_leaf {
            for slot in 0..body.children {
                let child = body.child(model, slot, dims);
                let c = child * VECTOR;
                let lever = Vec3::load(state.positions.as_slice(), c).sub(state.position);
                let child_linear_bar = Vec3::load(linear_bars.as_slice(), c);
                let child_force = Vec3::load(forces.as_slice(), c);
                angular_bar = angular_bar
                    .add(Vec3::load(angular_bars.as_slice(), c).add(lever.cross(child_linear_bar)));
                linear_bar = linear_bar.add(child_linear_bar);
                force =
                    force.add(child_force.sub(Vec3::load(relative_position_bars.as_slice(), c)));
                torque =
                    torque.add(Vec3::load(torques.as_slice(), c).add(lever.cross(child_force)));
            }
            if b >= 2 {
                gv[v + body.qvel] = axis.dot(angular_bar);
                torque = torque.add(axis.cross(angular_bar.scale(speed)));
                let parent_angular =
                    Vec3::load(state.angular_velocities.as_slice(), body.parent * VECTOR);
                let relative_position_bar = linear_bar.cross(parent_angular);
                force = force.add(relative_position_bar);
                relative_position_bar.store(relative_position_bars.as_mut_slice(), b * VECTOR);
                gq[q + body.qpos] = axis.dot(torque) + gqn[q + body.qpos];
            } else {
                linear_bar.store(gv, v);
                state
                    .rotation
                    .conjugate()
                    .rotate(angular_bar)
                    .store(gv, v + VECTOR);
                force.add(Vec3::load(gqn, q)).store(gq, q);
                torque = torque.add(state.angular.cross(angular_bar));
                let incoming = Quat::from_vector(0.0, torque)
                    .mul(state.rotation)
                    .scale(2.0)
                    .add(Quat::load(gxquat, row * QUATERNION))
                    .add(Quat::load(gqn, q + VECTOR));
                let raw = Quat::load(qpos, q + VECTOR);
                let projection = state.rotation.scale(state.rotation.dot(incoming));
                incoming
                    .sub(projection)
                    .div(raw.dot(raw).sqrt())
                    .store(gq, q + VECTOR);
            }
            angular_bar.store(angular_bars.as_mut_slice(), b * VECTOR);
            linear_bar.store(linear_bars.as_mut_slice(), b * VECTOR);
            force.store(forces.as_mut_slice(), b * VECTOR);
            torque.store(torques.as_mut_slice(), b * VECTOR);
        }
        sync_cube();
    }
}

pub(crate) fn allocate_model(client: &Client, layout: &Layout) -> (Handle, KinDims) {
    let dims = KinDims::from_layout(layout);
    let table = dims.build_table(layout);
    let handle = client.create_from_slice(f32::as_bytes(&table));
    (handle, dims)
}

fn buffer(handle: Handle, len: usize) -> BufferArg {
    // SAFETY: Caller passes the length of a checked or allocated contiguous f32 buffer.
    unsafe { BufferArg::from_raw_parts(handle, len) }
}

fn worlds(n: usize) -> Result<CubeCount> {
    Ok(CubeCount::Static(
        u32::try_from(n).map_err(|_| Error::Invalid("world batch exceeds u32".into()))?,
        1,
        1,
    ))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn forward(
    client: &Client,
    model: &Handle,
    dims: KinDims,
    qpos: &Handle,
    qvel: &Handle,
    com: &Handle,
    qpos_norm: &Handle,
    xpos: &Handle,
    xquat: &Handle,
    cvel: &Handle,
    subtree_com: &Handle,
    n: usize,
) -> Result<()> {
    // SAFETY: Caller allocates every device buffer to match `n` and `dims`.
    unsafe {
        k_gen_kin_fwd::launch_unchecked(
            client,
            worlds(n)?,
            CubeDim::new_1d(dims.cube_lanes),
            buffer(model.clone(), dims.table_len),
            buffer(qpos.clone(), n * dims.nq),
            buffer(qvel.clone(), n * dims.nv),
            buffer(com.clone(), n * VECTOR),
            buffer(qpos_norm.clone(), n * dims.nq),
            buffer(xpos.clone(), n * dims.nb * VECTOR),
            buffer(xquat.clone(), n * dims.nb * QUATERNION),
            buffer(cvel.clone(), n * dims.nb * SPATIAL),
            buffer(subtree_com.clone(), n * dims.nb * VECTOR),
            dims,
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn vjp(
    client: &Client,
    model: &Handle,
    dims: KinDims,
    qpos: &Handle,
    qvel: &Handle,
    com: &Handle,
    gqn: &Handle,
    gxpos: &Handle,
    gxquat: &Handle,
    gcvel: &Handle,
    gsubtree_com: &Handle,
    gq: &Handle,
    gv: &Handle,
    n: usize,
) -> Result<()> {
    // SAFETY: Caller allocates every device buffer to match `n` and `dims`.
    unsafe {
        k_gen_kin_vjp::launch_unchecked(
            client,
            worlds(n)?,
            CubeDim::new_1d(dims.cube_lanes),
            buffer(model.clone(), dims.table_len),
            buffer(qpos.clone(), n * dims.nq),
            buffer(qvel.clone(), n * dims.nv),
            buffer(com.clone(), n * VECTOR),
            buffer(gqn.clone(), n * dims.nq),
            buffer(gxpos.clone(), n * dims.nb * VECTOR),
            buffer(gxquat.clone(), n * dims.nb * QUATERNION),
            buffer(gcvel.clone(), n * dims.nb * SPATIAL),
            buffer(gsubtree_com.clone(), n * dims.nb * VECTOR),
            buffer(gq.clone(), n * dims.nq),
            buffer(gv.clone(), n * dims.nv),
            dims,
        );
    }
    Ok(())
}
