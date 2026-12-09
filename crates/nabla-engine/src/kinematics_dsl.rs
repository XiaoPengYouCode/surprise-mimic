//! G1 rigid-body kinematics and its reverse pass, one SIMD group per world.

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::{Error, Result};

pub(crate) mod math;
mod model;

use math::{Quat, Vec3};
use model::{
    AXIS, BODY_COUNT, CHILD, DADR, DEPTH, IPOS, MASS, MAX_DEPTH, NCHILD, PARENT, POS, QADR, QUAT,
    TABLE, TORSO,
};

const LANES: u32 = 32;
const QPOS: usize = 36;
const QVEL: usize = 35;
const VECTOR: usize = 3;
const QUATERNION: usize = 4;
const SPATIAL: usize = 6;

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
    fn load(model: &[f32]) -> Self {
        let lane = UNIT_POS_X as usize;
        let mut index = 0;
        if lane < BODY_COUNT {
            index = lane;
        }
        Body {
            index,
            parent: model[PARENT + index] as usize,
            depth: model[DEPTH + index] as usize,
            children: model[NCHILD + index] as usize,
            qpos: model[QADR + index] as usize,
            qvel: model[DADR + index] as usize,
        }
    }

    fn child(self, model: &[f32], slot: usize) -> usize {
        model[CHILD + 3 * self.index + slot] as usize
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
) -> KinematicState {
    let b = body.index;
    let q = world * QPOS;
    let v = world * QVEL;
    let mut rotations = Shared::new_slice(BODY_COUNT * QUATERNION);
    let mut positions = Shared::new_slice(BODY_COUNT * VECTOR);
    let mut angular_velocities = Shared::new_slice(BODY_COUNT * VECTOR);
    let mut linear_velocities = Shared::new_slice(BODY_COUNT * VECTOR);
    let mut rotation = Quat::identity();
    let mut position = Vec3::zero();
    let mut angular = Vec3::zero();
    let mut linear = Vec3::zero();
    let mut axis = Vec3::zero();
    let mut rest_rotation = Quat::identity();
    let mut rest_position = Vec3::zero();
    let mut hinge_rotation = Quat::identity();
    let mut speed = 0.0;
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
        rest_rotation = Quat::load(model, QUAT + b * QUATERNION);
        rest_position = Vec3::load(model, POS + b * VECTOR);
        axis = Vec3::load(model, AXIS + b * VECTOR);
        let half_angle = 0.5 * qpos[q + body.qpos];
        hinge_rotation = Quat::from_vector(half_angle.cos(), axis.scale(half_angle.sin()));
        speed = qvel[v + body.qvel];
    }
    sync_plane();

    // Each depth reads poses and velocities written by the preceding depth.
    for level in 2..MAX_DEPTH + 1 {
        if body.depth == level {
            let p = body.parent;
            let parent_rotation = Quat::load(rotations.as_slice(), p * QUATERNION);
            let parent_position = Vec3::load(positions.as_slice(), p * VECTOR);
            let parent_angular = Vec3::load(angular_velocities.as_slice(), p * VECTOR);
            let parent_linear = Vec3::load(linear_velocities.as_slice(), p * VECTOR);
            position = parent_position.add(parent_rotation.rotate_fma(rest_position));
            rotation = parent_rotation
                .mul_fma(rest_rotation)
                .mul_fma(hinge_rotation);
            angular = parent_angular.add(rotation.rotate_fma(axis).scale(speed));
            linear = parent_linear.add(parent_angular.cross_fma(position.sub(parent_position)));
            rotation.store(rotations.as_mut_slice(), b * QUATERNION);
            position.store(positions.as_mut_slice(), b * VECTOR);
            angular.store(angular_velocities.as_mut_slice(), b * VECTOR);
            linear.store(linear_velocities.as_mut_slice(), b * VECTOR);
        }
        sync_plane();
    }

    let mut weighted_centers = Shared::new_slice(BODY_COUNT * VECTOR);
    let mut masses = Shared::new_slice(BODY_COUNT);
    let mut com_offset = Vec3::zero();
    let mut weighted_center = Vec3::zero();
    let mut subtree_mass = 0.0;
    if b > 0 {
        let mut local_com = Vec3::load(model, IPOS + b * VECTOR);
        if b == TORSO {
            local_com = local_com.add(Vec3::load(com, world * VECTOR));
        }
        com_offset = rotation.rotate(local_com);
        subtree_mass = model[MASS + b];
        weighted_center = position.add(com_offset).scale(subtree_mass);
        weighted_center.store(weighted_centers.as_mut_slice(), b * VECTOR);
        masses[b] = subtree_mass;
    }
    sync_plane();

    // Sum the children's unnormalized centers in model order.
    for depth_from_leaf in 1..MAX_DEPTH {
        if body.depth == MAX_DEPTH - depth_from_leaf && body.children > 0 {
            for slot in 0..body.children {
                let child = body.child(model, slot);
                weighted_center =
                    weighted_center.add(Vec3::load(weighted_centers.as_slice(), child * VECTOR));
                subtree_mass += masses[child];
            }
            weighted_center.store(weighted_centers.as_mut_slice(), b * VECTOR);
            masses[b] = subtree_mass;
        }
        sync_plane();
    }

    let mut subtree_com = Vec3::zero();
    if b > 0 {
        subtree_com = weighted_center.div(subtree_mass);
    }
    let root_com = Vec3::load(weighted_centers.as_slice(), VECTOR).div(masses[1]);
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
#[allow(
    clippy::manual_range_contains,
    reason = "CubeCL lowers scalar comparisons in kernel code"
)]
fn k_kin(
    model: &[f32],
    qpos: &[f32],
    qvel: &[f32],
    com: &[f32],
    qn: &mut [f32],
    xpos: &mut [f32],
    xquat: &mut [f32],
    cvel: &mut [f32],
    subtree_com: &mut [f32],
) {
    let world = CUBE_POS_X as usize;
    let lane = UNIT_POS_X as usize;
    let body = Body::load(model);
    let state = kinematic_state(model, qpos, qvel, com, world, body);
    let q = world * QPOS;
    for i in range_stepped(lane, QPOS, LANES as usize) {
        if i < 3 || i >= 7 {
            qn[q + i] = qpos[q + i];
        }
    }
    if lane == 1 {
        state.rotation.store(qn, q + VECTOR);
    }
    if lane < BODY_COUNT {
        let row = world * BODY_COUNT + lane;
        let mut center = state.subtree_com;
        let mut linear = Vec3::zero();
        if lane > 0 {
            linear = state
                .linear
                .add(state.angular.cross(state.root_com.sub(state.position)));
        } else {
            center = state.root_com;
        }
        state.position.store(xpos, row * VECTOR);
        state.rotation.store(xquat, row * QUATERNION);
        state.angular.store(cvel, row * SPATIAL);
        linear.store(cvel, row * SPATIAL + VECTOR);
        center.store(subtree_com, row * VECTOR);
    }
}

#[cube(launch_unchecked)]
fn k_kin_vjp(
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
) {
    let world = CUBE_POS_X as usize;
    let body = Body::load(model);
    let state = kinematic_state(model, qpos, qvel, com, world, body);
    let b = body.index;
    let row = world * BODY_COUNT + b;
    let mut linear_bar = Vec3::zero();
    let mut angular_bar = Vec3::zero();
    let mut force = Vec3::zero();
    let mut torque = Vec3::zero();
    let mut lever_bar = Vec3::zero();
    let mut subtree_com_bar = Vec3::zero();
    if b > 0 {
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
    let root_com_bar = lever_bar.sum_plane();
    if b == 1 {
        subtree_com_bar = subtree_com_bar
            .add(Vec3::load(gsubtree_com, world * BODY_COUNT * VECTOR))
            .add(root_com_bar);
    }
    if b > 0 {
        subtree_com_bar = subtree_com_bar.div(state.subtree_mass);
    }

    // A body's mass contributes to the weighted center of every ancestor.
    let mut center_bars = Shared::new_slice(BODY_COUNT * VECTOR);
    for level in 1..MAX_DEPTH + 1 {
        if body.depth == level {
            if b >= 2 {
                subtree_com_bar =
                    subtree_com_bar.add(Vec3::load(center_bars.as_slice(), body.parent * VECTOR));
            }
            subtree_com_bar.store(center_bars.as_mut_slice(), b * VECTOR);
        }
        sync_plane();
    }
    if b > 0 {
        let center_force = subtree_com_bar.scale(model[MASS + b]);
        force = force.add(center_force);
        torque = torque.add(state.com_offset.cross(center_force));
    }

    let mut angular_bars = Shared::new_slice(BODY_COUNT * VECTOR);
    let mut linear_bars = Shared::new_slice(BODY_COUNT * VECTOR);
    let mut forces = Shared::new_slice(BODY_COUNT * VECTOR);
    let mut torques = Shared::new_slice(BODY_COUNT * VECTOR);
    let mut relative_position_bars = Shared::new_slice(BODY_COUNT * VECTOR);
    let q = world * QPOS;
    let v = world * QVEL;
    let mut axis = Vec3::zero();
    let mut speed = 0.0;
    if b >= 2 {
        axis = state.rotation.rotate(Vec3::load(model, AXIS + b * VECTOR));
        speed = qvel[v + body.qvel];
    }

    // Gather each child's velocity and pose cotangents in the parent's frame.
    for depth_from_leaf in 0..MAX_DEPTH {
        if body.depth == MAX_DEPTH - depth_from_leaf {
            for slot in 0..body.children {
                let child = body.child(model, slot);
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
        sync_plane();
    }
}

pub(crate) fn allocate_model(client: &Client) -> Handle {
    client.create_from_slice(f32::as_bytes(&TABLE))
}

fn buffer(handle: &Handle, len: usize) -> BufferArg {
    // SAFETY: Callers pass contiguous f32 handles and their validated scalar counts.
    unsafe { BufferArg::from_raw_parts(handle.clone(), len) }
}

fn grid(worlds: usize) -> Result<CubeCount> {
    let count = u32::try_from(worlds).map_err(|_| Error::Invalid("too many worlds".into()))?;
    Ok(CubeCount::Static(count, 1, 1))
}

pub(crate) fn forward(
    client: &Client,
    model: &Handle,
    worlds: usize,
    [qpos, qvel, com]: [&Handle; 3],
    [qn, xpos, xquat, cvel, subtree_com]: [&Handle; 5],
) -> Result<()> {
    // SAFETY: Engine validates all input shapes and allocates the matching outputs.
    // The launch uses exactly one 32-lane cube per world with disjoint output rows.
    unsafe {
        k_kin::launch_unchecked(
            client,
            grid(worlds)?,
            CubeDim::new_1d(LANES),
            buffer(model, TABLE.len()),
            buffer(qpos, worlds * QPOS),
            buffer(qvel, worlds * QVEL),
            buffer(com, worlds * VECTOR),
            buffer(qn, worlds * QPOS),
            buffer(xpos, worlds * BODY_COUNT * VECTOR),
            buffer(xquat, worlds * BODY_COUNT * QUATERNION),
            buffer(cvel, worlds * BODY_COUNT * SPATIAL),
            buffer(subtree_com, worlds * BODY_COUNT * VECTOR),
        );
    }
    client
        .check([qn, xpos, xquat, cvel, subtree_com])
        .map_err(|err| Error::Kernel(err.to_string()))
}

pub(crate) fn vjp(
    client: &Client,
    model: &Handle,
    worlds: usize,
    [qpos, qvel, com]: [&Handle; 3],
    [gqn, gxpos, gxquat, gcvel, gsubtree_com]: [&Handle; 5],
    [gq, gv]: [&Handle; 2],
) -> Result<()> {
    // SAFETY: Engine validates all input shapes and allocates the matching outputs.
    // The launch uses exactly one 32-lane cube per world with disjoint output rows.
    unsafe {
        k_kin_vjp::launch_unchecked(
            client,
            grid(worlds)?,
            CubeDim::new_1d(LANES),
            buffer(model, TABLE.len()),
            buffer(qpos, worlds * QPOS),
            buffer(qvel, worlds * QVEL),
            buffer(com, worlds * VECTOR),
            buffer(gqn, worlds * QPOS),
            buffer(gxpos, worlds * BODY_COUNT * VECTOR),
            buffer(gxquat, worlds * BODY_COUNT * QUATERNION),
            buffer(gcvel, worlds * BODY_COUNT * SPATIAL),
            buffer(gsubtree_com, worlds * BODY_COUNT * VECTOR),
            buffer(gq, worlds * QPOS),
            buffer(gv, worlds * QVEL),
        );
    }
    client
        .check([gq, gv])
        .map_err(|err| Error::Kernel(err.to_string()))
}
