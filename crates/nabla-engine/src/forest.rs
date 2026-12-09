//! Generic multi-robot differentiable physics & kinematics engine on CubeCL Metal.
//!
//! Accepts any [`EngineModel`] + [`Layout`] validated by `nabla-model` / `nabla-layout`
//! and JIT-specializes CubeCL Metal kernels for its exact dimensions.

use burn::backend::Wgpu;
use burn::tensor::{DType, Device, Tensor};
use burn_cubecl::{kernel::into_contiguous, tensor::CubeTensor};
use burn_dispatch::DispatchDevice;
use cubecl::Device as CubeDevice;
use cubecl::client::Client;
use cubecl::device::MetalDevice;
use cubecl::prelude::{BufferArg, CubeCount, CubeDim, CubeElement};
use cubecl::server::Handle;
use nabla_layout::{Layout, model_hash};
use nabla_model::EngineModel;

use crate::forest_solver::{PackedForestModel, launch_substep, launch_substep_vjp};
use crate::generic_kinematics::{self, KinDims};
use crate::{Domain, Error, Kinematics, Result, State, tracking_dsl};

/// Device-resident tape recording one control step (`substeps` physics substeps)
/// for [`ForestEngine::vjp`].
#[derive(Debug)]
pub struct ForestTape {
    worlds: usize,
    device: Device,
    layout_hash: String,
    data: Handle,
}

/// Generic multi-robot differentiable physics engine on CubeCL Metal.
pub struct ForestEngine {
    device: Device,
    cube_device: CubeDevice,
    client: Client,
    robot_id: String,
    model_hash: String,
    layout_hash: String,
    kin_model: Handle,
    kin_dims: KinDims,
    packed: PackedForestModel,
}

impl ForestEngine {
    /// Return the default native Metal device.
    pub fn default_device() -> Result<Device> {
        CubeDevice::metal(MetalDevice::DefaultDevice)
            .map(Device::new)
            .map_err(|err| Error::Kernel(err.to_string()))
    }

    /// Build a specialized Metal engine for an arbitrary [`EngineModel`] and [`Layout`].
    pub fn from_model(device: &Device, model: &EngineModel, layout: &Layout) -> Result<Self> {
        let DispatchDevice::Cube(cube_device @ CubeDevice::Metal(_)) = device.as_dispatch() else {
            return Err(Error::Unsupported);
        };
        let client = cube_device.client();
        let (kin_model, kin_dims) = generic_kinematics::allocate_model(&client, layout);
        let packed = PackedForestModel::upload(&client, model, layout);
        Ok(Self {
            device: device.clone().without_autodiff(),
            cube_device: cube_device.clone(),
            client,
            robot_id: model.robot.clone(),
            model_hash: model_hash(model),
            layout_hash: layout.layout_hash(),
            kin_model,
            kin_dims,
            packed,
        })
    }

    pub fn robot_id(&self) -> &str {
        &self.robot_id
    }

    pub fn model_hash(&self) -> &str {
        &self.model_hash
    }

    pub fn layout_hash(&self) -> &str {
        &self.layout_hash
    }

    pub fn nb(&self) -> usize {
        self.packed.dims.nb
    }

    pub fn nq(&self) -> usize {
        self.packed.dims.nq
    }

    pub fn nv(&self) -> usize {
        self.packed.dims.nv
    }

    pub fn nu(&self) -> usize {
        self.packed.dims.nu
    }

    pub fn substeps(&self) -> usize {
        self.packed.dims.substeps
    }

    fn allocate<const D: usize>(&self, shape: [usize; D]) -> Result<Handle> {
        let bytes = shape
            .into_iter()
            .try_fold(size_of::<f32>(), |size, dim| size.checked_mul(dim))
            .ok_or_else(|| Error::Invalid("forest tensor size overflow".into()))?;
        Ok(self.client.empty(bytes.max(4)))
    }

    fn allocate_zeros<const D: usize>(&self, shape: [usize; D]) -> Result<Handle> {
        let count = shape
            .into_iter()
            .try_fold(1usize, usize::checked_mul)
            .ok_or_else(|| Error::Invalid("forest tensor size overflow".into()))?;
        let zeros = vec![0.0f32; count.max(1)];
        Ok(self.client.create_from_slice(f32::as_bytes(&zeros)))
    }

    fn tensor<const D: usize>(&self, handle: Handle, shape: [usize; D]) -> Tensor<D> {
        Tensor::from_primitive::<Wgpu>(CubeTensor::new_contiguous(
            self.client.clone(),
            self.cube_device.clone(),
            shape.into(),
            handle,
            DType::F32,
        ))
    }

    fn batch_size(&self, qpos: &Tensor<2>) -> Result<usize> {
        let n = qpos.dims()[0];
        if n == 0 {
            return Err(Error::Invalid("world batch cannot be empty".into()));
        }
        Ok(n)
    }

    fn state_handles(&self, state: &State, n: usize) -> Result<[Handle; 3]> {
        Ok([
            checked(&state.qpos, "qpos", &[n, self.nq()], &self.device)?,
            checked(&state.qvel, "qvel", &[n, self.nv()], &self.device)?,
            checked(&state.warm, "warm", &[n, self.nv()], &self.device)?,
        ])
    }

    fn domain_handles(&self, d: &Domain, n: usize) -> Result<[Handle; 2]> {
        Ok([
            checked(&d.friction, "friction", &[n], &self.device)?,
            checked(&d.com, "com", &[n, 3], &self.device)?,
        ])
    }

    /// Advance one control step (`substeps` substeps) and record a tape for [`Self::vjp`].
    pub fn step(
        &self,
        state: &State,
        ctrl: &Tensor<2>,
        domain: &Domain,
    ) -> Result<(State, ForestTape)> {
        let n = self.batch_size(&state.qpos)?;
        let d = self.packed.dims;
        let tape = ForestTape {
            worlds: n,
            device: self.device.clone(),
            layout_hash: self.layout_hash.clone(),
            data: self.allocate([n, d.substeps, d.tape_stride])?,
        };
        let out = self.advance(state, ctrl, domain, n, Some(&tape))?;
        Ok((out, tape))
    }

    /// Advance one control step without recording a tape.
    pub fn forward(&self, state: &State, ctrl: &Tensor<2>, domain: &Domain) -> Result<State> {
        let n = self.batch_size(&state.qpos)?;
        self.advance(state, ctrl, domain, n, None)
    }

    fn advance(
        &self,
        state: &State,
        ctrl: &Tensor<2>,
        domain: &Domain,
        n: usize,
        tape: Option<&ForestTape>,
    ) -> Result<State> {
        let d = self.packed.dims;
        let [q0, v0, w0] = self.state_handles(state, n)?;
        let ctrl_h = if d.nu == 0 {
            let _ = checked(ctrl, "ctrl", &[n, 0], &self.device)?;
            self.allocate_zeros([1])?
        } else {
            checked(ctrl, "ctrl", &[n, d.nu], &self.device)?
        };
        let [fric_h, com_h] = self.domain_handles(domain, n)?;

        // Ping-pong buffers so k-th substep reads previous output cleanly without aliasing.
        let q_a = self.allocate([n, d.nq])?;
        let v_a = self.allocate([n, d.nv])?;
        let w_a = self.allocate([n, d.nv])?;
        let q_b = self.allocate([n, d.nq])?;
        let v_b = self.allocate([n, d.nv])?;
        let w_b = self.allocate([n, d.nv])?;
        let work = self.allocate([n, d.work_stride])?;
        let mat_fb = self.allocate([if d.use_shared { 1 } else { n * d.mat_stride }])?;
        let empty_tape = self.allocate([1])?;
        let tape_handle = tape.map_or(&empty_tape, |t| &t.data);
        let record = tape.is_some();

        for k in 0..d.substeps {
            let (qi, vi, wi, qo, vo, wo) = if k == 0 {
                (&q0, &v0, &w0, &q_a, &v_a, &w_a)
            } else if k % 2 == 1 {
                (&q_a, &v_a, &w_a, &q_b, &v_b, &w_b)
            } else {
                (&q_b, &v_b, &w_b, &q_a, &v_a, &w_a)
            };
            launch_substep(
                &self.client,
                &self.packed,
                qi,
                vi,
                wi,
                &ctrl_h,
                &fric_h,
                &com_h,
                &work,
                &mat_fb,
                qo,
                vo,
                wo,
                tape_handle,
                n,
                k,
                record,
            )?;
        }

        let (qf, vf, wf) = if d.substeps % 2 == 1 {
            (q_a, v_a, w_a)
        } else {
            (q_b, v_b, w_b)
        };
        Ok(State {
            qpos: self.tensor(qf, [n, d.nq]),
            qvel: self.tensor(vf, [n, d.nv]),
            warm: self.tensor(wf, [n, d.nv]),
        })
    }

    /// Backpropagate cotangents through a recorded control step on Metal GPU.
    pub fn vjp(
        &self,
        tape: &ForestTape,
        domain: &Domain,
        dq_out: &Tensor<2>,
        dv_out: &Tensor<2>,
    ) -> Result<(Tensor<2>, Tensor<2>, Tensor<2>)> {
        if tape.device != self.device {
            return Err(Error::Invalid("tape belongs to a different device".into()));
        }
        if tape.layout_hash != self.layout_hash {
            return Err(Error::Invalid(
                "tape belongs to a different robot layout".into(),
            ));
        }
        let d = self.packed.dims;
        let n = tape.worlds;
        let [fric_h, com_h] = self.domain_handles(domain, n)?;
        let dq0 = checked(dq_out, "dq_out", &[n, d.nq], &self.device)?;
        let dv0 = checked(dv_out, "dv_out", &[n, d.nv], &self.device)?;

        let dq_a = self.allocate([n, d.nq])?;
        let dv_a = self.allocate([n, d.nv])?;
        let dq_b = self.allocate([n, d.nq])?;
        let dv_b = self.allocate([n, d.nv])?;
        let du_handle = if d.nu == 0 {
            self.allocate_zeros([1])?
        } else {
            self.allocate_zeros([n, d.nu])?
        };
        let work = self.allocate([n, d.work_stride])?;
        let mat_fb = self.allocate([if d.use_shared { 1 } else { n * d.mat_stride }])?;

        for step_rev in 0..d.substeps {
            let k = d.substeps - 1 - step_rev;
            let (bq_out, bv_out, bq_in, bv_in) = if step_rev == 0 {
                (&dq0, &dv0, &dq_a, &dv_a)
            } else if step_rev % 2 == 1 {
                (&dq_a, &dv_a, &dq_b, &dv_b)
            } else {
                (&dq_b, &dv_b, &dq_a, &dv_a)
            };
            launch_substep_vjp(
                &self.client,
                &self.packed,
                &tape.data,
                &fric_h,
                &com_h,
                bq_out,
                bv_out,
                &work,
                &mat_fb,
                bq_in,
                bv_in,
                &du_handle,
                n,
                k,
            )?;
        }

        let (dqf, dvf) = if d.substeps % 2 == 1 {
            (dq_a, dv_a)
        } else {
            (dq_b, dv_b)
        };
        let du_tensor = if d.nu == 0 {
            Tensor::zeros([n, 0], &self.device)
        } else {
            self.tensor(du_handle, [n, d.nu])
        };
        Ok((
            self.tensor(dqf, [n, d.nq]),
            self.tensor(dvf, [n, d.nv]),
            du_tensor,
        ))
    }

    /// Compute normalized positions and body kinematics on Metal GPU.
    pub fn kinematics(&self, state: &State, domain: &Domain) -> Result<Kinematics> {
        let n = self.batch_size(&state.qpos)?;
        let kd = self.kin_dims;
        let qpos = checked(&state.qpos, "qpos", &[n, kd.nq], &self.device)?;
        let qvel = checked(&state.qvel, "qvel", &[n, kd.nv], &self.device)?;
        let com = checked(&domain.com, "com", &[n, 3], &self.device)?;
        let qpos_norm = self.allocate([n, kd.nq])?;
        let xpos = self.allocate([n, kd.nb, 3])?;
        let xquat = self.allocate([n, kd.nb, 4])?;
        let cvel = self.allocate([n, kd.nb, 6])?;
        let subtree_com = self.allocate([n, kd.nb, 3])?;
        generic_kinematics::forward(
            &self.client,
            &self.kin_model,
            kd,
            &qpos,
            &qvel,
            &com,
            &qpos_norm,
            &xpos,
            &xquat,
            &cvel,
            &subtree_com,
            n,
        )?;
        Ok(Kinematics {
            qpos: self.tensor(qpos_norm, [n, kd.nq]),
            xpos: self.tensor(xpos, [n, kd.nb, 3]),
            xquat: self.tensor(xquat, [n, kd.nb, 4]),
            cvel: self.tensor(cvel, [n, kd.nb, 6]),
            subtree_com: self.tensor(subtree_com, [n, kd.nb, 3]),
        })
    }

    /// Backpropagate cotangents through [`Self::kinematics`] on Metal GPU.
    pub fn kinematics_vjp(
        &self,
        state: &State,
        domain: &Domain,
        grad: &Kinematics,
    ) -> Result<(Tensor<2>, Tensor<2>)> {
        let n = self.batch_size(&state.qpos)?;
        let kd = self.kin_dims;
        let qpos = checked(&state.qpos, "qpos", &[n, kd.nq], &self.device)?;
        let qvel = checked(&state.qvel, "qvel", &[n, kd.nv], &self.device)?;
        let com = checked(&domain.com, "com", &[n, 3], &self.device)?;
        let gqn = checked(&grad.qpos, "grad.qpos", &[n, kd.nq], &self.device)?;
        let gxpos = checked(&grad.xpos, "grad.xpos", &[n, kd.nb, 3], &self.device)?;
        let gxquat = checked(&grad.xquat, "grad.xquat", &[n, kd.nb, 4], &self.device)?;
        let gcvel = checked(&grad.cvel, "grad.cvel", &[n, kd.nb, 6], &self.device)?;
        let gsc = checked(
            &grad.subtree_com,
            "grad.subtree_com",
            &[n, kd.nb, 3],
            &self.device,
        )?;
        let gq = self.allocate([n, kd.nq])?;
        let gv = self.allocate([n, kd.nv])?;
        generic_kinematics::vjp(
            &self.client,
            &self.kin_model,
            kd,
            &qpos,
            &qvel,
            &com,
            &gqn,
            &gxpos,
            &gxquat,
            &gcvel,
            &gsc,
            &gq,
            &gv,
            n,
        )?;
        Ok((self.tensor(gq, [n, kd.nq]), self.tensor(gv, [n, kd.nv])))
    }

    /// Compute geodesic squared rotation error between batches of quaternions.
    pub fn rotation_error(&self, actual: &Tensor<2>, target: &Tensor<2>) -> Result<Tensor<1>> {
        let n = actual.dims()[0];
        if n == 0 {
            return Err(Error::Invalid(
                "rotation error batch cannot be empty".into(),
            ));
        }
        let a = checked(actual, "actual", &[n, 4], &self.device)?;
        let t = checked(target, "target", &[n, 4], &self.device)?;
        let out = self.allocate([n])?;
        let blocks = u32::try_from(n.div_ceil(256))
            .map_err(|_| Error::Invalid("batch size exceeds u32".into()))?;
        let n_u32 =
            u32::try_from(n).map_err(|_| Error::Invalid("batch size exceeds u32".into()))?;
        // SAFETY: Buffers match validated `[n, 4]` and `[n]` contiguous f32 allocations.
        unsafe {
            tracking_dsl::angle_forward::launch(
                &self.client,
                CubeCount::Static(blocks, 1, 1),
                CubeDim::new_1d(256),
                BufferArg::from_raw_parts(a, n * 4),
                BufferArg::from_raw_parts(t, n * 4),
                BufferArg::from_raw_parts(out.clone(), n),
                n_u32,
            );
        }
        Ok(self.tensor(out, [n]))
    }

    pub fn rotation_error_vjp(
        &self,
        actual: &Tensor<2>,
        target: &Tensor<2>,
        grad_out: &Tensor<1>,
    ) -> Result<(Tensor<2>, Tensor<2>)> {
        let n = actual.dims()[0];
        let a = checked(actual, "actual", &[n, 4], &self.device)?;
        let t = checked(target, "target", &[n, 4], &self.device)?;
        let g = checked(grad_out, "grad_out", &[n], &self.device)?;
        let ga = self.allocate([n, 4])?;
        let gt = self.allocate([n, 4])?;
        let blocks = u32::try_from(n.div_ceil(256))
            .map_err(|_| Error::Invalid("batch size exceeds u32".into()))?;
        let n_u32 =
            u32::try_from(n).map_err(|_| Error::Invalid("batch size exceeds u32".into()))?;
        // SAFETY: Buffers match validated `[n, 4]` and `[n]` contiguous f32 allocations.
        unsafe {
            tracking_dsl::angle_backward::launch(
                &self.client,
                CubeCount::Static(blocks, 1, 1),
                CubeDim::new_1d(256),
                BufferArg::from_raw_parts(a, n * 4),
                BufferArg::from_raw_parts(t, n * 4),
                BufferArg::from_raw_parts(g, n),
                BufferArg::from_raw_parts(ga.clone(), n * 4),
                BufferArg::from_raw_parts(gt.clone(), n * 4),
                n_u32,
            );
        }
        Ok((self.tensor(ga, [n, 4]), self.tensor(gt, [n, 4])))
    }
}

fn checked<const D: usize>(
    tensor: &Tensor<D>,
    name: &str,
    expected: &[usize; D],
    device: &Device,
) -> Result<Handle> {
    if tensor.dims() != *expected
        || tensor.dtype() != DType::F32
        || tensor.device().without_autodiff() != *device
    {
        return Err(Error::Invalid(format!(
            "{name} must be an f32 tensor of shape {expected:?} on the solver device"
        )));
    }
    let primitive = tensor
        .clone()
        .without_autodiff()
        .try_into_primitive::<Wgpu>()
        .map_err(|err| Error::Invalid(format!("{name}: {err:?}")))?;
    Ok(into_contiguous(primitive).handle)
}
