//! Generic multi-robot differentiable physics & kinematics engine on CubeCL Metal.
//!
//! Accepts any [`EngineModel`] + [`Layout`] validated by `surprise-model` / `surprise-layout`
//! and JIT-specializes CubeCL Metal kernels for its exact dimensions.

use burn::backend::Wgpu;
use burn::tensor::{DType, Device, Int, Tensor};
use burn_cubecl::{kernel::into_contiguous, tensor::CubeTensor};
use burn_dispatch::DispatchDevice;
use cubecl::Device as CubeDevice;
use cubecl::client::Client;
use cubecl::device::MetalDevice;
use cubecl::prelude::{BufferArg, CubeCount, CubeDim, CubeElement};
use cubecl::server::Handle;
use surprise_layout::{Layout, model_hash};
use surprise_model::EngineModel;

use crate::forest_solver::{PackedForestModel, launch_step, launch_vjp};
use crate::generic_kinematics::{self, KinDims};
use crate::{Domain, Error, Kinematics, PhysicsDr, Result, State, StepResult, tracking_dsl};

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
    nominal_dr_cache: std::sync::Mutex<Option<(usize, Handle)>>,
    work_cache: std::sync::Mutex<Option<(usize, Handle)>>,
    mat_fb_cache: std::sync::Mutex<Option<(usize, Handle)>>,
    dummy_handle: Handle,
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
        let dummy_handle = client.create_from_slice(f32::as_bytes(&[0.0f32]));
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
            nominal_dr_cache: std::sync::Mutex::new(None),
            work_cache: std::sync::Mutex::new(None),
            mat_fb_cache: std::sync::Mutex::new(None),
            dummy_handle,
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

    fn dr_handle(&self, dr: Option<&PhysicsDr>, n: usize) -> Result<Handle> {
        if let Some(dr) = dr {
            return checked(&dr.params, "dr.params", &[n, 6], &self.device);
        }
        let mut cache = self
            .nominal_dr_cache
            .lock()
            .map_err(|_| Error::Kernel("nominal_dr_cache lock poisoned".into()))?;
        if let Some((cached_n, handle)) = cache.as_ref()
            && *cached_n >= n
        {
            return Ok(handle.clone());
        }
        let mut vals = Vec::with_capacity(n * 6);
        for _ in 0..n {
            vals.extend_from_slice(&[1.0f32, 1.0, 1.0, 1.0, 1.0, 0.0]);
        }
        let handle = self.client.create_from_slice(f32::as_bytes(&vals));
        *cache = Some((n, handle.clone()));
        Ok(handle)
    }

    fn cached_scratch_elems(
        &self,
        slot: &std::sync::Mutex<Option<(usize, Handle)>>,
        n: usize,
        stride: usize,
        label: &'static str,
    ) -> Result<Handle> {
        let needed = n
            .checked_mul(stride)
            .ok_or_else(|| Error::Invalid("forest scratch size overflow".into()))?;
        let mut cache = slot
            .lock()
            .map_err(|_| Error::Kernel(format!("{label} lock poisoned")))?;
        if let Some((cached_elems, handle)) = cache.as_ref()
            && *cached_elems >= needed
        {
            return Ok(handle.clone());
        }
        let handle = self.allocate([n, stride])?;
        *cache = Some((needed, handle.clone()));
        Ok(handle)
    }

    /// Drops transient physics scratchpad buffers (`work` and `mat_fb`) back to CubeCL's pool
    /// without invoking driver-level page deallocation, allowing subsequent optimizer steps to
    /// reuse those pages immediately.
    pub fn drop_work_scratch(&self) {
        if let Ok(mut guard) = self.work_cache.lock() {
            *guard = None;
        }
        if let Ok(mut guard) = self.mat_fb_cache.lock() {
            *guard = None;
        }
    }

    /// Releases all cached scratch buffers and asks CubeCL to return empty pages to Metal.
    pub fn release_scratch(&self) {
        self.drop_work_scratch();
        if let Ok(mut guard) = self.nominal_dr_cache.lock() {
            *guard = None;
        }
        let _ = self.client.memory_cleanup();
    }

    fn mat_fb_handle(&self, n: usize) -> Result<Handle> {
        let d = self.packed.dims;
        if d.use_shared {
            return Ok(self.dummy_handle.clone());
        }
        self.cached_scratch_elems(&self.mat_fb_cache, n, d.mat_stride, "mat_fb_cache")
    }

    /// Advance one control step with optional Sim-to-Real [`PhysicsDr`] multipliers `[N, 6]`
    /// and return both next [`State`] and per-body normal contact forces `[N, nb]`.
    pub fn step_with_dr(
        &self,
        state: &State,
        ctrl: &Tensor<2>,
        domain: &Domain,
        dr: Option<&PhysicsDr>,
    ) -> Result<(StepResult, ForestTape)> {
        let n = self.batch_size(&state.qpos)?;
        let d = self.packed.dims;
        let tape = ForestTape {
            worlds: n,
            device: self.device.clone(),
            layout_hash: self.layout_hash.clone(),
            data: self.allocate([n, d.substeps, d.tape_stride])?,
        };
        let out = self.advance_with_dr(state, ctrl, domain, dr, n, Some(&tape), true)?;
        Ok((out, tape))
    }

    /// Forward-only step with optional [`PhysicsDr`] multipliers `[N, 6]` and per-body contact forces.
    pub fn forward_with_dr(
        &self,
        state: &State,
        ctrl: &Tensor<2>,
        domain: &Domain,
        dr: Option<&PhysicsDr>,
    ) -> Result<StepResult> {
        let n = self.batch_size(&state.qpos)?;
        self.advance_with_dr(state, ctrl, domain, dr, n, None, true)
    }

    /// Reverse-mode VJP matching [`Self::step_with_dr`].
    pub fn vjp_with_dr(
        &self,
        tape: &ForestTape,
        domain: &Domain,
        dr: Option<&PhysicsDr>,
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
        let dr_h = self.dr_handle(dr, n)?;
        let dq0 = checked(dq_out, "dq_out", &[n, d.nq], &self.device)?;
        let dv0 = checked(dv_out, "dv_out", &[n, d.nv], &self.device)?;

        let dqf = self.allocate([n, d.nq])?;
        let dvf = self.allocate([n, d.nv])?;
        let du_handle = if d.nu == 0 {
            self.dummy_handle.clone()
        } else {
            self.allocate([n, d.nu])?
        };
        let work =
            self.cached_scratch_elems(&self.work_cache, n, d.work_vjp_stride, "work_cache")?;
        let mat_fb = self.mat_fb_handle(n)?;

        launch_vjp(
            &self.client,
            &self.packed,
            &tape.data,
            &fric_h,
            &com_h,
            &dr_h,
            &dq0,
            &dv0,
            &work,
            &mat_fb,
            &dqf,
            &dvf,
            &du_handle,
            n,
        )?;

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
        let res = self.advance_with_dr(state, ctrl, domain, None, n, Some(&tape), false)?;
        Ok((res.state, tape))
    }

    /// Advance one control step without recording a tape.
    pub fn forward(&self, state: &State, ctrl: &Tensor<2>, domain: &Domain) -> Result<State> {
        let n = self.batch_size(&state.qpos)?;
        Ok(self
            .advance_with_dr(state, ctrl, domain, None, n, None, false)?
            .state)
    }

    #[allow(clippy::too_many_arguments)]
    fn advance_with_dr(
        &self,
        state: &State,
        ctrl: &Tensor<2>,
        domain: &Domain,
        dr: Option<&PhysicsDr>,
        n: usize,
        tape: Option<&ForestTape>,
        compute_contact_forces: bool,
    ) -> Result<StepResult> {
        let d = self.packed.dims;
        let [q0, v0, w0] = self.state_handles(state, n)?;
        let ctrl_h = if d.nu == 0 {
            let _ = checked(ctrl, "ctrl", &[n, 0], &self.device)?;
            self.dummy_handle.clone()
        } else {
            checked(ctrl, "ctrl", &[n, d.nu], &self.device)?
        };
        let [fric_h, com_h] = self.domain_handles(domain, n)?;
        let dr_h = self.dr_handle(dr, n)?;

        let qf = self.allocate([n, d.nq])?;
        let vf = self.allocate([n, d.nv])?;
        let wf = self.allocate([n, d.nv])?;
        let cf = if compute_contact_forces {
            self.allocate([n, d.nb])?
        } else {
            self.dummy_handle.clone()
        };
        let work =
            self.cached_scratch_elems(&self.work_cache, n, d.work_fwd_stride, "work_cache")?;
        let mat_fb = self.mat_fb_handle(n)?;
        let tape_handle = tape.map_or(&self.dummy_handle, |t| &t.data);
        let record = tape.is_some();

        launch_step(
            &self.client,
            &self.packed,
            &q0,
            &v0,
            &w0,
            &ctrl_h,
            &fric_h,
            &com_h,
            &dr_h,
            &work,
            &mat_fb,
            &qf,
            &vf,
            &wf,
            tape_handle,
            &cf,
            n,
            record,
            compute_contact_forces,
        )?;

        Ok(StepResult {
            state: State {
                qpos: self.tensor(qf, [n, d.nq]),
                qvel: self.tensor(vf, [n, d.nv]),
                warm: self.tensor(wf, [n, d.nv]),
            },
            contact_forces: if compute_contact_forces {
                self.tensor(cf, [n, d.nb])
            } else {
                Tensor::zeros([n, d.nb], &self.device)
            },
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
        self.vjp_with_dr(tape, domain, None, dq_out, dv_out)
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
    name: &'static str,
    expected: &[usize; D],
    device: &Device,
) -> Result<Handle> {
    if tensor.dims() != *expected {
        return Err(Error::ShapeMismatch {
            context: name,
            expected: format!("{expected:?}"),
            actual: format!("{:?}", tensor.dims()),
        });
    }
    if tensor.dtype() != DType::F32 || tensor.device().without_autodiff() != *device {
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

/// Fused single-kernel Metal gather of `horizon` strided future goal frames clamped to `clip_end`.
///
/// Returns `None` when tensors are not Metal `F32`/`I32` so callers fall back to generic Burn ops.
pub fn gather_goal_window(
    goal_lib: &Tensor<2>,
    clip_end: &Tensor<1, Int>,
    frames: &Tensor<1, Int>,
    horizon: usize,
    stride: usize,
) -> Option<Tensor<2>> {
    let [lib_rows, channels] = goal_lib.dims();
    let [n] = frames.dims();
    if n == 0 || lib_rows == 0 || channels == 0 || horizon == 0 || clip_end.dims() != [lib_rows] {
        return None;
    }
    if goal_lib.dtype() != DType::F32
        || clip_end.dtype() != DType::I32
        || frames.dtype() != DType::I32
    {
        return None;
    }
    let device = goal_lib.device().without_autodiff();
    if clip_end.device().without_autodiff() != device
        || frames.device().without_autodiff() != device
    {
        return None;
    }
    let DispatchDevice::Cube(cube_device @ CubeDevice::Metal(_)) = device.as_dispatch() else {
        return None;
    };
    let n_u32 = u32::try_from(n).ok()?;
    let ch_u32 = u32::try_from(channels).ok()?;
    let h_u32 = u32::try_from(horizon).ok()?;
    let s_u32 = u32::try_from(stride).ok()?;
    let out_cols = horizon.checked_mul(channels)?;
    let out_elems = n.checked_mul(out_cols)?;
    let out_bytes = out_elems.checked_mul(size_of::<f32>())?;

    let lib_cube = into_contiguous(
        goal_lib
            .clone()
            .without_autodiff()
            .try_into_primitive::<Wgpu>()
            .ok()?,
    );
    let end_cube = into_contiguous(clip_end.clone().try_into_primitive::<Wgpu>().ok()?);
    let frames_cube = into_contiguous(frames.clone().try_into_primitive::<Wgpu>().ok()?);
    let client = lib_cube.client.clone();
    let out_handle = client.empty(out_bytes.max(4));
    // SAFETY: All device buffers are contiguous with verified element counts matching
    // `[lib_rows, channels]` (f32), `[lib_rows]` (i32), `[n]` (i32), and `[n, horizon * channels]` (f32).
    unsafe {
        tracking_dsl::gather_goal_i32::launch(
            &client,
            CubeCount::Static(n_u32, 1, 1),
            CubeDim::new_1d(256),
            BufferArg::from_raw_parts(lib_cube.handle, lib_rows * channels),
            BufferArg::from_raw_parts(end_cube.handle, lib_rows),
            BufferArg::from_raw_parts(frames_cube.handle, n),
            BufferArg::from_raw_parts(out_handle.clone(), out_elems),
            ch_u32,
            h_u32,
            s_u32,
        );
    }
    Some(Tensor::from_primitive::<Wgpu>(CubeTensor::new_contiguous(
        client,
        cube_device.clone(),
        [n, out_cols].into(),
        out_handle,
        DType::F32,
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::TensorData;
    use surprise_layout::Layout;
    use surprise_model::EngineModel;

    fn g1_engine() -> (Device, EngineModel, ForestEngine) {
        let device = ForestEngine::default_device().expect("Metal device");
        let model: EngineModel = serde_json::from_str(include_str!(
            "../../surprise-layout/tests/fixtures/g1_model.json"
        ))
        .expect("g1_model.json");
        let layout = Layout::from_model(&model, "torso_link").expect("layout");
        let engine = ForestEngine::from_model(&device, &model, &layout).expect("ForestEngine");
        (device, model, engine)
    }

    fn to_vec<const D: usize>(t: Tensor<D>) -> Vec<f32> {
        t.to_data().try_into_vec::<f32>().expect("f32 tensor")
    }

    fn standing_state(engine: &ForestEngine, device: &Device, z: f32) -> State {
        let mut q = vec![0.0f32; engine.nq()];
        q[2] = z;
        q[3] = 1.0;
        State {
            qpos: Tensor::from_data(TensorData::new(q, [1, engine.nq()]), device),
            qvel: Tensor::zeros([1, engine.nv()], device),
            warm: Tensor::zeros([1, engine.nv()], device),
        }
    }

    #[test]
    fn physics_dr_nominal_matches_step_and_vjp_matches_fd_and_contact_forces() {
        let (device, model, engine) = g1_engine();
        let n = 1usize;
        let domain = Domain {
            friction: Tensor::from_data(TensorData::new(vec![0.8f32], [n]), &device),
            com: Tensor::zeros([n, 3], &device),
        };
        let state = standing_state(&engine, &device, 0.755);
        let ctrl_vec: Vec<f32> = (0..engine.nu())
            .map(|i| 0.15 * ((i as f32) * 0.37).sin())
            .collect();
        let ctrl = Tensor::from_data(TensorData::new(ctrl_vec.clone(), [n, engine.nu()]), &device);

        // 1. Nominal PhysicsDr matches step() / vjp() bit-exact / < 1e-6.
        let dr_nom = PhysicsDr::nominal(n, &device);
        let (base_state, base_tape) = engine.step(&state, &ctrl, &domain).unwrap();
        let (nom_res, nom_tape) = engine
            .step_with_dr(&state, &ctrl, &domain, Some(&dr_nom))
            .unwrap();
        for (a, b) in to_vec(base_state.qpos.clone())
            .iter()
            .zip(to_vec(nom_res.state.qpos.clone()).iter())
        {
            assert!((a - b).abs() < 1e-6, "qpos mismatch: {a} vs {b}");
        }
        for (a, b) in to_vec(base_state.qvel.clone())
            .iter()
            .zip(to_vec(nom_res.state.qvel.clone()).iter())
        {
            assert!((a - b).abs() < 1e-6, "qvel mismatch: {a} vs {b}");
        }

        let cot_q_vec: Vec<f32> = (0..engine.nq())
            .map(|i| ((i as f32) * 0.41 + 0.2).cos())
            .collect();
        let cot_v_vec: Vec<f32> = (0..engine.nv())
            .map(|i| ((i as f32) * 0.29 - 0.3).sin())
            .collect();
        let cot_q = Tensor::from_data(
            TensorData::new(cot_q_vec.clone(), [n, engine.nq()]),
            &device,
        );
        let cot_v = Tensor::from_data(
            TensorData::new(cot_v_vec.clone(), [n, engine.nv()]),
            &device,
        );

        let (dq0, dv0, du0) = engine.vjp(&base_tape, &domain, &cot_q, &cot_v).unwrap();
        let (dqn, dvn, dun) = engine
            .vjp_with_dr(&nom_tape, &domain, Some(&dr_nom), &cot_q, &cot_v)
            .unwrap();
        for (a, b) in to_vec(dq0).iter().zip(to_vec(dqn).iter()) {
            assert!((a - b).abs() < 1e-5, "dq mismatch: {a} vs {b}");
        }
        for (a, b) in to_vec(dv0).iter().zip(to_vec(dvn).iter()) {
            assert!((a - b).abs() < 1e-5, "dv mismatch: {a} vs {b}");
        }
        for (a, b) in to_vec(du0).iter().zip(to_vec(dun).iter()) {
            assert!((a - b).abs() < 1e-5, "du mismatch: {a} vs {b}");
        }

        // 2. Non-nominal PhysicsDr changes trajectory physically AND vjp_with_dr matches central FD on ctrl.
        let dr_pert = PhysicsDr {
            params: Tensor::from_data(
                TensorData::new(vec![1.2f32, 0.85, 1.1, 0.8, 1.5, 0.3], [n, 6]),
                &device,
            ),
        };
        let (pert_res, pert_tape) = engine
            .step_with_dr(&state, &ctrl, &domain, Some(&dr_pert))
            .unwrap();
        let q_diff: f32 = to_vec(nom_res.state.qpos.clone())
            .iter()
            .zip(to_vec(pert_res.state.qpos.clone()).iter())
            .map(|(a, b)| (a - b).abs())
            .sum();
        assert!(
            q_diff > 1e-4,
            "DR did not perturb trajectory: diff={q_diff}"
        );

        let (_, _, du_pert) = engine
            .vjp_with_dr(&pert_tape, &domain, Some(&dr_pert), &cot_q, &cot_v)
            .unwrap();
        let du_vec = to_vec(du_pert);
        let dir: Vec<f32> = (0..engine.nu())
            .map(|i| ((i as f32) * 0.63 + 0.1).sin())
            .collect();
        let adj_proj: f32 = du_vec.iter().zip(dir.iter()).map(|(g, d)| g * d).sum();

        let eps = 1e-3f32;
        let ctrl_plus: Vec<f32> = ctrl_vec
            .iter()
            .zip(dir.iter())
            .map(|(u, d)| u + eps * d)
            .collect();
        let ctrl_minus: Vec<f32> = ctrl_vec
            .iter()
            .zip(dir.iter())
            .map(|(u, d)| u - eps * d)
            .collect();
        let res_plus = engine
            .forward_with_dr(
                &state,
                &Tensor::from_data(TensorData::new(ctrl_plus, [n, engine.nu()]), &device),
                &domain,
                Some(&dr_pert),
            )
            .unwrap();
        let res_minus = engine
            .forward_with_dr(
                &state,
                &Tensor::from_data(TensorData::new(ctrl_minus, [n, engine.nu()]), &device),
                &domain,
                Some(&dr_pert),
            )
            .unwrap();
        let qp = to_vec(res_plus.state.qpos);
        let qm = to_vec(res_minus.state.qpos);
        let vp = to_vec(res_plus.state.qvel);
        let vm = to_vec(res_minus.state.qvel);
        let fd_proj: f32 = cot_q_vec
            .iter()
            .zip(qp.iter().zip(qm.iter()))
            .map(|(c, (p, m))| c * (p - m) / (2.0 * eps))
            .sum::<f32>()
            + cot_v_vec
                .iter()
                .zip(vp.iter().zip(vm.iter()))
                .map(|(c, (p, m))| c * (p - m) / (2.0 * eps))
                .sum::<f32>();
        let rel_err = (adj_proj - fd_proj).abs() / fd_proj.abs().max(1.0);
        assert!(
            rel_err < 0.05,
            "vjp_with_dr mismatch vs central FD: adj={adj_proj}, fd={fd_proj}, rel_err={rel_err}"
        );

        // 3. Grounded G1 reports positive normal contact force (~mg ≈ 340 N) on feet bodies.
        let mut s = standing_state(&engine, &device, 0.788);
        let zero_ctrl = Tensor::zeros([n, engine.nu()], &device);
        let mut last_cf = vec![0.0f32; engine.nb()];
        for _ in 0..10 {
            let step_res = engine
                .forward_with_dr(&s, &zero_ctrl, &domain, Some(&dr_nom))
                .unwrap();
            s = step_res.state;
            last_cf = to_vec(step_res.contact_forces);
        }
        let foot_indices: Vec<usize> = model
            .bodies
            .iter()
            .enumerate()
            .filter_map(|(idx, b)| {
                if b.name.contains("ankle_roll") {
                    Some(idx)
                } else {
                    None
                }
            })
            .collect();
        assert_eq!(foot_indices.len(), 2);
        let foot_force_sum: f32 = foot_indices.iter().map(|&idx| last_cf[idx]).sum();
        assert!(
            foot_force_sum > 200.0 && foot_force_sum < 500.0,
            "expected grounded G1 feet normal force ~mg (~330-340 N), got {foot_force_sum} N (forces={last_cf:?})"
        );
        for &idx in &foot_indices {
            assert!(
                last_cf[idx] > 50.0,
                "expected positive normal force on foot body {idx}, got {}",
                last_cf[idx]
            );
        }
    }

    #[test]
    fn gather_goal_window_matches_reference_across_clip_boundaries() {
        let device = ForestEngine::default_device().expect("Metal device");
        let lib_rows = 25usize;
        let channels = 68usize;
        let lib_vals: Vec<f32> = (0..lib_rows * channels)
            .map(|i| ((i as f32) * 0.13).sin() + (i / channels) as f32)
            .collect();
        let goal_lib =
            Tensor::<2>::from_data(TensorData::new(lib_vals, [lib_rows, channels]), &device);
        // Two clips: [0..12] (end=11) and [12..25] (end=24)
        let ends: Vec<i32> = (0..lib_rows)
            .map(|f| if f < 12 { 11 } else { 24 })
            .collect();
        let clip_end = Tensor::<1, Int>::from_data(TensorData::new(ends, [lib_rows]), &device);
        let frames_vec = vec![0i32, 5, 10, 11, 12, 18, 22, 24];
        let n = frames_vec.len();
        let frames = Tensor::<1, Int>::from_data(TensorData::new(frames_vec, [n]), &device);

        for (horizon, stride) in [(10usize, 1usize), (4usize, 3usize)] {
            let fast = gather_goal_window(&goal_lib, &clip_end, &frames, horizon, stride)
                .expect("Metal gather_goal_window");
            let offsets: Vec<i32> = (0..horizon).map(|k| (k * stride) as i32).collect();
            let offset_t =
                Tensor::<2, Int>::from_data(TensorData::new(offsets, [1, horizon]), &device);
            let ends_ref = clip_end
                .clone()
                .select(0, frames.clone())
                .unsqueeze_dim::<2>(1)
                .expand([n, horizon]);
            let flat_ids = (frames.clone().unsqueeze_dim::<2>(1) + offset_t)
                .min_pair(ends_ref)
                .reshape([n * horizon]);
            let expected = goal_lib
                .clone()
                .select(0, flat_ids)
                .reshape([n, horizon * channels]);
            assert_eq!(to_vec(fast), to_vec(expected));
        }
    }
}
