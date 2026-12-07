use burn::backend::Wgpu;
use burn::tensor::{DType, Device, Tensor};
use burn_cubecl::{kernel::into_contiguous, tensor::CubeTensor};
use burn_dispatch::DispatchDevice;
use cubecl::Device as CubeDevice;
use cubecl::client::Client;
use cubecl::device::MetalDevice;
use cubecl::prelude::{BufferArg, CubeCount, CubeDim, CubeElement};
use cubecl::server::Handle;

use crate::{Domain, Error, Kinematics, Result, State, Tape, solver_dsl, tracking_dsl};

const SUBSTEPS: usize = 4;
const RECORD: usize = 1472;
const LANES: u32 = 32;

/// Unitree G1 solver on a native Metal-backed Burn device.
pub struct Engine {
    device: Device,
    cube_device: CubeDevice,
    client: Client,
    kinematics_model: Handle,
    solver_model: Handle,
}

impl Engine {
    /// Return the default native Metal device for allocating solver and policy tensors.
    pub fn default_device() -> Result<Device> {
        CubeDevice::metal(MetalDevice::DefaultDevice)
            .map(Device::new)
            .map_err(|err| Error::Kernel(err.to_string()))
    }

    /// Open the G1 solver on the given native Metal device.
    pub fn new(device: &Device) -> Result<Self> {
        let DispatchDevice::Cube(cube_device @ CubeDevice::Metal(_)) = device.as_dispatch() else {
            return Err(Error::Unsupported);
        };
        let client = cube_device.client();
        Ok(Self {
            device: device.clone().without_autodiff(),
            cube_device: cube_device.clone(),
            kinematics_model: crate::kinematics_dsl::allocate_model(&client),
            solver_model: client.create_from_slice(u32::as_bytes(solver_dsl::MODEL_WORDS)),
            client,
        })
    }

    fn model_arg(&self) -> BufferArg {
        word_buffer(self.solver_model.clone(), solver_dsl::MODEL_WORDS.len())
    }

    fn allocate<const D: usize>(&self, shape: [usize; D]) -> Result<Handle> {
        let bytes = shape
            .into_iter()
            .try_fold(size_of::<f32>(), |size, dim| size.checked_mul(dim))
            .ok_or_else(|| Error::Invalid("G1 tensor size overflow".into()))?;
        Ok(self.client.empty(bytes))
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

    fn state(&self, state: &State, n: usize) -> Result<[Handle; 3]> {
        Ok([
            checked(&state.qpos, "qpos", &[n, 36], &self.device)?,
            checked(&state.qvel, "qvel", &[n, 35], &self.device)?,
            checked(&state.warm, "warm", &[n, 35], &self.device)?,
        ])
    }

    fn domain(&self, d: &Domain, n: usize) -> Result<[Handle; 2]> {
        Ok([
            checked(&d.friction, "friction", &[n], &self.device)?,
            checked(&d.com, "com", &[n, 3], &self.device)?,
        ])
    }

    /// Advance one control step and record its four substeps for the adjoint.
    pub fn step(&self, state: &State, ctrl: &Tensor<2>, domain: &Domain) -> Result<(State, Tape)> {
        let n = solver_batch(&state.qpos)?;
        let tape = Tape {
            data: self.allocate([n, SUBSTEPS, RECORD])?,
            worlds: n,
            device: self.device.clone(),
        };
        Ok((self.advance(state, ctrl, domain, n, Some(&tape))?, tape))
    }

    /// Advance one control step without retaining a tape.
    pub fn forward(&self, state: &State, ctrl: &Tensor<2>, domain: &Domain) -> Result<State> {
        self.advance(state, ctrl, domain, solver_batch(&state.qpos)?, None)
    }

    fn advance(
        &self,
        state: &State,
        ctrl: &Tensor<2>,
        d: &Domain,
        n: usize,
        tape: Option<&Tape>,
    ) -> Result<State> {
        let [qpos, qvel, warm] = self.state(state, n)?;
        let ctrl = checked(ctrl, "ctrl", &[n, 29], &self.device)?;
        let [friction, com] = self.domain(d, n)?;
        let out_qpos = self.allocate([n, 36])?;
        let out_qvel = self.allocate([n, 35])?;
        let out_warm = self.allocate([n, 35])?;
        let record = tape.is_some();
        let work = self.allocate([n, solver_dsl::HAND_WORDS])?;
        let contacts = self.allocate([n, 64, 8])?;
        let info = self.allocate([n, 4])?;
        let empty_tape = self.allocate([1])?;
        let tape_arg = || match tape {
            Some(tape) => word_buffer(tape.data.clone(), n * SUBSTEPS * RECORD),
            None => word_buffer(empty_tape.clone(), 1),
        };
        let worlds = int(n)?;
        let substeps = int(SUBSTEPS)?;
        for k in 0..substeps {
            let (q, v, w) = if k == 0 {
                (&qpos, &qvel, &warm)
            } else {
                (&out_qpos, &out_qvel, &out_warm)
            };
            let grid = CubeCount::Static(worlds as u32, 1, 1);
            let lanes = CubeDim::new_1d(LANES);
            solver_dsl::k_pre::launch(
                &self.client,
                grid.clone(),
                lanes,
                word_buffer(q.clone(), n * 36),
                word_buffer(v.clone(), n * 35),
                word_buffer(ctrl.clone(), n * 29),
                word_buffer(friction.clone(), n),
                word_buffer(com.clone(), n * 3),
                word_buffer(work.clone(), n * solver_dsl::HAND_WORDS),
                word_buffer(contacts.clone(), n * 64 * 8),
                tape_arg(),
                worlds,
                k,
                substeps,
                i32::from(record),
                self.model_arg(),
            );
            self.client.check([&work]).map_err(kernel_error)?;
            solver_dsl::k_post::launch(
                &self.client,
                grid,
                lanes,
                word_buffer(q.clone(), n * 36),
                word_buffer(v.clone(), n * 35),
                word_buffer(w.clone(), n * 35),
                word_buffer(work.clone(), n * solver_dsl::HAND_WORDS),
                word_buffer(out_qpos.clone(), n * 36),
                word_buffer(out_qvel.clone(), n * 35),
                word_buffer(out_warm.clone(), n * 35),
                word_buffer(info.clone(), n * 4),
                tape_arg(),
                worlds,
                10,
                k,
                substeps,
                i32::from(record),
                self.model_arg(),
            );
            self.client.check([&out_qpos]).map_err(kernel_error)?;
        }
        Ok(State {
            qpos: self.tensor(out_qpos, [n, 36]),
            qvel: self.tensor(out_qvel, [n, 35]),
            warm: self.tensor(out_warm, [n, 35]),
        })
    }

    /// Compute the position, velocity, and control cotangents for a recorded step.
    pub fn vjp(
        &self,
        tape: &Tape,
        domain: &Domain,
        dq: &Tensor<2>,
        dv: &Tensor<2>,
    ) -> Result<(Tensor<2>, Tensor<2>, Tensor<2>)> {
        if tape.device != self.device {
            return Err(Error::Invalid("Tape belongs to a different device".into()));
        }
        let n = tape.worlds;
        let [friction, com] = self.domain(domain, n)?;
        let dq = checked(dq, "qpos cotangent", &[n, 36], &self.device)?;
        let dv = checked(dv, "qvel cotangent", &[n, 35], &self.device)?;
        let (q, v, u) = (
            self.allocate([n, 36])?,
            self.allocate([n, 35])?,
            self.allocate([n, 29])?,
        );
        let info = self.allocate([n])?;
        let work = self.allocate([n, solver_dsl::ADJ_WORDS])?;
        let worlds = int(n)?;
        solver_dsl::k_adjoint::launch(
            &self.client,
            CubeCount::Static(worlds as u32, 1, 1),
            CubeDim::new_1d(LANES),
            word_buffer(tape.data.clone(), n * SUBSTEPS * RECORD),
            word_buffer(friction, n),
            word_buffer(com, n * 3),
            word_buffer(dq, n * 36),
            word_buffer(dv, n * 35),
            word_buffer(q.clone(), n * 36),
            word_buffer(v.clone(), n * 35),
            word_buffer(u.clone(), n * 29),
            word_buffer(info, n),
            word_buffer(work, n * solver_dsl::ADJ_WORDS),
            worlds,
            int(SUBSTEPS)?,
            self.model_arg(),
        );
        self.client.check([&q, &v, &u]).map_err(kernel_error)?;
        Ok((
            self.tensor(q, [n, 36]),
            self.tensor(v, [n, 35]),
            self.tensor(u, [n, 29]),
        ))
    }

    /// Compute the target torso pose relative to the simulated torso.
    pub fn torso_anchor(
        &self,
        q: &Tensor<2>,
        reference: &Tensor<2>,
        offset: [f32; 3],
    ) -> Result<Tensor<2>> {
        let n = batch(q)?;
        let q = checked(q, "qpos", &[n, 36], &self.device)?;
        let r = checked(reference, "reference torso", &[n, 13], &self.device)?;
        let output = self.allocate([n, 9])?;
        let rows = u32::try_from(n).map_err(kernel_error)?;
        let [x, y, z] = offset;
        tracking_dsl::anchor_forward::launch(
            &self.client,
            CubeCount::Static(rows.div_ceil(LANES), 1, 1),
            CubeDim::new_1d(LANES),
            word_buffer(q, n * 36),
            word_buffer(r, n * 13),
            word_buffer(output.clone(), n * 9),
            rows,
            x,
            y,
            z,
        );
        self.client.check([&output]).map_err(kernel_error)?;
        Ok(self.tensor(output, [n, 9]))
    }

    /// Propagate torso-anchor cotangents to the simulated generalized positions.
    pub fn torso_anchor_vjp(
        &self,
        q: &Tensor<2>,
        reference: &Tensor<2>,
        offset: [f32; 3],
        grad: &Tensor<2>,
    ) -> Result<Tensor<2>> {
        let n = batch(q)?;
        let q = checked(q, "qpos", &[n, 36], &self.device)?;
        let r = checked(reference, "reference torso", &[n, 13], &self.device)?;
        let g = checked(grad, "anchor cotangent", &[n, 9], &self.device)?;
        let dq = self.allocate([n, 36])?;
        let rows = u32::try_from(n).map_err(kernel_error)?;
        let [x, y, z] = offset;
        tracking_dsl::anchor_backward::launch(
            &self.client,
            CubeCount::Static(rows, 1, 1),
            CubeDim::new_1d(LANES),
            word_buffer(q, n * 36),
            word_buffer(r, n * 13),
            word_buffer(g, n * 9),
            word_buffer(dq.clone(), n * 36),
            x,
            y,
            z,
        );
        self.client.check([&dq]).map_err(kernel_error)?;
        Ok(self.tensor(dq, [n, 36]))
    }

    /// Compute the square of the shortest relative rotation angle in radians.
    pub fn rotation_error(&self, lhs: &Tensor<2>, rhs: &Tensor<2>) -> Result<Tensor<1>> {
        let n = batch(lhs)?;
        let a = checked(lhs, "orientation", &[n, 4], &self.device)?;
        let b = checked(rhs, "target orientation", &[n, 4], &self.device)?;
        let out = self.allocate([n])?;
        let rows = u32::try_from(n).map_err(kernel_error)?;
        tracking_dsl::angle_forward::launch(
            &self.client,
            CubeCount::Static(rows.div_ceil(LANES), 1, 1),
            CubeDim::new_1d(LANES),
            word_buffer(a, n * 4),
            word_buffer(b, n * 4),
            word_buffer(out.clone(), n),
            rows,
        );
        self.client.check([&out]).map_err(kernel_error)?;
        Ok(self.tensor(out, [n]))
    }

    /// Propagate angle cotangents to both input orientations.
    pub fn rotation_error_vjp(
        &self,
        lhs: &Tensor<2>,
        rhs: &Tensor<2>,
        grad: &Tensor<1>,
    ) -> Result<(Tensor<2>, Tensor<2>)> {
        let n = batch(lhs)?;
        let a = checked(lhs, "orientation", &[n, 4], &self.device)?;
        let b = checked(rhs, "target orientation", &[n, 4], &self.device)?;
        let g = checked(grad, "angle cotangent", &[n], &self.device)?;
        let (ga, gb) = (self.allocate([n, 4])?, self.allocate([n, 4])?);
        let rows = u32::try_from(n).map_err(kernel_error)?;
        tracking_dsl::angle_backward::launch(
            &self.client,
            CubeCount::Static(rows.div_ceil(LANES), 1, 1),
            CubeDim::new_1d(LANES),
            word_buffer(a, n * 4),
            word_buffer(b, n * 4),
            word_buffer(g, n),
            word_buffer(ga.clone(), n * 4),
            word_buffer(gb.clone(), n * 4),
            rows,
        );
        self.client.check([&ga, &gb]).map_err(kernel_error)?;
        Ok((self.tensor(ga, [n, 4]), self.tensor(gb, [n, 4])))
    }

    /// Compute normalized positions and rigid-body poses and velocities.
    pub fn kinematics(&self, state: &State, domain: &Domain) -> Result<Kinematics> {
        let n = batch(&state.qpos)?;
        let [qpos, qvel, _] = self.state(state, n)?;
        let com = checked(&domain.com, "com", &[n, 3], &self.device)?;
        let qn = self.allocate([n, 36])?;
        let xp = self.allocate([n, 31, 3])?;
        let xq = self.allocate([n, 31, 4])?;
        let cv = self.allocate([n, 31, 6])?;
        let sc = self.allocate([n, 31, 3])?;
        crate::kinematics_dsl::forward(
            &self.client,
            &self.kinematics_model,
            n,
            [&qpos, &qvel, &com],
            [&qn, &xp, &xq, &cv, &sc],
        )?;
        Ok(Kinematics {
            qpos: self.tensor(qn, [n, 36]),
            xpos: self.tensor(xp, [n, 31, 3]),
            xquat: self.tensor(xq, [n, 31, 4]),
            cvel: self.tensor(cv, [n, 31, 6]),
            subtree_com: self.tensor(sc, [n, 31, 3]),
        })
    }

    /// Propagate rigid-body kinematics cotangents to generalized positions and velocities.
    pub fn kinematics_vjp(
        &self,
        state: &State,
        domain: &Domain,
        g: &Kinematics,
    ) -> Result<(Tensor<2>, Tensor<2>)> {
        let n = batch(&state.qpos)?;
        let [qpos, qvel, _] = self.state(state, n)?;
        let com = checked(&domain.com, "com", &[n, 3], &self.device)?;
        let qn = checked(&g.qpos, "qpos cotangent", &[n, 36], &self.device)?;
        let xp = checked(&g.xpos, "xpos cotangent", &[n, 31, 3], &self.device)?;
        let xq = checked(&g.xquat, "xquat cotangent", &[n, 31, 4], &self.device)?;
        let cv = checked(&g.cvel, "cvel cotangent", &[n, 31, 6], &self.device)?;
        let sc = checked(
            &g.subtree_com,
            "subtree_com cotangent",
            &[n, 31, 3],
            &self.device,
        )?;
        let (q, v) = (self.allocate([n, 36])?, self.allocate([n, 35])?);
        crate::kinematics_dsl::vjp(
            &self.client,
            &self.kinematics_model,
            n,
            [&qpos, &qvel, &com],
            [&qn, &xp, &xq, &cv, &sc],
            [&q, &v],
        )?;
        Ok((self.tensor(q, [n, 36]), self.tensor(v, [n, 35])))
    }
}

fn word_buffer(handle: Handle, len: usize) -> BufferArg {
    // SAFETY: callers pass the length of a checked or allocated contiguous 32-bit buffer.
    unsafe { BufferArg::from_raw_parts(handle, len) }
}

fn int(n: usize) -> Result<i32> {
    i32::try_from(n).map_err(|_| Error::Invalid("too many worlds".into()))
}

fn solver_batch(qpos: &Tensor<2>) -> Result<usize> {
    let n = batch(qpos)?;
    if n > i32::MAX as usize / solver_dsl::HAND_WORDS {
        return Err(Error::Invalid(
            "G1 solver scratch exceeds 32-bit indexing".into(),
        ));
    }
    Ok(n)
}

fn batch<const D: usize>(tensor: &Tensor<D>) -> Result<usize> {
    let n = tensor.dims()[0];
    if n == 0
        || n.checked_mul(SUBSTEPS * RECORD)
            .is_none_or(|size| int(size).is_err())
    {
        return Err(Error::Invalid("invalid world count".into()));
    }
    Ok(n)
}

fn checked<const D: usize>(
    tensor: &Tensor<D>,
    name: &str,
    dims: &[usize; D],
    device: &Device,
) -> Result<Handle> {
    if tensor.dims() != *dims
        || tensor.dtype() != DType::F32
        || tensor.device().without_autodiff() != *device
    {
        return Err(Error::Invalid(format!(
            "{name} must be an f32 tensor of shape {dims:?} on the solver device"
        )));
    }
    let primitive = tensor
        .clone()
        .without_autodiff()
        .try_into_primitive::<Wgpu>()
        .map_err(|err| Error::Invalid(format!("{name}: {err:?}")))?;
    Ok(into_contiguous(primitive).handle)
}

fn kernel_error(error: impl std::fmt::Display) -> Error {
    Error::Kernel(error.to_string())
}
