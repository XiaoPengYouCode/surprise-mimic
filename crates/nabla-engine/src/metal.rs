use crate::{Domain, Error, Kinematics, Result, State, Tape, checked};
use candle_core::{DType, Device, MetalStorage, Shape, Storage, Tensor, op::BackpropOp};
use candle_metal_kernels::metal::ComputePipeline;
use objc2_metal::{MTLCompileOptions, MTLLanguageVersion, MTLSize};

const SUBSTEPS: usize = 4;
const RECORD: usize = 1472;

enum Arg<'a> {
    Read(&'a Tensor),
    Write(&'a Tensor),
    Params([i32; 6]),
}
use Arg::{Params, Read, Write};

pub struct Engine {
    device: Device,
    pre: ComputePipeline,
    post: ComputePipeline,
    adjoint: ComputePipeline,
    kin: ComputePipeline,
    kin_vjp: ComputePipeline,
    hand_words: usize,
    adj_words: usize,
}

impl Engine {
    pub fn new(device: &Device) -> Result<Self> {
        let metal = device.as_metal_device().map_err(|_| Error::Unsupported)?;
        let raw = metal.device();
        let source = include_str!(concat!(env!("OUT_DIR"), "/g1.metal")).replace(
            "#include \"prelude.metal\"",
            include_str!("../kernels/prelude.metal"),
        );
        let options = MTLCompileOptions::new();
        #[allow(deprecated)]
        options.setFastMathEnabled(false);
        options.setLanguageVersion(MTLLanguageVersion::Version3_1);
        let lib = raw.new_library_with_source(&source, Some(&options))?;
        let pipeline = |name| -> Result<_> {
            Ok(raw.new_compute_pipeline_state_with_function(&lib.get_function(name, None)?)?)
        };
        let query = |name| -> Result<Vec<u32>> {
            let t = Tensor::zeros(8, DType::U32, device)?;
            dispatch(device, &pipeline(name)?, &[Write(&t)], 1, 1)?;
            Ok(t.to_vec1()?)
        };
        let sizes = query("k_sizes")?;
        let wpt = query("k_wpt")?;
        if wpt[..4] != [1; 4] || sizes[0] == 0 || sizes[0] % 4 != 0 || wpt[4] % 4 != 0 {
            return Err(Error::Invalid("unexpected G1 Metal kernel layout".into()));
        }
        Ok(Self {
            device: device.clone(),
            pre: pipeline("k_pre")?,
            post: pipeline("k_post")?,
            adjoint: pipeline("k_adjoint")?,
            kin: pipeline("k_kin")?,
            kin_vjp: pipeline("k_kin_vjp")?,
            hand_words: usize::try_from(sizes[0] / 4)
                .map_err(|_| Error::Invalid("Hand layout overflow".into()))?,
            adj_words: usize::try_from(wpt[4] / 4)
                .map_err(|_| Error::Invalid("AdjDev layout overflow".into()))?,
        })
    }

    fn empty(&self, shape: impl Into<Shape>) -> Result<Tensor> {
        let shape = shape.into();
        let count = shape
            .dims()
            .iter()
            .try_fold(1usize, |n, &d| n.checked_mul(d))
            .filter(|n| n.checked_mul(4).is_some())
            .ok_or_else(|| Error::Invalid("G1 tensor size overflow".into()))?;
        let metal = self.device.as_metal_device()?;
        let buffer = metal.new_buffer(count, DType::F32, "Nabla G1")?;
        let s = MetalStorage::new(buffer, metal.clone(), count, DType::F32);
        Ok(Tensor::from_storage(
            Storage::Metal(s),
            shape,
            BackpropOp::none(),
            false,
        ))
    }

    fn state(&self, state: &State, n: usize) -> Result<State> {
        Ok(State {
            qpos: checked(&state.qpos, "qpos", &[n, 36], &self.device)?,
            qvel: checked(&state.qvel, "qvel", &[n, 35], &self.device)?,
            warm: checked(&state.warm, "warm", &[n, 35], &self.device)?,
        })
    }

    fn domain(&self, d: &Domain, n: usize) -> Result<Domain> {
        Ok(Domain {
            friction: checked(&d.friction, "friction", &[n], &self.device)?,
            com: checked(&d.com, "com", &[n, 3], &self.device)?,
        })
    }

    pub fn step(&self, state: &State, ctrl: &Tensor, domain: &Domain) -> Result<(State, Tape)> {
        let n = batch(&state.qpos)?;
        let tape = Tape {
            data: self.empty((n, SUBSTEPS, RECORD))?,
        };
        Ok((self.advance(state, ctrl, domain, n, Some(&tape))?, tape))
    }

    pub fn forward(&self, state: &State, ctrl: &Tensor, domain: &Domain) -> Result<State> {
        self.advance(state, ctrl, domain, batch(&state.qpos)?, None)
    }

    fn advance(
        &self,
        state: &State,
        ctrl: &Tensor,
        d: &Domain,
        n: usize,
        tape: Option<&Tape>,
    ) -> Result<State> {
        let input = self.state(state, n)?;
        let ctrl = checked(ctrl, "ctrl", &[n, 29], &self.device)?;
        let d = self.domain(d, n)?;
        let out = State {
            qpos: self.empty((n, 36))?,
            qvel: self.empty((n, 35))?,
            warm: self.empty((n, 35))?,
        };
        let record = tape.is_some();
        let work = self.empty((n, self.hand_words))?;
        let contacts = self.empty((n, 64, 8))?;
        let info = self.empty((n, 4))?;
        let unused = self.empty(1)?;
        let tape_data = tape.map_or(&unused, |t| &t.data);
        for k in 0..4 {
            let s = if k == 0 { &input } else { &out };
            let p = [int(n)?, 10, 4, i32::from(record), 1, k];
            dispatch(
                &self.device,
                &self.pre,
                &[
                    Read(&s.qpos),
                    Read(&s.qvel),
                    Read(&ctrl),
                    Read(&d.friction),
                    Read(&d.com),
                    Write(&work),
                    Write(&contacts),
                    Write(tape_data),
                    Read(&unused),
                    Params(p),
                ],
                n,
                32,
            )?;
            dispatch(
                &self.device,
                &self.post,
                &[
                    Read(&s.qpos),
                    Read(&s.qvel),
                    Read(&s.warm),
                    Read(&work),
                    Write(&out.qpos),
                    Write(&out.qvel),
                    Write(&out.warm),
                    Write(&info),
                    Write(tape_data),
                    Write(&unused),
                    Params(p),
                    Write(&contacts),
                ],
                n,
                32,
            )?;
        }
        Ok(out)
    }

    pub fn vjp(
        &self,
        tape: &Tape,
        domain: &Domain,
        dq: &Tensor,
        dv: &Tensor,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let n = batch(&tape.data)?;
        let tape = checked(&tape.data, "tape", &[n, SUBSTEPS, RECORD], &self.device)?;
        let d = self.domain(domain, n)?;
        let dq = checked(dq, "qpos cotangent", &[n, 36], &self.device)?;
        let dv = checked(dv, "qvel cotangent", &[n, 35], &self.device)?;
        let (q, v, u) = (
            self.empty((n, 36))?,
            self.empty((n, 35))?,
            self.empty((n, 29))?,
        );
        let info = self.empty(n)?;
        let unused = self.empty(1)?;
        let work = self.empty((n, self.adj_words.max(1)))?;
        dispatch(
            &self.device,
            &self.adjoint,
            &[
                Read(&tape),
                Read(&d.friction),
                Read(&d.com),
                Read(&dq),
                Read(&dv),
                Write(&q),
                Write(&v),
                Write(&u),
                Write(&info),
                Read(&unused),
                Read(&unused),
                Write(&unused),
                Params([int(n)?, 10, 4, 1, 1, 0]),
                Write(&work),
            ],
            n,
            32,
        )?;
        Ok((q, v, u))
    }

    pub fn kinematics(&self, state: &State, domain: &Domain) -> Result<Kinematics> {
        let n = batch(&state.qpos)?;
        let s = self.state(state, n)?;
        let com = checked(&domain.com, "com", &[n, 3], &self.device)?;
        let k = Kinematics {
            qpos: self.empty((n, 36))?,
            xpos: self.empty((n, 31, 3))?,
            xquat: self.empty((n, 31, 4))?,
            cvel: self.empty((n, 31, 6))?,
            subtree_com: self.empty((n, 31, 3))?,
        };
        dispatch(
            &self.device,
            &self.kin,
            &[
                Read(&s.qpos),
                Read(&s.qvel),
                Read(&com),
                Write(&k.qpos),
                Write(&k.xpos),
                Write(&k.xquat),
                Write(&k.cvel),
                Write(&k.subtree_com),
                Params([int(n)?, 0, 0, 0, 0, 0]),
            ],
            n,
            32,
        )?;
        Ok(k)
    }

    pub fn kinematics_vjp(
        &self,
        state: &State,
        domain: &Domain,
        g: &Kinematics,
    ) -> Result<(Tensor, Tensor)> {
        let n = batch(&state.qpos)?;
        let s = self.state(state, n)?;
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
        let (q, v) = (self.empty((n, 36))?, self.empty((n, 35))?);
        let zq = Tensor::zeros((n, 36), DType::F32, &self.device)?;
        let zv = Tensor::zeros((n, 35), DType::F32, &self.device)?;
        dispatch(
            &self.device,
            &self.kin_vjp,
            &[
                Read(&s.qpos),
                Read(&s.qvel),
                Read(&com),
                Read(&qn),
                Read(&xp),
                Read(&xq),
                Read(&cv),
                Read(&sc),
                Read(&zq),
                Read(&zv),
                Write(&q),
                Write(&v),
                Params([int(n)?, 0, 0, 0, 0, 0]),
            ],
            n,
            32,
        )?;
        Ok((q, v))
    }
}

fn int(n: usize) -> Result<i32> {
    i32::try_from(n).map_err(|_| Error::Invalid("too many worlds".into()))
}

fn batch(x: &Tensor) -> Result<usize> {
    let n = x.dim(0)?;
    if n == 0 || int(n).is_err() {
        return Err(Error::Invalid("invalid world count".into()));
    }
    Ok(n)
}

fn dispatch(
    device: &Device,
    pipeline: &ComputePipeline,
    args: &[Arg<'_>],
    groups: usize,
    lanes: usize,
) -> Result<()> {
    let metal = device.as_metal_device()?;
    let guard = metal.command_encoder()?;
    let enc = guard.as_ref();
    enc.set_compute_pipeline_state(pipeline);
    for (i, arg) in args.iter().enumerate() {
        match arg {
            Params(p) => enc.set_bytes(i, p),
            Read(t) | Write(t) => {
                let (storage, layout) = t.storage_and_layout();
                let Storage::Metal(ms) = &*storage else {
                    return Err(Error::Unsupported);
                };
                let off = layout.start_offset() * t.dtype().size_in_bytes();
                if matches!(arg, Write(_)) {
                    enc.set_output_buffer(i, Some(ms.buffer()), off);
                } else {
                    enc.set_input_buffer(i, Some(ms.buffer()), off);
                }
            }
        }
    }
    let size = |width| MTLSize {
        width,
        height: 1,
        depth: 1,
    };
    enc.dispatch_thread_groups(size(groups), size(lanes));
    Ok(())
}
