use crate::random::Key;
use candle_core::{DType, Device, Result, Tensor, Var};

use crate::{CRITIC_DIM, GOAL_DIM, HISTORY_DIM, JOINTS};

pub(crate) const LATENT: usize = 32;
const TAIL: usize = 6;
pub(crate) const ENCODER_DIMS: [usize; 6] = [GOAL_DIM - TAIL, 2048, 1024, 512, 256, LATENT];
pub(crate) const DECODER_DIMS: [usize; 6] =
    [LATENT + HISTORY_DIM + TAIL, 2048, 1024, 512, 256, JOINTS];

#[derive(Clone, Copy)]
pub(crate) enum ParameterRole {
    Adam(f64),
    Muon,
}

pub(crate) struct Parameter {
    pub(crate) name: String,
    pub(crate) value: Var,
    pub(crate) role: ParameterRole,
}

struct Layer {
    weight: Parameter,
    bias: Parameter,
    norm: Option<(Parameter, Parameter)>,
}

pub(crate) struct Mlp(Vec<Layer>);

#[derive(Clone, Copy)]
pub(crate) enum Forward<'a> {
    Optimize(&'a [Tensor]),
    Rollout,
    Evaluate,
}

fn truncated_matrix(n: usize, m: usize, variance: f64, key: Key, device: &Device) -> Result<Var> {
    if variance == 0. {
        return Var::zeros((n, m), DType::F32, device);
    }
    let scale = (variance as f32 / n as f32).sqrt() / 0.8796256610342398f64 as f32;
    let count = u32::try_from(n * m).map_err(candle_core::Error::wrap)?;
    let data = (0..count)
        .map(|i| key.truncated_standard_normal(i) * scale)
        .collect();
    Var::from_vec(data, (n, m), device)
}

impl Mlp {
    fn new(
        name: &str,
        dims: &[usize],
        out_scale: f64,
        actor: bool,
        key: Key,
        d: &Device,
    ) -> Result<Self> {
        let mut layers = Vec::new();
        for (i, pair) in dims.windows(2).enumerate() {
            let (input, output) = (pair[0], pair[1]);
            let last = i + 2 == dims.len();
            let muon = actor && i > 0 && !last;
            let mult = if i == 0 || muon {
                1.
            } else {
                256. / input as f64
            };
            let variance = if i == 0 {
                2.
            } else if last {
                out_scale * out_scale
            } else {
                1.
            };
            let param = |j, value, role| Parameter {
                name: format!("{name}[{i}][{j}]"),
                value,
                role,
            };
            let a = ParameterRole::Adam(1.);
            layers.push(Layer {
                weight: param(
                    0,
                    truncated_matrix(input, output, variance, key.child(i as u32), d)?,
                    if muon {
                        ParameterRole::Muon
                    } else {
                        ParameterRole::Adam(mult)
                    },
                ),
                bias: param(1, Var::zeros(output, DType::F32, d)?, a),
                norm: if last {
                    None
                } else {
                    Some((
                        param(2, Var::ones(output, DType::F32, d)?, a),
                        param(3, Var::zeros(output, DType::F32, d)?, a),
                    ))
                },
            });
        }
        Ok(Self(layers))
    }
    pub(crate) fn params(&self) -> impl Iterator<Item = &Parameter> {
        self.0.iter().flat_map(|l| {
            [&l.weight, &l.bias]
                .into_iter()
                .chain(l.norm.iter().flat_map(|(g, b)| [g, b]))
        })
    }
    fn copy(&self) -> Result<Self> {
        let copy = |p: &Parameter| -> Result<Parameter> {
            Ok(Parameter {
                name: p.name.clone(),
                role: p.role,
                value: Var::from_tensor(&p.value.detach())?,
            })
        };
        self.0
            .iter()
            .map(|l| {
                Ok(Layer {
                    weight: copy(&l.weight)?,
                    bias: copy(&l.bias)?,
                    norm: l
                        .norm
                        .as_ref()
                        .map(|(gain, bias)| Ok::<_, candle_core::Error>((copy(gain)?, copy(bias)?)))
                        .transpose()?,
                })
            })
            .collect::<Result<Vec<_>>>()
            .map(Self)
    }
    pub(crate) fn training_weights(&self) -> Result<Vec<Tensor>> {
        self.0
            .iter()
            .map(|l| l.weight.value.to_dtype(DType::BF16))
            .collect()
    }
    fn apply(&self, input: &Tensor, pass: Forward<'_>) -> Result<Tensor> {
        let mut x = input.clone();
        let w = |p: &Parameter| {
            if matches!(pass, Forward::Optimize(_)) {
                p.value.as_tensor().clone()
            } else {
                p.value.as_detached_tensor()
            }
        };
        for (index, layer) in self.0.iter().enumerate() {
            let dtype = match pass {
                Forward::Evaluate => DType::F32,
                Forward::Optimize(_) | Forward::Rollout => DType::BF16,
            };
            let x_input = x.to_dtype(dtype)?.contiguous()?;
            let weight = match pass {
                Forward::Optimize(weights) => weights[index].clone(),
                _ => w(&layer.weight).to_dtype(dtype)?,
            };
            let h = crate::matmul::matmul(&x_input, &weight)?
                .to_dtype(DType::F32)?
                .broadcast_add(&w(&layer.bias))?;
            x = if let Some((gain, bias)) = &layer.norm {
                activation(&h, &w(gain), &w(bias))?
            } else {
                h
            };
        }
        Ok(x)
    }
}

fn activation(h: &Tensor, gain: &Tensor, bias: &Tensor) -> Result<Tensor> {
    #[cfg(all(target_os = "macos", feature = "fused-activation"))]
    if h.device().is_metal() && h.dim(1)? <= 2048 && h.dim(0)? > 0 {
        return crate::activation::apply(h, gain, bias);
    }
    reference_activation(h, gain, bias)
}

pub(crate) fn reference_activation(h: &Tensor, gain: &Tensor, bias: &Tensor) -> Result<Tensor> {
    let mean = h.mean_keepdim(1)?;
    let var = (h.sqr()?.mean_keepdim(1)? - mean.sqr()?)?.maximum(0f32)?;
    let h = h
        .broadcast_sub(&mean)?
        .broadcast_div(&(var + 1e-5)?.sqrt()?)?
        .broadcast_mul(gain)?
        .broadcast_add(bias)?;
    h.silu()
}

pub(crate) struct Actor {
    encoder: Mlp,
    decoder: Mlp,
}

impl Actor {
    pub(crate) fn new(key: Key, d: &Device) -> Result<Self> {
        Ok(Self {
            encoder: Mlp::new("['enc']", &ENCODER_DIMS, 1., true, key.child(0), d)?,
            decoder: Mlp::new("['dec']", &DECODER_DIMS, 0., true, key.child(1), d)?,
        })
    }
    pub(crate) fn copy(&self) -> Result<Self> {
        Ok(Self {
            encoder: self.encoder.copy()?,
            decoder: self.decoder.copy()?,
        })
    }
    pub(crate) fn params(&self) -> impl Iterator<Item = &Parameter> {
        self.encoder.params().chain(self.decoder.params())
    }
    pub(crate) fn training_weights(&self) -> Result<Vec<Tensor>> {
        let mut weights = self.encoder.training_weights()?;
        weights.extend(self.decoder.training_weights()?);
        Ok(weights)
    }
    pub(crate) fn encode(&self, static_goal: &Tensor, pass: Forward<'_>) -> Result<Tensor> {
        self.encoder.apply(static_goal, pass)?.tanh()
    }
    pub(crate) fn decode(
        &self,
        z: &Tensor,
        h: &Tensor,
        tail: &Tensor,
        pass: Forward<'_>,
    ) -> Result<Tensor> {
        self.decoder.apply(&Tensor::cat(&[z, h, tail], 1)?, pass)
    }
    pub(crate) fn apply(&self, h: &Tensor, goal: &Tensor, pass: Forward<'_>) -> Result<Tensor> {
        let (n, hist_dim) = h.dims2()?;
        if hist_dim != HISTORY_DIM || goal.dims() != [n, GOAL_DIM] {
            candle_core::bail!("expected history [B,{HISTORY_DIM}] and goal [B,{GOAL_DIM}]")
        }
        let (encoder, decoder) = match pass {
            Forward::Optimize(weights) => {
                let (enc, dec) = weights.split_at(self.encoder.0.len());
                (Forward::Optimize(enc), Forward::Optimize(dec))
            }
            _ => (pass, pass),
        };
        let z = self.encode(&goal.narrow(1, 0, GOAL_DIM - TAIL)?, encoder)?;
        self.decode(&z, h, &goal.narrow(1, GOAL_DIM - TAIL, TAIL)?, decoder)
    }
}

pub(crate) struct Critic {
    pub(crate) net: Mlp,
    pub(crate) mean: Tensor,
    pub(crate) var: Tensor,
}

impl Critic {
    pub(crate) fn new(key: Key, d: &Device) -> Result<Self> {
        Ok(Self {
            net: Mlp::new("", &[CRITIC_DIM, 256, 128, 1], 0., false, key, d)?,
            mean: Tensor::zeros(CRITIC_DIM, DType::F32, d)?,
            var: Tensor::ones(CRITIC_DIM, DType::F32, d)?,
        })
    }
    fn normalize(&self, obs: &Tensor) -> Result<Tensor> {
        obs.broadcast_sub(&self.mean)?
            .broadcast_div(&(&self.var + 1e-5)?.sqrt()?)?
            .clamp(-10f32, 10f32)
    }
    pub(crate) fn training_inputs(&self, obs: &Tensor, chunk_rows: usize) -> Result<Tensor> {
        let rows = obs.dim(0)?;
        let inputs = Tensor::zeros(obs.shape(), DType::BF16, obs.device())?;
        for offset in (0..rows).step_by(chunk_rows) {
            crate::scoped(|| {
                let x = obs.narrow(0, offset, chunk_rows.min(rows - offset))?;
                inputs.slice_set(&self.normalize(&x)?.to_dtype(DType::BF16)?, 0, offset)
            })?;
        }
        Ok(inputs)
    }
    pub(crate) fn value(&self, obs: &Tensor, pass: Forward<'_>) -> Result<Tensor> {
        self.predict(&self.normalize(obs)?, pass)
    }
    pub(crate) fn predict(&self, inputs: &Tensor, pass: Forward<'_>) -> Result<Tensor> {
        self.net.apply(inputs, pass)?.squeeze(1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cached_critic_inputs_preserve_shuffled_values_and_weight_gradients() -> Result<()> {
        let d = &Device::Cpu;
        let mut critic = Critic::new(Key::seed(5), d)?;
        critic.mean = Tensor::arange(0f32, CRITIC_DIM as f32, d)?.affine(0.002, -0.5)?;
        critic.var = Tensor::arange(0f32, CRITIC_DIM as f32, d)?.affine(0.003, 0.01)?;
        let head = &critic.net.0.last().unwrap().weight.value;
        head.set(
            &Tensor::arange(0f32, 128., d)?
                .affine(0.005, -0.3)?
                .reshape((128, 1))?,
        )?;
        let raw = Tensor::arange(0f32, (9 * CRITIC_DIM) as f32, d)?
            .affine(0.103, 0.)?
            .sin()?
            .affine(15., 0.)?
            .reshape((9, CRITIC_DIM))?;
        let ids = Tensor::new(&[8u32, 2, 8, 0, 5], d)?;
        let inputs = critic.training_inputs(&raw, 4)?;
        let w = critic.net.training_weights()?;
        let forward = Forward::Optimize(&w);
        let a = critic.value(&raw.index_select(&ids, 0)?, forward)?;
        let b = critic.predict(&inputs.index_select(&ids, 0)?, forward)?;
        assert_eq!(a.to_vec1::<f32>()?, b.to_vec1::<f32>()?);
        let ga = a.sqr()?.sum_all()?.backward()?;
        let gb = b.sqr()?.sum_all()?.backward()?;
        for p in critic.net.params() {
            assert_eq!(
                ga.get(&p.value).unwrap().flatten_all()?.to_vec1::<f32>()?,
                gb.get(&p.value).unwrap().flatten_all()?.to_vec1::<f32>()?,
                "gradient for {} differs",
                p.name
            );
        }
        Ok(())
    }

    #[test]
    fn official_evaluation_retains_bits_rounded_in_probes() -> Result<()> {
        let d = Device::Cpu;
        let net = Mlp::new("", &[1, 1], 0., false, Key::seed(0), &d)?;
        net.0[0]
            .weight
            .value
            .set(&Tensor::ones((1, 1), DType::F32, &d)?)?;
        let input = Tensor::new(&[[1.001_f32]], &d)?;
        let eval = net
            .apply(&input, Forward::Evaluate)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let probe = net
            .apply(&input, Forward::Rollout)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        assert_eq!(eval, [1.001]);
        assert_eq!(probe, [1.0]);
        Ok(())
    }

    #[test]
    fn minibatch_weight_cache_preserves_chunk_gradients_and_two_updates() -> Result<()> {
        use crate::optim::{Accumulator, Optimizer};

        let d = &Device::Cpu;
        let key = Key::seed(11);
        let fresh = Actor {
            encoder: Mlp::new(
                "enc",
                &[GOAL_DIM - TAIL, 8, 8, LATENT],
                1.,
                true,
                key.child(0),
                d,
            )?,
            decoder: Mlp::new(
                "dec",
                &[LATENT + HISTORY_DIM + TAIL, 8, 8, JOINTS],
                1.,
                true,
                key.child(1),
                d,
            )?,
        };
        let cached = fresh.copy()?;
        let a: Vec<_> = fresh.params().collect();
        let b: Vec<_> = cached.params().collect();
        let mut opt_a = Optimizer::new(&a, true)?;
        let mut opt_b = Optimizer::new(&b, true)?;
        opt_a.count = 8;
        opt_b.count = 8;
        let data = |width, phase| -> Result<Tensor> {
            Tensor::arange(0., (6 * width) as f32, d)?
                .affine(0.07, phase)?
                .sin()?
                .reshape((6, width))
        };
        let history = data(HISTORY_DIM, 0.3)?;
        let goal = data(GOAL_DIM, 1.1)?;
        let target = data(JOINTS, 0.6)?;
        for update in 0..2 {
            let before = b[0].value.as_detached_tensor().copy()?;
            let matrices = cached.training_weights()?;
            let mut sum_a = Accumulator::new();
            let mut sum_b = Accumulator::new();
            for chunk in 0..3 {
                let offset = 2 * ((chunk + update) % 3);
                let loss = |model: &Actor, weights: &[Tensor]| -> Result<Tensor> {
                    let out = model.apply(
                        &history.narrow(0, offset, 2)?,
                        &goal.narrow(0, offset, 2)?,
                        Forward::Optimize(weights),
                    )?;
                    (out - target.narrow(0, offset, 2)?)?
                        .sqr()?
                        .mean_all()?
                        .affine(1. / 3., 0.)
                };
                let loss_a = loss(&fresh, &fresh.training_weights()?)?;
                let loss_b = loss(&cached, &matrices)?;
                let (ga, gb) = (loss_a.backward()?, loss_b.backward()?);
                for (pa, pb) in a.iter().zip(&b) {
                    let diff = (ga.get(&pa.value).unwrap() - gb.get(&pb.value).unwrap())?
                        .abs()?
                        .max_all()?
                        .to_scalar::<f32>()?;
                    assert_eq!(diff, 0., "update {update} chunk {chunk} {}", pa.name);
                }
                sum_a.add(&loss_a, &a)?;
                sum_b.add(&loss_b, &b)?;
            }
            opt_a.step(&a, sum_a)?;
            opt_b.step(&b, sum_b)?;
            assert!(
                (&before - b[0].value.as_tensor())?
                    .abs()?
                    .max_all()?
                    .to_scalar::<f32>()?
                    > 0.
            );
            for (pa, pb) in a.iter().zip(&b) {
                let diff = (pa.value.as_tensor() - pb.value.as_tensor())?
                    .abs()?
                    .max_all()?
                    .to_scalar::<f32>()?;
                assert_eq!(diff, 0., "update {update} {}", pa.name);
            }
        }
        Ok(())
    }
}
