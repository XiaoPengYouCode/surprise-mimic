use crate::random::Key;
use burn::tensor::{DType, Device, Tensor, TensorData, activation};

use crate::{CRITIC_DIM, GOAL_DIM, HISTORY_DIM, JOINTS};

pub(crate) const LATENT: usize = 32;
pub(crate) const TAIL: usize = 6;
pub(crate) const ENCODER_DIMS: [usize; 6] = [GOAL_DIM - TAIL, 2048, 1024, 512, 256, LATENT];
pub(crate) const DECODER_DIMS: [usize; 6] =
    [LATENT + HISTORY_DIM + TAIL, 2048, 1024, 512, 256, JOINTS];

#[derive(Clone, Copy)]
pub(crate) enum ParameterRole {
    Adam(f64),
    Muon,
}

#[derive(Clone)]
pub(crate) struct Parameter {
    pub(crate) name: String,
    pub(crate) value: Tensor<2>,
    pub(crate) role: ParameterRole,
    pub(crate) is_matrix: bool,
}

#[derive(Clone)]
struct Layer {
    weight: Parameter,
    bias: Parameter,
    norm: Option<(Parameter, Parameter)>,
}

#[derive(Clone)]
pub(crate) struct Mlp(Vec<Layer>);

fn truncated_matrix(
    input: usize,
    output: usize,
    variance: f32,
    key: Key,
    device: &Device,
) -> Tensor<2> {
    let shape = [input, output];
    if variance == 0. {
        return Tensor::zeros(shape, (device, DType::F32));
    }
    let count = u32::try_from(input * output).expect("fixed policy layers fit in u32");
    let scale = (variance / input as f32).sqrt() / 0.8796257;
    let data = (0..count)
        .map(|index| key.truncated_standard_normal(index) * scale)
        .collect();
    Tensor::from_data(TensorData::new(data, shape), (device, DType::F32))
}

impl Mlp {
    fn new(
        name: &str,
        dims: &[usize],
        out_scale: f32,
        actor: bool,
        key: Key,
        device: &Device,
    ) -> Self {
        let layers = dims
            .windows(2)
            .enumerate()
            .map(|(index, pair)| {
                let (input, output) = (pair[0], pair[1]);
                let last = index + 2 == dims.len();
                let muon = actor && index > 0 && !last;
                let weight_role = if muon {
                    ParameterRole::Muon
                } else {
                    ParameterRole::Adam(if index == 0 { 1. } else { 256. / input as f64 })
                };
                let variance = if index == 0 {
                    2.
                } else if last {
                    out_scale * out_scale
                } else {
                    1.
                };
                let param = |slot, value, role| Parameter {
                    name: format!("{name}[{index}][{slot}]"),
                    value,
                    role,
                    is_matrix: slot == 0,
                };
                let index = u32::try_from(index).expect("fixed policy depth fits in u32");
                let bias_role = ParameterRole::Adam(1.);
                Layer {
                    weight: param(
                        0,
                        truncated_matrix(input, output, variance, key.child(index), device),
                        weight_role,
                    ),
                    bias: param(
                        1,
                        Tensor::zeros([1, output], (device, DType::F32)),
                        bias_role,
                    ),
                    norm: (!last).then(|| {
                        (
                            param(
                                2,
                                Tensor::ones([1, output], (device, DType::F32)),
                                bias_role,
                            ),
                            param(
                                3,
                                Tensor::zeros([1, output], (device, DType::F32)),
                                bias_role,
                            ),
                        )
                    }),
                }
            })
            .collect();
        Self(layers)
    }

    pub(crate) fn params(&self) -> impl Iterator<Item = &Parameter> {
        self.0.iter().flat_map(|layer| {
            [&layer.weight, &layer.bias]
                .into_iter()
                .chain(layer.norm.iter().flat_map(|(gain, bias)| [gain, bias]))
        })
    }

    pub(crate) fn params_mut(&mut self) -> impl Iterator<Item = &mut Parameter> {
        self.0.iter_mut().flat_map(|layer| {
            [&mut layer.weight, &mut layer.bias]
                .into_iter()
                .chain(layer.norm.iter_mut().flat_map(|(gain, bias)| [gain, bias]))
        })
    }

    pub(crate) fn trainable(&self, precision: DType) -> Self {
        // The cast matrices are gradient leaves so different chunks can reuse their storage.
        let mut model = self.clone();
        for param in model.params_mut() {
            if param.is_matrix {
                param.value = param.value.clone().cast(precision);
            }
            param.value = param.value.clone().autodiff().require_grad();
        }
        model
    }

    fn apply(&self, input: &Tensor<2>, precision: DType) -> Tensor<2> {
        let mut x = input.clone();
        for layer in &self.0 {
            let h = x
                .cast(precision)
                .matmul(layer.weight.value.clone().cast(precision))
                .cast(DType::F32)
                + layer.bias.value.clone();
            x = if let Some((gain, bias)) = &layer.norm {
                normalized_silu(h, &gain.value, &bias.value)
            } else {
                h
            };
        }
        x
    }
}

fn normalized_silu(h: Tensor<2>, gain: &Tensor<2>, bias: &Tensor<2>) -> Tensor<2> {
    #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
    if crate::cube_activation::supported(&h) {
        return crate::cube_activation::apply(h, gain.clone(), bias.clone());
    }
    reference_activation(h, gain, bias)
}

pub(super) fn reference_activation(h: Tensor<2>, gain: &Tensor<2>, bias: &Tensor<2>) -> Tensor<2> {
    let mean = h.clone().mean_dim(1);
    let var = (h.clone().square().mean_dim(1) - mean.clone().square()).clamp_min(0.);
    activation::silu((h - mean) / (var + 1e-5).sqrt() * gain.clone() + bias.clone())
}

#[derive(Clone)]
pub(crate) struct Actor {
    encoder: Mlp,
    decoder: Mlp,
}

impl Actor {
    pub(crate) fn new(key: Key, device: &Device) -> Self {
        Self {
            encoder: Mlp::new("['enc']", &ENCODER_DIMS, 1., true, key.child(0), device),
            decoder: Mlp::new("['dec']", &DECODER_DIMS, 0., true, key.child(1), device),
        }
    }

    pub(crate) fn params(&self) -> impl Iterator<Item = &Parameter> {
        self.encoder.params().chain(self.decoder.params())
    }

    pub(crate) fn params_mut(&mut self) -> impl Iterator<Item = &mut Parameter> {
        self.encoder.params_mut().chain(self.decoder.params_mut())
    }

    pub(crate) fn trainable(&self, precision: DType) -> Self {
        Self {
            encoder: self.encoder.trainable(precision),
            decoder: self.decoder.trainable(precision),
        }
    }

    pub(crate) fn encode(&self, goal: &Tensor<2>, precision: DType) -> Tensor<2> {
        self.encoder.apply(goal, precision).tanh()
    }

    pub(crate) fn decode(
        &self,
        latent: &Tensor<2>,
        history: &Tensor<2>,
        tail: &Tensor<2>,
        precision: DType,
    ) -> Tensor<2> {
        self.decoder.apply(
            &Tensor::cat(vec![latent.clone(), history.clone(), tail.clone()], 1),
            precision,
        )
    }

    pub(crate) fn apply(
        &self,
        history: &Tensor<2>,
        goal: &Tensor<2>,
        precision: DType,
    ) -> Tensor<2> {
        let latent = self.encode(&goal.clone().slice_dim(1, 0..GOAL_DIM - TAIL), precision);
        self.decode(
            &latent,
            history,
            &goal.clone().slice_dim(1, GOAL_DIM - TAIL..GOAL_DIM),
            precision,
        )
    }
}

#[derive(Clone)]
pub(crate) struct Critic {
    pub(crate) net: Mlp,
    pub(crate) mean: Tensor<1>,
    pub(crate) var: Tensor<1>,
}

impl Critic {
    pub(crate) fn new(key: Key, device: &Device) -> Self {
        Self {
            net: Mlp::new("", &[CRITIC_DIM, 256, 128, 1], 0., false, key, device),
            mean: Tensor::zeros([CRITIC_DIM], (device, DType::F32)),
            var: Tensor::ones([CRITIC_DIM], (device, DType::F32)),
        }
    }

    pub(crate) fn trainable(&self, precision: DType) -> Self {
        Self {
            net: self.net.trainable(precision),
            mean: self.mean.clone(),
            var: self.var.clone(),
        }
    }

    pub(crate) fn value(&self, obs: &Tensor<2>, precision: DType) -> Tensor<1> {
        let x = (obs.clone() - self.mean.clone().unsqueeze_dim(0))
            / (self.var.clone().unsqueeze_dim(0) + 1e-5).sqrt();
        self.net
            .apply(&x.clamp(-10., 10.), precision)
            .squeeze_dim(1)
    }
}

#[cfg(test)]
impl Actor {
    pub(crate) fn small_for_test(key: Key, device: &Device) -> Self {
        Self {
            encoder: Mlp::new(
                "['enc']",
                &[GOAL_DIM - TAIL, 8, 8, LATENT],
                1.,
                true,
                key.child(0),
                device,
            ),
            decoder: Mlp::new(
                "['dec']",
                &[LATENT + HISTORY_DIM + TAIL, 8, 8, JOINTS],
                0.,
                true,
                key.child(1),
                device,
            ),
        }
    }
}
