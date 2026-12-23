use crate::{
    PolicyArch, PolicySpec, Result,
    random::{Key, Keys},
};
use burn::tensor::{DType, Device, Tensor, activation, module::conv2d, ops::ConvOptions};
use std::sync::OnceLock;

pub(crate) const LATENT: usize = 32;
pub(crate) const TAIL: usize = 6;
/// Default feed-forward / recurrent actor MLP hidden layer widths.
pub const DEFAULT_FF_ACTOR_HIDDEN: [usize; 3] = [512, 256, 128];
/// Default critic MLP hidden layer widths (`0` terminates unused slots).
pub const DEFAULT_CRITIC_HIDDEN: [usize; 3] = [256, 128, 0];

/// Hidden widths shared by the reference encoder and action decoder.
pub const ACTOR_HIDDEN: [usize; 4] = [2048, 1024, 512, 256];
pub(crate) const FRAMES: usize = if cfg!(feature = "linear-frames") {
    4
} else {
    10
};

const fn actor_dims(input: usize, output: usize) -> [usize; 6] {
    let [a, b, c, d] = ACTOR_HIDDEN;
    [input, a, b, c, d, output]
}
pub(crate) const fn encoder_dims(spec: PolicySpec) -> [usize; 6] {
    actor_dims(spec.static_goal_dim(), LATENT)
}
pub(crate) const fn decoder_dims(spec: PolicySpec) -> [usize; 6] {
    actor_dims(LATENT + FRAMES * spec.hist_channels() + TAIL, spec.joints)
}

const KNOTS: [usize; 4] = [0, 3, 6, 9];

pub(crate) fn policy_frames(input: &Tensor<2>, channels: usize) -> Tensor<2> {
    if cfg!(feature = "linear-frames") {
        Tensor::cat(
            KNOTS
                .iter()
                .map(|&t| input.clone().narrow(1, t * channels, channels))
                .collect(),
            1,
        )
    } else {
        input.clone()
    }
}

pub(crate) fn expand_policy_frame_grad(
    compact_grad: &Tensor<2>,
    channels: usize,
    zeros_gap: &Tensor<2>,
) -> Tensor<2> {
    if cfg!(feature = "linear-frames") {
        Tensor::cat(
            vec![
                compact_grad.clone().narrow(1, 0, channels),
                zeros_gap.clone(),
                compact_grad.clone().narrow(1, channels, channels),
                zeros_gap.clone(),
                compact_grad.clone().narrow(1, 2 * channels, channels),
                zeros_gap.clone(),
                compact_grad.clone().narrow(1, 3 * channels, channels),
            ],
            1,
        )
    } else {
        compact_grad.clone()
    }
}

/// For the ten-frame interpolant P x, (P x) W = x (Pᵀ W). Fold the initial
/// weights once; all later forwards, input gradients and updates use four knots.
#[cfg(feature = "linear-frames")]
fn fold_interpolation(w: &Tensor<2>, prefix: usize, channels: usize, suffix: usize) -> Tensor<2> {
    let mut parts = Vec::new();
    if prefix > 0 {
        parts.push(w.clone().narrow(0, 0, prefix));
    }
    let frame = |t| w.clone().narrow(0, prefix + t * channels, channels);
    for t in KNOTS {
        let mut knot = frame(t);
        for other in t.saturating_sub(2)..=(t + 2).min(9) {
            if other != t {
                let coefficient = if t.abs_diff(other) == 1 {
                    2. / 3.
                } else {
                    1. / 3.
                };
                knot = knot + frame(other) * coefficient;
            }
        }
        parts.push(knot);
    }
    if suffix > 0 {
        parts.push(w.clone().narrow(0, prefix + 10 * channels, suffix));
    }
    Tensor::cat(parts, 0)
}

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
    weight_bf16: OnceLock<Tensor<2>>,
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
) -> Result<Tensor<2>> {
    let shape = [input, output];
    if variance == 0. {
        return Ok(Tensor::zeros(shape, (device, DType::F32)));
    }
    let scale = (variance / input as f32).sqrt() / 0.8796257;
    let weights = Keys::root(key, device)
        .truncated_normal(input * output)
        .map_err(|source| crate::Error::Initialization {
            input,
            output,
            source,
        })?;
    Ok(weights.reshape(shape) * f64::from(scale))
}

fn cast_if_needed(tensor: Tensor<2>, precision: DType) -> Tensor<2> {
    if tensor.dtype() == precision {
        tensor
    } else {
        tensor.cast(precision)
    }
}

impl Layer {
    fn weight_for(&self, precision: DType) -> Tensor<2> {
        if self.weight.value.dtype() == precision {
            self.weight.value.clone()
        } else if precision == DType::BF16 && !self.weight.value.is_autodiff() {
            self.weight_bf16
                .get_or_init(|| self.weight.value.clone().cast(DType::BF16))
                .clone()
        } else {
            self.weight.value.clone().cast(precision)
        }
    }
}

impl Mlp {
    fn new(
        name: &str,
        dims: &[usize],
        out_scale: f32,
        actor: bool,
        key: Key,
        device: &Device,
    ) -> Result<Self> {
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
                Ok(Layer {
                    weight: param(
                        0,
                        truncated_matrix(input, output, variance, key.child(index), device)?,
                        weight_role,
                    ),
                    weight_bf16: OnceLock::new(),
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
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self(layers))
    }

    pub(crate) fn params(&self) -> impl Iterator<Item = &Parameter> {
        self.0.iter().flat_map(|layer| {
            [&layer.weight, &layer.bias]
                .into_iter()
                .chain(layer.norm.iter().flat_map(|(gain, bias)| [gain, bias]))
        })
    }

    pub(crate) fn params_mut(&mut self) -> impl Iterator<Item = &mut Parameter> {
        for layer in &mut self.0 {
            layer.weight_bf16 = OnceLock::new();
        }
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
            let prod = cast_if_needed(x, precision).matmul(layer.weight_for(precision));
            x = if let Some((gain, bias)) = &layer.norm {
                normalized_silu_fused(prod, &layer.bias.value, &gain.value, &bias.value, precision)
            } else {
                cast_if_needed(prod, DType::F32) + layer.bias.value.clone()
            };
        }
        x
    }

    fn apply_saving_prods(
        &self,
        input: &Tensor<2>,
        precision: DType,
    ) -> (Tensor<2>, Vec<(Tensor<2>, Option<Tensor<2>>)>) {
        let mut x = input.clone();
        let mut prods = Vec::with_capacity(self.0.len().saturating_sub(1));
        for layer in &self.0 {
            let prod = cast_if_needed(x, precision).matmul(layer.weight_for(precision));
            x = if let Some((gain, bias)) = &layer.norm {
                let prod_saved = prod.clone().without_autodiff();
                let (out, stats) = normalized_silu_fused_saving_stats(
                    prod,
                    &layer.bias.value,
                    &gain.value,
                    &bias.value,
                    precision,
                );
                prods.push((prod_saved, stats));
                out
            } else {
                cast_if_needed(prod, DType::F32) + layer.bias.value.clone()
            };
        }
        (x, prods)
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
    fn input_vjp_from_prods(
        &self,
        prods: &[(Tensor<2>, Option<Tensor<2>>)],
        cotangent: &Tensor<2>,
        precision: DType,
    ) -> Option<Tensor<2>> {
        let mut g = cast_if_needed(cotangent.clone().without_autodiff(), precision);
        let mut prod_idx = prods.len();
        for layer in self.0.iter().rev() {
            if layer.weight.value.is_autodiff() {
                return None;
            }
            if let Some((gain, bias)) = &layer.norm {
                prod_idx = prod_idx.checked_sub(1)?;
                let (prod, stats) = &prods[prod_idx];
                if prod.dims() != g.dims()
                    || !crate::cube_activation::supported_fused(
                        prod,
                        &layer.bias.value,
                        &gain.value,
                        &bias.value,
                        g.dtype(),
                    )
                {
                    return None;
                }
                g = crate::cube_activation::input_vjp_fused(
                    prod,
                    &layer.bias.value,
                    &gain.value,
                    &bias.value,
                    &g,
                    stats.as_ref(),
                );
            }
            g = cast_if_needed(g, precision).matmul(layer.weight_for(precision).transpose());
        }
        if prod_idx != 0 {
            return None;
        }
        Some(cast_if_needed(g, DType::F32))
    }

    #[cfg(not(all(target_os = "macos", target_arch = "aarch64", feature = "metal")))]
    fn input_vjp_from_prods(
        &self,
        _prods: &[(Tensor<2>, Option<Tensor<2>>)],
        _cotangent: &Tensor<2>,
        _precision: DType,
    ) -> Option<Tensor<2>> {
        None
    }
}

fn normalized_silu_fused_saving_stats(
    prod: Tensor<2>,
    lin_bias: &Tensor<2>,
    gain: &Tensor<2>,
    norm_bias: &Tensor<2>,
    out_dtype: DType,
) -> (Tensor<2>, Option<Tensor<2>>) {
    #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
    if !prod.is_autodiff()
        && !lin_bias.is_autodiff()
        && !gain.is_autodiff()
        && !norm_bias.is_autodiff()
        && crate::cube_activation::supported_fused(&prod, lin_bias, gain, norm_bias, out_dtype)
    {
        let (out, stats) = crate::cube_activation::apply_fused_saving_stats(
            prod,
            lin_bias.clone(),
            gain.clone(),
            norm_bias.clone(),
            out_dtype,
        );
        return (out, Some(stats));
    }
    (
        normalized_silu_fused(prod, lin_bias, gain, norm_bias, out_dtype),
        None,
    )
}

fn normalized_silu_fused(
    prod: Tensor<2>,
    lin_bias: &Tensor<2>,
    gain: &Tensor<2>,
    norm_bias: &Tensor<2>,
    #[allow(unused_variables)] out_dtype: DType,
) -> Tensor<2> {
    #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
    if crate::cube_activation::supported_fused(&prod, lin_bias, gain, norm_bias, out_dtype) {
        return crate::cube_activation::apply_fused(
            prod,
            lin_bias.clone(),
            gain.clone(),
            norm_bias.clone(),
            out_dtype,
        );
    }
    let h = cast_if_needed(prod, DType::F32) + lin_bias.clone();
    reference_activation(h, gain, norm_bias)
}

pub(super) fn reference_activation(h: Tensor<2>, gain: &Tensor<2>, bias: &Tensor<2>) -> Tensor<2> {
    let mean = h.clone().mean_dim(1);
    let var = (h.clone().square().mean_dim(1) - mean.clone().square()).clamp_min(0.);
    activation::silu((h - mean) / (var + 1e-5).sqrt() * gain.clone() + bias.clone())
}

#[derive(Clone)]
pub(crate) struct GruCell {
    w_ih: Parameter,
    w_hh: Parameter,
    b_ih: Parameter,
    b_hh: Parameter,
    hidden_dim: usize,
}

impl GruCell {
    fn new(input_dim: usize, hidden_dim: usize, key: Key, device: &Device) -> Result<Self> {
        let gates = 3 * hidden_dim;
        Ok(Self {
            w_ih: Parameter {
                name: "['gru'][0]".into(),
                value: truncated_matrix(input_dim, gates, 1.0, key.child(0), device)?,
                role: ParameterRole::Adam(1.0),
                is_matrix: true,
            },
            w_hh: Parameter {
                name: "['gru'][1]".into(),
                value: truncated_matrix(hidden_dim, gates, 1.0, key.child(1), device)?,
                role: ParameterRole::Adam(256.0 / hidden_dim as f64),
                is_matrix: true,
            },
            b_ih: Parameter {
                name: "['gru'][2]".into(),
                value: Tensor::zeros([1, gates], (device, DType::F32)),
                role: ParameterRole::Adam(1.0),
                is_matrix: false,
            },
            b_hh: Parameter {
                name: "['gru'][3]".into(),
                value: Tensor::zeros([1, gates], (device, DType::F32)),
                role: ParameterRole::Adam(1.0),
                is_matrix: false,
            },
            hidden_dim,
        })
    }

    pub(crate) fn params(&self) -> impl Iterator<Item = &Parameter> {
        [&self.w_ih, &self.w_hh, &self.b_ih, &self.b_hh].into_iter()
    }

    pub(crate) fn params_mut(&mut self) -> impl Iterator<Item = &mut Parameter> {
        [
            &mut self.w_ih,
            &mut self.w_hh,
            &mut self.b_ih,
            &mut self.b_hh,
        ]
        .into_iter()
    }

    pub(crate) fn trainable(&self, precision: DType) -> Self {
        let mut cell = self.clone();
        for param in cell.params_mut() {
            if param.is_matrix {
                param.value = param.value.clone().cast(precision);
            }
            param.value = param.value.clone().autodiff().require_grad();
        }
        cell
    }

    fn step(&self, x: &Tensor<2>, h: &Tensor<2>, precision: DType) -> Tensor<2> {
        let h_dim = self.hidden_dim;
        let gi = cast_if_needed(
            cast_if_needed(x.clone(), precision)
                .matmul(cast_if_needed(self.w_ih.value.clone(), precision)),
            DType::F32,
        ) + self.b_ih.value.clone();
        let gh = cast_if_needed(
            cast_if_needed(h.clone(), precision)
                .matmul(cast_if_needed(self.w_hh.value.clone(), precision)),
            DType::F32,
        ) + self.b_hh.value.clone();
        let i_r = gi.clone().slice_dim(1, 0..h_dim);
        let i_z = gi.clone().slice_dim(1, h_dim..2 * h_dim);
        let i_n = gi.slice_dim(1, 2 * h_dim..3 * h_dim);
        let h_r = gh.clone().slice_dim(1, 0..h_dim);
        let h_z = gh.clone().slice_dim(1, h_dim..2 * h_dim);
        let h_n = gh.slice_dim(1, 2 * h_dim..3 * h_dim);
        let r = activation::sigmoid(i_r + h_r);
        let z = activation::sigmoid(i_z + h_z);
        let n = (i_n + r * h_n).tanh();
        (z.clone().neg() + 1.0) * n + z * h.clone()
    }
}

#[derive(Clone)]
pub(crate) struct DepthCnnEncoder {
    height: usize,
    width: usize,
    flat_dim: usize,
    conv0_w: Parameter,
    conv0_b: Parameter,
    conv1_w: Parameter,
    conv1_b: Parameter,
    conv2_w: Parameter,
    conv2_b: Parameter,
    fc_w: Parameter,
    fc_b: Parameter,
    ln_w: Parameter,
    ln_b: Parameter,
}

impl DepthCnnEncoder {
    fn new(
        height: usize,
        width: usize,
        latent_dim: usize,
        key: Key,
        device: &Device,
    ) -> Result<Self> {
        let h3 = height.div_ceil(2).div_ceil(2).div_ceil(2);
        let w3 = width.div_ceil(2).div_ceil(2).div_ceil(2);
        let flat_dim = 32 * h3 * w3;
        let conv_param = |name: &str, in_c: usize, out_c: usize, child: u32| -> Result<Parameter> {
            Ok(Parameter {
                name: name.into(),
                value: truncated_matrix(in_c * 9, out_c, 2.0, key.child(child), device)?
                    .transpose(),
                role: ParameterRole::Adam(1.0),
                is_matrix: false,
            })
        };
        let bias_param = |name: &str, width: usize| Parameter {
            name: name.into(),
            value: Tensor::zeros([1, width], (device, DType::F32)),
            role: ParameterRole::Adam(1.0),
            is_matrix: false,
        };
        Ok(Self {
            height,
            width,
            flat_dim,
            conv0_w: conv_param("['depth_cnn'][0][0]", 1, 16, 0)?,
            conv0_b: bias_param("['depth_cnn'][0][1]", 16),
            conv1_w: conv_param("['depth_cnn'][1][0]", 16, 32, 1)?,
            conv1_b: bias_param("['depth_cnn'][1][1]", 32),
            conv2_w: conv_param("['depth_cnn'][2][0]", 32, 32, 2)?,
            conv2_b: bias_param("['depth_cnn'][2][1]", 32),
            fc_w: Parameter {
                name: "['depth_cnn'][fc][0]".into(),
                value: truncated_matrix(flat_dim, latent_dim, 2.0, key.child(3), device)?,
                role: ParameterRole::Adam(1.0),
                is_matrix: false,
            },
            fc_b: bias_param("['depth_cnn'][fc][1]", latent_dim),
            ln_w: Parameter {
                name: "['depth_cnn'][fc][2]".into(),
                value: Tensor::ones([1, latent_dim], (device, DType::F32)),
                role: ParameterRole::Adam(1.0),
                is_matrix: false,
            },
            ln_b: bias_param("['depth_cnn'][fc][3]", latent_dim),
        })
    }

    pub(crate) fn params(&self) -> impl Iterator<Item = &Parameter> {
        [
            &self.conv0_w,
            &self.conv0_b,
            &self.conv1_w,
            &self.conv1_b,
            &self.conv2_w,
            &self.conv2_b,
            &self.fc_w,
            &self.fc_b,
            &self.ln_w,
            &self.ln_b,
        ]
        .into_iter()
    }

    pub(crate) fn params_mut(&mut self) -> impl Iterator<Item = &mut Parameter> {
        [
            &mut self.conv0_w,
            &mut self.conv0_b,
            &mut self.conv1_w,
            &mut self.conv1_b,
            &mut self.conv2_w,
            &mut self.conv2_b,
            &mut self.fc_w,
            &mut self.fc_b,
            &mut self.ln_w,
            &mut self.ln_b,
        ]
        .into_iter()
    }

    pub(crate) fn trainable(&self) -> Self {
        let mut cnn = self.clone();
        for param in cnn.params_mut() {
            param.value = param.value.clone().autodiff().require_grad();
        }
        cnn
    }

    fn forward(&self, depth_flat: &Tensor<2>) -> Tensor<2> {
        let [batch, _] = depth_flat.dims();
        let mut x = cast_if_needed(depth_flat.clone(), DType::F32).reshape([
            batch,
            1,
            self.height,
            self.width,
        ]);
        if self.conv0_w.value.is_autodiff() && !x.is_autodiff() {
            x = x.autodiff();
        }
        let opts = ConvOptions::new([2, 2], [1, 1], [1, 1], 1);
        for (in_c, out_c, weight, bias) in [
            (1, 16, &self.conv0_w, &self.conv0_b),
            (16, 32, &self.conv1_w, &self.conv1_b),
            (32, 32, &self.conv2_w, &self.conv2_b),
        ] {
            let w = weight.value.clone().reshape([out_c, in_c, 3, 3]);
            let b = bias.value.clone().reshape([out_c]);
            x = activation::silu(conv2d(x, w, Some(b), opts.clone()));
        }
        let prod = x
            .reshape([batch, self.flat_dim])
            .matmul(self.fc_w.value.clone());
        normalized_silu_fused(
            prod,
            &self.fc_b.value,
            &self.ln_w.value,
            &self.ln_b.value,
            DType::F32,
        )
    }
}

#[derive(Clone)]
enum ActorCore {
    DualStream {
        encoder: Mlp,
        decoder: Mlp,
    },
    FeedForward {
        net: Mlp,
    },
    Recurrent {
        depth_cnn: Option<Box<DepthCnnEncoder>>,
        gru: Box<GruCell>,
        head: Mlp,
    },
}

#[derive(Clone)]
pub(crate) struct Actor {
    pub(crate) spec: PolicySpec,
    core: ActorCore,
    pub(crate) obs_mean: Option<Tensor<1>>,
    pub(crate) obs_var: Option<Tensor<1>>,
}

impl Actor {
    pub(crate) fn with_spec(spec: PolicySpec, key: Key, device: &Device) -> Result<Self> {
        spec.validate()?;
        let core = match spec.arch() {
            PolicyArch::MimicDualStream => {
                let enc_dims = encoder_dims(spec);
                let mut dec_dims = decoder_dims(spec);
                dec_dims[0] = LATENT + spec.history_dim + TAIL;
                let encoder = Mlp::new("['enc']", &enc_dims, 1., true, key.child(0), device)?;
                let mut decoder = Mlp::new("['dec']", &dec_dims, 0., true, key.child(1), device)?;
                #[cfg(feature = "linear-frames")]
                {
                    let w = &mut decoder.0[0].weight.value;
                    *w = fold_interpolation(w, LATENT, spec.hist_channels(), TAIL);
                }
                ActorCore::DualStream { encoder, decoder }
            }
            PolicyArch::FeedForward => {
                let dims = spec.actor_mlp_dims(spec.history_dim);
                let net = Mlp::new("['net']", &dims, 0., true, key.child(0), device)?;
                ActorCore::FeedForward { net }
            }
            PolicyArch::Recurrent => {
                let (gru_in_dim, depth_cnn) = if spec.has_depth_cnn() {
                    let cnn = DepthCnnEncoder::new(
                        spec.depth_shape[0],
                        spec.depth_shape[1],
                        spec.depth_latent_dim,
                        key.child(2),
                        device,
                    )?;
                    (
                        spec.proprio_dim() + spec.depth_latent_dim,
                        Some(Box::new(cnn)),
                    )
                } else {
                    (spec.history_dim, None)
                };
                let gru = GruCell::new(gru_in_dim, spec.recurrent_hidden, key.child(0), device)?;
                let head = Mlp::new(
                    "['head']",
                    &spec.actor_mlp_dims(spec.recurrent_hidden),
                    0.,
                    true,
                    key.child(1),
                    device,
                )?;
                ActorCore::Recurrent {
                    depth_cnn,
                    gru: Box::new(gru),
                    head,
                }
            }
        };
        let (obs_mean, obs_var) = if spec.obs_norm && spec.arch() != PolicyArch::MimicDualStream {
            let norm_dim = spec.proprio_dim();
            (
                Some(Tensor::zeros([norm_dim], (device, DType::F32))),
                Some(Tensor::ones([norm_dim], (device, DType::F32))),
            )
        } else {
            (None, None)
        };
        Ok(Self {
            spec,
            core,
            obs_mean,
            obs_var,
        })
    }

    pub(crate) fn params(&self) -> Box<dyn Iterator<Item = &Parameter> + '_> {
        match &self.core {
            ActorCore::DualStream { encoder, decoder } => {
                Box::new(encoder.params().chain(decoder.params()))
            }
            ActorCore::FeedForward { net } => Box::new(net.params()),
            ActorCore::Recurrent {
                depth_cnn,
                gru,
                head,
            } => Box::new(
                depth_cnn
                    .iter()
                    .flat_map(|cnn| cnn.params())
                    .chain(gru.params())
                    .chain(head.params()),
            ),
        }
    }

    pub(crate) fn params_mut(&mut self) -> Box<dyn Iterator<Item = &mut Parameter> + '_> {
        match &mut self.core {
            ActorCore::DualStream { encoder, decoder } => {
                Box::new(encoder.params_mut().chain(decoder.params_mut()))
            }
            ActorCore::FeedForward { net } => Box::new(net.params_mut()),
            ActorCore::Recurrent {
                depth_cnn,
                gru,
                head,
            } => Box::new(
                depth_cnn
                    .iter_mut()
                    .flat_map(|cnn| cnn.params_mut())
                    .chain(gru.params_mut())
                    .chain(head.params_mut()),
            ),
        }
    }

    pub(crate) fn trainable(&self, precision: DType) -> Self {
        let core = match &self.core {
            ActorCore::DualStream { encoder, decoder } => ActorCore::DualStream {
                encoder: encoder.trainable(precision),
                decoder: decoder.trainable(precision),
            },
            ActorCore::FeedForward { net } => ActorCore::FeedForward {
                net: net.trainable(precision),
            },
            ActorCore::Recurrent {
                depth_cnn,
                gru,
                head,
            } => ActorCore::Recurrent {
                depth_cnn: depth_cnn.as_ref().map(|cnn| Box::new(cnn.trainable())),
                gru: Box::new(gru.trainable(precision)),
                head: head.trainable(precision),
            },
        };
        Self {
            spec: self.spec,
            core,
            obs_mean: self.obs_mean.clone(),
            obs_var: self.obs_var.clone(),
        }
    }

    pub(crate) fn normalize_obs(&self, obs: &Tensor<2>) -> Tensor<2> {
        self.normalize_proprio(obs)
    }

    pub(crate) fn normalize_proprio(&self, proprio: &Tensor<2>) -> Tensor<2> {
        match (&self.obs_mean, &self.obs_var) {
            (Some(mean), Some(var)) => {
                let x = cast_if_needed(proprio.clone(), DType::F32);
                ((x - mean.clone().unsqueeze_dim(0)) / (var.clone().unsqueeze_dim(0) + 1e-5).sqrt())
                    .clamp(-10., 10.)
            }
            _ => proprio.clone(),
        }
    }

    pub(crate) fn encode_frames(&self, ref_frames: &Tensor<2>, precision: DType) -> Tensor<2> {
        match &self.core {
            ActorCore::DualStream { encoder, .. } => encoder.apply(ref_frames, precision).tanh(),
            ActorCore::FeedForward { .. } | ActorCore::Recurrent { .. } => {
                unreachable!("encode_frames() is only valid for MimicDualStream actors")
            }
        }
    }

    pub(crate) fn encode(&self, goal: &Tensor<2>, precision: DType) -> Tensor<2> {
        self.encode_frames(goal, precision)
    }

    pub(crate) fn decode_frames(
        &self,
        latent: &Tensor<2>,
        hist_frames: &Tensor<2>,
        tail: &Tensor<2>,
        precision: DType,
    ) -> Tensor<2> {
        match &self.core {
            ActorCore::DualStream { decoder, .. } => decoder.apply(
                &Tensor::cat(
                    vec![
                        cast_if_needed(latent.clone(), precision),
                        cast_if_needed(hist_frames.clone(), precision),
                        cast_if_needed(tail.clone(), precision),
                    ],
                    1,
                ),
                precision,
            ),
            ActorCore::FeedForward { .. } | ActorCore::Recurrent { .. } => {
                unreachable!("decode_frames() is only valid for MimicDualStream actors")
            }
        }
    }

    pub(crate) fn decode_frames_saving_prods(
        &self,
        latent: &Tensor<2>,
        hist_frames: &Tensor<2>,
        tail: &Tensor<2>,
        precision: DType,
    ) -> (Tensor<2>, Vec<(Tensor<2>, Option<Tensor<2>>)>) {
        match &self.core {
            ActorCore::DualStream { decoder, .. } => decoder.apply_saving_prods(
                &Tensor::cat(
                    vec![
                        cast_if_needed(latent.clone(), precision),
                        cast_if_needed(hist_frames.clone(), precision),
                        cast_if_needed(tail.clone(), precision),
                    ],
                    1,
                ),
                precision,
            ),
            ActorCore::FeedForward { .. } | ActorCore::Recurrent { .. } => {
                unreachable!(
                    "decode_frames_saving_prods() is only valid for MimicDualStream actors"
                )
            }
        }
    }

    pub(crate) fn decode_input_vjp_from_prods(
        &self,
        prods: &[(Tensor<2>, Option<Tensor<2>>)],
        cotangent: &Tensor<2>,
        precision: DType,
    ) -> Option<Tensor<2>> {
        match &self.core {
            ActorCore::DualStream { decoder, .. } => {
                decoder.input_vjp_from_prods(prods, cotangent, precision)
            }
            ActorCore::FeedForward { .. } | ActorCore::Recurrent { .. } => {
                unreachable!(
                    "decode_input_vjp_from_prods() is only valid for MimicDualStream actors"
                )
            }
        }
    }

    pub(crate) fn decode(
        &self,
        latent: &Tensor<2>,
        history: &Tensor<2>,
        tail: &Tensor<2>,
        precision: DType,
    ) -> Tensor<2> {
        self.decode_frames(
            latent,
            &policy_frames(history, self.spec.hist_channels()),
            tail,
            precision,
        )
    }

    pub(crate) fn apply_compact(
        &self,
        hist_frames: &Tensor<2>,
        goal: &Tensor<2>,
        precision: DType,
    ) -> Tensor<2> {
        let static_dim = self.spec.static_goal_dim();
        let latent = self.encode_frames(&goal.clone().slice_dim(1, 0..static_dim), precision);
        self.decode_frames(
            &latent,
            hist_frames,
            &goal.clone().slice_dim(1, static_dim..self.spec.goal_dim),
            precision,
        )
    }

    pub(crate) fn apply(
        &self,
        history: &Tensor<2>,
        goal: &Tensor<2>,
        precision: DType,
    ) -> Tensor<2> {
        let static_dim = self.spec.static_goal_dim();
        let latent = self.encode(&goal.clone().slice_dim(1, 0..static_dim), precision);
        self.decode(
            &latent,
            history,
            &goal.clone().slice_dim(1, static_dim..self.spec.goal_dim),
            precision,
        )
    }

    pub(crate) fn apply_obs(&self, obs: &Tensor<2>, precision: DType) -> Tensor<2> {
        match &self.core {
            ActorCore::FeedForward { net } => {
                let x = self.normalize_obs(obs);
                net.apply(&x, precision)
            }
            ActorCore::DualStream { .. } | ActorCore::Recurrent { .. } => {
                unreachable!("apply_obs() is only valid for FeedForward actors")
            }
        }
    }

    pub(crate) fn apply_recurrent(
        &self,
        obs: &Tensor<2>,
        hidden: &Tensor<2>,
        precision: DType,
    ) -> (Tensor<2>, Tensor<2>) {
        let (action, next_hidden, _) = self.apply_recurrent_with_visual(obs, hidden, precision);
        (action, next_hidden)
    }

    pub(crate) fn apply_recurrent_with_visual(
        &self,
        obs: &Tensor<2>,
        hidden: &Tensor<2>,
        precision: DType,
    ) -> (Tensor<2>, Tensor<2>, Option<Tensor<2>>) {
        match &self.core {
            ActorCore::Recurrent {
                depth_cnn: Some(cnn),
                gru,
                head,
            } => {
                let p = self.spec.proprio_dim();
                let proprio = obs.clone().slice_dim(1, 0..p);
                let depth = obs.clone().slice_dim(1, p..self.spec.history_dim);
                let norm_proprio = cast_if_needed(self.normalize_proprio(&proprio), DType::F32);
                let z = cnn.forward(&depth);
                let gru_in = Tensor::cat(vec![norm_proprio, z.clone()], 1);
                let h_next = gru.step(&gru_in, hidden, precision);
                (head.apply(&h_next, precision), h_next, Some(z))
            }
            ActorCore::Recurrent {
                depth_cnn: None,
                gru,
                head,
            } => {
                let x = self.normalize_obs(obs);
                let h_next = gru.step(&x, hidden, precision);
                (head.apply(&h_next, precision), h_next, None)
            }
            ActorCore::DualStream { .. } | ActorCore::FeedForward { .. } => {
                unreachable!("apply_recurrent_with_visual() is only valid for Recurrent actors")
            }
        }
    }

    pub(crate) fn apply_recurrent_from_visual(
        &self,
        proprio: &Tensor<2>,
        visual_latent: Option<&Tensor<2>>,
        hidden: &Tensor<2>,
        precision: DType,
    ) -> (Tensor<2>, Tensor<2>) {
        let norm_proprio = self.normalize_proprio(proprio);
        let gru_in = match visual_latent {
            Some(z) => Tensor::cat(
                vec![
                    cast_if_needed(norm_proprio, DType::F32),
                    cast_if_needed(z.clone(), DType::F32),
                ],
                1,
            ),
            None => norm_proprio,
        };
        self.step_recurrent_encoded(&gru_in, hidden, precision)
    }

    pub(crate) fn encode_recurrent_sequence(&self, obs_seq: &Tensor<3>) -> Tensor<3> {
        let [horizon, batch, obs_dim] = obs_seq.dims();
        let flat = obs_seq.clone().reshape([horizon * batch, obs_dim]);
        match &self.core {
            ActorCore::Recurrent {
                depth_cnn: Some(cnn),
                ..
            } => {
                let p = self.spec.proprio_dim();
                let proprio = flat.clone().slice_dim(1, 0..p);
                let depth = flat.slice_dim(1, p..obs_dim);
                let norm_proprio = cast_if_needed(self.normalize_proprio(&proprio), DType::F32);
                let z = cnn.forward(&depth);
                let out_dim = p + self.spec.depth_latent_dim;
                Tensor::cat(vec![norm_proprio, z], 1).reshape([horizon, batch, out_dim])
            }
            ActorCore::Recurrent {
                depth_cnn: None, ..
            } => self.normalize_obs(&flat).reshape([horizon, batch, obs_dim]),
            ActorCore::DualStream { .. } | ActorCore::FeedForward { .. } => {
                unreachable!("encode_recurrent_sequence() is only valid for Recurrent actors")
            }
        }
    }

    pub(crate) fn step_recurrent_encoded(
        &self,
        gru_in: &Tensor<2>,
        hidden: &Tensor<2>,
        precision: DType,
    ) -> (Tensor<2>, Tensor<2>) {
        match &self.core {
            ActorCore::Recurrent { gru, head, .. } => {
                let h_next = gru.step(gru_in, hidden, precision);
                (head.apply(&h_next, precision), h_next)
            }
            ActorCore::DualStream { .. } | ActorCore::FeedForward { .. } => {
                unreachable!("step_recurrent_encoded() is only valid for Recurrent actors")
            }
        }
    }
}

#[derive(Clone)]
pub(crate) struct Critic {
    pub(crate) net: Mlp,
    pub(crate) mean: Tensor<1>,
    pub(crate) var: Tensor<1>,
}

impl Critic {
    pub(crate) fn with_spec(spec: PolicySpec, key: Key, device: &Device) -> Result<Self> {
        spec.validate()?;
        let dims = spec.critic_mlp_dims();
        Ok(Self {
            net: Mlp::new("", &dims, 0., false, key, device)?,
            mean: Tensor::zeros([spec.critic_dim], (device, DType::F32)),
            var: Tensor::ones([spec.critic_dim], (device, DType::F32)),
        })
    }

    pub(crate) fn trainable(&self, precision: DType) -> Self {
        Self {
            net: self.net.trainable(precision),
            mean: self.mean.clone(),
            var: self.var.clone(),
        }
    }

    pub(crate) fn normalize(&self, obs: &Tensor<2>) -> Tensor<2> {
        let x = (obs.clone() - self.mean.clone().unsqueeze_dim(0))
            / (self.var.clone().unsqueeze_dim(0) + 1e-5).sqrt();
        x.clamp(-10., 10.)
    }

    pub(crate) fn value_normalized(&self, obs_norm: &Tensor<2>, precision: DType) -> Tensor<1> {
        self.net.apply(obs_norm, precision).squeeze_dim(1)
    }

    pub(crate) fn value(&self, obs: &Tensor<2>, precision: DType) -> Tensor<1> {
        self.value_normalized(&self.normalize(obs), precision)
    }
}

#[cfg(test)]
impl Actor {
    pub(crate) fn small_for_test_with_spec(
        spec: PolicySpec,
        key: Key,
        device: &Device,
    ) -> Result<Self> {
        let enc = encoder_dims(spec);
        let dec = decoder_dims(spec);
        Ok(Self {
            spec,
            core: ActorCore::DualStream {
                encoder: Mlp::new(
                    "['enc']",
                    &[enc[0], 8, 8, LATENT],
                    1.,
                    true,
                    key.child(0),
                    device,
                )?,
                decoder: Mlp::new(
                    "['dec']",
                    &[dec[0], 8, 8, spec.joints],
                    0.,
                    true,
                    key.child(1),
                    device,
                )?,
            },
            obs_mean: None,
            obs_var: None,
        })
    }
}

#[cfg(all(test, feature = "linear-frames"))]
mod temporal_tests {
    use super::*;
    use burn::tensor::TensorData;

    #[test]
    fn four_knots_match_explicit_interpolation_before_the_first_layer() {
        let device = Device::flex();
        let frames = [1.0f32, -8., 3., -2., 13., -4., 5., 0., -9., 3.];
        let x = Tensor::from_data([frames], &device);
        let w = Tensor::from_data(
            TensorData::new((0..24).map(|i| i as f32 / 7.).collect(), [12, 2]),
            &device,
        );
        let compact_input = Tensor::cat(
            vec![
                Tensor::from_data([[2.]], &device),
                policy_frames(&x, 1),
                Tensor::from_data([[-3.]], &device),
            ],
            1,
        );
        let actual = compact_input
            .matmul(fold_interpolation(&w, 1, 1, 1))
            .into_data();
        let mut full = vec![2.];
        for t in 0..10 {
            let left = t / 3 * 3;
            let mix = (t % 3) as f32 / 3.;
            full.push(frames[left] * (1. - mix) + frames[(left + 3).min(9)] * mix);
        }
        full.push(-3.);
        let expected = Tensor::<2>::from_data(TensorData::new(full, [1, 12]), &device)
            .matmul(w)
            .into_data();
        for (x, y) in actual
            .as_slice::<f32>()
            .unwrap()
            .iter()
            .zip(expected.as_slice::<f32>().unwrap())
        {
            assert!((x - y).abs() < 1e-5);
        }
    }
}
