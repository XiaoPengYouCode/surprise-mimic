use crate::optimize::{Optimizer, OptimizerKind};
use anyhow::{Context, Result, ensure};
use candle_core::{DType, Device, Tensor, Var};
use candle_nn::{Linear, Module};
use std::{
    collections::{BTreeMap, HashMap},
    path::Path,
};

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Role {
    Parameter,
    HiddenMatrix,
    Buffer,
}

#[derive(Clone, Default)]
pub(crate) struct Weights {
    variables: BTreeMap<String, (Role, Var)>,
    views: BTreeMap<String, Tensor>,
}
impl Weights {
    fn add(&mut self, name: String, role: Role, var: Var) -> Var {
        self.views.insert(name.clone(), var.detach());
        self.variables.insert(name, (role, var.clone()));
        var
    }
    fn named_tensors(&self) -> impl Iterator<Item = (&str, &Tensor)> {
        self.views
            .iter()
            .map(|(name, tensor)| (name.as_str(), tensor))
    }
    fn frozen(&self) -> Self {
        Self {
            variables: BTreeMap::new(),
            views: self.views.clone(),
        }
    }
    pub(crate) fn parameters(&self) -> impl Iterator<Item = (&str, Role, &Var)> {
        self.variables
            .iter()
            .filter(|(_, (role, _))| *role != Role::Buffer)
            .map(|(name, (role, var))| (name.as_str(), *role, var))
    }
    fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        let map: HashMap<_, _> = self.named_tensors().map(|(k, v)| (k, v.clone())).collect();
        Ok(candle_core::safetensors::save(&map, path)?)
    }
    fn load(&self, path: impl AsRef<Path>) -> Result<()> {
        let tensors = candle_core::safetensors::load(path, &Device::Cpu)?;
        ensure!(
            tensors.len() == self.variables.len(),
            "checkpoint tensor count mismatch"
        );
        for (key, (_, v)) in &self.variables {
            let t = tensors.get(key).with_context(|| format!("missing {key}"))?;
            ensure!(
                t.dims() == v.dims() && t.dtype() == v.dtype(),
                "incompatible {key}"
            );
        }
        for (key, (_, v)) in &self.variables {
            v.set(&tensors[key].to_device(v.device())?)?;
        }
        Ok(())
    }
}

#[derive(Clone)]
struct Normalizer {
    mean: Var,
    variance: Var,
    count: Var,
}
impl Normalizer {
    fn new(vars: &mut Weights, name: &str, width: usize, d: &Device) -> Result<Self> {
        Ok(Self {
            mean: vars.add(
                format!("{name}._mean"),
                Role::Buffer,
                Var::zeros((1, width), DType::F32, d)?,
            ),
            variance: vars.add(
                format!("{name}._var"),
                Role::Buffer,
                Var::ones((1, width), DType::F32, d)?,
            ),
            count: vars.add(
                format!("{name}.count"),
                Role::Buffer,
                Var::new(0i64, &Device::Cpu)?,
            ),
        })
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        Ok(x.broadcast_sub(&self.mean.detach())?
            .broadcast_div(&(self.variance.detach().sqrt()? + 0.01)?)?)
    }
    fn update(&self, x: &Tensor) -> Result<()> {
        let x = x.detach();
        let (n, width) = x.dims2()?;
        ensure!(
            n > 0 && width == self.mean.dim(1)?,
            "invalid normalization samples"
        );
        let n = i64::try_from(n)?;
        let total = self
            .count
            .to_scalar::<i64>()?
            .checked_add(n)
            .context("sample count overflow")?;
        let rate = n as f64 / total as f64;
        let batch_mean = x.mean_keepdim(0)?;
        let batch_var = x.broadcast_sub(&batch_mean)?.sqr()?.mean_keepdim(0)?;
        let delta = (&batch_mean - self.mean.detach())?;
        let new_mean = (self.mean.detach() + (&delta * rate)?)?;
        let new_var = (self.variance.detach() * (1. - rate))?
            + ((batch_var + (&delta * (&batch_mean - &new_mean)?)?)? * rate)?;
        self.mean.set(&new_mean)?;
        self.variance.set(&new_var?)?;
        self.count.set(&Tensor::new(total, &Device::Cpu)?)?;
        Ok(())
    }
}

struct Hidden {
    linear: Linear,
    gamma: Tensor,
    beta: Tensor,
}
struct Mlp {
    hidden: Vec<Hidden>,
    output: Linear,
}
impl Mlp {
    fn new(
        vars: &mut Weights,
        prefix: &str,
        input: usize,
        hidden: &[usize],
        output: usize,
        d: &Device,
    ) -> Result<Self> {
        let mut fan_in = input;
        let mut layers = Vec::new();
        fn linear(
            vars: &mut Weights,
            name: &str,
            n: usize,
            m: usize,
            role: Role,
            d: &Device,
        ) -> Result<Linear> {
            let limit = 1. / (n as f32).sqrt();
            let w = vars.add(
                format!("{name}.weight"),
                role,
                Var::rand(-limit, limit, (m, n), d)?,
            );
            let b = vars.add(
                format!("{name}.bias"),
                Role::Parameter,
                Var::rand(-limit, limit, m, d)?,
            );
            Ok(Linear::new(w.into_inner(), Some(b.into_inner())))
        }
        for (i, &width) in hidden.iter().enumerate() {
            let role = if i == 0 {
                Role::Parameter
            } else {
                Role::HiddenMatrix
            };
            let l = linear(vars, &format!("{prefix}.{}", 3 * i), fan_in, width, role, d)?;
            let norm = format!("{prefix}.{}", 3 * i + 1);
            let gamma = vars.add(
                format!("{norm}.weight"),
                Role::Parameter,
                Var::ones(width, DType::F32, d)?,
            );
            let beta = vars.add(
                format!("{norm}.bias"),
                Role::Parameter,
                Var::zeros(width, DType::F32, d)?,
            );
            layers.push(Hidden {
                linear: l,
                gamma: gamma.into_inner(),
                beta: beta.into_inner(),
            });
            fan_in = width;
        }
        let output = linear(
            vars,
            &format!("{prefix}.{}", 3 * hidden.len()),
            fan_in,
            output,
            Role::Parameter,
            d,
        )?;
        Ok(Self {
            hidden: layers,
            output,
        })
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut x = x.clone();
        for layer in &self.hidden {
            let y = layer.linear.forward(&x)?;
            // Candle's fused layer norm has no backward implementation.
            let centered = y.broadcast_sub(&y.mean_keepdim(1)?)?;
            let inv = (centered.sqr()?.mean_keepdim(1)? + 1e-5)?.sqrt()?;
            x = centered
                .broadcast_div(&inv)?
                .broadcast_mul(&layer.gamma)?
                .broadcast_add(&layer.beta)?
                .gelu_erf()?;
        }
        Ok(self.output.forward(&x)?)
    }
    fn frozen(&self) -> Self {
        fn freeze(l: &Linear) -> Linear {
            Linear::new(l.weight().detach(), l.bias().map(Tensor::detach))
        }
        Self {
            hidden: self
                .hidden
                .iter()
                .map(|l| Hidden {
                    linear: freeze(&l.linear),
                    gamma: l.gamma.detach(),
                    beta: l.beta.detach(),
                })
                .collect(),
            output: freeze(&self.output),
        }
    }
}

pub struct Actor {
    vars: Weights,
    sensor: Normalizer,
    goal: Normalizer,
    encoder: Mlp,
    decoder: Mlp,
}
impl Actor {
    pub fn named_tensors(&self) -> impl Iterator<Item = (&str, &Tensor)> {
        self.vars.named_tensors()
    }
    pub fn new(sensor_dim: usize, d: &Device) -> Result<Self> {
        let mut vars = Weights::default();
        let sensor = Normalizer::new(&mut vars, "obs_normalizer", sensor_dim, d)?;
        let goal = Normalizer::new(&mut vars, "goal_normalizers.motion", 640, d)?;
        let widths = [2048, 1024, 512, 256];
        let encoder = Mlp::new(&mut vars, "encoders.motion", 640, &widths, 32, d)?;
        let decoder = Mlp::new(&mut vars, "decoder", 32 + 10 * sensor_dim, &widths, 29, d)?;
        Ok(Self {
            vars,
            sensor,
            goal,
            encoder,
            decoder,
        })
    }
    pub fn forward(&self, sensor: &Tensor, goal: &Tensor) -> Result<Tensor> {
        let (b, h, _) = sensor.dims3()?;
        ensure!(
            h == 10 && goal.dims() == [b, 640],
            "invalid history or motion goal batch"
        );
        let z = self.encoder.forward(&self.goal.forward(goal)?)?.tanh()?;
        let s = self.sensor.forward(sensor)?.flatten_from(1)?;
        self.decoder.forward(&Tensor::cat(&[z, s], 1)?)
    }
    pub fn update_normalizers(&self, history: &Tensor, goal: &Tensor) -> Result<()> {
        let (b, h, _) = history.dims3()?;
        ensure!(
            h == 10 && goal.dims() == [b, 640],
            "invalid actor normalization batch"
        );
        self.sensor
            .update(&history.narrow(1, h - 1, 1)?.squeeze(1)?)?;
        self.goal.update(goal)
    }
    pub fn optimizer(&self) -> Result<Optimizer> {
        self.optimizer_with(OptimizerKind::PaperAdam)
    }
    pub fn optimizer_with(&self, kind: OptimizerKind) -> Result<Optimizer> {
        Optimizer::new(&self.vars, kind, 0.95, Some(0.1))
    }
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        self.vars.save(path)
    }
    pub fn load(&mut self, path: impl AsRef<Path>) -> Result<()> {
        self.vars.load(path)
    }
}

pub struct Dynamics {
    vars: Weights,
    state: Normalizer,
    action: Normalizer,
    scale: Tensor,
    offset: Tensor,
    mlp: Mlp,
}
impl Dynamics {
    pub fn named_tensors(&self) -> impl Iterator<Item = (&str, &Tensor)> {
        self.vars.named_tensors()
    }
    pub fn new(ctx_dim: usize, scale: &Tensor, offset: &Tensor) -> Result<Self> {
        let d = scale.device();
        let mut vars = Weights::default();
        let state = Normalizer::new(&mut vars, "state_normalizer", 68, d)?;
        let action = Normalizer::new(&mut vars, "action_normalizer", 29, d)?;
        let scale = vars
            .add(
                "action_scale".into(),
                Role::Buffer,
                Var::from_tensor(&scale.reshape((1, 29))?)?,
            )
            .into_inner();
        let offset = vars
            .add(
                "action_offset".into(),
                Role::Buffer,
                Var::from_tensor(&offset.reshape((1, 29))?)?,
            )
            .into_inner();
        let mlp = Mlp::new(&mut vars, "mlp", 68 + 29 + ctx_dim, &[2048; 3], 35, d)?;
        Ok(Self {
            vars,
            state,
            action,
            scale,
            offset,
            mlp,
        })
    }
    pub fn proc(&self, raw_action: &Tensor) -> Result<Tensor> {
        Ok(raw_action
            .broadcast_mul(&self.scale.detach())?
            .broadcast_add(&self.offset.detach())?)
    }
    pub fn predict(&self, rep: &Tensor, action: &Tensor, ctx: &Tensor) -> Result<Tensor> {
        let sn = self.state.forward(rep)?;
        let an = self.action.forward(&self.proc(action)?)?;
        self.mlp.forward(&Tensor::cat(&[&sn, &an, ctx], 1)?)
    }
    pub fn update_normalizers(&self, rep: &Tensor, action: &Tensor) -> Result<()> {
        self.state.update(rep)?;
        self.action.update(&self.proc(action)?)
    }
    pub fn frozen(&self) -> Self {
        Self {
            vars: self.vars.frozen(),
            state: self.state.clone(),
            action: self.action.clone(),
            scale: self.scale.detach(),
            offset: self.offset.detach(),
            mlp: self.mlp.frozen(),
        }
    }
    pub fn optimizer(&self) -> Result<Optimizer> {
        self.optimizer_with(OptimizerKind::PaperAdam)
    }
    pub fn optimizer_with(&self, kind: OptimizerKind) -> Result<Optimizer> {
        Optimizer::new(&self.vars, kind, 0.999, None)
    }
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        self.vars.save(path)
    }
    pub fn load(&mut self, path: impl AsRef<Path>) -> Result<()> {
        self.vars.load(path)
    }
}

pub struct Critic {
    vars: Weights,
    mlp: Mlp,
}
impl Critic {
    pub fn named_tensors(&self) -> impl Iterator<Item = (&str, &Tensor)> {
        self.vars.named_tensors()
    }
    pub fn new(ctx_dim: usize, d: &Device) -> Result<Self> {
        let mut vars = Weights::default();
        let mlp = Mlp::new(&mut vars, "critic", 68 + 670 + ctx_dim, &[256, 128], 1, d)?;
        Ok(Self { vars, mlp })
    }
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.mlp.forward(x)
    }
    pub fn frozen(&self) -> Self {
        Self {
            vars: self.vars.frozen(),
            mlp: self.mlp.frozen(),
        }
    }
    pub fn optimizer(&self) -> Result<Optimizer> {
        self.optimizer_with(OptimizerKind::PaperAdam)
    }
    pub fn optimizer_with(&self, kind: OptimizerKind) -> Result<Optimizer> {
        Optimizer::new(&self.vars, kind, 0.999, None)
    }
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        self.vars.save(path)
    }
    pub fn load(&mut self, path: impl AsRef<Path>) -> Result<()> {
        self.vars.load(path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(values: &Tensor, expected: &[f32], tolerance: f32) -> Result<()> {
        let flat = values.flatten_all()?.to_vec1::<f32>()?;
        assert_eq!(flat.len(), expected.len());
        for (actual, target) in flat.into_iter().zip(expected) {
            assert!((actual - target).abs() < tolerance, "{actual} != {target}");
        }
        Ok(())
    }

    #[test]
    fn mlp_and_autodiff_match_torch_2_15() -> Result<()> {
        torch_fixture(Device::Cpu)
    }
    #[cfg(all(target_os = "macos", feature = "metal"))]
    #[test]
    fn metal_mlp_and_autodiff_match_torch_2_15() -> Result<()> {
        torch_fixture(Device::new_metal(0)?)
    }

    fn torch_fixture(d: Device) -> Result<()> {
        let mut store = Weights::default();
        let mlp = Mlp::new(&mut store, "test", 2, &[3], 1, &d)?;
        for (name, values) in [
            ("0.weight", &[0.4f32, -0.1, -0.3, 0.9, 0.7, 0.2][..]),
            ("0.bias", &[0.1, -0.2, 0.3]),
            ("1.weight", &[1.2, 0.9, 0.85]),
            ("1.bias", &[0.05, 0.2, -0.3]),
            ("3.weight", &[0.7, -0.4, 0.3]),
            ("3.bias", &[0.2]),
        ] {
            let v = &store.variables[&format!("test.{name}")].1;
            v.set(&Tensor::from_slice(values, v.shape(), &d)?)?;
        }
        let input = Var::new(&[[1.2f32, -0.4], [-0.9, 0.2]], &d)?;
        let out = mlp.forward(&input)?;
        close(&out, &[0.6521181, -0.5158094], 2e-6)?;
        let g = out.sum_all()?.backward()?;
        close(
            g.get(&input).context("missing input derivative")?,
            &[-0.03224474, -0.18888503, -0.00820454, -0.00941544],
            3e-6,
        )?;
        let weight = &store.variables["test.0.weight"].1;
        close(
            g.get(weight).context("missing weight derivative")?,
            &[
                0.47079375,
                -0.15990354,
                -0.10992857,
                0.03671408,
                -0.36086527,
                0.12318948,
            ],
            3e-6,
        )?;
        let frozen = mlp.frozen().forward(&input)?.sum_all()?.backward()?;
        assert!(frozen.get(&input).is_some());
        assert!(frozen.get(weight).is_none());
        Ok(())
    }

    #[test]
    fn paper_actor_routes_the_oldest_sensor_and_furthest_goal_to_the_action() -> Result<()> {
        let d = Device::Cpu;
        let actor = Actor::new(93, &d)?;
        let history = Var::zeros((1, 10, 93), DType::F32, &d)?;
        let goals = Var::zeros((1, 640), DType::F32, &d)?;
        let output = actor.forward(&history, &goals)?;
        assert_eq!(output.dims(), [1, 29]);
        let grads = output.sum_all()?.backward()?;
        let oldest = grads
            .get(&history)
            .context("history disconnected")?
            .get(0)?
            .get(0)?;
        let future = grads
            .get(&goals)
            .context("goal disconnected")?
            .narrow(1, 522, 58)?;
        assert!(oldest.abs()?.sum_all()?.to_scalar::<f32>()? > 0.);
        assert!(future.abs()?.sum_all()?.to_scalar::<f32>()? > 0.);
        Ok(())
    }

    #[test]
    fn normalization_merges_population_variances_across_batches() -> Result<()> {
        let d = Device::Cpu;
        let n = Normalizer::new(&mut Weights::default(), "obs", 2, &d)?;
        n.update(&Tensor::new(&[[1f32, 2.], [3., 0.]], &d)?)?;
        n.update(&Tensor::new(&[[8f32, 7.]], &d)?)?;
        close(&n.mean, &[4., 3.], 1e-6)?;
        close(&n.variance, &[26. / 3., 26. / 3.], 2e-6)?;
        let raw = Tensor::new(&[[5f32, 4.]], &d)?;
        let expected = 1. / ((26f32 / 3.).sqrt() + 0.01);
        close(&n.forward(&raw)?, &[expected, expected], 1e-6)?;
        Ok(())
    }
    #[test]
    fn muon_matches_torchs_rectangular_update() -> Result<()> {
        let d = Device::Cpu;
        let mut store = Weights::default();
        let value = store.add(
            "w".into(),
            Role::HiddenMatrix,
            Var::new(&[[1f32, -2.], [0.5, 0.25], [3., 0.1]], &d)?,
        );
        let grad = Tensor::new(&[[1f32, 2.], [-3., 4.], [2., 2.]], &d)?;
        let mut opt = Optimizer::new(&store, OptimizerKind::ReleaseMuon, 0.999, None)?;
        opt.set_lr(0.1)?;
        opt.step(&(&*value * grad)?.sum_all()?)?;
        close(
            &value,
            &[
                0.98306507, -1.9948171, 0.5169213, 0.21759506, 2.9558594, 0.08438582,
            ],
            8e-4,
        )?;
        Ok(())
    }
    #[test]
    fn named_gradients_share_weighting_clipping_and_adam_state() -> Result<()> {
        let make = || -> Result<_> {
            let mut vars = Weights::default();
            let w = vars.add(
                "w".into(),
                Role::Parameter,
                Var::new(&[0.5f32, -1.], &Device::Cpu)?,
            );
            let bias = vars.add(
                "bias".into(),
                Role::Parameter,
                Var::new(0.1f32, &Device::Cpu)?,
            );
            let optimizer = Optimizer::new(&vars, OptimizerKind::PaperAdam, 0.95, Some(0.1))?;
            Ok((w, bias, optimizer))
        };
        let (w, b, mut eager) = make()?;
        let (other_w, other_b, mut named) = make()?;
        for direction in [1., -0.5] {
            for (scale, weight) in [(2.5, 0.25), (-1.5, 0.75)] {
                let loss = ((w.sqr()?.sum_all()? + b.as_tensor())? * (scale * direction))?;
                eager.accumulate(&loss, weight)?;
                let gradients = BTreeMap::from([
                    (
                        "w".into(),
                        (other_w.as_tensor() * (2. * scale * direction))?,
                    ),
                    (
                        "bias".into(),
                        Tensor::new((scale * direction) as f32, &Device::Cpu)?,
                    ),
                ]);
                let mut invalid = gradients.clone();
                invalid.remove("w");
                assert!(named.accumulate_named(&invalid, weight).is_err());
                invalid.insert("other".into(), gradients["w"].clone());
                assert!(named.accumulate_named(&invalid, weight).is_err());
                invalid.insert("w".into(), gradients["w"].clone());
                assert!(named.accumulate_named(&invalid, weight).is_err());
                for bad in [
                    gradients["w"].unsqueeze(0)?,
                    gradients["w"].to_dtype(DType::F64)?,
                ] {
                    let mut invalid = gradients.clone();
                    invalid.insert("w".into(), bad);
                    assert!(named.accumulate_named(&invalid, weight).is_err());
                }
                named.accumulate_named(&gradients, weight)?;
            }
            close(
                &named.apply_accumulated()?,
                &[eager.apply_accumulated()?.to_scalar::<f32>()?],
                1e-6,
            )?;
            close(&other_w, &w.to_vec1::<f32>()?, 1e-7)?;
            close(&other_b, &[b.to_scalar::<f32>()?], 1e-7)?;
        }
        Ok(())
    }

    #[test]
    fn frozen_bindings_include_live_read_only_parameter_and_buffer_views() -> Result<()> {
        let mut vars = Weights::default();
        let w = vars.add(
            "weight".into(),
            Role::Parameter,
            Var::new(2f32, &Device::Cpu)?,
        );
        vars.add("scale".into(), Role::Buffer, Var::new(3f32, &Device::Cpu)?);
        let frozen = vars.frozen();
        assert_eq!(frozen.parameters().count(), 0);
        for weights in [&vars, &frozen] {
            let named = weights.named_tensors().collect::<BTreeMap<_, _>>();
            assert_eq!(named.len(), 2);
            assert!(named.values().all(|tensor| !tensor.is_variable()));
            assert_eq!(named["scale"].to_scalar::<f32>()?, 3.);
            Var::from_tensor(named["weight"])?.set(&Tensor::new(99f32, &Device::Cpu)?)?;
            assert_eq!(named["weight"].to_scalar::<f32>()?, w.to_scalar::<f32>()?);
        }
        w.set(&Tensor::new(4f32, &Device::Cpu)?)?;
        assert_eq!(frozen.views["weight"].to_scalar::<f32>()?, 4.);
        Ok(())
    }

    #[test]
    fn accumulated_adam_matches_single_batch_and_restores() -> Result<()> {
        let d = Device::Cpu;
        let mut a = Weights::default();
        let mut b = Weights::default();
        let v = a.add("w".into(), Role::Parameter, Var::new(&[0.5f32, -1.], &d)?);
        let w = b.add("w".into(), Role::Parameter, Var::new(&[0.5f32, -1.], &d)?);
        let mut split = Optimizer::new(&a, OptimizerKind::PaperAdam, 0.95, Some(0.1))?;
        let mut whole = Optimizer::new(&b, OptimizerKind::PaperAdam, 0.95, Some(0.1))?;
        let losses = |x: &Tensor| -> candle_core::Result<_> {
            Ok((
                (x * Tensor::new(&[1f32, 4.], &d)?)?.sum_all()?,
                (x * Tensor::new(&[-2f32, -1.], &d)?)?.sum_all()?,
            ))
        };
        let (a1, a2) = losses(&v)?;
        split.accumulate(&a1, 0.25)?;
        split.accumulate(&a2, 0.75)?;
        let norm = split.apply_accumulated()?;
        let (b1, b2) = losses(&w)?;
        let full = ((b1 * 0.25)? + (b2 * 0.75)?)?;
        assert!((whole.step(&full)?.to_scalar::<f32>()? - norm.to_scalar::<f32>()?).abs() < 1e-6);
        close(&v, &w.to_vec1::<f32>()?, 1e-7)?;
        let path = std::env::temp_dir().join(format!(
            "surprise-mimic-adam-{}.safetensors",
            std::process::id()
        ));
        split.save(&path)?;
        let mut restored = Optimizer::new(&a, OptimizerKind::PaperAdam, 0.95, Some(0.1))?;
        restored.load(&path)?;
        std::fs::remove_file(path)?;
        restored.step(&v.sqr()?.sum_all()?)?;
        whole.step(&w.sqr()?.sum_all()?)?;
        close(&v, &w.to_vec1::<f32>()?, 1e-7)?;
        Ok(())
    }
}
