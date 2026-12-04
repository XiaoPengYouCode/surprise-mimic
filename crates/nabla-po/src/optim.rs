use crate::network::{Parameter, ParameterRole};
use candle_core::{Result, Tensor};

pub(crate) fn fraction(update: f64, floor: f64) -> f64 {
    let t = ((update - 1000.) / 15000.).clamp(0., 1.);
    floor + (1. - floor) * (1. + (std::f64::consts::PI * t).cos()) / 2.
}

fn rate(count: u32, actor: bool) -> f64 {
    let per = if actor { 8. } else { 20. };
    let u = f64::from(count) / per;
    let base = if actor { 6e-4 } else { 2e-4 };
    let ratio = (u / 100.).min(1.) * fraction(u, 0.1);
    if actor {
        let capped = if u >= 16000. { ratio.min(0.02) } else { ratio };
        base * capped * (1. + 2. * (1. - (u - 500.) / 300.).clamp(0., 1.))
    } else {
        base * ratio
    }
}

pub(crate) fn ema(old: &Tensor, new: &Tensor, decay: f64) -> Result<Tensor> {
    (old * decay)? + (new * (1.0 - decay))?
}

fn nesterov(m: &Tensor, g: &Tensor, b: f64, t: f64) -> Result<Tensor> {
    (m * (b / (1. - b.powf(t + 1.))))? + (g * ((1. - b) / (1. - b.powf(t))))?
}

fn orthogonalize(mu: &Tensor) -> Result<Tensor> {
    let (rows, cols) = mu.dims2()?;
    let transposed = rows > cols;
    let mut x = if transposed {
        mu.t()?.contiguous()?
    } else {
        mu.clone()
    };
    x = x.broadcast_div(&(x.sqr()?.sum_all()?.sqrt()? + 1e-8)?)?;
    for _ in 0..5 {
        let a = x.matmul(&x.t()?)?;
        let b = (a.affine(-4.775, 0.)? + a.matmul(&a)?.affine(2.0315, 0.)?)?;
        x = (x.affine(3.4445, 0.)? + b.matmul(&x)?)?;
    }
    let scale = 0.1 * (rows.max(cols) as f64).sqrt();
    if transposed {
        x.t()?.affine(scale, 0.)
    } else {
        x.affine(scale, 0.)
    }
}

enum Moment {
    Muon(Tensor),
    Adam(Tensor, Tensor),
}

pub(crate) struct Optimizer {
    state: Vec<Moment>,
    pub(crate) count: u32,
    actor: bool,
}
pub(crate) struct Accumulator {
    sums: Vec<Tensor>,
}
impl Accumulator {
    pub(crate) fn new() -> Self {
        Self { sums: Vec::new() }
    }
    pub(crate) fn add(&mut self, loss: &Tensor, params: &[&Parameter]) -> Result<()> {
        let mut gs = loss.backward()?;
        let incoming = params.iter().map(|p| {
            gs.remove(&p.value)
                .map(|g| g.detach())
                .ok_or_else(|| candle_core::Error::Msg(format!("missing gradient for {}", p.name)))
        });
        if self.sums.is_empty() {
            self.sums = incoming.collect::<Result<Vec<_>>>()?;
        } else {
            for (sum, add) in self.sums.iter_mut().zip(incoming) {
                *sum = (&*sum + add?)?;
            }
        }
        Ok(())
    }
}
impl Optimizer {
    pub(crate) fn new(params: &[&Parameter], actor: bool) -> Result<Self> {
        let mut state = Vec::with_capacity(params.len());
        for p in params {
            let z = p.value.zeros_like()?;
            state.push(match p.role {
                ParameterRole::Muon => Moment::Muon(z),
                ParameterRole::Adam(_) => Moment::Adam(z.clone(), z),
            });
        }
        Ok(Self {
            state,
            count: 0,
            actor,
        })
    }
    pub(crate) fn step(&mut self, params: &[&Parameter], mut grad: Accumulator) -> Result<()> {
        if params.len() != grad.sums.len() || params.is_empty() {
            candle_core::bail!("invalid optimizer gradient count")
        }
        let mut norms = Vec::with_capacity(params.len());
        for g in &grad.sums {
            norms.push(g.sqr()?.sum_all()?);
        }
        let norm = Tensor::stack(&norms, 0)?.sum_all()?.sqrt()?.maximum(1f32)?;
        let lr = rate(self.count, self.actor);
        self.count += 1;
        let t = f64::from(self.count);
        for ((p, g), slot) in params.iter().zip(grad.sums.drain(..)).zip(&mut self.state) {
            let mut g = g.broadcast_div(&norm)?;
            if self.actor {
                g = g.clamp(-0.1f32, 0.1f32)?;
            }
            let update = match (slot, p.role) {
                (Moment::Muon(m), ParameterRole::Muon) => {
                    let b = 0.95f64;
                    *m = ema(m, &g, b)?;
                    let m_hat = nesterov(m, &g, b, t)?;
                    orthogonalize(&m_hat)?
                }
                (Moment::Adam(m, v), ParameterRole::Adam(mult)) => {
                    let b1 = 0.9f64;
                    let b2 = if self.actor { 0.95f64 } else { 0.999f64 };
                    *m = ema(m, &g, b1)?;
                    *v = ema(v, &g.sqr()?, b2)?;
                    let m_hat = if self.actor {
                        nesterov(m, &g, b1, t)?
                    } else {
                        (&*m / (1. - b1.powf(t)))?
                    };
                    (m_hat / ((&*v / (1. - b2.powf(t)))?.sqrt()? + 1e-8)?)?.affine(mult, 0.)?
                }
                _ => candle_core::bail!("inconsistent optimizer state for {}", p.name),
            };
            p.value
                .set(&(p.value.as_detached_tensor() - (update * lr)?)?)?;
        }
        Ok(())
    }
    pub(crate) fn tensors(&self, prefix: &str, params: &[&Parameter]) -> Vec<(String, Tensor)> {
        let mut tensors = Vec::new();
        for (p, slot) in params.iter().zip(&self.state) {
            let name = format!("{prefix}/{}", p.name);
            match slot {
                Moment::Muon(m) => tensors.push((format!("{name}/m"), m.clone())),
                Moment::Adam(m, v) => {
                    tensors.push((format!("{name}/m"), m.clone()));
                    tensors.push((format!("{name}/v"), v.clone()));
                }
            }
        }
        tensors
    }
    pub(crate) fn restore(
        &mut self,
        prefix: &str,
        params: &[&Parameter],
        load: &impl Fn(&str, &Tensor) -> Result<Tensor>,
    ) -> Result<()> {
        for (p, slot) in params.iter().zip(&mut self.state) {
            let name = format!("{prefix}/{}", p.name);
            match slot {
                Moment::Muon(m) => *m = load(&format!("{name}/m"), m)?,
                Moment::Adam(m, v) => {
                    *m = load(&format!("{name}/m"), m)?;
                    *v = load(&format!("{name}/v"), v)?;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn muon_matches_optax_five_step_orthogonalization() -> Result<()> {
        let d = &candle_core::Device::Cpu;
        let a = Tensor::new(&[[0.248f32, -0.177, 0.39], [0.116, 0.71, -0.32]], d)?;
        let reference = Tensor::new(
            &[
                [0.723191f32, 0.11660016, 0.73628145],
                [0.3362881, 0.70554125, -0.07039049],
            ],
            d,
        )?;
        let update = orthogonalize(&a)?;
        let error = (update - reference.affine(0.1 * 3f64.sqrt(), 0.)?)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(error < 5e-7, "{error}");
        Ok(())
    }

    #[test]
    fn warmup_boost_and_late_cap_use_the_update_clock() {
        assert_eq!(rate(0, true), 0.);
        assert!((rate(8 * 100, true) - 0.0018).abs() < 1e-10);
        assert!((rate(8 * 800, true) - 0.0006).abs() < 1e-10);
        assert!((rate(8 * 16000, true) - 0.000012).abs() < 1e-10);
        assert!((rate(20 * 16000, false) - 0.00002).abs() < 1e-10);
    }
    #[test]
    fn clipped_muon_and_nesterov_adam_match_two_pinned_optax_steps() -> Result<()> {
        use candle_core::{DType, Device, Shape, Var};
        let d = &Device::Cpu;
        let shapes = [
            Shape::from((2, 2)),
            Shape::from(2),
            Shape::from((3, 2)),
            Shape::from(2),
            Shape::from((1, 1)),
            Shape::from(1),
        ];
        let mut params = Vec::new();
        let mut gradients = Vec::new();
        for (i, shape) in shapes.into_iter().enumerate() {
            let role = if i == 2 {
                ParameterRole::Muon
            } else if i == 4 {
                ParameterRole::Adam(256.)
            } else {
                ParameterRole::Adam(1.)
            };
            let values = (0..shape.elem_count())
                .map(|i| ((i as f32 + 0.5) * 1.7).sin())
                .collect::<Vec<_>>();
            gradients.push(Tensor::from_vec(values, shape.clone(), d)?);
            params.push(Parameter {
                name: i.to_string(),
                value: Var::zeros(shape, DType::F32, d)?,
                role,
            });
        }
        let params = params.iter().collect::<Vec<_>>();
        let mut optim = Optimizer::new(&params, true)?;
        let second = gradients
            .iter()
            .map(|g| (g * 4.)?.cos())
            .collect::<Result<_>>()?;
        optim.step(&params, Accumulator { sums: gradients })?;
        optim.step(&params, Accumulator { sums: second })?;
        let expected: [&[f32]; 6] = [
            &[1.2589336e-6, 1.2589336e-6, 2.603952e-6, -9.624957e-7],
            &[1.2589336e-6, 1.2589336e-6],
            &[
                1.4792346e-7,
                1.520956e-7,
                3.127821e-7,
                -9.100027e-8,
                1.3645533e-7,
                -2.564544e-7,
            ],
            &[1.2589336e-6, 1.2589336e-6],
            &[0.000322287],
            &[1.2589336e-6],
        ];
        for (p, y) in params.iter().zip(expected) {
            let pred = p.value.flatten_all()?.to_vec1::<f32>()?;
            for (v, r) in pred.iter().zip(y) {
                assert!(
                    (v - r).abs() < 1e-11 + 2e-5 * r.abs(),
                    "parameter {}: {v} != {r}",
                    p.name
                );
            }
        }
        Ok(())
    }
}
