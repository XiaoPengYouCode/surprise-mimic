use burn::tensor::{DType, Tensor};

use crate::network::{Parameter, ParameterRole};
use crate::{Error, Result};

pub(crate) fn fraction(update: f64, floor: f64) -> f64 {
    let t = ((update - 1000.) / 15000.).clamp(0., 1.);
    floor + (1. - floor) * (1. + (std::f64::consts::PI * t).cos()) / 2.
}

fn rate(count: u32, actor: bool) -> f64 {
    let steps = if actor { 8. } else { 20. };
    let update = f64::from(count) / steps;
    let ratio = (update / 100.).min(1.) * fraction(update, 0.1);
    if actor {
        let capped = if update >= 16000. {
            ratio.min(0.02)
        } else {
            ratio
        };
        6e-4 * capped * (1. + 2. * (1. - (update - 500.) / 300.).clamp(0., 1.))
    } else {
        2e-4 * ratio
    }
}

pub(crate) fn ema<const D: usize>(old: &Tensor<D>, new: &Tensor<D>, decay: f64) -> Tensor<D> {
    old.clone() * decay + new.clone() * (1.0 - decay)
}

fn nesterov(m: &Tensor<2>, g: &Tensor<2>, beta: f64, t: f64) -> Tensor<2> {
    m.clone() * (beta / (1. - beta.powf(t + 1.))) + g.clone() * ((1. - beta) / (1. - beta.powf(t)))
}

fn orthogonalize(moment: Tensor<2>) -> Tensor<2> {
    let [rows, cols] = moment.dims();
    let transposed = rows > cols;
    let mut x = if transposed {
        moment.transpose()
    } else {
        moment
    };
    let norm = x.clone().square().sum().sqrt().unsqueeze_dim(0);
    x = x / (norm + 1e-8);
    for _ in 0..5 {
        let a = x.clone().matmul(x.clone().transpose());
        let b = a.clone() * -4.775 + a.clone().matmul(a) * 2.0315;
        x = x.clone() * 3.4445 + b.matmul(x);
    }
    let scale = 0.1 * (rows.max(cols) as f64).sqrt();
    if transposed {
        x.transpose() * scale
    } else {
        x * scale
    }
}

#[derive(Clone)]
pub(crate) enum Moment {
    Muon(Tensor<2>),
    Adam(Tensor<2>, Box<Tensor<2>>),
}

#[derive(Clone)]
pub(crate) struct Optimizer {
    pub(crate) state: Vec<Moment>,
    pub(crate) count: u32,
    actor: bool,
}

#[derive(Default)]
pub(crate) struct Accumulator {
    sums: Vec<Tensor<2>>,
}

impl Accumulator {
    pub(crate) fn add<'a>(
        &mut self,
        loss: &Tensor<1>,
        params: impl Iterator<Item = &'a Parameter>,
    ) -> Result<()> {
        let mut grads = loss.backward();
        let incoming = params.map(|p| {
            p.value
                .grad_remove(&mut grads)
                .map(|g| g.cast(DType::F32))
                .ok_or_else(|| Error::MissingGradient(p.name.clone()))
        });
        if self.sums.is_empty() {
            self.sums = incoming.collect::<Result<Vec<_>>>()?;
        } else {
            for (sum, add) in self.sums.iter_mut().zip(incoming) {
                *sum = sum.clone() + add?;
            }
        }
        Ok(())
    }
}

impl Optimizer {
    pub(crate) fn new<'a>(params: impl Iterator<Item = &'a Parameter>, actor: bool) -> Self {
        let state = params
            .map(|p| {
                let zero = p.value.zeros_like();
                match p.role {
                    ParameterRole::Muon => Moment::Muon(zero),
                    ParameterRole::Adam(_) => Moment::Adam(zero.clone(), Box::new(zero)),
                }
            })
            .collect();
        Self {
            state,
            count: 0,
            actor,
        }
    }

    pub(crate) fn step<'a>(
        &mut self,
        params: impl Iterator<Item = &'a mut Parameter>,
        grad: Accumulator,
    ) -> Result<()> {
        let norms = grad.sums.iter().map(|g| g.clone().square().sum()).collect();
        let norm = Tensor::cat(norms, 0)
            .sum()
            .sqrt()
            .clamp_min(1.)
            .unsqueeze_dim(0);
        let lr = rate(self.count, self.actor);
        self.count += 1;
        let t = f64::from(self.count);
        for ((p, g), slot) in params.zip(grad.sums).zip(&mut self.state) {
            let mut g = g / norm.clone();
            if self.actor {
                g = g.clamp(-0.1, 0.1);
            }
            let update = match (slot, p.role) {
                (Moment::Muon(m), ParameterRole::Muon) => {
                    *m = ema(m, &g, 0.95);
                    orthogonalize(nesterov(m, &g, 0.95, t))
                }
                (Moment::Adam(m, v), ParameterRole::Adam(mult)) => {
                    let b1 = 0.9f64;
                    let b2 = if self.actor { 0.95f64 } else { 0.999f64 };
                    *m = ema(m, &g, b1);
                    **v = ema(v, &g.clone().square(), b2);
                    let m_hat = if self.actor {
                        nesterov(m, &g, b1, t)
                    } else {
                        m.clone() / (1. - b1.powf(t))
                    };
                    m_hat / ((v.as_ref().clone() / (1. - b2.powf(t))).sqrt() + 1e-8) * mult
                }
                _ => {
                    return Err(Error::Invalid(format!(
                        "inconsistent optimizer state for {}",
                        p.name
                    )));
                }
            };
            p.value = p.value.clone() - update * lr;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use burn::tensor::Device;

    use super::*;

    #[test]
    fn muon_matches_pinned_optax_step() {
        let d = &Device::flex();
        let input = Tensor::from_data([[0.248f32, -0.177, 0.39], [0.116, 0.71, -0.32]], d);
        let expected = [
            0.723191f32,
            0.11660016,
            0.73628145,
            0.3362881,
            0.70554125,
            -0.07039049,
        ];
        let got = orthogonalize(input)
            .into_data()
            .try_into_vec::<f32>()
            .unwrap();
        for (v, r) in got.into_iter().zip(expected) {
            assert!((v - r * 0.1 * 3f32.sqrt()).abs() < 5e-7);
        }
    }
}
