use crate::network::{Role, Weights};
use anyhow::{Context, Result, ensure};
use candle_core::{DType, Device, Tensor, Var};
use std::{
    collections::{BTreeMap, HashMap},
    path::Path,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OptimizerKind {
    PaperAdam,
    ReleaseMuon,
}

pub fn learning_rate(iteration: u64) -> f64 {
    let progress = iteration.min(250_000) as f64 / 250_000.;
    2e-4 * (0.03 + 0.97 * (1. + (std::f64::consts::PI * progress).cos()) / 2.)
}

enum Moments {
    Adam { first: Tensor, second: Tensor },
    Muon { momentum: Tensor },
}
struct Parameter {
    name: String,
    var: Var,
    moments: Moments,
    grad: Option<Tensor>,
}
pub struct Optimizer {
    parameters: Vec<Parameter>,
    beta2: f64,
    clip: Option<f64>,
    step: u64,
    lr: f64,
}

fn orthogonalize(g: &Tensor) -> Result<Tensor> {
    let (rows, cols) = g.dims2()?;
    let tall = rows > cols;
    // Round the same intermediate matrices as torch.optim.Muon, including on FP32-only BLAS.
    let bf = |x: &Tensor| x.to_dtype(DType::BF16)?.to_dtype(DType::F32);
    let mut x = bf(g)?;
    if tall {
        x = x.t()?.contiguous()?;
    }
    let norm = bf(&x.sqr()?.sum_all()?.sqrt()?)?.maximum(1e-7)?;
    x = bf(&x.broadcast_div(&norm)?)?;
    for _ in 0..5 {
        let gram = bf(&x.matmul(&x.t()?)?)?;
        let b = bf(&((&gram * -4.775)? + (gram.matmul(&gram)? * 2.0315)?)?)?;
        x = bf(&((&x * 3.4445)? + b.matmul(&x)?)?)?;
    }
    Ok(if tall { x.t()? } else { x })
}

impl Optimizer {
    pub(crate) fn new(
        vars: &Weights,
        kind: OptimizerKind,
        beta2: f64,
        clip: Option<f64>,
    ) -> Result<Self> {
        let mut parameters = Vec::new();
        for (name, role, var) in vars.parameters() {
            let zero = var.detach().zeros_like()?;
            let moments = match (kind, role) {
                (OptimizerKind::ReleaseMuon, Role::HiddenMatrix) => {
                    Moments::Muon { momentum: zero }
                }
                _ => Moments::Adam {
                    first: zero.clone(),
                    second: zero,
                },
            };
            parameters.push(Parameter {
                name: name.into(),
                var: var.clone(),
                moments,
                grad: None,
            });
        }
        ensure!(!parameters.is_empty(), "empty optimizer");
        Ok(Self {
            parameters,
            beta2,
            clip,
            step: 0,
            lr: learning_rate(0),
        })
    }
    pub fn set_lr(&mut self, lr: f64) -> Result<()> {
        ensure!(lr.is_finite() && lr >= 0., "invalid learning rate");
        self.lr = lr;
        Ok(())
    }
    pub fn set_iteration(&mut self, iteration: u64) {
        self.lr = learning_rate(iteration);
    }
    pub fn accumulate(&mut self, loss: &Tensor, weight: f64) -> Result<()> {
        ensure!(
            weight.is_finite() && weight > 0.,
            "invalid microbatch weight"
        );
        // Candle Metal retains cross-encoder fences until an explicit queue drain.
        if loss.device().is_metal() {
            loss.device().synchronize()?;
        }
        let mut grads = loss.backward()?;
        let gradients = self
            .parameters
            .iter()
            .map(|p| {
                grads
                    .remove(&p.var)
                    .with_context(|| format!("missing gradient for {}", p.name))
            })
            .collect::<Result<Vec<_>>>()?;
        self.add_gradients(gradients, weight)
    }
    pub fn accumulate_named(
        &mut self,
        gradients: &BTreeMap<String, Tensor>,
        weight: f64,
    ) -> Result<()> {
        ensure!(
            weight.is_finite() && weight > 0.,
            "invalid microbatch weight"
        );
        ensure!(
            gradients.len() == self.parameters.len(),
            "expected {} named gradients, got {}",
            self.parameters.len(),
            gradients.len()
        );
        let gradients = self
            .parameters
            .iter()
            .map(|p| {
                let g = gradients
                    .get(&p.name)
                    .with_context(|| format!("missing gradient for {}", p.name))?;
                ensure!(
                    g.dims() == p.var.dims(),
                    "gradient shape mismatch for {}",
                    p.name
                );
                ensure!(
                    g.dtype() == p.var.dtype(),
                    "gradient dtype mismatch for {}",
                    p.name
                );
                ensure!(
                    g.device().same_device(p.var.device()),
                    "gradient device mismatch for {}",
                    p.name
                );
                Ok(g.clone())
            })
            .collect::<Result<Vec<_>>>()?;
        self.add_gradients(gradients, weight)
    }
    fn add_gradients(&mut self, gradients: Vec<Tensor>, weight: f64) -> Result<()> {
        let next = self
            .parameters
            .iter()
            .zip(gradients)
            .map(|(p, g)| {
                let g = (g.detach() * weight)?;
                match &p.grad {
                    Some(old) => old + g,
                    None => Ok(g),
                }
            })
            .collect::<candle_core::Result<Vec<_>>>()?;
        let device = self.parameters[0].var.device();
        if device.is_metal() {
            device.synchronize()?;
        }
        for (p, g) in self.parameters.iter_mut().zip(next) {
            p.grad = Some(g);
        }
        Ok(())
    }
    pub(crate) fn discard_accumulated(&mut self) {
        for p in &mut self.parameters {
            p.grad = None;
        }
    }
    pub fn apply_accumulated(&mut self) -> Result<Tensor> {
        let sums = self
            .parameters
            .iter()
            .map(|p| {
                p.grad
                    .as_ref()
                    .context("no accumulated gradients")?
                    .sqr()?
                    .sum_all()
                    .map_err(Into::into)
            })
            .collect::<Result<Vec<_>>>()?;
        let norm = Tensor::stack(&sums, 0)?.sum_all()?.sqrt()?;
        let divisor = (&norm + 1e-6)?.maximum(1.)?;
        let next = self
            .step
            .checked_add(1)
            .context("optimizer step overflow")?;
        let bias1 = 1. - 0.9f64.powf(next as f64);
        let bias2 = 1. - self.beta2.powf(next as f64);
        for p in &mut self.parameters {
            let mut g = p
                .grad
                .take()
                .context("missing accumulated gradient")?
                .broadcast_div(&divisor)?;
            if let Some(c) = self.clip {
                g = g.clamp(-c, c)?;
            }
            let old = p.var.detach();
            let new = match &mut p.moments {
                Moments::Adam { first, second } => {
                    *first = ((&*first * 0.9)? + (&g * 0.1)?)?;
                    *second = ((&*second * self.beta2)? + (g.sqr()? * (1. - self.beta2))?)?;
                    let denom = ((&*second / bias2)?.sqrt()? + 1e-8)?;
                    (old - ((&*first / &denom)? * (self.lr / bias1))?)?
                }
                Moments::Muon { momentum } => {
                    *momentum = ((&*momentum * 0.95)? + (&g * 0.05)?)?;
                    let direction = orthogonalize(&((&g * 0.05)? + (&*momentum * 0.95)?)?)?;
                    let (rows, cols) = g.dims2()?;
                    let rate = self.lr * 0.2 * (rows.max(cols) as f64).sqrt();
                    ((old * (1. - self.lr * 0.1))? - (direction * rate)?)?
                }
            };
            p.var.set(&new)?;
        }
        self.step = next;
        Ok(norm)
    }
    pub fn step(&mut self, loss: &Tensor) -> Result<Tensor> {
        self.accumulate(loss, 1.)?;
        self.apply_accumulated()
    }
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        ensure!(
            self.parameters.iter().all(|p| p.grad.is_none()),
            "checkpoint between complete optimizer steps"
        );
        let mut map = HashMap::new();
        map.insert(
            "step".to_owned(),
            Tensor::new(i64::try_from(self.step)?, &Device::Cpu)?,
        );
        map.insert("lr".to_owned(), Tensor::new(self.lr, &Device::Cpu)?);
        for p in &self.parameters {
            match &p.moments {
                Moments::Adam { first, second } => {
                    map.insert(format!("{}.m", p.name), first.clone());
                    map.insert(format!("{}.v", p.name), second.clone());
                }
                Moments::Muon { momentum } => {
                    map.insert(format!("{}.momentum", p.name), momentum.clone());
                }
            }
        }
        Ok(candle_core::safetensors::save(&map, path)?)
    }
    pub fn load(&mut self, path: impl AsRef<Path>) -> Result<()> {
        let mut map = candle_core::safetensors::load(path, &Device::Cpu)?;
        let step = u64::try_from(
            map.remove("step")
                .context("missing step")?
                .to_scalar::<i64>()?,
        )?;
        let lr = map.remove("lr").context("missing lr")?.to_scalar::<f64>()?;
        ensure!(lr.is_finite() && lr >= 0., "invalid saved learning rate");
        let mut states = Vec::new();
        for p in &self.parameters {
            let mut get = |suffix: &str| -> Result<Tensor> {
                let name = format!("{}.{suffix}", p.name);
                let value = map
                    .remove(&name)
                    .with_context(|| format!("missing {name}"))?;
                ensure!(
                    value.dims() == p.var.dims() && value.dtype() == p.var.dtype(),
                    "invalid tensor {name}"
                );
                Ok(value.to_device(p.var.device())?)
            };
            states.push(match p.moments {
                Moments::Adam { .. } => Moments::Adam {
                    first: get("m")?,
                    second: get("v")?,
                },
                Moments::Muon { .. } => Moments::Muon {
                    momentum: get("momentum")?,
                },
            });
        }
        ensure!(map.is_empty(), "unexpected optimizer tensor");
        self.step = step;
        self.lr = lr;
        for (p, state) in self.parameters.iter_mut().zip(states) {
            p.moments = state;
            p.grad = None;
        }
        Ok(())
    }
}
