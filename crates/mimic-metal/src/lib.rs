#![cfg(target_os = "macos")]

mod executable;
mod graph;
mod model;
mod segment;
mod world;
pub use world::World;

use anyhow::{Context, Result};
use candle_core::{Device, Tensor};
use executable::{Executable, Runtime};
use objc2::rc::autoreleasepool;
use std::collections::BTreeMap;

pub const STEPS: usize = 4;
/// Bindings use model-prefixed checkpoint names. Returned gradients use the checkpoint names.
pub type Weights = BTreeMap<String, Tensor>;

/// The reference window has shape `[4, batch, 10, 71]` and the scaled sensor noise has shape `[4, batch, 93]`.
pub struct SegmentInput {
    pub aux: Tensor,
    pub rep: Tensor,
    pub history: Tensor,
    pub context: Tensor,
    pub windows: Tensor,
    pub noise: Tensor,
}

impl SegmentInput {
    fn get(&self, name: &str) -> Option<&Tensor> {
        match name {
            "aux" => Some(&self.aux),
            "rep" => Some(&self.rep),
            "history" => Some(&self.history),
            "context" => Some(&self.context),
            "windows" => Some(&self.windows),
            "noise" => Some(&self.noise),
            _ => None,
        }
    }
}

/// Four time-major poses, states and actions, plus the final ten-frame sensor history.
pub struct SegmentOutput {
    pub aux: Tensor,
    pub rep: Tensor,
    pub actions: Tensor,
    pub history: Tensor,
}

impl SegmentOutput {
    fn get(&self, name: &str) -> Option<&Tensor> {
        match name {
            "aux" => Some(&self.aux),
            "rep" => Some(&self.rep),
            "actions" => Some(&self.actions),
            "history" => Some(&self.history),
            _ => None,
        }
    }
}

/// Derivatives for the initial state, initial history and named actor parameters.
pub struct SegmentGradient {
    pub aux: Tensor,
    pub rep: Tensor,
    pub history: Tensor,
    pub parameters: Weights,
}

pub struct Segment {
    runtime: Runtime,
    forward: Executable,
    reverse: Executable,
}

impl Segment {
    pub fn new(
        device: &Device,
        coord: &mimic_gencoord::GenCoord,
        batch: usize,
        weights: &Weights,
    ) -> Result<Self> {
        autoreleasepool(|_| {
            let runtime = Runtime::new(device, coord)?;
            let (forward, reverse) = segment::compile(&runtime, coord, weights, batch)?;
            Ok(Self {
                runtime,
                forward,
                reverse,
            })
        })
    }

    pub fn forward(&self, weights: &Weights, input: &SegmentInput) -> Result<SegmentOutput> {
        autoreleasepool(|_| {
            let mut out = self.forward.run(&self.runtime, |name| {
                input.get(name).or_else(|| weights.get(name))
            })?;
            Ok(SegmentOutput {
                aux: out.remove("aux").context("missing segment poses")?,
                rep: out.remove("rep").context("missing segment states")?,
                actions: out.remove("actions").context("missing segment actions")?,
                history: out.remove("history").context("missing segment history")?,
            })
        })
    }

    pub fn reverse(
        &self,
        weights: &Weights,
        input: &SegmentInput,
        cotangent: &SegmentOutput,
    ) -> Result<SegmentGradient> {
        autoreleasepool(|_| {
            let mut out = self.reverse.run(&self.runtime, |name| {
                if let Some(name) = name.strip_prefix("cot.") {
                    cotangent.get(name)
                } else {
                    input.get(name).or_else(|| weights.get(name))
                }
            })?;
            let aux = out.remove("aux").context("missing pose gradient")?;
            let rep = out.remove("rep").context("missing state gradient")?;
            let history = out.remove("history").context("missing history gradient")?;
            let mut parameters = Weights::new();
            for (name, gradient) in out {
                let key = name
                    .strip_prefix("actor.")
                    .context("unexpected segment gradient")?;
                parameters.insert(key.to_owned(), gradient);
            }
            Ok(SegmentGradient {
                aux,
                rep,
                history,
                parameters,
            })
        })
    }
}
