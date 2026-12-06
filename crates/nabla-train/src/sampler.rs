use crate::probe_random::ProbeRandom;
use anyhow::{Result, ensure};
use burn::tensor::Device;
use nabla_mimic::Clip;
use nabla_random::{Key, Keys};
use serde::{Deserialize, Serialize};

const BIN: usize = 50;
pub const PROBE_STEPS: usize = 750;

#[derive(Serialize, Deserialize)]
pub struct Sampler {
    stat: Vec<f32>,
    past: Vec<f32>,
    failures: Vec<f64>,
}

impl Sampler {
    pub fn new(valid: &[bool]) -> Result<Self> {
        let counts = counts(valid);
        let bins = counts.iter().filter(|&&n| n > 0).count();
        ensure!(bins > 0, "no valid reset frames");
        Ok(Self {
            past: counts
                .iter()
                .map(|&n| if n == 0 { 0. } else { 1. / bins as f32 })
                .collect(),
            stat: vec![1.; counts.len()],
            failures: vec![0.; counts.len()],
        })
    }

    fn weights(&self, counts: &[usize]) -> Vec<f32> {
        let max_logit = self
            .stat
            .iter()
            .zip(counts)
            .filter(|(_, n)| **n > 0)
            .map(|(&v, _)| -25. * v)
            .fold(f32::NEG_INFINITY, f32::max);
        let mut weights: Vec<_> = self
            .stat
            .iter()
            .zip(counts)
            .map(|(&v, &n)| {
                if n > 0 {
                    (-25. * v - max_logit).exp()
                } else {
                    0.
                }
            })
            .collect();
        let sum = weights.iter().map(|&v| f64::from(v)).sum::<f64>() as f32;
        for w in &mut weights {
            *w /= sum;
        }
        let valid_mass = weights.iter().map(|&v| f64::from(v)).sum::<f64>() as f32;
        for w in &mut weights {
            *w /= valid_mass;
        }
        weights
    }

    pub fn draw(&self, valid: &[bool], size: usize, key: Key, device: &Device) -> Result<Vec<u32>> {
        let counts = counts(valid);
        ensure!(
            self.stat.len() == counts.len(),
            "checkpoint sampler and references differ"
        );
        let weights = self.weights(&counts);
        let uniform = 1. / counts.iter().filter(|&&n| n > 0).count() as f32;
        let past_sum = self.past.iter().map(|&v| f64::from(v)).sum::<f64>() as f32;
        let focus_sum: f64 = self
            .failures
            .iter()
            .zip(&counts)
            .filter(|(_, n)| **n > 0)
            .map(|(&v, _)| v)
            .sum();
        let mut cumulative: Vec<_> = valid
            .iter()
            .enumerate()
            .map(|(i, &ok)| {
                if !ok {
                    return 0.;
                }
                let b = i / BIN;
                let count = counts[b] as f32;
                let base = 0.5 * (uniform / count)
                    + 0.4 * (weights[b] / count)
                    + 0.1 * ((self.past[b] / past_sum) / count);
                if focus_sum > 0. {
                    0.85 * base + 0.15 * (self.failures[b] / focus_sum / f64::from(count)) as f32
                } else {
                    base
                }
            })
            .collect();
        cumulative_sum(&mut cumulative);
        let sum = *cumulative.last().context("empty reset distribution")?;
        ensure!(sum.is_finite() && sum > 0., "invalid reset distribution");
        Keys::root(key, device)
            .uniform(size)?
            .try_into_data()?
            .try_into_vec::<f32>()?
            .into_iter()
            .map(|unit| {
                let threshold = (1.0 - unit) * sum;
                Ok(u32::try_from(
                    cumulative.partition_point(|&p| p < threshold),
                )?)
            })
            .collect()
    }

    pub fn update(&mut self, frames: &[u32], returns: &[f32], valid: &[bool]) -> Result<()> {
        ensure!(
            frames.len() == returns.len(),
            "one return required per visited frame"
        );
        let mut sum = vec![0.; self.stat.len()];
        let mut visits = vec![0_u32; self.stat.len()];
        for (&frame, &r) in frames.iter().zip(returns) {
            let idx = usize::try_from(frame)?;
            ensure!(
                idx < valid.len() && r.is_finite(),
                "invalid sampler observation"
            );
            sum[idx / BIN] += r;
            visits[idx / BIN] += 1;
        }
        for ((v, s), n) in self.stat.iter_mut().zip(sum).zip(visits) {
            if n > 0 {
                *v = 0.9 * *v + 0.1 * s / n as f32;
            }
        }
        for (p, w) in self.weights(&counts(valid)).into_iter().zip(&mut self.past) {
            *w = 0.995 * *w + 0.005 * p;
        }
        Ok(())
    }

    pub fn record_probes(
        &mut self,
        probes: &[(u32, u32)],
        steps: &[u32],
        fell: &[bool],
    ) -> Result<()> {
        ensure!(
            probes.len() == steps.len() && steps.len() == fell.len(),
            "invalid probe report"
        );
        for weight in &mut self.failures {
            *weight *= 0.7;
        }
        for ((&(start, first), &alive), &fall) in probes.iter().zip(steps).zip(fell) {
            if !fall {
                continue;
            }
            let end = usize::try_from(start.checked_add(alive).context("probe frame overflow")?)?;
            let first = usize::try_from(first)?;
            let mut previous = None;
            for k in 0..10 {
                let bin = end.saturating_sub(k * BIN).max(first) / BIN;
                if previous != Some(bin) {
                    if let Some(w) = self.failures.get_mut(bin) {
                        *w += 1.;
                    }
                    previous = Some(bin);
                }
            }
        }
        Ok(())
    }
}

use anyhow::Context;

fn counts(valid: &[bool]) -> Vec<usize> {
    valid
        .chunks(BIN)
        .map(|chunk| chunk.iter().filter(|&&ok| ok).count())
        .collect()
}

// XLA's float32 cumulative sum on the reference CPU uses 16-wide windows.
// The sum at a choice boundary can move a reset by a whole frame.
fn cumulative_sum(values: &mut [f32]) {
    const WIDTH: usize = 16;
    for block in values.chunks_mut(WIDTH) {
        let mut sum = 0.;
        for v in block {
            sum += *v;
            *v = sum;
        }
    }
    if values.len() > WIDTH {
        let mut offsets: Vec<_> = values
            .as_chunks::<WIDTH>()
            .0
            .iter()
            .map(|c| c[WIDTH - 1])
            .collect();
        cumulative_sum(&mut offsets);
        for (block, offset) in values.chunks_mut(WIDTH).skip(1).zip(offsets) {
            for v in block {
                *v += offset;
            }
        }
    }
}

pub struct ProbeSchedule {
    tiles: Vec<(u32, u32)>,
    rng: ProbeRandom,
}

impl ProbeSchedule {
    pub fn new(clips: &[Clip], seed: u64) -> Result<Self> {
        let mut tiles = Vec::new();
        for c in clips {
            let last = c
                .start
                .checked_add(c.frames)
                .and_then(|end| end.checked_sub(1))
                .context("invalid clip extent")?;
            tiles.extend((c.start..last).step_by(300).map(|f| (f, c.start)));
        }
        ensure!(!tiles.is_empty(), "no probe tiles");
        ensure!(u32::try_from(tiles.len()).is_ok(), "too many probe tiles");
        let mut rng = ProbeRandom::new(u128::from(seed) + 77);
        rng.shuffle(&mut tiles.clone());
        Ok(Self { tiles, rng })
    }

    pub fn draw(&mut self, n: usize) -> Vec<(u32, u32)> {
        let mut tiles = self.tiles.clone();
        self.rng.shuffle(&mut tiles);
        tiles
            .iter()
            .cycle()
            .take(n)
            .map(|&(tile, first)| (tile.saturating_sub(self.rng.lead()).max(first), first))
            .collect()
    }
}
