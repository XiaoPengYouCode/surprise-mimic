use anyhow::{Result, ensure};
use nabla_mimic::Clip;
use rand::{Rng, RngExt, seq::SliceRandom};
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
        let min = self
            .stat
            .iter()
            .zip(counts)
            .filter(|(_, n)| **n > 0)
            .map(|(&v, _)| v)
            .fold(f32::INFINITY, f32::min);
        let mut weights: Vec<_> = self
            .stat
            .iter()
            .zip(counts)
            .map(|(&v, &n)| if n > 0 { (-25. * (v - min)).exp() } else { 0. })
            .collect();
        let sum: f32 = weights.iter().sum();
        for w in &mut weights {
            *w /= sum;
        }
        weights
    }

    pub fn draw(&self, valid: &[bool], size: usize, rng: &mut impl Rng) -> Result<Vec<u32>> {
        let counts = counts(valid);
        ensure!(
            self.stat.len() == counts.len(),
            "checkpoint sampler and references differ"
        );
        let weights = self.weights(&counts);
        let uniform = 1. / counts.iter().filter(|&&n| n > 0).count() as f64;
        let past_sum: f64 = self.past.iter().map(|&v| f64::from(v)).sum();
        let focus_sum: f64 = self
            .failures
            .iter()
            .zip(&counts)
            .filter(|(_, n)| **n > 0)
            .map(|(&v, _)| v)
            .sum();
        let mut cumulative = Vec::with_capacity(valid.len());
        let mut sum = 0.;
        for (i, &ok) in valid.iter().enumerate() {
            if ok {
                let b = i / BIN;
                let base = 0.5 * uniform
                    + 0.4 * f64::from(weights[b])
                    + 0.1 * f64::from(self.past[b]) / past_sum;
                let mass = if focus_sum > 0. {
                    0.85 * base + 0.15 * self.failures[b] / focus_sum
                } else {
                    base
                };
                sum += mass / counts[b] as f64;
            }
            cumulative.push(sum);
        }
        ensure!(sum.is_finite() && sum > 0., "invalid reset distribution");
        (0..size)
            .map(|_| {
                let u = rng.random_range(0.0..sum);
                Ok(u32::try_from(cumulative.partition_point(|&p| p <= u))?)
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

pub fn probe_starts(clips: &[Clip], n: usize, rng: &mut impl Rng) -> Result<Vec<(u32, u32)>> {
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
    tiles.shuffle(rng);
    Ok(tiles
        .iter()
        .cycle()
        .take(n)
        .map(|&(tile, first)| {
            (
                tile.saturating_sub(rng.random_range(200..=450)).max(first),
                first,
            )
        })
        .collect())
}
