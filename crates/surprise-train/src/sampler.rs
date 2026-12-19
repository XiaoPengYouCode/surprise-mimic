use crate::checkpoint::{pack_vector, vector_from_tensors};
use crate::probe_random::ProbeRandom;
use crate::{Error, Result};
use burn::store::burn_pack::Tensor as PackTensor;
use burn::tensor::Device;
use std::collections::BTreeMap;
use surprise_mimic::motion::Clip;
use surprise_random::{Key, Keys};

const BIN: usize = 50;
pub const PROBE_TILE: u32 = 300;
pub const PROBE_STEPS: usize = 750;

pub struct Sampler {
    stat: Vec<f32>,
    past: Vec<f32>,
    failures: Vec<f64>,
}

impl Sampler {
    pub fn new(valid: &[bool]) -> Result<Self> {
        let counts = counts(valid);
        let bins = counts.iter().filter(|&&n| n > 0).count();
        if bins == 0 {
            return Err(Error::Invalid("no valid reset frames".into()));
        }
        Ok(Self {
            past: counts
                .iter()
                .map(|&n| if n == 0 { 0. } else { 1. / bins as f32 })
                .collect(),
            stat: vec![1.; counts.len()],
            failures: Vec::new(),
        })
    }

    pub fn checkpoint_tensors(&self) -> Vec<PackTensor> {
        let mut tensors = vec![
            pack_vector("sampler.stat", self.stat.clone()),
            pack_vector("sampler.past", self.past.clone()),
        ];
        if !self.failures.is_empty() {
            tensors.push(pack_vector("sampler.failures", self.failures.clone()));
        }
        tensors
    }

    pub fn from_tensors(tensors: &BTreeMap<String, PackTensor>) -> Result<Self> {
        let stat: Vec<f32> = vector_from_tensors(tensors, "sampler.stat")?;
        let past: Vec<f32> = vector_from_tensors(tensors, "sampler.past")?;
        if stat.len() != past.len() {
            return Err(Error::Checkpoint("inconsistent sampler bin counts".into()));
        }
        let failures = if tensors.contains_key("sampler.failures") {
            let failures: Vec<f64> = vector_from_tensors(tensors, "sampler.failures")?;
            if failures.len() != stat.len() {
                return Err(Error::Checkpoint("inconsistent sampler bin counts".into()));
            }
            if failures.iter().any(|w| !w.is_finite() || *w < 0.) {
                return Err(Error::Checkpoint("invalid sampler failure weights".into()));
            }
            failures
        } else {
            Vec::new()
        };
        Ok(Self {
            stat,
            past,
            failures,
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
        if self.stat.len() != counts.len() {
            return Err(Error::Checkpoint(
                "checkpoint sampler and references differ".into(),
            ));
        }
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
        let sum = *cumulative
            .last()
            .ok_or_else(|| Error::Invalid("empty reset distribution".into()))?;
        if !sum.is_finite() || sum <= 0. {
            return Err(Error::Invalid("invalid reset distribution".into()));
        }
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
        if frames.len() != returns.len() {
            return Err(Error::Invalid(
                "one return required per visited frame".into(),
            ));
        }
        let mut sum = vec![0.; self.stat.len()];
        let mut visits = vec![0_u32; self.stat.len()];
        for (&frame, &r) in frames.iter().zip(returns) {
            let idx = usize::try_from(frame)?;
            if idx >= valid.len() || !r.is_finite() {
                return Err(Error::Invalid("invalid sampler observation".into()));
            }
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
        if probes.len() != steps.len() || steps.len() != fell.len() {
            return Err(Error::Invalid("invalid probe report".into()));
        }
        self.record_probe_iter(probes.iter().copied(), steps, fell)
    }

    pub fn record_probe_starts(
        &mut self,
        probes: &[ProbeStart],
        steps: &[u32],
        fell: &[bool],
    ) -> Result<()> {
        if probes.len() != steps.len() || steps.len() != fell.len() {
            return Err(Error::Invalid("invalid probe report".into()));
        }
        self.record_probe_iter(probes.iter().map(|p| (p.start, p.clip_start)), steps, fell)
    }

    fn record_probe_iter<I>(&mut self, probes: I, steps: &[u32], fell: &[bool]) -> Result<()>
    where
        I: IntoIterator<Item = (u32, u32)>,
    {
        self.failures.resize(self.stat.len(), 0.);
        for weight in &mut self.failures {
            *weight *= 0.7;
        }
        for (((start, first), &alive), &fall) in probes.into_iter().zip(steps).zip(fell) {
            if !fall {
                continue;
            }
            let end = usize::try_from(
                start
                    .checked_add(alive)
                    .ok_or_else(|| Error::Invalid("probe frame overflow".into()))?,
            )?;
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ProbeTile {
    tile: u32,
    clip_start: u32,
    clip_end: u32,
}

/// Drawn probe rollout start frame, clip start bound, and per-tile maximum step horizon.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProbeStart {
    pub start: u32,
    pub clip_start: u32,
    pub stop_steps: u32,
}

pub struct ProbeSchedule {
    tiles: Vec<ProbeTile>,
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
                .ok_or_else(|| Error::Invalid("invalid clip extent".into()))?;
            tiles.extend(
                (c.start..last)
                    .step_by(PROBE_TILE as usize)
                    .map(|f| ProbeTile {
                        tile: f,
                        clip_start: c.start,
                        clip_end: last,
                    }),
            );
        }
        if tiles.is_empty() {
            return Err(Error::Invalid("no probe tiles".into()));
        }
        if u32::try_from(tiles.len()).is_err() {
            return Err(Error::Invalid("too many probe tiles".into()));
        }
        let mut rng = ProbeRandom::new(u128::from(seed) + 77);
        rng.shuffle(&mut tiles.clone());
        Ok(Self { tiles, rng })
    }

    #[must_use]
    pub fn tile_count(&self) -> usize {
        self.tiles.len()
    }

    pub fn draw(&mut self, n: usize) -> Vec<(u32, u32)> {
        self.draw_with_stops(n)
            .into_iter()
            .map(|p| (p.start, p.clip_start))
            .collect()
    }

    pub fn draw_with_stops(&mut self, n: usize) -> Vec<ProbeStart> {
        let mut tiles = self.tiles.clone();
        self.rng.shuffle(&mut tiles);
        let max_steps = u32::try_from(PROBE_STEPS).unwrap_or(u32::MAX);
        tiles
            .iter()
            .cycle()
            .take(n)
            .map(|t| {
                let start = t.tile.saturating_sub(self.rng.lead()).max(t.clip_start);
                let stop = t.tile.saturating_add(PROBE_TILE).min(t.clip_end);
                let stop_steps = stop.saturating_sub(start).clamp(1, max_steps);
                ProbeStart {
                    start,
                    clip_start: t.clip_start,
                    stop_steps,
                }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resume_restores_sampler_statistics_and_failures() -> Result<()> {
        let valid = [true; BIN * 2];
        let mut sampler = Sampler::new(&valid)?;
        sampler.update(&[0], &[0.25], &valid)?;
        sampler.record_probes(&[(0, 0)], &[1], &[true])?;

        let dir = tempfile::tempdir()?;
        let path = dir.path().join("training.bpk");
        burn::store::burn_pack::Writer::new(sampler.checkpoint_tensors()).write_to_file(&path)?;
        let checkpoint = surprise_po::Checkpoint::open(path)?;
        let mut resumed = Sampler::from_tensors(&checkpoint.tensors)?;
        assert_eq!(resumed.stat, sampler.stat);
        assert_eq!(resumed.past, sampler.past);
        assert_eq!(resumed.failures, sampler.failures);

        sampler.record_probes(&[(0, 0)], &[1], &[true])?;
        resumed.record_probes(&[(0, 0)], &[1], &[true])?;
        assert_eq!(resumed.failures, sampler.failures);
        Ok(())
    }

    #[test]
    fn resume_accepts_legacy_checkpoint_without_failures() -> Result<()> {
        let valid = [true; BIN * 2];
        let mut sampler = Sampler::new(&valid)?;
        sampler.update(&[0], &[0.25], &valid)?;

        let dir = tempfile::tempdir()?;
        let path = dir.path().join("legacy.bpk");
        burn::store::burn_pack::Writer::new(sampler.checkpoint_tensors()).write_to_file(&path)?;
        let checkpoint = surprise_po::Checkpoint::open(path)?;
        assert!(!checkpoint.tensors.contains_key("sampler.failures"));
        let resumed = Sampler::from_tensors(&checkpoint.tensors)?;
        assert_eq!(resumed.stat, sampler.stat);
        assert_eq!(resumed.past, sampler.past);
        assert!(resumed.failures.is_empty());
        Ok(())
    }

    #[test]
    fn probe_schedule_tile_count_and_dynamic_stop_steps() -> Result<()> {
        let clips = vec![
            Clip {
                name: "short".into(),
                start: 0,
                frames: 120,
            },
            Clip {
                name: "long".into(),
                start: 120,
                frames: 950,
            },
        ];
        let mut sched = ProbeSchedule::new(&clips, 0)?;
        // short: 1 tile (0); long: 4 tiles (120, 420, 720, 1020)
        assert_eq!(sched.tile_count(), 5);

        let drawn = sched.draw_with_stops(sched.tile_count());
        assert_eq!(drawn.len(), 5);
        for p in &drawn {
            assert!(p.stop_steps >= 1);
            assert!(p.stop_steps as usize <= PROBE_STEPS);
            if p.clip_start == 0 {
                assert_eq!(p.start, 0);
                assert_eq!(p.stop_steps, 119);
            } else {
                assert!(p.start >= 120);
                assert!(p.start + p.stop_steps <= 120 + 949);
            }
        }

        let valid = vec![true; 120 + 950];
        let mut s_legacy = Sampler::new(&valid)?;
        let mut s_struct = Sampler::new(&valid)?;
        let legacy_pairs: Vec<(u32, u32)> = drawn.iter().map(|p| (p.start, p.clip_start)).collect();
        let steps = vec![10, 20, 30, 40, 50];
        let fell = vec![true, false, true, false, true];
        s_legacy.record_probes(&legacy_pairs, &steps, &fell)?;
        s_struct.record_probe_starts(&drawn, &steps, &fell)?;
        assert_eq!(s_legacy.failures, s_struct.failures);
        Ok(())
    }
}
