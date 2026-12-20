use crate::checkpoint::{pack_vector, vector_from_tensors};
use crate::probe_random::ProbeRandom;
use crate::{Error, Result};
use burn::store::burn_pack::Tensor as PackTensor;
use burn::tensor::Device;
use std::collections::BTreeMap;
use surprise_mimic::motion::Clip;
use surprise_random::{Key, Keys};

const BIN: usize = 50;
/// Number of 50 Hz frames grouped into each 1-second adaptive sampler bin.
pub const SAMPLER_BIN_FRAMES: usize = BIN;
pub const PROBE_TILE: u32 = 300;
pub const PROBE_STEPS: usize = 750;

pub struct Sampler {
    stat: Vec<f32>,
    past: Vec<f32>,
    failures: Vec<f64>,
    prior: Option<Vec<f32>>,
}

impl Sampler {
    pub fn new(valid: &[bool]) -> Result<Self> {
        Self::with_mirror(valid, false)
    }

    /// Constructs a [`Sampler`] with either `num_bins` (`mirrored == false`) or `2 * num_bins`
    /// (`mirrored == true`, tracking original and sagittal-mirrored failure rates independently).
    pub fn with_mirror(valid: &[bool], mirrored: bool) -> Result<Self> {
        Self::with_options(valid, mirrored, None)
    }

    /// Constructs a [`Sampler`] with optional sagittal mirroring (`2 * num_bins`) and optional
    /// per-bin prior weights (`len == num_bins`, e.g. from [`MotionSamplingCfg`]).
    pub fn with_options(
        valid: &[bool],
        mirrored: bool,
        base_prior: Option<&[f32]>,
    ) -> Result<Self> {
        let base_counts = counts(valid);
        let counts = if mirrored {
            let mut doubled = Vec::with_capacity(base_counts.len() * 2);
            doubled.extend_from_slice(&base_counts);
            doubled.extend_from_slice(&base_counts);
            doubled
        } else {
            base_counts
        };
        let bins = counts.iter().filter(|&&n| n > 0).count();
        if bins == 0 {
            return Err(Error::Invalid("no valid reset frames".into()));
        }
        let mut sampler = Self {
            past: counts
                .iter()
                .map(|&n| if n == 0 { 0. } else { 1. / bins as f32 })
                .collect(),
            stat: vec![1.; counts.len()],
            failures: Vec::new(),
            prior: None,
        };
        if let Some(p) = base_prior {
            sampler.set_prior(Some(p), valid)?;
            if let Some(resolved) = &sampler.prior {
                sampler.past = resolved.clone();
            }
        }
        Ok(sampler)
    }

    /// Attaches (or clears) a per-bin prior distribution (`len == num_bins`) derived from the
    /// task's `MotionSamplingCfg`. When the sampler is mirrored (`2 * num_bins`), splits the prior
    /// 50/50 across original and mirrored halves.
    pub fn set_prior(&mut self, base_prior: Option<&[f32]>, valid: &[bool]) -> Result<()> {
        let Some(raw) = base_prior else {
            self.prior = None;
            return Ok(());
        };
        let base_counts = counts(valid);
        let base_bins = base_counts.len();
        if raw.len() != base_bins {
            return Err(Error::Invalid(format!(
                "sampling prior bin count {} does not match library bin count {base_bins}",
                raw.len()
            )));
        }
        if raw.iter().any(|p| !p.is_finite() || *p < 0.0) {
            return Err(Error::Invalid(
                "sampling prior weights must be finite and non-negative".into(),
            ));
        }
        let masked: Vec<f64> = raw
            .iter()
            .zip(&base_counts)
            .map(|(&p, &c)| if c > 0 { f64::from(p) } else { 0.0 })
            .collect();
        let sum: f64 = masked.iter().sum();
        if !sum.is_finite() || sum <= 0.0 {
            return Err(Error::Invalid(
                "sampling prior assigns zero mass to all valid bins".into(),
            ));
        }
        let norm: Vec<f32> = masked.into_iter().map(|p| (p / sum) as f32).collect();
        if self.stat.len() == base_bins {
            self.prior = Some(norm);
            Ok(())
        } else if self.stat.len() == base_bins * 2 {
            let mut doubled = Vec::with_capacity(base_bins * 2);
            doubled.extend(norm.iter().map(|&p| 0.5 * p));
            doubled.extend(norm.iter().map(|&p| 0.5 * p));
            self.prior = Some(doubled);
            Ok(())
        } else {
            Err(Error::Checkpoint(
                "checkpoint sampler and references differ".into(),
            ))
        }
    }

    /// Expands a legacy single-side (`num_bins`) sampler in-place to `2 * num_bins` so a
    /// non-mirrored checkpoint can resume cleanly with runtime mirroring enabled.
    pub fn expand_for_mirror(&mut self, valid: &[bool]) -> Result<()> {
        let base_bins = counts(valid).len();
        if self.stat.len() == base_bins * 2 {
            return Ok(());
        }
        if self.stat.len() != base_bins {
            return Err(Error::Checkpoint(
                "checkpoint sampler and references differ".into(),
            ));
        }
        let stat_copy = self.stat.clone();
        self.stat.extend_from_slice(&stat_copy);
        for p in &mut self.past {
            *p *= 0.5;
        }
        let past_copy = self.past.clone();
        self.past.extend_from_slice(&past_copy);
        if !self.failures.is_empty() {
            let fail_copy = self.failures.clone();
            self.failures.extend_from_slice(&fail_copy);
        }
        if let Some(p) = &mut self.prior
            && p.len() == base_bins
        {
            for v in p.iter_mut() {
                *v *= 0.5;
            }
            let copy = p.clone();
            p.extend_from_slice(&copy);
        }
        Ok(())
    }

    /// True when this sampler maintains separate `2 * num_bins` statistics for original and
    /// mirrored sides of `valid`.
    #[must_use]
    pub fn is_mirrored(&self, valid: &[bool]) -> bool {
        let base_bins = counts(valid).len();
        base_bins > 0 && self.stat.len() == base_bins * 2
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
            prior: None,
        })
    }

    fn weights(&self, counts: &[usize]) -> Vec<f32> {
        let prior = self.prior.as_deref().filter(|p| p.len() == counts.len());
        let max_logit = self
            .stat
            .iter()
            .enumerate()
            .filter(|&(b, _)| counts[b] > 0 && prior.is_none_or(|p| p[b] > 0.0))
            .map(|(_, &v)| -25. * v)
            .fold(f32::NEG_INFINITY, f32::max);
        let mut weights: Vec<_> = self
            .stat
            .iter()
            .enumerate()
            .map(|(b, &v)| {
                let p = prior.map_or(1.0, |ps| ps[b]);
                if counts[b] > 0 && p > 0.0 {
                    p * (-25. * v - max_logit).exp()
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
        let prior = self.prior.as_deref().filter(|p| p.len() == counts.len());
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
                let prior_b = prior.map_or(uniform, |ps| ps[b]);
                let base = 0.5 * (prior_b / count)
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

    /// Draws `(frames, mirrored)` reset samples. When this sampler is single-side (`num_bins`),
    /// returns `mirrored = vec![false; size]` and matches [`Self::draw`] bit-for-bit. When
    /// mirrored (`2 * num_bins`), draws across both original and mirrored sides with independent
    /// per-side return/failure statistics.
    pub fn draw_with_mirror(
        &self,
        valid: &[bool],
        size: usize,
        key: Key,
        device: &Device,
    ) -> Result<(Vec<u32>, Vec<bool>)> {
        let base_counts = counts(valid);
        let base_bins = base_counts.len();
        if self.stat.len() == base_bins {
            let frames = self.draw(valid, size, key, device)?;
            return Ok((frames, vec![false; size]));
        }
        if self.stat.len() != base_bins * 2 {
            return Err(Error::Checkpoint(
                "checkpoint sampler and references differ".into(),
            ));
        }
        let mut double_counts = Vec::with_capacity(base_bins * 2);
        double_counts.extend_from_slice(&base_counts);
        double_counts.extend_from_slice(&base_counts);

        let weights = self.weights(&double_counts);
        let uniform = 1. / double_counts.iter().filter(|&&n| n > 0).count() as f32;
        let prior = self
            .prior
            .as_deref()
            .filter(|p| p.len() == double_counts.len());
        let past_sum = self.past.iter().map(|&v| f64::from(v)).sum::<f64>() as f32;
        let focus_sum: f64 = self
            .failures
            .iter()
            .zip(&double_counts)
            .filter(|(_, n)| **n > 0)
            .map(|(&v, _)| v)
            .sum();

        let len = valid.len();
        let mut cumulative = Vec::with_capacity(len * 2);
        for side in 0..2usize {
            let bin_off = side * base_bins;
            for (i, &ok) in valid.iter().enumerate() {
                if !ok {
                    cumulative.push(0.);
                    continue;
                }
                let b = bin_off + i / BIN;
                let count = double_counts[b] as f32;
                let prior_b = prior.map_or(uniform, |ps| ps[b]);
                let base = 0.5 * (prior_b / count)
                    + 0.4 * (weights[b] / count)
                    + 0.1 * ((self.past[b] / past_sum) / count);
                if focus_sum > 0. {
                    cumulative.push(
                        0.85 * base
                            + 0.15 * (self.failures[b] / focus_sum / f64::from(count)) as f32,
                    );
                } else {
                    cumulative.push(base);
                }
            }
        }
        cumulative_sum(&mut cumulative);
        let sum = *cumulative
            .last()
            .ok_or_else(|| Error::Invalid("empty reset distribution".into()))?;
        if !sum.is_finite() || sum <= 0. {
            return Err(Error::Invalid("invalid reset distribution".into()));
        }
        let mut frames = Vec::with_capacity(size);
        let mut mirrored = Vec::with_capacity(size);
        for unit in Keys::root(key, device)
            .uniform(size)?
            .try_into_data()?
            .try_into_vec::<f32>()?
        {
            let threshold = (1.0 - unit) * sum;
            let idx = cumulative.partition_point(|&p| p < threshold);
            if idx < len {
                frames.push(u32::try_from(idx)?);
                mirrored.push(false);
            } else {
                frames.push(u32::try_from((idx - len).min(len.saturating_sub(1)))?);
                mirrored.push(true);
            }
        }
        Ok((frames, mirrored))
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

    /// Updates per-bin return statistics, routing mirrored samples to the upper `num_bins` half
    /// when this sampler tracks original and mirrored sides independently.
    pub fn update_with_mirror(
        &mut self,
        frames: &[u32],
        mirrored: &[bool],
        returns: &[f32],
        valid: &[bool],
    ) -> Result<()> {
        let base_counts = counts(valid);
        let base_bins = base_counts.len();
        if self.stat.len() == base_bins {
            return self.update(frames, returns, valid);
        }
        if self.stat.len() != base_bins * 2 {
            return Err(Error::Checkpoint(
                "checkpoint sampler and references differ".into(),
            ));
        }
        if frames.len() != returns.len() || frames.len() != mirrored.len() {
            return Err(Error::Invalid(
                "one return and mirror flag required per visited frame".into(),
            ));
        }
        let mut sum = vec![0.; self.stat.len()];
        let mut visits = vec![0_u32; self.stat.len()];
        for ((&frame, &is_mir), &r) in frames.iter().zip(mirrored).zip(returns) {
            let idx = usize::try_from(frame)?;
            if idx >= valid.len() || !r.is_finite() {
                return Err(Error::Invalid("invalid sampler observation".into()));
            }
            let bin = if is_mir {
                base_bins + idx / BIN
            } else {
                idx / BIN
            };
            sum[bin] += r;
            visits[bin] += 1;
        }
        for ((v, s), n) in self.stat.iter_mut().zip(sum).zip(visits) {
            if n > 0 {
                *v = 0.9 * *v + 0.1 * s / n as f32;
            }
        }
        let mut double_counts = Vec::with_capacity(base_bins * 2);
        double_counts.extend_from_slice(&base_counts);
        double_counts.extend_from_slice(&base_counts);
        for (p, w) in self.weights(&double_counts).into_iter().zip(&mut self.past) {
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
        self.record_probe_iter(
            probes.iter().map(|&(s, c)| (s, c, false)),
            steps,
            fell,
            None,
        )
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
        self.record_probe_iter(
            probes.iter().map(|p| (p.start, p.clip_start, p.mirrored)),
            steps,
            fell,
            None,
        )
    }

    /// Records probe failures while routing `probe.mirrored == true` into the upper `num_bins`
    /// half whenever this sampler maintains mirrored statistics (`2 * num_bins`).
    pub fn record_probe_starts_with_mirror(
        &mut self,
        probes: &[ProbeStart],
        steps: &[u32],
        fell: &[bool],
        valid: &[bool],
    ) -> Result<()> {
        if probes.len() != steps.len() || steps.len() != fell.len() {
            return Err(Error::Invalid("invalid probe report".into()));
        }
        let mirror_offset = self.is_mirrored(valid).then(|| counts(valid).len());
        self.record_probe_iter(
            probes.iter().map(|p| (p.start, p.clip_start, p.mirrored)),
            steps,
            fell,
            mirror_offset,
        )
    }

    fn record_probe_iter<I>(
        &mut self,
        probes: I,
        steps: &[u32],
        fell: &[bool],
        mirror_bin_offset: Option<usize>,
    ) -> Result<()>
    where
        I: IntoIterator<Item = (u32, u32, bool)>,
    {
        self.failures.resize(self.stat.len(), 0.);
        for weight in &mut self.failures {
            *weight *= 0.7;
        }
        for (((start, first, is_mir), &alive), &fall) in probes.into_iter().zip(steps).zip(fell) {
            if !fall {
                continue;
            }
            let end = usize::try_from(
                start
                    .checked_add(alive)
                    .ok_or_else(|| Error::Invalid("probe frame overflow".into()))?,
            )?;
            let first = usize::try_from(first)?;
            let bin_off = if is_mir {
                mirror_bin_offset.unwrap_or(0)
            } else {
                0
            };
            let mut previous = None;
            for k in 0..10 {
                let bin = bin_off + end.saturating_sub(k * BIN).max(first) / BIN;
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
    mirrored: bool,
}

/// Drawn probe rollout start frame, clip start bound, per-tile maximum step horizon, and mirror side.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProbeStart {
    pub start: u32,
    pub clip_start: u32,
    pub stop_steps: u32,
    pub mirrored: bool,
}

pub struct ProbeSchedule {
    tiles: Vec<ProbeTile>,
    rng: ProbeRandom,
}

impl ProbeSchedule {
    pub fn new(clips: &[Clip], seed: u64) -> Result<Self> {
        Self::new_mirrored(clips, seed, false)
    }

    /// Constructs a [`ProbeSchedule`] covering original tiles only (`mirror == false`) or both
    /// original and sagittal-mirrored tiles (`mirror == true`).
    pub fn new_mirrored(clips: &[Clip], seed: u64, mirror: bool) -> Result<Self> {
        let mut tiles = Vec::new();
        let sides: &[bool] = if mirror { &[false, true] } else { &[false] };
        for &mirrored in sides {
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
                            mirrored,
                        }),
                );
            }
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
                    mirrored: t.mirrored,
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

    #[test]
    fn mirrored_sampler_tracks_asymmetric_sides_independently() -> Result<()> {
        let valid = vec![true; BIN * 2];
        let mut sampler = Sampler::with_mirror(&valid, true)?;
        assert!(sampler.is_mirrored(&valid));
        assert_eq!(sampler.stat.len(), 4);

        // Initial draw should sample both original and mirrored sides roughly evenly.
        let device = Device::default();
        let (frames, mirrored) = sampler.draw_with_mirror(&valid, 512, Key::seed(7), &device)?;
        assert_eq!(frames.len(), 512);
        let mir_count = mirrored.iter().filter(|&&m| m).count();
        assert!(
            (200..=312).contains(&mir_count),
            "expected ~50% mirrored draws, got {mir_count}/512"
        );

        // Penalize only the mirrored side (low return + probe failures) to simulate asymmetric load.
        sampler.update_with_mirror(
            &[0, 50, 0, 50],
            &[false, false, true, true],
            &[1.0, 1.0, 0.1, 0.1],
            &valid,
        )?;
        assert!(sampler.stat[2] < sampler.stat[0]);
        assert!(sampler.stat[3] < sampler.stat[1]);

        let probe_fail = vec![
            ProbeStart {
                start: 0,
                clip_start: 0,
                stop_steps: 50,
                mirrored: true,
            },
            ProbeStart {
                start: 50,
                clip_start: 0,
                stop_steps: 50,
                mirrored: false,
            },
        ];
        sampler.record_probe_starts_with_mirror(&probe_fail, &[10, 10], &[true, false], &valid)?;
        assert_eq!(sampler.failures[0], 0.0);
        assert!(sampler.failures[2] > 0.0);

        let (_, biased_mir) = sampler.draw_with_mirror(&valid, 512, Key::seed(9), &device)?;
        let biased_count = biased_mir.iter().filter(|&&m| m).count();
        assert!(
            biased_count > 300,
            "expected mirrored side to receive elevated draws after failure, got {biased_count}/512"
        );
        Ok(())
    }

    #[test]
    fn legacy_sampler_expands_cleanly_for_mirror_resume() -> Result<()> {
        let valid = vec![true; BIN * 2];
        let mut sampler = Sampler::new(&valid)?;
        sampler.update(&[0, 55], &[0.4, 0.8], &valid)?;
        sampler.record_probes(&[(0, 0)], &[5], &[true])?;
        let orig_stat = sampler.stat.clone();
        let orig_past = sampler.past.clone();
        let orig_fail = sampler.failures.clone();

        sampler.expand_for_mirror(&valid)?;
        assert!(sampler.is_mirrored(&valid));
        assert_eq!(
            sampler.stat,
            [orig_stat.as_slice(), orig_stat.as_slice()].concat()
        );
        assert_eq!(
            sampler.failures,
            [orig_fail.as_slice(), orig_fail.as_slice()].concat()
        );
        let past_sum: f32 = sampler.past.iter().sum();
        let orig_sum: f32 = orig_past.iter().sum();
        assert!((past_sum - orig_sum).abs() < 1e-6);

        // Idempotent when called a second time.
        let snapshot = (
            sampler.stat.clone(),
            sampler.past.clone(),
            sampler.failures.clone(),
        );
        sampler.expand_for_mirror(&valid)?;
        assert_eq!((sampler.stat, sampler.past, sampler.failures), snapshot);
        Ok(())
    }

    #[test]
    fn mirrored_probe_schedule_covers_both_sides() -> Result<()> {
        let clips = vec![Clip {
            name: "c0".into(),
            start: 0,
            frames: 400,
        }];
        let mut sched = ProbeSchedule::new_mirrored(&clips, 0, true)?;
        assert_eq!(sched.tile_count(), 4);
        let drawn = sched.draw_with_stops(4);
        let orig_n = drawn.iter().filter(|p| !p.mirrored).count();
        let mir_n = drawn.iter().filter(|p| p.mirrored).count();
        assert_eq!(orig_n, 2);
        assert_eq!(mir_n, 2);
        Ok(())
    }

    #[test]
    fn prior_weighted_sampler_honors_heterogeneous_group_ratios_with_mirror() -> Result<()> {
        // 10 bins total: group A = bins 0..8 (80% duration), B = bin 8 (10%), C = bin 9 (10%).
        let valid = vec![true; BIN * 10];
        let mut prior = vec![0.50 / 8.0; 8];
        prior.push(0.30);
        prior.push(0.20);

        let mut sampler = Sampler::with_options(&valid, true, Some(&prior))?;
        let device = Device::default();
        let (frames, mirrored) = sampler.draw_with_mirror(&valid, 4000, Key::seed(11), &device)?;

        let count_group = |lo: u32, hi: u32| {
            frames
                .iter()
                .filter(|&&f| f >= lo * BIN as u32 && f < hi * BIN as u32)
                .count() as f64
                / frames.len() as f64
        };
        let frac_a = count_group(0, 8);
        let frac_b = count_group(8, 9);
        let frac_c = count_group(9, 10);
        assert!((frac_a - 0.50).abs() < 0.04, "expected ~0.50, got {frac_a}");
        assert!((frac_b - 0.30).abs() < 0.04, "expected ~0.30, got {frac_b}");
        assert!((frac_c - 0.20).abs() < 0.04, "expected ~0.20, got {frac_c}");

        let mir_frac = mirrored.iter().filter(|&&m| m).count() as f64 / mirrored.len() as f64;
        assert!(
            (mir_frac - 0.50).abs() < 0.04,
            "expected ~0.50 mirrored, got {mir_frac}"
        );

        // Even when group C (e.g. stand_balance) is easy (return=1.0) and group B is hard (0.1),
        // group C stays anchored above its prior floor (~0.5 * 0.20 = 10%) and never starves.
        let mut upd_frames = Vec::new();
        let mut upd_mir = Vec::new();
        let mut upd_ret = Vec::new();
        for side in [false, true] {
            for b in 0..8u32 {
                upd_frames.push(b * BIN as u32);
                upd_mir.push(side);
                upd_ret.push(0.5);
            }
            upd_frames.push(8 * BIN as u32);
            upd_mir.push(side);
            upd_ret.push(0.1);
            upd_frames.push(9 * BIN as u32);
            upd_mir.push(side);
            upd_ret.push(1.0);
        }
        for _ in 0..10 {
            sampler.update_with_mirror(&upd_frames, &upd_mir, &upd_ret, &valid)?;
        }
        let (post_frames, _) = sampler.draw_with_mirror(&valid, 4000, Key::seed(13), &device)?;
        let post_b = post_frames
            .iter()
            .filter(|&&f| f >= 8 * BIN as u32 && f < 9 * BIN as u32)
            .count() as f64
            / post_frames.len() as f64;
        let post_c = post_frames
            .iter()
            .filter(|&&f| f >= 9 * BIN as u32 && f < 10 * BIN as u32)
            .count() as f64
            / post_frames.len() as f64;
        assert!(
            post_b > 0.45,
            "expected hard group B to be boosted above prior 0.30, got {post_b}"
        );
        assert!(
            post_c > 0.08,
            "expected easy group C to keep non-starved prior floor (~0.10), got {post_c}"
        );
        Ok(())
    }
}
