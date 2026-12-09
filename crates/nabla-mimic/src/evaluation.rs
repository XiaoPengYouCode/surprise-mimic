use crate::Result;
use crate::{Clip, TERM_NAMES};
use serde::Serialize;

const N: usize = 8;
const MAX: f64 = 0.1;
const BIN: usize = 500;
const MAGNITUDE: [f64; N] = [0.02, 0.02, 0.02, 0.02, 0.01, 0.01, 0.002, 0.04];

#[derive(Debug, Copy, Clone, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Fall {
    Nonfinite,
    Height,
    Tilt,
    Both,
}
#[derive(Default)]
struct Totals {
    steps: u32,
    terms: [f64; N],
}
impl Totals {
    fn add(&mut self, terms: &[f32; N]) {
        self.steps += 1;
        for (sum, &x) in self.terms.iter_mut().zip(terms) {
            *sum += f64::from(x)
        }
    }
}
struct Recording {
    clip: Clip,
    all: Totals,
    fall: Option<Fall>,
    joint: Vec<f64>,
    joint_abs: Vec<f64>,
}
pub struct Evaluation {
    runs: Vec<Recording>,
    bins: Vec<Totals>,
    joints: usize,
}
#[derive(Serialize)]
pub struct ClipScore {
    pub clip: String,
    pub steps: u32,
    pub reference_steps: u32,
    pub alive_frac: f64,
    pub fall_s: Option<f64>,
    pub cause: Option<Fall>,
    pub normalized_return: f64,
    pub terms: [f64; 6],
}
#[derive(Serialize)]
pub struct Scores {
    pub full_norm_return: f64,
    pub alive_frac: f64,
    pub failed_frac: f64,
    pub failed_clips: usize,
    pub return_per_alive_step: f64,
    pub term_names: [&'static str; N],
    pub term_frac_alive: [f64; N],
    pub bins_s: Vec<u32>,
    pub bins_alive: Vec<u32>,
    pub term_frac_by_bin: Vec<[f64; N]>,
    pub joint_signed_err: Vec<f64>,
    pub joint_abs_err: Vec<f64>,
    pub per_clip: Vec<ClipScore>,
}
impl Evaluation {
    pub fn new(clips: &[Clip]) -> Result<Self> {
        Self::with_joints(clips, crate::JOINTS)
    }

    pub fn with_joints(clips: &[Clip], joints: usize) -> Result<Self> {
        if clips.is_empty() || clips.iter().any(|c| c.frames < 2) {
            return Err(crate::Error::Invalid(
                "evaluation needs clips with at least two frames".into(),
            ));
        }
        Ok(Self {
            runs: clips
                .iter()
                .cloned()
                .map(|clip| Recording {
                    clip,
                    all: Totals::default(),
                    fall: None,
                    joint: vec![0.; joints],
                    joint_abs: vec![0.; joints],
                })
                .collect(),
            bins: Vec::new(),
            joints,
        })
    }
    pub fn record(
        &mut self,
        index: usize,
        terms: [f32; N],
        joint_error: &[f32],
        fall: Option<Fall>,
    ) -> Result<()> {
        if joint_error.len() != self.joints {
            return Err(crate::Error::Invalid(format!(
                "expected {} joint errors, got {}",
                self.joints,
                joint_error.len()
            )));
        }
        let s = self
            .runs
            .get_mut(index)
            .ok_or_else(|| crate::Error::Invalid(format!("unknown evaluation clip {index}")))?;
        if s.fall.is_some() || s.all.steps >= s.clip.frames - 1 {
            return Err(crate::Error::Invalid(format!(
                "{} has already finished",
                s.clip.name
            )));
        }
        let b = s.all.steps as usize / BIN;
        if b >= self.bins.len() {
            self.bins.resize_with(b + 1, Totals::default);
        }
        self.bins[b].add(&terms);
        s.all.add(&terms);
        s.fall = fall;
        for (i, &x) in joint_error.iter().enumerate() {
            s.joint[i] += f64::from(x);
            s.joint_abs[i] += f64::from(x.abs());
        }
        Ok(())
    }
    pub fn finish(self) -> Result<Scores> {
        let mut per_clip = Vec::with_capacity(self.runs.len());
        let mut all = Totals::default();
        let mut signed = vec![0.; self.joints];
        let mut abs = vec![0.; self.joints];
        let count = self.runs.len() as f64;
        for r in self.runs {
            let n = r.all.steps;
            let denom = r.clip.frames - 1;
            if n == 0 || (r.fall.is_none() && n != denom) {
                return Err(crate::Error::Invalid(format!(
                    "incomplete evaluation of {} ({n}/{denom})",
                    r.clip.name
                )));
            }
            let terms = r.all.terms;
            let scaled = std::array::from_fn(|i| terms[i] / f64::from(n) / MAGNITUDE[i]);
            per_clip.push(ClipScore {
                clip: r.clip.name,
                steps: n,
                reference_steps: denom,
                alive_frac: f64::from(n) / f64::from(denom),
                fall_s: r.fall.map(|_| f64::from(n) * 0.02),
                cause: r.fall,
                normalized_return: terms.iter().sum::<f64>() / (f64::from(denom) * MAX),
                terms: scaled,
            });
            all.steps += n;
            for (t, v) in all.terms.iter_mut().zip(terms) {
                *t += v;
            }
            for i in 0..self.joints {
                signed[i] += r.joint[i] / f64::from(n) / count;
                abs[i] += r.joint_abs[i] / f64::from(n) / count;
            }
        }
        let failed = per_clip.iter().filter(|c| c.cause.is_some()).count();
        let fractions =
            |t: &Totals| std::array::from_fn(|i| t.terms[i] / f64::from(t.steps) / MAGNITUDE[i]);
        Ok(Scores {
            full_norm_return: per_clip.iter().map(|c| c.normalized_return).sum::<f64>() / count,
            alive_frac: per_clip.iter().map(|c| c.alive_frac).sum::<f64>() / count,
            failed_frac: failed as f64 / count,
            failed_clips: failed,
            return_per_alive_step: all.terms.iter().sum::<f64>() / f64::from(all.steps) / MAX,
            term_names: TERM_NAMES,
            term_frac_alive: fractions(&all),
            bins_s: (0..u32::try_from(self.bins.len())?)
                .map(|b| b * 10)
                .collect(),
            bins_alive: self.bins.iter().map(|t| t.steps).collect(),
            term_frac_by_bin: self.bins.iter().map(fractions).collect(),
            joint_signed_err: signed,
            joint_abs_err: abs,
            per_clip,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn score_uses_full_clip_denominator_and_includes_the_fall_step() -> Result<()> {
        let clip = Clip {
            name: "example".into(),
            start: 0,
            frames: 11,
        };
        let mut e = Evaluation::new(&[clip])?;
        for k in 0..3 {
            e.record(
                0,
                [0.02, 0.02, 0.02, 0.02, 0.01, 0.01, 0., 0.],
                &[0.; 29],
                (k == 2).then_some(Fall::Height),
            )?;
        }
        let s = e.finish()?;
        assert_eq!(s.failed_clips, 1);
        assert!((s.full_norm_return - 0.3).abs() < 1e-7);
        assert_eq!(s.bins_alive, [3]);
        Ok(())
    }
}
