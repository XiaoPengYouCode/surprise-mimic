use crate::replay::End;
use rand::Rng;
use std::collections::BTreeMap;

#[derive(serde::Serialize, serde::Deserialize)]
pub struct ReturnSampler {
    frames: usize,
    value: Vec<f64>,
    count: Vec<usize>,
    effort: Vec<f64>,
    cdf: Vec<f64>,
    #[serde(skip)]
    window: Vec<Record>,
}
struct Record {
    frame: Vec<usize>,
    reward: Vec<f32>,
    ending: Vec<End>,
}
const GAMMA: f64 = 0.99;
const MAX_RETURN: f64 = 0.1 / (1. - GAMMA);

impl ReturnSampler {
    pub fn new(frames: usize) -> Self {
        let bins = frames / 50 + 1;
        Self {
            frames,
            value: vec![MAX_RETURN; bins],
            count: vec![0; bins],
            effort: vec![0.; bins],
            cdf: (1..=bins).map(|i| i as f64 / bins as f64).collect(),
            window: Vec::with_capacity(20),
        }
    }
    pub fn matches_corpus(&self, frames: usize) -> bool {
        self.frames == frames
            && self.value.len() == frames / 50 + 1
            && self.count.len() == self.value.len()
            && self.effort.len() == self.value.len()
            && self.cdf.len() == self.value.len()
    }
    pub fn draw(&self, rng: &mut impl Rng) -> usize {
        let bins = self.value.len();
        let u = rng.random::<f64>();
        let i = self.cdf.partition_point(|&p| p <= u).min(bins - 1);
        let lo = i * (self.frames - 1) / bins;
        let hi = (i + 1) * (self.frames - 1) / bins;
        rng.random_range(lo..hi.max(lo + 1))
    }
    fn bin(&self, frame: usize) -> usize {
        frame * self.value.len() / self.frames
    }
    pub fn record(&mut self, frame: &[usize], reward: Vec<f32>, ending: &[End]) {
        self.window.push(Record {
            frame: frame.to_vec(),
            reward,
            ending: ending.to_vec(),
        });
        if self.window.len() < 20 {
            return;
        }
        let mean = self.value.iter().sum::<f64>() / self.value.len() as f64;
        let mut grouped = BTreeMap::<(usize, usize, usize), (f64, usize)>::new();
        let last = &self.window[self.window.len() - 1];
        for env in 0..frame.len() {
            let mut v = self.value[self.bin((last.frame[env] + 1).min(self.frames - 1))];
            let mut episode = 0;
            for rec in self.window.iter().rev() {
                if rec.ending[env] != End::Continue {
                    episode += 1;
                    v = match rec.ending[env] {
                        End::Terminated => 0.,
                        End::Clip => mean,
                        End::Timeout => {
                            self.value[self.bin((rec.frame[env] + 1).min(self.frames - 1))]
                        }
                        End::Continue => unreachable!(),
                    };
                }
                v = f64::from(rec.reward[env]) + GAMMA * v;
                let entry = grouped
                    .entry((self.bin(rec.frame[env]), env, episode))
                    .or_default();
                entry.0 += v;
                entry.1 += 1;
            }
        }
        let mut sums = BTreeMap::<usize, (f64, usize)>::new();
        for ((i, _, _), (s, n)) in grouped {
            let entry = sums.entry(i).or_default();
            entry.0 += s / n as f64;
            entry.1 += 1;
        }
        for (i, (s, n)) in sums {
            self.count[i] = self.count[i].min(256) + n;
            self.value[i] += (s - n as f64 * self.value[i]) / self.count[i] as f64;
        }
        let min = self.value.iter().copied().fold(f64::INFINITY, f64::min);
        let focus: Vec<_> = self
            .value
            .iter()
            .map(|v| (-25. * (v - min) / MAX_RETURN).exp())
            .collect();
        let z = focus.iter().sum::<f64>();
        for (e, f) in self.effort.iter_mut().zip(&focus) {
            *e += (f / z).powi(2);
        }
        let total = self.effort.iter().sum::<f64>();
        let mut cumulative = 0.;
        for ((i, p), f) in self.cdf.iter_mut().enumerate().zip(focus) {
            cumulative +=
                0.5 / self.value.len() as f64 + 0.4 * f / z + 0.1 * self.effort[i] / total;
            *p = cumulative;
        }
        self.window.clear();
    }
}
