use anyhow::{Result, ensure};
use rand::Rng;
use std::collections::VecDeque;

pub struct Row {
    pub full: Vec<f32>,
    pub previous: Vec<f32>,
    pub action: Vec<f32>,
    pub sensor: Vec<f32>,
    pub frame: Vec<usize>,
    pub ending: Vec<End>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum End {
    Continue,
    Terminated,
    Clip,
    Timeout,
}

pub struct Replay {
    rows: VecDeque<Row>,
    envs: usize,
    capacity: usize,
}

#[derive(Clone, Copy)]
pub struct Index {
    pub time: usize,
    pub env: usize,
}

impl Replay {
    pub fn new(envs: usize, capacity: usize) -> Self {
        Self {
            rows: VecDeque::new(),
            envs,
            capacity,
        }
    }
    pub fn push(&mut self, row: Row) {
        if self.rows.len() == self.capacity {
            self.rows.pop_front();
        }
        self.rows.push_back(row);
    }
    pub fn row(&self, idx: Index) -> &Row {
        &self.rows[idx.time]
    }
    pub fn len(&self) -> usize {
        self.rows.len()
    }
    pub fn starts(&self, count: usize, rng: &mut impl Rng) -> Vec<Index> {
        (0..count)
            .map(|_| Index {
                time: rng.random_range(0..self.len()),
                env: rng.random_range(0..self.envs),
            })
            .collect()
    }
    pub fn windows(&self, length: usize) -> Result<Windows> {
        ensure!(
            length > 0 && self.rows.len() >= length,
            "replay contains too few steps"
        );
        let mut grouped = Vec::new();
        for env in 0..self.envs {
            let mut valid = Vec::new();
            let mut last_end = None;
            for (time, row) in self.rows.iter().enumerate() {
                if time + 1 >= length {
                    let start = time + 1 - length;
                    if last_end.is_none_or(|boundary| boundary < start) {
                        valid.push(start);
                    }
                }
                if row.ending[env] != End::Continue {
                    last_end = Some(time);
                }
            }
            if !valid.is_empty() {
                grouped.push((env, valid));
            }
        }
        ensure!(!grouped.is_empty(), "no in-episode replay windows");
        Ok(Windows(grouped))
    }
    pub fn history(&self, idx: Index) -> [usize; 10] {
        let earliest = idx.time.saturating_sub(9);
        let first = (earliest..idx.time)
            .rev()
            .find(|&time| self.rows[time].ending[idx.env] != End::Continue)
            .map_or(earliest, |time| time + 1);
        std::array::from_fn(|i| idx.time.saturating_sub(9 - i).max(first))
    }
}
pub struct Windows(Vec<(usize, Vec<usize>)>);
impl Windows {
    pub fn draw(&self, count: usize, rng: &mut impl Rng) -> Vec<Index> {
        (0..count)
            .map(|_| {
                let (env, times) = &self.0[rng.random_range(0..self.0.len())];
                Index {
                    env: *env,
                    time: times[rng.random_range(0..times.len())],
                }
            })
            .collect()
    }
}
pub fn feature(values: &[f32], env: usize, width: usize) -> &[f32] {
    &values[env * width..(env + 1) * width]
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn windows_and_histories_respect_boundaries_after_rollover() -> Result<()> {
        let mut r = Replay::new(1, 5);
        for ending in [
            End::Continue,
            End::Continue,
            End::Clip,
            End::Continue,
            End::Continue,
            End::Timeout,
        ] {
            r.push(Row {
                full: vec![],
                previous: vec![],
                action: vec![],
                sensor: vec![],
                frame: vec![0],
                ending: vec![ending],
            });
        }
        assert_eq!(r.windows(3)?.0[0].1, vec![2]);
        assert_eq!(
            r.history(Index { env: 0, time: 4 }),
            [2, 2, 2, 2, 2, 2, 2, 2, 3, 4]
        );
        Ok(())
    }
}
