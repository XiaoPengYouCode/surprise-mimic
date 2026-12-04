use std::{
    sync::mpsc::{Receiver, SyncSender, sync_channel},
    thread,
    time::{Duration, Instant},
};

use anyhow::{Result, anyhow};
use nabla_mimic::{Mode, SensorNoise, sample_orientation_noise};
use nabla_po::JOINTS;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, StandardNormal};

pub(crate) struct PolicyNoise {
    pub orientation: Vec<f32>,
    pub action: Vec<f32>,
}

fn policy_noise(seed: u64, worlds: usize, forward: bool) -> PolicyNoise {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let orientation = sample_orientation_noise(worlds, &mut rng);
    let action = if forward {
        (0..worlds * JOINTS)
            .map(|_| {
                let x: f32 = StandardNormal.sample(&mut rng);
                x * 0.1
            })
            .collect()
    } else {
        Vec::new()
    };
    PolicyNoise {
        orientation,
        action,
    }
}

pub(crate) struct Prefetch {
    keys: SyncSender<Vec<u64>>,
    policy: Receiver<(PolicyNoise, Duration)>,
    sensors: Receiver<(SensorNoise, Duration)>,
    pub cpu: Duration,
    pub wait: Duration,
}

impl Prefetch {
    pub fn policy(&mut self, keys: &[u64]) -> Result<PolicyNoise> {
        let start = Instant::now();
        self.keys
            .send(keys.to_vec())
            .map_err(|_| anyhow!("sensor worker stopped"))?;
        let (noise, cpu) = self.policy.recv()?;
        self.wait += start.elapsed();
        self.cpu += cpu;
        Ok(noise)
    }
    pub fn sensors(&mut self) -> Result<SensorNoise> {
        let start = Instant::now();
        let (noise, cpu) = self.sensors.recv()?;
        self.wait += start.elapsed();
        self.cpu += cpu;
        Ok(noise)
    }
}

pub(crate) fn window<T>(
    horizon: usize,
    worlds: usize,
    rng: &mut impl Rng,
    run: impl FnOnce(&mut Prefetch) -> Result<T>,
) -> Result<T> {
    let seeds: Vec<u64> = (0..horizon).map(|_| rng.random()).collect();
    let (job, keys) = sync_channel::<Vec<u64>>(1);
    let (policy, policy_rx) = sync_channel(1);
    let (sensor, sensor_rx) = sync_channel(1);
    thread::scope(|scope| {
        let worker = scope.spawn(move || {
            for (&seed, forward) in seeds
                .iter()
                .map(|s| (s, true))
                .chain(seeds.iter().rev().map(|s| (s, false)))
            {
                let start = Instant::now();
                let inputs = policy_noise(seed, worlds, forward);
                if policy.send((inputs, start.elapsed())).is_err() {
                    return;
                }
                let Ok(keys) = keys.recv() else {
                    return;
                };
                let start = Instant::now();
                let noise = SensorNoise::sample(keys, Mode::Train);
                if sensor.send((noise, start.elapsed())).is_err() {
                    return;
                }
            }
        });
        let mut inputs = Prefetch {
            keys: job,
            policy: policy_rx,
            sensors: sensor_rx,
            cpu: Duration::ZERO,
            wait: Duration::ZERO,
        };
        let result = run(&mut inputs);
        drop(inputs);
        worker
            .join()
            .map_err(|_| anyhow!("window input worker panicked"))?;
        result
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn window_prefetch_replays_the_serial_rng_and_preserves_continuation() -> Result<()> {
        let mut rng = ChaCha8Rng::seed_from_u64(372);
        let mut serial = rng.clone();
        let seeds: Vec<u64> = (0..7).map(|_| serial.random()).collect();
        let masks = [3, 51, 82, 3, 51];
        window(7, masks.len(), &mut rng, |queue| {
            for (seed, forward) in seeds
                .iter()
                .map(|s| (s, true))
                .chain(seeds.iter().rev().map(|s| (s, false)))
            {
                let mut reference = ChaCha8Rng::seed_from_u64(*seed);
                let got = queue.policy(&masks)?;
                let orient: Vec<_> = (0..masks.len() * 6)
                    .map(|_| reference.random_range(-0.05f32..0.05))
                    .collect();
                assert_eq!(got.orientation, orient);
                if forward {
                    let actions: Vec<_> = (0..masks.len() * JOINTS)
                        .map(|_| {
                            let a: f32 = StandardNormal.sample(&mut reference);
                            a * 0.1
                        })
                        .collect();
                    assert_eq!(got.action, actions);
                } else {
                    assert!(got.action.is_empty());
                }
                let _ = queue.sensors()?;
            }
            Ok(())
        })?;
        assert_eq!(rng.random::<[u32; 4]>(), serial.random::<[u32; 4]>());
        Ok(())
    }

    #[test]
    fn abandoning_a_window_releases_blocked_cpu_workers() {
        for after_policy in [false, true] {
            let result = window(
                64,
                11,
                &mut ChaCha8Rng::seed_from_u64(70),
                |q| -> Result<()> {
                    if after_policy {
                        q.policy(&[9; 11])?;
                    }
                    anyhow::bail!("interrupted")
                },
            );
            assert_eq!(result.unwrap_err().to_string(), "interrupted");
        }
    }
}
