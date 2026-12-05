//! Deterministic JAX-compatible keys used for policy initialization and sampling.

#[derive(Clone, Copy)]
/// A splittable Threefry random key.
pub struct Key([u32; 2]);

impl Key {
    /// Creates a root key from the training seed.
    pub fn seed(seed: u64) -> Self {
        let b = seed.to_be_bytes();
        Self([
            u32::from_be_bytes([b[0], b[1], b[2], b[3]]),
            u32::from_be_bytes([b[4], b[5], b[6], b[7]]),
        ])
    }

    /// Derives the child at this index.
    pub fn child(self, index: u32) -> Self {
        let [k, l] = self.0;
        let keys = [k, l, 0x1bd11bda ^ k ^ l];
        let (mut a, mut b) = (k, index.wrapping_add(l));
        for (i, rotations) in [[13, 15, 26, 6], [17, 29, 16, 24]]
            .iter()
            .cycle()
            .take(5)
            .enumerate()
        {
            for &r in rotations {
                a = a.wrapping_add(b);
                b = b.rotate_left(r) ^ a;
            }
            a = a.wrapping_add(keys[(i + 1) % 3]);
            b = b.wrapping_add(keys[(i + 2) % 3]).wrapping_add(i as u32 + 1);
        }
        Self([a, b])
    }

    fn bits(self, index: u32) -> u32 {
        let [a, b] = self.child(index).0;
        a ^ b
    }

    /// Samples a standard normal truncated to two standard deviations.
    pub fn truncated_standard_normal(self, index: u32) -> f32 {
        use statrs::function::erf::erf_inv;
        const ERF_TWO_SIGMA: f32 = 0.9544997;
        let unit = f32::from_bits(0x3f800000 | (self.bits(index) >> 9)) - 1.;
        let u = unit.mul_add(2. * ERF_TWO_SIGMA, -ERF_TWO_SIGMA);
        let x = std::f32::consts::SQRT_2 * erf_inv(f64::from(u)) as f32;
        x.clamp((-2f32).next_up(), 2f32.next_down())
    }

    fn randints(self, size: u32, span: u32) -> impl Iterator<Item = u32> {
        let hi = self.child(0);
        let lo = self.child(1);
        let factor = (65536 % span).wrapping_mul(65536 % span) % span;
        (0..size).map(move |i| {
            let lower = lo.bits(i) % span;
            if factor == 0 {
                lower
            } else {
                (hi.bits(i) % span).wrapping_mul(factor).wrapping_add(lower) % span
            }
        })
    }

    /// Samples row indices from a time-major window with replacement.
    pub fn regression_indices(self, size: u32, time: u32, worlds: u32) -> Vec<u32> {
        let frames = self.child(1).randints(size, time);
        let envs = self.child(2).randints(size, worlds);
        frames.zip(envs).map(|(t, n)| t * worlds + n).collect()
    }

    /// Returns a shuffled sequence of indices.
    pub fn permutation(mut self, size: u32) -> Vec<u32> {
        let mut ids = (0..size).collect::<Vec<_>>();
        let rounds = (3. * f64::from(size.max(1)).ln() / f64::from(u32::MAX).ln()).ceil() as usize;
        for _ in 0..rounds {
            let key = self.child(1);
            self = self.child(0);
            let mut pairs = (0..size)
                .zip(ids)
                .map(|(i, id)| (key.bits(i), id))
                .collect::<Vec<_>>();
            pairs.sort_by_key(|(r, _)| *r);
            ids = pairs.into_iter().map(|(_, id)| id).collect();
        }
        ids
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn jax_partitionable_threefry_and_truncated_normal() {
        let zero = Key::seed(0);
        assert_eq!(zero.child(0).0, [1797259609, 2579123966]);
        assert_eq!(zero.child(1).0, [928981903, 3453687069]);
        assert_eq!(zero.child(2).0, [4146024105, 2718843009]);
        let expected = [-0.14735799, 0.08084439, -0.12975773, -0.14792919, 1.1714087];
        for (i, y) in expected.into_iter().enumerate() {
            assert!((Key::seed(1).truncated_standard_normal(i as u32) - y).abs() < 6e-7);
        }
    }
    #[test]
    fn shuffled_rows_match_jax_randint_and_permutation() {
        let key = Key::seed(17);
        assert_eq!(
            key.regression_indices(8, 64, 7),
            [361, 123, 71, 184, 15, 97, 25, 415]
        );
        assert_eq!(
            key.permutation(14),
            [2, 10, 7, 6, 9, 3, 8, 12, 4, 0, 1, 11, 13, 5]
        );
    }
    #[test]
    fn first_two_learner_updates_draw_the_pinned_windows() {
        let mut key = Key::seed(0).child(0).child(0).child(0);
        let expected = [
            ([71805, 87502, 47805], [92646, 123055, 88353]),
            ([129707, 60308, 21651], [85341, 83515, 129434]),
        ];
        for (actor_rows, critic_rows) in expected {
            let actor = key
                .child(1)
                .child(2)
                .child(4)
                .regression_indices(16384, 64, 2048);
            let critic = key.child(2).child(2).permutation(131072);
            assert_eq!(actor[..3], actor_rows);
            assert_eq!(critic[..3], critic_rows);
            key = key.child(0);
        }
    }
}
