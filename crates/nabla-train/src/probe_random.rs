//! NumPy default_rng's PCG64 stream for the upstream host-side probe schedule.
pub(crate) struct ProbeRandom {
    state: u128,
    increment: u128,
    spare: Option<u32>,
}

impl ProbeRandom {
    pub(crate) fn new(seed: u128) -> Self {
        // Expand the integer through NumPy SeedSequence's four-word entropy pool.
        let mut hash = 0x43b0d7e5u32;
        let mut scramble = |x: u32| {
            let v = x ^ hash;
            hash = hash.wrapping_mul(0x931e8875);
            let v = v.wrapping_mul(hash);
            v ^ (v >> 16)
        };
        let mut pool: [u32; 4] = std::array::from_fn(|i| scramble((seed >> (32 * i)) as u32));
        for i in 0..4 {
            for j in 0..4 {
                if i != j {
                    let x = pool[j]
                        .wrapping_mul(0xca01f9dd)
                        .wrapping_sub(scramble(pool[i]).wrapping_mul(0x4973f715));
                    pool[j] = x ^ (x >> 16);
                }
            }
        }
        let mut hash = 0x8b51f9ddu32;
        let words: [u32; 8] = std::array::from_fn(|i| {
            let x = pool[i % 4] ^ hash;
            hash = hash.wrapping_mul(0x58f38ded);
            let x = x.wrapping_mul(hash);
            x ^ (x >> 16)
        });
        let pair = |i: usize| u128::from(words[i]) | (u128::from(words[i + 1]) << 32);
        let initial = (pair(0) << 64) | pair(2);
        let stream = (pair(4) << 64) | pair(6);
        let increment = stream.wrapping_mul(2) | 1;
        let mut rng = Self {
            state: increment.wrapping_add(initial),
            increment,
            spare: None,
        };
        rng.advance();
        rng
    }

    fn advance(&mut self) {
        const MULTIPLIER: u128 = 47026247687942121848144207491837523525;
        self.state = self
            .state
            .wrapping_mul(MULTIPLIER)
            .wrapping_add(self.increment);
    }

    fn next32(&mut self) -> u32 {
        if let Some(x) = self.spare.take() {
            return x;
        }
        self.advance();
        let word =
            ((self.state ^ (self.state >> 64)) as u64).rotate_right((self.state >> 122) as u32);
        self.spare = Some((word >> 32) as u32);
        word as u32
    }

    pub(crate) fn shuffle<T>(&mut self, values: &mut [T]) {
        for i in (1..values.len()).rev() {
            let mask = u32::MAX >> (i as u32).leading_zeros();
            let j = loop {
                let x = (self.next32() & mask) as usize;
                if x <= i {
                    break x;
                }
            };
            values.swap(i, j);
        }
    }

    pub(crate) fn lead(&mut self) -> u32 {
        const SPAN: u32 = 251;
        loop {
            let x = u64::from(self.next32()) * u64::from(SPAN);
            if x as u32 >= SPAN.wrapping_neg() % SPAN {
                return 200 + (x >> 32) as u32;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numpy_permutations_and_vectorized_leads() {
        let mut rng = ProbeRandom::new(119);
        let mut ids = std::array::from_fn::<_, 12, _>(|i| i);
        rng.shuffle(&mut ids);
        assert_eq!(ids, [5, 0, 6, 11, 9, 1, 2, 3, 4, 7, 10, 8]);
        ids.sort();
        rng.shuffle(&mut ids);
        assert_eq!(ids, [1, 10, 7, 8, 2, 0, 3, 5, 4, 9, 6, 11]);
        assert_eq!(
            std::array::from_fn::<_, 15, _>(|_| rng.lead()),
            [
                303, 231, 259, 245, 209, 259, 366, 441, 395, 333, 288, 221, 226, 363, 217
            ]
        );
    }
}
