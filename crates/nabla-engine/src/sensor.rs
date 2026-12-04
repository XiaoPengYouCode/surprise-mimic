use crate::{Error, Result};
use candle_core::{DType, Device, Tensor};

/// Each row stores the low and high words of one world's next sensor seed.
pub fn pack_sensor_keys(keys: &[u64], device: &Device) -> Result<Tensor> {
    let words = keys
        .iter()
        .flat_map(|&k| [k as u32, (k >> 32) as u32])
        .collect();
    Ok(Tensor::from_vec(words, (keys.len(), 2), device)?)
}

pub fn unpack_sensor_keys(keys: &Tensor) -> Result<Vec<u64>> {
    if keys.rank() != 2 || keys.dim(1)? != 2 || keys.dtype() != DType::U32 {
        return Err(Error::Invalid(
            "expected u32 sensor keys of shape [worlds, 2]".into(),
        ));
    }
    Ok(keys
        .flatten_all()?
        .to_vec1::<u32>()?
        .as_chunks::<2>()
        .0
        .iter()
        .map(|w| u64::from(w[0]) | (u64::from(w[1]) << 32))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sensor_seed_words_preserve_all_64_bits() -> Result<()> {
        let keys = [0, 1, u64::MAX, 0x89ab_cdef_1357_2468, 1 << 63];
        let packed = pack_sensor_keys(&keys, &Device::Cpu)?;
        assert_eq!(packed.get(3)?.to_vec1::<u32>()?, [0x1357_2468, 0x89ab_cdef]);
        assert_eq!(unpack_sensor_keys(&packed)?, keys);
        assert!(unpack_sensor_keys(&packed.flatten_all()?).is_err());
        Ok(())
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn metal_sensor_stream_matches_small_rng_through_resets() -> Result<()> {
        use rand::{Rng, SeedableRng, rngs::SmallRng};
        let device = Device::new_metal(0)?;
        let engine = crate::Engine::new(&device)?;
        let mut rng = SmallRng::seed_from_u64(2441);
        let mut keys: Vec<_> = (0..65).map(|_| rng.random()).collect();
        keys[..6].copy_from_slice(&[0, 1, u64::MAX, 1 << 31, 1 << 32, 1 << 63]);
        let initial = keys.clone();
        let reset = pack_sensor_keys(&initial, &device)?;
        let mut gpu = reset.clone();
        for step in 0..16 {
            let (samples, next) = engine.sensor_noise(&gpu)?;
            assert_eq!(samples.dims(), [keys.len(), 93]);
            let actual = samples.to_vec2::<f32>()?;
            for (row, key) in keys.iter_mut().enumerate() {
                let mut stream = SmallRng::seed_from_u64(*key);
                *key = stream.random();
                for (i, sample) in actual[row].iter().enumerate() {
                    let expected: f32 = match i {
                        0..29 => stream.random_range(-0.01..0.01),
                        29..61 => stream.random_range(-0.1..0.1),
                        61..64 => stream.random_range(-0.05..0.05),
                        _ => 0.,
                    };
                    assert_eq!(
                        sample.to_bits(),
                        expected.to_bits(),
                        "step {step}, world {row}, channel {i}"
                    );
                }
            }
            assert_eq!(unpack_sensor_keys(&next)?, keys);
            let masks: Vec<u8> = (0..keys.len())
                .map(|i| u8::from((i + step) % 7 == 0))
                .collect();
            for ((key, start), done) in keys.iter_mut().zip(&initial).zip(&masks) {
                if *done != 0 {
                    *key = *start;
                }
            }
            let mask =
                Tensor::from_vec(masks, (keys.len(), 1), &device)?.broadcast_as((keys.len(), 2))?;
            gpu = mask.where_cond(&reset, &next)?;
            assert_eq!(unpack_sensor_keys(&gpu)?, keys);
        }
        Ok(())
    }
}
