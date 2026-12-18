//! Partitionable Threefry: each row owns a key and each column its uint32 counter.
use crate::Key;
use crate::Result;
use burn::tensor::{Bool, DType, Device, Int, Tensor, TensorData};

#[cfg(all(feature = "metal", target_os = "macos"))]
mod metal;

#[derive(Clone, Debug)]
pub struct Keys(Tensor<2, Int>);

impl Keys {
    pub fn root(key: Key, device: &Device) -> Self {
        Self::from_words(&[key.0], device)
    }

    pub fn from_words(words: &[[u32; 2]], device: &Device) -> Self {
        Self(Tensor::from_data(
            TensorData::new(words.as_flattened().to_vec(), [words.len(), 2]),
            (&device.clone().without_autodiff(), DType::U32),
        ))
    }

    pub fn words(&self) -> Result<Vec<[u32; 2]>> {
        let words = self.0.clone().try_into_data()?.try_into_vec::<u32>()?;
        Ok(words.as_chunks::<2>().0.to_vec())
    }

    /// Returns the backing `[N, 2]` `U32` tensor storing per-row Threefry key words on-device.
    #[must_use]
    pub fn as_u32_tensor(&self) -> &Tensor<2, Int> {
        &self.0
    }

    pub fn len(&self) -> usize {
        self.0.dims()[0]
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn replace(&self, mask: Tensor<1, Bool>, reset: &Self) -> Self {
        Self(
            self.0
                .clone()
                .mask_where(mask.unsqueeze_dim(1), reset.0.clone()),
        )
    }

    /// Split each key into consecutive children, flattened in parent-major order.
    pub fn split(&self, count: usize) -> Result<Self> {
        Ok(Self(
            self.generate(count, 0, true)?
                .reshape([self.len() * count, 2]),
        ))
    }

    pub fn child(&self, index: u32) -> Result<Self> {
        Ok(Self(self.generate(1, index, true)?))
    }

    pub fn uniform(&self, width: usize) -> Result<Tensor<2>> {
        let mantissa = self.generate(width, 0, false)?;
        Ok(mantissa.float() * (1.0 / 8388608.0))
    }

    /// JAX float32 normal: uniform on [nextafter(-1, 0), 1), followed by sqrt(2) erf_inv.
    pub fn normal(&self, width: usize) -> Result<Tensor<2>> {
        self.sample_normal(width, false)
    }

    /// Draw from the JAX standard normal truncated to the open interval (-2, 2).
    pub fn truncated_normal(&self, width: usize) -> Result<Tensor<2>> {
        self.sample_normal(width, true)
    }

    fn sample_normal(&self, width: usize, truncated: bool) -> Result<Tensor<2>> {
        let bits = self.generate(width, 0, false)?;
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if metal::supported(&bits) {
            return metal::normal(bits, truncated);
        }
        let values = bits
            .try_into_data()?
            .try_into_vec::<u32>()?
            .into_iter()
            .map(|m| crate::normal::from_mantissa(m, truncated))
            .collect();
        Ok(Tensor::from_data(
            TensorData::new(values, [self.len(), width]),
            &self.0.device(),
        ))
    }

    fn generate(&self, count: usize, start: u32, pairs: bool) -> Result<Tensor<2, Int>> {
        let rows = self.len();
        let total = rows
            .checked_mul(count)
            .filter(|&n| n > 0 && n <= u32::MAX as usize / 2);
        if total.is_none() {
            return Err(crate::Error::InvalidDimensions { rows, count });
        }
        let width = if pairs { count * 2 } else { count };
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if metal::supported(&self.0) {
            return metal::generate(&self.0, count, start, pairs, [rows, width]);
        }
        let mut result = Vec::with_capacity(rows * width);
        for key in self.words()? {
            for offset in 0..u32::try_from(count)? {
                let [a, b] = Key(key).child(start.wrapping_add(offset)).0;
                if pairs {
                    result.extend([a, b]);
                } else {
                    result.push((a ^ b) >> 9);
                }
            }
        }
        Ok(Tensor::from_data(
            TensorData::new(result, [rows, width]),
            (&self.0.device(), DType::U32),
        ))
    }
}
