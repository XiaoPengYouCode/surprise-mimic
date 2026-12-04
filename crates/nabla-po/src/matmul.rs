use candle_core::{CpuStorage, CustomOp2, Layout, Result, Shape, Tensor, backend::BackendStorage};

pub(crate) fn matmul(x: &Tensor, weight: &Tensor) -> Result<Tensor> {
    #[cfg(all(target_os = "macos", feature = "m5-gemm"))]
    if crate::metal::supported(x, weight) {
        return x.apply_op2(weight, MatrixKernel::TensorOps);
    }
    if x.track_op() == weight.track_op()
        || x.elem_count() == 0
        || weight.elem_count() == 0
        || x.device().is_cuda()
    {
        x.matmul(weight)
    } else {
        x.apply_op2(weight, MatrixKernel::Candle)
    }
}

enum MatrixKernel {
    Candle,
    #[cfg(all(target_os = "macos", feature = "m5-gemm"))]
    TensorOps,
}

impl MatrixKernel {
    fn forward<S: BackendStorage>(x: &S, a: &Layout, w: &S, b: &Layout) -> Result<(S, Shape)> {
        let (rows, inner) = a.shape().dims2()?;
        let (inputs, cols) = b.shape().dims2()?;
        if inner != inputs || x.dtype() != w.dtype() {
            candle_core::bail!("incompatible policy matrices")
        }
        let result = x.matmul(w, (1, rows, cols, inner), a, b)?;
        Ok((result, (rows, cols).into()))
    }
}

impl CustomOp2 for MatrixKernel {
    fn name(&self) -> &'static str {
        "policy-matmul"
    }

    fn cpu_fwd(
        &self,
        x: &CpuStorage,
        a: &Layout,
        w: &CpuStorage,
        b: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        Self::forward(x, a, w, b)
    }

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        x: &candle_core::MetalStorage,
        a: &Layout,
        w: &candle_core::MetalStorage,
        b: &Layout,
    ) -> Result<(candle_core::MetalStorage, Shape)> {
        match self {
            Self::Candle => Self::forward(x, a, w, b),
            #[cfg(all(target_os = "macos", feature = "m5-gemm"))]
            Self::TensorOps => crate::metal::gemm(x, a, w, b),
        }
    }

    fn bwd(
        &self,
        x: &Tensor,
        w: &Tensor,
        _: &Tensor,
        grad: &Tensor,
    ) -> Result<(Option<Tensor>, Option<Tensor>)> {
        let dx = if x.track_op() {
            Some(matmul(grad, &w.t()?)?)
        } else {
            None
        };
        let dw = if w.track_op() {
            Some(matmul(&x.t()?, grad)?)
        } else {
            None
        };
        Ok((dx, dw))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Device, Var};

    #[test]
    fn both_one_sided_gradients_match_matmul() -> Result<()> {
        let x = Tensor::arange(0_f32, 12., &Device::Cpu)?.reshape((3, 4))?;
        let w = Tensor::arange(1_f32, 13., &Device::Cpu)?
            .reshape((3, 4))?
            .t()?;
        for dtype in [DType::BF16, DType::F32] {
            for train_weights in [false, true] {
                let (x, w) = if train_weights {
                    (
                        x.to_dtype(dtype)?,
                        Var::from_tensor(&w.to_dtype(dtype)?)?.into_inner(),
                    )
                } else {
                    (
                        Var::from_tensor(&x.to_dtype(dtype)?)?.into_inner(),
                        w.to_dtype(dtype)?,
                    )
                };
                let var = if train_weights { &w } else { &x };
                let fixed = if train_weights { &x } else { &w };
                let got = matmul(&x, &w)?;
                let expected = x.matmul(&w)?;
                assert_eq!(
                    got.to_dtype(DType::F32)?.to_vec2::<f32>()?,
                    expected.to_dtype(DType::F32)?.to_vec2::<f32>()?
                );
                let dw = got.sqr()?.sum_all()?.backward()?;
                let expected = expected.sqr()?.sum_all()?.backward()?;
                assert!(dw.get(fixed).is_none());
                assert_eq!(
                    dw.get(var)
                        .unwrap()
                        .to_dtype(DType::F32)?
                        .to_vec2::<f32>()?,
                    expected
                        .get(var)
                        .unwrap()
                        .to_dtype(DType::F32)?
                        .to_vec2::<f32>()?
                );
            }
        }
        Ok(())
    }
}
