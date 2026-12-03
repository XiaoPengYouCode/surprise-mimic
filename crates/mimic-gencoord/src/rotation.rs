use crate::graph::{self, Candle};
use candle_core::{D, Result, Tensor};

pub(crate) fn part(value: &Tensor, start: usize, len: usize) -> Result<Tensor> {
    value.narrow(D::Minus1, start, len)
}

pub(crate) fn cross(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    graph::cross(&Candle, a, b)
}

pub(crate) fn unit(q: &Tensor) -> Result<Tensor> {
    graph::unit(&Candle, q)
}

pub fn conjugate(q: &Tensor) -> Result<Tensor> {
    graph::conjugate(&Candle, q)
}

pub fn multiply(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    graph::multiply(&Candle, a, b)
}

pub fn rotate(q: &Tensor, v: &Tensor) -> Result<Tensor> {
    graph::rotate(&Candle, q, v)
}

pub fn inverse_rotate(q: &Tensor, v: &Tensor) -> Result<Tensor> {
    graph::inverse_rotate(&Candle, q, v)
}

/// Converts wxyz quaternions to row-major 3×3 rotation matrices.
pub fn matrix(q: &Tensor) -> Result<Tensor> {
    let elements = graph::matrix_elements(&Candle, q)?;
    let mut shape = elements.dims().to_vec();
    shape.pop();
    shape.extend([3, 3]);
    elements.reshape(shape)
}
