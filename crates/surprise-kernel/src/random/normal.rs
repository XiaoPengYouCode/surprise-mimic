#[cfg(all(feature = "metal", target_os = "macos"))]
use cubecl::prelude::*;

// erf(2 / sqrt(2)), the upper uniform bound for JAX's two-sigma truncated normal.
pub(crate) const ERF_TWO_SIGMA: f32 = 0.9544997;
pub(crate) const TRUNCATED_MAX: f32 = 1.9999999;

pub(crate) fn from_mantissa(mantissa: u32, truncated: bool) -> f32 {
    let unit = mantissa as f32 * (1. / 8388608.);
    let u = if truncated {
        unit.mul_add(2. * ERF_TWO_SIGMA, -ERF_TWO_SIGMA)
    } else {
        unit * 2. + (-1.0f32).next_up()
    };
    let value = quantile(u, -(-u * u).ln_1p());
    if truncated {
        value.clamp(-TRUNCATED_MAX, TRUNCATED_MAX)
    } else {
        value
    }
}

// Single-precision inverse-erf polynomial used by XLA. Compile the same
// arithmetic for the host and the Metal kernel.
#[allow(
    clippy::excessive_precision,
    reason = "retain the published polynomial coefficients"
)]
#[cfg_attr(all(feature = "metal", target_os = "macos"), cube)]
pub(crate) fn quantile(u: f32, w: f32) -> f32 {
    let p = if w < 5.0f32 {
        let w = w - 2.5f32;
        let mut p = 2.81022636e-08f32 * w + 3.43273939e-07f32;
        p = p * w - 3.5233877e-06f32;
        p = p * w - 4.39150654e-06f32;
        p = p * w + 0.00021858087f32;
        p = p * w - 0.00125372503f32;
        p = p * w - 0.00417768164f32;
        p = p * w + 0.246640727f32;
        p * w + 1.50140941f32
    } else {
        let w = f32::sqrt(w) - 3.0f32;
        let mut p = -0.000200214257f32 * w + 0.000100950558f32;
        p = p * w + 0.00134934322f32;
        p = p * w - 0.00367342844f32;
        p = p * w + 0.00573950773f32;
        p = p * w - 0.0076224613f32;
        p = p * w + 0.00943887047f32;
        p = p * w + 1.00167406f32;
        p * w + 2.83297682f32
    };
    p * u * std::f32::consts::SQRT_2
}
