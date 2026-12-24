//! Arithmetic that kernels share.

use std::f64::consts::PI;

use cubecl::prelude::*;

/// A complex number as a pair of reals.
pub(crate) type Pair<F> = Vector<F, Const<2>>;

#[cube]
pub(crate) fn pair<F: Float>(re: F, im: F) -> Pair<F> {
    let mut value = Pair::<F>::empty();
    value.insert(0usize, re);
    value.insert(1usize, im);
    value
}

#[cube]
pub(crate) fn multiply<F: Float>(re: F, im: F, other: Pair<F>) -> (F, F) {
    let (c, s) = (other.extract(0usize), other.extract(1usize));
    (re * c - im * s, re * s + im * c)
}

/// Whether the position `i` on a circle of `size` lies among the `count` from `first`.
#[cube]
pub(crate) fn inside(i: usize, first: usize, count: usize, size: usize) -> bool {
    wrap(i + size - first, size) < count
}

/// Reduces an index below `2 size` without a slow division.
#[cube]
pub(crate) fn wrap(i: usize, size: usize) -> usize {
    select(i >= size, i - size, i)
}

/// A constant in full precision. `CubeCL` only has those of `f32` in generic code.
#[cube]
pub(crate) fn constant<F: Float>(#[comptime] value: f64) -> F {
    let high = comptime!(narrow(value));
    let middle = comptime!(narrow(value - f64::from(high)));
    let low = comptime!(narrow(value - f64::from(high) - f64::from(middle)));
    F::new(high) + (F::new(middle) + F::new(low))
}

#[expect(clippy::cast_possible_truncation, reason = "rounding is intended")]
const fn narrow(value: f64) -> f32 {
    value as f32
}

/// Computes `exp(2πi x)` for `x` in `[−1/2, 1/2]`.
///
/// The functions of `CubeCL` come from the CUDA toolkit, which a machine that only runs programs
/// does not have.
#[cube]
pub(crate) fn phasor<F: Float>(x: F, #[comptime] terms: usize) -> Pair<F> {
    let x2 = x * x;
    let mut sin = constant::<F>(comptime!(taylor(terms - 1, 1)));
    let mut cos = constant::<F>(comptime!(taylor(terms - 1, 0)));
    #[unroll]
    for k in 1..terms {
        sin = sin * x2 + constant::<F>(comptime!(taylor(terms - 1 - k, 1)));
        cos = cos * x2 + constant::<F>(comptime!(taylor(terms - 1 - k, 0)));
    }
    // These are for half the angle.
    let sin = sin * x;
    pair::<F>(cos * cos - sin * sin, (sin + sin) * cos)
}

/// Coefficient `k` of `sin(πr)` (`first = 1`) or `cos(πr)` (`first = 0`) in powers of `r²`.
fn taylor(k: usize, first: usize) -> f64 {
    let start = if first == 1 { PI } else { 1.0 };
    (0..k).fold(start, |term, k| {
        let order = (2 * k + first) as f64;
        term * -PI * PI / ((order + 1.0) * (order + 2.0))
    })
}
