//! Complex exponentials written so that the compiler can vectorise loops over them.

use fearless_simd::prelude::*;
use num_complex::Complex;

use crate::Real;

/// Taylor coefficients of `sin(πr)` (`first = 1`) or `cos(πr)` (`first = 0`) in powers of `r²`,
/// highest order first.
const fn taylor<const N: usize>(first: usize) -> [f64; N] {
    let mut coefficients = [0.0; N];
    let mut term = if first == 1 {
        std::f64::consts::PI
    } else {
        1.0
    };
    let mut k = 0;
    while k < N {
        coefficients[N - 1 - k] = term;
        let order = (2 * k + first) as f64;
        term *= -std::f64::consts::PI * std::f64::consts::PI / ((order + 1.0) * (order + 2.0));
        k += 1;
    }
    coefficients
}

// For |r| ≤ 1/2 the neglected terms are below the rounding error.
pub(crate) const SIN_DOUBLE: [f64; 11] = taylor(1);
pub(crate) const COS_DOUBLE: [f64; 11] = taylor(0);
pub(crate) const SIN_SINGLE: [f32; 7] = narrow(taylor(1));
pub(crate) const COS_SINGLE: [f32; 7] = narrow(taylor(0));

#[expect(clippy::cast_possible_truncation, reason = "rounding is intended")]
const fn narrow<const N: usize>(wide: [f64; N]) -> [f32; N] {
    let mut result = [0.0; N];
    let mut k = 0;
    while k < N {
        result[k] = wide[k] as f32;
        k += 1;
    }
    result
}

#[inline(always)]
fn polynomial<T: Real, const N: usize>(coefficients: &[T; N], x: T) -> T {
    let mut value = coefficients[0];
    for &c in &coefficients[1..] {
        value = value * x + c;
    }
    value
}

/// Distance from `turns` to the nearest integer, in `[−1/2, 1/2]`.
///
/// Adding 1.5 × 2⁵² leaves no bits for the fraction. Unlike `f64::round`, this needs no library
/// call on any instruction set.
#[inline(always)]
fn reduce(turns: f64) -> f64 {
    const SHIFT: f64 = 6_755_399_441_055_744.0;
    turns - ((turns + SHIFT) - SHIFT)
}

/// Computes the real and imaginary parts of `exp(2πi turns)`.
#[inline(always)]
pub(crate) fn vector<S: Simd, T: Real>(simd: S, turns: T::Vector<S>) -> [T::Vector<S>; 2] {
    let r = turns - turns.round_ties_even();
    let r2 = r * r;
    let s = r * vector_polynomial::<S, T>(simd, T::SIN, r2);
    let c = vector_polynomial::<S, T>(simd, T::COS, r2);
    [c.mul_sub(c, s * s), (s + s) * c]
}

#[inline(always)]
fn vector_polynomial<S: Simd, T: Real>(
    simd: S,
    coefficients: &[T],
    x: T::Vector<S>,
) -> T::Vector<S> {
    let mut value = T::Vector::<S>::splat(simd, coefficients[0]);
    for &c in &coefficients[1..] {
        value = value.mul_add(x, T::Vector::<S>::splat(simd, c));
    }
    value
}

/// Computes `exp(2πi turns)` given the coefficients for the precision `T`.
#[inline(always)]
pub(crate) fn evaluate<T: Real, const N: usize>(
    turns: f64,
    sin: &[T; N],
    cos: &[T; N],
) -> Complex<T> {
    let r = T::from_f64_lossy(reduce(turns));
    let r2 = r * r;
    let s = r * polynomial(sin, r2);
    let c = polynomial(cos, r2);
    Complex::new(c * c - s * s, (s + s) * c)
}

/// Computes `cos(2π turns)`.
#[inline(always)]
pub(crate) fn cosine(turns: f64) -> f64 {
    evaluate(turns, &SIN_DOUBLE, &COS_DOUBLE).re
}

#[cfg(test)]
mod tests {
    use crate::real::Internal;

    #[test]
    fn matches_the_standard_library() {
        for i in -3000..3000 {
            let turns = f64::from(i) * 1.234e-3;
            let (sin, cos) = (std::f64::consts::TAU * turns).sin_cos();
            let double = f64::phasor(turns);
            assert!((double.re - cos).abs().max((double.im - sin).abs()) < 5e-15);
            let single = f32::phasor(turns);
            let error = (f64::from(single.re) - cos)
                .abs()
                .max((f64::from(single.im) - sin).abs());
            assert!(error < 5e-7, "{turns}: {error:e}");
        }
    }
}
