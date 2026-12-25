// Copyright (C) 2020-2026 Max-Planck-Society
// Author: Martin Reinecke
// SPDX-License-Identifier: GPL-2.0-or-later
//
// The kernel, its approximation and its correction function follow
// src/ducc0/math/gridding_kernel.h of ducc 0.42.

//! The gridding kernel `exp(βW ((1 − x²)^e − 1))` on `[−1, 1]`.

use std::f64::consts::PI;
use std::ops::RangeInclusive;

use crate::phasor::cosine;
use crate::{Error, Real};

pub(crate) mod table;

/// Largest kernel support in cells.
pub(crate) const MAX_SUPPORT: usize = 16;

/// Shape of a kernel and the accuracy it reaches.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Parameters {
    /// Width in grid cells.
    pub support: usize,
    /// Smallest ratio of grid to image size for which `epsilon` holds.
    pub oversampling: f64,
    /// Relative accuracy.
    pub epsilon: f64,
    beta: f64,
    exponent: f64,
}

impl Parameters {
    fn evaluate(&self, x: f64) -> f64 {
        let base = ((1.0 - x) * (1.0 + x)).max(0.0);
        (self.beta * self.support as f64 * (base.powf(self.exponent) - 1.0)).exp()
    }
}

/// For each support, finds the kernel with the lowest oversampling that reaches `epsilon`.
pub(crate) fn candidates<T: Real>(
    w_correction: bool,
    epsilon: f64,
    oversampling: &RangeInclusive<f64>,
) -> Result<Vec<Parameters>, Error> {
    let table = if w_correction {
        T::WIDE_KERNELS
    } else {
        T::FLAT_KERNELS
    };
    let allowed = || {
        table
            .iter()
            .filter(|kernel| oversampling.contains(&kernel.oversampling))
    };
    let mut result: Vec<_> = allowed()
        .filter(|kernel| kernel.epsilon <= epsilon)
        .copied()
        .collect();
    if result.is_empty() {
        return Err(Error::Accuracy {
            requested: epsilon,
            reachable: allowed().map(|k| k.epsilon).fold(f64::INFINITY, f64::min),
        });
    }
    result.sort_by(|a, b| {
        (a.support.cmp(&b.support)).then(a.oversampling.total_cmp(&b.oversampling))
    });
    result.dedup_by_key(|kernel| kernel.support);
    Ok(result)
}

/// The Fourier transform of a kernel, by Gauss–Legendre quadrature.
///
/// Implements equations 3.8 to 3.10 of Barnett et al. (2019).
#[derive(Debug, Clone)]
pub(crate) struct Correction {
    /// Position in cells and weight of each node in the positive half of the kernel.
    nodes: Vec<(f64, f64)>,
}

impl Correction {
    pub(crate) fn new(kernel: &Parameters) -> Self {
        let half_width = kernel.support as f64 / 2.0;
        // 1.5 W is safe according to FINUFFT.
        let nodes = gauss_legendre(3 * kernel.support / 2 + 2)
            .map(|(x, weight)| {
                (
                    x * half_width,
                    2.0 * weight * half_width * kernel.evaluate(x),
                )
            })
            .collect();
        Self { nodes }
    }

    /// The transform as a sum of cosines, by their frequency in turns and amplitude. Coordinates
    /// are in units of the grid's extent divided by `scale`.
    #[cfg(feature = "gpu")]
    pub(crate) fn cosines(&self, scale: f64) -> Vec<[f64; 2]> {
        let nodes = self.nodes.iter();
        nodes.map(|&(x, weight)| [x * scale, weight]).collect()
    }

    /// Computes the factors that undo the kernel at image coordinates given in units of the
    /// grid's extent.
    #[inline(always)]
    pub(crate) fn evaluate(&self, coordinates: &[f64], factors: &mut [f64]) {
        factors.fill(0.0);
        // The loop over coordinates is the inner one because it can be vectorised.
        for &(position, weight) in &self.nodes {
            for (factor, x) in factors.iter_mut().zip(coordinates) {
                *factor += weight * cosine(position * x);
            }
        }
        for factor in factors {
            *factor = factor.recip();
        }
    }
}

/// Positive nodes and weights of the Gauss–Legendre rule with `2 half` points on `[−1, 1]`.
fn gauss_legendre(half: usize) -> impl Iterator<Item = (f64, f64)> {
    let n = 2 * half;
    (0..half).map(move |i| {
        let mut x = (PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
        let mut slope = 0.0;
        // Newton's method converges to machine precision within a few steps.
        for _ in 0..8 {
            let (mut previous, mut value) = (1.0, x);
            for k in 2..=n {
                let k = k as f64;
                (previous, value) = (
                    value,
                    ((2.0 * k - 1.0) * x * value - (k - 1.0) * previous) / k,
                );
            }
            slope = n as f64 * (x * value - previous) / (x * x - 1.0);
            x -= value / slope;
        }
        (x, 2.0 / ((1.0 - x * x) * slope * slope))
    })
}

/// A kernel as one polynomial per cell of its support.
///
/// All cells are evaluated at the same local coordinate, which suits SIMD.
#[derive(Debug, Clone)]
pub(crate) struct Polynomials<T> {
    pub(crate) support: usize,
    /// Whether to apply the kernel along w as well.
    pub(crate) w_correction: bool,
    /// Coefficients by descending order. Entries beyond the support are zero.
    pub(crate) orders: [[T; MAX_SUPPORT]; MAX_SUPPORT + 4],
}

impl<T: Real> Polynomials<T> {
    /// Number of coefficients for a kernel of the given support.
    pub(crate) const fn terms(support: usize) -> usize {
        support + 4
    }

    pub(crate) fn new(kernel: &Parameters, w_correction: bool) -> Self {
        let terms = Self::terms(kernel.support);
        let mut orders = [[T::ZERO; MAX_SUPPORT]; MAX_SUPPORT + 4];
        for cell in 0..kernel.support {
            let coefficients = interpolate(terms, |x| {
                kernel.evaluate((2.0 * cell as f64 + 1.0 + x) / kernel.support as f64 - 1.0)
            });
            for (order, coefficient) in orders.iter_mut().zip(coefficients.iter().rev()) {
                order[cell] = T::from_f64_lossy(*coefficient);
            }
        }
        Self {
            support: kernel.support,
            w_correction,
            orders,
        }
    }
}

/// Interpolates `f` at the Chebyshev nodes of `[−1, 1]`.
///
/// Returns the coefficients of the polynomial by ascending order.
fn interpolate(terms: usize, f: impl Fn(f64) -> f64) -> Vec<f64> {
    let angle = |k: usize| PI * (2 * k + 1) as f64 / (2 * terms) as f64;
    let values: Vec<f64> = (0..terms).map(|k| f(angle(k).cos())).collect();
    let mean = values.iter().sum::<f64>() / terms as f64;
    let mut result = vec![0.0; terms];
    // Monomial coefficients of the Chebyshev polynomials of orders j − 1 and j.
    let mut previous = vec![0.0; terms];
    let mut current = vec![0.0; terms];
    previous[0] = 1.0;
    current[1] = 1.0;
    for j in 1..terms {
        // Subtracting the mean reduces cancellation.
        let coefficient = 2.0 / terms as f64
            * (values.iter().enumerate())
                .map(|(k, value)| (value - mean) * (j as f64 * angle(k)).cos())
                .sum::<f64>();
        for (sum, c) in result.iter_mut().zip(&current) {
            *sum += coefficient * c;
        }
        let next = (0..terms)
            .map(|k| if k == 0 { 0.0 } else { 2.0 * current[k - 1] } - previous[k])
            .collect();
        previous = std::mem::replace(&mut current, next);
    }
    result[0] += mean;
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::real::Internal;

    #[test]
    fn quadrature_integrates_polynomials_exactly() {
        let integral = |power: i32| {
            gauss_legendre(4)
                .map(|(x, weight)| 2.0 * weight * x.powi(power))
                .sum::<f64>()
        };
        for power in [0, 2, 8, 14] {
            assert!((integral(power) * f64::from(power + 1) / 2.0 - 1.0).abs() < 1e-14);
        }
    }

    #[test]
    fn polynomials_approximate_the_kernel() {
        for kernel in f64::WIDE_KERNELS {
            let polynomials = Polynomials::<f64>::new(kernel, true);
            for cell in 0..kernel.support {
                for local in [-1.0, -0.4, 0.3, 0.99] {
                    let x = (2.0 * cell as f64 + 1.0 + local) / kernel.support as f64 - 1.0;
                    let value = polynomials.orders[..Polynomials::<f64>::terms(kernel.support)]
                        .iter()
                        .fold(0.0, |sum, order| sum * local + order[cell]);
                    let error = (value - kernel.evaluate(x)).abs();
                    assert!(error < kernel.epsilon, "{kernel:?} at {x}: {error:e}");
                }
            }
        }
    }

    #[test]
    fn candidates_use_the_lowest_oversampling() {
        let kernels = candidates::<f32>(true, 1e-4, &(1.1..=2.6)).expect("reachable accuracy");
        assert!(kernels.is_sorted_by(|a, b| a.support < b.support));
        for kernel in kernels {
            assert!(kernel.epsilon <= 1e-4);
            assert!(!f32::WIDE_KERNELS.iter().any(|other| {
                other.support == kernel.support
                    && other.epsilon <= 1e-4
                    && other.oversampling < kernel.oversampling
            }));
        }
    }

    #[test]
    fn unreachable_accuracy_is_an_error() {
        let error = candidates::<f32>(true, 1e-9, &(1.1..=2.6)).expect_err("too accurate");
        assert!(matches!(error, Error::Accuracy { reachable, .. } if reachable > 1e-9));
    }
}
