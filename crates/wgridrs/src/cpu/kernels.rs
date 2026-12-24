//! The inner loops, which move samples to and from tiles.

use std::ops::Range;

use fearless_simd::prelude::*;
use fearless_simd::{Level, Simd, dispatch};
use num_complex::Complex;

use super::tile::{STRIDE, Sample, slot_len};
use crate::Real;
use crate::kernel::{MAX_SUPPORT, Polynomials};

/// Largest number of vectors that hold `MAX_SUPPORT` complex numbers.
///
/// Vectors have at least two lanes.
const MAX_VECTORS: usize = MAX_SUPPORT;

/// The kernel along each axis at one sample.
struct Weights<T, V> {
    planes: [T; MAX_SUPPORT],
    rows: [T; MAX_SUPPORT],
    /// Each value appears twice, to multiply real and imaginary parts.
    columns: [V; MAX_VECTORS],
}

/// Calls `$body` with `$w` bound to the constant equal to `$support`.
macro_rules! with_support {
    ($support:expr, $w:ident => $body:expr) => {
        with_support!(@ $support, $w => $body; 4 5 6 7 8 9 10 11 12 13 14 15 16)
    };
    (@ $support:expr, $w:ident => $body:expr; $($width:literal)*) => {
        match $support {
            $($width => {
                const $w: usize = $width;
                $body
            })*
            support => unreachable!("no kernel has support {support}"),
        }
    };
}

/// Adds samples to consecutive w-planes.
///
/// `slots` holds one tile per plane in a ring, and `kernel_planes` selects the part of the
/// kernel to apply along w. The first of these planes is in slot `first_slot`.
pub(super) fn grid<T: Real>(
    level: Level,
    kernel: &Polynomials<T>,
    samples: &[Sample<T>],
    kernel_planes: Range<usize>,
    slots: &mut [T],
    first_slot: usize,
) {
    with_support!(kernel.support, W => dispatch!(level, simd => {
        grid_simd::<_, T, W>(simd, kernel, samples, kernel_planes, slots, first_slot);
    }));
}

/// Adds the interpolated value to each sample. The arguments are those of [`grid`].
pub(super) fn degrid<T: Real>(
    level: Level,
    kernel: &Polynomials<T>,
    samples: &mut [Sample<T>],
    kernel_planes: Range<usize>,
    slots: &[T],
    first_slot: usize,
) {
    with_support!(kernel.support, W => dispatch!(level, simd => {
        degrid_simd::<_, T, W>(simd, kernel, samples, kernel_planes, slots, first_slot);
    }));
}

/// Number of vectors that hold `support` complex numbers.
const fn vectors(support: usize, lanes: usize) -> usize {
    (2 * support).div_ceil(lanes)
}

#[inline(always)]
fn grid_simd<S: Simd, T: Real, const W: usize>(
    simd: S,
    kernel: &Polynomials<T>,
    samples: &[Sample<T>],
    kernel_planes: Range<usize>,
    slots: &mut [T],
    first_slot: usize,
) {
    let slot_len = const { slot_len(W) };
    let lanes = T::Vector::<S>::LEN;
    let count = const { vectors(W, <T::Vector<S> as SimdBase<S>>::LEN) };
    let zero = T::Vector::<S>::splat(simd, T::ZERO);
    let mut weights = Weights {
        planes: [T::ZERO; MAX_SUPPORT],
        rows: [T::ZERO; MAX_SUPPORT],
        columns: [zero; MAX_VECTORS],
    };
    let mut products = [zero; MAX_VECTORS];
    for sample in samples {
        evaluate::<S, T, W>(simd, kernel, sample.local, &mut weights);
        let re = T::Vector::<S>::splat(simd, sample.value.re);
        let im = T::Vector::<S>::splat(simd, sample.value.im);
        let value = re.zip_low(im);
        let mut slot = first_slot * slot_len;
        for plane in kernel_planes.clone() {
            for (product, &column) in products[..count].iter_mut().zip(&weights.columns) {
                *product = value * column * weights.planes[plane];
            }
            let tile = &mut slots[slot..slot + slot_len];
            for (row, &weight) in weights.rows[..W].iter().enumerate() {
                let weight = T::Vector::<S>::splat(simd, weight);
                let start =
                    (usize::from(sample.cell[0]) + row) * STRIDE + 2 * usize::from(sample.cell[1]);
                let cells = tile[start..start + count * lanes].chunks_exact_mut(lanes);
                for (cells, &product) in cells.zip(&products) {
                    let sum = T::Vector::<S>::from_slice(simd, cells);
                    product.mul_add(weight, sum).store_slice(cells);
                }
            }
            slot = if slot + slot_len == slots.len() {
                0
            } else {
                slot + slot_len
            };
        }
    }
}

#[inline(always)]
fn degrid_simd<S: Simd, T: Real, const W: usize>(
    simd: S,
    kernel: &Polynomials<T>,
    samples: &mut [Sample<T>],
    kernel_planes: Range<usize>,
    slots: &[T],
    first_slot: usize,
) {
    let slot_len = const { slot_len(W) };
    let lanes = T::Vector::<S>::LEN;
    let count = const { vectors(W, <T::Vector<S> as SimdBase<S>>::LEN) };
    let zero = T::Vector::<S>::splat(simd, T::ZERO);
    let mut weights = Weights {
        planes: [T::ZERO; MAX_SUPPORT],
        rows: [T::ZERO; MAX_SUPPORT],
        columns: [zero; MAX_VECTORS],
    };
    for sample in samples {
        evaluate::<S, T, W>(simd, kernel, sample.local, &mut weights);
        let mut totals = [zero; MAX_VECTORS];
        let mut slot = first_slot * slot_len;
        for plane in kernel_planes.clone() {
            let mut sums = [zero; MAX_VECTORS];
            let tile = &slots[slot..slot + slot_len];
            for (row, &weight) in weights.rows[..W].iter().enumerate() {
                let weight = T::Vector::<S>::splat(simd, weight);
                let start =
                    (usize::from(sample.cell[0]) + row) * STRIDE + 2 * usize::from(sample.cell[1]);
                let cells = tile[start..start + count * lanes].chunks_exact(lanes);
                for (sum, cells) in sums.iter_mut().zip(cells) {
                    *sum = T::Vector::<S>::from_slice(simd, cells).mul_add(weight, *sum);
                }
            }
            let weight = T::Vector::<S>::splat(simd, weights.planes[plane]);
            for (total, sum) in totals[..count].iter_mut().zip(sums) {
                *total = sum.mul_add(weight, *total);
            }
            slot = if slot + slot_len == slots.len() {
                0
            } else {
                slot + slot_len
            };
        }
        let mut total = zero;
        for (&sum, &column) in totals[..count].iter().zip(&weights.columns) {
            total = sum.mul_add(column, total);
        }
        sample.value.re += total.unzip_low(zero).reduce_sum();
        sample.value.im += total.unzip_high(zero).reduce_sum();
    }
}

/// Evaluates the kernel along all axes.
#[inline(always)]
fn evaluate<S: Simd, T: Real, const W: usize>(
    simd: S,
    kernel: &Polynomials<T>,
    local: [T; 3],
    weights: &mut Weights<T, T::Vector<S>>,
) {
    let lanes = T::Vector::<S>::LEN;
    let x = local.map(|x| T::Vector::<S>::splat(simd, x));
    for vector in 0..W.div_ceil(lanes) {
        let range = vector * lanes..(vector + 1) * lanes;
        let mut values = [T::Vector::<S>::from_slice(simd, &kernel.orders[0][range.clone()]); 3];
        for order in &kernel.orders[1..W + 4] {
            let coefficient = T::Vector::<S>::from_slice(simd, &order[range.clone()]);
            for (value, &x) in values.iter_mut().zip(&x) {
                *value = value.mul_add(x, coefficient);
            }
        }
        values[0].store_slice(&mut weights.rows[range.clone()]);
        values[2].store_slice(&mut weights.planes[range]);
        let (low, high) = values[1].interleave(values[1]);
        weights.columns[2 * vector] = low;
        weights.columns[2 * vector + 1] = high;
    }
    if !kernel.w_correction {
        weights.planes[0] = T::one();
    }
}

/// Adds the cells of a tile row to consecutive grid cells and clears them.
pub(super) fn drain_row<T: Real>(level: Level, cells: &mut [T], grid: &mut [Complex<T>]) {
    dispatch!(level, _ => {
        for (cell, sum) in cells.as_chunks_mut::<2>().0.iter_mut().zip(grid) {
            sum.re += cell[0];
            sum.im += cell[1];
            *cell = [T::ZERO; 2];
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::Parameters;
    use crate::real::Internal;

    /// Every instruction set that this CPU supports.
    fn levels() -> impl Iterator<Item = Level> {
        let best = Level::new();
        #[cfg(target_arch = "x86_64")]
        let others = [
            best.as_sse4_2().map(Level::Sse4_2),
            best.as_avx2().map(Level::Avx2),
        ];
        #[cfg(not(target_arch = "x86_64"))]
        let others = [None; 2];
        [Level::baseline(), best]
            .into_iter()
            .chain(others.into_iter().flatten())
    }

    /// Kernel values along one axis, without SIMD.
    fn scalar(kernel: &Polynomials<f64>, x: f64) -> Vec<f64> {
        (0..kernel.support)
            .map(|cell| {
                let orders = &kernel.orders[..Polynomials::<f64>::terms(kernel.support)];
                orders.iter().fold(0.0, |sum, order| sum * x + order[cell])
            })
            .collect()
    }

    fn check<T: Real>(level: Level, kernel: &Parameters) {
        let tolerance = if size_of::<T>() == 4 { 1e-5 } else { 1e-13 };
        let support = kernel.support;
        let value = Complex::new(0.8, -0.3);
        let local = [0.3, -0.7, 0.9];
        let first_slot = support - 2;
        let sample = Sample {
            value: Complex::new(T::from_f64_lossy(value.re), T::from_f64_lossy(value.im)),
            local: local.map(T::from_f64_lossy),
            // The last cell of a tile is where writes reach furthest.
            cell: [31, 31],
        };
        let polynomials = Polynomials::<T>::new(kernel, true);
        let mut slots = vec![T::ZERO; support * slot_len(support)];
        grid(
            level,
            &polynomials,
            &[sample],
            0..support,
            &mut slots,
            first_slot,
        );

        let [rows, columns, planes] = local.map(|x| scalar(&Polynomials::new(kernel, true), x));
        let mut expected = vec![0.0; slots.len()];
        for (plane, a) in planes.iter().enumerate() {
            let slot = (first_slot + plane) % support * slot_len(support);
            for (row, b) in rows.iter().enumerate() {
                for (column, c) in columns.iter().enumerate() {
                    let cell = slot + (31 + row) * STRIDE + 2 * (31 + column);
                    expected[cell] = value.re * a * b * c;
                    expected[cell + 1] = value.im * a * b * c;
                }
            }
        }
        for (&actual, expected) in slots.iter().zip(&expected) {
            assert!((actual.to_f64_exact() - expected).abs() < tolerance);
        }

        // Interpolating the gridded sample yields the squared norm of the kernel.
        let mut samples = [Sample {
            value: Complex::ZERO,
            ..sample
        }];
        degrid(
            level,
            &polynomials,
            &mut samples,
            0..support,
            &slots,
            first_slot,
        );
        let norm: f64 = [rows, columns, planes]
            .iter()
            .map(|weights| weights.iter().map(|x| x * x).sum::<f64>())
            .product();
        let result = samples[0].value;
        assert!((result.re.to_f64_exact() - value.re * norm).abs() < tolerance * norm);
        assert!((result.im.to_f64_exact() - value.im * norm).abs() < tolerance * norm);
    }

    #[test]
    fn all_instruction_sets_and_supports_agree() {
        for level in levels() {
            for kernel in f64::WIDE_KERNELS {
                check::<f64>(level, kernel);
            }
            for kernel in f32::WIDE_KERNELS {
                check::<f32>(level, kernel);
            }
        }
    }
}
