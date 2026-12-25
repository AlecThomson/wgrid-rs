//! Corrections that apply to the image as a whole.

use fearless_simd::{Level, dispatch};
use rayon::prelude::*;

use crate::Real;
use crate::image::n_minus_one;
use crate::kernel::{Correction, Parameters};
use crate::layout::{Axis, Layout};

/// Undoes the effect of the gridding kernel on an image, and divides by `n` if requested.
///
/// The pixels along the rows of the grid are contiguous.
pub(crate) fn correct<T: Real>(layout: &Layout, kernel: &Parameters, image: &mut [T]) {
    let level = Level::new();
    let Layout { rows, columns, .. } = layout;
    let correction = Correction::new(kernel);
    let [along_rows, along_columns] = [rows, columns].map(|axis| along(&correction, axis));
    image
        .par_chunks_exact_mut(rows.pixels)
        .enumerate()
        .for_each_init(
            || (vec![0.0; rows.pixels], vec![1.0; rows.pixels]),
            |(offsets, factors), (pixel, image)| {
                let column = columns.direction(pixel);
                dispatch!(level, _ => {
                    if let Some(planes) = layout.w_planes {
                        for (pixel, offset) in offsets.iter_mut().enumerate() {
                            let row = rows.direction(pixel);
                            *offset = layout.screen(row, column, planes.shift) * planes.step;
                        }
                        correction.evaluate(offsets, factors);
                    }
                    if layout.divide_by_n {
                        for (pixel, factor) in factors.iter_mut().enumerate() {
                            let n = n_minus_one([rows.direction(pixel), column]) + 1.0;
                            *factor = if n > 0.0 { *factor / n } else { 0.0 };
                        }
                    }
                    for ((value, factor), along) in image.iter_mut().zip(factors).zip(&along_rows) {
                        *value *= T::from_f64_lossy(*factor * along * along_columns[pixel]);
                    }
                });
            },
        );
}

/// Factors that undo the effect of the gridding kernel along an axis.
pub(crate) fn along(correction: &Correction, axis: &Axis) -> Vec<f64> {
    let offsets: Vec<f64> = (0..axis.pixels).map(|pixel| axis.offset(pixel)).collect();
    let mut factors = vec![0.0; axis.pixels];
    correction.evaluate(&offsets, &mut factors);
    factors
}
