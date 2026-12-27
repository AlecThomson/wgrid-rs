//! Corrections that apply to the image as a whole.

use fearless_simd::{Level, dispatch};
use rayon::prelude::*;

use crate::Real;
use crate::image::n_minus_one;
use crate::kernel::{Correction, Parameters};
use crate::layout::Layout;
#[cfg(feature = "gpu")]
use crate::taper::Taper;

/// What visibilities on the grid have been multiplied by, as seen from the image.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Attenuation<'p> {
    /// The transform of the gridding kernel.
    Kernel(&'p Parameters),
    /// The taper of subgrids, which does not act along w.
    #[cfg(feature = "gpu")]
    Taper(Taper),
}

/// Factors that undo an [`Attenuation`].
#[derive(Debug)]
pub(crate) struct Factors {
    pub(crate) rows: Vec<f64>,
    pub(crate) columns: Vec<f64>,
    /// Absent if nothing acts along w.
    pub(crate) w: Option<Correction>,
}

impl Factors {
    pub(crate) fn new(layout: &Layout, attenuation: Attenuation<'_>) -> Self {
        let Layout { rows, columns, .. } = layout;
        let offsets = [rows, columns].map(|axis| {
            (0..axis.pixels)
                .map(|pixel| axis.offset(pixel))
                .collect::<Vec<_>>()
        });
        let ([rows, columns], w) = match attenuation {
            Attenuation::Kernel(kernel) => {
                let correction = Correction::new(kernel);
                let factors = offsets.map(|offsets| {
                    let mut factors = vec![0.0; offsets.len()];
                    correction.evaluate(&offsets, &mut factors);
                    factors
                });
                (factors, layout.w_planes.map(|_| correction))
            }
            #[cfg(feature = "gpu")]
            Attenuation::Taper(taper) => {
                let factor = |x| taper.evaluate(x).recip();
                let factors = offsets.map(|offsets| offsets.into_iter().map(factor).collect());
                (factors, None)
            }
        };
        Self { rows, columns, w }
    }
}

/// Undoes an attenuation of the image, and divides by `n` if requested.
///
/// The pixels along the rows of the grid are contiguous.
pub(crate) fn correct<T: Real>(layout: &Layout, attenuation: Attenuation<'_>, image: &mut [T]) {
    let level = Level::new();
    let Layout { rows, columns, .. } = layout;
    let Factors {
        rows: along_rows,
        columns: along_columns,
        w: along_w,
    } = Factors::new(layout, attenuation);
    image
        .par_chunks_exact_mut(rows.pixels)
        .enumerate()
        .for_each_init(
            || [(); 2].map(|()| vec![0.0; rows.pixels]),
            |[offsets, factors], (pixel, image)| {
                let column = columns.direction(pixel);
                dispatch!(level, _ => {
                    if let Some((planes, along_w)) = layout.w_planes.zip(along_w.as_ref()) {
                        for (pixel, offset) in offsets.iter_mut().enumerate() {
                            let row = rows.direction(pixel);
                            *offset = layout.screen(row, column, planes.shift) * planes.step;
                        }
                        along_w.evaluate(offsets, factors);
                    } else {
                        factors.fill(1.0);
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
