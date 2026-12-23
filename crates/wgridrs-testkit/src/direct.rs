//! Direct evaluation of the scalar measurement equation.

use num_complex::Complex64;
use rayon::prelude::*;
use wgridrs::{Baselines, ImageGeometry, WTerm};

use crate::phase::{Pixel, channels};

/// Computes the dirty image of `visibilities`.
///
/// # Panics
///
/// Panics if the number of visibilities does not match `baselines`.
#[must_use]
pub fn grid(
    baselines: &Baselines<'_>,
    geometry: &ImageGeometry,
    w_term: WTerm,
    visibilities: &[Complex64],
) -> Vec<f64> {
    assert_eq!(visibilities.len(), baselines.visibilities());
    (0..geometry.pixels())
        .into_par_iter()
        .map(|index| {
            let pixel = Pixel::new(geometry, w_term, index);
            let sum: f64 = (0..baselines.rows())
                .flat_map(|row| channels(baselines, row))
                .map(|(k, uvw)| (visibilities[k] * pixel.phasor(uvw)).re)
                .sum();
            sum * pixel.weight
        })
        .collect()
}

/// Predicts visibilities from `image`. This is the adjoint of [`grid`].
///
/// # Panics
///
/// Panics if the number of pixels does not match `geometry`.
#[must_use]
pub fn degrid(
    baselines: &Baselines<'_>,
    geometry: &ImageGeometry,
    w_term: WTerm,
    image: &[f64],
) -> Vec<Complex64> {
    assert_eq!(image.len(), geometry.pixels());
    let pixels: Vec<(Pixel, f64)> = image
        .iter()
        .enumerate()
        .map(|(index, value)| {
            let pixel = Pixel::new(geometry, w_term, index);
            (pixel, value * pixel.weight)
        })
        .collect();
    (0..baselines.rows())
        .into_par_iter()
        .flat_map_iter(|row| channels(baselines, row))
        .map(|(_, uvw)| {
            pixels
                .iter()
                .map(|(pixel, value)| pixel.phasor(uvw).conj() * value)
                .sum()
        })
        .collect()
}
