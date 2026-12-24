//! Direct evaluation of the scalar measurement equation.

use num_complex::Complex64;
use rayon::prelude::*;
use wgridrs::{Baselines, Image, WTerm};

use crate::phase::{Pixel, Row, rows};

/// Computes the dirty image of `visibilities`.
///
/// # Panics
///
/// Panics if the number of visibilities does not match `baselines`.
#[must_use]
pub fn grid(
    baselines: &Baselines<'_>,
    geometry: &Image,
    w_term: WTerm,
    visibilities: &[Complex64],
) -> Vec<f64> {
    assert_eq!(visibilities.len(), baselines.visibilities());
    let rows = rows(baselines);
    (0..geometry.pixels())
        .into_par_iter()
        .map(|index| {
            let pixel = Pixel::new(geometry, w_term, index);
            let sum: f64 = rows
                .iter()
                .flat_map(Row::channels)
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
    geometry: &Image,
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
    rows(baselines)
        .par_iter()
        .flat_map_iter(Row::channels)
        .map(|(_, uvw)| {
            pixels
                .iter()
                .map(|(pixel, value)| pixel.phasor(uvw).conj() * value)
                .sum()
        })
        .collect()
}
