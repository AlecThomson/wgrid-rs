//! Direct evaluation of the full-polarisation measurement equation with A-terms.
//!
//! A visibility between stations `p` and `q` observes the sky coherency `B` as
//! `∑ A_p B A_qᴴ exp(−i phase) / n`, where the A-term `A` is the response of a station towards a
//! pixel. Coherencies are Hermitian, so gridding returns the Hermitian part of its sum. This
//! corresponds to taking the real part in the scalar case.

use num_complex::Complex64;
use rayon::prelude::*;
use wgridrs::{Baselines, Image, WTerm};

use crate::Jones;
use crate::phase::{Pixel, rows};

/// The A-terms that apply to one row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RowStations {
    /// The two stations `[p, q]` that form the baseline.
    pub stations: [usize; 2],
    /// Interval over which the A-terms are constant.
    pub slot: usize,
}

/// Response of every station over the image.
#[derive(Debug, Clone, Copy)]
pub struct ATerms<'a, F> {
    /// Stations and interval of each row.
    pub rows: &'a [RowStations],
    /// Returns the response for `(slot, station, [l, m])`.
    pub response: F,
}

impl<F> ATerms<'_, F>
where
    F: Fn(usize, usize, [f64; 2]) -> Jones,
{
    fn pair(&self, row: usize, direction: [f64; 2]) -> [Jones; 2] {
        let RowStations { stations, slot } = self.rows[row];
        stations.map(|station| (self.response)(slot, station, direction))
    }
}

/// Computes the dirty coherency image of `visibilities`.
///
/// # Panics
///
/// Panics if the number of visibilities or A-term rows does not match `baselines`.
#[must_use]
pub fn grid<F>(
    baselines: &Baselines<'_>,
    geometry: &Image,
    w_term: WTerm,
    a_terms: &ATerms<'_, F>,
    visibilities: &[Jones],
) -> Vec<Jones>
where
    F: Fn(usize, usize, [f64; 2]) -> Jones + Sync,
{
    assert_eq!(visibilities.len(), baselines.visibilities());
    let rows = rows(baselines);
    assert_eq!(a_terms.rows.len(), rows.len());
    (0..geometry.pixels())
        .into_par_iter()
        .map(|index| {
            let pixel = Pixel::new(geometry, w_term, index);
            let mut sum = Jones::default();
            for (index, row) in rows.iter().enumerate() {
                let mut row_sum = Jones::default();
                for (k, uvw) in row.channels() {
                    row_sum += visibilities[k] * pixel.phasor(uvw);
                }
                let [p, q] = a_terms.pair(index, pixel.direction);
                sum += p.adjoint() * row_sum * q;
            }
            sum.hermitian_part() * Complex64::from(pixel.weight)
        })
        .collect()
}

/// Predicts visibilities from a coherency `image`.
///
/// This is the adjoint of [`grid`] for Hermitian images, under the inner product
/// `Re tr(Xᴴ Y)`.
///
/// # Panics
///
/// Panics if the number of pixels does not match `geometry`, or the number of A-term rows does
/// not match `baselines`.
#[must_use]
pub fn degrid<F>(
    baselines: &Baselines<'_>,
    geometry: &Image,
    w_term: WTerm,
    a_terms: &ATerms<'_, F>,
    image: &[Jones],
) -> Vec<Jones>
where
    F: Fn(usize, usize, [f64; 2]) -> Jones + Sync,
{
    assert_eq!(image.len(), geometry.pixels());
    let rows = rows(baselines);
    assert_eq!(a_terms.rows.len(), rows.len());
    rows.par_iter()
        .enumerate()
        .flat_map_iter(|(row_index, row)| {
            let mut predicted = vec![Jones::default(); row.len()];
            for (index, &coherency) in image.iter().enumerate() {
                let pixel = Pixel::new(geometry, w_term, index);
                let [p, q] = a_terms.pair(row_index, pixel.direction);
                let apparent = p * coherency * q.adjoint() * Complex64::from(pixel.weight);
                for (visibility, (_, uvw)) in predicted.iter_mut().zip(row.channels()) {
                    *visibility += apparent * pixel.phasor(uvw).conj();
                }
            }
            predicted
        })
        .collect()
}
