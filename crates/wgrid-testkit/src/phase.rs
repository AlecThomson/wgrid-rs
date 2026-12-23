use std::f64::consts::TAU;

use num_complex::Complex64;
use wgrid::{Baselines, ImageGeometry, SPEED_OF_LIGHT, WTerm, n_minus_one};

/// One pixel, prepared for evaluating the measurement equation.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Pixel {
    pub(crate) direction: [f64; 2],
    /// Factor from the division by `n`.
    pub(crate) weight: f64,
    n_minus_one: f64,
}

impl Pixel {
    pub(crate) fn new(geometry: &ImageGeometry, w_term: WTerm, index: usize) -> Self {
        let columns = geometry.size()[1];
        let direction = geometry.direction([index / columns, index % columns]);
        let (n_minus_one, weight) = match w_term {
            WTerm::Neglect => (0.0, 1.0),
            WTerm::Correct { divide_by_n } => {
                let nm1 = n_minus_one(direction);
                let n = nm1 + 1.0;
                let weight = match (divide_by_n, n > 0.0) {
                    (false, _) => 1.0,
                    (true, true) => n.recip(),
                    (true, false) => 0.0,
                };
                (nm1, weight)
            }
        };
        Self {
            direction,
            weight,
            n_minus_one,
        }
    }

    /// Phasor applied when gridding. Degridding applies its conjugate.
    pub(crate) fn phasor(&self, [u, v, w]: [f64; 3]) -> Complex64 {
        let [l, m] = self.direction;
        let turns = u * l + v * m - w * self.n_minus_one;
        Complex64::cis(TAU * (turns - turns.round()))
    }
}

/// Indices and coordinates, in wavelengths, of the visibilities in `row`.
pub(crate) fn channels(
    baselines: &Baselines<'_>,
    row: usize,
) -> impl Iterator<Item = (usize, [f64; 3])> {
    let uvw = baselines.uvw()[row];
    let frequencies = baselines.band(baselines.band_of_row(row));
    baselines
        .visibility_range(row)
        .zip(frequencies)
        .map(move |(index, frequency)| (index, uvw.map(|x| x * (frequency / SPEED_OF_LIGHT))))
}
