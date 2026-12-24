use std::f64::consts::TAU;

use num_complex::Complex64;
use wgridrs::{Baselines, Image, SPEED_OF_LIGHT, WTerm, n_minus_one};

/// One pixel, prepared for evaluating the measurement equation.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Pixel {
    pub(crate) direction: [f64; 2],
    /// Factor from the division by `n`.
    pub(crate) weight: f64,
    n_minus_one: f64,
}

impl Pixel {
    pub(crate) fn new(geometry: &Image, w_term: WTerm, index: usize) -> Self {
        let columns = geometry.size[1];
        let position = [index / columns, index % columns];
        let direction = std::array::from_fn(|axis| {
            let offset = position[axis] as f64 - (geometry.size[axis] / 2) as f64;
            geometry.centre[axis] + offset * geometry.pixel_size[axis]
        });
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

/// The visibilities of one row.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Row<'a> {
    uvw: [f64; 3],
    frequencies: &'a [f64],
    /// Index of the first visibility.
    start: usize,
}

impl Row<'_> {
    pub(crate) const fn len(&self) -> usize {
        self.frequencies.len()
    }

    /// Indices and coordinates, in wavelengths, of the visibilities.
    pub(crate) fn channels(&self) -> impl Iterator<Item = (usize, [f64; 3])> {
        (self.start..)
            .zip(self.frequencies)
            .map(|(index, frequency)| (index, self.uvw.map(|x| x * (frequency / SPEED_OF_LIGHT))))
    }
}

pub(crate) fn rows<'a>(baselines: &'a Baselines<'_>) -> Vec<Row<'a>> {
    let mut start = 0;
    (baselines.uvw.iter().enumerate())
        .map(|(row, uvw)| {
            let frequencies = baselines
                .bands
                .as_ref()
                .map_or(&*baselines.frequencies, |bands| {
                    let (before, sizes) = bands.sizes.split_at(bands.of_row[row]);
                    &baselines.frequencies[before.iter().sum()..][..sizes[0]]
                });
            let uvw = std::array::from_fn(|i| if baselines.flip[i] { -uvw[i] } else { uvw[i] });
            let row = Row {
                uvw,
                frequencies,
                start,
            };
            start += row.len();
            row
        })
        .collect()
}
