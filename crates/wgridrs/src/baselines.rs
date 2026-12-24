use std::borrow::Cow;
use std::ops::Range;

use crate::Error;

/// Speed of light in vacuum, in metres per second.
pub const SPEED_OF_LIGHT: f64 = 299_792_458.0;

/// Coordinates of a set of visibilities.
///
/// Each row is one baseline at one time and covers all channels of one frequency band.
/// Visibilities are stored contiguously, row by row, with frequency varying fastest.
///
/// The arrays can be borrowed or owned.
///
/// ```
/// use wgridrs::Baselines;
///
/// let uvw = [[100.0, 20.0, 5.0], [-30.0, 80.0, 12.0]];
/// let baselines = Baselines {
///     uvw: (&uvw).into(),
///     frequencies: vec![1.0e9, 1.1e9].into(),
///     ..Baselines::default()
/// };
/// ```
#[derive(Debug, Clone, Default)]
pub struct Baselines<'a> {
    /// Baseline coordinates in metres.
    pub uvw: Cow<'a, [[f64; 3]]>,
    /// Channel frequencies in Hz, sorted in either direction. If there are several bands, they
    /// follow one another, and each is sorted.
    pub frequencies: Cow<'a, [f64]>,
    /// For rows that differ in their channels, as after baseline-dependent averaging. By default,
    /// every row covers all frequencies.
    pub bands: Option<Bands<'a>>,
    /// Negates u, v or w, for data with other sign conventions.
    pub flip: [bool; 3],
}

/// Division of the frequencies into bands.
#[derive(Debug, Clone, Default)]
pub struct Bands<'a> {
    /// Index of the band that each row covers.
    pub of_row: Cow<'a, [usize]>,
    /// Number of channels in each band.
    pub sizes: Cow<'a, [usize]>,
}

impl Baselines<'_> {
    /// Total number of visibilities.
    ///
    /// Ignores rows that refer to an unknown band, which [`plan`](crate::plan()) reports.
    #[must_use]
    pub fn visibilities(&self) -> usize {
        self.bands.as_ref().map_or_else(
            || self.uvw.len() * self.frequencies.len(),
            |Bands { of_row, sizes }| of_row.iter().filter_map(|&band| sizes.get(band)).sum(),
        )
    }
}

/// [`Baselines`] that have been checked, with the position of each row.
#[derive(Debug, Clone)]
pub(crate) struct Coordinates<'a> {
    uvw: Cow<'a, [[f64; 3]]>,
    frequencies: Cow<'a, [f64]>,
    signs: [f64; 3],
    layout: Layout<'a>,
}

#[derive(Debug, Clone)]
enum Layout<'a> {
    /// Every row covers all frequencies.
    Uniform,
    /// Rows refer to bands of differing size.
    Ragged {
        band_of_row: Cow<'a, [usize]>,
        /// Start of each band in `frequencies`, followed by the total.
        band_offsets: Vec<usize>,
        /// Start of each row in the visibilities, followed by the total.
        row_offsets: Vec<usize>,
    },
}

impl<'a> Layout<'a> {
    fn uniform(frequencies: &[f64]) -> Result<Self, Error> {
        check_band(0, frequencies)?;
        Ok(Self::Uniform)
    }

    fn ragged(bands: Bands<'a>, rows: usize, frequencies: &[f64]) -> Result<Self, Error> {
        let Bands { of_row, sizes } = bands;
        if of_row.len() != rows {
            return Err(Error::BandIndexCount {
                rows,
                bands: of_row.len(),
            });
        }
        let band_offsets = offsets(sizes.iter().copied());
        let expected = band_offsets[sizes.len()];
        if expected != frequencies.len() {
            return Err(Error::FrequencyCount {
                expected,
                actual: frequencies.len(),
            });
        }
        for (band, range) in band_offsets.windows(2).enumerate() {
            check_band(band, &frequencies[range[0]..range[1]])?;
        }
        let unknown = (of_row.iter().enumerate()).find(|&(_, &band)| band >= sizes.len());
        if let Some((row, &band)) = unknown {
            return Err(Error::UnknownBand { row, band });
        }
        let row_offsets = offsets(of_row.iter().map(|&band| sizes[band]));
        Ok(Self::Ragged {
            band_of_row: of_row,
            band_offsets,
            row_offsets,
        })
    }
}

impl<'a> Coordinates<'a> {
    /// Fails if a coordinate is not finite, if the frequencies of a band are not positive, finite
    /// and sorted, or if the array lengths or band indices are inconsistent.
    pub(crate) fn new(baselines: Baselines<'a>) -> Result<Self, Error> {
        let Baselines {
            uvw,
            frequencies,
            bands,
            flip,
        } = baselines;
        check_uvw(&uvw)?;
        let layout = bands.map_or_else(
            || Layout::uniform(&frequencies),
            |bands| Layout::ragged(bands, uvw.len(), &frequencies),
        )?;
        Ok(Self {
            uvw,
            frequencies,
            signs: flip.map(|flip| if flip { -1.0 } else { 1.0 }),
            layout,
        })
    }

    /// Baseline coordinates of `row` in metres, after any flips.
    #[inline]
    pub(crate) fn uvw(&self, row: usize) -> [f64; 3] {
        let uvw = &self.uvw[row];
        std::array::from_fn(|axis| self.signs[axis] * uvw[axis])
    }

    /// Number of rows.
    pub(crate) fn rows(&self) -> usize {
        self.uvw.len()
    }

    /// Total number of visibilities.
    pub(crate) fn visibilities(&self) -> usize {
        match &self.layout {
            Layout::Uniform => self.uvw.len() * self.frequencies.len(),
            Layout::Ragged { row_offsets, .. } => row_offsets[self.uvw.len()],
        }
    }

    /// Number of frequency bands.
    pub(crate) const fn bands(&self) -> usize {
        match &self.layout {
            Layout::Uniform => 1,
            Layout::Ragged { band_offsets, .. } => band_offsets.len() - 1,
        }
    }

    /// Channel frequencies of `band`, in Hz.
    pub(crate) fn band(&self, band: usize) -> &[f64] {
        match &self.layout {
            Layout::Uniform => {
                assert_eq!(band, 0, "uniform baselines have a single band");
                &self.frequencies
            }
            Layout::Ragged { band_offsets, .. } => {
                &self.frequencies[band_offsets[band]..band_offsets[band + 1]]
            }
        }
    }

    /// Index of the band covered by `row`.
    pub(crate) fn band_of_row(&self, row: usize) -> usize {
        assert!(row < self.uvw.len(), "row {row} out of range");
        match &self.layout {
            Layout::Uniform => 0,
            Layout::Ragged { band_of_row, .. } => band_of_row[row],
        }
    }

    /// Indices of the visibilities that belong to `row`.
    pub(crate) fn visibility_range(&self, row: usize) -> Range<usize> {
        assert!(row < self.uvw.len(), "row {row} out of range");
        match &self.layout {
            Layout::Uniform => {
                let channels = self.frequencies.len();
                row * channels..(row + 1) * channels
            }
            Layout::Ragged { row_offsets, .. } => row_offsets[row]..row_offsets[row + 1],
        }
    }
}

fn check_uvw(uvw: &[[f64; 3]]) -> Result<(), Error> {
    uvw.iter()
        .position(|uvw| !uvw.iter().all(|x| x.is_finite()))
        .map_or(Ok(()), |row| Err(Error::Uvw { row }))
}

fn check_band(band: usize, frequencies: &[f64]) -> Result<(), Error> {
    let sorted = frequencies.is_sorted() || frequencies.is_sorted_by(|a, b| a >= b);
    let valid = sorted && frequencies.iter().all(|f| f.is_finite() && *f > 0.0);
    if valid {
        Ok(())
    } else {
        Err(Error::Frequencies { band })
    }
}

/// Running sum of `sizes`, starting at zero.
fn offsets(sizes: impl Iterator<Item = usize>) -> Vec<usize> {
    std::iter::once(0)
        .chain(sizes.scan(0, |total, size| {
            *total += size;
            Some(*total)
        }))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const UVW: [[f64; 3]; 3] = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]];

    fn uniform<'a>(uvw: &'a [[f64; 3]], frequencies: &'a [f64]) -> Baselines<'a> {
        Baselines {
            uvw: uvw.into(),
            frequencies: frequencies.into(),
            ..Baselines::default()
        }
    }

    fn ragged<'a>(
        of_row: &'a [usize],
        sizes: &'a [usize],
        frequencies: &'a [f64],
    ) -> Baselines<'a> {
        Baselines {
            bands: Some(Bands {
                of_row: of_row.into(),
                sizes: sizes.into(),
            }),
            ..uniform(&UVW, frequencies)
        }
    }

    #[test]
    fn uniform_rows_share_one_band() {
        let coordinates = Coordinates::new(uniform(&UVW, &[1e9, 2e9])).expect("valid baselines");
        assert_eq!(coordinates.visibilities(), 6);
        assert_eq!(coordinates.bands(), 1);
        assert_eq!(coordinates.band_of_row(2), 0);
        assert_eq!(coordinates.visibility_range(1), 2..4);
    }

    #[test]
    fn ragged_rows_follow_their_band() {
        let baselines = ragged(&[1, 0, 1], &[1, 3], &[1e9, 2e9, 3e9, 4e9]);
        assert_eq!(baselines.visibilities(), 7);
        let coordinates = Coordinates::new(baselines).expect("valid baselines");
        assert_eq!(coordinates.visibilities(), 7);
        assert_eq!(coordinates.band(1), [2e9, 3e9, 4e9]);
        assert_eq!(coordinates.visibility_range(0), 0..3);
        assert_eq!(coordinates.visibility_range(1), 3..4);
        assert_eq!(coordinates.visibility_range(2), 4..7);
    }

    #[test]
    fn flips_negate_coordinates() {
        let baselines = Baselines {
            flip: [false, true, true],
            ..uniform(&UVW, &[1e9])
        };
        let coordinates = Coordinates::new(baselines).expect("valid baselines");
        let difference: f64 = (coordinates.uvw(1).iter())
            .zip([4.0, -5.0, -6.0])
            .map(|(actual, expected)| (actual - expected).abs())
            .sum();
        assert!(difference < 1e-15);
    }

    #[test]
    fn rejects_inconsistent_input() {
        let error = |baselines| Coordinates::new(baselines).expect_err("invalid baselines");
        assert_eq!(
            error(uniform(&[[0.0; 3], [f64::NAN; 3]], &[1e9])),
            Error::Uvw { row: 1 }
        );
        for frequencies in [&[1e9, 3e9, 2e9][..], &[0.0], &[f64::NAN], &[-1e9, 1e9]] {
            assert_eq!(
                error(uniform(&UVW, frequencies)),
                Error::Frequencies { band: 0 }
            );
        }
        assert_eq!(
            error(ragged(&[0, 0], &[1], &[1e9])),
            Error::BandIndexCount { rows: 3, bands: 2 }
        );
        assert_eq!(
            error(ragged(&[0; 3], &[2], &[1e9])),
            Error::FrequencyCount {
                expected: 2,
                actual: 1
            }
        );
        assert_eq!(
            error(ragged(&[0, 1, 0], &[1], &[1e9])),
            Error::UnknownBand { row: 1, band: 1 }
        );
    }
}
