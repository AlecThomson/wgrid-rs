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
#[derive(Debug, Clone)]
pub struct Baselines<'a> {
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

impl<'a> Baselines<'a> {
    /// Describes rows that all cover the same `frequencies`, given in Hz.
    ///
    /// `uvw` is in metres.
    ///
    /// # Errors
    ///
    /// Fails if a coordinate is not finite, or if the frequencies are not positive, finite and
    /// sorted in either direction.
    pub fn uniform(
        uvw: impl Into<Cow<'a, [[f64; 3]]>>,
        frequencies: impl Into<Cow<'a, [f64]>>,
    ) -> Result<Self, Error> {
        let (uvw, frequencies) = (uvw.into(), frequencies.into());
        check_uvw(&uvw)?;
        check_band(0, &frequencies)?;
        Ok(Self {
            uvw,
            frequencies,
            signs: [1.0; 3],
            layout: Layout::Uniform,
        })
    }

    /// Describes rows that each cover one of several bands, as produced by baseline-dependent
    /// averaging.
    ///
    /// `frequencies` concatenates the bands, whose lengths are `band_sizes`.
    ///
    /// # Errors
    ///
    /// Fails under the conditions of [`Baselines::uniform`], or if the array lengths or band
    /// indices are inconsistent.
    pub fn ragged(
        uvw: impl Into<Cow<'a, [[f64; 3]]>>,
        band_of_row: impl Into<Cow<'a, [usize]>>,
        band_sizes: &[usize],
        frequencies: impl Into<Cow<'a, [f64]>>,
    ) -> Result<Self, Error> {
        let (uvw, band_of_row, frequencies) = (uvw.into(), band_of_row.into(), frequencies.into());
        check_uvw(&uvw)?;
        if band_of_row.len() != uvw.len() {
            return Err(Error::BandIndexCount {
                rows: uvw.len(),
                bands: band_of_row.len(),
            });
        }
        let band_offsets = offsets(band_sizes.iter().copied());
        let expected = band_offsets[band_sizes.len()];
        if expected != frequencies.len() {
            return Err(Error::FrequencyCount {
                expected,
                actual: frequencies.len(),
            });
        }
        for (band, range) in band_offsets.windows(2).enumerate() {
            check_band(band, &frequencies[range[0]..range[1]])?;
        }
        if let Some((row, &band)) = band_of_row
            .iter()
            .enumerate()
            .find(|&(_, &band)| band >= band_sizes.len())
        {
            return Err(Error::UnknownBand { row, band });
        }
        let row_offsets = offsets(band_of_row.iter().map(|&band| band_sizes[band]));
        Ok(Self {
            uvw,
            frequencies,
            signs: [1.0; 3],
            layout: Layout::Ragged {
                band_of_row,
                band_offsets,
                row_offsets,
            },
        })
    }

    /// Negates u, v or w wherever `flips` is true, for data with other sign conventions.
    #[must_use]
    pub fn with_flips(self, flips: [bool; 3]) -> Self {
        let signs = flips.map(|flip| if flip { -1.0 } else { 1.0 });
        Self { signs, ..self }
    }

    /// Baseline coordinates of `row` in metres, after any flips.
    ///
    /// # Panics
    ///
    /// Panics if `row` is out of range.
    #[must_use]
    #[inline]
    pub fn uvw(&self, row: usize) -> [f64; 3] {
        let uvw = &self.uvw[row];
        std::array::from_fn(|axis| self.signs[axis] * uvw[axis])
    }

    /// Number of rows.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.uvw.len()
    }

    /// Total number of visibilities.
    #[must_use]
    pub fn visibilities(&self) -> usize {
        match &self.layout {
            Layout::Uniform => self.uvw.len() * self.frequencies.len(),
            Layout::Ragged { row_offsets, .. } => row_offsets[self.uvw.len()],
        }
    }

    /// Number of frequency bands.
    #[must_use]
    pub const fn bands(&self) -> usize {
        match &self.layout {
            Layout::Uniform => 1,
            Layout::Ragged { band_offsets, .. } => band_offsets.len() - 1,
        }
    }

    /// Channel frequencies of `band`, in Hz.
    ///
    /// # Panics
    ///
    /// Panics if `band` is out of range.
    #[must_use]
    pub fn band(&self, band: usize) -> &[f64] {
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
    ///
    /// # Panics
    ///
    /// Panics if `row` is out of range.
    #[must_use]
    pub fn band_of_row(&self, row: usize) -> usize {
        assert!(row < self.uvw.len(), "row {row} out of range");
        match &self.layout {
            Layout::Uniform => 0,
            Layout::Ragged { band_of_row, .. } => band_of_row[row],
        }
    }

    /// Indices of the visibilities that belong to `row`.
    ///
    /// # Panics
    ///
    /// Panics if `row` is out of range.
    #[must_use]
    pub fn visibility_range(&self, row: usize) -> Range<usize> {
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

    #[test]
    fn uniform_rows_share_one_band() {
        let baselines = Baselines::uniform(&UVW, &[1e9, 2e9]).expect("valid baselines");
        assert_eq!(baselines.visibilities(), 6);
        assert_eq!(baselines.bands(), 1);
        assert_eq!(baselines.band_of_row(2), 0);
        assert_eq!(baselines.visibility_range(1), 2..4);
    }

    #[test]
    fn ragged_rows_follow_their_band() {
        let baselines = Baselines::ragged(&UVW, &[1, 0, 1], &[1, 3], &[1e9, 2e9, 3e9, 4e9])
            .expect("valid baselines");
        assert_eq!(baselines.visibilities(), 7);
        assert_eq!(baselines.band(1), [2e9, 3e9, 4e9]);
        assert_eq!(baselines.visibility_range(0), 0..3);
        assert_eq!(baselines.visibility_range(1), 3..4);
        assert_eq!(baselines.visibility_range(2), 4..7);
    }

    #[test]
    fn flips_negate_coordinates() {
        let baselines = Baselines::uniform(&UVW, &[1e9])
            .expect("valid baselines")
            .with_flips([false, true, true]);
        let difference: f64 = (baselines.uvw(1).iter())
            .zip([4.0, -5.0, -6.0])
            .map(|(actual, expected)| (actual - expected).abs())
            .sum();
        assert!(difference < 1e-15);
    }

    #[test]
    fn rejects_inconsistent_input() {
        let error = |result: Result<Baselines<'_>, Error>| result.expect_err("invalid baselines");
        assert_eq!(
            error(Baselines::uniform(&[[0.0; 3], [f64::NAN; 3]], &[1e9])),
            Error::Uvw { row: 1 }
        );
        for frequencies in [&[1e9, 3e9, 2e9][..], &[0.0], &[f64::NAN], &[-1e9, 1e9]] {
            assert_eq!(
                error(Baselines::uniform(&UVW, frequencies)),
                Error::Frequencies { band: 0 }
            );
        }
        assert_eq!(
            error(Baselines::ragged(&UVW, &[0, 0], &[1], &[1e9])),
            Error::BandIndexCount { rows: 3, bands: 2 }
        );
        assert_eq!(
            error(Baselines::ragged(&UVW, &[0; 3], &[2], &[1e9])),
            Error::FrequencyCount {
                expected: 2,
                actual: 1
            }
        );
        assert_eq!(
            error(Baselines::ragged(&UVW, &[0, 1, 0], &[1], &[1e9])),
            Error::UnknownBand { row: 1, band: 1 }
        );
    }
}
