//! Responses of the stations that depend on direction, also called A-terms.

use std::borrow::Cow;

use num_complex::Complex;
use rayon::prelude::*;

use crate::layout::{MAX_CELLS, to_count};
use crate::{Device, Error, Image};

/// Which correlations a plan with [`ATerms`] uses, and which images it has.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum Polarisation {
    /// The diagonal correlations, XX and YY or RR and LL, and the image of Stokes I, their average.
    #[default]
    Intensity,
    /// All four correlations, XX, XY, YX and YY, and the images of Stokes I, Q, U and V.
    Full,
}

impl Polarisation {
    /// Number of visibilities for each row and channel.
    #[must_use]
    pub const fn correlations(self) -> usize {
        match self {
            Self::Intensity => 2,
            Self::Full => 4,
        }
    }

    /// Number of images.
    #[must_use]
    pub const fn images(self) -> usize {
        match self {
            Self::Intensity => 1,
            Self::Full => 4,
        }
    }

    /// Number of images that [`weight_image`](crate::weight_image) computes.
    #[must_use]
    pub const fn weight_images(self) -> usize {
        self.images() * (self.images() + 1) / 2
    }
}

/// Response of a station in one direction, by feed and polarisation of the sky.
pub(crate) type Jones = [[Complex<f32>; 2]; 2];

/// Responses of the stations that depend on direction, for [`Options::a_terms`](crate::Options::a_terms).
///
/// A row between the stations `p` and `q` measures `V = ∑ A_p B A_qᴴ exp(−i phase)` over the pixels, where
/// `B = [[I + Q, U + iV], [U − iV, I − Q]]` is the coherency of the sky.
///
/// A plan with A-terms has several visibilities for each row and channel, one after the other. They are
/// elements of `V`, and weights and masks have an entry for each of them. The images that
/// [`grid`](crate::grid) computes are averages of correlations. [`Polarisation`] chooses between:
///
/// - the diagonal, that is XX and YY or RR and LL, and an image of Stokes I, for a sky without polarisation;
/// - all of `V` by rows, and images of Stokes I, Q, U and V, one after the other.
///
/// ```
/// use num_complex::Complex;
/// use wgridrs::{ATerms, Error, Image, raster};
///
/// # fn main() -> Result<(), Error> {
/// let image = Image {
///     size: [1024, 1024],
///     pixel_size: [1e-4, 1e-4],
///     ..Image::default()
/// };
/// // Dishes with a diameter of 60 wavelengths.
/// let extent = 60.0;
/// let raster = raster(&image, extent)?;
/// // The same response in all directions, for two stations.
/// let identity = [[Complex::ONE, Complex::ZERO], [Complex::ZERO, Complex::ONE]];
/// let a_terms = ATerms {
///     responses: vec![identity; 2 * raster.pixels()].into(),
///     set_of_row: vec![0; 3].into(),
///     stations_of_row: vec![[0, 1]; 3].into(),
///     stations: 2,
///     extent,
///     ..ATerms::default()
/// };
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, Default)]
pub struct ATerms<'a> {
    /// Response of every station in the directions of [`raster`], for one set after the other. The first
    /// index of a matrix is the feed, the second the polarisation X or Y of the sky.
    ///
    /// A set can be a time interval, a frequency or a pointing.
    ///
    /// Those that are missing, for example of stations without data, can be NaN if a mask or weights of zero
    /// exclude all correlations that would use them.
    pub responses: Cow<'a, [[[Complex<f32>; 2]; 2]]>,
    /// Index of the set that each row uses.
    pub set_of_row: Cow<'a, [usize]>,
    /// The stations `[p, q]` of each row, in either order.
    pub stations_of_row: Cow<'a, [[usize; 2]]>,
    /// Number of stations in each set.
    pub stations: usize,
    /// The value that was given to [`raster`].
    pub extent: f64,
    /// Total intensity by default.
    pub polarisation: Polarisation,
}

/// The directions in which [`ATerms`] need the responses.
///
/// They are the pixels of a coarse image that is about 1.25 times as wide as `image`. `extent` is the
/// largest distance on the uv-plane, in wavelengths, by which the responses of two stations spread a
/// visibility. For dishes, it is their diameter. In double precision, a larger value than that allows for
/// higher accuracies. In single precision, the limit is about 5 × 10⁻⁵.
///
/// # Errors
///
/// Fails if the image is not valid or too large, or if the extent is negative, not finite, or too large
/// for the image.
pub fn raster(image: &Image, extent: f64) -> Result<Image, Error> {
    let raster = Raster::new(image, extent)?;
    let size = raster.size as f64;
    Ok(Image {
        size: [raster.size; 2],
        pixel_size: std::array::from_fn(|i| image.pixel_size[i] * raster.cells[i] as f64 / size),
        centre: image.centre,
    })
}

/// Size of the grid and the subgrids with A-terms.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Raster {
    /// Number of cells of the grid along u and v.
    pub(crate) cells: [usize; 2],
    /// Number of cells along each axis of a subgrid, and of the pixels of its transform.
    pub(crate) size: usize,
}

impl Raster {
    /// The size of a subgrid is a multiple of this.
    const STEP: usize = 16;

    /// Smallest size. The transforms of smaller ones take no less time.
    const MIN_SIZE: usize = 32;

    pub(crate) fn new(image: &Image, extent: f64) -> Result<Self, Error> {
        /// Margin in cells that the taper and the w-term need besides the responses.
        const REST: f64 = 4.0;
        image.check()?;
        let cells = Self::cells(image);
        if cells.iter().any(|&cells| cells as f64 > MAX_CELLS) {
            return Err(Error::TooLarge("grid cells"));
        }
        let spread = (0..2)
            .map(|i| extent * image.pixel_size[i] * cells[i] as f64)
            .fold(0.0, f64::max);
        let minimum = (spread + REST) / Self::MARGIN;
        let size = to_count(minimum.ceil())
            .max(Self::MIN_SIZE)
            .checked_next_multiple_of(Self::STEP)
            .filter(|size| extent >= 0.0 && cells.iter().all(|cells| size <= cells))
            .ok_or(Error::Extent(extent))?;
        Ok(Self { cells, size })
    }

    /// Ratio of grid to image size, before the grid is rounded up to a size that is fast to transform.
    pub(crate) const OVERSAMPLING: f64 = 1.25;

    /// Number of cells along u and v of the grid for an image.
    pub(crate) fn cells(image: &Image) -> [usize; 2] {
        (image.size)
            .map(|pixels| Device::Gpu(0).cells_at_least(pixels.saturating_mul(5).div_ceil(4)))
    }

    /// Usual margin of the visibilities in a subgrid, relative to its size. It leaves a quarter of the
    /// size for the visibilities.
    pub(crate) const MARGIN: f64 = 0.375;

    /// Number of pixels.
    pub(crate) const fn area(&self) -> usize {
        self.size * self.size
    }
}

impl ATerms<'_> {
    /// Fails if the arrays do not match each other, the rows or the raster.
    pub(crate) fn check(&self, rows: usize, raster: &Raster) -> Result<(), Error> {
        for actual in [self.set_of_row.len(), self.stations_of_row.len()] {
            if actual != rows {
                return Err(Error::ATermRows { rows, actual });
            }
        }
        let expected = self.stations.saturating_mul(raster.area());
        let actual = self.responses.len();
        if expected == 0 || !actual.is_multiple_of(expected) {
            return Err(Error::Responses { expected, actual });
        }
        let sets = actual / expected;
        if sets * self.stations > u32::MAX as usize {
            return Err(Error::TooLarge("responses"));
        }
        let exist = |(set, stations): (&usize, &[usize; 2])| {
            *set < sets && stations.iter().all(|&station| station < self.stations)
        };
        (self.set_of_row.iter())
            .zip(self.stations_of_row.iter())
            .position(|row| !exist(row))
            .map_or(Ok(()), |row| Err(Error::UnknownResponse { row }))
    }
}

/// Whether all elements of the response of a feed, or of a station, are finite.
pub(crate) fn is_finite<const N: usize>(elements: &[Complex<f32>; N]) -> bool {
    elements.iter().all(|element| element.is_finite())
}

/// How the visibilities of a row use the responses.
impl ATerms<'_> {
    /// Copies the responses with zeros for each feed of a station that lacks some. Returns nothing if there are none.
    ///
    /// Fails if a row needs one of them. `is_used` tells whether it uses a correlation, given their indices.
    pub(crate) fn without_missing(
        &self,
        raster: &Raster,
        is_used: impl Fn(usize, usize) -> bool + Sync,
    ) -> Result<Option<Vec<Jones>>, Error> {
        // For both feeds of each response.
        let complete: Vec<[bool; 2]> = (self.responses.par_chunks_exact(raster.area()))
            .map(|response| [0, 1].map(|feed| response.iter().all(|jones| is_finite(&jones[feed]))))
            .collect();
        if complete.iter().all(|&feeds| feeds == [true; 2]) {
            return Ok(None);
        }
        let correlations = self.polarisation.correlations();
        let needs_missing = |&row: &usize| {
            let [p, q] = self.of_row(row).map(|response| complete[response]);
            (0..correlations).any(|correlation| {
                let [a, b] = match self.polarisation {
                    Polarisation::Intensity => [correlation; 2],
                    Polarisation::Full => [correlation / 2, correlation % 2],
                };
                !(p[a] && q[b]) && is_used(row, correlation)
            })
        };
        let rows = (0..self.set_of_row.len()).into_par_iter();
        if let Some(row) = rows.find_first(needs_missing) {
            return Err(Error::MissingResponse { row });
        }
        // Zeros in only some of the directions would be a step, for which no subgrid is large enough.
        let mut responses = self.responses.to_vec();
        (responses.par_chunks_exact_mut(raster.area()))
            .zip(&complete)
            .for_each(|(response, complete)| {
                for feed in (0..2).filter(|&feed| !complete[feed]) {
                    for jones in &mut *response {
                        jones[feed] = [Complex::ZERO; 2];
                    }
                }
            });
        Ok(Some(responses))
    }

    /// Indices of the responses of the two stations of a row.
    pub(crate) fn of_row(&self, row: usize) -> [usize; 2] {
        let set = self.set_of_row[row] * self.stations;
        self.stations_of_row[row].map(|station| set + station)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const IMAGE: Image = Image {
        size: [1024, 512],
        pixel_size: [1e-4, 1e-4],
        centre: [0.1, -0.2],
    };

    #[test]
    fn raster_covers_the_image() {
        let raster = raster(&IMAGE, 60.0).expect("a valid extent");
        assert_eq!(raster.size[0], raster.size[1]);
        for i in 0..2 {
            let width = |image: &Image| image.size[i] as f64 * image.pixel_size[i];
            let ratio = width(&raster) / width(&IMAGE);
            assert!((1.25..1.4).contains(&ratio), "{ratio}");
            assert!((raster.centre[i] - IMAGE.centre[i]).abs() < f64::EPSILON);
        }
    }

    /// Builds without support for GPUs give the same raster.
    #[test]
    fn raster_depends_on_the_grid_of_a_gpu() {
        let image = Image {
            size: [24, 1000],
            pixel_size: [0.01, 0.001],
            ..Image::default()
        };
        let raster = raster(&image, 4.0).expect("a valid extent");
        assert_eq!(raster.size, [32, 32]);
        let cells: [f64; 2] =
            std::array::from_fn(|i| 32.0 * raster.pixel_size[i] / image.pixel_size[i]);
        assert!((cells[0] - 64.0).abs() < 1e-9, "{cells:?}");
        assert!((cells[1] - 1274.0).abs() < 1e-9, "{cells:?}");
    }

    #[test]
    fn raster_grows_with_the_extent() {
        let size = |extent| raster(&IMAGE, extent).map(|raster| raster.size[0]);
        assert_eq!(size(0.0), Ok(32));
        assert_eq!(size(60.0), Ok(32));
        assert_eq!(size(100.0), Ok(48));
        for extent in [-1.0, f64::INFINITY, 1e6] {
            assert_eq!(size(extent), Err(Error::Extent(extent)));
        }
        assert!(matches!(size(f64::NAN), Err(Error::Extent(_))));
    }

    #[test]
    fn rejects_inconsistent_arrays() {
        let raster = Raster::new(&IMAGE, 0.0).expect("a valid extent");
        let expected = 3 * raster.area();
        let valid = ATerms {
            responses: vec![[[Complex::ONE; 2]; 2]; 2 * expected].into(),
            set_of_row: vec![0, 1].into(),
            stations_of_row: vec![[0, 1], [2, 0]].into(),
            stations: 3,
            ..ATerms::default()
        };
        let check = |a_terms: ATerms<'_>| a_terms.check(2, &raster);
        assert_eq!(check(valid.clone()), Ok(()));
        assert_eq!(
            check(ATerms {
                set_of_row: vec![0].into(),
                ..valid.clone()
            }),
            Err(Error::ATermRows { rows: 2, actual: 1 })
        );
        assert_eq!(
            check(ATerms {
                responses: vec![[[Complex::ONE; 2]; 2]; 100].into(),
                ..valid.clone()
            }),
            Err(Error::Responses {
                expected,
                actual: 100
            })
        );
        let unknown = [
            ATerms {
                set_of_row: vec![0, 2].into(),
                ..valid.clone()
            },
            ATerms {
                stations_of_row: vec![[0, 1], [3, 0]].into(),
                ..valid
            },
        ];
        for a_terms in unknown {
            assert_eq!(check(a_terms), Err(Error::UnknownResponse { row: 1 }));
        }
    }
}
