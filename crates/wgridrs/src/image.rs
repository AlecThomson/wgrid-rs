use crate::Error;

/// Treatment of the w-term.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WTerm {
    /// Assume a flat sky, `n = 1`.
    Neglect,
    /// Account for the curvature of the sky.
    Correct {
        /// Divide the image by `n`. Pixels beyond the horizon become zero.
        divide_by_n: bool,
    },
}

/// Position of the image pixels on the sky.
///
/// ```
/// use wgridrs::Image;
///
/// let image = Image {
///     size: [1024, 1024],
///     pixel_size: [1e-5, 1e-5],
///     ..Image::default()
/// };
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Image {
    /// Number of pixels along `l` and `m`. Must be even.
    pub size: [usize; 2],
    /// Pixel size along `l` and `m`, in direction cosines, i.e. radians for small fields.
    pub pixel_size: [f64; 2],
    /// Direction cosines of the pixel at `size / 2`. The phase centre by default.
    pub centre: [f64; 2],
}

impl Image {
    /// Total number of pixels.
    #[must_use]
    pub const fn pixels(&self) -> usize {
        self.size[0] * self.size[1]
    }

    /// Fails if a dimension is odd or zero, a pixel size is not positive and finite, or the centre
    /// is not finite.
    pub(crate) fn check(&self) -> Result<(), Error> {
        if self.size.iter().any(|&n| n == 0 || !n.is_multiple_of(2)) {
            return Err(Error::ImageSize(self.size));
        }
        if (self.pixel_size.iter()).any(|&d| !(d.is_finite() && d > 0.0)) {
            return Err(Error::PixelSize(self.pixel_size));
        }
        if self.centre.iter().any(|c| !c.is_finite()) {
            return Err(Error::ImageCentre(self.centre));
        }
        Ok(())
    }
}

/// Computes `n − 1` without cancellation near the phase centre.
///
/// Directions beyond the horizon have no physical `n`. They map to `−√(l² + m² − 1)`, which
/// continues `n` monotonically and is negative.
#[must_use]
#[inline]
pub fn n_minus_one([l, m]: [f64; 2]) -> f64 {
    let r2 = l * l + m * m;
    let root = (1.0 - r2).abs().sqrt();
    if r2 <= 1.0 {
        -r2 / (root + 1.0)
    } else {
        -root - 1.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_invalid_images() {
        let valid = Image {
            size: [2, 2],
            pixel_size: [1.0; 2],
            ..Image::default()
        };
        assert_eq!(valid.check(), Ok(()));
        for size in [[0, 2], [2, 0], [3, 2], [2, 5]] {
            let image = Image { size, ..valid };
            assert_eq!(image.check(), Err(Error::ImageSize(size)));
        }
        for pixel_size in [[0.0, 1.0], [1.0, -1.0], [f64::INFINITY, 1.0]] {
            let image = Image {
                pixel_size,
                ..valid
            };
            assert_eq!(image.check(), Err(Error::PixelSize(pixel_size)));
        }
        let image = Image {
            centre: [f64::NAN, 0.0],
            ..valid
        };
        assert!(image.check().is_err());
    }

    #[test]
    fn n_minus_one_is_accurate_and_monotonic() {
        // To leading order n − 1 = −r²/2. The naive formula would return zero here.
        assert!((n_minus_one([1e-10, 0.0]) / -0.5e-20 - 1.0).abs() < 1e-15);
        assert_eq!(n_minus_one([1.0, 0.0]), -1.0);
        assert!(n_minus_one([1.0, 0.1]) < -1.0);
    }
}
