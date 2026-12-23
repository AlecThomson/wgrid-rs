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
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImageGeometry {
    size: [usize; 2],
    pixel_size: [f64; 2],
    centre: [f64; 2],
}

impl ImageGeometry {
    /// Describes an image of `size` pixels centred on the phase centre.
    ///
    /// `pixel_size` is given in direction cosines, i.e. radians for small fields.
    ///
    /// # Errors
    ///
    /// Fails if a dimension is odd or zero, or a pixel size is not positive and finite.
    pub fn new(size: [usize; 2], pixel_size: [f64; 2]) -> Result<Self, Error> {
        if size.iter().any(|&n| n == 0 || !n.is_multiple_of(2)) {
            return Err(Error::ImageSize(size));
        }
        if pixel_size.iter().any(|&d| !(d.is_finite() && d > 0.0)) {
            return Err(Error::PixelSize(pixel_size));
        }
        Ok(Self {
            size,
            pixel_size,
            centre: [0.0; 2],
        })
    }

    /// Moves the image centre to the direction cosines `centre`.
    ///
    /// # Errors
    ///
    /// Fails if `centre` is not finite.
    pub fn with_centre(self, centre: [f64; 2]) -> Result<Self, Error> {
        if centre.iter().all(|c| c.is_finite()) {
            Ok(Self { centre, ..self })
        } else {
            Err(Error::ImageCentre(centre))
        }
    }

    /// Number of pixels along `l` and `m`.
    #[must_use]
    pub const fn size(&self) -> [usize; 2] {
        self.size
    }

    /// Pixel size along `l` and `m`.
    #[must_use]
    pub const fn pixel_size(&self) -> [f64; 2] {
        self.pixel_size
    }

    /// Direction cosines of the image centre.
    #[must_use]
    pub const fn centre(&self) -> [f64; 2] {
        self.centre
    }

    /// Total number of pixels.
    #[must_use]
    pub const fn pixels(&self) -> usize {
        self.size[0] * self.size[1]
    }

    /// Direction cosines `(l, m)` of the pixel at `index`.
    ///
    /// The image centre lies on pixel `size / 2`.
    #[must_use]
    pub fn direction(&self, index: [usize; 2]) -> [f64; 2] {
        std::array::from_fn(|axis| {
            let offset = index[axis] as f64 - (self.size[axis] / 2) as f64;
            self.centre[axis] + offset * self.pixel_size[axis]
        })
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
#[expect(clippy::float_cmp, reason = "the expected values are exact")]
mod tests {
    use super::*;

    #[test]
    fn rejects_invalid_geometry() {
        for size in [[0, 2], [2, 0], [3, 2], [2, 5]] {
            assert_eq!(
                ImageGeometry::new(size, [1e-3; 2]),
                Err(Error::ImageSize(size))
            );
        }
        for pixel_size in [[0.0, 1.0], [1.0, -1.0], [f64::INFINITY, 1.0]] {
            assert_eq!(
                ImageGeometry::new([2, 2], pixel_size),
                Err(Error::PixelSize(pixel_size))
            );
        }
        let geometry = ImageGeometry::new([2, 2], [1.0; 2]).expect("valid geometry");
        assert!(geometry.with_centre([f64::NAN, 0.0]).is_err());
    }

    #[test]
    fn centre_lies_on_the_middle_pixel() {
        let geometry = ImageGeometry::new([8, 6], [0.5, 0.25])
            .and_then(|g| g.with_centre([0.125, -0.5]))
            .expect("valid geometry");
        assert_eq!(geometry.direction([4, 3]), [0.125, -0.5]);
        assert_eq!(geometry.direction([0, 5]), [-1.875, 0.0]);
    }

    #[test]
    fn n_minus_one_is_accurate_and_monotonic() {
        // To leading order n − 1 = −r²/2. The naive formula would return zero here.
        assert!((n_minus_one([1e-10, 0.0]) / -0.5e-20 - 1.0).abs() < 1e-15);
        assert_eq!(n_minus_one([1.0, 0.0]), -1.0);
        assert!(n_minus_one([1.0, 0.1]) < -1.0);
    }
}
