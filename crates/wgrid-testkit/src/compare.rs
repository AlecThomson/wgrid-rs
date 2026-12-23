use num_complex::{Complex, Complex64};

/// A real or complex number of either precision.
pub trait Sample: Copy {
    /// Converts losslessly to double-precision complex.
    fn widen(self) -> Complex64;
}

impl Sample for f32 {
    fn widen(self) -> Complex64 {
        f64::from(self).into()
    }
}

impl Sample for f64 {
    fn widen(self) -> Complex64 {
        self.into()
    }
}

impl<T: Copy + Into<f64>> Sample for Complex<T> {
    fn widen(self) -> Complex64 {
        Complex64::new(self.re.into(), self.im.into())
    }
}

/// Computes `‖actual − expected‖₂ / ‖expected‖₂`.
///
/// This is the error measure that a gridder's requested accuracy refers to.
///
/// # Panics
///
/// Panics if the lengths differ.
#[must_use]
pub fn relative_l2(actual: &[impl Sample], expected: &[impl Sample]) -> f64 {
    assert_eq!(actual.len(), expected.len());
    let (error, norm) = actual
        .iter()
        .zip(expected)
        .map(|(a, e)| (a.widen(), e.widen()))
        .fold((0.0, 0.0), |(error, norm), (a, e)| {
            (error + (a - e).norm_sqr(), norm + e.norm_sqr())
        });
    (error / norm).sqrt()
}
