use num_complex::Complex;
use rustfft::FftNum;

/// Floating-point type of images and visibilities: `f32` or `f64`.
///
/// The type of the image is also that of the calculation. Single precision reaches relative
/// accuracies of about 10⁻⁵, double precision of about 10⁻¹².
pub trait Real: Internal {}

impl Real for f32 {}
impl Real for f64 {}

pub(crate) use internal::Internal;

/// Converts between precisions.
#[inline(always)]
pub(crate) fn convert<A: Real, B: Real>(value: Complex<A>) -> Complex<B> {
    Complex::new(
        B::from_f64_lossy(value.re.to_f64_exact()),
        B::from_f64_lossy(value.im.to_f64_exact()),
    )
}

mod internal {

    use fearless_simd::{Simd, SimdFloat, SimdFloatElement};
    use num_complex::Complex;

    use rustfft::num_traits::{ConstZero, NumAssign};

    use super::FftNum;
    use crate::kernel::Parameters;
    use crate::kernel::table;
    use crate::phasor;

    /// What the gridder needs to know about a precision.
    pub trait Internal: FftNum + NumAssign + ConstZero + SimdFloatElement {
        /// The widest vector of this type on an instruction set.
        type Vector<S: Simd>: SimdFloat<S, Element = Self>;

        /// Kernels for `(u, v)`.
        const FLAT_KERNELS: &'static [Parameters];
        /// Kernels for `(u, v, w)`.
        const WIDE_KERNELS: &'static [Parameters];

        /// Converts without loss.
        fn to_f64_exact(self) -> f64;

        /// Rounds to this precision.
        fn from_f64_lossy(value: f64) -> Self;

        /// Computes `exp(2πi turns)`.
        fn phasor(turns: f64) -> Complex<Self>;
    }

    impl Internal for f32 {
        type Vector<S: Simd> = S::f32s;
        const FLAT_KERNELS: &'static [Parameters] = table::FLAT_SINGLE;
        const WIDE_KERNELS: &'static [Parameters] = table::WIDE_SINGLE;

        #[inline(always)]
        fn to_f64_exact(self) -> f64 {
            self.into()
        }

        #[expect(clippy::cast_possible_truncation, reason = "rounding is intended")]
        #[inline(always)]
        fn from_f64_lossy(value: f64) -> Self {
            value as Self
        }

        #[inline(always)]
        fn phasor(turns: f64) -> Complex<Self> {
            phasor::evaluate(turns, &phasor::SIN_SINGLE, &phasor::COS_SINGLE)
        }
    }

    impl Internal for f64 {
        type Vector<S: Simd> = S::f64s;
        const FLAT_KERNELS: &'static [Parameters] = table::FLAT_DOUBLE;
        const WIDE_KERNELS: &'static [Parameters] = table::WIDE_DOUBLE;

        #[inline(always)]
        fn to_f64_exact(self) -> f64 {
            self
        }

        #[inline(always)]
        fn from_f64_lossy(value: f64) -> Self {
            value
        }

        #[inline(always)]
        fn phasor(turns: f64) -> Complex<Self> {
            phasor::evaluate(turns, &phasor::SIN_DOUBLE, &phasor::COS_DOUBLE)
        }
    }
}
