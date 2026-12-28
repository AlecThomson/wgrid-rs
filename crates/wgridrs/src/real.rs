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

    /// The same type for GPUs.
    ///
    /// It is not a bound of [`Internal`], because its methods would then be those of the public
    /// [`Real`](super::Real), and clash with those of other traits.
    #[cfg(feature = "gpu")]
    pub trait Gpu: bytemuck::Pod {
        type Number: wgridrs_gpu::Real;
    }

    #[cfg(feature = "gpu")]
    impl<T: wgridrs_gpu::Real> Gpu for T {
        type Number = Self;
    }

    #[cfg(not(feature = "gpu"))]
    pub trait Gpu {}

    #[cfg(not(feature = "gpu"))]
    impl<T> Gpu for T {}

    use crate::kernel::Parameters;
    use crate::kernel::table;
    use crate::phasor;

    /// What the gridder needs to know about a precision.
    pub trait Internal: FftNum + NumAssign + ConstZero + SimdFloatElement + Gpu {
        /// The widest vector of this type on an instruction set.
        type Vector<S: Simd>: SimdFloat<S, Element = Self>;

        /// Kernels for `(u, v)`.
        const FLAT_KERNELS: &'static [Parameters];
        /// Kernels for `(u, v, w)`.
        const WIDE_KERNELS: &'static [Parameters];

        /// Taylor coefficients of `sin(πr) / r` and `cos(πr)` in powers of `r²`, highest order first.
        const SIN: &'static [Self];
        const COS: &'static [Self];

        /// Relative distance between adjacent numbers.
        const PRECISION: f64;

        /// Converts without loss.
        fn to_f64_exact(self) -> f64;

        /// Rounds to this precision.
        fn from_f64_lossy(value: f64) -> Self;

        /// Computes `exp(2πi turns)`.
        fn phasor(turns: f64) -> Complex<Self>;
    }

    impl Internal for f32 {
        type Vector<S: Simd> = S::f32s;
        const PRECISION: f64 = Self::EPSILON as f64;
        const FLAT_KERNELS: &'static [Parameters] = table::FLAT_SINGLE;
        const WIDE_KERNELS: &'static [Parameters] = table::WIDE_SINGLE;
        const SIN: &'static [Self] = &phasor::SIN_SINGLE;
        const COS: &'static [Self] = &phasor::COS_SINGLE;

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
        const PRECISION: Self = Self::EPSILON;
        const FLAT_KERNELS: &'static [Parameters] = table::FLAT_DOUBLE;
        const WIDE_KERNELS: &'static [Parameters] = table::WIDE_DOUBLE;
        const SIN: &'static [Self] = &phasor::SIN_DOUBLE;
        const COS: &'static [Self] = &phasor::COS_DOUBLE;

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
