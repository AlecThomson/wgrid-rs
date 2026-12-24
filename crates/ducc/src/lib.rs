//! Bindings to the [ducc0](https://gitlab.mpcdf.mpg.de/mtr/ducc) wgridder.
//!
//! ducc is the reference for accuracy and speed. This crate exists for tests and benchmarks and
//! is not part of the gridder.

#![expect(unsafe_code, reason = "the crate wraps a foreign library")]

use std::ffi::{CStr, c_char};

use num_complex::Complex;
use wgridrs::{Baselines, Image, WTerm};

/// An error reported by ducc.
#[derive(Debug, Clone, thiserror::Error)]
#[error("ducc: {0}")]
pub struct Error(String);

/// The ducc wgridder.
#[derive(Debug, Clone, Copy)]
pub struct Ducc {
    /// Requested relative accuracy.
    pub epsilon: f64,
    /// Number of threads, up to [`max_threads`], or zero for that many.
    pub threads: usize,
}

/// Largest number of threads that ducc uses.
///
/// The environment variables `DUCC0_NUM_THREADS` and `OMP_NUM_THREADS` limit it, in this order.
#[must_use]
pub fn max_threads() -> usize {
    // SAFETY: the function has no arguments and only reads ducc's own state.
    unsafe { ducc_threads() }
}

impl Ducc {
    /// Computes the dirty image of `visibilities`.
    ///
    /// # Errors
    ///
    /// Fails if ducc does, for example because it cannot reach the requested accuracy.
    ///
    /// # Panics
    ///
    /// Panics if the number of visibilities does not match `baselines`.
    pub fn grid<T: Precision>(
        &self,
        baselines: &Baselines<'_>,
        geometry: &Image,
        w_term: WTerm,
        visibilities: &[Complex<T>],
    ) -> Result<Vec<T>, Error> {
        assert_eq!(visibilities.len(), baselines.visibilities());
        let mut image = vec![T::default(); geometry.pixels()];
        self.call(baselines, geometry, w_term, |problem, message, capacity| {
            // SAFETY: `problem` describes arrays that match the asserted lengths.
            unsafe {
                T::GRID(
                    problem,
                    visibilities.as_ptr(),
                    image.as_mut_ptr(),
                    message,
                    capacity,
                )
            }
        })?;
        Ok(image)
    }

    /// Predicts visibilities from `image`.
    ///
    /// # Errors
    ///
    /// Fails if ducc does, for example because it cannot reach the requested accuracy.
    ///
    /// # Panics
    ///
    /// Panics if the number of pixels does not match `geometry`.
    pub fn degrid<T: Precision>(
        &self,
        baselines: &Baselines<'_>,
        geometry: &Image,
        w_term: WTerm,
        image: &[T],
    ) -> Result<Vec<Complex<T>>, Error> {
        assert_eq!(image.len(), geometry.pixels());
        let mut visibilities = vec![Complex::default(); baselines.visibilities()];
        self.call(baselines, geometry, w_term, |problem, message, capacity| {
            // SAFETY: `problem` describes arrays that match the asserted lengths.
            unsafe {
                T::DEGRID(
                    problem,
                    image.as_ptr(),
                    visibilities.as_mut_ptr(),
                    message,
                    capacity,
                )
            }
        })?;
        Ok(visibilities)
    }

    fn call(
        &self,
        baselines: &Baselines<'_>,
        geometry: &Image,
        w_term: WTerm,
        run: impl FnOnce(&Problem, *mut c_char, usize) -> bool,
    ) -> Result<(), Error> {
        let Baselines {
            uvw,
            frequencies,
            bands,
            flip,
        } = baselines;
        assert_eq!(*flip, [false; 3], "flips are not supported");
        let wide = |values: &[usize]| values.iter().map(|&x| x as u64).collect::<Vec<_>>();
        let (band_of_row, band_sizes) = bands.as_ref().map_or_else(
            || (vec![0; uvw.len()], vec![frequencies.len() as u64]),
            |bands| (wide(&bands.of_row), wide(&bands.sizes)),
        );
        let bands = band_sizes.len() as u64;
        assert_eq!(band_of_row.len(), uvw.len(), "one band for each row");
        assert!(band_of_row.iter().all(|&band| band < bands), "known bands");
        assert_eq!(band_sizes.iter().sum::<u64>(), frequencies.len() as u64);
        let problem = Problem {
            uvw: uvw.as_ptr(),
            band_of_row: band_of_row.as_ptr(),
            rows: uvw.len(),
            band_sizes: band_sizes.as_ptr(),
            bands: band_sizes.len(),
            frequencies: frequencies.as_ptr(),
            frequency_count: frequencies.len(),
            visibilities: baselines.visibilities(),
            size: geometry.size,
            pixel_size: geometry.pixel_size,
            centre: geometry.centre,
            epsilon: self.epsilon,
            threads: self.threads,
            w_correction: matches!(w_term, WTerm::Correct { .. }),
            divide_by_n: matches!(w_term, WTerm::Correct { divide_by_n: true }),
        };
        let mut message = [0; 512];
        if run(&problem, message.as_mut_ptr(), message.len()) {
            return Ok(());
        }
        // SAFETY: the shim terminates the message within the given capacity.
        let message = unsafe { CStr::from_ptr(message.as_ptr()) };
        Err(Error(message.to_string_lossy().trim().to_owned()))
    }
}

/// Mirrors `Problem` in `shim.cc`.
#[doc(hidden)]
#[repr(C)]
#[derive(Debug)]
pub struct Problem {
    uvw: *const [f64; 3],
    band_of_row: *const u64,
    rows: usize,
    band_sizes: *const u64,
    bands: usize,
    frequencies: *const f64,
    frequency_count: usize,
    visibilities: usize,
    size: [usize; 2],
    pixel_size: [f64; 2],
    centre: [f64; 2],
    epsilon: f64,
    threads: usize,
    w_correction: bool,
    divide_by_n: bool,
}

type Transform<In, Out> =
    unsafe extern "C" fn(*const Problem, *const In, *mut Out, *mut c_char, usize) -> bool;

/// Floating-point types that ducc can grid in.
pub trait Precision: private::Sealed + Copy + Default {
    #[doc(hidden)]
    const GRID: Transform<Complex<Self>, Self>;
    #[doc(hidden)]
    const DEGRID: Transform<Self, Complex<Self>>;
}

impl Precision for f32 {
    const GRID: Transform<Complex<Self>, Self> = ducc_grid_f32;
    const DEGRID: Transform<Self, Complex<Self>> = ducc_degrid_f32;
}

impl Precision for f64 {
    const GRID: Transform<Complex<Self>, Self> = ducc_grid_f64;
    const DEGRID: Transform<Self, Complex<Self>> = ducc_degrid_f64;
}

mod private {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for f64 {}
}

macro_rules! declare {
    ($($name:ident: $input:ty => $output:ty;)*) => {
        // SAFETY: the signatures match the definitions in `shim.cc`.
        unsafe extern "C" {
            fn ducc_threads() -> usize;
            $(fn $name(
                problem: *const Problem,
                input: *const $input,
                output: *mut $output,
                message: *mut c_char,
                capacity: usize,
            ) -> bool;)*
        }
    };
}

declare! {
    ducc_grid_f32: Complex<f32> => f32;
    ducc_grid_f64: Complex<f64> => f64;
    ducc_degrid_f32: f32 => Complex<f32>;
    ducc_degrid_f64: f64 => Complex<f64>;
}
