//! Bindings to the w-towers gridder of
//! [ska-sdp-func](https://gitlab.com/ska-telescope/sdp/ska-sdp-func).
//!
//! `WSClean` uses this gridder for w-towers. This crate exists for tests and is not part of the
//! gridder.

#![expect(unsafe_code, reason = "the crate wraps a foreign library")]

use std::ffi::c_int;

use num_complex::Complex;
use wgridrs::{Baselines, ImageGeometry};

/// A reason why the gridder failed. It logs the details to the standard error stream.
#[derive(Debug, Clone, thiserror::Error)]
pub enum Error {
    /// The gridder reported an error.
    #[error("ska-sdp-func failed with status {0}")]
    Status(i32),
    /// The gridder needs the same, evenly spaced channels for all rows.
    #[error("channels are not evenly spaced or differ between rows")]
    Channels,
}

/// The w-towers gridder, always with the w-term and without dividing by `n`.
///
/// It uses one thread. Parameters that are not listed here are chosen like in `WSClean`.
#[derive(Debug, Clone, Copy)]
pub struct WTowers {
    /// Edge length of the subgrids in cells.
    pub subgrid_size: usize,
    /// Width of the kernels in cells and w-planes.
    pub support: usize,
    /// Number of w-planes per tower. Too many for the subgrid size degrade the accuracy.
    pub tower_height: usize,
    /// Ratio of grid to image size, and the same for the w-direction.
    pub padding: f64,
}

impl WTowers {
    /// Computes the dirty image of `visibilities`.
    ///
    /// # Errors
    ///
    /// Fails if the channels are not regular or the parameters do not fit together.
    ///
    /// # Panics
    ///
    /// Panics if the number of visibilities does not match `baselines`.
    pub fn grid<T: Precision>(
        &self,
        baselines: &Baselines<'_>,
        geometry: &ImageGeometry,
        visibilities: &[Complex<T>],
    ) -> Result<Vec<T>, Error> {
        assert_eq!(visibilities.len(), baselines.visibilities());
        let mut image = vec![T::default(); geometry.pixels()];
        self.call(baselines, geometry, |problem| {
            // SAFETY: `problem` describes arrays that match the asserted lengths.
            unsafe { T::GRID(problem, visibilities.as_ptr(), image.as_mut_ptr()) }
        })?;
        Ok(image)
    }

    /// Predicts visibilities from `image`.
    ///
    /// # Errors
    ///
    /// Fails if the channels are not regular or the parameters do not fit together.
    ///
    /// # Panics
    ///
    /// Panics if the number of pixels does not match `geometry`.
    pub fn degrid<T: Precision>(
        &self,
        baselines: &Baselines<'_>,
        geometry: &ImageGeometry,
        image: &[T],
    ) -> Result<Vec<Complex<T>>, Error> {
        assert_eq!(image.len(), geometry.pixels());
        let mut visibilities = vec![Complex::default(); baselines.visibilities()];
        self.call(baselines, geometry, |problem| {
            // SAFETY: `problem` describes arrays that match the asserted lengths.
            unsafe { T::DEGRID(problem, image.as_ptr(), visibilities.as_mut_ptr()) }
        })?;
        Ok(visibilities)
    }

    fn call(
        &self,
        baselines: &Baselines<'_>,
        geometry: &ImageGeometry,
        run: impl FnOnce(&Problem) -> c_int,
    ) -> Result<(), Error> {
        let (first_frequency, frequency_step) = regular_channels(baselines)?;
        // Their phase has the opposite sign of w.
        let uvw: Vec<[f64; 3]> = (0..baselines.rows())
            .map(|row| baselines.uvw(row))
            .map(|[u, v, w]| [u, v, -w])
            .collect();
        let status = run(&Problem {
            uvw: uvw.as_ptr(),
            rows: uvw.len(),
            channels: baselines.band(0).len(),
            first_frequency,
            frequency_step,
            size: geometry.size(),
            pixel_size: geometry.pixel_size(),
            centre: geometry.centre(),
            subgrid_size: self.subgrid_size,
            support: self.support,
            tower_height: self.tower_height,
            padding: self.padding,
        });
        if status == 0 {
            Ok(())
        } else {
            Err(Error::Status(status))
        }
    }
}

/// The first frequency and the channel separation, if they describe all rows.
fn regular_channels(baselines: &Baselines<'_>) -> Result<(f64, f64), Error> {
    let (1, [first, rest @ ..]) = (baselines.bands(), baselines.band(0)) else {
        return Err(Error::Channels);
    };
    let step = rest.first().map_or(0.0, |second| second - first);
    let regular = (1..).zip(rest).all(|(channel, frequency)| {
        (first + f64::from(channel) * step - frequency).abs() < 1e-12 * frequency
    });
    regular.then_some((*first, step)).ok_or(Error::Channels)
}

/// Mirrors `Problem` in `shim.cc`.
#[doc(hidden)]
#[repr(C)]
#[derive(Debug)]
pub struct Problem {
    uvw: *const [f64; 3],
    rows: usize,
    channels: usize,
    first_frequency: f64,
    frequency_step: f64,
    size: [usize; 2],
    pixel_size: [f64; 2],
    centre: [f64; 2],
    subgrid_size: usize,
    support: usize,
    tower_height: usize,
    padding: f64,
}

type Transform<In, Out> = unsafe extern "C" fn(*const Problem, *const In, *mut Out) -> c_int;

/// Floating-point types that the gridder supports.
pub trait Precision: private::Sealed + Copy + Default {
    #[doc(hidden)]
    const GRID: Transform<Complex<Self>, Self>;
    #[doc(hidden)]
    const DEGRID: Transform<Self, Complex<Self>>;
}

impl Precision for f32 {
    const GRID: Transform<Complex<Self>, Self> = wtowers_grid_f32;
    const DEGRID: Transform<Self, Complex<Self>> = wtowers_degrid_f32;
}

impl Precision for f64 {
    const GRID: Transform<Complex<Self>, Self> = wtowers_grid_f64;
    const DEGRID: Transform<Self, Complex<Self>> = wtowers_degrid_f64;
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
            $(fn $name(
                problem: *const Problem,
                input: *const $input,
                output: *mut $output,
            ) -> c_int;)*
        }
    };
}

declare! {
    wtowers_grid_f32: Complex<f32> => f32;
    wtowers_grid_f64: Complex<f64> => f64;
    wtowers_degrid_f32: f32 => Complex<f32>;
    wtowers_degrid_f64: f64 => Complex<f64>;
}
