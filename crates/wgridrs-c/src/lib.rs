//! C interface to [`wgridrs`].
//!
//! `include/wgridrs.h` declares and documents these functions, and `include/wgridrs.hpp` wraps them
//! for C++.

#![expect(unsafe_code, reason = "C passes arrays as pointers")]

use std::cell::RefCell;
use std::ffi::{CString, c_char, c_void};

use num_complex::Complex;
use rayon::{ThreadPool, ThreadPoolBuildError, ThreadPoolBuilder};
use wgridrs::{Baselines, ImageGeometry, Options, Plan, Real, WTerm};

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::default();
}

#[derive(Debug, thiserror::Error)]
enum Error {
    #[error(transparent)]
    Problem(#[from] wgridrs::Error),
    #[error("cannot start threads: {0}")]
    Threads(#[from] ThreadPoolBuildError),
}

/// Mirrors `wgridrs_problem`.
#[repr(C)]
#[derive(Debug)]
pub struct Problem {
    uvw: *const [f64; 3],
    rows: usize,
    frequencies: *const f64,
    channels: usize,
    band_of_row: *const usize,
    band_sizes: *const usize,
    bands: usize,
    mask: *const bool,
    flip: [bool; 3],
    size: [usize; 2],
    pixel_size: [f64; 2],
    centre: [f64; 2],
    correct_w: bool,
    divide_by_n: bool,
    epsilon: f64,
    oversampling: [f64; 2],
    threads: usize,
}

/// The arguments of [`wgridrs::plan`].
type Description<T> = (Baselines<'static>, ImageGeometry, Options<'static, T>);

impl Problem {
    /// # Safety
    ///
    /// The arrays must have the documented lengths, and stay unchanged while the result exists.
    unsafe fn describe<T: Real>(
        &self,
        weights: *const T,
    ) -> Result<Description<T>, wgridrs::Error> {
        // SAFETY: guaranteed by the caller.
        let (uvw, frequencies) = unsafe {
            (
                slice(self.uvw, self.rows),
                slice(self.frequencies, self.channels),
            )
        };
        let baselines = if self.band_of_row.is_null() {
            Baselines::uniform(uvw, frequencies)?
        } else {
            // SAFETY: guaranteed by the caller.
            let (band_of_row, band_sizes) = unsafe {
                (
                    slice(self.band_of_row, self.rows),
                    slice(self.band_sizes, self.bands),
                )
            };
            Baselines::ragged(uvw, band_of_row, band_sizes, frequencies)?
        };
        let geometry = ImageGeometry::new(self.size, self.pixel_size)?.with_centre(self.centre)?;
        let w_term = if self.correct_w {
            WTerm::Correct {
                divide_by_n: self.divide_by_n,
            }
        } else {
            WTerm::Neglect
        };
        let visibilities = baselines.visibilities();
        // SAFETY: guaranteed by the caller.
        let (weights, mask) = unsafe {
            (
                (!weights.is_null()).then(|| slice(weights, visibilities).into()),
                (!self.mask.is_null()).then(|| slice(self.mask, visibilities).into()),
            )
        };
        let options = Options {
            w_term,
            epsilon: self.epsilon,
            oversampling: self.oversampling[0]..=self.oversampling[1],
            weights,
            mask,
        };
        Ok((baselines.with_flips(self.flip), geometry, options))
    }
}

/// A plan with the threads that run it. Known to C as `wgridrs_plan_f32` or `wgridrs_plan_f64`.
#[derive(Debug)]
pub struct Handle<T: Real> {
    plan: Plan<'static, T>,
    /// Absent if the plan uses the threads that all plans share.
    pool: Option<ThreadPool>,
}

impl<T: Real> Handle<T> {
    /// # Safety
    ///
    /// The arrays must have the documented lengths, and stay unchanged while the result exists.
    unsafe fn new(problem: &Problem, weights: *const T) -> Result<Self, Error> {
        // SAFETY: guaranteed by the caller.
        let (baselines, geometry, options) = unsafe { problem.describe(weights) }?;
        let pool = (problem.threads > 0)
            .then(|| {
                ThreadPoolBuilder::new()
                    .num_threads(problem.threads)
                    .build()
            })
            .transpose()?;
        let plan = install(pool.as_ref(), || {
            wgridrs::plan(baselines, &geometry, options)
        })?;
        Ok(Self { plan, pool })
    }

    /// # Safety
    ///
    /// `image` must have the number of pixels of the plan.
    unsafe fn grid(&self, visibility: impl Fn(usize) -> Complex<T> + Sync, image: *mut T) {
        // SAFETY: guaranteed by the caller.
        let image = unsafe { slice_mut(image, self.plan.geometry().pixels()) };
        install(self.pool.as_ref(), || {
            wgridrs::grid_into(&self.plan, &visibility, image);
        });
    }

    /// # Safety
    ///
    /// The arrays must have the numbers of pixels and visibilities of the plan.
    unsafe fn degrid(&self, image: *const T, visibilities: *mut Complex<T>) {
        let (pixels, count) = (
            self.plan.geometry().pixels(),
            self.plan.baselines().visibilities(),
        );
        // SAFETY: guaranteed by the caller.
        let (image, visibilities) =
            unsafe { (slice(image, pixels), slice_mut(visibilities, count)) };
        install(self.pool.as_ref(), || {
            wgridrs::degrid_into(&self.plan, image, visibilities);
        });
    }
}

/// Runs `f` on `pool`, or else on the threads that all plans share.
fn install<R: Send>(pool: Option<&ThreadPool>, f: impl FnOnce() -> R + Send) -> R {
    match pool {
        Some(pool) => pool.install(f),
        None => f(),
    }
}

/// Accepts null pointers to empty arrays, which are common in C.
///
/// # Safety
///
/// As for [`std::slice::from_raw_parts`] if `len` is not zero.
const unsafe fn slice<'a, T>(data: *const T, len: usize) -> &'a [T] {
    if len == 0 {
        &[]
    } else {
        // SAFETY: guaranteed by the caller.
        unsafe { std::slice::from_raw_parts(data, len) }
    }
}

/// Like [`slice`], but mutable.
///
/// # Safety
///
/// As for [`std::slice::from_raw_parts_mut`] if `len` is not zero.
const unsafe fn slice_mut<'a, T>(data: *mut T, len: usize) -> &'a mut [T] {
    if len == 0 {
        &mut []
    } else {
        // SAFETY: guaranteed by the caller.
        unsafe { std::slice::from_raw_parts_mut(data, len) }
    }
}

/// The argument of a callback.
#[derive(Clone, Copy)]
struct Context(*mut c_void);

// SAFETY: the header requires that callbacks can run on several threads at once.
unsafe impl Sync for Context {}

impl Context {
    const fn get(&self) -> *mut c_void {
        self.0
    }
}

/// Describes no visibilities and no image, with the default accuracy.
#[unsafe(no_mangle)]
pub const extern "C" fn wgridrs_problem_default() -> Problem {
    Problem {
        uvw: std::ptr::null(),
        rows: 0,
        frequencies: std::ptr::null(),
        channels: 0,
        band_of_row: std::ptr::null(),
        band_sizes: std::ptr::null(),
        bands: 0,
        mask: std::ptr::null(),
        flip: [false; 3],
        size: [0; 2],
        pixel_size: [0.0; 2],
        centre: [0.0; 2],
        correct_w: true,
        divide_by_n: false,
        epsilon: 1e-4,
        oversampling: [1.1, 2.6],
        threads: 0,
    }
}

/// The reason why the last plan of this thread could not be made.
#[unsafe(no_mangle)]
pub extern "C" fn wgridrs_last_error() -> *const c_char {
    LAST_ERROR.with_borrow(|error| error.as_ptr())
}

macro_rules! define {
    ($type:ty, $new:ident, $free:ident, $grid:ident, $grid_from:ident, $degrid:ident) => {
        /// Makes a plan. Returns null on failure.
        ///
        /// # Safety
        ///
        /// The arrays must have the documented lengths, and stay unchanged while the plan exists.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $new(
            problem: &Problem,
            weights: *const $type,
        ) -> Option<Box<Handle<$type>>> {
            // SAFETY: guaranteed by the caller.
            match unsafe { Handle::new(problem, weights) } {
                Ok(handle) => Some(Box::new(handle)),
                Err(error) => {
                    LAST_ERROR.set(CString::new(error.to_string()).unwrap_or_default());
                    None
                }
            }
        }

        /// Deletes a plan. Does nothing if it is null.
        #[unsafe(no_mangle)]
        pub extern "C" fn $free(plan: Option<Box<Handle<$type>>>) {
            drop(plan);
        }

        /// Computes the dirty image of `visibilities`.
        ///
        /// # Safety
        ///
        /// The arrays must have the numbers of visibilities and pixels of the plan.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $grid(
            plan: &Handle<$type>,
            visibilities: *const Complex<$type>,
            image: *mut $type,
        ) {
            let count = plan.plan.baselines().visibilities();
            // SAFETY: guaranteed by the caller.
            unsafe {
                let visibilities = slice(visibilities, count);
                plan.grid(|index| visibilities[index], image);
            }
        }

        /// Computes the dirty image of the visibilities that `visibility` returns.
        ///
        /// # Safety
        ///
        /// `image` must have the number of pixels of the plan. `visibility` must accept `context`
        /// and the index of each visibility, on several threads at once.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $grid_from(
            plan: &Handle<$type>,
            visibility: unsafe extern "C" fn(*mut c_void, usize) -> Complex<$type>,
            context: *mut c_void,
            image: *mut $type,
        ) {
            let context = Context(context);
            // SAFETY: guaranteed by the caller.
            unsafe { plan.grid(|index| visibility(context.get(), index), image) };
        }

        /// Predicts visibilities from `image`.
        ///
        /// # Safety
        ///
        /// The arrays must have the numbers of pixels and visibilities of the plan.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $degrid(
            plan: &Handle<$type>,
            image: *const $type,
            visibilities: *mut Complex<$type>,
        ) {
            // SAFETY: guaranteed by the caller.
            unsafe { plan.degrid(image, visibilities) };
        }
    };
}

define!(
    f32,
    wgridrs_plan_new_f32,
    wgridrs_plan_free_f32,
    wgridrs_grid_f32,
    wgridrs_grid_from_f32,
    wgridrs_degrid_f32
);
define!(
    f64,
    wgridrs_plan_new_f64,
    wgridrs_plan_free_f64,
    wgridrs_grid_f64,
    wgridrs_grid_from_f64,
    wgridrs_degrid_f64
);
