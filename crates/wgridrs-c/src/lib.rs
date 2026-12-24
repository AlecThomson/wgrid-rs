//! C interface to [`wgridrs`].
//!
//! `include/wgridrs.h` declares and documents these functions, and `include/wgridrs.hpp` wraps them
//! for C++.

#![expect(unsafe_code, reason = "C passes arrays as pointers")]

use std::cell::RefCell;
use std::ffi::{CString, c_char, c_void};

use num_complex::Complex;
use rayon::{ThreadPool, ThreadPoolBuildError, ThreadPoolBuilder};
use wgridrs::{Bands, Plan, Real, WTerm};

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

/// Mirrors `wgridrs_baselines`.
#[repr(C)]
#[derive(Debug)]
pub struct Baselines {
    uvw: *const [f64; 3],
    rows: usize,
    frequencies: *const f64,
    channels: usize,
    band_of_row: *const usize,
    band_sizes: *const usize,
    bands: usize,
    flip: [bool; 3],
}

/// Mirrors `wgridrs_image`.
#[repr(C)]
#[derive(Debug)]
pub struct Image {
    size: [usize; 2],
    pixel_size: [f64; 2],
    centre: [f64; 2],
}

/// Mirrors `wgridrs_options`.
#[repr(C)]
#[derive(Debug)]
pub struct Options {
    correct_w: bool,
    divide_by_n: bool,
    epsilon: f64,
    oversampling: [f64; 2],
    mask: *const bool,
    threads: usize,
}

/// A plan with the threads that run it. Known to C as `wgridrs_plan_f32` or `wgridrs_plan_f64`.
#[derive(Debug)]
pub struct Handle<T: Real> {
    plan: Plan<'static, T>,
    visibilities: usize,
    pixels: usize,
    /// Absent if the plan uses the threads that all plans share.
    pool: Option<ThreadPool>,
}

/// # Safety
///
/// The arrays must have the documented lengths, and stay unchanged while the result exists.
unsafe fn read_baselines(baselines: &Baselines) -> wgridrs::Baselines<'static> {
    // SAFETY: guaranteed by the caller.
    unsafe {
        wgridrs::Baselines {
            uvw: slice(baselines.uvw, baselines.rows).into(),
            frequencies: slice(baselines.frequencies, baselines.channels).into(),
            bands: (!baselines.band_of_row.is_null()).then(|| Bands {
                of_row: slice(baselines.band_of_row, baselines.rows).into(),
                sizes: slice(baselines.band_sizes, baselines.bands).into(),
            }),
            flip: baselines.flip,
        }
    }
}

/// # Safety
///
/// The arrays must have the documented lengths, and stay unchanged while the result exists.
unsafe fn make_plan<T: Real>(
    baselines: &Baselines,
    image: &Image,
    options: &Options,
    weights: *const T,
) -> Result<Handle<T>, Error> {
    // SAFETY: guaranteed by the caller.
    let baselines = unsafe { read_baselines(baselines) };
    let &Image {
        size,
        pixel_size,
        centre,
    } = image;
    let image = wgridrs::Image {
        size,
        pixel_size,
        centre,
    };
    let visibilities = baselines.visibilities();
    // SAFETY: guaranteed by the caller.
    let (weights, mask) = unsafe {
        (
            (!weights.is_null()).then(|| slice(weights, visibilities).into()),
            (!options.mask.is_null()).then(|| slice(options.mask, visibilities).into()),
        )
    };
    let pool = (options.threads > 0)
        .then(|| {
            ThreadPoolBuilder::new()
                .num_threads(options.threads)
                .build()
        })
        .transpose()?;
    let options = wgridrs::Options {
        w_term: if options.correct_w {
            WTerm::Correct {
                divide_by_n: options.divide_by_n,
            }
        } else {
            WTerm::Neglect
        },
        epsilon: options.epsilon,
        oversampling: options.oversampling[0]..=options.oversampling[1],
        weights,
        mask,
    };
    let plan = install(pool.as_ref(), || wgridrs::plan(baselines, &image, options))?;
    Ok(Handle {
        plan,
        visibilities,
        pixels: image.pixels(),
        pool,
    })
}

/// # Safety
///
/// `image` must have the number of pixels of the plan.
unsafe fn grid<T: Real>(
    handle: &Handle<T>,
    visibility: impl Fn(usize) -> Complex<T> + Sync,
    image: *mut T,
) {
    // SAFETY: guaranteed by the caller.
    let image = unsafe { slice_mut(image, handle.pixels) };
    install(handle.pool.as_ref(), || {
        wgridrs::grid_into(&handle.plan, &visibility, image);
    });
}

/// # Safety
///
/// The arrays must have the numbers of pixels and visibilities of the plan.
unsafe fn degrid<T: Real>(handle: &Handle<T>, image: *const T, visibilities: *mut Complex<T>) {
    // SAFETY: guaranteed by the caller.
    let (image, visibilities) = unsafe {
        (
            slice(image, handle.pixels),
            slice_mut(visibilities, handle.visibilities),
        )
    };
    install(handle.pool.as_ref(), || {
        wgridrs::degrid_into(&handle.plan, image, visibilities);
    });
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

/// The default accuracy, without a mask.
#[unsafe(no_mangle)]
pub const extern "C" fn wgridrs_options_default() -> Options {
    Options {
        correct_w: true,
        divide_by_n: false,
        epsilon: 1e-4,
        oversampling: [1.1, 2.6],
        mask: std::ptr::null(),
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
            baselines: &Baselines,
            image: &Image,
            options: &Options,
            weights: *const $type,
        ) -> Option<Box<Handle<$type>>> {
            // SAFETY: guaranteed by the caller.
            match unsafe { make_plan(baselines, image, options, weights) } {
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
            // SAFETY: guaranteed by the caller.
            unsafe {
                let visibilities = slice(visibilities, plan.visibilities);
                grid(plan, |index| visibilities[index], image);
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
            unsafe { grid(plan, |index| visibility(context.get(), index), image) };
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
            unsafe { degrid(plan, image, visibilities) };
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
