//! C interface to [`wgridrs`].
//!
//! `include/wgridrs.h` declares and documents these functions, and `include/wgridrs.hpp` wraps them
//! for C++.

#![expect(unsafe_code, reason = "C passes arrays as pointers")]

use std::cell::RefCell;
use std::ffi::{CString, c_char, c_int, c_uint, c_void};
use std::fmt::Display;
use std::sync::LazyLock;

use num_complex::Complex;
use rayon::prelude::*;
use rayon::{ThreadPool, ThreadPoolBuildError, ThreadPoolBuilder};
use wgridrs::{Bands, Device, Memory, Plan, Polarisation, Real, Run, WTerm};

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::default();
}

#[derive(Debug, thiserror::Error)]
enum Error {
    #[error(transparent)]
    Problem(#[from] wgridrs::Error),
    #[error("cannot start threads: {0}")]
    Threads(#[from] ThreadPoolBuildError),
    #[error("unknown polarisation {0}")]
    Polarisation(c_uint),
}

/// Returns the value, or keeps the message for [`wgridrs_last_error`].
fn record<T>(result: Result<T, impl Display>) -> Option<T> {
    result
        .inspect_err(|error| {
            LAST_ERROR.set(CString::new(error.to_string()).unwrap_or_default());
        })
        .ok()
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

impl From<wgridrs::Image> for Image {
    fn from(image: wgridrs::Image) -> Self {
        let wgridrs::Image {
            size,
            pixel_size,
            centre,
        } = image;
        Self {
            size,
            pixel_size,
            centre,
        }
    }
}

/// Mirrors `wgridrs_a_terms`.
#[repr(C)]
#[derive(Debug)]
pub struct ATerms {
    responses: *const [[Complex<f32>; 2]; 2],
    matrices: usize,
    stations: usize,
    set_of_row: *const usize,
    stations_of_row: *const [usize; 2],
    rows: usize,
    extent: f64,
    polarisation: c_uint,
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
    gpu: c_int,
    a_terms: *const ATerms,
}

/// Mirrors `wgridrs_run`.
#[repr(C)]
#[derive(Debug)]
pub struct RawRun {
    row: usize,
    channel: usize,
    index: usize,
    count: usize,
}

impl From<Run> for RawRun {
    fn from(run: Run) -> Self {
        Self {
            row: run.row,
            channel: run.channels.start,
            index: run.indices.start,
            count: run.indices.len(),
        }
    }
}

/// Mirrors `wgridrs_memory`.
#[repr(C)]
#[derive(Debug)]
pub struct RawMemory {
    fixed: usize,
    per_visibility: usize,
}

/// A plan with the threads that run it. Known to C as `wgridrs_plan_f32` or `wgridrs_plan_f64`.
#[derive(Debug)]
pub struct Handle<T: Real> {
    plan: Plan<'static, T>,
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

const fn read_image(image: &Image) -> wgridrs::Image {
    let &Image {
        size,
        pixel_size,
        centre,
    } = image;
    wgridrs::Image {
        size,
        pixel_size,
        centre,
    }
}

/// # Safety
///
/// The arrays must have the documented lengths, and stay unchanged while the result exists.
unsafe fn read_a_terms(a_terms: &ATerms) -> Result<wgridrs::ATerms<'static>, Error> {
    let polarisation = match a_terms.polarisation {
        0 => Polarisation::Intensity,
        1 => Polarisation::Full,
        unknown => return Err(Error::Polarisation(unknown)),
    };
    // SAFETY: guaranteed by the caller.
    Ok(unsafe {
        wgridrs::ATerms {
            responses: slice(a_terms.responses, a_terms.matrices).into(),
            set_of_row: slice(a_terms.set_of_row, a_terms.rows).into(),
            stations_of_row: slice(a_terms.stations_of_row, a_terms.rows).into(),
            stations: a_terms.stations,
            extent: a_terms.extent,
            polarisation,
        }
    })
}

/// Leaves out the mask, whose length depends on the baselines.
///
/// # Safety
///
/// The A-terms must be null or valid. Their arrays must have the documented lengths, and stay unchanged
/// while the result exists.
unsafe fn read_options<T: Real>(options: &Options) -> Result<wgridrs::Options<'static, T>, Error> {
    let w_term = if options.correct_w {
        WTerm::Correct {
            divide_by_n: options.divide_by_n,
        }
    } else {
        WTerm::Neglect
    };
    // SAFETY: guaranteed by the caller.
    let a_terms = unsafe {
        options
            .a_terms
            .as_ref()
            .map(|a_terms| read_a_terms(a_terms))
    };
    Ok(wgridrs::Options {
        w_term,
        epsilon: options.epsilon,
        oversampling: options.oversampling[0]..=options.oversampling[1],
        a_terms: a_terms.transpose()?,
        device: usize::try_from(options.gpu).map_or(Device::Cpu, Device::Gpu),
        ..wgridrs::Options::default()
    })
}

/// Number of pixels that a thread copies at a time.
const COPY: usize = 1 << 16;

/// # Safety
///
/// The arrays of the A-terms, the weights and the result must have the documented lengths.
unsafe fn weight_image<T: Real>(
    image: &Image,
    a_terms: &ATerms,
    weight_of_row: *const f64,
    result: *mut T,
) -> Result<(), Error> {
    let image = read_image(image);
    // SAFETY: guaranteed by the caller.
    let weights = unsafe {
        let a_terms = read_a_terms(a_terms)?;
        let correlations = a_terms.polarisation.correlations();
        let weight_of_row = slice(weight_of_row, correlations * a_terms.set_of_row.len());
        wgridrs::weight_image(&image, &a_terms, weight_of_row)?
    };
    // SAFETY: guaranteed by the caller.
    let result = unsafe { slice_mut(result, weights.len()) };
    (result.par_chunks_mut(COPY))
        .zip(weights.par_chunks(COPY))
        .for_each(|(result, weights)| result.copy_from_slice(weights));
    Ok(())
}

/// The given number of threads, or none to use those that all plans share.
fn make_pool(threads: usize) -> Result<Option<ThreadPool>, ThreadPoolBuildError> {
    (threads > 0)
        .then(|| ThreadPoolBuilder::new().num_threads(threads).build())
        .transpose()
}

/// # Safety
///
/// As for [`read_options`].
unsafe fn estimate_memory<T: Real>(image: &Image, options: &Options) -> Result<Memory, Error> {
    let (image, pool) = (read_image(image), make_pool(options.threads)?);
    // SAFETY: guaranteed by the caller.
    let options = unsafe { read_options::<T>(options)? };
    Ok(install(pool.as_ref(), || {
        wgridrs::memory(&image, &options)
    })?)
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
    let image = read_image(image);
    let pool = make_pool(options.threads)?;
    let mask = options.mask;
    // SAFETY: guaranteed by the caller.
    let options = unsafe { read_options(options)? };
    let correlations =
        (options.a_terms.as_ref()).map_or(1, |a_terms| a_terms.polarisation.correlations());
    let visibilities = correlations * baselines.visibilities();
    // SAFETY: guaranteed by the caller.
    let (weights, mask) = unsafe {
        (
            (!weights.is_null()).then(|| slice(weights, visibilities).into()),
            (!mask.is_null()).then(|| slice(mask, visibilities).into()),
        )
    };
    let options = wgridrs::Options {
        weights,
        mask,
        ..options
    };
    let plan = install(pool.as_ref(), || wgridrs::plan(baselines, &image, options))?;
    Ok(Handle { plan, pool })
}

/// # Safety
///
/// The arrays must have the numbers of visibilities and pixels of the plan.
unsafe fn grid<T: Real, V: Real>(
    handle: &Handle<T>,
    visibilities: *const Complex<V>,
    image: *mut T,
) -> bool {
    // SAFETY: guaranteed by the caller.
    let (visibilities, image) = unsafe {
        (
            slice(visibilities, handle.plan.visibilities()),
            slice_mut(image, handle.plan.pixels()),
        )
    };
    let result = install(handle.pool.as_ref(), || {
        wgridrs::grid_into(&handle.plan, visibilities, image)
    });
    record(result).is_some()
}

/// # Safety
///
/// `image` must have the number of pixels of the plan. `read` must accept `context` and any run of
/// the plan with an array of its length, on several threads at once.
unsafe fn grid_from<T: Real>(
    handle: &Handle<T>,
    read: Read<T>,
    context: *mut c_void,
    image: *mut T,
) -> bool {
    let context = Context(context);
    // SAFETY: guaranteed by the caller.
    let image = unsafe { slice_mut(image, handle.plan.pixels()) };
    let read = |run: Run, visibilities: &mut [Complex<T>]| {
        // SAFETY: guaranteed by the caller.
        unsafe { read(context.get(), &run.into(), visibilities.as_mut_ptr()) };
    };
    let result = install(handle.pool.as_ref(), || {
        wgridrs::grid_from(&handle.plan, read, image)
    });
    record(result).is_some()
}

/// # Safety
///
/// The arrays must have the numbers of pixels and visibilities of the plan.
unsafe fn degrid<T: Real, V: Real>(
    handle: &Handle<T>,
    image: *const T,
    visibilities: *mut Complex<V>,
) -> bool {
    // SAFETY: guaranteed by the caller.
    let (image, visibilities) = unsafe {
        (
            slice(image, handle.plan.pixels()),
            slice_mut(visibilities, handle.plan.visibilities()),
        )
    };
    let result = install(handle.pool.as_ref(), || {
        wgridrs::degrid_into(&handle.plan, image, visibilities)
    });
    record(result).is_some()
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

/// Stores the visibilities of a run in an array.
type Read<T> = unsafe extern "C" fn(*mut c_void, &RawRun, *mut Complex<T>);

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
        gpu: -1,
        a_terms: std::ptr::null(),
    }
}

/// The directions in which A-terms need the responses. Returns false on failure.
#[unsafe(no_mangle)]
pub extern "C" fn wgridrs_raster(image: &Image, extent: f64, raster: &mut Image) -> bool {
    let result = record(wgridrs::raster(&read_image(image), extent));
    result.map(|result| *raster = result.into()).is_some()
}

/// The version of the library.
#[unsafe(no_mangle)]
pub extern "C" fn wgridrs_version() -> *const c_char {
    static VERSION: LazyLock<CString> =
        LazyLock::new(|| CString::new(wgridrs::VERSION).unwrap_or_default());
    VERSION.as_ptr()
}

/// The reason of the last failure on this thread.
#[unsafe(no_mangle)]
pub extern "C" fn wgridrs_last_error() -> *const c_char {
    LAST_ERROR.with_borrow(|error| error.as_ptr())
}

macro_rules! define {
    ($type:ty, $weight_image:ident, $memory:ident, $new:ident, $free:ident, $grid:ident, $grid_from:ident, $degrid:ident) => {
        /// Computes the sum of weights of each pixel with A-terms. Returns false on failure.
        ///
        /// # Safety
        ///
        /// The arrays of the A-terms, and the other two, must have the documented lengths.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $weight_image(
            image: &Image,
            a_terms: &ATerms,
            weight_of_row: *const f64,
            weights: *mut $type,
        ) -> bool {
            // SAFETY: guaranteed by the caller.
            record(unsafe { weight_image(image, a_terms, weight_of_row, weights) }).is_some()
        }

        /// Estimates the memory of plans. Returns false on failure.
        ///
        /// # Safety
        ///
        /// The A-terms must be null or valid, and their arrays must have the documented lengths.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $memory(
            image: &Image,
            options: &Options,
            memory: &mut RawMemory,
        ) -> bool {
            // SAFETY: guaranteed by the caller.
            let estimate = unsafe { estimate_memory::<$type>(image, options) };
            let estimate = record(estimate).map(|estimate| {
                *memory = RawMemory {
                    fixed: estimate.fixed,
                    per_visibility: estimate.per_visibility,
                };
            });
            estimate.is_some()
        }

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
            record(unsafe { make_plan(baselines, image, options, weights) }).map(Box::new)
        }

        /// Deletes a plan. Does nothing if it is null.
        #[unsafe(no_mangle)]
        pub extern "C" fn $free(plan: Option<Box<Handle<$type>>>) {
            drop(plan);
        }

        /// Computes the dirty image of `visibilities`. Returns false on failure.
        ///
        /// # Safety
        ///
        /// The arrays must have the numbers of visibilities and pixels of the plan.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $grid(
            plan: &Handle<$type>,
            visibilities: *const Complex<$type>,
            image: *mut $type,
        ) -> bool {
            // SAFETY: guaranteed by the caller.
            unsafe { grid(plan, visibilities, image) }
        }

        /// Computes the dirty image of the visibilities that `read` stores. Returns false on failure.
        ///
        /// # Safety
        ///
        /// `image` must have the number of pixels of the plan. `read` must accept `context` and any
        /// run of the plan with an array of its length, on several threads at once.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $grid_from(
            plan: &Handle<$type>,
            read: Read<$type>,
            context: *mut c_void,
            image: *mut $type,
        ) -> bool {
            // SAFETY: guaranteed by the caller.
            unsafe { grid_from(plan, read, context, image) }
        }

        /// Predicts visibilities from `image`. Returns false on failure.
        ///
        /// # Safety
        ///
        /// The arrays must have the numbers of pixels and visibilities of the plan.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $degrid(
            plan: &Handle<$type>,
            image: *const $type,
            visibilities: *mut Complex<$type>,
        ) -> bool {
            // SAFETY: guaranteed by the caller.
            unsafe { degrid(plan, image, visibilities) }
        }
    };
}

define!(
    f32,
    wgridrs_weight_image_f32,
    wgridrs_memory_f32,
    wgridrs_plan_new_f32,
    wgridrs_plan_free_f32,
    wgridrs_grid_f32,
    wgridrs_grid_from_f32,
    wgridrs_degrid_f32
);
define!(
    f64,
    wgridrs_weight_image_f64,
    wgridrs_memory_f64,
    wgridrs_plan_new_f64,
    wgridrs_plan_free_f64,
    wgridrs_grid_f64,
    wgridrs_grid_from_f64,
    wgridrs_degrid_f64
);

/// Computes the dirty image of `visibilities` in double precision. Returns false on failure.
///
/// # Safety
///
/// The arrays must have the numbers of visibilities and pixels of the plan.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wgridrs_grid_mixed(
    plan: &Handle<f64>,
    visibilities: *const Complex<f32>,
    image: *mut f64,
) -> bool {
    // SAFETY: guaranteed by the caller.
    unsafe { grid(plan, visibilities, image) }
}

/// Predicts visibilities from `image` in double precision. Returns false on failure.
///
/// # Safety
///
/// The arrays must have the numbers of pixels and visibilities of the plan.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wgridrs_degrid_mixed(
    plan: &Handle<f64>,
    image: *const f64,
    visibilities: *mut Complex<f32>,
) -> bool {
    // SAFETY: guaranteed by the caller.
    unsafe { degrid(plan, image, visibilities) }
}
