//! The compiled part of the Python package.
//!
//! `python/wgridrs/_plan.py` converts the arguments to the types and memory layout that these
//! functions expect.

use std::ops::RangeInclusive;

use num_complex::Complex;
use numpy::{Element, PyArrayDyn, PyArrayMethods, PyReadonlyArrayDyn, PyReadwriteArrayDyn};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use rayon::{ThreadPool, ThreadPoolBuilder};
use wgridrs::{Bands, Baselines, Device, Image, Memory, Options, Real, WTerm};

/// A plan of either precision.
#[pyclass(frozen, module = "wgridrs._core")]
#[derive(Debug)]
struct Plan(Precision);

#[derive(Debug)]
enum Precision {
    Single(Handle<f32>),
    Double(Handle<f64>),
}

/// A plan with the threads that run it.
#[derive(Debug)]
struct Handle<T: Real> {
    plan: wgridrs::Plan<'static, T>,
    /// Absent if the plan uses the threads that all plans share.
    pool: Option<ThreadPool>,
}

/// Visibilities of either precision.
#[derive(FromPyObject)]
enum Visibilities<'py> {
    Single(Bound<'py, PyArrayDyn<Complex<f32>>>),
    Double(Bound<'py, PyArrayDyn<Complex<f64>>>),
}

/// Runs `f` on `pool`, or else on the threads that all plans share.
fn install<R: Send>(pool: Option<&ThreadPool>, f: impl FnOnce() -> R + Send) -> R {
    match pool {
        Some(pool) => pool.install(f),
        None => f(),
    }
}

/// The given number of threads, or none to use those that all plans share.
fn make_pool(threads: usize) -> PyResult<Option<ThreadPool>> {
    (threads > 0)
        .then(|| ThreadPoolBuilder::new().num_threads(threads).build())
        .transpose()
        .map_err(|error| PyRuntimeError::new_err(error.to_string()))
}

const fn w_term(correct_w: bool, divide_by_n: bool) -> WTerm {
    if correct_w {
        WTerm::Correct { divide_by_n }
    } else {
        WTerm::Neglect
    }
}

fn device(gpu: Option<usize>) -> Device {
    gpu.map_or(Device::Cpu, Device::Gpu)
}

fn value_error(error: &wgridrs::Error) -> PyErr {
    PyValueError::new_err(error.to_string())
}

/// Copies an array, so that a plan does not depend on what Python does with it later.
fn copy<T: Element + Copy>(array: &PyReadonlyArrayDyn<'_, T>) -> PyResult<Vec<T>> {
    Ok(array.as_slice()?.to_vec())
}

/// The arguments of [`plan`] that do not depend on the precision.
struct Description {
    baselines: Baselines<'static>,
    image: Image,
    w_term: WTerm,
    epsilon: f64,
    oversampling: RangeInclusive<f64>,
    mask: Option<Vec<bool>>,
    threads: usize,
    device: Device,
}

fn make_plan<T: Real + Element>(
    py: Python<'_>,
    description: Description,
    weights: Option<&Bound<'_, PyAny>>,
) -> PyResult<Handle<T>> {
    let Description {
        baselines,
        image,
        w_term,
        epsilon,
        oversampling,
        mask,
        threads,
        device,
    } = description;
    let weights = weights
        .map(|weights| copy::<T>(&weights.extract()?))
        .transpose()?;
    let options = Options {
        w_term,
        epsilon,
        oversampling,
        a_terms: None,
        weights: weights.map(Into::into),
        mask: mask.map(Into::into),
        device,
    };
    let pool = make_pool(threads)?;
    let plan = py
        .detach(|| install(pool.as_ref(), || wgridrs::plan(baselines, &image, options)))
        .map_err(|error| value_error(&error))?;
    Ok(Handle { plan, pool })
}

fn grid_into<T: Real + Element, V: Real>(
    handle: &Handle<T>,
    visibilities: &Bound<'_, PyArrayDyn<Complex<V>>>,
    image: &Bound<'_, PyAny>,
) -> PyResult<()>
where
    Complex<V>: Element,
{
    let visibilities = visibilities.try_readonly()?;
    let visibilities = visibilities.as_slice()?;
    let mut pixels: PyReadwriteArrayDyn<'_, T> = image.extract()?;
    let pixels = pixels.as_slice_mut()?;
    let result = image.py().detach(|| {
        install(handle.pool.as_ref(), || {
            wgridrs::grid_into(&handle.plan, visibilities, pixels)
        })
    });
    result.map_err(|error| PyRuntimeError::new_err(error.to_string()))
}

fn degrid_into<T: Real + Element, V: Real>(
    handle: &Handle<T>,
    image: &Bound<'_, PyAny>,
    visibilities: &Bound<'_, PyArrayDyn<Complex<V>>>,
) -> PyResult<()>
where
    Complex<V>: Element,
{
    let pixels: PyReadonlyArrayDyn<'_, T> = image.extract()?;
    let pixels = pixels.as_slice()?;
    let mut visibilities = visibilities.try_readwrite()?;
    let visibilities = visibilities.as_slice_mut()?;
    let result = image.py().detach(|| {
        install(handle.pool.as_ref(), || {
            wgridrs::degrid_into(&handle.plan, pixels, visibilities)
        })
    });
    result.map_err(|error| PyRuntimeError::new_err(error.to_string()))
}

/// Makes a plan. The weights must have its precision.
#[pyfunction]
#[expect(
    clippy::too_many_arguments,
    clippy::needless_pass_by_value,
    reason = "Python passes them by name, and PyO3 creates the arrays for the call"
)]
fn plan(
    py: Python<'_>,
    double: bool,
    uvw: PyReadonlyArrayDyn<'_, f64>,
    frequencies: PyReadonlyArrayDyn<'_, f64>,
    band_of_row: Option<PyReadonlyArrayDyn<'_, usize>>,
    band_sizes: Vec<usize>,
    flip: [bool; 3],
    size: [usize; 2],
    pixel_size: [f64; 2],
    centre: [f64; 2],
    correct_w: bool,
    divide_by_n: bool,
    epsilon: f64,
    oversampling: [f64; 2],
    weights: Option<&Bound<'_, PyAny>>,
    mask: Option<PyReadonlyArrayDyn<'_, bool>>,
    threads: usize,
    gpu: Option<usize>,
) -> PyResult<Plan> {
    let of_row = band_of_row.as_ref().map(copy).transpose()?;
    let description = Description {
        baselines: Baselines {
            uvw: uvw.as_slice()?.as_chunks().0.to_vec().into(),
            frequencies: copy(&frequencies)?.into(),
            bands: of_row.map(|of_row| Bands {
                of_row: of_row.into(),
                sizes: band_sizes.into(),
            }),
            flip,
        },
        image: Image {
            size,
            pixel_size,
            centre,
        },
        w_term: w_term(correct_w, divide_by_n),
        epsilon,
        oversampling: oversampling[0]..=oversampling[1],
        mask: mask.as_ref().map(copy).transpose()?,
        threads,
        device: device(gpu),
    };
    Ok(Plan(if double {
        Precision::Double(make_plan(py, description, weights)?)
    } else {
        Precision::Single(make_plan(py, description, weights)?)
    }))
}

/// Returns upper bounds to the fixed memory and the memory for each visibility.
#[pyfunction]
fn memory(
    double: bool,
    size: [usize; 2],
    correct_w: bool,
    epsilon: f64,
    oversampling: [f64; 2],
    threads: usize,
    gpu: Option<usize>,
) -> PyResult<(usize, usize)> {
    fn estimate<T: Real>(
        image: &Image,
        w_term: WTerm,
        epsilon: f64,
        [min, max]: [f64; 2],
        gpu: Option<usize>,
    ) -> Result<Memory, wgridrs::Error> {
        let options = Options::<T> {
            w_term,
            epsilon,
            oversampling: min..=max,
            device: device(gpu),
            ..Options::default()
        };
        wgridrs::memory(image, &options)
    }

    let image = Image {
        size,
        // Does not matter.
        pixel_size: [1.0; 2],
        ..Image::default()
    };
    let w_term = w_term(correct_w, false);
    let estimate = if double {
        estimate::<f64>
    } else {
        estimate::<f32>
    };
    let memory = install(make_pool(threads)?.as_ref(), || {
        estimate(&image, w_term, epsilon, oversampling, gpu)
    })
    .map_err(|error| value_error(&error))?;
    Ok((memory.fixed, memory.per_visibility))
}

/// Overwrites `image`, which must have the precision of the plan, with the dirty image of
/// `visibilities`.
#[pyfunction]
fn grid(
    plan: &Bound<'_, Plan>,
    visibilities: Visibilities<'_>,
    image: &Bound<'_, PyAny>,
) -> PyResult<()> {
    match (&plan.get().0, visibilities) {
        (Precision::Single(handle), Visibilities::Single(v)) => grid_into(handle, &v, image),
        (Precision::Single(handle), Visibilities::Double(v)) => grid_into(handle, &v, image),
        (Precision::Double(handle), Visibilities::Single(v)) => grid_into(handle, &v, image),
        (Precision::Double(handle), Visibilities::Double(v)) => grid_into(handle, &v, image),
    }
}

/// Overwrites the selected `visibilities` with those predicted from `image`, which must have the
/// precision of the plan.
#[pyfunction]
fn degrid(
    plan: &Bound<'_, Plan>,
    image: &Bound<'_, PyAny>,
    visibilities: Visibilities<'_>,
) -> PyResult<()> {
    match (&plan.get().0, visibilities) {
        (Precision::Single(handle), Visibilities::Single(v)) => degrid_into(handle, image, &v),
        (Precision::Single(handle), Visibilities::Double(v)) => degrid_into(handle, image, &v),
        (Precision::Double(handle), Visibilities::Single(v)) => degrid_into(handle, image, &v),
        (Precision::Double(handle), Visibilities::Double(v)) => degrid_into(handle, image, &v),
    }
}

#[pymodule]
mod _core {
    #[pymodule_export]
    use super::{Plan, degrid, grid, memory, plan};
    #[pymodule_export]
    const VERSION: &str = wgridrs::VERSION;
}
