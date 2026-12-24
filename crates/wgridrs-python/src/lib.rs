//! The compiled part of the Python package.
//!
//! `python/wgridrs/_plan.py` converts the arguments to the types and memory layout that these
//! functions expect.

use std::ops::RangeInclusive;

use num_complex::Complex;
use numpy::{Element, PyReadonlyArrayDyn, PyReadwriteArrayDyn};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use rayon::{ThreadPool, ThreadPoolBuilder};
use wgridrs::{Bands, Baselines, Image, Options, Real, WTerm};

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

/// Runs `f` on `pool`, or else on the threads that all plans share.
fn install<R: Send>(pool: Option<&ThreadPool>, f: impl FnOnce() -> R + Send) -> R {
    match pool {
        Some(pool) => pool.install(f),
        None => f(),
    }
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
    } = description;
    let weights = weights
        .map(|weights| copy::<T>(&weights.extract()?))
        .transpose()?;
    let options = Options {
        w_term,
        epsilon,
        oversampling,
        weights: weights.map(Into::into),
        mask: mask.map(Into::into),
    };
    let pool = (threads > 0)
        .then(|| ThreadPoolBuilder::new().num_threads(threads).build())
        .transpose()
        .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
    let plan = py
        .detach(|| install(pool.as_ref(), || wgridrs::plan(baselines, &image, options)))
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    Ok(Handle { plan, pool })
}

fn grid_into<T: Real + Element>(
    handle: &Handle<T>,
    visibilities: &Bound<'_, PyAny>,
    image: &Bound<'_, PyAny>,
) -> PyResult<()>
where
    Complex<T>: Element,
{
    let visibilities: PyReadonlyArrayDyn<'_, Complex<T>> = visibilities.extract()?;
    let visibilities = visibilities.as_slice()?;
    let mut pixels: PyReadwriteArrayDyn<'_, T> = image.extract()?;
    let pixels = pixels.as_slice_mut()?;
    image.py().detach(|| {
        install(handle.pool.as_ref(), || {
            wgridrs::grid_into(&handle.plan, |index| visibilities[index], pixels);
        });
    });
    Ok(())
}

fn degrid_into<T: Real + Element>(
    handle: &Handle<T>,
    image: &Bound<'_, PyAny>,
    visibilities: &Bound<'_, PyAny>,
) -> PyResult<()>
where
    Complex<T>: Element,
{
    let pixels: PyReadonlyArrayDyn<'_, T> = image.extract()?;
    let pixels = pixels.as_slice()?;
    let mut visibilities: PyReadwriteArrayDyn<'_, Complex<T>> = visibilities.extract()?;
    let visibilities = visibilities.as_slice_mut()?;
    image.py().detach(|| {
        install(handle.pool.as_ref(), || {
            wgridrs::degrid_into(&handle.plan, pixels, visibilities);
        });
    });
    Ok(())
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
        w_term: if correct_w {
            WTerm::Correct { divide_by_n }
        } else {
            WTerm::Neglect
        },
        epsilon,
        oversampling: oversampling[0]..=oversampling[1],
        mask: mask.as_ref().map(copy).transpose()?,
        threads,
    };
    Ok(Plan(if double {
        Precision::Double(make_plan(py, description, weights)?)
    } else {
        Precision::Single(make_plan(py, description, weights)?)
    }))
}

/// Overwrites `image` with the dirty image of `visibilities`. Both must have the precision of the
/// plan.
#[pyfunction]
fn grid(
    plan: &Bound<'_, Plan>,
    visibilities: &Bound<'_, PyAny>,
    image: &Bound<'_, PyAny>,
) -> PyResult<()> {
    match &plan.get().0 {
        Precision::Single(handle) => grid_into(handle, visibilities, image),
        Precision::Double(handle) => grid_into(handle, visibilities, image),
    }
}

/// Overwrites the selected `visibilities` with those predicted from `image`. Both must have the
/// precision of the plan.
#[pyfunction]
fn degrid(
    plan: &Bound<'_, Plan>,
    image: &Bound<'_, PyAny>,
    visibilities: &Bound<'_, PyAny>,
) -> PyResult<()> {
    match &plan.get().0 {
        Precision::Single(handle) => degrid_into(handle, image, visibilities),
        Precision::Double(handle) => degrid_into(handle, image, visibilities),
    }
}

#[pymodule]
mod _core {
    #[pymodule_export]
    use super::{Plan, degrid, grid, plan};
}
