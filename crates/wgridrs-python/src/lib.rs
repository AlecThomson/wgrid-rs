//! The compiled part of the Python package.
//!
//! `python/wgridrs/_plan.py` converts the arguments to the types and memory layout that these
//! functions expect.

use std::ops::RangeInclusive;

use num_complex::Complex;
use numpy::{
    Element, PyArrayDyn, PyArrayMethods, PyReadonlyArrayDyn, PyReadwriteArrayDyn,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use rayon::{ThreadPool, ThreadPoolBuilder};
use wgridrs::{
    ATerms, Bands, Baselines, Device, Image, Memory, Options, Polarisation, Real, WTerm,
};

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

/// An image of either precision.
#[derive(FromPyObject)]
enum Pixels<'py> {
    Single(Bound<'py, PyArrayDyn<f32>>),
    Double(Bound<'py, PyArrayDyn<f64>>),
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

/// The attributes of `wgridrs.ATerms`.
#[derive(FromPyObject)]
struct PyATerms<'py> {
    responses: PyReadonlyArrayDyn<'py, Complex<f32>>,
    set_of_row: PyReadonlyArrayDyn<'py, usize>,
    stations_of_row: PyReadonlyArrayDyn<'py, usize>,
    extent: f64,
    /// `"intensity"` or `"full"`.
    polarisation: String,
}

impl PyATerms<'_> {
    fn view(&self) -> PyResult<ATerms<'_>> {
        let responses = self.responses.as_slice()?;
        let polarisation = match self.polarisation.as_str() {
            "intensity" => Polarisation::Intensity,
            "full" => Polarisation::Full,
            unknown => {
                return Err(PyValueError::new_err(format!(
                    "polarisation must be 'intensity' or 'full', not '{unknown}'"
                )));
            }
        };
        Ok(ATerms {
            responses: responses.as_chunks().0.as_chunks().0.into(),
            set_of_row: self.set_of_row.as_slice()?.into(),
            stations_of_row: self.stations_of_row.as_slice()?.as_chunks().0.into(),
            // The axes are the set, the station, l, m, the feed and the polarisation.
            stations: self.responses.shape()[1],
            extent: self.extent,
            polarisation,
        })
    }

    fn copy(&self) -> PyResult<ATerms<'static>> {
        let view = self.view()?;
        Ok(ATerms {
            responses: view.responses.into_owned().into(),
            set_of_row: view.set_of_row.into_owned().into(),
            stations_of_row: view.stations_of_row.into_owned().into(),
            stations: view.stations,
            extent: view.extent,
            polarisation: view.polarisation,
        })
    }
}

/// The arguments of [`plan`] that do not depend on the precision.
struct Description {
    baselines: Baselines<'static>,
    image: Image,
    w_term: WTerm,
    epsilon: f64,
    oversampling: RangeInclusive<f64>,
    a_terms: Option<ATerms<'static>>,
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
        a_terms,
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
        a_terms,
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
    a_terms: Option<PyATerms<'_>>,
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
        a_terms: a_terms.as_ref().map(PyATerms::copy).transpose()?,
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

/// Returns the size, pixel size and centre of the raster.
#[pyfunction]
fn raster(
    size: [usize; 2],
    pixel_size: [f64; 2],
    centre: [f64; 2],
    extent: f64,
) -> PyResult<([usize; 2], [f64; 2], [f64; 2])> {
    let image = Image {
        size,
        pixel_size,
        centre,
    };
    let raster = wgridrs::raster(&image, extent).map_err(|error| value_error(&error))?;
    Ok((raster.size, raster.pixel_size, raster.centre))
}

/// Overwrites `weights`, a single- or double-precision array, with the sum of weights of each pixel.
#[pyfunction]
#[expect(
    clippy::needless_pass_by_value,
    reason = "PyO3 creates the arrays for the call"
)]
fn weight_image(
    size: [usize; 2],
    pixel_size: [f64; 2],
    centre: [f64; 2],
    a_terms: PyATerms<'_>,
    weight_of_row: PyReadonlyArrayDyn<'_, f64>,
    weights: Pixels<'_>,
) -> PyResult<()> {
    fn compute<T: Real + Element>(
        image: &Image,
        a_terms: &ATerms<'_>,
        weight_of_row: &[f64],
        weights: &Bound<'_, PyArrayDyn<T>>,
    ) -> PyResult<()> {
        let result = (weights.py())
            .detach(|| wgridrs::weight_image(image, a_terms, weight_of_row))
            .map_err(|error| value_error(&error))?;
        let mut weights = weights.try_readwrite()?;
        weights.as_slice_mut()?.copy_from_slice(&result);
        Ok(())
    }

    let image = Image {
        size,
        pixel_size,
        centre,
    };
    let (a_terms, weight_of_row) = (a_terms.view()?, weight_of_row.as_slice()?);
    match weights {
        Pixels::Single(weights) => compute(&image, &a_terms, weight_of_row, &weights),
        Pixels::Double(weights) => compute(&image, &a_terms, weight_of_row, &weights),
    }
}

/// Returns upper bounds to the fixed memory and the memory for each visibility.
#[pyfunction]
#[expect(
    clippy::too_many_arguments,
    clippy::needless_pass_by_value,
    reason = "Python passes them by name, and PyO3 creates the arrays for the call"
)]
fn memory(
    double: bool,
    size: [usize; 2],
    pixel_size: [f64; 2],
    correct_w: bool,
    epsilon: f64,
    oversampling: [f64; 2],
    a_terms: Option<PyATerms<'_>>,
    threads: usize,
    gpu: Option<usize>,
) -> PyResult<(usize, usize)> {
    fn estimate<T: Real>(
        image: &Image,
        w_term: WTerm,
        epsilon: f64,
        [min, max]: [f64; 2],
        a_terms: Option<ATerms<'_>>,
        gpu: Option<usize>,
    ) -> Result<Memory, wgridrs::Error> {
        let options = Options::<T> {
            w_term,
            epsilon,
            oversampling: min..=max,
            a_terms,
            device: device(gpu),
            ..Options::default()
        };
        wgridrs::memory(image, &options)
    }

    let image = Image {
        size,
        pixel_size,
        ..Image::default()
    };
    let w_term = w_term(correct_w, false);
    let a_terms = a_terms.as_ref().map(PyATerms::view).transpose()?;
    let estimate = if double {
        estimate::<f64>
    } else {
        estimate::<f32>
    };
    let memory = install(make_pool(threads)?.as_ref(), || {
        estimate(&image, w_term, epsilon, oversampling, a_terms, gpu)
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
    use super::{Plan, degrid, grid, memory, plan, raster, weight_image};
    #[pymodule_export]
    const VERSION: &str = wgridrs::VERSION;
}
