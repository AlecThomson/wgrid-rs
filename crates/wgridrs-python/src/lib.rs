//! The compiled part of the Python package.
//!
//! `python/wgridrs/_plan.py` converts the arguments to the types and memory layout that these
//! classes expect.

use num_complex::Complex;
use numpy::{Element, PyArrayDyn, PyArrayMethods, PyReadonlyArrayDyn};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use rayon::{ThreadPool, ThreadPoolBuilder};
use wgridrs::{Baselines, ImageGeometry, Options, Plan, Real, WTerm};

/// A plan with the threads that run it.
#[derive(Debug)]
struct Handle<T: Real> {
    plan: Plan<'static, T>,
    /// Absent if the plan uses the threads that all plans share.
    pool: Option<ThreadPool>,
}

impl<T: Real> Handle<T> {
    fn new(
        baselines: Baselines<'static>,
        geometry: &ImageGeometry,
        options: Options<'static, T>,
        threads: usize,
    ) -> PyResult<Self> {
        let pool = (threads > 0)
            .then(|| ThreadPoolBuilder::new().num_threads(threads).build())
            .transpose()
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
        let plan = install(pool.as_ref(), || {
            wgridrs::plan(baselines, geometry, options)
        });
        Ok(Self {
            plan: plan.map_err(|error| value_error(&error))?,
            pool,
        })
    }
}

/// Runs `f` on `pool`, or else on the threads that all plans share.
fn install<R: Send>(pool: Option<&ThreadPool>, f: impl FnOnce() -> R + Send) -> R {
    match pool {
        Some(pool) => pool.install(f),
        None => f(),
    }
}

fn value_error(error: &wgridrs::Error) -> PyErr {
    PyValueError::new_err(error.to_string())
}

/// Copies an array, so that a plan does not depend on what Python does with it later.
fn copy<T: Element + Copy>(array: &PyReadonlyArrayDyn<'_, T>) -> PyResult<Vec<T>> {
    Ok(array.as_slice()?.to_vec())
}

macro_rules! define {
    ($name:ident, $type:ty) => {
        #[pyclass(frozen, module = "wgridrs._core")]
        #[derive(Debug)]
        struct $name(Handle<$type>);

        #[pymethods]
        impl $name {
            #[new]
            #[expect(clippy::too_many_arguments, reason = "Python passes them by name")]
            fn new(
                py: Python<'_>,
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
                weights: Option<PyReadonlyArrayDyn<'_, $type>>,
                mask: Option<PyReadonlyArrayDyn<'_, bool>>,
                threads: usize,
            ) -> PyResult<Self> {
                let uvw = uvw.as_slice()?.as_chunks().0.to_vec();
                let frequencies = copy(&frequencies)?;
                let baselines = match band_of_row {
                    Some(bands) => Baselines::ragged(uvw, copy(&bands)?, &band_sizes, frequencies),
                    None => Baselines::uniform(uvw, frequencies),
                }
                .map_err(|error| value_error(&error))?
                .with_flips(flip);
                let geometry = ImageGeometry::new(size, pixel_size)
                    .and_then(|geometry| geometry.with_centre(centre))
                    .map_err(|error| value_error(&error))?;
                let w_term = if correct_w {
                    WTerm::Correct { divide_by_n }
                } else {
                    WTerm::Neglect
                };
                let options = Options {
                    w_term,
                    epsilon,
                    oversampling: oversampling[0]..=oversampling[1],
                    weights: weights.as_ref().map(copy).transpose()?.map(Into::into),
                    mask: mask.as_ref().map(copy).transpose()?.map(Into::into),
                };
                py.detach(|| Handle::new(baselines, &geometry, options, threads))
                    .map(Self)
            }

            /// Overwrites `image` with the dirty image of `visibilities`.
            fn grid(
                &self,
                py: Python<'_>,
                visibilities: PyReadonlyArrayDyn<'_, Complex<$type>>,
                image: &Bound<'_, PyArrayDyn<$type>>,
            ) -> PyResult<()> {
                let Handle { plan, pool } = &self.0;
                let visibilities = visibilities.as_slice()?;
                let mut image = image.try_readwrite()?;
                let image = image.as_slice_mut()?;
                py.detach(|| {
                    install(pool.as_ref(), || {
                        wgridrs::grid_into(plan, |index| visibilities[index], image);
                    });
                });
                Ok(())
            }

            /// Overwrites the selected `visibilities` with those predicted from `image`.
            fn degrid(
                &self,
                py: Python<'_>,
                image: PyReadonlyArrayDyn<'_, $type>,
                visibilities: &Bound<'_, PyArrayDyn<Complex<$type>>>,
            ) -> PyResult<()> {
                let Handle { plan, pool } = &self.0;
                let image = image.as_slice()?;
                let mut visibilities = visibilities.try_readwrite()?;
                let visibilities = visibilities.as_slice_mut()?;
                py.detach(|| {
                    install(pool.as_ref(), || {
                        wgridrs::degrid_into(plan, image, visibilities)
                    })
                });
                Ok(())
            }
        }
    };
}

define!(PlanF32, f32);
define!(PlanF64, f64);

#[pymodule]
mod _core {
    #[pymodule_export]
    use super::{PlanF32, PlanF64};
}
