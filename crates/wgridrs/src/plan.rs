use std::borrow::Cow;
use std::ops::{Range, RangeInclusive};

use num_complex::Complex;
use rayon::prelude::*;

use crate::a_terms::{ATerms, Jones, Polarisation, Raster};
use crate::baselines::{Baselines, Coordinates};
use crate::cost::{self, Workload};
use crate::device::{Backend, Device};
#[cfg(feature = "gpu")]
use crate::gpu;
use crate::image::{Image, WTerm};
use crate::index::{Index, split_cell};
use crate::kernel::{self, Parameters};
use crate::layout::{Curvature, Extent, Layout, MAX_CELLS};
#[cfg(feature = "gpu")]
use crate::patches::Search;
use crate::patches::{Accuracy, Subgrids};
use crate::real::convert;
use crate::visibilities::{Selection, Visibilities};
use crate::{Error, Real, cpu};

/// Accuracy and data selection of a [`Plan`].
///
/// ```
/// use wgridrs::Options;
///
/// let options = Options {
///     epsilon: 1e-5,
///     weights: Some(vec![1.0_f32, 0.5].into()),
///     ..Options::default()
/// };
/// ```
#[derive(Debug, Clone)]
pub struct Options<'a, T: Real> {
    /// Treatment of the w-term. By default, it is corrected without dividing by `n`.
    pub w_term: WTerm,
    /// Relative accuracy, as the root mean square error over the result. 10⁻⁴ by default.
    pub epsilon: f64,
    /// Limits to the ratio of grid to image size. Lower values save memory. 1.1 to 2.6 by default.
    /// GPUs have a method that is faster for few visibilities and needs a ratio of 1.25 within the limits.
    /// With A-terms, the ratio is always about 1.25.
    pub oversampling: RangeInclusive<f64>,
    /// Responses of the stations that depend on direction. They give each visibility two or four
    /// correlations.
    pub a_terms: Option<ATerms<'a>>,
    /// Factor for each visibility, applied before gridding and after degridding. Visibilities with
    /// zero weight are not used.
    ///
    /// With A-terms, there is one for each correlation, as in the visibilities.
    pub weights: Option<Cow<'a, [T]>>,
    /// Only visibilities whose entry is true are used. It is as long as the weights.
    pub mask: Option<Cow<'a, [bool]>>,
    /// Where the transforms run. The CPU by default.
    pub device: Device,
}

impl<T: Real> Default for Options<'_, T> {
    fn default() -> Self {
        Self {
            w_term: WTerm::Correct { divide_by_n: false },
            epsilon: 1e-4,
            oversampling: 1.1..=2.6,
            a_terms: None,
            weights: None,
            mask: None,
            device: Device::Cpu,
        }
    }
}

/// Everything about a gridding problem that does not depend on the visibilities or the image.
///
/// It borrows the arrays that describe the problem, unless they were given as owned.
///
/// A plan can be used any number of times, in both directions and from several threads.
#[derive(Debug, Clone)]
pub struct Plan<'a, T: Real> {
    baselines: Coordinates<'a>,
    geometry: Image,
    weights: Option<Cow<'a, [T]>>,
    mask: Option<Cow<'a, [bool]>>,
    a_terms: Option<ATerms<'a>>,
    /// Absent if no visibilities are used.
    work: Option<Work>,
}

#[derive(Debug, Clone)]
struct Work {
    layout: Layout,
    method: Method,
}

/// How visibilities get to the grid and back.
#[derive(Debug, Clone)]
enum Method {
    /// Convolves each visibility with a kernel.
    Kernel {
        backend: Backend,
        kernel: Parameters,
        index: Index,
    },
    /// Collects visibilities in subgrids, for A-terms or because it is faster. The CPU does so only for A-terms.
    Subgrids {
        backend: Backend,
        subgrids: Subgrids,
    },
}

impl<T: Real> Plan<'_, T> {
    fn access<'p>(&'p self, work: &'p Work) -> Visibilities<'p, T> {
        Visibilities {
            baselines: &self.baselines,
            layout: &work.layout,
            selection: Selection {
                weights: self.weights.as_deref(),
                mask: self.mask.as_deref(),
            },
        }
    }

    /// Length of an array of all visibilities. With A-terms, there are several for each row and channel.
    #[must_use]
    pub fn visibilities(&self) -> usize {
        correlations(self.a_terms.as_ref()) * self.baselines.visibilities()
    }

    /// Length of an array of all images. There are several with [`Polarisation::Full`](crate::Polarisation::Full).
    #[must_use]
    pub fn pixels(&self) -> usize {
        images(self.a_terms.as_ref()) * self.geometry.pixels()
    }

    fn responses(&self) -> &[Jones] {
        (self.a_terms.as_ref()).map_or(&[], |a_terms| &a_terms.responses)
    }
}

/// Number of images.
fn images(a_terms: Option<&ATerms<'_>>) -> usize {
    a_terms.map_or(1, |a_terms| a_terms.polarisation.images())
}

/// Number of visibilities for each row and channel.
fn correlations(a_terms: Option<&ATerms<'_>>) -> usize {
    a_terms.map_or(1, |a_terms| a_terms.polarisation.correlations())
}

/// Chooses the kernel and grid size, and sorts the visibilities.
///
/// # Errors
///
/// Fails if the baselines, the image or the options are inconsistent or not finite, if the accuracy
/// is out of reach, if the problem is too large to index, or if the device is missing or unsuitable. With
/// A-terms, the accuracy is also out of reach if the responses change faster than their extent allows, and
/// responses that are used have to be finite.
pub fn plan<'a, T: Real>(
    baselines: Baselines<'a>,
    image: &Image,
    options: Options<'a, T>,
) -> Result<Plan<'a, T>, Error> {
    let baselines = Coordinates::new(baselines)?;
    image.check()?;
    let geometry = *image;
    let Options {
        w_term,
        epsilon,
        oversampling,
        mut a_terms,
        weights,
        mask,
        device,
    } = options;
    let correlations = correlations(a_terms.as_ref());
    let expected = correlations * baselines.visibilities();
    for actual in [
        mask.as_deref().map(<[_]>::len),
        weights.as_deref().map(<[_]>::len),
    ]
    .into_iter()
    .flatten()
    {
        if actual != expected {
            return Err(Error::SelectionLength { expected, actual });
        }
    }
    let channels = (0..baselines.bands()).map(|band| baselines.band(band).len());
    if baselines.rows().max(channels.max().unwrap_or(0)) > u32::MAX as usize {
        return Err(Error::TooLarge("rows or channels"));
    }
    let selection = Selection {
        weights: weights.as_deref(),
        mask: mask.as_deref(),
    };
    let selected = |index: usize| {
        let mut indices = correlations * index..correlations * (index + 1);
        indices.any(|index| selection.contains(index))
    };
    let extent = (0..baselines.rows())
        .into_par_iter()
        .map(|row| {
            let offset = baselines.visibility_range(row).start;
            Extent::of_row(&baselines, row, |channel| selected(offset + channel))
        })
        .reduce(|| Extent::EMPTY, Extent::merge);
    let problem = Problem {
        geometry,
        w_term,
        device,
        curvature: Curvature::new(&geometry),
        extent,
    };
    let is_empty = extent.visibilities == 0;
    let work = if let Some(a_terms) = &mut a_terms {
        let raster = Raster::new(&geometry, a_terms.extent)?;
        a_terms.check(baselines.rows(), &raster)?;
        let is_used = |row: usize, correlation: usize| {
            (baselines.visibility_range(row))
                .any(|index| selection.contains(correlations * index + correlation))
        };
        if let Some(responses) = a_terms.without_missing(&raster, is_used)? {
            a_terms.responses = responses.into();
        }
        (!is_empty)
            .then(|| problem.with_subgrids::<T>(&baselines, a_terms, &raster, epsilon, selected))
            .transpose()?
    } else {
        let w_correction = matches!(w_term, WTerm::Correct { .. });
        let kernels = kernel::candidates::<T>(w_correction, epsilon, &oversampling)?;
        let subgrids = oversampling.contains(&Raster::OVERSAMPLING);
        (!is_empty)
            .then(|| {
                let epsilon = subgrids.then_some(epsilon);
                problem.without_a_terms::<T>(&baselines, &kernels, epsilon, selected)
            })
            .transpose()?
    };
    Ok(Plan {
        baselines,
        geometry,
        weights,
        mask,
        a_terms,
        work,
    })
}

/// What decides how to calculate, besides the coordinates.
struct Problem {
    geometry: Image,
    w_term: WTerm,
    device: Device,
    curvature: Curvature,
    extent: Extent,
}

impl Problem {
    /// Chooses a method, and sorts the visibilities for which `selected` is true.
    ///
    /// `epsilon` is the accuracy of subgrids, unless they are not allowed.
    #[cfg_attr(
        not(feature = "gpu"),
        expect(unused_variables, reason = "only GPUs have subgrids without A-terms")
    )]
    fn without_a_terms<T: Real>(
        &self,
        baselines: &Coordinates<'_>,
        kernels: &[Parameters],
        epsilon: Option<f64>,
        selected: impl Fn(usize) -> bool + Sync,
    ) -> Result<Work, Error> {
        let Self {
            geometry,
            curvature,
            extent,
            ..
        } = self;
        let backend = Backend::open(self.device)?;
        let workload = Workload::new::<T>(geometry, self.w_term, curvature, extent, self.device);
        let choice = cost::cheapest(&workload, kernels, |choice| {
            if choice.planes > MAX_CELLS
                || choice.cells.iter().any(|&cells| cells as f64 > MAX_CELLS)
            {
                return Err(Error::TooLarge("grid cells or w-planes"));
            }
            backend.check::<T>(choice.cells, geometry.size, choice.kernel.support)
        });
        #[cfg(feature = "gpu")]
        if let Backend::Gpu(device) = &backend
            && let Some(epsilon) = epsilon
        {
            let accuracy = Accuracy {
                epsilon,
                precision: T::PRECISION,
            };
            let limit = (choice.as_ref()).map_or(f64::INFINITY, |choice| workload.time(choice));
            if let Some(work) =
                self.with_tiles::<T>(device, baselines, &workload, accuracy, limit, &selected)
            {
                return Ok(work);
            }
        }
        let choice = choice?;
        self.check_reach(choice.cells)?;
        let layout = Layout::new(
            geometry,
            self.w_term,
            curvature,
            extent.w,
            choice.cells,
            choice.kernel.support,
            workload.prefers_transposed(choice.cells),
        );
        let index = Index::new(baselines, &layout, |cell| split_cell(cell).0, selected);
        Ok(Work {
            layout,
            method: Method::Kernel {
                backend,
                kernel: choice.kernel,
                index,
            },
        })
    }

    /// Divides the visibilities for which `selected` is true among subgrids without A-terms, if this is
    /// possible and its estimated run time is below `limit`.
    #[cfg(feature = "gpu")]
    fn with_tiles<T: Real>(
        &self,
        device: &wgridrs_gpu::Device,
        baselines: &Coordinates<'_>,
        workload: &Workload,
        accuracy: Accuracy,
        limit: f64,
        selected: impl Fn(usize) -> bool + Sync,
    ) -> Option<Work> {
        /// Sizes of the subgrids. Larger ones need fewer w-planes.
        const SIZES: [usize; 3] = [32, 48, 64];
        let cells = Raster::cells(&self.geometry);
        if cells.iter().any(|&cells| cells as f64 > MAX_CELLS) || self.check_reach(cells).is_err() {
            return None;
        }
        let sizes: Vec<usize> = (SIZES.into_iter())
            .filter(|size| {
                let shared = wgridrs_gpu::Subgridder::shared_memory::<T::Number>(*size);
                cells.iter().all(|cells| size <= cells)
                    && wgridrs_gpu::Stack::check::<T::Number>(
                        device,
                        cells,
                        self.geometry.size,
                        1,
                        shared,
                        0,
                    )
                    .is_ok()
            })
            .collect();
        let (subgrids, layout) = Subgrids::cheapest(
            baselines,
            &self.unit_layout(cells),
            &self.extent,
            Search {
                sizes: &sizes,
                accuracy,
                time: |layers, size, subgrids| workload.subgrid_time(cells, layers, size, subgrids),
                limit,
            },
            selected,
        )?;
        Some(Work {
            layout,
            method: Method::Subgrids {
                backend: Backend::Gpu(device.clone()),
                subgrids,
            },
        })
    }

    /// The layout of a grid without a kernel.
    fn unit_layout(&self, cells: [usize; 2]) -> Layout {
        Layout::new(
            &self.geometry,
            self.w_term,
            &self.curvature,
            self.extent.w,
            cells,
            1,
            true,
        )
    }

    /// Divides the visibilities for which `selected` is true among subgrids, for A-terms.
    fn with_subgrids<T: Real>(
        &self,
        baselines: &Coordinates<'_>,
        a_terms: &ATerms<'_>,
        raster: &Raster,
        epsilon: f64,
        selected: impl Fn(usize) -> bool + Sync,
    ) -> Result<Work, Error> {
        let backend = Backend::open(self.device)?;
        #[cfg(feature = "gpu")]
        if let Backend::Gpu(device) = &backend {
            wgridrs_gpu::Stack::check::<T::Number>(
                device,
                raster.cells,
                self.geometry.size,
                a_terms.polarisation.images(),
                wgridrs_gpu::Subgridder::shared_memory::<T::Number>(raster.size),
                size_of_val::<[Jones]>(&a_terms.responses),
            )?;
        }
        self.check_reach(raster.cells)?;
        let (subgrids, layout) = Subgrids::new(
            baselines,
            &self.unit_layout(raster.cells),
            a_terms,
            raster,
            self.extent.w,
            Accuracy {
                epsilon,
                precision: T::PRECISION,
            },
            selected,
        )?;
        Ok(Work {
            layout,
            method: Method::Subgrids { backend, subgrids },
        })
    }

    /// Checks that no visibility is too far from the origin of the uv-plane to index its cell.
    fn check_reach(&self, cells: [usize; 2]) -> Result<(), Error> {
        let too_far = (0..2).any(|i| {
            let coordinate = self.extent.uv[i] + self.extent.w[1] * self.curvature.tilt()[i].abs();
            coordinate * self.geometry.pixel_size[i] * cells[i] as f64 > MAX_CELLS
        });
        if too_far {
            Err(Error::Undersampled)
        } else {
            Ok(())
        }
    }
}

/// Consecutive channels of one row, for which [`grid_from`] asks at once.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Run {
    /// Index of the row.
    pub row: usize,
    /// Channels within the band of the row.
    pub channels: Range<usize>,
    /// Indices of the same visibilities in an array of all visibilities. With A-terms, there are several for
    /// each channel.
    pub indices: Range<usize>,
}

/// Computes the dirty image, the sum over all visibilities of `Re(V exp(+i phase))`.
///
/// # Errors
///
/// Fails if a GPU fails, for example because its memory is full. The CPU never fails.
///
/// # Panics
///
/// Panics if the number of visibilities does not match the plan.
pub fn grid<T: Real>(plan: &Plan<'_, T>, visibilities: &[Complex<T>]) -> Result<Vec<T>, Error> {
    let mut image = vec![T::ZERO; plan.pixels()];
    grid_into(plan, visibilities, &mut image)?;
    Ok(image)
}

/// Like [`grid`], but overwrites an existing image, and accepts visibilities of either precision.
///
/// # Errors
///
/// Fails if a GPU fails, for example because its memory is full. The image is then not usable. The
/// CPU never fails.
///
/// # Panics
///
/// Panics if the number of visibilities or pixels does not match the plan.
pub fn grid_into<T: Real, V: Real>(
    plan: &Plan<'_, T>,
    visibilities: &[Complex<V>],
    image: &mut [T],
) -> Result<(), Error> {
    assert_eq!(
        visibilities.len(),
        plan.visibilities(),
        "number of visibilities"
    );
    let read = |run: Run, values: &mut [Complex<T>]| {
        for (value, &visibility) in values.iter_mut().zip(&visibilities[run.indices]) {
            *value = convert(visibility);
        }
    };
    grid_from(plan, read, image)
}

/// Like [`grid_into`], but gets the visibilities from a function.
///
/// The function stores the visibilities of a [`Run`] in a slice, which is initially zero. The runs
/// cover each visibility that is used once. They come in no particular order and from several
/// threads.
///
/// # Errors
///
/// Fails if a GPU fails, for example because its memory is full. The CPU never fails.
///
/// # Panics
///
/// Panics if the number of pixels does not match the plan.
pub fn grid_from<T: Real>(
    plan: &Plan<'_, T>,
    read: impl Fn(Run, &mut [Complex<T>]) + Sync,
    image: &mut [T],
) -> Result<(), Error> {
    assert_eq!(image.len(), plan.pixels(), "number of pixels");
    image.fill(T::ZERO);
    if let Some(work) = &plan.work {
        let access = plan.access(work);
        match &work.method {
            Method::Kernel {
                backend,
                kernel,
                index,
            } => match backend {
                Backend::Cpu => cpu::Engine::new(access, index, kernel).grid(&read, image),
                #[cfg(feature = "gpu")]
                Backend::Gpu(device) => wgridrs_gpu::with_stream(|| {
                    gpu::Engine::new(device, access, index, kernel).grid(&read, image)
                })?,
            },
            Method::Subgrids { backend, subgrids } => {
                let responses = plan.responses();
                let polarisation = plan.a_terms.as_ref().map(|a_terms| a_terms.polarisation);
                match backend {
                    Backend::Cpu => {
                        let engine = cpu::subgrids::Engine::new(access, subgrids, responses);
                        if polarisation == Some(Polarisation::Full) {
                            engine.grid::<4>(&read, image);
                        } else {
                            engine.grid::<2>(&read, image);
                        }
                    }
                    #[cfg(feature = "gpu")]
                    Backend::Gpu(device) => wgridrs_gpu::with_stream(|| {
                        let engine =
                            gpu::subgrids::Engine::new(device, access, subgrids, responses);
                        match polarisation {
                            None => engine.grid::<1>(&read, image),
                            Some(Polarisation::Intensity) => engine.grid::<2>(&read, image),
                            Some(Polarisation::Full) => engine.grid::<4>(&read, image),
                        }
                    })?,
                }
            }
        }
    }
    Ok(())
}

/// Predicts visibilities, the sum over all pixels of `I exp(−i phase)`.
///
/// Visibilities that are not used become zero.
///
/// # Errors
///
/// Fails if a GPU fails, for example because its memory is full. The CPU never fails.
///
/// # Panics
///
/// Panics if the number of pixels does not match the plan.
pub fn degrid<T: Real>(plan: &Plan<'_, T>, image: &[T]) -> Result<Vec<Complex<T>>, Error> {
    // In parallel, because the first access to new memory is slow.
    let zeros = rayon::iter::repeat_n(Complex::ZERO, plan.visibilities());
    let mut visibilities: Vec<_> = zeros.collect();
    degrid_into(plan, image, &mut visibilities)?;
    Ok(visibilities)
}

/// Like [`degrid`], but writes to an existing array of either precision, and leaves visibilities
/// that are not used unchanged.
///
/// # Errors
///
/// Fails if a GPU fails, for example because its memory is full. The CPU never fails.
///
/// # Panics
///
/// Panics if the number of pixels or visibilities does not match the plan.
pub fn degrid_into<T: Real, V: Real>(
    plan: &Plan<'_, T>,
    image: &[T],
    visibilities: &mut [Complex<V>],
) -> Result<(), Error> {
    assert_eq!(image.len(), plan.pixels(), "number of pixels");
    assert_eq!(
        visibilities.len(),
        plan.visibilities(),
        "number of visibilities"
    );
    if let Some(work) = &plan.work {
        let access = plan.access(work);
        match &work.method {
            Method::Kernel {
                backend,
                kernel,
                index,
            } => match backend {
                Backend::Cpu => {
                    cpu::Engine::new(access, index, kernel).degrid(image, visibilities);
                }
                #[cfg(feature = "gpu")]
                Backend::Gpu(device) => wgridrs_gpu::with_stream(|| {
                    gpu::Engine::new(device, access, index, kernel).degrid(image, visibilities)
                })?,
            },
            Method::Subgrids { backend, subgrids } => {
                let responses = plan.responses();
                let polarisation = plan.a_terms.as_ref().map(|a_terms| a_terms.polarisation);
                match backend {
                    Backend::Cpu => {
                        let engine = cpu::subgrids::Engine::new(access, subgrids, responses);
                        if polarisation == Some(Polarisation::Full) {
                            engine.degrid::<4, _>(image, visibilities);
                        } else {
                            engine.degrid::<2, _>(image, visibilities);
                        }
                    }
                    #[cfg(feature = "gpu")]
                    Backend::Gpu(device) => wgridrs_gpu::with_stream(|| {
                        let engine =
                            gpu::subgrids::Engine::new(device, access, subgrids, responses);
                        match polarisation {
                            None => engine.degrid::<1, _>(image, visibilities),
                            Some(Polarisation::Intensity) => {
                                engine.degrid::<2, _>(image, visibilities)
                            }
                            Some(Polarisation::Full) => engine.degrid::<4, _>(image, visibilities),
                        }
                    })?,
                }
            }
        }
    }
    Ok(())
}
