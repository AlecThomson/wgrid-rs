use std::borrow::Cow;
use std::ops::{Range, RangeInclusive};

use num_complex::Complex;
use rayon::prelude::*;

use crate::baselines::{Baselines, Coordinates};
use crate::cost::{self, Workload};
use crate::device::{Backend, Device};
#[cfg(feature = "gpu")]
use crate::gpu;
use crate::image::{Image, WTerm};
use crate::index::Index;
use crate::kernel::{self, Parameters};
use crate::layout::{Curvature, Extent, Layout, MAX_CELLS};
use crate::real::convert;
use crate::visibilities::Visibilities;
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
    pub oversampling: RangeInclusive<f64>,
    /// Factor for each visibility, applied before gridding and after degridding. Visibilities with
    /// zero weight are not used.
    pub weights: Option<Cow<'a, [T]>>,
    /// Only visibilities whose entry is true are used.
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
    /// Absent if no visibilities are used.
    work: Option<Work>,
}

#[derive(Debug, Clone)]
struct Work {
    backend: Backend,
    kernel: Parameters,
    layout: Layout,
    index: Index,
}

impl<T: Real> Plan<'_, T> {
    #[cfg(feature = "subgrid-prototype")]
    pub(crate) fn cpu_engine(&self) -> Option<cpu::Engine<'_, T>> {
        let work = self.work.as_ref()?;
        Some(work.cpu_engine(self.visibilities(work)))
    }

    #[cfg(all(feature = "gpu", feature = "subgrid-prototype"))]
    pub(crate) fn gpu_parts(&self) -> Option<(&wgridrs_gpu::Device, Visibilities<'_, T>, &Index)> {
        let work = self.work.as_ref()?;
        match &work.backend {
            Backend::Cpu => None,
            Backend::Gpu(device) => Some((device, self.visibilities(work), &work.index)),
        }
    }

    fn visibilities<'p>(&'p self, work: &'p Work) -> Visibilities<'p, T> {
        Visibilities {
            baselines: &self.baselines,
            layout: &work.layout,
            weights: self.weights.as_deref(),
        }
    }
}

impl Work {
    fn cpu_engine<'p, T: Real>(&'p self, visibilities: Visibilities<'p, T>) -> cpu::Engine<'p, T> {
        cpu::Engine::new(visibilities, &self.index, &self.kernel)
    }

    #[cfg(feature = "gpu")]
    const fn gpu_engine<'p, T: Real>(
        &'p self,
        device: &'p wgridrs_gpu::Device,
        visibilities: Visibilities<'p, T>,
    ) -> gpu::Engine<'p, T> {
        gpu::Engine::new(device, visibilities, &self.index, &self.kernel)
    }
}

/// Chooses the kernel and grid size, and sorts the visibilities.
///
/// # Errors
///
/// Fails if the baselines, the image or the options are inconsistent or not finite, if the accuracy
/// is out of reach, if the problem is too large to index, or if the device is missing or unsuitable.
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
        weights,
        mask,
        device,
    } = options;
    let expected = baselines.visibilities();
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
    let selected = |index: usize| {
        mask.as_deref().is_none_or(|mask| mask[index])
            && weights
                .as_deref()
                .is_none_or(|weights| weights[index] != T::ZERO)
    };
    let extent = (0..baselines.rows())
        .into_par_iter()
        .map(|row| {
            let offset = baselines.visibility_range(row).start;
            Extent::of_row(&baselines, row, |channel| selected(offset + channel))
        })
        .reduce(|| Extent::EMPTY, Extent::merge);
    let kernels = kernel::candidates::<T>(
        matches!(w_term, WTerm::Correct { .. }),
        epsilon,
        &oversampling,
    )?;
    if extent.visibilities == 0 {
        return Ok(Plan {
            baselines,
            geometry,
            weights,
            work: None,
        });
    }

    let backend = Backend::open(device)?;
    let curvature = Curvature::new(&geometry);
    let workload = Workload::new::<T>(&geometry, w_term, &curvature, &extent, device);
    let choice = cost::cheapest(&workload, &kernels, |choice| {
        if choice.planes > MAX_CELLS || choice.cells.iter().any(|&cells| cells as f64 > MAX_CELLS) {
            return Err(Error::TooLarge("grid cells or w-planes"));
        }
        backend.check::<T>(choice.cells, geometry.size, choice.kernel.support)
    })?;
    let reach = (0..2).any(|i| {
        let coordinate = extent.uv[i] + extent.w[1] * curvature.tilt()[i].abs();
        coordinate * geometry.pixel_size[i] * choice.cells[i] as f64 > MAX_CELLS
    });
    if reach {
        return Err(Error::Undersampled);
    }
    let layout = Layout::new(
        &geometry,
        w_term,
        &curvature,
        extent.w,
        choice.cells,
        choice.kernel.support,
        workload.prefers_transposed(choice.cells),
    );
    let index = Index::new(&baselines, &layout, selected);
    Ok(Plan {
        baselines,
        geometry,
        weights,
        work: Some(Work {
            backend,
            kernel: choice.kernel,
            layout,
            index,
        }),
    })
}

/// Consecutive channels of one row, for which [`grid_from`] asks at once.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Run {
    /// Index of the row.
    pub row: usize,
    /// Channels within the band of the row.
    pub channels: Range<usize>,
    /// Indices of the same visibilities in an array of all visibilities.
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
    let mut image = vec![T::ZERO; plan.geometry.pixels()];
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
        plan.baselines.visibilities(),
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
    assert_eq!(image.len(), plan.geometry.pixels(), "number of pixels");
    image.fill(T::ZERO);
    if let Some(work) = &plan.work {
        let visibilities = plan.visibilities(work);
        match &work.backend {
            Backend::Cpu => work.cpu_engine(visibilities).grid(&read, image),
            #[cfg(feature = "gpu")]
            Backend::Gpu(device) => wgridrs_gpu::with_stream(|| {
                work.gpu_engine(device, visibilities).grid(&read, image)
            })?,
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
    let zeros = rayon::iter::repeat_n(Complex::ZERO, plan.baselines.visibilities());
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
    assert_eq!(image.len(), plan.geometry.pixels(), "number of pixels");
    assert_eq!(
        visibilities.len(),
        plan.baselines.visibilities(),
        "number of visibilities"
    );
    if let Some(work) = &plan.work {
        let access = plan.visibilities(work);
        match &work.backend {
            Backend::Cpu => work.cpu_engine(access).degrid(image, visibilities),
            #[cfg(feature = "gpu")]
            Backend::Gpu(device) => wgridrs_gpu::with_stream(|| {
                work.gpu_engine(device, access).degrid(image, visibilities)
            })?,
        }
    }
    Ok(())
}
