use std::borrow::Cow;
use std::ops::{Range, RangeInclusive};

use num_complex::Complex;
use rayon::prelude::*;

use crate::baselines::Baselines;
use crate::cost::{self, Workload};
use crate::cpu::Engine;
use crate::image::{ImageGeometry, WTerm};
use crate::index::Index;
use crate::kernel::{self, Parameters};
use crate::layout::{Curvature, Extent, Layout};
use crate::{Error, Real};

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
}

impl<T: Real> Default for Options<'_, T> {
    fn default() -> Self {
        Self {
            w_term: WTerm::Correct { divide_by_n: false },
            epsilon: 1e-4,
            oversampling: 1.1..=2.6,
            weights: None,
            mask: None,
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
    baselines: Baselines<'a>,
    geometry: ImageGeometry,
    weights: Option<Cow<'a, [T]>>,
    /// Absent if no visibilities are used.
    work: Option<Work>,
}

#[derive(Debug, Clone)]
struct Work {
    kernel: Parameters,
    layout: Layout,
    index: Index,
}

impl<'a, T: Real> Plan<'a, T> {
    /// Coordinates of the visibilities.
    #[must_use]
    pub const fn baselines(&self) -> &Baselines<'a> {
        &self.baselines
    }

    /// Position of the image pixels.
    #[must_use]
    pub const fn geometry(&self) -> &ImageGeometry {
        &self.geometry
    }

    pub(crate) fn engine(&self) -> Option<Engine<'_, T>> {
        self.work.as_ref().map(|work| {
            Engine::new(
                &self.baselines,
                &work.layout,
                &work.index,
                self.weights.as_deref(),
                &work.kernel,
            )
        })
    }
}

/// Chooses the kernel and grid size, and sorts the visibilities.
///
/// # Errors
///
/// Fails if the accuracy is out of reach, if the weights or the mask have the wrong length, or if
/// the problem is too large to index.
pub fn plan<'a, T: Real>(
    baselines: Baselines<'a>,
    geometry: &ImageGeometry,
    options: Options<'a, T>,
) -> Result<Plan<'a, T>, Error> {
    let geometry = *geometry;
    let Options {
        w_term,
        epsilon,
        oversampling,
        weights,
        mask,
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

    let curvature = Curvature::new(&geometry);
    let workload = Workload::new::<T>(&geometry, w_term, &curvature, &extent);
    let choice = cost::cheapest(&workload, &kernels);
    // Coordinates are indexed by i32. The margin covers tiles and tilted w-planes.
    let limit = f64::from(i32::MAX / 4);
    if choice.planes > limit || choice.cells.iter().any(|&cells| cells as f64 > limit) {
        return Err(Error::TooLarge("grid cells or w-planes"));
    }
    let reach = (0..2).any(|i| {
        let coordinate = extent.uv[i] + extent.w[1] * curvature.tilt()[i].abs();
        coordinate * geometry.pixel_size()[i] * choice.cells[i] as f64 > limit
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
            kernel: choice.kernel,
            layout,
            index,
        }),
    })
}

/// Computes the dirty image, the sum over all visibilities of `Re(V exp(+i phase))`.
///
/// # Panics
///
/// Panics if the number of visibilities does not match the baselines.
#[must_use]
pub fn grid<T: Real>(plan: &Plan<'_, T>, visibilities: &[Complex<T>]) -> Vec<T> {
    assert_eq!(
        visibilities.len(),
        plan.baselines.visibilities(),
        "number of visibilities"
    );
    let mut image = vec![T::ZERO; plan.geometry.pixels()];
    if let Some(engine) = plan.engine() {
        let source = |range, values: &mut Vec<_>| values.extend_from_slice(&visibilities[range]);
        engine.grid(&source, &mut image);
    }
    image
}

/// Overwrites `image` with the dirty image of visibilities given by a function.
///
/// The function takes the index of a visibility. It is called once for each visibility
/// that is used, in no particular order and from several threads.
///
/// # Panics
///
/// Panics if the number of pixels does not match the image geometry.
pub fn grid_into<T: Real>(
    plan: &Plan<'_, T>,
    visibility: impl Fn(usize) -> Complex<T> + Sync,
    image: &mut [T],
) {
    assert_eq!(image.len(), plan.geometry.pixels(), "number of pixels");
    image.fill(T::ZERO);
    if let Some(engine) = plan.engine() {
        let source = |range: Range<usize>, values: &mut Vec<_>| {
            values.extend(range.map(&visibility));
        };
        engine.grid(&source, image);
    }
}

/// Predicts visibilities, the sum over all pixels of `I exp(−i phase)`.
///
/// Visibilities that are not used become zero.
///
/// # Panics
///
/// Panics if the number of pixels does not match the image geometry.
#[must_use]
pub fn degrid<T: Real>(plan: &Plan<'_, T>, image: &[T]) -> Vec<Complex<T>> {
    let mut visibilities = vec![Complex::ZERO; plan.baselines.visibilities()];
    degrid_into(plan, image, &mut visibilities);
    visibilities
}

/// Like [`degrid`], but writes to an existing array and leaves visibilities that are not
/// used unchanged.
///
/// # Panics
///
/// Panics if the number of pixels or visibilities does not match the plan.
pub fn degrid_into<T: Real>(plan: &Plan<'_, T>, image: &[T], visibilities: &mut [Complex<T>]) {
    assert_eq!(image.len(), plan.geometry.pixels(), "number of pixels");
    assert_eq!(
        visibilities.len(),
        plan.baselines.visibilities(),
        "number of visibilities"
    );
    if let Some(engine) = plan.engine() {
        engine.degrid(image, visibilities);
    }
}
