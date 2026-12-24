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

/// Accuracy and data selection from which a [`Plan`] is made.
///
/// ```
/// use num_complex::Complex;
/// use wgridrs::{Baselines, ImageGeometry, Planner, WTerm};
///
/// # fn main() -> Result<(), wgridrs::Error> {
/// let uvw = [[100.0, 20.0, 5.0], [-30.0, 80.0, 12.0]];
/// let frequencies = [1.0e9, 1.1e9];
/// let baselines = Baselines::uniform(&uvw, &frequencies)?;
/// let geometry = ImageGeometry::new([64, 64], [1e-3, 1e-3])?;
///
/// let plan = Planner::new(baselines, &geometry)
///     .w_term(WTerm::Correct { divide_by_n: false })
///     .epsilon(1e-5)
///     .plan::<f32>()?;
/// let image = plan.grid(&[Complex::ONE; 4]);
/// let visibilities = plan.degrid(&image);
/// # assert_eq!(visibilities.len(), 4);
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct Planner<'a> {
    baselines: Baselines<'a>,
    geometry: ImageGeometry,
    w_term: WTerm,
    epsilon: f64,
    oversampling: RangeInclusive<f64>,
    mask: Option<Cow<'a, [bool]>>,
}

impl<'a> Planner<'a> {
    /// Starts from a relative accuracy of 10⁻⁴ and full treatment of the w-term, without
    /// dividing by `n`.
    #[must_use]
    pub const fn new(baselines: Baselines<'a>, geometry: &ImageGeometry) -> Self {
        Self {
            baselines,
            geometry: *geometry,
            w_term: WTerm::Correct { divide_by_n: false },
            epsilon: 1e-4,
            oversampling: 1.1..=2.6,
            mask: None,
        }
    }

    /// Sets the treatment of the w-term.
    #[must_use]
    pub const fn w_term(mut self, w_term: WTerm) -> Self {
        self.w_term = w_term;
        self
    }

    /// Sets the relative accuracy, as the root mean square error over the result.
    #[must_use]
    pub const fn epsilon(mut self, epsilon: f64) -> Self {
        self.epsilon = epsilon;
        self
    }

    /// Limits the ratio of grid to image size. Lower values save memory.
    #[must_use]
    pub const fn oversampling(mut self, range: RangeInclusive<f64>) -> Self {
        self.oversampling = range;
        self
    }

    /// Uses only the visibilities whose entry is true. Degridding sets the others to zero.
    #[must_use]
    pub fn mask(mut self, mask: impl Into<Cow<'a, [bool]>>) -> Self {
        self.mask = Some(mask.into());
        self
    }

    /// Coordinates of the visibilities.
    #[must_use]
    pub const fn baselines(&self) -> &Baselines<'a> {
        &self.baselines
    }

    /// Chooses the kernel and grid size, and sorts the visibilities, with unit weights.
    ///
    /// # Errors
    ///
    /// Fails if the accuracy is out of reach, if the mask has the wrong length, or if the
    /// problem is too large to index.
    pub fn plan<T: Real>(self) -> Result<Plan<'a, T>, Error> {
        self.build(None)
    }

    /// Like [`Planner::plan`], but multiplies each visibility by its weight, both before
    /// gridding and after degridding. Skips those with zero weight.
    ///
    /// # Errors
    ///
    /// Fails under the conditions of [`Planner::plan`], or if there is not one weight per
    /// visibility.
    pub fn plan_weighted<T: Real>(
        self,
        weights: impl Into<Cow<'a, [T]>>,
    ) -> Result<Plan<'a, T>, Error> {
        self.build(Some(weights.into()))
    }

    fn build<T: Real>(self, weights: Option<Cow<'a, [T]>>) -> Result<Plan<'a, T>, Error> {
        let Self {
            baselines,
            geometry,
            w_term,
            epsilon,
            oversampling,
            mask,
        } = self;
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
    /// Absent if no visibilities are selected.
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

    /// Computes the dirty image, the sum over all visibilities of `Re(V exp(+i phase))`.
    ///
    /// # Panics
    ///
    /// Panics if the number of visibilities does not match the baselines.
    #[must_use]
    pub fn grid(&self, visibilities: &[Complex<T>]) -> Vec<T> {
        assert_eq!(
            visibilities.len(),
            self.baselines.visibilities(),
            "number of visibilities"
        );
        let mut image = vec![T::ZERO; self.geometry.pixels()];
        if let Some(engine) = self.engine() {
            let source =
                |range, values: &mut Vec<_>| values.extend_from_slice(&visibilities[range]);
            engine.grid(&source, &mut image);
        }
        image
    }

    /// Overwrites `image` with the dirty image of visibilities given by a function.
    ///
    /// The function takes the index of a visibility. It is called once for each selected
    /// visibility, in no particular order and from several threads.
    ///
    /// # Panics
    ///
    /// Panics if the number of pixels does not match the image geometry.
    pub fn grid_into(&self, visibility: impl Fn(usize) -> Complex<T> + Sync, image: &mut [T]) {
        assert_eq!(image.len(), self.geometry.pixels(), "number of pixels");
        image.fill(T::ZERO);
        if let Some(engine) = self.engine() {
            let source = |range: Range<usize>, values: &mut Vec<_>| {
                values.extend(range.map(&visibility));
            };
            engine.grid(&source, image);
        }
    }

    /// Predicts visibilities, the sum over all pixels of `I exp(−i phase)`.
    ///
    /// Visibilities that are not selected become zero.
    ///
    /// # Panics
    ///
    /// Panics if the number of pixels does not match the image geometry.
    #[must_use]
    pub fn degrid(&self, image: &[T]) -> Vec<Complex<T>> {
        let mut visibilities = vec![Complex::ZERO; self.baselines.visibilities()];
        self.degrid_into(image, &mut visibilities);
        visibilities
    }

    /// Like [`Plan::degrid`], but writes the selected visibilities to an existing array and
    /// leaves the others unchanged.
    ///
    /// # Panics
    ///
    /// Panics if the number of pixels or visibilities does not match the plan.
    pub fn degrid_into(&self, image: &[T], visibilities: &mut [Complex<T>]) {
        assert_eq!(image.len(), self.geometry.pixels(), "number of pixels");
        assert_eq!(
            visibilities.len(),
            self.baselines.visibilities(),
            "number of visibilities"
        );
        if let Some(engine) = self.engine() {
            engine.degrid(image, visibilities);
        }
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
