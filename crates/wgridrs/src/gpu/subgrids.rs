//! Gridding through subgrids, with or without A-terms.

use std::collections::VecDeque;

use num_complex::Complex;
use rayon::prelude::*;
use wgridrs_gpu::{
    Device, Download, Raster, Real as _, Subgrid, SubgridSamples, Subgridder, Window,
};

use super::canvas::Canvas;
use super::{BATCH, PENDING, to_u32};
use crate::a_terms::Jones;
use crate::correct::Attenuation;
use crate::patches::{Patch, Subgrids};
use crate::shared::Chunks;
use crate::visibilities::{OUTPUT_CHUNK, Source, Visibilities};
use crate::{Error, Real};

/// Number of pixels of all images of the subgrids that are worked on at a time.
const BATCH_PIXELS: usize = 1 << 23;

/// Number of patches that a thread prepares at least.
const JOB: usize = 16;

/// Grids and degrids on a GPU through subgrids.
///
/// The number of correlations `C` is one without A-terms, and otherwise two or four.
#[derive(Debug)]
pub(crate) struct Engine<'p, T> {
    device: &'p Device,
    visibilities: Visibilities<'p, T>,
    subgrids: &'p Subgrids,
    /// Empty without A-terms.
    responses: &'p [Jones],
}

impl<'p, T: Real> Engine<'p, T> {
    pub(crate) const fn new(
        device: &'p Device,
        visibilities: Visibilities<'p, T>,
        subgrids: &'p Subgrids,
        responses: &'p [Jones],
    ) -> Self {
        Self {
            device,
            visibilities,
            subgrids,
            responses,
        }
    }

    /// Overwrites `images` with those of the visibilities from `source`.
    pub(crate) fn grid<const C: usize>(
        &self,
        source: &Source<'_, T>,
        images: &mut [T],
    ) -> Result<(), Error> {
        let subgridder = self.subgridder();
        let mut canvas = Canvas::to_image::<T>(
            self.device,
            self.visibilities.layout,
            Attenuation::Taper(self.subgrids.taper),
            self.occupied_rows(),
            image_count(C),
        );
        for layer in self.layers() {
            // Layers on which all visibilities are zero do not have to be transformed.
            let mut is_empty = true;
            for batch in split(layer, self.subgrids.size, image_count(C)) {
                let (samples, is_zero) = self.samples::<C>(batch, Some(source));
                if !is_zero {
                    is_empty = false;
                    subgridder.grid::<T::Number, C>(canvas.stack(), samples);
                }
            }
            if !is_empty {
                canvas.transform::<T>(layer[0].layer);
            }
        }
        canvas.finish(images)
    }

    /// Predicts the selected visibilities. Leaves the others unchanged.
    pub(crate) fn degrid<const C: usize, V: Real>(
        &self,
        images: &[T],
        visibilities: &mut [Complex<V>],
    ) -> Result<(), Error> {
        let subgridder = self.subgridder();
        let mut canvas = Canvas::to_grid(
            self.device,
            self.visibilities.layout,
            Attenuation::Taper(self.subgrids.taper),
            self.occupied_rows(),
            images,
        );
        let sink = Chunks::new(visibilities, OUTPUT_CHUNK);
        let mut finished = VecDeque::new();
        for layer in self.layers() {
            canvas.transform::<T>(layer[0].layer);
            for batch in split(layer, self.subgrids.size, image_count(C)) {
                let (samples, _) = self.samples::<C>(batch, None);
                let values = subgridder.degrid::<T::Number, C>(canvas.stack(), samples);
                finished.push_back((batch, values));
                if finished.len() > PENDING
                    && let Some((batch, values)) = finished.pop_front()
                {
                    self.store(batch, values, &sink)?;
                }
            }
        }
        for (batch, values) in finished {
            self.store(batch, values, &sink)?;
        }
        Ok(())
    }

    /// Subgrids that share a layer.
    fn layers(&self) -> impl Iterator<Item = &'p [Patch]> {
        self.subgrids.patches().chunk_by(|a, b| a.layer == b.layer)
    }

    fn subgridder(&self) -> Subgridder {
        let size = self.subgrids.size;
        let normalisation = ((size * size) as f64).recip();
        let pixels = self.subgrids.taper.pixels(self.visibilities.layout, size);
        let narrow = T::Number::narrow;
        Subgridder::new(
            self.device,
            Raster {
                size,
                screen: pixels.iter().map(|pixel| narrow(pixel.screen)).collect(),
                taper: (pixels.iter())
                    .map(|pixel| narrow(pixel.taper * normalisation))
                    .collect(),
                responses: self.responses.par_iter().copied().collect(),
            },
        )
    }

    /// The grid rows from the first to the last that a subgrid covers.
    fn occupied_rows(&self) -> Window {
        let cells = self.visibilities.layout.rows.cells;
        let centres = self.subgrids.patches().iter().map(|patch| patch.centre[0]);
        let [low, high] = centres.fold([i32::MAX, i32::MIN], |[low, high], row| {
            [low.min(row), high.max(row)]
        });
        Window {
            first: self.origin(low, cells),
            count: (low.abs_diff(high) as usize + self.subgrids.size).min(cells),
        }
    }

    /// First cell of a subgrid along an axis.
    const fn origin(&self, centre: i32, cells: usize) -> usize {
        let wrapped = centre.rem_euclid(to_i32(cells)).unsigned_abs() as usize;
        (wrapped + cells - self.subgrids.size / 2) % cells
    }

    /// Prepares the visibilities of patches for the device. Without a source, there are no values.
    ///
    /// Also returns whether all of them are zero.
    fn samples<const C: usize>(
        &self,
        patches: &[Patch],
        source: Option<&Source<'_, T>>,
    ) -> (SubgridSamples<T::Number, C>, bool) {
        let layout = self.visibilities.layout;
        let total = patches.iter().map(|patch| patch.count).sum();
        let mut positions = self.device.staging::<[T::Number; 4]>(total);
        let mut values = source.map(|_| self.device.staging::<[Complex<T::Number>; C]>(total));
        let mut rest_positions = bytemuck::cast_slice_mut(positions.as_mut_slice());
        let mut rest_values: &mut [[Complex<T>; C]] =
            values.as_mut().map_or_else(Default::default, |values| {
                bytemuck::cast_slice_mut(values.as_mut_slice())
            });
        let mut jobs = Vec::with_capacity(patches.len());
        let mut subgrids = Vec::with_capacity(patches.len());
        let mut start = 0;
        for patch in patches {
            let end = start + patch.count;
            subgrids.push(Subgrid {
                start: to_u32(start),
                end: to_u32(end),
                responses: patch.responses,
                origin: [
                    to_u32(self.origin(patch.centre[0], layout.rows.cells)),
                    to_u32(self.origin(patch.centre[1], layout.columns.cells)),
                ],
            });
            jobs.push((
                patch,
                rest_positions
                    .split_off_mut(..patch.count)
                    .unwrap_or_default(),
                rest_values.split_off_mut(..patch.count).unwrap_or_default(),
            ));
            start = end;
        }
        let is_zero = jobs
            .into_par_iter()
            .enumerate()
            .with_min_len(JOB)
            .map(|(index, (patch, positions, values))| {
                self.prepare(index, patch, source, positions, values);
                values
                    .as_flattened()
                    .iter()
                    .all(|&value| value == Complex::ZERO)
            })
            .reduce(|| true, |a, b| a && b);
        let samples = SubgridSamples {
            positions,
            values,
            subgrids,
        };
        (samples, is_zero)
    }

    fn prepare<const C: usize>(
        &self,
        index: usize,
        patch: &Patch,
        source: Option<&Source<'_, T>>,
        positions: &mut [[T; 4]],
        values: &mut [[Complex<T>; C]],
    ) {
        let planes = self.visibilities.layout.w_planes;
        let layer = planes.map_or(0.0, |planes| planes.position(patch.layer) / planes.step);
        let [row, column] = patch.centre.map(f64::from);
        values.fill([Complex::ZERO; C]);
        let mut start = 0;
        for span in self.subgrids.spans(patch) {
            let end = start + span.count as usize;
            if let Some(source) = source {
                self.visibilities
                    .read(*span, source, &mut values[start..end]);
            }
            let frame = self.visibilities.frame(*span);
            let frequencies = self.visibilities.frequencies(*span);
            for (position, &frequency) in positions[start..end].iter_mut().zip(frequencies) {
                let [x, y, w] = frame.position(frequency);
                *position = [x - row, y - column, w - layer, index as f64].map(T::from_f64_lossy);
            }
            start = end;
        }
    }

    /// Writes the visibilities that come back from the device.
    fn store<const C: usize, V: Real>(
        &self,
        patches: &[Patch],
        values: Download<'_, [Complex<T::Number>; C]>,
        sink: &Chunks<'_, Complex<V>>,
    ) -> Result<(), Error> {
        Ok(values.read(|values| {
            let mut rest: &[[Complex<T>; C]] = bytemuck::cast_slice(values);
            let mut jobs = Vec::with_capacity(patches.len());
            for patch in patches {
                let (values, remainder) = rest.split_at(patch.count);
                jobs.push((patch, values));
                rest = remainder;
            }
            jobs.into_par_iter()
                .with_min_len(JOB)
                .for_each(|(patch, values)| {
                    let mut values = values.iter().copied();
                    for span in self.subgrids.spans(patch) {
                        let part = values.by_ref().take(span.count as usize);
                        self.visibilities.write(*span, part, sink);
                    }
                });
        })?)
    }
}

/// Number of images for a number of correlations.
const fn image_count(correlations: usize) -> usize {
    if correlations == 4 { 4 } else { 1 }
}

/// Splits patches into parts that the device works on at a time.
fn split(patches: &[Patch], size: usize, images: usize) -> impl Iterator<Item = &[Patch]> {
    let limit = (BATCH_PIXELS / (images * size * size)).max(1);
    let mut rest = patches;
    std::iter::from_fn(move || {
        let mut sum = 0;
        let end = rest.iter().take(limit).position(|patch| {
            sum += patch.count;
            sum > BATCH
        });
        let end = end.map_or_else(|| rest.len().min(limit), |end| end.max(1));
        let (part, remainder) = rest.split_at(end);
        rest = remainder;
        (!part.is_empty()).then_some(part)
    })
}

/// Upper bound to the memory of the host for the responses, in bytes.
pub(crate) const fn fixed_memory(responses: &[Jones]) -> usize {
    super::COPIES * size_of_val(responses)
}

/// Upper bound to the memory of the host for each visibility during the transforms, in bytes, apart from
/// [`Subgrids`].
pub(crate) const fn per_visibility<T: Real>(correlations: usize) -> usize {
    // Its position and values.
    super::COPIES * (4 + 2 * correlations) * size_of::<T>()
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    reason = "plans reject grids whose size does not fit into i32"
)]
const fn to_i32(x: usize) -> i32 {
    x as i32
}
