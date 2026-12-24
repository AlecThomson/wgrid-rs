//! The gridder for CPUs.

use std::ops::Range;

use fearless_simd::prelude::*;
use fearless_simd::{Level, dispatch};
use num_complex::Complex;
use rayon::prelude::*;
use rustfft::FftDirection;

use crate::Real;
use crate::baselines::Coordinates;
use crate::image::n_minus_one;
use crate::index::{Index, Span, TILE, split_cell};
use crate::kernel::{Correction, Parameters, Polynomials};
use crate::layout::{Axis, Layout, RowFrame};
use crate::shared::Chunks;

mod kernels;
#[cfg(feature = "subgrid-prototype")]
pub mod subgrid;
mod tile;
mod transform;

use tile::{Column, Entries, Sample, Scratch};
use transform::Transform;

/// Appends the visibilities with the given indices.
pub(crate) type Source<'s, T> = dyn Fn(Range<usize>, &mut Vec<Complex<T>>) + Sync + 's;

/// Number of visibilities after which a block continues in another tile buffer.
///
/// This spreads crowded tiles over the threads. It also bounds the rounding error in single
/// precision, which grows with the number of values added to the same cell.
const MAX_BLOCK: usize = 4096;

/// Number of consecutive visibilities that share a lock when they are written.
const OUTPUT_CHUNK: usize = 1024;

/// Grids and degrids on the CPU, using the current `rayon` thread pool.
#[derive(Debug)]
pub(crate) struct Engine<'p, T> {
    baselines: &'p Coordinates<'p>,
    layout: &'p Layout,
    index: &'p Index,
    weights: Option<&'p [T]>,
    kernel: &'p Parameters,
    polynomials: Polynomials<T>,
    /// Number of planes that each visibility contributes to.
    depth: usize,
    level: Level,
}

impl<'p, T: Real> Engine<'p, T> {
    pub(crate) fn new(
        baselines: &'p Coordinates<'p>,
        layout: &'p Layout,
        index: &'p Index,
        weights: Option<&'p [T]>,
        kernel: &'p Parameters,
    ) -> Self {
        Self {
            baselines,
            layout,
            index,
            weights,
            kernel,
            polynomials: Polynomials::new(kernel, layout.w_planes.is_some()),
            depth: layout.depth(),
            level: Level::new(),
        }
    }

    /// Adds the image of the visibilities from `source` to `image`, which must be zero.
    pub(crate) fn grid(&self, source: &Source<'_, T>, image: &mut [T]) {
        let Layout { rows, columns, .. } = self.layout;
        let transform = Transform::new(self.level, self.layout, FftDirection::Inverse);
        let mut grid = vec![Complex::ZERO; rows.cells * columns.cells];
        let mut active = Vec::new();
        self.with_internal_order(image, |image| {
            for plane in 0..self.layout.plane_count() {
                self.activate(&mut active, plane);
                let bands = Chunks::new(&mut grid, TILE * columns.cells);
                active.par_iter_mut().for_each_init(
                    || Scratch::new(self.layout.support),
                    |scratch, column| column.grid(self, source, plane, scratch, &bands),
                );
                drop(bands);
                let occupied = self.occupied_rows(&active);
                transform.add_to_image(plane, &mut grid, &occupied, image);
                grid.par_chunks_exact_mut(columns.cells)
                    .zip(&occupied)
                    .filter(|(_, occupied)| **occupied)
                    .for_each(|(row, _)| row.fill(Complex::ZERO));
            }
            self.correct(image);
        });
    }

    /// Predicts the selected visibilities. Leaves the others unchanged.
    pub(crate) fn degrid(&self, image: &[T], visibilities: &mut [Complex<T>]) {
        let Layout { rows, columns, .. } = self.layout;
        let transform = Transform::new(self.level, self.layout, FftDirection::Forward);
        let mut image = if self.layout.is_transposed() {
            transposed(image, columns.pixels)
        } else {
            image.to_vec()
        };
        self.correct(&mut image);
        let mut grid = vec![Complex::ZERO; rows.cells * columns.cells];
        let mut active = Vec::new();
        let sink = Chunks::new(visibilities, OUTPUT_CHUNK);
        for plane in 0..self.layout.plane_count() {
            self.activate(&mut active, plane);
            let occupied = self.occupied_rows(&active);
            transform.fill_from_image(plane, &image, &mut grid, &occupied);
            active.par_iter_mut().for_each_init(
                || Scratch::new(self.layout.support),
                |scratch, column| column.degrid(self, &sink, plane, scratch, &grid),
            );
        }
    }

    /// Calls `f` with an image in the order used by the transforms.
    fn with_internal_order(&self, image: &mut [T], f: impl FnOnce(&mut [T])) {
        if self.layout.is_transposed() {
            let mut internal = vec![T::ZERO; image.len()];
            f(&mut internal);
            image.copy_from_slice(&transposed(&internal, self.layout.rows.pixels));
        } else {
            f(image);
        }
    }

    /// Drops columns that have no visibilities left and adds those that start on `plane`.
    ///
    /// The result is sorted, so that neighbouring columns run on the same thread.
    fn activate(&self, active: &mut Vec<Column<'p, T>>, plane: usize) {
        active.retain(|column| !column.is_empty());
        for block in self.index.blocks(plane) {
            let mut rest = block;
            for lane in 0.. {
                let mut sum = 0;
                let end = rest
                    .iter()
                    .position(|(_, span)| {
                        sum += span.count as usize;
                        sum > MAX_BLOCK
                    })
                    .map_or(rest.len(), |end| end.max(1));
                let (part, remainder) = rest.split_at(end);
                active.push(Column::new(block[0].0.tile, lane, part));
                rest = remainder;
                if rest.is_empty() {
                    break;
                }
            }
        }
        active.sort_by_key(Column::key);
        active.dedup_by(|next, previous| {
            let same = next.key() == previous.key();
            if same {
                previous.absorb(next);
            }
            same
        });
    }

    /// Marks the grid rows that hold visibilities.
    fn occupied_rows(&self, active: &[Column<'p, T>]) -> Vec<bool> {
        let mut occupied = vec![false; self.layout.rows.cells];
        let mut previous = None;
        for column in active {
            let row = column.key().0[0];
            if previous.replace(row) != Some(row) {
                for row in column.rows(self.layout.support, occupied.len()) {
                    occupied[row] = true;
                }
            }
        }
        occupied
    }

    /// Appends samples for the visibilities of `span`, which are zero without a source.
    ///
    /// All arithmetic in double precision that depends on the visibility happens here.
    fn prepare(
        &self,
        span: Span,
        source: Option<&Source<'_, T>>,
        values: &mut Vec<Complex<T>>,
        samples: &mut Vec<Sample<T>>,
    ) {
        let row = span.row as usize;
        let offset = self.baselines.visibility_range(row).start;
        let channels = span.channels();
        let indices = offset + channels.start..offset + channels.end;
        let frequencies = &self.baselines.band(self.baselines.band_of_row(row))[channels];
        let frame = self.layout.frame(self.baselines.uvw(row));
        values.clear();
        if let Some(source) = source {
            source(indices.clone(), values);
            debug_assert_eq!(values.len(), frequencies.len());
            self.shift_phases(&frame, frequencies, values);
            if let Some(weights) = self.weights {
                for (value, &weight) in values.iter_mut().zip(&weights[indices]) {
                    *value *= weight;
                }
            }
        } else {
            values.resize(frequencies.len(), Complex::ZERO);
        }
        dispatch!(self.level, _ => {
            samples.extend(values.iter().zip(frequencies).map(|(&value, &frequency)| {
                let placement = self.layout.place(&frame, frequency);
                Sample {
                    value,
                    local: placement.local.map(T::from_f64_lossy),
                    cell: [split_cell(placement.first[0]).1, split_cell(placement.first[1]).1],
                }
            }));
        });
    }

    /// Moves visibilities to the gridded half of the uvw-space and to the image centre.
    fn shift_phases(&self, frame: &RowFrame, frequencies: &[f64], values: &mut [Complex<T>]) {
        for value in values.iter_mut() {
            *value = conjugate_if(*value, frame.conjugate);
        }
        if self.layout.has_phase() {
            for (value, &frequency) in values.iter_mut().zip(frequencies) {
                *value *= T::phasor(Layout::phase(frame, frequency));
            }
        }
    }

    /// Stores the visibilities of `entries`, whose samples have been interpolated.
    fn finish(&self, entries: Entries<'_>, samples: &[Sample<T>], sink: &Chunks<'_, Complex<T>>) {
        let mut samples = samples.iter();
        for (_, span) in entries {
            let row = span.row as usize;
            let offset = self.baselines.visibility_range(row).start;
            let frequencies = self.baselines.band(self.baselines.band_of_row(row));
            let frame = self.layout.frame(self.baselines.uvw(row));
            let mut channels = span.channels();
            while !channels.is_empty() {
                let chunk = (offset + channels.start) / sink.size();
                let start = chunk * sink.size();
                let end = channels.end.min(start + sink.size() - offset);
                let mut output = sink.lock(chunk);
                let values = &mut output[offset + channels.start - start..offset + end - start];
                for ((output, channel), sample) in
                    values.iter_mut().zip(channels.start..).zip(&mut samples)
                {
                    let mut value = sample.value;
                    if self.layout.has_phase() {
                        value *= T::phasor(-Layout::phase(&frame, frequencies[channel]));
                    }
                    if let Some(weights) = self.weights {
                        value *= weights[offset + channel];
                    }
                    *output = conjugate_if(value, frame.conjugate);
                }
                drop(output);
                channels.start = end;
            }
        }
    }

    /// Undoes the effect of the gridding kernel on an image, and divides by `n` if requested.
    fn correct(&self, image: &mut [T]) {
        let Layout { rows, columns, .. } = self.layout;
        let correction = Correction::new(self.kernel);
        let along = |axis: &Axis| {
            let offsets: Vec<f64> = (0..axis.pixels).map(|pixel| axis.offset(pixel)).collect();
            let mut factors = vec![0.0; axis.pixels];
            correction.evaluate(&offsets, &mut factors);
            factors
        };
        let (along_rows, along_columns) = (along(rows), along(columns));
        image
            .par_chunks_exact_mut(rows.pixels)
            .enumerate()
            .for_each_init(
                || (vec![0.0; rows.pixels], vec![1.0; rows.pixels]),
                |(offsets, factors), (pixel, image)| {
                    let column = columns.direction(pixel);
                    dispatch!(self.level, _ => {
                        if let Some(planes) = self.layout.w_planes {
                            for (pixel, offset) in offsets.iter_mut().enumerate() {
                                let row = rows.direction(pixel);
                                *offset = self.layout.screen(row, column, planes.shift) * planes.step;
                            }
                            correction.evaluate(offsets, factors);
                        }
                        if self.layout.divide_by_n {
                            for (pixel, factor) in factors.iter_mut().enumerate() {
                                let n = n_minus_one([rows.direction(pixel), column]) + 1.0;
                                *factor = if n > 0.0 { *factor / n } else { 0.0 };
                            }
                        }
                        for ((value, factor), along) in image.iter_mut().zip(factors).zip(&along_rows) {
                            *value *= T::from_f64_lossy(*factor * along * along_columns[pixel]);
                        }
                    });
                },
            );
    }
}

/// Number of values of type `T` that the CPU processes at once.
pub(crate) fn lanes<T: Real>() -> usize {
    #[inline(always)]
    const fn lanes<S: Simd, T: Real>(_: S) -> usize {
        <T::Vector<S> as SimdBase<S>>::LEN
    }
    dispatch!(Level::new(), simd => lanes::<_, T>(simd))
}

#[inline(always)]
fn conjugate_if<T: Real>(value: Complex<T>, conjugate: bool) -> Complex<T> {
    if conjugate { value.conj() } else { value }
}

/// Transposes an image whose rows have `width` pixels.
fn transposed<T: Real>(image: &[T], width: usize) -> Vec<T> {
    let height = image.len() / width;
    let mut result = vec![T::ZERO; image.len()];
    result
        .par_chunks_exact_mut(height)
        .enumerate()
        .for_each(|(column, result)| {
            for (value, row) in result.iter_mut().zip(image.chunks_exact(width)) {
                *value = row[column];
            }
        });
    result
}
