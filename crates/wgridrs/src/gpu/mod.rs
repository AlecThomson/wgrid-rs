//! The gridder for GPUs.
//!
//! The host works out where the visibilities fall, in double precision, which not all GPUs have. It
//! copies them to the GPU one w-plane at a time, while the GPU works on earlier planes.

mod canvas;
pub(crate) mod subgrids;

use std::collections::VecDeque;

use fearless_simd::{Level, dispatch};
use num_complex::Complex;
use rayon::prelude::*;
use wgridrs_gpu::{
    Batch, Chunk, Convolution, Device, Download, MAX_CHUNK, Real as _, Samples, Window,
};

use self::canvas::Canvas;
use crate::correct::Attenuation;
use crate::index::{Entries, Index, TILE, count, split, split_cell, tile_origin};
use crate::kernel::{Parameters, Polynomials};
use crate::layout::Layout;
use crate::shared::Chunks;
use crate::visibilities::{OUTPUT_CHUNK, Source, Visibilities};
use crate::{Error, Real};

const _: () = assert!(TILE == wgridrs_gpu::TILE, "both crates use the same tiles");

/// Smallest number of cells along an axis, which leaves room for a tile and the kernel.
pub(crate) const MIN_CELLS: usize = 64;

/// Number of visibilities that are copied together.
const BATCH: usize = 1 << 22;

/// Number of visibilities that a thread prepares at a time.
const JOB: usize = 1 << 12;

/// Grids and degrids on a GPU.
#[derive(Debug)]
pub(crate) struct Engine<'p, T> {
    device: &'p Device,
    visibilities: Visibilities<'p, T>,
    layout: &'p Layout,
    index: &'p Index,
    kernel: &'p Parameters,
}

/// Number of batches that may be on their way back while the GPU goes on.
const PENDING: usize = 2;

/// Visibilities whose kernels start on the plane `first`.
#[derive(Debug)]
struct Active<'p> {
    first: usize,
    entries: Entries<'p>,
    batch: Batch,
}

impl<'p, T: Real> Engine<'p, T> {
    pub(crate) const fn new(
        device: &'p Device,
        visibilities: Visibilities<'p, T>,
        index: &'p Index,
        kernel: &'p Parameters,
    ) -> Self {
        Self {
            device,
            visibilities,
            layout: visibilities.layout,
            index,
            kernel,
        }
    }

    /// Overwrites `image` with that of the visibilities from `source`.
    pub(crate) fn grid(&self, source: &Source<'_, T>, image: &mut [T]) -> Result<(), Error> {
        let convolution = self.convolution();
        let mut canvas = Canvas::to_image::<T>(
            self.device,
            self.layout,
            Attenuation::Kernel(self.kernel),
            self.occupied_rows(),
        );
        let mut active: VecDeque<Active<'p>> = VecDeque::new();
        let depth = self.layout.depth();
        for plane in 0..self.layout.plane_count() {
            // Planes on which all visibilities are zero do not have to be transformed.
            let mut is_empty = active.is_empty();
            for Active { first, batch, .. } in &active {
                convolution.grid::<T::Number>(canvas.stack(), batch, plane - first);
            }
            for entries in split(self.index.plane(plane), BATCH) {
                let (samples, is_zero) = self.samples(entries, Some(source));
                if is_zero {
                    continue;
                }
                is_empty = false;
                let batch = canvas.stack().upload::<T::Number>(samples);
                convolution.grid::<T::Number>(canvas.stack(), &batch, 0);
                if depth > 1 {
                    active.push_back(Active {
                        first: plane,
                        entries,
                        batch,
                    });
                }
            }
            if !is_empty {
                canvas.transform::<T>(plane);
            }
            active.retain(|active| active.first + depth > plane + 1);
        }
        canvas.finish(image)
    }

    /// Predicts the selected visibilities. Leaves the others unchanged.
    pub(crate) fn degrid<V: Real>(
        &self,
        image: &[T],
        visibilities: &mut [Complex<V>],
    ) -> Result<(), Error> {
        let convolution = self.convolution();
        let mut canvas = Canvas::to_grid(
            self.device,
            self.layout,
            Attenuation::Kernel(self.kernel),
            self.occupied_rows(),
            image,
        );
        let mut active: VecDeque<Active<'p>> = VecDeque::new();
        let mut finished = VecDeque::new();
        let sink = Chunks::new(visibilities, OUTPUT_CHUNK);
        let depth = self.layout.depth();
        for plane in 0..self.layout.plane_count() {
            let new = self.index.plane(plane);
            if active.is_empty() && new.is_empty() {
                continue;
            }
            canvas.transform::<T>(plane);
            for Active { first, batch, .. } in &active {
                convolution.degrid::<T::Number>(canvas.stack(), batch, plane - first);
            }
            for entries in split(new, BATCH) {
                let (samples, _) = self.samples(entries, None);
                let batch = canvas.stack().upload::<T::Number>(samples);
                convolution.degrid::<T::Number>(canvas.stack(), &batch, 0);
                active.push_back(Active {
                    first: plane,
                    entries,
                    batch,
                });
            }
            while let Some(done) = active.pop_front_if(|active| active.first + depth == plane + 1) {
                let values = done.batch.values::<T::Number>(self.device);
                finished.push_back((done.entries, values));
            }
            while finished.len() > PENDING {
                if let Some((entries, values)) = finished.pop_front() {
                    self.store(entries, values, &sink)?;
                }
            }
        }
        for (entries, values) in finished {
            self.store(entries, values, &sink)?;
        }
        Ok(())
    }

    fn convolution(&self) -> Convolution {
        let screened = self.layout.w_planes.is_some();
        let polynomials = Polynomials::<T>::new(self.kernel, screened);
        let terms = Polynomials::<T>::terms(self.kernel.support);
        let polynomials: Vec<Vec<T::Number>> = (0..self.kernel.support)
            .map(|cell| {
                let orders = &polynomials.orders[..terms];
                orders
                    .iter()
                    .map(|order| T::Number::narrow(order[cell].to_f64_exact()))
                    .collect()
            })
            .collect();
        Convolution::new(self.device, &polynomials, screened)
    }

    /// The grid rows from the first to the last that hold visibilities.
    fn occupied_rows(&self) -> Window {
        let cells = self.layout.rows.cells;
        let [low, high] = self.index.tile_rows();
        let tiles = usize::try_from(high - low).unwrap_or(0) + 1;
        Window {
            first: tile_origin(low, cells),
            count: (tiles * TILE + self.layout.support - 1).min(cells),
        }
    }

    /// Prepares visibilities for the device. Without a source, they are zero.
    ///
    /// Also returns whether all of them are zero.
    fn samples(
        &self,
        entries: Entries<'_>,
        source: Option<&Source<'_, T>>,
    ) -> (Samples<T::Number>, bool) {
        let total = count(entries);
        let mut positions = self.device.staging::<[T::Number; 4]>(total);
        let mut values = source.map(|_| self.device.staging::<Complex<T::Number>>(total));
        let mut chunks = Vec::new();
        let mut start = 0;
        for block in entries.chunk_by(|a, b| a.0.tile == b.0.tile) {
            let end = start + count(block);
            let tile = block[0].0.tile;
            let origin = [
                to_u32(tile_origin(tile[0], self.layout.rows.cells)),
                to_u32(tile_origin(tile[1], self.layout.columns.cells)),
            ];
            chunks.extend((start..end).step_by(MAX_CHUNK).map(|start| Chunk {
                start: to_u32(start),
                origin,
            }));
            start = end;
        }
        let mut jobs = Vec::new();
        let mut rest_positions = bytemuck::cast_slice_mut(positions.as_mut_slice());
        let mut rest_values = values.as_mut().map_or_else(Default::default, |values| {
            bytemuck::cast_slice_mut(values.as_mut_slice())
        });
        for part in split(entries, JOB) {
            let count = count(part);
            jobs.push((
                part,
                rest_positions.split_off_mut(..count).unwrap_or_default(),
                rest_values.split_off_mut(..count).unwrap_or_default(),
            ));
        }
        let is_zero = jobs
            .into_par_iter()
            .map(|(entries, positions, values)| {
                self.prepare(entries, source, positions, values);
                values.iter().all(|&value| value == Complex::ZERO)
            })
            .reduce(|| true, |a, b| a && b);
        let samples = Samples {
            positions,
            values,
            chunks,
        };
        (samples, is_zero)
    }

    fn prepare(
        &self,
        entries: Entries<'_>,
        source: Option<&Source<'_, T>>,
        positions: &mut [[T; 4]],
        values: &mut [Complex<T>],
    ) {
        let level = Level::new();
        values.fill(Complex::ZERO);
        let mut start = 0;
        for (_, span) in entries {
            let end = start + span.count as usize;
            if let Some(source) = source {
                let values = values[start..end].as_chunks_mut::<1>().0;
                self.visibilities.read(*span, source, values);
            }
            let frame = self.visibilities.frame(*span);
            let frequencies = self.visibilities.frequencies(*span);
            dispatch!(level, _ => {
                for (position, &frequency) in positions[start..end].iter_mut().zip(frequencies) {
                    let placement = self.layout.place(&frame, frequency);
                    let [row, column] = [0, 1].map(|i| split_cell(placement.first[i]).1);
                    let [u, v, w] = placement.local.map(T::from_f64_lossy);
                    let cell = f64::from(row) * TILE as f64 + f64::from(column);
                    *position = [u, v, w, T::from_f64_lossy(cell)];
                }
            });
            start = end;
        }
    }

    /// Writes the values of visibilities that have been on all their planes.
    fn store<V: Real>(
        &self,
        entries: Entries<'_>,
        values: Download<'_, Complex<T::Number>>,
        sink: &Chunks<'_, Complex<V>>,
    ) -> Result<(), Error> {
        let result = values.read(|values| {
            let mut rest: &[Complex<T>] = bytemuck::cast_slice(values);
            let mut jobs = Vec::new();
            for part in split(entries, JOB) {
                let (values, remainder) = rest.split_at(count(part));
                jobs.push((part, values));
                rest = remainder;
            }
            jobs.into_par_iter().for_each(|(entries, mut values)| {
                for (_, span) in entries {
                    let (part, remainder) = values.split_at(span.count as usize);
                    let part = part.iter().map(|&value| [value]);
                    self.visibilities.write(*span, part, sink);
                    values = remainder;
                }
            });
        });
        Ok(result?)
    }
}

/// Upper bound to the number of copies of the data on its way to or from the GPU, from
/// measurements.
const COPIES: usize = 2;

/// Upper bound to the memory of the host, in bytes, apart from [`per_visibility`].
pub(crate) const fn fixed_memory<T: Real>(pixels: [usize; 2]) -> usize {
    /// What the libraries need to compile kernels.
    const LIBRARIES: usize = 32 << 20;
    // An image and the two parts of the screen.
    LIBRARIES + COPIES * 3 * pixels[0] * pixels[1] * size_of::<T>()
}

/// Upper bound to the memory of the host for each visibility during the transforms, in bytes.
pub(crate) const fn per_visibility<T: Real>() -> usize {
    // Its position and value.
    COPIES * 6 * size_of::<T>()
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "batches and grids are limited to fewer"
)]
const fn to_u32(x: usize) -> u32 {
    x as u32
}
