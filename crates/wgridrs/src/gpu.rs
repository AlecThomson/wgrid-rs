//! The gridder for GPUs.
//!
//! The host works out where the visibilities fall, in double precision, which not all GPUs have. It
//! copies them to the GPU one w-plane at a time, while the GPU works on earlier planes.

use std::collections::VecDeque;

use fearless_simd::{Level, dispatch};
use num_complex::Complex;
use rayon::prelude::*;
use wgridrs_gpu::{
    Batch, Chunk, Device, Direction, Download, MAX_CHUNK, Real as _, Samples, Screen, Shape, Sky,
    SkyBuffers, Stack, Window,
};

use crate::Real;
use crate::correct::{along, correct};
use crate::index::{Entries, Index, TILE, count, split, split_cell, tile_origin};
use crate::kernel::{Correction, Parameters, Polynomials};
use crate::layout::{Axis, Layout};
use crate::shared::Chunks;
use crate::visibilities::{OUTPUT_CHUNK, Source, Visibilities};

const _: () = assert!(TILE == wgridrs_gpu::TILE, "both crates use the same tiles");

/// Smallest number of cells along an axis, which leaves room for a tile and the kernel.
pub(crate) const MIN_CELLS: usize = 64;

/// Number of visibilities that are copied together.
const BATCH: usize = 1 << 22;

/// Number of visibilities that a thread prepares at a time.
const JOB: usize = 1 << 12;

/// Number of planes after which the phase of the w-screen is computed anew.
///
/// In single precision, it is off by up to 2⁻³³ turns per plane.
const SCREEN_PERIOD: usize = 1 << 10;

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

/// Number of pixels that a thread copies at a time.
const COPY: usize = 1 << 16;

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
    pub(crate) fn grid(&self, source: &Source<'_, T>, image: &mut [T]) {
        let t0 = std::time::Instant::now(); let sky = self.sky(); eprintln!("T sky {:.1?}", t0.elapsed()); let t0 = std::time::Instant::now();
        let mut stack = self.stack(Direction::ToImage, None);
        let mut start = 0;
        self.set_screen(&mut stack, sky.as_ref(), start);
        eprintln!("T stack+screen {:.1?}", t0.elapsed()); let t0 = std::time::Instant::now(); let (mut loads, mut launches) = (std::time::Duration::ZERO, std::time::Duration::ZERO);
        let mut active: VecDeque<Active<'p>> = VecDeque::new();
        let depth = self.layout.depth();
        for plane in 0..self.layout.plane_count() {
            let mut is_empty = active.is_empty();
            for Active { first, batch, .. } in &active {
                let t1 = std::time::Instant::now(); stack.grid::<T::Number>(batch, plane - first); launches += t1.elapsed();
            }
            for entries in split(self.index.plane(plane), BATCH) {
                is_empty = false;
                let t1 = std::time::Instant::now(); let batch = self.load(&stack, entries, Some(source)); loads += t1.elapsed();
                let t1 = std::time::Instant::now(); stack.grid::<T::Number>(&batch, 0); launches += t1.elapsed();
                if depth > 1 {
                    active.push_back(Active {
                        first: plane,
                        entries,
                        batch,
                    });
                }
            }
            if !is_empty {
                let t1 = std::time::Instant::now(); self.transform(&mut stack, sky.as_ref(), &mut start, plane); launches += t1.elapsed();
            }
            active.retain(|active| active.first + depth > plane + 1);
        }
        eprintln!("T loop {:.1?} loads {:.1?} launches {:.1?}", t0.elapsed(), loads, launches); let t0 = std::time::Instant::now();
        if let Some(sky) = &sky {
            stack.correct::<T::Number>(sky);
        }
        stack.image::<T::Number>().read(|pixels| { eprintln!("T wait {:.1?}", t0.elapsed()); let t0 = std::time::Instant::now();
            (image.par_chunks_mut(COPY))
                .zip(bytemuck::cast_slice(pixels).par_chunks(COPY))
                .for_each(|(image, pixels)| image.copy_from_slice(pixels)); eprintln!("T copy {:.1?}", t0.elapsed());
        });
        if sky.is_none() {
            correct(&self.layout.swapped(), self.kernel, image);
        }
    }

    /// Predicts the selected visibilities. Leaves the others unchanged.
    pub(crate) fn degrid<V: Real>(&self, image: &[T], visibilities: &mut [Complex<V>]) {
        let t0 = std::time::Instant::now(); let sky = self.sky(); eprintln!("T sky {:.1?}", t0.elapsed()); let t0 = std::time::Instant::now();
        let mut image: Vec<T> = image.par_iter().copied().collect();
        if sky.is_none() {
            correct(&self.layout.swapped(), self.kernel, &mut image);
        }
        let mut stack = self.stack(Direction::ToGrid, Some(bytemuck::cast_vec(image)));
        if let Some(sky) = &sky {
            stack.correct::<T::Number>(sky);
        }
        let mut start = 0;
        self.set_screen(&mut stack, sky.as_ref(), start);
        eprintln!("T stack+screen {:.1?}", t0.elapsed()); let t0 = std::time::Instant::now(); let (mut loads, mut launches) = (std::time::Duration::ZERO, std::time::Duration::ZERO);
        let mut active: VecDeque<Active<'p>> = VecDeque::new();
        let mut finished = VecDeque::new();
        let sink = Chunks::new(visibilities, OUTPUT_CHUNK);
        let depth = self.layout.depth();
        for plane in 0..self.layout.plane_count() {
            let new = self.index.plane(plane);
            if active.is_empty() && new.is_empty() {
                continue;
            }
            let t1 = std::time::Instant::now(); self.transform(&mut stack, sky.as_ref(), &mut start, plane); launches += t1.elapsed();
            for Active { first, batch, .. } in &active {
                let t1 = std::time::Instant::now(); stack.degrid::<T::Number>(batch, plane - first); launches += t1.elapsed();
            }
            for entries in split(new, BATCH) {
                let t1 = std::time::Instant::now(); let batch = self.load(&stack, entries, None); loads += t1.elapsed();
                let t1 = std::time::Instant::now(); stack.degrid::<T::Number>(&batch, 0); launches += t1.elapsed();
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
                    self.store(entries, values, &sink);
                }
            }
        }
        eprintln!("T loop {:.1?} loads {:.1?} launches {:.1?}", t0.elapsed(), loads, launches); let t0 = std::time::Instant::now();
        for (entries, values) in finished {
            self.store(entries, values, &sink);
        }
        eprintln!("T rest {:.1?}", t0.elapsed());
    }

    fn stack(&self, direction: Direction, image: Option<Vec<T::Number>>) -> Stack {
        let Layout { rows, columns, .. } = self.layout;
        let screened = self.layout.w_planes.is_some();
        let window = |axis: &Axis| Window {
            first: axis.transform_index(0),
            count: axis.pixels,
        };
        let shape = Shape {
            cells: [rows.cells, columns.cells],
            occupied: self.occupied_rows(),
            image: [window(rows), window(columns)],
            screened,
        };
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
        Stack::new::<T::Number>(self.device, &shape, direction, &polynomials, image)
    }

    /// Computes a value for each pixel from its direction cosines.
    fn map_pixels<R: Send>(&self, f: impl Fn(f64, f64) -> R + Sync) -> Vec<R> {
        let Layout { rows, columns, .. } = self.layout;
        let f = &f;
        (0..rows.pixels)
            .into_par_iter()
            .flat_map_iter(|row| {
                let row = rows.direction(row);
                (0..columns.pixels).map(move |column| f(row, columns.direction(column)))
            })
            .collect()
    }

    /// Describes the image to the GPU, unless it lacks double precision.
    fn sky(&self) -> Option<SkyBuffers> {
        let Layout { rows, columns, .. } = self.layout;
        let axes = [rows, columns];
        let correction = Correction::new(self.kernel);
        let directions = axes.map(|axis| {
            let pixels = 0..axis.pixels;
            pixels
                .map(|pixel| axis.direction(pixel))
                .collect::<Vec<_>>()
        });
        let factors = axes.map(|axis| along(&correction, axis));
        let planes = self.layout.w_planes;
        SkyBuffers::new(
            self.device,
            &Sky {
                directions: directions.each_ref().map(Vec::as_slice),
                factors: factors.each_ref().map(Vec::as_slice),
                tilt: axes.map(|axis| axis.tilt),
                shift: planes.map_or(0.0, |planes| planes.shift),
                divide_by_n: self.layout.divide_by_n,
                cosines: &planes.map_or_else(Vec::new, |planes| correction.cosines(planes.step)),
            },
        )
    }

    /// Makes the w-screen start on a plane.
    fn set_screen(&self, stack: &mut Stack, sky: Option<&SkyBuffers>, plane: usize) {
        let Some(planes) = &self.layout.w_planes else {
            return;
        };
        let phase = [-planes.position(plane), -planes.step];
        if let Some(sky) = sky {
            stack.compute_screen::<T::Number>(sky, phase);
        } else {
            let turns = |phase: f64, offset| {
                self.map_pixels(|row, column| {
                    let screen = self.layout.screen(row, column, planes.shift);
                    T::Number::turns(phase * screen + offset)
                })
            };
            stack.set_screen::<T::Number>(Screen {
                start: turns(phase[0], 0.5),
                step: turns(phase[1], 0.0),
            });
        }
    }

    /// Transforms a plane. `start` is the one that the w-screen starts on.
    fn transform(
        &self,
        stack: &mut Stack,
        sky: Option<&SkyBuffers>,
        start: &mut usize,
        plane: usize,
    ) {
        if plane >= *start + SCREEN_PERIOD {
            *start = plane;
            self.set_screen(stack, sky, plane);
        }
        stack.transform::<T::Number>(plane - *start);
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

    /// Copies visibilities to the device. Without a source, they are zero.
    fn load(&self, stack: &Stack, entries: Entries<'_>, source: Option<&Source<'_, T>>) -> Batch {
        let t0 = std::time::Instant::now();
        let total = count(entries);
        let mut positions = self.device.staging::<[T::Number; 4]>(total);
        let mut values = source.map(|_| self.device.staging::<Complex<T::Number>>(total));
        let t1 = std::time::Instant::now();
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
        let t2 = std::time::Instant::now();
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
        jobs.into_par_iter()
            .for_each(|(entries, positions, values)| {
                self.prepare(entries, source, positions, values);
            });
        let t3 = std::time::Instant::now();
        let b = stack.upload::<T::Number>(Samples {
            positions,
            values,
            chunks,
        });
        eprintln!("T load n={total} alloc {:.1?} chunks {:.1?} fill {:.1?} upload {:.1?}", t1-t0, t2-t1, t3-t2, t3.elapsed());
        b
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
                self.visibilities
                    .read(*span, source, &mut values[start..end]);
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
    ) {
        let t0 = std::time::Instant::now();
        values.read(|values| {
            let t1 = std::time::Instant::now();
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
                    self.visibilities.write(*span, part.iter().copied(), sink);
                    values = remainder;
                }
            });
            eprintln!("T storewait {:.1?}\nT storewrite {:.1?}", t1 - t0, t1.elapsed());
        });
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
