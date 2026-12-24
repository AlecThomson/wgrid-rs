//! The gridder for GPUs.
//!
//! The host works out where the visibilities fall, in double precision, which not all GPUs have. It
//! copies them to the GPU one w-plane at a time, while the GPU works on earlier planes.

use std::collections::VecDeque;

use fearless_simd::{Level, dispatch};
use num_complex::Complex;
use rayon::prelude::*;
use wgridrs_gpu::{
    Batch, Chunk, Device, Direction, MAX_CHUNK, Real as _, Samples, Screen, Shape, Stack, Window,
};

use crate::Real;
use crate::correct::correct;
use crate::index::{Entries, Index, TILE, count, split, split_cell, tile_origin};
use crate::kernel::{Parameters, Polynomials};
use crate::layout::{Axis, Layout, WPlanes};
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
        let mut stack = self.stack(Direction::ToImage, None);
        let mut screen = 0;
        let mut active: VecDeque<Active<'p>> = VecDeque::new();
        let depth = self.layout.depth();
        for plane in 0..self.layout.plane_count() {
            let mut is_empty = active.is_empty();
            for Active { first, batch, .. } in &active {
                stack.grid::<T::Number>(batch, plane - first);
            }
            for entries in split(self.index.plane(plane), BATCH) {
                is_empty = false;
                let batch = self.load(&stack, entries, Some(source));
                stack.grid::<T::Number>(&batch, 0);
                if depth > 1 {
                    active.push_back(Active {
                        first: plane,
                        entries,
                        batch,
                    });
                }
            }
            if !is_empty {
                self.transform(&mut stack, plane, &mut screen);
            }
            active.retain(|active| active.first + depth > plane + 1);
        }
        image.copy_from_slice(bytemuck::cast_slice(&stack.image::<T::Number>()));
        correct(&self.layout.swapped(), self.kernel, image);
    }

    /// Predicts the selected visibilities. Leaves the others unchanged.
    pub(crate) fn degrid<V: Real>(&self, image: &[T], visibilities: &mut [Complex<V>]) {
        let mut image = image.to_vec();
        correct(&self.layout.swapped(), self.kernel, &mut image);
        let mut stack = self.stack(Direction::ToGrid, Some(&image));
        drop(image);
        let mut screen = 0;
        let mut active: VecDeque<Active<'p>> = VecDeque::new();
        let sink = Chunks::new(visibilities, OUTPUT_CHUNK);
        let depth = self.layout.depth();
        for plane in 0..self.layout.plane_count() {
            let new = self.index.plane(plane);
            if active.is_empty() && new.is_empty() {
                continue;
            }
            self.transform(&mut stack, plane, &mut screen);
            for Active { first, batch, .. } in &active {
                stack.degrid::<T::Number>(batch, plane - first);
            }
            for entries in split(new, BATCH) {
                let batch = self.load(&stack, entries, None);
                stack.degrid::<T::Number>(&batch, 0);
                active.push_back(Active {
                    first: plane,
                    entries,
                    batch,
                });
            }
            while let Some(done) = active.pop_front_if(|active| active.first + depth == plane + 1) {
                self.store(
                    done.entries,
                    bytemuck::cast_slice(&stack.values::<T::Number>(done.batch)),
                    &sink,
                );
            }
        }
    }

    fn stack(&self, direction: Direction, image: Option<&[T]>) -> Stack {
        let Layout { rows, columns, .. } = self.layout;
        let window = |axis: &Axis| Window {
            first: axis.transform_index(0),
            count: axis.pixels,
        };
        let screen = self.layout.w_planes.map(|planes| Screen {
            start: self.screen_start(&planes, 0),
            step: self.map_pixels(|row, column| {
                T::Number::turns(-planes.step * self.layout.screen(row, column, planes.shift))
            }),
        });
        let shape = Shape {
            cells: [rows.cells, columns.cells],
            occupied: self.occupied_rows(),
            image: [window(rows), window(columns)],
            screened: screen.is_some(),
        };
        let polynomials = Polynomials::<T>::new(self.kernel, screen.is_some());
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
        Stack::new::<T::Number>(
            self.device,
            &shape,
            direction,
            &polynomials,
            screen.as_ref(),
            image.map(bytemuck::cast_slice),
        )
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

    /// Phase of the w-screen on a plane.
    fn screen_start(
        &self,
        planes: &WPlanes,
        plane: usize,
    ) -> Vec<<T::Number as wgridrs_gpu::Real>::Turns> {
        let w = -planes.position(plane);
        self.map_pixels(|row, column| {
            T::Number::turns(w * self.layout.screen(row, column, planes.shift) + 0.5)
        })
    }

    /// Transforms a plane. `screen` is the plane that the w-screen starts on.
    fn transform(&self, stack: &mut Stack, plane: usize, screen: &mut usize) {
        let start = plane - plane % SCREEN_PERIOD;
        if let Some(planes) = &self.layout.w_planes
            && start != *screen
        {
            stack.set_screen_start::<T::Number>(&self.screen_start(planes, start));
            *screen = start;
        }
        stack.transform::<T::Number>(plane - start);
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
        let total = count(entries);
        let mut positions = vec![[T::ZERO; 4]; total];
        let mut values = vec![Complex::ZERO; if source.is_some() { total } else { 0 }];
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
        let (mut rest_positions, mut rest_values) = (&mut positions[..], &mut values[..]);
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
        stack.upload::<T::Number>(&Samples {
            positions: bytemuck::cast_slice(&positions),
            values: source.is_some().then(|| bytemuck::cast_slice(&values)),
            chunks: &chunks,
        })
    }

    fn prepare(
        &self,
        entries: Entries<'_>,
        source: Option<&Source<'_, T>>,
        positions: &mut [[T; 4]],
        values: &mut [Complex<T>],
    ) {
        let level = Level::new();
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
        values: &[Complex<T>],
        sink: &Chunks<'_, Complex<V>>,
    ) {
        let mut rest = values;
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
    }
}

/// Upper bound to the number of copies of the data on its way to or from the GPU, from
/// measurements.
const COPIES: usize = 4;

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
