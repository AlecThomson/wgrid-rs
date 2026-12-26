//! Tiles that buffer a small part of the grid while samples are moved to or from it.

use std::collections::VecDeque;
use std::ops::Range;

use fearless_simd::Level;
use num_complex::Complex;

use super::{Engine, kernels};
use crate::Real;
use crate::index::{Entries, TILE, count, tile_origin};
use crate::kernel::MAX_SUPPORT;
use crate::layout::Layout;
use crate::shared::Chunks;
use crate::visibilities::Source;

/// Distance between tile rows in units of `T`.
///
/// Vectors that start in the last column of a tile may extend beyond the kernel, by up to the
/// width of the largest kernel. The result is a multiple of the cache line size.
pub(super) const STRIDE: usize = 2 * (TILE + MAX_SUPPORT);

/// Number of values that hold one plane of a tile.
pub(super) const fn slot_len(support: usize) -> usize {
    edge(support) * STRIDE
}

/// Number of cells along each side of a tile, including those that only the kernel reaches.
pub(super) const fn edge(support: usize) -> usize {
    TILE + support - 1
}

/// Samples are processed in batches that fit into the L1 cache.
const BATCH: usize = 512;

/// Largest ratio of the memory of a ring to that of the samples in the block that needs it.
const RING_LIMIT: usize = 4;

/// A visibility in the form used by the inner loops.
#[derive(Debug, Clone, Copy)]
pub(super) struct Sample<T> {
    pub(super) value: Complex<T>,
    /// Coordinates for the kernel's polynomials along rows, columns and w.
    pub(super) local: [T; 3],
    /// First row and column under the kernel, relative to the tile.
    pub(super) cell: [u16; 2],
}

/// A small block, whose samples are kept while the w-planes under its kernels are processed.
#[derive(Debug)]
struct Sparse<'p, T> {
    entries: Entries<'p>,
    samples: Vec<Sample<T>>,
}

/// The blocks of one tile that touch the current w-plane.
///
/// Large blocks are gridded onto all their planes at once, so that each kernel is evaluated
/// once. This needs memory for a stack of planes. To bound it by the size of the visibilities,
/// small blocks are gridded plane by plane instead.
#[derive(Debug)]
pub(super) struct Column<'p, T> {
    tile: [i32; 2],
    /// Distinguishes columns that share the work of a heavily loaded tile.
    lane: usize,
    /// Blocks that start on the current plane.
    new: Option<Entries<'p>>,
    dense: VecDeque<Entries<'p>>,
    sparse: Vec<Sparse<'p, T>>,
    /// The planes from the current one onwards, each in the slot of its index modulo the depth.
    ring: Vec<T>,
}

/// Upper bound to the memory that columns need for each visibility.
pub(super) const fn memory_per_visibility<T: Real>(depth: usize) -> usize {
    let factor = if depth > 1 { RING_LIMIT } else { 1 };
    factor * size_of::<Sample<T>>()
}

/// Upper bound to the memory of the columns themselves.
pub(super) const fn memory_per_grid<T: Real>(cells: [usize; 2], depth: usize) -> usize {
    let tiles = (cells[0] / TILE + 2) * (cells[1] / TILE + 2);
    // Vectors may have as much spare capacity as they have elements.
    tiles * 2 * (size_of::<Column<'_, T>>() + depth * size_of::<Sparse<'_, T>>())
}

/// Upper bound to the memory of [`Scratch`], apart from runs of many channels.
pub(super) const fn memory_per_thread<T: Real>(support: usize) -> usize {
    slot_len(support) * size_of::<T>()
        + 4 * BATCH * (size_of::<Sample<T>>() + size_of::<Complex<T>>())
}

/// Buffers that are reused between columns.
#[derive(Debug)]
pub(super) struct Scratch<T> {
    samples: Vec<Sample<T>>,
    values: Vec<Complex<T>>,
    slot: Vec<T>,
}

impl<T: Real> Scratch<T> {
    pub(super) fn new(support: usize) -> Self {
        Self {
            samples: Vec::new(),
            values: Vec::new(),
            slot: vec![T::ZERO; slot_len(support)],
        }
    }
}

impl<'p, T: Real> Column<'p, T> {
    pub(super) const fn new(tile: [i32; 2], lane: usize, entries: Entries<'p>) -> Self {
        Self {
            tile,
            lane,
            new: Some(entries),
            dense: VecDeque::new(),
            sparse: Vec::new(),
            ring: Vec::new(),
        }
    }

    pub(super) const fn key(&self) -> ([i32; 2], usize) {
        (self.tile, self.lane)
    }

    /// Takes over the new blocks of `other`.
    pub(super) const fn absorb(&mut self, other: &mut Self) {
        self.new = other.new.take();
    }

    pub(super) fn is_empty(&self) -> bool {
        self.new.is_none() && self.dense.is_empty() && self.sparse.is_empty()
    }

    /// Grid rows covered by this column.
    pub(super) fn rows(&self, support: usize, count: usize) -> impl Iterator<Item = usize> {
        let first = tile_origin(self.tile[0], count);
        (first..first + edge(support)).map(move |row| row % count)
    }

    /// Whether a block is large enough to justify a ring, given its number of visibilities.
    ///
    /// Other values of [`RING_LIMIT`] were slower or used more memory.
    const fn is_dense(engine: &Engine<'p, T>, visibilities: usize) -> bool {
        let ring = engine.depth * slot_len(engine.layout.support) * size_of::<T>();
        engine.depth > 1 && RING_LIMIT * visibilities * size_of::<Sample<T>>() >= ring
    }

    /// Files the new block with the dense or the sparse ones.
    fn admit(&mut self, engine: &Engine<'p, T>) -> Option<Entries<'p>> {
        let entries = self.new.take()?;
        let visibilities = count(entries);
        if Self::is_dense(engine, visibilities) {
            self.ring
                .resize(engine.depth * slot_len(engine.layout.support), T::ZERO);
            self.dense.push_back(entries);
            Some(entries)
        } else {
            self.sparse.push(Sparse {
                entries,
                samples: Vec::with_capacity(visibilities),
            });
            None
        }
    }

    /// Forgets the blocks whose last plane is `plane`.
    fn retire(&mut self, engine: &Engine<'p, T>, plane: usize) {
        let ends = |entries| first_plane(entries) + engine.depth == plane + 1;
        self.sparse.retain(|block| !ends(block.entries));
        if self.dense.front().is_some_and(|&entries| ends(entries)) {
            self.dense.pop_front();
            self.free_ring();
        }
    }

    /// Frees the ring if no block needs it any more.
    fn free_ring(&mut self) {
        if self.dense.is_empty() {
            self.ring = Vec::new();
        }
    }

    /// Grids the visibilities that touch `plane` and adds that plane of the tile to the grid.
    ///
    /// Drops blocks in which all visibilities are zero. Returns whether any others are left.
    pub(super) fn grid(
        &mut self,
        engine: &Engine<'p, T>,
        source: &Source<'_, T>,
        plane: usize,
        scratch: &mut Scratch<T>,
        grid: &Chunks<'_, Complex<T>>,
    ) -> bool {
        if let Some(entries) = self.admit(engine) {
            let mut is_zero = true;
            for (_, span) in entries {
                engine.prepare(
                    *span,
                    Some(source),
                    &mut scratch.values,
                    &mut scratch.samples,
                );
                is_zero &= scratch.samples.is_empty();
                if scratch.samples.len() >= BATCH {
                    self.grid_dense(engine, plane, &mut scratch.samples);
                }
            }
            self.grid_dense(engine, plane, &mut scratch.samples);
            if is_zero {
                self.dense.pop_back();
                self.free_ring();
            }
        }
        for Sparse { entries, samples } in &mut self.sparse {
            let offset = plane - first_plane(entries);
            if offset == 0 {
                for (_, span) in *entries {
                    engine.prepare(*span, Some(source), &mut scratch.values, samples);
                }
            }
            kernels::grid(
                engine.level,
                &engine.polynomials,
                samples,
                offset..offset + 1,
                slot(&mut self.ring, &mut scratch.slot, plane, engine),
                0,
            );
        }
        self.sparse.retain(|block| !block.samples.is_empty());
        let is_used = !self.is_empty();
        if is_used {
            let tile = slot(&mut self.ring, &mut scratch.slot, plane, engine);
            drain(engine.level, tile, self.tile, grid, engine.layout);
            self.retire(engine, plane);
        }
        is_used
    }

    fn grid_dense(&mut self, engine: &Engine<'p, T>, plane: usize, samples: &mut Vec<Sample<T>>) {
        kernels::grid(
            engine.level,
            &engine.polynomials,
            samples,
            0..engine.depth,
            &mut self.ring,
            plane % engine.depth,
        );
        samples.clear();
    }

    /// Reads `plane` from the grid and completes the visibilities for which it is the last one.
    pub(super) fn degrid<V: Real>(
        &mut self,
        engine: &Engine<'p, T>,
        sink: &Chunks<'_, Complex<V>>,
        plane: usize,
        scratch: &mut Scratch<T>,
        grid: &[Complex<T>],
    ) {
        self.admit(engine);
        let tile = slot(&mut self.ring, &mut scratch.slot, plane, engine);
        load(tile, self.tile, grid, engine.layout.columns.cells);
        for Sparse { entries, samples } in &mut self.sparse {
            let offset = plane - first_plane(entries);
            if offset == 0 {
                for (_, span) in *entries {
                    engine.prepare(*span, None, &mut scratch.values, samples);
                }
            }
            kernels::degrid(
                engine.level,
                &engine.polynomials,
                samples,
                offset..offset + 1,
                tile,
                0,
            );
            if offset + 1 == engine.depth {
                engine.finish(entries, samples, sink);
            }
        }
        if let Some(entries) = self.dense.front()
            && first_plane(entries) + engine.depth == plane + 1
        {
            let mut start = 0;
            for (end, (_, span)) in (1..).zip(*entries) {
                engine.prepare(*span, None, &mut scratch.values, &mut scratch.samples);
                if scratch.samples.len() >= BATCH || end == entries.len() {
                    kernels::degrid(
                        engine.level,
                        &engine.polynomials,
                        &mut scratch.samples,
                        0..engine.depth,
                        &self.ring,
                        (plane + 1) % engine.depth,
                    );
                    engine.finish(&entries[start..end], &scratch.samples, sink);
                    scratch.samples.clear();
                    start = end;
                }
            }
        }
        self.retire(engine, plane);
    }
}

const fn first_plane(entries: Entries<'_>) -> usize {
    entries[0].0.plane as usize
}

/// The slot of `plane` in `ring`, or `scratch` if there is no ring.
fn slot<'a, T: Real>(
    ring: &'a mut [T],
    scratch: &'a mut [T],
    plane: usize,
    engine: &Engine<'_, T>,
) -> &'a mut [T] {
    if ring.is_empty() {
        scratch
    } else {
        let len = slot_len(engine.layout.support);
        &mut ring[plane % engine.depth * len..][..len]
    }
}

/// Splits a tile row of `len` cells where it wraps around the grid.
///
/// Yields the cells of the tile and the grid cell of the first one.
fn segments(start: usize, len: usize, cells: usize) -> impl Iterator<Item = (Range<usize>, usize)> {
    let mut done = 0;
    std::iter::from_fn(move || {
        let column = (start + done) % cells;
        let range = done..len.min(done + cells - column);
        done = range.end;
        (!range.is_empty()).then_some((range, column))
    })
}

/// Copies one plane of a tile from the grid.
fn load<T: Real>(slot: &mut [T], tile: [i32; 2], grid: &[Complex<T>], columns: usize) {
    let rows = grid.len() / columns;
    let edge = slot.len() / STRIDE;
    for (offset, cells) in slot.as_chunks_mut::<STRIDE>().0.iter_mut().enumerate() {
        let row = (tile_origin(tile[0], rows) + offset) % rows;
        for (range, column) in segments(tile_origin(tile[1], columns), edge, columns) {
            let source = &grid[row * columns + column..][..range.len()];
            let cells = cells[2 * range.start..2 * range.end].as_chunks_mut::<2>().0;
            for (cell, value) in cells.iter_mut().zip(source) {
                *cell = [value.re, value.im];
            }
        }
    }
}

/// Adds one plane of a tile to the grid, whose chunks have `TILE` rows each, and clears it.
fn drain<T: Real>(
    level: Level,
    slot: &mut [T],
    tile: [i32; 2],
    grid: &Chunks<'_, Complex<T>>,
    layout: &Layout,
) {
    let edge = slot.len() / STRIDE;
    let columns = layout.columns.cells;
    let mut cells = slot;
    for (range, row) in segments(
        tile_origin(tile[0], layout.rows.cells),
        edge,
        layout.rows.cells,
    ) {
        let end = row + range.len();
        for band in row / TILE..end.div_ceil(TILE) {
            let rows = row.max(band * TILE)..end.min((band + 1) * TILE);
            let (part, rest) = cells.split_at_mut(rows.len() * STRIDE);
            cells = rest;
            let offset = (rows.start - band * TILE) * columns;
            let mut grid = grid.lock(band);
            for (cells, grid) in part
                .as_chunks_mut::<STRIDE>()
                .0
                .iter_mut()
                .zip(grid[offset..].chunks_exact_mut(columns))
            {
                for (range, column) in segments(tile_origin(tile[1], columns), edge, columns) {
                    let grid = &mut grid[column..column + range.len()];
                    kernels::drain_row(level, &mut cells[2 * range.start..2 * range.end], grid);
                }
            }
            drop(grid);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn segments_wrap_around() {
        let split = |start, len, cells| segments(start, len, cells).collect::<Vec<_>>();
        assert_eq!(split(3, 4, 10), [(0..4, 3)]);
        assert_eq!(split(8, 4, 10), [(0..2, 8), (2..4, 0)]);
        assert_eq!(split(3, 9, 4), [(0..1, 3), (1..5, 0), (5..9, 0)]);
    }
}
