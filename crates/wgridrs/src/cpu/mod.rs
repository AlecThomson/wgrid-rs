//! The gridder for CPUs.

use fearless_simd::prelude::*;
use fearless_simd::{Level, dispatch};
use num_complex::Complex;
use rayon::prelude::*;
use rustfft::FftDirection;

use crate::Real;
use crate::correct::{Attenuation, correct};
use crate::index::{Entries, Index, Span, TILE, split, split_cell};
use crate::kernel::{Parameters, Polynomials};
use crate::layout::Layout;
use crate::shared::Chunks;
use crate::visibilities::{OUTPUT_CHUNK, Source, Visibilities};

mod kernels;
mod pixels;
pub(crate) mod subgrids;
mod tile;
mod transform;

use tile::{Column, Sample, Scratch};
use transform::Transform;

/// Number of visibilities after which a block continues in another tile buffer.
///
/// This spreads crowded tiles over the threads. It also bounds the rounding error in single
/// precision, which grows with the number of values added to the same cell.
const MAX_BLOCK: usize = 4096;

/// Grids and degrids on the CPU, using the current `rayon` thread pool.
#[derive(Debug)]
pub(crate) struct Engine<'p, T> {
    visibilities: Visibilities<'p, T>,
    layout: &'p Layout,
    index: &'p Index,
    kernel: &'p Parameters,
    polynomials: Polynomials<T>,
    /// Number of planes that each visibility contributes to.
    depth: usize,
    level: Level,
}

impl<'p, T: Real> Engine<'p, T> {
    pub(crate) fn new(
        visibilities: Visibilities<'p, T>,
        index: &'p Index,
        kernel: &'p Parameters,
    ) -> Self {
        let layout = visibilities.layout;
        Self {
            visibilities,
            layout,
            index,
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
                let used: Vec<bool> = active
                    .par_iter_mut()
                    .map_init(
                        || Scratch::new(self.layout.support),
                        |scratch, column| column.grid(self, source, plane, scratch, &bands),
                    )
                    .collect();
                drop(bands);
                if !used.contains(&true) {
                    continue;
                }
                let columns_used = active.iter().zip(&used).filter(|(_, used)| **used);
                let occupied = self.occupied_rows(columns_used.map(|(column, _)| column));
                transform.add_to_images(plane, &mut grid, &occupied, image);
                grid.par_chunks_exact_mut(columns.cells)
                    .zip(&occupied)
                    .filter(|(_, occupied)| **occupied)
                    .for_each(|(row, _)| row.fill(Complex::ZERO));
            }
            correct(self.layout, Attenuation::Kernel(self.kernel), image);
        });
    }

    /// Predicts the selected visibilities. Leaves the others unchanged.
    pub(crate) fn degrid<V: Real>(&self, image: &[T], visibilities: &mut [Complex<V>]) {
        let Layout { rows, columns, .. } = self.layout;
        let transform = Transform::new(self.level, self.layout, FftDirection::Forward);
        let mut image = if self.layout.is_transposed() {
            transposed(image, columns.pixels)
        } else {
            image.to_vec()
        };
        correct(self.layout, Attenuation::Kernel(self.kernel), &mut image);
        let mut grid = vec![Complex::ZERO; rows.cells * columns.cells];
        let mut active = Vec::new();
        let sink = Chunks::new(visibilities, OUTPUT_CHUNK);
        for plane in 0..self.layout.plane_count() {
            self.activate(&mut active, plane);
            let occupied = self.occupied_rows(active.iter());
            transform.fill_from_images(plane, &image, &mut grid, &occupied);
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
            transpose(&internal, self.layout.rows.pixels, image);
        } else {
            f(image);
        }
    }

    /// Drops columns that have no visibilities left and adds those that start on `plane`.
    ///
    /// The result is sorted, so that neighbouring columns run on the same thread.
    fn activate(&self, active: &mut Vec<Column<'p, T>>, plane: usize) {
        active.retain(|column| !column.is_empty());
        for block in self.index.plane(plane).chunk_by(|a, b| a.0 == b.0) {
            for (lane, part) in split(block, MAX_BLOCK).enumerate() {
                active.push(Column::new(block[0].0.tile, lane, part));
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
    fn occupied_rows<'a>(&self, active: impl Iterator<Item = &'a Column<'p, T>>) -> Vec<bool>
    where
        'p: 'a,
    {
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

    /// Appends samples for the visibilities of `span`.
    ///
    /// With a source, visibilities that are zero are left out, because they do not contribute to
    /// the image. Without one, all samples are zero.
    ///
    /// All arithmetic in double precision that depends on the visibility happens here.
    fn prepare(
        &self,
        span: Span,
        source: Option<&Source<'_, T>>,
        values: &mut Vec<Complex<T>>,
        samples: &mut Vec<Sample<T>>,
    ) {
        let frame = self.visibilities.frame(span);
        let frequencies = self.visibilities.frequencies(span);
        values.clear();
        values.resize(frequencies.len(), Complex::ZERO);
        let skip_zeros = source.is_some_and(|source| {
            let values = values.as_chunks_mut::<1>().0;
            self.visibilities.read(span, source, values);
            values.contains(&[Complex::ZERO])
        });
        dispatch!(self.level, _ => {
            let sample = |(&value, &frequency): (&Complex<T>, &f64)| {
                let placement = self.layout.place(&frame, frequency);
                Sample {
                    value,
                    local: placement.local.map(T::from_f64_lossy),
                    cell: [split_cell(placement.first[0]).1, split_cell(placement.first[1]).1],
                }
            };
            let pairs = values.iter().zip(frequencies);
            if skip_zeros {
                samples.extend(pairs.filter(|(value, _)| **value != Complex::ZERO).map(sample));
            } else {
                samples.extend(pairs.map(sample));
            }
        });
    }

    /// Stores the visibilities of `entries`, whose samples have been interpolated.
    fn finish<V: Real>(
        &self,
        entries: Entries<'_>,
        samples: &[Sample<T>],
        sink: &Chunks<'_, Complex<V>>,
    ) {
        let mut samples = samples.iter();
        for (_, span) in entries {
            let values = samples.by_ref().take(span.count as usize);
            self.visibilities
                .write(*span, values.map(|sample| [sample.value]), sink);
        }
    }
}

/// Upper bound to the memory needed for a grid, in bytes, apart from [`per_visibility`].
pub(crate) fn fixed_memory<T: Real>(
    pixels: [usize; 2],
    cells: [usize; 2],
    support: usize,
    depth: usize,
) -> usize {
    let grid = cells[0] * cells[1] * size_of::<Complex<T>>();
    let image = pixels[0] * pixels[1] * size_of::<T>();
    let threads = rayon::current_num_threads()
        * (transform::memory_per_thread::<T>(cells) + tile::memory_per_thread::<T>(support));
    grid + image + threads + tile::memory_per_grid::<T>(cells, depth)
}

/// Upper bound to the memory needed for each visibility during the transforms, in bytes.
pub(crate) const fn per_visibility<T: Real>(depth: usize) -> usize {
    tile::memory_per_visibility::<T>(depth)
}

/// Number of values of type `T` that the CPU processes at once.
pub(crate) fn lanes<T: Real>() -> usize {
    #[inline(always)]
    const fn lanes<S: Simd, T: Real>(_: S) -> usize {
        <T::Vector<S> as SimdBase<S>>::LEN
    }
    dispatch!(Level::new(), simd => lanes::<_, T>(simd))
}

/// Transposes an image whose rows have `width` pixels.
fn transposed<T: Real>(image: &[T], width: usize) -> Vec<T> {
    let mut result = vec![T::ZERO; image.len()];
    transpose(image, width, &mut result);
    result
}

/// Like [`transposed`], but overwrites `result`.
fn transpose<T: Real>(image: &[T], width: usize, result: &mut [T]) {
    /// Edge length of the blocks. Their cache lines do not evict each other.
    const BLOCK: usize = 16;
    let height = image.len() / width;
    result
        .par_chunks_mut(BLOCK * height)
        .enumerate()
        .for_each(|(block, result)| {
            let first = block * BLOCK;
            for (i, rows) in image.chunks(BLOCK * width).enumerate() {
                for (column, result) in result.chunks_exact_mut(height).enumerate() {
                    let values = result[i * BLOCK..].iter_mut();
                    for (value, row) in values.zip(rows.chunks_exact(width)) {
                        *value = row[first + column];
                    }
                }
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every instruction set that this CPU supports.
    pub(super) fn levels() -> impl Iterator<Item = Level> {
        let best = Level::new();
        #[cfg(target_arch = "x86_64")]
        let others = [
            best.as_sse4_2().map(Level::Sse4_2),
            best.as_avx2().map(Level::Avx2),
        ];
        #[cfg(not(target_arch = "x86_64"))]
        let others = [None; 2];
        [Level::baseline(), best]
            .into_iter()
            .chain(others.into_iter().flatten())
    }
}
