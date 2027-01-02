//! Gridding through subgrids.

use std::array::from_fn;
use std::sync::{Mutex, MutexGuard, PoisonError};

use fearless_simd::{Level, dispatch};
use num_complex::Complex;
use rayon::prelude::*;
use rustfft::{Fft, FftDirection, FftPlanner};

use super::pixels::{self, Raster, Sample};
use super::transform::{self, Transform};
use super::{transpose, transposed};
use crate::Real;
use crate::a_terms::{self, Jones};
use crate::correct::{Attenuation, correct};
use crate::index::TILE;
use crate::layout::Layout;
use crate::patches::{MAX_VISIBILITIES, Patch, Subgrids};
use crate::shared::Chunks;
use crate::taper::transform as transform_square;
use crate::visibilities::{OUTPUT_CHUNK, Source, Visibilities};

/// Grids and degrids on the CPU through subgrids, using the current `rayon` thread pool.
///
/// The number of correlations `C` is one without A-terms, and two or four with them.
#[derive(Debug)]
pub(crate) struct Engine<'p, T> {
    visibilities: Visibilities<'p, T>,
    layout: &'p Layout,
    subgrids: &'p Subgrids,
    responses: &'p [Jones],
    raster: Raster<T>,
    /// Taper of each pixel with the normalisation of the transform. Every second pixel is negative, which
    /// moves the origin of the cells to the centre.
    taper: Vec<T>,
    /// Alternates between 1 and −1, to move the origin of the pixels to the centre.
    signs: Vec<T>,
    level: Level,
}

/// Buffers of one thread.
struct Scratch<T, const C: usize> {
    samples: Vec<Sample<T, C>>,
    /// Visibilities of a span.
    values: Vec<[Complex<T>; C]>,
    /// Correlations in each pixel.
    pixels: Vec<T>,
    /// Cells of a subgrid for each image, and the pixels of its transform.
    cells: Vec<Complex<T>>,
    /// Space that the transform needs.
    spare: Vec<Complex<T>>,
}

/// Consecutive rows of a grid.
struct Band<'g, T> {
    cells: &'g mut [Complex<T>],
    /// What rounding took from the sum in each cell. Empty in double precision.
    remainders: &'g mut [Complex<T>],
}

impl<'p, T: Real> Engine<'p, T> {
    pub(crate) fn new(
        visibilities: Visibilities<'p, T>,
        subgrids: &'p Subgrids,
        responses: &'p [Jones],
    ) -> Self {
        let size = subgrids.size;
        let layout = visibilities.layout;
        let normalisation = ((size * size) as f64).recip();
        let pixels = subgrids.taper.pixels(layout, size);
        let sign = |i: usize| if i.is_multiple_of(2) { 1.0 } else { -1.0 };
        let narrow = T::from_f64_lossy;
        Self {
            visibilities,
            layout,
            subgrids,
            responses,
            raster: Raster {
                coordinates: (0..size)
                    .map(|i| narrow(i as f64 / size as f64 - 0.5))
                    .collect(),
                screen: pixels.iter().map(|pixel| narrow(pixel.screen)).collect(),
            },
            taper: (pixels.iter().enumerate())
                .map(|(i, pixel)| narrow(sign(i / size + i % size) * normalisation * pixel.taper))
                .collect(),
            signs: (0..=size).map(|i| narrow(sign(i))).collect(),
            level: Level::new(),
        }
    }

    /// Overwrites `images` with those of the visibilities from `source`.
    pub(crate) fn grid<const C: usize>(&self, source: &Source<'_, T>, images: &mut [T]) {
        let Layout { rows, columns, .. } = self.layout;
        let area = rows.cells * columns.cells;
        let pixels = rows.pixels * columns.pixels;
        let count = images.len() / pixels;
        let transform = Transform::new(self.level, self.layout, FftDirection::Inverse);
        let fft = FftPlanner::new().plan_fft_forward(self.subgrids.size);
        let mut grids = vec![Complex::ZERO; count * area];
        let remainder_count = if has_remainders::<T>() {
            grids.len()
        } else {
            0
        };
        let mut remainders = vec![Complex::ZERO; remainder_count];
        let mut internal = vec![T::ZERO; images.len()];
        for layer in self.subgrids.layers() {
            let bands = Band::divide(&mut grids, &mut remainders, area, TILE * columns.cells);
            let used: Vec<bool> = layer
                .par_iter()
                .map_init(
                    || Scratch::new(self.subgrids.size, count, &*fft),
                    |scratch, patch| self.grid_patch::<C>(patch, source, &*fft, scratch, &bands),
                )
                .collect();
            drop(bands);
            if !used.contains(&true) {
                continue;
            }
            let patches = layer.iter().zip(&used).filter(|(_, used)| **used);
            let occupied = self.occupied_rows(patches.map(|(patch, _)| patch));
            let is_occupied = |row: usize| occupied[row % rows.cells];
            grids
                .par_chunks_exact_mut(columns.cells)
                .zip(remainders.par_chunks_exact_mut(columns.cells))
                .enumerate()
                .filter(|(row, _)| is_occupied(*row))
                .for_each(|(_, (cells, remainders))| {
                    for (cell, remainder) in cells.iter_mut().zip(remainders) {
                        *cell += std::mem::replace(remainder, Complex::ZERO);
                    }
                });
            for (grid, image) in
                (grids.chunks_exact_mut(area)).zip(internal.chunks_exact_mut(pixels))
            {
                transform.add_to_image(layer[0].layer, grid, &occupied, image);
            }
            grids
                .par_chunks_exact_mut(columns.cells)
                .enumerate()
                .filter(|(row, _)| is_occupied(*row))
                .for_each(|(_, cells)| cells.fill(Complex::ZERO));
        }
        for (internal, image) in
            (internal.chunks_exact_mut(pixels)).zip(images.chunks_exact_mut(pixels))
        {
            correct(
                self.layout,
                Attenuation::Taper(self.subgrids.taper),
                internal,
            );
            transpose(internal, rows.pixels, image);
        }
    }

    /// Predicts the selected visibilities. Leaves the others unchanged.
    pub(crate) fn degrid<const C: usize, V: Real>(
        &self,
        images: &[T],
        visibilities: &mut [Complex<V>],
    ) {
        let Layout { rows, columns, .. } = self.layout;
        let area = rows.cells * columns.cells;
        let transform = Transform::new(self.level, self.layout, FftDirection::Forward);
        let fft = FftPlanner::new().plan_fft_inverse(self.subgrids.size);
        let images: Vec<Vec<T>> = (images.chunks_exact(rows.pixels * columns.pixels))
            .map(|image| {
                let mut image = transposed(image, columns.pixels);
                correct(
                    self.layout,
                    Attenuation::Taper(self.subgrids.taper),
                    &mut image,
                );
                image
            })
            .collect();
        let mut grids = vec![Complex::ZERO; images.len() * area];
        let sink = Chunks::new(visibilities, OUTPUT_CHUNK);
        for layer in self.subgrids.layers() {
            let occupied = self.occupied_rows(layer.iter());
            for (grid, image) in grids.chunks_exact_mut(area).zip(&images) {
                transform.fill_from_image(layer[0].layer, image, grid, &occupied);
            }
            layer.par_iter().for_each_init(
                || Scratch::<T, C>::new(self.subgrids.size, images.len(), &*fft),
                |scratch, patch| self.degrid_patch(patch, &grids, &*fft, scratch, &sink),
            );
        }
    }

    /// Adds the visibilities of a patch to the grids, unless all of them are zero. Returns whether it did.
    fn grid_patch<const C: usize>(
        &self,
        patch: &Patch,
        source: &Source<'_, T>,
        fft: &dyn Fft<T>,
        scratch: &mut Scratch<T, C>,
        bands: &[Mutex<Band<'_, T>>],
    ) -> bool {
        self.prepare(patch, Some(source), scratch);
        let Scratch {
            samples,
            pixels,
            cells,
            spare,
            ..
        } = scratch;
        if samples.is_empty() {
            return false;
        }
        pixels::grid(self.level, &self.raster, samples, pixels);
        pixels::respond_adjoint::<T, C>(
            self.level,
            pixels,
            &self.taper,
            self.responses(patch),
            cells,
        );
        let Layout { rows, columns, .. } = self.layout;
        let size = self.subgrids.size;
        let [first, column] = self.origin(patch);
        // The part of each row before it wraps around the grid.
        let split = size.min(columns.cells - column);
        for (cells, bands) in cells
            .chunks_exact_mut(size * size)
            .zip(bands.chunks_exact(rows.cells.div_ceil(TILE)))
        {
            transform_square(fft, cells, spare);
            self.alternate(cells);
            let mut cells = cells.chunks_exact(size).enumerate().peekable();
            while let Some((i, _)) = cells.peek() {
                let start = (first + i) % rows.cells;
                let mut band = lock(&bands[start / TILE]);
                let count = (band.cells.len() / columns.cells) - start % TILE;
                for ((_, cells), row) in cells.by_ref().take(count).zip(start % TILE..) {
                    let row = row * columns.cells;
                    let (low, high) = cells.split_at(split);
                    band.add(self.level, row + column, low);
                    band.add(self.level, row, high);
                }
            }
        }
        true
    }

    /// Predicts the visibilities of a patch.
    fn degrid_patch<const C: usize, V: Real>(
        &self,
        patch: &Patch,
        grids: &[Complex<T>],
        fft: &dyn Fft<T>,
        scratch: &mut Scratch<T, C>,
        sink: &Chunks<'_, Complex<V>>,
    ) {
        self.prepare(patch, None, scratch);
        let Scratch {
            samples,
            pixels,
            cells,
            spare,
            ..
        } = scratch;
        let Layout { rows, columns, .. } = self.layout;
        let size = self.subgrids.size;
        let [first, column] = self.origin(patch);
        let split = size.min(columns.cells - column);
        for (cells, grid) in cells
            .chunks_exact_mut(size * size)
            .zip(grids.chunks_exact(rows.cells * columns.cells))
        {
            for (i, cells) in cells.chunks_exact_mut(size).enumerate() {
                let start = (first + i) % rows.cells * columns.cells;
                let row = &grid[start..start + columns.cells];
                let (low, high) = cells.split_at_mut(split);
                low.copy_from_slice(&row[column..column + split]);
                high.copy_from_slice(&row[..size - split]);
            }
            self.alternate(cells);
            transform_square(fft, cells, spare);
        }
        pixels::respond::<T, C>(
            self.level,
            cells,
            &self.taper,
            self.responses(patch),
            pixels,
        );
        pixels::degrid(self.level, &self.raster, pixels, samples);
        let mut samples = samples.iter().map(|sample| sample.values);
        for span in self.subgrids.spans(patch) {
            let part = samples.by_ref().take(span.count as usize);
            self.visibilities.write(*span, part, sink);
        }
    }

    /// Finds the positions of the visibilities of a patch. With a source, this also gets their values, and
    /// leaves out those that are zero.
    fn prepare<const C: usize>(
        &self,
        patch: &Patch,
        source: Option<&Source<'_, T>>,
        Scratch {
            samples, values, ..
        }: &mut Scratch<T, C>,
    ) {
        let centre = patch.position(self.layout);
        samples.clear();
        samples.reserve(patch.count);
        for span in self.subgrids.spans(patch) {
            values.clear();
            values.resize(span.count as usize, [Complex::ZERO; C]);
            if let Some(source) = source {
                self.visibilities.read(*span, source, values);
            }
            let frame = self.visibilities.frame(*span);
            let frequencies = self.visibilities.frequencies(*span);
            samples.extend(
                (values.iter().zip(frequencies))
                    .filter(|(values, _)| source.is_none() || **values != [Complex::ZERO; C])
                    .map(|(&values, &frequency)| {
                        let position = frame.position(frequency);
                        Sample {
                            position: from_fn(|i| T::from_f64_lossy(position[i] - centre[i])),
                            values,
                        }
                    }),
            );
        }
    }

    /// The responses of the two stations of a patch. They are empty without A-terms.
    fn responses(&self, patch: &Patch) -> [&'p [Jones]; 2] {
        if self.responses.is_empty() {
            return [&[]; 2];
        }
        let area = self.taper.len();
        patch
            .responses
            .map(|index| &self.responses[index as usize * area..][..area])
    }

    /// First row and column of a patch on the grid.
    const fn origin(&self, patch: &Patch) -> [usize; 2] {
        let Layout { rows, columns, .. } = self.layout;
        let [row, column] = patch.centre;
        [
            self.subgrids.origin(row, rows.cells),
            self.subgrids.origin(column, columns.cells),
        ]
    }

    /// Marks the grid rows that some patches cover.
    fn occupied_rows<'a>(&self, patches: impl Iterator<Item = &'a Patch>) -> Vec<bool> {
        let cells = self.layout.rows.cells;
        let mut occupied = vec![false; cells];
        let mut previous = None;
        for patch in patches {
            let [first, _] = self.origin(patch);
            if previous.replace(first) != Some(first) {
                for row in first..first + self.subgrids.size {
                    occupied[row % cells] = true;
                }
            }
        }
        occupied
    }

    /// Changes the sign of every second cell.
    fn alternate(&self, cells: &mut [Complex<T>]) {
        dispatch!(self.level, _ => {
            for (row, cells) in cells.chunks_exact_mut(self.subgrids.size).enumerate() {
                for (cell, &sign) in cells.iter_mut().zip(&self.signs[row % 2..]) {
                    *cell *= sign;
                }
            }
        });
    }
}

impl<T: Real, const C: usize> Scratch<T, C> {
    fn new(size: usize, images: usize, fft: &dyn Fft<T>) -> Self {
        let area = size * size;
        Self {
            samples: Vec::new(),
            values: Vec::new(),
            pixels: vec![T::ZERO; 2 * C * area],
            cells: vec![Complex::ZERO; images * area],
            spare: vec![Complex::ZERO; fft.get_inplace_scratch_len()],
        }
    }
}

impl<'g, T: Real> Band<'g, T> {
    /// Divides grids with `area` cells each into bands with `size` cells. Those of one grid follow those of
    /// another.
    fn divide(
        grids: &'g mut [Complex<T>],
        remainders: &'g mut [Complex<T>],
        area: usize,
        size: usize,
    ) -> Vec<Mutex<Self>> {
        let divide = |cells: &'g mut [Complex<T>]| {
            (cells.chunks_exact_mut(area)).flat_map(move |grid| grid.chunks_mut(size))
        };
        let mut remainders = divide(remainders);
        divide(grids)
            .map(|cells| {
                let remainders = remainders.next().unwrap_or_default();
                Mutex::new(Self { cells, remainders })
            })
            .collect()
    }

    /// Adds values to consecutive cells.
    fn add(&mut self, level: Level, start: usize, values: &[Complex<T>]) {
        let range = start..start + values.len();
        let remainders = self.remainders.get_mut(range.clone());
        let cells = &mut self.cells[range];
        dispatch!(level, _ => {
            if let Some(remainders) = remainders {
                for ((cell, remainder), &value) in cells.iter_mut().zip(remainders).zip(values) {
                    let sum = *cell + value;
                    let rounded = sum - *cell;
                    *remainder += (*cell - (sum - rounded)) + (value - rounded);
                    *cell = sum;
                }
            } else {
                for (cell, &value) in cells.iter_mut().zip(values) {
                    *cell += value;
                }
            }
        });
    }
}

fn lock<'a, 'g, T>(band: &'a Mutex<Band<'g, T>>) -> MutexGuard<'a, Band<'g, T>> {
    // The cells are plain numbers, which a panic elsewhere cannot corrupt.
    band.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Whether to keep what rounding takes from the sums in the grid. In single precision, the error would
/// otherwise grow with the number of subgrids that cover a cell.
const fn has_remainders<T: Real>() -> bool {
    size_of::<T>() == size_of::<f32>()
}

/// Upper bound to the memory needed for a grid, in bytes, apart from [`Subgrids`].
pub(crate) fn fixed_memory<T: Real>(
    pixels: [usize; 2],
    raster: &a_terms::Raster,
    correlations: usize,
    images: usize,
) -> usize {
    let (cells, area) = (raster.cells, raster.area());
    let complex = size_of::<Complex<T>>();
    let copies = if has_remainders::<T>() { 2 } else { 1 };
    let grid = copies * cells[0] * cells[1] * complex;
    let image = pixels[0] * pixels[1] * size_of::<T>();
    // The taper and the screen.
    let tables = 2 * area * size_of::<T>();
    // A position and two copies of the values. Vectors can take up twice their length while they grow.
    let sample = 2 * (3 * size_of::<T>() + 2 * correlations * complex);
    let thread = MAX_VISIBILITIES * sample
        + (correlations + images) * area * complex
        + transform::memory_per_thread::<T>(cells);
    images * (grid + image) + tables + rayon::current_num_threads() * thread
}
