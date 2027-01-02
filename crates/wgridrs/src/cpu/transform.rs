//! Fourier transforms between the uv-grid and the image.
//!
//! Only grid rows that hold visibilities are transformed along the columns, and only image
//! columns along the rows. The second pass works on a few image rows at a time, so that the
//! w-screen is applied while they are in cache.
//!
//! There can be several images, each with a grid of its own. They follow one another and share their
//! w-screens.

use std::sync::Arc;

use fearless_simd::{Level, dispatch};
use num_complex::Complex;
use rayon::prelude::*;
use rustfft::{Fft, FftDirection, FftPlanner};

use crate::Real;
use crate::index::TILE;
use crate::layout::Layout;
use crate::shared::Chunks;

/// Largest number of image rows that are transformed together.
const MAX_BATCH: usize = 32;

/// Number of image rows that are transformed together, which is even.
///
/// Reading several grid columns at once uses all of each cache line and saves address
/// translations. Beyond this size, the rows no longer fit into a typical L2 cache.
const fn batch<T>() -> usize {
    MAX_BATCH * size_of::<f32>() / size_of::<T>()
}

/// Smallest number of cells that is worth handing to another thread.
const MIN_JOB: usize = 1 << 14;

/// Upper bound to the memory of [`Buffers`] and of a thread's share of the twiddle factors.
pub(super) fn memory_per_thread<T: Real>(cells: [usize; 2]) -> usize {
    // The lines and their phasors. The transforms also need scratch space and twiddle factors of a few
    // times their length.
    (2 * batch::<T>() + 8) * cells[0].max(cells[1]) * size_of::<Complex<T>>()
}

pub(super) struct Transform<'p, T> {
    level: Level,
    layout: &'p Layout,
    along_columns: Arc<dyn Fft<T>>,
    along_rows: Arc<dyn Fft<T>>,
}

/// Buffers of one thread.
struct Buffers<T> {
    lines: Vec<Complex<T>>,
    scratch: Vec<Complex<T>>,
    /// The w-screen of a batch.
    phasors: Vec<Complex<T>>,
}

impl<'p, T: Real> Transform<'p, T> {
    pub(super) fn new(level: Level, layout: &'p Layout, direction: FftDirection) -> Self {
        let mut planner = FftPlanner::new();
        Self {
            level,
            layout,
            along_columns: planner.plan_fft(layout.columns.cells, direction),
            along_rows: planner.plan_fft(layout.rows.cells, direction),
        }
    }

    fn buffers(&self) -> Buffers<T> {
        let rows = &self.layout.rows;
        let screened = (self.layout.w_planes).map_or(0, |_| batch::<T>() * rows.pixels);
        Buffers {
            lines: vec![Complex::ZERO; batch::<T>() * rows.cells],
            scratch: vec![Complex::ZERO; self.along_rows.get_inplace_scratch_len()],
            phasors: vec![Complex::ZERO; screened],
        }
    }

    /// Number of batches that an image is divided into.
    const fn batches(&self) -> usize {
        self.layout.columns.pixels.div_ceil(batch::<T>())
    }

    /// Number of batches that are worth handing to another thread.
    const fn min_batches(&self) -> usize {
        MIN_JOB / (batch::<T>() * self.layout.rows.cells) + 1
    }

    /// Transforms the occupied grid rows in place.
    fn transform_rows(
        &self,
        grids: &mut [Complex<T>],
        occupied: &[bool],
        prepare: impl Fn(&mut [Complex<T>]) + Sync,
    ) {
        grids
            .par_chunks_exact_mut(self.layout.columns.cells)
            .enumerate()
            .with_min_len(MIN_JOB / self.layout.columns.cells + 1)
            .filter(|&(row, _)| occupied[row % occupied.len()])
            .for_each_init(
                || vec![Complex::ZERO; self.along_columns.get_inplace_scratch_len()],
                |scratch, (_, row)| {
                    prepare(row);
                    self.along_columns.process_with_scratch(row, scratch);
                },
            );
    }

    /// Grid column of each image row in the batch that starts at `first`.
    fn grid_columns(&self, first: usize) -> [usize; MAX_BATCH] {
        std::array::from_fn(|i| {
            // The last batch may be incomplete. The surplus is not used.
            let pixel = (first + i).min(self.layout.columns.pixels - 1);
            self.layout.columns.transform_index(pixel)
        })
    }

    /// Adds the transforms of `grids` to `images`. Overwrites the occupied rows of the grids.
    pub(super) fn add_to_images(
        &self,
        plane: usize,
        grids: &mut [Complex<T>],
        occupied: &[bool],
        images: &mut [T],
    ) {
        self.transform_rows(grids, occupied, |_| ());
        let Layout { rows, columns, .. } = self.layout;
        let grids = &*grids;
        let occupied_rows = |grid: usize| {
            grids[grid * rows.cells * columns.cells..]
                .chunks_exact(columns.cells)
                .zip(occupied)
                .enumerate()
                .filter_map(|(row, (cells, occupied))| occupied.then_some((row, cells)))
        };
        // The same batch of all images.
        let mut batches: Vec<Vec<&mut [T]>> = Vec::new();
        batches.resize_with(self.batches(), Vec::new);
        for image in images.chunks_exact_mut(rows.pixels * columns.pixels) {
            for (batch, part) in
                (batches.iter_mut()).zip(image.chunks_mut(batch::<T>() * rows.pixels))
            {
                batch.push(part);
            }
        }
        batches
            .into_par_iter()
            .with_min_len(self.min_batches())
            .enumerate()
            .for_each_init(
                || self.buffers(),
                |buffers, (index, images)| {
                    let first = index * batch::<T>();
                    self.w_screens(plane, first, &mut buffers.phasors);
                    for (grid, image) in images.into_iter().enumerate() {
                        if self.layout.w_planes.is_some() {
                            self.add_screened(first, occupied_rows(grid), buffers, image);
                        } else {
                            self.add_pairs(first, occupied_rows(grid), buffers, image);
                        }
                    }
                },
            );
    }

    /// Adds a batch of image rows, starting at `first`, with the w-screen in the buffers.
    fn add_screened<'g>(
        &self,
        first: usize,
        grid: impl Iterator<Item = (usize, &'g [Complex<T>])>,
        buffers: &mut Buffers<T>,
        image: &mut [T],
    ) {
        let rows = &self.layout.rows;
        let sources = self.grid_columns(first);
        let lines = &mut buffers.lines[..image.len() / rows.pixels * rows.cells];
        lines.fill(Complex::ZERO);
        for (row, cells) in grid {
            for (line, &column) in lines.chunks_exact_mut(rows.cells).zip(&sources) {
                line[row] = cells[column];
            }
        }
        self.along_rows
            .process_with_scratch(lines, &mut buffers.scratch);
        for ((line, image), phasors) in lines
            .chunks_exact(rows.cells)
            .zip(image.chunks_exact_mut(rows.pixels))
            .zip(buffers.phasors.chunks_exact(rows.pixels))
        {
            let half = rows.pixels / 2;
            let (low, high) = image.split_at_mut(half);
            let phasors = phasors.split_at(half);
            dispatch!(self.level, _ => {
                add_real_product(low, &line[rows.cells - half..], phasors.0);
                add_real_product(high, line, phasors.1);
            });
        }
    }

    /// Adds a batch of image rows, starting at `first`, without a w-screen.
    ///
    /// Two real images fit into one complex transform.
    fn add_pairs<'g>(
        &self,
        first: usize,
        grid: impl Iterator<Item = (usize, &'g [Complex<T>])>,
        buffers: &mut Buffers<T>,
        image: &mut [T],
    ) {
        let rows = &self.layout.rows;
        let sources = self.grid_columns(first);
        let lines = &mut buffers.lines[..image.len() / (2 * rows.pixels) * rows.cells];
        lines.fill(Complex::ZERO);
        let half = T::from_f64_lossy(0.5);
        for (row, cells) in grid {
            // Taking the real part of an image symmetrises its grid.
            let mirrored = (rows.cells - row) % rows.cells;
            let pairs = sources.as_chunks::<2>().0;
            for (line, pair) in lines.chunks_exact_mut(rows.cells).zip(pairs) {
                let [a, b] = pair.map(|column| cells[column] * half);
                line[row] += a + times_i(b);
                line[mirrored] += a.conj() + times_i(b.conj());
            }
        }
        self.along_rows
            .process_with_scratch(lines, &mut buffers.scratch);
        for (line, image) in lines
            .chunks_exact(rows.cells)
            .zip(image.chunks_exact_mut(2 * rows.pixels))
        {
            let (a, b) = image.split_at_mut(rows.pixels);
            for (pixel, (a, b)) in a.iter_mut().zip(b).enumerate() {
                let value = line[rows.transform_index(pixel)];
                *a += value.re;
                *b += value.im;
            }
        }
    }

    /// Overwrites the occupied rows of `grids` with the transforms of `images`.
    pub(super) fn fill_from_images(
        &self,
        plane: usize,
        images: &[T],
        grids: &mut [Complex<T>],
        occupied: &[bool],
    ) {
        let Layout { rows, columns, .. } = self.layout;
        let bands: Vec<_> = (grids.chunks_exact_mut(rows.cells * columns.cells))
            .map(|grid| Chunks::new(grid, TILE * columns.cells))
            .collect();
        (0..self.batches())
            .into_par_iter()
            .with_min_len(self.min_batches())
            .for_each_init(
                || self.buffers(),
                |buffers, index| {
                    let first = index * batch::<T>();
                    self.w_screens(plane, first, &mut buffers.phasors);
                    let range = first * rows.pixels..(first + self.batch_len(first)) * rows.pixels;
                    for (image, bands) in
                        (images.chunks_exact(rows.pixels * columns.pixels)).zip(&bands)
                    {
                        let image = &image[range.clone()];
                        if self.layout.w_planes.is_some() {
                            self.read_screened(image, buffers);
                            self.scatter(first, &buffers.lines, occupied, bands);
                        } else {
                            self.read_pairs(image, buffers);
                            self.scatter_pairs(first, &buffers.lines, occupied, bands);
                        }
                    }
                },
            );
        drop(bands);
        let half = columns.pixels / 2;
        self.transform_rows(grids, occupied, |row| {
            row[half..columns.cells - half].fill(Complex::ZERO);
        });
    }

    /// Transforms a batch of image rows after applying the w-screen in the buffers.
    fn read_screened(&self, image: &[T], buffers: &mut Buffers<T>) {
        let rows = &self.layout.rows;
        let lines = &mut buffers.lines[..image.len() / rows.pixels * rows.cells];
        lines.fill(Complex::ZERO);
        for ((line, image), phasors) in lines
            .chunks_exact_mut(rows.cells)
            .zip(image.chunks_exact(rows.pixels))
            .zip(buffers.phasors.chunks_exact(rows.pixels))
        {
            let half = rows.pixels / 2;
            let (low, high) = image.split_at(half);
            let phasors = phasors.split_at(half);
            dispatch!(self.level, _ => {
                set_conjugate_product(&mut line[rows.cells - half..], low, phasors.0);
                set_conjugate_product(line, high, phasors.1);
            });
        }
        self.along_rows
            .process_with_scratch(lines, &mut buffers.scratch);
    }

    /// Transforms a batch of image rows without a w-screen, two at a time.
    fn read_pairs(&self, image: &[T], buffers: &mut Buffers<T>) {
        let rows = &self.layout.rows;
        let lines = &mut buffers.lines[..image.len() / (2 * rows.pixels) * rows.cells];
        lines.fill(Complex::ZERO);
        for (line, image) in lines
            .chunks_exact_mut(rows.cells)
            .zip(image.chunks_exact(2 * rows.pixels))
        {
            let (a, b) = image.split_at(rows.pixels);
            for (pixel, (&a, &b)) in a.iter().zip(b).enumerate() {
                line[rows.transform_index(pixel)] = Complex::new(a, b);
            }
        }
        self.along_rows
            .process_with_scratch(lines, &mut buffers.scratch);
    }

    /// Calls `write` with each occupied grid row and its index. The threads start at different rows, so
    /// that they rarely wait for each other.
    fn for_occupied_rows(
        &self,
        occupied: &[bool],
        bands: &Chunks<'_, Complex<T>>,
        mut write: impl FnMut(usize, &mut [Complex<T>]),
    ) {
        let used: Vec<_> = (occupied.chunks(TILE).enumerate())
            .filter(|(_, occupied)| occupied.contains(&true))
            .collect();
        let thread = rayon::current_thread_index().unwrap_or(0);
        let (last, first) = used.split_at(thread * used.len() / rayon::current_num_threads());
        for &(band, occupied) in first.iter().chain(last) {
            let mut grid = bands.lock(band);
            for (i, row) in grid
                .chunks_exact_mut(self.layout.columns.cells)
                .enumerate()
                .filter(|&(i, _)| occupied[i])
            {
                write(band * TILE + i, row);
            }
        }
    }

    /// Writes the results of [`Transform::read_screened`] to the grid.
    fn scatter(
        &self,
        first: usize,
        lines: &[Complex<T>],
        occupied: &[bool],
        bands: &Chunks<'_, Complex<T>>,
    ) {
        let targets = &self.grid_columns(first)[..self.batch_len(first)];
        self.for_occupied_rows(occupied, bands, |row, cells| {
            let lines = lines.chunks_exact(self.layout.rows.cells);
            for (line, &column) in lines.zip(targets) {
                cells[column] = line[row];
            }
        });
    }

    /// Writes the results of [`Transform::read_pairs`] to the grid.
    fn scatter_pairs(
        &self,
        first: usize,
        lines: &[Complex<T>],
        occupied: &[bool],
        bands: &Chunks<'_, Complex<T>>,
    ) {
        let rows = &self.layout.rows;
        let targets = &self.grid_columns(first)[..self.batch_len(first)];
        let half = T::from_f64_lossy(0.5);
        self.for_occupied_rows(occupied, bands, |row, cells| {
            let mirrored = (rows.cells - row) % rows.cells;
            let pairs = targets.as_chunks::<2>().0;
            for (line, &[a, b]) in lines.chunks_exact(rows.cells).zip(pairs) {
                let (value, mirror) = (line[row], line[mirrored].conj());
                cells[a] = (value + mirror) * half;
                cells[b] = times_i(mirror - value) * half;
            }
        });
    }

    /// Number of image rows in the batch that starts at `first`.
    fn batch_len(&self, first: usize) -> usize {
        batch::<T>().min(self.layout.columns.pixels - first)
    }

    /// Computes the w-screen of the batch of image rows that starts at `first`.
    fn w_screens(&self, plane: usize, first: usize, phasors: &mut [Complex<T>]) {
        let phasors = phasors.chunks_exact_mut(self.layout.rows.pixels);
        for (pixel, phasors) in (first..first + self.batch_len(first)).zip(phasors) {
            self.w_screen(plane, pixel, phasors);
        }
    }

    /// Computes `exp(−2πi w (n − 1))` along an image row, with the tilt and shift of the
    /// w-planes.
    fn w_screen(&self, plane: usize, column_pixel: usize, phasors: &mut [Complex<T>]) {
        let Some(planes) = self.layout.w_planes else {
            return;
        };
        let w = -planes.position(plane);
        let column = self.layout.columns.direction(column_pixel);
        let rows = &self.layout.rows;
        let half = rows.pixels / 2;
        let symmetric = rows.centre == 0.0;
        let distinct = if symmetric { half + 1 } else { rows.pixels };
        dispatch!(self.level, _ => {
            for (pixel, phasor) in phasors[..distinct].iter_mut().enumerate() {
                let screen = self.layout.screen(rows.direction(pixel), column, planes.shift);
                *phasor = T::phasor(w * screen);
            }
        });
        if symmetric {
            let (low, high) = phasors.split_at_mut(half);
            for (phasor, &mirrored) in high[1..].iter_mut().zip(low[1..].iter().rev()) {
                *phasor = mirrored;
            }
        }
    }
}

fn times_i<T: Real>(value: Complex<T>) -> Complex<T> {
    Complex::new(-value.im, value.re)
}

/// Adds the real part of `values × phasors` to `sums`.
#[inline(always)]
fn add_real_product<T: Real>(sums: &mut [T], values: &[Complex<T>], phasors: &[Complex<T>]) {
    for ((sum, value), phasor) in sums.iter_mut().zip(values).zip(phasors) {
        *sum += value.re * phasor.re - value.im * phasor.im;
    }
}

/// Sets `results` to `values × conj(phasors)`.
#[inline(always)]
fn set_conjugate_product<T: Real>(
    results: &mut [Complex<T>],
    values: &[T],
    phasors: &[Complex<T>],
) {
    for ((result, &value), phasor) in results.iter_mut().zip(values).zip(phasors) {
        *result = Complex::new(value * phasor.re, -value * phasor.im);
    }
}
