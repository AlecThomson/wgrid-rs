//! Prototype of w-towers and A-terms. It is not part of the library's interface.
//!
//! A block holds the visibilities that share a tile, a pair of A-terms and a tower of w-planes.
//! They are gridded onto the tile's planes like in the main gridder. Each plane is transformed to
//! a coarse image, multiplied by the phase that moves it to the centre of the tower, and summed.
//! The sum is multiplied by the A-terms, transformed back and added to the main grid. The main
//! grid needs only one plane per tower.
//!
//! A product in image space is a convolution of the grid, so subgrids have a margin around the
//! tile. The taper keeps that margin small. It vanishes at the edges of the coarse image, where
//! the other factors are not periodic, and is divided out of the final image.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use num_complex::{Complex, Complex64};
use rayon::prelude::*;
use rustfft::{Fft, FftDirection, FftPlanner};

use super::tile::{STRIDE, Sample, edge, slot_len};
use super::transform::Transform;
use super::{Engine, kernels, transposed};
use crate::correct::correct;
use crate::cost::smooth_at_least;
use crate::index::{Key, Span, TILE, tile_origin};
use crate::layout::{Axis, Layout, WPlanes};
use crate::real::Internal;
use crate::shared::Chunks;
use crate::{Error, Plan, Real};

/// A 2×2 matrix over the two feeds of a station.
pub type Matrix<T> = [[Complex<T>; 2]; 2];

/// Size of the images from which the margin is determined.
const PROBE: usize = 256;

/// The A-terms that apply to one row.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct RowATerms {
    /// Interval over which the A-terms are constant.
    pub slot: usize,
    /// The two stations that form the baseline.
    pub stations: [usize; 2],
}

/// Response of every station over the image.
#[derive(Debug, Clone, Copy)]
pub struct ATerms<'a, F> {
    /// Interval and stations of each row.
    pub rows: &'a [RowATerms],
    /// Returns the response for `(slot, station, [l, m])`, also around the image.
    pub response: F,
    /// Number of grid cells by which a pair of responses extends a visibility on each side.
    pub support: usize,
}

/// Identifies a block. The order is that of processing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Block {
    tower: usize,
    tile: [i32; 2],
    a_terms: RowATerms,
}

/// A [`Plan`] with everything needed to grid through subgrids.
pub struct SubgridPlan<'p, T> {
    engine: Engine<'p, T>,
    /// Like the layout of the engine, but with one w-plane per tower.
    towers: Layout,
    /// Number of consecutive w-planes on which the kernels of a tower may start.
    height: usize,
    entries: Vec<(Block, (Key, Span))>,
    responses: BTreeMap<[usize; 2], Vec<Matrix<T>>>,
    /// Edge length of the subgrids.
    size: usize,
    taper: Taper,
    /// Taper and phase of each plane in a tower, including the normalisation of the transforms.
    screens: Vec<Vec<Complex<T>>>,
    to_image: Arc<dyn Fft<T>>,
    to_grid: Arc<dyn Fft<T>>,
}

impl<'p, T: Real> SubgridPlan<'p, T> {
    /// Prepares subgrids whose towers have the given height in w-planes.
    ///
    /// Returns nothing if the plan has no visibilities.
    ///
    /// # Errors
    ///
    /// Fails if the subgrids would be too large.
    ///
    /// # Panics
    ///
    /// Panics if the number of A-term rows does not match the plan.
    pub fn new<F>(
        plan: &'p Plan<'_, T>,
        a_terms: &ATerms<'_, F>,
        height: usize,
        epsilon: f64,
    ) -> Result<Option<Self>, Error>
    where
        F: Fn(usize, usize, [f64; 2]) -> Matrix<f64> + Sync,
    {
        let Some(engine) = plan.cpu_engine() else {
            return Ok(None);
        };
        assert_eq!(
            a_terms.rows.len(),
            engine.visibilities.baselines.rows(),
            "A-term rows"
        );
        let layout = engine.layout;
        let planes = height + engine.depth - 1;
        let half_height = 0.5 * (planes - 1) as f64;
        let mut towers = *layout;
        towers.w_planes = layout.w_planes.map(|fine| WPlanes {
            first: fine.position(0) + half_height * fine.step,
            step: height as f64 * fine.step,
            count: (fine.count + 1 - engine.depth).div_ceil(height),
            shift: fine.shift,
        });

        let taper = Taper::new(layout, epsilon);
        let screen = |plane: usize, x: [f64; 2]| {
            let turns = layout.w_planes.map_or(0.0, |fine| {
                let [row, column] = [
                    direction(&layout.rows, x[0]),
                    direction(&layout.columns, x[1]),
                ];
                let w = (plane as f64 - half_height) * fine.step;
                -w * layout.screen(row, column, fine.shift)
            });
            f64::phasor(turns) * taper.evaluate(x[0]) * taper.evaluate(x[1])
        };
        let margin = spread(|x| screen(0, x), 0.5 * epsilon * taper.evaluate(taper.edge));
        if margin >= PROBE / 2 - 1 {
            return Err(Error::TooLarge("subgrids"));
        }
        let minimum = edge(layout.support) + 2 * (margin + a_terms.support);
        let size = 2 * smooth_at_least(minimum.div_ceil(2));
        let normalisation = ((size * size) as f64).recip();
        let screens = (0..planes)
            .map(|plane| {
                pixels(size)
                    .map(|x| screen(plane, x) * normalisation)
                    .map(|z| Complex::new(T::from_f64_lossy(z.re), T::from_f64_lossy(z.im)))
                    .collect()
            })
            .collect();

        let entries = Self::entries(&engine, a_terms.rows, height);
        let keys: BTreeSet<[usize; 2]> = entries
            .iter()
            .flat_map(|(block, _)| (block.a_terms.stations).map(|p| [block.a_terms.slot, p]))
            .collect();
        let responses = keys
            .into_par_iter()
            .map(|key| {
                let response = pixels(size).map(|x| {
                    let mut position = [0.0; 2];
                    position[layout.rows.coordinate] = direction(&layout.rows, x[0]);
                    position[layout.columns.coordinate] = direction(&layout.columns, x[1]);
                    (a_terms.response)(key[0], key[1], position).map(|row| {
                        row.map(|z| Complex::new(T::from_f64_lossy(z.re), T::from_f64_lossy(z.im)))
                    })
                });
                (key, response.collect())
            })
            .collect();
        let mut planner = FftPlanner::new();
        Ok(Some(Self {
            engine,
            towers,
            height,
            entries,
            responses,
            size,
            taper,
            screens,
            to_image: planner.plan_fft_inverse(size),
            to_grid: planner.plan_fft_forward(size),
        }))
    }

    /// Edge length of the subgrids.
    #[must_use]
    pub const fn size(&self) -> usize {
        self.size
    }

    /// Number of w-planes of the main grid.
    #[must_use]
    pub fn planes(&self) -> usize {
        self.towers.plane_count()
    }

    /// Sorts the visibilities by block.
    fn entries(
        engine: &Engine<'_, T>,
        rows: &[RowATerms],
        height: usize,
    ) -> Vec<(Block, (Key, Span))> {
        let mut entries: Vec<_> = (0..engine.layout.plane_count())
            .flat_map(|plane| engine.index.plane(plane).chunk_by(|a, b| a.0 == b.0))
            .flatten()
            .map(|&(key, span)| {
                let row = span.row as usize;
                let mut a_terms = rows[row];
                // The conjugate transpose of a visibility belongs to the reversed baseline.
                if engine
                    .layout
                    .frame(engine.visibilities.baselines.uvw(row))
                    .conjugate
                {
                    a_terms.stations.reverse();
                }
                let block = Block {
                    tower: key.plane as usize / height,
                    tile: key.tile,
                    a_terms,
                };
                (block, (key, span))
            })
            .collect();
        entries.par_sort_unstable();
        entries
    }

    /// Computes the dirty image from the elements XX, XY, YX and YY of the visibilities.
    ///
    /// The result holds the Hermitian part of the coherencies, as the images of XX, the real part
    /// of XY, the imaginary part of XY, and YY.
    #[must_use]
    pub fn grid(&self, visibilities: [&[Complex<T>]; 4]) -> [Vec<T>; 4] {
        let Layout { rows, columns, .. } = &self.towers;
        let transform = Transform::new(self.engine.level, &self.towers, FftDirection::Inverse);
        let mut images = [(); 4].map(|()| vec![T::ZERO; rows.pixels * columns.pixels]);
        let mut grids = [(); 4].map(|()| vec![Complex::ZERO; rows.cells * columns.cells]);
        for tower in self.entries.chunk_by(|a, b| a.0.tower == b.0.tower) {
            let bands = (grids.each_mut()).map(|grid| Chunks::new(grid, TILE * columns.cells));
            tower.par_chunk_by(|a, b| a.0 == b.0).for_each_init(
                || Buffers::new(self),
                |buffers, block| {
                    self.fill_stacks(block, &visibilities, buffers);
                    self.stacks_to_subgrids(&block[0].0, buffers);
                    self.add_to_grids(&block[0].0, buffers, &bands);
                },
            );
            drop(bands);
            let occupied = vec![true; rows.cells];
            for (grid, image) in grids.iter_mut().zip(&mut images) {
                transform.add_to_image(tower[0].0.tower, grid, &occupied, image);
                grid.fill(Complex::ZERO);
            }
        }
        images.map(|mut image| {
            self.correct(&mut image);
            if self.towers.is_transposed() {
                transposed(&image, rows.pixels)
            } else {
                image
            }
        })
    }

    /// Predicts the elements XX, XY, YX and YY of the visibilities.
    ///
    /// This is the adjoint of [`SubgridPlan::grid`] and takes images in the form it returns.
    #[must_use]
    pub fn degrid(&self, images: [&[T]; 4]) -> [Vec<Complex<T>>; 4] {
        let Layout { rows, columns, .. } = &self.towers;
        let transform = Transform::new(self.engine.level, &self.towers, FftDirection::Forward);
        let images = images.map(|image| {
            let mut image = if self.towers.is_transposed() {
                transposed(image, columns.pixels)
            } else {
                image.to_vec()
            };
            self.correct(&mut image);
            image
        });
        let count = self.engine.visibilities.baselines.visibilities();
        let mut visibilities = [(); 4].map(|()| vec![Complex::ZERO; count]);
        let sinks =
            (visibilities.each_mut()).map(|v| Chunks::new(v, crate::visibilities::OUTPUT_CHUNK));
        let mut grids = [(); 4].map(|()| vec![Complex::ZERO; rows.cells * columns.cells]);
        for tower in self.entries.chunk_by(|a, b| a.0.tower == b.0.tower) {
            let occupied = vec![true; rows.cells];
            for (grid, image) in grids.iter_mut().zip(&images) {
                transform.fill_from_image(tower[0].0.tower, image, grid, &occupied);
            }
            tower.par_chunk_by(|a, b| a.0 == b.0).for_each_init(
                || Buffers::new(self),
                |buffers, block| {
                    self.load_from_grids(&block[0].0, &grids, buffers);
                    self.subgrids_to_stacks(&block[0].0, buffers);
                    self.read_stacks(block, buffers, &sinks);
                },
            );
        }
        drop(sinks);
        visibilities
    }

    /// Grids the visibilities of a block onto the w-planes of its tile.
    fn fill_stacks(
        &self,
        block: &[(Block, (Key, Span))],
        visibilities: &[&[Complex<T>]; 4],
        buffers: &mut Buffers<T>,
    ) {
        for (element, stack) in buffers.stacks.iter_mut().enumerate() {
            stack.fill(T::ZERO);
            for (_, (key, span)) in block {
                let source = visibilities[self.source_element(element, span)];
                self.engine.prepare(
                    *span,
                    Some(&|run, values| values.copy_from_slice(&source[run.indices])),
                    &mut buffers.values,
                    &mut buffers.samples,
                );
                kernels::grid(
                    self.engine.level,
                    &self.engine.polynomials,
                    &buffers.samples,
                    0..self.engine.depth,
                    stack,
                    key.plane as usize % self.height,
                );
                buffers.samples.clear();
            }
        }
    }

    /// Reverses [`Self::fill_stacks`].
    fn read_stacks(
        &self,
        block: &[(Block, (Key, Span))],
        buffers: &mut Buffers<T>,
        sinks: &[Chunks<'_, Complex<T>>; 4],
    ) {
        for (element, stack) in buffers.stacks.iter().enumerate() {
            for (_, entry) in block {
                let (key, span) = entry;
                self.engine
                    .prepare(*span, None, &mut buffers.values, &mut buffers.samples);
                kernels::degrid(
                    self.engine.level,
                    &self.engine.polynomials,
                    &mut buffers.samples,
                    0..self.engine.depth,
                    stack,
                    key.plane as usize % self.height,
                );
                let sink = &sinks[self.source_element(element, span)];
                self.engine
                    .finish(std::slice::from_ref(entry), &buffers.samples, sink);
                buffers.samples.clear();
            }
        }
    }

    /// The element of a visibility that is gridded as `element`.
    ///
    /// The engine conjugates the visibilities of reversed baselines. This transposes them.
    fn source_element(&self, element: usize, span: &Span) -> usize {
        let uvw = self.engine.visibilities.baselines.uvw(span.row as usize);
        if self.engine.layout.frame(uvw).conjugate {
            [0, 2, 1, 3][element]
        } else {
            element
        }
    }

    /// Moves the w-planes of a tile to the centre of the tower and applies the A-terms.
    fn stacks_to_subgrids(&self, block: &Block, buffers: &mut Buffers<T>) {
        let margin = (self.size - edge(self.towers.support)) / 2;
        for (stack, subgrid) in buffers.stacks.iter().zip(&mut buffers.subgrids) {
            subgrid.fill(Complex::ZERO);
            let slots = stack.chunks_exact(slot_len(self.towers.support));
            for (slot, screen) in slots.zip(&self.screens) {
                let plane = &mut buffers.plane;
                plane.fill(Complex::ZERO);
                let rows = plane.chunks_exact_mut(self.size).skip(margin);
                for (cells, row) in slot.as_chunks::<STRIDE>().0.iter().zip(rows) {
                    let cells = cells.as_chunks::<2>().0[..edge(self.towers.support)].iter();
                    for (&[re, im], value) in cells.zip(&mut row[margin..]) {
                        *value = Complex::new(re, im);
                    }
                }
                transform_square(&*self.to_image, plane, &mut buffers.scratch);
                for ((sum, value), factor) in subgrid.iter_mut().zip(plane).zip(screen) {
                    *sum += *value * factor;
                }
            }
        }
        self.multiply_a_terms(block, &mut buffers.subgrids, |p, value, q| {
            product(product(adjoint(p), value), q)
        });
        for subgrid in &mut buffers.subgrids {
            transform_square(&*self.to_grid, subgrid, &mut buffers.scratch);
        }
    }

    /// Reverses [`Self::stacks_to_subgrids`].
    fn subgrids_to_stacks(&self, block: &Block, buffers: &mut Buffers<T>) {
        let margin = (self.size - edge(self.towers.support)) / 2;
        for subgrid in &mut buffers.subgrids {
            transform_square(&*self.to_image, subgrid, &mut buffers.scratch);
        }
        self.multiply_a_terms(block, &mut buffers.subgrids, |p, value, q| {
            product(product(p, value), adjoint(q))
        });
        for (stack, subgrid) in buffers.stacks.iter_mut().zip(&buffers.subgrids) {
            let slots = stack.chunks_exact_mut(slot_len(self.towers.support));
            for (slot, screen) in slots.zip(&self.screens) {
                let plane = &mut buffers.plane;
                for ((value, image), factor) in plane.iter_mut().zip(subgrid).zip(screen) {
                    *value = *image * factor.conj();
                }
                transform_square(&*self.to_grid, plane, &mut buffers.scratch);
                let rows = plane.chunks_exact(self.size).skip(margin);
                for (cells, row) in slot.as_chunks_mut::<STRIDE>().0.iter_mut().zip(rows) {
                    let cells = &mut cells.as_chunks_mut::<2>().0[..edge(self.towers.support)];
                    for (cell, value) in cells.iter_mut().zip(&row[margin..]) {
                        *cell = [value.re, value.im];
                    }
                }
            }
        }
    }

    /// Replaces each matrix of the subgrids by `f(first response, matrix, second response)`.
    fn multiply_a_terms(
        &self,
        block: &Block,
        [xx, xy, yx, yy]: &mut [Vec<Complex<T>>; 4],
        f: impl Fn(Matrix<T>, Matrix<T>, Matrix<T>) -> Matrix<T>,
    ) {
        let RowATerms { slot, stations } = block.a_terms;
        let [first, second] = stations.map(|station| &self.responses[&[slot, station]]);
        for (pixel, (&p, &q)) in first.iter().zip(second).enumerate() {
            let value = [[xx[pixel], xy[pixel]], [yx[pixel], yy[pixel]]];
            [[xx[pixel], xy[pixel]], [yx[pixel], yy[pixel]]] = f(p, value, q);
        }
    }

    /// Adds subgrids to the main grids.
    ///
    /// Only the Hermitian part of the image is wanted. Its four components are real, so each can
    /// be the real part of the transform of one grid, as without polarisation.
    fn add_to_grids(
        &self,
        block: &Block,
        buffers: &Buffers<T>,
        grids: &[Chunks<'_, Complex<T>>; 4],
    ) {
        let half = T::from_f64_lossy(0.5);
        let [xx, xy, yx, yy] = &buffers.subgrids;
        self.for_each_row(block, |start, band, row, columns| {
            let mut locked = grids.each_ref().map(|grid| grid.lock(band));
            for (cell, column) in (start..).zip(columns) {
                let (sum, difference) = (xy[cell] + yx[cell], xy[cell] - yx[cell]);
                let components = [
                    xx[cell],
                    sum * half,
                    Complex::new(difference.im, -difference.re) * half,
                    yy[cell],
                ];
                for (grid, component) in locked.iter_mut().zip(components) {
                    grid[row * self.towers.columns.cells + column] += component;
                }
            }
        });
    }

    /// Reverses [`Self::add_to_grids`].
    fn load_from_grids(
        &self,
        block: &Block,
        grids: &[Vec<Complex<T>>; 4],
        buffers: &mut Buffers<T>,
    ) {
        let [xx, xy, yx, yy] = &mut buffers.subgrids;
        self.for_each_row(block, |start, band, row, columns| {
            for (cell, column) in (start..).zip(columns) {
                let index = (band * TILE + row) * self.towers.columns.cells + column;
                let [a, re, im, b] = grids.each_ref().map(|grid| grid[index]);
                let rotated = Complex::new(-im.im, im.re);
                xx[cell] = a;
                xy[cell] = re + rotated;
                yx[cell] = re - rotated;
                yy[cell] = b;
            }
        });
    }

    /// Calls `f` for each row of a subgrid with the index of its first cell, the band of the main
    /// grid it belongs to, the row within that band, and the columns.
    fn for_each_row(
        &self,
        block: &Block,
        mut f: impl FnMut(usize, usize, usize, &mut dyn Iterator<Item = usize>),
    ) {
        let margin = (self.size - edge(self.towers.support)) / 2;
        let cells = [self.towers.rows.cells, self.towers.columns.cells];
        let origin: [usize; 2] = std::array::from_fn(|axis| {
            tile_origin(block.tile[axis], cells[axis]) + cells[axis] * margin.div_ceil(cells[axis])
                - margin
        });
        for row in 0..self.size {
            let target = (origin[0] + row) % cells[0];
            let mut columns = (0..self.size).map(|column| (origin[1] + column) % cells[1]);
            f(row * self.size, target / TILE, target % TILE, &mut columns);
        }
    }

    /// Undoes the kernel and the taper.
    fn correct(&self, image: &mut [T]) {
        let Layout { rows, columns, .. } = &self.towers;
        correct(self.engine.layout, self.engine.kernel, image);
        image
            .par_chunks_exact_mut(rows.pixels)
            .enumerate()
            .for_each(|(column, image)| {
                let along_columns = self.taper.evaluate(columns.offset(column));
                for (row, value) in image.iter_mut().enumerate() {
                    let taper = along_columns * self.taper.evaluate(rows.offset(row));
                    *value *= T::from_f64_lossy(taper.recip());
                }
            });
    }
}

/// Buffers of one thread. Arrays hold one item per element of a visibility.
struct Buffers<T> {
    values: Vec<Complex<T>>,
    samples: Vec<Sample<T>>,
    /// The w-planes of a tile.
    stacks: [Vec<T>; 4],
    subgrids: [Vec<Complex<T>>; 4],
    plane: Vec<Complex<T>>,
    scratch: Vec<Complex<T>>,
}

impl<T: Real> Buffers<T> {
    fn new(plan: &SubgridPlan<'_, T>) -> Self {
        let stack = plan.screens.len() * slot_len(plan.towers.support);
        let area = plan.size * plan.size;
        let scratch =
            (plan.to_image.get_inplace_scratch_len()).max(plan.to_grid.get_inplace_scratch_len());
        Self {
            values: Vec::new(),
            samples: Vec::new(),
            stacks: [(); 4].map(|()| vec![T::ZERO; stack]),
            subgrids: [(); 4].map(|()| vec![Complex::ZERO; area]),
            plane: vec![Complex::ZERO; area],
            scratch: vec![Complex::ZERO; scratch],
        }
    }
}

/// The function `exp(β (√(1 − 4x²) − 1))` on `[−1/2, 1/2]`, the extent of a coarse image.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Taper {
    beta: f64,
    /// Coordinate of the image edge.
    pub(crate) edge: f64,
}

impl Taper {
    pub(crate) fn new(layout: &Layout, epsilon: f64) -> Self {
        let edge = [layout.rows, layout.columns]
            .map(|axis| 0.5 * axis.pixels as f64 / axis.cells as f64)
            .into_iter()
            .fold(0.0, f64::max);
        // The transform falls to exp(−β) of its peak. The final division amplifies this by the
        // inverse of the taper, so their ratio has to reach epsilon.
        let beta = -(0.2 * epsilon).ln() / (1.0 - 4.0 * edge * edge).sqrt();
        Self { beta, edge }
    }

    pub(crate) fn evaluate(&self, x: f64) -> f64 {
        let base = (1.0 - 4.0 * x * x).max(0.0);
        (self.beta * (base.sqrt() - 1.0)).exp()
    }
}

/// Smallest number of cells around zero that hold the transform of `f`, except for a part with a
/// root mean square of `tolerance` in image space.
pub(crate) fn spread(f: impl Fn([f64; 2]) -> Complex64, tolerance: f64) -> usize {
    let mut values: Vec<Complex64> = pixels(PROBE).map(f).collect();
    let fft = FftPlanner::new().plan_fft_forward(PROBE);
    let mut scratch = vec![Complex64::ZERO; fft.get_inplace_scratch_len()];
    transform_square(&*fft, &mut values, &mut scratch);
    let mut power = [0.0; PROBE / 2 + 1];
    for (index, value) in values.iter().enumerate() {
        let distance = [index / PROBE, index % PROBE].map(|i| i.min(PROBE - i));
        power[distance[0].max(distance[1])] += value.norm_sqr();
    }
    let limit = (tolerance * (PROBE * PROBE) as f64).powi(2);
    let mut outside = 0.0;
    power
        .iter()
        .rposition(|power| {
            outside += power;
            outside > limit
        })
        .unwrap_or(0)
}

/// Coordinates of the pixels of a coarse image, in units of its extent and in the order of the
/// transform.
fn pixels(size: usize) -> impl Iterator<Item = [f64; 2]> {
    let coordinate = move |i: usize| {
        let x = i as f64 / size as f64;
        if 2 * i < size { x } else { x - 1.0 }
    };
    (0..size * size).map(move |index| [index / size, index % size].map(coordinate))
}

/// Direction cosine at a coordinate in units of the grid's extent.
pub(crate) fn direction(axis: &Axis, x: f64) -> f64 {
    axis.centre + x * axis.cells as f64 * axis.pixel_size
}

/// Transforms a square array along both axes.
fn transform_square<T: Real>(
    fft: &dyn Fft<T>,
    values: &mut [Complex<T>],
    scratch: &mut [Complex<T>],
) {
    let size = fft.len();
    for _ in 0..2 {
        fft.process_with_scratch(values, scratch);
        for row in 0..size {
            for column in 0..row {
                values.swap(row * size + column, column * size + row);
            }
        }
    }
}

fn adjoint<T: Real>([[a, b], [c, d]]: Matrix<T>) -> Matrix<T> {
    [[a.conj(), c.conj()], [b.conj(), d.conj()]]
}

fn product<T: Real>(a: Matrix<T>, b: Matrix<T>) -> Matrix<T> {
    a.map(|row| std::array::from_fn(|j| row[0] * b[0][j] + row[1] * b[1][j]))
}
