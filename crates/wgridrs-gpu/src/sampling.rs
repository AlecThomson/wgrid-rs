//! Moving visibilities onto the grid of a w-plane, and reading them from it.
//!
//! The visibilities are sorted into tiles, and those of a tile split into chunks. A workgroup
//! collects a chunk in shared memory and adds it to the grid with atomics. Each unit owns the cells
//! with one residue modulo the support of the kernel. A visibility covers exactly one of them, so
//! the units can add to their cells without synchronisation. They work on a few visibilities at a
//! time, for which they first share the evaluation of the kernel's polynomials.
//!
//! Devices that cannot add to floating-point numbers atomically exchange their bits instead.

use std::marker::PhantomData;

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::arithmetic::{Pair, wrap};
use crate::device::{Device, Real, Staging, UNITS, group, to_u32, workgroups};
use crate::stack::{Batch, Stack};
use num_complex::Complex;

/// Edge length, in cells, of the tiles that visibilities are sorted into.
pub const TILE: usize = EDGE as usize;
const EDGE: u32 = 32;

/// Largest number of visibilities in a [`Chunk`].
///
/// It also bounds the rounding error in single precision, which grows with the number of values
/// that are added one after the other.
pub const MAX_CHUNK: usize = 1024;

/// Consecutive visibilities whose kernels start in the same tile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Chunk {
    /// Index of the first visibility.
    pub start: u32,
    /// First row and column of the tile.
    pub origin: [u32; 2],
}

/// Visibilities that share their first w-plane.
#[derive(Debug)]
pub struct Samples<T> {
    /// Coordinates at which to evaluate the kernel's polynomials along rows, columns and w. The
    /// last entry is the first cell under the kernel, counted along the rows of the tile.
    pub positions: Staging<[T; 4]>,
    /// Zero if absent.
    pub values: Option<Staging<Complex<T>>>,
    /// These cover all visibilities.
    pub chunks: Vec<Chunk>,
}

/// Shape of a kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Kernel {
    support: usize,
    /// Number of coefficients of each polynomial, in groups of four.
    groups: usize,
    /// Number of blocks of `support` cells that cover a tile and its margin.
    blocks: usize,
    /// Whether to apply the kernel along w.
    deep: bool,
}

impl Kernel {
    /// Number of units that collect a chunk.
    const fn units(&self) -> usize {
        self.support * self.support
    }

    /// Number of cells that a workgroup collects.
    const fn cells(&self) -> usize {
        self.units() * self.blocks * self.blocks
    }

    /// Number of polynomials to evaluate for each visibility.
    const fn weights(&self) -> usize {
        2 * self.support + self.deep as usize
    }

    /// Number of visibilities to work on at a time, such that each unit evaluates one polynomial.
    const fn visibilities(&self) -> usize {
        self.units() / self.weights()
    }

    const fn new(support: usize, terms: usize, deep: bool) -> Self {
        assert!(support >= 3, "a unit for each polynomial");
        Self {
            support,
            groups: terms.div_ceil(4),
            blocks: (TILE + support - 1).div_ceil(support),
            deep,
        }
    }
}

/// Convolves visibilities with a kernel to put them on the grid, and to read them from it.
#[derive(Debug, Clone)]
pub struct Convolution {
    kernel: Kernel,
    /// Coefficients of the kernel's polynomials.
    coefficients: Handle,
    /// Whether the device has an instruction for [`Native`].
    native: bool,
}

impl Convolution {
    /// Expects the polynomial of each cell under the kernel, by descending order, and whether the
    /// kernel also applies along w.
    ///
    /// # Panics
    ///
    /// Panics if there are fewer than three polynomials.
    #[must_use]
    pub fn new<T: Real>(device: &Device, polynomials: &[Vec<T>], deep: bool) -> Self {
        let support = polynomials.len();
        let kernel = Kernel::new(support, polynomials[0].len(), deep);
        let zero = T::narrow(0.0);
        let padded: Vec<T> = polynomials
            .iter()
            .flat_map(|terms| {
                let padding = std::iter::repeat_n(zero, 4 * kernel.groups - terms.len());
                padding.chain(terms.iter().copied())
            })
            .collect();
        Self {
            kernel,
            coefficients: device.upload(padded),
            native: device.adds_atomically::<T>(),
        }
    }

    /// Bytes of memory that a workgroup shares, for [`Stack::check`].
    #[must_use]
    pub const fn shared_memory<T>(support: usize) -> usize {
        let kernel = Kernel::new(support, 0, true);
        (2 * kernel.cells() + kernel.units()) * size_of::<T>()
    }

    /// Adds visibilities to the grid. `depth` counts the planes from the first of the batch.
    pub fn grid<T: Real>(&self, stack: &Stack, batch: &Batch, depth: usize) {
        if self.native {
            self.collect::<T, Native<T>>(stack, batch, depth);
        } else {
            self.collect::<T, Exchange<T::Turns>>(stack, batch, depth);
        }
    }

    fn collect<T: Real, A: Accumulate>(&self, stack: &Stack, batch: &Batch, depth: usize) {
        let shape = &stack.shape;
        let Kernel {
            support, groups, ..
        } = self.kernel;
        // SAFETY: The buffers have these lengths. The kernel only accesses the visibilities of its
        // chunk, and cells below the size of the grid along both axes.
        unsafe {
            collect::launch_unchecked::<T, A>(
                &stack.device.client,
                workgroups(batch.chunks),
                CubeDim::new_1d(to_u32(self.kernel.units())),
                shape.addresses(),
                BufferArg::from_raw_parts(batch.starts.clone(), batch.chunks + 1),
                BufferArg::from_raw_parts(batch.origins.clone(), batch.chunks),
                BufferArg::from_raw_parts(batch.positions.clone(), batch.count),
                BufferArg::from_raw_parts(batch.values.clone(), batch.count),
                BufferArg::from_raw_parts(self.coefficients.clone(), support * groups),
                BufferArg::from_raw_parts(
                    stack.grids[0].clone(),
                    2 * shape.cells[0] * shape.cells[1],
                ),
                batch.chunks,
                shape.cells[0],
                shape.cells[1],
                depth,
                self.kernel,
            );
        }
    }

    /// Adds what the visibilities read from the grid to their values.
    pub fn degrid<T: Real>(&self, stack: &Stack, batch: &Batch, depth: usize) {
        let shape = &stack.shape;
        let Kernel {
            support, groups, ..
        } = self.kernel;
        // SAFETY: As above.
        unsafe {
            interpolate::launch_unchecked::<T>(
                &stack.device.client,
                workgroups(batch.chunks),
                CubeDim::new_1d(to_u32(UNITS)),
                shape.addresses(),
                BufferArg::from_raw_parts(batch.starts.clone(), batch.chunks + 1),
                BufferArg::from_raw_parts(batch.origins.clone(), batch.chunks),
                BufferArg::from_raw_parts(batch.positions.clone(), batch.count),
                BufferArg::from_raw_parts(batch.values.clone(), batch.count),
                BufferArg::from_raw_parts(self.coefficients.clone(), support * groups),
                BufferArg::from_raw_parts(stack.grids[0].clone(), shape.cells[0] * shape.cells[1]),
                batch.chunks,
                shape.cells[0],
                shape.cells[1],
                depth,
                self.kernel,
            );
        }
    }
}

/// Adds to numbers that several workgroups share.
#[cube]
pub(crate) trait Accumulate: Send + Sync + 'static {
    /// How the device stores a number.
    type Cell: Scalar;

    /// Returns the number before the addition.
    fn add<F: Float>(cell: &Atomic<Self::Cell>, value: F) -> F;
}

/// Adds with one instruction.
pub(crate) struct Native<T>(PhantomData<T>);

#[cube]
impl<T: Float> Accumulate for Native<T> {
    type Cell = T;

    fn add<F: Float>(cell: &Atomic<T>, value: F) -> F {
        F::cast_from(cell.fetch_add(T::cast_from(value)))
    }
}

/// Exchanges the bits until no other workgroup has changed them in the meantime.
pub(crate) struct Exchange<I>(PhantomData<I>);

#[cube]
impl<I: Int> Accumulate for Exchange<I> {
    type Cell = I;

    fn add<F: Float>(cell: &Atomic<I>, value: F) -> F {
        let mut expected = cell.load();
        loop {
            let sum = F::reinterpret(expected) + value;
            let found = cell.compare_exchange_weak(expected, I::reinterpret(sum));
            if found == expected {
                break;
            }
            expected = found;
        }
        F::reinterpret(expected)
    }
}

/// The kernel in one of the cells under it.
#[cube]
fn evaluate<F: Float>(
    coefficients: &[Vector<F, Const<4>>],
    cell: usize,
    x: F,
    #[comptime] groups: usize,
) -> F {
    let mut sum = F::new(0.0_f32);
    #[unroll]
    for group in 0..groups {
        let terms = coefficients[cell * groups + group];
        #[unroll]
        for term in 0..4usize {
            sum = sum * x + terms.extract(term);
        }
    }
    sum
}

#[expect(
    clippy::too_many_arguments,
    reason = "a kernel gets its data as separate arguments"
)]
#[cube(launch_unchecked, address_type = "dynamic")]
fn collect<F: Float, A: Accumulate>(
    starts: &[u32],
    origins: &[Vector<u32, Const<2>>],
    positions: &[Vector<F, Const<4>>],
    values: &[Pair<F>],
    coefficients: &[Vector<F, Const<4>>],
    grid: &[Atomic<A::Cell>],
    chunks: usize,
    rows: usize,
    columns: usize,
    depth: usize,
    #[comptime] kernel: Kernel,
) {
    let chunk = group();
    if chunk >= chunks {
        terminate!();
    }
    let support = comptime!(to_u32(kernel.support));
    let blocks = comptime!(to_u32(kernel.blocks));
    let groups = comptime!(kernel.groups);
    let (own_row, own_column) = (UNIT_POS / support, UNIT_POS % support);
    let mut cells = Shared::<[Pair<F>]>::new_slice(comptime!(kernel.cells()));
    let mut weights = Shared::<[F]>::new_slice(comptime!(kernel.units()));
    let own = (UNIT_POS * blocks * blocks) as usize;
    for block in 0..comptime!(kernel.blocks * kernel.blocks) {
        cells[own + block] = Vector::new(F::new(0.0_f32));
    }

    let count = comptime!(to_u32(kernel.weights()));
    let (own_visibility, own_weight) = (UNIT_POS / count, UNIT_POS % count);
    let (axis, cell) = (own_weight / support, own_weight % support);
    let cell = select(axis == 2, depth, cell as usize);
    let mut first = starts[chunk];
    let end = starts[chunk + 1];
    while first < end {
        let i = first + own_visibility;
        if own_visibility < comptime!(to_u32(kernel.visibilities())) && i < end {
            let position = positions[i as usize];
            let (row, column) = (position.extract(0usize), position.extract(1usize));
            let x = select(
                axis == 0,
                row,
                select(axis == 1, column, position.extract(2usize)),
            );
            weights[UNIT_POS as usize] = evaluate::<F>(coefficients, cell, x, groups);
        }
        sync_cube();
        #[unroll]
        for j in 0..comptime!(to_u32(kernel.visibilities())) {
            let i = first + j;
            if i < end {
                let cell = u32::cast_from(positions[i as usize].extract(3usize));
                let (row, column) = (cell / EDGE, cell % EDGE);
                // The cell of this unit among those that the visibility covers.
                let a = (own_row + support - row % support) % support;
                let b = (own_column + support - column % support) % support;
                let start = j * count;
                let mut weight =
                    weights[(start + a) as usize] * weights[(start + support + b) as usize];
                if comptime!(kernel.deep) {
                    weight *= weights[(start + 2 * support) as usize];
                }
                let block = ((row + a) / support * blocks + (column + b) / support) as usize;
                cells[own + block] += values[i as usize] * Vector::new(weight);
            }
        }
        sync_cube();
        first += comptime!(to_u32(kernel.visibilities()));
    }

    let origin = origins[chunk];
    for block in 0..blocks * blocks {
        let row = origin.extract(0usize) + block / blocks * support + own_row;
        let column = origin.extract(1usize) + block % blocks * support + own_column;
        let sum = cells[own + block as usize];
        let cell = 2 * (wrap(row as usize, rows) * columns + wrap(column as usize, columns));
        A::add::<F>(&grid[cell], sum.extract(0usize));
        A::add::<F>(&grid[cell + 1], sum.extract(1usize));
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "a kernel gets its data as separate arguments"
)]
#[cube(launch_unchecked, address_type = "dynamic")]
fn interpolate<F: Float>(
    starts: &[u32],
    origins: &[Vector<u32, Const<2>>],
    positions: &[Vector<F, Const<4>>],
    values: &mut [Pair<F>],
    coefficients: &[Vector<F, Const<4>>],
    grid: &[Pair<F>],
    chunks: usize,
    rows: usize,
    columns: usize,
    depth: usize,
    #[comptime] kernel: Kernel,
) {
    let chunk = group();
    if chunk >= chunks {
        terminate!();
    }
    let support = comptime!(kernel.support);
    let groups = comptime!(kernel.groups);
    let origin = origins[chunk];
    let mut i = starts[chunk] + UNIT_POS;
    while i < starts[chunk + 1] {
        let position = positions[i as usize];
        let first = u32::cast_from(position.extract(3usize));
        let row = (origin.extract(0usize) + first / EDGE) as usize;
        let column = (origin.extract(1usize) + first % EDGE) as usize;
        let mut along_row = Array::<F>::new(support);
        #[unroll]
        for b in 0..support {
            along_row[b] = evaluate::<F>(coefficients, b, position.extract(1usize), groups);
        }
        let mut sum = Pair::<F>::new(F::new(0.0_f32));
        for a in 0..support {
            let start = wrap(row + a, rows) * columns;
            let mut partial = Pair::<F>::new(F::new(0.0_f32));
            #[unroll]
            for b in 0..support {
                partial += grid[start + wrap(column + b, columns)] * Vector::new(along_row[b]);
            }
            let weight = evaluate::<F>(coefficients, a, position.extract(0usize), groups);
            sum += partial * Vector::new(weight);
        }
        if comptime!(kernel.deep) {
            let weight = evaluate::<F>(coefficients, depth, position.extract(2usize), groups);
            sum *= Vector::new(weight);
        }
        values[i as usize] += sum;
        i += CUBE_DIM;
    }
}
