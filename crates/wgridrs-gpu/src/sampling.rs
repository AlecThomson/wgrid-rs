//! Moving visibilities onto the grid of a w-plane, and reading them from it.
//!
//! The visibilities are sorted into tiles, and those of a tile split into chunks. A workgroup
//! collects a chunk in shared memory and adds it to the grid with atomics. Each unit owns the cells
//! with one residue modulo the support of the kernel. A visibility covers exactly one of them, so
//! the units need no synchronisation.
//!
//! Devices that cannot add to floating-point numbers atomically exchange their bits instead.

use std::marker::PhantomData;

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::arithmetic::{Pair, wrap};
use crate::device::{Device, Real, UNITS, to_u32, workgroups};
use crate::stack::{Batch, Shape};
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
#[derive(Debug, Clone, Copy)]
pub struct Samples<'a, T> {
    /// Coordinates at which to evaluate the kernel's polynomials along rows, columns and w. The
    /// last entry is the first cell under the kernel, counted along the rows of the tile.
    pub positions: &'a [[T; 4]],
    /// Zero if absent.
    pub values: Option<&'a [Complex<T>]>,
    /// These cover all visibilities.
    pub chunks: &'a [Chunk],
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

/// Coefficients of the kernel's polynomials.
#[derive(Debug, Clone)]
pub(crate) struct Coefficients {
    kernel: Kernel,
    buffer: Handle,
    /// Whether the device has an instruction for [`Native`].
    native: bool,
}

impl Coefficients {
    /// Expects the polynomial of each cell under the kernel, by descending order.
    pub(crate) fn new<T: Real>(device: &Device, polynomials: &[Vec<T>], deep: bool) -> Self {
        let support = polynomials.len();
        let groups = polynomials[0].len().div_ceil(4);
        let zero = T::narrow(0.0);
        let padded: Vec<T> = polynomials
            .iter()
            .flat_map(|terms| {
                let padding = std::iter::repeat_n(zero, 4 * groups - terms.len());
                padding.chain(terms.iter().copied())
            })
            .collect();
        Self {
            kernel: Kernel {
                support,
                groups,
                blocks: (TILE + support - 1).div_ceil(support),
                deep,
            },
            buffer: device.upload(&padded),
            native: device.adds_atomically::<T>(),
        }
    }

    /// Bytes of memory that a workgroup shares.
    pub(crate) const fn shared_memory<T>(support: usize) -> usize {
        let edge = (TILE + support - 1).div_ceil(support) * support;
        edge * edge * 2 * size_of::<T>()
    }

    /// Adds visibilities to `grid`. `depth` counts the planes from the first of the batch.
    pub(crate) fn grid<T: Real>(
        &self,
        device: &Device,
        shape: &Shape,
        batch: &Batch,
        depth: usize,
        grid: &Handle,
    ) {
        if self.native {
            self.collect::<T, Native<T>>(device, shape, batch, depth, grid);
        } else {
            self.collect::<T, Exchange<T::Turns>>(device, shape, batch, depth, grid);
        }
    }

    fn collect<T: Real, A: Accumulate>(
        &self,
        device: &Device,
        shape: &Shape,
        batch: &Batch,
        depth: usize,
        grid: &Handle,
    ) {
        let Kernel {
            support, groups, ..
        } = self.kernel;
        // SAFETY: The buffers have these lengths. The kernel only accesses the visibilities of its
        // chunk, and cells below the size of the grid along both axes.
        unsafe {
            collect::launch_unchecked::<T, A>(
                &device.client,
                workgroups(batch.chunks),
                CubeDim::new_1d(to_u32(support * support)),
                BufferArg::from_raw_parts(batch.starts.clone(), batch.chunks + 1),
                BufferArg::from_raw_parts(batch.origins.clone(), batch.chunks),
                BufferArg::from_raw_parts(batch.positions.clone(), batch.count),
                BufferArg::from_raw_parts(batch.values.clone(), batch.count),
                BufferArg::from_raw_parts(self.buffer.clone(), support * groups),
                BufferArg::from_raw_parts(grid.clone(), 2 * shape.cells[0] * shape.cells[1]),
                batch.chunks,
                shape.cells[0],
                shape.cells[1],
                depth,
                self.kernel,
            );
        }
    }

    /// Adds what the visibilities read from `grid` to their values.
    pub(crate) fn degrid<T: Real>(
        &self,
        device: &Device,
        shape: &Shape,
        batch: &Batch,
        depth: usize,
        grid: &Handle,
    ) {
        let Kernel {
            support, groups, ..
        } = self.kernel;
        // SAFETY: As above.
        unsafe {
            interpolate::launch_unchecked::<T>(
                &device.client,
                workgroups(batch.chunks),
                CubeDim::new_1d(to_u32(UNITS)),
                BufferArg::from_raw_parts(batch.starts.clone(), batch.chunks + 1),
                BufferArg::from_raw_parts(batch.origins.clone(), batch.chunks),
                BufferArg::from_raw_parts(batch.positions.clone(), batch.count),
                BufferArg::from_raw_parts(batch.values.clone(), batch.count),
                BufferArg::from_raw_parts(self.buffer.clone(), support * groups),
                BufferArg::from_raw_parts(grid.clone(), shape.cells[0] * shape.cells[1]),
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
trait Accumulate: Send + Sync + 'static {
    /// How the device stores a number.
    type Cell: Scalar;

    fn add<F: Float>(cell: &Atomic<Self::Cell>, value: F);
}

/// Adds with one instruction.
struct Native<T>(PhantomData<T>);

#[cube]
impl<T: Float> Accumulate for Native<T> {
    type Cell = T;

    fn add<F: Float>(cell: &Atomic<T>, value: F) {
        cell.fetch_add(T::cast_from(value));
    }
}

/// Exchanges the bits until no other workgroup has changed them in the meantime.
struct Exchange<I>(PhantomData<I>);

#[cube]
impl<I: Int> Accumulate for Exchange<I> {
    type Cell = I;

    fn add<F: Float>(cell: &Atomic<I>, value: F) {
        let mut expected = cell.load();
        loop {
            let sum = F::reinterpret(expected) + value;
            let found = cell.compare_exchange_weak(expected, I::reinterpret(sum));
            if found == expected {
                break;
            }
            expected = found;
        }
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

/// The kernel along w, which is the same for all cells of a visibility.
#[cube]
fn along_w<F: Float>(
    coefficients: &[Vector<F, Const<4>>],
    depth: usize,
    x: F,
    #[comptime] kernel: Kernel,
) -> F {
    if comptime!(kernel.deep) {
        evaluate::<F>(coefficients, depth, x, comptime!(kernel.groups))
    } else {
        F::new(1.0_f32)
    }
}

#[cube]
fn chunk() -> usize {
    CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize
}

#[expect(
    clippy::too_many_arguments,
    reason = "a kernel gets its data as separate arguments"
)]
#[cube(launch_unchecked)]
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
    let chunk = chunk();
    if chunk >= chunks {
        terminate!();
    }
    let support = comptime!(to_u32(kernel.support));
    let blocks = comptime!(to_u32(kernel.blocks));
    let groups = comptime!(kernel.groups);
    let (own_row, own_column) = (UNIT_POS / support, UNIT_POS % support);
    let mut cells = Shared::<[Pair<F>]>::new_slice(comptime!(
        (kernel.support * kernel.blocks) * (kernel.support * kernel.blocks)
    ));
    let own = (UNIT_POS * blocks * blocks) as usize;
    for block in 0..comptime!(kernel.blocks * kernel.blocks) {
        cells[own + block] = Vector::new(F::new(0.0_f32));
    }

    for i in starts[chunk]..starts[chunk + 1] {
        let position = positions[i as usize];
        let first = u32::cast_from(position.extract(3usize));
        let (row, column) = (first / EDGE, first % EDGE);
        // The cell of this unit among those that the visibility covers.
        let a = (own_row + support - row % support) % support;
        let b = (own_column + support - column % support) % support;
        let weight = evaluate::<F>(coefficients, a as usize, position.extract(0usize), groups)
            * evaluate::<F>(coefficients, b as usize, position.extract(1usize), groups)
            * along_w::<F>(coefficients, depth, position.extract(2usize), kernel);
        let block = ((row + a) / support * blocks + (column + b) / support) as usize;
        cells[own + block] += values[i as usize] * Vector::new(weight);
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
#[cube(launch_unchecked)]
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
    let chunk = chunk();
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
        let weight = along_w::<F>(coefficients, depth, position.extract(2usize), kernel);
        values[i as usize] += sum * Vector::new(weight);
        i += CUBE_DIM;
    }
}
