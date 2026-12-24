//! Gridding and degridding of one w-plane.
//!
//! The visibilities are sorted into tiles, and those of a tile split into chunks. A workgroup
//! collects a chunk in shared memory and adds it to the grid with atomics. Each unit owns the
//! cells with one residue modulo the kernel width. A visibility covers exactly one of them, so
//! the units need no synchronisation.

use std::f32::consts::LN_2;

use cubecl::client::Client;
use cubecl::features::AtomicUsage;
use cubecl::prelude::*;
use cubecl::server::Handle;
#[cfg(test)]
use num_complex::Complex;

use crate::device::{Real, UNITS, upload, workgroups};

/// Width of the kernel. With 1.5 × oversampling, the error is about 10⁻⁵.
pub(crate) const SUPPORT: usize = 8;
const SHAPE: f32 = 1.92 * SUPPORT as f32;
const TILE: usize = 32;
const PADDED: usize = TILE + SUPPORT;
const BLOCKS: usize = PADDED / SUPPORT;

/// Visibilities, sorted by tile, on the device.
#[derive(Debug, Clone)]
pub(crate) struct Samples {
    size: usize,
    count: usize,
    chunks: usize,
    /// First visibility of each chunk, and the end of the last.
    starts: Handle,
    /// First cell along u and v of the tile of each chunk.
    origins: Handle,
    /// Offsets from the tile in cells, and from the w-plane as a fraction of half the support.
    offsets: Handle,
}

/// Position of a visibility in cells, and its distance from the w-plane.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Position {
    pub(crate) u: f64,
    pub(crate) v: f64,
    pub(crate) w: f32,
}

/// Order of the visibilities by tile.
pub(crate) fn order(positions: &[Position], size: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..positions.len()).collect();
    order.sort_by_cached_key(|&i| tile(&positions[i], size));
    order
}

fn first(x: f64, size: usize) -> usize {
    (x - SUPPORT as f64 / 2.0).ceil().rem_euclid(size as f64) as usize
}

fn tile(position: &Position, size: usize) -> [u32; 2] {
    [position.u, position.v].map(|x| (first(x, size) / TILE) as u32)
}

impl Samples {
    /// Needs `positions` in the order from [`order`].
    pub(crate) fn new(client: &Client, positions: &[Position], size: usize, chunk: usize) -> Self {
        let mut starts = Vec::new();
        let mut origins = Vec::new();
        let mut begin = 0;
        for tiles in positions.chunk_by(|a, b| tile(a, size) == tile(b, size)) {
            let origin = tile(&tiles[0], size).map(|x| x * TILE as u32);
            for start in (0..tiles.len()).step_by(chunk) {
                starts.push((begin + start) as u32);
                origins.push(origin);
            }
            begin += tiles.len();
        }
        starts.push(begin as u32);
        let offsets: Vec<[f32; 4]> = positions
            .iter()
            .map(|position| {
                let [u, v] = [position.u, position.v].map(|x| {
                    let start = (x - SUPPORT as f64 / 2.0).ceil();
                    ((first(x, size) % TILE) as f64 + x - start) as f32
                });
                [u, v, position.w, 0.0]
            })
            .collect();
        Self {
            size,
            count: positions.len(),
            chunks: origins.len(),
            starts: upload(client, &starts),
            origins: upload(client, &origins),
            offsets: upload(client, &offsets),
        }
    }

    /// Adds the visibilities to `grid`.
    pub(crate) fn grid<F: Real>(&self, client: &Client, visibilities: &Handle, grid: &Handle) {
        // SAFETY: The buffers have these lengths, and the kernel only accesses the visibilities
        // of its chunk and cells modulo the size of the grid.
        unsafe {
            collect::launch_unchecked::<F>(
                client,
                workgroups(self.chunks),
                CubeDim::new_1d((SUPPORT * SUPPORT) as u32),
                BufferArg::from_raw_parts(self.starts.clone(), self.chunks + 1),
                BufferArg::from_raw_parts(self.origins.clone(), self.chunks),
                BufferArg::from_raw_parts(self.offsets.clone(), self.count),
                BufferArg::from_raw_parts(visibilities.clone(), self.count),
                BufferArg::from_raw_parts(grid.clone(), 2 * self.size * self.size),
                self.chunks as u32,
                self.size as u32,
            );
        }
    }

    /// Reads the visibilities from `grid`.
    pub(crate) fn degrid<F: Real>(&self, client: &Client, grid: &Handle, visibilities: &Handle) {
        // SAFETY: As above.
        unsafe {
            interpolate::launch_unchecked::<F>(
                client,
                workgroups(self.chunks),
                CubeDim::new_1d(UNITS as u32),
                BufferArg::from_raw_parts(self.starts.clone(), self.chunks + 1),
                BufferArg::from_raw_parts(self.origins.clone(), self.chunks),
                BufferArg::from_raw_parts(self.offsets.clone(), self.count),
                BufferArg::from_raw_parts(grid.clone(), self.size * self.size),
                BufferArg::from_raw_parts(visibilities.clone(), self.count),
                self.chunks as u32,
                self.size as u32,
            );
        }
    }
}

/// Whether the device can add to numbers of this type atomically.
pub(crate) fn supported<F: Real>(client: &Client) -> bool {
    client
        .properties()
        .atomic_type_usage(Type::atomic(F::elem_type_native()))
        .contains(AtomicUsage::Add)
}

/// The kernel at a distance from its centre, relative to half its width, without the exponential.
#[cube]
fn exponent(x: f32) -> f32 {
    (1.0f32 - x * x).max(0.0f32).sqrt() - 1.0f32
}

/// The kernel along three axes.
#[cube]
fn weight(u: f32, v: f32, w: f32) -> f32 {
    let half = SUPPORT as f32 / 2.0;
    exp(SHAPE * (exponent(u / half) + exponent(v / half) + exponent(w)))
}

/// Exponential for arguments between −80 and 80. CubeCL takes its own from the CUDA toolkit, which
/// a machine that only runs programs does not have.
#[cube]
fn exp(x: f32) -> f32 {
    let power = (x / LN_2 + 0.5f32).floor();
    let r = x - power * LN_2;
    let taylor = 1.0f32
        + r * (1.0f32
            + r * (1.0f32 / 2.0
                + r * (1.0f32 / 6.0
                    + r * (1.0f32 / 24.0 + r * (1.0f32 / 120.0 + r * (1.0f32 / 720.0))))));
    let exponent = u32::cast_from(i32::cast_from(power) + 127);
    taylor * f32::reinterpret(exponent << 23)
}

/// Index of a cell in the periodic grid, without a slow division.
#[cube]
fn wrap(cell: u32, size: u32) -> u32 {
    select(cell >= size, cell - size, cell)
}

#[cube]
fn chunk() -> usize {
    CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize
}

#[cube(launch_unchecked)]
fn collect<F: Float>(
    starts: &[u32],
    origins: &[Vector<u32, Const<2>>],
    offsets: &[Vector<f32, Const<4>>],
    visibilities: &[Vector<F, Const<2>>],
    grid: &[Atomic<F>],
    chunks: u32,
    size: u32,
) {
    let chunk = chunk();
    if chunk >= chunks as usize {
        terminate!();
    }
    let support = SUPPORT as u32;
    let blocks = BLOCKS as u32;
    let (own_u, own_v) = (UNIT_POS / support, UNIT_POS % support);
    let mut cells = Shared::<[Vector<F, Const<2>>]>::new_slice(PADDED * PADDED);
    let own = (UNIT_POS * blocks * blocks) as usize;
    for block in 0..BLOCKS * BLOCKS {
        cells[own + block] = Vector::new(F::new(0.0_f32));
    }

    for i in starts[chunk]..starts[chunk + 1] {
        let offset = offsets[i as usize];
        let (u, v) = (offset.extract(0usize), offset.extract(1usize));
        let u0 = u32::cast_from((u - SUPPORT as f32 / 2.0).ceil());
        let v0 = u32::cast_from((v - SUPPORT as f32 / 2.0).ceil());
        // The cell of this unit among those that the visibility covers.
        let iu = u0 + (own_u + support - u0 % support) % support;
        let iv = v0 + (own_v + support - v0 % support) % support;
        let weight = weight(
            f32::cast_from(iu) - u,
            f32::cast_from(iv) - v,
            offset.extract(2usize),
        );
        let block = (iu / support * blocks + iv / support) as usize;
        cells[own + block] += visibilities[i as usize] * Vector::new(F::cast_from(weight));
    }

    let origin = origins[chunk];
    for block in 0..blocks * blocks {
        let u = wrap(
            origin.extract(0usize) + block / blocks * support + own_u,
            size,
        );
        let v = wrap(
            origin.extract(1usize) + block % blocks * support + own_v,
            size,
        );
        let sum = cells[own + block as usize];
        let cell = 2 * (u as usize * size as usize + v as usize);
        grid[cell].fetch_add(sum.extract(0usize));
        grid[cell + 1].fetch_add(sum.extract(1usize));
    }
}

#[cube(launch_unchecked)]
fn interpolate<F: Float>(
    starts: &[u32],
    origins: &[Vector<u32, Const<2>>],
    offsets: &[Vector<f32, Const<4>>],
    grid: &[Vector<F, Const<2>>],
    visibilities: &mut [Vector<F, Const<2>>],
    chunks: u32,
    size: u32,
) {
    let chunk = chunk();
    if chunk >= chunks as usize {
        terminate!();
    }
    let origin = origins[chunk];
    let mut i = starts[chunk] + UNIT_POS;
    while i < starts[chunk + 1] {
        let offset = offsets[i as usize];
        let (u, v) = (offset.extract(0usize), offset.extract(1usize));
        let u0 = u32::cast_from((u - SUPPORT as f32 / 2.0).ceil());
        let v0 = u32::cast_from((v - SUPPORT as f32 / 2.0).ceil());
        let half = SUPPORT as f32 / 2.0;
        let mut along_v = Array::<F>::new(SUPPORT);
        #[unroll]
        for b in 0..SUPPORT {
            let x = f32::cast_from(v0) + comptime!(b as f32) - v;
            along_v[b] = F::cast_from(exp(SHAPE * exponent(x / half)));
        }
        let along_w = exponent(offset.extract(2usize));
        let mut sum = Vector::<F, Const<2>>::new(F::new(0.0_f32));
        for a in 0..SUPPORT as u32 {
            let row = wrap(origin.extract(0usize) + u0 + a, size) as usize * size as usize;
            let x = f32::cast_from(u0 + a) - u;
            let along_u = F::cast_from(exp(SHAPE * (exponent(x / half) + along_w)));
            let mut along_row = Vector::<F, Const<2>>::new(F::new(0.0_f32));
            #[unroll]
            for b in 0..SUPPORT {
                let column = wrap(origin.extract(1usize) + v0 + comptime!(b as u32), size);
                along_row += grid[row + column as usize] * Vector::new(along_v[b]);
            }
            sum += along_row * Vector::new(along_u);
        }
        visibilities[i as usize] = sum;
        i += CUBE_DIM;
    }
}

/// Grids on the host, as a reference.
#[cfg(test)]
pub(crate) fn reference(
    positions: &[Position],
    visibilities: &[Complex<f32>],
    size: usize,
) -> Vec<Complex<f64>> {
    let exponent = |x: f64| (1.0 - x * x).max(0.0).sqrt() - 1.0;
    let half = SUPPORT as f64 / 2.0;
    let mut grid = vec![Complex::default(); size * size];
    for (position, visibility) in positions.iter().zip(visibilities) {
        let [u0, v0] = [position.u, position.v].map(|x| (x - half).ceil());
        for a in 0..SUPPORT {
            for b in 0..SUPPORT {
                let sum = exponent((u0 + a as f64 - position.u) / half)
                    + exponent((v0 + b as f64 - position.v) / half)
                    + exponent(position.w.into());
                let row = (first(position.u, size) + a) % size;
                let column = (first(position.v, size) + b) % size;
                let value = Complex::new(visibility.re.into(), visibility.im.into());
                grid[row * size + column] += value * (f64::from(SHAPE) * sum).exp();
            }
        }
    }
    grid
}
