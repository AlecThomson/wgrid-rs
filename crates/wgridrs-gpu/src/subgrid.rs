//! Prototype of gridding with A-terms. It is not part of the interface.
//!
//! The visibilities of a subgrid share a pair of stations, an interval and a w-layer. Each pixel of a
//! coarse image is the sum over these visibilities, multiplied by the A-terms and a taper. A small
//! transform of the image gives cells of the main grid. Degridding goes the other way.

use cubecl::prelude::*;
use cubecl::server::Handle;
use num_complex::Complex;

use crate::arithmetic::{Pair, multiply, pair, phasor, wrap};
use crate::device::{Device, Download, Real, Staging, UNITS, group, to_u32, workgroups};
use crate::sampling::{Accumulate, Exchange, Native};
use crate::stack::Stack;

/// What all subgrids share. Coarse images are stored by rows, from the lowest coordinates.
#[derive(Debug)]
pub struct Raster<T> {
    /// Edge length in cells and pixels, a multiple of 16, so that workgroups divide the area evenly.
    pub size: usize,
    /// Phase of each pixel in turns per unit of the offset in w.
    pub screen: Vec<T>,
    /// Taper of each pixel, including the normalisation of the transform.
    pub taper: Vec<T>,
    /// Responses of the two feeds in each pixel, for one station and interval after the other.
    pub responses: Vec<[Complex<T>; 2]>,
}

/// Consecutive visibilities that share a subgrid.
#[derive(Debug, Clone, Copy)]
pub struct Subgrid {
    /// Index of the first visibility.
    pub start: u32,
    /// Index after the last visibility.
    pub end: u32,
    /// Indices of the two responses.
    pub responses: [u32; 2],
    /// First row and column of the main grid.
    pub origin: [u32; 2],
}

/// Subgrids of one w-layer.
#[derive(Debug)]
pub struct SubgridSamples<T> {
    /// Offset of each visibility from the centre of the subgrid, in rows, columns and w. The last entry
    /// is the index of the subgrid.
    pub positions: Staging<[T; 4]>,
    /// Visibilities of the two feeds. Absent when degridding.
    pub values: Option<Staging<[Complex<T>; 2]>>,
    /// The subgrids, which cover all visibilities.
    pub subgrids: Vec<Subgrid>,
}

/// A [`Raster`] on the device.
#[derive(Debug)]
pub struct Subgridder {
    device: Device,
    size: usize,
    pixels: Handle,
    twiddles: Handle,
    responses: Handle,
    response_count: usize,
    native: bool,
}

/// [`SubgridSamples`] on the device.
struct Buffers {
    count: usize,
    subgrids: usize,
    ranges: Handle,
    origins: Handle,
    positions: Handle,
    images: Handle,
}

impl Subgridder {
    /// Copies the raster to the device.
    ///
    /// # Panics
    ///
    /// Panics if the arrays do not match the size.
    #[must_use]
    pub fn new<T: Real>(device: &Device, raster: Raster<T>) -> Self {
        let Raster {
            size,
            screen,
            taper,
            responses,
        } = raster;
        assert!((size * size).is_multiple_of(UNITS), "size of the subgrids");
        assert_eq!([screen.len(), taper.len()], [size * size; 2], "pixels");
        let pixels: Vec<[T; 2]> = screen.into_iter().zip(taper).map(<[T; 2]>::from).collect();
        let twiddles: Vec<Complex<T>> = (0..size)
            .map(|i| {
                let z = Complex::cis(std::f64::consts::TAU * i as f64 / size as f64);
                Complex::new(T::narrow(z.re), T::narrow(z.im))
            })
            .collect();
        Self {
            device: device.clone(),
            size,
            pixels: device.upload(pixels),
            twiddles: device.upload(twiddles),
            response_count: responses.len(),
            responses: device.upload(responses),
            native: device.adds_atomically::<T>(),
        }
    }

    fn upload<T: Real>(&self, positions: Staging<[T; 4]>, subgrids: &[Subgrid]) -> Buffers {
        let ranges: Vec<[u32; 4]> = (subgrids.iter())
            .map(|s| [s.start, s.end, s.responses[0], s.responses[1]])
            .collect();
        let origins: Vec<[u32; 2]> = subgrids.iter().map(|s| s.origin).collect();
        let area = self.size * self.size;
        Buffers {
            count: positions.len(),
            subgrids: subgrids.len(),
            ranges: self.device.upload(ranges),
            origins: self.device.upload(origins),
            positions: positions.send(&self.device),
            images: self
                .device
                .allocate(subgrids.len() * area * 2 * size_of::<T>()),
        }
    }

    /// Adds visibilities to the grid of a stack.
    ///
    /// # Panics
    ///
    /// Panics if there are no values.
    pub fn grid<T: Real>(&self, stack: &Stack, samples: SubgridSamples<T>) {
        let values = samples.values.expect("visibilities").send(&self.device);
        let buffers = self.upload(samples.positions, &samples.subgrids);
        let area = self.size * self.size;
        // SAFETY: The buffers have these lengths. The kernel stays within the visibilities of its
        // subgrid, and below the number of pixels and subgrids.
        unsafe {
            to_images::launch_unchecked::<T>(
                &self.device.client,
                workgroups(buffers.subgrids * area / UNITS),
                CubeDim::new_1d(to_u32(UNITS)),
                BufferArg::from_raw_parts(buffers.ranges.clone(), buffers.subgrids),
                BufferArg::from_raw_parts(buffers.positions.clone(), buffers.count),
                BufferArg::from_raw_parts(values, buffers.count),
                BufferArg::from_raw_parts(self.pixels.clone(), area),
                BufferArg::from_raw_parts(self.responses.clone(), self.response_count),
                BufferArg::from_raw_parts(buffers.images.clone(), buffers.subgrids * area),
                buffers.subgrids,
                self.size,
                T::PRECISION.terms,
            );
        }
        if self.native {
            self.add::<T, Native<T>>(stack, &buffers);
        } else {
            self.add::<T, Exchange<T::Turns>>(stack, &buffers);
        }
    }

    fn add<T: Real, A: Accumulate>(&self, stack: &Stack, buffers: &Buffers) {
        let [rows, columns] = stack.shape.cells;
        // SAFETY: As above. Rows and columns wrap around at the size of the grid.
        unsafe {
            add::launch_unchecked::<T, A>(
                &self.device.client,
                workgroups(buffers.subgrids),
                CubeDim::new_1d(to_u32(UNITS)),
                stack.shape.addresses(),
                BufferArg::from_raw_parts(buffers.origins.clone(), buffers.subgrids),
                BufferArg::from_raw_parts(
                    buffers.images.clone(),
                    buffers.subgrids * self.size * self.size,
                ),
                BufferArg::from_raw_parts(self.twiddles.clone(), self.size),
                BufferArg::from_raw_parts(stack.grid.clone(), 2 * rows * columns),
                buffers.subgrids,
                rows,
                columns,
                self.size,
            );
        }
    }

    /// Reads visibilities from the grid of a stack.
    #[must_use]
    pub fn degrid<T: Real>(
        &self,
        stack: &Stack,
        samples: SubgridSamples<T>,
    ) -> Download<'_, [Complex<T>; 2]> {
        let buffers = self.upload(samples.positions, &samples.subgrids);
        let area = self.size * self.size;
        let [rows, columns] = stack.shape.cells;
        let values = self.device.client.empty(buffers.count * 4 * size_of::<T>());
        // SAFETY: As above. Each visibility belongs to one of the subgrids.
        unsafe {
            load::launch_unchecked::<T>(
                &self.device.client,
                workgroups(buffers.subgrids),
                CubeDim::new_1d(to_u32(UNITS)),
                stack.shape.addresses(),
                BufferArg::from_raw_parts(buffers.origins, buffers.subgrids),
                BufferArg::from_raw_parts(stack.grid.clone(), rows * columns),
                BufferArg::from_raw_parts(self.twiddles.clone(), self.size),
                BufferArg::from_raw_parts(buffers.images.clone(), buffers.subgrids * area),
                buffers.subgrids,
                rows,
                columns,
                self.size,
            );
            from_images::launch_unchecked::<T>(
                &self.device.client,
                workgroups(buffers.count.div_ceil(UNITS)),
                CubeDim::new_1d(to_u32(UNITS)),
                BufferArg::from_raw_parts(buffers.ranges, buffers.subgrids),
                BufferArg::from_raw_parts(buffers.positions, buffers.count),
                BufferArg::from_raw_parts(values.clone(), buffers.count),
                BufferArg::from_raw_parts(self.pixels.clone(), area),
                BufferArg::from_raw_parts(self.responses.clone(), self.response_count),
                BufferArg::from_raw_parts(buffers.images, buffers.subgrids * area),
                buffers.count,
                self.size,
                T::PRECISION.terms,
            );
        }
        self.device.download(values)
    }
}

/// Phase of a visibility in a pixel, as a complex number.
#[cube]
fn rotation<F: Float>(
    position: Vector<F, Const<4>>,
    row: F,
    column: F,
    screen: F,
    #[comptime] terms: usize,
) -> Pair<F> {
    let turns = position.extract(0usize) * row
        + position.extract(1usize) * column
        + position.extract(2usize) * screen;
    phasor::<F>(turns - (turns + F::new(0.5_f32)).floor(), terms)
}

/// Coordinate of a row or column of a coarse image, in units of its extent.
#[cube]
fn coordinate<F: Float>(i: usize, #[comptime] size: usize) -> F {
    F::cast_from(i) * F::new(comptime!(1.0 / size as f32)) - F::new(0.5_f32)
}

/// The product of the first response and the conjugate of the second, for each feed.
#[cube]
fn response_pair<F: Float>(p: Vector<F, Const<4>>, q: Vector<F, Const<4>>) -> (Pair<F>, Pair<F>) {
    let (a, b) = multiply::<F>(
        p.extract(0usize),
        p.extract(1usize),
        pair::<F>(q.extract(0usize), -q.extract(1usize)),
    );
    let (c, d) = multiply::<F>(
        p.extract(2usize),
        p.extract(3usize),
        pair::<F>(q.extract(2usize), -q.extract(3usize)),
    );
    (pair::<F>(a, b), pair::<F>(c, d))
}

#[expect(
    clippy::too_many_arguments,
    reason = "a kernel gets its data as separate arguments"
)]
#[cube(launch_unchecked)]
fn to_images<F: Float>(
    ranges: &[Vector<u32, Const<4>>],
    positions: &[Vector<F, Const<4>>],
    values: &[Vector<F, Const<4>>],
    pixels: &[Pair<F>],
    responses: &[Vector<F, Const<4>>],
    images: &mut [Pair<F>],
    subgrids: usize,
    #[comptime] size: usize,
    #[comptime] terms: usize,
) {
    let area = comptime!(size * size);
    let index = group() * UNITS + UNIT_POS as usize;
    let (subgrid, pixel) = (index / area, index % area);
    if subgrid >= subgrids {
        terminate!();
    }
    let range = ranges[subgrid];
    let row = coordinate::<F>(pixel / size, size);
    let column = coordinate::<F>(pixel % size, size);
    let screen = pixels[pixel].extract(0usize);
    let taper = pixels[pixel].extract(1usize);
    let mut sum = Vector::<F, Const<4>>::new(F::new(0.0_f32));
    for i in range.extract(0usize)..range.extract(1usize) {
        let turn = rotation::<F>(positions[i as usize], row, column, screen, terms);
        let (c, s) = (turn.extract(0usize), turn.extract(1usize));
        let value = values[i as usize];
        // (a + ib)(c + is) for both feeds.
        let mut swapped = Vector::<F, Const<4>>::empty();
        swapped.insert(0usize, -value.extract(1usize));
        swapped.insert(1usize, value.extract(0usize));
        swapped.insert(2usize, -value.extract(3usize));
        swapped.insert(3usize, value.extract(2usize));
        sum += value * Vector::new(c) + swapped * Vector::new(s);
    }
    let p = responses[range.extract(2usize) as usize * area + pixel];
    let q = responses[range.extract(3usize) as usize * area + pixel];
    // The conjugate of what a visibility measures.
    let (x, y) = response_pair::<F>(q, p);
    let (a, b) = multiply::<F>(sum.extract(0usize), sum.extract(1usize), x);
    let (c, d) = multiply::<F>(sum.extract(2usize), sum.extract(3usize), y);
    images[index] = pair::<F>((a + c) * taper, (b + d) * taper);
}

#[expect(
    clippy::too_many_arguments,
    reason = "a kernel gets its data as separate arguments"
)]
#[cube(launch_unchecked)]
fn from_images<F: Float>(
    ranges: &[Vector<u32, Const<4>>],
    positions: &[Vector<F, Const<4>>],
    values: &mut [Vector<F, Const<4>>],
    pixels: &[Pair<F>],
    responses: &[Vector<F, Const<4>>],
    images: &[Pair<F>],
    count: usize,
    #[comptime] size: usize,
    #[comptime] terms: usize,
) {
    let index = group() * UNITS + UNIT_POS as usize;
    if index >= count {
        terminate!();
    }
    let area = comptime!(size * size);
    let position = positions[index];
    let subgrid = usize::cast_from(position.extract(3usize));
    let range = ranges[subgrid];
    let first = range.extract(2usize) as usize * area;
    let second = range.extract(3usize) as usize * area;
    let mut sum = Vector::<F, Const<4>>::new(F::new(0.0_f32));
    for pixel in 0..area {
        let row = coordinate::<F>(pixel / size, size);
        let column = coordinate::<F>(pixel % size, size);
        let factors = pixels[pixel];
        let turn = rotation::<F>(position, row, column, factors.extract(0usize), terms);
        let image = images[subgrid * area + pixel];
        let (a, b) = multiply::<F>(
            image.extract(0usize) * factors.extract(1usize),
            image.extract(1usize) * factors.extract(1usize),
            pair::<F>(turn.extract(0usize), -turn.extract(1usize)),
        );
        let (x, y) = response_pair::<F>(responses[first + pixel], responses[second + pixel]);
        let (c, d) = multiply::<F>(a, b, x);
        let (e, f) = multiply::<F>(a, b, y);
        let mut term = Vector::<F, Const<4>>::empty();
        term.insert(0usize, c);
        term.insert(1usize, d);
        term.insert(2usize, e);
        term.insert(3usize, f);
        sum += term;
    }
    values[index] = sum;
}

/// Index into the twiddle factors for a cell and a pixel, both counted from the lowest coordinate.
#[cube]
fn twiddle(cell: usize, pixel: usize, #[comptime] size: usize) -> usize {
    // (cell − size / 2) (pixel − size / 2) modulo the size, which is a multiple of four.
    (cell * pixel + (cell + pixel) * comptime!(size / 2)) % size
}

/// Transforms the images and adds them to the grid. A workgroup does this for one subgrid.
#[expect(
    clippy::too_many_arguments,
    reason = "a kernel gets its data as separate arguments"
)]
#[cube(launch_unchecked, address_type = "dynamic")]
fn add<F: Float, A: Accumulate>(
    origins: &[Vector<u32, Const<2>>],
    images: &[Pair<F>],
    twiddles: &[Pair<F>],
    grid: &[Atomic<A::Cell>],
    subgrids: usize,
    rows: usize,
    columns: usize,
    #[comptime] size: usize,
) {
    let subgrid = group();
    if subgrid >= subgrids {
        terminate!();
    }
    let area = comptime!(size * size);
    let runs = comptime!(size * size / UNITS);
    let mut rotated = Shared::<[Pair<F>]>::new_slice(area);
    // Along the rows.
    for run in 0..runs {
        let index = run * UNITS + UNIT_POS as usize;
        let (row, cell) = (index / size, index % size);
        let mut re = F::new(0.0_f32);
        let mut im = F::new(0.0_f32);
        for pixel in 0..size {
            let factor = twiddles[twiddle(cell, pixel, size)];
            let value = images[subgrid * area + row * size + pixel];
            let (a, b) = multiply::<F>(
                value.extract(0usize),
                value.extract(1usize),
                pair::<F>(factor.extract(0usize), -factor.extract(1usize)),
            );
            re += a;
            im += b;
        }
        rotated[cell * size + row] = pair::<F>(re, im);
    }
    sync_cube();
    let origin = origins[subgrid];
    for run in 0..runs {
        let index = run * UNITS + UNIT_POS as usize;
        let (column, cell) = (index / size, index % size);
        let mut re = F::new(0.0_f32);
        let mut im = F::new(0.0_f32);
        for pixel in 0..size {
            let factor = twiddles[twiddle(cell, pixel, size)];
            let value = rotated[column * size + pixel];
            let (a, b) = multiply::<F>(
                value.extract(0usize),
                value.extract(1usize),
                pair::<F>(factor.extract(0usize), -factor.extract(1usize)),
            );
            re += a;
            im += b;
        }
        let row = wrap(origin.extract(0usize) as usize + cell, rows);
        let column = wrap(origin.extract(1usize) as usize + column, columns);
        let target = 2 * (row * columns + column);
        A::add::<F>(&grid[target], re);
        A::add::<F>(&grid[target + 1], im);
    }
}

/// Reverses [`add`].
#[expect(
    clippy::too_many_arguments,
    reason = "a kernel gets its data as separate arguments"
)]
#[cube(launch_unchecked, address_type = "dynamic")]
fn load<F: Float>(
    origins: &[Vector<u32, Const<2>>],
    grid: &[Pair<F>],
    twiddles: &[Pair<F>],
    images: &mut [Pair<F>],
    subgrids: usize,
    rows: usize,
    columns: usize,
    #[comptime] size: usize,
) {
    let subgrid = group();
    if subgrid >= subgrids {
        terminate!();
    }
    let area = comptime!(size * size);
    let runs = comptime!(size * size / UNITS);
    let mut rotated = Shared::<[Pair<F>]>::new_slice(area);
    let origin = origins[subgrid];
    for run in 0..runs {
        let index = run * UNITS + UNIT_POS as usize;
        let (row, pixel) = (index / size, index % size);
        let start = wrap(origin.extract(0usize) as usize + row, rows) * columns;
        let mut re = F::new(0.0_f32);
        let mut im = F::new(0.0_f32);
        for cell in 0..size {
            let value = grid[start + wrap(origin.extract(1usize) as usize + cell, columns)];
            let factor = twiddles[twiddle(cell, pixel, size)];
            let (a, b) = multiply::<F>(value.extract(0usize), value.extract(1usize), factor);
            re += a;
            im += b;
        }
        rotated[pixel * size + row] = pair::<F>(re, im);
    }
    sync_cube();
    for run in 0..runs {
        let index = run * UNITS + UNIT_POS as usize;
        let (column, pixel) = (index / size, index % size);
        let mut re = F::new(0.0_f32);
        let mut im = F::new(0.0_f32);
        for cell in 0..size {
            let value = rotated[column * size + cell];
            let factor = twiddles[twiddle(cell, pixel, size)];
            let (a, b) = multiply::<F>(value.extract(0usize), value.extract(1usize), factor);
            re += a;
            im += b;
        }
        images[subgrid * area + pixel * size + column] = pair::<F>(re, im);
    }
}
