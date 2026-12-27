//! Moving visibilities to and from the grid through subgrids, which is where A-terms apply.
//!
//! The visibilities of a subgrid share a pair of stations, a set of responses and a w-layer. Each pixel
//! of a coarse image is the sum over these visibilities, multiplied by the responses and a taper. A small
//! transform of this image gives cells of the main grid. Degridding goes the other way.

use cubecl::prelude::*;
use cubecl::server::Handle;
use num_complex::Complex;

use crate::arithmetic::{Pair, constant, multiply, pair, phasor, wrap};
use crate::device::{Device, Download, Real, Staging, UNITS, group, to_u32, workgroups};
use crate::sampling::{Accumulate, Exchange, Native};
use crate::stack::Stack;

/// Response of a station in one direction, by feed and polarisation of the sky.
pub type Jones = [[Complex<f32>; 2]; 2];

/// What all subgrids share. Coarse images are stored by rows, from the lowest coordinates.
#[derive(Debug)]
pub struct Raster<T> {
    /// Edge length in cells and pixels, a multiple of 16, so that workgroups divide the area evenly.
    pub size: usize,
    /// Phase of each pixel in turns per layer that a visibility is away from its own.
    pub screen: Vec<T>,
    /// Taper of each pixel, including the normalisation of the transform.
    pub taper: Vec<T>,
    /// Responses in each pixel, for one station after the other.
    pub responses: Vec<Jones>,
}

/// Consecutive visibilities that share a subgrid.
#[derive(Debug, Clone, Copy)]
pub struct Subgrid {
    /// Index of the first visibility.
    pub start: u32,
    /// Index after the last visibility.
    pub end: u32,
    /// Indices of the responses of the two stations.
    pub responses: [u32; 2],
    /// First row and column of the main grid.
    pub origin: [u32; 2],
}

/// Subgrids of one w-layer.
#[derive(Debug)]
pub struct SubgridSamples<T> {
    /// Distance of each visibility from the centre of its subgrid, in rows, columns and layers. The last
    /// entry is the index of the subgrid.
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
    /// Screen and taper.
    pixels: Handle,
    twiddles: Handle,
    responses: Handle,
    response_count: usize,
    /// Whether the device has an instruction for [`Native`].
    native: bool,
}

/// [`SubgridSamples`] on the device.
struct Buffers {
    count: usize,
    subgrids: usize,
    /// First visibility, end and responses.
    ranges: Handle,
    origins: Handle,
    positions: Handle,
}

impl Subgridder {
    /// Copies the raster to the device.
    ///
    /// # Panics
    ///
    /// Panics if the arrays do not match the size, or if this is not a multiple of 16.
    #[must_use]
    pub fn new<T: Real>(device: &Device, raster: Raster<T>) -> Self {
        let Raster {
            size,
            screen,
            taper,
            responses,
        } = raster;
        let area = size * size;
        assert!(area.is_multiple_of(UNITS), "size of the subgrids");
        assert_eq!([screen.len(), taper.len()], [area; 2], "number of pixels");
        assert!(responses.len().is_multiple_of(area), "number of responses");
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

    /// Bytes of memory that a workgroup shares, for [`Stack::check`].
    #[must_use]
    pub const fn shared_memory<T>(size: usize) -> usize {
        2 * size * size * size_of::<T>()
    }

    const fn area(&self) -> usize {
        self.size * self.size
    }

    fn upload<T: Real>(&self, positions: Staging<[T; 4]>, subgrids: &[Subgrid]) -> Buffers {
        let ranges: Vec<[u32; 4]> = (subgrids.iter())
            .map(|s| [s.start, s.end, s.responses[0], s.responses[1]])
            .collect();
        let origins: Vec<[u32; 2]> = subgrids.iter().map(|s| s.origin).collect();
        Buffers {
            count: positions.len(),
            subgrids: subgrids.len(),
            ranges: self.device.upload(ranges),
            origins: self.device.upload(origins),
            positions: positions.send(&self.device),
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
        let pixels = buffers.subgrids * self.area();
        let images = self.device.client.empty(pixels * 2 * size_of::<T>());
        // SAFETY: The buffers have these lengths. The kernel stays within the visibilities of its
        // subgrid, and below the number of pixels, subgrids and responses.
        unsafe {
            to_images::launch_unchecked::<T>(
                &self.device.client,
                workgroups(pixels / UNITS),
                CubeDim::new_1d(to_u32(UNITS)),
                BufferArg::from_raw_parts(buffers.ranges.clone(), buffers.subgrids),
                BufferArg::from_raw_parts(buffers.positions.clone(), buffers.count),
                BufferArg::from_raw_parts(values, buffers.count),
                BufferArg::from_raw_parts(self.pixels.clone(), self.area()),
                BufferArg::from_raw_parts(self.responses.clone(), 2 * self.response_count),
                BufferArg::from_raw_parts(images.clone(), pixels),
                buffers.subgrids,
                self.size,
                T::PRECISION.terms,
            );
        }
        if self.native {
            self.add::<T, Native<T>>(stack, &buffers, images);
        } else {
            self.add::<T, Exchange<T::Turns>>(stack, &buffers, images);
        }
    }

    fn add<T: Real, A: Accumulate>(&self, stack: &Stack, buffers: &Buffers, images: Handle) {
        let [rows, columns] = stack.shape.cells;
        // SAFETY: As above. Rows and columns wrap around at the size of the grid.
        unsafe {
            add::launch_unchecked::<T, A>(
                &self.device.client,
                workgroups(buffers.subgrids),
                CubeDim::new_1d(to_u32(UNITS)),
                stack.shape.addresses(),
                BufferArg::from_raw_parts(buffers.origins.clone(), buffers.subgrids),
                BufferArg::from_raw_parts(images, buffers.subgrids * self.area()),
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
        let pixels = buffers.subgrids * self.area();
        let images = self.device.client.empty(pixels * 4 * size_of::<T>());
        let values = self.device.client.empty(buffers.count * 4 * size_of::<T>());
        let [rows, columns] = stack.shape.cells;
        // SAFETY: As above. Each visibility belongs to one of the subgrids.
        unsafe {
            load::launch_unchecked::<T>(
                &self.device.client,
                workgroups(buffers.subgrids),
                CubeDim::new_1d(to_u32(UNITS)),
                stack.shape.addresses(),
                BufferArg::from_raw_parts(buffers.ranges, buffers.subgrids),
                BufferArg::from_raw_parts(buffers.origins, buffers.subgrids),
                BufferArg::from_raw_parts(stack.grid.clone(), rows * columns),
                BufferArg::from_raw_parts(self.twiddles.clone(), self.size),
                BufferArg::from_raw_parts(self.pixels.clone(), self.area()),
                BufferArg::from_raw_parts(self.responses.clone(), 2 * self.response_count),
                BufferArg::from_raw_parts(images.clone(), pixels),
                buffers.subgrids,
                rows,
                columns,
                self.size,
            );
            from_images::launch_unchecked::<T>(
                &self.device.client,
                workgroups(buffers.count.div_ceil(UNITS)),
                CubeDim::new_1d(to_u32(UNITS)),
                BufferArg::from_raw_parts(buffers.positions, buffers.count),
                BufferArg::from_raw_parts(self.pixels.clone(), self.area()),
                BufferArg::from_raw_parts(images, pixels),
                BufferArg::from_raw_parts(values.clone(), buffers.count),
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
    pixel: usize,
    screen: F,
    #[comptime] size: usize,
    #[comptime] terms: usize,
) -> Pair<F> {
    let turns = position.extract(0usize) * coordinate::<F>(pixel / size, size)
        + position.extract(1usize) * coordinate::<F>(pixel % size, size)
        + position.extract(2usize) * screen;
    phasor::<F>(turns - (turns + F::new(0.5_f32)).floor(), terms)
}

/// Coordinate of a row or column of a coarse image, in units of its extent.
#[cube]
fn coordinate<F: Float>(i: usize, #[comptime] size: usize) -> F {
    F::cast_from(i) * constant::<F>(comptime!((size as f64).recip())) - F::new(0.5_f32)
}

/// Multiplies two complex numbers by `c + is`.
#[cube]
fn rotate<F: Float>(values: Vector<F, Const<4>>, c: F, s: F) -> Vector<F, Const<4>> {
    let mut turned = Vector::<F, Const<4>>::empty();
    turned.insert(0usize, -values.extract(1usize));
    turned.insert(1usize, values.extract(0usize));
    turned.insert(2usize, -values.extract(3usize));
    turned.insert(3usize, values.extract(2usize));
    values * Vector::new(c) + turned * Vector::new(s)
}

/// What a feed of two stations measures of an unpolarised source, as `∑ p q*` over the polarisations of
/// the sky.
#[cube]
fn correlate<F: Float>(p: Vector<f32, Const<4>>, q: Vector<f32, Const<4>>) -> Pair<F> {
    let p = Vector::<F, Const<4>>::cast_from(p);
    let q = Vector::<F, Const<4>>::cast_from(q);
    let (a, b) = (p.extract(0usize), p.extract(1usize));
    let (c, d) = (p.extract(2usize), p.extract(3usize));
    let (e, f) = (q.extract(0usize), q.extract(1usize));
    let (g, h) = (q.extract(2usize), q.extract(3usize));
    pair::<F>(a * e + b * f + c * g + d * h, b * e - a * f + d * g - c * h)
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
    responses: &[Vector<f32, Const<4>>],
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
    let screen = pixels[pixel].extract(0usize);
    let mut sum = Vector::<F, Const<4>>::new(F::new(0.0_f32));
    for i in range.extract(0usize)..range.extract(1usize) {
        let turn = rotation::<F>(positions[i as usize], pixel, screen, size, terms);
        let (c, s) = (turn.extract(0usize), turn.extract(1usize));
        sum += rotate::<F>(values[i as usize], c, s);
    }
    let p = 2 * (range.extract(2usize) as usize * area + pixel);
    let q = 2 * (range.extract(3usize) as usize * area + pixel);
    // The conjugate of what a visibility measures.
    let x = correlate::<F>(responses[q], responses[p]);
    let y = correlate::<F>(responses[q + 1], responses[p + 1]);
    let (a, b) = multiply::<F>(sum.extract(0usize), sum.extract(1usize), x);
    let (c, d) = multiply::<F>(sum.extract(2usize), sum.extract(3usize), y);
    let taper = pixels[pixel].extract(1usize);
    images[index] = pair::<F>((a + c) * taper, (b + d) * taper);
}

#[cube(launch_unchecked)]
fn from_images<F: Float>(
    positions: &[Vector<F, Const<4>>],
    pixels: &[Pair<F>],
    images: &[Vector<F, Const<4>>],
    values: &mut [Vector<F, Const<4>>],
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
    let first = usize::cast_from(position.extract(3usize)) * area;
    let mut sum = Vector::<F, Const<4>>::new(F::new(0.0_f32));
    for pixel in 0..area {
        let screen = pixels[pixel].extract(0usize);
        let turn = rotation::<F>(position, pixel, screen, size, terms);
        let (c, s) = (turn.extract(0usize), turn.extract(1usize));
        sum += rotate::<F>(images[first + pixel], c, -s);
    }
    values[index] = sum;
}

/// Index of the twiddle factor for a cell and a pixel, both counted from the lowest coordinate.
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
    let runs = comptime!(size * size / UNITS);
    let first = subgrid * comptime!(size * size);
    let mut partial = Shared::<[Pair<F>]>::new_slice(comptime!(size * size));
    for run in 0..runs {
        let index = run * UNITS + UNIT_POS as usize;
        let (row, cell) = (index / size, index % size);
        let mut re = F::new(0.0_f32);
        let mut im = F::new(0.0_f32);
        for pixel in 0..size {
            let factor = twiddles[twiddle(cell, pixel, size)];
            let (c, s) = (factor.extract(0usize), factor.extract(1usize));
            let value = images[first + row * size + pixel];
            let (a, b) = multiply::<F>(c, -s, value);
            re += a;
            im += b;
        }
        partial[cell * size + row] = pair::<F>(re, im);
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
            let (c, s) = (factor.extract(0usize), factor.extract(1usize));
            let (a, b) = multiply::<F>(c, -s, partial[column * size + pixel]);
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

/// Transforms parts of the grid to images, and applies the responses and the taper.
#[expect(
    clippy::too_many_arguments,
    reason = "a kernel gets its data as separate arguments"
)]
#[cube(launch_unchecked, address_type = "dynamic")]
fn load<F: Float>(
    ranges: &[Vector<u32, Const<4>>],
    origins: &[Vector<u32, Const<2>>],
    grid: &[Pair<F>],
    twiddles: &[Pair<F>],
    pixels: &[Pair<F>],
    responses: &[Vector<f32, Const<4>>],
    images: &mut [Vector<F, Const<4>>],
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
    let mut partial = Shared::<[Pair<F>]>::new_slice(area);
    let origin = origins[subgrid];
    for run in 0..runs {
        let index = run * UNITS + UNIT_POS as usize;
        let (row, pixel) = (index / size, index % size);
        let start = wrap(origin.extract(0usize) as usize + row, rows) * columns;
        let mut re = F::new(0.0_f32);
        let mut im = F::new(0.0_f32);
        for cell in 0..size {
            let factor = twiddles[twiddle(cell, pixel, size)];
            let value = grid[start + wrap(origin.extract(1usize) as usize + cell, columns)];
            let (a, b) = multiply::<F>(factor.extract(0usize), factor.extract(1usize), value);
            re += a;
            im += b;
        }
        partial[pixel * size + row] = pair::<F>(re, im);
    }
    sync_cube();
    let range = ranges[subgrid];
    for run in 0..runs {
        let index = run * UNITS + UNIT_POS as usize;
        let (column, row) = (index / size, index % size);
        let mut re = F::new(0.0_f32);
        let mut im = F::new(0.0_f32);
        for cell in 0..size {
            let factor = twiddles[twiddle(cell, row, size)];
            let value = partial[column * size + cell];
            let (a, b) = multiply::<F>(factor.extract(0usize), factor.extract(1usize), value);
            re += a;
            im += b;
        }
        let pixel = row * size + column;
        let taper = pixels[pixel].extract(1usize);
        let p = 2 * (range.extract(2usize) as usize * area + pixel);
        let q = 2 * (range.extract(3usize) as usize * area + pixel);
        let x = correlate::<F>(responses[p], responses[q]);
        let y = correlate::<F>(responses[p + 1], responses[q + 1]);
        let (a, b) = multiply::<F>(re * taper, im * taper, x);
        let (c, d) = multiply::<F>(re * taper, im * taper, y);
        let mut value = Vector::<F, Const<4>>::empty();
        value.insert(0usize, a);
        value.insert(1usize, b);
        value.insert(2usize, c);
        value.insert(3usize, d);
        images[subgrid * area + pixel] = value;
    }
}
