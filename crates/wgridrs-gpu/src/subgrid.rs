//! Moving visibilities to and from the grid through subgrids, which is where A-terms apply.
//!
//! The visibilities of a subgrid share a w-layer and, with A-terms, a pair of stations and a set of
//! responses. Each pixel of a coarse image is the sum over these visibilities, multiplied by the responses
//! and a taper. A small transform of this image gives cells of the main grid. Degridding goes the other
//! way.

use cubecl::prelude::*;
use cubecl::server::Handle;
use num_complex::Complex;

use crate::arithmetic::{Pair, constant, multiply, pair, phasor, wrap};
use crate::device::{Device, Download, Real, Staging, UNITS, group, to_u32, workgroups};
use crate::sampling::{Accumulate, Exchange, Native};
use crate::stack::Stack;

/// Response of a station in one direction, by feed and polarisation of the sky.
pub type Jones = [[Complex<f32>; 2]; 2];

/// Number of visibilities that are added up before the others.
const PARTIAL: u32 = 64;

/// What all subgrids share. Coarse images are stored by rows, from the lowest coordinates.
#[derive(Debug)]
pub struct Raster<T> {
    /// Edge length in cells and pixels, a multiple of 16, so that workgroups divide the area evenly.
    pub size: usize,
    /// Phase of each pixel in turns per layer that a visibility is away from its own.
    pub screen: Vec<T>,
    /// Taper of each pixel, including the normalisation of the transform.
    pub taper: Vec<T>,
    /// Responses in each pixel, for one station after the other. Empty without A-terms.
    pub responses: Vec<Jones>,
}

/// Consecutive visibilities that share a subgrid.
#[derive(Debug, Clone, Copy)]
pub struct Subgrid {
    /// Index of the first visibility.
    pub start: u32,
    /// Index after the last visibility.
    pub end: u32,
    /// Indices of the responses of the two stations, if there are any.
    pub responses: [u32; 2],
    /// First row and column of the main grid.
    pub origin: [u32; 2],
}

/// Subgrids of one w-layer.
///
/// The number of correlations `C` is one without A-terms, and otherwise two, one for each feed.
#[derive(Debug)]
pub struct SubgridSamples<T, const C: usize> {
    /// Distance of each visibility from the centre of its subgrid, in rows, columns and layers. The last
    /// entry is the index of the subgrid.
    pub positions: Staging<[T; 4]>,
    /// Absent when degridding.
    pub values: Option<Staging<[Complex<T>; C]>>,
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
    /// Absent without A-terms.
    responses: Option<Handle>,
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
            responses: (!responses.is_empty()).then(|| device.upload(responses)),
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

    /// The responses for a kernel.
    fn responses(&self) -> BufferArg {
        let (buffer, count) = self.responses.as_ref().map_or_else(
            // The kernels do not read it.
            || (self.device.client.empty(size_of::<[f32; 4]>()), 1),
            |responses| (responses.clone(), 2 * self.response_count),
        );
        // SAFETY: Each response is two vectors.
        unsafe { BufferArg::from_raw_parts(buffer, count) }
    }

    /// # Panics
    ///
    /// Panics if the number of correlations does not suit the responses.
    fn check_correlations(&self, correlations: usize) {
        let expected = if self.responses.is_some() { 2 } else { 1 };
        assert_eq!(correlations, expected, "number of correlations");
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

    /// Adds visibilities to the grid of a stack. With A-terms, this is the average of both correlations.
    ///
    /// # Panics
    ///
    /// Panics if there are no values, or if the number of correlations does not suit the responses.
    pub fn grid<T: Real, const C: usize>(&self, stack: &Stack, samples: SubgridSamples<T, C>) {
        self.check_correlations(C);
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
                2 * C,
                BufferArg::from_raw_parts(buffers.ranges.clone(), buffers.subgrids),
                BufferArg::from_raw_parts(buffers.positions.clone(), buffers.count),
                BufferArg::from_raw_parts(values, buffers.count),
                BufferArg::from_raw_parts(self.pixels.clone(), self.area()),
                self.responses(),
                BufferArg::from_raw_parts(images.clone(), pixels),
                buffers.subgrids,
                self.size,
                T::PRECISION.terms,
                self.responses.is_some(),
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
    ///
    /// # Panics
    ///
    /// Panics if the number of correlations does not suit the responses.
    #[must_use]
    pub fn degrid<T: Real, const C: usize>(
        &self,
        stack: &Stack,
        samples: SubgridSamples<T, C>,
    ) -> Download<'_, [Complex<T>; C]> {
        self.check_correlations(C);
        let buffers = self.upload(samples.positions, &samples.subgrids);
        let pixels = buffers.subgrids * self.area();
        let images = self.device.client.empty(pixels * 2 * C * size_of::<T>());
        let values = self
            .device
            .client
            .empty(buffers.count * 2 * C * size_of::<T>());
        let [rows, columns] = stack.shape.cells;
        // SAFETY: As above. Each visibility belongs to one of the subgrids.
        unsafe {
            load::launch_unchecked::<T>(
                &self.device.client,
                workgroups(buffers.subgrids),
                CubeDim::new_1d(to_u32(UNITS)),
                stack.shape.addresses(),
                2 * C,
                BufferArg::from_raw_parts(buffers.ranges, buffers.subgrids),
                BufferArg::from_raw_parts(buffers.origins, buffers.subgrids),
                BufferArg::from_raw_parts(stack.grid.clone(), rows * columns),
                BufferArg::from_raw_parts(self.twiddles.clone(), self.size),
                BufferArg::from_raw_parts(self.pixels.clone(), self.area()),
                self.responses(),
                BufferArg::from_raw_parts(images.clone(), pixels),
                buffers.subgrids,
                rows,
                columns,
                self.size,
                self.responses.is_some(),
            );
            from_images::launch_unchecked::<T>(
                &self.device.client,
                workgroups(buffers.count.div_ceil(UNITS)),
                CubeDim::new_1d(to_u32(UNITS)),
                2 * C,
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

/// Multiplies each complex number, a pair of lanes, by `c + is`.
#[cube]
fn rotate<F: Float, N: Size>(values: Vector<F, N>, c: F, s: F) -> Vector<F, N> {
    let mut turned = Vector::<F, N>::empty();
    #[unroll]
    for i in 0..N::value() {
        if comptime!(i % 2 == 0) {
            turned.insert(i, -values.extract(comptime!(i + 1)));
        } else {
            turned.insert(i, values.extract(comptime!(i - 1)));
        }
    }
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
fn to_images<F: Float, N: Size>(
    ranges: &[Vector<u32, Const<4>>],
    positions: &[Vector<F, Const<4>>],
    values: &[Vector<F, N>],
    pixels: &[Pair<F>],
    responses: &[Vector<f32, Const<4>>],
    images: &mut [Pair<F>],
    subgrids: usize,
    #[comptime] size: usize,
    #[comptime] terms: usize,
    #[comptime] has_responses: bool,
) {
    let area = comptime!(size * size);
    let index = group() * UNITS + UNIT_POS as usize;
    let (subgrid, pixel) = (index / area, index % area);
    if subgrid >= subgrids {
        terminate!();
    }
    let range = ranges[subgrid];
    let screen = pixels[pixel].extract(0usize);
    let mut sum = Vector::<F, N>::new(F::new(0.0_f32));
    let end = range.extract(1usize);
    // Partial sums keep rounding errors from growing with the number of visibilities.
    for start in range_stepped(range.extract(0usize), end, PARTIAL) {
        let mut partial = Vector::<F, N>::new(F::new(0.0_f32));
        for i in start..(start + PARTIAL).min(end) {
            let turn = rotation::<F>(positions[i as usize], pixel, screen, size, terms);
            let (c, s) = (turn.extract(0usize), turn.extract(1usize));
            partial += rotate::<F, N>(values[i as usize], c, s);
        }
        sum += partial;
    }
    let taper = pixels[pixel].extract(1usize);
    let (re, im) = (sum.extract(0usize), sum.extract(1usize));
    if comptime!(has_responses) {
        let p = 2 * (range.extract(2usize) as usize * area + pixel);
        let q = 2 * (range.extract(3usize) as usize * area + pixel);
        // The conjugate of what a visibility measures.
        let x = correlate::<F>(responses[q], responses[p]);
        let y = correlate::<F>(responses[q + 1], responses[p + 1]);
        let (a, b) = multiply::<F>(re, im, x);
        let (c, d) = multiply::<F>(sum.extract(2usize), sum.extract(3usize), y);
        let scale = F::new(0.5_f32) * taper;
        images[index] = pair::<F>((a + c) * scale, (b + d) * scale);
    } else {
        images[index] = pair::<F>(re * taper, im * taper);
    }
}

#[cube(launch_unchecked)]
fn from_images<F: Float, N: Size>(
    positions: &[Vector<F, Const<4>>],
    pixels: &[Pair<F>],
    images: &[Vector<F, N>],
    values: &mut [Vector<F, N>],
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
    let mut sum = Vector::<F, N>::new(F::new(0.0_f32));
    for row in 0..size {
        let mut partial = Vector::<F, N>::new(F::new(0.0_f32));
        for column in 0..size {
            let pixel = row * size + column;
            let screen = pixels[pixel].extract(0usize);
            let turn = rotation::<F>(position, pixel, screen, size, terms);
            let (c, s) = (turn.extract(0usize), turn.extract(1usize));
            partial += rotate::<F, N>(images[first + pixel], c, -s);
        }
        sum += partial;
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
fn load<F: Float, N: Size>(
    ranges: &[Vector<u32, Const<4>>],
    origins: &[Vector<u32, Const<2>>],
    grid: &[Pair<F>],
    twiddles: &[Pair<F>],
    pixels: &[Pair<F>],
    responses: &[Vector<f32, Const<4>>],
    images: &mut [Vector<F, N>],
    subgrids: usize,
    rows: usize,
    columns: usize,
    #[comptime] size: usize,
    #[comptime] has_responses: bool,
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
        let (re, im) = (re * taper, im * taper);
        let mut value = Vector::<F, N>::empty();
        if comptime!(has_responses) {
            let p = 2 * (range.extract(2usize) as usize * area + pixel);
            let q = 2 * (range.extract(3usize) as usize * area + pixel);
            let x = correlate::<F>(responses[p], responses[q]);
            let y = correlate::<F>(responses[p + 1], responses[q + 1]);
            let (a, b) = multiply::<F>(re, im, x);
            let (c, d) = multiply::<F>(re, im, y);
            value.insert(0usize, a);
            value.insert(1usize, b);
            value.insert(2usize, c);
            value.insert(3usize, d);
        } else {
            value.insert(0usize, re);
            value.insert(1usize, im);
        }
        images[subgrid * area + pixel] = value;
    }
}
