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
/// The number of correlations `C` is one without A-terms. With them, it is two for XX and YY, or four for
/// XX, XY, YX and YY.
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

    /// Number of images for a number of correlations.
    ///
    /// # Panics
    ///
    /// Panics if the correlations do not suit the responses or the stack.
    fn images(&self, stack: &Stack, correlations: usize) -> usize {
        let images = match (correlations, self.responses.is_some()) {
            (1, false) | (2, true) => 1,
            (4, true) => 4,
            _ => panic!("number of correlations"),
        };
        assert_eq!(stack.grids.len(), images, "number of images");
        images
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

    /// Adds visibilities to the grids of a stack. These are Stokes I, or I, Q, U and V, as averages of
    /// correlations.
    ///
    /// # Panics
    ///
    /// Panics if there are no values, or if the number of correlations does not suit the responses or the
    /// stack.
    pub fn grid<T: Real, const C: usize>(&self, stack: &Stack, samples: SubgridSamples<T, C>) {
        let count = self.images(stack, C);
        let values = samples.values.expect("visibilities").send(&self.device);
        let buffers = self.upload(samples.positions, &samples.subgrids);
        let pixels = buffers.subgrids * self.area();
        let images = (self.device.client).empty(count * pixels * 2 * size_of::<T>());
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
                BufferArg::from_raw_parts(images.clone(), count * pixels),
                buffers.subgrids,
                self.size,
                T::PRECISION.terms,
                C,
            );
        }
        for image in 0..count {
            if self.native {
                self.add::<T, Native<T>>(stack, &buffers, &images, image);
            } else {
                self.add::<T, Exchange<T::Turns>>(stack, &buffers, &images, image);
            }
        }
    }

    /// Adds all subgrids to the grid of one image.
    fn add<T: Real, A: Accumulate>(
        &self,
        stack: &Stack,
        buffers: &Buffers,
        images: &Handle,
        image: usize,
    ) {
        let pixels = stack.grids.len() * buffers.subgrids * self.area();
        let [rows, columns] = stack.shape.cells;
        let remainders = stack.remainders(image).map_or_else(
            // The kernel does not use it.
            || (self.device.client.empty(size_of::<T>()), 1),
            |remainders| (remainders.clone(), 2 * rows * columns),
        );
        // SAFETY: As above. Rows and columns wrap around at the size of the grid.
        unsafe {
            add::launch_unchecked::<T, T::Turns, A>(
                &self.device.client,
                workgroups(buffers.subgrids),
                CubeDim::new_1d(to_u32(UNITS)),
                stack.shape.addresses(),
                BufferArg::from_raw_parts(buffers.origins.clone(), buffers.subgrids),
                BufferArg::from_raw_parts(images.clone(), pixels),
                BufferArg::from_raw_parts(self.twiddles.clone(), self.size),
                BufferArg::from_raw_parts(stack.grids[image].clone(), 2 * rows * columns),
                BufferArg::from_raw_parts(remainders.0, remainders.1),
                image * buffers.subgrids,
                buffers.subgrids,
                rows,
                columns,
                0,
                self.size,
                stack.remainders(image).is_some(),
            );
        }
    }

    /// Reads visibilities from the grids of a stack.
    ///
    /// # Panics
    ///
    /// Panics if the number of correlations does not suit the responses or the stack.
    #[must_use]
    pub fn degrid<T: Real, const C: usize>(
        &self,
        stack: &Stack,
        samples: SubgridSamples<T, C>,
    ) -> Download<'_, [Complex<T>; C]> {
        let count = self.images(stack, C);
        let buffers = self.upload(samples.positions, &samples.subgrids);
        let pixels = buffers.subgrids * self.area();
        let mut images = (self.device.client).empty(count * pixels * 2 * size_of::<T>());
        for image in 0..count {
            self.load::<T>(stack, &buffers, &images, image);
        }
        if self.responses.is_some() {
            images = self.respond::<T>(&buffers, images, C);
        }
        let values = self
            .device
            .client
            .empty(buffers.count * 2 * C * size_of::<T>());
        // SAFETY: As above. Each visibility belongs to one of the subgrids.
        unsafe {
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

    /// Transforms the parts of the grid of one image that the subgrids cover.
    fn load<T: Real>(&self, stack: &Stack, buffers: &Buffers, images: &Handle, image: usize) {
        let [rows, columns] = stack.shape.cells;
        let pixels = stack.grids.len() * buffers.subgrids * self.area();
        // SAFETY: As above.
        unsafe {
            load::launch_unchecked::<T>(
                &self.device.client,
                workgroups(buffers.subgrids),
                CubeDim::new_1d(to_u32(UNITS)),
                stack.shape.addresses(),
                BufferArg::from_raw_parts(buffers.origins.clone(), buffers.subgrids),
                BufferArg::from_raw_parts(stack.grids[image].clone(), rows * columns),
                BufferArg::from_raw_parts(self.twiddles.clone(), self.size),
                BufferArg::from_raw_parts(self.pixels.clone(), self.area()),
                BufferArg::from_raw_parts(images.clone(), pixels),
                image * buffers.subgrids,
                buffers.subgrids,
                rows,
                columns,
                self.size,
            );
        }
    }

    /// Applies the responses to coarse images. Returns those of the correlations.
    fn respond<T: Real>(&self, buffers: &Buffers, images: Handle, correlations: usize) -> Handle {
        let pixels = buffers.subgrids * self.area();
        let apparent = (self.device.client).empty(pixels * 2 * correlations * size_of::<T>());
        let count = if correlations == 4 { 4 } else { 1 };
        // SAFETY: As above.
        unsafe {
            respond::launch_unchecked::<T>(
                &self.device.client,
                workgroups(pixels / UNITS),
                CubeDim::new_1d(to_u32(UNITS)),
                2 * correlations,
                BufferArg::from_raw_parts(buffers.ranges.clone(), buffers.subgrids),
                self.responses(),
                BufferArg::from_raw_parts(images, count * pixels),
                BufferArg::from_raw_parts(apparent.clone(), pixels),
                buffers.subgrids,
                self.size,
                correlations,
            );
        }
        apparent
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

/// `∑ p q*` over two complex numbers each.
#[cube]
fn correlate<F: Float>(p: Vector<F, Const<4>>, q: Vector<F, Const<4>>) -> Pair<F> {
    let (a, b) = (p.extract(0usize), p.extract(1usize));
    let (c, d) = (p.extract(2usize), p.extract(3usize));
    let (e, f) = (q.extract(0usize), q.extract(1usize));
    let (g, h) = (q.extract(2usize), q.extract(3usize));
    pair::<F>(a * e + b * f + c * g + d * h, b * e - a * f + d * g - c * h)
}

/// A row of a complex 2 × 2 matrix.
type Row<F> = Vector<F, Const<4>>;

#[cube]
fn row<F: Float>(a: Pair<F>, b: Pair<F>) -> Row<F> {
    let mut value = Row::<F>::empty();
    value.insert(0usize, a.extract(0usize));
    value.insert(1usize, a.extract(1usize));
    value.insert(2usize, b.extract(0usize));
    value.insert(3usize, b.extract(1usize));
    value
}

/// Conjugate transpose of a matrix.
#[cube]
fn adjoint<F: Float>(x: Row<F>, y: Row<F>) -> (Row<F>, Row<F>) {
    (
        row::<F>(
            pair::<F>(x.extract(0usize), -x.extract(1usize)),
            pair::<F>(y.extract(0usize), -y.extract(1usize)),
        ),
        row::<F>(
            pair::<F>(x.extract(2usize), -x.extract(3usize)),
            pair::<F>(y.extract(2usize), -y.extract(3usize)),
        ),
    )
}

/// The matrix `P M Qᴴ`, given the rows of the three matrices.
#[cube]
fn sandwich<F: Float>(
    p: (Row<F>, Row<F>),
    m: (Row<F>, Row<F>),
    q: (Row<F>, Row<F>),
) -> (Row<F>, Row<F>) {
    // The rows of (M Qᴴ)ᴴ.
    let (a, b) = (
        row::<F>(correlate::<F>(m.0, q.0), correlate::<F>(m.0, q.1)),
        row::<F>(correlate::<F>(m.1, q.0), correlate::<F>(m.1, q.1)),
    );
    let (a, b) = adjoint::<F>(a, b);
    (
        row::<F>(correlate::<F>(p.0, a), correlate::<F>(p.0, b)),
        row::<F>(correlate::<F>(p.1, a), correlate::<F>(p.1, b)),
    )
}

/// The response of a station to both polarisations of the sky, by feed.
#[cube]
fn response<F: Float>(responses: &[Vector<f32, Const<4>>], index: usize) -> (Row<F>, Row<F>) {
    (
        Row::<F>::cast_from(responses[2 * index]),
        Row::<F>::cast_from(responses[2 * index + 1]),
    )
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
    #[comptime] correlations: usize,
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
    let first = pair::<F>(sum.extract(0usize), sum.extract(1usize)) * Vector::new(taper);
    if comptime!(correlations == 1) {
        images[index] = first;
    } else {
        let p = response::<F>(responses, range.extract(2usize) as usize * area + pixel);
        let q = response::<F>(responses, range.extract(3usize) as usize * area + pixel);
        // Images are averages of correlations.
        let half = Vector::new(F::new(0.5_f32));
        if comptime!(correlations == 2) {
            let second = pair::<F>(sum.extract(2usize), sum.extract(3usize)) * Vector::new(taper);
            // The conjugate of what a visibility measures.
            let x = correlate::<F>(q.0, p.0);
            let y = correlate::<F>(q.1, p.1);
            let (a, b) = multiply::<F>(first.extract(0usize), first.extract(1usize), x);
            let (c, d) = multiply::<F>(second.extract(0usize), second.extract(1usize), y);
            images[index] = pair::<F>(a + c, b + d) * half;
        } else {
            let scale = Vector::new(taper);
            let xy = pair::<F>(sum.extract(2usize), sum.extract(3usize)) * scale;
            let yx = pair::<F>(sum.extract(4usize), sum.extract(5usize)) * scale;
            let yy = pair::<F>(sum.extract(6usize), sum.extract(7usize)) * scale;
            let measured = (row::<F>(first, xy), row::<F>(yx, yy));
            // The coherency on the sky.
            let (x, y) = sandwich::<F>(adjoint::<F>(p.0, p.1), measured, adjoint::<F>(q.0, q.1));
            let xx = pair::<F>(x.extract(0usize), x.extract(1usize));
            let xy = pair::<F>(x.extract(2usize), x.extract(3usize));
            let yx = pair::<F>(y.extract(0usize), y.extract(1usize));
            let yy = pair::<F>(y.extract(2usize), y.extract(3usize));
            let area = subgrids * area;
            images[index] = (xx + yy) * half;
            images[area + index] = (xx - yy) * half;
            images[2 * area + index] = (xy + yx) * half;
            // V = i (YX − XY) / 2
            let difference = (xy - yx) * half;
            images[3 * area + index] =
                pair::<F>(difference.extract(1usize), -difference.extract(0usize));
        }
    }
}

/// Applies the responses to coarse images of Stokes I, or of I, Q, U and V. This gives the correlations.
#[cube(launch_unchecked)]
fn respond<F: Float, N: Size>(
    ranges: &[Vector<u32, Const<4>>],
    responses: &[Vector<f32, Const<4>>],
    images: &[Pair<F>],
    apparent: &mut [Vector<F, N>],
    subgrids: usize,
    #[comptime] size: usize,
    #[comptime] correlations: usize,
) {
    let area = comptime!(size * size);
    let index = group() * UNITS + UNIT_POS as usize;
    let (subgrid, pixel) = (index / area, index % area);
    if subgrid >= subgrids {
        terminate!();
    }
    let range = ranges[subgrid];
    let p = response::<F>(responses, range.extract(2usize) as usize * area + pixel);
    let q = response::<F>(responses, range.extract(3usize) as usize * area + pixel);
    let mut value = Vector::<F, N>::empty();
    if comptime!(correlations == 2) {
        let intensity = images[index];
        let (re, im) = (intensity.extract(0usize), intensity.extract(1usize));
        let (a, b) = multiply::<F>(re, im, correlate::<F>(p.0, q.0));
        let (c, d) = multiply::<F>(re, im, correlate::<F>(p.1, q.1));
        value.insert(0usize, a);
        value.insert(1usize, b);
        value.insert(2usize, c);
        value.insert(3usize, d);
    } else {
        let area = subgrids * area;
        let (i, q_) = (images[index], images[area + index]);
        let (u, v) = (images[2 * area + index], images[3 * area + index]);
        let iv = pair::<F>(-v.extract(1usize), v.extract(0usize));
        let sky = (row::<F>(i + q_, u + iv), row::<F>(u - iv, i - q_));
        let (x, y) = sandwich::<F>(p, sky, q);
        #[unroll]
        for lane in 0..4usize {
            value.insert(lane, x.extract(lane));
            value.insert(comptime!(lane + 4), y.extract(lane));
        }
    }
    apparent[index] = value;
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

/// What rounding takes from the sum of two numbers.
///
/// Compilers may reorder sums, which would always give zero. Metal does so by default, and some Vulkan drivers do
/// too. An operation on the bits of each result prevents this. It changes nothing, because `zero` is zero, but
/// this is only known at run time.
#[cube]
fn remainder<F: Float, I: Int>(a: F, b: F, zero: I) -> F {
    let sum = keep::<F, I>(a + b, zero);
    let rounded = keep::<F, I>(sum - a, zero);
    let kept = keep::<F, I>(sum - rounded, zero);
    keep::<F, I>(a - kept, zero) + keep::<F, I>(b - rounded, zero)
}

#[cube]
fn keep<F: Float, I: Int>(value: F, zero: I) -> F {
    F::reinterpret(I::reinterpret(value) ^ zero)
}

/// Transforms the images from an offset on and adds them to the grid. A workgroup does this for one subgrid.
#[expect(
    clippy::too_many_arguments,
    reason = "a kernel gets its data as separate arguments"
)]
#[cube(launch_unchecked, address_type = "dynamic")]
fn add<F: Float, I: Int, A: Accumulate>(
    origins: &[Vector<u32, Const<2>>],
    images: &[Pair<F>],
    twiddles: &[Pair<F>],
    grid: &[Atomic<A::Cell>],
    remainders: &[Atomic<A::Cell>],
    offset: usize,
    subgrids: usize,
    rows: usize,
    columns: usize,
    zero: u32,
    #[comptime] size: usize,
    #[comptime] has_remainders: bool,
) {
    let subgrid = group();
    if subgrid >= subgrids {
        terminate!();
    }
    let runs = comptime!(size * size / UNITS);
    let first = (offset + subgrid) * comptime!(size * size);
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
    let zero = I::cast_from(zero);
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
        let old_re = A::add::<F>(&grid[target], re);
        let old_im = A::add::<F>(&grid[target + 1], im);
        if comptime!(has_remainders) {
            A::add::<F>(&remainders[target], remainder::<F, I>(old_re, re, zero));
            A::add::<F>(&remainders[target + 1], remainder::<F, I>(old_im, im, zero));
        }
    }
}

/// Transforms parts of the grid to images from an offset on, and applies the taper.
#[expect(
    clippy::too_many_arguments,
    reason = "a kernel gets its data as separate arguments"
)]
#[cube(launch_unchecked, address_type = "dynamic")]
fn load<F: Float>(
    origins: &[Vector<u32, Const<2>>],
    grid: &[Pair<F>],
    twiddles: &[Pair<F>],
    pixels: &[Pair<F>],
    images: &mut [Pair<F>],
    offset: usize,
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
        images[(offset + subgrid) * area + pixel] = pair::<F>(re * taper, im * taper);
    }
}
