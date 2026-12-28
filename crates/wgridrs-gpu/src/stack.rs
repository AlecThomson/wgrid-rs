//! The w-planes of one transform, which share a grid.

use cubecl::prelude::*;
use cubecl::server::Handle;
use num_complex::Complex;

use crate::device::{Device, Download, Error, Real, UNITS, group, to_u32, workgroups};
use crate::fft::Fft;
use crate::sampling::Samples;
use crate::sky::SkyBuffers;

/// Direction of a transform.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Direction {
    /// Gridding, with a positive sign in the exponent.
    ToImage,
    /// Degridding, with a negative sign.
    ToGrid,
}

/// Consecutive cells along a periodic axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Window {
    /// Index of the first cell, below the size of the axis.
    pub first: usize,
    /// Number of cells, up to the size of the axis.
    pub count: usize,
}

/// Dimensions of the grid and the image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Shape {
    /// Number of rows and columns. A tile and the kernel have to fit in either direction.
    pub cells: [usize; 2],
    /// Rows that hold visibilities.
    pub occupied: Window,
    /// Rows and columns of the transform that belong to the image. Pixels are stored in this order.
    pub image: [Window; 2],
    /// Whether the image has a w-screen.
    pub screened: bool,
}

impl Shape {
    const fn pixels(&self) -> usize {
        self.image[0].count * self.image[1].count
    }

    /// How kernels count cells.
    pub(crate) const fn addresses(&self) -> AddressType {
        addresses(2 * self.cells[0] * self.cells[1])
    }
}

/// Phase of the w-screen for gridding, in turns from [`Real::turns`].
#[derive(Debug, Clone)]
pub struct Screen<I> {
    /// Phase of each pixel on the first plane, plus half a turn.
    pub start: Vec<I>,
    /// Difference of the phase from one plane to the next.
    pub step: Vec<I>,
}

/// Visibilities on the device that share their first w-plane.
#[derive(Debug)]
pub struct Batch {
    pub(crate) count: usize,
    pub(crate) chunks: usize,
    /// First visibility of each chunk, and the total.
    pub(crate) starts: Handle,
    pub(crate) origins: Handle,
    pub(crate) positions: Handle,
    pub(crate) values: Handle,
}

impl Batch {
    /// Starts to copy the values of the visibilities to the host.
    #[must_use]
    pub fn values<T: Real>(self, device: &Device) -> Download<'_, Complex<T>> {
        device.download(self.values)
    }
}

/// Images on the device, each with its grid.
#[derive(Debug)]
pub struct Stack {
    pub(crate) device: Device,
    pub(crate) shape: Shape,
    fft: Fft,
    pub(crate) grids: Vec<Handle>,
    /// Memory for the transforms, one for all grids or one for each. The latter hold the
    /// [remainders](Self::keep_remainders) before a transform.
    scratch: Vec<Handle>,
    has_remainders: bool,
    images: Vec<Handle>,
    /// Phase of the first plane in turns, and the step from one plane to the next.
    screen: Option<[Handle; 2]>,
}

impl Stack {
    /// Checks that a device can hold a stack with a number of images. `shared` is the memory in bytes that the workgroups
    /// need to put visibilities on the grid, and `other` what is on the device besides the stack.
    ///
    /// # Errors
    ///
    /// Fails if it does not fit, or if the device lacks the precision.
    pub fn check<T: Real>(
        device: &Device,
        cells: [usize; 2],
        pixels: [usize; 2],
        images: usize,
        shared: usize,
        other: usize,
    ) -> Result<(), Error> {
        let grid = 2 * cells[0] * cells[1] * size_of::<T>();
        let scratch = if Self::needs_remainders::<T>() {
            images
        } else {
            1
        };
        let image = pixels[0] * pixels[1] * size_of::<T>();
        device.check::<T>(
            grid,
            // The w-screen takes up as much as two images.
            (images + scratch) * grid + (images + 2) * image + other,
            shared,
        )
    }

    /// Allocates a stack for a number of images. They are zero if their pixels are absent.
    ///
    /// # Panics
    ///
    /// Panics if the pixels do not match the number or the shape, or if a dimension of the grid does not come from
    /// [`crate::size_at_least`].
    #[must_use]
    pub fn new<T: Real>(
        device: &Device,
        shape: &Shape,
        direction: Direction,
        images: usize,
        pixels: Option<Vec<Vec<T>>>,
    ) -> Self {
        let size = shape.pixels();
        let cells = shape.cells[0] * shape.cells[1];
        let grid = || device.allocate(cells * 2 * size_of::<T>());
        let scratch = grid();
        let grids: Vec<Handle> = std::iter::repeat_with(grid).take(images).collect();
        let empty = || {
            let buffer = device.client.empty(size * size_of::<T>());
            clear::<T>(device, &buffer, 0, size);
            buffer
        };
        let upload = |image: Vec<T>| {
            assert_eq!(image.len(), size, "size of the image");
            device.upload(image)
        };
        let images: Vec<Handle> = pixels.map_or_else(
            || std::iter::repeat_with(empty).take(images).collect(),
            |pixels| pixels.into_iter().map(upload).collect(),
        );
        assert_eq!(images.len(), grids.len(), "number of images");
        let stack = Self {
            device: device.clone(),
            shape: *shape,
            fft: Fft::new::<T>(device, shape, direction),
            grids,
            scratch: vec![scratch],
            has_remainders: false,
            images,
            screen: None,
        };
        if direction == Direction::ToImage {
            stack.clear_grids::<T>();
        }
        stack
    }

    /// Whether subgrids are added with [remainders](Self::keep_remainders).
    const fn needs_remainders<T>() -> bool {
        size_of::<T>() < size_of::<f64>()
    }

    /// Adds up what rounding takes from the sums in the grids, and corrects these before a transform. Double
    /// precision does not need this.
    ///
    /// Otherwise, the error of a cell grows with the number of subgrids that cover it, and the taper amplifies it
    /// at the edge of the image.
    pub fn keep_remainders<T: Real>(&mut self) {
        if !Self::needs_remainders::<T>() {
            return;
        }
        let size = 2 * self.shape.cells[0] * self.shape.cells[1] * size_of::<T>();
        self.scratch
            .resize_with(self.grids.len(), || self.device.allocate(size));
        self.has_remainders = true;
        self.clear_grids::<T>();
    }

    /// The remainders of a grid, if they are kept.
    pub(crate) fn remainders(&self, image: usize) -> Option<&Handle> {
        self.has_remainders.then(|| &self.scratch[image])
    }

    /// Sets the w-screen.
    ///
    /// # Panics
    ///
    /// Panics if it does not have the size of the image.
    pub fn set_screen<T: Real>(&mut self, screen: Screen<T::Turns>) {
        self.screen = Some([screen.start, screen.step].map(|turns| {
            assert_eq!(turns.len(), self.shape.pixels(), "size of the screen");
            self.device.upload(turns)
        }));
    }

    /// Computes the w-screen on the device.
    ///
    /// `phase` has the phase on the plane that counts as the first, and its step from one plane to
    /// the next. Both are in turns per unit of the tilted and shifted `n − 1`.
    pub fn compute_screen<T: Real>(&mut self, sky: &SkyBuffers, phase: [f64; 2]) {
        self.screen = Some(sky.screen::<T>(&self.device, phase));
    }

    /// Corrects the images on the device.
    pub fn correct<T: Real>(&self, sky: &SkyBuffers) {
        for image in &self.images {
            sky.correct::<T>(&self.device, image);
        }
    }

    /// Copies visibilities to the device.
    ///
    /// # Panics
    ///
    /// Panics if there are no visibilities, or the arrays have different lengths.
    #[must_use]
    pub fn upload<T: Real>(&self, samples: Samples<T>) -> Batch {
        let count = samples.positions.len();
        assert!(count > 0 && !samples.chunks.is_empty(), "visibilities");
        let chunks = &samples.chunks;
        let starts: Vec<u32> = (chunks.iter().map(|chunk| chunk.start))
            .chain([to_u32(count)])
            .collect();
        let origins: Vec<[u32; 2]> = chunks.iter().map(|chunk| chunk.origin).collect();
        let values = samples.values.map_or_else(
            || {
                let buffer = self.device.client.empty(count * 2 * size_of::<T>());
                clear::<T>(&self.device, &buffer, 0, 2 * count);
                buffer
            },
            |values| {
                assert_eq!(values.len(), count, "number of values");
                values.send(&self.device)
            },
        );
        Batch {
            count,
            chunks: chunks.len(),
            starts: self.device.upload(starts),
            origins: self.device.upload(origins),
            positions: samples.positions.send(&self.device),
            values,
        }
    }

    /// Transforms between the grids and the images, in the direction of the stack.
    ///
    /// `plane` counts from the one that the screen starts on. To the image, this adds the transform
    /// and clears the grids. To the grid, it overwrites the occupied rows.
    ///
    /// # Panics
    ///
    /// Panics if the w-screen is missing.
    pub fn transform<T: Real>(&self, plane: usize) {
        for (i, (grid, image)) in self.grids.iter().zip(&self.images).enumerate() {
            let scratch = self.scratch.get(i).unwrap_or(&self.scratch[0]);
            if self.has_remainders {
                for (first, count) in self.occupied() {
                    add::<T>(&self.device, grid, scratch, first, count);
                }
            }
            self.fft.run::<T>(
                &self.device,
                [grid, scratch],
                image,
                self.screen.as_ref(),
                plane,
            );
        }
        if self.fft.direction() == Direction::ToImage {
            self.clear_grids::<T>();
        }
    }

    /// Starts to copy the images to the host, one after the other.
    pub fn images<T: Real>(&self) -> impl Iterator<Item = Download<'_, T>> {
        (self.images.iter()).map(|image| self.device.download(image.clone()))
    }

    /// The occupied rows of a grid as one or two ranges, each with its first number and their count.
    fn occupied(&self) -> impl Iterator<Item = (usize, usize)> {
        let [rows, columns] = self.shape.cells;
        let Window { first, count } = self.shape.occupied;
        let before_end = count.min(rows - first);
        [(first, before_end), (0, count - before_end)]
            .into_iter()
            .filter(|&(_, count)| count > 0)
            .map(move |(first, count)| (2 * first * columns, 2 * count * columns))
    }

    /// Sets the occupied rows of the grids and their remainders to zero.
    fn clear_grids<T: Real>(&self) {
        let remainders = self.scratch.iter().filter(|_| self.has_remainders);
        for grid in self.grids.iter().chain(remainders) {
            for (first, count) in self.occupied() {
                clear::<T>(&self.device, grid, first, count);
            }
        }
    }
}

/// Sets part of a buffer to zero.
fn clear<T: Real>(device: &Device, buffer: &Handle, first: usize, count: usize) {
    // More than one element per unit, to stay within the number of workgroups.
    let groups = count.div_ceil(UNITS * RUN);
    // SAFETY: The kernel stays below `first + count`, which is within the buffer.
    unsafe {
        fill::launch_unchecked::<T>(
            &device.client,
            workgroups(groups),
            CubeDim::new_1d(to_u32(UNITS)),
            addresses(first + count),
            BufferArg::from_raw_parts(buffer.clone(), first + count),
            first,
            first + count,
        );
    }
}

/// Adds part of a buffer to the same part of another one.
fn add<T: Real>(device: &Device, buffer: &Handle, other: &Handle, first: usize, count: usize) {
    let groups = count.div_ceil(UNITS * RUN);
    // SAFETY: As above, for both buffers.
    unsafe {
        accumulate::launch_unchecked::<T>(
            &device.client,
            workgroups(groups),
            CubeDim::new_1d(to_u32(UNITS)),
            addresses(first + count),
            BufferArg::from_raw_parts(buffer.clone(), first + count),
            BufferArg::from_raw_parts(other.clone(), first + count),
            first,
            first + count,
        );
    }
}

/// Number of elements that a unit sets to zero or adds.
const RUN: usize = 16;

/// How kernels count this many numbers. They only use 64 bits if necessary.
const fn addresses(numbers: usize) -> AddressType {
    // [`fill`] counts past the end by less than a workgroup sets to zero.
    if numbers > u32::MAX as usize - UNITS * RUN {
        AddressType::U64
    } else {
        AddressType::U32
    }
}

#[cube(launch_unchecked, address_type = "dynamic")]
fn fill<F: Float>(buffer: &mut [F], first: usize, end: usize) {
    let start = first + group() * UNITS * RUN + UNIT_POS as usize;
    #[unroll]
    for i in 0..RUN {
        let index = start + i * UNITS;
        if index < end {
            buffer[index] = F::new(0.0_f32);
        }
    }
}

#[cube(launch_unchecked, address_type = "dynamic")]
fn accumulate<F: Float>(buffer: &mut [F], other: &[F], first: usize, end: usize) {
    let start = first + group() * UNITS * RUN + UNIT_POS as usize;
    #[unroll]
    for i in 0..RUN {
        let index = start + i * UNITS;
        if index < end {
            buffer[index] += other[index];
        }
    }
}

#[cfg(all(
    test,
    any(
        feature = "cuda",
        feature = "hip",
        feature = "metal",
        feature = "vulkan"
    )
))]
mod tests {
    use num_complex::Complex;
    use rustfft::FftPlanner;

    use super::{Direction, Screen, Shape, Stack, Window, clear};
    use crate::{Chunk, Convolution, Device, Error, Real, Samples};

    const SHAPE: Shape = Shape {
        cells: [154, 104],
        occupied: Window {
            first: 120,
            count: 60,
        },
        image: [
            Window {
                first: 104,
                count: 100,
            },
            Window {
                first: 74,
                count: 60,
            },
        ],
        screened: true,
    };

    /// Numbers that look random, in `[−1/2, 1/2)`.
    fn numbers(count: usize, seed: f64) -> Vec<f64> {
        (0..count)
            .map(|i| ((i as f64 + seed) * 0.618_033_988_75 + (i * i) as f64 * 0.37).fract() - 0.5)
            .collect()
    }

    /// The two-dimensional transform without shortcuts.
    fn transform(grid: &mut [Complex<f64>], [rows, columns]: [usize; 2], direction: Direction) {
        let mut planner = FftPlanner::new();
        let mut plan = |size| match direction {
            Direction::ToImage => planner.plan_fft_inverse(size),
            Direction::ToGrid => planner.plan_fft_forward(size),
        };
        plan(columns).process(grid);
        let mut transposed: Vec<_> = (0..columns)
            .flat_map(|column| (0..rows).map(move |row| (row, column)))
            .map(|(row, column)| grid[row * columns + column])
            .collect();
        plan(rows).process(&mut transposed);
        for (i, value) in grid.iter_mut().enumerate() {
            *value = transposed[i % columns * rows + i / columns];
        }
    }

    /// Cell of a row and column within two windows.
    fn cell(shape: &Shape, windows: [Window; 2], position: [usize; 2]) -> usize {
        let [row, column] =
            std::array::from_fn(|i| (windows[i].first + position[i]) % shape.cells[i]);
        row * shape.cells[1] + column
    }

    fn positions([rows, columns]: [usize; 2]) -> impl Iterator<Item = [usize; 2]> {
        (0..rows).flat_map(move |row| (0..columns).map(move |column| [row, column]))
    }

    fn check_transforms<T: Real + rustfft::FftNum>(tolerance: f64) {
        let device = Device::open(0).expect("a GPU");
        let widen = |x: T| rustfft::num_traits::ToPrimitive::to_f64(&x).expect("a number");
        let whole = [
            SHAPE.occupied,
            Window {
                first: 0,
                count: SHAPE.cells[1],
            },
        ];
        let plane = 3;
        let pixels = SHAPE.image[0].count * SHAPE.image[1].count;
        for screened in [false, true] {
            let shape = Shape { screened, ..SHAPE };
            let (start, step) = (numbers(pixels, 0.3), numbers(pixels, 0.7));
            let phasors: Vec<_> = (start.iter().zip(&step))
                .map(|(start, step)| {
                    let turns = if screened {
                        start + plane as f64 * step
                    } else {
                        0.0
                    };
                    Complex::from_polar(1.0, std::f64::consts::TAU * turns)
                })
                .collect();
            let screen = screened.then(|| Screen {
                start: start.iter().map(|x| T::turns(x + 0.5)).collect(),
                step: step.iter().map(|&x| T::turns(x)).collect(),
            });

            let mut expected = vec![Complex::ZERO; shape.cells[0] * shape.cells[1]];
            let values = numbers(2 * expected.len(), 0.1);
            for position in positions(whole.map(|window| window.count)) {
                let cell = cell(&shape, whole, position);
                expected[cell] = Complex::new(values[2 * cell], values[2 * cell + 1]);
            }
            let grid: Vec<Complex<T>> = (expected.iter())
                .map(|z| Complex::new(T::narrow(z.re), T::narrow(z.im)))
                .collect();
            let mut stack = Stack::new::<T>(&device, &shape, Direction::ToImage, 1, None);
            if let Some(screen) = screen.clone() {
                stack.set_screen::<T>(screen);
            }
            stack.grids[0] = device.upload(grid);
            stack.transform::<T>(plane);
            let cleared = device
                .download::<T>(stack.grids[0].clone())
                .read(<[T]>::to_vec)
                .expect("a working GPU");
            transform(&mut expected, shape.cells, Direction::ToImage);
            let actual = stack
                .images::<T>()
                .next()
                .expect("an image")
                .read(<[T]>::to_vec)
                .expect("a working GPU");
            let scale = (expected.len() as f64).sqrt();
            for (pixel, position) in positions(shape.image.map(|w| w.count)).enumerate() {
                let value = expected[cell(&shape, shape.image, position)] * phasors[pixel];
                let error = (widen(actual[pixel]) - value.re).abs() / scale;
                assert!(error < tolerance, "pixel {position:?}: {error:e}");
            }
            for row in 0..shape.occupied.count {
                let start = 2 * cell(&shape, whole, [row, 0]);
                let zero = T::narrow(0.0);
                assert!((cleared[start..start + 2 * shape.cells[1]].iter()).all(|&x| x == zero));
            }

            let image: Vec<T> = numbers(pixels, 0.2).into_iter().map(T::narrow).collect();
            let mut stack = Stack::new::<T>(
                &device,
                &shape,
                Direction::ToGrid,
                1,
                Some(vec![image.clone()]),
            );
            if let Some(screen) = screen {
                stack.set_screen::<T>(screen);
            }
            stack.transform::<T>(plane);
            let actual = (device.download::<Complex<T>>(stack.grids[0].clone()))
                .read(<[Complex<T>]>::to_vec)
                .expect("a working GPU");
            let mut expected = vec![Complex::ZERO; shape.cells[0] * shape.cells[1]];
            for (pixel, position) in positions(shape.image.map(|w| w.count)).enumerate() {
                expected[cell(&shape, shape.image, position)] =
                    phasors[pixel].conj() * widen(image[pixel]);
            }
            transform(&mut expected, shape.cells, Direction::ToGrid);
            for position in positions(whole.map(|window| window.count)) {
                let cell = cell(&shape, whole, position);
                let value = Complex::new(widen(actual[cell].re), widen(actual[cell].im));
                let error = (value - expected[cell]).norm() / scale;
                assert!(error < tolerance, "cell {position:?}: {error:e}");
            }
        }
    }

    #[test]
    fn transforms_match_rustfft_in_single_precision() {
        check_transforms::<f32>(1e-6);
    }

    #[test]
    #[cfg_attr(feature = "metal", ignore = "needs double precision")]
    fn transforms_match_rustfft_in_double_precision() {
        check_transforms::<f64>(1e-14);
    }

    #[test]
    fn check_counts_the_image() {
        let device = Device::open(0).expect("a GPU");
        // The grid is small, but no device has this much memory for the image and its w-screen.
        let (cells, pixels) = ([64; 2], [1 << 20; 2]);
        let bytes = 4 * (2 * 2 * 64 * 64 + 3 * (1 << 40));
        assert_eq!(
            Stack::check::<f32>(&device, cells, pixels, 1, 0, 0),
            Err(Error::Memory(bytes))
        );
        assert_eq!(Stack::check::<f32>(&device, cells, cells, 1, 0, 0), Ok(()));
    }

    /// Grids one visibility onto four planes. Its value takes up `size` bytes, of which only the
    /// first are used.
    fn grid_one(device: &Device, size: usize) -> Result<Vec<f32>, Error> {
        let shape = Shape {
            screened: false,
            ..SHAPE
        };
        let polynomials = vec![vec![1.0; 8]; 4];
        let convolution = Convolution::new(device, &polynomials, false);
        let stack = Stack::new::<f32>(device, &shape, Direction::ToImage, 1, None);
        let mut batch = stack.upload(Samples {
            positions: device.staging::<[f32; 4]>(1),
            values: None,
            chunks: vec![Chunk {
                start: 0,
                origin: [0, 0],
            }],
        });
        batch.values = device.client.empty(size);
        clear::<f32>(device, &batch.values, 0, 2);
        for plane in 0..4 {
            convolution.grid::<f32>(&stack, &batch, 0);
            stack.transform::<f32>(plane);
        }
        stack
            .images::<f32>()
            .next()
            .expect("an image")
            .read(<[f32]>::to_vec)
    }

    #[test]
    fn failures_reach_the_result_and_no_other() {
        let device = Device::open(0).expect("a GPU");
        // No device has this much memory.
        let size = 1 << 50;
        for _ in 0..2 {
            assert_eq!(grid_one(&device, size), Err(Error::Memory(size)));
            let image = grid_one(&device, 8).expect("a working GPU");
            assert!(image.iter().all(|&x| x == 0.0));
        }
    }
}
