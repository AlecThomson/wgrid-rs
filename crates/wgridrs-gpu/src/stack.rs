//! The w-planes of one transform, which share a grid.

use cubecl::prelude::*;
use cubecl::server::Handle;
use num_complex::Complex;

use crate::device::{Device, Download, Error, Real, UNITS, group, to_u32, workgroups};
use crate::fft::Fft;
use crate::sampling::{Coefficients, Samples};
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

/// A grid and an image on the device.
#[derive(Debug)]
pub struct Stack {
    device: Device,
    pub(crate) shape: Shape,
    coefficients: Coefficients,
    fft: Fft,
    pub(crate) grid: Handle,
    scratch: Handle,
    image: Handle,
    /// Phase of the first plane in turns, and the step from one plane to the next.
    screen: Option<[Handle; 2]>,
}

impl Stack {
    /// Checks that a device can hold a stack.
    ///
    /// # Errors
    ///
    /// Fails if it does not fit, or if the device lacks the precision.
    pub fn check<T: Real>(
        device: &Device,
        cells: [usize; 2],
        pixels: [usize; 2],
        support: usize,
    ) -> Result<(), Error> {
        let grid = 2 * cells[0] * cells[1] * size_of::<T>();
        let image = pixels[0] * pixels[1] * size_of::<T>();
        device.check::<T>(
            grid,
            // The w-screen takes up as much as two images.
            2 * grid + 3 * image,
            Coefficients::shared_memory::<T>(support),
        )
    }

    /// Allocates a stack.
    ///
    /// `polynomials` holds the coefficients of the kernel in each cell under it, by descending
    /// order. The image is zero if absent.
    ///
    /// # Panics
    ///
    /// Panics if the arrays do not match the shape, or if a dimension of the grid does not come from
    /// [`crate::size_at_least`].
    #[must_use]
    pub fn new<T: Real>(
        device: &Device,
        shape: &Shape,
        direction: Direction,
        polynomials: &[Vec<T>],
        image: Option<Vec<T>>,
    ) -> Self {
        let pixels = shape.pixels();
        let cells = shape.cells[0] * shape.cells[1];
        let grid = device.allocate(cells * 2 * size_of::<T>());
        let scratch = device.allocate(cells * 2 * size_of::<T>());
        let image = image.map_or_else(
            || {
                let buffer = device.client.empty(pixels * size_of::<T>());
                clear::<T>(device, &buffer, 0, pixels);
                buffer
            },
            |image| {
                assert_eq!(image.len(), pixels, "size of the image");
                device.upload(image)
            },
        );
        let stack = Self {
            device: device.clone(),
            shape: *shape,
            coefficients: Coefficients::new(device, polynomials, shape.screened),
            fft: Fft::new::<T>(device, shape, direction),
            grid,
            scratch,
            image,
            screen: None,
        };
        if direction == Direction::ToImage {
            stack.clear_grid::<T>();
        }
        stack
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

    /// Corrects the image on the device.
    pub fn correct<T: Real>(&self, sky: &SkyBuffers) {
        sky.correct::<T>(&self.device, &self.image);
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

    /// Adds visibilities to the grid. `depth` counts the planes from the first of the batch.
    pub fn grid<T: Real>(&self, batch: &Batch, depth: usize) {
        self.coefficients
            .grid::<T>(&self.device, &self.shape, batch, depth, &self.grid);
    }

    /// Adds what the visibilities read from the grid to their values.
    pub fn degrid<T: Real>(&self, batch: &Batch, depth: usize) {
        self.coefficients
            .degrid::<T>(&self.device, &self.shape, batch, depth, &self.grid);
    }

    /// Transforms between the grid and the image, in the direction of the stack.
    ///
    /// `plane` counts from the one that the screen starts on. To the image, this adds the transform
    /// and clears the grid. To the grid, it overwrites the occupied rows.
    ///
    /// # Panics
    ///
    /// Panics if the w-screen is missing.
    pub fn transform<T: Real>(&self, plane: usize) {
        self.fft.run::<T>(
            &self.device,
            [&self.grid, &self.scratch],
            &self.image,
            self.screen.as_ref(),
            plane,
        );
        if self.fft.direction() == Direction::ToImage {
            self.clear_grid::<T>();
        }
    }

    /// Starts to copy the image to the host.
    #[must_use]
    pub fn image<T: Real>(&self) -> Download<'_, T> {
        self.device.download(self.image.clone())
    }

    /// Sets the occupied rows of the grid to zero.
    fn clear_grid<T: Real>(&self) {
        let [rows, columns] = self.shape.cells;
        let Window { first, count } = self.shape.occupied;
        let before_end = count.min(rows - first);
        for (first, count) in [(first, before_end), (0, count - before_end)] {
            if count > 0 {
                clear::<T>(
                    &self.device,
                    &self.grid,
                    2 * first * columns,
                    2 * count * columns,
                );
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

/// Number of elements that a unit sets to zero.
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
    use crate::{Chunk, Device, Error, Real, Samples};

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
            let polynomials = vec![vec![T::narrow(1.0); 8]; 4];

            let mut expected = vec![Complex::ZERO; shape.cells[0] * shape.cells[1]];
            let values = numbers(2 * expected.len(), 0.1);
            for position in positions(whole.map(|window| window.count)) {
                let cell = cell(&shape, whole, position);
                expected[cell] = Complex::new(values[2 * cell], values[2 * cell + 1]);
            }
            let grid: Vec<Complex<T>> = (expected.iter())
                .map(|z| Complex::new(T::narrow(z.re), T::narrow(z.im)))
                .collect();
            let mut stack =
                Stack::new::<T>(&device, &shape, Direction::ToImage, &polynomials, None);
            if let Some(screen) = screen.clone() {
                stack.set_screen::<T>(screen);
            }
            stack.grid = device.upload(grid);
            stack.transform::<T>(plane);
            let cleared = device
                .download::<T>(stack.grid.clone())
                .read(<[T]>::to_vec)
                .expect("a working GPU");
            transform(&mut expected, shape.cells, Direction::ToImage);
            let actual = stack
                .image::<T>()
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
                &polynomials,
                Some(image.clone()),
            );
            if let Some(screen) = screen {
                stack.set_screen::<T>(screen);
            }
            stack.transform::<T>(plane);
            let actual = (device.download::<Complex<T>>(stack.grid))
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
            Stack::check::<f32>(&device, cells, pixels, 4),
            Err(Error::Memory(bytes))
        );
        assert_eq!(Stack::check::<f32>(&device, cells, cells, 4), Ok(()));
    }

    /// Grids one visibility onto four planes. Its value takes up `size` bytes, of which only the
    /// first are used.
    fn grid_one(device: &Device, size: usize) -> Result<Vec<f32>, Error> {
        let shape = Shape {
            screened: false,
            ..SHAPE
        };
        let polynomials = vec![vec![1.0; 8]; 4];
        let stack = Stack::new::<f32>(device, &shape, Direction::ToImage, &polynomials, None);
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
            stack.grid::<f32>(&batch, 0);
            stack.transform::<f32>(plane);
        }
        stack.image::<f32>().read(<[f32]>::to_vec)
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
