//! Two-dimensional complex transforms that skip the empty part of the grid.
//!
//! The rows are transformed along the columns, and the columns along the rows. Each axis takes two
//! passes over the memory, and each pass two butterflies with one barrier between them. A workgroup
//! transforms several adjacent lines, so that it accesses contiguous memory.
//!
//! Only some of the rows hold visibilities, and only some of the columns are part of the image. The
//! passes neither read nor write the others. On the side of the image, a pass includes the w-screen.

use std::f64::consts::TAU;

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::arithmetic::{Pair, constant, inside, multiply, pair, phasor, wrap};
use crate::device::{Device, Precision, Real, UNITS, to_u32};
use crate::stack::{Direction, Shape};

/// Sizes of butterflies.
const RADICES: [usize; 10] = [1, 2, 3, 4, 5, 7, 8, 11, 13, 16];

/// Bytes that adjacent lines should access together.
const BLOCK: usize = 128;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Axis {
    /// Transforms rows, along the columns.
    Row,
    /// Transforms columns, along the rows.
    Column,
}

impl Axis {
    /// Number of cells along the axis, and along the other.
    const fn sizes(self, [rows, columns]: [usize; 2]) -> [usize; 2] {
        match self {
            Self::Row => [columns, rows],
            Self::Column => [rows, columns],
        }
    }
}

/// Elements of the axis that a pass reads or writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Side {
    /// All of them, from or to a grid.
    All,
    /// Those within a window, from or to a grid.
    Window,
    /// Those within a window, from or to the image.
    Image,
}

/// Half of the transform along an axis, of length `first × second`.
///
/// The first pass transforms the elements `i × second + t` for each `t`, and multiplies them by
/// roots of unity. The second pass transforms the elements `t × second + i`. It leaves the result
/// `k` in `k × first + t`, which is its natural position.
///
/// The kernel is compiled for each value of this. It gets the size of the grid when it runs, so that
/// grids of different sizes can share it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Pass {
    axis: Axis,
    /// Whether this is the second pass.
    last: bool,
    /// Factors of the length of this pass.
    radices: [usize; 2],
    /// Adjacent lines per workgroup.
    lines: usize,
    direction: Direction,
    from: Side,
    to: Side,
    /// Whether the image has a w-screen.
    screened: bool,
    precision: Precision,
}

impl Pass {
    /// Length of the transforms.
    const fn length(&self) -> usize {
        self.radices[0] * self.radices[1]
    }
}

/// The transforms of one direction.
#[derive(Debug, Clone)]
pub(crate) struct Fft {
    shape: Shape,
    passes: [Pass; 4],
    /// Roots of unity along rows and along columns.
    roots: [Handle; 2],
}

/// Largest number of cells along an axis.
const MAX_SIZE: usize = 1 << 16;

/// Largest number of workgroups along each axis.
const MAX_GROUPS: usize = (1 << 16) - 1;

/// Smallest even number of cells along an axis, from `minimum`, that the transforms support.
#[must_use]
pub fn size_at_least(minimum: usize) -> Option<usize> {
    let mut sizes = (minimum.next_multiple_of(2)..=MAX_SIZE).step_by(2);
    sizes.find(|&size| factors(size).is_some())
}

impl Fft {
    /// # Panics
    ///
    /// Panics if a dimension of the grid does not come from [`size_at_least`].
    pub(crate) fn new<T: Real>(device: &Device, shape: &Shape, direction: Direction) -> Self {
        let pass = |axis: Axis, last: bool| {
            let [size, _] = axis.sizes(shape.cells);
            let radices =
                factors(size).expect("the caller has checked the size")[usize::from(last)];
            let lines = (BLOCK / (2 * size_of::<T>())).min(UNITS / radices[0].max(radices[1]));
            // The data flow from the visibilities to the image, or back.
            let (from, to) =
                match (direction, axis, last) {
                    (Direction::ToImage, Axis::Row, true)
                    | (Direction::ToGrid, Axis::Column, true) => (Side::All, Side::Window),
                    (Direction::ToImage, Axis::Column, false)
                    | (Direction::ToGrid, Axis::Row, false) => (Side::Window, Side::All),
                    (Direction::ToImage, Axis::Column, true) => (Side::All, Side::Image),
                    (Direction::ToGrid, Axis::Column, false) => (Side::Image, Side::All),
                    (Direction::ToImage, Axis::Row, false)
                    | (Direction::ToGrid, Axis::Row, true) => (Side::All, Side::All),
                };
            Pass {
                axis,
                last,
                radices,
                lines,
                direction,
                from,
                to,
                screened: shape.screened,
                precision: T::PRECISION,
            }
        };
        let axes = match direction {
            Direction::ToImage => [Axis::Row, Axis::Column],
            Direction::ToGrid => [Axis::Column, Axis::Row],
        };
        let roots = |size: usize| {
            let roots: Vec<[T; 2]> = (0..size)
                .map(|i| {
                    let (sin, cos) = (-TAU * i as f64 / size as f64).sin_cos();
                    [T::narrow(cos), T::narrow(sin)]
                })
                .collect();
            device.upload(roots)
        };
        Self {
            shape: *shape,
            passes: [
                pass(axes[0], false),
                pass(axes[0], true),
                pass(axes[1], false),
                pass(axes[1], true),
            ],
            roots: [roots(shape.cells[1]), roots(shape.cells[0])],
        }
    }

    pub(crate) const fn direction(&self) -> Direction {
        self.passes[0].direction
    }

    /// Adds the transform of `grid` to the image, or overwrites `grid` with that of the image.
    ///
    /// `scratch` has the size of the grid. Its content is lost, and that of `grid` too if it is the
    /// input.
    pub(crate) fn run<T: Real>(
        &self,
        device: &Device,
        [grid, scratch]: [&Handle; 2],
        image: &Handle,
        screen: Option<&[Handle; 2]>,
        plane: usize,
    ) {
        let cells = self.shape.cells[0] * self.shape.cells[1];
        let pixels = self.shape.image[0].count * self.shape.image[1].count;
        assert_eq!(
            self.shape.screened,
            screen.is_some(),
            "presence of a screen"
        );
        // The kernel does not use the screen if there is none, but still needs a buffer.
        let (screen, turns) = screen.map_or_else(
            || {
                let buffer = device.client.empty(size_of::<T::Turns>());
                ([buffer.clone(), buffer], 1)
            },
            |screen| (screen.clone(), pixels),
        );
        for (i, pass) in self.passes.into_iter().enumerate() {
            let (from, to) = if i % 2 == 0 {
                (grid, scratch)
            } else {
                (scratch, grid)
            };
            // Along the axis and across it.
            let (roots, along, across) = match pass.axis {
                Axis::Row => (&self.roots[0], self.shape.image[1], self.shape.occupied),
                Axis::Column => (
                    &self.roots[1],
                    if pass.from == Side::Image || pass.to == Side::Image {
                        self.shape.image[0]
                    } else {
                        self.shape.occupied
                    },
                    self.shape.image[1],
                ),
            };
            let [size, other] = pass.axis.sizes(self.shape.cells);
            // Number of transforms along a line.
            let count = size / pass.length();
            let groups = match pass.axis {
                Axis::Row => [count.div_ceil(pass.lines), across.count],
                Axis::Column => [across.count.div_ceil(pass.lines), count],
            };
            // Only the rows of the largest grids need more than one part.
            for done in (0..groups[1]).step_by(MAX_GROUPS) {
                let part = MAX_GROUPS.min(groups[1] - done);
                let (first, lines) = match pass.axis {
                    Axis::Row => ((across.first + done) % other, part),
                    Axis::Column => (across.first, across.count),
                };
                // SAFETY: The buffers have these lengths. The indices of cells are below the number of
                // cells, because they are combined from one below each dimension. Those of pixels are
                // only used inside the image.
                unsafe {
                    transform::launch_unchecked::<T, T::Turns>(
                        &device.client,
                        CubeCount::Static(to_u32(groups[0]), to_u32(part), 1),
                        CubeDim::new_1d(to_u32(pass.lines * pass.radices[0].max(pass.radices[1]))),
                        self.shape.addresses(),
                        BufferArg::from_raw_parts(from.clone(), cells),
                        BufferArg::from_raw_parts(roots.clone(), size),
                        BufferArg::from_raw_parts(screen[0].clone(), turns),
                        BufferArg::from_raw_parts(screen[1].clone(), turns),
                        BufferArg::from_raw_parts(to.clone(), cells),
                        BufferArg::from_raw_parts(image.clone(), pixels),
                        to_u32(plane),
                        size,
                        other,
                        count,
                        along.first,
                        along.count,
                        first,
                        lines,
                        pass,
                    );
                }
            }
        }
    }
}

/// Splits `size` into two similar lengths, each a product of two radices, which it returns.
fn factors(size: usize) -> Option<[[usize; 2]; 2]> {
    let products = || {
        RADICES
            .iter()
            .flat_map(|&a| RADICES.iter().map(move |&b| (a * b, [a, b])))
            .filter(|(_, [a, b])| a >= b)
    };
    products()
        .filter(|(n, _)| size.is_multiple_of(*n))
        .filter_map(|first| {
            let second = products()
                .filter(|(n, _)| first.0 * n == size)
                .min_by_key(|(_, radices)| radices[0])?;
            Some([first, second])
        })
        .min_by_key(|[(a, x), (b, y)]| (a.max(b) * 100 + x[0].max(y[0]), *b))
        .map(|lengths| lengths.map(|(_, radices)| radices))
}

#[expect(
    clippy::too_many_arguments,
    reason = "a kernel gets its data as separate arguments"
)]
#[cube(launch_unchecked, address_type = "dynamic")]
fn transform<F: Float, I: Int>(
    input: &[Pair<F>],
    roots: &[Pair<F>],
    screen_start: &[I],
    screen_step: &[I],
    output: &mut [Pair<F>],
    image: &mut [F],
    plane: u32,
    size: usize,
    other: usize,
    count: usize,
    along_first: usize,
    along_count: usize,
    across_first: usize,
    across_count: usize,
    #[comptime] pass: Pass,
) {
    let a = comptime!(pass.radices[0]);
    let b = comptime!(pass.radices[1]);
    let lines = comptime!(pass.lines);
    let (x, y) = (CUBE_POS_X as usize, CUBE_POS_Y as usize);
    let unit = UNIT_POS as usize;
    let mut shared = Shared::<[Pair<F>]>::new_slice(comptime!(a * b * lines));

    if unit < b * lines {
        let line = unit / b;
        let i = unit % b;
        // Index among the transforms along a line, and among the lines.
        let (t, index) = position(x, y, line, pass);
        let across = wrap(across_first + index, other);
        if t < count && index < across_count {
            let mut re = Array::<F>::new(a);
            let mut im = Array::<F>::new(a);
            #[unroll]
            for j in 0..a {
                let element = i + j * b;
                // The inputs of a transform are adjacent in the second pass, and far apart in the first.
                let along = if comptime!(pass.last) {
                    t * comptime!(pass.length()) + element
                } else {
                    element * count + t
                };
                let mut value = Pair::<F>::new(F::new(0.0_f32));
                if comptime!(matches!(pass.from, Side::All))
                    || inside(along, along_first, along_count, size)
                {
                    if comptime!(!matches!(pass.from, Side::Image)) {
                        value = input[cell(along, across, size, other, pass)];
                    } else {
                        let pixel = pixel(along, along_first, size, index, across_count);
                        let phase = screen::<F, I>(screen_start, screen_step, pixel, plane, pass);
                        value = pair::<F>(phase.extract(0usize), -phase.extract(1usize))
                            * Vector::new(image[pixel]);
                    }
                }
                let (x, y) = oriented::<F>(value, pass.direction);
                re[j] = x;
                im[j] = y;
            }
            butterfly::<F>(&mut re, &mut im, a);
            #[unroll]
            for k in 0..a {
                let at = comptime!(place(k, a));
                let root = roots[i * k * count];
                let (re, im) = multiply::<F>(re[at], im[at], root);
                shared[(line * a + k) * b + i] = pair::<F>(re, im);
            }
        }
    }
    sync_cube();

    if unit < a * lines {
        let line = unit / a;
        let k = unit % a;
        let (t, index) = position(x, y, line, pass);
        let across = wrap(across_first + index, other);
        if t < count && index < across_count {
            let mut re = Array::<F>::new(b);
            let mut im = Array::<F>::new(b);
            #[unroll]
            for i in 0..b {
                let value = shared[(line * a + k) * b + i];
                re[i] = value.extract(0usize);
                im[i] = value.extract(1usize);
            }
            butterfly::<F>(&mut re, &mut im, b);
            #[unroll]
            for q in 0..b {
                let at = comptime!(place(q, b));
                let element = k + a * q;
                let along = element * count + t;
                let (mut x, mut y) = (re[at], im[at]);
                if comptime!(!pass.last) {
                    let (turned_x, turned_y) = multiply::<F>(x, y, roots[t * element]);
                    x = turned_x;
                    y = turned_y;
                }
                let value = pair::<F>(x, y);
                let (re, im) = oriented::<F>(value, pass.direction);
                if comptime!(matches!(pass.to, Side::All))
                    || inside(along, along_first, along_count, size)
                {
                    if comptime!(!matches!(pass.to, Side::Image)) {
                        output[cell(along, across, size, other, pass)] = pair::<F>(re, im);
                    } else {
                        let pixel = pixel(along, along_first, size, index, across_count);
                        let phase = screen::<F, I>(screen_start, screen_step, pixel, plane, pass);
                        image[pixel] += multiply::<F>(re, im, phase).0;
                    }
                }
            }
        }
    }
}

/// Index of the transform along its line, and of the line.
#[cube]
fn position(x: usize, y: usize, line: usize, #[comptime] pass: Pass) -> (usize, usize) {
    let adjacent = x * comptime!(pass.lines) + line;
    if comptime!(matches!(pass.axis, Axis::Row)) {
        (adjacent, y)
    } else {
        (y, adjacent)
    }
}

/// Index of the pixel at a position along columns, in the image column `index`.
#[cube]
fn pixel(along: usize, first: usize, size: usize, index: usize, columns: usize) -> usize {
    wrap(along + size - first, size) * columns + index
}

#[cube]
fn cell(along: usize, across: usize, size: usize, other: usize, #[comptime] pass: Pass) -> usize {
    if comptime!(matches!(pass.axis, Axis::Row)) {
        across * size + along
    } else {
        along * other + across
    }
}

/// Swaps the parts of a number for transforms with a positive sign. Doing this to the input and the
/// output turns one with a negative sign into them.
#[cube]
fn oriented<F: Float>(value: Pair<F>, #[comptime] direction: Direction) -> (F, F) {
    if comptime!(matches!(direction, Direction::ToImage)) {
        (value.extract(1usize), value.extract(0usize))
    } else {
        (value.extract(0usize), value.extract(1usize))
    }
}

/// The w-screen of a pixel for gridding, or one if there is none. The phase at the start is half a
/// turn ahead.
#[cube]
fn screen<F: Float, I: Int>(
    start: &[I],
    step: &[I],
    pixel: usize,
    plane: u32,
    #[comptime] pass: Pass,
) -> Pair<F> {
    if comptime!(pass.screened) {
        // Integers wrap around, which leaves the fraction of a turn without rounding.
        let turns = start[pixel] + step[pixel] * I::cast_from(plane);
        let scale = constant::<F>(comptime!(0.5_f64.powi(pass.precision.turn_bits)));
        phasor::<F>(
            F::cast_from(turns) * scale - F::new(0.5_f32),
            comptime!(pass.precision.terms),
        )
    } else {
        pair::<F>(F::new(1.0_f32), F::new(0.0_f32))
    }
}

/// Where a butterfly leaves its output `k`.
const fn place(k: usize, radix: usize) -> usize {
    if radix > 1 && radix.is_power_of_two() {
        k.reverse_bits() >> (usize::BITS - radix.trailing_zeros())
    } else {
        k
    }
}

#[cube]
fn butterfly<F: Float>(re: &mut Array<F>, im: &mut Array<F>, #[comptime] radix: usize) {
    if comptime!(radix.is_power_of_two()) {
        #[unroll]
        for level in 0..comptime!(radix.trailing_zeros() as usize) {
            let half = comptime!(radix >> (level + 1));
            #[unroll]
            for group in 0..comptime!(1 << level) {
                #[unroll]
                for j in 0..half {
                    let p = comptime!(2 * group * half + j);
                    let q = comptime!(p + half);
                    let (dr, di) = (re[p] - re[q], im[p] - im[q]);
                    re[p] = re[p] + re[q];
                    im[p] = im[p] + im[q];
                    let (dr, di) = rotate::<F>(dr, di, j, comptime!(2 * half));
                    re[q] = dr;
                    im[q] = di;
                }
            }
        }
    } else {
        odd::<F>(re, im, radix);
    }
}

/// Multiplies by `exp(−2πi j / n)`, for `j < n / 2`.
#[cube]
fn rotate<F: Float>(re: F, im: F, #[comptime] j: usize, #[comptime] n: usize) -> (F, F) {
    if comptime!(j == 0) {
        (re, im)
    } else if comptime!(4 * j == n) {
        (im, -re)
    } else {
        let c = constant::<F>(comptime!((TAU * j as f64 / n as f64).cos()));
        let s = constant::<F>(comptime!((TAU * j as f64 / n as f64).sin()));
        (re * c + im * s, im * c - re * s)
    }
}

/// Uses the symmetry of the roots `j` and `radix − j`.
#[cube]
fn odd<F: Float>(re: &mut Array<F>, im: &mut Array<F>, #[comptime] radix: usize) {
    let half = comptime!(radix / 2);
    let mut sums = Array::<F>::new(comptime!(radix + 1));
    let mut differences = Array::<F>::new(comptime!(radix + 1));
    let (re0, im0) = (re[0], im[0]);
    #[unroll]
    for j in 1..comptime!(half + 1) {
        let other = comptime!(radix - j);
        sums[comptime!(2 * j)] = re[j] + re[other];
        sums[comptime!(2 * j + 1)] = im[j] + im[other];
        differences[comptime!(2 * j)] = re[j] - re[other];
        differences[comptime!(2 * j + 1)] = im[j] - im[other];
        re[0] += sums[comptime!(2 * j)];
        im[0] += sums[comptime!(2 * j + 1)];
    }
    #[unroll]
    for k in 1..comptime!(half + 1) {
        let (mut even_re, mut even_im) = (re0, im0);
        let (mut odd_re, mut odd_im) = (F::new(0.0_f32), F::new(0.0_f32));
        #[unroll]
        for j in 1..comptime!(half + 1) {
            let c = constant::<F>(comptime!((TAU * (j * k) as f64 / radix as f64).cos()));
            let s = constant::<F>(comptime!((TAU * (j * k) as f64 / radix as f64).sin()));
            even_re += c * sums[comptime!(2 * j)];
            even_im += c * sums[comptime!(2 * j + 1)];
            odd_re += s * differences[comptime!(2 * j + 1)];
            odd_im -= s * differences[comptime!(2 * j)];
        }
        re[k] = even_re + odd_re;
        im[k] = even_im + odd_im;
        re[comptime!(radix - k)] = even_re - odd_re;
        im[comptime!(radix - k)] = even_im - odd_im;
    }
}
