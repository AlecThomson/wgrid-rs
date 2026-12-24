//! Two-dimensional complex transform of a square grid.
//!
//! Each axis takes two passes, and each pass two butterflies with one barrier between them. A
//! workgroup transforms several adjacent lines, so that it accesses contiguous memory.

use std::f64::consts::TAU;

use cubecl::client::Client;
use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::device::{Real, UNITS, upload};

/// A complex number as a pair of reals.
type Pair<F> = Vector<F, Const<2>>;

/// Sizes of butterflies.
const RADICES: [usize; 9] = [2, 3, 4, 5, 7, 8, 11, 13, 16];

/// Spacing of elements in one of the buffers of a pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Layout {
    element: usize,
    line: usize,
    group_x: usize,
    group_y: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Pass {
    /// Length of the transforms, as the product of two radices.
    radices: [usize; 2],
    /// Adjacent lines per workgroup.
    lines: usize,
    groups: [usize; 2],
    from: Layout,
    to: Layout,
    /// Spacing in the table of the roots of unity of this length.
    roots: usize,
    twiddle: Twiddle,
}

/// Line that the result is multiplied by a root of unity for, as the first pass along an axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Twiddle {
    None,
    ByLine,
    ByGroup,
}

/// A transform of `size × size` cells.
#[derive(Debug, Clone)]
pub(crate) struct Fft {
    size: usize,
    passes: [Pass; 4],
    roots: Handle,
}

impl Fft {
    /// Fails for sizes that are not a product of four radices.
    pub(crate) fn new<F: Real>(client: &Client, size: usize) -> Result<Self, String> {
        let [(n1, a), (n2, b)] =
            factors(size).ok_or_else(|| format!("{size} has unsupported factors"))?;
        let lines = |available: usize, radices: [usize; 2]| {
            let limit = (64 / size_of::<F>()).min(UNITS / radices[0].max(radices[1]));
            (1..=limit)
                .rev()
                .find(|lines| available.is_multiple_of(*lines))
                .unwrap_or(1)
        };
        let row = |radices, available, element, line| {
            let lines = lines(available, radices);
            let layout = Layout {
                element,
                line,
                group_x: lines * line,
                group_y: size,
            };
            Pass {
                radices,
                lines,
                groups: [available / lines, size],
                from: layout,
                to: layout,
                roots: size / (radices[0] * radices[1]),
                twiddle: Twiddle::None,
            }
        };
        let mut rows = [row(a, n2, n2, 1), row(b, n1, 1, n2)];
        rows[0].twiddle = Twiddle::ByLine;
        rows[1].to = Layout {
            element: n1,
            line: 1,
            group_x: rows[1].lines,
            group_y: size,
        };
        let column = |radices, element, group_y, other| {
            let lines = lines(size, radices);
            let layout = Layout {
                element: element * size,
                line: 1,
                group_x: lines,
                group_y: group_y * size,
            };
            Pass {
                radices,
                lines,
                groups: [size / lines, other],
                from: layout,
                to: layout,
                roots: size / (radices[0] * radices[1]),
                twiddle: Twiddle::None,
            }
        };
        let mut columns = [column(a, n2, 1, n2), column(b, 1, n2, n1)];
        columns[0].twiddle = Twiddle::ByGroup;
        columns[1].to = Layout {
            element: n1 * size,
            group_y: size,
            ..columns[1].from
        };
        let roots: Vec<F> = (0..size)
            .flat_map(|i| {
                let (sin, cos) = (-TAU * i as f64 / size as f64).sin_cos();
                [F::narrow(cos), F::narrow(sin)]
            })
            .collect();
        Ok(Self {
            size,
            passes: [rows[0], rows[1], columns[0], columns[1]],
            roots: upload(client, &roots),
        })
    }

    /// Transforms `grid` in place. `scratch` has the same size.
    pub(crate) fn run<F: Real>(&self, client: &Client, grid: &Handle, scratch: &Handle) {
        let cells = self.size * self.size;
        for (i, pass) in self.passes.into_iter().enumerate() {
            let (from, to) = if i % 2 == 0 {
                (grid, scratch)
            } else {
                (scratch, grid)
            };
            // SAFETY: The buffers have these lengths, and the kernel stays within them, because
            // the layouts enumerate all cells once.
            unsafe {
                transform::launch_unchecked::<F>(
                    client,
                    CubeCount::Static(pass.groups[0] as u32, pass.groups[1] as u32, 1),
                    CubeDim::new_1d((pass.lines * pass.radices[0].max(pass.radices[1])) as u32),
                    BufferArg::from_raw_parts(from.clone(), cells),
                    BufferArg::from_raw_parts(self.roots.clone(), self.size),
                    BufferArg::from_raw_parts(to.clone(), cells),
                    pass,
                );
            }
        }
    }
}

/// Splits `size` into two similar lengths, each a product of two radices.
fn factors(size: usize) -> Option<[(usize, [usize; 2]); 2]> {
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
}

#[cube]
fn multiply<F: Float>(re: F, im: F, root: Pair<F>) -> (F, F) {
    let (c, s) = (root.extract(0usize), root.extract(1usize));
    (re * c - im * s, re * s + im * c)
}

#[cube]
fn pair<F: Float>(re: F, im: F) -> Pair<F> {
    let mut value = Pair::<F>::empty();
    value.insert(0usize, re);
    value.insert(1usize, im);
    value
}

#[cube(launch_unchecked)]
fn transform<F: Float>(
    input: &[Pair<F>],
    roots: &[Pair<F>],
    output: &mut [Pair<F>],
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
        let from = x * comptime!(pass.from.group_x)
            + y * comptime!(pass.from.group_y)
            + line * comptime!(pass.from.line);
        let mut re = Array::<F>::new(a);
        let mut im = Array::<F>::new(a);
        #[unroll]
        for j in 0..a {
            let value = input[from + (i + j * b) * comptime!(pass.from.element)];
            re[j] = value.extract(0usize);
            im[j] = value.extract(1usize);
        }
        butterfly::<F>(&mut re, &mut im, a);
        #[unroll]
        for k in 0..a {
            let at = comptime!(position(k, a));
            let root = roots[i * k * comptime!(pass.roots)];
            let (re, im) = multiply::<F>(re[at], im[at], root);
            shared[(line * a + k) * b + i] = pair::<F>(re, im);
        }
    }
    sync_cube();

    if unit < a * lines {
        let line = unit / a;
        let k = unit % a;
        let mut re = Array::<F>::new(b);
        let mut im = Array::<F>::new(b);
        #[unroll]
        for i in 0..b {
            let value = shared[(line * a + k) * b + i];
            re[i] = value.extract(0usize);
            im[i] = value.extract(1usize);
        }
        butterfly::<F>(&mut re, &mut im, b);
        let to = x * comptime!(pass.to.group_x)
            + y * comptime!(pass.to.group_y)
            + line * comptime!(pass.to.line);
        #[unroll]
        for q in 0..b {
            let at = comptime!(position(q, b));
            let element = k + a * q;
            let index = to + element * comptime!(pass.to.element);
            if comptime!(matches!(pass.twiddle, Twiddle::None)) {
                output[index] = pair::<F>(re[at], im[at]);
            } else {
                let other = if comptime!(matches!(pass.twiddle, Twiddle::ByLine)) {
                    x * lines + line
                } else {
                    y
                };
                let (re, im) = multiply::<F>(re[at], im[at], roots[other * element]);
                output[index] = pair::<F>(re, im);
            }
        }
    }
}

/// Where a butterfly leaves its output `k`.
fn position(k: usize, radix: usize) -> usize {
    if radix.is_power_of_two() {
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

/// A constant in full precision. CubeCL only has those of `f32` in generic code.
#[cube]
fn constant<F: Float>(#[comptime] value: f64) -> F {
    let high = comptime!(value as f32);
    let middle = comptime!((value - f64::from(high)) as f32);
    let low = comptime!((value - f64::from(high) - f64::from(middle)) as f32);
    F::new(high) + (F::new(middle) + F::new(low))
}

/// Checks some cells of a transform against direct sums, and returns the relative error.
pub(crate) fn error<F: Real>(input: &[[F; 2]], output: &[[F; 2]], size: usize) -> f64 {
    let roots: Vec<(f64, f64)> = (0..size)
        .map(|i| (-TAU * i as f64 / size as f64).sin_cos())
        .collect();
    let power: f64 = input.iter().flatten().map(|x| x.widen().powi(2)).sum();
    let mut difference = 0.0;
    for (u, v) in [
        (1, 0),
        (0, 1),
        (size / 3, size - 7),
        (size - 1, size / 2 + 3),
    ] {
        let (mut re, mut im) = (0.0, 0.0);
        for (row, line) in input.chunks_exact(size).enumerate() {
            for (column, value) in line.iter().enumerate() {
                let (sin, cos) = roots[(row * u + column * v) % size];
                let [x, y] = value.map(F::widen);
                re += x * cos - y * sin;
                im += x * sin + y * cos;
            }
        }
        let [x, y] = output[u * size + v].map(F::widen);
        difference += (x - re).powi(2) + (y - im).powi(2);
    }
    (difference / power).sqrt()
}
