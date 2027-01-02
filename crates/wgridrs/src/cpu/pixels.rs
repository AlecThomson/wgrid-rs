//! The inner loops of subgrids, which move visibilities to and from the pixels of a coarse image.
//!
//! They do not use closures. The compiler may not inline them, or functions like `map` that take one. These are
//! then not compiled for the instruction set, and vectors cost ten times as much.

use fearless_simd::prelude::*;
use fearless_simd::{Level, Simd, dispatch};
use num_complex::Complex;

use crate::a_terms::Jones;
use crate::{Real, phasor};

/// Number of visibilities that are added up before the others. This keeps rounding errors from growing with
/// the number of visibilities.
const PARTIAL: usize = 64;

/// What all coarse images share. Pixels are stored by rows, from the lowest coordinates.
#[derive(Debug)]
pub(super) struct Raster<T> {
    /// Coordinate of each row and column in units of the extent. Their number is a multiple of all vector
    /// lengths.
    pub(super) coordinates: Vec<T>,
    /// Phase of each pixel in turns per layer that a visibility is away from its own.
    pub(super) screen: Vec<T>,
}

/// A visibility with `C` correlations.
#[derive(Debug, Clone, Copy)]
pub(super) struct Sample<T, const C: usize> {
    /// Distance from the centre of the subgrid in rows, columns and layers.
    pub(super) position: [T; 3],
    pub(super) values: [Complex<T>; C],
}

/// The real and imaginary part of a vector of pixels.
type Pair<V> = [V; 2];

/// Overwrites `pixels` with the sum of the samples in each pixel. The real parts of the first correlation come
/// first, then its imaginary parts, then the other correlations.
pub(super) fn grid<T: Real, const C: usize>(
    level: Level,
    raster: &Raster<T>,
    samples: &[Sample<T, C>],
    pixels: &mut [T],
) {
    pixels.fill(T::ZERO);
    dispatch!(level, simd => grid_simd(simd, raster, samples, pixels));
}

/// Overwrites the values of the samples with the sum over `pixels`, which are stored as in [`grid`].
pub(super) fn degrid<T: Real, const C: usize>(
    level: Level,
    raster: &Raster<T>,
    pixels: &[T],
    samples: &mut [Sample<T, C>],
) {
    dispatch!(level, simd => degrid_simd(simd, raster, pixels, samples));
}

#[inline(always)]
fn grid_simd<S: Simd, T: Real, const C: usize>(
    simd: S,
    raster: &Raster<T>,
    samples: &[Sample<T, C>],
    pixels: &mut [T],
) {
    let lanes = T::Vector::<S>::LEN;
    let (size, area) = (raster.coordinates.len(), raster.screen.len());
    let zero = T::Vector::<S>::splat(simd, T::ZERO);
    for block in samples.chunks(PARTIAL) {
        for row in 0..size {
            for column in (0..size).step_by(lanes) {
                let pixel = raster.pixels(simd, row, column);
                let mut sums: [Pair<_>; C] = [[zero; 2]; C];
                for sample in block {
                    let [cos, sin] = rotation::<S, T>(simd, sample.position, pixel);
                    for ([re, im], value) in sums.iter_mut().zip(&sample.values) {
                        let a = T::Vector::<S>::splat(simd, value.re);
                        let b = T::Vector::<S>::splat(simd, value.im);
                        *re = sin.mul_add(-b, cos.mul_add(a, *re));
                        *im = sin.mul_add(a, cos.mul_add(b, *im));
                    }
                }
                for (part, sum) in sums.as_flattened().iter().enumerate() {
                    let start = part * area + row * size + column;
                    let pixels = &mut pixels[start..start + lanes];
                    (T::Vector::<S>::from_slice(simd, pixels) + *sum).store_slice(pixels);
                }
            }
        }
    }
}

#[inline(always)]
fn degrid_simd<S: Simd, T: Real, const C: usize>(
    simd: S,
    raster: &Raster<T>,
    pixels: &[T],
    samples: &mut [Sample<T, C>],
) {
    let lanes = T::Vector::<S>::LEN;
    let (size, area) = (raster.coordinates.len(), raster.screen.len());
    let zero = T::Vector::<S>::splat(simd, T::ZERO);
    for sample in samples {
        let mut sums: [Pair<_>; C] = [[zero; 2]; C];
        for row in 0..size {
            for column in (0..size).step_by(lanes) {
                let [cos, sin] =
                    rotation::<S, T>(simd, sample.position, raster.pixels(simd, row, column));
                for (correlation, [re, im]) in sums.iter_mut().enumerate() {
                    let start = 2 * correlation * area + row * size + column;
                    let a = load::<S, T>(simd, pixels, start);
                    let b = load::<S, T>(simd, pixels, start + area);
                    *re = sin.mul_add(b, cos.mul_add(a, *re));
                    *im = sin.mul_add(-a, cos.mul_add(b, *im));
                }
            }
        }
        for (value, [re, im]) in sample.values.iter_mut().zip(sums) {
            *value = Complex::new(re.reduce_sum(), im.reduce_sum());
        }
    }
}

impl<T: Real> Raster<T> {
    /// The coordinates and the screen of consecutive pixels in a row.
    #[inline(always)]
    fn pixels<S: Simd>(&self, simd: S, row: usize, column: usize) -> [T::Vector<S>; 3] {
        let start = row * self.coordinates.len() + column;
        [
            T::Vector::<S>::splat(simd, self.coordinates[row]),
            load::<S, T>(simd, &self.coordinates, column),
            load::<S, T>(simd, &self.screen, start),
        ]
    }
}

/// Phase of a visibility in some pixels, as the real and imaginary parts of complex numbers.
#[inline(always)]
fn rotation<S: Simd, T: Real>(
    simd: S,
    position: [T; 3],
    [row, column, screen]: [T::Vector<S>; 3],
) -> Pair<T::Vector<S>> {
    let x = T::Vector::<S>::splat(simd, position[0]);
    let y = T::Vector::<S>::splat(simd, position[1]);
    let w = T::Vector::<S>::splat(simd, position[2]);
    phasor::vector::<S, T>(simd, screen.mul_add(w, column.mul_add(y, row * x)))
}

/// A 2 × 2 matrix in some pixels.
type Matrix<V> = [[Pair<V>; 2]; 2];

/// Corrects gridded correlations for the responses `[p, q]` of the two stations, and applies the taper.
///
/// This gives an image of Stokes I for two correlations, and of I, Q, U and V for four. One correlation has no
/// responses.
pub(super) fn respond_adjoint<T: Real, const C: usize>(
    level: Level,
    pixels: &[T],
    taper: &[T],
    responses: [&[Jones]; 2],
    images: &mut [Complex<T>],
) {
    dispatch!(level, simd => {
        respond_adjoint_simd::<_, T, C>(simd, pixels, taper, responses, images);
    });
}

/// Applies the taper and the responses `[p, q]` of the two stations to images of Stokes I, or of I, Q, U and V.
///
/// This gives two or four correlations. One correlation has no responses.
pub(super) fn respond<T: Real, const C: usize>(
    level: Level,
    images: &[Complex<T>],
    taper: &[T],
    responses: [&[Jones]; 2],
    pixels: &mut [T],
) {
    dispatch!(level, simd => {
        respond_simd::<_, T, C>(simd, images, taper, responses, pixels);
    });
}

#[inline(always)]
fn respond_adjoint_simd<S: Simd, T: Real, const C: usize>(
    simd: S,
    pixels: &[T],
    taper: &[T],
    [p, q]: [&[Jones]; 2],
    images: &mut [Complex<T>],
) {
    let area = taper.len();
    for start in (0..area).step_by(T::Vector::<S>::LEN) {
        if C == 1 {
            let scale = load::<S, T>(simd, taper, start);
            let re = load::<S, T>(simd, pixels, start) * scale;
            let im = load::<S, T>(simd, pixels, area + start) * scale;
            store_complex::<S, T>([re, im], images, start);
            continue;
        }
        let p = load_responses::<S, T>(simd, p, start);
        let q = load_responses::<S, T>(simd, q, start);
        // Images are averages of correlations.
        let scale = load::<S, T>(simd, taper, start) * T::from_f64_lossy(0.5);
        let mut values = [[scale; 2]; C];
        for (part, value) in values.as_flattened_mut().iter_mut().enumerate() {
            *value = load::<S, T>(simd, pixels, part * area + start) * scale;
        }
        if C == 2 {
            // The conjugate of what a visibility measures.
            let x = correlate(q[0], p[0]);
            let y = correlate(q[1], p[1]);
            let intensity = dot([values[0], values[1]], [x, y]);
            store_complex::<S, T>(intensity, images, start);
        } else {
            let measured = [[values[0], values[1]], [values[2], values[3]]];
            let [[xx, xy], [yx, yy]] = product(product(adjoint(p), measured), q);
            let [re, im] = subtract(xy, yx);
            let stokes = [add(xx, yy), subtract(xx, yy), add(xy, yx), [im, -re]];
            for (image, value) in stokes.into_iter().enumerate() {
                store_complex::<S, T>(value, images, image * area + start);
            }
        }
    }
}

#[inline(always)]
fn respond_simd<S: Simd, T: Real, const C: usize>(
    simd: S,
    images: &[Complex<T>],
    taper: &[T],
    [p, q]: [&[Jones]; 2],
    pixels: &mut [T],
) {
    let lanes = T::Vector::<S>::LEN;
    let area = taper.len();
    for start in (0..area).step_by(lanes) {
        if C == 1 {
            let scale = load::<S, T>(simd, taper, start);
            let [re, im] = load_complex::<S, T>(simd, images, start);
            (re * scale).store_slice(&mut pixels[start..start + lanes]);
            (im * scale).store_slice(&mut pixels[area + start..area + start + lanes]);
            continue;
        }
        let p = load_responses::<S, T>(simd, p, start);
        let q = load_responses::<S, T>(simd, q, start);
        let scale = load::<S, T>(simd, taper, start);
        let mut values = [[scale; 2]; C];
        if C == 2 {
            let [re, im] = load_complex::<S, T>(simd, images, start);
            let intensity = [re * scale, im * scale];
            values[0] = multiply(intensity, correlate(p[0], q[0]));
            values[1] = multiply(intensity, correlate(p[1], q[1]));
        } else {
            for (image, value) in values.iter_mut().enumerate() {
                let [re, im] = load_complex::<S, T>(simd, images, image * area + start);
                *value = [re * scale, im * scale];
            }
            let [i, q_, u, v] = [values[0], values[1], values[2], values[3]];
            let iv = [-v[1], v[0]];
            let sky = [[add(i, q_), add(u, iv)], [subtract(u, iv), subtract(i, q_)]];
            let measured = product(product(p, sky), adjoint(q));
            values.copy_from_slice(measured.as_flattened());
        }
        for (part, value) in values.as_flattened().iter().enumerate() {
            let start = part * area + start;
            value.store_slice(&mut pixels[start..start + lanes]);
        }
    }
}

/// Largest number of values in a vector.
const MAX_LANES: usize = 16;

#[inline(always)]
fn load<S: Simd, T: Real>(simd: S, values: &[T], start: usize) -> T::Vector<S> {
    T::Vector::<S>::from_slice(simd, &values[start..start + T::Vector::<S>::LEN])
}

/// The responses in consecutive pixels.
#[inline(always)]
fn load_responses<S: Simd, T: Real>(
    simd: S,
    responses: &[Jones],
    start: usize,
) -> Matrix<T::Vector<S>> {
    let lanes = T::Vector::<S>::LEN;
    let mut values = [T::ZERO; 8 * MAX_LANES];
    let source = responses[start..start + lanes]
        .as_flattened()
        .as_flattened();
    for (values, z) in values.as_chunks_mut::<2>().0.iter_mut().zip(source) {
        values[0] = T::from_f64_lossy(z.re.into());
        values[1] = T::from_f64_lossy(z.im.into());
    }
    let mut parts = [T::Vector::<S>::splat(simd, T::ZERO); 8];
    for (i, part) in parts.iter_mut().enumerate() {
        *part = load::<S, T>(simd, &values, i * lanes);
    }
    // Each round separates the elements by one more bit of their index.
    for _ in 0..3 {
        let pairs = parts;
        for (i, pair) in pairs.as_chunks::<2>().0.iter().enumerate() {
            (parts[i], parts[i + 4]) = pair[0].deinterleave(pair[1]);
        }
    }
    let [a, b, c, d, e, f, g, h] = parts;
    [[[a, b], [c, d]], [[e, f], [g, h]]]
}

#[inline(always)]
fn load_complex<S: Simd, T: Real>(
    simd: S,
    values: &[Complex<T>],
    start: usize,
) -> Pair<T::Vector<S>> {
    let lanes = T::Vector::<S>::LEN;
    let mut parts = [T::ZERO; 2 * MAX_LANES];
    let source = &values[start..start + lanes];
    for (parts, value) in parts.as_chunks_mut::<2>().0.iter_mut().zip(source) {
        *parts = [value.re, value.im];
    }
    let mut pair = [
        load::<S, T>(simd, &parts, 0),
        load::<S, T>(simd, &parts, lanes),
    ];
    (pair[0], pair[1]) = pair[0].deinterleave(pair[1]);
    pair
}

#[inline(always)]
fn store_complex<S: Simd, T: Real>(
    [re, im]: Pair<T::Vector<S>>,
    values: &mut [Complex<T>],
    start: usize,
) {
    let lanes = T::Vector::<S>::LEN;
    let mut parts = [T::ZERO; 2 * MAX_LANES];
    let (low, high) = re.interleave(im);
    low.store_slice(&mut parts[..lanes]);
    high.store_slice(&mut parts[lanes..2 * lanes]);
    let target = &mut values[start..start + lanes];
    for (target, &[re, im]) in target.iter_mut().zip(parts.as_chunks::<2>().0) {
        *target = Complex::new(re, im);
    }
}

#[inline(always)]
fn add<S: Simd, V: SimdFloat<S>>(a: Pair<V>, b: Pair<V>) -> Pair<V> {
    [a[0] + b[0], a[1] + b[1]]
}

#[inline(always)]
fn subtract<S: Simd, V: SimdFloat<S>>(a: Pair<V>, b: Pair<V>) -> Pair<V> {
    [a[0] - b[0], a[1] - b[1]]
}

#[inline(always)]
fn multiply<S: Simd, V: SimdFloat<S>>([a, b]: Pair<V>, [c, d]: Pair<V>) -> Pair<V> {
    [a.mul_sub(c, b * d), a.mul_add(d, b * c)]
}

#[inline(always)]
fn conjugate<S: Simd, V: SimdFloat<S>>([re, im]: Pair<V>) -> Pair<V> {
    [re, -im]
}

/// `∑ a b`.
#[inline(always)]
fn dot<S: Simd, V: SimdFloat<S>>(a: [Pair<V>; 2], b: [Pair<V>; 2]) -> Pair<V> {
    add(multiply(a[0], b[0]), multiply(a[1], b[1]))
}

/// `∑ a b*`.
#[inline(always)]
fn correlate<S: Simd, V: SimdFloat<S>>(a: [Pair<V>; 2], b: [Pair<V>; 2]) -> Pair<V> {
    dot(a, [conjugate(b[0]), conjugate(b[1])])
}

#[inline(always)]
fn product<S: Simd, V: SimdFloat<S>>(a: Matrix<V>, b: Matrix<V>) -> Matrix<V> {
    let columns = [[b[0][0], b[1][0]], [b[0][1], b[1][1]]];
    [
        [dot(a[0], columns[0]), dot(a[0], columns[1])],
        [dot(a[1], columns[0]), dot(a[1], columns[1])],
    ]
}

/// Conjugate transpose.
#[inline(always)]
fn adjoint<S: Simd, V: SimdFloat<S>>([[a, b], [c, d]]: Matrix<V>) -> Matrix<V> {
    [[conjugate(a), conjugate(c)], [conjugate(b), conjugate(d)]]
}

#[cfg(test)]
mod tests {
    use std::array::from_fn;

    use super::super::tests::levels;
    use super::*;

    const SIZE: usize = 32;
    const AREA: usize = SIZE * SIZE;

    fn value<T: Real>(index: usize) -> Complex<T> {
        T::phasor(0.618 * index as f64)
    }

    /// Moves samples to images and back. Returns the images and the new samples.
    fn round_trip<T: Real, const C: usize>(level: Level) -> Vec<Complex<T>> {
        let raster = Raster {
            coordinates: (0..SIZE)
                .map(|i| T::from_f64_lossy(i as f64 / SIZE as f64 - 0.5))
                .collect(),
            screen: (0..AREA).map(|i| value::<T>(i).re).collect(),
        };
        let taper: Vec<T> = (0..AREA).map(|i| value::<T>(i).im).collect();
        let responses: Vec<Jones> = (0..2 * AREA)
            .map(|i| from_fn(|feed| from_fn(|axis| value(5 * i + 2 * feed + axis))))
            .collect();
        let stations = [&responses[..AREA], &responses[AREA..]];
        // More than are added up at a time.
        let mut samples: Vec<Sample<T, C>> = (0..PARTIAL + 6)
            .map(|i| Sample {
                position: [3.0, 4.0, 0.7].map(|x| value::<T>(i).re * T::from_f64_lossy(x)),
                values: from_fn(|correlation| value(7 * i + correlation)),
            })
            .collect();
        let mut pixels = vec![T::ZERO; 2 * C * AREA];
        let mut images = vec![Complex::ZERO; if C == 4 { 4 } else { 1 } * AREA];
        grid(level, &raster, &samples, &mut pixels);
        respond_adjoint::<T, C>(level, &pixels, &taper, stations, &mut images);
        respond::<T, C>(level, &images, &taper, stations, &mut pixels);
        degrid(level, &raster, &pixels, &mut samples);
        let values = samples.iter().flat_map(|sample| sample.values);
        images.iter().copied().chain(values).collect()
    }

    fn check<T: Real, const C: usize>(tolerance: f64) {
        let expected = round_trip::<T, C>(Level::baseline());
        let largest = |values: &mut dyn Iterator<Item = Complex<T>>| {
            values
                .map(|z| z.l1_norm().to_f64_exact())
                .fold(0.0, f64::max)
        };
        for level in levels() {
            let actual = round_trip::<T, C>(level);
            let images = expected.len() - (PARTIAL + 6) * C;
            for range in [0..images, images..expected.len()] {
                let (actual, expected) = (&actual[range.clone()], &expected[range]);
                let error = largest(&mut actual.iter().zip(expected).map(|(a, b)| a - b));
                assert!(error < tolerance * largest(&mut expected.iter().copied()));
            }
        }
    }

    #[test]
    fn all_instruction_sets_agree() {
        check::<f32, 1>(1e-5);
        check::<f32, 2>(1e-5);
        check::<f32, 4>(1e-5);
        check::<f64, 1>(1e-13);
        check::<f64, 2>(1e-13);
        check::<f64, 4>(1e-13);
    }
}
