//! The sum of weights of each pixel with A-terms.

use std::f64::consts::PI;

use fearless_simd::{Level, dispatch};
use num_complex::Complex;
use rayon::prelude::*;

use crate::a_terms::{ATerms, Jones, Polarisation, Raster};
use crate::taper::Taper;
use crate::{Error, Image, Real};

/// Number of directions for which a thread adds up the baselines at a time.
const JOB: usize = 1 << 5;

/// Number of pixels to interpolate at a time, whose sums fit into registers.
const PIXELS: usize = 1 << 5;

/// Computes the sum of weights of each pixel for images with A-terms.
///
/// For [`Polarisation::Intensity`], this is `∑ weight |A_p A_qᴴ|²` over all rows, averaged over the
/// correlations as the image is. Dividing the result of [`grid`](crate::grid) by it gives the intensity, as
/// dividing by the sum of weights does without A-terms. Dividing by its square root instead gives an image
/// with uniform noise. Other packages call this the average beam.
///
/// For [`Polarisation::Full`], each pixel has a symmetric 4 × 4 matrix, whose rows and columns stand for
/// Stokes I, Q, U and V. The images that [`grid`](crate::grid) computes are its product with the Stokes
/// parameters on the sky, and solving for these corrects the leakage between them. The result consists of ten
/// images, one after the other: the elements II, IQ, IU, IV, QQ, QU, QV, UU, UV and VV.
///
/// `weight_of_row` holds the sum of the weights of each correlation in each row, without the visibilities
/// that are not used. The correlations of a row are next to each other. The weight images of several sets of
/// rows can be added.
///
/// Responses that are not finite count as missing. Only correlations whose weight is zero can do without one.
///
/// This does not need a GPU. It runs on the current [`rayon`] pool.
///
/// # Errors
///
/// Fails if the image or the A-terms are not valid, or do not match each other or the weights, or if a response is
/// missing.
pub fn weight_image<T: Real>(
    image: &Image,
    a_terms: &ATerms<'_>,
    weight_of_row: &[f64],
) -> Result<Vec<T>, Error> {
    let raster = Raster::new(image, a_terms.extent)?;
    let rows = a_terms.set_of_row.len();
    a_terms.check(rows, &raster)?;
    let (expected, actual) = (
        a_terms.polarisation.correlations() * rows,
        weight_of_row.len(),
    );
    if actual != expected {
        return Err(Error::SelectionLength { expected, actual });
    }
    let correlations = a_terms.polarisation.correlations();
    let without_missing = a_terms.without_missing(&raster, |row, correlation| {
        weight_of_row[row * correlations + correlation] != 0.0
    })?;
    let responses = without_missing.as_deref().unwrap_or(&a_terms.responses);
    Ok(match a_terms.polarisation {
        Polarisation::Intensity => {
            let coarse = coarse(a_terms, responses, raster.area(), weight_of_row, intensity);
            interpolate(image, &raster, &coarse)
        }
        Polarisation::Full => {
            let coarse = coarse(a_terms, responses, raster.area(), weight_of_row, stokes);
            interpolate(image, &raster, &coarse)
        }
    })
}

/// Evaluates sums of weights, given in the directions of the raster, for all pixels of the image.
fn interpolate<T: Real, const N: usize>(
    image: &Image,
    raster: &Raster,
    coarse: &[[f64; N]],
) -> Vec<T> {
    let [rows, columns] =
        std::array::from_fn(|i| interpolation(image.size[i], raster.cells[i], raster.size));
    // Blocks of pixels, each with the factors of all its pixels for one raster column after the other.
    let columns: Vec<[T; PIXELS]> = columns
        .chunks(PIXELS * raster.size)
        .flat_map(|block| {
            (0..raster.size).map(|i| {
                let mut factors = [T::ZERO; PIXELS];
                for (factor, &value) in factors
                    .iter_mut()
                    .zip(block[i..].iter().step_by(raster.size))
                {
                    *factor = T::from_f64_lossy(value);
                }
                factors
            })
        })
        .collect();
    let level = Level::new();
    let mut result = vec![T::ZERO; N * image.pixels()];
    let images = result.par_chunks_exact_mut(image.pixels());
    images.enumerate().for_each(|(element, result)| {
        (result.par_chunks_exact_mut(image.size[1]))
            .zip(rows.par_chunks_exact(raster.size))
            .for_each(|(pixels, factors)| {
                let values: Vec<T> = (0..raster.size)
                    .map(|i| {
                        let values = coarse[i..].iter().step_by(raster.size);
                        let products = factors.iter().zip(values);
                        T::from_f64_lossy(
                            products
                                .map(|(factor, value)| factor * value[element])
                                .sum(),
                        )
                    })
                    .collect();
                dispatch!(level, _ => {
                    for (pixels, columns) in
                        pixels.chunks_mut(PIXELS).zip(columns.chunks_exact(raster.size))
                    {
                        let mut sums = [T::ZERO; PIXELS];
                        for (&value, factors) in values.iter().zip(columns) {
                            for (sum, &factor) in sums.iter_mut().zip(factors) {
                                *sum += value * factor;
                            }
                        }
                        pixels.copy_from_slice(&sums[..pixels.len()]);
                    }
                });
                // The interpolation can overshoot next to zeros.
                if N == 1 {
                    for pixel in pixels {
                        *pixel = T::from_f64_lossy(pixel.to_f64_exact().max(0.0));
                    }
                }
            });
    });
    result
}

/// The sums of weights in the directions of the raster, which has `area` pixels.
///
/// `evaluate` returns what a baseline contributes to a pixel, given the responses of its stations and the
/// weights of its `C` correlations.
fn coarse<const C: usize, const N: usize>(
    a_terms: &ATerms<'_>,
    responses: &[Jones],
    area: usize,
    weight_of_row: &[f64],
    evaluate: impl Fn(&Jones, &Jones, [f64; C]) -> [f64; N] + Sync,
) -> Vec<[f64; N]> {
    let mut rows: Vec<([usize; 2], [f64; C])> = (weight_of_row.as_chunks().0.par_iter())
        .enumerate()
        .filter(|(_, weights)| weights.iter().any(|&weight| weight != 0.0))
        .map(|(row, &weights)| {
            let [p, q] = a_terms.of_row(row);
            if p <= q {
                ([p, q], weights)
            } else {
                // The adjoint belongs to the reversed baseline.
                let mut weights = weights;
                if C == 4 {
                    weights.swap(1, 2);
                }
                ([q, p], weights)
            }
        })
        .collect();
    rows.par_sort_by_key(|&(responses, _)| responses);
    rows.dedup_by(|row, first| {
        let same = row.0 == first.0;
        if same {
            add(&mut first.1, &row.1);
        }
        same
    });
    // Each thread adds up all baselines in some directions, so that there is only one array of sums.
    let mut sums = vec![[0.0; N]; area];
    (sums.par_chunks_mut(JOB).enumerate()).for_each(|(job, sums)| {
        for &(baseline, weights) in &rows {
            let [p, q] =
                baseline.map(|response| &responses[response * area + job * JOB..][..sums.len()]);
            for ((sum, p), q) in sums.iter_mut().zip(p).zip(q) {
                add(sum, &evaluate(p, q, weights));
            }
        }
    });
    sums
}

fn add<const N: usize>(sum: &mut [f64; N], values: &[f64; N]) {
    for (sum, value) in sum.iter_mut().zip(values) {
        *sum += value;
    }
}

/// What a baseline contributes to the weight of Stokes I, given the weights of XX and YY.
fn intensity(p: &Jones, q: &Jones, weights: [f64; 2]) -> [f64; 1] {
    let power = |feed: usize| {
        let factor = p[feed][0] * q[feed][0].conj() + p[feed][1] * q[feed][1].conj();
        weights[feed] * f64::from(factor.norm_sqr())
    };
    [f64::midpoint(power(0), power(1))]
}

/// What a baseline contributes to the weights of pairs of Stokes parameters, given the weights of XX, XY, YX
/// and YY.
fn stokes(p: &Jones, q: &Jones, weights: [f64; 4]) -> [f64; 10] {
    let mut result = [0.0; 10];
    for (i, weight) in weights.into_iter().enumerate() {
        let (p, q) = (p[i / 2], q[i % 2]);
        let [[xx, xy], [yx, yy]] = p.map(|p| q.map(|q| p * q.conj()));
        // What this correlation measures of I, Q, U and V.
        let measured = [xx + yy, xx - yy, xy + yx, (xy - yx) * Complex::I];
        let pairs = (0..4).flat_map(|a| (a..4).map(move |b| [a, b]));
        for (sum, [a, b]) in result.iter_mut().zip(pairs) {
            let product = (measured[a] * measured[b].conj()).re;
            *sum += 0.5 * weight * f64::from(product);
        }
    }
    result
}

/// Factors with which the `size` pixels of the raster contribute to each pixel along an axis, one image pixel
/// after the other.
///
/// The raster samples a band-limited function, but not a periodic one. A taper makes it periodic before the
/// interpolation, and is divided out afterwards.
fn interpolation(pixels: usize, cells: usize, size: usize) -> Vec<f64> {
    const EPSILON: f64 = 1e-4;
    let taper = Taper::up_to(0.5 * pixels as f64 / cells as f64, EPSILON);
    let position = |index: usize, count: usize| index as f64 - (count / 2) as f64;
    (0..pixels)
        .flat_map(|pixel| {
            let x = position(pixel, pixels) / cells as f64;
            (0..size).map(move |i| {
                let sample = position(i, size) / size as f64;
                taper.evaluate(sample) / taper.evaluate(x) * periodic_sinc(x - sample, size as f64)
            })
        })
        .collect()
}

/// Interpolates a function with period 1 from `count` samples.
fn periodic_sinc(x: f64, count: f64) -> f64 {
    let tangent = (PI * x).tan();
    if tangent == 0.0 {
        1.0
    } else {
        (PI * count * x).sin() / (count * tangent)
    }
}

#[cfg(test)]
mod tests {
    use num_complex::Complex64;

    use super::*;
    use crate::raster;
    use crate::real::convert;

    const IMAGE: Image = Image {
        size: [48, 96],
        pixel_size: [4e-3, 2e-3],
        centre: [0.05, -0.02],
    };
    const EXTENT: f64 = 12.0;

    /// The response of a dish that points at the phase centre, with some leakage.
    fn response(station: usize, [l, m]: [f64; 2]) -> [[Complex64; 2]; 2] {
        let station = station as f64;
        let width = 0.01f64.mul_add(station, 0.09);
        let gain = Complex64::from_polar(
            (-(l * l + 1.2 * m * m) / (2.0 * width * width)).exp(),
            3.0 * station * l,
        );
        [[gain, gain.conj() * 0.1], [gain * 0.05, gain * 0.9]]
    }

    fn on_image<R>(image: &Image, f: impl Fn([f64; 2]) -> R) -> Vec<R> {
        (0..image.pixels())
            .map(|pixel| {
                let index = [pixel / image.size[1], pixel % image.size[1]];
                f(std::array::from_fn(|i| {
                    (index[i] as f64 - (image.size[i] / 2) as f64)
                        .mul_add(image.pixel_size[i], image.centre[i])
                }))
            })
            .collect()
    }

    #[test]
    fn weights_match_the_responses() {
        let raster = raster(&IMAGE, EXTENT).expect("a valid extent");
        let responses = (0..4)
            .flat_map(|station| on_image(&raster, |direction| response(station, direction)))
            .map(|response| response.map(|feed| feed.map(convert)))
            .collect();
        // Two sets of two stations.
        let a_terms = ATerms {
            responses,
            set_of_row: vec![0, 0, 1, 1, 1].into(),
            stations_of_row: vec![[0, 1], [1, 0], [0, 1], [0, 0], [1, 1]].into(),
            stations: 2,
            extent: EXTENT,
            ..ATerms::default()
        };
        let weights = [[1.0, 0.5], [2.0, 0.0], [0.0, 3.0], [0.5, 0.5], [0.0; 2]];
        let expected = on_image(&IMAGE, |direction| {
            let row = |(row, weights): (usize, [f64; 2])| {
                let [p, q] = a_terms
                    .of_row(row)
                    .map(|station| response(station, direction));
                let power = |feed: usize| {
                    (p[feed][0] * q[feed][0].conj() + p[feed][1] * q[feed][1].conj()).norm_sqr()
                };
                f64::midpoint(weights[0] * power(0), weights[1] * power(1))
            };
            weights.into_iter().enumerate().map(row).sum::<f64>()
        });
        let peak = expected.iter().copied().fold(0.0, f64::max);
        let actual =
            weight_image::<f64>(&IMAGE, &a_terms, weights.as_flattened()).expect("valid A-terms");
        for (actual, expected) in actual.iter().zip(&expected) {
            assert!(
                (actual - expected).abs() < 1e-3 * peak,
                "{actual} {expected}"
            );
        }

        assert_eq!(
            weight_image::<f32>(&IMAGE, &a_terms, &weights.as_flattened()[1..]),
            Err(Error::SelectionLength {
                expected: 10,
                actual: 9
            })
        );
    }
}
