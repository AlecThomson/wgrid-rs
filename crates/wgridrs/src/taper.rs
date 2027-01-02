//! The taper of subgrids, and the error that comes from their size.

use std::f64::consts::TAU;
use std::sync::Arc;

use num_complex::{Complex, Complex64};
use rayon::prelude::*;
use rustfft::{Fft, FftPlanner};

use crate::Real;
use crate::a_terms::{ATerms, Raster};
use crate::layout::{Axis, Layout};

/// The function `exp(β (√(1 − 4x²) − 1))` on `[−1/2, 1/2]`, the extent of a coarse image.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Taper {
    beta: f64,
}

impl Taper {
    /// The strongest taper that `epsilon` needs and for which rounding errors stay below `limit`.
    ///
    /// Rounding adds noise of the same strength to all cells of a subgrid, and thus to all pixels of its
    /// image. The final division amplifies it at the edge.
    pub(crate) fn new(layout: &Layout, epsilon: f64, limit: f64, precision: f64) -> Self {
        /// Noise in units of the precision. Measurements gave 0.7 to 1.4 on the CPU. This is too low for Vulkan.
        const NOISE: f64 = 2.0;
        const STEP: f64 = 0.25;
        let mut taper = Self::unlimited(layout, epsilon);
        while taper.beta > STEP && NOISE * precision * taper.amplification(layout) > limit {
            taper.beta -= STEP;
        }
        taper
    }

    /// The taper that `epsilon` needs without rounding errors, for the image of a layout.
    pub(crate) fn unlimited(layout: &Layout, epsilon: f64) -> Self {
        let edge = [layout.rows, layout.columns]
            .map(|axis| 0.5 * axis.pixels as f64 / axis.cells as f64)
            .into_iter()
            .fold(0.0, f64::max);
        Self::up_to(edge, epsilon)
    }

    /// The taper that `epsilon` needs without rounding errors, for an image that ends at `edge`.
    pub(crate) fn up_to(edge: f64, epsilon: f64) -> Self {
        // The transform falls to exp(−β) of its peak. The final division amplifies this by the
        // inverse of the taper, so their ratio has to reach epsilon.
        Self {
            beta: -epsilon.ln() / (1.0 - 4.0 * edge * edge).sqrt(),
        }
    }

    /// Ratio by which the taper and its division increase noise in the image, relative to the signal.
    fn amplification(self, layout: &Layout) -> f64 {
        const POINTS: usize = 64;
        let mean_square = |edge: f64, f: &dyn Fn(f64) -> f64| {
            let points = (0..POINTS).map(|i| edge * (i as f64 + 0.5) / POINTS as f64);
            points.map(|x| f(x).powi(2)).sum::<f64>() / POINTS as f64
        };
        let along = |axis: &Axis| {
            let edge = 0.5 * axis.pixels as f64 / axis.cells as f64;
            let noise = mean_square(edge, &|x| self.evaluate(x).recip());
            (noise * mean_square(0.5, &|x| self.evaluate(x))).sqrt()
        };
        along(&layout.rows) * along(&layout.columns)
    }

    /// Error of the image between the pixels of a coarse image with `size` pixels, for each axis.
    ///
    /// The taper ends with a cusp of height exp(−β), whose transform falls slowly and wraps around the subgrid.
    /// This matters for a weak taper, wherever the visibility is in the subgrid.
    fn cusp(self, layout: &Layout, size: usize) -> [f64; 2] {
        let mut planner = FftPlanner::new();
        let mut values: Vec<Complex64> = (0..size)
            .map(|i| self.evaluate(i as f64 / size as f64 - 0.5).into())
            .collect();
        planner.plan_fft_forward(size).process(&mut values);
        // Moves the image by half a pixel, to where the interpolation is worst.
        for (cell, value) in values.iter_mut().enumerate() {
            let distance = if cell < size / 2 {
                cell as f64
            } else {
                cell as f64 - size as f64
            };
            *value *= Complex64::cis(0.5 * TAU * distance / size as f64) / size as f64;
        }
        planner.plan_fft_inverse(size).process(&mut values);
        [layout.rows, layout.columns].map(|axis| {
            let edge = 0.5 * axis.pixels as f64 / axis.cells as f64;
            let (sum, count) = (values.iter().enumerate())
                .map(|(i, value)| ((i as f64 + 0.5) / size as f64 - 0.5, value))
                .filter(|(x, _)| x.abs() <= edge)
                .fold((0.0, 0.0), |(sum, count), (x, value)| {
                    let taper = self.evaluate(x);
                    (sum + ((value - taper) / taper).norm_sqr(), count + 1.0)
                });
            // The error is a wave that is zero on the pixels.
            (0.5 * sum / f64::max(count, 1.0)).sqrt()
        })
    }

    /// The pixels of a coarse image with `size` pixels along each axis, by rows.
    pub(crate) fn pixels(self, layout: &Layout, size: usize) -> Vec<Pixel> {
        let axes = [layout.rows, layout.columns];
        (0..size * size)
            .map(|pixel| {
                let x = [pixel / size, pixel % size].map(|i| i as f64 / size as f64 - 0.5);
                let [row, column] = std::array::from_fn(|i| {
                    axes[i].centre + x[i] * axes[i].cells as f64 * axes[i].pixel_size
                });
                Pixel {
                    taper: self.evaluate(x[0]) * self.evaluate(x[1]),
                    screen: layout.w_planes.map_or(0.0, |planes| {
                        -planes.step * layout.screen(row, column, planes.shift)
                    }),
                    inside: (axes.iter().zip(x))
                        .all(|(axis, x)| 2.0 * x.abs() * axis.cells as f64 <= axis.pixels as f64),
                }
            })
            .collect()
    }

    pub(crate) fn evaluate(self, x: f64) -> f64 {
        let base = (1.0 - 4.0 * x * x).max(0.0);
        (self.beta * (base.sqrt() - 1.0)).exp()
    }
}

/// A pixel of a coarse image.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Pixel {
    pub(crate) taper: f64,
    /// Phase in turns per w-plane that a visibility is away from the centre of its subgrid.
    pub(crate) screen: f64,
    /// Whether it belongs to the image, and not to its surroundings.
    inside: bool,
}

/// Measures how much of the visibilities would fall outside their subgrids, for some of the responses.
pub(crate) struct Probe {
    /// Number of pixels along each axis of the raster.
    pub(crate) size: usize,
    /// What a feed measures of a unit source in each pixel, for some rows.
    products: Vec<Vec<Complex64>>,
    /// The sum of its squares over the image and all products.
    power: f64,
    /// Its root mean square at the ends of each axis, relative to that over the image.
    ends: [f64; 2],
    forward: Arc<dyn Fft<f64>>,
    inverse: Arc<dyn Fft<f64>>,
}

impl Probe {
    /// Number of rows whose responses are used.
    const ROWS: usize = 16;

    /// Number of feeds, each of which has its own product.
    const FEEDS: usize = 2;

    /// Upper bound to the memory needed to divide visibilities with responses, in bytes, apart from the
    /// visibilities.
    pub(crate) fn fixed_memory(raster: &Raster) -> usize {
        let products = Self::FEEDS * Self::ROWS;
        // Each thread transforms a product. Its scratch space takes a few times the length of a row.
        let threads = rayon::current_num_threads().min(products);
        let thread = raster.area() + 8 * raster.size;
        (products * raster.area() + threads * thread) * size_of::<Complex64>()
            + raster.area() * size_of::<Pixel>()
    }

    /// Uses the responses of some of `rows`, or a uniform one if these are zero.
    pub(crate) fn of_responses(
        a_terms: &ATerms<'_>,
        rows: &[usize],
        raster: &Raster,
        layout: &Layout,
    ) -> Self {
        /// Spreads multiples evenly, whatever the order of the rows.
        const GOLDEN_RATIO: f64 = 0.618_033_988_749_895;
        let area = raster.area();
        let row = |i: usize| {
            let position = (i as f64 * GOLDEN_RATIO).fract() * rows.len() as f64;
            rows.get(crate::layout::to_count(position).min(rows.len().saturating_sub(1)))
        };
        let products = (0..Self::ROWS)
            .filter_map(row)
            .flat_map(|&row| {
                let [p, q] = a_terms.of_row(row).map(|response| {
                    a_terms.responses[response * area..(response + 1) * area].iter()
                });
                let pairs: Vec<_> = p.zip(q).collect();
                std::array::from_fn::<_, { Self::FEEDS }, _>(|feed| {
                    let product = |(p, q): &(&[_; 2], &[_; 2])| {
                        let widen =
                            |z: num_complex::Complex32| Complex64::new(z.re.into(), z.im.into());
                        let (p, q): ([_; 2], [_; 2]) = (p[feed], q[feed]);
                        widen(p[0]) * widen(q[0]).conj() + widen(p[1]) * widen(q[1]).conj()
                    };
                    pairs.iter().map(product).collect::<Vec<_>>()
                })
            })
            .collect();
        let probe = Self::new(products, raster.size, layout);
        if probe.power > 0.0 {
            probe
        } else {
            Self::uniform(raster.size, layout)
        }
    }

    /// Without A-terms.
    pub(crate) fn uniform(size: usize, layout: &Layout) -> Self {
        Self::new(vec![vec![Complex64::ONE; size * size]], size, layout)
    }

    fn new(products: Vec<Vec<Complex64>>, size: usize, layout: &Layout) -> Self {
        let pixels = Taper::unlimited(layout, 1.0).pixels(layout, size);
        let power: f64 = (products
            .iter()
            .flat_map(|product| product.iter().zip(&pixels)))
        .filter(|(_, pixel)| pixel.inside)
        .map(|(value, _)| value.norm_sqr())
        .sum();
        let inside = pixels.iter().filter(|pixel| pixel.inside).count();
        // `along` and `across` are the distances between pixels along an axis and the other one.
        let ends = [(size, 1), (1, size)].map(|(along, across)| {
            let line = (0..size).filter(|i| pixels[along * (size / 2) + across * i].inside);
            let (sum, count) = line.fold((0.0, 0), |(sum, count), i| {
                let first = across * i;
                let values = products
                    .iter()
                    .flat_map(|product| [product[first], product[first + along * (size - 1)]]);
                (
                    sum + values.map(|value| value.norm_sqr()).sum::<f64>(),
                    count + 2,
                )
            });
            (sum * inside as f64 / (power * f64::from(count))).sqrt()
        });
        let mut planner = FftPlanner::new();
        Self {
            size,
            products,
            power,
            ends,
            forward: planner.plan_fft_forward(size),
            inverse: planner.plan_fft_inverse(size),
        }
    }

    /// Relative error of the image that does not depend on where the visibilities are.
    pub(crate) fn least_error(&self, taper: Taper, layout: &Layout) -> f64 {
        let [row, column] = taper.cusp(layout, self.size);
        (self.ends[0] * row).hypot(self.ends[1] * column)
    }

    /// Relative error of the image with the taper of `pixels`, if the visibilities are `margin` cells from the edge of their subgrids
    /// and `offset` w-planes from its centre.
    pub(crate) fn error(&self, pixels: &[Pixel], margin: usize, offset: f64) -> f64 {
        let size = self.size;
        let distance = |cell: usize| cell.min(size - cell);
        let lost: f64 = (self.products.par_iter())
            .map(|product| {
                let mut values: Vec<Complex64> = (product.iter().zip(pixels))
                    .map(|(value, pixel)| {
                        value * Complex64::from_polar(pixel.taper, TAU * offset * pixel.screen)
                    })
                    .collect();
                let mut scratch = vec![Complex64::ZERO; self.forward.get_inplace_scratch_len()];
                transform(&*self.forward, &mut values, &mut scratch);
                for (cell, value) in values.iter_mut().enumerate() {
                    if distance(cell / size).max(distance(cell % size)) <= margin {
                        *value = Complex64::ZERO;
                    }
                }
                scratch.resize(self.inverse.get_inplace_scratch_len(), Complex64::ZERO);
                transform(&*self.inverse, &mut values, &mut scratch);
                (values.iter().zip(pixels))
                    .filter(|(_, pixel)| pixel.inside)
                    .map(|(value, pixel)| value.norm_sqr() / (pixel.taper * pixel.taper))
                    .sum::<f64>()
            })
            .sum();
        // The transforms are not normalised.
        let scale = ((size * size) as f64).recip();
        if lost == 0.0 {
            0.0
        } else {
            scale * (lost / self.power).sqrt()
        }
    }
}

/// Transforms a square array along both axes, which returns it to its original order.
pub(crate) fn transform<T: Real>(
    fft: &dyn Fft<T>,
    values: &mut [Complex<T>],
    scratch: &mut [Complex<T>],
) {
    let size = fft.len();
    for _ in 0..2 {
        fft.process_with_scratch(values, scratch);
        for row in 0..size {
            for column in 0..row {
                values.swap(row * size + column, column * size + row);
            }
        }
    }
}
