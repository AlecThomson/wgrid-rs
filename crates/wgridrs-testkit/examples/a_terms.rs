//! Times gridding with and without A-terms on a GPU, and compares the former with direct sums.
//!
//! The arguments are the numbers of pixels, stations, integrations and channels. The field has the same
//! size for any number of pixels.

#![expect(
    clippy::print_stdout,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "a program that prints measurements"
)]

use std::error::Error;
use std::f64::consts::TAU;
use std::time::Instant;

use num_complex::{Complex32, Complex64};
use rayon::prelude::*;
use wgridrs::{
    ATerms, Image, Options, SPEED_OF_LIGHT, WTerm, degrid, grid, n_minus_one, plan, raster,
};
use wgridrs_testkit::a_terms::RowStations;
use wgridrs_testkit::{Array, DEVICE, Observation, random_phasors, relative_l2};

/// Edge length of the image in radians.
const FIELD: f64 = 0.0993;

/// Diameter of the dishes in wavelengths, 12 m at 1.4 GHz.
const EXTENT: f64 = 56.0;

/// Number of pixels to compare with direct sums.
const SOURCES: usize = 12;

/// Step from one visibility to the next that is compared.
const STRIDE: usize = 101;

/// Voltage beam of a dish with a pointing error, and a phase that varies over the field.
fn response(set: usize, station: usize, feed: usize, [l, m]: [f64; 2]) -> Complex64 {
    let angle = 2.4 * station as f64 + 0.1 * set as f64 + 0.5 * feed as f64;
    let (y, x) = angle.sin_cos();
    let (l0, m0) = (l - 1e-3 * x, m - 1e-3 * y);
    Complex64::from_polar(
        (-(l0 * l0 + m0 * m0) / 5e-4).exp(),
        angle + 20.0 * (x * l + y * m),
    )
}

/// Evaluates the responses of all stations in all directions of a raster.
fn respond(raster: &Image, [sets, stations]: [usize; 2]) -> Vec<[[Complex32; 2]; 2]> {
    let area = raster.pixels();
    (0..sets * stations * area)
        .into_par_iter()
        .map(|index| {
            let station = index / area;
            let direction = direction(raster, index % area);
            let feed = |feed| {
                narrow(response(
                    station / stations,
                    station % stations,
                    feed,
                    direction,
                ))
            };
            [[feed(0), Complex32::ZERO], [Complex32::ZERO, feed(1)]]
        })
        .collect()
}

/// Direction cosines of a pixel.
fn direction(image: &Image, pixel: usize) -> [f64; 2] {
    let position = [pixel / image.size[1], pixel % image.size[1]];
    std::array::from_fn(|i| (position[i] as f64 - (image.size[i] / 2) as f64) * image.pixel_size[i])
}

/// The part of a long track around transit, with 9 seconds between integrations.
fn observe(stations: usize, times: usize, channels: usize) -> Observation {
    const STEPS: usize = 3200;
    let array = Array {
        stations,
        radius: 3.0e3,
        latitude: -0.47,
        seed: 1,
    };
    let frequencies = (0..channels)
        .map(|i| 1.36e9 + 3.6e7 * i as f64 / channels as f64)
        .collect();
    let mut observation = array.observe(-1.5, STEPS, frequencies);
    let step = stations * (stations - 1) / 2;
    let range = (STEPS / 2) * step..(STEPS / 2 + times) * step;
    observation.uvw = observation.uvw[range.clone()].to_vec();
    observation.stations = observation.stations[range].to_vec();
    for row in &mut observation.stations {
        row.slot -= STEPS / 2;
    }
    observation
}

/// Time in seconds of the second of two calls, which does not include the compilation of kernels.
fn time<R, E>(mut f: impl FnMut() -> Result<R, E>) -> Result<(R, f64), E> {
    f()?;
    let start = Instant::now();
    let result = f()?;
    Ok((result, start.elapsed().as_secs_f64()))
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut arguments = std::env::args().skip(1).map(|x| x.parse::<usize>());
    let mut next = |default| arguments.next().unwrap_or(Ok(default));
    let (pixels, stations) = (next(8192)?, next(36)?);
    let (times, channels) = (next(97)?, next(36)?);
    let observation = observe(stations, times, channels);
    let baselines = observation.baselines();
    let image = Image {
        size: [pixels; 2],
        pixel_size: [FIELD / pixels as f64; 2],
        ..Image::default()
    };
    let count = baselines.visibilities();
    let visibilities: Vec<Complex32> =
        (random_phasors(2 * count, 1).into_iter().map(narrow)).collect();
    let options = Options {
        w_term: WTerm::Correct { divide_by_n: false },
        device: DEVICE,
        ..Options::default()
    };
    println!("{pixels} pixels, {count} visibilities, times in s");

    // The first range rules out subgrids.
    for (method, oversampling) in [("kernel", 1.3..=2.6), ("fastest method", 1.1..=2.6)] {
        let options = Options {
            oversampling,
            ..options.clone()
        };
        let (scalar, planning) = time(|| plan::<f32>(baselines.clone(), &image, options.clone()))?;
        let (dirty, gridding) = time(|| grid(&scalar, &visibilities[..count]))?;
        let (_, degridding) = time(|| degrid(&scalar, &dirty))?;
        println!(
            "No A-terms, {method}: plan {planning:.3}, gridding {gridding:.3}, degridding {degridding:.3}"
        );
    }

    // Pixels on a spiral that covers the main beam.
    let sources: Vec<usize> = (0..SOURCES)
        .map(|i| {
            let radius = 0.3 * pixels as f64 * (i as f64 + 0.5) / SOURCES as f64;
            let (y, x) = (2.4 * i as f64).sin_cos();
            let index = |x: f64| radius.mul_add(x, 0.5 * pixels as f64).round() as usize;
            index(x) * pixels + index(y)
        })
        .collect();
    let mut sky = vec![0.0_f32; image.pixels()];
    for &source in &sources {
        sky[source] = 1.0;
    }
    let raster = raster(&image, EXTENT)?;
    for integrations in [30, 1] {
        let rows: Vec<RowStations> = (observation.stations.iter())
            .map(|row| RowStations {
                slot: row.slot / integrations,
                stations: row.stations,
            })
            .collect();
        let responses = respond(&raster, [times.div_ceil(integrations), stations]);
        let set_of_row: Vec<usize> = rows.iter().map(|row| row.slot).collect();
        let stations_of_row: Vec<[usize; 2]> = rows.iter().map(|row| row.stations).collect();
        let a_terms = ATerms {
            responses: responses.as_slice().into(),
            set_of_row: set_of_row.as_slice().into(),
            stations_of_row: stations_of_row.as_slice().into(),
            stations,
            extent: EXTENT,
            ..ATerms::default()
        };
        let options = Options {
            a_terms: Some(a_terms),
            ..options.clone()
        };
        let (plan, planning) = time(|| plan::<f32>(baselines.clone(), &image, options.clone()))?;
        let (dirty, gridding) = time(|| grid(&plan, &visibilities))?;
        let (predicted, degridding) = time(|| degrid(&plan, &sky))?;
        println!(
            "A-terms for every {integrations} integrations: plan {planning:.3}, gridding {gridding:.3}, degridding {degridding:.3}"
        );

        let exact = Exact {
            observation: &observation,
            image: &image,
            rows: &rows,
        };
        let dirty: Vec<f32> = sources.iter().map(|&source| dirty[source]).collect();
        let predicted: Vec<Complex32> = predicted.into_iter().step_by(STRIDE).collect();
        println!(
            "Errors {:.1e} and {:.1e}",
            relative_l2(&dirty, &exact.grid(&visibilities, &sources)),
            relative_l2(&predicted, &exact.degrid(visibilities.len(), &sources)),
        );
    }
    Ok(())
}

/// Direct sums.
struct Exact<'a> {
    observation: &'a Observation,
    image: &'a Image,
    rows: &'a [RowStations],
}

impl Exact<'_> {
    /// What a unit source in a pixel adds to a visibility. The feeds vary fastest.
    fn term(&self, index: usize, source: usize) -> Complex64 {
        let frequencies = &self.observation.frequencies;
        let (index, feed) = (index / 2, index % 2);
        let (row, channel) = (index / frequencies.len(), index % frequencies.len());
        let [u, v, w] =
            self.observation.uvw[row].map(|x| x * frequencies[channel] / SPEED_OF_LIGHT);
        let [l, m] = direction(self.image, source);
        let RowStations { slot, stations } = self.rows[row];
        let [p, q] = stations.map(|station| response(slot, station, feed, [l, m]));
        let turns = u * l + v * m - w * n_minus_one([l, m]);
        p * q.conj() * Complex64::cis(-TAU * turns)
    }

    /// The image in some pixels.
    fn grid(&self, visibilities: &[Complex32], sources: &[usize]) -> Vec<f64> {
        let term = |source: usize, (index, value): (usize, &Complex32)| {
            let value = Complex64::new(value.re.into(), value.im.into());
            (value * self.term(index, source).conj()).re
        };
        sources
            .iter()
            .map(|&source| {
                let terms = visibilities.par_iter().enumerate();
                0.5 * terms
                    .map(|visibility| term(source, visibility))
                    .sum::<f64>()
            })
            .collect()
    }

    /// Every [`STRIDE`]th visibility of sources with unit flux density.
    fn degrid(&self, count: usize, sources: &[usize]) -> Vec<Complex64> {
        (0..count)
            .step_by(STRIDE)
            .map(|index| sources.iter().map(|&source| self.term(index, source)).sum())
            .collect()
    }
}

const fn narrow(z: Complex64) -> Complex32 {
    Complex32::new(z.re as f32, z.im as f32)
}
