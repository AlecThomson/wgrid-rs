//! Times the prototype of A-terms on a GPU, and compares it with direct sums.
//!
//! The arguments are the numbers of pixels, stations, integrations and channels. The field has the same
//! size for any number of pixels, and so have the subgrids.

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
use wgridrs::gpu_subgrid::{ATerms, GpuSubgridPlan, respond};
use wgridrs::subgrid::RowATerms;
use wgridrs::{Image, Options, SPEED_OF_LIGHT, WTerm, n_minus_one};
use wgridrs_testkit::{Array, DEVICE, Observation, random_phasors, relative_l2};

/// Relative accuracy apart from that of the A-terms.
const EPSILON: f64 = 1e-4;
/// Edge length of the image in radians.
const FIELD: f64 = 0.0993;
/// Edge length of the subgrids in cells. All visibilities are added to all pixels of their subgrid, so
/// that a small one is best, as long as it has room for more than the margins.
const SIZE: usize = 32;
/// Cells around the visibilities of a subgrid on each side. A dish with a diameter of 12 m needs 6.4
/// of them for a pair of responses, the taper 2.5, and the w-term up to 0.8 for each w-plane that
/// separates the layers.
const MARGIN: usize = 12;
/// Distance between layers in w-planes.
const HEIGHT: f64 = 4.0;
/// Number of pixels to compare with direct sums.
const SOURCES: usize = 12;

/// Voltage beam of a dish with a pointing error, and a phase that varies over the field.
fn response(slot: usize, station: usize, [l, m]: [f64; 2]) -> [Complex64; 2] {
    let (slot, station) = (slot as f64, station as f64);
    [0.0, 1.0].map(|feed| {
        let angle = 2.4 * station + 0.1 * slot + 0.5 * feed;
        let (y, x) = angle.sin_cos();
        let (l0, m0) = (l - 1e-3 * x, m - 1e-3 * y);
        Complex64::from_polar(
            (-(l0 * l0 + m0 * m0) / 5e-4).exp(),
            angle + 20.0 * (x * l + y * m),
        )
    })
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
    let geometry = Image {
        size: [pixels; 2],
        pixel_size: [FIELD / pixels as f64; 2],
        ..Image::default()
    };
    let count = baselines.visibilities();
    let visibilities = [1, 2].map(|seed| narrow(&random_phasors(count, seed)));
    let options = Options {
        w_term: WTerm::Correct { divide_by_n: false },
        epsilon: EPSILON,
        device: DEVICE,
        ..Options::default()
    };
    let (plan, planning) =
        time(|| wgridrs::plan::<f32>(baselines.clone(), &geometry, options.clone()))?;
    let (image, gridding) = time(|| wgridrs::grid(&plan, &visibilities[0]))?;
    let (_, degridding) = time(|| wgridrs::degrid(&plan, &image))?;
    println!("{pixels} pixels, {count} visibilities");
    println!(
        "Without A-terms: plan {planning:.3}, gridding {gridding:.3}, degridding {degridding:.3} s"
    );

    // Pixels on a spiral that covers the main beam.
    let sources: Vec<usize> = (0..SOURCES)
        .map(|i| {
            let radius = 0.3 * pixels as f64 * (i as f64 + 0.5) / SOURCES as f64;
            let (y, x) = (2.4 * i as f64).sin_cos();
            let index = |x: f64| (radius.mul_add(x, 0.5 * pixels as f64)).round() as usize;
            index(x) * pixels + index(y)
        })
        .collect();
    let mut sky = vec![0.0_f32; pixels * pixels];
    for &source in &sources {
        sky[source] = 1.0;
    }
    // The margins are in cells, whose size depends on the oversampling. The accuracy is that of a kernel
    // that the prototype does not use.
    let options = Options {
        oversampling: 1.2..=1.3,
        epsilon: 1e-3,
        ..options
    };
    let plan = wgridrs::plan::<f32>(baselines, &geometry, options)?;
    for integrations in [30, 1] {
        let rows: Vec<RowATerms> = (observation.stations.iter())
            .map(|row| RowATerms {
                slot: row.slot / integrations,
                stations: row.stations,
            })
            .collect();
        let slots = times.div_ceil(integrations);
        let exact = Exact::new(&observation, &geometry, &rows, &sources, &visibilities);
        let start = Instant::now();
        let responses = respond(&plan, [slots, stations], SIZE, response);
        let responding = start.elapsed().as_secs_f64();
        let a_terms = ATerms {
            rows: &rows,
            stations,
            responses: &responses,
        };
        let (subgrids, preparing) =
            time(|| GpuSubgridPlan::new(&plan, &a_terms, [SIZE, MARGIN], HEIGHT, EPSILON))?;
        let subgrids = subgrids.ok_or("no visibilities")?;
        let (image, gridding) = time(|| subgrids.grid(visibilities.each_ref().map(Vec::as_slice)))?;
        let (predicted, degridding) = time(|| subgrids.degrid(&sky))?;
        let image: Vec<f32> = sources.iter().map(|&source| image[source]).collect();
        let predicted: Vec<Complex32> = (predicted.iter())
            .flat_map(|feed| feed.iter().step_by(STRIDE).copied())
            .collect();
        let [number, layers] = subgrids.summary();
        println!(
            "A-terms for every {integrations} integrations: {number} subgrids, {layers} layers"
        );
        println!("  evaluating A-terms {responding:.3} s, not counted below");
        println!("  plan {preparing:.3}, gridding {gridding:.3}, degridding {degridding:.3} s");
        println!(
            "  errors {:.1e} and {:.1e}",
            relative_l2(&image, &exact.gridded),
            relative_l2(&predicted, &exact.degridded),
        );
    }
    Ok(())
}

/// Step from one visibility to the next that is compared.
const STRIDE: usize = 101;

/// Direct sums.
struct Exact {
    gridded: Vec<f64>,
    degridded: Vec<Complex64>,
}

impl Exact {
    fn new(
        observation: &Observation,
        geometry: &Image,
        rows: &[RowATerms],
        sources: &[usize],
        visibilities: &[Vec<Complex32>; 2],
    ) -> Self {
        let channels = observation.frequencies.len();
        // What a unit source in a pixel adds to a visibility of a feed.
        let term = |index: usize, source: usize, feed: usize| {
            let [u, v, w] = observation.uvw[index / channels];
            let scale = observation.frequencies[index % channels] / SPEED_OF_LIGHT;
            let direction = [source / geometry.size[1], source % geometry.size[1]];
            let [l, m] = std::array::from_fn(|i| {
                (direction[i] as f64 - (geometry.size[i] / 2) as f64) * geometry.pixel_size[i]
            });
            let RowATerms { slot, stations } = rows[index / channels];
            let [p, q] = stations.map(|station| response(slot, station, [l, m])[feed]);
            let turns = scale * (u * l + v * m - w * n_minus_one([l, m]));
            p * q.conj() * Complex64::cis(-TAU * turns)
        };
        let count = visibilities[0].len();
        Self {
            gridded: (sources.par_iter())
                .map(|&source| {
                    let part = |index: usize| -> f64 {
                        (0..2)
                            .map(|feed| {
                                let value = visibilities[feed][index];
                                let value = Complex64::new(value.re.into(), value.im.into());
                                (value * term(index, source, feed).conj()).re
                            })
                            .sum()
                    };
                    (0..count).into_par_iter().map(part).sum()
                })
                .collect(),
            degridded: (0..2)
                .flat_map(|feed| (0..count).step_by(STRIDE).map(move |index| (feed, index)))
                .map(|(feed, index)| sources.iter().map(|&s| term(index, s, feed)).sum())
                .collect(),
        }
    }
}

fn narrow(values: &[Complex64]) -> Vec<Complex32> {
    (values.iter())
        .map(|z| Complex32::new(z.re as f32, z.im as f32))
        .collect()
}
