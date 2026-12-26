//! Measures how the run times of the gridder and ducc grow with the image size and the number of
//! visibilities, in single precision.
//!
//! It times every combination of the two, because they depend on each other: a large image hides the
//! cost of the visibilities, and the reverse. An argument sets the largest image size.
//!
//! ducc runs with the number of threads that suits it best, because small images take longer with too
//! many.

#![expect(clippy::print_stdout, reason = "the output is the result")]

use std::error::Error;
use std::hint::black_box;
use std::iter::successors;
use std::time::Instant;

use ducc::Ducc;
use num_complex::Complex32;
use wgridrs::{Options, WTerm};
use wgridrs_testkit::{Array, DEVICE};

const SIZES: [usize; 4] = [1024, 2048, 4096, 8192];
/// Numbers of integrations, each with 129 024 visibilities.
const TIMES: [usize; 3] = [8, 32, 128];
const REPEATS: usize = 3;
/// How many numbers of threads to try with ducc, each half the previous one.
const THREADS: usize = 4;
const EPSILON: f64 = 1e-4;
const NAMES: [&str; 4] = ["wgridrs grid", "ducc grid", "wgridrs degrid", "ducc degrid"];

/// Run times for one combination, in seconds and in the order of [`NAMES`].
struct Sample {
    pixels: f64,
    visibilities: f64,
    seconds: [f64; 4],
}

/// Shortest of a few run times. The first may include compiling for the GPU.
fn time<R, E>(f: impl Fn() -> Result<R, E>) -> Result<f64, E> {
    (0..REPEATS).try_fold(f64::INFINITY, |shortest, _| {
        let start = Instant::now();
        black_box(f()?);
        Ok(shortest.min(start.elapsed().as_secs_f64()))
    })
}

/// Shortest of a few run times with the best number of threads.
fn time_threads<R, E>(f: impl Fn(usize) -> Result<R, E>) -> Result<f64, E> {
    let counts = successors(Some(ducc::max_threads()), |threads| Some(threads / 2));
    let (mut shortest, mut best) = (f64::INFINITY, 0);
    for threads in counts.take(THREADS).take_while(|&threads| threads > 0) {
        let start = Instant::now();
        black_box(f(threads)?);
        let seconds = start.elapsed().as_secs_f64();
        if seconds < shortest {
            (shortest, best) = (seconds, threads);
        }
    }
    Ok(shortest.min(time(|| f(best))?))
}

fn measure(array: &Array, size: usize, times: usize) -> Result<Sample, Box<dyn Error>> {
    let frequencies = (0..64).map(|i| 1.1e9 + 4e6 * f64::from(i)).collect();
    let observation = array.observe(-0.8, times, frequencies);
    let baselines = observation.baselines();
    let geometry = observation.geometry(size);
    let w_term = WTerm::Correct { divide_by_n: false };
    let ducc = |threads| Ducc {
        epsilon: EPSILON,
        threads,
    };
    let plan = || {
        wgridrs::plan(
            baselines.clone(),
            &geometry,
            Options {
                w_term,
                epsilon: EPSILON,
                device: DEVICE,
                ..Options::default()
            },
        )
    };
    let visibilities = vec![Complex32::ONE; baselines.visibilities()];
    let image = wgridrs::grid(&plan()?, &visibilities)?;
    Ok(Sample {
        pixels: (size * size) as f64,
        visibilities: baselines.visibilities() as f64,
        seconds: [
            time(|| plan().and_then(|plan| wgridrs::grid(&plan, &visibilities)))?,
            time_threads(|threads| {
                ducc(threads).grid(&baselines, &geometry, w_term, &visibilities)
            })?,
            time(|| plan().and_then(|plan| wgridrs::degrid(&plan, &image)))?,
            time_threads(|threads| ducc(threads).degrid(&baselines, &geometry, w_term, &image))?,
        ],
    })
}

/// Fits `log t = c + p log(pixels) + v log(visibilities) + b log(pixels) log(visibilities)`, with
/// logarithms to base 2 and the last two of these centred on their means.
///
/// Returns `p`, `v`, `b` and the root mean square of the residuals. The samples must have every
/// combination of their pixels and visibilities. The terms are then orthogonal, so that each
/// coefficient is a projection.
fn fit(samples: &[Sample], seconds: impl Fn(&Sample) -> f64) -> [f64; 4] {
    let centred = |value: &dyn Fn(&Sample) -> f64| {
        let logs: Vec<f64> = samples.iter().map(|sample| value(sample).log2()).collect();
        let mean = logs.iter().sum::<f64>() / logs.len() as f64;
        logs.into_iter().map(|log| log - mean).collect::<Vec<_>>()
    };
    let pixels = centred(&|sample| sample.pixels);
    let visibilities = centred(&|sample| sample.visibilities);
    let both = pixels.iter().zip(&visibilities).map(|(p, v)| p * v);
    let mut residuals = centred(&seconds);
    let [p, v, b] = [pixels.clone(), visibilities.clone(), both.collect()].map(|term| {
        let product: f64 = term.iter().zip(&residuals).map(|(x, y)| x * y).sum();
        let coefficient = product / term.iter().map(|x| x * x).sum::<f64>();
        for (residual, x) in residuals.iter_mut().zip(term) {
            *residual -= coefficient * x;
        }
        coefficient
    });
    let squares: f64 = residuals.iter().map(|r| r * r).sum();
    [p, v, b, (squares / residuals.len() as f64).sqrt()]
}

fn main() -> Result<(), Box<dyn Error>> {
    // Cargo adds arguments of its own.
    let largest = std::env::args().find_map(|argument| argument.parse().ok());
    let sizes = SIZES.map(|size| (size <= largest.unwrap_or(usize::MAX)).then_some(size));
    let array = Array {
        stations: 64,
        radius: 4.0e3,
        latitude: -0.536,
        seed: 0,
    };
    println!(
        "ducc uses up to {} threads. Times are in ms.\n",
        ducc::max_threads()
    );
    println!(
        "| Size | Visibilities / 10⁶ | {} | Grid speed-up | Degrid speed-up |",
        NAMES.join(" | ")
    );
    println!("|{}", "---:|".repeat(8));
    let mut samples = Vec::new();
    for size in sizes.into_iter().flatten() {
        for times in TIMES {
            let sample = measure(&array, size, times)?;
            let [grid, ducc_grid, degrid, ducc_degrid] = sample.seconds.map(|t| 1e3 * t);
            println!(
                "| {size} | {:.1} | {grid:.0} | {ducc_grid:.0} | {degrid:.0} | {ducc_degrid:.0} | {:.1} | {:.1} |",
                1e-6 * sample.visibilities,
                ducc_grid / grid,
                ducc_degrid / degrid,
            );
            samples.push(sample);
        }
    }

    println!("\nExponents of the run time, and their change per doubling of the other quantity:\n");
    println!("| | Pixels | Visibilities | Change | Scatter / % |\n|---|---:|---:|---:|---:|");
    for (i, name) in NAMES.iter().enumerate() {
        let [pixels, visibilities, both, scatter] = fit(&samples, |sample| sample.seconds[i]);
        println!(
            "| {name} | {pixels:.2} | {visibilities:.2} | {both:+.3} | {:.0} |",
            100.0 * (scatter.exp2() - 1.0)
        );
    }
    Ok(())
}
