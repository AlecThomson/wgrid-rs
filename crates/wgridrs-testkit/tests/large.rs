//! Checks the gridder on problems that are too large for direct sums over all pixels.
//!
//! Most of these tests compare with ducc. Both often choose the same kernel, and then agree much better
//! than requested. This is sensitive to mistakes in handling many visibilities, tiles and w-planes, but
//! not to errors of the kernels, which only the direct sums reveal.

use std::collections::BTreeSet;
use std::error::Error;
use std::time::{Duration, Instant};

use ducc::Ducc;
use num_complex::{Complex, Complex64};
use wgridrs::{Image, Options, WTerm};
use wgridrs_testkit::{
    Array, DEVICE, DOUBLE, Narrow, Observation, direct, random_phasors, relative_l2,
};

type TestResult = Result<(), Box<dyn Error>>;

const FULL: WTerm = WTerm::Correct { divide_by_n: true };

/// Has 65 000 visibilities for each of the times.
fn observation(radius: f64, times: usize) -> Observation {
    let array = Array {
        stations: 64,
        radius,
        latitude: -0.5,
        seed: 1,
    };
    let frequencies = (0..32).map(|i| 1.0e9 + 1.0e7 * f64::from(i)).collect();
    array.observe(-0.7, times, frequencies)
}

fn random_visibilities<T: Narrow>(count: usize) -> Vec<Complex<T>> {
    let narrow = |v: Complex64| Complex::new(T::narrow(v.re), T::narrow(v.im));
    random_phasors(count, 2).into_iter().map(narrow).collect()
}

/// Compares both transforms.
fn compare<T: Narrow + ducc::Precision>(
    observation: &Observation,
    geometry: &Image,
    w_term: WTerm,
    epsilon: f64,
) -> TestResult {
    let baselines = observation.baselines();
    let visibilities: Vec<Complex<T>> = random_visibilities(baselines.visibilities());
    let image: Vec<T> = random_phasors(geometry.pixels(), 3)
        .iter()
        .map(|v| T::narrow(v.re))
        .collect();
    let ducc = Ducc {
        epsilon,
        threads: 0,
    };
    let plan = wgridrs::plan(
        baselines.clone(),
        geometry,
        Options {
            w_term,
            epsilon,
            ..Options::default()
        },
    )?;
    let differences: [f64; 2] = [
        relative_l2(
            &wgridrs::grid(&plan, &visibilities)?,
            &ducc.grid(&baselines, geometry, w_term, &visibilities)?,
        ),
        relative_l2(
            &wgridrs::degrid(&plan, &image)?,
            &ducc.degrid(&baselines, geometry, w_term, &image)?,
        ),
    ];
    assert!(
        differences.iter().all(|&difference| difference < epsilon),
        "{w_term:?}: {differences:?} exceed {epsilon:e}"
    );
    Ok(())
}

#[test]
fn agrees_on_many_w_planes() -> TestResult {
    let observation = observation(150.0, 4);
    let geometry = observation.geometry(1024);
    compare::<f32>(&observation, &geometry, FULL, 1e-4)?;
    compare::<f64>(&observation, &geometry, FULL, 1e-9)
}

/// The whole coverage fits into a few tiles, each of which holds many blocks.
#[test]
fn agrees_on_crowded_tiles() -> TestResult {
    let observation = observation(1.0e3, 4);
    let geometry = observation.geometry(128);
    compare::<f32>(&observation, &geometry, FULL, 1e-4)?;
    compare::<f64>(&observation, &geometry, FULL, 1e-9)
}

#[test]
fn agrees_without_the_w_term() -> TestResult {
    let observation = observation(1.0e3, 4);
    let geometry = observation.geometry(1024);
    compare::<f32>(&observation, &geometry, WTerm::Neglect, 1e-4)?;
    compare::<f64>(&observation, &geometry, WTerm::Neglect, 1e-9)
}

#[test]
fn agrees_on_shifted_elongated_images() -> TestResult {
    let observation = observation(150.0, 4);
    let geometry = Image {
        size: [1200, 512],
        centre: [-0.1, 0.2],
        ..observation.geometry(1024)
    };
    compare::<f32>(&observation, &geometry, FULL, 1e-4)?;
    compare::<f64>(&observation, &geometry, FULL, 1e-9)
}

/// Also returns how long the function takes.
fn timed<R, E>(function: impl FnOnce() -> Result<R, E>) -> Result<(R, Duration), E> {
    let start = Instant::now();
    Ok((function()?, start.elapsed()))
}

/// Compares both transforms on [`DEVICE`] with direct sums over a few pixels, and prints how long they
/// take.
#[expect(clippy::print_stdout, reason = "the times are part of the result")]
fn compare_large<T: Narrow>(size: usize, epsilon: f64) -> TestResult {
    // The number of w-planes grows with the area of the image, and shrinks with the array.
    let observation = observation(4.0e3 * (size as f64 / 8192.0).powi(2), 16);
    let baselines = observation.baselines();
    let geometry = observation.geometry(size);
    let visibilities = random_phasors(baselines.visibilities(), 2);
    let mut rng = fastrand::Rng::with_seed(3);
    let pixels: BTreeSet<usize> = (0..500).map(|_| rng.usize(..geometry.pixels())).collect();
    let pixels = Vec::from_iter(pixels);
    let plan = wgridrs::plan(
        baselines.clone(),
        &geometry,
        Options {
            w_term: FULL,
            epsilon,
            device: DEVICE,
            ..Options::default()
        },
    )?;

    let narrow = |v: &Complex64| Complex::new(T::narrow(v.re), T::narrow(v.im));
    let input: Vec<Complex<T>> = visibilities.iter().map(narrow).collect();
    let (mut image, grid) = timed(|| wgridrs::grid(&plan, &input))?;
    let actual: Vec<T> = pixels.iter().map(|&pixel| image[pixel]).collect();
    let expected = direct::grid_pixels(&baselines, &geometry, FULL, &visibilities, &pixels);
    let grid_error = relative_l2(&actual, &expected);

    image.fill(T::ZERO);
    for &pixel in &pixels {
        image[pixel] = T::narrow(1.0);
    }
    let (predicted, degrid) = timed(|| wgridrs::degrid(&plan, &image))?;
    let sources: Vec<(usize, f64)> = pixels.iter().map(|&pixel| (pixel, 1.0)).collect();
    let expected = direct::degrid_pixels(&baselines, &geometry, FULL, &sources);
    let degrid_error = relative_l2(&predicted, &expected);

    println!(
        "{size}² at {epsilon:e}: grid {grid:.2?}, error {grid_error:.1e}; \
         degrid {degrid:.2?}, error {degrid_error:.1e}"
    );
    assert!(grid_error < epsilon && degrid_error < epsilon);
    Ok(())
}

#[test]
#[ignore = "needs a GPU with 80 GB of memory"]
fn handles_large_images() -> TestResult {
    // Kernels for GPUs need 64 bits to count the cells of the last grid.
    for size in [8192, 16_384, 35_000] {
        compare_large::<f32>(size, 1e-4)?;
    }
    if DOUBLE {
        compare_large::<f64>(16_384, 1e-9)?;
    }
    Ok(())
}
