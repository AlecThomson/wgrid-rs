//! Checks the gridder against ducc on problems that are too large for direct sums.
//!
//! Both often choose the same kernel, and then agree much better than requested. These tests are
//! sensitive to mistakes in handling many visibilities, tiles and w-planes, but not to
//! errors of the kernels, which only the direct sums reveal.

use std::error::Error;

use ducc::Ducc;
use num_complex::{Complex, Complex64};
use wgridrs::{Baselines, ImageGeometry, Options, WTerm};
use wgridrs_testkit::{Array, Narrow, Observation, random_phasors, relative_l2};

type TestResult = Result<(), Box<dyn Error>>;

const FULL: WTerm = WTerm::Correct { divide_by_n: true };

/// Has 260 000 visibilities.
fn observation(radius: f64) -> Observation {
    let array = Array {
        stations: 64,
        radius,
        latitude: -0.5,
        seed: 1,
    };
    let frequencies = (0..32).map(|i| 1.0e9 + 1.0e7 * f64::from(i)).collect();
    array.observe(-0.7, 4, frequencies)
}

/// Compares both transforms.
fn compare<T: Narrow + ducc::Precision>(
    observation: &Observation,
    geometry: &ImageGeometry,
    w_term: WTerm,
    epsilon: f64,
) -> TestResult {
    let baselines = Baselines::uniform(&observation.uvw, &observation.frequencies)?;
    let narrow = |v: &Complex64| Complex::new(T::narrow(v.re), T::narrow(v.im));
    let visibilities: Vec<Complex<T>> = random_phasors(baselines.visibilities(), 2)
        .iter()
        .map(narrow)
        .collect();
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
            &wgridrs::grid(&plan, &visibilities),
            &ducc.grid(&baselines, geometry, w_term, &visibilities)?,
        ),
        relative_l2(
            &wgridrs::degrid(&plan, &image),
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
    let observation = observation(150.0);
    let geometry = observation.geometry(1024)?;
    compare::<f32>(&observation, &geometry, FULL, 1e-4)?;
    compare::<f64>(&observation, &geometry, FULL, 1e-9)
}

/// The whole coverage fits into a few tiles, each of which holds many blocks.
#[test]
fn agrees_on_crowded_tiles() -> TestResult {
    let observation = observation(1.0e3);
    let geometry = observation.geometry(128)?;
    compare::<f32>(&observation, &geometry, FULL, 1e-4)?;
    compare::<f64>(&observation, &geometry, FULL, 1e-9)
}

#[test]
fn agrees_without_the_w_term() -> TestResult {
    let observation = observation(1.0e3);
    let geometry = observation.geometry(1024)?;
    compare::<f32>(&observation, &geometry, WTerm::Neglect, 1e-4)?;
    compare::<f64>(&observation, &geometry, WTerm::Neglect, 1e-9)
}

#[test]
fn agrees_on_shifted_elongated_images() -> TestResult {
    let observation = observation(150.0);
    let pixel_size = observation.geometry(1024)?.pixel_size();
    let geometry = ImageGeometry::new([1200, 512], pixel_size)?.with_centre([-0.1, 0.2])?;
    compare::<f32>(&observation, &geometry, FULL, 1e-4)?;
    compare::<f64>(&observation, &geometry, FULL, 1e-9)
}
