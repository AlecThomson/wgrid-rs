//! Checks the gridder against the w-towers of ska-sdp-func.
//!
//! The accuracy of ska-sdp-func follows from the size of its kernels and subgrids. With the
//! parameters used here, it is limited to a few 10⁻⁵.

use std::error::Error;

use ska_sdp_func::WTowers;
use wgridrs::{Image, Options, WTerm};
use wgridrs_testkit::{Array, Observation, direct, random_phasors, relative_l2};

type TestResult = Result<(), Box<dyn Error>>;

const W_TERM: WTerm = WTerm::Correct { divide_by_n: false };

const REFERENCE: WTowers = WTowers {
    subgrid_size: 128,
    support: 12,
    tower_height: 8,
    padding: 1.5,
};

const TOLERANCE: f64 = 1e-4;

fn observation(stations: usize, channels: u32) -> Observation {
    let array = Array {
        stations,
        radius: 400.0,
        latitude: 0.9,
        seed: 6,
    };
    let frequencies = (0..channels)
        .map(|i| 1.4e8 + 5.0e5 * f64::from(i))
        .collect();
    array.observe(0.6, 4, frequencies)
}

/// Fields of view of about 17 degrees, centred and shifted.
fn wide_fields(size: [usize; 2]) -> [Image; 2] {
    [[0.0, 0.0], [0.1, -0.15]].map(|centre| Image {
        size,
        pixel_size: size.map(|pixels| 0.3 / pixels as f64),
        centre,
    })
}

fn random_image(geometry: &Image) -> Vec<f64> {
    let phasors = random_phasors(geometry.pixels(), 2);
    phasors.iter().map(|v| v.re).collect()
}

#[test]
fn reference_agrees_with_the_direct_sums() -> TestResult {
    let observation = observation(8, 3);
    let baselines = observation.baselines();
    let visibilities = random_phasors(baselines.visibilities(), 1);
    for geometry in wide_fields([192, 256]) {
        let image = random_image(&geometry);
        let gridded = REFERENCE.grid(&baselines, &geometry, &visibilities)?;
        let expected = direct::grid(&baselines, &geometry, W_TERM, &visibilities);
        let gridding = relative_l2(&gridded, &expected);
        let degridded = REFERENCE.degrid(&baselines, &geometry, &image)?;
        let expected = direct::degrid(&baselines, &geometry, W_TERM, &image);
        let degridding = relative_l2(&degridded, &expected);
        assert!(
            gridding.max(degridding) < TOLERANCE,
            "{gridding:e}, {degridding:e}"
        );
    }
    Ok(())
}

#[test]
fn gridder_agrees_with_the_reference() -> TestResult {
    const EPSILON: f64 = 1e-6;
    let observation = observation(24, 16);
    let baselines = observation.baselines();
    let visibilities = random_phasors(baselines.visibilities(), 1);
    for geometry in wide_fields([480, 400]) {
        let image = random_image(&geometry);
        let gridded = REFERENCE.grid(&baselines, &geometry, &visibilities)?;
        let degridded = REFERENCE.degrid(&baselines, &geometry, &image)?;
        let plan = wgridrs::plan(
            baselines.clone(),
            &geometry,
            Options {
                w_term: W_TERM,
                epsilon: EPSILON,
                oversampling: 1.5..=2.6,
                ..Options::default()
            },
        )?;
        let gridding = relative_l2(&wgridrs::grid(&plan, &visibilities)?, &gridded);
        let degridding = relative_l2(&wgridrs::degrid(&plan, &image)?, &degridded);
        assert!(
            gridding.max(degridding) < TOLERANCE,
            "{gridding:e}, {degridding:e}"
        );
    }
    Ok(())
}
