//! Checks the gridder and the prototype of w-towers against the w-towers of ska-sdp-func.
//!
//! The accuracy of ska-sdp-func follows from the size of its kernels and subgrids. With the
//! parameters used here, it is limited to a few 10⁻⁵.

use std::error::Error;

use num_complex::Complex64;
use ska_sdp_func::WTowers;
use wgridrs::subgrid::{ATerms, RowATerms, SubgridPlan};
use wgridrs::{Baselines, ImageGeometry, Options, WTerm};
use wgridrs_testkit::{Array, Jones, Observation, direct, random_phasors, relative_l2};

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
fn wide_fields(size: [usize; 2]) -> Result<[ImageGeometry; 2], wgridrs::Error> {
    let centred = ImageGeometry::new(size, size.map(|pixels| 0.3 / pixels as f64))?;
    Ok([centred, centred.with_centre([0.1, -0.15])?])
}

fn random_image(geometry: &ImageGeometry) -> Vec<f64> {
    let phasors = random_phasors(geometry.pixels(), 2);
    phasors.iter().map(|v| v.re).collect()
}

#[test]
fn reference_agrees_with_the_direct_sums() -> TestResult {
    let observation = observation(8, 3);
    let baselines = Baselines::uniform(&observation.uvw, &observation.frequencies)?;
    let visibilities = random_phasors(baselines.visibilities(), 1);
    for geometry in wide_fields([192, 256])? {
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
fn gridders_agree_with_the_reference() -> TestResult {
    const EPSILON: f64 = 1e-6;
    let observation = observation(24, 16);
    let baselines = Baselines::uniform(&observation.uvw, &observation.frequencies)?;
    let visibilities = random_phasors(baselines.visibilities(), 1);
    let rows: Vec<RowATerms> = (0..baselines.rows())
        .map(|_| RowATerms {
            slot: 0,
            stations: [0; 2],
        })
        .collect();
    let identity = ATerms {
        rows: &rows,
        response: |_, _, _| Jones::IDENTITY.0,
        support: 0,
    };
    for geometry in wide_fields([480, 400])? {
        let image = random_image(&geometry);
        let gridded = REFERENCE.grid(&baselines, &geometry, &visibilities)?;
        let degridded = REFERENCE.degrid(&baselines, &geometry, &image)?;
        let check = |name: &str, image: &[f64], visibilities: &[Complex64]| {
            let gridding = relative_l2(image, &gridded);
            let degridding = relative_l2(visibilities, &degridded);
            assert!(
                gridding.max(degridding) < TOLERANCE,
                "{name}: {gridding:e}, {degridding:e}"
            );
        };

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
        check(
            "gridder",
            &wgridrs::grid(&plan, &visibilities),
            &wgridrs::degrid(&plan, &image),
        );

        // This height results in several towers.
        let towers = SubgridPlan::new(&plan, &identity, 3, EPSILON)?.ok_or("no visibilities")?;
        assert!(towers.planes() > 1);
        let [towers_image, ..] = towers.grid([&visibilities; 4]);
        let [towers_visibilities, ..] = towers.degrid([&image; 4]);
        check("prototype", &towers_image, &towers_visibilities);
    }
    Ok(())
}
