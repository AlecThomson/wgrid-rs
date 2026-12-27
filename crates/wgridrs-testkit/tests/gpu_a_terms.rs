//! Checks gridding with A-terms on GPUs against direct sums.

#![cfg(feature = "gpu")]

use std::error::Error;

use num_complex::{Complex, Complex32, Complex64};
use wgridrs::{ATerms, Image, Options, WTerm, degrid, grid, raster, weight_image};
use wgridrs_testkit::{
    Array, DEVICE, Jones, Narrow, Observation, a_terms, random_phasors, relative_l2,
};

type TestResult = Result<(), Box<dyn Error>>;

const STATIONS: usize = 6;

/// Number of sets of responses, one for each integration.
const SETS: usize = 3;

const WIDE_FIELD: Image = Image {
    size: [48, 64],
    pixel_size: [7.5e-3, 5.0e-3],
    centre: [0.0; 2],
};

const W_TERM: WTerm = WTerm::Correct { divide_by_n: false };

const CHANNELS: usize = 50;

fn observation() -> Observation {
    let array = Array {
        stations: STATIONS,
        radius: 1.5e3,
        latitude: 0.9,
        seed: 6,
    };
    // Enough channels to reach the edges of the patches.
    let frequencies = (0..CHANNELS).map(|i| 4e5f64.mul_add(i as f64, 1.4e8));
    let mut observation = array.observe(0.6, SETS, frequencies.collect());
    // Some measurement sets have baselines in either order.
    for (uvw, row) in (observation.uvw.iter_mut().zip(&mut observation.stations)).step_by(3) {
        *uvw = uvw.map(|x| -x);
        row.stations.reverse();
    }
    observation
}

/// Does not depend on the direction, so that nothing suppresses the errors at the edge of the image.
fn flat(set: usize, station: usize, _: [f64; 2]) -> Jones {
    let phase = |i: usize| Complex64::cis((3 * station + 2 * set + i) as f64);
    Jones([[phase(0), phase(1) * 0.1], [phase(2) * 0.2, phase(3)]])
}

/// Differs between stations, sets, feeds and polarisations. A pair spreads visibilities by up to
/// [`SPREAD`] wavelengths.
fn smooth(set: usize, station: usize, [l, m]: [f64; 2]) -> Jones {
    let (set, station) = (set as f64, station as f64);
    let gain = |b: f64| {
        Complex64::from_polar(
            1.0 - (l * l + m * m),
            (3.0 * station + b) * l - (4.0 * set + b) * m + 5.0 * b * l * m,
        )
    };
    Jones([[gain(0.3), gain(0.1) * 0.2], [gain(0.6) * 0.1, gain(0.7)]])
}

const SPREAD: f64 = 4.0;

struct Case {
    image: Image,
    w_term: WTerm,
    response: fn(usize, usize, [f64; 2]) -> Jones,
    extent: f64,
    epsilon: f64,
    /// Skips every seventh visibility and most channels if set, so that the others have a smaller range
    /// of w.
    masked: bool,
}

const CASE: Case = Case {
    image: WIDE_FIELD,
    w_term: W_TERM,
    response: smooth,
    extent: SPREAD,
    epsilon: 1e-4,
    masked: false,
};

/// Evaluates the responses as a user would.
fn evaluate(case: &Case) -> Result<Vec<[[Complex32; 2]; 2]>, wgridrs::Error> {
    let raster = raster(&case.image, case.extent)?;
    let direction = |pixel: usize| {
        let index = [pixel / raster.size[1], pixel % raster.size[1]];
        std::array::from_fn(|i| {
            (index[i] as f64 - (raster.size[i] / 2) as f64)
                .mul_add(raster.pixel_size[i], raster.centre[i])
        })
    };
    let narrow = |z: Complex64| Complex::new(f32::narrow(z.re), f32::narrow(z.im));
    let mut responses = Vec::new();
    for set in 0..SETS {
        for station in 0..STATIONS {
            responses.extend(
                (0..raster.pixels())
                    .map(|pixel| (case.response)(set, station, direction(pixel)).0)
                    .map(|jones| jones.map(|row| row.map(narrow))),
            );
        }
    }
    Ok(responses)
}

fn a_terms_of(case: &Case, observation: &Observation) -> Result<ATerms<'static>, wgridrs::Error> {
    let rows = &observation.stations;
    Ok(ATerms {
        responses: evaluate(case)?.into(),
        set_of_row: rows.iter().map(|row| row.slot).collect(),
        stations_of_row: rows.iter().map(|row| row.stations).collect(),
        stations: STATIONS,
        extent: case.extent,
        ..ATerms::default()
    })
}

fn check<T: Narrow>(case: &Case) -> TestResult {
    let observation = observation();
    let baselines = observation.baselines();
    let count = baselines.visibilities();
    let mask: Vec<bool> = (0..count)
        .map(|i| !case.masked || (i % 7 != 0 && i % CHANNELS < 10))
        .collect();
    let options = Options {
        w_term: case.w_term,
        epsilon: case.epsilon,
        device: DEVICE,
        mask: case.masked.then(|| mask.as_slice().into()),
        a_terms: Some(a_terms_of(case, &observation)?),
        ..Options::default()
    };
    let plan = wgridrs::plan::<T>(baselines.clone(), &case.image, options)?;
    let reference = a_terms::ATerms {
        rows: &observation.stations,
        response: case.response,
    };

    let visibilities = random_phasors(2 * count, 7);
    let jones: Vec<Jones> = (visibilities.as_chunks::<2>().0.iter().zip(&mask))
        .map(|(&[x, y], &used)| {
            let used = Complex64::from(f64::from(u8::from(used)));
            Jones([[x * used, Complex64::ZERO], [Complex64::ZERO, y * used]])
        })
        .collect();
    let expected: Vec<f64> =
        a_terms::grid(&baselines, &case.image, case.w_term, &reference, &jones)
            .iter()
            .map(|b| b.0[0][0].re + b.0[1][1].re)
            .collect();
    let visibilities: Vec<Complex<T>> = visibilities
        .iter()
        .map(|z| Complex::new(T::narrow(z.re), T::narrow(z.im)))
        .collect();
    let error = relative_l2(&grid(&plan, &visibilities)?, &expected);
    assert!(error < case.epsilon, "gridding: {error:e}");

    let image: Vec<f64> = (random_phasors(case.image.pixels(), 9).iter())
        .map(|z| z.re)
        .collect();
    let coherencies: Vec<Jones> = (image.iter())
        .map(|&i| Jones::IDENTITY * Complex64::from(i))
        .collect();
    let expected: Vec<Complex64> = a_terms::degrid(
        &baselines,
        &case.image,
        case.w_term,
        &reference,
        &coherencies,
    )
    .iter()
    .zip(&mask)
    .flat_map(|(v, &used)| [v.0[0][0], v.0[1][1]].map(|v| if used { v } else { Complex64::ZERO }))
    .collect();
    let image: Vec<T> = image.into_iter().map(T::narrow).collect();
    let error = relative_l2(&degrid(&plan, &image)?, &expected);
    assert!(error < case.epsilon, "degridding: {error:e}");
    Ok(())
}

#[test]
fn responses_that_vary_match_the_direct_sums() -> TestResult {
    check::<f32>(&CASE)
}

#[test]
fn flat_responses_match_the_direct_sums() -> TestResult {
    check::<f32>(&Case {
        response: flat,
        extent: 0.0,
        ..CASE
    })
}

#[test]
fn masks_and_division_by_n_match_the_direct_sums() -> TestResult {
    check::<f32>(&Case {
        w_term: WTerm::Correct { divide_by_n: true },
        masked: true,
        ..CASE
    })
}

#[test]
fn no_w_term_matches_the_direct_sums() -> TestResult {
    check::<f32>(&Case {
        w_term: WTerm::Neglect,
        ..CASE
    })
}

#[test]
fn shifted_images_match_the_direct_sums() -> TestResult {
    check::<f32>(&Case {
        image: Image {
            size: [64, 40],
            pixel_size: [5.0e-5, 6.0e-3],
            centre: [0.1, -0.2],
        },
        ..CASE
    })
}

#[test]
#[cfg_attr(feature = "metal", ignore = "needs double precision")]
fn double_precision_matches_the_direct_sums() -> TestResult {
    check::<f64>(&Case {
        epsilon: 1e-5,
        ..CASE
    })
}

/// Predicting a source and gridding it again multiplies it by the sum of weights of its pixel.
#[test]
fn weight_image_is_what_unit_sources_return() -> TestResult {
    let observation = observation();
    let a_terms = a_terms_of(&CASE, &observation)?;
    let rows = observation.stations.len();
    let weights = weight_image::<f32>(&CASE.image, &a_terms, &vec![CHANNELS as f64; rows])?;
    let options = Options {
        device: DEVICE,
        a_terms: Some(a_terms),
        ..Options::default()
    };
    let plan = wgridrs::plan::<f32>(observation.baselines(), &CASE.image, options)?;
    for pixel in [0, 1000, 24 * 64 + 32, 47 * 64 + 63] {
        let mut model = vec![0.0; weights.len()];
        model[pixel] = 1.0;
        let returned = grid(&plan, &degrid(&plan, &model)?)?[pixel];
        let ratio = weights[pixel] / returned;
        assert!((ratio - 1.0).abs() < 1e-3, "{pixel}: {ratio}");
    }
    Ok(())
}

#[test]
fn responses_that_vary_too_fast_are_rejected() {
    let case = Case {
        response: |_, station, [l, _]| {
            Jones::IDENTITY * Complex64::cis(std::f64::consts::TAU * 40.0 * station as f64 * l)
        },
        ..CASE
    };
    assert_eq!(failure(&case), Some(wgridrs::Error::Extent(SPREAD)));
}

#[test]
fn accuracies_beyond_single_precision_are_rejected() {
    let reachable = |epsilon| match failure(&Case { epsilon, ..CASE }) {
        Some(wgridrs::Error::Accuracy { reachable, .. }) => reachable,
        other => panic!("{other:?}"),
    };
    for epsilon in [1e-6, 0.0, f64::NAN] {
        assert!((1e-5..1e-4).contains(&reachable(epsilon)));
    }
}

/// Why a plan in single precision fails, if it does.
fn failure(case: &Case) -> Option<wgridrs::Error> {
    check::<f32>(case)
        .err()?
        .downcast()
        .ok()
        .map(|error| *error)
}
