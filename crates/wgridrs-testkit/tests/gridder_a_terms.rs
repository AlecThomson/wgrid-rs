//! Checks gridding with A-terms against direct sums.

use std::error::Error;

use num_complex::{Complex, Complex32, Complex64};
use wgridrs::{
    ATerms, Baselines, Image, Options, Polarisation, SPEED_OF_LIGHT, WTerm, degrid, grid, raster,
    weight_image,
};
use wgridrs_testkit::{
    Array, DEVICE, Jones, Narrow, Observation, a_terms, direct, random_phasors, relative_l2,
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
    polarisation: Polarisation,
    epsilon: f64,
    /// Gives the correlations different weights if set, and skips some of them, both, and most channels,
    /// so that the others have a smaller range of w.
    weighted: bool,
}

const CASE: Case = Case {
    image: WIDE_FIELD,
    w_term: W_TERM,
    response: smooth,
    extent: SPREAD,
    polarisation: Polarisation::Intensity,
    epsilon: 1e-4,
    weighted: false,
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
        polarisation: case.polarisation,
    })
}

/// The four correlations, of which others are zero.
fn coherency(correlations: &[Complex64]) -> Jones {
    match *correlations {
        [xx, yy] => Jones([[xx, Complex64::ZERO], [Complex64::ZERO, yy]]),
        [xx, xy, yx, yy] => Jones([[xx, xy], [yx, yy]]),
        _ => panic!("{} correlations", correlations.len()),
    }
}

/// Stokes I, Q, U and V of a Hermitian matrix.
fn stokes(coherency: &Jones) -> [f64; 4] {
    let [[xx, xy], [_, yy]] = coherency.0;
    [
        f64::midpoint(xx.re, yy.re),
        f64::midpoint(xx.re, -yy.re),
        xy.re,
        xy.im,
    ]
}

/// The reverse of [`stokes`].
fn sky([i, q, u, v]: [f64; 4]) -> Jones {
    let xy = Complex64::new(u, v);
    Jones([[(i + q).into(), xy], [xy.conj(), (i - q).into()]])
}

fn check<T: Narrow>(case: &Case) -> TestResult {
    let observation = observation();
    let baselines = observation.baselines();
    let correlations = case.polarisation.correlations();
    let images = case.polarisation.images();
    let count = correlations * baselines.visibilities();
    let mask: Vec<bool> = (0..count)
        .map(|i| (i, i / correlations))
        .map(|(i, index)| i % 7 != 0 && index % 5 != 0 && index % CHANNELS < 10)
        .collect();
    let weights: Vec<T> = (0..count).map(|i| T::narrow((i % 4) as f64)).collect();
    // The weight of each visibility, or zero if it is not used.
    let factors: Vec<f64> = (weights.iter().zip(&mask))
        .map(|(&weight, &used)| match (case.weighted, used) {
            (false, _) => 1.0,
            (true, true) => weight.into(),
            (true, false) => 0.0,
        })
        .collect();
    let options = Options {
        w_term: case.w_term,
        epsilon: case.epsilon,
        device: DEVICE,
        mask: case.weighted.then(|| mask.as_slice().into()),
        weights: case.weighted.then(|| weights.as_slice().into()),
        a_terms: Some(a_terms_of(case, &observation)?),
        ..Options::default()
    };
    let plan = wgridrs::plan::<T>(baselines.clone(), &case.image, options)?;
    let reference = a_terms::ATerms {
        rows: &observation.stations,
        response: case.response,
    };

    let visibilities = random_phasors(count, 7);
    let weighted: Vec<Complex64> = (visibilities.iter().zip(&factors))
        .map(|(v, f)| v * f)
        .collect();
    let jones: Vec<Jones> = weighted.chunks(correlations).map(coherency).collect();
    let expected = a_terms::grid(&baselines, &case.image, case.w_term, &reference, &jones);
    let expected: Vec<f64> = (0..images)
        .flat_map(|image| expected.iter().map(move |pixel| stokes(pixel)[image]))
        .collect();
    // Those that are not used can have any value.
    let visibilities: Vec<Complex<T>> = (visibilities.iter().zip(&factors))
        .map(|(z, &factor)| {
            if factor == 0.0 {
                Complex64::from(f64::NAN)
            } else {
                *z
            }
        })
        .map(|z| Complex::new(T::narrow(z.re), T::narrow(z.im)))
        .collect();
    let error = relative_l2(&grid(&plan, &visibilities)?, &expected);
    assert!(error < case.epsilon, "gridding: {error:e}");

    let pixels = case.image.pixels();
    let image: Vec<f64> = (random_phasors(images * pixels, 9).iter())
        .map(|z| z.re)
        .collect();
    let coherencies: Vec<Jones> = (0..pixels)
        .map(|pixel| {
            let value = |i| image.get(i * pixels + pixel).copied().unwrap_or_default();
            sky(std::array::from_fn(value))
        })
        .collect();
    let expected: Vec<Complex64> = a_terms::degrid(
        &baselines,
        &case.image,
        case.w_term,
        &reference,
        &coherencies,
    )
    .iter()
    .flat_map(|v| {
        let [[xx, xy], [yx, yy]] = v.0;
        match case.polarisation {
            Polarisation::Intensity => vec![xx, yy],
            _ => vec![xx, xy, yx, yy],
        }
    })
    .zip(&factors)
    .map(|(v, factor)| v * factor)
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
fn weights_masks_and_division_by_n_match_the_direct_sums() -> TestResult {
    check::<f32>(&Case {
        w_term: WTerm::Correct { divide_by_n: true },
        weighted: true,
        ..CASE
    })
}

#[test]
fn all_correlations_match_the_direct_sums() -> TestResult {
    let case = Case {
        polarisation: Polarisation::Full,
        ..CASE
    };
    check::<f32>(&case)?;
    check::<f32>(&Case {
        weighted: true,
        ..case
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
    })?;
    check::<f64>(&Case {
        polarisation: Polarisation::Full,
        epsilon: 1e-5,
        ..CASE
    })
}

/// Responses have single precision. If they vary, this limits the accuracy to about 10⁻⁵, so that others test
/// the arithmetic better.
#[test]
#[cfg_attr(feature = "metal", ignore = "needs double precision")]
fn the_finest_accuracy_matches_the_direct_sums() -> TestResult {
    for polarisation in [Polarisation::Intensity, Polarisation::Full] {
        check::<f64>(&Case {
            response: flat,
            extent: 0.0,
            polarisation,
            epsilon: 1e-7,
            ..CASE
        })?;
    }
    Ok(())
}

/// Most subgrids cover the same cells. If rounding errors added up, the error would be 2·10⁻⁴.
#[test]
fn many_subgrids_keep_single_precision() -> TestResult {
    const ROWS: usize = 3000;
    /// Longest baseline, in wavelengths.
    const LENGTH: f64 = 150.0;
    let image = Image {
        size: [64; 2],
        pixel_size: [8e-4; 2],
        ..Image::default()
    };
    let extent = 100.0;
    let uvw: Vec<[f64; 3]> = (random_phasors(2 * ROWS, 3).as_chunks::<2>().0.iter())
        .map(|[u, v]| [LENGTH * u.re, LENGTH * v.re, 0.0])
        .collect();
    let baselines = Baselines {
        uvw: uvw.into(),
        frequencies: vec![SPEED_OF_LIGHT].into(),
        ..Baselines::default()
    };
    let unit = [
        [Complex32::ONE, Complex32::ZERO],
        [Complex32::ZERO, Complex32::ONE],
    ];
    let a_terms = ATerms {
        responses: vec![unit; ROWS * raster(&image, extent)?.pixels()].into(),
        set_of_row: vec![0; ROWS].into(),
        // Each row gets a subgrid of its own.
        stations_of_row: (0..ROWS).map(|row| [row, 0]).collect(),
        stations: ROWS,
        extent,
        ..ATerms::default()
    };
    let expected = direct::grid(&baselines, &image, W_TERM, &vec![Complex64::ONE; ROWS]);
    let plan = wgridrs::plan::<f32>(
        baselines,
        &image,
        Options {
            w_term: W_TERM,
            epsilon: 1e-4,
            device: DEVICE,
            a_terms: Some(a_terms),
            ..Options::default()
        },
    )?;
    let image = grid(&plan, &vec![Complex32::ONE; 2 * ROWS])?;
    let error = relative_l2(&image, &expected);
    assert!(error < 1e-4, "{error:e}");
    Ok(())
}

/// Predicting a source and gridding it again multiplies it by the weights of its pixel, with the squares of
/// the plan's weights.
#[test]
fn weight_image_is_what_unit_sources_return() -> TestResult {
    let observation = observation();
    let a_terms = a_terms_of(&CASE, &observation)?;
    let rows = observation.stations.len();
    let of_row = [1.0, 4.0].map(|square| CHANNELS as f64 * square);
    let weights = weight_image::<f32>(&CASE.image, &a_terms, &of_row.repeat(rows))?;
    let options = Options {
        device: DEVICE,
        a_terms: Some(a_terms),
        weights: Some([1.0, 2.0].repeat(rows * CHANNELS).into()),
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

/// The same for each pair of Stokes parameters, with other weights for each correlation.
#[test]
fn weight_images_are_what_polarised_sources_return() -> TestResult {
    let observation = observation();
    let case = Case {
        polarisation: Polarisation::Full,
        ..CASE
    };
    let a_terms = a_terms_of(&case, &observation)?;
    let rows = observation.stations.len();
    let pixels = case.image.pixels();
    let of_row = [1.0, 4.0, 9.0, 0.0].map(|square| CHANNELS as f64 * square);
    let weights = weight_image::<f32>(&case.image, &a_terms, &of_row.repeat(rows))?;
    let options = Options {
        device: DEVICE,
        a_terms: Some(a_terms),
        weights: Some([1.0, 2.0, 3.0, 0.0].repeat(rows * CHANNELS).into()),
        ..Options::default()
    };
    let plan = wgridrs::plan::<f32>(observation.baselines(), &case.image, options)?;
    let pixel = 7 * 64 + 50;
    let elements: Vec<f32> = weights[pixel..].iter().step_by(pixels).copied().collect();
    let mut element = 0;
    for a in 0..4 {
        let mut model = vec![0.0; plan.pixels()];
        model[a * pixels + pixel] = 1.0;
        let returned = grid(&plan, &degrid(&plan, &model)?)?;
        for b in a..4 {
            let difference = elements[element] - returned[b * pixels + pixel];
            assert!(
                difference.abs() < 1e-3 * elements[0],
                "{a}, {b}: {elements:?}"
            );
            element += 1;
        }
    }
    assert_eq!(element, elements.len());
    Ok(())
}

/// A station lacks the response of feed Y, and nothing else uses that feed.
#[test]
fn missing_responses_are_only_needed_for_visibilities_that_are_used() -> TestResult {
    const STATION: usize = 2;
    let observation = observation();
    let rows = observation.stations.len();
    for polarisation in [Polarisation::Intensity, Polarisation::Full] {
        let case = Case {
            polarisation,
            ..CASE
        };
        let correlations = polarisation.correlations();
        let uses_missing = |row: usize, correlation: usize| {
            let feeds = match polarisation {
                Polarisation::Intensity => [correlation; 2],
                _ => [correlation / 2, correlation % 2],
            };
            let stations = observation.stations[row].stations;
            (0..2).any(|i| stations[i] == STATION && feeds[i] == 1)
        };
        let complete = a_terms_of(&case, &observation)?;
        let mut incomplete = complete.clone();
        let area = complete.responses.len() / (SETS * STATIONS);
        for (i, response) in incomplete.responses.to_mut().iter_mut().enumerate() {
            // One set lacks only half of the directions.
            if i / area % STATIONS == STATION && (i >= area * STATIONS || i % area < area / 2) {
                response[1] = [Complex::new(f32::NAN, 0.0); 2];
            }
        }
        let mask: Vec<bool> = (0..rows * CHANNELS * correlations)
            .map(|i| !uses_missing(i / (CHANNELS * correlations), i % correlations))
            .collect();
        let weights: Vec<f64> = (0..rows * correlations)
            .map(|i| f64::from(mask[i / correlations * CHANNELS * correlations + i % correlations]))
            .collect();
        let plan = |a_terms: &ATerms<'static>, mask: Option<&Vec<bool>>| {
            let options = Options {
                device: DEVICE,
                a_terms: Some(a_terms.clone()),
                mask: mask.map(|mask| mask.clone().into()),
                ..Options::default()
            };
            wgridrs::plan::<f32>(observation.baselines(), &case.image, options)
        };
        let visibilities = vec![Complex32::ONE; mask.len()];
        let model = vec![1.0; polarisation.images() * case.image.pixels()];
        let results = |a_terms| -> Result<_, wgridrs::Error> {
            let plan = plan(a_terms, Some(&mask))?;
            Ok((
                grid(&plan, &visibilities)?,
                degrid(&plan, &model)?,
                weight_image::<f32>(&case.image, a_terms, &weights)?,
            ))
        };
        let (expected, actual) = (results(&complete)?, results(&incomplete)?);
        let widen = |values: &[f32]| values.iter().map(|&x| f64::from(x)).collect::<Vec<_>>();
        assert!(relative_l2(&actual.0, &widen(&expected.0)) < case.epsilon);
        let exact: Vec<Complex64> = (expected.1.iter())
            .map(|z| Complex64::new(z.re.into(), z.im.into()))
            .collect();
        assert!(relative_l2(&actual.1, &exact) < case.epsilon);
        assert!(relative_l2(&actual.2, &widen(&expected.2)) < 1e-6);

        let row = (observation.stations.iter()).position(|row| row.stations.contains(&STATION));
        let error = row.map(|row| wgridrs::Error::MissingResponse { row });
        assert_eq!(plan(&incomplete, None).err(), error);
        let all = vec![1.0; weights.len()];
        assert_eq!(
            weight_image::<f32>(&case.image, &incomplete, &all).err(),
            error
        );
    }
    Ok(())
}

/// Few of many stations have a response, and only their visibilities are used. The accuracy has to follow from these.
#[test]
fn most_stations_can_lack_a_response() -> TestResult {
    const STATIONS: usize = 40;
    const FIRST: usize = 32;
    let array = Array {
        stations: STATIONS,
        radius: 2e4,
        latitude: 0.9,
        seed: 6,
    };
    let observation = array.observe(0.6, 1, vec![1.4e8]);
    let area = raster(&WIDE_FIELD, SPREAD)?.pixels();
    let rows = &observation.stations;
    let missing = [[Complex::new(f32::NAN, 0.0); 2]; 2];
    let unit = [
        [Complex32::ONE, Complex32::ZERO],
        [Complex32::ZERO, Complex32::ONE],
    ];
    let used: Vec<bool> = (rows.iter())
        .map(|row| row.stations.iter().all(|&station| station >= FIRST))
        .collect();
    let options = Options {
        w_term: W_TERM,
        device: DEVICE,
        mask: Some(used.iter().flat_map(|&used| [used; 2]).collect()),
        a_terms: Some(ATerms {
            responses: (0..STATIONS * area)
                .map(|i| if i / area < FIRST { missing } else { unit })
                .collect(),
            set_of_row: vec![0; rows.len()].into(),
            stations_of_row: rows.iter().map(|row| row.stations).collect(),
            stations: STATIONS,
            extent: SPREAD,
            ..ATerms::default()
        }),
        ..Options::default()
    };
    let baselines = observation.baselines();
    let visibilities: Vec<Complex64> = (used.iter())
        .map(|&used| Complex64::from(f64::from(used)))
        .collect();
    let expected = direct::grid(&baselines, &WIDE_FIELD, W_TERM, &visibilities);
    let plan = wgridrs::plan::<f32>(baselines, &WIDE_FIELD, options)?;
    let image = grid(&plan, &vec![Complex32::ONE; 2 * rows.len()])?;
    let error = relative_l2(&image, &expected);
    assert!(error < 1e-4, "{error:e}");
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
