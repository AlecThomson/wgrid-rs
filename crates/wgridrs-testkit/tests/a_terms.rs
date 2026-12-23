//! Checks the A-term reference against the scalar one and against its symmetries.

use std::error::Error;

use num_complex::Complex64;
use wgridrs::{Baselines, ImageGeometry, WTerm};
use wgridrs_testkit::a_terms::{self, ATerms, RowStations};
use wgridrs_testkit::{Array, Jones, Observation, direct, random_phasors, relative_l2};

const W_TERM: WTerm = WTerm::Correct { divide_by_n: true };

fn observation() -> Observation {
    let array = Array {
        stations: 5,
        radius: 1.0e3,
        latitude: 0.9,
        seed: 6,
    };
    array.observe(0.6, 3, vec![1.4e8, 1.5e8, 1.6e8])
}

fn geometry() -> Result<ImageGeometry, wgridrs::Error> {
    ImageGeometry::new([24, 32], [1.5e-2, 1.0e-2])
}

/// A smooth response without any symmetry between stations, slots or polarisations.
fn smooth_response(slot: usize, station: usize, [l, m]: [f64; 2]) -> Jones {
    let (slot, station) = (slot as f64, station as f64);
    let gain = |a: f64, b: f64| {
        Complex64::from_polar(
            1.0 - a * (l * l + m * m),
            (station + b) * l - (slot + a) * m,
        )
    };
    Jones([
        [gain(1.0, 0.3), gain(2.0, 0.1) * 0.2],
        [gain(1.5, 0.7) * 0.1, gain(0.5, 0.2)],
    ])
}

fn random_jones(count: usize, seed: u64) -> Vec<Jones> {
    random_phasors(4 * count, seed)
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&[a, b, c, d]| Jones([[a, b], [c, d]]))
        .collect()
}

fn elements(values: &[Jones]) -> Vec<Complex64> {
    values.iter().flat_map(|value| value.elements()).collect()
}

fn inner_product(a: &[Jones], b: &[Jones]) -> f64 {
    elements(a)
        .iter()
        .zip(elements(b))
        .map(|(a, b)| (a.conj() * b).re)
        .sum()
}

#[test]
fn identity_response_reduces_to_the_scalar_transform() -> Result<(), Box<dyn Error>> {
    let observation = observation();
    let baselines = Baselines::uniform(&observation.uvw, &observation.frequencies)?;
    let geometry = geometry()?;
    let identity = ATerms {
        rows: &observation.stations,
        response: |_, _, _| Jones::IDENTITY,
    };

    let visibilities = random_jones(baselines.visibilities(), 7);
    let gridded = a_terms::grid(&baselines, &geometry, W_TERM, &identity, &visibilities);
    let image: Vec<Jones> = random_jones(geometry.pixels(), 8)
        .into_iter()
        .map(Jones::hermitian_part)
        .collect();
    let degridded = a_terms::degrid(&baselines, &geometry, W_TERM, &identity, &image);

    for feed in 0..2 {
        let scalar: Vec<Complex64> = visibilities.iter().map(|v| v.0[feed][feed]).collect();
        let actual: Vec<Complex64> = gridded.iter().map(|b| b.0[feed][feed]).collect();
        let expected = direct::grid(&baselines, &geometry, W_TERM, &scalar);
        assert!(relative_l2(&actual, &expected) < 1e-13);

        let scalar: Vec<f64> = image.iter().map(|b| b.0[feed][feed].re).collect();
        let actual: Vec<Complex64> = degridded.iter().map(|v| v.0[feed][feed]).collect();
        let expected = direct::degrid(&baselines, &geometry, W_TERM, &scalar);
        assert!(relative_l2(&actual, &expected) < 1e-13);
    }
    Ok(())
}

#[test]
fn transforms_are_adjoint() -> Result<(), Box<dyn Error>> {
    let observation = observation();
    let baselines = Baselines::uniform(&observation.uvw, &observation.frequencies)?;
    let geometry = geometry()?;
    let a_terms = ATerms {
        rows: &observation.stations,
        response: smooth_response,
    };
    let visibilities = random_jones(baselines.visibilities(), 9);
    let image: Vec<Jones> = random_jones(geometry.pixels(), 10)
        .into_iter()
        .map(Jones::hermitian_part)
        .collect();

    let gridded = a_terms::grid(&baselines, &geometry, W_TERM, &a_terms, &visibilities);
    let degridded = a_terms::degrid(&baselines, &geometry, W_TERM, &a_terms, &image);
    let ratio = inner_product(&gridded, &image) / inner_product(&visibilities, &degridded);
    assert!((ratio - 1.0).abs() < 1e-11);
    Ok(())
}

/// Gridders move visibilities to `w ≥ 0`. With A-terms that takes more than a conjugation.
#[test]
fn reversing_a_baseline_swaps_stations_and_transposes() -> Result<(), Box<dyn Error>> {
    let observation = observation();
    let geometry = geometry()?;
    let reversed_uvw: Vec<[f64; 3]> = observation.uvw.iter().map(|uvw| uvw.map(|x| -x)).collect();
    let reversed_stations: Vec<RowStations> = observation
        .stations
        .iter()
        .map(
            |&RowStations {
                 stations: [p, q],
                 slot,
             }| RowStations {
                stations: [q, p],
                slot,
            },
        )
        .collect();

    let baselines = Baselines::uniform(&observation.uvw, &observation.frequencies)?;
    let visibilities = random_jones(baselines.visibilities(), 11);
    let a_terms = ATerms {
        rows: &observation.stations,
        response: smooth_response,
    };
    let expected = a_terms::grid(&baselines, &geometry, W_TERM, &a_terms, &visibilities);

    let baselines = Baselines::uniform(&reversed_uvw, &observation.frequencies)?;
    let transposed: Vec<Jones> = visibilities.iter().map(|v| v.adjoint()).collect();
    let a_terms = ATerms {
        rows: &reversed_stations,
        response: smooth_response,
    };
    let actual = a_terms::grid(&baselines, &geometry, W_TERM, &a_terms, &transposed);
    assert!(relative_l2(&elements(&actual), &elements(&expected)) < 1e-13);
    Ok(())
}
