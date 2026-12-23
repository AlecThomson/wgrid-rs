//! Checks the direct sums and ducc against each other.

use std::error::Error;

use ducc::{Ducc, Precision};
use num_complex::{Complex, Complex32, Complex64};
use wgridrs::{Baselines, ImageGeometry, WTerm};
use wgridrs_testkit::{Array, Observation, Sample, direct, random_phasors, relative_l2};

const W_TERMS: [WTerm; 3] = [
    WTerm::Neglect,
    WTerm::Correct { divide_by_n: false },
    WTerm::Correct { divide_by_n: true },
];

fn observation() -> Observation {
    let array = Array {
        stations: 7,
        radius: 1.5e3,
        latitude: -0.5,
        seed: 1,
    };
    array.observe(-0.7, 5, vec![1.0e9, 1.1e9, 1.15e9, 1.4e9])
}

/// A field of view of about 30 degrees, wide enough for the w-term to matter.
fn wide_field() -> Result<ImageGeometry, wgridrs::Error> {
    ImageGeometry::new([48, 64], [1.1e-2, 0.9e-2])
}

/// Grids and degrids with ducc and returns the larger error with respect to the direct sums.
fn worst_error<T>(
    epsilon: f64,
    baselines: &Baselines<'_>,
    geometry: &ImageGeometry,
    w_term: WTerm,
    narrow: impl Fn(f64) -> T,
) -> Result<f64, ducc::Error>
where
    T: Precision + Sample + Into<f64>,
{
    let ducc = Ducc {
        epsilon,
        threads: 1,
    };
    let visibilities = random_phasors(baselines.visibilities(), 2);
    let narrowed: Vec<Complex<T>> = visibilities
        .iter()
        .map(|v| Complex::new(narrow(v.re), narrow(v.im)))
        .collect();
    let gridded = ducc.grid(baselines, geometry, w_term, &narrowed)?;
    let gridding_error = relative_l2(
        &gridded,
        &direct::grid(baselines, geometry, w_term, &visibilities),
    );

    let image: Vec<f64> = random_phasors(geometry.pixels(), 3)
        .iter()
        .map(|v| v.re)
        .collect();
    let narrowed: Vec<T> = image.iter().map(|&x| narrow(x)).collect();
    let degridded = ducc.degrid(baselines, geometry, w_term, &narrowed)?;
    let degridding_error = relative_l2(
        &degridded,
        &direct::degrid(baselines, geometry, w_term, &image),
    );
    Ok(gridding_error.max(degridding_error))
}

#[test]
fn agrees_with_ducc_in_double_precision() -> Result<(), Box<dyn Error>> {
    let observation = observation();
    let baselines = Baselines::uniform(&observation.uvw, &observation.frequencies)?;
    let geometry = wide_field()?;
    for w_term in W_TERMS {
        for epsilon in [1e-4, 1e-8, 1e-12] {
            let error = worst_error::<f64>(epsilon, &baselines, &geometry, w_term, |x| x)?;
            assert!(error < epsilon, "{w_term:?}: {error:e} exceeds {epsilon:e}");
        }
    }
    Ok(())
}

#[test]
fn agrees_with_ducc_in_single_precision() -> Result<(), Box<dyn Error>> {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "rounding to single precision is intended"
    )]
    let narrow = |x| x as f32;
    let observation = observation();
    let baselines = Baselines::uniform(&observation.uvw, &observation.frequencies)?;
    let geometry = wide_field()?;
    for w_term in W_TERMS {
        for epsilon in [1e-2, 1e-4] {
            let error = worst_error::<f32>(epsilon, &baselines, &geometry, w_term, narrow)?;
            assert!(error < epsilon, "{w_term:?}: {error:e} exceeds {epsilon:e}");
        }
    }
    Ok(())
}

#[test]
fn agrees_with_ducc_for_shifted_images() -> Result<(), Box<dyn Error>> {
    let observation = observation();
    let baselines = Baselines::uniform(&observation.uvw, &observation.frequencies)?;
    let geometry = wide_field()?.with_centre([0.1, -0.25])?;
    for w_term in W_TERMS {
        let error = worst_error::<f64>(1e-10, &baselines, &geometry, w_term, |x| x)?;
        assert!(error < 1e-10, "{w_term:?}: {error:e}");
    }
    Ok(())
}

/// No pixel lies exactly on the horizon, where ducc divides by `n = 0` and returns infinity.
#[test]
fn agrees_with_ducc_beyond_the_horizon() -> Result<(), Box<dyn Error>> {
    let observation = observation();
    let baselines = Baselines::uniform(&observation.uvw, &observation.frequencies)?;
    let geometry = ImageGeometry::new([48, 64], [0.051, 0.043])?;
    let w_term = WTerm::Correct { divide_by_n: true };
    let error = worst_error::<f64>(1e-10, &baselines, &geometry, w_term, |x| x)?;
    assert!(error < 1e-10, "{error:e}");
    Ok(())
}

#[test]
fn agrees_with_ducc_for_ragged_channels() -> Result<(), Box<dyn Error>> {
    let observation = observation();
    let band_of_row: Vec<usize> = (0..observation.uvw.len()).map(|row| row % 3).collect();
    let frequencies = [1.2e9, 1.0e9, 1.1e9, 1.3e9, 1.05e9, 1.25e9];
    let baselines = Baselines::ragged(&observation.uvw, &band_of_row, &[1, 3, 2], &frequencies)?;
    let geometry = wide_field()?;
    let w_term = WTerm::Correct { divide_by_n: true };
    let error = worst_error::<f64>(1e-10, &baselines, &geometry, w_term, |x| x)?;
    assert!(error < 1e-10, "{error:e}");
    Ok(())
}

#[test]
fn ducc_reports_unreachable_accuracy() -> Result<(), Box<dyn Error>> {
    let observation = observation();
    let baselines = Baselines::uniform(&observation.uvw, &observation.frequencies)?;
    let visibilities: Vec<Complex32> = vec![Complex32::ONE; baselines.visibilities()];
    let ducc = Ducc {
        epsilon: 1e-12,
        threads: 1,
    };
    assert!(
        ducc.grid(&baselines, &wide_field()?, WTerm::Neglect, &visibilities)
            .is_err()
    );
    Ok(())
}

#[test]
fn direct_sums_are_adjoint() -> Result<(), Box<dyn Error>> {
    let observation = observation();
    let baselines = Baselines::uniform(&observation.uvw, &observation.frequencies)?;
    let geometry = wide_field()?;
    let visibilities = random_phasors(baselines.visibilities(), 4);
    let image: Vec<f64> = random_phasors(geometry.pixels(), 5)
        .iter()
        .map(|v| v.re)
        .collect();
    for w_term in W_TERMS {
        let in_image: f64 = direct::grid(&baselines, &geometry, w_term, &visibilities)
            .iter()
            .zip(&image)
            .map(|(a, b)| a * b)
            .sum();
        let in_visibilities: f64 = direct::degrid(&baselines, &geometry, w_term, &image)
            .iter()
            .zip(&visibilities)
            .map(|(a, b): (&Complex64, _)| (a.conj() * b).re)
            .sum();
        assert!((in_image / in_visibilities - 1.0).abs() < 1e-11);
    }
    Ok(())
}
