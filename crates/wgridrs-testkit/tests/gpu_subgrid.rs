//! Checks the prototype of A-terms on GPUs against direct sums.

#![cfg(feature = "gpu")]

use std::error::Error;

use num_complex::{Complex, Complex64};
use wgridrs::gpu_subgrid::{ATerms, GpuSubgridPlan, respond};
use wgridrs::subgrid::RowATerms;
use wgridrs::{Image, Options, WTerm};
use wgridrs_testkit::{Array, DEVICE, Jones, Narrow, a_terms, random_phasors, relative_l2};

type TestResult = Result<(), Box<dyn Error>>;

const WIDE_FIELD: Image = Image {
    size: [48, 64],
    pixel_size: [7.5e-3, 5.0e-3],
    centre: [0.0; 2],
};

/// Responses that differ between stations, slots and feeds.
fn smooth(slot: usize, station: usize, [l, m]: [f64; 2]) -> [Complex64; 2] {
    let (slot, station) = (slot as f64, station as f64);
    [0.3, 0.7].map(|b| {
        Complex64::from_polar(
            1.0 - (l * l + m * m),
            (10.0 * station + b) * l - (15.0 * slot + b) * m + 20.0 * b * l * m,
        )
    })
}

fn check<T: Narrow>(
    geometry: &Image,
    w_term: WTerm,
    size: [usize; 2],
    height: f64,
    epsilon: f64,
) -> TestResult {
    let array = Array {
        stations: 6,
        radius: 1.5e3,
        latitude: 0.9,
        seed: 6,
    };
    let mut observation = array.observe(0.6, 3, vec![1.4e8, 1.5e8, 1.6e8]);
    // Some measurement sets have baselines in either order.
    for (uvw, row) in (observation.uvw.iter_mut().zip(&mut observation.stations)).step_by(3) {
        *uvw = uvw.map(|x| -x);
        row.stations.reverse();
    }
    let baselines = observation.baselines();
    let reference = a_terms::ATerms {
        rows: &observation.stations,
        response: |slot, station, direction| {
            let [x, y] = smooth(slot, station, direction);
            Jones([[x, Complex64::ZERO], [Complex64::ZERO, y]])
        },
    };
    let visibilities = [7, 8].map(|seed| random_phasors(baselines.visibilities(), seed));
    let jones: Vec<Jones> = (visibilities[0].iter().zip(&visibilities[1]))
        .map(|(&x, &y)| Jones([[x, Complex64::ZERO], [Complex64::ZERO, y]]))
        .collect();
    let gridded: Vec<f64> = a_terms::grid(&baselines, geometry, w_term, &reference, &jones)
        .iter()
        .map(|b| b.0[0][0].re + b.0[1][1].re)
        .collect();
    let image: Vec<f64> = (random_phasors(geometry.pixels(), 9).iter())
        .map(|z| z.re)
        .collect();
    let coherencies: Vec<Jones> = (image.iter())
        .map(|&i| Jones::IDENTITY * Complex64::from(i))
        .collect();
    let degridded = a_terms::degrid(&baselines, geometry, w_term, &reference, &coherencies);

    let plan = wgridrs::plan::<T>(
        observation.baselines(),
        geometry,
        Options {
            w_term,
            epsilon,
            oversampling: 1.5..=2.6,
            device: DEVICE,
            ..Options::default()
        },
    )?;
    let rows: Vec<RowATerms> = (observation.stations.iter())
        .map(|row| RowATerms {
            slot: row.slot,
            stations: row.stations,
        })
        .collect();
    let a_terms = ATerms {
        rows: &rows,
        stations: 6,
        responses: &respond(&plan, [3, 6], size[0], smooth),
    };
    let subgrids =
        GpuSubgridPlan::new(&plan, &a_terms, size, height, epsilon)?.ok_or("no visibilities")?;
    let narrowed = visibilities.each_ref().map(|feed| {
        let narrow = |v: &Complex64| Complex::new(T::narrow(v.re), T::narrow(v.im));
        feed.iter().map(narrow).collect::<Vec<_>>()
    });
    let actual = subgrids.grid(narrowed.each_ref().map(Vec::as_slice))?;
    let error = relative_l2(&actual, &gridded);
    assert!(error < epsilon, "gridding with height {height}: {error:e}");

    let image: Vec<T> = image.iter().map(|&x| T::narrow(x)).collect();
    let actual = subgrids.degrid(&image)?;
    let expected: [Vec<Complex64>; 2] =
        [0, 1].map(|i| degridded.iter().map(|v| v.0[i][i]).collect());
    let error = relative_l2(&actual.concat(), &expected.concat());
    assert!(
        error < epsilon,
        "degridding with height {height}: {error:e}"
    );
    Ok(())
}

#[test]
fn a_terms_match_the_direct_sums() -> TestResult {
    for divide_by_n in [false, true] {
        let w_term = WTerm::Correct { divide_by_n };
        for height in [1.0, 3.0] {
            check::<f32>(&WIDE_FIELD, w_term, [64, 28], height, 1e-4)?;
        }
    }
    Ok(())
}

#[test]
fn a_terms_match_the_direct_sums_without_the_w_term() -> TestResult {
    check::<f32>(&WIDE_FIELD, WTerm::Neglect, [48, 20], 1.0, 1e-4)
}

#[test]
fn shifted_images_match_the_direct_sums() -> TestResult {
    let geometry = Image {
        size: [64, 40],
        pixel_size: [5.0e-5, 6.0e-3],
        centre: [0.1, -0.2],
    };
    let w_term = WTerm::Correct { divide_by_n: false };
    check::<f32>(&geometry, w_term, [64, 28], 2.0, 1e-4)
}
