//! Checks the memory estimate against the allocations of the gridder.
//!
//! This is the only test in the file, because others would allocate at the same time.

use std::error::Error;
use std::ops::RangeInclusive;

use num_complex::{Complex, Complex32};
use peak_alloc::PeakAlloc;
use wgridrs::{ATerms, Baselines, Image, Options, Polarisation, SPEED_OF_LIGHT, WTerm, raster};
use wgridrs_testkit::{DEVICE, DOUBLE, Narrow};

#[global_allocator]
static ALLOCATOR: PeakAlloc = PeakAlloc;

const SPIRAL: f64 = 2.4;

/// Calls `f` and returns the most memory that it used beyond what was in use before.
fn peak<R>(f: impl FnOnce() -> R) -> (R, usize) {
    let before = ALLOCATOR.current_usage();
    ALLOCATOR.reset_peak_usage();
    let result = f();
    (result, ALLOCATOR.peak_usage() - before)
}

#[derive(Clone)]
struct Problem {
    rows: usize,
    channels: usize,
    size: usize,
    /// Longest baseline relative to the extent of the grid.
    reach: f64,
    /// Range of w relative to that of u and v.
    height: f64,
    w_term: WTerm,
    oversampling: RangeInclusive<f64>,
    /// Applies responses of two stations if set.
    polarisation: Option<Polarisation>,
    /// Extent of the responses in wavelengths, which sets the size of the raster.
    extent: f64,
}

/// Returns the ratio of the memory used to the estimate.
fn check<T: Narrow>(problem: &Problem, epsilon: f64) -> Result<f64, Box<dyn Error>> {
    let Problem {
        rows,
        channels,
        size,
        reach,
        height,
        w_term,
        oversampling,
        polarisation,
        extent,
    } = problem.clone();
    let pixel_size = 1e-5;
    let longest = reach * 0.5 / pixel_size * SPEED_OF_LIGHT / 1.2e9;
    let uvw: Vec<[f64; 3]> = (0..rows)
        .map(|row| {
            let angle = SPIRAL * row as f64;
            let length = longest * (row as f64 + 0.5) / rows as f64;
            [angle.cos(), angle.sin(), height * (3.0 * angle).cos()].map(|x| length * x)
        })
        .collect();
    let frequencies: Vec<f64> = (0..channels)
        .map(|channel| 1.0e9 + 2.0e8 * channel as f64 / channels as f64)
        .collect();
    let baselines = Baselines {
        uvw: (&uvw).into(),
        frequencies: (&frequencies).into(),
        ..Baselines::default()
    };
    let geometry = Image {
        size: [size, size + 32],
        pixel_size: [pixel_size; 2],
        ..Image::default()
    };
    let one = Complex::new(T::narrow(1.0), T::narrow(0.0));
    let correlations = polarisation.map_or(1, Polarisation::correlations);
    let images = polarisation.map_or(1, Polarisation::images);
    let mut visibilities = vec![one; correlations * rows * channels];
    let mut image = vec![T::narrow(0.0); images * geometry.pixels()];
    let unit = [
        [Complex32::ONE, Complex32::ZERO],
        [Complex32::ZERO, Complex32::ONE],
    ];
    let stations = 2;
    let responses = vec![unit; stations * raster(&geometry, extent)?.pixels()];
    let (set_of_row, stations_of_row) = (vec![0; rows], vec![[0, 1]; rows]);
    let options = Options {
        w_term,
        epsilon,
        oversampling,
        device: DEVICE,
        a_terms: polarisation.map(|polarisation| ATerms {
            responses: (&responses).into(),
            set_of_row: (&set_of_row).into(),
            stations_of_row: (&stations_of_row).into(),
            stations,
            extent,
            polarisation,
        }),
        ..Options::default()
    };

    let memory = wgridrs::memory(&geometry, &options)?;
    let (plan, planning) = peak(|| wgridrs::plan(baselines, &geometry, options));
    let plan = plan?;
    // The plan itself is included in what the transforms may use.
    let (result, transforms) = peak(|| {
        let plan = plan.clone();
        wgridrs::grid_into(&plan, &visibilities, &mut image)?;
        wgridrs::degrid_into(&plan, &image, &mut visibilities)
    });
    result?;
    let bound = memory.fixed + memory.per_visibility * rows * channels;
    Ok(planning.max(transforms) as f64 / bound as f64)
}

#[test]
fn estimate_is_an_upper_bound() -> Result<(), Box<dyn Error>> {
    let correct = WTerm::Correct { divide_by_n: false };
    let mut ratios = Vec::new();
    for (rows, channels) in [(1, 1), (300_000, 1), (30_000, 10), (3_000, 500)] {
        for (size, reach, height, w_term, highest) in [
            (256, 0.9, 0.5, correct, 2.6),
            (256, 0.9, 0.0, correct, 2.6),
            (256, 0.1, 0.5, correct, 2.6),
            (256, 0.9, 0.0, WTerm::Neglect, 2.6),
            (1024, 0.9, 0.5, correct, 2.6),
            (1024, 0.9, 0.0, WTerm::Neglect, 2.6),
            // Subgrids take more memory than the smallest grids for a kernel.
            (1024, 0.9, 0.5, correct, 1.6),
        ] {
            let problem = Problem {
                rows,
                channels,
                size,
                reach,
                height,
                w_term,
                oversampling: 1.1..=highest,
                polarisation: None,
                extent: 0.0,
            };
            ratios.push(check::<f32>(&problem, 1e-4)?);
            // On these smaller grids, the kernel for 1e-9 does not fit into the shared memory of every GPU.
            if DOUBLE && !(cfg!(feature = "gpu") && highest < 2.0) {
                ratios.push(check::<f64>(&problem, 1e-9)?);
            }
        }
    }
    let mut with_a_terms = Vec::new();
    for polarisation in [Polarisation::Intensity, Polarisation::Full] {
        for (rows, channels, size, extent) in [
            (1, 1, 256, 10.0),
            (30_000, 1, 256, 10.0),
            (500, 100, 1024, 10.0),
            // Rasters of 160² and 512² pixels, which take more memory than the visibilities. Subgrids of this
            // size do not fit into the shared memory of a GPU.
            (100, 1, 256, 1.4e4),
            (1, 1, 1024, 1.4e4),
            (100, 1, 1024, 1.4e4),
        ] {
            if cfg!(feature = "gpu") && extent > 10.0 {
                continue;
            }
            let problem = Problem {
                rows,
                channels,
                size,
                reach: 0.9,
                height: 0.5,
                w_term: correct,
                oversampling: 1.1..=2.6,
                polarisation: Some(polarisation),
                extent,
            };
            with_a_terms.push(check::<f32>(&problem, 1e-4)?);
            if DOUBLE {
                with_a_terms.push(check::<f64>(&problem, 1e-5)?);
            }
        }
    }
    assert!(
        with_a_terms.iter().all(|&ratio| ratio <= 1.0),
        "{with_a_terms:.2?}"
    );
    eprintln!("{with_a_terms:.2?}");
    assert!(ratios.iter().all(|&ratio| ratio <= 1.0), "{ratios:.2?}");
    // It should also not be far too high. For a GPU, it depends on how many copies are queued, and covers
    // both kernels and subgrids.
    let tight = if cfg!(feature = "gpu") { 0.25 } else { 0.5 };
    assert!(ratios.iter().any(|&ratio| ratio > tight), "{ratios:.2?}");
    eprintln!("{ratios:.2?}");
    Ok(())
}
