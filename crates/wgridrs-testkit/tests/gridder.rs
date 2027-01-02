//! Checks the gridder against the direct sums.

use std::error::Error;
use std::ops::RangeInclusive;
use std::sync::atomic::{AtomicU8, Ordering};

use num_complex::{Complex, Complex64};
use wgridrs::{Bands, Baselines, Image, Options, Plan, Real, Run, SPEED_OF_LIGHT, WTerm};
use wgridrs_testkit::{
    Array, DEVICE, DOUBLE, Narrow, Observation, direct, random_phasors, relative_l2,
};

type TestResult = Result<(), Box<dyn Error>>;

const W_TERMS: [WTerm; 3] = [
    WTerm::Neglect,
    WTerm::Correct { divide_by_n: false },
    WTerm::Correct { divide_by_n: true },
];

fn options<T: Real>() -> Options<'static, T> {
    Options {
        device: DEVICE,
        ..Options::default()
    }
}

const FULL: WTerm = WTerm::Correct { divide_by_n: true };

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
const WIDE_FIELD: Image = Image {
    size: [48, 64],
    pixel_size: [1.1e-2, 0.9e-2],
    centre: [0.0; 2],
};

fn random_image(geometry: &Image) -> Vec<f64> {
    random_phasors(geometry.pixels(), 3)
        .iter()
        .map(|v| v.re)
        .collect()
}

/// Whether a plan collects the visibilities in subgrids. Its interface does not tell.
fn uses_subgrids<T: Narrow>(plan: &Plan<'_, T>) -> bool {
    format!("{plan:?}").contains("Subgrids")
}

/// Inputs and exact results of both transforms.
struct Reference<'a> {
    baselines: &'a Baselines<'a>,
    geometry: &'a Image,
    w_term: WTerm,
    visibilities: Vec<Complex64>,
    image: Vec<f64>,
    gridded: Vec<f64>,
    degridded: Vec<Complex64>,
}

impl<'a> Reference<'a> {
    fn new(baselines: &'a Baselines<'a>, geometry: &'a Image, w_term: WTerm) -> Self {
        let visibilities = random_phasors(baselines.visibilities(), 2);
        let image = random_image(geometry);
        Self {
            baselines,
            geometry,
            w_term,
            gridded: direct::grid(baselines, geometry, w_term, &visibilities),
            degridded: direct::degrid(baselines, geometry, w_term, &image),
            visibilities,
            image,
        }
    }

    fn check<T: Narrow>(&self, epsilon: f64) -> TestResult {
        let plan = self.plan(epsilon, 1.1..=2.6)?;
        self.check_plan::<T>(epsilon, &plan)?;
        if uses_subgrids(&plan) {
            // This range rules them out.
            self.check_plan::<T>(epsilon, &self.plan(epsilon, 1.3..=2.6)?)?;
        }
        Ok(())
    }

    fn plan<T: Narrow>(
        &self,
        epsilon: f64,
        oversampling: RangeInclusive<f64>,
    ) -> Result<Plan<'a, T>, wgridrs::Error> {
        wgridrs::plan(
            self.baselines.clone(),
            self.geometry,
            Options {
                w_term: self.w_term,
                epsilon,
                oversampling,
                ..options()
            },
        )
    }

    fn check_plan<T: Narrow>(&self, epsilon: f64, plan: &Plan<'_, T>) -> TestResult {
        let visibilities: Vec<Complex<T>> = self
            .visibilities
            .iter()
            .map(|v| Complex::new(T::narrow(v.re), T::narrow(v.im)))
            .collect();
        let image: Vec<T> = self.image.iter().map(|&x| T::narrow(x)).collect();
        let errors = [
            relative_l2(&wgridrs::grid(plan, &visibilities)?, &self.gridded),
            relative_l2(&wgridrs::degrid(plan, &image)?, &self.degridded),
        ];
        assert!(
            errors.iter().all(|&error| error < epsilon),
            "{:?}: {errors:?} exceed {epsilon:e}",
            self.w_term
        );
        Ok(())
    }
}

/// Checks all treatments of the w-term in both precisions.
fn check(
    baselines: &Baselines<'_>,
    geometry: &Image,
    double: &[f64],
    single: &[f64],
) -> TestResult {
    for w_term in W_TERMS {
        let reference = Reference::new(baselines, geometry, w_term);
        double
            .iter()
            .filter(|_| DOUBLE)
            .try_for_each(|&epsilon| reference.check::<f64>(epsilon))?;
        single
            .iter()
            .try_for_each(|&epsilon| reference.check::<f32>(epsilon))?;
    }
    Ok(())
}

#[test]
fn reaches_every_accuracy() -> TestResult {
    let observation = observation();
    let baselines = observation.baselines();
    let mut double = vec![1e-2, 1e-4, 1e-6, 1e-8, 1e-10];
    if !cfg!(feature = "vulkan") {
        // This needs more shared memory than Vulkan has without a GPU.
        double.push(1e-12);
    }
    let single = [1e-2, 1e-3, 1e-4, 1e-5, 3e-6];
    check(&baselines, &WIDE_FIELD, &double, &single)
}

/// Rounding must not build up from one plane to the next.
#[test]
fn handles_thousands_of_planes() -> TestResult {
    let uvw: Vec<[f64; 3]> = (0..60)
        .map(|row| {
            let angle = 2.4 * f64::from(row);
            [4.0 * angle.cos(), 3.0 * angle.sin(), 60.0 * f64::from(row)]
        })
        .collect();
    let baselines = Baselines {
        uvw: uvw.into(),
        frequencies: vec![1.0e9].into(),
        ..Baselines::default()
    };
    let geometry = Image {
        size: [16, 18],
        pixel_size: [5e-2, 4e-2],
        ..Image::default()
    };
    check(&baselines, &geometry, &[1e-9], &[1e-4])
}

/// Subgrids are faster for a few visibilities with a large range of w.
#[test]
fn uses_subgrids_for_many_planes() -> TestResult {
    let array = Array {
        stations: 7,
        radius: 3.0e4,
        latitude: -0.5,
        seed: 1,
    };
    let observation = array.observe(-0.7, 5, vec![1.4e9, 1.15e9, 1.1e9, 1.0e9]);
    let baselines = observation.baselines();
    let shifted = Image {
        centre: [0.2, -0.3],
        ..WIDE_FIELD
    };
    for geometry in [&WIDE_FIELD, &shifted] {
        for divide_by_n in [false, true] {
            let reference = Reference::new(&baselines, geometry, WTerm::Correct { divide_by_n });
            let plan = reference.plan::<f32>(1e-4, 1.1..=2.6)?;
            assert!(uses_subgrids(&plan), "the method");
        }
        check(&baselines, geometry, &[1e-3, 1e-6], &[1e-2, 1e-4])?;
    }
    Ok(())
}

/// Subgrids barely reach these accuracies in single precision, because their taper has to be weak.
#[test]
fn keeps_the_accuracy_with_a_weak_taper() -> TestResult {
    let array = Array {
        stations: 5,
        radius: 1.5e3,
        latitude: -0.5,
        seed: 1,
    };
    let observation = array.observe(-0.7, 1, vec![1.0e9]);
    for size in [100, 160, 222, 298] {
        let geometry = observation.geometry(size);
        check(
            &observation.baselines(),
            &geometry,
            &[],
            &[1e-4, 7e-5, 5e-5, 3e-5],
        )?;
    }
    Ok(())
}

#[test]
fn handles_shifted_images() -> TestResult {
    let observation = observation();
    let baselines = observation.baselines();
    for centre in [[0.1, -0.25], [-0.6, 0.55]] {
        let geometry = Image {
            centre,
            ..WIDE_FIELD
        };
        check(&baselines, &geometry, &[1e-10], &[1e-4])?;
    }
    Ok(())
}

#[test]
fn handles_pixels_on_and_beyond_the_horizon() -> TestResult {
    let observation = observation();
    let baselines = observation.baselines();
    let geometry = Image {
        size: [48, 64],
        pixel_size: [0.05, 0.05],
        ..Image::default()
    };
    check(&baselines, &geometry, &[1e-10], &[])
}

#[test]
fn handles_flips() -> TestResult {
    let observation = observation();
    let geometry = Image {
        centre: [0.1, -0.25],
        ..WIDE_FIELD
    };
    for flip in [
        [true, false, false],
        [false, true, false],
        [false, false, true],
    ] {
        let baselines = Baselines {
            flip,
            ..observation.baselines()
        };
        check(&baselines, &geometry, &[1e-10], &[])?;
    }
    Ok(())
}

#[test]
fn handles_ragged_channels() -> TestResult {
    let observation = observation();
    let band_of_row: Vec<usize> = (0..observation.uvw.len()).map(|row| row % 3).collect();
    let frequencies = [1.2e9, 1.0e9, 1.1e9, 1.3e9, 1.05e9, 1.25e9];
    let baselines = Baselines {
        frequencies: (&frequencies).into(),
        bands: Some(Bands {
            of_row: band_of_row.into(),
            sizes: vec![1, 3, 2].into(),
        }),
        ..observation.baselines()
    };
    check(&baselines, &WIDE_FIELD, &[1e-10], &[])
}

#[test]
fn handles_descending_channels() -> TestResult {
    let mut observation = observation();
    observation.frequencies.reverse();
    let baselines = observation.baselines();
    check(&baselines, &WIDE_FIELD, &[1e-10], &[1e-4])
}

/// Coverage that is narrow along u or v selects between the two storage orders.
#[test]
fn handles_elongated_coverage() -> TestResult {
    let observation = observation();
    let geometry = Image {
        size: [72, 40],
        pixel_size: [0.9e-2, 1.2e-2],
        ..Image::default()
    };
    for axis in [0, 1] {
        let mut uvw = observation.uvw.clone();
        for coordinates in &mut uvw {
            coordinates[axis] *= 5e-4;
        }
        let baselines = Baselines {
            uvw: (&uvw).into(),
            ..observation.baselines()
        };
        check(&baselines, &geometry, &[1e-10], &[])?;
    }
    Ok(())
}

/// All 65 536 rows of the largest grid hold visibilities. GPUs start at most 65 535 workgroups along an axis.
#[test]
fn fills_the_largest_grid() -> TestResult {
    let geometry = Image {
        // With a ratio of at least 1.5, only a grid of 65 536 rows is large enough.
        size: [43_684, 16],
        pixel_size: [1e-5; 2],
        ..Image::default()
    };
    // In wavelengths, up to the longest baseline that the pixels allow. With the same sign of w, no baseline is
    // reversed.
    let longest = 0.5 / geometry.pixel_size[0];
    let uvw: Vec<[f64; 3]> = (-20..=20)
        .map(|i| [0.9999 * longest * f64::from(i) / 20.0, f64::from(i), 1.0])
        .collect();
    let baselines = Baselines {
        uvw: uvw.into(),
        frequencies: vec![SPEED_OF_LIGHT].into(),
        ..Baselines::default()
    };
    let reference = Reference::new(&baselines, &geometry, WTerm::Correct { divide_by_n: false });
    reference.check_plan::<f32>(1e-4, &reference.plan(1e-4, 1.5..=2.6)?)
}

/// Many visibilities per tile exercise dense blocks and tiles shared between threads.
#[test]
fn handles_dense_coverage() -> TestResult {
    let array = Array {
        stations: 9,
        radius: 60.0,
        latitude: -0.5,
        seed: 4,
    };
    let frequencies = (0..64).map(|i| 1.0e9 + 5e6 * f64::from(i)).collect();
    let observation = array.observe(-0.2, 20, frequencies);
    let baselines = observation.baselines();
    let geometry = Image {
        size: [24, 28],
        pixel_size: [2.2e-2, 1.8e-2],
        ..Image::default()
    };
    let reference = Reference::new(&baselines, &geometry, FULL);
    assert!(
        cfg!(feature = "gpu") || !uses_subgrids(&reference.plan::<f32>(1e-4, 1.1..=2.6)?),
        "a kernel is faster for many visibilities"
    );
    check(&baselines, &geometry, &[1e-9], &[1e-4])
}

/// Without precautions, adding many equal values to one cell loses accuracy.
#[test]
fn keeps_single_precision_for_coherent_sums() -> TestResult {
    let array = Array {
        stations: 20,
        radius: 5.0,
        latitude: -0.5,
        seed: 8,
    };
    let frequencies = (0..256).map(|i| 1.0e9 + 1e5 * f64::from(i)).collect();
    let observation = array.observe(-0.2, 20, frequencies);
    let baselines = observation.baselines();
    let geometry = Image {
        size: [8, 8],
        pixel_size: [1e-3, 1e-3],
        ..Image::default()
    };
    let ones = vec![Complex64::ONE; baselines.visibilities()];
    let expected = direct::grid(&baselines, &geometry, FULL, &ones);
    let mut image = vec![0.0_f32; geometry.pixels()];
    let plan = wgridrs::plan(
        baselines.clone(),
        &geometry,
        Options {
            w_term: FULL,
            epsilon: 3e-6,
            ..options()
        },
    )?;
    wgridrs::grid_from(&plan, |_, values| values.fill(Complex::ONE), &mut image)?;
    let error = relative_l2(&image, &expected);
    assert!(error < 3e-6, "{error:e}");
    Ok(())
}

/// Baselines beyond the grid's extent alias, as they do in the direct sums.
#[test]
fn handles_undersampled_images() -> TestResult {
    let observation = observation();
    let baselines = observation.baselines();
    let geometry = Image {
        size: [2, 6],
        pixel_size: [3e-2, 2e-2],
        ..Image::default()
    };
    check(&baselines, &geometry, &[1e-10], &[])
}

#[test]
#[cfg_attr(feature = "metal", ignore = "needs double precision")]
fn applies_weights_and_masks() -> TestResult {
    let observation = observation();
    let baselines = observation.baselines();
    let geometry = WIDE_FIELD;
    let count = baselines.visibilities();
    let mask: Vec<bool> = (0..count).map(|i| i % 5 != 1).collect();
    let weights: Vec<f64> = (0..count).map(|i| (i % 4) as f64).collect();
    let combined: Vec<f64> = weights
        .iter()
        .zip(&mask)
        .map(|(&weight, &keep)| if keep { weight } else { 0.0 })
        .collect();
    let mut visibilities = random_phasors(count, 7);
    let weighted: Vec<Complex64> = visibilities
        .iter()
        .zip(&combined)
        .map(|(v, w)| v * w)
        .collect();
    // Values that are masked must not be used, whatever they are.
    for (visibility, keep) in visibilities.iter_mut().zip(&mask) {
        if !keep {
            *visibility = Complex64::new(f64::NAN, f64::INFINITY);
        }
    }
    let gridded = direct::grid(&baselines, &geometry, FULL, &weighted);
    let image = random_image(&geometry);
    let degridded: Vec<Complex64> = direct::degrid(&baselines, &geometry, FULL, &image)
        .iter()
        .zip(&combined)
        .map(|(v, w)| v * w)
        .collect();
    // Subgrids only reach the lower accuracy.
    for (epsilon, subgrids) in [(1e-10, false), (1e-5, true)] {
        let plan = wgridrs::plan(
            baselines.clone(),
            &geometry,
            Options {
                w_term: FULL,
                epsilon,
                weights: Some((&weights).into()),
                mask: Some((&mask).into()),
                ..options()
            },
        )?;
        assert_eq!(uses_subgrids(&plan), subgrids, "{epsilon:e}");
        assert!(relative_l2(&wgridrs::grid(&plan, &visibilities)?, &gridded) < epsilon);
        let actual = wgridrs::degrid(&plan, &image)?;
        assert!(relative_l2(&actual, &degridded) < epsilon);
        assert!(
            actual
                .iter()
                .zip(&combined)
                .all(|(v, &w)| w != 0.0 || *v == Complex64::ZERO)
        );
    }
    Ok(())
}

#[test]
#[cfg_attr(feature = "metal", ignore = "needs double precision")]
fn gridding_and_degridding_are_adjoint() -> TestResult {
    let observation = observation();
    let baselines = observation.baselines();
    let geometry = Image {
        centre: [0.1, 0.2],
        ..WIDE_FIELD
    };
    let visibilities = random_phasors(baselines.visibilities(), 4);
    let image = random_image(&geometry);
    for w_term in W_TERMS {
        // The identity holds to machine precision, not just to the requested accuracy.
        let plan = wgridrs::plan(
            baselines.clone(),
            &geometry,
            Options {
                w_term,
                epsilon: 1e-3,
                ..options()
            },
        )?;
        let in_image: f64 = wgridrs::grid(&plan, &visibilities)?
            .iter()
            .zip(&image)
            .map(|(a, b)| a * b)
            .sum();
        let in_visibilities: f64 = wgridrs::degrid(&plan, &image)?
            .iter()
            .zip(&visibilities)
            .map(|(a, b)| (a.conj() * b).re)
            .sum();
        assert!(
            (in_image / in_visibilities - 1.0).abs() < 1e-11,
            "{w_term:?}"
        );
    }
    Ok(())
}

#[test]
#[cfg_attr(feature = "metal", ignore = "needs double precision")]
fn reads_each_visibility_once() -> TestResult {
    let observation = observation();
    let band_of_row: Vec<usize> = (0..observation.uvw.len()).map(|row| row % 2).collect();
    let baselines = Baselines {
        bands: Some(Bands {
            of_row: (&band_of_row).into(),
            sizes: vec![1, 3].into(),
        }),
        ..observation.baselines()
    };
    let visibilities = random_phasors(baselines.visibilities(), 5);
    let mask: Vec<bool> = (0..visibilities.len()).map(|i| i % 3 != 0).collect();
    let geometry = WIDE_FIELD;
    let plan = wgridrs::plan(
        baselines.clone(),
        &geometry,
        Options {
            mask: Some((&mask).into()),
            ..options()
        },
    )?;
    let reads: Vec<AtomicU8> = visibilities.iter().map(|_| AtomicU8::new(0)).collect();
    // Previous contents must not matter.
    let mut image = vec![f64::NAN; geometry.pixels()];
    let read = |run: Run, values: &mut [Complex64]| {
        // Rows have one and three channels in turn.
        let start = 4 * (run.row / 2) + run.row % 2;
        let (first, end) = (start + run.channels.start, start + run.channels.end);
        assert_eq!(run.indices, first..end);
        assert!(values.iter().all(|&value| value == Complex64::ZERO));
        for read in &reads[run.indices.clone()] {
            read.fetch_add(1, Ordering::Relaxed);
        }
        values.copy_from_slice(&visibilities[run.indices]);
    };
    wgridrs::grid_from(&plan, read, &mut image)?;
    assert!(relative_l2(&image, &wgridrs::grid(&plan, &visibilities)?) < 1e-12);
    for (reads, &keep) in reads.iter().zip(&mask) {
        assert_eq!(reads.load(Ordering::Relaxed), u8::from(keep));
    }
    Ok(())
}

/// Zeros are skipped, which must not affect the visibilities next to them.
#[test]
#[cfg_attr(feature = "metal", ignore = "needs double precision")]
fn accepts_zeros_for_flagged_visibilities() -> TestResult {
    let observation = observation();
    let baselines = observation.baselines();
    let geometry = Image {
        centre: [0.1, 0.2],
        ..WIDE_FIELD
    };
    let mut visibilities = random_phasors(baselines.visibilities(), 6);
    // Whole rows, single channels, all but a few rows, which leaves w-planes empty, and everything.
    for zero in [
        |i: usize| (i / 4).is_multiple_of(3),
        |i: usize| i.is_multiple_of(3),
        |i: usize| i / 4 > 5,
        |_| true,
    ] {
        for (i, visibility) in visibilities.iter_mut().enumerate() {
            if zero(i) {
                *visibility = Complex64::ZERO;
            }
        }
        let expected = direct::grid(&baselines, &geometry, FULL, &visibilities);
        let plan = wgridrs::plan(
            baselines.clone(),
            &geometry,
            Options {
                w_term: FULL,
                epsilon: 1e-10,
                ..options()
            },
        )?;
        let image = wgridrs::grid(&plan, &visibilities)?;
        if visibilities
            .iter()
            .all(|&visibility| visibility == Complex64::ZERO)
        {
            assert!(image.iter().all(|&pixel| pixel == 0.0));
        } else {
            assert!(relative_l2(&image, &expected) < 1e-10);
        }
    }
    Ok(())
}

fn narrowed(value: Complex64) -> Complex<f32> {
    Complex::new(f32::narrow(value.re), f32::narrow(value.im))
}

/// Visibilities in single precision do not limit the accuracy of a calculation in double precision.
#[test]
#[cfg_attr(feature = "metal", ignore = "needs double precision")]
fn accepts_visibilities_of_either_precision() -> TestResult {
    let observation = observation();
    let baselines = observation.baselines();
    let geometry = WIDE_FIELD;
    let image = random_image(&geometry);
    let narrow: Vec<Complex<f32>> = random_phasors(baselines.visibilities(), 9)
        .iter()
        .map(|&v| narrowed(v))
        .collect();
    let wide: Vec<Complex64> = narrow
        .iter()
        .map(|v| Complex64::new(v.re.into(), v.im.into()))
        .collect();

    let plan = wgridrs::plan(
        baselines.clone(),
        &geometry,
        Options {
            epsilon: 1e-10,
            ..options()
        },
    )?;
    let mut gridded = vec![0.0; geometry.pixels()];
    wgridrs::grid_into(&plan, &narrow, &mut gridded)?;
    assert!(relative_l2(&gridded, &wgridrs::grid(&plan, &wide)?) < 1e-13);
    let mut degridded = vec![Complex::<f32>::ZERO; baselines.visibilities()];
    wgridrs::degrid_into(&plan, &image, &mut degridded)?;
    for (narrow, wide) in degridded.iter().zip(wgridrs::degrid(&plan, &image)?) {
        let expected = narrowed(wide);
        assert!((narrow - expected).norm() <= f32::EPSILON * expected.norm());
    }

    let plan = wgridrs::plan(baselines, &geometry, options())?;
    let mut gridded = vec![0.0; geometry.pixels()];
    wgridrs::grid_into(&plan, &wide, &mut gridded)?;
    // A GPU rounds differently each time, by less than the accuracy.
    assert!(relative_l2(&gridded, &wgridrs::grid(&plan, &narrow)?) < 1e-4);
    Ok(())
}

#[test]
#[cfg_attr(feature = "metal", ignore = "needs double precision")]
fn accepts_empty_selections() -> TestResult {
    let geometry = WIDE_FIELD;
    let baselines = Baselines {
        frequencies: vec![1e9].into(),
        ..Baselines::default()
    };
    let plan = wgridrs::plan(baselines.clone(), &geometry, options())?;
    assert!(wgridrs::grid(&plan, &[])?.iter().all(|&x| x == 0.0));
    assert_eq!(wgridrs::degrid(&plan, &vec![1.0; geometry.pixels()])?, []);

    let observation = observation();
    let baselines = observation.baselines();
    let mask = vec![false; baselines.visibilities()];
    let plan = wgridrs::plan(
        baselines.clone(),
        &geometry,
        Options {
            mask: Some((&mask).into()),
            ..options()
        },
    )?;
    let visibilities = wgridrs::degrid(&plan, &vec![1.0; geometry.pixels()])?;
    assert!(visibilities.iter().all(|&v| v == Complex64::ZERO));
    Ok(())
}

#[test]
fn rejects_impossible_requests() {
    let observation = observation();
    let baselines = observation.baselines();
    let geometry = WIDE_FIELD;
    let plan =
        |options: Options<'static, f32>| wgridrs::plan(baselines.clone(), &geometry, options);
    assert!(matches!(
        plan(Options {
            epsilon: 1e-9,
            ..options()
        }),
        Err(wgridrs::Error::Accuracy { .. })
    ));
    assert!(matches!(
        plan(Options {
            mask: Some(vec![true].into()),
            ..options()
        }),
        Err(wgridrs::Error::SelectionLength { actual: 1, .. })
    ));
    assert!(matches!(
        plan(Options {
            weights: Some(vec![1.0].into()),
            ..options()
        }),
        Err(wgridrs::Error::SelectionLength { actual: 1, .. })
    ));
    let coarse = Image {
        size: [48, 64],
        pixel_size: [1e6, 1e6],
        ..Image::default()
    };
    assert!(matches!(
        wgridrs::plan(
            baselines.clone(),
            &coarse,
            Options {
                w_term: WTerm::Neglect,
                ..options::<f32>()
            }
        ),
        Err(wgridrs::Error::Undersampled)
    ));
}
