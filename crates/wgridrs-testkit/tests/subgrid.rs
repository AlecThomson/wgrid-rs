//! Checks the prototype of w-towers and A-terms against direct sums.

use std::error::Error;

use num_complex::{Complex, Complex64};
use wgridrs::subgrid::{ATerms, RowATerms, SubgridPlan};
use wgridrs::{Baselines, ImageGeometry, Options, Plan, Real, WTerm};
use wgridrs_testkit::{Array, Jones, Narrow, Observation, a_terms, random_phasors, relative_l2};

type TestResult = Result<(), Box<dyn Error>>;

/// Tower heights in w-planes. The largest leaves only a few planes of the main grid.
const HEIGHTS: [usize; 3] = [1, 5, 16];

fn observation() -> Observation {
    let array = Array {
        stations: 6,
        radius: 1.5e3,
        latitude: 0.9,
        seed: 6,
    };
    array.observe(0.6, 3, vec![1.4e8, 1.5e8, 1.6e8])
}

fn wide_field() -> Result<ImageGeometry, wgridrs::Error> {
    ImageGeometry::new([48, 64], [7.5e-3, 5.0e-3])
}

const fn identity(_: usize, _: usize, _: [f64; 2]) -> Jones {
    Jones::IDENTITY
}

/// A response that differs between stations, slots and polarisations. Its phase changes by
/// several turns over the image.
fn smooth(slot: usize, station: usize, [l, m]: [f64; 2]) -> Jones {
    let (slot, station) = (slot as f64, station as f64);
    let gain = |a: f64, b: f64| {
        Complex64::from_polar(
            1.0 - a * (l * l + m * m),
            (20.0 * station + b) * l - (30.0 * slot + a) * m + 20.0 * b * l * m,
        )
    };
    Jones([
        [gain(1.0, 0.3), gain(2.0, 0.1) * 0.2],
        [gain(1.5, 0.7) * 0.1, gain(0.5, 0.2)],
    ])
}

/// The four real images that make up a Hermitian coherency image.
fn components(image: &[Jones]) -> [Vec<f64>; 4] {
    let component = |f: fn(&Jones) -> f64| -> Vec<f64> { image.iter().map(f).collect() };
    [
        component(|b| b.0[0][0].re),
        component(|b| b.0[0][1].re),
        component(|b| b.0[0][1].im),
        component(|b| b.0[1][1].re),
    ]
}

/// The elements XX, XY, YX and YY as separate arrays.
fn elements(visibilities: &[Jones]) -> [Vec<Complex64>; 4] {
    std::array::from_fn(|i| visibilities.iter().map(|v| v.elements()[i]).collect())
}

fn random_jones(count: usize, seed: u64) -> Vec<Jones> {
    random_phasors(4 * count, seed)
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&[a, b, c, d]| Jones([[a, b], [c, d]]))
        .collect()
}

/// Results of both transforms.
struct Transformed<T> {
    gridded: [Vec<T>; 4],
    degridded: [Vec<Complex<T>>; 4],
}

/// Inputs and exact results of both transforms.
struct Reference<'a, F> {
    observation: &'a Observation,
    geometry: &'a ImageGeometry,
    w_term: WTerm,
    response: F,
    visibilities: [Vec<Complex64>; 4],
    image: [Vec<f64>; 4],
    gridded: [Vec<f64>; 4],
    degridded: [Vec<Complex64>; 4],
}

impl<'a, F> Reference<'a, F>
where
    F: Fn(usize, usize, [f64; 2]) -> Jones + Sync + Copy,
{
    fn new(
        observation: &'a Observation,
        geometry: &'a ImageGeometry,
        w_term: WTerm,
        response: F,
    ) -> Result<Self, wgridrs::Error> {
        let baselines = Baselines::uniform(&observation.uvw, &observation.frequencies)?;
        let a_terms = a_terms::ATerms {
            rows: &observation.stations,
            response,
        };
        let visibilities = random_jones(baselines.visibilities(), 7);
        let image: Vec<Jones> = random_jones(geometry.pixels(), 8)
            .into_iter()
            .map(Jones::hermitian_part)
            .collect();
        let gridded = a_terms::grid(&baselines, geometry, w_term, &a_terms, &visibilities);
        let degridded = a_terms::degrid(&baselines, geometry, w_term, &a_terms, &image);
        Ok(Self {
            observation,
            geometry,
            w_term,
            response,
            visibilities: elements(&visibilities),
            image: components(&image),
            gridded: components(&gridded),
            degridded: elements(&degridded),
        })
    }

    fn baselines(&self) -> Result<Baselines<'a>, wgridrs::Error> {
        Baselines::uniform(&self.observation.uvw, &self.observation.frequencies)
    }

    fn plan<'b, T: Real>(
        &self,
        baselines: &'b Baselines<'b>,
        epsilon: f64,
    ) -> Result<Plan<'b, T>, wgridrs::Error> {
        wgridrs::plan(
            baselines.clone(),
            self.geometry,
            Options {
                w_term: self.w_term,
                epsilon,
                oversampling: 1.5..=2.6,
                ..Options::default()
            },
        )
    }

    /// Grids and degrids through subgrids.
    fn apply<T: Narrow>(
        &self,
        plan: &Plan<'_, T>,
        epsilon: f64,
        height: usize,
        support: usize,
    ) -> Result<Transformed<T>, Box<dyn Error>> {
        let rows: Vec<RowATerms> = (self.observation.stations.iter())
            .map(|row| RowATerms {
                slot: row.slot,
                stations: row.stations,
            })
            .collect();
        let a_terms = ATerms {
            rows: &rows,
            response: |slot, station, direction| (self.response)(slot, station, direction).0,
            support,
        };
        let subgrids =
            SubgridPlan::new(plan, &a_terms, height, epsilon)?.ok_or("no visibilities")?;
        let visibilities = self.visibilities.each_ref().map(|element| {
            let narrow = |v: &Complex64| Complex::new(T::narrow(v.re), T::narrow(v.im));
            element.iter().map(narrow).collect::<Vec<_>>()
        });
        let image = (self.image.each_ref())
            .map(|component| component.iter().map(|&x| T::narrow(x)).collect::<Vec<_>>());
        Ok(Transformed {
            gridded: subgrids.grid(visibilities.each_ref().map(Vec::as_slice)),
            degridded: subgrids.degrid(image.each_ref().map(Vec::as_slice)),
        })
    }

    /// Errors of gridding and degridding.
    fn errors<T: Narrow>(
        &self,
        epsilon: f64,
        height: usize,
        support: usize,
    ) -> Result<[f64; 2], Box<dyn Error>> {
        let baselines = self.baselines()?;
        let plan = self.plan::<T>(&baselines, epsilon)?;
        let actual = self.apply(&plan, epsilon, height, support)?;
        Ok([
            relative_l2(&actual.gridded.concat(), &self.gridded.concat()),
            relative_l2(&actual.degridded.concat(), &self.degridded.concat()),
        ])
    }

    fn check<T: Narrow>(&self, epsilon: f64, height: usize, support: usize) -> TestResult {
        let errors = self.errors::<T>(epsilon, height, support)?;
        assert!(
            errors.iter().all(|&error| error < epsilon),
            "height {height}: {errors:?} exceed {epsilon:e}"
        );
        Ok(())
    }
}

#[test]
fn w_towers_match_the_direct_sums() -> TestResult {
    let (observation, geometry) = (observation(), wide_field()?);
    let w_term = WTerm::Correct { divide_by_n: true };
    let reference = Reference::new(&observation, &geometry, w_term, identity)?;
    for height in HEIGHTS {
        reference.check::<f32>(1e-4, height, 0)?;
        reference.check::<f64>(1e-8, height, 0)?;
    }
    Ok(())
}

#[test]
fn smooth_a_terms_match_the_direct_sums() -> TestResult {
    let (observation, geometry) = (observation(), wide_field()?);
    let w_term = WTerm::Correct { divide_by_n: true };
    let reference = Reference::new(&observation, &geometry, w_term, smooth)?;
    for height in HEIGHTS {
        reference.check::<f32>(1e-4, height, 12)?;
        reference.check::<f64>(1e-8, height, 16)?;
    }
    Ok(())
}

/// The first image is stored transposed during the calculation.
#[test]
fn shifted_and_elongated_images_match_the_direct_sums() -> TestResult {
    let observation = observation();
    let w_term = WTerm::Correct { divide_by_n: false };
    for (size, pixel_size, centre) in [
        ([64, 40], [5.0e-5, 6.0e-3], [0.1, -0.2]),
        ([40, 64], [6.0e-3, 5.0e-5], [-0.2, 0.1]),
    ] {
        let geometry = ImageGeometry::new(size, pixel_size)?.with_centre(centre)?;
        let reference = Reference::new(&observation, &geometry, w_term, smooth)?;
        reference.check::<f64>(1e-6, 4, 12)?;
    }
    Ok(())
}

/// Without the w-term, only the A-terms need a margin beyond that of the taper.
#[test]
fn a_terms_need_a_margin() -> TestResult {
    let (observation, geometry) = (observation(), wide_field()?);
    let reference = Reference::new(&observation, &geometry, WTerm::Neglect, smooth)?;
    reference.check::<f64>(1e-6, 1, 12)?;
    let errors = reference.errors::<f64>(1e-6, 1, 0)?;
    assert!(errors.iter().all(|&error| error > 1e-5), "{errors:?}");
    Ok(())
}

#[test]
fn identity_a_terms_reproduce_the_scalar_gridder() -> TestResult {
    const EPSILON: f64 = 1e-8;
    let (observation, geometry) = (observation(), wide_field()?);
    let w_term = WTerm::Correct { divide_by_n: false };
    let reference = Reference::new(&observation, &geometry, w_term, identity)?;
    let baselines = reference.baselines()?;
    let plan = reference.plan::<f64>(&baselines, EPSILON)?;
    let actual = reference.apply(&plan, EPSILON, 4, 0)?;
    for diagonal in [0, 3] {
        let gridded = wgridrs::grid(&plan, &reference.visibilities[diagonal]);
        assert!(relative_l2(&actual.gridded[diagonal], &gridded) < EPSILON);
        let degridded = wgridrs::degrid(&plan, &reference.image[diagonal]);
        assert!(relative_l2(&actual.degridded[diagonal], &degridded) < EPSILON);
    }
    Ok(())
}
