use std::f64::consts::TAU;

use num_complex::Complex64;
use wgridrs::{Baselines, Image, SPEED_OF_LIGHT};

use crate::a_terms::RowStations;

/// A synthetic interferometer.
#[derive(Debug, Clone, Copy)]
pub struct Array {
    /// Number of stations.
    pub stations: usize,
    /// Radius of the array in metres. Stations concentrate towards its centre.
    pub radius: f64,
    /// Geographic latitude in radians.
    pub latitude: f64,
    /// Seed of the station layout.
    pub seed: u64,
}

/// Baseline coordinates of a simulated observation.
#[derive(Debug, Clone)]
pub struct Observation {
    /// Baseline coordinates in metres.
    pub uvw: Vec<[f64; 3]>,
    /// Stations of each row, with one A-term slot per time step.
    pub stations: Vec<RowStations>,
    /// Channel frequencies in Hz.
    pub frequencies: Vec<f64>,
}

impl Array {
    /// Tracks a source at `declination`, in radians, for eight hours around transit.
    ///
    /// Rows are ordered by time and then by baseline, as in a measurement set.
    #[must_use]
    pub fn observe(&self, declination: f64, times: usize, frequencies: Vec<f64>) -> Observation {
        let positions = self.positions();
        let (sin_dec, cos_dec) = declination.sin_cos();
        let mut uvw = Vec::new();
        let mut stations = Vec::new();
        for slot in 0..times {
            let fraction = (slot as f64 + 0.5) / times as f64 - 0.5;
            let (sin_ha, cos_ha) = (fraction * TAU / 3.0).sin_cos();
            for p in 0..self.stations {
                for q in p + 1..self.stations {
                    let [x, y, z]: [f64; 3] =
                        std::array::from_fn(|axis| positions[q][axis] - positions[p][axis]);
                    let towards_meridian = cos_ha * x - sin_ha * y;
                    uvw.push([
                        sin_ha * x + cos_ha * y,
                        cos_dec * z - sin_dec * towards_meridian,
                        sin_dec * z + cos_dec * towards_meridian,
                    ]);
                    stations.push(RowStations {
                        stations: [p, q],
                        slot,
                    });
                }
            }
        }
        Observation {
            uvw,
            stations,
            frequencies,
        }
    }

    /// Station positions in the equatorial frame that rotates with the Earth.
    fn positions(&self) -> Vec<[f64; 3]> {
        let mut rng = fastrand::Rng::with_seed(self.seed);
        let (sin_lat, cos_lat) = self.latitude.sin_cos();
        (0..self.stations)
            .map(|_| {
                let radius = self.radius * rng.f64().powi(2);
                let (north, east) = (TAU * rng.f64()).sin_cos();
                let (north, east) = (radius * north, radius * east);
                [-sin_lat * north, east, cos_lat * north]
            })
            .collect()
    }
}

impl Observation {
    /// Coordinates of the visibilities.
    #[must_use]
    pub fn baselines(&self) -> Baselines<'_> {
        Baselines {
            uvw: (&self.uvw).into(),
            frequencies: (&self.frequencies).into(),
            ..Baselines::default()
        }
    }

    /// Chooses square pixels that sample the longest baseline 2.5 times per fringe.
    #[must_use]
    pub fn geometry(&self, size: usize) -> Image {
        let longest = self
            .uvw
            .iter()
            .flat_map(|&[u, v, _]| [u.abs(), v.abs()])
            .fold(0.0, f64::max);
        let highest = self.frequencies.iter().copied().fold(0.0, f64::max);
        let pixel_size = SPEED_OF_LIGHT / (2.5 * longest * highest);
        Image {
            size: [size; 2],
            pixel_size: [pixel_size; 2],
            ..Image::default()
        }
    }
}

/// Draws `count` complex numbers with unit amplitude and random phase.
#[must_use]
pub fn random_phasors(count: usize, seed: u64) -> Vec<Complex64> {
    let mut rng = fastrand::Rng::with_seed(seed);
    (0..count)
        .map(|_| Complex64::cis(TAU * rng.f64()))
        .collect()
}
