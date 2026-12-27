//! Tests the code in `docs/rust.md`, which continues `examples/image.rs`.

use std::error::Error;

use num_complex::Complex;
use wgridrs::{
    ATerms, Bands, Baselines, Device, Image, Options, Plan, Run, degrid, grid, grid_from,
    grid_into, memory, plan, raster, weight_image,
};

type TestResult = Result<(), Box<dyn Error>>;

const SOURCE: usize = 300 * 512 + 200;

/// The variables of the example.
struct Example {
    uvw: Vec<[f64; 3]>,
    frequencies: Vec<f64>,
    geometry: Image,
    model: Vec<f32>,
    visibilities: Vec<Complex<f32>>,
}

impl Example {
    fn new() -> Result<Self, wgridrs::Error> {
        let uvw = (0..1000)
            .map(|row| {
                let (sin, cos) = (2.4 * f64::from(row)).sin_cos();
                let length = 3.0 * f64::from(row);
                [length * cos, length * sin, 0.1 * length]
            })
            .collect();
        let pixel_size = (5.0_f64 / 3600.0).to_radians();
        let geometry = Image {
            size: [512, 512],
            pixel_size: [pixel_size, pixel_size],
            ..Image::default()
        };
        let mut model = vec![0.0; geometry.pixels()];
        model[SOURCE] = 2.0;
        let mut example = Self {
            uvw,
            frequencies: vec![1.0e9, 1.1e9, 1.2e9, 1.3e9],
            geometry,
            model,
            visibilities: Vec::new(),
        };
        example.visibilities = degrid(&example.plan()?, &example.model)?;
        Ok(example)
    }

    fn baselines(&self) -> Baselines<'_> {
        Baselines {
            uvw: (&self.uvw).into(),
            frequencies: (&self.frequencies).into(),
            ..Baselines::default()
        }
    }

    fn plan(&self) -> Result<Plan<'_, f32>, wgridrs::Error> {
        plan(self.baselines(), &self.geometry, Options::default())
    }

    /// Checks the source in an image whose visibilities had weights with this sum.
    fn check(&self, image: &[f32], sum: f32) {
        let flux = image[SOURCE] / sum;
        assert!((flux - self.model[SOURCE]).abs() < 1e-3, "{flux}");
    }
}

#[test]
fn weights() -> TestResult {
    let example = Example::new()?;
    let weights: Vec<f32> = (0..4000).map(|i| [1.0, 2.0, 3.0][i % 3]).collect();
    let used: Vec<bool> = (0..weights.len()).map(|i| i % 5 != 0).collect();
    // Begin weights
    let options = Options {
        weights: Some((&weights).into()),
        mask: Some((&used).into()),
        ..Options::default()
    };
    // End weights
    let plan = plan(example.baselines(), &example.geometry, options)?;
    let sum = (weights.iter().zip(&used))
        .filter_map(|(weight, used)| used.then_some(weight))
        .sum();
    example.check(&grid(&plan, &example.visibilities)?, sum);
    Ok(())
}

#[test]
fn precision() -> TestResult {
    let example = Example::new()?;
    // Begin double precision
    let options = Options::<f64> {
        epsilon: 1e-10,
        ..Options::default()
    };
    // End double precision
    let plan = plan(example.baselines(), &example.geometry, options)?;
    let visibilities = example.visibilities.clone();
    let mut image = vec![0.0; example.geometry.pixels()];
    // Begin mixed precision
    grid_into(&plan, &visibilities, &mut image)?;
    // End mixed precision
    assert!((image[SOURCE] / 4000.0 - 2.0).abs() < 1e-3);
    Ok(())
}

#[test]
fn visibilities_from_a_function() -> TestResult {
    let example = Example::new()?;
    let plan = example.plan()?;
    let gains: Vec<Complex<f32>> = (0..1000_u16)
        .map(|row| Complex::cis(f32::from(row)))
        .collect();
    let visibilities: Vec<Complex<f32>> = (example.visibilities.iter().enumerate())
        .map(|(index, visibility)| visibility / gains[index / 4])
        .collect();
    let mut image = vec![0.0; example.geometry.pixels()];
    // Begin function
    let read = |run: Run, output: &mut [Complex<f32>]| {
        let gain = gains[run.row];
        for (output, visibility) in output.iter_mut().zip(&visibilities[run.indices]) {
            *output = gain * visibility;
        }
    };
    grid_from(&plan, read, &mut image)?;
    // End function
    example.check(&image, 4000.0);
    Ok(())
}

#[test]
fn bands() -> TestResult {
    let example = Example::new()?;
    let uvw = example.uvw.clone();
    let band_of_row: Vec<usize> = (0..uvw.len()).map(|row| row % 2).collect();
    let band_sizes = [4, 2];
    let frequencies = [1.0e9, 1.1e9, 1.2e9, 1.3e9, 1.0e9, 1.1e9];
    // Begin bands
    let baselines = Baselines {
        uvw: (&uvw).into(),
        // Of all bands, one after another.
        frequencies: (&frequencies).into(),
        bands: Some(Bands {
            of_row: (&band_of_row).into(),
            sizes: (&band_sizes).into(),
        }),
        ..Baselines::default()
    };
    // End bands
    let plan = plan(baselines, &example.geometry, Options::default())?;
    let predicted = degrid(&plan, &example.model)?;
    let expected = (example.visibilities.iter().enumerate())
        .filter(|(index, _)| index % 8 < 6)
        .map(|(_, visibility)| visibility);
    assert_eq!(predicted.len(), 3000);
    assert!((predicted.iter().zip(expected)).all(|(a, b)| (a - b).norm() < 1e-3));
    Ok(())
}

#[test]
fn memory_for_visibilities() -> TestResult {
    let Example { geometry, .. } = Example::new()?;
    let available = 1 << 30;
    // Begin memory
    let memory = memory(&geometry, &Options::<f32>::default())?;
    let count = (available - memory.fixed) / memory.per_visibility;
    // End memory
    assert!(count > 4000);
    Ok(())
}

#[test]
fn threads() -> TestResult {
    let example = Example::new()?;
    let plan = example.plan()?;
    let visibilities = example.visibilities.clone();
    // Begin threads
    let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build()?;
    let image = pool.install(|| grid(&plan, &visibilities))?;
    // End threads
    example.check(&image, 4000.0);
    Ok(())
}

#[test]
#[cfg_attr(not(feature = "gpu"), ignore = "needs a GPU")]
fn gpu() -> TestResult {
    let example = Example::new()?;
    let (baselines, geometry) = (example.baselines(), &example.geometry);
    // Begin gpu
    let options = Options {
        device: Device::Gpu(0),
        ..Options::default()
    };
    let plan = plan(baselines, geometry, options)?;
    // End gpu
    example.check(&grid(&plan, &example.visibilities)?, 4000.0);
    Ok(())
}

#[test]
#[cfg_attr(not(feature = "gpu"), ignore = "needs a GPU")]
fn a_terms() -> TestResult {
    let example = Example::new()?;
    let (baselines, geometry) = (example.baselines(), &example.geometry);
    let rows = example.uvw.len();
    let beam = |_station: usize, _direction: [f64; 2]| {
        [[Complex::ONE, Complex::ZERO], [Complex::ZERO, Complex::ONE]]
    };
    let (dish_diameter, wavelength) = (25.0, 0.2);
    let stations_of_row = vec![[0, 1]; rows];
    // XX and YY of each visibility.
    let visibilities: Vec<_> = (example.visibilities.iter())
        .flat_map(|&visibility| [visibility; 2])
        .collect();
    // Begin a-terms
    let extent = dish_diameter / wavelength;
    let raster = raster(geometry, extent)?;
    let (stations, size) = (2, raster.size);
    let mut responses = Vec::new();
    for station in 0..stations {
        for pixel in 0..raster.pixels() {
            let index = [pixel / size[1], pixel % size[1]];
            let direction = std::array::from_fn(|i| {
                raster.centre[i] + (index[i] as f64 - (size[i] / 2) as f64) * raster.pixel_size[i]
            });
            responses.push(beam(station, direction));
        }
    }
    let a_terms = ATerms {
        responses: responses.into(),
        // One set of responses for all rows, for example because they are close in time.
        set_of_row: vec![0; rows].into(),
        stations_of_row: stations_of_row.into(),
        stations,
        extent,
        ..ATerms::default()
    };
    let options = Options {
        a_terms: Some(a_terms.clone()),
        device: Device::Gpu(0),
        ..Options::default()
    };
    let plan = plan(baselines, geometry, options)?;
    // End a-terms
    // Begin weight image
    let mut image = grid(&plan, &visibilities)?;
    // There are four channels, whose weights are one.
    let weights: Vec<f32> = weight_image(geometry, &a_terms, &vec![[4.0, 4.0]; rows])?;
    for (pixel, weight) in image.iter_mut().zip(weights) {
        *pixel /= weight;
    }
    // End weight image
    example.check(&image, 1.0);
    Ok(())
}

#[test]
fn owned_arrays() -> TestResult {
    struct Imager {
        plan: Plan<'static, f32>,
    }

    let example = Example::new()?;
    let (uvw, frequencies) = (example.uvw.clone(), example.frequencies.clone());
    // Begin owned arrays
    let baselines = Baselines {
        uvw: uvw.into(),
        frequencies: frequencies.into(),
        ..Baselines::default()
    };
    // End owned arrays
    let imager = Imager {
        plan: plan(baselines, &example.geometry, Options::default())?,
    };
    example.check(&grid(&imager.plan, &example.visibilities)?, 4000.0);
    Ok(())
}
