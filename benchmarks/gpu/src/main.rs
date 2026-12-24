//! Measures the two expensive parts of the gridder on a GPU, written with CubeCL.
//!
//! The transform is compared to that of the vendor, and gridding to ducc on the CPU of the same
//! machine. See the README for how to run it.

mod device;
mod fft;
mod grid;
mod vendor;

use std::error::Error;
use std::time::Instant;

use cubecl::Device;
use cubecl::client::Client;
use ducc::Ducc;
use num_complex::Complex;
use wgridrs::{Image, SPEED_OF_LIGHT, WTerm};
use wgridrs_testkit::{Array, Observation, random_phasors};

use crate::device::{Real, download, time, upload};
use crate::fft::Fft;
use crate::grid::{Position, Samples};

type Outcome<T> = Result<T, Box<dyn Error>>;

/// Sizes of the benchmark.
struct Case {
    transforms: &'static [usize],
    image: usize,
    grid: usize,
    times: usize,
}

const FULL: Case = Case {
    transforms: &[4096, 6160, 8192, 12544, 16384],
    image: 4096,
    grid: 6160,
    times: 200,
};

/// For trying the benchmark on a software device.
const SMALL: Case = Case {
    transforms: &[1024, 1540],
    image: 512,
    grid: 768,
    times: 5,
};

/// Largest grid in bytes. The host holds three copies of it.
const LARGEST: usize = 3 << 30;

/// Relative error beyond which a result is wrong, rather than rounded.
const TOLERANCE: f64 = 1e-4;

fn main() -> Outcome<()> {
    let case = match std::env::args().nth(1).as_deref() {
        None => FULL,
        Some("small") => SMALL,
        Some(other) => return Err(format!("unknown argument {other}, expected `small`").into()),
    };
    let devices = Device::enumerate_all();
    if devices.is_empty() {
        return Err("no device found, build with the feature cuda, hip, metal or vulkan".into());
    }
    let problem = Problem::new(&case);
    let cpu = problem.ducc()?;
    let mut seen = Vec::new();
    for device in devices {
        let client = device.client();
        // The libraries of the vendors only use the first device.
        if vendor::library(client.name()).is_some() {
            if seen.contains(&client.name()) {
                continue;
            }
            seen.push(client.name());
        }
        println!("\n# {} ({device:?})", client.name());
        println!("\n## Transforms\n");
        println!("| Size | Type | CubeCL | Error | Vendor | CubeCL / vendor |");
        println!("|---|---|---|---|---|---|");
        for &size in case.transforms {
            transforms::<f32>(&client, size);
            transforms::<f64>(&client, size);
        }
        println!("\n## Gridding\n");
        if let Err(error) = problem.gridding(&client, cpu) {
            println!("Failed: {error}");
        }
    }
    Ok(())
}

fn random<F: Real>(cells: usize) -> Vec<[F; 2]> {
    // Repeats, because generating the numbers takes much longer than the benchmark.
    let values = random_phasors(cells.min(1_000_003), 1);
    let pairs = values.iter().map(|z| [z.re, z.im].map(F::narrow));
    pairs.cycle().take(cells).collect()
}

/// Prints a row of the table of transforms.
fn transforms<F: Real>(client: &Client, size: usize) {
    let supported = client.properties().supports_type(F::elem_type_native());
    if !supported || size * size * size_of::<[F; 2]>() > LARGEST {
        return;
    }
    let input = random::<F>(size * size);
    // Frees memory for the library of the vendor.
    let ours = transform::<F>(client, &input, size)
        .and_then(|result| Ok(client.memory_cleanup().map(|()| result)?));
    let name = client.name();
    let vendor = vendor::library(name).map(|library| {
        vendor::transform::<F>(library, &input, size).and_then(|result| {
            check(fft::error(&input, &result.output, size))?;
            Ok(result.seconds)
        })
    });
    print!("| {size} | {} | ", F::NAME);
    match &ours {
        Ok((seconds, error)) => print!("{:.2} ms | {error:.0e} | ", 1e3 * seconds),
        Err(error) => print!("{} | – | ", one_line(error.as_ref())),
    }
    match &vendor {
        Some(Ok(seconds)) => print!("{:.2} ms | ", 1e3 * seconds),
        Some(Err(error)) => print!("{} | ", one_line(error.as_ref())),
        None => print!("– | "),
    }
    match (ours, vendor) {
        (Ok((ours, _)), Some(Ok(vendor))) => println!("{:.2} |", ours / vendor),
        _ => println!("– |"),
    }
}

/// Seconds and relative error of the transform with CubeCL.
fn transform<F: Real>(client: &Client, input: &[[F; 2]], size: usize) -> Outcome<(f64, f64)> {
    let fft = Fft::new::<F>(client, size)?;
    let grid = upload(client, input);
    let scratch = client.empty(size_of_val(input));
    fft.run::<F>(client, &grid, &scratch);
    let error = fft::error(input, &download(client, grid.clone())?, size);
    check(error)?;
    let seconds = time(client, &[&grid], || fft.run::<F>(client, &grid, &scratch))?;
    Ok((seconds, error))
}

/// Real part of the inner product.
fn product(a: &[Complex<f32>], b: &[Complex<f32>]) -> f64 {
    let terms = a.iter().zip(b);
    terms
        .map(|(a, b)| f64::from(a.re) * f64::from(b.re) + f64::from(a.im) * f64::from(b.im))
        .sum()
}

/// Fails if a result is wrong, which includes numbers that are not finite.
fn check(error: f64) -> Outcome<()> {
    if error < TOLERANCE {
        Ok(())
    } else {
        Err(format!("wrong result, error {error:.0e}").into())
    }
}

fn one_line(error: &dyn Error) -> String {
    let message = error.to_string();
    message.lines().last().unwrap_or("failed").trim().to_owned()
}

/// Visibilities of a simulated array.
struct Problem {
    observation: Observation,
    geometry: Image,
    visibilities: Vec<Complex<f32>>,
    size: usize,
}

/// Seconds for gridding and degridding.
type Seconds = [f64; 2];

impl Problem {
    fn new(case: &Case) -> Self {
        let array = Array {
            stations: 64,
            radius: 4.0e3,
            latitude: -0.536,
            seed: 0,
        };
        let frequencies = (0..32).map(|i| 1.0e9 + 1.0e6 * f64::from(i)).collect();
        let observation = array.observe(-0.8, case.times, frequencies);
        let geometry = observation.geometry(case.image);
        let count = observation.uvw.len() * observation.frequencies.len();
        let visibilities = random_phasors(count, 2)
            .into_iter()
            .map(|z| Complex::new(z.re as f32, z.im as f32))
            .collect();
        Self {
            observation,
            geometry,
            visibilities,
            size: case.grid,
        }
    }

    /// Times ducc with all threads.
    fn ducc(&self) -> Outcome<Seconds> {
        let ducc = Ducc {
            // As the kernel of `grid`.
            epsilon: 2e-5,
            threads: 0,
        };
        let baselines = self.observation.baselines();
        let w_term = WTerm::Correct { divide_by_n: false };
        let mut best = [f64::INFINITY; 2];
        for _ in 0..2 {
            let start = Instant::now();
            let image = ducc.grid(&baselines, &self.geometry, w_term, &self.visibilities)?;
            best[0] = best[0].min(start.elapsed().as_secs_f64());
            let start = Instant::now();
            ducc.degrid(&baselines, &self.geometry, w_term, &image)?;
            best[1] = best[1].min(start.elapsed().as_secs_f64());
        }
        Ok(best)
    }

    /// Positions on the grid, and the number of w-planes.
    fn positions(&self) -> (Vec<Position>, f64) {
        let pixel_size = self.geometry.pixel_size[0];
        let edge = pixel_size * self.geometry.size[0] as f64 / 2.0;
        let oversampling = self.size as f64 / self.geometry.size[0] as f64;
        // Of n − 1 over the image.
        let range = 1.0 - (1.0 - 2.0 * edge * edge).sqrt();
        let planes_per_wavelength = oversampling * range;
        let mut positions = Vec::with_capacity(self.visibilities.len());
        let mut depth = 0.0_f64;
        for uvw in &self.observation.uvw {
            for frequency in &self.observation.frequencies {
                let [u, v, w] = uvw.map(|x| x * frequency / SPEED_OF_LIGHT);
                let plane = w.abs() * planes_per_wavelength;
                depth = depth.max(plane);
                positions.push(Position {
                    u: u * pixel_size * self.size as f64,
                    v: v * pixel_size * self.size as f64,
                    // A plane within reach of the kernel.
                    w: (2.0 * plane.fract() - 1.0) as f32,
                });
            }
        }
        (positions, depth.floor() + grid::SUPPORT as f64)
    }

    fn gridding(&self, client: &Client, cpu: Seconds) -> Outcome<()> {
        if !grid::supported::<f32>(client) {
            return Err("the device cannot add to f32 atomically".into());
        }
        let (positions, planes) = self.positions();
        let order = grid::order(&positions, self.size);
        let positions: Vec<Position> = order.iter().map(|&i| positions[i]).collect();
        let visibilities: Vec<Complex<f32>> = order.iter().map(|&i| self.visibilities[i]).collect();
        let cells = self.size * self.size;
        let count = visibilities.len() as f64;
        println!(
            "{count:.1e} visibilities, {0} × {0} cells, one plane:\n",
            self.size
        );
        println!("| Visibilities per workgroup | Gridding | Degridding |");
        println!("|---|---|---|");

        let source = upload(client, &visibilities);
        let target = client.empty(size_of_val(&visibilities[..]));
        let grid = upload(client, &vec![Complex::<f32>::default(); cells]);
        let samples = Samples::new(client, &positions, self.size, 1024);
        samples.grid::<f32>(client, &source, &grid);
        samples.degrid::<f32>(client, &grid, &target);
        // Degridding is the adjoint of gridding, so both products are the power of the grid.
        let gridded: Vec<Complex<f32>> = download(client, grid.clone())?;
        let power = product(&gridded, &gridded);
        let degridded: Vec<Complex<f32>> = download(client, target.clone())?;
        let error = (product(&visibilities, &degridded) / power - 1.0).abs();
        check(error)?;
        let mut best = [f64::INFINITY; 2];
        for chunk in [256, 1024, 4096] {
            let samples = Samples::new(client, &positions, self.size, chunk);
            let forward = time(client, &[&grid], || {
                samples.grid::<f32>(client, &source, &grid);
            })?;
            let back = time(client, &[&target], || {
                samples.degrid::<f32>(client, &grid, &target);
            })?;
            println!(
                "| {chunk} | {:.0} million/s | {:.0} million/s |",
                1e-6 * count / forward,
                1e-6 * count / back
            );
            best = [best[0].min(forward), best[1].min(back)];
        }

        let fft = Fft::new::<f32>(client, self.size)?;
        let scratch = client.empty(cells * size_of::<Complex<f32>>());
        let transform = time(client, &[&grid], || fft.run::<f32>(client, &grid, &scratch))?;
        let threads = std::thread::available_parallelism()?;
        println!(
            "\nEstimate for a {0} × {0} image with {planes} w-planes. It leaves out sorting, copies \
             and corrections:\n",
            self.geometry.size[0]
        );
        println!("| | GPU | Of this, transforms | ducc, {threads} threads | Speed-up |");
        println!("|---|---|---|---|---|");
        for (name, sampling, cpu) in [
            ("Gridding", best[0], cpu[0]),
            ("Degridding", best[1], cpu[1]),
        ] {
            let transforms = planes * transform;
            let gpu = transforms + grid::SUPPORT as f64 * sampling;
            println!(
                "| {name} | {gpu:.2} s | {:.0} % | {cpu:.2} s | {:.1} |",
                100.0 * transforms / gpu,
                cpu / gpu
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use rustfft::FftPlanner;

    use super::*;

    fn relative_error(actual: &[Complex<f64>], expected: &[Complex<f64>]) -> f64 {
        let difference: f64 = actual
            .iter()
            .zip(expected)
            .map(|(a, b)| (a - b).norm_sqr())
            .sum();
        let power: f64 = expected.iter().map(Complex::norm_sqr).sum();
        (difference / power).sqrt()
    }

    fn device() -> Client {
        Device::enumerate_all().first().expect("a device").client()
    }

    fn check_transform<F: Real>(size: usize, tolerance: f64) {
        let client = device();
        if !client.properties().supports_type(F::elem_type_native()) {
            return;
        }
        let input = random::<F>(size * size);
        let fft = Fft::new::<F>(&client, size).unwrap();
        let grid = upload(&client, &input);
        let scratch = client.empty(size_of_val(&input[..]));
        fft.run::<F>(&client, &grid, &scratch);
        let output: Vec<[F; 2]> = download(&client, grid).unwrap();
        let wide = |values: &[[F; 2]]| -> Vec<Complex<f64>> {
            values
                .iter()
                .map(|z| Complex::new(z[0].widen(), z[1].widen()))
                .collect()
        };

        let mut expected = wide(&input);
        let plan = FftPlanner::new().plan_fft_forward(size);
        for _ in 0..2 {
            plan.process(&mut expected);
            expected = (0..size * size)
                .map(|i| expected[i % size * size + i / size])
                .collect();
        }
        let error = relative_error(&wide(&output), &expected);
        assert!(error < tolerance, "{} {size}: {error:e}", F::NAME);
    }

    #[test]
    fn transforms_match_rustfft() {
        for size in [36, 90, 256, 770, 1024, 1248, 1540, 2002] {
            check_transform::<f32>(size, 1e-6);
            check_transform::<f64>(size, 1e-14);
        }
    }

    #[test]
    fn sampled_error_finds_wrong_cells() {
        let input = random::<f64>(64);
        assert!(fft::error(&input, &input, 8) > 0.1);
    }

    #[test]
    fn gridding_matches_the_reference() {
        let client = device();
        let size = 96;
        let count = 5000;
        let positions: Vec<Position> = random_phasors(count, 3)
            .iter()
            .enumerate()
            .map(|(i, z)| Position {
                u: 60.0 * z.re * z.im,
                v: 48.0 * z.im,
                w: (i as f32 / count as f32) * 2.0 - 1.0,
            })
            .collect();
        let order = grid::order(&positions, size);
        let positions: Vec<Position> = order.iter().map(|&i| positions[i]).collect();
        let visibilities: Vec<Complex<f32>> = random::<f32>(count)
            .iter()
            .map(|&[re, im]| Complex::new(re, im))
            .collect();
        let expected = grid::reference(&positions, &visibilities, size);
        for chunk in [16, 100_000] {
            let samples = Samples::new(&client, &positions, size, chunk);
            let source = upload(&client, &visibilities);
            let grid = upload(&client, &vec![Complex::<f32>::default(); size * size]);
            let target = client.empty(size_of_val(&visibilities[..]));
            samples.grid::<f32>(&client, &source, &grid);
            samples.degrid::<f32>(&client, &grid, &target);
            let grid: Vec<Complex<f32>> = download(&client, grid).unwrap();
            let target: Vec<Complex<f32>> = download(&client, target).unwrap();
            let widen = |z: &Complex<f32>| Complex::new(f64::from(z.re), f64::from(z.im));
            let gridded: Vec<Complex<f64>> = grid.iter().map(widen).collect();
            let error = relative_error(&gridded, &expected);
            assert!(error < 1e-5, "gridding: {error:e}");

            // Degridding is the adjoint, so both products are the power of the grid.
            let power = product(&grid, &grid);
            let error = product(&visibilities, &target) / power - 1.0;
            assert!(error.abs() < 1e-5, "degridding: {error:e}");
        }
    }
}
