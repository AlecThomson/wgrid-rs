//! Checks that the memory for weight images does not grow with the number of baselines times the raster.
//!
//! This is the only test in the file, because others would allocate at the same time.

use num_complex::Complex32;
use peak_alloc::PeakAlloc;
use wgridrs::{ATerms, Error, Image, Polarisation, raster, weight_image};

#[global_allocator]
static ALLOCATOR: PeakAlloc = PeakAlloc;

#[test]
fn baselines_share_their_sums() -> Result<(), Error> {
    const STATIONS: usize = 64;
    const SETS: usize = 16;
    let image = Image {
        size: [128; 2],
        pixel_size: [1e-4; 2],
        ..Image::default()
    };
    let unit = [
        [Complex32::ONE, Complex32::ZERO],
        [Complex32::ZERO, Complex32::ONE],
    ];
    let stations: Vec<[usize; 2]> = (0..STATIONS)
        .flat_map(|p| (p + 1..STATIONS).map(move |q| [p, q]))
        .collect();
    let rows = SETS * stations.len();
    let area = raster(&image, 0.0)?.pixels();
    let a_terms = ATerms {
        responses: vec![unit; SETS * STATIONS * area].into(),
        set_of_row: (0..rows).map(|row| row / stations.len()).collect(),
        stations_of_row: stations.repeat(SETS).into(),
        stations: STATIONS,
        polarisation: Polarisation::Full,
        ..ATerms::default()
    };
    let weights = vec![1.0; 4 * rows];
    let before = ALLOCATOR.current_usage();
    ALLOCATOR.reset_peak_usage();
    weight_image::<f32>(&image, &a_terms, &weights)?;
    let peak = ALLOCATOR.peak_usage() - before;
    // The rows with their weights are copied, sorted and joined. The rest hardly depends on their number.
    let bound = 4 * rows * size_of::<([usize; 2], [f64; 4])>() + (4 << 20);
    assert!(peak < bound, "{peak} bytes exceed {bound}");
    eprintln!("{peak} of {bound} bytes");
    Ok(())
}
