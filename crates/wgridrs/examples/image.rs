//! Predicts the visibilities of one source and images them.

#![expect(clippy::print_stdout, reason = "an example should show its result")]

use wgridrs::{Baselines, Image, Options, degrid, grid, plan};

const SIZE: usize = 512;

fn main() -> Result<(), wgridrs::Error> {
    // Baselines on a spiral, of up to 3 km.
    let uvw: Vec<[f64; 3]> = (0..1000)
        .map(|row| {
            let (sin, cos) = (2.4 * f64::from(row)).sin_cos();
            let length = 3.0 * f64::from(row);
            [length * cos, length * sin, 0.1 * length]
        })
        .collect();
    let frequencies = [1.0e9, 1.1e9, 1.2e9, 1.3e9];

    let pixel_size = (5.0_f64 / 3600.0).to_radians();
    let baselines = Baselines {
        uvw: (&uvw).into(),
        frequencies: (&frequencies).into(),
        ..Baselines::default()
    };
    let geometry = Image {
        size: [SIZE, SIZE],
        pixel_size: [pixel_size, pixel_size],
        ..Image::default()
    };
    let options = Options {
        epsilon: 1e-4,
        ..Options::default()
    };
    let plan = plan(baselines, &geometry, options)?;

    let mut model = vec![0.0_f32; SIZE * SIZE];
    model[300 * SIZE + 200] = 2.0;
    let visibilities = degrid(&plan, &model)?;

    let mut image = grid(&plan, &visibilities)?;
    let scale = 1.0 / visibilities.len() as f32;
    for pixel in &mut image {
        *pixel *= scale;
    }

    println!("Flux at the source: {:.3}", image[300 * SIZE + 200]);
    Ok(())
}
