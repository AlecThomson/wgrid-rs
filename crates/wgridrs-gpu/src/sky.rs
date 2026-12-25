//! What depends on the direction of a pixel: the w-screen, and the correction of the image.
//!
//! Single precision does not suffice for the phase of the screen, so this needs a device with
//! double precision.

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::arithmetic::phasor;
use crate::device::{Device, Real, UNITS, group, to_u32, workgroups};

/// Number of Taylor terms for sines and cosines in double precision.
const TERMS: usize = <f64 as Real>::PRECISION.terms;

/// Directions of the pixels and the factors that correct them.
#[derive(Debug, Clone, Copy)]
pub struct Sky<'a> {
    /// Direction cosines of the image rows and columns.
    pub directions: [&'a [f64]; 2],
    /// Factors to multiply the image rows and columns by.
    pub factors: [&'a [f64]; 2],
    /// Multiples of the direction cosines that are added to `n − 1`.
    pub tilt: [f64; 2],
    /// Constant that is added to `n − 1`.
    pub shift: f64,
    /// Whether to divide the image by `n`.
    pub divide_by_n: bool,
    /// The kernel along w as a sum of cosines, by which to divide the image. Each is a frequency in
    /// turns per unit of the tilted and shifted `n − 1`, and an amplitude.
    pub cosines: &'a [[f64; 2]],
}

/// A [`Sky`] on the device.
#[derive(Debug)]
pub struct SkyBuffers {
    size: [usize; 2],
    directions: [Handle; 2],
    factors: [Handle; 2],
    /// Tilt and shift.
    plane: Handle,
    divide_by_n: bool,
    cosines: Handle,
    terms: usize,
}

impl SkyBuffers {
    /// Copies the description to a device, if this has double precision.
    ///
    /// # Panics
    ///
    /// Panics if the numbers of directions and factors differ.
    #[must_use]
    pub fn new(device: &Device, sky: &Sky<'_>) -> Option<Self> {
        let size = sky.directions.map(<[f64]>::len);
        assert_eq!(size, sky.factors.map(<[f64]>::len), "number of factors");
        // A buffer cannot be empty.
        let mut cosines = sky.cosines.to_vec();
        cosines.resize(cosines.len().max(1), [0.0; 2]);
        device.supports::<f64>().then(|| Self {
            size,
            directions: sky.directions.map(|values| device.upload(values.to_vec())),
            factors: sky.factors.map(|values| device.upload(values.to_vec())),
            plane: device.upload(vec![sky.tilt[0], sky.tilt[1], sky.shift]),
            divide_by_n: sky.divide_by_n,
            cosines: device.upload(cosines),
            terms: sky.cosines.len(),
        })
    }

    /// Phase of the w-screen and its step from plane to plane, given these in turns per unit of the
    /// tilted and shifted `n − 1`.
    pub(crate) fn screen<T: Real>(&self, device: &Device, phase: [f64; 2]) -> [Handle; 2] {
        let pixels = self.size[0] * self.size[1];
        let [start, step] =
            std::array::from_fn(|_| device.client.empty(pixels * size_of::<T::Turns>()));
        // SAFETY: The buffers have these lengths. The kernel only writes to pixels below their
        // number, whose rows and columns are within the size of the image.
        unsafe {
            turns::launch_unchecked::<f64, T::Turns>(
                &device.client,
                workgroups(pixels.div_ceil(UNITS)),
                CubeDim::new_1d(to_u32(UNITS)),
                BufferArg::from_raw_parts(self.directions[0].clone(), self.size[0]),
                BufferArg::from_raw_parts(self.directions[1].clone(), self.size[1]),
                BufferArg::from_raw_parts(self.plane.clone(), 3),
                BufferArg::from_raw_parts(device.upload(phase.to_vec()), 2),
                BufferArg::from_raw_parts(start.clone(), pixels),
                BufferArg::from_raw_parts(step.clone(), pixels),
                self.size[1],
                pixels,
                T::PRECISION.turn_bits,
            );
        }
        [start, step]
    }

    /// Corrects an image.
    pub(crate) fn correct<T: Real>(&self, device: &Device, image: &Handle) {
        let pixels = self.size[0] * self.size[1];
        // SAFETY: As above.
        unsafe {
            correct::launch_unchecked::<T, f64>(
                &device.client,
                workgroups(pixels.div_ceil(UNITS)),
                CubeDim::new_1d(to_u32(UNITS)),
                BufferArg::from_raw_parts(self.directions[0].clone(), self.size[0]),
                BufferArg::from_raw_parts(self.directions[1].clone(), self.size[1]),
                BufferArg::from_raw_parts(self.factors[0].clone(), self.size[0]),
                BufferArg::from_raw_parts(self.factors[1].clone(), self.size[1]),
                BufferArg::from_raw_parts(self.plane.clone(), 3),
                BufferArg::from_raw_parts(self.cosines.clone(), 2 * self.terms.max(1)),
                BufferArg::from_raw_parts(image.clone(), pixels),
                self.size[1],
                pixels,
                self.terms,
                self.divide_by_n,
            );
        }
    }
}

/// `n − 1` without cancellation near the phase centre. It continues beyond the horizon.
#[cube]
fn n_minus_one<D: Float>(row: D, column: D) -> D {
    let one = D::new(1.0_f32);
    let r2 = row * row + column * column;
    let root = (one - r2).abs().sqrt();
    select(r2 <= one, -r2 / (root + one), -root - one)
}

/// Adds the tilt and shift of the w-planes.
#[cube]
fn tilted<D: Float>(n_minus_one: D, row: D, column: D, plane: &[D]) -> D {
    n_minus_one + plane[0] * row + plane[1] * column + plane[2]
}

/// Rounds the fraction of a number of turns to an integer that wraps around once per turn.
#[cube]
fn fraction<D: Float, I: Int>(turns: D, #[comptime] bits: i32) -> I {
    let scale = D::new(comptime!(2.0_f32.powi(bits)));
    let rounded = turns + D::new(comptime!(0.5_f32.powi(bits + 1)));
    I::cast_from((rounded - rounded.floor()) * scale)
}

#[expect(
    clippy::too_many_arguments,
    reason = "a kernel gets its data as separate arguments"
)]
#[cube(launch_unchecked)]
fn turns<D: Float, I: Int>(
    rows: &[D],
    columns: &[D],
    plane: &[D],
    phase: &[D],
    start: &mut [I],
    step: &mut [I],
    width: usize,
    pixels: usize,
    #[comptime] bits: i32,
) {
    let pixel = group() * UNITS + UNIT_POS as usize;
    if pixel < pixels {
        let (row, column) = (rows[pixel / width], columns[pixel % width]);
        let offset = tilted::<D>(n_minus_one::<D>(row, column), row, column, plane);
        start[pixel] = fraction::<D, I>(phase[0] * offset + D::new(0.5_f32), bits);
        step[pixel] = fraction::<D, I>(phase[1] * offset, bits);
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "a kernel gets its data as separate arguments"
)]
#[cube(launch_unchecked)]
fn correct<F: Float, D: Float>(
    rows: &[D],
    columns: &[D],
    along_rows: &[D],
    along_columns: &[D],
    plane: &[D],
    cosines: &[D],
    image: &mut [F],
    width: usize,
    pixels: usize,
    #[comptime] terms: usize,
    #[comptime] divide_by_n: bool,
) {
    let pixel = group() * UNITS + UNIT_POS as usize;
    if pixel < pixels {
        let (x, y) = (pixel / width, pixel % width);
        let (row, column) = (rows[x], columns[y]);
        let mut factor = along_rows[x] * along_columns[y];
        let from_one = n_minus_one::<D>(row, column);
        if comptime!(terms > 0) {
            let offset = tilted::<D>(from_one, row, column, plane);
            let mut sum = D::new(0.0_f32);
            #[unroll]
            for i in 0..terms {
                let turns = cosines[2 * i] * offset;
                let nearest = (turns + D::new(0.5_f32)).floor();
                let cosine = phasor::<D>(turns - nearest, TERMS).extract(0usize);
                sum += cosines[2 * i + 1] * cosine;
            }
            factor /= sum;
        }
        if comptime!(divide_by_n) {
            let n = from_one + D::new(1.0_f32);
            factor = select(n > D::new(0.0_f32), factor / n, D::new(0.0_f32));
        }
        image[pixel] *= F::cast_from(factor);
    }
}
