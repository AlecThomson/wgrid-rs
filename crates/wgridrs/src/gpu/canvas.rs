//! The grids and images of one transform on a GPU.

use rayon::prelude::*;
use wgridrs_gpu::{Device, Direction, Real as _, Screen, Shape, Sky, SkyBuffers, Stack, Window};

use crate::correct::{Attenuation, Factors, correct};
use crate::layout::{Axis, Layout};
use crate::{Error, Real};

/// Number of planes after which the phase of the w-screen is computed anew.
///
/// In single precision, it is off by up to 2⁻³³ turns per plane.
const SCREEN_PERIOD: usize = 1 << 10;

/// Number of pixels that a thread copies at a time.
const COPY: usize = 1 << 16;

/// Transforms w-planes in ascending order.
///
/// The GPU calculates the w-screen and corrects the images, unless it lacks double precision.
#[derive(Debug)]
pub(super) struct Canvas<'p> {
    layout: &'p Layout,
    attenuation: Attenuation<'p>,
    sky: Option<SkyBuffers>,
    stack: Stack,
    /// The plane that the w-screen starts on.
    start: usize,
}

impl<'p> Canvas<'p> {
    /// Prepares a number of empty images. `occupied` are the grid rows that hold visibilities.
    pub(super) fn to_image<T: Real>(
        device: &Device,
        layout: &'p Layout,
        attenuation: Attenuation<'p>,
        occupied: Window,
        images: usize,
    ) -> Self {
        let sky = sky(device, layout, attenuation);
        let shape = shape(layout, occupied);
        let mut stack = Stack::new::<T::Number>(device, &shape, Direction::ToImage, images, None);
        if matches!(attenuation, Attenuation::Taper(_)) {
            stack.keep_remainders::<T::Number>();
        }
        Self::new::<T>(layout, attenuation, sky, stack)
    }

    /// Prepares the way to visibilities from images that follow one another.
    pub(super) fn to_grid<T: Real>(
        device: &Device,
        layout: &'p Layout,
        attenuation: Attenuation<'p>,
        occupied: Window,
        images: &[T],
    ) -> Self {
        let sky = sky(device, layout, attenuation);
        let images: Vec<Vec<T::Number>> = (images.chunks_exact(pixels(layout)))
            .map(|image| {
                let mut image: Vec<T> = image.par_iter().copied().collect();
                if sky.is_none() {
                    correct(&layout.swapped(), attenuation, &mut image);
                }
                bytemuck::cast_vec(image)
            })
            .collect();
        let shape = shape(layout, occupied);
        let count = images.len();
        let stack = Stack::new::<T::Number>(device, &shape, Direction::ToGrid, count, Some(images));
        if let Some(sky) = &sky {
            stack.correct::<T::Number>(sky);
        }
        Self::new::<T>(layout, attenuation, sky, stack)
    }

    fn new<T: Real>(
        layout: &'p Layout,
        attenuation: Attenuation<'p>,
        sky: Option<SkyBuffers>,
        stack: Stack,
    ) -> Self {
        let mut canvas = Self {
            layout,
            attenuation,
            sky,
            stack,
            start: 0,
        };
        canvas.set_screen::<T>(0);
        canvas
    }

    pub(super) const fn stack(&self) -> &Stack {
        &self.stack
    }

    /// Transforms a plane, in the direction of the canvas.
    pub(super) fn transform<T: Real>(&mut self, plane: usize) {
        if plane >= self.start + SCREEN_PERIOD {
            self.set_screen::<T>(plane);
        }
        self.stack.transform::<T::Number>(plane - self.start);
    }

    /// Corrects the images and copies them to the host, one after the other.
    pub(super) fn finish<T: Real>(self, images: &mut [T]) -> Result<(), Error> {
        if let Some(sky) = &self.sky {
            self.stack.correct::<T::Number>(sky);
        }
        let images = images.chunks_exact_mut(pixels(self.layout));
        for (image, download) in images.zip(self.stack.images::<T::Number>()) {
            download.read(|pixels| {
                (image.par_chunks_mut(COPY))
                    .zip(bytemuck::cast_slice(pixels).par_chunks(COPY))
                    .for_each(|(image, pixels)| image.copy_from_slice(pixels));
            })?;
            if self.sky.is_none() {
                correct(&self.layout.swapped(), self.attenuation, image);
            }
        }
        Ok(())
    }

    /// Makes the w-screen start on a plane.
    fn set_screen<T: Real>(&mut self, plane: usize) {
        self.start = plane;
        let Some(planes) = &self.layout.w_planes else {
            return;
        };
        let phase = [-planes.position(plane), -planes.step];
        if let Some(sky) = &self.sky {
            self.stack.compute_screen::<T::Number>(sky, phase);
        } else {
            let turns = |phase: f64, offset| {
                map_pixels(self.layout, |row, column| {
                    let screen = self.layout.screen(row, column, planes.shift);
                    T::Number::turns(phase * screen + offset)
                })
            };
            self.stack.set_screen::<T::Number>(Screen {
                start: turns(phase[0], 0.5),
                step: turns(phase[1], 0.0),
            });
        }
    }
}

/// Number of pixels of an image.
const fn pixels(layout: &Layout) -> usize {
    layout.rows.pixels * layout.columns.pixels
}

fn shape(layout: &Layout, occupied: Window) -> Shape {
    let window = |axis: &Axis| Window {
        first: axis.transform_index(0),
        count: axis.pixels,
    };
    Shape {
        cells: [layout.rows.cells, layout.columns.cells],
        occupied,
        image: [window(&layout.rows), window(&layout.columns)],
        screened: layout.w_planes.is_some(),
    }
}

/// Computes a value for each pixel from its direction cosines.
fn map_pixels<R: Send>(layout: &Layout, f: impl Fn(f64, f64) -> R + Sync) -> Vec<R> {
    let Layout { rows, columns, .. } = layout;
    let f = &f;
    (0..rows.pixels)
        .into_par_iter()
        .flat_map_iter(|row| {
            let row = rows.direction(row);
            (0..columns.pixels).map(move |column| f(row, columns.direction(column)))
        })
        .collect()
}

/// Describes the image to the GPU, unless it lacks double precision.
fn sky(device: &Device, layout: &Layout, attenuation: Attenuation<'_>) -> Option<SkyBuffers> {
    let axes = [&layout.rows, &layout.columns];
    let directions = axes.map(|axis| {
        let pixels = 0..axis.pixels;
        pixels
            .map(|pixel| axis.direction(pixel))
            .collect::<Vec<_>>()
    });
    let factors = Factors::new(layout, attenuation);
    let planes = layout.w_planes;
    let cosines = (planes.zip(factors.w.as_ref()))
        .map_or_else(Vec::new, |(planes, along_w)| along_w.cosines(planes.step));
    SkyBuffers::new(
        device,
        &Sky {
            directions: directions.each_ref().map(Vec::as_slice),
            factors: [&factors.rows, &factors.columns],
            tilt: axes.map(|axis| axis.tilt),
            shift: planes.map_or(0.0, |planes| planes.shift),
            divide_by_n: layout.divide_by_n,
            cosines: &cosines,
        },
    )
}
