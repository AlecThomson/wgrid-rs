// Copyright (C) 2019-2026 Max-Planck-Society
// Copyright (C) 2026 Albert M. W. Yau
// Authors: Martin Reinecke, Albert M. W. Yau
// SPDX-License-Identifier: GPL-2.0-or-later
//
// The way of choosing the kernel and grid size follows src/ducc0/wgridder/wgridder_impl.h
// of ducc 0.42.

//! Choice of the kernel and grid size by estimated run time.

use crate::image::{Image, WTerm};
use crate::kernel::Parameters;
use crate::layout::{Curvature, Extent};
use crate::{Device, Error, Real, cpu};

/// The properties of a problem that determine its cost.
#[derive(Debug, Clone)]
pub(crate) struct Workload {
    pixels: [usize; 2],
    /// Largest `|u|` and `|v|` times the pixel size.
    reach: [f64; 2],
    extent: Extent,
    /// Absent if the w-term is neglected.
    curvature: Option<Curvature>,
    lanes: usize,
    bytes: usize,
    threads: usize,
    device: Device,
}

/// A kernel and the grid it needs.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Choice {
    pub(crate) kernel: Parameters,
    /// Number of cells along u and v.
    pub(crate) cells: [usize; 2],
    pub(crate) planes: f64,
}

impl Workload {
    pub(crate) fn new<T: Real>(
        geometry: &Image,
        w_term: WTerm,
        curvature: &Curvature,
        extent: &Extent,
        device: Device,
    ) -> Self {
        Self {
            pixels: geometry.size,
            reach: std::array::from_fn(|i| extent.uv[i] * geometry.pixel_size[i]),
            extent: *extent,
            curvature: matches!(w_term, WTerm::Correct { .. }).then_some(*curvature),
            lanes: cpu::lanes::<T>(),
            bytes: size_of::<T>(),
            threads: rayon::current_num_threads(),
            device,
        }
    }

    fn choice(&self, kernel: &Parameters) -> Choice {
        let cells = grid_size(self.pixels, kernel, self.device);
        let oversampling = (0..2)
            .map(|i| cells[i] as f64 / self.pixels[i] as f64)
            .fold(f64::INFINITY, f64::min);
        let planes = self.curvature.map_or(1.0, |curvature| {
            curvature.planes(self.extent.w, oversampling, kernel.support)
        });
        Choice {
            kernel: *kernel,
            cells,
            planes,
        }
    }

    /// Fraction of the grid rows that hold visibilities, for rows along u or v.
    fn occupancy(&self, axis: usize) -> f64 {
        let sides = if self.curvature.is_some() { 2.0 } else { 1.0 };
        (sides * self.reach[axis]).min(1.0)
    }

    /// Time of the transforms between grids with rows along `axis` and the image.
    fn transform_time(&self, cells: [usize; 2], axis: usize) -> f64 {
        const PER_BYTE: f64 = 1.5e-10;
        let [rows, columns] = [cells[axis] as f64, cells[1 - axis] as f64];
        let lines = self.pixels[1 - axis] as f64;
        PER_BYTE
            * self.bytes as f64
            * rows
            * (self.occupancy(axis) * columns * columns.log2() + lines * rows.log2())
    }

    /// Whether grid rows should run along u rather than v.
    pub(crate) fn prefers_transposed(&self, cells: [usize; 2]) -> bool {
        if self.device != Device::Cpu {
            // A GPU stores the image in the same order as the grid.
            return true;
        }
        // Transposing the image takes time, so the gain must be clear.
        self.transform_time(cells, 0) < 0.8 * self.transform_time(cells, 1)
    }

    /// Estimated run time. Only its ratios matter.
    pub(crate) fn time(&self, choice: &Choice) -> f64 {
        match self.device {
            Device::Cpu => self.cpu_time(choice),
            Device::Gpu(_) => self.gpu_time(choice),
        }
    }

    /// In units of what gridding a visibility costs per cell, which is as much as the transform of a
    /// cell takes on an NVIDIA H100.
    fn gpu_time(&self, choice: &Choice) -> f64 {
        let support = choice.kernel.support;
        let depth = if self.curvature.is_some() { support } else { 1 };
        let samples = self.extent.visibilities as f64 * (depth * support * support) as f64;
        let cells = choice.cells[0] as f64 * choice.cells[1] as f64;
        choice.planes.mul_add(cells, samples)
    }

    /// The same for a number of subgrids with `size` cells along each axis.
    pub(crate) fn subgrid_time(
        &self,
        cells: [usize; 2],
        layers: usize,
        size: usize,
        subgrids: usize,
    ) -> f64 {
        match self.device {
            Device::Cpu => self.cpu_subgrid_time(cells, layers, size, subgrids),
            Device::Gpu(_) => self.gpu_subgrid_time(cells, layers, size, subgrids),
        }
    }

    /// In the units of [`Self::cpu_time`]. The constants were fitted to timings on a 2.1 GHz Xeon, with AVX-512
    /// and with AVX2.
    fn cpu_subgrid_time(
        &self,
        cells: [usize; 2],
        layers: usize,
        size: usize,
        subgrids: usize,
    ) -> f64 {
        const PER_VISIBILITY: f64 = 7.0e-8;
        /// For a visibility and a vector of pixels. Phasors take longer in double precision.
        const PER_VECTOR: [f64; 2] = [6.3e-9, 8.6e-9];
        /// For a byte of a real number in each pixel, to transform a subgrid and to add it to the grid.
        const PER_BYTE: f64 = 1.0e-9;
        let per_vector = PER_VECTOR[usize::from(self.bytes == size_of::<f64>())];
        let vectors = size * size.div_ceil(self.lanes);
        let visibilities =
            self.extent.visibilities as f64 * (PER_VISIBILITY + per_vector * vectors as f64);
        let transforms = PER_BYTE * (subgrids * size * size * self.bytes) as f64;
        // The grid is stored along u.
        let layers = layers as f64 * self.transform_time(cells, 0);
        (visibilities + transforms + layers) / self.threads as f64
    }

    /// In the units of [`Self::gpu_time`].
    fn gpu_subgrid_time(
        &self,
        cells: [usize; 2],
        layers: usize,
        size: usize,
        subgrids: usize,
    ) -> f64 {
        /// For a visibility and a pixel of its subgrid, estimated from the number of operations.
        const PER_PIXEL: f64 = 0.025;
        /// For a pixel of a subgrid and a cell of a row or column, from timings on an NVIDIA H100.
        const PER_TERM: f64 = 0.08;
        let size = size as f64;
        let pixels = self.extent.visibilities as f64 * size.powi(2);
        let terms = subgrids as f64 * size.powi(3);
        let transforms = layers as f64 * cells[0] as f64 * cells[1] as f64;
        PER_PIXEL.mul_add(pixels, PER_TERM.mul_add(terms, transforms))
    }

    /// The constants were fitted to timings on a 2.3 GHz Xeon. Only their ratios matter.
    fn cpu_time(&self, choice: &Choice) -> f64 {
        const PER_VISIBILITY: f64 = 4.0e-8;
        const PER_VECTOR: f64 = 1.0e-9;
        let support = choice.kernel.support;
        let depth = if self.curvature.is_some() { support } else { 1 };
        let vectors = depth * support * (2 * support).div_ceil(self.lanes);
        let gridding =
            self.extent.visibilities as f64 * (PER_VISIBILITY + PER_VECTOR * vectors as f64);
        let transform =
            (self.transform_time(choice.cells, 0)).min(self.transform_time(choice.cells, 1));
        (gridding + choice.planes * transform) / self.threads as f64
    }
}

/// Number of cells along u and v that `kernel` needs for an image.
pub(crate) fn grid_size(pixels: [usize; 2], kernel: &Parameters, device: Device) -> [usize; 2] {
    pixels.map(|pixels| {
        let minimum = pixels as f64 * kernel.oversampling / 2.0;
        device.cells_at_least(2 * (crate::layout::to_count(minimum) + 1))
    })
}

/// The kernel with the lowest estimated run time among those that `check` accepts.
///
/// # Errors
///
/// Fails if `check` accepts none.
///
/// # Panics
///
/// Panics if there are no kernels.
pub(crate) fn cheapest(
    workload: &Workload,
    kernels: &[Parameters],
    check: impl Fn(&Choice) -> Result<(), Error>,
) -> Result<Choice, Error> {
    let mut choices: Vec<_> = (kernels.iter())
        .map(|kernel| workload.choice(kernel))
        .collect();
    choices.sort_by(|a, b| workload.time(a).total_cmp(&workload.time(b)));
    let mut results = choices
        .into_iter()
        .map(|choice| check(&choice).map(|()| choice));
    let first = results
        .next()
        .expect("at least one kernel reaches the accuracy");
    first.or_else(|error| results.find_map(Result::ok).ok_or(error))
}

/// Smallest number that is not below `n` and has no prime factors above 11.
pub(crate) fn smooth_at_least(mut n: usize) -> usize {
    let is_smooth = |n: usize| {
        let rest = [2, 3, 5, 7, 11].iter().fold(n, |mut rest, factor| {
            while rest % factor == 0 {
                rest /= factor;
            }
            rest
        });
        rest == 1
    };
    while !is_smooth(n) {
        n += 1;
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_smooth_numbers() {
        assert_eq!(smooth_at_least(1), 1);
        assert_eq!(smooth_at_least(13), 14);
        assert_eq!(smooth_at_least(97), 98);
        assert_eq!(smooth_at_least(4097), 4116);
    }
}
