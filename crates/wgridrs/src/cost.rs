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
use crate::{Real, cpu};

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
    ) -> Self {
        Self {
            pixels: geometry.size,
            reach: std::array::from_fn(|i| extent.uv[i] * geometry.pixel_size[i]),
            extent: *extent,
            curvature: matches!(w_term, WTerm::Correct { .. }).then_some(*curvature),
            lanes: cpu::lanes::<T>(),
            bytes: size_of::<T>(),
            threads: rayon::current_num_threads(),
        }
    }

    fn choice(&self, kernel: &Parameters) -> Choice {
        let cells = grid_size(self.pixels, kernel);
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
        // Transposing the image takes time, so the gain must be clear.
        self.transform_time(cells, 0) < 0.8 * self.transform_time(cells, 1)
    }

    /// Estimated run time in seconds.
    ///
    /// The constants were fitted to timings on a 2.3 GHz Xeon. Only their ratios matter.
    fn time(&self, choice: &Choice) -> f64 {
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
pub(crate) fn grid_size(pixels: [usize; 2], kernel: &Parameters) -> [usize; 2] {
    pixels.map(|pixels| {
        let minimum = pixels as f64 * kernel.oversampling / 2.0;
        2 * smooth_at_least(crate::layout::to_count(minimum) + 1).max(8)
    })
}

/// The kernel with the lowest estimated run time.
///
/// # Panics
///
/// Panics if there are no kernels.
pub(crate) fn cheapest(workload: &Workload, kernels: &[Parameters]) -> Choice {
    kernels
        .iter()
        .map(|kernel| workload.choice(kernel))
        .min_by(|a, b| workload.time(a).total_cmp(&workload.time(b)))
        .expect("at least one kernel reaches the accuracy")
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
