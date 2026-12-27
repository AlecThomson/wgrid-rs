// Copyright (C) 2019-2026 Max-Planck-Society
// Copyright (C) 2026 Albert M. W. Yau
// Authors: Martin Reinecke, Albert M. W. Yau
// SPDX-License-Identifier: GPL-2.0-or-later
//
// The tilt, shift and spacing of the w-planes follow src/ducc0/wgridder/wgridder_impl.h
// of ducc 0.42.

//! Mapping from visibilities and pixels to the uv-grid and the w-planes.

use crate::baselines::{Coordinates, SPEED_OF_LIGHT};
use crate::image::{Image, WTerm, n_minus_one};

/// Largest number of cells along an axis, and of w-planes.
///
/// Both are indexed by `i32`. The margin covers tiles and tilted w-planes.
pub(crate) const MAX_CELLS: f64 = (i32::MAX / 4) as f64;

/// One axis of the uv-grid together with the image axis it transforms to.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Axis {
    /// Index of the coordinate, 0 for `(u, l)` and 1 for `(v, m)`.
    pub(crate) coordinate: usize,
    /// Number of grid cells.
    pub(crate) cells: usize,
    /// Number of image pixels.
    pub(crate) pixels: usize,
    pub(crate) pixel_size: f64,
    /// Direction cosine of the image centre.
    pub(crate) centre: f64,
    /// Multiple of w that is added to the coordinate.
    ///
    /// For an image away from the phase centre, tilting the w-planes to be tangential to the
    /// sky at its centre reduces their number.
    pub(crate) tilt: f64,
}

impl Axis {
    /// Direction cosine of a pixel.
    #[inline(always)]
    pub(crate) fn direction(&self, pixel: usize) -> f64 {
        self.centre + (pixel as f64 - (self.pixels / 2) as f64) * self.pixel_size
    }

    /// Distance of a pixel from the image centre, in units of the grid's extent.
    #[inline(always)]
    pub(crate) fn offset(&self, pixel: usize) -> f64 {
        (pixel as f64 - (self.pixels / 2) as f64) / self.cells as f64
    }

    /// Index of a pixel in the transform of the grid, whose origin is the image centre.
    #[inline(always)]
    pub(crate) const fn transform_index(&self, pixel: usize) -> usize {
        let half = self.pixels / 2;
        if pixel < half {
            self.cells - half + pixel
        } else {
            pixel - half
        }
    }
}

/// Position of the w-planes in wavelengths.
#[derive(Debug, Clone, Copy)]
pub(crate) struct WPlanes {
    pub(crate) first: f64,
    pub(crate) step: f64,
    pub(crate) count: usize,
    /// Added to `n − 1` to centre its range on zero, which allows the widest steps.
    pub(crate) shift: f64,
}

impl WPlanes {
    /// Planes around the middle of a range of w.
    fn centred([low, high]: [f64; 2], step: f64, count: usize, shift: f64) -> Self {
        Self {
            first: f64::midpoint(low, high) - 0.5 * (count as f64 - 1.0) * step,
            step,
            count,
            shift,
        }
    }

    pub(crate) fn position(&self, plane: usize) -> f64 {
        plane as f64 * self.step + self.first
    }
}

/// Range of `n − 1` over the image, after tilting.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Curvature {
    tilt: [f64; 2],
    low: f64,
    high: f64,
}

impl Curvature {
    pub(crate) fn new(geometry: &Image) -> Self {
        let centre = geometry.centre;
        let half: [f64; 2] =
            std::array::from_fn(|i| 0.5 * geometry.size[i] as f64 * geometry.pixel_size[i]);
        let extreme: [f64; 2] = std::array::from_fn(|i| centre[i].abs() + half[i]);
        let above_horizon = extreme[0].hypot(extreme[1]) < 1.0;
        let tilt = if above_horizon {
            centre.map(|c| c / (n_minus_one(centre) + 1.0))
        } else {
            [0.0; 2]
        };
        // The extrema lie on the corners, or where the gradient vanishes. That is the image
        // centre with tilt and the phase centre without.
        let candidates: [[f64; 3]; 2] = std::array::from_fn(|i| {
            let (low, high) = (centre[i] - half[i], centre[i] + half[i]);
            let turning = if above_horizon {
                centre[i]
            } else {
                0.0_f64.clamp(low, high)
            };
            [low, turning, high]
        });
        let (mut low, mut high) = (f64::INFINITY, f64::NEG_INFINITY);
        for l in candidates[0] {
            for m in candidates[1] {
                let value = n_minus_one([l, m]) + tilt[0] * l + tilt[1] * m;
                low = low.min(value);
                high = high.max(value);
            }
        }
        Self { tilt, low, high }
    }

    /// Multiples of w that are added to u and v.
    pub(crate) const fn tilt(&self) -> [f64; 2] {
        self.tilt
    }

    /// Distance between w-planes that keeps the image within the accurate part of the kernel's
    /// transform.
    fn step(&self, oversampling: f64) -> f64 {
        let half_range = 0.5 * (self.high - self.low);
        0.5 / (oversampling * half_range.max(f64::MIN_POSITIVE))
    }

    /// Number of planes for visibilities with `|w|` in `extent`.
    pub(crate) fn planes(&self, [low, high]: [f64; 2], oversampling: f64, support: usize) -> f64 {
        ((high - low) / self.step(oversampling)).floor() + support as f64
    }
}

/// Everything that maps the problem to the uv-grid.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Layout {
    /// The axis that varies slowly on the grid and fast in the image.
    pub(crate) rows: Axis,
    /// The axis that varies fast on the grid and slowly in the image.
    pub(crate) columns: Axis,
    /// The w-planes, if the w-term is corrected.
    pub(crate) w_planes: Option<WPlanes>,
    pub(crate) divide_by_n: bool,
    pub(crate) support: usize,
}

/// Coordinates of a row of visibilities, scaled so that multiplying by `frequency / c` gives
/// grid cells and w-planes.
#[derive(Debug, Clone, Copy)]
pub(crate) struct RowFrame {
    /// Along grid rows, along grid columns, and w.
    cells: [f64; 3],
    /// Phase of the image centre in turns.
    phase: f64,
    /// Whether the conjugate visibility is gridded at the negated coordinate.
    pub(crate) conjugate: bool,
}

/// Where a visibility falls on the grid.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Placement {
    /// First cell or plane under the kernel, along the axes of [`RowFrame`].
    ///
    /// Cells are not wrapped to the grid, which keeps them monotonic in frequency.
    pub(crate) first: [i32; 3],
    /// Coordinate at which to evaluate the kernel's polynomials.
    pub(crate) local: [f64; 3],
}

#[cfg(feature = "gpu")]
impl RowFrame {
    /// Position in grid cells and multiples of the distance between w-planes, from the origin of the
    /// uvw-space.
    pub(crate) fn position(&self, frequency: f64) -> [f64; 3] {
        self.cells.map(|x| x * (frequency / SPEED_OF_LIGHT))
    }
}

impl Layout {
    pub(crate) fn new(
        geometry: &Image,
        w_term: WTerm,
        curvature: &Curvature,
        w_extent: [f64; 2],
        [cells_u, cells_v]: [usize; 2],
        support: usize,
        transposed: bool,
    ) -> Self {
        let axis = |i: usize, cells| Axis {
            coordinate: i,
            cells,
            pixels: geometry.size[i],
            pixel_size: geometry.pixel_size[i],
            centre: geometry.centre[i],
            tilt: match w_term {
                WTerm::Neglect => 0.0,
                WTerm::Correct { .. } => curvature.tilt[i],
            },
        };
        let (u, v) = (axis(0, cells_u), axis(1, cells_v));
        let ratio = |axis: &Axis| axis.cells as f64 / axis.pixels as f64;
        let oversampling = ratio(&u).min(ratio(&v));
        let (w_planes, divide_by_n) = match w_term {
            WTerm::Neglect => (None, false),
            WTerm::Correct { divide_by_n } => {
                let step = curvature.step(oversampling);
                let count = curvature.planes(w_extent, oversampling, support);
                let shift = -0.5 * (curvature.low + curvature.high);
                let planes = WPlanes::centred(w_extent, step, to_count(count), shift);
                (Some(planes), divide_by_n)
            }
        };
        let (rows, columns) = if transposed { (u, v) } else { (v, u) };
        Self {
            rows,
            columns,
            w_planes,
            divide_by_n,
            support,
        }
    }

    /// The layout with `count` w-planes, each in the middle of an equal part of a range of w.
    #[cfg(feature = "gpu")]
    pub(crate) fn layered(&self, w_extent: [f64; 2], count: usize) -> Self {
        let layers = self.w_planes.map(|planes| {
            let step = (w_extent[1] - w_extent[0]) / count as f64;
            // Without a range, any step will do.
            let step = if step > 0.0 { step } else { planes.step };
            WPlanes::centred(w_extent, step, count, planes.shift)
        });
        Self {
            w_planes: layers,
            ..*self
        }
    }

    /// The layout with the roles of rows and columns exchanged.
    #[cfg(feature = "gpu")]
    pub(crate) const fn swapped(&self) -> Self {
        Self {
            rows: self.columns,
            columns: self.rows,
            ..*self
        }
    }

    /// Whether the image is stored with `l` varying fastest during the calculation.
    pub(crate) const fn is_transposed(&self) -> bool {
        self.rows.coordinate == 0
    }

    /// Number of grids to transform.
    pub(crate) fn plane_count(&self) -> usize {
        self.w_planes.map_or(1, |planes| planes.count)
    }

    /// Number of planes that each visibility contributes to.
    pub(crate) const fn depth(&self) -> usize {
        if self.w_planes.is_some() {
            self.support
        } else {
            1
        }
    }

    /// `n − 1` at a pixel, tilted and shifted like the w-planes.
    #[inline(always)]
    pub(crate) fn screen(&self, row: f64, column: f64, shift: f64) -> f64 {
        n_minus_one([row, column]) + self.rows.tilt * row + self.columns.tilt * column + shift
    }

    /// Moves a row of visibilities to the half of the uvw-space that is gridded.
    ///
    /// The image is real, so a visibility may be replaced by its conjugate at the negated
    /// coordinate. This is the only place that does so. With the w-term, `w ≥ 0` halves the
    /// number of w-planes. Without it, a positive row coordinate halves the occupied grid rows.
    #[inline(always)]
    pub(crate) fn frame(&self, uvw: [f64; 3]) -> RowFrame {
        let w = if self.w_planes.is_some() { uvw[2] } else { 0.0 };
        let row = uvw[self.rows.coordinate] + self.rows.tilt * w;
        let column = uvw[self.columns.coordinate] + self.columns.tilt * w;
        let conjugate = if self.w_planes.is_some() {
            w < 0.0
        } else {
            row < 0.0
        };
        let sign = if conjugate { -1.0 } else { 1.0 };
        let (w_scale, w_shift) = self
            .w_planes
            .map_or((0.0, 0.0), |planes| (planes.step.recip(), planes.shift));
        RowFrame {
            cells: [
                sign * row * self.rows.pixel_size * self.rows.cells as f64,
                sign * column * self.columns.pixel_size * self.columns.cells as f64,
                sign * w * w_scale,
            ],
            phase: sign * (row * self.rows.centre + column * self.columns.centre + w * w_shift),
            conjugate,
        }
    }

    /// Whether visibilities need a phase shift before gridding.
    pub(crate) fn has_phase(&self) -> bool {
        let shift = self.w_planes.map_or(0.0, |planes| planes.shift);
        [self.rows.centre, self.columns.centre, shift]
            .iter()
            .any(|&x| x != 0.0)
    }

    /// Phase shift of a visibility in turns.
    #[inline(always)]
    pub(crate) fn phase(frame: &RowFrame, frequency: f64) -> f64 {
        frame.phase * (frequency / SPEED_OF_LIGHT)
    }

    /// Finds the cells and planes under the kernel of a visibility.
    #[inline(always)]
    pub(crate) fn place(&self, frame: &RowFrame, frequency: f64) -> Placement {
        let scale = frequency / SPEED_OF_LIGHT;
        let half = 0.5 * self.support as f64;
        let mut first = [0; 3];
        let mut local = [0.0; 3];
        for axis in 0..2 {
            let start = frame.cells[axis] * scale - half;
            first[axis] = to_index(start.ceil());
            local[axis] = 2.0 * (f64::from(first[axis]) - start) - 1.0;
        }
        if let Some(planes) = &self.w_planes {
            let start = frame.cells[2] * scale - planes.first / planes.step - half;
            // Rounding can move the extreme visibilities out of range.
            let last = to_index((planes.count - self.support) as f64);
            first[2] = to_index(start.ceil()).clamp(0, last);
            local[2] = 2.0 * (f64::from(first[2]) - start) - 1.0;
        }
        Placement { first, local }
    }
}

/// Coordinates in wavelengths that enclose all selected visibilities.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Extent {
    /// Number of visibilities.
    pub(crate) visibilities: usize,
    /// Largest `|u|` and `|v|`.
    pub(crate) uv: [f64; 2],
    /// Smallest and largest `|w|`.
    pub(crate) w: [f64; 2],
}

impl Extent {
    pub(crate) const EMPTY: Self = Self {
        visibilities: 0,
        uv: [0.0; 2],
        w: [f64::INFINITY, 0.0],
    };

    pub(crate) fn merge(self, other: Self) -> Self {
        Self {
            visibilities: self.visibilities + other.visibilities,
            uv: std::array::from_fn(|i| self.uv[i].max(other.uv[i])),
            w: [self.w[0].min(other.w[0]), self.w[1].max(other.w[1])],
        }
    }

    /// Extent of the visibilities of `row` whose channels satisfy `selected`.
    pub(crate) fn of_row(
        baselines: &Coordinates<'_>,
        row: usize,
        selected: impl Fn(usize) -> bool,
    ) -> Self {
        let frequencies = baselines.band(baselines.band_of_row(row));
        let mut channels = (0..frequencies.len()).filter(|&channel| selected(channel));
        let Some(first) = channels.next() else {
            return Self::EMPTY;
        };
        let (count, last) = channels.fold((1, first), |(count, _), channel| (count + 1, channel));
        // Frequencies are sorted, but maybe in descending order.
        let (first, last) = (frequencies[first], frequencies[last]);
        let (lowest, highest) = (first.min(last), first.max(last));
        let [u, v, w] = baselines.uvw(row).map(|x| x.abs() / SPEED_OF_LIGHT);
        Self {
            visibilities: count,
            uv: [u * highest, v * highest],
            w: [w * lowest, w * highest],
        }
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "plans reject coordinates beyond the range of i32"
)]
#[inline(always)]
const fn to_index(x: f64) -> i32 {
    x as i32
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "plans reject counts beyond the range of i32, and they are positive"
)]
pub(crate) const fn to_count(x: f64) -> usize {
    x as usize
}
