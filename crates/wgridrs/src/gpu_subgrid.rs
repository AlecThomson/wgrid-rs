//! Prototype of A-terms on GPUs. It is not part of the library's interface.
//!
//! Each baseline and interval is divided into patches of the uv-grid that fit into a small subgrid.
//! `wgridrs-gpu` computes the coarse image of a subgrid directly from its visibilities, multiplies it by
//! the A-terms and transforms it. A subgrid also absorbs a range of w, so that the main grid needs
//! fewer w-planes, called layers here.

use std::collections::VecDeque;
use std::ops::Range;

use num_complex::Complex;
use rayon::prelude::*;
use wgridrs_gpu::{
    Device, Direction, Download, Raster, Real as _, Shape, Sky, SkyBuffers, Stack, Subgrid,
    SubgridSamples, Subgridder, Window,
};

use crate::baselines::SPEED_OF_LIGHT;
use crate::cpu::subgrid::{RowATerms, Taper, direction, spread};
use crate::index::Span;
use crate::layout::{Axis, Layout, RowFrame, WPlanes};
use crate::real::convert;
use crate::shared::Chunks;
use crate::visibilities::{OUTPUT_CHUNK, Visibilities};
use crate::{Error, Plan, Real};

/// Number of pixels of all subgrids that are worked on at a time.
const BATCH_PIXELS: usize = 1 << 25;

/// Number of visibilities that are worked on at a time, unless one subgrid has more.
const BATCH: usize = 1 << 22;

/// Number of batches that may be on their way back while the GPU goes on.
const PENDING: usize = 2;

/// Largest distance of a visibility from its layer, relative to that between layers.
const REACH: f64 = 0.75;

/// Responses of the two feeds of every station.
#[derive(Debug, Clone, Copy)]
pub struct ATerms<'a, T> {
    /// Interval and stations of each row.
    pub rows: &'a [RowATerms],
    /// Number of stations.
    pub stations: usize,
    /// What [`respond`] returns.
    pub responses: &'a [[Complex<T>; 2]],
    /// Number of grid cells by which a pair of responses extends a visibility on each side.
    pub support: usize,
}

/// Evaluates `(slot, station, [l, m])` for the pixels of a coarse image with `size` pixels along each
/// axis. This extends beyond the image.
pub fn respond<T: Real>(
    plan: &Plan<'_, T>,
    [slots, stations]: [usize; 2],
    size: usize,
    response: impl Fn(usize, usize, [f64; 2]) -> [Complex<f64>; 2] + Sync,
) -> Vec<[Complex<T>; 2]> {
    let Some((_, visibilities, _)) = plan.gpu_parts() else {
        return Vec::new();
    };
    let Layout { rows, columns, .. } = visibilities.layout;
    let mut responses = vec![[Complex::ZERO; 2]; slots * stations * size * size];
    responses
        .par_chunks_exact_mut(size * size)
        .enumerate()
        .for_each(|(i, responses)| {
            for (pixel, value) in responses.iter_mut().enumerate() {
                let x = [pixel / size, pixel % size].map(|i| i as f64 / size as f64 - 0.5);
                let mut position = [0.0; 2];
                position[rows.coordinate] = direction(rows, x[0]);
                position[columns.coordinate] = direction(columns, x[1]);
                *value = response(i / stations, i % stations, position).map(convert);
            }
        });
    responses
}

/// Visibilities that share a subgrid.
#[derive(Debug)]
struct Patch {
    layer: usize,
    /// Cell at the centre, not wrapped to the grid.
    centre: [i32; 2],
    /// Indices of the responses.
    responses: [u32; 2],
    spans: Vec<Span>,
}

impl Patch {
    fn count(&self) -> usize {
        self.spans.iter().map(|span| span.count as usize).sum()
    }
}

/// Rows of one baseline that share their A-terms.
struct Track<'p> {
    rows: Vec<(RowFrame, &'p [Span])>,
    frequencies: &'p [f64],
    responses: [u32; 2],
}

/// The limits of a patch.
struct Limits {
    /// Largest extent in cells.
    cells: f64,
    layers: Layers,
}

/// Positions of the layers, in units of the w-planes of the layout.
#[derive(Debug, Clone, Copy)]
struct Layers {
    /// Position of the first w-plane, which is where the units start.
    origin: f64,
    first: f64,
    step: f64,
    count: usize,
}

impl Layers {
    fn new(layout: &Layout, height: f64) -> Self {
        layout.w_planes.map_or(
            Self {
                origin: 0.0,
                first: 0.0,
                step: 1.0,
                count: 1,
            },
            |planes| {
                let range = (planes.count + 1 - layout.support) as f64;
                let count = crate::layout::to_count((range / height).ceil()).max(1);
                Self {
                    origin: planes.first / planes.step,
                    first: 0.5 * (planes.count - 1) as f64 - 0.5 * (count - 1) as f64 * height,
                    step: height,
                    count,
                }
            },
        )
    }

    fn position(&self, layer: usize) -> f64 {
        self.first + layer as f64 * self.step
    }

    /// The layer for a range of w, if there is one.
    fn find(&self, [low, high]: [f64; 2]) -> Option<usize> {
        let middle = f64::midpoint(low, high);
        let nearest = ((middle - self.first) / self.step).round().max(0.0);
        let layer = crate::layout::to_count(nearest).min(self.count - 1);
        let position = self.position(layer);
        let distance = (position - low).max(high - position);
        (distance <= REACH * self.step).then_some(layer)
    }
}

/// A [`Plan`] with everything needed to grid with A-terms.
#[derive(Debug)]
pub struct GpuSubgridPlan<'p, T> {
    device: &'p Device,
    visibilities: Visibilities<'p, T>,
    layers: Layers,
    size: usize,
    margin: usize,
    taper: Taper,
    subgridder: Subgridder,
    patches: Vec<Patch>,
}

impl<'p, T: Real> GpuSubgridPlan<'p, T> {
    /// Prepares subgrids with `size` cells along each axis, and layers that are `height` w-planes apart.
    ///
    /// Returns nothing if the plan has no visibilities or is not for a GPU.
    ///
    /// # Errors
    ///
    /// Fails if the size leaves no room for visibilities.
    ///
    /// # Panics
    ///
    /// Panics if the number of A-term rows does not match the plan.
    pub fn new(
        plan: &'p Plan<'_, T>,
        a_terms: &ATerms<'_, T>,
        size: usize,
        height: f64,
        epsilon: f64,
    ) -> Result<Option<Self>, Error> {
        let Some((device, visibilities, index)) = plan.gpu_parts() else {
            return Ok(None);
        };
        let layout = visibilities.layout;
        assert_eq!(
            a_terms.rows.len(),
            visibilities.baselines.rows(),
            "A-term rows"
        );
        let layers = Layers::new(layout, height);
        let taper = Taper::new(layout, epsilon);
        let screen = |[row, column]: [f64; 2]| {
            layout.w_planes.map_or(0.0, |planes| {
                let position = [
                    direction(&layout.rows, row),
                    direction(&layout.columns, column),
                ];
                -planes.step * layout.screen(position[0], position[1], planes.shift)
            })
        };
        let spread = spread(
            |x| {
                <f64 as crate::real::Internal>::phasor(REACH * layers.step * screen(x))
                    * taper.evaluate(x[0])
                    * taper.evaluate(x[1])
            },
            0.5 * epsilon * taper.evaluate(taper.edge),
        );
        let margin = spread + a_terms.support;
        if 2 * margin + 2 > size {
            return Err(Error::TooLarge("margins of the subgrids"));
        }
        let limits = Limits {
            // The centre is rounded to a cell.
            cells: (size - 2 * margin - 1) as f64,
            layers,
        };

        let pixels: Vec<[f64; 2]> = (0..size * size)
            .map(|i| [i / size, i % size].map(|i| i as f64 / size as f64 - 0.5))
            .collect();
        let normalisation = ((size * size) as f64).recip();
        let raster = Raster {
            size,
            screen: pixels
                .iter()
                .map(|&x| T::Number::narrow(screen(x)))
                .collect(),
            taper: (pixels.iter())
                .map(|x| taper.evaluate(x[0]) * taper.evaluate(x[1]) * normalisation)
                .map(T::Number::narrow)
                .collect(),
            responses: bytemuck::cast_slice(a_terms.responses).to_vec(),
        };
        let mut spans: Vec<Span> = (0..layout.plane_count())
            .into_par_iter()
            .flat_map_iter(|plane| index.plane(plane).iter().map(|&(_, span)| span))
            .collect();
        spans.par_sort_unstable();
        let mut patches: Vec<Patch> = tracks(&visibilities, a_terms, &spans)
            .into_par_iter()
            .flat_map_iter(|track| {
                let mut patches = Vec::new();
                let channels = 0..track.frequencies.len();
                divide(&track, &limits, 0..track.rows.len(), channels, &mut patches);
                patches
            })
            .collect();
        patches.par_sort_unstable_by_key(|patch| {
            let tile = patch.centre.map(|cell| cell.div_euclid(64));
            (patch.layer, tile)
        });
        Ok(Some(Self {
            device,
            visibilities,
            layers,
            size,
            margin,
            taper,
            subgridder: Subgridder::new(device, raster),
            patches,
        }))
    }

    /// Number of subgrids, layers, and cells around the visibilities of a subgrid on each side.
    #[must_use]
    pub const fn summary(&self) -> [usize; 3] {
        [self.patches.len(), self.layers.count, self.margin]
    }

    /// Computes the dirty image, the sum of those of the two feeds.
    ///
    /// # Errors
    ///
    /// Fails if the GPU fails.
    pub fn grid(&self, visibilities: [&[Complex<T>]; 2]) -> Result<Vec<T>, Error> {
        let sky = self.sky()?;
        let mut stack = self.stack(Direction::ToImage, None);
        self.set_screen(&mut stack, &sky);
        for layer in self.patches.chunk_by(|a, b| a.layer == b.layer) {
            for batch in split(layer, self.size) {
                let samples = self.samples(batch, Some(visibilities));
                self.subgridder.grid::<T::Number>(&stack, samples);
            }
            stack.transform::<T::Number>(layer[0].layer);
        }
        stack.correct::<T::Number>(&sky);
        Ok(stack
            .image::<T::Number>()
            .read(|pixels| bytemuck::cast_slice(pixels).to_vec())?)
    }

    /// Predicts the visibilities of the two feeds. Those that are not used are zero.
    ///
    /// # Errors
    ///
    /// Fails if the GPU fails.
    pub fn degrid(&self, image: &[T]) -> Result<[Vec<Complex<T>>; 2], Error> {
        let sky = self.sky()?;
        let image: Vec<T::Number> = bytemuck::cast_slice(image).to_vec();
        let mut stack = self.stack(Direction::ToGrid, Some(image));
        stack.correct::<T::Number>(&sky);
        self.set_screen(&mut stack, &sky);
        let count = self.visibilities.baselines.visibilities();
        let mut visibilities = [(); 2].map(|()| vec![Complex::ZERO; count]);
        let sinks = visibilities
            .each_mut()
            .map(|v| Chunks::new(v, OUTPUT_CHUNK));
        let mut finished = VecDeque::new();
        for layer in self.patches.chunk_by(|a, b| a.layer == b.layer) {
            stack.transform::<T::Number>(layer[0].layer);
            for batch in split(layer, self.size) {
                let samples = self.samples(batch, None);
                finished.push_back((batch, self.subgridder.degrid(&stack, samples)));
                if finished.len() > PENDING
                    && let Some((batch, values)) = finished.pop_front()
                {
                    self.store(batch, values, &sinks)?;
                }
            }
        }
        for (batch, values) in finished {
            self.store(batch, values, &sinks)?;
        }
        drop(sinks);
        Ok(visibilities)
    }

    /// Describes the image to the GPU, with the taper as the only correction.
    fn sky(&self) -> Result<SkyBuffers, Error> {
        let Layout {
            rows,
            columns,
            w_planes,
            divide_by_n,
            ..
        } = self.visibilities.layout;
        let along = |axis: &Axis, f: &dyn Fn(usize) -> f64| (0..axis.pixels).map(f).collect();
        let directions: [Vec<f64>; 2] =
            [rows, columns].map(|axis| along(axis, &|pixel| axis.direction(pixel)));
        let factors: [Vec<f64>; 2] = [rows, columns].map(|axis| {
            along(axis, &|pixel| {
                self.taper.evaluate(axis.offset(pixel)).recip()
            })
        });
        SkyBuffers::new(
            self.device,
            &Sky {
                directions: directions.each_ref().map(Vec::as_slice),
                factors: factors.each_ref().map(Vec::as_slice),
                tilt: [rows.tilt, columns.tilt],
                shift: w_planes.map_or(0.0, |planes| planes.shift),
                divide_by_n: *divide_by_n,
                cosines: &[],
            },
        )
        .ok_or(Error::DevicePrecision("f64"))
    }

    fn set_screen(&self, stack: &mut Stack, sky: &SkyBuffers) {
        if let Some(WPlanes { first, step, .. }) = self.visibilities.layout.w_planes {
            let phase = [first + self.layers.first * step, self.layers.step * step];
            stack.compute_screen::<T::Number>(sky, phase.map(|w| -w));
        }
    }

    fn stack(&self, direction: Direction, image: Option<Vec<T::Number>>) -> Stack {
        let Layout {
            rows,
            columns,
            w_planes,
            ..
        } = self.visibilities.layout;
        let window = |axis: &Axis| Window {
            first: axis.transform_index(0),
            count: axis.pixels,
        };
        let centres = self.patches.iter().map(|patch| patch.centre[0]);
        let (low, high) = centres.fold((i32::MAX, i32::MIN), |(low, high), row| {
            (low.min(row), high.max(row))
        });
        let shape = Shape {
            cells: [rows.cells, columns.cells],
            occupied: Window {
                first: self.origin(low, rows.cells),
                count: (low.abs_diff(high) as usize + self.size).min(rows.cells),
            },
            image: [window(rows), window(columns)],
            screened: w_planes.is_some(),
        };
        // The stack also has the kernel of the gridder without A-terms, which is not used here.
        let unused = vec![vec![T::Number::narrow(0.0)]; 3];
        Stack::new::<T::Number>(self.device, &shape, direction, &unused, image)
    }

    /// First cell of a subgrid along an axis.
    const fn origin(&self, centre: i32, cells: usize) -> usize {
        let half = self.size / 2;
        let wrapped = centre.rem_euclid(to_i32(cells)).unsigned_abs() as usize;
        (wrapped + cells - half) % cells
    }

    /// Prepares the visibilities of patches for the device.
    fn samples(
        &self,
        patches: &[Patch],
        source: Option<[&[Complex<T>]; 2]>,
    ) -> SubgridSamples<T::Number> {
        let layout = self.visibilities.layout;
        let total = patches.iter().map(Patch::count).sum();
        let mut positions = self.device.staging::<[T::Number; 4]>(total);
        let mut values = source.map(|_| self.device.staging::<[Complex<T::Number>; 2]>(total));
        let mut rest_positions: &mut [[T; 4]] = bytemuck::cast_slice_mut(positions.as_mut_slice());
        let mut rest_values: &mut [[Complex<T>; 2]] =
            values.as_mut().map_or_else(Default::default, |v| {
                bytemuck::cast_slice_mut(v.as_mut_slice())
            });
        let mut jobs = Vec::with_capacity(patches.len());
        let mut subgrids = Vec::with_capacity(patches.len());
        let mut start = 0;
        for patch in patches {
            let count = patch.count();
            let [rows, columns] = [layout.rows.cells, layout.columns.cells];
            subgrids.push(Subgrid {
                start: to_u32(start),
                end: to_u32(start + count),
                responses: patch.responses,
                origin: [
                    to_u32(self.origin(patch.centre[0], rows)),
                    to_u32(self.origin(patch.centre[1], columns)),
                ],
            });
            jobs.push((
                patch,
                rest_positions.split_off_mut(..count).unwrap_or_default(),
                rest_values.split_off_mut(..count).unwrap_or_default(),
            ));
            start += count;
        }
        jobs.into_par_iter().enumerate().with_min_len(16).for_each(
            |(index, (patch, positions, values))| {
                self.prepare(index, patch, source, positions, values);
            },
        );
        SubgridSamples {
            positions,
            values,
            subgrids,
        }
    }

    fn prepare(
        &self,
        index: usize,
        patch: &Patch,
        source: Option<[&[Complex<T>]; 2]>,
        positions: &mut [[T; 4]],
        values: &mut [[Complex<T>; 2]],
    ) {
        let w = self.layers.origin + self.layers.position(patch.layer);
        let mut feed_values = Vec::new();
        let mut start = 0;
        for span in &patch.spans {
            let end = start + span.count as usize;
            let frame = self.visibilities.frame(*span);
            let frequencies = self.visibilities.frequencies(*span);
            for (position, &frequency) in positions[start..end].iter_mut().zip(frequencies) {
                let [row, column, plane] = frame.at(frequency / SPEED_OF_LIGHT);
                *position = [
                    row - f64::from(patch.centre[0]),
                    column - f64::from(patch.centre[1]),
                    plane - w,
                    index as f64,
                ]
                .map(T::from_f64_lossy);
            }
            for (feed, source) in source.iter().flatten().enumerate() {
                feed_values.clear();
                feed_values.resize(span.count as usize, Complex::ZERO);
                self.visibilities.read(
                    *span,
                    &|run, values| values.copy_from_slice(&source[run.indices]),
                    &mut feed_values,
                );
                for (value, &feed_value) in values[start..end].iter_mut().zip(&feed_values) {
                    value[feed] = feed_value;
                }
            }
            start = end;
        }
    }

    /// Writes the visibilities that come back from the device.
    fn store(
        &self,
        patches: &[Patch],
        values: Download<'_, [Complex<T::Number>; 2]>,
        sinks: &[Chunks<'_, Complex<T>>; 2],
    ) -> Result<(), Error> {
        Ok(values.read(|values| {
            let mut rest: &[[Complex<T>; 2]] = bytemuck::cast_slice(values);
            let mut jobs = Vec::with_capacity(patches.len());
            for patch in patches {
                let (values, remainder) = rest.split_at(patch.count());
                jobs.push((patch, values));
                rest = remainder;
            }
            jobs.into_par_iter()
                .with_min_len(16)
                .for_each(|(patch, mut values)| {
                    for span in &patch.spans {
                        let (part, remainder) = values.split_at(span.count as usize);
                        for (feed, sink) in sinks.iter().enumerate() {
                            let feed_values = part.iter().map(|value| value[feed]);
                            self.visibilities.write(*span, feed_values, sink);
                        }
                        values = remainder;
                    }
                });
        })?)
    }
}

/// Groups the rows that hold visibilities by what the visibilities of a subgrid have to share.
fn tracks<'p, T: Real>(
    visibilities: &Visibilities<'p, T>,
    a_terms: &ATerms<'_, T>,
    spans: &'p [Span],
) -> Vec<Track<'p>> {
    let baselines = visibilities.baselines;
    let mut rows: Vec<_> = spans
        .chunk_by(|a, b| a.row == b.row)
        .map(|spans| {
            let row = spans[0].row as usize;
            let frame = visibilities.frame(spans[0]);
            let RowATerms { slot, mut stations } = a_terms.rows[row];
            // The conjugate of a visibility belongs to the reversed baseline.
            if frame.conjugate {
                stations.reverse();
            }
            let responses = stations.map(|station| to_u32(slot * a_terms.stations + station));
            ((baselines.band_of_row(row), responses, row), frame, spans)
        })
        .collect();
    rows.par_sort_unstable_by_key(|(key, ..)| *key);
    rows.chunk_by(|(a, ..), (b, ..)| (a.0, a.1) == (b.0, b.1))
        .map(|rows| Track {
            frequencies: baselines.band(rows[0].0.0),
            responses: rows[0].0.1,
            rows: rows
                .iter()
                .map(|&(_, frame, spans)| (frame, spans))
                .collect(),
        })
        .collect()
}

/// Range of some numbers.
fn range(values: impl Iterator<Item = f64>) -> [f64; 2] {
    values.fold([f64::INFINITY, f64::NEG_INFINITY], |[low, high], x| {
        [low.min(x), high.max(x)]
    })
}

/// Divides rows and channels into patches that fit into a subgrid.
fn divide(
    track: &Track<'_>,
    limits: &Limits,
    rows: Range<usize>,
    channels: Range<usize>,
    patches: &mut Vec<Patch>,
) {
    let ends = [channels.start, channels.end - 1].map(|i| track.frequencies[i] / SPEED_OF_LIGHT);
    let frames = || track.rows[rows.clone()].iter().map(|(frame, _)| frame);
    let extent = |axis: usize| range(frames().flat_map(|frame| ends.map(|f| frame.at(f)[axis])));
    let [row, column, w] = [0, 1, 2].map(extent);
    let single = rows.len() == 1 && channels.len() == 1;
    let small = single || [row, column].iter().all(|x| x[1] - x[0] <= limits.cells);
    let origin = limits.layers.origin;
    if small && let Some(layer) = limits.layers.find(w.map(|w| w - origin)) {
        let spans: Vec<Span> = track.rows[rows]
            .iter()
            .flat_map(|(_, spans)| spans.iter())
            .filter_map(|span| {
                let part = span.channels();
                let first = part.start.max(channels.start);
                let end = part.end.min(channels.end);
                (first < end).then(|| Span {
                    row: span.row,
                    channel: to_u32(first),
                    count: to_u32(end - first),
                })
            })
            .collect();
        if !spans.is_empty() {
            patches.push(Patch {
                layer,
                centre: [row, column].map(|x| to_cell(f64::midpoint(x[0], x[1]))),
                responses: track.responses,
                spans,
            });
        }
        return;
    }
    // Splits the direction along which the patch is larger, relative to the limits.
    let relative = |extents: [f64; 3]| {
        let [row, column, w] = extents;
        (row.max(column) / limits.cells).max(w / (REACH * limits.layers.step))
    };
    let along_time = relative([0, 1, 2].map(|axis| {
        let [low, high] = range(frames().map(|frame| frame.at(ends[1])[axis]));
        high - low
    }));
    let along_frequency = relative([0, 1, 2].map(|axis| {
        frames()
            .map(|frame| (frame.at(ends[1])[axis] - frame.at(ends[0])[axis]).abs())
            .fold(0.0, f64::max)
    }));
    if channels.len() > 1 && (rows.len() == 1 || along_frequency > along_time) {
        let middle = channels.start + channels.len() / 2;
        divide(track, limits, rows.clone(), channels.start..middle, patches);
        divide(track, limits, rows, middle..channels.end, patches);
    } else {
        let middle = rows.start + rows.len() / 2;
        divide(track, limits, rows.start..middle, channels.clone(), patches);
        divide(track, limits, middle..rows.end, channels, patches);
    }
}

/// Splits patches into parts that the device works on at a time.
fn split(patches: &[Patch], size: usize) -> impl Iterator<Item = &[Patch]> {
    let limit = (BATCH_PIXELS / (size * size)).max(1);
    let mut rest = patches;
    std::iter::from_fn(move || {
        let mut sum = 0;
        let end = rest.iter().take(limit).position(|patch| {
            sum += patch.count();
            sum > BATCH
        });
        let end = end.map_or_else(|| rest.len().min(limit), |end| end.max(1));
        let (part, remainder) = rest.split_at(end);
        rest = remainder;
        (!part.is_empty()).then_some(part)
    })
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "batches, rows and grids are limited to fewer"
)]
const fn to_u32(x: usize) -> u32 {
    x as u32
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    reason = "plans reject grids whose size does not fit into i32"
)]
const fn to_i32(x: usize) -> i32 {
    x as i32
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "plans reject coordinates beyond the range of i32"
)]
const fn to_cell(x: f64) -> i32 {
    x.round() as i32
}
