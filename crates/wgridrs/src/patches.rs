//! Division of the visibilities into patches of the uv-grid that fit into a subgrid.
//!
//! A subgrid also takes in a range of w, so that the main grid needs fewer w-planes. They are called
//! layers here.

use std::ops::Range;

use rayon::prelude::*;

use crate::Error;
use crate::a_terms::{ATerms, Raster};
use crate::baselines::Coordinates;
use crate::index::{Span, selected_runs};
use crate::layout::{Layout, MAX_CELLS, RowFrame, to_count};
use crate::taper::{Probe, Taper};

/// Largest distance of a visibility from its layer, relative to that between layers. A half is the least
/// that covers all visibilities. More leaves patches in one piece that would be split at a border.
const REACH: f64 = 0.75;

/// Largest number of visibilities in a patch, which bounds the rounding error in single precision.
const MAX_VISIBILITIES: usize = 1 << 12;

/// Edge length, in cells, of the tiles by which patches are sorted.
const TILE: i32 = 64;

/// Relative errors of the result and of the arithmetic.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Accuracy {
    pub(crate) epsilon: f64,
    pub(crate) precision: f64,
}

/// Visibilities that share a subgrid.
#[derive(Debug, Clone)]
pub(crate) struct Patch {
    pub(crate) layer: usize,
    /// Row and column of the cell at the centre. They are not wrapped to the grid.
    pub(crate) centre: [i32; 2],
    /// Indices of the responses of the two stations.
    pub(crate) responses: [u32; 2],
    pub(crate) spans: Vec<Span>,
    /// Number of visibilities.
    pub(crate) count: usize,
}

/// All visibilities, divided into patches.
#[derive(Debug, Clone)]
pub(crate) struct Subgrids {
    /// In ascending order of their layers.
    pub(crate) patches: Vec<Patch>,
    /// Edge length of the subgrids in cells.
    pub(crate) size: usize,
    pub(crate) taper: Taper,
}

/// Rows of one baseline that share their responses.
struct Track<'p> {
    rows: Vec<Row>,
    frequencies: &'p [f64],
    responses: [u32; 2],
}

struct Row {
    index: usize,
    frame: RowFrame,
}

/// A row after its band and responses.
type Entry = ((usize, [u32; 2]), Row);

/// How the visibilities can be divided.
struct Division {
    taper: Taper,
    /// Largest extent of a patch in cells.
    cells: f64,
    /// Largest distance of a visibility from its layer in w-planes.
    offset: f64,
}

impl Division {
    /// Finds the best division for an accuracy, if there is one.
    fn new(layout: &Layout, probe: &Probe, epsilon: f64, precision: f64) -> Option<Self> {
        /// Largest distance from a layer to try, in w-planes, and the number of steps by √2 below it.
        const FARTHEST: f64 = 16.0;
        const STEPS: i32 = 12;
        // Rounding and the size of the subgrids have the same share in the error.
        let limit = epsilon * std::f64::consts::FRAC_1_SQRT_2;
        let taper = Taper::new(layout, epsilon, limit, precision);
        let pixels = taper.pixels(layout, probe.size);
        let offsets: Vec<f64> = (0..STEPS)
            .map(|i| FARTHEST * 0.5_f64.powf(0.5 * f64::from(i)))
            .collect();
        let usual = to_count(Raster::MARGIN * probe.size as f64);
        // A larger margin leaves less room for visibilities, but allows for fewer layers. The product
        // of both should be as large as possible.
        [usual, usize::midpoint(usual, probe.size / 2)]
            .into_iter()
            .filter_map(|margin| {
                let first =
                    offsets.partition_point(|&offset| probe.error(&pixels, margin, offset) > limit);
                Some(Self {
                    taper,
                    // The centre of a patch is rounded to a cell.
                    cells: (probe.size - 2 * margin - 1) as f64,
                    offset: *offsets.get(first)?,
                })
            })
            .max_by(|a, b| (a.cells * a.offset).total_cmp(&(b.cells * b.offset)))
    }

    /// The least number of layers for a range of w in w-planes.
    fn layers(&self, range: f64) -> usize {
        if 0.5 * range <= self.offset {
            1
        } else {
            to_count((REACH * range / self.offset).ceil())
        }
    }
}

/// Fails if no division reaches the accuracy.
fn choose(
    layout: &Layout,
    a_terms: &ATerms<'_>,
    raster: &Raster,
    Accuracy { epsilon, precision }: Accuracy,
) -> Result<Division, Error> {
    /// Limits to the accuracies that are tried.
    const FINEST: f64 = 1e-7;
    const COARSEST: f64 = 0.1;
    let probe = Probe::new(a_terms, raster, layout);
    let division = |epsilon: f64| Division::new(layout, &probe, epsilon, precision);
    if epsilon >= FINEST
        && let Some(division) = division(epsilon.min(COARSEST))
    {
        return Ok(division);
    }
    std::iter::successors(Some(epsilon.max(FINEST)), |epsilon| Some(2.0 * epsilon))
        .take_while(|&epsilon| epsilon <= COARSEST)
        .find(|&epsilon| division(epsilon).is_some())
        .map_or(Err(Error::Extent(a_terms.extent)), |reachable| {
            Err(Error::Accuracy {
                requested: epsilon,
                reachable,
            })
        })
}

impl Subgrids {
    /// Upper bound to the memory needed per visibility, in bytes, also while they are divided.
    pub(crate) const PER_VISIBILITY: usize =
        // Vectors can take up twice their length while they grow.
        2 * (size_of::<Patch>() + size_of::<Span>()) + size_of::<Entry>();

    /// Divides the visibilities for which `selected`, given their index, is true.
    ///
    /// Also returns the layout whose w-planes are the layers.
    pub(crate) fn new(
        baselines: &Coordinates<'_>,
        layout: &Layout,
        a_terms: &ATerms<'_>,
        raster: &Raster,
        w_extent: [f64; 2],
        accuracy: Accuracy,
        selected: impl Fn(usize) -> bool + Sync,
    ) -> Result<(Self, Layout), Error> {
        let division = choose(layout, a_terms, raster, accuracy)?;
        let range =
            (layout.w_planes).map_or(0.0, |planes| (w_extent[1] - w_extent[0]) / planes.step);
        let layers = division.layers(range);
        if layers as f64 > MAX_CELLS {
            return Err(Error::TooLarge("w-layers"));
        }
        let layout = layout.layered(w_extent, layers);
        let divider = Divider {
            baselines,
            layout: &layout,
            selected: &selected,
            cells: division.cells,
        };
        let mut patches: Vec<Patch> = tracks(baselines, &layout, a_terms, &selected)
            .into_par_iter()
            .flat_map_iter(|track| {
                let mut patches = Vec::new();
                let channels = 0..track.frequencies.len();
                divider.divide(&track, 0..track.rows.len(), channels, &mut patches);
                patches
            })
            .collect();
        patches.par_sort_unstable_by_key(|patch| {
            let tile = patch.centre.map(|cell| cell.div_euclid(TILE));
            (patch.layer, tile, patch.spans[0])
        });
        let size = raster.size;
        Ok((
            Self {
                patches,
                size,
                taper: division.taper,
            },
            layout,
        ))
    }
}

/// Groups the rows that are used by what the visibilities of a subgrid have to share.
fn tracks<'p>(
    baselines: &'p Coordinates<'_>,
    layout: &Layout,
    a_terms: &ATerms<'_>,
    selected: impl Fn(usize) -> bool + Sync,
) -> Vec<Track<'p>> {
    let mut rows: Vec<Entry> = (0..baselines.rows())
        .into_par_iter()
        .filter(|&row| baselines.visibility_range(row).any(&selected))
        .map(|index| {
            let frame = layout.frame(baselines.uvw(index));
            let mut responses = a_terms.of_row(index).map(to_u32);
            // The conjugate of a visibility belongs to the reversed baseline.
            if frame.conjugate {
                responses.reverse();
            }
            let key = (baselines.band_of_row(index), responses);
            (key, Row { index, frame })
        })
        .collect();
    rows.par_sort_unstable_by_key(|(key, row)| (*key, row.index));
    let mut rows = rows.into_iter().peekable();
    let mut tracks = Vec::new();
    while let Some((key, first)) = rows.next() {
        let rest = std::iter::from_fn(|| rows.next_if(|(other, _)| *other == key));
        tracks.push(Track {
            rows: std::iter::once(first)
                .chain(rest.map(|(_, row)| row))
                .collect(),
            frequencies: baselines.band(key.0),
            responses: key.1,
        });
    }
    tracks
}

struct Divider<'d, S> {
    baselines: &'d Coordinates<'d>,
    layout: &'d Layout,
    selected: &'d S,
    /// Largest extent of a patch.
    cells: f64,
}

impl<S: Fn(usize) -> bool> Divider<'_, S> {
    /// The layer for a range of w, and the largest distance from it, relative to that between layers.
    fn layer(&self, [low, high]: [f64; 2]) -> (usize, f64) {
        let Some(planes) = self.layout.w_planes else {
            return (0, 0.0);
        };
        let first = planes.first / planes.step;
        let nearest = (f64::midpoint(low, high) - first).round().max(0.0);
        let layer = to_count(nearest).min(planes.count - 1);
        let position = first + layer as f64;
        (layer, (position - low).max(high - position))
    }

    /// Divides rows and channels into patches that fit into a subgrid.
    fn divide(
        &self,
        track: &Track<'_>,
        rows: Range<usize>,
        channels: Range<usize>,
        patches: &mut Vec<Patch>,
    ) {
        // Visibilities that are not used can be outside all layers.
        let is_used = track.rows[rows.clone()].iter().any(|row| {
            let offset = self.baselines.visibility_range(row.index).start;
            (channels.clone()).any(|channel| (self.selected)(offset + channel))
        });
        if !is_used {
            return;
        }
        // Coordinates are monotonic in frequency, so the first and last channel are the extremes.
        let ends = [channels.start, channels.end - 1].map(|channel| track.frequencies[channel]);
        let positions =
            || (track.rows[rows.clone()].iter()).map(|row| ends.map(|f| row.frame.position(f)));
        let extent = |axis: usize| range(positions().flatten().map(|position| position[axis]));
        let [row, column, w] = [0, 1, 2].map(extent);
        let length = |[low, high]: [f64; 2]| high - low;
        let (layer, distance) = self.layer(w);
        let count = rows.len() * channels.len();
        let fits = count <= MAX_VISIBILITIES
            && length(row).max(length(column)) <= self.cells
            && distance <= REACH;
        if fits || count == 1 {
            let spans: Vec<Span> = (track.rows[rows].iter())
                .flat_map(|row| {
                    let offset = self.baselines.visibility_range(row.index).start;
                    selected_runs(channels.clone(), move |channel| {
                        (self.selected)(offset + channel)
                    })
                    .map(|run| Span {
                        row: to_u32(row.index),
                        channel: to_u32(run.start),
                        count: to_u32(run.len()),
                    })
                })
                .collect();
            patches.push(Patch {
                layer,
                centre: [row, column].map(|[low, high]| to_cell(f64::midpoint(low, high))),
                responses: track.responses,
                count: spans.iter().map(|span| span.count as usize).sum(),
                spans,
            });
            return;
        }
        // Splits the direction along which the patch is larger, relative to the limits.
        let relative = |lengths: [f64; 3]| {
            let [row, column, w] = lengths;
            (row.max(column) / self.cells).max(w / REACH)
        };
        let along_time =
            relative([0, 1, 2].map(|axis| length(range(positions().map(|[_, last]| last[axis])))));
        let along_frequency = relative([0, 1, 2].map(|axis| {
            (positions().map(|[first, last]| (last[axis] - first[axis]).abs())).fold(0.0, f64::max)
        }));
        if channels.len() > 1 && (rows.len() == 1 || along_frequency >= along_time) {
            let middle = usize::midpoint(channels.start, channels.end);
            self.divide(track, rows.clone(), channels.start..middle, patches);
            self.divide(track, rows, middle..channels.end, patches);
        } else {
            let middle = usize::midpoint(rows.start, rows.end);
            self.divide(track, rows.start..middle, channels.clone(), patches);
            self.divide(track, middle..rows.end, channels, patches);
        }
    }
}

/// Smallest and largest of some numbers.
fn range(values: impl Iterator<Item = f64>) -> [f64; 2] {
    values.fold([f64::INFINITY, f64::NEG_INFINITY], |[low, high], x| {
        [low.min(x), high.max(x)]
    })
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "plans reject more rows, channels or responses than fit"
)]
const fn to_u32(x: usize) -> u32 {
    x as u32
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "plans reject coordinates beyond the range of i32"
)]
const fn to_cell(x: f64) -> i32 {
    x.round() as i32
}

#[cfg(test)]
mod tests {
    use num_complex::Complex;

    use super::*;
    use crate::layout::Curvature;
    use crate::{Image, WTerm};

    /// Divides visibilities of stations without a response of their own.
    fn divide(size: usize, accuracy: Accuracy) -> Result<Division, Error> {
        let image = Image {
            size: [1024; 2],
            pixel_size: [1e-4; 2],
            ..Image::default()
        };
        let raster = Raster {
            cells: [1280; 2],
            size,
        };
        let w_term = WTerm::Correct { divide_by_n: false };
        let curvature = Curvature::new(&image);
        let layout = Layout::new(
            &image,
            w_term,
            &curvature,
            [0.0, 1e4],
            raster.cells,
            1,
            true,
        );
        let a_terms = ATerms {
            responses: vec![[[Complex::ONE, Complex::ZERO]; 2]; raster.area()].into(),
            set_of_row: vec![0].into(),
            stations_of_row: vec![[0, 0]].into(),
            stations: 1,
            extent: 0.0,
            ..ATerms::default()
        };
        choose(&layout, &a_terms, &raster, accuracy)
    }

    fn layers(size: usize, epsilon: f64) -> usize {
        let accuracy = Accuracy {
            epsilon,
            precision: f64::from(f32::EPSILON),
        };
        let division = divide(size, accuracy).expect("within reach");
        division.layers(100.0)
    }

    #[test]
    fn larger_subgrids_need_fewer_layers() {
        assert!(layers(48, 1e-4) < layers(32, 1e-4));
        assert!(layers(64, 1e-4) < layers(48, 1e-4));
    }

    #[test]
    fn lower_accuracies_need_fewer_layers() {
        assert!(layers(32, 1e-2) < layers(32, 1e-3));
        assert!(layers(32, 1e-3) < layers(32, 1e-4));
    }
}
