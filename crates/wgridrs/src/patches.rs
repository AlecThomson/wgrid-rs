//! Division of the visibilities into patches of the uv-grid that fit into a subgrid.
//!
//! A subgrid also takes in a range of w, so that the main grid needs fewer w-planes. They are called
//! layers here.

use std::ops::Range;

use rayon::prelude::*;

use crate::Error;
use crate::a_terms::{ATerms, Raster};
use crate::baselines::Coordinates;
use crate::index::{Entries, Index, Span, selected_runs, split};
use crate::layout::{Extent, Layout, MAX_CELLS, RowFrame, to_count};
use crate::taper::{Probe, Taper};

/// Largest distance of a visibility from its layer with A-terms, relative to that between layers. It leaves
/// patches in one piece that would be split at a border.
const REACH: f64 = 0.75;

/// The least such distance that covers all visibilities. Without A-terms, different baselines share a
/// subgrid, and each visibility goes to the nearest layer.
const LEAST_REACH: f64 = 0.5;

/// Largest number of visibilities in a patch, which bounds the rounding error in single precision.
pub(crate) const MAX_VISIBILITIES: usize = 1 << 12;

/// Edge length, in cells, of the tiles by which patches are sorted.
const TILE: i32 = 64;

/// Relative errors of the result and of the arithmetic.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Accuracy {
    pub(crate) epsilon: f64,
    pub(crate) precision: f64,
}

/// How to look for the fastest subgrids.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Search<'s, F> {
    /// Numbers of cells along each axis of a subgrid to try.
    pub(crate) sizes: &'s [usize],
    pub(crate) accuracy: Accuracy,
    /// Estimates the run time from the numbers of layers, of cells along each axis of a subgrid, and of
    /// subgrids.
    pub(crate) time: F,
    /// The run time has to be below this.
    pub(crate) limit: f64,
}

/// Visibilities that share a subgrid.
#[derive(Debug, Clone)]
pub(crate) struct Patch {
    pub(crate) layer: usize,
    /// Row and column of the cell at the centre. They are not wrapped to the grid.
    pub(crate) centre: [i32; 2],
    /// Indices of the responses of the two stations. Not used without A-terms.
    pub(crate) responses: [u32; 2],
    /// Indices of its spans.
    spans: Range<usize>,
    /// Number of visibilities.
    pub(crate) count: usize,
}

/// Patches with their visibilities.
#[derive(Debug, Clone, Default)]
struct Patches {
    list: Vec<Patch>,
    /// The visibilities of all patches.
    spans: Vec<Span>,
}

impl Patch {
    /// Its centre in cells and w-planes, like the position of a [`RowFrame`].
    pub(crate) fn position(&self, layout: &Layout) -> [f64; 3] {
        let layer =
            (layout.w_planes).map_or(0.0, |planes| planes.position(self.layer) / planes.step);
        let [row, column] = self.centre.map(f64::from);
        [row, column, layer]
    }
}

impl Patches {
    fn with_capacity(patches: usize, spans: usize) -> Self {
        Self {
            list: Vec::with_capacity(patches),
            spans: Vec::with_capacity(spans),
        }
    }

    fn push(
        &mut self,
        layer: usize,
        centre: [i32; 2],
        responses: [u32; 2],
        spans: impl Iterator<Item = Span>,
    ) {
        let first = self.spans.len();
        self.spans.extend(spans);
        self.list.push(Patch {
            layer,
            centre,
            responses,
            spans: first..self.spans.len(),
            count: (self.spans[first..].iter())
                .map(|span| span.count as usize)
                .sum(),
        });
    }

    /// Joins the patches of several parts.
    fn concat(parts: Vec<Self>) -> Self {
        let total = |length: fn(&Self) -> usize| parts.iter().map(length).sum();
        let mut result = Self::with_capacity(
            total(|part| part.list.len()),
            total(|part| part.spans.len()),
        );
        for Self { list, spans } in parts {
            let offset = result.spans.len();
            result.spans.extend(spans);
            result.list.extend(list.into_iter().map(|patch| Patch {
                spans: patch.spans.start + offset..patch.spans.end + offset,
                ..patch
            }));
        }
        result
    }
}

/// All visibilities, divided into patches.
#[derive(Debug, Clone)]
pub(crate) struct Subgrids {
    /// In ascending order of their layers.
    patches: Patches,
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
#[derive(Debug, Clone, Copy)]
struct Division {
    /// Edge length of the subgrids in cells.
    size: usize,
    taper: Taper,
    /// Largest extent of a patch in cells. It is odd, so that there is a cell in the middle.
    cells: usize,
    /// Largest distance of a visibility from its layer in w-planes.
    offset: f64,
}

impl Division {
    /// Finds the best division for an accuracy, if there is one. The margins between the visibilities and
    /// the edge of a subgrid are in cells.
    fn new(
        layout: &Layout,
        probe: &Probe,
        epsilon: f64,
        precision: f64,
        margins: impl IntoIterator<Item = usize>,
    ) -> Option<Self> {
        /// Largest distance from a layer to try, in w-planes, and the number of steps by √2 below it.
        const FARTHEST: f64 = 16.0;
        const STEPS: i32 = 12;
        // Rounding and the size of the subgrids have the same share in the error.
        let limit = epsilon * std::f64::consts::FRAC_1_SQRT_2;
        let taper = Taper::new(layout, epsilon, limit, precision);
        let least = probe.least_error(taper, layout);
        if least > limit {
            return None;
        }
        let limit = (limit * limit - least * least).sqrt();
        let pixels = taper.pixels(layout, probe.size);
        let offsets: Vec<f64> = (0..STEPS)
            .map(|i| FARTHEST * 0.5_f64.powf(0.5 * f64::from(i)))
            .collect();
        // A larger margin leaves less room for visibilities, but allows for fewer layers. The product
        // of both should be as large as possible.
        margins
            .into_iter()
            .filter_map(|margin| {
                let first =
                    offsets.partition_point(|&offset| probe.error(&pixels, margin, offset) > limit);
                Some(Self {
                    size: probe.size,
                    taper,
                    // The centre of a patch is rounded to a cell.
                    cells: probe.size - 2 * margin - 1,
                    offset: *offsets.get(first)?,
                })
            })
            .max_by(|a, b| {
                let volume = |division: &Self| division.cells as f64 * division.offset;
                volume(a).total_cmp(&volume(b))
            })
    }

    /// The least number of layers for a range of w in w-planes, if visibilities are up to `reach` times the
    /// distance between layers away from theirs.
    fn layers(&self, range: f64, reach: f64) -> usize {
        if 0.5 * range <= self.offset {
            1
        } else {
            to_count((reach * range / self.offset).ceil())
        }
    }
}

/// Limits to the accuracies of subgrids.
const FINEST: f64 = 1e-7;
const COARSEST: f64 = 0.1;

/// Range of w in w-planes.
fn w_range(layout: &Layout, [low, high]: [f64; 2]) -> f64 {
    (layout.w_planes).map_or(0.0, |planes| (high - low) / planes.step)
}

/// Finds the best division for the responses that `rows` use. Fails if none reaches the accuracy.
fn choose(
    layout: &Layout,
    a_terms: &ATerms<'_>,
    rows: &[usize],
    raster: &Raster,
    Accuracy { epsilon, precision }: Accuracy,
) -> Result<Division, Error> {
    let probe = Probe::of_responses(a_terms, rows, raster, layout);
    let usual = to_count(Raster::MARGIN * raster.size as f64);
    let margins = [usual, usize::midpoint(usual, raster.size / 2)];
    let division = |epsilon: f64| Division::new(layout, &probe, epsilon, precision, margins);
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
    /// Sizes to try without A-terms, in ascending order. Larger ones need fewer layers.
    pub(crate) const SIZES: [usize; 3] = [32, 48, 64];

    /// Upper bound to the memory needed per visibility, in bytes.
    pub(crate) const PER_VISIBILITY: usize = size_of::<Patch>() + size_of::<Span>();

    /// The same while they are divided by baseline.
    pub(crate) const PEAK_BY_BASELINE: usize =
        // Vectors can take up twice their length while they grow, and are then joined.
        3 * Self::PER_VISIBILITY + size_of::<Row>();

    /// The same while they are divided by position.
    pub(crate) const PEAK_BY_POSITION: usize = {
        let joined = Index::PER_VISIBILITY + Self::PER_VISIBILITY;
        if joined > Index::PEAK_PER_VISIBILITY {
            joined
        } else {
            Index::PEAK_PER_VISIBILITY
        }
    };

    pub(crate) fn patches(&self) -> &[Patch] {
        &self.patches.list
    }

    /// Patches that share a layer, for one layer after the other.
    pub(crate) fn layers(&self) -> impl Iterator<Item = &[Patch]> {
        self.patches().chunk_by(|a, b| a.layer == b.layer)
    }

    /// The visibilities of a patch.
    pub(crate) fn spans(&self, patch: &Patch) -> &[Span] {
        &self.patches.spans[patch.spans.clone()]
    }

    /// First cell on the grid of a subgrid whose centre is known, along an axis with a number of cells.
    pub(crate) const fn origin(&self, centre: i32, cells: usize) -> usize {
        let wrapped = centre.rem_euclid(to_i32(cells)).unsigned_abs() as usize;
        (wrapped + cells - self.size / 2) % cells
    }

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
        // The others can lack responses.
        let rows: Vec<usize> = (0..baselines.rows())
            .into_par_iter()
            .filter(|&row| baselines.visibility_range(row).any(&selected))
            .collect();
        let division = choose(layout, a_terms, &rows, raster, accuracy)?;
        drop(rows);
        let layers = division.layers(w_range(layout, w_extent), REACH);
        if layers as f64 > MAX_CELLS {
            return Err(Error::TooLarge("w-layers"));
        }
        let layout = layout.layered(w_extent, layers);
        let divider = Divider {
            baselines,
            layout: &layout,
            selected: &selected,
            cells: division.cells as f64,
        };
        let parts = tracks(baselines, &layout, a_terms, &selected)
            .into_par_iter()
            .map(|track| {
                let mut patches = Patches::default();
                let channels = 0..track.frequencies.len();
                divider.divide(&track, 0..track.rows.len(), channels, &mut patches);
                patches
            })
            .collect();
        let mut patches = Patches::concat(parts);
        let Patches { list, spans } = &mut patches;
        list.par_sort_unstable_by_key(|patch| {
            let tile = patch.centre.map(|cell| cell.div_euclid(TILE));
            (patch.layer, tile, spans[patch.spans.start])
        });
        Ok((
            Self {
                patches,
                size: division.size,
                taper: division.taper,
            },
            layout,
        ))
    }

    /// Without A-terms, divides the visibilities for which `selected`, given their index, is true, in the
    /// way that takes the least time.
    ///
    /// Returns nothing if this is too slow, or if the accuracy is out of reach.
    pub(crate) fn cheapest(
        baselines: &Coordinates<'_>,
        layout: &Layout,
        extent: &Extent,
        search: Search<'_, impl Fn(usize, usize, usize) -> f64 + Sync>,
        selected: impl Fn(usize) -> bool + Sync,
    ) -> Option<(Self, Layout)> {
        /// Margins relative to the size of a subgrid.
        const MARGINS: [f64; 4] = [0.25, 0.3125, 0.375, 0.4375];
        let Search {
            sizes,
            accuracy: Accuracy { epsilon, precision },
            time,
            mut limit,
        } = search;
        if epsilon < FINEST {
            return None;
        }
        // The fewest subgrids that hold the visibilities.
        let fewest = extent.visibilities.div_ceil(MAX_VISIBILITIES);
        let mut divisions: Vec<_> = (sizes.par_iter())
            .filter(|&&size| time(1, size, fewest) < limit)
            .filter_map(|&size| {
                let probe = Probe::uniform(size, layout);
                let margins = MARGINS.map(|margin| to_count(margin * size as f64));
                Division::new(layout, &probe, epsilon.min(COARSEST), precision, margins)
            })
            .map(|division| {
                let layers = division.layers(w_range(layout, extent.w), LEAST_REACH);
                (time(layers, division.size, fewest), layers, division)
            })
            .filter(|&(_, layers, _)| layers as f64 <= MAX_CELLS)
            .collect();
        divisions.sort_by(|a, b| a.0.total_cmp(&b.0));
        let index = |layout: &Layout, edge: i32| {
            Index::new(baselines, layout, |cell| cell.div_euclid(edge), &selected)
        };
        // Holds the last index too, which is usually that of the best division. Keeping all of them would
        // take more memory.
        let mut last = None;
        let mut best = None;
        for (least, layers, division) in divisions {
            if least >= limit {
                break;
            }
            drop(last.take());
            let layout = layout.layered(extent.w, layers);
            let edge = to_cell(division.cells as f64);
            let index = index(&layout, edge);
            let time = time(layers, division.size, blocks(&index).count());
            let is_best = time < limit;
            if is_best {
                limit = time;
                best = Some((layout, edge, division));
            }
            last = is_best.then_some(index);
        }
        let (layout, edge, division) = best?;
        let index = last.unwrap_or_else(|| index(&layout, edge));
        let mut patches = Patches::with_capacity(blocks(&index).count(), index.len());
        for entries in blocks(&index) {
            let key = entries[0].0;
            patches.push(
                key.plane as usize,
                key.tile.map(|tile| tile * edge + edge / 2),
                [0; 2],
                entries.iter().map(|&(_, span)| span),
            );
        }
        let subgrids = Self {
            patches,
            size: division.size,
            taper: division.taper,
        };
        Some((subgrids, layout))
    }
}

/// Visibilities that share a tile and a layer. There are more than [`MAX_VISIBILITIES`] only if a row has
/// more channels than that.
fn blocks(index: &Index) -> impl Iterator<Item = Entries<'_>> {
    (index.planes())
        .flat_map(|entries| entries.chunk_by(|a, b| a.0 == b.0))
        .flat_map(|block| split(block, MAX_VISIBILITIES))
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
        patches: &mut Patches,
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
            let spans = (track.rows[rows].iter()).flat_map(|row| {
                let offset = self.baselines.visibility_range(row.index).start;
                selected_runs(channels.clone(), move |channel| {
                    (self.selected)(offset + channel)
                })
                .map(|run| Span {
                    row: to_u32(row.index),
                    channel: to_u32(run.start),
                    count: to_u32(run.len()),
                })
            });
            let centre = [row, column].map(|[low, high]| to_cell(f64::midpoint(low, high)));
            patches.push(layer, centre, track.responses, spans);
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

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    reason = "plans reject grids whose size does not fit into i32"
)]
const fn to_i32(x: usize) -> i32 {
    x as i32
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
        choose(&layout, &a_terms, &[0], &raster, accuracy)
    }

    fn layers(size: usize, epsilon: f64) -> usize {
        let accuracy = Accuracy {
            epsilon,
            precision: f64::from(f32::EPSILON),
        };
        let division = divide(size, accuracy).expect("within reach");
        division.layers(100.0, REACH)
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
