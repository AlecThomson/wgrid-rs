//! Grouping of visibilities by the part of the grid they touch.

use std::ops::Range;

use rayon::prelude::*;

use crate::baselines::Coordinates;
use crate::layout::Layout;

/// Edge length, in cells, of the tiles that the grid is divided into.
pub(crate) const TILE: usize = TILE_I32 as usize;
const TILE_I32: i32 = 32;

/// Splits the index of a cell into its tile and its position within that tile.
#[expect(
    clippy::cast_possible_truncation,
    reason = "the remainder is smaller than a tile"
)]
#[inline(always)]
pub(crate) const fn split_cell(cell: i32) -> (i32, u16) {
    (cell.div_euclid(TILE_I32), cell.rem_euclid(TILE_I32) as u16)
}

/// Index of the first cell of a tile on a periodic grid.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    reason = "plans reject grids whose size does not fit into i32"
)]
pub(crate) const fn tile_origin(tile: i32, cells: usize) -> usize {
    (tile * TILE_I32).rem_euclid(cells as i32).unsigned_abs() as usize
}

/// Consecutive channels of one row that belong to the same block.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Span {
    pub(crate) row: u32,
    pub(crate) channel: u32,
    pub(crate) count: u32,
}

impl Span {
    pub(crate) const fn channels(&self) -> Range<usize> {
        let first = self.channel as usize;
        first..first + self.count as usize
    }
}

/// The visibilities whose kernels start in the same tile and on the same w-plane. In subgrids, these
/// are the visibilities whose nearest cell and w-plane are there.
///
/// Fields are declared in sorting order, which is the order of processing.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Key {
    pub(crate) plane: u32,
    /// Tile along grid rows and columns. Tiles outside the grid wrap around.
    pub(crate) tile: [i32; 2],
}

impl Key {
    /// A number that sorts like the key, and is faster to compare than one field after the other.
    #[inline(always)]
    fn order(&self) -> u128 {
        let [row, column] = self.tile.map(|tile| u128::from(tile.abs_diff(i32::MIN)));
        (u128::from(self.plane) << 64) | (row << 32) | column
    }
}

type Entry = (Key, Span);

/// Part of an [`Index`].
pub(crate) type Entries<'p> = &'p [Entry];

/// Number of visibilities in `entries`.
pub(crate) fn count(entries: Entries<'_>) -> usize {
    entries.iter().map(|(_, span)| span.count as usize).sum()
}

/// Splits entries into parts with up to `limit` visibilities, or a single entry with more.
pub(crate) fn split(entries: Entries<'_>, limit: usize) -> impl Iterator<Item = Entries<'_>> {
    let mut rest = entries;
    std::iter::from_fn(move || {
        let mut sum = 0;
        let end = rest.iter().position(|(_, span)| {
            sum += span.count as usize;
            sum > limit
        });
        let (part, remainder) = rest.split_at(end.map_or(rest.len(), |end| end.max(1)));
        rest = remainder;
        (!part.is_empty()).then_some(part)
    })
}

/// Visibilities sorted by block.
#[derive(Debug, Clone)]
pub(crate) struct Index {
    entries: Vec<Entry>,
    /// Start of each w-plane in `entries`, followed by the total.
    planes: Vec<usize>,
}

impl Index {
    /// Upper bound to the memory needed per visibility while an index is made.
    ///
    /// While they are merged, the entries exist twice, and sorting them may need as much again.
    pub(crate) const PEAK_PER_VISIBILITY: usize = 3 * Self::PER_VISIBILITY;

    /// Upper bound to the size of an index per visibility.
    pub(crate) const PER_VISIBILITY: usize = size_of::<Entry>();

    /// Groups the visibilities for which `selected`, given their index, is true. `tile` returns the tile
    /// of a row or column of cells.
    pub(crate) fn new(
        baselines: &Coordinates<'_>,
        layout: &Layout,
        tile: impl Fn(i32) -> i32 + Sync,
        selected: impl Fn(usize) -> bool + Sync,
    ) -> Self {
        let rows = baselines.rows();
        let parts = PARTS_PER_THREAD * rayon::current_num_threads();
        let parts = (0..rows)
            .into_par_iter()
            .fold_chunks(rows.div_ceil(parts).max(1), Vec::new, |mut entries, row| {
                split_row(baselines, layout, row, &tile, &selected, &mut entries);
                entries
            })
            .collect();
        let entries = sort(parts);
        let planes = (0..=layout.plane_count())
            .map(|plane| entries.partition_point(|(key, _)| (key.plane as usize) < plane))
            .collect();
        Self { entries, planes }
    }

    /// Entries whose first w-plane is `plane`, in ascending order of tiles.
    pub(crate) fn plane(&self, plane: usize) -> Entries<'_> {
        &self.entries[self.planes[plane]..self.planes[plane + 1]]
    }

    /// Number of spans.
    #[cfg(feature = "gpu")]
    pub(crate) const fn len(&self) -> usize {
        self.entries.len()
    }

    /// The entries of each w-plane.
    #[cfg(feature = "gpu")]
    pub(crate) fn planes(&self) -> impl Iterator<Item = Entries<'_>> {
        (0..self.planes.len() - 1).map(|plane| self.plane(plane))
    }

    /// Smallest and largest tile along the grid rows.
    #[cfg(feature = "gpu")]
    pub(crate) fn tile_rows(&self) -> [i32; 2] {
        let rows = self.entries.par_iter().map(|(key, _)| [key.tile[0]; 2]);
        rows.reduce(
            || [i32::MAX, i32::MIN],
            |a, b| [a[0].min(b[0]), a[1].max(b[1])],
        )
    }
}

/// Number of parts per thread that the entries are sorted in.
const PARTS_PER_THREAD: usize = 4;

/// Number of entries of each part that the cuts are chosen from.
const SAMPLES: usize = 64;

/// Joins parts and sorts their entries. Those with the same key stay in order.
///
/// Each part is sorted on its own and cut into pieces, at the same keys as all others. The pieces
/// between two cuts are then merged. Unlike in the sorts of Rayon, no step over all entries is left
/// to a single thread.
fn sort(mut parts: Vec<Vec<Entry>>) -> Vec<Entry> {
    parts.par_iter_mut().for_each(|part| {
        part.shrink_to_fit();
        part.sort_by_key(|(key, _)| key.order());
    });
    let mut samples: Vec<_> = parts
        .iter()
        .flat_map(|part| part.iter().step_by(part.len().div_ceil(SAMPLES).max(1)))
        .map(|(key, _)| key.order())
        .collect();
    samples.sort_unstable();
    let distance = samples.len().div_ceil(parts.len().max(1)).max(1);
    let cuts: Vec<_> = samples.into_iter().step_by(distance).skip(1).collect();
    let mut pieces: Vec<_> = parts.par_iter().map(|part| cut(part, &cuts)).collect();

    let total = parts.iter().map(Vec::len).sum();
    let mut sorted: Vec<_> = rayon::iter::repeat_n(Entry::default(), total).collect();
    let mut rest = &mut sorted[..];
    let mut jobs = Vec::new();
    for _ in 0..=cuts.len() {
        let pieces: Vec<_> = pieces.iter_mut().filter_map(Iterator::next).collect();
        let count = pieces.iter().map(|piece| piece.len()).sum();
        jobs.push((pieces, rest.split_off_mut(..count).unwrap_or_default()));
    }
    jobs.into_par_iter().for_each(|(pieces, target)| {
        for (target, &entry) in target.iter_mut().zip(pieces.into_iter().flatten()) {
            *target = entry;
        }
        target.sort_by_key(|(key, _)| key.order());
    });
    sorted
}

/// Cuts sorted entries before each of the given positions, which are sorted too.
fn cut<'p>(mut rest: Entries<'p>, cuts: &[u128]) -> std::vec::IntoIter<Entries<'p>> {
    let mut pieces = Vec::with_capacity(cuts.len() + 1);
    for &cut in cuts {
        let (piece, remainder) = rest.split_at(rest.partition_point(|(key, _)| key.order() < cut));
        pieces.push(piece);
        rest = remainder;
    }
    pieces.push(rest);
    pieces.into_iter()
}

/// Appends the spans of one row.
fn split_row(
    baselines: &Coordinates<'_>,
    layout: &Layout,
    row: usize,
    tile: impl Fn(i32) -> i32,
    selected: impl Fn(usize) -> bool,
    entries: &mut Vec<(Key, Span)>,
) {
    let frequencies = baselines.band(baselines.band_of_row(row));
    let offset = baselines.visibility_range(row).start;
    let frame = layout.frame(baselines.uvw(row));
    let key = |channel: usize| {
        let first = layout.place(&frame, frequencies[channel]).first;
        Key {
            plane: first[2].unsigned_abs(),
            tile: [tile(first[0]), tile(first[1])],
        }
    };
    let channels = 0..frequencies.len();
    for Range { mut start, end } in selected_runs(channels, |channel| selected(offset + channel)) {
        while start < end {
            // Every coordinate is monotonic in frequency, so equal keys are contiguous.
            let first = key(start);
            let next = start + 1 + leading(end - start - 1, |i| key(start + 1 + i) == first);
            entries.push((
                first,
                Span {
                    row: to_u32(row),
                    channel: to_u32(start),
                    count: to_u32(next - start),
                },
            ));
            start = next;
        }
    }
}

/// The longest runs of channels that are all selected.
pub(crate) fn selected_runs(
    channels: Range<usize>,
    selected: impl Fn(usize) -> bool,
) -> impl Iterator<Item = Range<usize>> {
    let mut rest = channels;
    std::iter::from_fn(move || {
        let start = rest.find(|&channel| selected(channel))?;
        let end = rest.end;
        let end = rest.find(|&channel| !selected(channel)).unwrap_or(end);
        Some(start..end)
    })
}

/// Number of leading indices below `len` that satisfy `predicate`, which must not hold again
/// after it first fails.
fn leading(len: usize, predicate: impl Fn(usize) -> bool) -> usize {
    let mut step = 1;
    while step <= len && predicate(step - 1) {
        step *= 2;
    }
    // The answer lies in [step / 2, min(step − 1, len)].
    let (mut low, mut high) = (step / 2, (step - 1).min(len));
    while low < high {
        let middle = low.midpoint(high);
        if predicate(middle) {
            low = middle + 1;
        } else {
            high = middle;
        }
    }
    low
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "plans reject more rows or channels than fit"
)]
const fn to_u32(x: usize) -> u32 {
    x as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cells_and_tiles_may_be_negative() {
        assert_eq!(split_cell(-1), (-1, 31));
        assert_eq!(split_cell(33), (1, 1));
        assert_eq!(tile_origin(-1, 100), 100 - TILE);
        assert_eq!(tile_origin(4, 100), 4 * TILE - 100);
    }

    #[test]
    fn sort_is_stable() {
        let entry = |i: u32| {
            let random = i.wrapping_mul(0x9e37_79b1);
            let tile = [random >> 30, (random >> 27) % 8].map(|x| x.cast_signed() - 2);
            let plane = (random >> 24) % 8;
            let span = Span {
                row: i,
                ..Span::default()
            };
            (Key { plane, tile }, span)
        };
        for lengths in [&[][..], &[0], &[1], &[0, 5000, 0, 1, 700], &[300; 40]] {
            let mut rows = 0..;
            let parts: Vec<Vec<_>> = lengths
                .iter()
                .map(|&length| rows.by_ref().take(length).map(entry).collect())
                .collect();
            let mut expected = parts.concat();
            expected.sort();
            assert_eq!(sort(parts), expected);
        }
    }

    #[test]
    fn runs_are_as_long_as_possible() {
        let runs = |pattern: &str| -> Vec<_> {
            let selected = |i: usize| pattern.as_bytes()[i] == b'1';
            let runs = selected_runs(0..pattern.len(), selected);
            runs.map(|run| [run.start, run.end]).collect()
        };
        assert_eq!(runs(""), [[0; 2]; 0]);
        assert_eq!(runs("00"), [[0; 2]; 0]);
        assert_eq!(runs("111"), [[0, 3]]);
        assert_eq!(runs("0110100"), [[1, 3], [4, 5]]);
        assert_eq!(runs("10011"), [[0, 1], [3, 5]]);
    }

    #[test]
    fn leading_counts_the_prefix() {
        for len in 0..40 {
            for prefix in 0..=len {
                assert_eq!(leading(len, |i| i < prefix), prefix);
            }
        }
    }
}
