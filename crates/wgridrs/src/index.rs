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
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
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

/// The visibilities whose kernels start in the same tile and on the same w-plane.
///
/// Fields are declared in sorting order, which is the order of processing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Key {
    pub(crate) plane: u32,
    /// Tile along grid rows and columns. Tiles outside the grid wrap around.
    pub(crate) tile: [i32; 2],
}

/// Part of an [`Index`].
pub(crate) type Entries<'p> = &'p [(Key, Span)];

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
    entries: Vec<(Key, Span)>,
    /// Start of each w-plane in `entries`, followed by the total.
    planes: Vec<usize>,
}

impl Index {
    /// Upper bound to the memory needed per visibility while an index is made.
    ///
    /// The entries exist twice, and one of the copies may have spare capacity.
    pub(crate) const PEAK_PER_VISIBILITY: usize = 3 * Self::PER_VISIBILITY;

    /// Upper bound to the size of an index per visibility.
    pub(crate) const PER_VISIBILITY: usize = size_of::<(Key, Span)>();

    /// Groups the visibilities for which `selected`, given their index, is true.
    pub(crate) fn new(
        baselines: &Coordinates<'_>,
        layout: &Layout,
        selected: impl Fn(usize) -> bool + Sync,
    ) -> Self {
        let parts: Vec<Vec<_>> = (0..baselines.rows())
            .into_par_iter()
            .fold(Vec::new, |mut entries, row| {
                split_row(baselines, layout, row, &selected, &mut entries);
                entries
            })
            .collect();
        let mut entries = Vec::with_capacity(parts.iter().map(Vec::len).sum());
        for part in parts {
            entries.extend(part);
        }
        entries.par_sort_unstable();
        let planes = (0..=layout.plane_count())
            .map(|plane| entries.partition_point(|(key, _)| (key.plane as usize) < plane))
            .collect();
        Self { entries, planes }
    }

    /// Entries whose first w-plane is `plane`, in ascending order of tiles.
    pub(crate) fn plane(&self, plane: usize) -> Entries<'_> {
        &self.entries[self.planes[plane]..self.planes[plane + 1]]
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

/// Appends the spans of one row.
fn split_row(
    baselines: &Coordinates<'_>,
    layout: &Layout,
    row: usize,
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
            tile: [split_cell(first[0]).0, split_cell(first[1]).0],
        }
    };
    let mut start = 0;
    while start < frequencies.len() {
        if !selected(offset + start) {
            start += 1;
            continue;
        }
        let end = (start + 1..frequencies.len())
            .find(|&channel| !selected(offset + channel))
            .unwrap_or(frequencies.len());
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
    fn leading_counts_the_prefix() {
        for len in 0..40 {
            for prefix in 0..=len {
                assert_eq!(leading(len, |i| i < prefix), prefix);
            }
        }
    }
}
