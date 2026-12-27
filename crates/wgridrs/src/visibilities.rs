//! Visibilities in the form that belongs on the grid.

use num_complex::Complex;

use crate::Real;
use crate::baselines::Coordinates;
use crate::index::Span;
use crate::layout::{Layout, RowFrame};
use crate::plan::Run;
use crate::real::convert;
use crate::shared::Chunks;

/// Stores the visibilities of a run in a slice, whose elements are initially zero. All correlations of a
/// channel are next to each other.
pub(crate) type Source<'s, T> = dyn Fn(Run, &mut [Complex<T>]) + Sync + 's;

/// Number of consecutive visibilities that share a lock when they are written.
pub(crate) const OUTPUT_CHUNK: usize = 1024;

/// Converts visibilities to and from the gridded half of the uvw-space, with the image centre as
/// their phase centre and their weights applied.
///
/// The number of correlations `C` is one, or two for the diagonal of the coherency matrix. The adjoint
/// belongs to the reversed baseline, so that these elements only change by a conjugation.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Visibilities<'p, T> {
    pub(crate) baselines: &'p Coordinates<'p>,
    pub(crate) layout: &'p Layout,
    pub(crate) weights: Option<&'p [T]>,
}

impl<'p, T: Real> Visibilities<'p, T> {
    pub(crate) fn frame(&self, span: Span) -> RowFrame {
        self.layout.frame(self.baselines.uvw(span.row as usize))
    }

    /// Frequencies of the channels of `span`.
    pub(crate) fn frequencies(&self, span: Span) -> &'p [f64] {
        let band = self.baselines.band_of_row(span.row as usize);
        &self.baselines.band(band)[span.channels()]
    }

    /// Gets the visibilities of `span`. `values` must be zero.
    pub(crate) fn read<const C: usize>(
        &self,
        span: Span,
        source: &Source<'_, T>,
        values: &mut [[Complex<T>; C]],
    ) {
        let row = span.row as usize;
        let channels = span.channels();
        let offset = self.baselines.visibility_range(row).start;
        let indices = offset + channels.start..offset + channels.end;
        let run = Run {
            row,
            channels,
            indices: C * indices.start..C * indices.end,
        };
        source(run, values.as_flattened_mut());
        if (values.as_flattened().iter()).all(|&value| value == Complex::ZERO) {
            return;
        }
        let frame = self.frame(span);
        for value in values.iter_mut() {
            *value = value.map(|value| conjugate_if(value, frame.conjugate));
        }
        if self.layout.has_phase() {
            for (value, &frequency) in values.iter_mut().zip(self.frequencies(span)) {
                let phasor = T::phasor(Layout::phase(&frame, frequency));
                *value = value.map(|value| value * phasor);
            }
        }
        if let Some(weights) = self.weights {
            for (value, &weight) in values.iter_mut().zip(&weights[indices]) {
                *value = value.map(|value| value * weight);
            }
        }
    }

    /// Stores the visibilities of `span`.
    pub(crate) fn write<const C: usize, V: Real>(
        &self,
        span: Span,
        mut values: impl Iterator<Item = [Complex<T>; C]>,
        sink: &Chunks<'_, Complex<V>>,
    ) {
        const { assert!(OUTPUT_CHUNK.is_multiple_of(C), "whole channels in a chunk") }
        let size = sink.size() / C;
        let row = span.row as usize;
        let offset = self.baselines.visibility_range(row).start;
        let frequencies = self.baselines.band(self.baselines.band_of_row(row));
        let frame = self.frame(span);
        let mut channels = span.channels();
        while !channels.is_empty() {
            let chunk = (offset + channels.start) / size;
            let start = chunk * size;
            let end = channels.end.min(start + size - offset);
            let mut lock = sink.lock(chunk);
            let output = lock.as_chunks_mut::<C>().0;
            let part = &mut output[offset + channels.start - start..offset + end - start];
            for ((output, channel), mut value) in
                part.iter_mut().zip(channels.start..).zip(&mut values)
            {
                if self.layout.has_phase() {
                    let phasor = T::phasor(-Layout::phase(&frame, frequencies[channel]));
                    value = value.map(|value| value * phasor);
                }
                if let Some(weights) = self.weights {
                    let weight = weights[offset + channel];
                    value = value.map(|value| value * weight);
                }
                *output = value.map(|value| convert(conjugate_if(value, frame.conjugate)));
            }
            drop(lock);
            channels.start = end;
        }
    }
}

#[inline(always)]
fn conjugate_if<T: Real>(value: Complex<T>, conjugate: bool) -> Complex<T> {
    if conjugate { value.conj() } else { value }
}
