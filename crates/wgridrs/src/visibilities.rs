//! Visibilities in the form that belongs on the grid.

use num_complex::Complex;

use crate::Real;
use crate::baselines::Coordinates;
use crate::index::Span;
use crate::layout::{Layout, RowFrame};
use crate::plan::Run;
use crate::real::convert;
use crate::shared::Chunks;

/// Stores the visibilities of a run in a slice, whose elements are initially zero.
pub(crate) type Source<'s, T> = dyn Fn(Run, &mut [Complex<T>]) + Sync + 's;

/// Number of consecutive visibilities that share a lock when they are written.
pub(crate) const OUTPUT_CHUNK: usize = 1024;

/// Converts visibilities to and from the gridded half of the uvw-space, with the image centre as
/// their phase centre and their weights applied.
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
    pub(crate) fn read(&self, span: Span, source: &Source<'_, T>, values: &mut [Complex<T>]) {
        let row = span.row as usize;
        let channels = span.channels();
        let offset = self.baselines.visibility_range(row).start;
        let indices = offset + channels.start..offset + channels.end;
        let run = Run {
            row,
            channels,
            indices: indices.clone(),
        };
        source(run, values);
        if values.iter().all(|&value| value == Complex::ZERO) {
            return;
        }
        let frame = self.frame(span);
        for value in values.iter_mut() {
            *value = conjugate_if(*value, frame.conjugate);
        }
        if self.layout.has_phase() {
            for (value, &frequency) in values.iter_mut().zip(self.frequencies(span)) {
                *value *= T::phasor(Layout::phase(&frame, frequency));
            }
        }
        if let Some(weights) = self.weights {
            for (value, &weight) in values.iter_mut().zip(&weights[indices]) {
                *value *= weight;
            }
        }
    }

    /// Stores the visibilities of `span`.
    pub(crate) fn write<V: Real>(
        &self,
        span: Span,
        mut values: impl Iterator<Item = Complex<T>>,
        sink: &Chunks<'_, Complex<V>>,
    ) {
        let row = span.row as usize;
        let offset = self.baselines.visibility_range(row).start;
        let frequencies = self.baselines.band(self.baselines.band_of_row(row));
        let frame = self.frame(span);
        let mut channels = span.channels();
        while !channels.is_empty() {
            let chunk = (offset + channels.start) / sink.size();
            let start = chunk * sink.size();
            let end = channels.end.min(start + sink.size() - offset);
            let mut output = sink.lock(chunk);
            let part = &mut output[offset + channels.start - start..offset + end - start];
            for ((output, channel), mut value) in
                part.iter_mut().zip(channels.start..).zip(&mut values)
            {
                if self.layout.has_phase() {
                    value *= T::phasor(-Layout::phase(&frame, frequencies[channel]));
                }
                if let Some(weights) = self.weights {
                    value *= weights[offset + channel];
                }
                *output = convert(conjugate_if(value, frame.conjugate));
            }
            drop(output);
            channels.start = end;
        }
    }
}

#[inline(always)]
fn conjugate_if<T: Real>(value: Complex<T>, conjugate: bool) -> Complex<T> {
    if conjugate { value.conj() } else { value }
}
