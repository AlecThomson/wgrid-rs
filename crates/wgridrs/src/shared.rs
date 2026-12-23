//! Parallel writes to scattered parts of a slice.

use std::sync::{Mutex, MutexGuard, PoisonError};

/// A slice divided into chunks with a lock each.
///
/// Grid columns, tiles and the visibilities of a block are not contiguous, so that threads
/// cannot simply be given separate parts of a slice.
#[derive(Debug)]
pub(crate) struct Chunks<'a, T> {
    locks: Vec<Mutex<&'a mut [T]>>,
    size: usize,
}

impl<'a, T> Chunks<'a, T> {
    /// Divides `slice` into chunks of `size` elements. The last one may be shorter.
    pub(crate) fn new(slice: &'a mut [T], size: usize) -> Self {
        Self {
            locks: slice.chunks_mut(size).map(Mutex::new).collect(),
            size,
        }
    }

    /// Number of elements per chunk.
    pub(crate) const fn size(&self) -> usize {
        self.size
    }

    /// Locks a chunk. A thread must not hold more than one, to rule out deadlocks.
    pub(crate) fn lock(&self, chunk: usize) -> MutexGuard<'_, &'a mut [T]> {
        // The elements are plain numbers, which a panic elsewhere cannot corrupt.
        self.locks[chunk]
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }
}
