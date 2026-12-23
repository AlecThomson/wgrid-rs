//! Parallel writes to disjoint elements of a slice.

#![expect(
    unsafe_code,
    reason = "the borrow checker cannot express strided access"
)]

use std::marker::PhantomData;

/// A slice that several threads may write to, provided they never touch the same element.
///
/// Slices can only be split into contiguous parts, but grid columns and the visibilities of a
/// block are scattered.
#[derive(Debug)]
pub(crate) struct Scattered<'a, T> {
    start: *mut T,
    len: usize,
    slice: PhantomData<&'a mut [T]>,
}

// SAFETY: the caller of `write` guarantees that no two threads access the same element.
unsafe impl<T: Send> Sync for Scattered<'_, T> {}

impl<'a, T: Copy> Scattered<'a, T> {
    pub(crate) const fn new(slice: &'a mut [T]) -> Self {
        Self {
            start: slice.as_mut_ptr(),
            len: slice.len(),
            slice: PhantomData,
        }
    }

    /// Stores `value` at `index`.
    ///
    /// # Safety
    ///
    /// No other thread may write to `index` while `self` is shared.
    #[inline(always)]
    pub(crate) unsafe fn write(&self, index: usize, value: T) {
        assert!(index < self.len, "index {index} out of range");
        // SAFETY: the index is in range, and the caller rules out data races.
        unsafe { self.start.add(index).write(value) };
    }
}
