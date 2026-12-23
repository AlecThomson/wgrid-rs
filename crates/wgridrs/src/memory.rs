//! Memory needed by plans and transforms.

use crate::index::Index;
use crate::layout::MAX_CELLS;
use crate::{Error, Image, Options, Real, WTerm, cost, cpu, kernel};

/// Upper bounds to the memory needed for a problem, in bytes.
///
/// They cover a plan and one transform at a time, but not the arrays that the caller provides or
/// receives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Memory {
    /// Memory that does not depend on the number of visibilities.
    pub fixed: usize,
    /// Memory for each visibility that is used.
    pub per_visibility: usize,
}

/// Estimates memory before the coordinates of the visibilities are known, for example to decide how
/// many visibilities to process at once.
///
/// It assumes the least favourable coordinates. Most problems need less, especially if they have
/// many channels. A lower limit to the oversampling gives a lower estimate. The result depends on
/// the number of threads of the current [`rayon`] pool.
///
/// # Errors
///
/// Fails if the image is not valid or too large, or if the accuracy is out of reach.
pub fn memory<T: Real>(image: &Image, options: &Options<'_, T>) -> Result<Memory, Error> {
    image.check()?;
    let w_correction = matches!(options.w_term, WTerm::Correct { .. });
    let depth = |support| if w_correction { support } else { 1 };
    let kernels = kernel::candidates::<T>(w_correction, options.epsilon, &options.oversampling)?;
    let mut memory = Memory {
        fixed: 0,
        per_visibility: Index::PEAK_PER_VISIBILITY,
    };
    for kernel in &kernels {
        let depth = depth(kernel.support);
        let cells = cost::grid_size(image.size, kernel);
        if cells.iter().any(|&cells| cells as f64 > MAX_CELLS) {
            return Err(Error::TooLarge("grid cells"));
        }
        let fixed = cpu::fixed_memory::<T>(image.size, cells, kernel.support, depth);
        let per_visibility = Index::PER_VISIBILITY + cpu::per_visibility::<T>(depth);
        memory.fixed = memory.fixed.max(fixed);
        memory.per_visibility = memory.per_visibility.max(per_visibility);
    }
    Ok(memory)
}
