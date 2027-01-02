//! Memory needed by plans and transforms.

use rayon::prelude::*;

use crate::a_terms::{ATerms, Jones, Raster, is_finite};
#[cfg(feature = "gpu")]
use crate::gpu;
use crate::index::Index;
use crate::layout::MAX_CELLS;
use crate::patches::Subgrids;
use crate::taper::Probe;
use crate::{Device, Error, Image, Options, Real, WTerm, cost, cpu, kernel};

/// Upper bounds to the memory needed for a problem, in bytes.
///
/// They cover a plan and one transform at a time, but not the arrays that the caller provides or
/// receives, nor the memory of a GPU.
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
    if let Some(a_terms) = &options.a_terms {
        return with_a_terms::<T>(image, a_terms, options.device);
    }
    let w_correction = matches!(options.w_term, WTerm::Correct { .. });
    let depth = |support| if w_correction { support } else { 1 };
    let kernels = kernel::candidates::<T>(w_correction, options.epsilon, &options.oversampling)?;
    let mut memory = Memory {
        fixed: 0,
        per_visibility: Index::PEAK_PER_VISIBILITY,
    };
    for kernel in &kernels {
        let depth = depth(kernel.support);
        let cells = cost::grid_size(image.size, kernel, options.device);
        if cells.iter().any(|&cells| cells as f64 > MAX_CELLS) {
            return Err(Error::TooLarge("grid cells"));
        }
        let (fixed, per_visibility) = match options.device {
            Device::Cpu => (
                cpu::fixed_memory::<T>(image.size, cells, kernel.support, depth),
                cpu::per_visibility::<T>(depth),
            ),
            #[cfg(feature = "gpu")]
            Device::Gpu(_) => (
                gpu::fixed_memory::<T>(image.size, 1),
                gpu::per_visibility::<T>(),
            ),
            #[cfg(not(feature = "gpu"))]
            Device::Gpu(index) => return Err(Error::NoDevice(index)),
        };
        let per_visibility = Index::PER_VISIBILITY + per_visibility;
        memory.fixed = memory.fixed.max(fixed);
        memory.per_visibility = memory.per_visibility.max(per_visibility);
    }
    let cells = Raster::cells(image);
    if options.oversampling.contains(&Raster::OVERSAMPLING)
        && cells.iter().all(|&cells| cells as f64 <= MAX_CELLS)
    {
        let (fixed, per_visibility) = match options.device {
            Device::Cpu => {
                let raster = Raster {
                    cells,
                    size: Subgrids::SIZES[Subgrids::SIZES.len() - 1],
                };
                (
                    cpu::subgrids::fixed_memory::<T>(image.size, &raster, 1, 1),
                    0,
                )
            }
            #[cfg(feature = "gpu")]
            Device::Gpu(_) => (0, gpu::subgrids::per_visibility::<T>(1)),
            #[cfg(not(feature = "gpu"))]
            Device::Gpu(index) => return Err(Error::NoDevice(index)),
        };
        let per_visibility = Subgrids::PER_VISIBILITY + per_visibility;
        memory.fixed = memory.fixed.max(fixed);
        memory.per_visibility = (memory.per_visibility)
            .max(per_visibility)
            .max(Subgrids::PEAK_BY_POSITION);
    }
    Ok(memory)
}

fn with_a_terms<T: Real>(
    image: &Image,
    a_terms: &ATerms<'_>,
    device: Device,
) -> Result<Memory, Error> {
    let raster = Raster::new(image, a_terms.extent)?;
    let polarisation = a_terms.polarisation;
    let (fixed, per_visibility) = match device {
        Device::Cpu => (
            cpu::subgrids::fixed_memory::<T>(
                image.size,
                &raster,
                polarisation.correlations(),
                polarisation.images(),
            ),
            0,
        ),
        #[cfg(feature = "gpu")]
        Device::Gpu(_) => (
            gpu::fixed_memory::<T>(image.size, polarisation.images())
                + gpu::subgrids::fixed_memory(&a_terms.responses),
            gpu::subgrids::per_visibility::<T>(polarisation.correlations()),
        ),
        #[cfg(not(feature = "gpu"))]
        Device::Gpu(index) => return Err(Error::NoDevice(index)),
    };
    // If some are missing, a plan has a copy of its own.
    let copy = if a_terms
        .responses
        .par_iter()
        .all(|jones| jones.iter().all(is_finite))
    {
        0
    } else {
        size_of_val::<[Jones]>(&a_terms.responses)
    };
    Ok(Memory {
        // Only a plan that is being made needs the probe.
        fixed: copy + fixed.max(Probe::fixed_memory(&raster)),
        per_visibility: (Subgrids::PER_VISIBILITY + per_visibility).max(Subgrids::PEAK_BY_BASELINE),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The grid for subgrids has at most 2¹⁶ cells along each axis.
    #[test]
    fn images_can_be_too_large_for_subgrids() -> Result<(), Error> {
        let image = |size| Image {
            size: [size, 64],
            pixel_size: [1e-6; 2],
            ..Image::default()
        };
        let options = Options::<f32>::default();
        let [smaller, larger] = [52_428, 52_430].map(|size| memory(&image(size), &options));
        assert!(smaller?.fixed < 2 * larger?.fixed);
        Ok(())
    }
}
