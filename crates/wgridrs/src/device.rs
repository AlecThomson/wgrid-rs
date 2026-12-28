//! Choice of the device that runs the transforms.

use crate::cost::smooth_at_least;
use crate::{Error, Real};

/// Where [`grid`](crate::grid) and [`degrid`](crate::degrid) run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum Device {
    /// The CPU, with the threads of the current [`rayon`] pool.
    #[default]
    Cpu,
    /// A GPU, by its index among those that are found.
    ///
    /// This needs one of the features `cuda` (NVIDIA), `hip` (AMD), `metal` (Apple) and `vulkan`.
    /// `metal` has only single precision.
    Gpu(usize),
}

/// A device that is ready for use.
#[derive(Debug, Clone)]
pub(crate) enum Backend {
    Cpu,
    #[cfg(feature = "gpu")]
    Gpu(wgridrs_gpu::Device),
}

#[cfg_attr(
    not(feature = "gpu"),
    expect(
        clippy::missing_const_for_fn,
        reason = "opening and checking a GPU are not constant"
    )
)]
impl Backend {
    pub(crate) fn open(device: Device) -> Result<Self, Error> {
        match device {
            Device::Cpu => Ok(Self::Cpu),
            #[cfg(feature = "gpu")]
            Device::Gpu(index) => Ok(Self::Gpu(wgridrs_gpu::Device::open(index)?)),
            #[cfg(not(feature = "gpu"))]
            Device::Gpu(index) => Err(Error::NoDevice(index)),
        }
    }

    /// Checks that the device can hold a grid and an image of these sizes.
    #[cfg_attr(
        not(feature = "gpu"),
        expect(
            clippy::unnecessary_wraps,
            clippy::extra_unused_type_parameters,
            unused_variables,
            reason = "the CPU has no limits"
        )
    )]
    pub(crate) fn check<T: Real>(
        &self,
        cells: [usize; 2],
        pixels: [usize; 2],
        support: usize,
    ) -> Result<(), Error> {
        match self {
            Self::Cpu => Ok(()),
            #[cfg(feature = "gpu")]
            Self::Gpu(device) => {
                let shared = wgridrs_gpu::Convolution::shared_memory::<T::Number>(support);
                Ok(wgridrs_gpu::Stack::check::<T::Number>(
                    device, cells, pixels, 1, shared, 0,
                )?)
            }
        }
    }
}

impl Device {
    /// Smallest even number of cells that is not below `minimum` and that the device transforms
    /// fast.
    pub(crate) fn cells_at_least(self, minimum: usize) -> usize {
        match self {
            Self::Cpu => 2 * smooth_at_least(minimum.div_ceil(2).max(8)),
            // Plans reject the largest number.
            Self::Gpu(_) => gpu_cells_at_least(minimum).unwrap_or(usize::MAX),
        }
    }
}

/// Like `wgridrs_gpu::size_at_least`, but also available in builds that do not support GPUs, because
/// the directions of [`raster`](crate::raster) depend on it.
fn gpu_cells_at_least(minimum: usize) -> Option<usize> {
    /// Leaves room for a tile and the kernel.
    const MIN_CELLS: usize = 64;
    const MAX_CELLS: usize = 1 << 16;
    /// Sizes of butterflies, of which each axis takes four.
    const RADICES: [usize; 10] = [1, 2, 3, 4, 5, 7, 8, 11, 13, 16];
    fn is_product(size: usize, factors: usize) -> bool {
        let divides = |radix: &&usize| size.is_multiple_of(**radix);
        size == 1
            || factors > 0
                && (RADICES.iter().filter(divides))
                    .any(|radix| is_product(size / radix, factors - 1))
    }
    let first = minimum.max(MIN_CELLS).checked_next_multiple_of(2)?;
    (first..=MAX_CELLS)
        .step_by(2)
        .find(|&size| is_product(size, 4))
}

#[cfg(all(test, feature = "gpu"))]
mod tests {
    use super::gpu_cells_at_least;

    #[test]
    fn grid_sizes_suit_the_transforms_of_gpus() {
        let mut minimum = 64;
        while let Some(size) = gpu_cells_at_least(minimum) {
            assert_eq!(wgridrs_gpu::size_at_least(minimum), Some(size));
            minimum = size + 1;
        }
        assert_eq!(wgridrs_gpu::size_at_least(minimum), None);
        assert_eq!(gpu_cells_at_least(usize::MAX), None);
    }
}

#[cfg(feature = "gpu")]
impl From<wgridrs_gpu::Error> for Error {
    fn from(error: wgridrs_gpu::Error) -> Self {
        match error {
            wgridrs_gpu::Error::Missing(index) => Self::NoDevice(index),
            wgridrs_gpu::Error::Precision(name) => Self::DevicePrecision(name),
            wgridrs_gpu::Error::Memory(bytes) => Self::DeviceMemory(bytes),
            wgridrs_gpu::Error::Failed(reason) => Self::DeviceFailed(reason),
        }
    }
}
