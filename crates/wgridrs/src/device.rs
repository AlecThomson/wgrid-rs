//! Choice of the device that runs the transforms.

use crate::cost::smooth_at_least;
#[cfg(feature = "gpu")]
use crate::gpu;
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
                    device, cells, pixels, shared, 0,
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
            #[cfg(feature = "gpu")]
            // Plans reject the largest number.
            Self::Gpu(_) => {
                wgridrs_gpu::size_at_least(minimum.max(gpu::MIN_CELLS)).unwrap_or(usize::MAX)
            }
            #[cfg(not(feature = "gpu"))]
            Self::Gpu(_) => minimum,
        }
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
