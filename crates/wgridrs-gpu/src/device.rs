//! Access to devices.

use std::fmt;
use std::marker::PhantomData;
use std::pin::Pin;
use std::sync::LazyLock;

use bytemuck::Pod;
use cubecl::bytes::Bytes;
use cubecl::client::Client;
use cubecl::features::{AtomicUsage, EnumSet};
use cubecl::future::reader::read_sync;
use cubecl::prelude::*;
use cubecl::server::{Handle, ServerError};

/// Units per workgroup that every device supports.
pub(crate) const UNITS: usize = 256;

/// Why a device cannot be used.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// There is no device with this index.
    Missing(usize),
    /// The device cannot calculate with this type, or not add to it atomically.
    Precision(&'static str),
    /// A buffer or a workgroup needs this many bytes, and the device allows fewer.
    Memory(usize),
}

/// What the kernels need to know about a floating-point type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Precision {
    /// Number of Taylor terms for sines and cosines.
    pub(crate) terms: usize,
    /// Number of bits of [`Real::Turns`].
    pub(crate) turn_bits: i32,
}

/// Floating-point type of the kernels.
pub trait Real: Float + CubeElement + Pod {
    /// Integer that holds the fraction of a turn. It wraps around once per turn.
    type Turns: Int + CubeElement + Pod;

    /// Name for messages.
    const NAME: &'static str;

    #[doc(hidden)]
    const PRECISION: Precision;

    /// Rounds to this precision.
    fn narrow(value: f64) -> Self;

    /// Keeps the fraction of a number of turns.
    fn turns(value: f64) -> Self::Turns;
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "rounding and wrapping are intended, and fractions are positive"
)]
mod real {
    use super::{Precision, Real};

    impl Real for f32 {
        type Turns = u32;
        const NAME: &'static str = "f32";
        const PRECISION: Precision = Precision {
            terms: 7,
            turn_bits: 32,
        };

        fn narrow(value: f64) -> Self {
            value as Self
        }

        fn turns(value: f64) -> u32 {
            ((value - value.floor()) * 2.0_f64.powi(32)).round() as u64 as u32
        }
    }

    impl Real for f64 {
        type Turns = u64;
        const NAME: &'static str = "f64";
        const PRECISION: Precision = Precision {
            terms: 11,
            turn_bits: 64,
        };

        fn narrow(value: f64) -> Self {
            value
        }

        fn turns(value: f64) -> u64 {
            ((value - value.floor()) * 2.0_f64.powi(64)) as u128 as u64
        }
    }
}

/// A GPU.
#[derive(Clone)]
pub struct Device {
    pub(crate) client: Client,
}

impl fmt::Debug for Device {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Device").field(&self.client.name()).finish()
    }
}

impl Device {
    /// Opens a device by its index among those that the enabled features find.
    ///
    /// # Errors
    ///
    /// Fails if there is no such device.
    pub fn open(index: usize) -> Result<Self, Error> {
        // Once only, because looking for devices creates and destroys a Vulkan instance, which can
        // crash other threads that use Vulkan at the time.
        static DEVICES: LazyLock<Vec<cubecl::Device>> =
            LazyLock::new(cubecl::Device::enumerate_all);
        let device = DEVICES.get(index).ok_or(Error::Missing(index))?;
        Ok(Self {
            client: device.client(),
        })
    }

    /// Checks that the device supports a precision, and memory of a size in bytes for a buffer and
    /// for a workgroup.
    pub(crate) fn check<T: Real>(&self, buffer: usize, shared: usize) -> Result<(), Error> {
        let properties = self.client.properties();
        let accumulates = self.adds_atomically::<T>()
            || self.has_atomic::<T::Turns>(AtomicUsage::LoadStore | AtomicUsage::CompareExchange);
        if !accumulates || !self.supports::<T>() || !self.supports::<T::Turns>() {
            return Err(Error::Precision(T::NAME));
        }
        if buffer as u64 > properties.memory.max_page_size {
            return Err(Error::Memory(buffer));
        }
        if shared > properties.hardware.max_shared_memory_size {
            return Err(Error::Memory(shared));
        }
        Ok(())
    }

    /// Whether one instruction adds to a number that several workgroups share.
    pub(crate) fn adds_atomically<T: Real>(&self) -> bool {
        // On AMD GPUs, CubeCL supports this in double precision too, but does not report it.
        self.has_atomic::<T>(AtomicUsage::Add.into()) || self.client.name() == "hip"
    }

    fn has_atomic<E: Scalar>(&self, usage: EnumSet<AtomicUsage>) -> bool {
        let element = Type::atomic(E::elem_type_native());
        let properties = self.client.properties();
        properties.atomic_type_usage(element).is_superset(usage)
    }

    /// Whether the device can calculate with this type.
    pub(crate) fn supports<E: Scalar>(&self) -> bool {
        self.client
            .properties()
            .supports_type(E::elem_type_native())
    }

    /// Moves data to the device.
    pub(crate) fn upload<E: Pod + Send + Sync>(&self, data: Vec<E>) -> Handle {
        self.client.create(Bytes::from_elems(data))
    }

    /// Starts to copy a buffer to the host.
    pub(crate) fn download<E: Pod>(&self, buffer: Handle) -> Download<'_, E> {
        Download {
            bytes: Box::pin(self.client.read_async(vec![buffer])),
            element: PhantomData,
        }
    }
}

type Read<'d> = dyn Future<Output = Result<Vec<Bytes>, ServerError>> + Send + 'd;

/// Data on its way to the host. The device can go on working.
pub struct Download<'d, E> {
    bytes: Pin<Box<Read<'d>>>,
    element: PhantomData<E>,
}

impl<E> fmt::Debug for Download<'_, E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Download").finish_non_exhaustive()
    }
}

impl<E: Pod> Download<'_, E> {
    /// Waits for the data, and passes them to a function.
    ///
    /// # Panics
    ///
    /// Panics if the device has failed.
    pub fn read<R>(self, f: impl FnOnce(&[E]) -> R) -> R {
        match read_sync(self.bytes) {
            Ok(buffers) => f(bytemuck::cast_slice(&buffers[0])),
            Err(error) => panic!("the GPU failed: {error}"),
        }
    }
}

/// Index of the workgroup, in a kernel launched with [`workgroups`].
#[cube]
pub(crate) fn group() -> usize {
    CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize
}

/// At least `count` workgroups, within the limit of 65535 along each axis.
pub(crate) fn workgroups(count: usize) -> CubeCount {
    let x = count.clamp(1, 1 << 15);
    CubeCount::Static(to_u32(x), to_u32(count.div_ceil(x)), 1)
}

/// Converts a number of cells or visibilities in a buffer.
#[expect(
    clippy::cast_possible_truncation,
    reason = "buffers with more elements do not fit into memory"
)]
pub(crate) const fn to_u32(x: usize) -> u32 {
    x as u32
}
