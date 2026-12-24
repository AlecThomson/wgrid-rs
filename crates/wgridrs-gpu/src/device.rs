//! Access to devices.

use std::fmt;
use std::sync::LazyLock;

use bytemuck::Pod;
use cubecl::client::Client;
use cubecl::features::{AtomicUsage, EnumSet};
use cubecl::prelude::*;
use cubecl::server::Handle;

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
        if !accumulates
            || !properties.supports_type(T::elem_type_native())
            || !properties.supports_type(T::Turns::elem_type_native())
        {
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
        self.has_atomic::<T>(AtomicUsage::Add.into())
    }

    fn has_atomic<E: Scalar>(&self, usage: EnumSet<AtomicUsage>) -> bool {
        let element = Type::atomic(E::elem_type_native());
        let properties = self.client.properties();
        properties.atomic_type_usage(element).is_superset(usage)
    }

    /// Copies a slice to the device.
    pub(crate) fn upload<E: Pod>(&self, data: &[E]) -> Handle {
        self.client.create_from_slice(bytemuck::cast_slice(data))
    }

    /// Copies a buffer to the host.
    ///
    /// # Panics
    ///
    /// Panics if the device has failed.
    pub(crate) fn download<E: Pod>(&self, buffer: Handle) -> Vec<E> {
        match self.client.read_one(buffer) {
            Ok(bytes) => bytemuck::pod_collect_to_vec(&bytes),
            Err(error) => panic!("the GPU failed: {error}"),
        }
    }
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
