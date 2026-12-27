//! Access to devices.

use std::fmt;
use std::marker::PhantomData;
use std::mem::MaybeUninit;
use std::pin::Pin;
use std::sync::{LazyLock, Mutex, PoisonError};

use bytemuck::Pod;
use bytemuck::allocation::zeroed_vec;
use cubecl::bytes::{AccessError, AccessPolicy, AllocationController, AllocationProperty, Bytes};
use cubecl::client::Client;
use cubecl::features::{AtomicUsage, EnumSet};
use cubecl::future::reader::read_sync;
use cubecl::prelude::*;
use cubecl::server::{Handle, IoError, ServerError};
use cubecl_environment::stream::StreamId;

/// Units per workgroup that every device supports.
pub(crate) const UNITS: usize = 256;

/// Why a device cannot be used, or has failed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// There is no device with this index.
    Missing(usize),
    /// The device cannot calculate with this type, or not add to it atomically.
    Precision(&'static str),
    /// A buffer or a workgroup needs this many bytes, and the device does not have them.
    Memory(usize),
    /// Something else went wrong while the device was working.
    Failed(String),
}

impl From<ServerError> for Error {
    fn from(error: ServerError) -> Self {
        match error {
            ServerError::Unwritten { root, .. } => (*root).into(),
            // The first is the one to report, because the others may follow from it.
            ServerError::Several { mut errors, .. } if !errors.is_empty() => {
                errors.swap_remove(0).into()
            }
            ServerError::Io(
                IoError::OutOfMemory { size, .. } | IoError::BufferTooBig { size, .. },
            ) => Self::Memory(size.try_into().unwrap_or(usize::MAX)),
            error => Self::Failed(error.to_string()),
        }
    }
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

/// Runs `f` with GPU memory that no other call uses at the time.
///
/// Calls that follow each other use the same memory. Without this, `CubeCL` reserves memory for each
/// thread that uses a device, and keeps it when the thread ends.
pub fn with_stream<R>(f: impl FnOnce() -> R) -> R {
    static IDLE: Mutex<Vec<StreamId>> = Mutex::new(Vec::new());

    struct Lease(StreamId);

    impl Drop for Lease {
        fn drop(&mut self) {
            let mut idle = IDLE.lock().unwrap_or_else(PoisonError::into_inner);
            idle.push(self.0);
        }
    }

    let idle = IDLE.lock().unwrap_or_else(PoisonError::into_inner).pop();
    let lease = Lease(idle.unwrap_or_else(StreamId::allocate));
    lease.0.executes(f)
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

    /// Checks that the device supports a precision, and sizes in bytes: of the largest buffer, of all
    /// that are needed together, and of the memory that a workgroup shares.
    pub(crate) fn check<T: Real>(
        &self,
        largest: usize,
        total: usize,
        shared: usize,
    ) -> Result<(), Error> {
        let properties = self.client.properties();
        let accumulates = self.adds_atomically::<T>()
            || self.has_atomic::<T::Turns>(AtomicUsage::LoadStore | AtomicUsage::CompareExchange);
        if !accumulates || !self.supports::<T>() || !self.supports::<T::Turns>() {
            return Err(Error::Precision(T::NAME));
        }
        // For these, pages are smaller than what the driver can allocate, see [`Self::allocate`].
        let is_limited = !matches!(self.client.name(), "cuda" | "hip");
        if is_limited && largest as u64 > properties.memory.max_page_size {
            return Err(Error::Memory(largest));
        }
        // Leaves a tenth for the visibilities and the driver.
        let available = properties.memory.max_memory().map(|max| max / 10 * 9);
        if available.is_some_and(|available| total as u64 > available) {
            return Err(Error::Memory(total));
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

    /// Memory to prepare `count` elements for the device in. Its content is unspecified.
    #[must_use]
    pub fn staging<E: Pod + Send + Sync>(&self, count: usize) -> Staging<E> {
        let pinned = self.pinned(count * size_of::<E>());
        Staging {
            bytes: pinned.unwrap_or_else(|| Bytes::from_elems(zeroed_vec::<E>(count))),
            element: PhantomData,
        }
    }

    /// Host memory that the device can read, unless it is too small or there is none.
    fn pinned(&self, size: usize) -> Option<Bytes> {
        if size < MIN_PINNED {
            return None;
        }
        // SAFETY: Nothing can read these bytes, because `Blank` refuses access to them.
        let mut bytes = unsafe { Bytes::from_controller(Box::new(Blank), size) };
        self.client.staging(std::iter::once(&mut bytes), false);
        (bytes.property() != AllocationProperty::Other).then_some(bytes)
    }

    /// Memory on the device. Its content is unspecified.
    pub(crate) fn allocate(&self, size: usize) -> Handle {
        if size as u64 > self.client.properties().memory.max_page_size {
            // `CubeCL` limits its pages to a quarter of the memory. This is not part of one.
            self.client
                .memory_dedicated_allocation((), |()| self.client.empty(size))
        } else {
            self.client.empty(size)
        }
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

/// Smallest size in bytes of pinned memory. To get it, the host has to wait until all commands so
/// far are encoded.
const MIN_PINNED: usize = 1 << 20;

/// Host memory for data on their way to the device.
///
/// It is pinned if possible, so that the device can read it. Other memory is copied first, by a
/// single thread.
pub struct Staging<E> {
    bytes: Bytes,
    element: PhantomData<E>,
}

impl<E> fmt::Debug for Staging<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Staging").finish_non_exhaustive()
    }
}

impl<E: Pod> Staging<E> {
    /// The elements.
    pub fn as_mut_slice(&mut self) -> &mut [E] {
        bytemuck::cast_slice_mut(&mut self.bytes)
    }

    pub(crate) fn len(&self) -> usize {
        self.bytes.len() / size_of::<E>()
    }

    pub(crate) fn send(self, device: &Device) -> Handle {
        device.client.create(self.bytes)
    }
}

/// Stands for bytes without content.
///
/// Pinned memory is only available as a copy of other bytes. This makes that copy do nothing.
struct Blank;

impl AllocationController for Blank {
    fn alloc_align(&self) -> usize {
        1
    }

    fn property(&self) -> AllocationProperty {
        AllocationProperty::Other
    }

    unsafe fn memory_mut(
        &mut self,
        _policy: AccessPolicy,
    ) -> Result<&mut [MaybeUninit<u8>], AccessError> {
        Err(AccessError::WouldCopy)
    }

    fn memory(&self, _policy: AccessPolicy) -> Result<&[MaybeUninit<u8>], AccessError> {
        Err(AccessError::WouldCopy)
    }

    unsafe fn copy_into(&self, _buffer: &mut [u8]) {}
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
    /// # Errors
    ///
    /// Fails if the device has failed at any step that the data depend on. It skips those that come
    /// after the failure. Other data are not affected.
    pub fn read<R>(self, f: impl FnOnce(&[E]) -> R) -> Result<R, Error> {
        let buffers = read_sync(self.bytes)?;
        Ok(f(bytemuck::cast_slice(&buffers[0])))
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
