//! The part of `wgridrs` that runs on GPUs: gridding on w-planes, Fourier transforms and w-screens.
//!
//! This is an internal crate. `wgridrs` works out where each visibility falls, and applies the final
//! correction to the image. It passes plain arrays, so that nothing here depends on its types.
//!
//! The kernels are written in Rust with [`cubecl`], which compiles them for the GPUs of several
//! vendors at run time.

#![expect(
    unsafe_code,
    reason = "kernels run without bounds checks, which would slow them down"
)]
#![expect(
    clippy::missing_const_for_fn,
    reason = "functions of kernels only look as if they could be constant"
)]

mod arithmetic;
mod device;
mod fft;
mod sampling;
mod sky;
mod stack;
#[cfg(feature = "subgrid-prototype")]
mod subgrid;

pub use device::{Device, Download, Error, Precision, Real, Staging, with_stream};
pub use fft::size_at_least;
pub use sampling::{Chunk, MAX_CHUNK, Samples, TILE};
pub use sky::{Sky, SkyBuffers};
pub use stack::{Batch, Direction, Screen, Shape, Stack, Window};
#[cfg(feature = "subgrid-prototype")]
#[doc(hidden)]
pub use subgrid::{Raster, Subgrid, SubgridSamples, Subgridder};
