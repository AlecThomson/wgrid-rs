//! Gridding and degridding of radio interferometric visibilities.
//!
//! [`plan`] prepares the transforms between visibilities at given coordinates ([`Baselines`]) and
//! an image ([`Image`]). [`grid`] and [`degrid`] then apply them.
//!
//! ```
//! use num_complex::Complex;
//! use wgridrs::{Baselines, Image, Options, degrid, grid, plan};
//!
//! # fn main() -> Result<(), wgridrs::Error> {
//! let uvw = [[100.0, 20.0, 5.0], [-30.0, 80.0, 12.0]];
//! let frequencies = [1.0e9, 1.1e9];
//! let baselines = Baselines {
//!     uvw: (&uvw).into(),
//!     frequencies: (&frequencies).into(),
//!     ..Baselines::default()
//! };
//! let image = Image {
//!     size: [64, 64],
//!     pixel_size: [1e-3, 1e-3],
//!     ..Image::default()
//! };
//!
//! let plan = plan(baselines, &image, Options::default())?;
//! let dirty = grid(&plan, &[Complex::<f32>::ONE; 4])?;
//! let visibilities = degrid(&plan, &dirty)?;
//! # assert_eq!(visibilities.len(), 4);
//! # Ok(())
//! # }
//! ```
//!
//! The work runs on the current [`rayon`] thread pool. To limit the number of threads, call the
//! library from within [`rayon::ThreadPool::install`]. With [`Device::Gpu`], the pool only prepares the
//! visibilities.
//!
//! # Conventions
//!
//! A visibility at `(u, v, w)` wavelengths and a pixel at direction cosines `(l, m)` are
//! related by the phase `2π (u l + v m − w (n − 1))`, with `n = √(1 − l² − m²)`. Gridding
//! applies `exp(+i phase)` and degridding applies `exp(−i phase)`, which makes the two
//! operations adjoint. Images are stored with `m` varying fastest.

#![forbid(unsafe_code)]

mod a_terms;
mod baselines;
mod correct;
mod cost;
mod cpu;
mod device;
mod error;
#[cfg(feature = "gpu")]
mod gpu;
mod image;
mod index;
mod kernel;
mod layout;
mod memory;
#[cfg(feature = "gpu")]
mod patches;
mod phasor;
mod plan;
mod real;
mod shared;
#[cfg(any(feature = "gpu", feature = "subgrid-prototype"))]
mod taper;
mod visibilities;

pub use a_terms::{ATerms, Polarisation, raster};
pub use baselines::{Bands, Baselines, SPEED_OF_LIGHT};
#[cfg(feature = "subgrid-prototype")]
#[doc(hidden)]
pub use cpu::subgrid;
pub use device::Device;
pub use error::Error;
pub use image::{Image, WTerm, n_minus_one};
pub use memory::{Memory, memory};
pub use plan::{Options, Plan, Run, degrid, degrid_into, grid, grid_from, grid_into, plan};
pub use real::Real;

/// Version of the library, such as `0.1.0`.
///
/// Builds from a git checkout that are not a release add the commit, as in `0.0.0+gabc1234`, and
/// `.dirty` if there were uncommitted changes.
pub const VERSION: &str = env!("WGRIDRS_VERSION");
