//! Gridding and degridding of radio interferometric visibilities.
//!
//! [`plan`] prepares the transforms between visibilities at given coordinates ([`Baselines`]) and
//! an image ([`ImageGeometry`]). [`grid`] and [`degrid`] then apply them.
//!
//! ```
//! use num_complex::Complex;
//! use wgridrs::{Baselines, ImageGeometry, Options, degrid, grid, plan};
//!
//! # fn main() -> Result<(), wgridrs::Error> {
//! let uvw = [[100.0, 20.0, 5.0], [-30.0, 80.0, 12.0]];
//! let frequencies = [1.0e9, 1.1e9];
//! let baselines = Baselines::uniform(&uvw, &frequencies)?;
//! let geometry = ImageGeometry::new([64, 64], [1e-3, 1e-3])?;
//!
//! let plan = plan(baselines, &geometry, Options::default())?;
//! let image = grid(&plan, &[Complex::<f32>::ONE; 4]);
//! let visibilities = degrid(&plan, &image);
//! # assert_eq!(visibilities.len(), 4);
//! # Ok(())
//! # }
//! ```
//!
//! The work runs on the current [`rayon`] thread pool. To limit the number of threads, call the
//! library from within [`rayon::ThreadPool::install`].
//!
//! # Conventions
//!
//! A visibility at `(u, v, w)` wavelengths and a pixel at direction cosines `(l, m)` are
//! related by the phase `2π (u l + v m − w (n − 1))`, with `n = √(1 − l² − m²)`. Gridding
//! applies `exp(+i phase)` and degridding applies `exp(−i phase)`, which makes the two
//! operations adjoint. Images are stored with `m` varying fastest.

#![forbid(unsafe_code)]

mod baselines;
mod cost;
mod cpu;
mod error;
mod image;
mod index;
mod kernel;
mod layout;
mod phasor;
mod plan;
mod real;
mod shared;

pub use baselines::{Baselines, SPEED_OF_LIGHT};
#[cfg(feature = "subgrid-prototype")]
#[doc(hidden)]
pub use cpu::subgrid;
pub use error::Error;
pub use image::{ImageGeometry, WTerm, n_minus_one};
pub use plan::{Options, Plan, degrid, degrid_into, grid, grid_into, plan};
pub use real::Real;
