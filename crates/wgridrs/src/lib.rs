//! Gridding and degridding of radio interferometric visibilities.
//!
//! A [`Planner`] combines the coordinates of the visibilities ([`Baselines`]) with the pixels to
//! image ([`ImageGeometry`]) and makes a [`Plan`], which grids and degrids.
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
pub use plan::{Plan, Planner};
pub use real::Real;
