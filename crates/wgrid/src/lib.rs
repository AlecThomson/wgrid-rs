//! Gridding and degridding of radio interferometric visibilities.
//!
//! The crate currently defines the validated problem description shared by every backend:
//! where the visibilities lie ([`Baselines`]), which pixels to image ([`ImageGeometry`]) and
//! how to treat the w-term ([`WTerm`]).
//!
//! # Conventions
//!
//! A visibility at `(u, v, w)` wavelengths and a pixel at direction cosines `(l, m)` are
//! related by the phase `2π (u l + v m − w (n − 1))`, with `n = √(1 − l² − m²)`. Gridding
//! applies `exp(+i phase)` and degridding applies `exp(−i phase)`, which makes the two
//! operations adjoint. Images are stored with `m` varying fastest.

mod baselines;
mod error;
mod image;

pub use baselines::{Baselines, SPEED_OF_LIGHT};
pub use error::Error;
pub use image::{ImageGeometry, WTerm, n_minus_one};
