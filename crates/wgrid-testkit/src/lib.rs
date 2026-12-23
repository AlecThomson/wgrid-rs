//! Reference transforms and simulated observations for testing gridders.
//!
//! The transforms in [`direct`] and [`a_terms`] evaluate the measurement equation as an explicit
//! sum over all pixels and visibilities. They are far too slow for imaging, but have no
//! approximation beyond double-precision rounding, so gridders are tested against them.

pub mod a_terms;
mod compare;
pub mod direct;
mod jones;
mod phase;
mod simulate;

pub use compare::{Narrow, Sample, relative_l2};
pub use jones::Jones;
pub use simulate::{Array, Observation, random_phasors};
