//! Checks that the memory of a GPU does not fill up over many calls.
//!
//! This is the only test in the file, because others would use the GPU at the same time.

#![cfg(feature = "gpu")]

use std::thread;

use cubecl::MemoryScope;
use wgridrs::{Error, Image, Options};
use wgridrs_testkit::{Array, DEVICE, Observation};

/// Makes an image and predicts from it, on a new thread.
fn call(observation: &Observation) -> Result<(), Error> {
    let geometry = Image {
        size: [256, 256],
        pixel_size: [1e-4; 2],
        ..Image::default()
    };
    let options = Options {
        device: DEVICE,
        ..Options::default()
    };
    let transform = || {
        let plan = wgridrs::plan(observation.baselines(), &geometry, options)?;
        let visibilities = wgridrs::degrid(&plan, &vec![1.0_f32; geometry.pixels()])?;
        wgridrs::grid(&plan, &visibilities).map(drop)
    };
    thread::scope(|scope| scope.spawn(transform).join().expect("no panic"))
}

/// Memory in bytes that is reserved on the GPU, in use or not.
fn reserved() -> u64 {
    let devices = cubecl::Device::enumerate_all();
    let report = devices[0].client().memory_report(MemoryScope::Device);
    report.usage().bytes_reserved
}

#[test]
fn threads_share_memory() -> Result<(), Error> {
    let array = Array {
        stations: 16,
        radius: 500.0,
        latitude: -0.5,
        seed: 1,
    };
    let observation = array.observe(-0.7, 4, vec![1.0e9, 1.1e9]);
    for _ in 0..2 {
        call(&observation)?;
    }
    let before = reserved();
    for _ in 0..8 {
        call(&observation)?;
    }
    let after = reserved();
    assert!(after <= before, "grew from {before} to {after} bytes");
    Ok(())
}
