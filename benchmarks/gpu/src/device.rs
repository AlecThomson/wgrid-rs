//! Helpers to run kernels.

use std::error::Error;
use std::time::Instant;

use cubecl::client::Client;
use cubecl::prelude::*;
use cubecl::server::Handle;

/// Units per workgroup that every device supports.
pub(crate) const UNITS: usize = 256;

/// A real type of the kernels.
pub(crate) trait Real: Float + CubeElement + bytemuck::Pod {
    const NAME: &'static str;
    fn narrow(x: f64) -> Self;
    fn widen(self) -> f64;
}

impl Real for f32 {
    const NAME: &'static str = "f32";
    fn narrow(x: f64) -> Self {
        x as Self
    }
    fn widen(self) -> f64 {
        self.into()
    }
}

impl Real for f64 {
    const NAME: &'static str = "f64";
    fn narrow(x: f64) -> Self {
        x
    }
    fn widen(self) -> f64 {
        self
    }
}

/// Copies a slice to the device.
pub(crate) fn upload<T: bytemuck::Pod>(client: &Client, data: &[T]) -> Handle {
    client.create_from_slice(bytemuck::cast_slice(data))
}

/// Copies a buffer to the host.
pub(crate) fn download<T: bytemuck::Pod>(
    client: &Client,
    buffer: Handle,
) -> Result<Vec<T>, Box<dyn Error>> {
    Ok(bytemuck::pod_collect_to_vec(&client.read_one(buffer)?))
}

/// Seconds that `work` takes on the device, as the best of several runs.
///
/// The first run compiles the kernels and is not counted.
pub(crate) fn time(
    client: &Client,
    results: &[&Handle],
    mut work: impl FnMut(),
) -> Result<f64, Box<dyn Error>> {
    let wait = || cubecl::future::block_on(client.sync_buffers(results.iter().copied()));
    work();
    wait()?;
    let mut best = f64::INFINITY;
    let begin = Instant::now();
    for run in 0.. {
        let start = Instant::now();
        work();
        wait()?;
        best = best.min(start.elapsed().as_secs_f64());
        if run >= 2 && begin.elapsed().as_secs_f64() > 1.0 {
            break;
        }
    }
    Ok(best)
}

/// At least `count` workgroups, within the limit of 65535 along each axis.
pub(crate) fn workgroups(count: usize) -> CubeCount {
    let x = count.min(1 << 15);
    CubeCount::Static(x as u32, count.div_ceil(x) as u32, 1)
}
