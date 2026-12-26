//! Times the gridder and ducc on simulated observations. The gridder includes making its plan,
//! which ducc does in every call.
//!
//! With a feature for a GPU, the gridder runs there, and ducc still on the CPU.

#![expect(
    clippy::significant_drop_tightening,
    reason = "the benchmark group and driver are needed until the end"
)]

use std::error::Error;
use std::hint::black_box;

use criterion::{BenchmarkId, Criterion, SamplingMode, Throughput};
use ducc::{Ducc, Precision};
use num_complex::Complex;
use wgridrs::{Options, Real, WTerm};
use wgridrs_testkit::{Array, DEVICE, DOUBLE};

struct Workload {
    size: usize,
    times: usize,
    epsilon: f64,
}

fn bench<T: Precision + Real>(
    criterion: &mut Criterion,
    name: &str,
    one: T,
    workloads: &[Workload],
) -> Result<(), Box<dyn Error>> {
    let array = Array {
        stations: 64,
        radius: 4.0e3,
        latitude: -0.536,
        seed: 0,
    };
    let w_term = WTerm::Correct { divide_by_n: false };
    let mut group = criterion.benchmark_group(name);
    group.sample_size(10).sampling_mode(SamplingMode::Flat);
    for &Workload {
        size,
        times,
        epsilon,
    } in workloads
    {
        let frequencies = (0..64).map(|i| 1.1e9 + 4e6 * f64::from(i)).collect();
        let observation = array.observe(-0.8, times, frequencies);
        let baselines = observation.baselines();
        let geometry = observation.geometry(size);
        let ducc = Ducc {
            epsilon,
            threads: 0,
        };
        let visibilities = vec![Complex::new(one, one); baselines.visibilities()];
        let image = ducc.grid(&baselines, &geometry, w_term, &visibilities)?;

        group.throughput(Throughput::Elements(baselines.visibilities() as u64));
        let plan = || {
            wgridrs::plan(
                baselines.clone(),
                &geometry,
                Options {
                    w_term,
                    epsilon,
                    device: DEVICE,
                    ..Options::default()
                },
            )
        };
        // The benchmarks would otherwise ignore an error.
        plan()?;
        group.bench_function(BenchmarkId::new("wgridrs/grid", size), |bencher| {
            bencher.iter(|| plan().and_then(|plan| wgridrs::grid(&plan, black_box(&visibilities))));
        });
        group.bench_function(BenchmarkId::new("wgridrs/degrid", size), |bencher| {
            bencher.iter(|| plan().and_then(|plan| wgridrs::degrid(&plan, black_box(&image))));
        });
        group.bench_function(BenchmarkId::new("ducc/grid", size), |bencher| {
            bencher.iter(|| ducc.grid(&baselines, &geometry, w_term, black_box(&visibilities)));
        });
        group.bench_function(BenchmarkId::new("ducc/degrid", size), |bencher| {
            bencher.iter(|| ducc.degrid(&baselines, &geometry, w_term, black_box(&image)));
        });
    }
    group.finish();
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    eprintln!("ducc uses {} threads", ducc::max_threads());
    let mut criterion = Criterion::default().configure_from_args();
    let single = [
        Workload {
            size: 2048,
            times: 10,
            epsilon: 1e-4,
        },
        Workload {
            size: 4096,
            times: 20,
            epsilon: 1e-4,
        },
    ];
    let double = [Workload {
        size: 2048,
        times: 10,
        epsilon: 1e-10,
    }];
    bench(&mut criterion, "f32", 1.0_f32, &single)?;
    if DOUBLE {
        bench(&mut criterion, "f64", 1.0_f64, &double)?;
    }
    criterion.final_summary();
    Ok(())
}
