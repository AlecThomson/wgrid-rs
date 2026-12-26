//! Compiles the parts of ska-sdp-func that the w-towers gridder needs, together with a C shim.

use std::fs;
use std::path::Path;

const SOURCES: &[&str] = &[
    "fourier_transforms/sdp_fft.cpp",
    "fourier_transforms/sdp_fft_padded_size.cpp",
    "fourier_transforms/sdp_pswf.cpp",
    "grid_data/sdp_grid_wstack_wtower.cpp",
    "grid_data/sdp_gridder_clamp_channels.cpp",
    "grid_data/sdp_gridder_grid_correct.cpp",
    "grid_data/sdp_gridder_utils.cpp",
    "grid_data/sdp_gridder_wtower_uvw.cpp",
    "utility/sdp_device_wrapper.cpp",
    "utility/sdp_logging.c",
    "utility/sdp_mem.cpp",
    "utility/sdp_thread_support.cpp",
    "utility/sdp_timer.cpp",
];

fn main() {
    let include = Path::new("vendor/src");
    let root = include.join("ska-sdp-func");
    assert!(
        root.exists(),
        "ska-sdp-func is missing; run `git submodule update --init`"
    );
    println!("cargo::rerun-if-changed=shim.cc");
    println!("cargo::rerun-if-changed=vendor/src/ska-sdp-func");
    check_version();

    cc::Build::new()
        .cpp(true)
        .std("c++17")
        .opt_level(3)
        .warnings(false)
        .define("SDP_USE_POCKETFFT", None)
        // The library's own build does the same without OpenMP.
        .define("SDP_PARALLEL_FOR_PRAGMA", "")
        .include(include)
        .files(SOURCES.iter().map(|source| root.join(source)))
        .file("shim.cc")
        .compile("ska_sdp_func");
}

/// Checks that this crate has the version of the submodule.
fn check_version() {
    let path = "vendor/CMakeLists.txt";
    println!("cargo::rerun-if-changed={path}");
    let project = fs::read_to_string(path).expect("ska-sdp-func has this file");
    for version in [
        concat!("VERSION_MAJOR ", env!("CARGO_PKG_VERSION_MAJOR"), ")"),
        concat!("VERSION_MINOR ", env!("CARGO_PKG_VERSION_MINOR"), ")"),
        concat!("VERSION_PATCH ", env!("CARGO_PKG_VERSION_PATCH"), ")"),
    ] {
        assert!(
            project.contains(version),
            "the version in Cargo.toml differs from that in {path}"
        );
    }
}
