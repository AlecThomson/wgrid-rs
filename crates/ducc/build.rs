//! Compiles the parts of ducc0 that the wgridder needs, together with a C shim.

use std::path::Path;
use std::{env, fs};

const SOURCES: &[&str] = &[
    "fft/fft_inst1.cc",
    "fft/fft_inst2.cc",
    "infra/mav.cc",
    "infra/string_utils.cc",
    "infra/system.cc",
    "infra/threading.cc",
    "math/gl_integrator.cc",
    "math/gridding_kernel.cc",
    "wgridder/wgridder_inst1.cc",
    "wgridder/wgridder_inst3.cc",
];

fn main() {
    let include = Path::new("vendor/src");
    let root = include.join("ducc0");
    assert!(
        root.exists(),
        "ducc is missing; run `git submodule update --init`"
    );
    println!("cargo::rerun-if-changed=shim.cc");
    println!("cargo::rerun-if-changed=vendor/src/ducc0");
    check_version();

    let mut build = cc::Build::new();
    if let Some(cpu) = target_cpu() {
        // On Arm, `-march` takes the name of an instruction set, and `-mcpu` that of a CPU.
        let arm = env::var("CARGO_CFG_TARGET_ARCH").is_ok_and(|arch| arch == "aarch64");
        let option = if arm { "-mcpu" } else { "-march" };
        build.flag(format!("{option}={cpu}"));
    }
    // ducc's own build uses the same optimisation flags.
    build
        .cpp(true)
        .std("c++20")
        .opt_level(3)
        .flag_if_supported("-ffast-math")
        .warnings(false)
        .include(include)
        .files(SOURCES.iter().map(|source| root.join(source)))
        .file("shim.cc")
        .compile("ducc0");
}

/// Checks that this crate has the version of the submodule.
fn check_version() {
    let path = "vendor/pyproject.toml";
    println!("cargo::rerun-if-changed={path}");
    let project = fs::read_to_string(path).expect("ducc has this file");
    let version = concat!("version = \"", env!("CARGO_PKG_VERSION"), "\"");
    assert!(
        project.lines().any(|line| line == version),
        "the version in Cargo.toml differs from that in {path}"
    );
}

/// The CPU that rustc targets, which `cc` does not pass on to the C++ compiler.
fn target_cpu() -> Option<String> {
    let flags = env::var("CARGO_ENCODED_RUSTFLAGS").ok()?;
    flags
        .split('\u{1f}')
        .filter_map(|flag| flag.trim_start_matches("-C").strip_prefix("target-cpu="))
        .next_back()
        .map(str::to_owned)
}
