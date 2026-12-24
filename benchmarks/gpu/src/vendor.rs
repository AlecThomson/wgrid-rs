//! cuFFT and hipFFT, loaded at run time. Their interfaces only differ in the names.

use std::error::Error;
use std::ffi::{c_int, c_void};
use std::ptr;
use std::time::Instant;

use libloading::{Library, Symbol};

use crate::device::Real;

const HOST_TO_DEVICE: c_int = 1;
const DEVICE_TO_HOST: c_int = 2;
const SINGLE: c_int = 0x29;
const DOUBLE: c_int = 0x69;
const FORWARD: c_int = -1;

/// The search path of the linker, and then the usual places.
const DIRECTORIES: [&str; 3] = ["", "/usr/local/cuda/lib64/", "/opt/rocm/lib/"];

type Check = Result<(), Box<dyn Error>>;

/// Result of a transform by the library of the vendor.
#[derive(Debug)]
pub(crate) struct Transform<F> {
    pub(crate) seconds: f64,
    pub(crate) output: Vec<[F; 2]>,
}

/// Name of the library that transforms on a CubeCL runtime, if there is one.
pub(crate) fn library(runtime: &str) -> Option<&'static str> {
    if runtime.contains("cuda") {
        Some("cuFFT")
    } else if runtime.contains("hip") {
        Some("hipFFT")
    } else {
        None
    }
}

/// Transforms `input` with the library of that name.
pub(crate) fn transform<F: Real>(
    library: &str,
    input: &[[F; 2]],
    size: usize,
) -> Result<Transform<F>, Box<dyn Error>> {
    if library == "cuFFT" {
        run::<F, c_int>(["cuda", "cufft"], ["cudart", "cufft"], input, size)
    } else {
        run::<F, *mut c_void>(["hip", "hipfft"], ["amdhip64", "hipfft"], input, size)
    }
}

/// `Plan` is the handle of a plan, which is an integer in cuFFT and a pointer in hipFFT.
fn run<F: Real, Plan: Copy>(
    [runtime, fft]: [&str; 2],
    libraries: [&str; 2],
    input: &[[F; 2]],
    size: usize,
) -> Result<Transform<F>, Box<dyn Error>> {
    assert_eq!(input.len(), size * size);
    let runtime_library = open(libraries[0])?;
    let fft_library = open(libraries[1])?;
    let bytes = size_of_val(input);
    let mut output = vec![[F::narrow(0.0); 2]; input.len()];
    let (kind, suffix) = if size_of::<F>() == 4 {
        (SINGLE, "C2C")
    } else {
        (DOUBLE, "Z2Z")
    };
    // SAFETY: The signatures are those in the headers of both vendors. The buffers on both sides
    // have the given number of bytes, and the plan is for `size × size` cells of that type.
    unsafe {
        let malloc: Symbol<unsafe extern "C" fn(*mut *mut c_void, usize) -> c_int> =
            runtime_library.get(format!("{runtime}Malloc"))?;
        let free: Symbol<unsafe extern "C" fn(*mut c_void) -> c_int> =
            runtime_library.get(format!("{runtime}Free"))?;
        let copy: Symbol<unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int) -> c_int> =
            runtime_library.get(format!("{runtime}Memcpy"))?;
        let wait: Symbol<unsafe extern "C" fn() -> c_int> =
            runtime_library.get(format!("{runtime}DeviceSynchronize"))?;
        let create: Symbol<unsafe extern "C" fn(*mut Plan, c_int, c_int, c_int) -> c_int> =
            fft_library.get(format!("{fft}Plan2d"))?;
        let execute: Symbol<unsafe extern "C" fn(Plan, *mut c_void, *mut c_void, c_int) -> c_int> =
            fft_library.get(format!("{fft}Exec{suffix}"))?;
        let destroy: Symbol<unsafe extern "C" fn(Plan) -> c_int> =
            fft_library.get(format!("{fft}Destroy"))?;

        let mut buffer = ptr::null_mut();
        check(malloc(&raw mut buffer, bytes), "allocation")?;
        let mut plan = std::mem::MaybeUninit::<Plan>::zeroed();
        let length = c_int::try_from(size)?;
        let mut seconds = f64::INFINITY;
        let result = (|| -> Check {
            check(create(plan.as_mut_ptr(), length, length, kind), "plan")?;
            let plan = plan.assume_init();
            check(
                copy(buffer, input.as_ptr().cast(), bytes, HOST_TO_DEVICE),
                "copy",
            )?;
            check(execute(plan, buffer, buffer, FORWARD), "transform")?;
            check(wait(), "transform")?;
            check(
                copy(output.as_mut_ptr().cast(), buffer, bytes, DEVICE_TO_HOST),
                "copy",
            )?;
            let begin = Instant::now();
            for run in 0.. {
                let start = Instant::now();
                check(execute(plan, buffer, buffer, FORWARD), "transform")?;
                check(wait(), "transform")?;
                seconds = seconds.min(start.elapsed().as_secs_f64());
                if run >= 2 && begin.elapsed().as_secs_f64() > 1.0 {
                    break;
                }
            }
            check(destroy(plan), "clean-up")
        })();
        check(free(buffer), "clean-up")?;
        result?;
        Ok(Transform { seconds, output })
    }
}

fn check(status: c_int, step: &str) -> Check {
    if status == 0 {
        Ok(())
    } else {
        Err(format!("{step} failed with status {status}").into())
    }
}

/// Opens a library under its plain name or with a version, as installations without headers only
/// have the latter.
fn open(name: &str) -> Result<Library, Box<dyn Error>> {
    let versions = (0..20).rev().map(|version| format!(".{version}"));
    for suffix in std::iter::once(String::new()).chain(versions) {
        for directory in DIRECTORIES {
            let path = format!("{directory}lib{name}.so{suffix}");
            // SAFETY: These are the runtime libraries of the vendor.
            if let Ok(library) = unsafe { Library::new(path) } {
                return Ok(library);
            }
        }
    }
    Err(format!("lib{name}.so not found, is it in LD_LIBRARY_PATH?").into())
}
