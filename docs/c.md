# Use from C and C++

`wgridrs.h` is the interface for C, and `wgridrs.hpp` wraps it for C++17.

## Install it

Download the library for your system from the [latest release](https://github.com/AlecThomson/wgrid-rs/releases/latest) and unpack it, here
to `/opt`:

```bash
curl -L https://github.com/AlecThomson/wgrid-rs/releases/latest/download/wgridrs-linux-x86_64.tar.gz | sudo tar -xz -C /opt
```

| System | File | GPUs |
|---|---|---|
| Linux on x86, with glibc 2.34 | `wgridrs-linux-x86_64.tar.gz` | NVIDIA, AMD |
| Linux on Arm, with glibc 2.34 | `wgridrs-linux-aarch64.tar.gz` | NVIDIA |
| macOS on Arm | `wgridrs-macos-arm64.tar.gz` | Apple |

CMake then finds it, if `CMAKE_PREFIX_PATH` contains `/opt/wgridrs-linux-x86_64`:

```cmake
find_package(wgridrs REQUIRED)
target_link_libraries(imager PRIVATE wgridrs::wgridrs)
```

## Build it

On other systems, or for other GPUs, build the library. This needs [Rust](https://rustup.rs) 1.97.
CMake 3.21 can do it as part of your project:

```cmake
include(FetchContent)
FetchContent_Declare(
  wgridrs
  GIT_REPOSITORY https://github.com/AlecThomson/wgrid-rs.git
  GIT_TAG v{version}
  GIT_SUBMODULES ""
  SOURCE_SUBDIR crates/wgridrs-c)
FetchContent_MakeAvailable(wgridrs)

target_link_libraries(imager PRIVATE wgridrs::wgridrs)
```

Replace `v{version}` with a tag from the [list of releases](https://github.com/AlecThomson/wgrid-rs/releases).

If you have a copy of the repository, use `add_subdirectory(wgrid-rs/crates/wgridrs-c)` instead of
`FetchContent`.

This runs on the CPU. To support GPUs as well, name [their kind](conventions.md#gpus) before
`FetchContent_MakeAvailable` or `add_subdirectory`, here NVIDIA:

```cmake
set(WGRIDRS_GPU cuda)
```

The library is linked statically, unless `BUILD_SHARED_LIBS` is set. For NVIDIA and AMD, it contains
LLVM, which makes programs larger by about 150 MB.

To install the library that you build, for `find_package`:

```bash
cmake -S crates/wgridrs-c -B build -DCMAKE_INSTALL_PREFIX=/usr/local
cmake --build build
cmake --install build
```

Add `-DWGRIDRS_GPU=cuda` to the first command to support GPUs from NVIDIA.

With another build system, build the library first:

```bash
cargo build --release --package wgridrs-c
```

Here, `--features cuda` adds support for GPUs from NVIDIA.

Then add `crates/wgridrs-c/include` to the include path and link to `target/release/libwgridrs.a`, or to
the shared library next to it. With support for GPUs, the static library needs others, which
`crates/wgridrs-c/CMakeLists.txt` lists as `dependencies`.

## Example in C++

```{literalinclude} ../crates/wgridrs-c/examples/image.cpp
:language: c++
:start-at: "#include <cmath>"
```

## Example in C

```{literalinclude} ../crates/wgridrs-c/examples/image.c
:language: c
:start-at: "#include <math.h>"
```

## Common tasks

These continue the example in C++. C has the same options and functions.

Plans refer to the arrays in the baselines and options, and to the weights, so keep them until the plan is
destroyed.

Functions in C++ take pointers, or any contiguous container, whose size they check. For example, with
`std::span` to use a part of an array:

```{literalinclude} ../crates/wgridrs-c/tests/guide.cpp
:language: c++
:start-after: Begin span
:end-before: End span
:dedent:
```

Apply weights, and skip flagged visibilities. A mask is true for visibilities to use. It has to be an
array of `bool`, which `std::vector<bool>` is not:

```{literalinclude} ../crates/wgridrs-c/tests/guide.cpp
:language: c++
:start-after: Begin weights
:end-before: End weights
:dedent:
```

Flagged visibilities can also be zero, but [a mask can save more time](conventions.md#weights-and-masks).

Use double precision. The visibilities can still be in single precision:

```{literalinclude} ../crates/wgridrs-c/tests/guide.cpp
:language: c++
:start-after: Begin double precision
:end-before: End double precision
:dedent:
```

Compute visibilities while gridding instead of storing them, for example to apply gains. The function
gets consecutive channels of one row at a time, from several threads at once:

```{literalinclude} ../crates/wgridrs-c/tests/guide.cpp
:language: c++
:start-after: Begin function
:end-before: End function
:dedent:
```

Grid rows that differ in their channels:

```{literalinclude} ../crates/wgridrs-c/tests/guide.cpp
:language: c++
:start-after: Begin bands
:end-before: End bands
:dedent:
```

Decide how many visibilities to process at once, given the memory available. The estimate does not
depend on their coordinates, and is an upper bound:

```{literalinclude} ../crates/wgridrs-c/tests/guide.cpp
:language: c++
:start-after: Begin memory
:end-before: End memory
:dedent:
```

Limit the number of threads:

```{literalinclude} ../crates/wgridrs-c/tests/guide.cpp
:language: c++
:start-after: Begin threads
:end-before: End threads
:dedent:
```

Run on a GPU, here the first one:

```{literalinclude} ../crates/wgridrs-c/tests/guide.cpp
:language: c++
:start-after: Begin gpu
:end-before: End gpu
:dedent:
```

Apply the [responses of the stations](conventions.md#a-terms). Here `beam` is your
function for the four elements of the response of a station in a direction:

```{literalinclude} ../crates/wgridrs-c/tests/guide.cpp
:language: c++
:start-after: Begin a-terms
:end-before: End a-terms
:dedent:
```

Then divide the image by the sum of weights of each pixel:

```{literalinclude} ../crates/wgridrs-c/tests/guide.cpp
:language: c++
:start-after: Begin weight image
:end-before: End weight image
:dedent:
```

A plan or estimate that cannot be made throws `std::invalid_argument` in C++. If a GPU fails while it
grids or degrids, that throws `std::runtime_error`. In C, `wgridrs_plan_new_f32` returns null, the
other functions that can fail return false, and `wgridrs_last_error` describes the reason.

## Reference

### wgridrs.h

```{literalinclude} ../crates/wgridrs-c/include/wgridrs.h
:language: c
```

### wgridrs.hpp

```{literalinclude} ../crates/wgridrs-c/include/wgridrs.hpp
:language: c++
```
