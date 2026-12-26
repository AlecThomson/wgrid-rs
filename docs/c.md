# Use from C and C++

`wgridrs.h` is the interface for C, and `wgridrs.hpp` wraps it for C++17. Building the library needs
[Rust](https://rustup.rs) 1.97. Programs that use it do not.

## Add it to a project

With CMake 3.21, which runs `cargo` for you:

```cmake
include(FetchContent)
FetchContent_Declare(
  wgridrs
  GIT_REPOSITORY https://github.com/AlecThomson/wgrid-rs.git
  GIT_TAG main
  GIT_SUBMODULES ""
  SOURCE_SUBDIR crates/wgridrs-c)
FetchContent_MakeAvailable(wgridrs)

target_link_libraries(imager PRIVATE wgridrs::wgridrs)
```

Replace `main` with a commit, so that your builds are reproducible. If you have a copy of the
repository, use `add_subdirectory(wgrid-rs/crates/wgridrs-c)` instead of `FetchContent`.

This runs on the CPU. To support GPUs as well, name [their kind](conventions.md#gpus) before
`FetchContent_MakeAvailable` or `add_subdirectory`, here NVIDIA:

```cmake
set(WGRIDRS_GPU cuda)
```

The library is linked statically, unless `BUILD_SHARED_LIBS` is set. For NVIDIA and AMD, it contains
LLVM, which makes programs larger by about 150 MB.

To install the library instead, with its headers and a CMake package:

```bash
cmake -S crates/wgridrs-c -B build -DCMAKE_INSTALL_PREFIX=/usr/local
cmake --build build
cmake --install build
```

Add `-DWGRIDRS_GPU=cuda` to the first command to support GPUs from NVIDIA.

Projects then find it with `find_package(wgridrs)` and do not need Rust.

With another build system, build the library first:

```bash
cargo build --release --package wgridrs-c
```

Here, `--features cuda` adds support for GPUs from NVIDIA.

Then add `crates/wgridrs-c/include` to the include path and link to `target/release/libwgridrs.a`, or to
the shared library next to it.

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

Flagged visibilities can also be zero, but [a mask can be much faster](conventions.md#weights-and-masks).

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
