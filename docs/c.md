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

The library is linked statically, unless `BUILD_SHARED_LIBS` is set.

To install the library instead, with its headers and a CMake package:

```bash
cmake -S crates/wgridrs-c -B build -DCMAKE_INSTALL_PREFIX=/usr/local
cmake --build build
cmake --install build
```

Projects then find it with `find_package(wgridrs)` and do not need Rust.

With another build system, build the library first:

```bash
cargo build --release --package wgridrs-c
```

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

```cpp
wgridrs::grid(plan, std::span(visibilities).first(plan.visibilities), image);
```

Apply weights, and skip flagged visibilities. A mask is true for visibilities to use:

```cpp
options.mask = used;
const auto plan = wgridrs::plan<float>(baselines, geometry, options, weights);
```

Flagged visibilities can also be zero. Gridding skips them, but a mask is faster.

Use double precision. The visibilities can still be in single precision:

```cpp
options.epsilon = 1e-10;
const auto plan = wgridrs::plan<double>(baselines, geometry, options);
std::vector<double> image(plan.pixels);
wgridrs::grid(plan, visibilities, image);
```

Compute visibilities while gridding instead of storing them, for example to apply gains. The function
gets consecutive channels of one row at a time, from several threads at once:

```cpp
const auto read = [&](const wgridrs::Run &run, std::complex<float> *output) {
  const std::complex<float> gain = gains[run.row];
  for (std::size_t i = 0; i < run.count; ++i) output[i] = gain * visibilities[run.index + i];
};
wgridrs::grid_from(plan, read, image);
```

Grid rows that differ in their channels:

```cpp
// The frequencies of all bands follow one another.
const wgridrs::Baselines baselines(uvw, frequencies, band_of_row, band_sizes);
```

Decide how many visibilities to process at once, given the memory available. The estimate does not
depend on their coordinates, and is an upper bound:

```cpp
const wgridrs::Memory memory = wgridrs::memory<float>(geometry, options);
const std::size_t count = (available - memory.fixed) / memory.per_visibility;
```

Limit the number of threads:

```cpp
options.threads = 4;
```

A plan or estimate that cannot be made throws `std::invalid_argument` in C++. In C,
`wgridrs_plan_new_f32` returns null, `wgridrs_memory_f32` returns false, and `wgridrs_last_error`
describes the reason. No other function in C can fail.

## Reference

### wgridrs.h

```{literalinclude} ../crates/wgridrs-c/include/wgridrs.h
:language: c
```

### wgridrs.hpp

```{literalinclude} ../crates/wgridrs-c/include/wgridrs.hpp
:language: c++
```
