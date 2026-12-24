# Use from C and C++

`wgridrs.h` is the interface for C, and `wgridrs.hpp` wraps it for C++17. Building the library needs
[Rust](https://rustup.rs) 1.97. Programs that use it do not.

## Add it to a project

With CMake 3.20, which runs `cargo` for you:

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

Apply weights, and skip flagged visibilities. A mask is true for visibilities to use:

```cpp
options.mask = used;
const auto plan = wgridrs::plan<float>(baselines, geometry, options, weights.data());
```

Use double precision:

```cpp
options.epsilon = 1e-10;
const auto plan = wgridrs::plan<double>(baselines, geometry, options);
```

Compute visibilities while gridding instead of storing them, for example to apply gains. The function
is called once for each visibility, from several threads at once:

```cpp
const auto visibility = [&](std::size_t index) { return gains[index] * visibilities[index]; };
wgridrs::grid_from(plan, visibility, image.data());
```

Grid rows that differ in their channels:

```cpp
baselines.frequencies = frequencies.data();  // Of all bands, one after another.
baselines.band_of_row = band_of_row.data();
baselines.band_sizes = band_sizes.data();
baselines.bands = band_sizes.size();
```

Limit the number of threads:

```cpp
options.threads = 4;
```

A plan that cannot be made throws `std::invalid_argument` in C++. In C, `wgridrs_plan_new_f32` returns null
and `wgridrs_last_error` describes the reason. No other function can fail.

## Reference

### wgridrs.h

```{literalinclude} ../crates/wgridrs-c/include/wgridrs.h
:language: c
```

### wgridrs.hpp

```{literalinclude} ../crates/wgridrs-c/include/wgridrs.hpp
:language: c++
```
