# wgrid-rs

Gridding and degridding of radio interferometric visibilities in Rust. It follows the algorithm
of the wgridder in [ducc](https://gitlab.mpcdf.mpg.de/mtr/ducc)
([Arras et al. 2021](https://arxiv.org/abs/2010.10122),
[Ye et al. 2021](https://arxiv.org/abs/2101.11172)).

The CPU gridder works, from Rust, C, C++ and Python. A GPU backend is still to come.
The interface may change until the first release. See [docs/design.md](docs/design.md) for the
plan.

```rust
use wgridrs::{Baselines, Image, Options};

let baselines = Baselines {
    uvw: (&uvw).into(),
    frequencies: (&frequencies).into(),
    ..Baselines::default()
};
let image = Image {
    size: [4096, 4096],
    pixel_size: [pixel_size, pixel_size],
    ..Image::default()
};
let plan = wgridrs::plan(baselines, &image, Options::default())?;
let dirty = wgridrs::grid(&plan, &visibilities);
let predicted = wgridrs::degrid(&plan, &model);
```

A plan can be reused for any number of images with the same coordinates.

## C and C++

```cpp
#include <wgridrs.hpp>

wgridrs::Baselines baselines;
baselines.uvw = uvw.data();
baselines.rows = uvw.size() / 3;
baselines.frequencies = frequencies.data();
baselines.channels = frequencies.size();
const wgridrs::Image image({4096, 4096}, {pixel_size, pixel_size});

const auto plan = wgridrs::plan<float>(baselines, image);
wgridrs::grid(plan, visibilities.data(), dirty.data());
wgridrs::degrid(plan, model.data(), predicted.data());
```

[`wgridrs.h`](crates/wgridrs-c/include/wgridrs.h) describes all options, and is the interface for C. With
CMake, which runs `cargo` to build the library:

```cmake
add_subdirectory(wgrid-rs/crates/wgridrs-c)
target_link_libraries(imager PRIVATE wgridrs::wgridrs)
```

## Python

```python
import wgridrs

baselines = wgridrs.Baselines(uvw, frequencies)
image = wgridrs.Image((4096, 4096), (pixel_size, pixel_size))
plan = wgridrs.plan(baselines, image, epsilon=1e-4)
dirty = wgridrs.grid(plan, visibilities)
predicted = wgridrs.degrid(plan, model)
```

To install it from a clone of this repository, which needs Rust:

```bash
pip install ./crates/wgridrs-python
```

Code that uses ducc works after changing its import to `import wgridrs.ducc as wgridder`.

## Crates

| Crate | Purpose |
|---|---|
| `wgridrs` | The library |
| `wgridrs-c` | C and C++ interface |
| `wgridrs-python` | Python package |
| `wgridrs-testkit` | Direct sums, with and without A-terms, and simulated observations |
| `ducc` | Bindings to ducc's wgridder, for tests and benchmarks only |
| `ska-sdp-func` | Bindings to the w-towers gridder of ska-sdp-func, for tests only |

## Development

Needs Rust 1.97 and a C++20 compiler. ducc and ska-sdp-func are submodules:

```bash
git submodule update --init
```

```bash
cargo test --workspace
```

The tests of the C and C++ interface run separately:

```bash
cmake -S crates/wgridrs-c -B target/cmake && cmake --build target/cmake && ctest --test-dir target/cmake
```

So do those of the Python package, in `crates/wgridrs-python`. This also builds it:

```bash
uv run pytest
```

The benchmarks compare against ducc, which must be compiled for the host CPU to be fast:

```bash
RUSTFLAGS="-C target-cpu=native" cargo bench
```

The gridder itself selects its instructions at run time and needs no such flag.

## Licence

GPL-3.0-or-later. See [THIRD-PARTY.md](THIRD-PARTY.md) for the licences of other code.
