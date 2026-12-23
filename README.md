# wgrid-rs

Gridding and degridding of radio interferometric visibilities in Rust. It follows the algorithm
of the wgridder in [ducc](https://gitlab.mpcdf.mpg.de/mtr/ducc)
([Arras et al. 2021](https://arxiv.org/abs/2010.10122),
[Ye et al. 2021](https://arxiv.org/abs/2101.11172)).

The CPU gridder works. A GPU backend, and C++ and Python bindings for WSClean and other imagers,
are still to come. The interface may change until the bindings exist. See
[docs/design.md](docs/design.md) for the plan.

```rust
use wgridrs::{Baselines, ImageGeometry, Planner};

let baselines = Baselines::uniform(&uvw, &frequencies)?;
let geometry = ImageGeometry::new([4096, 4096], [pixel_size, pixel_size])?;
let plan = Planner::new(&baselines, &geometry).epsilon(1e-4).plan()?;
let dirty = plan.grid(&visibilities);
let predicted = plan.degrid(&model);
```

A plan can be reused for any number of images with the same coordinates.

| Crate | Purpose |
|---|---|
| `wgridrs` | The library |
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

The benchmarks compare against ducc, which must be compiled for the host CPU to be fast:

```bash
RUSTFLAGS="-C target-cpu=native" cargo bench
```

The gridder itself selects its instructions at run time and needs no such flag.

## Licence

GPL-3.0-or-later. See [THIRD-PARTY.md](THIRD-PARTY.md) for the licences of other code.
