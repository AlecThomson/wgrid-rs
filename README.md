# wgrid-rs

[![CI](https://github.com/AlecThomson/wgrid-rs/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/AlecThomson/wgrid-rs/actions/workflows/ci.yml)
[![Documentation](https://readthedocs.org/projects/wgrid-rs/badge/?version=latest)](https://wgrid-rs.readthedocs.io/en/latest/)
[![Licence: GPL-3.0-or-later](https://img.shields.io/badge/licence-GPL--3.0--or--later-blue?logo=gnu)](https://github.com/AlecThomson/wgrid-rs/blob/main/LICENSE)

[![Rust 1.97](https://img.shields.io/badge/Rust-1.97+-b7410e?logo=rust)](https://wgrid-rs.readthedocs.io/en/latest/rust.html)
[![Python 3.12](https://img.shields.io/badge/Python-3.12+-3776ab?logo=python&logoColor=white)](https://wgrid-rs.readthedocs.io/en/latest/python.html)
[![C++17](https://img.shields.io/badge/C++-17-00599c?logo=cplusplus)](https://wgrid-rs.readthedocs.io/en/latest/c.html)
[![C99](https://img.shields.io/badge/C-99-a8b9cc?logo=c&logoColor=white)](https://wgrid-rs.readthedocs.io/en/latest/c.html)
[![NumPy 2](https://img.shields.io/badge/NumPy-2+-013243?logo=numpy)](https://wgrid-rs.readthedocs.io/en/latest/python.html)

[![NVIDIA: planned](https://img.shields.io/badge/NVIDIA-planned-lightgrey?logo=nvidia)](https://wgrid-rs.readthedocs.io/en/latest/design.html)
[![AMD: planned](https://img.shields.io/badge/AMD-planned-lightgrey?logo=amd)](https://wgrid-rs.readthedocs.io/en/latest/design.html)
[![Apple: planned](https://img.shields.io/badge/Apple-planned-lightgrey?logo=apple)](https://wgrid-rs.readthedocs.io/en/latest/design.html)

[![rustfmt](https://img.shields.io/badge/format-rustfmt-b7410e?logo=rust)](https://github.com/rust-lang/rustfmt)
[![Clippy: pedantic and nursery](https://img.shields.io/badge/clippy-pedantic_+_nursery-b7410e?logo=rust)](https://github.com/AlecThomson/wgrid-rs/blob/main/Cargo.toml)
[![cargo-deny](https://img.shields.io/badge/dependencies-cargo--deny-b7410e?logo=rust)](https://github.com/AlecThomson/wgrid-rs/blob/main/deny.toml)
[![ClangFormat](https://img.shields.io/badge/format-ClangFormat-262d3a?logo=llvm)](https://clang.llvm.org/docs/ClangFormat.html)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![ty](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ty/main/assets/badge/v0.json)](https://github.com/astral-sh/ty)
[![mypy: strict](https://img.shields.io/badge/mypy-strict-2a6db2)](https://mypy-lang.org)

Gridding and degridding of radio interferometric visibilities in Rust. It follows the algorithm
of the wgridder in [ducc](https://gitlab.mpcdf.mpg.de/mtr/ducc)
([Arras et al. 2021](https://arxiv.org/abs/2010.10122),
[Ye et al. 2021](https://arxiv.org/abs/2101.11172)).

The CPU gridder works, from Rust, C, C++ and Python. The GPU backend is new. It is only available from
Rust so far, and has not been tuned.
The interface may change until the first release. See the [design] for the plan.

```python
import wgridrs

baselines = wgridrs.Baselines(uvw, frequencies)
image = wgridrs.Image((4096, 4096), (pixel_size, pixel_size))
plan = wgridrs.plan(baselines, image, epsilon=1e-4)
dirty = wgridrs.grid(plan, visibilities)
predicted = wgridrs.degrid(plan, model)
```

## Documentation

- How to use it in a project, with examples: [Python], [Rust], [C and C++]
- [Conventions and options]

## Crates

| Crate | Purpose |
|---|---|
| `wgridrs` | The library |
| `wgridrs-gpu` | Kernels for GPUs, which `wgridrs` uses |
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

To test the gridder on the first GPU, choose its kind: `cuda`, `hip`, `metal` or `vulkan`. Without a
GPU, install Mesa's Vulkan drivers, which include one that runs on the CPU:

```bash
cargo test --package wgridrs --package wgridrs-gpu --package wgridrs-testkit --features wgridrs-testkit/vulkan
```

The tests of the C and C++ interface run separately:

```bash
cmake -S crates/wgridrs-c -B target/cmake && cmake --build target/cmake && ctest --test-dir target/cmake
```

So do those of the Python package, in `crates/wgridrs-python`. This also builds it:

```bash
uv run pytest
```

This builds the documentation, in `docs`:

```bash
uv run sphinx-build . ../target/docs
```

Its code comes from the examples and from tests called `guide`, so that it is known to work.

The benchmarks compare against ducc, which must be compiled for the host CPU to be fast:

```bash
RUSTFLAGS="-C target-cpu=native" cargo bench --package wgridrs-testkit --bench gridder
```

The gridder itself selects its instructions at run time and needs no such flag. To compare a GPU with
ducc on the CPU, add its kind. ducc takes the number of threads from `DUCC0_NUM_THREADS` or
`OMP_NUM_THREADS`, which clusters often set to 1:

```bash
DUCC0_NUM_THREADS=0 RUSTFLAGS="-C target-cpu=native" cargo bench --package wgridrs-testkit --bench gridder --features cuda
```

The benchmark `scaling` times every combination of several image sizes and numbers of visibilities,
and fits how the run times depend on both. A number at the end limits the image size, here to 4096²:

```bash
DUCC0_NUM_THREADS=0 RUSTFLAGS="-C target-cpu=native" cargo bench --package wgridrs-testkit --bench scaling --features cuda -- 4096
```

## Licence

GPL-3.0-or-later. See [THIRD-PARTY.md] for the licences of other code.

[c and c++]: https://wgrid-rs.readthedocs.io/en/latest/c.html
[conventions and options]: https://wgrid-rs.readthedocs.io/en/latest/conventions.html
[design]: https://wgrid-rs.readthedocs.io/en/latest/design.html
[python]: https://wgrid-rs.readthedocs.io/en/latest/python.html
[rust]: https://wgrid-rs.readthedocs.io/en/latest/rust.html
[third-party.md]: https://github.com/AlecThomson/wgrid-rs/blob/main/THIRD-PARTY.md
