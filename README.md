# wgrid-rs

Gridding and degridding of radio interferometric visibilities in Rust. It follows the algorithm
of the wgridder in [ducc](https://gitlab.mpcdf.mpg.de/mtr/ducc)
([Arras et al. 2021](https://arxiv.org/abs/2010.10122),
[Ye et al. 2021](https://arxiv.org/abs/2101.11172)).

The CPU gridder works, from Rust, C, C++ and Python. A GPU backend is still to come.
The interface may change until the first release. See [docs/design.md](docs/design.md) for the
plan.

```python
import wgridrs

baselines = wgridrs.Baselines(uvw, frequencies)
image = wgridrs.Image((4096, 4096), (pixel_size, pixel_size))
plan = wgridrs.plan(baselines, image, epsilon=1e-4)
dirty = wgridrs.grid(plan, visibilities)
predicted = wgridrs.degrid(plan, model)
```

## Documentation

- How to use it in a project, with examples: [Python](docs/python.md), [Rust](docs/rust.md),
  [C and C++](docs/c.md)
- [Conventions and options](docs/conventions.md)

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

This builds the documentation, in `docs`:

```bash
uv run sphinx-build . ../target/docs
```

Its code comes from the examples and from tests called `guide`, so that it is known to work.

The benchmarks compare against ducc, which must be compiled for the host CPU to be fast:

```bash
RUSTFLAGS="-C target-cpu=native" cargo bench
```

The gridder itself selects its instructions at run time and needs no such flag.

The [GPU benchmark](benchmarks/gpu/README.md) is a separate project.

## Licence

GPL-3.0-or-later. See [THIRD-PARTY.md](THIRD-PARTY.md) for the licences of other code.
