# wgrid-rs

Gridding and degridding of radio interferometric visibilities in Rust, for CPUs and GPUs. It
follows the algorithm of the wgridder in [ducc](https://gitlab.mpcdf.mpg.de/mtr/ducc)
([Arras et al. 2021](https://arxiv.org/abs/2010.10122),
[Ye et al. 2021](https://arxiv.org/abs/2101.11172)), and will provide C++ and Python bindings for
use in WSClean and other imagers.

**There is no gridder here yet.** The repository contains the problem description, the reference
transforms and the ducc comparison that the gridder will be developed against. See
[docs/design.md](docs/design.md) for the plan.

| Crate | Purpose |
|---|---|
| `wgrid` | The library |
| `wgrid-testkit` | Direct sums, with and without A-terms, and simulated observations |
| `ducc` | Bindings to ducc's wgridder, for tests and benchmarks only |

## Development

Needs Rust 1.97 and a C++20 compiler. ducc is a submodule:

```bash
git submodule update --init
```

```bash
cargo test --workspace
```

Benchmarks should target the host CPU. This applies to ducc as well:

```bash
RUSTFLAGS="-C target-cpu=native" cargo bench
```

## Licence

GPL-3.0-or-later. See [THIRD-PARTY.md](THIRD-PARTY.md) for the licences of other code.
