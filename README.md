# wgrid-rs

[![CI](https://github.com/AlecThomson/wgrid-rs/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/AlecThomson/wgrid-rs/actions/workflows/ci.yml)
[![Coverage](https://codecov.io/gh/AlecThomson/wgrid-rs/branch/main/graph/badge.svg)](https://codecov.io/gh/AlecThomson/wgrid-rs)
[![Documentation](https://readthedocs.org/projects/wgrid-rs/badge/?version=latest)](https://wgrid-rs.readthedocs.io/en/latest/)
[![PyPI](https://img.shields.io/pypi/v/wgridrs?logo=pypi&logoColor=white)](https://pypi.org/project/wgridrs/)
[![crates.io](https://img.shields.io/crates/v/wgridrs?logo=rust)](https://crates.io/crates/wgridrs)

[![Rust 1.97](https://img.shields.io/badge/Rust-1.97+-b7410e?logo=rust)](https://wgrid-rs.readthedocs.io/en/latest/rust.html)
[![Python 3.12](https://img.shields.io/badge/Python-3.12+-3776ab?logo=python&logoColor=white)](https://wgrid-rs.readthedocs.io/en/latest/python.html)
[![C++17](https://img.shields.io/badge/C++-17-00599c?logo=cplusplus)](https://wgrid-rs.readthedocs.io/en/latest/c.html)

[![NVIDIA: CUDA](https://img.shields.io/badge/NVIDIA-CUDA-76b900?logo=nvidia)](https://wgrid-rs.readthedocs.io/en/latest/conventions.html#gpus)
[![AMD: HIP](https://img.shields.io/badge/AMD-HIP-ed1c24?logo=amd)](https://wgrid-rs.readthedocs.io/en/latest/conventions.html#gpus)
[![Apple: Metal](https://img.shields.io/badge/Apple-Metal-555555?logo=apple)](https://wgrid-rs.readthedocs.io/en/latest/conventions.html#gpus)

Gridding and degridding of radio interferometric visibilities in Rust. It follows the algorithm
of the wgridder in [ducc](https://gitlab.mpcdf.mpg.de/mtr/ducc)
([Arras et al. 2021](https://arxiv.org/abs/2010.10122),
[Ye et al. 2021](https://arxiv.org/abs/2101.11172)).

The gridder works on CPUs and GPUs, from Rust, C, C++ and Python, and can apply A-terms. The GPU backend is new and
still being tuned. See its [features and performance].

| | Install |
|---|---|
| [Python] | `pip install wgridrs` |
| [Rust] | `cargo add wgridrs` |
| [C and C++] | Download the [latest release] |
| [Containers] | `ghcr.io/alecthomson/wgrid-rs` |

## Documentation

- How to use it in a project, with examples: [Python], [Rust], [C and C++]
- [Conventions and options]
- [Contributing]: tests, benchmarks and the crates in this repository

## Licence

GPL-3.0-or-later. See [THIRD-PARTY.md] for the licences of other code.

[c and c++]: https://wgrid-rs.readthedocs.io/en/latest/c.html
[contributing]: https://wgrid-rs.readthedocs.io/en/latest/contributing.html
[conventions and options]: https://wgrid-rs.readthedocs.io/en/latest/conventions.html
[containers]: https://wgrid-rs.readthedocs.io/en/latest/containers.html
[features and performance]: https://wgrid-rs.readthedocs.io/en/latest/features.html
[latest release]: https://github.com/AlecThomson/wgrid-rs/releases/latest
[python]: https://wgrid-rs.readthedocs.io/en/latest/python.html
[rust]: https://wgrid-rs.readthedocs.io/en/latest/rust.html
[third-party.md]: https://github.com/AlecThomson/wgrid-rs/blob/main/THIRD-PARTY.md
