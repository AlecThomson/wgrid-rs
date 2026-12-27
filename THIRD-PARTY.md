# Third-party code

## ducc0

- Source: <https://gitlab.mpcdf.mpg.de/mtr/ducc>, included as the submodule `crates/ducc/vendor`
- Copyright: Max-Planck-Society, Peter Bell, Philipp Arras, Ignace Bogaert, Albert M. W. Yau,
  Matteo Frigo, Massachusetts Institute of Technology
- Licence: GPL-2.0-or-later, see `crates/ducc/vendor/LICENSE`. The FFT and its dependencies may
  alternatively be used under BSD-3-Clause, whose text is in their file headers.

Only the tests and benchmarks link to ducc0. `wgridrs` follows its algorithm, and these files in
`crates/wgridrs/src` contain material from it, under the notices at their top:

- `kernel/table.rs`: the table of kernel parameters
- `kernel/mod.rs`: the kernel, its polynomial approximation and its correction function
- `layout.rs`: the tilt, shift and spacing of the w-planes
- `cost.rs`: the way of choosing the kernel and grid size

`wgridrs` uses them under version 3 of the GPL, whose text is in `LICENSE`.

## ska-sdp-func

- Source: <https://gitlab.com/ska-telescope/sdp/ska-sdp-func>, included as the submodule
  `crates/ska-sdp-func/vendor`
- Copyright: SKA Organisation, Fred Dulwich, Andrew Ensor, Anthony Griffin, Seth Hall,
  Adam Campbell, University of Oxford
- Licence: BSD-3-Clause, see `crates/ska-sdp-func/vendor/LICENSE`. It contains PocketFFT, which is
  also under BSD-3-Clause, and code converted from SciPy's `specfun`. Their notices are in
  `pocketfft_hdronly.h` and `private_pswf.h`.

Only the tests link to it. `wgridrs` contains no code from it.

## WSClean

- Source: <https://gitlab.com/aroffringa/wsclean>, included as the submodule `wsclean/vendor` from a copy
  that can use `wgridrs`
- Copyright: André Offringa and the other authors that its `git` history names
- Licence: GPL version 3, see `wsclean/vendor/LICENSE`

Only its tests use it. `wgridrs` contains no code from it.

## Rust dependencies

Cargo downloads these, so their code and licence texts are not part of this repository.
`deny.toml` lists the permitted licences, and CI checks every dependency against it.

With the feature `cuda` or `hip`, the build also downloads a compiled LLVM, under Apache-2.0 with the
LLVM exception, and links it. The packages for Linux with support for GPUs contain it, with its
notices in `LICENSE-LLVM.txt`. The default build contains neither this nor any other GPU code.

Binary releases do contain them and Rust's standard library, and must ship with their licence texts.
`about.hbs` is the template for these. `cd.yml` adds the result to the Python wheels.
