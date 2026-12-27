# Features and performance

## Features

- Gridding and degridding, with or without the w-term
- Rust, Python, C and C++
- CPUs, and GPUs from NVIDIA, AMD and Apple
- Single and double precision
- Error set by the user, down to about 10⁻⁶ in single precision
- Weights, masks and shifted images
- Rows with different channels, from baseline-dependent averaging
- Python functions with the same arguments as those of `ducc0.wgridder`
- A-terms on GPUs, from Rust and for total intensity only

To do: w-towers, and A-terms on CPUs, from the other languages and for all polarisations.

## Performance

Run time of [ducc](https://gitlab.mpcdf.mpg.de/mtr/ducc) divided by that of `wgridrs`. Above 1, `wgridrs`
is faster. This is for single precision, an error of 10⁻⁴, the w-term, and 1 to 16.5 million visibilities.

On a GPU, compared with ducc on the CPU of the same machine:

| Image | NVIDIA H100, 72 CPU cores, with [memory interleaved](conventions.md#threads) | Apple M4 Pro, 12 CPU threads |
|---|---|---|
| 1024² | 1.7–4.5 | 0.9–2.1 |
| 2048² | 2.2–6.9 | 1.2–1.8 |
| 4096² | 5.3–10.7 | 1.5–2.0 |
| 8192² | 8.7–15.2 | 1.8–2.4 |

Both on the same CPU, with images of 1024² to 4096²:

| CPU | |
|---|---|
| Intel Xeon, 4 cores | 1.3–2.7 |
| Apple M4 Pro, 12 threads | 0.8–1.9 |
| 2 × AMD EPYC 7543, 64 cores, with [memory interleaved](conventions.md#threads) | 0.8–2.3 |
