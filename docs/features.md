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

Not supported: w-towers and A-terms.

## Performance

Run time of [ducc](https://gitlab.mpcdf.mpg.de/mtr/ducc) divided by that of `wgridrs`, with the w-term. Above
1, `wgridrs` is faster.

`wgridrs` on an NVIDIA H100, ducc on 72 CPU cores, single precision, error 10⁻⁴, 1 to 16.5
million visibilities:

| Image | Gridding | Degridding |
|---|---|---|
| 1024² | 2.8–4.5 | 1.7–2.2 |
| 2048² | 3.9–6.3 | 2.6–3.0 |
| 4096² | 9.0–11.4 | 6.0–6.7 |
| 8192² | 10.8–17.1 | 9.4–10.0 |

Both on a CPU with four threads: 1.3–2.3.
