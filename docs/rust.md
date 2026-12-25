# Use from Rust

The crate is called `wgridrs`. It needs Rust 1.97 and contains no `unsafe` code. The kernels for GPUs
are in a crate of their own, which does, and which is only used if you ask for it.

## Add it to a project

Until the first release, `Cargo.toml` has to refer to the repository:

```toml
[dependencies]
wgridrs = { git = "https://github.com/AlecThomson/wgrid-rs" }
```

Visibilities are of the type `Complex` from `num-complex`, so most projects also need that crate.

## Example

```{literalinclude} ../crates/wgridrs/examples/image.rs
:language: rust
:start-at: use wgridrs
```

## Common tasks

These continue the example.

Apply weights, and skip flagged visibilities. A mask is true for visibilities to use:

```{literalinclude} ../crates/wgridrs/tests/guide.rs
:language: rust
:start-after: Begin weights
:end-before: End weights
:dedent:
```

Use double precision, by gridding visibilities of the type `Complex<f64>` or by naming the type:

```{literalinclude} ../crates/wgridrs/tests/guide.rs
:language: rust
:start-after: Begin double precision
:end-before: End double precision
:dedent:
```

The type of the visibilities can differ from that of the image, if both are given:

```{literalinclude} ../crates/wgridrs/tests/guide.rs
:language: rust
:start-after: Begin mixed precision
:end-before: End mixed precision
:dedent:
```

Compute visibilities while gridding instead of storing them, for example to apply gains. The function
gets consecutive channels of one row at a time, from several threads:

```{literalinclude} ../crates/wgridrs/tests/guide.rs
:language: rust
:start-after: Begin function
:end-before: End function
:dedent:
```

Grid rows that differ in their channels:

```{literalinclude} ../crates/wgridrs/tests/guide.rs
:language: rust
:start-after: Begin bands
:end-before: End bands
:dedent:
```

Decide how many visibilities to process at once, given the memory available. The estimate does not
need their coordinates, and is an upper bound:

```{literalinclude} ../crates/wgridrs/tests/guide.rs
:language: rust
:start-after: Begin memory
:end-before: End memory
:dedent:
```

Limit the number of threads. The library runs on the current `rayon` pool:

```{literalinclude} ../crates/wgridrs/tests/guide.rs
:language: rust
:start-after: Begin threads
:end-before: End threads
:dedent:
```

Run on a GPU, here the first one. If there is none, making the plan fails:

```{literalinclude} ../crates/wgridrs/tests/guide.rs
:language: rust
:start-after: Begin gpu
:end-before: End gpu
:dedent:
```

This needs a feature of the crate for the kind of GPU:

| Feature | GPUs | To build | To run |
|---|---|---|---|
| `cuda` | NVIDIA | Internet access and glibc 2.34, for LLVM | The driver |
| `hip` | AMD | As above | ROCm |
| `metal` | Apple, in single precision only | | macOS 15 |
| `vulkan` | Most, some without double precision | | A Vulkan driver |

For example, `cargo add` with `--features cuda` supports NVIDIA.

Keep a plan in a struct. Plans borrow the arrays that describe them. If you pass owned arrays instead,
the plan is a `Plan<'static, f32>`:

```{literalinclude} ../crates/wgridrs/tests/guide.rs
:language: rust
:start-after: Begin owned arrays
:end-before: End owned arrays
:dedent:
```

## Reference

To read the documentation of the crate, run this in your project:

```bash
cargo doc --open --package wgridrs
```

It will be on [docs.rs](https://docs.rs) after the first release.
