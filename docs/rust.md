# Use from Rust

The crate is called `wgridrs`. It needs Rust 1.97 and contains no `unsafe` code.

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

```rust
let options = Options {
    weights: Some((&weights).into()),
    mask: Some((&used).into()),
    ..Options::default()
};
```

Use double precision, by gridding visibilities of the type `Complex<f64>` or by naming the type:

```rust
let options = Options::<f64> {
    epsilon: 1e-10,
    ..Options::default()
};
```

The type of the visibilities can differ from that of the image, if both are given:

```rust
grid_into(&plan, &visibilities, &mut image);
```

Compute visibilities while gridding instead of storing them, for example to apply gains. The function
gets consecutive channels of one row at a time, from several threads:

```rust
let read = |run: Run, output: &mut [Complex<f32>]| {
    let gain = gains[run.row];
    for (output, visibility) in output.iter_mut().zip(&visibilities[run.indices]) {
        *output = gain * visibility;
    }
};
grid_from(&plan, read, &mut image);
```

Grid rows that differ in their channels:

```rust
let baselines = Baselines {
    uvw: (&uvw).into(),
    // Of all bands, one after another.
    frequencies: (&frequencies).into(),
    bands: Some(Bands {
        of_row: (&band_of_row).into(),
        sizes: (&band_sizes).into(),
    }),
    ..Baselines::default()
};
```

Decide how many visibilities to process at once, given the memory available. The estimate does not
need their coordinates, and is an upper bound:

```rust
let memory = memory(&geometry, &Options::<f32>::default())?;
let count = (available - memory.fixed) / memory.per_visibility;
```

Limit the number of threads. The library runs on the current `rayon` pool:

```rust
let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build()?;
let image = pool.install(|| grid(&plan, &visibilities));
```

Keep a plan in a struct. Plans borrow the arrays that describe them. If you pass owned arrays instead,
the plan is a `Plan<'static, f32>`:

```rust
let baselines = Baselines {
    uvw: uvw.into(),
    frequencies: frequencies.into(),
    ..Baselines::default()
};
```

## Reference

To read the documentation of the crate, run this in your project:

```bash
cargo doc --open --package wgridrs
```

It will be on [docs.rs](https://docs.rs) after the first release.
