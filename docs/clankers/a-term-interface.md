# A-term interface

A proposal. Nothing here exists yet.

## Use

A-terms are one more input of a plan. `grid`, `grid_from` and `degrid` stay as they are.

1. `raster` says in which directions the responses are needed.
2. The caller evaluates the response of each station in these directions.
3. `plan` takes the responses, and says which of them each row uses.

```python
raster = wgridrs.raster(image, extent=60.0)
responses = beam(raster)  # (sets, stations, l, m, 2, 2)

plan = wgridrs.plan(
    baselines,
    image,
    a_terms=wgridrs.ATerms(
        responses,
        set_of_row=interval,  # (rows,)
        stations_of_row=np.stack([antenna1, antenna2], axis=1),  # (rows, 2)
        extent=60.0,
    ),
    gpu=0,
)
dirty = wgridrs.grid(plan, visibilities)  # (rows, channels, 2) to (l, m)
```

In Rust, `ATerms` is an option of the plan:

```rust
pub struct ATerms<'a> {
    /// Response of every station in every direction of the raster, for one set after the other.
    pub responses: Cow<'a, [[[Complex<f32>; 2]; 2]]>,
    /// Index of the set that each row uses.
    pub set_of_row: Cow<'a, [usize]>,
    /// The stations `[p, q]` of each row.
    pub stations_of_row: Cow<'a, [[usize; 2]]>,
    /// Number of stations in each set.
    pub stations: usize,
    /// Largest distance in wavelengths by which a response spreads a visibility on the uv-plane.
    pub extent: f64,
    pub polarisation: Polarisation,
}

pub enum Polarisation {
    /// Visibilities XX and YY, and one image. The default.
    Intensity,
    /// Visibilities XX, XY, YX and YY, and the four images XX, Re XY, Im XY and YY.
    Full,
}

pub fn raster(image: &Image, extent: f64) -> Result<Image, Error>;
```

In C, and with the same names in C++:

```c
typedef struct {
  const wgridrs_complex_f32 *responses; /* [sets][stations][l][m][2][2] */
  size_t sets, stations;
  const size_t *set_of_row;
  const size_t *stations_of_row; /* Two per row. */
  double extent;
  bool full_polarisation;
} wgridrs_a_terms;

bool wgridrs_raster(const wgridrs_image *image, double extent, wgridrs_image *raster);

/* In wgridrs_options. Null by default. */
const wgridrs_a_terms *a_terms;
```

## Meaning

A row between stations `p` and `q` measures `V = ∑ A_p B A_qᴴ exp(−i phase)` over the pixels, where `B` is the
2 × 2 coherency of a pixel and `A` a response. Gridding is the adjoint, `∑ A_pᴴ V A_q exp(+i phase)` over the visibilities.

- With `Intensity`, `B` is the intensity times the identity. The image is the sum of XX and YY, so halve it for Stokes I.
- With `Full`, linear combinations of the four images give Stokes I, Q, U and V for linear or circular feeds.
- Correlations vary fastest, as in a measurement set. The four images follow one another.
- There is one weight and one entry of the mask for all correlations of a visibility.
- Rows can have their stations in either order.
- A point spread function without A-terms needs a plan without them.

## Reasons

**Arrays instead of a function.** EveryBeam computes whole rasters, and arrays are the natural form in Python. A
function that is called for each pixel would be slow there, and hard to use from several threads.

**`wgridrs` chooses the raster.** It is that of the subgrids, so responses need no interpolation. EveryBeam takes the
nearest pixel of A-term images, which causes most of the error of IDG with A-terms. The raster is an `Image`,
with at least 32 × 32 pixels, and is about 1.25 times as wide as the image. It depends only on the two arguments
of `raster`, so it is known before the coordinates are. `plan` rejects responses of another size.

**The caller gives the extent.** It sets the margins of the subgrids, and they set the raster. For a dish, it is the
diameter in wavelengths. For `-aterm-kernel-size` of WSClean, it follows from the size of a grid cell. Too
small a value makes the result inaccurate, which a plan can check on the responses.

**Sets instead of times.** A row refers to its set by index, as it does to its band. Sets can then be time intervals,
frequencies or pointings, and stations that share a response can share an index.

**Single precision.** EveryBeam gives single precision. It limits plans in double precision to an error of about
10⁻⁷ with A-terms. Double precision can be added later without a change to the rest.

**No new transforms.** A plan knows the number of correlations. Only the length of the arrays changes.

## Compared with IDG and EveryBeam

IDG's Python and C++ interfaces take the same data:

| | IDG in Python | Here |
|---|---|---|
| Responses | `(timeslots, stations, m, l, 4)`, single precision | `(sets, stations, l, m, 2, 2)`, single precision |
| Which apply | Offsets into the time axis | One index for each row |
| Stations | One pair for each baseline | One pair for each row |
| Visibilities | `(baselines, times, channels, correlations)` | `(rows, channels, correlations)` |
| Raster | From the padded image and the size of the subgrids, which the caller chooses | From `raster` |
| Extent | Kernel size in cells | Wavelengths |

Rows need no sorting into baselines and times, and may have gaps. IDG needs a buffer for that, which is
where its interface for WSClean keeps the visibilities.

In WSClean, each row comes with its time and both antennas. The gridder calls EveryBeam's `Calculate` for each new time,
as it does for IDG. If this returns true, it appends the responses as a new set. EveryBeam takes any raster, given
by its size, pixel size and shift. It stores m before l, so the axes have to be exchanged.

## Left out for now

- **Responses that vary within a band.** WSClean uses one frequency for each output channel. Until then, make a plan for
  each group of channels.
- **The average beam.** WSClean divides by it. A function `average_beam(plan)` can return the weighted sum of the
  squared responses as an image. It comes before the WSClean integration.

## Order of work

1. `raster`, and `Intensity` on GPUs, in Rust.
2. The other languages.
3. The average beam, then WSClean, and the comparison with IDG on real data.
4. `Full`.
5. The CPU. Until then, a plan with A-terms on the CPU returns an error.
6. Subgrids without A-terms, where they are faster. This is phase 6.
