/// Why a problem cannot be gridded or degridded.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// Both image dimensions must be even and non-zero.
    #[error("image size {0:?} must be even and non-zero")]
    ImageSize([usize; 2]),

    /// Pixel sizes must be positive and finite.
    #[error("pixel size {0:?} must be positive and finite")]
    PixelSize([f64; 2]),

    /// Image centres must be finite.
    #[error("image centre {0:?} must be finite")]
    ImageCentre([f64; 2]),

    /// Baseline coordinates must be finite.
    #[error("uvw coordinate of row {row} is not finite")]
    Uvw {
        /// The offending row.
        row: usize,
    },

    /// Channel frequencies must be positive, finite and sorted within a band.
    #[error("frequencies of band {band} must be positive, finite and sorted")]
    Frequencies {
        /// The offending band.
        band: usize,
    },

    /// The band sizes must add up to the number of frequencies.
    #[error("bands contain {expected} channels but {actual} frequencies were given")]
    FrequencyCount {
        /// Sum of the band sizes.
        expected: usize,
        /// Number of frequencies supplied.
        actual: usize,
    },

    /// Every row needs exactly one band.
    #[error("{rows} rows but {bands} band indices")]
    BandIndexCount {
        /// Number of rows.
        rows: usize,
        /// Number of band indices supplied.
        bands: usize,
    },

    /// No kernel reaches the requested accuracy at this precision and oversampling.
    #[error("accuracy {requested:e} is out of reach, the best available is {reachable:e}")]
    Accuracy {
        /// Relative accuracy asked for.
        requested: f64,
        /// Best relative accuracy within the permitted oversampling.
        reachable: f64,
    },

    /// Weights and masks need one entry per visibility.
    #[error("{actual} weights or mask entries for {expected} visibilities")]
    SelectionLength {
        /// Number of visibilities.
        expected: usize,
        /// Number of entries supplied.
        actual: usize,
    },

    /// Every row needs exactly one set of responses and one pair of stations.
    #[error("{rows} rows but {actual} entries of the A-terms")]
    ATermRows {
        /// Number of rows.
        rows: usize,
        /// Number of entries supplied.
        actual: usize,
    },

    /// The responses must be those of all stations in all directions of the raster, for each set.
    #[error("{actual} responses are not a multiple of the {expected} in a set")]
    Responses {
        /// Number of responses in a set.
        expected: usize,
        /// Number of responses supplied.
        actual: usize,
    },

    /// A row refers to a set or a station that does not exist.
    #[error("row {row} refers to a missing response")]
    UnknownResponse {
        /// The offending row.
        row: usize,
    },

    /// A row uses a response that is not finite.
    #[error("row {row} uses a response that is not finite")]
    MissingResponse {
        /// The offending row.
        row: usize,
    },

    /// The extent of the responses must be finite, not negative, and small enough for the image. It must
    /// be large enough for how fast the responses vary.
    #[error("the extent {0} does not suit the image or the responses")]
    Extent(f64),

    /// A baseline is too long for the pixel size.
    #[error("the pixels are too large for the longest baseline")]
    Undersampled,

    /// The problem needs more rows, channels or w-planes than can be indexed.
    #[error("too many {0} to index")]
    TooLarge(&'static str),

    /// There is no GPU with this index, or this build does not support its kind.
    #[error("no GPU with index {0} was found")]
    NoDevice(usize),

    /// The GPU does not support the precision.
    #[error("the GPU cannot calculate with {0}")]
    DevicePrecision(&'static str),

    /// The GPU does not have enough memory.
    #[error("the GPU cannot allocate {0} bytes")]
    DeviceMemory(usize),

    /// The GPU failed while it was working.
    #[error("the GPU failed: {0}")]
    DeviceFailed(String),

    /// A row refers to a band that does not exist.
    #[error("row {row} refers to missing band {band}")]
    UnknownBand {
        /// The offending row.
        row: usize,
        /// The band it refers to.
        band: usize,
    },
}
