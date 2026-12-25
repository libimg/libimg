#![forbid(unsafe_code)]

//! Core specifications, checked resource budgets, structured errors, and
//! runtime codec/op registries for `libimg`.

pub mod budget;
pub mod error;
pub mod registry;
pub mod spec;

pub use budget::{BudgetTracker, ResourceBudget, WASM32_MAX_BYTES, WASM32_MAX_LIVE_BYTES};
pub use error::{BudgetKind, ErrorContext, ImgError, ImgResult, IoErrorKind};
pub use registry::{
    CodecInfo, CodecOrigin, CodecRegistry, DecodeCapabilities, FormatProbe, OpDescriptor,
    OpParameterKind, OpParameterSchema, OpRegistry, SeekTier,
};
pub use spec::{
    AlphaMode, BitDepth, CANONICAL_TILE_EDGE, CfaPattern, ChannelLayout, Cicp, ColorInfo,
    ImageSpec, Orientation, PixelFormat, Primaries, SampleType, TileGridSpec, TransferFn,
};
