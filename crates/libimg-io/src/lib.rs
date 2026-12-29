#![forbid(unsafe_code)]

//! Positional range-read transport, coalescing, I/O metering, bounds-checked
//! cursor parsing, cycle-proof container traversal guards, shared ISOBMFF,
//! TIFF/BigTIFF, and RIFF container bricks, and clean-room RFC 1950/1951
//! DEFLATE/zlib compression primitives for `libimg`.

pub mod coalesce;
pub mod container;
pub mod cursor;
pub mod deflate;
pub mod isobmff;
pub mod meter;
pub mod source;
#[cfg(not(target_arch = "wasm32"))]
pub mod tee;

pub use coalesce::{ByteRange, CoalescedSpan, RangeCoalescer, read_vectored_coalesced};
pub use cursor::{CycleGuard, SafeCursor};
pub use meter::{IoMeter, IoSnapshot};
#[cfg(not(target_arch = "wasm32"))]
pub use source::FileSource;
pub use source::{ByteSource, MemorySource, MeteredSource, SliceSource, StreamSource};
#[cfg(not(target_arch = "wasm32"))]
pub use tee::{
    ByteSink, CapturedRange, ChunkObserver, DEFAULT_HEADER_RING_BYTES, DEFAULT_TEE_CHUNK_BYTES,
    DEFAULT_TEE_IN_FLIGHT_CHUNKS, HeaderRing, MAX_HEADER_RING_BYTES, MAX_RANGE_TAPS,
    MAX_TEE_CHUNK_BYTES, MAX_TEE_IN_FLIGHT_CHUNKS, MAX_TEE_SINKS, MIN_HEADER_RING_BYTES, MultiSink,
    PrefixedReader, SinkFailure, TeeErrorPolicy, TeeFanout, TeeOptions, TeeReport, VecSink,
    WriterSink,
};

// Appended at EOF so `wasm32` panic-location line numbers remain byte-identical.
#[cfg(not(target_arch = "wasm32"))]
pub mod zip;
#[cfg(not(target_arch = "wasm32"))]
pub use zip::{
    DEFAULT_MAX_ZIP_ENTRIES, EipEntryRole, MAX_ZIP_CD_BYTES, MAX_ZIP_ENTRIES, MAX_ZIP_NAME_BYTES,
    ZipArchiveIndex, ZipCompression, ZipEntrySpan, ZipInspectOptions, inspect_zip_bytes,
    inspect_zip_source, inspect_zip_source_with_options,
};
