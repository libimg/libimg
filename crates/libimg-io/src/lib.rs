#![forbid(unsafe_code)]

//! Positional range-read transport, coalescing, I/O metering, bounds-checked
//! cursor parsing, and cycle-proof container traversal guards for `libimg`.

pub mod coalesce;
pub mod cursor;
pub mod meter;
pub mod source;

pub use coalesce::{ByteRange, CoalescedSpan, RangeCoalescer, read_vectored_coalesced};
pub use cursor::{CycleGuard, SafeCursor};
pub use meter::{IoMeter, IoSnapshot};
#[cfg(not(target_arch = "wasm32"))]
pub use source::FileSource;
pub use source::{ByteSource, MemorySource, MeteredSource, SliceSource, StreamSource};
