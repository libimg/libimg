#![forbid(unsafe_code)]

//! 64-bit tile-epoch multi-representation store, clean-first 4-tier LRU eviction pool,
//! and cancellable lock-free CAS passive idle sync for `libimg`.

pub mod idle_sync;
pub mod pool;
pub mod rep;
pub mod store;
pub mod telemetry;
pub mod tile;

pub use idle_sync::{FgGuard, IdleStepReport, IdleSyncPolicy};
pub use pool::{EvictionTier, StorePool};
pub use rep::{RepKind, RepMask, expected_sample_count, pyramid_level_dims};
pub use store::{FnTileSource, ImageStore, TileSource};
pub use telemetry::{AtomicStoreTelemetry, StoreTelemetry};
pub use tile::{MipDamage, TileCoord, TileData, f16_bits_to_f32, f32_to_f16_bits};

#[cfg(test)]
mod tests;
