use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use libimg_core::{ImgError, ImgResult};
use serde::{Deserialize, Serialize};

use crate::telemetry::AtomicStoreTelemetry;

/// Background idle representation pre-warming policy (`specs/architecture.md` §2.3 item 4).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum IdleSyncPolicy {
    /// Deterministic CLI/batch default: zero speculative background work.
    #[default]
    Off,
    /// Cancellable CAS idle sync triggered when foreground is quiet and pool < soft_watermark.
    Adaptive {
        quiet_window_ms: u64,
        tile_quantum: usize,
        max_pool_fraction: f32,
    },
}

impl IdleSyncPolicy {
    pub const fn adaptive_default() -> Self {
        Self::Adaptive {
            quiet_window_ms: 50,
            tile_quantum: 16,
            max_pool_fraction: 0.75,
        }
    }

    pub fn validate(&self) -> ImgResult<()> {
        if let Self::Adaptive {
            tile_quantum,
            max_pool_fraction,
            ..
        } = *self
        {
            if tile_quantum == 0 {
                return Err(ImgError::malformed(
                    "IdleSyncPolicy::Adaptive tile_quantum must be >= 1",
                    None,
                ));
            }
            if !max_pool_fraction.is_finite() || max_pool_fraction <= 0.0 || max_pool_fraction > 1.0
            {
                return Err(ImgError::malformed(
                    "IdleSyncPolicy::Adaptive max_pool_fraction must be in (0.0, 1.0]",
                    None,
                ));
            }
        }
        Ok(())
    }
}

/// Summary returned by a cooperative [`crate::ImageStore::step_idle_sync`] slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct IdleStepReport {
    pub tiles_synced: u64,
    pub tiles_aborted_cas: u64,
    pub tiles_skipped_budget: u64,
    pub elapsed_us: u64,
    pub pre_empted: bool,
}

/// RAII foreground activity guard.
///
/// While alive, `fg_in_flight > 0` signals any concurrent or cooperative idle-sync worker to abort
/// immediately without blocking foreground operations.
#[derive(Debug)]
pub struct FgGuard<'a> {
    fg_in_flight: &'a AtomicUsize,
    clock: &'a MonotonicClock,
    last_fg_ns: &'a AtomicU64,
    started_ns: u64,
    telemetry: &'a AtomicStoreTelemetry,
}

impl<'a> FgGuard<'a> {
    pub(crate) fn enter(
        fg_in_flight: &'a AtomicUsize,
        clock: &'a MonotonicClock,
        last_fg_ns: &'a AtomicU64,
        telemetry: &'a AtomicStoreTelemetry,
    ) -> Self {
        fg_in_flight.fetch_add(1, Ordering::AcqRel);
        let started_ns = clock.now_ns();
        last_fg_ns.store(started_ns, Ordering::Release);
        Self {
            fg_in_flight,
            clock,
            last_fg_ns,
            started_ns,
            telemetry,
        }
    }
}

impl Drop for FgGuard<'_> {
    fn drop(&mut self) {
        let now = self.clock.now_ns();
        self.last_fg_ns.store(now, Ordering::Release);
        let dt = now.saturating_sub(self.started_ns);
        self.telemetry.record_fg_ns(dt);
        self.fg_in_flight.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Platform-safe monotonic clock (`std::time::Instant` on native, monotonic logical counter on `wasm32`).
#[derive(Debug)]
pub(crate) struct MonotonicClock {
    #[cfg(not(target_arch = "wasm32"))]
    origin: std::time::Instant,
    logical_ns: AtomicU64,
}

impl MonotonicClock {
    pub(crate) fn new() -> Self {
        Self {
            #[cfg(not(target_arch = "wasm32"))]
            origin: std::time::Instant::now(),
            logical_ns: AtomicU64::new(0),
        }
    }

    #[inline]
    pub(crate) fn now_ns(&self) -> u64 {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let wall = self.origin.elapsed().as_nanos();
            let wall_u64 = u64::try_from(wall).unwrap_or(u64::MAX);
            let offset = self.logical_ns.load(Ordering::Relaxed);
            wall_u64.saturating_add(offset)
        }
        #[cfg(target_arch = "wasm32")]
        {
            // Cooperative monotonic tick: never calls `std::time::Instant::now()` (which panics on wasm32-unknown-unknown).
            self.logical_ns.fetch_add(1_000, Ordering::Relaxed)
        }
    }

    #[inline]
    pub(crate) fn advance_ns(&self, delta_ns: u64) {
        self.logical_ns.fetch_add(delta_ns, Ordering::Relaxed);
    }
}
