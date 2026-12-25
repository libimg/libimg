use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};

use crate::error::{BudgetKind, ImgError, ImgResult};
use crate::spec::ImageSpec;

/// Strict `< 4 GiB` cap applied automatically on `wasm32` targets (`3 GiB` total / `2 GiB` live).
pub const WASM32_MAX_BYTES: u64 = 3 * 1024 * 1024 * 1024;
pub const WASM32_MAX_LIVE_BYTES: u64 = 2 * 1024 * 1024 * 1024;
pub const WASM32_MAX_CHUNK_BYTES: u64 = 256 * 1024 * 1024;

/// Context-scoped resource & adversarial-bomb limits enforced before and during execution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResourceBudget {
    pub max_width: u32,
    pub max_height: u32,
    pub max_pixels: u64,
    pub max_live_bytes: u64,
    pub max_total_bytes: u64,
    pub max_wall_ms: u64,
    pub max_frames: u32,
    pub max_ifd_entries: u32,
    pub max_scans: u32,
    pub max_decompressed_ratio: u32,
    pub max_chunk_bytes: u64,
    pub max_recursion_depth: u32,
    pub max_bytes_read: u64,
    pub max_range_requests: u64,
    pub max_metadata_bytes: u64,
    pub max_tile_count: u64,
}

impl Default for ResourceBudget {
    fn default() -> Self {
        let base = Self {
            max_width: 65_536,
            max_height: 65_536,
            max_pixels: 268_435_456, // 256 MiPx (allows 100 MP, rejects 65535x65535 = 4.29 GP)
            max_live_bytes: 2 * 1024 * 1024 * 1024, // 2 GiB
            max_total_bytes: 4 * 1024 * 1024 * 1024, // 4 GiB
            max_wall_ms: 30_000,
            max_frames: 10_000,
            max_ifd_entries: 2_048,
            max_scans: 64,
            max_decompressed_ratio: 256,
            max_chunk_bytes: 256 * 1024 * 1024, // 256 MiB
            max_recursion_depth: 64,
            max_bytes_read: 2 * 1024 * 1024 * 1024,
            max_range_requests: 10_000,
            max_metadata_bytes: 16 * 1024 * 1024, // 16 MiB
            max_tile_count: 1_048_576,
        };
        #[cfg(target_arch = "wasm32")]
        {
            base.clamped_for_wasm32()
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            base
        }
    }
}

impl ResourceBudget {
    /// Strict adversarial-hardened profile suitable for untrusted network/web inputs.
    pub fn strict() -> Self {
        Self {
            max_width: 16_384,
            max_height: 16_384,
            max_pixels: 67_108_864, // 64 MiPx
            max_live_bytes: 256 * 1024 * 1024,
            max_total_bytes: 512 * 1024 * 1024,
            max_wall_ms: 5_000,
            max_frames: 1_024,
            max_ifd_entries: 1_024,
            max_scans: 16,
            max_decompressed_ratio: 100,
            max_chunk_bytes: 32 * 1024 * 1024,
            max_recursion_depth: 32,
            max_bytes_read: 256 * 1024 * 1024,
            max_range_requests: 1_024,
            max_metadata_bytes: 4 * 1024 * 1024,
            max_tile_count: 65_536,
        }
    }

    /// Clamp memory and read caps strictly below `4 GiB` for 32-bit WebAssembly address spaces.
    #[must_use]
    pub fn clamped_for_wasm32(mut self) -> Self {
        self.max_live_bytes = self.max_live_bytes.min(WASM32_MAX_LIVE_BYTES);
        self.max_total_bytes = self.max_total_bytes.min(WASM32_MAX_BYTES);
        self.max_chunk_bytes = self.max_chunk_bytes.min(WASM32_MAX_CHUNK_BYTES);
        self.max_bytes_read = self.max_bytes_read.min(WASM32_MAX_BYTES);
        if self.max_live_bytes > self.max_total_bytes {
            self.max_live_bytes = self.max_total_bytes;
        }
        self
    }

    /// Validate that all configured limits are strictly positive and internally consistent.
    pub fn validate(&self) -> ImgResult<()> {
        let checks = [
            (BudgetKind::Width, u64::from(self.max_width)),
            (BudgetKind::Height, u64::from(self.max_height)),
            (BudgetKind::Pixels, self.max_pixels),
            (BudgetKind::LiveBytes, self.max_live_bytes),
            (BudgetKind::TotalBytes, self.max_total_bytes),
            (BudgetKind::WallMs, self.max_wall_ms),
            (BudgetKind::Frames, u64::from(self.max_frames)),
            (BudgetKind::IfdEntries, u64::from(self.max_ifd_entries)),
            (BudgetKind::Scans, u64::from(self.max_scans)),
            (
                BudgetKind::DecompressedRatio,
                u64::from(self.max_decompressed_ratio),
            ),
            (BudgetKind::ChunkBytes, self.max_chunk_bytes),
            (
                BudgetKind::RecursionDepth,
                u64::from(self.max_recursion_depth),
            ),
            (BudgetKind::BytesRead, self.max_bytes_read),
            (BudgetKind::RangeRequests, self.max_range_requests),
            (BudgetKind::MetadataBytes, self.max_metadata_bytes),
            (BudgetKind::TileCount, self.max_tile_count),
        ];
        for (kind, val) in checks {
            if val == 0 {
                return Err(ImgError::malformed(
                    format!("resource budget field {kind:?} must be non-zero"),
                    None,
                ));
            }
        }
        if self.max_live_bytes > self.max_total_bytes {
            return Err(ImgError::malformed_bounds(
                "max_live_bytes cannot exceed max_total_bytes",
                None,
                self.max_total_bytes,
                self.max_live_bytes,
            ));
        }
        Ok(())
    }

    /// Check image width, height, and checked `width * height` pixel count against the budget.
    pub fn check_dimensions(&self, width: u32, height: u32) -> ImgResult<u64> {
        if width == 0 || height == 0 {
            return Err(ImgError::malformed(
                "image dimensions must be strictly positive",
                None,
            ));
        }
        if width > self.max_width {
            return Err(ImgError::budget_exceeded(
                BudgetKind::Width,
                u64::from(self.max_width),
                u64::from(width),
            ));
        }
        if height > self.max_height {
            return Err(ImgError::budget_exceeded(
                BudgetKind::Height,
                u64::from(self.max_height),
                u64::from(height),
            ));
        }
        let pixels = u64::from(width)
            .checked_mul(u64::from(height))
            .ok_or_else(|| {
                ImgError::overflow(
                    "check_dimensions",
                    Some(u64::from(width)),
                    Some(u64::from(height)),
                )
            })?;
        if pixels > self.max_pixels {
            return Err(ImgError::budget_exceeded(
                BudgetKind::Pixels,
                self.max_pixels,
                pixels,
            ));
        }
        Ok(pixels)
    }

    /// Check an allocation size against `max_live_bytes`, `max_total_bytes`, and platform `usize`.
    pub fn check_alloc_bytes(&self, bytes: u64) -> ImgResult<()> {
        if bytes > self.max_live_bytes {
            return Err(ImgError::budget_exceeded(
                BudgetKind::LiveBytes,
                self.max_live_bytes,
                bytes,
            ));
        }
        if bytes > self.max_total_bytes {
            return Err(ImgError::budget_exceeded(
                BudgetKind::TotalBytes,
                self.max_total_bytes,
                bytes,
            ));
        }
        #[cfg(target_arch = "wasm32")]
        if bytes >= 4 * 1024 * 1024 * 1024 {
            return Err(ImgError::budget_exceeded(
                BudgetKind::LiveBytes,
                WASM32_MAX_LIVE_BYTES,
                bytes,
            ));
        }
        if usize::try_from(bytes).is_err() {
            return Err(ImgError::overflow("alloc_bytes_usize", Some(bytes), None));
        }
        Ok(())
    }

    /// Check an entire [`ImageSpec`] (dimensions, format, tile count, and total raster bytes) before alloc.
    pub fn check_spec(&self, spec: &ImageSpec) -> ImgResult<u64> {
        spec.format.validate()?;
        let pixels = self.check_dimensions(spec.width, spec.height)?;
        if let Some(tiles) = spec.tile_count()? {
            self.check_tile_count(tiles)?;
        }
        self.check_frames(spec.frame_count)?;
        let icc_bytes = spec
            .color
            .icc_profile
            .as_ref()
            .map_or(0u64, |b| b.len() as u64);
        let exif_bytes = spec.exif.as_ref().map_or(0u64, |b| b.len() as u64);
        let meta_bytes = icc_bytes.checked_add(exif_bytes).ok_or_else(|| {
            ImgError::overflow("spec_metadata_bytes", Some(icc_bytes), Some(exif_bytes))
        })?;
        if meta_bytes > 0 {
            self.check_metadata_bytes(meta_bytes)?;
        }
        let bytes = spec.buffer_bytes_u64()?;
        self.check_alloc_bytes(bytes)?;
        Ok(pixels)
    }

    /// Reject compression bombs where `decompressed_bytes / compressed_bytes > max_decompressed_ratio`.
    pub fn check_decompressed_ratio(
        &self,
        compressed_bytes: u64,
        decompressed_bytes: u64,
    ) -> ImgResult<()> {
        if decompressed_bytes == 0 {
            return Ok(());
        }
        if compressed_bytes == 0 {
            return Err(ImgError::budget_exceeded(
                BudgetKind::DecompressedRatio,
                u64::from(self.max_decompressed_ratio),
                u64::MAX,
            ));
        }
        let max_allowed = u128::from(compressed_bytes) * u128::from(self.max_decompressed_ratio);
        if u128::from(decompressed_bytes) > max_allowed {
            let observed_ratio = decompressed_bytes.div_ceil(compressed_bytes);
            return Err(ImgError::budget_exceeded(
                BudgetKind::DecompressedRatio,
                u64::from(self.max_decompressed_ratio),
                observed_ratio,
            ));
        }
        Ok(())
    }

    /// Check TIFF/EXIF/DNG IFD entry count against `max_ifd_entries`.
    pub fn check_ifd_entries(&self, entries: u32) -> ImgResult<()> {
        if entries > self.max_ifd_entries {
            return Err(ImgError::budget_exceeded(
                BudgetKind::IfdEntries,
                u64::from(self.max_ifd_entries),
                u64::from(entries),
            ));
        }
        Ok(())
    }

    /// Check progressive scan count (e.g. JPEG `SOS`) against `max_scans`.
    pub fn check_scans(&self, scans: u32) -> ImgResult<()> {
        if scans > self.max_scans {
            return Err(ImgError::budget_exceeded(
                BudgetKind::Scans,
                u64::from(self.max_scans),
                u64::from(scans),
            ));
        }
        Ok(())
    }

    /// Check multi-frame/page count against `max_frames` (rejecting `0` frames).
    pub fn check_frames(&self, frames: u32) -> ImgResult<()> {
        if frames == 0 {
            return Err(ImgError::malformed(
                "frame count must be strictly positive",
                None,
            ));
        }
        if frames > self.max_frames {
            return Err(ImgError::budget_exceeded(
                BudgetKind::Frames,
                u64::from(self.max_frames),
                u64::from(frames),
            ));
        }
        Ok(())
    }

    /// Check single container/entropy chunk size against `max_chunk_bytes`.
    pub fn check_chunk_bytes(&self, bytes: u64) -> ImgResult<()> {
        if bytes > self.max_chunk_bytes {
            return Err(ImgError::budget_exceeded(
                BudgetKind::ChunkBytes,
                self.max_chunk_bytes,
                bytes,
            ));
        }
        Ok(())
    }

    /// Check container nesting/IFD chain recursion depth against `max_recursion_depth`.
    pub fn check_depth(&self, depth: u32) -> ImgResult<()> {
        if depth > self.max_recursion_depth {
            return Err(ImgError::budget_exceeded(
                BudgetKind::RecursionDepth,
                u64::from(self.max_recursion_depth),
                u64::from(depth),
            ));
        }
        Ok(())
    }

    /// Check cumulative bytes read against `max_bytes_read`.
    pub fn check_bytes_read(&self, bytes: u64) -> ImgResult<()> {
        if bytes > self.max_bytes_read {
            return Err(ImgError::budget_exceeded(
                BudgetKind::BytesRead,
                self.max_bytes_read,
                bytes,
            ));
        }
        Ok(())
    }

    /// Check transport range-request count against `max_range_requests`.
    pub fn check_range_requests(&self, requests: u64) -> ImgResult<()> {
        if requests > self.max_range_requests {
            return Err(ImgError::budget_exceeded(
                BudgetKind::RangeRequests,
                self.max_range_requests,
                requests,
            ));
        }
        Ok(())
    }

    /// Check metadata payload size against `max_metadata_bytes`.
    pub fn check_metadata_bytes(&self, bytes: u64) -> ImgResult<()> {
        if bytes > self.max_metadata_bytes {
            return Err(ImgError::budget_exceeded(
                BudgetKind::MetadataBytes,
                self.max_metadata_bytes,
                bytes,
            ));
        }
        Ok(())
    }

    /// Check tile count against `max_tile_count`.
    pub fn check_tile_count(&self, tiles: u64) -> ImgResult<()> {
        if tiles > self.max_tile_count {
            return Err(ImgError::budget_exceeded(
                BudgetKind::TileCount,
                self.max_tile_count,
                tiles,
            ));
        }
        Ok(())
    }
}

/// Context-scoped atomic tracker enforcing dual live-watermark and cumulative allocation caps.
#[derive(Debug)]
pub struct BudgetTracker {
    budget: ResourceBudget,
    live_bytes: AtomicU64,
    peak_live_bytes: AtomicU64,
    total_bytes: AtomicU64,
}

impl BudgetTracker {
    /// Create a new tracker bound to `budget`.
    pub fn new(budget: ResourceBudget) -> Self {
        Self {
            budget,
            live_bytes: AtomicU64::new(0),
            peak_live_bytes: AtomicU64::new(0),
            total_bytes: AtomicU64::new(0),
        }
    }

    /// Return the underlying [`ResourceBudget`].
    pub fn budget(&self) -> &ResourceBudget {
        &self.budget
    }

    /// Attempt to reserve `bytes` under both `max_live_bytes` and `max_total_bytes`.
    pub fn try_alloc(&self, bytes: u64) -> ImgResult<()> {
        self.budget.check_alloc_bytes(bytes)?;

        // Check & update total cumulative churn first using a CAS loop.
        loop {
            let cur_total = self.total_bytes.load(Ordering::Relaxed);
            let next_total = cur_total.checked_add(bytes).ok_or_else(|| {
                ImgError::overflow("tracker_total_bytes", Some(cur_total), Some(bytes))
            })?;
            if next_total > self.budget.max_total_bytes {
                return Err(ImgError::budget_exceeded(
                    BudgetKind::TotalBytes,
                    self.budget.max_total_bytes,
                    next_total,
                ));
            }
            if self
                .total_bytes
                .compare_exchange_weak(cur_total, next_total, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
            {
                break;
            }
        }

        // Check & update live watermark; roll back total_bytes on failure.
        loop {
            let cur_live = self.live_bytes.load(Ordering::Relaxed);
            let next_live = match cur_live.checked_add(bytes) {
                Some(v) => v,
                None => {
                    self.total_bytes.fetch_sub(bytes, Ordering::Relaxed);
                    return Err(ImgError::overflow(
                        "tracker_live_bytes",
                        Some(cur_live),
                        Some(bytes),
                    ));
                }
            };
            if next_live > self.budget.max_live_bytes {
                self.total_bytes.fetch_sub(bytes, Ordering::Relaxed);
                return Err(ImgError::budget_exceeded(
                    BudgetKind::LiveBytes,
                    self.budget.max_live_bytes,
                    next_live,
                ));
            }
            if self
                .live_bytes
                .compare_exchange_weak(cur_live, next_live, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
            {
                self.peak_live_bytes.fetch_max(next_live, Ordering::Relaxed);
                break;
            }
        }
        Ok(())
    }

    /// Release `bytes` from the live watermark (saturating at 0).
    pub fn free(&self, bytes: u64) {
        let mut cur = self.live_bytes.load(Ordering::Relaxed);
        loop {
            let next = cur.saturating_sub(bytes);
            match self.live_bytes.compare_exchange_weak(
                cur,
                next,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(actual) => cur = actual,
            }
        }
    }

    pub fn live_bytes(&self) -> u64 {
        self.live_bytes.load(Ordering::Relaxed)
    }

    pub fn peak_live_bytes(&self) -> u64 {
        self.peak_live_bytes.load(Ordering::Relaxed)
    }

    pub fn total_bytes(&self) -> u64 {
        self.total_bytes.load(Ordering::Relaxed)
    }
}
