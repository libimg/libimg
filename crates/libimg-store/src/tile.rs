use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use libimg_core::{ImageSpec, ImgError, ImgResult, SampleType, TileGridSpec};
use serde::{Deserialize, Serialize};

use crate::rep::RepKind;

/// 2D tile coordinate within a store's tile grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct TileCoord {
    pub tx: u32,
    pub ty: u32,
}

impl TileCoord {
    #[inline]
    pub const fn new(tx: u32, ty: u32) -> Self {
        Self { tx, ty }
    }

    /// Checked linear tile index `(ty * cols + tx)` within `(cols, rows)`.
    pub fn linear_index(self, cols: u32, rows: u32) -> ImgResult<usize> {
        if self.tx >= cols {
            return Err(ImgError::malformed_bounds(
                "tile x coordinate out of bounds",
                None,
                u64::from(cols.saturating_sub(1)),
                u64::from(self.tx),
            ));
        }
        if self.ty >= rows {
            return Err(ImgError::malformed_bounds(
                "tile y coordinate out of bounds",
                None,
                u64::from(rows.saturating_sub(1)),
                u64::from(self.ty),
            ));
        }
        let idx = u64::from(self.ty)
            .checked_mul(u64::from(cols))
            .and_then(|base| base.checked_add(u64::from(self.tx)))
            .ok_or_else(|| {
                ImgError::overflow(
                    "tile_linear_index",
                    Some(u64::from(self.ty)),
                    Some(u64::from(cols)),
                )
            })?;
        usize::try_from(idx)
            .map_err(|_| ImgError::overflow("tile_linear_index_usize", Some(idx), None))
    }

    /// Pixel origin and clipped extent `(x0, y0, tile_w, tile_h)` for this tile.
    pub fn pixel_rect(
        self,
        spec: &ImageSpec,
        grid: &TileGridSpec,
    ) -> ImgResult<(u32, u32, u32, u32)> {
        let (cols, rows) = grid.grid_dims(spec.width, spec.height)?;
        let _ = self.linear_index(cols, rows)?;
        let x0 = self.tx.checked_mul(grid.tile_width).ok_or_else(|| {
            ImgError::overflow(
                "tile_pixel_x0",
                Some(u64::from(self.tx)),
                Some(u64::from(grid.tile_width)),
            )
        })?;
        let y0 = self.ty.checked_mul(grid.tile_height).ok_or_else(|| {
            ImgError::overflow(
                "tile_pixel_y0",
                Some(u64::from(self.ty)),
                Some(u64::from(grid.tile_height)),
            )
        })?;
        let rem_w = spec.width.saturating_sub(x0);
        let rem_h = spec.height.saturating_sub(y0);
        let tile_w = grid.tile_width.min(rem_w);
        let tile_h = grid.tile_height.min(rem_h);
        if tile_w == 0 || tile_h == 0 {
            return Err(ImgError::malformed(
                "tile pixel extent collapsed to zero",
                None,
            ));
        }
        Ok((x0, y0, tile_w, tile_h))
    }
}

/// Convert IEEE-754 binary16 bits to `f32`, preserving `-0.0`, subnormals, `±Inf`, and `NaN`
/// payloads.
#[inline]
pub const fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let abs = (h & 0x7fff) as u32;
    // Fast path for normal binary16 values (`0x0400..0x7c00`).
    let bits = if abs.wrapping_sub(0x0400) < 0x7800 {
        sign | ((abs + (112 << 10)) << 13)
    } else if abs == 0 {
        sign
    } else if abs < 0x0400 {
        // Subnormal: `abs` in `1..=1023`, `leading_zeros` in `22..=31`.
        let shift = abs.leading_zeros() - 21;
        let mant = (abs << shift) & 0x03ff;
        let exp = (113 - shift) << 23;
        sign | exp | (mant << 13)
    } else {
        // Inf or NaN.
        sign | 0x7f80_0000 | ((abs & 0x03ff) << 13)
    };
    f32::from_bits(bits)
}

/// Convert `f32` to IEEE-754 binary16 bits using round-to-nearest-ties-to-even.
#[inline]
pub const fn f32_to_f16_bits(f: f32) -> u16 {
    let bits = f.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let abs = bits & 0x7fff_ffff;
    // Fast path for normal binary16 range (`[2^-14, 2^16)`); values >= 65520
    // naturally round up to `0x7c00` (`Inf`).
    if abs.wrapping_sub(0x3880_0000) < (0x4780_0000 - 0x3880_0000) {
        let odd = (abs >> 13) & 1;
        let rounded = abs + 0x0000_0fff + odd;
        return sign | (((rounded - 0x3800_0000) >> 13) as u16);
    }
    if abs < 0x3880_0000 {
        if abs < 0x3300_0000 {
            return sign;
        }
        let exp = abs >> 23; // 102..=112
        let mant = (abs & 0x007f_ffff) | 0x0080_0000;
        let shift = (113 - exp) + 13; // 14..=24
        let round_bit = 1u32 << (shift - 1);
        let odd = (mant >> shift) & 1;
        let rounded = (mant + round_bit - 1 + odd) >> shift;
        sign | (rounded as u16)
    } else if abs > 0x7f80_0000 {
        let payload = ((abs >> 13) & 0x03ff) as u16;
        sign | 0x7e00 | payload
    } else {
        sign | 0x7c00
    }
}

/// Immutable copy-on-write (`Arc`-backed) typed sample buffer for a single tile representation.
#[derive(Debug, Clone, PartialEq)]
pub enum TileData {
    U8(Arc<[u8]>),
    U16(Arc<[u16]>),
    /// IEEE-754 binary16 bit patterns (convertible with [`f16_bits_to_f32`] and
    /// [`f32_to_f16_bits`]).
    F16(Arc<[u16]>),
    F32(Arc<[f32]>),
}

impl TileData {
    /// Allocate a zero-initialized [`TileData`] of `sample_count` elements.
    pub fn new_zeroed(sample_type: SampleType, sample_count: usize) -> Self {
        match sample_type {
            SampleType::U8 => Self::U8(Arc::from(vec![0u8; sample_count])),
            SampleType::U16 => Self::U16(Arc::from(vec![0u16; sample_count])),
            SampleType::F16 => Self::F16(Arc::from(vec![0u16; sample_count])),
            SampleType::F32 => Self::F32(Arc::from(vec![0.0f32; sample_count])),
        }
    }

    pub fn from_u8(data: impl Into<Arc<[u8]>>) -> Self {
        Self::U8(data.into())
    }

    pub fn from_u16(data: impl Into<Arc<[u16]>>) -> Self {
        Self::U16(data.into())
    }

    pub fn from_f16_bits(data: impl Into<Arc<[u16]>>) -> Self {
        Self::F16(data.into())
    }

    pub fn from_f32(data: impl Into<Arc<[f32]>>) -> Self {
        Self::F32(data.into())
    }

    #[inline]
    pub fn sample_type(&self) -> SampleType {
        match self {
            Self::U8(_) => SampleType::U8,
            Self::U16(_) => SampleType::U16,
            Self::F16(_) => SampleType::F16,
            Self::F32(_) => SampleType::F32,
        }
    }

    #[inline]
    pub fn sample_count(&self) -> usize {
        match self {
            Self::U8(s) => s.len(),
            Self::U16(s) | Self::F16(s) => s.len(),
            Self::F32(s) => s.len(),
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.sample_count() == 0
    }

    /// Checked byte length (`sample_count * sample_type.byte_size()`).
    pub fn byte_len_u64(&self) -> ImgResult<u64> {
        let count = self.sample_count() as u64;
        let elem = self.sample_type().byte_size() as u64;
        count
            .checked_mul(elem)
            .ok_or_else(|| ImgError::overflow("tile_data_bytes", Some(count), Some(elem)))
    }

    pub fn as_u8(&self) -> Option<&[u8]> {
        match self {
            Self::U8(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_u16(&self) -> Option<&[u16]> {
        match self {
            Self::U16(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_f16_bits(&self) -> Option<&[u16]> {
        match self {
            Self::F16(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<&[f32]> {
        match self {
            Self::F32(s) => Some(s),
            _ => None,
        }
    }

    /// Validate that sample type and element count match `(expected_type, expected_samples)`.
    pub fn validate(&self, expected_type: SampleType, expected_samples: usize) -> ImgResult<()> {
        let actual_type = self.sample_type();
        if actual_type != expected_type {
            return Err(ImgError::malformed(
                format!(
                    "tile sample type mismatch: expected {expected_type:?}, got {actual_type:?}"
                ),
                None,
            ));
        }
        let actual_len = self.sample_count();
        if actual_len != expected_samples {
            return Err(ImgError::malformed_bounds(
                "tile sample count mismatch",
                None,
                expected_samples as u64,
                actual_len as u64,
            ));
        }
        Ok(())
    }
}

/// 64-bit `8x8` sub-tile damage mask for `Pyramid` dirty-tile tracking (`specs/architecture.md` §2.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MipDamage(pub u64);

impl MipDamage {
    pub const NONE: u64 = 0;
    pub const ALL: u64 = !0u64;

    /// Compute the 64-bit `8x8` sub-tile damage mask covering `[rx, rx+rw) x [ry, ry+rh)`
    /// inside a tile of size `(tile_w, tile_h)`.
    pub fn mask_for_rect(rx: u32, ry: u32, rw: u32, rh: u32, tile_w: u32, tile_h: u32) -> u64 {
        if rw == 0 || rh == 0 || tile_w == 0 || tile_h == 0 {
            return Self::NONE;
        }
        let x1 = rx.saturating_add(rw).min(tile_w);
        let y1 = ry.saturating_add(rh).min(tile_h);
        if rx >= x1 || ry >= y1 {
            return Self::NONE;
        }
        let cell_w = tile_w.div_ceil(8).max(1);
        let cell_h = tile_h.div_ceil(8).max(1);
        let bx0 = (rx / cell_w).min(7);
        let by0 = (ry / cell_h).min(7);
        let bx1 = ((x1 - 1) / cell_w).min(7);
        let by1 = ((y1 - 1) / cell_h).min(7);
        let mut mask = 0u64;
        for by in by0..=by1 {
            for bx in bx0..=bx1 {
                mask |= 1u64 << (by * 8 + bx);
            }
        }
        mask
    }
}

/// Cached payload residing in a single `(tile, rep)` slot.
#[derive(Debug, Clone)]
pub(crate) struct TilePayload {
    pub(crate) epoch: u64,
    pub(crate) data: TileData,
    pub(crate) bytes: u64,
}

/// Per-tile 64-bit epoch state machine and multi-representation slot array.
#[derive(Debug)]
pub(crate) struct TileMeta {
    pub(crate) tile_w: u32,
    pub(crate) tile_h: u32,
    pub(crate) auth_epoch: AtomicU64,
    pub(crate) auth_rep: AtomicU8,
    pub(crate) present_mask: AtomicU8,
    pub(crate) mip_damage: AtomicU64,
    pub(crate) view_epoch: [AtomicU64; RepKind::COUNT],
    pub(crate) write_guard: Mutex<()>,
    pub(crate) slots: [Mutex<Option<TilePayload>>; RepKind::COUNT],
    pub(crate) slot_last_access: [AtomicU64; RepKind::COUNT],
    pub(crate) slot_idle_unread: [AtomicBool; RepKind::COUNT],
    pub(crate) slot_last_converted_epoch: [AtomicU64; RepKind::COUNT],
}

impl TileMeta {
    pub(crate) fn new(tile_w: u32, tile_h: u32) -> Self {
        Self {
            tile_w,
            tile_h,
            auth_epoch: AtomicU64::new(0),
            auth_rep: AtomicU8::new(u8::MAX),
            present_mask: AtomicU8::new(0),
            mip_damage: AtomicU64::new(0),
            view_epoch: std::array::from_fn(|_| AtomicU64::new(0)),
            write_guard: Mutex::new(()),
            slots: std::array::from_fn(|_| Mutex::new(None)),
            slot_last_access: std::array::from_fn(|_| AtomicU64::new(0)),
            slot_idle_unread: std::array::from_fn(|_| AtomicBool::new(false)),
            slot_last_converted_epoch: std::array::from_fn(|_| AtomicU64::new(0)),
        }
    }

    #[inline]
    pub(crate) fn set_present(&self, rep: RepKind) {
        self.present_mask.fetch_or(rep.bit(), Ordering::AcqRel);
    }

    #[inline]
    pub(crate) fn clear_present(&self, rep: RepKind) {
        self.present_mask.fetch_and(!rep.bit(), Ordering::AcqRel);
    }
}
