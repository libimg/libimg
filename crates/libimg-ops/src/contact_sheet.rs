//! Deterministic, `ResourceBudget`-bounded contact-sheet / grid composer.
//!
//! Packs `N` EXIF-oriented thumbnails (aspect-preserving `Fit`) or exact 1:1
//! `FocusCrop` regions into a single `RGBA8` sheet with optional borders,
//! optional crisp `3×5` bitmap frame-index badges, and deterministic per-cell
//! ROI layout metadata — with zero per-item intermediate full-frame buffers.

use libimg_core::{
    BitDepth, BudgetKind, ChannelLayout, ImageSpec, ImgError, ImgResult, Orientation, PixelFormat,
    ResourceBudget, SampleType,
};
use serde::{Deserialize, Serialize};

/// Maximum number of items accepted by [`compose_contact_sheet`].
pub const MAX_CONTACT_SHEET_ITEMS: usize = 4_096;
/// Maximum border thickness in pixels around each contact-sheet cell.
pub const MAX_CONTACT_SHEET_BORDER_PX: u32 = 16;
/// Maximum outer/inter-cell padding in pixels.
pub const MAX_CONTACT_SHEET_PADDING_PX: u32 = 256;

/// Axis-aligned pixel rectangle `(x, y, width, height)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SheetRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

/// How an individual [`ContactSheetItem`] is placed into its cell.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContactSheetCellMode {
    /// Aspect-preserving thumbnail centered inside the cell (exact copy when
    /// dimensions match, integer-exact area/box average when shrinking, and
    /// bilinear interpolation when upscaling).
    #[default]
    Fit,
    /// Exact 1:1 pixel crop centered on `(center_x, center_y)` in upright
    /// (post-orientation) source coordinates, clamped to source bounds and
    /// centered inside the cell if the source is smaller than the cell.
    FocusCrop { center_x: u32, center_y: u32 },
}

/// One borrowed input image to pack into a contact sheet.
#[derive(Debug, Clone, Copy)]
pub struct ContactSheetItem<'a> {
    /// Caller-assigned frame index recorded in [`ContactSheetCellLayout`] and
    /// optionally drawn as a corner badge when `draw_frame_indices` is enabled.
    pub frame_index: u32,
    /// Source raster specification (supports interleaved `Gray`, `GrayAlpha`,
    /// `Rgb`, and `Rgba` in `U8`, `U16`, or `F32`; `F32` samples are clamped to
    /// `[0, 1]` and scaled directly to `u8` without applying
    /// `spec.color.transfer`).
    pub spec: &'a ImageSpec,
    /// Borrowed interleaved source pixel bytes matching `spec.buffer_bytes()`.
    pub data: &'a [u8],
    /// Placement mode (`Fit` thumbnail or 1:1 `FocusCrop`).
    pub mode: ContactSheetCellMode,
}

/// Grid layout and styling options for [`compose_contact_sheet`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContactSheetSpec {
    /// Number of grid columns (`>= 1`).
    pub columns: u32,
    /// Inner width of each cell in pixels (`>= 1`, excluding border).
    pub cell_width: u32,
    /// Inner height of each cell in pixels (`>= 1`, excluding border).
    pub cell_height: u32,
    /// Outer margin and gutter between bordered cells in pixels (`0..=256`).
    pub padding: u32,
    /// Border thickness around each occupied cell in pixels (`0..=16`, e.g. `1`).
    pub border_px: u32,
    /// Background / letterbox RGBA8 fill color.
    pub background: [u8; 4],
    /// Border RGBA8 color drawn when `border_px > 0`.
    pub border_color: [u8; 4],
    /// Apply each item's `spec.orientation` before fitting/cropping (default `true`).
    pub apply_orientation: bool,
    /// Draw a compact `3×5` bitmap `frame_index` badge in the top-left corner of
    /// each cell (clipped cleanly if the cell is smaller than the badge).
    pub draw_frame_indices: bool,
}

impl Default for ContactSheetSpec {
    fn default() -> Self {
        Self {
            columns: 4,
            cell_width: 256,
            cell_height: 256,
            padding: 2,
            border_px: 1,
            background: [18, 18, 18, 255],
            border_color: [64, 64, 64, 255],
            apply_orientation: true,
            draw_frame_indices: false,
        }
    }
}

impl ContactSheetSpec {
    /// Validate grid dimensions, padding, and border bounds.
    pub fn validate(&self) -> ImgResult<()> {
        if self.columns == 0 || self.cell_width == 0 || self.cell_height == 0 {
            return Err(ImgError::malformed(
                "ContactSheetSpec columns, cell_width, and cell_height must be strictly positive",
                None,
            ));
        }
        if self.border_px > MAX_CONTACT_SHEET_BORDER_PX {
            return Err(ImgError::malformed_bounds(
                "ContactSheetSpec.border_px exceeds maximum",
                None,
                u64::from(MAX_CONTACT_SHEET_BORDER_PX),
                u64::from(self.border_px),
            ));
        }
        if self.padding > MAX_CONTACT_SHEET_PADDING_PX {
            return Err(ImgError::malformed_bounds(
                "ContactSheetSpec.padding exceeds maximum",
                None,
                u64::from(MAX_CONTACT_SHEET_PADDING_PX),
                u64::from(self.padding),
            ));
        }
        Ok(())
    }

    /// Compute `(sheet_width, sheet_height, columns, rows)` for `item_count`
    /// items with checked arithmetic.
    pub fn compute_dimensions(&self, item_count: usize) -> ImgResult<(u32, u32, u32, u32)> {
        self.validate()?;
        if item_count == 0 {
            return Err(ImgError::malformed(
                "compose_contact_sheet requires at least one item",
                None,
            ));
        }
        if item_count > MAX_CONTACT_SHEET_ITEMS {
            return Err(ImgError::malformed_bounds(
                "compose_contact_sheet item count exceeds maximum",
                None,
                MAX_CONTACT_SHEET_ITEMS as u64,
                item_count as u64,
            ));
        }
        let cols = self.columns;
        let rows = (item_count as u32).div_ceil(cols);
        let b2 = u64::from(self.border_px) * 2;
        let pad = u64::from(self.padding);
        let slot_w = u64::from(self.cell_width)
            .checked_add(b2)
            .ok_or_else(|| ImgError::overflow("contact_sheet_slot_w", None, None))?;
        let slot_h = u64::from(self.cell_height)
            .checked_add(b2)
            .ok_or_else(|| ImgError::overflow("contact_sheet_slot_h", None, None))?;
        let total_w = u64::from(cols)
            .checked_mul(slot_w)
            .and_then(|v| v.checked_add((u64::from(cols) + 1).checked_mul(pad)?))
            .ok_or_else(|| ImgError::overflow("contact_sheet_width", None, None))?;
        let total_h = u64::from(rows)
            .checked_mul(slot_h)
            .and_then(|v| v.checked_add((u64::from(rows) + 1).checked_mul(pad)?))
            .ok_or_else(|| ImgError::overflow("contact_sheet_height", None, None))?;
        let sw = u32::try_from(total_w)
            .map_err(|_| ImgError::overflow("contact_sheet_width_u32", Some(total_w), None))?;
        let sh = u32::try_from(total_h)
            .map_err(|_| ImgError::overflow("contact_sheet_height_u32", Some(total_h), None))?;
        Ok((sw, sh, cols, rows))
    }
}

/// Deterministic placement metadata for one occupied cell in a [`ContactSheet`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContactSheetCellLayout {
    /// Caller-assigned frame index from [`ContactSheetItem::frame_index`].
    pub frame_index: u32,
    /// Zero-based position in the input `items` slice.
    pub item_index: usize,
    /// Zero-based grid column.
    pub col: u32,
    /// Zero-based grid row.
    pub row: u32,
    /// Inner cell rectangle in sheet coordinates (excluding border).
    pub cell_roi: SheetRect,
    /// Actual rendered image rectangle inside `cell_roi`.
    pub image_roi: SheetRect,
    /// Sampled region in upright (post-orientation) source coordinates.
    pub source_roi: SheetRect,
    /// Upright (post-orientation) source width.
    pub source_oriented_width: u32,
    /// Upright (post-orientation) source height.
    pub source_oriented_height: u32,
    /// EXIF orientation applied when sampling the source.
    pub applied_orientation: Orientation,
    /// `true` for [`ContactSheetCellMode::FocusCrop`], `false` for `Fit`.
    pub is_focus_crop: bool,
}

/// Composed `RGBA8` contact sheet and its deterministic per-cell ROI layout.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContactSheet {
    /// Output `RGBA8` image specification (`orientation = Some(Normal)`).
    pub spec: ImageSpec,
    /// Interleaved `RGBA8` pixel bytes (`width * height * 4`).
    pub data: Vec<u8>,
    /// Grid column count.
    pub columns: u32,
    /// Grid row count.
    pub rows: u32,
    /// Per-item layout metadata in input order.
    pub cells: Vec<ContactSheetCellLayout>,
}

struct ItemReader<'a> {
    data: &'a [u8],
    src_w: usize,
    src_h: usize,
    ow: u32,
    oh: u32,
    orientation: Orientation,
    layout: ChannelLayout,
    sample_type: SampleType,
    channels: usize,
    bps: usize,
    u16_max: u32,
}

impl<'a> ItemReader<'a> {
    fn new(
        item: &ContactSheetItem<'a>,
        idx: usize,
        apply_orientation: bool,
        budget: &ResourceBudget,
    ) -> ImgResult<Self> {
        let spec = item.spec;
        spec.format.validate()?;
        budget.check_dimensions(spec.width, spec.height)?;
        if spec.format.is_planar {
            return Err(ImgError::unsupported(
                format!("contact sheet item {idx} must be interleaved"),
                None,
            ));
        }
        let channels = match spec.format.layout {
            ChannelLayout::Gray => 1,
            ChannelLayout::GrayAlpha => 2,
            ChannelLayout::Rgb => 3,
            ChannelLayout::Rgba => 4,
            other => {
                return Err(ImgError::unsupported(
                    format!("contact sheet item {idx} has unsupported layout {other:?}"),
                    None,
                ));
            }
        };
        if !matches!(
            spec.format.sample_type,
            SampleType::U8 | SampleType::U16 | SampleType::F32
        ) {
            return Err(ImgError::unsupported(
                format!(
                    "contact sheet item {idx} has unsupported sample type {:?}",
                    spec.format.sample_type
                ),
                None,
            ));
        }
        let expected = spec.buffer_bytes()?;
        if item.data.len() != expected {
            return Err(ImgError::malformed_bounds(
                format!("contact sheet item {idx} buffer length mismatch"),
                None,
                expected as u64,
                item.data.len() as u64,
            ));
        }
        let orientation = if apply_orientation {
            spec.orientation.unwrap_or(Orientation::Normal)
        } else {
            Orientation::Normal
        };
        let (ow, oh) = orientation.oriented_dims(spec.width, spec.height);
        let u16_max = match spec.format.bit_depth {
            BitDepth::B10 => 1023,
            BitDepth::B12 => 4095,
            BitDepth::B14 => 16_383,
            _ => 65_535,
        };
        Ok(Self {
            data: item.data,
            src_w: spec.width as usize,
            src_h: spec.height as usize,
            ow,
            oh,
            orientation,
            layout: spec.format.layout,
            sample_type: spec.format.sample_type,
            channels,
            bps: spec.format.sample_type.byte_size(),
            u16_max,
        })
    }

    #[inline]
    fn sample_u8(&self, base: usize, ch: usize) -> u8 {
        let off = base + ch * self.bps;
        match self.sample_type {
            SampleType::U8 => self.data[off],
            SampleType::U16 => {
                let v = u32::from(u16::from_ne_bytes([self.data[off], self.data[off + 1]]))
                    .min(self.u16_max);
                ((v * 255 + self.u16_max / 2) / self.u16_max) as u8
            }
            SampleType::F32 => {
                let v = f32::from_ne_bytes([
                    self.data[off],
                    self.data[off + 1],
                    self.data[off + 2],
                    self.data[off + 3],
                ]);
                if v.is_finite() {
                    (v.clamp(0.0, 1.0) * 255.0).round() as u8
                } else {
                    0
                }
            }
            SampleType::F16 => 0,
        }
    }

    #[inline]
    fn read_oriented_rgba8(&self, ox: usize, oy: usize) -> [u8; 4] {
        let (sx, sy) = self
            .orientation
            .map_oriented_to_source(ox, oy, self.src_w, self.src_h);
        let base = (sy * self.src_w + sx) * self.channels * self.bps;
        if self.sample_type == SampleType::U8 {
            return match self.layout {
                ChannelLayout::Gray => {
                    let g = self.data[base];
                    [g, g, g, 255]
                }
                ChannelLayout::GrayAlpha => {
                    let g = self.data[base];
                    [g, g, g, self.data[base + 1]]
                }
                ChannelLayout::Rgb => [
                    self.data[base],
                    self.data[base + 1],
                    self.data[base + 2],
                    255,
                ],
                _ => [
                    self.data[base],
                    self.data[base + 1],
                    self.data[base + 2],
                    self.data[base + 3],
                ],
            };
        }
        match self.layout {
            ChannelLayout::Gray => {
                let g = self.sample_u8(base, 0);
                [g, g, g, 255]
            }
            ChannelLayout::GrayAlpha => {
                let g = self.sample_u8(base, 0);
                [g, g, g, self.sample_u8(base, 1)]
            }
            ChannelLayout::Rgb => [
                self.sample_u8(base, 0),
                self.sample_u8(base, 1),
                self.sample_u8(base, 2),
                255,
            ],
            _ => [
                self.sample_u8(base, 0),
                self.sample_u8(base, 1),
                self.sample_u8(base, 2),
                self.sample_u8(base, 3),
            ],
        }
    }
}

/// Compute aspect-preserving `(dst_w, dst_h)` fitting `(src_w, src_h)` into
/// `(cell_w, cell_h)` using exact `u128` rounding (zero FP drift across targets).
fn fit_dims(src_w: u32, src_h: u32, cell_w: u32, cell_h: u32) -> (u32, u32) {
    let sw = u128::from(src_w);
    let sh = u128::from(src_h);
    let cw = u128::from(cell_w);
    let ch = u128::from(cell_h);
    if sw * ch >= sh * cw {
        let dh = ((sh * cw + sw / 2) / sw).clamp(1, ch) as u32;
        (cell_w, dh)
    } else {
        let dw = ((sw * ch + sh / 2) / sh).clamp(1, cw) as u32;
        (dw, cell_h)
    }
}

/// Compute clamped 1:1 focus-crop `(start, len)` along one axis.
#[inline]
fn crop_axis(src_len: u32, cell_len: u32, center: u32) -> (u32, u32) {
    if src_len <= cell_len {
        return (0, src_len);
    }
    let half = cell_len / 2;
    let max_start = src_len - cell_len;
    let start = center.saturating_sub(half).min(max_start);
    (start, cell_len)
}

fn draw_border(out: &mut [u8], sheet_w: usize, cell: SheetRect, border_px: u32, color: [u8; 4]) {
    if border_px == 0 {
        return;
    }
    let b = border_px as usize;
    let x0 = (cell.x as usize) - b;
    let y0 = (cell.y as usize) - b;
    let outer_w = (cell.width as usize) + 2 * b;
    let outer_h = (cell.height as usize) + 2 * b;
    for dy in 0..b {
        for y in [y0 + dy, y0 + outer_h - 1 - dy] {
            let row = &mut out[(y * sheet_w + x0) * 4..(y * sheet_w + x0 + outer_w) * 4];
            for px in row.as_chunks_mut::<4>().0 {
                px.copy_from_slice(&color);
            }
        }
    }
    for y in (y0 + b)..(y0 + outer_h - b) {
        for dx in 0..b {
            let l = (y * sheet_w + x0 + dx) * 4;
            let r = (y * sheet_w + x0 + outer_w - 1 - dx) * 4;
            out[l..l + 4].copy_from_slice(&color);
            out[r..r + 4].copy_from_slice(&color);
        }
    }
}

/// Original `3×5` bitmap glyphs for ASCII digits `0..=9` (MSB = left column).
const DIGITS_3X5: [[u8; 5]; 10] = [
    [0b111, 0b101, 0b101, 0b101, 0b111], // 0
    [0b010, 0b110, 0b010, 0b010, 0b111], // 1
    [0b111, 0b001, 0b111, 0b100, 0b111], // 2
    [0b111, 0b001, 0b111, 0b001, 0b111], // 3
    [0b101, 0b101, 0b111, 0b001, 0b001], // 4
    [0b111, 0b100, 0b111, 0b001, 0b111], // 5
    [0b111, 0b100, 0b111, 0b101, 0b111], // 6
    [0b111, 0b001, 0b001, 0b010, 0b010], // 7
    [0b111, 0b101, 0b111, 0b101, 0b111], // 8
    [0b111, 0b101, 0b111, 0b001, 0b111], // 9
];

fn draw_frame_index_badge(out: &mut [u8], sheet_w: usize, cell: SheetRect, frame_index: u32) {
    let mut digits = [0u8; 10];
    let mut n = 0usize;
    let mut v = frame_index;
    loop {
        digits[n] = (v % 10) as u8;
        n += 1;
        v /= 10;
        if v == 0 {
            break;
        }
    }
    digits[..n].reverse();

    let cw = cell.width as usize;
    let ch = cell.height as usize;
    let badge_w = (n * 4 + 1).min(cw); // 1px left pad + n*(3px + 1px gap/right pad)
    let badge_h = 7usize.min(ch); // 1px top + 5px glyph + 1px bottom
    let cx = cell.x as usize;
    let cy = cell.y as usize;
    const BG: [u8; 4] = [0, 0, 0, 255];
    const FG: [u8; 4] = [255, 255, 255, 255];

    for dy in 0..badge_h {
        let row =
            &mut out[((cy + dy) * sheet_w + cx) * 4..((cy + dy) * sheet_w + cx + badge_w) * 4];
        for px in row.as_chunks_mut::<4>().0 {
            px.copy_from_slice(&BG);
        }
    }
    for (di, &d) in digits[..n].iter().enumerate() {
        let glyph = DIGITS_3X5[d as usize];
        let gx0 = 1 + di * 4;
        for (gy, &bits) in glyph.iter().enumerate() {
            let py = 1 + gy;
            if py >= ch {
                break;
            }
            for gx in 0..3 {
                let px = gx0 + gx;
                if px >= cw {
                    break;
                }
                if (bits & (1 << (2 - gx))) != 0 {
                    let off = ((cy + py) * sheet_w + cx + px) * 4;
                    out[off..off + 4].copy_from_slice(&FG);
                }
            }
        }
    }
}

/// Fixed-point (Q16) bilinear coordinate for deterministic cross-platform upscaling.
#[inline]
fn bilinear_coord_q16(dst_i: usize, dst_len: usize, src_len: usize) -> (usize, usize, u64) {
    if src_len <= 1 {
        return (0, 0, 0);
    }
    // Pixel-center mapping: ((2*dst_i + 1) * src_len) / (2*dst_len) - 0.5
    let num = ((2 * dst_i as u128 + 1) * (src_len as u128)) << 16;
    let den = 2 * dst_len as u128;
    let half = 1u128 << 15;
    let pos = (num / den).saturating_sub(half);
    let max_pos = ((src_len - 1) as u128) << 16;
    let clamped = pos.min(max_pos);
    let i0 = (clamped >> 16) as usize;
    let i1 = (i0 + 1).min(src_len - 1);
    let frac = (clamped & 0xFFFF) as u64;
    (i0, i1, frac)
}

fn blit_item(
    reader: &ItemReader<'_>,
    src_roi: SheetRect,
    dst_roi: SheetRect,
    out: &mut [u8],
    sheet_w: usize,
) {
    let sx0 = src_roi.x as usize;
    let sy0 = src_roi.y as usize;
    let sw = src_roi.width as usize;
    let sh = src_roi.height as usize;
    let dx0 = dst_roi.x as usize;
    let dy0 = dst_roi.y as usize;
    let dw = dst_roi.width as usize;
    let dh = dst_roi.height as usize;

    // Exact 1:1 copy (focus crops and same-size thumbnails).
    if sw == dw && sh == dh {
        for dy in 0..dh {
            let row_off = ((dy0 + dy) * sheet_w + dx0) * 4;
            for dx in 0..dw {
                let px = reader.read_oriented_rgba8(sx0 + dx, sy0 + dy);
                let off = row_off + dx * 4;
                out[off..off + 4].copy_from_slice(&px);
            }
        }
        return;
    }

    // Integer-exact box average when downsampling along both axes (every source
    // pixel is visited at most once, so runtime is strictly O(sw * sh)).
    if sw >= dw && sh >= dh {
        for dy in 0..dh {
            let y_start = ((dy as u64 * sh as u64) / dh as u64) as usize;
            let y_end = (((dy as u64 + 1) * sh as u64) / dh as u64) as usize;
            let y_end = y_end.max(y_start + 1).min(sh);
            let row_off = ((dy0 + dy) * sheet_w + dx0) * 4;
            for dx in 0..dw {
                let x_start = ((dx as u64 * sw as u64) / dw as u64) as usize;
                let x_end = (((dx as u64 + 1) * sw as u64) / dw as u64) as usize;
                let x_end = x_end.max(x_start + 1).min(sw);
                let mut acc = [0u64; 4];
                for sy in y_start..y_end {
                    for sx in x_start..x_end {
                        let p = reader.read_oriented_rgba8(sx0 + sx, sy0 + sy);
                        acc[0] += u64::from(p[0]);
                        acc[1] += u64::from(p[1]);
                        acc[2] += u64::from(p[2]);
                        acc[3] += u64::from(p[3]);
                    }
                }
                let cnt = ((y_end - y_start) as u64) * ((x_end - x_start) as u64);
                let half = cnt / 2;
                let off = row_off + dx * 4;
                out[off..off + 4].copy_from_slice(&[
                    ((acc[0] + half) / cnt) as u8,
                    ((acc[1] + half) / cnt) as u8,
                    ((acc[2] + half) / cnt) as u8,
                    ((acc[3] + half) / cnt) as u8,
                ]);
            }
        }
        return;
    }

    // Integer-exact Q16 bilinear interpolation when upscaling (or mixed axis).
    const ONE: u64 = 1 << 16;
    const ROUND: u64 = 1 << 31;
    for dy in 0..dh {
        let (y0, y1, fy) = bilinear_coord_q16(dy, dh, sh);
        let wy0 = ONE - fy;
        let row_off = ((dy0 + dy) * sheet_w + dx0) * 4;
        for dx in 0..dw {
            let (x0, x1, fx) = bilinear_coord_q16(dx, dw, sw);
            let wx0 = ONE - fx;
            let p00 = reader.read_oriented_rgba8(sx0 + x0, sy0 + y0);
            let p10 = reader.read_oriented_rgba8(sx0 + x1, sy0 + y0);
            let p01 = reader.read_oriented_rgba8(sx0 + x0, sy0 + y1);
            let p11 = reader.read_oriented_rgba8(sx0 + x1, sy0 + y1);
            let w00 = wx0 * wy0;
            let w10 = fx * wy0;
            let w01 = wx0 * fy;
            let w11 = fx * fy;
            let mut dst = [0u8; 4];
            for c in 0..4 {
                let s = u64::from(p00[c]) * w00
                    + u64::from(p10[c]) * w10
                    + u64::from(p01[c]) * w01
                    + u64::from(p11[c]) * w11;
                dst[c] = ((s + ROUND) >> 32) as u8;
            }
            let off = row_off + dx * 4;
            out[off..off + 4].copy_from_slice(&dst);
        }
    }
}

/// Compose `items` into a deterministic `RGBA8` contact sheet under `budget`.
///
/// Validates all item specs and buffer lengths, checks output dimensions, grid
/// cell count (`max_tile_count`), and combined output + layout allocation
/// (`max_live_bytes` / `max_total_bytes`) before allocating.
pub fn compose_contact_sheet(
    items: &[ContactSheetItem<'_>],
    sheet: &ContactSheetSpec,
    budget: &ResourceBudget,
) -> ImgResult<ContactSheet> {
    budget.validate()?;
    let (sheet_w, sheet_h, cols, rows) = sheet.compute_dimensions(items.len())?;
    budget.check_dimensions(sheet_w, sheet_h)?;
    let grid_cells = u64::from(cols)
        .checked_mul(u64::from(rows))
        .ok_or_else(|| ImgError::overflow("contact_sheet_cells", None, None))?;
    budget.check_tile_count(grid_cells)?;

    let mut out_spec = ImageSpec::new(sheet_w, sheet_h, PixelFormat::RGBA8)?;
    out_spec.orientation = Some(Orientation::Normal);
    let out_bytes = out_spec.buffer_bytes_u64()?;
    let cells_bytes = (items.len() as u64)
        .checked_mul(core::mem::size_of::<ContactSheetCellLayout>() as u64)
        .ok_or_else(|| ImgError::overflow("contact_sheet_layout_bytes", None, None))?;
    let readers_bytes = (items.len() as u64)
        .checked_mul(core::mem::size_of::<ItemReader<'_>>() as u64)
        .ok_or_else(|| ImgError::overflow("contact_sheet_readers_bytes", None, None))?;
    let peak = out_bytes
        .checked_add(cells_bytes)
        .and_then(|v| v.checked_add(readers_bytes))
        .ok_or_else(|| ImgError::overflow("contact_sheet_peak_bytes", None, None))?;
    budget.check_alloc_bytes(peak)?;

    let mut readers = Vec::new();
    readers.try_reserve_exact(items.len()).map_err(|_| {
        ImgError::budget_exceeded(BudgetKind::LiveBytes, budget.max_live_bytes, peak)
    })?;
    for (idx, item) in items.iter().enumerate() {
        readers.push(ItemReader::new(item, idx, sheet.apply_orientation, budget)?);
    }

    let out_len = out_bytes as usize;
    let mut data = Vec::new();
    data.try_reserve_exact(out_len).map_err(|_| {
        ImgError::budget_exceeded(BudgetKind::LiveBytes, budget.max_live_bytes, peak)
    })?;
    let bg = sheet.background;
    if bg[0] == bg[1] && bg[1] == bg[2] && bg[2] == bg[3] {
        data.resize(out_len, bg[0]);
    } else {
        data.resize(out_len, 0);
        for px in data.as_chunks_mut::<4>().0 {
            px.copy_from_slice(&bg);
        }
    }

    let mut cells = Vec::new();
    cells.try_reserve_exact(items.len()).map_err(|_| {
        ImgError::budget_exceeded(BudgetKind::LiveBytes, budget.max_live_bytes, peak)
    })?;

    let stride_x = sheet.cell_width + 2 * sheet.border_px + sheet.padding;
    let stride_y = sheet.cell_height + 2 * sheet.border_px + sheet.padding;
    let sw_usize = sheet_w as usize;

    for (idx, (item, reader)) in items.iter().zip(readers.iter()).enumerate() {
        let col = (idx as u32) % cols;
        let row = (idx as u32) / cols;
        let cell_roi = SheetRect {
            x: sheet.padding + sheet.border_px + col * stride_x,
            y: sheet.padding + sheet.border_px + row * stride_y,
            width: sheet.cell_width,
            height: sheet.cell_height,
        };
        draw_border(
            &mut data,
            sw_usize,
            cell_roi,
            sheet.border_px,
            sheet.border_color,
        );

        let (source_roi, dst_w, dst_h, is_focus_crop) = match item.mode {
            ContactSheetCellMode::Fit => {
                let (dw, dh) = fit_dims(reader.ow, reader.oh, sheet.cell_width, sheet.cell_height);
                (
                    SheetRect {
                        x: 0,
                        y: 0,
                        width: reader.ow,
                        height: reader.oh,
                    },
                    dw,
                    dh,
                    false,
                )
            }
            ContactSheetCellMode::FocusCrop { center_x, center_y } => {
                let (sx, cw) = crop_axis(reader.ow, sheet.cell_width, center_x);
                let (sy, ch) = crop_axis(reader.oh, sheet.cell_height, center_y);
                (
                    SheetRect {
                        x: sx,
                        y: sy,
                        width: cw,
                        height: ch,
                    },
                    cw,
                    ch,
                    true,
                )
            }
        };

        let image_roi = SheetRect {
            x: cell_roi.x + (sheet.cell_width - dst_w) / 2,
            y: cell_roi.y + (sheet.cell_height - dst_h) / 2,
            width: dst_w,
            height: dst_h,
        };
        blit_item(reader, source_roi, image_roi, &mut data, sw_usize);
        if sheet.draw_frame_indices {
            draw_frame_index_badge(&mut data, sw_usize, cell_roi, item.frame_index);
        }

        cells.push(ContactSheetCellLayout {
            frame_index: item.frame_index,
            item_index: idx,
            col,
            row,
            cell_roi,
            image_roi,
            source_roi,
            source_oriented_width: reader.ow,
            source_oriented_height: reader.oh,
            applied_orientation: reader.orientation,
            is_focus_crop,
        });
    }

    Ok(ContactSheet {
        spec: out_spec,
        data,
        columns: cols,
        rows,
        cells,
    })
}
