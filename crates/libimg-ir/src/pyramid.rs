//! Pure-image, `ResourceBudget`-guarded multi-resolution RGBA `f32` [`TilePyramid`] IR.
//!
//! Each mip level uses standard `max(1, floor(dim / 2))` halving (`next_mip_dims`),
//! supports [`MipDownsampleFilter::Box2x2`] (partitioning odd trailing edges without
//! dropping pixels, matching the `libimg-wgpu` `mipmap_2x2` kernel) and separable
//! anti-aliased [`MipDownsampleFilter::Lanczos`] (reusing [`libimg_ops::ResampleTable`]),
//! and exposes overflow-safe [`TileCoord`], [`TileRange`], ROI projection, and
//! viewport tile queries.

use libimg_core::{
    BudgetKind, BudgetTracker, CANONICAL_TILE_EDGE, ImgError, ImgResult, ResourceBudget,
};
use libimg_ops::spatial::{
    MAX_STACK_TAPS, ZERO_TAP_INDEX, resample_h_row_safe, resample_v_row_safe,
};
use libimg_ops::{BorderMode, ResampleFilter, ResampleTable};
use serde::{Deserialize, Serialize};

use crate::mask::RectU32;
use crate::mask_ops::ImageViewF32;

/// Default square tile edge in pixels (matches [`CANONICAL_TILE_EDGE`]).
pub const DEFAULT_PYRAMID_TILE_EDGE: u32 = CANONICAL_TILE_EDGE;

/// Maximum supported square tile edge in pixels for a [`TilePyramid`].
pub const MAX_PYRAMID_TILE_EDGE: u32 = 4096;

/// Maximum number of mip levels representable for `u32` image dimensions (`1..=32`).
pub const MAX_PYRAMID_LEVELS: usize = 32;

const RGBA_F32_BYTES: u64 = 16;

/// Downsampling filter used to synthesize successive [`TilePyramid`] mip levels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MipDownsampleFilter {
    /// Exact `2x2` box average on even dimensions; when a source axis is odd, the
    /// final destination sample absorbs the trailing third pixel (`[2*d, src_len)`)
    /// so every source pixel contributes once and constant images stay exact.
    #[default]
    Box2x2,
    /// Separable anti-aliased Lanczos-3 resampling via [`libimg_ops::ResampleTable`].
    Lanczos,
}

/// Configuration for building a [`TilePyramid`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PyramidConfig {
    /// Square tile edge in pixels (`1..=MAX_PYRAMID_TILE_EDGE`).
    pub tile_edge: u32,
    /// Mip-level downsampling filter.
    pub filter: MipDownsampleFilter,
    /// Border sampling policy used by [`MipDownsampleFilter::Lanczos`].
    pub border: BorderMode,
    /// Optional cap on the number of levels (`None` builds the full chain down to `1x1`;
    /// `Some(0)` is rejected; values above the natural chain length stop at `1x1`).
    pub max_levels: Option<usize>,
}

impl Default for PyramidConfig {
    fn default() -> Self {
        Self {
            tile_edge: DEFAULT_PYRAMID_TILE_EDGE,
            filter: MipDownsampleFilter::Box2x2,
            border: BorderMode::Clamp,
            max_levels: None,
        }
    }
}

impl PyramidConfig {
    /// Validate tile edge and optional level cap.
    pub fn validate(&self) -> ImgResult<()> {
        validate_tile_edge(self.tile_edge)?;
        if let Some(0) = self.max_levels {
            return Err(ImgError::malformed(
                "PyramidConfig.max_levels must be >= 1 when specified",
                None,
            ));
        }
        Ok(())
    }
}

/// Coordinate addressing one tile `(tx, ty)` inside mip `level` of a [`TilePyramid`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct TileCoord {
    pub level: u32,
    pub tx: u32,
    pub ty: u32,
}

impl TileCoord {
    #[inline]
    pub const fn new(level: u32, tx: u32, ty: u32) -> Self {
        Self { level, tx, ty }
    }

    /// Return the corresponding coarser-level parent tile coordinate (`level + 1`).
    #[inline]
    pub const fn parent(self) -> Option<Self> {
        match self.level.checked_add(1) {
            Some(level) => Some(Self {
                level,
                tx: self.tx / 2,
                ty: self.ty / 2,
            }),
            None => None,
        }
    }

    /// Return the four candidate finer-level child tile coordinates (`level - 1`),
    /// or `None` when `level == 0` or doubling overflows `u32`.
    #[inline]
    pub const fn children(self) -> Option<[Self; 4]> {
        let Some(level) = self.level.checked_sub(1) else {
            return None;
        };
        let Some(x0) = self.tx.checked_mul(2) else {
            return None;
        };
        let Some(y0) = self.ty.checked_mul(2) else {
            return None;
        };
        Some([
            Self::new(level, x0, y0),
            Self::new(level, x0 + 1, y0),
            Self::new(level, x0, y0 + 1),
            Self::new(level, x0 + 1, y0 + 1),
        ])
    }
}

/// Half-open rectangular tile-index span `[tx_start, tx_end) x [ty_start, ty_end)`
/// within a single mip `level`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TileRange {
    pub level: u32,
    pub tx_start: u32,
    pub ty_start: u32,
    pub tx_end: u32,
    pub ty_end: u32,
}

impl TileRange {
    /// Construct an empty range at `level`.
    #[inline]
    pub const fn empty(level: u32) -> Self {
        Self {
            level,
            tx_start: 0,
            ty_start: 0,
            tx_end: 0,
            ty_end: 0,
        }
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.tx_start >= self.tx_end || self.ty_start >= self.ty_end
    }

    #[inline]
    pub const fn cols(self) -> u32 {
        if self.is_empty() {
            0
        } else {
            self.tx_end - self.tx_start
        }
    }

    #[inline]
    pub const fn rows(self) -> u32 {
        if self.is_empty() {
            0
        } else {
            self.ty_end - self.ty_start
        }
    }

    /// Total number of tiles covered by this range (overflow-free in `u64`).
    #[inline]
    pub const fn tile_count(self) -> u64 {
        (self.cols() as u64) * (self.rows() as u64)
    }

    /// Iterate covered [`TileCoord`]s in deterministic row-major order without allocating.
    #[inline]
    pub fn iter(self) -> TileRangeIter {
        let (tx, ty) = if self.is_empty() {
            (self.tx_end, self.ty_end)
        } else {
            (self.tx_start, self.ty_start)
        };
        TileRangeIter {
            range: self,
            tx,
            ty,
        }
    }

    /// Collect all covered [`TileCoord`]s after checking `budget.max_tile_count` and
    /// `budget.check_alloc_bytes`.
    pub fn collect_checked(self, budget: &ResourceBudget) -> ImgResult<Vec<TileCoord>> {
        budget.validate()?;
        let count = self.tile_count();
        budget.check_tile_count(count)?;
        let elem = core::mem::size_of::<TileCoord>() as u64;
        let bytes = count.checked_mul(elem).ok_or_else(|| {
            ImgError::overflow("pyramid_tile_range_bytes", Some(count), Some(elem))
        })?;
        budget.check_alloc_bytes(bytes)?;
        let cap = usize::try_from(count)
            .map_err(|_| ImgError::overflow("pyramid_tile_range_usize", Some(count), None))?;
        let mut out = Vec::new();
        out.try_reserve_exact(cap).map_err(|_| {
            ImgError::budget_exceeded(BudgetKind::LiveBytes, budget.max_live_bytes, bytes)
        })?;
        out.extend(self.iter());
        Ok(out)
    }
}

/// Row-major iterator over a [`TileRange`].
#[derive(Debug, Clone, Copy)]
pub struct TileRangeIter {
    range: TileRange,
    tx: u32,
    ty: u32,
}

impl Iterator for TileRangeIter {
    type Item = TileCoord;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.ty >= self.range.ty_end || self.range.tx_start >= self.range.tx_end {
            return None;
        }
        let coord = TileCoord::new(self.range.level, self.tx, self.ty);
        self.tx += 1;
        if self.tx >= self.range.tx_end {
            self.tx = self.range.tx_start;
            self.ty += 1;
        }
        Some(coord)
    }
}

/// Compute the next mip level's dimensions: `(max(1, width / 2), max(1, height / 2))`.
#[inline]
pub const fn next_mip_dims(width: u32, height: u32) -> (u32, u32) {
    let nw = width / 2;
    let nh = height / 2;
    (if nw == 0 { 1 } else { nw }, if nh == 0 { 1 } else { nh })
}

/// Downsample an RGBA `f32` frame by one mip step using [`MipDownsampleFilter::Box2x2`]
/// semantics into a pre-allocated `dst` slice of length `dw * dh` where
/// `(dw, dh) = next_mip_dims(src.width, src.height)`.
pub fn downsample_box2x2_rgba_f32(
    src: &ImageViewF32<'_>,
    dst: &mut [[f32; 4]],
) -> ImgResult<(u32, u32)> {
    let src_px = checked_level_pixels(src.width, src.height)?;
    if src.pixels.len() as u64 != src_px {
        return Err(ImgError::malformed_bounds(
            "box2x2 source RGBA f32 slice length mismatch",
            None,
            src_px,
            src.pixels.len() as u64,
        ));
    }
    let (dw, dh) = next_mip_dims(src.width, src.height);
    let dst_px = checked_level_pixels(dw, dh)?;
    if dst.len() as u64 != dst_px {
        return Err(ImgError::malformed_bounds(
            "box2x2 destination RGBA f32 slice length mismatch",
            None,
            dst_px,
            dst.len() as u64,
        ));
    }
    downsample_box2x2_unchecked(
        src.width as usize,
        src.height as usize,
        src.pixels,
        dw as usize,
        dh as usize,
        dst,
    );
    Ok((dw, dh))
}

/// One validated RGBA `f32` mip level inside a [`TilePyramid`].
#[derive(Debug, Clone, PartialEq)]
pub struct PyramidLevel {
    level: u32,
    width: u32,
    height: u32,
    tile_edge: u32,
    tile_cols: u32,
    tile_rows: u32,
    pixels: Vec<[f32; 4]>,
}

impl PyramidLevel {
    #[inline]
    pub const fn level(&self) -> u32 {
        self.level
    }

    #[inline]
    pub const fn width(&self) -> u32 {
        self.width
    }

    #[inline]
    pub const fn height(&self) -> u32 {
        self.height
    }

    #[inline]
    pub const fn dims(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    #[inline]
    pub const fn tile_edge(&self) -> u32 {
        self.tile_edge
    }

    #[inline]
    pub const fn tile_cols(&self) -> u32 {
        self.tile_cols
    }

    #[inline]
    pub const fn tile_rows(&self) -> u32 {
        self.tile_rows
    }

    #[inline]
    pub const fn grid_dims(&self) -> (u32, u32) {
        (self.tile_cols, self.tile_rows)
    }

    #[inline]
    pub const fn tile_count(&self) -> u64 {
        (self.tile_cols as u64) * (self.tile_rows as u64)
    }

    #[inline]
    pub fn byte_len(&self) -> u64 {
        (self.pixels.len() as u64) * RGBA_F32_BYTES
    }

    #[inline]
    pub fn pixels(&self) -> &[[f32; 4]] {
        &self.pixels
    }

    /// Borrow this level as an [`ImageViewF32`].
    #[inline]
    pub fn as_view(&self) -> ImageViewF32<'_> {
        ImageViewF32 {
            width: self.width,
            height: self.height,
            pixels: &self.pixels,
        }
    }

    /// Return the valid pixel rectangle of tile `(tx, ty)`, clamped to level bounds,
    /// or `None` if `(tx, ty)` is outside [`Self::grid_dims`].
    #[inline]
    pub fn tile_rect(&self, tx: u32, ty: u32) -> Option<RectU32> {
        if tx >= self.tile_cols || ty >= self.tile_rows {
            return None;
        }
        let x = tx * self.tile_edge;
        let y = ty * self.tile_edge;
        let width = (self.width - x).min(self.tile_edge);
        let height = (self.height - y).min(self.tile_edge);
        Some(RectU32 {
            x,
            y,
            width,
            height,
        })
    }

    /// Return the [`TileCoord`] containing level-local pixel `(x, y)`, if in bounds.
    #[inline]
    pub const fn tile_for_pixel(&self, x: u32, y: u32) -> Option<TileCoord> {
        if x >= self.width || y >= self.height {
            return None;
        }
        Some(TileCoord::new(
            self.level,
            x / self.tile_edge,
            y / self.tile_edge,
        ))
    }

    /// Return the [`TileRange`] intersecting level-local `roi` (clipped to level bounds).
    pub fn tiles_for_roi(&self, roi: RectU32) -> TileRange {
        let clipped = clip_rect(roi, self.width, self.height);
        if clipped.is_empty() {
            return TileRange::empty(self.level);
        }
        let x_last = clipped.x + clipped.width - 1;
        let y_last = clipped.y + clipped.height - 1;
        TileRange {
            level: self.level,
            tx_start: clipped.x / self.tile_edge,
            ty_start: clipped.y / self.tile_edge,
            tx_end: (x_last / self.tile_edge) + 1,
            ty_end: (y_last / self.tile_edge) + 1,
        }
    }

    /// Copy the clipped level-local `roi` into a caller-supplied slice of exact length
    /// `clipped.width * clipped.height`, returning the clipped rectangle.
    pub fn copy_roi_into(&self, roi: RectU32, dst: &mut [[f32; 4]]) -> ImgResult<RectU32> {
        let clipped = clip_rect(roi, self.width, self.height);
        let expected = u64::from(clipped.width) * u64::from(clipped.height);
        if dst.len() as u64 != expected {
            return Err(ImgError::malformed_bounds(
                "pyramid ROI destination slice length mismatch",
                None,
                expected,
                dst.len() as u64,
            ));
        }
        if clipped.is_empty() {
            return Ok(clipped);
        }
        let stride = self.width as usize;
        let cw = clipped.width as usize;
        let cx = clipped.x as usize;
        let cy = clipped.y as usize;
        for row in 0..clipped.height as usize {
            let src_off = (cy + row) * stride + cx;
            let dst_off = row * cw;
            dst[dst_off..dst_off + cw].copy_from_slice(&self.pixels[src_off..src_off + cw]);
        }
        Ok(clipped)
    }

    /// Allocate and copy the clipped level-local `roi` under `budget`.
    pub fn read_roi(
        &self,
        roi: RectU32,
        budget: &ResourceBudget,
    ) -> ImgResult<(RectU32, Vec<[f32; 4]>)> {
        budget.validate()?;
        let clipped = clip_rect(roi, self.width, self.height);
        if clipped.is_empty() {
            return Ok((RectU32::EMPTY, Vec::new()));
        }
        let px = budget.check_dimensions(clipped.width, clipped.height)?;
        let bytes = checked_rgba_bytes(px)?;
        budget.check_alloc_bytes(bytes)?;
        let mut out = try_alloc_rgba(px, budget)?;
        let _ = self.copy_roi_into(clipped, &mut out)?;
        Ok((clipped, out))
    }

    /// Allocate and copy tile `(tx, ty)` under `budget`, returning its valid pixel rect.
    pub fn read_tile(
        &self,
        tx: u32,
        ty: u32,
        budget: &ResourceBudget,
    ) -> ImgResult<(RectU32, Vec<[f32; 4]>)> {
        let Some(rect) = self.tile_rect(tx, ty) else {
            return Err(ImgError::malformed(
                format!(
                    "tile ({tx}, {ty}) out of bounds for pyramid level {} grid ({}, {})",
                    self.level, self.tile_cols, self.tile_rows
                ),
                None,
            ));
        };
        self.read_roi(rect, budget)
    }
}

/// Pure-image multi-resolution RGBA `f32` mipmap pyramid with tile/ROI indexing.
#[derive(Debug, Clone, PartialEq)]
pub struct TilePyramid {
    config: PyramidConfig,
    levels: Vec<PyramidLevel>,
    total_bytes: u64,
    total_tiles: u64,
}

impl TilePyramid {
    /// Compute the planned `(width, height)` mip dimensions without allocating pixel memory.
    pub fn plan_level_dims(
        width: u32,
        height: u32,
        max_levels: Option<usize>,
    ) -> ImgResult<Vec<(u32, u32)>> {
        if width == 0 || height == 0 {
            return Err(ImgError::malformed(
                "TilePyramid base dimensions must be strictly positive",
                None,
            ));
        }
        let cap = match max_levels {
            Some(0) => {
                return Err(ImgError::malformed(
                    "PyramidConfig.max_levels must be >= 1 when specified",
                    None,
                ));
            }
            Some(n) => n.min(MAX_PYRAMID_LEVELS),
            None => MAX_PYRAMID_LEVELS,
        };
        let mut dims = Vec::with_capacity(cap.min(MAX_PYRAMID_LEVELS));
        let (mut w, mut h) = (width, height);
        loop {
            dims.push((w, h));
            if dims.len() >= cap || (w == 1 && h == 1) {
                break;
            }
            (w, h) = next_mip_dims(w, h);
        }
        Ok(dims)
    }

    /// Estimate `(resident_bytes, peak_live_bytes)` for building a pyramid, validating
    /// dimensions, cumulative tile count, `max_live_bytes`, and `max_total_bytes` against
    /// `budget` before any pixel allocation occurs.
    pub fn estimate_bytes(
        width: u32,
        height: u32,
        config: &PyramidConfig,
        budget: &ResourceBudget,
    ) -> ImgResult<(u64, u64)> {
        let plan = plan_and_check_budget(width, height, config, budget)?;
        Ok((plan.resident_bytes, plan.peak_live_bytes))
    }

    /// Build a [`TilePyramid`] from a base RGBA `f32` [`ImageViewF32`] under `budget`.
    ///
    /// Level 0 copies `base` (sanitizing non-finite samples only during downsampling so
    /// level 0 preserves exact finite input bits; non-finite samples in `base` become `0.0`
    /// in synthesized coarser levels).
    pub fn build(
        base: &ImageViewF32<'_>,
        config: PyramidConfig,
        budget: &ResourceBudget,
    ) -> ImgResult<Self> {
        let plan = plan_and_check_budget(base.width, base.height, &config, budget)?;
        let base_px = checked_level_pixels(base.width, base.height)?;
        if base.pixels.len() as u64 != base_px {
            return Err(ImgError::malformed_bounds(
                "TilePyramid base RGBA f32 slice length mismatch",
                None,
                base_px,
                base.pixels.len() as u64,
            ));
        }

        let tracker = BudgetTracker::new(budget.clone());
        let mut levels = Vec::with_capacity(plan.dims.len());

        let l0_bytes = checked_rgba_bytes(base_px)?;
        tracker.try_alloc(l0_bytes)?;
        let mut l0_pixels = try_alloc_rgba(base_px, budget)?;
        l0_pixels.copy_from_slice(base.pixels);
        levels.push(make_level(
            0,
            base.width,
            base.height,
            config.tile_edge,
            l0_pixels,
        ));

        for (idx, &(dw, dh)) in plan.dims.iter().enumerate().skip(1) {
            let prev = &levels[idx - 1];
            let dst_px = checked_level_pixels(dw, dh)?;
            let dst_bytes = checked_rgba_bytes(dst_px)?;
            tracker.try_alloc(dst_bytes)?;
            let mut dst = try_alloc_rgba(dst_px, budget)?;
            match config.filter {
                MipDownsampleFilter::Box2x2 => {
                    downsample_box2x2_unchecked(
                        prev.width as usize,
                        prev.height as usize,
                        &prev.pixels,
                        dw as usize,
                        dh as usize,
                        &mut dst,
                    );
                }
                MipDownsampleFilter::Lanczos => {
                    downsample_lanczos(prev, dw, dh, config.border, &tracker, budget, &mut dst)?;
                }
            }
            levels.push(make_level(idx as u32, dw, dh, config.tile_edge, dst));
        }

        Ok(Self {
            config,
            levels,
            total_bytes: plan.resident_bytes,
            total_tiles: plan.total_tiles,
        })
    }

    /// Convenience constructor building a full pyramid with [`DEFAULT_PYRAMID_TILE_EDGE`].
    pub fn from_rgba_f32(
        width: u32,
        height: u32,
        pixels: &[[f32; 4]],
        filter: MipDownsampleFilter,
        budget: &ResourceBudget,
    ) -> ImgResult<Self> {
        let view = ImageViewF32::new(width, height, pixels)?;
        Self::build(
            &view,
            PyramidConfig {
                filter,
                ..PyramidConfig::default()
            },
            budget,
        )
    }

    /// Assemble a [`TilePyramid`] from precomputed mip levels (for example GPU-generated
    /// `mipmap_2x2` outputs), verifying every level follows [`next_mip_dims`] and fits
    /// within `budget`.
    pub fn from_levels(
        raw_levels: Vec<(u32, u32, Vec<[f32; 4]>)>,
        tile_edge: u32,
        budget: &ResourceBudget,
    ) -> ImgResult<Self> {
        budget.validate()?;
        validate_tile_edge(tile_edge)?;
        if raw_levels.is_empty() || raw_levels.len() > MAX_PYRAMID_LEVELS {
            return Err(ImgError::malformed(
                format!(
                    "TilePyramid::from_levels expects 1..={MAX_PYRAMID_LEVELS} levels, got {}",
                    raw_levels.len()
                ),
                None,
            ));
        }
        let mut total_bytes = 0u64;
        let mut total_tiles = 0u64;
        let mut prev_dims: Option<(u32, u32)> = None;
        for (idx, (w, h, px)) in raw_levels.iter().enumerate() {
            let expected_px = budget.check_dimensions(*w, *h)?;
            if let Some((pw, ph)) = prev_dims {
                let expected_dims = next_mip_dims(pw, ph);
                if (pw == 1 && ph == 1) || (*w, *h) != expected_dims {
                    return Err(ImgError::malformed(
                        format!(
                            "pyramid level {idx} dims ({w}, {h}) do not follow previous level ({pw}, {ph})"
                        ),
                        None,
                    ));
                }
            }
            if px.len() as u64 != expected_px {
                return Err(ImgError::malformed_bounds(
                    format!("pyramid level {idx} RGBA f32 slice length mismatch"),
                    None,
                    expected_px,
                    px.len() as u64,
                ));
            }
            let bytes = checked_rgba_bytes(expected_px)?;
            total_bytes = total_bytes
                .checked_add(bytes)
                .ok_or_else(|| ImgError::overflow("pyramid_total_bytes", None, None))?;
            budget.check_alloc_bytes(total_bytes)?;
            let tiles = level_tile_count(*w, *h, tile_edge);
            total_tiles = total_tiles
                .checked_add(tiles)
                .ok_or_else(|| ImgError::overflow("pyramid_total_tiles", None, None))?;
            budget.check_tile_count(total_tiles)?;
            prev_dims = Some((*w, *h));
        }
        let count = raw_levels.len();
        let levels = raw_levels
            .into_iter()
            .enumerate()
            .map(|(idx, (w, h, px))| make_level(idx as u32, w, h, tile_edge, px))
            .collect();
        Ok(Self {
            config: PyramidConfig {
                tile_edge,
                filter: MipDownsampleFilter::Box2x2,
                border: BorderMode::Clamp,
                max_levels: Some(count),
            },
            levels,
            total_bytes,
            total_tiles,
        })
    }

    #[inline]
    pub const fn config(&self) -> PyramidConfig {
        self.config
    }

    #[inline]
    pub fn level_count(&self) -> usize {
        self.levels.len()
    }

    #[inline]
    pub fn base_dims(&self) -> (u32, u32) {
        self.levels[0].dims()
    }

    #[inline]
    pub const fn tile_edge(&self) -> u32 {
        self.config.tile_edge
    }

    #[inline]
    pub const fn filter(&self) -> MipDownsampleFilter {
        self.config.filter
    }

    #[inline]
    pub const fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    #[inline]
    pub const fn total_tiles(&self) -> u64 {
        self.total_tiles
    }

    #[inline]
    pub fn levels(&self) -> &[PyramidLevel] {
        &self.levels
    }

    #[inline]
    pub fn level(&self, index: usize) -> Option<&PyramidLevel> {
        self.levels.get(index)
    }

    #[inline]
    pub fn base(&self) -> &PyramidLevel {
        &self.levels[0]
    }

    /// Select the coarsest mip level whose dimensions are at least `scale` times level 0
    /// (never returning a level coarser than needed to avoid upscaling).
    ///
    /// Rejects non-finite or non-positive `scale`.
    pub fn select_level_for_scale(&self, scale: f32) -> ImgResult<usize> {
        if !scale.is_finite() || scale <= 0.0 {
            return Err(ImgError::malformed(
                format!("pyramid scale must be finite and > 0, got {scale}"),
                None,
            ));
        }
        if scale >= 1.0 {
            return Ok(0);
        }
        let (bw, bh) = self.base_dims();
        let req_w = (f64::from(bw) * f64::from(scale)).ceil().max(1.0);
        let req_h = (f64::from(bh) * f64::from(scale)).ceil().max(1.0);
        let mut chosen = 0usize;
        for (idx, lvl) in self.levels.iter().enumerate().skip(1) {
            if f64::from(lvl.width) >= req_w && f64::from(lvl.height) >= req_h {
                chosen = idx;
            } else {
                break;
            }
        }
        Ok(chosen)
    }

    /// Select the coarsest mip level with `width >= target_width && height >= target_height`
    /// (returning `0` when the base image is already smaller than the target).
    pub fn select_level_for_target(
        &self,
        target_width: u32,
        target_height: u32,
    ) -> ImgResult<usize> {
        if target_width == 0 || target_height == 0 {
            return Err(ImgError::malformed(
                "pyramid target dimensions must be strictly positive",
                None,
            ));
        }
        let mut chosen = 0usize;
        for (idx, lvl) in self.levels.iter().enumerate().skip(1) {
            if lvl.width >= target_width && lvl.height >= target_height {
                chosen = idx;
            } else {
                break;
            }
        }
        Ok(chosen)
    }

    /// Project a level-0 `base_roi` into `level`'s pixel coordinates using proportional
    /// `[0, bw) -> [0, lw)` and `[0, bh) -> [0, lh)` mapping (`floor` on start, `ceil` on
    /// end, overflow-free `u64` math).
    ///
    /// Note that for `>= 2` chained odd-dimension [`MipDownsampleFilter::Box2x2`] levels,
    /// proportional mapping can differ by 1 pixel from the exact right-biased `[2d, 2d + 2)`
    /// (with 3-pixel trailing bucket) reduction footprint: for example, `15 -> 7 -> 3` maps
    /// `base_roi = [4, 5)` to `[0, 1)` while level-2 `dx = 1` reads level-0 `[4, 8)`.
    pub fn project_roi(&self, base_roi: RectU32, level: usize) -> ImgResult<RectU32> {
        let lvl = self.require_level(level)?;
        let (bw, bh) = self.base_dims();
        let clipped = clip_rect(base_roi, bw, bh);
        if clipped.is_empty() {
            return Ok(RectU32::EMPTY);
        }
        if level == 0 {
            return Ok(clipped);
        }
        let bw64 = u64::from(bw);
        let bh64 = u64::from(bh);
        let lw64 = u64::from(lvl.width);
        let lh64 = u64::from(lvl.height);
        let x0 = (u64::from(clipped.x) * lw64) / bw64;
        let y0 = (u64::from(clipped.y) * lh64) / bh64;
        let x_end = u64::from(clipped.x) + u64::from(clipped.width);
        let y_end = u64::from(clipped.y) + u64::from(clipped.height);
        let x1 = (x_end * lw64).div_ceil(bw64).min(lw64);
        let y1 = (y_end * lh64).div_ceil(bh64).min(lh64);
        if x1 <= x0 || y1 <= y0 {
            return Ok(RectU32::EMPTY);
        }
        Ok(RectU32 {
            x: x0 as u32,
            y: y0 as u32,
            width: (x1 - x0) as u32,
            height: (y1 - y0) as u32,
        })
    }

    /// Return the [`TileRange`] in `level` covering a level-0 `base_roi`.
    pub fn tiles_for_base_roi(&self, base_roi: RectU32, level: usize) -> ImgResult<TileRange> {
        let proj = self.project_roi(base_roi, level)?;
        Ok(self.levels[level].tiles_for_roi(proj))
    }

    /// Choose the coarsest mip level whose projected `base_roi` is at least
    /// `viewport_width x viewport_height`, returning `(level, projected_roi, tile_range)`.
    pub fn tiles_for_viewport(
        &self,
        base_roi: RectU32,
        viewport_width: u32,
        viewport_height: u32,
    ) -> ImgResult<(usize, RectU32, TileRange)> {
        if viewport_width == 0 || viewport_height == 0 {
            return Err(ImgError::malformed(
                "pyramid viewport dimensions must be strictly positive",
                None,
            ));
        }
        let (bw, bh) = self.base_dims();
        let clipped = clip_rect(base_roi, bw, bh);
        if clipped.is_empty() {
            return Ok((0, RectU32::EMPTY, TileRange::empty(0)));
        }
        let mut chosen = 0usize;
        let mut chosen_roi = clipped;
        for idx in 1..self.levels.len() {
            let proj = self.project_roi(clipped, idx)?;
            if proj.width >= viewport_width && proj.height >= viewport_height {
                chosen = idx;
                chosen_roi = proj;
            } else {
                break;
            }
        }
        let range = self.levels[chosen].tiles_for_roi(chosen_roi);
        Ok((chosen, chosen_roi, range))
    }

    /// Return the valid pixel rectangle for `coord`, or `None` if out of bounds.
    #[inline]
    pub fn tile_rect(&self, coord: TileCoord) -> Option<RectU32> {
        self.levels
            .get(coord.level as usize)
            .and_then(|lvl| lvl.tile_rect(coord.tx, coord.ty))
    }

    /// Allocate and copy the tile addressed by `coord` under `budget`.
    pub fn read_tile(
        &self,
        coord: TileCoord,
        budget: &ResourceBudget,
    ) -> ImgResult<(RectU32, Vec<[f32; 4]>)> {
        self.require_level(coord.level as usize)?
            .read_tile(coord.tx, coord.ty, budget)
    }

    /// Allocate and copy a level-local `roi` from `level` under `budget`.
    pub fn read_roi(
        &self,
        level: usize,
        roi: RectU32,
        budget: &ResourceBudget,
    ) -> ImgResult<(RectU32, Vec<[f32; 4]>)> {
        self.require_level(level)?.read_roi(roi, budget)
    }

    fn require_level(&self, level: usize) -> ImgResult<&PyramidLevel> {
        self.levels.get(level).ok_or_else(|| {
            ImgError::malformed_bounds(
                "pyramid level index out of range",
                None,
                self.levels.len() as u64,
                level as u64,
            )
        })
    }
}

struct PyramidPlan {
    dims: Vec<(u32, u32)>,
    resident_bytes: u64,
    peak_live_bytes: u64,
    total_tiles: u64,
}

fn plan_and_check_budget(
    width: u32,
    height: u32,
    config: &PyramidConfig,
    budget: &ResourceBudget,
) -> ImgResult<PyramidPlan> {
    budget.validate()?;
    config.validate()?;
    let _ = budget.check_dimensions(width, height)?;
    let dims = TilePyramid::plan_level_dims(width, height, config.max_levels)?;

    let tracker = BudgetTracker::new(budget.clone());
    let mut total_tiles = 0u64;
    for (idx, &(w, h)) in dims.iter().enumerate() {
        let px = budget.check_dimensions(w, h)?;
        let bytes = checked_rgba_bytes(px)?;
        tracker.try_alloc(bytes)?;
        let tiles = level_tile_count(w, h, config.tile_edge);
        total_tiles = total_tiles
            .checked_add(tiles)
            .ok_or_else(|| ImgError::overflow("pyramid_total_tiles", None, None))?;
        budget.check_tile_count(total_tiles)?;

        if idx > 0 && config.filter == MipDownsampleFilter::Lanczos {
            let (sw, sh) = dims[idx - 1];
            let scratch = lanczos_scratch_bytes(sw, sh, w, h)?;
            tracker.try_alloc(scratch)?;
            tracker.free(scratch);
        }
    }

    Ok(PyramidPlan {
        dims,
        resident_bytes: tracker.live_bytes(),
        peak_live_bytes: tracker.peak_live_bytes(),
        total_tiles,
    })
}

fn lanczos_scratch_bytes(sw: u32, sh: u32, dw: u32, dh: u32) -> ImgResult<u64> {
    let tx = ResampleTable::byte_size_estimate(sw, dw, ResampleFilter::Lanczos3)?;
    let ty = ResampleTable::byte_size_estimate(sh, dh, ResampleFilter::Lanczos3)?;
    let mid_px = checked_level_pixels(dw, sh)?;
    let mid_bytes = checked_rgba_bytes(mid_px)?;
    let row_bytes = checked_rgba_bytes(u64::from(sw))?;
    tx.checked_add(ty)
        .and_then(|v| v.checked_add(mid_bytes))
        .and_then(|v| v.checked_add(row_bytes))
        .ok_or_else(|| ImgError::overflow("pyramid_lanczos_scratch_bytes", None, None))
}

fn downsample_lanczos(
    prev: &PyramidLevel,
    dw: u32,
    dh: u32,
    border: BorderMode,
    tracker: &BudgetTracker,
    budget: &ResourceBudget,
    dst: &mut [[f32; 4]],
) -> ImgResult<()> {
    let scratch_bytes = lanczos_scratch_bytes(prev.width, prev.height, dw, dh)?;
    tracker.try_alloc(scratch_bytes)?;

    let res = (|| {
        let table_x = ResampleTable::build(prev.width, dw, ResampleFilter::Lanczos3, border)?;
        let table_y = ResampleTable::build(prev.height, dh, ResampleFilter::Lanczos3, border)?;
        let sw = prev.width as usize;
        let sh = prev.height as usize;
        let dw_us = dw as usize;
        let dh_us = dh as usize;
        let mid_px = checked_level_pixels(dw, prev.height)?;
        let mut mid = try_alloc_rgba(mid_px, budget)?;
        let mut clean_row = try_alloc_rgba(u64::from(prev.width), budget)?;

        for y in 0..sh {
            let src_row = &prev.pixels[y * sw..(y + 1) * sw];
            let has_non_finite = src_row.iter().any(|p| p.iter().any(|v| !v.is_finite()));
            let in_row = if has_non_finite {
                for (d, &s) in clean_row.iter_mut().zip(src_row) {
                    *d = sanitize_rgba(s);
                }
                clean_row.as_slice()
            } else {
                src_row
            };
            let mid_row = &mut mid[y * dw_us..(y + 1) * dw_us];
            resample_h_row_safe(in_row, mid_row, &table_x);
            for px in mid_row.iter_mut() {
                *px = sanitize_rgba(*px);
            }
        }
        drop(clean_row);

        let taps = table_y.taps_per_pixel;
        let empty: &[[f32; 4]] = &[];
        let mut row_ptrs = [empty; MAX_STACK_TAPS];
        let mut row_wts = [0.0f32; MAX_STACK_TAPS];
        for dy in 0..dh_us {
            let base = dy * taps;
            let mut active = 0usize;
            for k in 0..taps {
                let sy = table_y.indices[base + k];
                let wt = table_y.weights[base + k];
                if sy != ZERO_TAP_INDEX && wt != 0.0 {
                    let sy_us = sy as usize;
                    row_ptrs[active] = &mid[sy_us * dw_us..(sy_us + 1) * dw_us];
                    row_wts[active] = wt;
                    active += 1;
                }
            }
            let dst_row = &mut dst[dy * dw_us..(dy + 1) * dw_us];
            resample_v_row_safe(&row_ptrs[..active], dst_row, &row_wts[..active]);
            for px in dst_row.iter_mut() {
                *px = sanitize_rgba(*px);
            }
        }
        Ok(())
    })();

    tracker.free(scratch_bytes);
    res
}

fn downsample_box2x2_unchecked(
    sw: usize,
    sh: usize,
    src: &[[f32; 4]],
    dw: usize,
    dh: usize,
    dst: &mut [[f32; 4]],
) {
    for dy in 0..dh {
        let y0 = dy * 2;
        let y1 = if dy + 1 == dh { sh } else { y0 + 2 };
        let dst_row = &mut dst[dy * dw..(dy + 1) * dw];
        for (dx, out) in dst_row.iter_mut().enumerate() {
            let x0 = dx * 2;
            let x1 = if dx + 1 == dw { sw } else { x0 + 2 };
            let mut acc = [0.0f32; 4];
            for sy in y0..y1 {
                let row = &src[sy * sw..sy * sw + sw];
                for &px in &row[x0..x1] {
                    let s = sanitize_rgba(px);
                    acc[0] += s[0];
                    acc[1] += s[1];
                    acc[2] += s[2];
                    acc[3] += s[3];
                }
            }
            let inv = 1.0 / (((x1 - x0) * (y1 - y0)) as f32);
            *out = sanitize_rgba([acc[0] * inv, acc[1] * inv, acc[2] * inv, acc[3] * inv]);
        }
    }
}

#[inline]
fn sanitize_f32(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
}

#[inline]
fn sanitize_rgba(px: [f32; 4]) -> [f32; 4] {
    [
        sanitize_f32(px[0]),
        sanitize_f32(px[1]),
        sanitize_f32(px[2]),
        sanitize_f32(px[3]),
    ]
}

fn validate_tile_edge(tile_edge: u32) -> ImgResult<()> {
    if tile_edge == 0 || tile_edge > MAX_PYRAMID_TILE_EDGE {
        return Err(ImgError::malformed(
            format!("pyramid tile_edge must be in 1..={MAX_PYRAMID_TILE_EDGE}, got {tile_edge}"),
            None,
        ));
    }
    Ok(())
}

#[inline]
fn checked_level_pixels(width: u32, height: u32) -> ImgResult<u64> {
    if width == 0 || height == 0 {
        return Err(ImgError::malformed(
            "pyramid level dimensions must be strictly positive",
            None,
        ));
    }
    u64::from(width)
        .checked_mul(u64::from(height))
        .ok_or_else(|| {
            ImgError::overflow(
                "pyramid_level_pixels",
                Some(u64::from(width)),
                Some(u64::from(height)),
            )
        })
}

#[inline]
fn checked_rgba_bytes(pixels: u64) -> ImgResult<u64> {
    pixels.checked_mul(RGBA_F32_BYTES).ok_or_else(|| {
        ImgError::overflow("pyramid_rgba_f32_bytes", Some(pixels), Some(RGBA_F32_BYTES))
    })
}

#[inline]
fn level_tile_count(width: u32, height: u32, tile_edge: u32) -> u64 {
    u64::from(width.div_ceil(tile_edge)) * u64::from(height.div_ceil(tile_edge))
}

fn make_level(
    level: u32,
    width: u32,
    height: u32,
    tile_edge: u32,
    pixels: Vec<[f32; 4]>,
) -> PyramidLevel {
    PyramidLevel {
        level,
        width,
        height,
        tile_edge,
        tile_cols: width.div_ceil(tile_edge),
        tile_rows: height.div_ceil(tile_edge),
        pixels,
    }
}

fn try_alloc_rgba(pixels: u64, budget: &ResourceBudget) -> ImgResult<Vec<[f32; 4]>> {
    let bytes = checked_rgba_bytes(pixels)?;
    let len = usize::try_from(pixels)
        .map_err(|_| ImgError::overflow("pyramid_rgba_usize", Some(pixels), None))?;
    let mut buf = Vec::new();
    buf.try_reserve_exact(len).map_err(|_| {
        ImgError::budget_exceeded(BudgetKind::LiveBytes, budget.max_live_bytes, bytes)
    })?;
    buf.resize(len, [0.0; 4]);
    Ok(buf)
}

#[inline]
fn clip_rect(roi: RectU32, width: u32, height: u32) -> RectU32 {
    if roi.is_empty() || roi.x >= width || roi.y >= height {
        return RectU32::EMPTY;
    }
    let x1 = roi.right_saturating().min(width);
    let y1 = roi.bottom_saturating().min(height);
    if x1 <= roi.x || y1 <= roi.y {
        return RectU32::EMPTY;
    }
    RectU32 {
        x: roi.x,
        y: roi.y,
        width: x1 - roi.x,
        height: y1 - roi.y,
    }
}

#[cfg(test)]
mod tests {
    use libimg_ops::SpatialOp;

    use super::*;

    #[test]
    fn box2x2_even_odd_constant_and_non_finite() {
        let budget = ResourceBudget::default();
        // 5x3 odd frame -> 2x1 -> 1x1
        let src: Vec<[f32; 4]> = (0..15).map(|i| [i as f32, 0.5, 1.0, 0.25]).collect();
        let pyr =
            TilePyramid::from_rgba_f32(5, 3, &src, MipDownsampleFilter::Box2x2, &budget).unwrap();
        assert_eq!(pyr.level_count(), 3);
        assert_eq!(pyr.level(0).unwrap().dims(), (5, 3));
        assert_eq!(pyr.level(1).unwrap().dims(), (2, 1));
        assert_eq!(pyr.level(2).unwrap().dims(), (1, 1));

        // dx=0 averages cols [0,1] x rows [0,1,2] = (0+1+5+6+10+11)/6 = 5.5
        // dx=1 averages cols [2,3,4] x rows [0,1,2] = (2+3+4+7+8+9+12+13+14)/9 = 8.0
        let l1 = pyr.level(1).unwrap().pixels();
        assert!((l1[0][0] - 5.5).abs() < 1e-6);
        assert!((l1[1][0] - 8.0).abs() < 1e-6);
        assert_eq!(l1[0][1..], [0.5, 1.0, 0.25]);
        assert_eq!(l1[1][1..], [0.5, 1.0, 0.25]);
        assert!((pyr.level(2).unwrap().pixels()[0][0] - 6.75).abs() < 1e-6);

        // Non-finite samples sanitize to 0.0 in downsampled levels.
        let nf = [
            [f32::NAN, 1.0, 0.0, 1.0],
            [f32::INFINITY, 1.0, 0.0, 1.0],
            [f32::NEG_INFINITY, 1.0, 0.0, 1.0],
            [4.0, 1.0, 0.0, 1.0],
        ];
        let pyr_nf =
            TilePyramid::from_rgba_f32(2, 2, &nf, MipDownsampleFilter::Box2x2, &budget).unwrap();
        assert_eq!(pyr_nf.level(1).unwrap().pixels()[0], [1.0, 1.0, 0.0, 1.0]);

        // 1x1 terminates at a single level.
        let pyr_1 = TilePyramid::from_rgba_f32(
            1,
            1,
            &[[0.3, 0.6, 0.9, 1.0]],
            MipDownsampleFilter::Box2x2,
            &budget,
        )
        .unwrap();
        assert_eq!(pyr_1.level_count(), 1);
    }

    #[test]
    fn lanczos_matches_spatial_op_and_handles_non_finite() {
        let budget = ResourceBudget::default();
        let (w, h) = (37u32, 29u32);
        let src: Vec<[f32; 4]> = (0..w * h)
            .map(|i| {
                let x = (i % w) as f32;
                let y = (i / w) as f32;
                [
                    (x * 0.17).sin() * 0.5 + 0.5,
                    (y * 0.23).cos() * 0.5 + 0.5,
                    ((x + y) * 0.11).sin() * 0.5 + 0.5,
                    1.0,
                ]
            })
            .collect();
        for border in [BorderMode::Clamp, BorderMode::Zero, BorderMode::Reflect] {
            let pyr = TilePyramid::build(
                &ImageViewF32::new(w, h, &src).unwrap(),
                PyramidConfig {
                    tile_edge: 16,
                    filter: MipDownsampleFilter::Lanczos,
                    border,
                    max_levels: Some(3),
                },
                &budget,
            )
            .unwrap();
            assert_eq!(pyr.level_count(), 3);
            let (dw, dh, expected) = SpatialOp::Lanczos3Resize {
                dst_width: 18,
                dst_height: 14,
                border,
            }
            .apply_rgba_f32(w, h, &src)
            .unwrap();
            let l1 = pyr.level(1).unwrap();
            assert_eq!(l1.dims(), (dw, dh));
            for (a, b) in l1.pixels().iter().zip(&expected) {
                for c in 0..4 {
                    assert!(
                        (a[c] - b[c]).abs() <= 1e-6,
                        "border={border:?}: {a:?} vs {b:?}"
                    );
                }
            }
        }

        let mut nf = vec![[0.5, 0.5, 0.5, 1.0]; 16];
        nf[5][0] = f32::NAN;
        let pyr_nf =
            TilePyramid::from_rgba_f32(4, 4, &nf, MipDownsampleFilter::Lanczos, &budget).unwrap();
        assert!(
            pyr_nf
                .level(1)
                .unwrap()
                .pixels()
                .iter()
                .flatten()
                .all(|v| v.is_finite())
        );
    }

    #[test]
    fn tile_coords_roi_projection_and_viewport_queries() {
        let budget = ResourceBudget::default();
        let (w, h) = (130u32, 98u32);
        let src: Vec<[f32; 4]> = (0..w * h)
            .map(|i| [(i % w) as f32, (i / w) as f32, 0.0, 1.0])
            .collect();
        let pyr = TilePyramid::build(
            &ImageViewF32::new(w, h, &src).unwrap(),
            PyramidConfig {
                tile_edge: 32,
                ..PyramidConfig::default()
            },
            &budget,
        )
        .unwrap();

        assert_eq!(pyr.base().grid_dims(), (5, 4));
        assert_eq!(
            pyr.tile_rect(TileCoord::new(0, 4, 3)),
            Some(RectU32::new(128, 96, 2, 2).unwrap())
        );
        assert_eq!(pyr.tile_rect(TileCoord::new(0, 5, 0)), None);
        assert_eq!(
            pyr.base().tile_for_pixel(64, 31),
            Some(TileCoord::new(0, 2, 0))
        );
        assert_eq!(
            TileCoord::new(0, 3, 5).parent(),
            Some(TileCoord::new(1, 1, 2))
        );
        assert_eq!(TileCoord::new(0, 0, 0).children(), None);
        assert_eq!(
            TileCoord::new(2, 1, 2).children().unwrap()[3],
            TileCoord::new(1, 3, 5)
        );

        let (rect, tile_px) = pyr.read_tile(TileCoord::new(0, 4, 3), &budget).unwrap();
        assert_eq!(rect, RectU32::new(128, 96, 2, 2).unwrap());
        assert_eq!(tile_px[0], [128.0, 96.0, 0.0, 1.0]);
        assert_eq!(tile_px[3], [129.0, 97.0, 0.0, 1.0]);

        // ROI overlapping tile boundary (31..65, 0..32) -> cols 0..3, rows 0..1.
        let range = pyr
            .base()
            .tiles_for_roi(RectU32::new(31, 0, 34, 32).unwrap());
        assert_eq!(range.tile_count(), 3);
        let coords = range.collect_checked(&budget).unwrap();
        assert_eq!(
            coords,
            vec![
                TileCoord::new(0, 0, 0),
                TileCoord::new(0, 1, 0),
                TileCoord::new(0, 2, 0),
            ]
        );
        assert!(pyr.base().tiles_for_roi(RectU32::EMPTY).is_empty());
        assert!(
            pyr.base()
                .tiles_for_roi(RectU32::new(500, 0, 10, 10).unwrap())
                .is_empty()
        );

        // Scale, target, and viewport selection.
        assert_eq!(pyr.select_level_for_scale(1.5).unwrap(), 0);
        assert_eq!(pyr.select_level_for_scale(0.5).unwrap(), 1);
        assert_eq!(pyr.select_level_for_scale(0.1).unwrap(), 3);
        assert!(pyr.select_level_for_scale(f32::NAN).is_err());
        assert!(pyr.select_level_for_scale(f32::INFINITY).is_err());
        assert!(pyr.select_level_for_scale(0.0).is_err());
        assert!(pyr.select_level_for_scale(-0.5).is_err());
        assert!(pyr.select_level_for_target(0, 10).is_err());
        assert_eq!(pyr.select_level_for_target(32, 24).unwrap(), 2);

        let (vl, vroi, vrange) = pyr
            .tiles_for_viewport(RectU32::new(0, 0, 130, 98).unwrap(), 32, 24)
            .unwrap();
        assert_eq!(vl, 2);
        assert_eq!(vroi, RectU32::new(0, 0, 32, 24).unwrap());
        assert_eq!(vrange.tile_count(), 1);
        assert!(pyr.tiles_for_viewport(vroi, 0, 16).is_err());

        // from_levels roundtrip & mismatch rejection.
        let raw: Vec<_> = pyr
            .levels()
            .iter()
            .map(|l| (l.width(), l.height(), l.pixels().to_vec()))
            .collect();
        let rebuilt = TilePyramid::from_levels(raw, 32, &budget).unwrap();
        assert_eq!(rebuilt.total_bytes(), pyr.total_bytes());
        assert_eq!(rebuilt.total_tiles(), pyr.total_tiles());
        assert!(
            TilePyramid::from_levels(
                vec![(4, 4, vec![[0.0; 4]; 16]), (3, 2, vec![[0.0; 4]; 6])],
                16,
                &budget,
            )
            .is_err()
        );
    }

    #[test]
    fn budget_and_config_guards_reject_before_allocation() {
        let budget = ResourceBudget::default();
        assert!(
            PyramidConfig {
                tile_edge: 0,
                ..PyramidConfig::default()
            }
            .validate()
            .is_err()
        );
        assert!(
            PyramidConfig {
                tile_edge: MAX_PYRAMID_TILE_EDGE + 1,
                ..PyramidConfig::default()
            }
            .validate()
            .is_err()
        );
        assert!(
            PyramidConfig {
                max_levels: Some(0),
                ..PyramidConfig::default()
            }
            .validate()
            .is_err()
        );

        let cfg = PyramidConfig {
            tile_edge: 8,
            filter: MipDownsampleFilter::Lanczos,
            ..PyramidConfig::default()
        };
        let (resident, peak) = TilePyramid::estimate_bytes(16, 16, &cfg, &budget).unwrap();
        assert!(peak > resident);
        let src = vec![[0.25; 4]; 256];
        let view = ImageViewF32::new(16, 16, &src).unwrap();
        assert!(matches!(
            TilePyramid::build(
                &view,
                cfg,
                &ResourceBudget {
                    max_live_bytes: peak - 1,
                    ..ResourceBudget::default()
                },
            ),
            Err(ImgError::BudgetExceeded {
                kind: BudgetKind::LiveBytes,
                ..
            })
        ));
        let ok = TilePyramid::build(
            &view,
            cfg,
            &ResourceBudget {
                max_live_bytes: peak,
                ..ResourceBudget::default()
            },
        )
        .unwrap();
        assert_eq!(ok.total_bytes(), resident);

        // Tile-count budget guard.
        assert!(matches!(
            TilePyramid::estimate_bytes(
                16,
                16,
                &cfg,
                &ResourceBudget {
                    max_tile_count: 4,
                    ..ResourceBudget::default()
                },
            ),
            Err(ImgError::BudgetExceeded {
                kind: BudgetKind::TileCount,
                ..
            })
        ));
        // Oversized dimensions rejected before allocation.
        assert!(TilePyramid::estimate_bytes(u32::MAX, u32::MAX, &cfg, &budget).is_err());
        assert!(TilePyramid::estimate_bytes(0, 16, &cfg, &budget).is_err());

        // Finite f32::MAX / -f32::MAX Lanczos overshoot (negative lobes can push sum > f32::MAX)
        // is sanitized to 0.0 just like Box2x2, leaving every generated mip level strictly finite.
        let mut extreme = vec![[f32::MAX; 4]; 16 * 16];
        for y in 0..16 {
            for x in 0..16 {
                if (x / 2 + y / 2) % 2 == 1 {
                    extreme[y * 16 + x] = [-f32::MAX; 4];
                }
            }
        }
        let extreme_view = ImageViewF32::new(16, 16, &extreme).unwrap();
        let extreme_pyr = TilePyramid::build(&extreme_view, cfg, &budget).unwrap();
        for lvl_idx in 1..extreme_pyr.level_count() {
            let lvl = extreme_pyr.level(lvl_idx).unwrap();
            assert!(
                lvl.pixels().iter().all(|p| p.iter().all(|v| v.is_finite())),
                "Lanczos level {lvl_idx} contained non-finite sample after f32::MAX input"
            );
        }
    }
}
