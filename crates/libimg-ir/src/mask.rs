use std::sync::Arc;

use libimg_core::{BudgetKind, CANONICAL_TILE_EDGE, ImgError, ImgResult, ResourceBudget};
use serde::{Deserialize, Serialize};

/// Canonical tile edge (`64` pixels) shared with `libimg-core` and `libimg-io`.
pub const MASK_TILE_EDGE: u32 = CANONICAL_TILE_EDGE;
/// Pixels per canonical `64x64` mask tile (`4096`).
pub const MASK_TILE_PIXELS: usize = (MASK_TILE_EDGE as usize) * (MASK_TILE_EDGE as usize);
/// Threshold (`1 GP`) above which an optional L0 `4096x4096` super-tile bitmask is maintained.
pub const SUPER_TILE_PIXEL_THRESHOLD: u64 = 1_000_000_000;
/// Super-tile edge in tiles (`64` tiles = `4096` pixels).
pub const SUPER_TILE_GRID_EDGE: u32 = 64;

const STATE_SHIFT: u32 = 30;
const INDEX_MASK: u32 = (1 << STATE_SHIFT) - 1;
/// Maximum number of entries in a single typed partial slab (`2^30 - 1`).
pub const MAX_SLAB_ENTRIES: usize = INDEX_MASK as usize;

/// Four-state tile classification encoded in bits `30..32` of [`TileTag`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum TileState {
    Empty = 0b00,
    Full = 0b01,
    PartialBinary = 0b10,
    PartialAlpha = 0b11,
}

/// Compact 32-bit per-tile tag: bits `30..32` encode [`TileState`], bits `0..30`
/// encode the index into either the binary slab or the alpha slab.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(transparent)]
pub struct TileTag(u32);

impl TileTag {
    pub const EMPTY: Self = Self(0);
    pub const FULL: Self = Self((TileState::Full as u32) << STATE_SHIFT);

    /// Construct a `PartialBinary` tag referencing `index` in `binary_slab`.
    pub fn partial_binary(index: usize) -> ImgResult<Self> {
        if index > MAX_SLAB_ENTRIES {
            return Err(ImgError::malformed_bounds(
                "binary slab index exceeds 30-bit TileTag capacity",
                None,
                MAX_SLAB_ENTRIES as u64,
                index as u64,
            ));
        }
        Ok(Self(
            ((TileState::PartialBinary as u32) << STATE_SHIFT) | (index as u32),
        ))
    }

    /// Construct a `PartialAlpha` tag referencing `index` in `alpha_slab`.
    pub fn partial_alpha(index: usize) -> ImgResult<Self> {
        if index > MAX_SLAB_ENTRIES {
            return Err(ImgError::malformed_bounds(
                "alpha slab index exceeds 30-bit TileTag capacity",
                None,
                MAX_SLAB_ENTRIES as u64,
                index as u64,
            ));
        }
        Ok(Self(
            ((TileState::PartialAlpha as u32) << STATE_SHIFT) | (index as u32),
        ))
    }

    /// Return the decoded [`TileState`].
    #[inline]
    pub const fn state(self) -> TileState {
        match (self.0 >> STATE_SHIFT) & 0b11 {
            0b00 => TileState::Empty,
            0b01 => TileState::Full,
            0b10 => TileState::PartialBinary,
            _ => TileState::PartialAlpha,
        }
    }

    /// Return the 30-bit slab index (`0` for `Empty` / `Full`).
    #[inline]
    pub const fn slab_index(self) -> usize {
        match self.state() {
            TileState::Empty | TileState::Full => 0,
            TileState::PartialBinary | TileState::PartialAlpha => (self.0 & INDEX_MASK) as usize,
        }
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        matches!(self.state(), TileState::Empty)
    }

    #[inline]
    pub const fn is_full(self) -> bool {
        matches!(self.state(), TileState::Full)
    }

    #[inline]
    pub const fn is_active(self) -> bool {
        !self.is_empty()
    }

    #[inline]
    pub const fn raw(self) -> u32 {
        self.0
    }
}

/// Axis-aligned integer bounding box in pixel coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash, Serialize, Deserialize)]
pub struct RectU32 {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl RectU32 {
    pub const EMPTY: Self = Self {
        x: 0,
        y: 0,
        width: 0,
        height: 0,
    };

    /// Construct a rectangle with overflow-checked exclusive bounds (`x + width`, `y + height`).
    pub fn new(x: u32, y: u32, width: u32, height: u32) -> ImgResult<Self> {
        if width == 0 || height == 0 {
            return Ok(Self::EMPTY);
        }
        let _ = x.checked_add(width).ok_or_else(|| {
            ImgError::overflow("rect_right", Some(u64::from(x)), Some(u64::from(width)))
        })?;
        let _ = y.checked_add(height).ok_or_else(|| {
            ImgError::overflow("rect_bottom", Some(u64::from(y)), Some(u64::from(height)))
        })?;
        Ok(Self {
            x,
            y,
            width,
            height,
        })
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.width == 0 || self.height == 0
    }

    #[inline]
    pub const fn right_saturating(self) -> u32 {
        self.x.saturating_add(self.width)
    }

    #[inline]
    pub const fn bottom_saturating(self) -> u32 {
        self.y.saturating_add(self.height)
    }

    /// Checked exclusive right coordinate `x + width`.
    #[inline]
    pub fn right(self) -> ImgResult<u32> {
        self.x.checked_add(self.width).ok_or_else(|| {
            ImgError::overflow(
                "rect_right",
                Some(u64::from(self.x)),
                Some(u64::from(self.width)),
            )
        })
    }

    /// Checked exclusive bottom coordinate `y + height`.
    #[inline]
    pub fn bottom(self) -> ImgResult<u32> {
        self.y.checked_add(self.height).ok_or_else(|| {
            ImgError::overflow(
                "rect_bottom",
                Some(u64::from(self.y)),
                Some(u64::from(self.height)),
            )
        })
    }

    /// Clamp this rectangle to `[0, max_w) x [0, max_h)`.
    #[must_use]
    pub fn clamp_to(self, max_w: u32, max_h: u32) -> Self {
        if self.is_empty() || self.x >= max_w || self.y >= max_h {
            return Self::EMPTY;
        }
        let x2 = self.right_saturating().min(max_w);
        let y2 = self.bottom_saturating().min(max_h);
        if x2 <= self.x || y2 <= self.y {
            Self::EMPTY
        } else {
            Self {
                x: self.x,
                y: self.y,
                width: x2 - self.x,
                height: y2 - self.y,
            }
        }
    }

    /// Intersection of two rectangles.
    #[must_use]
    pub fn intersect(self, other: Self) -> Self {
        if self.is_empty() || other.is_empty() {
            return Self::EMPTY;
        }
        let x1 = self.x.max(other.x);
        let y1 = self.y.max(other.y);
        let x2 = self.right_saturating().min(other.right_saturating());
        let y2 = self.bottom_saturating().min(other.bottom_saturating());
        if x2 <= x1 || y2 <= y1 {
            Self::EMPTY
        } else {
            Self {
                x: x1,
                y: y1,
                width: x2 - x1,
                height: y2 - y1,
            }
        }
    }

    /// Bounding union of two rectangles.
    #[must_use]
    pub fn union(self, other: Self) -> Self {
        if self.is_empty() {
            return other;
        }
        if other.is_empty() {
            return self;
        }
        let x1 = self.x.min(other.x);
        let y1 = self.y.min(other.y);
        let x2 = self.right_saturating().max(other.right_saturating());
        let y2 = self.bottom_saturating().max(other.bottom_saturating());
        Self {
            x: x1,
            y: y1,
            width: x2 - x1,
            height: y2 - y1,
        }
    }
}

/// 64-byte aligned `512 B` bitmask tile (`64` rows of `u64`, bit `x` = column `x`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C, align(64))]
pub struct BinaryTile {
    pub rows: [u64; 64],
}

impl Default for BinaryTile {
    fn default() -> Self {
        Self::EMPTY
    }
}

impl BinaryTile {
    pub const EMPTY: Self = Self { rows: [0u64; 64] };
    pub const FULL: Self = Self {
        rows: [u64::MAX; 64],
    };

    #[inline]
    pub const fn new_empty() -> Self {
        Self::EMPTY
    }

    #[inline]
    pub const fn new_full() -> Self {
        Self::FULL
    }

    #[inline]
    pub const fn get(&self, x: u32, y: u32) -> bool {
        if x >= 64 || y >= 64 {
            return false;
        }
        (self.rows[y as usize] >> x) & 1 != 0
    }

    #[inline]
    pub fn set(&mut self, x: u32, y: u32, active: bool) {
        if x >= 64 || y >= 64 {
            return;
        }
        let bit = 1u64 << x;
        if active {
            self.rows[y as usize] |= bit;
        } else {
            self.rows[y as usize] &= !bit;
        }
    }

    /// Count active bits within valid tile bounds `(valid_w, valid_h)`.
    #[inline]
    pub fn popcnt_bounded(&self, valid_w: u32, valid_h: u32) -> u32 {
        let row_mask = row_valid_mask(valid_w);
        let rows = valid_h.min(64) as usize;
        let mut total = 0u32;
        for &word in &self.rows[..rows] {
            total += (word & row_mask).count_ones();
        }
        total
    }

    /// Clear bits outside `(valid_w, valid_h)` so canonicalization is exact on edge tiles.
    #[inline]
    pub fn mask_to_bounds(&mut self, valid_w: u32, valid_h: u32) {
        let row_mask = row_valid_mask(valid_w);
        let rows = valid_h.min(64) as usize;
        for word in &mut self.rows[..rows] {
            *word &= row_mask;
        }
        for word in &mut self.rows[rows..] {
            *word = 0;
        }
    }

    /// Check whether all valid pixels `(0..valid_w, 0..valid_h)` are `0`.
    #[inline]
    pub fn is_empty_bounded(&self, valid_w: u32, valid_h: u32) -> bool {
        let row_mask = row_valid_mask(valid_w);
        let rows = valid_h.min(64) as usize;
        self.rows[..rows].iter().all(|&w| (w & row_mask) == 0)
    }

    /// Check whether all valid pixels `(0..valid_w, 0..valid_h)` are `1`.
    #[inline]
    pub fn is_full_bounded(&self, valid_w: u32, valid_h: u32) -> bool {
        let row_mask = row_valid_mask(valid_w);
        if row_mask == 0 || valid_h == 0 {
            return false;
        }
        let rows = valid_h.min(64) as usize;
        self.rows[..rows]
            .iter()
            .all(|&w| (w & row_mask) == row_mask)
    }

    /// Count `0 <-> 1` transitions across row `y` (used for coherent-run vs branchless dispatch).
    #[inline]
    pub const fn row_transitions(&self, y: usize) -> u32 {
        let w = self.rows[y];
        ((w ^ (w << 1)) & !1u64).count_ones()
    }
}

/// Bitmask for `valid_w` columns (`0..=64`).
#[inline]
pub const fn row_valid_mask(valid_w: u32) -> u64 {
    if valid_w == 0 {
        0
    } else if valid_w >= 64 {
        u64::MAX
    } else {
        (1u64 << valid_w) - 1
    }
}

/// Precision of `PartialAlpha` slab entries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AlphaPrecision {
    U8,
    U16,
}

impl AlphaPrecision {
    #[inline]
    pub const fn max_value(self) -> u16 {
        match self {
            Self::U8 => u8::MAX as u16,
            Self::U16 => u16::MAX,
        }
    }

    #[inline]
    pub const fn tile_bytes(self) -> usize {
        match self {
            Self::U8 => MASK_TILE_PIXELS,
            Self::U16 => MASK_TILE_PIXELS * 2,
        }
    }
}

/// Typed `PartialAlpha` slab storing either `4 KiB` `u8` tiles or `8 KiB` `u16` tiles.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AlphaSlab {
    U8(Arc<[[u8; MASK_TILE_PIXELS]]>),
    U16(Arc<[[u16; MASK_TILE_PIXELS]]>),
}

impl AlphaSlab {
    pub fn empty(precision: AlphaPrecision) -> Self {
        match precision {
            AlphaPrecision::U8 => Self::U8(Arc::from(Vec::new())),
            AlphaPrecision::U16 => Self::U16(Arc::from(Vec::new())),
        }
    }

    #[inline]
    pub const fn precision(&self) -> AlphaPrecision {
        match self {
            Self::U8(_) => AlphaPrecision::U8,
            Self::U16(_) => AlphaPrecision::U16,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::U8(s) => s.len(),
            Self::U16(s) => s.len(),
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn bytes(&self) -> usize {
        match self {
            Self::U8(s) => s.len() * MASK_TILE_PIXELS,
            Self::U16(s) => s.len() * MASK_TILE_PIXELS * 2,
        }
    }
}

/// Per-state tile counts across a [`Mask`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct TileCounts {
    pub empty: usize,
    pub full: usize,
    pub partial_binary: usize,
    pub partial_alpha: usize,
}

impl TileCounts {
    #[inline]
    pub const fn total(&self) -> usize {
        self.empty + self.full + self.partial_binary + self.partial_alpha
    }

    #[inline]
    pub const fn active(&self) -> usize {
        self.full + self.partial_binary + self.partial_alpha
    }
}

/// 4-state `64x64` sparse mask with separate `PartialBinary` (`512 B`) and
/// `PartialAlpha` (`4 KiB`/`8 KiB`) slabs, `active_bbox`, and optional >1 GP super-tiles.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mask {
    dims: (u32, u32),
    grid: (u32, u32),
    active_bbox: RectU32,
    tags: Arc<[TileTag]>,
    binary_slab: Arc<[BinaryTile]>,
    alpha_slab: AlphaSlab,
    super_tiles: Option<Arc<[u64]>>,
}

impl Mask {
    /// Validate image dimensions and tile count against `ResourceBudget`.
    pub fn validate_dims(dims: (u32, u32), budget: &ResourceBudget) -> ImgResult<(u32, u32)> {
        budget.validate()?;
        let (width, height) = dims;
        let pixels = budget.check_dimensions(width, height)?;
        let cols = width.div_ceil(MASK_TILE_EDGE);
        let rows = height.div_ceil(MASK_TILE_EDGE);
        let tile_count = u64::from(cols)
            .checked_mul(u64::from(rows))
            .ok_or_else(|| {
                ImgError::overflow(
                    "mask_tile_count",
                    Some(u64::from(cols)),
                    Some(u64::from(rows)),
                )
            })?;
        if tile_count > budget.max_tile_count {
            return Err(ImgError::budget_exceeded(
                BudgetKind::TileCount,
                budget.max_tile_count,
                tile_count,
            ));
        }
        let tags_bytes = tile_count
            .checked_mul(4)
            .ok_or_else(|| ImgError::overflow("mask_tags_bytes", Some(tile_count), Some(4)))?;
        if tags_bytes > budget.max_live_bytes {
            return Err(ImgError::budget_exceeded(
                BudgetKind::LiveBytes,
                budget.max_live_bytes,
                tags_bytes,
            ));
        }
        let _ = pixels;
        Ok((cols, rows))
    }

    /// Construct an all-empty mask with `0 B` slab allocation.
    pub fn new_empty(
        dims: (u32, u32),
        precision: AlphaPrecision,
        budget: &ResourceBudget,
    ) -> ImgResult<Self> {
        let (cols, rows) = Self::validate_dims(dims, budget)?;
        let total = (cols as usize) * (rows as usize);
        let tags = vec![TileTag::EMPTY; total];
        Self::finalize_canonical(
            dims,
            (cols, rows),
            tags,
            Vec::new(),
            AlphaSlabVec::empty(precision),
            budget,
        )
    }

    /// Construct an all-full mask with `0 B` slab allocation.
    pub fn new_full(
        dims: (u32, u32),
        precision: AlphaPrecision,
        budget: &ResourceBudget,
    ) -> ImgResult<Self> {
        let (cols, rows) = Self::validate_dims(dims, budget)?;
        let total = (cols as usize) * (rows as usize);
        let tags = vec![TileTag::FULL; total];
        Self::finalize_canonical(
            dims,
            (cols, rows),
            tags,
            Vec::new(),
            AlphaSlabVec::empty(precision),
            budget,
        )
    }

    /// Construct a mask from explicit tags and typed slabs, validating bounds,
    /// enforcing `ResourceBudget`, and running automatic tile canonicalization.
    pub fn from_parts(
        dims: (u32, u32),
        tags: Vec<TileTag>,
        binary_slab: Vec<BinaryTile>,
        alpha_slab: AlphaSlabVec,
        budget: &ResourceBudget,
    ) -> ImgResult<Self> {
        let (cols, rows) = Self::validate_dims(dims, budget)?;
        let expected_tiles = (cols as usize) * (rows as usize);
        if tags.len() != expected_tiles {
            return Err(ImgError::malformed_bounds(
                "mask tags length does not match tile grid",
                None,
                expected_tiles as u64,
                tags.len() as u64,
            ));
        }
        for (tile_idx, &tag) in tags.iter().enumerate() {
            match tag.state() {
                TileState::Empty | TileState::Full => {}
                TileState::PartialBinary => {
                    if tag.slab_index() >= binary_slab.len() {
                        return Err(ImgError::malformed_bounds(
                            format!("binary slab index out of bounds at tile {tile_idx}"),
                            None,
                            binary_slab.len() as u64,
                            tag.slab_index() as u64,
                        ));
                    }
                }
                TileState::PartialAlpha => {
                    if tag.slab_index() >= alpha_slab.len() {
                        return Err(ImgError::malformed_bounds(
                            format!("alpha slab index out of bounds at tile {tile_idx}"),
                            None,
                            alpha_slab.len() as u64,
                            tag.slab_index() as u64,
                        ));
                    }
                }
            }
        }
        Self::finalize_canonical(dims, (cols, rows), tags, binary_slab, alpha_slab, budget)
    }

    #[inline]
    pub const fn dims(&self) -> (u32, u32) {
        self.dims
    }

    #[inline]
    pub const fn width(&self) -> u32 {
        self.dims.0
    }

    #[inline]
    pub const fn height(&self) -> u32 {
        self.dims.1
    }

    #[inline]
    pub const fn grid_dims(&self) -> (u32, u32) {
        self.grid
    }

    #[inline]
    pub const fn active_bbox(&self) -> RectU32 {
        self.active_bbox
    }

    #[inline]
    pub const fn alpha_precision(&self) -> AlphaPrecision {
        self.alpha_slab.precision()
    }

    #[inline]
    pub fn tags(&self) -> &[TileTag] {
        &self.tags
    }

    #[inline]
    pub fn binary_slab(&self) -> &[BinaryTile] {
        &self.binary_slab
    }

    #[inline]
    pub fn alpha_slab(&self) -> &AlphaSlab {
        &self.alpha_slab
    }

    #[inline]
    pub fn super_tiles(&self) -> Option<&[u64]> {
        self.super_tiles.as_deref()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.active_bbox.is_empty()
    }

    #[inline]
    pub fn tile_tag(&self, tx: u32, ty: u32) -> TileTag {
        if tx >= self.grid.0 || ty >= self.grid.1 {
            return TileTag::EMPTY;
        }
        self.tags[(ty as usize) * (self.grid.0 as usize) + (tx as usize)]
    }

    #[inline]
    pub fn tile_valid_dims(&self, tx: u32, ty: u32) -> (u32, u32) {
        let x0 = tx.saturating_mul(MASK_TILE_EDGE);
        let y0 = ty.saturating_mul(MASK_TILE_EDGE);
        let w = self.dims.0.saturating_sub(x0).min(MASK_TILE_EDGE);
        let h = self.dims.1.saturating_sub(y0).min(MASK_TILE_EDGE);
        (w, h)
    }

    /// Bytes occupied by the per-tile tag array (`4 B/tile`).
    #[inline]
    pub fn tags_bytes(&self) -> usize {
        self.tags.len() * std::mem::size_of::<TileTag>()
    }

    /// Bytes occupied by the `PartialBinary` slab (`512 B/tile`).
    #[inline]
    pub fn binary_slab_bytes(&self) -> usize {
        self.binary_slab.len() * std::mem::size_of::<BinaryTile>()
    }

    /// Bytes occupied by the `PartialAlpha` slab (`4 KiB` or `8 KiB` per tile).
    #[inline]
    pub fn alpha_slab_bytes(&self) -> usize {
        self.alpha_slab.bytes()
    }

    /// Total heap memory footprint of tags + typed slabs (+ super-tile directory if >1 GP).
    #[inline]
    pub fn memory_bytes(&self) -> usize {
        let st_bytes = self
            .super_tiles
            .as_ref()
            .map_or(0, |s| s.len() * std::mem::size_of::<u64>());
        self.tags_bytes() + self.binary_slab_bytes() + self.alpha_slab_bytes() + st_bytes
    }

    /// Count tiles per state across the mask grid.
    pub fn tile_counts(&self) -> TileCounts {
        let mut counts = TileCounts::default();
        for &tag in self.tags.iter() {
            match tag.state() {
                TileState::Empty => counts.empty += 1,
                TileState::Full => counts.full += 1,
                TileState::PartialBinary => counts.partial_binary += 1,
                TileState::PartialAlpha => counts.partial_alpha += 1,
            }
        }
        counts
    }

    /// Query normalized pixel coverage in `0..=65535`.
    pub fn pixel_alpha_u16(&self, x: u32, y: u32) -> u16 {
        if x >= self.dims.0 || y >= self.dims.1 {
            return 0;
        }
        let tx = x / MASK_TILE_EDGE;
        let ty = y / MASK_TILE_EDGE;
        let lx = x % MASK_TILE_EDGE;
        let ly = y % MASK_TILE_EDGE;
        let tag = self.tile_tag(tx, ty);
        match tag.state() {
            TileState::Empty => 0,
            TileState::Full => u16::MAX,
            TileState::PartialBinary => {
                if self.binary_slab[tag.slab_index()].get(lx, ly) {
                    u16::MAX
                } else {
                    0
                }
            }
            TileState::PartialAlpha => {
                let idx = (ly as usize) * 64 + (lx as usize);
                match &self.alpha_slab {
                    AlphaSlab::U8(slab) => {
                        let v = u16::from(slab[tag.slab_index()][idx]);
                        (v << 8) | v
                    }
                    AlphaSlab::U16(slab) => slab[tag.slab_index()][idx],
                }
            }
        }
    }

    /// Query pixel coverage in `0..=255`.
    pub fn pixel_alpha_u8(&self, x: u32, y: u32) -> u8 {
        if x >= self.dims.0 || y >= self.dims.1 {
            return 0;
        }
        let tx = x / MASK_TILE_EDGE;
        let ty = y / MASK_TILE_EDGE;
        let lx = x % MASK_TILE_EDGE;
        let ly = y % MASK_TILE_EDGE;
        let tag = self.tile_tag(tx, ty);
        match tag.state() {
            TileState::Empty => 0,
            TileState::Full => u8::MAX,
            TileState::PartialBinary => {
                if self.binary_slab[tag.slab_index()].get(lx, ly) {
                    u8::MAX
                } else {
                    0
                }
            }
            TileState::PartialAlpha => {
                let idx = (ly as usize) * 64 + (lx as usize);
                match &self.alpha_slab {
                    AlphaSlab::U8(slab) => slab[tag.slab_index()][idx],
                    AlphaSlab::U16(slab) => (slab[tag.slab_index()][idx] >> 8) as u8,
                }
            }
        }
    }

    /// Query normalized pixel coverage in `[0.0, 1.0]`.
    #[inline]
    pub fn pixel_alpha_f32(&self, x: u32, y: u32) -> f32 {
        if x >= self.dims.0 || y >= self.dims.1 {
            return 0.0;
        }
        let tx = x / MASK_TILE_EDGE;
        let ty = y / MASK_TILE_EDGE;
        let lx = x % MASK_TILE_EDGE;
        let ly = y % MASK_TILE_EDGE;
        let tag = self.tile_tag(tx, ty);
        match tag.state() {
            TileState::Empty => 0.0,
            TileState::Full => 1.0,
            TileState::PartialBinary => {
                if self.binary_slab[tag.slab_index()].get(lx, ly) {
                    1.0
                } else {
                    0.0
                }
            }
            TileState::PartialAlpha => {
                let idx = (ly as usize) * 64 + (lx as usize);
                match &self.alpha_slab {
                    AlphaSlab::U8(slab) => f32::from(slab[tag.slab_index()][idx]) * (1.0 / 255.0),
                    AlphaSlab::U16(slab) => {
                        f32::from(slab[tag.slab_index()][idx]) * (1.0 / 65535.0)
                    }
                }
            }
        }
    }

    /// Iterate over active (non-`Empty`) `(tx, ty, TileTag)` entries within `active_bbox`.
    pub fn active_tiles(&self) -> Vec<(u32, u32, TileTag)> {
        if self.active_bbox.is_empty() {
            return Vec::new();
        }
        let tx0 = self.active_bbox.x / MASK_TILE_EDGE;
        let ty0 = self.active_bbox.y / MASK_TILE_EDGE;
        let tx1 = (self.active_bbox.right_saturating() - 1) / MASK_TILE_EDGE;
        let ty1 = (self.active_bbox.bottom_saturating() - 1) / MASK_TILE_EDGE;
        let mut out = Vec::new();
        for ty in ty0..=ty1 {
            let row_base = (ty as usize) * (self.grid.0 as usize);
            for tx in tx0..=tx1 {
                let tag = self.tags[row_base + (tx as usize)];
                if tag.is_active() {
                    out.push((tx, ty, tag));
                }
            }
        }
        out
    }

    /// Canonicalize all tiles (`PartialAlpha -> PartialBinary -> Empty/Full`), compact
    /// unreferenced slab slots, and recompute `active_bbox`.
    pub fn canonicalize(&self, budget: &ResourceBudget) -> ImgResult<Self> {
        let alpha_vec = match &self.alpha_slab {
            AlphaSlab::U8(s) => AlphaSlabVec::U8(s.to_vec()),
            AlphaSlab::U16(s) => AlphaSlabVec::U16(s.to_vec()),
        };
        Self::finalize_canonical(
            self.dims,
            self.grid,
            self.tags.to_vec(),
            self.binary_slab.to_vec(),
            alpha_vec,
            budget,
        )
    }

    /// Convert to a mutable [`MaskBuilder`] with default live-memory bounds.
    pub fn to_builder(&self) -> MaskBuilder {
        let live_bytes = self.memory_bytes() as u64;
        let max_live_bytes = ResourceBudget::default().max_live_bytes.max(live_bytes);
        let alpha_slab = match &self.alpha_slab {
            AlphaSlab::U8(s) => AlphaSlabVec::U8(s.to_vec()),
            AlphaSlab::U16(s) => AlphaSlabVec::U16(s.to_vec()),
        };
        MaskBuilder {
            dims: self.dims,
            grid: self.grid,
            tags: self.tags.to_vec(),
            binary_slab: self.binary_slab.to_vec(),
            alpha_slab,
            live_bytes,
            max_live_bytes,
        }
    }

    /// Convert to a mutable [`MaskBuilder`] bounded by `budget.max_live_bytes`.
    pub fn to_builder_with_budget(&self, budget: &ResourceBudget) -> ImgResult<MaskBuilder> {
        budget.validate()?;
        let live_bytes = self.memory_bytes() as u64;
        if live_bytes > budget.max_live_bytes {
            return Err(ImgError::budget_exceeded(
                BudgetKind::LiveBytes,
                budget.max_live_bytes,
                live_bytes,
            ));
        }
        let alpha_slab = match &self.alpha_slab {
            AlphaSlab::U8(s) => AlphaSlabVec::U8(s.to_vec()),
            AlphaSlab::U16(s) => AlphaSlabVec::U16(s.to_vec()),
        };
        Ok(MaskBuilder {
            dims: self.dims,
            grid: self.grid,
            tags: self.tags.to_vec(),
            binary_slab: self.binary_slab.to_vec(),
            alpha_slab,
            live_bytes,
            max_live_bytes: budget.max_live_bytes,
        })
    }

    pub(crate) fn finalize_canonical(
        dims: (u32, u32),
        grid: (u32, u32),
        raw_tags: Vec<TileTag>,
        raw_binary: Vec<BinaryTile>,
        raw_alpha: AlphaSlabVec,
        budget: &ResourceBudget,
    ) -> ImgResult<Self> {
        let (cols, rows) = grid;
        let precision = raw_alpha.precision();
        let mut out_tags = vec![TileTag::EMPTY; raw_tags.len()];
        let mut out_binary: Vec<BinaryTile> = Vec::new();
        let mut out_alpha = AlphaSlabVec::empty(precision);

        let mut bbox = BBoxAccum::new();

        for ty in 0..rows {
            let valid_h = dims
                .1
                .saturating_sub(ty * MASK_TILE_EDGE)
                .min(MASK_TILE_EDGE);
            let y0 = ty * MASK_TILE_EDGE;
            for tx in 0..cols {
                let valid_w = dims
                    .0
                    .saturating_sub(tx * MASK_TILE_EDGE)
                    .min(MASK_TILE_EDGE);
                let x0 = tx * MASK_TILE_EDGE;
                let tidx = (ty as usize) * (cols as usize) + (tx as usize);
                let tag = raw_tags[tidx];

                let canon_tag = match tag.state() {
                    TileState::Empty => TileTag::EMPTY,
                    TileState::Full => {
                        bbox.include_rect(x0, y0, valid_w, valid_h);
                        TileTag::FULL
                    }
                    TileState::PartialBinary => {
                        let mut tile = raw_binary[tag.slab_index()];
                        tile.mask_to_bounds(valid_w, valid_h);
                        if tile.is_empty_bounded(valid_w, valid_h) {
                            TileTag::EMPTY
                        } else if tile.is_full_bounded(valid_w, valid_h) {
                            bbox.include_rect(x0, y0, valid_w, valid_h);
                            TileTag::FULL
                        } else {
                            bbox.include_binary(x0, y0, valid_w, valid_h, &tile);
                            let idx = out_binary.len();
                            out_binary.push(tile);
                            TileTag::partial_binary(idx)?
                        }
                    }
                    TileState::PartialAlpha => match &raw_alpha {
                        AlphaSlabVec::U8(slab) => {
                            let tile = &slab[tag.slab_index()];
                            let mut bin = BinaryTile::EMPTY;
                            match classify_alpha_u8(tile, valid_w, valid_h, &mut bin) {
                                AlphaClass::Empty => TileTag::EMPTY,
                                AlphaClass::Full => {
                                    bbox.include_rect(x0, y0, valid_w, valid_h);
                                    TileTag::FULL
                                }
                                AlphaClass::Binary => {
                                    bbox.include_binary(x0, y0, valid_w, valid_h, &bin);
                                    let idx = out_binary.len();
                                    out_binary.push(bin);
                                    TileTag::partial_binary(idx)?
                                }
                                AlphaClass::Alpha => {
                                    let mut clean = *tile;
                                    mask_alpha_u8_bounds(&mut clean, valid_w, valid_h);
                                    bbox.include_alpha_u8(x0, y0, valid_w, valid_h, &clean);
                                    let idx = out_alpha.push_u8(clean);
                                    TileTag::partial_alpha(idx)?
                                }
                            }
                        }
                        AlphaSlabVec::U16(slab) => {
                            let tile = &slab[tag.slab_index()];
                            let mut bin = BinaryTile::EMPTY;
                            match classify_alpha_u16(tile, valid_w, valid_h, &mut bin) {
                                AlphaClass::Empty => TileTag::EMPTY,
                                AlphaClass::Full => {
                                    bbox.include_rect(x0, y0, valid_w, valid_h);
                                    TileTag::FULL
                                }
                                AlphaClass::Binary => {
                                    bbox.include_binary(x0, y0, valid_w, valid_h, &bin);
                                    let idx = out_binary.len();
                                    out_binary.push(bin);
                                    TileTag::partial_binary(idx)?
                                }
                                AlphaClass::Alpha => {
                                    let mut clean = *tile;
                                    mask_alpha_u16_bounds(&mut clean, valid_w, valid_h);
                                    bbox.include_alpha_u16(x0, y0, valid_w, valid_h, &clean);
                                    let idx = out_alpha.push_u16(clean);
                                    TileTag::partial_alpha(idx)?
                                }
                            }
                        }
                    },
                };
                out_tags[tidx] = canon_tag;
            }
        }

        let active_bbox = bbox.finish();

        let pixels = u64::from(dims.0).saturating_mul(u64::from(dims.1));
        let super_tiles: Option<Arc<[u64]>> = if pixels > SUPER_TILE_PIXEL_THRESHOLD {
            let scols = cols.div_ceil(SUPER_TILE_GRID_EDGE);
            let srows = rows.div_ceil(SUPER_TILE_GRID_EDGE);
            let n_super = (scols as usize) * (srows as usize);
            let mut words = vec![0u64; n_super.div_ceil(64)];
            for ty in 0..rows {
                let sty = ty / SUPER_TILE_GRID_EDGE;
                for tx in 0..cols {
                    if out_tags[(ty as usize) * (cols as usize) + (tx as usize)].is_active() {
                        let stx = tx / SUPER_TILE_GRID_EDGE;
                        let sidx = (sty as usize) * (scols as usize) + (stx as usize);
                        words[sidx / 64] |= 1u64 << (sidx % 64);
                    }
                }
            }
            Some(Arc::from(words))
        } else {
            None
        };

        let total_bytes = (out_tags.len() as u64)
            .saturating_mul(4)
            .saturating_add((out_binary.len() as u64).saturating_mul(512))
            .saturating_add(out_alpha.bytes() as u64)
            .saturating_add(super_tiles.as_ref().map_or(0, |s| (s.len() as u64) * 8));
        if total_bytes > budget.max_live_bytes {
            return Err(ImgError::budget_exceeded(
                BudgetKind::LiveBytes,
                budget.max_live_bytes,
                total_bytes,
            ));
        }

        Ok(Self {
            dims,
            grid,
            active_bbox,
            tags: Arc::from(out_tags),
            binary_slab: Arc::from(out_binary),
            alpha_slab: out_alpha.into_arc(),
            super_tiles,
        })
    }
}

/// Mutable slab storage used when building or transforming a [`Mask`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AlphaSlabVec {
    U8(Vec<[u8; MASK_TILE_PIXELS]>),
    U16(Vec<[u16; MASK_TILE_PIXELS]>),
}

impl AlphaSlabVec {
    pub fn empty(precision: AlphaPrecision) -> Self {
        match precision {
            AlphaPrecision::U8 => Self::U8(Vec::new()),
            AlphaPrecision::U16 => Self::U16(Vec::new()),
        }
    }

    pub const fn precision(&self) -> AlphaPrecision {
        match self {
            Self::U8(_) => AlphaPrecision::U8,
            Self::U16(_) => AlphaPrecision::U16,
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Self::U8(v) => v.len(),
            Self::U16(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn bytes(&self) -> usize {
        match self {
            Self::U8(v) => v.len() * MASK_TILE_PIXELS,
            Self::U16(v) => v.len() * MASK_TILE_PIXELS * 2,
        }
    }

    pub fn push_u8(&mut self, tile: [u8; MASK_TILE_PIXELS]) -> usize {
        match self {
            Self::U8(v) => {
                let idx = v.len();
                v.push(tile);
                idx
            }
            Self::U16(v) => {
                let idx = v.len();
                let mut promoted = [0u16; MASK_TILE_PIXELS];
                for (dst, &src) in promoted.iter_mut().zip(tile.iter()) {
                    let s = u16::from(src);
                    *dst = (s << 8) | s;
                }
                v.push(promoted);
                idx
            }
        }
    }

    pub fn push_u16(&mut self, tile: [u16; MASK_TILE_PIXELS]) -> usize {
        match self {
            Self::U16(v) => {
                let idx = v.len();
                v.push(tile);
                idx
            }
            Self::U8(v) => {
                let idx = v.len();
                let mut narrowed = [0u8; MASK_TILE_PIXELS];
                for (dst, &src) in narrowed.iter_mut().zip(tile.iter()) {
                    *dst = (src >> 8) as u8;
                }
                v.push(narrowed);
                idx
            }
        }
    }

    pub fn set_u8(&mut self, idx: usize, tile: [u8; MASK_TILE_PIXELS]) {
        match self {
            Self::U8(v) => v[idx] = tile,
            Self::U16(v) => {
                for (dst, &src) in v[idx].iter_mut().zip(tile.iter()) {
                    let s = u16::from(src);
                    *dst = (s << 8) | s;
                }
            }
        }
    }

    pub fn set_u16(&mut self, idx: usize, tile: [u16; MASK_TILE_PIXELS]) {
        match self {
            Self::U16(v) => v[idx] = tile,
            Self::U8(v) => {
                for (dst, &src) in v[idx].iter_mut().zip(tile.iter()) {
                    *dst = (src >> 8) as u8;
                }
            }
        }
    }

    pub const fn tile_bytes(&self) -> u64 {
        match self {
            Self::U8(_) => MASK_TILE_PIXELS as u64,
            Self::U16(_) => (MASK_TILE_PIXELS * 2) as u64,
        }
    }

    pub fn into_arc(self) -> AlphaSlab {
        match self {
            Self::U8(v) => AlphaSlab::U8(Arc::from(v)),
            Self::U16(v) => AlphaSlab::U16(Arc::from(v)),
        }
    }
}

/// Mutable builder for assembling sparse [`Mask`] instances tile by tile.
#[derive(Debug, Clone)]
pub struct MaskBuilder {
    pub dims: (u32, u32),
    pub grid: (u32, u32),
    pub tags: Vec<TileTag>,
    pub binary_slab: Vec<BinaryTile>,
    pub alpha_slab: AlphaSlabVec,
    live_bytes: u64,
    max_live_bytes: u64,
}

impl MaskBuilder {
    pub fn new(
        dims: (u32, u32),
        precision: AlphaPrecision,
        budget: &ResourceBudget,
    ) -> ImgResult<Self> {
        let grid = Mask::validate_dims(dims, budget)?;
        let total = (grid.0 as usize) * (grid.1 as usize);
        let live_bytes = (total as u64) * 4;
        Ok(Self {
            dims,
            grid,
            tags: vec![TileTag::EMPTY; total],
            binary_slab: Vec::new(),
            alpha_slab: AlphaSlabVec::empty(precision),
            live_bytes,
            max_live_bytes: budget.max_live_bytes,
        })
    }

    #[inline]
    fn reserve_live_bytes(&mut self, additional: u64) -> ImgResult<()> {
        let next = self
            .live_bytes
            .checked_add(additional)
            .ok_or_else(|| ImgError::overflow("mask_builder_live_bytes", None, None))?;
        if next > self.max_live_bytes {
            return Err(ImgError::budget_exceeded(
                BudgetKind::LiveBytes,
                self.max_live_bytes,
                next,
            ));
        }
        self.live_bytes = next;
        Ok(())
    }

    #[inline]
    pub fn tile_index(&self, tx: u32, ty: u32) -> usize {
        (ty as usize) * (self.grid.0 as usize) + (tx as usize)
    }

    pub fn set_full(&mut self, tx: u32, ty: u32) {
        let idx = self.tile_index(tx, ty);
        self.tags[idx] = TileTag::FULL;
    }

    pub fn set_empty(&mut self, tx: u32, ty: u32) {
        let idx = self.tile_index(tx, ty);
        self.tags[idx] = TileTag::EMPTY;
    }

    pub fn set_binary(&mut self, tx: u32, ty: u32, tile: BinaryTile) -> ImgResult<()> {
        let idx = self.tile_index(tx, ty);
        if self.tags[idx].state() == TileState::PartialBinary {
            let slab_idx = self.tags[idx].slab_index();
            self.binary_slab[slab_idx] = tile;
            return Ok(());
        }
        self.reserve_live_bytes(std::mem::size_of::<BinaryTile>() as u64)?;
        let slab_idx = self.binary_slab.len();
        self.binary_slab.push(tile);
        self.tags[idx] = TileTag::partial_binary(slab_idx)?;
        Ok(())
    }

    pub fn set_alpha_u8(
        &mut self,
        tx: u32,
        ty: u32,
        tile: [u8; MASK_TILE_PIXELS],
    ) -> ImgResult<()> {
        let idx = self.tile_index(tx, ty);
        if self.tags[idx].state() == TileState::PartialAlpha {
            let slab_idx = self.tags[idx].slab_index();
            self.alpha_slab.set_u8(slab_idx, tile);
            return Ok(());
        }
        self.reserve_live_bytes(self.alpha_slab.tile_bytes())?;
        let slab_idx = self.alpha_slab.push_u8(tile);
        self.tags[idx] = TileTag::partial_alpha(slab_idx)?;
        Ok(())
    }

    pub fn set_alpha_u16(
        &mut self,
        tx: u32,
        ty: u32,
        tile: [u16; MASK_TILE_PIXELS],
    ) -> ImgResult<()> {
        let idx = self.tile_index(tx, ty);
        if self.tags[idx].state() == TileState::PartialAlpha {
            let slab_idx = self.tags[idx].slab_index();
            self.alpha_slab.set_u16(slab_idx, tile);
            return Ok(());
        }
        self.reserve_live_bytes(self.alpha_slab.tile_bytes())?;
        let slab_idx = self.alpha_slab.push_u16(tile);
        self.tags[idx] = TileTag::partial_alpha(slab_idx)?;
        Ok(())
    }

    /// Set a single pixel `(x, y)` to active binary (`true`/`false`), allocating a
    /// `PartialBinary` or `PartialAlpha` slab tile on demand.
    pub fn set_pixel_binary(&mut self, x: u32, y: u32, active: bool) -> ImgResult<()> {
        if x >= self.dims.0 || y >= self.dims.1 {
            return Ok(());
        }
        let tx = x / MASK_TILE_EDGE;
        let ty = y / MASK_TILE_EDGE;
        let lx = x % MASK_TILE_EDGE;
        let ly = y % MASK_TILE_EDGE;
        let idx = self.tile_index(tx, ty);
        match self.tags[idx].state() {
            TileState::Empty => {
                if !active {
                    return Ok(());
                }
                self.reserve_live_bytes(std::mem::size_of::<BinaryTile>() as u64)?;
                let mut tile = BinaryTile::EMPTY;
                tile.set(lx, ly, true);
                let sidx = self.binary_slab.len();
                self.binary_slab.push(tile);
                self.tags[idx] = TileTag::partial_binary(sidx)?;
            }
            TileState::Full => {
                if active {
                    return Ok(());
                }
                self.reserve_live_bytes(std::mem::size_of::<BinaryTile>() as u64)?;
                let mut tile = BinaryTile::FULL;
                let (vw, vh) = (
                    self.dims.0.saturating_sub(tx * MASK_TILE_EDGE).min(64),
                    self.dims.1.saturating_sub(ty * MASK_TILE_EDGE).min(64),
                );
                tile.mask_to_bounds(vw, vh);
                tile.set(lx, ly, false);
                let sidx = self.binary_slab.len();
                self.binary_slab.push(tile);
                self.tags[idx] = TileTag::partial_binary(sidx)?;
            }
            TileState::PartialBinary => {
                let sidx = self.tags[idx].slab_index();
                self.binary_slab[sidx].set(lx, ly, active);
            }
            TileState::PartialAlpha => {
                let sidx = self.tags[idx].slab_index();
                let p = (ly as usize) * 64 + (lx as usize);
                match &mut self.alpha_slab {
                    AlphaSlabVec::U8(slab) => slab[sidx][p] = if active { u8::MAX } else { 0 },
                    AlphaSlabVec::U16(slab) => slab[sidx][p] = if active { u16::MAX } else { 0 },
                }
            }
        }
        Ok(())
    }

    /// Set a single pixel `(x, y)` to a `u16` alpha value (`0..=65535`).
    pub fn set_pixel_alpha_u16(&mut self, x: u32, y: u32, alpha: u16) -> ImgResult<()> {
        if x >= self.dims.0 || y >= self.dims.1 {
            return Ok(());
        }
        let tx = x / MASK_TILE_EDGE;
        let ty = y / MASK_TILE_EDGE;
        let lx = x % MASK_TILE_EDGE;
        let ly = y % MASK_TILE_EDGE;
        let idx = self.tile_index(tx, ty);
        match self.tags[idx].state() {
            TileState::Empty if alpha == 0 => Ok(()),
            TileState::Full if alpha == u16::MAX => Ok(()),
            TileState::Empty | TileState::Full | TileState::PartialBinary => {
                if alpha == 0 || alpha == u16::MAX {
                    return self.set_pixel_binary(x, y, alpha == u16::MAX);
                }
                self.reserve_live_bytes(self.alpha_slab.tile_bytes())?;
                let mut arr = match self.tags[idx].state() {
                    TileState::Empty => [0u16; MASK_TILE_PIXELS],
                    TileState::Full => [u16::MAX; MASK_TILE_PIXELS],
                    TileState::PartialBinary => {
                        let b = &self.binary_slab[self.tags[idx].slab_index()];
                        let mut a = [0u16; MASK_TILE_PIXELS];
                        for py in 0..64 {
                            let w = b.rows[py];
                            for px in 0..64 {
                                if (w >> px) & 1 != 0 {
                                    a[py * 64 + px] = u16::MAX;
                                }
                            }
                        }
                        a
                    }
                    TileState::PartialAlpha => unreachable!(),
                };
                arr[(ly as usize) * 64 + (lx as usize)] = alpha;
                let sidx = self.alpha_slab.push_u16(arr);
                self.tags[idx] = TileTag::partial_alpha(sidx)?;
                Ok(())
            }
            TileState::PartialAlpha => {
                let sidx = self.tags[idx].slab_index();
                let p = (ly as usize) * 64 + (lx as usize);
                match &mut self.alpha_slab {
                    AlphaSlabVec::U8(slab) => slab[sidx][p] = (alpha >> 8) as u8,
                    AlphaSlabVec::U16(slab) => slab[sidx][p] = alpha,
                }
                Ok(())
            }
        }
    }

    pub fn build(self, budget: &ResourceBudget) -> ImgResult<Mask> {
        Mask::finalize_canonical(
            self.dims,
            self.grid,
            self.tags,
            self.binary_slab,
            self.alpha_slab,
            budget,
        )
    }
}

enum AlphaClass {
    Empty,
    Full,
    Binary,
    Alpha,
}

fn classify_alpha_u8(
    tile: &[u8; MASK_TILE_PIXELS],
    valid_w: u32,
    valid_h: u32,
    bin_out: &mut BinaryTile,
) -> AlphaClass {
    let vw = valid_w.min(64) as usize;
    let vh = valid_h.min(64) as usize;
    if vw == 0 || vh == 0 {
        return AlphaClass::Empty;
    }
    let mut all_zero = true;
    let mut all_max = true;
    let mut only_binary = true;
    *bin_out = BinaryTile::EMPTY;

    for y in 0..vh {
        let row = &tile[y * 64..y * 64 + vw];
        let mut bits = 0u64;
        for (x, &v) in row.iter().enumerate() {
            if v == 0 {
                all_max = false;
            } else if v == u8::MAX {
                all_zero = false;
                bits |= 1u64 << x;
            } else {
                all_zero = false;
                all_max = false;
                only_binary = false;
            }
        }
        bin_out.rows[y] = bits;
    }
    if all_zero {
        AlphaClass::Empty
    } else if all_max {
        AlphaClass::Full
    } else if only_binary {
        AlphaClass::Binary
    } else {
        AlphaClass::Alpha
    }
}

fn classify_alpha_u16(
    tile: &[u16; MASK_TILE_PIXELS],
    valid_w: u32,
    valid_h: u32,
    bin_out: &mut BinaryTile,
) -> AlphaClass {
    let vw = valid_w.min(64) as usize;
    let vh = valid_h.min(64) as usize;
    if vw == 0 || vh == 0 {
        return AlphaClass::Empty;
    }
    let mut all_zero = true;
    let mut all_max = true;
    let mut only_binary = true;
    *bin_out = BinaryTile::EMPTY;

    for y in 0..vh {
        let row = &tile[y * 64..y * 64 + vw];
        let mut bits = 0u64;
        for (x, &v) in row.iter().enumerate() {
            if v == 0 {
                all_max = false;
            } else if v == u16::MAX {
                all_zero = false;
                bits |= 1u64 << x;
            } else {
                all_zero = false;
                all_max = false;
                only_binary = false;
            }
        }
        bin_out.rows[y] = bits;
    }
    if all_zero {
        AlphaClass::Empty
    } else if all_max {
        AlphaClass::Full
    } else if only_binary {
        AlphaClass::Binary
    } else {
        AlphaClass::Alpha
    }
}

fn mask_alpha_u8_bounds(tile: &mut [u8; MASK_TILE_PIXELS], valid_w: u32, valid_h: u32) {
    let vw = valid_w.min(64) as usize;
    let vh = valid_h.min(64) as usize;
    for y in 0..vh {
        if vw < 64 {
            tile[y * 64 + vw..(y + 1) * 64].fill(0);
        }
    }
    if vh < 64 {
        tile[vh * 64..].fill(0);
    }
}

fn mask_alpha_u16_bounds(tile: &mut [u16; MASK_TILE_PIXELS], valid_w: u32, valid_h: u32) {
    let vw = valid_w.min(64) as usize;
    let vh = valid_h.min(64) as usize;
    for y in 0..vh {
        if vw < 64 {
            tile[y * 64 + vw..(y + 1) * 64].fill(0);
        }
    }
    if vh < 64 {
        tile[vh * 64..].fill(0);
    }
}

struct BBoxAccum {
    min_x: u32,
    min_y: u32,
    max_x: u32,
    max_y: u32,
}

impl BBoxAccum {
    const fn new() -> Self {
        Self {
            min_x: u32::MAX,
            min_y: u32::MAX,
            max_x: 0,
            max_y: 0,
        }
    }

    const fn finish(self) -> RectU32 {
        if self.min_x <= self.max_x && self.min_y <= self.max_y {
            RectU32 {
                x: self.min_x,
                y: self.min_y,
                width: self.max_x - self.min_x + 1,
                height: self.max_y - self.min_y + 1,
            }
        } else {
            RectU32::EMPTY
        }
    }

    fn include_rect(&mut self, x0: u32, y0: u32, w: u32, h: u32) {
        if w == 0 || h == 0 {
            return;
        }
        self.min_x = self.min_x.min(x0);
        self.min_y = self.min_y.min(y0);
        self.max_x = self.max_x.max(x0 + w - 1);
        self.max_y = self.max_y.max(y0 + h - 1);
    }

    fn include_binary(&mut self, x0: u32, y0: u32, vw: u32, vh: u32, tile: &BinaryTile) {
        let row_mask = row_valid_mask(vw);
        for ly in 0..vh {
            let w = tile.rows[ly as usize] & row_mask;
            if w != 0 {
                let first_x = w.trailing_zeros();
                let last_x = 63 - w.leading_zeros();
                self.min_x = self.min_x.min(x0 + first_x);
                self.min_y = self.min_y.min(y0 + ly);
                self.max_x = self.max_x.max(x0 + last_x);
                self.max_y = self.max_y.max(y0 + ly);
            }
        }
    }

    fn include_alpha_u8(
        &mut self,
        x0: u32,
        y0: u32,
        vw: u32,
        vh: u32,
        tile: &[u8; MASK_TILE_PIXELS],
    ) {
        for ly in 0..vh {
            let row = &tile[(ly as usize) * 64..(ly as usize) * 64 + (vw as usize)];
            for (lx, &v) in row.iter().enumerate() {
                if v != 0 {
                    self.min_x = self.min_x.min(x0 + lx as u32);
                    self.min_y = self.min_y.min(y0 + ly);
                    self.max_x = self.max_x.max(x0 + lx as u32);
                    self.max_y = self.max_y.max(y0 + ly);
                }
            }
        }
    }

    fn include_alpha_u16(
        &mut self,
        x0: u32,
        y0: u32,
        vw: u32,
        vh: u32,
        tile: &[u16; MASK_TILE_PIXELS],
    ) {
        for ly in 0..vh {
            let row = &tile[(ly as usize) * 64..(ly as usize) * 64 + (vw as usize)];
            for (lx, &v) in row.iter().enumerate() {
                if v != 0 {
                    self.min_x = self.min_x.min(x0 + lx as u32);
                    self.min_y = self.min_y.min(y0 + ly);
                    self.max_x = self.max_x.max(x0 + lx as u32);
                    self.max_y = self.max_y.max(y0 + ly);
                }
            }
        }
    }
}
