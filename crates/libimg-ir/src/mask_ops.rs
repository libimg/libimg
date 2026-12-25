use libimg_core::{ImageSpec, ImgError, ImgResult, ResourceBudget};
use serde::{Deserialize, Serialize};

use crate::mask::{
    AlphaPrecision, AlphaSlab, AlphaSlabVec, BinaryTile, MASK_TILE_EDGE, MASK_TILE_PIXELS, Mask,
    MaskBuilder, RectU32, TileState, TileTag, row_valid_mask,
};

pub use crate::mask_filters::{
    BlendMode, SignedDistanceField, SpanCtx, StencilMode, active_area, apply_masked,
    apply_masked_fn, blend, convolve, crop, feather_gaussian, feather_smoothstep, flip_h, flip_v,
    gaussian_blur, gaussian_kernel_1d, histogram, mask_pyramid, mean_var, min_max, rotate90,
    signed_distance, sum, translate, unsharp,
};
pub use crate::mask_topology::{
    ComponentStats, ConnectedComponents, Connectivity, boundary, close, connected_components,
    dilate, erode, fill_holes, filter_islands, halo_expand, morph_gradient, open, split_islands,
};

/// Read-only RGBA `f32` image slice view decoupled from `libimg-store`.
#[derive(Debug)]
pub struct ImageViewF32<'a> {
    pub width: u32,
    pub height: u32,
    pub pixels: &'a [[f32; 4]],
}

impl<'a> ImageViewF32<'a> {
    /// Construct a validated RGBA `f32` view checking exact `width * height == pixels.len()`.
    pub fn new(width: u32, height: u32, pixels: &'a [[f32; 4]]) -> ImgResult<Self> {
        let expected = checked_pixel_len(width, height)?;
        if pixels.len() != expected {
            return Err(ImgError::malformed_bounds(
                "RGBA f32 slice length does not match image dimensions",
                None,
                expected as u64,
                pixels.len() as u64,
            ));
        }
        Ok(Self {
            width,
            height,
            pixels,
        })
    }

    /// Construct a validated view against an [`ImageSpec`] (requiring 4-channel RGBA `f32` pixel stride).
    pub fn from_spec(spec: &ImageSpec, pixels: &'a [[f32; 4]]) -> ImgResult<Self> {
        if spec.format.layout.channel_count() != 4 {
            return Err(ImgError::unsupported(
                format!(
                    "ImageViewF32 requires 4-channel layout, got {:?}",
                    spec.format.layout
                ),
                None,
            ));
        }
        Self::new(spec.width, spec.height, pixels)
    }
}

/// Mutable RGBA `f32` image slice view decoupled from `libimg-store`.
#[derive(Debug)]
pub struct ImageViewF32Mut<'a> {
    pub width: u32,
    pub height: u32,
    pub pixels: &'a mut [[f32; 4]],
}

impl<'a> ImageViewF32Mut<'a> {
    /// Construct a validated mutable RGBA `f32` view checking exact `width * height == pixels.len()`.
    pub fn new(width: u32, height: u32, pixels: &'a mut [[f32; 4]]) -> ImgResult<Self> {
        let expected = checked_pixel_len(width, height)?;
        if pixels.len() != expected {
            return Err(ImgError::malformed_bounds(
                "mutable RGBA f32 slice length does not match image dimensions",
                None,
                expected as u64,
                pixels.len() as u64,
            ));
        }
        Ok(Self {
            width,
            height,
            pixels,
        })
    }

    /// Construct a validated mutable view against an [`ImageSpec`] (requiring 4-channel layout).
    pub fn from_spec(spec: &ImageSpec, pixels: &'a mut [[f32; 4]]) -> ImgResult<Self> {
        if spec.format.layout.channel_count() != 4 {
            return Err(ImgError::unsupported(
                format!(
                    "ImageViewF32Mut requires 4-channel layout, got {:?}",
                    spec.format.layout
                ),
                None,
            ));
        }
        Self::new(spec.width, spec.height, pixels)
    }

    /// Borrow as an immutable [`ImageViewF32`].
    pub fn as_view(&self) -> ImageViewF32<'_> {
        ImageViewF32 {
            width: self.width,
            height: self.height,
            pixels: self.pixels,
        }
    }
}

fn checked_pixel_len(width: u32, height: u32) -> ImgResult<usize> {
    if width == 0 || height == 0 {
        return Err(ImgError::malformed(
            "image view dimensions must be strictly positive",
            None,
        ));
    }
    let total = u64::from(width)
        .checked_mul(u64::from(height))
        .ok_or_else(|| {
            ImgError::overflow(
                "view_pixel_count",
                Some(u64::from(width)),
                Some(u64::from(height)),
            )
        })?;
    usize::try_from(total)
        .map_err(|_| ImgError::overflow("view_pixel_count_usize", Some(total), None))
}

/// Horizontal run-length mask entry (`P1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RleRun {
    pub y: u32,
    pub x_start: u32,
    pub len: u32,
    pub alpha: u16,
}

/// Typed parametric selection predicate for `P1` [`from_predicate`] (zero mini-DSL).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RangePredicate {
    /// Rec.709 luminance `0.2126*R + 0.7152*G + 0.0722*B in [min, max]`.
    Luminance { min: f32, max: f32 },
    /// Single channel index (`0..4`) in `[min, max]`.
    Channel { channel: u8, min: f32, max: f32 },
    /// RGB chroma `max(R,G,B) - min(R,G,B)` in `[min, max]`.
    Chroma { min: f32, max: f32 },
    /// Alpha channel (`[3]`) in `[min, max]`.
    Alpha { min: f32, max: f32 },
}

impl RangePredicate {
    pub fn validate(&self) -> ImgResult<()> {
        match *self {
            Self::Luminance { min, max } | Self::Chroma { min, max } | Self::Alpha { min, max } => {
                if !min.is_finite() || !max.is_finite() || min > max {
                    return Err(ImgError::malformed(
                        "RangePredicate bounds must be finite with min <= max",
                        None,
                    ));
                }
            }
            Self::Channel { channel, min, max } => {
                if channel >= 4 {
                    return Err(ImgError::malformed_bounds(
                        "RangePredicate channel must be in 0..4",
                        None,
                        3,
                        u64::from(channel),
                    ));
                }
                if !min.is_finite() || !max.is_finite() || min > max {
                    return Err(ImgError::malformed(
                        "RangePredicate bounds must be finite with min <= max",
                        None,
                    ));
                }
            }
        }
        Ok(())
    }

    #[inline]
    pub fn matches(&self, px: [f32; 4]) -> bool {
        match *self {
            Self::Luminance { min, max } => {
                let lum = 0.2126 * px[0] + 0.7152 * px[1] + 0.0722 * px[2];
                lum >= min && lum <= max
            }
            Self::Channel { channel, min, max } => {
                let v = px[channel as usize];
                v >= min && v <= max
            }
            Self::Chroma { min, max } => {
                let hi = px[0].max(px[1]).max(px[2]);
                let lo = px[0].min(px[1]).min(px[2]);
                let c = hi - lo;
                c >= min && c <= max
            }
            Self::Alpha { min, max } => px[3] >= min && px[3] <= max,
        }
    }
}

/// P1: Construct a sparse mask from a single pixel rectangle (assigning `Full` to interior tiles).
pub fn from_rect(
    dims: (u32, u32),
    rect: RectU32,
    precision: AlphaPrecision,
    budget: &ResourceBudget,
) -> ImgResult<Mask> {
    from_rects(dims, &[rect], precision, budget)
}

/// P1: Construct a sparse mask from multiple rectangles (union, `Full` on covered tiles).
pub fn from_rects(
    dims: (u32, u32),
    rects: &[RectU32],
    precision: AlphaPrecision,
    budget: &ResourceBudget,
) -> ImgResult<Mask> {
    let mut builder = MaskBuilder::new(dims, precision, budget)?;
    let (w, h) = dims;
    for &raw_rect in rects {
        let r = raw_rect.clamp_to(w, h);
        if r.is_empty() {
            continue;
        }
        let tx0 = r.x / MASK_TILE_EDGE;
        let ty0 = r.y / MASK_TILE_EDGE;
        let tx1 = (r.right_saturating() - 1) / MASK_TILE_EDGE;
        let ty1 = (r.bottom_saturating() - 1) / MASK_TILE_EDGE;

        for ty in ty0..=ty1 {
            let tile_y0 = ty * MASK_TILE_EDGE;
            let (_, vh) = (0u32, h.saturating_sub(tile_y0).min(MASK_TILE_EDGE));
            let local_y0 = r.y.saturating_sub(tile_y0);
            let local_y1 = (r.bottom_saturating() - tile_y0).min(vh);

            for tx in tx0..=tx1 {
                let tile_x0 = tx * MASK_TILE_EDGE;
                let vw = w.saturating_sub(tile_x0).min(MASK_TILE_EDGE);
                let local_x0 = r.x.saturating_sub(tile_x0);
                let local_x1 = (r.right_saturating() - tile_x0).min(vw);

                let covers_full_tile =
                    local_x0 == 0 && local_x1 == vw && local_y0 == 0 && local_y1 == vh;
                if covers_full_tile {
                    builder.set_full(tx, ty);
                    continue;
                }

                let idx = builder.tile_index(tx, ty);
                if builder.tags[idx].is_full() {
                    continue;
                }
                let span_w = local_x1 - local_x0;
                let row_bits = row_valid_mask(span_w) << local_x0;

                match builder.tags[idx].state() {
                    TileState::Empty => {
                        let mut tile = BinaryTile::EMPTY;
                        for ly in local_y0..local_y1 {
                            tile.rows[ly as usize] |= row_bits;
                        }
                        builder.set_binary(tx, ty, tile)?;
                    }
                    TileState::PartialBinary => {
                        let sidx = builder.tags[idx].slab_index();
                        for ly in local_y0..local_y1 {
                            builder.binary_slab[sidx].rows[ly as usize] |= row_bits;
                        }
                    }
                    TileState::Full | TileState::PartialAlpha => unreachable!(),
                }
            }
        }
    }
    builder.build(budget)
}

/// P1: Construct a mask from validated RLE runs (`RleRun { y, x_start, len, alpha }`).
pub fn from_rle(
    dims: (u32, u32),
    runs: &[RleRun],
    precision: AlphaPrecision,
    budget: &ResourceBudget,
) -> ImgResult<Mask> {
    let mut builder = MaskBuilder::new(dims, precision, budget)?;
    let (w, h) = dims;
    for run in runs {
        if run.len == 0 || run.alpha == 0 {
            continue;
        }
        if run.y >= h {
            return Err(ImgError::malformed_bounds(
                "RLE run y exceeds image height",
                None,
                u64::from(h),
                u64::from(run.y),
            ));
        }
        let end = run.x_start.checked_add(run.len).ok_or_else(|| {
            ImgError::overflow(
                "rle_run_end",
                Some(u64::from(run.x_start)),
                Some(u64::from(run.len)),
            )
        })?;
        if end > w {
            return Err(ImgError::malformed_bounds(
                "RLE run end exceeds image width",
                None,
                u64::from(w),
                u64::from(end),
            ));
        }
        for x in run.x_start..end {
            builder.set_pixel_alpha_u16(x, run.y, run.alpha)?;
        }
    }
    builder.build(budget)
}

/// P1: Construct a binary mask from a packed 1-bit bitmap (`row_stride` bytes per row).
pub fn from_bitmap(
    dims: (u32, u32),
    bytes: &[u8],
    row_stride: usize,
    msb_first: bool,
    precision: AlphaPrecision,
    budget: &ResourceBudget,
) -> ImgResult<Mask> {
    let mut builder = MaskBuilder::new(dims, precision, budget)?;
    let (w, h) = dims;
    let min_stride = (w as usize).div_ceil(8);
    if row_stride < min_stride {
        return Err(ImgError::malformed_bounds(
            "bitmap row_stride smaller than width / 8",
            None,
            min_stride as u64,
            row_stride as u64,
        ));
    }
    let required_bytes = row_stride.checked_mul(h as usize).ok_or_else(|| {
        ImgError::overflow("bitmap_bytes", Some(row_stride as u64), Some(u64::from(h)))
    })?;
    if bytes.len() < required_bytes {
        return Err(ImgError::malformed_bounds(
            "bitmap byte buffer shorter than height * row_stride",
            None,
            required_bytes as u64,
            bytes.len() as u64,
        ));
    }

    for y in 0..h {
        let row = &bytes[(y as usize) * row_stride..(y as usize) * row_stride + min_stride];
        for x in 0..w {
            let byte = row[(x as usize) / 8];
            let bit = if msb_first {
                (byte >> (7 - (x % 8))) & 1
            } else {
                (byte >> (x % 8)) & 1
            };
            if bit != 0 {
                builder.set_pixel_binary(x, y, true)?;
            }
        }
    }
    builder.build(budget)
}

/// P1: Construct a binary mask from a typed [`RangePredicate`] over an [`ImageViewF32`].
pub fn from_predicate(
    view: &ImageViewF32<'_>,
    pred: RangePredicate,
    precision: AlphaPrecision,
    budget: &ResourceBudget,
) -> ImgResult<Mask> {
    pred.validate()?;
    let dims = (view.width, view.height);
    let mut builder = MaskBuilder::new(dims, precision, budget)?;
    let (cols, rows) = builder.grid;
    let w = view.width as usize;

    for ty in 0..rows {
        let y0 = ty * MASK_TILE_EDGE;
        let vh = view.height.saturating_sub(y0).min(MASK_TILE_EDGE);
        for tx in 0..cols {
            let x0 = tx * MASK_TILE_EDGE;
            let vw = view.width.saturating_sub(x0).min(MASK_TILE_EDGE);
            let mut bin = BinaryTile::EMPTY;
            let mut any = false;
            for ly in 0..vh {
                let row_off = ((y0 + ly) as usize) * w + (x0 as usize);
                let mut bits = 0u64;
                for lx in 0..vw {
                    if pred.matches(view.pixels[row_off + lx as usize]) {
                        bits |= 1u64 << lx;
                        any = true;
                    }
                }
                bin.rows[ly as usize] = bits;
            }
            if any {
                builder.set_binary(tx, ty, bin)?;
            }
        }
    }
    builder.build(budget)
}

/// P1: Construct a mask from a safe Rust predicate closure returning `[0.0, 1.0]` coverage (zero mini-DSL).
pub fn from_predicate_fn(
    view: &ImageViewF32<'_>,
    mut f: impl FnMut(u32, u32, [f32; 4]) -> f32,
    precision: AlphaPrecision,
    budget: &ResourceBudget,
) -> ImgResult<Mask> {
    let dims = (view.width, view.height);
    let mut builder = MaskBuilder::new(dims, precision, budget)?;
    let (cols, rows) = builder.grid;
    let w = view.width as usize;

    for ty in 0..rows {
        let y0 = ty * MASK_TILE_EDGE;
        let vh = view.height.saturating_sub(y0).min(MASK_TILE_EDGE);
        for tx in 0..cols {
            let x0 = tx * MASK_TILE_EDGE;
            let vw = view.width.saturating_sub(x0).min(MASK_TILE_EDGE);
            match precision {
                AlphaPrecision::U8 => {
                    let mut tile = [0u8; MASK_TILE_PIXELS];
                    let mut any = false;
                    for ly in 0..vh {
                        let gy = y0 + ly;
                        let row_off = (gy as usize) * w + (x0 as usize);
                        for lx in 0..vw {
                            let gx = x0 + lx;
                            let a = f(gx, gy, view.pixels[row_off + lx as usize]).clamp(0.0, 1.0);
                            let q = (a * 255.0).round() as u8;
                            if q > 0 {
                                any = true;
                                tile[(ly as usize) * 64 + (lx as usize)] = q;
                            }
                        }
                    }
                    if any {
                        builder.set_alpha_u8(tx, ty, tile)?;
                    }
                }
                AlphaPrecision::U16 => {
                    let mut tile = [0u16; MASK_TILE_PIXELS];
                    let mut any = false;
                    for ly in 0..vh {
                        let gy = y0 + ly;
                        let row_off = (gy as usize) * w + (x0 as usize);
                        for lx in 0..vw {
                            let gx = x0 + lx;
                            let a = f(gx, gy, view.pixels[row_off + lx as usize]).clamp(0.0, 1.0);
                            let q = (a * 65535.0).round() as u16;
                            if q > 0 {
                                any = true;
                                tile[(ly as usize) * 64 + (lx as usize)] = q;
                            }
                        }
                    }
                    if any {
                        builder.set_alpha_u16(tx, ty, tile)?;
                    }
                }
            }
        }
    }
    builder.build(budget)
}

/// P1: Export active mask regions as sorted horizontal [`RleRun`]s.
pub fn to_rle(mask: &Mask) -> Vec<RleRun> {
    if mask.is_empty() {
        return Vec::new();
    }
    let bbox = mask.active_bbox();
    let mut runs = Vec::new();
    for y in bbox.y..bbox.bottom_saturating() {
        let mut x = bbox.x;
        let x_end = bbox.right_saturating();
        while x < x_end {
            let a = mask.pixel_alpha_u16(x, y);
            if a == 0 {
                x += 1;
                continue;
            }
            let start = x;
            x += 1;
            while x < x_end && mask.pixel_alpha_u16(x, y) == a {
                x += 1;
            }
            runs.push(RleRun {
                y,
                x_start: start,
                len: x - start,
                alpha: a,
            });
        }
    }
    runs
}

/// P1: Export active `(tx, ty, TileTag)` descriptors.
pub fn to_tiles(mask: &Mask) -> Vec<(u32, u32, TileTag)> {
    mask.active_tiles()
}

fn check_matching_dims(a: &Mask, b: &Mask) -> ImgResult<()> {
    if a.dims() != b.dims() {
        return Err(ImgError::malformed(
            format!("mask dimension mismatch: {:?} vs {:?}", a.dims(), b.dims()),
            None,
        ));
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum CombineOp {
    UnionMax,
    IntersectMin,
    IntersectMul,
    Difference,
    Xor,
}

fn combine_masks(a: &Mask, b: &Mask, op: CombineOp, budget: &ResourceBudget) -> ImgResult<Mask> {
    check_matching_dims(a, b)?;
    let precision = match (a.alpha_precision(), b.alpha_precision()) {
        (AlphaPrecision::U16, _) | (_, AlphaPrecision::U16) => AlphaPrecision::U16,
        _ => AlphaPrecision::U8,
    };
    let mut builder = MaskBuilder::new(a.dims(), precision, budget)?;
    let (cols, rows) = a.grid_dims();

    for ty in 0..rows {
        let (_, vh) = a.tile_valid_dims(0, ty);
        for tx in 0..cols {
            let (vw, _) = a.tile_valid_dims(tx, ty);
            let ta = a.tile_tag(tx, ty);
            let tb = b.tile_tag(tx, ty);
            match (op, ta.state(), tb.state()) {
                // Fast algebraic tile-tag short-circuits (0 pixel work).
                (CombineOp::UnionMax, TileState::Empty, TileState::Empty)
                | (CombineOp::IntersectMin | CombineOp::IntersectMul, TileState::Empty, _)
                | (CombineOp::IntersectMin | CombineOp::IntersectMul, _, TileState::Empty)
                | (CombineOp::Difference, TileState::Empty, _)
                | (CombineOp::Difference, _, TileState::Full)
                | (CombineOp::Xor, TileState::Empty, TileState::Empty)
                | (CombineOp::Xor, TileState::Full, TileState::Full) => {}

                (CombineOp::UnionMax, TileState::Full, _)
                | (CombineOp::UnionMax, _, TileState::Full)
                | (
                    CombineOp::IntersectMin | CombineOp::IntersectMul,
                    TileState::Full,
                    TileState::Full,
                )
                | (CombineOp::Difference, TileState::Full, TileState::Empty)
                | (CombineOp::Xor, TileState::Full, TileState::Empty)
                | (CombineOp::Xor, TileState::Empty, TileState::Full) => {
                    builder.set_full(tx, ty);
                }

                (CombineOp::UnionMax, TileState::Empty, _)
                | (CombineOp::IntersectMin | CombineOp::IntersectMul, TileState::Full, _)
                | (CombineOp::Xor, TileState::Empty, _) => {
                    copy_tag_to_builder(&mut builder, b, tb, tx, ty)?;
                }

                (CombineOp::UnionMax, _, TileState::Empty)
                | (CombineOp::IntersectMin | CombineOp::IntersectMul, _, TileState::Full)
                | (CombineOp::Difference, _, TileState::Empty)
                | (CombineOp::Xor, _, TileState::Empty) => {
                    copy_tag_to_builder(&mut builder, a, ta, tx, ty)?;
                }

                // Pure binary tile combinations via u64 bitwise ops.
                (
                    _,
                    TileState::Full | TileState::PartialBinary,
                    TileState::Full | TileState::PartialBinary,
                ) => {
                    let ba = tile_binary_raw(a, ta, vw, vh);
                    let bb = tile_binary_raw(b, tb, vw, vh);
                    let mut out = BinaryTile::EMPTY;
                    let row_mask = row_valid_mask(vw);
                    for ly in 0..(vh as usize) {
                        let wa = ba.rows[ly];
                        let wb = bb.rows[ly];
                        out.rows[ly] = match op {
                            CombineOp::UnionMax => wa | wb,
                            CombineOp::IntersectMin | CombineOp::IntersectMul => wa & wb,
                            CombineOp::Difference => wa & !wb,
                            CombineOp::Xor => wa ^ wb,
                        } & row_mask;
                    }
                    builder.set_binary(tx, ty, out)?;
                }

                // PartialAlpha combinations.
                _ => {
                    let mut out = [0u16; MASK_TILE_PIXELS];
                    let x0 = tx * MASK_TILE_EDGE;
                    let y0 = ty * MASK_TILE_EDGE;
                    for ly in 0..vh {
                        let gy = y0 + ly;
                        for lx in 0..vw {
                            let gx = x0 + lx;
                            let va = f64::from(a.pixel_alpha_u16(gx, gy)) / 65535.0;
                            let vb = f64::from(b.pixel_alpha_u16(gx, gy)) / 65535.0;
                            let v = match op {
                                CombineOp::UnionMax => va.max(vb),
                                CombineOp::IntersectMin => va.min(vb),
                                CombineOp::IntersectMul => va * vb,
                                CombineOp::Difference => va * (1.0 - vb),
                                CombineOp::Xor => va * (1.0 - vb) + vb * (1.0 - va),
                            };
                            out[(ly as usize) * 64 + (lx as usize)] =
                                (v * 65535.0).round().clamp(0.0, 65535.0) as u16;
                        }
                    }
                    builder.set_alpha_u16(tx, ty, out)?;
                }
            }
        }
    }
    builder.build(budget)
}

fn copy_tag_to_builder(
    builder: &mut MaskBuilder,
    src: &Mask,
    tag: TileTag,
    tx: u32,
    ty: u32,
) -> ImgResult<()> {
    match tag.state() {
        TileState::Empty => {}
        TileState::Full => builder.set_full(tx, ty),
        TileState::PartialBinary => {
            builder.set_binary(tx, ty, src.binary_slab()[tag.slab_index()])?
        }
        TileState::PartialAlpha => match src.alpha_slab() {
            AlphaSlab::U8(s) => builder.set_alpha_u8(tx, ty, s[tag.slab_index()])?,
            AlphaSlab::U16(s) => builder.set_alpha_u16(tx, ty, s[tag.slab_index()])?,
        },
    }
    Ok(())
}

fn tile_binary_raw(mask: &Mask, tag: TileTag, vw: u32, vh: u32) -> BinaryTile {
    match tag.state() {
        TileState::Empty => BinaryTile::EMPTY,
        TileState::Full => {
            let mut b = BinaryTile::FULL;
            b.mask_to_bounds(vw, vh);
            b
        }
        TileState::PartialBinary => mask.binary_slab()[tag.slab_index()],
        TileState::PartialAlpha => BinaryTile::EMPTY,
    }
}

/// P2: Mask union (`max` / bitwise OR).
pub fn union(a: &Mask, b: &Mask, budget: &ResourceBudget) -> ImgResult<Mask> {
    combine_masks(a, b, CombineOp::UnionMax, budget)
}

/// P2: Mask intersection (`min` / bitwise AND).
pub fn intersect(a: &Mask, b: &Mask, budget: &ResourceBudget) -> ImgResult<Mask> {
    combine_masks(a, b, CombineOp::IntersectMin, budget)
}

/// P2: Fuzzy product intersection (`a * b`).
pub fn intersect_mul(a: &Mask, b: &Mask, budget: &ResourceBudget) -> ImgResult<Mask> {
    combine_masks(a, b, CombineOp::IntersectMul, budget)
}

/// P2: Mask difference (`a * (1 - b)` / `a & !b`).
pub fn difference(a: &Mask, b: &Mask, budget: &ResourceBudget) -> ImgResult<Mask> {
    combine_masks(a, b, CombineOp::Difference, budget)
}

/// P2: Symmetric difference (`a ^ b` / `a*(1-b) + b*(1-a)`).
pub fn xor(a: &Mask, b: &Mask, budget: &ResourceBudget) -> ImgResult<Mask> {
    combine_masks(a, b, CombineOp::Xor, budget)
}

/// P2: Mask inversion (`O(1)` tag swap `Empty <-> Full` + bitwise/alpha complement on partials).
pub fn invert(mask: &Mask, budget: &ResourceBudget) -> ImgResult<Mask> {
    let mut tags = Vec::with_capacity(mask.tags().len());
    for &tag in mask.tags() {
        let inv = match tag.state() {
            TileState::Empty => TileTag::FULL,
            TileState::Full => TileTag::EMPTY,
            TileState::PartialBinary | TileState::PartialAlpha => tag,
        };
        tags.push(inv);
    }

    let (cols, rows) = mask.grid_dims();
    let mut binary_slab = mask.binary_slab().to_vec();
    for ty in 0..rows {
        let (_, vh) = mask.tile_valid_dims(0, ty);
        for tx in 0..cols {
            let (vw, _) = mask.tile_valid_dims(tx, ty);
            let tag = mask.tile_tag(tx, ty);
            if matches!(tag.state(), TileState::PartialBinary) {
                let row_mask = row_valid_mask(vw);
                let tile = &mut binary_slab[tag.slab_index()];
                for row in tile.rows.iter_mut().take(vh as usize) {
                    *row = (!*row) & row_mask;
                }
            }
        }
    }

    let alpha_slab = match mask.alpha_slab() {
        AlphaSlab::U8(slab) => {
            let mut v = slab.to_vec();
            for tile in &mut v {
                for px in tile.iter_mut() {
                    *px = u8::MAX - *px;
                }
            }
            AlphaSlabVec::U8(v)
        }
        AlphaSlab::U16(slab) => {
            let mut v = slab.to_vec();
            for tile in &mut v {
                for px in tile.iter_mut() {
                    *px = u16::MAX - *px;
                }
            }
            AlphaSlabVec::U16(v)
        }
    };

    Mask::from_parts(mask.dims(), tags, binary_slab, alpha_slab, budget)
}

/// P2: Threshold a mask at `thresh_u16` (`>= thresh_u16`), collapsing `PartialAlpha` to binary.
pub fn threshold(mask: &Mask, thresh_u16: u16, budget: &ResourceBudget) -> ImgResult<Mask> {
    if thresh_u16 == 0 {
        return Mask::new_full(mask.dims(), mask.alpha_precision(), budget);
    }
    if mask.tile_counts().partial_alpha == 0 {
        return Ok(mask.clone());
    }
    let (cols, rows) = mask.grid_dims();
    let mut builder = MaskBuilder::new(mask.dims(), mask.alpha_precision(), budget)?;
    for ty in 0..rows {
        let (_, vh) = mask.tile_valid_dims(0, ty);
        for tx in 0..cols {
            let (vw, _) = mask.tile_valid_dims(tx, ty);
            let tag = mask.tile_tag(tx, ty);
            match tag.state() {
                TileState::Empty => {}
                TileState::Full => builder.set_full(tx, ty),
                TileState::PartialBinary => {
                    builder.set_binary(tx, ty, mask.binary_slab()[tag.slab_index()])?;
                }
                TileState::PartialAlpha => {
                    let sidx = tag.slab_index();
                    let mut bin = BinaryTile::EMPTY;
                    match mask.alpha_slab() {
                        AlphaSlab::U8(slab) => {
                            let tile = &slab[sidx];
                            for ly in 0..(vh as usize) {
                                let mut bits = 0u64;
                                for lx in 0..(vw as usize) {
                                    let v16 = {
                                        let v = u16::from(tile[ly * 64 + lx]);
                                        (v << 8) | v
                                    };
                                    if v16 >= thresh_u16 {
                                        bits |= 1u64 << lx;
                                    }
                                }
                                bin.rows[ly] = bits;
                            }
                        }
                        AlphaSlab::U16(slab) => {
                            let tile = &slab[sidx];
                            for ly in 0..(vh as usize) {
                                let mut bits = 0u64;
                                for lx in 0..(vw as usize) {
                                    if tile[ly * 64 + lx] >= thresh_u16 {
                                        bits |= 1u64 << lx;
                                    }
                                }
                                bin.rows[ly] = bits;
                            }
                        }
                    }
                    builder.set_binary(tx, ty, bin)?;
                }
            }
        }
    }
    builder.build(budget)
}

/// P2: Remap mask coverage `[in_min, in_max]` -> `[out_min, out_max]` (clamped to `[0.0, 1.0]`).
pub fn remap(
    mask: &Mask,
    in_min: f32,
    in_max: f32,
    out_min: f32,
    out_max: f32,
    budget: &ResourceBudget,
) -> ImgResult<Mask> {
    if !in_min.is_finite()
        || !in_max.is_finite()
        || !out_min.is_finite()
        || !out_max.is_finite()
        || (in_max - in_min).abs() <= f32::EPSILON
    {
        return Err(ImgError::malformed(
            "remap bounds must be finite with in_min != in_max",
            None,
        ));
    }
    let map_val = |a: f32| -> f32 {
        let t = ((a - in_min) / (in_max - in_min)).clamp(0.0, 1.0);
        (out_min + t * (out_max - out_min)).clamp(0.0, 1.0)
    };
    let map_empty = map_val(0.0);
    let map_full = map_val(1.0);

    let (cols, rows) = mask.grid_dims();
    let precision = mask.alpha_precision();
    let mut builder = MaskBuilder::new(mask.dims(), precision, budget)?;
    for ty in 0..rows {
        let (_, vh) = mask.tile_valid_dims(0, ty);
        for tx in 0..cols {
            let (vw, _) = mask.tile_valid_dims(tx, ty);
            let tag = mask.tile_tag(tx, ty);
            match tag.state() {
                TileState::Empty => {
                    if map_empty >= 1.0 {
                        builder.set_full(tx, ty);
                    } else if map_empty > 0.0 {
                        let q = (map_empty * 65535.0).round() as u16;
                        builder.set_alpha_u16(tx, ty, [q; MASK_TILE_PIXELS])?;
                    }
                }
                TileState::Full => {
                    if map_full >= 1.0 {
                        builder.set_full(tx, ty);
                    } else if map_full > 0.0 {
                        let q = (map_full * 65535.0).round() as u16;
                        builder.set_alpha_u16(tx, ty, [q; MASK_TILE_PIXELS])?;
                    }
                }
                TileState::PartialBinary | TileState::PartialAlpha => {
                    let x0 = tx * MASK_TILE_EDGE;
                    let y0 = ty * MASK_TILE_EDGE;
                    let mut tile = [0u16; MASK_TILE_PIXELS];
                    for ly in 0..vh {
                        for lx in 0..vw {
                            let a = mask.pixel_alpha_f32(x0 + lx, y0 + ly);
                            let out = map_val(a);
                            tile[(ly as usize) * 64 + (lx as usize)] =
                                (out * 65535.0).round().clamp(0.0, 65535.0) as u16;
                        }
                    }
                    builder.set_alpha_u16(tx, ty, tile)?;
                }
            }
        }
    }
    builder.build(budget)
}
