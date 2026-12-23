use libimg_core::{BudgetKind, ImgError, ImgResult, ResourceBudget};
use serde::{Deserialize, Serialize};

use crate::mask::{
    AlphaPrecision, AlphaSlab, BinaryTile, MASK_TILE_EDGE, MASK_TILE_PIXELS, Mask, MaskBuilder,
    RectU32, TileState, row_valid_mask,
};
use crate::mask_ops::{ImageViewF32, ImageViewF32Mut};
use crate::mask_topology::{Connectivity, boundary, halo_expand};
use crate::opchain::CompiledOpChain;

/// Blending mode for `P6` [`blend`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BlendMode {
    Normal,
    Add,
    Multiply,
    Screen,
}

/// Stencil boundary behavior across masked edges (`P7`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StencilMode {
    /// Convolve over full source image and blend `lerp(I, K * I, M)`.
    ReadThrough,
    /// Normalized convolution `(K * (M * I)) / (K * M)` preventing exterior bleed.
    DomainRestricted,
}

/// Context passed to `apply_masked_fn` (`FnMut(SpanCtx, &mut [[f32; 4]])`) per active contiguous span.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpanCtx {
    pub y: u32,
    pub x_start: u32,
    pub len: u32,
    pub tile_tx: u32,
    pub tile_ty: u32,
}

/// Banded signed Euclidean distance field over active region + halo band.
#[derive(Debug, Clone, PartialEq)]
pub struct SignedDistanceField {
    pub dims: (u32, u32),
    pub roi: RectU32,
    pub max_dist: f32,
    /// Row-major `roi.width * roi.height` signed distances (`< 0` inside, `> 0` outside).
    pub distances: Vec<f32>,
}

impl SignedDistanceField {
    /// Query signed distance at `(x, y)` (clamped to `±max_dist` outside `roi`).
    pub fn distance_at(&self, x: u32, y: u32, mask: &Mask) -> f32 {
        if !self.roi.is_empty()
            && x >= self.roi.x
            && x < self.roi.right_saturating()
            && y >= self.roi.y
            && y < self.roi.bottom_saturating()
        {
            let rx = (x - self.roi.x) as usize;
            let ry = (y - self.roi.y) as usize;
            return self.distances[ry * (self.roi.width as usize) + rx];
        }
        if mask.pixel_alpha_u16(x, y) > 0 {
            -self.max_dist
        } else {
            self.max_dist
        }
    }
}

/// Exact 1D squared Euclidean Distance Transform (Felzenszwalb & Huttenlocher 2012) in `f64`
/// so `q^2` remains exact for image dimensions > 4096 px.
fn edt_1d(f: &[f64], out: &mut [f64], v: &mut [usize], z: &mut [f64]) {
    let n = f.len();
    if n == 0 {
        return;
    }
    let mut k = 0usize;
    v[0] = 0;
    z[0] = f64::NEG_INFINITY;
    z[1] = f64::INFINITY;

    for q in 1..n {
        let fq = f[q];
        let q2 = (q as f64) * (q as f64);
        let mut s;
        loop {
            let vk = v[k];
            let vk2 = (vk as f64) * (vk as f64);
            s = ((fq + q2) - (f[vk] + vk2)) / (2.0 * ((q - vk) as f64));
            if s <= z[k] {
                if k == 0 {
                    break;
                }
                k -= 1;
            } else {
                break;
            }
        }
        k += 1;
        v[k] = q;
        z[k] = s;
        z[k + 1] = f64::INFINITY;
    }

    let mut k = 0usize;
    for (q, dst) in out.iter_mut().enumerate() {
        let qf = q as f64;
        while z[k + 1] < qf {
            k += 1;
        }
        let dx = qf - (v[k] as f64);
        *dst = dx * dx + f[v[k]];
    }
}

fn edt_2d_sq(grid: &[f64], width: usize, height: usize) -> Vec<f64> {
    let max_dim = width.max(height).max(1);
    let mut v = vec![0usize; max_dim];
    let mut z = vec![0.0f64; max_dim + 1];
    let mut col_in = vec![0.0f64; height];
    let mut col_out = vec![0.0f64; height];
    let mut tmp = vec![0.0f64; width * height];

    // Vertical pass
    for x in 0..width {
        for y in 0..height {
            col_in[y] = grid[y * width + x];
        }
        edt_1d(&col_in, &mut col_out, &mut v, &mut z);
        for y in 0..height {
            tmp[y * width + x] = col_out[y];
        }
    }

    // Horizontal pass
    let mut out = vec![0.0f64; width * height];
    for y in 0..height {
        let row_off = y * width;
        edt_1d(
            &tmp[row_off..row_off + width],
            &mut out[row_off..row_off + width],
            &mut v,
            &mut z,
        );
    }
    out
}

/// P5: Banded exact Euclidean signed distance field around active mask boundaries.
pub fn signed_distance(
    mask: &Mask,
    max_dist: f32,
    budget: &ResourceBudget,
) -> ImgResult<SignedDistanceField> {
    if !max_dist.is_finite() || max_dist <= 0.0 {
        return Err(ImgError::malformed(
            "signed_distance max_dist must be finite and > 0",
            None,
        ));
    }
    let bnd = boundary(mask, Connectivity::Eight, budget)?;
    if bnd.is_empty() {
        return Ok(SignedDistanceField {
            dims: mask.dims(),
            roi: RectU32::EMPTY,
            max_dist,
            distances: Vec::new(),
        });
    }
    let band_px = (max_dist.ceil() as u32).saturating_add(1);
    let band_mask = halo_expand(&bnd, band_px, band_px, budget)?;
    let roi = band_mask.active_bbox();
    if roi.is_empty() {
        return Ok(SignedDistanceField {
            dims: mask.dims(),
            roi: RectU32::EMPTY,
            max_dist,
            distances: Vec::new(),
        });
    }
    let rw = roi.width as usize;
    let rh = roi.height as usize;
    let pixels = (rw as u64)
        .checked_mul(rh as u64)
        .ok_or_else(|| ImgError::overflow("sdt_roi_pixels", Some(rw as u64), Some(rh as u64)))?;
    let bytes = pixels
        .checked_mul(32)
        .ok_or_else(|| ImgError::overflow("sdt_roi_bytes", Some(pixels), Some(32)))?;
    if bytes > budget.max_live_bytes {
        return Err(ImgError::budget_exceeded(
            BudgetKind::LiveBytes,
            budget.max_live_bytes,
            bytes,
        ));
    }

    const INF: f64 = 1e20;
    let mut seed_out = vec![INF; rw * rh];
    let mut seed_in = vec![INF; rw * rh];
    for ry in 0..rh {
        let gy = roi.y + ry as u32;
        for rx in 0..rw {
            let gx = roi.x + rx as u32;
            let active = mask.pixel_alpha_u16(gx, gy) > 0;
            let idx = ry * rw + rx;
            if active {
                seed_out[idx] = 0.0;
            } else {
                seed_in[idx] = 0.0;
            }
        }
    }

    let d2_out = edt_2d_sq(&seed_out, rw, rh);
    let d2_in = edt_2d_sq(&seed_in, rw, rh);
    let max_d64 = f64::from(max_dist);
    let mut distances = Vec::with_capacity(rw * rh);
    for i in 0..(rw * rh) {
        let sd = if seed_out[i] == 0.0 {
            -(d2_in[i].sqrt().min(max_d64))
        } else {
            d2_out[i].sqrt().min(max_d64)
        };
        distances.push(sd as f32);
    }

    Ok(SignedDistanceField {
        dims: mask.dims(),
        roi,
        max_dist,
        distances,
    })
}

/// P5: Smoothstep feathering allocating `PartialAlpha` strictly on the boundary fringe.
pub fn feather_smoothstep(
    mask: &Mask,
    inner_radius: f32,
    outer_radius: f32,
    budget: &ResourceBudget,
) -> ImgResult<Mask> {
    if !inner_radius.is_finite()
        || !outer_radius.is_finite()
        || inner_radius < 0.0
        || outer_radius < 0.0
    {
        return Err(ImgError::malformed(
            "feather_smoothstep radii must be finite and >= 0",
            None,
        ));
    }
    let max_r = inner_radius.max(outer_radius);
    if max_r <= 0.0 {
        return Ok(mask.clone());
    }
    let sdf = signed_distance(mask, max_r + 1.0, budget)?;
    if sdf.roi.is_empty() {
        return Ok(mask.clone());
    }

    let d0 = -inner_radius;
    let d1 = outer_radius.max(d0 + 1e-4);
    let inv_span = 1.0 / (d1 - d0);

    let bnd = boundary(mask, Connectivity::Eight, budget)?;
    let band_px = (max_r.ceil() as u32).saturating_add(1);
    let fringe = halo_expand(&bnd, band_px, band_px, budget)?;

    let (cols, rows) = mask.grid_dims();
    let precision = mask.alpha_precision();
    let mut builder = MaskBuilder::new(mask.dims(), precision, budget)?;

    for ty in 0..rows {
        let y0 = ty * MASK_TILE_EDGE;
        for tx in 0..cols {
            let x0 = tx * MASK_TILE_EDGE;
            let (vw, vh) = mask.tile_valid_dims(tx, ty);
            if fringe.tile_tag(tx, ty).is_empty() {
                match mask.tile_tag(tx, ty).state() {
                    TileState::Empty => {}
                    TileState::Full => builder.set_full(tx, ty),
                    TileState::PartialBinary => {
                        builder.set_binary(
                            tx,
                            ty,
                            mask.binary_slab()[mask.tile_tag(tx, ty).slab_index()],
                        )?;
                    }
                    TileState::PartialAlpha => match mask.alpha_slab() {
                        AlphaSlab::U8(s) => {
                            builder.set_alpha_u8(tx, ty, s[mask.tile_tag(tx, ty).slab_index()])?;
                        }
                        AlphaSlab::U16(s) => {
                            builder.set_alpha_u16(tx, ty, s[mask.tile_tag(tx, ty).slab_index()])?;
                        }
                    },
                }
                continue;
            }

            match precision {
                AlphaPrecision::U8 => {
                    let mut tile = [0u8; MASK_TILE_PIXELS];
                    for ly in 0..vh {
                        let gy = y0 + ly;
                        for lx in 0..vw {
                            let gx = x0 + lx;
                            let sd = sdf.distance_at(gx, gy, mask);
                            let t = ((sd - d0) * inv_span).clamp(0.0, 1.0);
                            let alpha = 1.0 - t * t * (3.0 - 2.0 * t);
                            tile[(ly as usize) * 64 + (lx as usize)] =
                                (alpha * 255.0).round().clamp(0.0, 255.0) as u8;
                        }
                    }
                    builder.set_alpha_u8(tx, ty, tile)?;
                }
                AlphaPrecision::U16 => {
                    let mut tile = [0u16; MASK_TILE_PIXELS];
                    for ly in 0..vh {
                        let gy = y0 + ly;
                        for lx in 0..vw {
                            let gx = x0 + lx;
                            let sd = sdf.distance_at(gx, gy, mask);
                            let t = ((sd - d0) * inv_span).clamp(0.0, 1.0);
                            let alpha = 1.0 - t * t * (3.0 - 2.0 * t);
                            tile[(ly as usize) * 64 + (lx as usize)] =
                                (alpha * 65535.0).round().clamp(0.0, 65535.0) as u16;
                        }
                    }
                    builder.set_alpha_u16(tx, ty, tile)?;
                }
            }
        }
    }
    builder.build(budget)
}

/// P5: Separable Gaussian feathering allocating `PartialAlpha` strictly on the fringe band.
pub fn feather_gaussian(mask: &Mask, radius: f32, budget: &ResourceBudget) -> ImgResult<Mask> {
    if !radius.is_finite() || radius < 0.0 {
        return Err(ImgError::malformed(
            "feather_gaussian radius must be finite and >= 0",
            None,
        ));
    }
    if radius == 0.0 || mask.is_empty() {
        return Ok(mask.clone());
    }
    let sigma = (radius / 2.0).max(0.5);
    let kernel = gaussian_kernel_1d(sigma);
    let k_rad = ((kernel.len() - 1) / 2) as u32;

    let bnd = boundary(mask, Connectivity::Eight, budget)?;
    let fringe = if bnd.is_empty() {
        return Ok(mask.clone());
    } else {
        halo_expand(&bnd, k_rad, k_rad, budget)?
    };
    let roi = fringe.active_bbox();
    if roi.is_empty() {
        return Ok(mask.clone());
    }

    // Pad ROI by k_rad for exact separable convolution without boundary loss.
    let (w, h) = mask.dims();
    let sx0 = roi.x.saturating_sub(k_rad);
    let sy0 = roi.y.saturating_sub(k_rad);
    let sx1 = roi.right_saturating().saturating_add(k_rad).min(w);
    let sy1 = roi.bottom_saturating().saturating_add(k_rad).min(h);
    let sw = (sx1 - sx0) as usize;
    let sh = (sy1 - sy0) as usize;
    let bytes = (sw as u64)
        .checked_mul(sh as u64)
        .and_then(|p| p.checked_mul(8))
        .ok_or_else(|| ImgError::overflow("feather_roi_bytes", Some(sw as u64), Some(sh as u64)))?;
    if bytes > budget.max_live_bytes {
        return Err(ImgError::budget_exceeded(
            BudgetKind::LiveBytes,
            budget.max_live_bytes,
            bytes,
        ));
    }

    let mut tmp = vec![0.0f32; sw * sh];
    let mut row_src = vec![0.0f32; sw];
    for ry in 0..sh {
        let gy = sy0 + ry as u32;
        for (rx, dst) in row_src.iter_mut().enumerate() {
            *dst = mask.pixel_alpha_f32(sx0 + rx as u32, gy);
        }
        convolve_1d_f32(&row_src, &mut tmp[ry * sw..(ry + 1) * sw], &kernel);
    }

    let mut blurred = vec![0.0f32; sw * sh];
    let mut col_src = vec![0.0f32; sh];
    let mut col_dst = vec![0.0f32; sh];
    for rx in 0..sw {
        for ry in 0..sh {
            col_src[ry] = tmp[ry * sw + rx];
        }
        convolve_1d_f32(&col_src, &mut col_dst, &kernel);
        for ry in 0..sh {
            blurred[ry * sw + rx] = col_dst[ry];
        }
    }

    let (cols, rows) = mask.grid_dims();
    let precision = mask.alpha_precision();
    let mut builder = MaskBuilder::new(mask.dims(), precision, budget)?;
    for ty in 0..rows {
        let y0 = ty * MASK_TILE_EDGE;
        for tx in 0..cols {
            let x0 = tx * MASK_TILE_EDGE;
            let (vw, vh) = mask.tile_valid_dims(tx, ty);
            if fringe.tile_tag(tx, ty).is_empty() {
                match mask.tile_tag(tx, ty).state() {
                    TileState::Empty => {}
                    TileState::Full => builder.set_full(tx, ty),
                    TileState::PartialBinary => {
                        builder.set_binary(
                            tx,
                            ty,
                            mask.binary_slab()[mask.tile_tag(tx, ty).slab_index()],
                        )?;
                    }
                    TileState::PartialAlpha => match mask.alpha_slab() {
                        AlphaSlab::U8(s) => {
                            builder.set_alpha_u8(tx, ty, s[mask.tile_tag(tx, ty).slab_index()])?;
                        }
                        AlphaSlab::U16(s) => {
                            builder.set_alpha_u16(tx, ty, s[mask.tile_tag(tx, ty).slab_index()])?;
                        }
                    },
                }
                continue;
            }
            match precision {
                AlphaPrecision::U8 => {
                    let mut tile = [0u8; MASK_TILE_PIXELS];
                    for ly in 0..vh {
                        let gy = y0 + ly;
                        for lx in 0..vw {
                            let gx = x0 + lx;
                            let a = if gx >= sx0 && gx < sx1 && gy >= sy0 && gy < sy1 {
                                blurred[(gy - sy0) as usize * sw + (gx - sx0) as usize]
                            } else {
                                mask.pixel_alpha_f32(gx, gy)
                            };
                            tile[(ly as usize) * 64 + (lx as usize)] =
                                (a * 255.0).round().clamp(0.0, 255.0) as u8;
                        }
                    }
                    builder.set_alpha_u8(tx, ty, tile)?;
                }
                AlphaPrecision::U16 => {
                    let mut tile = [0u16; MASK_TILE_PIXELS];
                    for ly in 0..vh {
                        let gy = y0 + ly;
                        for lx in 0..vw {
                            let gx = x0 + lx;
                            let a = if gx >= sx0 && gx < sx1 && gy >= sy0 && gy < sy1 {
                                blurred[(gy - sy0) as usize * sw + (gx - sx0) as usize]
                            } else {
                                mask.pixel_alpha_f32(gx, gy)
                            };
                            tile[(ly as usize) * 64 + (lx as usize)] =
                                (a * 65535.0).round().clamp(0.0, 65535.0) as u16;
                        }
                    }
                    builder.set_alpha_u16(tx, ty, tile)?;
                }
            }
        }
    }
    builder.build(budget)
}

/// Build normalized 1D Gaussian kernel with radius `ceil(3 * sigma)`.
pub fn gaussian_kernel_1d(sigma: f32) -> Vec<f32> {
    if !sigma.is_finite() || sigma <= 0.0 {
        return vec![1.0];
    }
    let rad = (sigma * 3.0).ceil().clamp(1.0, 64.0) as i32;
    let mut k = Vec::with_capacity((2 * rad + 1) as usize);
    let denom = 2.0 * sigma * sigma;
    let mut sum = 0.0f32;
    for i in -rad..=rad {
        let x = i as f32;
        let w = (-(x * x) / denom).exp();
        sum += w;
        k.push(w);
    }
    let inv = 1.0 / sum;
    for w in &mut k {
        *w *= inv;
    }
    k
}

fn convolve_1d_f32(src: &[f32], dst: &mut [f32], kernel: &[f32]) {
    let n = src.len();
    let rad = (kernel.len() - 1) / 2;
    for (i, out) in dst.iter_mut().enumerate() {
        let mut acc = 0.0f32;
        for (k_idx, &w) in kernel.iter().enumerate() {
            let offset = (k_idx as isize) - (rad as isize);
            let idx = ((i as isize) + offset).clamp(0, (n as isize) - 1) as usize;
            acc += w * src[idx];
        }
        *out = acc;
    }
}

/// P6: Apply a compiled [`CompiledOpChain`] sequentially over active mask tiles & spans.
pub fn apply_masked(
    view: &mut ImageViewF32Mut<'_>,
    mask: &Mask,
    chain: &CompiledOpChain,
) -> ImgResult<()> {
    verify_view_mask_dims(view.width, view.height, mask)?;
    if mask.is_empty() || chain.is_identity() {
        return Ok(());
    }
    let w = view.width as usize;
    let mut alpha_buf = [0.0f32; 64];
    for (tx, ty, tag) in mask.active_tiles() {
        let (vw, vh) = mask.tile_valid_dims(tx, ty);
        let x0 = tx * MASK_TILE_EDGE;
        let y0 = ty * MASK_TILE_EDGE;
        match tag.state() {
            TileState::Empty => {}
            TileState::Full => {
                for ly in 0..vh {
                    let gy = y0 + ly;
                    let start = (gy as usize) * w + (x0 as usize);
                    chain.eval_span_inplace(gy, x0, &mut view.pixels[start..start + vw as usize]);
                }
            }
            TileState::PartialBinary => {
                let bin = &mask.binary_slab()[tag.slab_index()];
                let row_mask = row_valid_mask(vw);
                for ly in 0..vh {
                    let gy = y0 + ly;
                    let mut word = bin.rows[ly as usize] & row_mask;
                    while word != 0 {
                        let rx = word.trailing_zeros();
                        let len = (word >> rx).trailing_ones();
                        let gx = x0 + rx;
                        let start = (gy as usize) * w + (gx as usize);
                        chain.eval_span_inplace(
                            gy,
                            gx,
                            &mut view.pixels[start..start + len as usize],
                        );
                        let clear = if len >= 64 {
                            u64::MAX
                        } else {
                            ((1u64 << len) - 1) << rx
                        };
                        word &= !clear;
                    }
                }
            }
            TileState::PartialAlpha => {
                let sidx = tag.slab_index();
                for ly in 0..vh {
                    let gy = y0 + ly;
                    let start = (gy as usize) * w + (x0 as usize);
                    match mask.alpha_slab() {
                        AlphaSlab::U8(slab) => {
                            let row =
                                &slab[sidx][(ly as usize) * 64..(ly as usize) * 64 + (vw as usize)];
                            for (i, &a) in row.iter().enumerate() {
                                alpha_buf[i] = f32::from(a) * (1.0 / 255.0);
                            }
                        }
                        AlphaSlab::U16(slab) => {
                            let row =
                                &slab[sidx][(ly as usize) * 64..(ly as usize) * 64 + (vw as usize)];
                            for (i, &a) in row.iter().enumerate() {
                                alpha_buf[i] = f32::from(a) * (1.0 / 65535.0);
                            }
                        }
                    }
                    chain.eval_span_masked_alpha(
                        gy,
                        x0,
                        &mut view.pixels[start..start + vw as usize],
                        &alpha_buf[..vw as usize],
                    );
                }
            }
        }
    }
    Ok(())
}

/// P6: Apply a native Rust span closure (`zero mini-DSL`) strictly over active mask spans,
/// with automatic `PartialAlpha` exact-endpoint FMA blending.
pub fn apply_masked_fn(
    view: &mut ImageViewF32Mut<'_>,
    mask: &Mask,
    mut span_fn: impl FnMut(SpanCtx, &mut [[f32; 4]]),
) -> ImgResult<()> {
    verify_view_mask_dims(view.width, view.height, mask)?;
    if mask.is_empty() {
        return Ok(());
    }
    let w = view.width as usize;
    let mut orig_buf = [[0.0f32; 4]; 64];
    let mut alpha_buf = [0.0f32; 64];
    for (tx, ty, tag) in mask.active_tiles() {
        let (vw, vh) = mask.tile_valid_dims(tx, ty);
        let x0 = tx * MASK_TILE_EDGE;
        let y0 = ty * MASK_TILE_EDGE;
        match tag.state() {
            TileState::Empty => {}
            TileState::Full => {
                for ly in 0..vh {
                    let gy = y0 + ly;
                    let start = (gy as usize) * w + (x0 as usize);
                    let ctx = SpanCtx {
                        y: gy,
                        x_start: x0,
                        len: vw,
                        tile_tx: tx,
                        tile_ty: ty,
                    };
                    span_fn(ctx, &mut view.pixels[start..start + vw as usize]);
                }
            }
            TileState::PartialBinary => {
                let bin = &mask.binary_slab()[tag.slab_index()];
                let row_mask = row_valid_mask(vw);
                for ly in 0..vh {
                    let gy = y0 + ly;
                    let mut word = bin.rows[ly as usize] & row_mask;
                    while word != 0 {
                        let rx = word.trailing_zeros();
                        let len = (word >> rx).trailing_ones();
                        let gx = x0 + rx;
                        let start = (gy as usize) * w + (gx as usize);
                        let ctx = SpanCtx {
                            y: gy,
                            x_start: gx,
                            len,
                            tile_tx: tx,
                            tile_ty: ty,
                        };
                        span_fn(ctx, &mut view.pixels[start..start + len as usize]);
                        let clear = if len >= 64 {
                            u64::MAX
                        } else {
                            ((1u64 << len) - 1) << rx
                        };
                        word &= !clear;
                    }
                }
            }
            TileState::PartialAlpha => {
                let sidx = tag.slab_index();
                let vw_us = vw as usize;
                for ly in 0..vh {
                    let gy = y0 + ly;
                    let start = (gy as usize) * w + (x0 as usize);
                    match mask.alpha_slab() {
                        AlphaSlab::U8(slab) => {
                            let row = &slab[sidx][(ly as usize) * 64..(ly as usize) * 64 + vw_us];
                            for (i, &a) in row.iter().enumerate() {
                                alpha_buf[i] = f32::from(a) * (1.0 / 255.0);
                            }
                        }
                        AlphaSlab::U16(slab) => {
                            let row = &slab[sidx][(ly as usize) * 64..(ly as usize) * 64 + vw_us];
                            for (i, &a) in row.iter().enumerate() {
                                alpha_buf[i] = f32::from(a) * (1.0 / 65535.0);
                            }
                        }
                    }
                    let span = &mut view.pixels[start..start + vw_us];
                    orig_buf[..vw_us].copy_from_slice(span);
                    let ctx = SpanCtx {
                        y: gy,
                        x_start: x0,
                        len: vw,
                        tile_tx: tx,
                        tile_ty: ty,
                    };
                    span_fn(ctx, span);
                    for i in 0..vw_us {
                        let a = alpha_buf[i];
                        if a <= 0.0 {
                            span[i] = orig_buf[i];
                        } else if a < 1.0 {
                            for c in 0..4 {
                                span[i][c] = a.mul_add(span[i][c] - orig_buf[i][c], orig_buf[i][c]);
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// P6: Blend `src` onto `dst` strictly over active mask tiles.
pub fn blend(
    dst: &mut ImageViewF32Mut<'_>,
    src: &ImageViewF32<'_>,
    mask: &Mask,
    mode: BlendMode,
) -> ImgResult<()> {
    verify_view_mask_dims(dst.width, dst.height, mask)?;
    verify_view_mask_dims(src.width, src.height, mask)?;
    if mask.is_empty() {
        return Ok(());
    }
    let w = dst.width as usize;
    apply_masked_fn(dst, mask, |ctx, span| {
        let base = (ctx.y as usize) * w + (ctx.x_start as usize);
        let src_span = &src.pixels[base..base + span.len()];
        for (d, &s) in span.iter_mut().zip(src_span.iter()) {
            match mode {
                BlendMode::Normal => *d = s,
                BlendMode::Add => {
                    for c in 0..4 {
                        d[c] += s[c];
                    }
                }
                BlendMode::Multiply => {
                    for c in 0..4 {
                        d[c] *= s[c];
                    }
                }
                BlendMode::Screen => {
                    for c in 0..4 {
                        d[c] = 1.0 - (1.0 - d[c]) * (1.0 - s[c]);
                    }
                }
            }
        }
    })
}

/// P7: Separable masked 2D convolution (`StencilMode::ReadThrough | DomainRestricted`).
pub fn convolve(
    src: &ImageViewF32<'_>,
    dst: &mut ImageViewF32Mut<'_>,
    mask: &Mask,
    kernel_x: &[f32],
    kernel_y: &[f32],
    mode: StencilMode,
) -> ImgResult<()> {
    convolve_core(src, dst, mask, kernel_x, kernel_y, mode, true)
}

fn convolve_core(
    src: &ImageViewF32<'_>,
    dst: &mut ImageViewF32Mut<'_>,
    mask: &Mask,
    kernel_x: &[f32],
    kernel_y: &[f32],
    mode: StencilMode,
    blend_output: bool,
) -> ImgResult<()> {
    verify_view_mask_dims(src.width, src.height, mask)?;
    verify_view_mask_dims(dst.width, dst.height, mask)?;
    if kernel_x.is_empty()
        || kernel_x.len().is_multiple_of(2)
        || kernel_y.is_empty()
        || kernel_y.len().is_multiple_of(2)
    {
        return Err(ImgError::malformed(
            "separable convolution kernels must have odd non-zero lengths",
            None,
        ));
    }
    for &k in kernel_x.iter().chain(kernel_y.iter()) {
        if !k.is_finite() {
            return Err(ImgError::malformed(
                "convolution kernel contains non-finite value",
                None,
            ));
        }
    }

    dst.pixels.copy_from_slice(src.pixels);
    if mask.is_empty() {
        return Ok(());
    }

    let rx = (kernel_x.len() - 1) / 2;
    let ry = (kernel_y.len() - 1) / 2;
    let w = src.width as isize;
    let h = src.height as isize;
    let (cols, rows) = mask.grid_dims();

    let mut h_num: Vec<[f32; 4]> = Vec::new();
    let mut h_den: Vec<f32> = Vec::new();

    for ty in 0..rows {
        let (_, vh) = mask.tile_valid_dims(0, ty);
        let y0 = ty * MASK_TILE_EDGE;
        let sy0 = y0.saturating_sub(ry as u32);
        let sy1 = (y0 + vh).saturating_add(ry as u32).min(src.height);
        let bh = (sy1 - sy0) as usize;

        let mut tx = 0u32;
        while tx < cols {
            if !mask.tile_tag(tx, ty).is_active() {
                tx += 1;
                continue;
            }
            let tx_start = tx;
            while tx < cols && mask.tile_tag(tx, ty).is_active() {
                tx += 1;
            }
            let tx_end = tx;

            let ax0 = tx_start * MASK_TILE_EDGE;
            let (vw_last, _) = mask.tile_valid_dims(tx_end - 1, ty);
            let ax1 = ((tx_end - 1) * MASK_TILE_EDGE + vw_last).min(src.width);
            let bw = (ax1 - ax0) as usize;
            let buf_len = bw * bh;

            h_num.resize(buf_len, [0.0; 4]);
            if matches!(mode, StencilMode::DomainRestricted) {
                h_den.resize(buf_len, 0.0);
            }

            // Separable horizontal pass across the active tile run + vertical halo apron.
            for sy in sy0..sy1 {
                let src_row_off = (sy as usize) * (src.width as usize);
                let dst_row_off = ((sy - sy0) as usize) * bw;
                for lx in 0..bw {
                    let gx = ax0 + (lx as u32);
                    let mut acc = [0.0f32; 4];
                    let mut wsum = 0.0f32;
                    match mode {
                        StencilMode::ReadThrough => {
                            for (kx_i, &wx) in kernel_x.iter().enumerate() {
                                let sx = ((gx as isize) + (kx_i as isize) - (rx as isize))
                                    .clamp(0, w - 1)
                                    as usize;
                                let px = src.pixels[src_row_off + sx];
                                for c in 0..4 {
                                    acc[c] += wx * px[c];
                                }
                            }
                        }
                        StencilMode::DomainRestricted => {
                            for (kx_i, &wx) in kernel_x.iter().enumerate() {
                                let sx = ((gx as isize) + (kx_i as isize) - (rx as isize))
                                    .clamp(0, w - 1)
                                    as u32;
                                let sm = mask.pixel_alpha_f32(sx, sy);
                                let eff_w = wx * sm;
                                if eff_w != 0.0 {
                                    let px = src.pixels[src_row_off + (sx as usize)];
                                    for c in 0..4 {
                                        acc[c] += eff_w * px[c];
                                    }
                                    wsum += eff_w;
                                }
                            }
                            h_den[dst_row_off + lx] = wsum;
                        }
                    }
                    h_num[dst_row_off + lx] = acc;
                }
            }

            // Separable vertical pass over active pixels inside [tx_start..tx_end].
            for atx in tx_start..tx_end {
                let (vw, _) = mask.tile_valid_dims(atx, ty);
                let tile_x0 = atx * MASK_TILE_EDGE;
                for ly in 0..vh {
                    let gy = y0 + ly;
                    for lx in 0..vw {
                        let gx = tile_x0 + lx;
                        let m = mask.pixel_alpha_f32(gx, gy);
                        if m <= 0.0 {
                            continue;
                        }
                        let hx = (gx - ax0) as usize;
                        let mut acc = [0.0f32; 4];
                        let mut wsum = 0.0f32;
                        for (ky_i, &wy) in kernel_y.iter().enumerate() {
                            let sy = ((gy as isize) + (ky_i as isize) - (ry as isize))
                                .clamp(0, h - 1) as u32;
                            let h_idx = ((sy - sy0) as usize) * bw + hx;
                            let hpx = h_num[h_idx];
                            for c in 0..4 {
                                acc[c] += wy * hpx[c];
                            }
                            if matches!(mode, StencilMode::DomainRestricted) {
                                wsum += wy * h_den[h_idx];
                            }
                        }

                        let idx = (gy as usize) * (src.width as usize) + (gx as usize);
                        let orig = src.pixels[idx];
                        let filtered = if matches!(mode, StencilMode::DomainRestricted) {
                            if wsum.abs() > 1e-7 {
                                let inv = 1.0 / wsum;
                                [acc[0] * inv, acc[1] * inv, acc[2] * inv, acc[3] * inv]
                            } else {
                                orig
                            }
                        } else {
                            acc
                        };

                        if !blend_output || m >= 1.0 {
                            dst.pixels[idx] = filtered;
                        } else {
                            for c in 0..4 {
                                dst.pixels[idx][c] = m.mul_add(filtered[c] - orig[c], orig[c]);
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// P7: Masked Gaussian blur using `gaussian_kernel_1d(sigma)`.
pub fn gaussian_blur(
    src: &ImageViewF32<'_>,
    dst: &mut ImageViewF32Mut<'_>,
    mask: &Mask,
    sigma: f32,
    mode: StencilMode,
) -> ImgResult<()> {
    if !sigma.is_finite() || sigma < 0.0 {
        return Err(ImgError::malformed(
            "gaussian_blur sigma must be finite and >= 0",
            None,
        ));
    }
    if sigma == 0.0 {
        verify_view_mask_dims(src.width, src.height, mask)?;
        verify_view_mask_dims(dst.width, dst.height, mask)?;
        dst.pixels.copy_from_slice(src.pixels);
        return Ok(());
    }
    let k = gaussian_kernel_1d(sigma);
    convolve(src, dst, mask, &k, &k, mode)
}

/// P7: Masked unsharp mask (`src + amount * (src - raw_blur)` when `|src - raw_blur| >= threshold`),
/// applying mask feathering `m` once at the output blend.
pub fn unsharp(
    src: &ImageViewF32<'_>,
    dst: &mut ImageViewF32Mut<'_>,
    mask: &Mask,
    sigma: f32,
    amount: f32,
    threshold: f32,
    mode: StencilMode,
) -> ImgResult<()> {
    if !sigma.is_finite() || sigma < 0.0 {
        return Err(ImgError::malformed(
            "unsharp sigma must be finite and >= 0",
            None,
        ));
    }
    if !amount.is_finite() || !threshold.is_finite() || threshold < 0.0 {
        return Err(ImgError::malformed(
            "unsharp parameters must be finite with threshold >= 0",
            None,
        ));
    }
    verify_view_mask_dims(src.width, src.height, mask)?;
    verify_view_mask_dims(dst.width, dst.height, mask)?;
    if mask.is_empty() || amount == 0.0 || sigma == 0.0 {
        dst.pixels.copy_from_slice(src.pixels);
        return Ok(());
    }
    let k = gaussian_kernel_1d(sigma);
    // Compute unblended raw blur at active pixels so threshold/amount & alpha are applied once.
    convolve_core(src, dst, mask, &k, &k, mode, false)?;
    let w = src.width as usize;
    for (tx, ty, _tag) in mask.active_tiles() {
        let (vw, vh) = mask.tile_valid_dims(tx, ty);
        let x0 = tx * MASK_TILE_EDGE;
        let y0 = ty * MASK_TILE_EDGE;
        for ly in 0..vh {
            let gy = y0 + ly;
            for lx in 0..vw {
                let gx = x0 + lx;
                let m = mask.pixel_alpha_f32(gx, gy);
                if m <= 0.0 {
                    continue;
                }
                let idx = (gy as usize) * w + (gx as usize);
                let orig = src.pixels[idx];
                let raw_blur = dst.pixels[idx];
                let mut sharpened = orig;
                for c in 0..3 {
                    let diff = orig[c] - raw_blur[c];
                    if diff.abs() >= threshold {
                        sharpened[c] = orig[c] + amount * diff;
                    }
                }
                if m >= 1.0 {
                    dst.pixels[idx] = sharpened;
                } else {
                    for c in 0..4 {
                        dst.pixels[idx][c] = m.mul_add(sharpened[c] - orig[c], orig[c]);
                    }
                }
            }
        }
    }
    Ok(())
}

/// P8: Exact count of active (`alpha > 0`) pixels using `Full` area + `popcnt` on partials.
pub fn active_area(mask: &Mask) -> u64 {
    let mut area = 0u64;
    for (tx, ty, tag) in mask.active_tiles() {
        let (vw, vh) = mask.tile_valid_dims(tx, ty);
        match tag.state() {
            TileState::Empty => {}
            TileState::Full => {
                area += u64::from(vw) * u64::from(vh);
            }
            TileState::PartialBinary => {
                area += u64::from(mask.binary_slab()[tag.slab_index()].popcnt_bounded(vw, vh));
            }
            TileState::PartialAlpha => {
                let sidx = tag.slab_index();
                match mask.alpha_slab() {
                    AlphaSlab::U8(slab) => {
                        for ly in 0..(vh as usize) {
                            let row = &slab[sidx][ly * 64..ly * 64 + vw as usize];
                            area += row.iter().filter(|&&v| v > 0).count() as u64;
                        }
                    }
                    AlphaSlab::U16(slab) => {
                        for ly in 0..(vh as usize) {
                            let row = &slab[sidx][ly * 64..ly * 64 + vw as usize];
                            area += row.iter().filter(|&&v| v > 0).count() as u64;
                        }
                    }
                }
            }
        }
    }
    area
}

/// P8: Deterministic mask-weighted sum across active pixels.
pub fn sum(view: &ImageViewF32<'_>, mask: &Mask) -> ImgResult<[f64; 4]> {
    verify_view_mask_dims(view.width, view.height, mask)?;
    let mut acc = [0.0f64; 4];
    let w = view.width as usize;
    for (tx, ty, tag) in mask.active_tiles() {
        let (vw, vh) = mask.tile_valid_dims(tx, ty);
        let x0 = tx * MASK_TILE_EDGE;
        let y0 = ty * MASK_TILE_EDGE;
        match tag.state() {
            TileState::Empty => {}
            TileState::Full => {
                for ly in 0..vh {
                    let row_start = ((y0 + ly) as usize) * w + (x0 as usize);
                    for px in &view.pixels[row_start..row_start + vw as usize] {
                        for c in 0..4 {
                            acc[c] += f64::from(px[c]);
                        }
                    }
                }
            }
            TileState::PartialBinary | TileState::PartialAlpha => {
                for ly in 0..vh {
                    let gy = y0 + ly;
                    let row_start = (gy as usize) * w + (x0 as usize);
                    for lx in 0..vw {
                        let a = mask.pixel_alpha_f32(x0 + lx, gy);
                        if a > 0.0 {
                            let wf = f64::from(a);
                            let px = view.pixels[row_start + lx as usize];
                            for c in 0..4 {
                                acc[c] += wf * f64::from(px[c]);
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(acc)
}

/// P8: Deterministic weighted-Welford `(mean, variance)` across active pixels.
pub fn mean_var(view: &ImageViewF32<'_>, mask: &Mask) -> ImgResult<([f64; 4], [f64; 4])> {
    verify_view_mask_dims(view.width, view.height, mask)?;
    let mut w_sum = 0.0f64;
    let mut mean = [0.0f64; 4];
    let mut m2 = [0.0f64; 4];
    let w = view.width as usize;

    for (tx, ty, tag) in mask.active_tiles() {
        let (vw, vh) = mask.tile_valid_dims(tx, ty);
        let x0 = tx * MASK_TILE_EDGE;
        let y0 = ty * MASK_TILE_EDGE;
        let _ = tag;
        for ly in 0..vh {
            let gy = y0 + ly;
            let row_start = (gy as usize) * w + (x0 as usize);
            for lx in 0..vw {
                let a = f64::from(mask.pixel_alpha_f32(x0 + lx, gy));
                if a <= 0.0 {
                    continue;
                }
                let px = view.pixels[row_start + lx as usize];
                w_sum += a;
                let ratio = a / w_sum;
                for c in 0..4 {
                    let x = f64::from(px[c]);
                    let delta = x - mean[c];
                    mean[c] += ratio * delta;
                    let delta2 = x - mean[c];
                    m2[c] += a * delta * delta2;
                }
            }
        }
    }

    let var = if w_sum > 0.0 {
        [m2[0] / w_sum, m2[1] / w_sum, m2[2] / w_sum, m2[3] / w_sum]
    } else {
        [0.0; 4]
    };
    Ok((mean, var))
}

/// P8: Per-channel `(min, max)` over active (`alpha > 0`) pixels (`None` if mask is empty).
pub fn min_max(view: &ImageViewF32<'_>, mask: &Mask) -> ImgResult<Option<([f32; 4], [f32; 4])>> {
    verify_view_mask_dims(view.width, view.height, mask)?;
    if mask.is_empty() {
        return Ok(None);
    }
    let mut min_v = [f32::INFINITY; 4];
    let mut max_v = [f32::NEG_INFINITY; 4];
    let mut any = false;
    let w = view.width as usize;

    for (tx, ty, _tag) in mask.active_tiles() {
        let (vw, vh) = mask.tile_valid_dims(tx, ty);
        let x0 = tx * MASK_TILE_EDGE;
        let y0 = ty * MASK_TILE_EDGE;
        for ly in 0..vh {
            let gy = y0 + ly;
            let row_start = (gy as usize) * w + (x0 as usize);
            for lx in 0..vw {
                if mask.pixel_alpha_u16(x0 + lx, gy) > 0 {
                    any = true;
                    let px = view.pixels[row_start + lx as usize];
                    for c in 0..4 {
                        min_v[c] = min_v[c].min(px[c]);
                        max_v[c] = max_v[c].max(px[c]);
                    }
                }
            }
        }
    }
    if any {
        Ok(Some((min_v, max_v)))
    } else {
        Ok(None)
    }
}

/// P8: Mask-weighted histogram for `channel` (`0..4`) over `[min_val, max_val]`.
pub fn histogram(
    view: &ImageViewF32<'_>,
    mask: &Mask,
    channel: usize,
    bins: usize,
    min_val: f32,
    max_val: f32,
) -> ImgResult<Vec<f64>> {
    verify_view_mask_dims(view.width, view.height, mask)?;
    if channel >= 4
        || bins == 0
        || !min_val.is_finite()
        || !max_val.is_finite()
        || max_val <= min_val
    {
        return Err(ImgError::malformed(
            "invalid histogram parameters (channel < 4, bins > 0, min < max)",
            None,
        ));
    }
    let mut hist = vec![0.0f64; bins];
    if mask.is_empty() {
        return Ok(hist);
    }
    let scale = (bins as f32) / (max_val - min_val);
    let w = view.width as usize;

    for (tx, ty, _tag) in mask.active_tiles() {
        let (vw, vh) = mask.tile_valid_dims(tx, ty);
        let x0 = tx * MASK_TILE_EDGE;
        let y0 = ty * MASK_TILE_EDGE;
        for ly in 0..vh {
            let gy = y0 + ly;
            let row_start = (gy as usize) * w + (x0 as usize);
            for lx in 0..vw {
                let a = mask.pixel_alpha_f32(x0 + lx, gy);
                if a <= 0.0 {
                    continue;
                }
                let v = view.pixels[row_start + lx as usize][channel];
                let norm = ((v - min_val) * scale).floor();
                let bin = (norm as isize).clamp(0, (bins as isize) - 1) as usize;
                hist[bin] += f64::from(a);
            }
        }
    }
    Ok(hist)
}

/// P9: Crop mask to `rect` (`width > 0 && height > 0`).
pub fn crop(mask: &Mask, rect: RectU32, budget: &ResourceBudget) -> ImgResult<Mask> {
    if rect.is_empty() {
        return Err(ImgError::malformed(
            "crop rectangle must have non-zero width and height",
            None,
        ));
    }
    let clamped = rect.clamp_to(mask.width(), mask.height());
    if clamped.is_empty() {
        return Err(ImgError::malformed(
            "crop rectangle lies outside mask bounds",
            None,
        ));
    }
    let mut builder = MaskBuilder::new(
        (clamped.width, clamped.height),
        mask.alpha_precision(),
        budget,
    )?;
    let is_tile_aligned =
        clamped.x.is_multiple_of(MASK_TILE_EDGE) && clamped.y.is_multiple_of(MASK_TILE_EDGE);
    let (cols, rows) = builder.grid;
    if is_tile_aligned {
        let base_tx = clamped.x / MASK_TILE_EDGE;
        let base_ty = clamped.y / MASK_TILE_EDGE;
        for ty in 0..rows {
            for tx in 0..cols {
                let tag = mask.tile_tag(base_tx + tx, base_ty + ty);
                copy_tile_into(&mut builder, mask, tag, tx, ty)?;
            }
        }
        return builder.build(budget);
    }

    let overlap = clamped.intersect(mask.active_bbox());
    if overlap.is_empty() {
        return builder.build(budget);
    }
    for gy in overlap.y..overlap.bottom_saturating() {
        for gx in overlap.x..overlap.right_saturating() {
            let a = mask.pixel_alpha_u16(gx, gy);
            if a > 0 {
                builder.set_pixel_alpha_u16(gx - clamped.x, gy - clamped.y, a)?;
            }
        }
    }
    builder.build(budget)
}

/// P9: Translate mask by signed `(dx, dy)` within original dimensions (clipping outside bounds).
pub fn translate(mask: &Mask, dx: i32, dy: i32, budget: &ResourceBudget) -> ImgResult<Mask> {
    let mut builder = MaskBuilder::new(mask.dims(), mask.alpha_precision(), budget)?;
    if mask.is_empty() {
        return builder.build(budget);
    }
    let bbox = mask.active_bbox();
    let (w, h) = (i64::from(mask.width()), i64::from(mask.height()));
    for gy in bbox.y..bbox.bottom_saturating() {
        let ny = i64::from(gy) + i64::from(dy);
        if ny < 0 || ny >= h {
            continue;
        }
        for gx in bbox.x..bbox.right_saturating() {
            let nx = i64::from(gx) + i64::from(dx);
            if nx < 0 || nx >= w {
                continue;
            }
            let a = mask.pixel_alpha_u16(gx, gy);
            if a > 0 {
                builder.set_pixel_alpha_u16(nx as u32, ny as u32, a)?;
            }
        }
    }
    builder.build(budget)
}

/// P9: Flip mask horizontally.
pub fn flip_h(mask: &Mask, budget: &ResourceBudget) -> ImgResult<Mask> {
    let mut builder = MaskBuilder::new(mask.dims(), mask.alpha_precision(), budget)?;
    let w = mask.width();
    let bbox = mask.active_bbox();
    if bbox.is_empty() {
        return builder.build(budget);
    }
    for gy in bbox.y..bbox.bottom_saturating() {
        for gx in bbox.x..bbox.right_saturating() {
            let a = mask.pixel_alpha_u16(gx, gy);
            if a > 0 {
                builder.set_pixel_alpha_u16(w - 1 - gx, gy, a)?;
            }
        }
    }
    builder.build(budget)
}

/// P9: Flip mask vertically.
pub fn flip_v(mask: &Mask, budget: &ResourceBudget) -> ImgResult<Mask> {
    let mut builder = MaskBuilder::new(mask.dims(), mask.alpha_precision(), budget)?;
    let h = mask.height();
    let bbox = mask.active_bbox();
    if bbox.is_empty() {
        return builder.build(budget);
    }
    for gy in bbox.y..bbox.bottom_saturating() {
        for gx in bbox.x..bbox.right_saturating() {
            let a = mask.pixel_alpha_u16(gx, gy);
            if a > 0 {
                builder.set_pixel_alpha_u16(gx, h - 1 - gy, a)?;
            }
        }
    }
    builder.build(budget)
}

/// P9: Rotate mask clockwise by `quarter_turns * 90` degrees.
pub fn rotate90(mask: &Mask, quarter_turns: u32, budget: &ResourceBudget) -> ImgResult<Mask> {
    let turns = quarter_turns % 4;
    if turns == 0 {
        return Ok(mask.clone());
    }
    let (w, h) = mask.dims();
    let out_dims = if turns % 2 == 1 { (h, w) } else { (w, h) };
    let mut builder = MaskBuilder::new(out_dims, mask.alpha_precision(), budget)?;
    let bbox = mask.active_bbox();
    if bbox.is_empty() {
        return builder.build(budget);
    }
    for gy in bbox.y..bbox.bottom_saturating() {
        for gx in bbox.x..bbox.right_saturating() {
            let a = mask.pixel_alpha_u16(gx, gy);
            if a > 0 {
                let (nx, ny) = match turns {
                    1 => (h - 1 - gy, gx),
                    2 => (w - 1 - gx, h - 1 - gy),
                    3 => (gy, w - 1 - gx),
                    _ => unreachable!(),
                };
                builder.set_pixel_alpha_u16(nx, ny, a)?;
            }
        }
    }
    builder.build(budget)
}

/// Single mip level entry summarizing a `64x64` tile block (`P9`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MaskPyramidTile {
    pub any_active: bool,
    pub all_active: bool,
    pub mean_alpha_u8: u8,
}

/// Multi-level tile summary pyramid (`levels = 1..Z`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MaskPyramidLevel {
    pub dims: (u32, u32),
    pub grid: (u32, u32),
    pub tiles: Vec<MaskPyramidTile>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MaskPyramid {
    pub levels: Vec<MaskPyramidLevel>,
}

/// P9: Build `levels` hierarchical tile summary pyramid `{ any_active, all_active, mean_alpha_u8 }`.
pub fn mask_pyramid(mask: &Mask, levels: u32, budget: &ResourceBudget) -> ImgResult<MaskPyramid> {
    budget.validate()?;
    if levels == 0 {
        return Ok(MaskPyramid { levels: Vec::new() });
    }
    let (cols, rows) = mask.grid_dims();
    let mut level0_tiles = Vec::with_capacity((cols as usize) * (rows as usize));
    for ty in 0..rows {
        for tx in 0..cols {
            let (vw, vh) = mask.tile_valid_dims(tx, ty);
            let total_px = u64::from(vw) * u64::from(vh);
            let tag = mask.tile_tag(tx, ty);
            let entry = match tag.state() {
                TileState::Empty => MaskPyramidTile {
                    any_active: false,
                    all_active: false,
                    mean_alpha_u8: 0,
                },
                TileState::Full => MaskPyramidTile {
                    any_active: true,
                    all_active: true,
                    mean_alpha_u8: u8::MAX,
                },
                TileState::PartialBinary => {
                    let pop =
                        u64::from(mask.binary_slab()[tag.slab_index()].popcnt_bounded(vw, vh));
                    let mean = ((pop * 255) / total_px.max(1)).min(255) as u8;
                    MaskPyramidTile {
                        any_active: pop > 0,
                        all_active: pop == total_px,
                        mean_alpha_u8: mean,
                    }
                }
                TileState::PartialAlpha => {
                    let sidx = tag.slab_index();
                    let mut sum_u64 = 0u64;
                    let mut any = false;
                    let mut all = true;
                    match mask.alpha_slab() {
                        AlphaSlab::U8(slab) => {
                            for ly in 0..(vh as usize) {
                                for &v in &slab[sidx][ly * 64..ly * 64 + vw as usize] {
                                    if v > 0 {
                                        any = true;
                                    } else {
                                        all = false;
                                    }
                                    sum_u64 += u64::from(v);
                                }
                            }
                            MaskPyramidTile {
                                any_active: any,
                                all_active: all,
                                mean_alpha_u8: (sum_u64 / total_px.max(1)).min(255) as u8,
                            }
                        }
                        AlphaSlab::U16(slab) => {
                            for ly in 0..(vh as usize) {
                                for &v in &slab[sidx][ly * 64..ly * 64 + vw as usize] {
                                    if v > 0 {
                                        any = true;
                                    } else {
                                        all = false;
                                    }
                                    sum_u64 += u64::from(v >> 8);
                                }
                            }
                            MaskPyramidTile {
                                any_active: any,
                                all_active: all,
                                mean_alpha_u8: (sum_u64 / total_px.max(1)).min(255) as u8,
                            }
                        }
                    }
                }
            };
            level0_tiles.push(entry);
        }
    }

    let mut out_levels = Vec::with_capacity(levels as usize);
    out_levels.push(MaskPyramidLevel {
        dims: mask.dims(),
        grid: (cols, rows),
        tiles: level0_tiles,
    });

    for _ in 1..levels {
        let prev = out_levels.last().expect("level 0 pushed");
        if prev.grid == (1, 1) {
            break;
        }
        let next_w = prev.dims.0.div_ceil(2).max(1);
        let next_h = prev.dims.1.div_ceil(2).max(1);
        let next_cols = prev.grid.0.div_ceil(2);
        let next_rows = prev.grid.1.div_ceil(2);
        let mut next_tiles = Vec::with_capacity((next_cols as usize) * (next_rows as usize));
        for ty in 0..next_rows {
            for tx in 0..next_cols {
                let mut any = false;
                let mut all = true;
                let mut sum_mean = 0u32;
                let mut count = 0u32;
                for dy in 0..2 {
                    let sy = ty * 2 + dy;
                    if sy >= prev.grid.1 {
                        continue;
                    }
                    for dx in 0..2 {
                        let sx = tx * 2 + dx;
                        if sx >= prev.grid.0 {
                            continue;
                        }
                        let child =
                            prev.tiles[(sy as usize) * (prev.grid.0 as usize) + (sx as usize)];
                        any |= child.any_active;
                        all &= child.all_active;
                        sum_mean += u32::from(child.mean_alpha_u8);
                        count += 1;
                    }
                }
                next_tiles.push(MaskPyramidTile {
                    any_active: any,
                    all_active: all && count > 0,
                    mean_alpha_u8: (sum_mean / count.max(1)).min(255) as u8,
                });
            }
        }
        out_levels.push(MaskPyramidLevel {
            dims: (next_w, next_h),
            grid: (next_cols, next_rows),
            tiles: next_tiles,
        });
    }

    Ok(MaskPyramid { levels: out_levels })
}

fn copy_tile_into(
    builder: &mut MaskBuilder,
    src: &Mask,
    tag: crate::mask::TileTag,
    tx: u32,
    ty: u32,
) -> ImgResult<()> {
    match tag.state() {
        TileState::Empty => {}
        TileState::Full => builder.set_full(tx, ty),
        TileState::PartialBinary => {
            builder.set_binary(tx, ty, src.binary_slab()[tag.slab_index()])?;
        }
        TileState::PartialAlpha => match src.alpha_slab() {
            AlphaSlab::U8(s) => builder.set_alpha_u8(tx, ty, s[tag.slab_index()])?,
            AlphaSlab::U16(s) => builder.set_alpha_u16(tx, ty, s[tag.slab_index()])?,
        },
    }
    Ok(())
}

fn verify_view_mask_dims(width: u32, height: u32, mask: &Mask) -> ImgResult<()> {
    if (width, height) != mask.dims() {
        return Err(ImgError::malformed(
            format!(
                "image view dims ({width}x{height}) do not match mask dims ({}x{})",
                mask.width(),
                mask.height()
            ),
            None,
        ));
    }
    Ok(())
}

// Keep unused import check clean when BinaryTile is used via MaskBuilder.
const _: BinaryTile = BinaryTile::EMPTY;
