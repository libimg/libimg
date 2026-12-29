use libimg_core::{ImgError, ImgResult};
use serde::{Deserialize, Serialize};

use crate::{OpKind, check_rgba_slice, checked_pixel_count};

/// Boundary sampling policy for spatial neighborhood operators.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BorderMode {
    /// Clamp out-of-bounds coordinates to `[0, len - 1]`.
    #[default]
    Clamp,
    /// Return `[0.0; 4]` outside image bounds.
    Zero,
    /// Mirror around border pixels (`reflect-101`), safe even when `len == 1`.
    Reflect,
}

/// Sentinel tap index representing an out-of-bounds `[0.0; 4]` contribution (or unused padding
/// slot) inside [`ResampleTable::indices`]. Matches `libimg_simd::ZERO_TAP_INDEX`.
pub const ZERO_TAP_INDEX: u32 = u32::MAX;

/// Maximum widened support radius (in source pixels) for anti-aliased `Bicubic` / `Lanczos3`
/// downsampling, bounding `taps_per_pixel <= 129` (matching [`gaussian_kernel_1d`]'s radius cap).
const MAX_RESAMPLE_SUPPORT: f64 = 64.0;

/// Maximum separable tap count served from stack-allocated row-slice arrays without heap
/// allocation (`2 * 64 + 1`).
pub const MAX_STACK_TAPS: usize = 129;

/// Separable 1D/2D resampling filter kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResampleFilter {
    /// Pure 2×2 center-aligned bilinear interpolation (`(d + 0.5) * src / dst - 0.5`).
    Bilinear,
    /// Center-aligned Catmull-Rom bicubic (`B = 0, C = 0.5`, base radius `2`), widened for
    /// anti-aliased downsampling (capped at support radius `64`).
    Bicubic,
    /// Center-aligned Lanczos-3 windowed sinc (base radius `3`), widened for anti-aliased
    /// downsampling (capped at support radius `64`).
    Lanczos3,
}

/// Spatial neighborhood and geometric image operators.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "spatial_op", rename_all = "snake_case")]
pub enum SpatialOp {
    BoxBlur {
        radius: u32,
        border: BorderMode,
    },
    SeparableGaussian {
        sigma: f32,
        border: BorderMode,
    },
    Sobel {
        border: BorderMode,
    },
    Convolve3x3 {
        kernel: [[f32; 3]; 3],
        border: BorderMode,
    },
    Flip {
        horizontal: bool,
        vertical: bool,
    },
    Rotate90 {
        quarter_turns: u32,
    },
    Crop {
        x: u32,
        y: u32,
        width: u32,
        height: u32,
    },
    BilinearResize {
        dst_width: u32,
        dst_height: u32,
        border: BorderMode,
    },
    BicubicResize {
        dst_width: u32,
        dst_height: u32,
        border: BorderMode,
    },
    Lanczos3Resize {
        dst_width: u32,
        dst_height: u32,
        border: BorderMode,
    },
}

impl SpatialOp {
    /// Convenience constructor for horizontal flip.
    pub const fn flip_h() -> Self {
        Self::Flip {
            horizontal: true,
            vertical: false,
        }
    }

    /// Convenience constructor for vertical flip.
    pub const fn flip_v() -> Self {
        Self::Flip {
            horizontal: false,
            vertical: true,
        }
    }

    #[inline]
    pub const fn kind(&self) -> OpKind {
        OpKind::Spatial
    }

    #[inline]
    pub const fn id(&self) -> &'static str {
        match self {
            Self::BoxBlur { .. } => "box_blur",
            Self::SeparableGaussian { .. } => "gaussian_blur",
            Self::Sobel { .. } => "sobel",
            Self::Convolve3x3 { .. } => "convolve_3x3",
            Self::Flip { .. } => "flip",
            Self::Rotate90 { .. } => "rotate90",
            Self::Crop { .. } => "crop",
            Self::BilinearResize { .. } => "bilinear_resize",
            Self::BicubicResize { .. } => "bicubic_resize",
            Self::Lanczos3Resize { .. } => "lanczos3_resize",
        }
    }

    /// Validate operator parameters.
    pub fn validate(&self) -> ImgResult<()> {
        match self {
            Self::BoxBlur { radius, .. } => {
                if *radius > 512 {
                    return Err(ImgError::malformed_bounds(
                        "box_blur radius exceeds 512",
                        None,
                        512,
                        u64::from(*radius),
                    ));
                }
            }
            Self::SeparableGaussian { sigma, .. } => {
                if !sigma.is_finite() || *sigma < 0.0 || *sigma > 256.0 {
                    return Err(ImgError::malformed(
                        "gaussian blur sigma out of supported range [0, 256]",
                        None,
                    ));
                }
            }
            Self::Convolve3x3 { kernel, .. } => {
                for row in kernel {
                    for &w in row {
                        if !w.is_finite() {
                            return Err(ImgError::malformed(
                                "convolve_3x3 kernel weight must be finite",
                                None,
                            ));
                        }
                    }
                }
            }
            Self::Crop { width, height, .. } => {
                if *width == 0 || *height == 0 {
                    return Err(ImgError::malformed(
                        "crop width and height must be strictly positive",
                        None,
                    ));
                }
            }
            Self::BilinearResize {
                dst_width,
                dst_height,
                ..
            }
            | Self::BicubicResize {
                dst_width,
                dst_height,
                ..
            }
            | Self::Lanczos3Resize {
                dst_width,
                dst_height,
                ..
            } => {
                let _ = checked_pixel_count(*dst_width, *dst_height)?;
            }
            Self::Sobel { .. } | Self::Flip { .. } | Self::Rotate90 { .. } => {}
        }
        Ok(())
    }

    /// Required spatial halo radius `(rx, ry)` in source pixels.
    #[inline]
    pub fn halo_radius(&self) -> (u32, u32) {
        match self {
            Self::BoxBlur { radius, .. } => (*radius, *radius),
            Self::SeparableGaussian { sigma, .. } => {
                let denom = 2.0 * (*sigma) * (*sigma);
                if !sigma.is_finite() || *sigma <= 0.0 || !denom.is_finite() || denom <= 0.0 {
                    (0, 0)
                } else {
                    let r = (*sigma * 3.0).ceil().clamp(1.0, 64.0) as u32;
                    (r, r)
                }
            }
            Self::Sobel { .. } | Self::Convolve3x3 { .. } | Self::BilinearResize { .. } => (1, 1),
            Self::BicubicResize { .. } => (2, 2),
            Self::Lanczos3Resize { .. } => (3, 3),
            Self::Flip { .. } | Self::Rotate90 { .. } | Self::Crop { .. } => (0, 0),
        }
    }

    /// Compute and validate output `(width, height)` for a `src_width x src_height` source image.
    pub fn output_dims(&self, src_width: u32, src_height: u32) -> ImgResult<(u32, u32)> {
        let _ = checked_pixel_count(src_width, src_height)?;
        self.validate()?;
        match *self {
            Self::BoxBlur { .. }
            | Self::SeparableGaussian { .. }
            | Self::Sobel { .. }
            | Self::Convolve3x3 { .. }
            | Self::Flip { .. } => Ok((src_width, src_height)),
            Self::Rotate90 { quarter_turns } => {
                if quarter_turns % 2 == 1 {
                    Ok((src_height, src_width))
                } else {
                    Ok((src_width, src_height))
                }
            }
            Self::Crop {
                x,
                y,
                width,
                height,
            } => {
                let x_end = x.checked_add(width).ok_or_else(|| {
                    ImgError::overflow("crop_x_end", Some(u64::from(x)), Some(u64::from(width)))
                })?;
                let y_end = y.checked_add(height).ok_or_else(|| {
                    ImgError::overflow("crop_y_end", Some(u64::from(y)), Some(u64::from(height)))
                })?;
                if x_end > src_width {
                    return Err(ImgError::malformed_bounds(
                        "crop rect exceeds source width",
                        None,
                        u64::from(src_width),
                        u64::from(x_end),
                    ));
                }
                if y_end > src_height {
                    return Err(ImgError::malformed_bounds(
                        "crop rect exceeds source height",
                        None,
                        u64::from(src_height),
                        u64::from(y_end),
                    ));
                }
                Ok((width, height))
            }
            Self::BilinearResize {
                dst_width,
                dst_height,
                ..
            }
            | Self::BicubicResize {
                dst_width,
                dst_height,
                ..
            }
            | Self::Lanczos3Resize {
                dst_width,
                dst_height,
                ..
            } => Ok((dst_width, dst_height)),
        }
    }

    /// Apply this spatial op to a dense `src_width x src_height` RGBA `f32` buffer,
    /// returning `(dst_width, dst_height, dst_pixels)`.
    pub fn apply_rgba_f32(
        &self,
        src_width: u32,
        src_height: u32,
        src: &[[f32; 4]],
    ) -> ImgResult<(u32, u32, Vec<[f32; 4]>)> {
        let (dst_w, dst_h) = self.output_dims(src_width, src_height)?;
        let dst_len = checked_pixel_count(dst_w, dst_h)?;
        let mut dst = vec![[0.0f32; 4]; dst_len];
        self.apply_rgba_f32_into(src_width, src_height, src, dst_w, dst_h, &mut dst)?;
        Ok((dst_w, dst_h, dst))
    }

    /// Apply this spatial op into a caller-provided destination buffer.
    pub fn apply_rgba_f32_into(
        &self,
        src_width: u32,
        src_height: u32,
        src: &[[f32; 4]],
        dst_width: u32,
        dst_height: u32,
        dst: &mut [[f32; 4]],
    ) -> ImgResult<()> {
        let _ = check_rgba_slice(src_width, src_height, src.len(), "spatial src")?;
        let (expected_w, expected_h) = self.output_dims(src_width, src_height)?;
        if dst_width != expected_w || dst_height != expected_h {
            return Err(ImgError::malformed(
                format!(
                    "spatial dst dims ({dst_width}x{dst_height}) do not match expected ({expected_w}x{expected_h})"
                ),
                None,
            ));
        }
        let expected_dst_len = checked_pixel_count(dst_width, dst_height)?;
        if dst.len() != expected_dst_len {
            return Err(ImgError::malformed_bounds(
                "spatial dst slice length does not match expected dimensions",
                None,
                expected_dst_len as u64,
                dst.len() as u64,
            ));
        }

        let sw = src_width as usize;
        let sh = src_height as usize;

        match *self {
            Self::BoxBlur { radius, border } => {
                if radius == 0 {
                    dst.copy_from_slice(src);
                    return Ok(());
                }
                let taps = (2 * radius + 1) as usize;
                let kernel = vec![1.0 / (taps as f32); taps];
                return separable_convolve_safe(src, dst, sw, sh, &kernel, border);
            }
            Self::SeparableGaussian { sigma, border } => {
                if sigma == 0.0 {
                    dst.copy_from_slice(src);
                    return Ok(());
                }
                let kernel = gaussian_kernel_1d(sigma);
                if kernel.len() == 1 {
                    dst.copy_from_slice(src);
                    return Ok(());
                }
                return separable_convolve_safe(src, dst, sw, sh, &kernel, border);
            }
            Self::Sobel { border } => {
                const GX: [[f32; 3]; 3] = [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]];
                const GY: [[f32; 3]; 3] = [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]];
                for y in 0..sh {
                    for x in 0..sw {
                        let mut gx = [0.0f32; 3];
                        let mut gy = [0.0f32; 3];
                        for ky in 0..3 {
                            let sy = (y as isize) + (ky as isize) - 1;
                            for kx in 0..3 {
                                let sx = (x as isize) + (kx as isize) - 1;
                                let px = sample_px(src, sw, sh, sx, sy, border);
                                let wx = GX[ky][kx];
                                let wy = GY[ky][kx];
                                for c in 0..3 {
                                    gx[c] += wx * px[c];
                                    gy[c] += wy * px[c];
                                }
                            }
                        }
                        let alpha = src[y * sw + x][3];
                        dst[y * sw + x] = [
                            gx[0].hypot(gy[0]),
                            gx[1].hypot(gy[1]),
                            gx[2].hypot(gy[2]),
                            alpha,
                        ];
                    }
                }
            }
            Self::Convolve3x3 { kernel, border } => {
                for y in 0..sh {
                    for x in 0..sw {
                        let mut acc = [0.0f32; 4];
                        for (ky, krow) in kernel.iter().enumerate() {
                            let sy = (y as isize) + (ky as isize) - 1;
                            for (kx, &w) in krow.iter().enumerate() {
                                let sx = (x as isize) + (kx as isize) - 1;
                                let px = sample_px(src, sw, sh, sx, sy, border);
                                for c in 0..4 {
                                    acc[c] += w * px[c];
                                }
                            }
                        }
                        dst[y * sw + x] = acc;
                    }
                }
            }
            Self::Flip {
                horizontal,
                vertical,
            } => {
                for y in 0..sh {
                    let sy = if vertical { sh - 1 - y } else { y };
                    for x in 0..sw {
                        let sx = if horizontal { sw - 1 - x } else { x };
                        dst[y * sw + x] = src[sy * sw + sx];
                    }
                }
            }
            Self::Rotate90 { quarter_turns } => {
                let turns = quarter_turns % 4;
                if turns == 0 {
                    dst.copy_from_slice(src);
                    return Ok(());
                }
                let dw = dst_width as usize;
                for y in 0..sh {
                    for x in 0..sw {
                        let (nx, ny) = match turns {
                            1 => (sh - 1 - y, x),
                            2 => (sw - 1 - x, sh - 1 - y),
                            3 => (y, sw - 1 - x),
                            _ => unreachable!(),
                        };
                        dst[ny * dw + nx] = src[y * sw + x];
                    }
                }
            }
            Self::Crop {
                x,
                y,
                width,
                height,
            } => {
                let cx = x as usize;
                let cy = y as usize;
                let cw = width as usize;
                let ch = height as usize;
                for row in 0..ch {
                    let src_start = (cy + row) * sw + cx;
                    let dst_start = row * cw;
                    dst[dst_start..dst_start + cw].copy_from_slice(&src[src_start..src_start + cw]);
                }
            }
            Self::BilinearResize {
                dst_width: dw_u32,
                dst_height: dh_u32,
                border,
            } => {
                let xt = ResampleTable::build(src_width, dw_u32, ResampleFilter::Bilinear, border)?;
                let yt =
                    ResampleTable::build(src_height, dh_u32, ResampleFilter::Bilinear, border)?;
                return resample_rgba_f32_safe(src, dst, &xt, &yt);
            }
            Self::BicubicResize {
                dst_width: dw_u32,
                dst_height: dh_u32,
                border,
            } => {
                let xt = ResampleTable::build(src_width, dw_u32, ResampleFilter::Bicubic, border)?;
                let yt = ResampleTable::build(src_height, dh_u32, ResampleFilter::Bicubic, border)?;
                return resample_rgba_f32_safe(src, dst, &xt, &yt);
            }
            Self::Lanczos3Resize {
                dst_width: dw_u32,
                dst_height: dh_u32,
                border,
            } => {
                let xt = ResampleTable::build(src_width, dw_u32, ResampleFilter::Lanczos3, border)?;
                let yt =
                    ResampleTable::build(src_height, dh_u32, ResampleFilter::Lanczos3, border)?;
                return resample_rgba_f32_safe(src, dst, &xt, &yt);
            }
        }
        Ok(())
    }
}

/// Crop a dense `src_width x src_height` RGBA `f32` buffer in place to `(x, y, width, height)`
/// using `copy_within` and `truncate` with zero heap allocation.
pub fn crop_rgba_f32_in_place(
    src_width: u32,
    src_height: u32,
    pixels: &mut Vec<[f32; 4]>,
    rect: (u32, u32, u32, u32),
) -> ImgResult<()> {
    let (x, y, width, height) = rect;
    let _ = check_rgba_slice(src_width, src_height, pixels.len(), "crop src")?;
    let _ = (SpatialOp::Crop {
        x,
        y,
        width,
        height,
    })
    .output_dims(src_width, src_height)?;
    let sw = src_width as usize;
    let cx = x as usize;
    let cy = y as usize;
    let cw = width as usize;
    let ch = height as usize;
    let total = cw * ch;
    if cx == 0 && cw == sw {
        if cy > 0 {
            let start = cy * sw;
            pixels.copy_within(start..start + total, 0);
        }
    } else {
        for row in 0..ch {
            let src_start = (cy + row) * sw + cx;
            let dst_start = row * cw;
            if src_start != dst_start {
                pixels.copy_within(src_start..src_start + cw, dst_start);
            }
        }
    }
    pixels.truncate(total);
    Ok(())
}

/// Precomputed fixed-stride 1D separable resampling tap table.
///
/// For each output coordinate `d in 0..dst_len`, entries
/// `d * taps_per_pixel .. (d + 1) * taps_per_pixel` store resolved source indices (or
/// [`ZERO_TAP_INDEX`] for out-of-bounds [`BorderMode::Zero`] / unused padding slots) and
/// normalized `f32` weights.
#[derive(Debug, Clone, PartialEq)]
pub struct ResampleTable {
    pub src_len: u32,
    pub dst_len: u32,
    pub taps_per_pixel: usize,
    pub indices: Vec<u32>,
    pub weights: Vec<f32>,
}

#[inline]
fn catmull_rom(x: f64) -> f64 {
    let ax = x.abs();
    if ax < 1.0 {
        (1.5 * ax - 2.5) * ax * ax + 1.0
    } else if ax < 2.0 {
        ((-0.5 * ax + 2.5) * ax - 4.0) * ax + 2.0
    } else {
        0.0
    }
}

#[inline]
fn sinc(x: f64) -> f64 {
    if x.abs() < 1e-12 {
        1.0
    } else {
        let px = core::f64::consts::PI * x;
        px.sin() / px
    }
}

#[inline]
fn lanczos3(x: f64) -> f64 {
    if x.abs() < 3.0 {
        sinc(x) * sinc(x / 3.0)
    } else {
        0.0
    }
}

impl ResampleTable {
    /// Return the fixed `taps_per_pixel` stride produced by [`Self::build`] (always `<= 129`).
    #[inline]
    pub fn taps_per_pixel_for(src_len: u32, dst_len: u32, filter: ResampleFilter) -> usize {
        if src_len == 0 || dst_len == 0 {
            return 0;
        }
        let base_radius = match filter {
            ResampleFilter::Bilinear => return 2,
            ResampleFilter::Bicubic => 2.0,
            ResampleFilter::Lanczos3 => 3.0,
        };
        if src_len <= dst_len {
            return (base_radius as usize) * 2;
        }
        let ratio = f64::from(src_len) / f64::from(dst_len);
        let support = (base_radius * ratio).min(MAX_RESAMPLE_SUPPORT);
        ((2.0 * support).floor() as usize + 1).min(MAX_STACK_TAPS)
    }

    /// Estimate the heap byte footprint (`indices` + `weights`) of [`Self::build`] before
    /// allocating, for [`ResourceBudget`](libimg_core::ResourceBudget) checks.
    pub fn byte_size_estimate(
        src_len: u32,
        dst_len: u32,
        filter: ResampleFilter,
    ) -> ImgResult<u64> {
        let taps = Self::taps_per_pixel_for(src_len, dst_len, filter) as u64;
        u64::from(dst_len)
            .checked_mul(taps)
            .and_then(|n| n.checked_mul(8))
            .ok_or_else(|| ImgError::overflow("resample_table_bytes", None, None))
    }

    /// Build a center-aligned 1D tap table mapping `src_len` samples to `dst_len` samples.
    pub fn build(
        src_len: u32,
        dst_len: u32,
        filter: ResampleFilter,
        border: BorderMode,
    ) -> ImgResult<Self> {
        if src_len == 0 || dst_len == 0 {
            return Err(ImgError::malformed(
                "resample dimensions must be strictly positive",
                None,
            ));
        }
        // Reserve `ZERO_TAP_INDEX` and keep `src_len <= isize::MAX / 2` so `f32`/`f64` tap
        // coordinates (`i0 + 1`, `left + k`) cannot saturate or overflow `isize` on 32-bit targets
        // (no `[[f32; 4]]` slice can exceed `isize::MAX / 16` elements).
        if src_len == ZERO_TAP_INDEX || (src_len as usize) > (isize::MAX as usize) / 2 {
            return Err(ImgError::overflow(
                "resample_src_len",
                Some(u64::from(src_len)),
                None,
            ));
        }
        let sl = src_len as usize;
        let dl = dst_len as usize;
        let taps = Self::taps_per_pixel_for(src_len, dst_len, filter);
        let total = dl
            .checked_mul(taps)
            .ok_or_else(|| ImgError::overflow("resample_table_len", None, None))?;
        let mut indices = vec![ZERO_TAP_INDEX; total];
        let mut weights = vec![0.0f32; total];

        if filter == ResampleFilter::Bilinear {
            let scale = (sl as f32) / (dl as f32);
            for d in 0..dl {
                let s = ((d as f32) + 0.5) * scale - 0.5;
                let i0 = s.floor() as isize;
                let f = s - (i0 as f32);
                let b = d * 2;
                indices[b] =
                    resolve_border_coord(i0, sl, border).map_or(ZERO_TAP_INDEX, |idx| idx as u32);
                indices[b + 1] = resolve_border_coord(i0 + 1, sl, border)
                    .map_or(ZERO_TAP_INDEX, |idx| idx as u32);
                // `w0 = 1.0 - f` and `w1 = f` stay in `[0, 1]` and avoid `b - a` overflow on
                // opposite-sign `f32::MAX` neighbors without calling `f32::mul_add`.
                weights[b] = 1.0 - f;
                weights[b + 1] = f;
            }
            return Ok(Self {
                src_len,
                dst_len,
                taps_per_pixel: taps,
                indices,
                weights,
            });
        }

        let (base_radius, kernel_fn): (f64, fn(f64) -> f64) = match filter {
            ResampleFilter::Bicubic => (2.0, catmull_rom),
            ResampleFilter::Lanczos3 => (3.0, lanczos3),
            ResampleFilter::Bilinear => unreachable!(),
        };
        let ratio = f64::from(src_len) / f64::from(dst_len);
        let filter_scale = ratio.clamp(1.0, MAX_RESAMPLE_SUPPORT / base_radius);
        let inv_scale = 1.0 / filter_scale;
        let support = (base_radius * filter_scale).min(MAX_RESAMPLE_SUPPORT);
        let upsampling = src_len <= dst_len;
        let half_up = (base_radius as isize) - 1;
        let mut raw_w = [0.0f64; MAX_STACK_TAPS];

        for d in 0..dl {
            let center = (d as f64 + 0.5) * ratio - 0.5;
            let (left, count) = if upsampling {
                ((center.floor() as isize) - half_up, taps)
            } else {
                let l = (center - support).ceil() as isize;
                let r = (center + support).floor() as isize;
                let cnt = if r >= l {
                    ((r - l + 1) as usize).min(taps)
                } else {
                    0
                };
                (l, cnt)
            };
            let mut sum = 0.0f64;
            for (k, slot) in raw_w[..count].iter_mut().enumerate() {
                let pos = (left + k as isize) as f64;
                let w = kernel_fn((pos - center) * inv_scale);
                *slot = w;
                sum += w;
            }
            let b = d * taps;
            if sum.abs() > 1e-12 {
                let inv_sum = 1.0 / sum;
                for (k, &w) in raw_w[..count].iter().enumerate() {
                    if let Some(idx) = resolve_border_coord(left + k as isize, sl, border) {
                        indices[b + k] = idx as u32;
                        weights[b + k] = (w * inv_sum) as f32;
                    }
                }
            } else {
                let nearest = center.round() as isize;
                if let Some(idx) = resolve_border_coord(nearest, sl, border) {
                    indices[b] = idx as u32;
                    weights[b] = 1.0;
                }
            }
        }

        Ok(Self {
            src_len,
            dst_len,
            taps_per_pixel: taps,
            indices,
            weights,
        })
    }
}

/// Safe, zero-allocation horizontal RGBA `f32` resample using a precomputed [`ResampleTable`].
#[inline]
pub fn resample_h_row_safe(src_row: &[[f32; 4]], dst_row: &mut [[f32; 4]], table: &ResampleTable) {
    if dst_row.is_empty() {
        return;
    }
    let taps = table.taps_per_pixel;
    if taps == 0 {
        dst_row.fill([0.0; 4]);
        return;
    }
    let n = dst_row
        .len()
        .min(table.indices.len() / taps)
        .min(table.weights.len() / taps);
    if n == 0 {
        return;
    }
    let src_len = src_row.len();
    if src_len == 0 {
        dst_row[..n].fill([0.0; 4]);
        return;
    }
    let idxs = &table.indices[..n * taps];
    let ws = &table.weights[..n * taps];
    let dst = &mut dst_row[..n];

    match taps {
        2 => {
            let (ic, _) = idxs.as_chunks::<2>();
            let (wc, _) = ws.as_chunks::<2>();
            for ((out, &[i0, i1]), &[w0, w1]) in dst.iter_mut().zip(ic).zip(wc) {
                let (i0, i1) = (i0 as usize, i1 as usize);
                if i0 < src_len && i1 < src_len {
                    let p0 = src_row[i0];
                    let p1 = src_row[i1];
                    *out = [
                        p0[0] * w0 + p1[0] * w1,
                        p0[1] * w0 + p1[1] * w1,
                        p0[2] * w0 + p1[2] * w1,
                        p0[3] * w0 + p1[3] * w1,
                    ];
                } else {
                    let mut acc = [0.0f32; 4];
                    if i0 < src_len {
                        let p = src_row[i0];
                        acc = [p[0] * w0, p[1] * w0, p[2] * w0, p[3] * w0];
                    }
                    if i1 < src_len {
                        let p = src_row[i1];
                        acc[0] += p[0] * w1;
                        acc[1] += p[1] * w1;
                        acc[2] += p[2] * w1;
                        acc[3] += p[3] * w1;
                    }
                    *out = acc;
                }
            }
        }
        4 => resample_h_fixed_safe::<4>(src_row, dst, idxs, ws),
        6 => resample_h_fixed_safe::<6>(src_row, dst, idxs, ws),
        _ => {
            for (x, out) in dst.iter_mut().enumerate() {
                let b = x * taps;
                let mut acc = [0.0f32; 4];
                for (&idx, &w) in idxs[b..b + taps].iter().zip(&ws[b..b + taps]) {
                    if let Some(&p) = src_row.get(idx as usize) {
                        acc[0] += p[0] * w;
                        acc[1] += p[1] * w;
                        acc[2] += p[2] * w;
                        acc[3] += p[3] * w;
                    }
                }
                *out = acc;
            }
        }
    }
}

#[inline]
fn resample_h_fixed_safe<const T: usize>(
    src_row: &[[f32; 4]],
    dst: &mut [[f32; 4]],
    idxs: &[u32],
    ws: &[f32],
) {
    let (ic, _) = idxs.as_chunks::<T>();
    let (wc, _) = ws.as_chunks::<T>();
    for ((out, ti), tw) in dst.iter_mut().zip(ic).zip(wc) {
        let mut acc = [0.0f32; 4];
        for k in 0..T {
            if let Some(&p) = src_row.get(ti[k] as usize) {
                let w = tw[k];
                acc[0] += p[0] * w;
                acc[1] += p[1] * w;
                acc[2] += p[2] * w;
                acc[3] += p[3] * w;
            }
        }
        *out = acc;
    }
}

/// Safe, zero-allocation vertical RGBA `f32` row combination with unrolled `1`/`2`/`4`/`6`-tap
/// fast paths (falling back to [`convolve_v_row_safe`] for other tap counts).
#[inline]
pub fn resample_v_row_safe(src_rows: &[&[[f32; 4]]], dst_row: &mut [[f32; 4]], weights: &[f32]) {
    if dst_row.is_empty() {
        return;
    }
    let taps = src_rows.len().min(weights.len());
    if taps == 0 {
        dst_row.fill([0.0; 4]);
        return;
    }
    let mut n = dst_row.len();
    for row in &src_rows[..taps] {
        n = n.min(row.len());
    }
    if n == 0 {
        return;
    }
    let dst = &mut dst_row[..n];
    match taps {
        1 => {
            let w0 = weights[0];
            for (d, &p0) in dst
                .as_flattened_mut()
                .iter_mut()
                .zip(src_rows[0][..n].as_flattened())
            {
                *d = p0 * w0;
            }
        }
        2 => {
            let (w0, w1) = (weights[0], weights[1]);
            for ((d, &p0), &p1) in dst
                .as_flattened_mut()
                .iter_mut()
                .zip(src_rows[0][..n].as_flattened())
                .zip(src_rows[1][..n].as_flattened())
            {
                *d = p0 * w0 + p1 * w1;
            }
        }
        4 => {
            let (w0, w1, w2, w3) = (weights[0], weights[1], weights[2], weights[3]);
            let (r0, r1, r2, r3) = (
                src_rows[0][..n].as_flattened(),
                src_rows[1][..n].as_flattened(),
                src_rows[2][..n].as_flattened(),
                src_rows[3][..n].as_flattened(),
            );
            for ((((d, &p0), &p1), &p2), &p3) in dst
                .as_flattened_mut()
                .iter_mut()
                .zip(r0)
                .zip(r1)
                .zip(r2)
                .zip(r3)
            {
                *d = (p0 * w0 + p1 * w1) + (p2 * w2 + p3 * w3);
            }
        }
        6 => {
            let (w0, w1, w2, w3, w4, w5) = (
                weights[0], weights[1], weights[2], weights[3], weights[4], weights[5],
            );
            let (r0, r1, r2, r3, r4, r5) = (
                &src_rows[0][..n],
                &src_rows[1][..n],
                &src_rows[2][..n],
                &src_rows[3][..n],
                &src_rows[4][..n],
                &src_rows[5][..n],
            );
            for x in 0..n {
                let (p0, p1, p2, p3, p4, p5) = (r0[x], r1[x], r2[x], r3[x], r4[x], r5[x]);
                dst[x] = [
                    (p0[0] * w0 + p1[0] * w1 + p2[0] * w2) + (p3[0] * w3 + p4[0] * w4 + p5[0] * w5),
                    (p0[1] * w0 + p1[1] * w1 + p2[1] * w2) + (p3[1] * w3 + p4[1] * w4 + p5[1] * w5),
                    (p0[2] * w0 + p1[2] * w1 + p2[2] * w2) + (p3[2] * w3 + p4[2] * w4 + p5[2] * w5),
                    (p0[3] * w0 + p1[3] * w1 + p2[3] * w2) + (p3[3] * w3 + p4[3] * w4 + p5[3] * w5),
                ];
            }
        }
        _ => convolve_v_row_safe(src_rows, dst_row, weights),
    }
}

fn resample_rgba_f32_safe(
    src: &[[f32; 4]],
    dst: &mut [[f32; 4]],
    x_table: &ResampleTable,
    y_table: &ResampleTable,
) -> ImgResult<()> {
    let sw = x_table.src_len as usize;
    let sh = y_table.src_len as usize;
    let dw = x_table.dst_len as usize;
    let dh = y_table.dst_len as usize;
    let ytaps = y_table.taps_per_pixel;
    let ring_rows = ytaps.min(sh);
    let ring_len = ring_rows
        .checked_mul(dw)
        .ok_or_else(|| ImgError::overflow("resample_ring", None, None))?;
    let mut ring = vec![[0.0f32; 4]; ring_len];
    let mut ring_row_y = vec![usize::MAX; ring_rows];
    let mut active_slots = [0usize; MAX_STACK_TAPS];
    let mut active_ws = [0.0f32; MAX_STACK_TAPS];

    for dy in 0..dh {
        let b = dy * ytaps;
        let mut active = 0usize;
        for k in 0..ytaps {
            let sy = y_table.indices[b + k] as usize;
            if sy < sh {
                let slot = sy % ring_rows;
                if ring_row_y[slot] != sy {
                    resample_h_row_safe(
                        &src[sy * sw..(sy + 1) * sw],
                        &mut ring[slot * dw..(slot + 1) * dw],
                        x_table,
                    );
                    ring_row_y[slot] = sy;
                }
                active_slots[active] = slot;
                active_ws[active] = y_table.weights[b + k];
                active += 1;
            }
        }
        let mut refs: [&[[f32; 4]]; MAX_STACK_TAPS] = [&[]; MAX_STACK_TAPS];
        for (r_out, &slot) in refs[..active].iter_mut().zip(&active_slots[..active]) {
            *r_out = &ring[slot * dw..(slot + 1) * dw];
        }
        resample_v_row_safe(
            &refs[..active],
            &mut dst[dy * dw..(dy + 1) * dw],
            &active_ws[..active],
        );
    }
    Ok(())
}

#[inline]
fn is_symmetric_odd(kernel: &[f32]) -> bool {
    let taps = kernel.len();
    taps % 2 == 1 && (0..taps / 2).all(|k| kernel[k].to_bits() == kernel[taps - 1 - k].to_bits())
}

/// Safe, cache-local separable 2D convolution for all [`BorderMode`]s using a
/// `min(taps, sh)`-row ring buffer and register-accumulated / L1-tiled row kernels.
fn separable_convolve_safe(
    src: &[[f32; 4]],
    dst: &mut [[f32; 4]],
    sw: usize,
    sh: usize,
    kernel: &[f32],
    border: BorderMode,
) -> ImgResult<()> {
    if sw == 0 || sh == 0 {
        return Ok(());
    }
    let taps = kernel.len();
    let r_is = (taps / 2) as isize;
    // `resolve_border_coord` is 1-Lipschitz on `[y - r, y + r]`, so distinct resolved rows span
    // at most `min(taps, sh)` and `sy % ring_rows` never collides (and caps ring memory at
    // `<= sw * sh` even on ultra-wide strips `sh << taps`).
    let ring_rows = taps.min(sh);
    let ring_len = ring_rows
        .checked_mul(sw)
        .ok_or_else(|| ImgError::overflow("separable_blur_ring", None, None))?;
    let mut ring = vec![[0.0f32; 4]; ring_len];
    let mut ring_row_y = vec![usize::MAX; ring_rows];
    let mut row_slots = vec![0usize; taps];
    let mut row_ws = vec![0.0f32; taps];

    for y in 0..sh {
        let mut active = 0usize;
        for (ki, &w) in kernel.iter().enumerate() {
            if let Some(sy) = resolve_border_coord((y as isize) + (ki as isize) - r_is, sh, border)
            {
                let slot = sy % ring_rows;
                if ring_row_y[slot] != sy {
                    convolve_h_row_safe(
                        &src[sy * sw..(sy + 1) * sw],
                        &mut ring[slot * sw..(slot + 1) * sw],
                        kernel,
                        border,
                    );
                    ring_row_y[slot] = sy;
                }
                row_slots[active] = slot;
                row_ws[active] = w;
                active += 1;
            }
        }

        let dst_row = &mut dst[y * sw..(y + 1) * sw];
        if active <= MAX_STACK_TAPS {
            let mut refs: [&[[f32; 4]]; MAX_STACK_TAPS] = [&[]; MAX_STACK_TAPS];
            for (r_out, &slot) in refs[..active].iter_mut().zip(&row_slots[..active]) {
                *r_out = &ring[slot * sw..(slot + 1) * sw];
            }
            convolve_v_row_safe(&refs[..active], dst_row, &row_ws[..active]);
        } else {
            let refs: Vec<&[[f32; 4]]> = row_slots[..active]
                .iter()
                .map(|&slot| &ring[slot * sw..(slot + 1) * sw])
                .collect();
            convolve_v_row_safe(&refs, dst_row, &row_ws[..active]);
        }
    }
    Ok(())
}

#[inline]
fn convolve_h_edge_safe(
    src_row: &[[f32; 4]],
    dst_slice: &mut [[f32; 4]],
    x_start: usize,
    kernel: &[f32],
    border: BorderMode,
) {
    let sw = src_row.len();
    let r_is = (kernel.len() / 2) as isize;
    for (off, out) in dst_slice.iter_mut().enumerate() {
        let xi = (x_start + off) as isize;
        let mut acc = [0.0f32; 4];
        for (ki, &w) in kernel.iter().enumerate() {
            if let Some(sx) = resolve_border_coord(xi + (ki as isize) - r_is, sw, border) {
                let px = src_row[sx];
                acc[0] += w * px[0];
                acc[1] += w * px[1];
                acc[2] += w * px[2];
                acc[3] += w * px[3];
            }
        }
        *out = acc;
    }
}

/// L1D-friendly horizontal strip width (`128` RGBA `f32` pixels = `2 KiB` per row) for safe
/// separable convolution so multi-tap sweeps avoid L1/L2 thrashing on wide rows.
const SAFE_CONV_TILE_X: usize = 128;

/// Safe, zero-allocation border-aware 1D horizontal convolution across
/// `n = src_row.len().min(dst_row.len())` RGBA `f32` pixels, folding symmetric-odd kernels and
/// accumulating 2 pixels at a time in registers over the branch-free interior.
pub fn convolve_h_row_safe(
    src_row: &[[f32; 4]],
    dst_row: &mut [[f32; 4]],
    kernel: &[f32],
    border: BorderMode,
) {
    let sw = src_row.len();
    let n = sw.min(dst_row.len());
    if n == 0 {
        return;
    }
    let taps = kernel.len();
    if taps == 0 {
        dst_row[..n].fill([0.0; 4]);
        return;
    }
    let left = taps / 2;
    let right = taps - 1 - left;
    if sw < taps || n <= left {
        convolve_h_edge_safe(src_row, &mut dst_row[..n], 0, kernel, border);
        return;
    }

    let interior_end = n.min(sw - right);
    convolve_h_edge_safe(src_row, &mut dst_row[..left], 0, kernel, border);

    let interior_dst = &mut dst_row[left..interior_end];
    if is_symmetric_odd(kernel) {
        let wc = kernel[left];
        let half = &kernel[..left];
        let (pairs, tail) = interior_dst.as_chunks_mut::<2>();
        for (pi, pair) in pairs.iter_mut().enumerate() {
            let base = pi * 2;
            let win = &src_row[base..base + taps + 1];
            let c0 = win[left];
            let c1 = win[left + 1];
            let mut a0 = [wc * c0[0], wc * c0[1], wc * c0[2], wc * c0[3]];
            let mut a1 = [wc * c1[0], wc * c1[1], wc * c1[2], wc * c1[3]];
            for (ki, &w) in half.iter().enumerate() {
                let hi = taps - 1 - ki;
                let l0 = win[ki];
                let h0 = win[hi];
                let l1 = win[ki + 1];
                let h1 = win[hi + 1];
                a0[0] += w * (l0[0] + h0[0]);
                a0[1] += w * (l0[1] + h0[1]);
                a0[2] += w * (l0[2] + h0[2]);
                a0[3] += w * (l0[3] + h0[3]);
                a1[0] += w * (l1[0] + h1[0]);
                a1[1] += w * (l1[1] + h1[1]);
                a1[2] += w * (l1[2] + h1[2]);
                a1[3] += w * (l1[3] + h1[3]);
            }
            pair[0] = a0;
            pair[1] = a1;
        }
        if let Some(out) = tail.first_mut() {
            let base = pairs.len() * 2;
            let win = &src_row[base..base + taps];
            let c = win[left];
            let mut a = [wc * c[0], wc * c[1], wc * c[2], wc * c[3]];
            for (ki, &w) in half.iter().enumerate() {
                let l = win[ki];
                let h = win[taps - 1 - ki];
                a[0] += w * (l[0] + h[0]);
                a[1] += w * (l[1] + h[1]);
                a[2] += w * (l[2] + h[2]);
                a[3] += w * (l[3] + h[3]);
            }
            *out = a;
        }
    } else {
        for (ti, dst_tile) in interior_dst.chunks_mut(SAFE_CONV_TILE_X).enumerate() {
            let base = ti * SAFE_CONV_TILE_X;
            let len = dst_tile.len();
            dst_tile.fill([0.0; 4]);
            for (ki, &w) in kernel.iter().enumerate() {
                let tap_slice = &src_row[base + ki..base + ki + len];
                for (d, s) in dst_tile.iter_mut().zip(tap_slice.iter()) {
                    d[0] += w * s[0];
                    d[1] += w * s[1];
                    d[2] += w * s[2];
                    d[3] += w * s[3];
                }
            }
        }
    }

    convolve_h_edge_safe(
        src_row,
        &mut dst_row[interior_end..n],
        interior_end,
        kernel,
        border,
    );
}

/// Safe, zero-allocation L1-tiled 1D vertical convolution across `src_rows` weighted by `kernel`,
/// folding symmetric-odd kernels into a single multiply per mirror pair.
pub fn convolve_v_row_safe(src_rows: &[&[[f32; 4]]], dst_row: &mut [[f32; 4]], kernel: &[f32]) {
    if dst_row.is_empty() {
        return;
    }
    let taps = src_rows.len().min(kernel.len());
    if taps == 0 {
        dst_row.fill([0.0; 4]);
        return;
    }
    let rows = &src_rows[..taps];
    let kslice = &kernel[..taps];
    let mut n = dst_row.len();
    for row in rows {
        n = n.min(row.len());
    }
    if n == 0 {
        return;
    }
    let dst = &mut dst_row[..n];
    if is_symmetric_odd(kslice) {
        let mid = taps / 2;
        let wc = kslice[mid];
        let crow = &rows[mid][..n];
        for (ti, dst_tile) in dst.chunks_mut(SAFE_CONV_TILE_X).enumerate() {
            let base = ti * SAFE_CONV_TILE_X;
            let end = base + dst_tile.len();
            let df = dst_tile.as_flattened_mut();
            let cf = crow[base..end].as_flattened();
            let mut ki = 0usize;
            if mid >= 1 {
                let w0 = kslice[0];
                let a0 = rows[0][base..end].as_flattened();
                let b0 = rows[taps - 1][base..end].as_flattened();
                for (((d, &c), &a), &b) in df.iter_mut().zip(cf).zip(a0).zip(b0) {
                    *d = wc * c + w0 * (a + b);
                }
                ki = 1;
            } else {
                for (d, &c) in df.iter_mut().zip(cf) {
                    *d = wc * c;
                }
            }
            while ki + 1 < mid {
                let w0 = kslice[ki];
                let w1 = kslice[ki + 1];
                let a0 = rows[ki][base..end].as_flattened();
                let b0 = rows[taps - 1 - ki][base..end].as_flattened();
                let a1 = rows[ki + 1][base..end].as_flattened();
                let b1 = rows[taps - 2 - ki][base..end].as_flattened();
                for ((((d, &x0), &y0), &x1), &y1) in df.iter_mut().zip(a0).zip(b0).zip(a1).zip(b1) {
                    *d = (*d + w0 * (x0 + y0)) + w1 * (x1 + y1);
                }
                ki += 2;
            }
            if ki < mid {
                let w = kslice[ki];
                let r0 = rows[ki][base..end].as_flattened();
                let r1 = rows[taps - 1 - ki][base..end].as_flattened();
                for ((d, &a), &b) in df.iter_mut().zip(r0).zip(r1) {
                    *d += w * (a + b);
                }
            }
        }
    } else {
        for (ti, dst_tile) in dst.chunks_mut(SAFE_CONV_TILE_X).enumerate() {
            let base = ti * SAFE_CONV_TILE_X;
            let end = base + dst_tile.len();
            let df = dst_tile.as_flattened_mut();
            df.fill(0.0);
            for (row, &w) in rows.iter().zip(kslice.iter()) {
                for (d, &s) in df.iter_mut().zip(row[base..end].as_flattened()) {
                    *d += w * s;
                }
            }
        }
    }
}

/// Build normalized 1D Gaussian kernel with radius `ceil(3 * sigma)`.
pub fn gaussian_kernel_1d(sigma: f32) -> Vec<f32> {
    if !sigma.is_finite() || sigma <= 0.0 {
        return vec![1.0];
    }
    let denom = 2.0 * sigma * sigma;
    if !denom.is_finite() || denom <= 0.0 {
        return vec![1.0];
    }
    let rad = (sigma * 3.0).ceil().clamp(1.0, 64.0) as i32;
    let mut k = Vec::with_capacity((2 * rad + 1) as usize);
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

/// Map signed coordinate `i` into `0..len` according to [`BorderMode`].
/// Returns `None` only for `len == 0` or out-of-bounds under [`BorderMode::Zero`].
#[inline]
pub fn resolve_border_coord(i: isize, len: usize, mode: BorderMode) -> Option<usize> {
    if len == 0 {
        return None;
    }
    if i >= 0 && (i as usize) < len {
        return Some(i as usize);
    }
    match mode {
        BorderMode::Zero => None,
        BorderMode::Clamp => Some(if i < 0 { 0 } else { len - 1 }),
        BorderMode::Reflect => {
            if len == 1 {
                return Some(0);
            }
            let p = (len - 1) as i128;
            let two_p = 2 * p;
            let mut idx = (i as i128).rem_euclid(two_p);
            if idx >= len as i128 {
                idx = two_p - idx;
            }
            Some(idx as usize)
        }
    }
}

#[inline]
fn sample_px(
    src: &[[f32; 4]],
    w: usize,
    h: usize,
    x: isize,
    y: isize,
    border: BorderMode,
) -> [f32; 4] {
    match (
        resolve_border_coord(x, w, border),
        resolve_border_coord(y, h, border),
    ) {
        (Some(sx), Some(sy)) => src[sy * w + sx],
        _ => [0.0; 4],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn border_reflect_1x1_and_tiny_dims_never_panic() {
        for border in [BorderMode::Clamp, BorderMode::Zero, BorderMode::Reflect] {
            assert_eq!(
                resolve_border_coord(-3, 1, border),
                match border {
                    BorderMode::Zero => None,
                    BorderMode::Clamp | BorderMode::Reflect => Some(0),
                }
            );
            assert_eq!(
                resolve_border_coord(5, 1, border),
                match border {
                    BorderMode::Zero => None,
                    BorderMode::Clamp | BorderMode::Reflect => Some(0),
                }
            );
        }

        // len = 3 reflect-101 checks
        assert_eq!(resolve_border_coord(-1, 3, BorderMode::Reflect), Some(1));
        assert_eq!(resolve_border_coord(3, 3, BorderMode::Reflect), Some(1));
        assert_eq!(resolve_border_coord(4, 3, BorderMode::Reflect), Some(0));

        let px_1x1 = [[0.25, 0.5, 0.75, 1.0]];
        let px_1x4 = [[0.1, 0.2, 0.3, 1.0]; 4];
        let ops = [
            SpatialOp::BoxBlur {
                radius: 2,
                border: BorderMode::Reflect,
            },
            SpatialOp::SeparableGaussian {
                sigma: 1.5,
                border: BorderMode::Reflect,
            },
            SpatialOp::Sobel {
                border: BorderMode::Reflect,
            },
            SpatialOp::Convolve3x3 {
                kernel: [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]],
                border: BorderMode::Zero,
            },
            SpatialOp::flip_h(),
            SpatialOp::Rotate90 { quarter_turns: 1 },
            SpatialOp::Crop {
                x: 0,
                y: 0,
                width: 1,
                height: 1,
            },
            SpatialOp::BilinearResize {
                dst_width: 3,
                dst_height: 2,
                border: BorderMode::Reflect,
            },
        ];

        for op in &ops {
            let (w, h, out) = op.apply_rgba_f32(1, 1, &px_1x1).unwrap();
            assert_eq!(out.len(), (w * h) as usize);
            assert!(out.iter().flatten().all(|v| v.is_finite()));
            assert!(op.apply_rgba_f32(0, 0, &[]).is_err());
        }

        // 1xN and Nx1
        for op in &ops[..6] {
            let (w1, h1, o1) = op.apply_rgba_f32(1, 4, &px_1x4).unwrap();
            assert_eq!(o1.len(), (w1 * h1) as usize);
            let (w2, h2, o2) = op.apply_rgba_f32(4, 1, &px_1x4).unwrap();
            assert_eq!(o2.len(), (w2 * h2) as usize);
        }
    }

    #[test]
    fn crop_flip_rotate_and_resize_exactness() {
        // 3x2 image: row 0 = [0, 1, 2], row 1 = [3, 4, 5]
        let src: Vec<[f32; 4]> = (0..6).map(|i| [i as f32, 0.0, 0.0, 1.0]).collect();

        // Crop out of bounds returns explicit error
        assert!(
            SpatialOp::Crop {
                x: 2,
                y: 0,
                width: 2,
                height: 2
            }
            .apply_rgba_f32(3, 2, &src)
            .is_err()
        );
        assert!(
            SpatialOp::Crop {
                x: 0,
                y: 0,
                width: 0,
                height: 1
            }
            .apply_rgba_f32(3, 2, &src)
            .is_err()
        );

        let (cw, ch, cropped) = SpatialOp::Crop {
            x: 1,
            y: 0,
            width: 2,
            height: 2,
        }
        .apply_rgba_f32(3, 2, &src)
        .unwrap();
        assert_eq!((cw, ch), (2, 2));
        assert_eq!(
            cropped.iter().map(|p| p[0]).collect::<Vec<_>>(),
            vec![1.0, 2.0, 4.0, 5.0]
        );

        let (rw, rh, rot) = SpatialOp::Rotate90 { quarter_turns: 1 }
            .apply_rgba_f32(3, 2, &src)
            .unwrap();
        assert_eq!((rw, rh), (2, 3));
        assert_eq!(
            rot.iter().map(|p| p[0]).collect::<Vec<_>>(),
            vec![3.0, 0.0, 4.0, 1.0, 5.0, 2.0]
        );

        let (_, _, fh) = SpatialOp::flip_h().apply_rgba_f32(3, 2, &src).unwrap();
        assert_eq!(
            fh.iter().map(|p| p[0]).collect::<Vec<_>>(),
            vec![2.0, 1.0, 0.0, 5.0, 4.0, 3.0]
        );

        // Identity resize reproduces pixels exactly
        let (bw, bh, resized) = SpatialOp::BilinearResize {
            dst_width: 3,
            dst_height: 2,
            border: BorderMode::Clamp,
        }
        .apply_rgba_f32(3, 2, &src)
        .unwrap();
        assert_eq!((bw, bh), (3, 2));
        assert_eq!(resized, src);
    }

    #[test]
    fn sobel_and_box_blur_constant_and_edge() {
        let mut step = vec![[0.0, 0.0, 0.0, 1.0]; 16];
        for y in 0..4 {
            for x in 2..4 {
                step[y * 4 + x] = [1.0, 1.0, 1.0, 1.0];
            }
        }
        let (_, _, edges) = SpatialOp::Sobel {
            border: BorderMode::Clamp,
        }
        .apply_rgba_f32(4, 4, &step)
        .unwrap();
        // Constant far-left column? Wait: column 0 sees 0 vs 0, column 1 sees 0 vs 1.
        assert_eq!(edges[0][0], 0.0);
        assert!(edges[4 + 1][0] > 3.0);

        let const_img = vec![[0.4, 0.5, 0.6, 1.0]; 9];
        let (_, _, blurred) = SpatialOp::BoxBlur {
            radius: 1,
            border: BorderMode::Clamp,
        }
        .apply_rgba_f32(3, 3, &const_img)
        .unwrap();
        for px in blurred {
            for c in 0..4 {
                assert!((px[c] - const_img[0][c]).abs() < 1e-6);
            }
        }
        assert_eq!(
            SpatialOp::SeparableGaussian {
                sigma: 1.5,
                border: BorderMode::Clamp
            }
            .halo_radius(),
            (5, 5)
        );

        // Tiny positive / subnormal sigma must return identity without NaN.
        assert_eq!(gaussian_kernel_1d(f32::MIN_POSITIVE), vec![1.0]);
        assert_eq!(
            SpatialOp::SeparableGaussian {
                sigma: f32::MIN_POSITIVE,
                border: BorderMode::Clamp
            }
            .halo_radius(),
            (0, 0)
        );
        let (_, _, tiny_blur) = SpatialOp::SeparableGaussian {
            sigma: f32::MIN_POSITIVE,
            border: BorderMode::Clamp,
        }
        .apply_rgba_f32(3, 3, &const_img)
        .unwrap();
        assert_eq!(tiny_blur, const_img);
    }
}

// Appended at EOF so `wasm32` line numbers and codegen remain byte-identical (`+0 B`).
#[cfg(not(target_arch = "wasm32"))]
pub(crate) mod kernels {
    #[inline]
    pub(crate) fn catmull_rom(x: f64) -> f64 {
        super::catmull_rom(x)
    }

    #[inline]
    pub(crate) fn lanczos3(x: f64) -> f64 {
        super::lanczos3(x)
    }
}
