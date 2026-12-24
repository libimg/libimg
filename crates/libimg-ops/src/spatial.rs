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
                if border == BorderMode::Clamp {
                    let taps = (2 * radius + 1) as usize;
                    let kernel = vec![1.0 / (taps as f32); taps];
                    return separable_convolve_clamp_safe(src, dst, sw, sh, &kernel);
                }
                let r = radius as isize;
                let k_len = (2 * radius + 1) as f32;
                let inv = 1.0 / k_len;
                let mut tmp = vec![[0.0f32; 4]; sw * sh];
                for y in 0..sh {
                    let row_off = y * sw;
                    for x in 0..sw {
                        let mut acc = [0.0f32; 4];
                        for dx in -r..=r {
                            let px = sample_px(src, sw, sh, (x as isize) + dx, y as isize, border);
                            for c in 0..4 {
                                acc[c] += px[c];
                            }
                        }
                        tmp[row_off + x] = [acc[0] * inv, acc[1] * inv, acc[2] * inv, acc[3] * inv];
                    }
                }
                for y in 0..sh {
                    let row_off = y * sw;
                    for x in 0..sw {
                        let mut acc = [0.0f32; 4];
                        for dy in -r..=r {
                            let px = sample_px(&tmp, sw, sh, x as isize, (y as isize) + dy, border);
                            for c in 0..4 {
                                acc[c] += px[c];
                            }
                        }
                        dst[row_off + x] = [acc[0] * inv, acc[1] * inv, acc[2] * inv, acc[3] * inv];
                    }
                }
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
                if border == BorderMode::Clamp {
                    return separable_convolve_clamp_safe(src, dst, sw, sh, &kernel);
                }
                let r = ((kernel.len() - 1) / 2) as isize;
                let mut tmp = vec![[0.0f32; 4]; sw * sh];
                for y in 0..sh {
                    let row_off = y * sw;
                    for x in 0..sw {
                        let mut acc = [0.0f32; 4];
                        for (ki, &w) in kernel.iter().enumerate() {
                            let dx = (ki as isize) - r;
                            let px = sample_px(src, sw, sh, (x as isize) + dx, y as isize, border);
                            for c in 0..4 {
                                acc[c] += w * px[c];
                            }
                        }
                        tmp[row_off + x] = acc;
                    }
                }
                for y in 0..sh {
                    let row_off = y * sw;
                    for x in 0..sw {
                        let mut acc = [0.0f32; 4];
                        for (ki, &w) in kernel.iter().enumerate() {
                            let dy = (ki as isize) - r;
                            let px = sample_px(&tmp, sw, sh, x as isize, (y as isize) + dy, border);
                            for c in 0..4 {
                                acc[c] += w * px[c];
                            }
                        }
                        dst[row_off + x] = acc;
                    }
                }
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
                let dw = dw_u32 as usize;
                let dh = dh_u32 as usize;
                let scale_x = (sw as f32) / (dw as f32);
                let scale_y = (sh as f32) / (dh as f32);
                for dy in 0..dh {
                    let sy = ((dy as f32) + 0.5) * scale_y - 0.5;
                    let y0 = sy.floor() as isize;
                    let fy = sy - (y0 as f32);
                    let y1 = y0 + 1;
                    for dx in 0..dw {
                        let sx = ((dx as f32) + 0.5) * scale_x - 0.5;
                        let x0 = sx.floor() as isize;
                        let fx = sx - (x0 as f32);
                        let x1 = x0 + 1;
                        let p00 = sample_px(src, sw, sh, x0, y0, border);
                        let p10 = sample_px(src, sw, sh, x1, y0, border);
                        let p01 = sample_px(src, sw, sh, x0, y1, border);
                        let p11 = sample_px(src, sw, sh, x1, y1, border);
                        let mut out = [0.0f32; 4];
                        for c in 0..4 {
                            let top = fx.mul_add(p10[c] - p00[c], p00[c]);
                            let bot = fx.mul_add(p11[c] - p01[c], p01[c]);
                            out[c] = fy.mul_add(bot - top, top);
                        }
                        dst[dy * dw + dx] = out;
                    }
                }
            }
        }
        Ok(())
    }
}

/// Safe, cache-local separable 2D convolution with [`BorderMode::Clamp`] using a `(2*r + 1)`-row
/// ring buffer and branch-free interior horizontal/vertical loops.
fn separable_convolve_clamp_safe(
    src: &[[f32; 4]],
    dst: &mut [[f32; 4]],
    sw: usize,
    sh: usize,
    kernel: &[f32],
) -> ImgResult<()> {
    if sw == 0 || sh == 0 {
        return Ok(());
    }
    let taps = kernel.len();
    let r = taps / 2;
    // Any output row `y` touches clamped source rows in a contiguous interval of length at most
    // `min(taps, sh)`, so `ring_rows = taps.min(sh)` avoids collisions and caps ring memory at
    // `<= sw * sh` even on ultra-wide strips (`sh << taps`).
    let ring_rows = taps.min(sh);
    let ring_len = ring_rows
        .checked_mul(sw)
        .ok_or_else(|| ImgError::overflow("separable_blur_ring", None, None))?;
    let mut ring = vec![[0.0f32; 4]; ring_len];
    let symmetric =
        taps % 2 == 1 && (0..r).all(|ki| kernel[ki].to_bits() == kernel[taps - 1 - ki].to_bits());
    let mut ring_row_y = vec![usize::MAX; ring_rows];
    let max_y = (sh - 1) as isize;
    let r_is = r as isize;

    for y in 0..sh {
        for ki in 0..taps {
            let sy = ((y as isize) + (ki as isize) - r_is).clamp(0, max_y) as usize;
            let slot = sy % ring_rows;
            if ring_row_y[slot] != sy {
                convolve_h_row_clamp_safe(
                    &src[sy * sw..(sy + 1) * sw],
                    &mut ring[slot * sw..(slot + 1) * sw],
                    kernel,
                    symmetric,
                );
                ring_row_y[slot] = sy;
            }
        }

        let dst_row = &mut dst[y * sw..(y + 1) * sw];
        if symmetric {
            let wc = kernel[r];
            let cslot = y.min(sh - 1) % ring_rows;
            let crow = &ring[cslot * sw..(cslot + 1) * sw];
            for (d, s) in dst_row.iter_mut().zip(crow.iter()) {
                *d = [wc * s[0], wc * s[1], wc * s[2], wc * s[3]];
            }
            for (ki, &w) in kernel[..r].iter().enumerate() {
                let off = r_is - (ki as isize);
                let s0 = (((y as isize) - off).clamp(0, max_y) as usize) % ring_rows;
                let s1 = (((y as isize) + off).clamp(0, max_y) as usize) % ring_rows;
                let r0 = &ring[s0 * sw..(s0 + 1) * sw];
                let r1 = &ring[s1 * sw..(s1 + 1) * sw];
                for ((d, a), b) in dst_row.iter_mut().zip(r0.iter()).zip(r1.iter()) {
                    d[0] += w * (a[0] + b[0]);
                    d[1] += w * (a[1] + b[1]);
                    d[2] += w * (a[2] + b[2]);
                    d[3] += w * (a[3] + b[3]);
                }
            }
        } else {
            dst_row.fill([0.0; 4]);
            for (ki, &w) in kernel.iter().enumerate() {
                let slot =
                    (((y as isize) + (ki as isize) - r_is).clamp(0, max_y) as usize) % ring_rows;
                let src_row = &ring[slot * sw..(slot + 1) * sw];
                for (d, s) in dst_row.iter_mut().zip(src_row.iter()) {
                    d[0] += w * s[0];
                    d[1] += w * s[1];
                    d[2] += w * s[2];
                    d[3] += w * s[3];
                }
            }
        }
    }
    Ok(())
}

#[inline]
fn convolve_h_row_clamp_safe(
    src_row: &[[f32; 4]],
    dst_row: &mut [[f32; 4]],
    kernel: &[f32],
    symmetric: bool,
) {
    let sw = src_row.len();
    let taps = kernel.len();
    let r = taps / 2;
    let r_isize = r as isize;
    let max_x = (sw - 1) as isize;

    if sw <= 2 * r {
        for (x, out) in dst_row.iter_mut().enumerate() {
            let mut acc = [0.0f32; 4];
            for (ki, &w) in kernel.iter().enumerate() {
                let sx = ((x as isize) + (ki as isize) - r_isize).clamp(0, max_x) as usize;
                let px = src_row[sx];
                acc[0] += w * px[0];
                acc[1] += w * px[1];
                acc[2] += w * px[2];
                acc[3] += w * px[3];
            }
            *out = acc;
        }
        return;
    }

    let interior_end = sw - r;
    for (x, out) in dst_row[..r].iter_mut().enumerate() {
        let mut acc = [0.0f32; 4];
        for (ki, &w) in kernel.iter().enumerate() {
            let sx = ((x as isize) + (ki as isize) - r_isize).clamp(0, max_x) as usize;
            let px = src_row[sx];
            acc[0] += w * px[0];
            acc[1] += w * px[1];
            acc[2] += w * px[2];
            acc[3] += w * px[3];
        }
        *out = acc;
    }

    // Tap-outer / x-inner sweep over the clamped-free interior keeps streams contiguous so LLVM
    // autovectorizes safe Rust cleanly while retaining `#![forbid(unsafe_code)]`; symmetric odd
    // kernels (Gaussian, box) fold mirror pairs into a single multiply per pair.
    let interior_dst = &mut dst_row[r..interior_end];
    let interior_len = interior_dst.len();
    if symmetric {
        let wc = kernel[r];
        let center_slice = &src_row[r..r + interior_len];
        for (d, s) in interior_dst.iter_mut().zip(center_slice.iter()) {
            *d = [wc * s[0], wc * s[1], wc * s[2], wc * s[3]];
        }
        for (ki, &w) in kernel[..r].iter().enumerate() {
            let hi = taps - 1 - ki;
            let lo_slice = &src_row[ki..ki + interior_len];
            let hi_slice = &src_row[hi..hi + interior_len];
            for ((d, a), b) in interior_dst
                .iter_mut()
                .zip(lo_slice.iter())
                .zip(hi_slice.iter())
            {
                d[0] += w * (a[0] + b[0]);
                d[1] += w * (a[1] + b[1]);
                d[2] += w * (a[2] + b[2]);
                d[3] += w * (a[3] + b[3]);
            }
        }
    } else {
        interior_dst.fill([0.0; 4]);
        for (ki, &w) in kernel.iter().enumerate() {
            let tap_slice = &src_row[ki..ki + interior_len];
            for (d, s) in interior_dst.iter_mut().zip(tap_slice.iter()) {
                d[0] += w * s[0];
                d[1] += w * s[1];
                d[2] += w * s[2];
                d[3] += w * s[3];
            }
        }
    }

    for (offset, out) in dst_row[interior_end..].iter_mut().enumerate() {
        let x = interior_end + offset;
        let mut acc = [0.0f32; 4];
        for (ki, &w) in kernel.iter().enumerate() {
            let sx = ((x as isize) + (ki as isize) - r_isize).clamp(0, max_x) as usize;
            let px = src_row[sx];
            acc[0] += w * px[0];
            acc[1] += w * px[1];
            acc[2] += w * px[2];
            acc[3] += w * px[3];
        }
        *out = acc;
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
        BorderMode::Clamp => Some(i.clamp(0, (len - 1) as isize) as usize),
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
