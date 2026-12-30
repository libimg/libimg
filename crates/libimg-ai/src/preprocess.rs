//! Stateless `ImageViewF32` / `RGBA_F32` to `NCHW` tensor preprocessing
//! (`Letterbox` and `CenterCrop`, EXIF orientation, color transfer, and
//! per-channel mean/std normalization) reusing `libimg-ops`.

use libimg_core::{
    AlphaMode, BudgetTracker, ChannelLayout, ImageSpec, ImgError, ImgResult, Orientation,
    ResourceBudget,
};
use libimg_ir::ImageViewF32;
use libimg_ops::color::{eval_unpremul, linear_to_srgb_channel, srgb_to_linear_channel};
use libimg_ops::{BorderMode, ResampleFilter, SpatialOp};
use serde::{Deserialize, Serialize};

use crate::align::{FaceLandmarks5, NormRect, canon_zero_f32, sanitize_rgb_sample};
use crate::tensor::{AiTensor, ColorEncoding, TensorDType, TensorShape};

/// Borrowed `RGBA_F32` raster input carrying its color encoding, EXIF display
/// orientation, and alpha mode (compatible with `libimg_ir::ImageViewF32` and
/// `libimg_core::ImageSpec`).
#[derive(Debug)]
pub struct ImageInput<'a> {
    /// Validated `RGBA_F32` pixel view.
    pub view: ImageViewF32<'a>,
    /// Source color transfer and RGB/BGR channel ordering.
    pub encoding: ColorEncoding,
    /// EXIF/TIFF display orientation to apply before resizing (`Normal` when
    /// already oriented).
    pub orientation: Orientation,
    /// Source alpha interpretation (`Premultiplied` stays premultiplied during
    /// resampling to avoid fringe bleeding, then is unpremultiplied before
    /// color transfer and normalization).
    pub alpha_mode: AlphaMode,
}

impl<'a> ImageInput<'a> {
    /// Wrap an already-oriented straight-alpha [`ImageViewF32`].
    #[inline]
    pub const fn from_view(view: ImageViewF32<'a>, encoding: ColorEncoding) -> Self {
        Self {
            view,
            encoding,
            orientation: Orientation::Normal,
            alpha_mode: AlphaMode::Straight,
        }
    }

    /// Construct from raw `RGBA_F32` dimensions and slice (already oriented,
    /// straight alpha).
    pub fn from_rgba_f32(
        width: u32,
        height: u32,
        pixels: &'a [[f32; 4]],
        encoding: ColorEncoding,
    ) -> ImgResult<Self> {
        Ok(Self::from_view(
            ImageViewF32::new(width, height, pixels)?,
            encoding,
        ))
    }

    /// Construct from a `libimg_core::ImageSpec` and matching 4-channel
    /// `RGBA_F32` or `BGRA_F32` pixels, preserving `spec.color.transfer`,
    /// `spec.orientation`, and `spec.color.alpha`. Fails closed on non-RGBA/BGRA
    /// 4-channel layouts such as `Cmyk`.
    pub fn from_spec(spec: &ImageSpec, pixels: &'a [[f32; 4]]) -> ImgResult<Self> {
        let view = ImageViewF32::from_spec(spec, pixels)?;
        let base = ColorEncoding::from_transfer_fn(spec.color.transfer)?;
        let encoding = match spec.format.layout {
            ChannelLayout::Rgba => base,
            ChannelLayout::Bgra => {
                if base.is_linear() {
                    ColorEncoding::LinearBgr
                } else {
                    ColorEncoding::SrgbBgr
                }
            }
            other => {
                return Err(ImgError::unsupported(
                    format!("ImageInput::from_spec expects Rgba or Bgra layout, got {other:?}"),
                    None,
                ));
            }
        };
        Ok(Self {
            view,
            encoding,
            orientation: spec.orientation.unwrap_or(Orientation::Normal),
            alpha_mode: spec.color.alpha,
        })
    }

    /// Override the EXIF display orientation.
    #[must_use]
    #[inline]
    pub const fn with_orientation(mut self, orientation: Orientation) -> Self {
        self.orientation = orientation;
        self
    }

    /// Override the alpha mode.
    #[must_use]
    #[inline]
    pub const fn with_alpha_mode(mut self, alpha_mode: AlphaMode) -> Self {
        self.alpha_mode = alpha_mode;
        self
    }
}

/// Aspect-preserving resize strategy for [`ImagePreprocess`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum ResizeMode {
    /// Fit the entire oriented image inside `target_width × target_height`,
    /// centering it and filling borders with `pad_rgb` (expressed in
    /// pre-normalization `target_encoding` `[0, 1]` space, then normalized by
    /// `mean` and `std`).
    Letterbox {
        /// Border fill color in `target_encoding` channel order.
        pad_rgb: [f32; 3],
    },
    /// Crop the largest centered aspect-matched rectangle in oriented source
    /// space, then resize directly to `target_width × target_height` (avoiding
    /// huge intermediate buffers on extreme aspect ratios such as `10000 × 1`).
    CenterCrop,
}

/// Exact geometric mapping recorded by [`ImagePreprocess`] so predictions in
/// normalized tensor `[0, 1]` space invert cleanly back to oriented source
/// `[0, 1]` space.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PreprocessTransform {
    /// Oriented source width in pixels.
    pub src_width: u32,
    /// Oriented source height in pixels.
    pub src_height: u32,
    /// Output tensor width in pixels.
    pub dst_width: u32,
    /// Output tensor height in pixels.
    pub dst_height: u32,
    /// Left offset of the active crop in oriented source pixels (`0` for `Letterbox`).
    pub crop_x: u32,
    /// Top offset of the active crop in oriented source pixels (`0` for `Letterbox`).
    pub crop_y: u32,
    /// Width of the active crop in oriented source pixels.
    pub crop_width: u32,
    /// Height of the active crop in oriented source pixels.
    pub crop_height: u32,
    /// Resized active width inside the output tensor.
    pub resized_width: u32,
    /// Resized active height inside the output tensor.
    pub resized_height: u32,
    /// Left padding in output tensor pixels (`0` for `CenterCrop`).
    pub pad_x: u32,
    /// Top padding in output tensor pixels (`0` for `CenterCrop`).
    pub pad_y: u32,
    /// Effective horizontal scale `resized_width / crop_width`.
    pub scale_x: f64,
    /// Effective vertical scale `resized_height / crop_height`.
    pub scale_y: f64,
}

impl PreprocessTransform {
    /// Map a point from oriented source normalized `[0, 1]` coordinates into
    /// output tensor normalized coordinates.
    pub fn map_point_from_source_norm(&self, nx: f32, ny: f32) -> [f32; 2] {
        let sx = f64::from(nx) * f64::from(self.src_width);
        let sy = f64::from(ny) * f64::from(self.src_height);
        let dx = (sx - f64::from(self.crop_x)) * self.scale_x + f64::from(self.pad_x);
        let dy = (sy - f64::from(self.crop_y)) * self.scale_y + f64::from(self.pad_y);
        [
            canon_zero_f32((dx / f64::from(self.dst_width)) as f32),
            canon_zero_f32((dy / f64::from(self.dst_height)) as f32),
        ]
    }

    /// Map a point from output tensor normalized `[0, 1]` coordinates back to
    /// oriented source normalized coordinates (unclamped).
    pub fn map_point_to_source_norm(&self, nx: f32, ny: f32) -> [f32; 2] {
        let dx = f64::from(nx) * f64::from(self.dst_width);
        let dy = f64::from(ny) * f64::from(self.dst_height);
        let sx = (dx - f64::from(self.pad_x)) / self.scale_x + f64::from(self.crop_x);
        let sy = (dy - f64::from(self.pad_y)) / self.scale_y + f64::from(self.crop_y);
        [
            canon_zero_f32((sx / f64::from(self.src_width)) as f32),
            canon_zero_f32((sy / f64::from(self.src_height)) as f32),
        ]
    }

    /// Map a normalized `[x, y, w, h]` rectangle from tensor space back to
    /// oriented source `[0, 1]` space, clamping to `[0, 1]`.
    pub fn map_rect_to_source_norm(&self, rect: NormRect) -> ImgResult<NormRect> {
        rect.validate()?;
        let [x1, y1] = self.map_point_to_source_norm(rect.x, rect.y);
        let [x2, y2] = self.map_point_to_source_norm(rect.x + rect.w, rect.y + rect.h);
        NormRect::from_xyxy_clamped(x1, y1, x2, y2)
    }

    /// Map 5-point landmarks from tensor normalized space back to oriented
    /// source normalized space.
    pub fn map_landmarks_to_source_norm(&self, lm: FaceLandmarks5) -> ImgResult<FaceLandmarks5> {
        lm.validate()?;
        let mut out = [[0.0f32; 2]; 5];
        for (dst, [x, y]) in out.iter_mut().zip(lm.as_array()) {
            *dst = self.map_point_to_source_norm(x, y);
        }
        let mapped = FaceLandmarks5::from_array(out);
        mapped.validate()?;
        Ok(mapped)
    }
}

/// Stateless configuration converting an [`ImageInput`] (or batch) into a
/// normalized `NCHW` `[N, 3, target_height, target_width]` [`AiTensor`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ImagePreprocess {
    /// Output tensor width in pixels.
    pub target_width: u32,
    /// Output tensor height in pixels.
    pub target_height: u32,
    /// Resize and framing mode.
    pub mode: ResizeMode,
    /// Resampling kernel delegated to `libimg_ops::SpatialOp`.
    pub filter: ResampleFilter,
    /// Target transfer function and channel order (`RGB` or `BGR`).
    pub target_encoding: ColorEncoding,
    /// Per-channel mean subtracted after converting to `target_encoding`.
    pub mean: [f32; 3],
    /// Per-channel positive standard deviation divisor.
    pub std: [f32; 3],
}

impl ImagePreprocess {
    /// Construct a `Letterbox` preprocessor with bilinear resampling, sRGB RGB,
    /// `pad_rgb` border fill, and identity normalization (`mean = 0, std = 1`).
    pub const fn letterbox(target_width: u32, target_height: u32, pad_rgb: [f32; 3]) -> Self {
        Self {
            target_width,
            target_height,
            mode: ResizeMode::Letterbox { pad_rgb },
            filter: ResampleFilter::Bilinear,
            target_encoding: ColorEncoding::SrgbRgb,
            mean: [0.0, 0.0, 0.0],
            std: [1.0, 1.0, 1.0],
        }
    }

    /// Construct a `CenterCrop` preprocessor with bilinear resampling, sRGB RGB,
    /// and identity normalization (`mean = 0, std = 1`).
    pub const fn center_crop(target_width: u32, target_height: u32) -> Self {
        Self {
            target_width,
            target_height,
            mode: ResizeMode::CenterCrop,
            filter: ResampleFilter::Bilinear,
            target_encoding: ColorEncoding::SrgbRgb,
            mean: [0.0, 0.0, 0.0],
            std: [1.0, 1.0, 1.0],
        }
    }

    /// Set per-channel `mean` and `std` normalization parameters.
    #[must_use]
    #[inline]
    pub const fn with_normalize(mut self, mean: [f32; 3], std: [f32; 3]) -> Self {
        self.mean = mean;
        self.std = std;
        self
    }

    /// Set the target color encoding.
    #[must_use]
    #[inline]
    pub const fn with_encoding(mut self, target_encoding: ColorEncoding) -> Self {
        self.target_encoding = target_encoding;
        self
    }

    /// Set the resampling filter.
    #[must_use]
    #[inline]
    pub const fn with_filter(mut self, filter: ResampleFilter) -> Self {
        self.filter = filter;
        self
    }

    /// Validate configuration parameters.
    pub fn validate(&self) -> ImgResult<()> {
        if self.target_width == 0 || self.target_height == 0 {
            return Err(ImgError::malformed(
                "ImagePreprocess target dimensions must be strictly positive",
                None,
            ));
        }
        if let ResizeMode::Letterbox { pad_rgb } = self.mode
            && !pad_rgb.iter().all(|v| v.is_finite())
        {
            return Err(ImgError::malformed(
                "ImagePreprocess pad_rgb must be finite",
                None,
            ));
        }
        for c in 0..3 {
            if !self.mean[c].is_finite() {
                return Err(ImgError::malformed(
                    format!("ImagePreprocess mean[{c}] must be finite"),
                    None,
                ));
            }
            if !self.std[c].is_finite() || self.std[c] <= 0.0 || !(1.0 / self.std[c]).is_finite() {
                return Err(ImgError::malformed(
                    format!(
                        "ImagePreprocess std[{c}] must be finite, positive, and have a finite reciprocal (got {})",
                        self.std[c]
                    ),
                    None,
                ));
            }
        }
        Ok(())
    }

    /// Preprocess a single [`ImageInput`] into a `[1, 3, H, W]` [`AiTensor`]
    /// and its exact [`PreprocessTransform`].
    pub fn apply(
        &self,
        input: &ImageInput<'_>,
        budget: &ResourceBudget,
    ) -> ImgResult<(AiTensor, PreprocessTransform)> {
        budget.validate()?;
        self.validate()?;
        let _ = budget.check_dimensions(self.target_width, self.target_height)?;

        let shape = TensorShape::new(vec![
            1,
            3,
            self.target_height as usize,
            self.target_width as usize,
        ])?;
        let out_bytes = shape.check_budget(TensorDType::F32, budget)?;
        let tracker = BudgetTracker::new(budget.clone());
        tracker.try_alloc(out_bytes)?;
        let mut data = vec![0.0f32; shape.numel()];
        let tf = self.apply_into_chw(input, &mut data, &tracker)?;
        Ok((AiTensor::from_vec(shape, data)?, tf))
    }

    /// Preprocess a non-empty batch of [`ImageInput`]s into a `[N, 3, H, W]`
    /// [`AiTensor`] and one [`PreprocessTransform`] per image.
    pub fn apply_batch(
        &self,
        inputs: &[ImageInput<'_>],
        budget: &ResourceBudget,
    ) -> ImgResult<(AiTensor, Vec<PreprocessTransform>)> {
        budget.validate()?;
        self.validate()?;
        if inputs.is_empty() {
            return Err(ImgError::malformed(
                "ImagePreprocess::apply_batch requires at least one image",
                None,
            ));
        }
        let _ = budget.check_dimensions(self.target_width, self.target_height)?;
        let shape = TensorShape::new(vec![
            inputs.len(),
            3,
            self.target_height as usize,
            self.target_width as usize,
        ])?;
        let out_bytes = shape.check_budget(TensorDType::F32, budget)?;
        let tracker = BudgetTracker::new(budget.clone());
        tracker.try_alloc(out_bytes)?;

        let chw_len = 3 * (self.target_height as usize) * (self.target_width as usize);
        let mut data = vec![0.0f32; shape.numel()];
        let mut transforms = Vec::with_capacity(inputs.len());
        for (input, slot) in inputs.iter().zip(data.chunks_exact_mut(chw_len)) {
            transforms.push(self.apply_into_chw(input, slot, &tracker)?);
        }
        Ok((AiTensor::from_vec(shape, data)?, transforms))
    }

    fn apply_into_chw(
        &self,
        input: &ImageInput<'_>,
        dst_chw: &mut [f32],
        tracker: &BudgetTracker,
    ) -> ImgResult<PreprocessTransform> {
        let budget = tracker.budget();
        let raw_w = input.view.width;
        let raw_h = input.view.height;
        let raw_px = budget.check_dimensions(raw_w, raw_h)?;
        if input.view.pixels.len() as u64 != raw_px {
            return Err(ImgError::malformed_bounds(
                "ImageInput pixel slice length does not match dimensions",
                None,
                raw_px,
                input.view.pixels.len() as u64,
            ));
        }

        // Step 1: apply EXIF orientation via libimg_ops::SpatialOp when needed.
        let mut owned: Option<(Vec<[f32; 4]>, u64)> = None;
        let mut cur_w = raw_w;
        let mut cur_h = raw_h;
        for op in orientation_ops(input.orientation) {
            let (nw, nh) = op.output_dims(cur_w, cur_h)?;
            let px = budget.check_dimensions(nw, nh)?;
            let bytes = rgba_bytes(px)?;
            tracker.try_alloc(bytes)?;
            let mut next = vec![[0.0f32; 4]; px as usize];
            let src_slice = owned
                .as_ref()
                .map_or(input.view.pixels, |(v, _)| v.as_slice());
            op.apply_rgba_f32_into(cur_w, cur_h, src_slice, nw, nh, &mut next)?;
            if let Some((_, prev_bytes)) = owned.replace((next, bytes)) {
                tracker.free(prev_bytes);
            }
            cur_w = nw;
            cur_h = nh;
        }

        let src_w = cur_w;
        let src_h = cur_h;
        let dw = self.target_width;
        let dh = self.target_height;

        // Step 2: compute framing geometry.
        let (crop_x, crop_y, crop_w, crop_h, rw, rh, pad_x, pad_y, pad_rgb) = match self.mode {
            ResizeMode::Letterbox { pad_rgb } => {
                let scale =
                    (f64::from(dw) / f64::from(src_w)).min(f64::from(dh) / f64::from(src_h));
                let rw = ((f64::from(src_w) * scale).round() as u64).clamp(1, u64::from(dw)) as u32;
                let rh = ((f64::from(src_h) * scale).round() as u64).clamp(1, u64::from(dh)) as u32;
                let px = (dw - rw) / 2;
                let py = (dh - rh) / 2;
                (0, 0, src_w, src_h, rw, rh, px, py, pad_rgb)
            }
            ResizeMode::CenterCrop => {
                let src_aspect = f64::from(src_w) / f64::from(src_h);
                let dst_aspect = f64::from(dw) / f64::from(dh);
                let (cw, ch) = if src_aspect > dst_aspect {
                    let cw = ((f64::from(src_h) * dst_aspect).round() as u64)
                        .clamp(1, u64::from(src_w)) as u32;
                    (cw, src_h)
                } else {
                    let ch = ((f64::from(src_w) / dst_aspect).round() as u64)
                        .clamp(1, u64::from(src_h)) as u32;
                    (src_w, ch)
                };
                let cx = (src_w - cw) / 2;
                let cy = (src_h - ch) / 2;
                (cx, cy, cw, ch, dw, dh, 0, 0, [0.0, 0.0, 0.0])
            }
        };

        // Step 3: crop in oriented source space when CenterCrop narrows bounds.
        if crop_x != 0 || crop_y != 0 || crop_w != cur_w || crop_h != cur_h {
            let crop_op = SpatialOp::Crop {
                x: crop_x,
                y: crop_y,
                width: crop_w,
                height: crop_h,
            };
            let px = budget.check_dimensions(crop_w, crop_h)?;
            let bytes = rgba_bytes(px)?;
            tracker.try_alloc(bytes)?;
            let mut next = vec![[0.0f32; 4]; px as usize];
            let src_slice = owned
                .as_ref()
                .map_or(input.view.pixels, |(v, _)| v.as_slice());
            crop_op.apply_rgba_f32_into(cur_w, cur_h, src_slice, crop_w, crop_h, &mut next)?;
            if let Some((_, prev_bytes)) = owned.replace((next, bytes)) {
                tracker.free(prev_bytes);
            }
            cur_w = crop_w;
            cur_h = crop_h;
        }

        // Step 4: resize via libimg_ops::SpatialOp when dimensions differ.
        if rw != cur_w || rh != cur_h {
            let resize_op = match self.filter {
                ResampleFilter::Bilinear => SpatialOp::BilinearResize {
                    dst_width: rw,
                    dst_height: rh,
                    border: BorderMode::Clamp,
                },
                ResampleFilter::Bicubic => SpatialOp::BicubicResize {
                    dst_width: rw,
                    dst_height: rh,
                    border: BorderMode::Clamp,
                },
                ResampleFilter::Lanczos3 => SpatialOp::Lanczos3Resize {
                    dst_width: rw,
                    dst_height: rh,
                    border: BorderMode::Clamp,
                },
            };
            let px = budget.check_dimensions(rw, rh)?;
            let bytes = rgba_bytes(px)?;
            tracker.try_alloc(bytes)?;
            let mut next = vec![[0.0f32; 4]; px as usize];
            let src_slice = owned
                .as_ref()
                .map_or(input.view.pixels, |(v, _)| v.as_slice());
            resize_op.apply_rgba_f32_into(cur_w, cur_h, src_slice, rw, rh, &mut next)?;
            if let Some((_, prev_bytes)) = owned.replace((next, bytes)) {
                tracker.free(prev_bytes);
            }
        }

        // Step 5: write normalized CHW planes (with padding for Letterbox).
        let dw_u = dw as usize;
        let dh_u = dh as usize;
        let plane = dw_u * dh_u;
        let (p0, rest) = dst_chw.split_at_mut(plane);
        let (p1, p2) = rest.split_at_mut(plane);

        let inv_std = [1.0 / self.std[0], 1.0 / self.std[1], 1.0 / self.std[2]];
        if rw != dw || rh != dh {
            p0.fill(sanitize_rgb_sample(
                (pad_rgb[0] - self.mean[0]) * inv_std[0],
            ));
            p1.fill(sanitize_rgb_sample(
                (pad_rgb[1] - self.mean[1]) * inv_std[1],
            ));
            p2.fill(sanitize_rgb_sample(
                (pad_rgb[2] - self.mean[2]) * inv_std[2],
            ));
        }

        let active = owned
            .as_ref()
            .map_or(input.view.pixels, |(v, _)| v.as_slice());
        let rw_u = rw as usize;
        let rh_u = rh as usize;
        let px_u = pad_x as usize;
        let py_u = pad_y as usize;
        let swap_rb = input.encoding.is_bgr() != self.target_encoding.is_bgr();
        let src_lin = input.encoding.is_linear();
        let dst_lin = self.target_encoding.is_linear();
        let unpremul = input.alpha_mode == AlphaMode::Premultiplied;

        for y in 0..rh_u {
            let src_row = &active[y * rw_u..(y + 1) * rw_u];
            let dst_off = (py_u + y) * dw_u + px_u;
            for (x, &raw_px) in src_row.iter().enumerate() {
                let px = if unpremul {
                    eval_unpremul(raw_px)
                } else {
                    raw_px
                };
                let mut c0 = sanitize_rgb_sample(px[0]);
                let mut c1 = sanitize_rgb_sample(px[1]);
                let mut c2 = sanitize_rgb_sample(px[2]);
                if src_lin != dst_lin {
                    if dst_lin {
                        c0 = sanitize_rgb_sample(srgb_to_linear_channel(c0));
                        c1 = sanitize_rgb_sample(srgb_to_linear_channel(c1));
                        c2 = sanitize_rgb_sample(srgb_to_linear_channel(c2));
                    } else {
                        c0 = sanitize_rgb_sample(linear_to_srgb_channel(c0));
                        c1 = sanitize_rgb_sample(linear_to_srgb_channel(c1));
                        c2 = sanitize_rgb_sample(linear_to_srgb_channel(c2));
                    }
                }
                if swap_rb {
                    core::mem::swap(&mut c0, &mut c2);
                }
                let di = dst_off + x;
                p0[di] = sanitize_rgb_sample((c0 - self.mean[0]) * inv_std[0]);
                p1[di] = sanitize_rgb_sample((c1 - self.mean[1]) * inv_std[1]);
                p2[di] = sanitize_rgb_sample((c2 - self.mean[2]) * inv_std[2]);
            }
        }

        if let Some((_, prev_bytes)) = owned {
            tracker.free(prev_bytes);
        }

        Ok(PreprocessTransform {
            src_width: src_w,
            src_height: src_h,
            dst_width: dw,
            dst_height: dh,
            crop_x,
            crop_y,
            crop_width: crop_w,
            crop_height: crop_h,
            resized_width: rw,
            resized_height: rh,
            pad_x,
            pad_y,
            scale_x: f64::from(rw) / f64::from(crop_w),
            scale_y: f64::from(rh) / f64::from(crop_h),
        })
    }
}

#[inline]
fn rgba_bytes(pixels: u64) -> ImgResult<u64> {
    pixels
        .checked_mul(16)
        .ok_or_else(|| ImgError::overflow("preprocess_rgba_bytes", Some(pixels), Some(16)))
}

fn orientation_ops(orientation: Orientation) -> &'static [SpatialOp] {
    match orientation {
        Orientation::Normal => &[],
        Orientation::FlipHorizontal => &[SpatialOp::Flip {
            horizontal: true,
            vertical: false,
        }],
        Orientation::Rotate180 => &[SpatialOp::Rotate90 { quarter_turns: 2 }],
        Orientation::FlipVertical => &[SpatialOp::Flip {
            horizontal: false,
            vertical: true,
        }],
        Orientation::Transpose => &[
            SpatialOp::Rotate90 { quarter_turns: 1 },
            SpatialOp::Flip {
                horizontal: true,
                vertical: false,
            },
        ],
        Orientation::Rotate90 => &[SpatialOp::Rotate90 { quarter_turns: 1 }],
        Orientation::Transverse => &[
            SpatialOp::Rotate90 { quarter_turns: 1 },
            SpatialOp::Flip {
                horizontal: false,
                vertical: true,
            },
        ],
        Orientation::Rotate270 => &[SpatialOp::Rotate90 { quarter_turns: 3 }],
    }
}
