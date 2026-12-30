//! Oriented normalized bounding rectangles, 5-point facial landmarks, and exact
//! 2D Umeyama (1991) similarity alignment with bilinear warping.
//!
//! Reference: S. Umeyama, "Least-Squares Estimation of Transformation
//! Parameters Between Two Point Patterns", IEEE TPAMI 13(4):376–380, 1991.

use libimg_core::{ImgError, ImgResult, ResourceBudget};
use libimg_ir::ImageViewF32;
use libimg_ops::BorderMode;
use libimg_ops::spatial::resolve_border_coord;
use serde::{Deserialize, Serialize};

/// Canonical ArcFace aligned face crop edge length in pixels (`112 × 112`).
pub const ARCFACE_112_SIZE: u32 = 112;

/// Minimum allowed similarity scale factor in [`SimilarityAlign`].
pub const MIN_ALIGN_SCALE: f64 = 1.0e-6;

/// Maximum allowed similarity scale factor in [`SimilarityAlign`].
pub const MAX_ALIGN_SCALE: f64 = 1.0e6;

/// Minimum centered landmark span (`max |dx|, |dy|`) before treating points as
/// coincident/degenerate.
const MIN_LANDMARK_SPAN: f64 = 1.0e-9;

/// Minimum scale-invariant `det(C) / tr(C)^2` ratio for 2D landmark covariance
/// (`lambda_min * lambda_max / (lambda_min + lambda_max)^2`). Rejects collinear
/// and near-collinear point sets (`sigma_min / sigma_max <= ~1e-5`).
const MIN_COLLINEAR_DET_RATIO: f64 = 1.0e-10;

/// Minimum ratio `tr(D S) / sqrt(var_x * var_y)` required for a unique proper
/// rotation (`det(R) = +1`), rejecting isotropic pure reflections.
const MIN_PROPER_TRACE_RATIO: f64 = 1.0e-12;

/// Canonical 5-point ArcFace `112 × 112` reference landmarks in pixel
/// coordinates (`left_eye, right_eye, nose, mouth_left, mouth_right`).
pub const ARCFACE_112_TEMPLATE: FaceLandmarks5 = FaceLandmarks5 {
    left_eye: [38.2946, 51.6963],
    right_eye: [73.5318, 51.5014],
    nose: [56.0252, 71.7366],
    mouth_left: [41.5493, 92.3655],
    mouth_right: [70.7299, 92.2041],
};

#[inline]
pub(crate) fn canon_zero_f32(v: f32) -> f32 {
    if v == 0.0 { 0.0 } else { v }
}

#[inline]
pub(crate) fn sanitize_rgb_sample(v: f32) -> f32 {
    if v.is_finite() {
        canon_zero_f32(v)
    } else {
        0.0
    }
}

/// Axis-aligned bounding box `[x, y, w, h]` in oriented normalized `[0, 1]`
/// image coordinates (`x, y` top-left, `w, h >= 0`, `x + w <= 1`, `y + h <= 1`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NormRect {
    /// Left edge in `[0, 1]`.
    pub x: f32,
    /// Top edge in `[0, 1]`.
    pub y: f32,
    /// Width in `[0, 1 - x]`.
    pub w: f32,
    /// Height in `[0, 1 - y]`.
    pub h: f32,
}

impl NormRect {
    /// Construct and validate a [`NormRect`] in oriented `[0, 1]` space.
    pub fn new(x: f32, y: f32, w: f32, h: f32) -> ImgResult<Self> {
        let rect = Self {
            x: canon_zero_f32(x),
            y: canon_zero_f32(y),
            w: canon_zero_f32(w),
            h: canon_zero_f32(h),
        };
        rect.validate()?;
        Ok(rect)
    }

    /// Construct a [`NormRect`] from finite `[x1, y1, x2, y2]` coordinates,
    /// clamping both corners into `[0, 1]` and collapsing inverted spans to `0`.
    pub fn from_xyxy_clamped(x1: f32, y1: f32, x2: f32, y2: f32) -> ImgResult<Self> {
        if !(x1.is_finite() && y1.is_finite() && x2.is_finite() && y2.is_finite()) {
            return Err(ImgError::malformed(
                "NormRect coordinates must be finite",
                None,
            ));
        }
        let cx1 = canon_zero_f32(x1.clamp(0.0, 1.0));
        let cy1 = canon_zero_f32(y1.clamp(0.0, 1.0));
        let cx2 = canon_zero_f32(x2.clamp(0.0, 1.0));
        let cy2 = canon_zero_f32(y2.clamp(0.0, 1.0));
        let w = clamp_span_f32(cx1, (cx2 - cx1).max(0.0));
        let h = clamp_span_f32(cy1, (cy2 - cy1).max(0.0));
        Ok(Self {
            x: cx1,
            y: cy1,
            w,
            h,
        })
    }

    /// Validate finiteness and `[0, 1]` containment (`x + w <= 1`, `y + h <= 1`).
    pub fn validate(&self) -> ImgResult<()> {
        if !(self.x.is_finite() && self.y.is_finite() && self.w.is_finite() && self.h.is_finite()) {
            return Err(ImgError::malformed(
                "NormRect fields must all be finite",
                None,
            ));
        }
        if self.x < 0.0 || self.y < 0.0 || self.w < 0.0 || self.h < 0.0 {
            return Err(ImgError::malformed(
                format!(
                    "NormRect fields must be non-negative, got [{}, {}, {}, {}]",
                    self.x, self.y, self.w, self.h
                ),
                None,
            ));
        }
        if f64::from(self.x) + f64::from(self.w) > 1.0
            || f64::from(self.y) + f64::from(self.h) > 1.0
        {
            return Err(ImgError::malformed(
                format!(
                    "NormRect [{}, {}, {}, {}] exceeds normalized [0, 1] bounds",
                    self.x, self.y, self.w, self.h
                ),
                None,
            ));
        }
        Ok(())
    }

    /// Return `[x, y, w, h]` as an array.
    #[inline]
    pub const fn as_array(self) -> [f32; 4] {
        [self.x, self.y, self.w, self.h]
    }

    /// Normalized area `w * h` computed in `f64` and returned as `f32`.
    #[inline]
    pub fn area(self) -> f32 {
        (f64::from(self.w) * f64::from(self.h)) as f32
    }

    /// Convert to floating-point pixel rectangle `[x, y, w, h]` for an image
    /// of size `width × height`.
    #[inline]
    pub fn to_pixel_rect(self, width: u32, height: u32) -> [f32; 4] {
        let wf = f64::from(width);
        let hf = f64::from(height);
        [
            (f64::from(self.x) * wf) as f32,
            (f64::from(self.y) * hf) as f32,
            (f64::from(self.w) * wf) as f32,
            (f64::from(self.h) * hf) as f32,
        ]
    }

    /// Strictly finite intersection-over-union in `[0.0, 1.0]`, computed in
    /// `f64`. Returns `0.0` for disjoint, zero-area, or non-finite inputs.
    pub fn iou(self, other: Self) -> f32 {
        let ax1 = f64::from(self.x);
        let ay1 = f64::from(self.y);
        let aw = f64::from(self.w);
        let ah = f64::from(self.h);
        let bx1 = f64::from(other.x);
        let by1 = f64::from(other.y);
        let bw = f64::from(other.w);
        let bh = f64::from(other.h);

        if !(ax1.is_finite()
            && ay1.is_finite()
            && aw.is_finite()
            && ah.is_finite()
            && bx1.is_finite()
            && by1.is_finite()
            && bw.is_finite()
            && bh.is_finite())
            || aw <= 0.0
            || ah <= 0.0
            || bw <= 0.0
            || bh <= 0.0
        {
            return 0.0;
        }

        let ix1 = ax1.max(bx1);
        let iy1 = ay1.max(by1);
        let ix2 = (ax1 + aw).min(bx1 + bw);
        let iy2 = (ay1 + ah).min(by1 + bh);
        let iw = ix2 - ix1;
        let ih = iy2 - iy1;
        if iw <= 0.0 || ih <= 0.0 {
            return 0.0;
        }
        let inter = iw * ih;
        let union = aw * ah + bw * bh - inter;
        if !union.is_finite() || union <= 0.0 {
            return 0.0;
        }
        let ratio = (inter / union).clamp(0.0, 1.0);
        canon_zero_f32(ratio as f32)
    }
}

#[inline]
fn clamp_span_f32(origin: f32, span: f32) -> f32 {
    let max_s = (1.0 - f64::from(origin)).max(0.0) as f32;
    let mut s = canon_zero_f32(span.clamp(0.0, max_s));
    while s > 0.0 && f64::from(origin) + f64::from(s) > 1.0 {
        s = s.next_down();
    }
    canon_zero_f32(s)
}

/// Ordered 5-point facial landmarks `(left_eye, right_eye, nose, mouth_left,
/// mouth_right)` in either pixel or oriented normalized `[0, 1]` coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FaceLandmarks5 {
    /// Left eye center `[x, y]`.
    pub left_eye: [f32; 2],
    /// Right eye center `[x, y]`.
    pub right_eye: [f32; 2],
    /// Nose tip `[x, y]`.
    pub nose: [f32; 2],
    /// Left mouth corner `[x, y]`.
    pub mouth_left: [f32; 2],
    /// Right mouth corner `[x, y]`.
    pub mouth_right: [f32; 2],
}

impl FaceLandmarks5 {
    /// Construct from `[left_eye, right_eye, nose, mouth_left, mouth_right]`.
    #[inline]
    pub const fn from_array(pts: [[f32; 2]; 5]) -> Self {
        Self {
            left_eye: pts[0],
            right_eye: pts[1],
            nose: pts[2],
            mouth_left: pts[3],
            mouth_right: pts[4],
        }
    }

    /// Return landmarks as `[left_eye, right_eye, nose, mouth_left, mouth_right]`.
    #[inline]
    pub const fn as_array(self) -> [[f32; 2]; 5] {
        [
            self.left_eye,
            self.right_eye,
            self.nose,
            self.mouth_left,
            self.mouth_right,
        ]
    }

    /// Validate that all 10 coordinates are finite.
    pub fn validate(&self) -> ImgResult<()> {
        for (i, [x, y]) in self.as_array().into_iter().enumerate() {
            if !x.is_finite() || !y.is_finite() {
                return Err(ImgError::malformed(
                    format!("landmark {i} contains non-finite coordinate [{x}, {y}]"),
                    None,
                ));
            }
        }
        Ok(())
    }

    /// Scale normalized `[0, 1]` landmarks to pixel coordinates `[x * w, y * h]`.
    pub fn to_pixels(self, width: u32, height: u32) -> ImgResult<Self> {
        self.validate()?;
        if width == 0 || height == 0 {
            return Err(ImgError::malformed(
                "image dimensions must be strictly positive for landmark scaling",
                None,
            ));
        }
        let wf = f64::from(width);
        let hf = f64::from(height);
        let mut out = [[0.0f32; 2]; 5];
        for (dst, [x, y]) in out.iter_mut().zip(self.as_array()) {
            let px = (f64::from(x) * wf) as f32;
            let py = (f64::from(y) * hf) as f32;
            if !px.is_finite() || !py.is_finite() {
                return Err(ImgError::malformed(
                    "scaled landmark coordinate overflowed f32",
                    None,
                ));
            }
            *dst = [px, py];
        }
        Ok(Self::from_array(out))
    }

    /// Convert to `f64` point array.
    #[inline]
    pub fn to_f64_array(self) -> [[f64; 2]; 5] {
        let a = self.as_array();
        [
            [f64::from(a[0][0]), f64::from(a[0][1])],
            [f64::from(a[1][0]), f64::from(a[1][1])],
            [f64::from(a[2][0]), f64::from(a[2][1])],
            [f64::from(a[3][0]), f64::from(a[3][1])],
            [f64::from(a[4][0]), f64::from(a[4][1])],
        ]
    }
}

/// Proper 2D similarity transform (`det(R) = +1`, no reflection):
/// `y = scale * [[cos_theta, -sin_theta], [sin_theta, cos_theta]] * x + [tx, ty]`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SimilarityTransform2D {
    /// Positive isotropic scale factor.
    pub scale: f64,
    /// Cosine of counter-clockwise rotation angle.
    pub cos_theta: f64,
    /// Sine of counter-clockwise rotation angle.
    pub sin_theta: f64,
    /// Horizontal translation.
    pub tx: f64,
    /// Vertical translation.
    pub ty: f64,
}

impl SimilarityTransform2D {
    /// Return the forward `2 × 3` affine matrix `[[a, -b, tx], [b, a, ty]]`.
    #[inline]
    pub fn matrix_2x3(self) -> [[f64; 3]; 2] {
        let a = self.scale * self.cos_theta;
        let b = self.scale * self.sin_theta;
        [[a, -b, self.tx], [b, a, self.ty]]
    }

    /// Transform a 2D point from source to destination space.
    #[inline]
    pub fn apply(self, p: [f64; 2]) -> [f64; 2] {
        let a = self.scale * self.cos_theta;
        let b = self.scale * self.sin_theta;
        [a * p[0] - b * p[1] + self.tx, b * p[0] + a * p[1] + self.ty]
    }

    /// Compute the exact inverse proper similarity transform (`dst -> src`).
    pub fn inverse(self) -> ImgResult<Self> {
        if !(self.scale.is_finite()
            && self.cos_theta.is_finite()
            && self.sin_theta.is_finite()
            && self.tx.is_finite()
            && self.ty.is_finite())
            || self.scale <= 0.0
        {
            return Err(ImgError::malformed(
                "cannot invert non-finite or non-positive-scale SimilarityTransform2D",
                None,
            ));
        }
        let rot_norm_sq = self.cos_theta * self.cos_theta + self.sin_theta * self.sin_theta;
        if !rot_norm_sq.is_finite() || (rot_norm_sq - 1.0).abs() > 1.0e-6 {
            return Err(ImgError::malformed(
                "cannot invert SimilarityTransform2D with non-unit rotation (cos^2 + sin^2 != 1)",
                None,
            ));
        }
        let inv_s = 1.0 / self.scale;
        let inv_c = self.cos_theta;
        let inv_sin = -self.sin_theta;
        let a = inv_s * inv_c;
        let b = inv_s * inv_sin;
        let inv_tx = -(a * self.tx - b * self.ty);
        let inv_ty = -(b * self.tx + a * self.ty);
        if !(inv_s.is_finite() && inv_tx.is_finite() && inv_ty.is_finite()) {
            return Err(ImgError::malformed(
                "inverted SimilarityTransform2D is non-finite",
                None,
            ));
        }
        Ok(Self {
            scale: inv_s,
            cos_theta: inv_c,
            sin_theta: inv_sin,
            tx: inv_tx,
            ty: inv_ty,
        })
    }
}

/// Output of a [`SimilarityAlign`] bilinear face warp.
#[derive(Debug, Clone, PartialEq)]
pub struct AlignedCrop {
    /// Output width in pixels.
    pub width: u32,
    /// Output height in pixels.
    pub height: u32,
    /// Dense row-major `RGBA_F32` pixels (`width * height`).
    pub pixels: Vec<[f32; 4]>,
    /// Forward `src -> dst` similarity transform estimated by Umeyama.
    pub transform: SimilarityTransform2D,
}

impl AlignedCrop {
    /// Borrow the warped crop as a validated [`ImageViewF32`].
    pub fn as_view(&self) -> ImgResult<ImageViewF32<'_>> {
        ImageViewF32::new(self.width, self.height, &self.pixels)
    }
}

/// Stateless 5-point Umeyama similarity aligner and bilinear affine warper.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SimilarityAlign {
    /// Destination crop width in pixels.
    pub out_width: u32,
    /// Destination crop height in pixels.
    pub out_height: u32,
    /// Canonical destination 5-point template in destination pixel coordinates.
    pub template: FaceLandmarks5,
    /// Out-of-bounds sampling behavior during inverse bilinear warp.
    pub border: BorderMode,
    /// Fill pixel used when `border == BorderMode::Zero` and a sample falls OOB.
    pub fill_rgba: [f32; 4],
}

impl Default for SimilarityAlign {
    fn default() -> Self {
        Self::arcface_112()
    }
}

impl SimilarityAlign {
    /// Canonical `112 × 112` ArcFace 5-point aligner with zero border fill.
    #[inline]
    pub const fn arcface_112() -> Self {
        Self {
            out_width: ARCFACE_112_SIZE,
            out_height: ARCFACE_112_SIZE,
            template: ARCFACE_112_TEMPLATE,
            border: BorderMode::Zero,
            fill_rgba: [0.0, 0.0, 0.0, 1.0],
        }
    }

    /// Validate aligner dimensions, template finiteness, and fill color.
    pub fn validate(&self) -> ImgResult<()> {
        if self.out_width == 0 || self.out_height == 0 {
            return Err(ImgError::malformed(
                "SimilarityAlign output dimensions must be strictly positive",
                None,
            ));
        }
        self.template.validate()?;
        if !self.fill_rgba.iter().all(|v| v.is_finite()) {
            return Err(ImgError::malformed(
                "SimilarityAlign fill_rgba must be finite",
                None,
            ));
        }
        Ok(())
    }

    /// Estimate the exact 2D Umeyama proper similarity transform (`det(R) = +1`)
    /// minimizing `(1/5) sum_i ||dst_i - (s R src_i + t)||^2` in `f64`.
    ///
    /// Fails closed on non-finite, coincident, collinear, or
    /// isotropic-pure-reflection point sets, or when the resulting scale falls
    /// outside `[MIN_ALIGN_SCALE, MAX_ALIGN_SCALE]`.
    pub fn estimate_umeyama_5pt(
        src: &[[f64; 2]; 5],
        dst: &[[f64; 2]; 5],
    ) -> ImgResult<SimilarityTransform2D> {
        let src_n = normalize_centered_5(src, "source")?;
        let dst_n = normalize_centered_5(dst, "template")?;
        let (mu_x, span_x, nx, var_x) = (src_n.mean, src_n.span, src_n.points, src_n.variance);
        let (mu_y, span_y, ny, var_y) = (dst_n.mean, dst_n.span, dst_n.points, dst_n.variance);

        // Cross-covariance Sigma = (1/5) sum_i ny_i * nx_i^T = [[a, b], [c, d]].
        let mut a = 0.0f64;
        let mut b = 0.0f64;
        let mut c = 0.0f64;
        let mut d = 0.0f64;
        for i in 0..5 {
            a += ny[i][0] * nx[i][0];
            b += ny[i][0] * nx[i][1];
            c += ny[i][1] * nx[i][0];
            d += ny[i][1] * nx[i][1];
        }
        a *= 0.2;
        b *= 0.2;
        c *= 0.2;
        d *= 0.2;

        // Exact 2D Umeyama identity for proper rotation R = [[cos, -sin], [sin, cos]]:
        //   r = hypot(a + d, c - b) = sqrt(||Sigma||_F^2 + 2 det(Sigma))
        //     = sigma_1 + sign(det(Sigma)) * sigma_2 = tr(D S).
        let p = a + d;
        let q = c - b;
        let r = p.hypot(q);
        let denom_ref = (var_x * var_y).sqrt();
        if !r.is_finite() || !denom_ref.is_finite() || r <= MIN_PROPER_TRACE_RATIO * denom_ref {
            return Err(ImgError::malformed(
                "degenerate 5-point landmarks: proper Umeyama rotation is undefined (zero trace / isotropic reflection)",
                None,
            ));
        }

        let cos_theta = p / r;
        let sin_theta = q / r;
        let scale = (r / var_x) * (span_y / span_x);
        if !scale.is_finite() || !(MIN_ALIGN_SCALE..=MAX_ALIGN_SCALE).contains(&scale) {
            return Err(ImgError::malformed(
                format!(
                    "Umeyama similarity scale {scale} outside [{MIN_ALIGN_SCALE}, {MAX_ALIGN_SCALE}]"
                ),
                None,
            ));
        }

        let sa = scale * cos_theta;
        let sb = scale * sin_theta;
        let tx = mu_y[0] - (sa * mu_x[0] - sb * mu_x[1]);
        let ty = mu_y[1] - (sb * mu_x[0] + sa * mu_x[1]);
        if !(cos_theta.is_finite() && sin_theta.is_finite() && tx.is_finite() && ty.is_finite()) {
            return Err(ImgError::malformed(
                "Umeyama similarity transform produced non-finite parameters",
                None,
            ));
        }

        let tf = SimilarityTransform2D {
            scale,
            cos_theta,
            sin_theta,
            tx,
            ty,
        };
        // Ensure inverse is also strictly finite before returning.
        let _ = tf.inverse()?;
        Ok(tf)
    }

    /// Estimate the similarity transform from source pixel landmarks to
    /// `self.template`.
    pub fn estimate(&self, landmarks_px: &FaceLandmarks5) -> ImgResult<SimilarityTransform2D> {
        self.validate()?;
        landmarks_px.validate()?;
        Self::estimate_umeyama_5pt(&landmarks_px.to_f64_array(), &self.template.to_f64_array())
    }

    /// Warp an oriented `RGBA_F32` [`ImageViewF32`] using source pixel-space
    /// 5-point landmarks into an `out_width × out_height` bilinear crop.
    ///
    /// Non-finite source pixel channels are sanitized to `0.0` so the output
    /// never contains `NaN` or `±Inf`.
    pub fn warp_rgba_f32(
        &self,
        src: &ImageViewF32<'_>,
        landmarks_px: &FaceLandmarks5,
        budget: &ResourceBudget,
    ) -> ImgResult<AlignedCrop> {
        budget.validate()?;
        self.validate()?;
        let src_px = budget.check_dimensions(src.width, src.height)?;
        if src.pixels.len() as u64 != src_px {
            return Err(ImgError::malformed_bounds(
                "source ImageViewF32 pixel length mismatch",
                None,
                src_px,
                src.pixels.len() as u64,
            ));
        }
        let out_px = budget.check_dimensions(self.out_width, self.out_height)?;
        let out_bytes = out_px
            .checked_mul(16)
            .ok_or_else(|| ImgError::overflow("align_out_bytes", Some(out_px), Some(16)))?;
        budget.check_alloc_bytes(out_bytes)?;

        let transform = self.estimate(landmarks_px)?;
        let inv = transform.inverse()?;
        let m = inv.matrix_2x3();
        let sw = src.width as usize;
        let sh = src.height as usize;
        let dw = self.out_width as usize;
        let dh = self.out_height as usize;

        let mut pixels = vec![self.fill_rgba; dw * dh];
        for dy in 0..dh {
            let yf = dy as f64;
            let row_x0 = m[0][1] * yf + m[0][2];
            let row_y0 = m[1][1] * yf + m[1][2];
            let row = &mut pixels[dy * dw..(dy + 1) * dw];
            for (dx, out_p) in row.iter_mut().enumerate() {
                let xf = dx as f64;
                let sx = m[0][0] * xf + row_x0;
                let sy = m[1][0] * xf + row_y0;
                *out_p = sample_bilinear(src.pixels, sw, sh, sx, sy, self.border, self.fill_rgba);
            }
        }

        Ok(AlignedCrop {
            width: self.out_width,
            height: self.out_height,
            pixels,
            transform,
        })
    }

    /// Warp an oriented `RGBA_F32` [`ImageViewF32`] using normalized `[0, 1]`
    /// 5-point landmarks.
    pub fn warp_norm_rgba_f32(
        &self,
        src: &ImageViewF32<'_>,
        landmarks_norm: &FaceLandmarks5,
        budget: &ResourceBudget,
    ) -> ImgResult<AlignedCrop> {
        let px = landmarks_norm.to_pixels(src.width, src.height)?;
        self.warp_rgba_f32(src, &px, budget)
    }
}

struct NormalizedPoints5 {
    mean: [f64; 2],
    span: f64,
    points: [[f64; 2]; 5],
    variance: f64,
}

fn normalize_centered_5(pts: &[[f64; 2]; 5], label: &str) -> ImgResult<NormalizedPoints5> {
    let mut mx = 0.0f64;
    let mut my = 0.0f64;
    for (i, &[x, y]) in pts.iter().enumerate() {
        if !x.is_finite() || !y.is_finite() {
            return Err(ImgError::malformed(
                format!("{label} landmark {i} is non-finite: [{x}, {y}]"),
                None,
            ));
        }
        mx += x * 0.2;
        my += y * 0.2;
    }
    if !mx.is_finite() || !my.is_finite() {
        return Err(ImgError::malformed(
            format!("{label} landmark centroid is non-finite"),
            None,
        ));
    }

    let mut centered = [[0.0f64; 2]; 5];
    let mut span = 0.0f64;
    for i in 0..5 {
        let dx = pts[i][0] - mx;
        let dy = pts[i][1] - my;
        if !dx.is_finite() || !dy.is_finite() {
            return Err(ImgError::malformed(
                format!("{label} centered landmark {i} overflowed"),
                None,
            ));
        }
        centered[i] = [dx, dy];
        span = span.max(dx.abs()).max(dy.abs());
    }
    if !span.is_finite() || span <= MIN_LANDMARK_SPAN {
        return Err(ImgError::malformed(
            format!("degenerate {label} 5-point landmarks: points are coincident (span={span})"),
            None,
        ));
    }

    let inv_span = 1.0 / span;
    let mut norm = [[0.0f64; 2]; 5];
    let mut s_xx = 0.0f64;
    let mut s_xy = 0.0f64;
    let mut s_yy = 0.0f64;
    for i in 0..5 {
        let ux = centered[i][0] * inv_span;
        let uy = centered[i][1] * inv_span;
        norm[i] = [ux, uy];
        s_xx += ux * ux;
        s_xy += ux * uy;
        s_yy += uy * uy;
    }
    s_xx *= 0.2;
    s_xy *= 0.2;
    s_yy *= 0.2;
    let var = s_xx + s_yy;
    let det = s_xx * s_yy - s_xy * s_xy;
    if !var.is_finite()
        || var <= 0.0
        || !det.is_finite()
        || det <= MIN_COLLINEAR_DET_RATIO * var * var
    {
        return Err(ImgError::malformed(
            format!("degenerate {label} 5-point landmarks: points are collinear or rank-deficient"),
            None,
        ));
    }
    Ok(NormalizedPoints5 {
        mean: [mx, my],
        span,
        points: norm,
        variance: var,
    })
}

#[inline]
fn sample_bilinear(
    src: &[[f32; 4]],
    sw: usize,
    sh: usize,
    sx: f64,
    sy: f64,
    border: BorderMode,
    fill: [f32; 4],
) -> [f32; 4] {
    if !sx.is_finite() || !sy.is_finite() {
        return fill;
    }
    // Clamp extreme out-of-range coordinates safely before converting to isize.
    let limit = (isize::MAX / 4) as f64;
    if (sx.abs() > limit || sy.abs() > limit) && border == BorderMode::Zero {
        return fill;
    }
    let sx = sx.clamp(-limit, limit);
    let sy = sy.clamp(-limit, limit);

    let fx = sx.floor();
    let fy = sy.floor();
    let x0 = fx as isize;
    let y0 = fy as isize;
    let tx = (sx - fx) as f32;
    let ty = (sy - fy) as f32;
    let omx = 1.0 - tx;
    let omy = 1.0 - ty;

    let fetch = |ix: isize, iy: isize| -> [f32; 4] {
        match (
            resolve_border_coord(ix, sw, border),
            resolve_border_coord(iy, sh, border),
        ) {
            (Some(cx), Some(cy)) => {
                let p = src[cy * sw + cx];
                [
                    sanitize_rgb_sample(p[0]),
                    sanitize_rgb_sample(p[1]),
                    sanitize_rgb_sample(p[2]),
                    sanitize_rgb_sample(p[3]),
                ]
            }
            _ => fill,
        }
    };

    let p00 = fetch(x0, y0);
    let p10 = fetch(x0 + 1, y0);
    let p01 = fetch(x0, y0 + 1);
    let p11 = fetch(x0 + 1, y0 + 1);

    let w00 = omx * omy;
    let w10 = tx * omy;
    let w01 = omx * ty;
    let w11 = tx * ty;

    let mut out = [0.0f32; 4];
    for c in 0..4 {
        let v = (p00[c] * w00 + p10[c] * w10) + (p01[c] * w01 + p11[c] * w11);
        out[c] = sanitize_rgb_sample(v);
    }
    out
}
