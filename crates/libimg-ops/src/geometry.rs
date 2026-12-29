//! Clean-room, pure-safe editorial geometry, perspective, distortion, and crop
//! operators (non-`wasm32`).
//!
//! # Coordinate Convention & Single-Pass Order
//!
//! Continuous image coordinates place integer pixel `(x, y)` at its center
//! `(x + 0.5, y + 0.5)` (matching [`crate::spatial`] and radial optical models
//! in `libimg`). The valid source sample domain is
//! `px in [0.5, src_width - 0.5]`, `py in [0.5, src_height - 0.5]`
//! (equivalently sample-grid indices `[0, src_width - 1] × [0, src_height - 1]`).
//!
//! In the forward (source → destination) editorial order, [`GeometryTransform`]
//! applies:
//! 1. **Radial lens undistortion** ([`RadialDistortion`]): Brown-Conrady
//!    `k1`/`k2` polynomial normalized by the farthest corner distance from the
//!    optical center, mapping undistorted → distorted source coordinates during
//!    inverse warping.
//! 2. **Keystone tilt** ([`Keystone`]): center-preserving pinhole-plane
//!    vertical and horizontal tilt around `(src_width / 2, src_height / 2)`.
//! 3. **Projective homography** (`Option<`[`Homography`]`>`): row-major `3×3`
//!    matrix mapping undistorted source coordinates to destination canvas
//!    coordinates.
//! 4. **Rotation / straighten** (`rotate_deg`): clockwise rotation in degrees
//!    around the destination canvas center (matching
//!    [`SpatialOp::Rotate90`]).
//! 5. **Uniform scale** (`scale`): zoom around the destination canvas center
//!    (`> 1.0` zooms in, `< 1.0` zooms out).
//! 6. **Inscribed auto-crop** (`auto_crop`): optional maximal-area border-free
//!    axis-aligned [`CropRect`] inside the destination canvas.
//! 7. **Editorial crop** (`Option<`[`CropSpec`]`>`): pixel, normalized, or
//!    aspect-ratio crop resolved against the active frame (the auto-crop box
//!    when `auto_crop` is `true`, otherwise the full destination canvas).
//!
//! Steps 2–5 collapse into a single `3×3` inverse projective matrix composed
//! directly with step 1's radial distortion map, so every pixel inside the
//! final output rectangle is resampled **once** with zero intermediate frames
//! and `0` bytes of heap scratch.

use libimg_core::{ImgError, ImgResult, ResourceBudget};
use serde::{Deserialize, Serialize};

use crate::color_match::try_alloc_filled;
use crate::icc::color_math;
use crate::spatial::{
    BorderMode, ResampleFilter, SpatialOp, crop_rgba_f32_in_place, kernels, resolve_border_coord,
};
use crate::{check_rgba_slice, checked_pixel_count};

/// Maximum absolute vertical or horizontal [`Keystone`] tilt angle in degrees.
pub const MAX_KEYSTONE_TILT_DEG: f64 = 60.0;
/// Minimum normalized [`Keystone`] focal length (multiple of `max(width, height)`).
pub const MIN_KEYSTONE_FOCAL: f64 = 0.25;
/// Maximum normalized [`Keystone`] focal length (multiple of `max(width, height)`).
pub const MAX_KEYSTONE_FOCAL: f64 = 16.0;
/// Default normalized [`Keystone`] focal length (`1.0 × max(width, height)`).
pub const DEFAULT_KEYSTONE_FOCAL: f64 = 1.0;
/// Maximum absolute [`RadialDistortion`] `k1` or `k2` coefficient.
pub const MAX_DISTORTION_COEFF: f64 = 2.0;
/// Minimum uniform [`GeometryTransform::scale`] factor.
pub const MIN_GEOMETRY_SCALE: f64 = 0.05;
/// Maximum uniform [`GeometryTransform::scale`] factor.
pub const MAX_GEOMETRY_SCALE: f64 = 20.0;
/// Minimum absolute determinant required for a non-singular [`Homography`].
pub const MIN_HOMOGRAPHY_DET: f64 = 1.0e-12;
/// Minimum positive homogeneous `w` (and minimum corner-to-max `w` ratio across
/// the destination canvas) required to avoid projective horizon crossings.
pub const MIN_PROJECTIVE_W: f64 = 1.0e-6;

/// Relative row-norm determinant floor for raw pixel-space homographies (loose
/// enough for `65_536 × 65_536` translations at `scale = 0.05`, tight enough to
/// reject numerically rank-deficient scaled matrices).
const RAW_HOMOGRAPHY_REL_DET: f64 = 1.0e-14;
/// Minimum relative/absolute quad area accepted by [`Homography::from_quad_to_quad`].
const MIN_QUAD_AREA: f64 = 1.0e-6;
/// Stack-allocated coarse grid edge for maximal inscribed rectangle search.
const AUTO_CROP_GRID: usize = 64;
/// Number of interior edge samples used during fast distorted auto-crop search.
const AUTO_CROP_EDGE_SAMPLES: usize = 64;
/// Maximum normalized undistorted step before subdividing an exact distorted
/// auto-crop perimeter segment.
const AUTO_CROP_MAX_NORM_STEP: f64 = 0.005;
/// Maximum subdivisions per single-pixel perimeter segment on extreme warps.
const AUTO_CROP_MAX_SUBSTEPS: usize = 64;
/// Tiny inward safety margin (in source pixels) applied during non-axis-aligned
/// auto-crop so floating-point rounding cannot push an interior pixel past `0`.
const AUTO_CROP_MARGIN_EPS: f64 = 1.0e-9;
/// Maximum single-pixel balanced shrink steps before switching to binary shrink.
const AUTO_CROP_FINE_SHRINK_STEPS: usize = 16;
/// Maximum 1D filter tap count (`Lanczos3` = 6).
const MAX_WARP_TAPS: usize = 6;

const IDENTITY_MAT3: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

const fn default_center() -> [f64; 2] {
    [0.5, 0.5]
}

const fn default_keystone_focal() -> f64 {
    DEFAULT_KEYSTONE_FOCAL
}

const fn default_scale() -> f64 {
    1.0
}

const fn default_filter() -> ResampleFilter {
    ResampleFilter::Bicubic
}

const fn default_border() -> BorderMode {
    BorderMode::Zero
}

// ============================================================================
// Public Types
// ============================================================================

/// Axis-aligned pixel rectangle `(x, y, width, height)` with `width, height >= 1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CropRect {
    /// Left edge in pixels (`0`-based).
    pub x: u32,
    /// Top edge in pixels (`0`-based).
    pub y: u32,
    /// Width in pixels (`>= 1`).
    pub width: u32,
    /// Height in pixels (`>= 1`).
    pub height: u32,
}

impl CropRect {
    /// Construct a pixel rectangle without checking frame bounds.
    #[inline]
    pub const fn new(x: u32, y: u32, width: u32, height: u32) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    /// Return `true` when `width, height >= 1` and the rectangle lies strictly
    /// within `0..frame_width × 0..frame_height`.
    #[inline]
    pub const fn fits_in(self, frame_width: u32, frame_height: u32) -> bool {
        if self.width == 0 || self.height == 0 {
            return false;
        }
        let x_end = (self.x as u64) + (self.width as u64);
        let y_end = (self.y as u64) + (self.height as u64);
        x_end <= (frame_width as u64) && y_end <= (frame_height as u64)
    }

    /// Validate that `width` and `height` are strictly positive and fit within
    /// `(frame_width, frame_height)`, reusing [`SpatialOp::Crop`] bounds checks.
    pub fn validate_in(self, frame_width: u32, frame_height: u32) -> ImgResult<()> {
        let _ = (SpatialOp::Crop {
            x: self.x,
            y: self.y,
            width: self.width,
            height: self.height,
        })
        .output_dims(frame_width, frame_height)?;
        Ok(())
    }

    /// Pixel area `width * height` as `u64` (cannot overflow).
    #[inline]
    pub const fn area(self) -> u64 {
        (self.width as u64) * (self.height as u64)
    }
}

/// Editorial crop specification resolved against a `(frame_width, frame_height)` frame.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum CropSpec {
    /// Exact pixel rectangle within the frame.
    Pixels(CropRect),
    /// Normalized rectangle in `[0.0, 1.0]` (`x, y >= 0`, `width, height > 0`,
    /// `x + width <= 1.0`, `y + height <= 1.0`). Edges round to nearest integer
    /// pixels (`(x * w).round()`, `((x + width) * w).round()`); fails closed if
    /// the rounded rectangle has zero width or height.
    Normalized {
        x: f64,
        y: f64,
        width: f64,
        height: f64,
    },
    /// Largest integer-pixel rectangle fitting inside the frame with target
    /// aspect ratio `aspect_w : aspect_h` (e.g. `3:2`, `4:5`, `16:9`, `1:1`).
    ///
    /// `anchor` in `[0.0, 1.0]` positions the crop within the remaining slack
    /// (`[0.5, 0.5]` centered, `[0.0, 0.0]` top-left, `[1.0, 1.0]` bottom-right).
    /// `offset` in `[-1.0, 1.0]` adds a resolution-independent shift as a
    /// fraction of `(frame_width, frame_height)`, clamped to keep the crop
    /// inside the frame.
    Aspect {
        aspect_w: u32,
        aspect_h: u32,
        #[serde(default = "default_center")]
        anchor: [f64; 2],
        #[serde(default)]
        offset: [f64; 2],
    },
}

impl CropSpec {
    /// Construct a centered aspect-ratio crop (`anchor = [0.5, 0.5]`, `offset = [0.0, 0.0]`).
    #[inline]
    pub const fn aspect(aspect_w: u32, aspect_h: u32) -> Self {
        Self::Aspect {
            aspect_w,
            aspect_h,
            anchor: [0.5, 0.5],
            offset: [0.0, 0.0],
        }
    }

    /// Construct an anchored aspect-ratio crop with zero offset.
    #[inline]
    pub const fn aspect_anchored(aspect_w: u32, aspect_h: u32, anchor: [f64; 2]) -> Self {
        Self::Aspect {
            aspect_w,
            aspect_h,
            anchor,
            offset: [0.0, 0.0],
        }
    }

    /// Validate specification parameters independent of frame dimensions.
    pub fn validate(&self) -> ImgResult<()> {
        match *self {
            Self::Pixels(rect) => {
                (SpatialOp::Crop {
                    x: rect.x,
                    y: rect.y,
                    width: rect.width,
                    height: rect.height,
                })
                .validate()?;
                if rect.x.checked_add(rect.width).is_none() {
                    return Err(ImgError::overflow(
                        "crop_rect_x_end",
                        Some(u64::from(rect.x)),
                        Some(u64::from(rect.width)),
                    ));
                }
                if rect.y.checked_add(rect.height).is_none() {
                    return Err(ImgError::overflow(
                        "crop_rect_y_end",
                        Some(u64::from(rect.y)),
                        Some(u64::from(rect.height)),
                    ));
                }
                Ok(())
            }
            Self::Normalized {
                x,
                y,
                width,
                height,
            } => {
                if !x.is_finite()
                    || !y.is_finite()
                    || !width.is_finite()
                    || !height.is_finite()
                    || x < 0.0
                    || y < 0.0
                    || width <= 0.0
                    || height <= 0.0
                    || x + width > 1.0
                    || y + height > 1.0
                {
                    return Err(ImgError::malformed(
                        "normalized crop requires finite x, y >= 0, width, height > 0, and x + width, y + height <= 1.0",
                        None,
                    ));
                }
                Ok(())
            }
            Self::Aspect {
                aspect_w,
                aspect_h,
                anchor,
                offset,
            } => {
                if aspect_w == 0 || aspect_h == 0 {
                    return Err(ImgError::malformed(
                        "aspect crop aspect_w and aspect_h must be strictly positive",
                        None,
                    ));
                }
                if !anchor[0].is_finite()
                    || !anchor[1].is_finite()
                    || !(0.0..=1.0).contains(&anchor[0])
                    || !(0.0..=1.0).contains(&anchor[1])
                {
                    return Err(ImgError::malformed(
                        "aspect crop anchor must be finite and within [0.0, 1.0]",
                        None,
                    ));
                }
                if !offset[0].is_finite()
                    || !offset[1].is_finite()
                    || !(-1.0..=1.0).contains(&offset[0])
                    || !(-1.0..=1.0).contains(&offset[1])
                {
                    return Err(ImgError::malformed(
                        "aspect crop offset must be finite and within [-1.0, 1.0]",
                        None,
                    ));
                }
                Ok(())
            }
        }
    }

    /// Resolve this crop specification against a `(frame_width, frame_height)` frame.
    pub fn resolve(&self, frame_width: u32, frame_height: u32) -> ImgResult<CropRect> {
        resolve_crop(frame_width, frame_height, self)
    }
}

/// Brown-Conrady `k1`/`k2` radial lens distortion parameters.
///
/// Maps an undistorted point `(ux, uy)` to the distorted source point
/// `c + (u - c) * (1 + k1 * r^2 + k2 * r^4)`, where `r` is Euclidean distance
/// from `c = (center[0] * width, center[1] * height)` normalized by the
/// farthest corner distance from `c` (`r = 1.0` at the farthest corner; for
/// `center = [0.5, 0.5]`, the half-diagonal).
///
/// - `k1 < 0` corrects **barrel** distortion (source corners pulled inward).
/// - `k1 > 0` corrects **pincushion** distortion (source corners pushed outward).
///
/// Points at or beyond the first radial fold-over radius where
/// `d(r_d)/dr = 1 + 3*k1*r^2 + 5*k2*r^4 <= 0` are treated as invalid so the
/// warp never mirrors pixels back onto themselves.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RadialDistortion {
    /// Quadratic radial coefficient in `[-MAX_DISTORTION_COEFF, MAX_DISTORTION_COEFF]`.
    #[serde(default)]
    pub k1: f64,
    /// Quartic radial coefficient in `[-MAX_DISTORTION_COEFF, MAX_DISTORTION_COEFF]`.
    #[serde(default)]
    pub k2: f64,
    /// Normalized optical center in `[0.0, 1.0]` (default `[0.5, 0.5]`).
    #[serde(default = "default_center")]
    pub center: [f64; 2],
}

impl Default for RadialDistortion {
    fn default() -> Self {
        Self {
            k1: 0.0,
            k2: 0.0,
            center: default_center(),
        }
    }
}

impl RadialDistortion {
    /// Return `true` when both radial coefficients are zero.
    #[inline]
    pub const fn is_identity(&self) -> bool {
        self.k1 == 0.0 && self.k2 == 0.0
    }

    /// Validate finiteness and parameter bounds.
    pub fn validate(&self) -> ImgResult<()> {
        if !self.k1.is_finite()
            || !self.k2.is_finite()
            || !(-MAX_DISTORTION_COEFF..=MAX_DISTORTION_COEFF).contains(&self.k1)
            || !(-MAX_DISTORTION_COEFF..=MAX_DISTORTION_COEFF).contains(&self.k2)
            || !self.center[0].is_finite()
            || !self.center[1].is_finite()
            || !(0.0..=1.0).contains(&self.center[0])
            || !(0.0..=1.0).contains(&self.center[1])
        {
            return Err(ImgError::malformed(
                "RadialDistortion requires finite k1, k2 in [-2.0, 2.0] and center in [0.0, 1.0]",
                None,
            ));
        }
        Ok(())
    }

    /// Smallest positive `r^2` where `d(r_d)/dr = 1 + 3*k1*r^2 + 5*k2*r^4 = 0`,
    /// or `None` when the radial mapping is strictly monotonic for all `r >= 0`.
    pub fn max_monotonic_r2(&self) -> Option<f64> {
        if !self.k1.is_finite() || !self.k2.is_finite() {
            return Some(0.0);
        }
        // Solve `5*k2*u^2 + 3*k1*u + 1 = 0` via the reciprocal `t = 1/u`
        // (`t^2 + b*t + a = 0`) so the smallest positive `u` is the reciprocal
        // of the largest positive `t`, without cancellation as `a -> 0`.
        let a = 5.0 * self.k2;
        let b = 3.0 * self.k1;
        if a == 0.0 {
            if b < 0.0 {
                let u = -1.0 / b;
                return u.is_finite().then_some(u);
            }
            return None;
        }
        if b >= 0.0 && a > 0.0 {
            return None;
        }
        let disc = b * b - 4.0 * a;
        if !disc.is_finite() {
            return Some(0.0);
        }
        if disc < 0.0 {
            return None;
        }
        let s = disc.sqrt();
        let t_max = if b > 0.0 {
            // Here `a < 0.0`, so `(-2*a) / (b + s) > 0` avoids `s - b` cancellation.
            (-2.0 * a) / (b + s)
        } else {
            0.5 * (-b + s)
        };
        if t_max.is_finite() && t_max > 0.0 {
            let u = 1.0 / t_max;
            u.is_finite().then_some(u)
        } else {
            None
        }
    }
}

/// Center-preserving pinhole-plane vertical and horizontal keystone tilt.
///
/// Uses focal length `f = focal * max(width, height)` in pixels (default
/// `focal = 1.0`). Positive `vertical_deg` corrects a camera pitched upward
/// (vertical lines converging toward the top vanishing point
/// `(cx, cy - f / tan(vertical_deg))`) by widening the top of the frame while
/// keeping `(cx, cy)` fixed. Positive `horizontal_deg` corrects horizontal
/// lines converging toward the left vanishing point
/// `(cx - f / tan(horizontal_deg), cy)` by widening the left side.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Keystone {
    /// Vertical tilt correction in degrees (`[-MAX_KEYSTONE_TILT_DEG, MAX_KEYSTONE_TILT_DEG]`).
    #[serde(default)]
    pub vertical_deg: f64,
    /// Horizontal tilt correction in degrees (`[-MAX_KEYSTONE_TILT_DEG, MAX_KEYSTONE_TILT_DEG]`).
    #[serde(default)]
    pub horizontal_deg: f64,
    /// Focal length as a multiple of `max(width, height)`
    /// (`[MIN_KEYSTONE_FOCAL, MAX_KEYSTONE_FOCAL]`, default `1.0`).
    #[serde(default = "default_keystone_focal")]
    pub focal: f64,
}

impl Default for Keystone {
    fn default() -> Self {
        Self {
            vertical_deg: 0.0,
            horizontal_deg: 0.0,
            focal: default_keystone_focal(),
        }
    }
}

impl Keystone {
    /// Return `true` when both tilt angles are zero.
    #[inline]
    pub const fn is_identity(&self) -> bool {
        self.vertical_deg == 0.0 && self.horizontal_deg == 0.0
    }

    /// Validate finiteness and parameter bounds.
    pub fn validate(&self) -> ImgResult<()> {
        if !self.vertical_deg.is_finite()
            || !self.horizontal_deg.is_finite()
            || !(-MAX_KEYSTONE_TILT_DEG..=MAX_KEYSTONE_TILT_DEG).contains(&self.vertical_deg)
            || !(-MAX_KEYSTONE_TILT_DEG..=MAX_KEYSTONE_TILT_DEG).contains(&self.horizontal_deg)
        {
            return Err(ImgError::malformed(
                "Keystone vertical_deg and horizontal_deg must be finite and within [-60.0, 60.0]",
                None,
            ));
        }
        if !self.focal.is_finite()
            || !(MIN_KEYSTONE_FOCAL..=MAX_KEYSTONE_FOCAL).contains(&self.focal)
        {
            return Err(ImgError::malformed(
                "Keystone focal must be finite and within [0.25, 16.0]",
                None,
            ));
        }
        Ok(())
    }

    fn inverse_matrix(self, width: u32, height: u32) -> [[f64; 3]; 3] {
        if self.is_identity() {
            return IDENTITY_MAT3;
        }
        let f = self.focal * f64::from(width.max(height));
        let (sa, ca) = self.vertical_deg.to_radians().sin_cos();
        let (sb, cb) = self.horizontal_deg.to_radians().sin_cos();
        // `R_y(beta) * R_x(-alpha)` applied to rectified plane `(x, y, 0)` and
        // projected from `(0, 0, -f)` onto `z = 0`, preserving `(0, 0)`.
        let centered = [
            [cb, -sa * sb, 0.0],
            [0.0, ca, 0.0],
            [-sb / f, -sa * cb / f, 1.0],
        ];
        conjugate_about_center(&centered, 0.5 * f64::from(width), 0.5 * f64::from(height))
    }
}

/// Row-major `3×3` projective homography mapping continuous source pixel
/// coordinates `(x, y, 1)` to destination pixel coordinates (`dst ~ H * src`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Homography {
    /// Row-major `3×3` homogeneous matrix.
    pub matrix: [[f64; 3]; 3],
}

impl Default for Homography {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Homography {
    /// Exact `3×3` identity homography.
    pub const IDENTITY: Self = Self {
        matrix: IDENTITY_MAT3,
    };

    /// Construct and validate a finite, non-singular `3×3` homography.
    pub fn new(matrix: [[f64; 3]; 3]) -> ImgResult<Self> {
        let h = Self { matrix };
        h.validate()?;
        Ok(h)
    }

    /// Return `true` when `self.matrix` equals the exact identity matrix.
    #[inline]
    pub fn is_identity(&self) -> bool {
        self.matrix == IDENTITY_MAT3
    }

    /// Validate that all entries are finite and the matrix is non-singular
    /// (`|det| >= MIN_HOMOGRAPHY_DET` and well-conditioned relative to row norms).
    pub fn validate(&self) -> ImgResult<()> {
        let _ = invert_homography_checked(&self.matrix, RAW_HOMOGRAPHY_REL_DET)?;
        Ok(())
    }

    /// Return the validated inverse homography (`dst -> src`).
    pub fn inverse(&self) -> ImgResult<Self> {
        let inv = invert_homography_checked(&self.matrix, RAW_HOMOGRAPHY_REL_DET)?;
        Self::new(inv)
    }

    /// Compose `self` followed by `next` (`next * self`), validating the result.
    pub fn then(&self, next: &Self) -> ImgResult<Self> {
        self.validate()?;
        next.validate()?;
        Self::new(color_math::mul_mat3(&next.matrix, &self.matrix))
    }

    /// Project a 2D point `(x, y)`, returning `None` if inputs are non-finite,
    /// `w <= MIN_PROJECTIVE_W`, or the projected coordinates overflow.
    #[inline]
    pub fn project(&self, x: f64, y: f64) -> Option<[f64; 2]> {
        if !x.is_finite() || !y.is_finite() {
            return None;
        }
        project_mat3(&self.matrix, x, y, MIN_PROJECTIVE_W)
    }

    /// Build the forward (`src -> dst`) homography mapping a strictly convex
    /// 4-corner quadrilateral `src` onto `dst` (Heckbert 1989 closed form).
    pub fn from_quad_to_quad(src: [[f64; 2]; 4], dst: [[f64; 2]; 4]) -> ImgResult<Self> {
        let h_src = unit_square_to_quad(src, MIN_QUAD_AREA, "source quad")?;
        let h_dst = unit_square_to_quad(dst, MIN_QUAD_AREA, "destination quad")?;
        let h_src_inv = invert_homography_checked(&h_src, RAW_HOMOGRAPHY_REL_DET)?;
        Self::new(color_math::mul_mat3(&h_dst, &h_src_inv))
    }

    /// Build the forward (`src -> dst`) homography corresponding to `keystone`
    /// on a `width × height` image.
    pub fn from_keystone(keystone: Keystone, width: u32, height: u32) -> ImgResult<Self> {
        keystone.validate()?;
        let _ = checked_pixel_count(width, height)?;
        let inv = keystone.inverse_matrix(width, height);
        let fwd = invert_homography_checked(&inv, RAW_HOMOGRAPHY_REL_DET)?;
        Self::new(fwd)
    }
}

/// Composed single-pass editorial geometry, perspective, and crop transform.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GeometryTransform {
    /// Brown-Conrady `k1`/`k2` radial lens distortion correction.
    #[serde(default)]
    pub distortion: RadialDistortion,
    /// Center-preserving vertical/horizontal keystone tilt correction.
    #[serde(default)]
    pub keystone: Keystone,
    /// Optional forward (`src -> canvas`) `3×3` projective homography.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub homography: Option<Homography>,
    /// Clockwise rotation angle in degrees around the destination canvas center.
    #[serde(default)]
    pub rotate_deg: f64,
    /// Uniform zoom factor around the destination canvas center (default `1.0`).
    #[serde(default = "default_scale")]
    pub scale: f64,
    /// Optional destination canvas `(width, height)` in pixels before cropping
    /// (defaults to `(src_width, src_height)`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_size: Option<(u32, u32)>,
    /// When `true`, automatically crop to a safe inscribed rectangle containing
    /// only valid in-bounds source coordinates (zero out-of-bounds fill).
    #[serde(default)]
    pub auto_crop: bool,
    /// Optional editorial crop resolved against the auto-crop rectangle (when
    /// `auto_crop` is `true`) or the full destination canvas.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub crop: Option<CropSpec>,
    /// Resampling kernel (default [`ResampleFilter::Bicubic`]).
    #[serde(default = "default_filter")]
    pub filter: ResampleFilter,
    /// Boundary policy (default [`BorderMode::Zero`]).
    ///
    /// Under [`BorderMode::Zero`], sample centers outside
    /// `[0, src_width - 1] × [0, src_height - 1]` emit `[0.0; 4]`, while
    /// in-domain centers clamp outer filter-support taps to the source edge so
    /// `Bicubic` and `Lanczos3` never bleed transparent/black fringes into
    /// valid pixels. Points past the radial distortion fold-over radius always
    /// emit `[0.0; 4]`.
    #[serde(default = "default_border")]
    pub border: BorderMode,
}

impl Default for GeometryTransform {
    fn default() -> Self {
        Self {
            distortion: RadialDistortion::default(),
            keystone: Keystone::default(),
            homography: None,
            rotate_deg: 0.0,
            scale: default_scale(),
            output_size: None,
            auto_crop: false,
            crop: None,
            filter: default_filter(),
            border: default_border(),
        }
    }
}

impl GeometryTransform {
    /// Validate all transform parameters independent of source dimensions.
    pub fn validate(&self) -> ImgResult<()> {
        self.distortion.validate()?;
        self.keystone.validate()?;
        if let Some(ref h) = self.homography {
            h.validate()?;
        }
        if !self.rotate_deg.is_finite() {
            return Err(ImgError::malformed(
                "GeometryTransform.rotate_deg must be finite",
                None,
            ));
        }
        if !self.scale.is_finite()
            || !(MIN_GEOMETRY_SCALE..=MAX_GEOMETRY_SCALE).contains(&self.scale)
        {
            return Err(ImgError::malformed(
                "GeometryTransform.scale must be finite and within [0.05, 20.0]",
                None,
            ));
        }
        if let Some((cw, ch)) = self.output_size
            && (cw == 0 || ch == 0)
        {
            return Err(ImgError::malformed(
                "GeometryTransform.output_size dimensions must be strictly positive",
                None,
            ));
        }
        if let Some(ref crop) = self.crop {
            crop.validate()?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct CompiledWarp {
    src_w: u32,
    src_h: u32,
    canvas_w: u32,
    canvas_h: u32,
    /// Inverse projective matrix (`canvas -> undistorted src`), normalized so
    /// `w == 1.0` at the canvas center and strictly positive at all 4 corners.
    m_inv: [[f64; 3]; 3],
    has_distortion: bool,
    k1: f64,
    k2: f64,
    dist_cx: f64,
    dist_cy: f64,
    inv_r_norm_sq: f64,
    max_r2: Option<f64>,
    is_identity: bool,
    is_exact_axis_aligned: bool,
}

impl CompiledWarp {
    #[inline]
    fn project_to_undistorted(&self, dx: f64, dy: f64) -> Option<[f64; 2]> {
        if self.is_identity {
            return (dx.is_finite() && dy.is_finite()).then_some([dx, dy]);
        }
        if !dx.is_finite() || !dy.is_finite() {
            return None;
        }
        project_mat3(&self.m_inv, dx, dy, MIN_PROJECTIVE_W)
    }

    #[inline]
    fn distort_undistorted(&self, ux: f64, uy: f64) -> Option<[f64; 2]> {
        if !self.has_distortion {
            return Some([ux, uy]);
        }
        let rx = ux - self.dist_cx;
        let ry = uy - self.dist_cy;
        let r2 = (rx * rx + ry * ry) * self.inv_r_norm_sq;
        if !r2.is_finite() {
            return None;
        }
        if let Some(limit) = self.max_r2
            && r2 >= limit
        {
            return None;
        }
        let rad = 1.0 + r2 * (self.k1 + r2 * self.k2);
        if !rad.is_finite() || rad <= 0.0 {
            return None;
        }
        let px = self.dist_cx + rx * rad;
        let py = self.dist_cy + ry * rad;
        (px.is_finite() && py.is_finite()).then_some([px, py])
    }

    #[inline]
    fn map_canvas_to_src(&self, dx: f64, dy: f64) -> Option<[f64; 2]> {
        let [ux, uy] = self.project_to_undistorted(dx, dy)?;
        self.distort_undistorted(ux, uy)
    }

    #[inline]
    fn src_in_bounds(&self, px: f64, py: f64, eps_x: f64, eps_y: f64) -> bool {
        let sx = px - 0.5;
        let sy = py - 0.5;
        let max_x = f64::from(self.src_w - 1) - eps_x;
        let max_y = f64::from(self.src_h - 1) - eps_y;
        sx >= eps_x && sx <= max_x && sy >= eps_y && sy <= max_y
    }

    #[inline]
    fn undistorted_valid(&self, ux: f64, uy: f64, eps_x: f64, eps_y: f64) -> bool {
        self.distort_undistorted(ux, uy)
            .is_some_and(|[px, py]| self.src_in_bounds(px, py, eps_x, eps_y))
    }

    #[inline]
    fn canvas_point_valid(&self, dx: f64, dy: f64, eps_x: f64, eps_y: f64) -> bool {
        self.map_canvas_to_src(dx, dy)
            .is_some_and(|[px, py]| self.src_in_bounds(px, py, eps_x, eps_y))
    }

    #[inline]
    fn canvas_pixel_valid(&self, x: u32, y: u32, eps_x: f64, eps_y: f64) -> bool {
        self.canvas_point_valid(f64::from(x) + 0.5, f64::from(y) + 0.5, eps_x, eps_y)
    }

    #[inline]
    fn auto_crop_margins(&self) -> (f64, f64) {
        let is_exact_int_affine = !self.has_distortion
            && self.m_inv[2] == [0.0, 0.0, 1.0]
            && self.m_inv[0]
                .iter()
                .chain(&self.m_inv[1])
                .all(|&v| v.fract() == 0.0 && v.abs() <= 1.0e9);
        if self.is_exact_axis_aligned || is_exact_int_affine {
            (0.0, 0.0)
        } else {
            (
                if self.src_w > 1 {
                    AUTO_CROP_MARGIN_EPS
                } else {
                    0.0
                },
                if self.src_h > 1 {
                    AUTO_CROP_MARGIN_EPS
                } else {
                    0.0
                },
            )
        }
    }
}

/// Validated, zero-pixel preflight plan for a single-pass [`GeometryTransform`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GeometryPlan {
    warp: CompiledWarp,
    auto_crop_rect: Option<CropRect>,
    output_rect: CropRect,
    output_bytes: u64,
    filter: ResampleFilter,
    border: BorderMode,
}

impl GeometryPlan {
    /// Expected source dimensions `(width, height)`.
    #[inline]
    pub const fn src_dims(&self) -> (u32, u32) {
        (self.warp.src_w, self.warp.src_h)
    }

    /// Destination canvas dimensions `(width, height)` prior to cropping.
    #[inline]
    pub const fn canvas_dims(&self) -> (u32, u32) {
        (self.warp.canvas_w, self.warp.canvas_h)
    }

    /// Final output dimensions `(width, height)` after `auto_crop` and `crop`.
    #[inline]
    pub const fn output_dims(&self) -> (u32, u32) {
        (self.output_rect.width, self.output_rect.height)
    }

    /// Inscribed auto-crop rectangle in canvas coordinates when `auto_crop` was enabled.
    #[inline]
    pub const fn auto_crop_rect(&self) -> Option<CropRect> {
        self.auto_crop_rect
    }

    /// Final rendered rectangle in canvas coordinates (after `auto_crop` and `crop`).
    #[inline]
    pub const fn output_rect(&self) -> CropRect {
        self.output_rect
    }

    /// Exact `RGBA_F32` output buffer size in bytes (`width * height * 16`).
    #[inline]
    pub const fn output_bytes(&self) -> u64 {
        self.output_bytes
    }

    /// Heap scratch bytes required by the single-pass inverse warp (always `0`).
    #[inline]
    pub const fn scratch_bytes(&self) -> u64 {
        0
    }

    /// Return `true` when the geometric warp is an exact identity mapping
    /// (allowing zero-resampling direct cropping when `output_rect` fits in `src`).
    #[inline]
    pub const fn is_identity_warp(&self) -> bool {
        self.warp.is_identity
    }

    /// Map a continuous destination canvas coordinate `(dx, dy)` back to a
    /// continuous source coordinate `(px, py)`, returning `None` if invalid.
    #[inline]
    pub fn map_canvas_to_src(&self, dx: f64, dy: f64) -> Option<[f64; 2]> {
        self.warp.map_canvas_to_src(dx, dy)
    }

    /// Map the center of output pixel `(ox, oy)` back to a continuous source
    /// coordinate `(px, py)`, returning `None` if out of output bounds or invalid.
    #[inline]
    pub fn map_output_pixel_to_src(&self, ox: u32, oy: u32) -> Option<[f64; 2]> {
        if ox >= self.output_rect.width || oy >= self.output_rect.height {
            return None;
        }
        let cx = self.output_rect.x + ox;
        let cy = self.output_rect.y + oy;
        self.warp
            .map_canvas_to_src(f64::from(cx) + 0.5, f64::from(cy) + 0.5)
    }

    /// Return `true` when the center of canvas pixel `(cx, cy)` maps into the
    /// valid source sample domain `[0.5, src_w - 0.5] × [0.5, src_h - 0.5]`
    /// (and strictly inside any radial distortion fold-over radius).
    #[inline]
    pub fn is_canvas_pixel_valid(&self, cx: u32, cy: u32) -> bool {
        cx < self.warp.canvas_w
            && cy < self.warp.canvas_h
            && self.warp.canvas_pixel_valid(cx, cy, 0.0, 0.0)
    }

    /// Execute this pre-validated plan against `src`, allocating only the
    /// final `output_bytes()` buffer under `budget` (`0` bytes of heap scratch).
    pub fn apply_rgba_f32(
        &self,
        src: &[[f32; 4]],
        budget: &ResourceBudget,
    ) -> ImgResult<GeometryOutput> {
        budget.validate()?;
        let (src_w, src_h) = self.src_dims();
        let _ = budget.check_dimensions(src_w, src_h)?;
        let _ = check_rgba_slice(src_w, src_h, src.len(), "geometry src")?;
        let (dst_w, dst_h) = self.output_dims();
        let _ = budget.check_dimensions(dst_w, dst_h)?;
        budget.check_alloc_bytes(self.output_bytes)?;
        let dst_len = checked_pixel_count(dst_w, dst_h)?;
        let mut pixels = try_alloc_filled(dst_len, [0.0f32; 4], budget)?;
        apply_geometry_plan_rgba_f32_into(self, src, &mut pixels)?;
        Ok(GeometryOutput {
            width: dst_w,
            height: dst_h,
            auto_crop_rect: self.auto_crop_rect,
            output_rect: self.output_rect,
            pixels,
        })
    }
}

/// Output raster and resolved crop metadata returned by [`apply_geometry_rgba_f32`].
#[derive(Debug, Clone, PartialEq)]
pub struct GeometryOutput {
    /// Output width in pixels.
    pub width: u32,
    /// Output height in pixels.
    pub height: u32,
    /// Inscribed auto-crop rectangle in canvas coordinates when `auto_crop` was enabled.
    pub auto_crop_rect: Option<CropRect>,
    /// Final rendered rectangle in canvas coordinates (after `auto_crop` and `crop`).
    pub output_rect: CropRect,
    /// Dense `width × height` `RGBA_F32` pixels.
    pub pixels: Vec<[f32; 4]>,
}

// ============================================================================
// Public Entry Points
// ============================================================================

/// Resolve a [`CropSpec`] against a `(frame_width, frame_height)` frame.
pub fn resolve_crop(frame_width: u32, frame_height: u32, spec: &CropSpec) -> ImgResult<CropRect> {
    spec.validate()?;
    let _ = checked_pixel_count(frame_width, frame_height)?;
    match *spec {
        CropSpec::Pixels(rect) => {
            rect.validate_in(frame_width, frame_height)?;
            Ok(rect)
        }
        CropSpec::Normalized {
            x,
            y,
            width,
            height,
        } => {
            let wf = f64::from(frame_width);
            let hf = f64::from(frame_height);
            let x0 = (x * wf).round().clamp(0.0, wf) as u32;
            let y0 = (y * hf).round().clamp(0.0, hf) as u32;
            let x1 = ((x + width) * wf).round().clamp(0.0, wf) as u32;
            let y1 = ((y + height) * hf).round().clamp(0.0, hf) as u32;
            if x1 <= x0 || y1 <= y0 {
                return Err(ImgError::malformed(
                    "normalized crop rounds to zero width or height on target frame",
                    None,
                ));
            }
            Ok(CropRect::new(x0, y0, x1 - x0, y1 - y0))
        }
        CropSpec::Aspect {
            aspect_w,
            aspect_h,
            anchor,
            offset,
        } => {
            let fw = u128::from(frame_width);
            let fh = u128::from(frame_height);
            let aw = u128::from(aspect_w);
            let ah = u128::from(aspect_h);
            let lhs = fw * ah;
            let rhs = fh * aw;
            let (cw, ch) = if lhs == rhs {
                (frame_width, frame_height)
            } else if lhs > rhs {
                let rounded = ((rhs + ah / 2) / ah).min(fw);
                (rounded as u32, frame_height)
            } else {
                let rounded = ((lhs + aw / 2) / aw).min(fh);
                (frame_width, rounded as u32)
            };
            if cw == 0 || ch == 0 {
                return Err(ImgError::malformed(
                    "aspect crop collapses to zero width or height on target frame",
                    None,
                ));
            }
            let slack_x = f64::from(frame_width - cw);
            let slack_y = f64::from(frame_height - ch);
            let rx = (anchor[0] * slack_x + offset[0] * f64::from(frame_width))
                .round()
                .clamp(0.0, slack_x) as u32;
            let ry = (anchor[1] * slack_y + offset[1] * f64::from(frame_height))
                .round()
                .clamp(0.0, slack_y) as u32;
            Ok(CropRect::new(rx, ry, cw, ch))
        }
    }
}

/// Apply an editorial [`CropSpec`] to a dense `RGBA_F32` buffer under `budget`,
/// allocating only the cropped output buffer (exact copy, zero resampling).
pub fn apply_crop_rgba_f32(
    src_width: u32,
    src_height: u32,
    src: &[[f32; 4]],
    spec: &CropSpec,
    budget: &ResourceBudget,
) -> ImgResult<(CropRect, Vec<[f32; 4]>)> {
    budget.validate()?;
    spec.validate()?;
    let _ = budget.check_dimensions(src_width, src_height)?;
    let _ = check_rgba_slice(src_width, src_height, src.len(), "geometry crop src")?;
    let rect = resolve_crop(src_width, src_height, spec)?;
    let out_px = budget.check_dimensions(rect.width, rect.height)?;
    let out_bytes = out_px
        .checked_mul(16)
        .ok_or_else(|| ImgError::overflow("geometry_crop_bytes", Some(out_px), Some(16)))?;
    budget.check_alloc_bytes(out_bytes)?;
    let out_len = checked_pixel_count(rect.width, rect.height)?;
    let mut dst = try_alloc_filled(out_len, [0.0f32; 4], budget)?;
    (SpatialOp::Crop {
        x: rect.x,
        y: rect.y,
        width: rect.width,
        height: rect.height,
    })
    .apply_rgba_f32_into(
        src_width,
        src_height,
        src,
        rect.width,
        rect.height,
        &mut dst,
    )?;
    Ok((rect, dst))
}

/// Apply an editorial [`CropSpec`] in place to a dense `RGBA_F32` buffer with
/// zero heap allocation, reusing [`crop_rgba_f32_in_place`].
pub fn apply_crop_rgba_f32_in_place(
    src_width: u32,
    src_height: u32,
    pixels: &mut Vec<[f32; 4]>,
    spec: &CropSpec,
) -> ImgResult<CropRect> {
    spec.validate()?;
    let _ = check_rgba_slice(src_width, src_height, pixels.len(), "geometry crop src")?;
    let rect = resolve_crop(src_width, src_height, spec)?;
    crop_rgba_f32_in_place(
        src_width,
        src_height,
        pixels,
        (rect.x, rect.y, rect.width, rect.height),
    )?;
    Ok(rect)
}

/// Compute the safe inscribed border-free [`CropRect`] for `transform`'s warp
/// (ignoring `transform.auto_crop` and `transform.crop`) with zero heap
/// allocation, validating dimensions against `budget`.
pub fn compute_auto_crop(
    src_width: u32,
    src_height: u32,
    transform: &GeometryTransform,
    budget: &ResourceBudget,
) -> ImgResult<CropRect> {
    let mut warp_only = *transform;
    warp_only.crop = None;
    let warp = compile_warp(src_width, src_height, &warp_only, budget)?;
    find_inscribed_rect(&warp)
}

/// Validate `transform`, check source/canvas/output dimensions against `budget`,
/// compose the single-pass inverse warp, and resolve `auto_crop` and `crop`
/// without reading or allocating pixel buffers.
///
/// Note: `plan_geometry` enforces `budget.validate()` and
/// `budget.check_dimensions` (and returns `output_bytes()` / `scratch_bytes()`);
/// [`apply_geometry_rgba_f32`] additionally enforces
/// `budget.check_alloc_bytes(plan.output_bytes())` before allocating so callers
/// of [`apply_geometry_plan_rgba_f32_into`] can supply a pre-allocated buffer.
pub fn plan_geometry(
    src_width: u32,
    src_height: u32,
    transform: &GeometryTransform,
    budget: &ResourceBudget,
) -> ImgResult<GeometryPlan> {
    let warp = compile_warp(src_width, src_height, transform, budget)?;
    let auto_crop_rect = if transform.auto_crop {
        Some(find_inscribed_rect(&warp)?)
    } else {
        None
    };
    let active = auto_crop_rect.unwrap_or(CropRect::new(0, 0, warp.canvas_w, warp.canvas_h));
    let output_rect = match transform.crop {
        Some(ref spec) => {
            let rel = resolve_crop(active.width, active.height, spec)?;
            CropRect::new(active.x + rel.x, active.y + rel.y, rel.width, rel.height)
        }
        None => active,
    };
    let out_px = budget.check_dimensions(output_rect.width, output_rect.height)?;
    let output_bytes = out_px
        .checked_mul(16)
        .ok_or_else(|| ImgError::overflow("geometry_output_bytes", Some(out_px), Some(16)))?;
    Ok(GeometryPlan {
        warp,
        auto_crop_rect,
        output_rect,
        output_bytes,
        filter: transform.filter,
        border: transform.border,
    })
}

/// Execute a pre-validated [`GeometryPlan`] into a caller-provided destination
/// slice with zero heap allocation.
///
/// Non-finite source samples are sanitized to `0.0` during resampling, RGB
/// outputs preserve HDR range (clamped only to finite `f32`), and resampled
/// alpha is clamped to `[0.0, 1.0]`. When `plan.is_identity_warp()` and
/// `plan.output_rect()` fits within the source image, pixels are copied
/// verbatim without resampling.
pub fn apply_geometry_plan_rgba_f32_into(
    plan: &GeometryPlan,
    src: &[[f32; 4]],
    dst: &mut [[f32; 4]],
) -> ImgResult<()> {
    let (src_w, src_h) = plan.src_dims();
    let _ = check_rgba_slice(src_w, src_h, src.len(), "geometry src")?;
    let (dst_w, dst_h) = plan.output_dims();
    let expected_dst = checked_pixel_count(dst_w, dst_h)?;
    if dst.len() != expected_dst {
        return Err(ImgError::malformed_bounds(
            "geometry dst slice length does not match planned output dimensions",
            None,
            expected_dst as u64,
            dst.len() as u64,
        ));
    }

    let rect = plan.output_rect;
    if plan.warp.is_identity && rect.fits_in(src_w, src_h) {
        return (SpatialOp::Crop {
            x: rect.x,
            y: rect.y,
            width: rect.width,
            height: rect.height,
        })
        .apply_rgba_f32_into(src_w, src_h, src, dst_w, dst_h, dst);
    }

    let sw = src_w as usize;
    let sh = src_h as usize;
    let dw = dst_w as usize;
    let sampler = WarpSampler {
        src,
        sw,
        sh,
        filter: plan.filter,
        border: plan.border,
    };
    for oy in 0..dst_h {
        let dy = f64::from(rect.y + oy) + 0.5;
        let row = &mut dst[(oy as usize) * dw..(oy as usize + 1) * dw];
        for (ox, out_px) in row.iter_mut().enumerate() {
            let dx = f64::from(rect.x + (ox as u32)) + 0.5;
            *out_px = match plan.warp.map_canvas_to_src(dx, dy) {
                Some([px, py]) => sampler.sample(px - 0.5, py - 0.5),
                None => [0.0; 4],
            };
        }
    }
    Ok(())
}

/// Plan and execute a single-pass [`GeometryTransform`] on a dense `RGBA_F32`
/// buffer under `budget`, allocating only the final cropped output buffer
/// (`0` bytes of heap scratch).
pub fn apply_geometry_rgba_f32(
    src_width: u32,
    src_height: u32,
    src: &[[f32; 4]],
    transform: &GeometryTransform,
    budget: &ResourceBudget,
) -> ImgResult<GeometryOutput> {
    budget.validate()?;
    transform.validate()?;
    let _ = budget.check_dimensions(src_width, src_height)?;
    let _ = check_rgba_slice(src_width, src_height, src.len(), "geometry src")?;
    let plan = plan_geometry(src_width, src_height, transform, budget)?;
    plan.apply_rgba_f32(src, budget)
}

// ============================================================================
// Projective Math & Warp Compilation
// ============================================================================

#[inline]
fn safe_norm3(v: [f64; 3]) -> f64 {
    let hi = v[0].abs().max(v[1].abs()).max(v[2].abs());
    if hi == 0.0 || !hi.is_finite() {
        return hi;
    }
    let a = v[0] / hi;
    let b = v[1] / hi;
    let c = v[2] / hi;
    hi * (a * a + b * b + c * c).sqrt()
}

#[inline]
fn det_mat3(m: &[[f64; 3]; 3]) -> f64 {
    let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    let c01 = m[1][2] * m[2][0] - m[1][0] * m[2][2];
    let c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02
}

fn invert_homography_checked(m: &[[f64; 3]; 3], rel_eps: f64) -> ImgResult<[[f64; 3]; 3]> {
    if !color_math::is_mat3_finite(m) {
        return Err(ImgError::malformed(
            "homography matrix entries must be finite",
            None,
        ));
    }
    let det = det_mat3(m);
    let r_prod = safe_norm3(m[0]) * safe_norm3(m[1]) * safe_norm3(m[2]);
    if !det.is_finite()
        || !r_prod.is_finite()
        || r_prod <= 0.0
        || det.abs() < MIN_HOMOGRAPHY_DET
        || det.abs() < rel_eps * r_prod
    {
        return Err(ImgError::malformed(
            "homography matrix is singular or degenerate",
            None,
        ));
    }
    color_math::invert_mat3(m)
        .ok_or_else(|| ImgError::malformed("homography matrix is singular or degenerate", None))
}

/// Closed-form unit-square-to-quad projective homography (Heckbert 1989).
pub(crate) fn unit_square_to_quad(
    p: [[f64; 2]; 4],
    min_area: f64,
    label: &str,
) -> ImgResult<[[f64; 3]; 3]> {
    for pt in &p {
        if !pt[0].is_finite() || !pt[1].is_finite() {
            return Err(ImgError::malformed(
                format!("{label} coordinates must be finite"),
                None,
            ));
        }
    }
    let mut crosses = [0.0f64; 4];
    for i in 0..4 {
        let a = p[i];
        let b = p[(i + 1) % 4];
        let c = p[(i + 2) % 4];
        crosses[i] = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]);
    }
    let all_pos = crosses.iter().all(|&z| z.is_finite() && z > 0.0);
    let all_neg = crosses.iter().all(|&z| z.is_finite() && z < 0.0);
    if !all_pos && !all_neg {
        return Err(ImgError::malformed(
            format!("{label} must form a strictly convex, non-degenerate quadrilateral"),
            None,
        ));
    }
    let area = 0.5 * (crosses[0].abs() + crosses[2].abs());
    let min_cross = crosses.iter().fold(f64::MAX, |acc, &z| acc.min(z.abs()));
    if !area.is_finite() || area < min_area || min_cross < 1.0e-6 * area {
        return Err(ImgError::malformed(
            format!("{label} quadrilateral area is degenerate"),
            None,
        ));
    }

    let (x0, y0) = (p[0][0], p[0][1]);
    let (x1, y1) = (p[1][0], p[1][1]);
    let (x2, y2) = (p[2][0], p[2][1]);
    let (x3, y3) = (p[3][0], p[3][1]);
    let dx1 = x1 - x2;
    let dx2 = x3 - x2;
    let dx3 = x0 - x1 + x2 - x3;
    let dy1 = y1 - y2;
    let dy2 = y3 - y2;
    let dy3 = y0 - y1 + y2 - y3;
    let det = dx1 * dy2 - dx2 * dy1;
    if !det.is_finite() || det.abs() < MIN_HOMOGRAPHY_DET {
        return Err(ImgError::malformed(
            format!("{label} homography is singular"),
            None,
        ));
    }
    let g = (dx3 * dy2 - dx2 * dy3) / det;
    let h = (dx1 * dy3 - dx3 * dy1) / det;
    let fwd = [
        [x1 - x0 + g * x1, x3 - x0 + h * x3, x0],
        [y1 - y0 + g * y1, y3 - y0 + h * y3, y0],
        [g, h, 1.0],
    ];
    if !color_math::is_mat3_finite(&fwd) {
        return Err(ImgError::malformed(
            format!("{label} homography is singular"),
            None,
        ));
    }
    Ok(fwd)
}

#[inline]
fn conjugate_about_center(m: &[[f64; 3]; 3], cx: f64, cy: f64) -> [[f64; 3]; 3] {
    let t_pos = [[1.0, 0.0, cx], [0.0, 1.0, cy], [0.0, 0.0, 1.0]];
    let t_neg = [[1.0, 0.0, -cx], [0.0, 1.0, -cy], [0.0, 0.0, 1.0]];
    color_math::mul_mat3(&t_pos, &color_math::mul_mat3(m, &t_neg))
}

#[inline]
fn project_mat3(m: &[[f64; 3]; 3], x: f64, y: f64, min_w: f64) -> Option<[f64; 2]> {
    let v = color_math::mul_mat3_vec(m, [x, y, 1.0]);
    if !v[2].is_finite() || v[2] <= min_w {
        return None;
    }
    let px = v[0] / v[2];
    let py = v[1] / v[2];
    (px.is_finite() && py.is_finite()).then_some([px, py])
}

#[inline]
fn sin_cos_deg(deg: f64) -> (f64, f64) {
    let r = deg.rem_euclid(360.0);
    if r == 0.0 || r == 360.0 {
        (0.0, 1.0)
    } else if r == 90.0 {
        (1.0, 0.0)
    } else if r == 180.0 {
        (0.0, -1.0)
    } else if r == 270.0 {
        (-1.0, 0.0)
    } else {
        r.to_radians().sin_cos()
    }
}

fn compile_warp(
    src_w: u32,
    src_h: u32,
    transform: &GeometryTransform,
    budget: &ResourceBudget,
) -> ImgResult<CompiledWarp> {
    budget.validate()?;
    transform.validate()?;
    let _ = budget.check_dimensions(src_w, src_h)?;
    let (canvas_w, canvas_h) = transform.output_size.unwrap_or((src_w, src_h));
    let _ = budget.check_dimensions(canvas_w, canvas_h)?;

    let (sin_t, cos_t) = sin_cos_deg(transform.rotate_deg);
    let h_is_id = transform.homography.is_none_or(|h| h.is_identity());
    let k_is_id = transform.keystone.is_identity();
    let d_is_id = transform.distortion.is_identity();
    let s_is_id = transform.scale == 1.0;
    let is_identity = d_is_id && k_is_id && h_is_id && s_is_id && sin_t == 0.0 && cos_t == 1.0;
    let is_exact_axis_aligned =
        d_is_id && k_is_id && h_is_id && s_is_id && (sin_t == 0.0 || cos_t == 0.0);

    let swf = f64::from(src_w);
    let shf = f64::from(src_h);
    let cwf = f64::from(canvas_w);
    let chf = f64::from(canvas_h);

    let mut m_inv = if k_is_id && h_is_id && s_is_id && sin_t == 0.0 && cos_t == 1.0 {
        IDENTITY_MAT3
    } else {
        let k_inv = transform.keystone.inverse_matrix(src_w, src_h);
        let h_inv = match transform.homography {
            Some(ref h) if !h.is_identity() => {
                invert_homography_checked(&h.matrix, RAW_HOMOGRAPHY_REL_DET)?
            }
            _ => IDENTITY_MAT3,
        };
        let inv_s = 1.0 / transform.scale;
        let c = cos_t * inv_s;
        let s = sin_t * inv_s;
        let rs_inv_c = [[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]];
        let rs_inv = conjugate_about_center(&rs_inv_c, 0.5 * cwf, 0.5 * chf);
        let raw = color_math::mul_mat3(&k_inv, &color_math::mul_mat3(&h_inv, &rs_inv));
        if !color_math::is_mat3_finite(&raw) {
            return Err(ImgError::malformed(
                "composed inverse homography overflowed to non-finite entries",
                None,
            ));
        }
        raw
    };

    // `w(x, y)` is affine, so its extrema on `[0, canvas_w] × [0, canvas_h]`
    // occur at the four corners. Require strictly positive `w` everywhere
    // (never silently negating a flipped matrix).
    let corners = [(0.0, 0.0), (cwf, 0.0), (0.0, chf), (cwf, chf)];
    let mut w_min = f64::MAX;
    let mut w_max = 0.0f64;
    for &(cx, cy) in &corners {
        let w = m_inv[2][0] * cx + m_inv[2][1] * cy + m_inv[2][2];
        if !w.is_finite() || w <= 0.0 {
            return Err(ImgError::malformed(
                "homography crosses or lies behind the projective horizon (w <= 0) on the output canvas",
                None,
            ));
        }
        w_min = w_min.min(w);
        w_max = w_max.max(w);
    }
    let w_center = m_inv[2][0] * (0.5 * cwf) + m_inv[2][1] * (0.5 * chf) + m_inv[2][2];
    if !w_center.is_finite() || w_center <= 0.0 || w_min <= MIN_PROJECTIVE_W * w_max {
        return Err(ImgError::malformed(
            "homography approaches or crosses the projective horizon on the output canvas",
            None,
        ));
    }
    if w_center != 1.0 {
        let inv_wc = 1.0 / w_center;
        for row in &mut m_inv {
            for v in row.iter_mut() {
                *v *= inv_wc;
            }
        }
        if !color_math::is_mat3_finite(&m_inv) {
            return Err(ImgError::malformed(
                "normalized inverse homography is non-finite",
                None,
            ));
        }
    }

    // Verify non-singularity in normalized `[0, 1]^2` canvas/source coordinates
    // and ensure every projected canvas corner is finite with `w > MIN_PROJECTIVE_W`.
    if !is_exact_axis_aligned {
        let s_src_inv = [
            [1.0 / swf, 0.0, 0.0],
            [0.0, 1.0 / shf, 0.0],
            [0.0, 0.0, 1.0],
        ];
        let s_dst = [[cwf, 0.0, 0.0], [0.0, chf, 0.0], [0.0, 0.0, 1.0]];
        let m_norm = color_math::mul_mat3(&s_src_inv, &color_math::mul_mat3(&m_inv, &s_dst));
        let _ = invert_homography_checked(&m_norm, MIN_HOMOGRAPHY_DET)?;
        for &(cx, cy) in &corners {
            if project_mat3(&m_inv, cx, cy, MIN_PROJECTIVE_W).is_none() {
                return Err(ImgError::malformed(
                    "homography projects a canvas corner to a non-finite or near-horizon point",
                    None,
                ));
            }
        }
    }

    let dist_cx = transform.distortion.center[0] * swf;
    let dist_cy = transform.distortion.center[1] * shf;
    let mx = dist_cx.max(swf - dist_cx);
    let my = dist_cy.max(shf - dist_cy);
    let r_norm_sq = (mx * mx + my * my).max(1.0e-24);
    let max_r2 = if d_is_id {
        None
    } else {
        transform.distortion.max_monotonic_r2()
    };

    Ok(CompiledWarp {
        src_w,
        src_h,
        canvas_w,
        canvas_h,
        m_inv,
        has_distortion: !d_is_id,
        k1: transform.distortion.k1,
        k2: transform.distortion.k2,
        dist_cx,
        dist_cy,
        inv_r_norm_sq: 1.0 / r_norm_sq,
        max_r2,
        is_identity,
        is_exact_axis_aligned,
    })
}

// ============================================================================
// Inscribed Auto-Crop (0 B Heap Scratch)
// ============================================================================

/// Inclusive integer pixel bounds `[x0, x1] × [y0, y1]`.
#[derive(Clone, Copy)]
struct BoxBounds {
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
}

impl BoxBounds {
    #[inline]
    const fn to_rect(self) -> CropRect {
        CropRect::new(
            self.x0,
            self.y0,
            self.x1 - self.x0 + 1,
            self.y1 - self.y0 + 1,
        )
    }

    #[inline]
    const fn width(self) -> u32 {
        self.x1 - self.x0 + 1
    }

    #[inline]
    const fn height(self) -> u32 {
        self.y1 - self.y0 + 1
    }

    #[inline]
    const fn area(self) -> u64 {
        (self.width() as u64) * (self.height() as u64)
    }

    #[inline]
    fn center_dist_sq(self, cw: u32, ch: u32) -> f64 {
        let bx = 0.5 * (f64::from(self.x0) + f64::from(self.x1) + 1.0);
        let by = 0.5 * (f64::from(self.y0) + f64::from(self.y1) + 1.0);
        let dx = bx - 0.5 * f64::from(cw);
        let dy = by - 0.5 * f64::from(ch);
        dx * dx + dy * dy
    }
}

#[derive(Clone, Copy)]
struct AutoCropCtx<'a> {
    warp: &'a CompiledWarp,
    eps_x: f64,
    eps_y: f64,
}

impl AutoCropCtx<'_> {
    #[inline]
    fn px_valid(self, x: u32, y: u32) -> bool {
        self.warp.canvas_pixel_valid(x, y, self.eps_x, self.eps_y)
    }

    fn segment_u_valid(self, a: [f64; 2], b: [f64; 2]) -> bool {
        let dux = b[0] - a[0];
        let duy = b[1] - a[1];
        let du2 = (dux * dux + duy * duy) * self.warp.inv_r_norm_sq;
        let thresh = AUTO_CROP_MAX_NORM_STEP * AUTO_CROP_MAX_NORM_STEP;
        if !du2.is_finite() {
            return false;
        }
        if du2 <= thresh {
            return true;
        }
        let steps = (du2.sqrt() / AUTO_CROP_MAX_NORM_STEP)
            .ceil()
            .clamp(2.0, AUTO_CROP_MAX_SUBSTEPS as f64) as usize;
        let inv = 1.0 / (steps as f64);
        for k in 1..steps {
            let t = (k as f64) * inv;
            let ux = a[0] + t * dux;
            let uy = a[1] + t * duy;
            if !self.warp.undistorted_valid(ux, uy, self.eps_x, self.eps_y) {
                return false;
            }
        }
        true
    }

    fn h_edge_valid_exact(self, x0: u32, x1: u32, y: u32) -> bool {
        let dy = f64::from(y) + 0.5;
        if !self.warp.has_distortion {
            for x in x0..=x1 {
                if !self
                    .warp
                    .canvas_point_valid(f64::from(x) + 0.5, dy, self.eps_x, self.eps_y)
                {
                    return false;
                }
            }
            return true;
        }
        let mut prev: Option<[f64; 2]> = None;
        for x in x0..=x1 {
            let Some(u) = self.warp.project_to_undistorted(f64::from(x) + 0.5, dy) else {
                return false;
            };
            if !self
                .warp
                .undistorted_valid(u[0], u[1], self.eps_x, self.eps_y)
            {
                return false;
            }
            if let Some(p) = prev
                && !self.segment_u_valid(p, u)
            {
                return false;
            }
            prev = Some(u);
        }
        true
    }

    fn v_edge_valid_exact(self, x: u32, y0: u32, y1: u32) -> bool {
        let dx = f64::from(x) + 0.5;
        if !self.warp.has_distortion {
            for y in y0..=y1 {
                if !self
                    .warp
                    .canvas_point_valid(dx, f64::from(y) + 0.5, self.eps_x, self.eps_y)
                {
                    return false;
                }
            }
            return true;
        }
        let mut prev: Option<[f64; 2]> = None;
        for y in y0..=y1 {
            let Some(u) = self.warp.project_to_undistorted(dx, f64::from(y) + 0.5) else {
                return false;
            };
            if !self
                .warp
                .undistorted_valid(u[0], u[1], self.eps_x, self.eps_y)
            {
                return false;
            }
            if let Some(p) = prev
                && !self.segment_u_valid(p, u)
            {
                return false;
            }
            prev = Some(u);
        }
        true
    }

    /// Because `m_inv` is a diffeomorphism on the canvas (`w > 0`) and radial
    /// distortion is restricted to its strictly monotonic disk `r^2 < max_r2`,
    /// the valid region is simply connected (no interior holes). Checking the
    /// full perimeter (with `u`-space subdivision on distorted large steps)
    /// therefore certifies the entire rectangle.
    fn box_valid_exact(self, b: BoxBounds) -> bool {
        self.h_edge_valid_exact(b.x0, b.x1, b.y0)
            && (b.y1 == b.y0 || self.h_edge_valid_exact(b.x0, b.x1, b.y1))
            && self.v_edge_valid_exact(b.x0, b.y0, b.y1)
            && (b.x1 == b.x0 || self.v_edge_valid_exact(b.x1, b.y0, b.y1))
    }

    fn box_valid_sampled(self, b: BoxBounds) -> bool {
        if !self.px_valid(b.x0, b.y0)
            || !self.px_valid(b.x1, b.y0)
            || !self.px_valid(b.x0, b.y1)
            || !self.px_valid(b.x1, b.y1)
        {
            return false;
        }
        if !self.warp.has_distortion {
            return true;
        }
        let span_x = b.x1 - b.x0;
        if span_x > 1 {
            let n = (span_x as usize).min(AUTO_CROP_EDGE_SAMPLES);
            for k in 1..n {
                let x = b.x0 + (((span_x as u64) * (k as u64)) / (n as u64)) as u32;
                if !self.px_valid(x, b.y0) || !self.px_valid(x, b.y1) {
                    return false;
                }
            }
        }
        let span_y = b.y1 - b.y0;
        if span_y > 1 {
            let n = (span_y as usize).min(AUTO_CROP_EDGE_SAMPLES);
            for k in 1..n {
                let y = b.y0 + (((span_y as u64) * (k as u64)) / (n as u64)) as u32;
                if !self.px_valid(b.x0, y) || !self.px_valid(b.x1, y) {
                    return false;
                }
            }
        }
        true
    }

    fn shrink_to_valid_exact(self, mut b: BoxBounds) -> Option<BoxBounds> {
        let mut fine_steps = 0usize;
        loop {
            let top_ok = self.h_edge_valid_exact(b.x0, b.x1, b.y0);
            let bot_ok = b.y1 == b.y0 || self.h_edge_valid_exact(b.x0, b.x1, b.y1);
            let left_ok = self.v_edge_valid_exact(b.x0, b.y0, b.y1);
            let right_ok = b.x1 == b.x0 || self.v_edge_valid_exact(b.x1, b.y0, b.y1);
            if top_ok && bot_ok && left_ok && right_ok {
                return Some(b);
            }
            if b.x0 == b.x1 && b.y0 == b.y1 {
                return None;
            }
            // Prefer shrinking the failing axis that sacrifices fewer pixels
            // (trimming x removes `height` pixels; trimming y removes `width`).
            let can_x = b.x0 < b.x1 && (!left_ok || !right_ok);
            let can_y = b.y0 < b.y1 && (!top_ok || !bot_ok);
            let shrink_x = if can_x && can_y {
                b.height() <= b.width()
            } else if can_x {
                true
            } else if can_y {
                false
            } else {
                // Single-row or single-column box with an invalid interior pixel.
                b.x0 < b.x1
            };

            if fine_steps < AUTO_CROP_FINE_SHRINK_STEPS {
                fine_steps += 1;
                if shrink_x {
                    if !left_ok && b.x0 < b.x1 {
                        b.x0 += 1;
                    }
                    if !right_ok && b.x0 < b.x1 {
                        b.x1 -= 1;
                    }
                    if left_ok && right_ok && b.x0 < b.x1 {
                        b.x0 += 1;
                    }
                } else {
                    if !top_ok && b.y0 < b.y1 {
                        b.y0 += 1;
                    }
                    if !bot_ok && b.y0 < b.y1 {
                        b.y1 -= 1;
                    }
                    if top_ok && bot_ok && b.y0 < b.y1 {
                        b.y0 += 1;
                    }
                }
                continue;
            }

            // Exponential + binary shrink keeps worst-case runtime
            // `O((cw + ch) * log^2(cw + ch))` even under extreme distortion.
            if shrink_x {
                if !left_ok {
                    b.x0 = shrink_inward_up(b.x0, b.x1, |x| self.v_edge_valid_exact(x, b.y0, b.y1));
                } else if !right_ok {
                    b.x1 =
                        shrink_inward_down(b.x0, b.x1, |x| self.v_edge_valid_exact(x, b.y0, b.y1));
                } else {
                    b.x0 += (b.x1 - b.x0).div_ceil(2);
                }
            } else if !top_ok {
                b.y0 = shrink_inward_up(b.y0, b.y1, |y| self.h_edge_valid_exact(b.x0, b.x1, y));
            } else if !bot_ok {
                b.y1 = shrink_inward_down(b.y0, b.y1, |y| self.h_edge_valid_exact(b.x0, b.x1, y));
            } else {
                b.y0 += (b.y1 - b.y0).div_ceil(2);
            }
        }
    }

    fn expand_sampled(self, seed: BoxBounds) -> BoxBounds {
        let max_x = self.warp.canvas_w - 1;
        let max_y = self.warp.canvas_h - 1;
        let mut b = seed;

        // 1. Balanced uniform expansion on all four sides (clamped to canvas).
        let max_d = b.x0.max(max_x - b.x1).max(b.y0).max(max_y - b.y1);
        let d = max_true_step(max_d, |s| {
            self.box_valid_sampled(BoxBounds {
                x0: b.x0.saturating_sub(s),
                y0: b.y0.saturating_sub(s),
                x1: b.x1.saturating_add(s).min(max_x),
                y1: b.y1.saturating_add(s).min(max_y),
            })
        });
        b = BoxBounds {
            x0: b.x0.saturating_sub(d),
            y0: b.y0.saturating_sub(d),
            x1: b.x1.saturating_add(d).min(max_x),
            y1: b.y1.saturating_add(d).min(max_y),
        };

        // 2. Compare horizontal-first vs vertical-first symmetric + per-edge
        //    expansion and retain the larger (more centered on ties) box.
        let expand_x = |mut r: BoxBounds| {
            let ds = max_true_step(r.x0.min(max_x - r.x1), |s| {
                self.box_valid_sampled(BoxBounds {
                    x0: r.x0 - s,
                    x1: r.x1 + s,
                    ..r
                })
            });
            r.x0 -= ds;
            r.x1 += ds;
            let dl = max_true_step(r.x0, |s| {
                self.box_valid_sampled(BoxBounds { x0: r.x0 - s, ..r })
            });
            r.x0 -= dl;
            let dr = max_true_step(max_x - r.x1, |s| {
                self.box_valid_sampled(BoxBounds { x1: r.x1 + s, ..r })
            });
            r.x1 += dr;
            r
        };
        let expand_y = |mut r: BoxBounds| {
            let ds = max_true_step(r.y0.min(max_y - r.y1), |s| {
                self.box_valid_sampled(BoxBounds {
                    y0: r.y0 - s,
                    y1: r.y1 + s,
                    ..r
                })
            });
            r.y0 -= ds;
            r.y1 += ds;
            let dt = max_true_step(r.y0, |s| {
                self.box_valid_sampled(BoxBounds { y0: r.y0 - s, ..r })
            });
            r.y0 -= dt;
            let db = max_true_step(max_y - r.y1, |s| {
                self.box_valid_sampled(BoxBounds { y1: r.y1 + s, ..r })
            });
            r.y1 += db;
            r
        };

        let xy = expand_y(expand_x(b));
        let yx = expand_x(expand_y(b));
        pick_better(Some(xy), yx, self.warp.canvas_w, self.warp.canvas_h)
    }

    fn centered_candidate(self, cx: f64, cy: f64) -> Option<BoxBounds> {
        let cw = self.warp.canvas_w;
        let ch = self.warp.canvas_h;
        let cwf = f64::from(cw);
        let chf = f64::from(ch);
        if !cx.is_finite() || !cy.is_finite() || cx < 0.0 || cx > cwf || cy < 0.0 || cy > chf {
            return None;
        }
        let ix = (cx.floor().clamp(0.0, f64::from(cw - 1))) as u32;
        let iy = (cy.floor().clamp(0.0, f64::from(ch - 1))) as u32;
        let mut best = if self.px_valid(ix, iy) {
            Some(BoxBounds {
                x0: ix,
                y0: iy,
                x1: ix,
                y1: iy,
            })
        } else {
            None
        };

        let box_at = |t: f64| -> Option<BoxBounds> {
            let hw = 0.5 * t * cwf;
            let hh = 0.5 * t * chf;
            let x0 = (cx - hw).ceil().clamp(0.0, f64::from(cw - 1)) as u32;
            let x1 = (cx + hw - 1.0).floor().clamp(0.0, f64::from(cw - 1)) as u32;
            let y0 = (cy - hh).ceil().clamp(0.0, f64::from(ch - 1)) as u32;
            let y1 = (cy + hh - 1.0).floor().clamp(0.0, f64::from(ch - 1)) as u32;
            (x0 <= x1 && y0 <= y1).then_some(BoxBounds { x0, y0, x1, y1 })
        };

        let mut lo = 0.0f64;
        let mut hi = 1.0f64;
        for _ in 0..24 {
            let mid = 0.5 * (lo + hi);
            if let Some(cand) = box_at(mid)
                && self.box_valid_sampled(cand)
            {
                best = Some(pick_better(best, cand, cw, ch));
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let seed = best?;
        let expanded = self.expand_sampled(seed);
        self.shrink_to_valid_exact(expanded)
    }

    fn coarse_grid_candidate(self) -> Option<BoxBounds> {
        let cw = self.warp.canvas_w;
        let ch = self.warp.canvas_h;
        let gx = (cw as usize).min(AUTO_CROP_GRID);
        let gy = (ch as usize).min(AUTO_CROP_GRID);
        let mut xs = [0u32; AUTO_CROP_GRID + 1];
        let mut ys = [0u32; AUTO_CROP_GRID + 1];
        for (i, slot) in xs[..=gx].iter_mut().enumerate() {
            *slot = (((cw as u64) * (i as u64)) / (gx as u64)) as u32;
        }
        for (j, slot) in ys[..=gy].iter_mut().enumerate() {
            *slot = (((ch as u64) * (j as u64)) / (gy as u64)) as u32;
        }

        let mut heights = [0usize; AUTO_CROP_GRID];
        let mut stack = [0usize; AUTO_CROP_GRID];
        let mut best: Option<BoxBounds> = None;
        let mut fallback_px: Option<BoxBounds> = None;

        for j in 0..gy {
            let y0 = ys[j];
            let y1 = ys[j + 1] - 1;
            let ym = y0 + (y1 - y0) / 2;
            for i in 0..gx {
                let x0 = xs[i];
                let x1 = xs[i + 1] - 1;
                let xm = x0 + (x1 - x0) / 2;
                let corners_ok = self.px_valid(x0, y0)
                    && self.px_valid(x1, y0)
                    && self.px_valid(x0, y1)
                    && self.px_valid(x1, y1);
                let cell_ok = corners_ok
                    && (!self.warp.has_distortion
                        || (self.px_valid(xm, y0)
                            && self.px_valid(xm, y1)
                            && self.px_valid(x0, ym)
                            && self.px_valid(x1, ym)));
                if cell_ok {
                    heights[i] += 1;
                } else {
                    heights[i] = 0;
                    if fallback_px.is_none() && self.px_valid(xm, ym) {
                        fallback_px = Some(BoxBounds {
                            x0: xm,
                            y0: ym,
                            x1: xm,
                            y1: ym,
                        });
                    }
                }
            }

            // Largest rectangle in histogram using exact pixel bounds.
            let mut sp = 0usize;
            for i in 0..=gx {
                let cur_h = if i == gx { 0 } else { heights[i] };
                while sp > 0 && heights[stack[sp - 1]] > cur_h {
                    sp -= 1;
                    let h_cells = heights[stack[sp]];
                    let left = if sp == 0 { 0 } else { stack[sp - 1] + 1 };
                    let top = j + 1 - h_cells;
                    let cand = BoxBounds {
                        x0: xs[left],
                        y0: ys[top],
                        x1: xs[i] - 1,
                        y1,
                    };
                    best = Some(pick_better(best, cand, cw, ch));
                }
                if i < gx {
                    stack[sp] = i;
                    sp += 1;
                }
            }
        }

        let seed = best.or(fallback_px)?;
        let valid_seed = if self.box_valid_sampled(seed) {
            seed
        } else {
            self.shrink_to_valid_exact(seed)?
        };
        let expanded = self.expand_sampled(valid_seed);
        self.shrink_to_valid_exact(expanded)
    }
}

fn max_true_step<F: Fn(u32) -> bool>(hi_limit: u32, pred: F) -> u32 {
    if hi_limit == 0 {
        return 0;
    }
    let mut lo = 0u32;
    let mut hi = hi_limit;
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if pred(mid) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}

fn shrink_inward_up<F: Fn(u32) -> bool>(start: u32, limit: u32, pred: F) -> u32 {
    if start >= limit {
        return limit;
    }
    let mut step = 1u32;
    let mut bad = start;
    loop {
        let next = start.saturating_add(step).min(limit);
        if pred(next) {
            let mut lo = bad + 1;
            let mut hi = next;
            while lo < hi {
                let mid = lo + (hi - lo) / 2;
                if pred(mid) {
                    hi = mid;
                } else {
                    lo = mid + 1;
                }
            }
            return lo;
        }
        if next == limit {
            return start + (limit - start).div_ceil(2);
        }
        bad = next;
        step = step.saturating_mul(2);
    }
}

fn shrink_inward_down<F: Fn(u32) -> bool>(limit: u32, start: u32, pred: F) -> u32 {
    if start <= limit {
        return limit;
    }
    let mut step = 1u32;
    let mut bad = start;
    loop {
        let next = start.saturating_sub(step).max(limit);
        if pred(next) {
            let mut lo = next;
            let mut hi = bad - 1;
            while lo < hi {
                let mid = lo + (hi - lo).div_ceil(2);
                if pred(mid) {
                    lo = mid;
                } else {
                    hi = mid - 1;
                }
            }
            return lo;
        }
        if next == limit {
            return start - (start - limit).div_ceil(2);
        }
        bad = next;
        step = step.saturating_mul(2);
    }
}

#[inline]
fn pick_better(cur: Option<BoxBounds>, cand: BoxBounds, cw: u32, ch: u32) -> BoxBounds {
    match cur {
        None => cand,
        Some(prev) => {
            let ca = cand.area();
            let pa = prev.area();
            if ca > pa || (ca == pa && cand.center_dist_sq(cw, ch) < prev.center_dist_sq(cw, ch)) {
                cand
            } else {
                prev
            }
        }
    }
}

fn find_inscribed_rect(warp: &CompiledWarp) -> ImgResult<CropRect> {
    let cw = warp.canvas_w;
    let ch = warp.canvas_h;
    if warp.is_identity {
        return Ok(CropRect::new(0, 0, cw.min(warp.src_w), ch.min(warp.src_h)));
    }
    let (eps_x, eps_y) = warp.auto_crop_margins();
    let ctx = AutoCropCtx { warp, eps_x, eps_y };
    let full = BoxBounds {
        x0: 0,
        y0: 0,
        x1: cw - 1,
        y1: ch - 1,
    };
    if ctx.box_valid_exact(full) {
        return Ok(full.to_rect());
    }

    let mut best: Option<BoxBounds> = None;
    if let Some(c) = ctx.coarse_grid_candidate() {
        best = Some(pick_better(best, c, cw, ch));
    }
    if let Some(c) = ctx.centered_candidate(0.5 * f64::from(cw), 0.5 * f64::from(ch)) {
        best = Some(pick_better(best, c, cw, ch));
    }
    // Also probe the forward-projected source center so small/off-center valid
    // regions (e.g. extreme zoom-out or shifted homography) are still found.
    if let Some(m_fwd) = color_math::invert_mat3(&warp.m_inv)
        && let Some([scx, scy]) = project_mat3(
            &m_fwd,
            0.5 * f64::from(warp.src_w),
            0.5 * f64::from(warp.src_h),
            MIN_PROJECTIVE_W,
        )
        && let Some(c) = ctx.centered_candidate(scx, scy)
    {
        best = Some(pick_better(best, c, cw, ch));
    }

    best.map(BoxBounds::to_rect).ok_or_else(|| {
        ImgError::malformed(
            "auto_crop found no valid inscribed rectangle within the destination canvas",
            None,
        )
    })
}

// ============================================================================
// Single-Pass 2D Resampling (Reusing `spatial.rs` Kernels & Border Policy)
// ============================================================================

struct WarpSampler<'a> {
    src: &'a [[f32; 4]],
    sw: usize,
    sh: usize,
    filter: ResampleFilter,
    border: BorderMode,
}

#[inline]
fn finite_f32_to_f64(v: f32) -> f64 {
    if v.is_finite() { f64::from(v) } else { 0.0 }
}

#[inline]
fn clamp_f64_to_f32(v: f64) -> f32 {
    if !v.is_finite() {
        0.0
    } else {
        v.clamp(f64::from(f32::MIN), f64::from(f32::MAX)) as f32
    }
}

#[inline]
fn prepare_coord_for_border(coord: f64, len: usize, tap_border: BorderMode) -> f64 {
    if len <= 1 || !coord.is_finite() {
        return 0.0;
    }
    match tap_border {
        BorderMode::Clamp | BorderMode::Zero => coord.clamp(-4.0, (len as f64) + 3.0),
        BorderMode::Reflect => {
            if coord.abs() > 1.0e9 {
                let period = 2.0 * ((len - 1) as f64);
                let wrapped = coord.rem_euclid(period);
                if wrapped.is_finite() { wrapped } else { 0.0 }
            } else {
                coord
            }
        }
    }
}

#[inline]
fn build_1d_taps(
    coord: f64,
    len: usize,
    filter: ResampleFilter,
    tap_border: BorderMode,
) -> (usize, [usize; MAX_WARP_TAPS], [f64; MAX_WARP_TAPS]) {
    let mut idx = [0usize; MAX_WARP_TAPS];
    let mut w = [0.0f64; MAX_WARP_TAPS];
    let c = prepare_coord_for_border(coord, len, tap_border);
    let base_f = c.floor();
    let base = base_f as isize;
    let frac = c - base_f;

    let (count, start_off) = match filter {
        ResampleFilter::Bilinear => {
            w[0] = 1.0 - frac;
            w[1] = frac;
            (2usize, 0isize)
        }
        ResampleFilter::Bicubic => {
            for (k, slot) in w[..4].iter_mut().enumerate() {
                let off = (k as isize) - 1;
                *slot = kernels::catmull_rom(frac - (off as f64));
            }
            (4usize, -1isize)
        }
        ResampleFilter::Lanczos3 => {
            for (k, slot) in w[..6].iter_mut().enumerate() {
                let off = (k as isize) - 2;
                *slot = kernels::lanczos3(frac - (off as f64));
            }
            (6usize, -2isize)
        }
    };

    let mut sum = 0.0f64;
    for k in 0..count {
        let pos = base.saturating_add(start_off + (k as isize));
        idx[k] = resolve_border_coord(pos, len, tap_border).unwrap_or(0);
        sum += w[k];
    }
    if sum.is_finite() && sum.abs() > 1.0e-12 {
        let inv = 1.0 / sum;
        for slot in &mut w[..count] {
            *slot *= inv;
        }
    } else {
        w = [0.0; MAX_WARP_TAPS];
        w[0] = 1.0;
        idx[0] = resolve_border_coord(base, len, tap_border).unwrap_or(0);
        return (1, idx, w);
    }
    (count, idx, w)
}

impl WarpSampler<'_> {
    #[inline]
    fn sample(&self, sx: f64, sy: f64) -> [f32; 4] {
        if !sx.is_finite() || !sy.is_finite() || self.sw == 0 || self.sh == 0 {
            return [0.0; 4];
        }
        let tap_border = match self.border {
            BorderMode::Zero => {
                if sx < 0.0
                    || sy < 0.0
                    || sx > ((self.sw - 1) as f64)
                    || sy > ((self.sh - 1) as f64)
                {
                    return [0.0; 4];
                }
                // Clamp outer support taps for in-domain centers so Bicubic and
                // Lanczos3 do not bleed transparent/black fringes across edges.
                BorderMode::Clamp
            }
            BorderMode::Clamp => BorderMode::Clamp,
            BorderMode::Reflect => BorderMode::Reflect,
        };

        let (nx, ix, wx) = build_1d_taps(sx, self.sw, self.filter, tap_border);
        let (ny, iy, wy) = build_1d_taps(sy, self.sh, self.filter, tap_border);

        let mut acc = [0.0f64; 4];
        for ty in 0..ny {
            let wy_t = wy[ty];
            if wy_t == 0.0 {
                continue;
            }
            let row = &self.src[iy[ty] * self.sw..(iy[ty] + 1) * self.sw];
            let mut r_acc = [0.0f64; 4];
            for tx in 0..nx {
                let wx_t = wx[tx];
                if wx_t == 0.0 {
                    continue;
                }
                let p = row[ix[tx]];
                r_acc[0] += wx_t * finite_f32_to_f64(p[0]);
                r_acc[1] += wx_t * finite_f32_to_f64(p[1]);
                r_acc[2] += wx_t * finite_f32_to_f64(p[2]);
                r_acc[3] += wx_t * finite_f32_to_f64(p[3]);
            }
            acc[0] += wy_t * r_acc[0];
            acc[1] += wy_t * r_acc[1];
            acc[2] += wy_t * r_acc[2];
            acc[3] += wy_t * r_acc[3];
        }

        [
            clamp_f64_to_f32(acc[0]),
            clamp_f64_to_f32(acc[1]),
            clamp_f64_to_f32(acc[2]),
            if acc[3].is_finite() {
                acc[3].clamp(0.0, 1.0) as f32
            } else {
                0.0
            },
        ]
    }
}

/// Exported, pre-validated inverse-warp parameters produced by
/// [`GeometryPlan::warp_params`] for exact hardware/GPU evaluation matching
/// [`apply_geometry_plan_rgba_f32_into`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GeometryWarpParams {
    /// Inverse projective matrix (`canvas -> undistorted src`), normalized so
    /// `w == 1.0` at the canvas center and strictly positive at all 4 corners.
    pub inv_homography: [[f64; 3]; 3],
    /// Whether Brown-Conrady `k1`/`k2` radial distortion is active.
    pub has_distortion: bool,
    /// Quadratic radial distortion coefficient.
    pub k1: f64,
    /// Quartic radial distortion coefficient.
    pub k2: f64,
    /// Distortion center `[cx, cy]` in continuous source pixel coordinates.
    pub dist_center: [f64; 2],
    /// Reciprocal squared normalization radius used to compute `r2`.
    pub inv_r_norm_sq: f64,
    /// Optional exclusive monotonic fold-over bound on `r2` (`r2 >= max_r2`
    /// emits `[0.0; 4]`).
    pub max_r2: Option<f64>,
    /// True when the warp is an exact identity mapping.
    pub is_identity: bool,
    /// Resampling kernel.
    pub filter: ResampleFilter,
    /// Boundary handling policy.
    pub border: BorderMode,
}

impl GeometryPlan {
    /// Resampling kernel selected for this plan.
    #[inline]
    pub const fn filter(&self) -> ResampleFilter {
        self.filter
    }

    /// Boundary policy selected for this plan.
    #[inline]
    pub const fn border(&self) -> BorderMode {
        self.border
    }

    /// Export the compiled inverse-warp coefficients for exact GPU evaluation.
    #[inline]
    pub const fn warp_params(&self) -> GeometryWarpParams {
        GeometryWarpParams {
            inv_homography: self.warp.m_inv,
            has_distortion: self.warp.has_distortion,
            k1: self.warp.k1,
            k2: self.warp.k2,
            dist_center: [self.warp.dist_cx, self.warp.dist_cy],
            inv_r_norm_sq: self.warp.inv_r_norm_sq,
            max_r2: self.warp.max_r2,
            is_identity: self.warp.is_identity,
            filter: self.filter,
            border: self.border,
        }
    }
}
