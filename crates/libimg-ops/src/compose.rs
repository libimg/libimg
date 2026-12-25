use libimg_core::{ImgError, ImgResult};
use serde::{Deserialize, Serialize};

use crate::{OpKind, check_rgba_slice, checked_tile_needed, point::check_finite_4};

/// Validate [`MaskLerp`](crate::Op::MaskLerp) parameters.
pub fn validate_mask_lerp(target: [f32; 4], amount: f32) -> ImgResult<()> {
    check_finite_4(target, "mask_lerp_target")?;
    if !amount.is_finite()
        || !(1.0 - amount).is_finite()
        || !target.iter().all(|t| (t * amount).is_finite())
    {
        return Err(ImgError::malformed(
            "mask_lerp parameters produce non-finite intermediate values",
            None,
        ));
    }
    Ok(())
}

/// Evaluate linear blend toward `target` by `amount`.
#[inline]
pub fn eval_mask_lerp(px: [f32; 4], target: [f32; 4], amount: f32) -> [f32; 4] {
    let inv = 1.0 - amount;
    [
        px[0].mul_add(inv, target[0] * amount),
        px[1].mul_add(inv, target[1] * amount),
        px[2].mul_add(inv, target[2] * amount),
        px[3].mul_add(inv, target[3] * amount),
    ]
}

/// Premultiplied RGBA Porter-Duff / SVG compositing operators.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PorterDuff {
    /// `src + dst * (1 - src.a)`
    Over,
    /// `src * dst.a`
    In,
    /// `src * (1 - dst.a)`
    Out,
    /// `src + dst - src * dst`
    Screen,
    /// `src * dst + src * (1 - dst.a) + dst * (1 - src.a)` (alpha: `sa + da - sa * da`)
    Multiply,
}

impl PorterDuff {
    #[inline]
    pub const fn kind(self) -> OpKind {
        OpKind::Compose
    }

    #[inline]
    pub const fn id(self) -> &'static str {
        match self {
            Self::Over => "porter_duff_over",
            Self::In => "porter_duff_in",
            Self::Out => "porter_duff_out",
            Self::Screen => "porter_duff_screen",
            Self::Multiply => "porter_duff_multiply",
        }
    }

    #[inline]
    pub const fn halo_radius(self) -> (u32, u32) {
        (0, 0)
    }

    /// Composite premultiplied `src` onto premultiplied `dst` at full coverage (`1.0`).
    #[inline]
    pub fn compose_pixel(self, src: [f32; 4], dst: [f32; 4]) -> [f32; 4] {
        let sa = src[3];
        let da = dst[3];
        match self {
            Self::Over => {
                let inv_sa = 1.0 - sa;
                [
                    src[0] + dst[0] * inv_sa,
                    src[1] + dst[1] * inv_sa,
                    src[2] + dst[2] * inv_sa,
                    sa + da * inv_sa,
                ]
            }
            Self::In => [src[0] * da, src[1] * da, src[2] * da, sa * da],
            Self::Out => {
                let inv_da = 1.0 - da;
                [
                    src[0] * inv_da,
                    src[1] * inv_da,
                    src[2] * inv_da,
                    sa * inv_da,
                ]
            }
            Self::Screen => [
                src[0] + dst[0] - src[0] * dst[0],
                src[1] + dst[1] - src[1] * dst[1],
                src[2] + dst[2] - src[2] * dst[2],
                sa + da - sa * da,
            ],
            Self::Multiply => {
                let inv_sa = 1.0 - sa;
                let inv_da = 1.0 - da;
                [
                    src[0] * dst[0] + src[0] * inv_da + dst[0] * inv_sa,
                    src[1] * dst[1] + src[1] * inv_da + dst[1] * inv_sa,
                    src[2] * dst[2] + src[2] * inv_da + dst[2] * inv_sa,
                    sa + da - sa * da,
                ]
            }
        }
    }

    /// Composite premultiplied `src` onto `dst` modulated by scalar `coverage` in `[0.0, 1.0]`.
    /// Non-finite (`NaN`) or `<= 0.0` coverage leaves `dst` unchanged.
    #[inline]
    pub fn compose_pixel_masked(self, src: [f32; 4], dst: [f32; 4], coverage: f32) -> [f32; 4] {
        if !coverage.is_finite() || coverage <= 0.0 {
            return dst;
        }
        let out = self.compose_pixel(src, dst);
        if coverage >= 1.0 {
            return out;
        }
        [
            crate::lerp_f32(dst[0], out[0], coverage),
            crate::lerp_f32(dst[1], out[1], coverage),
            crate::lerp_f32(dst[2], out[2], coverage),
            crate::lerp_f32(dst[3], out[3], coverage),
        ]
    }

    /// Composite `src` onto `dst` in-place over `width x height` with optional per-pixel `coverage`.
    pub fn apply_rgba_f32(
        self,
        width: u32,
        height: u32,
        src: &[[f32; 4]],
        dst: &mut [[f32; 4]],
        coverage: Option<&[f32]>,
    ) -> ImgResult<()> {
        let expected = check_rgba_slice(width, height, src.len(), "compose src")?;
        if dst.len() != expected {
            return Err(ImgError::malformed_bounds(
                "compose dst slice length does not match image dimensions",
                None,
                expected as u64,
                dst.len() as u64,
            ));
        }
        match coverage {
            Some(cov) => {
                if cov.len() != expected {
                    return Err(ImgError::malformed_bounds(
                        "compose coverage slice length does not match image dimensions",
                        None,
                        expected as u64,
                        cov.len() as u64,
                    ));
                }
                for ((d, &s), &m) in dst.iter_mut().zip(src.iter()).zip(cov.iter()) {
                    *d = self.compose_pixel_masked(s, *d, m);
                }
            }
            None => {
                for (d, &s) in dst.iter_mut().zip(src.iter()) {
                    *d = self.compose_pixel(s, *d);
                }
            }
        }
        Ok(())
    }

    /// Composite a strided tile (`tile_w x tile_h`) from `(src, src_stride_px)` onto
    /// `(dst, dst_stride_px)` with optional `(coverage, cov_stride_px)`.
    pub fn apply_tile(
        self,
        tile_w: u32,
        tile_h: u32,
        src: (&[[f32; 4]], usize),
        dst: (&mut [[f32; 4]], usize),
        coverage: Option<(&[f32], usize)>,
    ) -> ImgResult<()> {
        let (src_px, src_stride_px) = src;
        let (dst_px, dst_stride_px) = dst;
        if tile_w == 0 || tile_h == 0 {
            return Err(ImgError::malformed(
                "tile dimensions must be strictly positive",
                None,
            ));
        }
        let w = tile_w as usize;
        let h = tile_h as usize;
        if src_stride_px < w || dst_stride_px < w {
            return Err(ImgError::malformed(
                "tile stride is smaller than tile_w",
                None,
            ));
        }
        let src_needed = checked_tile_needed(w, h, src_stride_px, "compose_tile_src")?;
        let dst_needed = checked_tile_needed(w, h, dst_stride_px, "compose_tile_dst")?;
        if src_px.len() < src_needed || dst_px.len() < dst_needed {
            return Err(ImgError::malformed(
                "tile buffer shorter than required stride * height",
                None,
            ));
        }
        if let Some((cov, cov_stride)) = coverage {
            let cov_needed = checked_tile_needed(w, h, cov_stride, "compose_tile_cov")?;
            if cov_stride < w || cov.len() < cov_needed {
                return Err(ImgError::malformed(
                    "coverage tile buffer shorter than required stride * height",
                    None,
                ));
            }
            for ly in 0..h {
                let s_off = ly * src_stride_px;
                let d_off = ly * dst_stride_px;
                let c_off = ly * cov_stride;
                for lx in 0..w {
                    dst_px[d_off + lx] = self.compose_pixel_masked(
                        src_px[s_off + lx],
                        dst_px[d_off + lx],
                        cov[c_off + lx],
                    );
                }
            }
        } else {
            for ly in 0..h {
                let s_off = ly * src_stride_px;
                let d_off = ly * dst_stride_px;
                for lx in 0..w {
                    dst_px[d_off + lx] = self.compose_pixel(src_px[s_off + lx], dst_px[d_off + lx]);
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn porter_duff_modes_and_coverage_mask() {
        let src = [0.5f32, 0.0, 0.0, 0.5]; // premul red at 50%
        let dst = [0.0f32, 0.5, 0.0, 0.5]; // premul green at 50%

        let over = PorterDuff::Over.compose_pixel(src, dst);
        assert_eq!(over, [0.5, 0.25, 0.0, 0.75]);

        let p_in = PorterDuff::In.compose_pixel(src, dst);
        assert_eq!(p_in, [0.25, 0.0, 0.0, 0.25]);

        let p_out = PorterDuff::Out.compose_pixel(src, dst);
        assert_eq!(p_out, [0.25, 0.0, 0.0, 0.25]);

        let screen = PorterDuff::Screen.compose_pixel(src, dst);
        assert_eq!(screen, [0.5, 0.5, 0.0, 0.75]);

        let mul = PorterDuff::Multiply.compose_pixel(src, dst);
        assert_eq!(mul, [0.25, 0.25, 0.0, 0.75]);

        // Coverage gating: 0.0 -> dst, 1.0 -> full, NaN -> dst, 0.5 -> midpoint.
        assert_eq!(PorterDuff::Over.compose_pixel_masked(src, dst, 0.0), dst);
        assert_eq!(
            PorterDuff::Over.compose_pixel_masked(src, dst, f32::NAN),
            dst
        );
        assert_eq!(PorterDuff::Over.compose_pixel_masked(src, dst, 1.0), over);
        let half = PorterDuff::Over.compose_pixel_masked(src, dst, 0.5);
        assert!((half[0] - 0.25).abs() < 1e-6);
        assert!((half[1] - 0.375).abs() < 1e-6);
    }

    #[test]
    fn apply_rgba_f32_validates_dims_and_coverage() {
        let src = [[1.0, 0.0, 0.0, 1.0]; 4];
        let mut dst = [[0.0, 1.0, 0.0, 1.0]; 4];
        let cov = [0.0, 0.5, 1.0, 2.0];
        PorterDuff::Over
            .apply_rgba_f32(2, 2, &src, &mut dst, Some(&cov))
            .unwrap();
        assert_eq!(dst[0], [0.0, 1.0, 0.0, 1.0]);
        assert_eq!(dst[1], [0.5, 0.5, 0.0, 1.0]);
        assert_eq!(dst[2], [1.0, 0.0, 0.0, 1.0]);
        assert_eq!(dst[3], [1.0, 0.0, 0.0, 1.0]);

        assert!(
            PorterDuff::Over
                .apply_rgba_f32(0, 0, &[], &mut [], None)
                .is_err()
        );
        assert!(
            PorterDuff::Over
                .apply_rgba_f32(2, 2, &src, &mut dst, Some(&[1.0; 3]))
                .is_err()
        );
        // Huge stride must return explicit overflow Err rather than wrapping/panicking.
        assert!(
            PorterDuff::Over
                .apply_tile(2, 2, (&src, usize::MAX), (&mut dst, 2), None)
                .is_err()
        );
        assert!(
            PorterDuff::Over
                .apply_tile(2, 2, (&src, 2), (&mut dst, usize::MAX), None)
                .is_err()
        );
        assert!(
            PorterDuff::Over
                .apply_tile(2, 2, (&src, 2), (&mut dst, 2), Some((&cov, usize::MAX)))
                .is_err()
        );
    }
}
