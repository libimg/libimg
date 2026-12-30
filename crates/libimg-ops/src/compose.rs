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

// Appended at EOF so `wasm32` panic-location line numbers and codegen remain
// byte-identical (`+0 B`).
#[cfg(not(target_arch = "wasm32"))]
mod blend_ext {
    use libimg_core::{AlphaMode, ImgError, ImgResult};
    use serde::{Deserialize, Serialize};

    use crate::grade::{check_scalar_range, clamp01_pos, resolve_grade_workers, sanitize_unit};
    use crate::mask::{
        MaskTileSummary, SparseTileStats, TileMaskCoverage, for_each_indexed_chunk_parallel,
        for_each_sparse_tile_strip_parallel,
    };
    use crate::{OpKind, check_rgba_slice, checked_tile_needed};

    // W3C Compositing and Blending Level 1 / ISO 32000-1 non-separable luma weights.
    const W3C_LUM_R: f32 = 0.3;
    const W3C_LUM_G: f32 = 0.59;
    const W3C_LUM_B: f32 = 0.11;

    /// Pure mathematical RGB blend modes (20 separable + 4 non-separable HSL).
    ///
    /// Follows W3C Compositing and Blending Level 1 and ISO 32000-1 (PDF)
    /// definitions for the 12 core separable modes and 4 non-separable HSL
    /// modes, extended with the 8 standard arithmetic/contrast separable modes
    /// (`LinearDodge`, `LinearBurn`, `VividLight`, `LinearLight`, `PinLight`,
    /// `HardMix`, `Subtract`, `Divide`).
    ///
    /// All per-pixel math is strictly FMA-free (separate IEEE-754 multiply and
    /// add/subtract, correctly rounded division and `sqrt`) so the safe scalar
    /// implementation matches `libimg-simd`'s `blend_mode_rgba_f32` to 0 ULP
    /// across `x86_64` AVX2, `aarch64` NEON, and `wasm32` `simd128`.
    ///
    /// # Input sanitization & boundary rules
    /// - Non-finite (`NaN`, `±Inf`) and non-positive (`<= 0.0`, including
    ///   `-0.0`) channels, alphas, and mask coverages sanitize to `+0.0`;
    ///   finite values `>= 1.0` clamp to `1.0`.
    /// - When effective source alpha `as_eff = as_raw * (opacity * coverage)`
    ///   is `<= 0.0` (including `opacity == 0.0`, `coverage == 0.0`, or
    ///   `src.a == 0.0` in non-opaque modes), `dst` is returned bit-unchanged.
    ///   This guarantees `O(1)` skipping of [`TileMaskCoverage::Empty`] tiles
    ///   and folding of [`TileMaskCoverage::Uniform`] tiles into
    ///   `opacity * u` are bit-identical to per-pixel masking.
    /// - `ColorDodge`: `cb == 0 -> 0`, else `cs == 1 -> 1`, else
    ///   `min(1, cb / (1 - cs))`.
    /// - `ColorBurn`: `cb == 1 -> 1`, else `cs == 0 -> 0`, else
    ///   `1 - min(1, (1 - cb) / cs)`.
    /// - `Divide`: `cb == 0 -> 0`, else `cs == 0 -> 1`, else
    ///   `min(1, cb / cs)`.
    /// - `HardMix`: `1.0` when `cb + cs >= 1.0` (ties at `1.0` map to `1.0`),
    ///   else `0.0`.
    #[repr(u8)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum BlendMode {
        /// `B(Cb, Cs) = Cs`.
        #[default]
        Normal = 0,
        /// `B(Cb, Cs) = Cb * Cs`.
        Multiply = 1,
        /// `B(Cb, Cs) = Cb + Cs - Cb * Cs`.
        Screen = 2,
        /// `B(Cb, Cs) = HardLight(Cs, Cb)`.
        Overlay = 3,
        /// `B(Cb, Cs) = min(Cb, Cs)`.
        Darken = 4,
        /// `B(Cb, Cs) = max(Cb, Cs)`.
        Lighten = 5,
        /// W3C color dodge (`Cb == 0 -> 0`, `Cs == 1 -> 1`, else `min(1, Cb / (1 - Cs))`).
        ColorDodge = 6,
        /// W3C color burn (`Cb == 1 -> 1`, `Cs == 0 -> 0`, else `1 - min(1, (1 - Cb) / Cs)`).
        ColorBurn = 7,
        /// `2 * Cb * Cs` for `Cs <= 0.5`, else `Screen(Cb, 2 * Cs - 1)`.
        HardLight = 8,
        /// W3C piecewise-exact `C1` soft light (cubic `D(Cb)` for `Cb <= 0.25`, `sqrt(Cb)` above).
        SoftLight = 9,
        /// `B(Cb, Cs) = |Cb - Cs|`.
        Difference = 10,
        /// `B(Cb, Cs) = Cb + Cs - 2 * Cb * Cs`.
        Exclusion = 11,
        /// Additive blend (`Add`): `B(Cb, Cs) = min(1, Cb + Cs)`.
        #[serde(alias = "add")]
        LinearDodge = 12,
        /// `B(Cb, Cs) = max(0, Cb + Cs - 1)`.
        LinearBurn = 13,
        /// `ColorBurn(Cb, 2 * Cs)` for `Cs <= 0.5`, else `ColorDodge(Cb, 2 * Cs - 1)`.
        VividLight = 14,
        /// `B(Cb, Cs) = clamp(Cb + (2 * Cs - 1), 0, 1)`.
        LinearLight = 15,
        /// `min(Cb, 2 * Cs)` for `Cs <= 0.5`, else `max(Cb, 2 * Cs - 1)`.
        PinLight = 16,
        /// `1.0` if `Cb + Cs >= 1.0`, else `0.0`.
        HardMix = 17,
        /// `B(Cb, Cs) = max(0, Cb - Cs)`.
        Subtract = 18,
        /// `Cb == 0 -> 0`, `Cs == 0 -> 1`, else `min(1, Cb / Cs)`.
        Divide = 19,
        /// W3C non-separable hue: `SetLum(SetSat(Cs, Sat(Cb)), Lum(Cb))`.
        Hue = 20,
        /// W3C non-separable saturation: `SetLum(SetSat(Cb, Sat(Cs)), Lum(Cb))`.
        Saturation = 21,
        /// W3C non-separable color: `SetLum(Cs, Lum(Cb))`.
        Color = 22,
        /// W3C non-separable luminosity: `SetLum(Cb, Lum(Cs))`.
        Luminosity = 23,
    }

    impl BlendMode {
        /// Alias for additive blending ([`Self::LinearDodge`]).
        pub const ADD: Self = Self::LinearDodge;

        /// All 24 blend modes in canonical discriminant order.
        pub const ALL: [Self; 24] = [
            Self::Normal,
            Self::Multiply,
            Self::Screen,
            Self::Overlay,
            Self::Darken,
            Self::Lighten,
            Self::ColorDodge,
            Self::ColorBurn,
            Self::HardLight,
            Self::SoftLight,
            Self::Difference,
            Self::Exclusion,
            Self::LinearDodge,
            Self::LinearBurn,
            Self::VividLight,
            Self::LinearLight,
            Self::PinLight,
            Self::HardMix,
            Self::Subtract,
            Self::Divide,
            Self::Hue,
            Self::Saturation,
            Self::Color,
            Self::Luminosity,
        ];

        /// Operator category metadata.
        #[inline]
        pub const fn kind(self) -> OpKind {
            OpKind::Compose
        }

        /// Canonical identifier for this blend mode.
        #[inline]
        pub const fn id(self) -> &'static str {
            match self {
                Self::Normal => "blend_normal",
                Self::Multiply => "blend_multiply",
                Self::Screen => "blend_screen",
                Self::Overlay => "blend_overlay",
                Self::Darken => "blend_darken",
                Self::Lighten => "blend_lighten",
                Self::ColorDodge => "blend_color_dodge",
                Self::ColorBurn => "blend_color_burn",
                Self::HardLight => "blend_hard_light",
                Self::SoftLight => "blend_soft_light",
                Self::Difference => "blend_difference",
                Self::Exclusion => "blend_exclusion",
                Self::LinearDodge => "blend_linear_dodge",
                Self::LinearBurn => "blend_linear_burn",
                Self::VividLight => "blend_vivid_light",
                Self::LinearLight => "blend_linear_light",
                Self::PinLight => "blend_pin_light",
                Self::HardMix => "blend_hard_mix",
                Self::Subtract => "blend_subtract",
                Self::Divide => "blend_divide",
                Self::Hue => "blend_hue",
                Self::Saturation => "blend_saturation",
                Self::Color => "blend_color",
                Self::Luminosity => "blend_luminosity",
            }
        }

        /// Spatial halo radius (always `(0, 0)` for pointwise blending).
        #[inline]
        pub const fn halo_radius(self) -> (u32, u32) {
            (0, 0)
        }

        /// Returns `true` for the 20 per-channel separable modes and `false`
        /// for the 4 non-separable HSL modes.
        #[inline]
        pub const fn is_separable(self) -> bool {
            !matches!(
                self,
                Self::Hue | Self::Saturation | Self::Color | Self::Luminosity
            )
        }

        /// Evaluate the pure unpremultiplied blend function `B(backdrop, source)`.
        ///
        /// Both inputs are sanitized into `[+0.0, 1.0]` (`NaN`/`±Inf`/`<= 0.0`
        /// map to `+0.0`, finite `>= 1.0` clamp to `1.0`). Output channels are
        /// guaranteed finite in `[+0.0, 1.0]`.
        #[inline]
        pub fn blend_rgb(self, backdrop: [f32; 3], source: [f32; 3]) -> [f32; 3] {
            let cb = [
                sanitize_unit(backdrop[0]),
                sanitize_unit(backdrop[1]),
                sanitize_unit(backdrop[2]),
            ];
            let cs = [
                sanitize_unit(source[0]),
                sanitize_unit(source[1]),
                sanitize_unit(source[2]),
            ];
            blend_rgb_unit(self, cb, cs)
        }

        /// Composite `src` over `dst` using W3C source-over blending with
        /// `alpha_mode`, `opacity`, and scalar mask `coverage`.
        ///
        /// `opacity` and `coverage` are sanitized into `[+0.0, 1.0]`. When
        /// `opacity * coverage <= 0.0` (or `as_raw * (opacity * coverage) <= 0.0`
        /// for `Straight` / `Premultiplied`), `dst` is returned bit-unchanged.
        #[inline]
        pub fn blend_pixel(
            self,
            src: [f32; 4],
            dst: [f32; 4],
            alpha_mode: AlphaMode,
            opacity: f32,
            coverage: f32,
        ) -> [f32; 4] {
            let eff = sanitize_unit(opacity) * sanitize_unit(coverage);
            blend_pixel_eff(self, src, dst, alpha_mode, eff)
        }
    }

    /// Parameters controlling [`blend_rgba_f32`] and its tiled/parallel variants.
    #[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
    #[serde(default)]
    pub struct BlendOptions {
        /// Mathematical blend operator.
        pub mode: BlendMode,
        /// Global source opacity in `[0.0, 1.0]` (default `1.0`).
        pub opacity: f32,
        /// Alpha interpretation for both `src` and `dst` (default
        /// [`AlphaMode::Straight`]).
        ///
        /// - [`AlphaMode::Straight`]: W3C source-over on unpremultiplied RGBA,
        ///   dividing premultiplied output RGB by `ao` when `ao > 0.0`.
        /// - [`AlphaMode::Premultiplied`]: unpremultiplies `src`/`dst` into
        ///   `[0, 1]` (clamping super-luminescent `c > a` to `1.0`), applies
        ///   the identical W3C source-over equation, and returns premultiplied
        ///   RGBA with `rgb[c] <= ao`.
        /// - [`AlphaMode::Opaque`]: ignores input alpha channels (treats both
        ///   as `1.0`) and writes `alpha = 1.0` whenever `eff > 0.0`.
        pub alpha_mode: AlphaMode,
    }

    impl Default for BlendOptions {
        #[inline]
        fn default() -> Self {
            Self {
                mode: BlendMode::Normal,
                opacity: 1.0,
                alpha_mode: AlphaMode::Straight,
            }
        }
    }

    impl BlendOptions {
        /// Create default options (`opacity = 1.0`, [`AlphaMode::Straight`]) for `mode`.
        #[inline]
        pub const fn new(mode: BlendMode) -> Self {
            Self {
                mode,
                opacity: 1.0,
                alpha_mode: AlphaMode::Straight,
            }
        }

        /// Return a copy with `opacity` replaced.
        #[inline]
        pub const fn with_opacity(mut self, opacity: f32) -> Self {
            self.opacity = opacity;
            self
        }

        /// Return a copy with `alpha_mode` replaced.
        #[inline]
        pub const fn with_alpha_mode(mut self, alpha_mode: AlphaMode) -> Self {
            self.alpha_mode = alpha_mode;
            self
        }

        /// Validate `self` and fold a uniform scalar mask `coverage` in
        /// `[0.0, 1.0]` into `opacity` (`opacity * coverage`), matching
        /// per-pixel masking with a constant buffer to 0 ULP.
        #[inline]
        pub fn with_coverage(mut self, coverage: f32) -> ImgResult<Self> {
            self.validate()?;
            check_scalar_range(coverage, 0.0, 1.0, "blend coverage")?;
            self.opacity = sanitize_unit(self.opacity) * sanitize_unit(coverage);
            Ok(self)
        }

        /// Validate that `opacity` is finite in `[0.0, 1.0]`.
        #[inline]
        pub fn validate(&self) -> ImgResult<()> {
            check_scalar_range(self.opacity, 0.0, 1.0, "blend opacity")
        }
    }

    #[inline(always)]
    fn abs_f32(v: f32) -> f32 {
        f32::from_bits(v.to_bits() & 0x7fff_ffff)
    }

    #[inline(always)]
    fn min2(a: f32, b: f32) -> f32 {
        if a < b { a } else { b }
    }

    #[inline(always)]
    fn max2(a: f32, b: f32) -> f32 {
        if a > b { a } else { b }
    }

    #[inline(always)]
    fn screen(cb: f32, cs: f32) -> f32 {
        clamp01_pos((cb + cs) - cb * cs)
    }

    #[inline(always)]
    fn color_dodge(cb: f32, cs: f32) -> f32 {
        if cb == 0.0 {
            0.0
        } else if cs == 1.0 {
            1.0
        } else {
            clamp01_pos(cb / (1.0 - cs))
        }
    }

    #[inline(always)]
    fn color_burn(cb: f32, cs: f32) -> f32 {
        if cb == 1.0 {
            1.0
        } else if cs == 0.0 {
            0.0
        } else {
            clamp01_pos(1.0 - clamp01_pos((1.0 - cb) / cs))
        }
    }

    #[inline(always)]
    fn hard_light(cb: f32, cs: f32) -> f32 {
        if cs <= 0.5 {
            cb * (2.0 * cs)
        } else {
            screen(cb, 2.0 * cs - 1.0)
        }
    }

    #[inline(always)]
    fn soft_light(cb: f32, cs: f32) -> f32 {
        if cs <= 0.5 {
            clamp01_pos(cb - ((1.0 - 2.0 * cs) * cb) * (1.0 - cb))
        } else {
            let d = if cb <= 0.25 {
                ((16.0 * cb - 12.0) * cb + 4.0) * cb
            } else {
                cb.sqrt()
            };
            clamp01_pos(cb + (2.0 * cs - 1.0) * (d - cb))
        }
    }

    #[inline(always)]
    fn vivid_light(cb: f32, cs: f32) -> f32 {
        if cs <= 0.5 {
            color_burn(cb, 2.0 * cs)
        } else {
            color_dodge(cb, 2.0 * cs - 1.0)
        }
    }

    #[inline(always)]
    fn pin_light(cb: f32, cs: f32) -> f32 {
        if cs <= 0.5 {
            min2(cb, 2.0 * cs)
        } else {
            max2(cb, 2.0 * cs - 1.0)
        }
    }

    #[inline(always)]
    fn divide(cb: f32, cs: f32) -> f32 {
        if cb == 0.0 {
            0.0
        } else if cs == 0.0 {
            1.0
        } else {
            clamp01_pos(cb / cs)
        }
    }

    #[inline(always)]
    fn w3c_lum(c: [f32; 3]) -> f32 {
        (W3C_LUM_R * c[0] + W3C_LUM_G * c[1]) + W3C_LUM_B * c[2]
    }

    #[inline(always)]
    fn w3c_sat(c: [f32; 3]) -> f32 {
        let mn = min2(min2(c[0], c[1]), c[2]);
        let mx = max2(max2(c[0], c[1]), c[2]);
        mx - mn
    }

    #[inline(always)]
    fn w3c_clip_color(mut c: [f32; 3]) -> [f32; 3] {
        let l = w3c_lum(c);
        let n = min2(min2(c[0], c[1]), c[2]);
        let x = max2(max2(c[0], c[1]), c[2]);
        if n < 0.0 {
            let denom = l - n;
            if denom > 0.0 {
                c[0] = l + ((c[0] - l) * l) / denom;
                c[1] = l + ((c[1] - l) * l) / denom;
                c[2] = l + ((c[2] - l) * l) / denom;
            } else {
                c = [0.0, 0.0, 0.0];
            }
        }
        if x > 1.0 {
            let denom = x - l;
            if denom > 0.0 {
                let one_m_l = 1.0 - l;
                c[0] = l + ((c[0] - l) * one_m_l) / denom;
                c[1] = l + ((c[1] - l) * one_m_l) / denom;
                c[2] = l + ((c[2] - l) * one_m_l) / denom;
            } else {
                c = [1.0, 1.0, 1.0];
            }
        }
        [clamp01_pos(c[0]), clamp01_pos(c[1]), clamp01_pos(c[2])]
    }

    #[inline(always)]
    fn w3c_set_lum(c: [f32; 3], l: f32) -> [f32; 3] {
        let d = l - w3c_lum(c);
        w3c_clip_color([c[0] + d, c[1] + d, c[2] + d])
    }

    #[inline(always)]
    fn w3c_set_sat_ch(v: f32, mn: f32, mx: f32, span: f32, s: f32) -> f32 {
        if v == mn {
            0.0
        } else if v == mx {
            s
        } else {
            ((v - mn) * s) / span
        }
    }

    #[inline(always)]
    fn w3c_set_sat(c: [f32; 3], s: f32) -> [f32; 3] {
        let mn = min2(min2(c[0], c[1]), c[2]);
        let mx = max2(max2(c[0], c[1]), c[2]);
        if mx > mn {
            let span = mx - mn;
            [
                w3c_set_sat_ch(c[0], mn, mx, span, s),
                w3c_set_sat_ch(c[1], mn, mx, span, s),
                w3c_set_sat_ch(c[2], mn, mx, span, s),
            ]
        } else {
            [0.0, 0.0, 0.0]
        }
    }

    #[inline(always)]
    fn map3(cb: [f32; 3], cs: [f32; 3], f: impl Fn(f32, f32) -> f32) -> [f32; 3] {
        [f(cb[0], cs[0]), f(cb[1], cs[1]), f(cb[2], cs[2])]
    }

    #[inline(always)]
    fn blend_rgb_unit(mode: BlendMode, cb: [f32; 3], cs: [f32; 3]) -> [f32; 3] {
        match mode {
            BlendMode::Normal => cs,
            BlendMode::Multiply => map3(cb, cs, |b, s| b * s),
            BlendMode::Screen => map3(cb, cs, screen),
            BlendMode::Overlay => map3(cb, cs, |b, s| hard_light(s, b)),
            BlendMode::Darken => map3(cb, cs, min2),
            BlendMode::Lighten => map3(cb, cs, max2),
            BlendMode::ColorDodge => map3(cb, cs, color_dodge),
            BlendMode::ColorBurn => map3(cb, cs, color_burn),
            BlendMode::HardLight => map3(cb, cs, hard_light),
            BlendMode::SoftLight => map3(cb, cs, soft_light),
            BlendMode::Difference => map3(cb, cs, |b, s| abs_f32(b - s)),
            BlendMode::Exclusion => map3(cb, cs, |b, s| clamp01_pos((b + s) - (2.0 * b) * s)),
            BlendMode::LinearDodge => map3(cb, cs, |b, s| clamp01_pos(b + s)),
            BlendMode::LinearBurn => map3(cb, cs, |b, s| clamp01_pos((b + s) - 1.0)),
            BlendMode::VividLight => map3(cb, cs, vivid_light),
            BlendMode::LinearLight => map3(cb, cs, |b, s| clamp01_pos(b + (2.0 * s - 1.0))),
            BlendMode::PinLight => map3(cb, cs, pin_light),
            BlendMode::HardMix => map3(cb, cs, |b, s| if b + s >= 1.0 { 1.0 } else { 0.0 }),
            BlendMode::Subtract => map3(cb, cs, |b, s| clamp01_pos(b - s)),
            BlendMode::Divide => map3(cb, cs, divide),
            BlendMode::Hue => w3c_set_lum(w3c_set_sat(cs, w3c_sat(cb)), w3c_lum(cb)),
            BlendMode::Saturation => w3c_set_lum(w3c_set_sat(cb, w3c_sat(cs)), w3c_lum(cb)),
            BlendMode::Color => w3c_set_lum(cs, w3c_lum(cb)),
            BlendMode::Luminosity => w3c_set_lum(cb, w3c_lum(cs)),
        }
    }

    #[inline(always)]
    fn blend_pixel_eff(
        mode: BlendMode,
        src: [f32; 4],
        dst: [f32; 4],
        alpha_mode: AlphaMode,
        eff: f32,
    ) -> [f32; 4] {
        if eff <= 0.0 {
            return dst;
        }
        if alpha_mode == AlphaMode::Opaque {
            let cb = [
                sanitize_unit(dst[0]),
                sanitize_unit(dst[1]),
                sanitize_unit(dst[2]),
            ];
            let cs = [
                sanitize_unit(src[0]),
                sanitize_unit(src[1]),
                sanitize_unit(src[2]),
            ];
            let bm = blend_rgb_unit(mode, cb, cs);
            let inv = 1.0 - eff;
            return [
                clamp01_pos(inv * cb[0] + eff * bm[0]),
                clamp01_pos(inv * cb[1] + eff * bm[1]),
                clamp01_pos(inv * cb[2] + eff * bm[2]),
                1.0,
            ];
        }

        let as_raw = sanitize_unit(src[3]);
        let as_eff = as_raw * eff;
        if as_eff <= 0.0 {
            return dst;
        }
        let ab = sanitize_unit(dst[3]);
        let (cb, cs) = if alpha_mode == AlphaMode::Premultiplied {
            let cb = if ab > 0.0 {
                [
                    clamp01_pos(sanitize_unit(dst[0]) / ab),
                    clamp01_pos(sanitize_unit(dst[1]) / ab),
                    clamp01_pos(sanitize_unit(dst[2]) / ab),
                ]
            } else {
                [0.0, 0.0, 0.0]
            };
            // `as_eff = as_raw * eff > 0.0` implies `as_raw > 0.0`.
            let cs = [
                clamp01_pos(sanitize_unit(src[0]) / as_raw),
                clamp01_pos(sanitize_unit(src[1]) / as_raw),
                clamp01_pos(sanitize_unit(src[2]) / as_raw),
            ];
            (cb, cs)
        } else {
            (
                [
                    sanitize_unit(dst[0]),
                    sanitize_unit(dst[1]),
                    sanitize_unit(dst[2]),
                ],
                [
                    sanitize_unit(src[0]),
                    sanitize_unit(src[1]),
                    sanitize_unit(src[2]),
                ],
            )
        };

        let bm = blend_rgb_unit(mode, cb, cs);
        let inv_ab = 1.0 - ab;
        let inv_as = 1.0 - as_eff;
        let w_b = inv_as * ab;
        let w_s = as_eff * inv_ab;
        let w_m = as_eff * ab;
        let ao = clamp01_pos(as_eff + w_b);
        let p0 = (w_b * cb[0] + w_s * cs[0]) + w_m * bm[0];
        let p1 = (w_b * cb[1] + w_s * cs[1]) + w_m * bm[1];
        let p2 = (w_b * cb[2] + w_s * cs[2]) + w_m * bm[2];

        if alpha_mode == AlphaMode::Premultiplied {
            [
                min2(clamp01_pos(p0), ao),
                min2(clamp01_pos(p1), ao),
                min2(clamp01_pos(p2), ao),
                ao,
            ]
        } else if ao > 0.0 {
            [
                clamp01_pos(p0 / ao),
                clamp01_pos(p1 / ao),
                clamp01_pos(p2 / ao),
                ao,
            ]
        } else {
            [0.0, 0.0, 0.0, 0.0]
        }
    }

    fn blend_span_unchecked(
        src: &[[f32; 4]],
        dst: &mut [[f32; 4]],
        options: BlendOptions,
        mask: Option<&[f32]>,
    ) {
        let op = sanitize_unit(options.opacity);
        if op <= 0.0 || dst.is_empty() {
            return;
        }
        let mode = options.mode;
        let alpha_mode = options.alpha_mode;
        match mask {
            Some(cov) => {
                for ((d, &s), &m) in dst.iter_mut().zip(src.iter()).zip(cov.iter()) {
                    let eff = op * sanitize_unit(m);
                    if eff > 0.0 {
                        *d = blend_pixel_eff(mode, s, *d, alpha_mode, eff);
                    }
                }
            }
            None => {
                for (d, &s) in dst.iter_mut().zip(src.iter()) {
                    *d = blend_pixel_eff(mode, s, *d, alpha_mode, op);
                }
            }
        }
    }

    fn validate_blend_slices(
        expected: usize,
        src_len: usize,
        dst_len: usize,
        mask: Option<&[f32]>,
    ) -> ImgResult<()> {
        if src_len != expected {
            return Err(ImgError::malformed_bounds(
                "blend src slice length does not match expected pixel count",
                None,
                expected as u64,
                src_len as u64,
            ));
        }
        if dst_len != expected {
            return Err(ImgError::malformed_bounds(
                "blend dst slice length does not match expected pixel count",
                None,
                expected as u64,
                dst_len as u64,
            ));
        }
        if let Some(cov) = mask
            && cov.len() != expected
        {
            return Err(ImgError::malformed_bounds(
                "blend mask slice length does not match expected pixel count",
                None,
                expected as u64,
                cov.len() as u64,
            ));
        }
        Ok(())
    }

    /// Composite a flat `src` span onto `dst` in place with `options` and
    /// optional per-pixel `mask` coverage in `[0.0, 1.0]`.
    pub fn blend_span_rgba_f32(
        src: &[[f32; 4]],
        dst: &mut [[f32; 4]],
        options: BlendOptions,
        mask: Option<&[f32]>,
    ) -> ImgResult<()> {
        options.validate()?;
        validate_blend_slices(dst.len(), src.len(), dst.len(), mask)?;
        blend_span_unchecked(src, dst, options, mask);
        Ok(())
    }

    /// Composite `src` onto `dst` in place over `width × height` with `options`
    /// and optional per-pixel `mask` coverage in `[0.0, 1.0]`.
    ///
    /// For a uniform scalar mask coverage, fold it into `options` via
    /// [`BlendOptions::with_coverage`] and pass `mask = None`.
    pub fn blend_rgba_f32(
        width: u32,
        height: u32,
        src: &[[f32; 4]],
        dst: &mut [[f32; 4]],
        options: BlendOptions,
        mask: Option<&[f32]>,
    ) -> ImgResult<()> {
        options.validate()?;
        let expected = check_rgba_slice(width, height, src.len(), "blend src")?;
        validate_blend_slices(expected, src.len(), dst.len(), mask)?;
        blend_span_unchecked(src, dst, options, mask);
        Ok(())
    }

    /// Composite a strided `tile_w × tile_h` tile from `(src, src_stride_px)`
    /// onto `(dst, dst_stride_px)` with optional `(mask, mask_stride_px)`.
    pub fn blend_tile_rgba_f32(
        tile_w: u32,
        tile_h: u32,
        src: (&[[f32; 4]], usize),
        dst: (&mut [[f32; 4]], usize),
        options: BlendOptions,
        mask: Option<(&[f32], usize)>,
    ) -> ImgResult<()> {
        options.validate()?;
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
        let src_needed = checked_tile_needed(w, h, src_stride_px, "blend_tile_src")?;
        let dst_needed = checked_tile_needed(w, h, dst_stride_px, "blend_tile_dst")?;
        if src_px.len() < src_needed || dst_px.len() < dst_needed {
            return Err(ImgError::malformed(
                "tile buffer shorter than required stride * height",
                None,
            ));
        }
        if let Some((cov, cov_stride)) = mask {
            if cov_stride < w {
                return Err(ImgError::malformed(
                    "mask tile stride is smaller than tile_w",
                    None,
                ));
            }
            let cov_needed = checked_tile_needed(w, h, cov_stride, "blend_tile_mask")?;
            if cov.len() < cov_needed {
                return Err(ImgError::malformed(
                    "mask tile buffer shorter than required stride * height",
                    None,
                ));
            }
            if sanitize_unit(options.opacity) <= 0.0 {
                return Ok(());
            }
            for ly in 0..h {
                let s_off = ly * src_stride_px;
                let d_off = ly * dst_stride_px;
                let c_off = ly * cov_stride;
                blend_span_unchecked(
                    &src_px[s_off..s_off + w],
                    &mut dst_px[d_off..d_off + w],
                    options,
                    Some(&cov[c_off..c_off + w]),
                );
            }
        } else {
            if sanitize_unit(options.opacity) <= 0.0 {
                return Ok(());
            }
            for ly in 0..h {
                let s_off = ly * src_stride_px;
                let d_off = ly * dst_stride_px;
                blend_span_unchecked(
                    &src_px[s_off..s_off + w],
                    &mut dst_px[d_off..d_off + w],
                    options,
                    None,
                );
            }
        }
        Ok(())
    }

    /// Composite `src` onto `dst` in place using capped `std::thread::scope`
    /// parallelism (`<= crate::MAX_GRADE_WORKERS`), returning the number of
    /// participating workers. Output is bit-exact with [`blend_span_rgba_f32`].
    pub fn blend_rgba_f32_parallel(
        src: &[[f32; 4]],
        dst: &mut [[f32; 4]],
        options: BlendOptions,
        mask: Option<&[f32]>,
        max_workers: Option<usize>,
    ) -> ImgResult<usize> {
        options.validate()?;
        validate_blend_slices(dst.len(), src.len(), dst.len(), mask)?;
        if sanitize_unit(options.opacity) <= 0.0 {
            let _ = resolve_grade_workers(max_workers)?;
            return Ok(1);
        }
        for_each_indexed_chunk_parallel(dst, max_workers, |off, d_chunk| {
            let end = off + d_chunk.len();
            blend_span_unchecked(&src[off..end], d_chunk, options, mask.map(|m| &m[off..end]));
        })
    }

    /// Composite `src` onto `dst` in place over the `256×256` tiles of
    /// `summary`, skipping [`TileMaskCoverage::Empty`] tiles in `O(1)` and
    /// folding [`TileMaskCoverage::Uniform`] tiles into `opacity * u` without
    /// reading `mask`.
    ///
    /// `mask` may be `None` when `summary.partial_tiles() == 0`; otherwise a
    /// `summary.width() * summary.height()` mask slice is required. Output is
    /// bit-exact with [`blend_rgba_f32`] whenever `summary` accurately
    /// classifies `mask`.
    pub fn blend_rgba_f32_sparse_parallel(
        src: &[[f32; 4]],
        dst: &mut [[f32; 4]],
        options: BlendOptions,
        mask: Option<&[f32]>,
        summary: &MaskTileSummary,
        max_workers: Option<usize>,
    ) -> ImgResult<SparseTileStats> {
        options.validate()?;
        let _ = resolve_grade_workers(max_workers)?;
        let expected = check_rgba_slice(summary.width(), summary.height(), src.len(), "blend src")?;
        validate_blend_slices(expected, src.len(), dst.len(), mask)?;
        if summary.partial_tiles() > 0 && mask.is_none() {
            return Err(ImgError::malformed(
                "blend mask slice is required when MaskTileSummary contains Partial tiles",
                None,
            ));
        }
        let op = sanitize_unit(options.opacity);
        if op <= 0.0 {
            return Ok(SparseTileStats {
                total_tiles: summary.tile_count(),
                empty_tiles: summary.tile_count(),
                uniform_tiles: 0,
                partial_tiles: 0,
                workers_used: 1,
            });
        }
        let width = summary.width() as usize;
        for_each_sparse_tile_strip_parallel(summary, dst, max_workers, |x0, y0, cov, row_dst| {
            let off = (y0 as usize) * width + (x0 as usize);
            let end = off + row_dst.len();
            match cov {
                TileMaskCoverage::Empty => {}
                TileMaskCoverage::Uniform(u) => {
                    let eff = op * u;
                    if eff > 0.0 {
                        blend_span_unchecked(
                            &src[off..end],
                            row_dst,
                            options.with_opacity(eff),
                            None,
                        );
                    }
                }
                TileMaskCoverage::Partial => {
                    if let Some(m) = mask {
                        blend_span_unchecked(&src[off..end], row_dst, options, Some(&m[off..end]));
                    }
                }
            }
        })
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub use blend_ext::{
    BlendMode, BlendOptions, blend_rgba_f32, blend_rgba_f32_parallel,
    blend_rgba_f32_sparse_parallel, blend_span_rgba_f32, blend_tile_rgba_f32,
};
