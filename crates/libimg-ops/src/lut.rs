//! Clean-room, `ResourceBudget`-bounded Adobe Cube LUT v1.0 (`.cube`) 1D and 3D
//! parser, serializer, and tetrahedral/trilinear evaluator.
//!
//! Follows the public Adobe Cube LUT Specification v1.0 (2013):
//! - Keywords: `TITLE`, `LUT_1D_SIZE`, `LUT_3D_SIZE`, `DOMAIN_MIN`, `DOMAIN_MAX`.
//! - 1D tables hold `N` RGB rows evaluated independently per channel.
//! - 3D tables hold `N^3` RGB rows ordered with red varying fastest, green
//!   middle, and blue slowest (`idx = r + N * (g + N * b)`).
//! - Rejects `NaN`/`Inf`, duplicate/conflicting/out-of-order keywords, invalid
//!   domains, oversized dimensions, and truncated/trailing rows before or during
//!   parsing without panicking.

use core::fmt::Write as _;

use libimg_core::{BudgetKind, ImgError, ImgResult, ResourceBudget};
use serde::{Deserialize, Serialize};

use crate::color::{linear_to_srgb_channel, srgb_to_linear_channel};
use crate::icc::{ClutInterpolation, tetra_weights_3d};

/// Maximum accepted `.cube` source payload in bytes (`64 MiB`).
pub const MAX_CUBE_LUT_BYTES: u64 = 64 * 1024 * 1024;
/// Minimum grid size along an axis for both 1D and 3D `.cube` LUTs.
pub const MIN_CUBE_LUT_SIZE: usize = 2;
/// Maximum grid size for a 1D `.cube` LUT (Adobe Cube LUT v1.0 cap: `65,536`).
pub const MAX_CUBE_1D_SIZE: usize = 65_536;
/// Maximum grid size per axis for a 3D `.cube` LUT (`128^3 * 12 = 24 MiB`).
pub const MAX_CUBE_3D_SIZE: usize = 128;
/// Maximum accepted `TITLE` string length in UTF-8 bytes.
pub const MAX_CUBE_TITLE_BYTES: usize = 256;
/// Maximum accepted single line length in bytes while parsing `.cube` text.
pub const MAX_CUBE_LINE_BYTES: usize = 4_096;

/// Adobe Cube v1.0-compatible header comment prefix storing [`LutColorSpace`].
const COLOR_SPACE_COMMENT_PREFIX: &str = "libimg:color_space=";

/// Dimensionality of a [`CubeLut`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CubeLutKind {
    /// Per-channel 1D LUT with `size` RGB entries.
    OneD,
    /// 3D RGB LUT with `size^3` entries (red fastest, green middle, blue slowest).
    ThreeD,
}

/// Working color encoding expected by a [`CubeLut`] when applied to a linear
/// sRGB `RGBA_F32` buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LutColorSpace {
    /// Evaluate the LUT directly on the input samples (linear sRGB / raw domain).
    #[default]
    LinearSrgb,
    /// Encode linear sRGB via IEC 61966-2-1 OETF before lookup and decode back
    /// to linear sRGB via EOTF after lookup.
    Srgb,
}

impl LutColorSpace {
    /// Canonical lowercase identifier matching serde and `.cube` comment tags.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LinearSrgb => "linear_srgb",
            Self::Srgb => "srgb",
        }
    }

    #[inline]
    fn from_tag(tag: &str) -> Option<Self> {
        match tag {
            "linear_srgb" => Some(Self::LinearSrgb),
            "srgb" => Some(Self::Srgb),
            _ => None,
        }
    }
}

/// Options controlling [`CubeLut::to_cube_string_with_options`] and
/// [`CubeLut::to_cube_bytes_with_options`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CubeWriteOptions<'a> {
    /// Optional override for the `# libimg:color_space=<tag>` header comment.
    /// When `None`, falls back to [`CubeLut::color_space`].
    pub color_space: Option<LutColorSpace>,
    /// Optional header comment lines emitted before `TITLE` (without a leading
    /// `#`). Lines must not contain `\r` or `\n`, and each emitted `# <line>`
    /// must fit within [`MAX_CUBE_LINE_BYTES`].
    ///
    /// When an effective color space is set (via [`Self::color_space`] or
    /// [`CubeLut::color_space`]), any line whose horizontally trimmed text
    /// starts with `libimg:color_space=` is rejected to avoid duplicate
    /// directives. Callers re-emitting [`parse_cube_comments`] output should
    /// filter that directive out (or clear the LUT's color space with
    /// [`CubeLut::with_color_space`]`(None)` and leave `color_space: None`).
    pub comments: &'a [&'a str],
}

/// Options controlling [`CubeLut::apply_rgba_f32_with_options`] and
/// [`apply_cube_lut_rgba_f32`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LutApplyOptions {
    /// 3D interpolation mode (default [`ClutInterpolation::Tetrahedral`];
    /// 1D LUTs always use linear interpolation).
    #[serde(with = "crate::look::serde_clut_interp")]
    pub interpolation: ClutInterpolation,
    /// Color encoding expected by the LUT (default [`LutColorSpace::LinearSrgb`]).
    pub color_space: LutColorSpace,
    /// Blend strength in `[0.0, 1.0]` (`0.0` = bypass, `1.0` = full LUT).
    pub strength: f32,
}

impl Default for LutApplyOptions {
    fn default() -> Self {
        Self {
            interpolation: ClutInterpolation::Tetrahedral,
            color_space: LutColorSpace::LinearSrgb,
            strength: 1.0,
        }
    }
}

impl LutApplyOptions {
    /// Validate that `strength` is finite and lies in `0.0..=1.0`.
    pub fn validate(&self) -> ImgResult<()> {
        if !self.strength.is_finite() || !(0.0..=1.0).contains(&self.strength) {
            return Err(ImgError::malformed(
                "LutApplyOptions.strength must be finite in 0..=1",
                None,
            ));
        }
        Ok(())
    }
}

/// Validated, immutable 1D or 3D `.cube` lookup table.
#[derive(Debug, Clone, PartialEq)]
pub struct CubeLut {
    kind: CubeLutKind,
    size: usize,
    title: Option<String>,
    color_space: Option<LutColorSpace>,
    domain_min: [f32; 3],
    domain_max: [f32; 3],
    inv_span: [f64; 3],
    unit_domain: bool,
    entries: Vec<[f32; 3]>,
}

impl CubeLut {
    /// Parse a `.cube` 1D or 3D LUT from UTF-8 bytes under `budget`.
    pub fn parse(bytes: &[u8], budget: &ResourceBudget) -> ImgResult<Self> {
        parse_cube_lut(bytes, budget)
    }

    /// Parse a uniform-shaper `.3dl` 3D LUT from UTF-8 bytes under `budget`.
    pub fn parse_3dl(bytes: &[u8], budget: &ResourceBudget) -> ImgResult<Self> {
        parse_3dl_lut(bytes, budget)
    }

    /// Parse a uniform-shaper `.3dl` 3D LUT from UTF-8 bytes with explicit
    /// bit-depth options under `budget`.
    pub fn parse_3dl_with_options(
        bytes: &[u8],
        opts: Lut3dlOptions,
        budget: &ResourceBudget,
    ) -> ImgResult<Self> {
        parse_3dl_lut_with_options(bytes, opts, budget)
    }

    /// Construct a validated 1D [`CubeLut`] from `size` RGB entries and domain bounds.
    pub fn from_1d(
        size: usize,
        domain_min: [f32; 3],
        domain_max: [f32; 3],
        entries: Vec<[f32; 3]>,
        budget: &ResourceBudget,
    ) -> ImgResult<Self> {
        Self::from_parts(
            CubeLutKind::OneD,
            size,
            None,
            domain_min,
            domain_max,
            entries,
            budget,
        )
    }

    /// Construct a validated 3D [`CubeLut`] from `size^3` RGB entries (red
    /// fastest, green middle, blue slowest) and domain bounds.
    pub fn from_3d(
        size: usize,
        domain_min: [f32; 3],
        domain_max: [f32; 3],
        entries: Vec<[f32; 3]>,
        budget: &ResourceBudget,
    ) -> ImgResult<Self> {
        Self::from_parts(
            CubeLutKind::ThreeD,
            size,
            None,
            domain_min,
            domain_max,
            entries,
            budget,
        )
    }

    fn from_parts(
        kind: CubeLutKind,
        size: usize,
        title: Option<String>,
        domain_min: [f32; 3],
        domain_max: [f32; 3],
        entries: Vec<[f32; 3]>,
        budget: &ResourceBudget,
    ) -> ImgResult<Self> {
        budget.validate()?;
        let expected = validate_lut_size(kind, size, None)?;
        let table_bytes = checked_table_bytes(expected)?;
        let title_bytes = title.as_ref().map_or(0u64, |t| t.len() as u64);
        budget.check_alloc_bytes(table_bytes.saturating_add(title_bytes))?;
        if entries.len() != expected {
            return Err(ImgError::malformed_bounds(
                "CubeLut entry count mismatch",
                None,
                expected as u64,
                entries.len() as u64,
            ));
        }
        let (inv_span, unit_domain) = validate_domain(domain_min, domain_max)?;
        for (i, row) in entries.iter().enumerate() {
            if !row[0].is_finite() || !row[1].is_finite() || !row[2].is_finite() {
                return Err(ImgError::malformed(
                    format!("CubeLut entry {i} contains non-finite sample"),
                    None,
                ));
            }
        }
        Ok(Self {
            kind,
            size,
            title,
            color_space: None,
            domain_min,
            domain_max,
            inv_span,
            unit_domain,
            entries,
        })
    }

    /// Build an identity 1D [`CubeLut`] over `[0, 1]` under `budget`.
    pub fn identity_1d(size: usize, budget: &ResourceBudget) -> ImgResult<Self> {
        budget.validate()?;
        let count = validate_lut_size(CubeLutKind::OneD, size, None)?;
        let mut entries = alloc_entries(count, 0, budget)?;
        let inv = 1.0 / ((size - 1) as f64);
        for i in 0..size {
            let v = ((i as f64) * inv) as f32;
            entries.push([v, v, v]);
        }
        Ok(Self {
            kind: CubeLutKind::OneD,
            size,
            title: None,
            color_space: None,
            domain_min: [0.0; 3],
            domain_max: [1.0; 3],
            inv_span: [1.0; 3],
            unit_domain: true,
            entries,
        })
    }

    /// Build an identity 3D [`CubeLut`] over `[0, 1]^3` under `budget`.
    pub fn identity_3d(size: usize, budget: &ResourceBudget) -> ImgResult<Self> {
        budget.validate()?;
        let count = validate_lut_size(CubeLutKind::ThreeD, size, None)?;
        let mut entries = alloc_entries(count, 0, budget)?;
        let inv = 1.0 / ((size - 1) as f64);
        for b in 0..size {
            let bf = ((b as f64) * inv) as f32;
            for g in 0..size {
                let gf = ((g as f64) * inv) as f32;
                for r in 0..size {
                    let rf = ((r as f64) * inv) as f32;
                    entries.push([rf, gf, bf]);
                }
            }
        }
        Ok(Self {
            kind: CubeLutKind::ThreeD,
            size,
            title: None,
            color_space: None,
            domain_min: [0.0; 3],
            domain_max: [1.0; 3],
            inv_span: [1.0; 3],
            unit_domain: true,
            entries,
        })
    }

    /// Return whether this is a 1D or 3D LUT.
    #[inline]
    pub const fn kind(&self) -> CubeLutKind {
        self.kind
    }

    /// Return the grid size per axis (`N`).
    #[inline]
    pub const fn size(&self) -> usize {
        self.size
    }

    /// Return the optional `TITLE` metadata string.
    #[inline]
    pub fn title(&self) -> Option<&str> {
        self.title.as_deref()
    }

    /// Attach or clear the optional `TITLE` metadata string.
    ///
    /// Rejects strings longer than [`MAX_CUBE_TITLE_BYTES`] or containing `"`,
    /// `\r`, or `\n` so the title always roundtrips through [`parse_cube_lut`].
    pub fn with_title(mut self, title: Option<&str>) -> ImgResult<Self> {
        match title {
            Some(t) => {
                validate_title_str(t, None)?;
                let mut owned = String::new();
                owned.try_reserve_exact(t.len()).map_err(|_| {
                    ImgError::budget_exceeded(
                        BudgetKind::LiveBytes,
                        MAX_CUBE_TITLE_BYTES as u64,
                        t.len() as u64,
                    )
                })?;
                owned.push_str(t);
                self.title = Some(owned);
            }
            None => self.title = None,
        }
        Ok(self)
    }

    /// Return the optional [`LutColorSpace`] metadata tag (parsed from or
    /// emitted as a `# libimg:color_space=<tag>` header comment).
    #[inline]
    pub const fn color_space(&self) -> Option<LutColorSpace> {
        self.color_space
    }

    /// Attach or clear the optional [`LutColorSpace`] metadata tag.
    #[inline]
    pub const fn with_color_space(mut self, color_space: Option<LutColorSpace>) -> Self {
        self.color_space = color_space;
        self
    }

    /// Serialize this LUT to Adobe Cube LUT v1.0 UTF-8 text under `budget`.
    ///
    /// Uses shortest exact-roundtrip decimal (or scientific notation outside
    /// `[1e-4, 1e9)`) so every nonzero finite `f32` roundtrips bit-identically
    /// through [`parse_cube_lut`]; `-0.0` is canonicalized to `0`.
    pub fn to_cube_string(&self, budget: &ResourceBudget) -> ImgResult<String> {
        self.to_cube_string_with_options(&CubeWriteOptions::default(), budget)
    }

    /// Serialize this LUT to Adobe Cube LUT v1.0 UTF-8 bytes under `budget`.
    pub fn to_cube_bytes(&self, budget: &ResourceBudget) -> ImgResult<Vec<u8>> {
        self.to_cube_string(budget).map(String::into_bytes)
    }

    /// Serialize this LUT to Adobe Cube LUT v1.0 UTF-8 text with explicit
    /// header comment and color-space options under `budget`.
    pub fn to_cube_string_with_options(
        &self,
        opts: &CubeWriteOptions<'_>,
        budget: &ResourceBudget,
    ) -> ImgResult<String> {
        encode_cube_lut(self, opts, budget)
    }

    /// Serialize this LUT to Adobe Cube LUT v1.0 UTF-8 bytes with explicit
    /// header comment and color-space options under `budget`.
    pub fn to_cube_bytes_with_options(
        &self,
        opts: &CubeWriteOptions<'_>,
        budget: &ResourceBudget,
    ) -> ImgResult<Vec<u8>> {
        self.to_cube_string_with_options(opts, budget)
            .map(String::into_bytes)
    }

    /// Return the lower input domain bound (`DOMAIN_MIN`).
    #[inline]
    pub const fn domain_min(&self) -> [f32; 3] {
        self.domain_min
    }

    /// Return the upper input domain bound (`DOMAIN_MAX`).
    #[inline]
    pub const fn domain_max(&self) -> [f32; 3] {
        self.domain_max
    }

    /// Return the total number of RGB entries (`N` for 1D, `N^3` for 3D).
    #[inline]
    pub fn entry_count(&self) -> usize {
        self.entries.len()
    }

    /// Return the heap byte size occupied by the RGB entry table.
    #[inline]
    pub fn table_bytes(&self) -> usize {
        self.entries.len() * core::mem::size_of::<[f32; 3]>()
    }

    /// Borrow the validated RGB entry table in `.cube` order.
    #[inline]
    pub fn entries(&self) -> &[[f32; 3]] {
        &self.entries
    }

    /// Return `true` when `domain_min == [0.0; 3]` and `domain_max == [1.0; 3]`.
    #[inline]
    pub const fn is_unit_domain(&self) -> bool {
        self.unit_domain
    }

    /// Return the precomputed `f64` reciprocal input-domain spans
    /// `1.0 / (domain_max[c] - domain_min[c])`.
    #[inline]
    pub const fn inv_span(&self) -> [f64; 3] {
        self.inv_span
    }

    /// Re-validate kind/size bounds, entry count, optional title, domain
    /// bounds, and finiteness of every stored sample.
    pub fn validate(&self) -> ImgResult<()> {
        let expected = validate_lut_size(self.kind, self.size, None)?;
        if self.entries.len() != expected {
            return Err(ImgError::malformed_bounds(
                "CubeLut entry count mismatch",
                None,
                expected as u64,
                self.entries.len() as u64,
            ));
        }
        if let Some(ref title) = self.title {
            validate_title_str(title, None)?;
        }
        let _ = validate_domain(self.domain_min, self.domain_max)?;
        for (i, row) in self.entries.iter().enumerate() {
            if !row[0].is_finite() || !row[1].is_finite() || !row[2].is_finite() {
                return Err(ImgError::malformed(
                    format!("CubeLut entry {i} contains non-finite sample"),
                    None,
                ));
            }
        }
        Ok(())
    }

    pub(crate) fn try_clone_with_budget(&self, budget: &ResourceBudget) -> ImgResult<Self> {
        let title_bytes = self.title.as_ref().map_or(0u64, |t| t.len() as u64);
        let mut entries = alloc_entries(self.entries.len(), title_bytes, budget)?;
        entries.extend_from_slice(&self.entries);
        let title = match self.title {
            Some(ref t) => {
                let mut owned = String::new();
                owned.try_reserve_exact(t.len()).map_err(|_| {
                    ImgError::budget_exceeded(
                        BudgetKind::LiveBytes,
                        budget.max_live_bytes,
                        (self.table_bytes() as u64).saturating_add(title_bytes),
                    )
                })?;
                owned.push_str(t);
                Some(owned)
            }
            None => None,
        };
        Ok(Self {
            kind: self.kind,
            size: self.size,
            title,
            color_space: self.color_space,
            domain_min: self.domain_min,
            domain_max: self.domain_max,
            inv_span: self.inv_span,
            unit_domain: self.unit_domain,
            entries,
        })
    }

    #[inline(always)]
    fn normalize_channel(&self, v: f32, c: usize) -> f32 {
        if !v.is_finite() {
            return 0.0;
        }
        if self.unit_domain {
            return v.clamp(0.0, 1.0);
        }
        let u = (f64::from(v) - f64::from(self.domain_min[c])) * self.inv_span[c];
        if u.is_finite() {
            u.clamp(0.0, 1.0) as f32
        } else if v >= self.domain_max[c] {
            1.0
        } else {
            0.0
        }
    }

    /// Evaluate the LUT on a single RGB triplet in the LUT's native domain.
    ///
    /// Out-of-domain inputs clamp to `[domain_min, domain_max]`; non-finite
    /// inputs map to `domain_min`. Output samples are always finite.
    #[inline]
    pub fn eval_rgb(&self, rgb: [f32; 3], interp: ClutInterpolation) -> [f32; 3] {
        let ur = self.normalize_channel(rgb[0], 0);
        let ug = self.normalize_channel(rgb[1], 1);
        let ub = self.normalize_channel(rgb[2], 2);
        let n = self.size;
        let last = n - 1;
        let (ir, dr) = split_coord(ur, last);
        let (ig, dg) = split_coord(ug, last);
        let (ib, db) = split_coord(ub, last);
        let e = &self.entries;

        match self.kind {
            CubeLutKind::OneD => [
                clamp_finite(lerp_convex(e[ir][0], e[ir + 1][0], dr)),
                clamp_finite(lerp_convex(e[ig][1], e[ig + 1][1], dg)),
                clamp_finite(lerp_convex(e[ib][2], e[ib + 1][2], db)),
            ],
            CubeLutKind::ThreeD => {
                let ox = 1usize;
                let oy = n;
                let oz = n * n;
                let base = ir + ig * oy + ib * oz;
                match interp {
                    ClutInterpolation::Tetrahedral => {
                        let (i1, i2, w0, w1, w2, w3) = tetra_weights_3d(ox, oy, oz, dr, dg, db);
                        let a = e[base];
                        let b = e[base + i1];
                        let c = e[base + i2];
                        let d = e[base + ox + oy + oz];
                        [
                            clamp_finite(w0 * a[0] + w1 * b[0] + w2 * c[0] + w3 * d[0]),
                            clamp_finite(w0 * a[1] + w1 * b[1] + w2 * c[1] + w3 * d[1]),
                            clamp_finite(w0 * a[2] + w1 * b[2] + w2 * c[2] + w3 * d[2]),
                        ]
                    }
                    ClutInterpolation::Trilinear => {
                        let c000 = e[base];
                        let c100 = e[base + ox];
                        let c010 = e[base + oy];
                        let c110 = e[base + ox + oy];
                        let c001 = e[base + oz];
                        let c101 = e[base + ox + oz];
                        let c011 = e[base + oy + oz];
                        let c111 = e[base + ox + oy + oz];
                        let mut out = [0.0f32; 3];
                        for k in 0..3 {
                            let c00 = lerp_convex(c000[k], c100[k], dr);
                            let c10 = lerp_convex(c010[k], c110[k], dr);
                            let c01 = lerp_convex(c001[k], c101[k], dr);
                            let c11 = lerp_convex(c011[k], c111[k], dr);
                            let c0 = lerp_convex(c00, c10, dg);
                            let c1 = lerp_convex(c01, c11, dg);
                            out[k] = clamp_finite(lerp_convex(c0, c1, db));
                        }
                        out
                    }
                }
            }
        }
    }

    /// Evaluate the LUT on one linear-sRGB triplet using already-validated `opts`.
    #[inline]
    pub(crate) fn eval_rgb_with_opts_unchecked(
        &self,
        rgb: [f32; 3],
        opts: LutApplyOptions,
    ) -> [f32; 3] {
        let src = [
            if rgb[0].is_finite() { rgb[0] } else { 0.0 },
            if rgb[1].is_finite() { rgb[1] } else { 0.0 },
            if rgb[2].is_finite() { rgb[2] } else { 0.0 },
        ];
        if opts.strength == 0.0 {
            return src;
        }
        let mapped = match opts.color_space {
            LutColorSpace::LinearSrgb => self.eval_rgb(src, opts.interpolation),
            LutColorSpace::Srgb => {
                let enc = [
                    linear_to_srgb_channel(src[0]),
                    linear_to_srgb_channel(src[1]),
                    linear_to_srgb_channel(src[2]),
                ];
                let out = self.eval_rgb(enc, opts.interpolation);
                [
                    clamp_finite(srgb_to_linear_channel(out[0])),
                    clamp_finite(srgb_to_linear_channel(out[1])),
                    clamp_finite(srgb_to_linear_channel(out[2])),
                ]
            }
        };
        if opts.strength == 1.0 {
            mapped
        } else {
            let s = opts.strength;
            [
                clamp_finite(lerp_convex(src[0], mapped[0], s)),
                clamp_finite(lerp_convex(src[1], mapped[1], s)),
                clamp_finite(lerp_convex(src[2], mapped[2], s)),
            ]
        }
    }

    /// Apply the LUT in place to an `RGBA_F32` buffer in the LUT's native
    /// domain at full strength, preserving alpha.
    pub fn apply_rgba_f32(&self, rgba: &mut [[f32; 4]], interp: ClutInterpolation) {
        for px in rgba.iter_mut() {
            let out = self.eval_rgb([px[0], px[1], px[2]], interp);
            px[0] = out[0];
            px[1] = out[1];
            px[2] = out[2];
        }
    }

    /// Apply the LUT in place to an `RGBA_F32` buffer using `opts`, preserving
    /// alpha and leaving `rgba` untouched if `opts` fails validation.
    pub fn apply_rgba_f32_with_options(
        &self,
        rgba: &mut [[f32; 4]],
        opts: LutApplyOptions,
    ) -> ImgResult<()> {
        opts.validate()?;
        if opts.color_space == LutColorSpace::LinearSrgb && opts.strength == 1.0 {
            self.apply_rgba_f32(rgba, opts.interpolation);
            return Ok(());
        }
        for px in rgba.iter_mut() {
            let out = self.eval_rgb_with_opts_unchecked([px[0], px[1], px[2]], opts);
            px[0] = out[0];
            px[1] = out[1];
            px[2] = out[2];
        }
        Ok(())
    }
}

/// Apply a [`CubeLut`] in place to an `RGBA_F32` buffer with validated `opts`.
#[inline]
pub fn apply_cube_lut_rgba_f32(
    rgba: &mut [[f32; 4]],
    lut: &CubeLut,
    opts: LutApplyOptions,
) -> ImgResult<()> {
    lut.apply_rgba_f32_with_options(rgba, opts)
}

#[inline(always)]
fn split_coord(u: f32, last: usize) -> (usize, f32) {
    // Canonicalize `-0.0` to `+0.0` so branchless SIMD min/max sorting
    // networks match scalar bit-for-bit across x86_64, aarch64, and wasm32.
    let u_pos = if u > 0.0 { u } else { 0.0 };
    let scaled = u_pos * (last as f32);
    let idx = scaled as usize;
    if idx >= last {
        (last - 1, 1.0)
    } else {
        let frac = scaled - (idx as f32);
        let frac_pos = if frac > 0.0 {
            if frac < 1.0 { frac } else { 1.0 }
        } else {
            0.0
        };
        (idx, frac_pos)
    }
}

#[inline(always)]
pub(crate) fn eval_uniform_lut1d_convex(table: &[f32], x: f32) -> f32 {
    if table.is_empty() {
        return 0.0;
    }
    if table.len() == 1 {
        return clamp_finite(table[0]);
    }
    let u = if x.is_finite() && x > 0.0 {
        if x < 1.0 { x } else { 1.0 }
    } else {
        0.0
    };
    let (idx, frac) = split_coord(u, table.len() - 1);
    clamp_finite(lerp_convex(table[idx], table[idx + 1], frac))
}

#[inline(always)]
fn lerp_convex(a: f32, b: f32, t: f32) -> f32 {
    // Convex combination avoids `(b - a)` overflow when `a` and `b` have large
    // opposite-sign finite magnitudes.
    a * (1.0 - t) + b * t
}

#[inline(always)]
pub(crate) fn clamp_finite(v: f32) -> f32 {
    if v.is_finite() {
        v
    } else if v.is_nan() {
        0.0
    } else if v.is_sign_positive() {
        f32::MAX
    } else {
        f32::MIN
    }
}

fn validate_lut_size(kind: CubeLutKind, size: usize, offset: Option<u64>) -> ImgResult<usize> {
    let (label, max_size) = match kind {
        CubeLutKind::OneD => ("LUT_1D_SIZE", MAX_CUBE_1D_SIZE),
        CubeLutKind::ThreeD => ("LUT_3D_SIZE", MAX_CUBE_3D_SIZE),
    };
    if size < MIN_CUBE_LUT_SIZE {
        return Err(ImgError::malformed_bounds(
            format!(".cube {label} must be at least {MIN_CUBE_LUT_SIZE}"),
            offset,
            MIN_CUBE_LUT_SIZE as u64,
            size as u64,
        ));
    }
    if size > max_size {
        return Err(ImgError::malformed_bounds(
            format!(".cube {label} exceeds maximum {max_size}"),
            offset,
            max_size as u64,
            size as u64,
        ));
    }
    match kind {
        CubeLutKind::OneD => Ok(size),
        CubeLutKind::ThreeD => size
            .checked_mul(size)
            .and_then(|v| v.checked_mul(size))
            .ok_or_else(|| ImgError::overflow("cube_lut_3d_entries", Some(size as u64), None)),
    }
}

fn checked_table_bytes(entries: usize) -> ImgResult<u64> {
    (entries as u64)
        .checked_mul(core::mem::size_of::<[f32; 3]>() as u64)
        .ok_or_else(|| ImgError::overflow("cube_lut_table_bytes", Some(entries as u64), None))
}

fn alloc_entries(
    count: usize,
    extra_bytes: u64,
    budget: &ResourceBudget,
) -> ImgResult<Vec<[f32; 3]>> {
    let table_bytes = checked_table_bytes(count)?;
    let total = table_bytes
        .checked_add(extra_bytes)
        .ok_or_else(|| ImgError::overflow("cube_lut_alloc_bytes", Some(table_bytes), None))?;
    budget.check_alloc_bytes(total)?;
    let mut v = Vec::new();
    v.try_reserve_exact(count).map_err(|_| {
        ImgError::budget_exceeded(BudgetKind::LiveBytes, budget.max_live_bytes, total)
    })?;
    Ok(v)
}

fn validate_domain(domain_min: [f32; 3], domain_max: [f32; 3]) -> ImgResult<([f64; 3], bool)> {
    let mut inv_span = [0.0f64; 3];
    for c in 0..3 {
        let lo = domain_min[c];
        let hi = domain_max[c];
        if !lo.is_finite() || !hi.is_finite() {
            return Err(ImgError::malformed(
                format!(".cube domain channel {c} must be finite"),
                None,
            ));
        }
        if lo >= hi {
            return Err(ImgError::malformed(
                format!(
                    ".cube DOMAIN_MIN[{c}] ({lo}) must be strictly less than DOMAIN_MAX[{c}] ({hi})"
                ),
                None,
            ));
        }
        let span = f64::from(hi) - f64::from(lo);
        let inv = 1.0 / span;
        if !span.is_finite() || span <= 0.0 || !inv.is_finite() || inv <= 0.0 {
            return Err(ImgError::malformed(
                format!(".cube domain channel {c} span is degenerate"),
                None,
            ));
        }
        inv_span[c] = inv;
    }
    let unit = domain_min == [0.0; 3] && domain_max == [1.0; 3];
    Ok((inv_span, unit))
}

#[inline]
fn trim_horiz_ws(s: &str) -> &str {
    s.trim_matches([' ', '\t'])
}

fn parse_finite_f32(tok: &str, offset: u64) -> ImgResult<f32> {
    let v = tok.parse::<f32>().map_err(|_| {
        ImgError::malformed("invalid floating-point token in .cube LUT", Some(offset))
    })?;
    if !v.is_finite() {
        return Err(ImgError::malformed(
            "non-finite (NaN/Inf) value in .cube LUT",
            Some(offset),
        ));
    }
    Ok(v)
}

fn parse_rgb_triplet(s: &str, offset: u64, ctx: &str) -> ImgResult<[f32; 3]> {
    let mut it = s.split([' ', '\t']).filter(|t| !t.is_empty());
    let (Some(a), Some(b), Some(c), None) = (it.next(), it.next(), it.next(), it.next()) else {
        return Err(ImgError::malformed(
            format!(".cube {ctx} requires exactly 3 numeric values"),
            Some(offset),
        ));
    };
    Ok([
        parse_finite_f32(a, offset)?,
        parse_finite_f32(b, offset)?,
        parse_finite_f32(c, offset)?,
    ])
}

fn parse_size_token(rest: &str, kind: CubeLutKind, offset: u64) -> ImgResult<(usize, usize)> {
    let label = match kind {
        CubeLutKind::OneD => "LUT_1D_SIZE",
        CubeLutKind::ThreeD => "LUT_3D_SIZE",
    };
    let mut it = rest.split([' ', '\t']).filter(|t| !t.is_empty());
    let (Some(tok), None) = (it.next(), it.next()) else {
        return Err(ImgError::malformed(
            format!(".cube {label} requires a single integer argument"),
            Some(offset),
        ));
    };
    if !tok.bytes().all(|b| b.is_ascii_digit()) {
        return Err(ImgError::malformed(
            format!(".cube {label} must be an unsigned decimal integer"),
            Some(offset),
        ));
    }
    let size = tok.parse::<usize>().map_err(|_| {
        ImgError::malformed(format!(".cube {label} integer overflow"), Some(offset))
    })?;
    let expected = validate_lut_size(kind, size, Some(offset))?;
    Ok((size, expected))
}

fn parse_title(rest: &str, offset: u64) -> ImgResult<&str> {
    let t = trim_horiz_ws(rest);
    if t.len() < 2 || !t.starts_with('"') || !t.ends_with('"') {
        return Err(ImgError::malformed(
            ".cube TITLE must be enclosed in double quotes",
            Some(offset),
        ));
    }
    let inner = &t[1..t.len() - 1];
    validate_title_str(inner, Some(offset))?;
    Ok(inner)
}

fn validate_title_str(inner: &str, offset: Option<u64>) -> ImgResult<()> {
    if inner.contains('"') {
        return Err(ImgError::malformed(
            ".cube TITLE contains unexpected embedded quote or trailing text",
            offset,
        ));
    }
    if inner.contains(['\r', '\n']) {
        return Err(ImgError::malformed(
            ".cube TITLE must not contain CR or LF line breaks",
            offset,
        ));
    }
    if inner.len() > MAX_CUBE_TITLE_BYTES {
        return Err(ImgError::malformed_bounds(
            ".cube TITLE exceeds maximum length",
            offset,
            MAX_CUBE_TITLE_BYTES as u64,
            inner.len() as u64,
        ));
    }
    Ok(())
}

fn preview_token(tok: &str) -> &str {
    if tok.len() <= 32 {
        return tok;
    }
    let mut end = 32;
    while !tok.is_char_boundary(end) {
        end -= 1;
    }
    &tok[..end]
}

/// Parse an Adobe Cube LUT v1.0 (`.cube`) 1D or 3D file from UTF-8 bytes under
/// `budget`.
///
/// Enforces [`MAX_CUBE_LUT_BYTES`], `budget.max_bytes_read`,
/// [`MAX_CUBE_1D_SIZE`] / [`MAX_CUBE_3D_SIZE`], `budget.check_alloc_bytes`, and
/// a minimum-remaining-bytes check before reserving the entry table so tiny
/// truncated headers cannot trigger large allocations.
pub fn parse_cube_lut(bytes: &[u8], budget: &ResourceBudget) -> ImgResult<CubeLut> {
    budget.validate()?;
    let len_u64 = bytes.len() as u64;
    if len_u64 > MAX_CUBE_LUT_BYTES {
        return Err(ImgError::malformed_bounds(
            ".cube LUT exceeds maximum byte size",
            None,
            MAX_CUBE_LUT_BYTES,
            len_u64,
        ));
    }
    budget.check_bytes_read(len_u64)?;
    let text = core::str::from_utf8(bytes).map_err(|e| {
        ImgError::malformed(".cube LUT is not valid UTF-8", Some(e.valid_up_to() as u64))
    })?;
    let raw = text.as_bytes();
    let mut pos = if text.starts_with('\u{feff}') { 3 } else { 0 };

    let mut title: Option<String> = None;
    let mut color_space: Option<LutColorSpace> = None;
    let mut spec: Option<(CubeLutKind, usize, usize)> = None;
    let mut domain_min: Option<[f32; 3]> = None;
    let mut domain_max: Option<[f32; 3]> = None;
    let mut entries: Vec<[f32; 3]> = Vec::new();
    let mut in_data = false;

    while pos < raw.len() {
        let line_start = pos;
        while pos < raw.len() && raw[pos] != b'\n' && raw[pos] != b'\r' {
            pos += 1;
        }
        let line_end = pos;
        if pos < raw.len() {
            if raw[pos] == b'\r' && raw.get(pos + 1) == Some(&b'\n') {
                pos += 2;
            } else {
                pos += 1;
            }
        }
        let line_len = line_end - line_start;
        if line_len > MAX_CUBE_LINE_BYTES {
            return Err(ImgError::malformed_bounds(
                ".cube LUT line exceeds maximum length",
                Some(line_start as u64),
                MAX_CUBE_LINE_BYTES as u64,
                line_len as u64,
            ));
        }

        let line = trim_horiz_ws(&text[line_start..line_end]);
        if line.is_empty() {
            continue;
        }
        if let Some(comment) = line.strip_prefix('#') {
            if !in_data
                && color_space.is_none()
                && let Some(tag) = trim_horiz_ws(comment).strip_prefix(COLOR_SPACE_COMMENT_PREFIX)
            {
                color_space = LutColorSpace::from_tag(tag);
            }
            continue;
        }
        let offset = line_start as u64;
        let first = line.as_bytes()[0];

        if first.is_ascii_alphabetic() {
            if in_data {
                return Err(ImgError::malformed(
                    ".cube keyword or non-numeric token encountered after table data began",
                    Some(offset),
                ));
            }
            let (kw, rest) = match line.find([' ', '\t']) {
                Some(i) => (&line[..i], &line[i + 1..]),
                None => (line, ""),
            };
            match kw {
                "TITLE" => {
                    if title.is_some() {
                        return Err(ImgError::malformed("duplicate .cube TITLE", Some(offset)));
                    }
                    let parsed = parse_title(rest, offset)?;
                    let tbl = spec.map_or(Ok(0u64), |(_, _, c)| checked_table_bytes(c))?;
                    let total = tbl.saturating_add(parsed.len() as u64);
                    budget.check_alloc_bytes(total)?;
                    let mut owned = String::new();
                    owned.try_reserve_exact(parsed.len()).map_err(|_| {
                        ImgError::budget_exceeded(
                            BudgetKind::LiveBytes,
                            budget.max_live_bytes,
                            total,
                        )
                    })?;
                    owned.push_str(parsed);
                    title = Some(owned);
                }
                "LUT_1D_SIZE" | "LUT_3D_SIZE" => {
                    if spec.is_some() {
                        return Err(ImgError::malformed(
                            "duplicate or conflicting .cube LUT_1D_SIZE / LUT_3D_SIZE",
                            Some(offset),
                        ));
                    }
                    let kind = if kw == "LUT_1D_SIZE" {
                        CubeLutKind::OneD
                    } else {
                        CubeLutKind::ThreeD
                    };
                    let (size, expected) = parse_size_token(rest, kind, offset)?;
                    let tbl = checked_table_bytes(expected)?;
                    let tlen = title.as_ref().map_or(0u64, |t| t.len() as u64);
                    budget.check_alloc_bytes(tbl.saturating_add(tlen))?;
                    spec = Some((kind, size, expected));
                }
                "DOMAIN_MIN" => {
                    if domain_min.is_some() {
                        return Err(ImgError::malformed(
                            "duplicate .cube DOMAIN_MIN",
                            Some(offset),
                        ));
                    }
                    domain_min = Some(parse_rgb_triplet(rest, offset, "DOMAIN_MIN")?);
                }
                "DOMAIN_MAX" => {
                    if domain_max.is_some() {
                        return Err(ImgError::malformed(
                            "duplicate .cube DOMAIN_MAX",
                            Some(offset),
                        ));
                    }
                    domain_max = Some(parse_rgb_triplet(rest, offset, "DOMAIN_MAX")?);
                }
                other => {
                    return Err(ImgError::malformed(
                        format!("unknown .cube keyword '{}'", preview_token(other)),
                        Some(offset),
                    ));
                }
            }
            continue;
        }

        let Some((_, _, expected)) = spec else {
            return Err(ImgError::malformed(
                ".cube table data appeared before LUT_1D_SIZE or LUT_3D_SIZE",
                Some(offset),
            ));
        };
        if !in_data {
            let dmin = domain_min.unwrap_or([0.0; 3]);
            let dmax = domain_max.unwrap_or([1.0; 3]);
            let _ = validate_domain(dmin, dmax)?;
            let tlen = title.as_ref().map_or(0u64, |t| t.len() as u64);
            let tbl = checked_table_bytes(expected)?;
            budget.check_alloc_bytes(tbl.saturating_add(tlen))?;
            // Every RGB row requires at least 5 bytes ("0 0 0") plus 1 newline
            // separator between rows; fail fast before reserving on truncated bombs.
            let min_bytes = (expected as u64).saturating_mul(6).saturating_sub(1);
            let rem = (raw.len() - line_start) as u64;
            if rem < min_bytes {
                return Err(ImgError::malformed_bounds(
                    ".cube LUT table data is truncated for declared grid size",
                    Some(offset),
                    min_bytes,
                    rem,
                ));
            }
            entries = alloc_entries(expected, tlen, budget)?;
            in_data = true;
        }
        if entries.len() >= expected {
            return Err(ImgError::malformed_bounds(
                ".cube LUT contains more table rows than declared",
                Some(offset),
                expected as u64,
                (entries.len() as u64) + 1,
            ));
        }
        entries.push(parse_rgb_triplet(line, offset, "table row")?);
    }

    let Some((kind, size, expected)) = spec else {
        return Err(ImgError::malformed(
            ".cube LUT missing LUT_1D_SIZE or LUT_3D_SIZE header",
            None,
        ));
    };
    let dmin = domain_min.unwrap_or([0.0; 3]);
    let dmax = domain_max.unwrap_or([1.0; 3]);
    let (inv_span, unit_domain) = validate_domain(dmin, dmax)?;
    if entries.len() != expected {
        return Err(ImgError::malformed_bounds(
            ".cube LUT contains fewer table rows than declared",
            Some(raw.len() as u64),
            expected as u64,
            entries.len() as u64,
        ));
    }

    Ok(CubeLut {
        kind,
        size,
        title,
        color_space,
        domain_min: dmin,
        domain_max: dmax,
        inv_span,
        unit_domain,
        entries,
    })
}

fn for_each_cube_header_comment<'a, F>(text: &'a str, mut visit: F) -> ImgResult<()>
where
    F: FnMut(&'a str) -> ImgResult<()>,
{
    let raw = text.as_bytes();
    let mut pos = if text.starts_with('\u{feff}') { 3 } else { 0 };
    while pos < raw.len() {
        let line_start = pos;
        while pos < raw.len() && raw[pos] != b'\n' && raw[pos] != b'\r' {
            pos += 1;
        }
        let line_end = pos;
        if pos < raw.len() {
            if raw[pos] == b'\r' && raw.get(pos + 1) == Some(&b'\n') {
                pos += 2;
            } else {
                pos += 1;
            }
        }
        let line_len = line_end - line_start;
        if line_len > MAX_CUBE_LINE_BYTES {
            return Err(ImgError::malformed_bounds(
                ".cube LUT line exceeds maximum length",
                Some(line_start as u64),
                MAX_CUBE_LINE_BYTES as u64,
                line_len as u64,
            ));
        }
        let trimmed_start = text[line_start..line_end].trim_start_matches([' ', '\t']);
        if trimmed_start.is_empty() {
            continue;
        }
        if let Some(after_hash) = trimmed_start.strip_prefix('#') {
            let body = after_hash.strip_prefix(' ').unwrap_or(after_hash);
            visit(body)?;
            continue;
        }
        if !trimmed_start.as_bytes()[0].is_ascii_alphabetic() {
            break;
        }
    }
    Ok(())
}

/// Extract header `#` comment lines appearing before `.cube` table data under
/// `budget`.
///
/// Strips the leading `#` and at most one immediately following ASCII space
/// (preserving empty comments as `""` and including any
/// `libimg:color_space=<tag>` directive line). Enforces [`MAX_CUBE_LUT_BYTES`],
/// `budget.max_bytes_read`, [`MAX_CUBE_LINE_BYTES`], and
/// `budget.check_alloc_bytes` (including reserved `Vec` and `String` capacity).
pub fn parse_cube_comments(bytes: &[u8], budget: &ResourceBudget) -> ImgResult<Vec<String>> {
    budget.validate()?;
    let len_u64 = bytes.len() as u64;
    if len_u64 > MAX_CUBE_LUT_BYTES {
        return Err(ImgError::malformed_bounds(
            ".cube LUT exceeds maximum byte size",
            None,
            MAX_CUBE_LUT_BYTES,
            len_u64,
        ));
    }
    budget.check_bytes_read(len_u64)?;
    let text = core::str::from_utf8(bytes).map_err(|e| {
        ImgError::malformed(".cube LUT is not valid UTF-8", Some(e.valid_up_to() as u64))
    })?;
    let slot_bytes = core::mem::size_of::<String>() as u64;
    let mut comment_count = 0usize;
    let mut total_bytes = 0u64;
    for_each_cube_header_comment(text, |body| {
        let add = slot_bytes
            .checked_add(body.len() as u64)
            .ok_or_else(|| ImgError::overflow("cube_comment_bytes", None, None))?;
        total_bytes = total_bytes
            .checked_add(add)
            .ok_or_else(|| ImgError::overflow("cube_comment_bytes", None, None))?;
        budget.check_alloc_bytes(total_bytes)?;
        comment_count = comment_count
            .checked_add(1)
            .ok_or_else(|| ImgError::overflow("cube_comment_slots", None, None))?;
        Ok(())
    })?;

    let mut out: Vec<String> = Vec::new();
    out.try_reserve_exact(comment_count).map_err(|_| {
        ImgError::budget_exceeded(BudgetKind::LiveBytes, budget.max_live_bytes, total_bytes)
    })?;
    let cap_limit = budget.max_live_bytes.min(budget.max_total_bytes);
    let mut text_cap_bytes = 0u64;
    for_each_cube_header_comment(text, |body| {
        let next_text = text_cap_bytes
            .checked_add(body.len() as u64)
            .ok_or_else(|| ImgError::overflow("cube_comment_bytes", None, None))?;
        let mut vec_bytes = (out.capacity() as u64)
            .checked_mul(slot_bytes)
            .ok_or_else(|| ImgError::overflow("cube_comment_bytes", None, None))?;
        if vec_bytes.saturating_add(next_text) > cap_limit {
            let max_slots =
                (cap_limit.saturating_sub(next_text) / slot_bytes).max(comment_count as u64);
            let shrink_cap = usize::try_from(max_slots).unwrap_or(out.capacity());
            if shrink_cap < out.capacity() {
                out.shrink_to(shrink_cap);
                vec_bytes = (out.capacity() as u64)
                    .checked_mul(slot_bytes)
                    .ok_or_else(|| ImgError::overflow("cube_comment_bytes", None, None))?;
            }
        }
        let next_live = vec_bytes
            .checked_add(next_text)
            .ok_or_else(|| ImgError::overflow("cube_comment_bytes", None, None))?;
        budget.check_alloc_bytes(next_live)?;
        let mut owned = String::new();
        if !body.is_empty() {
            owned.try_reserve_exact(body.len()).map_err(|_| {
                ImgError::budget_exceeded(BudgetKind::LiveBytes, budget.max_live_bytes, next_live)
            })?;
            owned.push_str(body);
            if owned.capacity() > body.len() {
                owned.shrink_to_fit();
            }
        }
        text_cap_bytes = text_cap_bytes
            .checked_add(owned.capacity() as u64)
            .ok_or_else(|| ImgError::overflow("cube_comment_bytes", None, None))?;
        let actual_live = vec_bytes
            .checked_add(text_cap_bytes)
            .ok_or_else(|| ImgError::overflow("cube_comment_bytes", None, None))?;
        budget.check_alloc_bytes(actual_live)?;
        out.push(owned);
        Ok(())
    })?;
    Ok(out)
}

/// Fixed-capacity stack formatter for a single `.cube` keyword or RGB row.
struct StackLine {
    buf: [u8; 96],
    len: usize,
}

impl StackLine {
    #[inline]
    const fn new() -> Self {
        Self {
            buf: [0; 96],
            len: 0,
        }
    }

    #[inline]
    fn clear(&mut self) {
        self.len = 0;
    }

    #[inline]
    fn as_str(&self) -> ImgResult<&str> {
        core::str::from_utf8(&self.buf[..self.len])
            .map_err(|_| ImgError::malformed("formatted .cube line was not valid UTF-8", None))
    }
}

impl core::fmt::Write for StackLine {
    #[inline]
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        let b = s.as_bytes();
        let end = self.len.checked_add(b.len()).ok_or(core::fmt::Error)?;
        if end > self.buf.len() {
            return Err(core::fmt::Error);
        }
        self.buf[self.len..end].copy_from_slice(b);
        self.len = end;
        Ok(())
    }
}

#[inline]
fn write_cube_f32(w: &mut StackLine, v: f32) -> ImgResult<()> {
    if !v.is_finite() {
        return Err(ImgError::malformed(
            "CubeLut contains non-finite sample",
            None,
        ));
    }
    let res = if v == 0.0 {
        w.write_str("0")
    } else {
        let a = v.abs();
        if (1.0e-4..1.0e9).contains(&a) {
            write!(w, "{v}")
        } else {
            write!(w, "{v:e}")
        }
    };
    res.map_err(|_| ImgError::malformed("failed to format .cube float token", None))
}

#[inline]
fn format_triplet_line(w: &mut StackLine, prefix: &str, rgb: [f32; 3]) -> ImgResult<()> {
    w.clear();
    let fmt_err = |_| ImgError::malformed("failed to format .cube row", None);
    if !prefix.is_empty() {
        w.write_str(prefix).map_err(fmt_err)?;
    }
    write_cube_f32(w, rgb[0])?;
    w.write_str(" ").map_err(fmt_err)?;
    write_cube_f32(w, rgb[1])?;
    w.write_str(" ").map_err(fmt_err)?;
    write_cube_f32(w, rgb[2])?;
    w.write_str("\n").map_err(fmt_err)
}

fn check_cube_output_len(len: u64, budget: &ResourceBudget) -> ImgResult<()> {
    if len > MAX_CUBE_LUT_BYTES {
        return Err(ImgError::malformed_bounds(
            ".cube LUT output exceeds maximum byte size",
            None,
            MAX_CUBE_LUT_BYTES,
            len,
        ));
    }
    budget.check_alloc_bytes(len)
}

fn append_checked(
    out: &mut String,
    chunk: &str,
    cap: u64,
    budget: &ResourceBudget,
) -> ImgResult<()> {
    let needed = (out.len() as u64)
        .checked_add(chunk.len() as u64)
        .ok_or_else(|| ImgError::overflow("cube_lut_encode_bytes", None, None))?;
    check_cube_output_len(needed, budget)?;
    let needed_usize = needed as usize;
    if needed_usize > out.capacity() {
        let cur_cap = out.capacity() as u64;
        let target = cur_cap.saturating_mul(2).max(needed).min(cap);
        budget.check_alloc_bytes(target)?;
        let add = (target as usize) - out.len();
        out.try_reserve_exact(add).map_err(|_| {
            ImgError::budget_exceeded(BudgetKind::LiveBytes, budget.max_live_bytes, target)
        })?;
    }
    out.push_str(chunk);
    Ok(())
}

fn encode_cube_lut(
    lut: &CubeLut,
    opts: &CubeWriteOptions<'_>,
    budget: &ResourceBudget,
) -> ImgResult<String> {
    budget.validate()?;
    let expected = validate_lut_size(lut.kind, lut.size, None)?;
    if lut.entries.len() != expected {
        return Err(ImgError::malformed_bounds(
            "CubeLut entry count mismatch",
            None,
            expected as u64,
            lut.entries.len() as u64,
        ));
    }
    let _ = validate_domain(lut.domain_min, lut.domain_max)?;
    if let Some(ref title) = lut.title {
        validate_title_str(title, None)?;
    }

    let effective_cs = opts.color_space.or(lut.color_space);
    let mut header_bytes = 0u64;
    if let Some(cs) = effective_cs {
        // "# libimg:color_space=<tag>\n"
        header_bytes = header_bytes
            .saturating_add((2 + COLOR_SPACE_COMMENT_PREFIX.len() + cs.as_str().len() + 1) as u64);
    }
    for &comment in opts.comments {
        if comment.contains(['\r', '\n']) {
            return Err(ImgError::malformed(
                ".cube comment line must not contain CR or LF line breaks",
                None,
            ));
        }
        if effective_cs.is_some() && trim_horiz_ws(comment).starts_with(COLOR_SPACE_COMMENT_PREFIX)
        {
            return Err(ImgError::malformed(
                ".cube comment must not duplicate the libimg:color_space= directive",
                None,
            ));
        }
        let line_len = if comment.is_empty() {
            1usize
        } else {
            comment.len().saturating_add(2)
        };
        if line_len > MAX_CUBE_LINE_BYTES {
            return Err(ImgError::malformed_bounds(
                ".cube comment line exceeds maximum length",
                None,
                MAX_CUBE_LINE_BYTES as u64,
                line_len as u64,
            ));
        }
        header_bytes = header_bytes
            .checked_add((line_len as u64) + 1)
            .ok_or_else(|| ImgError::overflow("cube_lut_header_bytes", None, None))?;
    }
    if let Some(ref title) = lut.title {
        // `TITLE "<title>"\n`
        header_bytes = header_bytes
            .checked_add((title.len() as u64) + 9)
            .ok_or_else(|| ImgError::overflow("cube_lut_header_bytes", None, None))?;
    }

    let mut size_line = StackLine::new();
    let size_kw = match lut.kind {
        CubeLutKind::OneD => "LUT_1D_SIZE",
        CubeLutKind::ThreeD => "LUT_3D_SIZE",
    };
    writeln!(size_line, "{size_kw} {}", lut.size)
        .map_err(|_| ImgError::malformed("failed to format .cube size header", None))?;
    let mut dmin_line = StackLine::new();
    format_triplet_line(&mut dmin_line, "DOMAIN_MIN ", lut.domain_min)?;
    let mut dmax_line = StackLine::new();
    format_triplet_line(&mut dmax_line, "DOMAIN_MAX ", lut.domain_max)?;
    header_bytes = header_bytes
        .checked_add((size_line.len + dmin_line.len + dmax_line.len) as u64)
        .ok_or_else(|| ImgError::overflow("cube_lut_header_bytes", None, None))?;

    // Every serialized row is at least "0 0 0\n" (6 bytes).
    let min_rows = (lut.entries.len() as u64)
        .checked_mul(6)
        .ok_or_else(|| ImgError::overflow("cube_lut_encode_bytes", None, None))?;
    let min_bytes = header_bytes
        .checked_add(min_rows)
        .ok_or_else(|| ImgError::overflow("cube_lut_encode_bytes", None, None))?;
    check_cube_output_len(min_bytes, budget)?;

    let cap = MAX_CUBE_LUT_BYTES
        .min(budget.max_live_bytes)
        .min(budget.max_total_bytes);
    let est_bytes = header_bytes
        .saturating_add((lut.entries.len() as u64).saturating_mul(30))
        .min(cap);
    budget.check_alloc_bytes(est_bytes)?;
    let mut out = String::new();
    out.try_reserve_exact(est_bytes as usize).map_err(|_| {
        ImgError::budget_exceeded(BudgetKind::LiveBytes, budget.max_live_bytes, est_bytes)
    })?;

    if let Some(cs) = effective_cs {
        append_checked(&mut out, "# ", cap, budget)?;
        append_checked(&mut out, COLOR_SPACE_COMMENT_PREFIX, cap, budget)?;
        append_checked(&mut out, cs.as_str(), cap, budget)?;
        append_checked(&mut out, "\n", cap, budget)?;
    }
    for &comment in opts.comments {
        if comment.is_empty() {
            append_checked(&mut out, "#\n", cap, budget)?;
        } else {
            append_checked(&mut out, "# ", cap, budget)?;
            append_checked(&mut out, comment, cap, budget)?;
            append_checked(&mut out, "\n", cap, budget)?;
        }
    }
    if let Some(ref title) = lut.title {
        append_checked(&mut out, "TITLE \"", cap, budget)?;
        append_checked(&mut out, title, cap, budget)?;
        append_checked(&mut out, "\"\n", cap, budget)?;
    }
    append_checked(&mut out, size_line.as_str()?, cap, budget)?;
    append_checked(&mut out, dmin_line.as_str()?, cap, budget)?;
    append_checked(&mut out, dmax_line.as_str()?, cap, budget)?;

    let mut row_line = StackLine::new();
    for &row in &lut.entries {
        format_triplet_line(&mut row_line, "", row)?;
        append_checked(&mut out, row_line.as_str()?, cap, budget)?;
    }
    Ok(out)
}

// ============================================================================
// Validated `CubeLut` serde, `.3dl` & `.csp` parsers, and multi-LUT baking
// ============================================================================

/// Minimum 3D LUT axis size accepted by [`bake_lut_chain`] and [`LutBakeOptions`].
pub const MIN_BAKE_LUT_SIZE: usize = 17;
/// Maximum 3D LUT axis size accepted by [`bake_lut_chain`] and [`LutBakeOptions`].
pub const MAX_BAKE_LUT_SIZE: usize = 65;
/// Default hardware-friendly 3D LUT axis size for [`LutBakeOptions`] (`65^3`).
pub const DEFAULT_BAKE_LUT_SIZE: usize = 65;
/// Maximum number of stages accepted by [`validate_lut_chain`] and [`bake_lut_chain`].
pub const MAX_LUT_CHAIN_STAGES: usize = 64;
/// Maximum knot count per channel for a `.csp` / [`LutShaper1D`] pre-LUT.
pub const MAX_CSP_PRELUT_SIZE: usize = MAX_CUBE_1D_SIZE;
/// Maximum single-line byte length for a `.csp` pre-LUT knot row (`1 MiB`).
pub const MAX_CSP_PRELUT_LINE_BYTES: usize = 1024 * 1024;
/// Maximum total metadata bytes (including `String` headers) retained from a
/// `.csp` `BEGIN METADATA` .. `END METADATA` block (`64 KiB`).
pub const MAX_CSP_METADATA_BYTES: u64 = 64 * 1024;
/// Minimum explicit or `Mesh`-declared integer bit depth for `.3dl` LUTs.
pub const MIN_3DL_BIT_DEPTH: u8 = 8;
/// Maximum explicit or `Mesh`-declared integer bit depth for `.3dl` LUTs.
pub const MAX_3DL_BIT_DEPTH: u8 = 16;

const MAX_CUBE_3D_ENTRIES: usize = MAX_CUBE_3D_SIZE * MAX_CUBE_3D_SIZE * MAX_CUBE_3D_SIZE;

fn deserialize_bounded_vec<'de, D, T, const MAX: usize>(
    deserializer: D,
    label: &'static str,
) -> Result<Vec<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    struct BoundedVecVisitor<T, const MAX: usize>(&'static str, core::marker::PhantomData<T>);

    impl<'de, T, const MAX: usize> serde::de::Visitor<'de> for BoundedVecVisitor<T, MAX>
    where
        T: Deserialize<'de>,
    {
        type Value = Vec<T>;

        fn expecting(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            write!(f, "at most {MAX} {} elements", self.0)
        }

        fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
        where
            A: serde::de::SeqAccess<'de>,
        {
            let hint = seq.size_hint().unwrap_or(0).min(4_096).min(MAX);
            let mut out = Vec::new();
            out.try_reserve(hint)
                .map_err(|_| serde::de::Error::custom(format!("{} allocation failed", self.0)))?;
            while let Some(item) = seq.next_element::<T>()? {
                if out.len() >= MAX {
                    return Err(serde::de::Error::custom(format!(
                        "{} exceeds maximum length {MAX}",
                        self.0
                    )));
                }
                if out.len() == out.capacity() {
                    let grow = out.len().max(16).min(MAX - out.len());
                    out.try_reserve(grow).map_err(|_| {
                        serde::de::Error::custom(format!("{} allocation failed", self.0))
                    })?;
                }
                out.push(item);
            }
            Ok(out)
        }
    }

    deserializer.deserialize_seq(BoundedVecVisitor::<T, MAX>(
        label,
        core::marker::PhantomData,
    ))
}

fn deserialize_bounded_entries<'de, D>(deserializer: D) -> Result<Vec<[f32; 3]>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    deserialize_bounded_vec::<D, [f32; 3], MAX_CUBE_3D_ENTRIES>(deserializer, "CubeLut entries")
}

fn deserialize_bounded_prelut<'de, D>(deserializer: D) -> Result<Vec<f32>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    deserialize_bounded_vec::<D, f32, MAX_CSP_PRELUT_SIZE>(deserializer, "LutShaper1D knots")
}

fn deserialize_bounded_metadata<'de, D>(deserializer: D) -> Result<Vec<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    struct MetadataVisitor;

    impl<'de> serde::de::Visitor<'de> for MetadataVisitor {
        type Value = Vec<String>;

        fn expecting(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            write!(
                f,
                "metadata lines totaling at most {MAX_CSP_METADATA_BYTES} bytes"
            )
        }

        fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
        where
            A: serde::de::SeqAccess<'de>,
        {
            let slot = core::mem::size_of::<String>() as u64;
            let max_lines = (MAX_CSP_METADATA_BYTES / slot) as usize;
            let hint = seq.size_hint().unwrap_or(0).min(64).min(max_lines);
            let mut out = Vec::new();
            out.try_reserve(hint)
                .map_err(|_| serde::de::Error::custom("ShapedLut metadata allocation failed"))?;
            let mut used = 0u64;
            while let Some(line) = seq.next_element::<String>()? {
                used = used.saturating_add(slot).saturating_add(line.len() as u64);
                if used > MAX_CSP_METADATA_BYTES || out.len() >= max_lines {
                    return Err(serde::de::Error::custom(
                        "ShapedLut metadata exceeds MAX_CSP_METADATA_BYTES",
                    ));
                }
                if out.len() == out.capacity() {
                    let grow = out.len().max(16).min(max_lines - out.len());
                    out.try_reserve(grow).map_err(|_| {
                        serde::de::Error::custom("ShapedLut metadata allocation failed")
                    })?;
                }
                out.push(line);
            }
            Ok(out)
        }
    }

    deserializer.deserialize_seq(MetadataVisitor)
}

#[derive(Serialize)]
struct CubeLutWireRef<'a> {
    kind: CubeLutKind,
    size: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    title: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    color_space: Option<LutColorSpace>,
    domain_min: [f32; 3],
    domain_max: [f32; 3],
    entries: &'a [[f32; 3]],
}

#[derive(Deserialize)]
struct CubeLutWire {
    kind: CubeLutKind,
    size: usize,
    #[serde(default)]
    title: Option<String>,
    #[serde(default)]
    color_space: Option<LutColorSpace>,
    domain_min: [f32; 3],
    domain_max: [f32; 3],
    #[serde(deserialize_with = "deserialize_bounded_entries")]
    entries: Vec<[f32; 3]>,
}

impl Serialize for CubeLut {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        CubeLutWireRef {
            kind: self.kind,
            size: self.size,
            title: self.title.as_deref(),
            color_space: self.color_space,
            domain_min: self.domain_min,
            domain_max: self.domain_max,
            entries: &self.entries,
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for CubeLut {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let wire = CubeLutWire::deserialize(deserializer)?;
        if let Some(ref title) = wire.title {
            validate_title_str(title, None).map_err(serde::de::Error::custom)?;
        }
        let lut = Self::from_parts(
            wire.kind,
            wire.size,
            wire.title,
            wire.domain_min,
            wire.domain_max,
            wire.entries,
            &ResourceBudget::default(),
        )
        .map_err(serde::de::Error::custom)?;
        Ok(lut.with_color_space(wire.color_space))
    }
}

#[derive(Deserialize)]
struct LutShaper1DWire {
    #[serde(deserialize_with = "deserialize_bounded_prelut")]
    inputs: Vec<f32>,
    #[serde(deserialize_with = "deserialize_bounded_prelut")]
    outputs: Vec<f32>,
}

impl TryFrom<LutShaper1DWire> for LutShaper1D {
    type Error = ImgError;

    fn try_from(wire: LutShaper1DWire) -> ImgResult<Self> {
        let shaper = Self {
            inputs: wire.inputs,
            outputs: wire.outputs,
        };
        shaper.validate()?;
        Ok(shaper)
    }
}

/// Validated, piecewise-linear 1D input shaper (pre-LUT) mapping strictly
/// increasing finite `inputs` to finite `outputs`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "LutShaper1DWire")]
pub struct LutShaper1D {
    inputs: Vec<f32>,
    outputs: Vec<f32>,
}

impl LutShaper1D {
    /// Construct a validated [`LutShaper1D`] from equal-length `inputs` and
    /// `outputs` (`2..=MAX_CSP_PRELUT_SIZE`) under `budget`.
    pub fn new(inputs: Vec<f32>, outputs: Vec<f32>, budget: &ResourceBudget) -> ImgResult<Self> {
        budget.validate()?;
        let shaper = Self { inputs, outputs };
        shaper.validate()?;
        budget.check_alloc_bytes(shaper.heap_bytes())?;
        Ok(shaper)
    }

    /// Construct a 2-point identity shaper `[0.0, 1.0] -> [0.0, 1.0]`.
    pub fn identity() -> Self {
        Self {
            inputs: vec![0.0, 1.0],
            outputs: vec![0.0, 1.0],
        }
    }

    /// Borrow the strictly increasing input knot positions.
    #[inline]
    pub fn inputs(&self) -> &[f32] {
        &self.inputs
    }

    /// Borrow the output knot values.
    #[inline]
    pub fn outputs(&self) -> &[f32] {
        &self.outputs
    }

    /// Return the number of knots.
    #[inline]
    pub fn len(&self) -> usize {
        self.inputs.len()
    }

    /// Return `true` if the shaper has no knots (always `false` once validated).
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.inputs.is_empty()
    }

    /// Return `true` when this shaper is the exact 2-point identity
    /// `[0.0, 1.0] -> [0.0, 1.0]`.
    #[inline]
    pub fn is_identity(&self) -> bool {
        self.inputs.as_slice() == [0.0, 1.0] && self.outputs.as_slice() == [0.0, 1.0]
    }

    /// Return `true` when this shaper is a 2-point affine map `[lo, hi] -> [0.0, 1.0]`.
    #[inline]
    pub fn is_affine_unit(&self) -> bool {
        self.inputs.len() == 2 && self.outputs.as_slice() == [0.0, 1.0]
    }

    #[inline]
    fn heap_bytes(&self) -> u64 {
        ((self.inputs.len() as u64).saturating_add(self.outputs.len() as u64))
            .saturating_mul(core::mem::size_of::<f32>() as u64)
    }

    /// Validate knot count, finiteness, and strictly increasing `inputs`.
    pub fn validate(&self) -> ImgResult<()> {
        let n = self.inputs.len();
        if n < MIN_CUBE_LUT_SIZE {
            return Err(ImgError::malformed_bounds(
                "LutShaper1D must contain at least 2 knots",
                None,
                MIN_CUBE_LUT_SIZE as u64,
                n as u64,
            ));
        }
        if n > MAX_CSP_PRELUT_SIZE {
            return Err(ImgError::malformed_bounds(
                "LutShaper1D exceeds MAX_CSP_PRELUT_SIZE",
                None,
                MAX_CSP_PRELUT_SIZE as u64,
                n as u64,
            ));
        }
        if self.outputs.len() != n {
            return Err(ImgError::malformed_bounds(
                "LutShaper1D input/output knot count mismatch",
                None,
                n as u64,
                self.outputs.len() as u64,
            ));
        }
        let mut prev: Option<f32> = None;
        for i in 0..n {
            let x = self.inputs[i];
            let y = self.outputs[i];
            if !x.is_finite() || !y.is_finite() {
                return Err(ImgError::malformed(
                    format!("LutShaper1D knot {i} contains non-finite value"),
                    None,
                ));
            }
            if let Some(px) = prev
                && x <= px
            {
                return Err(ImgError::malformed(
                    format!("LutShaper1D inputs must be strictly increasing at index {i}"),
                    None,
                ));
            }
            prev = Some(x);
        }
        Ok(())
    }

    /// Evaluate the shaper at `x` via FMA-free convex linear interpolation.
    ///
    /// Out-of-range inputs clamp to `[inputs[0], inputs[last]]`; non-finite
    /// inputs map to `outputs[0]`.
    #[inline]
    pub fn eval(&self, x: f32) -> f32 {
        let n = self.inputs.len().min(self.outputs.len());
        if n == 0 {
            return 0.0;
        }
        if n == 1 || !x.is_finite() || x <= self.inputs[0] {
            return clamp_finite(self.outputs[0]);
        }
        if x >= self.inputs[n - 1] {
            return clamp_finite(self.outputs[n - 1]);
        }
        let idx = if n == 2 {
            1
        } else {
            self.inputs[..n]
                .partition_point(|&k| k <= x)
                .clamp(1, n - 1)
        };
        let x0 = f64::from(self.inputs[idx - 1]);
        let x1 = f64::from(self.inputs[idx]);
        let span = x1 - x0;
        if !span.is_finite() || span <= 0.0 {
            return clamp_finite(self.outputs[idx - 1]);
        }
        let t = ((f64::from(x) - x0) / span).clamp(0.0, 1.0) as f32;
        clamp_finite(lerp_convex(self.outputs[idx - 1], self.outputs[idx], t))
    }
}

#[derive(Deserialize)]
struct ShapedLutWire {
    prelut: [LutShaper1D; 3],
    table: CubeLut,
    #[serde(default, deserialize_with = "deserialize_bounded_metadata")]
    metadata: Vec<String>,
}

impl TryFrom<ShapedLutWire> for ShapedLut {
    type Error = ImgError;

    fn try_from(wire: ShapedLutWire) -> ImgResult<Self> {
        let lut = Self {
            prelut: wire.prelut,
            table: wire.table,
            metadata: wire.metadata,
        };
        lut.validate()?;
        Ok(lut)
    }
}

/// Validated 1D or 3D lookup table preceded by three per-channel 1D input
/// shapers (used for CineSpace `.csp` `CSPLUTV100` and non-uniform `.3dl` LUTs).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "ShapedLutWire")]
pub struct ShapedLut {
    prelut: [LutShaper1D; 3],
    table: CubeLut,
    metadata: Vec<String>,
}

impl ShapedLut {
    /// Parse a CineSpace `CSPLUTV100` (`.csp`) 1D or 3D LUT under `budget`.
    pub fn parse_csp(bytes: &[u8], budget: &ResourceBudget) -> ImgResult<Self> {
        parse_csp_lut(bytes, budget)
    }

    /// Parse a `.3dl` 3D LUT (preserving non-uniform input shapers losslessly)
    /// under `budget`.
    pub fn parse_3dl(bytes: &[u8], budget: &ResourceBudget) -> ImgResult<Self> {
        parse_3dl_shaped_lut(bytes, budget)
    }

    /// Borrow the three per-channel `[R, G, B]` input shapers.
    #[inline]
    pub const fn prelut(&self) -> &[LutShaper1D; 3] {
        &self.prelut
    }

    /// Borrow the underlying 1D or 3D [`CubeLut`] table.
    #[inline]
    pub const fn table(&self) -> &CubeLut {
        &self.table
    }

    /// Borrow optional metadata lines (e.g. `.csp` `BEGIN METADATA` body).
    #[inline]
    pub fn metadata(&self) -> &[String] {
        &self.metadata
    }

    /// Return `true` when all three pre-LUTs are exact `[0, 1] -> [0, 1]` identities.
    #[inline]
    pub fn has_identity_prelut(&self) -> bool {
        self.prelut.iter().all(LutShaper1D::is_identity)
    }

    /// Validate all three pre-LUTs, the underlying [`CubeLut`], and metadata size.
    pub fn validate(&self) -> ImgResult<()> {
        for s in &self.prelut {
            s.validate()?;
        }
        self.table.validate()?;
        let slot = core::mem::size_of::<String>() as u64;
        let mut meta_bytes = 0u64;
        for line in &self.metadata {
            meta_bytes = meta_bytes
                .saturating_add(slot)
                .saturating_add(line.len() as u64);
        }
        if meta_bytes > MAX_CSP_METADATA_BYTES {
            return Err(ImgError::malformed_bounds(
                "ShapedLut metadata exceeds MAX_CSP_METADATA_BYTES",
                None,
                MAX_CSP_METADATA_BYTES,
                meta_bytes,
            ));
        }
        Ok(())
    }

    /// Return the `[domain_min, domain_max]` span defined by the pre-LUT input
    /// endpoints.
    pub fn input_domain(&self) -> ([f32; 3], [f32; 3]) {
        let mut lo = [0.0f32; 3];
        let mut hi = [1.0f32; 3];
        for c in 0..3 {
            if let (Some(&a), Some(&b)) =
                (self.prelut[c].inputs.first(), self.prelut[c].inputs.last())
            {
                lo[c] = a;
                hi[c] = b;
            }
        }
        (lo, hi)
    }

    /// Evaluate the pre-LUTs followed by the main table on one RGB triplet.
    #[inline]
    pub fn eval_rgb(&self, rgb: [f32; 3], interp: ClutInterpolation) -> [f32; 3] {
        let shaped = [
            self.prelut[0].eval(rgb[0]),
            self.prelut[1].eval(rgb[1]),
            self.prelut[2].eval(rgb[2]),
        ];
        self.table.eval_rgb(shaped, interp)
    }

    #[inline]
    pub(crate) fn eval_rgb_with_opts_unchecked(
        &self,
        rgb: [f32; 3],
        opts: LutApplyOptions,
    ) -> [f32; 3] {
        let src = [
            if rgb[0].is_finite() { rgb[0] } else { 0.0 },
            if rgb[1].is_finite() { rgb[1] } else { 0.0 },
            if rgb[2].is_finite() { rgb[2] } else { 0.0 },
        ];
        if opts.strength == 0.0 {
            return src;
        }
        let mapped = match opts.color_space {
            LutColorSpace::LinearSrgb => self.eval_rgb(src, opts.interpolation),
            LutColorSpace::Srgb => {
                let enc = [
                    linear_to_srgb_channel(src[0]),
                    linear_to_srgb_channel(src[1]),
                    linear_to_srgb_channel(src[2]),
                ];
                let out = self.eval_rgb(enc, opts.interpolation);
                [
                    clamp_finite(srgb_to_linear_channel(out[0])),
                    clamp_finite(srgb_to_linear_channel(out[1])),
                    clamp_finite(srgb_to_linear_channel(out[2])),
                ]
            }
        };
        if opts.strength == 1.0 {
            mapped
        } else {
            let s = opts.strength;
            [
                clamp_finite(lerp_convex(src[0], mapped[0], s)),
                clamp_finite(lerp_convex(src[1], mapped[1], s)),
                clamp_finite(lerp_convex(src[2], mapped[2], s)),
            ]
        }
    }

    /// Apply this shaped LUT in place to `rgba` in its native domain,
    /// preserving alpha bit-identically.
    pub fn apply_rgba_f32(&self, rgba: &mut [[f32; 4]], interp: ClutInterpolation) {
        for px in rgba.iter_mut() {
            let out = self.eval_rgb([px[0], px[1], px[2]], interp);
            px[0] = out[0];
            px[1] = out[1];
            px[2] = out[2];
        }
    }

    /// Convert losslessly into a [`CubeLut`] with zero resampling when every
    /// pre-LUT is a 2-point affine map `[lo, hi] -> [0.0, 1.0]` and the
    /// underlying table has unit domain.
    ///
    /// Returns [`ImgError::UnsupportedFeature`] for non-affine pre-LUTs; use
    /// [`Self::to_cube_lut`] or [`bake_lut_chain`] to resample them.
    pub fn try_into_cube_lut(mut self) -> ImgResult<CubeLut> {
        self.validate()?;
        if !self.table.is_unit_domain() || !self.prelut.iter().all(LutShaper1D::is_affine_unit) {
            return Err(ImgError::unsupported(
                "ShapedLut has a non-affine pre-LUT; use to_cube_lut or bake_lut_chain",
                None,
            ));
        }
        let (dmin, dmax) = self.input_domain();
        let (inv_span, unit_domain) = validate_domain(dmin, dmax)?;
        self.table.domain_min = dmin;
        self.table.domain_max = dmax;
        self.table.inv_span = inv_span;
        self.table.unit_domain = unit_domain;
        Ok(self.table)
    }

    /// Resample this shaped LUT (pre-LUTs + main table) into a uniform
    /// [`CubeLut`] of `size` per axis over [`Self::input_domain`] under `budget`.
    ///
    /// Accepts `MIN_CUBE_LUT_SIZE..=MAX_CUBE_1D_SIZE` for 1D tables and
    /// `MIN_BAKE_LUT_SIZE..=MAX_BAKE_LUT_SIZE` (`17..=65`) for 3D tables.
    pub fn to_cube_lut(&self, size: usize, budget: &ResourceBudget) -> ImgResult<CubeLut> {
        budget.validate()?;
        self.validate()?;
        let (dmin, dmax) = self.input_domain();
        match self.table.kind() {
            CubeLutKind::OneD => {
                let count = validate_lut_size(CubeLutKind::OneD, size, None)?;
                let (inv_span, unit_domain) = validate_domain(dmin, dmax)?;
                let mut entries = alloc_entries(count, 0, budget)?;
                let inv = 1.0 / ((size - 1) as f64);
                for i in 0..size {
                    let t = if i + 1 == size { 1.0 } else { (i as f64) * inv };
                    let rgb = [
                        sample_axis_f32(dmin[0], dmax[0], t),
                        sample_axis_f32(dmin[1], dmax[1], t),
                        sample_axis_f32(dmin[2], dmax[2], t),
                    ];
                    entries.push(self.eval_rgb(rgb, ClutInterpolation::Tetrahedral));
                }
                Ok(CubeLut {
                    kind: CubeLutKind::OneD,
                    size,
                    title: None,
                    color_space: self.table.color_space,
                    domain_min: dmin,
                    domain_max: dmax,
                    inv_span,
                    unit_domain,
                    entries,
                })
            }
            CubeLutKind::ThreeD => {
                let opts = LutBakeOptions {
                    size,
                    domain_min: dmin,
                    domain_max: dmax,
                    color_space: LutColorSpace::LinearSrgb,
                    clamp_output: false,
                };
                let mut baked = bake_lut_fn_with_options(&opts, budget, |rgb| {
                    self.eval_rgb(rgb, ClutInterpolation::Tetrahedral)
                })?;
                baked.color_space = self.table.color_space;
                Ok(baked)
            }
        }
    }
}

/// Bit-depth options for [`parse_3dl_lut_with_options`] and
/// [`parse_3dl_shaped_lut_with_options`].
///
/// When `None`, `output_bit_depth` uses the `Mesh <in_depth> <out_depth>`
/// header if present, and otherwise infers `8` (`<= 255`), `10` (`<= 1023`),
/// `12` (`<= 4095`), or `16` (`<= 65535`) from the maximum observed integer
/// sample (`input_bit_depth` applies the same rule to the final shaper knot).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Lut3dlOptions {
    /// Optional explicit input shaper bit depth in `8..=16`.
    pub input_bit_depth: Option<u8>,
    /// Optional explicit output sample bit depth in `8..=16`.
    pub output_bit_depth: Option<u8>,
}

impl Lut3dlOptions {
    /// Validate explicit bit-depth overrides.
    pub fn validate(&self) -> ImgResult<()> {
        if let Some(d) = self.input_bit_depth {
            validate_3dl_bit_depth(d, "input_bit_depth", None)?;
        }
        if let Some(d) = self.output_bit_depth {
            validate_3dl_bit_depth(d, "output_bit_depth", None)?;
        }
        Ok(())
    }
}

fn validate_3dl_bit_depth(depth: u8, label: &str, offset: Option<u64>) -> ImgResult<()> {
    if !(MIN_3DL_BIT_DEPTH..=MAX_3DL_BIT_DEPTH).contains(&depth) {
        return Err(ImgError::malformed_bounds(
            format!(".3dl {label} must lie in {MIN_3DL_BIT_DEPTH}..={MAX_3DL_BIT_DEPTH}"),
            offset,
            u64::from(MAX_3DL_BIT_DEPTH),
            u64::from(depth),
        ));
    }
    Ok(())
}

fn infer_3dl_bit_depth(max_val: u32, offset: Option<u64>) -> ImgResult<u8> {
    if max_val <= 255 {
        Ok(8)
    } else if max_val <= 1023 {
        Ok(10)
    } else if max_val <= 4095 {
        Ok(12)
    } else if max_val <= 65_535 {
        Ok(16)
    } else {
        Err(ImgError::malformed_bounds(
            ".3dl integer sample exceeds 16-bit maximum (65535)",
            offset,
            65_535,
            u64::from(max_val),
        ))
    }
}

struct LineCursor<'a> {
    text: &'a str,
    pos: usize,
    fmt: &'static str,
}

impl<'a> LineCursor<'a> {
    fn new(bytes: &'a [u8], fmt: &'static str, budget: &ResourceBudget) -> ImgResult<Self> {
        budget.validate()?;
        let len_u64 = bytes.len() as u64;
        if len_u64 > MAX_CUBE_LUT_BYTES {
            return Err(ImgError::malformed_bounds(
                format!("{fmt} LUT exceeds maximum byte size"),
                None,
                MAX_CUBE_LUT_BYTES,
                len_u64,
            ));
        }
        budget.check_bytes_read(len_u64)?;
        let text = core::str::from_utf8(bytes).map_err(|e| {
            ImgError::malformed(
                format!("{fmt} LUT is not valid UTF-8"),
                Some(e.valid_up_to() as u64),
            )
        })?;
        let pos = if text.starts_with('\u{feff}') { 3 } else { 0 };
        Ok(Self { text, pos, fmt })
    }

    fn next_raw_line(&mut self, max_len: usize) -> ImgResult<Option<(usize, &'a str)>> {
        let raw = self.text.as_bytes();
        if self.pos >= raw.len() {
            return Ok(None);
        }
        let start = self.pos;
        while self.pos < raw.len() && raw[self.pos] != b'\n' && raw[self.pos] != b'\r' {
            self.pos += 1;
        }
        let end = self.pos;
        if self.pos < raw.len() {
            if raw[self.pos] == b'\r' && raw.get(self.pos + 1) == Some(&b'\n') {
                self.pos += 2;
            } else {
                self.pos += 1;
            }
        }
        let len = end - start;
        if len > max_len {
            return Err(ImgError::malformed_bounds(
                format!("{} LUT line exceeds maximum length", self.fmt),
                Some(start as u64),
                max_len as u64,
                len as u64,
            ));
        }
        Ok(Some((start, &self.text[start..end])))
    }

    fn next_non_empty(&mut self, max_len: usize) -> ImgResult<Option<(usize, &'a str)>> {
        while let Some((start, raw_line)) = self.next_raw_line(max_len)? {
            let trimmed = trim_horiz_ws(raw_line);
            if !trimmed.is_empty() {
                return Ok(Some((start, trimmed)));
            }
        }
        Ok(None)
    }

    #[inline]
    fn remaining_from(&self, start: usize) -> u64 {
        self.text.len().saturating_sub(start) as u64
    }
}

fn parse_uint_token(tok: &str, fmt: &str, ctx: &str, offset: u64) -> ImgResult<usize> {
    if tok.is_empty() || !tok.bytes().all(|b| b.is_ascii_digit()) {
        return Err(ImgError::malformed(
            format!("{fmt} {ctx} must be an unsigned decimal integer"),
            Some(offset),
        ));
    }
    tok.parse::<usize>()
        .map_err(|_| ImgError::malformed(format!("{fmt} {ctx} integer overflow"), Some(offset)))
}

fn parse_finite_f32_fmt(tok: &str, fmt: &str, offset: u64) -> ImgResult<f32> {
    let v = tok.parse::<f32>().map_err(|_| {
        ImgError::malformed(
            format!("invalid floating-point token in {fmt} LUT"),
            Some(offset),
        )
    })?;
    if !v.is_finite() {
        return Err(ImgError::malformed(
            format!("non-finite (NaN/Inf) value in {fmt} LUT"),
            Some(offset),
        ));
    }
    Ok(v)
}

fn parse_rgb_triplet_fmt(s: &str, fmt: &str, offset: u64, ctx: &str) -> ImgResult<[f32; 3]> {
    let mut it = s.split([' ', '\t']).filter(|t| !t.is_empty());
    let (Some(a), Some(b), Some(c), None) = (it.next(), it.next(), it.next(), it.next()) else {
        return Err(ImgError::malformed(
            format!("{fmt} {ctx} requires exactly 3 numeric values"),
            Some(offset),
        ));
    };
    Ok([
        parse_finite_f32_fmt(a, fmt, offset)?,
        parse_finite_f32_fmt(b, fmt, offset)?,
        parse_finite_f32_fmt(c, fmt, offset)?,
    ])
}

fn parse_u16_triplet_3dl(s: &str, offset: u64, max_allowed: u32) -> ImgResult<[u32; 3]> {
    let mut it = s.split([' ', '\t']).filter(|t| !t.is_empty());
    let (Some(a), Some(b), Some(c), None) = (it.next(), it.next(), it.next(), it.next()) else {
        return Err(ImgError::malformed(
            ".3dl table row requires exactly 3 unsigned integers",
            Some(offset),
        ));
    };
    let mut out = [0u32; 3];
    for (dst, tok) in out.iter_mut().zip([a, b, c]) {
        let v = parse_uint_token(tok, ".3dl", "table sample", offset)?;
        if v > max_allowed as usize {
            return Err(ImgError::malformed_bounds(
                ".3dl table sample exceeds declared bit-depth maximum",
                Some(offset),
                u64::from(max_allowed),
                v as u64,
            ));
        }
        *dst = v as u32;
    }
    Ok(out)
}

fn alloc_f32_vec(
    count: usize,
    total_budget_bytes: u64,
    budget: &ResourceBudget,
) -> ImgResult<Vec<f32>> {
    budget.check_alloc_bytes(total_budget_bytes)?;
    let mut v = Vec::new();
    v.try_reserve_exact(count).map_err(|_| {
        ImgError::budget_exceeded(
            BudgetKind::LiveBytes,
            budget.max_live_bytes,
            total_budget_bytes,
        )
    })?;
    Ok(v)
}

fn check_min_triplet_bytes(expected: usize, rem: u64, fmt: &str, offset: u64) -> ImgResult<()> {
    // Each RGB row needs at least 5 bytes ("0 0 0") plus 1 newline separator.
    let min_bytes = (expected as u64).saturating_mul(6).saturating_sub(1);
    if rem < min_bytes {
        return Err(ImgError::malformed_bounds(
            format!("{fmt} LUT table data is truncated for declared grid size"),
            Some(offset),
            min_bytes,
            rem,
        ));
    }
    Ok(())
}

struct Parsed3dl {
    shaper: [u32; MAX_CUBE_3D_SIZE],
    size: usize,
    in_max: u32,
    is_uniform: bool,
    color_space: Option<LutColorSpace>,
    entries: Vec<[f32; 3]>,
    prelut_bytes: u64,
}

fn parse_3dl_inner(
    bytes: &[u8],
    opts: Lut3dlOptions,
    allow_non_uniform: bool,
    budget: &ResourceBudget,
) -> ImgResult<Parsed3dl> {
    opts.validate()?;
    let mut cur = LineCursor::new(bytes, ".3dl", budget)?;

    let mut seen_3dmesh = false;
    let mut mesh_spec: Option<(usize, u8)> = None;
    let mut color_space: Option<LutColorSpace> = None;
    let mut shaper = [0u32; MAX_CUBE_3D_SIZE];
    let mut shaper_len = 0usize;
    let mut in_max = 0u32;
    let mut is_uniform = true;
    let mut prelut_bytes = 0u64;
    let mut expected = 0usize;
    let mut entries: Vec<[f32; 3]> = Vec::new();
    let mut in_data = false;
    let mut rows_read = 0usize;
    let mut max_sample = 0u32;
    let mut explicit_out_depth = opts.output_bit_depth;

    while let Some((start, line)) = cur.next_non_empty(MAX_CUBE_LINE_BYTES)? {
        let offset = start as u64;
        if let Some(comment) = line.strip_prefix('#') {
            if !in_data
                && color_space.is_none()
                && let Some(tag) = trim_horiz_ws(comment).strip_prefix(COLOR_SPACE_COMMENT_PREFIX)
            {
                color_space = LutColorSpace::from_tag(tag);
            }
            continue;
        }

        if line == "3DMESH" {
            if shaper_len > 0 || seen_3dmesh || mesh_spec.is_some() {
                return Err(ImgError::malformed(
                    "duplicate or out-of-order .3dl 3DMESH header",
                    Some(offset),
                ));
            }
            seen_3dmesh = true;
            continue;
        }

        let first = line.as_bytes()[0];
        if first.is_ascii_alphabetic() {
            if shaper_len > 0 {
                return Err(ImgError::malformed(
                    ".3dl keyword encountered after shaper line",
                    Some(offset),
                ));
            }
            let (kw, rest) = match line.find([' ', '\t']) {
                Some(i) => (&line[..i], &line[i + 1..]),
                None => (line, ""),
            };
            if kw != "Mesh" {
                return Err(ImgError::malformed(
                    format!("unknown .3dl keyword '{}'", preview_token(kw)),
                    Some(offset),
                ));
            }
            if mesh_spec.is_some() {
                return Err(ImgError::malformed(
                    "duplicate .3dl Mesh header",
                    Some(offset),
                ));
            }
            let mut it = rest.split([' ', '\t']).filter(|t| !t.is_empty());
            let (Some(in_tok), Some(out_tok), None) = (it.next(), it.next(), it.next()) else {
                return Err(ImgError::malformed(
                    ".3dl Mesh header requires exactly 2 integers (in_depth out_depth)",
                    Some(offset),
                ));
            };
            let in_exp = parse_uint_token(in_tok, ".3dl", "Mesh in_depth", offset)?;
            if in_exp > 6 {
                return Err(ImgError::malformed_bounds(
                    ".3dl Mesh in_depth yields grid size exceeding MAX_CUBE_3D_SIZE",
                    Some(offset),
                    6,
                    in_exp as u64,
                ));
            }
            let out_raw = parse_uint_token(out_tok, ".3dl", "Mesh out_depth", offset)?;
            let out_depth = u8::try_from(out_raw).map_err(|_| {
                ImgError::malformed_bounds(
                    ".3dl Mesh out_depth exceeds maximum",
                    Some(offset),
                    u64::from(MAX_3DL_BIT_DEPTH),
                    out_raw as u64,
                )
            })?;
            validate_3dl_bit_depth(out_depth, "Mesh out_depth", Some(offset))?;
            if let Some(opt_d) = opts.output_bit_depth
                && opt_d != out_depth
            {
                return Err(ImgError::malformed(
                    format!(
                        ".3dl Mesh out_depth ({out_depth}) conflicts with Lut3dlOptions.output_bit_depth ({opt_d})"
                    ),
                    Some(offset),
                ));
            }
            explicit_out_depth = Some(out_depth);
            let mesh_n = (1usize << in_exp) + 1;
            mesh_spec = Some((mesh_n, out_depth));
            continue;
        }

        if shaper_len == 0 {
            if seen_3dmesh && mesh_spec.is_none() {
                return Err(ImgError::malformed(
                    ".3dl 3DMESH header must be followed by Mesh <in_depth> <out_depth>",
                    Some(offset),
                ));
            }
            for tok in line.split([' ', '\t']).filter(|t| !t.is_empty()) {
                if shaper_len >= MAX_CUBE_3D_SIZE {
                    return Err(ImgError::malformed_bounds(
                        ".3dl shaper grid size exceeds MAX_CUBE_3D_SIZE",
                        Some(offset),
                        MAX_CUBE_3D_SIZE as u64,
                        (shaper_len as u64) + 1,
                    ));
                }
                let v = parse_uint_token(tok, ".3dl", "shaper knot", offset)?;
                if v > 65_535 {
                    return Err(ImgError::malformed_bounds(
                        ".3dl shaper knot exceeds 16-bit maximum (65535)",
                        Some(offset),
                        65_535,
                        v as u64,
                    ));
                }
                let vu = v as u32;
                if shaper_len > 0 && vu <= shaper[shaper_len - 1] {
                    return Err(ImgError::malformed(
                        format!(
                            ".3dl shaper knots must be strictly increasing at index {shaper_len}"
                        ),
                        Some(offset),
                    ));
                }
                shaper[shaper_len] = vu;
                shaper_len += 1;
            }
            if shaper_len < MIN_CUBE_LUT_SIZE {
                return Err(ImgError::malformed_bounds(
                    ".3dl shaper must contain at least 2 knots",
                    Some(offset),
                    MIN_CUBE_LUT_SIZE as u64,
                    shaper_len as u64,
                ));
            }
            if let Some((mesh_n, _)) = mesh_spec
                && shaper_len != mesh_n
            {
                return Err(ImgError::malformed_bounds(
                    ".3dl shaper knot count does not match Mesh header",
                    Some(offset),
                    mesh_n as u64,
                    shaper_len as u64,
                ));
            }
            let s_last = shaper[shaper_len - 1];
            let in_bits = match opts.input_bit_depth {
                Some(d) => {
                    let cap = (1u32 << d) - 1;
                    if s_last > cap {
                        return Err(ImgError::malformed_bounds(
                            ".3dl shaper knot exceeds declared input_bit_depth maximum",
                            Some(offset),
                            u64::from(cap),
                            u64::from(s_last),
                        ));
                    }
                    d
                }
                None => infer_3dl_bit_depth(s_last, Some(offset))?,
            };
            in_max = (1u32 << in_bits) - 1;

            // Standard integer-quantized uniform grids (e.g. `0 64 128 ... 960 1023`)
            // stay within 1 code value of exact linear spacing.
            let s0 = f64::from(shaper[0]);
            let span = f64::from(s_last) - s0;
            let denom = (shaper_len - 1) as f64;
            is_uniform = shaper[..shaper_len]
                .iter()
                .enumerate()
                .all(|(i, &s)| (f64::from(s) - (s0 + (i as f64) * span / denom)).abs() <= 1.0);
            if !is_uniform && !allow_non_uniform {
                return Err(ImgError::unsupported(
                    ".3dl has a non-uniform input shaper; use parse_3dl_shaped_lut",
                    Some(offset),
                ));
            }
            if allow_non_uniform {
                let knots = if is_uniform { 2usize } else { shaper_len };
                prelut_bytes = (knots as u64)
                    .saturating_mul(6)
                    .saturating_mul(core::mem::size_of::<f32>() as u64);
            }
            expected = validate_lut_size(CubeLutKind::ThreeD, shaper_len, Some(offset))?;
            let tbl = checked_table_bytes(expected)?;
            budget.check_alloc_bytes(tbl.saturating_add(prelut_bytes))?;
            continue;
        }

        if !in_data {
            check_min_triplet_bytes(expected, cur.remaining_from(start), ".3dl", offset)?;
            entries = alloc_entries(expected, prelut_bytes, budget)?;
            entries.resize(expected, [0.0; 3]);
            in_data = true;
        }
        if rows_read >= expected {
            return Err(ImgError::malformed_bounds(
                ".3dl LUT contains more table rows than declared",
                Some(offset),
                expected as u64,
                (rows_read as u64) + 1,
            ));
        }
        let max_allowed = explicit_out_depth.map_or(65_535u32, |d| (1u32 << d) - 1);
        let [rv, gv, bv] = parse_u16_triplet_3dl(line, offset, max_allowed)?;
        max_sample = max_sample.max(rv).max(gv).max(bv);

        // `.3dl` stores rows blue-fastest, green-middle, red-slowest; transpose
        // directly into `.cube` order (red-fastest, green-middle, blue-slowest).
        let n = shaper_len;
        let b = rows_read % n;
        let rg = rows_read / n;
        let g = rg % n;
        let r = rg / n;
        entries[r + n * (g + n * b)] = [rv as f32, gv as f32, bv as f32];
        rows_read += 1;
    }

    if shaper_len == 0 {
        return Err(ImgError::malformed(
            ".3dl LUT missing shaper grid line",
            None,
        ));
    }
    if rows_read != expected {
        return Err(ImgError::malformed_bounds(
            ".3dl LUT contains fewer table rows than declared",
            Some(cur.text.len() as u64),
            expected as u64,
            rows_read as u64,
        ));
    }

    let out_bits = match explicit_out_depth {
        Some(d) => d,
        None => infer_3dl_bit_depth(max_sample, None)?,
    };
    let out_max = f64::from((1u32 << out_bits) - 1);
    for row in &mut entries {
        row[0] = (f64::from(row[0]) / out_max) as f32;
        row[1] = (f64::from(row[1]) / out_max) as f32;
        row[2] = (f64::from(row[2]) / out_max) as f32;
    }

    Ok(Parsed3dl {
        shaper,
        size: shaper_len,
        in_max,
        is_uniform,
        color_space,
        entries,
        prelut_bytes,
    })
}

/// Parse a uniform-shaper Autodesk `.3dl` 3D LUT from UTF-8 bytes under `budget`.
///
/// Transposes `.3dl` blue-fastest row order into [`CubeLut`] red-fastest order,
/// supports optional `3DMESH` / `Mesh <in_depth> <out_depth>` headers, and
/// fails closed with [`ImgError::UnsupportedFeature`] on non-uniform input
/// shapers (use [`parse_3dl_shaped_lut`] to preserve them losslessly).
pub fn parse_3dl_lut(bytes: &[u8], budget: &ResourceBudget) -> ImgResult<CubeLut> {
    parse_3dl_lut_with_options(bytes, Lut3dlOptions::default(), budget)
}

/// Parse a uniform-shaper Autodesk `.3dl` 3D LUT with explicit bit-depth
/// options under `budget`.
pub fn parse_3dl_lut_with_options(
    bytes: &[u8],
    opts: Lut3dlOptions,
    budget: &ResourceBudget,
) -> ImgResult<CubeLut> {
    let parsed = parse_3dl_inner(bytes, opts, false, budget)?;
    let in_scale = f64::from(parsed.in_max);
    let lo = (f64::from(parsed.shaper[0]) / in_scale) as f32;
    let hi = (f64::from(parsed.shaper[parsed.size - 1]) / in_scale) as f32;
    let dmin = [lo; 3];
    let dmax = [hi; 3];
    let (inv_span, unit_domain) = validate_domain(dmin, dmax)?;
    Ok(CubeLut {
        kind: CubeLutKind::ThreeD,
        size: parsed.size,
        title: None,
        color_space: parsed.color_space,
        domain_min: dmin,
        domain_max: dmax,
        inv_span,
        unit_domain,
        entries: parsed.entries,
    })
}

/// Parse an Autodesk `.3dl` 3D LUT into a [`ShapedLut`], preserving
/// non-uniform input shapers losslessly under `budget`.
pub fn parse_3dl_shaped_lut(bytes: &[u8], budget: &ResourceBudget) -> ImgResult<ShapedLut> {
    parse_3dl_shaped_lut_with_options(bytes, Lut3dlOptions::default(), budget)
}

/// Parse an Autodesk `.3dl` 3D LUT into a [`ShapedLut`] with explicit bit-depth
/// options under `budget`.
pub fn parse_3dl_shaped_lut_with_options(
    bytes: &[u8],
    opts: Lut3dlOptions,
    budget: &ResourceBudget,
) -> ImgResult<ShapedLut> {
    let parsed = parse_3dl_inner(bytes, opts, true, budget)?;
    let total_bytes =
        checked_table_bytes(parsed.entries.len())?.saturating_add(parsed.prelut_bytes);
    let in_scale = f64::from(parsed.in_max);
    let build_shaper = || -> ImgResult<LutShaper1D> {
        if parsed.is_uniform {
            let mut inputs = alloc_f32_vec(2, total_bytes, budget)?;
            let mut outputs = alloc_f32_vec(2, total_bytes, budget)?;
            inputs.push((f64::from(parsed.shaper[0]) / in_scale) as f32);
            inputs.push((f64::from(parsed.shaper[parsed.size - 1]) / in_scale) as f32);
            outputs.push(0.0);
            outputs.push(1.0);
            Ok(LutShaper1D { inputs, outputs })
        } else {
            let n = parsed.size;
            let mut inputs = alloc_f32_vec(n, total_bytes, budget)?;
            let mut outputs = alloc_f32_vec(n, total_bytes, budget)?;
            let denom = (n - 1) as f64;
            for (i, &s) in parsed.shaper[..n].iter().enumerate() {
                inputs.push((f64::from(s) / in_scale) as f32);
                outputs.push(((i as f64) / denom) as f32);
            }
            Ok(LutShaper1D { inputs, outputs })
        }
    };
    let prelut = [build_shaper()?, build_shaper()?, build_shaper()?];
    let table = CubeLut {
        kind: CubeLutKind::ThreeD,
        size: parsed.size,
        title: None,
        color_space: parsed.color_space,
        domain_min: [0.0; 3],
        domain_max: [1.0; 3],
        inv_span: [1.0; 3],
        unit_domain: true,
        entries: parsed.entries,
    };
    Ok(ShapedLut {
        prelut,
        table,
        metadata: Vec::new(),
    })
}

fn parse_csp_prelut_channel(
    cur: &mut LineCursor<'_>,
    count_line: (usize, &str),
    channel: usize,
    alloc_bytes: &mut u64,
    budget: &ResourceBudget,
) -> ImgResult<LutShaper1D> {
    let (c_start, c_text) = count_line;
    let c_off = c_start as u64;
    let mut it = c_text.split([' ', '\t']).filter(|t| !t.is_empty());
    let (Some(tok), None) = (it.next(), it.next()) else {
        return Err(ImgError::malformed(
            format!(".csp pre-LUT channel {channel} count must be a single integer"),
            Some(c_off),
        ));
    };
    let count = parse_uint_token(tok, ".csp", "pre-LUT count", c_off)?;
    if count < MIN_CUBE_LUT_SIZE {
        return Err(ImgError::malformed_bounds(
            format!(".csp pre-LUT channel {channel} must have at least 2 knots"),
            Some(c_off),
            MIN_CUBE_LUT_SIZE as u64,
            count as u64,
        ));
    }
    if count > MAX_CSP_PRELUT_SIZE {
        return Err(ImgError::malformed_bounds(
            format!(".csp pre-LUT channel {channel} exceeds MAX_CSP_PRELUT_SIZE"),
            Some(c_off),
            MAX_CSP_PRELUT_SIZE as u64,
            count as u64,
        ));
    }
    let ch_bytes = (count as u64)
        .checked_mul(2 * core::mem::size_of::<f32>() as u64)
        .ok_or_else(|| ImgError::overflow("csp_prelut_bytes", Some(count as u64), None))?;
    let next_total = alloc_bytes
        .checked_add(ch_bytes)
        .ok_or_else(|| ImgError::overflow("csp_alloc_bytes", Some(*alloc_bytes), None))?;
    budget.check_alloc_bytes(next_total)?;

    let min_row_bytes = (count as u64).saturating_mul(2).saturating_sub(1);
    let Some((in_start, in_line)) = cur.next_non_empty(MAX_CSP_PRELUT_LINE_BYTES)? else {
        return Err(ImgError::malformed(
            format!(".csp pre-LUT channel {channel} missing input knots line"),
            Some(cur.text.len() as u64),
        ));
    };
    if (in_line.len() as u64) < min_row_bytes {
        return Err(ImgError::malformed_bounds(
            format!(".csp pre-LUT channel {channel} input knots line is truncated"),
            Some(in_start as u64),
            min_row_bytes,
            in_line.len() as u64,
        ));
    }
    let Some((out_start, out_line)) = cur.next_non_empty(MAX_CSP_PRELUT_LINE_BYTES)? else {
        return Err(ImgError::malformed(
            format!(".csp pre-LUT channel {channel} missing output knots line"),
            Some(cur.text.len() as u64),
        ));
    };
    if (out_line.len() as u64) < min_row_bytes {
        return Err(ImgError::malformed_bounds(
            format!(".csp pre-LUT channel {channel} output knots line is truncated"),
            Some(out_start as u64),
            min_row_bytes,
            out_line.len() as u64,
        ));
    }

    let mut inputs = alloc_f32_vec(count, next_total, budget)?;
    for tok in in_line.split([' ', '\t']).filter(|t| !t.is_empty()) {
        if inputs.len() >= count {
            return Err(ImgError::malformed_bounds(
                format!(".csp pre-LUT channel {channel} has too many input knots"),
                Some(in_start as u64),
                count as u64,
                (inputs.len() as u64) + 1,
            ));
        }
        let v = parse_finite_f32_fmt(tok, ".csp", in_start as u64)?;
        if let Some(&prev) = inputs.last()
            && v <= prev
        {
            return Err(ImgError::malformed(
                format!(
                    ".csp pre-LUT channel {channel} inputs must be strictly increasing at index {}",
                    inputs.len()
                ),
                Some(in_start as u64),
            ));
        }
        inputs.push(v);
    }
    if inputs.len() != count {
        return Err(ImgError::malformed_bounds(
            format!(".csp pre-LUT channel {channel} has too few input knots"),
            Some(in_start as u64),
            count as u64,
            inputs.len() as u64,
        ));
    }

    let mut outputs = alloc_f32_vec(count, next_total, budget)?;
    for tok in out_line.split([' ', '\t']).filter(|t| !t.is_empty()) {
        if outputs.len() >= count {
            return Err(ImgError::malformed_bounds(
                format!(".csp pre-LUT channel {channel} has too many output knots"),
                Some(out_start as u64),
                count as u64,
                (outputs.len() as u64) + 1,
            ));
        }
        outputs.push(parse_finite_f32_fmt(tok, ".csp", out_start as u64)?);
    }
    if outputs.len() != count {
        return Err(ImgError::malformed_bounds(
            format!(".csp pre-LUT channel {channel} has too few output knots"),
            Some(out_start as u64),
            count as u64,
            outputs.len() as u64,
        ));
    }

    *alloc_bytes = next_total;
    Ok(LutShaper1D { inputs, outputs })
}

/// Parse a CineSpace `CSPLUTV100` (`.csp`) 1D or 3D LUT from UTF-8 bytes under
/// `budget`.
///
/// Validates the `CSPLUTV100` magic, `1D`/`3D` type tag, optional bounded
/// `BEGIN METADATA` .. `END METADATA` block, three per-channel 1D pre-LUTs,
/// table dimensions, and exact red-fastest RGB table rows. Non-cubic 3D
/// dimensions fail closed with [`ImgError::UnsupportedFeature`].
pub fn parse_csp_lut(bytes: &[u8], budget: &ResourceBudget) -> ImgResult<ShapedLut> {
    let mut cur = LineCursor::new(bytes, ".csp", budget)?;

    let Some((m_start, magic)) = cur.next_non_empty(MAX_CUBE_LINE_BYTES)? else {
        return Err(ImgError::malformed(
            ".csp LUT missing CSPLUTV100 header",
            None,
        ));
    };
    if magic != "CSPLUTV100" {
        return Err(ImgError::malformed(
            format!(
                ".csp LUT expected CSPLUTV100 header, found '{}'",
                preview_token(magic)
            ),
            Some(m_start as u64),
        ));
    }

    let Some((k_start, kind_line)) = cur.next_non_empty(MAX_CUBE_LINE_BYTES)? else {
        return Err(ImgError::malformed(
            ".csp LUT missing 1D/3D kind header",
            Some(cur.text.len() as u64),
        ));
    };
    let kind = match kind_line {
        "1D" => CubeLutKind::OneD,
        "3D" => CubeLutKind::ThreeD,
        other => {
            return Err(ImgError::malformed(
                format!(
                    ".csp LUT expected '1D' or '3D', found '{}'",
                    preview_token(other)
                ),
                Some(k_start as u64),
            ));
        }
    };

    let mut metadata: Vec<String> = Vec::new();
    let mut alloc_bytes = 0u64;
    let Some(mut next_line) = cur.next_non_empty(MAX_CUBE_LINE_BYTES)? else {
        return Err(ImgError::malformed(
            ".csp LUT missing pre-LUT section",
            Some(cur.text.len() as u64),
        ));
    };

    if next_line.1 == "BEGIN METADATA" {
        let meta_start_off = next_line.0 as u64;
        let saved_pos = cur.pos;
        let slot_bytes = core::mem::size_of::<String>() as u64;
        let mut meta_count = 0usize;
        let mut meta_bytes = 0u64;
        let mut closed = false;
        while let Some((l_start, raw_line)) = cur.next_raw_line(MAX_CUBE_LINE_BYTES)? {
            if trim_horiz_ws(raw_line) == "END METADATA" {
                closed = true;
                break;
            }
            meta_bytes = meta_bytes
                .saturating_add(slot_bytes)
                .saturating_add(raw_line.len() as u64);
            if meta_bytes > MAX_CSP_METADATA_BYTES {
                return Err(ImgError::malformed_bounds(
                    ".csp metadata block exceeds MAX_CSP_METADATA_BYTES",
                    Some(l_start as u64),
                    MAX_CSP_METADATA_BYTES,
                    meta_bytes,
                ));
            }
            meta_count += 1;
        }
        if !closed {
            return Err(ImgError::malformed(
                ".csp BEGIN METADATA block missing END METADATA",
                Some(meta_start_off),
            ));
        }
        budget.check_alloc_bytes(meta_bytes)?;
        metadata.try_reserve_exact(meta_count).map_err(|_| {
            ImgError::budget_exceeded(BudgetKind::LiveBytes, budget.max_live_bytes, meta_bytes)
        })?;
        cur.pos = saved_pos;
        while let Some((_, raw_line)) = cur.next_raw_line(MAX_CUBE_LINE_BYTES)? {
            if trim_horiz_ws(raw_line) == "END METADATA" {
                break;
            }
            let mut owned = String::new();
            owned.try_reserve_exact(raw_line.len()).map_err(|_| {
                ImgError::budget_exceeded(BudgetKind::LiveBytes, budget.max_live_bytes, meta_bytes)
            })?;
            owned.push_str(raw_line);
            metadata.push(owned);
        }
        alloc_bytes = meta_bytes;
        next_line = cur.next_non_empty(MAX_CUBE_LINE_BYTES)?.ok_or_else(|| {
            ImgError::malformed(
                ".csp LUT missing pre-LUT section after metadata",
                Some(cur.text.len() as u64),
            )
        })?;
        if next_line.1 == "BEGIN METADATA" {
            return Err(ImgError::malformed(
                "duplicate .csp BEGIN METADATA block",
                Some(next_line.0 as u64),
            ));
        }
    }

    let p0 = parse_csp_prelut_channel(&mut cur, next_line, 0, &mut alloc_bytes, budget)?;
    let l1 = cur.next_non_empty(MAX_CUBE_LINE_BYTES)?.ok_or_else(|| {
        ImgError::malformed(
            ".csp LUT missing pre-LUT channel 1",
            Some(cur.text.len() as u64),
        )
    })?;
    let p1 = parse_csp_prelut_channel(&mut cur, l1, 1, &mut alloc_bytes, budget)?;
    let l2 = cur.next_non_empty(MAX_CUBE_LINE_BYTES)?.ok_or_else(|| {
        ImgError::malformed(
            ".csp LUT missing pre-LUT channel 2",
            Some(cur.text.len() as u64),
        )
    })?;
    let p2 = parse_csp_prelut_channel(&mut cur, l2, 2, &mut alloc_bytes, budget)?;

    let Some((d_start, dim_line)) = cur.next_non_empty(MAX_CUBE_LINE_BYTES)? else {
        return Err(ImgError::malformed(
            ".csp LUT missing table dimensions line",
            Some(cur.text.len() as u64),
        ));
    };
    let d_off = d_start as u64;
    let (size, expected) = match kind {
        CubeLutKind::OneD => {
            let mut it = dim_line.split([' ', '\t']).filter(|t| !t.is_empty());
            let (Some(tok), None) = (it.next(), it.next()) else {
                return Err(ImgError::malformed(
                    ".csp 1D table dimensions require a single integer",
                    Some(d_off),
                ));
            };
            let n = parse_uint_token(tok, ".csp", "1D table size", d_off)?;
            let exp = validate_lut_size(CubeLutKind::OneD, n, Some(d_off))?;
            (n, exp)
        }
        CubeLutKind::ThreeD => {
            let mut it = dim_line.split([' ', '\t']).filter(|t| !t.is_empty());
            let (Some(tx), Some(ty), Some(tz), None) = (it.next(), it.next(), it.next(), it.next())
            else {
                return Err(ImgError::malformed(
                    ".csp 3D table dimensions require exactly 3 integers",
                    Some(d_off),
                ));
            };
            let nx = parse_uint_token(tx, ".csp", "3D table size X", d_off)?;
            let ny = parse_uint_token(ty, ".csp", "3D table size Y", d_off)?;
            let nz = parse_uint_token(tz, ".csp", "3D table size Z", d_off)?;
            let exp = validate_lut_size(CubeLutKind::ThreeD, nx, Some(d_off))?;
            let _ = validate_lut_size(CubeLutKind::ThreeD, ny, Some(d_off))?;
            let _ = validate_lut_size(CubeLutKind::ThreeD, nz, Some(d_off))?;
            if nx != ny || ny != nz {
                return Err(ImgError::unsupported(
                    format!("non-cubic .csp 3D LUT dimensions ({nx}x{ny}x{nz}) are not supported"),
                    Some(d_off),
                ));
            }
            (nx, exp)
        }
    };

    let tbl_bytes = checked_table_bytes(expected)?;
    budget.check_alloc_bytes(tbl_bytes.saturating_add(alloc_bytes))?;

    let mut entries: Vec<[f32; 3]> = Vec::new();
    let mut in_data = false;
    while let Some((start, line)) = cur.next_non_empty(MAX_CUBE_LINE_BYTES)? {
        let offset = start as u64;
        if !in_data {
            check_min_triplet_bytes(expected, cur.remaining_from(start), ".csp", offset)?;
            entries = alloc_entries(expected, alloc_bytes, budget)?;
            in_data = true;
        }
        if entries.len() >= expected {
            return Err(ImgError::malformed_bounds(
                ".csp LUT contains more table rows than declared",
                Some(offset),
                expected as u64,
                (entries.len() as u64) + 1,
            ));
        }
        entries.push(parse_rgb_triplet_fmt(line, ".csp", offset, "table row")?);
    }
    if entries.len() != expected {
        return Err(ImgError::malformed_bounds(
            ".csp LUT contains fewer table rows than declared",
            Some(cur.text.len() as u64),
            expected as u64,
            entries.len() as u64,
        ));
    }

    let table = CubeLut {
        kind,
        size,
        title: None,
        color_space: None,
        domain_min: [0.0; 3],
        domain_max: [1.0; 3],
        inv_span: [1.0; 3],
        unit_domain: true,
        entries,
    };
    Ok(ShapedLut {
        prelut: [p0, p1, p2],
        table,
        metadata,
    })
}

/// One composable pointwise stage accepted by [`validate_lut_chain`] and
/// [`bake_lut_chain`].
#[derive(Debug, Clone, Copy)]
pub enum LutChainStage<'a> {
    /// Exposure offset in EV stops (linear gain `2^ev`).
    Exposure {
        /// Exposure value in stops.
        ev: f32,
    },
    /// Row-major 3×3 RGB color matrix.
    Matrix3x3([[f32; 3]; 3]),
    /// Smooth 3-zone + global lift/gamma/gain/offset grade.
    ZoneGrade(&'a crate::grade::ZoneGrade),
    /// 8-sector OKLCh raised-cosine hue/saturation/lightness adjustment.
    HueBandAdjust(&'a crate::grade::HueBandAdjust),
    /// Monotonic 1D tone curve applied to all three RGB channels in its own
    /// [`LutColorSpace`].
    ToneCurve(&'a crate::color_match::ToneCurve1D),
    /// Uniform 1D LUT over `[0, 1]` applied to all three RGB channels via
    /// FMA-free convex linear interpolation.
    Lut1D(&'a crate::point::Lut1D),
    /// Master + per-channel 1D curves.
    ChannelCurves(&'a crate::grade::ChannelCurves),
    /// 1D or 3D [`CubeLut`] with explicit application options.
    CubeLut {
        /// Referenced 1D or 3D LUT.
        lut: &'a CubeLut,
        /// Interpolation, color space, and blend strength.
        options: LutApplyOptions,
    },
    /// 1D or 3D [`ShapedLut`] (`.csp` or non-uniform `.3dl`) with explicit
    /// application options.
    ShapedLut {
        /// Referenced shaped LUT.
        lut: &'a ShapedLut,
        /// Interpolation, color space, and blend strength.
        options: LutApplyOptions,
    },
}

impl LutChainStage<'_> {
    /// Validate this single stage.
    pub fn validate(&self) -> ImgResult<()> {
        match self {
            Self::Exposure { ev } => crate::point::validate_exposure(*ev),
            Self::Matrix3x3(m) => crate::point::validate_color_matrix_3x3(m),
            Self::ZoneGrade(z) => z.validate(),
            Self::HueBandAdjust(h) => h.validate(),
            Self::ToneCurve(c) => c.validate(),
            Self::Lut1D(l) => {
                crate::point::validate_lut1d(&l.table)?;
                if l.table.len() > MAX_CUBE_1D_SIZE {
                    return Err(ImgError::malformed_bounds(
                        "LutChainStage::Lut1D exceeds MAX_CUBE_1D_SIZE",
                        None,
                        MAX_CUBE_1D_SIZE as u64,
                        l.table.len() as u64,
                    ));
                }
                Ok(())
            }
            Self::ChannelCurves(cc) => cc.validate(),
            Self::CubeLut { lut, options } => {
                options.validate()?;
                lut.validate()
            }
            Self::ShapedLut { lut, options } => {
                options.validate()?;
                lut.validate()
            }
        }
    }
}

/// Options controlling [`bake_lut_chain_with_options`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LutBakeOptions {
    /// Output 3D grid size per axis in `MIN_BAKE_LUT_SIZE..=MAX_BAKE_LUT_SIZE`
    /// (`17..=65`, default `65`).
    pub size: usize,
    /// Lower input domain bound of the baked 3D LUT (default `[0.0; 3]`).
    pub domain_min: [f32; 3],
    /// Upper input domain bound of the baked 3D LUT (default `[1.0; 3]`).
    pub domain_max: [f32; 3],
    /// Encoding of the baked LUT's lattice (default [`LutColorSpace::LinearSrgb`]).
    /// When [`LutColorSpace::Srgb`], lattice coordinates are decoded to linear
    /// sRGB before evaluating the chain and re-encoded to sRGB afterward.
    pub color_space: LutColorSpace,
    /// When `true`, clamp baked output samples to `[0.0, 1.0]` (default `false`,
    /// preserving finite HDR and wide-gamut outputs).
    pub clamp_output: bool,
}

impl Default for LutBakeOptions {
    fn default() -> Self {
        Self {
            size: DEFAULT_BAKE_LUT_SIZE,
            domain_min: [0.0; 3],
            domain_max: [1.0; 3],
            color_space: LutColorSpace::LinearSrgb,
            clamp_output: false,
        }
    }
}

impl LutBakeOptions {
    /// Validate grid size (`17..=65`) and input domain bounds.
    pub fn validate(&self) -> ImgResult<()> {
        if !(MIN_BAKE_LUT_SIZE..=MAX_BAKE_LUT_SIZE).contains(&self.size) {
            return Err(ImgError::malformed_bounds(
                format!("baked 3D LUT size must lie in {MIN_BAKE_LUT_SIZE}..={MAX_BAKE_LUT_SIZE}"),
                None,
                MAX_BAKE_LUT_SIZE as u64,
                self.size as u64,
            ));
        }
        let _ = validate_domain(self.domain_min, self.domain_max)?;
        Ok(())
    }
}

/// Validate a sequence of [`LutChainStage`]s (`0..=MAX_LUT_CHAIN_STAGES`).
pub fn validate_lut_chain(stages: &[LutChainStage<'_>]) -> ImgResult<()> {
    if stages.len() > MAX_LUT_CHAIN_STAGES {
        return Err(ImgError::malformed_bounds(
            "LUT chain exceeds MAX_LUT_CHAIN_STAGES",
            None,
            MAX_LUT_CHAIN_STAGES as u64,
            stages.len() as u64,
        ));
    }
    for stage in stages {
        stage.validate()?;
    }
    Ok(())
}

#[inline(always)]
fn sample_axis_f32(lo: f32, hi: f32, t: f64) -> f32 {
    if t <= 0.0 {
        lo
    } else if t >= 1.0 {
        hi
    } else {
        clamp_finite((f64::from(lo) * (1.0 - t) + f64::from(hi) * t) as f32)
    }
}

pub(crate) fn bake_lut_fn_with_options<F>(
    opts: &LutBakeOptions,
    budget: &ResourceBudget,
    eval_linear: F,
) -> ImgResult<CubeLut>
where
    F: Fn([f32; 3]) -> [f32; 3],
{
    budget.validate()?;
    opts.validate()?;
    let (inv_span, unit_domain) = validate_domain(opts.domain_min, opts.domain_max)?;
    let size = opts.size;
    let count = validate_lut_size(CubeLutKind::ThreeD, size, None)?;
    let mut entries = alloc_entries(count, 0, budget)?;
    let inv = 1.0 / ((size - 1) as f64);

    let mut axis = [[0.0f32; MAX_BAKE_LUT_SIZE]; 3];
    for i in 0..size {
        let t = if i + 1 == size { 1.0 } else { (i as f64) * inv };
        for (c, ax) in axis.iter_mut().enumerate() {
            ax[i] = sample_axis_f32(opts.domain_min[c], opts.domain_max[c], t);
        }
    }

    for &bf in &axis[2][..size] {
        for &gf in &axis[1][..size] {
            for &rf in &axis[0][..size] {
                let lin_in = match opts.color_space {
                    LutColorSpace::LinearSrgb => [rf, gf, bf],
                    LutColorSpace::Srgb => [
                        clamp_finite(srgb_to_linear_channel(rf)),
                        clamp_finite(srgb_to_linear_channel(gf)),
                        clamp_finite(srgb_to_linear_channel(bf)),
                    ],
                };
                let lin_out = eval_linear(lin_in);
                let mut out = match opts.color_space {
                    LutColorSpace::LinearSrgb => [
                        clamp_finite(lin_out[0]),
                        clamp_finite(lin_out[1]),
                        clamp_finite(lin_out[2]),
                    ],
                    LutColorSpace::Srgb => [
                        clamp_finite(linear_to_srgb_channel(lin_out[0])),
                        clamp_finite(linear_to_srgb_channel(lin_out[1])),
                        clamp_finite(linear_to_srgb_channel(lin_out[2])),
                    ],
                };
                if opts.clamp_output {
                    out = [
                        out[0].clamp(0.0, 1.0),
                        out[1].clamp(0.0, 1.0),
                        out[2].clamp(0.0, 1.0),
                    ];
                }
                entries.push(out);
            }
        }
    }

    Ok(CubeLut {
        kind: CubeLutKind::ThreeD,
        size,
        title: None,
        color_space: Some(opts.color_space),
        domain_min: opts.domain_min,
        domain_max: opts.domain_max,
        inv_span,
        unit_domain,
        entries,
    })
}

/// Compose a sequence of [`LutChainStage`]s into a single `size^3` (`17..=65`)
/// 3D [`CubeLut`] over `[0, 1]^3` in linear sRGB under `budget`.
///
/// An empty `stages` slice bakes an identity 3D [`CubeLut`].
pub fn bake_lut_chain(
    stages: &[LutChainStage<'_>],
    size: usize,
    budget: &ResourceBudget,
) -> ImgResult<CubeLut> {
    let opts = LutBakeOptions {
        size,
        ..LutBakeOptions::default()
    };
    bake_lut_chain_with_options(stages, &opts, budget)
}

#[derive(Clone, Copy)]
enum CompiledBakeStage<'a> {
    Gain(f32),
    Matrix([[f32; 3]; 3]),
    Zones(crate::grade::PreparedZoneGrade),
    HueBands(crate::grade::PreparedHueBands),
    ToneCurve(&'a crate::color_match::ToneCurve1D),
    Lut1D(&'a [f32]),
    ChannelCurves(&'a crate::grade::ChannelCurves),
    Cube(&'a CubeLut, LutApplyOptions),
    Shaped(&'a ShapedLut, LutApplyOptions),
}

/// Compose a sequence of [`LutChainStage`]s into a single 3D [`CubeLut`] using
/// `opts` under `budget`.
pub fn bake_lut_chain_with_options(
    stages: &[LutChainStage<'_>],
    opts: &LutBakeOptions,
    budget: &ResourceBudget,
) -> ImgResult<CubeLut> {
    budget.validate()?;
    opts.validate()?;
    validate_lut_chain(stages)?;

    let mut compiled = [CompiledBakeStage::Gain(1.0); MAX_LUT_CHAIN_STAGES];
    let mut n = 0usize;
    for stage in stages {
        let item = match *stage {
            LutChainStage::Exposure { ev } => {
                if ev == 0.0 {
                    continue;
                }
                CompiledBakeStage::Gain(2.0f32.powf(ev))
            }
            LutChainStage::Matrix3x3(m) => {
                if m == crate::grade::IDENTITY_MATRIX_3X3 {
                    continue;
                }
                CompiledBakeStage::Matrix(m)
            }
            LutChainStage::ZoneGrade(z) => {
                if z.is_identity() {
                    continue;
                }
                CompiledBakeStage::Zones(z.prepare_unchecked())
            }
            LutChainStage::HueBandAdjust(h) => {
                if h.is_identity() {
                    continue;
                }
                CompiledBakeStage::HueBands(h.prepare_unchecked())
            }
            LutChainStage::ToneCurve(c) => CompiledBakeStage::ToneCurve(c),
            LutChainStage::Lut1D(l) => CompiledBakeStage::Lut1D(&l.table),
            LutChainStage::ChannelCurves(cc) => {
                if cc.is_identity() {
                    continue;
                }
                CompiledBakeStage::ChannelCurves(cc)
            }
            LutChainStage::CubeLut { lut, options } => {
                if options.strength == 0.0 {
                    continue;
                }
                CompiledBakeStage::Cube(lut, options)
            }
            LutChainStage::ShapedLut { lut, options } => {
                if options.strength == 0.0 {
                    continue;
                }
                CompiledBakeStage::Shaped(lut, options)
            }
        };
        compiled[n] = item;
        n += 1;
    }
    let active = &compiled[..n];

    bake_lut_fn_with_options(opts, budget, |rgb| {
        let mut v = crate::grade::sanitize_rgb(rgb);
        for stage in active {
            v = match stage {
                CompiledBakeStage::Gain(g) => [
                    clamp_finite(v[0] * *g),
                    clamp_finite(v[1] * *g),
                    clamp_finite(v[2] * *g),
                ],
                CompiledBakeStage::Matrix(m) => crate::grade::eval_matrix_rgb(v, m),
                CompiledBakeStage::Zones(z) => crate::grade::eval_zones_rgb(v, z),
                CompiledBakeStage::HueBands(h) => crate::grade::eval_hue_bands_rgb(v, h),
                CompiledBakeStage::ToneCurve(c) => match c.color_space {
                    LutColorSpace::LinearSrgb => [c.eval(v[0]), c.eval(v[1]), c.eval(v[2])],
                    LutColorSpace::Srgb => [
                        srgb_to_linear_channel(
                            c.eval(linear_to_srgb_channel(v[0].clamp(0.0, 1.0))),
                        ),
                        srgb_to_linear_channel(
                            c.eval(linear_to_srgb_channel(v[1].clamp(0.0, 1.0))),
                        ),
                        srgb_to_linear_channel(
                            c.eval(linear_to_srgb_channel(v[2].clamp(0.0, 1.0))),
                        ),
                    ],
                },
                CompiledBakeStage::Lut1D(tbl) => [
                    eval_uniform_lut1d_convex(tbl, v[0]),
                    eval_uniform_lut1d_convex(tbl, v[1]),
                    eval_uniform_lut1d_convex(tbl, v[2]),
                ],
                CompiledBakeStage::ChannelCurves(cc) => cc.eval_rgb(v),
                CompiledBakeStage::Cube(lut, o) => lut.eval_rgb_with_opts_unchecked(v, *o),
                CompiledBakeStage::Shaped(lut, o) => lut.eval_rgb_with_opts_unchecked(v, *o),
            };
        }
        v
    })
}
