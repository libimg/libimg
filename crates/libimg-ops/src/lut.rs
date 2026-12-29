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
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LutApplyOptions {
    /// 3D interpolation mode (default [`ClutInterpolation::Tetrahedral`];
    /// 1D LUTs always use linear interpolation).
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
    let scaled = u * (last as f32);
    let idx = scaled as usize;
    if idx >= last {
        (last - 1, 1.0)
    } else {
        (idx, (scaled - (idx as f32)).clamp(0.0, 1.0))
    }
}

#[inline(always)]
fn lerp_convex(a: f32, b: f32, t: f32) -> f32 {
    // Convex combination avoids `(b - a)` overflow when `a` and `b` have large
    // opposite-sign finite magnitudes.
    a * (1.0 - t) + b * t
}

#[inline(always)]
fn clamp_finite(v: f32) -> f32 {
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
