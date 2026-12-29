//! Clean-room, `ResourceBudget`-bounded Adobe Cube LUT v1.0 (`.cube`) 1D and 3D
//! parser and tetrahedral/trilinear evaluator.
//!
//! Follows the public Adobe Cube LUT Specification v1.0 (2013):
//! - Keywords: `TITLE`, `LUT_1D_SIZE`, `LUT_3D_SIZE`, `DOMAIN_MIN`, `DOMAIN_MAX`.
//! - 1D tables hold `N` RGB rows evaluated independently per channel.
//! - 3D tables hold `N^3` RGB rows ordered with red varying fastest, green
//!   middle, and blue slowest (`idx = r + N * (g + N * b)`).
//! - Rejects `NaN`/`Inf`, duplicate/conflicting/out-of-order keywords, invalid
//!   domains, oversized dimensions, and truncated/trailing rows before or during
//!   parsing without panicking.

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
    if inner.contains('"') {
        return Err(ImgError::malformed(
            ".cube TITLE contains unexpected embedded quote or trailing text",
            Some(offset),
        ));
    }
    if inner.len() > MAX_CUBE_TITLE_BYTES {
        return Err(ImgError::malformed_bounds(
            ".cube TITLE exceeds maximum length",
            Some(offset),
            MAX_CUBE_TITLE_BYTES as u64,
            inner.len() as u64,
        ));
    }
    Ok(inner)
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
        if line.is_empty() || line.starts_with('#') {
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
        domain_min: dmin,
        domain_max: dmax,
        inv_span,
        unit_domain,
        entries,
    })
}
