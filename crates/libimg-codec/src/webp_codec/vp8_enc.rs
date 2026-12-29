//! Clean-room IETF RFC 6386 VP8 lossy keyframe encoder and RFC 9649 WebP container muxer
//! (non-`wasm32`), with ITU-R BT.601 limited-range YUV420 conversion, `16×16` (`DC`/`V`/`H`/`TM`),
//! `4×4` (`B_PRED`, all 10 RFC 6386 §12.3 modes), and `8×8` chroma intra prediction, integer
//! `4×4` forward DCT/WHT, deadzone quantization, fast 64-bit boolean entropy coding, optional
//! lossless `ALPH` chunk (reusing `vp8l_enc`) for alpha inputs, and opt-in bit-exact
//! `libimg-simd` dispatch.

use core::cell::Cell;

use libimg_core::{
    BitDepth, BudgetKind, ChannelLayout, ImageSpec, ImgError, ImgResult, ResourceBudget, SampleType,
};

use super::vp8::{
    MB_SCRATCH_STRIDE, VP8_NORM_RM1, VP8_NORM_SHIFT, idct_4x4_add_i32, idct_4x4_dc_add, iwht_4x4,
    predict_4x4,
};
use super::vp8_tables::{
    AC_QLOOKUP, COEFF_BANDS, COEFF_UPDATE_PROBS, DC_QLOOKUP, DEFAULT_COEFF_PROBS, KF_BMODE_PROB,
    KF_UV_MODE_PROB, KF_YMODE_PROB, PCAT1, PCAT2, PCAT3, PCAT4, PCAT5, PCAT6, ZIGZAG,
};
use super::vp8l_enc::encode_vp8l;
use super::{
    VP8X_FLAG_ALPHA, VP8X_FLAG_EXIF, VP8X_FLAG_ICC, padded_chunk_wire, try_alloc_out,
    write_riff_chunk, write_u24_le,
};
use crate::exif::prepare_exif_for_encode_with_budget;

/// Maximum VP8 keyframe dimension (14-bit unsigned field, RFC 6386 §9.1).
const VP8_MAX_DIM: u32 = 16_383;

/// Maximum VP8 first data partition size (19-bit unsigned field, RFC 6386 §9.1).
const VP8_MAX_PART0_BYTES: usize = (1 << 19) - 1;

/// Headroom reserved for the current `B_PRED` macroblock (16 `intra_bmode` symbols + flush)
/// before suppressing `I4` selection near `VP8_MAX_PART0_BYTES`.
const VP8_PART0_I4_MARGIN: usize = 128;

/// `round(sqrt(2) * cos(pi / 8) * 16384)` and `round(sqrt(2) * sin(pi / 8) * 16384)`.
const FDCT_C: i32 = 21_407;
const FDCT_S: i32 = 8_867;

/// Fixed macroblock skip probability (`prob` of `skip == 0`, RFC 6386 §9.11).
const DEFAULT_SKIP_PROB: u8 = 224;

/// Options controlling [`encode_webp_lossy`], [`encode_webp_lossy_with_budget`], and
/// [`encode_webp_lossy_with_simd`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct WebpLossyOptions {
    /// Lossy VP8 quality in `1..=100` (default `75`).
    ///
    /// Values outside `1..=100` are rejected with [`ImgError::MalformedContainer`].
    pub quality: u8,
}

impl Default for WebpLossyOptions {
    fn default() -> Self {
        Self { quality: 75 }
    }
}

/// Encode an interleaved 8-bit `Gray`, `GrayAlpha`, `Rgb`, or `Rgba` image as a lossy WebP
/// container (RFC 6386 `VP8 ` keyframe, plus RFC 9649 `VP8X`/`ALPH` when alpha is present and
/// `ICCP`/`EXIF` when metadata is present) under [`ResourceBudget::default()`].
///
/// For lossless `VP8L` encoding, use [`super::encode_webp`].
pub fn encode_webp_lossy(
    spec: &ImageSpec,
    data: &[u8],
    opts: WebpLossyOptions,
) -> ImgResult<Vec<u8>> {
    encode_webp_lossy_with_budget(spec, data, opts, &ResourceBudget::default())
}

/// Encode a lossy WebP container like [`encode_webp_lossy`] under an explicit [`ResourceBudget`].
pub fn encode_webp_lossy_with_budget(
    spec: &ImageSpec,
    data: &[u8],
    opts: WebpLossyOptions,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>> {
    encode_webp_lossy_with_simd(spec, data, opts, budget, false)
}

/// Number of RFC 6386 §9.5 VP8 DCT token partitions (`1`, `2`, `4`, or `8`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum WebpTokenPartitions {
    /// Single token partition (`log2 = 0`, default; wire-identical to [`encode_webp_lossy`]).
    #[default]
    One = 0,
    /// Two interleaved macroblock-row token partitions (`log2 = 1`).
    Two = 1,
    /// Four interleaved macroblock-row token partitions (`log2 = 2`).
    Four = 2,
    /// Eight interleaved macroblock-row token partitions (`log2 = 3`).
    Eight = 3,
}

impl WebpTokenPartitions {
    /// Return `log2_nbr_of_dct_partitions` (`0..=3`).
    #[inline]
    pub const fn log2(self) -> u8 {
        self as u8
    }

    /// Return the partition count (`1`, `2`, `4`, or `8`).
    #[inline]
    pub const fn count(self) -> usize {
        1usize << (self as u8)
    }
}

/// Maximum size of each of the first `num_parts - 1` VP8 token partitions
/// (24-bit unsigned little-endian field, RFC 6386 §9.5).
const VP8_MAX_TOKEN_PART_BYTES: usize = 0x00FF_FFFF;

/// Encode a lossy WebP container like [`encode_webp_lossy_with_budget`], optionally dispatching
/// BT.601 YUV420 conversion, `16×16` intra prediction, `4×4` FDCT/WHT, quantization, and `4×4`
/// IDCT reconstruction to `libimg-simd` when `simd_enabled` is `true` and `feature = "simd"` is
/// compiled in.
///
/// Output is bit-exact with [`encode_webp_lossy_with_budget`].
pub fn encode_webp_lossy_with_simd(
    spec: &ImageSpec,
    data: &[u8],
    opts: WebpLossyOptions,
    budget: &ResourceBudget,
    simd_enabled: bool,
) -> ImgResult<Vec<u8>> {
    encode_webp_lossy_with_partitions(
        spec,
        data,
        opts,
        WebpTokenPartitions::One,
        budget,
        simd_enabled,
    )
}

/// Encode a lossy WebP container like [`encode_webp_lossy_with_simd`] using
/// `partitions` (`1`, `2`, `4`, or `8`) RFC 6386 §9.5 DCT token partitions so
/// multi-threaded decoders can decode macroblock rows concurrently.
///
/// Decoded pixels are bit-exact across all partition counts and across
/// `simd_enabled = false | true`; [`WebpTokenPartitions::One`] is wire-identical
/// to [`encode_webp_lossy_with_budget`].
pub fn encode_webp_lossy_with_partitions(
    spec: &ImageSpec,
    data: &[u8],
    opts: WebpLossyOptions,
    partitions: WebpTokenPartitions,
    budget: &ResourceBudget,
    simd_enabled: bool,
) -> ImgResult<Vec<u8>> {
    budget.validate()?;
    let pixels = budget.check_dimensions(spec.width, spec.height)?;
    if spec.width == 0 || spec.height == 0 {
        return Err(ImgError::malformed(
            "WebP dimensions must be strictly positive",
            None,
        ));
    }
    if spec.width > VP8_MAX_DIM || spec.height > VP8_MAX_DIM {
        return Err(ImgError::malformed_bounds(
            "WebP VP8 lossy dimension exceeds 14-bit limit (16383)",
            None,
            u64::from(VP8_MAX_DIM),
            u64::from(spec.width.max(spec.height)),
        ));
    }
    if !(1..=100).contains(&opts.quality) {
        return Err(ImgError::malformed_bounds(
            "WebP lossy quality must be in 1..=100",
            None,
            100,
            u64::from(opts.quality),
        ));
    }
    spec.format.validate()?;
    if spec.format.is_planar
        || spec.format.sample_type != SampleType::U8
        || spec.format.bit_depth != BitDepth::B8
    {
        return Err(ImgError::unsupported(
            "WebP lossy encoder supports interleaved 8-bit U8 pixels only",
            None,
        ));
    }
    let has_alpha = match spec.format.layout {
        ChannelLayout::Gray | ChannelLayout::Rgb => false,
        ChannelLayout::GrayAlpha | ChannelLayout::Rgba => true,
        other => {
            return Err(ImgError::unsupported(
                format!("WebP lossy encoder does not support channel layout {other:?}"),
                None,
            ));
        }
    };
    let expected_u64 = spec.buffer_bytes_u64()?;
    budget.check_alloc_bytes(expected_u64)?;
    if data.len() as u64 != expected_u64 {
        return Err(ImgError::malformed_bounds(
            "WebP input pixel buffer byte length mismatch",
            None,
            expected_u64,
            data.len() as u64,
        ));
    }

    let icc = spec.color.icc_profile.as_deref().filter(|b| !b.is_empty());
    let exif = prepare_exif_for_encode_with_budget(spec.exif.as_deref(), spec.orientation, budget)?;
    let meta_total = (icc.map_or(0, <[u8]>::len) as u64)
        .checked_add(exif.as_ref().map_or(0, |e| e.len()) as u64)
        .ok_or_else(|| ImgError::overflow("webp_lossy_meta_bytes", None, None))?;
    if meta_total > 0 {
        budget.check_metadata_bytes(meta_total)?;
    }

    #[cfg(feature = "simd")]
    let use_simd = simd_enabled && libimg_simd::has_hw_webp();
    #[cfg(not(feature = "simd"))]
    let use_simd = {
        let _ = simd_enabled;
        false
    };

    let alph = if has_alpha {
        Some(encode_alpha_chunk(
            data,
            spec.width,
            spec.height,
            spec.format.layout,
            pixels,
            budget,
        )?)
    } else {
        None
    };

    let prior_live = alph
        .as_ref()
        .map_or(0, |a| a.capacity() as u64)
        .saturating_add(exif.as_ref().map_or(0, |e| e.len() as u64));
    let (mut part0, mut token_parts) = encode_vp8_partitions_multi(
        data,
        spec.width as usize,
        spec.height as usize,
        spec.format.layout,
        Vp8PartitionCfg {
            quality: opts.quality,
            use_simd,
            prior_live,
            part0_limit: VP8_MAX_PART0_BYTES,
            budget,
        },
        partitions,
    )?;
    if part0.len() > VP8_MAX_PART0_BYTES {
        return Err(part0_overflow_err(VP8_MAX_PART0_BYTES, part0.len() as u64));
    }
    let num_parts = token_parts.len();
    for p in &token_parts[..num_parts - 1] {
        if p.len() > VP8_MAX_TOKEN_PART_BYTES {
            return Err(ImgError::malformed_bounds(
                "WebP VP8 token partition exceeds 24-bit RFC 6386 §9.5 size limit",
                None,
                VP8_MAX_TOKEN_PART_BYTES as u64,
                p.len() as u64,
            ));
        }
    }
    let size_table_len = 3 * (num_parts - 1);
    let mut token_total_len = size_table_len;
    for p in &token_parts {
        token_total_len = token_total_len
            .checked_add(p.len())
            .ok_or_else(|| ImgError::overflow("webp_vp8_chunk_len", None, None))?;
    }

    let vp8_len = 10usize
        .checked_add(part0.len())
        .and_then(|v| v.checked_add(token_total_len))
        .ok_or_else(|| ImgError::overflow("webp_vp8_chunk_len", None, None))?;
    budget.check_chunk_bytes(vp8_len as u64)?;
    if let Some(ref a) = alph {
        budget.check_chunk_bytes(a.len() as u64)?;
    }

    let extended = icc.is_some() || exif.is_some() || alph.is_some();
    let header_wire = if extended { 30u64 } else { 12u64 };
    let total_len = header_wire
        .checked_add(icc.map_or(0, |b| padded_chunk_wire(b.len())))
        .and_then(|v| v.checked_add(alph.as_ref().map_or(0, |a| padded_chunk_wire(a.len()))))
        .and_then(|v| v.checked_add(padded_chunk_wire(vp8_len)))
        .and_then(|v| v.checked_add(exif.as_ref().map_or(0, |e| padded_chunk_wire(e.len()))))
        .ok_or_else(|| ImgError::overflow("webp_lossy_riff_total", None, None))?;
    if total_len > u64::from(u32::MAX) {
        return Err(ImgError::malformed(
            "WebP exceeds 32-bit RIFF container limit",
            None,
        ));
    }
    let alph_cap = alph.as_ref().map_or(0, |a| a.capacity() as u64);
    let token_cap = |ps: &[Vec<u8>]| -> u64 {
        ps.iter()
            .fold(0u64, |acc, p| acc.saturating_add(p.capacity() as u64))
    };
    let mut live_parts = (part0.capacity() as u64)
        .saturating_add(token_cap(&token_parts))
        .saturating_add(alph_cap);
    if budget
        .check_alloc_bytes(total_len.saturating_add(live_parts))
        .is_err()
    {
        part0.shrink_to_fit();
        for p in &mut token_parts {
            p.shrink_to_fit();
        }
        live_parts = (part0.capacity() as u64)
            .saturating_add(token_cap(&token_parts))
            .saturating_add(alph_cap);
    }
    budget.check_alloc_bytes(total_len.saturating_add(live_parts))?;

    let mut out = try_alloc_out(total_len as usize, Some(budget.max_live_bytes))?;
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&((total_len - 8) as u32).to_le_bytes());
    out.extend_from_slice(b"WEBP");

    if extended {
        let mut flags = 0u8;
        if icc.is_some() {
            flags |= VP8X_FLAG_ICC;
        }
        if alph.is_some() {
            flags |= VP8X_FLAG_ALPHA;
        }
        if exif.is_some() {
            flags |= VP8X_FLAG_EXIF;
        }
        out.extend_from_slice(b"VP8X");
        out.extend_from_slice(&10u32.to_le_bytes());
        out.extend_from_slice(&[flags, 0, 0, 0]);
        write_u24_le(&mut out, spec.width - 1);
        write_u24_le(&mut out, spec.height - 1);
        if let Some(icc_bytes) = icc {
            write_riff_chunk(&mut out, b"ICCP", icc_bytes);
        }
        if let Some(ref alph_bytes) = alph {
            write_riff_chunk(&mut out, b"ALPH", alph_bytes);
        }
    }

    // Write `VP8 ` chunk directly from `part0` and `part1` without an extra intermediate copy.
    out.extend_from_slice(b"VP8 ");
    out.extend_from_slice(&(vp8_len as u32).to_le_bytes());
    // RFC 6386 §9.1 frame tag: keyframe (0), version 0, show_frame (1 << 4), 19-bit part0 size.
    let tag = (1u32 << 4) | ((part0.len() as u32) << 5);
    write_u24_le(&mut out, tag);
    out.extend_from_slice(&[0x9D, 0x01, 0x2A]);
    out.extend_from_slice(&(spec.width as u16).to_le_bytes());
    out.extend_from_slice(&(spec.height as u16).to_le_bytes());
    out.extend_from_slice(&part0);
    for p in &token_parts[..num_parts - 1] {
        write_u24_le(&mut out, p.len() as u32);
    }
    for p in &token_parts {
        out.extend_from_slice(p);
    }
    if (vp8_len & 1) != 0 {
        out.push(0);
    }

    if let Some(ref exif_bytes) = exif {
        write_riff_chunk(&mut out, b"EXIF", exif_bytes);
    }
    Ok(out)
}

/// Encode an RFC 9649 §2.7.1.2 lossless `ALPH` chunk (VP8L-compressed green channel without the
/// 5-byte VP8L header, or raw uncompressed when smaller).
fn encode_alpha_chunk(
    data: &[u8],
    width: u32,
    height: u32,
    layout: ChannelLayout,
    pixels: u64,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>> {
    let n = usize::try_from(pixels)
        .map_err(|_| ImgError::overflow("webp_alpha_pixels", Some(pixels), None))?;
    budget.check_alloc_bytes(pixels.saturating_add(1))?;
    let mut alpha = try_alloc_out(n, Some(budget.max_live_bytes))?;
    if layout == ChannelLayout::Rgba {
        for px in data.as_chunks::<4>().0 {
            alpha.push(px[3]);
        }
    } else {
        for px in data.as_chunks::<2>().0 {
            alpha.push(px[1]);
        }
    }
    let (mut vp8l, _) = encode_vp8l(&alpha, width, height, ChannelLayout::Gray, Some(budget))?;
    if vp8l.len() > 5 && vp8l.len() - 5 < alpha.len() {
        drop(alpha);
        let out_len = vp8l.len() - 4;
        vp8l.copy_within(5.., 1);
        vp8l[0] = 0x01; // no preprocessing, no filter, VP8L lossless compression
        vp8l.truncate(out_len);
        vp8l.shrink_to_fit();
        Ok(vp8l)
    } else {
        drop(vp8l);
        alpha.try_reserve_exact(1).map_err(|_| {
            ImgError::budget_exceeded(
                BudgetKind::LiveBytes,
                budget.max_live_bytes,
                pixels.saturating_add(1),
            )
        })?;
        alpha.push(0);
        alpha.copy_within(0..n, 1);
        alpha[0] = 0x00; // no preprocessing, no filter, uncompressed
        Ok(alpha)
    }
}

/// Monotonic mapping from quality `1..=100` to RFC 6386 `q_index` in `0..=127`.
const fn quality_to_qindex(quality: u8) -> u8 {
    let q = quality as u32;
    if q >= 100 {
        0
    } else if q >= 75 {
        // 100 -> 0, 85 -> 14, 75 -> 24
        ((100 - q) * 24 / 25) as u8
    } else {
        // 75 -> 24, 50 -> 58, 1 -> 127
        (24 + (75 - q) * 103 / 74) as u8
    }
}

#[cold]
fn part0_overflow_err(limit: usize, actual: u64) -> ImgError {
    ImgError::malformed_bounds(
        "WebP VP8 first data partition exceeds 19-bit limit",
        None,
        limit as u64,
        actual,
    )
}

/// Fast 64-bit MSB-first RFC 6386 §7.3 boolean entropy encoder flushing 32 bits at a time with
/// exact `0xFF` carry propagation, shared `ResourceBudget` live-byte accounting, and an optional
/// hard partition-length cap (used to fail fast at `VP8_MAX_PART0_BYTES`).
struct BoolEncoder<'a> {
    out: Vec<u8>,
    budget: &'a ResourceBudget,
    live: &'a Cell<u64>,
    max_len: Option<usize>,
    value: u64,
    range_m1: u32,
    nb_bits: u32,
}

impl<'a> BoolEncoder<'a> {
    fn new(
        init_cap: usize,
        budget: &'a ResourceBudget,
        live: &'a Cell<u64>,
        max_len: Option<usize>,
    ) -> ImgResult<Self> {
        let cap_limit = budget
            .max_live_bytes
            .min(budget.max_total_bytes)
            .min(isize::MAX as u64);
        let cur_live = live.get();
        let mut avail = cap_limit.saturating_sub(cur_live);
        if let Some(limit) = max_len {
            avail = avail.min(limit as u64);
        }
        let cap = (init_cap as u64).min(avail) as usize;
        let out = if cap > 0
            && budget
                .check_alloc_bytes(cur_live.saturating_add(cap as u64))
                .is_ok()
        {
            try_alloc_out(cap, Some(budget.max_live_bytes))?
        } else {
            Vec::new()
        };
        live.set(cur_live.saturating_add(out.capacity() as u64));
        Ok(Self {
            out,
            budget,
            live,
            max_len,
            value: 0,
            range_m1: 254,
            nb_bits: 0,
        })
    }

    /// Exact byte length [`Self::finish`] would emit if called right now.
    #[inline(always)]
    fn estimated_len(&self) -> usize {
        self.out.len() + (self.nb_bits as usize + 8).div_ceil(8) + 2
    }

    #[cold]
    fn grow(&mut self, additional: usize) -> ImgResult<()> {
        let required = (self.out.len() as u64)
            .checked_add(additional as u64)
            .ok_or_else(|| ImgError::overflow("vp8_enc_output_bytes", None, None))?;
        if let Some(limit) = self.max_len
            && required > limit as u64
        {
            return Err(part0_overflow_err(limit, required));
        }
        let other_live = self.live.get().saturating_sub(self.out.capacity() as u64);
        let total_req = other_live
            .checked_add(required)
            .ok_or_else(|| ImgError::overflow("vp8_enc_live_bytes", None, None))?;
        self.budget.check_alloc_bytes(total_req)?;
        let cap_limit = self
            .budget
            .max_live_bytes
            .min(self.budget.max_total_bytes)
            .min(isize::MAX as u64);
        let budget_avail = cap_limit.saturating_sub(other_live);
        if required > budget_avail {
            return Err(ImgError::budget_exceeded(
                BudgetKind::LiveBytes,
                self.budget.max_live_bytes,
                total_req,
            ));
        }
        // Leave half of remaining shared slack for the sibling partition when doubling,
        // while still permitting exact growth up to `budget_avail` when required.
        let slack_cap = required.max(
            (self.out.len() as u64)
                .saturating_add(budget_avail.saturating_sub(self.out.len() as u64) / 2),
        );
        let mut avail = budget_avail.min(slack_cap);
        if let Some(limit) = self.max_len {
            avail = avail.min(limit as u64);
        }
        let doubled = (self.out.capacity().max(64) as u64)
            .saturating_mul(2)
            .max(required)
            .min(avail);
        let target = if self
            .budget
            .check_alloc_bytes(other_live.saturating_add(doubled))
            .is_ok()
        {
            doubled
        } else {
            required
        };
        let target_usize = usize::try_from(target)
            .map_err(|_| ImgError::overflow("vp8_enc_output_usize", Some(target), None))?;
        self.out
            .try_reserve_exact(target_usize - self.out.len())
            .map_err(|_| {
                ImgError::budget_exceeded(
                    BudgetKind::LiveBytes,
                    self.budget.max_live_bytes,
                    other_live.saturating_add(target),
                )
            })?;
        self.live
            .set(other_live.saturating_add(self.out.capacity() as u64));
        Ok(())
    }

    #[cold]
    fn propagate_carry(&mut self) {
        for b in self.out.iter_mut().rev() {
            if *b == 0xFF {
                *b = 0;
            } else {
                *b += 1;
                return;
            }
        }
    }

    #[inline(always)]
    fn flush32(&mut self) -> ImgResult<()> {
        let shift_out = self.nb_bits - 24;
        let top = self.value >> shift_out;
        if (top >> 32) != 0 {
            self.propagate_carry();
        }
        if self.out.len() + 4 > self.out.capacity() {
            self.grow(4)?;
        }
        self.out.extend_from_slice(&(top as u32).to_be_bytes());
        self.value &= (1u64 << shift_out) - 1;
        self.nb_bits -= 32;
        Ok(())
    }

    #[inline(always)]
    fn put_bool(&mut self, bit: bool, prob: u8) -> ImgResult<()> {
        let s = (self.range_m1 * u32::from(prob)) >> 8;
        let nr = if bit {
            self.value += u64::from(s + 1);
            self.range_m1 - s
        } else {
            s + 1
        };
        if nr < 128 {
            let sh = u32::from(VP8_NORM_SHIFT[nr as usize]);
            self.range_m1 = u32::from(VP8_NORM_RM1[nr as usize]);
            self.value <<= sh;
            self.nb_bits += sh;
            if self.nb_bits >= 32 {
                self.flush32()?;
            }
        } else {
            self.range_m1 = nr - 1;
        }
        Ok(())
    }

    #[inline(always)]
    fn put_bit(&mut self, bit: bool) -> ImgResult<()> {
        self.put_bool(bit, 128)
    }

    #[inline]
    fn put_uint(&mut self, v: u32, n: u32) -> ImgResult<()> {
        for i in (0..n).rev() {
            self.put_bit(((v >> i) & 1) != 0)?;
        }
        Ok(())
    }

    #[inline(always)]
    fn put_extra(&mut self, v: u32, probs: &[u8]) -> ImgResult<()> {
        let n = probs.len();
        for (i, &p) in probs.iter().enumerate() {
            self.put_bool(((v >> (n - 1 - i)) & 1) != 0, p)?;
        }
        Ok(())
    }

    fn finish(mut self) -> ImgResult<Vec<u8>> {
        let total = self.nb_bits + 8;
        let pad = (8 - (total & 7)) & 7;
        let v = self.value << pad;
        let nbytes = ((total + pad) / 8) as usize;
        if (v >> (nbytes * 8)) != 0 {
            self.propagate_carry();
        }
        if self.out.len() + nbytes + 2 > self.out.capacity() {
            self.grow(nbytes + 2)?;
        }
        for i in (0..nbytes).rev() {
            self.out.push((v >> (i * 8)) as u8);
        }
        // Two trailing zero bytes guarantee strict RFC 6386 decoders never hit lookahead EOF.
        self.out.extend_from_slice(&[0, 0]);
        Ok(self.out)
    }
}

#[derive(Clone, Copy)]
struct QuantSet {
    dc_q: u16,
    ac_q: u16,
    dc_iq: u32,
    ac_iq: u32,
    dc_bias: u32,
    ac_bias: u32,
    #[cfg(feature = "simd")]
    simd: libimg_simd::Vp8QuantParams,
}

impl QuantSet {
    const fn new(dc_q: u16, ac_q: u16, dc_bias_256: u8, ac_bias_256: u8) -> Self {
        let dq = if dc_q == 0 { 1 } else { dc_q };
        let aq = if ac_q == 0 { 1 } else { ac_q };
        let dq32 = dq as u32;
        let aq32 = aq as u32;
        Self {
            dc_q: dq,
            ac_q: aq,
            dc_iq: ((1u32 << 16) + (dq32 >> 1)) / dq32,
            ac_iq: ((1u32 << 16) + (aq32 >> 1)) / aq32,
            dc_bias: (dc_bias_256 as u32) << 8,
            ac_bias: (ac_bias_256 as u32) << 8,
            #[cfg(feature = "simd")]
            simd: libimg_simd::Vp8QuantParams::new(dq, aq, dc_bias_256, ac_bias_256),
        }
    }
}

/// Pre-expanded RFC 6386 default token probabilities indexed by `[type][coeff][ctx][node]`.
static FAST_COEFF_PROBS: [[[[u8; 16]; 4]; 16]; 4] = {
    let mut out = [[[[0u8; 16]; 4]; 16]; 4];
    let mut t = 0;
    while t < 4 {
        let mut c = 0;
        while c < 16 {
            let band = COEFF_BANDS[c] as usize;
            let mut ctx = 0;
            while ctx < 3 {
                let mut k = 0;
                while k < 11 {
                    out[t][c][ctx][k] = DEFAULT_COEFF_PROBS[t][band][ctx][k];
                    k += 1;
                }
                ctx += 1;
            }
            c += 1;
        }
        t += 1;
    }
    out
};

#[inline(always)]
fn write_kf_ymode(bw: &mut BoolEncoder<'_>, mode: u8) -> ImgResult<()> {
    // 0 = DC, 1 = V, 2 = H, 3 = TM, 4 = B_PRED
    match mode {
        4 => bw.put_bool(false, KF_YMODE_PROB[0]),
        0 => {
            bw.put_bool(true, KF_YMODE_PROB[0])?;
            bw.put_bool(false, KF_YMODE_PROB[1])?;
            bw.put_bool(false, KF_YMODE_PROB[2])
        }
        1 => {
            bw.put_bool(true, KF_YMODE_PROB[0])?;
            bw.put_bool(false, KF_YMODE_PROB[1])?;
            bw.put_bool(true, KF_YMODE_PROB[2])
        }
        2 => {
            bw.put_bool(true, KF_YMODE_PROB[0])?;
            bw.put_bool(true, KF_YMODE_PROB[1])?;
            bw.put_bool(false, KF_YMODE_PROB[3])
        }
        _ => {
            bw.put_bool(true, KF_YMODE_PROB[0])?;
            bw.put_bool(true, KF_YMODE_PROB[1])?;
            bw.put_bool(true, KF_YMODE_PROB[3])
        }
    }
}

#[inline(always)]
fn write_kf_uv_mode(bw: &mut BoolEncoder<'_>, mode: u8) -> ImgResult<()> {
    match mode {
        0 => bw.put_bool(false, KF_UV_MODE_PROB[0]),
        1 => {
            bw.put_bool(true, KF_UV_MODE_PROB[0])?;
            bw.put_bool(false, KF_UV_MODE_PROB[1])
        }
        2 => {
            bw.put_bool(true, KF_UV_MODE_PROB[0])?;
            bw.put_bool(true, KF_UV_MODE_PROB[1])?;
            bw.put_bool(false, KF_UV_MODE_PROB[2])
        }
        _ => {
            bw.put_bool(true, KF_UV_MODE_PROB[0])?;
            bw.put_bool(true, KF_UV_MODE_PROB[1])?;
            bw.put_bool(true, KF_UV_MODE_PROB[2])
        }
    }
}

#[inline(always)]
fn write_bmode(bw: &mut BoolEncoder<'_>, bm: u8, p: &[u8; 9]) -> ImgResult<()> {
    match bm {
        0 => bw.put_bool(false, p[0]),
        1 => {
            bw.put_bool(true, p[0])?;
            bw.put_bool(false, p[1])
        }
        2 => {
            bw.put_bool(true, p[0])?;
            bw.put_bool(true, p[1])?;
            bw.put_bool(false, p[2])
        }
        3 => {
            bw.put_bool(true, p[0])?;
            bw.put_bool(true, p[1])?;
            bw.put_bool(true, p[2])?;
            bw.put_bool(false, p[3])?;
            bw.put_bool(false, p[4])
        }
        5 | 6 => {
            bw.put_bool(true, p[0])?;
            bw.put_bool(true, p[1])?;
            bw.put_bool(true, p[2])?;
            bw.put_bool(false, p[3])?;
            bw.put_bool(true, p[4])?;
            bw.put_bool(bm == 6, p[5])
        }
        4 => {
            bw.put_bool(true, p[0])?;
            bw.put_bool(true, p[1])?;
            bw.put_bool(true, p[2])?;
            bw.put_bool(true, p[3])?;
            bw.put_bool(false, p[6])
        }
        7 => {
            bw.put_bool(true, p[0])?;
            bw.put_bool(true, p[1])?;
            bw.put_bool(true, p[2])?;
            bw.put_bool(true, p[3])?;
            bw.put_bool(true, p[6])?;
            bw.put_bool(false, p[7])
        }
        _ => {
            bw.put_bool(true, p[0])?;
            bw.put_bool(true, p[1])?;
            bw.put_bool(true, p[2])?;
            bw.put_bool(true, p[3])?;
            bw.put_bool(true, p[6])?;
            bw.put_bool(true, p[7])?;
            bw.put_bool(bm == 9, p[8])
        }
    }
}

#[cold]
fn write_large_coeff(bw: &mut BoolEncoder<'_>, mag: u32, p: &[u8; 16]) -> ImgResult<()> {
    if mag <= 10 {
        bw.put_bool(false, p[6])?;
        if mag <= 6 {
            bw.put_bool(false, p[7])?;
            bw.put_extra(mag - 5, &PCAT1)
        } else {
            bw.put_bool(true, p[7])?;
            bw.put_extra(mag - 7, &PCAT2)
        }
    } else {
        bw.put_bool(true, p[6])?;
        if mag <= 34 {
            bw.put_bool(false, p[8])?;
            if mag <= 18 {
                bw.put_bool(false, p[9])?;
                bw.put_extra(mag - 11, &PCAT3)
            } else {
                bw.put_bool(true, p[9])?;
                bw.put_extra(mag - 19, &PCAT4)
            }
        } else {
            bw.put_bool(true, p[8])?;
            if mag <= 66 {
                bw.put_bool(false, p[10])?;
                bw.put_extra(mag - 35, &PCAT5)
            } else {
                bw.put_bool(true, p[10])?;
                bw.put_extra(mag - 67, &PCAT6)
            }
        }
    }
}

#[inline(always)]
fn write_block(
    bw: &mut BoolEncoder<'_>,
    type_probs: &[[[u8; 16]; 4]; 16],
    levels_zz: &[i16; 16],
    nz_mask: u16,
    first: usize,
    ctx: usize,
) -> ImgResult<u8> {
    let mask = nz_mask & !((1u16 << first) - 1);
    if mask == 0 {
        bw.put_bool(false, type_probs[first][ctx][0])?;
        return Ok(0);
    }
    let last = 15 - mask.leading_zeros() as usize;
    let mut cur_ctx = ctx;
    let mut skip_eob = false;
    for (c, &v) in levels_zz.iter().enumerate().take(last + 1).skip(first) {
        let p = &type_probs[c][cur_ctx];
        if !skip_eob {
            bw.put_bool(true, p[0])?;
        }
        if v == 0 {
            bw.put_bool(false, p[1])?;
            cur_ctx = 0;
            skip_eob = true;
        } else {
            bw.put_bool(true, p[1])?;
            let mag = u32::from(v.unsigned_abs());
            if mag == 1 {
                bw.put_bool(false, p[2])?;
                cur_ctx = 1;
            } else {
                bw.put_bool(true, p[2])?;
                if mag <= 4 {
                    bw.put_bool(false, p[3])?;
                    if mag == 2 {
                        bw.put_bool(false, p[4])?;
                    } else {
                        bw.put_bool(true, p[4])?;
                        bw.put_bool(mag == 4, p[5])?;
                    }
                } else {
                    bw.put_bool(true, p[3])?;
                    write_large_coeff(bw, mag, p)?;
                }
                cur_ctx = 2;
            }
            bw.put_bit(v < 0)?;
            skip_eob = false;
        }
    }
    if last < 15 {
        bw.put_bool(false, type_probs[last + 1][cur_ctx][0])?;
    }
    Ok(1)
}

#[inline(always)]
fn dc_val<const N: usize, const SHIFT: u32>(
    top: &[u8; N],
    left: &[u8; N],
    has_top: bool,
    has_left: bool,
) -> u8 {
    match (has_top, has_left) {
        (false, false) => 128,
        (true, false) => {
            let s: u32 = top.iter().map(|&v| u32::from(v)).sum();
            ((s + (N as u32 / 2)) >> SHIFT) as u8
        }
        (false, true) => {
            let s: u32 = left.iter().map(|&v| u32::from(v)).sum();
            ((s + (N as u32 / 2)) >> SHIFT) as u8
        }
        (true, true) => {
            let st: u32 = top.iter().map(|&v| u32::from(v)).sum();
            let sl: u32 = left.iter().map(|&v| u32::from(v)).sum();
            ((st + sl + N as u32) >> (SHIFT + 1)) as u8
        }
    }
}

#[inline(always)]
fn y_u8(r: i32, g: i32, b: i32) -> u8 {
    ((8_414 * r + 16_519 * g + 3_208 * b + (16 << 15) + 16_384) >> 15) as u8
}

#[inline(always)]
fn rgb_to_yuv420_mb(
    src: &[u8],
    stride: usize,
    channels: usize,
    use_simd: bool,
    y: &mut [u8; 256],
    u: &mut [u8; 64],
    v: &mut [u8; 64],
) {
    #[cfg(feature = "simd")]
    if use_simd {
        libimg_simd::vp8_rgb_to_yuv420_16x16(src, stride, channels, y, u, v);
        return;
    }
    let _ = use_simd;
    for cy in 0..8 {
        let r0 = &src[(cy * 2) * stride..(cy * 2) * stride + 16 * channels];
        let r1 = &src[(cy * 2 + 1) * stride..(cy * 2 + 1) * stride + 16 * channels];
        let y0 = cy * 32;
        let y1 = y0 + 16;
        for cx in 0..8 {
            let o0 = (cx * 2) * channels;
            let o1 = o0 + channels;
            let (r00, g00, b00) = (
                i32::from(r0[o0]),
                i32::from(r0[o0 + 1]),
                i32::from(r0[o0 + 2]),
            );
            let (r01, g01, b01) = (
                i32::from(r0[o1]),
                i32::from(r0[o1 + 1]),
                i32::from(r0[o1 + 2]),
            );
            let (r10, g10, b10) = (
                i32::from(r1[o0]),
                i32::from(r1[o0 + 1]),
                i32::from(r1[o0 + 2]),
            );
            let (r11, g11, b11) = (
                i32::from(r1[o1]),
                i32::from(r1[o1 + 1]),
                i32::from(r1[o1 + 2]),
            );
            y[y0 + cx * 2] = y_u8(r00, g00, b00);
            y[y0 + cx * 2 + 1] = y_u8(r01, g01, b01);
            y[y1 + cx * 2] = y_u8(r10, g10, b10);
            y[y1 + cx * 2 + 1] = y_u8(r11, g11, b11);
            let rs = r00 + r01 + r10 + r11;
            let gs = g00 + g01 + g10 + g11;
            let bs = b00 + b01 + b10 + b11;
            u[cy * 8 + cx] =
                ((-4_857 * rs - 9_535 * gs + 14_392 * bs + (128 << 17) + 65_536) >> 17) as u8;
            v[cy * 8 + cx] =
                ((14_392 * rs - 12_052 * gs - 2_340 * bs + (128 << 17) + 65_536) >> 17) as u8;
        }
    }
}

#[derive(Clone, Copy)]
struct SrcView<'a> {
    data: &'a [u8],
    width: usize,
    height: usize,
    channels: usize,
    is_gray: bool,
    use_simd: bool,
}

#[inline(always)]
fn load_mb_yuv(
    sv: SrcView<'_>,
    bx: usize,
    by: usize,
    y: &mut [u8; 256],
    u: &mut [u8; 64],
    v: &mut [u8; 64],
) {
    let stride = sv.width * sv.channels;
    if sv.is_gray {
        for py in 0..16 {
            let sy = (by + py).min(sv.height - 1);
            let row = &sv.data[sy * stride..sy * stride + stride];
            for px in 0..16 {
                let sx = (bx + px).min(sv.width - 1);
                let g = i32::from(row[sx * sv.channels]);
                y[py * 16 + px] = y_u8(g, g, g);
            }
        }
        u.fill(128);
        v.fill(128);
    } else if bx + 16 <= sv.width && by + 16 <= sv.height {
        let off = by * stride + bx * sv.channels;
        rgb_to_yuv420_mb(&sv.data[off..], stride, sv.channels, sv.use_simd, y, u, v);
    } else {
        let mut pad = [0u8; 16 * 16 * 3];
        for py in 0..16 {
            let sy = (by + py).min(sv.height - 1);
            let row = &sv.data[sy * stride..sy * stride + stride];
            let drow = &mut pad[py * 48..py * 48 + 48];
            for px in 0..16 {
                let so = (bx + px).min(sv.width - 1) * sv.channels;
                drow[px * 3] = row[so];
                drow[px * 3 + 1] = row[so + 1];
                drow[px * 3 + 2] = row[so + 2];
            }
        }
        rgb_to_yuv420_mb(&pad, 48, 3, sv.use_simd, y, u, v);
    }
}

#[inline(always)]
fn pick_intra16(
    src: &[u8; 256],
    top: &[u8; 16],
    left: &[u8; 16],
    tl: u8,
    dc: u8,
    use_simd: bool,
    pred: &mut [u8; 256],
) -> (u8, u32) {
    #[cfg(feature = "simd")]
    if use_simd {
        return libimg_simd::vp8_pick_intra16_sad(src, top, left, tl, dc, pred);
    }
    let _ = use_simd;
    let mut sads = [0u32; 4];
    let tli = i32::from(tl);
    for r in 0..16 {
        let lv = left[r];
        let lr = i32::from(lv) - tli;
        let srow = &src[r * 16..r * 16 + 16];
        let prow = &mut pred[r * 16..r * 16 + 16];
        for c in 0..16 {
            let s = srow[c];
            let tv = top[c];
            let tm = (lr + i32::from(tv)).clamp(0, 255) as u8;
            prow[c] = tm;
            sads[0] += u32::from(s.abs_diff(dc));
            sads[1] += u32::from(s.abs_diff(tv));
            sads[2] += u32::from(s.abs_diff(lv));
            sads[3] += u32::from(s.abs_diff(tm));
        }
    }
    let mut best_m = 0u8;
    let mut best_s = sads[0];
    for (m, &s) in sads.iter().enumerate().skip(1) {
        if s < best_s {
            best_s = s;
            best_m = m as u8;
        }
    }
    match best_m {
        0 => pred.fill(dc),
        1 => {
            for r in 0..16 {
                pred[r * 16..r * 16 + 16].copy_from_slice(top);
            }
        }
        2 => {
            for (r, &lv) in left.iter().enumerate() {
                pred[r * 16..r * 16 + 16].fill(lv);
            }
        }
        _ => {}
    }
    (best_m, best_s)
}

#[inline(always)]
fn score_and_tm_8x8(
    src: &[u8; 64],
    top: &[u8; 8],
    left: &[u8; 8],
    tl: u8,
    dc: u8,
    pred: &mut [u8; 64],
    sads: &mut [u32; 4],
) {
    let tli = i32::from(tl);
    for r in 0..8 {
        let lv = left[r];
        let lr = i32::from(lv) - tli;
        for c in 0..8 {
            let s = src[r * 8 + c];
            let tv = top[c];
            let tm = (lr + i32::from(tv)).clamp(0, 255) as u8;
            pred[r * 8 + c] = tm;
            sads[0] += u32::from(s.abs_diff(dc));
            sads[1] += u32::from(s.abs_diff(tv));
            sads[2] += u32::from(s.abs_diff(lv));
            sads[3] += u32::from(s.abs_diff(tm));
        }
    }
}

#[inline(always)]
fn fill_pred_8x8(mode: u8, top: &[u8; 8], left: &[u8; 8], dc: u8, pred: &mut [u8; 64]) {
    match mode {
        0 => pred.fill(dc),
        1 => {
            for r in 0..8 {
                pred[r * 8..r * 8 + 8].copy_from_slice(top);
            }
        }
        2 => {
            for (r, &lv) in left.iter().enumerate() {
                pred[r * 8..r * 8 + 8].fill(lv);
            }
        }
        _ => {}
    }
}

#[inline(always)]
fn fdct_4x4(
    src: &[u8],
    src_stride: usize,
    pred: &[u8],
    pred_stride: usize,
    use_simd: bool,
    out: &mut [i16; 16],
) {
    #[cfg(feature = "simd")]
    if use_simd {
        libimg_simd::vp8_fdct_4x4(src, src_stride, pred, pred_stride, out);
        return;
    }
    let _ = use_simd;
    let mut tmp = [0i32; 16];
    for c in 0..4 {
        let d0 = i32::from(src[c]) - i32::from(pred[c]);
        let d1 = i32::from(src[src_stride + c]) - i32::from(pred[pred_stride + c]);
        let d2 = i32::from(src[2 * src_stride + c]) - i32::from(pred[2 * pred_stride + c]);
        let d3 = i32::from(src[3 * src_stride + c]) - i32::from(pred[3 * pred_stride + c]);
        let a0 = d0 + d3;
        let a1 = d1 + d2;
        let a2 = d1 - d2;
        let a3 = d0 - d3;
        tmp[c] = (a0 + a1) << 3;
        tmp[4 + c] = (a3 * FDCT_C + a2 * FDCT_S + 1_024) >> 11;
        tmp[8 + c] = (a0 - a1) << 3;
        tmp[12 + c] = (a3 * FDCT_S - a2 * FDCT_C + 1_024) >> 11;
    }
    for r in 0..4 {
        let b = r * 4;
        let b0 = tmp[b] + tmp[b + 3];
        let b1 = tmp[b + 1] + tmp[b + 2];
        let b2 = tmp[b + 1] - tmp[b + 2];
        let b3 = tmp[b] - tmp[b + 3];
        out[b] = ((b0 + b1 + 8) >> 4) as i16;
        out[b + 1] = ((b3 * FDCT_C + b2 * FDCT_S + 131_072) >> 18) as i16;
        out[b + 2] = ((b0 - b1 + 8) >> 4) as i16;
        out[b + 3] = ((b3 * FDCT_S - b2 * FDCT_C + 131_072) >> 18) as i16;
    }
}

#[inline(always)]
fn fdct_4x4_16x16(src: &[u8; 256], pred: &[u8; 256], use_simd: bool, out: &mut [[i16; 16]; 16]) {
    #[cfg(feature = "simd")]
    if use_simd {
        libimg_simd::vp8_fdct_4x4_16x16(src, pred, out);
        return;
    }
    for by in 0..4 {
        for bx in 0..4 {
            let off = by * 64 + bx * 4;
            fdct_4x4(
                &src[off..],
                16,
                &pred[off..],
                16,
                use_simd,
                &mut out[by * 4 + bx],
            );
        }
    }
}

#[inline(always)]
fn fwht_4x4(input: &[i16; 16], use_simd: bool, out: &mut [i32; 16]) {
    #[cfg(feature = "simd")]
    if use_simd {
        libimg_simd::vp8_fwht_4x4(input, out);
        return;
    }
    let _ = use_simd;
    let mut tmp = [0i32; 16];
    for i in 0..4 {
        let x0 = i32::from(input[i]);
        let x1 = i32::from(input[i + 4]);
        let x2 = i32::from(input[i + 8]);
        let x3 = i32::from(input[i + 12]);
        let a0 = x0 + x3;
        let a1 = x1 + x2;
        let a2 = x1 - x2;
        let a3 = x0 - x3;
        tmp[i] = a0 + a1;
        tmp[i + 4] = a3 + a2;
        tmp[i + 8] = a0 - a1;
        tmp[i + 12] = a3 - a2;
    }
    for r in 0..4 {
        let b = r * 4;
        let a0 = tmp[b] + tmp[b + 3];
        let a1 = tmp[b + 1] + tmp[b + 2];
        let a2 = tmp[b + 1] - tmp[b + 2];
        let a3 = tmp[b] - tmp[b + 3];
        out[b] = (a0 + a1 + 1) >> 1;
        out[b + 1] = (a3 + a2 + 1) >> 1;
        out[b + 2] = (a0 - a1 + 1) >> 1;
        out[b + 3] = (a3 - a2 + 1) >> 1;
    }
}

#[inline(always)]
fn quantize_4x4(
    coeffs: &[i16; 16],
    q: &QuantSet,
    skip_dc: bool,
    use_simd: bool,
    levels_zz: &mut [i16; 16],
    dequant: &mut [i32; 16],
) -> u16 {
    #[cfg(feature = "simd")]
    if use_simd {
        return libimg_simd::vp8_quantize_4x4(coeffs, &q.simd, skip_dc, levels_zz, dequant);
    }
    let _ = use_simd;
    let mut levels = [0i16; 16];
    for i in 0..16 {
        if i == 0 && skip_dc {
            dequant[0] = 0;
            continue;
        }
        let (qv, iq, bias) = if i == 0 {
            (i32::from(q.dc_q), q.dc_iq, q.dc_bias)
        } else {
            (i32::from(q.ac_q), q.ac_iq, q.ac_bias)
        };
        let c = i32::from(coeffs[i]);
        let mag = ((c.unsigned_abs() * iq + bias) >> 16).min(2_047) as i32;
        let signed = if c < 0 { -mag } else { mag };
        levels[i] = signed as i16;
        dequant[i] = signed * qv;
    }
    let mut mask = 0u16;
    for (zi, &ri) in ZIGZAG.iter().enumerate() {
        let lv = levels[usize::from(ri)];
        levels_zz[zi] = lv;
        if lv != 0 {
            mask |= 1u16 << zi;
        }
    }
    mask
}

#[inline(always)]
fn recon_4x4(dst: &mut [u8], stride: usize, coeffs: &[i32; 16], has_ac: bool, use_simd: bool) {
    if !has_ac {
        if coeffs[0] != 0 {
            idct_4x4_dc_add(dst, stride, coeffs[0]);
        }
        return;
    }
    #[cfg(feature = "simd")]
    if use_simd {
        libimg_simd::vp8_idct_4x4_add(dst, stride, coeffs);
        return;
    }
    let _ = use_simd;
    idct_4x4_add_i32(dst, stride, coeffs);
}

#[inline(always)]
fn sad_4x4(
    src: &[u8; 256],
    s_off: usize,
    scratch: &[u8; 17 * MB_SCRATCH_STRIDE],
    p_off: usize,
) -> u32 {
    let mut s = 0u32;
    for r in 0..4 {
        let sr = &src[s_off + r * 16..s_off + r * 16 + 4];
        let pr = &scratch[p_off + r * MB_SCRATCH_STRIDE..p_off + r * MB_SCRATCH_STRIDE + 4];
        s += u32::from(sr[0].abs_diff(pr[0]))
            + u32::from(sr[1].abs_diff(pr[1]))
            + u32::from(sr[2].abs_diff(pr[2]))
            + u32::from(sr[3].abs_diff(pr[3]));
    }
    s
}

struct I4Result {
    bmodes: [u8; 16],
    levels: [[i16; 16]; 16],
    masks: [u16; 16],
    any_nz: bool,
}

fn try_encode_i4(
    src_y: &[u8; 256],
    scratch: &mut [u8; 17 * MB_SCRATCH_STRIDE],
    q_y1: &QuantSet,
    sad_limit: u32,
    use_simd: bool,
    out: &mut I4Result,
) -> bool {
    let mut total_sad = 0u32;
    let mut any_nz = false;
    let mut coeffs = [0i16; 16];
    let mut dq = [0i32; 16];
    for by in 0..4 {
        for bx in 0..4 {
            let s_off = by * 64 + bx * 4;
            let p_off = (1 + by * 4) * MB_SCRATCH_STRIDE + 1 + bx * 4;
            let mut best_bm = 0u8;
            let mut best_sad = u32::MAX;
            for bm in 0u8..10 {
                predict_4x4(scratch, p_off, bm);
                let s = sad_4x4(src_y, s_off, scratch, p_off);
                if s < best_sad {
                    best_sad = s;
                    best_bm = bm;
                    if s == 0 {
                        break;
                    }
                }
            }
            total_sad += best_sad;
            if total_sad >= sad_limit {
                return false;
            }
            if best_sad != 0 && best_bm != 9 {
                predict_4x4(scratch, p_off, best_bm);
            }
            let idx = by * 4 + bx;
            out.bmodes[idx] = best_bm;
            fdct_4x4(
                &src_y[s_off..],
                16,
                &scratch[p_off..],
                MB_SCRATCH_STRIDE,
                use_simd,
                &mut coeffs,
            );
            let m = quantize_4x4(
                &coeffs,
                q_y1,
                false,
                use_simd,
                &mut out.levels[idx],
                &mut dq,
            );
            out.masks[idx] = m;
            if m != 0 {
                any_nz = true;
                recon_4x4(
                    &mut scratch[p_off..],
                    MB_SCRATCH_STRIDE,
                    &dq,
                    (m & !1) != 0,
                    use_simd,
                );
            }
        }
    }
    out.any_nz = any_nz;
    true
}

struct Vp8PartitionCfg<'a> {
    quality: u8,
    use_simd: bool,
    prior_live: u64,
    part0_limit: usize,
    budget: &'a ResourceBudget,
}

#[cfg(test)]
fn encode_vp8_partitions(
    data: &[u8],
    width: usize,
    height: usize,
    layout: ChannelLayout,
    cfg: Vp8PartitionCfg<'_>,
) -> ImgResult<(Vec<u8>, Vec<u8>)> {
    let (p0, mut parts) =
        encode_vp8_partitions_multi(data, width, height, layout, cfg, WebpTokenPartitions::One)?;
    let p1 = parts
        .pop()
        .ok_or_else(|| ImgError::malformed("missing VP8 token partition", None))?;
    Ok((p0, p1))
}

fn encode_vp8_partitions_multi(
    data: &[u8],
    width: usize,
    height: usize,
    layout: ChannelLayout,
    cfg: Vp8PartitionCfg<'_>,
    partitions: WebpTokenPartitions,
) -> ImgResult<(Vec<u8>, Vec<Vec<u8>>)> {
    let quality = cfg.quality;
    let use_simd = cfg.use_simd;
    let budget = cfg.budget;
    let part0_limit = cfg.part0_limit;
    let mb_cols = width.div_ceil(16);
    let mb_rows = height.div_ceil(16);
    let y_stride = mb_cols * 16;
    let uv_stride = mb_cols * 8;

    let row_state_bytes = (y_stride + 4 + uv_stride * 2 + mb_cols * 4 + mb_cols * 9) as u64;
    let base_live = cfg
        .prior_live
        .checked_add(row_state_bytes)
        .ok_or_else(|| ImgError::overflow("vp8_enc_live_bytes", None, None))?;
    budget.check_alloc_bytes(base_live)?;
    let live = Cell::new(base_live);
    let mut top_y = vec![127u8; y_stride + 4];
    let mut top_u = vec![127u8; uv_stride];
    let mut top_v = vec![127u8; uv_stride];
    let mut above_bmode = vec![0u8; mb_cols * 4];
    let mut above_nz = vec![[0u8; 9]; mb_cols];

    let q_idx = quality_to_qindex(quality);
    let qi = usize::from(q_idx);
    let y1_dc = DC_QLOOKUP[qi] as u16;
    let y1_ac = AC_QLOOKUP[qi] as u16;
    let y2_dc = (i32::from(DC_QLOOKUP[qi]) * 2) as u16;
    let y2_ac = (i32::from(AC_QLOOKUP[qi]) * 155 / 100).max(8) as u16;
    let uv_dc = (DC_QLOOKUP[qi] as u16).min(132);
    let uv_ac = AC_QLOOKUP[qi] as u16;

    // Deadzone rounding biases (units of 1/256 step): slightly tighter for DC, wider for AC.
    let q_y1 = QuantSet::new(y1_dc, y1_ac, 104, 88);
    let q_y2 = QuantSet::new(y2_dc, y2_ac, 112, 96);
    let q_uv = QuantSet::new(uv_dc, uv_ac, 104, 84);

    let lf_level = if q_idx <= 4 {
        0u32
    } else {
        (u32::from(q_idx) * 3 / 8).clamp(4, 48)
    };

    let total_mbs = mb_cols.saturating_mul(mb_rows);
    let cap_limit = budget
        .max_live_bytes
        .min(budget.max_total_bytes)
        .min(isize::MAX as u64);
    let rem_live = cap_limit.saturating_sub(base_live);
    let mut p0_init = (total_mbs * 2 + 256).min(part0_limit);
    let mut p1_init = (width.saturating_mul(height) / 4).max(256);
    if (p0_init as u64).saturating_add(p1_init as u64) > rem_live / 2 {
        let quarter = usize::try_from(rem_live / 4).unwrap_or(usize::MAX);
        p0_init = p0_init.min(quarter);
        p1_init = p1_init.min(quarter);
    }
    let num_parts = partitions.count();
    let mut p0 = BoolEncoder::new(p0_init, budget, &live, Some(part0_limit))?;
    let per_part_init = p1_init / num_parts;
    let mut token_parts = Vec::with_capacity(num_parts);
    for _ in 0..num_parts {
        token_parts.push(BoolEncoder::new(per_part_init, budget, &live, None)?);
    }

    // Compressed keyframe header (RFC 6386 §9.2–9.11).
    p0.put_bit(false)?; // color_space = 0 (BT.601 YUV)
    p0.put_bit(false)?; // clamping_type = 0 (clamp to [0, 255])
    p0.put_bit(false)?; // segmentation_enabled = 0
    p0.put_bit(false)?; // filter_type = 0 (normal)
    p0.put_uint(lf_level, 6)?;
    p0.put_uint(0, 3)?; // sharpness = 0
    p0.put_bit(false)?; // loop_filter_adj_enable = 0
    p0.put_uint(u32::from(partitions.log2()), 2)?; // log2_nbr_of_dct_partitions (RFC 6386 §9.5)
    p0.put_uint(u32::from(q_idx), 7)?;
    for _ in 0..5 {
        p0.put_bit(false)?; // zero y1_dc, y2_dc, y2_ac, uv_dc, uv_ac deltas
    }
    p0.put_bit(false)?; // refresh_entropy_probs = 0
    for t_upd in &COEFF_UPDATE_PROBS {
        for b_upd in t_upd {
            for c_upd in b_upd {
                for &up in c_upd {
                    p0.put_bool(false, up)?;
                }
            }
        }
    }
    p0.put_bit(true)?; // mb_no_skip_coeff = 1
    p0.put_uint(u32::from(DEFAULT_SKIP_PROB), 8)?;

    let sv = SrcView {
        data,
        width,
        height,
        channels: usize::from(layout.channel_count()),
        is_gray: matches!(layout, ChannelLayout::Gray | ChannelLayout::GrayAlpha),
        use_simd,
    };

    // Penalty approximating ~40 bits of 16 `intra_bmode` signaling in SAD units.
    let i4_penalty = 192u32 + u32::from(y1_ac) * 14;
    // Map I16 mode index (0=DC, 1=V, 2=H, 3=TM) to RFC 6386 `intra_bmode` context.
    const I16_TO_BMODE: [u8; 4] = [0, 2, 3, 1];

    let mut src_y = [0u8; 256];
    let mut src_u = [0u8; 64];
    let mut src_v = [0u8; 64];
    let mut pred_y = [0u8; 256];
    let mut pred_u = [0u8; 64];
    let mut pred_v = [0u8; 64];
    let mut scratch = [0u8; 17 * MB_SCRATCH_STRIDE];
    let mut i4 = I4Result {
        bmodes: [0; 16],
        levels: [[0; 16]; 16],
        masks: [0; 16],
        any_nz: false,
    };
    let mut y_dct = [[0i16; 16]; 16];
    let mut y_levels = [[0i16; 16]; 16];
    let mut y_masks = [0u16; 16];
    let mut y2_levels = [0i16; 16];
    let mut uv_levels = [[0i16; 16]; 8];
    let mut uv_masks = [0u16; 8];
    let mut dq = [0i32; 16];
    let mut c_dct = [0i16; 16];

    for mb_y in 0..mb_rows {
        let p1 = &mut token_parts[mb_y & (num_parts - 1)];
        let has_top = mb_y > 0;
        let mut left_bmode = [0u8; 4];
        let mut left_nz = [0u8; 9];
        let mut left_y = [129u8; 16];
        let mut left_u = [129u8; 8];
        let mut left_v = [129u8; 8];
        let border_tl = if has_top { 129u8 } else { 127u8 };
        let mut tl_y = border_tl;
        let mut tl_u = border_tl;
        let mut tl_v = border_tl;

        for mb_x in 0..mb_cols {
            let has_left = mb_x > 0;
            let x0 = mb_x * 16;
            let ux0 = mb_x * 8;
            load_mb_yuv(sv, x0, mb_y * 16, &mut src_y, &mut src_u, &mut src_v);

            let mut top_y16 = [0u8; 16];
            top_y16.copy_from_slice(&top_y[x0..x0 + 16]);
            let dc_y = dc_val::<16, 4>(&top_y16, &left_y, has_top, has_left);
            let (i16_mode, i16_sad) =
                pick_intra16(&src_y, &top_y16, &left_y, tl_y, dc_y, use_simd, &mut pred_y);

            let p0_est = p0.estimated_len();
            if p0_est > part0_limit {
                return Err(part0_overflow_err(part0_limit, p0_est as u64));
            }
            // Worst-case I16 MB in part0 is ~10.4 bits (skip 3.0 + ymode 3.57 + uv_mode 3.83);
            // reserve 1.5 bytes per remaining MB plus current B_PRED headroom so large noisy
            // frames drop back to I16 instead of overflowing the 19-bit partition-0 limit.
            let rem_mbs = total_mbs - (mb_y * mb_cols + mb_x) - 1;
            let i16_reserve = rem_mbs.saturating_mul(3).div_ceil(2);
            let allow_i4 = p0_est
                .saturating_add(VP8_PART0_I4_MARGIN)
                .saturating_add(i16_reserve)
                <= part0_limit;
            let use_i4 = if allow_i4 && i16_sad > i4_penalty {
                scratch[0] = tl_y;
                scratch[1..21].copy_from_slice(&top_y[x0..x0 + 20]);
                for (r, &lv) in left_y.iter().enumerate() {
                    scratch[(r + 1) * MB_SCRATCH_STRIDE] = lv;
                }
                let ar = [scratch[17], scratch[18], scratch[19], scratch[20]];
                for row in [4usize, 8, 12] {
                    let base = row * MB_SCRATCH_STRIDE + 17;
                    scratch[base..base + 4].copy_from_slice(&ar);
                }
                try_encode_i4(
                    &src_y,
                    &mut scratch,
                    &q_y1,
                    i16_sad - i4_penalty,
                    use_simd,
                    &mut i4,
                )
            } else {
                false
            };

            let mut y2_mask = 0u16;
            let mut luma_nz = false;
            if use_i4 {
                luma_nz = i4.any_nz;
                for (r, ly) in left_y.iter_mut().enumerate() {
                    *ly = scratch[(r + 1) * MB_SCRATCH_STRIDE + 16];
                }
                tl_y = top_y[x0 + 15];
                let bot = 16 * MB_SCRATCH_STRIDE + 1;
                top_y[x0..x0 + 16].copy_from_slice(&scratch[bot..bot + 16]);
            } else {
                fdct_4x4_16x16(&src_y, &pred_y, use_simd, &mut y_dct);
                let mut dcs = [0i16; 16];
                for (k, blk) in y_dct.iter().enumerate() {
                    dcs[k] = blk[0];
                }
                let mut wht32 = [0i32; 16];
                fwht_4x4(&dcs, use_simd, &mut wht32);
                let mut wht16 = [0i16; 16];
                for (d, &s) in wht16.iter_mut().zip(&wht32) {
                    *d = s.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
                }
                let mut y2_dq = [0i32; 16];
                y2_mask = quantize_4x4(&wht16, &q_y2, false, use_simd, &mut y2_levels, &mut y2_dq);
                let mut y2_dc_rec = [0i32; 16];
                if y2_mask != 0 {
                    luma_nz = true;
                    iwht_4x4(&y2_dq, &mut y2_dc_rec);
                }
                for by in 0..4 {
                    for bx in 0..4 {
                        let k = by * 4 + bx;
                        let m = quantize_4x4(
                            &y_dct[k],
                            &q_y1,
                            true,
                            use_simd,
                            &mut y_levels[k],
                            &mut dq,
                        );
                        y_masks[k] = m;
                        luma_nz |= m != 0;
                        // Only bottom row and right column feed subsequent intra predictions.
                        if by == 3 || bx == 3 {
                            dq[0] = y2_dc_rec[k];
                            recon_4x4(&mut pred_y[by * 64 + bx * 4..], 16, &dq, m != 0, use_simd);
                        }
                    }
                }
                for (r, ly) in left_y.iter_mut().enumerate() {
                    *ly = pred_y[r * 16 + 15];
                }
                tl_y = top_y[x0 + 15];
                top_y[x0..x0 + 16].copy_from_slice(&pred_y[15 * 16..16 * 16]);
            }

            // Chroma 8x8 U and V share one `uv_mode` (RFC 6386 §11.3).
            let mut top_u8 = [0u8; 8];
            let mut top_v8 = [0u8; 8];
            top_u8.copy_from_slice(&top_u[ux0..ux0 + 8]);
            top_v8.copy_from_slice(&top_v[ux0..ux0 + 8]);
            let dc_u = dc_val::<8, 3>(&top_u8, &left_u, has_top, has_left);
            let dc_v = dc_val::<8, 3>(&top_v8, &left_v, has_top, has_left);
            let mut uv_sads = [0u32; 4];
            score_and_tm_8x8(
                &src_u,
                &top_u8,
                &left_u,
                tl_u,
                dc_u,
                &mut pred_u,
                &mut uv_sads,
            );
            score_and_tm_8x8(
                &src_v,
                &top_v8,
                &left_v,
                tl_v,
                dc_v,
                &mut pred_v,
                &mut uv_sads,
            );
            let mut uv_mode = 0u8;
            let mut best_uv = uv_sads[0];
            for (m, &s) in uv_sads.iter().enumerate().skip(1) {
                if s < best_uv {
                    best_uv = s;
                    uv_mode = m as u8;
                }
            }
            fill_pred_8x8(uv_mode, &top_u8, &left_u, dc_u, &mut pred_u);
            fill_pred_8x8(uv_mode, &top_v8, &left_v, dc_v, &mut pred_v);

            let mut chroma_nz = false;
            for (src_c, pred_c, top_c, left_c, tl_c, base) in [
                (
                    &src_u,
                    &mut pred_u,
                    &mut top_u,
                    &mut left_u,
                    &mut tl_u,
                    0usize,
                ),
                (
                    &src_v,
                    &mut pred_v,
                    &mut top_v,
                    &mut left_v,
                    &mut tl_v,
                    4usize,
                ),
            ] {
                for by in 0..2 {
                    for bx in 0..2 {
                        let off = by * 32 + bx * 4;
                        let k = base + by * 2 + bx;
                        fdct_4x4(&src_c[off..], 8, &pred_c[off..], 8, use_simd, &mut c_dct);
                        let m = quantize_4x4(
                            &c_dct,
                            &q_uv,
                            false,
                            use_simd,
                            &mut uv_levels[k],
                            &mut dq,
                        );
                        uv_masks[k] = m;
                        chroma_nz |= m != 0;
                        if m != 0 && (by == 1 || bx == 1) {
                            recon_4x4(&mut pred_c[off..], 8, &dq, (m & !1) != 0, use_simd);
                        }
                    }
                }
                for (r, lc) in left_c.iter_mut().enumerate() {
                    *lc = pred_c[r * 8 + 7];
                }
                *tl_c = top_c[ux0 + 7];
                top_c[ux0..ux0 + 8].copy_from_slice(&pred_c[56..64]);
            }

            // Emit macroblock header into partition 0.
            let skip = !luma_nz && !chroma_nz;
            p0.put_bool(skip, DEFAULT_SKIP_PROB)?;
            let ab = &mut above_bmode[mb_x * 4..mb_x * 4 + 4];
            if use_i4 {
                write_kf_ymode(&mut p0, 4)?;
                for (by, lb) in left_bmode.iter_mut().enumerate() {
                    for (bx, ab_slot) in ab.iter_mut().enumerate() {
                        let bm = i4.bmodes[by * 4 + bx];
                        let a = usize::from(*ab_slot);
                        let l = usize::from(*lb);
                        write_bmode(&mut p0, bm, &KF_BMODE_PROB[a][l])?;
                        *ab_slot = bm;
                        *lb = bm;
                    }
                }
            } else {
                write_kf_ymode(&mut p0, i16_mode)?;
                let bm = I16_TO_BMODE[usize::from(i16_mode)];
                ab.fill(bm);
                left_bmode.fill(bm);
            }
            write_kf_uv_mode(&mut p0, uv_mode)?;

            // Emit residual tokens into partition 1.
            let anz = &mut above_nz[mb_x];
            if skip {
                anz[..8].fill(0);
                left_nz[..8].fill(0);
                if !use_i4 {
                    anz[8] = 0;
                    left_nz[8] = 0;
                }
            } else {
                if use_i4 {
                    let yp = &FAST_COEFF_PROBS[3];
                    for (by, lnz) in left_nz.iter_mut().enumerate().take(4) {
                        for (bx, an) in anz.iter_mut().enumerate().take(4) {
                            let k = by * 4 + bx;
                            let ctx = usize::from(*an + *lnz);
                            let nz = write_block(p1, yp, &i4.levels[k], i4.masks[k], 0, ctx)?;
                            *an = nz;
                            *lnz = nz;
                        }
                    }
                } else {
                    let y2_ctx = usize::from(anz[8] + left_nz[8]);
                    let y2_nz =
                        write_block(p1, &FAST_COEFF_PROBS[1], &y2_levels, y2_mask, 0, y2_ctx)?;
                    anz[8] = y2_nz;
                    left_nz[8] = y2_nz;
                    let yp = &FAST_COEFF_PROBS[0];
                    for (by, lnz) in left_nz.iter_mut().enumerate().take(4) {
                        for (bx, an) in anz.iter_mut().enumerate().take(4) {
                            let k = by * 4 + bx;
                            let ctx = usize::from(*an + *lnz);
                            let nz = write_block(p1, yp, &y_levels[k], y_masks[k], 1, ctx)?;
                            *an = nz;
                            *lnz = nz;
                        }
                    }
                }
                let uvp = &FAST_COEFF_PROBS[2];
                for (base, ctx_base) in [(0usize, 4usize), (4, 6)] {
                    for by in 0..2 {
                        for bx in 0..2 {
                            let k = base + by * 2 + bx;
                            let ctx = usize::from(anz[ctx_base + bx] + left_nz[ctx_base + by]);
                            let nz = write_block(p1, uvp, &uv_levels[k], uv_masks[k], 0, ctx)?;
                            anz[ctx_base + bx] = nz;
                            left_nz[ctx_base + by] = nz;
                        }
                    }
                }
            }
        }

        let right_px = top_y[y_stride - 1];
        top_y[y_stride..y_stride + 4].fill(right_px);
    }

    let p0_bytes = p0.finish()?;
    let mut out_parts = Vec::with_capacity(num_parts);
    for enc in token_parts {
        out_parts.push(enc.finish()?);
    }
    Ok((p0_bytes, out_parts))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::webp_codec::decode_webp;

    fn make_noisy_rgb(w: usize, h: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(w * h * 3);
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        for y in 0..h {
            for x in 0..w {
                // Strong 4x4-scale directional edges + noise to trigger B_PRED heavily.
                let bx = (x >> 2) & 3;
                let by = (y >> 2) & 3;
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                let edge = if ((x + y * (bx + 1)) & 3) < 2 {
                    220u8
                } else {
                    20u8
                };
                let v = if (bx ^ by) & 1 == 0 {
                    edge
                } else {
                    (s & 0xFF) as u8
                };
                out.push(v);
                out.push(v.wrapping_add(((s >> 8) & 0x1F) as u8));
                out.push(v.wrapping_sub(((s >> 16) & 0x1F) as u8));
            }
        }
        out
    }

    fn wrap_simple_vp8(w: u32, h: u32, p0: &[u8], p1: &[u8]) -> Vec<u8> {
        let vp8_len = 10 + p0.len() + p1.len();
        let total = 12 + padded_chunk_wire(vp8_len) as usize;
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&((total - 8) as u32).to_le_bytes());
        out.extend_from_slice(b"WEBP");
        out.extend_from_slice(b"VP8 ");
        out.extend_from_slice(&(vp8_len as u32).to_le_bytes());
        let tag = (1u32 << 4) | ((p0.len() as u32) << 5);
        write_u24_le(&mut out, tag);
        out.extend_from_slice(&[0x9D, 0x01, 0x2A]);
        out.extend_from_slice(&(w as u16).to_le_bytes());
        out.extend_from_slice(&(h as u16).to_le_bytes());
        out.extend_from_slice(p0);
        out.extend_from_slice(p1);
        if (vp8_len & 1) != 0 {
            out.push(0);
        }
        out
    }

    #[test]
    fn vp8_part0_guard_suppresses_i4_and_fails_fast() {
        let (w, h) = (256usize, 256usize);
        let data = make_noisy_rgb(w, h);
        let budget = ResourceBudget::default();

        let (p0_full, _p1_full) = encode_vp8_partitions(
            &data,
            w,
            h,
            ChannelLayout::Rgb,
            Vp8PartitionCfg {
                quality: 90,
                use_simd: false,
                prior_live: 0,
                part0_limit: VP8_MAX_PART0_BYTES,
                budget: &budget,
            },
        )
        .expect("unbounded part0 encode");
        assert!(
            p0_full.len() > 700,
            "expected noisy 256x256 frame to emit substantial B_PRED part0, got {}",
            p0_full.len()
        );

        // Pick a limit strictly below `p0_full` that still accommodates I16 fallback.
        let cap = (p0_full.len() * 3 / 4).max(600);
        assert!(cap < p0_full.len());
        let (p0_cap, p1_cap) = encode_vp8_partitions(
            &data,
            w,
            h,
            ChannelLayout::Rgb,
            Vp8PartitionCfg {
                quality: 90,
                use_simd: false,
                prior_live: 0,
                part0_limit: cap,
                budget: &budget,
            },
        )
        .expect("capped part0 encode should suppress I4 and succeed");
        assert!(p0_cap.len() <= cap, "{} > {cap}", p0_cap.len());
        assert!(p0_cap.len() < p0_full.len());

        let (p0_simd, p1_simd) = encode_vp8_partitions(
            &data,
            w,
            h,
            ChannelLayout::Rgb,
            Vp8PartitionCfg {
                quality: 90,
                use_simd: cfg!(feature = "simd"),
                prior_live: 0,
                part0_limit: cap,
                budget: &budget,
            },
        )
        .expect("capped part0 simd encode");
        assert_eq!(p0_cap, p0_simd);
        assert_eq!(p1_cap, p1_simd);

        let webp = wrap_simple_vp8(w as u32, h as u32, &p0_cap, &p1_cap);
        let dec = decode_webp(&webp, &budget).expect("capped VP8 must decode cleanly");
        assert_eq!(dec.dimensions(), (w as u32, h as u32));

        // A cap too small even for all-I16 fails fast right as part0 crosses `tiny_cap`.
        let tiny_cap = 64usize;
        let err = encode_vp8_partitions(
            &data,
            w,
            h,
            ChannelLayout::Rgb,
            Vp8PartitionCfg {
                quality: 90,
                use_simd: false,
                prior_live: 0,
                part0_limit: tiny_cap,
                budget: &budget,
            },
        )
        .expect_err("tiny part0 cap must fail fast");
        assert!(
            matches!(
                err,
                ImgError::MalformedContainer {
                    limit: Some(l),
                    observed: Some(act),
                    ..
                } if l == tiny_cap as u64 && act > tiny_cap as u64 && act <= (tiny_cap + 16) as u64
            ),
            "expected early abort near {tiny_cap}, got {err:?}"
        );
    }

    #[test]
    fn vp8_joint_live_budget_accounts_for_prior_row_state_and_both_partitions() {
        let (w, h) = (128usize, 128usize);
        let data = make_noisy_rgb(w, h);
        let def = ResourceBudget::default();
        let (p0, p1) = encode_vp8_partitions(
            &data,
            w,
            h,
            ChannelLayout::Rgb,
            Vp8PartitionCfg {
                quality: 85,
                use_simd: false,
                prior_live: 0,
                part0_limit: VP8_MAX_PART0_BYTES,
                budget: &def,
            },
        )
        .expect("reference encode");
        let mb_cols = w.div_ceil(16);
        let row_state = (mb_cols * 16 + 4 + mb_cols * 16 + mb_cols * 4 + mb_cols * 9) as u64;
        let prior_live = 4_096u64;
        let sum = prior_live + row_state + p0.len() as u64 + p1.len() as u64;
        // Larger than each individual piece, but smaller than the combined live sum.
        let tight_limit = sum - 16;
        assert!(tight_limit > p1.len() as u64 && tight_limit > p0.len() as u64);
        assert!(tight_limit > prior_live && tight_limit > row_state);
        let tight = ResourceBudget {
            max_live_bytes: tight_limit,
            ..ResourceBudget::default()
        };
        let err = encode_vp8_partitions(
            &data,
            w,
            h,
            ChannelLayout::Rgb,
            Vp8PartitionCfg {
                quality: 85,
                use_simd: false,
                prior_live,
                part0_limit: VP8_MAX_PART0_BYTES,
                budget: &tight,
            },
        )
        .expect_err("joint live budget must reject p0 + p1 + prior_live + row_state overflow");
        assert!(matches!(err, ImgError::BudgetExceeded { .. }), "{err:?}");

        // Also verify public RGBA path accounts for ALPH chunk and succeeds with ample budget.
        let mut rgba = Vec::with_capacity(w * h * 4);
        for (i, px) in data.as_chunks::<3>().0.iter().enumerate() {
            rgba.extend_from_slice(&[px[0], px[1], px[2], ((i * 73 + 19) & 0xFF) as u8]);
        }
        let spec = ImageSpec::new(w as u32, h as u32, libimg_core::PixelFormat::RGBA8)
            .expect("valid rgba8 spec");
        let ok = encode_webp_lossy_with_budget(&spec, &rgba, WebpLossyOptions::default(), &def)
            .expect("rgba lossy encode");
        let dec = decode_webp(&ok, &def).expect("rgba lossy decode");
        assert_eq!(dec.dimensions(), (w as u32, h as u32));
        for (i, px) in dec.data.as_chunks::<4>().0.iter().enumerate() {
            assert_eq!(px[3], rgba[i * 4 + 3]);
        }
    }
}
