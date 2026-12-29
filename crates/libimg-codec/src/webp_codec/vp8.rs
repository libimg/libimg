//! Clean-room IETF RFC 6386 VP8 lossy keyframe decoder.
//!
//! Decodes intra-only VP8 keyframes (`1..=8` token partitions, segmentation,
//! `I16x16`/`I4x4`/chroma intra prediction, 4x4 inverse WHT and IDCT, normal
//! and simple loop filters) through a streaming two-macroblock-row strip
//! buffer with ITU-R BT.601 centered 9:3:3:1 YUV420-to-RGB conversion.

use libimg_core::{ImgError, ImgResult};

use super::LiveBudget;
use super::vp8_tables::{
    AC_QLOOKUP, COEFF_BANDS, COEFF_UPDATE_PROBS, DC_QLOOKUP, DEFAULT_COEFF_PROBS, KF_BMODE_PROB,
    KF_UV_MODE_PROB, KF_YMODE_PROB, PCAT1, PCAT2, PCAT3, PCAT4, PCAT5, PCAT6, ZIGZAG,
};

const COSPI8SQRT2MINUS1: i32 = 20_091;
const SINPI8SQRT2: i32 = 35_468;
/// Maximum `|coeff|` for which 4x4 IDCT stays strictly inside `i32`:
/// `|tmp| <= 10_000 * 3.848 = 38_479`, `38_479 * 35_468 = 1_364_773_172 < i32::MAX`.
const IDCT_I32_SAFE_MAX: u32 = 10_000;
const MAX_PARTITIONS: usize = 8;
const MAX_SEGMENTS: usize = 4;
pub(super) const MB_SCRATCH_STRIDE: usize = 24;

// RFC 6386 §11.3 `intra_bmode` enum ordering (matches `KF_BMODE_PROB` indices).
const B_DC_PRED: u8 = 0;
const B_TM_PRED: u8 = 1;
const B_VE_PRED: u8 = 2;
const B_HE_PRED: u8 = 3;
const B_LD_PRED: u8 = 4;
const B_RD_PRED: u8 = 5;
const B_VR_PRED: u8 = 6;
const B_VL_PRED: u8 = 7;
const B_HD_PRED: u8 = 8;
const B_HU_PRED: u8 = 9;

#[derive(Clone, Copy, PartialEq, Eq)]
enum MbMode {
    Dc,
    V,
    H,
    Tm,
    BPred,
}

impl MbMode {
    #[inline]
    fn as_bmode(self) -> u8 {
        match self {
            Self::Dc | Self::BPred => B_DC_PRED,
            Self::Tm => B_TM_PRED,
            Self::V => B_VE_PRED,
            Self::H => B_HE_PRED,
        }
    }
}

pub(super) const VP8_NORM_SHIFT: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut i = 1usize;
    while i < 256 {
        t[i] = (i as u8).leading_zeros() as u8;
        i += 1;
    }
    t
};

pub(super) const VP8_NORM_RM1: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut i = 1usize;
    while i < 256 {
        let s = (i as u8).leading_zeros();
        t[i] = ((i << s) - 1) as u8;
        i += 1;
    }
    t
};

/// 64-bit MSB-first RFC 6386 §7 boolean entropy decoder.
///
/// The active 8-bit interval value occupies bits `56..=63` of `value`; `bits`
/// counts valid lookahead bits buffered below bit 56 (negative when the active
/// byte needs refill or has shifted past the end of the slice).
#[derive(Clone, Copy)]
struct BoolDecoder<'a> {
    data: &'a [u8],
    pos: usize,
    value: u64,
    /// `range - 1`, always in `127..=254` (corresponding to RFC 6386 `range` in `128..=255`).
    range_m1: u32,
    bits: i32,
    eof: bool,
}

impl<'a> BoolDecoder<'a> {
    #[inline]
    fn new(data: &'a [u8]) -> Self {
        let mut br = Self {
            data,
            pos: 0,
            value: 0,
            range_m1: 254,
            bits: -8,
            eof: false,
        };
        br.refill();
        br
    }

    #[cold]
    #[inline(never)]
    fn refill(&mut self) {
        if self.bits >= -8
            && let Some(chunk) = self.data.get(self.pos..self.pos + 8)
        {
            // `self.bits` is in `-8..=-1`, so `56 + (-self.bits)` low bits are free.
            let mut raw = [0u8; 8];
            raw.copy_from_slice(chunk);
            let word = u64::from_be_bytes(raw) >> 8;
            let shift = (-self.bits) as u32;
            self.value |= word << shift;
            self.pos += 7;
            self.bits += 56;
            return;
        }
        self.refill_slow();
    }

    #[cold]
    #[inline(never)]
    fn refill_slow(&mut self) {
        while self.pos < self.data.len() && self.bits <= 48 {
            let shift = (48 - self.bits) as u32;
            self.value |= u64::from(self.data[self.pos]) << shift;
            self.pos += 1;
            self.bits += 8;
        }
        // RFC 6386 §7 pads trailing reads with zero bits, allowing a valid
        // minimal flush at partition end; once more than 16 bits past the last
        // real byte have been consumed, flag truncation.
        if self.pos == self.data.len() && self.bits < -16 {
            self.eof = true;
            self.bits = -16;
        }
    }

    #[cold]
    #[inline(never)]
    fn refill_vb(&mut self, value: u64, bits: i32) -> (u64, i32) {
        self.value = value;
        self.bits = bits;
        self.refill();
        (self.value, self.bits)
    }

    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    fn step_bool(value: &mut u64, range_m1: &mut u32, bits: &mut i32, prob: u8) -> bool {
        use core::hint::select_unpredictable;
        let r = *range_m1;
        let v = *value;
        let s = (r * u32::from(prob)) >> 8;
        let split = s + 1;
        let big_split = u64::from(split) << 56;
        let bit = v >= big_split;
        let new_r = select_unpredictable(bit, r - s, split);
        let nv = select_unpredictable(bit, v.wrapping_sub(big_split), v);
        // `new_r` is strictly in `1..=254`, so `shift` is in `0..=7`.
        let idx = (new_r & 0xFF) as usize;
        let shift = u32::from(VP8_NORM_SHIFT[idx]);
        *range_m1 = u32::from(VP8_NORM_RM1[idx]);
        *value = nv << shift;
        *bits -= shift as i32;
        bit
    }

    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    fn step_bit(value: &mut u64, range_m1: &mut u32, bits: &mut i32) -> bool {
        use core::hint::select_unpredictable;
        // `prob = 128`: `(range_m1 * 128) >> 8 == range_m1 >> 1` and `new_r` is in `64..=128`
        // (`128` only when `range_m1 == 254 && !bit`).
        let r = *range_m1;
        let v = *value;
        let s = r >> 1;
        let split = s + 1;
        let big_split = u64::from(split) << 56;
        let bit = v >= big_split;
        let new_r = select_unpredictable(bit, r - s, split);
        let nv = select_unpredictable(bit, v.wrapping_sub(big_split), v);
        let sh = 1 - (new_r >> 7);
        *range_m1 = (new_r << sh) - 1;
        *value = nv << sh;
        *bits -= sh as i32;
        bit
    }

    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    fn read_bool(&mut self, prob: u8) -> bool {
        if self.bits < 0 {
            self.refill();
        }
        Self::step_bool(&mut self.value, &mut self.range_m1, &mut self.bits, prob)
    }

    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    fn read_bit(&mut self) -> bool {
        if self.bits < 0 {
            self.refill();
        }
        Self::step_bit(&mut self.value, &mut self.range_m1, &mut self.bits)
    }

    #[inline]
    fn read_uint(&mut self, n: u32) -> u32 {
        let mut v = 0u32;
        for _ in 0..n {
            v = (v << 1) | u32::from(self.read_bit());
        }
        v
    }

    #[inline]
    fn read_int(&mut self, n: u32) -> i32 {
        let v = self.read_uint(n) as i32;
        if self.read_bit() { -v } else { v }
    }

    #[inline]
    fn maybe_read_int(&mut self, n: u32) -> i32 {
        if self.read_bit() { self.read_int(n) } else { 0 }
    }

    #[inline]
    fn read_extra(&mut self, probs: &[u8]) -> i32 {
        let mut v = 0i32;
        for &p in probs {
            v = (v << 1) | i32::from(self.read_bool(p));
        }
        v
    }

    #[inline]
    fn is_eof(&self) -> bool {
        self.eof
    }
}

#[derive(Clone, Copy)]
struct SegmentHeader {
    enabled: bool,
    update_map: bool,
    abs: bool,
    quant_idx: [i32; MAX_SEGMENTS],
    lf_level: [i32; MAX_SEGMENTS],
    tree_probs: [u8; 3],
}

#[derive(Clone, Copy)]
struct LoopFilterHeader {
    use_simple: bool,
    level: i32,
    sharpness: i32,
    delta_enabled: bool,
    ref_delta: [i32; 4],
    mode_delta: [i32; 4],
}

#[derive(Clone, Copy)]
struct Dequant {
    y1: [i32; 2],
    y2: [i32; 2],
    uv: [i32; 2],
}

#[derive(Clone, Copy, Default)]
struct LfParams {
    level: u8,
    interior: u8,
    hev: u8,
    mb_limit: u8,
    sub_limit: u8,
}

#[derive(Clone, Copy, Default)]
struct MbLfInfo {
    params: LfParams,
    filter_subblocks: bool,
}

#[derive(Clone, Copy)]
struct BlockResult {
    /// True if at least one non-EOB token was decoded (RFC 6386 §13.3 context).
    has_token: bool,
    /// True if any AC coefficient (`c >= 1`) is non-zero.
    has_ac: bool,
    /// True if any dequantized coefficient exceeds [`IDCT_I32_SAFE_MAX`].
    needs_i64: bool,
}

struct Vp8Header<'a> {
    width: u32,
    height: u32,
    seg: SegmentHeader,
    lf: LoopFilterHeader,
    num_parts: usize,
    parts: [BoolDecoder<'a>; MAX_PARTITIONS],
    dequant: [Dequant; MAX_SEGMENTS],
    lf_params: [[LfParams; 2]; MAX_SEGMENTS],
    coeff_probs: [[[[u8; 11]; 3]; 8]; 4],
    skip_enabled: bool,
    skip_prob: u8,
}

struct StripPlanes {
    y: Vec<u8>,
    u: Vec<u8>,
    v: Vec<u8>,
}

struct EmitCtx<'a> {
    width: usize,
    height: usize,
    y_stride: usize,
    uv_stride: usize,
    y_start: usize,
    planes: &'a StripPlanes,
    above_u: Option<&'a [u8]>,
    above_v: Option<&'a [u8]>,
    below_u: Option<&'a [u8]>,
    below_v: Option<&'a [u8]>,
    preserve_alpha: bool,
    use_simd: bool,
}

struct RowPlanes<'a> {
    y: &'a [u8],
    u_near: &'a [u8],
    u_far: &'a [u8],
    v_near: &'a [u8],
    v_far: &'a [u8],
}

/// Output pixel destination layout for [`decode_vp8_into`].
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Vp8Output {
    Rgb8,
    Rgba8Opaque,
    Rgba8PreserveAlpha,
}

/// Parse the 10-byte uncompressed VP8 keyframe header (RFC 6386 §9.1).
pub(super) fn parse_vp8_uncompressed_header(
    payload: &[u8],
    offset: u64,
) -> ImgResult<(u32, u32, usize)> {
    if payload.len() < 10 {
        return Err(ImgError::malformed_bounds(
            "WebP VP8 chunk smaller than 10-byte frame header",
            Some(offset),
            10,
            payload.len() as u64,
        ));
    }
    let tag = u32::from_le_bytes([payload[0], payload[1], payload[2], 0]);
    if (tag & 1) != 0 {
        return Err(ImgError::unsupported(
            "WebP VP8 non-keyframe is not supported",
            Some(offset),
        ));
    }
    let is_experimental = ((tag >> 3) & 1) != 0;
    if is_experimental {
        return Err(ImgError::unsupported(
            "WebP VP8 experimental bitstream (version >= 4) is not supported",
            Some(offset),
        ));
    }
    let part0_sz = (tag >> 5) as usize;
    if payload[3..6] != [0x9D, 0x01, 0x2A] {
        return Err(ImgError::malformed(
            "invalid WebP VP8 keyframe start code",
            Some(offset),
        ));
    }
    let width = u32::from(u16::from_le_bytes([payload[6], payload[7]]) & 0x3FFF);
    let height = u32::from(u16::from_le_bytes([payload[8], payload[9]]) & 0x3FFF);
    if width == 0 || height == 0 {
        return Err(ImgError::malformed(
            "WebP VP8 dimensions must be strictly positive",
            Some(offset),
        ));
    }
    if part0_sz == 0 {
        return Err(ImgError::malformed(
            "WebP VP8 first data partition is empty",
            Some(offset),
        ));
    }
    let part0_end = 10usize.saturating_add(part0_sz);
    if part0_end > payload.len() {
        return Err(ImgError::malformed_bounds(
            "truncated WebP VP8 first data partition",
            Some(offset),
            part0_end as u64,
            payload.len() as u64,
        ));
    }
    Ok((width, height, part0_sz))
}

#[inline]
fn dc_q(q: i32) -> i32 {
    i32::from(DC_QLOOKUP[q.clamp(0, 127) as usize])
}

#[inline]
fn ac_q(q: i32) -> i32 {
    i32::from(AC_QLOOKUP[q.clamp(0, 127) as usize])
}

fn compute_lf_params(
    seg: &SegmentHeader,
    lf: &LoopFilterHeader,
    seg_id: usize,
    is_b_pred: bool,
) -> LfParams {
    let mut level = lf.level;
    if seg.enabled {
        level = if seg.abs {
            seg.lf_level[seg_id]
        } else {
            level + seg.lf_level[seg_id]
        };
    }
    level = level.clamp(0, 63);
    if lf.delta_enabled {
        level += lf.ref_delta[0];
        if is_b_pred {
            level += lf.mode_delta[0];
        }
    }
    level = level.clamp(0, 63);
    if level == 0 {
        return LfParams::default();
    }
    let mut interior = level;
    if lf.sharpness > 0 {
        interior >>= if lf.sharpness > 4 { 2 } else { 1 };
        interior = interior.min(9 - lf.sharpness);
    }
    interior = interior.max(1);
    let hev = i32::from(level >= 15) + i32::from(level >= 40);
    // Max `mb_limit` = (63 + 2) * 2 + 63 = 193 <= 255.
    LfParams {
        level: level as u8,
        interior: interior as u8,
        hev: hev as u8,
        mb_limit: ((level + 2) * 2 + interior) as u8,
        sub_limit: (level * 2 + interior) as u8,
    }
}

fn parse_vp8_header<'a>(
    payload: &'a [u8],
    offset: u64,
    expected_dims: (u32, u32),
) -> ImgResult<(Vp8Header<'a>, BoolDecoder<'a>)> {
    let (width, height, part0_sz) = parse_vp8_uncompressed_header(payload, offset)?;
    if (width, height) != expected_dims {
        return Err(ImgError::malformed(
            format!(
                "WebP VP8 dimensions {width}x{height} do not match expected {}x{}",
                expected_dims.0, expected_dims.1
            ),
            Some(offset),
        ));
    }

    let mut br = BoolDecoder::new(&payload[10..10 + part0_sz]);
    let color_space = br.read_bit();
    let _clamping_type = br.read_bit();
    if color_space {
        return Err(ImgError::unsupported(
            "WebP VP8 reserved color space is not supported",
            Some(offset),
        ));
    }

    // Segmentation header (RFC 6386 §9.3).
    let mut seg = SegmentHeader {
        enabled: br.read_bit(),
        update_map: false,
        abs: false,
        quant_idx: [0; MAX_SEGMENTS],
        lf_level: [0; MAX_SEGMENTS],
        tree_probs: [255; 3],
    };
    if seg.enabled {
        seg.update_map = br.read_bit();
        let update_data = br.read_bit();
        if update_data {
            seg.abs = br.read_bit();
            for q in &mut seg.quant_idx {
                *q = br.maybe_read_int(7);
            }
            for l in &mut seg.lf_level {
                *l = br.maybe_read_int(6);
            }
        }
        if seg.update_map {
            for p in &mut seg.tree_probs {
                *p = if br.read_bit() {
                    br.read_uint(8) as u8
                } else {
                    255
                };
            }
        }
    }

    // Loop filter header (RFC 6386 §9.4).
    let mut lf = LoopFilterHeader {
        use_simple: br.read_bit(),
        level: br.read_uint(6) as i32,
        sharpness: br.read_uint(3) as i32,
        delta_enabled: br.read_bit(),
        ref_delta: [0; 4],
        mode_delta: [0; 4],
    };
    if lf.delta_enabled && br.read_bit() {
        for d in &mut lf.ref_delta {
            *d = br.maybe_read_int(6);
        }
        for d in &mut lf.mode_delta {
            *d = br.maybe_read_int(6);
        }
    }

    // Token partitions (RFC 6386 §9.5).
    let num_parts = 1usize << br.read_uint(2);
    let token_data = &payload[10 + part0_sz..];
    let size_table_len = 3 * (num_parts - 1);
    if token_data.len() < size_table_len {
        return Err(ImgError::malformed_bounds(
            "truncated WebP VP8 token partition size table",
            Some(offset),
            size_table_len as u64,
            token_data.len() as u64,
        ));
    }
    let mut part_sizes = [0usize; MAX_PARTITIONS];
    let mut rem = token_data.len() - size_table_len;
    for (i, slot) in part_sizes[..num_parts - 1].iter_mut().enumerate() {
        let base = i * 3;
        let sz = u32::from_le_bytes([
            token_data[base],
            token_data[base + 1],
            token_data[base + 2],
            0,
        ]) as usize;
        if sz > rem {
            return Err(ImgError::malformed_bounds(
                "truncated WebP VP8 token partition",
                Some(offset),
                sz as u64,
                rem as u64,
            ));
        }
        *slot = sz;
        rem -= sz;
    }
    part_sizes[num_parts - 1] = rem;
    let empty = BoolDecoder::new(&[]);
    let mut parts = [empty; MAX_PARTITIONS];
    let mut cursor = size_table_len;
    for i in 0..num_parts {
        let sz = part_sizes[i];
        parts[i] = BoolDecoder::new(&token_data[cursor..cursor + sz]);
        cursor += sz;
    }

    // Quantizer indices (RFC 6386 §9.6).
    let q_index = br.read_uint(7) as i32;
    let y1_dc_d = br.maybe_read_int(4);
    let y2_dc_d = br.maybe_read_int(4);
    let y2_ac_d = br.maybe_read_int(4);
    let uv_dc_d = br.maybe_read_int(4);
    let uv_ac_d = br.maybe_read_int(4);

    // Keyframe reference header: only `refresh_entropy_probs` (RFC 6386 §9.8).
    let _refresh_entropy = br.read_bit();

    // Token probability updates (RFC 6386 §9.9 / §13.4).
    let mut coeff_probs = DEFAULT_COEFF_PROBS;
    for (t_probs, t_upd) in coeff_probs.iter_mut().zip(COEFF_UPDATE_PROBS.iter()) {
        for (b_probs, b_upd) in t_probs.iter_mut().zip(t_upd.iter()) {
            for (c_probs, c_upd) in b_probs.iter_mut().zip(b_upd.iter()) {
                for (p, &up) in c_probs.iter_mut().zip(c_upd.iter()) {
                    if br.read_bool(up) {
                        *p = br.read_uint(8) as u8;
                    }
                }
            }
        }
    }

    // Macroblock-level skip coefficient flag (RFC 6386 §9.11).
    let skip_enabled = br.read_bit();
    let skip_prob = if skip_enabled {
        br.read_uint(8) as u8
    } else {
        0
    };

    if br.is_eof() {
        return Err(ImgError::malformed(
            "truncated WebP VP8 compressed frame header",
            Some(offset),
        ));
    }

    let mut dequant = [Dequant {
        y1: [0; 2],
        y2: [0; 2],
        uv: [0; 2],
    }; MAX_SEGMENTS];
    let mut lf_params = [[LfParams::default(); 2]; MAX_SEGMENTS];
    let active_segs = if seg.enabled { MAX_SEGMENTS } else { 1 };
    for s in 0..active_segs {
        let q = if seg.enabled {
            if seg.abs {
                seg.quant_idx[s]
            } else {
                q_index + seg.quant_idx[s]
            }
        } else {
            q_index
        };
        let y2_ac = (ac_q(q + y2_ac_d) * 155 / 100).max(8);
        let uv_dc = dc_q(q + uv_dc_d).min(132);
        dequant[s] = Dequant {
            y1: [dc_q(q + y1_dc_d), ac_q(q)],
            y2: [dc_q(q + y2_dc_d) * 2, y2_ac],
            uv: [uv_dc, ac_q(q + uv_ac_d)],
        };
        if lf.level > 0 {
            lf_params[s][0] = compute_lf_params(&seg, &lf, s, false);
            lf_params[s][1] = compute_lf_params(&seg, &lf, s, true);
        }
    }

    Ok((
        Vp8Header {
            width,
            height,
            seg,
            lf,
            num_parts,
            parts,
            dequant,
            lf_params,
            coeff_probs,
            skip_enabled,
            skip_prob,
        },
        br,
    ))
}

#[inline]
fn read_segment_id(br: &mut BoolDecoder<'_>, probs: &[u8; 3]) -> usize {
    if !br.read_bool(probs[0]) {
        usize::from(br.read_bool(probs[1]))
    } else {
        2 + usize::from(br.read_bool(probs[2]))
    }
}

#[inline]
fn read_kf_ymode(br: &mut BoolDecoder<'_>) -> MbMode {
    if !br.read_bool(KF_YMODE_PROB[0]) {
        MbMode::BPred
    } else if !br.read_bool(KF_YMODE_PROB[1]) {
        if !br.read_bool(KF_YMODE_PROB[2]) {
            MbMode::Dc
        } else {
            MbMode::V
        }
    } else if !br.read_bool(KF_YMODE_PROB[3]) {
        MbMode::H
    } else {
        MbMode::Tm
    }
}

#[inline]
fn read_kf_uv_mode(br: &mut BoolDecoder<'_>) -> MbMode {
    if !br.read_bool(KF_UV_MODE_PROB[0]) {
        MbMode::Dc
    } else if !br.read_bool(KF_UV_MODE_PROB[1]) {
        MbMode::V
    } else if !br.read_bool(KF_UV_MODE_PROB[2]) {
        MbMode::H
    } else {
        MbMode::Tm
    }
}

#[inline]
fn read_bmode(br: &mut BoolDecoder<'_>, p: &[u8; 9]) -> u8 {
    if !br.read_bool(p[0]) {
        B_DC_PRED
    } else if !br.read_bool(p[1]) {
        B_TM_PRED
    } else if !br.read_bool(p[2]) {
        B_VE_PRED
    } else if !br.read_bool(p[3]) {
        if !br.read_bool(p[4]) {
            B_HE_PRED
        } else if !br.read_bool(p[5]) {
            B_RD_PRED
        } else {
            B_VR_PRED
        }
    } else if !br.read_bool(p[6]) {
        B_LD_PRED
    } else if !br.read_bool(p[7]) {
        B_VL_PRED
    } else if !br.read_bool(p[8]) {
        B_HD_PRED
    } else {
        B_HU_PRED
    }
}

#[inline(never)]
fn read_large_coeff(
    br: &mut BoolDecoder<'_>,
    value: u64,
    range_m1: u32,
    bits: i32,
    p: &[u8; 16],
) -> (u64, u64) {
    br.value = value;
    br.range_m1 = range_m1;
    br.bits = bits;
    let m = if !br.read_bool(p[6]) {
        if !br.read_bool(p[7]) {
            5 + br.read_extra(&PCAT1)
        } else {
            7 + br.read_extra(&PCAT2)
        }
    } else if !br.read_bool(p[8]) {
        if !br.read_bool(p[9]) {
            11 + br.read_extra(&PCAT3)
        } else {
            19 + br.read_extra(&PCAT4)
        }
    } else if !br.read_bool(p[10]) {
        35 + br.read_extra(&PCAT5)
    } else {
        67 + br.read_extra(&PCAT6)
    };
    let meta =
        u64::from(br.range_m1 & 0xFF) | (u64::from(br.bits as u16) << 16) | ((m as u64) << 32);
    (br.value, meta)
}

/// Decode and dequantize one 4x4 residual block (RFC 6386 §13.2–13.3).
///
/// `type_probs` is pre-expanded by coefficient index `c in 0..16` and `ctx in 0..3`
/// (padded to 16-byte rows and 4 contexts) so indexing is a pure shift with no
/// `COEFF_BANDS` indirection or `* 33` / `* 11` multiply.
#[inline]
fn decode_block(
    br: &mut BoolDecoder<'_>,
    type_probs: &[[[u8; 16]; 4]; 16],
    dq: [i32; 2],
    first: usize,
    ctx: usize,
    out: &mut [i32; 16],
) -> BlockResult {
    // At most 16 coeffs * (19 * 7 + 1) = 2144 bits (268 bytes) + 8-byte initial
    // refill + 8-byte load slack = 284 <= 288 bytes.
    if br.data.len().saturating_sub(br.pos) >= 288 && br.bits >= -8 {
        decode_block_inner::<true>(br, type_probs, dq, first, ctx, out)
    } else {
        decode_block_inner::<false>(br, type_probs, dq, first, ctx, out)
    }
}

#[inline(never)]
fn decode_block_inner<const FAST: bool>(
    br: &mut BoolDecoder<'_>,
    type_probs: &[[[u8; 16]; 4]; 16],
    dq: [i32; 2],
    first: usize,
    ctx: usize,
    out: &mut [i32; 16],
) -> BlockResult {
    let mut value = br.value;
    let mut range_m1 = br.range_m1;
    let mut bits = br.bits;
    // Inline refill to `49..=56` lookahead bits when `FAST` (`pos + 8 <= data.len()`
    // and `bits in -8..=28`); otherwise fall back to `refill_vb` for exact EOF tracking.
    macro_rules! refill_to_49 {
        () => {{
            if FAST {
                if let Some(chunk) = br.data.get(br.pos..br.pos + 8) {
                    let shift = (56 - bits) as u32;
                    let nbytes = (shift >> 3) as usize;
                    let take = (nbytes as u32) * 8;
                    let word = u64::from_be_bytes([
                        chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6],
                        chunk[7],
                    ]);
                    let masked = word & (u64::MAX << (64 - take));
                    value |= masked >> (64 - shift);
                    br.pos += nbytes;
                    bits += take as i32;
                } else {
                    (value, bits) = br.refill_vb(value, bits);
                }
            }
        }};
    }
    macro_rules! ensure0 {
        () => {{
            if bits < 0 {
                if FAST {
                    refill_to_49!();
                } else {
                    (value, bits) = br.refill_vb(value, bits);
                }
            }
        }};
    }
    // Branching boolean step that fuses the interval split with the caller's control
    // branch, avoiding a `cmov` dependency barrier from `value` into `range_m1`.
    macro_rules! if_bool {
        ($prob:expr, $on_zero:expr, $on_one:expr) => {{
            let s = (range_m1 * u32::from($prob)) >> 8;
            let split = s + 1;
            let big_split = u64::from(split) << 56;
            if value < big_split {
                let idx = (split & 0xFF) as usize;
                let sh = u32::from(VP8_NORM_SHIFT[idx]);
                range_m1 = u32::from(VP8_NORM_RM1[idx]);
                value <<= sh;
                bits -= sh as i32;
                $on_zero
            } else {
                let idx = ((range_m1 - s) & 0xFF) as usize;
                let sh = u32::from(VP8_NORM_SHIFT[idx]);
                range_m1 = u32::from(VP8_NORM_RM1[idx]);
                value = (value - big_split) << sh;
                bits -= sh as i32;
                $on_one
            }
        }};
    }
    macro_rules! if_bool_chk {
        ($prob:expr, $on_zero:expr, $on_one:expr) => {{
            if !FAST {
                ensure0!();
            }
            if_bool!($prob, $on_zero, $on_one)
        }};
    }

    let mut c = first & 15;
    let mut p = &type_probs[c][ctx & 3];
    ensure0!();
    if_bool!(
        p[0],
        {
            br.value = value;
            br.range_m1 = range_m1;
            br.bits = bits;
            return BlockResult {
                has_token: false,
                has_ac: false,
                needs_i64: false,
            };
        },
        {}
    );

    let mut last_c = 0usize;
    let mut wide = false;
    'outer: loop {
        loop {
            ensure0!();
            if_bool!(
                p[1],
                {
                    c += 1;
                    if c >= 16 {
                        break 'outer;
                    }
                    p = &type_probs[c][0];
                },
                {
                    break;
                }
            );
        }
        // `p[2], p[3], p[4], p[5], sign` consume at most `4 * 7 + 1 = 29` bits,
        // leaving `bits >= 0` before the trailing `p[0]` read.
        if FAST && bits < 29 {
            refill_to_49!();
        }
        let q = dq[usize::from(c != 0)];
        let (mag, next_ctx) = if_bool_chk!(
            p[2],
            (1, 1usize),
            if_bool_chk!(
                p[3],
                {
                    let m = if_bool_chk!(p[4], 2, {
                        if !FAST {
                            ensure0!();
                        }
                        3 + i32::from(BoolDecoder::step_bool(
                            &mut value,
                            &mut range_m1,
                            &mut bits,
                            p[5],
                        ))
                    });
                    (m, 2usize)
                },
                {
                    let (nv, meta) = read_large_coeff(br, value, range_m1, bits, p);
                    value = nv;
                    range_m1 = (meta as u32) & 0xFF;
                    bits = i32::from((meta >> 16) as i16);
                    let m = (meta >> 32) as i32;
                    // For `mag <= 4`, `max(dq) = 440` gives `4 * 440 = 1760 <= IDCT_I32_SAFE_MAX`.
                    wide |= (m * q) as u32 > IDCT_I32_SAFE_MAX;
                    if FAST && bits < 1 {
                        refill_to_49!();
                    }
                    (m, 2usize)
                }
            )
        );
        if !FAST {
            ensure0!();
        }
        let neg = BoolDecoder::step_bit(&mut value, &mut range_m1, &mut bits);
        let uval = mag * q;
        let val = core::hint::select_unpredictable(neg, -uval, uval);
        out[usize::from(ZIGZAG[c]) & 15] = val;
        last_c = c;
        c += 1;
        if c >= 16 {
            break;
        }
        p = &type_probs[c][next_ctx];
        if_bool_chk!(p[0], break, {});
    }

    br.value = value;
    br.range_m1 = range_m1;
    br.bits = bits;
    BlockResult {
        has_token: true,
        has_ac: last_c != 0,
        needs_i64: wide,
    }
}

/// 4x4 inverse Walsh-Hadamard transform for the Y2 DC block (RFC 6386 §14.3).
/// Max `|input[k]| <= 2114 * 440 = 930_160`, so `|a2| <= 14_882_560 << i32::MAX`.
#[inline]
pub(super) fn iwht_4x4(input: &[i32; 16], output: &mut [i32; 16]) {
    let mut tmp = [0i32; 16];
    for i in 0..4 {
        let a1 = input[i] + input[i + 12];
        let b1 = input[i + 4] + input[i + 8];
        let c1 = input[i + 4] - input[i + 8];
        let d1 = input[i] - input[i + 12];
        tmp[i] = a1 + b1;
        tmp[i + 4] = c1 + d1;
        tmp[i + 8] = a1 - b1;
        tmp[i + 12] = d1 - c1;
    }
    for r in 0..4 {
        let base = r * 4;
        let a1 = tmp[base] + tmp[base + 3];
        let b1 = tmp[base + 1] + tmp[base + 2];
        let c1 = tmp[base + 1] - tmp[base + 2];
        let d1 = tmp[base] - tmp[base + 3];
        output[base] = (a1 + b1 + 3) >> 3;
        output[base + 1] = (c1 + d1 + 3) >> 3;
        output[base + 2] = (a1 - b1 + 3) >> 3;
        output[base + 3] = (d1 - c1 + 3) >> 3;
    }
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn clamp_u8(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

#[inline]
pub(super) fn idct_4x4_dc_add(dst: &mut [u8], stride: usize, dc: i32) {
    let add = (dc + 4) >> 3;
    if add == 0 {
        return;
    }
    for r in 0..4 {
        let row = &mut dst[r * stride..r * stride + 4];
        row[0] = clamp_u8(i32::from(row[0]) + add);
        row[1] = clamp_u8(i32::from(row[1]) + add);
        row[2] = clamp_u8(i32::from(row[2]) + add);
        row[3] = clamp_u8(i32::from(row[3]) + add);
    }
}

/// 4x4 inverse DCT and add (RFC 6386 §14.4), safe for `|coeffs[k]| <= IDCT_I32_SAFE_MAX`.
#[inline]
pub(super) fn idct_4x4_add_i32(dst: &mut [u8], stride: usize, coeffs: &[i32; 16]) {
    let mut tmp = [0i32; 16];
    for i in 0..4 {
        let c0 = coeffs[i];
        let c1 = coeffs[i + 4];
        let c2 = coeffs[i + 8];
        let c3 = coeffs[i + 12];
        let a1 = c0 + c2;
        let b1 = c0 - c2;
        let t1 = (c1 * SINPI8SQRT2) >> 16;
        let t2 = c3 + ((c3 * COSPI8SQRT2MINUS1) >> 16);
        let c = t1 - t2;
        let t3 = c1 + ((c1 * COSPI8SQRT2MINUS1) >> 16);
        let t4 = (c3 * SINPI8SQRT2) >> 16;
        let d = t3 + t4;
        tmp[i] = a1 + d;
        tmp[i + 4] = b1 + c;
        tmp[i + 8] = b1 - c;
        tmp[i + 12] = a1 - d;
    }
    for r in 0..4 {
        let base = r * 4;
        let c0 = tmp[base];
        let c1 = tmp[base + 1];
        let c2 = tmp[base + 2];
        let c3 = tmp[base + 3];
        let a1 = c0 + c2;
        let b1 = c0 - c2;
        let t1 = (c1 * SINPI8SQRT2) >> 16;
        let t2 = c3 + ((c3 * COSPI8SQRT2MINUS1) >> 16);
        let c = t1 - t2;
        let t3 = c1 + ((c1 * COSPI8SQRT2MINUS1) >> 16);
        let t4 = (c3 * SINPI8SQRT2) >> 16;
        let d = t3 + t4;
        let row = &mut dst[r * stride..r * stride + 4];
        row[0] = clamp_u8(i32::from(row[0]) + ((a1 + d + 4) >> 3));
        row[1] = clamp_u8(i32::from(row[1]) + ((b1 + c + 4) >> 3));
        row[2] = clamp_u8(i32::from(row[2]) + ((b1 - c + 4) >> 3));
        row[3] = clamp_u8(i32::from(row[3]) + ((a1 - d + 4) >> 3));
    }
}

#[cold]
#[inline(never)]
fn idct_4x4_add_i64(dst: &mut [u8], stride: usize, coeffs: &[i32; 16]) {
    let cos = i64::from(COSPI8SQRT2MINUS1);
    let sin = i64::from(SINPI8SQRT2);
    let mut tmp = [0i64; 16];
    for i in 0..4 {
        let c0 = i64::from(coeffs[i]);
        let c1 = i64::from(coeffs[i + 4]);
        let c2 = i64::from(coeffs[i + 8]);
        let c3 = i64::from(coeffs[i + 12]);
        let a1 = c0 + c2;
        let b1 = c0 - c2;
        let c = ((c1 * sin) >> 16) - (c3 + ((c3 * cos) >> 16));
        let d = (c1 + ((c1 * cos) >> 16)) + ((c3 * sin) >> 16);
        tmp[i] = a1 + d;
        tmp[i + 4] = b1 + c;
        tmp[i + 8] = b1 - c;
        tmp[i + 12] = a1 - d;
    }
    for r in 0..4 {
        let base = r * 4;
        let c0 = tmp[base];
        let c1 = tmp[base + 1];
        let c2 = tmp[base + 2];
        let c3 = tmp[base + 3];
        let a1 = c0 + c2;
        let b1 = c0 - c2;
        let c = ((c1 * sin) >> 16) - (c3 + ((c3 * cos) >> 16));
        let d = (c1 + ((c1 * cos) >> 16)) + ((c3 * sin) >> 16);
        let row = &mut dst[r * stride..r * stride + 4];
        row[0] = (i64::from(row[0]) + ((a1 + d + 4) >> 3)).clamp(0, 255) as u8;
        row[1] = (i64::from(row[1]) + ((b1 + c + 4) >> 3)).clamp(0, 255) as u8;
        row[2] = (i64::from(row[2]) + ((b1 - c + 4) >> 3)).clamp(0, 255) as u8;
        row[3] = (i64::from(row[3]) + ((a1 - d + 4) >> 3)).clamp(0, 255) as u8;
    }
}

#[inline]
fn idct_4x4_add(
    dst: &mut [u8],
    stride: usize,
    coeffs: &[i32; 16],
    has_ac: bool,
    needs_i64: bool,
    use_simd: bool,
) {
    if !has_ac {
        idct_4x4_dc_add(dst, stride, coeffs[0]);
        return;
    }
    #[cfg(feature = "simd")]
    if use_simd {
        libimg_simd::vp8_idct_4x4_add(dst, stride, coeffs);
        return;
    }
    #[cfg(not(feature = "simd"))]
    let _ = use_simd;
    if !needs_i64 && coeffs[0].unsigned_abs() <= IDCT_I32_SAFE_MAX {
        idct_4x4_add_i32(dst, stride, coeffs);
    } else {
        idct_4x4_add_i64(dst, stride, coeffs);
    }
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn avg2(a: u8, b: u8) -> u8 {
    ((u16::from(a) + u16::from(b) + 1) >> 1) as u8
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn avg3(a: u8, b: u8, c: u8) -> u8 {
    ((u16::from(a) + 2 * u16::from(b) + u16::from(c) + 2) >> 2) as u8
}

/// Predict one 4x4 luma subblock inside the `17 x MB_SCRATCH_STRIDE` scratch buffer
/// (RFC 6386 §12.3). `off` points to `(1 + by*4, 1 + bx*4)`.
#[inline]
pub(super) fn predict_4x4(buf: &mut [u8; 17 * MB_SCRATCH_STRIDE], off: usize, mode: u8) {
    const S: usize = MB_SCRATCH_STRIDE;
    let a_off = off - S;
    let tl = buf[a_off - 1];
    let a = [
        buf[a_off],
        buf[a_off + 1],
        buf[a_off + 2],
        buf[a_off + 3],
        buf[a_off + 4],
        buf[a_off + 5],
        buf[a_off + 6],
        buf[a_off + 7],
    ];
    let l = [
        buf[off - 1],
        buf[off + S - 1],
        buf[off + 2 * S - 1],
        buf[off + 3 * S - 1],
    ];

    let rows: [[u8; 4]; 4] = match mode {
        B_DC_PRED => {
            let sum = u16::from(a[0])
                + u16::from(a[1])
                + u16::from(a[2])
                + u16::from(a[3])
                + u16::from(l[0])
                + u16::from(l[1])
                + u16::from(l[2])
                + u16::from(l[3]);
            let dc = ((sum + 4) >> 3) as u8;
            [[dc; 4]; 4]
        }
        B_TM_PRED => {
            let p = i32::from(tl);
            let mut out = [[0u8; 4]; 4];
            for r in 0..4 {
                let lr = i32::from(l[r]) - p;
                out[r] = [
                    clamp_u8(lr + i32::from(a[0])),
                    clamp_u8(lr + i32::from(a[1])),
                    clamp_u8(lr + i32::from(a[2])),
                    clamp_u8(lr + i32::from(a[3])),
                ];
            }
            out
        }
        B_VE_PRED => {
            let row = [
                avg3(tl, a[0], a[1]),
                avg3(a[0], a[1], a[2]),
                avg3(a[1], a[2], a[3]),
                avg3(a[2], a[3], a[4]),
            ];
            [row; 4]
        }
        B_HE_PRED => [
            [avg3(tl, l[0], l[1]); 4],
            [avg3(l[0], l[1], l[2]); 4],
            [avg3(l[1], l[2], l[3]); 4],
            [avg3(l[2], l[3], l[3]); 4],
        ],
        B_LD_PRED => {
            let p0 = avg3(a[0], a[1], a[2]);
            let p1 = avg3(a[1], a[2], a[3]);
            let p2 = avg3(a[2], a[3], a[4]);
            let p3 = avg3(a[3], a[4], a[5]);
            let p4 = avg3(a[4], a[5], a[6]);
            let p5 = avg3(a[5], a[6], a[7]);
            let p6 = avg3(a[6], a[7], a[7]);
            [
                [p0, p1, p2, p3],
                [p1, p2, p3, p4],
                [p2, p3, p4, p5],
                [p3, p4, p5, p6],
            ]
        }
        B_RD_PRED => {
            let p0 = avg3(l[0], tl, a[0]);
            let p1 = avg3(tl, a[0], a[1]);
            let p2 = avg3(a[0], a[1], a[2]);
            let p3 = avg3(a[1], a[2], a[3]);
            let p4 = avg3(l[1], l[0], tl);
            let p5 = avg3(l[2], l[1], l[0]);
            let p6 = avg3(l[3], l[2], l[1]);
            [
                [p0, p1, p2, p3],
                [p4, p0, p1, p2],
                [p5, p4, p0, p1],
                [p6, p5, p4, p0],
            ]
        }
        B_VR_PRED => {
            let p0 = avg2(tl, a[0]);
            let p1 = avg2(a[0], a[1]);
            let p2 = avg2(a[1], a[2]);
            let p3 = avg2(a[2], a[3]);
            let p4 = avg3(l[0], tl, a[0]);
            let p5 = avg3(tl, a[0], a[1]);
            let p6 = avg3(a[0], a[1], a[2]);
            let p7 = avg3(a[1], a[2], a[3]);
            let p8 = avg3(l[1], l[0], tl);
            let p9 = avg3(l[2], l[1], l[0]);
            [
                [p0, p1, p2, p3],
                [p4, p5, p6, p7],
                [p8, p0, p1, p2],
                [p9, p4, p5, p6],
            ]
        }
        B_VL_PRED => {
            let p0 = avg2(a[0], a[1]);
            let p1 = avg2(a[1], a[2]);
            let p2 = avg2(a[2], a[3]);
            let p3 = avg2(a[3], a[4]);
            let p4 = avg3(a[0], a[1], a[2]);
            let p5 = avg3(a[1], a[2], a[3]);
            let p6 = avg3(a[2], a[3], a[4]);
            let p7 = avg3(a[3], a[4], a[5]);
            let p8 = avg3(a[4], a[5], a[6]);
            let p9 = avg3(a[5], a[6], a[7]);
            [
                [p0, p1, p2, p3],
                [p4, p5, p6, p7],
                [p1, p2, p3, p8],
                [p5, p6, p7, p9],
            ]
        }
        B_HD_PRED => {
            let p0 = avg2(l[0], tl);
            let p1 = avg3(l[0], tl, a[0]);
            let p2 = avg3(tl, a[0], a[1]);
            let p3 = avg3(a[0], a[1], a[2]);
            let p4 = avg2(l[1], l[0]);
            let p5 = avg3(l[1], l[0], tl);
            let p6 = avg2(l[2], l[1]);
            let p7 = avg3(l[2], l[1], l[0]);
            let p8 = avg2(l[3], l[2]);
            let p9 = avg3(l[3], l[2], l[1]);
            [
                [p0, p1, p2, p3],
                [p4, p5, p0, p1],
                [p6, p7, p4, p5],
                [p8, p9, p6, p7],
            ]
        }
        _ => {
            // B_HU_PRED (only remaining value emitted by `read_bmode`).
            let p0 = avg2(l[0], l[1]);
            let p1 = avg3(l[0], l[1], l[2]);
            let p2 = avg2(l[1], l[2]);
            let p3 = avg3(l[1], l[2], l[3]);
            let p4 = avg2(l[2], l[3]);
            let p5 = avg3(l[2], l[3], l[3]);
            let p6 = l[3];
            [
                [p0, p1, p2, p3],
                [p2, p3, p4, p5],
                [p4, p5, p6, p6],
                [p6, p6, p6, p6],
            ]
        }
    };

    buf[off..off + 4].copy_from_slice(&rows[0]);
    buf[off + S..off + S + 4].copy_from_slice(&rows[1]);
    buf[off + 2 * S..off + 2 * S + 4].copy_from_slice(&rows[2]);
    buf[off + 3 * S..off + 3 * S + 4].copy_from_slice(&rows[3]);
}

struct IntraNeighbors<'a, const N: usize> {
    top: &'a [u8],
    left: &'a [u8; N],
    top_left: u8,
    has_top: bool,
    has_left: bool,
}

/// Predict an `N x N` (16x16 luma or 8x8 chroma) block (RFC 6386 §12.2).
#[inline]
fn predict_nxn<const N: usize, const SHIFT: u32>(
    dst: &mut [u8],
    stride: usize,
    mode: MbMode,
    nb: &IntraNeighbors<'_, N>,
) {
    let top = &nb.top[..N];
    match mode {
        MbMode::Dc | MbMode::BPred => {
            let dc = match (nb.has_top, nb.has_left) {
                (false, false) => 128u8,
                (true, false) => {
                    let s: u32 = top.iter().map(|&v| u32::from(v)).sum();
                    ((s + (N as u32 / 2)) >> SHIFT) as u8
                }
                (false, true) => {
                    let s: u32 = nb.left.iter().map(|&v| u32::from(v)).sum();
                    ((s + (N as u32 / 2)) >> SHIFT) as u8
                }
                (true, true) => {
                    let st: u32 = top.iter().map(|&v| u32::from(v)).sum();
                    let sl: u32 = nb.left.iter().map(|&v| u32::from(v)).sum();
                    ((st + sl + N as u32) >> (SHIFT + 1)) as u8
                }
            };
            for r in 0..N {
                dst[r * stride..r * stride + N].fill(dc);
            }
        }
        MbMode::V => {
            for r in 0..N {
                dst[r * stride..r * stride + N].copy_from_slice(top);
            }
        }
        MbMode::H => {
            for (r, &lv) in nb.left.iter().enumerate() {
                dst[r * stride..r * stride + N].fill(lv);
            }
        }
        MbMode::Tm => {
            let p = i32::from(nb.top_left);
            for (r, &lv) in nb.left.iter().enumerate() {
                let lr = i32::from(lv) - p;
                let row = &mut dst[r * stride..r * stride + N];
                for (d, &tv) in row.iter_mut().zip(top.iter()) {
                    *d = clamp_u8(lr + i32::from(tv));
                }
            }
        }
    }
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn sat_i8(v: i32) -> i32 {
    v.clamp(-128, 127)
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn simple_ok(p1: u8, p0: u8, q0: u8, q1: u8, limit: u8) -> bool {
    let d0 = u16::from(p0.abs_diff(q0));
    let d1 = u16::from(p1.abs_diff(q1));
    (d0 * 2 + (d1 >> 1)) <= u16::from(limit)
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn normal_ok(px: [u8; 8], limit: u8, interior: u8) -> bool {
    let [p3, p2, p1, p0, q0, q1, q2, q3] = px;
    if !simple_ok(p1, p0, q0, q1, limit) {
        return false;
    }
    let mp = p3.abs_diff(p2).max(p2.abs_diff(p1)).max(p1.abs_diff(p0));
    let mq = q3.abs_diff(q2).max(q2.abs_diff(q1)).max(q1.abs_diff(q0));
    mp.max(mq) <= interior
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn is_hev(p1: u8, p0: u8, q0: u8, q1: u8, hev: u8) -> bool {
    p1.abs_diff(p0) > hev || q1.abs_diff(q0) > hev
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn filter_common_4(p1: u8, p0: u8, q0: u8, q1: u8, use_outer: bool) -> (u8, u8, u8, u8) {
    let (ip1, ip0, iq0, iq1) = (i32::from(p1), i32::from(p0), i32::from(q0), i32::from(q1));
    let mut a = 3 * (iq0 - ip0);
    if use_outer {
        a += sat_i8(ip1 - iq1);
    }
    a = sat_i8(a);
    let f1 = (a + 4).min(127) >> 3;
    let f2 = (a + 3).min(127) >> 3;
    let np0 = clamp_u8(ip0 + f2);
    let nq0 = clamp_u8(iq0 - f1);
    if use_outer {
        (p1, np0, nq0, q1)
    } else {
        let f3 = (f1 + 1) >> 1;
        (clamp_u8(ip1 + f3), np0, nq0, clamp_u8(iq1 - f3))
    }
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn filter_mb_6(px: [u8; 8]) -> [u8; 6] {
    let [_, p2, p1, p0, q0, q1, q2, _] = px;
    let (ip2, ip1, ip0) = (i32::from(p2), i32::from(p1), i32::from(p0));
    let (iq0, iq1, iq2) = (i32::from(q0), i32::from(q1), i32::from(q2));
    let w = sat_i8(sat_i8(ip1 - iq1) + 3 * (iq0 - ip0));
    let a0 = (27 * w + 63) >> 7;
    let a1 = (18 * w + 63) >> 7;
    let a2 = (9 * w + 63) >> 7;
    [
        clamp_u8(ip2 + a2),
        clamp_u8(ip1 + a1),
        clamp_u8(ip0 + a0),
        clamp_u8(iq0 - a0),
        clamp_u8(iq1 - a1),
        clamp_u8(iq2 - a2),
    ]
}

#[inline]
fn filter_v_normal(
    plane: &mut [u8],
    stride: usize,
    x: usize,
    count: usize,
    p: LfParams,
    is_mb: bool,
) {
    let limit = if is_mb { p.mb_limit } else { p.sub_limit };
    for r in 0..count {
        let base = r * stride + x - 4;
        let s = &mut plane[base..base + 8];
        let px = [s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]];
        if !normal_ok(px, limit, p.interior) {
            continue;
        }
        let hev = is_hev(px[2], px[3], px[4], px[5], p.hev);
        if is_mb && !hev {
            let out = filter_mb_6(px);
            s[1..7].copy_from_slice(&out);
        } else {
            let (np1, np0, nq0, nq1) = filter_common_4(px[2], px[3], px[4], px[5], is_mb || hev);
            s[2] = np1;
            s[3] = np0;
            s[4] = nq0;
            s[5] = nq1;
        }
    }
}

#[inline]
fn filter_h_normal_split(
    top: &mut [u8],
    bot: &mut [u8],
    stride: usize,
    x: usize,
    count: usize,
    p: LfParams,
    is_mb: bool,
) {
    let limit = if is_mb { p.mb_limit } else { p.sub_limit };
    let top_rows = top.len() / stride;
    let t0 = (top_rows - 4) * stride + x;
    let t1 = t0 + stride;
    let t2 = t1 + stride;
    let t3 = t2 + stride;
    let b0 = x;
    let b1 = b0 + stride;
    let b2 = b1 + stride;
    let b3 = b2 + stride;
    for i in 0..count {
        let px = [
            top[t0 + i],
            top[t1 + i],
            top[t2 + i],
            top[t3 + i],
            bot[b0 + i],
            bot[b1 + i],
            bot[b2 + i],
            bot[b3 + i],
        ];
        if !normal_ok(px, limit, p.interior) {
            continue;
        }
        let hev = is_hev(px[2], px[3], px[4], px[5], p.hev);
        if is_mb && !hev {
            let out = filter_mb_6(px);
            top[t1 + i] = out[0];
            top[t2 + i] = out[1];
            top[t3 + i] = out[2];
            bot[b0 + i] = out[3];
            bot[b1 + i] = out[4];
            bot[b2 + i] = out[5];
        } else {
            let (np1, np0, nq0, nq1) = filter_common_4(px[2], px[3], px[4], px[5], is_mb || hev);
            top[t2 + i] = np1;
            top[t3 + i] = np0;
            bot[b0 + i] = nq0;
            bot[b1 + i] = nq1;
        }
    }
}

#[inline]
fn filter_v_simple(plane: &mut [u8], stride: usize, x: usize, limit: u8) {
    for r in 0..16 {
        let base = r * stride + x - 2;
        let s = &mut plane[base..base + 4];
        if simple_ok(s[0], s[1], s[2], s[3], limit) {
            let (_, np0, nq0, _) = filter_common_4(s[0], s[1], s[2], s[3], true);
            s[1] = np0;
            s[2] = nq0;
        }
    }
}

#[inline]
fn filter_h_simple_split(top: &mut [u8], bot: &mut [u8], stride: usize, x: usize, limit: u8) {
    let top_rows = top.len() / stride;
    let t0 = (top_rows - 2) * stride + x;
    let t1 = t0 + stride;
    let b0 = x;
    let b1 = b0 + stride;
    for i in 0..16 {
        let (p1, p0, q0, q1) = (top[t0 + i], top[t1 + i], bot[b0 + i], bot[b1 + i]);
        if simple_ok(p1, p0, q0, q1, limit) {
            let (_, np0, nq0, _) = filter_common_4(p1, p0, q0, q1, true);
            top[t1 + i] = np0;
            bot[b0 + i] = nq0;
        }
    }
}

/// Apply RFC 6386 §15 loop filter to macroblock row `cur` (and the bottom edge
/// of `prev` when `has_prev` is true). Edge order per MB: left MB vertical,
/// inner vertical, top MB horizontal, inner horizontal.
fn loopfilter_row(
    prev: &mut StripPlanes,
    cur: &mut StripPlanes,
    mb_lf: &[MbLfInfo],
    y_stride: usize,
    has_prev: bool,
    use_simple: bool,
) {
    if use_simple {
        for (col, info) in mb_lf.iter().enumerate() {
            let p = info.params;
            if p.level == 0 {
                continue;
            }
            let x = col * 16;
            if col > 0 {
                filter_v_simple(&mut cur.y, y_stride, x, p.mb_limit);
            }
            if info.filter_subblocks {
                filter_v_simple(&mut cur.y, y_stride, x + 4, p.sub_limit);
                filter_v_simple(&mut cur.y, y_stride, x + 8, p.sub_limit);
                filter_v_simple(&mut cur.y, y_stride, x + 12, p.sub_limit);
            }
            if has_prev {
                filter_h_simple_split(&mut prev.y, &mut cur.y, y_stride, x, p.mb_limit);
            }
            if info.filter_subblocks {
                for row in [4usize, 8, 12] {
                    let (top, bot) = cur.y.split_at_mut(row * y_stride);
                    filter_h_simple_split(top, bot, y_stride, x, p.sub_limit);
                }
            }
        }
        return;
    }

    let uv_stride = y_stride / 2;
    for (col, info) in mb_lf.iter().enumerate() {
        let p = info.params;
        if p.level == 0 {
            continue;
        }
        let x = col * 16;
        let ux = col * 8;
        if col > 0 {
            filter_v_normal(&mut cur.y, y_stride, x, 16, p, true);
            filter_v_normal(&mut cur.u, uv_stride, ux, 8, p, true);
            filter_v_normal(&mut cur.v, uv_stride, ux, 8, p, true);
        }
        if info.filter_subblocks {
            filter_v_normal(&mut cur.y, y_stride, x + 4, 16, p, false);
            filter_v_normal(&mut cur.y, y_stride, x + 8, 16, p, false);
            filter_v_normal(&mut cur.y, y_stride, x + 12, 16, p, false);
            filter_v_normal(&mut cur.u, uv_stride, ux + 4, 8, p, false);
            filter_v_normal(&mut cur.v, uv_stride, ux + 4, 8, p, false);
        }
        if has_prev {
            filter_h_normal_split(&mut prev.y, &mut cur.y, y_stride, x, 16, p, true);
            filter_h_normal_split(&mut prev.u, &mut cur.u, uv_stride, ux, 8, p, true);
            filter_h_normal_split(&mut prev.v, &mut cur.v, uv_stride, ux, 8, p, true);
        }
        if info.filter_subblocks {
            for row in [4usize, 8, 12] {
                let (top, bot) = cur.y.split_at_mut(row * y_stride);
                filter_h_normal_split(top, bot, y_stride, x, 16, p, false);
            }
            let (ut, ub) = cur.u.split_at_mut(4 * uv_stride);
            filter_h_normal_split(ut, ub, uv_stride, ux, 8, p, false);
            let (vt, vb) = cur.v.split_at_mut(4 * uv_stride);
            filter_h_normal_split(vt, vb, uv_stride, ux, 8, p, false);
        }
    }
}

/// ITU-R BT.601 limited-range YUV to RGB (14-bit fixed-point, rounded).
#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn write_yuv_pixel<const BPP: usize>(dst: &mut [u8], y: u8, u: u8, v: u8, preserve_alpha: bool) {
    const Y_BIAS: i32 = 19_077 * -16 + 8_192;
    const R_BIAS: i32 = Y_BIAS - 26_149 * 128;
    const G_BIAS: i32 = Y_BIAS + 6_419 * 128 + 13_320 * 128;
    const B_BIAS: i32 = Y_BIAS - 33_050 * 128;
    let yy = 19_077 * i32::from(y);
    let ui = i32::from(u);
    let vi = i32::from(v);
    dst[0] = clamp_u8((yy + 26_149 * vi + R_BIAS) >> 14);
    dst[1] = clamp_u8((yy - 6_419 * ui - 13_320 * vi + G_BIAS) >> 14);
    dst[2] = clamp_u8((yy + 33_050 * ui + B_BIAS) >> 14);
    if BPP == 4 && !preserve_alpha {
        dst[3] = 255;
    }
}

#[inline]
fn upsample_yuv_row<const BPP: usize>(
    rp: &RowPlanes<'_>,
    width: usize,
    out: &mut [u8],
    preserve_alpha: bool,
    use_simd: bool,
) {
    #[cfg(feature = "simd")]
    if use_simd {
        if BPP == 3 {
            libimg_simd::vp8_upsample_yuv_row_rgb(
                rp.y, rp.u_near, rp.u_far, rp.v_near, rp.v_far, out,
            );
        } else {
            libimg_simd::vp8_upsample_yuv_row_rgba(
                rp.y,
                rp.u_near,
                rp.u_far,
                rp.v_near,
                rp.v_far,
                out,
                preserve_alpha,
            );
        }
        return;
    }
    #[cfg(not(feature = "simd"))]
    let _ = use_simd;

    let uv_w = width.div_ceil(2);
    let mut uc0 = 3 * u16::from(rp.u_near[0]) + u16::from(rp.u_far[0]);
    let mut vc0 = 3 * u16::from(rp.v_near[0]) + u16::from(rp.v_far[0]);
    write_yuv_pixel::<BPP>(
        &mut out[..BPP],
        rp.y[0],
        ((uc0 + 2) >> 2) as u8,
        ((vc0 + 2) >> 2) as u8,
        preserve_alpha,
    );

    let pairs = uv_w - 1;
    let y_mid = rp.y[1..1 + 2 * pairs].as_chunks::<2>().0;
    let out_mid = out[BPP..BPP + 2 * pairs * BPP]
        .as_chunks_mut::<BPP>()
        .0
        .as_chunks_mut::<2>()
        .0;
    for (((((dp, &[y1, y2]), &un1), &uf1), &vn1), &vf1) in out_mid
        .iter_mut()
        .zip(y_mid)
        .zip(&rp.u_near[1..uv_w])
        .zip(&rp.u_far[1..uv_w])
        .zip(&rp.v_near[1..uv_w])
        .zip(&rp.v_far[1..uv_w])
    {
        let uc1 = 3 * u16::from(un1) + u16::from(uf1);
        let vc1 = 3 * u16::from(vn1) + u16::from(vf1);
        let us = uc0 + uc1 + 8;
        let vs = vc0 + vc1 + 8;
        write_yuv_pixel::<BPP>(
            &mut dp[0],
            y1,
            ((us + 2 * uc0) >> 4) as u8,
            ((vs + 2 * vc0) >> 4) as u8,
            preserve_alpha,
        );
        write_yuv_pixel::<BPP>(
            &mut dp[1],
            y2,
            ((us + 2 * uc1) >> 4) as u8,
            ((vs + 2 * vc1) >> 4) as u8,
            preserve_alpha,
        );
        uc0 = uc1;
        vc0 = vc1;
    }

    if width.is_multiple_of(2) {
        let last_x = width - 1;
        let o = last_x * BPP;
        write_yuv_pixel::<BPP>(
            &mut out[o..o + BPP],
            rp.y[last_x],
            ((uc0 + 2) >> 2) as u8,
            ((vc0 + 2) >> 2) as u8,
            preserve_alpha,
        );
    }
}

fn emit_strip<const BPP: usize>(ctx: &EmitCtx<'_>, out: &mut [u8]) {
    let rows = (ctx.height - ctx.y_start).min(16);
    let uv_rows = rows.div_ceil(2);
    let uv_w = ctx.width.div_ceil(2);
    let row_bytes = ctx.width * BPP;
    for r in 0..rows {
        let cy = r >> 1;
        let u_near = &ctx.planes.u[cy * ctx.uv_stride..cy * ctx.uv_stride + uv_w];
        let v_near = &ctx.planes.v[cy * ctx.uv_stride..cy * ctx.uv_stride + uv_w];
        let (u_far, v_far) = if (r & 1) == 0 {
            if cy > 0 {
                let off = (cy - 1) * ctx.uv_stride;
                (
                    &ctx.planes.u[off..off + uv_w],
                    &ctx.planes.v[off..off + uv_w],
                )
            } else if let (Some(au), Some(av)) = (ctx.above_u, ctx.above_v) {
                (&au[..uv_w], &av[..uv_w])
            } else {
                (u_near, v_near)
            }
        } else if cy + 1 < uv_rows {
            let off = (cy + 1) * ctx.uv_stride;
            (
                &ctx.planes.u[off..off + uv_w],
                &ctx.planes.v[off..off + uv_w],
            )
        } else if let (Some(bu), Some(bv)) = (ctx.below_u, ctx.below_v) {
            (&bu[..uv_w], &bv[..uv_w])
        } else {
            (u_near, v_near)
        };
        let y_row = &ctx.planes.y[r * ctx.y_stride..r * ctx.y_stride + ctx.width];
        let dst_off = (ctx.y_start + r) * row_bytes;
        let rp = RowPlanes {
            y: y_row,
            u_near,
            u_far,
            v_near,
            v_far,
        };
        upsample_yuv_row::<BPP>(
            &rp,
            ctx.width,
            &mut out[dst_off..dst_off + row_bytes],
            ctx.preserve_alpha,
            ctx.use_simd,
        );
    }
}

/// Decode a VP8 keyframe payload into a pre-allocated `out` slice (`width * height * BPP`).
pub(super) fn decode_vp8_into(
    payload: &[u8],
    offset: u64,
    expected_dims: (u32, u32),
    mode: Vp8Output,
    out: &mut [u8],
    live: &mut LiveBudget<'_>,
) -> ImgResult<()> {
    let (mut hdr, mut br) = parse_vp8_header(payload, offset, expected_dims)?;
    let width = hdr.width as usize;
    let height = hdr.height as usize;
    let mb_cols = width.div_ceil(16);
    let mb_rows = height.div_ceil(16);
    let y_stride = mb_cols * 16;
    let uv_stride = mb_cols * 8;

    let mark = live.mark();
    let res = decode_vp8_body(
        &mut hdr,
        &mut br,
        offset,
        (mb_cols, mb_rows, y_stride, uv_stride),
        mode,
        out,
        live,
    );
    live.restore(mark);
    res
}

fn decode_vp8_body(
    hdr: &mut Vp8Header<'_>,
    br: &mut BoolDecoder<'_>,
    offset: u64,
    geom: (usize, usize, usize, usize),
    mode: Vp8Output,
    out: &mut [u8],
    live: &mut LiveBudget<'_>,
) -> ImgResult<()> {
    let (mb_cols, mb_rows, y_stride, uv_stride) = geom;
    let width = hdr.width as usize;
    let height = hdr.height as usize;

    let mut fast_probs = [[[[0u8; 16]; 4]; 16]; 4];
    for (dst_t, src_t) in fast_probs.iter_mut().zip(&hdr.coeff_probs) {
        for (c, dst_c) in dst_t.iter_mut().enumerate() {
            let band = &src_t[usize::from(COEFF_BANDS[c]) & 7];
            for k in 0..3 {
                dst_c[k][..11].copy_from_slice(&band[k]);
            }
            dst_c[3] = dst_c[2];
        }
    }

    let mut cur = StripPlanes {
        y: live.alloc_filled(16 * y_stride, 0u8)?,
        u: live.alloc_filled(8 * uv_stride, 0u8)?,
        v: live.alloc_filled(8 * uv_stride, 0u8)?,
    };
    let mut prev = if mb_rows > 1 {
        StripPlanes {
            y: live.alloc_filled(16 * y_stride, 0u8)?,
            u: live.alloc_filled(8 * uv_stride, 0u8)?,
            v: live.alloc_filled(8 * uv_stride, 0u8)?,
        }
    } else {
        StripPlanes {
            y: Vec::new(),
            u: Vec::new(),
            v: Vec::new(),
        }
    };
    let mut prev_u_last = if mb_rows > 1 {
        live.alloc_filled(uv_stride, 0u8)?
    } else {
        Vec::new()
    };
    let mut prev_v_last = if mb_rows > 1 {
        live.alloc_filled(uv_stride, 0u8)?
    } else {
        Vec::new()
    };

    // Unfiltered bottom row of `mb_y - 1` (initialized to 127 for row 0).
    let mut top_y = live.alloc_filled(y_stride + 4, 127u8)?;
    let mut top_u = live.alloc_filled(uv_stride, 127u8)?;
    let mut top_v = live.alloc_filled(uv_stride, 127u8)?;
    let mut above_bmode = live.alloc_filled(mb_cols * 4, B_DC_PRED)?;
    let mut above_nz = live.alloc_filled(mb_cols, [0u8; 9])?;
    let mut mb_lf = if hdr.lf.level > 0 {
        live.alloc_filled(mb_cols, MbLfInfo::default())?
    } else {
        Vec::new()
    };

    let mut scratch = [0u8; 17 * MB_SCRATCH_STRIDE];
    let preserve_alpha = mode == Vp8Output::Rgba8PreserveAlpha;
    let is_rgba = mode != Vp8Output::Rgb8;
    #[cfg(feature = "simd")]
    let use_simd = live.simd && libimg_simd::has_hw_webp();
    #[cfg(not(feature = "simd"))]
    let use_simd = false;

    for mb_y in 0..mb_rows {
        let part_idx = mb_y & (hdr.num_parts - 1);
        let tbr = &mut hdr.parts[part_idx];
        let has_top = mb_y > 0;
        let mut left_bmode = [B_DC_PRED; 4];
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
            let seg_id = if hdr.seg.update_map {
                read_segment_id(br, &hdr.seg.tree_probs)
            } else {
                0
            };
            let skip_coeff = hdr.skip_enabled && br.read_bool(hdr.skip_prob);
            let y_mode = read_kf_ymode(br);
            let mut bmodes = [B_DC_PRED; 16];
            let ab = &mut above_bmode[mb_x * 4..mb_x * 4 + 4];
            if y_mode == MbMode::BPred {
                for by in 0..4 {
                    for bx in 0..4 {
                        let a = usize::from(ab[bx]);
                        let l = usize::from(left_bmode[by]);
                        let bm = read_bmode(br, &KF_BMODE_PROB[a][l]);
                        bmodes[by * 4 + bx] = bm;
                        ab[bx] = bm;
                        left_bmode[by] = bm;
                    }
                }
            } else {
                let bm = y_mode.as_bmode();
                ab.fill(bm);
                left_bmode.fill(bm);
            }
            let uv_mode = read_kf_uv_mode(br);

            let dq = hdr.dequant[seg_id];
            let anz = &mut above_nz[mb_x];
            let mut has_any_token = false;
            let x0 = mb_x * 16;
            let ux0 = mb_x * 8;

            if y_mode == MbMode::BPred {
                scratch[0] = tl_y;
                scratch[1..21].copy_from_slice(&top_y[x0..x0 + 20]);
                for (r, &lv) in left_y.iter().enumerate() {
                    scratch[(r + 1) * MB_SCRATCH_STRIDE] = lv;
                }
                // RFC 6386 §12.3: replicate above-right of subblock 3 down to
                // subblocks 7, 11, and 15.
                let ar = [scratch[17], scratch[18], scratch[19], scratch[20]];
                for row in [4usize, 8, 12] {
                    let base = row * MB_SCRATCH_STRIDE + 17;
                    scratch[base..base + 4].copy_from_slice(&ar);
                }

                let y_probs = &fast_probs[3];
                for by in 0..4 {
                    for bx in 0..4 {
                        let off = (1 + by * 4) * MB_SCRATCH_STRIDE + 1 + bx * 4;
                        predict_4x4(&mut scratch, off, bmodes[by * 4 + bx]);
                        if !skip_coeff {
                            let mut coeffs = [0i32; 16];
                            let ctx = usize::from(anz[bx] + left_nz[by]);
                            let res = decode_block(tbr, y_probs, dq.y1, 0, ctx, &mut coeffs);
                            let nz = u8::from(res.has_token);
                            anz[bx] = nz;
                            left_nz[by] = nz;
                            if res.has_token {
                                has_any_token = true;
                                idct_4x4_add(
                                    &mut scratch[off..],
                                    MB_SCRATCH_STRIDE,
                                    &coeffs,
                                    res.has_ac,
                                    res.needs_i64,
                                    use_simd,
                                );
                            }
                        }
                    }
                }
                if skip_coeff {
                    anz[..4].fill(0);
                    left_nz[..4].fill(0);
                }
                for (r, ly) in left_y.iter_mut().enumerate() {
                    let s_off = (r + 1) * MB_SCRATCH_STRIDE + 1;
                    let d_off = r * y_stride + x0;
                    cur.y[d_off..d_off + 16].copy_from_slice(&scratch[s_off..s_off + 16]);
                    *ly = scratch[s_off + 15];
                }
            } else {
                let nb = IntraNeighbors {
                    top: &top_y[x0..x0 + 16],
                    left: &left_y,
                    top_left: tl_y,
                    has_top,
                    has_left,
                };
                predict_nxn::<16, 4>(&mut cur.y[x0..], y_stride, y_mode, &nb);

                if skip_coeff {
                    anz[..4].fill(0);
                    left_nz[..4].fill(0);
                    anz[8] = 0;
                    left_nz[8] = 0;
                } else {
                    let mut y2_in = [0i32; 16];
                    let mut y2_dc = [0i32; 16];
                    let y2_ctx = usize::from(anz[8] + left_nz[8]);
                    let y2_res = decode_block(tbr, &fast_probs[1], dq.y2, 0, y2_ctx, &mut y2_in);
                    let y2_nz = u8::from(y2_res.has_token);
                    anz[8] = y2_nz;
                    left_nz[8] = y2_nz;
                    if y2_res.has_token {
                        has_any_token = true;
                        iwht_4x4(&y2_in, &mut y2_dc);
                    }

                    let y_probs = &fast_probs[0];
                    for by in 0..4 {
                        for bx in 0..4 {
                            let mut coeffs = [0i32; 16];
                            coeffs[0] = y2_dc[by * 4 + bx];
                            let ctx = usize::from(anz[bx] + left_nz[by]);
                            let res = decode_block(tbr, y_probs, dq.y1, 1, ctx, &mut coeffs);
                            let nz = u8::from(res.has_token);
                            anz[bx] = nz;
                            left_nz[by] = nz;
                            has_any_token |= res.has_token;
                            if res.has_ac || coeffs[0] != 0 {
                                let d_off = (by * 4) * y_stride + x0 + bx * 4;
                                idct_4x4_add(
                                    &mut cur.y[d_off..],
                                    y_stride,
                                    &coeffs,
                                    res.has_ac,
                                    res.needs_i64,
                                    use_simd,
                                );
                            }
                        }
                    }
                }
                for (r, lv) in left_y.iter_mut().enumerate() {
                    *lv = cur.y[r * y_stride + x0 + 15];
                }
            }

            // Save unfiltered bottom luma row for `mb_y + 1`.
            tl_y = top_y[x0 + 15];
            let bot_y = 15 * y_stride + x0;
            top_y[x0..x0 + 16].copy_from_slice(&cur.y[bot_y..bot_y + 16]);

            // Chroma U and V (8x8 each, 4 subblocks of 4x4).
            let uv_probs = &fast_probs[2];
            for (plane, top_c, left_c, tl_c, ctx_base) in [
                (&mut cur.u, &mut top_u, &mut left_u, &mut tl_u, 4usize),
                (&mut cur.v, &mut top_v, &mut left_v, &mut tl_v, 6usize),
            ] {
                let nb = IntraNeighbors {
                    top: &top_c[ux0..ux0 + 8],
                    left: left_c,
                    top_left: *tl_c,
                    has_top,
                    has_left,
                };
                predict_nxn::<8, 3>(&mut plane[ux0..], uv_stride, uv_mode, &nb);
                if skip_coeff {
                    anz[ctx_base] = 0;
                    anz[ctx_base + 1] = 0;
                    left_nz[ctx_base] = 0;
                    left_nz[ctx_base + 1] = 0;
                } else {
                    for by in 0..2 {
                        for bx in 0..2 {
                            let mut coeffs = [0i32; 16];
                            let ctx = usize::from(anz[ctx_base + bx] + left_nz[ctx_base + by]);
                            let res = decode_block(tbr, uv_probs, dq.uv, 0, ctx, &mut coeffs);
                            let nz = u8::from(res.has_token);
                            anz[ctx_base + bx] = nz;
                            left_nz[ctx_base + by] = nz;
                            if res.has_token {
                                has_any_token = true;
                                let d_off = (by * 4) * uv_stride + ux0 + bx * 4;
                                idct_4x4_add(
                                    &mut plane[d_off..],
                                    uv_stride,
                                    &coeffs,
                                    res.has_ac,
                                    res.needs_i64,
                                    use_simd,
                                );
                            }
                        }
                    }
                }
                for (r, lv) in left_c.iter_mut().enumerate() {
                    *lv = plane[r * uv_stride + ux0 + 7];
                }
                *tl_c = top_c[ux0 + 7];
                let bot_c = 7 * uv_stride + ux0;
                top_c[ux0..ux0 + 8].copy_from_slice(&plane[bot_c..bot_c + 8]);
            }

            if hdr.lf.level > 0 {
                let is_b = y_mode == MbMode::BPred;
                mb_lf[mb_x] = MbLfInfo {
                    params: hdr.lf_params[seg_id][usize::from(is_b)],
                    filter_subblocks: has_any_token || is_b,
                };
            }
        }

        if br.is_eof() || tbr.is_eof() {
            return Err(ImgError::malformed(
                "truncated WebP VP8 macroblock bitstream",
                Some(offset),
            ));
        }

        // Extend the rightmost pixel of the unfiltered bottom row by 4 for
        // `B_PRED` above-right prediction in the next macroblock row.
        let right_px = top_y[y_stride - 1];
        top_y[y_stride..y_stride + 4].fill(right_px);

        if hdr.lf.level > 0 {
            loopfilter_row(
                &mut prev,
                &mut cur,
                &mb_lf,
                y_stride,
                has_top,
                hdr.lf.use_simple,
            );
        }

        if mb_y > 0 {
            let (above_u, above_v) = if mb_y > 1 {
                (Some(prev_u_last.as_slice()), Some(prev_v_last.as_slice()))
            } else {
                (None, None)
            };
            let ctx = EmitCtx {
                width,
                height,
                y_stride,
                uv_stride,
                y_start: (mb_y - 1) * 16,
                planes: &prev,
                above_u,
                above_v,
                below_u: Some(&cur.u[..uv_stride]),
                below_v: Some(&cur.v[..uv_stride]),
                preserve_alpha,
                use_simd,
            };
            if is_rgba {
                emit_strip::<4>(&ctx, out);
            } else {
                emit_strip::<3>(&ctx, out);
            }
            let last_uv_off = 7 * uv_stride;
            prev_u_last.copy_from_slice(&prev.u[last_uv_off..last_uv_off + uv_stride]);
            prev_v_last.copy_from_slice(&prev.v[last_uv_off..last_uv_off + uv_stride]);
        }

        core::mem::swap(&mut prev, &mut cur);
    }

    let (above_u, above_v) = if mb_rows > 1 {
        (Some(prev_u_last.as_slice()), Some(prev_v_last.as_slice()))
    } else {
        (None, None)
    };
    let ctx = EmitCtx {
        width,
        height,
        y_stride,
        uv_stride,
        y_start: (mb_rows - 1) * 16,
        planes: &prev,
        above_u,
        above_v,
        below_u: None,
        below_v: None,
        preserve_alpha,
        use_simd,
    };
    if is_rgba {
        emit_strip::<4>(&ctx, out);
    } else {
        emit_strip::<3>(&ctx, out);
    }

    Ok(())
}

// Appended at EOF so `wasm32` panic-location line numbers in `minimal` and
// `web_default` builds remain byte-identical (`+0 B`).
#[cfg(not(target_arch = "wasm32"))]
mod par;
#[cfg(not(target_arch = "wasm32"))]
pub(super) use par::decode_vp8_into_with_bands;
#[cfg(not(target_arch = "wasm32"))]
pub use par::{WebpBandExecutor, WebpBandTask};
