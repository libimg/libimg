//! Clean-room ITU-T T.81 scaled IDCT (`1/2` `4×4`, `1/4` `2×2`, `1/8` `1×1` DC)
//! shrink-on-load JPEG decoding with zero full-frame intermediate pixel buffer.
//!
//! Derived directly from the ITU-T T.81 Annex A.3.3 IDCT and standard truncated
//! `N`-point DCT-III (`N ∈ {1, 2, 4}`) on the leading `N×N` low-frequency
//! coefficients (Dugad–Ahuja / Martucci DCT-domain downsampling):
//!
//! ```text
//! s_N(x, y) = (1/8) * sum_{u=0}^{N-1} sum_{v=0}^{N-1} F(u, v) g_N(u, x) g_N(v, y)
//! g_N(0, x) = 1,   g_N(u, x) = sqrt(2) * cos((2x + 1) * u * pi / (2N))  (u >= 1)
//! ```
//!
//! All arithmetic runs in overflow-free fixed-point `i64`, so outputs are
//! bit-exact across `x86_64` and `aarch64` even for worst-case `i32`
//! dequantized coefficients (`|i16::MIN| * u16::MAX`).

use libimg_core::{ImgError, ImgResult, Orientation, ResourceBudget};
use serde::{Deserialize, Serialize};

use super::super::color::{
    ColorModel, upsample_generic_row, upsample_h1v2_row, upsample_h2v1_row, upsample_h2v2_row,
};
use super::super::huffman::{AcHuffmanTable, BitReader, BlockStatus, DcHuffmanTable, EntropyError};
use super::super::idct::dc_only_sample;
use super::{
    FrameInfo, FrameMode, JpegDecoder, MAX_COMPONENTS, QuantTable, RestartState, ScanHeader,
    UpsampleKind, alloc_cap_u8, alloc_zeroed_blocks, alloc_zeroed_u8, checked_add, clear_block_ac,
    convert_row_append, decode_block_seq,
};

/// Native DCT shrink-on-load scaling factor for [`crate::decode_jpeg_scaled`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JpegScale {
    /// Full resolution (`1/1`, `8×8` IDCT).
    #[default]
    Full,
    /// Half resolution (`1/2`, `4×4` scaled IDCT).
    Half,
    /// Quarter resolution (`1/4`, `2×2` scaled IDCT).
    Quarter,
    /// Eighth resolution (`1/8`, `1×1` DC-only IDCT).
    Eighth,
}

impl JpegScale {
    /// Return the integer scale denominator (`1`, `2`, `4`, or `8`).
    #[inline]
    pub const fn denominator(self) -> u32 {
        match self {
            Self::Full => 1,
            Self::Half => 2,
            Self::Quarter => 4,
            Self::Eighth => 8,
        }
    }

    /// Return the output IDCT block edge length (`8`, `4`, `2`, or `1`).
    #[inline]
    pub const fn block_size(self) -> usize {
        match self {
            Self::Full => 8,
            Self::Half => 4,
            Self::Quarter => 2,
            Self::Eighth => 1,
        }
    }

    /// Construct a [`JpegScale`] from a denominator (`1`, `2`, `4`, or `8`).
    pub fn from_denominator(denom: u32) -> ImgResult<Self> {
        match denom {
            1 => Ok(Self::Full),
            2 => Ok(Self::Half),
            4 => Ok(Self::Quarter),
            8 => Ok(Self::Eighth),
            _ => Err(ImgError::unsupported(
                format!("unsupported JPEG DCT shrink denominator {denom} (expected 1, 2, 4, or 8)"),
                None,
            )),
        }
    }

    /// Compute exact coded output dimensions `(ceil(w / d), ceil(h / d))`.
    #[inline]
    pub const fn scaled_dims(self, width: u32, height: u32) -> (u32, u32) {
        let d = self.denominator();
        (width.div_ceil(d), height.div_ceil(d))
    }

    /// Pick the most aggressive shrink scale whose scaled long edge remains
    /// `>= target_max_edge` (returns [`Self::Full`] if even `1/2` is smaller).
    #[inline]
    pub const fn for_target_max_edge(width: u32, height: u32, target_max_edge: u32) -> Self {
        let long = if width >= height { width } else { height };
        if target_max_edge == 0 || long.div_ceil(8) >= target_max_edge {
            Self::Eighth
        } else if long.div_ceil(4) >= target_max_edge {
            Self::Quarter
        } else if long.div_ceil(2) >= target_max_edge {
            Self::Half
        } else {
            Self::Full
        }
    }
}

// Fixed-point Q13 constants for 4-point DCT-III:
//   C1 = round(sqrt(2) * cos(pi / 8)     * 8192) = round(1.3065629648763766 * 8192) = 10703
//   C3 = round(sqrt(2) * cos(3 * pi / 8) * 8192) = round(0.5411961001461970 * 8192) = 4433
const C4_BITS: u32 = 13;
const C4_PASS1_BITS: u32 = 2;
const C4_PASS1_SHIFT: u32 = C4_BITS - C4_PASS1_BITS; // 11
const C4_PASS2_SHIFT: u32 = C4_BITS + C4_PASS1_BITS + 3; // 18
const C4_PASS1_ROUND: i64 = 1 << (C4_PASS1_SHIFT - 1);
const C4_PASS2_BIAS: i64 = (1 << (C4_PASS2_SHIFT - 1)) + (128 << C4_PASS2_SHIFT);
const C4_A: i64 = 10_703;
const C4_B: i64 = 4_433;

#[inline(always)]
fn round_shift_3(v: i64) -> u8 {
    (((v + 4) >> 3) + 128).clamp(0, 255) as u8
}

#[inline(always)]
fn idct_1d_4(x0: i64, x1: i64, x2: i64, x3: i64, bias: i64, shift: u32) -> [i64; 4] {
    let e0 = (x0 + x2) << C4_BITS;
    let e1 = (x0 - x2) << C4_BITS;
    let o0 = x1 * C4_A + x3 * C4_B;
    let o1 = x1 * C4_B - x3 * C4_A;
    [
        (e0 + o0 + bias) >> shift,
        (e1 + o1 + bias) >> shift,
        (e1 - o1 + bias) >> shift,
        (e0 - o0 + bias) >> shift,
    ]
}

/// 2×2 scaled IDCT from transposed dequantized coefficients `block_t[col][row]`.
#[inline]
fn idct_2x2_t(block_t: &[[i32; 8]; 8], out: &mut [u8], stride: usize) {
    let f00 = i64::from(block_t[0][0]);
    let f10 = i64::from(block_t[1][0]);
    let f01 = i64::from(block_t[0][1]);
    let f11 = i64::from(block_t[1][1]);
    let r00 = f00 + f10;
    let r01 = f00 - f10;
    let r10 = f01 + f11;
    let r11 = f01 - f11;
    out[0] = round_shift_3(r00 + r10);
    out[1] = round_shift_3(r01 + r11);
    out[stride] = round_shift_3(r00 - r10);
    out[stride + 1] = round_shift_3(r01 - r11);
}

/// 4×4 scaled IDCT from transposed dequantized coefficients `block_t[col][row]`.
#[inline]
fn idct_4x4_t(block_t: &[[i32; 8]; 8], out: &mut [u8], stride: usize) {
    let mut ws = [[0i64; 4]; 4];
    for (r, row) in ws.iter_mut().enumerate() {
        let x0 = i64::from(block_t[0][r]);
        let x1 = block_t[1][r];
        let x2 = block_t[2][r];
        let x3 = block_t[3][r];
        if (x1 | x2 | x3) == 0 {
            let dc = x0 << C4_PASS1_BITS;
            *row = [dc, dc, dc, dc];
        } else {
            *row = idct_1d_4(
                x0,
                i64::from(x1),
                i64::from(x2),
                i64::from(x3),
                C4_PASS1_ROUND,
                C4_PASS1_SHIFT,
            );
        }
    }
    for c in 0..4 {
        let col = idct_1d_4(
            ws[0][c],
            ws[1][c],
            ws[2][c],
            ws[3][c],
            C4_PASS2_BIAS,
            C4_PASS2_SHIFT,
        );
        out[c] = col[0].clamp(0, 255) as u8;
        out[stride + c] = col[1].clamp(0, 255) as u8;
        out[2 * stride + c] = col[2].clamp(0, 255) as u8;
        out[3 * stride + c] = col[3].clamp(0, 255) as u8;
    }
}

#[inline]
fn fill_dc_scaled<const S: usize>(dc: i32, out: &mut [u8], stride: usize) {
    let v = dc_only_sample(dc);
    for r in 0..S {
        let row = &mut out[r * stride..r * stride + S];
        row.fill(v);
    }
}

#[inline]
fn decode_and_idct_scaled<const S: usize>(
    br: &mut BitReader<'_>,
    tables: (&DcHuffmanTable, &AcHuffmanTable, &[u32; 64]),
    dc_pred: &mut i32,
    block_t: &mut [[i32; 8]; 8],
    out: &mut [u8],
    stride: usize,
) -> Result<(), EntropyError> {
    let status = decode_block_seq(br, tables.0, tables.1, tables.2, dc_pred, block_t)?;
    if S == 1 {
        out[0] = dc_only_sample(block_t[0][0]);
        // Only `block_t[0][0]` is read for 1x1, and `decode_block_seq` always
        // overwrites it, so skip clearing AC slots.
        return Ok(());
    }
    match status {
        BlockStatus::DcOnly => fill_dc_scaled::<S>(block_t[0][0], out, stride),
        BlockStatus::AcBounded(_) | BlockStatus::AcLarge => {
            if S == 2 {
                idct_2x2_t(block_t, out, stride);
                block_t[0][1] = 0;
                block_t[1][0] = 0;
                block_t[1][1] = 0;
            } else {
                idct_4x4_t(block_t, out, stride);
                for col in &mut block_t[..4] {
                    col[..4].fill(0);
                }
            }
        }
    }
    Ok(())
}

#[inline]
fn idct_scaled_dequant<const S: usize>(
    coeffs: &[i16; 64],
    qt: &[u16; 64],
    out: &mut [u8],
    stride: usize,
) {
    let dc = i32::from(coeffs[0]) * i32::from(qt[0]);
    if S == 1 {
        out[0] = dc_only_sample(dc);
        return;
    }
    if S == 2 {
        let c10 = coeffs[1];
        let c01 = coeffs[8];
        let c11 = coeffs[9];
        if (c10 | c01 | c11) == 0 {
            fill_dc_scaled::<2>(dc, out, stride);
            return;
        }
        let f00 = i64::from(dc);
        let f10 = i64::from(i32::from(c10) * i32::from(qt[1]));
        let f01 = i64::from(i32::from(c01) * i32::from(qt[8]));
        let f11 = i64::from(i32::from(c11) * i32::from(qt[9]));
        let r00 = f00 + f10;
        let r01 = f00 - f10;
        let r10 = f01 + f11;
        let r11 = f01 - f11;
        out[0] = round_shift_3(r00 + r10);
        out[1] = round_shift_3(r01 + r11);
        out[stride] = round_shift_3(r00 - r10);
        out[stride + 1] = round_shift_3(r01 - r11);
        return;
    }
    let mut ws = [[0i64; 4]; 4];
    let mut ac_or = 0i16;
    for r in 0..4 {
        let base = r * 8;
        for c in 0..4 {
            if r != 0 || c != 0 {
                ac_or |= coeffs[base + c];
            }
        }
    }
    if ac_or == 0 {
        fill_dc_scaled::<4>(dc, out, stride);
        return;
    }
    for (r, row) in ws.iter_mut().enumerate() {
        let base = r * 8;
        let x0 = i64::from(i32::from(coeffs[base]) * i32::from(qt[base]));
        let x1 = i64::from(i32::from(coeffs[base + 1]) * i32::from(qt[base + 1]));
        let x2 = i64::from(i32::from(coeffs[base + 2]) * i32::from(qt[base + 2]));
        let x3 = i64::from(i32::from(coeffs[base + 3]) * i32::from(qt[base + 3]));
        *row = idct_1d_4(x0, x1, x2, x3, C4_PASS1_ROUND, C4_PASS1_SHIFT);
    }
    for c in 0..4 {
        let col = idct_1d_4(
            ws[0][c],
            ws[1][c],
            ws[2][c],
            ws[3][c],
            C4_PASS2_BIAS,
            C4_PASS2_SHIFT,
        );
        out[c] = col[0].clamp(0, 255) as u8;
        out[stride + c] = col[1].clamp(0, 255) as u8;
        out[2 * stride + c] = col[2].clamp(0, 255) as u8;
        out[3 * stride + c] = col[3].clamp(0, 255) as u8;
    }
}

struct ScaledLayout {
    sw: usize,
    sh: usize,
    needs_v_context: bool,
    c_sw: [usize; MAX_COMPONENTS],
    c_sh: [usize; MAX_COMPONENTS],
    strides: [usize; MAX_COMPONENTS],
    up_lens: [usize; MAX_COMPONENTS],
}

impl ScaledLayout {
    fn compute<const S: usize>(frame: &FrameInfo) -> Self {
        let denom = 8 / S;
        let sw = (frame.width as usize).div_ceil(denom);
        let sh = (frame.height as usize).div_ceil(denom);
        let mut needs_v_context = false;
        let mut c_sw = [0usize; MAX_COMPONENTS];
        let mut c_sh = [0usize; MAX_COMPONENTS];
        let mut strides = [0usize; MAX_COMPONENTS];
        let mut up_lens = [0usize; MAX_COMPONENTS];
        for (i, c) in frame.comps[..frame.num_comps].iter().enumerate() {
            // ceil(ceil(w * h_samp / max_h) / d) == ceil(w * h_samp / (max_h * d)),
            // so c_sw <= c.blocks_x * S and for 2x subsampling 2 * c_sw >= sw.
            c_sw[i] = c.sample_w.div_ceil(denom);
            c_sh[i] = c.sample_h.div_ceil(denom);
            strides[i] = frame.mcus_x * c.h_samp * S;
            match c.upsample {
                UpsampleKind::Identity => up_lens[i] = 0,
                UpsampleKind::H2V1 => up_lens[i] = c_sw[i] * 2,
                UpsampleKind::H1V2 => {
                    needs_v_context = true;
                    up_lens[i] = sw;
                }
                UpsampleKind::H2V2 => {
                    needs_v_context = true;
                    up_lens[i] = c_sw[i] * 2;
                }
                UpsampleKind::Generic => up_lens[i] = sw,
            }
        }
        Self {
            sw,
            sh,
            needs_v_context,
            c_sw,
            c_sh,
            strides,
            up_lens,
        }
    }

    fn scratch_bytes<const S: usize>(&self, frame: &FrameInfo) -> ImgResult<u64> {
        let mut total = 0u64;
        for (i, c) in frame.comps[..frame.num_comps].iter().enumerate() {
            let strip_h = (c.v_samp * S) as u64;
            let strip_sz = (self.strides[i] as u64)
                .checked_mul(strip_h)
                .ok_or_else(|| ImgError::overflow("jpeg_scaled_strip_bytes", None, None))?;
            total = checked_add(total, strip_sz, "jpeg_scaled_strip_total")?;
            if self.needs_v_context {
                total = checked_add(total, self.c_sw[i] as u64, "jpeg_scaled_prev_row")?;
            }
            total = checked_add(total, self.up_lens[i] as u64, "jpeg_scaled_up_row")?;
        }
        Ok(total)
    }
}

struct ScaledStripRenderer<const S: usize> {
    frame: FrameInfo,
    layout: ScaledLayout,
    color_model: ColorModel,
    simd_enabled: bool,
    strips: [Vec<u8>; MAX_COMPONENTS],
    prev_rows: [Vec<u8>; MAX_COMPONENTS],
    up_rows: [Vec<u8>; MAX_COMPONENTS],
    rgbx_scratch: [[u16; 2]; 256],
    rgb_tile: [u8; 768],
}

impl<const S: usize> ScaledStripRenderer<S> {
    fn new(
        frame: &FrameInfo,
        layout: ScaledLayout,
        color_model: ColorModel,
        budget: &ResourceBudget,
        simd_enabled: bool,
    ) -> ImgResult<Self> {
        let mut strips: [Vec<u8>; MAX_COMPONENTS] = Default::default();
        let mut prev_rows: [Vec<u8>; MAX_COMPONENTS] = Default::default();
        let mut up_rows: [Vec<u8>; MAX_COMPONENTS] = Default::default();
        for (i, c) in frame.comps[..frame.num_comps].iter().enumerate() {
            strips[i] = alloc_zeroed_u8(layout.strides[i] * c.v_samp * S, budget)?;
            if layout.needs_v_context {
                prev_rows[i] = alloc_zeroed_u8(layout.c_sw[i], budget)?;
            }
            if layout.up_lens[i] > 0 {
                up_rows[i] = alloc_zeroed_u8(layout.up_lens[i], budget)?;
            }
        }
        Ok(Self {
            frame: *frame,
            layout,
            color_model,
            simd_enabled,
            strips,
            prev_rows,
            up_rows,
            rgbx_scratch: [[0u16; 2]; 256],
            rgb_tile: [0u8; 768],
        })
    }

    fn emit_mcu_row(&mut self, mcu_y: usize, out: &mut Vec<u8>) {
        let h = self.layout.sh;
        let mcu_h = self.frame.max_v * S;
        let y0 = mcu_y * mcu_h;
        if y0 >= h {
            return;
        }
        let has_next = y0 + mcu_h < h;

        if self.layout.needs_v_context && mcu_y > 0 {
            self.emit_deferred_prev_row(out);
        }

        let emit_count = if self.layout.needs_v_context && has_next {
            mcu_h - 1
        } else {
            (h - y0).min(mcu_h)
        };

        for ly in 0..emit_count {
            self.emit_local_row(mcu_y, ly, out);
        }

        if self.layout.needs_v_context && has_next {
            for (i, c) in self.frame.comps[..self.frame.num_comps].iter().enumerate() {
                let last_row = c.v_samp * S - 1;
                let off = last_row * self.layout.strides[i];
                let cw = self.layout.c_sw[i];
                self.prev_rows[i].copy_from_slice(&self.strips[i][off..off + cw]);
            }
        }
    }

    fn emit_deferred_prev_row(&mut self, out: &mut Vec<u8>) {
        let w = self.layout.sw;
        for (i, c) in self.frame.comps[..self.frame.num_comps].iter().enumerate() {
            let prev = &self.prev_rows[i];
            let cw = self.layout.c_sw[i];
            match c.upsample {
                UpsampleKind::Identity => {}
                UpsampleKind::H2V1 => upsample_h2v1_row(prev, &mut self.up_rows[i], cw),
                UpsampleKind::H1V2 => {
                    upsample_h1v2_row(prev, &self.strips[i][..cw], &mut self.up_rows[i], w);
                }
                UpsampleKind::H2V2 => {
                    upsample_h2v2_row(
                        prev,
                        &self.strips[i][..cw],
                        &mut self.up_rows[i],
                        cw,
                        self.simd_enabled,
                    );
                }
                UpsampleKind::Generic => {
                    upsample_generic_row(
                        prev,
                        cw,
                        c.h_samp,
                        self.frame.max_h,
                        &mut self.up_rows[i],
                        w,
                    );
                }
            }
        }
        let mut rows: [&[u8]; MAX_COMPONENTS] = [&[]; MAX_COMPONENTS];
        for (i, c) in self.frame.comps[..self.frame.num_comps].iter().enumerate() {
            rows[i] = if c.upsample == UpsampleKind::Identity {
                &self.prev_rows[i]
            } else {
                &self.up_rows[i]
            };
        }
        convert_row_append(
            self.color_model,
            rows,
            out,
            w,
            self.simd_enabled,
            &mut self.rgbx_scratch,
            &mut self.rgb_tile,
        );
    }

    fn emit_local_row(&mut self, mcu_y: usize, ly: usize, out: &mut Vec<u8>) {
        let w = self.layout.sw;
        let mcu_h = self.frame.max_v * S;
        let y = mcu_y * mcu_h + ly;

        for (i, c) in self.frame.comps[..self.frame.num_comps].iter().enumerate() {
            let stride = self.layout.strides[i];
            let strip = &self.strips[i];
            let cw = self.layout.c_sw[i];
            let ch = self.layout.c_sh[i];
            match c.upsample {
                UpsampleKind::Identity => {}
                UpsampleKind::H2V1 => {
                    let src = &strip[ly * stride..ly * stride + cw];
                    upsample_h2v1_row(src, &mut self.up_rows[i], cw);
                }
                UpsampleKind::H1V2 | UpsampleKind::H2V2 => {
                    let lcy = ly >> 1;
                    let cy0 = mcu_y * c.v_samp * S;
                    let near = &strip[lcy * stride..lcy * stride + cw];
                    let far = if (ly & 1) == 0 {
                        if lcy == 0 {
                            if mcu_y == 0 {
                                near
                            } else {
                                &self.prev_rows[i][..cw]
                            }
                        } else {
                            let off = (lcy - 1) * stride;
                            &strip[off..off + cw]
                        }
                    } else if cy0 + lcy + 1 < ch {
                        let off = (lcy + 1) * stride;
                        &strip[off..off + cw]
                    } else {
                        near
                    };
                    if c.upsample == UpsampleKind::H2V2 {
                        upsample_h2v2_row(near, far, &mut self.up_rows[i], cw, self.simd_enabled);
                    } else {
                        upsample_h1v2_row(near, far, &mut self.up_rows[i], w);
                    }
                }
                UpsampleKind::Generic => {
                    let cy0 = mcu_y * c.v_samp * S;
                    let sy = ((y * c.v_samp) / self.frame.max_v).min(ch - 1);
                    let lcy = sy - cy0;
                    let src = &strip[lcy * stride..lcy * stride + cw];
                    upsample_generic_row(
                        src,
                        cw,
                        c.h_samp,
                        self.frame.max_h,
                        &mut self.up_rows[i],
                        w,
                    );
                }
            }
        }

        let mut rows: [&[u8]; MAX_COMPONENTS] = [&[]; MAX_COMPONENTS];
        for (i, c) in self.frame.comps[..self.frame.num_comps].iter().enumerate() {
            rows[i] = if c.upsample == UpsampleKind::Identity {
                let off = ly * self.layout.strides[i];
                &self.strips[i][off..off + w]
            } else {
                &self.up_rows[i]
            };
        }
        convert_row_append(
            self.color_model,
            rows,
            out,
            w,
            self.simd_enabled,
            &mut self.rgbx_scratch,
            &mut self.rgb_tile,
        );
    }
}

impl<'a> JpegDecoder<'a> {
    /// Decode a JPEG directly at `scale` (`1/1`, `1/2`, `1/4`, or `1/8`)
    /// without allocating a full-frame intermediate pixel buffer.
    pub(in super::super) fn decode_pixels_scaled(
        &mut self,
        scale: JpegScale,
        out_bytes: usize,
        meta_bytes: u64,
        budget: &ResourceBudget,
    ) -> ImgResult<Vec<u8>> {
        match scale {
            JpegScale::Full => self.decode_pixels(out_bytes, meta_bytes, budget),
            JpegScale::Half => self.decode_pixels_block::<4>(out_bytes, meta_bytes, budget),
            JpegScale::Quarter => self.decode_pixels_block::<2>(out_bytes, meta_bytes, budget),
            JpegScale::Eighth => self.decode_pixels_block::<1>(out_bytes, meta_bytes, budget),
        }
    }

    fn decode_pixels_block<const S: usize>(
        &mut self,
        out_bytes: usize,
        meta_bytes: u64,
        budget: &ResourceBudget,
    ) -> ImgResult<Vec<u8>> {
        let frame = self
            .frame
            .ok_or_else(|| ImgError::malformed("JPEG headers not parsed before decode", None))?;
        let color_model = self.color_model.ok_or_else(|| {
            ImgError::malformed("JPEG color model unresolved before decode", None)
        })?;
        let first_scan = self.read_sos_at_cursor(&frame, budget)?;
        let base_live = checked_add(meta_bytes, out_bytes as u64, "jpeg_scaled_base_live")?;

        if frame.mode == FrameMode::Progressive {
            return self.decode_progressive_scaled::<S>(
                &frame,
                color_model,
                first_scan,
                out_bytes,
                base_live,
                budget,
            );
        }
        if first_scan.num_comps == frame.num_comps {
            self.decode_seq_single_scaled::<S>(
                &frame,
                color_model,
                first_scan,
                out_bytes,
                base_live,
                budget,
            )
        } else {
            self.decode_seq_multi_scaled::<S>(
                &frame,
                color_model,
                first_scan,
                out_bytes,
                base_live,
                budget,
            )
        }
    }

    fn decode_seq_single_scaled<const S: usize>(
        &mut self,
        frame: &FrameInfo,
        color_model: ColorModel,
        scan: ScanHeader,
        out_bytes: usize,
        base_live: u64,
        budget: &ResourceBudget,
    ) -> ImgResult<Vec<u8>> {
        if frame.num_comps == 1 {
            budget.check_alloc_bytes(base_live)?;
            let mut out = alloc_zeroed_u8(out_bytes, budget)?;
            let sc = scan.comps[0];
            let comp = frame.comps[0];
            let dc = self.require_dc(sc.dc_id)?;
            let ac = self.require_ac(sc.ac_id)?;
            let qt = self.require_qt(comp.qt_id)?;
            let denom = 8 / S;
            let sw = (frame.width as usize).div_ceil(denom);
            let sh = (frame.height as usize).div_ceil(denom);
            let mut br = BitReader::new(self.src, self.pos);
            let mut rst = RestartState::new(self.restart_interval);
            let mut dc_pred = [0i32; MAX_COMPONENTS];
            let mut eobrun = 0u32;
            let mut block = [[0i32; 8]; 8];
            let mut tmp = [0u8; 16];
            let scan_res: Result<(), EntropyError> = (|| {
                for by in 0..comp.blocks_y {
                    let y0 = by * S;
                    let bh = sh.saturating_sub(y0).min(S);
                    for bx in 0..comp.blocks_x {
                        rst.before_mcu(&mut br, &mut dc_pred, &mut eobrun)?;
                        let x0 = bx * S;
                        let bw = sw.saturating_sub(x0).min(S);
                        if bw == S && bh == S {
                            decode_and_idct_scaled::<S>(
                                &mut br,
                                (dc, ac, &qt.zz),
                                &mut dc_pred[0],
                                &mut block,
                                &mut out[y0 * sw + x0..],
                                sw,
                            )?;
                        } else {
                            decode_and_idct_scaled::<S>(
                                &mut br,
                                (dc, ac, &qt.zz),
                                &mut dc_pred[0],
                                &mut block,
                                &mut tmp,
                                S,
                            )?;
                            for r in 0..bh {
                                out[(y0 + r) * sw + x0..(y0 + r) * sw + x0 + bw]
                                    .copy_from_slice(&tmp[r * S..r * S + bw]);
                            }
                        }
                    }
                }
                Ok(())
            })();
            scan_res.map_err(|e| e.into_img_error(br.pos()))?;
            self.pos = br.finish_scan()?;
            self.consume_trailing_to_eoi(budget)?;
            return Ok(out);
        }

        let layout = ScaledLayout::compute::<S>(frame);
        let scratch = layout.scratch_bytes::<S>(frame)?;
        let total_live = checked_add(base_live, scratch, "jpeg_scaled_seq_live")?;
        budget.check_alloc_bytes(total_live)?;

        let mut resolved = [None; MAX_COMPONENTS];
        for (slot, sc) in resolved.iter_mut().zip(&scan.comps[..scan.num_comps]) {
            let ci = sc.comp_idx;
            let dc = self.require_dc(sc.dc_id)?;
            let ac = self.require_ac(sc.ac_id)?;
            let qt = self.require_qt(frame.comps[ci].qt_id)?;
            *slot = Some((ci, dc, ac, &qt.zz));
        }

        let mut out = alloc_cap_u8(out_bytes, budget)?;
        let mut renderer =
            ScaledStripRenderer::<S>::new(frame, layout, color_model, budget, self.simd_enabled)?;
        let mut br = BitReader::new(self.src, self.pos);
        let mut rst = RestartState::new(self.restart_interval);
        let mut dc_pred = [0i32; MAX_COMPONENTS];
        let mut eobrun = 0u32;
        let mut block = [[0i32; 8]; 8];

        let scan_res: Result<(), EntropyError> = (|| {
            for mcu_y in 0..frame.mcus_y {
                for mcu_x in 0..frame.mcus_x {
                    rst.before_mcu(&mut br, &mut dc_pred, &mut eobrun)?;
                    for &(ci, dc, ac, qt_zz) in resolved[..scan.num_comps].iter().flatten() {
                        let comp = frame.comps[ci];
                        let stride = renderer.layout.strides[ci];
                        let strip = &mut renderer.strips[ci];
                        for v in 0..comp.v_samp {
                            let row_off = v * S * stride;
                            for h in 0..comp.h_samp {
                                let bx = mcu_x * comp.h_samp + h;
                                let off = row_off + bx * S;
                                decode_and_idct_scaled::<S>(
                                    &mut br,
                                    (dc, ac, qt_zz),
                                    &mut dc_pred[ci],
                                    &mut block,
                                    &mut strip[off..],
                                    stride,
                                )?;
                            }
                        }
                    }
                }
                renderer.emit_mcu_row(mcu_y, &mut out);
            }
            Ok(())
        })();
        scan_res.map_err(|e| e.into_img_error(br.pos()))?;
        self.pos = br.finish_scan()?;
        self.consume_trailing_to_eoi(budget)?;
        Ok(out)
    }

    fn decode_seq_multi_scaled<const S: usize>(
        &mut self,
        frame: &FrameInfo,
        color_model: ColorModel,
        first_scan: ScanHeader,
        out_bytes: usize,
        base_live: u64,
        budget: &ResourceBudget,
    ) -> ImgResult<Vec<u8>> {
        let mut plane_lens = [0usize; MAX_COMPONENTS];
        let mut plane_bytes = 0u64;
        for (i, c) in frame.comps[..frame.num_comps].iter().enumerate() {
            let pw = (c.blocks_x as u64)
                .checked_mul(S as u64)
                .ok_or_else(|| ImgError::overflow("jpeg_scaled_plane_w", None, None))?;
            let ph = (c.blocks_y as u64)
                .checked_mul(S as u64)
                .ok_or_else(|| ImgError::overflow("jpeg_scaled_plane_h", None, None))?;
            let sz = pw
                .checked_mul(ph)
                .ok_or_else(|| ImgError::overflow("jpeg_scaled_plane_bytes", Some(pw), Some(ph)))?;
            plane_bytes = checked_add(plane_bytes, sz, "jpeg_scaled_planes_total")?;
            plane_lens[i] = usize::try_from(sz)
                .map_err(|_| ImgError::overflow("jpeg_scaled_plane_usize", Some(sz), None))?;
        }
        let layout = ScaledLayout::compute::<S>(frame);
        let scratch = layout.scratch_bytes::<S>(frame)?;
        let total_live = checked_add(
            checked_add(base_live, plane_bytes, "jpeg_scaled_multiscan_planes")?,
            scratch,
            "jpeg_scaled_multiscan_live",
        )?;
        budget.check_alloc_bytes(total_live)?;

        let mut planes: [Vec<u8>; MAX_COMPONENTS] = Default::default();
        for i in 0..frame.num_comps {
            planes[i] = alloc_zeroed_u8(plane_lens[i], budget)?;
        }

        let mut decoded_mask = 0u8;
        let mut scan = first_scan;
        let mut block = [[0i32; 8]; 8];
        loop {
            for sc in &scan.comps[..scan.num_comps] {
                let bit = 1u8 << sc.comp_idx;
                if (decoded_mask & bit) != 0 {
                    return Err(ImgError::malformed(
                        "duplicate component across sequential JPEG scans",
                        Some(self.pos as u64),
                    ));
                }
                decoded_mask |= bit;
            }

            let mut resolved = [None; MAX_COMPONENTS];
            for (slot, sc) in resolved.iter_mut().zip(&scan.comps[..scan.num_comps]) {
                let ci = sc.comp_idx;
                let dc = self.require_dc(sc.dc_id)?;
                let ac = self.require_ac(sc.ac_id)?;
                let qt = self.require_qt(frame.comps[ci].qt_id)?;
                *slot = Some((ci, dc, ac, &qt.zz));
            }

            let mut br = BitReader::new(self.src, self.pos);
            let mut rst = RestartState::new(self.restart_interval);
            let mut dc_pred = [0i32; MAX_COMPONENTS];
            let mut eobrun = 0u32;

            let scan_res: Result<(), EntropyError> = if scan.num_comps == 1 {
                let Some((ci, dc, ac, qt_zz)) = resolved[0] else {
                    return Err(ImgError::malformed("missing JPEG scan table", None));
                };
                let comp = frame.comps[ci];
                let stride = comp.blocks_x * S;
                let plane = &mut planes[ci];
                (|| {
                    for by in 0..comp.blocks_y {
                        for bx in 0..comp.blocks_x {
                            rst.before_mcu(&mut br, &mut dc_pred, &mut eobrun)?;
                            let off = by * S * stride + bx * S;
                            decode_and_idct_scaled::<S>(
                                &mut br,
                                (dc, ac, qt_zz),
                                &mut dc_pred[ci],
                                &mut block,
                                &mut plane[off..],
                                stride,
                            )?;
                        }
                    }
                    Ok(())
                })()
            } else {
                (|| {
                    for mcu_y in 0..frame.mcus_y {
                        for mcu_x in 0..frame.mcus_x {
                            rst.before_mcu(&mut br, &mut dc_pred, &mut eobrun)?;
                            for &(ci, dc, ac, qt_zz) in resolved[..scan.num_comps].iter().flatten()
                            {
                                let comp = frame.comps[ci];
                                let stride = comp.blocks_x * S;
                                let plane = &mut planes[ci];
                                for v in 0..comp.v_samp {
                                    let by = mcu_y * comp.v_samp + v;
                                    for h in 0..comp.h_samp {
                                        let bx = mcu_x * comp.h_samp + h;
                                        if bx < comp.blocks_x && by < comp.blocks_y {
                                            let off = by * S * stride + bx * S;
                                            decode_and_idct_scaled::<S>(
                                                &mut br,
                                                (dc, ac, qt_zz),
                                                &mut dc_pred[ci],
                                                &mut block,
                                                &mut plane[off..],
                                                stride,
                                            )?;
                                        } else {
                                            let st = decode_block_seq(
                                                &mut br,
                                                dc,
                                                ac,
                                                qt_zz,
                                                &mut dc_pred[ci],
                                                &mut block,
                                            )?;
                                            clear_block_ac(&mut block, st);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    Ok(())
                })()
            };
            scan_res.map_err(|e| e.into_img_error(br.pos()))?;
            self.pos = br.finish_scan()?;

            if !self.parse_markers_until_sos(budget, false)? {
                break;
            }
            scan = self.read_sos_at_cursor(frame, budget)?;
        }

        let all_mask = (1u8 << frame.num_comps) - 1;
        if decoded_mask != all_mask {
            return Err(ImgError::malformed(
                "sequential JPEG ended before all components were decoded",
                Some(self.pos as u64),
            ));
        }

        let mut out = alloc_cap_u8(out_bytes, budget)?;
        let mut renderer =
            ScaledStripRenderer::<S>::new(frame, layout, color_model, budget, self.simd_enabled)?;
        for mcu_y in 0..frame.mcus_y {
            for (ci, comp) in frame.comps[..frame.num_comps].iter().enumerate() {
                let p_stride = comp.blocks_x * S;
                let s_stride = renderer.layout.strides[ci];
                let cw = renderer.layout.c_sw[ci];
                let ch = renderer.layout.c_sh[ci];
                let cy0 = mcu_y * comp.v_samp * S;
                let rows = ch.saturating_sub(cy0).min(comp.v_samp * S);
                for r in 0..rows {
                    let src_off = (cy0 + r) * p_stride;
                    let dst_off = r * s_stride;
                    renderer.strips[ci][dst_off..dst_off + cw]
                        .copy_from_slice(&planes[ci][src_off..src_off + cw]);
                }
            }
            renderer.emit_mcu_row(mcu_y, &mut out);
        }
        Ok(out)
    }

    fn decode_progressive_scaled<const S: usize>(
        &mut self,
        frame: &FrameInfo,
        color_model: ColorModel,
        first_scan: ScanHeader,
        out_bytes: usize,
        base_live: u64,
        budget: &ResourceBudget,
    ) -> ImgResult<Vec<u8>> {
        let mut block_counts = [0usize; MAX_COMPONENTS];
        let mut coeff_bytes = 0u64;
        for (i, c) in frame.comps[..frame.num_comps].iter().enumerate() {
            let count = (c.blocks_x as u64)
                .checked_mul(c.blocks_y as u64)
                .ok_or_else(|| ImgError::overflow("jpeg_prog_blocks", None, None))?;
            let sz = count
                .checked_mul(core::mem::size_of::<[i16; 64]>() as u64)
                .ok_or_else(|| ImgError::overflow("jpeg_prog_coeff_bytes", Some(count), None))?;
            coeff_bytes = checked_add(coeff_bytes, sz, "jpeg_prog_coeffs_total")?;
            block_counts[i] = usize::try_from(count)
                .map_err(|_| ImgError::overflow("jpeg_prog_blocks_usize", Some(count), None))?;
        }
        let layout = ScaledLayout::compute::<S>(frame);
        let scratch = if frame.num_comps == 1 {
            0
        } else {
            layout.scratch_bytes::<S>(frame)?
        };
        let total_live = checked_add(
            checked_add(base_live, coeff_bytes, "jpeg_scaled_prog_coeffs")?,
            scratch,
            "jpeg_scaled_prog_live",
        )?;
        budget.check_alloc_bytes(total_live)?;

        let mut coeffs: [Vec<[i16; 64]>; MAX_COMPONENTS] = Default::default();
        for i in 0..frame.num_comps {
            coeffs[i] = alloc_zeroed_blocks(block_counts[i], budget)?;
        }

        let mut dc_seen_mask = 0u8;
        let mut scan = first_scan;
        loop {
            if scan.ss == 0 && scan.ah == 0 {
                for sc in &scan.comps[..scan.num_comps] {
                    dc_seen_mask |= 1u8 << sc.comp_idx;
                }
            }
            self.decode_progressive_scan(frame, &scan, &mut coeffs)?;
            if !self.parse_markers_until_sos(budget, false)? {
                break;
            }
            scan = self.read_sos_at_cursor(frame, budget)?;
        }

        let all_mask = (1u8 << frame.num_comps) - 1;
        if dc_seen_mask != all_mask {
            return Err(ImgError::malformed(
                "progressive JPEG missing initial DC scan for one or more components",
                Some(self.pos as u64),
            ));
        }

        let mut qts: [Option<&QuantTable>; MAX_COMPONENTS] = [None; MAX_COMPONENTS];
        for (i, c) in frame.comps[..frame.num_comps].iter().enumerate() {
            qts[i] = Some(self.require_qt(c.qt_id)?);
        }

        if frame.num_comps == 1 {
            let mut out = alloc_zeroed_u8(out_bytes, budget)?;
            let Some(qt) = qts[0] else {
                return Err(ImgError::malformed("missing JPEG quantization table", None));
            };
            let sw = layout.sw;
            let sh = layout.sh;
            let comp = frame.comps[0];
            let mut tmp = [0u8; 16];
            for by in 0..comp.blocks_y {
                let y0 = by * S;
                let bh = sh.saturating_sub(y0).min(S);
                for bx in 0..comp.blocks_x {
                    let x0 = bx * S;
                    let bw = sw.saturating_sub(x0).min(S);
                    let blk = &coeffs[0][by * comp.blocks_x + bx];
                    if bw == S && bh == S {
                        idct_scaled_dequant::<S>(blk, &qt.nat, &mut out[y0 * sw + x0..], sw);
                    } else {
                        idct_scaled_dequant::<S>(blk, &qt.nat, &mut tmp, S);
                        for r in 0..bh {
                            out[(y0 + r) * sw + x0..(y0 + r) * sw + x0 + bw]
                                .copy_from_slice(&tmp[r * S..r * S + bw]);
                        }
                    }
                }
            }
            return Ok(out);
        }

        let mut out = alloc_cap_u8(out_bytes, budget)?;
        let mut renderer =
            ScaledStripRenderer::<S>::new(frame, layout, color_model, budget, self.simd_enabled)?;
        for mcu_y in 0..frame.mcus_y {
            for (ci, comp) in frame.comps[..frame.num_comps].iter().enumerate() {
                let Some(qt) = qts[ci] else {
                    return Err(ImgError::malformed("missing JPEG quantization table", None));
                };
                let stride = renderer.layout.strides[ci];
                let strip = &mut renderer.strips[ci];
                let c_blocks = &coeffs[ci];
                for v in 0..comp.v_samp {
                    let by = mcu_y * comp.v_samp + v;
                    if by >= comp.blocks_y {
                        break;
                    }
                    let row_off = v * S * stride;
                    let blk_row = by * comp.blocks_x;
                    for bx in 0..comp.blocks_x {
                        idct_scaled_dequant::<S>(
                            &c_blocks[blk_row + bx],
                            &qt.nat,
                            &mut strip[row_off + bx * S..],
                            stride,
                        );
                    }
                }
            }
            renderer.emit_mcu_row(mcu_y, &mut out);
        }
        Ok(out)
    }
}

/// Apply an EXIF [`Orientation`] to an interleaved `u8` raster (`bpp` = 1 or 3),
/// performing non-transposing transforms in place and charging the second
/// scaled buffer to `budget` for dimension-swapping transforms (`5..=8`).
pub(in super::super) fn orient_interleaved_u8(
    mut src: Vec<u8>,
    width: u32,
    height: u32,
    bpp: usize,
    orientation: Orientation,
    meta_bytes: u64,
    budget: &ResourceBudget,
) -> ImgResult<(u32, u32, Vec<u8>)> {
    let w = width as usize;
    let h = height as usize;
    let row_bytes = w * bpp;
    match orientation {
        Orientation::Normal => Ok((width, height, src)),
        Orientation::FlipHorizontal => {
            for y in 0..h {
                let row = &mut src[y * row_bytes..(y + 1) * row_bytes];
                for x in 0..(w / 2) {
                    let l = x * bpp;
                    let r = (w - 1 - x) * bpp;
                    for c in 0..bpp {
                        row.swap(l + c, r + c);
                    }
                }
            }
            Ok((width, height, src))
        }
        Orientation::FlipVertical => {
            for y in 0..(h / 2) {
                let (top_part, bot_part) = src.split_at_mut((h - 1 - y) * row_bytes);
                let top = &mut top_part[y * row_bytes..(y + 1) * row_bytes];
                let bot = &mut bot_part[..row_bytes];
                top.swap_with_slice(bot);
            }
            Ok((width, height, src))
        }
        Orientation::Rotate180 => {
            let total_px = w * h;
            for i in 0..(total_px / 2) {
                let l = i * bpp;
                let r = (total_px - 1 - i) * bpp;
                for c in 0..bpp {
                    src.swap(l + c, r + c);
                }
            }
            Ok((width, height, src))
        }
        Orientation::Transpose
        | Orientation::Rotate90
        | Orientation::Transverse
        | Orientation::Rotate270 => {
            let (ow, oh) = orientation.oriented_dims(width, height);
            budget.check_dimensions(ow, oh)?;
            let peak = checked_add(
                meta_bytes,
                (src.len() as u64)
                    .checked_mul(2)
                    .ok_or_else(|| ImgError::overflow("jpeg_orient_bytes", None, None))?,
                "jpeg_orient_peak",
            )?;
            budget.check_alloc_bytes(peak)?;
            let mut dst = alloc_zeroed_u8(src.len(), budget)?;
            let ow_u = ow as usize;
            let oh_u = oh as usize;
            for oy in 0..oh_u {
                let dst_row = oy * ow_u * bpp;
                for ox in 0..ow_u {
                    let (sx, sy) = orientation.map_oriented_to_source(ox, oy, w, h);
                    let s = (sy * w + sx) * bpp;
                    let d = dst_row + ox * bpp;
                    dst[d..d + bpp].copy_from_slice(&src[s..s + bpp]);
                }
            }
            Ok((ow, oh, dst))
        }
    }
}
