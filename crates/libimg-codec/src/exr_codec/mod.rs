//! Clean-room OpenEXR v2 decoder and lossless encoder (`#![forbid(unsafe_code)]`).
//!
//! Implements the ASWF OpenEXR v2 file layout and standard compression formats
//! over [`libimg_io::deflate`] with strict cumulative [`ResourceBudget`]
//! (`B1–B10`) accounting:
//! - Single-part and multi-part headers (selecting the first non-deep
//!   `RGBA`/`RGB`/`Y`/single-channel part).
//! - Scanline and tiled (`ONE_LEVEL`, `MIPMAP_LEVELS`, `RIPMAP_LEVELS` level 0)
//!   chunks in `INCREASING_Y`, `DECREASING_Y`, and `RANDOM_Y` line orders.
//! - `UINT`, `HALF`, and `FLOAT` channels decoded directly into a single
//!   native-endian `PixelFormat::RGBA_F32` buffer without clamping HDR values
//!   (`> 1.0`, `< 0.0`, `-0.0`, `NaN`, `±Inf`).
//! - Decode compressions: `Uncompressed` (0), `RLE` (1), `ZIPS` (2), `ZIP` (3),
//!   `PIZ` (4), `PXR24` (5), `B44` (6), `B44A` (7), `DWAA` (8), `DWAB` (9).
//! - Encode compressions (`F16`/`F32`, `Gray`/`Rgb`/`Rgba`): `Uncompressed`,
//!   `Rle`, `Zips`, `Zip` (default), and `Piz`.

mod b44;
mod compress;
mod dwa;
mod huf;
mod piz;

use libimg_core::{
    AlphaMode, BudgetKind, ChannelLayout, ColorInfo, DecodeCapabilities, ImageSpec, ImgError,
    ImgResult, PixelFormat, Primaries, ResourceBudget, SampleType, SeekTier, TransferFn,
};
use libimg_io::cursor::{CycleGuard, SafeCursor};

use crate::preflight::{openexr_lines_per_chunk, openexr_tile_chunk_count};
use crate::{ContainerKind, DecodedImage, PreflightReport, preflight};

use self::b44::{B44Scratch, decompress_b44};
use self::compress::{
    compress_rle, compress_zip, decompress_pxr24, decompress_rle, decompress_zip,
    pxr24_uncompressed_len,
};
pub use self::dwa::{
    DEFAULT_DWA_COMPRESSION_LEVEL, ExrDwaAcCompression, ExrDwaOptions, MAX_DWA_COMPRESSION_LEVEL,
};
use self::dwa::{
    DwaEncodeBlock, DwaEncodeScratch, DwaQuantTables, DwaScratch, compress_dwa, decompress_dwa,
    zlib_worst_case_bytes,
};
use self::piz::{
    PizDecodeScratch, PizEncodeScratch, compress_piz, decode_piz_into_rgba,
    decode_piz_pair_into_rgba,
};

const EXR_MAGIC: [u8; 4] = [0x76, 0x2F, 0x31, 0x01];
const EXR_VERSION: u32 = 2;
const FLAG_SINGLE_TILE: u32 = 0x0200;
const FLAG_LONG_NAMES: u32 = 0x0400;
const FLAG_NON_IMAGE: u32 = 0x0800;
const FLAG_MULTIPART: u32 = 0x1000;
const VALID_VERSION_MASK: u32 =
    0xFF | FLAG_SINGLE_TILE | FLAG_LONG_NAMES | FLAG_NON_IMAGE | FLAG_MULTIPART;
const MAX_NAME_LEN: usize = 255;
const RATIO_CHECK_FLOOR: u64 = 64 * 1024;

pub(super) const ONE_F32_NE: [u8; 4] = 1.0_f32.to_ne_bytes();

/// Scanline compression method for OpenEXR encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ExrCompression {
    /// Uncompressed scanlines, 1 line per block (`NO_COMPRESSION = 0`).
    Uncompressed,
    /// Byte-reordered, delta-predicted run-length encoding, 1 line per block (`RLE = 1`).
    Rle,
    /// Byte-reordered, delta-predicted zlib, 1 line per block (`ZIPS = 2`).
    Zips,
    /// Byte-reordered, delta-predicted zlib, 16 lines per block (`ZIP = 3`).
    #[default]
    Zip,
    /// Bitmap LUT + 2D Haar wavelet + canonical Huffman, 32 lines per block (`PIZ = 4`).
    Piz,
    /// Lossy 8x8 DCT + Huffman/DEFLATE (lossless RLE alpha), 32 lines per block (`DWAA = 8`).
    Dwaa,
    /// Lossy 8x8 DCT + Huffman/DEFLATE (lossless RLE alpha), 256 lines per block (`DWAB = 9`).
    Dwab,
}

impl ExrCompression {
    const fn code(self) -> u8 {
        match self {
            Self::Uncompressed => 0,
            Self::Rle => 1,
            Self::Zips => 2,
            Self::Zip => 3,
            Self::Piz => 4,
            Self::Dwaa => 8,
            Self::Dwab => 9,
        }
    }

    const fn lines_per_block(self) -> u32 {
        match self {
            Self::Uncompressed | Self::Rle | Self::Zips => 1,
            Self::Zip => 16,
            Self::Piz | Self::Dwaa => 32,
            Self::Dwab => 256,
        }
    }

    const fn is_dwa(self) -> bool {
        matches!(self, Self::Dwaa | Self::Dwab)
    }
}

/// Options controlling [`encode_exr_with_options`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct ExrEncodeOptions {
    /// Scanline compression method (default [`ExrCompression::Zip`]).
    pub compression: ExrCompression,
}

/// Cumulative live-memory tracker guarding every decoder heap allocation
/// against [`ResourceBudget::check_alloc_bytes`] before `try_reserve_exact`.
pub(super) struct LiveBudget<'a> {
    budget: &'a ResourceBudget,
    live: u64,
    pub(super) simd: bool,
}

impl<'a> LiveBudget<'a> {
    fn new(budget: &'a ResourceBudget, simd: bool) -> Self {
        Self {
            budget,
            live: 0,
            simd,
        }
    }

    #[inline]
    pub(super) fn mark(&self) -> u64 {
        self.live
    }

    #[inline]
    pub(super) fn restore(&mut self, mark: u64) {
        self.live = mark;
    }

    #[inline]
    pub(super) fn can_reserve(&self, bytes: u64) -> bool {
        self.live
            .checked_add(bytes)
            .is_some_and(|next| self.budget.check_alloc_bytes(next).is_ok())
    }

    #[inline]
    pub(super) fn reserve(&mut self, bytes: u64) -> ImgResult<()> {
        let next = self
            .live
            .checked_add(bytes)
            .ok_or_else(|| ImgError::overflow("exr_live_bytes", Some(self.live), Some(bytes)))?;
        self.budget.check_alloc_bytes(next)?;
        self.live = next;
        Ok(())
    }

    #[inline]
    pub(super) fn release(&mut self, bytes: u64) {
        self.live = self.live.saturating_sub(bytes);
    }

    #[cold]
    fn oom_error(&self, extra: u64) -> ImgError {
        ImgError::budget_exceeded(
            BudgetKind::LiveBytes,
            self.budget.max_live_bytes,
            self.live.saturating_add(extra),
        )
    }

    pub(super) fn alloc_cap<T>(&mut self, cap: usize) -> ImgResult<Vec<T>> {
        let bytes = (cap as u64)
            .checked_mul(core::mem::size_of::<T>() as u64)
            .ok_or_else(|| ImgError::overflow("exr_alloc_bytes", Some(cap as u64), None))?;
        self.reserve(bytes)?;
        let mut v = Vec::new();
        if v.try_reserve_exact(cap).is_err() {
            self.release(bytes);
            return Err(self.oom_error(bytes));
        }
        Ok(v)
    }

    pub(super) fn alloc_zeroed(&mut self, len: usize) -> ImgResult<Vec<u8>> {
        let mut v = self.alloc_cap::<u8>(len)?;
        v.resize(len, 0);
        Ok(v)
    }

    pub(super) fn ensure_cap<T>(&mut self, v: &mut Vec<T>, min_cap: usize) -> ImgResult<()> {
        let cur_cap = v.capacity();
        if min_cap <= cur_cap {
            return Ok(());
        }
        let delta_elems = min_cap - cur_cap;
        let delta_bytes = (delta_elems as u64)
            .checked_mul(core::mem::size_of::<T>() as u64)
            .ok_or_else(|| ImgError::overflow("exr_grow_bytes", Some(min_cap as u64), None))?;
        self.reserve(delta_bytes)?;
        let add = min_cap - v.len();
        if v.try_reserve_exact(add).is_err() {
            self.release(delta_bytes);
            return Err(self.oom_error(delta_bytes));
        }
        Ok(())
    }

    pub(super) fn ensure_len<T: Copy>(
        &mut self,
        v: &mut Vec<T>,
        min_len: usize,
        fill: T,
    ) -> ImgResult<()> {
        if v.len() >= min_len {
            return Ok(());
        }
        self.ensure_cap(v, min_len)?;
        v.resize(min_len, fill);
        Ok(())
    }
}

pub(super) fn try_ensure_cap<T>(v: &mut Vec<T>, min_cap: usize) -> ImgResult<()> {
    if min_cap <= v.capacity() {
        return Ok(());
    }
    let add = min_cap - v.len();
    v.try_reserve_exact(add)
        .map_err(|_| ImgError::overflow("exr_encode_alloc", Some(min_cap as u64), None))
}

pub(super) fn try_ensure_len<T: Copy>(v: &mut Vec<T>, min_len: usize, fill: T) -> ImgResult<()> {
    if v.len() >= min_len {
        return Ok(());
    }
    try_ensure_cap(v, min_len)?;
    v.resize(min_len, fill);
    Ok(())
}

fn try_alloc_zeroed(len: usize) -> ImgResult<Vec<u8>> {
    let mut v = Vec::new();
    try_ensure_len(&mut v, len, 0)?;
    Ok(v)
}

#[inline]
fn try_extend(out: &mut Vec<u8>, bytes: &[u8]) -> ImgResult<()> {
    if out.capacity() - out.len() < bytes.len() {
        out.try_reserve(bytes.len()).map_err(|_| {
            ImgError::overflow(
                "exr_encode_output",
                Some(out.len() as u64),
                Some(bytes.len() as u64),
            )
        })?;
    }
    out.extend_from_slice(bytes);
    Ok(())
}

pub(super) use libimg_io::container::{f16_to_f32, f16_to_f32_bits, f32_to_f16_bits};

/// Convert 8 binary16 bit patterns to binary32 bit patterns using branchless
/// arithmetic masks so scalar builds auto-vectorize cleanly.
#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
pub(super) fn f16_to_f32_bits_8(src: &[u16; 8], use_simd: bool) -> [u32; 8] {
    #[cfg(feature = "simd")]
    if use_simd {
        let mut out = [0u32; 8];
        libimg_simd::exr_f16_to_f32_bits(src, &mut out);
        return out;
    }
    #[cfg(not(feature = "simd"))]
    let _ = use_simd;
    let mut out = [0u32; 8];
    let mut special = 0u32;
    for i in 0..8 {
        let h = src[i];
        let sign = u32::from(h & 0x8000) << 16;
        let abs = u32::from(h & 0x7fff);
        // Zero stays `sign`; normal (`0x0400..0x7c00`) gets `sign | ((abs << 13) + 0x3800_0000)`.
        // Flag only subnormals (`1..=0x03ff`) and Inf/NaN (`>= 0x7c00`).
        let nz_mask = (0i32.wrapping_sub(abs as i32) >> 31) as u32;
        let is_sub = (abs.wrapping_sub(1) < 0x03ff) as u32;
        let is_hi = (abs >= 0x7c00) as u32;
        special |= is_sub | is_hi;
        out[i] = sign | (((abs << 13) + 0x3800_0000) & nz_mask);
    }
    if special != 0 {
        for i in 0..8 {
            out[i] = f16_to_f32_bits(src[i]);
        }
    }
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ExrSampleType {
    Uint,
    Half,
    Float,
}

impl ExrSampleType {
    #[inline]
    pub(super) const fn bytes_per_sample(self) -> usize {
        match self {
            Self::Half => 2,
            Self::Uint | Self::Float => 4,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) struct ExrChannel<'a> {
    pub(super) name: &'a [u8],
    pub(super) sample_type: ExrSampleType,
    pub(super) p_linear: bool,
    pub(super) x_sampling: i32,
    pub(super) y_sampling: i32,
    pub(super) byte_offset: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Compression {
    Uncompressed,
    Rle,
    Zips,
    Zip,
    Piz,
    Pxr24,
    B44,
    B44a,
    Dwaa,
    Dwab,
}

impl Compression {
    fn from_code(code: u8) -> ImgResult<Self> {
        match code {
            0 => Ok(Self::Uncompressed),
            1 => Ok(Self::Rle),
            2 => Ok(Self::Zips),
            3 => Ok(Self::Zip),
            4 => Ok(Self::Piz),
            5 => Ok(Self::Pxr24),
            6 => Ok(Self::B44),
            7 => Ok(Self::B44a),
            8 => Ok(Self::Dwaa),
            9 => Ok(Self::Dwab),
            other => Err(ImgError::unsupported(
                format!("unsupported OpenEXR compression method {other}"),
                None,
            )),
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct Box2i {
    x_min: i32,
    y_min: i32,
    width: u32,
    height: u32,
}

#[derive(Debug, Clone, Copy)]
struct TileDesc {
    x_size: u32,
    y_size: u32,
    mode: u8,
}

struct PartHeader<'a> {
    name: Option<&'a [u8]>,
    channels: Vec<ExrChannel<'a>>,
    bytes_per_pixel: usize,
    compression_code: u8,
    data_window: Box2i,
    display_window: Box2i,
    is_tiled: bool,
    is_deep: bool,
    tiles: Option<TileDesc>,
    chunk_count: u64,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct ExrChannelSlot {
    pub(super) byte_offset: usize,
    pub(super) sample_type: ExrSampleType,
}

impl ExrChannelSlot {
    #[inline]
    fn slice(self, line: &[u8], block_w: usize, src_x0: usize, copy_w: usize) -> &[u8] {
        let bps = self.sample_type.bytes_per_sample();
        let start = self.byte_offset * block_w + src_x0 * bps;
        &line[start..start + copy_w * bps]
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) enum ExrChannelMode {
    Rgb {
        r: ExrChannelSlot,
        g: ExrChannelSlot,
        b: ExrChannelSlot,
    },
    Rgba {
        r: ExrChannelSlot,
        g: ExrChannelSlot,
        b: ExrChannelSlot,
        a: ExrChannelSlot,
    },
    Gray(ExrChannelSlot),
}

impl ExrChannelMode {
    #[inline]
    pub(super) fn uses_byte_offset(self, off: usize) -> bool {
        match self {
            Self::Rgb { r, g, b } => {
                r.byte_offset == off || g.byte_offset == off || b.byte_offset == off
            }
            Self::Rgba { r, g, b, a } => {
                r.byte_offset == off
                    || g.byte_offset == off
                    || b.byte_offset == off
                    || a.byte_offset == off
            }
            Self::Gray(y) => y.byte_offset == off,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) struct BlockClip {
    pub(super) bw: usize,
    pub(super) bh: usize,
    pub(super) expected_len: usize,
    pub(super) src_x0: usize,
    pub(super) dst_x0: usize,
    pub(super) copy_w: usize,
    pub(super) src_y0: usize,
    pub(super) dst_y0: usize,
    pub(super) copy_h: usize,
    pub(super) disp_w: usize,
}

#[derive(Default)]
struct DecodeScratch {
    block: Vec<u8>,
    aux: Vec<u8>,
    piz: PizDecodeScratch,
    piz2: PizDecodeScratch,
    b44: B44Scratch,
    dwa: DwaScratch,
}

fn read_cstr_slice<'a>(src: &'a [u8], pos: &mut usize, max_len: usize) -> ImgResult<&'a [u8]> {
    let start = *pos;
    let rem = src.get(start..).ok_or_else(|| {
        ImgError::malformed("unexpected EOF reading OpenEXR string", Some(start as u64))
    })?;
    let limit = rem.len().min(max_len + 1);
    let Some(nul) = rem[..limit].iter().position(|&b| b == 0) else {
        return Err(ImgError::malformed(
            "unterminated or overlong OpenEXR string",
            Some(start as u64),
        ));
    };
    *pos = start + nul + 1;
    Ok(&rem[..nul])
}

fn parse_box2i(
    bytes: &[u8],
    offset: u64,
    label: &str,
    budget: &ResourceBudget,
) -> ImgResult<Box2i> {
    if bytes.len() != 16 {
        return Err(ImgError::malformed(
            format!("invalid OpenEXR {label} size"),
            Some(offset),
        ));
    }
    let mut cur = SafeCursor::new(bytes);
    let x_min = cur.read_i32_le()?;
    let y_min = cur.read_i32_le()?;
    let x_max = cur.read_i32_le()?;
    let y_max = cur.read_i32_le()?;
    let w_i64 = i64::from(x_max) - i64::from(x_min) + 1;
    let h_i64 = i64::from(y_max) - i64::from(y_min) + 1;
    if w_i64 <= 0 || h_i64 <= 0 {
        return Err(ImgError::malformed(
            format!("OpenEXR {label} has non-positive dimensions"),
            Some(offset),
        ));
    }
    let width = u32::try_from(w_i64).map_err(|_| {
        ImgError::budget_exceeded(BudgetKind::Width, u64::from(budget.max_width), w_i64 as u64)
    })?;
    let height = u32::try_from(h_i64).map_err(|_| {
        ImgError::budget_exceeded(
            BudgetKind::Height,
            u64::from(budget.max_height),
            h_i64 as u64,
        )
    })?;
    budget.check_dimensions(width, height)?;
    Ok(Box2i {
        x_min,
        y_min,
        width,
        height,
    })
}

fn parse_chlist<'a>(
    bytes: &'a [u8],
    offset: u64,
    live: &mut LiveBudget<'_>,
) -> ImgResult<(Vec<ExrChannel<'a>>, usize)> {
    // Each channel entry is at least 18 bytes (1B name + NUL + 16B fields).
    let max_channels = bytes.len() / 18;
    let mut channels = live.alloc_cap::<ExrChannel<'a>>(max_channels)?;
    let mut pos = 0usize;
    let mut terminated = false;
    while pos < bytes.len() {
        let name = read_cstr_slice(bytes, &mut pos, MAX_NAME_LEN)?;
        if name.is_empty() {
            terminated = true;
            break;
        }
        let Some(fields) = bytes.get(pos..pos + 16) else {
            return Err(ImgError::malformed(
                "truncated OpenEXR channel descriptor",
                Some(offset + pos as u64),
            ));
        };
        let mut fc = SafeCursor::new(fields);
        let pixel_type = fc.read_i32_le()?;
        let p_linear = fc.read_u8()? != 0;
        let _reserved = fc.read_array::<3>()?;
        let x_sampling = fc.read_i32_le()?;
        let y_sampling = fc.read_i32_le()?;
        pos += 16;

        let sample_type = match pixel_type {
            0 => ExrSampleType::Uint,
            1 => ExrSampleType::Half,
            2 => ExrSampleType::Float,
            other => {
                return Err(ImgError::malformed(
                    format!("invalid OpenEXR channel pixel type {other}"),
                    Some(offset + pos as u64),
                ));
            }
        };
        if x_sampling <= 0 || y_sampling <= 0 {
            return Err(ImgError::malformed(
                "OpenEXR channel sampling factor must be positive",
                Some(offset + pos as u64),
            ));
        }
        channels.push(ExrChannel {
            name,
            sample_type,
            p_linear,
            x_sampling,
            y_sampling,
            byte_offset: 0,
        });
    }
    if !terminated || pos != bytes.len() {
        return Err(ImgError::malformed(
            "malformed OpenEXR channel list terminator",
            Some(offset + pos as u64),
        ));
    }
    if channels.is_empty() {
        return Err(ImgError::malformed(
            "OpenEXR part contains zero channels",
            Some(offset),
        ));
    }

    // OpenEXR stores channels in alphabetical order with unique names.
    libimg_core::sort_unstable_compact_by(&mut channels, |a, b| a.name.cmp(b.name));
    let mut bpp = 0usize;
    for i in 0..channels.len() {
        if i > 0 && channels[i - 1].name == channels[i].name {
            return Err(ImgError::malformed(
                "duplicate OpenEXR channel name",
                Some(offset),
            ));
        }
        channels[i].byte_offset = bpp;
        let bps = channels[i].sample_type.bytes_per_sample();
        bpp = bpp
            .checked_add(bps)
            .ok_or_else(|| ImgError::overflow("exr_bpp", Some(bpp as u64), Some(bps as u64)))?;
    }
    Ok((channels, bpp))
}

#[derive(Clone, Copy)]
struct VersionFlags {
    single_tile: bool,
    non_image: bool,
    multipart: bool,
}

struct HeaderParseCtx<'a, 'b> {
    flags: VersionFlags,
    budget: &'a ResourceBudget,
    live: &'b mut LiveBudget<'a>,
    guard: CycleGuard,
    metadata_bytes: u64,
}

fn parse_one_header<'a>(
    src: &'a [u8],
    pos: &mut usize,
    ctx: &mut HeaderParseCtx<'_, '_>,
) -> ImgResult<PartHeader<'a>> {
    let mut part_name: Option<&'a [u8]> = None;
    let mut part_type: Option<&'a [u8]> = None;
    let mut channels: Option<(Vec<ExrChannel<'a>>, usize)> = None;
    let mut compression: Option<u8> = None;
    let mut line_order: Option<u8> = None;
    let mut data_window: Option<Box2i> = None;
    let mut display_window: Option<Box2i> = None;
    let mut tiles: Option<TileDesc> = None;
    let mut declared_chunks: Option<u64> = None;

    loop {
        ctx.guard.visit_offset(*pos as u64)?;
        let attr_name = read_cstr_slice(src, pos, MAX_NAME_LEN)?;
        if attr_name.is_empty() {
            break;
        }
        let attr_type = read_cstr_slice(src, pos, MAX_NAME_LEN)?;
        if attr_type.is_empty() {
            return Err(ImgError::malformed(
                "empty OpenEXR attribute type name",
                Some(*pos as u64),
            ));
        }
        let Some(sz_bytes) = src.get(*pos..*pos + 4) else {
            return Err(ImgError::malformed(
                "truncated OpenEXR attribute size",
                Some(*pos as u64),
            ));
        };
        let attr_size = u32::from_le_bytes([sz_bytes[0], sz_bytes[1], sz_bytes[2], sz_bytes[3]]);
        *pos += 4;
        if attr_size > i32::MAX as u32 {
            return Err(ImgError::malformed(
                "negative OpenEXR attribute size",
                Some((*pos - 4) as u64),
            ));
        }
        let attr_size_u64 = u64::from(attr_size);
        ctx.budget.check_chunk_bytes(attr_size_u64)?;
        ctx.metadata_bytes = ctx
            .metadata_bytes
            .checked_add(attr_size_u64)
            .ok_or_else(|| {
                ImgError::overflow(
                    "exr_metadata_bytes",
                    Some(ctx.metadata_bytes),
                    Some(attr_size_u64),
                )
            })?;
        ctx.budget.check_metadata_bytes(ctx.metadata_bytes)?;

        let attr_len = usize::try_from(attr_size)
            .map_err(|_| ImgError::overflow("exr_attr_size_usize", Some(attr_size_u64), None))?;
        let val_off = *pos as u64;
        let Some(val) = src.get(*pos..pos.saturating_add(attr_len)) else {
            return Err(ImgError::malformed_bounds(
                "truncated OpenEXR attribute payload",
                Some(val_off),
                attr_size_u64,
                src.len().saturating_sub(*pos) as u64,
            ));
        };
        if val.len() != attr_len {
            return Err(ImgError::malformed(
                "truncated OpenEXR attribute payload",
                Some(val_off),
            ));
        }
        *pos += attr_len;

        match (attr_name, attr_type) {
            (b"channels", b"chlist") => {
                if let Some((old, _)) = channels.take() {
                    let old_bytes =
                        (old.capacity() as u64) * (core::mem::size_of::<ExrChannel<'_>>() as u64);
                    drop(old);
                    ctx.live.release(old_bytes);
                }
                channels = Some(parse_chlist(val, val_off, ctx.live)?);
            }
            (b"compression", b"compression") => {
                if val.len() != 1 {
                    return Err(ImgError::malformed(
                        "invalid OpenEXR compression attribute size",
                        Some(val_off),
                    ));
                }
                compression = Some(val[0]);
            }
            (b"lineOrder", b"lineOrder") => {
                if val.len() != 1 || val[0] > 2 {
                    return Err(ImgError::malformed(
                        "invalid OpenEXR lineOrder attribute",
                        Some(val_off),
                    ));
                }
                line_order = Some(val[0]);
            }
            (b"dataWindow", b"box2i") => {
                data_window = Some(parse_box2i(val, val_off, "dataWindow", ctx.budget)?);
            }
            (b"displayWindow", b"box2i") => {
                display_window = Some(parse_box2i(val, val_off, "displayWindow", ctx.budget)?);
            }
            (b"tiles", b"tiledesc") => {
                if val.len() != 9 {
                    return Err(ImgError::malformed(
                        "invalid OpenEXR tiledesc attribute size",
                        Some(val_off),
                    ));
                }
                let x_size = u32::from_le_bytes([val[0], val[1], val[2], val[3]]);
                let y_size = u32::from_le_bytes([val[4], val[5], val[6], val[7]]);
                let mode = val[8];
                if x_size == 0 || y_size == 0 {
                    return Err(ImgError::malformed(
                        "OpenEXR tile size must be non-zero",
                        Some(val_off),
                    ));
                }
                tiles = Some(TileDesc {
                    x_size,
                    y_size,
                    mode,
                });
            }
            (b"name", b"string") => {
                part_name = Some(val);
            }
            (b"type", b"string") => {
                part_type = Some(val);
            }
            (b"chunkCount", b"int") => {
                if val.len() != 4 {
                    return Err(ImgError::malformed(
                        "invalid OpenEXR chunkCount attribute size",
                        Some(val_off),
                    ));
                }
                let cc = i32::from_le_bytes([val[0], val[1], val[2], val[3]]);
                if cc < 0 {
                    return Err(ImgError::malformed(
                        "negative OpenEXR chunkCount attribute",
                        Some(val_off),
                    ));
                }
                declared_chunks = Some(cc as u64);
            }
            (b"pixelAspectRatio", b"float") | (b"screenWindowWidth", b"float")
                if val.len() != 4 =>
            {
                return Err(ImgError::malformed(
                    "invalid OpenEXR float attribute size",
                    Some(val_off),
                ));
            }
            (b"screenWindowCenter", b"v2f") if val.len() != 8 => {
                return Err(ImgError::malformed(
                    "invalid OpenEXR screenWindowCenter attribute size",
                    Some(val_off),
                ));
            }
            _ => {}
        }
    }

    let (channels, bytes_per_pixel) = channels
        .ok_or_else(|| ImgError::malformed("OpenEXR header missing channels attribute", None))?;
    let compression_code = compression
        .ok_or_else(|| ImgError::malformed("OpenEXR header missing compression attribute", None))?;
    let _line_order = line_order
        .ok_or_else(|| ImgError::malformed("OpenEXR header missing lineOrder attribute", None))?;
    let data_window = data_window
        .ok_or_else(|| ImgError::malformed("OpenEXR header missing dataWindow attribute", None))?;
    let display_window = display_window.ok_or_else(|| {
        ImgError::malformed("OpenEXR header missing displayWindow attribute", None)
    })?;

    let (is_tiled, is_deep) = match part_type {
        Some(b"scanlineimage") => (false, false),
        Some(b"tiledimage") => (true, false),
        Some(b"deepscanline") => (false, true),
        Some(b"deeptile") => (true, true),
        Some(_) => {
            return Err(ImgError::unsupported(
                "unsupported OpenEXR part type attribute",
                None,
            ));
        }
        None => {
            if ctx.flags.multipart || ctx.flags.non_image {
                return Err(ImgError::malformed(
                    "OpenEXR multipart/deep header missing type attribute",
                    None,
                ));
            }
            (ctx.flags.single_tile, false)
        }
    };

    if (is_deep && !ctx.flags.non_image)
        || (!ctx.flags.multipart && !ctx.flags.non_image && is_tiled != ctx.flags.single_tile)
    {
        return Err(ImgError::malformed(
            "OpenEXR part type disagrees with version flags",
            None,
        ));
    }
    if ctx.flags.multipart && part_name.is_none_or(<[u8]>::is_empty) {
        return Err(ImgError::malformed(
            "OpenEXR multipart header missing non-empty name attribute",
            None,
        ));
    }

    let computed_chunks = if is_tiled {
        let td = tiles
            .ok_or_else(|| ImgError::malformed("tiled OpenEXR missing tiles attribute", None))?;
        openexr_tile_chunk_count(
            data_window.width,
            data_window.height,
            td.x_size,
            td.y_size,
            td.mode,
        )?
    } else {
        let lpb = openexr_lines_per_chunk(compression_code);
        u64::from(data_window.height.div_ceil(lpb))
    };

    let chunk_count = match declared_chunks {
        Some(cc) => {
            if cc != computed_chunks {
                return Err(ImgError::malformed_bounds(
                    "OpenEXR chunkCount does not match header geometry",
                    None,
                    computed_chunks,
                    cc,
                ));
            }
            cc
        }
        None => {
            if ctx.flags.multipart || is_deep {
                return Err(ImgError::malformed(
                    "OpenEXR multipart/deep header missing chunkCount attribute",
                    None,
                ));
            }
            computed_chunks
        }
    };

    Ok(PartHeader {
        name: part_name,
        channels,
        bytes_per_pixel,
        compression_code,
        data_window,
        display_window,
        is_tiled,
        is_deep,
        tiles,
        chunk_count,
    })
}

fn select_exr_header(headers: &[PartHeader<'_>]) -> ImgResult<(usize, ExrChannelMode)> {
    for (idx, header) in headers.iter().enumerate() {
        if header.is_deep {
            continue;
        }
        let mut r = None;
        let mut g = None;
        let mut b = None;
        let mut a = None;
        let mut y = None;
        let mut first = None;
        for ch in &header.channels {
            let slot = ExrChannelSlot {
                byte_offset: ch.byte_offset,
                sample_type: ch.sample_type,
            };
            first.get_or_insert(slot);
            match ch.name {
                b"R" => {
                    r.get_or_insert(slot);
                }
                b"G" => {
                    g.get_or_insert(slot);
                }
                b"B" => {
                    b.get_or_insert(slot);
                }
                b"A" => {
                    a.get_or_insert(slot);
                }
                b"Y" => {
                    y.get_or_insert(slot);
                }
                _ => {}
            }
        }
        if let (Some(r), Some(g), Some(b)) = (r, g, b) {
            let mode = match a {
                Some(a) => ExrChannelMode::Rgba { r, g, b, a },
                None => ExrChannelMode::Rgb { r, g, b },
            };
            return Ok((idx, mode));
        }
        if let Some(y) = y {
            return Ok((idx, ExrChannelMode::Gray(y)));
        }
        if header.channels.len() == 1
            && let Some(slot) = first
        {
            return Ok((idx, ExrChannelMode::Gray(slot)));
        }
    }
    Err(ImgError::unsupported(
        "OpenEXR does not contain a non-deep RGB/RGBA/Gray layer",
        None,
    ))
}

/// Decode an OpenEXR image (`f16`/`f32`/`u32` 1/3/4-channel) into `PixelFormat::RGBA_F32`
/// without clamping HDR values (`> 1.0`, `< 0.0`, `NaN`, `Inf`), gated by
/// [`preflight::check_container_preflight`] and [`ResourceBudget`].
pub fn decode_exr(src: &[u8], budget: &ResourceBudget) -> ImgResult<DecodedImage> {
    let report = preflight::check_container_preflight(src, budget)?;
    decode_exr_preflighted(src, budget, &report, false)
}

pub(crate) fn decode_exr_preflighted(
    src: &[u8],
    budget: &ResourceBudget,
    report: &PreflightReport,
    simd_enabled: bool,
) -> ImgResult<DecodedImage> {
    if report.container != ContainerKind::OpenExr {
        return Err(ImgError::malformed(
            format!("expected OpenEXR container, got {:?}", report.container),
            Some(0),
        ));
    }
    if src.len() < 8 {
        return Err(ImgError::malformed("truncated OpenEXR header", Some(0)));
    }
    if src[0..4] != EXR_MAGIC {
        return Err(ImgError::malformed("invalid OpenEXR magic", Some(0)));
    }
    let version_field = u32::from_le_bytes([src[4], src[5], src[6], src[7]]);
    let version = version_field & 0xFF;
    if version != EXR_VERSION {
        return Err(ImgError::malformed(
            format!("unsupported OpenEXR version {version}"),
            Some(4),
        ));
    }
    if (version_field & !VALID_VERSION_MASK) != 0 {
        return Err(ImgError::unsupported(
            format!("unsupported OpenEXR version flags 0x{version_field:08x}"),
            Some(4),
        ));
    }
    let flags = VersionFlags {
        single_tile: (version_field & FLAG_SINGLE_TILE) != 0,
        non_image: (version_field & FLAG_NON_IMAGE) != 0,
        multipart: (version_field & FLAG_MULTIPART) != 0,
    };
    if flags.single_tile && (flags.non_image || flags.multipart) {
        return Err(ImgError::malformed(
            "OpenEXR single-tile flag cannot combine with deep or multipart flags",
            Some(4),
        ));
    }

    #[cfg(feature = "simd")]
    let use_simd = simd_enabled && libimg_simd::has_hw_exr_f16c();
    #[cfg(not(feature = "simd"))]
    let use_simd = {
        let _ = simd_enabled;
        false
    };
    let mut live = LiveBudget::new(budget, use_simd);
    let mut pos = 8usize;
    let mut headers = live.alloc_cap::<PartHeader<'_>>(1)?;
    let mut total_chunks = 0u64;
    {
        let mut ctx = HeaderParseCtx {
            flags,
            budget,
            live: &mut live,
            guard: CycleGuard::from_budget(budget),
            metadata_bytes: 0,
        };
        if flags.multipart {
            loop {
                let Some(&peek) = src.get(pos) else {
                    return Err(ImgError::malformed(
                        "truncated OpenEXR multipart header list",
                        Some(pos as u64),
                    ));
                };
                if peek == 0 {
                    pos += 1;
                    break;
                }
                let next_count = u32::try_from(headers.len() + 1).map_err(|_| {
                    ImgError::budget_exceeded(
                        BudgetKind::Frames,
                        u64::from(budget.max_frames),
                        (headers.len() as u64) + 1,
                    )
                })?;
                budget.check_frames(next_count)?;
                let part = parse_one_header(src, &mut pos, &mut ctx)?;
                if headers.iter().any(|h| h.name == part.name) {
                    return Err(ImgError::malformed(
                        "duplicate OpenEXR multipart header name",
                        None,
                    ));
                }
                total_chunks = total_chunks.checked_add(part.chunk_count).ok_or_else(|| {
                    ImgError::overflow(
                        "exr_total_chunks",
                        Some(total_chunks),
                        Some(part.chunk_count),
                    )
                })?;
                budget.check_tile_count(total_chunks)?;
                if headers.len() == headers.capacity() {
                    let new_cap = headers.capacity().saturating_mul(2);
                    ctx.live.ensure_cap(&mut headers, new_cap)?;
                }
                headers.push(part);
            }
            if headers.is_empty() {
                return Err(ImgError::malformed(
                    "OpenEXR multipart file contains zero parts",
                    Some(pos as u64),
                ));
            }
        } else {
            let part = parse_one_header(src, &mut pos, &mut ctx)?;
            total_chunks = part.chunk_count;
            budget.check_tile_count(total_chunks)?;
            headers.push(part);
        }
    }

    let total_table_bytes = total_chunks
        .checked_mul(8)
        .ok_or_else(|| ImgError::overflow("exr_chunk_table_bytes", Some(total_chunks), Some(8)))?;
    let table_end_u64 = (pos as u64).checked_add(total_table_bytes).ok_or_else(|| {
        ImgError::overflow("exr_table_end", Some(pos as u64), Some(total_table_bytes))
    })?;
    if table_end_u64 > src.len() as u64 {
        return Err(ImgError::malformed_bounds(
            "truncated OpenEXR chunk offset table",
            Some(pos as u64),
            total_table_bytes,
            src.len().saturating_sub(pos) as u64,
        ));
    }

    let (header_index, mode) = select_exr_header(&headers)?;
    let mut selected_table_start = pos;
    for h in &headers[..header_index] {
        selected_table_start += (h.chunk_count as usize) * 8;
    }

    // Release unselected part headers/channel lists from live budget before
    // allocating the output image and decompression scratch.
    let header_vec_bytes =
        (headers.capacity() as u64) * (core::mem::size_of::<PartHeader<'_>>() as u64);
    let header = headers.swap_remove(header_index);
    for other in headers {
        let ch_bytes =
            (other.channels.capacity() as u64) * (core::mem::size_of::<ExrChannel<'_>>() as u64);
        live.release(ch_bytes);
    }
    live.release(header_vec_bytes);

    if header
        .channels
        .iter()
        .any(|ch| ch.x_sampling != 1 || ch.y_sampling != 1)
    {
        return Err(ImgError::unsupported(
            "subsampled OpenEXR channels are not supported",
            None,
        ));
    }
    let compression = Compression::from_code(header.compression_code)?;

    let width = header.display_window.width;
    let height = header.display_window.height;
    let data_w = header.data_window.width;
    let data_h = header.data_window.height;

    let mut spec = ImageSpec::new(width, height, PixelFormat::RGBA_F32)?;
    let has_alpha = matches!(mode, ExrChannelMode::Rgba { .. });
    spec.color = ColorInfo {
        primaries: Primaries::Srgb,
        transfer: TransferFn::Linear,
        // Note: OpenEXR convention stores premultiplied alpha, but `decode_exr` preserves raw
        // decoded channel values without unpremultiplying (matching `image` crate parity).
        alpha: if has_alpha {
            AlphaMode::Straight
        } else {
            AlphaMode::Opaque
        },
        cicp: None,
        icc_profile: None,
    };
    budget.check_spec(&spec)?;

    let display_bytes = spec.buffer_bytes_u64()?;
    let data_pixels = u64::from(data_w)
        .checked_mul(u64::from(data_h))
        .ok_or_else(|| {
            ImgError::overflow(
                "exr_data_pixels",
                Some(u64::from(data_w)),
                Some(u64::from(data_h)),
            )
        })?;
    let data_rgba_bytes = data_pixels
        .checked_mul(16)
        .ok_or_else(|| ImgError::overflow("exr_data_bytes", Some(data_pixels), Some(16)))?;
    let raw_data_bytes = data_pixels
        .checked_mul(header.bytes_per_pixel as u64)
        .ok_or_else(|| {
            ImgError::overflow(
                "exr_raw_data_bytes",
                Some(data_pixels),
                Some(header.bytes_per_pixel as u64),
            )
        })?;
    budget.check_alloc_bytes(display_bytes.max(data_rgba_bytes))?;
    if compression != Compression::Uncompressed && raw_data_bytes > RATIO_CHECK_FLOOR {
        budget.check_decompressed_ratio(src.len() as u64, raw_data_bytes)?;
    }

    let out_len = usize::try_from(display_bytes)
        .map_err(|_| ImgError::overflow("exr_display_bytes_usize", Some(display_bytes), None))?;
    // `0.0_f32` is all-zero bytes, so pixels outside `dataWindow` stay exact `0.0`.
    let mut data = live.alloc_zeroed(out_len)?;

    let offset_x = i64::from(header.data_window.x_min) - i64::from(header.display_window.x_min);
    let offset_y = i64::from(header.data_window.y_min) - i64::from(header.display_window.y_min);
    let disp_w = width as usize;
    let disp_h = height as usize;
    let selected_table_len = (header.chunk_count as usize) * 8;
    let offset_table = src[selected_table_start..selected_table_start + selected_table_len]
        .as_chunks::<8>()
        .0;

    let mut scratch = DecodeScratch::default();
    let expected_part = if flags.multipart {
        Some(
            i32::try_from(header_index)
                .map_err(|_| ImgError::malformed("OpenEXR part index overflows i32", None))?,
        )
    } else {
        None
    };

    if header.is_tiled {
        let td = header
            .tiles
            .ok_or_else(|| ImgError::malformed("tiled OpenEXR missing tiles attribute", None))?;
        let tx_size = td.x_size as usize;
        let ty_size = td.y_size as usize;
        let cols0 = data_w.div_ceil(td.x_size) as usize;
        let rows0 = data_h.div_ceil(td.y_size) as usize;
        let level0_count = cols0 * rows0;
        let mut pending_piz: Option<(&[u8], BlockClip)> = None;

        for (idx, off_bytes) in offset_table.iter().enumerate() {
            let off = u64::from_le_bytes(*off_bytes);
            if off < table_end_u64 || off >= src.len() as u64 {
                return Err(ImgError::malformed(
                    format!("corrupt OpenEXR tile chunk offset {off} at index {idx}"),
                    Some(selected_table_start as u64 + (idx as u64) * 8),
                ));
            }
            let mut cpos = off as usize;
            check_part_prefix(src, &mut cpos, expected_part)?;
            let Some(thdr) = src.get(cpos..cpos + 20) else {
                return Err(ImgError::malformed(
                    "truncated OpenEXR tile chunk header",
                    Some(cpos as u64),
                ));
            };
            let tile_x = i32::from_le_bytes([thdr[0], thdr[1], thdr[2], thdr[3]]);
            let tile_y = i32::from_le_bytes([thdr[4], thdr[5], thdr[6], thdr[7]]);
            let level_x = i32::from_le_bytes([thdr[8], thdr[9], thdr[10], thdr[11]]);
            let level_y = i32::from_le_bytes([thdr[12], thdr[13], thdr[14], thdr[15]]);
            let data_size_i32 = i32::from_le_bytes([thdr[16], thdr[17], thdr[18], thdr[19]]);
            cpos += 20;
            let payload = slice_chunk_payload(src, cpos, data_size_i32, budget)?;

            if idx >= level0_count {
                // Higher MIPMAP/RIPMAP level: validate non-negative coords and skip decode.
                if tile_x < 0
                    || tile_y < 0
                    || level_x < 0
                    || level_y < 0
                    || (level_x == 0 && level_y == 0)
                {
                    return Err(ImgError::malformed(
                        "invalid OpenEXR higher-level tile coordinates",
                        Some(off),
                    ));
                }
                continue;
            }

            let exp_tx = idx % cols0;
            let exp_ty = idx / cols0;
            if level_x != 0
                || level_y != 0
                || tile_x < 0
                || tile_y < 0
                || tile_x as usize != exp_tx
                || tile_y as usize != exp_ty
            {
                return Err(ImgError::malformed(
                    format!(
                        "unexpected OpenEXR tile coordinates ({tile_x}, {tile_y}, {level_x}, {level_y}) at index {idx}"
                    ),
                    Some(off),
                ));
            }

            let bx = exp_tx * tx_size;
            let by = exp_ty * ty_size;
            let bw = (data_w as usize - bx).min(tx_size);
            let bh = (data_h as usize - by).min(ty_size);
            let bp = BlockPos {
                bx,
                by,
                bw,
                bh,
                offset_x,
                offset_y,
                disp_w,
                disp_h,
            };
            if !cfg!(target_arch = "wasm32")
                && compression == Compression::Piz
                && let Some(expected_len) = header
                    .bytes_per_pixel
                    .checked_mul(bw)
                    .and_then(|rs| rs.checked_mul(bh))
                && (2048..=(1 << 20)).contains(&expected_len)
                && payload.len() < expected_len
                && live.can_reserve((expected_len as u64).saturating_mul(2) + (2 << 20))
                && let Some((src_x0, dst_x0, copy_w)) = clip_axis(bx, bw, offset_x, disp_w)
                && let Some((src_y0, dst_y0, copy_h)) = clip_axis(by, bh, offset_y, disp_h)
            {
                let clip = BlockClip {
                    bw,
                    bh,
                    expected_len,
                    src_x0,
                    dst_x0,
                    copy_w,
                    src_y0,
                    dst_y0,
                    copy_h,
                    disp_w,
                };
                if let Some((prev_payload, prev_clip)) = pending_piz.take() {
                    decode_piz_pair_into_rgba(
                        (prev_payload, prev_clip, &mut scratch.piz),
                        (payload, clip, &mut scratch.piz2),
                        &header.channels,
                        mode,
                        &mut data,
                        &mut live,
                    )?;
                } else {
                    pending_piz = Some((payload, clip));
                }
                continue;
            }
            if let Some((prev_payload, prev_clip)) = pending_piz.take() {
                decode_piz_into_rgba(
                    prev_payload,
                    &header.channels,
                    mode,
                    prev_clip,
                    &mut data,
                    &mut scratch.piz,
                    &mut live,
                )?;
            }
            decode_one_block(
                payload,
                &header,
                compression,
                mode,
                bp,
                &mut data,
                (&mut scratch, &mut live),
            )?;
        }
        if let Some((prev_payload, prev_clip)) = pending_piz.take() {
            decode_piz_into_rgba(
                prev_payload,
                &header.channels,
                mode,
                prev_clip,
                &mut data,
                &mut scratch.piz,
                &mut live,
            )?;
        }
    } else {
        let lpb = openexr_lines_per_chunk(header.compression_code) as usize;
        let bw = data_w as usize;
        let dh = data_h as usize;
        for (idx, off_bytes) in offset_table.iter().enumerate() {
            let off = u64::from_le_bytes(*off_bytes);
            if off < table_end_u64 || off >= src.len() as u64 {
                return Err(ImgError::malformed(
                    format!("corrupt OpenEXR scanline chunk offset {off} at index {idx}"),
                    Some(selected_table_start as u64 + (idx as u64) * 8),
                ));
            }
            let mut cpos = off as usize;
            check_part_prefix(src, &mut cpos, expected_part)?;
            let Some(shdr) = src.get(cpos..cpos + 8) else {
                return Err(ImgError::malformed(
                    "truncated OpenEXR scanline chunk header",
                    Some(cpos as u64),
                ));
            };
            let y_coord = i32::from_le_bytes([shdr[0], shdr[1], shdr[2], shdr[3]]);
            let data_size_i32 = i32::from_le_bytes([shdr[4], shdr[5], shdr[6], shdr[7]]);
            cpos += 8;
            let payload = slice_chunk_payload(src, cpos, data_size_i32, budget)?;

            let by = idx * lpb;
            let bh = (dh - by).min(lpb);
            let exp_y = i64::from(header.data_window.y_min) + (by as i64);
            if i64::from(y_coord) != exp_y {
                return Err(ImgError::malformed(
                    format!(
                        "unexpected OpenEXR scanline y coordinate {y_coord} (expected {exp_y})"
                    ),
                    Some(off),
                ));
            }

            decode_one_block(
                payload,
                &header,
                compression,
                mode,
                BlockPos {
                    bx: 0,
                    by,
                    bw,
                    bh,
                    offset_x,
                    offset_y,
                    disp_w,
                    disp_h,
                },
                &mut data,
                (&mut scratch, &mut live),
            )?;
        }
    }

    let capabilities = DecodeCapabilities {
        seek_tier: SeekTier::TierBStrip1D,
        supports_roi: false,
        supports_streaming: false,
        max_bit_depth: 32,
        min_working_set_bytes: spec.row_bytes()? as u64,
        ..DecodeCapabilities::default()
    };

    DecodedImage::new(spec, capabilities, data)
}

#[inline]
fn check_part_prefix(src: &[u8], cpos: &mut usize, expected_part: Option<i32>) -> ImgResult<()> {
    let Some(exp) = expected_part else {
        return Ok(());
    };
    let Some(pb) = src.get(*cpos..*cpos + 4) else {
        return Err(ImgError::malformed(
            "truncated OpenEXR multipart chunk part number",
            Some(*cpos as u64),
        ));
    };
    let part = i32::from_le_bytes([pb[0], pb[1], pb[2], pb[3]]);
    if part != exp {
        return Err(ImgError::malformed(
            format!("OpenEXR chunk part number {part} does not match expected {exp}"),
            Some(*cpos as u64),
        ));
    }
    *cpos += 4;
    Ok(())
}

#[inline]
fn slice_chunk_payload<'a>(
    src: &'a [u8],
    cpos: usize,
    data_size_i32: i32,
    budget: &ResourceBudget,
) -> ImgResult<&'a [u8]> {
    if data_size_i32 < 0 {
        return Err(ImgError::malformed(
            "negative OpenEXR chunk pixel data size",
            Some(cpos.saturating_sub(4) as u64),
        ));
    }
    let data_size = data_size_i32 as u64;
    budget.check_chunk_bytes(data_size)?;
    let len = usize::try_from(data_size)
        .map_err(|_| ImgError::overflow("exr_chunk_size_usize", Some(data_size), None))?;
    if src.len() - cpos < len {
        return Err(ImgError::malformed_bounds(
            "truncated OpenEXR chunk pixel data",
            Some(cpos as u64),
            data_size,
            (src.len() - cpos) as u64,
        ));
    }
    Ok(&src[cpos..cpos + len])
}

struct BlockPos {
    bx: usize,
    by: usize,
    bw: usize,
    bh: usize,
    offset_x: i64,
    offset_y: i64,
    disp_w: usize,
    disp_h: usize,
}

fn decode_one_block(
    payload: &[u8],
    header: &PartHeader<'_>,
    compression: Compression,
    mode: ExrChannelMode,
    bp: BlockPos,
    out: &mut [u8],
    state: (&mut DecodeScratch, &mut LiveBudget<'_>),
) -> ImgResult<()> {
    let (scratch, live) = state;
    let row_stride = header
        .bytes_per_pixel
        .checked_mul(bp.bw)
        .ok_or_else(|| ImgError::overflow("exr_row_stride", Some(bp.bw as u64), None))?;
    let expected_len = row_stride.checked_mul(bp.bh).ok_or_else(|| {
        ImgError::overflow(
            "exr_block_bytes",
            Some(row_stride as u64),
            Some(bp.bh as u64),
        )
    })?;

    if payload.len() > expected_len {
        return Err(ImgError::malformed_bounds(
            "OpenEXR chunk payload exceeds uncompressed block size",
            None,
            expected_len as u64,
            payload.len() as u64,
        ));
    }
    if compression == Compression::Uncompressed && payload.len() != expected_len {
        return Err(ImgError::malformed_bounds(
            "OpenEXR uncompressed chunk byte length mismatch",
            None,
            expected_len as u64,
            payload.len() as u64,
        ));
    }

    let Some((src_x0, dst_x0, copy_w)) = clip_axis(bp.bx, bp.bw, bp.offset_x, bp.disp_w) else {
        return Ok(());
    };
    let Some((src_y0, dst_y0, copy_h)) = clip_axis(bp.by, bp.bh, bp.offset_y, bp.disp_h) else {
        return Ok(());
    };

    let clip = BlockClip {
        bw: bp.bw,
        bh: bp.bh,
        expected_len,
        src_x0,
        dst_x0,
        copy_w,
        src_y0,
        dst_y0,
        copy_h,
        disp_w: bp.disp_w,
    };

    // Per the OpenEXR spec, any block whose compressed size was not smaller
    // than its uncompressed size is stored verbatim as uncompressed LE bytes.
    if payload.len() == expected_len || compression == Compression::Uncompressed {
        blit_block_le(payload, row_stride, mode, clip, out, live.simd);
        return Ok(());
    }

    match compression {
        Compression::Uncompressed => Ok(()),
        Compression::Piz => decode_piz_into_rgba(
            payload,
            &header.channels,
            mode,
            clip,
            out,
            &mut scratch.piz,
            live,
        ),
        Compression::Rle => {
            live.ensure_len(&mut scratch.block, expected_len, 0)?;
            live.ensure_len(&mut scratch.aux, expected_len, 0)?;
            let dst = &mut scratch.block[..expected_len];
            decompress_rle(payload, &mut scratch.aux[..expected_len], dst)?;
            blit_block_le(dst, row_stride, mode, clip, out, live.simd);
            Ok(())
        }
        Compression::Zips | Compression::Zip => {
            live.ensure_len(&mut scratch.block, expected_len, 0)?;
            live.ensure_len(&mut scratch.aux, expected_len, 0)?;
            let dst = &mut scratch.block[..expected_len];
            decompress_zip(payload, &mut scratch.aux[..expected_len], dst)?;
            blit_block_le(dst, row_stride, mode, clip, out, live.simd);
            Ok(())
        }
        Compression::Pxr24 => {
            let pxr_len = pxr24_uncompressed_len(&header.channels, bp.bw, bp.bh)?;
            live.ensure_len(&mut scratch.block, expected_len, 0)?;
            live.ensure_len(&mut scratch.aux, pxr_len, 0)?;
            let dst = &mut scratch.block[..expected_len];
            decompress_pxr24(
                payload,
                &header.channels,
                bp.bw,
                bp.bh,
                &mut scratch.aux[..pxr_len],
                dst,
            )?;
            blit_block_le(dst, row_stride, mode, clip, out, live.simd);
            Ok(())
        }
        Compression::B44 | Compression::B44a => {
            live.ensure_len(&mut scratch.block, expected_len, 0)?;
            let dst = &mut scratch.block[..expected_len];
            decompress_b44(
                payload,
                &header.channels,
                bp.bw,
                bp.bh,
                row_stride,
                dst,
                (&mut scratch.b44, live),
            )?;
            blit_block_le(dst, row_stride, mode, clip, out, live.simd);
            Ok(())
        }
        Compression::Dwaa | Compression::Dwab => {
            let direct = decompress_dwa(
                payload,
                &header.channels,
                mode,
                clip,
                row_stride,
                out,
                (&mut scratch.dwa, &mut scratch.block, live),
            )?;
            if !direct {
                blit_block_le(
                    &scratch.block[..expected_len],
                    row_stride,
                    mode,
                    clip,
                    out,
                    live.simd,
                );
            }
            Ok(())
        }
    }
}

fn blit_block_le(
    block: &[u8],
    row_stride: usize,
    mode: ExrChannelMode,
    clip: BlockClip,
    out: &mut [u8],
    use_simd: bool,
) {
    let dst_row_bytes = clip.copy_w * 16;
    for dy in 0..clip.copy_h {
        let src_off = (clip.src_y0 + dy) * row_stride;
        let line = &block[src_off..src_off + row_stride];
        let dst_off = ((clip.dst_y0 + dy) * clip.disp_w + clip.dst_x0) * 16;
        let dst = out[dst_off..dst_off + dst_row_bytes]
            .as_chunks_mut::<16>()
            .0;
        write_exr_row(line, clip.bw, clip.src_x0, clip.copy_w, mode, dst, use_simd);
    }
}

/// Intersect `[pos, pos + len)` shifted by `offset` with `[0, disp_len)`,
/// returning `(src_start, dst_start, copy_len)` when non-empty.
#[inline]
fn clip_axis(
    pos: usize,
    len: usize,
    offset: i64,
    disp_len: usize,
) -> Option<(usize, usize, usize)> {
    let start = i128::try_from(pos).ok()? + i128::from(offset);
    let end = start + i128::try_from(len).ok()?;
    let limit = i128::try_from(disp_len).ok()?;
    let clipped_start = start.max(0);
    let clipped_end = end.min(limit);
    if clipped_start >= clipped_end {
        return None;
    }
    Some((
        (clipped_start - start) as usize,
        clipped_start as usize,
        (clipped_end - clipped_start) as usize,
    ))
}

#[inline]
pub(super) fn pack_rgba(r: [u8; 4], g: [u8; 4], b: [u8; 4], a: [u8; 4]) -> [u8; 16] {
    [
        r[0], r[1], r[2], r[3], g[0], g[1], g[2], g[3], b[0], b[1], b[2], b[3], a[0], a[1], a[2],
        a[3],
    ]
}

#[inline]
fn f16_le_to_f32_ne(bytes: [u8; 2]) -> [u8; 4] {
    f16_to_f32_bits(u16::from_le_bytes(bytes)).to_ne_bytes()
}

#[inline]
fn f32_le_to_ne(bytes: [u8; 4]) -> [u8; 4] {
    u32::from_le_bytes(bytes).to_ne_bytes()
}

#[inline]
fn write_channel_lane<const OFFSET: usize>(
    src: &[u8],
    sample_type: ExrSampleType,
    dst: &mut [[u8; 16]],
) {
    write_channel_lane_at(src, sample_type, dst, OFFSET);
}

#[cfg_attr(not(target_arch = "wasm32"), inline)]
fn write_channel_lane_at(
    src: &[u8],
    sample_type: ExrSampleType,
    dst: &mut [[u8; 16]],
    offset: usize,
) {
    match sample_type {
        ExrSampleType::Half => {
            for (px, &s) in dst.iter_mut().zip(src.as_chunks::<2>().0) {
                px[offset..offset + 4].copy_from_slice(&f16_le_to_f32_ne(s));
            }
        }
        ExrSampleType::Float => {
            for (px, &s) in dst.iter_mut().zip(src.as_chunks::<4>().0) {
                px[offset..offset + 4].copy_from_slice(&f32_le_to_ne(s));
            }
        }
        ExrSampleType::Uint => {
            for (px, &s) in dst.iter_mut().zip(src.as_chunks::<4>().0) {
                px[offset..offset + 4]
                    .copy_from_slice(&(u32::from_le_bytes(s) as f32).to_ne_bytes());
            }
        }
    }
}

#[inline]
fn f16_le_to_f32_64(src: &[[u8; 2]; 64], use_simd: bool) -> [u32; 64] {
    let mut out = [0u32; 64];
    #[cfg(feature = "simd")]
    if use_simd {
        let h = src.map(u16::from_le_bytes);
        libimg_simd::exr_f16_to_f32_bits(&h, &mut out);
        return out;
    }
    #[cfg(not(feature = "simd"))]
    let _ = use_simd;
    let mut special = 0u32;
    for i in 0..64 {
        let h = u16::from_le_bytes(src[i]);
        let sign = u32::from(h & 0x8000) << 16;
        let abs = u32::from(h & 0x7fff);
        special |= u32::from(abs.wrapping_sub(0x0400) >= 0x7800);
        out[i] = sign | ((abs << 13) + 0x3800_0000);
    }
    if special != 0 {
        for i in 0..64 {
            out[i] = f16_to_f32_bits(u16::from_le_bytes(src[i]));
        }
    }
    out
}

#[inline]
fn write_rgb_half_row(rs: &[u8], gs: &[u8], bs: &[u8], dst: &mut [[u8; 16]], use_simd: bool) {
    let (rc, rt) = rs.as_chunks::<2>().0.as_chunks::<64>();
    let (gc, gt) = gs.as_chunks::<2>().0.as_chunks::<64>();
    let (bc, bt) = bs.as_chunks::<2>().0.as_chunks::<64>();
    let (dc, dt) = dst.as_chunks_mut::<64>();
    for (((d64, r64), g64), b64) in dc.iter_mut().zip(rc).zip(gc).zip(bc) {
        let rf = f16_le_to_f32_64(r64, use_simd);
        let gf = f16_le_to_f32_64(g64, use_simd);
        let bf = f16_le_to_f32_64(b64, use_simd);
        for i in 0..64 {
            d64[i] = pack_rgba(
                rf[i].to_ne_bytes(),
                gf[i].to_ne_bytes(),
                bf[i].to_ne_bytes(),
                ONE_F32_NE,
            );
        }
    }
    for (((px, &rv), &gv), &bv) in dt.iter_mut().zip(rt).zip(gt).zip(bt) {
        *px = pack_rgba(
            f16_le_to_f32_ne(rv),
            f16_le_to_f32_ne(gv),
            f16_le_to_f32_ne(bv),
            ONE_F32_NE,
        );
    }
}

fn write_exr_row(
    line: &[u8],
    block_w: usize,
    src_x0: usize,
    copy_w: usize,
    mode: ExrChannelMode,
    dst: &mut [[u8; 16]],
    use_simd: bool,
) {
    match mode {
        ExrChannelMode::Rgb { r, g, b } => {
            let rs = r.slice(line, block_w, src_x0, copy_w);
            let gs = g.slice(line, block_w, src_x0, copy_w);
            let bs = b.slice(line, block_w, src_x0, copy_w);
            match (r.sample_type, g.sample_type, b.sample_type) {
                (ExrSampleType::Half, ExrSampleType::Half, ExrSampleType::Half)
                    if !cfg!(target_arch = "wasm32") =>
                {
                    write_rgb_half_row(rs, gs, bs, dst, use_simd);
                }
                (ExrSampleType::Float, ExrSampleType::Float, ExrSampleType::Float)
                    if !cfg!(target_arch = "wasm32") =>
                {
                    for (((px, &rv), &gv), &bv) in dst
                        .iter_mut()
                        .zip(rs.as_chunks::<4>().0)
                        .zip(gs.as_chunks::<4>().0)
                        .zip(bs.as_chunks::<4>().0)
                    {
                        *px = pack_rgba(
                            f32_le_to_ne(rv),
                            f32_le_to_ne(gv),
                            f32_le_to_ne(bv),
                            ONE_F32_NE,
                        );
                    }
                }
                _ => {
                    write_channel_lane::<0>(rs, r.sample_type, dst);
                    write_channel_lane::<4>(gs, g.sample_type, dst);
                    write_channel_lane::<8>(bs, b.sample_type, dst);
                    for px in dst {
                        px[12..16].copy_from_slice(&ONE_F32_NE);
                    }
                }
            }
        }
        ExrChannelMode::Rgba { r, g, b, a } => {
            let rs = r.slice(line, block_w, src_x0, copy_w);
            let gs = g.slice(line, block_w, src_x0, copy_w);
            let bs = b.slice(line, block_w, src_x0, copy_w);
            let as_ = a.slice(line, block_w, src_x0, copy_w);
            match (r.sample_type, g.sample_type, b.sample_type, a.sample_type) {
                (
                    ExrSampleType::Half,
                    ExrSampleType::Half,
                    ExrSampleType::Half,
                    ExrSampleType::Half,
                ) if !cfg!(target_arch = "wasm32") => {
                    #[cfg(feature = "simd")]
                    if use_simd {
                        libimg_simd::exr_unpack_rgba_f16_le_to_f32(rs, gs, bs, as_, dst);
                        return;
                    }
                    for ((((px, &rv), &gv), &bv), &av) in dst
                        .iter_mut()
                        .zip(rs.as_chunks::<2>().0)
                        .zip(gs.as_chunks::<2>().0)
                        .zip(bs.as_chunks::<2>().0)
                        .zip(as_.as_chunks::<2>().0)
                    {
                        *px = pack_rgba(
                            f16_le_to_f32_ne(rv),
                            f16_le_to_f32_ne(gv),
                            f16_le_to_f32_ne(bv),
                            f16_le_to_f32_ne(av),
                        );
                    }
                }
                (
                    ExrSampleType::Float,
                    ExrSampleType::Float,
                    ExrSampleType::Float,
                    ExrSampleType::Float,
                ) if !cfg!(target_arch = "wasm32") => {
                    for ((((px, &rv), &gv), &bv), &av) in dst
                        .iter_mut()
                        .zip(rs.as_chunks::<4>().0)
                        .zip(gs.as_chunks::<4>().0)
                        .zip(bs.as_chunks::<4>().0)
                        .zip(as_.as_chunks::<4>().0)
                    {
                        *px = pack_rgba(
                            f32_le_to_ne(rv),
                            f32_le_to_ne(gv),
                            f32_le_to_ne(bv),
                            f32_le_to_ne(av),
                        );
                    }
                }
                _ => {
                    write_channel_lane::<0>(rs, r.sample_type, dst);
                    write_channel_lane::<4>(gs, g.sample_type, dst);
                    write_channel_lane::<8>(bs, b.sample_type, dst);
                    write_channel_lane::<12>(as_, a.sample_type, dst);
                }
            }
        }
        ExrChannelMode::Gray(y) => {
            let ys = y.slice(line, block_w, src_x0, copy_w);
            match y.sample_type {
                ExrSampleType::Half => {
                    for (px, &s) in dst.iter_mut().zip(ys.as_chunks::<2>().0) {
                        let v = f16_le_to_f32_ne(s);
                        *px = pack_rgba(v, v, v, ONE_F32_NE);
                    }
                }
                ExrSampleType::Float => {
                    for (px, &s) in dst.iter_mut().zip(ys.as_chunks::<4>().0) {
                        let v = f32_le_to_ne(s);
                        *px = pack_rgba(v, v, v, ONE_F32_NE);
                    }
                }
                ExrSampleType::Uint => {
                    for (px, &s) in dst.iter_mut().zip(ys.as_chunks::<4>().0) {
                        let v = (u32::from_le_bytes(s) as f32).to_ne_bytes();
                        *px = pack_rgba(v, v, v, ONE_F32_NE);
                    }
                }
            }
        }
    }
}

fn write_attr(out: &mut Vec<u8>, name: &[u8], ty: &[u8], value: &[u8]) -> ImgResult<()> {
    let len = u32::try_from(value.len())
        .map_err(|_| ImgError::overflow("exr_attr_len", Some(value.len() as u64), None))?;
    try_extend(out, name)?;
    try_extend(out, &[0])?;
    try_extend(out, ty)?;
    try_extend(out, &[0])?;
    try_extend(out, &len.to_le_bytes())?;
    try_extend(out, value)
}

fn pack_scanline_block_le(
    src: &[u8],
    width: usize,
    rows: usize,
    bps: usize,
    channel_order: &[(u8, usize)],
    dst: &mut [u8],
) {
    let num_ch = channel_order.len();
    let src_row_bytes = width * num_ch * bps;
    let ch_row_bytes = width * bps;
    for y in 0..rows {
        let srow = &src[y * src_row_bytes..(y + 1) * src_row_bytes];
        let drow = &mut dst[y * src_row_bytes..(y + 1) * src_row_bytes];
        for (ci, &(_, src_lane)) in channel_order.iter().enumerate() {
            let dch = &mut drow[ci * ch_row_bytes..(ci + 1) * ch_row_bytes];
            if bps == 2 {
                let s_pairs = srow.as_chunks::<2>().0;
                for (x, slot) in dch.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                    let v = u16::from_ne_bytes(s_pairs[x * num_ch + src_lane]);
                    *slot = v.to_le_bytes();
                }
            } else {
                let s_quads = srow.as_chunks::<4>().0;
                for (x, slot) in dch.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    let v = u32::from_ne_bytes(s_quads[x * num_ch + src_lane]);
                    *slot = v.to_le_bytes();
                }
            }
        }
    }
}

/// Encode `F32` / `F16` (`Gray`, `Rgb`, `Rgba`) pixel data as an OpenEXR container
/// using default [`ExrEncodeOptions`] (`ZIP` lossless compression), preserving
/// full HDR range (`> 1.0`, `< 0.0`, `NaN`, `Inf`).
pub fn encode_exr(spec: &ImageSpec, data: &[u8]) -> ImgResult<Vec<u8>> {
    #[cfg(target_arch = "wasm32")]
    {
        encode_exr_inner::<false>(
            spec,
            data,
            ExrEncodeOptions::default(),
            ExrDwaOptions::default(),
            None,
        )
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        encode_exr_with_options(spec, data, ExrEncodeOptions::default())
    }
}

/// Encode `F32` / `F16` (`Gray`, `Rgb`, `Rgba`) pixel data as a single-part
/// scanline OpenEXR v2 container with the requested compression method.
///
/// Lossless modes (`Uncompressed`, `Rle`, `Zips`, `Zip`, `Piz`) preserve full
/// HDR range (`> 1.0`, `< 0.0`, `-0.0`, `NaN`, `±Inf`). Lossy `Dwaa` and `Dwab`
/// use [`ExrDwaOptions::default`] (`dwaCompressionLevel = 45.0`, `StaticHuffman`
/// AC) and preserve alpha losslessly via OpenEXR RLE + zlib.
pub fn encode_exr_with_options(
    spec: &ImageSpec,
    data: &[u8],
    options: ExrEncodeOptions,
) -> ImgResult<Vec<u8>> {
    encode_exr_inner::<true>(spec, data, options, ExrDwaOptions::default(), None)
}

/// Encode `F32` / `F16` (`Gray`, `Rgb`, `Rgba`) pixel data as a single-part
/// scanline OpenEXR v2 container under an explicit [`ResourceBudget`].
pub fn encode_exr_with_budget(
    spec: &ImageSpec,
    data: &[u8],
    options: ExrEncodeOptions,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>> {
    encode_exr_inner::<true>(spec, data, options, ExrDwaOptions::default(), Some(budget))
}

/// Encode `F32` / `F16` (`Gray`, `Rgb`, `Rgba`) pixel data as a lossy OpenEXR
/// `DWAA` (32-scanline) or `DWAB` (256-scanline) v2 container with explicit
/// [`ExrDwaOptions`] and [`ResourceBudget`].
pub fn encode_exr_dwa_with_budget(
    spec: &ImageSpec,
    data: &[u8],
    compression: ExrCompression,
    dwa: ExrDwaOptions,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>> {
    if !compression.is_dwa() {
        return Err(ImgError::malformed(
            format!("encode_exr_dwa_with_budget requires Dwaa or Dwab, got {compression:?}"),
            None,
        ));
    }
    dwa.validate()?;
    encode_exr_inner::<true>(
        spec,
        data,
        ExrEncodeOptions { compression },
        dwa,
        Some(budget),
    )
}

fn enc_extend(out: &mut Vec<u8>, bytes: &[u8], live: Option<&mut LiveBudget<'_>>) -> ImgResult<()> {
    match live {
        Some(lb) => {
            let need = out
                .len()
                .checked_add(bytes.len())
                .ok_or_else(|| ImgError::overflow("exr_encode_out_len", None, None))?;
            if need > out.capacity() {
                let grow = out.capacity().saturating_mul(2).max(need);
                let delta = (grow - out.capacity()) as u64;
                let target = if lb.can_reserve(delta) { grow } else { need };
                lb.ensure_cap(out, target)?;
            }
            out.extend_from_slice(bytes);
            Ok(())
        }
        None => try_extend(out, bytes),
    }
}

fn enc_alloc_zeroed(len: usize, live: Option<&mut LiveBudget<'_>>) -> ImgResult<Vec<u8>> {
    match live {
        Some(lb) => lb.alloc_zeroed(len),
        None => try_alloc_zeroed(len),
    }
}

fn encode_exr_inner<const FULL: bool>(
    spec: &ImageSpec,
    data: &[u8],
    options: ExrEncodeOptions,
    dwa: ExrDwaOptions,
    budget: Option<&ResourceBudget>,
) -> ImgResult<Vec<u8>> {
    if !FULL
        && !matches!(
            options.compression,
            ExrCompression::Zip | ExrCompression::Zips
        )
    {
        return Err(ImgError::unsupported(
            "default OpenEXR encode path only supports ZIP/ZIPS compression",
            None,
        ));
    }
    if let Some(b) = budget {
        b.validate()?;
        b.check_spec(spec)?;
    }
    if FULL && options.compression.is_dwa() {
        dwa.validate()?;
    }
    spec.format.validate()?;
    if spec.width == 0 || spec.height == 0 {
        return Err(ImgError::malformed(
            "OpenEXR dimensions must be strictly positive",
            None,
        ));
    }
    let x_max = i32::try_from(spec.width - 1).map_err(|_| {
        ImgError::unsupported("OpenEXR width exceeds signed 32-bit box2i range", None)
    })?;
    let y_max = i32::try_from(spec.height - 1).map_err(|_| {
        ImgError::unsupported("OpenEXR height exceeds signed 32-bit box2i range", None)
    })?;
    if spec.format.is_planar {
        return Err(ImgError::unsupported(
            "OpenEXR encoder requires interleaved pixel data",
            None,
        ));
    }
    let expected = spec.buffer_bytes()?;
    if data.len() != expected {
        return Err(ImgError::malformed_bounds(
            "OpenEXR input pixel buffer byte length mismatch",
            None,
            expected as u64,
            data.len() as u64,
        ));
    }

    let (pixel_type_code, bps): (i32, usize) = match spec.format.sample_type {
        SampleType::F16 => (1, 2),
        SampleType::F32 => (2, 4),
        st => {
            return Err(ImgError::unsupported(
                format!(
                    "OpenEXR encoder does not support {st:?} {:?}",
                    spec.format.layout
                ),
                None,
            ));
        }
    };

    // Channels sorted strictly alphabetically, paired with source interleaved lane.
    const ORDER_GRAY: [(u8, usize); 1] = [(b'Y', 0)];
    const ORDER_RGB: [(u8, usize); 3] = [(b'B', 2), (b'G', 1), (b'R', 0)];
    const ORDER_RGBA: [(u8, usize); 4] = [(b'A', 3), (b'B', 2), (b'G', 1), (b'R', 0)];
    let channel_order: &[(u8, usize)] = match spec.format.layout {
        ChannelLayout::Gray => &ORDER_GRAY,
        ChannelLayout::Rgb => &ORDER_RGB,
        ChannelLayout::Rgba => &ORDER_RGBA,
        layout => {
            return Err(ImgError::unsupported(
                format!(
                    "OpenEXR encoder does not support {:?} {layout:?}",
                    spec.format.sample_type
                ),
                None,
            ));
        }
    };

    let w = spec.width as usize;
    let h = spec.height as usize;
    let num_ch = channel_order.len();
    let row_bytes = w * num_ch * bps;
    let lpb = options.compression.lines_per_block() as usize;
    let max_block_rows = h.min(lpb);
    let max_block_bytes = row_bytes
        .checked_mul(max_block_rows)
        .ok_or_else(|| ImgError::overflow("exr_encode_block", Some(row_bytes as u64), None))?;
    if max_block_bytes > i32::MAX as usize {
        return Err(ImgError::unsupported(
            "OpenEXR scanline block exceeds signed 32-bit chunk size limit",
            None,
        ));
    }
    let num_chunks = h.div_ceil(lpb);
    let table_bytes = num_chunks
        .checked_mul(8)
        .ok_or_else(|| ImgError::overflow("exr_encode_table", Some(num_chunks as u64), Some(8)))?;

    let mut live = budget.map(|b| LiveBudget::new(b, false));

    // Build header with all 8 mandatory OpenEXR attributes (plus optional
    // `dwaCompressionLevel` for DWAA/DWAB) in alphabetical order.
    let mut out = Vec::new();
    let initial_cap = 512usize.saturating_add(table_bytes).saturating_add(
        if options.compression == ExrCompression::Uncompressed {
            expected.saturating_add(num_chunks.saturating_mul(8))
        } else {
            expected.min(64 * 1024)
        },
    );
    match live.as_mut() {
        Some(lb) => lb.ensure_cap(&mut out, initial_cap)?,
        None => try_ensure_cap(&mut out, initial_cap)?,
    }

    try_extend(&mut out, &EXR_MAGIC)?;
    try_extend(&mut out, &EXR_VERSION.to_le_bytes())?;

    let mut chlist = [0u8; 4 * 18 + 1];
    let mut ch_len = 0usize;
    for &(ch_name, _) in channel_order {
        chlist[ch_len] = ch_name;
        chlist[ch_len + 1] = 0;
        chlist[ch_len + 2..ch_len + 6].copy_from_slice(&pixel_type_code.to_le_bytes());
        // pLinear = 0, reserved = [0, 0, 0] (already zero).
        chlist[ch_len + 10..ch_len + 14].copy_from_slice(&1i32.to_le_bytes());
        chlist[ch_len + 14..ch_len + 18].copy_from_slice(&1i32.to_le_bytes());
        ch_len += 18;
    }
    chlist[ch_len] = 0;
    ch_len += 1;

    let mut box_bytes = [0u8; 16];
    box_bytes[8..12].copy_from_slice(&x_max.to_le_bytes());
    box_bytes[12..16].copy_from_slice(&y_max.to_le_bytes());

    write_attr(&mut out, b"channels", b"chlist", &chlist[..ch_len])?;
    write_attr(
        &mut out,
        b"compression",
        b"compression",
        &[options.compression.code()],
    )?;
    write_attr(&mut out, b"dataWindow", b"box2i", &box_bytes)?;
    write_attr(&mut out, b"displayWindow", b"box2i", &box_bytes)?;
    if options.compression.is_dwa() {
        write_attr(
            &mut out,
            b"dwaCompressionLevel",
            b"float",
            &dwa.compression_level.to_le_bytes(),
        )?;
    }
    write_attr(&mut out, b"lineOrder", b"lineOrder", &[0])?;
    write_attr(
        &mut out,
        b"pixelAspectRatio",
        b"float",
        &1.0_f32.to_le_bytes(),
    )?;
    write_attr(&mut out, b"screenWindowCenter", b"v2f", &[0u8; 8])?;
    write_attr(
        &mut out,
        b"screenWindowWidth",
        b"float",
        &1.0_f32.to_le_bytes(),
    )?;
    try_extend(&mut out, &[0])?; // end of header

    let table_start = out.len();
    let table_end = table_start.checked_add(table_bytes).ok_or_else(|| {
        ImgError::overflow("exr_encode_table_end", Some(table_start as u64), None)
    })?;
    match live.as_mut() {
        Some(lb) => lb.ensure_len(&mut out, table_end, 0)?,
        None => try_ensure_len(&mut out, table_end, 0)?,
    }

    let mut raw_buf = enc_alloc_zeroed(max_block_bytes, live.as_mut())?;
    let mut aux_buf = match options.compression {
        ExrCompression::Rle | ExrCompression::Zips | ExrCompression::Zip => {
            enc_alloc_zeroed(max_block_bytes, live.as_mut())?
        }
        ExrCompression::Uncompressed
        | ExrCompression::Piz
        | ExrCompression::Dwaa
        | ExrCompression::Dwab => Vec::new(),
    };
    let mut comp_buf = match options.compression {
        ExrCompression::Rle | ExrCompression::Piz | ExrCompression::Dwaa | ExrCompression::Dwab => {
            enc_alloc_zeroed(max_block_bytes, live.as_mut())?
        }
        ExrCompression::Uncompressed | ExrCompression::Zips | ExrCompression::Zip => Vec::new(),
    };
    let mut piz_scratch = PizEncodeScratch::default();
    let mut dwa_scratch = DwaEncodeScratch::default();
    let dwa_quant =
        (FULL && options.compression.is_dwa()).then(|| DwaQuantTables::new(dwa.compression_level));

    for chunk_idx in 0..num_chunks {
        let y0 = chunk_idx * lpb;
        let rows = (h - y0).min(lpb);
        let raw_len = rows * row_bytes;
        let src_slice = &data[y0 * row_bytes..(y0 + rows) * row_bytes];
        let raw = &mut raw_buf[..raw_len];
        if !(FULL && options.compression.is_dwa()) {
            pack_scanline_block_le(src_slice, w, rows, bps, channel_order, raw);
        }

        let chunk_off = out.len() as u64;
        let slot = table_start + chunk_idx * 8;
        out[slot..slot + 8].copy_from_slice(&chunk_off.to_le_bytes());

        let y_i32 = y0 as i32;
        enc_extend(&mut out, &y_i32.to_le_bytes(), live.as_mut())?;

        match options.compression {
            ExrCompression::Uncompressed if FULL => {
                enc_extend(&mut out, &(raw_len as i32).to_le_bytes(), live.as_mut())?;
                enc_extend(&mut out, raw, live.as_mut())?;
            }
            ExrCompression::Rle if FULL => {
                let payload =
                    match compress_rle(raw, &mut aux_buf[..raw_len], &mut comp_buf[..raw_len]) {
                        Some(clen) => &comp_buf[..clen],
                        None => raw,
                    };
                enc_extend(
                    &mut out,
                    &(payload.len() as i32).to_le_bytes(),
                    live.as_mut(),
                )?;
                enc_extend(&mut out, payload, live.as_mut())?;
            }
            ExrCompression::Zips | ExrCompression::Zip => {
                let zbound = zlib_worst_case_bytes(raw_len);
                if let Some(lb) = live.as_mut() {
                    lb.reserve(zbound)?;
                }
                let zipped = compress_zip(raw, &mut aux_buf[..raw_len]);
                let payload = if zipped.len() < raw_len {
                    zipped.as_slice()
                } else {
                    raw
                };
                enc_extend(
                    &mut out,
                    &(payload.len() as i32).to_le_bytes(),
                    live.as_mut(),
                )?;
                enc_extend(&mut out, payload, live.as_mut())?;
                drop(zipped);
                if let Some(lb) = live.as_mut() {
                    lb.release(zbound);
                }
            }
            ExrCompression::Piz if FULL => {
                let payload = match compress_piz(
                    raw,
                    num_ch,
                    bps / 2,
                    w,
                    rows,
                    &mut comp_buf[..raw_len],
                    &mut piz_scratch,
                )? {
                    Some(clen) => &comp_buf[..clen],
                    None => raw,
                };
                enc_extend(
                    &mut out,
                    &(payload.len() as i32).to_le_bytes(),
                    live.as_mut(),
                )?;
                enc_extend(&mut out, payload, live.as_mut())?;
            }
            ExrCompression::Dwaa | ExrCompression::Dwab if FULL => {
                let Some(ref quant) = dwa_quant else {
                    return Err(ImgError::malformed("missing DWA quantization table", None));
                };
                let blk = DwaEncodeBlock {
                    src: src_slice,
                    width: w,
                    height: rows,
                    bps,
                    num_ch,
                    ac_compression: dwa.ac_compression,
                };
                let payload = match compress_dwa(
                    blk,
                    quant,
                    &mut comp_buf[..raw_len],
                    &mut dwa_scratch,
                    live.as_mut(),
                )? {
                    Some(clen) => &comp_buf[..clen],
                    None => {
                        pack_scanline_block_le(src_slice, w, rows, bps, channel_order, raw);
                        &*raw
                    }
                };
                enc_extend(
                    &mut out,
                    &(payload.len() as i32).to_le_bytes(),
                    live.as_mut(),
                )?;
                enc_extend(&mut out, payload, live.as_mut())?;
            }
            _ => {
                return Err(ImgError::unsupported(
                    "default OpenEXR encode path only supports ZIP/ZIPS compression",
                    None,
                ));
            }
        }
    }

    Ok(out)
}
