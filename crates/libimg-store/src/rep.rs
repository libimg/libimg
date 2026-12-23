use std::sync::Arc;

use half::f16;
use libimg_core::{ChannelLayout, ImageSpec, ImgError, ImgResult, SampleType};
use serde::{Deserialize, Serialize};

use crate::tile::TileData;

/// Representation layouts co-cacheable under a single [`crate::ImageStore`] handle.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RepKind {
    Planar = 0,
    Interleaved = 1,
    Tiled = 2,
    Pyramid = 3,
    CfaMosaic = 4,
}

impl RepKind {
    pub const COUNT: usize = 5;

    pub const ALL: [Self; Self::COUNT] = [
        Self::Planar,
        Self::Interleaved,
        Self::Tiled,
        Self::Pyramid,
        Self::CfaMosaic,
    ];

    #[inline]
    pub const fn from_u8(val: u8) -> Option<Self> {
        match val {
            0 => Some(Self::Planar),
            1 => Some(Self::Interleaved),
            2 => Some(Self::Tiled),
            3 => Some(Self::Pyramid),
            4 => Some(Self::CfaMosaic),
            _ => None,
        }
    }

    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn bit(self) -> u8 {
        1u8 << (self as u8)
    }

    /// Whether this representation is compatible with `spec`.
    #[inline]
    pub fn is_compatible_with(self, spec: &ImageSpec) -> bool {
        match self {
            Self::CfaMosaic => {
                matches!(spec.format.layout, ChannelLayout::Cfa { .. })
                    || spec.format.channel_count() == 1
            }
            _ => true,
        }
    }

    /// Validate compatibility with `spec`, returning [`ImgError::UnsupportedFeature`] on mismatch.
    pub fn validate_for_spec(self, spec: &ImageSpec) -> ImgResult<()> {
        if !self.is_compatible_with(spec) {
            return Err(ImgError::unsupported(
                format!(
                    "representation {self:?} requires single-channel or CFA layout (got {} channels)",
                    spec.format.channel_count()
                ),
                None,
            ));
        }
        Ok(())
    }
}

/// Bitmask tracking which [`RepKind`] views are populated for a tile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct RepMask(u8);

impl RepMask {
    pub const EMPTY: Self = Self(0);

    #[inline]
    pub const fn from_bits(bits: u8) -> Self {
        Self(bits & ((1u8 << RepKind::COUNT) - 1))
    }

    #[inline]
    pub const fn bits(self) -> u8 {
        self.0
    }

    #[inline]
    pub const fn contains(self, rep: RepKind) -> bool {
        (self.0 & rep.bit()) != 0
    }

    #[inline]
    pub fn insert(&mut self, rep: RepKind) {
        self.0 |= rep.bit();
    }

    #[inline]
    pub fn remove(&mut self, rep: RepKind) {
        self.0 &= !rep.bit();
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

/// Compute the `(w, h)` dimensions of each downsampled mip level `z = 1..=Z` for a tile of `(tile_w, tile_h)`.
pub fn pyramid_level_dims(tile_w: u32, tile_h: u32) -> ImgResult<Vec<(u32, u32)>> {
    if tile_w == 0 || tile_h == 0 {
        return Err(ImgError::malformed(
            "tile dimensions must be strictly positive",
            None,
        ));
    }
    let mut levels = Vec::new();
    let mut w = tile_w.div_ceil(2);
    let mut h = tile_h.div_ceil(2);
    loop {
        levels.push((w, h));
        if w == 1 && h == 1 {
            break;
        }
        w = w.div_ceil(2);
        h = h.div_ceil(2);
    }
    Ok(levels)
}

/// Checked total sample count expected for `(rep, tile_w, tile_h, channels)`.
pub fn expected_sample_count(
    rep: RepKind,
    tile_w: u32,
    tile_h: u32,
    channels: u16,
) -> ImgResult<usize> {
    if tile_w == 0 || tile_h == 0 || channels == 0 {
        return Err(ImgError::malformed(
            "tile dimensions and channel count must be non-zero",
            None,
        ));
    }
    if rep == RepKind::CfaMosaic && channels != 1 {
        return Err(ImgError::unsupported(
            format!("CfaMosaic requires 1 channel, got {channels}"),
            None,
        ));
    }
    let ch = u64::from(channels);
    let total_u64 = match rep {
        RepKind::Planar | RepKind::Interleaved | RepKind::Tiled | RepKind::CfaMosaic => {
            u64::from(tile_w)
                .checked_mul(u64::from(tile_h))
                .and_then(|px| px.checked_mul(ch))
                .ok_or_else(|| {
                    ImgError::overflow(
                        "expected_sample_count",
                        Some(u64::from(tile_w)),
                        Some(u64::from(tile_h)),
                    )
                })?
        }
        RepKind::Pyramid => {
            let levels = pyramid_level_dims(tile_w, tile_h)?;
            let mut sum = 0u64;
            for (lw, lh) in levels {
                let level_samples = u64::from(lw)
                    .checked_mul(u64::from(lh))
                    .and_then(|px| px.checked_mul(ch))
                    .ok_or_else(|| {
                        ImgError::overflow(
                            "pyramid_sample_count",
                            Some(u64::from(lw)),
                            Some(u64::from(lh)),
                        )
                    })?;
                sum = sum.checked_add(level_samples).ok_or_else(|| {
                    ImgError::overflow("pyramid_sample_sum", Some(sum), Some(level_samples))
                })?;
            }
            sum
        }
    };
    usize::try_from(total_u64)
        .map_err(|_| ImgError::overflow("expected_sample_count_usize", Some(total_u64), None))
}

#[derive(Debug)]
pub(crate) enum ConvertOutcome {
    Converted(TileData),
    Aborted,
}

const CHUNK_ROWS: usize = 4;

/// Convert `src` from `src_rep` to `dst_rep` in sub-tile chunks, aborting immediately when `should_abort()` is true.
pub(crate) fn convert_tile_interruptible<F>(
    src_rep: RepKind,
    dst_rep: RepKind,
    src: &TileData,
    tile_w: u32,
    tile_h: u32,
    channels: u16,
    should_abort: &F,
) -> ImgResult<ConvertOutcome>
where
    F: Fn() -> bool,
{
    if src_rep == RepKind::Pyramid && dst_rep != RepKind::Pyramid {
        return Err(ImgError::unsupported(
            "cannot up-convert from derived Pyramid representation",
            None,
        ));
    }
    let expected_src = expected_sample_count(src_rep, tile_w, tile_h, channels)?;
    src.validate(src.sample_type(), expected_src)?;
    let _ = expected_sample_count(dst_rep, tile_w, tile_h, channels)?;

    if src_rep == dst_rep {
        return Ok(ConvertOutcome::Converted(src.clone()));
    }

    if dst_rep == RepKind::Pyramid {
        return convert_to_pyramid(src_rep, src, tile_w, tile_h, channels, should_abort);
    }

    let is_src_soa = !matches!(src_rep, RepKind::Interleaved);
    let is_dst_soa = !matches!(dst_rep, RepKind::Interleaved);

    match (is_src_soa, is_dst_soa) {
        (true, true) | (false, false) => copy_chunked(src, should_abort),
        (true, false) => soa_to_aos(
            src,
            tile_w as usize,
            tile_h as usize,
            channels as usize,
            should_abort,
        ),
        (false, true) => aos_to_soa(
            src,
            tile_w as usize,
            tile_h as usize,
            channels as usize,
            should_abort,
        ),
    }
}

fn copy_chunked<F>(src: &TileData, should_abort: &F) -> ImgResult<ConvertOutcome>
where
    F: Fn() -> bool,
{
    const ELEM_CHUNK: usize = 1024;
    match src {
        TileData::U8(s) => {
            let mut out = vec![0u8; s.len()];
            for (dst_chunk, src_chunk) in out.chunks_mut(ELEM_CHUNK).zip(s.chunks(ELEM_CHUNK)) {
                if should_abort() {
                    return Ok(ConvertOutcome::Aborted);
                }
                dst_chunk.copy_from_slice(src_chunk);
            }
            Ok(ConvertOutcome::Converted(TileData::U8(Arc::from(out))))
        }
        TileData::U16(s) => {
            let mut out = vec![0u16; s.len()];
            for (dst_chunk, src_chunk) in out.chunks_mut(ELEM_CHUNK).zip(s.chunks(ELEM_CHUNK)) {
                if should_abort() {
                    return Ok(ConvertOutcome::Aborted);
                }
                dst_chunk.copy_from_slice(src_chunk);
            }
            Ok(ConvertOutcome::Converted(TileData::U16(Arc::from(out))))
        }
        TileData::F16(s) => {
            let mut out = vec![0u16; s.len()];
            for (dst_chunk, src_chunk) in out.chunks_mut(ELEM_CHUNK).zip(s.chunks(ELEM_CHUNK)) {
                if should_abort() {
                    return Ok(ConvertOutcome::Aborted);
                }
                dst_chunk.copy_from_slice(src_chunk);
            }
            Ok(ConvertOutcome::Converted(TileData::F16(Arc::from(out))))
        }
        TileData::F32(s) => {
            let mut out = vec![0.0f32; s.len()];
            for (dst_chunk, src_chunk) in out.chunks_mut(ELEM_CHUNK).zip(s.chunks(ELEM_CHUNK)) {
                if should_abort() {
                    return Ok(ConvertOutcome::Aborted);
                }
                dst_chunk.copy_from_slice(src_chunk);
            }
            Ok(ConvertOutcome::Converted(TileData::F32(Arc::from(out))))
        }
    }
}

fn soa_to_aos<F>(
    src: &TileData,
    w: usize,
    h: usize,
    c: usize,
    should_abort: &F,
) -> ImgResult<ConvertOutcome>
where
    F: Fn() -> bool,
{
    let plane_len = w * h;
    let total = plane_len * c;

    fn inner<T: Copy + Default, F: Fn() -> bool>(
        src: &[T],
        w: usize,
        h: usize,
        c: usize,
        plane_len: usize,
        total: usize,
        should_abort: &F,
    ) -> Option<Vec<T>> {
        let mut out = vec![T::default(); total];
        for y in 0..h {
            if y % CHUNK_ROWS == 0 && should_abort() {
                return None;
            }
            let row_base = y * w;
            for x in 0..w {
                let px_idx = row_base + x;
                let dst_base = px_idx * c;
                for ch in 0..c {
                    out[dst_base + ch] = src[ch * plane_len + px_idx];
                }
            }
        }
        Some(out)
    }

    match src {
        TileData::U8(s) => Ok(match inner(s, w, h, c, plane_len, total, should_abort) {
            Some(v) => ConvertOutcome::Converted(TileData::U8(Arc::from(v))),
            None => ConvertOutcome::Aborted,
        }),
        TileData::U16(s) => Ok(match inner(s, w, h, c, plane_len, total, should_abort) {
            Some(v) => ConvertOutcome::Converted(TileData::U16(Arc::from(v))),
            None => ConvertOutcome::Aborted,
        }),
        TileData::F16(s) => Ok(match inner(s, w, h, c, plane_len, total, should_abort) {
            Some(v) => ConvertOutcome::Converted(TileData::F16(Arc::from(v))),
            None => ConvertOutcome::Aborted,
        }),
        TileData::F32(s) => Ok(match inner(s, w, h, c, plane_len, total, should_abort) {
            Some(v) => ConvertOutcome::Converted(TileData::F32(Arc::from(v))),
            None => ConvertOutcome::Aborted,
        }),
    }
}

fn aos_to_soa<F>(
    src: &TileData,
    w: usize,
    h: usize,
    c: usize,
    should_abort: &F,
) -> ImgResult<ConvertOutcome>
where
    F: Fn() -> bool,
{
    let plane_len = w * h;
    let total = plane_len * c;

    fn inner<T: Copy + Default, F: Fn() -> bool>(
        src: &[T],
        w: usize,
        h: usize,
        c: usize,
        plane_len: usize,
        total: usize,
        should_abort: &F,
    ) -> Option<Vec<T>> {
        let mut out = vec![T::default(); total];
        for y in 0..h {
            if y % CHUNK_ROWS == 0 && should_abort() {
                return None;
            }
            let row_base = y * w;
            for x in 0..w {
                let px_idx = row_base + x;
                let src_base = px_idx * c;
                for ch in 0..c {
                    out[ch * plane_len + px_idx] = src[src_base + ch];
                }
            }
        }
        Some(out)
    }

    match src {
        TileData::U8(s) => Ok(match inner(s, w, h, c, plane_len, total, should_abort) {
            Some(v) => ConvertOutcome::Converted(TileData::U8(Arc::from(v))),
            None => ConvertOutcome::Aborted,
        }),
        TileData::U16(s) => Ok(match inner(s, w, h, c, plane_len, total, should_abort) {
            Some(v) => ConvertOutcome::Converted(TileData::U16(Arc::from(v))),
            None => ConvertOutcome::Aborted,
        }),
        TileData::F16(s) => Ok(match inner(s, w, h, c, plane_len, total, should_abort) {
            Some(v) => ConvertOutcome::Converted(TileData::F16(Arc::from(v))),
            None => ConvertOutcome::Aborted,
        }),
        TileData::F32(s) => Ok(match inner(s, w, h, c, plane_len, total, should_abort) {
            Some(v) => ConvertOutcome::Converted(TileData::F32(Arc::from(v))),
            None => ConvertOutcome::Aborted,
        }),
    }
}

/// Convert any full-resolution representation into a SoA multi-level 2x2 box-filtered mip chain (`z = 1..=Z`).
fn convert_to_pyramid<F>(
    src_rep: RepKind,
    src: &TileData,
    tile_w: u32,
    tile_h: u32,
    channels: u16,
    should_abort: &F,
) -> ImgResult<ConvertOutcome>
where
    F: Fn() -> bool,
{
    let soa_base = if src_rep == RepKind::Interleaved {
        match aos_to_soa(
            src,
            tile_w as usize,
            tile_h as usize,
            channels as usize,
            should_abort,
        )? {
            ConvertOutcome::Converted(data) => data,
            ConvertOutcome::Aborted => return Ok(ConvertOutcome::Aborted),
        }
    } else {
        src.clone()
    };

    let levels = pyramid_level_dims(tile_w, tile_h)?;
    let total_samples = expected_sample_count(RepKind::Pyramid, tile_w, tile_h, channels)?;
    let ch_count = channels as usize;
    let sample_type = soa_base.sample_type();

    match sample_type {
        SampleType::U8 => {
            let mut prev = soa_base.as_u8().unwrap_or(&[]).to_vec();
            let (mut pw, mut ph) = (tile_w as usize, tile_h as usize);
            let mut out = Vec::with_capacity(total_samples);
            for (lw_u32, lh_u32) in levels {
                let (lw, lh) = (lw_u32 as usize, lh_u32 as usize);
                let mut next = vec![0u8; lw * lh * ch_count];
                for ch in 0..ch_count {
                    let prev_plane = &prev[ch * pw * ph..(ch + 1) * pw * ph];
                    let next_plane = &mut next[ch * lw * lh..(ch + 1) * lw * lh];
                    for y in 0..lh {
                        if y % CHUNK_ROWS == 0 && should_abort() {
                            return Ok(ConvertOutcome::Aborted);
                        }
                        let sy0 = (y * 2).min(ph - 1);
                        let sy1 = (y * 2 + 1).min(ph - 1);
                        for x in 0..lw {
                            let sx0 = (x * 2).min(pw - 1);
                            let sx1 = (x * 2 + 1).min(pw - 1);
                            let sum = u32::from(prev_plane[sy0 * pw + sx0])
                                + u32::from(prev_plane[sy0 * pw + sx1])
                                + u32::from(prev_plane[sy1 * pw + sx0])
                                + u32::from(prev_plane[sy1 * pw + sx1]);
                            next_plane[y * lw + x] = ((sum + 2) / 4) as u8;
                        }
                    }
                }
                out.extend_from_slice(&next);
                prev = next;
                pw = lw;
                ph = lh;
            }
            Ok(ConvertOutcome::Converted(TileData::U8(Arc::from(out))))
        }
        SampleType::U16 => {
            let mut prev = soa_base.as_u16().unwrap_or(&[]).to_vec();
            let (mut pw, mut ph) = (tile_w as usize, tile_h as usize);
            let mut out = Vec::with_capacity(total_samples);
            for (lw_u32, lh_u32) in levels {
                let (lw, lh) = (lw_u32 as usize, lh_u32 as usize);
                let mut next = vec![0u16; lw * lh * ch_count];
                for ch in 0..ch_count {
                    let prev_plane = &prev[ch * pw * ph..(ch + 1) * pw * ph];
                    let next_plane = &mut next[ch * lw * lh..(ch + 1) * lw * lh];
                    for y in 0..lh {
                        if y % CHUNK_ROWS == 0 && should_abort() {
                            return Ok(ConvertOutcome::Aborted);
                        }
                        let sy0 = (y * 2).min(ph - 1);
                        let sy1 = (y * 2 + 1).min(ph - 1);
                        for x in 0..lw {
                            let sx0 = (x * 2).min(pw - 1);
                            let sx1 = (x * 2 + 1).min(pw - 1);
                            let sum = u32::from(prev_plane[sy0 * pw + sx0])
                                + u32::from(prev_plane[sy0 * pw + sx1])
                                + u32::from(prev_plane[sy1 * pw + sx0])
                                + u32::from(prev_plane[sy1 * pw + sx1]);
                            next_plane[y * lw + x] = ((sum + 2) / 4) as u16;
                        }
                    }
                }
                out.extend_from_slice(&next);
                prev = next;
                pw = lw;
                ph = lh;
            }
            Ok(ConvertOutcome::Converted(TileData::U16(Arc::from(out))))
        }
        SampleType::F16 => {
            let mut prev = soa_base.as_f16_bits().unwrap_or(&[]).to_vec();
            let (mut pw, mut ph) = (tile_w as usize, tile_h as usize);
            let mut out = Vec::with_capacity(total_samples);
            for (lw_u32, lh_u32) in levels {
                let (lw, lh) = (lw_u32 as usize, lh_u32 as usize);
                let mut next = vec![0u16; lw * lh * ch_count];
                for ch in 0..ch_count {
                    let prev_plane = &prev[ch * pw * ph..(ch + 1) * pw * ph];
                    let next_plane = &mut next[ch * lw * lh..(ch + 1) * lw * lh];
                    for y in 0..lh {
                        if y % CHUNK_ROWS == 0 && should_abort() {
                            return Ok(ConvertOutcome::Aborted);
                        }
                        let sy0 = (y * 2).min(ph - 1);
                        let sy1 = (y * 2 + 1).min(ph - 1);
                        for x in 0..lw {
                            let sx0 = (x * 2).min(pw - 1);
                            let sx1 = (x * 2 + 1).min(pw - 1);
                            let sum = f16::from_bits(prev_plane[sy0 * pw + sx0]).to_f32()
                                + f16::from_bits(prev_plane[sy0 * pw + sx1]).to_f32()
                                + f16::from_bits(prev_plane[sy1 * pw + sx0]).to_f32()
                                + f16::from_bits(prev_plane[sy1 * pw + sx1]).to_f32();
                            next_plane[y * lw + x] = f16::from_f32(sum * 0.25).to_bits();
                        }
                    }
                }
                out.extend_from_slice(&next);
                prev = next;
                pw = lw;
                ph = lh;
            }
            Ok(ConvertOutcome::Converted(TileData::F16(Arc::from(out))))
        }
        SampleType::F32 => {
            let mut prev = soa_base.as_f32().unwrap_or(&[]).to_vec();
            let (mut pw, mut ph) = (tile_w as usize, tile_h as usize);
            let mut out = Vec::with_capacity(total_samples);
            for (lw_u32, lh_u32) in levels {
                let (lw, lh) = (lw_u32 as usize, lh_u32 as usize);
                let mut next = vec![0.0f32; lw * lh * ch_count];
                for ch in 0..ch_count {
                    let prev_plane = &prev[ch * pw * ph..(ch + 1) * pw * ph];
                    let next_plane = &mut next[ch * lw * lh..(ch + 1) * lw * lh];
                    for y in 0..lh {
                        if y % CHUNK_ROWS == 0 && should_abort() {
                            return Ok(ConvertOutcome::Aborted);
                        }
                        let sy0 = (y * 2).min(ph - 1);
                        let sy1 = (y * 2 + 1).min(ph - 1);
                        for x in 0..lw {
                            let sx0 = (x * 2).min(pw - 1);
                            let sx1 = (x * 2 + 1).min(pw - 1);
                            let sum = f64::from(prev_plane[sy0 * pw + sx0])
                                + f64::from(prev_plane[sy0 * pw + sx1])
                                + f64::from(prev_plane[sy1 * pw + sx0])
                                + f64::from(prev_plane[sy1 * pw + sx1]);
                            next_plane[y * lw + x] = (sum * 0.25) as f32;
                        }
                    }
                }
                out.extend_from_slice(&next);
                prev = next;
                pw = lw;
                ph = lh;
            }
            Ok(ConvertOutcome::Converted(TileData::F32(Arc::from(out))))
        }
    }
}
