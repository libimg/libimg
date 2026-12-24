use super::libimg_exec::decoded_image_to_dynamic;
use crate::memory::{tls_record_alloc, tls_record_free};
use crate::oracles::OracleImage;
use anyhow::{Context, Result, bail};
use std::hint::black_box;
use std::sync::Arc;
use std::time::{Duration, Instant};

const MULTI_REP_DIRTY_XOR_MASK: u8 = 0x5A;
// Fixed-point Q8 per-channel curve (alpha channel 3 is identity).
// Max product + bias is 255 * 256 + 0 = 65_280 <= u16::MAX, so `>> 8` always fits in `u8`.
const MR_CURVE_MUL: [u16; 4] = [243, 250, 238, 256];
const MR_CURVE_ADD: [u16; 4] = [512, 256, 768, 0];

#[inline]
pub(super) fn apply_mr_curve_u8(v: u8, ch: usize) -> u8 {
    let idx = ch & 3;
    ((u16::from(v) * MR_CURVE_MUL[idx] + MR_CURVE_ADD[idx]) >> 8) as u8
}

#[inline]
pub(super) fn duration_ns_u64(d: Duration) -> u64 {
    u64::try_from(d.as_nanos()).unwrap_or(u64::MAX)
}

pub(super) struct MultiRepTile {
    pub(super) coord: libimg::TileCoord,
    pub(super) rect: (u32, u32, u32, u32),
    pub(super) interleaved: libimg::TileData,
    pub(super) byte_len: u64,
    pub(super) pyr_byte_len: u64,
}

pub(super) struct MultiRepSource {
    pub(super) spec: libimg::ImageSpec,
    pub(super) channels: usize,
    pub(super) canonical_bytes: u64,
    pub(super) max_tile_bytes: u64,
    pub(super) max_pyr_tile_bytes: u64,
    pub(super) tiles: Vec<MultiRepTile>,
}

impl MultiRepSource {
    pub(super) fn from_decoded(decoded: libimg::DecodedImage) -> Result<Self> {
        let w = decoded.spec.width;
        let h = decoded.spec.height;
        if decoded.spec.format.is_planar {
            bail!("multi_rep requires an interleaved decoded image");
        }
        let (mut spec, raw) = match (decoded.spec.format.sample_type, decoded.spec.format.layout) {
            (libimg::SampleType::U8, libimg::ChannelLayout::Rgb | libimg::ChannelLayout::Rgba) => {
                (decoded.spec, decoded.data)
            }
            _ => {
                let dyn_img = decoded_image_to_dynamic(&decoded)?;
                let (layout, bytes) = if dyn_img.color().has_alpha() {
                    (libimg::ChannelLayout::Rgba, dyn_img.to_rgba8().into_raw())
                } else {
                    (libimg::ChannelLayout::Rgb, dyn_img.to_rgb8().into_raw())
                };
                let fmt = libimg::PixelFormat::new(
                    layout,
                    libimg::SampleType::U8,
                    libimg::BitDepth::B8,
                    false,
                )?;
                (libimg::ImageSpec::new(w, h, fmt)?, bytes)
            }
        };
        let grid = libimg::TileGridSpec::default();
        spec.tile_grid = Some(grid);
        let ch_u16 = spec.format.channel_count();
        let channels = usize::from(ch_u16);
        let canonical_bytes = spec.buffer_bytes_u64()?;
        let (cols, rows) = grid.grid_dims(w, h)?;
        let total_tiles = usize::try_from(grid.tile_count(w, h)?)
            .context("multi_rep tile count exceeds usize")?;
        let img_stride = (w as usize)
            .checked_mul(channels)
            .context("multi_rep row stride overflow")?;

        let mut tiles = Vec::with_capacity(total_tiles);
        let mut max_tile_bytes = 0u64;
        let mut max_pyr_tile_bytes = 0u64;
        for ty in 0..rows {
            for tx in 0..cols {
                let coord = libimg::TileCoord::new(tx, ty);
                let rect = coord.pixel_rect(&spec, &grid)?;
                let (x0, y0, tw, th) = rect;
                let row_bytes = (tw as usize) * channels;
                let mut buf = vec![0u8; row_bytes * (th as usize)];
                for row in 0..(th as usize) {
                    let src_off = ((y0 as usize) + row) * img_stride + (x0 as usize) * channels;
                    let dst_off = row * row_bytes;
                    buf[dst_off..dst_off + row_bytes]
                        .copy_from_slice(&raw[src_off..src_off + row_bytes]);
                }
                let interleaved = libimg::TileData::from_u8(buf);
                let byte_len = interleaved.byte_len_u64()?;
                let pyr_samples =
                    libimg::store::expected_sample_count(libimg::RepKind::Pyramid, tw, th, ch_u16)?;
                let pyr_byte_len = u64::try_from(pyr_samples).unwrap_or(u64::MAX);
                max_tile_bytes = max_tile_bytes.max(byte_len);
                max_pyr_tile_bytes = max_pyr_tile_bytes.max(pyr_byte_len);
                tiles.push(MultiRepTile {
                    coord,
                    rect,
                    interleaved,
                    byte_len,
                    pyr_byte_len,
                });
            }
        }
        Ok(Self {
            spec,
            channels,
            canonical_bytes,
            max_tile_bytes,
            max_pyr_tile_bytes,
            tiles,
        })
    }

    pub(super) fn make_pool(
        &self,
        lib_budget: &libimg::ResourceBudget,
        target_hard_bytes: u64,
    ) -> Result<Arc<libimg::StorePool>> {
        let mut b = lib_budget.clone();
        b.max_live_bytes = target_hard_bytes.min(lib_budget.max_live_bytes).max(1);
        b.max_total_bytes = b.max_total_bytes.max(b.max_live_bytes);
        Ok(libimg::StorePool::from_budget(b)?)
    }

    pub(super) fn seed_interleaved(
        &self,
        pool: Arc<libimg::StorePool>,
        dirty_mask: &[bool],
    ) -> Result<libimg::ImageStore> {
        let store = libimg::ImageStore::with_pool(self.spec.clone(), pool)?;
        for (idx, t) in self.tiles.iter().enumerate() {
            let data = if dirty_mask.get(idx).copied().unwrap_or(false) {
                let (_, _, tw, th) = t.rect;
                let local_rect = dirty_local_rect(tw, th);
                xor_tile_rect_u8(&t.interleaved, tw, th, self.channels, local_rect)?
            } else {
                t.interleaved.clone()
            };
            store.seed_source_tile(libimg::RepKind::Interleaved, t.coord, data)?;
        }
        Ok(store)
    }

    pub(super) fn seed_planar(&self, pool: Arc<libimg::StorePool>) -> Result<libimg::ImageStore> {
        let store = libimg::ImageStore::with_pool(self.spec.clone(), pool)?;
        let ch = self.channels;
        for t in &self.tiles {
            let (_, _, tw, th) = t.rect;
            let plane_len = (tw as usize) * (th as usize);
            let aos = t
                .interleaved
                .as_u8()
                .context("expected u8 interleaved tile")?;
            let mut soa = vec![0u8; aos.len()];
            for px in 0..plane_len {
                let base = px * ch;
                for c in 0..ch {
                    soa[c * plane_len + px] = aos[base + c];
                }
            }
            store.seed_source_tile(
                libimg::RepKind::Planar,
                t.coord,
                libimg::TileData::from_u8(soa),
            )?;
        }
        Ok(store)
    }
}

#[inline]
fn dirty_local_rect(tw: u32, th: u32) -> (u32, u32, u32, u32) {
    (0, 0, tw.div_ceil(2).max(1), th.div_ceil(2).max(1))
}

fn xor_tile_rect_u8(
    data: &libimg::TileData,
    tw: u32,
    th: u32,
    channels: usize,
    local_rect: (u32, u32, u32, u32),
) -> libimg::ImgResult<libimg::TileData> {
    let Some(bytes) = data.as_u8() else {
        return Err(libimg::ImgError::malformed(
            "expected u8 tile in multi_rep dirty mutation",
            None,
        ));
    };
    let mut out = bytes.to_vec();
    let (rx, ry, rw, rh) = local_rect;
    let x_end = rx.saturating_add(rw).min(tw) as usize;
    let y_end = ry.saturating_add(rh).min(th) as usize;
    let stride = (tw as usize) * channels;
    for y in (ry as usize)..y_end {
        let start = y * stride + (rx as usize) * channels;
        let end = y * stride + x_end * channels;
        for b in &mut out[start..end] {
            *b ^= MULTI_REP_DIRTY_XOR_MASK;
        }
    }
    Ok(libimg::TileData::from_u8(out))
}

pub(super) fn select_dirty_indices(total_tiles: usize, dirty_frac: f64) -> Vec<usize> {
    if total_tiles == 0 || !dirty_frac.is_finite() || dirty_frac <= 0.0 {
        return Vec::new();
    }
    let count = (((total_tiles as f64) * dirty_frac).floor() as usize).clamp(1, total_tiles);
    (0..count)
        .map(|i| (((i as u128) * (total_tiles as u128)) / (count as u128)) as usize)
        .collect()
}

pub(super) fn record_pool_accounting_after_drop(pool: &libimg::StorePool) {
    let leaked = pool.live_bytes();
    let charged = pool.peak_live_bytes().max(leaked);
    if charged > 0 {
        let mut excess = pool.total_bytes_allocated().saturating_sub(charged);
        while excess > 0 {
            let chunk = excess.min(charged);
            tls_record_alloc(chunk);
            tls_record_free(chunk);
            excess -= chunk;
        }
        tls_record_alloc(charged);
        tls_record_free(charged.saturating_sub(leaked));
    }
}

pub(super) fn apply_planar_curve_tile(
    tile: &libimg::TileData,
    dst: &mut [u8],
    plane_len: usize,
    channels: usize,
) -> Result<u64> {
    let src = tile.as_u8().context("expected u8 planar tile")?;
    let total = plane_len * channels;
    for ch in 0..channels {
        let mul = MR_CURVE_MUL[ch & 3];
        let add = MR_CURVE_ADD[ch & 3];
        let off = ch * plane_len;
        let sp = &src[off..off + plane_len];
        let dp = &mut dst[off..off + plane_len];
        for (d, &s) in dp.iter_mut().zip(sp.iter()) {
            *d = ((u16::from(s) * mul + add) >> 8) as u8;
        }
    }
    black_box(&dst[..total]);
    Ok((total as u64).saturating_mul(2))
}

pub(super) fn apply_interleaved_curve_tile(
    tile: &libimg::TileData,
    dst: &mut [u8],
    plane_len: usize,
    channels: usize,
) -> Result<u64> {
    let src = tile.as_u8().context("expected u8 interleaved tile")?;
    let total = plane_len * channels;
    for px in 0..plane_len {
        let base = px * channels;
        for ch in 0..channels {
            dst[base + ch] = apply_mr_curve_u8(src[base + ch], ch);
        }
    }
    black_box(&dst[..total]);
    Ok((total as u64).saturating_mul(2))
}

pub(super) fn consume_pyramid_mip1(
    tile: &libimg::TileData,
    dst: &mut [u8],
    tw: u32,
    th: u32,
    channels: usize,
) -> Result<u64> {
    let src = tile.as_u8().context("expected u8 pyramid tile")?;
    let mip1_len = (tw.div_ceil(2) as usize) * (th.div_ceil(2) as usize) * channels;
    dst[..mip1_len].copy_from_slice(&src[..mip1_len]);
    black_box(&dst[..mip1_len]);
    Ok((mip1_len as u64).saturating_mul(2))
}

pub(super) fn apply_interleaved_curve_and_mip1_tile(
    tile: &libimg::TileData,
    dst_curve: &mut [u8],
    dst_mip1: &mut [u8],
    tw: u32,
    th: u32,
    channels: usize,
) -> Result<u64> {
    let (pw, ph) = (tw as usize, th as usize);
    let curve_bytes = apply_interleaved_curve_tile(tile, dst_curve, pw * ph, channels)?;
    let src = tile.as_u8().context("expected u8 interleaved tile")?;
    let (lw, lh) = (tw.div_ceil(2) as usize, th.div_ceil(2) as usize);
    let mip_plane = lw * lh;
    for ch in 0..channels {
        let dp = &mut dst_mip1[ch * mip_plane..(ch + 1) * mip_plane];
        for y in 0..lh {
            let sy0 = (y * 2).min(ph - 1);
            let sy1 = (y * 2 + 1).min(ph - 1);
            for x in 0..lw {
                let sx0 = (x * 2).min(pw - 1);
                let sx1 = (x * 2 + 1).min(pw - 1);
                let sum = u32::from(src[(sy0 * pw + sx0) * channels + ch])
                    + u32::from(src[(sy0 * pw + sx1) * channels + ch])
                    + u32::from(src[(sy1 * pw + sx0) * channels + ch])
                    + u32::from(src[(sy1 * pw + sx1) * channels + ch]);
                dp[y * lw + x] = ((sum + 2) / 4) as u8;
            }
        }
    }
    let mip1_len = mip_plane * channels;
    black_box(&dst_mip1[..mip1_len]);
    Ok(curve_bytes
        .saturating_add(src.len() as u64)
        .saturating_add(mip1_len as u64))
}

pub(super) fn read_tile_timed_miss(
    store: &libimg::ImageStore,
    rep: libimg::RepKind,
    coord: libimg::TileCoord,
    conv_ns: &mut u64,
) -> Result<libimg::TileData> {
    let is_miss = store.view_epoch(rep, coord)? != store.auth_epoch(coord)?;
    if is_miss {
        let t0 = Instant::now();
        let tile = store.read_tile(rep, coord)?;
        *conv_ns = conv_ns.saturating_add(duration_ns_u64(t0.elapsed()));
        Ok(tile)
    } else {
        Ok(store.read_tile(rep, coord)?)
    }
}

pub(super) struct FgPassStats {
    pub(super) wall_ns: u64,
    pub(super) conv_ns: u64,
    pub(super) op_bytes: u64,
}

pub(super) fn run_planar_and_pyramid_fg_pass(
    store: &libimg::ImageStore,
    tiles: &[MultiRepTile],
    channels: usize,
    curve_scratch: &mut [u8],
    mip_scratch: &mut [u8],
) -> Result<FgPassStats> {
    let mut conv_ns = 0u64;
    let mut op_bytes = 0u64;
    let t0 = Instant::now();
    for t in tiles {
        let (_, _, tw, th) = t.rect;
        let planar = read_tile_timed_miss(store, libimg::RepKind::Planar, t.coord, &mut conv_ns)?;
        let pyr = read_tile_timed_miss(store, libimg::RepKind::Pyramid, t.coord, &mut conv_ns)?;
        op_bytes = op_bytes.saturating_add(apply_planar_curve_tile(
            &planar,
            curve_scratch,
            (tw as usize) * (th as usize),
            channels,
        )?);
        op_bytes =
            op_bytes.saturating_add(consume_pyramid_mip1(&pyr, mip_scratch, tw, th, channels)?);
    }
    Ok(FgPassStats {
        wall_ns: duration_ns_u64(t0.elapsed()),
        conv_ns,
        op_bytes,
    })
}

pub(super) fn materialize_oracle_from_planar(
    store: &libimg::ImageStore,
    src: &MultiRepSource,
    curve_scratch: &mut [u8],
) -> Result<OracleImage> {
    let w = src.spec.width;
    let h = src.spec.height;
    let ch = src.channels;
    let img_stride = (w as usize) * ch;
    let mut out = vec![0u8; src.spec.buffer_bytes()?];
    for t in &src.tiles {
        let (x0, y0, tw, th) = t.rect;
        let plane_len = (tw as usize) * (th as usize);
        let planar = store.read_tile(libimg::RepKind::Planar, t.coord)?;
        let _ = apply_planar_curve_tile(&planar, curve_scratch, plane_len, ch)?;
        for y in 0..(th as usize) {
            let row_off = ((y0 as usize) + y) * img_stride + (x0 as usize) * ch;
            let tile_row = y * (tw as usize);
            for x in 0..(tw as usize) {
                let dst_base = row_off + x * ch;
                let px = tile_row + x;
                for c in 0..ch {
                    out[dst_base + c] = curve_scratch[c * plane_len + px];
                }
            }
        }
    }
    OracleImage::from_u8(w, h, u32::try_from(ch).unwrap_or(3), out)
}

pub(super) fn mutate_dirty_tiles(
    store: &libimg::ImageStore,
    src: &MultiRepSource,
    dirty_indices: &[usize],
) -> Result<u64> {
    let mut mutated_bytes = 0u64;
    let ch = src.channels;
    for &idx in dirty_indices {
        let t = &src.tiles[idx];
        let (_, _, tw, th) = t.rect;
        let local_rect = dirty_local_rect(tw, th);
        store.mutate_tile_region(
            libimg::RepKind::Interleaved,
            t.coord,
            local_rect,
            |data, w, h| xor_tile_rect_u8(data, w, h, ch, local_rect),
        )?;
        mutated_bytes = mutated_bytes.saturating_add(t.byte_len);
    }
    Ok(mutated_bytes)
}
