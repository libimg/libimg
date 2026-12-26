//! ISO/IEC 23001-17 uncompressed ISOBMFF (`unci` + `uncC` + `cmpd`) decoder.

use super::*;

const UNCI_COMP_MONO: u16 = 0;
const UNCI_COMP_RED: u16 = 4;
const UNCI_COMP_GREEN: u16 = 5;
const UNCI_COMP_BLUE: u16 = 6;
const UNCI_COMP_ALPHA: u16 = 7;

#[derive(Clone, Copy, PartialEq, Eq)]
enum UnciInterleave {
    Component,
    Pixel,
    Row,
    TileComponent,
}

#[derive(Clone, Copy)]
struct UnciConfig {
    layout: ChannelLayout,
    alpha_only: bool,
    channels: usize,
    dst_channel: [usize; 4],
    bit_depth: u8,
    little_endian: bool,
    interleave: UnciInterleave,
    pixel_size: u64,
    row_align_size: u64,
    tile_align_size: u64,
    tile_cols: u32,
    tile_rows: u32,
}

#[derive(Clone, Copy)]
struct UnciStrides {
    tile_w: usize,
    tile_h: usize,
    px_stride: usize,
    row_stride: usize,
    plane_stride: usize,
    tile_stride: usize,
    required_bytes: u64,
}

struct DecodedUnci {
    width: u32,
    height: u32,
    layout: ChannelLayout,
    bit_depth: u8,
    samples: RasterSamples,
    tile_grid: Option<(u32, u32)>,
    tile_shape: Option<(u32, u32)>,
}

pub(super) fn check_table_remaining(
    count: u32,
    stride: u64,
    extra: u64,
    remaining: usize,
    label: &'static str,
    offset: Option<u64>,
) -> ImgResult<()> {
    let needed = u64::from(count)
        .checked_mul(stride)
        .and_then(|v| v.checked_add(extra))
        .ok_or_else(|| ImgError::overflow(label, Some(u64::from(count)), Some(stride)))?;
    if needed > remaining as u64 {
        return Err(ImgError::malformed_bounds(
            label,
            offset,
            needed,
            remaining as u64,
        ));
    }
    Ok(())
}

fn align_up_u64(val: u64, align: u64, label: &'static str) -> ImgResult<u64> {
    if align <= 1 {
        return Ok(val);
    }
    let rem = val % align;
    if rem == 0 {
        Ok(val)
    } else {
        val.checked_add(align - rem)
            .ok_or_else(|| ImgError::overflow(label, Some(val), Some(align)))
    }
}

fn parse_cmpd(raw: &[u8], budget: &ResourceBudget) -> ImgResult<Vec<u16>> {
    let mut cur = SafeCursor::new(raw);
    let count = cur.read_u32_be()?;
    budget.check_ifd_entries(count)?;
    check_table_remaining(
        count,
        2,
        0,
        cur.remaining(),
        "truncated ISOBMFF cmpd box",
        None,
    )?;
    budget.check_alloc_bytes(u64::from(count) * size_of::<u16>() as u64)?;
    let mut types = Vec::with_capacity(count as usize);
    for _ in 0..count {
        let comp_type = cur.read_u16_be()?;
        if comp_type >= 0x8000 {
            let rest = cur.remaining_slice();
            let nul = rest.iter().position(|&b| b == 0).ok_or_else(|| {
                ImgError::malformed("unterminated component_type_uri in cmpd box", None)
            })?;
            std::str::from_utf8(&rest[..nul]).map_err(|_| {
                ImgError::malformed("invalid UTF-8 component_type_uri in cmpd box", None)
            })?;
            cur.skip(nul + 1)?;
        }
        types.push(comp_type);
    }
    Ok(types)
}

fn map_unci_components(
    comp_types: &[u16],
    allow_alpha_only: bool,
) -> ImgResult<(ChannelLayout, bool, [usize; 4])> {
    let mut mask = 0u8;
    for &ct in comp_types {
        let bit = match ct {
            UNCI_COMP_MONO => 1 << 0,
            UNCI_COMP_RED => 1 << 1,
            UNCI_COMP_GREEN => 1 << 2,
            UNCI_COMP_BLUE => 1 << 3,
            UNCI_COMP_ALPHA => 1 << 4,
            other => {
                return Err(ImgError::unsupported(
                    format!("unsupported unci component type {other}"),
                    None,
                ));
            }
        };
        if (mask & bit) != 0 {
            return Err(ImgError::malformed(
                format!("duplicate unci component type {ct}"),
                None,
            ));
        }
        mask |= bit;
    }
    let (layout, alpha_only) = match mask {
        0b00001 => (ChannelLayout::Gray, false),
        0b10000 if allow_alpha_only => (ChannelLayout::Gray, true),
        0b10001 => (ChannelLayout::GrayAlpha, false),
        0b01110 => (ChannelLayout::Rgb, false),
        0b11110 => (ChannelLayout::Rgba, false),
        _ => {
            return Err(ImgError::unsupported(
                format!("unsupported unci component combination {comp_types:?}"),
                None,
            ));
        }
    };
    let mut dst_channel = [0usize; 4];
    for (idx, &ct) in comp_types.iter().enumerate() {
        dst_channel[idx] = match (layout, ct) {
            (ChannelLayout::Gray, UNCI_COMP_MONO | UNCI_COMP_ALPHA) => 0,
            (ChannelLayout::GrayAlpha, UNCI_COMP_MONO) => 0,
            (ChannelLayout::GrayAlpha, UNCI_COMP_ALPHA) => 1,
            (ChannelLayout::Rgb | ChannelLayout::Rgba, UNCI_COMP_RED) => 0,
            (ChannelLayout::Rgb | ChannelLayout::Rgba, UNCI_COMP_GREEN) => 1,
            (ChannelLayout::Rgb | ChannelLayout::Rgba, UNCI_COMP_BLUE) => 2,
            (ChannelLayout::Rgba, UNCI_COMP_ALPHA) => 3,
            _ => {
                return Err(ImgError::unsupported(
                    format!("unsupported unci component type {ct}"),
                    None,
                ));
            }
        };
    }
    Ok((layout, alpha_only, dst_channel))
}

fn parse_uncc(
    raw: &[u8],
    cmpd_raw: Option<&[u8]>,
    allow_alpha_only: bool,
    budget: &ResourceBudget,
) -> ImgResult<UnciConfig> {
    let mut cur = SafeCursor::new(raw);
    let version = cur.read_u8()?;
    let _flags = cur.read_array::<3>()?;
    let profile = cur.read_array::<4>()?;
    match version {
        1 => {
            let (layout, channels, dst_channel) = match &profile {
                b"rgb3" => (ChannelLayout::Rgb, 3, [0, 1, 2, 0]),
                b"rgba" => (ChannelLayout::Rgba, 4, [0, 1, 2, 3]),
                b"abgr" => (ChannelLayout::Rgba, 4, [3, 2, 1, 0]),
                _ => {
                    return Err(ImgError::unsupported(
                        format!(
                            "unsupported uncC v1 profile `{}`",
                            String::from_utf8_lossy(&profile)
                        ),
                        None,
                    ));
                }
            };
            Ok(UnciConfig {
                layout,
                alpha_only: false,
                channels,
                dst_channel,
                bit_depth: 8,
                little_endian: false,
                interleave: UnciInterleave::Pixel,
                pixel_size: 0,
                row_align_size: 0,
                tile_align_size: 0,
                tile_cols: 1,
                tile_rows: 1,
            })
        }
        0 => {
            let count = cur.read_u32_be()?;
            budget.check_ifd_entries(count)?;
            check_table_remaining(
                count,
                5,
                24,
                cur.remaining(),
                "truncated ISOBMFF uncC box",
                None,
            )?;
            if count == 0 {
                return Err(ImgError::malformed("uncC v0 box has zero components", None));
            }
            if count > 4 {
                return Err(ImgError::unsupported(
                    format!("unsupported unci component count {count} (max 4)"),
                    None,
                ));
            }
            let cmpd_bytes = cmpd_raw.ok_or_else(|| {
                ImgError::malformed("unci item with uncC v0 missing cmpd property", None)
            })?;
            let cmpd = parse_cmpd(cmpd_bytes, budget)?;
            let mut comp_types = [0u16; 4];
            let mut bit_depth: Option<u8> = None;
            let channels = count as usize;
            for slot in &mut comp_types[..channels] {
                let comp_idx = cur.read_u16_be()?;
                let bd_minus_one = cur.read_u8()?;
                let comp_format = cur.read_u8()?;
                let comp_align = cur.read_u8()?;
                let &ct = cmpd.get(usize::from(comp_idx)).ok_or_else(|| {
                    ImgError::malformed_bounds(
                        "uncC component_index out of range for cmpd",
                        None,
                        cmpd.len() as u64,
                        u64::from(comp_idx),
                    )
                })?;
                if comp_format != 0 {
                    return Err(ImgError::unsupported(
                        format!("unsupported unci component_format {comp_format}"),
                        None,
                    ));
                }
                let bd = u16::from(bd_minus_one) + 1;
                if !matches!(bd, 8 | 16) {
                    return Err(ImgError::unsupported(
                        format!("unsupported unci component bit depth {bd}"),
                        None,
                    ));
                }
                let bd_u8 = bd as u8;
                if let Some(prev) = bit_depth
                    && prev != bd_u8
                {
                    return Err(ImgError::unsupported(
                        format!("unsupported mixed unci component bit depths ({prev} and {bd_u8})"),
                        None,
                    ));
                }
                bit_depth = Some(bd_u8);
                let sample_bytes = bd_u8 / 8;
                if comp_align != 0 {
                    if comp_align < sample_bytes {
                        return Err(ImgError::malformed_bounds(
                            "uncC component_align_size smaller than component width",
                            None,
                            u64::from(sample_bytes),
                            u64::from(comp_align),
                        ));
                    }
                    if comp_align != sample_bytes {
                        return Err(ImgError::unsupported(
                            format!(
                                "unsupported unci component_align_size {comp_align} for {bd_u8}-bit sample"
                            ),
                            None,
                        ));
                    }
                }
                *slot = ct;
            }
            let sampling_type = cur.read_u8()?;
            let interleave_raw = cur.read_u8()?;
            let block_size = cur.read_u8()?;
            let bit_flags = cur.read_u8()?;
            let pixel_size = u64::from(cur.read_u32_be()?);
            let row_align_size = u64::from(cur.read_u32_be()?);
            let tile_align_size = u64::from(cur.read_u32_be()?);
            let cols_u64 = u64::from(cur.read_u32_be()?) + 1;
            let rows_u64 = u64::from(cur.read_u32_be()?) + 1;
            let tiles = cols_u64.checked_mul(rows_u64).ok_or_else(|| {
                ImgError::overflow("uncc_tile_count", Some(cols_u64), Some(rows_u64))
            })?;
            budget.check_tile_count(tiles)?;
            let tile_cols = u32::try_from(cols_u64)
                .map_err(|_| ImgError::overflow("uncc_tile_cols", Some(cols_u64), None))?;
            let tile_rows = u32::try_from(rows_u64)
                .map_err(|_| ImgError::overflow("uncc_tile_rows", Some(rows_u64), None))?;
            if sampling_type != 0 {
                return Err(ImgError::unsupported(
                    format!("unsupported unci sampling_type {sampling_type}"),
                    None,
                ));
            }
            if block_size != 0 {
                return Err(ImgError::unsupported(
                    format!("unsupported unci block_size {block_size}"),
                    None,
                ));
            }
            let interleave = match interleave_raw {
                0 => UnciInterleave::Component,
                1 => UnciInterleave::Pixel,
                3 => UnciInterleave::Row,
                4 => UnciInterleave::TileComponent,
                other => {
                    return Err(ImgError::unsupported(
                        format!("unsupported unci interleave_type {other}"),
                        None,
                    ));
                }
            };
            let (layout, alpha_only, dst_channel) =
                map_unci_components(&comp_types[..channels], allow_alpha_only)?;
            Ok(UnciConfig {
                layout,
                alpha_only,
                channels,
                dst_channel,
                bit_depth: bit_depth.unwrap_or(8),
                little_endian: (bit_flags & 0x80) != 0,
                interleave,
                pixel_size,
                row_align_size,
                tile_align_size,
                tile_cols,
                tile_rows,
            })
        }
        other => Err(ImgError::unsupported(
            format!("unsupported uncC box version {other}"),
            None,
        )),
    }
}

fn compute_unci_strides(width: u32, height: u32, cfg: &UnciConfig) -> ImgResult<UnciStrides> {
    if !width.is_multiple_of(cfg.tile_cols) || !height.is_multiple_of(cfg.tile_rows) {
        return Err(ImgError::malformed(
            format!(
                "unci dimensions {width}x{height} are not divisible by tile grid {}x{}",
                cfg.tile_cols, cfg.tile_rows
            ),
            None,
        ));
    }
    let tw = u64::from(width / cfg.tile_cols);
    let th = u64::from(height / cfg.tile_rows);
    let num_tiles = u64::from(cfg.tile_cols)
        .checked_mul(u64::from(cfg.tile_rows))
        .ok_or_else(|| ImgError::overflow("unci_num_tiles", None, None))?;
    let sb = u64::from(cfg.bit_depth / 8);
    let nc = cfg.channels as u64;
    let mul = |a: u64, b: u64, label: &'static str| {
        a.checked_mul(b)
            .ok_or_else(|| ImgError::overflow(label, Some(a), Some(b)))
    };
    let (px_stride, row_stride, plane_stride, tile_stride, required_bytes) = match cfg.interleave {
        UnciInterleave::Pixel => {
            let min_px = nc * sb;
            let px_s = if cfg.pixel_size == 0 {
                min_px
            } else if cfg.pixel_size < min_px {
                return Err(ImgError::malformed_bounds(
                    "uncC pixel_size smaller than packed pixel bytes",
                    None,
                    min_px,
                    cfg.pixel_size,
                ));
            } else {
                cfg.pixel_size
            };
            let row_s = align_up_u64(
                mul(tw, px_s, "unci_row_bytes")?,
                cfg.row_align_size,
                "unci_row_align",
            )?;
            let tile_s = align_up_u64(
                mul(th, row_s, "unci_tile_bytes")?,
                cfg.tile_align_size,
                "unci_tile_align",
            )?;
            let req = mul(num_tiles, tile_s, "unci_required_bytes")?;
            (px_s, row_s, 0, tile_s, req)
        }
        UnciInterleave::Component | UnciInterleave::TileComponent | UnciInterleave::Row => {
            if cfg.pixel_size != 0 {
                return Err(ImgError::malformed(
                    "uncC pixel_size must be 0 for non-pixel interleave modes",
                    None,
                ));
            }
            let row_s = align_up_u64(
                mul(tw, sb, "unci_row_bytes")?,
                cfg.row_align_size,
                "unci_row_align",
            )?;
            if cfg.interleave == UnciInterleave::Component {
                let tile_s = align_up_u64(
                    mul(th, row_s, "unci_tile_bytes")?,
                    cfg.tile_align_size,
                    "unci_tile_align",
                )?;
                let plane_s = mul(num_tiles, tile_s, "unci_plane_bytes")?;
                let req = mul(nc, plane_s, "unci_required_bytes")?;
                (sb, row_s, plane_s, tile_s, req)
            } else if cfg.interleave == UnciInterleave::TileComponent {
                let plane_s = mul(th, row_s, "unci_plane_bytes")?;
                let tile_s = align_up_u64(
                    mul(nc, plane_s, "unci_tile_bytes")?,
                    cfg.tile_align_size,
                    "unci_tile_align",
                )?;
                let req = mul(num_tiles, tile_s, "unci_required_bytes")?;
                (sb, row_s, plane_s, tile_s, req)
            } else {
                let row_group = mul(nc, row_s, "unci_row_group_bytes")?;
                let tile_s = align_up_u64(
                    mul(th, row_group, "unci_tile_bytes")?,
                    cfg.tile_align_size,
                    "unci_tile_align",
                )?;
                let req = mul(num_tiles, tile_s, "unci_required_bytes")?;
                (sb, row_s, row_group, tile_s, req)
            }
        }
    };
    let to_usize = |v: u64, label: &'static str| {
        usize::try_from(v).map_err(|_| ImgError::overflow(label, Some(v), None))
    };
    Ok(UnciStrides {
        tile_w: to_usize(tw, "unci_tile_w")?,
        tile_h: to_usize(th, "unci_tile_h")?,
        px_stride: to_usize(px_stride, "unci_px_stride")?,
        row_stride: to_usize(row_stride, "unci_row_stride")?,
        plane_stride: to_usize(plane_stride, "unci_plane_stride")?,
        tile_stride: to_usize(tile_stride, "unci_tile_stride")?,
        required_bytes,
    })
}

fn unpack_unci_samples<T: Copy + Default>(
    payload: &[u8],
    width: usize,
    cfg: &UnciConfig,
    st: &UnciStrides,
    out: &mut [T],
    read_sample: impl Fn(&[u8], usize) -> T,
) {
    let nc = cfg.channels;
    let sb = usize::from(cfg.bit_depth / 8);
    let cols = cfg.tile_cols as usize;
    let rows = cfg.tile_rows as usize;
    for ty in 0..rows {
        for tx in 0..cols {
            let t = ty * cols + tx;
            let base_y = ty * st.tile_h;
            let base_x = tx * st.tile_w;
            match cfg.interleave {
                UnciInterleave::Pixel => {
                    let tile_off = t * st.tile_stride;
                    for ry in 0..st.tile_h {
                        let row_off = tile_off + ry * st.row_stride;
                        let dst_row = ((base_y + ry) * width + base_x) * nc;
                        for rx in 0..st.tile_w {
                            let px_off = row_off + rx * st.px_stride;
                            let dst_px = dst_row + rx * nc;
                            for (c, &dc) in cfg.dst_channel[..nc].iter().enumerate() {
                                out[dst_px + dc] = read_sample(payload, px_off + c * sb);
                            }
                        }
                    }
                }
                UnciInterleave::Component | UnciInterleave::TileComponent => {
                    for (c, &dc) in cfg.dst_channel[..nc].iter().enumerate() {
                        let plane_off = c * st.plane_stride + t * st.tile_stride;
                        for ry in 0..st.tile_h {
                            let row_off = plane_off + ry * st.row_stride;
                            let dst_row = ((base_y + ry) * width + base_x) * nc;
                            for rx in 0..st.tile_w {
                                out[dst_row + rx * nc + dc] =
                                    read_sample(payload, row_off + rx * sb);
                            }
                        }
                    }
                }
                UnciInterleave::Row => {
                    let tile_off = t * st.tile_stride;
                    for ry in 0..st.tile_h {
                        let group_off = tile_off + ry * st.plane_stride;
                        let dst_row = ((base_y + ry) * width + base_x) * nc;
                        for (c, &dc) in cfg.dst_channel[..nc].iter().enumerate() {
                            let row_off = group_off + c * st.row_stride;
                            for rx in 0..st.tile_w {
                                out[dst_row + rx * nc + dc] =
                                    read_sample(payload, row_off + rx * sb);
                            }
                        }
                    }
                }
            }
        }
    }
}

fn decode_unci_raw(
    src: &[u8],
    meta: &AvifMeta<'_>,
    item_id: u32,
    props: &ResolvedProps<'_>,
    allow_alpha_only: bool,
    budget: &ResourceBudget,
) -> ImgResult<DecodedUnci> {
    if props.has_cmpc {
        return Err(ImgError::unsupported(
            "compressed unci items (cmpC) are unsupported",
            None,
        ));
    }
    let (width, height) = props.ispe.ok_or_else(|| {
        ImgError::malformed(format!("unci item {item_id} missing ispe property"), None)
    })?;
    let uncc_raw = props.uncc.ok_or_else(|| {
        ImgError::malformed(format!("unci item {item_id} missing uncC property"), None)
    })?;
    let cfg = parse_uncc(uncc_raw, props.cmpd, allow_alpha_only, budget)?;
    if allow_alpha_only && cfg.channels != 1 {
        return Err(ImgError::unsupported(
            format!(
                "unci alpha item {item_id} must be single-component, got {:?}",
                cfg.layout
            ),
            None,
        ));
    }
    debug_assert!(!cfg.alpha_only || allow_alpha_only);

    let px = budget.check_dimensions(width, height)?;
    let sample_count = px.checked_mul(cfg.channels as u64).ok_or_else(|| {
        ImgError::overflow("unci_sample_count", Some(px), Some(cfg.channels as u64))
    })?;
    let sb = u64::from(cfg.bit_depth / 8);
    let out_bytes = sample_count
        .checked_mul(sb)
        .ok_or_else(|| ImgError::overflow("unci_out_bytes", Some(sample_count), Some(sb)))?;
    budget.check_alloc_bytes(out_bytes)?;
    check_ratio(budget, src.len() as u64, out_bytes)?;

    let st = compute_unci_strides(width, height, &cfg)?;
    let item_len = avif_item_byte_len(src, meta, item_id)?;
    if item_len < st.required_bytes {
        return Err(ImgError::malformed_bounds(
            "unci item payload shorter than uncC layout requires",
            None,
            st.required_bytes,
            item_len,
        ));
    }
    check_ratio(budget, src.len() as u64, st.required_bytes)?;

    let payload = read_item_data(src, meta, item_id, budget)?;
    if (payload.len() as u64) < st.required_bytes {
        return Err(ImgError::malformed_bounds(
            "unci item payload shorter than uncC layout requires",
            None,
            st.required_bytes,
            payload.len() as u64,
        ));
    }
    if matches!(payload, Cow::Owned(_)) {
        let peak = (payload.len() as u64)
            .checked_add(out_bytes)
            .ok_or_else(|| {
                ImgError::overflow(
                    "unci_decode_peak_bytes",
                    Some(payload.len() as u64),
                    Some(out_bytes),
                )
            })?;
        budget.check_alloc_bytes(peak)?;
    }

    let n_samples = usize::try_from(sample_count)
        .map_err(|_| ImgError::overflow("unci_samples_usize", Some(sample_count), None))?;
    let samples = if cfg.bit_depth == 8 {
        let mut out = vec![0u8; n_samples];
        unpack_unci_samples(&payload, width as usize, &cfg, &st, &mut out, |b, off| {
            b[off]
        });
        RasterSamples::U8(out)
    } else {
        let mut out = vec![0u16; n_samples];
        if cfg.little_endian {
            unpack_unci_samples(&payload, width as usize, &cfg, &st, &mut out, |b, off| {
                u16::from_le_bytes([b[off], b[off + 1]])
            });
        } else {
            unpack_unci_samples(&payload, width as usize, &cfg, &st, &mut out, |b, off| {
                u16::from_be_bytes([b[off], b[off + 1]])
            });
        }
        RasterSamples::U16(out)
    };
    let (tile_grid, tile_shape) = if cfg.tile_cols > 1 || cfg.tile_rows > 1 {
        (
            Some((cfg.tile_cols, cfg.tile_rows)),
            Some((width / cfg.tile_cols, height / cfg.tile_rows)),
        )
    } else {
        (None, None)
    };
    Ok(DecodedUnci {
        width,
        height,
        layout: cfg.layout,
        bit_depth: cfg.bit_depth,
        samples,
        tile_grid,
        tile_shape,
    })
}

pub(super) fn decode_unci_rgb(
    src: &[u8],
    meta: &AvifMeta<'_>,
    item_id: u32,
    props: &ResolvedProps<'_>,
    nclx: Option<NclxColor>,
    budget: &ResourceBudget,
) -> ImgResult<DecodedRgb> {
    let raw = decode_unci_raw(src, meta, item_id, props, false, budget)?;
    let samples = match raw.layout {
        ChannelLayout::Rgb => raw.samples,
        ChannelLayout::Gray => {
            let gray_bytes = raw.samples.byte_len();
            let rgb_bytes = gray_bytes
                .checked_mul(3)
                .ok_or_else(|| ImgError::overflow("unci_gray_to_rgb", Some(gray_bytes), Some(3)))?;
            let peak = gray_bytes.checked_add(rgb_bytes).ok_or_else(|| {
                ImgError::overflow("unci_gray_to_rgb_peak", Some(gray_bytes), Some(rgb_bytes))
            })?;
            budget.check_alloc_bytes(peak)?;
            check_ratio(budget, src.len() as u64, rgb_bytes)?;
            let rgb_usize = usize::try_from(rgb_bytes)
                .map_err(|_| ImgError::overflow("unci_gray_to_rgb_usize", Some(rgb_bytes), None))?;
            match raw.samples {
                RasterSamples::U8(v) => {
                    let mut out = Vec::with_capacity(rgb_usize);
                    for g in v {
                        out.extend_from_slice(&[g, g, g]);
                    }
                    RasterSamples::U8(out)
                }
                RasterSamples::U16(v) => {
                    let mut out = Vec::with_capacity(rgb_usize / 2);
                    for g in v {
                        out.extend_from_slice(&[g, g, g]);
                    }
                    RasterSamples::U16(out)
                }
            }
        }
        other => {
            return Err(ImgError::unsupported(
                format!(
                    "unci grid tile {item_id} with embedded alpha ({other:?}) is unsupported; use an auxl alpha item"
                ),
                None,
            ));
        }
    };
    Ok(DecodedRgb {
        width: raw.width,
        height: raw.height,
        bit_depth: raw.bit_depth,
        samples,
        tile_grid: raw.tile_grid,
        tile_shape: raw.tile_shape,
        nclx,
        icc: props.icc.map(Arc::from),
    })
}

pub(super) fn decode_unci_alpha(
    src: &[u8],
    meta: &AvifMeta<'_>,
    item_id: u32,
    props: &ResolvedProps<'_>,
    budget: &ResourceBudget,
) -> ImgResult<DecodedAlpha> {
    let raw = decode_unci_raw(src, meta, item_id, props, true, budget)?;
    Ok(DecodedAlpha {
        width: raw.width,
        height: raw.height,
        bit_depth: raw.bit_depth,
        samples: raw.samples,
    })
}

pub(super) fn compose_raster_with_alpha(
    samples: RasterSamples,
    channels: usize,
    bit_depth: u8,
    alpha: Option<DecodedAlpha>,
    out_len: usize,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>> {
    let src_bytes = samples.byte_len();
    let out_bytes = out_len as u64;
    let peak_live = match (&samples, &alpha) {
        (RasterSamples::U8(_), None) => out_bytes,
        (_, alpha_opt) => {
            let alpha_bytes = alpha_opt.as_ref().map_or(0, |a| a.samples.byte_len());
            src_bytes
                .checked_add(alpha_bytes)
                .and_then(|s| s.checked_add(out_bytes))
                .ok_or_else(|| {
                    ImgError::overflow("unci_compose_peak_bytes", Some(src_bytes), Some(out_bytes))
                })?
        }
    };
    budget.check_alloc_bytes(peak_live)?;
    match (samples, alpha) {
        (RasterSamples::U8(v), None) => Ok(v),
        (RasterSamples::U8(v), Some(a)) => {
            let px_count = v.len() / channels;
            let mut out = Vec::with_capacity(out_len);
            let amax = (1u64 << a.bit_depth) - 1;
            for i in 0..px_count {
                out.extend_from_slice(&v[i * channels..(i + 1) * channels]);
                let av = match &a.samples {
                    RasterSamples::U8(ab) => ab[i],
                    RasterSamples::U16(aw) => scale_alpha_u16(aw[i], amax, 255) as u8,
                };
                out.push(av);
            }
            Ok(out)
        }
        (RasterSamples::U16(v), None) => {
            let mut out = Vec::with_capacity(out_len);
            for s in v {
                out.extend_from_slice(&s.to_ne_bytes());
            }
            Ok(out)
        }
        (RasterSamples::U16(v), Some(a)) => {
            let px_count = v.len() / channels;
            let cmax = (1u64 << bit_depth) - 1;
            let amax = (1u64 << a.bit_depth) - 1;
            let mut out = Vec::with_capacity(out_len);
            for i in 0..px_count {
                for &s in &v[i * channels..(i + 1) * channels] {
                    out.extend_from_slice(&s.to_ne_bytes());
                }
                let av = match &a.samples {
                    RasterSamples::U8(ab) => scale_alpha_u16(u16::from(ab[i]), 255, cmax),
                    RasterSamples::U16(aw) => scale_alpha_u16(aw[i], amax, cmax),
                };
                out.extend_from_slice(&av.to_ne_bytes());
            }
            Ok(out)
        }
    }
}

pub(super) fn decode_unci_primary(
    ctx: &mut DecodeCtx<'_>,
    primary_id: u32,
    pitm_id: u32,
    explicit_tmap_id: Option<u32>,
    frame_count: u32,
    budget: &ResourceBudget,
) -> ImgResult<DecodedImage> {
    let src = ctx.src;
    let meta = ctx.meta;
    let props = resolve_item_props(meta, primary_id)?;
    let mut raw = decode_unci_raw(src, meta, primary_id, &props, false, budget)?;
    let base_ch = usize::from(raw.layout.channel_count());
    if !props.transforms.is_empty() {
        let (nw, nh, ns) = apply_transforms(
            raw.width,
            raw.height,
            base_ch,
            raw.samples,
            &props.transforms,
            budget,
        )?;
        raw.width = nw;
        raw.height = nh;
        raw.samples = ns;
    }

    let embedded_alpha = matches!(raw.layout, ChannelLayout::GrayAlpha | ChannelLayout::Rgba);
    let (alpha, is_premultiplied) = if embedded_alpha {
        if find_alpha_item(meta, primary_id)?.is_some() {
            return Err(ImgError::malformed(
                format!("unci item {primary_id} has both embedded alpha and an auxl alpha item"),
                None,
            ));
        }
        (None, false)
    } else {
        decode_optional_alpha_item(
            ctx,
            primary_id,
            (raw.width, raw.height),
            raw.samples.byte_len(),
            budget,
        )?
    };

    let out_layout = match (raw.layout, alpha.is_some()) {
        (ChannelLayout::Gray, true) => ChannelLayout::GrayAlpha,
        (ChannelLayout::Rgb, true) => ChannelLayout::Rgba,
        (layout, _) => layout,
    };
    let sample_type = if raw.bit_depth == 8 {
        SampleType::U8
    } else {
        SampleType::U16
    };
    let format = PixelFormat::new(
        out_layout,
        sample_type,
        BitDepth::new(raw.bit_depth)?,
        false,
    )?;
    let mut spec = ImageSpec::new(raw.width, raw.height, format)?;
    spec.frame_count = frame_count.max(1);
    let alpha_mode = if !embedded_alpha && alpha.is_none() {
        AlphaMode::Opaque
    } else if is_premultiplied {
        AlphaMode::Premultiplied
    } else {
        AlphaMode::Straight
    };
    spec.color =
        build_color_info_with_range(props.nclx, props.icc.map(Arc::from), alpha_mode, true);
    let icc_bytes = spec
        .color
        .icc_profile
        .as_ref()
        .map_or(0u64, |b| b.len() as u64);
    let (orientation, exif) = extract_avif_exif(src, meta, primary_id, pitm_id, icc_bytes, budget)?;
    let exif_bytes = exif.as_ref().map_or(0u64, |b| b.len() as u64);
    spec.orientation = if item_has_transform(meta, primary_id) {
        Some(Orientation::Normal)
    } else {
        orientation
    };
    spec.exif = exif;
    budget.check_spec(&spec)?;
    let out_len = spec.buffer_bytes()?;
    let out_bytes = out_len as u64;
    check_ratio(budget, src.len() as u64, out_bytes)?;
    let caps = build_avif_caps(raw.tile_grid, raw.tile_shape, raw.bit_depth, out_bytes);
    let data =
        compose_raster_with_alpha(raw.samples, base_ch, raw.bit_depth, alpha, out_len, budget)?;
    let prior_meta = icc_bytes.saturating_add(exif_bytes);
    let gain_map = extract_avif_gain_map(
        src,
        meta,
        primary_id,
        explicit_tmap_id,
        prior_meta,
        out_bytes,
        budget,
    )?;
    spec.has_gain_map = gain_map.is_some();
    let mut decoded = DecodedImage::new(spec, caps, data)?;
    decoded.gain_map = gain_map;
    Ok(decoded)
}
