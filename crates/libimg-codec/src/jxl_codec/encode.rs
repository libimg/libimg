//! Clean-room ISO/IEC 18181-1/2 lossless Modular JPEG XL encoder.
//!
//! Emits a bare `0xFF 0x0A` codestream (or an ISO/IEC 18181-2 `JXL ` container
//! when `spec.exif` is present) using reversible YCoCg-R (`RCT` type 6) for
//! 3-channel color, clamped `Gradient` prediction (predictor 5), a per-channel
//! MA tree, `HybridUint(4, 2, 0)`, and canonical prefix codes.

use libimg_core::{
    AlphaMode, BitDepth, ChannelLayout, ImageSpec, ImgError, ImgResult, Orientation, Primaries,
    ResourceBudget, SampleType, TransferFn,
};

use super::bits::{BitWriter, pack_signed, try_alloc_filled};
use super::entropy::{EncPrefixCode, HybridUintConfig, write_prefix_entropy_header};
use super::header::wrap_container;
use super::icc::write_icc;

const GROUP_SIZE_SHIFT: u32 = 2; // 512x512 groups
const GROUP_DIM: usize = 128 << GROUP_SIZE_SHIFT;
const LF_GROUP_DIM: usize = GROUP_DIM * 8;
const ENC_UINT: HybridUintConfig = HybridUintConfig {
    split_exp: 4,
    msb_in_token: 2,
    lsb_in_token: 0,
};
const MAX_TOKENS: usize = 16 + (32 - 4) * 4;

fn write_size_header(bw: &mut BitWriter, w: u32, h: u32) -> ImgResult<()> {
    if w.is_multiple_of(8) && h.is_multiple_of(8) && w <= 256 && h <= 256 {
        bw.write_bool(true);
        bw.write_bits(h / 8 - 1, 5);
        if w == h {
            bw.write_bits(1, 3);
        } else {
            bw.write_bits(0, 3);
            bw.write_bits(w / 8 - 1, 5);
        }
        return Ok(());
    }
    let dist = [(1, 9), (1, 13), (1, 18), (1, 30)];
    bw.write_bool(false);
    bw.write_u32(h, dist)?;
    if w == h {
        bw.write_bits(1, 3);
    } else {
        bw.write_bits(0, 3);
        bw.write_u32(w, dist)?;
    }
    Ok(())
}

fn write_colour_encoding(
    bw: &mut BitWriter,
    spec: &ImageSpec,
    is_gray: bool,
    want_icc: bool,
) -> ImgResult<()> {
    if want_icc {
        bw.write_bool(false); // all_default = false
        bw.write_bool(true); // want_icc = true
        bw.write_enum(if is_gray { 1 } else { 0 })?;
        return Ok(());
    }
    let prim = match spec.color.primaries {
        Primaries::Srgb => 1u32,
        Primaries::Rec2020 => 9u32,
        Primaries::DisplayP3 => 11u32,
        _ => 1u32,
    };
    let tf = match spec.color.transfer {
        TransferFn::Srgb => Some(13u32),
        TransferFn::Linear => Some(8u32),
        TransferFn::Pq => Some(16u32),
        TransferFn::Hlg => Some(18u32),
        TransferFn::Gamma22 | TransferFn::Gamma24 => None,
        _ => Some(13u32),
    };
    if !is_gray && prim == 1 && tf == Some(13) {
        bw.write_bool(true); // all_default (sRGB RGB D65)
        return Ok(());
    }
    bw.write_bool(false);
    bw.write_bool(false); // want_icc = false
    bw.write_enum(if is_gray { 1 } else { 0 })?;
    bw.write_enum(1)?; // white_point = D65
    if !is_gray {
        bw.write_enum(prim)?;
    }
    if let Some(tf_e) = tf {
        bw.write_bool(false);
        bw.write_enum(tf_e)?;
    } else {
        bw.write_bool(true);
        let g = if spec.color.transfer == TransferFn::Gamma22 {
            4_545_455u32
        } else {
            4_166_667u32
        };
        bw.write_bits(g, 24);
    }
    bw.write_enum(1)?; // rendering_intent = Relative
    Ok(())
}

fn write_codestream_header(
    bw: &mut BitWriter,
    spec: &ImageSpec,
    bps: u32,
    is_gray: bool,
    has_alpha: bool,
    budget: &ResourceBudget,
) -> ImgResult<()> {
    bw.write_bits(0x0AFF, 16);
    write_size_header(bw, spec.width, spec.height)?;

    bw.write_bool(false); // ImageMetadata.all_default = false
    let ori = spec.orientation.unwrap_or(Orientation::Normal);
    let extra_fields = ori != Orientation::Normal;
    bw.write_bool(extra_fields);
    if extra_fields {
        bw.write_bits((ori as u32) - 1, 3);
        bw.write_bool(false); // have_intrinsic_size
        bw.write_bool(false); // have_preview
        bw.write_bool(false); // have_animation
    }

    // BitDepth (integer)
    bw.write_bool(false);
    bw.write_u32(bps, [(8, 0), (10, 0), (12, 0), (1, 6)])?;
    bw.write_bool(bps <= 12); // modular_16bit_buffers

    // Extra channels (optional alpha)
    bw.write_u32(u32::from(has_alpha), [(0, 0), (1, 0), (2, 4), (1, 12)])?;
    if has_alpha {
        let premul = spec.color.alpha == AlphaMode::Premultiplied;
        if bps == 8 && !premul {
            bw.write_bool(true); // all_default (8-bit straight alpha)
        } else {
            bw.write_bool(false);
            bw.write_enum(0)?; // Alpha
            bw.write_bool(false); // integer
            bw.write_u32(bps, [(8, 0), (10, 0), (12, 0), (1, 6)])?;
            bw.write_u32(0, [(0, 0), (3, 0), (4, 0), (1, 3)])?; // dim_shift = 0
            bw.write_u32(0, [(0, 0), (0, 4), (16, 5), (48, 10)])?; // name_len = 0
            bw.write_bool(premul);
        }
    }

    let icc = spec.color.icc_profile.as_deref().filter(|p| !p.is_empty());
    bw.write_bool(false); // xyb_encoded = false
    write_colour_encoding(bw, spec, is_gray, icc.is_some())?;
    if extra_fields {
        bw.write_bool(true); // ToneMapping.all_default = true
    }
    bw.write_u64_zero(); // extensions = 0
    bw.write_bool(true); // default_transform = true
    if let Some(profile) = icc {
        write_icc(bw, profile, budget)?;
    }
    bw.zero_pad_to_byte();
    Ok(())
}

fn write_frame_header(bw: &mut BitWriter, has_alpha: bool) -> ImgResult<()> {
    bw.write_bool(false); // all_default
    bw.write_bits(0, 2); // RegularFrame
    bw.write_bits(1, 1); // Modular
    bw.write_u64_zero(); // flags = 0
    bw.write_bool(false); // do_ycbcr = false
    bw.write_u32(1, [(1, 0), (2, 0), (4, 0), (8, 0)])?; // upsampling = 1
    if has_alpha {
        bw.write_u32(1, [(1, 0), (2, 0), (4, 0), (8, 0)])?;
    }
    bw.write_bits(GROUP_SIZE_SHIFT, 2);
    bw.write_u32(1, [(1, 0), (2, 0), (3, 0), (4, 3)])?; // num_passes = 1
    bw.write_bool(false); // have_crop = false
    bw.write_u32(0, [(0, 0), (1, 0), (2, 0), (3, 2)])?; // blending = Replace
    if has_alpha {
        bw.write_u32(0, [(0, 0), (1, 0), (2, 0), (3, 2)])?;
    }
    bw.write_bool(true); // is_last = true
    bw.write_u32(0, [(0, 0), (0, 4), (16, 5), (48, 10)])?; // name_len = 0
    // RestorationFilter: gab=false, epf_iters=0, extensions=0
    bw.write_bool(false);
    bw.write_bool(false);
    bw.write_bits(0, 2);
    bw.write_u64_zero();
    bw.write_u64_zero(); // frame extensions = 0
    Ok(())
}

/// Emit a BFS-ordered MA tree splitting on property 0 (channel index) into
/// `num_ch` leaves (each using `Gradient` predictor 5, offset 0, multiplier 1),
/// returning `leaf_for_ch[c]`.
fn write_channel_ma_tree(bw: &mut BitWriter, num_ch: usize) -> [usize; 4] {
    // Emit BFS nodes: branch on prop 0 > c -> left: rest, right: leaf(c).
    // In BFS order, the left child is emitted before the right child.
    let mut syms: Vec<u32> = Vec::new();
    let mut leaf_for_ch = [0usize; 4];
    let mut queue: Vec<(usize, usize)> = vec![(0, num_ch - 1)];
    let mut qi = 0usize;
    let mut next_leaf = 0usize;
    while qi < queue.len() {
        let (lo, hi) = queue[qi];
        qi += 1;
        if lo == hi {
            syms.extend_from_slice(&[0, 5, 0, 0, 0]); // leaf: pred=5, off=0, mlog=0, mbits=0
            leaf_for_ch[lo] = next_leaf;
            next_leaf += 1;
        } else {
            let split = lo;
            syms.push(1); // property 0 (encoded as 1)
            syms.push(pack_signed(split as i32));
            queue.push((split + 1, hi)); // left: prop > split
            queue.push((lo, split)); // right: prop <= split
        }
    }
    let cfg = HybridUintConfig {
        split_exp: 4,
        msb_in_token: 0,
        lsb_in_token: 0,
    };
    let mut freqs = [0u64; 16];
    for &s in &syms {
        freqs[s as usize] += 1;
    }
    let code = EncPrefixCode::from_freqs(&freqs);
    write_prefix_entropy_header(
        bw,
        &[0, 0, 0, 0, 0, 0],
        &[cfg],
        core::slice::from_ref(&code),
    );
    for &s in &syms {
        code.write_token(bw, s);
    }
    leaf_for_ch
}

#[inline]
fn grad_predict(plane: &[i32], stride: usize, x0: usize, y0: usize, x: usize, y: usize) -> i32 {
    let row = (y0 + y) * stride + x0;
    let w = if x > 0 {
        plane[row + x - 1]
    } else if y > 0 {
        plane[row - stride + x]
    } else {
        0
    };
    let n = if y > 0 { plane[row - stride + x] } else { w };
    let nw = if x > 0 && y > 0 {
        plane[row - stride + x - 1]
    } else {
        w
    };
    let lo = n.min(w);
    let hi = n.max(w);
    (n + w - nw).clamp(lo, hi)
}

struct GroupRect {
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
}

fn encode_group_pixels(
    bw: &mut BitWriter,
    planes: &[Vec<i32>],
    stride: usize,
    rect: GroupRect,
    codes: &[EncPrefixCode],
) {
    for (c, plane) in planes.iter().enumerate() {
        let code = &codes[c];
        for y in 0..rect.h {
            let row = (rect.y0 + y) * stride + rect.x0;
            for x in 0..rect.w {
                let pred = grad_predict(plane, stride, rect.x0, rect.y0, x, y);
                let u = pack_signed(plane[row + x] - pred);
                let (tok, bits, nb) = ENC_UINT.encode(u);
                code.write_token(bw, tok);
                bw.write_bits(bits, nb);
            }
        }
    }
}

/// Encode an interleaved 8- or 16-bit image as a lossless Modular JPEG XL bitstream.
pub fn encode_jxl_with_budget(
    spec: &ImageSpec,
    data: &[u8],
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>> {
    encode_jxl_with_gain_map(spec, data, None, budget)
}

/// Encode an interleaved 8- or 16-bit image as lossless Modular JPEG XL,
/// optionally embedding an ISO/TS 21496-1 JXL [`crate::GainMap`] inside an
/// ISO/IEC 18181-2 `jhgm` (version 0) container box under `budget`.
pub fn encode_jxl_with_gain_map(
    spec: &ImageSpec,
    data: &[u8],
    gain_map: Option<&crate::GainMap>,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>> {
    budget.validate()?;
    if spec.width == 0 || spec.height == 0 {
        return Err(ImgError::malformed(
            "JXL image dimensions must be positive",
            None,
        ));
    }
    if spec.format.is_planar {
        return Err(ImgError::unsupported(
            "JXL encoder requires interleaved pixel layout",
            None,
        ));
    }
    let (is_gray, has_alpha, num_ch) = match spec.format.layout {
        ChannelLayout::Gray => (true, false, 1usize),
        ChannelLayout::GrayAlpha => (true, true, 2usize),
        ChannelLayout::Rgb => (false, false, 3usize),
        ChannelLayout::Rgba => (false, true, 4usize),
        other => {
            return Err(ImgError::unsupported(
                format!("JXL encoder does not support channel layout {other:?}"),
                None,
            ));
        }
    };
    let (bps, is_u16) = match (spec.format.sample_type, spec.format.bit_depth) {
        (SampleType::U8, BitDepth::B8) => (8u32, false),
        (SampleType::U16, BitDepth::B16) => (16u32, true),
        (st, bd) => {
            return Err(ImgError::unsupported(
                format!("JXL encoder requires U8/B8 or U16/B16, got {st:?}/{bd:?}"),
                None,
            ));
        }
    };
    budget.check_spec(spec)?;
    let expected = spec.buffer_bytes()?;
    if data.len() != expected {
        return Err(ImgError::malformed_bounds(
            "JXL encode input buffer length mismatch",
            None,
            expected as u64,
            data.len() as u64,
        ));
    }
    if let Some(ref exif) = spec.exif {
        budget.check_metadata_bytes(exif.len() as u64)?;
    }

    let w = spec.width as usize;
    let h = spec.height as usize;
    let npx = w
        .checked_mul(h)
        .ok_or_else(|| ImgError::overflow("jxl_enc_px", None, None))?;
    let work_bytes = (npx as u64)
        .checked_mul((num_ch * 4) as u64)
        .ok_or_else(|| ImgError::overflow("jxl_enc_work", None, None))?;
    budget.check_alloc_bytes(work_bytes)?;

    let mut planes = Vec::with_capacity(num_ch);
    for _ in 0..num_ch {
        planes.push(try_alloc_filled(npx, 0i32, budget)?);
    }

    if is_u16 {
        for i in 0..npx {
            let base = i * num_ch * 2;
            for (c, plane) in planes.iter_mut().enumerate() {
                let off = base + c * 2;
                plane[i] = i32::from(u16::from_ne_bytes([data[off], data[off + 1]]));
            }
        }
    } else {
        for i in 0..npx {
            let base = i * num_ch;
            for (c, plane) in planes.iter_mut().enumerate() {
                plane[i] = i32::from(data[base + c]);
            }
        }
    }

    // Apply forward reversible YCoCg-R (RCT type 6) on RGB channels.
    let use_rct = !is_gray;
    if use_rct {
        let (p0, rest) = planes.split_at_mut(1);
        let (p1, p2) = rest.split_at_mut(1);
        let (d0, d1, d2) = (&mut p0[0], &mut p1[0], &mut p2[0]);
        for i in 0..npx {
            let r = d0[i];
            let g = d1[i];
            let b = d2[i];
            let co = r - b;
            let tmp = b + (co >> 1);
            let cg = g - tmp;
            let y = tmp + (cg >> 1);
            d0[i] = y;
            d1[i] = co;
            d2[i] = cg;
        }
    }

    let ngx = w.div_ceil(GROUP_DIM);
    let ngy = h.div_ceil(GROUP_DIM);
    let num_groups = ngx * ngy;
    let nlgx = w.div_ceil(LF_GROUP_DIM);
    let nlgy = h.div_ceil(LF_GROUP_DIM);
    let num_lf_groups = nlgx * nlgy;

    // Collect per-channel token histograms across all groups.
    let mut freqs = vec![[0u64; MAX_TOKENS]; num_ch];
    for gy in 0..ngy {
        let y0 = gy * GROUP_DIM;
        let gh = GROUP_DIM.min(h - y0);
        for gx in 0..ngx {
            let x0 = gx * GROUP_DIM;
            let gw = GROUP_DIM.min(w - x0);
            for (c, plane) in planes.iter().enumerate() {
                let fc = &mut freqs[c];
                for y in 0..gh {
                    let row = (y0 + y) * w + x0;
                    for x in 0..gw {
                        let pred = grad_predict(plane, w, x0, y0, x, y);
                        let (tok, _, _) = ENC_UINT.encode(pack_signed(plane[row + x] - pred));
                        fc[tok as usize] += 1;
                    }
                }
            }
        }
    }
    let codes: Vec<EncPrefixCode> = freqs.iter().map(|f| EncPrefixCode::from_freqs(f)).collect();

    // Build LFGlobal section.
    let mut lfg = BitWriter::with_capacity(if num_groups == 1 {
        data.len() / 2 + 64
    } else {
        256
    });
    lfg.write_bool(true); // LfChannelDequantization.all_default = true
    lfg.write_bool(true); // has_global_tree = true
    let leaf_for_ch = write_channel_ma_tree(&mut lfg, num_ch);
    let mut cmap = vec![0u8; num_ch];
    for c in 0..num_ch {
        cmap[leaf_for_ch[c]] = c as u8;
    }
    let cfgs = vec![ENC_UINT; num_ch];
    write_prefix_entropy_header(&mut lfg, &cmap, &cfgs, &codes);

    // GlobalModular header.
    lfg.write_bool(true); // use_global_tree = true
    lfg.write_bool(true); // wp.all_default = true
    if use_rct {
        lfg.write_u32(1, [(0, 0), (1, 0), (2, 4), (18, 8)])?;
        lfg.write_bits(0, 2); // RCT
        lfg.write_u32(0, [(0, 3), (8, 6), (72, 10), (1096, 13)])?; // begin_c = 0
        lfg.write_u32(6, [(6, 0), (0, 2), (2, 4), (10, 6)])?; // rct_type = 6 (YCoCg-R)
    } else {
        lfg.write_u32(0, [(0, 0), (1, 0), (2, 4), (18, 8)])?;
    }

    let mut sections: Vec<Vec<u8>> = Vec::new();
    if num_groups == 1 {
        encode_group_pixels(
            &mut lfg,
            &planes,
            w,
            GroupRect { x0: 0, y0: 0, w, h },
            &codes,
        );
        sections.push(lfg.into_bytes());
    } else {
        sections.push(lfg.into_bytes());
        for _ in 0..num_lf_groups {
            sections.push(Vec::new()); // empty LFGroup
        }
        sections.push(Vec::new()); // empty HFGlobal
        for gy in 0..ngy {
            let y0 = gy * GROUP_DIM;
            let gh = GROUP_DIM.min(h - y0);
            for gx in 0..ngx {
                let x0 = gx * GROUP_DIM;
                let gw = GROUP_DIM.min(w - x0);
                let mut gb = BitWriter::with_capacity(gw * gh * num_ch / 2 + 16);
                gb.write_bool(true); // use_global_tree = true
                gb.write_bool(true); // wp.all_default = true
                gb.write_u32(0, [(0, 0), (1, 0), (2, 4), (18, 8)])?; // nb_transforms = 0
                encode_group_pixels(
                    &mut gb,
                    &planes,
                    w,
                    GroupRect {
                        x0,
                        y0,
                        w: gw,
                        h: gh,
                    },
                    &codes,
                );
                sections.push(gb.into_bytes());
            }
        }
    }

    let total_sec: usize = sections.iter().map(Vec::len).sum();
    let icc_cap = spec.color.icc_profile.as_deref().map_or(0, <[u8]>::len);
    if icc_cap > 0 {
        budget.check_metadata_bytes(icc_cap as u64)?;
    }
    let out_cap = 64usize
        .saturating_add(icc_cap)
        .saturating_add(sections.len().saturating_mul(4))
        .saturating_add(total_sec);
    budget.check_alloc_bytes(out_cap as u64)?;
    let mut out = BitWriter::with_capacity(out_cap);
    write_codestream_header(&mut out, spec, bps, is_gray, has_alpha, budget)?;
    write_frame_header(&mut out, has_alpha)?;
    if sections.len() > 1 {
        out.write_bool(false); // permuted_toc = false
    }
    out.zero_pad_to_byte();
    let toc_dist = [(0, 10), (1024, 14), (17_408, 22), (4_211_712, 30)];
    for sec in &sections {
        let len =
            u32::try_from(sec.len()).map_err(|_| ImgError::overflow("jxl_toc_len", None, None))?;
        out.write_u32(len, toc_dist)?;
    }
    out.zero_pad_to_byte();
    for sec in &sections {
        out.write_aligned_bytes(sec);
    }

    let codestream = out.into_bytes();
    let exif = spec.exif.as_deref().filter(|e| !e.is_empty());
    let jhgm = if let Some(gm) = gain_map {
        if gm.image_format != crate::GainMapImageFormat::Jxl {
            return Err(ImgError::unsupported(
                format!(
                    "cannot embed {:?} gain-map bitstream into a JXL jhgm box",
                    gm.image_format
                ),
                None,
            ));
        }
        let Some(ref iso) = gm.iso_21496 else {
            return Err(ImgError::malformed(
                "JXL jhgm gain map requires ISO 21496-1 binary metadata",
                None,
            ));
        };
        let total_meta = (exif.map_or(0, <[u8]>::len) as u64)
            .checked_add(iso.len() as u64)
            .ok_or_else(|| ImgError::overflow("jxl_enc_meta_total", None, None))?;
        budget.check_metadata_bytes(total_meta)?;
        let _ = crate::preflight::preflight_jxl(&gm.image_data, true, budget)?;
        Some(super::header::encode_jhgm_box(
            iso,
            &[],
            &[],
            &gm.image_data,
            budget,
        )?)
    } else {
        None
    };
    if exif.is_some() || jhgm.is_some() {
        return wrap_container(&codestream, exif, jhgm.as_deref(), budget);
    }
    Ok(codestream)
}
