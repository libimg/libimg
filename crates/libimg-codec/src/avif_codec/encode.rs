//! Still AVIF and animated all-intra `avis` ISOBMFF encoding and box remuxing.

use super::*;

/// Encode an interleaved `U8` or `U16` image (`Gray`, `GrayAlpha`, `Rgb`, `Rgba`) as AVIF using
/// default [`AvifEncodeOptions`] (8-bit for `U8`, 10-bit for `U16`).
pub fn encode_avif(spec: &ImageSpec, data: &[u8]) -> ImgResult<Vec<u8>> {
    let mut opts = AvifEncodeOptions::default();
    if spec.format.sample_type == SampleType::U16 {
        opts.bit_depth = AvifBitDepth::Ten;
    }
    encode_avif_with_options(spec, data, opts)
}

/// Encode an interleaved `U8` or `U16` image (`Gray`, `GrayAlpha`, `Rgb`, `Rgba`) as AVIF with
/// explicit [`AvifEncodeOptions`].
pub fn encode_avif_with_options(
    spec: &ImageSpec,
    data: &[u8],
    opts: AvifEncodeOptions,
) -> ImgResult<Vec<u8>> {
    encode_avif_with_gain_map(spec, data, opts, None)
}

/// Encode an AVIF image while preserving an optional unmodified AV1 [`GainMap`] (`tmap` and/or
/// `urn:com:photo:aux:hdrgainmap` auxiliary item), `spec.color.icc_profile` (`colr prof`), and
/// `spec.exif` / `spec.orientation` (`Exif` item).
pub fn encode_avif_with_gain_map(
    spec: &ImageSpec,
    data: &[u8],
    opts: AvifEncodeOptions,
    gain_map: Option<&GainMap>,
) -> ImgResult<Vec<u8>> {
    if spec.width == 0 || spec.height == 0 {
        return Err(ImgError::malformed(
            "AVIF encoder requires non-zero dimensions",
            None,
        ));
    }
    validate_avif_encode_options(opts)?;
    if spec.format.is_planar {
        return Err(ImgError::unsupported(
            "AVIF encoder requires interleaved pixels",
            None,
        ));
    }
    let expected = spec.buffer_bytes()?;
    if data.len() != expected {
        return Err(ImgError::malformed_bounds(
            "AVIF encoder input byte length mismatch",
            None,
            expected as u64,
            data.len() as u64,
        ));
    }

    if let Some(gm) = gain_map
        && gm.image_format == GainMapImageFormat::Av1
        && let Some(ref iso) = gm.iso_21496
    {
        let _ = parse_iso_21496_1(iso)?;
    }

    let w = spec.width as usize;
    let h = spec.height as usize;
    let ravif_bd = match opts.bit_depth {
        AvifBitDepth::Eight => RavifBitDepth::Eight,
        AvifBitDepth::Ten => RavifBitDepth::Ten,
    };
    let exif = prepare_exif_for_encode(spec.exif.as_deref(), spec.orientation)?;
    let mut enc = Encoder::new()
        .with_quality(opts.quality)
        .with_alpha_quality(opts.alpha_quality)
        .with_speed(opts.speed)
        .with_bit_depth(ravif_bd)
        .with_internal_color_model(ColorModel::YCbCr)
        .with_alpha_color_mode(AlphaColorMode::UnassociatedClean)
        .with_num_threads(Some(1));
    if let Some(exif_bytes) = exif {
        enc = enc.with_exif(exif_bytes);
    }

    let map_err = |e: ravif::Error| ImgError::malformed(format!("AVIF encode failed: {e}"), None);

    let avif_file = match (spec.format.sample_type, spec.format.layout) {
        (SampleType::U8, ChannelLayout::Gray) => {
            let px: Vec<RGB8> = data.iter().map(|&g| RGB8::new(g, g, g)).collect();
            Ok(enc
                .encode_rgb(Img::new(&px, w, h))
                .map_err(map_err)?
                .avif_file)
        }
        (SampleType::U8, ChannelLayout::Rgb) => {
            let px: Vec<RGB8> = data
                .as_chunks::<3>()
                .0
                .iter()
                .map(|p| RGB8::new(p[0], p[1], p[2]))
                .collect();
            Ok(enc
                .encode_rgb(Img::new(&px, w, h))
                .map_err(map_err)?
                .avif_file)
        }
        (SampleType::U8, ChannelLayout::GrayAlpha) => {
            let px: Vec<RGBA8> = data
                .as_chunks::<2>()
                .0
                .iter()
                .map(|p| RGBA8::new(p[0], p[0], p[0], p[1]))
                .collect();
            Ok(enc
                .encode_rgba(Img::new(&px, w, h))
                .map_err(map_err)?
                .avif_file)
        }
        (SampleType::U8, ChannelLayout::Rgba) => {
            let px: Vec<RGBA8> = data
                .as_chunks::<4>()
                .0
                .iter()
                .map(|p| RGBA8::new(p[0], p[1], p[2], p[3]))
                .collect();
            Ok(enc
                .encode_rgba(Img::new(&px, w, h))
                .map_err(map_err)?
                .avif_file)
        }
        (SampleType::U16, layout) => {
            if !matches!(
                layout,
                ChannelLayout::Gray
                    | ChannelLayout::GrayAlpha
                    | ChannelLayout::Rgb
                    | ChannelLayout::Rgba
            ) {
                return Err(ImgError::unsupported(
                    format!("AVIF encoder does not support U16 layout {layout:?}"),
                    None,
                ));
            }
            let bits = u32::from(spec.format.bit_depth.bits().clamp(1, 16));
            let src_max = (1u32 << bits) - 1;
            if opts.bit_depth == AvifBitDepth::Eight {
                let u8_data: Vec<u8> = data
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| {
                        let v = u32::from(u16::from_ne_bytes([b[0], b[1]])).min(src_max);
                        ((v * 255 + src_max / 2) / src_max) as u8
                    })
                    .collect();
                let u8_fmt = PixelFormat::new(layout, SampleType::U8, BitDepth::B8, false)?;
                let mut u8_spec = ImageSpec::new(spec.width, spec.height, u8_fmt)?;
                u8_spec.color = spec.color.clone();
                u8_spec.orientation = spec.orientation;
                u8_spec.exif = spec.exif.clone();
                return encode_avif_with_gain_map(&u8_spec, &u8_data, opts, gain_map);
            }
            let to10 = |b: &[u8]| -> u16 {
                let v = u32::from(u16::from_ne_bytes([b[0], b[1]])).min(src_max);
                if src_max == 1023 {
                    v as u16
                } else {
                    ((v * 1023 + src_max / 2) / src_max) as u16
                }
            };
            let px_count = w * h;
            let mut planes = Vec::with_capacity(px_count);
            // Encode 10-bit RGB directly in full-range GBR (`MatrixCoefficients::Identity`)
            // to preserve full 10-bit precision without YCbCr rounding loss.
            let alpha = match layout {
                ChannelLayout::Gray => {
                    for p in data.as_chunks::<2>().0 {
                        let g = to10(p);
                        planes.push([g, g, g]);
                    }
                    None
                }
                ChannelLayout::GrayAlpha => {
                    let mut a_vec = Vec::with_capacity(px_count);
                    for p in data.as_chunks::<4>().0 {
                        let g = to10(&p[0..2]);
                        planes.push([g, g, g]);
                        a_vec.push(to10(&p[2..4]));
                    }
                    Some(a_vec)
                }
                ChannelLayout::Rgb => {
                    for p in data.as_chunks::<6>().0 {
                        let (r, g, b) = (to10(&p[0..2]), to10(&p[2..4]), to10(&p[4..6]));
                        planes.push([g, b, r]);
                    }
                    None
                }
                ChannelLayout::Rgba => {
                    let mut a_vec = Vec::with_capacity(px_count);
                    for p in data.as_chunks::<8>().0 {
                        let (r, g, b) = (to10(&p[0..2]), to10(&p[2..4]), to10(&p[4..6]));
                        planes.push([g, b, r]);
                        a_vec.push(to10(&p[6..8]));
                    }
                    Some(a_vec)
                }
                other => {
                    return Err(ImgError::unsupported(
                        format!("AVIF encoder does not support U16 layout {other:?}"),
                        None,
                    ));
                }
            };
            let encoded = enc
                .encode_raw_planes_10_bit(
                    w,
                    h,
                    planes,
                    alpha,
                    PixelRange::Full,
                    MatrixCoefficients::Identity,
                )
                .map_err(map_err)?;
            Ok(encoded.avif_file)
        }
        (st, layout) => Err(ImgError::unsupported(
            format!("AVIF encoder does not support {st:?} {layout:?}"),
            None,
        )),
    }?;

    let icc = spec.color.icc_profile.as_deref().filter(|b| !b.is_empty());
    let av1_gm = gain_map.filter(|gm| gm.image_format == GainMapImageFormat::Av1);
    if icc.is_none() && av1_gm.is_none() {
        return Ok(avif_file);
    }
    remux_avif_extras(&avif_file, icc, av1_gm, spec.width, spec.height)
}

fn push_bmff_box(out: &mut Vec<u8>, fourcc: &[u8; 4], payload: &[u8]) -> ImgResult<()> {
    let size = u32::try_from(payload.len().saturating_add(8))
        .map_err(|_| ImgError::overflow("avif_box_size", Some(payload.len() as u64), None))?;
    out.extend_from_slice(&size.to_be_bytes());
    out.extend_from_slice(fourcc);
    out.extend_from_slice(payload);
    Ok(())
}

fn build_bmff_box(fourcc: &[u8; 4], payload: &[u8]) -> ImgResult<Vec<u8>> {
    let mut out = Vec::with_capacity(8 + payload.len());
    push_bmff_box(&mut out, fourcc, payload)?;
    Ok(out)
}

fn build_full_box(
    fourcc: &[u8; 4],
    version: u8,
    flags: [u8; 3],
    payload: &[u8],
) -> ImgResult<Vec<u8>> {
    let size = u32::try_from(payload.len().saturating_add(12))
        .map_err(|_| ImgError::overflow("avif_box_size", Some(payload.len() as u64), None))?;
    let mut out = Vec::with_capacity(12 + payload.len());
    out.extend_from_slice(&size.to_be_bytes());
    out.extend_from_slice(fourcc);
    out.push(version);
    out.extend_from_slice(&flags);
    out.extend_from_slice(payload);
    Ok(out)
}

fn build_infe_v2(
    item_id: u16,
    flags: [u8; 3],
    item_type: &[u8; 4],
    content_type: Option<&[u8]>,
) -> ImgResult<Vec<u8>> {
    let mut body = Vec::with_capacity(16 + content_type.map_or(0, <[u8]>::len));
    body.push(2); // version 2
    body.extend_from_slice(&flags);
    body.extend_from_slice(&item_id.to_be_bytes());
    body.extend_from_slice(&0u16.to_be_bytes()); // protection index
    body.extend_from_slice(item_type);
    body.push(0); // empty item_name
    if let Some(ct) = content_type {
        body.extend_from_slice(ct);
        body.push(0);
    }
    build_bmff_box(b"infe", &body)
}

fn build_iref_entry_v0(typ: &[u8; 4], from_id: u16, to_ids: &[u16]) -> ImgResult<Vec<u8>> {
    let mut body = Vec::with_capacity(4 + to_ids.len() * 2);
    body.extend_from_slice(&from_id.to_be_bytes());
    body.extend_from_slice(&(to_ids.len() as u16).to_be_bytes());
    for &to in to_ids {
        body.extend_from_slice(&to.to_be_bytes());
    }
    build_bmff_box(typ, &body)
}

fn split_simple_boxes(buf: &[u8]) -> ImgResult<Vec<([u8; 4], usize, usize)>> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < buf.len() {
        if buf.len() - pos < 8 {
            return Err(ImgError::malformed(
                "truncated ISOBMFF box header during AVIF remux",
                Some(pos as u64),
            ));
        }
        let size =
            u32::from_be_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]]) as usize;
        let fourcc = [buf[pos + 4], buf[pos + 5], buf[pos + 6], buf[pos + 7]];
        if size < 8 || size > buf.len() - pos {
            return Err(ImgError::malformed(
                "invalid ISOBMFF box size during AVIF remux",
                Some(pos as u64),
            ));
        }
        out.push((fourcc, pos, pos + size));
        pos += size;
    }
    Ok(out)
}

/// Losslessly inject `colr prof` ICC and/or an unmodified AV1 [`GainMap`] (`auxl` + optional
/// `tmap` + optional XMP `mime`) into a freshly serialized `ravif` (`avif-serialize`) ISOBMFF
/// container, rewriting `iloc` v0 file offsets to match the new `mdat` start.
fn remux_avif_extras(
    src: &[u8],
    icc: Option<&[u8]>,
    gain_map: Option<&GainMap>,
    primary_w: u32,
    primary_h: u32,
) -> ImgResult<Vec<u8>> {
    let top = split_simple_boxes(src)?;
    let find = |list: &[([u8; 4], usize, usize)], tag: &[u8; 4]| {
        list.iter()
            .find(|(f, _, _)| f == tag)
            .map(|&(_, s, e)| (s, e))
    };
    let (ftyp_s, ftyp_e) =
        find(&top, b"ftyp").ok_or_else(|| ImgError::malformed("AVIF remux missing ftyp", None))?;
    let (meta_s, meta_e) =
        find(&top, b"meta").ok_or_else(|| ImgError::malformed("AVIF remux missing meta", None))?;
    let (mdat_s, mdat_e) =
        find(&top, b"mdat").ok_or_else(|| ImgError::malformed("AVIF remux missing mdat", None))?;
    if meta_e - meta_s < 12 {
        return Err(ImgError::malformed("AVIF remux truncated meta", None));
    }
    let meta_children_buf = &src[meta_s + 12..meta_e];
    let mboxes = split_simple_boxes(meta_children_buf)?;

    let (hdlr_s, hdlr_e) = find(&mboxes, b"hdlr")
        .ok_or_else(|| ImgError::malformed("AVIF remux missing hdlr", None))?;
    let (iinf_s, iinf_e) = find(&mboxes, b"iinf")
        .ok_or_else(|| ImgError::malformed("AVIF remux missing iinf", None))?;
    let (pitm_s, pitm_e) = find(&mboxes, b"pitm")
        .ok_or_else(|| ImgError::malformed("AVIF remux missing pitm", None))?;
    let (iloc_s, iloc_e) = find(&mboxes, b"iloc")
        .ok_or_else(|| ImgError::malformed("AVIF remux missing iloc", None))?;
    let (iprp_s, iprp_e) = find(&mboxes, b"iprp")
        .ok_or_else(|| ImgError::malformed("AVIF remux missing iprp", None))?;
    let iref_span = find(&mboxes, b"iref");

    let pitm_box = &meta_children_buf[pitm_s..pitm_e];
    if pitm_box.len() < 14 || pitm_box[8] != 0 {
        return Err(ImgError::malformed("AVIF remux expects pitm v0", None));
    }
    let primary_id = u16::from_be_bytes([pitm_box[12], pitm_box[13]]);

    // Parse iinf v0.
    let iinf_box = &meta_children_buf[iinf_s..iinf_e];
    if iinf_box.len() < 14 || iinf_box[8] != 0 {
        return Err(ImgError::malformed("AVIF remux expects iinf v0", None));
    }
    let mut iinf_count = u16::from_be_bytes([iinf_box[12], iinf_box[13]]);
    let mut iinf_entries = iinf_box[14..].to_vec();

    // Parse iloc v0 (offset_size=4, length_size=4, base_offset_size=0).
    let iloc_box = &meta_children_buf[iloc_s..iloc_e];
    if iloc_box.len() < 16 || iloc_box[8] != 0 || iloc_box[12] != 0x44 || iloc_box[13] != 0 {
        return Err(ImgError::malformed(
            "AVIF remux expects iloc v0 (4/4/0)",
            None,
        ));
    }
    let mut ic = SafeCursor::new(&iloc_box[14..]);
    let iloc_count = ic.read_u16_be()?;
    type IlocEntry = (u16, u16, Vec<(u32, u32)>);
    let mut existing_iloc: Vec<IlocEntry> = Vec::with_capacity(iloc_count as usize);
    let mut max_item_id = primary_id;
    for _ in 0..iloc_count {
        let id = ic.read_u16_be()?;
        max_item_id = max_item_id.max(id);
        let dref = ic.read_u16_be()?;
        let ext_count = ic.read_u16_be()?;
        let mut exts = Vec::with_capacity(ext_count as usize);
        for _ in 0..ext_count {
            exts.push((ic.read_u32_be()?, ic.read_u32_be()?));
        }
        existing_iloc.push((id, dref, exts));
    }

    // Parse iprp -> ipco + ipma v0 (flags=0).
    let iprp_body = &meta_children_buf[iprp_s + 8..iprp_e];
    let pboxes = split_simple_boxes(iprp_body)?;
    let (ipco_s, ipco_e) = find(&pboxes, b"ipco")
        .ok_or_else(|| ImgError::malformed("AVIF remux missing ipco", None))?;
    let (ipma_s, ipma_e) = find(&pboxes, b"ipma")
        .ok_or_else(|| ImgError::malformed("AVIF remux missing ipma", None))?;
    let mut ipco_body = iprp_body[ipco_s + 8..ipco_e].to_vec();
    let mut prop_count = split_simple_boxes(&ipco_body)?.len();

    let ipma_box = &iprp_body[ipma_s..ipma_e];
    if ipma_box.len() < 16 || ipma_box[8..12] != [0, 0, 0, 0] {
        return Err(ImgError::malformed(
            "AVIF remux expects ipma v0 flags 0",
            None,
        ));
    }
    let mut pc = SafeCursor::new(&ipma_box[12..]);
    let ipma_count = pc.read_u32_be()?;
    let mut ipma_entries: Vec<(u16, Vec<u8>)> = Vec::with_capacity(ipma_count as usize + 2);
    for _ in 0..ipma_count {
        let id = pc.read_u16_be()?;
        let ac = pc.read_u8()? as usize;
        ipma_entries.push((id, pc.read_bytes(ac)?.to_vec()));
    }

    let mut iref_entries = match iref_span {
        Some((s, e)) => {
            let b = &meta_children_buf[s..e];
            if b.len() < 12 || b[8] != 0 {
                return Err(ImgError::malformed("AVIF remux expects iref v0", None));
            }
            b[12..].to_vec()
        }
        None => Vec::new(),
    };

    let push_prop = |ipco: &mut Vec<u8>,
                     count: &mut usize,
                     fourcc: &[u8; 4],
                     payload: &[u8]|
     -> ImgResult<u8> {
        push_bmff_box(ipco, fourcc, payload)?;
        *count += 1;
        if *count > 127 {
            return Err(ImgError::overflow(
                "avif_ipma_prop_index",
                Some(*count as u64),
                None,
            ));
        }
        Ok(*count as u8)
    };

    if let Some(icc_bytes) = icc {
        let mut colr = Vec::with_capacity(4 + icc_bytes.len());
        colr.extend_from_slice(b"prof");
        colr.extend_from_slice(icc_bytes);
        let idx = push_prop(&mut ipco_body, &mut prop_count, b"colr", &colr)?;
        if let Some((_, props)) = ipma_entries.iter_mut().find(|(id, _)| *id == primary_id) {
            props.push(idx);
        } else {
            ipma_entries.push((primary_id, vec![idx]));
        }
    }

    let mut extra_mdat = Vec::new();
    let mut new_iloc: Vec<(u16, u32, u32)> = Vec::new();
    let mut next_id = max_item_id;

    if let Some(gm) = gain_map {
        if gm.image_data.is_empty() {
            return Err(ImgError::malformed(
                "AVIF gain-map image_data must be non-empty",
                None,
            ));
        }
        next_id = next_id
            .checked_add(1)
            .ok_or_else(|| ImgError::overflow("avif_item_id", None, None))?;
        let gm_id = next_id;
        iinf_entries.extend_from_slice(&build_infe_v2(gm_id, [0, 0, 1], b"av01", None)?);
        iinf_count = iinf_count
            .checked_add(1)
            .ok_or_else(|| ImgError::overflow("avif_iinf_count", None, None))?;

        let mut gm_props = Vec::with_capacity(3);
        if let (Some(gw), Some(gh)) = (gm.width, gm.height)
            && gw > 0
            && gh > 0
        {
            let mut ispe = Vec::with_capacity(12);
            ispe.extend_from_slice(&[0, 0, 0, 0]);
            ispe.extend_from_slice(&gw.to_be_bytes());
            ispe.extend_from_slice(&gh.to_be_bytes());
            gm_props.push(push_prop(&mut ipco_body, &mut prop_count, b"ispe", &ispe)?);
        }
        if let Some(ref av1c) = gm.av1c
            && av1c.len() >= 4
        {
            let idx = push_prop(&mut ipco_body, &mut prop_count, b"av1C", av1c)?;
            gm_props.push(idx | 0x80);
        }
        let mut auxc = Vec::with_capacity(5 + AVIF_GAIN_MAP_AUX_URN.len());
        auxc.extend_from_slice(&[0, 0, 0, 0]);
        auxc.extend_from_slice(AVIF_GAIN_MAP_AUX_URN.as_bytes());
        auxc.push(0);
        gm_props.push(push_prop(&mut ipco_body, &mut prop_count, b"auxC", &auxc)?);
        ipma_entries.push((gm_id, gm_props));
        iref_entries.extend_from_slice(&build_iref_entry_v0(b"auxl", gm_id, &[primary_id])?);

        let gm_rel = u32::try_from(extra_mdat.len())
            .map_err(|_| ImgError::overflow("avif_gm_offset", None, None))?;
        let gm_len = u32::try_from(gm.image_data.len())
            .map_err(|_| ImgError::overflow("avif_gm_len", None, None))?;
        extra_mdat.extend_from_slice(&gm.image_data);
        new_iloc.push((gm_id, gm_rel, gm_len));

        if let Some(ref iso) = gm.iso_21496 {
            next_id = next_id
                .checked_add(1)
                .ok_or_else(|| ImgError::overflow("avif_item_id", None, None))?;
            let tmap_id = next_id;
            iinf_entries.extend_from_slice(&build_infe_v2(tmap_id, [0, 0, 0], b"tmap", None)?);
            iinf_count = iinf_count
                .checked_add(1)
                .ok_or_else(|| ImgError::overflow("avif_iinf_count", None, None))?;
            let mut ispe = Vec::with_capacity(12);
            ispe.extend_from_slice(&[0, 0, 0, 0]);
            ispe.extend_from_slice(&primary_w.to_be_bytes());
            ispe.extend_from_slice(&primary_h.to_be_bytes());
            let ispe_idx = push_prop(&mut ipco_body, &mut prop_count, b"ispe", &ispe)?;
            ipma_entries.push((tmap_id, vec![ispe_idx]));
            iref_entries.extend_from_slice(&build_iref_entry_v0(
                b"dimg",
                tmap_id,
                &[primary_id, gm_id],
            )?);
            let t_rel = u32::try_from(extra_mdat.len())
                .map_err(|_| ImgError::overflow("avif_tmap_offset", None, None))?;
            let t_len = u32::try_from(iso.len().saturating_add(1))
                .map_err(|_| ImgError::overflow("avif_tmap_len", None, None))?;
            extra_mdat.push(0); // tmap version 0
            extra_mdat.extend_from_slice(iso);
            new_iloc.push((tmap_id, t_rel, t_len));
        }

        if let Some(ref xmp) = gm.xmp
            && !xmp.is_empty()
        {
            next_id = next_id
                .checked_add(1)
                .ok_or_else(|| ImgError::overflow("avif_item_id", None, None))?;
            let xmp_id = next_id;
            iinf_entries.extend_from_slice(&build_infe_v2(
                xmp_id,
                [0, 0, 0],
                b"mime",
                Some(b"application/rdf+xml"),
            )?);
            iinf_count = iinf_count
                .checked_add(1)
                .ok_or_else(|| ImgError::overflow("avif_iinf_count", None, None))?;
            iref_entries.extend_from_slice(&build_iref_entry_v0(b"cdsc", xmp_id, &[gm_id])?);
            let x_rel = u32::try_from(extra_mdat.len())
                .map_err(|_| ImgError::overflow("avif_xmp_offset", None, None))?;
            let x_len = u32::try_from(xmp.len())
                .map_err(|_| ImgError::overflow("avif_xmp_len", None, None))?;
            extra_mdat.extend_from_slice(xmp);
            new_iloc.push((xmp_id, x_rel, x_len));
        }
    }

    // Serialize updated iinf, iprp, iref.
    let mut iinf_payload = Vec::with_capacity(6 + iinf_entries.len());
    iinf_payload.extend_from_slice(&[0, 0, 0, 0]);
    iinf_payload.extend_from_slice(&iinf_count.to_be_bytes());
    iinf_payload.extend_from_slice(&iinf_entries);
    let new_iinf = build_bmff_box(b"iinf", &iinf_payload)?;

    let mut ipma_payload = Vec::with_capacity(32);
    ipma_payload.extend_from_slice(&[0, 0, 0, 0]);
    ipma_payload.extend_from_slice(&(ipma_entries.len() as u32).to_be_bytes());
    for (id, props) in &ipma_entries {
        ipma_payload.extend_from_slice(&id.to_be_bytes());
        ipma_payload.push(props.len() as u8);
        ipma_payload.extend_from_slice(props);
    }
    let mut iprp_payload = Vec::with_capacity(16 + ipco_body.len() + ipma_payload.len());
    push_bmff_box(&mut iprp_payload, b"ipco", &ipco_body)?;
    push_bmff_box(&mut iprp_payload, b"ipma", &ipma_payload)?;
    let new_iprp = build_bmff_box(b"iprp", &iprp_payload)?;

    let new_iref = if !iref_entries.is_empty() || iref_span.is_some() {
        let mut p = Vec::with_capacity(4 + iref_entries.len());
        p.extend_from_slice(&[0, 0, 0, 0]);
        p.extend_from_slice(&iref_entries);
        build_bmff_box(b"iref", &p)?
    } else {
        Vec::new()
    };

    let total_iloc_items = u16::try_from(existing_iloc.len() + new_iloc.len())
        .map_err(|_| ImgError::overflow("avif_iloc_count", None, None))?;
    let existing_iloc_bytes: usize = existing_iloc
        .iter()
        .map(|(_, _, exts)| 6 + exts.len() * 8)
        .sum();
    let new_iloc_box_len = 16 + existing_iloc_bytes + new_iloc.len() * 14;

    let ftyp_box = &src[ftyp_s..ftyp_e];
    let hdlr_box = &meta_children_buf[hdlr_s..hdlr_e];
    let new_meta_len = 12
        + hdlr_box.len()
        + new_iinf.len()
        + pitm_box.len()
        + new_iloc_box_len
        + new_iprp.len()
        + new_iref.len();

    let old_mdat_start = (mdat_s + 8) as u64;
    let old_mdat_payload = &src[mdat_s + 8..mdat_e];
    let new_mdat_start = (ftyp_box.len() as u64)
        .checked_add(new_meta_len as u64)
        .and_then(|v| v.checked_add(8))
        .ok_or_else(|| ImgError::overflow("avif_mdat_start", None, None))?;
    let extra_base = new_mdat_start
        .checked_add(old_mdat_payload.len() as u64)
        .ok_or_else(|| ImgError::overflow("avif_extra_mdat_base", None, None))?;
    let new_mdat_box_len = u32::try_from(
        8u64.saturating_add(old_mdat_payload.len() as u64)
            .saturating_add(extra_mdat.len() as u64),
    )
    .map_err(|_| ImgError::overflow("avif_mdat_size", None, None))?;

    let mut iloc_payload = Vec::with_capacity(new_iloc_box_len - 8);
    iloc_payload.extend_from_slice(&[0, 0, 0, 0, 0x44, 0x00]);
    iloc_payload.extend_from_slice(&total_iloc_items.to_be_bytes());
    for (id, dref, exts) in &existing_iloc {
        iloc_payload.extend_from_slice(&id.to_be_bytes());
        iloc_payload.extend_from_slice(&dref.to_be_bytes());
        iloc_payload.extend_from_slice(&(exts.len() as u16).to_be_bytes());
        for &(off, len) in exts {
            let rel = u64::from(off).checked_sub(old_mdat_start).ok_or_else(|| {
                ImgError::malformed("AVIF remux iloc extent precedes mdat", Some(u64::from(off)))
            })?;
            let shifted = u32::try_from(new_mdat_start + rel)
                .map_err(|_| ImgError::overflow("avif_iloc_offset", None, None))?;
            iloc_payload.extend_from_slice(&shifted.to_be_bytes());
            iloc_payload.extend_from_slice(&len.to_be_bytes());
        }
    }
    for &(id, rel, len) in &new_iloc {
        iloc_payload.extend_from_slice(&id.to_be_bytes());
        iloc_payload.extend_from_slice(&0u16.to_be_bytes());
        iloc_payload.extend_from_slice(&1u16.to_be_bytes());
        let off = u32::try_from(extra_base + u64::from(rel))
            .map_err(|_| ImgError::overflow("avif_iloc_offset", None, None))?;
        iloc_payload.extend_from_slice(&off.to_be_bytes());
        iloc_payload.extend_from_slice(&len.to_be_bytes());
    }
    let new_iloc_box = build_bmff_box(b"iloc", &iloc_payload)?;

    let new_meta_size = u32::try_from(new_meta_len)
        .map_err(|_| ImgError::overflow("avif_meta_size", None, None))?;
    let total_len = ftyp_box.len() + new_meta_len + new_mdat_box_len as usize;
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(ftyp_box);
    out.extend_from_slice(&new_meta_size.to_be_bytes());
    out.extend_from_slice(b"meta");
    out.extend_from_slice(&[0, 0, 0, 0]);
    out.extend_from_slice(hdlr_box);
    out.extend_from_slice(&new_iinf);
    out.extend_from_slice(pitm_box);
    out.extend_from_slice(&new_iloc_box);
    out.extend_from_slice(&new_iprp);
    out.extend_from_slice(&new_iref);
    out.extend_from_slice(&new_mdat_box_len.to_be_bytes());
    out.extend_from_slice(b"mdat");
    out.extend_from_slice(old_mdat_payload);
    out.extend_from_slice(&extra_mdat);
    Ok(out)
}

fn validate_avif_encode_options(opts: AvifEncodeOptions) -> ImgResult<()> {
    if !opts.quality.is_finite() || !(1.0..=100.0).contains(&opts.quality) {
        return Err(ImgError::malformed(
            format!(
                "AVIF quality {} must be finite in 1.0..=100.0",
                opts.quality
            ),
            None,
        ));
    }
    if !opts.alpha_quality.is_finite() || !(1.0..=100.0).contains(&opts.alpha_quality) {
        return Err(ImgError::malformed(
            format!(
                "AVIF alpha_quality {} must be finite in 1.0..=100.0",
                opts.alpha_quality
            ),
            None,
        ));
    }
    if !(1..=10).contains(&opts.speed) {
        return Err(ImgError::malformed_bounds(
            "AVIF speed must be in 1..=10",
            None,
            10,
            u64::from(opts.speed),
        ));
    }
    Ok(())
}

#[derive(Clone, PartialEq, Eq)]
struct EncodedSampleDesc {
    av1c: Vec<u8>,
    nclx: Option<NclxColor>,
}

struct EncodedFrameParts {
    color_obu: Vec<u8>,
    color_desc: EncodedSampleDesc,
    alpha: Option<(Vec<u8>, EncodedSampleDesc)>,
    delay_ms: u32,
}

struct EncodedTrackPlan<'a> {
    track_id: u32,
    width: u16,
    height: u16,
    is_alpha: bool,
    descs: &'a [EncodedSampleDesc],
    icc: Option<&'a [u8]>,
    sample_sizes: &'a [u32],
    sample_descs: &'a [u32],
    delays: &'a [u32],
    media_duration: u64,
    movie_duration: u64,
    elst_box: Option<&'a [u8]>,
    data_offset: u32,
}

fn default_avif_sequence_options(sequence: &ImageSequence) -> AvifEncodeOptions {
    let mut opts = AvifEncodeOptions::default();
    if sequence
        .frames
        .iter()
        .any(|f| f.image.spec.format.sample_type == SampleType::U16)
    {
        opts.bit_depth = AvifBitDepth::Ten;
    }
    opts
}

/// Encode an [`ImageSequence`] as an all-intra animated AVIF (`avis`/`msf1`) container using
/// default [`AvifEncodeOptions`] (8-bit for `U8`, 10-bit when any frame is `U16`) and
/// [`ResourceBudget::default()`].
pub fn encode_avif_frames(sequence: &ImageSequence) -> ImgResult<Vec<u8>> {
    encode_avif_frames_inner(
        sequence,
        default_avif_sequence_options(sequence),
        &ResourceBudget::default(),
    )
}

/// Encode an [`ImageSequence`] as an all-intra animated AVIF (`avis`/`msf1`) container using
/// `opts` and [`ResourceBudget::default()`].
pub fn encode_avif_frames_with_options(
    sequence: &ImageSequence,
    opts: AvifEncodeOptions,
) -> ImgResult<Vec<u8>> {
    encode_avif_frames_inner(sequence, opts, &ResourceBudget::default())
}

pub(crate) fn encode_avif_frames_with_budget(
    sequence: &ImageSequence,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>> {
    encode_avif_frames_inner(sequence, default_avif_sequence_options(sequence), budget)
}

fn extract_still_av1_parts(
    still: &[u8],
    delay_ms: u32,
    budget: &ResourceBudget,
) -> ImgResult<EncodedFrameParts> {
    let meta = parse_avif_container(still, budget)?;
    let pitm = meta
        .primary_item_id
        .ok_or_else(|| ImgError::malformed("encoded AVIF frame missing pitm", None))?;
    let c_props = resolve_item_props(&meta, pitm)?;
    let c_av1c = c_props
        .av1c
        .ok_or_else(|| ImgError::malformed("encoded AVIF frame missing av1C", None))?
        .to_vec();
    let color_obu = read_item_data(still, &meta, pitm, budget)?.into_owned();
    let alpha = if let Some(aid) = find_alpha_item(&meta, pitm)? {
        let a_props = resolve_item_props(&meta, aid)?;
        let a_av1c = a_props
            .av1c
            .ok_or_else(|| ImgError::malformed("encoded AVIF alpha frame missing av1C", None))?
            .to_vec();
        let a_obu = read_item_data(still, &meta, aid, budget)?.into_owned();
        Some((
            a_obu,
            EncodedSampleDesc {
                av1c: a_av1c,
                nclx: a_props.nclx,
            },
        ))
    } else {
        None
    };
    Ok(EncodedFrameParts {
        color_obu,
        color_desc: EncodedSampleDesc {
            av1c: c_av1c,
            nclx: c_props.nclx,
        },
        alpha,
        delay_ms,
    })
}

fn encode_opaque_alpha_sample(
    width: usize,
    height: usize,
    bit_depth: AvifBitDepth,
    budget: &ResourceBudget,
) -> ImgResult<(Vec<u8>, EncodedSampleDesc)> {
    let px_count = width * height;
    let map_err = |e: ravif::Error| ImgError::malformed(format!("AVIF encode failed: {e}"), None);
    let enc = Encoder::new()
        .with_quality(50.0)
        .with_alpha_quality(100.0)
        .with_speed(10)
        .with_num_threads(Some(1));
    let still = match bit_depth {
        AvifBitDepth::Eight => {
            enc.with_bit_depth(RavifBitDepth::Eight)
                .encode_raw_planes_8_bit(
                    width,
                    height,
                    std::iter::repeat_n([0u8, 0, 0], px_count),
                    Some(std::iter::repeat_n(255u8, px_count)),
                    PixelRange::Full,
                    MatrixCoefficients::Identity,
                )
                .map_err(map_err)?
                .avif_file
        }
        AvifBitDepth::Ten => {
            enc.with_bit_depth(RavifBitDepth::Ten)
                .encode_raw_planes_10_bit(
                    width,
                    height,
                    std::iter::repeat_n([0u16, 0, 0], px_count),
                    Some(std::iter::repeat_n(1023u16, px_count)),
                    PixelRange::Full,
                    MatrixCoefficients::Identity,
                )
                .map_err(map_err)?
                .avif_file
        }
    };
    let parts = extract_still_av1_parts(&still, 0, budget)?;
    parts
        .alpha
        .ok_or_else(|| ImgError::malformed("encoded opaque AVIF alpha item missing", None))
}

fn build_colr_nclx(n: NclxColor) -> ImgResult<Vec<u8>> {
    let mut body = Vec::with_capacity(11);
    body.extend_from_slice(b"nclx");
    body.extend_from_slice(&n.primaries.to_be_bytes());
    body.extend_from_slice(&n.transfer.to_be_bytes());
    body.extend_from_slice(&n.matrix.to_be_bytes());
    body.push(if n.full_range { 0x80 } else { 0x00 });
    build_bmff_box(b"colr", &body)
}

fn build_colr_prof(icc: &[u8]) -> ImgResult<Vec<u8>> {
    let mut body = Vec::with_capacity(4 + icc.len());
    body.extend_from_slice(b"prof");
    body.extend_from_slice(icc);
    build_bmff_box(b"colr", &body)
}

fn build_hdlr(handler: &[u8; 4]) -> ImgResult<Vec<u8>> {
    let mut body = [0u8; 21];
    body[4..8].copy_from_slice(handler);
    build_full_box(b"hdlr", 0, [0, 0, 0], &body)
}

fn build_elst_and_duration(
    loop_count: LoopCount,
    media_duration: u64,
    budget: &ResourceBudget,
) -> ImgResult<(Option<Vec<u8>>, u64)> {
    let (repeat_flag, entry_count, seg_dur, movie_dur) = match loop_count {
        // ISO/IEC 14496-12 §§8.2.2.3/8.3.2.3/8.6.6.3: repeat a single-pass
        // edit segment against an all-1s indeterminate v1 mvhd/tkhd duration.
        LoopCount::Infinite if media_duration > 0 => (1u8, 1u32, media_duration, u64::MAX),
        LoopCount::Infinite => return Ok((None, 0u64)),
        LoopCount::Finite(1) => (0u8, 1u32, media_duration, media_duration),
        LoopCount::Finite(n) if media_duration > 0 => {
            let total = media_duration
                .checked_mul(u64::from(n))
                .filter(|&d| !is_indefinite_bmff_duration(1, d))
                .ok_or_else(|| {
                    ImgError::overflow(
                        "avis_movie_duration",
                        Some(media_duration),
                        Some(u64::from(n)),
                    )
                })?;
            (1u8, 1u32, media_duration, total)
        }
        LoopCount::Finite(n) if n <= MAX_ZERO_DURATION_ELST_LOOPS => {
            budget.check_ifd_entries(n)?;
            (0u8, n, 0u64, 0u64)
        }
        LoopCount::Finite(n) => {
            return Err(ImgError::unsupported(
                format!(
                    "animated AVIF cannot encode LoopCount::Finite({n}) with zero total duration (max {MAX_ZERO_DURATION_ELST_LOOPS})"
                ),
                None,
            ));
        }
    };
    let mut body = Vec::with_capacity(4 + (entry_count as usize) * 20);
    body.extend_from_slice(&entry_count.to_be_bytes());
    for _ in 0..entry_count {
        body.extend_from_slice(&seg_dur.to_be_bytes());
        body.extend_from_slice(&0i64.to_be_bytes());
        body.extend_from_slice(&1i16.to_be_bytes());
        body.extend_from_slice(&0i16.to_be_bytes());
    }
    Ok((
        Some(build_full_box(b"elst", 1, [0, 0, repeat_flag], &body)?),
        movie_dur,
    ))
}

struct AvisPrimaryMeta<'a> {
    width: u32,
    height: u32,
    bit_depth: u8,
    color_desc: &'a EncodedSampleDesc,
    color_extent: (u32, u32),
    alpha: Option<(&'a EncodedSampleDesc, (u32, u32))>,
    icc: Option<&'a [u8]>,
}

fn build_avis_meta(p: &AvisPrimaryMeta<'_>) -> ImgResult<Vec<u8>> {
    let mut meta = Vec::new();
    meta.extend_from_slice(&build_hdlr(b"pict")?);
    meta.extend_from_slice(&build_full_box(b"pitm", 0, [0, 0, 0], &1u16.to_be_bytes())?);

    let item_count: u16 = if p.alpha.is_some() { 2 } else { 1 };
    let mut iinf = Vec::new();
    iinf.extend_from_slice(&item_count.to_be_bytes());
    iinf.extend_from_slice(&build_infe_v2(1, [0, 0, 0], b"av01", None)?);
    if p.alpha.is_some() {
        iinf.extend_from_slice(&build_infe_v2(2, [0, 0, 1], b"av01", None)?);
    }
    meta.extend_from_slice(&build_full_box(b"iinf", 0, [0, 0, 0], &iinf)?);

    if p.alpha.is_some() {
        let auxl = build_iref_entry_v0(b"auxl", 2, &[1])?;
        meta.extend_from_slice(&build_full_box(b"iref", 0, [0, 0, 0], &auxl)?);
    }

    let mut ipco = Vec::new();
    let mut next_idx = 1u8;
    let mut push_prop = |bx: Vec<u8>| -> u8 {
        let idx = next_idx;
        next_idx += 1;
        ipco.extend_from_slice(&bx);
        idx
    };
    let mut ispe_body = [0u8; 8];
    ispe_body[0..4].copy_from_slice(&p.width.to_be_bytes());
    ispe_body[4..8].copy_from_slice(&p.height.to_be_bytes());
    let ispe_idx = push_prop(build_full_box(b"ispe", 0, [0, 0, 0], &ispe_body)?);
    let c_pixi_idx = push_prop(build_full_box(
        b"pixi",
        0,
        [0, 0, 0],
        &[3, p.bit_depth, p.bit_depth, p.bit_depth],
    )?);
    let c_av1c_idx = push_prop(build_bmff_box(b"av1C", &p.color_desc.av1c)?);
    let mut c_assocs = vec![ispe_idx, c_pixi_idx, 0x80 | c_av1c_idx];
    if let Some(nclx) = p.color_desc.nclx {
        c_assocs.push(push_prop(build_colr_nclx(nclx)?));
    }
    if let Some(icc) = p.icc {
        c_assocs.push(push_prop(build_colr_prof(icc)?));
    }
    let a_assocs = if let Some((a_desc, _)) = p.alpha {
        let a_pixi_idx = push_prop(build_full_box(b"pixi", 0, [0, 0, 0], &[1, p.bit_depth])?);
        let a_av1c_idx = push_prop(build_bmff_box(b"av1C", &a_desc.av1c)?);
        let mut auxc = Vec::with_capacity(ALPHA_URN_CICP.len() + 1);
        auxc.extend_from_slice(ALPHA_URN_CICP.as_bytes());
        auxc.push(0);
        let auxc_idx = push_prop(build_full_box(b"auxC", 0, [0, 0, 0], &auxc)?);
        Some(vec![
            ispe_idx,
            a_pixi_idx,
            0x80 | a_av1c_idx,
            0x80 | auxc_idx,
        ])
    } else {
        None
    };

    let mut ipma = Vec::new();
    ipma.extend_from_slice(&u32::from(item_count).to_be_bytes());
    ipma.extend_from_slice(&1u16.to_be_bytes());
    ipma.push(c_assocs.len() as u8);
    ipma.extend_from_slice(&c_assocs);
    if let Some(aa) = a_assocs {
        ipma.extend_from_slice(&2u16.to_be_bytes());
        ipma.push(aa.len() as u8);
        ipma.extend_from_slice(&aa);
    }
    let mut iprp = build_bmff_box(b"ipco", &ipco)?;
    iprp.extend_from_slice(&build_full_box(b"ipma", 0, [0, 0, 0], &ipma)?);
    meta.extend_from_slice(&build_bmff_box(b"iprp", &iprp)?);

    let mut iloc = Vec::with_capacity(4 + usize::from(item_count) * 14);
    iloc.extend_from_slice(&[0x44, 0x00]);
    iloc.extend_from_slice(&item_count.to_be_bytes());
    for (id, (off, len)) in
        std::iter::once((1u16, p.color_extent)).chain(p.alpha.map(|(_, ext)| (2u16, ext)))
    {
        iloc.extend_from_slice(&id.to_be_bytes());
        iloc.extend_from_slice(&0u16.to_be_bytes());
        iloc.extend_from_slice(&1u16.to_be_bytes());
        iloc.extend_from_slice(&off.to_be_bytes());
        iloc.extend_from_slice(&len.to_be_bytes());
    }
    meta.extend_from_slice(&build_full_box(b"iloc", 0, [0, 0, 0], &iloc)?);
    build_full_box(b"meta", 0, [0, 0, 0], &meta)
}

fn build_avis_trak(plan: &EncodedTrackPlan<'_>) -> ImgResult<Vec<u8>> {
    let mut tkhd = Vec::with_capacity(92);
    tkhd.extend_from_slice(&[0u8; 16]);
    tkhd.extend_from_slice(&plan.track_id.to_be_bytes());
    tkhd.extend_from_slice(&0u32.to_be_bytes());
    tkhd.extend_from_slice(&plan.movie_duration.to_be_bytes());
    tkhd.extend_from_slice(&[0u8; 16]);
    tkhd.extend_from_slice(&ISOBMFF_IDENTITY_MATRIX);
    tkhd.extend_from_slice(&(u32::from(plan.width) << 16).to_be_bytes());
    tkhd.extend_from_slice(&(u32::from(plan.height) << 16).to_be_bytes());

    let mut trak = build_full_box(b"tkhd", 1, [0, 0, 1], &tkhd)?;
    if plan.is_alpha {
        let auxl = build_bmff_box(b"auxl", &1u32.to_be_bytes())?;
        trak.extend_from_slice(&build_bmff_box(b"tref", &auxl)?);
    }
    if let Some(elst) = plan.elst_box {
        trak.extend_from_slice(&build_bmff_box(b"edts", elst)?);
    }

    let mut mdhd = Vec::with_capacity(32);
    mdhd.extend_from_slice(&[0u8; 16]);
    mdhd.extend_from_slice(&AVIS_TIMESCALE_MS.to_be_bytes());
    mdhd.extend_from_slice(&plan.media_duration.to_be_bytes());
    mdhd.extend_from_slice(&0x55c4u16.to_be_bytes()); // `und`
    mdhd.extend_from_slice(&0u16.to_be_bytes());

    let ccst = build_full_box(b"ccst", 0, [0, 0, 0], &[0xC0, 0, 0, 0])?;
    let mut stsd = Vec::new();
    stsd.extend_from_slice(&(plan.descs.len() as u32).to_be_bytes());
    for desc in plan.descs {
        let mut vse = vec![0u8; 78];
        vse[6..8].copy_from_slice(&1u16.to_be_bytes());
        vse[24..26].copy_from_slice(&plan.width.to_be_bytes());
        vse[26..28].copy_from_slice(&plan.height.to_be_bytes());
        vse[28..32].copy_from_slice(&0x0048_0000u32.to_be_bytes());
        vse[32..36].copy_from_slice(&0x0048_0000u32.to_be_bytes());
        vse[40..42].copy_from_slice(&1u16.to_be_bytes());
        vse[74..76].copy_from_slice(&0x0018u16.to_be_bytes());
        vse[76..78].copy_from_slice(&0xffffu16.to_be_bytes());
        push_bmff_box(&mut vse, b"av1C", &desc.av1c)?;
        if let Some(nclx) = desc.nclx {
            vse.extend_from_slice(&build_colr_nclx(nclx)?);
        }
        if let Some(icc) = plan.icc {
            vse.extend_from_slice(&build_colr_prof(icc)?);
        }
        if plan.is_alpha {
            let mut auxi = Vec::with_capacity(ALPHA_URN_CICP.len() + 1);
            auxi.extend_from_slice(ALPHA_URN_CICP.as_bytes());
            auxi.push(0);
            vse.extend_from_slice(&build_full_box(b"auxi", 0, [0, 0, 0], &auxi)?);
        }
        vse.extend_from_slice(&ccst);
        push_bmff_box(&mut stsd, b"av01", &vse)?;
    }

    let mut stts_runs: Vec<(u32, u32)> = Vec::new();
    for &d in plan.delays {
        if let Some(last) = stts_runs.last_mut()
            && last.1 == d
        {
            last.0 += 1;
        } else {
            stts_runs.push((1, d));
        }
    }
    let mut stts = Vec::with_capacity(4 + stts_runs.len() * 8);
    stts.extend_from_slice(&(stts_runs.len() as u32).to_be_bytes());
    for (cnt, delta) in stts_runs {
        stts.extend_from_slice(&cnt.to_be_bytes());
        stts.extend_from_slice(&delta.to_be_bytes());
    }

    // Group contiguous samples sharing a sample description into one chunk each.
    let mut stsc_runs: Vec<(u32, u32, u32)> = Vec::new();
    let mut chunk_offsets: Vec<u32> = Vec::new();
    let mut rel_off = 0u32;
    for (&sz, &desc_idx) in plan.sample_sizes.iter().zip(plan.sample_descs.iter()) {
        if let Some(last) = stsc_runs.last_mut()
            && last.2 == desc_idx
        {
            last.1 += 1;
        } else {
            let chunk_num = (chunk_offsets.len() + 1) as u32;
            let abs_off = plan.data_offset.checked_add(rel_off).ok_or_else(|| {
                ImgError::overflow(
                    "avis_chunk_offset",
                    Some(u64::from(plan.data_offset)),
                    Some(u64::from(rel_off)),
                )
            })?;
            chunk_offsets.push(abs_off);
            stsc_runs.push((chunk_num, 1, desc_idx));
        }
        rel_off = rel_off.checked_add(sz).ok_or_else(|| {
            ImgError::overflow(
                "avis_track_bytes",
                Some(u64::from(rel_off)),
                Some(u64::from(sz)),
            )
        })?;
    }
    let mut stsc = Vec::with_capacity(4 + stsc_runs.len() * 12);
    stsc.extend_from_slice(&(stsc_runs.len() as u32).to_be_bytes());
    for (fc, spc, sdi) in stsc_runs {
        stsc.extend_from_slice(&fc.to_be_bytes());
        stsc.extend_from_slice(&spc.to_be_bytes());
        stsc.extend_from_slice(&sdi.to_be_bytes());
    }

    let mut stsz = Vec::with_capacity(8 + plan.sample_sizes.len() * 4);
    stsz.extend_from_slice(&0u32.to_be_bytes());
    stsz.extend_from_slice(&(plan.sample_sizes.len() as u32).to_be_bytes());
    for &sz in plan.sample_sizes {
        stsz.extend_from_slice(&sz.to_be_bytes());
    }

    let mut stco = Vec::with_capacity(4 + chunk_offsets.len() * 4);
    stco.extend_from_slice(&(chunk_offsets.len() as u32).to_be_bytes());
    for off in chunk_offsets {
        stco.extend_from_slice(&off.to_be_bytes());
    }

    let mut stbl = build_full_box(b"stsd", 0, [0, 0, 0], &stsd)?;
    stbl.extend_from_slice(&build_full_box(b"stts", 0, [0, 0, 0], &stts)?);
    stbl.extend_from_slice(&build_full_box(b"stsc", 0, [0, 0, 0], &stsc)?);
    stbl.extend_from_slice(&build_full_box(b"stsz", 0, [0, 0, 0], &stsz)?);
    stbl.extend_from_slice(&build_full_box(b"stco", 0, [0, 0, 0], &stco)?);

    let url = build_full_box(b"url ", 0, [0, 0, 1], &[])?;
    let mut dref_body = Vec::with_capacity(4 + url.len());
    dref_body.extend_from_slice(&1u32.to_be_bytes());
    dref_body.extend_from_slice(&url);
    let dinf = build_bmff_box(b"dinf", &build_full_box(b"dref", 0, [0, 0, 0], &dref_body)?)?;

    let mut minf = if plan.is_alpha {
        build_full_box(b"nmhd", 0, [0, 0, 0], &[])?
    } else {
        build_full_box(b"vmhd", 0, [0, 0, 1], &[0u8; 8])?
    };
    minf.extend_from_slice(&dinf);
    minf.extend_from_slice(&build_bmff_box(b"stbl", &stbl)?);

    let mut mdia = build_full_box(b"mdhd", 1, [0, 0, 0], &mdhd)?;
    mdia.extend_from_slice(&build_hdlr(if plan.is_alpha { b"auxv" } else { b"pict" })?);
    mdia.extend_from_slice(&build_bmff_box(b"minf", &minf)?);
    trak.extend_from_slice(&build_bmff_box(b"mdia", &mdia)?);
    build_bmff_box(b"trak", &trak)
}

fn build_avis_moov(
    movie_duration: u64,
    color_plan: &EncodedTrackPlan<'_>,
    alpha_plan: Option<&EncodedTrackPlan<'_>>,
) -> ImgResult<Vec<u8>> {
    let mut mvhd = Vec::with_capacity(108);
    mvhd.extend_from_slice(&[0u8; 16]);
    mvhd.extend_from_slice(&AVIS_TIMESCALE_MS.to_be_bytes());
    mvhd.extend_from_slice(&movie_duration.to_be_bytes());
    mvhd.extend_from_slice(&0x0001_0000u32.to_be_bytes());
    mvhd.extend_from_slice(&[0u8; 12]);
    mvhd.extend_from_slice(&ISOBMFF_IDENTITY_MATRIX);
    mvhd.extend_from_slice(&[0u8; 24]);
    let next_id: u32 = if alpha_plan.is_some() { 3 } else { 2 };
    mvhd.extend_from_slice(&next_id.to_be_bytes());

    let mut moov = build_full_box(b"mvhd", 1, [0, 0, 0], &mvhd)?;
    moov.extend_from_slice(&build_avis_trak(color_plan)?);
    if let Some(ap) = alpha_plan {
        moov.extend_from_slice(&build_avis_trak(ap)?);
    }
    build_bmff_box(b"moov", &moov)
}

fn intern_sample_desc(descs: &mut Vec<EncodedSampleDesc>, desc: &EncodedSampleDesc) -> u32 {
    if let Some(pos) = descs.iter().position(|d| d == desc) {
        (pos + 1) as u32
    } else {
        descs.push(desc.clone());
        descs.len() as u32
    }
}

fn encode_avif_frames_inner(
    sequence: &ImageSequence,
    opts: AvifEncodeOptions,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>> {
    validate_encode_sequence(sequence, budget)?;
    validate_avif_encode_options(opts)?;
    let (Ok(w16), Ok(h16)) = (
        u16::try_from(sequence.width),
        u16::try_from(sequence.height),
    ) else {
        return Err(ImgError::unsupported(
            format!(
                "animated AVIF dimensions {}x{} exceed 65535",
                sequence.width, sequence.height
            ),
            None,
        ));
    };

    let mut media_duration = 0u64;
    for (idx, frame) in sequence.frames.iter().enumerate() {
        let spec = &frame.image.spec;
        if frame.x_offset != 0
            || frame.y_offset != 0
            || spec.width != sequence.width
            || spec.height != sequence.height
        {
            return Err(ImgError::unsupported(
                format!(
                    "animated AVIF encoder requires full-canvas frames at offset (0, 0) (frame {idx})"
                ),
                None,
            ));
        }
        if spec.format.is_planar
            || !matches!(spec.format.sample_type, SampleType::U8 | SampleType::U16)
            || !matches!(
                spec.format.layout,
                ChannelLayout::Gray
                    | ChannelLayout::GrayAlpha
                    | ChannelLayout::Rgb
                    | ChannelLayout::Rgba
            )
        {
            return Err(ImgError::unsupported(
                format!(
                    "animated AVIF encoder does not support frame {idx} format {:?}",
                    spec.format
                ),
                None,
            ));
        }
        media_duration = media_duration
            .checked_add(u64::from(frame.delay_ms))
            .ok_or_else(|| {
                ImgError::overflow(
                    "avis_media_duration",
                    Some(media_duration),
                    Some(u64::from(frame.delay_ms)),
                )
            })?;
    }

    let (elst_box, movie_duration) =
        build_elst_and_duration(sequence.loop_count, media_duration, budget)?;
    let icc = sequence.frames[0]
        .image
        .spec
        .color
        .icc_profile
        .as_deref()
        .filter(|b| !b.is_empty());
    if let Some(icc_bytes) = icc {
        budget.check_metadata_bytes(icc_bytes.len() as u64)?;
    }

    let mut encoded = Vec::with_capacity(sequence.frames.len());
    let mut mdat_bytes = 0u64;
    for frame in &sequence.frames {
        let bare_spec = ImageSpec::new(
            frame.image.spec.width,
            frame.image.spec.height,
            frame.image.spec.format,
        )?;
        let still = encode_avif_with_options(&bare_spec, &frame.image.data, opts)?;
        let parts = extract_still_av1_parts(&still, frame.delay_ms, budget)?;
        let frame_bytes = (parts.color_obu.len() as u64)
            .saturating_add(parts.alpha.as_ref().map_or(0, |(a, _)| a.len() as u64));
        mdat_bytes = mdat_bytes.checked_add(frame_bytes).ok_or_else(|| {
            ImgError::overflow("avis_mdat_bytes", Some(mdat_bytes), Some(frame_bytes))
        })?;
        budget.check_alloc_bytes(mdat_bytes)?;
        encoded.push(parts);
    }

    let has_alpha = encoded.iter().any(|f| f.alpha.is_some());
    if has_alpha && encoded.iter().any(|f| f.alpha.is_none()) {
        let opaque = encode_opaque_alpha_sample(
            sequence.width as usize,
            sequence.height as usize,
            opts.bit_depth,
            budget,
        )?;
        for f in &mut encoded {
            if f.alpha.is_none() {
                mdat_bytes = mdat_bytes
                    .checked_add(opaque.0.len() as u64)
                    .ok_or_else(|| {
                        ImgError::overflow(
                            "avis_mdat_bytes",
                            Some(mdat_bytes),
                            Some(opaque.0.len() as u64),
                        )
                    })?;
                budget.check_alloc_bytes(mdat_bytes)?;
                f.alpha = Some(opaque.clone());
            }
        }
    }

    let mut color_descs = Vec::new();
    let mut color_sizes = Vec::with_capacity(encoded.len());
    let mut color_desc_ids = Vec::with_capacity(encoded.len());
    let mut delays = Vec::with_capacity(encoded.len());
    let mut color_total = 0u32;
    let mut alpha_descs = Vec::new();
    let mut alpha_sizes = Vec::new();
    let mut alpha_desc_ids = Vec::new();
    if has_alpha {
        alpha_sizes.reserve(encoded.len());
        alpha_desc_ids.reserve(encoded.len());
    }
    for f in &encoded {
        let csz = u32::try_from(f.color_obu.len()).map_err(|_| {
            ImgError::overflow("avis_sample_size", Some(f.color_obu.len() as u64), None)
        })?;
        color_total = color_total.checked_add(csz).ok_or_else(|| {
            ImgError::overflow(
                "avis_color_total",
                Some(u64::from(color_total)),
                Some(u64::from(csz)),
            )
        })?;
        color_sizes.push(csz);
        color_desc_ids.push(intern_sample_desc(&mut color_descs, &f.color_desc));
        delays.push(f.delay_ms);
        if let Some((ref a_obu, ref a_desc)) = f.alpha {
            let asz = u32::try_from(a_obu.len()).map_err(|_| {
                ImgError::overflow("avis_alpha_size", Some(a_obu.len() as u64), None)
            })?;
            alpha_sizes.push(asz);
            alpha_desc_ids.push(intern_sample_desc(&mut alpha_descs, a_desc));
        }
    }
    let total_meta = icc
        .map_or(0u64, |b| {
            (b.len() as u64).saturating_mul((1 + color_descs.len()) as u64)
        })
        .saturating_add(if has_alpha {
            ((ALPHA_URN_CICP.len() + 1) as u64).saturating_mul((1 + alpha_descs.len()) as u64)
        } else {
            0
        });
    if total_meta > 0 {
        budget.check_metadata_bytes(total_meta)?;
    }

    let bit_depth = match opts.bit_depth {
        AvifBitDepth::Eight => 8u8,
        AvifBitDepth::Ten => 10u8,
    };
    // AVIF Baseline Profile (MA1B): 8-bit, Main profile (0), level <= 5.1 (13), Main tier (0).
    let is_ma1b = bit_depth == 8
        && color_descs.iter().chain(alpha_descs.iter()).all(|d| {
            matches!(
                (d.av1c.get(1), d.av1c.get(2)),
                (Some(&b1), Some(&b2)) if (b1 >> 5) == 0 && (b1 & 0x1F) <= 13 && (b2 & 0x80) == 0
            )
        });
    let mut ftyp_body = Vec::with_capacity(32);
    ftyp_body.extend_from_slice(b"avis");
    ftyp_body.extend_from_slice(&0u32.to_be_bytes());
    for brand in [
        b"avis",
        b"msf1",
        b"avif",
        b"mif1",
        b"miaf",
        if is_ma1b { b"MA1B" } else { b"MA1A" },
    ] {
        ftyp_body.extend_from_slice(brand);
    }
    let ftyp = build_bmff_box(b"ftyp", &ftyp_body)?;

    let assemble_headers = |color_off: u32, alpha_off: u32| -> ImgResult<(Vec<u8>, Vec<u8>)> {
        let primary = AvisPrimaryMeta {
            width: sequence.width,
            height: sequence.height,
            bit_depth,
            color_desc: &encoded[0].color_desc,
            color_extent: (color_off, color_sizes[0]),
            alpha: encoded[0]
                .alpha
                .as_ref()
                .map(|(_, d)| (d, (alpha_off, alpha_sizes[0]))),
            icc,
        };
        let meta = build_avis_meta(&primary)?;
        let color_plan = EncodedTrackPlan {
            track_id: 1,
            width: w16,
            height: h16,
            is_alpha: false,
            descs: &color_descs,
            icc,
            sample_sizes: &color_sizes,
            sample_descs: &color_desc_ids,
            delays: &delays,
            media_duration,
            movie_duration,
            elst_box: elst_box.as_deref(),
            data_offset: color_off,
        };
        let alpha_plan = has_alpha.then_some(EncodedTrackPlan {
            track_id: 2,
            width: w16,
            height: h16,
            is_alpha: true,
            descs: &alpha_descs,
            icc: None,
            sample_sizes: &alpha_sizes,
            sample_descs: &alpha_desc_ids,
            delays: &delays,
            media_duration,
            movie_duration,
            elst_box: elst_box.as_deref(),
            data_offset: alpha_off,
        });
        let moov = build_avis_moov(movie_duration, &color_plan, alpha_plan.as_ref())?;
        Ok((meta, moov))
    };

    let (draft_meta_len, draft_moov_len) = {
        let (draft_meta, draft_moov) = assemble_headers(0, 0)?;
        (draft_meta.len(), draft_moov.len())
    };
    let mdat_data_off_u64 = (ftyp.len() as u64)
        .checked_add(draft_meta_len as u64)
        .and_then(|v| v.checked_add(draft_moov_len as u64))
        .and_then(|v| v.checked_add(8))
        .ok_or_else(|| ImgError::overflow("avis_header_size", None, None))?;
    let total_len_u64 = mdat_data_off_u64.checked_add(mdat_bytes).ok_or_else(|| {
        ImgError::overflow("avis_total_size", Some(mdat_data_off_u64), Some(mdat_bytes))
    })?;
    let _ = u32::try_from(total_len_u64)
        .map_err(|_| ImgError::overflow("avis_total_size_u32", Some(total_len_u64), None))?;
    let peak_len_u64 = total_len_u64.checked_add(mdat_bytes).ok_or_else(|| {
        ImgError::overflow(
            "avis_encode_peak_bytes",
            Some(total_len_u64),
            Some(mdat_bytes),
        )
    })?;
    budget.check_alloc_bytes(peak_len_u64)?;

    let color_off = mdat_data_off_u64 as u32;
    let alpha_off = color_off + color_total;
    let (meta, moov) = assemble_headers(color_off, alpha_off)?;
    debug_assert_eq!(meta.len(), draft_meta_len);
    debug_assert_eq!(moov.len(), draft_moov_len);

    let mdat_box_len = (mdat_bytes + 8) as u32;
    let mut out = Vec::with_capacity(total_len_u64 as usize);
    out.extend_from_slice(&ftyp);
    out.extend_from_slice(&meta);
    out.extend_from_slice(&moov);
    out.extend_from_slice(&mdat_box_len.to_be_bytes());
    out.extend_from_slice(b"mdat");
    for f in &encoded {
        out.extend_from_slice(&f.color_obu);
    }
    if has_alpha {
        for f in &encoded {
            if let Some((ref a_obu, _)) = f.alpha {
                out.extend_from_slice(a_obu);
            }
        }
    }
    Ok(out)
}
