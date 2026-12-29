//! AVIF-specific item property resolution, alpha lookup, EXIF, and gain-map
//! extraction layered on top of the shared [`libimg_io::isobmff`] container brick.

use super::*;

pub(super) struct AvifContainer<'a> {
    pub(super) meta: Option<AvifMeta<'a>>,
    pub(super) moov: Option<(&'a [u8], u64)>,
}

#[cfg(test)]
pub(super) fn parse_avif_container<'a>(
    src: &'a [u8],
    budget: &ResourceBudget,
) -> ImgResult<AvifMeta<'a>> {
    parse_avif_container_parts(src, budget)?
        .meta
        .ok_or_else(|| ImgError::malformed("AVIF container missing top-level meta box", None))
}

pub(super) fn parse_avif_container_parts<'a>(
    src: &'a [u8],
    budget: &ResourceBudget,
) -> ImgResult<AvifContainer<'a>> {
    let parsed = isobmff::parse_container(src, budget)?;
    if let Some(ref meta) = parsed.meta {
        for prop in &meta.properties {
            if let ItemProperty::Other {
                fourcc,
                offset,
                body,
            } = prop
                && fourcc == b"av1C"
                && body.len() < 4
            {
                return Err(ImgError::malformed(
                    "truncated AVIF av1C property",
                    Some(*offset),
                ));
            }
        }
    }
    Ok(AvifContainer {
        meta: parsed.meta,
        moov: parsed.moov,
    })
}

pub(super) fn resolve_item_props<'a>(
    meta: &'a AvifMeta<'a>,
    item_id: u32,
) -> ImgResult<ResolvedProps<'a>> {
    let mut out = ResolvedProps::default();
    let Some(assocs) = meta.associations.get(&item_id) else {
        return Ok(out);
    };
    let mut saw_irot = false;
    let mut saw_imir = false;
    for assoc in assocs {
        let idx = usize::from(assoc.index).checked_sub(1).ok_or_else(|| {
            ImgError::malformed_bounds(
                "AVIF ipma property index out of range",
                None,
                meta.properties.len() as u64,
                0,
            )
        })?;
        let prop = meta.properties.get(idx).ok_or_else(|| {
            ImgError::malformed_bounds(
                "AVIF ipma property index out of range",
                None,
                meta.properties.len() as u64,
                u64::from(assoc.index),
            )
        })?;
        match prop {
            ItemProperty::Ispe { width, height } => out.ispe = Some((*width, *height)),
            ItemProperty::ColrNclx(n) => out.nclx = Some(*n),
            ItemProperty::ColrIcc(bytes) => out.icc = Some(bytes),
            ItemProperty::AuxC(_) | ItemProperty::ColrOther(_) => {}
            ItemProperty::Pixi(bits) => {
                out.max_pixi_bits = Some(bits.iter().copied().max().unwrap_or(8));
            }
            ItemProperty::Irot(angle) => {
                if saw_irot {
                    return Err(ImgError::malformed(
                        format!("AVIF item {item_id} has multiple irot properties"),
                        None,
                    ));
                }
                saw_irot = true;
                out.transforms.push(Transform::Rotate(*angle));
            }
            ItemProperty::Imir(axis) => {
                if saw_imir {
                    return Err(ImgError::malformed(
                        format!("AVIF item {item_id} has multiple imir properties"),
                        None,
                    ));
                }
                saw_imir = true;
                out.transforms.push(Transform::Mirror(*axis));
            }
            ItemProperty::Other { fourcc, body, .. } => match fourcc {
                b"av1C" => out.av1c = Some(body),
                b"cmpd" => {
                    if out.cmpd.is_some() {
                        return Err(ImgError::malformed(
                            format!("AVIF item {item_id} has multiple cmpd properties"),
                            None,
                        ));
                    }
                    out.cmpd = Some(body);
                }
                b"uncC" => {
                    if out.uncc.is_some() {
                        return Err(ImgError::malformed(
                            format!("AVIF item {item_id} has multiple uncC properties"),
                            None,
                        ));
                    }
                    out.uncc = Some(body);
                }
                b"cmpC" => {
                    if assoc.essential {
                        return Err(ImgError::unsupported(
                            "unsupported essential ISOBMFF cmpC compression property",
                            None,
                        ));
                    }
                    out.has_cmpc = true;
                }
                b"pasp" | b"clli" | b"mdcv" | b"lsel" | b"a1op" | b"a1lx" => {}
                other if assoc.essential => {
                    return Err(ImgError::unsupported(
                        format!(
                            "unsupported essential AVIF item property `{}`",
                            String::from_utf8_lossy(other)
                        ),
                        None,
                    ));
                }
                _ => {}
            },
        }
    }
    Ok(out)
}

pub(super) fn find_alpha_item(meta: &AvifMeta<'_>, primary_id: u32) -> ImgResult<Option<u32>> {
    for &(from_id, to_id) in &meta.auxl {
        if to_id != primary_id {
            continue;
        }
        // Inspect only `auxC` here so unrelated auxiliary items (e.g. gain/depth maps)
        // with essential unknown properties do not abort decoding the primary image.
        if matches!(
            meta.item_aux_type(from_id)?,
            Some(ALPHA_URN_CICP | ALPHA_URN_HEVC)
        ) {
            return Ok(Some(from_id));
        }
    }
    Ok(None)
}

#[inline]
pub(super) fn read_item_data<'a>(
    src: &'a [u8],
    meta: &AvifMeta<'a>,
    item_id: u32,
    budget: &ResourceBudget,
) -> ImgResult<Cow<'a, [u8]>> {
    meta.read_item_data(src, item_id, budget)
}

/// Compute the total byte length of an AVIF item's `iloc` extents without allocating.
#[inline]
pub(super) fn avif_item_byte_len(src: &[u8], meta: &AvifMeta<'_>, item_id: u32) -> ImgResult<u64> {
    meta.item_byte_len(src, item_id)
}

pub(super) fn extract_avif_exif(
    src: &[u8],
    meta: &AvifMeta<'_>,
    primary_id: u32,
    pitm_id: u32,
    prior_meta_bytes: u64,
    budget: &ResourceBudget,
) -> ImgResult<crate::exif::ParsedExif> {
    let exif_id = meta
        .cdsc
        .iter()
        .find_map(|&(from_id, to_id)| {
            ((to_id == primary_id || to_id == pitm_id)
                && meta.item_types.get(&from_id) == Some(b"Exif"))
            .then_some(from_id)
        })
        .or_else(|| {
            meta.item_types.iter().find_map(|(&id, ty)| {
                (ty == b"Exif" && !meta.cdsc.iter().any(|&(f, _)| f == id)).then_some(id)
            })
        });
    let Some(id) = exif_id else {
        return Ok((None, None));
    };
    let raw_len = avif_item_byte_len(src, meta, id)?;
    let total_meta = prior_meta_bytes
        .checked_add(raw_len)
        .ok_or_else(|| ImgError::overflow("avif_exif_meta_bytes", None, None))?;
    budget.check_metadata_bytes(total_meta)?;
    budget.check_alloc_bytes(raw_len)?;
    let raw = read_item_data(src, meta, id, budget)?;
    let tiff = unwrap_heif_exif(&raw)?;
    copy_exif_bounded(tiff, prior_meta_bytes, budget)
}

pub(super) fn extract_avif_gain_map(
    src: &[u8],
    meta: &AvifMeta<'_>,
    primary_id: u32,
    explicit_tmap_id: Option<u32>,
    prior_meta_bytes: u64,
    primary_live_bytes: u64,
    budget: &ResourceBudget,
) -> ImgResult<Option<GainMap>> {
    // 1. Prefer an ISO 21496-1 `tmap` item referencing `(primary_id, gm_id)`.
    let tmap_pair = if let Some(tid) = explicit_tmap_id {
        let refs = meta
            .dimg
            .get(&tid)
            .ok_or_else(|| ImgError::malformed("AVIF tmap item missing dimg references", None))?;
        Some((tid, refs[1]))
    } else {
        meta.item_types.iter().find_map(|(&id, ty)| {
            if ty != b"tmap" {
                return None;
            }
            let refs = meta.dimg.get(&id)?;
            if refs.len() >= 2 && refs[0] == primary_id && refs[1] != primary_id && refs[1] != id {
                Some((id, refs[1]))
            } else {
                None
            }
        })
    };

    let (tmap_id, gm_id) = if let Some((tid, gid)) = tmap_pair {
        (Some(tid), gid)
    } else {
        // 2. Fall back to `auxl` item with `urn:com:photo:aux:hdrgainmap`.
        let mut found = None;
        for &(from_id, to_id) in &meta.auxl {
            if to_id != primary_id || from_id == primary_id {
                continue;
            }
            if meta.item_aux_type(from_id)? == Some(AVIF_GAIN_MAP_AUX_URN) {
                found = Some(from_id);
                break;
            }
        }
        let Some(gid) = found else {
            return Ok(None);
        };
        (None, gid)
    };

    if meta.item_types.get(&gm_id) != Some(b"av01") {
        return Ok(None);
    }

    // Inspect `ispe` and `av1C` without failing on unrelated unknown properties.
    let mut dims: Option<(u32, u32)> = None;
    let mut av1c_slice: Option<&[u8]> = None;
    if let Some(assocs) = meta.associations.get(&gm_id) {
        for a in assocs {
            if a.index == 0 {
                continue;
            }
            if let Some(prop) = meta.properties.get(usize::from(a.index) - 1) {
                match prop {
                    ItemProperty::Ispe { width, height } => {
                        budget.check_dimensions(*width, *height)?;
                        dims = Some((*width, *height));
                    }
                    ItemProperty::Other {
                        fourcc: [b'a', b'v', b'1', b'C'],
                        body,
                        ..
                    } => {
                        av1c_slice = Some(body);
                    }
                    _ => {}
                }
            }
        }
    }

    let mut meta_acc = prior_meta_bytes;
    if let Some(av1c) = av1c_slice {
        meta_acc = meta_acc
            .checked_add(av1c.len() as u64)
            .ok_or_else(|| ImgError::overflow("avif_gm_meta_bytes", None, None))?;
        budget.check_metadata_bytes(meta_acc)?;
    }

    let iso_21496 = if let Some(tid) = tmap_id {
        let tlen = avif_item_byte_len(src, meta, tid)?;
        meta_acc = meta_acc
            .checked_add(tlen)
            .ok_or_else(|| ImgError::overflow("avif_tmap_meta_bytes", None, None))?;
        budget.check_metadata_bytes(meta_acc)?;
        let live_with_tmap = primary_live_bytes
            .checked_add(meta_acc.saturating_sub(prior_meta_bytes))
            .ok_or_else(|| ImgError::overflow("avif_tmap_live_bytes", None, None))?;
        budget.check_alloc_bytes(live_with_tmap)?;
        let raw = read_item_data(src, meta, tid, budget)?;
        if raw.is_empty() {
            return Err(ImgError::malformed("empty AVIF tmap item payload", None));
        }
        if raw[0] != 0 {
            return Err(ImgError::unsupported(
                format!("unsupported AVIF tmap version {}", raw[0]),
                None,
            ));
        }
        let body = &raw[1..];
        let _ = parse_iso_21496_1(body)?;
        Some(Arc::<[u8]>::from(body))
    } else {
        None
    };

    // Optional XMP `mime` item attached to `gm_id` (or `tmap_id`) via `cdsc`.
    // Deduplicate `from_id` and accumulate scanned bytes across non-matching `mime` items so
    // repeated `cdsc` references cannot amplify reads/scans past `max_metadata_bytes`.
    let mut xmp: Option<Arc<[u8]>> = None;
    let mut scanned_meta = meta_acc;
    let mut seen_mime = HashSet::<u64>::new();
    for &(from_id, to_id) in &meta.cdsc {
        if (to_id == gm_id || Some(to_id) == tmap_id)
            && meta.item_types.get(&from_id) == Some(b"mime")
            && seen_mime.insert(u64::from(from_id))
        {
            let xlen = avif_item_byte_len(src, meta, from_id)?;
            let next_scanned = scanned_meta
                .checked_add(xlen)
                .ok_or_else(|| ImgError::overflow("avif_gm_xmp_meta_bytes", None, None))?;
            budget.check_metadata_bytes(next_scanned)?;
            scanned_meta = next_scanned;
            let next_meta = meta_acc
                .checked_add(xlen)
                .ok_or_else(|| ImgError::overflow("avif_gm_xmp_meta_bytes", None, None))?;
            let live_with_xmp = primary_live_bytes
                .checked_add(next_meta.saturating_sub(prior_meta_bytes))
                .ok_or_else(|| ImgError::overflow("avif_gm_xmp_live_bytes", None, None))?;
            budget.check_alloc_bytes(live_with_xmp)?;
            let raw = read_item_data(src, meta, from_id, budget)?;
            if xmp_indicates_gain_map(&raw) {
                meta_acc = next_meta;
                xmp = Some(Arc::from(raw.as_ref()));
                break;
            }
        }
    }

    let gm_len = avif_item_byte_len(src, meta, gm_id)?;
    budget.check_chunk_bytes(gm_len)?;
    let gm_meta_only = meta_acc.saturating_sub(prior_meta_bytes);
    let total_live = primary_live_bytes
        .checked_add(gm_len)
        .and_then(|v| v.checked_add(gm_meta_only))
        .ok_or_else(|| ImgError::overflow("avif_gm_live_bytes", None, None))?;
    budget.check_alloc_bytes(total_live)?;
    let gm_raw = read_item_data(src, meta, gm_id, budget)?;

    let kind = if iso_21496.is_some() {
        GainMapKind::Iso21496
    } else if xmp.is_some() {
        GainMapKind::UltraHdrXmp
    } else {
        GainMapKind::Auxiliary
    };
    Ok(Some(GainMap {
        kind,
        image_format: GainMapImageFormat::Av1,
        image_data: Arc::from(gm_raw.as_ref()),
        width: dims.map(|(w, _)| w),
        height: dims.map(|(_, h)| h),
        iso_21496,
        xmp,
        primary_xmp: None,
        av1c: av1c_slice.map(Arc::from),
    }))
}
