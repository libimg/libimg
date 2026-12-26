//! ISOBMFF container, `meta` box, item property/location, EXIF, and gain-map parsing.

use super::*;

pub(super) struct BoxHeader<'a> {
    pub(super) offset: u64,
    pub(super) fourcc: [u8; 4],
    pub(super) body: &'a [u8],
    pub(super) body_offset: u64,
}

pub(super) fn next_box<'a>(
    cur: &mut SafeCursor<'a>,
    guard: &mut CycleGuard,
) -> ImgResult<BoxHeader<'a>> {
    let offset = cur.stream_offset();
    let size32 = cur.read_u32_be()?;
    let fourcc = cur.read_array::<4>()?;
    let (box_size, header_bytes) = if size32 == 1 {
        (cur.read_u64_be()?, 16u64)
    } else if size32 == 0 {
        let rem = (cur.remaining() as u64)
            .checked_add(8)
            .ok_or_else(|| ImgError::overflow("avif_eof_box_size", None, None))?;
        (rem, 8u64)
    } else {
        (u64::from(size32), 8u64)
    };
    let _end = guard.enter_box(offset, box_size, header_bytes)?;
    let body_u64 = box_size - header_bytes;
    let body_len = match usize::try_from(body_u64) {
        Ok(n) => n,
        Err(_) => {
            guard.leave();
            return Err(ImgError::overflow(
                "avif_box_body_usize",
                Some(body_u64),
                None,
            ));
        }
    };
    let body_offset = cur.stream_offset();
    let body = match cur.read_bytes(body_len) {
        Ok(b) => b,
        Err(e) => {
            guard.leave();
            return Err(e);
        }
    };
    Ok(BoxHeader {
        offset,
        fourcc,
        body,
        body_offset,
    })
}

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
    let mut cur = SafeCursor::new(src);
    let mut guard = CycleGuard::from_budget(budget);
    let mut found_meta = None;
    let mut found_moov = None;

    while !cur.is_empty() {
        let bx = next_box(&mut cur, &mut guard)?;
        if &bx.fourcc == b"meta" && found_meta.is_none() {
            let mut meta = AvifMeta::default();
            let res = parse_meta_box(bx.body, bx.body_offset, budget, &mut guard, &mut meta);
            guard.leave();
            res?;
            found_meta = Some(meta);
        } else if &bx.fourcc == b"moov" {
            guard.leave();
            if found_moov.is_some() {
                return Err(ImgError::malformed(
                    "duplicate top-level moov box in AVIF container",
                    Some(bx.offset),
                ));
            }
            found_moov = Some((bx.body, bx.body_offset));
        } else {
            guard.leave();
        }
    }

    Ok(AvifContainer {
        meta: found_meta,
        moov: found_moov,
    })
}

fn parse_meta_box<'a>(
    body: &'a [u8],
    base_offset: u64,
    budget: &ResourceBudget,
    guard: &mut CycleGuard,
    meta: &mut AvifMeta<'a>,
) -> ImgResult<()> {
    let mut cur = SafeCursor::with_base_offset(body, base_offset);
    let _version = cur.read_u8()?;
    let _flags = cur.read_array::<3>()?;

    while !cur.is_empty() {
        let bx = next_box(&mut cur, guard)?;
        let res = match &bx.fourcc {
            b"pitm" => parse_pitm(bx.body, bx.body_offset, meta),
            b"idat" => {
                meta.idat = Some(bx.body);
                Ok(())
            }
            b"iinf" => parse_iinf(bx.body, bx.body_offset, budget, guard, meta),
            b"iloc" => parse_iloc(bx.body, bx.body_offset, budget, meta),
            b"iprp" => parse_iprp(bx.body, bx.body_offset, budget, guard, meta),
            b"iref" => parse_iref(bx.body, bx.body_offset, budget, guard, meta),
            _ => Ok(()),
        };
        guard.leave();
        res?;
    }
    Ok(())
}

fn parse_pitm(body: &[u8], base_offset: u64, meta: &mut AvifMeta<'_>) -> ImgResult<()> {
    let mut cur = SafeCursor::with_base_offset(body, base_offset);
    let version = cur.read_u8()?;
    let _flags = cur.read_array::<3>()?;
    let id = match version {
        0 => u32::from(cur.read_u16_be()?),
        1 => cur.read_u32_be()?,
        other => {
            return Err(ImgError::malformed(
                format!("unsupported AVIF pitm version {other}"),
                Some(base_offset),
            ));
        }
    };
    meta.primary_item_id = Some(id);
    Ok(())
}

fn parse_iinf(
    body: &[u8],
    base_offset: u64,
    budget: &ResourceBudget,
    guard: &mut CycleGuard,
    meta: &mut AvifMeta<'_>,
) -> ImgResult<()> {
    if meta.saw_iinf {
        return Err(ImgError::malformed(
            "duplicate AVIF iinf box in meta",
            Some(base_offset),
        ));
    }
    meta.saw_iinf = true;
    let mut cur = SafeCursor::with_base_offset(body, base_offset);
    let version = cur.read_u8()?;
    let _flags = cur.read_array::<3>()?;
    let count = if version == 0 {
        u32::from(cur.read_u16_be()?)
    } else {
        cur.read_u32_be()?
    };
    add_ifd_entries(&mut meta.total_iinf_items, count, budget)?;

    let mut seen = 0u32;
    while !cur.is_empty() && seen < count {
        let bx = next_box(&mut cur, guard)?;
        if &bx.fourcc == b"infe" {
            let mut ic = SafeCursor::with_base_offset(bx.body, bx.body_offset);
            let res = (|| -> ImgResult<()> {
                let iv = ic.read_u8()?;
                let _iflags = ic.read_array::<3>()?;
                if iv == 2 || iv == 3 {
                    let item_id = if iv == 2 {
                        u32::from(ic.read_u16_be()?)
                    } else {
                        ic.read_u32_be()?
                    };
                    let _protection_idx = ic.read_u16_be()?;
                    let item_type = ic.read_array::<4>()?;
                    meta.item_types.insert(item_id, item_type);
                }
                Ok(())
            })();
            guard.leave();
            res?;
            seen += 1;
        } else {
            guard.leave();
        }
    }
    Ok(())
}

fn read_sized_be(cur: &mut SafeCursor<'_>, size: u8) -> ImgResult<u64> {
    match size {
        0 => Ok(0),
        4 => Ok(u64::from(cur.read_u32_be()?)),
        8 => cur.read_u64_be(),
        other => Err(ImgError::malformed(
            format!("invalid AVIF iloc field size {other}"),
            Some(cur.stream_offset()),
        )),
    }
}

fn parse_iloc(
    body: &[u8],
    base_offset: u64,
    budget: &ResourceBudget,
    meta: &mut AvifMeta<'_>,
) -> ImgResult<()> {
    if meta.saw_iloc {
        return Err(ImgError::malformed(
            "duplicate AVIF iloc box in meta",
            Some(base_offset),
        ));
    }
    meta.saw_iloc = true;
    let mut cur = SafeCursor::with_base_offset(body, base_offset);
    let version = cur.read_u8()?;
    let _flags = cur.read_array::<3>()?;
    let s1 = cur.read_u8()?;
    let s2 = cur.read_u8()?;
    let offset_size = s1 >> 4;
    let length_size = s1 & 0x0F;
    let base_offset_size = s2 >> 4;
    let index_size = if version == 1 || version == 2 {
        s2 & 0x0F
    } else {
        0
    };
    let item_count = match version {
        0 | 1 => u32::from(cur.read_u16_be()?),
        2 => cur.read_u32_be()?,
        other => {
            return Err(ImgError::malformed(
                format!("unsupported AVIF iloc version {other}"),
                Some(base_offset),
            ));
        }
    };
    add_ifd_entries(&mut meta.total_iloc_items, item_count, budget)?;
    for _ in 0..item_count {
        let item_id = if version < 2 {
            u32::from(cur.read_u16_be()?)
        } else {
            cur.read_u32_be()?
        };
        let construction_method = if version == 1 || version == 2 {
            (cur.read_u16_be()? & 0x0F) as u8
        } else {
            0
        };
        let data_ref_idx = cur.read_u16_be()?;
        if data_ref_idx != 0 {
            return Err(ImgError::unsupported(
                format!("AVIF external iloc data_reference_index {data_ref_idx} is unsupported"),
                Some(cur.stream_offset()),
            ));
        }
        let item_base = read_sized_be(&mut cur, base_offset_size)?;
        let ext_count = cur.read_u16_be()?;
        add_ifd_entries(&mut meta.total_iloc_extents, u32::from(ext_count), budget)?;
        let ext_storage = u64::from(meta.total_iloc_extents)
            .saturating_mul(std::mem::size_of::<ItemExtent>() as u64);
        budget.check_alloc_bytes(ext_storage)?;
        let mut extents = Vec::with_capacity(usize::from(ext_count));
        for _ in 0..ext_count {
            if (version == 1 || version == 2) && index_size > 0 {
                let _ = read_sized_be(&mut cur, index_size)?;
            }
            let ext_off = read_sized_be(&mut cur, offset_size)?;
            let ext_len = read_sized_be(&mut cur, length_size)?;
            let abs_off = item_base.checked_add(ext_off).ok_or_else(|| {
                ImgError::overflow("avif_iloc_offset", Some(item_base), Some(ext_off))
            })?;
            let _ = abs_off
                .checked_add(ext_len)
                .ok_or_else(|| ImgError::overflow("avif_iloc_end", Some(abs_off), Some(ext_len)))?;
            extents.push(ItemExtent {
                offset: abs_off,
                length: ext_len,
            });
        }
        meta.locations.insert(
            item_id,
            ItemLocation {
                construction_method,
                extents,
            },
        );
    }
    Ok(())
}

fn parse_iprp<'a>(
    body: &'a [u8],
    base_offset: u64,
    budget: &ResourceBudget,
    guard: &mut CycleGuard,
    meta: &mut AvifMeta<'a>,
) -> ImgResult<()> {
    let mut cur = SafeCursor::with_base_offset(body, base_offset);
    while !cur.is_empty() {
        let bx = next_box(&mut cur, guard)?;
        let res = match &bx.fourcc {
            b"ipco" => parse_ipco(bx.body, bx.body_offset, budget, guard, meta),
            b"ipma" => parse_ipma(bx.body, bx.body_offset, budget, meta),
            _ => Ok(()),
        };
        guard.leave();
        res?;
    }
    Ok(())
}

fn parse_ipco<'a>(
    body: &'a [u8],
    base_offset: u64,
    budget: &ResourceBudget,
    guard: &mut CycleGuard,
    meta: &mut AvifMeta<'a>,
) -> ImgResult<()> {
    let mut cur = SafeCursor::with_base_offset(body, base_offset);
    while !cur.is_empty() {
        let bx = next_box(&mut cur, guard)?;
        let prop_res = (|| -> ImgResult<ItemProperty<'a>> {
            match &bx.fourcc {
                b"ispe" => {
                    let mut pc = SafeCursor::with_base_offset(bx.body, bx.body_offset);
                    pc.skip(4)?; // FullBox version + flags
                    let width = pc.read_u32_be()?;
                    let height = pc.read_u32_be()?;
                    if width == 0 || height == 0 {
                        return Err(ImgError::malformed(
                            "AVIF ispe has zero dimension",
                            Some(bx.offset),
                        ));
                    }
                    budget.check_dimensions(width, height)?;
                    Ok(ItemProperty::Ispe { width, height })
                }
                b"av1C" => {
                    if bx.body.len() < 4 {
                        return Err(ImgError::malformed(
                            "truncated AVIF av1C property",
                            Some(bx.offset),
                        ));
                    }
                    Ok(ItemProperty::Av1C(bx.body))
                }
                b"colr" => {
                    let mut pc = SafeCursor::with_base_offset(bx.body, bx.body_offset);
                    let kind = pc.read_array::<4>()?;
                    match &kind {
                        b"nclx" => {
                            let primaries = pc.read_u16_be()?;
                            let transfer = pc.read_u16_be()?;
                            let matrix = pc.read_u16_be()?;
                            let flags = pc.read_u8()?;
                            Ok(ItemProperty::ColrNclx(NclxColor {
                                primaries,
                                transfer,
                                matrix,
                                full_range: (flags & 0x80) != 0,
                            }))
                        }
                        b"prof" | b"rICC" => {
                            let icc = &bx.body[4..];
                            meta.metadata_bytes =
                                meta.metadata_bytes.saturating_add(icc.len() as u64);
                            budget.check_metadata_bytes(meta.metadata_bytes)?;
                            Ok(ItemProperty::ColrIcc(icc))
                        }
                        _ => Ok(ItemProperty::KnownDescriptive),
                    }
                }
                b"auxC" => {
                    if bx.body.len() < 4 {
                        return Err(ImgError::malformed(
                            "truncated AVIF auxC property",
                            Some(bx.offset),
                        ));
                    }
                    let rest = &bx.body[4..];
                    meta.metadata_bytes = meta.metadata_bytes.saturating_add(rest.len() as u64);
                    budget.check_metadata_bytes(meta.metadata_bytes)?;
                    let nul = rest.iter().position(|&b| b == 0).unwrap_or(rest.len());
                    let urn = std::str::from_utf8(&rest[..nul]).map_err(|_| {
                        ImgError::malformed("invalid UTF-8 in AVIF auxC URN", Some(bx.offset))
                    })?;
                    Ok(ItemProperty::AuxC(urn))
                }
                b"pixi" => {
                    let mut pc = SafeCursor::with_base_offset(bx.body, bx.body_offset);
                    pc.skip(4)?;
                    let n = usize::from(pc.read_u8()?);
                    let bits = pc.read_bytes(n)?;
                    let max_b = bits.iter().copied().max().unwrap_or(8);
                    Ok(ItemProperty::Pixi(max_b))
                }
                b"irot" => {
                    let &b = bx.body.first().ok_or_else(|| {
                        ImgError::malformed("truncated AVIF irot property", Some(bx.offset))
                    })?;
                    Ok(ItemProperty::Irot(b & 0x03))
                }
                b"imir" => {
                    let &b = bx.body.first().ok_or_else(|| {
                        ImgError::malformed("truncated AVIF imir property", Some(bx.offset))
                    })?;
                    Ok(ItemProperty::Imir(b & 0x01))
                }
                b"cmpd" => Ok(ItemProperty::Cmpd(bx.body)),
                b"uncC" => Ok(ItemProperty::UncC(bx.body)),
                b"cmpC" => Ok(ItemProperty::CmpC),
                b"pasp" | b"clli" | b"mdcv" | b"lsel" | b"a1op" | b"a1lx" => {
                    Ok(ItemProperty::KnownDescriptive)
                }
                other => Ok(ItemProperty::Unknown(*other)),
            }
        })();
        guard.leave();
        meta.properties.push(prop_res?);
        budget.check_ifd_entries(u32::try_from(meta.properties.len()).unwrap_or(u32::MAX))?;
    }
    Ok(())
}

fn parse_ipma(
    body: &[u8],
    base_offset: u64,
    budget: &ResourceBudget,
    meta: &mut AvifMeta<'_>,
) -> ImgResult<()> {
    let mut cur = SafeCursor::with_base_offset(body, base_offset);
    let version = cur.read_u8()?;
    let flags_b = cur.read_array::<3>()?;
    let wide_index = (flags_b[2] & 1) != 0;
    let entry_count = cur.read_u32_be()?;
    add_ifd_entries(&mut meta.total_ipma_entries, entry_count, budget)?;
    for _ in 0..entry_count {
        let item_id = if version < 1 {
            u32::from(cur.read_u16_be()?)
        } else {
            cur.read_u32_be()?
        };
        let assoc_count = cur.read_u8()?;
        add_ifd_entries(&mut meta.total_ipma_assocs, u32::from(assoc_count), budget)?;
        let assoc_storage = u64::from(meta.total_ipma_assocs)
            .saturating_mul(std::mem::size_of::<PropAssoc>() as u64);
        budget.check_alloc_bytes(assoc_storage)?;
        let list = meta.associations.entry(item_id).or_default();
        for _ in 0..assoc_count {
            let (essential, index) = if wide_index {
                let v = cur.read_u16_be()?;
                ((v & 0x8000) != 0, v & 0x7FFF)
            } else {
                let v = cur.read_u8()?;
                ((v & 0x80) != 0, u16::from(v & 0x7F))
            };
            if index != 0 {
                list.push(PropAssoc { essential, index });
            }
        }
    }
    Ok(())
}

fn parse_iref(
    body: &[u8],
    base_offset: u64,
    budget: &ResourceBudget,
    guard: &mut CycleGuard,
    meta: &mut AvifMeta<'_>,
) -> ImgResult<()> {
    if meta.saw_iref {
        return Err(ImgError::malformed(
            "duplicate AVIF iref box in meta",
            Some(base_offset),
        ));
    }
    meta.saw_iref = true;
    let mut cur = SafeCursor::with_base_offset(body, base_offset);
    let version = cur.read_u8()?;
    let _flags = cur.read_array::<3>()?;
    if version > 1 {
        return Err(ImgError::malformed(
            format!("unsupported AVIF iref version {version}"),
            Some(base_offset),
        ));
    }
    while !cur.is_empty() {
        let bx = next_box(&mut cur, guard)?;
        let res = (|| -> ImgResult<()> {
            let mut rc = SafeCursor::with_base_offset(bx.body, bx.body_offset);
            let from_id = if version == 0 {
                u32::from(rc.read_u16_be()?)
            } else {
                rc.read_u32_be()?
            };
            let ref_count = rc.read_u16_be()?;
            add_ifd_entries(&mut meta.total_iref_refs, u32::from(ref_count), budget)?;
            for _ in 0..ref_count {
                let to_id = if version == 0 {
                    u32::from(rc.read_u16_be()?)
                } else {
                    rc.read_u32_be()?
                };
                if from_id == to_id {
                    return Err(ImgError::CycleDetected {
                        offset: bx.offset,
                        step: guard.steps(),
                        depth: guard.depth(),
                        limit: Some(u64::from(budget.max_recursion_depth)),
                    });
                }
                match &bx.fourcc {
                    b"dimg" => meta.dimg.entry(from_id).or_default().push(to_id),
                    b"auxl" => meta.auxl.push((from_id, to_id)),
                    b"cdsc" => meta.cdsc.push((from_id, to_id)),
                    b"prem" => {
                        meta.prem.insert((from_id, to_id));
                    }
                    _ => {}
                }
            }
            Ok(())
        })();
        guard.leave();
        res?;
    }
    Ok(())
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
        let idx = usize::from(assoc.index) - 1;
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
            ItemProperty::Av1C(bytes) => out.av1c = Some(bytes),
            ItemProperty::ColrNclx(n) => out.nclx = Some(*n),
            ItemProperty::ColrIcc(bytes) => out.icc = Some(bytes),
            ItemProperty::Cmpd(raw) => {
                if out.cmpd.is_some() {
                    return Err(ImgError::malformed(
                        format!("AVIF item {item_id} has multiple cmpd properties"),
                        None,
                    ));
                }
                out.cmpd = Some(raw);
            }
            ItemProperty::UncC(raw) => {
                if out.uncc.is_some() {
                    return Err(ImgError::malformed(
                        format!("AVIF item {item_id} has multiple uncC properties"),
                        None,
                    ));
                }
                out.uncc = Some(raw);
            }
            ItemProperty::CmpC => {
                if assoc.essential {
                    return Err(ImgError::unsupported(
                        "unsupported essential ISOBMFF cmpC compression property",
                        None,
                    ));
                }
                out.has_cmpc = true;
            }
            ItemProperty::AuxC(_) | ItemProperty::KnownDescriptive => {}
            ItemProperty::Pixi(b) => out.max_pixi_bits = Some(*b),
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
            ItemProperty::Unknown(fourcc) if assoc.essential => {
                return Err(ImgError::unsupported(
                    format!(
                        "unsupported essential AVIF item property `{}`",
                        String::from_utf8_lossy(fourcc)
                    ),
                    None,
                ));
            }
            ItemProperty::Unknown(_) => {}
        }
    }
    Ok(out)
}

fn item_aux_type<'a>(meta: &'a AvifMeta<'a>, item_id: u32) -> ImgResult<Option<&'a str>> {
    let Some(assocs) = meta.associations.get(&item_id) else {
        return Ok(None);
    };
    let mut aux_type = None;
    for assoc in assocs {
        let idx = usize::from(assoc.index) - 1;
        let prop = meta.properties.get(idx).ok_or_else(|| {
            ImgError::malformed_bounds(
                "AVIF ipma property index out of range",
                None,
                meta.properties.len() as u64,
                u64::from(assoc.index),
            )
        })?;
        if let ItemProperty::AuxC(urn) = prop {
            aux_type = Some(*urn);
        }
    }
    Ok(aux_type)
}

pub(super) fn find_alpha_item(meta: &AvifMeta<'_>, primary_id: u32) -> ImgResult<Option<u32>> {
    for &(from_id, to_id) in &meta.auxl {
        if to_id != primary_id {
            continue;
        }
        // Inspect only `auxC` here so unrelated auxiliary items (e.g. gain/depth maps)
        // with essential unknown properties do not abort decoding the primary image.
        if matches!(
            item_aux_type(meta, from_id)?,
            Some(ALPHA_URN_CICP | ALPHA_URN_HEVC)
        ) {
            return Ok(Some(from_id));
        }
    }
    Ok(None)
}

pub(super) fn read_item_data<'a>(
    src: &'a [u8],
    meta: &AvifMeta<'a>,
    item_id: u32,
    budget: &ResourceBudget,
) -> ImgResult<Cow<'a, [u8]>> {
    let loc = meta.locations.get(&item_id).ok_or_else(|| {
        ImgError::malformed(format!("AVIF item {item_id} missing iloc entry"), None)
    })?;
    let backing = match loc.construction_method {
        0 => src,
        1 => meta.idat.ok_or_else(|| {
            ImgError::malformed(
                format!("AVIF item {item_id} uses idat construction without idat box"),
                None,
            )
        })?,
        other => {
            return Err(ImgError::unsupported(
                format!("AVIF iloc construction_method {other} is unsupported"),
                None,
            ));
        }
    };
    if loc.extents.is_empty() {
        return Err(ImgError::malformed(
            format!("AVIF item {item_id} has zero iloc extents"),
            None,
        ));
    }

    let resolve_extent = |ext: ItemExtent| -> ImgResult<&'a [u8]> {
        let start = usize::try_from(ext.offset)
            .map_err(|_| ImgError::overflow("avif_extent_start", Some(ext.offset), None))?;
        if start > backing.len() {
            return Err(ImgError::malformed_bounds(
                "AVIF iloc extent offset exceeds container length",
                Some(ext.offset),
                backing.len() as u64,
                ext.offset,
            ));
        }
        let len = if ext.length == 0 {
            backing.len() - start
        } else {
            usize::try_from(ext.length)
                .map_err(|_| ImgError::overflow("avif_extent_len", Some(ext.length), None))?
        };
        let end = start.checked_add(len).ok_or_else(|| {
            ImgError::overflow("avif_extent_end", Some(start as u64), Some(len as u64))
        })?;
        backing.get(start..end).ok_or_else(|| {
            ImgError::malformed_bounds(
                "AVIF iloc extent extends past container length",
                Some(ext.offset),
                end as u64,
                backing.len() as u64,
            )
        })
    };

    if loc.extents.len() == 1 {
        let slice = resolve_extent(loc.extents[0])?;
        budget.check_chunk_bytes(slice.len() as u64)?;
        return Ok(Cow::Borrowed(slice));
    }

    let mut total = 0u64;
    for &ext in &loc.extents {
        let slice = resolve_extent(ext)?;
        total = total.checked_add(slice.len() as u64).ok_or_else(|| {
            ImgError::overflow(
                "avif_item_total_bytes",
                Some(total),
                Some(slice.len() as u64),
            )
        })?;
    }
    budget.check_chunk_bytes(total)?;
    budget.check_alloc_bytes(total)?;
    check_ratio(budget, src.len() as u64, total)?;
    let cap = usize::try_from(total)
        .map_err(|_| ImgError::overflow("avif_item_total_usize", Some(total), None))?;
    let mut buf = Vec::with_capacity(cap);
    for &ext in &loc.extents {
        buf.extend_from_slice(resolve_extent(ext)?);
    }
    Ok(Cow::Owned(buf))
}

/// Compute the total byte length of an AVIF item's `iloc` extents without allocating.
pub(super) fn avif_item_byte_len(src: &[u8], meta: &AvifMeta<'_>, item_id: u32) -> ImgResult<u64> {
    let loc = meta.locations.get(&item_id).ok_or_else(|| {
        ImgError::malformed(format!("AVIF item {item_id} missing iloc entry"), None)
    })?;
    let backing_len = match loc.construction_method {
        0 => src.len() as u64,
        1 => meta
            .idat
            .ok_or_else(|| {
                ImgError::malformed(
                    format!("AVIF item {item_id} uses idat construction without idat box"),
                    None,
                )
            })?
            .len() as u64,
        other => {
            return Err(ImgError::unsupported(
                format!("AVIF iloc construction_method {other} is unsupported"),
                None,
            ));
        }
    };
    if loc.extents.is_empty() {
        return Err(ImgError::malformed(
            format!("AVIF item {item_id} has zero iloc extents"),
            None,
        ));
    }
    let mut total = 0u64;
    for ext in &loc.extents {
        if ext.offset > backing_len {
            return Err(ImgError::malformed_bounds(
                "AVIF iloc extent offset exceeds container length",
                Some(ext.offset),
                backing_len,
                ext.offset,
            ));
        }
        let len = if ext.length == 0 {
            backing_len - ext.offset
        } else {
            ext.length
        };
        let end = ext
            .offset
            .checked_add(len)
            .ok_or_else(|| ImgError::overflow("avif_extent_end", Some(ext.offset), Some(len)))?;
        if end > backing_len {
            return Err(ImgError::malformed_bounds(
                "AVIF iloc extent extends past container length",
                Some(ext.offset),
                end,
                backing_len,
            ));
        }
        total = total
            .checked_add(len)
            .ok_or_else(|| ImgError::overflow("avif_item_len", Some(total), Some(len)))?;
    }
    Ok(total)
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
            if item_aux_type(meta, from_id)? == Some(AVIF_GAIN_MAP_AUX_URN) {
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
                    ItemProperty::Av1C(bytes) => av1c_slice = Some(bytes),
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
    let mut seen_mime = HashSet::new();
    for &(from_id, to_id) in &meta.cdsc {
        if (to_id == gm_id || Some(to_id) == tmap_id)
            && meta.item_types.get(&from_id) == Some(b"mime")
            && seen_mime.insert(from_id)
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
