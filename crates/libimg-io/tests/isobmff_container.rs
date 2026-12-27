use std::borrow::Cow;

use libimg_core::{BudgetKind, ImgError, ResourceBudget};
use libimg_io::container::{
    TiffHeaderPrefix, is_riff_form, next_riff_chunk, parse_riff_header, parse_tiff_header,
    parse_tiff_header_prefix, tiff_field_type_size,
};
use libimg_io::isobmff::{
    BoxIter, ColrBox, ItemProperty, MAX_IREF_EDGES, MAX_ISOBMFF_DEPTH, NclxColor,
    check_iref_acyclic, for_each_box, ftyp_brand_slice, guard_from_budget, next_box, parse_colr,
    parse_container, parse_ftyp, parse_hdlr, parse_ispe, parse_meta_box, parse_pitm, parse_pixi,
    parse_urn_full_box,
};
use libimg_io::{CycleGuard, SafeCursor};

fn bmff_box(fourcc: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let size = u32::try_from(8 + body.len()).unwrap();
    let mut out = Vec::with_capacity(size as usize);
    out.extend_from_slice(&size.to_be_bytes());
    out.extend_from_slice(fourcc);
    out.extend_from_slice(body);
    out
}

fn full_box(fourcc: &[u8; 4], version: u8, flags: u32, body: &[u8]) -> Vec<u8> {
    let mut inner = Vec::with_capacity(4 + body.len());
    inner.push(version);
    inner.push(((flags >> 16) & 0xFF) as u8);
    inner.push(((flags >> 8) & 0xFF) as u8);
    inner.push((flags & 0xFF) as u8);
    inner.extend_from_slice(body);
    bmff_box(fourcc, &inner)
}

fn large_box(fourcc: &[u8; 4], declared_size: u64, body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(16 + body.len());
    out.extend_from_slice(&1u32.to_be_bytes());
    out.extend_from_slice(fourcc);
    out.extend_from_slice(&declared_size.to_be_bytes());
    out.extend_from_slice(body);
    out
}

fn iref_entry_v0(fourcc: &[u8; 4], from: u16, targets: &[u16]) -> Vec<u8> {
    let mut body = Vec::with_capacity(4 + targets.len() * 2);
    body.extend_from_slice(&from.to_be_bytes());
    body.extend_from_slice(&(targets.len() as u16).to_be_bytes());
    for &t in targets {
        body.extend_from_slice(&t.to_be_bytes());
    }
    bmff_box(fourcc, &body)
}

#[test]
fn box_sizes_eof_largesize_and_malformed_bounds_keep_guard_balanced() {
    let budget = ResourceBudget::default();

    // size == 0 extends to EOF.
    let mut eof_buf = Vec::new();
    eof_buf.extend_from_slice(&0u32.to_be_bytes());
    eof_buf.extend_from_slice(b"mdat");
    eof_buf.extend_from_slice(b"hello");
    let mut cur = SafeCursor::new(&eof_buf);
    let mut guard = guard_from_budget(&budget);
    let bx = next_box(&mut cur, &mut guard).unwrap();
    assert_eq!(&bx.fourcc, b"mdat");
    assert_eq!(bx.body, b"hello");
    assert_eq!(bx.header_bytes, 8);
    assert_eq!(bx.size, 13);
    assert!(bx.extends_to_eof);
    assert!(cur.is_empty());
    guard.leave();
    assert_eq!(guard.depth(), 0);

    // Valid size == 1 largesize box.
    let ok_large = large_box(b"mdat", 20, b"abcd");
    let mut cur = SafeCursor::new(&ok_large);
    let mut guard = guard_from_budget(&budget);
    let bx = next_box(&mut cur, &mut guard).unwrap();
    assert_eq!(bx.header_bytes, 16);
    assert_eq!(bx.body_offset, 16);
    assert_eq!(bx.body, b"abcd");
    assert!(!bx.extends_to_eof);
    guard.leave();
    assert_eq!(guard.depth(), 0);

    // largesize underflow (< 16) and overflow.
    for bad_size in [0u64, 1, 8, 15, u64::MAX] {
        let buf = large_box(b"free", bad_size, &[]);
        for base in [0u64, 32] {
            let mut cur = SafeCursor::with_base_offset(&buf, base);
            let mut guard = guard_from_budget(&budget);
            assert!(
                next_box(&mut cur, &mut guard).is_err(),
                "bad_size={bad_size} base={base}"
            );
            assert_eq!(guard.depth(), 0);
        }
    }

    // size32 in 2..8.
    for bad in 2u32..8 {
        let mut buf = Vec::new();
        buf.extend_from_slice(&bad.to_be_bytes());
        buf.extend_from_slice(b"free");
        let mut cur = SafeCursor::new(&buf);
        let mut guard = guard_from_budget(&budget);
        assert!(next_box(&mut cur, &mut guard).is_err(), "bad={bad}");
        assert_eq!(guard.depth(), 0);
    }

    // Truncated headers and truncated payload.
    let mut trunc_large = Vec::new();
    trunc_large.extend_from_slice(&1u32.to_be_bytes());
    trunc_large.extend_from_slice(b"free");
    trunc_large.extend_from_slice(&[0u8; 7]);
    let mut trunc_body = bmff_box(b"free", b"12345678");
    trunc_body.pop();
    for buf in [&b"\x00\x00\x00"[..], &trunc_large[..], &trunc_body[..]] {
        let mut cur = SafeCursor::new(buf);
        let mut guard = guard_from_budget(&budget);
        assert!(next_box(&mut cur, &mut guard).is_err());
        assert_eq!(guard.depth(), 0);
    }
}

#[test]
fn nesting_depth_capped_at_32_even_with_larger_budget() {
    fn nest(depth: u32) -> Vec<u8> {
        let mut buf = Vec::new();
        for _ in 0..depth {
            buf = bmff_box(b"udta", &buf);
        }
        buf
    }

    fn walk_for_each(body: &[u8], off: u64, guard: &mut CycleGuard) -> Result<u32, ImgError> {
        let mut max_d = guard.depth();
        for_each_box(body, off, guard, |bx, g| {
            let d = walk_for_each(bx.body, bx.body_offset, g)?;
            max_d = max_d.max(d);
            Ok(())
        })?;
        Ok(max_d)
    }

    let ok32 = nest(MAX_ISOBMFF_DEPTH);
    let mut wide_guard = CycleGuard::new(1024, 128);
    assert_eq!(walk_for_each(&ok32, 0, &mut wide_guard).unwrap(), 32);
    assert_eq!(wide_guard.depth(), 0);

    let bad33 = nest(MAX_ISOBMFF_DEPTH + 1);
    let mut wide_guard = CycleGuard::new(1024, 128);
    let err = walk_for_each(&bad33, 0, &mut wide_guard).unwrap_err();
    assert!(matches!(
        err,
        ImgError::BudgetExceeded {
            kind: BudgetKind::RecursionDepth,
            ..
        }
    ));
    assert_eq!(wide_guard.depth(), 0);

    // BoxIter enforces the same 32-level cap, max_boxes, children_after bounds, and fusing.
    let mut iter = BoxIter::with_limits(&bad33, 0, 1024, 128);
    let mut depth_err = None;
    loop {
        let bx = iter.next().unwrap().unwrap();
        if bx.body.is_empty() {
            break;
        }
        match iter.children(&bx) {
            Ok(child) => iter = child,
            Err(e) => {
                depth_err = Some(e);
                break;
            }
        }
    }
    assert!(matches!(
        depth_err,
        Some(ImgError::BudgetExceeded {
            kind: BudgetKind::RecursionDepth,
            ..
        })
    ));

    let mut two = bmff_box(b"free", b"ab");
    two.extend_from_slice(&bmff_box(b"free", b"cd"));
    let mut limited = BoxIter::with_limits(&two, 0, 1, 8);
    let first = limited.next().unwrap().unwrap();
    assert!(limited.children_after(&first, 4).is_err());
    assert!(matches!(
        limited.next(),
        Some(Err(ImgError::BudgetExceeded {
            kind: BudgetKind::IfdEntries,
            ..
        }))
    ));
    assert!(limited.next().is_none());
}

#[test]
fn ftyp_parsing_and_brand_sniffing() {
    let mut body = Vec::new();
    body.extend_from_slice(b"crx ");
    body.extend_from_slice(&1u32.to_be_bytes());
    body.extend_from_slice(b"crx isom");
    let parsed = parse_ftyp(&body, 0).unwrap();
    assert_eq!(&parsed.major_brand, b"crx ");
    assert_eq!(parsed.minor_version, 1);
    assert!(parsed.has_brand(b"crx "));
    assert!(parsed.has_brand(b"isom"));
    assert!(!parsed.has_brand(b"avif"));
    assert!(parse_ftyp(b"abc", 0).is_err());
    assert_eq!(parse_ftyp(b"avif", 0).unwrap().minor_version, 0);

    let lg = large_box(b"ftyp", (16 + body.len()) as u64, &body);
    let (maj, compat) = ftyp_brand_slice(&lg).unwrap();
    assert_eq!(maj, b"crx ");
    assert_eq!(compat, b"crx isom");
    assert!(ftyp_brand_slice(&large_box(b"ftyp", 19, &body)).is_none());

    let mut eof_ftyp = vec![0, 0, 0, 0];
    eof_ftyp.extend_from_slice(b"ftyp");
    eof_ftyp.extend_from_slice(&body);
    assert_eq!(ftyp_brand_slice(&eof_ftyp).unwrap().0, b"crx ");

    let mut huge = vec![b'a'; 1024];
    huge[..4].copy_from_slice(b"mif1");
    let huge_box = bmff_box(b"ftyp", &huge);
    let (_, capped) = ftyp_brand_slice(&huge_box).unwrap();
    assert_eq!(capped.len(), 512 - 8);
}

#[test]
fn meta_fullbox_bounds_nested_meta_and_duplicates() {
    let budget = ResourceBudget::default();
    for len in [0usize, 1, 3] {
        let mut g = guard_from_budget(&budget);
        assert!(parse_meta_box(&vec![0u8; len], 0, &budget, &mut g).is_err());
    }
    // Unsupported meta version.
    let mut g = guard_from_budget(&budget);
    assert!(parse_meta_box(&[1, 0, 0, 0], 0, &budget, &mut g).is_err());

    // Valid version 0 with 24-bit flags.
    let mut g = guard_from_budget(&budget);
    let m = parse_meta_box(&[0, 0x12, 0x34, 0x56], 0, &budget, &mut g).unwrap();
    assert_eq!(m.version, 0);
    assert_eq!(m.flags, 0x0012_3456);

    // Nested meta rejected with CycleDetected.
    let inner = full_box(b"meta", 0, 0, &[]);
    let outer = full_box(b"meta", 0, 0, &inner);
    assert!(matches!(
        parse_container(&outer, &budget),
        Err(ImgError::CycleDetected { .. })
    ));

    // Duplicate moov rejected.
    let mut dup_moov = bmff_box(b"moov", &[]);
    dup_moov.extend_from_slice(&bmff_box(b"moov", &[]));
    let err = parse_container(&dup_moov, &budget).unwrap_err();
    assert!(err.to_string().contains("duplicate"), "got: {err}");

    // Duplicate iinf / iloc / iref rejected.
    for dup in [
        full_box(b"iinf", 0, 0, &0u16.to_be_bytes()),
        full_box(b"iloc", 0, 0, &[0x44, 0x00, 0x00, 0x00]),
        full_box(b"iref", 0, 0, &[]),
    ] {
        let mut mb = dup.clone();
        mb.extend_from_slice(&dup);
        let c = full_box(b"meta", 0, 0, &mb);
        let err = parse_container(&c, &budget).unwrap_err();
        assert!(err.to_string().contains("duplicate"), "got: {err}");
    }
}

#[test]
fn full_container_meta_items_properties_and_mdat_roundtrip() {
    let budget = ResourceBudget::default();

    let ftyp = bmff_box(b"ftyp", b"avif\x00\x00\x00\x00avifmif1");
    let hdlr = full_box(b"hdlr", 0, 0, b"\x00\x00\x00\x00pict\x00\x00\x00\x00");
    let pitm = full_box(b"pitm", 1, 0, &1u32.to_be_bytes());
    let idat = bmff_box(b"idat", b"IDAT_PART_A_PART_B");

    let infe1 = full_box(b"infe", 2, 0, b"\x00\x01\x00\x00av01");
    let infe2 = full_box(b"infe", 3, 0, b"\x00\x00\x00\x02\x00\x00av01");
    let mut iinf_body = 2u16.to_be_bytes().to_vec();
    iinf_body.extend_from_slice(&infe1);
    iinf_body.extend_from_slice(&infe2);
    let iinf = full_box(b"iinf", 0, 0, &iinf_body);

    // iloc v1: item 1 single extent in idat, item 2 two extents in idat.
    let mut iloc_body = vec![0x44, 0x00]; // offset_size=4, length_size=4, base=0, index=0
    iloc_body.extend_from_slice(&2u16.to_be_bytes());
    // item 1: construction_method=1 (idat), dref=0, 1 extent (0, 11)
    iloc_body.extend_from_slice(&1u16.to_be_bytes());
    iloc_body.extend_from_slice(&1u16.to_be_bytes());
    iloc_body.extend_from_slice(&0u16.to_be_bytes());
    iloc_body.extend_from_slice(&1u16.to_be_bytes());
    iloc_body.extend_from_slice(&0u32.to_be_bytes());
    iloc_body.extend_from_slice(&11u32.to_be_bytes());
    // item 2: construction_method=1 (idat), dref=0, 2 extents (0, 4) + (12, 0=to-EOF)
    iloc_body.extend_from_slice(&2u16.to_be_bytes());
    iloc_body.extend_from_slice(&1u16.to_be_bytes());
    iloc_body.extend_from_slice(&0u16.to_be_bytes());
    iloc_body.extend_from_slice(&2u16.to_be_bytes());
    iloc_body.extend_from_slice(&0u32.to_be_bytes());
    iloc_body.extend_from_slice(&4u32.to_be_bytes());
    iloc_body.extend_from_slice(&12u32.to_be_bytes());
    iloc_body.extend_from_slice(&0u32.to_be_bytes());
    let iloc = full_box(b"iloc", 1, 0, &iloc_body);

    let mut ipco_body = Vec::new();
    ipco_body.extend_from_slice(&full_box(
        b"ispe",
        0,
        0,
        b"\x00\x00\x00\x10\x00\x00\x00\x08",
    ));
    ipco_body.extend_from_slice(&full_box(b"pixi", 0, 0, &[3, 10, 10, 10]));
    ipco_body.extend_from_slice(&bmff_box(b"colr", b"nclx\x00\x01\x00\x0d\x00\x06\x80"));
    ipco_body.extend_from_slice(&full_box(b"auxC", 0, 0, b"urn:example:alpha\0"));
    ipco_body.extend_from_slice(&bmff_box(b"av1C", &[0x81, 0x00, 0x00, 0x00]));
    let ipco = bmff_box(b"ipco", &ipco_body);

    // Wide-index ipma (flags = 1), version 1.
    let mut ipma_body = 1u32.to_be_bytes().to_vec();
    ipma_body.extend_from_slice(&2u32.to_be_bytes()); // item 2
    ipma_body.push(2);
    ipma_body.extend_from_slice(&0x8004u16.to_be_bytes()); // essential auxC
    ipma_body.extend_from_slice(&0x0000u16.to_be_bytes()); // ignored 0 index
    let ipma = full_box(b"ipma", 1, 1, &ipma_body);

    let mut iprp_body = ipco;
    iprp_body.extend_from_slice(&ipma);
    let iprp = bmff_box(b"iprp", &iprp_body);

    // Valid auxl (2 -> 1) + prem (1 -> 2) must NOT be flagged as a cycle.
    let mut iref_body = iref_entry_v0(b"auxl", 2, &[1]);
    iref_body.extend_from_slice(&iref_entry_v0(b"prem", 1, &[2]));
    iref_body.extend_from_slice(&iref_entry_v0(b"thmb", 3, &[1]));
    let iref = full_box(b"iref", 0, 0, &iref_body);

    let mut meta_body = Vec::new();
    for part in [hdlr, pitm, idat, iinf, iloc, iprp, iref] {
        meta_body.extend_from_slice(&part);
    }
    let mut file = ftyp;
    file.extend_from_slice(&full_box(b"meta", 0, 0, &meta_body));
    file.extend_from_slice(&bmff_box(b"moov", b"MOOV"));
    file.extend_from_slice(&bmff_box(b"mdat", b"DATA1"));
    file.extend_from_slice(&bmff_box(b"mdat", b"DATA2"));

    let c = parse_container(&file, &budget).unwrap();
    assert!(c.ftyp.unwrap().has_brand(b"mif1"));
    assert_eq!(c.moov.unwrap().0, b"MOOV");
    assert_eq!(c.mdat.len(), 2);
    assert_eq!(c.mdat[0].0, b"DATA1");
    assert_eq!(c.mdat[1].0, b"DATA2");

    let meta = c.meta.unwrap();
    assert_eq!(meta.handler_type, Some(*b"pict"));
    assert_eq!(meta.primary_item_id, Some(1));
    assert_eq!(meta.item_types.get(&1), Some(b"av01"));
    assert_eq!(meta.item_types.get(&2), Some(b"av01"));
    assert_eq!(
        meta.properties[0],
        ItemProperty::Ispe {
            width: 16,
            height: 8
        }
    );
    assert_eq!(meta.properties[1], ItemProperty::Pixi(&[10, 10, 10]));
    assert_eq!(
        meta.properties[2],
        ItemProperty::ColrNclx(NclxColor {
            primaries: 1,
            transfer: 13,
            matrix: 6,
            full_range: true,
        })
    );
    assert!(matches!(
        meta.properties[4],
        ItemProperty::Other {
            fourcc: [b'a', b'v', b'1', b'C'],
            body: [0x81, 0, 0, 0],
            ..
        }
    ));
    assert_eq!(meta.item_aux_type(2).unwrap(), Some("urn:example:alpha"));
    assert_eq!(meta.other_refs, vec![(*b"thmb", 3, 1)]);

    let d1 = meta.read_item_data(&file, 1, &budget).unwrap();
    assert!(matches!(d1, Cow::Borrowed(b"IDAT_PART_A")));
    assert_eq!(meta.item_byte_len(&file, 1).unwrap(), 11);

    let d2 = meta.read_item_data(&file, 2, &budget).unwrap();
    assert_eq!(d2.as_ref(), b"IDATPART_B");
    assert_eq!(meta.item_byte_len(&file, 2).unwrap(), 10);
}

#[test]
fn iloc_overflow_truncation_and_property_errors() {
    let budget = ResourceBudget::default();

    let make_iloc_v0_8 = |base: u64, off: u64, len: u64| {
        let mut b = vec![0x88, 0x80]; // off=8, len=8, base=8
        b.extend_from_slice(&1u16.to_be_bytes());
        b.extend_from_slice(&1u16.to_be_bytes()); // item_id
        b.extend_from_slice(&0u16.to_be_bytes()); // dref
        b.extend_from_slice(&base.to_be_bytes());
        b.extend_from_slice(&1u16.to_be_bytes()); // ext_count
        b.extend_from_slice(&off.to_be_bytes());
        b.extend_from_slice(&len.to_be_bytes());
        full_box(b"meta", 0, 0, &full_box(b"iloc", 0, 0, &b))
    };
    assert!(matches!(
        parse_container(&make_iloc_v0_8(u64::MAX, 1, 0), &budget),
        Err(ImgError::IntegerOverflow { .. })
    ));
    assert!(matches!(
        parse_container(&make_iloc_v0_8(10, 10, u64::MAX - 5), &budget),
        Err(ImgError::IntegerOverflow { .. })
    ));

    // Truncated extent table claiming 65535 extents fails cleanly with Malformed before alloc.
    let mut trunc = vec![0x44, 0x00];
    trunc.extend_from_slice(&1u16.to_be_bytes());
    trunc.extend_from_slice(&1u16.to_be_bytes());
    trunc.extend_from_slice(&0u16.to_be_bytes());
    trunc.extend_from_slice(&u16::MAX.to_be_bytes());
    let wide = ResourceBudget {
        max_ifd_entries: 100_000,
        max_live_bytes: 128,
        ..ResourceBudget::default()
    };
    let err = parse_container(
        &full_box(b"meta", 0, 0, &full_box(b"iloc", 0, 0, &trunc)),
        &wide,
    )
    .unwrap_err();
    assert!(
        matches!(err, ImgError::MalformedContainer { .. }),
        "got: {err}"
    );

    // Invalid iloc field size and unsupported version.
    assert!(
        parse_container(
            &full_box(b"meta", 0, 0, &full_box(b"iloc", 0, 0, &[0x24, 0, 0, 0])),
            &budget
        )
        .is_err()
    );
    assert!(
        parse_container(
            &full_box(b"meta", 0, 0, &full_box(b"iloc", 3, 0, &[0x44, 0, 0, 0])),
            &budget
        )
        .is_err()
    );

    // Property validators.
    assert!(parse_pitm(&[2, 0, 0, 0, 0, 1], 0).is_err());
    assert!(parse_hdlr(&[0u8; 11], 0).is_err());
    assert!(parse_ispe(&[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4], 0, 8, &budget).is_err());
    assert!(parse_pixi(&[0, 0, 0, 0, 3, 8, 8], 0).is_err());
    let mut meta_bytes = 0u64;
    let tight = ResourceBudget {
        max_metadata_bytes: 3,
        ..ResourceBudget::default()
    };
    assert!(parse_colr(b"prof1234", 0, &mut meta_bytes, &tight).is_err());
    meta_bytes = 0;
    assert_eq!(
        parse_colr(b"rICCabc", 0, &mut meta_bytes, &tight).unwrap(),
        ColrBox::Icc(b"abc")
    );
    meta_bytes = 0;
    assert!(parse_urn_full_box(&[0, 0, 0], 0, "auxC", &mut meta_bytes, &budget).is_err());
    assert!(
        parse_urn_full_box(&[0, 0, 0, 0, 0xFF, 0], 0, "auxC", &mut meta_bytes, &budget).is_err()
    );
}

#[test]
fn iref_cycles_and_depth_limits() {
    let budget = ResourceBudget {
        max_recursion_depth: 128,
        ..ResourceBudget::default()
    };

    // Self-loop and 2-hop / 3-hop cycles.
    for (tag, pairs) in [
        (b"dimg", vec![(1, 1)]),
        (b"dimg", vec![(1, 2), (2, 1)]),
        (b"auxl", vec![(1, 2), (2, 3), (3, 1)]),
        (b"cdsc", vec![(10, 20), (20, 10)]),
        (b"prem", vec![(4, 5), (5, 4)]),
    ] {
        let mut ib = Vec::new();
        for (f, t) in pairs {
            ib.extend_from_slice(&iref_entry_v0(tag, f, &[t]));
        }
        let c = full_box(b"meta", 0, 0, &full_box(b"iref", 0, 0, &ib));
        assert!(
            matches!(
                parse_container(&c, &budget),
                Err(ImgError::CycleDetected { .. })
            ),
            "tag={tag:?}"
        );
    }

    // Chain of 32 edges passes; 33 edges fails (ascending and descending IDs).
    for (len, expect_ok) in [(32u16, true), (33u16, false)] {
        for descending in [false, true] {
            let mut ib = Vec::new();
            for i in 1..=len {
                let (f, t) = if descending { (i + 1, i) } else { (i, i + 1) };
                ib.extend_from_slice(&iref_entry_v0(b"dimg", f, &[t]));
            }
            let c = full_box(b"meta", 0, 0, &full_box(b"iref", 0, 0, &ib));
            let res = parse_container(&c, &budget);
            assert_eq!(
                res.is_ok(),
                expect_ok,
                "len={len} desc={descending} res={res:?}"
            );
        }
    }

    // check_iref_acyclic max_depth == 0 and > MAX_IREF_EDGES cap.
    assert!(check_iref_acyclic(&mut vec![(1, 2)], 0, 0, 0).is_err());
    let mut too_many = vec![(1u32, 2u32); MAX_IREF_EDGES + 1];
    assert!(matches!(
        check_iref_acyclic(&mut too_many, 32, 0, 0),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::IfdEntries,
            ..
        })
    ));
}

#[test]
fn tiff_and_riff_container_helpers() {
    let classic_le = [b'I', b'I', 42, 0, 16, 0, 0, 0];
    let hdr = parse_tiff_header(&classic_le).unwrap();
    assert!(!hdr.big_endian && !hdr.is_bigtiff && hdr.first_ifd == 16);
    assert_eq!(
        (
            hdr.header_len(),
            hdr.inline_cap(),
            hdr.count_len(),
            hdr.entry_len(),
            hdr.offset_len()
        ),
        (8, 4, 2, 12, 4)
    );
    assert_eq!(
        parse_tiff_header_prefix(&classic_le).unwrap(),
        TiffHeaderPrefix::Classic(hdr)
    );

    let big_be = [b'M', b'M', 0, 43, 0, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 32];
    let bh = parse_tiff_header(&big_be).unwrap();
    assert!(bh.big_endian && bh.is_bigtiff && bh.first_ifd == 32);
    assert_eq!(
        (
            bh.header_len(),
            bh.inline_cap(),
            bh.count_len(),
            bh.entry_len(),
            bh.offset_len()
        ),
        (16, 8, 8, 20, 8)
    );
    assert_eq!(
        parse_tiff_header_prefix(big_be.first_chunk::<8>().unwrap()).unwrap(),
        TiffHeaderPrefix::BigTiff { big_endian: true }
    );
    assert!(parse_tiff_header(b"XX").is_err());
    assert!(parse_tiff_header(&[b'I', b'I', 99, 0, 0, 0, 0, 0]).is_err());
    assert!(parse_tiff_header(&[b'I', b'I', 43, 0, 4, 0, 0, 0]).is_err());
    assert_eq!(tiff_field_type_size(1), 1);
    assert_eq!(tiff_field_type_size(3), 2);
    assert_eq!(tiff_field_type_size(4), 4);
    assert_eq!(tiff_field_type_size(16), 8);
    assert_eq!(tiff_field_type_size(999), 1);

    // RIFF: WEBP with odd-length padded chunk + odd-length trailing chunk without pad byte.
    let mut riff = Vec::new();
    riff.extend_from_slice(b"RIFF");
    riff.extend_from_slice(&0u32.to_le_bytes());
    riff.extend_from_slice(b"WEBP");
    riff.extend_from_slice(b"ODD1");
    riff.extend_from_slice(&3u32.to_le_bytes());
    riff.extend_from_slice(b"abc\0");
    riff.extend_from_slice(b"ODD2");
    riff.extend_from_slice(&1u32.to_le_bytes());
    riff.extend_from_slice(b"z");
    let payload_size = (riff.len() - 8) as u32;
    riff[4..8].copy_from_slice(&payload_size.to_le_bytes());

    assert!(is_riff_form(&riff, b"WEBP"));
    assert!(!is_riff_form(&riff, b"WAVE"));
    let rh = parse_riff_header(&riff, Some(b"WEBP"), true).unwrap();
    assert_eq!(rh.end_offset, riff.len() as u64);
    assert!(parse_riff_header(&riff, Some(b"WAVE"), true).is_err());
    assert!(parse_riff_header(&riff[..12], Some(b"WEBP"), true).is_err());
    assert!(parse_riff_header(&riff[..12], Some(b"WEBP"), false).is_ok());
    assert!(parse_riff_header(b"RIFF\x03\x00\x00\x00WEBP", Some(b"WEBP"), false).is_err());

    let budget = ResourceBudget::default();
    let c1 = next_riff_chunk(&riff, 12, riff.len(), 0, &budget).unwrap();
    assert_eq!(&c1.fourcc, b"ODD1");
    assert_eq!(c1.payload, b"abc");
    assert_eq!(c1.next_offset, 24);
    let c2 = next_riff_chunk(&riff, c1.next_offset, riff.len(), 0, &budget).unwrap();
    assert_eq!(&c2.fourcc, b"ODD2");
    assert_eq!(c2.payload, b"z");
    assert_eq!(c2.next_offset, riff.len());
    assert!(next_riff_chunk(&riff, 20, 12, 0, &budget).is_err());
    assert!(next_riff_chunk(&riff, 12, riff.len() + 1, 0, &budget).is_err());
    let tight = ResourceBudget {
        max_chunk_bytes: 2,
        ..ResourceBudget::default()
    };
    assert!(next_riff_chunk(&riff, 12, riff.len(), 0, &tight).is_err());
}
