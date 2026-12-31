#![no_main]
#![forbid(unsafe_code)]

use libfuzzer_sys::{Corpus, fuzz_target};
use libimg_core::xmp::{XmpDocument, merge_xmp_disjoint};
use libimg_core::{
    AlphaMode, ChannelLayout, Cicp, ColorLabelMap, KeywordDelimiter, KeywordEscapeMode,
    MetadataPolicy, ResourceBudget, convert_hierarchical_keyword, convert_hierarchical_keywords,
    join_hierarchical_keyword, scrub_xmp, scrub_xmp_preserving_gain_map,
    split_hierarchical_keyword,
};
use libimg_fuzz::{
    MAX_META_FUZZ_INPUT_BYTES, clamped_parser_budget, parser_fuzz_budget, truncate_utf8,
};
use libimg_ops::{
    ClutInterpolation, ColorProfile, ColorTransform, ColorTransformOptions, ProfileColorSpace,
    RenderingIntent, inspect_icc_profile,
};
use libimg_raw::{
    DngCameraProfile, LensCorrectionProfile, OpcodePolicy, apply_opcode_list_raw_u16,
    apply_opcode_list_rgba_f32, encode_opcode_list, parse_opcode_list, validate_opcode_list_header,
};

fn exercise_icc(bytes: &[u8], flags: u8, budget: &ResourceBudget) {
    if let Ok(summary) = inspect_icc_profile(bytes, budget) {
        assert!((bytes.len() as u64) <= budget.max_metadata_bytes);
        let _ = format!("{summary:?}");
    }

    if bytes.len() >= 4 {
        let cicp = Cicp {
            color_primaries: bytes[0],
            transfer_characteristics: bytes[1],
            matrix_coefficients: bytes[2],
            full_range: bytes[3] & 1 != 0,
        };
        let _ = ColorProfile::from_cicp(cicp);
    }

    let Ok(profile) = ColorProfile::from_icc(bytes, budget) else {
        return;
    };
    assert!((bytes.len() as u64) <= budget.max_metadata_bytes);
    assert_eq!(profile.raw_icc_bytes(), Some(bytes));
    let _ = profile.rendering_intent();
    let _ = profile.to_icc_bytes();
    let _ = profile.to_color_info(AlphaMode::Straight, budget);
    let srgb = ColorProfile::srgb();
    let _ = profile.is_equivalent_to(&srgb);
    assert!(profile.is_equivalent_to(&profile));

    let intent = match flags & 3 {
        0 => RenderingIntent::Perceptual,
        1 => RenderingIntent::RelativeColorimetric,
        2 => RenderingIntent::Saturation,
        _ => RenderingIntent::AbsoluteColorimetric,
    };
    let interpolation = if flags & 4 != 0 {
        ClutInterpolation::Trilinear
    } else {
        ClutInterpolation::Tetrahedral
    };
    let opts = ColorTransformOptions {
        rendering_intent: intent,
        interpolation,
    };
    let alpha = if flags & 8 != 0 {
        AlphaMode::Premultiplied
    } else {
        AlphaMode::Straight
    };

    if let Ok(xf) = ColorTransform::new_with_options(&profile, &srgb, opts, budget) {
        assert!(xf.scratch_bytes() <= budget.max_live_bytes);
        match profile.color_space() {
            ProfileColorSpace::Cmyk => {
                let src = [
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.25,
                    0.5,
                    0.75,
                    0.1,
                    1.0,
                    1.0,
                    1.0,
                    1.0,
                    -0.5,
                    2.0,
                    f32::NAN,
                    f32::INFINITY,
                ];
                let mut dst = [0.0f32; 16];
                let _ = xf.apply_f32(
                    &src,
                    ChannelLayout::Cmyk,
                    &mut dst,
                    ChannelLayout::Rgba,
                    alpha,
                );
            }
            ProfileColorSpace::Gray => {
                let src = [0.0, 0.5, 1.0, f32::NAN];
                let mut dst = [0.0f32; 12];
                let _ = xf.apply_f32(
                    &src,
                    ChannelLayout::Gray,
                    &mut dst,
                    ChannelLayout::Rgb,
                    alpha,
                );
            }
            ProfileColorSpace::Rgb => {
                let mut px = [
                    [0.0, 0.0, 0.0, 0.25],
                    [0.25, 0.5, 0.75, 1.0],
                    [1.0, 1.0, 1.0, 0.0],
                    [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.5],
                ];
                if xf.apply_rgba_f32_in_place(&mut px, alpha).is_ok() {
                    assert_eq!(px[0][3].to_bits(), 0.25f32.to_bits());
                    assert_eq!(px[1][3].to_bits(), 1.0f32.to_bits());
                }
            }
        }
    }
    if flags & 16 != 0
        && let Ok(rev) = ColorTransform::new_with_options(&srgb, &profile, opts, budget)
    {
        assert!(rev.scratch_bytes() <= budget.max_live_bytes);
        let mut px = [[0.2, 0.4, 0.6, 1.0]];
        let _ = rev.apply_rgba_f32_in_place(&mut px, AlphaMode::Straight);
    }
}

fn exercise_xmp_and_sidecar(bytes: &[u8], flags: u8, budget: &ResourceBudget) {
    let policy = match flags & 3 {
        0 => MetadataPolicy::KeepAll,
        1 => MetadataPolicy::web_safe(),
        2 => MetadataPolicy::WebSafe {
            strip_gps: flags & 4 != 0,
            strip_serial: flags & 8 != 0,
            strip_private_xmp: flags & 16 != 0,
            keep_copyright: flags & 32 != 0,
            keep_icc_cicp: flags & 64 != 0,
        },
        _ => MetadataPolicy::StripAllExceptColor,
    };

    if let Ok(Some(scrubbed)) = scrub_xmp(bytes, policy, budget) {
        assert!((scrubbed.len() as u64) <= budget.max_metadata_bytes);
    }
    if let Ok(Some(scrubbed)) = scrub_xmp_preserving_gain_map(bytes, policy, budget) {
        assert!((scrubbed.len() as u64) <= budget.max_metadata_bytes);
    }

    if let Ok(doc) = XmpDocument::parse(bytes, budget) {
        assert!((bytes.len() as u64) <= budget.max_metadata_bytes);
        assert!(doc.metadata.validate().is_ok());
        assert!(doc.crs.validate().is_ok());
        if let Ok(xml) = doc.to_xml_with_budget(budget) {
            assert!((xml.len() as u64) <= budget.max_metadata_bytes);
        }
        let _ = doc.redact(policy, budget);
        if let Ok(merged) = merge_xmp_disjoint(&doc, &doc, &doc, budget) {
            assert!(merged.is_clean());
            assert!(!merged.has_conflicts());
        }
    }

    // Three-way merge on NUL-separated (base, ours, theirs) packets when present.
    let mut parts = bytes.splitn(3, |&b| b == 0);
    if let (Some(b_raw), Some(o_raw), Some(t_raw)) = (parts.next(), parts.next(), parts.next())
        && let (Ok(base), Ok(ours), Ok(theirs)) = (
            XmpDocument::parse(b_raw, budget),
            XmpDocument::parse(o_raw, budget),
            XmpDocument::parse(t_raw, budget),
        )
        && let Ok(merged) = merge_xmp_disjoint(&base, &ours, &theirs, budget)
    {
        assert_eq!(merged.is_clean(), !merged.has_conflicts());
        let _ = merged.document.to_xml_with_budget(budget);
    }

    if let Ok(text) = std::str::from_utf8(bytes) {
        let (from, to) = if flags & 4 != 0 {
            (KeywordDelimiter::Slash, KeywordDelimiter::Pipe)
        } else {
            (KeywordDelimiter::Pipe, KeywordDelimiter::Slash)
        };
        let mode = if flags & 8 != 0 {
            KeywordEscapeMode::WarnOnly
        } else {
            KeywordEscapeMode::Escape
        };
        let short = truncate_utf8(text, 2048);
        let segs = split_hierarchical_keyword(short, from, mode);
        let joined = join_hierarchical_keyword(&segs, from, mode);
        if mode == KeywordEscapeMode::Escape {
            assert_eq!(split_hierarchical_keyword(&joined, from, mode), segs);
        }
        let _ = convert_hierarchical_keyword(short, from, to, mode, budget);
        let items: Vec<&str> = short.lines().take(32).collect();
        if let Ok(report) = convert_hierarchical_keywords(&items, from, to, mode, budget) {
            let _ = (report.has_warnings(), report.has_collisions());
        }
        let entries: Vec<(u8, &str)> = items
            .iter()
            .take(12)
            .enumerate()
            .map(|(i, s)| ((i as u8).wrapping_add(flags & 15), *s))
            .collect();
        if let Ok(map) = ColorLabelMap::from_entries(entries) {
            for e in map.entries() {
                assert_eq!(
                    map.urgency_to_label(e.urgency).ok().flatten(),
                    Some(e.label.as_str())
                );
                assert_eq!(map.label_to_urgency(&e.label), Some(e.urgency));
            }
        }
    }
}

fn exercise_dcp_and_opcodes(bytes: &[u8], flags: u8, budget: &ResourceBudget) {
    if let Ok(dcp) = DngCameraProfile::from_dcp_bytes(bytes, budget) {
        assert!(dcp.validate().is_ok());
        let neutral = [
            f32::from((flags & 7) + 1) * 0.125,
            1.0,
            f32::from(((flags >> 3) & 7) + 1) * 0.125,
        ];
        if let Ok(xf) = dcp.resolve_transform_with_tone_curve(neutral, flags & 64 != 0) {
            let _ = xf.apply_pixel([0.0, 0.0, 0.0, 1.0]);
            let _ = xf.apply_pixel([0.25, 0.5, 0.75, 0.5]);
            let _ = xf.apply_pixel([f32::NAN, f32::INFINITY, -1.0, 1.0]);
        }
        let _ = dcp.to_dcp_bytes();
    }

    if let Ok(text) = std::str::from_utf8(bytes)
        && text.len() <= 16 * 1024
    {
        if let Ok(dcp) = DngCameraProfile::from_toml_str(text) {
            assert!(dcp.validate().is_ok());
            let _ = dcp.resolve_transform([0.5, 1.0, 0.75]);
        }
        if let Ok(lens) = LensCorrectionProfile::from_toml_str(text) {
            assert!(lens.validate().is_ok());
            let _ = (lens.has_geometric_warp(), lens.is_identity());
            let _ = lens.to_toml_string();
        }
    }

    if bytes.len() >= 4 {
        let hdr = [bytes[0], bytes[1], bytes[2], bytes[3]];
        let _ = validate_opcode_list_header(hdr, bytes.len() as u64, Some(0));
    }

    let policy = OpcodePolicy {
        ignore_if_optional: flags & 1 != 0,
        is_preview: flags & 2 != 0,
    };
    let base_offset = if flags & 4 != 0 { Some(16) } else { None };
    if let Ok(list) = parse_opcode_list(bytes, base_offset, policy, budget) {
        let _ = encode_opcode_list(&list);
        if list.entries.len() <= 16 {
            let mut raw = vec![2048u16; 8 * 8];
            if let Ok((nw, nh, _, _)) =
                apply_opcode_list_raw_u16(8, 8, 4095, &mut raw, &list, policy, budget)
            {
                assert!(nw <= 8 && nh <= 8);
                assert_eq!(raw.len(), (nw as usize) * (nh as usize));
                assert!(raw.iter().all(|&v| v <= 4095));
            }
            let mut rgba = vec![[0.25f32, 0.5, 0.75, 0.4]; 8 * 8];
            if let Ok((nw, nh, _, _)) =
                apply_opcode_list_rgba_f32(8, 8, &mut rgba, &list, policy, budget)
            {
                assert!(nw <= 8 && nh <= 8);
                assert_eq!(rgba.len(), (nw as usize) * (nh as usize));
            }
        }
    }
}

fuzz_target!(|data: &[u8]| -> Corpus {
    if data.len() > MAX_META_FUZZ_INPUT_BYTES {
        return Corpus::Reject;
    }

    let standard = parser_fuzz_budget();
    let flags = data.first().copied().unwrap_or(0);

    // Always try raw bytes directly so unmodified ICC/XMP/DCP/opcode/TOML seeds hit immediately.
    exercise_icc(data, flags, &standard);
    exercise_xmp_and_sidecar(data, flags, &standard);
    exercise_dcp_and_opcodes(data, flags, &standard);

    // Also run under a fuzzer-clamped tight budget when prefixed with a 5-byte selector header.
    if data.len() >= 5 {
        let mode = data[0];
        let clamped = clamped_parser_budget(&data[1..5]);
        let payload = &data[5..];
        match mode % 3 {
            0 => exercise_icc(payload, mode, &clamped),
            1 => exercise_xmp_and_sidecar(payload, mode, &clamped),
            _ => exercise_dcp_and_opcodes(payload, mode, &clamped),
        }
    }

    Corpus::Keep
});
