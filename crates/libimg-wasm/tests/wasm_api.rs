#![forbid(unsafe_code)]

use libimg_core::{BudgetKind, ResourceBudget};
use libimg_wasm::{
    WasmEngine, WasmError, WasmResourceBudget, active_profile_name, apply_op_chain_rgba8_raw,
    decode_to_rgba8_raw, develop_dng_to_rgba8_raw, enabled_codec_ids, encode_from_rgba8_raw,
    probe_bytes_raw, supported_codecs_json,
};

fn sample_rgba8(width: u32, height: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity((width * height * 4) as usize);
    for y in 0..height {
        for x in 0..width {
            let r = ((x * 37 + y * 13) % 256) as u8;
            let g = ((x * 19 + y * 43) % 256) as u8;
            let b = ((x * 7 + y * 61) % 256) as u8;
            let a = if (x + y) % 5 == 0 { 200 } else { 255 };
            out.extend_from_slice(&[r, g, b, a]);
        }
    }
    out
}

fn sample_opaque_rgba8(width: u32, height: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity((width * height * 4) as usize);
    for y in 0..height {
        for x in 0..width {
            let r = ((x * 31 + y * 17) % 256) as u8;
            let g = ((x * 23 + y * 41) % 256) as u8;
            let b = ((x * 11 + y * 59) % 256) as u8;
            out.extend_from_slice(&[r, g, b, 255]);
        }
    }
    out
}

#[test]
fn profile_metadata_matches_enabled_features() {
    let profile = active_profile_name();
    let codecs = enabled_codec_ids();
    let json_codecs: Vec<String> = serde_json::from_str(&supported_codecs_json()).unwrap();
    assert_eq!(
        codecs.iter().map(|s| (*s).to_owned()).collect::<Vec<_>>(),
        json_codecs
    );

    if cfg!(all(
        feature = "exr",
        feature = "tiff",
        feature = "dng",
        feature = "raw",
        feature = "bmp",
        feature = "tga",
        feature = "hdr",
        feature = "ico",
        feature = "avif",
        feature = "farbfeld",
        feature = "dds",
        feature = "psd",
        feature = "jxl",
        feature = "webp",
        feature = "gif",
        feature = "qoi",
        feature = "pnm",
        feature = "png",
        feature = "jpeg",
        feature = "jpeg_encode",
        feature = "frames"
    )) {
        assert_eq!(profile, "full_raw_hdr");
        assert!(codecs.contains(&"exr"));
        assert!(codecs.contains(&"tiff"));
        assert!(codecs.contains(&"dng"));
        assert!(codecs.contains(&"raw"));
        assert!(codecs.contains(&"webp"));
        for id in [
            "bmp", "tga", "hdr", "ico", "avif", "farbfeld", "dds", "psd", "jxl",
        ] {
            assert!(codecs.contains(&id), "missing {id} in full_raw_hdr");
        }
    } else if cfg!(all(
        feature = "webp",
        feature = "gif",
        feature = "qoi",
        feature = "pnm",
        feature = "png",
        feature = "jpeg",
        feature = "jpeg_encode",
        feature = "frames"
    )) {
        assert_eq!(profile, "web_default");
        assert!(codecs.contains(&"png"));
        assert!(codecs.contains(&"jpeg"));
        assert!(codecs.contains(&"webp"));
        assert!(codecs.contains(&"gif"));
        assert!(codecs.contains(&"qoi"));
        assert!(codecs.contains(&"pnm"));
        assert!(!codecs.contains(&"exr"));
        assert!(!codecs.contains(&"tiff"));
        assert!(!codecs.contains(&"dng"));
        for id in [
            "bmp", "tga", "hdr", "ico", "avif", "farbfeld", "dds", "psd", "jxl",
        ] {
            assert!(!codecs.contains(&id), "{id} must stay out of web_default");
        }
    } else {
        assert_eq!(profile, "minimal");
        assert_eq!(codecs, vec!["png", "jpeg"]);
        assert_eq!(
            encode_from_rgba8_raw(1, 1, &[0, 0, 0, 255], "jpeg")
                .unwrap_err()
                .code,
            "UNSUPPORTED_FEATURE"
        );
    }
}

#[test]
fn resource_budget_json_validation_and_strict_mode() {
    let def = WasmResourceBudget::new();
    let json = def.to_json_string().unwrap();
    let roundtrip = WasmResourceBudget::from_json_str(&json).unwrap();
    assert_eq!(def, roundtrip);

    let strict = WasmResourceBudget::strict();
    assert_eq!(strict.as_budget(), &ResourceBudget::strict());

    let err_syntax = WasmResourceBudget::from_json_str("{not-json").unwrap_err();
    assert_eq!(err_syntax.code, "INVALID_ARGUMENT");

    let zero_budget = ResourceBudget {
        max_live_bytes: 0,
        ..ResourceBudget::default()
    };
    let zero_json = serde_json::to_string(&zero_budget).unwrap();
    let err_zero = WasmResourceBudget::from_json_str(&zero_json).unwrap_err();
    assert_eq!(err_zero.code, "MALFORMED_CONTAINER");

    let base = ResourceBudget::default();
    let bad_order = ResourceBudget {
        max_live_bytes: base.max_total_bytes + 1,
        ..base
    };
    let order_json = serde_json::to_string(&bad_order).unwrap();
    let err_order = WasmResourceBudget::from_json_str(&order_json).unwrap_err();
    assert_eq!(err_order.code, "MALFORMED_CONTAINER");
}

#[test]
fn png_probe_decode_encode_roundtrip_and_hint_checks() {
    let rgba = sample_rgba8(8, 6);
    let encoded = encode_from_rgba8_raw(8, 6, &rgba, "png").unwrap();

    let probe = probe_bytes_raw(&encoded, None).unwrap();
    assert_eq!(probe.width(), Some(8));
    assert_eq!(probe.height(), Some(6));
    assert_eq!(probe.container(), "png");
    assert!(probe.estimated_live_bytes() >= 8 * 6 * 4);
    let probe_json: serde_json::Value =
        serde_json::from_str(&probe.to_json_string().unwrap()).unwrap();
    assert_eq!(probe_json["container"], "png");

    let decoded_auto = decode_to_rgba8_raw(&encoded, None, None).unwrap();
    assert_eq!(decoded_auto.width(), 8);
    assert_eq!(decoded_auto.height(), 6);
    assert_eq!(decoded_auto.format(), "png");
    assert_eq!(decoded_auto.rgba_slice(), rgba.as_slice());

    let decoded_hint = decode_to_rgba8_raw(&encoded, Some("png"), Some("")).unwrap();
    assert_eq!(decoded_hint.rgba_slice(), rgba.as_slice());

    // Budget rejection on preflight before pixel decode
    let mut tight = ResourceBudget::strict();
    tight.max_width = 4;
    let tight_json = serde_json::to_string(&tight).unwrap();
    let probe_err = probe_bytes_raw(&encoded, Some(&tight_json)).unwrap_err();
    assert_eq!(probe_err.code, "BUDGET_EXCEEDED");
    assert_eq!(probe_err.kind, Some(BudgetKind::Width));
    let decode_err = decode_to_rgba8_raw(&encoded, None, Some(&tight_json)).unwrap_err();
    assert_eq!(decode_err.code, "BUDGET_EXCEEDED");
    let err_json: serde_json::Value = serde_json::from_str(&decode_err.to_json()).unwrap();
    assert_eq!(err_json["error_type"], "budget_exceeded");
    assert_eq!(err_json["kind"], "width");

    // Empty / corrupted bytes never panic
    assert_eq!(
        probe_bytes_raw(&[], None).unwrap_err().code,
        "MALFORMED_CONTAINER"
    );
    assert_eq!(
        decode_to_rgba8_raw(b"not-an-image", None, None)
            .unwrap_err()
            .code,
        "UNSUPPORTED_FEATURE"
    );
    assert_eq!(
        decode_to_rgba8_raw(b"not-an-image", Some("png"), None)
            .unwrap_err()
            .code,
        "MALFORMED_CONTAINER"
    );

    // Crafted PNG IHDR dimension bomb (100_000 x 100_000) rejected on preflight before pixel alloc
    let mut bomb = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    bomb.extend_from_slice(&13u32.to_be_bytes());
    bomb.extend_from_slice(b"IHDR");
    bomb.extend_from_slice(&100_000u32.to_be_bytes());
    bomb.extend_from_slice(&100_000u32.to_be_bytes());
    bomb.extend_from_slice(&[8, 6, 0, 0, 0]); // 8-bit RGBA
    bomb.extend_from_slice(&[0u8; 4]); // dummy CRC
    let bomb_err = decode_to_rgba8_raw(&bomb, Some("png"), None).unwrap_err();
    assert_eq!(bomb_err.code, "BUDGET_EXCEEDED");

    // Real JPEG probe + decode (exercises JPEG path in minimal & higher profiles)
    #[cfg(feature = "jpeg")]
    {
        let mut jpeg_buf = Vec::new();
        let img_rgb = image::RgbImage::from_fn(8, 8, |x, y| {
            image::Rgb([((x * 32) % 256) as u8, ((y * 32) % 256) as u8, 128])
        });
        image::DynamicImage::ImageRgb8(img_rgb)
            .write_to(
                &mut std::io::Cursor::new(&mut jpeg_buf),
                image::ImageFormat::Jpeg,
            )
            .unwrap();
        let j_probe = probe_bytes_raw(&jpeg_buf, None).unwrap();
        assert_eq!(j_probe.container(), "jpeg");
        assert_eq!((j_probe.width(), j_probe.height()), (Some(8), Some(8)));
        let j_dec = decode_to_rgba8_raw(&jpeg_buf, None, None).unwrap();
        assert_eq!(j_dec.format(), "jpeg");
        assert_eq!((j_dec.width(), j_dec.height()), (8, 8));
        assert_eq!(j_dec.rgba_slice().len(), 8 * 8 * 4);
    }
}

#[test]
fn web_default_and_full_raw_hdr_codec_roundtrips_and_feature_gates() {
    let rgba = sample_rgba8(8, 8);
    let opaque = sample_opaque_rgba8(8, 8);

    #[cfg(feature = "jpeg_encode")]
    {
        let odd_rgba = sample_rgba8(15, 17);
        let jpg_bytes = encode_from_rgba8_raw(15, 17, &odd_rgba, "jpeg").unwrap();
        assert_eq!(&jpg_bytes[..2], &[0xFF, 0xD8]);
        assert_eq!(&jpg_bytes[jpg_bytes.len() - 2..], &[0xFF, 0xD9]);
        let probe = probe_bytes_raw(&jpg_bytes, None).unwrap();
        assert_eq!(probe.container(), "jpeg");
        assert_eq!((probe.width(), probe.height()), (Some(15), Some(17)));
        let dec = decode_to_rgba8_raw(&jpg_bytes, None, None).unwrap();
        assert_eq!(dec.format(), "jpeg");
        assert_eq!((dec.width(), dec.height()), (15, 17));
        assert_eq!(dec.rgba_slice().len(), 15 * 17 * 4);
        assert!(
            dec.rgba_slice()
                .as_chunks::<4>()
                .0
                .iter()
                .all(|p| p[3] == 255)
        );

        // SOF0 16-bit limit & tight buffer length errors propagate cleanly.
        assert_eq!(
            encode_from_rgba8_raw(65_536, 1, &vec![0u8; 65_536 * 4], "jpeg")
                .unwrap_err()
                .code,
            "MALFORMED_CONTAINER"
        );
    }
    #[cfg(not(feature = "jpeg_encode"))]
    {
        let err = encode_from_rgba8_raw(8, 8, &rgba, "jpeg").unwrap_err();
        assert_eq!(err.code, "UNSUPPORTED_FEATURE");
    }

    #[cfg(feature = "webp")]
    {
        let webp_bytes = encode_from_rgba8_raw(8, 8, &rgba, "webp").unwrap();
        let probe = probe_bytes_raw(&webp_bytes, None).unwrap();
        assert_eq!(probe.container(), "webp");
        let dec = decode_to_rgba8_raw(&webp_bytes, None, None).unwrap();
        assert_eq!(dec.format(), "webp");
        assert_eq!(dec.rgba_slice(), rgba.as_slice());
    }
    #[cfg(not(feature = "webp"))]
    {
        let err = encode_from_rgba8_raw(8, 8, &rgba, "webp").unwrap_err();
        assert_eq!(err.code, "UNSUPPORTED_FEATURE");
    }

    #[cfg(feature = "qoi")]
    {
        let qoi_bytes = encode_from_rgba8_raw(8, 8, &rgba, "qoi").unwrap();
        let dec = decode_to_rgba8_raw(&qoi_bytes, None, None).unwrap();
        assert_eq!(dec.format(), "qoi");
        assert_eq!(dec.rgba_slice(), rgba.as_slice());
    }
    #[cfg(not(feature = "qoi"))]
    {
        let err = encode_from_rgba8_raw(8, 8, &rgba, "qoi").unwrap_err();
        assert_eq!(err.code, "UNSUPPORTED_FEATURE");
    }

    #[cfg(feature = "pnm")]
    {
        let pnm_bytes = encode_from_rgba8_raw(8, 8, &rgba, "pnm").unwrap();
        let dec = decode_to_rgba8_raw(&pnm_bytes, None, None).unwrap();
        assert_eq!(dec.format(), "pnm");
        assert_eq!(dec.rgba_slice(), rgba.as_slice());
    }
    #[cfg(not(feature = "pnm"))]
    {
        let err = encode_from_rgba8_raw(8, 8, &rgba, "pnm").unwrap_err();
        assert_eq!(err.code, "UNSUPPORTED_FEATURE");
    }

    #[cfg(feature = "gif")]
    {
        let gif_bytes = encode_from_rgba8_raw(8, 8, &opaque, "gif").unwrap();
        let dec = decode_to_rgba8_raw(&gif_bytes, None, None).unwrap();
        assert_eq!(dec.format(), "gif");
        assert_eq!((dec.width(), dec.height()), (8, 8));
        assert_eq!(dec.rgba_slice().len(), 8 * 8 * 4);
    }
    #[cfg(not(feature = "gif"))]
    {
        let err = encode_from_rgba8_raw(8, 8, &opaque, "gif").unwrap_err();
        assert_eq!(err.code, "UNSUPPORTED_FEATURE");
    }

    #[cfg(feature = "tiff")]
    {
        let tiff_bytes = encode_from_rgba8_raw(8, 8, &rgba, "tiff").unwrap();
        let dec = decode_to_rgba8_raw(&tiff_bytes, None, None).unwrap();
        assert_eq!(dec.format(), "tiff");
        assert_eq!(dec.rgba_slice(), rgba.as_slice());
    }
    #[cfg(not(feature = "tiff"))]
    {
        let err = encode_from_rgba8_raw(8, 8, &rgba, "tiff").unwrap_err();
        assert_eq!(err.code, "UNSUPPORTED_FEATURE");
    }

    #[cfg(feature = "exr")]
    {
        let exr_bytes = encode_from_rgba8_raw(8, 8, &opaque, "exr").unwrap();
        let probe = probe_bytes_raw(&exr_bytes, None).unwrap();
        assert_eq!(probe.container(), "exr");
        let dec = decode_to_rgba8_raw(&exr_bytes, None, None).unwrap();
        assert_eq!(dec.format(), "exr");
        assert_eq!((dec.width(), dec.height()), (8, 8));
        for (a, b) in dec.rgba_slice().iter().zip(opaque.iter()) {
            assert!(
                a.abs_diff(*b) <= 2,
                "exr sRGB roundtrip delta too large: {a} vs {b}"
            );
        }
    }
    #[cfg(not(feature = "exr"))]
    {
        let err = encode_from_rgba8_raw(8, 8, &opaque, "exr").unwrap_err();
        assert_eq!(err.code, "UNSUPPORTED_FEATURE");
    }

    #[cfg(feature = "bmp")]
    {
        let bytes = encode_from_rgba8_raw(8, 8, &rgba, "bmp").unwrap();
        assert_eq!(probe_bytes_raw(&bytes, None).unwrap().container(), "bmp");
        let dec = decode_to_rgba8_raw(&bytes, None, None).unwrap();
        assert_eq!(dec.format(), "bmp");
        assert_eq!(dec.rgba_slice(), rgba.as_slice());
    }
    #[cfg(not(feature = "bmp"))]
    assert_eq!(
        encode_from_rgba8_raw(8, 8, &rgba, "bmp").unwrap_err().code,
        "UNSUPPORTED_FEATURE"
    );

    #[cfg(feature = "tga")]
    {
        let bytes = encode_from_rgba8_raw(8, 8, &rgba, "tga").unwrap();
        assert_eq!(probe_bytes_raw(&bytes, None).unwrap().container(), "tga");
        let dec = decode_to_rgba8_raw(&bytes, None, None).unwrap();
        assert_eq!(dec.format(), "tga");
        assert_eq!(dec.rgba_slice(), rgba.as_slice());
    }
    #[cfg(not(feature = "tga"))]
    assert_eq!(
        encode_from_rgba8_raw(8, 8, &rgba, "tga").unwrap_err().code,
        "UNSUPPORTED_FEATURE"
    );

    #[cfg(feature = "hdr")]
    {
        let bytes = encode_from_rgba8_raw(8, 8, &opaque, "hdr").unwrap();
        assert_eq!(probe_bytes_raw(&bytes, None).unwrap().container(), "hdr");
        let dec = decode_to_rgba8_raw(&bytes, None, None).unwrap();
        assert_eq!(dec.format(), "hdr");
        assert_eq!((dec.width(), dec.height()), (8, 8));
        // RGBE shares one 8-bit exponent across RGB in linear space (step <= max_lin / 128),
        // plus 8-bit sRGB re-quantization when converting back to RGBA8.
        let to_lin = |v: u8| -> f32 {
            let s = f32::from(v) / 255.0;
            if s <= 0.04045 {
                s / 12.92
            } else {
                ((s + 0.055) / 1.055).powf(2.4)
            }
        };
        for (got, exp) in dec
            .rgba_slice()
            .as_chunks::<4>()
            .0
            .iter()
            .zip(opaque.as_chunks::<4>().0)
        {
            let max_lin = to_lin(exp[0]).max(to_lin(exp[1])).max(to_lin(exp[2]));
            let tol = max_lin / 128.0 + 0.01;
            for c in 0..3 {
                let err = (to_lin(got[c]) - to_lin(exp[c])).abs();
                assert!(
                    err <= tol,
                    "hdr linear roundtrip delta too large: got={} exp={} err={err} tol={tol}",
                    got[c],
                    exp[c]
                );
            }
            assert_eq!(got[3], 255);
        }
    }
    #[cfg(not(feature = "hdr"))]
    assert_eq!(
        encode_from_rgba8_raw(8, 8, &opaque, "hdr")
            .unwrap_err()
            .code,
        "UNSUPPORTED_FEATURE"
    );

    #[cfg(feature = "ico")]
    {
        let bytes = encode_from_rgba8_raw(8, 8, &rgba, "ico").unwrap();
        assert_eq!(probe_bytes_raw(&bytes, None).unwrap().container(), "ico");
        let dec = decode_to_rgba8_raw(&bytes, None, None).unwrap();
        assert_eq!(dec.format(), "ico");
        assert_eq!(dec.rgba_slice(), rgba.as_slice());
    }
    #[cfg(not(feature = "ico"))]
    assert_eq!(
        encode_from_rgba8_raw(8, 8, &rgba, "ico").unwrap_err().code,
        "UNSUPPORTED_FEATURE"
    );

    #[cfg(feature = "avif")]
    {
        let bytes = encode_from_rgba8_raw(8, 8, &rgba, "avif").unwrap();
        assert_eq!(
            probe_bytes_raw(&bytes, None).unwrap().container(),
            "isobmff"
        );
        let dec = decode_to_rgba8_raw(&bytes, None, None).unwrap();
        assert_eq!(dec.format(), "avif");
        assert_eq!((dec.width(), dec.height()), (8, 8));
    }
    #[cfg(not(feature = "avif"))]
    assert_eq!(
        encode_from_rgba8_raw(8, 8, &rgba, "avif").unwrap_err().code,
        "UNSUPPORTED_FEATURE"
    );

    #[cfg(feature = "farbfeld")]
    {
        let bytes = encode_from_rgba8_raw(8, 8, &rgba, "farbfeld").unwrap();
        assert_eq!(
            probe_bytes_raw(&bytes, None).unwrap().container(),
            "farbfeld"
        );
        let dec = decode_to_rgba8_raw(&bytes, None, None).unwrap();
        assert_eq!(dec.format(), "farbfeld");
        assert_eq!((dec.width(), dec.height()), (8, 8));
        assert_eq!(dec.rgba_slice(), rgba.as_slice());
    }
    #[cfg(not(feature = "farbfeld"))]
    assert_eq!(
        encode_from_rgba8_raw(8, 8, &rgba, "farbfeld")
            .unwrap_err()
            .code,
        "UNSUPPORTED_FEATURE"
    );

    #[cfg(feature = "dds")]
    {
        let bytes = encode_from_rgba8_raw(8, 8, &rgba, "dds").unwrap();
        assert_eq!(probe_bytes_raw(&bytes, None).unwrap().container(), "dds");
        let dec = decode_to_rgba8_raw(&bytes, None, None).unwrap();
        assert_eq!(dec.format(), "dds");
        assert_eq!((dec.width(), dec.height()), (8, 8));
        assert_eq!(dec.rgba_slice(), rgba.as_slice());
    }
    #[cfg(not(feature = "dds"))]
    assert_eq!(
        encode_from_rgba8_raw(8, 8, &rgba, "dds").unwrap_err().code,
        "UNSUPPORTED_FEATURE"
    );

    assert_eq!(
        encode_from_rgba8_raw(8, 8, &rgba, "psd").unwrap_err().code,
        "UNSUPPORTED_FEATURE"
    );
}

#[test]
fn bounds_and_overflow_guards_reject_untrusted_inputs_without_panic() {
    let rgba = sample_rgba8(4, 4);

    // Zero dimensions
    assert_eq!(
        encode_from_rgba8_raw(0, 4, &[], "png").unwrap_err().code,
        "MALFORMED_CONTAINER"
    );
    assert_eq!(
        apply_op_chain_rgba8_raw(4, 0, &[], "[]", None)
            .unwrap_err()
            .code,
        "MALFORMED_CONTAINER"
    );

    // u32::MAX * u32::MAX * 4 overflow / budget rejection BEFORE indexing
    let huge_enc = encode_from_rgba8_raw(u32::MAX, u32::MAX, &[], "png").unwrap_err();
    assert!(matches!(
        huge_enc.code.as_str(),
        "BUDGET_EXCEEDED" | "INTEGER_OVERFLOW"
    ));
    let huge_op = apply_op_chain_rgba8_raw(u32::MAX, u32::MAX, &[], "[]", None).unwrap_err();
    assert!(matches!(
        huge_op.code.as_str(),
        "BUDGET_EXCEEDED" | "INTEGER_OVERFLOW"
    ));

    // Off-by-one rgba length mismatch
    assert_eq!(
        encode_from_rgba8_raw(4, 4, &rgba[..63], "png")
            .unwrap_err()
            .code,
        "MALFORMED_CONTAINER"
    );
    let mut over = rgba.clone();
    over.push(0);
    assert_eq!(
        apply_op_chain_rgba8_raw(4, 4, &over, "[]", None)
            .unwrap_err()
            .code,
        "MALFORMED_CONTAINER"
    );

    // Unknown format and unsupported encode formats
    assert_eq!(
        encode_from_rgba8_raw(4, 4, &rgba, "heic").unwrap_err().code,
        "UNSUPPORTED_FEATURE"
    );
    assert_eq!(
        encode_from_rgba8_raw(4, 4, &rgba, "psd").unwrap_err().code,
        "UNSUPPORTED_FEATURE"
    );
    #[cfg(not(feature = "jpeg_encode"))]
    assert_eq!(
        encode_from_rgba8_raw(4, 4, &rgba, "jpeg").unwrap_err().code,
        "UNSUPPORTED_FEATURE"
    );
    assert_eq!(
        encode_from_rgba8_raw(4, 4, &rgba, "").unwrap_err().code,
        "INVALID_ARGUMENT"
    );
}

#[test]
fn apply_op_chain_rgba8_supports_full_and_roi_masks() {
    let w = 6u32;
    let h = 4u32;
    let rgba = sample_rgba8(w, h);

    // Array form on full image (Op::Invert preserves alpha)
    let inverted = apply_op_chain_rgba8_raw(w, h, &rgba, r#"[{"op":"invert"}]"#, None).unwrap();
    for (src, dst) in rgba
        .as_chunks::<4>()
        .0
        .iter()
        .zip(inverted.as_chunks::<4>().0)
    {
        assert_eq!(dst, &[255 - src[0], 255 - src[1], 255 - src[2], src[3]]);
    }

    // OpChain object form with ROI rect
    let roi = apply_op_chain_rgba8_raw(
        w,
        h,
        &rgba,
        r#"{"ops":[{"op":"invert"}]}"#,
        Some(r#"{"x":2,"y":1,"width":2,"height":2}"#),
    )
    .unwrap();
    for y in 0..h {
        for x in 0..w {
            let idx = ((y * w + x) * 4) as usize;
            let src = &rgba[idx..idx + 4];
            let dst = &roi[idx..idx + 4];
            if (2..4).contains(&x) && (1..3).contains(&y) {
                assert_eq!(dst, &[255 - src[0], 255 - src[1], 255 - src[2], src[3]]);
            } else {
                assert_eq!(dst, src);
            }
        }
    }

    // Invalid ops JSON, invalid rect JSON, and RectU32 overflow
    assert_eq!(
        apply_op_chain_rgba8_raw(w, h, &rgba, "{bad", None)
            .unwrap_err()
            .code,
        "INVALID_ARGUMENT"
    );
    assert_eq!(
        apply_op_chain_rgba8_raw(w, h, &rgba, "[]", Some("{bad"))
            .unwrap_err()
            .code,
        "INVALID_ARGUMENT"
    );
    assert_eq!(
        apply_op_chain_rgba8_raw(
            w,
            h,
            &rgba,
            "[]",
            Some(r#"{"x":4294967295,"y":0,"width":1,"height":1}"#)
        )
        .unwrap_err()
        .code,
        "INTEGER_OVERFLOW"
    );

    // Tight WasmEngine budget rejects apply_op_chain_rgba8 before allocating RGBA f32 scratch
    let mut tight = ResourceBudget::strict();
    tight.max_live_bytes = 256;
    let tight_engine =
        WasmEngine::with_budget(WasmResourceBudget::from_resource_budget(tight).unwrap()).unwrap();
    let tight_err = tight_engine
        .apply_op_chain_rgba8_raw(w, h, &rgba, r#"[{"op":"invert"}]"#, None)
        .unwrap_err();
    assert_eq!(tight_err.code, "BUDGET_EXCEEDED");
}

#[test]
fn develop_dng_to_rgba8_respects_feature_gate_and_profile_toml() {
    #[cfg(feature = "dng")]
    {
        use libimg_core::{BitDepth, CfaPattern};
        use libimg_raw::{DngMetadata, DngWriteOptions, RawMosaicBuffer, encode_dng};

        let w = 16u32;
        let h = 12u32;
        let mut samples = Vec::with_capacity((w * h) as usize);
        for y in 0..h {
            for x in 0..w {
                samples.push(((x * 211 + y * 317) % 16_384) as u16);
            }
        }
        let mosaic = RawMosaicBuffer::new(w, h, CfaPattern::Rggb, BitDepth::B14, samples).unwrap();
        let meta = DngMetadata::from_mosaic(&mosaic).unwrap();
        let dng_bytes = encode_dng(&mosaic, &meta, &DngWriteOptions::default()).unwrap();

        let profile_toml = include_str!("../../../configs/cameras/dng_generic_bayer.toml");
        let developed = develop_dng_to_rgba8_raw(&dng_bytes, Some(profile_toml), None).unwrap();
        assert_eq!(developed.width(), w);
        assert_eq!(developed.height(), h);
        assert_eq!(developed.format(), "dng");
        assert_eq!(developed.rgba_slice().len(), (w * h * 4) as usize);

        // Also exercise profile_toml fallback when DNG metadata omits color tags
        let mut sparse_meta = meta;
        sparse_meta.black_level = None;
        sparse_meta.white_level = None;
        sparse_meta.as_shot_neutral = None;
        sparse_meta.color_matrix_1 = None;
        let sparse_dng = encode_dng(&mosaic, &sparse_meta, &DngWriteOptions::default()).unwrap();
        let developed_sparse =
            develop_dng_to_rgba8_raw(&sparse_dng, Some(profile_toml), None).unwrap();
        assert_eq!(
            (developed_sparse.width(), developed_sparse.height()),
            (w, h)
        );
        assert_eq!(developed_sparse.rgba_slice().len(), (w * h * 4) as usize);

        let developed_no_toml = develop_dng_to_rgba8_raw(&dng_bytes, None, None).unwrap();
        assert_eq!(
            (developed_no_toml.width(), developed_no_toml.height()),
            (w, h)
        );

        // Invalid TOML returns clean error
        let bad_toml =
            develop_dng_to_rgba8_raw(&dng_bytes, Some("not = [valid toml"), None).unwrap_err();
        assert_eq!(bad_toml.code, "MALFORMED_CONTAINER");

        // Non-DNG bytes return clean error
        let bad_bytes = develop_dng_to_rgba8_raw(b"not a dng", None, None).unwrap_err();
        assert_eq!(bad_bytes.code, "MALFORMED_CONTAINER");

        // Tight budget rejects before developing
        let mut tight = ResourceBudget::strict();
        tight.max_width = 8;
        let tight_json = serde_json::to_string(&tight).unwrap();
        let budget_err = develop_dng_to_rgba8_raw(&dng_bytes, None, Some(&tight_json)).unwrap_err();
        assert_eq!(budget_err.code, "BUDGET_EXCEEDED");
    }

    #[cfg(not(feature = "dng"))]
    {
        let err = develop_dng_to_rgba8_raw(b"II*\0", None, None).unwrap_err();
        assert_eq!(err.code, "UNSUPPORTED_FEATURE");
    }
}

#[test]
fn stateful_wasm_engine_exercises_all_methods() {
    let engine = WasmEngine::with_budget(WasmResourceBudget::strict()).unwrap();
    let rgba = sample_rgba8(6, 6);
    let png_bytes = engine.encode_from_rgba8_raw(6, 6, &rgba, "png").unwrap();
    let probe = engine.probe_bytes_raw(&png_bytes).unwrap();
    assert_eq!(probe.width(), Some(6));
    let dec = engine.decode_to_rgba8_raw(&png_bytes, Some("png")).unwrap();
    assert_eq!(dec.rgba_slice(), rgba.as_slice());

    let mul_out = engine
        .apply_op_chain_rgba8_raw(6, 6, &rgba, r#"[{"op":"invert"}]"#, None)
        .unwrap();
    assert_eq!(mul_out.len(), rgba.len());

    let dng_res = engine.develop_dng_to_rgba8_raw(b"garbage", None);
    let err: WasmError = dng_res.unwrap_err();
    if cfg!(feature = "dng") {
        assert_eq!(err.code, "MALFORMED_CONTAINER");
    } else {
        assert_eq!(err.code, "UNSUPPORTED_FEATURE");
    }
}

#[test]
fn m6_color_metadata_and_gain_map_getters() {
    let rgba = sample_rgba8(8, 8);
    let png_bytes = encode_from_rgba8_raw(8, 8, &rgba, "png").unwrap();
    let probe = probe_bytes_raw(&png_bytes, None).unwrap();
    assert!(!probe.has_gain_map());
    let dec = decode_to_rgba8_raw(&png_bytes, None, None).unwrap();
    assert_eq!(dec.color_primaries(), "srgb");
    assert_eq!(dec.transfer_function(), "srgb");
    assert!(!dec.has_gain_map());
    assert!(!dec.has_icc_profile());
    assert!(!dec.has_exif());

    #[cfg(feature = "jpeg")]
    {
        use std::sync::Arc;

        use libimg_codec::{
            GainMap, GainMapImageFormat, GainMapKind, JpegMetadata, build_minimal_exif_orientation,
            embed_jpeg_metadata,
        };
        use libimg_core::Orientation;

        let base_jpeg = include_bytes!("../../../fuzz/corpus/fuzz_decode/valid_jpeg_base.bin");
        let icc = libimg_ops::ColorProfile::display_p3()
            .to_icc_bytes()
            .unwrap();
        let exif = build_minimal_exif_orientation(Orientation::Rotate90);
        let xmp = br#"<rdf:Description xmlns:hdrgm="http://ns.adobe.com/hdr-gain-map/1.0/" hdrgm:Version="1.0"/>"#;
        let gm = GainMap {
            kind: GainMapKind::UltraHdrXmp,
            image_format: GainMapImageFormat::Jpeg,
            image_data: Arc::from(&base_jpeg[..]),
            width: None,
            height: None,
            iso_21496: None,
            xmp: Some(Arc::from(&xmp[..])),
            primary_xmp: None,
            av1c: None,
        };
        let enriched = embed_jpeg_metadata(
            base_jpeg,
            &JpegMetadata {
                icc_profile: Some(&icc),
                exif: Some(&exif),
                orientation: Some(Orientation::Rotate90),
                gain_map: Some(&gm),
            },
            &ResourceBudget::strict(),
        )
        .unwrap();

        let j_probe = probe_bytes_raw(&enriched, None).unwrap();
        assert!(j_probe.has_gain_map());
        let j_dec = decode_to_rgba8_raw(&enriched, None, None).unwrap();
        assert!(j_dec.has_gain_map());
        assert!(j_dec.has_icc_profile());
        assert!(j_dec.has_exif());
    }

    // Non-sRGB CICP (Display P3 + PQ) PNG preserves primaries and non-linear transfer label.
    {
        use libimg_core::{AlphaMode, Cicp, ColorInfo, ImageSpec, PixelFormat};

        let mut spec = ImageSpec::new(2, 2, PixelFormat::RGBA8).unwrap();
        spec.color = ColorInfo::from_cicp(
            Cicp {
                color_primaries: 12,
                transfer_characteristics: 16,
                matrix_coefficients: 0,
                full_range: true,
            },
            AlphaMode::Straight,
        );
        let pq_png = libimg_codec::encode_png(&spec, &[128u8; 16]).unwrap();
        let pq_dec = decode_to_rgba8_raw(&pq_png, None, None).unwrap();
        assert_eq!(pq_dec.color_primaries(), "display_p3");
        assert_eq!(pq_dec.transfer_function(), "pq");
    }

    #[cfg(feature = "exr")]
    {
        // Linear EXR is converted to sRGB during RGBA8 conversion, so the returned buffer
        // reports `"srgb"` transfer.
        let opaque = sample_opaque_rgba8(4, 4);
        let exr_bytes = encode_from_rgba8_raw(4, 4, &opaque, "exr").unwrap();
        let exr_dec = decode_to_rgba8_raw(&exr_bytes, None, None).unwrap();
        assert_eq!(exr_dec.transfer_function(), "srgb");
    }
}

#[cfg(feature = "raw")]
#[test]
fn develop_camera_raw_to_rgba8_decodes_and_enforces_budget() {
    use libimg_wasm::develop_camera_raw_to_rgba8_raw;

    let nef = include_bytes!("../../../fuzz/corpus/fuzz_decode/raw_nef_packed12_be.bin");
    let raf = include_bytes!("../../../fuzz/corpus/fuzz_decode/raw_raf_xtrans16.bin");
    let profile_toml = include_str!("../../../configs/cameras/dng_generic_bayer.toml");

    let dev_nef = develop_camera_raw_to_rgba8_raw(nef, None, None).unwrap();
    assert_eq!(dev_nef.format(), "raw");
    assert!(dev_nef.width() > 0 && dev_nef.height() > 0);
    assert_eq!(
        dev_nef.rgba_slice().len(),
        (dev_nef.width() * dev_nef.height() * 4) as usize
    );
    assert!(!dev_nef.has_gain_map());

    let dev_nef_prof = develop_camera_raw_to_rgba8_raw(nef, Some(profile_toml), None).unwrap();
    assert_eq!(
        (dev_nef_prof.width(), dev_nef_prof.height()),
        (dev_nef.width(), dev_nef.height())
    );

    let engine = WasmEngine::with_budget(WasmResourceBudget::strict()).unwrap();
    let dev_raf = engine.develop_camera_raw_to_rgba8_raw(raf, None).unwrap();
    assert_eq!(dev_raf.format(), "raw");
    assert!(dev_raf.width() > 0 && dev_raf.height() > 0);

    assert_eq!(
        develop_camera_raw_to_rgba8_raw(nef, Some("not = [valid toml"), None)
            .unwrap_err()
            .code,
        "MALFORMED_CONTAINER"
    );
    assert_eq!(
        develop_camera_raw_to_rgba8_raw(&[], None, None)
            .unwrap_err()
            .code,
        "MALFORMED_CONTAINER"
    );
    assert!(develop_camera_raw_to_rgba8_raw(b"not a camera raw", None, None).is_err());

    let mut tight = ResourceBudget::strict();
    tight.max_width = 1;
    let tight_json = serde_json::to_string(&tight).unwrap();
    assert_eq!(
        develop_camera_raw_to_rgba8_raw(nef, None, Some(&tight_json))
            .unwrap_err()
            .code,
        "BUDGET_EXCEEDED"
    );
}

#[test]
fn minimal_profile_excludes_frames_feature() {
    // Verify the `minimal` feature definition itself stays isolated from `frames` while still
    // allowing callers to compile `--no-default-features --features minimal,frames`.
    let manifest = include_str!("../Cargo.toml");
    let (_, after_key) = manifest
        .split_once("\nminimal = [")
        .expect("libimg-wasm Cargo.toml must define `minimal` feature");
    let (minimal_list, _) = after_key
        .split_once(']')
        .expect("`minimal` feature array must be closed");
    assert!(
        !minimal_list.contains("\"default\"")
            && !minimal_list.contains("\"frames\"")
            && !minimal_list.contains("\"web_default\"")
            && !minimal_list.contains("\"full_raw_hdr\""),
        "minimal feature must not enable frames: [{minimal_list}]"
    );
    #[cfg(all(
        feature = "minimal",
        not(all(
            feature = "webp",
            feature = "gif",
            feature = "qoi",
            feature = "pnm",
            feature = "jpeg_encode",
            feature = "frames"
        ))
    ))]
    assert_eq!(active_profile_name(), "minimal");
    #[cfg(feature = "web_default")]
    const {
        assert!(cfg!(feature = "frames"));
    }
}

#[cfg(all(feature = "frames", feature = "png"))]
#[test]
fn frames_apng_roundtrip_validation_and_budgets() {
    use libimg_wasm::{WasmImageFrame, WasmImageSequence, decode_frames_raw, encode_frames_raw};

    let strict = ResourceBudget::strict();
    let engine = WasmEngine::with_budget(WasmResourceBudget::strict()).unwrap();
    let px0 = sample_rgba8(8, 6);
    let px1 = sample_opaque_rgba8(8, 6);

    // Validation errors on frame and sequence builders.
    assert_eq!(
        WasmImageFrame::new_raw(8, 6, &px0[..px0.len() - 1], 10)
            .unwrap_err()
            .code,
        "MALFORMED_CONTAINER"
    );
    assert_eq!(
        WasmImageSequence::new_raw(0, 6, None).unwrap_err().code,
        "INVALID_ARGUMENT"
    );
    assert_eq!(
        WasmImageSequence::new_raw(8, 6, Some(0)).unwrap_err().code,
        "INVALID_ARGUMENT"
    );
    let empty_seq = WasmImageSequence::new_raw(8, 6, None).unwrap();
    assert!(empty_seq.is_empty());
    assert_eq!(
        engine
            .encode_frames_raw(&empty_seq, "apng")
            .unwrap_err()
            .code,
        "INVALID_ARGUMENT"
    );
    assert_eq!(
        engine.decode_frames_raw(&[]).unwrap_err().code,
        "MALFORMED_CONTAINER"
    );

    let f0 = WasmImageFrame::from_rgba8_raw(8, 6, &px0, 40, &strict).unwrap();
    let mut f1 = WasmImageFrame::from_rgba8_raw(8, 6, &px1, 80, &strict).unwrap();
    assert_eq!(
        f1.set_disposal_raw("bogus").unwrap_err().code,
        "INVALID_ARGUMENT"
    );
    assert_eq!(
        f1.set_blend_raw("bogus").unwrap_err().code,
        "INVALID_ARGUMENT"
    );
    f1.set_disposal_raw("BACKGROUND").unwrap();
    f1.set_blend_raw("Over").unwrap();

    // Cumulative max_frames and max_live_bytes checks on push_frame_raw.
    let mut one_frame = strict.clone();
    one_frame.max_frames = 1;
    let mut seq_cap = WasmImageSequence::new_raw(8, 6, Some(3)).unwrap();
    seq_cap.push_frame_raw(f0.clone(), &one_frame).unwrap();
    assert_eq!(
        seq_cap
            .push_frame_raw(f1.clone(), &one_frame)
            .unwrap_err()
            .kind,
        Some(BudgetKind::Frames)
    );
    let mut tight_live = strict.clone();
    tight_live.max_live_bytes = (px0.len() + 8) as u64;
    assert_eq!(
        seq_cap
            .push_frame_raw(f1.clone(), &tight_live)
            .unwrap_err()
            .kind,
        Some(BudgetKind::LiveBytes)
    );
    assert_eq!(seq_cap.len(), 1);
    assert_eq!(seq_cap.total_rgba_bytes(), px0.len() as u64);

    // Full 2-frame APNG round-trip (engine + top-level helpers).
    let mut seq = WasmImageSequence::new_raw(8, 6, Some(3)).unwrap();
    seq.push_frame_raw(f0, &strict).unwrap();
    seq.push_frame_raw(f1, &strict).unwrap();
    assert_eq!(seq.len(), 2);
    assert_eq!(seq.total_rgba_bytes(), (px0.len() + px1.len()) as u64);
    assert!(seq.frame(2).is_none());

    let strict_json = serde_json::to_string(&strict).unwrap();
    let apng = engine.encode_frames_raw(&seq, "apng").unwrap();
    assert_eq!(
        apng,
        encode_frames_raw(&seq, "apng", Some(&strict_json)).unwrap()
    );

    let rt = decode_frames_raw(&apng, Some(&strict_json)).unwrap();
    assert_eq!(
        (rt.width(), rt.height(), rt.loop_count(), rt.len()),
        (8, 6, Some(3), 2)
    );
    assert_eq!(rt.frames_slice()[0].delay_ms(), 40);
    assert_eq!(rt.frames_slice()[0].disposal(), "none");
    assert_eq!(rt.frames_slice()[0].blend(), "source");
    assert_eq!(rt.frames_slice()[0].rgba_slice(), px0.as_slice());
    let rt1 = rt.frame(1).unwrap();
    assert_eq!(rt1.delay_ms(), 80);
    assert_eq!(rt1.disposal(), "background");
    assert_eq!(rt1.blend(), "over");
    assert_eq!(rt1.take_rgba(), px1);

    // Budget enforcement on encode_frames_raw and decode_frames_raw.
    let one_frame_json = serde_json::to_string(&one_frame).unwrap();
    assert_eq!(
        encode_frames_raw(&seq, "apng", Some(&one_frame_json))
            .unwrap_err()
            .kind,
        Some(BudgetKind::Frames)
    );
    assert_eq!(
        decode_frames_raw(&apng, Some(&one_frame_json))
            .unwrap_err()
            .code,
        "BUDGET_EXCEEDED"
    );
    let tight_live_json = serde_json::to_string(&tight_live).unwrap();
    assert_eq!(
        encode_frames_raw(&seq, "apng", Some(&tight_live_json))
            .unwrap_err()
            .kind,
        Some(BudgetKind::LiveBytes)
    );
    assert_eq!(
        engine.encode_frames_raw(&seq, "jpeg").unwrap_err().code,
        "UNSUPPORTED_FEATURE"
    );
    assert_eq!(
        engine.encode_frames_raw(&seq, "   ").unwrap_err().code,
        "INVALID_ARGUMENT"
    );

    // Profile gating against Cargo workspace feature unification.
    #[cfg(not(feature = "tiff"))]
    {
        assert_eq!(
            engine.encode_frames_raw(&seq, "tiff").unwrap_err().code,
            "UNSUPPORTED_FEATURE"
        );
        let tiff_magic = [b'I', b'I', 42, 0, 8, 0, 0, 0];
        assert_eq!(
            engine.decode_frames_raw(&tiff_magic).unwrap_err().code,
            "UNSUPPORTED_FEATURE"
        );
    }
    #[cfg(not(feature = "avif"))]
    {
        assert_eq!(
            engine.encode_frames_raw(&seq, "avif").unwrap_err().code,
            "UNSUPPORTED_FEATURE"
        );
        let avif_magic = b"\x00\x00\x00\x10ftypavif\x00\x00\x00\x00";
        assert_eq!(
            engine.decode_frames_raw(avif_magic).unwrap_err().code,
            "UNSUPPORTED_FEATURE"
        );
    }
}

#[cfg(all(feature = "frames", feature = "gif", feature = "webp"))]
#[test]
fn frames_gif_and_webp_infinite_loop_roundtrip() {
    use libimg_wasm::{WasmImageFrame, WasmImageSequence};

    let strict = ResourceBudget::strict();
    let engine = WasmEngine::with_budget(WasmResourceBudget::strict()).unwrap();
    let mut seq = WasmImageSequence::new_raw(8, 6, None).unwrap();
    seq.push_frame_raw(
        WasmImageFrame::from_rgba8_raw(8, 6, &sample_opaque_rgba8(8, 6), 50, &strict).unwrap(),
        &strict,
    )
    .unwrap();
    seq.push_frame_raw(
        WasmImageFrame::from_rgba8_raw(8, 6, &sample_rgba8(8, 6), 60, &strict).unwrap(),
        &strict,
    )
    .unwrap();

    for fmt in ["gif", "webp"] {
        let encoded = engine.encode_frames_raw(&seq, fmt).unwrap();
        let rt = engine.decode_frames_raw(&encoded).unwrap();
        assert_eq!(rt.len(), 2, "{fmt}");
        assert_eq!(rt.loop_count(), None, "{fmt}");
    }
}

#[cfg(all(feature = "frames", feature = "tiff"))]
#[test]
fn frames_tiff_multipage_roundtrip() {
    use libimg_wasm::{WasmImageFrame, WasmImageSequence};

    let strict = ResourceBudget::strict();
    let engine = WasmEngine::with_budget(WasmResourceBudget::strict()).unwrap();
    let p0 = sample_rgba8(8, 6);
    let p1 = sample_opaque_rgba8(4, 3);
    let mut seq = WasmImageSequence::new_raw(8, 6, Some(1)).unwrap();
    seq.push_frame_raw(
        WasmImageFrame::from_rgba8_raw(8, 6, &p0, 0, &strict).unwrap(),
        &strict,
    )
    .unwrap();
    seq.push_frame_raw(
        WasmImageFrame::from_rgba8_raw(4, 3, &p1, 0, &strict).unwrap(),
        &strict,
    )
    .unwrap();

    let tiff = engine.encode_frames_raw(&seq, "tiff").unwrap();
    let rt = engine.decode_frames_raw(&tiff).unwrap();
    assert_eq!(rt.len(), 2);
    assert_eq!(rt.frames_slice()[0].rgba_slice(), p0.as_slice());
    assert_eq!(
        (rt.frames_slice()[1].width(), rt.frames_slice()[1].height()),
        (4, 3)
    );
    assert_eq!(rt.frames_slice()[1].rgba_slice(), p1.as_slice());
}

#[cfg(all(feature = "frames", feature = "png"))]
#[test]
fn frames_decode_non_rgba8_rgb8_and_rgba16_enforces_step_budget() {
    use libimg_codec::{
        CodecFormat, DecodedImage, FrameBlend, FrameDisposal, ImageFrame, ImageSequence, LoopCount,
        decode_frames, encode_frames,
    };
    use libimg_core::{DecodeCapabilities, ImageSpec, PixelFormat};
    use libimg_wasm::decode_frames_raw;

    let (w, h) = (16u32, 16u32);
    let px = (w * h) as usize;
    let strict = ResourceBudget::strict();

    // 1. 2-frame RGB8 APNG: exercises non-inplace conversion and `held + rgba_len` peak check.
    //    Frame 0: held = 2*768 = 1536, peak = 2560.
    //    Frame 1: held = 1024 + 768 = 1792, peak = 2816 (decode_frames needs 2496).
    let rgb0: Vec<u8> = (0..px)
        .flat_map(|i| [(i * 3) as u8, (i * 5 + 1) as u8, (i * 7 + 2) as u8])
        .collect();
    let rgb1: Vec<u8> = (0..px)
        .flat_map(|i| [(255 - i) as u8, (i * 11) as u8, (i * 13) as u8])
        .collect();
    let make_frame = |fmt: PixelFormat, data: Vec<u8>, delay_ms: u32| {
        let spec = ImageSpec::new(w, h, fmt).unwrap();
        let img = DecodedImage::new(spec, DecodeCapabilities::default(), data).unwrap();
        ImageFrame::new(img)
            .with_delay_ms(delay_ms)
            .with_disposal(FrameDisposal::None)
            .with_blend(FrameBlend::Source)
    };
    let rgb_seq = ImageSequence::new(
        w,
        h,
        vec![
            make_frame(PixelFormat::RGB8, rgb0.clone(), 30),
            make_frame(PixelFormat::RGB8, rgb1.clone(), 60),
        ],
    )
    .unwrap()
    .with_loop_count(LoopCount::Finite(2));
    let rgb_apng = encode_frames(&rgb_seq, CodecFormat::Png).unwrap();

    let rgb_peak = (px * 4 + px * 3 + px * 4) as u64; // 2816
    let mut rgb_tight = strict.clone();
    rgb_tight.max_live_bytes = rgb_peak - 1;
    let raw_rgb = decode_frames(&rgb_apng, &rgb_tight).expect("codec decode fits below peak");
    assert_eq!(raw_rgb.frames[0].image.spec.format, PixelFormat::RGB8);
    assert_eq!(raw_rgb.frames[1].image.spec.format, PixelFormat::RGB8);
    let rgb_tight_json = serde_json::to_string(&rgb_tight).unwrap();
    let err = decode_frames_raw(&rgb_apng, Some(&rgb_tight_json)).unwrap_err();
    assert_eq!(err.code, "BUDGET_EXCEEDED");
    assert_eq!(err.kind, Some(BudgetKind::LiveBytes));

    rgb_tight.max_live_bytes = rgb_peak;
    let rgb_ok_json = serde_json::to_string(&rgb_tight).unwrap();
    let rt_rgb = decode_frames_raw(&rgb_apng, Some(&rgb_ok_json)).unwrap();
    assert_eq!(rt_rgb.len(), 2);
    assert_eq!(rt_rgb.loop_count(), Some(2));
    let exp_rgb0: Vec<u8> = rgb0
        .as_chunks::<3>()
        .0
        .iter()
        .flat_map(|&[r, g, b]| [r, g, b, 255])
        .collect();
    let exp_rgb1: Vec<u8> = rgb1
        .as_chunks::<3>()
        .0
        .iter()
        .flat_map(|&[r, g, b]| [r, g, b, 255])
        .collect();
    assert_eq!(rt_rgb.frames_slice()[0].rgba_slice(), exp_rgb0.as_slice());
    assert_eq!(rt_rgb.frames_slice()[1].rgba_slice(), exp_rgb1.as_slice());

    // 2. 2-frame RGBA16 APNG: exercises `step_budget.max_live_bytes = max_live_bytes - held`
    //    inside `decoded_to_rgba8_bytes` (which checks `rgba_f32_bytes = px * 16 = 4096`).
    //    Frame 0: held = 2*2048 = 4096, peak = 5120, held + rgba_f32 = 8192
    //    (decode_frames needs 6656; passing un-subtracted `budget` would wrongly allow 8191).
    let u8_f0: Vec<u8> = (0..px * 4).map(|i| (i * 17) as u8).collect();
    let u8_f1: Vec<u8> = (0..px * 4).map(|i| (i * 29 + 3) as u8).collect();
    let to_u16_ne = |src: &[u8]| -> Vec<u8> {
        src.iter()
            .flat_map(|&v| (u16::from(v) * 257).to_ne_bytes())
            .collect()
    };
    let rgba16_seq = ImageSequence::new(
        w,
        h,
        vec![
            make_frame(PixelFormat::RGBA16, to_u16_ne(&u8_f0), 25),
            make_frame(PixelFormat::RGBA16, to_u16_ne(&u8_f1), 50),
        ],
    )
    .unwrap()
    .with_loop_count(LoopCount::Infinite);
    let rgba16_apng = encode_frames(&rgba16_seq, CodecFormat::Png).unwrap();

    let rgba16_step_peak = (2 * px * 8 + px * 16) as u64; // 8192
    let mut rgba16_tight = strict.clone();
    rgba16_tight.max_live_bytes = rgba16_step_peak - 1;
    let raw_16 = decode_frames(&rgba16_apng, &rgba16_tight)
        .expect("codec decode fits below held + rgba_f32_bytes");
    assert_eq!(raw_16.frames[0].image.spec.format, PixelFormat::RGBA16);
    assert_eq!(raw_16.frames[1].image.spec.format, PixelFormat::RGBA16);
    let rgba16_tight_json = serde_json::to_string(&rgba16_tight).unwrap();
    let err = decode_frames_raw(&rgba16_apng, Some(&rgba16_tight_json)).unwrap_err();
    assert_eq!(err.code, "BUDGET_EXCEEDED");
    assert_eq!(err.kind, Some(BudgetKind::LiveBytes));

    rgba16_tight.max_live_bytes = rgba16_step_peak;
    let rgba16_ok_json = serde_json::to_string(&rgba16_tight).unwrap();
    let rt_16 = decode_frames_raw(&rgba16_apng, Some(&rgba16_ok_json)).unwrap();
    assert_eq!(rt_16.len(), 2);
    assert_eq!(rt_16.loop_count(), None);
    assert_eq!(rt_16.frames_slice()[0].rgba_slice(), u8_f0.as_slice());
    assert_eq!(rt_16.frames_slice()[1].rgba_slice(), u8_f1.as_slice());
}

#[test]
fn all_wasm_getters_and_browser_fixture_contracts() {
    let budget = WasmResourceBudget::strict();
    let expected = ResourceBudget::strict().clamped_for_wasm32();
    assert_eq!(budget.max_width(), expected.max_width);
    assert_eq!(budget.max_height(), expected.max_height);
    assert_eq!(budget.max_pixels(), expected.max_pixels);
    assert_eq!(budget.max_live_bytes(), expected.max_live_bytes);
    assert_eq!(budget.max_total_bytes(), expected.max_total_bytes);
    assert_eq!(
        budget.max_decompressed_ratio(),
        expected.max_decompressed_ratio
    );
    assert_eq!(budget.max_bytes_read(), expected.max_bytes_read);

    let engine = WasmEngine::with_budget(budget).unwrap();
    assert_eq!(engine.profile_name(), active_profile_name());
    assert_eq!(engine.supported_codecs_json(), supported_codecs_json());

    #[cfg(feature = "png")]
    {
        let rgba = sample_rgba8(3, 2);
        let png = engine.encode_from_rgba8_raw(3, 2, &rgba, "png").unwrap();
        let probe = engine.probe_bytes_raw(&png).unwrap();
        assert_eq!(probe.frames(), 1);
        assert_eq!(probe.progressive_scans(), 0);
        let probe_json: serde_json::Value =
            serde_json::from_str(&probe.to_json_string().unwrap()).unwrap();
        assert_eq!(
            probe.metadata_bytes(),
            probe_json["metadata_bytes"].as_u64().unwrap()
        );
        assert_eq!(probe.metadata_bytes(), 4); // sRGB cICP chunk
        assert!(probe.chunks_or_boxes_inspected() >= 1);

        let dec = engine.decode_to_rgba8_raw(&png, Some("png")).unwrap();
        assert_eq!(dec.rgba(), rgba);
    }

    #[cfg(feature = "frames")]
    {
        let rgba = sample_rgba8(2, 2);
        let mut frame = libimg_wasm::WasmImageFrame::new_raw(2, 2, &rgba, 40).unwrap();
        assert_eq!((frame.x_offset(), frame.y_offset()), (0, 0));
        frame.set_offset(5, 7);
        assert_eq!(frame.x_offset(), 5);
        assert_eq!(frame.y_offset(), 7);
        assert_eq!(frame.rgba(), rgba);
    }

    #[cfg(feature = "dng")]
    {
        let dng = include_bytes!("../../../fuzz/corpus/fuzz_dng_parse/dng_uncomp_le.bin");
        let profile = include_str!("../../../configs/cameras/dng_generic_bayer.toml");
        let dev = engine.develop_dng_to_rgba8_raw(dng, Some(profile)).unwrap();
        assert_eq!(dev.format(), "dng");
        assert!(dev.width() > 0 && dev.height() > 0);
        assert_eq!(dev.rgba().len(), (dev.width() * dev.height() * 4) as usize);
        let dev_free = develop_dng_to_rgba8_raw(dng, None, None).unwrap();
        assert_eq!(
            (dev_free.width(), dev_free.height()),
            (dev.width(), dev.height())
        );
    }
}
