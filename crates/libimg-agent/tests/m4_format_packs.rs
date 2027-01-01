use std::collections::BTreeSet;
use std::fs;
use std::path::PathBuf;

use libimg::{CodecFormat, ImgContext};
use libimg_agent::config::{AgentContext, DataFormatConfig};
use libimg_agent::probe::probe_bytes;
use libimg_agent::runner::convert_path;
use libimg_codec::{
    AvifBitDepth, AvifEncodeOptions, ContainerKind, encode_avif_with_options, encode_bmp,
    encode_dds, encode_hdr, encode_ico, encode_png, encode_tga, sniff_container,
};
use libimg_core::{
    BitDepth, ChannelLayout, CodecOrigin, CodecRegistry, ImageSpec, PixelFormat, SampleType,
};
use tempfile::TempDir;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root")
        .to_path_buf()
}

fn mp4_ftyp(major: &[u8; 4], compat: &[u8; 4]) -> Vec<u8> {
    let mut out = Vec::with_capacity(20);
    out.extend_from_slice(&20u32.to_be_bytes());
    out.extend_from_slice(b"ftyp");
    out.extend_from_slice(major);
    out.extend_from_slice(&0u32.to_be_bytes());
    out.extend_from_slice(compat);
    out
}

#[test]
fn all_declarative_format_packs_validate_and_hot_load_without_collisions() {
    let formats_dir = repo_root().join("configs/formats");
    let expected_ids: BTreeSet<&str> = [
        "bmp", "tga", "hdr", "ico", "avif", "jxl", "heic", "farbfeld", "psd", "dds",
    ]
    .into_iter()
    .collect();
    let expected_magic: [(&str, u64, &[u8], bool, bool); 10] = [
        ("bmp", 0, b"BM", true, true),
        ("tga", 0, b"TRUEVISION-XFILE.\0", true, true),
        ("hdr", 0, b"#?RADIANCE", true, true),
        ("ico", 0, &[0x00, 0x00, 0x01, 0x00], true, true),
        ("avif", 4, b"ftypavif", true, true),
        ("jxl", 0, &[0xFF, 0x0A], false, false),
        ("heic", 4, b"ftypheic", false, false),
        ("farbfeld", 0, b"farbfeld", true, true),
        ("psd", 0, b"8BPS", true, false),
        ("dds", 0, b"DDS ", true, true),
    ];

    let mut seen = BTreeSet::new();
    let mut fresh_reg = CodecRegistry::new();
    for entry in fs::read_dir(&formats_dir).expect("read configs/formats") {
        let path = entry.expect("dir entry").path();
        if path.extension().and_then(|s| s.to_str()) != Some("toml") {
            continue;
        }
        let raw = fs::read_to_string(&path).expect("read toml");
        let cfg = DataFormatConfig::from_toml_str(&raw)
            .unwrap_or_else(|e| panic!("invalid {}: {e}", path.display()));
        assert!(
            seen.insert(cfg.id.clone()),
            "duplicate format id `{}`",
            cfg.id
        );
        let info = cfg.to_codec_info().expect("to_codec_info");
        assert_eq!(info.origin, CodecOrigin::DataConfig);
        assert!(
            fresh_reg.get(&info.id).is_none(),
            "collision on `{}`",
            info.id
        );
        fresh_reg.register_or_replace(info).expect("register");
    }
    let seen_refs: BTreeSet<&str> = seen.iter().map(String::as_str).collect();
    assert_eq!(seen_refs, expected_ids);
    assert_eq!(fresh_reg.list().len(), 10);

    // Hot-load via AgentContext::load_config_path on configs/formats and verify DataConfig origin.
    let mut ctx = AgentContext::default_context().expect("ctx");
    let summary = ctx
        .load_config_path(&formats_dir)
        .expect("load configs/formats");
    assert_eq!(summary.formats_loaded, 10);

    for (id, offset, magic, can_decode, can_encode) in expected_magic {
        let info = ctx
            .codecs()
            .get(id)
            .unwrap_or_else(|| panic!("missing `{id}`"));
        assert_eq!(info.origin, CodecOrigin::DataConfig, "origin for {id}");
        assert_eq!(info.probe.magic_offset, offset, "offset for {id}");
        assert_eq!(info.probe.magic_bytes.as_slice(), magic, "magic for {id}");
        assert_eq!(info.can_decode, can_decode, "can_decode for {id}");
        assert_eq!(info.can_encode, can_encode, "can_encode for {id}");
    }

    // Also confirm loading the parent `configs/` directory works cleanly.
    let mut ctx_root = AgentContext::default_context().expect("ctx");
    let root_summary = ctx_root
        .load_config_path(&repo_root().join("configs"))
        .expect("load configs/");
    assert_eq!(root_summary.formats_loaded, 10);
    assert!(root_summary.cameras_loaded >= 1);

    // Probe all 10 formats (including #?RGBE, mif1 AVIF, and unknown non-collision).
    let s4_rgb = ImageSpec::new(4, 4, PixelFormat::RGB8).unwrap();
    let s4_rgba = ImageSpec::new(4, 4, PixelFormat::RGBA8).unwrap();
    let bmp = encode_bmp(&s4_rgb, &[42u8; 48]).unwrap();
    let tga = encode_tga(&s4_rgba, &[42u8; 64]).unwrap();
    let f32_fmt =
        PixelFormat::new(ChannelLayout::Rgb, SampleType::F32, BitDepth::B32, false).unwrap();
    let hdr_bytes: Vec<u8> = [0.5f32; 48].iter().flat_map(|v| v.to_ne_bytes()).collect();
    let hdr = encode_hdr(&ImageSpec::new(4, 4, f32_fmt).unwrap(), &hdr_bytes).unwrap();
    let hdr_rgbe = b"#?RGBE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 1\n\x80\x80\x80\x81";
    let ico = encode_ico(&s4_rgba, &[42u8; 64]).unwrap();
    let avif = encode_avif_with_options(
        &s4_rgb,
        &[42u8; 48],
        AvifEncodeOptions {
            quality: 80.0,
            alpha_quality: 80.0,
            speed: 10,
            bit_depth: AvifBitDepth::Eight,
        },
    )
    .unwrap();
    let avif_mif1 = mp4_ftyp(b"mif1", b"avif");
    let heic = mp4_ftyp(b"heic", b"mif1");
    // Minimal JXL bare codestream header (0xFF 0x0A + small=1, ysize_div8_minus1=0, ratio=1 -> 8x8)
    let jxl = [0xFFu8, 0x0A, 0b0100_0001, 0x00, 0x00, 0x00];
    let farbfeld = b"farbfeld\x00\x00\x00\x01\x00\x00\x00\x01\x00\x00\x00\x00\x00\x00\xff\xff";
    // Minimal complete 1x1 8-bit RGB Raw PSD (26B header + 3 empty section lengths + comp=0 + RGB).
    let psd = b"8BPS\x00\x01\x00\x00\x00\x00\x00\x00\x00\x03\x00\x00\x00\x01\x00\x00\x00\x01\x00\x08\x00\x03\
                \x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x10\x20\x30";
    let dds = encode_dds(&s4_rgba, &[42u8; 64]).unwrap();

    let probes: [(&str, &[u8]); 12] = [
        ("bmp", &bmp),
        ("tga", &tga),
        ("hdr", &hdr),
        ("hdr", hdr_rgbe),
        ("ico", &ico),
        ("avif", &avif),
        ("avif", &avif_mif1),
        ("heic", &heic),
        ("jxl", &jxl),
        ("farbfeld", farbfeld),
        ("psd", psd),
        ("dds", &dds),
    ];
    for (expected_id, bytes) in probes {
        let rep = probe_bytes(bytes, &ctx)
            .unwrap_or_else(|e| panic!("probe failed for {expected_id}: {e}"));
        assert_eq!(
            rep.format_id.as_deref(),
            Some(expected_id),
            "probe mismatch for {expected_id}"
        );
    }

    let unknown = probe_bytes(
        b"\x00\x00\x02\x00\x00\x00\x00\x00random_payload_bytes",
        &ctx,
    )
    .expect("probe unknown");
    assert_eq!(unknown.format_id, None);
}

#[test]
fn hot_load_rejects_duplicate_format_ids_and_bad_toml_atomically() {
    let tmp = TempDir::new().expect("tempdir");
    let a = r#"
id = "custom_alpha"
display_name = "Custom Alpha"
mime_type = "image/x-alpha"
extensions = ["alp"]
magic_hex = "414c5031"
can_decode = false
"#;
    let dup = r#"
id = "custom_alpha"
display_name = "Duplicate Alpha"
mime_type = "image/x-alpha2"
extensions = ["alp2"]
magic_hex = "414c5032"
can_decode = false
"#;
    fs::write(tmp.path().join("01_a.toml"), a).unwrap();
    fs::write(tmp.path().join("02_dup.toml"), dup).unwrap();

    let mut ctx = AgentContext::default_context().expect("ctx");
    let before_count = ctx.codecs().list().len();
    assert!(ctx.load_config_path(tmp.path()).is_err());
    assert_eq!(ctx.codecs().list().len(), before_count);
    assert!(ctx.codecs().get("custom_alpha").is_none());
    assert!(ctx.loaded_configs().is_empty());

    // Replace duplicate with malformed TOML -> still atomic rollback.
    fs::write(tmp.path().join("02_dup.toml"), "not = [valid").unwrap();
    assert!(ctx.load_config_path(tmp.path()).is_err());
    assert!(ctx.codecs().get("custom_alpha").is_none());
    assert!(ctx.loaded_configs().is_empty());
}

#[test]
fn headerless_tga_decode_bytes_as_and_agent_convert_m4_formats() {
    let img_ctx = ImgContext::default_context().expect("img ctx");
    let (w, h) = (8, 8);
    let rgba: Vec<u8> = (0..(w * h * 4)).map(|i| ((i * 13) & 0xFF) as u8).collect();
    let spec = ImageSpec::new(w, h, PixelFormat::RGBA8).unwrap();

    let tga_v2 = encode_tga(&spec, &rgba).unwrap();
    assert_eq!(img_ctx.decode_bytes(&tga_v2).unwrap().data, rgba);

    // Headerless TGA 1.0 (no trailing 26-byte footer) requires explicit CodecFormat::Tga.
    let tga_v1 = &tga_v2[..tga_v2.len() - 26];
    assert_eq!(sniff_container(tga_v1), ContainerKind::Unknown);
    assert!(img_ctx.decode_bytes(tga_v1).is_err());
    let dec_v1 = img_ctx
        .decode_bytes_as(tga_v1, CodecFormat::Tga)
        .expect("decode headerless TGA 1.0");
    assert_eq!(dec_v1.data, rgba);

    // Agent convert_path from PNG into all 5 M4 formats and decode back via ImgContext.
    let tmp = TempDir::new().expect("tempdir");
    let in_png = tmp.path().join("src.png");
    fs::write(&in_png, encode_png(&spec, &rgba).unwrap()).unwrap();
    let agent_ctx = AgentContext::default_context().expect("agent ctx");
    for ext in ["bmp", "tga", "hdr", "ico", "avif"] {
        let out_path = tmp.path().join(format!("out.{ext}"));
        let rep = convert_path(&in_png, &out_path, None, &agent_ctx)
            .unwrap_or_else(|e| panic!("convert to {ext} failed: {e}"));
        assert_eq!(rep.output_format, ext);
        let out_bytes = fs::read(&out_path).unwrap();
        let round = img_ctx
            .decode_bytes(&out_bytes)
            .unwrap_or_else(|e| panic!("decode {ext} failed: {e}"));
        assert_eq!((round.spec.width, round.spec.height), (w, h));
    }
}

#[test]
fn convert_10bit_avif_to_png_pnm_tiff_scales_to_full_range_b16() {
    let (w, h) = (8, 8);
    let fmt10 = PixelFormat::new(
        ChannelLayout::Rgb,
        SampleType::U16,
        BitDepth::new(10).unwrap(),
        false,
    )
    .unwrap();
    let spec10 = ImageSpec::new(w, h, fmt10).unwrap();
    // Bright solid 10-bit RGB (900, 512, 256) out of 1023.
    let mut raw10 = Vec::with_capacity((w * h * 6) as usize);
    for _ in 0..(w * h) {
        for v in [900u16, 512, 256] {
            raw10.extend_from_slice(&v.to_ne_bytes());
        }
    }
    let avif10 = encode_avif_with_options(
        &spec10,
        &raw10,
        AvifEncodeOptions {
            quality: 95.0,
            alpha_quality: 95.0,
            speed: 10,
            bit_depth: AvifBitDepth::Ten,
        },
    )
    .unwrap();

    let tmp = TempDir::new().expect("tempdir");
    let in_avif = tmp.path().join("src10.avif");
    fs::write(&in_avif, &avif10).unwrap();

    let agent_ctx = AgentContext::default_context().expect("agent ctx");
    let img_ctx = ImgContext::default_context().expect("img ctx");
    let expected16 = [
        (900i32 * 65_535 + 511) / 1023,
        (512i32 * 65_535 + 511) / 1023,
        (256i32 * 65_535 + 511) / 1023,
    ];
    for ext in ["png", "ppm", "tiff"] {
        let out_path = tmp.path().join(format!("out10.{ext}"));
        convert_path(&in_avif, &out_path, None, &agent_ctx)
            .unwrap_or_else(|e| panic!("10-bit AVIF -> {ext} failed: {e}"));
        let out_bytes = fs::read(&out_path).unwrap();
        let dec = img_ctx
            .decode_bytes(&out_bytes)
            .unwrap_or_else(|e| panic!("decode {ext} failed: {e}"));
        assert_eq!(dec.spec.format.sample_type, SampleType::U16, "{ext}");
        assert_eq!(dec.spec.format.bit_depth, BitDepth::B16, "{ext}");
        let samples = dec.samples_u16().unwrap();
        for c in 0..3 {
            assert!(
                (i32::from(samples[c]) - expected16[c]).abs() <= 2_500,
                "{ext} channel {c}: got {} expected ~{}",
                samples[c],
                expected16[c]
            );
        }
        if let Some(cicp) = dec.spec.color.cicp {
            assert_eq!(cicp.matrix_coefficients, 0, "{ext} cICP matrix");
            assert!(cicp.full_range, "{ext} cICP full_range");
        }
    }
}

#[test]
fn agent_probe_bytes_identifies_all_six_camera_raw_formats_and_profiles() {
    use libimg_agent::probe_bytes;

    fn build_min_tiff_raw(
        magic: [u8; 4],
        cr2_hdr: bool,
        entries: &[(u16, u16, u32, Vec<u8>)],
        payload: &[u8],
    ) -> Vec<u8> {
        let hdr_len = if cr2_hdr { 16usize } else { 8usize };
        let ifd_len = 2 + entries.len() * 12 + 4;
        let mut extra = Vec::new();
        let mut sorted = entries.to_vec();
        sorted.sort_by_key(|e| e.0);
        let mut out = Vec::new();
        out.extend_from_slice(&magic);
        out.extend_from_slice(&(hdr_len as u32).to_le_bytes());
        if cr2_hdr {
            out.extend_from_slice(b"CR\x02\x00");
            out.extend_from_slice(&(hdr_len as u32).to_le_bytes());
        }
        out.extend_from_slice(&(sorted.len() as u16).to_le_bytes());
        let mut extra_total = 0usize;
        for (_, _, _, v) in &sorted {
            if v.len() > 4 {
                extra_total += v.len();
            }
        }
        let payload_off = (hdr_len + ifd_len + extra_total) as u32;
        for (tag, ftype, count, val) in sorted {
            out.extend_from_slice(&tag.to_le_bytes());
            out.extend_from_slice(&ftype.to_le_bytes());
            out.extend_from_slice(&count.to_le_bytes());
            if tag == 273 || tag == 0x0118 {
                out.extend_from_slice(&payload_off.to_le_bytes());
            } else if val.len() <= 4 {
                let mut slot = [0u8; 4];
                slot[..val.len()].copy_from_slice(&val);
                out.extend_from_slice(&slot);
            } else {
                let off = (hdr_len + ifd_len + extra.len()) as u32;
                out.extend_from_slice(&off.to_le_bytes());
                extra.extend_from_slice(&val);
            }
        }
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&extra);
        out.extend_from_slice(payload);
        out
    }

    let u16e = |t: u16, v: u16| (t, 3u16, 1u32, v.to_le_bytes().to_vec());
    let u32e = |t: u16, v: u32| (t, 4u16, 1u32, v.to_le_bytes().to_vec());
    let px_4x4 = vec![0u8; 4 * 4 * 2];

    let cr2 = build_min_tiff_raw(
        *b"II\x2A\x00",
        true,
        &[
            u32e(256, 4),
            u32e(257, 4),
            u16e(258, 14),
            u16e(259, 1),
            u16e(262, 32803),
            u32e(273, 0),
            u32e(279, px_4x4.len() as u32),
        ],
        &px_4x4,
    );
    let nef = build_min_tiff_raw(
        *b"II\x2A\x00",
        false,
        &[
            u32e(256, 4),
            u32e(257, 4),
            u16e(258, 14),
            u16e(259, 34713),
            u16e(262, 32803),
            u16e(0x0093, 2),
            u32e(273, 0),
            u32e(279, px_4x4.len() as u32),
        ],
        &px_4x4,
    );
    let arw = build_min_tiff_raw(
        *b"II\x2A\x00",
        false,
        &[
            u32e(256, 4),
            u32e(257, 4),
            u16e(258, 16),
            u16e(259, 32767),
            u16e(262, 32803),
            u16e(0x7000, 0),
            u32e(273, 0),
            u32e(279, px_4x4.len() as u32),
        ],
        &px_4x4,
    );
    let orf = build_min_tiff_raw(
        *b"IIRO",
        false,
        &[
            u32e(256, 4),
            u32e(257, 4),
            u16e(258, 12),
            u16e(259, 1),
            u32e(273, 0),
            u32e(279, px_4x4.len() as u32),
        ],
        &px_4x4,
    );
    let rw2 = build_min_tiff_raw(
        [b'I', b'I', 0x55, 0x00],
        false,
        &[
            u16e(0x0002, 4),
            u16e(0x0003, 4),
            u16e(0x000A, 12),
            u16e(0x002D, 1),
            u32e(0x0118, 0),
            u32e(279, px_4x4.len() as u32),
        ],
        &px_4x4,
    );

    let build_raf = |xtrans: bool, model: &str| -> Vec<u8> {
        let mut meta = Vec::new();
        let count: u32 = if xtrans { 2 } else { 1 };
        meta.extend_from_slice(&count.to_be_bytes());
        meta.extend_from_slice(&0x0100u16.to_be_bytes());
        meta.extend_from_slice(&4u16.to_be_bytes());
        meta.extend_from_slice(&6u16.to_be_bytes());
        meta.extend_from_slice(&6u16.to_be_bytes());
        if xtrans {
            meta.extend_from_slice(&0x0131u16.to_be_bytes());
            meta.extend_from_slice(&36u16.to_be_bytes());
            let cells = libimg_raw::XTransPattern::STANDARD.cells();
            for i in (0..36).rev() {
                meta.push(cells[i].rgb_index() as u8);
            }
        }
        let cfa = vec![0u8; 6 * 6 * 2];
        let meta_off = 112u32;
        let cfa_off = meta_off + meta.len() as u32;
        let mut out = vec![0u8; 112];
        out[0..16].copy_from_slice(b"FUJIFILMCCD-RAW ");
        let mb = model.as_bytes();
        out[28..28 + mb.len().min(32)].copy_from_slice(&mb[..mb.len().min(32)]);
        out[92..96].copy_from_slice(&meta_off.to_be_bytes());
        out[96..100].copy_from_slice(&(meta.len() as u32).to_be_bytes());
        out[100..104].copy_from_slice(&cfa_off.to_be_bytes());
        out[104..108].copy_from_slice(&(cfa.len() as u32).to_be_bytes());
        out.extend_from_slice(&meta);
        out.extend_from_slice(&cfa);
        out
    };
    let raf_bayer = build_raf(false, "Test Bayer");
    let raf_xt = build_raf(true, "Test XTrans");
    let raf_synth = build_raf(true, "LibImg Synthetic X-Trans 14-bit");

    let ctx = AgentContext::new(libimg_core::ResourceBudget::default()).unwrap();
    let cases = [
        ("cr2", &cr2, "tiff", 4, 4, 14, "cr2_generic_bayer"),
        ("nef", &nef, "tiff", 4, 4, 14, "nef_generic_bayer"),
        ("arw", &arw, "tiff", 4, 4, 14, "arw_generic_bayer"),
        ("orf", &orf, "raw", 4, 4, 12, "orf_generic_bayer"),
        ("rw2", &rw2, "raw", 4, 4, 12, "rw2_generic_bayer"),
        (
            "raf_bayer",
            &raf_bayer,
            "raw",
            6,
            6,
            16,
            "raf_generic_bayer",
        ),
        ("raf_xt", &raf_xt, "raw", 6, 6, 16, "raf_generic_xtrans"),
        (
            "raf_synth",
            &raf_synth,
            "raw",
            6,
            6,
            16,
            "synthetic_xtrans_14bit",
        ),
    ];
    for (lbl, bytes, want_container, w, h, bits, want_profile) in cases {
        let rep = probe_bytes(bytes, &ctx).unwrap_or_else(|e| panic!("{lbl} probe failed: {e}"));
        assert_eq!(rep.container, want_container, "{lbl}");
        assert_eq!(rep.format_id.as_deref(), Some("raw"), "{lbl}");
        let want_raw_fmt = if lbl.starts_with("raf") { "raf" } else { lbl };
        assert_eq!(rep.raw_format.as_deref(), Some(want_raw_fmt), "{lbl}");
        assert_eq!(rep.width, Some(w), "{lbl}");
        assert_eq!(rep.height, Some(h), "{lbl}");
        assert_eq!(rep.capabilities.max_bit_depth, bits, "{lbl}");
        assert!(!rep.capabilities.supports_streaming, "{lbl}");
        assert_eq!(
            rep.camera_profile_id.as_deref(),
            Some(want_profile),
            "{lbl}"
        );
    }
}

#[test]
fn agent_probe_sony_arw_subifd_beyond_64k_window() {
    use libimg_agent::{DagDocument, dry_run, probe_source};
    use libimg_core::{ImgError, ImgResult, ResourceBudget};
    use libimg_io::ByteSource;

    struct GuardedSource<'a> {
        data: &'a [u8],
        seekable: bool,
        forbidden_from: u64,
    }

    impl ByteSource for GuardedSource<'_> {
        fn len(&self) -> Option<u64> {
            Some(self.data.len() as u64)
        }

        fn is_seekable(&self) -> bool {
            self.seekable
        }

        fn read_at(&self, offset: u64, dst: &mut [u8]) -> ImgResult<usize> {
            let end = offset.saturating_add(dst.len() as u64);
            assert!(
                end <= self.forbidden_from,
                "probe read [{offset}, {end}) crossed forbidden boundary {}",
                self.forbidden_from
            );
            let off = usize::try_from(offset)
                .map_err(|_| ImgError::malformed("offset overflow", Some(offset)))?;
            if off >= self.data.len() {
                return Ok(0);
            }
            let n = (self.data.len() - off).min(dst.len());
            dst[..n].copy_from_slice(&self.data[off..off + n]);
            Ok(n)
        }
    }

    fn write_ifd_le(buf: &mut [u8], base: usize, entries: &[(u16, u16, u32, Vec<u8>)]) {
        let mut sorted = entries.to_vec();
        sorted.sort_by_key(|e| e.0);
        buf[base..base + 2].copy_from_slice(&(sorted.len() as u16).to_le_bytes());
        let mut extra_off = base + 2 + sorted.len() * 12 + 4;
        for (i, (tag, ftype, count, val)) in sorted.into_iter().enumerate() {
            let p = base + 2 + i * 12;
            buf[p..p + 2].copy_from_slice(&tag.to_le_bytes());
            buf[p + 2..p + 4].copy_from_slice(&ftype.to_le_bytes());
            buf[p + 4..p + 8].copy_from_slice(&count.to_le_bytes());
            if val.len() <= 4 {
                buf[p + 8..p + 8 + val.len()].copy_from_slice(&val);
            } else {
                buf[p + 8..p + 12].copy_from_slice(&(extra_off as u32).to_le_bytes());
                buf[extra_off..extra_off + val.len()].copy_from_slice(&val);
                extra_off += val.len();
            }
        }
    }

    let u16v = |v: u16| v.to_le_bytes().to_vec();
    let u32v = |v: u32| v.to_le_bytes().to_vec();
    let u32pair = |a: u32, b: u32| {
        let mut v = a.to_le_bytes().to_vec();
        v.extend_from_slice(&b.to_le_bytes());
        v
    };

    let sub_off = 0x23752usize; // 145,234 B (> 64 KiB, matching Sony ILCE-1M2 layout)
    let strip_off = 0x40000usize; // 256 KiB
    let (w, h) = (64u32, 32u32);
    let strip_len = w * h; // ARW2: 1 byte/px
    let mut arw = vec![0u8; 512 * 1024];
    arw[0..4].copy_from_slice(b"II*\0");
    arw[4..8].copy_from_slice(&8u32.to_le_bytes());
    // IFD0 has no ImageWidth/ImageLength and no Sony RAW tags, only Make/Model + SubIFD.
    write_ifd_le(
        &mut arw,
        8,
        &[
            (254, 4, 1, u32v(1)),
            (259, 3, 1, u16v(6)),
            (271, 2, 5, b"SONY\0".to_vec()),
            (272, 2, 9, b"ILCE-1M2\0".to_vec()),
            (0x014a, 4, 1, u32v(sub_off as u32)),
        ],
    );
    write_ifd_le(
        &mut arw,
        sub_off,
        &[
            (254, 4, 1, u32v(0)),
            (256, 3, 1, u16v(w as u16)),
            (257, 3, 1, u16v(h as u16)),
            (258, 3, 1, u16v(14)),
            (259, 3, 1, u16v(32767)),
            (262, 3, 1, u16v(32803)),
            (273, 4, 1, u32v(strip_off as u32)),
            (278, 3, 1, u16v(h as u16)),
            (279, 4, 1, u32v(strip_len)),
            (0x7000, 3, 1, u16v(2)),
            (0xc61f, 4, 2, u32pair(12, 12)),
            (0xc620, 4, 2, u32pair(40, 8)),
        ],
    );

    // 1. Seekable probe follows SubIFD > 64 KiB without touching the pixel strip.
    let ctx = AgentContext::new(ResourceBudget::default()).unwrap();
    let seekable = GuardedSource {
        data: &arw,
        seekable: true,
        forbidden_from: strip_off as u64,
    };
    let rep = probe_source(&seekable, &ctx).unwrap();
    assert_eq!(rep.container, "tiff");
    assert_eq!(rep.format_id.as_deref(), Some("raw"));
    assert_eq!(rep.raw_format.as_deref(), Some("arw"));
    assert_eq!(rep.width, Some(w));
    assert_eq!(rep.height, Some(h));
    assert_eq!(rep.default_crop, Some([12, 12, 40, 8]));
    assert_eq!(rep.capabilities.max_bit_depth, 14);
    assert_eq!(rep.camera_profile_id.as_deref(), Some("sony_ilce_1m2"));
    assert!(rep.bytes_read < 70 * 1024, "bytes_read={}", rep.bytes_read);
    assert!(
        !rep.streaming_traps
            .iter()
            .any(|t| t.kind == "header_beyond_64k_window"),
        "unexpected trap: {:?}",
        rep.streaming_traps
    );

    // 2. Non-seekable probe stays strictly <= 64 KiB and degrades cleanly.
    let non_seekable = GuardedSource {
        data: &arw,
        seekable: false,
        forbidden_from: 64 * 1024,
    };
    let ns_rep = probe_source(&non_seekable, &ctx).unwrap();
    assert!(ns_rep.bytes_read <= 64 * 1024);
    assert_eq!(ns_rep.width, None);
    assert!(
        ns_rep
            .streaming_traps
            .iter()
            .any(|t| t.kind == "header_beyond_64k_window")
    );

    // 3. Tight max_bytes_read == 64 KiB in dry_run never reads past 64 KiB.
    let dag = DagDocument::from_json_str(r#"{"version":"libimg.dag@v1","nodes":[]}"#).unwrap();
    let tight_dag = DagDocument::from_json_str(
        r#"{"version":"libimg.dag@v1","source":{"width":64,"height":32},"nodes":[]}"#,
    )
    .unwrap();
    let tight_read_ctx = AgentContext::new(ResourceBudget {
        max_bytes_read: 64 * 1024,
        ..ResourceBudget::default()
    })
    .unwrap();
    let capped_seekable = GuardedSource {
        data: &arw,
        seekable: true,
        forbidden_from: 64 * 1024,
    };
    let tight_plan = dry_run(&tight_dag, Some(&capped_seekable), &tight_read_ctx).unwrap();
    let tight_probe = tight_plan.input_probe.unwrap();
    assert!(tight_probe.bytes_read <= 64 * 1024);
    assert_eq!(tight_probe.width, None);

    // 4. Dimension violation in SubIFD > 64 KiB propagates on probe and fails dry_run.
    let small_w_ctx = AgentContext::new(ResourceBudget {
        max_width: 32,
        ..ResourceBudget::default()
    })
    .unwrap();
    let err = probe_source(&seekable, &small_w_ctx).unwrap_err();
    assert_eq!(err.code.as_ref(), "BUDGET_EXCEEDED", "got {err:?}");
    let fail_plan = dry_run(&dag, Some(&seekable), &small_w_ctx).unwrap();
    assert!(!fail_plan.verdict.is_pass());
    assert_eq!(fail_plan.input_probe.unwrap().width, Some(w));

    // 5. Plain non-RAW TIFF with trailing IFD past 64 KiB is not misclassified as RAW.
    let mut plain = vec![0u8; 128 * 1024];
    let ifd_off = 80 * 1024usize;
    plain[0..4].copy_from_slice(b"II*\0");
    plain[4..8].copy_from_slice(&(ifd_off as u32).to_le_bytes());
    write_ifd_le(
        &mut plain,
        ifd_off,
        &[
            (256, 3, 1, u16v(4)),
            (257, 3, 1, u16v(4)),
            (258, 3, 1, u16v(8)),
            (259, 3, 1, u16v(1)),
            (262, 3, 1, u16v(1)),
            (273, 4, 1, u32v(16)),
            (278, 3, 1, u16v(4)),
            (279, 4, 1, u32v(16)),
        ],
    );
    let plain_rep = probe_bytes(&plain, &ctx).unwrap();
    assert_eq!(plain_rep.format_id.as_deref(), Some("tiff"));
    assert_eq!(plain_rep.raw_format, None);
}
