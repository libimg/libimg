#![forbid(unsafe_code)]

//! End-to-end Python integration test for `libimg-py`.
//!
//! Builds `libimg-py` with `--features extension-module --offline --locked`,
//! stages the resulting `cdylib` as `libimg.so` (or `libimg.pyd` on Windows)
//! inside a temporary `PYTHONPATH`, writes deterministic image fixtures and
//! Rust `Pipeline` parity oracles, and runs `tests/python_api_smoke.py` under
//! the real `python3` interpreter (stdlib only — no `numpy` or `maturin`).

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, OnceLock};

use libimg::core::{Orientation, Primaries, TransferFn};
use libimg::{
    AvifEncodeOptions, BitDepth, BorderMode, ChannelLayout, CodecFormat, ColorProfile,
    DecodeCapabilities, DecodedImage, GainMap, GainMapImageFormat, GainMapKind, GifDisposal,
    GifFrameInput, ImageSpec, ImgContext, PixelFormat, ResourceBudget, SampleType,
    build_minimal_exif_orientation, encode_avif_with_gain_map, encode_gif_frames,
};
use libimg_test::fuzz::build_png_header_bomb;

fn manifest_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn ensure_built_extension() -> &'static PathBuf {
    static BUILT: OnceLock<PathBuf> = OnceLock::new();
    BUILT.get_or_init(|| {
        let exe = std::env::current_exe().expect("current_exe");
        // Support both classic `<profile>/deps/<exe>` and Cargo 1.101+
        // `<profile>/build/<pkg>/<hash>/out/<exe>` test-binary layouts.
        let profile_dir = exe
            .ancestors()
            .skip(1)
            .find(|dir| {
                matches!(
                    dir.file_name().and_then(|s| s.to_str()),
                    Some("deps" | "build")
                )
            })
            .and_then(|dir| dir.parent())
            .unwrap_or_else(|| panic!("cannot locate Cargo profile dir from {}", exe.display()));
        let profile_name = profile_dir
            .file_name()
            .and_then(|s| s.to_str())
            .expect("utf-8 profile dir name");
        let profile_parent = profile_dir
            .parent()
            .expect("profile dir in target dir")
            .to_path_buf();
        // Prefer CARGO_LLVM_COV_TARGET_DIR so cargo-llvm-cov's `llvm-cov-target`
        // subdirectory is never mistaken for a `--target` triple.
        let (target_dir, target_triple) = match std::env::var_os("CARGO_LLVM_COV_TARGET_DIR")
            .or_else(|| std::env::var_os("CARGO_TARGET_DIR"))
            .map(PathBuf::from)
            .filter(|p| p.is_absolute())
        {
            Some(td)
                if profile_parent.parent() == Some(td.as_path())
                    && profile_parent.file_name().and_then(|s| s.to_str())
                        != Some("llvm-cov-target") =>
            {
                let triple = profile_parent
                    .file_name()
                    .and_then(|s| s.to_str())
                    .map(str::to_owned);
                (td, triple)
            }
            Some(td) if profile_parent == td => (td, None),
            _ => (profile_parent, None),
        };

        let cargo = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
        let mut cmd = Command::new(cargo);
        cmd.args([
            "build",
            "--offline",
            "--locked",
            "-p",
            "libimg-py",
            "--lib",
            "--features",
            "extension-module",
            "--target-dir",
        ])
        .arg(&target_dir)
        .current_dir(manifest_dir());
        if let Some(triple) = &target_triple {
            cmd.args(["--target", triple]);
        }
        match profile_name {
            "debug" => {}
            "release" => {
                cmd.arg("--release");
            }
            other => {
                cmd.args(["--profile", other]);
            }
        }
        let out = cmd.output().expect("spawn cargo build -p libimg-py");
        assert!(
            out.status.success(),
            "cargo build -p libimg-py --features extension-module failed ({}):\nstdout:\n{}\nstderr:\n{}",
            out.status,
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );

        let cdylib_name = if cfg!(target_os = "macos") {
            "liblibimg_py.dylib"
        } else if cfg!(target_os = "windows") {
            "libimg_py.dll"
        } else {
            "liblibimg_py.so"
        };
        let cdylib = profile_dir.join(cdylib_name);
        assert!(
            cdylib.is_file(),
            "missing built extension cdylib at {}",
            cdylib.display()
        );
        cdylib
    })
}

fn write_oracle(dir: &Path, name: &str, img: &DecodedImage) {
    let mut payload = Vec::with_capacity(8 + img.as_bytes().len());
    payload.extend_from_slice(&img.width().to_le_bytes());
    payload.extend_from_slice(&img.height().to_le_bytes());
    payload.extend_from_slice(img.as_bytes());
    fs::write(dir.join(format!("{name}.oracle")), payload).expect("write oracle");
}

fn build_rgba8_sample() -> DecodedImage {
    let (w, h) = (16u32, 12u32);
    let alphas = [255u8, 200, 128, 0];
    let mut pixels = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            pixels.push((x * 13 + y * 5 + 7) as u8);
            pixels.push((x * 7 + y * 17 + 11) as u8);
            pixels.push((x * 11 + y * 9 + 19) as u8);
            pixels.push(alphas[((x + y) % 4) as usize]);
        }
    }
    DecodedImage::new(
        ImageSpec::new(w, h, PixelFormat::RGBA8).expect("spec"),
        DecodeCapabilities::default(),
        pixels,
    )
    .expect("rgba8 sample")
}

fn write_fixtures(dir: &Path) {
    // 1. 16x12 RGBA8 with varied alpha (0/128/200/255) for strong premul/unpremul oracles.
    let rgba8 = build_rgba8_sample();
    fs::write(dir.join("sample_rgba8.raw"), rgba8.as_bytes()).expect("write raw");
    fs::write(
        dir.join("sample_rgba8.png"),
        libimg::encode_bytes(&rgba8, CodecFormat::Png).expect("encode rgba8 png"),
    )
    .expect("write rgba8 png");

    // 2. 16x12 opaque RGB8 for clean AVIF/BMP/TGA/QOI/ICO checks alongside RGBA8.
    let mut rgb8_px = Vec::with_capacity(16 * 12 * 3);
    for y in 0..12u32 {
        for x in 0..16u32 {
            rgb8_px.push((x * 12 + 20) as u8);
            rgb8_px.push((y * 16 + 30) as u8);
            rgb8_px.push(((x + y) * 7 + 40) as u8);
        }
    }
    let rgb8 = DecodedImage::new(
        ImageSpec::new(16, 12, PixelFormat::RGB8).expect("spec"),
        DecodeCapabilities::default(),
        rgb8_px,
    )
    .expect("rgb8");
    fs::write(
        dir.join("sample_rgb8.png"),
        libimg::encode_bytes(&rgb8, CodecFormat::Png).expect("encode rgb8 png"),
    )
    .expect("write rgb8 png");

    // 3. 9x7 GRAY8 (verifies consistent (H, W, 1) buffer shape).
    let gray8_px: Vec<u8> = (0..(9 * 7)).map(|i| (i * 3 + 17) as u8).collect();
    let gray8 = DecodedImage::new(
        ImageSpec::new(9, 7, PixelFormat::GRAY8).expect("spec"),
        DecodeCapabilities::default(),
        gray8_px,
    )
    .expect("gray8");
    fs::write(dir.join("sample_gray8.raw"), gray8.as_bytes()).expect("write gray8 raw");
    fs::write(
        dir.join("sample_gray8.png"),
        libimg::encode_bytes(&gray8, CodecFormat::Png).expect("encode gray8 png"),
    )
    .expect("write gray8 png");

    // 4. 6x5 RGBA16 (verifies PEP 3118 format 'H', itemsize 2).
    let mut rgba16_px = Vec::with_capacity(6 * 5 * 4 * 2);
    for i in 0..(6 * 5 * 4u32) {
        let v = ((i * 521 + 1000) % 65_536) as u16;
        rgba16_px.extend_from_slice(&v.to_ne_bytes());
    }
    let rgba16 = DecodedImage::new(
        ImageSpec::new(6, 5, PixelFormat::RGBA16).expect("spec"),
        DecodeCapabilities::default(),
        rgba16_px,
    )
    .expect("rgba16");
    fs::write(dir.join("sample_rgba16.raw"), rgba16.as_bytes()).expect("write rgba16 raw");
    fs::write(
        dir.join("sample_rgba16.png"),
        libimg::encode_bytes(&rgba16, CodecFormat::Png).expect("encode rgba16 png"),
    )
    .expect("write rgba16 png");

    // 5. 12x8 RGB F32 Radiance HDR (verifies PEP 3118 format 'f' + HDR codec roundtrip).
    let rgb_f32_fmt =
        PixelFormat::new(ChannelLayout::Rgb, SampleType::F32, BitDepth::B32, false).expect("fmt");
    let mut hdr_px = Vec::with_capacity(12 * 8 * 3 * 4);
    for y in 0..8u32 {
        for x in 0..12u32 {
            for v in [
                0.25 + (x as f32) * 0.3,
                0.1 + (y as f32) * 0.4,
                0.5 + ((x + y) as f32) * 0.15,
            ] {
                hdr_px.extend_from_slice(&v.to_ne_bytes());
            }
        }
    }
    let hdr_img = DecodedImage::new(
        ImageSpec::new(12, 8, rgb_f32_fmt).expect("spec"),
        DecodeCapabilities::default(),
        hdr_px,
    )
    .expect("hdr img");
    fs::write(
        dir.join("sample_rgb_f32.hdr"),
        libimg::encode_bytes(&hdr_img, CodecFormat::Hdr).expect("encode hdr"),
    )
    .expect("write hdr");

    // 6. 4x3 RGBA F32 OpenEXR (verifies exact float32 values incl. > 1.0 and container 'exr').
    let mut exr_px = Vec::with_capacity(4 * 3 * 4 * 4);
    for i in 0..(4 * 3 * 4u32) {
        let v = (i as f32) * 0.125 - 1.0;
        exr_px.extend_from_slice(&v.to_ne_bytes());
    }
    let exr_img = DecodedImage::new(
        ImageSpec::new(4, 3, PixelFormat::RGBA_F32).expect("spec"),
        DecodeCapabilities::default(),
        exr_px,
    )
    .expect("exr img");
    fs::write(dir.join("sample_rgba_f32.raw"), exr_img.as_bytes()).expect("write exr raw");
    fs::write(
        dir.join("sample_rgba_f32.exr"),
        libimg::encode_bytes(&exr_img, CodecFormat::Exr).expect("encode exr"),
    )
    .expect("write exr");

    // 7. 1x1 RGBA8 (both C- and F-contiguous).
    let tiny = DecodedImage::new(
        ImageSpec::new(1, 1, PixelFormat::RGBA8).expect("spec"),
        DecodeCapabilities::default(),
        vec![10, 20, 30, 255],
    )
    .expect("tiny");
    fs::write(
        dir.join("sample_1x1.png"),
        libimg::encode_bytes(&tiny, CodecFormat::Png).expect("encode tiny"),
    )
    .expect("write tiny");

    // 8. 2-frame animated GIF (frame_count == 2 -> BufferError in __getbuffer__).
    let f0 = [255u8, 0, 0, 255].repeat(4 * 4);
    let f1 = [0u8, 255, 0, 255].repeat(4 * 4);
    let gif_bytes = encode_gif_frames(
        4,
        4,
        &[
            GifFrameInput {
                rgba8: &f0,
                delay_cs: 5,
                disposal: GifDisposal::Keep,
            },
            GifFrameInput {
                rgba8: &f1,
                delay_cs: 5,
                disposal: GifDisposal::Keep,
            },
        ],
        true,
    )
    .expect("encode 2-frame gif");
    fs::write(dir.join("sample_anim_2f.gif"), gif_bytes).expect("write gif");

    // 9. B1 PNG header bomb (50_000 x 50_000 RGBA8).
    let b1_bomb = build_png_header_bomb(50_000, 50_000, 8, 6, &[]);
    fs::write(dir.join("b1_bomb.png"), b1_bomb).expect("write b1 bomb");

    // 10. Standalone Rust Pipeline parity oracles for every single one of the 20
    //     ops (non-trivial/asymmetric parameters) + border modes + fused chain.
    let oracle_dir = dir.join("oracles");
    fs::create_dir_all(&oracle_dir).expect("mkdir oracles");
    let ctx = ImgContext::new(ResourceBudget::strict()).expect("strict ctx");
    let color_mat = [[0.7, 0.2, 0.1], [0.05, 0.8, 0.25], [0.3, 0.1, 0.5]];
    let asym_kernel = [[-0.25, 0.0, 0.5], [-0.1, 0.9, 0.2], [0.05, -0.15, 0.1]];

    let oracles: [(&str, DecodedImage); 25] = [
        ("empty", ctx.pipeline(&rgba8).run().unwrap()),
        (
            "exposure",
            ctx.pipeline(&rgba8).exposure(0.5).run().unwrap(),
        ),
        ("gamma", ctx.pipeline(&rgba8).gamma(1.6).run().unwrap()),
        ("invert", ctx.pipeline(&rgba8).invert().run().unwrap()),
        (
            "white_balance",
            ctx.pipeline(&rgba8)
                .white_balance([1.15, 0.9, 0.75])
                .run()
                .unwrap(),
        ),
        (
            "levels",
            ctx.pipeline(&rgba8)
                .levels(0.05, 0.9, 1.3, 0.1, 0.95)
                .run()
                .unwrap(),
        ),
        (
            "threshold",
            ctx.pipeline(&rgba8).threshold(0.45).run().unwrap(),
        ),
        (
            "srgb_to_linear",
            ctx.pipeline(&rgba8).srgb_to_linear().run().unwrap(),
        ),
        (
            "linear_to_srgb",
            ctx.pipeline(&rgba8).linear_to_srgb().run().unwrap(),
        ),
        ("premul", ctx.pipeline(&rgba8).premul().run().unwrap()),
        ("unpremul", ctx.pipeline(&rgba8).unpremul().run().unwrap()),
        ("clamp", ctx.pipeline(&rgba8).clamp(0.2, 0.7).run().unwrap()),
        (
            "color_matrix",
            ctx.pipeline(&rgba8).color_matrix(color_mat).run().unwrap(),
        ),
        ("box_blur", ctx.pipeline(&rgba8).box_blur(2).run().unwrap()),
        (
            "gaussian_blur_clamp",
            ctx.pipeline(&rgba8)
                .gaussian_blur(1.25)
                .border(BorderMode::Clamp)
                .run()
                .unwrap(),
        ),
        (
            "gaussian_blur_zero",
            ctx.pipeline(&rgba8)
                .gaussian_blur(1.25)
                .border(BorderMode::Zero)
                .run()
                .unwrap(),
        ),
        (
            "gaussian_blur_reflect",
            ctx.pipeline(&rgba8)
                .gaussian_blur(1.25)
                .border(BorderMode::Reflect)
                .run()
                .unwrap(),
        ),
        ("sobel", ctx.pipeline(&rgba8).sobel().run().unwrap()),
        (
            "convolve3x3",
            ctx.pipeline(&rgba8)
                .convolve3x3(asym_kernel)
                .border(BorderMode::Reflect)
                .run()
                .unwrap(),
        ),
        (
            "crop",
            ctx.pipeline(&rgba8).crop(2, 3, 10, 6).run().unwrap(),
        ),
        ("resize", ctx.pipeline(&rgba8).resize(11, 7).run().unwrap()),
        (
            "flip_h",
            ctx.pipeline(&rgba8).flip(true, false).run().unwrap(),
        ),
        (
            "flip_v",
            ctx.pipeline(&rgba8).flip(false, true).run().unwrap(),
        ),
        ("rotate90", ctx.pipeline(&rgba8).rotate90(1).run().unwrap()),
        (
            "chained",
            ctx.pipeline(&rgba8)
                .srgb_to_linear()
                .exposure(0.5)
                .white_balance([1.05, 1.0, 0.95])
                .linear_to_srgb()
                .gaussian_blur(1.0)
                .border(BorderMode::Reflect)
                .crop(2, 2, 10, 6)
                .flip(true, false)
                .clamp(0.05, 0.95)
                .run()
                .unwrap(),
        ),
    ];
    for (name, img) in &oracles {
        write_oracle(&oracle_dir, name, img);
    }

    // 11. M6 parity fixtures: ICC, EXIF (Rotate90), ISO 21496-1 GainMap AVIF, color/resize/orient
    //     oracles, plus PSD and camera RAW corpus samples.
    let p3_icc = ColorProfile::display_p3()
        .to_icc_bytes()
        .expect("display p3 icc");
    let srgb_icc = ColorProfile::srgb().to_icc_bytes().expect("srgb icc");
    let exif = build_minimal_exif_orientation(Orientation::Rotate90);
    fs::write(dir.join("display_p3.icc"), p3_icc.as_ref()).expect("write p3 icc");
    fs::write(dir.join("srgb.icc"), srgb_icc.as_ref()).expect("write srgb icc");
    fs::write(dir.join("sample_exif.bin"), &exif).expect("write exif");

    let mut p3_img = rgba8.clone();
    p3_img.spec.color.primaries = Primaries::DisplayP3;
    p3_img.spec.color.transfer = TransferFn::Srgb;
    p3_img.spec.color.cicp = None;
    p3_img.spec.color.icc_profile = Some(Arc::clone(&p3_icc));
    p3_img.spec.orientation = Some(Orientation::Rotate90);
    p3_img.spec.exif = Some(Arc::from(exif.as_slice()));
    let p3_png = libimg::encode_bytes(&p3_img, CodecFormat::Png).expect("encode p3 png");
    fs::write(dir.join("sample_p3_meta.png"), &p3_png).expect("write p3 png");

    let p3_dec = ctx.decode_bytes(&p3_png).expect("decode p3 png");
    write_oracle(
        &oracle_dir,
        "resize_bicubic",
        &ctx.pipeline(&rgba8).resize_bicubic(11, 7).run().unwrap(),
    );
    write_oracle(
        &oracle_dir,
        "resize_lanczos3",
        &ctx.pipeline(&rgba8).resize_lanczos3(11, 7).run().unwrap(),
    );
    write_oracle(
        &oracle_dir,
        "auto_orient",
        &ctx.pipeline(&p3_dec).auto_orient().run().unwrap(),
    );
    write_oracle(
        &oracle_dir,
        "convert_to_srgb",
        &ctx.pipeline(&p3_dec).convert_to_srgb().run().unwrap(),
    );
    write_oracle(
        &oracle_dir,
        "convert_icc_srgb",
        &ctx.pipeline(&p3_dec).convert_icc(&srgb_icc).run().unwrap(),
    );

    let mut iso = Vec::new();
    iso.extend_from_slice(&0u16.to_be_bytes());
    iso.extend_from_slice(&0u16.to_be_bytes());
    iso.push(0x40);
    for v in [0u32, 1, 2500, 1000] {
        iso.extend_from_slice(&v.to_be_bytes());
    }
    for v in [0i32, 100, 200, 100, 100, 100, 1, 64, 1, 64] {
        iso.extend_from_slice(&v.to_be_bytes());
    }
    let xmp = br#"<rdf:Description xmlns:hdrgm="http://ns.adobe.com/hdr-gain-map/1.0/" hdrgm:Version="1.0"/>"#;
    let fake_av1: Vec<u8> = (0..64u8)
        .map(|i| i.wrapping_mul(13).wrapping_add(5))
        .collect();
    let av1c = [0x81u8, 0x00, 0x0C, 0x00];
    let gm = GainMap {
        kind: GainMapKind::Iso21496,
        image_format: GainMapImageFormat::Av1,
        image_data: Arc::from(fake_av1.as_slice()),
        width: Some(8),
        height: Some(6),
        iso_21496: Some(Arc::from(iso.as_slice())),
        xmp: Some(Arc::from(&xmp[..])),
        primary_xmp: None,
        av1c: Some(Arc::from(&av1c[..])),
    };
    let gm_avif = encode_avif_with_gain_map(
        &p3_img.spec,
        &p3_img.data,
        AvifEncodeOptions {
            speed: 10,
            ..AvifEncodeOptions::default()
        },
        Some(&gm),
    )
    .expect("encode gainmap avif");
    fs::write(dir.join("sample_gainmap.avif"), &gm_avif).expect("write gm avif");
    fs::write(dir.join("sample_gm_av1.bin"), &fake_av1).expect("write gm av1");
    fs::write(dir.join("sample_gm_iso.bin"), &iso).expect("write gm iso");
    fs::write(dir.join("sample_gm_xmp.bin"), xmp).expect("write gm xmp");

    let corpus_dir = manifest_dir().join("../../fuzz/corpus/fuzz_decode");
    fs::copy(
        corpus_dir.join("valid_psd_rle.bin"),
        dir.join("sample_psd.psd"),
    )
    .expect("copy psd");
    fs::copy(
        corpus_dir.join("raw_nef_packed12_be.bin"),
        dir.join("sample_raw.nef"),
    )
    .expect("copy nef");
}

#[test]
fn python3_extension_api_and_buffer_protocol() {
    let cdylib = ensure_built_extension();
    let dir = tempfile::tempdir().expect("tempdir");
    let py_path = dir.path().join("pymod");
    let fixtures = dir.path().join("fixtures");
    fs::create_dir_all(&py_path).expect("mkdir pymod");
    fs::create_dir_all(&fixtures).expect("mkdir fixtures");

    let staged_name = if cfg!(target_os = "windows") {
        "libimg.pyd"
    } else {
        "libimg.so"
    };
    let staged = py_path.join(staged_name);
    fs::copy(cdylib, &staged).expect("stage libimg extension module");

    write_fixtures(&fixtures);

    let python = std::env::var_os("PYO3_PYTHON").unwrap_or_else(|| "python3".into());
    let script = manifest_dir().join("tests/python_api_smoke.py");
    let pyproject = manifest_dir().join("pyproject.toml");

    let out = Command::new(&python)
        .arg("-B")
        .arg(&script)
        .arg(&fixtures)
        .arg(&staged)
        .arg(&pyproject)
        .arg(env!("CARGO_PKG_VERSION"))
        .env("PYTHONPATH", &py_path)
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .output()
        .expect("spawn python3");

    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "python_api_smoke.py failed ({}):\nstdout:\n{stdout}\nstderr:\n{stderr}",
        out.status,
    );
    assert!(
        stdout.lines().any(|line| line == "PYTHON_API_SMOKE_OK"),
        "missing PYTHON_API_SMOKE_OK sentinel in stdout:\n{stdout}\nstderr:\n{stderr}"
    );
}
