#![forbid(unsafe_code)]

//! End-to-end C99 (and C++ header) integration tests for `libimg-ffi`.
//!
//! Builds `libimg-ffi` (`staticlib` + `cdylib`) offline into the active
//! `CARGO_TARGET_DIR`, compiles `tests/c_api_smoke.c` with
//! `gcc -std=c99 -Wall -Wextra -Werror -Wpedantic`, executes it against both
//! library artifacts, and asserts an exact 1:1 `size_of`/`align_of`/`offset_of!`
//! and enum-discriminant match between `include/libimg.h` and Rust.

use std::collections::BTreeMap;
use std::fs;
use std::mem::{align_of, offset_of, size_of};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, OnceLock};

use libimg::core::{Orientation, Primaries, TransferFn};
use libimg::{
    AvifEncodeOptions, BorderMode, CodecFormat, ColorProfile, DecodeCapabilities, DecodedImage,
    GainMap, GainMapImageFormat, GainMapKind, ImageSpec, ImgContext, PixelFormat, ResourceBudget,
    build_minimal_exif_orientation, encode_avif_with_gain_map,
};
use libimg_ffi::{
    LIBIMG_FFI_ABI_VERSION, LIBIMG_LOOP_INFINITE, LibimgAlphaMode, LibimgBorderMode, LibimgBudget,
    LibimgColorSpace, LibimgContainerKind, LibimgFrame, LibimgFrameBlend, LibimgFrameDisposal,
    LibimgOp, LibimgOpClamp, LibimgOpCrop, LibimgOpFlip, LibimgOpKind, LibimgOpLevels,
    LibimgOpParams, LibimgOpResize, LibimgPreflight, LibimgPrimaries, LibimgSampleType,
    LibimgSequenceInfo, LibimgStatus, LibimgTransferFn,
};
use libimg_test::fuzz::build_png_header_bomb;

struct BuiltArtifacts {
    profile_dir: PathBuf,
    staticlib: PathBuf,
    cdylib: PathBuf,
}

fn manifest_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn ensure_built_libs() -> &'static BuiltArtifacts {
    static BUILT: OnceLock<BuiltArtifacts> = OnceLock::new();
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
            "libimg-ffi",
            "--lib",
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
        let out = cmd.output().expect("spawn cargo build -p libimg-ffi");
        assert!(
            out.status.success(),
            "cargo build -p libimg-ffi failed ({}):\nstdout:\n{}\nstderr:\n{}",
            out.status,
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );

        let staticlib = profile_dir.join("liblibimg_ffi.a");
        let cdylib_name = if cfg!(target_os = "macos") {
            "liblibimg_ffi.dylib"
        } else if cfg!(target_os = "windows") {
            "libimg_ffi.dll"
        } else {
            "liblibimg_ffi.so"
        };
        let cdylib = profile_dir.join(cdylib_name);
        assert!(
            staticlib.is_file(),
            "missing built staticlib at {}",
            staticlib.display()
        );
        assert!(
            cdylib.is_file(),
            "missing built cdylib at {}",
            cdylib.display()
        );

        BuiltArtifacts {
            profile_dir: profile_dir.to_path_buf(),
            staticlib,
            cdylib,
        }
    })
}

fn expected_rust_layout() -> BTreeMap<String, usize> {
    let mut m = BTreeMap::new();
    macro_rules! rec_type {
        ($t:ty) => {
            m.insert(format!("sizeof.{}", stringify!($t)), size_of::<$t>());
            m.insert(format!("alignof.{}", stringify!($t)), align_of::<$t>());
        };
    }
    macro_rules! rec_field {
        ($t:ty, $f:ident) => {
            m.insert(
                format!("offsetof.{}.{}", stringify!($t), stringify!($f)),
                offset_of!($t, $f),
            );
        };
    }
    macro_rules! rec_enum {
        ($c_name:literal, $val:expr) => {
            m.insert(format!("enum.{}", $c_name), $val as usize);
        };
    }

    m.insert(
        "const.LIBIMG_FFI_ABI_VERSION".to_owned(),
        LIBIMG_FFI_ABI_VERSION as usize,
    );

    rec_type!(LibimgStatus);
    rec_type!(LibimgSampleType);
    rec_type!(LibimgContainerKind);
    rec_type!(LibimgBorderMode);
    rec_type!(LibimgOpKind);
    rec_type!(LibimgBudget);
    rec_type!(LibimgPreflight);
    rec_type!(LibimgOpLevels);
    rec_type!(LibimgOpClamp);
    rec_type!(LibimgOpCrop);
    rec_type!(LibimgOpResize);
    rec_type!(LibimgOpFlip);
    rec_type!(LibimgOpParams);
    rec_type!(LibimgOp);

    rec_field!(LibimgBudget, max_width);
    rec_field!(LibimgBudget, max_height);
    rec_field!(LibimgBudget, max_pixels);
    rec_field!(LibimgBudget, max_live_bytes);
    rec_field!(LibimgBudget, max_total_bytes);
    rec_field!(LibimgBudget, max_wall_ms);
    rec_field!(LibimgBudget, max_frames);
    rec_field!(LibimgBudget, max_ifd_entries);
    rec_field!(LibimgBudget, max_scans);
    rec_field!(LibimgBudget, max_decompressed_ratio);
    rec_field!(LibimgBudget, max_chunk_bytes);
    rec_field!(LibimgBudget, max_recursion_depth);
    rec_field!(LibimgBudget, max_bytes_read);
    rec_field!(LibimgBudget, max_range_requests);
    rec_field!(LibimgBudget, max_metadata_bytes);
    rec_field!(LibimgBudget, max_tile_count);

    rec_field!(LibimgPreflight, container);
    rec_field!(LibimgPreflight, width);
    rec_field!(LibimgPreflight, height);
    rec_field!(LibimgPreflight, has_width);
    rec_field!(LibimgPreflight, has_height);
    rec_field!(LibimgPreflight, frames);
    rec_field!(LibimgPreflight, progressive_scans);
    rec_field!(LibimgPreflight, estimated_live_bytes);
    rec_field!(LibimgPreflight, metadata_bytes);
    rec_field!(LibimgPreflight, chunks_or_boxes_inspected);

    rec_field!(LibimgOpLevels, in_min);
    rec_field!(LibimgOpLevels, in_max);
    rec_field!(LibimgOpLevels, gamma);
    rec_field!(LibimgOpLevels, out_min);
    rec_field!(LibimgOpLevels, out_max);

    rec_field!(LibimgOpClamp, min);
    rec_field!(LibimgOpClamp, max);

    rec_field!(LibimgOpCrop, x);
    rec_field!(LibimgOpCrop, y);
    rec_field!(LibimgOpCrop, width);
    rec_field!(LibimgOpCrop, height);

    rec_field!(LibimgOpResize, width);
    rec_field!(LibimgOpResize, height);

    rec_field!(LibimgOpFlip, horizontal);
    rec_field!(LibimgOpFlip, vertical);

    rec_field!(LibimgOp, kind);
    rec_field!(LibimgOp, border);
    rec_field!(LibimgOp, params);

    rec_enum!("LIBIMG_STATUS_OK", LibimgStatus::Ok);
    rec_enum!("LIBIMG_STATUS_NULL_ARG", LibimgStatus::NullArg);
    rec_enum!("LIBIMG_STATUS_INVALID_UTF8", LibimgStatus::InvalidUtf8);
    rec_enum!("LIBIMG_STATUS_INVALID_ARG", LibimgStatus::InvalidArg);
    rec_enum!(
        "LIBIMG_STATUS_BUDGET_EXCEEDED",
        LibimgStatus::BudgetExceeded
    );
    rec_enum!(
        "LIBIMG_STATUS_MALFORMED_CONTAINER",
        LibimgStatus::MalformedContainer
    );
    rec_enum!(
        "LIBIMG_STATUS_UNSUPPORTED_FEATURE",
        LibimgStatus::UnsupportedFeature
    );
    rec_enum!("LIBIMG_STATUS_IO_ERROR", LibimgStatus::IoError);
    rec_enum!("LIBIMG_STATUS_CYCLE_DETECTED", LibimgStatus::CycleDetected);
    rec_enum!("LIBIMG_STATUS_CANCELLED", LibimgStatus::Cancelled);
    rec_enum!(
        "LIBIMG_STATUS_INTEGER_OVERFLOW",
        LibimgStatus::IntegerOverflow
    );
    rec_enum!("LIBIMG_STATUS_INTERNAL_PANIC", LibimgStatus::InternalPanic);

    rec_enum!("LIBIMG_SAMPLE_TYPE_UNKNOWN", LibimgSampleType::Unknown);
    rec_enum!("LIBIMG_SAMPLE_TYPE_U8", LibimgSampleType::U8);
    rec_enum!("LIBIMG_SAMPLE_TYPE_U16", LibimgSampleType::U16);
    rec_enum!("LIBIMG_SAMPLE_TYPE_F16", LibimgSampleType::F16);
    rec_enum!("LIBIMG_SAMPLE_TYPE_F32", LibimgSampleType::F32);

    rec_enum!("LIBIMG_CONTAINER_UNKNOWN", LibimgContainerKind::Unknown);
    rec_enum!("LIBIMG_CONTAINER_PNG", LibimgContainerKind::Png);
    rec_enum!("LIBIMG_CONTAINER_JPEG", LibimgContainerKind::Jpeg);
    rec_enum!("LIBIMG_CONTAINER_TIFF", LibimgContainerKind::Tiff);
    rec_enum!("LIBIMG_CONTAINER_GIF", LibimgContainerKind::Gif);
    rec_enum!("LIBIMG_CONTAINER_WEBP", LibimgContainerKind::Webp);
    rec_enum!("LIBIMG_CONTAINER_ISOBMFF", LibimgContainerKind::Isobmff);
    rec_enum!("LIBIMG_CONTAINER_OPENEXR", LibimgContainerKind::OpenExr);
    rec_enum!("LIBIMG_CONTAINER_JXL", LibimgContainerKind::Jxl);
    rec_enum!("LIBIMG_CONTAINER_PNM", LibimgContainerKind::Pnm);
    rec_enum!("LIBIMG_CONTAINER_QOI", LibimgContainerKind::Qoi);
    rec_enum!("LIBIMG_CONTAINER_BMP", LibimgContainerKind::Bmp);
    rec_enum!("LIBIMG_CONTAINER_TGA", LibimgContainerKind::Tga);
    rec_enum!("LIBIMG_CONTAINER_HDR", LibimgContainerKind::Hdr);
    rec_enum!("LIBIMG_CONTAINER_ICO", LibimgContainerKind::Ico);
    rec_enum!("LIBIMG_CONTAINER_FARBFELD", LibimgContainerKind::Farbfeld);
    rec_enum!("LIBIMG_CONTAINER_DDS", LibimgContainerKind::Dds);
    rec_enum!("LIBIMG_CONTAINER_PSD", LibimgContainerKind::Psd);
    rec_enum!("LIBIMG_CONTAINER_RAW", LibimgContainerKind::Raw);

    rec_enum!("LIBIMG_BORDER_CLAMP", LibimgBorderMode::Clamp);
    rec_enum!("LIBIMG_BORDER_ZERO", LibimgBorderMode::Zero);
    rec_enum!("LIBIMG_BORDER_REFLECT", LibimgBorderMode::Reflect);

    rec_enum!("LIBIMG_OP_EXPOSURE", LibimgOpKind::Exposure);
    rec_enum!("LIBIMG_OP_GAMMA", LibimgOpKind::Gamma);
    rec_enum!("LIBIMG_OP_INVERT", LibimgOpKind::Invert);
    rec_enum!("LIBIMG_OP_WHITE_BALANCE", LibimgOpKind::WhiteBalance);
    rec_enum!("LIBIMG_OP_LEVELS", LibimgOpKind::Levels);
    rec_enum!("LIBIMG_OP_THRESHOLD", LibimgOpKind::Threshold);
    rec_enum!("LIBIMG_OP_SRGB_TO_LINEAR", LibimgOpKind::SrgbToLinear);
    rec_enum!("LIBIMG_OP_LINEAR_TO_SRGB", LibimgOpKind::LinearToSrgb);
    rec_enum!("LIBIMG_OP_PREMUL", LibimgOpKind::Premul);
    rec_enum!("LIBIMG_OP_UNPREMUL", LibimgOpKind::Unpremul);
    rec_enum!("LIBIMG_OP_CLAMP", LibimgOpKind::Clamp);
    rec_enum!("LIBIMG_OP_COLOR_MATRIX_3X3", LibimgOpKind::ColorMatrix3x3);
    rec_enum!("LIBIMG_OP_BOX_BLUR", LibimgOpKind::BoxBlur);
    rec_enum!("LIBIMG_OP_GAUSSIAN_BLUR", LibimgOpKind::GaussianBlur);
    rec_enum!("LIBIMG_OP_SOBEL", LibimgOpKind::Sobel);
    rec_enum!("LIBIMG_OP_CONVOLVE_3X3", LibimgOpKind::Convolve3x3);
    rec_enum!("LIBIMG_OP_CROP", LibimgOpKind::Crop);
    rec_enum!("LIBIMG_OP_RESIZE", LibimgOpKind::Resize);
    rec_enum!("LIBIMG_OP_FLIP", LibimgOpKind::Flip);
    rec_enum!("LIBIMG_OP_ROTATE90", LibimgOpKind::Rotate90);

    // Additive M6 color-space types (existing ABI_VERSION = 1 structs above stay unchanged).
    rec_type!(LibimgPrimaries);
    rec_type!(LibimgTransferFn);
    rec_type!(LibimgAlphaMode);
    rec_type!(LibimgColorSpace);

    rec_field!(LibimgColorSpace, primaries);
    rec_field!(LibimgColorSpace, transfer);
    rec_field!(LibimgColorSpace, alpha);
    rec_field!(LibimgColorSpace, has_cicp);
    rec_field!(LibimgColorSpace, cicp_primaries);
    rec_field!(LibimgColorSpace, cicp_transfer);
    rec_field!(LibimgColorSpace, cicp_matrix);
    rec_field!(LibimgColorSpace, cicp_full_range);
    rec_field!(LibimgColorSpace, has_icc_profile);
    rec_field!(LibimgColorSpace, reserved);

    rec_enum!("LIBIMG_PRIMARIES_UNSPECIFIED", LibimgPrimaries::Unspecified);
    rec_enum!("LIBIMG_PRIMARIES_SRGB", LibimgPrimaries::Srgb);
    rec_enum!("LIBIMG_PRIMARIES_DISPLAY_P3", LibimgPrimaries::DisplayP3);
    rec_enum!("LIBIMG_PRIMARIES_REC2020", LibimgPrimaries::Rec2020);
    rec_enum!("LIBIMG_PRIMARIES_ADOBE_RGB", LibimgPrimaries::AdobeRgb);
    rec_enum!(
        "LIBIMG_PRIMARIES_PRO_PHOTO_RGB",
        LibimgPrimaries::ProPhotoRgb
    );
    rec_enum!("LIBIMG_PRIMARIES_XYZ", LibimgPrimaries::Xyz);
    rec_enum!("LIBIMG_PRIMARIES_CUSTOM", LibimgPrimaries::Custom);

    rec_enum!("LIBIMG_TRANSFER_UNSPECIFIED", LibimgTransferFn::Unspecified);
    rec_enum!("LIBIMG_TRANSFER_SRGB", LibimgTransferFn::Srgb);
    rec_enum!("LIBIMG_TRANSFER_LINEAR", LibimgTransferFn::Linear);
    rec_enum!("LIBIMG_TRANSFER_PQ", LibimgTransferFn::Pq);
    rec_enum!("LIBIMG_TRANSFER_HLG", LibimgTransferFn::Hlg);
    rec_enum!("LIBIMG_TRANSFER_GAMMA22", LibimgTransferFn::Gamma22);
    rec_enum!("LIBIMG_TRANSFER_GAMMA24", LibimgTransferFn::Gamma24);
    rec_enum!("LIBIMG_TRANSFER_CUSTOM", LibimgTransferFn::Custom);

    rec_enum!("LIBIMG_ALPHA_STRAIGHT", LibimgAlphaMode::Straight);
    rec_enum!("LIBIMG_ALPHA_PREMULTIPLIED", LibimgAlphaMode::Premultiplied);
    rec_enum!("LIBIMG_ALPHA_OPAQUE", LibimgAlphaMode::Opaque);

    // Additive M9 multi-frame / multi-page sequence types.
    m.insert(
        "const.LIBIMG_LOOP_INFINITE".to_owned(),
        LIBIMG_LOOP_INFINITE as usize,
    );
    rec_type!(LibimgFrameDisposal);
    rec_type!(LibimgFrameBlend);
    rec_type!(LibimgSequenceInfo);
    rec_type!(LibimgFrame);

    rec_field!(LibimgSequenceInfo, width);
    rec_field!(LibimgSequenceInfo, height);
    rec_field!(LibimgSequenceInfo, loop_count);

    rec_field!(LibimgFrame, image);
    rec_field!(LibimgFrame, delay_ms);
    rec_field!(LibimgFrame, disposal);
    rec_field!(LibimgFrame, blend);
    rec_field!(LibimgFrame, x_offset);
    rec_field!(LibimgFrame, y_offset);
    rec_field!(LibimgFrame, reserved);

    rec_enum!("LIBIMG_DISPOSAL_NONE", LibimgFrameDisposal::None);
    rec_enum!(
        "LIBIMG_DISPOSAL_BACKGROUND",
        LibimgFrameDisposal::Background
    );
    rec_enum!("LIBIMG_DISPOSAL_PREVIOUS", LibimgFrameDisposal::Previous);

    rec_enum!("LIBIMG_BLEND_SOURCE", LibimgFrameBlend::Source);
    rec_enum!("LIBIMG_BLEND_OVER", LibimgFrameBlend::Over);

    m
}

fn build_minimal_iso_21496() -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&0u16.to_be_bytes());
    out.extend_from_slice(&0u16.to_be_bytes());
    out.push(0x40); // single-channel, use_base_color_space
    out.extend_from_slice(&0u32.to_be_bytes());
    out.extend_from_slice(&1u32.to_be_bytes());
    out.extend_from_slice(&2500u32.to_be_bytes());
    out.extend_from_slice(&1000u32.to_be_bytes());
    out.extend_from_slice(&0i32.to_be_bytes());
    out.extend_from_slice(&100u32.to_be_bytes());
    out.extend_from_slice(&200i32.to_be_bytes());
    out.extend_from_slice(&100u32.to_be_bytes());
    out.extend_from_slice(&100u32.to_be_bytes());
    out.extend_from_slice(&100u32.to_be_bytes());
    out.extend_from_slice(&1i32.to_be_bytes());
    out.extend_from_slice(&64u32.to_be_bytes());
    out.extend_from_slice(&1i32.to_be_bytes());
    out.extend_from_slice(&64u32.to_be_bytes());
    out
}

fn compile_and_run_c99(label: &str, link_args: impl FnOnce(&mut Command, &BuiltArtifacts)) {
    let artifacts = ensure_built_libs();
    let dir = tempfile::tempdir().expect("tempdir");
    let bin_path = dir.path().join(format!("c_api_smoke_{label}"));
    let include_dir = manifest_dir().join("include");
    let c_src = manifest_dir().join("tests/c_api_smoke.c");

    let mut gcc = Command::new("gcc");
    gcc.args([
        "-std=c99",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-Wpedantic",
        "-I",
    ])
    .arg(&include_dir)
    .arg(&c_src)
    .arg("-o")
    .arg(&bin_path);
    link_args(&mut gcc, artifacts);

    let compile = gcc.output().expect("spawn gcc");
    assert!(
        compile.status.success(),
        "gcc ({label}) failed ({}):\nstdout:\n{}\nstderr:\n{}",
        compile.status,
        String::from_utf8_lossy(&compile.stdout),
        String::from_utf8_lossy(&compile.stderr),
    );

    // Prepare deterministic 16x12 RGBA8 PNG, B1 PNG header bomb, and Rust Pipeline oracle.
    let (w, h) = (16u32, 12u32);
    let mut pixels = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            pixels.push((x * 11 + y * 3 + 10) as u8);
            pixels.push((x * 5 + y * 13 + 15) as u8);
            pixels.push((x * 7 + y * 9 + 20) as u8);
            pixels.push(255);
        }
    }
    let src_img = DecodedImage::new(
        ImageSpec::new(w, h, PixelFormat::RGBA8).expect("spec"),
        DecodeCapabilities::default(),
        pixels,
    )
    .expect("image");
    let sample_png = libimg::encode_bytes(&src_img, CodecFormat::Png).expect("encode png");
    let b1_bomb = build_png_header_bomb(50_000, 50_000, 8, 6, &[]);

    let ctx = ImgContext::new(ResourceBudget::strict()).expect("strict ctx");
    let expected_ops = ctx
        .pipeline(&src_img)
        .exposure(0.5)
        .gaussian_blur(1.0)
        .border(BorderMode::Reflect)
        .crop(2, 2, 10, 6)
        .flip(true, false)
        .run()
        .expect("pipeline oracle");

    let sample_path = dir.path().join("sample.png");
    let bomb_path = dir.path().join("b1_bomb.png");
    let expected_ops_path = dir.path().join("expected_ops.raw");
    let save_path = dir.path().join("saved.png");
    let bad_save_path = dir.path().join("should_not_exist.unknownext");
    fs::write(&sample_path, &sample_png).expect("write sample");
    fs::write(&bomb_path, &b1_bomb).expect("write bomb");
    fs::write(&expected_ops_path, expected_ops.as_bytes()).expect("write oracle");

    // M6 parity fixtures: Display P3 ICC + EXIF (Rotate90) PNG, AVIF with ISO 21496-1 GainMap,
    // color-conversion / auto-orient oracles, plus PSD and camera RAW corpus samples.
    let p3_icc = ColorProfile::display_p3()
        .to_icc_bytes()
        .expect("display p3 icc");
    let srgb_icc = ColorProfile::srgb().to_icc_bytes().expect("srgb icc");
    let exif = build_minimal_exif_orientation(Orientation::Rotate90);

    let mut p3_img = src_img.clone();
    p3_img.spec.color.primaries = Primaries::DisplayP3;
    p3_img.spec.color.transfer = TransferFn::Srgb;
    p3_img.spec.color.cicp = None;
    p3_img.spec.color.icc_profile = Some(Arc::clone(&p3_icc));
    p3_img.spec.orientation = Some(Orientation::Rotate90);
    p3_img.spec.exif = Some(Arc::from(exif.as_slice()));
    let p3_png = libimg::encode_bytes(&p3_img, CodecFormat::Png).expect("encode p3 png");
    let p3_decoded = ctx.decode_bytes(&p3_png).expect("decode p3 png");
    let expected_srgb = ctx
        .pipeline(&p3_decoded)
        .convert_to_srgb()
        .run()
        .expect("srgb oracle");
    let expected_icc = ctx
        .pipeline(&p3_decoded)
        .convert_icc(&srgb_icc)
        .run()
        .expect("icc oracle");
    let expected_orient = ctx
        .pipeline(&p3_decoded)
        .auto_orient()
        .run()
        .expect("orient oracle");

    let gm = GainMap {
        kind: GainMapKind::Iso21496,
        image_format: GainMapImageFormat::Av1,
        image_data: Arc::from([0x11u8; 64].as_slice()),
        width: Some(8),
        height: Some(6),
        iso_21496: Some(Arc::from(build_minimal_iso_21496())),
        xmp: None,
        primary_xmp: None,
        av1c: Some(Arc::from([0x81u8, 0x00, 0x0C, 0x00].as_slice())),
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

    let corpus_dir = manifest_dir().join("../../fuzz/corpus/fuzz_decode");
    let p3_png_path = dir.path().join("p3_meta.png");
    let p3_icc_path = dir.path().join("p3.icc");
    let srgb_icc_path = dir.path().join("srgb.icc");
    let exif_path = dir.path().join("exif.bin");
    let gm_avif_path = dir.path().join("gainmap.avif");
    let expected_srgb_path = dir.path().join("expected_srgb.raw");
    let expected_icc_path = dir.path().join("expected_icc.raw");
    let expected_orient_path = dir.path().join("expected_orient.raw");
    let psd_path = corpus_dir.join("valid_psd_rle.bin");
    let raw_path = corpus_dir.join("raw_nef_packed12_be.bin");
    let ff_path = corpus_dir.join("valid_farbfeld.bin");
    fs::write(&p3_png_path, &p3_png).expect("write p3 png");
    fs::write(&p3_icc_path, p3_icc.as_ref()).expect("write p3 icc");
    fs::write(&srgb_icc_path, srgb_icc.as_ref()).expect("write srgb icc");
    fs::write(&exif_path, &exif).expect("write exif");
    fs::write(&gm_avif_path, &gm_avif).expect("write gm avif");
    fs::write(&expected_srgb_path, expected_srgb.as_bytes()).expect("write srgb oracle");
    fs::write(&expected_icc_path, expected_icc.as_bytes()).expect("write icc oracle");
    fs::write(&expected_orient_path, expected_orient.as_bytes()).expect("write orient oracle");

    let run = Command::new(&bin_path)
        .arg(&sample_path)
        .arg(&bomb_path)
        .arg(&expected_ops_path)
        .arg(&save_path)
        .arg(&bad_save_path)
        .arg(env!("CARGO_PKG_VERSION"))
        .arg(&p3_png_path)
        .arg(&p3_icc_path)
        .arg(&srgb_icc_path)
        .arg(&exif_path)
        .arg(&gm_avif_path)
        .arg(&expected_srgb_path)
        .arg(&expected_icc_path)
        .arg(&expected_orient_path)
        .arg(&psd_path)
        .arg(&raw_path)
        .arg(&ff_path)
        .output()
        .expect("run compiled C99 binary");
    let stdout = String::from_utf8_lossy(&run.stdout);
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(
        run.status.success(),
        "c_api_smoke ({label}) failed ({}):\nstdout:\n{stdout}\nstderr:\n{stderr}",
        run.status,
    );
    assert!(
        stdout.lines().any(|line| line == "C_API_SMOKE_OK"),
        "missing C_API_SMOKE_OK sentinel in stdout:\n{stdout}"
    );
    assert!(
        !Path::new(&bad_save_path).exists(),
        "failed libimg_save must not create destination file"
    );

    let mut actual = BTreeMap::new();
    for line in stdout.lines() {
        if let Some(rest) = line.strip_prefix("LAYOUT ") {
            let (k, v) = rest.split_once('=').expect("LAYOUT key=value");
            let parsed: usize = v.parse().expect("numeric layout value");
            assert!(
                actual.insert(k.to_owned(), parsed).is_none(),
                "duplicate LAYOUT key {k}"
            );
        }
    }
    let expected = expected_rust_layout();
    assert_eq!(
        actual, expected,
        "C99 header layout diverged from Rust #[repr(C)] layout ({label})"
    );
}

#[test]
fn c99_api_links_and_passes_against_staticlib() {
    compile_and_run_c99("staticlib", |gcc, artifacts| {
        gcc.arg(&artifacts.staticlib)
            .args(["-lpthread", "-ldl", "-lm"]);
    });
}

#[test]
fn c99_api_links_and_passes_against_cdylib() {
    compile_and_run_c99("cdylib", |gcc, artifacts| {
        gcc.arg(&artifacts.cdylib)
            .arg(format!("-Wl,-rpath,{}", artifacts.profile_dir.display()));
    });
}

#[test]
fn header_compiles_and_links_as_cpp17() {
    let artifacts = ensure_built_libs();
    let dir = tempfile::tempdir().expect("tempdir");
    let cpp_src = dir.path().join("header_check.cpp");
    let cpp_bin = dir.path().join("header_check");
    fs::write(
        &cpp_src,
        r#"#include "libimg.h"
#include "libimg.h"
static_assert(LIBIMG_FFI_ABI_VERSION == 1u, "ABI version mismatch");
int main() {
    LibimgOp op = {};
    op.kind = LIBIMG_OP_EXPOSURE;
    op.border = LIBIMG_BORDER_CLAMP;
    op.params.ev = 0.5f;
    LibimgSequenceInfo info = {1u, 1u, LIBIMG_LOOP_INFINITE};
    LibimgFrame frame = {};
    frame.disposal = LIBIMG_DISPOSAL_NONE;
    frame.blend = LIBIMG_BLEND_SOURCE;
    libimg_sequence_free(nullptr);
    return (op.kind == LIBIMG_OP_EXPOSURE && info.loop_count == 0u &&
            frame.reserved == 0u && libimg_abi_version() == LIBIMG_FFI_ABI_VERSION)
        ? 0
        : 1;
}
"#,
    )
    .expect("write cpp probe");

    let out = Command::new("g++")
        .args([
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wpedantic",
            "-I",
        ])
        .arg(manifest_dir().join("include"))
        .arg(&cpp_src)
        .arg("-o")
        .arg(&cpp_bin)
        .arg(&artifacts.cdylib)
        .arg(format!("-Wl,-rpath,{}", artifacts.profile_dir.display()))
        .output()
        .expect("spawn g++");
    assert!(
        out.status.success(),
        "g++ header compile/link failed ({}):\n{}",
        out.status,
        String::from_utf8_lossy(&out.stderr),
    );
    let run = Command::new(&cpp_bin).output().expect("run cpp probe");
    assert!(
        run.status.success(),
        "cpp probe failed ({}):\n{}",
        run.status,
        String::from_utf8_lossy(&run.stderr),
    );
}
