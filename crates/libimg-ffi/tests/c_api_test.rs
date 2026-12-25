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
use std::sync::OnceLock;

use libimg::{
    BorderMode, CodecFormat, DecodeCapabilities, DecodedImage, ImageSpec, ImgContext, PixelFormat,
    ResourceBudget,
};
use libimg_ffi::{
    LIBIMG_FFI_ABI_VERSION, LibimgBorderMode, LibimgBudget, LibimgContainerKind, LibimgOp,
    LibimgOpClamp, LibimgOpCrop, LibimgOpFlip, LibimgOpKind, LibimgOpLevels, LibimgOpParams,
    LibimgOpResize, LibimgPreflight, LibimgSampleType, LibimgStatus,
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
        let (target_dir, target_triple) = match std::env::var_os("CARGO_TARGET_DIR")
            .map(PathBuf::from)
            .filter(|p| p.is_absolute())
        {
            Some(td) if profile_parent.parent() == Some(td.as_path()) => {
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

    m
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

    let run = Command::new(&bin_path)
        .arg(&sample_path)
        .arg(&bomb_path)
        .arg(&expected_ops_path)
        .arg(&save_path)
        .arg(&bad_save_path)
        .arg(env!("CARGO_PKG_VERSION"))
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
    return (op.kind == LIBIMG_OP_EXPOSURE && libimg_abi_version() == LIBIMG_FFI_ABI_VERSION)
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
