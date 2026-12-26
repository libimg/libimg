//! Unit tests for `libimg-ffi` boundary invariants, panic containment,
//! NUL-safe error reporting, alignment guards, thread safety, and all 20 ops.

use std::ffi::{CStr, CString, c_char};
use std::mem::{align_of, offset_of, size_of};
use std::ptr;
use std::slice;
use std::thread;

use libimg::core::IoErrorKind;
use libimg::{
    BorderMode, BudgetKind, CodecFormat, ContainerKind, DecodeCapabilities, DecodedImage,
    ImageSpec, ImgContext, ImgError, PixelFormat, ResourceBudget, SampleType, SpatialOp,
};

use super::*;

fn take_c_string(ptr: *mut c_char) -> String {
    assert!(!ptr.is_null(), "expected non-null C string");
    // SAFETY: `ptr` was returned by `libimg-ffi` as an owned NUL-terminated `CString`.
    let owned = unsafe { CStr::from_ptr(ptr) }
        .to_str()
        .expect("libimg-ffi error/output string must be valid UTF-8")
        .to_owned();
    // SAFETY: `ptr` was returned by `libimg-ffi` and is freed exactly once here.
    unsafe { libimg_string_free(ptr) };
    owned
}

fn sample_rgba_image(width: u32, height: u32) -> DecodedImage {
    let spec = ImageSpec::new(width, height, PixelFormat::RGBA8).expect("valid spec");
    let mut data = Vec::with_capacity((width * height * 4) as usize);
    for y in 0..height {
        for x in 0..width {
            data.push(((x * 17 + y * 5) % 200 + 20) as u8);
            data.push(((x * 7 + y * 23) % 200 + 20) as u8);
            data.push(((x * 13 + y * 11) % 200 + 20) as u8);
            data.push(200);
        }
    }
    DecodedImage::new(spec, DecodeCapabilities::default(), data).expect("valid image")
}

fn make_op(kind: LibimgOpKind, border: LibimgBorderMode, params: LibimgOpParams) -> LibimgOp {
    LibimgOp {
        kind: kind as u32,
        border: border as u32,
        params,
    }
}

fn misaligned_const<T>(buf: &[u64; 32]) -> *const T {
    assert!(align_of::<T>() > 1, "type must require alignment > 1");
    let base = buf.as_ptr().cast::<u8>();
    // SAFETY: `buf` is 256 bytes, so byte offset 1 stays strictly in bounds; never dereferenced.
    unsafe { base.add(1) }.cast::<T>()
}

fn misaligned_mut<T>(buf: &mut [u64; 32]) -> *mut T {
    assert!(align_of::<T>() > 1, "type must require alignment > 1");
    let base = buf.as_mut_ptr().cast::<u8>();
    // SAFETY: `buf` is 256 bytes, so byte offset 1 stays strictly in bounds; never dereferenced.
    unsafe { base.add(1) }.cast::<T>()
}

#[test]
fn opaque_handles_are_send_and_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<LibimgContext>();
    assert_send_sync::<LibimgImage>();
    assert_send_sync::<LibimgSequence>();
}

#[test]
fn ffi_guard_catches_panics_and_sanitizes_interior_nuls() {
    let mut err: *mut c_char = ptr::null_mut();

    // SAFETY: `&mut err` is a valid, aligned, writable stack pointer.
    let status = unsafe {
        ffi_guard(&mut err, || -> Result<(), FfiError> {
            panic!("boom\0after\0nul");
        })
    };
    assert_eq!(status, LibimgStatus::InternalPanic);
    assert_eq!(
        take_c_string(err),
        "internal panic: boom\u{FFFD}after\u{FFFD}nul"
    );

    // Owned String panic payload.
    // SAFETY: `&mut err` is a valid, aligned, writable stack pointer.
    let status = unsafe {
        ffi_guard(&mut err, || -> Result<(), FfiError> {
            let msg = format!("owned-{}\0tail", 42);
            std::panic::panic_any(msg);
        })
    };
    assert_eq!(status, LibimgStatus::InternalPanic);
    assert_eq!(take_c_string(err), "internal panic: owned-42\u{FFFD}tail");

    // Non-string panic payload.
    // SAFETY: `&mut err` is a valid, aligned, writable stack pointer.
    let status = unsafe {
        ffi_guard(&mut err, || -> Result<(), FfiError> {
            std::panic::panic_any(1234u32);
        })
    };
    assert_eq!(status, LibimgStatus::InternalPanic);
    assert_eq!(take_c_string(err), "internal panic: non-string payload");

    // Panic with null `out_err` still returns `InternalPanic` without crashing.
    // SAFETY: null `out_err` is explicitly allowed.
    let status = unsafe {
        ffi_guard(ptr::null_mut(), || -> Result<(), FfiError> {
            panic!("ignored");
        })
    };
    assert_eq!(status, LibimgStatus::InternalPanic);

    // Ordinary error message with interior NUL is sanitized cleanly.
    // SAFETY: `&mut err` is a valid, aligned, writable stack pointer.
    let status = unsafe {
        ffi_guard(&mut err, || {
            Err(FfiError::new(
                LibimgStatus::MalformedContainer,
                "bad\0header\0",
            ))
        })
    };
    assert_eq!(status, LibimgStatus::MalformedContainer);
    assert_eq!(take_c_string(err), "bad\u{FFFD}header\u{FFFD}");

    // `ffi_guard_value` returns fallback on panic.
    let v = ffi_guard_value(77u32, || -> u32 { panic!("getter panic") });
    assert_eq!(v, 77);
}

#[test]
fn error_sample_and_container_mappings_are_exhaustive() {
    assert_eq!(
        LibimgStatus::from(&ImgError::budget_exceeded(BudgetKind::Width, 10, 20)),
        LibimgStatus::BudgetExceeded
    );
    assert_eq!(
        LibimgStatus::from(&ImgError::malformed("x", None)),
        LibimgStatus::MalformedContainer
    );
    assert_eq!(
        LibimgStatus::from(&ImgError::unsupported("x", None)),
        LibimgStatus::UnsupportedFeature
    );
    assert_eq!(
        LibimgStatus::from(&ImgError::IoError {
            io_kind: IoErrorKind::NotFound,
            message: "missing".to_owned(),
            offset: None,
        }),
        LibimgStatus::IoError
    );
    assert_eq!(
        LibimgStatus::from(&ImgError::CycleDetected {
            offset: 8,
            step: 2,
            depth: 1,
            limit: Some(64),
        }),
        LibimgStatus::CycleDetected
    );
    assert_eq!(
        LibimgStatus::from(&ImgError::Cancelled {
            reason: "stop".to_owned(),
        }),
        LibimgStatus::Cancelled
    );
    assert_eq!(
        LibimgStatus::from(&ImgError::overflow("mul", Some(1), Some(2))),
        LibimgStatus::IntegerOverflow
    );

    assert_eq!(LibimgSampleType::from(SampleType::U8), LibimgSampleType::U8);
    assert_eq!(
        LibimgSampleType::from(SampleType::U16),
        LibimgSampleType::U16
    );
    assert_eq!(
        LibimgSampleType::from(SampleType::F16),
        LibimgSampleType::F16
    );
    assert_eq!(
        LibimgSampleType::from(SampleType::F32),
        LibimgSampleType::F32
    );

    assert_eq!(
        LibimgContainerKind::from(ContainerKind::Unknown),
        LibimgContainerKind::Unknown
    );
    assert_eq!(
        LibimgContainerKind::from(ContainerKind::Png),
        LibimgContainerKind::Png
    );
    assert_eq!(
        LibimgContainerKind::from(ContainerKind::Ico),
        LibimgContainerKind::Ico
    );

    assert_eq!(
        ResourceBudget::from(libimg_budget_default()),
        ResourceBudget::default()
    );
    assert_eq!(
        ResourceBudget::from(libimg_budget_strict()),
        ResourceBudget::strict()
    );
}

#[test]
fn misaligned_pointers_and_invalid_lengths_are_rejected_without_ub() {
    let mut scratch = [0u64; 32];
    let mut err: *mut c_char = ptr::null_mut();
    let mut ctx: *mut LibimgContext = ptr::null_mut();

    // Misaligned `out_err` returns InvalidArg without writing through it.
    let bad_err = misaligned_mut::<*mut c_char>(&mut scratch);
    // SAFETY: `bad_err` is intentionally misaligned so `ffi_guard` refuses to write it;
    // `&mut ctx` is valid and writable.
    let st = unsafe { libimg_context_default(&mut ctx, bad_err) };
    assert_eq!(st, LibimgStatus::InvalidArg);
    assert!(ctx.is_null());

    // Misaligned `budget`.
    let bad_budget = misaligned_const::<LibimgBudget>(&scratch);
    // SAFETY: `bad_budget` is misaligned and rejected before dereference.
    let st = unsafe { libimg_context_new(bad_budget, &mut ctx, &mut err) };
    assert_eq!(st, LibimgStatus::InvalidArg);
    assert!(take_c_string(err).contains("aligned"));

    // Misaligned `out_ctx`.
    let bad_out_ctx = misaligned_mut::<*mut LibimgContext>(&mut scratch);
    // SAFETY: `bad_out_ctx` is misaligned and rejected before write.
    let st = unsafe { libimg_context_default(bad_out_ctx, &mut err) };
    assert_eq!(st, LibimgStatus::InvalidArg);
    assert!(take_c_string(err).contains("aligned"));

    // Misaligned `image` getters and frees return safe sentinels / no-op.
    let bad_img = misaligned_const::<LibimgImage>(&scratch);
    // SAFETY: `bad_img` is misaligned and rejected before dereference.
    unsafe {
        assert_eq!(libimg_image_width(bad_img), 0);
        assert_eq!(libimg_image_height(bad_img), 0);
        assert_eq!(libimg_image_channels(bad_img), 0);
        assert_eq!(libimg_image_sample_type(bad_img), LibimgSampleType::Unknown);
        assert_eq!(libimg_image_bit_depth(bad_img), 0);
        assert!(libimg_image_data(bad_img).is_null());
        assert_eq!(libimg_image_len(bad_img), 0);
        libimg_image_free(misaligned_mut::<LibimgImage>(&mut scratch));
        libimg_context_free(misaligned_mut::<LibimgContext>(&mut scratch));
    }

    // Create a valid context & image to test misaligned `ops` and overflowing `ops_len`.
    let strict = libimg_budget_strict();
    // SAFETY: valid stack pointers.
    let st = unsafe { libimg_context_new(&strict, &mut ctx, &mut err) };
    assert_eq!(st, LibimgStatus::Ok);
    let img_handle = Box::into_raw(Box::new(LibimgImage {
        inner: sample_rgba_image(8, 8),
    }));
    let mut out_img: *mut LibimgImage = ptr::null_mut();

    let bad_ops = misaligned_const::<LibimgOp>(&scratch);
    // SAFETY: `ctx` and `img_handle` are live; `bad_ops` is misaligned and rejected before read.
    let st = unsafe { libimg_apply_ops(ctx, img_handle, bad_ops, 1, &mut out_img, &mut err) };
    assert_eq!(st, LibimgStatus::InvalidArg);
    assert!(take_c_string(err).contains("aligned"));
    assert!(out_img.is_null());

    let valid_op = LibimgOp::default();
    // Overflowing `ops_len * size_of::<LibimgOp>()` and exceeding `isize::MAX`.
    for bad_len in [
        usize::MAX,
        (isize::MAX as usize) / size_of::<LibimgOp>() + 1,
    ] {
        // SAFETY: `bad_len` fails the byte-length bound before `slice::from_raw_parts`.
        let st = unsafe {
            libimg_apply_ops(ctx, img_handle, &valid_op, bad_len, &mut out_img, &mut err)
        };
        assert_eq!(st, LibimgStatus::InvalidArg);
        assert!(!take_c_string(err).is_empty());
        assert!(out_img.is_null());
    }

    // `data` with `len > max_bytes_read` is rejected before `slice::from_raw_parts`.
    let dummy = [0u8; 1];
    let mut pf = LibimgPreflight::default();
    let over_budget = (strict.max_bytes_read as usize) + 1;
    // SAFETY: `over_budget` exceeds `strict.max_bytes_read` and is rejected before slicing.
    let st = unsafe { libimg_preflight(ctx, dummy.as_ptr(), over_budget, &mut pf, &mut err) };
    assert_eq!(st, LibimgStatus::BudgetExceeded);
    assert!(take_c_string(err).contains("BytesRead"));

    // `libimg_bytes_free` ignores null, zero-len, and > isize::MAX without UB.
    let mut dummy_mut = [0u8; 1];
    // SAFETY: all three calls hit the early-return guard without calling `Box::from_raw`.
    unsafe {
        libimg_bytes_free(ptr::null_mut(), 0);
        libimg_bytes_free(ptr::null_mut(), 64);
        libimg_bytes_free(dummy_mut.as_mut_ptr(), 0);
        libimg_bytes_free(dummy_mut.as_mut_ptr(), usize::MAX);
        libimg_image_free(img_handle);
        libimg_context_free(ctx);
    }
}

#[test]
fn all_twenty_ops_match_rust_pipeline_and_reject_bad_tags() {
    let src = sample_rgba_image(12, 10);
    let rust_ctx = ImgContext::new(ResourceBudget::strict()).expect("ctx");
    let ffi_ctx = Box::into_raw(Box::new(LibimgContext {
        inner: rust_ctx.clone(),
    }));
    let ffi_src = Box::into_raw(Box::new(LibimgImage { inner: src.clone() }));

    let mat = [0.9, 0.05, 0.05, 0.0, 1.0, 0.0, 0.1, 0.0, 0.9];
    let kernel = [0.0, -0.5, 0.25, -0.1, 1.5, 0.2, 0.0, -0.25, -0.1];

    let ops = [
        make_op(
            LibimgOpKind::SrgbToLinear,
            LibimgBorderMode::Clamp,
            LibimgOpParams::default(),
        ),
        make_op(
            LibimgOpKind::Exposure,
            LibimgBorderMode::Clamp,
            LibimgOpParams { ev: 0.25 },
        ),
        make_op(
            LibimgOpKind::Gamma,
            LibimgBorderMode::Clamp,
            LibimgOpParams { gamma: 1.1 },
        ),
        make_op(
            LibimgOpKind::WhiteBalance,
            LibimgBorderMode::Clamp,
            LibimgOpParams {
                white_balance: [1.05, 1.0, 0.95],
            },
        ),
        make_op(
            LibimgOpKind::Levels,
            LibimgBorderMode::Clamp,
            LibimgOpParams {
                levels: LibimgOpLevels {
                    in_min: 0.05,
                    in_max: 0.95,
                    gamma: 1.3,
                    out_min: 0.1,
                    out_max: 0.9,
                },
            },
        ),
        make_op(
            LibimgOpKind::ColorMatrix3x3,
            LibimgBorderMode::Clamp,
            LibimgOpParams { matrix3x3: mat },
        ),
        make_op(
            LibimgOpKind::Premul,
            LibimgBorderMode::Clamp,
            LibimgOpParams::default(),
        ),
        make_op(
            LibimgOpKind::Unpremul,
            LibimgBorderMode::Clamp,
            LibimgOpParams::default(),
        ),
        make_op(
            LibimgOpKind::LinearToSrgb,
            LibimgBorderMode::Clamp,
            LibimgOpParams::default(),
        ),
        make_op(
            LibimgOpKind::Invert,
            LibimgBorderMode::Clamp,
            LibimgOpParams::default(),
        ),
        make_op(
            LibimgOpKind::Clamp,
            LibimgBorderMode::Clamp,
            LibimgOpParams {
                clamp: LibimgOpClamp { min: 0.0, max: 1.0 },
            },
        ),
        make_op(
            LibimgOpKind::BoxBlur,
            LibimgBorderMode::Clamp,
            LibimgOpParams { radius: 1 },
        ),
        make_op(
            LibimgOpKind::GaussianBlur,
            LibimgBorderMode::Reflect,
            LibimgOpParams { sigma: 0.8 },
        ),
        make_op(
            LibimgOpKind::Convolve3x3,
            LibimgBorderMode::Zero,
            LibimgOpParams { kernel3x3: kernel },
        ),
        make_op(
            LibimgOpKind::Sobel,
            LibimgBorderMode::Clamp,
            LibimgOpParams::default(),
        ),
        make_op(
            LibimgOpKind::Threshold,
            LibimgBorderMode::Clamp,
            LibimgOpParams { threshold: 0.2 },
        ),
        make_op(
            LibimgOpKind::Crop,
            LibimgBorderMode::Clamp,
            LibimgOpParams {
                crop: LibimgOpCrop {
                    x: 1,
                    y: 1,
                    width: 8,
                    height: 6,
                },
            },
        ),
        make_op(
            LibimgOpKind::Resize,
            LibimgBorderMode::Reflect,
            LibimgOpParams {
                resize: LibimgOpResize {
                    width: 6,
                    height: 4,
                },
            },
        ),
        make_op(
            LibimgOpKind::Flip,
            LibimgBorderMode::Clamp,
            LibimgOpParams {
                flip: LibimgOpFlip {
                    horizontal: 1,
                    vertical: 0,
                },
            },
        ),
        make_op(
            LibimgOpKind::Rotate90,
            LibimgBorderMode::Clamp,
            LibimgOpParams { quarter_turns: 1 },
        ),
    ];

    let pre_sobel_pipe = rust_ctx
        .pipeline(&src)
        .srgb_to_linear()
        .exposure(0.25)
        .gamma(1.1)
        .white_balance([1.05, 1.0, 0.95])
        .levels(0.05, 0.95, 1.3, 0.1, 0.9)
        .color_matrix([[0.9, 0.05, 0.05], [0.0, 1.0, 0.0], [0.1, 0.0, 0.9]])
        .premul()
        .unpremul()
        .linear_to_srgb()
        .invert()
        .clamp(0.0, 1.0)
        .spatial(SpatialOp::BoxBlur {
            radius: 1,
            border: BorderMode::Clamp,
        })
        .spatial(SpatialOp::SeparableGaussian {
            sigma: 0.8,
            border: BorderMode::Reflect,
        })
        .spatial(SpatialOp::Convolve3x3 {
            kernel: [[0.0, -0.5, 0.25], [-0.1, 1.5, 0.2], [0.0, -0.25, -0.1]],
            border: BorderMode::Zero,
        });
    let expected_pre_sobel = pre_sobel_pipe.run().expect("pre-sobel pipeline succeeds");
    let expected = pre_sobel_pipe
        .spatial(SpatialOp::Sobel {
            border: BorderMode::Clamp,
        })
        .threshold(0.2)
        .crop(1, 1, 8, 6)
        .spatial(SpatialOp::BilinearResize {
            dst_width: 6,
            dst_height: 4,
            border: BorderMode::Reflect,
        })
        .flip(true, false)
        .rotate90(1)
        .run()
        .expect("rust pipeline succeeds");

    let assert_matches = |label: &str, slice_ops: &[LibimgOp], want: &DecodedImage| {
        let mut out: *mut LibimgImage = ptr::null_mut();
        let mut e: *mut c_char = ptr::null_mut();
        // SAFETY: `ffi_ctx`, `ffi_src`, `slice_ops`, and out pointers are live and initialized.
        let st = unsafe {
            libimg_apply_ops(
                ffi_ctx,
                ffi_src,
                slice_ops.as_ptr(),
                slice_ops.len(),
                &mut out,
                &mut e,
            )
        };
        assert_eq!(st, LibimgStatus::Ok, "{label}");
        assert!(e.is_null(), "{label}");
        // SAFETY: `out` was just returned by `libimg_apply_ops` and is non-null.
        unsafe {
            assert_eq!(libimg_image_width(out), want.width(), "{label}");
            assert_eq!(libimg_image_height(out), want.height(), "{label}");
            let data = slice::from_raw_parts(libimg_image_data(out), libimg_image_len(out));
            assert_eq!(data, want.as_bytes(), "{label}");
            libimg_image_free(out);
        }
    };

    // Check pre-Sobel/pre-Threshold output and standalone premul/unpremul/levels/matrix/kernel
    // so neither binarization nor adjacent cancellation can mask field-order/transposition bugs.
    assert_matches("pre_sobel", &ops[..14], &expected_pre_sobel);
    assert_matches(
        "levels",
        &ops[4..5],
        &rust_ctx
            .pipeline(&src)
            .levels(0.05, 0.95, 1.3, 0.1, 0.9)
            .run()
            .expect("levels"),
    );
    assert_matches(
        "color_matrix_3x3",
        &ops[5..6],
        &rust_ctx
            .pipeline(&src)
            .color_matrix([[0.9, 0.05, 0.05], [0.0, 1.0, 0.0], [0.1, 0.0, 0.9]])
            .run()
            .expect("color_matrix"),
    );
    assert_matches(
        "premul",
        &ops[6..7],
        &rust_ctx.pipeline(&src).premul().run().expect("premul"),
    );
    assert_matches(
        "unpremul",
        &ops[7..8],
        &rust_ctx.pipeline(&src).unpremul().run().expect("unpremul"),
    );
    assert_matches(
        "convolve_3x3",
        &ops[13..14],
        &rust_ctx
            .pipeline(&src)
            .spatial(SpatialOp::Convolve3x3 {
                kernel: [[0.0, -0.5, 0.25], [-0.1, 1.5, 0.2], [0.0, -0.25, -0.1]],
                border: BorderMode::Zero,
            })
            .run()
            .expect("convolve_3x3"),
    );
    assert_matches(
        "threshold",
        &ops[15..16],
        &rust_ctx
            .pipeline(&src)
            .threshold(0.2)
            .run()
            .expect("threshold"),
    );
    assert_matches("all_20", &ops, &expected);

    let mut out_img: *mut LibimgImage = ptr::null_mut();
    let mut err: *mut c_char = ptr::null_mut();

    // Out-of-range op kind and border mode return InvalidArg cleanly (no enum UB).
    let bad_kind = LibimgOp {
        kind: 999,
        ..LibimgOp::default()
    };
    // SAFETY: valid initialized `LibimgOp` with raw `u32` tag.
    let st = unsafe { libimg_apply_ops(ffi_ctx, ffi_src, &bad_kind, 1, &mut out_img, &mut err) };
    assert_eq!(st, LibimgStatus::InvalidArg);
    assert!(take_c_string(err).contains("invalid op kind 999"));

    let bad_border = LibimgOp {
        kind: LibimgOpKind::GaussianBlur as u32,
        border: 42,
        params: LibimgOpParams { sigma: 1.0 },
    };
    // SAFETY: valid initialized `LibimgOp` with raw `u32` border tag.
    let st = unsafe { libimg_apply_ops(ffi_ctx, ffi_src, &bad_border, 1, &mut out_img, &mut err) };
    assert_eq!(st, LibimgStatus::InvalidArg);
    assert!(take_c_string(err).contains("invalid border mode 42"));

    // Non-finite sigma is rejected by Pipeline validation.
    let nan_blur = make_op(
        LibimgOpKind::GaussianBlur,
        LibimgBorderMode::Clamp,
        LibimgOpParams { sigma: f32::NAN },
    );
    // SAFETY: valid initialized `LibimgOp`.
    let st = unsafe { libimg_apply_ops(ffi_ctx, ffi_src, &nan_blur, 1, &mut out_img, &mut err) };
    assert_eq!(st, LibimgStatus::MalformedContainer);
    assert!(!take_c_string(err).is_empty());

    // Resize exceeding strict budget is rejected with BudgetExceeded before allocation.
    let huge_resize = make_op(
        LibimgOpKind::Resize,
        LibimgBorderMode::Clamp,
        LibimgOpParams {
            resize: LibimgOpResize {
                width: 20_000,
                height: 20_000,
            },
        },
    );
    // SAFETY: valid initialized `LibimgOp`.
    let st = unsafe { libimg_apply_ops(ffi_ctx, ffi_src, &huge_resize, 1, &mut out_img, &mut err) };
    assert_eq!(st, LibimgStatus::BudgetExceeded);
    assert!(!take_c_string(err).is_empty());

    // SAFETY: uniquely owned handles freed once.
    unsafe {
        libimg_image_free(ffi_src);
        libimg_context_free(ffi_ctx);
    }
}

#[test]
fn concurrent_calls_share_context_and_isolate_out_err() {
    let ctx = LibimgContext {
        inner: ImgContext::new(ResourceBudget::strict()).expect("ctx"),
    };
    let png = libimg::encode_bytes(&sample_rgba_image(6, 5), CodecFormat::Png).expect("png");

    thread::scope(|scope| {
        for tid in 0..8usize {
            let ctx_ref = &ctx;
            let png_ref = &png;
            scope.spawn(move || {
                let ctx_ptr: *const LibimgContext = ctx_ref;
                let bad_fmt_name = format!("no_such_fmt_{tid}");
                let bad_fmt = CString::new(bad_fmt_name.as_str()).expect("cstr");
                for _ in 0..16 {
                    let mut img: *mut LibimgImage = ptr::null_mut();
                    let mut err: *mut c_char = ptr::null_mut();
                    // SAFETY: `ctx_ref` and `png_ref` outlive the scoped thread and are immutable.
                    let st = unsafe {
                        libimg_decode_bytes_as(
                            ctx_ptr,
                            png_ref.as_ptr(),
                            png_ref.len(),
                            bad_fmt.as_ptr(),
                            &mut img,
                            &mut err,
                        )
                    };
                    assert_eq!(st, LibimgStatus::UnsupportedFeature);
                    assert!(img.is_null());
                    let msg = take_c_string(err);
                    assert!(
                        msg.contains(&bad_fmt_name),
                        "thread {tid} saw cross-contaminated error: {msg}"
                    );

                    // SAFETY: `ctx_ref` and `png_ref` outlive the scoped thread.
                    let st = unsafe {
                        libimg_decode_bytes(
                            ctx_ptr,
                            png_ref.as_ptr(),
                            png_ref.len(),
                            &mut img,
                            &mut err,
                        )
                    };
                    assert_eq!(st, LibimgStatus::Ok);
                    assert!(err.is_null());
                    // SAFETY: `img` is uniquely owned by this thread.
                    unsafe {
                        assert_eq!(libimg_image_width(img), 6);
                        assert_eq!(libimg_image_height(img), 5);
                        libimg_image_free(img);
                    }
                }
            });
        }
    });
}

#[test]
fn u16_image_sample_type_and_bit_depth_reported() {
    let spec = ImageSpec::new(2, 2, PixelFormat::RGBA16).expect("spec");
    let img = DecodedImage::new(
        spec,
        DecodeCapabilities::default(),
        vec![0u8; 2 * 2 * 4 * 2],
    )
    .expect("img");
    let handle = LibimgImage { inner: img };
    // SAFETY: `&handle` is a live stack-allocated `LibimgImage`.
    unsafe {
        assert_eq!(libimg_image_width(&handle), 2);
        assert_eq!(libimg_image_height(&handle), 2);
        assert_eq!(libimg_image_channels(&handle), 4);
        assert_eq!(libimg_image_sample_type(&handle), LibimgSampleType::U16);
        assert_eq!(libimg_image_bit_depth(&handle), 16);
        assert_eq!(libimg_image_len(&handle), 32);
    }

    // An empty backing buffer yields NULL rather than Rust's dangling non-null pointer.
    let empty_handle = LibimgImage {
        inner: DecodedImage {
            spec: ImageSpec::new(1, 1, PixelFormat::RGBA8).expect("spec"),
            capabilities: DecodeCapabilities::default(),
            data: Vec::new(),
            gain_map: None,
        },
    };
    // SAFETY: `&empty_handle` is a live stack-allocated `LibimgImage`.
    unsafe {
        assert!(libimg_image_data(&empty_handle).is_null());
        assert_eq!(libimg_image_len(&empty_handle), 0);
    }
}

#[test]
fn repr_c_op_layout_is_compact() {
    assert_eq!(size_of::<LibimgOpParams>(), 36);
    assert_eq!(align_of::<LibimgOpParams>(), 4);
    assert_eq!(size_of::<LibimgOp>(), 44);
    assert_eq!(align_of::<LibimgOp>(), 4);
    assert_eq!(offset_of!(LibimgOp, kind), 0);
    assert_eq!(offset_of!(LibimgOp, border), 4);
    assert_eq!(offset_of!(LibimgOp, params), 8);
}

#[test]
fn m6_color_space_layout_and_empty_metadata_pointers() {
    use libimg::core::{AlphaMode, Cicp, ColorInfo, Primaries, TransferFn};
    use std::sync::Arc;

    assert_eq!(size_of::<LibimgColorSpace>(), 20);
    assert_eq!(align_of::<LibimgColorSpace>(), 4);
    assert_eq!(offset_of!(LibimgColorSpace, primaries), 0);
    assert_eq!(offset_of!(LibimgColorSpace, transfer), 4);
    assert_eq!(offset_of!(LibimgColorSpace, alpha), 8);
    assert_eq!(offset_of!(LibimgColorSpace, has_cicp), 12);
    assert_eq!(offset_of!(LibimgColorSpace, has_icc_profile), 17);
    assert_eq!(offset_of!(LibimgColorSpace, reserved), 18);

    for (src, dst) in [
        (Primaries::Unspecified, LibimgPrimaries::Unspecified),
        (Primaries::Srgb, LibimgPrimaries::Srgb),
        (Primaries::DisplayP3, LibimgPrimaries::DisplayP3),
        (Primaries::Rec2020, LibimgPrimaries::Rec2020),
        (Primaries::AdobeRgb, LibimgPrimaries::AdobeRgb),
        (Primaries::ProPhotoRgb, LibimgPrimaries::ProPhotoRgb),
        (Primaries::Xyz, LibimgPrimaries::Xyz),
        (Primaries::Custom(42), LibimgPrimaries::Custom),
    ] {
        assert_eq!(LibimgPrimaries::from(src), dst);
    }
    for (src, dst) in [
        (TransferFn::Unspecified, LibimgTransferFn::Unspecified),
        (TransferFn::Srgb, LibimgTransferFn::Srgb),
        (TransferFn::Linear, LibimgTransferFn::Linear),
        (TransferFn::Pq, LibimgTransferFn::Pq),
        (TransferFn::Hlg, LibimgTransferFn::Hlg),
        (TransferFn::Gamma22, LibimgTransferFn::Gamma22),
        (TransferFn::Gamma24, LibimgTransferFn::Gamma24),
        (TransferFn::Custom(7), LibimgTransferFn::Custom),
    ] {
        assert_eq!(LibimgTransferFn::from(src), dst);
    }
    for (src, dst) in [
        (AlphaMode::Straight, LibimgAlphaMode::Straight),
        (AlphaMode::Premultiplied, LibimgAlphaMode::Premultiplied),
        (AlphaMode::Opaque, LibimgAlphaMode::Opaque),
    ] {
        assert_eq!(LibimgAlphaMode::from(src), dst);
    }

    // Empty ICC/EXIF slices yield NULL (never a dangling pointer) and zero out_len.
    let mut spec = ImageSpec::new(1, 1, PixelFormat::RGBA8).expect("spec");
    spec.color = ColorInfo {
        primaries: Primaries::Rec2020,
        transfer: TransferFn::Pq,
        alpha: AlphaMode::Premultiplied,
        cicp: Some(Cicp {
            color_primaries: 9,
            transfer_characteristics: 16,
            matrix_coefficients: 0,
            full_range: true,
        }),
        icc_profile: Some(Arc::from([].as_slice())),
    };
    spec.exif = Some(Arc::from([].as_slice()));
    let handle = LibimgImage {
        inner: DecodedImage {
            spec,
            capabilities: DecodeCapabilities::default(),
            data: vec![1, 2, 3, 4],
            gain_map: None,
        },
    };
    let mut len = 99usize;
    let mut cs = LibimgColorSpace::default();
    let mut err: *mut c_char = ptr::null_mut();
    // SAFETY: `&handle`, `&mut len`, `&mut cs`, and `&mut err` are live stack-allocated values.
    unsafe {
        assert!(libimg_image_icc_profile(&handle, &mut len).is_null());
        assert_eq!(len, 0);
        len = 77;
        assert!(libimg_image_exif(&handle, &mut len).is_null());
        assert_eq!(len, 0);
        assert_eq!(
            libimg_image_color_space(&handle, &mut cs, &mut err),
            LibimgStatus::Ok
        );
    }
    assert!(err.is_null());
    assert_eq!(cs.primaries, LibimgPrimaries::Rec2020 as u32);
    assert_eq!(cs.transfer, LibimgTransferFn::Pq as u32);
    assert_eq!(cs.alpha, LibimgAlphaMode::Premultiplied as u32);
    assert_eq!(cs.has_cicp, 1);
    assert_eq!(
        (
            cs.cicp_primaries,
            cs.cicp_transfer,
            cs.cicp_matrix,
            cs.cicp_full_range
        ),
        (9, 16, 0, 1)
    );
    assert_eq!(cs.has_icc_profile, 0);
    assert_eq!(cs.reserved, [0, 0]);
}

#[test]
fn m9_sequence_layout_misaligned_and_boundary_guards() {
    assert_eq!(size_of::<LibimgSequenceInfo>(), 12);
    assert_eq!(align_of::<LibimgSequenceInfo>(), 4);
    assert_eq!(
        size_of::<LibimgFrame>(),
        size_of::<*const LibimgImage>() + 6 * size_of::<u32>()
    );
    assert_eq!(size_of::<LibimgImage>(), size_of::<DecodedImage>());
    assert_eq!(align_of::<LibimgImage>(), align_of::<DecodedImage>());

    let mut ctx: *mut LibimgContext = ptr::null_mut();
    let mut err: *mut c_char = ptr::null_mut();
    // SAFETY: `&mut ctx` and `&mut err` are valid writable stack pointers.
    let init_status = unsafe { libimg_context_default(&mut ctx, &mut err) };
    assert_eq!(init_status, LibimgStatus::Ok);
    assert!(err.is_null());

    let buf = [0u64; 32];
    let mut mut_buf = [0u64; 32];
    let bad_seq = misaligned_const::<LibimgSequence>(&buf);
    let bad_info = misaligned_const::<LibimgSequenceInfo>(&buf);
    let bad_frames = misaligned_const::<LibimgFrame>(&buf);
    let bad_img = misaligned_const::<LibimgImage>(&buf);
    let info = LibimgSequenceInfo {
        width: 4,
        height: 4,
        loop_count: LIBIMG_LOOP_INFINITE,
    };
    let good_img = LibimgImage {
        inner: sample_rgba_image(4, 4),
    };
    let mut short_inner = sample_rgba_image(4, 4);
    short_inner.data.pop();
    let short_img = LibimgImage { inner: short_inner };
    let good_frame = LibimgFrame {
        image: &good_img,
        delay_ms: 50,
        disposal: LibimgFrameDisposal::Previous as u32,
        blend: LibimgFrameBlend::Source as u32,
        x_offset: 0,
        y_offset: 0,
        reserved: 0,
    };
    let mut out_seq: *mut LibimgSequence = ptr::null_mut();
    let mut out_frame = LibimgFrame::default();
    let mut out_data: *mut u8 = ptr::null_mut();
    let mut out_len = 0usize;
    let dummy = [0u8; 4];

    // SAFETY: Misaligned pointers are never dereferenced by the FFI boundary;
    // all other pointers refer to live stack variables or the owned `ctx`.
    unsafe {
        assert_eq!(libimg_sequence_width(bad_seq), 0);
        assert_eq!(libimg_sequence_height(bad_seq), 0);
        assert_eq!(libimg_sequence_loop_count(bad_seq), 0);
        assert_eq!(libimg_sequence_len(bad_seq), 0);
        libimg_sequence_free(misaligned_mut::<LibimgSequence>(&mut mut_buf));

        assert_eq!(
            libimg_sequence_new(ctx, bad_info, &good_frame, 1, &mut out_seq, &mut err),
            LibimgStatus::InvalidArg
        );
        let _ = take_c_string(err);
        assert_eq!(
            libimg_sequence_new(ctx, &info, bad_frames, 1, &mut out_seq, &mut err),
            LibimgStatus::InvalidArg
        );
        let _ = take_c_string(err);
        assert_eq!(
            libimg_sequence_new(
                ctx,
                &info,
                &good_frame,
                1,
                misaligned_mut::<*mut LibimgSequence>(&mut mut_buf),
                &mut err
            ),
            LibimgStatus::InvalidArg
        );
        let _ = take_c_string(err);

        // Misaligned image pointer on frame 1 (mid-sequence).
        let mixed = [
            good_frame,
            LibimgFrame {
                image: bad_img,
                ..good_frame
            },
        ];
        assert_eq!(
            libimg_sequence_new(ctx, &info, mixed.as_ptr(), 2, &mut out_seq, &mut err),
            LibimgStatus::InvalidArg
        );
        assert!(out_seq.is_null());
        let _ = take_c_string(err);

        // Truncated pixel buffer on frame 1 (mid-sequence).
        let mixed_short = [
            good_frame,
            LibimgFrame {
                image: &short_img,
                ..good_frame
            },
        ];
        assert_eq!(
            libimg_sequence_new(ctx, &info, mixed_short.as_ptr(), 2, &mut out_seq, &mut err),
            LibimgStatus::MalformedContainer
        );
        assert!(out_seq.is_null());
        let _ = take_c_string(err);

        // frames_len > u32::MAX (on 64-bit) still bounded before slice creation.
        #[cfg(target_pointer_width = "64")]
        {
            assert_eq!(
                libimg_sequence_new(
                    ctx,
                    &info,
                    &good_frame,
                    (u32::MAX as usize) + 1,
                    &mut out_seq,
                    &mut err
                ),
                LibimgStatus::BudgetExceeded
            );
            let _ = take_c_string(err);
        }

        assert_eq!(
            libimg_decode_frames(
                ctx,
                dummy.as_ptr(),
                dummy.len(),
                misaligned_mut::<*mut LibimgSequence>(&mut mut_buf),
                &mut err
            ),
            LibimgStatus::InvalidArg
        );
        let _ = take_c_string(err);
        assert_eq!(
            libimg_sequence_frame(bad_seq, 0, &mut out_frame, &mut err),
            LibimgStatus::InvalidArg
        );
        let _ = take_c_string(err);
        assert_eq!(
            libimg_encode_frames(
                ctx,
                bad_seq,
                c"png".as_ptr(),
                &mut out_data,
                &mut out_len,
                &mut err
            ),
            LibimgStatus::InvalidArg
        );
        let _ = take_c_string(err);

        libimg_context_free(ctx);
    }
}
