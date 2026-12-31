#![deny(unsafe_op_in_unsafe_fn)]
#![forbid(clippy::undocumented_unsafe_blocks)]

//! Deterministic replay of `fuzz/corpus/fuzz_wasm_ffi_py` through both the safe
//! `libimg_ffi::boundary` validators and the real C-ABI `extern "C"` entrypoints.

use std::ffi::{CStr, c_char};
use std::fs;
use std::mem::{MaybeUninit, size_of};
use std::path::PathBuf;
use std::ptr;

use libimg::{LoopCount, ResourceBudget};
use libimg_ffi::boundary;
use libimg_ffi::{
    LIBIMG_FFI_ABI_VERSION, LIBIMG_LOOP_INFINITE, LibimgBorderMode, LibimgBudget, LibimgContext,
    LibimgFrame, LibimgFrameBlend, LibimgFrameDisposal, LibimgImage, LibimgOp, LibimgOpKind,
    LibimgPreflight, LibimgSequence, LibimgStatus, libimg_abi_version, libimg_budget_default,
    libimg_budget_strict, libimg_context_free, libimg_context_new, libimg_decode_bytes,
    libimg_decode_bytes_as, libimg_decode_frames, libimg_image_free, libimg_image_height,
    libimg_image_width, libimg_preflight, libimg_sequence_free, libimg_sequence_len,
    libimg_string_free, libimg_version_string,
};

fn corpus_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fuzz/corpus/fuzz_wasm_ffi_py")
}

fn boundary_budget() -> ResourceBudget {
    ResourceBudget {
        max_width: 64,
        max_height: 64,
        max_pixels: 4_096,
        max_live_bytes: 256 * 1024,
        max_total_bytes: 512 * 1024,
        max_frames: 4,
        max_bytes_read: 128 * 1024,
        max_metadata_bytes: 64 * 1024,
        ..ResourceBudget::strict()
    }
}

fn free_err(err: &mut *mut c_char) {
    if !err.is_null() {
        // SAFETY: `err` was returned by a `libimg_*` C-ABI entrypoint and is freed once.
        unsafe { libimg_string_free(*err) };
        *err = ptr::null_mut();
    }
}

#[test]
fn safe_boundary_validators_cover_null_align_overflow_and_utf8() {
    let budget = boundary_budget();
    assert_eq!(libimg_abi_version(), LIBIMG_FFI_ABI_VERSION);
    assert!(!libimg_version_string().is_null());
    assert!(
        ResourceBudget::from(libimg_budget_default())
            .validate()
            .is_ok()
    );
    assert!(
        ResourceBudget::from(libimg_budget_strict())
            .validate()
            .is_ok()
    );

    assert_eq!(
        boundary::validate_ptr(true, true, "p").unwrap_err().0,
        LibimgStatus::NullArg
    );
    assert_eq!(
        boundary::validate_ptr(false, false, "p").unwrap_err().0,
        LibimgStatus::InvalidArg
    );
    assert!(boundary::validate_ptr(false, true, "p").is_ok());

    assert_eq!(
        boundary::validate_input_span(true, 1, &budget, "d")
            .unwrap_err()
            .0,
        LibimgStatus::NullArg
    );
    assert_eq!(
        boundary::validate_input_span(false, 0, &budget, "d")
            .unwrap_err()
            .0,
        LibimgStatus::InvalidArg
    );
    assert_eq!(
        boundary::validate_input_span(false, isize::MAX as usize + 1, &budget, "d")
            .unwrap_err()
            .0,
        LibimgStatus::InvalidArg
    );
    assert_eq!(
        boundary::validate_input_span(false, 256 * 1024, &budget, "d")
            .unwrap_err()
            .0,
        LibimgStatus::BudgetExceeded
    );
    assert!(boundary::validate_input_span(false, 16, &budget, "d").is_ok());

    assert_eq!(
        boundary::validate_metadata_span(true, 1, &budget, "m")
            .unwrap_err()
            .0,
        LibimgStatus::NullArg
    );
    assert_eq!(
        boundary::validate_metadata_span(false, 0, &budget, "m")
            .unwrap_err()
            .0,
        LibimgStatus::InvalidArg
    );
    assert_eq!(
        boundary::validate_metadata_span(false, isize::MAX as usize + 1, &budget, "m")
            .unwrap_err()
            .0,
        LibimgStatus::InvalidArg
    );
    assert_eq!(
        boundary::validate_metadata_span(false, 96 * 1024, &budget, "m")
            .unwrap_err()
            .0,
        LibimgStatus::BudgetExceeded
    );
    assert!(boundary::validate_metadata_span(false, 32, &budget, "m").is_ok());

    let op_sz = size_of::<LibimgOp>();
    assert!(boundary::validate_optional_slice_span(true, false, 0, op_sz, "ops").is_ok());
    assert_eq!(
        boundary::validate_optional_slice_span(true, true, 1, op_sz, "ops")
            .unwrap_err()
            .0,
        LibimgStatus::NullArg
    );
    assert_eq!(
        boundary::validate_optional_slice_span(false, false, 1, op_sz, "ops")
            .unwrap_err()
            .0,
        LibimgStatus::InvalidArg
    );
    assert_eq!(
        boundary::validate_optional_slice_span(false, true, usize::MAX, op_sz, "ops")
            .unwrap_err()
            .0,
        LibimgStatus::InvalidArg
    );
    assert_eq!(
        boundary::validate_optional_slice_span(
            false,
            true,
            (isize::MAX as usize / op_sz) + 1,
            op_sz,
            "ops"
        )
        .unwrap_err()
        .0,
        LibimgStatus::InvalidArg
    );
    assert!(boundary::validate_optional_slice_span(false, true, 2, op_sz, "ops").is_ok());

    let fr_sz = size_of::<LibimgFrame>();
    assert_eq!(
        boundary::validate_frames_span(true, true, 1, &budget)
            .unwrap_err()
            .0,
        LibimgStatus::NullArg
    );
    assert_eq!(
        boundary::validate_frames_span(false, true, 0, &budget)
            .unwrap_err()
            .0,
        LibimgStatus::InvalidArg
    );
    assert_eq!(
        boundary::validate_frames_span(false, false, 1, &budget)
            .unwrap_err()
            .0,
        LibimgStatus::InvalidArg
    );
    assert_eq!(
        boundary::validate_frames_span(false, true, usize::MAX, &budget)
            .unwrap_err()
            .0,
        LibimgStatus::InvalidArg
    );
    assert_eq!(
        boundary::validate_frames_span(false, true, (isize::MAX as usize / fr_sz) + 1, &budget)
            .unwrap_err()
            .0,
        LibimgStatus::InvalidArg
    );
    #[cfg(target_pointer_width = "64")]
    assert_eq!(
        boundary::validate_frames_span(false, true, (u32::MAX as usize) + 1, &budget)
            .unwrap_err()
            .0,
        LibimgStatus::BudgetExceeded
    );
    assert_eq!(
        boundary::validate_frames_span(false, true, 5, &budget)
            .unwrap_err()
            .0,
        LibimgStatus::BudgetExceeded
    );
    assert!(boundary::validate_frames_span(false, true, 4, &budget).is_ok());

    assert_eq!(
        boundary::validate_utf8_cstr(None, "f").unwrap_err().0,
        LibimgStatus::NullArg
    );
    let bad_cstr = c"\xff\xfe";
    assert_eq!(
        boundary::validate_utf8_cstr(Some(bad_cstr), "f")
            .unwrap_err()
            .0,
        LibimgStatus::InvalidUtf8
    );
    assert_eq!(
        boundary::validate_utf8_cstr(Some(c"png"), "f").unwrap(),
        "png"
    );
    assert_eq!(
        boundary::sanitize_c_string("a\0b")
            .unwrap()
            .to_str()
            .unwrap(),
        "a\u{FFFD}b"
    );
    assert_eq!(
        boundary::sanitize_c_string("ok").unwrap().to_str().unwrap(),
        "ok"
    );

    assert_eq!(
        boundary::loop_count_from_u32(LIBIMG_LOOP_INFINITE),
        LoopCount::Infinite
    );
    assert_eq!(
        boundary::loop_count_to_u32(LoopCount::Infinite),
        LIBIMG_LOOP_INFINITE
    );
    assert_eq!(boundary::loop_count_from_u32(3), LoopCount::Finite(3));
    assert_eq!(boundary::loop_count_to_u32(LoopCount::Finite(3)), 3);

    for tag in 0..32u32 {
        let _ = (
            LibimgBorderMode::try_from(tag),
            LibimgOpKind::try_from(tag),
            LibimgFrameDisposal::try_from(tag),
            LibimgFrameBlend::try_from(tag),
        );
    }
}

#[test]
fn replay_fuzz_ffi_corpus_through_c_abi() {
    let mut entries: Vec<PathBuf> = fs::read_dir(corpus_dir())
        .expect("read fuzz_wasm_ffi_py corpus")
        .map(|e| e.expect("entry").path())
        .filter(|p| p.is_file())
        .collect();
    entries.sort();
    assert!(entries.len() >= 15);

    let budget = boundary_budget();
    let ffi_budget = LibimgBudget::from(budget.clone());
    let mut ctx: *mut LibimgContext = ptr::null_mut();
    let mut err: *mut c_char = ptr::null_mut();
    // SAFETY: All pointers reference valid, aligned, live stack locals.
    let st = unsafe { libimg_context_new(&ffi_budget, &mut ctx, &mut err) };
    free_err(&mut err);
    assert_eq!(st, LibimgStatus::Ok);
    assert!(!ctx.is_null());

    let mut decoded_ok = 0usize;
    for path in &entries {
        let data = fs::read(path).unwrap();
        let data_ptr = if data.is_empty() {
            ptr::null()
        } else {
            data.as_ptr()
        };

        let mut pf = MaybeUninit::<LibimgPreflight>::zeroed();
        // SAFETY: `ctx` is live, `data_ptr` is null when empty or valid for `data.len()`, outputs are aligned stack locals.
        let pst = unsafe { libimg_preflight(ctx, data_ptr, data.len(), pf.as_mut_ptr(), &mut err) };
        free_err(&mut err);
        if pst == LibimgStatus::Ok {
            // SAFETY: `libimg_preflight` initializes `pf` on `Ok`.
            let pf = unsafe { pf.assume_init() };
            assert!(pf.estimated_live_bytes <= budget.max_live_bytes);
        }

        let mut img: *mut LibimgImage = ptr::null_mut();
        // SAFETY: `ctx` is live, `data_ptr` is valid for `data.len()` (or null if empty), outputs are aligned stack locals.
        let dst = unsafe { libimg_decode_bytes(ctx, data_ptr, data.len(), &mut img, &mut err) };
        free_err(&mut err);
        if dst == LibimgStatus::Ok {
            decoded_ok += 1;
            // SAFETY: `img` is a live handle returned on `Ok`, freed immediately after inspection.
            unsafe {
                assert!(libimg_image_width(img) <= budget.max_width);
                assert!(libimg_image_height(img) <= budget.max_height);
                libimg_image_free(img);
            }
        } else {
            assert!(img.is_null());
        }

        if let Ok(cstr) = CStr::from_bytes_until_nul(&data) {
            let mut img2: *mut LibimgImage = ptr::null_mut();
            // SAFETY: `ctx` is live, `cstr` is NUL-terminated and live, `data_ptr` is valid for `data.len()`.
            let ast = unsafe {
                libimg_decode_bytes_as(
                    ctx,
                    data_ptr,
                    data.len(),
                    cstr.as_ptr(),
                    &mut img2,
                    &mut err,
                )
            };
            free_err(&mut err);
            if ast == LibimgStatus::Ok {
                // SAFETY: `img2` is a live handle returned on `Ok`.
                unsafe { libimg_image_free(img2) };
            }
        }

        let mut seq: *mut LibimgSequence = ptr::null_mut();
        // SAFETY: `ctx` is live, `data_ptr` is valid for `data.len()` (or null if empty), outputs are aligned stack locals.
        let fst = unsafe { libimg_decode_frames(ctx, data_ptr, data.len(), &mut seq, &mut err) };
        free_err(&mut err);
        if fst == LibimgStatus::Ok {
            // SAFETY: `seq` is a live handle returned on `Ok`, freed immediately after inspection.
            unsafe {
                assert!(libimg_sequence_len(seq) <= budget.max_frames as usize);
                libimg_sequence_free(seq);
            }
        } else {
            assert!(seq.is_null());
        }
    }
    assert!(
        decoded_ok >= 4,
        "expected >= 4 valid image seeds, got {decoded_ok}"
    );

    // SAFETY: `ctx` is live and freed once.
    unsafe { libimg_context_free(ctx) };
}
