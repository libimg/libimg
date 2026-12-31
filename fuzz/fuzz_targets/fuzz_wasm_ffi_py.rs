#![no_main]
#![forbid(unsafe_code)]

use std::ffi::CStr;
use std::mem::size_of;
use std::sync::OnceLock;

use libfuzzer_sys::{Corpus, fuzz_target};
use libimg::{ImgContext, LoopCount, ResourceBudget};
use libimg_ffi::boundary;
use libimg_ffi::{
    LIBIMG_FFI_ABI_VERSION, LIBIMG_LOOP_INFINITE, LibimgAlphaMode, LibimgBorderMode, LibimgBudget,
    LibimgColorSpace, LibimgContainerKind, LibimgFrame, LibimgFrameBlend, LibimgFrameDisposal,
    LibimgOp, LibimgOpKind, LibimgPreflight, LibimgPrimaries, LibimgSampleType, LibimgStatus,
    LibimgTransferFn, libimg_abi_version, libimg_budget_default, libimg_budget_strict,
    libimg_version_string,
};
use libimg_fuzz::{
    MAX_BOUNDARY_FUZZ_INPUT_BYTES, clamped_parser_budget, parser_fuzz_budget, truncate_utf8,
};
use libimg_wasm::{
    WasmEngine, WasmImageFrame, WasmImageSequence, WasmResourceBudget, active_profile_name,
    enabled_codec_ids, supported_codecs_json,
};
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyBytes, PyDict, PyMemoryView, PyModule, PySlice};

fn boundary_budget() -> ResourceBudget {
    ResourceBudget {
        max_width: 64,
        max_height: 64,
        max_pixels: 4_096,
        max_live_bytes: 256 * 1024,
        max_total_bytes: 512 * 1024,
        max_frames: 4,
        ..parser_fuzz_budget()
    }
}

fn exercise_wasm(data: &[u8], flags: u8, budget: &ResourceBudget) {
    let _ = (
        active_profile_name(),
        enabled_codec_ids().len(),
        supported_codecs_json().len(),
    );

    let wb = WasmResourceBudget::from_resource_budget(budget.clone()).expect("valid wasm budget");
    let engine = WasmEngine::with_budget(wb).expect("valid wasm engine");

    if let Ok(text) = std::str::from_utf8(data) {
        match WasmResourceBudget::from_json_str(text) {
            Ok(parsed) => {
                assert!(parsed.as_budget().validate().is_ok());
                let round = parsed.to_json_string().expect("serialize budget");
                let _ = WasmResourceBudget::from_json_str(&round);
            }
            Err(err) => {
                assert!(!err.to_json().is_empty());
            }
        }

        // Exercise op-chain JSON & optional rect JSON on a tiny 2x2 RGBA8 image.
        let rgba = [
            10u8, 20, 30, 255, 40, 50, 60, 200, 70, 80, 90, 128, 100, 110, 120, 0,
        ];
        let (ops_json, rect_json) = match text.split_once('\0') {
            Some((a, b)) => (a, Some(b)),
            None => (text, None),
        };
        if let Ok(out) = engine.apply_op_chain_rgba8_raw(2, 2, &rgba, ops_json, rect_json) {
            assert_eq!(out.len(), rgba.len());
        }

        let short = truncate_utf8(text, 32);
        let _ = engine.encode_from_rgba8_raw(2, 2, &rgba, short);
        if let Ok(mut frame) = WasmImageFrame::from_rgba8_raw(2, 2, &rgba, u32::from(flags), budget)
        {
            let _ = frame.set_disposal_raw(short);
            let _ = frame.set_blend_raw(short);
            frame.set_offset(u32::from(flags & 3), u32::from((flags >> 2) & 3));
            let loop_count = if flags & 16 != 0 {
                Some(u32::from(flags & 7))
            } else {
                None
            };
            if let Ok(mut seq) = WasmImageSequence::new_raw(2, 2, loop_count)
                && seq.push_frame_raw(frame, budget).is_ok()
            {
                assert!(seq.total_rgba_bytes() <= budget.max_live_bytes);
                let _ = engine.encode_frames_raw(&seq, short);
            }
        }
    }

    if let Ok(rep) = engine.probe_bytes_raw(data) {
        assert!(rep.estimated_live_bytes() <= budget.max_live_bytes);
        let _ = rep.to_json_string();
    }
    let hint = match flags & 7 {
        0 => None,
        1 => Some("png"),
        2 => Some("jpeg"),
        3 => Some("gif"),
        4 => Some("qoi"),
        5 => Some("pnm"),
        6 => Some("webp"),
        _ => Some("unknown-fmt"),
    };
    if let Ok(dec) = engine.decode_to_rgba8_raw(data, hint) {
        assert!(dec.width() <= budget.max_width && dec.height() <= budget.max_height);
        assert_eq!(
            dec.rgba_slice().len(),
            (dec.width() as usize) * (dec.height() as usize) * 4
        );
    }
    if let Ok(seq) = engine.decode_frames_raw(data) {
        assert!(seq.len() <= budget.max_frames as usize);
        assert!(seq.total_rgba_bytes() <= budget.max_total_bytes);
    }
    if flags & 32 != 0 {
        let _ = engine.develop_dng_to_rgba8_raw(data, None);
    }
    if flags & 64 != 0 {
        let _ = engine.develop_camera_raw_to_rgba8_raw(data, None);
    }
}

fn read_u32_le(data: &[u8], off: usize) -> u32 {
    let mut buf = [0u8; 4];
    for (i, slot) in buf.iter_mut().enumerate() {
        *slot = data.get(off + i).copied().unwrap_or(0);
    }
    u32::from_le_bytes(buf)
}

fn read_usize_le(data: &[u8], off: usize) -> usize {
    let mut buf = [0u8; 8];
    for (i, slot) in buf.iter_mut().enumerate() {
        *slot = data.get(off + i).copied().unwrap_or(0);
    }
    u64::from_le_bytes(buf) as usize
}

fn exercise_ffi(data: &[u8], flags: u8, budget: &ResourceBudget) {
    assert_eq!(libimg_abi_version(), LIBIMG_FFI_ABI_VERSION);
    assert!(!libimg_version_string().is_null());
    let _ = ResourceBudget::from(libimg_budget_default());
    let _ = ResourceBudget::from(libimg_budget_strict());

    let ffi_budget = LibimgBudget::from(budget.clone());
    assert_eq!(ResourceBudget::from(ffi_budget), *budget);

    let is_null = flags & 1 != 0;
    let is_aligned = flags & 2 != 0;
    let raw_len = read_usize_le(data, 0);
    let raw_tag = read_u32_le(data, 8);
    let small_tag = u32::from(flags & 31);

    let ptr_res = boundary::validate_ptr(is_null, is_aligned, "ptr");
    assert_eq!(ptr_res.is_ok(), !is_null && is_aligned);

    for len in [
        0usize,
        data.len(),
        raw_len,
        isize::MAX as usize + 1,
        usize::MAX,
    ] {
        if boundary::validate_input_span(is_null, len, budget, "data").is_ok() {
            assert!(!is_null && len > 0 && len <= isize::MAX as usize);
            assert!((len as u64) <= budget.max_bytes_read);
        }
        if boundary::validate_metadata_span(is_null, len, budget, "icc").is_ok() {
            assert!(!is_null && len > 0 && len <= isize::MAX as usize);
            assert!((len as u64) <= budget.max_metadata_bytes);
            assert!((len as u64) <= budget.max_live_bytes);
            assert!((len as u64) <= budget.max_bytes_read);
        }
        if boundary::validate_optional_slice_span(
            is_null,
            is_aligned,
            len,
            size_of::<LibimgOp>(),
            "ops",
        )
        .is_ok()
            && len > 0
        {
            assert!(!is_null && is_aligned);
            assert!(
                len.checked_mul(size_of::<LibimgOp>())
                    .is_some_and(|n| n <= isize::MAX as usize)
            );
        }
        if boundary::validate_frames_span(is_null, is_aligned, len, budget).is_ok() {
            assert!(!is_null && is_aligned && len > 0);
            assert!(len <= budget.max_frames as usize);
        }
    }

    let cstr_opt = if is_null {
        None
    } else {
        CStr::from_bytes_until_nul(data).ok()
    };
    let utf8_res = boundary::validate_utf8_cstr(cstr_opt, "format");
    if let Ok(text) = std::str::from_utf8(data) {
        let short = truncate_utf8(text, 256);
        let sanitized = boundary::sanitize_c_string(short).expect("interior NUL replaced");
        assert!(!sanitized.as_bytes().contains(&0));
    }

    for tag in [raw_tag, small_tag, LIBIMG_LOOP_INFINITE] {
        let _ = LibimgBorderMode::try_from(tag);
        let _ = LibimgOpKind::try_from(tag);
        let _ = LibimgFrameDisposal::try_from(tag);
        let _ = LibimgFrameBlend::try_from(tag);
        let lc = boundary::loop_count_from_u32(tag);
        assert_eq!(boundary::loop_count_to_u32(lc), tag);
        if tag == LIBIMG_LOOP_INFINITE {
            assert_eq!(lc, LoopCount::Infinite);
        }
    }
    let _ = format!("{:?}", LibimgOp::default());
    let _ = LibimgFrame::default();

    // Validate full FFI budget/preflight/color-space/status conversion path.
    if let Ok(ctx) = ImgContext::new(ResourceBudget::from(ffi_budget)) {
        match ctx.probe(data) {
            Ok(rep) => {
                let _ = LibimgContainerKind::from(rep.container);
                let ffi_rep = LibimgPreflight::from(rep);
                assert!(ffi_rep.estimated_live_bytes <= budget.max_live_bytes);
            }
            Err(err) => {
                assert_ne!(LibimgStatus::from(&err), LibimgStatus::Ok);
            }
        }
        if let Ok(fmt_str) = utf8_res
            && fmt_str.len() <= 16
        {
            match ctx.decode_bytes_as_id(data, fmt_str) {
                Ok(img) => {
                    let _ = LibimgSampleType::from(img.spec.format.sample_type);
                    let _ = LibimgPrimaries::from(img.spec.color.primaries);
                    let _ = LibimgTransferFn::from(img.spec.color.transfer);
                    let _ = LibimgAlphaMode::from(img.spec.color.alpha);
                    let _ = LibimgColorSpace::from(&img.spec.color);
                }
                Err(err) => {
                    assert_ne!(LibimgStatus::from(&err), LibimgStatus::Ok);
                }
            }
        }
    }
}

fn py_module(py: Python<'_>) -> Bound<'_, PyModule> {
    static MOD: OnceLock<Py<PyModule>> = OnceLock::new();
    MOD.get_or_init(|| {
        let m = PyModule::new(py, "libimg").expect("create libimg PyModule");
        libimg_py::libimg(&m).expect("register libimg PyO3 module");
        m.unbind()
    })
    .bind(py)
    .clone()
}

fn exercise_py(data: &[u8], flags: u8, budget: &ResourceBudget) {
    static INIT: OnceLock<()> = OnceLock::new();
    INIT.get_or_init(Python::initialize);

    Python::attach(|py| {
        let m = py_module(py);
        let rb_cls = m.getattr("ResourceBudget").expect("ResourceBudget");
        let kw = PyDict::new(py);
        let _ = kw.set_item("max_width", budget.max_width);
        let _ = kw.set_item("max_height", budget.max_height);
        let _ = kw.set_item("max_pixels", budget.max_pixels);
        let _ = kw.set_item("max_live_bytes", budget.max_live_bytes);
        let _ = kw.set_item("max_total_bytes", budget.max_total_bytes);
        let _ = kw.set_item("max_frames", budget.max_frames);
        let _ = kw.set_item("max_bytes_read", budget.max_bytes_read);
        let _ = kw.set_item("max_metadata_bytes", budget.max_metadata_bytes);
        let _ = kw.set_item("max_decompressed_ratio", budget.max_decompressed_ratio);
        let py_budget = rb_cls.call((), Some(&kw)).expect("valid py budget");

        // Exercise adversarial ResourceBudget kwargs (unknown keys, bool, negative, None).
        if let Ok(text) = std::str::from_utf8(data) {
            let key = truncate_utf8(text, 24);
            let bad_kw = PyDict::new(py);
            match flags & 3 {
                0 => {
                    let _ = bad_kw.set_item(key, true);
                }
                1 => {
                    let _ = bad_kw.set_item(key, -1i64);
                }
                2 => {
                    let _ = bad_kw.set_item(key, py.None());
                }
                _ => {
                    let _ = bad_kw.set_item(key, u64::from(flags));
                }
            }
            let _ = rb_cls.call((), Some(&bad_kw));
        }

        // Exercise bytes, bytearray, memoryview, and non-contiguous sliced memoryview inputs.
        let py_bytes = PyBytes::new(py, data);
        let input: Bound<'_, PyAny> = match flags & 3 {
            0 => py_bytes.clone().into_any(),
            1 => PyByteArray::new(py, data).into_any(),
            2 => PyMemoryView::from(&py_bytes)
                .map(Bound::into_any)
                .unwrap_or_else(|_| py_bytes.clone().into_any()),
            _ => {
                if let Ok(mv) = PyMemoryView::from(&py_bytes) {
                    let sl = PySlice::new(py, 0, data.len() as isize, 2);
                    mv.get_item(sl)
                        .unwrap_or_else(|_| py_bytes.clone().into_any())
                } else {
                    py_bytes.clone().into_any()
                }
            }
        };

        let _ = m.call_method1("probe", (&input, &py_budget));
        if let Ok(img) = m.call_method1("decode", (&input, &py_budget)) {
            // Exercise PEP 3118 buffer-protocol export and release via memoryview.
            if let Ok(mv) = PyMemoryView::from(&img) {
                let _ = mv.getattr("shape");
                let _ = mv.getattr("format");
                let _ = mv.call_method0("release");
            }
            if let Ok(pipe) = m.call_method1("Pipeline", (&img, &py_budget)) {
                let _ = pipe.call_method1("convert_icc", (&input,));
            }
            if let Ok(text) = std::str::from_utf8(data) {
                let short = truncate_utf8(text, 16);
                let _ = m.call_method1("encode", (&img, short));
            }
        }
        let fmt_str = std::str::from_utf8(&data[..data.len().min(16)]).unwrap_or("png");
        let _ = m.call_method1("decode_as", (&input, fmt_str, &py_budget));
        let _ = m.call_method1("decode_frames", (&input, &py_budget));
    });
}

fuzz_target!(|data: &[u8]| -> Corpus {
    if data.len() > MAX_BOUNDARY_FUZZ_INPUT_BYTES {
        return Corpus::Reject;
    }

    let standard = boundary_budget();
    let flags = data.first().copied().unwrap_or(0);

    exercise_wasm(data, flags, &standard);
    exercise_ffi(data, flags, &standard);
    exercise_py(data, flags, &standard);

    if data.len() >= 5 {
        let mode = data[0];
        let clamped = ResourceBudget {
            max_width: 32,
            max_height: 32,
            max_pixels: 1_024,
            ..clamped_parser_budget(&data[1..5])
        };
        let payload = &data[5..];
        match mode % 3 {
            0 => exercise_wasm(payload, mode, &clamped),
            1 => exercise_ffi(payload, mode, &clamped),
            _ => exercise_py(payload, mode, &clamped),
        }
    }

    Corpus::Keep
});
