#![forbid(unsafe_code)]

//! Deterministic replay of `fuzz/corpus/fuzz_wasm_ffi_py` against
//! `libimg-wasm`'s pure-Rust JSON, budget, decode/encode, and frame APIs.

use std::fs;
use std::path::PathBuf;

use libimg_core::ResourceBudget;
use libimg_wasm::{
    WasmEngine, WasmImageFrame, WasmImageSequence, WasmResourceBudget, active_profile_name,
    enabled_codec_ids, supported_codecs_json,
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
        max_wall_ms: 1_000,
        max_frames: 4,
        max_ifd_entries: 32,
        max_scans: 4,
        max_decompressed_ratio: 16,
        max_chunk_bytes: 128 * 1024,
        max_recursion_depth: 8,
        max_bytes_read: 128 * 1024,
        max_range_requests: 256,
        max_metadata_bytes: 64 * 1024,
        max_tile_count: 16,
    }
}

#[test]
fn replay_fuzz_wasm_corpus_and_contracts() {
    let dir = corpus_dir();
    let mut entries: Vec<PathBuf> = fs::read_dir(&dir)
        .expect("read fuzz_wasm_ffi_py corpus")
        .map(|e| e.expect("entry").path())
        .filter(|p| p.is_file())
        .collect();
    entries.sort();
    assert!(entries.len() >= 15);

    assert!(!active_profile_name().is_empty());
    assert!(!enabled_codec_ids().is_empty());
    assert!(!supported_codecs_json().is_empty());

    let budget = boundary_budget();
    let wb = WasmResourceBudget::from_resource_budget(budget.clone()).unwrap();
    let engine = WasmEngine::with_budget(wb).unwrap();
    let rgba = [
        10u8, 20, 30, 255, 40, 50, 60, 200, 70, 80, 90, 128, 100, 110, 120, 0,
    ];

    let mut decoded_ok = 0usize;
    for path in &entries {
        let data = fs::read(path).unwrap();
        if let Ok(text) = std::str::from_utf8(&data) {
            match WasmResourceBudget::from_json_str(text) {
                Ok(parsed) => {
                    assert!(parsed.as_budget().validate().is_ok());
                    let s = parsed.to_json_string().unwrap();
                    assert!(WasmResourceBudget::from_json_str(&s).is_ok());
                }
                Err(e) => assert!(!e.to_json().is_empty()),
            }
            let (ops, rect) = match text.split_once('\0') {
                Some((a, b)) => (a, Some(b)),
                None => (text, None),
            };
            if let Ok(out) = engine.apply_op_chain_rgba8_raw(2, 2, &rgba, ops, rect) {
                assert_eq!(out.len(), rgba.len());
            }
            if text.len() <= 32 {
                let _ = engine.encode_from_rgba8_raw(2, 2, &rgba, text);
                let mut frame = WasmImageFrame::from_rgba8_raw(2, 2, &rgba, 50, &budget).unwrap();
                let _ = frame.set_disposal_raw(text);
                let _ = frame.set_blend_raw(text);
                let mut seq = WasmImageSequence::new_raw(2, 2, Some(1)).unwrap();
                seq.push_frame_raw(frame, &budget).unwrap();
                let _ = engine.encode_frames_raw(&seq, text);
            }
        }
        if let Ok(rep) = engine.probe_bytes_raw(&data) {
            assert!(rep.estimated_live_bytes() <= budget.max_live_bytes);
            assert!(!rep.to_json_string().unwrap().is_empty());
        }
        if let Ok(dec) = engine.decode_to_rgba8_raw(&data, None) {
            decoded_ok += 1;
            assert_eq!(
                dec.rgba_slice().len(),
                (dec.width() as usize) * (dec.height() as usize) * 4
            );
        }
        if let Ok(seq) = engine.decode_frames_raw(&data) {
            assert!(seq.len() <= budget.max_frames as usize);
        }
    }
    assert!(
        decoded_ok >= 4,
        "expected >= 4 valid image seeds, got {decoded_ok}"
    );

    assert!(
        WasmResourceBudget::from_json_str(
            &fs::read_to_string(dir.join("wasm_budget_valid.json")).unwrap()
        )
        .is_ok()
    );
    assert!(
        WasmResourceBudget::from_json_str(
            &fs::read_to_string(dir.join("wasm_budget_invalid.json")).unwrap()
        )
        .is_err()
    );
    assert!(
        engine
            .decode_to_rgba8_raw(&fs::read(dir.join("img_bomb.ppm")).unwrap(), None)
            .is_err()
    );
}
