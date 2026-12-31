#![forbid(unsafe_code)]

//! Deterministic replay of `fuzz/corpus/fuzz_ai_and_ops` plus boundary and
//! byte-mutation regression tests for `SafeTensorsFile`, `ModelManifest`, and
//! `ClipBpeTokenizer` (GitHub Issue #3).

use std::fs;
use std::path::PathBuf;

use libimg_ai::{
    ClipBpeTokenizer, ClipTokenizerConfig, MAX_SAFETENSORS_HEADER_BYTES, ModelManifest,
    SafeTensorsFile, TensorShape,
};
use libimg_core::{BudgetKind, ImgError, ResourceBudget};

fn corpus_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fuzz/corpus/fuzz_ai_and_ops")
}

fn parser_budget() -> ResourceBudget {
    ResourceBudget {
        max_width: 256,
        max_height: 256,
        max_pixels: 16_384,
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

fn tight_budget() -> ResourceBudget {
    ResourceBudget {
        max_live_bytes: 512,
        max_total_bytes: 1024,
        max_metadata_bytes: 512,
        max_bytes_read: 1024,
        ..parser_budget()
    }
}

fn make_safetensors(header: &str, data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + header.len() + data.len());
    out.extend_from_slice(&(header.len() as u64).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(data);
    out
}

fn deterministic_mutate(seed: &[u8], mut state: u64) -> Vec<u8> {
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut buf = seed.to_vec();
    if buf.is_empty() {
        return buf;
    }
    match next() % 4 {
        0 => {
            let idx = (next() as usize) % buf.len();
            buf[idx] ^= (next() as u8) | 1;
        }
        1 => {
            let len = (next() as usize) % buf.len();
            buf.truncate(len);
        }
        2 => {
            let idx = (next() as usize) % buf.len();
            buf.insert(idx, next() as u8);
        }
        _ => {
            let idx = (next() as usize) % buf.len();
            buf.remove(idx);
        }
    }
    buf
}

fn exercise_safetensors(bytes: &[u8], budget: &ResourceBudget) {
    let Ok(st) = SafeTensorsFile::from_bytes(bytes, budget) else {
        return;
    };
    assert!((bytes.len() as u64) <= budget.max_bytes_read);
    assert!(
        (st.header_len() as u64) <= MAX_SAFETENSORS_HEADER_BYTES.min(budget.max_metadata_bytes)
    );
    assert_eq!(8 + st.header_len() + st.data_len(), bytes.len());
    assert!(st.total_tensor_bytes() <= st.data_len() as u64);
    for view in st.iter().take(16) {
        let [start, end] = view.data_offsets();
        assert!(start <= end && end <= st.data_len());
        assert_eq!(view.raw_bytes().len(), end - start);
        let _ = (view.as_f32_slice(), view.as_u8_slice(), view.as_i8_slice());
        if let Ok(t) = view.to_f32_tensor(budget) {
            assert!(t.byte_len() <= budget.max_live_bytes);
            assert!(t.byte_len() <= budget.max_total_bytes);
            assert_eq!(t.shape(), view.shape());
        }
        for (sc, zp) in [(0.25_f32, 128_i32), (f32::MAX, i32::MIN), (f32::NAN, 0)] {
            if let Ok(t) = view.to_f32_tensor_dequant(sc, zp, budget) {
                assert!(sc.is_finite());
                assert!(t.byte_len() <= budget.max_live_bytes);
                assert!(t.as_slice().iter().all(|v| !v.is_nan()));
            }
        }
    }
}

fn exercise_manifest(json_bytes: &[u8], weights: &[u8], budget: &ResourceBudget) {
    if (json_bytes.len() as u64) > budget.max_metadata_bytes {
        return;
    }
    let Ok(manifest) = serde_json::from_slice::<ModelManifest>(json_bytes) else {
        return;
    };
    if manifest.validate().is_ok() {
        let ins: Vec<TensorShape> = manifest.inputs.iter().map(|s| s.shape.clone()).collect();
        let outs: Vec<TensorShape> = manifest.outputs.iter().map(|s| s.shape.clone()).collect();
        assert!(manifest.validate_io_shapes(&ins, &outs).is_ok());
        if let Ok(st) = SafeTensorsFile::from_bytes_verified(weights, &manifest, budget) {
            assert_eq!(st.sha256_hex(), manifest.weights_sha256);
        }
    } else {
        assert!(manifest.verify_weights_budgeted(weights, budget).is_err());
        assert!(SafeTensorsFile::from_bytes_verified(weights, &manifest, budget).is_err());
    }
}

fn exercise_seed(data: &[u8], byte_tok: &ClipBpeTokenizer, budget: &ResourceBudget) {
    exercise_safetensors(data, budget);
    if let Some(rest) = data.strip_prefix(b"ST\0") {
        exercise_safetensors(rest, budget);
    }
    if let Some(rest) = data.strip_prefix(b"MF\0") {
        let (mj, weights) = match rest.iter().position(|&b| b == 0) {
            Some(pos) => (&rest[..pos], &rest[pos + 1..]),
            None => (rest, &[][..]),
        };
        exercise_manifest(mj, weights, budget);
    } else {
        exercise_manifest(data, &[], budget);
    }
    let (flags, payload) = if let Some(rest) = data.strip_prefix(b"TK\0") {
        rest.split_first().map_or((0, &[][..]), |(&f, t)| (f, t))
    } else {
        (data.first().copied().unwrap_or(0), data)
    };
    let mut parts = payload.splitn(4, |&b| b == 0);
    if let (Ok(vocab), Ok(merges)) = (
        core::str::from_utf8(parts.next().unwrap_or_default()),
        core::str::from_utf8(parts.next().unwrap_or_default()),
    ) {
        let ta = core::str::from_utf8(parts.next().unwrap_or_default()).unwrap_or("");
        let tb = core::str::from_utf8(parts.next().unwrap_or_default()).unwrap_or("");
        let unk = if (flags & 0b10) != 0 {
            Some("<|unk|>".to_owned())
        } else {
            None
        };
        let cfg = ClipTokenizerConfig::default()
            .with_context_length(2 + usize::from(flags >> 3) * 4)
            .with_truncate((flags & 1) != 0)
            .with_lowercase((flags & 0x10) != 0)
            .with_unk_token(unk);
        if let Ok(tok) =
            ClipBpeTokenizer::from_json_vocab_and_merges_str(vocab, merges, cfg, budget)
        {
            assert!(((vocab.len() + merges.len()) as u64) <= budget.max_metadata_bytes);
            if let Ok(batch) = tok.encode_batch(&[ta, tb], budget) {
                assert!(batch.validate().is_ok());
                if let Some(ids) = batch.row_ids(0) {
                    for skip in [false, true] {
                        if let Ok(s) = tok.decode(ids, skip, budget) {
                            assert!((s.len() as u64) <= budget.max_live_bytes);
                        }
                    }
                }
            }
        }
    }
    let lossy = String::from_utf8_lossy(&payload[..payload.len().min(1024)]);
    if let Ok(batch) = byte_tok.encode(&lossy, budget) {
        assert!(batch.validate().is_ok());
        if let Some(ids) = batch.row_ids(0)
            && let Ok(s) = byte_tok.decode(ids, true, budget)
        {
            assert!((s.len() as u64) <= budget.max_live_bytes);
        }
    }
}

#[test]
fn replay_fuzz_ai_and_ops_corpus_and_mutations() {
    let dir = corpus_dir();
    let mut entries: Vec<PathBuf> = fs::read_dir(&dir)
        .expect("read fuzz_ai_and_ops corpus")
        .map(|e| e.expect("dir entry").path())
        .filter(|p| p.is_file())
        .collect();
    entries.sort();
    assert!(
        entries.len() >= 15,
        "expected >= 15 synthetic AI fuzz seeds, found {}",
        entries.len()
    );

    let budget = parser_budget();
    let tight = tight_budget();
    let byte_tok = ClipBpeTokenizer::from_byte_level_merges(
        [("a", "a"), ("aa", "aa"), ("a", "b")],
        ClipTokenizerConfig::default().with_context_length(32),
        &budget,
    )
    .expect("byte-level tokenizer");

    for (idx, path) in entries.iter().enumerate() {
        let data = fs::read(path).expect("read seed");
        exercise_seed(&data, &byte_tok, &budget);
        exercise_seed(&data, &byte_tok, &tight);
        for round in 0..16u64 {
            let mutated = deterministic_mutate(
                &data,
                0x9E37_79B9_7F4A_7C15 ^ ((idx as u64) << 16) ^ (round + 1),
            );
            exercise_seed(&mutated, &byte_tok, &budget);
            exercise_seed(&mutated, &byte_tok, &tight);
        }
    }
}

#[test]
fn safetensors_valid_and_bomb_seeds_match_contract() {
    let dir = corpus_dir();
    let budget = parser_budget();

    let valid = fs::read(dir.join("st_valid_all_dtypes.bin")).unwrap();
    let st = SafeTensorsFile::from_bytes(&valid, &budget).expect("valid all-dtype seed");
    assert_eq!(st.len(), 5);
    assert_eq!(
        st.tensor("w_f32")
            .unwrap()
            .to_f32_tensor(&budget)
            .unwrap()
            .as_slice(),
        &[1.5, -0.25]
    );
    assert_eq!(
        st.tensor("w_u8")
            .unwrap()
            .to_f32_tensor_dequant(0.5, 128, &budget)
            .unwrap()
            .as_slice(),
        &[-64.0, -32.0, 0.0, 63.5]
    );
    assert!(
        st.tensor("w_u8")
            .unwrap()
            .to_f32_tensor_dequant(f32::INFINITY, 0, &budget)
            .is_err()
    );
    assert!(
        st.tensor("w_f32")
            .unwrap()
            .to_f32_tensor_dequant(1.0, 0, &budget)
            .is_err()
    );

    // Header bombs, duplicate keys, overlapping spans, and misaligned offsets fail closed.
    for bad in [
        "st_empty_header_zero.bin",
        "st_header_u64_max.bin",
        "st_header_over_meta.bin",
        "st_truncated_prefix.bin",
        "st_dup_keys.bin",
        "st_overlap_spans.bin",
        "st_misaligned_f32.bin",
    ] {
        let raw = fs::read(dir.join(bad)).unwrap();
        assert!(
            SafeTensorsFile::from_bytes(&raw, &budget).is_err(),
            "expected {bad} to fail closed"
        );
    }

    // Header length strictly exceeding max_metadata_bytes is rejected as BudgetExceeded.
    let mut exact_meta = budget.clone();
    exact_meta.max_metadata_bytes = (st.header_len() - 1) as u64;
    let err = SafeTensorsFile::from_bytes(&valid, &exact_meta).unwrap_err();
    assert!(matches!(
        err,
        ImgError::BudgetExceeded {
            kind: BudgetKind::MetadataBytes,
            ..
        }
    ));

    // U8/I8/F16/BF16 -> F32 widening expansion bombs fail closed under tight max_live_bytes.
    let expand_budget = ResourceBudget {
        max_live_bytes: 512,
        max_total_bytes: 512,
        ..budget.clone()
    };
    for (dtype, elem_bytes) in [("U8", 1usize), ("I8", 1), ("F16", 2), ("BF16", 2)] {
        let n = 200usize; // raw <= 400 B <= 512 B, widened F32 = 800 B > 512 B
        let raw_len = n * elem_bytes;
        let hdr =
            format!(r#"{{"t":{{"dtype":"{dtype}","shape":[{n}],"data_offsets":[0,{raw_len}]}}}}"#);
        let blob = make_safetensors(&hdr, &vec![0u8; raw_len]);
        let parsed = SafeTensorsFile::from_bytes(&blob, &expand_budget).expect("raw fits budget");
        let view = parsed.tensor("t").unwrap();
        assert!(
            matches!(
                view.to_f32_tensor(&expand_budget),
                Err(ImgError::BudgetExceeded { .. })
            ),
            "{dtype} -> F32 widening must reject past max_live_bytes"
        );
        if matches!(dtype, "U8" | "I8") {
            assert!(matches!(
                view.to_f32_tensor_dequant(1.0, 0, &expand_budget),
                Err(ImgError::BudgetExceeded { .. })
            ));
        }
    }

    // Verified ModelManifest seed round-trips; invalid seeds reject.
    let mf_seed = fs::read(dir.join("mf_valid_verified.bin")).unwrap();
    let rest = mf_seed.strip_prefix(b"MF\0").unwrap();
    let sep = rest.iter().position(|&b| b == 0).unwrap();
    let mf: ModelManifest = serde_json::from_slice(&rest[..sep]).unwrap();
    mf.validate().expect("valid manifest");
    let verified = SafeTensorsFile::from_bytes_verified(&rest[sep + 1..], &mf, &budget).unwrap();
    assert_eq!(verified.len(), 5);
    for bad in ["mf_invalid_dup_port.json", "mf_invalid_sha.json"] {
        let raw = fs::read(dir.join(bad)).unwrap();
        let mf: ModelManifest = serde_json::from_slice(&raw).unwrap();
        assert!(mf.validate().is_err(), "expected {bad} to fail validate()");
    }
}

#[test]
fn tokenizer_heap_threshold_unicode_and_special_token_edges() {
    let budget = parser_budget();
    let vocab = r#"{"<|startoftext|>":0,"<|endoftext|>":1,"<|unk|>":2,"a":3,"b":4,"a</w>":5,"b</w>":6,"aa":7,"ab":8,"aa</w>":9,"ab</w>":10}"#;
    let merges = "#version: 0.2\na a\na b\na a</w>\na b</w>\n";
    let long_word = "ab".repeat(64); // 128 bytes > 64-byte BPE_HEAP_THRESHOLD

    let tok_trunc = ClipBpeTokenizer::from_json_vocab_and_merges_str(
        vocab,
        merges,
        ClipTokenizerConfig::default()
            .with_context_length(16)
            .with_truncate(true)
            .with_unk_token(Some("<|unk|>".to_owned())),
        &budget,
    )
    .unwrap();
    let batch = tok_trunc.encode(&long_word, &budget).unwrap();
    let ids = batch.row_ids(0).unwrap();
    assert_eq!(ids.len(), 16);
    assert_eq!(ids[0], tok_trunc.sot_token_id());
    assert_eq!(ids[15], tok_trunc.eot_token_id());

    // Unknown multi-byte UTF-8 maps to <|unk|> when configured and fails closed when None.
    let unk_batch = tok_trunc.encode("İSTANBUL 🎨", &budget).unwrap();
    assert!(unk_batch.row_ids(0).unwrap().contains(&2));

    let tok_strict = ClipBpeTokenizer::from_json_vocab_and_merges_str(
        vocab,
        merges,
        ClipTokenizerConfig::default()
            .with_context_length(16)
            .with_truncate(false)
            .with_unk_token(None),
        &budget,
    )
    .unwrap();
    assert!(tok_strict.encode(&long_word, &budget).is_err());
    assert!(tok_strict.encode("İSTANBUL 🎨", &budget).is_err());
    assert!(tok_strict.decode(&[999_999], false, &budget).is_err());

    // Missing/duplicate special tokens fail closed.
    for bad_vocab in [
        r#"{"a":0,"a</w>":1}"#,
        r#"{"<|startoftext|>":0,"<|endoftext|>":0,"a":1}"#,
        r#"{"<|startoftext|>":0,"<|startoftext|>":2,"<|endoftext|>":1}"#,
    ] {
        assert!(
            ClipBpeTokenizer::from_json_vocab_and_merges_str(
                bad_vocab,
                "",
                ClipTokenizerConfig::default(),
                &budget,
            )
            .is_err(),
            "expected bad vocab {bad_vocab} to fail closed"
        );
    }
}
