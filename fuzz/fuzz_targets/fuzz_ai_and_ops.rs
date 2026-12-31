#![no_main]
#![forbid(unsafe_code)]

use std::sync::OnceLock;

use libfuzzer_sys::{Corpus, fuzz_target};
use libimg_ai::{
    ClipBpeTokenizer, ClipTokenizerConfig, MAX_SAFETENSORS_HEADER_BYTES, ModelManifest,
    SafeTensorsFile, TensorShape,
};
use libimg_core::ResourceBudget;
use libimg_fuzz::{MAX_AI_FUZZ_INPUT_BYTES, clamped_parser_budget, parser_fuzz_budget};

/// Small synthetic byte-level CLIP BPE tokenizers (with and without truncation / `unk_token`)
/// so `encode`, `encode_batch`, and `decode` are stressed on arbitrary UTF-8 and >64-byte tokens
/// even when the raw fuzz input is not a valid JSON vocabulary.
struct StaticTokenizers {
    budget: ResourceBudget,
    byte_trunc: ClipBpeTokenizer,
    byte_no_trunc: ClipBpeTokenizer,
    tiny_unk: ClipBpeTokenizer,
    tiny_strict: ClipBpeTokenizer,
}

const TINY_VOCAB_JSON: &str = r#"{"<|startoftext|>":0,"<|endoftext|>":1,"<|unk|>":2,"a":3,"b":4,"a</w>":5,"b</w>":6,"ab":7,"aa":8,"aa</w>":9,"ab</w>":10}"#;
const TINY_MERGES_TXT: &str = "#version: 0.2\na a\na b\na a</w>\na b</w>\n";

fn static_tokenizers() -> &'static StaticTokenizers {
    static TOKS: OnceLock<StaticTokenizers> = OnceLock::new();
    TOKS.get_or_init(|| {
        let budget = parser_fuzz_budget();
        let merges = [
            ("a", "a"),
            ("aa", "aa"),
            ("a", "b"),
            ("a", "a</w>"),
            ("a", "b</w>"),
        ];
        let byte_trunc = ClipBpeTokenizer::from_byte_level_merges(
            merges,
            ClipTokenizerConfig::default()
                .with_context_length(32)
                .with_truncate(true)
                .with_lowercase(true),
            &budget,
        )
        .expect("valid synthetic byte-level tokenizer");
        let byte_no_trunc = ClipBpeTokenizer::from_byte_level_merges(
            merges,
            ClipTokenizerConfig::default()
                .with_context_length(16)
                .with_truncate(false)
                .with_lowercase(false),
            &budget,
        )
        .expect("valid synthetic non-truncating tokenizer");
        let tiny_unk = ClipBpeTokenizer::from_json_vocab_and_merges_str(
            TINY_VOCAB_JSON,
            TINY_MERGES_TXT,
            ClipTokenizerConfig::default()
                .with_context_length(24)
                .with_truncate(true)
                .with_unk_token(Some("<|unk|>".to_owned())),
            &budget,
        )
        .expect("valid synthetic unk tokenizer");
        let tiny_strict = ClipBpeTokenizer::from_json_vocab_and_merges_str(
            TINY_VOCAB_JSON,
            TINY_MERGES_TXT,
            ClipTokenizerConfig::default()
                .with_context_length(24)
                .with_truncate(false)
                .with_unk_token(None),
            &budget,
        )
        .expect("valid synthetic strict tokenizer");
        StaticTokenizers {
            budget,
            byte_trunc,
            byte_no_trunc,
            tiny_unk,
            tiny_strict,
        }
    })
}

fn exercise_safetensors(bytes: &[u8], scale: f32, zero_point: i32, budget: &ResourceBudget) {
    let Ok(st) = SafeTensorsFile::from_bytes(bytes, budget) else {
        return;
    };
    assert!((bytes.len() as u64) <= budget.max_bytes_read);
    assert!(
        (st.header_len() as u64) <= MAX_SAFETENSORS_HEADER_BYTES.min(budget.max_metadata_bytes)
    );
    assert_eq!(8 + st.header_len() + st.data_len(), bytes.len());
    assert!(st.total_tensor_bytes() <= st.data_len() as u64);
    let tensor_count = st.len();
    assert_eq!(st.is_empty(), tensor_count == 0);
    let _ = st.metadata().len();
    let _ = st.sha256_hex();

    // Cap per-iteration tensor materializations so huge headers of tiny tensors stay fast.
    for view in st.iter().take(16) {
        let [start, end] = view.data_offsets();
        assert!(start <= end && end <= st.data_len());
        assert_eq!(view.raw_bytes().len(), end - start);
        assert!(st.info(view.name()).is_some());
        assert!(st.tensor(view.name()).is_ok());
        let _ = view.as_f32_slice();
        let _ = view.as_u8_slice();
        let _ = view.as_i8_slice();

        if let Ok(t) = view.to_f32_tensor(budget) {
            assert!(t.byte_len() <= budget.max_live_bytes);
            assert!(t.byte_len() <= budget.max_total_bytes);
            assert_eq!(t.shape(), view.shape());
            assert_eq!(t.as_slice().len(), view.shape().numel());
        }
        for (sc, zp) in [
            (scale, zero_point),
            (0.25_f32, 128_i32),
            (f32::MAX, i32::MIN),
            (f32::NAN, 0),
        ] {
            if let Ok(t) = view.to_f32_tensor_dequant(sc, zp, budget) {
                assert!(sc.is_finite(), "non-finite dequant scale must fail closed");
                assert!(t.byte_len() <= budget.max_live_bytes);
                assert!(t.byte_len() <= budget.max_total_bytes);
                assert_eq!(t.shape(), view.shape());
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
        assert!(!manifest.name.trim().is_empty());
        assert_eq!(manifest.weights_sha256.len(), 64);
        assert!(!manifest.inputs.is_empty());
        assert!(!manifest.outputs.is_empty());
        assert!(manifest.verify_digest_hex(&manifest.weights_sha256).is_ok());
        let in_shapes: Vec<TensorShape> = manifest.inputs.iter().map(|s| s.shape.clone()).collect();
        let out_shapes: Vec<TensorShape> =
            manifest.outputs.iter().map(|s| s.shape.clone()).collect();
        assert!(manifest.validate_io_shapes(&in_shapes, &out_shapes).is_ok());
        let _ = manifest.validate_io_shapes(&[], &[]);
        if manifest.verify_weights_budgeted(weights, budget).is_ok() {
            assert!((weights.len() as u64) <= budget.max_bytes_read);
        }
        if let Ok(st) = SafeTensorsFile::from_bytes_verified(weights, &manifest, budget) {
            assert_eq!(st.sha256_hex(), manifest.weights_sha256);
        }
    } else {
        assert!(manifest.verify_weights_budgeted(weights, budget).is_err());
        assert!(SafeTensorsFile::from_bytes_verified(weights, &manifest, budget).is_err());
    }
}

fn exercise_tokenizer_ops(
    tok: &ClipBpeTokenizer,
    text_a: &str,
    text_b: &str,
    raw_ids: &[u32],
    budget: &ResourceBudget,
) {
    if let Ok(batch) = tok.encode(text_a, budget) {
        assert!(batch.validate().is_ok());
        if let Some(ids) = batch.row_ids(0) {
            assert_eq!(ids.len(), tok.context_length());
            let _ = batch.row_mask(0);
            let _ = batch.eos_index(0);
            for skip in [false, true] {
                if let Ok(decoded) = tok.decode(ids, skip, budget) {
                    assert!((decoded.len() as u64) <= budget.max_live_bytes);
                }
            }
        }
        if let Ok(t) = batch.to_input_tensor(budget) {
            assert!(t.byte_len() <= budget.max_live_bytes);
        }
    }
    if let Ok(batch) = tok.encode_batch(&[text_a, text_b], budget) {
        assert!(batch.validate().is_ok());
    }
    let _ = tok.encode_batch(&[], budget);
    for skip in [false, true] {
        if let Ok(decoded) = tok.decode(raw_ids, skip, budget) {
            assert!((decoded.len() as u64) <= budget.max_live_bytes);
        }
    }
}

fn exercise_tokenizer_parse(
    vocab_json: &str,
    merges_txt: &str,
    text_a: &str,
    text_b: &str,
    flags: u8,
    raw_ids: &[u32],
    budget: &ResourceBudget,
) {
    let ctx_len = 2 + usize::from(flags >> 3) * 4; // 2..=126
    let unk = match (flags >> 1) & 0b11 {
        0 => None,
        1 => Some("<|unk|>".to_owned()),
        2 => Some("<|endoftext|>".to_owned()),
        _ => Some(String::new()),
    };
    let cfg = ClipTokenizerConfig::default()
        .with_context_length(ctx_len)
        .with_truncate((flags & 1) != 0)
        .with_lowercase((flags & 0x10) != 0)
        .with_unk_token(unk);
    if let Ok(tok) =
        ClipBpeTokenizer::from_json_vocab_and_merges_str(vocab_json, merges_txt, cfg, budget)
    {
        assert!(((vocab_json.len() + merges_txt.len()) as u64) <= budget.max_metadata_bytes);
        assert!(tok.vocab_size() >= 2);
        assert!(tok.id_to_token(tok.sot_token_id()).is_some());
        assert!(tok.id_to_token(tok.eot_token_id()).is_some());
        exercise_tokenizer_ops(&tok, text_a, text_b, raw_ids, budget);
    }
}

fuzz_target!(|data: &[u8]| -> Corpus {
    if data.len() > MAX_AI_FUZZ_INPUT_BYTES {
        return Corpus::Reject;
    }

    let ctx = static_tokenizers();
    let clamped = clamped_parser_budget(data);
    let scale = data
        .get(0..4)
        .and_then(|s| s.try_into().ok())
        .map_or(1.0_f32, f32::from_le_bytes);
    let zero_point = data
        .get(4..8)
        .and_then(|s| s.try_into().ok())
        .map_or(0_i32, i32::from_le_bytes);
    let flags = data.first().copied().unwrap_or(0);

    // 1. Direct SafeTensors parsing (and variant after `ST\0` selector prefix).
    exercise_safetensors(data, scale, zero_point, &ctx.budget);
    exercise_safetensors(data, scale, zero_point, &clamped);
    if let Some(rest) = data.strip_prefix(b"ST\0") {
        exercise_safetensors(rest, scale, zero_point, &ctx.budget);
        exercise_safetensors(rest, scale, zero_point, &clamped);
    }

    // 2. ModelManifest JSON deserialization + validation (+ optional NUL-separated weights).
    if let Some(rest) = data.strip_prefix(b"MF\0") {
        let (mj, weights) = match rest.iter().position(|&b| b == 0) {
            Some(pos) => (&rest[..pos], &rest[pos + 1..]),
            None => (rest, &[][..]),
        };
        exercise_manifest(mj, weights, &ctx.budget);
        exercise_manifest(mj, weights, &clamped);
    } else {
        exercise_manifest(data, &[], &ctx.budget);
    }

    // 3. CLIP BPE tokenizer JSON vocab + merges (`TK\0<flags><vocab>\0<merges>\0<t1>\0<t2>`)
    //    and raw NUL-split fallback.
    let raw_ids: Vec<u32> = data
        .as_chunks::<4>()
        .0
        .iter()
        .take(32)
        .copied()
        .map(u32::from_le_bytes)
        .collect();
    let (tok_flags, tok_payload) = if let Some(rest) = data.strip_prefix(b"TK\0") {
        match rest.split_first() {
            Some((&f, tail)) => (f, tail),
            None => (0, &[][..]),
        }
    } else {
        (flags, data)
    };
    let mut parts = tok_payload.splitn(4, |&b| b == 0);
    let vocab_b = parts.next().unwrap_or_default();
    let merges_b = parts.next().unwrap_or_default();
    let text_a_b = parts.next().unwrap_or_default();
    let text_b_b = parts.next().unwrap_or_default();
    if let (Ok(vocab), Ok(merges)) = (
        core::str::from_utf8(vocab_b),
        core::str::from_utf8(merges_b),
    ) {
        let ta = core::str::from_utf8(text_a_b).unwrap_or("");
        let tb = core::str::from_utf8(text_b_b).unwrap_or("");
        exercise_tokenizer_parse(vocab, merges, ta, tb, tok_flags, &raw_ids, &ctx.budget);
        exercise_tokenizer_parse(vocab, merges, ta, tb, tok_flags ^ 1, &raw_ids, &clamped);
    }

    // 4. Stress encode/encode_batch/decode on arbitrary UTF-8 (capped to 4 KiB per call).
    let text_slice = &tok_payload[..tok_payload.len().min(4096)];
    let lossy = String::from_utf8_lossy(text_slice);
    let mut mid = lossy.len() / 2;
    while !lossy.is_char_boundary(mid) {
        mid -= 1;
    }
    let (left, right) = lossy.split_at(mid);
    exercise_tokenizer_ops(&ctx.byte_trunc, &lossy, left, &raw_ids, &ctx.budget);
    exercise_tokenizer_ops(&ctx.byte_no_trunc, left, right, &raw_ids, &clamped);
    exercise_tokenizer_ops(&ctx.tiny_unk, &lossy, right, &raw_ids, &ctx.budget);
    exercise_tokenizer_ops(&ctx.tiny_strict, left, right, &raw_ids, &clamped);

    Corpus::Keep
});
