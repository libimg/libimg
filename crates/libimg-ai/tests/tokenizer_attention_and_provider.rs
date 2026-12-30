#![forbid(unsafe_code)]

//! Comprehensive tests for M27 Wave 3/4: `ClipBpeTokenizer`,
//! `EmbeddingLookup`, `ScaledDotProductAttention`, `TextEmbedder` /
//! `GraphTextEmbedder` CLIP e2e retrieval, tightened `ModelManifest` P3-3
//! shape + SHA-256 validation, and `BackendSelector` / `ExecutionProvider`.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use libimg_ai::{
    AiTensor, BackendSelector, CLIP_END_OF_WORD, CLIP_EOT_TOKEN, CLIP_SOT_TOKEN, ClipBpeTokenizer,
    ClipTokenizerConfig, ColorEncoding, Conv2dParams, CpuVisionBackend,
    DEFAULT_CLIP_CONTEXT_LENGTH, ExecutionProvider, ExternalBackendRegistry, FaceDetectorConfig,
    FaceHeadLayout, GraphFaceDetector, GraphFaceEmbedder, GraphImageEmbedder, GraphRunStats,
    GraphSegmenter, GraphTextEmbedder, ImagePreprocess, MAX_EXACT_F32_INDEX,
    MAX_EXTERNAL_PROVIDERS, MAX_TOKEN_BYTES, ModelManifest, NmsConfig, PowerPreference,
    ProviderDescriptor, ProviderKind, ProviderPolicy, ProviderRejection, SafeTensorEntry,
    SafeTensorsFile, SegmenterConfig, TensorDType, TensorOp, TensorShape, TensorSpec, TextEmbedder,
    TextEmbedderConfig, TextPooling, TokenizedBatch, VisionGraph, VisionModelBackend, WeightStore,
    clip_bytes_to_unicode, clip_unicode_to_byte, cosine_top_k, l2_norm_f32, l2_normalize,
    serialize_safetensors, sha256_hex, simd_compiled, wgpu_compiled,
};
use libimg_core::{BudgetKind, ImgError, ImgResult, ResourceBudget};
use libimg_hal::{
    CpuCapabilities, GpuCapabilities, MemoryArchitecture, SimdLevel, TargetCapabilities,
};

fn next_f32(state: &mut u64, scale: f32) -> f32 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    ((((x >> 40) as f32) / ((1u32 << 24) as f32)) * 2.0 - 1.0) * scale
}

fn tensor(dims: &[usize], data: Vec<f32>) -> AiTensor {
    AiTensor::from_vec(TensorShape::new(dims.to_vec()).unwrap(), data).unwrap()
}

fn rand_tensor(dims: &[usize], rng: &mut u64, scale: f32) -> AiTensor {
    let shape = TensorShape::new(dims.to_vec()).unwrap();
    let data = (0..shape.numel()).map(|_| next_f32(rng, scale)).collect();
    AiTensor::from_vec(shape, data).unwrap()
}

fn serialize_store(ws: &WeightStore, budget: &ResourceBudget) -> Vec<u8> {
    let owned: Vec<(&str, &TensorShape, Vec<u8>)> = ws
        .iter()
        .map(|(name, t)| {
            let mut bytes = Vec::with_capacity(t.numel() * 4);
            for &v in t.as_slice() {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            (name, t.shape(), bytes)
        })
        .collect();
    let entries: Vec<SafeTensorEntry<'_>> = owned
        .iter()
        .map(|(name, shape, bytes)| SafeTensorEntry {
            name,
            dtype: TensorDType::F32,
            shape,
            bytes,
        })
        .collect();
    serialize_safetensors(&entries, None, budget).unwrap()
}

#[test]
fn clip_byte_to_unicode_is_exact_bijection() {
    let table = clip_bytes_to_unicode();
    let mut seen = BTreeSet::new();
    let mut direct_count = 0usize;
    let mut extra_count = 0usize;
    for b in 0u8..=255 {
        let ch = table[b as usize];
        assert!(seen.insert(ch), "duplicate char for byte {b}");
        assert_eq!(clip_unicode_to_byte(ch), Some(b));
        if (0x21..=0x7e).contains(&b) || (0xa1..=0xac).contains(&b) || b >= 0xae {
            assert_eq!(ch as u32, u32::from(b));
            direct_count += 1;
        } else {
            assert_eq!(ch as u32, 256 + extra_count as u32);
            extra_count += 1;
        }
    }
    assert_eq!(direct_count, 188);
    assert_eq!(extra_count, 68);
    assert_eq!(table[b' ' as usize], '\u{0120}'); // 'Ġ'
    assert_eq!(clip_unicode_to_byte(' '), None);
    assert_eq!(clip_unicode_to_byte('\u{0144}'), None);
    assert_eq!(clip_unicode_to_byte('📷'), None);

    let budget = ResourceBudget::strict();
    let tok = ClipBpeTokenizer::from_byte_level_merges(
        std::iter::empty::<(&str, &str)>(),
        ClipTokenizerConfig::default(),
        &budget,
    )
    .unwrap();
    assert_eq!(tok.vocab_size(), 514);
    assert_eq!(tok.token_to_id("!"), Some(0));
    assert_eq!(tok.token_to_id("\u{0100}"), Some(188));
    assert_eq!(tok.token_to_id("!</w>"), Some(256));
    assert_eq!(tok.sot_token_id(), 512);
    assert_eq!(tok.eot_token_id(), 513);
    assert_eq!(tok.context_length(), DEFAULT_CLIP_CONTEXT_LENGTH);
}

#[test]
fn clip_bpe_pretokenization_merges_and_edge_cases() {
    let budget = ResourceBudget::strict();
    let merges = [
        ("p", "h"),
        ("ph", "o"),
        ("pho", "t"),
        ("phot", "o</w>"),
        ("'", "s</w>"),
        ("'", "t</w>"),
        ("#", "#</w>"),
    ];
    let base =
        ClipBpeTokenizer::from_byte_level_merges(merges, ClipTokenizerConfig::default(), &budget)
            .unwrap();

    // Roundtrip via JSON vocab + merges.txt (with #version: header and `# #</w>` rule).
    let mut vocab_map = BTreeMap::new();
    for id in 0..base.vocab_size() as u32 {
        vocab_map.insert(base.id_to_token(id).unwrap().to_string(), id);
    }
    let vocab_json = serde_json::to_string(&vocab_map).unwrap();
    let merges_txt =
        "#version: 0.2\r\n\r\np h\nph o\npho t\nphot o</w>\n' s</w>\n' t</w>\n# #</w>\n";
    let tok = ClipBpeTokenizer::from_json_vocab_and_merges_str(
        &vocab_json,
        merges_txt,
        ClipTokenizerConfig::default(),
        &budget,
    )
    .unwrap();
    assert_eq!(tok.merge_count(), 7);

    // Empty string & pure whitespace (ASCII + Unicode NBSP).
    for empty in ["", "   ", "\t\n\r\u{00A0}  "] {
        let b = tok.encode(empty, &budget).unwrap();
        assert_eq!(b.batch_size, 1);
        assert_eq!(b.context_length, 77);
        assert_eq!(b.token_lengths, [2]);
        assert_eq!(b.eos_index(0), Some(1));
        assert_eq!(b.row_ids(0).unwrap()[0], tok.sot_token_id());
        assert_eq!(b.row_ids(0).unwrap()[1], tok.eot_token_id());
        assert!(b.row_ids(0).unwrap()[2..].iter().all(|&id| id == 0));
        assert_eq!(&b.row_mask(0).unwrap()[..2], &[1, 1]);
        assert!(b.row_mask(0).unwrap()[2..].iter().all(|&m| m == 0));
    }

    // Empty batch.
    let eb = tok.encode_batch(&[], &budget).unwrap();
    assert_eq!(eb.batch_size, 0);
    assert!(eb.input_ids.is_empty());
    eb.validate().unwrap();
    assert_eq!(eb.to_input_tensor(&budget).unwrap().dims(), &[0, 77]);

    // Contractions, single-digit splitting, merged word, `# #</w>`, and unmerged word.
    let b = tok.encode("  It's  PHOTO 2026 ##!  ", &budget).unwrap();
    let active: Vec<&str> = b.row_ids(0).unwrap()[..b.token_lengths[0]]
        .iter()
        .map(|&id| tok.id_to_token(id).unwrap())
        .collect();
    assert_eq!(
        active,
        vec![
            CLIP_SOT_TOKEN,
            "i",
            "t</w>",
            "'s</w>",
            "photo</w>",
            "2</w>",
            "0</w>",
            "2</w>",
            "6</w>",
            "#",
            "#",
            "!</w>",
            CLIP_EOT_TOKEN,
        ]
    );
    let hash_only = tok.encode("##", &budget).unwrap();
    assert_eq!(tok.id_to_token(hash_only.input_ids[1]).unwrap(), "##</w>");

    // Multi-byte UTF-8 and emoji roundtrip (unmerged byte symbols).
    let utf8_b = tok.encode("Café 京都 📷✨", &budget).unwrap();
    let active_ids = &utf8_b.row_ids(0).unwrap()[..utf8_b.token_lengths[0]];
    assert_eq!(
        tok.decode(active_ids, true, &budget).unwrap(),
        "café 京都 📷✨"
    );

    // Literal special tokens preserved verbatim.
    let sp = tok
        .encode("a <|startoftext|> <|endoftext|> b", &budget)
        .unwrap();
    assert_eq!(
        &sp.input_ids[..sp.token_lengths[0]],
        &[
            tok.sot_token_id(),
            tok.token_to_id("a</w>").unwrap(),
            tok.sot_token_id(),
            tok.eot_token_id(),
            tok.token_to_id("b</w>").unwrap(),
            tok.eot_token_id(),
        ]
    );
    assert_eq!(sp.eos_index(0), Some(5));

    // > 77 tokens truncates cleanly while preserving trailing <|endoftext|>.
    let long_text = "x ".repeat(120);
    let lb = tok.encode(&long_text, &budget).unwrap();
    assert_eq!(lb.token_lengths, [77]);
    assert_eq!(lb.input_ids[0], tok.sot_token_id());
    assert_eq!(lb.input_ids[76], tok.eot_token_id());
    assert!(
        lb.input_ids[1..76]
            .iter()
            .all(|&id| id == tok.token_to_id("x</w>").unwrap())
    );
    assert!(lb.attention_mask.iter().all(|&m| m == 1));

    // truncate = false fails closed on overflow; custom pad_token_id & ctx = 2.
    let strict_tok = ClipBpeTokenizer::from_json_vocab_and_merges_str(
        &vocab_json,
        merges_txt,
        ClipTokenizerConfig::default()
            .with_context_length(4)
            .with_pad_token_id(99)
            .with_truncate(false),
        &budget,
    )
    .unwrap();
    assert!(strict_tok.encode("a b c", &budget).is_err());
    let ok_short = strict_tok.encode("a", &budget).unwrap();
    assert_eq!(ok_short.input_ids[3], 99);
    assert_eq!(ok_short.attention_mask, [1, 1, 1, 0]);

    let ctx2 = ClipBpeTokenizer::from_json_vocab_and_merges_str(
        &vocab_json,
        merges_txt,
        ClipTokenizerConfig::default().with_context_length(2),
        &budget,
    )
    .unwrap();
    let c2 = ctx2.encode("hello world", &budget).unwrap();
    assert_eq!(c2.input_ids, [ctx2.sot_token_id(), ctx2.eot_token_id()]);

    // Partial vocab: unknown symbol fails closed without unk_token, maps with unk_token.
    let partial_vocab = [
        (CLIP_SOT_TOKEN, 0u32),
        (CLIP_EOT_TOKEN, 1),
        ("a</w>", 2),
        ("<|unk|>", 3),
    ];
    let no_unk = ClipBpeTokenizer::from_vocab_and_merges(
        partial_vocab,
        std::iter::empty::<(&str, &str)>(),
        ClipTokenizerConfig::default().with_context_length(6),
        &budget,
    )
    .unwrap();
    assert!(no_unk.encode("z", &budget).is_err());

    let with_unk = ClipBpeTokenizer::from_vocab_and_merges(
        partial_vocab,
        std::iter::empty::<(&str, &str)>(),
        ClipTokenizerConfig::default()
            .with_context_length(6)
            .with_unk_token(Some(String::from("<|unk|>"))),
        &budget,
    )
    .unwrap();
    let ub = with_unk.encode("a z", &budget).unwrap();
    assert_eq!(ub.input_ids, [0, 2, 3, 1, 0, 0]);
    assert_eq!(with_unk.decode(&[0, 2, 3, 1], true, &budget).unwrap(), "a");
    assert_eq!(
        with_unk.decode(&[0, 2, 3, 1], false, &budget).unwrap(),
        format!("{CLIP_SOT_TOKEN}a <|unk|>{CLIP_EOT_TOKEN}")
    );

    // Non-CLIP-alphabet unk_token ending in </w> is skipped or emitted verbatim.
    let weird_unk = "<|unk|\u{fffd}|></w>";
    let weird_tok = ClipBpeTokenizer::from_vocab_and_merges(
        [
            (CLIP_SOT_TOKEN, 0u32),
            (CLIP_EOT_TOKEN, 1),
            ("a</w>", 2),
            (weird_unk, 3),
        ],
        std::iter::empty::<(&str, &str)>(),
        ClipTokenizerConfig::default()
            .with_context_length(6)
            .with_unk_token(Some(String::from(weird_unk))),
        &budget,
    )
    .unwrap();
    assert_eq!(weird_tok.decode(&[0, 2, 3, 1], true, &budget).unwrap(), "a");
    assert_eq!(
        weird_tok.decode(&[2, 3], false, &budget).unwrap(),
        format!("a {weird_unk}")
    );

    // Boundary-piece truncation skips unknown symbols past max_body_end when
    // truncate = true, while truncate = false still fails closed.
    let boundary_vocab = [(CLIP_SOT_TOKEN, 0u32), (CLIP_EOT_TOKEN, 1), ("a", 2)];
    let trunc_tok = ClipBpeTokenizer::from_vocab_and_merges(
        boundary_vocab,
        std::iter::empty::<(&str, &str)>(),
        ClipTokenizerConfig::default()
            .with_context_length(3)
            .with_truncate(true),
        &budget,
    )
    .unwrap();
    let tb = trunc_tok.encode("az", &budget).unwrap();
    assert_eq!(tb.input_ids, [0, 2, 1]);
    assert!(trunc_tok.encode("za", &budget).is_err());
    let strict_tok = ClipBpeTokenizer::from_vocab_and_merges(
        boundary_vocab,
        std::iter::empty::<(&str, &str)>(),
        ClipTokenizerConfig::default()
            .with_context_length(3)
            .with_truncate(false),
        &budget,
    )
    .unwrap();
    assert!(strict_tok.encode("az", &budget).is_err());

    // TokenizedBatch validation & MAX_EXACT_F32_INDEX guard.
    let mut bad_batch = TokenizedBatch {
        input_ids: vec![0, MAX_EXACT_F32_INDEX],
        attention_mask: vec![1, 1],
        token_lengths: vec![2],
        batch_size: 1,
        context_length: 2,
    };
    assert!(bad_batch.to_input_tensor(&budget).is_err());
    bad_batch.input_ids[1] = 1;
    bad_batch.attention_mask[1] = 2;
    assert!(bad_batch.validate().is_err());
}

fn naive_bpe(word: &str, merges: &[(&str, &str)]) -> Vec<String> {
    let ranks: BTreeMap<(&str, &str), usize> = merges
        .iter()
        .enumerate()
        .map(|(i, &(l, r))| ((l, r), i))
        .collect();
    let table = clip_bytes_to_unicode();
    let bytes = word.as_bytes();
    let mut syms: Vec<String> = bytes
        .iter()
        .enumerate()
        .map(|(i, &b)| {
            let mut s = table[b as usize].to_string();
            if i + 1 == bytes.len() {
                s.push_str(CLIP_END_OF_WORD);
            }
            s
        })
        .collect();
    while syms.len() >= 2 {
        let mut best: Option<(usize, String, String)> = None;
        for w in syms.windows(2) {
            if let Some(&r) = ranks.get(&(w[0].as_str(), w[1].as_str()))
                && best.as_ref().is_none_or(|(br, _, _)| r < *br)
            {
                best = Some((r, w[0].clone(), w[1].clone()));
            }
        }
        let Some((_, l, r)) = best else {
            break;
        };
        let mut next = Vec::new();
        let mut i = 0;
        while i < syms.len() {
            if i + 1 < syms.len() && syms[i] == l && syms[i + 1] == r {
                next.push(format!("{l}{r}"));
                i += 2;
            } else {
                next.push(syms[i].clone());
                i += 1;
            }
        }
        syms = next;
    }
    syms
}

#[test]
fn clip_bpe_heap_matches_linear_on_long_and_non_monotonic_words() {
    let budget = ResourceBudget::strict();
    // Deliberately non-monotonic: `("aa", "a")` has LOWER rank than `("a", "a")`,
    // so merging all `("a", "a")` pairs in one pass MUST finish before `("aa", "a")`!
    let merges = [
        ("aa", "a"),
        ("ab", "c"),
        ("a", "a"),
        ("a", "b"),
        ("aa", "aa"),
        ("c", "a"),
        ("a", "a</w>"),
    ];
    let tok = ClipBpeTokenizer::from_byte_level_merges(
        merges,
        ClipTokenizerConfig::default().with_context_length(512),
        &budget,
    )
    .unwrap();

    for word in [
        "aaaa".to_string(),
        "a".repeat(137), // > BPE_HEAP_THRESHOLD (64)
        "aaabcabaaaca".repeat(12),
        "ababababaa".repeat(9),
    ] {
        let b = tok.encode(&word, &budget).unwrap();
        let got: Vec<String> = b.input_ids[1..b.token_lengths[0] - 1]
            .iter()
            .map(|&id| tok.id_to_token(id).unwrap().to_string())
            .collect();
        assert_eq!(
            got,
            naive_bpe(&word, &merges),
            "mismatch for len={}",
            word.len()
        );
    }

    // 4,096-byte unspaced input stays fast and bounded.
    let huge = "a".repeat(4_096);
    let hb = tok.encode(&huge, &budget).unwrap();
    assert_eq!(hb.input_ids[hb.token_lengths[0] - 1], tok.eot_token_id());
}

#[test]
fn clip_bpe_loaders_reject_malformed_and_oversized_budgets() {
    let budget = ResourceBudget::strict();
    let cfg = ClipTokenizerConfig::default();

    // Duplicate key, duplicate ID, trailing garbage, negative ID, float ID,
    // empty key, missing EOT, non-object.
    for bad_json in [
        r#"{"<|startoftext|>":0,"<|endoftext|>":1,"a":2,"a":3}"#,
        r#"{"<|startoftext|>":0,"<|endoftext|>":0}"#,
        r#"{"<|startoftext|>":0,"<|endoftext|>":1} trailing"#,
        r#"{"<|startoftext|>":0,"<|endoftext|>":-1}"#,
        r#"{"<|startoftext|>":0,"<|endoftext|>":1.5}"#,
        r#"{"<|startoftext|>":0,"<|endoftext|>":1,"":2}"#,
        r#"{"<|startoftext|>":0}"#,
        r#"[1,2,3]"#,
    ] {
        assert!(
            ClipBpeTokenizer::from_json_vocab_and_merges_str(bad_json, "", cfg.clone(), &budget)
                .is_err(),
            "should reject {bad_json}"
        );
    }

    let ok_json = r#"{"<|startoftext|>":0,"<|endoftext|>":1,"a":2,"b":3,"ab":4}"#;
    for bad_merges in ["onlyone\n", "a b c\n", "a  b\n", "a\tb\n", "a b\na b\n"] {
        assert!(
            ClipBpeTokenizer::from_json_vocab_and_merges_str(
                ok_json,
                bad_merges,
                cfg.clone(),
                &budget
            )
            .is_err(),
            "should reject merges {bad_merges:?}"
        );
    }

    // Oversized token string.
    let big_tok = "a".repeat(MAX_TOKEN_BYTES + 1);
    assert!(
        ClipBpeTokenizer::from_vocab_and_merges(
            [
                (CLIP_SOT_TOKEN, 0),
                (CLIP_EOT_TOKEN, 1),
                (big_tok.as_str(), 2)
            ],
            std::iter::empty::<(&str, &str)>(),
            cfg.clone(),
            &budget,
        )
        .is_err()
    );

    // Invalid configs.
    assert!(
        ClipTokenizerConfig::default()
            .with_context_length(1)
            .validate()
            .is_err()
    );
    let mut same_sp = ClipTokenizerConfig::default();
    same_sp.eot_token = same_sp.sot_token.clone();
    assert!(same_sp.validate().is_err());

    // Tight ResourceBudget rejects oversized vocab/merges with BudgetExceeded.
    let tight_meta = ResourceBudget {
        max_metadata_bytes: 32,
        ..ResourceBudget::strict()
    };
    let err = ClipBpeTokenizer::from_json_vocab_and_merges_str(
        ok_json,
        "a b\n",
        cfg.clone(),
        &tight_meta,
    )
    .unwrap_err();
    assert!(matches!(
        err,
        ImgError::BudgetExceeded {
            kind: BudgetKind::MetadataBytes,
            ..
        }
    ));

    let tight_live = ResourceBudget {
        max_live_bytes: 256,
        max_total_bytes: 256,
        ..ResourceBudget::strict()
    };
    let err2 = ClipBpeTokenizer::from_byte_level_merges(
        std::iter::empty::<(&str, &str)>(),
        cfg.clone(),
        &tight_live,
    )
    .unwrap_err();
    assert!(matches!(err2, ImgError::BudgetExceeded { .. }));

    let err3 = ClipBpeTokenizer::from_vocab_and_merges(
        [(CLIP_SOT_TOKEN, 0u32), (CLIP_EOT_TOKEN, 1)],
        (0..100).map(|i| (format!("l{i}"), format!("r{i}"))),
        cfg,
        &ResourceBudget {
            max_metadata_bytes: 128,
            ..ResourceBudget::strict()
        },
    )
    .unwrap_err();
    assert!(matches!(
        err3,
        ImgError::BudgetExceeded {
            kind: BudgetKind::MetadataBytes,
            ..
        }
    ));
}

#[test]
fn embedding_lookup_cpu_exact_and_fail_closed() {
    let budget = ResourceBudget::strict();
    let cpu = CpuVisionBackend::new_safe();
    let mut ws = WeightStore::new();
    ws.insert("w", tensor(&[3, 2], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
        .unwrap();
    ws.insert("p", tensor(&[2, 2], vec![10.0, 20.0, 30.0, 40.0]))
        .unwrap();

    let op = TensorOp::EmbeddingLookup {
        weight: "w".into(),
        position_weight: Some("p".into()),
    };
    let json = serde_json::to_string(&op).unwrap();
    assert!(json.contains(r#""op":"embedding_lookup""#));
    assert_eq!(serde_json::from_str::<TensorOp>(&json).unwrap(), op);

    let mut g = VisionGraph::new();
    let i = g.add_input("ids").unwrap();
    let o = g.add_node("emb", op, vec![i]).unwrap();
    g.set_outputs(vec![o]).unwrap();

    let (outs, _) = cpu
        .execute(
            &g,
            &ws,
            &[tensor(&[2, 2], vec![-0.0, 2.0, 1.0, 0.0])],
            &budget,
        )
        .unwrap();
    assert_eq!(outs[0].dims(), &[2, 2, 2]);
    assert_eq!(
        outs[0].as_slice(),
        &[11.0, 22.0, 35.0, 46.0, 13.0, 24.0, 31.0, 42.0]
    );

    // Empty inputs.
    let (e0, _) = cpu
        .execute(&g, &ws, &[tensor(&[1, 0], vec![])], &budget)
        .unwrap();
    assert_eq!(e0[0].dims(), &[1, 0, 2]);
    let (e1, _) = cpu
        .execute(&g, &ws, &[tensor(&[0, 2], vec![])], &budget)
        .unwrap();
    assert_eq!(e1[0].dims(), &[0, 2, 2]);

    // Invalid indices, seq_len > P, rank-0, rank-8.
    for bad in [
        3.0f32,
        -1.0,
        0.5,
        1.25,
        f32::from_bits(1),
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        MAX_EXACT_F32_INDEX as f32,
    ] {
        assert!(
            cpu.execute(&g, &ws, &[tensor(&[1, 1], vec![bad])], &budget)
                .is_err(),
            "should reject index {bad}"
        );
    }
    assert!(
        cpu.execute(&g, &ws, &[tensor(&[1, 3], vec![0.0, 1.0, 2.0])], &budget)
            .is_err()
    );
    assert!(
        cpu.execute(&g, &ws, &[tensor(&[], vec![0.0])], &budget)
            .is_err()
    );
    assert!(
        cpu.execute(
            &g,
            &ws,
            &[tensor(&[1, 1, 1, 1, 1, 1, 1, 1], vec![0.0])],
            &budget
        )
        .is_err()
    );
}

#[test]
fn sdpa_cpu_reference_causal_determinism_and_budget() {
    let budget = ResourceBudget::default();
    let empty_ws = WeightStore::new();
    let mut rng = 0x2703_5d0a_1122_3344u64;

    let op = TensorOp::ScaledDotProductAttention {
        num_heads: 3,
        causal: true,
        scale: None,
    };
    let json = serde_json::to_string(&op).unwrap();
    assert!(json.contains(r#""op":"scaled_dot_product_attention""#));
    assert_eq!(serde_json::from_str::<TensorOp>(&json).unwrap(), op);

    let make_graph = |num_heads, causal, scale| {
        let mut g = VisionGraph::new();
        let q = g.add_input("q").unwrap();
        let k = g.add_input("k").unwrap();
        let v = g.add_input("v").unwrap();
        let o = g
            .add_node(
                "sdpa",
                TensorOp::ScaledDotProductAttention {
                    num_heads,
                    causal,
                    scale,
                },
                vec![q, k, v],
            )
            .unwrap();
        g.set_outputs(vec![o]).unwrap();
        g
    };

    // Rank-3 vs transposed rank-4 exact 0-ULP equivalence and naive f64 oracle.
    let (b, h, lq, lk, dk, dv) = (2, 3, 5, 7, 13, 11);
    let q3 = rand_tensor(&[b, lq, h * dk], &mut rng, 0.7);
    let k3 = rand_tensor(&[b, lk, h * dk], &mut rng, 0.7);
    let v3 = rand_tensor(&[b, lk, h * dv], &mut rng, 0.7);
    let to_hm = |t: &AiTensor, l: usize, d: usize| {
        let mut out = vec![0.0f32; b * h * l * d];
        for bi in 0..b {
            for li in 0..l {
                for hi in 0..h {
                    for di in 0..d {
                        out[((bi * h + hi) * l + li) * d + di] =
                            t.as_slice()[((bi * l + li) * h + hi) * d + di];
                    }
                }
            }
        }
        tensor(&[b, h, l, d], out)
    };
    let (q4, k4, v4) = (to_hm(&q3, lq, dk), to_hm(&k3, lk, dk), to_hm(&v3, lk, dv));
    let cpu = CpuVisionBackend::new_safe();
    for causal in [false, true] {
        let g = make_graph(h, causal, None);
        let (o3, _) = cpu
            .execute(
                &g,
                &empty_ws,
                &[q3.clone(), k3.clone(), v3.clone()],
                &budget,
            )
            .unwrap();
        let (o4, _) = cpu
            .execute(
                &g,
                &empty_ws,
                &[q4.clone(), k4.clone(), v4.clone()],
                &budget,
            )
            .unwrap();
        assert_eq!(to_hm(&o3[0], lq, dv).as_slice(), o4[0].as_slice());

        // Independent f64 oracle on rank-4.
        let scale = 1.0 / (dk as f64).sqrt();
        for bi in 0..b {
            for hi in 0..h {
                for qi in 0..lq {
                    let lim = if causal { (qi + 1).min(lk) } else { lk };
                    let mut sc = Vec::with_capacity(lim);
                    for ki in 0..lim {
                        let mut dot = 0.0f64;
                        for di in 0..dk {
                            let qv = f64::from(q4.as_slice()[((bi * h + hi) * lq + qi) * dk + di]);
                            let kv = f64::from(k4.as_slice()[((bi * h + hi) * lk + ki) * dk + di]);
                            dot += qv * kv;
                        }
                        sc.push(dot * scale);
                    }
                    let mx = sc.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let ex: Vec<f64> = sc.iter().map(|s| (s - mx).exp()).collect();
                    let sm: f64 = ex.iter().sum();
                    for di in 0..dv {
                        let mut acc = 0.0f64;
                        for (ki, &e) in ex.iter().enumerate() {
                            let vv = f64::from(v4.as_slice()[((bi * h + hi) * lk + ki) * dv + di]);
                            acc += (e / sm) * vv;
                        }
                        let got = o4[0].as_slice()[((bi * h + hi) * lq + qi) * dv + di];
                        assert!((f64::from(got) - acc).abs() < 1e-6);
                    }
                }
            }
        }
    }

    // Causal mask does not leak NaN from future K/V; 0-length & invalid dims.
    let gc = make_graph(1, true, None);
    let (co, _) = cpu
        .execute(
            &gc,
            &empty_ws,
            &[
                tensor(&[1, 2, 1], vec![1.0, 1.0]),
                tensor(&[1, 2, 1], vec![0.0, f32::NAN]),
                tensor(&[1, 2, 2], vec![2.0, -3.0, f32::NAN, f32::NAN]),
            ],
            &budget,
        )
        .unwrap();
    assert_eq!(&co[0].as_slice()[..2], &[2.0, -3.0]);
    assert!(co[0].as_slice()[2..].iter().all(|v| v.is_nan()));

    let (z0, _) = cpu
        .execute(
            &gc,
            &empty_ws,
            &[
                tensor(&[1, 0, 3], vec![]),
                tensor(&[1, 0, 3], vec![]),
                tensor(&[1, 0, 5], vec![]),
            ],
            &budget,
        )
        .unwrap();
    assert_eq!(z0[0].dims(), &[1, 0, 5]);
    assert!(
        cpu.execute(
            &gc,
            &empty_ws,
            &[
                tensor(&[1, 1, 3], vec![0.0; 3]),
                tensor(&[1, 0, 3], vec![]),
                tensor(&[1, 0, 3], vec![]),
            ],
            &budget,
        )
        .is_err()
    );
    assert!(make_graph(0, false, None).validate(&empty_ws).is_err());
    assert!(make_graph(1, false, Some(0.0)).validate(&empty_ws).is_err());
    assert!(
        make_graph(1, false, Some(f32::NAN))
            .validate(&empty_ws)
            .is_err()
    );

    // 0-ULP determinism: safe_1t == simd_1t == simd_12t above parallel threshold.
    let gp = make_graph(4, true, None);
    let big = [
        rand_tensor(&[2, 64, 128], &mut rng, 0.5),
        rand_tensor(&[2, 64, 128], &mut rng, 0.5),
        rand_tensor(&[2, 64, 128], &mut rng, 0.5),
    ];
    let (s1, _) = CpuVisionBackend::new_safe()
        .with_max_workers(Some(1))
        .unwrap()
        .execute(&gp, &empty_ws, &big, &budget)
        .unwrap();
    let (f1, _) = CpuVisionBackend::new_simd()
        .with_max_workers(Some(1))
        .unwrap()
        .execute(&gp, &empty_ws, &big, &budget)
        .unwrap();
    let (f12, _) = CpuVisionBackend::new_simd()
        .with_max_workers(Some(12))
        .unwrap()
        .execute(&gp, &empty_ws, &big, &budget)
        .unwrap();
    assert_eq!(
        s1[0]
            .as_slice()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        f1[0]
            .as_slice()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    );
    assert_eq!(
        s1[0]
            .as_slice()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        f12[0]
            .as_slice()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    );

    // Tight ResourceBudget: output (1*1*4*4 = 16 B) fits, but scratch ((128+4)*8 = 1056 B) does not.
    let tight = ResourceBudget {
        max_live_bytes: 512,
        max_total_bytes: 512,
        ..ResourceBudget::strict()
    };
    let err = CpuVisionBackend::new_safe()
        .with_max_workers(Some(1))
        .unwrap()
        .execute(
            &make_graph(1, false, None),
            &empty_ws,
            &[
                tensor(&[1, 1, 4], vec![0.0; 4]),
                tensor(&[1, 128, 4], vec![0.0; 512]),
                tensor(&[1, 128, 4], vec![0.0; 512]),
            ],
            &tight,
        )
        .unwrap_err();
    assert!(matches!(err, ImgError::BudgetExceeded { .. }));
}

#[test]
fn graph_text_embedder_clip_e2e_retrieval_and_pooling() {
    let budget = ResourceBudget::strict();
    let ctx = 16usize;
    let d = 16usize;
    let emb_d = 12usize;
    let tok = ClipBpeTokenizer::from_byte_level_merges(
        [("c", "a"), ("ca", "t</w>"), ("d", "o"), ("do", "g</w>")],
        ClipTokenizerConfig::default().with_context_length(ctx),
        &budget,
    )
    .unwrap();

    let mut rng = 0x2703_e2e0_9988_7766u64;
    let mut raw_ws = WeightStore::new();
    raw_ws
        .insert("tok", rand_tensor(&[tok.vocab_size(), d], &mut rng, 0.3))
        .unwrap();
    raw_ws
        .insert("pos", rand_tensor(&[ctx, d], &mut rng, 0.1))
        .unwrap();
    let mut g = VisionGraph::new();
    let ids = g.add_input("input_ids").unwrap();
    let mut x = g
        .add_node(
            "emb",
            TensorOp::EmbeddingLookup {
                weight: "tok".into(),
                position_weight: Some("pos".into()),
            },
            vec![ids],
        )
        .unwrap();
    for b in 0..2 {
        for (k, shape) in [
            (format!("b{b}.q"), [d, d]),
            (format!("b{b}.k"), [d, d]),
            (format!("b{b}.v"), [d, d]),
            (format!("b{b}.o"), [d, d]),
            (format!("b{b}.f1"), [d * 2, d]),
            (format!("b{b}.f2"), [d, d * 2]),
        ] {
            raw_ws
                .insert(k, rand_tensor(&shape, &mut rng, 0.15))
                .unwrap();
        }
        let h1 = g
            .add_node(
                format!("b{b}.ln1"),
                TensorOp::LayerNorm {
                    weight: None,
                    bias: None,
                    eps: 1e-5,
                },
                vec![x],
            )
            .unwrap();
        let q = g
            .add_node(
                format!("b{b}.q"),
                TensorOp::Linear {
                    weight: format!("b{b}.q"),
                    bias: None,
                },
                vec![h1],
            )
            .unwrap();
        let k = g
            .add_node(
                format!("b{b}.k"),
                TensorOp::Linear {
                    weight: format!("b{b}.k"),
                    bias: None,
                },
                vec![h1],
            )
            .unwrap();
        let v = g
            .add_node(
                format!("b{b}.v"),
                TensorOp::Linear {
                    weight: format!("b{b}.v"),
                    bias: None,
                },
                vec![h1],
            )
            .unwrap();
        let a = g
            .add_node(
                format!("b{b}.sdpa"),
                TensorOp::ScaledDotProductAttention {
                    num_heads: 4,
                    causal: true,
                    scale: None,
                },
                vec![q, k, v],
            )
            .unwrap();
        let ao = g
            .add_node(
                format!("b{b}.o"),
                TensorOp::Linear {
                    weight: format!("b{b}.o"),
                    bias: None,
                },
                vec![a],
            )
            .unwrap();
        x = g
            .add_node(format!("b{b}.r1"), TensorOp::Add, vec![x, ao])
            .unwrap();
        let h2 = g
            .add_node(
                format!("b{b}.ln2"),
                TensorOp::LayerNorm {
                    weight: None,
                    bias: None,
                    eps: 1e-5,
                },
                vec![x],
            )
            .unwrap();
        let m1 = g
            .add_node(
                format!("b{b}.f1"),
                TensorOp::Linear {
                    weight: format!("b{b}.f1"),
                    bias: None,
                },
                vec![h2],
            )
            .unwrap();
        let mg = g
            .add_node(format!("b{b}.gelu"), TensorOp::GELU, vec![m1])
            .unwrap();
        let m2 = g
            .add_node(
                format!("b{b}.f2"),
                TensorOp::Linear {
                    weight: format!("b{b}.f2"),
                    bias: None,
                },
                vec![mg],
            )
            .unwrap();
        x = g
            .add_node(format!("b{b}.r2"), TensorOp::Add, vec![x, m2])
            .unwrap();
    }
    raw_ws
        .insert("proj", rand_tensor(&[emb_d, d], &mut rng, 0.25))
        .unwrap();
    let lnf = g
        .add_node(
            "lnf",
            TensorOp::LayerNorm {
                weight: None,
                bias: None,
                eps: 1e-5,
            },
            vec![x],
        )
        .unwrap();
    g.set_outputs(vec![lnf]).unwrap();

    let blob = serialize_store(&raw_ws, &budget);
    let manifest = ModelManifest::new(
        "synth-clip-text",
        sha256_hex(&blob),
        ColorEncoding::SrgbRgb,
        vec![TensorSpec::new(
            "input_ids",
            TensorShape::new(vec![1, ctx]).unwrap(),
            TensorDType::F32,
        )],
        vec![TensorSpec::new(
            "hidden",
            TensorShape::new(vec![1, ctx, d]).unwrap(),
            TensorDType::F32,
        )],
    )
    .unwrap();
    let ws = WeightStore::from_safetensors_bytes_verified(&blob, &manifest, &budget).unwrap();
    let selected = BackendSelector::new()
        .with_policy(ProviderPolicy::deterministic())
        .build_for_graph(&TargetCapabilities::detect(), &g, &ws, &manifest)
        .unwrap();

    let cfg = TextEmbedderConfig {
        embedding_dim: emb_d,
        pooling: TextPooling::Eos,
        projection_weight: Some("proj".into()),
    };
    let te = GraphTextEmbedder::new(
        selected,
        g.clone(),
        ws.clone(),
        tok.clone(),
        cfg,
        Some(manifest),
    )
    .unwrap();

    let prompts = ["cat", "dog", "mountain sunset", "ocean 2026"];
    let batched = te.embed_texts(&prompts, &budget).unwrap();
    assert_eq!(batched.len(), 4);
    for (i, p) in prompts.iter().enumerate() {
        let single = te.embed_text(p, &budget).unwrap();
        assert_eq!(single, batched[i], "single vs batch must be 0-ULP");
        assert!((l2_norm_f32(&single).unwrap() - 1.0).abs() < 1e-6);
    }

    // Build synthetic image gallery: slightly perturbed aligned images + distractors.
    let mut gallery = Vec::new();
    for (i, tv) in batched.iter().enumerate() {
        let mut noisy = tv.clone();
        for (j, v) in noisy.iter_mut().enumerate() {
            *v += if (i + j) % 2 == 0 { 0.002 } else { -0.002 };
        }
        gallery.extend(l2_normalize(&noisy).unwrap());
    }
    for _ in 0..8 {
        let dist: Vec<f32> = (0..emb_d).map(|_| next_f32(&mut rng, 1.0)).collect();
        gallery.extend(l2_normalize(&dist).unwrap());
    }
    for (i, tv) in batched.iter().enumerate() {
        let hits = cosine_top_k(tv, &gallery, 3).unwrap();
        assert_eq!(
            hits[0].index, i,
            "prompt '{i}' should rank aligned image #1"
        );
        assert!(hits[0].score > 0.999);
        assert!(hits[0].score > hits[1].score);
    }

    // MeanMasked & error paths.
    let mean_te = GraphTextEmbedder::new(
        CpuVisionBackend::new_safe(),
        g,
        ws,
        tok.clone(),
        TextEmbedderConfig {
            embedding_dim: d,
            pooling: TextPooling::MeanMasked,
            projection_weight: None,
        },
        None,
    )
    .unwrap();
    let mv = mean_te.embed_text("cat", &budget).unwrap();
    assert!((l2_norm_f32(&mv).unwrap() - 1.0).abs() < 1e-6);
    assert!(mean_te.embed_texts(&[], &budget).is_err());
    let zero_mask = TokenizedBatch {
        input_ids: vec![0; ctx],
        attention_mask: vec![0; ctx],
        token_lengths: vec![1],
        batch_size: 1,
        context_length: ctx,
    };
    assert!(mean_te.embed_tokens(&zero_mask, &budget).is_err());

    // PrePooled mode.
    let mut pp_ws = WeightStore::new();
    pp_ws
        .insert("fc", rand_tensor(&[4, ctx], &mut rng, 0.2))
        .unwrap();
    let mut pp_g = VisionGraph::new();
    let pi = pp_g.add_input("ids").unwrap();
    let po = pp_g
        .add_node(
            "fc",
            TensorOp::Linear {
                weight: "fc".into(),
                bias: None,
            },
            vec![pi],
        )
        .unwrap();
    pp_g.set_outputs(vec![po]).unwrap();
    let pp_te = GraphTextEmbedder::new(
        CpuVisionBackend::new_safe(),
        pp_g,
        pp_ws,
        tok,
        TextEmbedderConfig {
            embedding_dim: 4,
            pooling: TextPooling::PrePooled,
            projection_weight: None,
        },
        None,
    )
    .unwrap();
    assert_eq!(pp_te.embed_text("cat", &budget).unwrap().len(), 4);
}

#[test]
fn model_manifest_p3_3_shape_and_sha256_validation() {
    let budget = ResourceBudget::strict();
    let mut raw_ws = WeightStore::new();
    raw_ws.insert("fc", tensor(&[4, 3], vec![0.5; 12])).unwrap();
    let blob = serialize_store(&raw_ws, &budget);
    let digest = sha256_hex(&blob);
    let sf = SafeTensorsFile::from_bytes(&blob, &budget).unwrap();
    let ws = WeightStore::from_safetensors(&sf, &budget).unwrap();
    assert_eq!(ws.source_sha256(), Some(digest.as_str()));

    let mut g = VisionGraph::new();
    let inp = g.add_input("img").unwrap();
    let gap = g
        .add_node(
            "gap",
            TensorOp::GlobalAvgPool { keepdims: false },
            vec![inp],
        )
        .unwrap();
    let fc = g
        .add_node(
            "fc",
            TensorOp::Linear {
                weight: "fc".into(),
                bias: None,
            },
            vec![gap],
        )
        .unwrap();
    g.set_outputs(vec![fc]).unwrap();
    let pp = ImagePreprocess::center_crop(8, 8);
    let mk = |sha: &str, in_d: &[usize], out_d: &[usize]| {
        ModelManifest::new(
            "m",
            sha,
            ColorEncoding::SrgbRgb,
            vec![TensorSpec::new(
                "in",
                TensorShape::new(in_d.to_vec()).unwrap(),
                TensorDType::F32,
            )],
            vec![TensorSpec::new(
                "out",
                TensorShape::new(out_d.to_vec()).unwrap(),
                TensorDType::F32,
            )],
        )
        .unwrap()
    };

    let good = mk(&digest, &[1, 3, 8, 8], &[1, 4]);
    good.verify_weights_budgeted(&blob, &budget).unwrap();
    assert!(
        good.verify_weights_budgeted(
            &blob,
            &ResourceBudget {
                max_bytes_read: 4,
                ..ResourceBudget::strict()
            }
        )
        .is_err()
    );
    assert!(
        GraphFaceEmbedder::new(
            CpuVisionBackend::new_safe(),
            g.clone(),
            ws.clone(),
            pp,
            4,
            Some(good.clone())
        )
        .is_ok()
    );
    // Wrong input shape, wrong output shape vs config, wrong output shape vs inferred graph ([4] vs [1,4]),
    // wrong SHA-256, unverified in-memory WeightStore, and post-insert mutated WeightStore.
    for bad_m in [
        mk(&digest, &[1, 3, 16, 8], &[1, 4]),
        mk(&digest, &[1, 3, 8, 8], &[1, 8]),
        mk(&digest, &[1, 3, 8, 8], &[4]),
        mk(&"0".repeat(64), &[1, 3, 8, 8], &[1, 4]),
    ] {
        assert!(
            GraphFaceEmbedder::new(
                CpuVisionBackend::new_safe(),
                g.clone(),
                ws.clone(),
                pp,
                4,
                Some(bad_m)
            )
            .is_err()
        );
    }
    assert!(
        GraphFaceEmbedder::new(
            CpuVisionBackend::new_safe(),
            g.clone(),
            raw_ws,
            pp,
            4,
            Some(good.clone())
        )
        .is_err()
    );
    let mut mutated = ws.clone();
    mutated
        .insert("fc", tensor(&[4, 3], vec![0.5; 12]))
        .unwrap();
    assert_eq!(mutated.source_sha256(), None);
    assert!(
        GraphFaceEmbedder::new(
            CpuVisionBackend::new_safe(),
            g.clone(),
            mutated,
            pp,
            4,
            Some(good)
        )
        .is_err()
    );

    // ImageEmbedder supports batched [N, 3, H, W] -> [N, D], rejects batch mismatch.
    assert!(
        GraphImageEmbedder::new(
            CpuVisionBackend::new_safe(),
            g.clone(),
            ws.clone(),
            pp,
            4,
            Some(mk(&digest, &[2, 3, 8, 8], &[2, 4]))
        )
        .is_ok()
    );
    assert!(
        GraphImageEmbedder::new(
            CpuVisionBackend::new_safe(),
            g,
            ws,
            pp,
            4,
            Some(mk(&digest, &[2, 3, 8, 8], &[1, 4]))
        )
        .is_err()
    );

    // Segmenter & FaceDetector manifest output shape checks.
    let mut seg_raw = WeightStore::new();
    seg_raw
        .insert("c", tensor(&[2, 3, 1, 1], vec![0.1; 6]))
        .unwrap();
    let seg_blob = serialize_store(&seg_raw, &budget);
    let seg_sha = sha256_hex(&seg_blob);
    let seg_ws = WeightStore::from_safetensors(
        &SafeTensorsFile::from_bytes(&seg_blob, &budget).unwrap(),
        &budget,
    )
    .unwrap();
    let mut sg = VisionGraph::new();
    let si = sg.add_input("img").unwrap();
    let so = sg
        .add_node(
            "c",
            TensorOp::Conv2d {
                weight: "c".into(),
                bias: None,
                params: Conv2dParams::default(),
            },
            vec![si],
        )
        .unwrap();
    sg.set_outputs(vec![so]).unwrap();
    assert!(
        GraphSegmenter::new(
            CpuVisionBackend::new_safe(),
            sg.clone(),
            seg_ws.clone(),
            SegmenterConfig {
                preprocess: pp,
                class_channel: 2, // >= C=2
                apply_sigmoid: false,
            },
            Some(mk(&seg_sha, &[1, 3, 8, 8], &[1, 2, 8, 8]))
        )
        .is_err()
    );
    assert!(
        GraphFaceDetector::new(
            CpuVisionBackend::new_safe(),
            sg,
            seg_ws,
            FaceDetectorConfig {
                preprocess: pp,
                head_layout: FaceHeadLayout::GridNchw,
                score_is_logit: true,
                nms: NmsConfig::default(),
                soft_nms: None,
            },
            Some(mk(&seg_sha, &[1, 3, 8, 8], &[1, 15, 8, 8]))
        )
        .is_err()
    );
}

struct MockBackend {
    name: &'static str,
    calls: Arc<AtomicUsize>,
}

impl VisionModelBackend for MockBackend {
    fn backend_name(&self) -> &'static str {
        self.name
    }

    fn execute(
        &self,
        graph: &VisionGraph,
        weights: &WeightStore,
        inputs: &[AiTensor],
        budget: &ResourceBudget,
    ) -> ImgResult<(Vec<AiTensor>, GraphRunStats)> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        CpuVisionBackend::new_safe().execute(graph, weights, inputs, budget)
    }
}

struct MockProvider {
    desc: ProviderDescriptor,
    available: bool,
    fail_init: bool,
    calls: Arc<AtomicUsize>,
}

impl ExecutionProvider for MockProvider {
    fn descriptor(&self) -> ProviderDescriptor {
        self.desc
    }

    fn is_available(
        &self,
        _caps: &TargetCapabilities,
        _policy: &ProviderPolicy,
        _manifest: Option<&ModelManifest>,
    ) -> bool {
        self.available
    }

    fn create_backend(
        &self,
        _caps: &TargetCapabilities,
        _policy: &ProviderPolicy,
    ) -> ImgResult<Arc<dyn VisionModelBackend>> {
        if self.fail_init {
            return Err(ImgError::unsupported("mock init failure", None));
        }
        Ok(Arc::new(MockBackend {
            name: self.desc.name,
            calls: Arc::clone(&self.calls),
        }))
    }
}

#[test]
fn backend_selector_and_external_provider_negotiation() {
    let wgpu_ok = wgpu_compiled() && !cfg!(target_arch = "wasm32");
    let simd_ok = simd_compiled();

    // Scalar portable default -> CpuScalar.
    let scalar = TargetCapabilities::portable_default();
    assert_eq!(
        BackendSelector::probe(&scalar).selected,
        ProviderKind::CpuScalar
    );

    // SSE4.2-only lacks AVX2/NEON/simd128 -> stays CpuScalar.
    let mut sse = scalar;
    sse.isa.sse42 = true;
    sse.cpu = CpuCapabilities {
        level: SimdLevel::Sse42,
        has_fma: false,
        vector_lanes_f32: 4,
    };
    assert_eq!(
        BackendSelector::probe(&sse).selected,
        ProviderKind::CpuScalar
    );

    // AVX2/NEON -> CpuSimd when compiled, else CpuScalar.
    let mut simd_caps = scalar;
    simd_caps.isa.avx2 = true;
    simd_caps.cpu = CpuCapabilities {
        level: SimdLevel::Avx2Fma,
        has_fma: true,
        vector_lanes_f32: 8,
    };
    let expected_cpu = if simd_ok {
        ProviderKind::CpuSimd
    } else {
        ProviderKind::CpuScalar
    };
    assert_eq!(BackendSelector::probe(&simd_caps).selected, expected_cpu);

    // Discrete GPU -> Wgpu (when compiled) -> CpuSimd -> CpuScalar.
    let disc = simd_caps.with_gpu(GpuCapabilities::default());
    let expected_gpu = if wgpu_ok {
        ProviderKind::Wgpu
    } else {
        expected_cpu
    };
    assert_eq!(BackendSelector::probe(&disc).selected, expected_gpu);

    // Software GPU disallowed by default, allowed when opted in.
    let sw = simd_caps.with_gpu(GpuCapabilities {
        memory_architecture: MemoryArchitecture::Software,
        ..GpuCapabilities::default()
    });
    assert_eq!(BackendSelector::probe(&sw).selected, expected_cpu);
    let sw_sel = BackendSelector::new()
        .with_policy(ProviderPolicy::prefer_gpu().with_allow_software_gpu(true))
        .select(&sw)
        .unwrap();
    assert_eq!(sw_sel.selected, expected_gpu);

    // LowPowerCpu + hybrid P/E topology & deterministic_parity skip Wgpu.
    let mut hybrid = disc;
    hybrid.topology.logical_cores = 10;
    hybrid.topology.physical_cores = 10;
    hybrid.topology.performance_cores = 6;
    hybrid.topology.efficiency_cores = 4;
    let lp = BackendSelector::new()
        .with_policy(ProviderPolicy::low_power_cpu())
        .select(&hybrid)
        .unwrap();
    assert_eq!(lp.selected, expected_cpu);
    assert_eq!(
        lp.cpu_workers,
        if cfg!(target_arch = "wasm32") { 1 } else { 4 }
    );
    let det = BackendSelector::new()
        .with_policy(ProviderPolicy::deterministic())
        .select(&hybrid)
        .unwrap();
    assert_eq!(det.selected, expected_cpu);
    assert_eq!(
        det.cpu_workers,
        if cfg!(target_arch = "wasm32") { 1 } else { 6 }
    );

    // Insufficient GPU workgroup storage falls back.
    let tiny_gpu = simd_caps.with_gpu(GpuCapabilities {
        max_workgroup_storage_bytes: 1_024,
        ..GpuCapabilities::default()
    });
    assert_eq!(BackendSelector::probe(&tiny_gpu).selected, expected_cpu);

    // VRAM & max_buffer_bytes checks via select_for_manifest.
    let manifest = ModelManifest::new(
        "big",
        "a".repeat(64),
        ColorEncoding::SrgbRgb,
        vec![TensorSpec::new(
            "in",
            TensorShape::new(vec![1, 1024]).unwrap(), // 4096 B
            TensorDType::F32,
        )],
        vec![TensorSpec::new(
            "out",
            TensorShape::new(vec![1, 256]).unwrap(), // 1024 B
            TensorDType::F32,
        )],
    )
    .unwrap();
    let vram_sel = BackendSelector::new()
        .with_policy(ProviderPolicy::prefer_gpu().with_max_vram_bytes(Some(8_000)))
        .select_for_manifest(&disc, &manifest, 10_000)
        .unwrap();
    assert_eq!(vram_sel.selected, expected_cpu);
    if wgpu_ok {
        assert!(matches!(
            vram_sel.candidates[0].reason,
            Some(ProviderRejection::ExceedsVramBudget { .. })
        ));
    }
    let small_buf = simd_caps.with_gpu(GpuCapabilities {
        max_buffer_bytes: Some(2_048),
        ..GpuCapabilities::default()
    });
    let buf_sel = BackendSelector::new()
        .select_for_manifest(&small_buf, &manifest, 0)
        .unwrap();
    assert_eq!(buf_sel.selected, expected_cpu);
    if wgpu_ok {
        assert!(matches!(
            buf_sel.candidates[0].reason,
            Some(ProviderRejection::ExceedsMaxBufferBytes { .. })
        ));
    }

    // A tensor fitting max_buffer_bytes (64 KiB) but exceeding
    // max_storage_buffer_binding_size (3 KiB) falls back before execute.
    let small_binding = simd_caps.with_gpu(GpuCapabilities {
        max_buffer_bytes: Some(65_536),
        max_storage_buffer_binding_size: Some(3_072),
        ..GpuCapabilities::default()
    });
    let bind_sel = BackendSelector::new()
        .select_for_manifest(&small_binding, &manifest, 0)
        .unwrap();
    assert_eq!(bind_sel.selected, expected_cpu);
    if wgpu_ok {
        assert_eq!(
            bind_sel.candidates[0].reason,
            Some(ProviderRejection::ExceedsMaxBufferBytes {
                limit_bytes: 3_072,
                required_bytes: 4_096,
            })
        );
    }

    // build_for_graph factors peak live intermediate activations (with
    // duplicate-input Add and dead-intermediate release) and max single
    // intermediate tensor into VRAM and storage-binding checks.
    // Graph: in [1,1,16,16] (1024 B) -> u1 [1,1,32,32] (4096 B) ->
    //        u2 [1,1,64,64] (16384 B) -> add(u2, u2) (16384 B) ->
    //        gap [1,1,1,1] (4 B).
    // I/O = 1028 B, weights = 0 B, peak live = 16384 + 16384 = 32768 B,
    // max single = 16384 B.
    let budget = ResourceBudget::strict();
    let empty_blob = serialize_safetensors(&[], None, &budget).unwrap();
    let act_manifest = ModelManifest::new(
        "act-peak",
        sha256_hex(&empty_blob),
        ColorEncoding::SrgbRgb,
        vec![TensorSpec::new(
            "in",
            TensorShape::new(vec![1, 1, 16, 16]).unwrap(),
            TensorDType::F32,
        )],
        vec![TensorSpec::new(
            "out",
            TensorShape::new(vec![1, 1, 1, 1]).unwrap(),
            TensorDType::F32,
        )],
    )
    .unwrap();
    let empty_ws =
        WeightStore::from_safetensors_bytes_verified(&empty_blob, &act_manifest, &budget).unwrap();
    let mut act_g = VisionGraph::new();
    let gi = act_g.add_input("in").unwrap();
    let u1 = act_g
        .add_node("u1", TensorOp::UpsampleNearest2x, vec![gi])
        .unwrap();
    let u2 = act_g
        .add_node("u2", TensorOp::UpsampleNearest2x, vec![u1])
        .unwrap();
    let dup = act_g.add_node("dup", TensorOp::Add, vec![u2, u2]).unwrap();
    let gap = act_g
        .add_node("gap", TensorOp::GlobalAvgPool { keepdims: true }, vec![dup])
        .unwrap();
    act_g.set_outputs(vec![gap]).unwrap();

    let act_vram = BackendSelector::new()
        .with_policy(ProviderPolicy::prefer_gpu().with_max_vram_bytes(Some(32_767)))
        .build_for_graph(&disc, &act_g, &empty_ws, &act_manifest)
        .unwrap();
    assert_eq!(act_vram.kind(), expected_cpu);
    if wgpu_ok {
        assert_eq!(
            act_vram.candidates()[0].reason,
            Some(ProviderRejection::ExceedsVramBudget {
                limit_bytes: 32_767,
                required_bytes: 32_768,
            })
        );
    }
    let act_bind_caps = simd_caps.with_gpu(GpuCapabilities {
        max_buffer_bytes: Some(1 << 20),
        max_storage_buffer_binding_size: Some(8_192),
        ..GpuCapabilities::default()
    });
    let act_bind = BackendSelector::new()
        .with_policy(ProviderPolicy::prefer_gpu())
        .build_for_graph(&act_bind_caps, &act_g, &empty_ws, &act_manifest)
        .unwrap();
    assert_eq!(act_bind.kind(), expected_cpu);
    if wgpu_ok {
        assert_eq!(
            act_bind.candidates()[0].reason,
            Some(ProviderRejection::ExceedsMaxBufferBytes {
                limit_bytes: 8_192,
                required_bytes: 16_384,
            })
        );
    }

    // ExternalBackendRegistry validation, priority, fallback & strict no-fallback.
    let mut reg = ExternalBackendRegistry::new();
    let calls = Arc::new(AtomicUsize::new(0));
    for bad_name in [
        "",
        "  ",
        "auto",
        "WGPU",
        " wgpu ",
        " coreml",
        "coreml ",
        "ort\t",
        "\nort",
        "cpu_simd",
        "cpu_scalar",
        "cpu",
    ] {
        assert!(
            reg.register(Arc::new(MockProvider {
                desc: ProviderDescriptor {
                    name: bad_name,
                    priority: 0,
                    deterministic_parity: false,
                    is_accelerator: true,
                },
                available: true,
                fail_init: false,
                calls: Arc::clone(&calls),
            }))
            .is_err()
        );
    }
    reg.register(Arc::new(MockProvider {
        desc: ProviderDescriptor {
            name: "coreml-mock",
            priority: 100,
            deterministic_parity: false,
            is_accelerator: true,
        },
        available: true,
        fail_init: true,
        calls: Arc::clone(&calls),
    }))
    .unwrap();
    reg.register(Arc::new(MockProvider {
        desc: ProviderDescriptor {
            name: "ort-mock",
            priority: 50,
            deterministic_parity: true,
            is_accelerator: false,
        },
        available: true,
        fail_init: false,
        calls: Arc::clone(&calls),
    }))
    .unwrap();
    // Duplicate rejected.
    assert!(
        reg.register(Arc::new(MockProvider {
            desc: ProviderDescriptor {
                name: "ort-mock",
                priority: 1,
                deterministic_parity: false,
                is_accelerator: false,
            },
            available: true,
            fail_init: false,
            calls: Arc::clone(&calls),
        }))
        .is_err()
    );
    assert_eq!(reg.descriptors()[0].name, "coreml-mock");
    assert_eq!(reg.descriptors()[1].name, "ort-mock");

    // Auto selects coreml-mock, fails init, falls back to ort-mock.
    let built = BackendSelector::new()
        .with_registry(reg.clone())
        .build(&simd_caps)
        .unwrap();
    assert_eq!(built.kind(), ProviderKind::External("ort-mock"));
    assert_eq!(
        built.fallback_from(),
        Some(ProviderKind::External("coreml-mock"))
    );
    assert_eq!(built.backend_name(), "ort-mock");

    // Execute a tiny graph through SelectedBackend to prove delegation.
    let mut g = VisionGraph::new();
    let i = g.add_input("x").unwrap();
    let o = g.add_node("r", TensorOp::ReLU, vec![i]).unwrap();
    g.set_outputs(vec![o]).unwrap();
    let (outs, _) = built
        .execute(
            &g,
            &WeightStore::new(),
            &[tensor(&[2], vec![-1.0, 3.0])],
            &ResourceBudget::strict(),
        )
        .unwrap();
    assert_eq!(outs[0].as_slice(), &[0.0, 3.0]);
    assert_eq!(calls.load(Ordering::Relaxed), 1);

    // allow_fallback = false fails closed on failing external or missing provider.
    assert!(
        BackendSelector::new()
            .with_registry(reg.clone())
            .with_policy(
                ProviderPolicy::prefer_gpu()
                    .with_preferred(ProviderKind::External("coreml-mock"))
                    .with_allow_fallback(false),
            )
            .build(&simd_caps)
            .is_err()
    );
    assert!(
        BackendSelector::new()
            .with_policy(
                ProviderPolicy::prefer_gpu()
                    .with_preferred(ProviderKind::External("missing"))
                    .with_allow_fallback(false),
            )
            .select(&simd_caps)
            .is_err()
    );
    assert!(
        BackendSelector::new()
            .with_policy(
                ProviderPolicy::prefer_gpu()
                    .with_preferred(ProviderKind::Wgpu)
                    .with_allow_fallback(false),
            )
            .select(&simd_caps)
            .is_err()
    );
    // LowPowerCpu skips accelerator external, picks non-accelerator ort-mock.
    assert_eq!(
        BackendSelector::new()
            .with_registry(reg.clone())
            .with_policy(
                ProviderPolicy::prefer_gpu().with_power_preference(PowerPreference::LowPowerCpu)
            )
            .select(&simd_caps)
            .unwrap()
            .selected,
        ProviderKind::External("ort-mock")
    );
    assert!(reg.unregister("coreml-mock"));
    assert_eq!(reg.len(), 1);
    assert_eq!(MAX_EXTERNAL_PROVIDERS, 64);

    // Invalid policies.
    assert!(
        ProviderPolicy::prefer_gpu()
            .with_max_vram_bytes(Some(0))
            .validate()
            .is_err()
    );
    assert!(
        ProviderPolicy::prefer_gpu()
            .with_max_cpu_workers(Some(0))
            .validate()
            .is_err()
    );
}
