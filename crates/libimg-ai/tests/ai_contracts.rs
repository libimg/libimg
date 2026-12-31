#![forbid(unsafe_code)]

//! Behavioral contract tests for `libimg-ai` (`safetensors`, `tokenizer`,
//! `align`, `provider`, `model`, and `graph`) including exact boundary checks
//! for mutation testing of `safetensors.rs`.

use std::collections::BTreeMap;

use libimg_ai::{
    ARCFACE_112_TEMPLATE, AiTensor, BatchNormStats, ClipBpeTokenizer, ClipTokenizerConfig,
    Conv2dParams, CpuVisionBackend, ExternalBackendRegistry, MAX_SAFETENSORS_METADATA_ENTRIES,
    MAX_SAFETENSORS_TENSORS, MAX_TOKEN_BYTES, NormRect, Pool2dParams, ProviderKind, ProviderPolicy,
    ProviderRejection, SafeTensorEntry, SafeTensorsFile, SimilarityAlign, SimilarityTransform2D,
    TensorDType, TensorId, TensorShape, TextEmbedderConfig, TextPooling, TokenizedBatch,
    VisionGraph, WeightStore, fold_batch_norm, fold_batch_norm_into_conv, serialize_safetensors,
};
use libimg_core::{BudgetKind, ImgError, ResourceBudget};

fn raw_st(header: &str, data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + header.len() + data.len());
    out.extend_from_slice(&(header.len() as u64).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(data);
    out
}

#[test]
fn safetensors_boundaries_alignment_dequant_and_errors() {
    let budget = ResourceBudget::default();

    // Serialize U8 (1 byte) followed by F32 (4 bytes) to force alignment padding,
    // plus I8, F16, BF16, and metadata.
    let mut meta = BTreeMap::new();
    meta.insert("format".into(), "pt".into());
    let f32_bytes = 2.5f32.to_le_bytes();
    let f16_bytes = libimg_ai::f32_to_f16_bits(1.5).to_le_bytes();
    let bf16_bytes = libimg_ai::f32_to_bf16_bits(-3.0).to_le_bytes();
    let (s0, s1, s2, s3) = (
        TensorShape::new(vec![0]).unwrap(),
        TensorShape::new(vec![1]).unwrap(),
        TensorShape::new(vec![2]).unwrap(),
        TensorShape::new(vec![3]).unwrap(),
    );
    let entries = [
        SafeTensorEntry {
            name: "a_u8",
            dtype: TensorDType::U8,
            shape: &s3,
            bytes: &[0, 10, 255],
        },
        SafeTensorEntry {
            name: "b_f32",
            dtype: TensorDType::F32,
            shape: &s1,
            bytes: &f32_bytes,
        },
        SafeTensorEntry {
            name: "c_i8",
            dtype: TensorDType::I8,
            shape: &s2,
            bytes: &[0xFF, 0x05],
        },
        SafeTensorEntry {
            name: "d_f16",
            dtype: TensorDType::F16,
            shape: &s1,
            bytes: &f16_bytes,
        },
        SafeTensorEntry {
            name: "e_bf16",
            dtype: TensorDType::BF16,
            shape: &s1,
            bytes: &bf16_bytes,
        },
    ];
    let blob = serialize_safetensors(&entries, Some(&meta), &budget).unwrap();
    let sf = SafeTensorsFile::from_bytes(&blob, &budget).unwrap();
    assert_eq!(sf.len(), 5);
    assert!(!sf.is_empty());
    assert_eq!(sf.header_len() % 8, 0);
    assert_eq!(sf.header_len() + sf.data_len() + 8, blob.len());
    assert_eq!(sf.total_tensor_bytes(), 3 + 4 + 2 + 2 + 2);
    assert_eq!(
        sf.names().collect::<Vec<_>>(),
        vec!["a_u8", "b_f32", "c_i8", "d_f16", "e_bf16"]
    );
    assert_eq!(sf.metadata().get("format").map(String::as_str), Some("pt"));
    assert_eq!(sf.info("b_f32").unwrap().byte_len(), 4);
    assert!(sf.info("missing").is_none());
    assert!(sf.tensor("missing").is_err());
    assert_eq!(sf.iter().count(), 5);
    assert_eq!(sf.sha256_hex(), libimg_ai::sha256_hex(&blob));

    // Exact alignment & typed views.
    let va = sf.tensor("a_u8").unwrap();
    assert_eq!(va.name(), "a_u8");
    assert_eq!(va.dtype(), TensorDType::U8);
    assert_eq!(va.shape().dims(), &[3]);
    assert_eq!(va.data_offsets(), [8, 11]);
    assert_eq!(va.raw_bytes(), &[0, 10, 255]);
    assert_eq!(va.as_u8_slice(), Some(&[0u8, 10, 255][..]));
    assert!(va.as_i8_slice().is_none());
    assert!(va.as_f32_slice().is_none());
    let da = va.to_f32_tensor_dequant(0.5, 10, &budget).unwrap();
    assert_eq!(da.as_slice(), &[-5.0, 0.0, 122.5]);

    let vb = sf.tensor("b_f32").unwrap();
    assert_eq!(vb.data_offsets(), [0, 4]);
    assert!(matches!(
        serialize_safetensors(
            &entries,
            Some(&meta),
            &ResourceBudget {
                max_metadata_bytes: 16,
                ..budget.clone()
            }
        ),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::MetadataBytes,
            ..
        })
    ));
    assert!(vb.as_u8_slice().is_none());
    assert_eq!(vb.to_f32_tensor(&budget).unwrap().as_slice(), &[2.5]);
    assert!(vb.to_f32_tensor_dequant(1.0, 0, &budget).is_err());
    assert!(va.to_f32_tensor_dequant(f32::NAN, 0, &budget).is_err());

    let vc = sf.tensor("c_i8").unwrap();
    assert_eq!(vc.as_i8_slice(), Some(&[-1i8, 5][..]));
    assert_eq!(
        vc.to_f32_tensor_dequant(2.0, 1, &budget)
            .unwrap()
            .as_slice(),
        &[-4.0, 8.0]
    );
    assert_eq!(
        sf.tensor("d_f16")
            .unwrap()
            .to_f32_tensor(&budget)
            .unwrap()
            .as_slice(),
        &[1.5]
    );
    assert_eq!(
        sf.tensor("e_bf16")
            .unwrap()
            .to_f32_tensor(&budget)
            .unwrap()
            .as_slice(),
        &[-3.0]
    );

    // Empty safetensors file.
    let empty_blob = serialize_safetensors(&[], None, &budget).unwrap();
    let empty_sf = SafeTensorsFile::from_bytes(&empty_blob, &budget).unwrap();
    assert!(empty_sf.is_empty());
    assert_eq!(empty_sf.len(), 0);
    assert_eq!(empty_sf.total_tensor_bytes(), 0);

    // Header budget exact boundary on serialize (incl. post-padding check).
    let exact_hdr = ResourceBudget {
        max_metadata_bytes: sf.header_len() as u64,
        ..budget.clone()
    };
    assert!(serialize_safetensors(&entries, Some(&meta), &exact_hdr).is_ok());
    let short_hdr = ResourceBudget {
        max_metadata_bytes: (sf.header_len() - 1) as u64,
        ..budget.clone()
    };
    assert!(matches!(
        serialize_safetensors(&entries, Some(&meta), &short_hdr),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::MetadataBytes,
            ..
        })
    ));

    // Serialize errors: byte len mismatch, too many metadata entries, too many tensors.
    assert!(
        serialize_safetensors(
            &[SafeTensorEntry {
                name: "bad",
                dtype: TensorDType::F32,
                shape: &s2,
                bytes: &[0; 4]
            }],
            None,
            &budget,
        )
        .is_err()
    );
    let big_meta: BTreeMap<String, String> = (0..=MAX_SAFETENSORS_METADATA_ENTRIES)
        .map(|i| (format!("k{i}"), String::new()))
        .collect();
    assert!(serialize_safetensors(&[], Some(&big_meta), &budget).is_err());
    let exact_meta: BTreeMap<String, String> = (0..MAX_SAFETENSORS_METADATA_ENTRIES)
        .map(|i| (format!("k{i}"), String::new()))
        .collect();
    let exact_meta_blob = serialize_safetensors(&[], Some(&exact_meta), &budget).unwrap();
    assert_eq!(
        SafeTensorsFile::from_bytes(&exact_meta_blob, &budget)
            .unwrap()
            .metadata()
            .len(),
        MAX_SAFETENSORS_METADATA_ENTRIES
    );

    // Deserialize > MAX_SAFETENSORS_METADATA_ENTRIES rejected.
    let big_meta_json = format!(
        r#"{{"__metadata__":{}}}"#,
        serde_json::to_string(&big_meta).unwrap()
    );
    assert!(SafeTensorsFile::from_bytes(&raw_st(&big_meta_json, &[]), &budget).is_err());

    let dummy = SafeTensorEntry {
        name: "x",
        dtype: TensorDType::U8,
        shape: &s0,
        bytes: &[],
    };
    let too_many = vec![dummy; MAX_SAFETENSORS_TENSORS + 1];
    assert!(serialize_safetensors(&too_many, None, &budget).is_err());

    // Malformed JSON visitor branches: non-object header, non-object metadata, dup fields, short/truncated, bad offsets.
    assert!(SafeTensorsFile::from_bytes(&[0; 7], &budget).is_err());
    assert!(
        SafeTensorsFile::from_bytes(&raw_st("[]", &[]), &budget)
            .unwrap_err()
            .to_string()
            .contains("start with '{'")
    );
    let mut bad_utf8 = 3u64.to_le_bytes().to_vec();
    bad_utf8.extend_from_slice(&[b'{', b'"', 0xFF]);
    assert!(matches!(
        SafeTensorsFile::from_bytes(&bad_utf8, &budget),
        Err(ImgError::MalformedContainer {
            offset: Some(10),
            ..
        })
    ));
    assert!(
        SafeTensorsFile::from_bytes(&raw_st(r#"{"__metadata__":[]}"#, &[]), &budget)
            .unwrap_err()
            .to_string()
            .contains("unique string keys")
    );
    assert!(
        SafeTensorsFile::from_bytes(&raw_st(r#"{"t":[]}"#, &[]), &budget)
            .unwrap_err()
            .to_string()
            .contains("tensor")
    );
    assert!(SafeTensorsFile::from_bytes(&blob, &exact_hdr).is_ok());
    assert!(SafeTensorsFile::from_bytes(&blob, &short_hdr).is_err());
    // Also test a 1-byte U8 followed by F32 so align(4)-rem(1)=3 != align/rem(4) and != align+rem(5).
    let pad1 = serialize_safetensors(
        &[
            SafeTensorEntry {
                name: "a",
                dtype: TensorDType::U8,
                shape: &s1,
                bytes: &[7],
            },
            SafeTensorEntry {
                name: "b",
                dtype: TensorDType::F32,
                shape: &s1,
                bytes: &f32_bytes,
            },
        ],
        None,
        &budget,
    )
    .unwrap();
    let sf_pad1 = SafeTensorsFile::from_bytes(&pad1, &budget).unwrap();
    assert_eq!(sf_pad1.tensor("b").unwrap().data_offsets(), [0, 4]);
    assert_eq!(sf_pad1.tensor("a").unwrap().data_offsets(), [4, 5]);
    assert!(
        SafeTensorsFile::from_bytes(
            &pad1,
            &ResourceBudget {
                max_live_bytes: 5,
                max_total_bytes: 5,
                ..budget.clone()
            }
        )
        .is_ok()
    );
    assert!(
        SafeTensorsFile::from_bytes(
            &pad1,
            &ResourceBudget {
                max_live_bytes: 4,
                max_total_bytes: 4,
                ..budget.clone()
            }
        )
        .is_err()
    );
    assert!(
        SafeTensorsFile::from_bytes(
            &raw_st(r#"{"__metadata__":{},"__metadata__":{}}"#, &[]),
            &budget
        )
        .is_err()
    );
    assert!(
        SafeTensorsFile::from_bytes(
            &raw_st(
                r#"{"t":{"dtype":"U8","shape":[1],"shape":[1],"data_offsets":[0,1]}}"#,
                &[0]
            ),
            &budget
        )
        .is_err()
    );
    assert!(
        SafeTensorsFile::from_bytes(
            &raw_st(
                r#"{"t":{"dtype":"U8","shape":[1],"data_offsets":[0,1],"data_offsets":[0,1]}}"#,
                &[0]
            ),
            &budget
        )
        .is_err()
    );
    assert!(
        SafeTensorsFile::from_bytes(
            &raw_st(
                r#"{"t":{"dtype":"U8","shape":[1],"data_offsets":[2,1]}}"#,
                &[0, 0]
            ),
            &budget
        )
        .is_err()
    );
    assert!(
        SafeTensorsFile::from_bytes(
            &raw_st(
                r#"{"t":{"dtype":"U8","shape":[1],"data_offsets":[0,2]}}"#,
                &[0, 0]
            ),
            &budget
        )
        .is_err()
    );
    assert!(
        SafeTensorsFile::from_bytes(
            &raw_st(
                r#"{"t":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#,
                &[]
            ),
            &budget
        )
        .is_err()
    );
    // Overlapping vs adjacent tensors (kills < vs <=).
    assert!(SafeTensorsFile::from_bytes(&raw_st(r#"{"a":{"dtype":"U8","shape":[2],"data_offsets":[0,2]},"b":{"dtype":"U8","shape":[2],"data_offsets":[1,3]}}"#, &[0; 3]), &budget).is_err());
    assert!(SafeTensorsFile::from_bytes(&raw_st(r#"{"a":{"dtype":"U8","shape":[2],"data_offsets":[0,2]},"b":{"dtype":"U8","shape":[2],"data_offsets":[2,4]}}"#, &[0; 4]), &budget).is_ok());
}

#[test]
fn tokenizer_align_provider_model_and_graph_validation_contracts() {
    let budget = ResourceBudget::default();

    // ClipTokenizerConfig & TokenizedBatch validation.
    let mut cfg = ClipTokenizerConfig::default();
    cfg.sot_token.clear();
    assert!(cfg.validate().is_err());
    let cfg = ClipTokenizerConfig {
        eot_token: "x".repeat(MAX_TOKEN_BYTES + 1),
        ..ClipTokenizerConfig::default()
    };
    assert!(cfg.validate().is_err());
    assert!(
        ClipTokenizerConfig::default()
            .with_unk_token(Some(String::new()))
            .validate()
            .is_err()
    );

    let tok = ClipBpeTokenizer::from_byte_level_merges(
        std::iter::empty::<(&str, &str)>(),
        ClipTokenizerConfig::default().with_context_length(8),
        &budget,
    )
    .unwrap();
    assert!(format!("{tok:?}").contains("ClipBpeTokenizer"));
    let batch = tok.encode("hi", &budget).unwrap();
    assert!(batch.row_ids(1).is_none());
    assert!(batch.row_mask(1).is_none());
    assert!(batch.eos_index(1).is_none());

    for bad in [
        TokenizedBatch {
            batch_size: 1,
            context_length: 0,
            input_ids: vec![],
            attention_mask: vec![],
            token_lengths: vec![1],
        },
        TokenizedBatch {
            batch_size: 2,
            context_length: 2,
            input_ids: vec![0; 4],
            attention_mask: vec![1; 4],
            token_lengths: vec![1],
        },
        TokenizedBatch {
            batch_size: 2,
            context_length: usize::MAX,
            input_ids: vec![],
            attention_mask: vec![],
            token_lengths: vec![1, 1],
        },
        TokenizedBatch {
            batch_size: 1,
            context_length: 2,
            input_ids: vec![0],
            attention_mask: vec![1, 1],
            token_lengths: vec![1],
        },
        TokenizedBatch {
            batch_size: 1,
            context_length: 2,
            input_ids: vec![0, 0],
            attention_mask: vec![1],
            token_lengths: vec![1],
        },
        TokenizedBatch {
            batch_size: 1,
            context_length: 2,
            input_ids: vec![0, 0],
            attention_mask: vec![1, 1],
            token_lengths: vec![0],
        },
        TokenizedBatch {
            batch_size: 1,
            context_length: 2,
            input_ids: vec![0, 0],
            attention_mask: vec![1, 1],
            token_lengths: vec![3],
        },
    ] {
        assert!(bad.validate().is_err());
    }
    let zero_len = TokenizedBatch {
        batch_size: 1,
        context_length: 2,
        input_ids: vec![0, 0],
        attention_mask: vec![0, 0],
        token_lengths: vec![0],
    };
    assert!(zero_len.eos_index(0).is_none());

    // NormRect, FaceLandmarks5, SimilarityTransform2D, SimilarityAlign.
    assert!(NormRect::from_xyxy_clamped(f32::NAN, 0.0, 1.0, 1.0).is_err());
    assert!(NormRect::new(f32::NAN, 0.0, 0.5, 0.5).is_err());
    assert!(NormRect::new(-0.1, 0.0, 0.5, 0.5).is_err());
    assert!(NormRect::new(0.8, 0.0, 0.5, 0.5).is_err());
    let nr = NormRect::new(0.25, 0.5, 0.5, 0.25).unwrap();
    assert_eq!(nr.as_array(), [0.25, 0.5, 0.5, 0.25]);
    assert_eq!(nr.area(), 0.125);
    assert_eq!(nr.to_pixel_rect(100, 200), [25.0, 100.0, 50.0, 50.0]);
    let mut bad_lm = ARCFACE_112_TEMPLATE;
    bad_lm.left_eye[0] = f32::NAN;
    assert!(bad_lm.validate().is_err());
    assert!(ARCFACE_112_TEMPLATE.to_pixels(0, 100).is_err());
    let mut huge_lm = ARCFACE_112_TEMPLATE;
    huge_lm.left_eye[0] = f32::MAX;
    assert!(huge_lm.to_pixels(10, 10).is_err());
    assert!(
        SimilarityTransform2D {
            scale: 0.0,
            cos_theta: 1.0,
            sin_theta: 0.0,
            tx: 0.0,
            ty: 0.0
        }
        .inverse()
        .is_err()
    );
    assert!(
        SimilarityTransform2D {
            scale: 1.0,
            cos_theta: 2.0,
            sin_theta: 0.0,
            tx: 0.0,
            ty: 0.0
        }
        .inverse()
        .is_err()
    );
    assert!(
        SimilarityTransform2D {
            scale: f64::MIN_POSITIVE,
            cos_theta: 1.0,
            sin_theta: 0.0,
            tx: f64::MAX,
            ty: 0.0
        }
        .inverse()
        .is_err()
    );
    let mut sa = SimilarityAlign::default();
    assert!(sa.validate().is_ok());
    sa.out_width = 0;
    assert!(sa.validate().is_err());
    sa.out_width = 112;
    sa.fill_rgba[0] = f32::INFINITY;
    assert!(sa.validate().is_err());

    // ProviderKind, ProviderPolicy, ExternalBackendRegistry, ProviderRejection Display.
    for k in [
        ProviderKind::Auto,
        ProviderKind::CpuScalar,
        ProviderKind::CpuSimd,
    ] {
        assert!(!k.as_str().is_empty());
    }
    let pol = ProviderPolicy::default().with_deterministic_parity(true);
    assert!(pol.deterministic_parity);
    let reg = ExternalBackendRegistry::default();
    assert!(reg.is_empty() && !reg.contains("nope"));
    assert!(format!("{reg:?}").contains("ExternalBackendRegistry"));
    for rej in [
        ProviderRejection::FeatureNotCompiled,
        ProviderRejection::UnsupportedTarget,
        ProviderRejection::NotRegistered,
        ProviderRejection::ProviderUnavailable,
        ProviderRejection::NoGpuCapabilities,
        ProviderRejection::SoftwareGpuDisallowed,
        ProviderRejection::LowPowerCpuPreferred,
        ProviderRejection::DeterministicParityRequired,
        ProviderRejection::SimdIsaUnavailable,
        ProviderRejection::InsufficientGpuLimits,
        ProviderRejection::ExceedsVramBudget {
            limit_bytes: 10,
            required_bytes: 20,
        },
        ProviderRejection::ExceedsMaxBufferBytes {
            limit_bytes: 10,
            required_bytes: 20,
        },
        ProviderRejection::InitFailed("boom".into()),
    ] {
        assert!(!rej.to_string().is_empty());
    }

    // TextEmbedderConfig & WeightStore & Conv2d/Pool2d/BatchNorm/VisionGraph validation.
    let mut ws = WeightStore::default();
    assert!(ws.is_empty() && ws.max_tensor_bytes() == 0);
    assert!(ws.source_sha256().is_none());
    assert!(ws.require("missing").is_err());
    assert!(TextEmbedderConfig::eos(0).resolve_hidden_dim(&ws).is_err());
    assert_eq!(
        TextEmbedderConfig::eos(4).resolve_hidden_dim(&ws).unwrap(),
        4
    );
    ws.insert(
        "proj",
        AiTensor::from_vec(TensorShape::new(vec![3, 2]).unwrap(), vec![0.0; 6]).unwrap(),
    )
    .unwrap();
    assert_eq!(ws.iter().count(), 1);
    assert!(
        TextEmbedderConfig {
            embedding_dim: 4,
            pooling: TextPooling::Eos,
            projection_weight: Some("proj".into())
        }
        .resolve_hidden_dim(&ws)
        .is_err()
    );
    assert_eq!(
        TextEmbedderConfig {
            embedding_dim: 3,
            pooling: TextPooling::Eos,
            projection_weight: Some("proj".into())
        }
        .resolve_hidden_dim(&ws)
        .unwrap(),
        2
    );

    assert!(
        Conv2dParams {
            stride: [0, 1],
            ..Default::default()
        }
        .validate()
        .is_err()
    );
    assert!(
        Conv2dParams {
            dilation: [1, 0],
            ..Default::default()
        }
        .validate()
        .is_err()
    );
    assert!(Conv2dParams::default().output_hw(2, 2, 5, 5).is_err());
    assert!(
        Pool2dParams {
            kernel: [0, 2],
            stride: [1, 1],
            padding: [0, 0]
        }
        .validate()
        .is_err()
    );
    assert!(
        Pool2dParams {
            kernel: [2, 2],
            stride: [0, 1],
            padding: [0, 0]
        }
        .validate()
        .is_err()
    );
    assert!(
        Pool2dParams {
            kernel: [2, 2],
            stride: [1, 1],
            padding: [2, 0]
        }
        .validate()
        .is_err()
    );
    assert!(
        Pool2dParams {
            kernel: [3, 3],
            stride: [1, 1],
            padding: [0, 0]
        }
        .output_hw(1, 1)
        .is_err()
    );

    assert!(
        fold_batch_norm(BatchNormStats {
            gamma: &[],
            beta: &[],
            running_mean: &[],
            running_var: &[],
            eps: 1e-5
        })
        .is_err()
    );
    assert!(
        fold_batch_norm(BatchNormStats {
            gamma: &[1.0],
            beta: &[],
            running_mean: &[0.0],
            running_var: &[1.0],
            eps: 1e-5
        })
        .is_err()
    );
    assert!(
        fold_batch_norm(BatchNormStats {
            gamma: &[1.0],
            beta: &[0.0],
            running_mean: &[0.0],
            running_var: &[-1.0],
            eps: 1e-5
        })
        .is_err()
    );
    assert!(
        fold_batch_norm(BatchNormStats {
            gamma: &[1.0],
            beta: &[0.0],
            running_mean: &[0.0],
            running_var: &[1.0],
            eps: 0.0
        })
        .is_err()
    );
    let w = AiTensor::from_vec(TensorShape::new(vec![1, 1, 1, 1]).unwrap(), vec![2.0]).unwrap();
    let bad_b = AiTensor::from_vec(TensorShape::new(vec![2]).unwrap(), vec![0.0, 0.0]).unwrap();
    assert!(
        fold_batch_norm_into_conv(
            &w,
            Some(&bad_b),
            BatchNormStats {
                gamma: &[1.0],
                beta: &[0.0],
                running_mean: &[0.0],
                running_var: &[1.0],
                eps: 1e-5
            },
            &budget
        )
        .is_err()
    );

    let mut g = VisionGraph::default();
    assert!(g.add_input("").is_err());
    let inp = g.add_input("x").unwrap();
    assert!(g.add_input("x").is_err());
    assert!(g.set_outputs(vec![]).is_err());
    assert!(g.set_outputs(vec![TensorId(99)]).is_err());
    g.set_outputs(vec![inp]).unwrap();
    assert_eq!(g.inputs(), &["x"]);
    assert!(g.nodes().is_empty());
    assert_eq!(g.outputs(), &[inp]);
    assert!(
        CpuVisionBackend::default()
            .with_max_workers(Some(0))
            .is_err()
    );
    assert!(
        CpuVisionBackend::default()
            .with_max_workers(Some(999))
            .is_ok()
    );
}
