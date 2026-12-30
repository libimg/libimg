//! SafeTensors parser/serializer, dtype oracle, `AiTensor`, and
//! `ModelManifest` boundary and adversarial tests.

use std::collections::BTreeMap;

use libimg_ai::{
    AiTensor, ColorEncoding, MAX_SAFETENSORS_HEADER_BYTES, MAX_TENSOR_RANK, ModelManifest,
    SafeTensorEntry, SafeTensorsFile, TensorDType, TensorShape, TensorSpec, WeightStore,
    bf16_to_f32, f16_to_f32, f32_to_bf16_bits, f32_to_f16_bits, serialize_safetensors, sha256_hex,
};
use libimg_core::{BudgetKind, ImgError, ResourceBudget, TransferFn};

fn raw_safetensors(header: &[u8], data: &[u8]) -> Vec<u8> {
    let mut buf = Vec::with_capacity(8 + header.len() + data.len());
    buf.extend_from_slice(&(header.len() as u64).to_le_bytes());
    buf.extend_from_slice(header);
    buf.extend_from_slice(data);
    buf
}

#[test]
fn f16_and_bf16_exhaustive_oracle_matches_half_crate() {
    for bits in 0u16..=u16::MAX {
        let got_f16 = f16_to_f32(bits);
        let exp_f16 = half::f16::from_bits(bits).to_f32();
        if exp_f16.is_nan() {
            assert!(got_f16.is_nan(), "f16 NaN mismatch at {bits:#06x}");
        } else {
            assert_eq!(
                got_f16.to_bits(),
                exp_f16.to_bits(),
                "f16 mismatch at {bits:#06x}"
            );
            assert_eq!(f32_to_f16_bits(got_f16), bits, "f16 roundtrip {bits:#06x}");
        }

        let got_bf16 = bf16_to_f32(bits);
        let exp_bf16 = half::bf16::from_bits(bits).to_f32();
        if exp_bf16.is_nan() {
            assert!(got_bf16.is_nan(), "bf16 NaN mismatch at {bits:#06x}");
        } else {
            assert_eq!(
                got_bf16.to_bits(),
                exp_bf16.to_bits(),
                "bf16 mismatch at {bits:#06x}"
            );
            assert_eq!(
                f32_to_bf16_bits(got_bf16),
                bits,
                "bf16 roundtrip {bits:#06x}"
            );
        }
    }

    // RTNE tie cases and NaN quieting (must never round a NaN into Inf).
    let samples = [
        0.0f32,
        -0.0,
        f32::from_bits(0x3f80_8000), // tie to even -> 0x3f80
        f32::from_bits(0x3f81_8000), // tie to even -> 0x3f82
        f32::from_bits(0x3f80_8001), // above tie -> 0x3f81
        f32::MAX,
        f32::MIN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::from_bits(1),
    ];
    for v in samples {
        assert_eq!(
            f32_to_bf16_bits(v),
            half::bf16::from_f32(v).to_bits(),
            "bf16 RTNE mismatch for {v:?} ({:#010x})",
            v.to_bits()
        );
    }
    for nan_bits in [0x7f80_0001u32, 0x7fff_ffff, 0xff80_0001, 0xffff_ffff] {
        let b = f32_to_bf16_bits(f32::from_bits(nan_bits));
        assert!(bf16_to_f32(b).is_nan(), "NaN lost for {nan_bits:#010x}");
    }
}

#[test]
fn tensor_shape_and_ai_tensor_invariants() {
    let scalar = TensorShape::new(vec![]).unwrap();
    assert_eq!(scalar.rank(), 0);
    assert_eq!(scalar.numel(), 1);
    assert!(!scalar.is_empty());
    assert_eq!(scalar.byte_len(TensorDType::F32).unwrap(), 4);

    let max_rank = TensorShape::new(vec![1; MAX_TENSOR_RANK]).unwrap();
    assert_eq!(max_rank.rank(), MAX_TENSOR_RANK);
    assert!(TensorShape::new(vec![1; MAX_TENSOR_RANK + 1]).is_err());

    let empty = TensorShape::new(vec![0, 4, 8]).unwrap();
    assert!(empty.is_empty());
    assert_eq!(empty.numel(), 0);

    assert!(matches!(
        TensorShape::from_u64_slice(&[u64::MAX, 2]),
        Err(ImgError::IntegerOverflow { .. })
    ));
    let bad_json = serde_json::from_str::<TensorShape>("[1,1,1,1,1,1,1,1,1]");
    assert!(bad_json.is_err());
    let ok_json = serde_json::to_string(&TensorShape::new(vec![1, 3, 8, 8]).unwrap()).unwrap();
    let rt: TensorShape = serde_json::from_str(&ok_json).unwrap();
    assert_eq!(rt.as_nchw("t").unwrap(), [1, 3, 8, 8]);
    assert!(rt.as_2d("t").is_err());
    assert!(rt.as_1d("t").is_err());

    let mut budget = ResourceBudget::strict();
    budget.max_chunk_bytes = 16;
    assert!(AiTensor::zeros_budgeted(TensorShape::new(vec![4]).unwrap(), &budget).is_ok());
    assert!(matches!(
        AiTensor::zeros_budgeted(TensorShape::new(vec![5]).unwrap(), &budget),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::ChunkBytes,
            ..
        })
    ));

    let t = AiTensor::from_vec(
        TensorShape::new(vec![2, 3]).unwrap(),
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    )
    .unwrap();
    assert!(t.is_all_finite());
    let r = t.reshape(TensorShape::new(vec![3, 2]).unwrap()).unwrap();
    assert_eq!(r.dims(), &[3, 2]);
    assert!(r.reshape(TensorShape::new(vec![5]).unwrap()).is_err());

    let nan_t =
        AiTensor::from_vec(TensorShape::new(vec![2]).unwrap(), vec![1.0, f32::NAN]).unwrap();
    assert!(!nan_t.is_all_finite());
    assert!(nan_t.check_finite("nan_t").is_err());

    assert_eq!(
        ColorEncoding::from_transfer_fn(TransferFn::Srgb).unwrap(),
        ColorEncoding::SrgbRgb
    );
    assert_eq!(
        ColorEncoding::from_transfer_fn(TransferFn::Linear).unwrap(),
        ColorEncoding::LinearRgb
    );
    assert!(matches!(
        ColorEncoding::from_transfer_fn(TransferFn::Pq),
        Err(ImgError::UnsupportedFeature { .. })
    ));
}

#[test]
fn safetensors_roundtrip_all_dtypes_alignment_and_manifest() {
    let budget = ResourceBudget::strict();
    let s_u8 = TensorShape::new(vec![1]).unwrap();
    let s_f32 = TensorShape::new(vec![2, 2]).unwrap();
    let s_f16 = TensorShape::new(vec![3]).unwrap();
    let s_bf16 = TensorShape::new(vec![2]).unwrap();
    let s_i8 = TensorShape::new(vec![4]).unwrap();
    let s_scalar = TensorShape::new(vec![]).unwrap();
    let s_empty = TensorShape::new(vec![0, 3]).unwrap();

    let u8_bytes = [200u8];
    let f32_vals = [1.5f32, -2.25, 0.0, 42.125];
    let f32_bytes: Vec<u8> = f32_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let f16_vals = [0.5f32, -3.0, 65504.0];
    let f16_bytes: Vec<u8> = f16_vals
        .iter()
        .flat_map(|&v| f32_to_f16_bits(v).to_le_bytes())
        .collect();
    let bf16_vals = [1.0f32, -12.5];
    let bf16_bytes: Vec<u8> = bf16_vals
        .iter()
        .flat_map(|&v| f32_to_bf16_bits(v).to_le_bytes())
        .collect();
    let i8_vals = [-128i8, -1, 0, 127];
    let i8_bytes: Vec<u8> = i8_vals.iter().map(|&v| v as u8).collect();
    let scalar_bytes = 7.5f32.to_le_bytes();

    let entries = [
        SafeTensorEntry {
            name: "a_u8",
            dtype: TensorDType::U8,
            shape: &s_u8,
            bytes: &u8_bytes,
        },
        SafeTensorEntry {
            name: "b_f32",
            dtype: TensorDType::F32,
            shape: &s_f32,
            bytes: &f32_bytes,
        },
        SafeTensorEntry {
            name: "c_f16",
            dtype: TensorDType::F16,
            shape: &s_f16,
            bytes: &f16_bytes,
        },
        SafeTensorEntry {
            name: "d_bf16",
            dtype: TensorDType::BF16,
            shape: &s_bf16,
            bytes: &bf16_bytes,
        },
        SafeTensorEntry {
            name: "e_i8",
            dtype: TensorDType::I8,
            shape: &s_i8,
            bytes: &i8_bytes,
        },
        SafeTensorEntry {
            name: "f_scalar",
            dtype: TensorDType::F32,
            shape: &s_scalar,
            bytes: &scalar_bytes,
        },
        SafeTensorEntry {
            name: "g_empty",
            dtype: TensorDType::F32,
            shape: &s_empty,
            bytes: &[],
        },
    ];
    let mut rev = entries;
    rev.reverse();

    let mut meta = BTreeMap::new();
    meta.insert("format".to_string(), "libimg-test".to_string());
    meta.insert("arch".to_string(), "synthetic".to_string());

    let buf = serialize_safetensors(&entries, Some(&meta), &budget).unwrap();
    let buf_rev = serialize_safetensors(&rev, Some(&meta), &budget).unwrap();
    assert_eq!(buf, buf_rev, "serialization must be deterministic");

    let digest = sha256_hex(&buf);
    let manifest = ModelManifest::new(
        "synth-v1",
        &digest,
        ColorEncoding::SrgbRgb,
        vec![TensorSpec::new(
            "input",
            TensorShape::new(vec![1, 3, 8, 8]).unwrap(),
            TensorDType::F32,
        )],
        vec![TensorSpec::new(
            "output",
            TensorShape::new(vec![1, 4]).unwrap(),
            TensorDType::F32,
        )],
    )
    .unwrap();
    let manifest_json = serde_json::to_string(&manifest).unwrap();
    let manifest_rt: ModelManifest = serde_json::from_str(&manifest_json).unwrap();
    assert_eq!(manifest, manifest_rt);

    // Copy into an 8-byte-aligned backing buffer to verify zero-copy `as_f32_slice`.
    let words = buf.len().div_ceil(8);
    let mut aligned_words = vec![0u64; words];
    let aligned_bytes = &mut bytemuck::cast_slice_mut::<u64, u8>(&mut aligned_words)[..buf.len()];
    aligned_bytes.copy_from_slice(&buf);

    let sf = SafeTensorsFile::from_bytes_verified(aligned_bytes, &manifest, &budget).unwrap();
    assert_eq!(sf.header_len() % 8, 0);
    assert_eq!(sf.len(), 7);
    assert_eq!(sf.metadata(), &meta);
    assert_eq!(sf.sha256_hex(), digest);
    // Payload is ordered by (Reverse(alignment), name): every span is both
    // dtype-aligned and strictly contiguous with zero padding gaps, while
    // header JSON keys remain sorted alphabetically by name.
    assert_eq!(sf.info("b_f32").unwrap().data_offsets, [0, 16]);
    assert_eq!(sf.info("f_scalar").unwrap().data_offsets, [16, 20]);
    assert_eq!(sf.info("g_empty").unwrap().data_offsets, [20, 20]);
    let mut spans: Vec<([usize; 2], usize, &str)> = sf
        .iter()
        .map(|v| {
            (
                sf.info(v.name()).unwrap().data_offsets,
                v.dtype().alignment(),
                v.name(),
            )
        })
        .collect();
    spans.sort_by_key(|&(off, _, name)| (off[0], off[1], name));
    let mut expected_cursor = 0usize;
    for ([begin, end], align, name) in spans {
        assert_eq!(begin, expected_cursor, "gap before tensor {name}");
        assert_eq!(begin % align, 0, "misaligned tensor {name}");
        expected_cursor = end;
    }
    assert_eq!(expected_cursor, buf.len() - 8 - sf.header_len());
    let header_str = core::str::from_utf8(&buf[8..8 + sf.header_len()]).unwrap();
    assert!(header_str.find("\"a_u8\"").unwrap() < header_str.find("\"b_f32\"").unwrap());

    let v_f32 = sf.tensor("b_f32").unwrap();
    if cfg!(target_endian = "little") {
        assert_eq!(v_f32.as_f32_slice(), Some(f32_vals.as_slice()));
    }
    assert_eq!(v_f32.to_f32_tensor(&budget).unwrap().as_slice(), &f32_vals);
    assert_eq!(sf.tensor("a_u8").unwrap().as_u8_slice(), Some(&[200u8][..]));
    assert_eq!(
        sf.tensor("a_u8")
            .unwrap()
            .to_f32_tensor(&budget)
            .unwrap()
            .as_slice(),
        &[200.0]
    );
    assert_eq!(
        sf.tensor("c_f16")
            .unwrap()
            .to_f32_tensor(&budget)
            .unwrap()
            .as_slice(),
        &f16_vals
    );
    assert_eq!(
        sf.tensor("d_bf16")
            .unwrap()
            .to_f32_tensor(&budget)
            .unwrap()
            .as_slice(),
        &bf16_vals
    );
    assert_eq!(
        sf.tensor("e_i8").unwrap().as_i8_slice(),
        Some(i8_vals.as_slice())
    );
    assert_eq!(
        sf.tensor("e_i8")
            .unwrap()
            .to_f32_tensor(&budget)
            .unwrap()
            .as_slice(),
        &[-128.0, -1.0, 0.0, 127.0]
    );
    assert_eq!(
        sf.tensor("e_i8")
            .unwrap()
            .to_f32_tensor_dequant(0.5, -1, &budget)
            .unwrap()
            .as_slice(),
        &[-63.5, 0.0, 0.5, 64.0]
    );
    assert!(
        sf.tensor("e_i8")
            .unwrap()
            .to_f32_tensor_dequant(1.0, i32::MIN, &budget)
            .is_ok()
    );
    assert!(
        sf.tensor("e_i8")
            .unwrap()
            .to_f32_tensor_dequant(f32::NAN, 0, &budget)
            .is_err()
    );
    assert!(
        sf.tensor("b_f32")
            .unwrap()
            .to_f32_tensor_dequant(1.0, 0, &budget)
            .is_err()
    );
    assert_eq!(
        sf.tensor("f_scalar")
            .unwrap()
            .to_f32_tensor(&budget)
            .unwrap()
            .as_slice(),
        &[7.5]
    );
    assert!(
        sf.tensor("g_empty")
            .unwrap()
            .to_f32_tensor(&budget)
            .unwrap()
            .as_slice()
            .is_empty()
    );
    assert!(sf.tensor("missing").is_err());

    // 1-byte-shifted backing slice: zero-copy `as_f32_slice` returns None,
    // while `to_f32_tensor` still decodes identically.
    let mut shifted_words = vec![0u64; (buf.len() + 1).div_ceil(8)];
    let shifted_all = bytemuck::cast_slice_mut::<u64, u8>(&mut shifted_words);
    shifted_all[1..1 + buf.len()].copy_from_slice(&buf);
    let sf_unaligned =
        SafeTensorsFile::from_bytes(&shifted_all[1..1 + buf.len()], &budget).unwrap();
    assert!(
        sf_unaligned
            .tensor("b_f32")
            .unwrap()
            .as_f32_slice()
            .is_none()
    );
    assert_eq!(
        sf_unaligned
            .tensor("b_f32")
            .unwrap()
            .to_f32_tensor(&budget)
            .unwrap()
            .as_slice(),
        &f32_vals
    );

    // 1-bit flip fails SHA-256 verification.
    let mut tampered = buf.clone();
    let last = tampered.len() - 1;
    tampered[last] ^= 1;
    assert!(SafeTensorsFile::from_bytes_verified(&tampered, &manifest, &budget).is_err());

    // Invalid manifest rejections.
    let inp = vec![TensorSpec::new("x", s_u8.clone(), TensorDType::F32)];
    let out = vec![TensorSpec::new("y", s_u8.clone(), TensorDType::F32)];
    assert!(
        ModelManifest::new(
            "  ",
            &digest,
            ColorEncoding::SrgbRgb,
            inp.clone(),
            out.clone()
        )
        .is_err()
    );
    assert!(
        ModelManifest::new(
            "m",
            "A".repeat(64),
            ColorEncoding::SrgbRgb,
            inp.clone(),
            out.clone()
        )
        .is_err()
    );
    assert!(
        ModelManifest::new("m", "abc", ColorEncoding::SrgbRgb, inp.clone(), out.clone()).is_err()
    );
    assert!(ModelManifest::new("m", &digest, ColorEncoding::SrgbRgb, vec![], out.clone()).is_err());
    assert!(
        ModelManifest::new(
            "m",
            &digest,
            ColorEncoding::SrgbRgb,
            vec![inp[0].clone(), inp[0].clone()],
            out,
        )
        .is_err()
    );
}

#[test]
fn safetensors_rejects_malformed_overlapping_misaligned_and_bombs() {
    let budget = ResourceBudget::strict();

    // Truncated length prefix & zero / huge header length.
    assert!(SafeTensorsFile::from_bytes(&[], &budget).is_err());
    assert!(SafeTensorsFile::from_bytes(&[0u8; 7], &budget).is_err());
    assert!(SafeTensorsFile::from_bytes(&0u64.to_le_bytes(), &budget).is_err());
    assert!(matches!(
        SafeTensorsFile::from_bytes(&u64::MAX.to_le_bytes(), &budget),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::MetadataBytes,
            ..
        })
    ));
    assert!(matches!(
        SafeTensorsFile::from_bytes(&(MAX_SAFETENSORS_HEADER_BYTES + 1).to_le_bytes(), &budget),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::MetadataBytes,
            ..
        })
    ));
    assert!(matches!(
        SafeTensorsFile::from_bytes(&(budget.max_metadata_bytes + 1).to_le_bytes(), &budget),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::MetadataBytes,
            ..
        })
    ));

    // Truncated inside header.
    let mut trunc = 16u64.to_le_bytes().to_vec();
    trunc.extend_from_slice(b"{}");
    assert!(SafeTensorsFile::from_bytes(&trunc, &budget).is_err());

    // Invalid UTF-8, leading non-brace, array, trailing garbage.
    assert!(SafeTensorsFile::from_bytes(&raw_safetensors(b"{\xff}", &[]), &budget).is_err());
    assert!(SafeTensorsFile::from_bytes(&raw_safetensors(b" {}", &[]), &budget).is_err());
    assert!(SafeTensorsFile::from_bytes(&raw_safetensors(b"[]", &[]), &budget).is_err());
    assert!(SafeTensorsFile::from_bytes(&raw_safetensors(b"{} {}", &[]), &budget).is_err());
    // Empty valid container is allowed.
    let empty_buf = raw_safetensors(b"{}  ", &[]);
    let empty = SafeTensorsFile::from_bytes(&empty_buf, &budget).unwrap();
    assert!(empty.is_empty());

    let bad_headers: &[(&[u8], usize)] = &[
        // Duplicate tensor key
        (br#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"a":{"dtype":"U8","shape":[1],"data_offsets":[1,2]}}"#, 2),
        // Duplicate __metadata__
        (br#"{"__metadata__":{},"__metadata__":{}}"#, 0),
        // Duplicate __metadata__ inner key
        (br#"{"__metadata__":{"k":"1","k":"2"}}"#, 0),
        // Non-string __metadata__ value
        (br#"{"__metadata__":{"k":123}}"#, 0),
        // Duplicate descriptor field
        (br#"{"a":{"dtype":"U8","dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#, 1),
        // Unknown descriptor field
        (br#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1],"extra":true}}"#, 1),
        // Missing field
        (br#"{"a":{"dtype":"U8","shape":[1]}}"#, 1),
        // Empty tensor name
        (br#"{"":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#, 1),
        // Rank > 8
        (br#"{"a":{"dtype":"U8","shape":[1,1,1,1,1,1,1,1,1],"data_offsets":[0,1]}}"#, 1),
        // Inverted offsets
        (br#"{"a":{"dtype":"U8","shape":[2],"data_offsets":[3,1]}}"#, 4),
        // OOB offset
        (br#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#, 7),
        // Span mismatch
        (br#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,4]}}"#, 8),
        // Misaligned F32, F16, BF16
        (br#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[2,6]}}"#, 8),
        (br#"{"a":{"dtype":"F16","shape":[1],"data_offsets":[1,3]}}"#, 4),
        (br#"{"a":{"dtype":"BF16","shape":[1],"data_offsets":[3,5]}}"#, 6),
        // Overlapping non-empty spans
        (br#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"b":{"dtype":"F32","shape":[2],"data_offsets":[4,12]}}"#, 12),
        // Identical overlapping spans
        (br#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"b":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#, 4),
        // Zero-length span strictly inside a non-empty span
        (br#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"b":{"dtype":"F32","shape":[0],"data_offsets":[4,4]}}"#, 8),
        // Negative dimension
        (br#"{"a":{"dtype":"U8","shape":[-1],"data_offsets":[0,0]}}"#, 0),
        // Wrong data_offsets length
        (br#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1,2]}}"#, 2),
    ];
    for (hdr, dlen) in bad_headers {
        let data = vec![0u8; *dlen];
        let raw = raw_safetensors(hdr, &data);
        let res = SafeTensorsFile::from_bytes(&raw, &budget);
        assert!(
            res.is_err(),
            "expected rejection for header {}",
            String::from_utf8_lossy(hdr)
        );
    }

    // Unsupported dtypes return UnsupportedFeature.
    for dt in ["F64", "I64", "BOOL", "F8_E4M3"] {
        let hdr = format!(r#"{{"a":{{"dtype":"{dt}","shape":[0],"data_offsets":[0,0]}}}}"#);
        assert!(matches!(
            SafeTensorsFile::from_bytes(&raw_safetensors(hdr.as_bytes(), &[]), &budget),
            Err(ImgError::UnsupportedFeature { .. })
        ));
    }

    // Shape overflow bomb.
    let ovf = raw_safetensors(
        br#"{"a":{"dtype":"U8","shape":[18446744073709551615,2],"data_offsets":[0,0]}}"#,
        &[],
    );
    assert!(matches!(
        SafeTensorsFile::from_bytes(&ovf, &budget),
        Err(ImgError::IntegerOverflow { .. })
    ));

    // Declared tensor size bomb exceeding max_chunk_bytes.
    let bomb = raw_safetensors(
        br#"{"a":{"dtype":"F32","shape":[100000000],"data_offsets":[0,400000000]}}"#,
        &[],
    );
    assert!(matches!(
        SafeTensorsFile::from_bytes(&bomb, &budget),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::ChunkBytes,
            ..
        })
    ));

    // U8 -> F32 (4x) and F16 -> F32 (2x) expansion bombs.
    let mut tight = ResourceBudget::strict();
    tight.max_chunk_bytes = 32;
    let u8_buf = raw_safetensors(
        br#"{"a":{"dtype":"U8","shape":[16],"data_offsets":[0,16]}}"#,
        &[1u8; 16],
    );
    let sf_u8 = SafeTensorsFile::from_bytes(&u8_buf, &tight).unwrap();
    assert!(matches!(
        sf_u8.tensor("a").unwrap().to_f32_tensor(&tight),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::ChunkBytes,
            ..
        })
    ));

    let f16_buf = raw_safetensors(
        br#"{"a":{"dtype":"F16","shape":[12],"data_offsets":[0,24]}}"#,
        &[0u8; 24],
    );
    let sf_f16 = SafeTensorsFile::from_bytes(&f16_buf, &tight).unwrap();
    assert!(matches!(
        sf_f16.tensor("a").unwrap().to_f32_tensor(&tight),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::ChunkBytes,
            ..
        })
    ));

    // max_bytes_read and max_total_bytes enforcement.
    let mut read_tight = ResourceBudget::strict();
    read_tight.max_bytes_read = 16;
    assert!(matches!(
        SafeTensorsFile::from_bytes(&u8_buf, &read_tight),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::BytesRead,
            ..
        })
    ));

    let two = raw_safetensors(
        br#"{"a":{"dtype":"F32","shape":[4],"data_offsets":[0,16]},"b":{"dtype":"F32","shape":[4],"data_offsets":[16,32]}}"#,
        &[0u8; 32],
    );
    let mut total_tight = ResourceBudget::strict();
    total_tight.max_live_bytes = 24;
    total_tight.max_total_bytes = 24;
    assert!(matches!(
        SafeTensorsFile::from_bytes(&two, &total_tight),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::TotalBytes,
            ..
        })
    ));

    // WeightStore cumulative live-bytes & NaN weight rejection.
    let mut live_tight = ResourceBudget::strict();
    live_tight.max_live_bytes = 24;
    live_tight.max_total_bytes = 64;
    let sf_two = SafeTensorsFile::from_bytes(&two, &live_tight).unwrap();
    assert!(matches!(
        WeightStore::from_safetensors(&sf_two, &live_tight),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::LiveBytes,
            ..
        })
    ));

    let nan_buf = raw_safetensors(
        br#"{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
        &f32::NAN.to_le_bytes(),
    );
    let sf_nan = SafeTensorsFile::from_bytes(&nan_buf, &budget).unwrap();
    assert!(WeightStore::from_safetensors(&sf_nan, &budget).is_err());

    // Serializer rejects reserved `__metadata__` and duplicate names.
    let s1 = TensorShape::new(vec![1]).unwrap();
    let e_bad = SafeTensorEntry {
        name: "__metadata__",
        dtype: TensorDType::U8,
        shape: &s1,
        bytes: &[0],
    };
    assert!(serialize_safetensors(&[e_bad], None, &budget).is_err());
    let e_ok = SafeTensorEntry {
        name: "x",
        dtype: TensorDType::U8,
        shape: &s1,
        bytes: &[0],
    };
    assert!(serialize_safetensors(&[e_ok, e_ok], None, &budget).is_err());

    // P2-1: zero-terminated intermediate overflow fails closed; leading-zero
    // shapes return numel() == 0 without overflowing.
    assert!(TensorShape::new(vec![usize::MAX, 2, 0]).is_err());
    assert!(TensorShape::from_u64_slice(&[usize::MAX as u64, 2, 0]).is_err());
    if cfg!(target_pointer_width = "32") {
        assert!(TensorShape::from_u64_slice(&[100_000, 100_000, 0]).is_err());
    }
    let lead_zero = TensorShape::new(vec![0, usize::MAX, 2]).unwrap();
    assert_eq!(lead_zero.numel(), 0);
    assert!(lead_zero.is_empty());

    // P2-2: mixed-dtype "a" (U8, [1]) + "b" (F32, [1]) packs contiguously with
    // zero padding gaps (b=[0,4), a=[4,5)) while keeping header sorted by name.
    let mixed = serialize_safetensors(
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
                bytes: &1.5f32.to_le_bytes(),
            },
        ],
        None,
        &budget,
    )
    .unwrap();
    let sf_mixed = SafeTensorsFile::from_bytes(&mixed, &budget).unwrap();
    assert_eq!(sf_mixed.info("b").unwrap().data_offsets, [0, 4]);
    assert_eq!(sf_mixed.info("a").unwrap().data_offsets, [4, 5]);
    assert_eq!(mixed.len() - 8 - sf_mixed.header_len(), 5);
    let mixed_hdr = core::str::from_utf8(&mixed[8..8 + sf_mixed.header_len()]).unwrap();
    assert!(mixed_hdr.find("\"a\"").unwrap() < mixed_hdr.find("\"b\"").unwrap());

    // P3-2a: TensorInfo::byte_len saturates on manually inverted pub offsets.
    let mut inv_info = sf_mixed.info("b").unwrap().clone();
    inv_info.data_offsets = [8, 4];
    assert_eq!(inv_info.byte_len(), 0);

    // P3-2b: serialize_safetensors enforces max_metadata_bytes during encoding
    // (including JSON-escaped expansion) without allocating an unbounded header.
    let tight_meta_budget = ResourceBudget {
        max_metadata_bytes: 64,
        ..ResourceBudget::default()
    };
    let mut big_meta = BTreeMap::new();
    big_meta.insert("k".to_string(), "\"".repeat(40));
    assert!(serialize_safetensors(&[], Some(&big_meta), &tight_meta_budget).is_err());
}
