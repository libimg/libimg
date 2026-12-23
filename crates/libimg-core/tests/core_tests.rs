use libimg_core::{
    AlphaMode, BitDepth, BudgetKind, BudgetTracker, CfaPattern, ChannelLayout, Cicp, CodecInfo,
    CodecOrigin, CodecRegistry, ColorInfo, DecodeCapabilities, FormatProbe, ImageSpec, ImgError,
    OpDescriptor, OpParameterKind, OpParameterSchema, OpRegistry, PixelFormat, Primaries,
    ResourceBudget, SampleType, SeekTier, TileGridSpec, TransferFn, WASM32_MAX_BYTES,
    WASM32_MAX_LIVE_BYTES,
};

#[test]
fn dimension_and_stride_overflow_rejected() {
    // u32::MAX x u32::MAX fits in u64 (1.84e19), so pixel_count succeeds in u64,
    // but multiplying by 4 bytes/px overflows u64 in buffer_bytes_u64()!
    let spec = ImageSpec::new(u32::MAX, u32::MAX, PixelFormat::RGBA8).unwrap();
    let pixels = spec.pixel_count().unwrap();
    assert_eq!(pixels, u64::from(u32::MAX) * u64::from(u32::MAX));

    let err = spec.buffer_bytes_u64().unwrap_err();
    assert!(matches!(err, ImgError::IntegerOverflow { .. }));
    assert_eq!(err.code(), "INTEGER_OVERFLOW");

    // 32-bit-like overflow check for row_bytes on a huge width with F32 RGBA (16 B/px)
    let huge_row = ImageSpec::new(u32::MAX, 1, PixelFormat::RGBA_F32).unwrap();
    let row_u64 = u64::from(u32::MAX) * 16;
    assert_eq!(row_u64, 68_719_476_720);
    // On 64-bit, row_bytes fits in usize, whereas buffer_bytes with height=u32::MAX overflows u64.
    assert!(huge_row.row_bytes().is_ok());
    let huge_grid = ImageSpec {
        width: u32::MAX,
        height: u32::MAX,
        ..huge_row
    };
    assert!(matches!(
        huge_grid.buffer_bytes(),
        Err(ImgError::IntegerOverflow { .. })
    ));
}

#[test]
fn header_bomb_65535_x_65535_rejected_by_default_budget() {
    let budget = ResourceBudget::default();
    assert!(budget.validate().is_ok());

    let spec = ImageSpec::new(65_535, 65_535, PixelFormat::RGBA8).unwrap();
    let err = budget.check_spec(&spec).unwrap_err();
    assert!(matches!(
        err,
        ImgError::BudgetExceeded {
            kind: BudgetKind::Pixels,
            ..
        }
    ));
    assert_eq!(err.kind(), Some(BudgetKind::Pixels));
    assert_eq!(err.observed(), Some(65_535 * 65_535));

    // Extreme aspect ratio strip: 1 x 100_000_000 (B2)
    let strip_err = budget.check_dimensions(1, 100_000_000).unwrap_err();
    assert!(matches!(
        strip_err,
        ImgError::BudgetExceeded {
            kind: BudgetKind::Height,
            ..
        }
    ));

    // Valid 60.22 MP canonical sensor (9504 x 6336) RGBA16 passes default budget
    let canonical = ImageSpec::new(9504, 6336, PixelFormat::RGBA16).unwrap();
    assert_eq!(budget.check_spec(&canonical).unwrap(), 60_217_344);
}

#[test]
fn decompression_ratio_and_structural_bombs_rejected() {
    let budget = ResourceBudget::strict();

    // B1: 1 KiB compressed payload claiming 50 MiB uncompressed (51,200:1 > 100:1)
    let ratio_err = budget
        .check_decompressed_ratio(1024, 50 * 1024 * 1024)
        .unwrap_err();
    assert_eq!(ratio_err.kind(), Some(BudgetKind::DecompressedRatio));

    // Zero compressed bytes claiming non-zero output
    let zero_err = budget.check_decompressed_ratio(0, 1).unwrap_err();
    assert_eq!(zero_err.kind(), Some(BudgetKind::DecompressedRatio));

    // Within ratio limit passes
    assert!(budget.check_decompressed_ratio(1024, 100 * 1024).is_ok());

    // B3 progressive scan bomb, B4 IFD entries, B6 frame count, B7 depth
    assert_eq!(
        budget.check_scans(500).unwrap_err().kind(),
        Some(BudgetKind::Scans)
    );
    assert_eq!(
        budget.check_ifd_entries(10_000).unwrap_err().kind(),
        Some(BudgetKind::IfdEntries)
    );
    assert_eq!(
        budget.check_frames(100_000).unwrap_err().kind(),
        Some(BudgetKind::Frames)
    );
    assert_eq!(
        budget.check_depth(128).unwrap_err().kind(),
        Some(BudgetKind::RecursionDepth)
    );
    assert_eq!(
        budget
            .check_chunk_bytes(100 * 1024 * 1024)
            .unwrap_err()
            .kind(),
        Some(BudgetKind::ChunkBytes)
    );
}

#[test]
fn wasm32_budget_clamp_enforced_below_4gib() {
    let huge = ResourceBudget {
        max_live_bytes: 16 * 1024 * 1024 * 1024,
        max_total_bytes: 32 * 1024 * 1024 * 1024,
        max_chunk_bytes: 1024 * 1024 * 1024,
        max_bytes_read: 16 * 1024 * 1024 * 1024,
        ..ResourceBudget::default()
    };
    let clamped = huge.clamped_for_wasm32();
    let four_gib = 4 * 1024 * 1024 * 1024;
    assert!(clamped.max_live_bytes < four_gib);
    assert!(clamped.max_total_bytes < four_gib);
    assert_eq!(clamped.max_live_bytes, WASM32_MAX_LIVE_BYTES);
    assert_eq!(clamped.max_total_bytes, WASM32_MAX_BYTES);
    assert!(clamped.validate().is_ok());
}

#[test]
fn budget_tracker_enforces_live_and_total_watermarks() {
    let budget = ResourceBudget {
        max_live_bytes: 1000,
        max_total_bytes: 1500,
        ..ResourceBudget::strict()
    };
    let tracker = BudgetTracker::new(budget);

    tracker.try_alloc(600).unwrap();
    assert_eq!(tracker.live_bytes(), 600);
    assert_eq!(tracker.total_bytes(), 600);

    // Exceeds live (600 + 500 > 1000), must roll back total_bytes to 600
    let live_err = tracker.try_alloc(500).unwrap_err();
    assert_eq!(live_err.kind(), Some(BudgetKind::LiveBytes));
    assert_eq!(tracker.total_bytes(), 600);

    tracker.free(400);
    assert_eq!(tracker.live_bytes(), 200);

    // Live fits (200 + 500 = 700 <= 1000), total fits (600 + 500 = 1100 <= 1500)
    tracker.try_alloc(500).unwrap();
    assert_eq!(tracker.peak_live_bytes(), 700);

    // Now total churn exceeds 1500 (1100 + 500 = 1600 > 1500) even after free
    tracker.free(700);
    let total_err = tracker.try_alloc(500).unwrap_err();
    assert_eq!(total_err.kind(), Some(BudgetKind::TotalBytes));
}

#[test]
fn pixel_format_color_and_tile_grid_validation() {
    let cfa = PixelFormat::new(
        ChannelLayout::Cfa {
            pattern: CfaPattern::Rggb,
        },
        SampleType::U16,
        BitDepth::B14,
        true,
    )
    .unwrap();
    assert_eq!(cfa.channel_count(), 1);
    assert_eq!(cfa.bytes_per_pixel().unwrap(), 2);

    // 16-bit depth inside U8 container must fail
    assert!(PixelFormat::new(ChannelLayout::Rgba, SampleType::U8, BitDepth::B16, false).is_err());
    assert!(ChannelLayout::custom(0).is_err());

    let color = ColorInfo::from_cicp(Cicp::REC2020_PQ, AlphaMode::Premultiplied);
    assert_eq!(color.primaries, Primaries::Rec2020);
    assert_eq!(color.transfer, TransferFn::Pq);

    let grid = TileGridSpec::default();
    assert_eq!(grid.grid_dims(9504, 6336).unwrap(), (149, 99));
    assert_eq!(grid.tile_count(9504, 6336).unwrap(), 14_751);
    assert!(TileGridSpec::new(0, 64).is_err());
}

#[test]
fn codec_and_op_registries_runtime_extensible_and_json_schema() {
    let mut codecs = CodecRegistry::new();
    let png_probe = FormatProbe::new(
        "png",
        "image/png",
        vec!["png".to_owned()],
        0,
        vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A],
        None,
    )
    .unwrap();

    let caps = DecodeCapabilities {
        seek_tier: SeekTier::TierATile2D,
        supports_roi: true,
        supports_streaming: true,
        max_bit_depth: 16,
        ..DecodeCapabilities::default()
    }
    .with_normalized_tile_grid(1, 1);
    // 1x1 normalizes to None!
    assert_eq!(caps.tile_grid, None);

    codecs
        .register(CodecInfo {
            id: "png-builtin".to_owned(),
            display_name: "PNG".to_owned(),
            probe: png_probe,
            capabilities: caps,
            can_decode: true,
            can_encode: true,
            priority: 100,
            origin: CodecOrigin::Builtin,
        })
        .unwrap();

    let hits = codecs.probe_bytes(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 0x00]);
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].id, "png-builtin");
    assert!(codecs.probe_bytes(&[0x89, b'P']).is_empty());
    assert_eq!(codecs.find_by_extension(".PNG").len(), 1);

    let mut ops = OpRegistry::new();
    ops.register(OpDescriptor {
        id: "exposure".to_owned(),
        category: "tone".to_owned(),
        description: "Linear exposure gain in EV stops".to_owned(),
        parameters: vec![OpParameterSchema {
            name: "ev".to_owned(),
            description: "Exposure stops".to_owned(),
            required: true,
            kind: OpParameterKind::Float {
                min: -12.0,
                max: 12.0,
                default: 0.0,
            },
        }],
        halo_radius: 0,
        is_fusible: true,
        supports_sparse_mask: true,
        origin: CodecOrigin::Builtin,
    })
    .unwrap();

    let schema = ops.to_json_schema();
    assert_eq!(
        schema["$schema"],
        "https://json-schema.org/draft/2020-12/schema"
    );
    assert_eq!(schema["properties"]["exposure"]["x-libimg-fusible"], true);
}

#[test]
fn zero_dimensions_and_zero_frames_rejected() {
    assert!(matches!(
        ImageSpec::new(0, 64, PixelFormat::RGBA8),
        Err(ImgError::MalformedContainer { .. })
    ));
    assert!(matches!(
        ImageSpec::new(64, 0, PixelFormat::RGBA8),
        Err(ImgError::MalformedContainer { .. })
    ));

    let budget = ResourceBudget::default();
    assert!(matches!(
        budget.check_dimensions(0, 64),
        Err(ImgError::MalformedContainer { .. })
    ));
    assert!(matches!(
        budget.check_dimensions(64, 0),
        Err(ImgError::MalformedContainer { .. })
    ));
    assert!(matches!(
        budget.check_frames(0),
        Err(ImgError::MalformedContainer { .. })
    ));

    let mut zero_frame_spec = ImageSpec::new(16, 16, PixelFormat::RGBA8).unwrap();
    zero_frame_spec.frame_count = 0;
    assert!(matches!(
        budget.check_spec(&zero_frame_spec),
        Err(ImgError::MalformedContainer { .. })
    ));
}

#[test]
fn bit_depth_and_pixel_format_deserialize_rejects_invalid() {
    assert!(serde_json::from_str::<BitDepth>("0").is_err());
    assert!(serde_json::from_str::<BitDepth>("33").is_err());
    assert!(serde_json::from_str::<BitDepth>("255").is_err());
    assert_eq!(
        serde_json::from_str::<BitDepth>("12").unwrap(),
        BitDepth::B12
    );

    // Invalid U8 container with 16-bit depth must fail JSON deserialization
    let bad_fmt_json = r#"{"layout":"rgba","sample_type":"u8","bit_depth":16,"is_planar":false}"#;
    assert!(serde_json::from_str::<PixelFormat>(bad_fmt_json).is_err());

    // Even if mutated in Rust, check_spec/bytes_per_pixel reject it
    let mut bad_fmt = PixelFormat::RGBA8;
    bad_fmt.bit_depth = BitDepth::B16;
    assert!(bad_fmt.bytes_per_pixel().is_err());
}

#[test]
fn codec_and_op_registry_reject_empty_magic_and_duplicate_params() {
    let mut codecs = CodecRegistry::new();
    let empty_magic_probe = FormatProbe {
        format_id: "evil".to_owned(),
        mime_type: "image/x-evil".to_owned(),
        extensions: vec!["evil".to_owned()],
        magic_offset: 0,
        magic_bytes: Vec::new(),
        magic_mask: None,
    };
    assert!(!empty_magic_probe.matches(&[1, 2, 3, 4]));
    assert!(!empty_magic_probe.matches(&[]));

    let bad_codec = CodecInfo {
        id: "evil".to_owned(),
        display_name: "Evil".to_owned(),
        probe: empty_magic_probe,
        capabilities: DecodeCapabilities::default(),
        can_decode: true,
        can_encode: false,
        priority: 999,
        origin: CodecOrigin::DataConfig,
    };
    assert!(codecs.register(bad_codec.clone()).is_err());
    assert!(codecs.register_or_replace(bad_codec).is_err());

    let mut ops = OpRegistry::new();
    let dup_op = OpDescriptor {
        id: "dup_param_op".to_owned(),
        category: "test".to_owned(),
        description: "Duplicate parameter test".to_owned(),
        parameters: vec![
            OpParameterSchema {
                name: "gain".to_owned(),
                description: "first".to_owned(),
                required: true,
                kind: OpParameterKind::Float {
                    min: 0.0,
                    max: 2.0,
                    default: 1.0,
                },
            },
            OpParameterSchema {
                name: "gain".to_owned(),
                description: "duplicate".to_owned(),
                required: true,
                kind: OpParameterKind::Float {
                    min: 0.0,
                    max: 2.0,
                    default: 1.0,
                },
            },
        ],
        halo_radius: 0,
        is_fusible: false,
        supports_sparse_mask: false,
        origin: CodecOrigin::Builtin,
    };
    assert!(ops.register(dup_op.clone()).is_err());
    assert!(ops.register_or_replace(dup_op).is_err());
}
