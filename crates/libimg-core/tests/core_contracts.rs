#![forbid(unsafe_code)]

//! Behavioral contract and boundary tests for `libimg-core` covering
//! `budget`, `error`, `registry`, `spec`, `metadata`, and `sidecar`.

use std::io;
use std::sync::Arc;

use libimg_core::budget::WASM32_MAX_CHUNK_BYTES;
use libimg_core::{
    AlphaMode, BitDepth, BudgetKind, BudgetTracker, CANONICAL_TILE_EDGE, CfaPattern, ChannelLayout,
    Cicp, CodecInfo, CodecOrigin, CodecRegistry, ColorInfo, DecodeCapabilities, ErrorContext,
    FormatProbe, ImageSpec, ImgError, IoErrorKind, OpDescriptor, OpParameterKind,
    OpParameterSchema, OpRegistry, Orientation, PixelFormat, Primaries, ResourceBudget, SampleType,
    SeekTier, TileGridSpec, TransferFn, WASM32_MAX_BYTES, WASM32_MAX_LIVE_BYTES,
};
use serde_json::json;

fn assert_budget_err<T: std::fmt::Debug>(
    res: Result<T, ImgError>,
    kind: BudgetKind,
    limit: u64,
    observed: u64,
) {
    let err = res.expect_err("expected BudgetExceeded");
    assert_eq!(
        err,
        ImgError::BudgetExceeded {
            kind,
            limit,
            observed,
            offset: None,
            detail: None,
        }
    );
}

#[test]
fn budget_constants_default_strict_and_wasm32_clamp() {
    assert_eq!(WASM32_MAX_BYTES, 3_221_225_472);
    assert_eq!(WASM32_MAX_LIVE_BYTES, 2_147_483_648);
    assert_eq!(WASM32_MAX_CHUNK_BYTES, 268_435_456);

    let d = ResourceBudget::default();
    assert_eq!(d.max_width, 65_536);
    assert_eq!(d.max_height, 65_536);
    assert_eq!(d.max_pixels, 268_435_456);
    assert_eq!(d.max_live_bytes, 2_147_483_648);
    #[cfg(not(target_arch = "wasm32"))]
    assert_eq!(d.max_total_bytes, 4_294_967_296);
    assert_eq!(d.max_wall_ms, 30_000);
    assert_eq!(d.max_frames, 10_000);
    assert_eq!(d.max_ifd_entries, 2_048);
    assert_eq!(d.max_scans, 64);
    assert_eq!(d.max_decompressed_ratio, 256);
    assert_eq!(d.max_chunk_bytes, 268_435_456);
    assert_eq!(d.max_recursion_depth, 64);
    assert_eq!(d.max_bytes_read, 2_147_483_648);
    assert_eq!(d.max_range_requests, 10_000);
    assert_eq!(d.max_metadata_bytes, 16_777_216);
    assert_eq!(d.max_tile_count, 1_048_576);
    d.validate().unwrap();

    let s = ResourceBudget::strict();
    assert_eq!(s.max_width, 16_384);
    assert_eq!(s.max_height, 16_384);
    assert_eq!(s.max_pixels, 67_108_864);
    assert_eq!(s.max_live_bytes, 268_435_456);
    assert_eq!(s.max_total_bytes, 536_870_912);
    assert_eq!(s.max_wall_ms, 5_000);
    assert_eq!(s.max_frames, 1_024);
    assert_eq!(s.max_ifd_entries, 1_024);
    assert_eq!(s.max_scans, 16);
    assert_eq!(s.max_decompressed_ratio, 100);
    assert_eq!(s.max_chunk_bytes, 33_554_432);
    assert_eq!(s.max_recursion_depth, 32);
    assert_eq!(s.max_bytes_read, 268_435_456);
    assert_eq!(s.max_range_requests, 1_024);
    assert_eq!(s.max_metadata_bytes, 4_194_304);
    assert_eq!(s.max_tile_count, 65_536);
    s.validate().unwrap();

    let huge = ResourceBudget {
        max_live_bytes: 10_000_000_000,
        max_total_bytes: 20_000_000_000,
        max_chunk_bytes: 5_000_000_000,
        max_bytes_read: 9_000_000_000,
        ..s.clone()
    }
    .clamped_for_wasm32();
    assert_eq!(huge.max_live_bytes, WASM32_MAX_LIVE_BYTES);
    assert_eq!(huge.max_total_bytes, WASM32_MAX_BYTES);
    assert_eq!(huge.max_chunk_bytes, WASM32_MAX_CHUNK_BYTES);
    assert_eq!(huge.max_bytes_read, WASM32_MAX_BYTES);
    assert_eq!(huge.max_width, 16_384);

    // Inverted live > total clamps live down to total; live < total stays untouched.
    let inv = ResourceBudget {
        max_live_bytes: 1_000,
        max_total_bytes: 500,
        ..s.clone()
    }
    .clamped_for_wasm32();
    assert_eq!(inv.max_live_bytes, 500);
    assert_eq!(inv.max_total_bytes, 500);

    let below = ResourceBudget {
        max_live_bytes: 400,
        max_total_bytes: 500,
        max_chunk_bytes: 128,
        max_bytes_read: 700,
        ..s
    }
    .clamped_for_wasm32();
    assert_eq!(below.max_live_bytes, 400);
    assert_eq!(below.max_total_bytes, 500);
    assert_eq!(below.max_chunk_bytes, 128);
    assert_eq!(below.max_bytes_read, 700);
}

#[test]
fn budget_validate_rejects_every_zero_field_and_inverted_caps() {
    let mutators: [fn(&mut ResourceBudget); 16] = [
        |b| b.max_width = 0,
        |b| b.max_height = 0,
        |b| b.max_pixels = 0,
        |b| b.max_live_bytes = 0,
        |b| b.max_total_bytes = 0,
        |b| b.max_wall_ms = 0,
        |b| b.max_frames = 0,
        |b| b.max_ifd_entries = 0,
        |b| b.max_scans = 0,
        |b| b.max_decompressed_ratio = 0,
        |b| b.max_chunk_bytes = 0,
        |b| b.max_recursion_depth = 0,
        |b| b.max_bytes_read = 0,
        |b| b.max_range_requests = 0,
        |b| b.max_metadata_bytes = 0,
        |b| b.max_tile_count = 0,
    ];
    for (idx, mutate) in mutators.into_iter().enumerate() {
        let mut b = ResourceBudget::strict();
        mutate(&mut b);
        assert!(
            matches!(b.validate(), Err(ImgError::MalformedContainer { .. })),
            "zero field index {idx} must fail validate()"
        );
    }

    let mut eq = ResourceBudget::strict();
    eq.max_live_bytes = 100;
    eq.max_total_bytes = 100;
    eq.validate().unwrap();

    eq.max_live_bytes = 101;
    let err = eq.validate().unwrap_err();
    assert_eq!(err.limit(), Some(100));
    assert_eq!(err.observed(), Some(101));
}

#[test]
fn budget_check_methods_exact_boundaries() {
    let b = ResourceBudget {
        max_width: 10,
        max_height: 8,
        max_pixels: 30,
        max_live_bytes: 100,
        max_total_bytes: 200,
        max_wall_ms: 50,
        max_frames: 5,
        max_ifd_entries: 7,
        max_scans: 4,
        max_decompressed_ratio: 4,
        max_chunk_bytes: 60,
        max_recursion_depth: 6,
        max_bytes_read: 80,
        max_range_requests: 9,
        max_metadata_bytes: 12,
        max_tile_count: 3,
    };

    // Dimensions: zero axes, exact width/height/pixels, and +1 failures.
    assert!(matches!(
        b.check_dimensions(0, 4),
        Err(ImgError::MalformedContainer { .. })
    ));
    assert!(matches!(
        b.check_dimensions(4, 0),
        Err(ImgError::MalformedContainer { .. })
    ));
    assert!(matches!(
        b.check_dimensions(0, 0),
        Err(ImgError::MalformedContainer { .. })
    ));
    assert_eq!(b.check_dimensions(10, 3).unwrap(), 30);
    assert_eq!(b.check_dimensions(3, 8).unwrap(), 24);
    assert_budget_err(b.check_dimensions(11, 1), BudgetKind::Width, 10, 11);
    assert_budget_err(b.check_dimensions(1, 9), BudgetKind::Height, 8, 9);
    assert_budget_err(b.check_dimensions(8, 4), BudgetKind::Pixels, 30, 32);

    // Alloc bytes: live and total (including unvalidated live > total).
    b.check_alloc_bytes(99).unwrap();
    b.check_alloc_bytes(100).unwrap();
    assert_budget_err(b.check_alloc_bytes(101), BudgetKind::LiveBytes, 100, 101);
    let inv = ResourceBudget {
        max_live_bytes: 150,
        max_total_bytes: 50,
        ..b.clone()
    };
    inv.check_alloc_bytes(50).unwrap();
    assert_budget_err(inv.check_alloc_bytes(51), BudgetKind::TotalBytes, 50, 51);

    // Decompressed ratio: 3 * 4 = 12 (distinct from 3 + 4 = 7 and 3 / 4 = 0).
    b.check_decompressed_ratio(0, 0).unwrap();
    b.check_decompressed_ratio(3, 0).unwrap();
    assert_budget_err(
        b.check_decompressed_ratio(0, 1),
        BudgetKind::DecompressedRatio,
        4,
        u64::MAX,
    );
    b.check_decompressed_ratio(3, 11).unwrap();
    b.check_decompressed_ratio(3, 12).unwrap();
    assert_budget_err(
        b.check_decompressed_ratio(3, 13),
        BudgetKind::DecompressedRatio,
        4,
        5,
    );

    // Scalar checks at limit - 1, limit, and limit + 1.
    b.check_ifd_entries(6).unwrap();
    b.check_ifd_entries(7).unwrap();
    assert_budget_err(b.check_ifd_entries(8), BudgetKind::IfdEntries, 7, 8);

    b.check_scans(3).unwrap();
    b.check_scans(4).unwrap();
    assert_budget_err(b.check_scans(5), BudgetKind::Scans, 4, 5);

    assert!(matches!(
        b.check_frames(0),
        Err(ImgError::MalformedContainer { .. })
    ));
    b.check_frames(4).unwrap();
    b.check_frames(5).unwrap();
    assert_budget_err(b.check_frames(6), BudgetKind::Frames, 5, 6);

    b.check_chunk_bytes(59).unwrap();
    b.check_chunk_bytes(60).unwrap();
    assert_budget_err(b.check_chunk_bytes(61), BudgetKind::ChunkBytes, 60, 61);

    b.check_depth(5).unwrap();
    b.check_depth(6).unwrap();
    assert_budget_err(b.check_depth(7), BudgetKind::RecursionDepth, 6, 7);

    b.check_bytes_read(79).unwrap();
    b.check_bytes_read(80).unwrap();
    assert_budget_err(b.check_bytes_read(81), BudgetKind::BytesRead, 80, 81);

    b.check_range_requests(8).unwrap();
    b.check_range_requests(9).unwrap();
    assert_budget_err(b.check_range_requests(10), BudgetKind::RangeRequests, 9, 10);

    b.check_metadata_bytes(11).unwrap();
    b.check_metadata_bytes(12).unwrap();
    assert_budget_err(
        b.check_metadata_bytes(13),
        BudgetKind::MetadataBytes,
        12,
        13,
    );

    b.check_tile_count(2).unwrap();
    b.check_tile_count(3).unwrap();
    assert_budget_err(b.check_tile_count(4), BudgetKind::TileCount, 3, 4);

    // check_spec: valid, metadata sum, tile count, frames, invalid format, buffer overflow.
    let mut spec = ImageSpec::new(5, 4, PixelFormat::RGBA8).unwrap(); // 20 px, 80 B
    spec.color.icc_profile = Some(Arc::from([1u8; 7]));
    spec.exif = Some(Arc::from([2u8; 5]));
    spec.tile_grid = Some(TileGridSpec::new(2, 4).unwrap()); // 3 tiles
    assert_eq!(b.check_spec(&spec).unwrap(), 20);

    spec.exif = Some(Arc::from([2u8; 6])); // 13 > 12
    assert_budget_err(b.check_spec(&spec), BudgetKind::MetadataBytes, 12, 13);
    spec.exif = None;
    spec.color.icc_profile = None;
    assert_eq!(b.check_spec(&spec).unwrap(), 20);

    spec.tile_grid = Some(TileGridSpec::new(2, 2).unwrap()); // 6 > 3
    assert_budget_err(b.check_spec(&spec), BudgetKind::TileCount, 3, 6);
    spec.tile_grid = None;

    spec.frame_count = 6;
    assert_budget_err(b.check_spec(&spec), BudgetKind::Frames, 5, 6);
    spec.frame_count = 1;

    let big_bytes = ImageSpec::new(5, 6, PixelFormat::RGBA8).unwrap(); // 30 px, 120 B > 100
    assert_budget_err(b.check_spec(&big_bytes), BudgetKind::LiveBytes, 100, 120);

    let mut bad_fmt = spec;
    bad_fmt.format.bit_depth = BitDepth::B16;
    assert!(b.check_spec(&bad_fmt).is_err());
}

#[test]
fn budget_tracker_watermarks_rollback_and_overflow() {
    let b = ResourceBudget {
        max_live_bytes: 100,
        max_total_bytes: 150,
        ..ResourceBudget::strict()
    };
    let tracker = BudgetTracker::new(b.clone());
    assert_eq!(tracker.budget(), &b);
    assert_eq!(tracker.live_bytes(), 0);
    assert_eq!(tracker.peak_live_bytes(), 0);
    assert_eq!(tracker.total_bytes(), 0);

    tracker.try_alloc(60).unwrap();
    tracker.try_alloc(40).unwrap(); // exact max_live_bytes
    assert_eq!(tracker.live_bytes(), 100);
    assert_eq!(tracker.peak_live_bytes(), 100);
    assert_eq!(tracker.total_bytes(), 100);

    // Exceeding live (while within total) fails and rolls back total_bytes.
    assert_budget_err(tracker.try_alloc(1), BudgetKind::LiveBytes, 100, 101);
    assert_eq!(tracker.live_bytes(), 100);
    assert_eq!(tracker.total_bytes(), 100);

    tracker.free(70);
    assert_eq!(tracker.live_bytes(), 30);
    assert_eq!(tracker.peak_live_bytes(), 100);

    tracker.try_alloc(50).unwrap(); // exact max_total_bytes = 150, live = 80
    assert_eq!(tracker.live_bytes(), 80);
    assert_eq!(tracker.peak_live_bytes(), 100);
    assert_eq!(tracker.total_bytes(), 150);

    assert_budget_err(tracker.try_alloc(1), BudgetKind::TotalBytes, 150, 151);
    assert_eq!(tracker.live_bytes(), 80);
    assert_eq!(tracker.total_bytes(), 150);

    // Free saturates at 0 without lowering peak or total.
    tracker.free(500);
    assert_eq!(tracker.live_bytes(), 0);
    assert_eq!(tracker.peak_live_bytes(), 100);
    assert_eq!(tracker.total_bytes(), 150);

    // Cumulative u64 overflow reports IntegerOverflow.
    let max_t = BudgetTracker::new(ResourceBudget {
        max_live_bytes: u64::MAX,
        max_total_bytes: u64::MAX,
        ..ResourceBudget::strict()
    });
    max_t.try_alloc(u64::MAX - 1).unwrap();
    max_t.free(u64::MAX - 1);
    assert!(matches!(
        max_t.try_alloc(2),
        Err(ImgError::IntegerOverflow {
            operation: "tracker_total_bytes",
            ..
        })
    ));
}

#[test]
fn error_mappings_accessors_codes_categories_and_retryability() {
    let io_cases = [
        (
            io::ErrorKind::UnexpectedEof,
            IoErrorKind::UnexpectedEof,
            false,
        ),
        (io::ErrorKind::NotFound, IoErrorKind::NotFound, false),
        (
            io::ErrorKind::PermissionDenied,
            IoErrorKind::PermissionDenied,
            false,
        ),
        (io::ErrorKind::TimedOut, IoErrorKind::TimedOut, true),
        (io::ErrorKind::Interrupted, IoErrorKind::Interrupted, true),
        (io::ErrorKind::InvalidData, IoErrorKind::InvalidData, false),
        (io::ErrorKind::OutOfMemory, IoErrorKind::OutOfMemory, false),
        (io::ErrorKind::BrokenPipe, IoErrorKind::Other, false),
    ];
    for (std_k, expected, retry) in io_cases {
        assert_eq!(IoErrorKind::from(std_k), expected);
        let err = ImgError::from(io::Error::new(std_k, "boom"));
        assert_eq!(
            err,
            ImgError::IoError {
                io_kind: expected,
                message: "boom".to_owned(),
                offset: None,
            }
        );
        assert_eq!(err.retryable(), retry);
        assert_eq!(err.code(), "IO_ERROR");
        assert_eq!(err.category(), "transport");
        assert_eq!(err.kind(), None);
        assert_eq!(err.limit(), None);
        assert_eq!(err.observed(), None);
        assert_eq!(err.offset(), None);
    }
    let io_off = ImgError::IoError {
        io_kind: IoErrorKind::NonSeekable,
        message: "pipe".to_owned(),
        offset: Some(44),
    };
    assert_eq!(io_off.offset(), Some(44));
    assert!(!io_off.retryable());

    let be = ImgError::budget_exceeded_at(BudgetKind::ChunkBytes, 10, 25, 99, "too big");
    assert_eq!(be.kind(), Some(BudgetKind::ChunkBytes));
    assert_eq!(be.limit(), Some(10));
    assert_eq!(be.observed(), Some(25));
    assert_eq!(be.offset(), Some(99));
    assert_eq!(be.code(), "BUDGET_EXCEEDED");
    assert_eq!(be.category(), "budget");
    assert!(!be.retryable());
    assert_eq!(
        be.context(),
        ErrorContext {
            kind: Some(BudgetKind::ChunkBytes),
            limit: Some(10),
            observed: Some(25),
            offset: Some(99),
            detail: Some(be.to_string()),
        }
    );

    let mf = ImgError::MalformedContainer {
        kind: Some(BudgetKind::Frames),
        message: "bad".to_owned(),
        limit: Some(12),
        observed: Some(34),
        offset: Some(56),
    };
    assert_eq!(mf.kind(), Some(BudgetKind::Frames));
    assert_eq!(mf.limit(), Some(12));
    assert_eq!(mf.observed(), Some(34));
    assert_eq!(mf.offset(), Some(56));
    assert_eq!(mf.code(), "MALFORMED_CONTAINER");
    assert_eq!(mf.category(), "input");
    assert!(!mf.retryable());

    let mfb = ImgError::malformed_bounds("oob", Some(7), 8, 9);
    assert_eq!(mfb.kind(), None);
    assert_eq!(
        (mfb.limit(), mfb.observed(), mfb.offset()),
        (Some(8), Some(9), Some(7))
    );

    let unsup = ImgError::unsupported("feat", Some(17));
    assert_eq!(
        (
            unsup.kind(),
            unsup.limit(),
            unsup.observed(),
            unsup.offset()
        ),
        (None, None, None, Some(17))
    );
    assert_eq!(unsup.code(), "UNSUPPORTED_FEATURE");
    assert_eq!(unsup.category(), "capability");
    assert!(!unsup.retryable());

    let cyc = ImgError::CycleDetected {
        offset: 64,
        step: 19,
        depth: 5,
        limit: Some(16),
    };
    assert_eq!(cyc.kind(), None);
    assert_eq!(cyc.limit(), Some(16));
    assert_eq!(cyc.observed(), Some(19));
    assert_eq!(cyc.offset(), Some(64));
    assert_eq!(cyc.code(), "CYCLE_DETECTED");
    assert_eq!(cyc.category(), "input");
    assert!(!cyc.retryable());

    let cancel = ImgError::Cancelled {
        reason: "stop".to_owned(),
    };
    assert_eq!(
        (
            cancel.kind(),
            cancel.limit(),
            cancel.observed(),
            cancel.offset()
        ),
        (None, None, None, None)
    );
    assert_eq!(cancel.code(), "CANCELLED");
    assert_eq!(cancel.category(), "control");
    assert!(!cancel.retryable());

    let ov = ImgError::overflow("mul", Some(3), Some(5));
    assert_eq!(ov.offset(), None);
    assert_eq!(ov.code(), "INTEGER_OVERFLOW");
    assert_eq!(ov.category(), "arithmetic");
    assert!(!ov.retryable());
    let ov_off = ImgError::IntegerOverflow {
        operation: "add",
        lhs: Some(3),
        rhs: None,
        offset: Some(88),
    };
    assert_eq!(ov_off.offset(), Some(88));
}

fn make_codec(id: &str, priority: i32, exts: &[&str], magic: &[u8]) -> CodecInfo {
    CodecInfo {
        id: id.to_owned(),
        display_name: format!("Codec {id}"),
        probe: FormatProbe::new(
            id,
            "image/x-test",
            exts.iter().map(|s| (*s).to_owned()).collect(),
            0,
            magic.to_vec(),
            None,
        )
        .unwrap(),
        capabilities: DecodeCapabilities::default(),
        can_decode: true,
        can_encode: false,
        priority,
        origin: CodecOrigin::Builtin,
    }
}

#[test]
fn registry_seek_tier_caps_probe_and_codec_registry() {
    for (tier, spatial, seekable) in [
        (SeekTier::TierATile2D, true, true),
        (SeekTier::TierAMinusGroup2D, true, true),
        (SeekTier::TierBStrip1D, false, true),
        (SeekTier::TierBMinusRestartScan, false, true),
        (SeekTier::TierCSequential, false, false),
        (SeekTier::TierCMinusMultiPass, false, true),
    ] {
        assert_eq!(tier.supports_spatial_tile_seek(), spatial, "{tier:?}");
        assert_eq!(tier.requires_seekable_source(), seekable, "{tier:?}");
    }

    let base = DecodeCapabilities {
        max_bit_depth: 16,
        tile_grid: Some((4, 4)),
        ..DecodeCapabilities::default()
    };
    for (c, r) in [(0, 0), (0, 5), (5, 0), (1, 1)] {
        let norm = base.with_normalized_tile_grid(c, r);
        assert_eq!(norm.tile_grid, None, "({c}, {r})");
        assert_eq!(norm.max_bit_depth, 16);
    }
    assert_eq!(base.with_normalized_tile_grid(2, 1).tile_grid, Some((2, 1)));
    assert_eq!(base.with_normalized_tile_grid(1, 2).tile_grid, Some((1, 2)));

    // FormatProbe validation and masked/unmasked matching.
    assert!(FormatProbe::new("  ", "image/x", vec![], 0, vec![1], None).is_err());
    assert!(FormatProbe::new("x", "image/x", vec![], 0, vec![], None).is_err());
    let short_mask =
        FormatProbe::new("x", "image/x", vec![], 0, vec![1, 2], Some(vec![0xFF])).unwrap_err();
    assert_eq!(
        (short_mask.limit(), short_mask.observed()),
        (Some(2), Some(1))
    );
    assert!(FormatProbe::new("x", "image/x", vec![], 0, vec![1], Some(vec![1, 2])).is_err());

    let plain =
        FormatProbe::new("p", "image/p", vec!["p".into()], 2, vec![0xAA, 0xBB], None).unwrap();
    assert!(plain.matches(&[0, 0, 0xAA, 0xBB, 0xCC]));
    assert!(!plain.matches(&[0, 0, 0xAA, 0xBC]));
    assert!(!plain.matches(&[0, 0, 0xAA]));

    // Bits chosen so `&` differs from `|` and `^` on both sides of the equality.
    let masked = FormatProbe::new(
        "m",
        "image/m",
        vec![],
        1,
        vec![0b1010_0101],
        Some(vec![0b1111_0000]),
    )
    .unwrap();
    assert!(masked.matches(&[0, 0b1010_1111]));
    assert!(masked.matches(&[0, 0b1010_0000]));
    assert!(!masked.matches(&[0, 0b1011_0101]));
    assert!(!masked.matches(&[0, 0b0000_0101]));
    assert!(!masked.matches(&[0, 0b1111_0101]));

    let mut bad_probe = masked.clone();
    bad_probe.magic_mask = Some(vec![0xFF, 0xFF]);
    assert!(!bad_probe.matches(&[0, 0b1010_0101, 0]));
    bad_probe.magic_mask = None;
    bad_probe.magic_offset = u64::MAX;
    assert!(!bad_probe.matches(&[0b1010_0101]));
    bad_probe.magic_offset = 0;
    bad_probe.magic_bytes.clear();
    assert!(!bad_probe.matches(&[0b1010_0101]));

    // CodecRegistry CRUD and priority-then-ID ordering.
    let mut reg = CodecRegistry::new();
    let mut empty_id = make_codec("a", 1, &["a"], b"AA");
    empty_id.id = " ".into();
    assert!(reg.register(empty_id.clone()).is_err());
    assert!(reg.register_or_replace(empty_id).is_err());

    let mut invalid_probe = make_codec("a", 1, &["a"], b"AA");
    invalid_probe.probe.magic_bytes.clear();
    assert!(reg.register(invalid_probe.clone()).is_err());
    assert!(reg.register_or_replace(invalid_probe).is_err());

    reg.register(make_codec("beta", 10, &["Tst", "b"], b"MG"))
        .unwrap();
    reg.register(make_codec("alpha", 10, &["tst"], b"MG"))
        .unwrap();
    reg.register(make_codec("top", 20, &["TST"], b"MG"))
        .unwrap();
    reg.register(make_codec("other", 5, &["oth"], b"ZZ"))
        .unwrap();
    assert!(
        reg.register(make_codec("alpha", 99, &["tst"], b"MG"))
            .is_err()
    );

    fn ids(v: Vec<&CodecInfo>) -> Vec<&str> {
        v.into_iter().map(|c| c.id.as_str()).collect()
    }
    assert_eq!(ids(reg.list()), vec!["top", "alpha", "beta", "other"]);
    assert_eq!(ids(reg.probe_bytes(b"MG99")), vec!["top", "alpha", "beta"]);
    assert_eq!(
        ids(reg.find_by_extension(".tSt")),
        vec!["top", "alpha", "beta"]
    );
    assert!(reg.find_by_extension("missing").is_empty());

    assert_eq!(reg.get("alpha").unwrap().priority, 10);
    assert!(reg.get("nope").is_none());
    reg.register_or_replace(make_codec("alpha", 50, &["tst"], b"MG"))
        .unwrap();
    assert_eq!(reg.get("alpha").unwrap().priority, 50);
    assert_eq!(ids(reg.list()), vec!["alpha", "top", "beta", "other"]);

    assert_eq!(reg.unregister("beta").unwrap().id, "beta");
    assert!(reg.get("beta").is_none());
    assert!(reg.unregister("beta").is_none());
}

fn make_op(id: &str, cat: &str, params: Vec<OpParameterSchema>) -> OpDescriptor {
    OpDescriptor {
        id: id.to_owned(),
        category: cat.to_owned(),
        description: format!("op {id}"),
        parameters: params,
        halo_radius: 2,
        is_fusible: true,
        supports_sparse_mask: false,
        origin: CodecOrigin::Builtin,
    }
}

fn param(name: &str, required: bool, kind: OpParameterKind) -> OpParameterSchema {
    OpParameterSchema {
        name: name.to_owned(),
        description: format!("desc {name}"),
        required,
        kind,
    }
}

#[test]
fn registry_op_validation_crud_and_json_schema() {
    let mut reg = OpRegistry::new();
    let check_kind = |kind: OpParameterKind| {
        let mut r = OpRegistry::new();
        r.register(make_op("o", "point", vec![param("p", false, kind)]))
    };

    // Int boundaries.
    check_kind(OpParameterKind::Int {
        min: 5,
        max: 5,
        default: 5,
    })
    .unwrap();
    check_kind(OpParameterKind::Int {
        min: -2,
        max: 10,
        default: -2,
    })
    .unwrap();
    check_kind(OpParameterKind::Int {
        min: -2,
        max: 10,
        default: 10,
    })
    .unwrap();
    check_kind(OpParameterKind::Int {
        min: -2,
        max: 10,
        default: 3,
    })
    .unwrap();
    assert!(
        check_kind(OpParameterKind::Int {
            min: 6,
            max: 5,
            default: 5
        })
        .is_err()
    );
    assert!(
        check_kind(OpParameterKind::Int {
            min: 0,
            max: 10,
            default: -1
        })
        .is_err()
    );
    assert!(
        check_kind(OpParameterKind::Int {
            min: 0,
            max: 10,
            default: 11
        })
        .is_err()
    );

    // Float boundaries and non-finite rejection on each field independently.
    check_kind(OpParameterKind::Float {
        min: 2.0,
        max: 2.0,
        default: 2.0,
    })
    .unwrap();
    check_kind(OpParameterKind::Float {
        min: -1.0,
        max: 3.0,
        default: -1.0,
    })
    .unwrap();
    check_kind(OpParameterKind::Float {
        min: -1.0,
        max: 3.0,
        default: 3.0,
    })
    .unwrap();
    check_kind(OpParameterKind::Float {
        min: -1.0,
        max: 3.0,
        default: 0.5,
    })
    .unwrap();
    for (min, max, default) in [
        (f64::NAN, 1.0, 0.0),
        (f64::NEG_INFINITY, 1.0, 0.0),
        (0.0, f64::NAN, 0.0),
        (0.0, f64::INFINITY, 0.0),
        (0.0, 1.0, f64::NAN),
        (0.0, 1.0, f64::INFINITY),
        (2.0, 1.0, 1.5),
        (0.0, 1.0, -0.1),
        (0.0, 1.0, 1.1),
    ] {
        assert!(
            check_kind(OpParameterKind::Float { min, max, default }).is_err(),
            "({min}, {max}, {default}) must fail"
        );
    }

    // Enum boundaries.
    check_kind(OpParameterKind::Enum {
        variants: vec!["a".into(), "b".into()],
        default: "b".into(),
    })
    .unwrap();
    assert!(
        check_kind(OpParameterKind::Enum {
            variants: vec![],
            default: String::new(),
        })
        .is_err()
    );
    assert!(
        check_kind(OpParameterKind::Enum {
            variants: vec!["a".into()],
            default: "z".into(),
        })
        .is_err()
    );

    // Empty op ID, empty param name, duplicate param name.
    assert!(reg.register(make_op(" ", "c", vec![])).is_err());
    assert!(reg.register_or_replace(make_op(" ", "c", vec![])).is_err());
    assert!(
        reg.register(make_op(
            "o",
            "c",
            vec![param(" ", false, OpParameterKind::Bool { default: true })]
        ))
        .is_err()
    );
    assert!(
        reg.register(make_op(
            "o",
            "c",
            vec![
                param("x", false, OpParameterKind::Bool { default: true }),
                param("x", true, OpParameterKind::Bool { default: false }),
            ],
        ))
        .is_err()
    );

    // CRUD + category filtering + JSON Schema export across all 5 parameter kinds.
    let full = make_op(
        "blur",
        "spatial",
        vec![
            param("flag", true, OpParameterKind::Bool { default: true }),
            param(
                "n",
                false,
                OpParameterKind::Int {
                    min: 1,
                    max: 9,
                    default: 3,
                },
            ),
            param(
                "sigma",
                true,
                OpParameterKind::Float {
                    min: 0.0,
                    max: 5.0,
                    default: 1.5,
                },
            ),
            param(
                "mode",
                false,
                OpParameterKind::Enum {
                    variants: vec!["fast".into(), "exact".into()],
                    default: "fast".into(),
                },
            ),
            param(
                "label",
                false,
                OpParameterKind::String {
                    default: "ok".into(),
                },
            ),
        ],
    );
    reg.register(full.clone()).unwrap();
    assert!(reg.register(full).is_err());
    reg.register(make_op("alpha", "point", vec![])).unwrap();

    assert_eq!(
        reg.list()
            .into_iter()
            .map(|o| o.id.as_str())
            .collect::<Vec<_>>(),
        vec!["alpha", "blur"]
    );
    assert_eq!(
        reg.list_by_category("spatial")
            .into_iter()
            .map(|o| o.id.as_str())
            .collect::<Vec<_>>(),
        vec!["blur"]
    );
    assert!(reg.list_by_category("none").is_empty());
    assert_eq!(reg.get("alpha").unwrap().category, "point");
    assert!(reg.get("missing").is_none());

    reg.register_or_replace(make_op("alpha", "color", vec![]))
        .unwrap();
    assert_eq!(reg.get("alpha").unwrap().category, "color");

    let schema = reg.to_json_schema();
    assert_eq!(
        schema["$schema"],
        "https://json-schema.org/draft/2020-12/schema"
    );
    let blur_s = &schema["properties"]["blur"];
    assert_eq!(blur_s["required"], json!(["flag", "sigma"]));
    assert_eq!(blur_s["properties"]["flag"]["type"], "boolean");
    assert_eq!(blur_s["properties"]["n"]["type"], "integer");
    assert_eq!(blur_s["properties"]["n"]["default"], 3);
    assert_eq!(blur_s["properties"]["sigma"]["type"], "number");
    assert_eq!(
        blur_s["properties"]["mode"]["enum"],
        json!(["fast", "exact"])
    );
    assert_eq!(blur_s["properties"]["label"]["default"], "ok");
    assert_eq!(blur_s["x-libimg-halo-radius"], 2);
    assert_eq!(blur_s["x-libimg-fusible"], true);
    assert_eq!(blur_s["x-libimg-sparse-mask"], false);

    assert_eq!(reg.unregister("alpha").unwrap().id, "alpha");
    assert!(reg.get("alpha").is_none());
    assert!(reg.unregister("alpha").is_none());
}

#[test]
fn spec_types_cicp_tiles_orientation_and_image_spec() {
    for (st, bytes, bd, is_f) in [
        (SampleType::U8, 1, BitDepth::B8, false),
        (SampleType::U16, 2, BitDepth::B16, false),
        (SampleType::F16, 2, BitDepth::B16, true),
        (SampleType::F32, 4, BitDepth::B32, true),
    ] {
        assert_eq!(st.byte_size(), bytes);
        assert_eq!(st.bit_depth(), bd);
        assert_eq!(st.is_float(), is_f);
    }

    assert!(BitDepth::new(0).is_err());
    assert_eq!(BitDepth::new(1).unwrap().bits(), 1);
    assert_eq!(BitDepth::B12.bits(), 12);
    assert_eq!(BitDepth::new(32).unwrap().bits(), 32);
    assert!(BitDepth::new(33).is_err());
    assert_eq!(
        serde_json::from_str::<BitDepth>("14").unwrap(),
        BitDepth::B14
    );
    assert!(serde_json::from_str::<BitDepth>("0").is_err());
    assert!(serde_json::from_str::<BitDepth>("33").is_err());

    assert!(ChannelLayout::custom(0).is_err());
    assert_eq!(ChannelLayout::custom(1).unwrap().channel_count(), 1);
    assert_eq!(ChannelLayout::custom(5).unwrap().channel_count(), 5);
    for (layout, count, alpha) in [
        (ChannelLayout::Gray, 1, false),
        (ChannelLayout::GrayAlpha, 2, true),
        (ChannelLayout::Rgb, 3, false),
        (ChannelLayout::Rgba, 4, true),
        (ChannelLayout::Bgr, 3, false),
        (ChannelLayout::Bgra, 4, true),
        (ChannelLayout::Cmyk, 4, false),
        (ChannelLayout::YCbCr, 3, false),
        (
            ChannelLayout::Cfa {
                pattern: CfaPattern::Rggb,
            },
            1,
            false,
        ),
        (ChannelLayout::Custom { channels: 7 }, 7, false),
    ] {
        assert_eq!(layout.channel_count(), count, "{layout:?}");
        assert_eq!(layout.has_alpha(), alpha, "{layout:?}");
    }

    // PixelFormat validation & serde.
    assert!(
        PixelFormat::new(
            ChannelLayout::Custom { channels: 0 },
            SampleType::U8,
            BitDepth::B8,
            false
        )
        .is_err()
    );
    assert!(
        PixelFormat::new(
            ChannelLayout::Rgb,
            SampleType::U8,
            BitDepth::new(9).unwrap(),
            false
        )
        .is_err()
    );
    let packed =
        PixelFormat::new(ChannelLayout::Rgb, SampleType::U16, BitDepth::B12, true).unwrap();
    assert_eq!(packed.channel_count(), 3);
    assert_eq!(packed.bytes_per_sample(), 2);
    assert_eq!(packed.bytes_per_pixel().unwrap(), 6);
    let exact =
        PixelFormat::new(ChannelLayout::Rgba, SampleType::U16, BitDepth::B16, false).unwrap();
    assert_eq!(exact.bytes_per_pixel().unwrap(), 8);
    let mut bad_pf = PixelFormat::RGBA8;
    bad_pf.bit_depth = BitDepth::B10;
    assert!(bad_pf.bytes_per_pixel().is_err());
    let pf_json = serde_json::to_string(&packed).unwrap();
    assert_eq!(
        serde_json::from_str::<PixelFormat>(&pf_json).unwrap(),
        packed
    );
    assert!(
        serde_json::from_str::<PixelFormat>(
            r#"{"layout":"rgb","sample_type":"u8","bit_depth":16,"is_planar":false}"#
        )
        .is_err()
    );
    #[cfg(not(target_arch = "wasm32"))]
    {
        assert_eq!(PixelFormat::CMYK8.bytes_per_pixel().unwrap(), 4);
        assert_eq!(PixelFormat::CMYK16.bytes_per_pixel().unwrap(), 8);
    }

    // CICP & ColorInfo.
    for (code, expected) in [
        (1, Primaries::Srgb),
        (2, Primaries::Unspecified),
        (9, Primaries::Rec2020),
        (12, Primaries::DisplayP3),
        (77, Primaries::Custom(77)),
    ] {
        let c = Cicp {
            color_primaries: code,
            ..Cicp::SRGB
        };
        assert_eq!(c.to_primaries(), expected);
    }
    for (code, expected) in [
        (1, TransferFn::Srgb),
        (2, TransferFn::Unspecified),
        (4, TransferFn::Gamma22),
        (8, TransferFn::Linear),
        (13, TransferFn::Srgb),
        (16, TransferFn::Pq),
        (18, TransferFn::Hlg),
        (99, TransferFn::Custom(99)),
    ] {
        let c = Cicp {
            transfer_characteristics: code,
            ..Cicp::SRGB
        };
        assert_eq!(c.to_transfer_fn(), expected);
    }
    let srgb = ColorInfo::srgb();
    assert_eq!(srgb.cicp, Some(Cicp::SRGB));
    assert_eq!(srgb.alpha, AlphaMode::Straight);
    let mut pq = ColorInfo::from_cicp(Cicp::REC2020_PQ, AlphaMode::Premultiplied);
    assert_eq!(pq.primaries, Primaries::Rec2020);
    assert_eq!(pq.transfer, TransferFn::Pq);
    assert_eq!(pq.alpha, AlphaMode::Premultiplied);
    assert_eq!(pq.cicp, Some(Cicp::REC2020_PQ));
    pq.icc_profile = Some(Arc::from([10u8, 20, 30]));
    let pq_rt: ColorInfo = serde_json::from_str(&serde_json::to_string(&pq).unwrap()).unwrap();
    assert_eq!(pq_rt, pq);
    let srgb_rt: ColorInfo = serde_json::from_str(&serde_json::to_string(&srgb).unwrap()).unwrap();
    assert_eq!(srgb_rt, srgb);

    // TileGridSpec.
    assert_eq!(
        TileGridSpec::default(),
        TileGridSpec {
            tile_width: CANONICAL_TILE_EDGE,
            tile_height: CANONICAL_TILE_EDGE,
        }
    );
    assert!(TileGridSpec::new(0, 4).is_err());
    assert!(TileGridSpec::new(4, 0).is_err());
    assert!(TileGridSpec::new(0, 0).is_err());
    assert!(
        (TileGridSpec {
            tile_width: 0,
            tile_height: 4
        })
        .grid_dims(8, 8)
        .is_err()
    );
    assert!(
        (TileGridSpec {
            tile_width: 4,
            tile_height: 0
        })
        .grid_dims(8, 8)
        .is_err()
    );
    let tg = TileGridSpec::new(3, 5).unwrap();
    assert_eq!(tg.grid_dims(10, 11).unwrap(), (4, 3));
    assert_eq!(tg.tile_count(10, 11).unwrap(), 12);

    // Orientation D4 group (all 8 tags + out-of-range).
    assert_eq!(Orientation::from_exif(0), None);
    assert_eq!(Orientation::from_exif(9), None);
    assert_eq!(Orientation::from_exif(u16::MAX), None);
    let all_o = [
        (1, Orientation::Normal, true, false, Orientation::Normal),
        (
            2,
            Orientation::FlipHorizontal,
            false,
            false,
            Orientation::FlipHorizontal,
        ),
        (
            3,
            Orientation::Rotate180,
            false,
            false,
            Orientation::Rotate180,
        ),
        (
            4,
            Orientation::FlipVertical,
            false,
            false,
            Orientation::FlipVertical,
        ),
        (
            5,
            Orientation::Transpose,
            false,
            true,
            Orientation::Transpose,
        ),
        (
            6,
            Orientation::Rotate90,
            false,
            true,
            Orientation::Rotate270,
        ),
        (
            7,
            Orientation::Transverse,
            false,
            true,
            Orientation::Transverse,
        ),
        (
            8,
            Orientation::Rotate270,
            false,
            true,
            Orientation::Rotate90,
        ),
    ];
    for (tag, o, ident, swaps, inv) in all_o {
        assert_eq!(Orientation::from_exif(tag), Some(o));
        assert_eq!(o.to_exif(), tag);
        assert_eq!(o.is_identity(), ident);
        assert_eq!(o.swaps_dimensions(), swaps);
        assert_eq!(o.oriented_dims(5, 7), if swaps { (7, 5) } else { (5, 7) });
        assert_eq!(o.inverse(), inv);
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        // Asymmetric 5x7 raster with non-trivial (ox=2, oy=3) and full D4 inverse check.
        assert_eq!(
            Orientation::Normal.map_oriented_to_source(2, 3, 5, 7),
            (2, 3)
        );
        assert_eq!(
            Orientation::FlipHorizontal.map_oriented_to_source(2, 3, 5, 7),
            (2, 3)
        );
        assert_eq!(
            Orientation::FlipHorizontal.map_oriented_to_source(1, 3, 5, 7),
            (3, 3)
        );
        assert_eq!(
            Orientation::Rotate180.map_oriented_to_source(1, 2, 5, 7),
            (3, 4)
        );
        assert_eq!(
            Orientation::FlipVertical.map_oriented_to_source(1, 2, 5, 7),
            (1, 4)
        );
        assert_eq!(
            Orientation::Transpose.map_oriented_to_source(4, 1, 5, 7),
            (1, 4)
        );
        assert_eq!(
            Orientation::Rotate90.map_oriented_to_source(2, 1, 5, 7),
            (1, 4)
        );
        assert_eq!(
            Orientation::Transverse.map_oriented_to_source(2, 1, 5, 7),
            (3, 4)
        );
        assert_eq!(
            Orientation::Rotate270.map_oriented_to_source(2, 1, 5, 7),
            (3, 2)
        );
        for (_, o, _, _, inv) in all_o {
            let (ow, oh) = o.oriented_dims(5, 7);
            for oy in 0..oh as usize {
                for ox in 0..ow as usize {
                    let (sx, sy) = o.map_oriented_to_source(ox, oy, 5, 7);
                    assert!(sx < 5 && sy < 7);
                    assert_eq!(
                        inv.map_oriented_to_source(sx, sy, ow as usize, oh as usize),
                        (ox, oy)
                    );
                }
            }
        }
    }

    // ImageSpec.
    assert!(ImageSpec::new(0, 5, PixelFormat::RGBA8).is_err());
    assert!(ImageSpec::new(5, 0, PixelFormat::RGBA8).is_err());
    assert!(ImageSpec::new(5, 5, bad_pf).is_err());
    let mut spec = ImageSpec::new(5, 7, PixelFormat::RGBA16).unwrap();
    assert_eq!(spec.pixel_count().unwrap(), 35);
    assert_eq!(spec.row_bytes().unwrap(), 40);
    assert_eq!(spec.buffer_bytes_u64().unwrap(), 280);
    assert_eq!(spec.buffer_bytes().unwrap(), 280);
    assert_eq!(spec.tile_count().unwrap(), None);
    spec.tile_grid = Some(TileGridSpec::new(3, 4).unwrap());
    assert_eq!(spec.tile_count().unwrap(), Some(4));
    spec.orientation = Some(Orientation::Rotate90);
    spec.exif = Some(Arc::from([0x49u8, 0x49, 0x2A, 0x00]));
    let spec_rt: ImageSpec = serde_json::from_str(&serde_json::to_string(&spec).unwrap()).unwrap();
    assert_eq!(spec_rt, spec);

    spec.tile_grid = Some(TileGridSpec {
        tile_width: 0,
        tile_height: 4,
    });
    assert!(spec.tile_count().is_err());

    let huge = ImageSpec::new(u32::MAX, u32::MAX, PixelFormat::RGBA8).unwrap();
    assert!(matches!(
        huge.buffer_bytes_u64(),
        Err(ImgError::IntegerOverflow { .. })
    ));
    assert!(matches!(
        huge.buffer_bytes(),
        Err(ImgError::IntegerOverflow { .. })
    ));
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn metadata_policy_and_xmp_scrub_contracts() {
    use libimg_core::{MetadataPolicy, scrub_xmp, scrub_xmp_preserving_gain_map};

    let keep = MetadataPolicy::KeepAll;
    assert!(!keep.strips_gps());
    assert!(!keep.strips_serial());
    assert!(!keep.strips_private_xmp());
    assert!(keep.keeps_copyright());
    assert!(keep.keeps_icc_cicp());

    let ws = MetadataPolicy::web_safe();
    assert!(ws.strips_gps());
    assert!(ws.strips_serial());
    assert!(ws.strips_private_xmp());
    assert!(ws.keeps_copyright());
    assert!(ws.keeps_icc_cicp());

    let custom = MetadataPolicy::WebSafe {
        strip_gps: false,
        strip_serial: true,
        strip_private_xmp: false,
        keep_copyright: false,
        keep_icc_cicp: false,
    };
    assert!(!custom.strips_gps());
    assert!(custom.strips_serial());
    assert!(!custom.strips_private_xmp());
    assert!(!custom.keeps_copyright());
    assert!(!custom.keeps_icc_cicp());

    let strip = MetadataPolicy::StripAllExceptColor;
    assert!(strip.strips_gps());
    assert!(strip.strips_serial());
    assert!(strip.strips_private_xmp());
    assert!(!strip.keeps_copyright());
    assert!(strip.keeps_icc_cicp());

    let budget = ResourceBudget::strict();
    assert_eq!(scrub_xmp(b"", ws, &budget).unwrap(), None);
    let packet = br#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about="" xmlns:exif="http://ns.adobe.com/exif/1.0/" xmlns:hdrgm="http://ns.adobe.com/hdr-gain-map/1.0/" exif:GPSLatitude="37,46N" hdrgm:Version="1.0"/></rdf:RDF></x:xmpmeta>"#;
    assert_eq!(
        scrub_xmp(packet, keep, &budget).unwrap().as_deref(),
        Some(&packet[..])
    );
    assert_eq!(scrub_xmp(packet, strip, &budget).unwrap(), None);
    let gm = scrub_xmp_preserving_gain_map(packet, strip, &budget)
        .unwrap()
        .expect("gain map preserved");
    let gm_str = std::str::from_utf8(&gm).unwrap();
    assert!(gm_str.contains("hdrgm:Version"));
    assert!(!gm_str.contains("GPSLatitude"));
    assert!(scrub_xmp(b"<unclosed", ws, &budget).is_err());
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn sidecar_keywords_and_color_label_map_contracts() {
    use libimg_core::{
        ColorLabelMap, KeywordDelimiter, KeywordDiagnosticKind, KeywordEscapeMode, MAX_URGENCY,
        convert_hierarchical_keyword, convert_hierarchical_keywords, join_hierarchical_keyword,
        split_hierarchical_keyword,
    };

    assert_eq!(KeywordDelimiter::Pipe.as_char(), '|');
    assert_eq!(KeywordDelimiter::Slash.as_char(), '/');
    let segs = ["Nature", "A/B", r"C\D"];
    let joined =
        join_hierarchical_keyword(&segs, KeywordDelimiter::Slash, KeywordEscapeMode::Escape);
    assert_eq!(joined, r"Nature/A\/B/C\\D");
    assert_eq!(
        split_hierarchical_keyword(&joined, KeywordDelimiter::Slash, KeywordEscapeMode::Escape),
        segs
    );
    assert_eq!(
        split_hierarchical_keyword("a|b|c", KeywordDelimiter::Pipe, KeywordEscapeMode::WarnOnly),
        vec!["a", "b", "c"]
    );

    let budget = ResourceBudget::strict();
    let (conv, diags) = convert_hierarchical_keyword(
        "A|B/C",
        KeywordDelimiter::Pipe,
        KeywordDelimiter::Slash,
        KeywordEscapeMode::Escape,
        &budget,
    )
    .unwrap();
    assert_eq!(conv, r"A/B\/C");
    assert!(
        diags
            .iter()
            .any(|d| d.kind == KeywordDiagnosticKind::LiteralTargetDelimiter)
    );

    let report = convert_hierarchical_keywords(
        &["A|B/C", "A|B|C", "A||B"],
        KeywordDelimiter::Pipe,
        KeywordDelimiter::Slash,
        KeywordEscapeMode::WarnOnly,
        &budget,
    )
    .unwrap();
    assert_eq!(report.keywords, vec!["A/B/C", "A/B/C", "A//B"]);
    assert!(report.has_warnings());
    assert!(report.has_collisions());
    assert!(
        report
            .diagnostics
            .iter()
            .any(|d| d.kind == KeywordDiagnosticKind::EmptySegment)
    );

    let clean = convert_hierarchical_keywords(
        &["A|B"],
        KeywordDelimiter::Pipe,
        KeywordDelimiter::Slash,
        KeywordEscapeMode::Escape,
        &budget,
    )
    .unwrap();
    assert!(!clean.has_warnings());
    assert!(!clean.has_collisions());
    assert!(
        convert_hierarchical_keyword(
            "bad\0xml",
            KeywordDelimiter::Pipe,
            KeywordDelimiter::Slash,
            KeywordEscapeMode::Escape,
            &budget,
        )
        .is_err()
    );

    let lr = ColorLabelMap::lightroom();
    assert_eq!(lr.entries().len(), 5);
    assert_eq!(lr.urgency_to_label(0).unwrap(), None);
    assert_eq!(lr.urgency_to_label(1).unwrap(), Some("Red"));
    assert_eq!(lr.urgency_to_label(6).unwrap(), None);
    assert!(lr.urgency_to_label(MAX_URGENCY + 1).is_err());
    assert_eq!(lr.label_to_urgency("  pUrPlE "), Some(5));
    assert_eq!(lr.label_to_urgency("   "), None);
    assert_eq!(lr.label_to_urgency("unknown"), None);

    let pm = ColorLabelMap::photo_mechanic();
    assert_eq!(pm.entries().len(), 8);
    assert_eq!(pm.urgency_to_label(8).unwrap(), Some("Trash"));

    let custom = ColorLabelMap::from_entries([(3, "Keep"), (1, "Hero")]).unwrap();
    assert_eq!(custom.entries()[0].urgency, 1);
    assert_eq!(custom.entries()[1].urgency, 3);
    assert!(ColorLabelMap::from_entries([(0, "Zero")]).is_err());
    assert!(ColorLabelMap::from_entries([(9, "Nine")]).is_err());
    assert!(ColorLabelMap::from_entries([(1, "  ")]).is_err());
    assert!(ColorLabelMap::from_entries([(1, "A"), (1, "B")]).is_err());
    assert!(ColorLabelMap::from_entries([(1, "Red"), (2, "red")]).is_err());
    assert!(ColorLabelMap::from_entries([(1, "bad\0")]).is_err());
}
