#![forbid(unsafe_code)]

//! Integration tests for the M6 runtime [`CodecPlugin`] SDK and the process-isolated
//! [`SubprocessCodecPlugin`] Tier-2 `LIPC` v1 IPC bridge (including end-to-end execution
//! against the standalone `plugins/libimg-plugin-example` binary).

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

#[cfg(feature = "png")]
use libimg::CodecFormat;
use libimg::codec::{PREFLIGHT_HEADER_WINDOW, validate_plugin_image, validate_plugin_preflight};
#[cfg(not(target_arch = "wasm32"))]
use libimg::core::{AlphaMode, ColorInfo, Orientation, Primaries, TransferFn};
use libimg::core::{BudgetKind, CodecInfo, CodecOrigin, FormatProbe};
use libimg::io::{ByteSource, SliceSource};
use libimg::{
    CodecPlugin, ContainerKind, DecodeCapabilities, DecodedImage, GainMap, GainMapImageFormat,
    GainMapKind, ImageSpec, ImgContext, ImgError, ImgResult, PixelFormat, PreflightReport,
    ResourceBudget,
};
#[cfg(feature = "png")]
use libimg_test::fuzz::build_png_header_bomb;

/// Non-slice [`ByteSource`] that records total bytes returned by `read_at`.
struct CountingSource {
    data: Vec<u8>,
    known_len: bool,
    seekable: bool,
    bytes_read: AtomicU64,
}

impl CountingSource {
    fn new(data: Vec<u8>, known_len: bool, seekable: bool) -> Self {
        Self {
            data,
            known_len,
            seekable,
            bytes_read: AtomicU64::new(0),
        }
    }

    fn bytes_read(&self) -> u64 {
        self.bytes_read.load(Ordering::Relaxed)
    }
}

impl ByteSource for CountingSource {
    fn len(&self) -> Option<u64> {
        self.known_len.then_some(self.data.len() as u64)
    }

    fn is_seekable(&self) -> bool {
        self.seekable
    }

    fn read_at(&self, offset: u64, dst: &mut [u8]) -> ImgResult<usize> {
        let Ok(start) = usize::try_from(offset) else {
            return Ok(0);
        };
        if start >= self.data.len() || dst.is_empty() {
            return Ok(0);
        }
        let n = (self.data.len() - start).min(dst.len());
        dst[..n].copy_from_slice(&self.data[start..start + n]);
        self.bytes_read.fetch_add(n as u64, Ordering::Relaxed);
        Ok(n)
    }
}

fn make_plugin_info(
    id: &str,
    magic_offset: u64,
    magic: &[u8],
    priority: i32,
    can_decode: bool,
    can_encode: bool,
) -> CodecInfo {
    CodecInfo {
        id: id.to_owned(),
        display_name: format!("Test plugin {id}"),
        probe: FormatProbe::new(
            "test-probe",
            "image/x-test",
            vec!["tst".to_owned()],
            magic_offset,
            magic.to_vec(),
            None,
        )
        .expect("valid test probe"),
        capabilities: DecodeCapabilities::default(),
        origin: CodecOrigin::NativePlugin,
        can_decode,
        can_encode,
        priority,
    }
}

fn solid_rgba8(w: u32, h: u32, rgba: [u8; 4]) -> DecodedImage {
    DecodedImage::new(
        ImageSpec::new(w, h, PixelFormat::RGBA8).expect("spec"),
        DecodeCapabilities::default(),
        rgba.repeat((w * h) as usize),
    )
    .expect("solid rgba8")
}

/// Simple in-process `TOY1` RGBA8 codec: `b"TOY1" || w:u32le || h:u32le || rgba_pixels`.
const TOY_MAGIC: &[u8; 4] = b"TOY1";

struct ToyPlugin {
    decode_calls: AtomicUsize,
    encode_calls: AtomicUsize,
    preflight_calls: AtomicUsize,
}

impl ToyPlugin {
    fn new() -> Self {
        Self {
            decode_calls: AtomicUsize::new(0),
            encode_calls: AtomicUsize::new(0),
            preflight_calls: AtomicUsize::new(0),
        }
    }
}

impl CodecPlugin for ToyPlugin {
    fn probe(&self, head: &[u8]) -> bool {
        head.starts_with(TOY_MAGIC)
    }

    fn preflight(&self, src: &[u8], _budget: &ResourceBudget) -> ImgResult<PreflightReport> {
        self.preflight_calls.fetch_add(1, Ordering::Relaxed);
        if src.len() < 12 || !src.starts_with(TOY_MAGIC) {
            return Err(ImgError::malformed("invalid TOY1 header", Some(0)));
        }
        let w = u32::from_le_bytes([src[4], src[5], src[6], src[7]]);
        let h = u32::from_le_bytes([src[8], src[9], src[10], src[11]]);
        Ok(PreflightReport {
            container: ContainerKind::Unknown,
            width: Some(w),
            height: Some(h),
            estimated_live_bytes: u64::from(w).saturating_mul(u64::from(h)).saturating_mul(4),
            frames: 1,
            progressive_scans: 0,
            metadata_bytes: 0,
            chunks_or_boxes_inspected: 1,
            orientation: None,
            has_gain_map: false,
        })
    }

    fn decode(&self, src: &[u8], budget: &ResourceBudget) -> ImgResult<DecodedImage> {
        self.decode_calls.fetch_add(1, Ordering::Relaxed);
        let rep = self.preflight(src, budget)?;
        let (w, h) = (rep.width.unwrap(), rep.height.unwrap());
        let spec = ImageSpec::new(w, h, PixelFormat::RGBA8)?;
        budget.check_spec(&spec)?;
        DecodedImage::new(spec, DecodeCapabilities::default(), src[12..].to_vec())
    }

    fn encode(&self, image: &DecodedImage, _budget: &ResourceBudget) -> ImgResult<Vec<u8>> {
        self.encode_calls.fetch_add(1, Ordering::Relaxed);
        if image.pixel_format() != PixelFormat::RGBA8 {
            return Err(ImgError::unsupported("TOY1 only encodes RGBA8", None));
        }
        let mut out = Vec::with_capacity(12 + image.data.len());
        out.extend_from_slice(TOY_MAGIC);
        out.extend_from_slice(&image.width().to_le_bytes());
        out.extend_from_slice(&image.height().to_le_bytes());
        out.extend_from_slice(&image.data);
        Ok(out)
    }
}

type ProbeFn = Box<dyn Fn(&[u8]) -> bool + Send + Sync>;
type PreflightFn = Box<dyn Fn(&[u8]) -> ImgResult<PreflightReport> + Send + Sync>;
type DecodeFn = Box<dyn Fn(&[u8]) -> ImgResult<DecodedImage> + Send + Sync>;
type EncodeFn = Box<dyn Fn(&DecodedImage) -> ImgResult<Vec<u8>> + Send + Sync>;

/// Configurable stub plugin returning a fixed sentinel pixel color when `probe_fn` matches.
struct StubPlugin {
    probe_fn: ProbeFn,
    preflight_fn: PreflightFn,
    decode_fn: DecodeFn,
    encode_fn: Option<EncodeFn>,
    calls: AtomicUsize,
}

impl StubPlugin {
    fn sentinel(magic: &'static [u8], rgba: [u8; 4]) -> Self {
        Self {
            probe_fn: Box::new(move |head| head.starts_with(magic)),
            preflight_fn: Box::new(|_| {
                Ok(PreflightReport {
                    container: ContainerKind::Unknown,
                    width: Some(1),
                    height: Some(1),
                    estimated_live_bytes: 4,
                    frames: 1,
                    progressive_scans: 0,
                    metadata_bytes: 0,
                    chunks_or_boxes_inspected: 1,
                    orientation: None,
                    has_gain_map: false,
                })
            }),
            decode_fn: Box::new(move |_| Ok(solid_rgba8(1, 1, rgba))),
            encode_fn: None,
            calls: AtomicUsize::new(0),
        }
    }
}

impl CodecPlugin for StubPlugin {
    fn probe(&self, head: &[u8]) -> bool {
        (self.probe_fn)(head)
    }

    fn preflight(&self, src: &[u8], _budget: &ResourceBudget) -> ImgResult<PreflightReport> {
        (self.preflight_fn)(src)
    }

    fn decode(&self, src: &[u8], _budget: &ResourceBudget) -> ImgResult<DecodedImage> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        (self.decode_fn)(src)
    }

    fn encode(&self, image: &DecodedImage, _budget: &ResourceBudget) -> ImgResult<Vec<u8>> {
        match &self.encode_fn {
            Some(f) => f(image),
            None => Err(ImgError::unsupported("stub does not encode", None)),
        }
    }
}

#[test]
fn register_and_unregister_validation_and_stale_registry_cleanup() {
    let mut ctx = ImgContext::new(ResourceBudget::strict()).unwrap();
    let toy = Arc::new(ToyPlugin::new());

    // Invalid IDs (empty, whitespace, leading '.', control chars, > 128 bytes).
    let long_id = "a".repeat(129);
    for bad_id in [
        "",
        "   ",
        "bad id",
        ".hidden",
        "bad\nid",
        "bad\0id",
        long_id.as_str(),
    ] {
        let info = make_plugin_info(bad_id, 0, TOY_MAGIC, 0, true, true);
        assert!(
            matches!(
                ctx.register_codec_plugin(info, toy.clone()),
                Err(ImgError::MalformedContainer { .. })
            ),
            "expected rejection for plugin id {bad_id:?}"
        );
    }

    // Builtin origin is reserved.
    let mut builtin_info = make_plugin_info("toy", 0, TOY_MAGIC, 0, true, true);
    builtin_info.origin = CodecOrigin::Builtin;
    assert!(matches!(
        ctx.register_codec_plugin(builtin_info, toy.clone()),
        Err(ImgError::MalformedContainer { .. })
    ));

    // Must enable decode or encode.
    let inert = make_plugin_info("toy", 0, TOY_MAGIC, 0, false, false);
    assert!(matches!(
        ctx.register_codec_plugin(inert, toy.clone()),
        Err(ImgError::MalformedContainer { .. })
    ));

    // Register succeeds; duplicate fails until unregistered.
    let info = make_plugin_info("toy", 0, TOY_MAGIC, 10, true, true);
    ctx.register_codec_plugin(info.clone(), toy.clone())
        .unwrap();
    assert!(
        ctx.register_codec_plugin(info.clone(), toy.clone())
            .is_err()
    );

    let encoded = ctx
        .encode_bytes_as_id(&solid_rgba8(2, 2, [1, 2, 3, 4]), "toy")
        .unwrap();

    // Removing directly via `codecs_mut().unregister` must immediately deactivate the plugin,
    // and re-registering a Builtin descriptor under the same ID must not revive the stale plugin.
    assert!(ctx.codecs_mut().unregister("toy").is_some());
    assert!(matches!(
        ctx.decode_bytes_as_id(&encoded, "toy"),
        Err(ImgError::UnsupportedFeature { .. })
    ));
    let mut fake_builtin = info.clone();
    fake_builtin.origin = CodecOrigin::Builtin;
    ctx.codecs_mut().register(fake_builtin).unwrap();
    assert!(matches!(
        ctx.decode_bytes_as_id(&encoded, "toy"),
        Err(ImgError::UnsupportedFeature { .. })
    ));
    assert!(ctx.codecs_mut().unregister("toy").is_some());

    // Re-registering replaces any stale entry cleanly.
    let replacement = Arc::new(StubPlugin::sentinel(TOY_MAGIC, [9, 8, 7, 6]));
    ctx.register_codec_plugin(info, replacement).unwrap();
    let dec = ctx.decode_bytes_as_id(&encoded, "toy").unwrap();
    assert_eq!(dec.as_bytes(), &[9, 8, 7, 6]);

    // `unregister_codec` removes both metadata and executable plugin.
    assert!(ctx.unregister_codec("toy").is_some());
    assert!(ctx.unregister_codec("toy").is_none());
    assert!(matches!(
        ctx.decode_bytes(&encoded),
        Err(ImgError::UnsupportedFeature { .. })
    ));
}

#[test]
fn in_process_plugin_roundtrip_and_source_dispatch() {
    let mut ctx = ImgContext::new(ResourceBudget::strict()).unwrap();
    let toy = Arc::new(ToyPlugin::new());
    ctx.register_codec_plugin(
        make_plugin_info("toy", 0, TOY_MAGIC, 50, true, true),
        toy.clone(),
    )
    .unwrap();

    let src_img = solid_rgba8(5, 3, [12, 34, 56, 200]);
    let encoded = ctx.encode_bytes_as_id(&src_img, "toy").unwrap();
    assert_eq!(toy.encode_calls.load(Ordering::Relaxed), 1);

    let rep = ctx.probe(&encoded).unwrap();
    assert_eq!((rep.width, rep.height), (Some(5), Some(3)));
    assert_eq!(rep.estimated_live_bytes, 60);

    let dec_auto = ctx.decode_bytes(&encoded).unwrap();
    assert_eq!(dec_auto.dimensions(), (5, 3));
    assert_eq!(dec_auto.as_bytes(), src_img.as_bytes());

    let dec_id = ctx.decode_bytes_as_id(&encoded, "toy").unwrap();
    assert_eq!(dec_id.as_bytes(), src_img.as_bytes());

    // Resident SliceSource and non-slice CountingSource (unknown length, non-seekable).
    let slice_src = SliceSource::new(&encoded);
    assert_eq!(ctx.probe_source(&slice_src).unwrap().width, Some(5));
    let (dec_slice, _) = ctx.decode_source(&slice_src).unwrap();
    assert_eq!(dec_slice.as_bytes(), src_img.as_bytes());

    let non_slice = CountingSource::new(encoded.clone(), false, false);
    assert_eq!(ctx.probe_source(&non_slice).unwrap().height, Some(3));
    let (dec_ns, _) = ctx.decode_source(&non_slice).unwrap();
    assert_eq!(dec_ns.as_bytes(), src_img.as_bytes());

    // Encode-only / decode-only capability enforcement.
    ctx.register_codec_plugin(
        make_plugin_info("toy-dec", 0, TOY_MAGIC, 1, true, false),
        toy.clone(),
    )
    .unwrap();
    ctx.register_codec_plugin(
        make_plugin_info("toy-enc", 0, TOY_MAGIC, 1, false, true),
        toy.clone(),
    )
    .unwrap();
    assert!(matches!(
        ctx.encode_bytes_as_id(&src_img, "toy-dec"),
        Err(ImgError::UnsupportedFeature { .. })
    ));
    assert!(matches!(
        ctx.decode_bytes_as_id(&encoded, "toy-enc"),
        Err(ImgError::UnsupportedFeature { .. })
    ));

    // Oversized plugin header on a > 64 KiB non-slice source aborts BEFORE reading past the
    // 64 KiB preflight header window.
    let mut big_bomb = vec![0u8; PREFLIGHT_HEADER_WINDOW + 128 * 1024];
    big_bomb[..4].copy_from_slice(TOY_MAGIC);
    big_bomb[4..8].copy_from_slice(&50_000u32.to_le_bytes());
    big_bomb[8..12].copy_from_slice(&50_000u32.to_le_bytes());
    let bomb_src = CountingSource::new(big_bomb, true, false);
    let err = ctx.decode_source(&bomb_src).unwrap_err();
    assert!(matches!(
        err,
        ImgError::BudgetExceeded {
            kind: BudgetKind::Width,
            ..
        }
    ));
    assert!(
        bomb_src.bytes_read() <= PREFLIGHT_HEADER_WINDOW as u64,
        "expected early abort within header window, read {} bytes",
        bomb_src.bytes_read()
    );
}

#[cfg(feature = "png")]
#[test]
fn priority_ordering_tie_break_builtin_override_and_streaming_bypass() {
    const PNG_MAGIC: &[u8] = b"\x89PNG\r\n\x1a\n";
    let mut ctx = ImgContext::new(ResourceBudget::strict()).unwrap();
    let png_prio = ctx.codecs().get("png").unwrap().priority;

    // Build a > 64 KiB incompressible PNG so non-slice `decode_source` would normally take the
    // streaming PNG fast path.
    let (w, h) = (160u32, 160u32);
    let mut px = Vec::with_capacity((w * h * 4) as usize);
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    for _ in 0..(w * h * 4) {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        px.push((state >> 24) as u8);
    }
    let orig = DecodedImage::new(
        ImageSpec::new(w, h, PixelFormat::RGBA8).unwrap(),
        DecodeCapabilities::default(),
        px,
    )
    .unwrap();
    let png_bytes = ctx.encode_bytes_as_id(&orig, "PNG").unwrap();
    assert!(png_bytes.len() > PREFLIGHT_HEADER_WINDOW);

    // Lower-priority plugin loses to built-in PNG.
    let low = Arc::new(StubPlugin::sentinel(PNG_MAGIC, [1, 0, 0, 255]));
    ctx.register_codec_plugin(
        make_plugin_info("png-low", 0, PNG_MAGIC, png_prio - 1, true, false),
        low.clone(),
    )
    .unwrap();
    assert_eq!(ctx.decode_bytes(&png_bytes).unwrap().dimensions(), (w, h));
    assert_eq!(low.calls.load(Ordering::Relaxed), 0);

    // Higher-priority plugin whose `probe` returns false falls through to built-in PNG.
    let mut decline = StubPlugin::sentinel(PNG_MAGIC, [2, 0, 0, 255]);
    decline.probe_fn = Box::new(|_| false);
    ctx.register_codec_plugin(
        make_plugin_info("png-decline", 0, PNG_MAGIC, png_prio + 100, true, false),
        Arc::new(decline),
    )
    .unwrap();
    assert_eq!(ctx.decode_bytes(&png_bytes).unwrap().dimensions(), (w, h));

    // Equal-priority plugins tie-break lexicographically by ID (`png-hi-a` beats `png-hi-b`),
    // and override built-in PNG on `probe`, `decode_bytes`, and non-slice `decode_source`.
    let hi_b = Arc::new(StubPlugin::sentinel(PNG_MAGIC, [0, 20, 0, 255]));
    let hi_a = Arc::new(StubPlugin::sentinel(PNG_MAGIC, [10, 0, 0, 255]));
    ctx.register_codec_plugin(
        make_plugin_info("png-hi-b", 0, PNG_MAGIC, png_prio + 10, true, false),
        hi_b,
    )
    .unwrap();
    ctx.register_codec_plugin(
        make_plugin_info("png-hi-a", 0, PNG_MAGIC, png_prio + 10, true, false),
        hi_a.clone(),
    )
    .unwrap();
    assert_eq!(ctx.probe(&png_bytes).unwrap().width, Some(1));
    assert_eq!(
        ctx.decode_bytes(&png_bytes).unwrap().as_bytes(),
        &[10, 0, 0, 255]
    );
    let ns = CountingSource::new(png_bytes.clone(), true, false);
    let (dec_ns, _) = ctx.decode_source(&ns).unwrap();
    assert_eq!(dec_ns.as_bytes(), &[10, 0, 0, 255]);

    // Host B1-B10 preflight still blocks a PNG header bomb before invoking the plugin!
    let bomb = build_png_header_bomb(50_000, 50_000, 8, 6, &[]);
    let before = hi_a.calls.load(Ordering::Relaxed);
    assert!(matches!(
        ctx.decode_bytes(&bomb),
        Err(ImgError::BudgetExceeded { .. })
    ));
    assert!(matches!(
        ctx.decode_bytes_as_id(&bomb, "png-hi-a"),
        Err(ImgError::BudgetExceeded { .. })
    ));
    assert_eq!(hi_a.calls.load(Ordering::Relaxed), before);

    // Removing the high-priority plugins restores built-in PNG; unregistering built-in PNG
    // promotes `png-low` for auto-dispatch and makes `decode_bytes_as_id("png")` fail until
    // replaced by a plugin registered under `"png"` (also reachable via alias `"PNG"`).
    ctx.unregister_codec("png-hi-a");
    ctx.unregister_codec("png-hi-b");
    assert_eq!(ctx.decode_bytes(&png_bytes).unwrap().dimensions(), (w, h));

    ctx.unregister_codec("png");
    assert_eq!(
        ctx.decode_bytes(&png_bytes).unwrap().as_bytes(),
        &[1, 0, 0, 255]
    );
    assert!(matches!(
        ctx.decode_bytes_as_id(&png_bytes, "png"),
        Err(ImgError::UnsupportedFeature { .. })
    ));
    assert!(matches!(
        ctx.encode_bytes_as_id(&orig, "png"),
        Err(ImgError::UnsupportedFeature { .. })
    ));

    let repl = Arc::new(StubPlugin::sentinel(PNG_MAGIC, [77, 88, 99, 255]));
    ctx.register_codec_plugin(
        make_plugin_info("png", 0, PNG_MAGIC, png_prio, true, false),
        repl,
    )
    .unwrap();
    assert_eq!(
        ctx.decode_bytes_as_id(&png_bytes, "PNG")
            .unwrap()
            .as_bytes(),
        &[77, 88, 99, 255]
    );
    assert_eq!(CodecFormat::Png.id(), "png");
}

#[test]
fn host_validates_plugin_preflight_decode_and_encode_outputs() {
    let budget = ResourceBudget {
        max_width: 16,
        max_height: 16,
        max_pixels: 256,
        max_live_bytes: 128,
        max_total_bytes: 256,
        max_frames: 2,
        max_scans: 3,
        max_metadata_bytes: 32,
        max_tile_count: 4,
        max_decompressed_ratio: 4,
        ..ResourceBudget::strict()
    };

    let base_rep = PreflightReport {
        container: ContainerKind::Unknown,
        width: Some(4),
        height: Some(4),
        estimated_live_bytes: 64,
        frames: 1,
        progressive_scans: 0,
        metadata_bytes: 8,
        chunks_or_boxes_inspected: 1,
        orientation: None,
        has_gain_map: false,
    };
    validate_plugin_preflight(&base_rep, &budget).unwrap();

    // Asymmetric dims.
    let mut bad = base_rep.clone();
    bad.height = None;
    assert!(matches!(
        validate_plugin_preflight(&bad, &budget),
        Err(ImgError::MalformedContainer { .. })
    ));

    // Under-claimed estimated_live_bytes for 16x16 = 256 pixels > max_live_bytes (128).
    let mut bad = base_rep.clone();
    bad.width = Some(16);
    bad.height = Some(16);
    bad.estimated_live_bytes = 1;
    assert!(matches!(
        validate_plugin_preflight(&bad, &budget),
        Err(ImgError::BudgetExceeded { .. })
    ));

    // Oversized frames, scans, metadata, estimated_live_bytes.
    for mutate in [
        (|r: &mut PreflightReport| r.frames = 3) as fn(&mut PreflightReport),
        |r| r.progressive_scans = 4,
        |r| r.metadata_bytes = 33,
        |r| r.estimated_live_bytes = 129,
        |r| r.width = Some(17),
    ] {
        let mut r = base_rep.clone();
        mutate(&mut r);
        assert!(matches!(
            validate_plugin_preflight(&r, &budget),
            Err(ImgError::BudgetExceeded { .. })
        ));
    }

    // DecodedImage checks.
    let ok_img = solid_rgba8(4, 4, [1, 2, 3, 4]); // 64 bytes
    validate_plugin_image(&ok_img, &budget).unwrap();

    let mut short = ok_img.clone();
    short.data.pop();
    assert!(matches!(
        validate_plugin_image(&short, &budget),
        Err(ImgError::MalformedContainer { .. })
    ));

    let mut zero_frames = ok_img.clone();
    zero_frames.spec.frame_count = 0;
    assert!(validate_plugin_image(&zero_frames, &budget).is_err());

    let mut zero_tile = ok_img.clone();
    zero_tile.capabilities.tile_grid = Some((0, 2));
    assert!(matches!(
        validate_plugin_image(&zero_tile, &budget),
        Err(ImgError::MalformedContainer { .. })
    ));

    let mut many_tiles = ok_img.clone();
    many_tiles.capabilities.tile_grid = Some((3, 2));
    assert!(matches!(
        validate_plugin_image(&many_tiles, &budget),
        Err(ImgError::BudgetExceeded { .. })
    ));

    // ICC + EXIF combined > max_metadata_bytes (32).
    let mut big_meta = ok_img.clone();
    big_meta.spec.color.icc_profile = Some(Arc::from([0u8; 20].as_slice()));
    big_meta.spec.exif = Some(Arc::from([0u8; 13].as_slice()));
    assert!(matches!(
        validate_plugin_image(&big_meta, &budget),
        Err(ImgError::BudgetExceeded { .. })
    ));

    // Pixels (112) + ICC (24 <= 32) = 136 > max_live_bytes (128).
    let mut combined_over = solid_rgba8(7, 4, [5, 6, 7, 8]);
    combined_over.spec.color.icc_profile = Some(Arc::from([0u8; 24].as_slice()));
    assert!(matches!(
        validate_plugin_image(&combined_over, &budget),
        Err(ImgError::BudgetExceeded { .. })
    ));

    // GainMap attached while `spec.has_gain_map == false`.
    let mut gm_img = ok_img.clone();
    gm_img.gain_map = Some(GainMap {
        kind: GainMapKind::Iso21496,
        image_format: GainMapImageFormat::Av1,
        image_data: Arc::from([1u8; 8].as_slice()),
        width: Some(2),
        height: Some(2),
        iso_21496: Some(Arc::from([0u8; 4].as_slice())),
        xmp: None,
        primary_xmp: None,
        av1c: None,
    });
    assert!(matches!(
        validate_plugin_image(&gm_img, &budget),
        Err(ImgError::MalformedContainer { .. })
    ));
    gm_img.spec.has_gain_map = true;
    validate_plugin_image(&gm_img, &budget).unwrap();
    gm_img.gain_map.as_mut().unwrap().width = Some(32);
    assert!(matches!(
        validate_plugin_image(&gm_img, &budget),
        Err(ImgError::BudgetExceeded { .. })
    ));

    // ImgContext enforces decompression ratio on decode and max_live_bytes on encode.
    let mut ctx = ImgContext::new(budget).unwrap();
    let mut rogue = StubPlugin::sentinel(b"ROGU", [0; 4]);
    rogue.decode_fn = Box::new(|_| Ok(solid_rgba8(4, 4, [9; 4]))); // 64 B out
    rogue.encode_fn = Some(Box::new(|_| Ok(vec![0u8; 129]))); // > max_live_bytes (128)
    ctx.register_codec_plugin(
        make_plugin_info("rogue", 0, b"ROGU", 10, true, true),
        Arc::new(rogue),
    )
    .unwrap();

    // 4 B input -> 64 B output (ratio 16 > 4).
    assert!(matches!(
        ctx.decode_bytes(b"ROGU"),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::DecompressedRatio,
            ..
        })
    ));
    // 16 B input -> 64 B output (ratio 4 <= 4).
    assert_eq!(
        ctx.decode_bytes(b"ROGU0123456789ab").unwrap().dimensions(),
        (4, 4)
    );
    // Gain-map payload bytes count toward the decompression ratio (16 B -> 4 + 80 = 84 B > 64 B).
    let mut rogue_gm = StubPlugin::sentinel(b"RGGM", [0; 4]);
    rogue_gm.decode_fn = Box::new(|_| {
        let mut img = solid_rgba8(1, 1, [9; 4]);
        img.spec.has_gain_map = true;
        img.gain_map = Some(GainMap {
            kind: GainMapKind::Iso21496,
            image_format: GainMapImageFormat::Av1,
            image_data: Arc::from([1u8; 80].as_slice()),
            width: Some(1),
            height: Some(1),
            iso_21496: None,
            xmp: None,
            primary_xmp: None,
            av1c: None,
        });
        Ok(img)
    });
    ctx.register_codec_plugin(
        make_plugin_info("rogue-gm", 0, b"RGGM", 10, true, false),
        Arc::new(rogue_gm),
    )
    .unwrap();
    assert!(matches!(
        ctx.decode_bytes(b"RGGM0123456789ab"),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::DecompressedRatio,
            ..
        })
    ));
    // Encode rejects oversized output and malformed input image.
    assert!(matches!(
        ctx.encode_bytes_as_id(&ok_img, "rogue"),
        Err(ImgError::BudgetExceeded { .. })
    ));
    assert!(matches!(
        ctx.encode_bytes_as_id(&short, "rogue"),
        Err(ImgError::MalformedContainer { .. })
    ));
}

#[cfg(not(target_arch = "wasm32"))]
mod subprocess_ipc {
    use super::*;
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::process::Command;
    use std::sync::OnceLock;
    use std::time::Duration;

    use libimg::plugin::{
        MAX_STDERR_BYTES, PLUGIN_IPC_HEADER_LEN, PLUGIN_IPC_MAGIC, PLUGIN_IPC_VERSION,
        validate_spdx_expression,
    };
    use libimg::{PluginLimits, PluginManifest, SubprocessCodecPlugin};

    const LMGX_MAGIC: &[u8; 6] = b"LMGX\x01\x00";

    fn workspace_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(Path::parent)
            .expect("workspace root")
            .to_path_buf()
    }

    fn ensure_example_plugin_bin() -> &'static PathBuf {
        static BIN: OnceLock<PathBuf> = OnceLock::new();
        BIN.get_or_init(|| {
            let exe = std::env::current_exe().expect("current_exe");
            let profile_dir = exe
                .ancestors()
                .skip(1)
                .find(|dir| {
                    matches!(
                        dir.file_name().and_then(|s| s.to_str()),
                        Some("deps" | "build")
                    )
                })
                .and_then(Path::parent)
                .expect("cargo profile dir");
            let target_dir = profile_dir
                .parent()
                .expect("cargo target dir")
                .join("plugin-example-target");
            let manifest = workspace_root().join("plugins/libimg-plugin-example/Cargo.toml");
            let cargo = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
            let out = Command::new(cargo)
                .args(["build", "--offline", "--locked", "--manifest-path"])
                .arg(&manifest)
                .arg("--target-dir")
                .arg(&target_dir)
                .output()
                .expect("spawn cargo build for libimg-plugin-example");
            assert!(
                out.status.success(),
                "building libimg-plugin-example failed ({}):\nstdout:\n{}\nstderr:\n{}",
                out.status,
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr),
            );
            let bin_name = if cfg!(target_os = "windows") {
                "libimg-plugin-example.exe"
            } else {
                "libimg-plugin-example"
            };
            let bin = target_dir.join("debug").join(bin_name);
            assert!(bin.is_file(), "missing plugin binary at {}", bin.display());
            bin
        })
    }

    fn lmgx_manifest(executable: PathBuf) -> PluginManifest {
        PluginManifest {
            id: "lmgx".to_owned(),
            display_name: "LMGX Reference IPC Plugin".to_owned(),
            version: "0.1.0".to_owned(),
            license: "MIT OR Apache-2.0".to_owned(),
            executable,
            args: Vec::new(),
            probe: FormatProbe::new(
                "lmgx",
                "image/x-lmgx",
                vec!["lmgx".to_owned()],
                0,
                LMGX_MAGIC.to_vec(),
                None,
            )
            .expect("valid lmgx probe"),
            capabilities: DecodeCapabilities::default(),
            can_decode: true,
            can_encode: true,
            priority: 50,
        }
    }

    fn python_plugin(script: &str, limits: PluginLimits) -> SubprocessCodecPlugin {
        let python = std::env::var_os("PYO3_PYTHON").unwrap_or_else(|| "python3".into());
        let mut manifest = lmgx_manifest(PathBuf::from(python));
        manifest.id = "py-adv".to_owned();
        manifest.args = vec![
            "-B".to_owned(),
            "-S".to_owned(),
            "-c".to_owned(),
            script.to_owned(),
        ];
        manifest.probe = FormatProbe::new(
            "py-adv",
            "image/x-py-adv",
            vec!["adv".to_owned()],
            0,
            b"ADV1".to_vec(),
            None,
        )
        .expect("valid adv probe");
        SubprocessCodecPlugin::new(manifest, limits).expect("valid adversarial plugin manifest")
    }

    #[test]
    fn spdx_manifest_and_limits_validation() {
        assert_eq!(PLUGIN_IPC_MAGIC, *b"LIPC");
        assert_eq!(PLUGIN_IPC_VERSION, 1);
        assert_eq!(PLUGIN_IPC_HEADER_LEN, 12);

        for valid in [
            "MIT",
            "Apache-2.0",
            "MIT OR Apache-2.0",
            "Apache-2.0 WITH LLVM-exception",
            "(MIT AND BSD-3-Clause) OR LicenseRef-custom-1",
            "Apache-2.0+",
            "DocumentRef-foo:LicenseRef-bar",
        ] {
            validate_spdx_expression(valid)
                .unwrap_or_else(|e| panic!("expected valid SPDX {valid:?}: {e}"));
        }

        let too_long = "A".repeat(257);
        let too_deep = format!("{}MIT{}", "(".repeat(33), ")".repeat(33));
        for invalid in [
            "",
            "   ",
            "MIT OR",
            "OR MIT",
            "MIT AND AND BSD-3-Clause",
            "(MIT",
            "MIT)",
            "()",
            "MIT WITH",
            "MIT WITH MIT+",
            "MIT WITH LicenseRef-foo",
            "MIT WITH DocumentRef-a:LicenseRef-b",
            "MIT BSD-3-Clause",
            "mit or apache",
            "MIT; echo nope",
            "LicenseRef-",
            "LicenseRef-foo+",
            "DocumentRef-only",
            "DocumentRef-:LicenseRef-bar",
            "NONE",
            "NOASSERTION",
            too_long.as_str(),
            too_deep.as_str(),
        ] {
            assert!(
                validate_spdx_expression(invalid).is_err(),
                "expected invalid SPDX {invalid:?}"
            );
        }

        let base = lmgx_manifest(PathBuf::from("/bin/false"));
        base.validate().unwrap();
        assert_eq!(base.to_codec_info().origin, CodecOrigin::NativePlugin);

        for mutate in [
            (|m: &mut PluginManifest| m.id.clear()) as fn(&mut PluginManifest),
            |m| m.display_name = "  ".to_owned(),
            |m| m.version.clear(),
            |m| m.license.clear(),
            |m| m.executable = PathBuf::new(),
            |m| {
                m.can_decode = false;
                m.can_encode = false;
            },
            |m| m.capabilities.tile_grid = Some((4, 0)),
        ] {
            let mut m = base.clone();
            mutate(&mut m);
            assert!(m.validate().is_err());
        }

        let strict = ResourceBudget::strict();
        let derived = PluginLimits::from_budget(&strict).unwrap();
        assert_eq!(derived.max_request_bytes, strict.max_live_bytes);
        assert_eq!(derived.max_response_bytes, strict.max_live_bytes);
        assert_eq!(derived.max_metadata_bytes, strict.max_metadata_bytes);
        assert_eq!(derived.timeout, Duration::from_millis(strict.max_wall_ms));

        let tight_budget = ResourceBudget {
            max_live_bytes: 4096,
            max_total_bytes: 8192,
            max_metadata_bytes: 512,
            max_wall_ms: 250,
            ..strict
        };
        let clamped = derived.clamped_to_budget(&tight_budget).unwrap();
        assert_eq!(clamped.max_request_bytes, 4096);
        assert_eq!(clamped.max_response_bytes, 4096);
        assert_eq!(clamped.max_metadata_bytes, 512);
        assert_eq!(clamped.timeout, Duration::from_millis(250));

        for mutate in [
            (|l: &mut PluginLimits| l.max_request_bytes = 0) as fn(&mut PluginLimits),
            |l| l.max_response_bytes = 0,
            |l| l.max_metadata_bytes = 0,
            |l| l.max_stderr_bytes = MAX_STDERR_BYTES + 1,
            |l| l.timeout = Duration::ZERO,
        ] {
            let mut l = derived;
            mutate(&mut l);
            assert!(l.validate().is_err());
        }
    }

    #[test]
    fn example_ipc_plugin_end_to_end_via_img_context() {
        let bin = ensure_example_plugin_bin().clone();
        let budget = ResourceBudget::strict();
        let limits = PluginLimits::from_budget(&budget).unwrap();
        let plugin =
            Arc::new(SubprocessCodecPlugin::new(lmgx_manifest(bin.clone()), limits).unwrap());

        // In-process probe does not spawn (even for a nonexistent path).
        let ghost = SubprocessCodecPlugin::new(
            lmgx_manifest(PathBuf::from("/nonexistent/libimg-plugin-missing")),
            limits,
        )
        .unwrap();
        assert!(ghost.probe(LMGX_MAGIC));
        assert!(!ghost.probe(b"PNG\0\0\0"));
        assert!(matches!(
            ghost.decode(LMGX_MAGIC, &budget),
            Err(ImgError::IoError { .. })
        ));

        // Explicit IPC probe.
        assert!(plugin.probe_ipc(LMGX_MAGIC, &budget).unwrap());
        assert!(!plugin.probe_ipc(b"not-lmgx", &budget).unwrap());

        let mut ctx = ImgContext::new(budget.clone()).unwrap();
        ctx.register_codec_plugin(plugin.codec_info(), plugin.clone())
            .unwrap();

        // 1. RGBA8 with Display P3, Linear, Premultiplied, Orientation::Rotate90, ICC, and EXIF.
        let mut spec = ImageSpec::new(6, 4, PixelFormat::RGBA8).unwrap();
        let icc: Vec<u8> = (0..48u8).map(|i| i.wrapping_mul(3)).collect();
        let exif: Vec<u8> = b"II*\x00\x08\x00\x00\x00\x00\x00\x00\x00\x00\x00".to_vec();
        spec.color = ColorInfo {
            primaries: Primaries::DisplayP3,
            transfer: TransferFn::Linear,
            alpha: AlphaMode::Premultiplied,
            cicp: None,
            icc_profile: Some(Arc::from(icc.as_slice())),
        };
        spec.orientation = Some(Orientation::Rotate90);
        spec.exif = Some(Arc::from(exif.as_slice()));
        let pixels: Vec<u8> = (0..(6 * 4 * 4)).map(|i| (i * 7 + 5) as u8).collect();
        let img = DecodedImage::new(spec, DecodeCapabilities::default(), pixels.clone()).unwrap();

        let encoded = ctx.encode_bytes_as_id(&img, "lmgx").unwrap();
        assert!(encoded.starts_with(LMGX_MAGIC));

        let rep = ctx.probe(&encoded).unwrap();
        assert_eq!((rep.width, rep.height), (Some(6), Some(4)));
        assert_eq!(rep.frames, 1);
        assert_eq!(rep.orientation, Some(Orientation::Rotate90));
        assert_eq!(rep.metadata_bytes, (icc.len() + exif.len()) as u64);
        assert!(!rep.has_gain_map);

        let dec = ctx.decode_bytes(&encoded).unwrap();
        assert_eq!(dec.dimensions(), (6, 4));
        assert_eq!(dec.pixel_format(), PixelFormat::RGBA8);
        assert_eq!(dec.as_bytes(), pixels.as_slice());
        assert_eq!(dec.spec.color.primaries, Primaries::DisplayP3);
        assert_eq!(dec.spec.color.transfer, TransferFn::Linear);
        assert_eq!(dec.spec.color.alpha, AlphaMode::Premultiplied);
        assert_eq!(dec.spec.orientation, Some(Orientation::Rotate90));
        assert_eq!(dec.spec.color.icc_profile.as_deref(), Some(icc.as_slice()));
        assert_eq!(dec.spec.exif.as_deref(), Some(exif.as_slice()));

        assert_eq!(
            ctx.decode_bytes_as_id(&encoded, "lmgx").unwrap().as_bytes(),
            pixels.as_slice()
        );

        let ns = CountingSource::new(encoded.clone(), false, false);
        assert_eq!(ctx.probe_source(&ns).unwrap().width, Some(6));
        let (dec_ns, _) = ctx.decode_source(&ns).unwrap();
        assert_eq!(dec_ns.as_bytes(), pixels.as_slice());

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sample.lmgx");
        fs::write(&path, &encoded).unwrap();
        assert_eq!(ctx.open(&path).unwrap().as_bytes(), pixels.as_slice());

        // 2. GRAY8, RGB8, and RGBA16 round-trips.
        for (fmt, w, h) in [
            (PixelFormat::GRAY8, 5, 3),
            (PixelFormat::RGB8, 3, 4),
            (PixelFormat::RGBA16, 4, 2),
        ] {
            let s = ImageSpec::new(w, h, fmt).unwrap();
            let data: Vec<u8> = (0..s.buffer_bytes().unwrap())
                .map(|i| ((i * 31 + 13) & 0xFF) as u8)
                .collect();
            let src = DecodedImage::new(s, DecodeCapabilities::default(), data.clone()).unwrap();
            let blob = ctx.encode_bytes_as_id(&src, "lmgx").unwrap();
            let rt = ctx.decode_bytes(&blob).unwrap();
            assert_eq!(rt.pixel_format(), fmt);
            assert_eq!(rt.as_bytes(), data.as_slice());
        }

        // 3. Unsupported F32 encode and GainMap encode rejection.
        let f32_img = DecodedImage::new(
            ImageSpec::new(1, 1, PixelFormat::RGBA_F32).unwrap(),
            DecodeCapabilities::default(),
            vec![0u8; 16],
        )
        .unwrap();
        assert!(matches!(
            ctx.encode_bytes_as_id(&f32_img, "lmgx"),
            Err(ImgError::UnsupportedFeature { .. })
        ));

        let mut gm_img = solid_rgba8(1, 1, [1, 2, 3, 4]);
        gm_img.spec.has_gain_map = true;
        gm_img.gain_map = Some(GainMap {
            kind: GainMapKind::Iso21496,
            image_format: GainMapImageFormat::Av1,
            image_data: Arc::from([1u8, 2, 3].as_slice()),
            width: Some(1),
            height: Some(1),
            iso_21496: None,
            xmp: None,
            primary_xmp: None,
            av1c: None,
        });
        assert!(matches!(
            ghost.encode(&gm_img, &budget),
            Err(ImgError::UnsupportedFeature { .. })
        ));

        // 4. Truncated input, tight width, tight metadata, and tight max_request_bytes.
        assert!(matches!(
            ctx.decode_bytes(&encoded[..10]),
            Err(ImgError::MalformedContainer { .. })
        ));

        let narrow = ResourceBudget {
            max_width: 4,
            ..budget.clone()
        };
        assert!(matches!(
            plugin.decode(&encoded, &narrow),
            Err(ImgError::BudgetExceeded { .. })
        ));

        let tiny_meta = ResourceBudget {
            max_metadata_bytes: 16,
            ..budget.clone()
        };
        assert!(matches!(
            plugin.decode(&encoded, &tiny_meta),
            Err(ImgError::BudgetExceeded { .. })
        ));

        let tiny_req_limits = PluginLimits {
            max_request_bytes: 32,
            ..limits
        };
        let tiny_req = SubprocessCodecPlugin::new(lmgx_manifest(bin), tiny_req_limits).unwrap();
        assert!(matches!(
            tiny_req.decode(&encoded, &budget),
            Err(ImgError::BudgetExceeded {
                kind: BudgetKind::BytesRead,
                ..
            })
        ));

        // 5. Unregister disables dispatch.
        assert!(ctx.unregister_codec("lmgx").is_some());
        assert!(matches!(
            ctx.decode_bytes(&encoded),
            Err(ImgError::UnsupportedFeature { .. })
        ));
    }

    #[test]
    fn subprocess_ipc_enforces_framing_bounds_stderr_and_timeouts() {
        let budget = ResourceBudget {
            max_width: 32,
            max_height: 32,
            max_live_bytes: 64 * 1024,
            max_total_bytes: 128 * 1024,
            max_metadata_bytes: 64,
            max_decompressed_ratio: 4,
            ..ResourceBudget::strict()
        };
        let limits = PluginLimits {
            max_stderr_bytes: 256,
            timeout: Duration::from_secs(5),
            ..PluginLimits::from_budget(&budget).unwrap()
        };
        let input = b"ADV10123456789ab"; // 16 bytes

        // Bad magic, non-zero flags, unknown status -> MalformedContainer; bad version -> UnsupportedFeature.
        for script in [
            "import sys; sys.stdout.buffer.write(b'NOPE\\x01\\x00\\x00\\x00\\x00\\x00\\x00\\x00')",
            "import sys; sys.stdout.buffer.write(b'LIPC\\x01\\x00\\x00\\x01\\x00\\x00\\x00\\x00')",
            "import sys; sys.stdout.buffer.write(b'LIPC\\x01\\x00\\x09\\x00\\x00\\x00\\x00\\x00')",
        ] {
            let err = python_plugin(script, limits)
                .decode(input, &budget)
                .unwrap_err();
            assert!(
                matches!(err, ImgError::MalformedContainer { .. }),
                "unexpected error for {script}: {err:?}"
            );
        }
        let bad_ver = python_plugin(
            "import sys; sys.stdout.buffer.write(b'LIPC\\x02\\x00\\x00\\x00\\x00\\x00\\x00\\x00')",
            limits,
        );
        assert!(matches!(
            bad_ver.decode(input, &budget),
            Err(ImgError::UnsupportedFeature { .. })
        ));

        // Oversized frame length (u32::MAX) rejected immediately before reading payload.
        let oversized = python_plugin(
            "import sys, time; sys.stdout.buffer.write(b'LIPC\\x01\\x00\\x00\\x00\\xff\\xff\\xff\\xff'); sys.stdout.buffer.flush(); time.sleep(30)",
            limits,
        );
        assert!(matches!(
            oversized.decode(input, &budget),
            Err(ImgError::BudgetExceeded { .. })
        ));

        // Truncated payload and trailing byte after valid probe frame.
        let trunc = python_plugin(
            "import sys; sys.stdout.buffer.write(b'LIPC\\x01\\x00\\x00\\x00\\x2c\\x00\\x00\\x00short')",
            limits,
        );
        assert!(matches!(
            trunc.preflight(input, &budget),
            Err(ImgError::IoError { .. })
        ));

        let trailing = python_plugin(
            "import sys; sys.stdout.buffer.write(b'LIPC\\x01\\x00\\x00\\x00\\x01\\x00\\x00\\x00\\x01X')",
            limits,
        );
        assert!(matches!(
            trailing.probe_ipc(input, &budget),
            Err(ImgError::MalformedContainer { .. })
        ));

        // Early stdin close (BrokenPipe) + typed error status mapping (1..=4).
        let big_input = vec![b'A'; 16 * 1024];
        let early_err = python_plugin(
            "import sys, struct; sys.stdin.close(); msg=b'bad'; sys.stdout.buffer.write(struct.pack('<4sHBBI', b'LIPC', 1, 1, 0, len(msg)) + msg)",
            limits,
        );
        assert!(matches!(
            early_err.decode(&big_input, &budget),
            Err(ImgError::MalformedContainer { .. })
        ));
        let unsup = python_plugin(
            "import sys, struct; msg=b'no'; sys.stdout.buffer.write(struct.pack('<4sHBBI', b'LIPC', 1, 2, 0, len(msg)) + msg)",
            limits,
        );
        assert!(matches!(
            unsup.decode(input, &budget),
            Err(ImgError::UnsupportedFeature { .. })
        ));
        let over_budget = python_plugin(
            "import sys, struct; msg=b'big'; sys.stdout.buffer.write(struct.pack('<4sHBBI', b'LIPC', 1, 3, 0, len(msg)) + msg)",
            limits,
        );
        assert!(matches!(
            over_budget.decode(input, &budget),
            Err(ImgError::BudgetExceeded { .. })
        ));
        let io_err = python_plugin(
            "import sys, struct; msg=b'io'; sys.stdout.buffer.write(struct.pack('<4sHBBI', b'LIPC', 1, 4, 0, len(msg)) + msg)",
            limits,
        );
        assert!(matches!(
            io_err.decode(input, &budget),
            Err(ImgError::IoError { .. })
        ));

        // Non-zero exit with 128 KiB stderr drains without deadlock and truncates captured text.
        let noisy_exit = python_plugin(
            "import sys; sys.stderr.buffer.write(b'E' * 131072); sys.stderr.buffer.flush(); sys.stdout.buffer.write(b'LIPC\\x01\\x00\\x00\\x00\\x01\\x00\\x00\\x00\\x01'); sys.stdout.buffer.flush(); sys.exit(7)",
            limits,
        );
        match noisy_exit.probe_ipc(input, &budget) {
            Err(ImgError::IoError { message, .. }) => {
                assert!(message.contains("non-zero status"), "{message}");
                assert!(
                    message.len() < 1024,
                    "stderr was not bounded: {}",
                    message.len()
                );
            }
            other => panic!("expected IoError, got {other:?}"),
        }

        // Preflight with has_dims=0 and non-zero width rejected.
        let bad_pf = python_plugin(
            "import sys, struct; p=struct.pack('<BBBBIIIIQQQ', 0,0,0,0, 4,0, 1,0, 0,0,1); sys.stdout.buffer.write(struct.pack('<4sHBBI', b'LIPC', 1, 0, 0, len(p)) + p)",
            limits,
        );
        assert!(matches!(
            bad_pf.preflight(input, &budget),
            Err(ImgError::MalformedContainer { .. })
        ));

        // Decode header: pixel_len mismatch, non-zero reserved byte, metadata > cap, ratio bomb,
        // and dimension bomb (all rejected before reading pixel bytes).
        let make_hdr_script = |w: u32, h: u32, reserved: u8, icc_len: u32, px_len: u32| {
            let payload_len = 36 + icc_len + px_len;
            format!(
                "import sys, struct; \
                 h=struct.pack('<II12BIIII', {w}, {h}, 3, 0, 8, 0, 1, 0, 1, 0, 0, 0, 0, {reserved}, 1, {icc_len}, 0, {px_len}); \
                 sys.stdout.buffer.write(struct.pack('<4sHBBI', b'LIPC', 1, 0, 0, {payload_len}) + h); \
                 sys.stdout.buffer.flush()"
            )
        };
        assert!(matches!(
            python_plugin(&make_hdr_script(2, 2, 0, 0, 8), limits).decode(input, &budget),
            Err(ImgError::MalformedContainer { .. })
        ));
        assert!(matches!(
            python_plugin(&make_hdr_script(1, 1, 1, 0, 4), limits).decode(input, &budget),
            Err(ImgError::MalformedContainer { .. })
        ));
        assert!(matches!(
            python_plugin(&make_hdr_script(1, 1, 0, 128, 4), limits).decode(input, &budget),
            Err(ImgError::BudgetExceeded { .. })
        ));
        // 8x8 RGBA8 = 256 B vs 16 B input (ratio 16 > 4).
        assert!(matches!(
            python_plugin(&make_hdr_script(8, 8, 0, 0, 256), limits).decode(input, &budget),
            Err(ImgError::BudgetExceeded {
                kind: BudgetKind::DecompressedRatio,
                ..
            })
        ));
        // 64x1 RGBA8 exceeds max_width (32).
        assert!(matches!(
            python_plugin(&make_hdr_script(64, 1, 0, 0, 256), limits).decode(input, &budget),
            Err(ImgError::BudgetExceeded {
                kind: BudgetKind::Width,
                ..
            })
        ));

        // Timeout (both silent hang and hang-after-closing-stdout) kills and reaps the child.
        let dir = tempfile::tempdir().unwrap();
        let short_limits = PluginLimits {
            timeout: Duration::from_millis(1500),
            ..limits
        };
        for (name, body) in [
            ("hang", "time.sleep(60)"),
            (
                "hang_after_eof",
                "sys.stdout.buffer.write(b'LIPC\\x01\\x00\\x00\\x00\\x01\\x00\\x00\\x00\\x01'); sys.stdout.buffer.flush(); os.close(1); time.sleep(60)",
            ),
        ] {
            let pid_path = dir.path().join(format!("{name}.pid"));
            let script = format!(
                "import os, sys, time; f=open({:?}, 'w'); f.write(str(os.getpid())); f.close(); {body}",
                pid_path.to_str().unwrap()
            );
            let err = python_plugin(&script, short_limits)
                .probe_ipc(input, &budget)
                .unwrap_err();
            assert!(
                matches!(
                    err,
                    ImgError::BudgetExceeded {
                        kind: BudgetKind::WallMs,
                        ..
                    }
                ),
                "{name}: expected WallMs timeout, got {err:?}"
            );
            #[cfg(target_os = "linux")]
            {
                let pid_str = fs::read_to_string(&pid_path)
                    .unwrap_or_else(|e| panic!("{name}: missing child pid file: {e}"));
                let pid: u32 = pid_str
                    .trim()
                    .parse()
                    .unwrap_or_else(|e| panic!("{name}: invalid pid {pid_str:?}: {e}"));
                assert!(
                    !Path::new(&format!("/proc/{pid}")).exists(),
                    "{name}: child pid {pid} was not killed and reaped"
                );
            }
        }
    }
}
