use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use libimg::core::IoErrorKind;
use libimg::ir::from_rect;
use libimg::{
    AlphaPrecision, BitDepth, BorderMode, BudgetKind, ByteSource, ChannelLayout, CodecFormat,
    ColorInfo, ContainerKind, DecodeCapabilities, DecodedImage, ImagePipelineExt, ImageSpec,
    ImgContext, ImgError, ImgResult, Mask, MaskBuilder, Op, OpChain, Pipeline, PixelFormat,
    RectU32, ResourceBudget, SampleType, SeekTier, SequentialExecutor, SliceSource, SpatialOp,
    TileExecutor, probe, probe_source,
};

fn make_rgba8(width: u32, height: u32) -> DecodedImage {
    let mut data = Vec::with_capacity((width as usize) * (height as usize) * 4);
    for y in 0..height {
        for x in 0..width {
            data.push(((x * 11 + y * 5 + 17) & 0xFF) as u8);
            data.push(((x * 7 + y * 13 + 43) & 0xFF) as u8);
            data.push(((x * 19 + y * 3 + 91) & 0xFF) as u8);
            data.push((64 + ((x * 5 + y * 9) % 192)) as u8);
        }
    }
    let mut spec = ImageSpec::new(width, height, PixelFormat::RGBA8).unwrap();
    spec.color = ColorInfo::srgb();
    DecodedImage::new(spec, DecodeCapabilities::default(), data).unwrap()
}

fn make_rgb8(width: u32, height: u32) -> DecodedImage {
    let mut data = Vec::with_capacity((width as usize) * (height as usize) * 3);
    for y in 0..height {
        for x in 0..width {
            data.push(((x * 17 + y * 3) & 0xFF) as u8);
            data.push(((x * 5 + y * 23) & 0xFF) as u8);
            data.push(((x * 13 + y * 11) & 0xFF) as u8);
        }
    }
    let spec = ImageSpec::new(width, height, PixelFormat::RGB8).unwrap();
    DecodedImage::new(spec, DecodeCapabilities::default(), data).unwrap()
}

fn make_partial_alpha_mask(width: u32, height: u32, budget: &ResourceBudget) -> Mask {
    let mut builder = MaskBuilder::new((width, height), AlphaPrecision::U8, budget).unwrap();
    for y in 0..height {
        for x in 0..width {
            // Leave x >= 64 empty when multi-tile; ramp alpha across tile 0 including 0 and 255.
            if x >= 64 {
                continue;
            }
            let a8: u8 = if x == 0 {
                0
            } else if x == 1 {
                255
            } else {
                ((x * 37 + y * 19) % 256) as u8
            };
            let a16 = (u16::from(a8) << 8) | u16::from(a8);
            builder.set_pixel_alpha_u16(x, y, a16).unwrap();
        }
    }
    builder.build(budget).unwrap()
}

struct CountingSource {
    data: Vec<u8>,
    known_len: bool,
    max_chunk: usize,
    bytes_read: AtomicU64,
    calls: AtomicUsize,
    eintr_once: AtomicBool,
    overreport: bool,
}

impl CountingSource {
    fn new(data: Vec<u8>, known_len: bool, max_chunk: usize) -> Self {
        Self {
            data,
            known_len,
            max_chunk,
            bytes_read: AtomicU64::new(0),
            calls: AtomicUsize::new(0),
            eintr_once: AtomicBool::new(false),
            overreport: false,
        }
    }
}

impl ByteSource for CountingSource {
    fn len(&self) -> Option<u64> {
        self.known_len.then_some(self.data.len() as u64)
    }

    fn is_seekable(&self) -> bool {
        false
    }

    fn read_at(&self, offset: u64, dst: &mut [u8]) -> ImgResult<usize> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        if self.overreport {
            return Ok(dst.len() + 1);
        }
        if self.eintr_once.swap(false, Ordering::Relaxed) {
            return Err(ImgError::IoError {
                io_kind: IoErrorKind::Interrupted,
                message: "simulated EINTR".to_owned(),
                offset: Some(offset),
            });
        }
        let Ok(off) = usize::try_from(offset) else {
            return Ok(0);
        };
        if off >= self.data.len() {
            return Ok(0);
        }
        let n = (self.data.len() - off).min(dst.len()).min(self.max_chunk);
        dst[..n].copy_from_slice(&self.data[off..off + n]);
        self.bytes_read.fetch_add(n as u64, Ordering::Relaxed);
        Ok(n)
    }
}

struct CountingExecutor {
    band_calls: AtomicUsize,
}

impl CountingExecutor {
    fn new() -> Self {
        Self {
            band_calls: AtomicUsize::new(0),
        }
    }
}

impl TileExecutor for CountingExecutor {
    fn max_workers(&self) -> usize {
        1
    }

    fn for_each_tile_row(&self, tile_rows: u32, f: &(dyn Fn(u32) + Send + Sync)) {
        for ty in 0..tile_rows {
            f(ty);
        }
    }

    fn for_each_mut_band<T: Send>(
        &self,
        bands: &mut [T],
        f: &(dyn Fn(usize, &mut T) + Send + Sync),
    ) {
        self.band_calls.fetch_add(1, Ordering::Relaxed);
        for (idx, band) in bands.iter_mut().enumerate() {
            f(idx, band);
        }
    }

    fn try_for_each_mut_band<T: Send>(
        &self,
        bands: &mut [T],
        f: &(dyn Fn(usize, &mut T) -> ImgResult<()> + Send + Sync),
    ) -> ImgResult<()> {
        self.band_calls.fetch_add(1, Ordering::Relaxed);
        for (idx, band) in bands.iter_mut().enumerate() {
            f(idx, band)?;
        }
        Ok(())
    }
}

#[test]
fn decoded_image_accessors_match_spec_and_payload() {
    let rgba = make_rgba8(19, 7);
    assert_eq!(rgba.width(), 19);
    assert_eq!(rgba.height(), 7);
    assert_eq!(rgba.dimensions(), (19, 7));
    assert_eq!(rgba.pixel_format(), PixelFormat::RGBA8);
    assert_eq!(rgba.sample_type(), SampleType::U8);
    assert_eq!(rgba.channel_layout(), ChannelLayout::Rgba);
    assert_eq!(rgba.bit_depth(), BitDepth::B8);
    assert!(!rgba.is_planar());
    assert_eq!(rgba.frame_count(), 1);
    assert_eq!(rgba.as_bytes(), rgba.data.as_slice());
    assert_eq!(rgba.spec(), &rgba.spec);
    assert_eq!(rgba.capabilities(), &rgba.capabilities);

    let planar_fmt = PixelFormat::new(ChannelLayout::Rgb, SampleType::U16, BitDepth::B12, true)
        .expect("valid planar 12-bit RGB");
    let mut spec = ImageSpec::new(5, 3, planar_fmt).unwrap();
    spec.frame_count = 4;
    let caps = DecodeCapabilities {
        seek_tier: SeekTier::TierATile2D,
        supports_roi: true,
        supports_streaming: true,
        max_bit_depth: 12,
        ..DecodeCapabilities::default()
    };
    let bytes: Vec<u8> = (0u8..90).collect();
    let img = DecodedImage::new(spec.clone(), caps, bytes.clone()).unwrap();
    assert_eq!(img.width(), 5);
    assert_eq!(img.height(), 3);
    assert_eq!(img.dimensions(), (5, 3));
    assert_eq!(img.pixel_format(), planar_fmt);
    assert_eq!(img.sample_type(), SampleType::U16);
    assert_eq!(img.channel_layout(), ChannelLayout::Rgb);
    assert_eq!(img.bit_depth(), BitDepth::B12);
    assert!(img.is_planar());
    assert_eq!(img.frame_count(), 4);
    assert_eq!(img.as_bytes(), bytes.as_slice());
    assert_eq!(img.spec(), &spec);
    assert_eq!(img.capabilities(), &caps);
}

#[test]
fn codec_format_from_extension_from_path_and_from_id() {
    let cases = [
        ("png", CodecFormat::Png),
        ("apng", CodecFormat::Png),
        ("jpg", CodecFormat::Jpeg),
        ("jpeg", CodecFormat::Jpeg),
        ("webp", CodecFormat::Webp),
        ("gif", CodecFormat::Gif),
        ("qoi", CodecFormat::Qoi),
        ("pnm", CodecFormat::Pnm),
        ("pam", CodecFormat::Pnm),
        ("ppm", CodecFormat::Pnm),
        ("pgm", CodecFormat::Pnm),
        ("pbm", CodecFormat::Pnm),
        ("tiff", CodecFormat::Tiff),
        ("tif", CodecFormat::Tiff),
        ("exr", CodecFormat::Exr),
        ("dng", CodecFormat::Dng),
        ("bmp", CodecFormat::Bmp),
        ("dib", CodecFormat::Bmp),
        ("tga", CodecFormat::Tga),
        ("targa", CodecFormat::Tga),
        ("hdr", CodecFormat::Hdr),
        ("rgbe", CodecFormat::Hdr),
        ("pic", CodecFormat::Hdr),
        ("ico", CodecFormat::Ico),
        ("avif", CodecFormat::Avif),
        ("ff", CodecFormat::Farbfeld),
        ("dds", CodecFormat::Dds),
        ("psd", CodecFormat::Psd),
        ("psb", CodecFormat::Psd),
        #[cfg(feature = "jxl")]
        ("jxl", CodecFormat::Jxl),
    ];

    for (ext, expected) in cases {
        assert_eq!(CodecFormat::from_extension(ext), Some(expected), "{ext}");
        let upper = ext.to_ascii_uppercase();
        assert_eq!(
            CodecFormat::from_extension(&upper),
            Some(expected),
            "{upper}"
        );
        let dotted = format!(".{ext}");
        assert_eq!(
            CodecFormat::from_extension(&dotted),
            Some(expected),
            "{dotted}"
        );
        let path = format!("nested/dir/image.{upper}");
        assert_eq!(CodecFormat::from_path(&path).unwrap(), expected, "{path}");
        assert_eq!(CodecFormat::from_id(ext), Some(expected), "id {ext}");
        assert_eq!(CodecFormat::from_id(&dotted), None, "dotted id {dotted}");
    }

    for bad in [
        "",
        ".",
        "..png",
        "raw",
        "bayer",
        "openexr",
        "svg",
        "heic",
        #[cfg(not(feature = "jxl"))]
        "jxl",
        "txt",
    ] {
        assert_eq!(CodecFormat::from_extension(bad), None, "bad ext {bad}");
    }

    // Registry-only aliases remain supported in from_id.
    assert_eq!(CodecFormat::from_id("raw"), Some(CodecFormat::Raw));
    assert_eq!(CodecFormat::from_id("BAYER"), Some(CodecFormat::Raw));
    assert_eq!(CodecFormat::from_id("openexr"), Some(CodecFormat::Exr));

    for bad_path in ["noext", ".png", "dir.png/file", "out.", "out.xyz", "a.raw"] {
        let err = CodecFormat::from_path(bad_path).unwrap_err();
        assert!(
            matches!(err, ImgError::UnsupportedFeature { .. }),
            "expected UnsupportedFeature for {bad_path}, got {err:?}"
        );
    }

    #[cfg(unix)]
    {
        use std::ffi::OsStr;
        use std::os::unix::ffi::OsStrExt;
        use std::path::Path;

        let bad_utf8 = Path::new(OsStr::from_bytes(b"image.\xff\xfe"));
        let err = CodecFormat::from_path(bad_utf8).unwrap_err();
        assert!(matches!(err, ImgError::UnsupportedFeature { .. }));
    }
}

#[test]
fn probe_and_probe_source_enforce_bounds_without_full_read() {
    // Build a valid > 64 KiB P6 PPM (200x200x3 = 120,000 B + header) so this runs even under
    // --no-default-features.
    let mut ppm = b"P6\n200 200\n255\n".to_vec();
    ppm.resize(ppm.len() + 200 * 200 * 3, 0x42);

    let report = probe(&ppm).unwrap();
    assert_eq!(report.container, ContainerKind::Pnm);
    assert_eq!((report.width, report.height), (Some(200), Some(200)));

    let slice_report = probe_source(&SliceSource::new(&ppm)).unwrap();
    assert_eq!(slice_report, report);

    // Non-slice source reads at most PREFLIGHT_HEADER_WINDOW (64 KiB) and retries EINTR.
    let src = CountingSource::new(ppm.clone(), true, 16 * 1024);
    src.eintr_once.store(true, Ordering::Relaxed);
    let stream_report = probe_source(&src).unwrap();
    assert_eq!(stream_report.container, ContainerKind::Pnm);
    assert_eq!(
        (stream_report.width, stream_report.height),
        (Some(200), Some(200))
    );
    assert_eq!(
        src.bytes_read.load(Ordering::Relaxed),
        libimg::codec::PREFLIGHT_HEADER_WINDOW as u64
    );

    // max_bytes_read rejects known-length source with zero read_at calls.
    let tight_ctx = ImgContext::new(ResourceBudget {
        max_bytes_read: 1024,
        ..ResourceBudget::default()
    })
    .unwrap();
    let untouched = CountingSource::new(ppm.clone(), true, 4096);
    let err = tight_ctx.probe_source(&untouched).unwrap_err();
    assert!(matches!(
        err,
        ImgError::BudgetExceeded {
            kind: BudgetKind::BytesRead,
            ..
        }
    ));
    assert_eq!(untouched.calls.load(Ordering::Relaxed), 0);

    // max_range_requests is enforced on non-slice short reads.
    let req_ctx = ImgContext::new(ResourceBudget {
        max_range_requests: 2,
        ..ResourceBudget::default()
    })
    .unwrap();
    let tiny_chunks = CountingSource::new(ppm.clone(), false, 1024);
    let err = req_ctx.probe_source(&tiny_chunks).unwrap_err();
    assert!(matches!(
        err,
        ImgError::BudgetExceeded {
            kind: BudgetKind::RangeRequests,
            ..
        }
    ));

    // Over-reporting ByteSource fails cleanly with IoError(InvalidData).
    let mut bad = CountingSource::new(ppm, false, 64);
    bad.overreport = true;
    let err = probe_source(&bad).unwrap_err();
    assert!(matches!(
        err,
        ImgError::IoError {
            io_kind: IoErrorKind::InvalidData,
            ..
        }
    ));

    // Empty and unknown inputs.
    assert!(matches!(
        probe(&[]).unwrap_err(),
        ImgError::MalformedContainer { .. }
    ));
    assert!(matches!(
        probe_source(&SliceSource::new(&[])).unwrap_err(),
        ImgError::MalformedContainer { .. }
    ));
    let unknown = ImgContext::default_context()
        .unwrap()
        .probe(b"not-an-image-payload")
        .unwrap();
    assert_eq!(unknown.container, ContainerKind::Unknown);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn open_save_error_paths_and_no_truncate_on_failure() {
    let dir = tempfile::tempdir().unwrap();
    let img = make_rgba8(8, 8);

    // Missing file returns IoError(NotFound).
    let missing = dir.path().join("does-not-exist.png");
    let err = libimg::open(&missing).unwrap_err();
    assert!(matches!(
        err,
        ImgError::IoError {
            io_kind: IoErrorKind::NotFound,
            ..
        }
    ));

    // Invalid budget fails before opening a missing file.
    let err = libimg::open_with(
        &missing,
        ResourceBudget {
            max_bytes_read: 0,
            ..ResourceBudget::default()
        },
    )
    .unwrap_err();
    assert!(matches!(err, ImgError::MalformedContainer { .. }));

    // Unknown, missing, and decode-only (.psd/.psb) extensions fail without creating files.
    for name in ["out", "out.unknown", "out.psd", "out.psb"] {
        let p = dir.path().join(name);
        let err = libimg::save(&img, &p).unwrap_err();
        assert!(
            matches!(err, ImgError::UnsupportedFeature { .. }),
            "{name}: {err:?}"
        );
        assert!(!p.exists(), "{name} must not be created on error");
    }

    // Existing file is not truncated when save / save_as fails.
    let existing = dir.path().join("keep.psd");
    std::fs::write(&existing, b"sentinel").unwrap();
    assert!(matches!(
        libimg::save(&img, &existing).unwrap_err(),
        ImgError::UnsupportedFeature { .. }
    ));
    assert!(matches!(
        libimg::save_as(&img, &existing, CodecFormat::Psd).unwrap_err(),
        ImgError::UnsupportedFeature { .. }
    ));
    assert_eq!(std::fs::read(&existing).unwrap(), b"sentinel");

    // JPEG save/save_as/open & ImgContext budget enforcement (gated on `jpeg_encode`).
    #[cfg(feature = "jpeg_encode")]
    {
        for name in ["out.jpg", "out.jpeg"] {
            let p = dir.path().join(name);
            libimg::save(&img, &p).unwrap();
            let raw = std::fs::read(&p).unwrap();
            assert_eq!(&raw[..2], &[0xFF, 0xD8]);
            assert_eq!(&raw[raw.len() - 2..], &[0xFF, 0xD9]);
            let dec = libimg::open(&p).unwrap();
            assert_eq!(dec.dimensions(), img.dimensions());
            assert_eq!(dec.spec.format, PixelFormat::RGB8);
        }
        let tight_ctx = ImgContext::new(ResourceBudget {
            max_live_bytes: 512,
            ..ResourceBudget::default()
        })
        .unwrap();
        let tiny = DecodedImage::new(
            ImageSpec::new(4, 4, PixelFormat::RGB8).unwrap(),
            DecodeCapabilities::default(),
            vec![128u8; 48],
        )
        .unwrap();
        assert!(matches!(
            tight_ctx
                .encode_bytes(&tiny, CodecFormat::Jpeg)
                .unwrap_err(),
            ImgError::BudgetExceeded {
                kind: BudgetKind::LiveBytes,
                ..
            }
        ));
    }
    #[cfg(not(feature = "jpeg_encode"))]
    for name in ["out.jpg", "out.jpeg"] {
        let p = dir.path().join(name);
        assert!(matches!(
            libimg::save(&img, &p).unwrap_err(),
            ImgError::UnsupportedFeature { .. }
        ));
        assert!(!p.exists(), "{name} must not be created on error");
    }

    // open_with rejects files exceeding max_bytes_read even for non-image payloads (checked
    // before reading/buffering).
    let big = dir.path().join("big.bin");
    std::fs::write(&big, vec![0u8; 4096]).unwrap();
    let err = libimg::open_with(
        &big,
        ResourceBudget {
            max_bytes_read: 1024,
            ..ResourceBudget::default()
        },
    )
    .unwrap_err();
    assert!(matches!(
        err,
        ImgError::BudgetExceeded {
            kind: BudgetKind::BytesRead,
            limit: 1024,
            observed: 4096,
            ..
        }
    ));
}

#[cfg(all(
    not(target_arch = "wasm32"),
    feature = "png",
    feature = "qoi",
    feature = "pnm",
    feature = "tiff",
    feature = "webp",
    feature = "gif",
    feature = "bmp",
    feature = "tga",
    feature = "ico",
    feature = "avif",
    feature = "exr",
    feature = "hdr",
    feature = "dng",
    feature = "farbfeld",
    feature = "dds",
))]
#[test]
fn open_open_with_save_and_save_as_roundtrip_all_writable_formats() {
    use libimg::CfaPattern;

    let dir = tempfile::tempdir().unwrap();
    let ctx = ImgContext::default_context().unwrap();
    let rgba = make_rgba8(16, 12);

    for ext in [
        "png", "qoi", "pnm", "pam", "ppm", "pgm", "pbm", "tiff", "tif", "webp", "bmp", "tga",
        "ico", "dds",
    ] {
        let path = dir.path().join(format!("img.{ext}"));
        libimg::save(&rgba, &path).unwrap_or_else(|e| panic!("save {ext}: {e}"));
        let decoded = libimg::open(&path).unwrap_or_else(|e| panic!("open {ext}: {e}"));
        assert_eq!(decoded.dimensions(), (16, 12), "{ext}");
        assert_eq!(decoded.as_bytes(), rgba.as_bytes(), "{ext}");
    }

    // 16-bit lossless RGBA: farbfeld.
    {
        let rgba16_bytes: Vec<u8> = rgba
            .as_bytes()
            .iter()
            .enumerate()
            .flat_map(|(i, &b)| ((u16::from(b) * 257) ^ (i as u16 & 0x00FF)).to_ne_bytes())
            .collect();
        let rgba16 = DecodedImage::new(
            ImageSpec::new(16, 12, PixelFormat::RGBA16).unwrap(),
            DecodeCapabilities::default(),
            rgba16_bytes,
        )
        .unwrap();
        let path = dir.path().join("img.ff");
        libimg::save(&rgba16, &path).expect("save ff");
        let decoded = libimg::open(&path).expect("open ff");
        assert_eq!(decoded.dimensions(), (16, 12));
        assert_eq!(decoded.as_bytes(), rgba16.as_bytes());
    }

    // Lossy / quantized formats: GIF & AVIF.
    for ext in ["gif", "avif"] {
        let path = dir.path().join(format!("img.{ext}"));
        ctx.save(&rgba, &path)
            .unwrap_or_else(|e| panic!("save {ext}: {e}"));
        let decoded = ctx
            .open(&path)
            .unwrap_or_else(|e| panic!("open {ext}: {e}"));
        assert_eq!(decoded.dimensions(), (16, 12), "{ext}");
    }

    // Float HDR formats: EXR (RGBA_F32) and Radiance HDR (RGB F32).
    let mut f32_rgba = Vec::with_capacity(8 * 6 * 16);
    for i in 0..(8 * 6 * 4) {
        f32_rgba.extend_from_slice(&((i as f32 + 1.0) * 0.05).to_ne_bytes());
    }
    let exr_img = DecodedImage::new(
        ImageSpec::new(8, 6, PixelFormat::RGBA_F32).unwrap(),
        DecodeCapabilities::default(),
        f32_rgba,
    )
    .unwrap();
    let exr_path = dir.path().join("scene.exr");
    libimg::save(&exr_img, &exr_path).unwrap();
    assert_eq!(
        libimg::open(&exr_path).unwrap().as_bytes(),
        exr_img.as_bytes()
    );

    let hdr_path = dir.path().join("scene.hdr");
    libimg::save(&exr_img, &hdr_path).unwrap();
    assert_eq!(libimg::open(&hdr_path).unwrap().dimensions(), (8, 6));

    // DNG (Bayer CFA U16).
    let cfa_fmt = PixelFormat::new(
        ChannelLayout::Cfa {
            pattern: CfaPattern::Rggb,
        },
        SampleType::U16,
        BitDepth::B16,
        false,
    )
    .unwrap();
    let mut cfa_bytes = Vec::with_capacity(8 * 8 * 2);
    for i in 0u16..64 {
        cfa_bytes.extend_from_slice(&(i * 512).to_ne_bytes());
    }
    let dng_img = DecodedImage::new(
        ImageSpec::new(8, 8, cfa_fmt).unwrap(),
        DecodeCapabilities::default(),
        cfa_bytes,
    )
    .unwrap();
    let dng_path = dir.path().join("raw.dng");
    libimg::save(&dng_img, &dng_path).unwrap();
    assert_eq!(libimg::open(&dng_path).unwrap().dimensions(), (8, 8));

    // save_as ignores the extension; open decodes by magic bytes; probe_source works on FileSource.
    let custom_path = dir.path().join("payload.bin");
    ctx.save_as(&rgba, &custom_path, CodecFormat::Png).unwrap();
    let file_src = libimg::FileSource::open(&custom_path).unwrap();
    let probed = probe_source(&file_src).unwrap();
    assert_eq!(probed.container, ContainerKind::Png);
    assert_eq!((probed.width, probed.height), (Some(16), Some(12)));
    assert_eq!(
        libimg::open(&custom_path).unwrap().as_bytes(),
        rgba.as_bytes()
    );

    // > 64 KiB incompressible PNG succeeds with exact-fit max_bytes_read (zero duplicate header
    // reads via FileSource + decode_source) and fails at len - 1 or tight max_width.
    let mut noise = vec![0u8; 256 * 256 * 4];
    let mut state = 0x9E37_79B9u32;
    for px in noise.as_chunks_mut::<4>().0 {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        let b = state.to_le_bytes();
        px.copy_from_slice(&[b[0], b[1], b[2], 255]);
    }
    let big_img = DecodedImage::new(
        ImageSpec::new(256, 256, PixelFormat::RGBA8).unwrap(),
        DecodeCapabilities::default(),
        noise,
    )
    .unwrap();
    let big_path = dir.path().join("big.png");
    libimg::save(&big_img, &big_path).unwrap();
    let file_len = std::fs::metadata(&big_path).unwrap().len();
    assert!(file_len > 64 * 1024);

    let exact = libimg::open_with(
        &big_path,
        ResourceBudget {
            max_bytes_read: file_len,
            ..ResourceBudget::default()
        },
    )
    .unwrap();
    assert_eq!(exact.as_bytes(), big_img.as_bytes());

    let short_err = libimg::open_with(
        &big_path,
        ResourceBudget {
            max_bytes_read: file_len - 1,
            ..ResourceBudget::default()
        },
    )
    .unwrap_err();
    assert!(matches!(
        short_err,
        ImgError::BudgetExceeded {
            kind: BudgetKind::BytesRead,
            ..
        }
    ));

    let width_err = libimg::open_with(
        &big_path,
        ResourceBudget {
            max_width: 128,
            ..ResourceBudget::default()
        },
    )
    .unwrap_err();
    assert!(matches!(
        width_err,
        ImgError::BudgetExceeded {
            kind: BudgetKind::Width,
            ..
        }
    ));
}

#[test]
fn pipeline_pointwise_stages_match_opchain_and_fuse() {
    let ctx = ImgContext::default_context().unwrap();
    let img = make_rgba8(20, 14);
    let full = Mask::new_full(img.dimensions(), AlphaPrecision::U8, ctx.budget()).unwrap();

    // Affine sequence collapses algebraically into 1 compiled stage in 1 pass.
    let mat = [[0.9, 0.1, 0.0], [0.0, 0.85, 0.15], [0.05, 0.0, 0.95]];
    let (fused_out, fused_stats) = ctx
        .pipeline(&img)
        .exposure(0.25)
        .white_balance([1.1, 1.0, 0.9])
        .invert()
        .color_matrix(mat)
        .run_with_stats()
        .unwrap();
    assert_eq!(fused_stats.pointwise_passes, 1);
    assert_eq!(fused_stats.spatial_passes, 0);
    assert_eq!(fused_stats.raw_pointwise_ops, 4);
    assert_eq!(fused_stats.fused_pointwise_stages, 1);
    // Alpha is preserved by all four RGB shorthands.
    for (src_px, dst_px) in img
        .as_bytes()
        .as_chunks::<4>()
        .0
        .iter()
        .zip(fused_out.as_bytes().as_chunks::<4>().0)
    {
        assert_eq!(src_px[3], dst_px[3]);
    }

    // Exercise every pointwise builder method and compare byte-for-byte with OpChain.
    let pipe = img
        .pipeline_with(&ctx)
        .op(Op::Add {
            value: [0.02, -0.01, 0.01, 0.0],
        })
        .srgb_to_linear()
        .exposure(0.3)
        .white_balance([1.05, 1.0, 0.95])
        .color_matrix(mat)
        .premul()
        .unpremul()
        .gamma(1.1)
        .levels(0.05, 0.95, 0.9, 0.1, 0.9)
        .linear_to_srgb()
        .invert()
        .clamp(0.0, 1.0);
    let (out, stats) = pipe.run_with_stats().unwrap();
    assert_eq!(stats.pointwise_passes, 1);
    assert_eq!(stats.raw_pointwise_ops, 12);
    assert!(format!("{pipe:?}").contains("Pipeline"));
    // Reusable &self + Clone + default-context entrypoint.
    assert_eq!(pipe.clone().run().unwrap().as_bytes(), out.as_bytes());

    let ref_chain = OpChain::new()
        .push(Op::Add {
            value: [0.02, -0.01, 0.01, 0.0],
        })
        .push(Op::SrgbToLinear)
        .push(Op::Exposure { ev: 0.3 })
        .push(Op::WhiteBalance {
            scales: [1.05, 1.0, 0.95],
        })
        .push(Op::ColorMatrix3x3 { matrix: mat })
        .push(Op::Premul)
        .push(Op::Unpremul)
        .push(Op::Gamma {
            gamma: [1.1, 1.1, 1.1, 1.0],
        })
        .push(Op::Levels {
            in_min: [0.05, 0.05, 0.05, 0.0],
            in_max: [0.95, 0.95, 0.95, 1.0],
            gamma: [0.9, 0.9, 0.9, 1.0],
            out_min: [0.1, 0.1, 0.1, 0.0],
            out_max: [0.9, 0.9, 0.9, 1.0],
        })
        .push(Op::LinearToSrgb)
        .push(Op::Invert)
        .push(Op::Clamp {
            min: [0.0; 4],
            max: [1.0; 4],
        });
    let (expected, expected_stats) = ctx
        .execute_masked_pipeline(&img, &full, &ref_chain)
        .unwrap();
    assert_eq!(out.as_bytes(), expected.as_bytes());
    assert_eq!(stats.cpu, expected_stats);

    // Threshold preserves alpha and matches Op::threshold_scalar.
    let thresh = Pipeline::new(&img).threshold(0.5).run().unwrap();
    let (thresh_ref, _) = ctx
        .execute_masked_pipeline(&img, &full, &OpChain::new().push(Op::threshold_scalar(0.5)))
        .unwrap();
    assert_eq!(thresh.as_bytes(), thresh_ref.as_bytes());
    for (s, d) in img
        .as_bytes()
        .as_chunks::<4>()
        .0
        .iter()
        .zip(thresh.as_bytes().as_chunks::<4>().0)
    {
        assert!(d[0] == 0 || d[0] == 255);
        assert_eq!(d[3], s[3]);
    }
}

#[test]
fn pipeline_spatial_stages_border_order_and_f32_intermediates() {
    let ctx = ImgContext::default_context().unwrap();
    let img = make_rgba8(18, 12);
    let sharpen = [[0.0, -1.0, 0.0], [-1.0, 5.0, -1.0], [0.0, -1.0, 0.0]];

    let checks: Vec<(DecodedImage, SpatialOp)> = vec![
        (
            ctx.pipeline(&img).box_blur(2).run().unwrap(),
            SpatialOp::BoxBlur {
                radius: 2,
                border: BorderMode::Clamp,
            },
        ),
        (
            ctx.pipeline(&img).gaussian_blur(1.25).run().unwrap(),
            SpatialOp::SeparableGaussian {
                sigma: 1.25,
                border: BorderMode::Clamp,
            },
        ),
        (
            ctx.pipeline(&img).sobel().run().unwrap(),
            SpatialOp::Sobel {
                border: BorderMode::Clamp,
            },
        ),
        (
            ctx.pipeline(&img).convolve3x3(sharpen).run().unwrap(),
            SpatialOp::Convolve3x3 {
                kernel: sharpen,
                border: BorderMode::Clamp,
            },
        ),
        (
            ctx.pipeline(&img).crop(3, 2, 10, 7).run().unwrap(),
            SpatialOp::Crop {
                x: 3,
                y: 2,
                width: 10,
                height: 7,
            },
        ),
        (
            ctx.pipeline(&img).resize(9, 6).run().unwrap(),
            SpatialOp::BilinearResize {
                dst_width: 9,
                dst_height: 6,
                border: BorderMode::Clamp,
            },
        ),
        (
            ctx.pipeline(&img).flip(true, false).run().unwrap(),
            SpatialOp::flip_h(),
        ),
        (
            ctx.pipeline(&img).rotate90(1).run().unwrap(),
            SpatialOp::Rotate90 { quarter_turns: 1 },
        ),
    ];
    for (got, op) in checks {
        let want = ctx.execute_spatial_pipeline(&img, &op).unwrap();
        assert_eq!(got.dimensions(), want.dimensions(), "{op:?}");
        assert_eq!(got.as_bytes(), want.as_bytes(), "{op:?}");
    }

    // .border(...) applies regardless of call order; .spatial(...) keeps its explicit border.
    let zero_before = img
        .pipeline()
        .border(BorderMode::Zero)
        .box_blur(2)
        .run()
        .unwrap();
    let zero_after = img
        .pipeline()
        .box_blur(2)
        .border(BorderMode::Zero)
        .run()
        .unwrap();
    let clamped = img.pipeline().box_blur(2).run().unwrap();
    let explicit_clamp = img
        .pipeline()
        .spatial(SpatialOp::BoxBlur {
            radius: 2,
            border: BorderMode::Clamp,
        })
        .border(BorderMode::Zero)
        .run()
        .unwrap();
    assert_eq!(zero_before.as_bytes(), zero_after.as_bytes());
    assert_ne!(zero_before.as_bytes(), clamped.as_bytes());
    assert_eq!(explicit_clamp.as_bytes(), clamped.as_bytes());

    // Intermediates stay in f32 across spatial boundaries (no u8 clip at 255 between +2 EV and
    // -2 EV).
    let (rt, stats) = img
        .pipeline()
        .exposure(2.0)
        .box_blur(0)
        .exposure(-2.0)
        .run_with_stats()
        .unwrap();
    assert_eq!(rt.as_bytes(), img.as_bytes());
    assert_eq!(stats.pointwise_passes, 2);
    assert_eq!(stats.spatial_passes, 1);

    // Preserves RGB8 pixel format across mixed pointwise + resize + pointwise.
    let rgb = make_rgb8(16, 10);
    let (rgb_out, rgb_stats) = Pipeline::with_context(&ctx, &rgb)
        .exposure(0.5)
        .resize(8, 5)
        .invert()
        .run_with_stats()
        .unwrap();
    assert_eq!(rgb_out.pixel_format(), PixelFormat::RGB8);
    assert_eq!(rgb_out.dimensions(), (8, 5));
    assert_eq!(rgb_stats.pointwise_passes, 2);
    assert_eq!(rgb_stats.spatial_passes, 1);
}

#[test]
fn pipeline_mask_semantics_and_geometry_validation() {
    let ctx = ImgContext::default_context().unwrap();
    let img = make_rgba8(130, 70); // 3x2 tiles, non-square
    let rect_mask = from_rect(
        img.dimensions(),
        RectU32::new(0, 0, 64, 64).unwrap(),
        AlphaPrecision::U8,
        ctx.budget(),
    )
    .unwrap();

    // Pointwise + sparse mask skips 5 of 6 tiles and matches execute_masked_pipeline.
    let (pw_out, pw_stats) = ctx
        .pipeline(&img)
        .exposure(0.75)
        .clamp(0.0, 1.0)
        .mask(&rect_mask)
        .run_with_stats()
        .unwrap();
    assert_eq!(pw_stats.cpu.tiles_full, 1);
    assert_eq!(pw_stats.cpu.tiles_empty_skipped, 5);
    let (pw_ref, _) = ctx
        .execute_masked_pipeline(
            &img,
            &rect_mask,
            &OpChain::new()
                .push(Op::Exposure { ev: 0.75 })
                .push(Op::Clamp {
                    min: [0.0; 4],
                    max: [1.0; 4],
                }),
        )
        .unwrap();
    assert_eq!(pw_out.as_bytes(), pw_ref.as_bytes());

    // Pure spatial (flip) + rect mask: inside matches flipped, outside matches original.
    let flipped = ctx.pipeline(&img).flip(true, false).run().unwrap();
    let (masked_flip, flip_stats) = ctx
        .pipeline(&img)
        .flip(true, false)
        .mask(&rect_mask)
        .run_with_stats()
        .unwrap();
    assert_eq!(flip_stats.spatial_passes, 1);
    assert_eq!(flip_stats.cpu.tiles_full, 1);
    assert_eq!(flip_stats.cpu.tiles_empty_skipped, 5);
    for y in 0..70usize {
        for x in 0..130usize {
            let off = (y * 130 + x) * 4;
            let want = if x < 64 && y < 64 {
                &flipped.as_bytes()[off..off + 4]
            } else {
                &img.as_bytes()[off..off + 4]
            };
            assert_eq!(&masked_flip.as_bytes()[off..off + 4], want, "({x}, {y})");
        }
    }

    // Multi-stage pointwise + spatial + pointwise with PartialAlpha mask computes
    // lerp(base, pipeline(base), alpha) in f32 (no double-masking).
    let alpha_mask = make_partial_alpha_mask(80, 40, ctx.budget());
    let small = make_rgba8(80, 40);
    let (multi_masked, multi_stats) = ctx
        .pipeline(&small)
        .exposure(0.5)
        .gaussian_blur(1.2)
        .invert()
        .mask(&alpha_mask)
        .run_with_stats()
        .unwrap();
    assert_eq!(multi_stats.pointwise_passes, 2);
    assert_eq!(multi_stats.spatial_passes, 1);

    let base_f32 = small.to_rgba_f32().unwrap();
    let mut ref_f32 = base_f32.clone();
    let exp_op = Op::Exposure { ev: 0.5 };
    for px in &mut ref_f32 {
        *px = exp_op.eval_pixel(0, 0, *px);
    }
    let (_, _, mut ref_f32) = SpatialOp::SeparableGaussian {
        sigma: 1.2,
        border: BorderMode::Clamp,
    }
    .apply_rgba_f32(80, 40, &ref_f32)
    .unwrap();
    for px in &mut ref_f32 {
        *px = Op::Invert.eval_pixel(0, 0, *px);
    }
    for y in 0..40u32 {
        for x in 0..80u32 {
            let idx = (y * 80 + x) as usize;
            let a = alpha_mask.pixel_alpha_f32(x, y);
            let mut blended = base_f32[idx];
            if a >= 1.0 {
                blended = ref_f32[idx];
            } else if a > 0.0 {
                for c in 0..4 {
                    blended[c] = a.mul_add(ref_f32[idx][c] - base_f32[idx][c], base_f32[idx][c]);
                }
            }
            ref_f32[idx] = blended;
        }
    }
    let ref_img =
        DecodedImage::from_rgba_f32(small.spec.clone(), small.capabilities, &ref_f32).unwrap();
    assert_eq!(multi_masked.as_bytes(), ref_img.as_bytes());

    // All-full mask matches unmasked output.
    let full_mask = Mask::new_full((80, 40), AlphaPrecision::U8, ctx.budget()).unwrap();
    let unmasked = ctx.pipeline(&small).box_blur(1).invert().run().unwrap();
    let with_full = ctx
        .pipeline(&small)
        .box_blur(1)
        .invert()
        .mask(&full_mask)
        .run()
        .unwrap();
    assert_eq!(with_full.as_bytes(), unmasked.as_bytes());

    // Empty mask short-circuits cleanly, yet still validates stage params and geometry.
    let empty_mask = Mask::new_empty(img.dimensions(), AlphaPrecision::U8, ctx.budget()).unwrap();
    let (empty_out, empty_stats) = ctx
        .pipeline(&img)
        .exposure(1.0)
        .box_blur(2)
        .mask(&empty_mask)
        .run_with_stats()
        .unwrap();
    assert_eq!(empty_out.as_bytes(), img.as_bytes());
    assert_eq!(empty_stats.pointwise_passes, 0);
    assert_eq!(empty_stats.spatial_passes, 0);
    assert_eq!(empty_stats.cpu.tiles_empty_skipped, 6);
    assert!(matches!(
        ctx.pipeline(&img)
            .gamma(0.0)
            .mask(&empty_mask)
            .run()
            .unwrap_err(),
        ImgError::MalformedContainer { .. }
    ));
    assert!(matches!(
        ctx.pipeline(&img)
            .crop(0, 0, 10, 10)
            .mask(&empty_mask)
            .run()
            .unwrap_err(),
        ImgError::MalformedContainer { .. }
    ));

    // Empty pipeline returns exact clone.
    let (noop, noop_stats) = ctx.pipeline(&img).run_with_stats().unwrap();
    assert_eq!(noop.as_bytes(), img.as_bytes());
    assert_eq!(noop_stats.pointwise_passes, 0);
    assert_eq!(noop_stats.spatial_passes, 0);

    // Wrong mask dims rejected on empty, pointwise, pure blur, and pure flip.
    let wrong_mask = Mask::new_full((129, 70), AlphaPrecision::U8, ctx.budget()).unwrap();
    for res in [
        ctx.pipeline(&img).mask(&wrong_mask).run(),
        ctx.pipeline(&img).invert().mask(&wrong_mask).run(),
        ctx.pipeline(&img)
            .gaussian_blur(1.0)
            .mask(&wrong_mask)
            .run(),
        ctx.pipeline(&img).flip(true, false).mask(&wrong_mask).run(),
    ] {
        assert!(matches!(
            res.unwrap_err(),
            ImgError::MalformedContainer { .. }
        ));
    }

    // Dimension-changing spatial ops rejected with ImgError::MalformedContainer.
    for res in [
        ctx.pipeline(&img).crop(0, 0, 64, 64).mask(&rect_mask).run(),
        ctx.pipeline(&img)
            .crop(0, 0, 64, 64)
            .resize(130, 70)
            .mask(&rect_mask)
            .run(),
        ctx.pipeline(&img).rotate90(1).mask(&rect_mask).run(),
        ctx.pipeline(&img).rotate90(3).mask(&rect_mask).run(),
        ctx.pipeline(&img).resize(65, 70).mask(&rect_mask).run(),
        ctx.pipeline(&img).resize(130, 35).mask(&rect_mask).run(),
    ] {
        let err = res.unwrap_err();
        assert!(
            matches!(err, ImgError::MalformedContainer { .. }),
            "expected MalformedContainer, got {err:?}"
        );
        assert!(
            err.to_string().contains("dimension-changing"),
            "unexpected message: {err}"
        );
    }

    // Dimension-preserving crop, even rotate90, same-size resize, and square odd rotate90 succeed.
    assert!(
        ctx.pipeline(&img)
            .crop(0, 0, 130, 70)
            .mask(&rect_mask)
            .run()
            .is_ok()
    );
    assert!(
        ctx.pipeline(&img)
            .rotate90(2)
            .mask(&rect_mask)
            .run()
            .is_ok()
    );
    assert!(
        ctx.pipeline(&img)
            .resize(130, 70)
            .mask(&rect_mask)
            .run()
            .is_ok()
    );
    let sq = make_rgba8(32, 32);
    let sq_mask = Mask::new_full((32, 32), AlphaPrecision::U8, ctx.budget()).unwrap();
    assert!(ctx.pipeline(&sq).rotate90(1).mask(&sq_mask).run().is_ok());
}

#[test]
fn pipeline_budget_validation_and_custom_executor() {
    let img = make_rgba8(64, 64); // 16 KiB RGBA8, 64 KiB RGBA f32

    // Fits RGBA8 spec (16 KiB) but not RGBA f32 working buffer + pack (80 KiB).
    let tight_ctx = ImgContext::new(ResourceBudget {
        max_live_bytes: 32 * 1024,
        ..ResourceBudget::default()
    })
    .unwrap();
    let err = tight_ctx.pipeline(&img).invert().run().unwrap_err();
    assert!(matches!(
        err,
        ImgError::BudgetExceeded {
            kind: BudgetKind::LiveBytes,
            ..
        }
    ));

    // Fits pointwise (80 KiB) but not spatial (src 64 KiB + dst 64 KiB + scratch).
    let mid_ctx = ImgContext::new(ResourceBudget {
        max_live_bytes: 96 * 1024,
        ..ResourceBudget::default()
    })
    .unwrap();
    assert!(mid_ctx.pipeline(&img).invert().run().is_ok());
    let err = mid_ctx.pipeline(&img).box_blur(1).run().unwrap_err();
    assert!(matches!(
        err,
        ImgError::BudgetExceeded {
            kind: BudgetKind::LiveBytes,
            ..
        }
    ));

    // Intermediate resize exceeding max_width fails even if a later resize shrinks back.
    let width_ctx = ImgContext::new(ResourceBudget {
        max_width: 100,
        ..ResourceBudget::default()
    })
    .unwrap();
    let err = width_ctx
        .pipeline(&img)
        .resize(128, 64)
        .resize(32, 32)
        .run()
        .unwrap_err();
    assert!(matches!(
        err,
        ImgError::BudgetExceeded {
            kind: BudgetKind::Width,
            ..
        }
    ));

    // Untiled image exceeding max_tile_count fails up front before running earlier stages.
    let tile_ctx = ImgContext::new(ResourceBudget {
        max_tile_count: 2,
        ..ResourceBudget::default()
    })
    .unwrap();
    let tile_exec = CountingExecutor::new();
    let err = tile_ctx
        .pipeline(&img)
        .invert()
        .resize(128, 128)
        .invert()
        .executor(&tile_exec)
        .run()
        .unwrap_err();
    assert!(matches!(
        err,
        ImgError::BudgetExceeded {
            kind: BudgetKind::TileCount,
            limit: 2,
            observed: 4,
            ..
        }
    ));
    assert_eq!(tile_exec.band_calls.load(Ordering::Relaxed), 0);

    // Invalid operator parameters.
    for res in [
        img.pipeline().exposure(f32::NAN).run(),
        img.pipeline().gamma(0.0).run(),
        img.pipeline().clamp(1.0, 0.0).run(),
        img.pipeline().levels(0.5, 0.5, 1.0, 0.0, 1.0).run(),
        img.pipeline().box_blur(513).run(),
        img.pipeline().gaussian_blur(-0.5).run(),
        img.pipeline().crop(60, 0, 10, 10).run(),
    ] {
        assert!(matches!(
            res.unwrap_err(),
            ImgError::MalformedContainer { .. }
        ));
    }

    // Corrupted DecodedImage buffer length is rejected even on an empty pipeline.
    let mut corrupt = img.clone();
    corrupt.data.pop();
    assert!(matches!(
        corrupt.pipeline().run().unwrap_err(),
        ImgError::MalformedContainer { .. }
    ));

    // Custom TileExecutor is invoked, and Pipeline<'a> keeps the same type across executors.
    let custom = CountingExecutor::new();
    let seq = SequentialExecutor::new();
    let mut pipe = img.pipeline().invert();
    pipe = pipe.executor(&seq);
    pipe = pipe.executor(&custom);
    let out = pipe.run().unwrap();
    assert_eq!(custom.band_calls.load(Ordering::Relaxed), 1);
    assert_eq!(
        out.as_bytes(),
        img.pipeline().invert().run().unwrap().as_bytes()
    );
}

#[cfg(feature = "parallel")]
#[test]
fn pipeline_parallel_executor_matches_sequential() {
    use libimg::RayonExecutor;

    let ctx = ImgContext::default_context().unwrap();
    let img = make_rgba8(160, 140);
    let mask = make_partial_alpha_mask(160, 140, ctx.budget());
    let rayon = RayonExecutor::new(4).unwrap();

    let (seq_out, seq_stats) = ctx
        .pipeline(&img)
        .srgb_to_linear()
        .exposure(0.4)
        .gaussian_blur(1.5)
        .linear_to_srgb()
        .mask(&mask)
        .run_with_stats()
        .unwrap();

    let (par_out, par_stats) = ctx
        .pipeline(&img)
        .srgb_to_linear()
        .exposure(0.4)
        .gaussian_blur(1.5)
        .linear_to_srgb()
        .mask(&mask)
        .executor(&rayon)
        .run_with_stats()
        .unwrap();

    assert_eq!(par_out.as_bytes(), seq_out.as_bytes());
    assert_eq!(par_stats, seq_stats);

    #[cfg(feature = "simd")]
    {
        let simd_ctx = ctx.with_simd_enabled(true);
        let simd_out = simd_ctx
            .pipeline(&img)
            .srgb_to_linear()
            .exposure(0.4)
            .gaussian_blur(1.5)
            .linear_to_srgb()
            .mask(&mask)
            .executor(&rayon)
            .run()
            .unwrap();
        let max_diff = simd_out
            .as_bytes()
            .iter()
            .zip(seq_out.as_bytes())
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);
        assert!(max_diff <= 1, "simd vs safe max_diff={max_diff}");
    }
}

#[cfg(feature = "wgpu")]
#[test]
fn pipeline_wgpu_matches_cpu_and_validates_masks_and_unsupported_ops() {
    let gpu = libimg::WgpuBackend::new().expect("wgpu adapter (e.g. Lavapipe) available");
    let ctx = ImgContext::default_context().unwrap();
    let img = make_rgba8(85, 69);
    let mask = make_partial_alpha_mask(85, 69, ctx.budget());

    // Pointwise + separable blurs + partial-alpha mask matches CPU with a single readback.
    let cpu_out = ctx
        .pipeline(&img)
        .srgb_to_linear()
        .exposure(0.35)
        .white_balance([1.05, 1.0, 0.95])
        .gaussian_blur(1.2)
        .box_blur(1)
        .border(BorderMode::Reflect)
        .linear_to_srgb()
        .clamp(0.0, 1.0)
        .mask(&mask)
        .run()
        .unwrap();

    let (gpu_out, gpu_stats) = ctx
        .pipeline(&img)
        .srgb_to_linear()
        .exposure(0.35)
        .white_balance([1.05, 1.0, 0.95])
        .gaussian_blur(1.2)
        .box_blur(1)
        .border(BorderMode::Reflect)
        .linear_to_srgb()
        .clamp(0.0, 1.0)
        .mask(&mask)
        .wgpu(&gpu)
        .run_with_stats()
        .unwrap();

    assert_eq!(gpu_stats.pointwise_passes, 2);
    assert_eq!(gpu_stats.spatial_passes, 2);
    let transfer = gpu_stats.gpu.expect("gpu stats recorded");
    assert_eq!(transfer.readback_count, 1);
    assert_eq!(transfer.vram_live_bytes, 0);
    let max_diff = gpu_out
        .as_bytes()
        .iter()
        .zip(cpu_out.as_bytes())
        .map(|(&a, &b)| a.abs_diff(b))
        .max()
        .unwrap_or(0);
    assert!(max_diff <= 1, "wgpu vs cpu max_diff={max_diff}");

    // Zero-radius / zero-sigma / subnormal-sigma blurs are no-ops matching CPU.
    let noop_blur = ctx
        .pipeline(&img)
        .box_blur(0)
        .gaussian_blur(0.0)
        .gaussian_blur(1e-30)
        .wgpu(&gpu)
        .run()
        .unwrap();
    assert_eq!(noop_blur.as_bytes(), img.as_bytes());

    // Mask dimension mismatch and mask + dimension-changing spatial op fail with MalformedContainer.
    let wrong_mask = Mask::new_full((84, 69), AlphaPrecision::U8, ctx.budget()).unwrap();
    assert!(matches!(
        ctx.pipeline(&img)
            .exposure(0.5)
            .mask(&wrong_mask)
            .wgpu(&gpu)
            .run()
            .unwrap_err(),
        ImgError::MalformedContainer { .. }
    ));
    assert!(matches!(
        ctx.pipeline(&img)
            .crop(0, 0, 40, 40)
            .mask(&mask)
            .wgpu(&gpu)
            .run()
            .unwrap_err(),
        ImgError::MalformedContainer { .. }
    ));

    // Empty mask returns exact clone with 0 readbacks for supported ops, but still rejects
    // unsupported ops.
    let empty_mask = Mask::new_empty(img.dimensions(), AlphaPrecision::U8, ctx.budget()).unwrap();
    let (empty_out, empty_stats) = ctx
        .pipeline(&img)
        .invert()
        .mask(&empty_mask)
        .wgpu(&gpu)
        .run_with_stats()
        .unwrap();
    assert_eq!(empty_out.as_bytes(), img.as_bytes());
    assert_eq!(empty_stats.gpu.unwrap().readback_count, 0);

    let id_kernel = [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]];
    for res in [
        ctx.pipeline(&img).gamma(2.2).wgpu(&gpu).run(),
        ctx.pipeline(&img)
            .levels(0.0, 1.0, 1.2, 0.0, 1.0)
            .wgpu(&gpu)
            .run(),
        ctx.pipeline(&img).threshold(0.5).wgpu(&gpu).run(),
        ctx.pipeline(&img).sobel().wgpu(&gpu).run(),
        ctx.pipeline(&img)
            .sobel()
            .mask(&empty_mask)
            .wgpu(&gpu)
            .run(),
        ctx.pipeline(&img).convolve3x3(id_kernel).wgpu(&gpu).run(),
        ctx.pipeline(&img).flip(true, false).wgpu(&gpu).run(),
        ctx.pipeline(&img).rotate90(1).wgpu(&gpu).run(),
        ctx.pipeline(&img).crop(0, 0, 40, 40).wgpu(&gpu).run(),
        ctx.pipeline(&img).resize(40, 40).wgpu(&gpu).run(),
    ] {
        let err = res.unwrap_err();
        assert!(
            matches!(err, ImgError::UnsupportedFeature { .. }),
            "expected UnsupportedFeature, got {err:?}"
        );
    }

    // Backend selection is last-wins between .executor(...) and .wgpu(...).
    let seq = SequentialExecutor::new();
    let (_, back_to_cpu) = ctx
        .pipeline(&img)
        .invert()
        .wgpu(&gpu)
        .executor(&seq)
        .run_with_stats()
        .unwrap();
    assert!(back_to_cpu.gpu.is_none());
    let (_, back_to_gpu) = ctx
        .pipeline(&img)
        .invert()
        .executor(&seq)
        .wgpu(&gpu)
        .run_with_stats()
        .unwrap();
    assert!(back_to_gpu.gpu.is_some());
}

#[test]
fn pipeline_leading_crop_folding_and_resample_builders_match_reference() {
    let ctx = ImgContext::default_context().unwrap();
    let img = make_rgba8(23, 19);

    // Chained leading crops (direct-byte path) match sequential `SpatialOp::Crop` and preserve
    // `stats.spatial_passes`.
    let (cropped, stats) = ctx
        .pipeline(&img)
        .crop(3, 2, 15, 13)
        .crop(4, 5, 7, 6)
        .run_with_stats()
        .unwrap();
    assert_eq!(stats.spatial_passes, 2);
    assert_eq!(stats.pointwise_passes, 0);
    let src_f32 = img.to_rgba_f32().unwrap();
    let (_, _, ref_crop) = SpatialOp::Crop {
        x: 7,
        y: 7,
        width: 7,
        height: 6,
    }
    .apply_rgba_f32(23, 19, &src_f32)
    .unwrap();
    let ref_img =
        DecodedImage::from_rgba_f32(cropped.spec.clone(), img.capabilities, &ref_crop).unwrap();
    assert_eq!(cropped.data, ref_img.data);

    // Leading crop followed by pointwise + bicubic/lanczos3 resize inherits `.border(...)`.
    for border in [BorderMode::Clamp, BorderMode::Reflect, BorderMode::Zero] {
        let (bic, bstats) = ctx
            .pipeline(&img)
            .crop(2, 1, 17, 13)
            .crop(1, 2, 13, 9)
            .srgb_to_linear()
            .linear_to_srgb()
            .resize_bicubic(7, 11)
            .border(border)
            .run_with_stats()
            .unwrap();
        assert_eq!(bstats.spatial_passes, 3);
        assert_eq!(bic.dimensions(), (7, 11));
        let single_crop = ctx.pipeline(&img).crop(3, 3, 13, 9).run().unwrap();
        let bic_ref = ctx
            .pipeline(&single_crop)
            .srgb_to_linear()
            .linear_to_srgb()
            .spatial(SpatialOp::BicubicResize {
                dst_width: 7,
                dst_height: 11,
                border,
            })
            .run()
            .unwrap();
        assert_eq!(bic.data, bic_ref.data);

        let lan = ctx
            .pipeline(&img)
            .resize_lanczos3(11, 25)
            .border(border)
            .run()
            .unwrap();
        let lan_ref = ctx
            .execute_spatial_pipeline(
                &img,
                &SpatialOp::Lanczos3Resize {
                    dst_width: 11,
                    dst_height: 25,
                    border,
                },
            )
            .unwrap();
        assert_eq!(lan.data, lan_ref.data);
    }

    // U16 B12 crop (non-16-bit) must NOT take raw-byte identity if values exceed 4095, and U16
    // B12 round-trip matches `DecodedImage::to_rgba_f32` -> `from_rgba_f32` clamping.
    let b12_fmt = PixelFormat {
        sample_type: SampleType::U16,
        bit_depth: BitDepth::B12,
        layout: ChannelLayout::Rgb,
        is_planar: false,
    };
    let b12_spec = ImageSpec::new(4, 3, b12_fmt).unwrap();
    let mut b12_bytes = Vec::with_capacity(4 * 3 * 6);
    for i in 0..(4 * 3 * 3) {
        let v: u16 = if i % 5 == 0 { 5000 } else { (i * 137) as u16 };
        b12_bytes.extend_from_slice(&v.to_ne_bytes());
    }
    let b12_img = DecodedImage::new(b12_spec, DecodeCapabilities::default(), b12_bytes).unwrap();
    let b12_crop = ctx.pipeline(&b12_img).crop(1, 1, 2, 2).run().unwrap();
    let b12_f32 = b12_img.to_rgba_f32().unwrap();
    let (_, _, b12_ref_f32) = SpatialOp::Crop {
        x: 1,
        y: 1,
        width: 2,
        height: 2,
    }
    .apply_rgba_f32(4, 3, &b12_f32)
    .unwrap();
    let b12_ref =
        DecodedImage::from_rgba_f32(b12_crop.spec.clone(), b12_img.capabilities, &b12_ref_f32)
            .unwrap();
    assert_eq!(b12_crop.data, b12_ref.data);

    // U16 B16 and F32 RGBA direct-byte crop match exact bytes.
    let b16_spec = ImageSpec::new(5, 4, PixelFormat::RGBA16).unwrap();
    let b16_bytes: Vec<u8> = (0u16..(5 * 4 * 4))
        .flat_map(|i| i.wrapping_mul(811).to_ne_bytes())
        .collect();
    let b16_img = DecodedImage::new(b16_spec, DecodeCapabilities::default(), b16_bytes).unwrap();
    let b16_crop = ctx.pipeline(&b16_img).crop(1, 1, 3, 2).run().unwrap();
    let (_, _, b16_ref_f32) = SpatialOp::Crop {
        x: 1,
        y: 1,
        width: 3,
        height: 2,
    }
    .apply_rgba_f32(5, 4, &b16_img.to_rgba_f32().unwrap())
    .unwrap();
    let b16_ref =
        DecodedImage::from_rgba_f32(b16_crop.spec.clone(), b16_img.capabilities, &b16_ref_f32)
            .unwrap();
    assert_eq!(b16_crop.data, b16_ref.data);

    let f32_spec = ImageSpec::new(5, 4, PixelFormat::RGBA_F32).unwrap();
    let f32_bytes: Vec<u8> = (0u32..(5 * 4 * 4))
        .flat_map(|i| ((i as f32) * 0.125 - 1.5).to_ne_bytes())
        .collect();
    let f32_img = DecodedImage::new(f32_spec, DecodeCapabilities::default(), f32_bytes).unwrap();
    let f32_crop = ctx.pipeline(&f32_img).crop(2, 1, 2, 3).run().unwrap();
    let (_, _, f32_ref_px) = SpatialOp::Crop {
        x: 2,
        y: 1,
        width: 2,
        height: 3,
    }
    .apply_rgba_f32(5, 4, &f32_img.to_rgba_f32().unwrap())
    .unwrap();
    let f32_ref =
        DecodedImage::from_rgba_f32(f32_crop.spec.clone(), f32_img.capabilities, &f32_ref_px)
            .unwrap();
    assert_eq!(f32_crop.data, f32_ref.data);

    #[cfg(feature = "simd")]
    {
        let mut simd_ctx = ImgContext::default_context().unwrap();
        simd_ctx.set_simd_enabled(true);
        let safe_out = ctx
            .pipeline(&img)
            .crop(1, 1, 19, 15)
            .srgb_to_linear()
            .gaussian_blur(1.5)
            .resize_lanczos3(11, 9)
            .linear_to_srgb()
            .border(BorderMode::Reflect)
            .run()
            .unwrap();
        let simd_out = simd_ctx
            .pipeline(&img)
            .crop(1, 1, 19, 15)
            .srgb_to_linear()
            .gaussian_blur(1.5)
            .resize_lanczos3(11, 9)
            .linear_to_srgb()
            .border(BorderMode::Reflect)
            .run()
            .unwrap();
        for (&a, &b) in safe_out.data.iter().zip(&simd_out.data) {
            assert!(a.abs_diff(b) <= 1, "safe={a} simd={b}");
        }
    }
}
