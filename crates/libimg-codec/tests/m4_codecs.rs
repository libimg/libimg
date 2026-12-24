#![cfg(all(
    feature = "bmp",
    feature = "tga",
    feature = "hdr",
    feature = "ico",
    feature = "avif"
))]

use std::io::Cursor;

use image::{
    DynamicImage, GrayAlphaImage, GrayImage, ImageFormat, ImageReader, Rgb32FImage, RgbImage,
    RgbaImage,
};
use libimg_codec::{
    AvifBitDepth, AvifEncodeOptions, CodecFormat, ContainerKind, DecodedImage, IcoEntryInput,
    IcoPayloadFormat, check_container_preflight, decode_auto, decode_avif, decode_bmp, decode_hdr,
    decode_ico, decode_ico_entries, decode_tga, encode_avif, encode_avif_with_options, encode_bmp,
    encode_format, encode_hdr, encode_ico, encode_ico_entries, encode_png, encode_tga,
    is_avif_brand, sniff_container,
};
use libimg_core::{
    AlphaMode, BitDepth, BudgetKind, ChannelLayout, DecodeCapabilities, ImageSpec, ImgError,
    PixelFormat, Primaries, ResourceBudget, SampleType, TransferFn,
};

fn pattern_rgb(w: u32, h: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            out.push(((x * 19 + y * 7) & 0xFF) as u8);
            out.push(((x * 5 + y * 29 + 40) & 0xFF) as u8);
            out.push((((x * 13) ^ (y * 31)) & 0xFF) as u8);
        }
    }
    out
}

fn pattern_rgba(w: u32, h: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            out.push(((x * 17 + y * 11) & 0xFF) as u8);
            out.push(((x * 3 + y * 23 + 15) & 0xFF) as u8);
            out.push(((x * 31 + y * 5 + 90) & 0xFF) as u8);
            out.push(((x * 41 + y * 13) & 0xFF) as u8);
        }
    }
    out
}

fn image_encode(img: &DynamicImage, fmt: ImageFormat) -> Vec<u8> {
    let mut buf = Vec::new();
    img.write_to(&mut Cursor::new(&mut buf), fmt)
        .expect("image-rs encode");
    buf
}

fn image_decode(bytes: &[u8], fmt: ImageFormat) -> DynamicImage {
    ImageReader::with_format(Cursor::new(bytes), fmt)
        .decode()
        .expect("image-rs decode")
}

// ============================================================================
// BMP tests
// ============================================================================

struct BmpFixture<'a> {
    dib_size: u32,
    w: i32,
    h: i32,
    bpp: u16,
    compression: u32,
    clr_used: u32,
    extra_dib: &'a [u8],
    palette_and_masks: &'a [u8],
    pixels: &'a [u8],
}

impl Default for BmpFixture<'_> {
    fn default() -> Self {
        Self {
            dib_size: 40,
            w: 1,
            h: 1,
            bpp: 24,
            compression: 0,
            clr_used: 0,
            extra_dib: &[],
            palette_and_masks: &[],
            pixels: &[],
        }
    }
}

fn build_bmp(f: BmpFixture<'_>) -> Vec<u8> {
    let data_off = 14 + f.dib_size as usize + f.palette_and_masks.len();
    let total = data_off + f.pixels.len();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"BM");
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&(data_off as u32).to_le_bytes());
    out.extend_from_slice(&f.dib_size.to_le_bytes());
    out.extend_from_slice(&f.w.to_le_bytes());
    out.extend_from_slice(&f.h.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&f.bpp.to_le_bytes());
    out.extend_from_slice(&f.compression.to_le_bytes());
    out.extend_from_slice(&(f.pixels.len() as u32).to_le_bytes());
    out.extend_from_slice(&0i32.to_le_bytes());
    out.extend_from_slice(&0i32.to_le_bytes());
    out.extend_from_slice(&f.clr_used.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    let rem = f.dib_size as usize - 40;
    let copy = f.extra_dib.len().min(rem);
    out.extend_from_slice(&f.extra_dib[..copy]);
    out.resize(14 + f.dib_size as usize, 0);
    out.extend_from_slice(f.palette_and_masks);
    out.extend_from_slice(f.pixels);
    out
}

#[test]
fn bmp_differential_against_image_rs() {
    let budget = ResourceBudget::default();
    let (w, h) = (13, 9); // odd width exercises 4-byte row padding

    // RGB8
    let rgb = pattern_rgb(w, h);
    let spec_rgb = ImageSpec::new(w, h, PixelFormat::RGB8).unwrap();
    let ours = encode_bmp(&spec_rgb, &rgb).unwrap();
    let (fmt, dec_ours) = decode_auto(&ours, &budget).unwrap();
    assert_eq!(fmt, CodecFormat::Bmp);
    assert_eq!(dec_ours.data, rgb);
    assert_eq!(
        image_decode(&ours, ImageFormat::Bmp).to_rgb8().into_raw(),
        rgb
    );

    let theirs = image_encode(
        &DynamicImage::ImageRgb8(RgbImage::from_raw(w, h, rgb.clone()).unwrap()),
        ImageFormat::Bmp,
    );
    assert_eq!(decode_bmp(&theirs, &budget).unwrap().data, rgb);

    // RGBA8 (V4 BI_BITFIELDS)
    let rgba = pattern_rgba(w, h);
    let spec_rgba = ImageSpec::new(w, h, PixelFormat::RGBA8).unwrap();
    let ours_a = encode_bmp(&spec_rgba, &rgba).unwrap();
    let dec_a = decode_bmp(&ours_a, &budget).unwrap();
    assert_eq!(dec_a.spec.format, PixelFormat::RGBA8);
    assert_eq!(dec_a.data, rgba);
    assert_eq!(
        image_decode(&ours_a, ImageFormat::Bmp)
            .to_rgba8()
            .into_raw(),
        rgba
    );
    let theirs_a = image_encode(
        &DynamicImage::ImageRgba8(RgbaImage::from_raw(w, h, rgba.clone()).unwrap()),
        ImageFormat::Bmp,
    );
    assert_eq!(decode_bmp(&theirs_a, &budget).unwrap().data, rgba);

    // Gray8 (8-bpp paletted -> RGB8)
    let gray: Vec<u8> = (0..(w * h)).map(|i| ((i * 7) & 0xFF) as u8).collect();
    let spec_g = ImageSpec::new(w, h, PixelFormat::GRAY8).unwrap();
    let ours_g = encode_bmp(&spec_g, &gray).unwrap();
    let dec_g = decode_bmp(&ours_g, &budget).unwrap();
    assert_eq!(
        dec_g.data,
        image_decode(&ours_g, ImageFormat::Bmp).to_rgb8().into_raw()
    );
    let theirs_g = image_encode(
        &DynamicImage::ImageLuma8(GrayImage::from_raw(w, h, gray).unwrap()),
        ImageFormat::Bmp,
    );
    assert_eq!(decode_bmp(&theirs_g, &budget).unwrap().data, dec_g.data);

    // GrayAlpha8 encode -> RGBA8
    let ga = vec![10, 200, 250, 0];
    let ga_fmt = PixelFormat::new(
        ChannelLayout::GrayAlpha,
        SampleType::U8,
        BitDepth::B8,
        false,
    )
    .unwrap();
    let ours_ga = encode_bmp(&ImageSpec::new(2, 1, ga_fmt).unwrap(), &ga).unwrap();
    assert_eq!(
        decode_bmp(&ours_ga, &budget).unwrap().data,
        vec![10, 10, 10, 200, 250, 250, 250, 0]
    );
}

#[test]
fn bmp_dib_variants_bit_depths_and_rle() {
    let budget = ResourceBudget::default();

    // DIB 12 (BITMAPCOREHEADER) 2x2 24-bpp bottom-up
    let mut core = Vec::new();
    core.extend_from_slice(b"BM");
    core.extend_from_slice(&(26u32 + 16).to_le_bytes());
    core.extend_from_slice(&0u32.to_le_bytes());
    core.extend_from_slice(&26u32.to_le_bytes());
    core.extend_from_slice(&12u32.to_le_bytes());
    core.extend_from_slice(&2u16.to_le_bytes());
    core.extend_from_slice(&2u16.to_le_bytes());
    core.extend_from_slice(&1u16.to_le_bytes());
    core.extend_from_slice(&24u16.to_le_bytes());
    core.extend_from_slice(&[1, 2, 3, 4, 5, 6, 0, 0]); // bottom row (BGR)
    core.extend_from_slice(&[7, 8, 9, 10, 11, 12, 0, 0]); // top row (BGR)
    let dec = decode_bmp(&core, &budget).unwrap();
    assert_eq!(dec.data, vec![9, 8, 7, 12, 11, 10, 3, 2, 1, 6, 5, 4]);

    // 1-bpp 3x1
    let pal1 = [0, 0, 255, 0, 255, 0, 0, 0]; // idx0=red, idx1=blue
    let bmp1 = build_bmp(BmpFixture {
        w: 3,
        bpp: 1,
        clr_used: 2,
        palette_and_masks: &pal1,
        pixels: &[0b1010_0000, 0, 0, 0],
        ..Default::default()
    });
    assert_eq!(
        decode_bmp(&bmp1, &budget).unwrap().data,
        vec![0, 0, 255, 255, 0, 0, 0, 0, 255]
    );

    // 4-bpp 3x1 top-down
    let pal4 = [0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 255, 0];
    let bmp4 = build_bmp(BmpFixture {
        w: 3,
        h: -1,
        bpp: 4,
        clr_used: 3,
        palette_and_masks: &pal4,
        pixels: &[0x21, 0x00, 0, 0],
        ..Default::default()
    });
    assert_eq!(
        decode_bmp(&bmp4, &budget).unwrap().data,
        vec![255, 0, 0, 0, 255, 0, 0, 0, 0]
    );

    // 16-bpp RGB555 (BI_RGB) and RGB565 (BI_BITFIELDS)
    let px555 = [0x00, 0x7C, 0xE0, 0x03]; // red, green
    let bmp555 = build_bmp(BmpFixture {
        w: 2,
        bpp: 16,
        pixels: &px555,
        ..Default::default()
    });
    assert_eq!(
        decode_bmp(&bmp555, &budget).unwrap().data,
        vec![255, 0, 0, 0, 255, 0]
    );
    let mut masks565 = Vec::new();
    for m in [0xF800u32, 0x07E0, 0x001F] {
        masks565.extend_from_slice(&m.to_le_bytes());
    }
    let px565 = [0x00, 0xF8, 0x1F, 0x00]; // red, blue
    let bmp565 = build_bmp(BmpFixture {
        w: 2,
        bpp: 16,
        compression: 3,
        palette_and_masks: &masks565,
        pixels: &px565,
        ..Default::default()
    });
    assert_eq!(
        decode_bmp(&bmp565, &budget).unwrap().data,
        vec![255, 0, 0, 0, 0, 255]
    );

    // DIB 52, 56, 124 (V5) 32-bpp BI_BITFIELDS top-down
    let mut masks_bgra = Vec::new();
    for m in [0x00FF_0000u32, 0x0000_FF00, 0x0000_00FF, 0xFF00_0000] {
        masks_bgra.extend_from_slice(&m.to_le_bytes());
    }
    let bmp52 = build_bmp(BmpFixture {
        dib_size: 52,
        h: -2,
        bpp: 32,
        compression: 3,
        extra_dib: &masks_bgra[..12],
        pixels: &[1, 2, 3, 99, 4, 5, 6, 88],
        ..Default::default()
    });
    assert_eq!(
        decode_bmp(&bmp52, &budget).unwrap().data,
        vec![3, 2, 1, 6, 5, 4]
    );
    for dib in [56, 108, 124] {
        let b = build_bmp(BmpFixture {
            dib_size: dib,
            h: -1,
            bpp: 32,
            compression: 3,
            extra_dib: &masks_bgra,
            pixels: &[10, 20, 30, 40],
            ..Default::default()
        });
        assert_eq!(decode_bmp(&b, &budget).unwrap().data, vec![30, 20, 10, 40]);
    }
    // 32-bpp BI_RGB (opaque) and BI_ALPHABITFIELDS (comp=6)
    let bmp32_rgb = build_bmp(BmpFixture {
        bpp: 32,
        pixels: &[10, 20, 30, 0],
        ..Default::default()
    });
    assert_eq!(
        decode_bmp(&bmp32_rgb, &budget).unwrap().data,
        vec![30, 20, 10]
    );
    let bmp32_abf = build_bmp(BmpFixture {
        bpp: 32,
        compression: 6,
        palette_and_masks: &masks_bgra,
        pixels: &[10, 20, 30, 77],
        ..Default::default()
    });
    assert_eq!(
        decode_bmp(&bmp32_abf, &budget).unwrap().data,
        vec![30, 20, 10, 77]
    );

    // BI_RLE8: 5x2 with encoded run, odd absolute run (+pad), delta, EOL, EOB
    let pal = [
        0, 0, 0, 0, // 0 black
        0, 0, 255, 0, // 1 red
        0, 255, 0, 0, // 2 green
        255, 0, 0, 0, // 3 blue
    ];
    let rle8 = [
        2, 1, // bottom row: 2x red
        0, 3, 2, 3, 1, 0, // abs 3: green, blue, red + pad
        0, 0, // EOL
        0, 2, 2, 0, // delta dx=2, dy=0 (leaves [0,1] black)
        3, 3, // 3x blue
        0, 1, // EOB
    ];
    let bmp_rle8 = build_bmp(BmpFixture {
        w: 5,
        h: 2,
        bpp: 8,
        compression: 1,
        clr_used: 4,
        palette_and_masks: &pal,
        pixels: &rle8,
        ..Default::default()
    });
    let dec8 = decode_bmp(&bmp_rle8, &budget).unwrap();
    assert_eq!(
        dec8.data,
        vec![
            0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 255, 0, 0, 255, // top
            255, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 0, 0, // bottom
        ]
    );

    // BI_RLE4: 6x1 with encoded run (3 pixels: 1,2,1) + abs run (3 pixels: 3,2,1, 2 bytes even)
    let rle4 = [3, 0x12, 0, 3, 0x32, 0x10, 0, 1];
    let bmp_rle4 = build_bmp(BmpFixture {
        w: 6,
        bpp: 4,
        compression: 2,
        clr_used: 4,
        palette_and_masks: &pal,
        pixels: &rle4,
        ..Default::default()
    });
    assert_eq!(
        decode_bmp(&bmp_rle4, &budget).unwrap().data,
        vec![
            255, 0, 0, 0, 255, 0, 255, 0, 0, 0, 0, 255, 0, 255, 0, 255, 0, 0
        ]
    );
}

#[test]
fn bmp_adversarial_and_budget_bombs() {
    let budget = ResourceBudget::default();
    let pal = [0, 0, 0, 0, 255, 255, 255, 0];

    // height == i32::MIN must not overflow/panic
    let h_min = build_bmp(BmpFixture {
        h: i32::MIN,
        pixels: &[0; 4],
        ..Default::default()
    });
    assert!(decode_bmp(&h_min, &budget).is_err());

    // width <= 0, height == 0, biBitCount == 0
    for (w, h, bpp) in [(0, 1, 24), (-4, 1, 24), (4, 0, 24), (4, 4, 0)] {
        let bad = build_bmp(BmpFixture {
            w,
            h,
            bpp,
            ..Default::default()
        });
        assert!(decode_bmp(&bad, &budget).is_err());
    }

    // biClrUsed > 256 palette bomb & truncated palette & OOB palette index
    for (clr_used, px) in [(257, 0u8), (16, 0), (2, 2)] {
        let bad = build_bmp(BmpFixture {
            bpp: 8,
            clr_used,
            palette_and_masks: &pal,
            pixels: &[px, 0, 0, 0],
            ..Default::default()
        });
        assert!(decode_bmp(&bad, &budget).is_err());
    }

    // RLE overrun, delta OOB, missing EOB, top-down RLE
    let bad_rle: [(i32, &[u8]); 4] = [
        (1, &[5, 0, 0, 1]),
        (1, &[0, 2, 9, 0, 0, 1]),
        (2, &[1, 0]),
        (-1, &[2, 0, 0, 1]),
    ];
    for (h, pixels) in bad_rle {
        let bad = build_bmp(BmpFixture {
            w: 2,
            h,
            bpp: 8,
            compression: 1,
            clr_used: 2,
            palette_and_masks: &pal,
            pixels,
            ..Default::default()
        });
        assert!(decode_bmp(&bad, &budget).is_err());
    }

    // B1 dimension bomb & B2 RLE decompression ratio bomb under strict budget
    let b1 = build_bmp(BmpFixture {
        w: 100_000,
        h: 100_000,
        ..Default::default()
    });
    assert!(matches!(
        check_container_preflight(&b1, &budget),
        Err(ImgError::BudgetExceeded { .. })
    ));
    let b2 = build_bmp(BmpFixture {
        w: 1024,
        h: 1024,
        bpp: 8,
        compression: 1,
        clr_used: 2,
        palette_and_masks: &pal,
        pixels: &[0, 1],
        ..Default::default()
    });
    assert!(matches!(
        check_container_preflight(&b2, &budget),
        Err(ImgError::BudgetExceeded { .. })
    ));

    // data_offset overlapping header
    let mut bad_off = build_bmp(BmpFixture {
        pixels: &[0, 0, 0, 0],
        ..Default::default()
    });
    bad_off[10..14].copy_from_slice(&20u32.to_le_bytes());
    assert!(decode_bmp(&bad_off, &budget).is_err());

    // Strict max_live_bytes
    let tight = ResourceBudget {
        max_live_bytes: 16,
        ..ResourceBudget::default()
    };
    let small = encode_bmp(&ImageSpec::new(4, 4, PixelFormat::RGB8).unwrap(), &[0; 48]).unwrap();
    assert!(matches!(
        decode_bmp(&small, &tight),
        Err(ImgError::BudgetExceeded { .. })
    ));
}

// ============================================================================
// TGA tests
// ============================================================================

struct TgaFixture<'a> {
    id: &'a [u8],
    cmap_type: u8,
    img_type: u8,
    cmap_origin: u16,
    cmap_len: u16,
    cmap_depth: u8,
    w: u16,
    h: u16,
    depth: u8,
    descriptor: u8,
    cmap: &'a [u8],
    pixels: &'a [u8],
    with_footer: bool,
}

impl Default for TgaFixture<'_> {
    fn default() -> Self {
        Self {
            id: &[],
            cmap_type: 0,
            img_type: 2,
            cmap_origin: 0,
            cmap_len: 0,
            cmap_depth: 0,
            w: 1,
            h: 1,
            depth: 8,
            descriptor: 0x20,
            cmap: &[],
            pixels: &[],
            with_footer: false,
        }
    }
}

fn build_tga(f: TgaFixture<'_>) -> Vec<u8> {
    let mut out = Vec::new();
    out.push(f.id.len() as u8);
    out.push(f.cmap_type);
    out.push(f.img_type);
    out.extend_from_slice(&f.cmap_origin.to_le_bytes());
    out.extend_from_slice(&f.cmap_len.to_le_bytes());
    out.push(f.cmap_depth);
    out.extend_from_slice(&[0u8; 4]);
    out.extend_from_slice(&f.w.to_le_bytes());
    out.extend_from_slice(&f.h.to_le_bytes());
    out.push(f.depth);
    out.push(f.descriptor);
    out.extend_from_slice(f.id);
    out.extend_from_slice(f.cmap);
    out.extend_from_slice(f.pixels);
    if f.with_footer {
        out.extend_from_slice(b"\0\0\0\0\0\0\0\0TRUEVISION-XFILE.\0");
    }
    out
}

#[test]
fn tga_differential_against_image_rs_and_footer_sniff() {
    let budget = ResourceBudget::default();
    let (w, h) = (11, 7);

    let rgb = pattern_rgb(w, h);
    let ours_rgb = encode_tga(&ImageSpec::new(w, h, PixelFormat::RGB8).unwrap(), &rgb).unwrap();
    assert_eq!(sniff_container(&ours_rgb), ContainerKind::Tga);
    let (fmt, dec) = decode_auto(&ours_rgb, &budget).unwrap();
    assert_eq!(fmt, CodecFormat::Tga);
    assert_eq!(dec.data, rgb);
    assert_eq!(
        image_decode(&ours_rgb, ImageFormat::Tga)
            .to_rgb8()
            .into_raw(),
        rgb
    );
    // Strip TGA 2.0 footer -> headerless TGA 1.0
    let v1 = &ours_rgb[..ours_rgb.len() - 26];
    assert_eq!(sniff_container(v1), ContainerKind::Unknown);
    assert_eq!(decode_tga(v1, &budget).unwrap().data, rgb);

    let theirs_rgb = image_encode(
        &DynamicImage::ImageRgb8(RgbImage::from_raw(w, h, rgb.clone()).unwrap()),
        ImageFormat::Tga,
    );
    assert_eq!(decode_tga(&theirs_rgb, &budget).unwrap().data, rgb);

    let rgba = pattern_rgba(w, h);
    let ours_rgba = encode_tga(&ImageSpec::new(w, h, PixelFormat::RGBA8).unwrap(), &rgba).unwrap();
    assert_eq!(
        image_decode(&ours_rgba, ImageFormat::Tga)
            .to_rgba8()
            .into_raw(),
        rgba
    );
    let theirs_rgba = image_encode(
        &DynamicImage::ImageRgba8(RgbaImage::from_raw(w, h, rgba.clone()).unwrap()),
        ImageFormat::Tga,
    );
    assert_eq!(decode_tga(&theirs_rgba, &budget).unwrap().data, rgba);

    let gray: Vec<u8> = (0..(w * h)).map(|i| (i * 3) as u8).collect();
    let ours_g = encode_tga(&ImageSpec::new(w, h, PixelFormat::GRAY8).unwrap(), &gray).unwrap();
    assert_eq!(
        image_decode(&ours_g, ImageFormat::Tga)
            .to_luma8()
            .into_raw(),
        gray
    );
    assert_eq!(decode_tga(&ours_g, &budget).unwrap().data, gray);

    let ga: Vec<u8> = (0..(w * h * 2)).map(|i| (i * 5) as u8).collect();
    let ga_fmt = PixelFormat::new(
        ChannelLayout::GrayAlpha,
        SampleType::U8,
        BitDepth::B8,
        false,
    )
    .unwrap();
    let ours_ga = encode_tga(&ImageSpec::new(w, h, ga_fmt).unwrap(), &ga).unwrap();
    assert_eq!(
        image_decode(&ours_ga, ImageFormat::Tga)
            .to_luma_alpha8()
            .into_raw(),
        ga
    );
    let theirs_ga = image_encode(
        &DynamicImage::ImageLumaA8(GrayAlphaImage::from_raw(w, h, ga.clone()).unwrap()),
        ImageFormat::Tga,
    );
    assert_eq!(decode_tga(&theirs_ga, &budget).unwrap().data, ga);
}

#[test]
fn tga_all_types_origins_and_adversarial() {
    let budget = ResourceBudget::default();

    // Type 1 color-mapped with non-zero cmap_origin=2, 24-bit BGR cmap
    let cmap = [0, 0, 255, 0, 255, 0]; // 2=red, 3=green
    let t1 = build_tga(TgaFixture {
        id: b"id",
        cmap_type: 1,
        img_type: 1,
        cmap_origin: 2,
        cmap_len: 2,
        cmap_depth: 24,
        w: 2,
        cmap: &cmap,
        pixels: &[2, 3],
        ..Default::default()
    });
    assert_eq!(
        decode_tga(&t1, &budget).unwrap().data,
        vec![255, 0, 0, 0, 255, 0]
    );

    // Type 2 15-bit and 16-bit true-color
    for depth in [15, 16] {
        let t2 = build_tga(TgaFixture {
            w: 2,
            depth,
            pixels: &[0x00, 0x7C, 0x1F, 0x00],
            ..Default::default()
        });
        assert_eq!(
            decode_tga(&t2, &budget).unwrap().data,
            vec![255, 0, 0, 0, 0, 255]
        );
    }

    // Type 9 RLE color-mapped (32-bit BGRA cmap)
    let cmap32 = [10, 20, 30, 40, 50, 60, 70, 80];
    let t9 = build_tga(TgaFixture {
        cmap_type: 1,
        img_type: 9,
        cmap_len: 2,
        cmap_depth: 32,
        w: 3,
        cmap: &cmap32,
        pixels: &[0x81, 0, 0x00, 1],
        with_footer: true,
        ..Default::default()
    });
    assert_eq!(
        decode_tga(&t9, &budget).unwrap().data,
        vec![30, 20, 10, 40, 30, 20, 10, 40, 70, 60, 50, 80]
    );

    // Type 10 RLE 24-bpp, bottom-left origin (descriptor 0x00)
    let t10 = build_tga(TgaFixture {
        img_type: 10,
        w: 2,
        h: 2,
        depth: 24,
        descriptor: 0x00,
        pixels: &[0x81, 1, 2, 3, 0x01, 4, 5, 6, 7, 8, 9],
        with_footer: true,
        ..Default::default()
    });
    assert_eq!(
        decode_tga(&t10, &budget).unwrap().data,
        vec![6, 5, 4, 9, 8, 7, 3, 2, 1, 3, 2, 1]
    );

    // Type 11 RLE gray across all 4 origin bits
    let cases = [
        (0x20, vec![1, 2, 3, 4]), // top-left
        (0x30, vec![2, 1, 4, 3]), // top-right
        (0x00, vec![3, 4, 1, 2]), // bottom-left
        (0x10, vec![4, 3, 2, 1]), // bottom-right
    ];
    for (descriptor, expected) in cases {
        let t11 = build_tga(TgaFixture {
            img_type: 11,
            w: 2,
            h: 2,
            descriptor,
            pixels: &[0x03, 1, 2, 3, 4],
            ..Default::default()
        });
        assert_eq!(decode_tga(&t11, &budget).unwrap().data, expected);
    }

    // Adversarial: RLE overrun, palette below origin, palette OOB, zero dims, B1, B2, B4
    let rle_over = build_tga(TgaFixture {
        img_type: 11,
        w: 2,
        pixels: &[0x85, 9],
        ..Default::default()
    });
    assert!(decode_tga(&rle_over, &budget).is_err());
    for idx in [1u8, 4] {
        let bad_pal = build_tga(TgaFixture {
            cmap_type: 1,
            img_type: 1,
            cmap_origin: 2,
            cmap_len: 2,
            cmap_depth: 24,
            cmap: &cmap,
            pixels: &[idx],
            ..Default::default()
        });
        assert!(decode_tga(&bad_pal, &budget).is_err());
    }
    let zero_w = build_tga(TgaFixture {
        w: 0,
        h: 4,
        depth: 24,
        ..Default::default()
    });
    assert!(decode_tga(&zero_w, &budget).is_err());
    let b1 = build_tga(TgaFixture {
        img_type: 10,
        w: 65_535,
        h: 65_535,
        depth: 32,
        pixels: &[0x80, 0, 0, 0, 0],
        with_footer: true,
        ..Default::default()
    });
    assert!(matches!(
        check_container_preflight(&b1, &budget),
        Err(ImgError::BudgetExceeded { .. })
    ));
    let b2 = build_tga(TgaFixture {
        img_type: 11,
        w: 1024,
        h: 1024,
        pixels: &[0xFF, 0],
        with_footer: true,
        ..Default::default()
    });
    assert!(matches!(
        decode_tga(&b2, &budget),
        Err(ImgError::BudgetExceeded { .. })
    ));
    let tight_meta = ResourceBudget {
        max_metadata_bytes: 4,
        ..ResourceBudget::default()
    };
    let b4 = build_tga(TgaFixture {
        id: b"0123456789",
        img_type: 3,
        pixels: &[7],
        ..Default::default()
    });
    assert!(matches!(
        decode_tga(&b4, &tight_meta),
        Err(ImgError::BudgetExceeded { .. })
    ));
    let wide_spec = ImageSpec::new(65_536, 1, PixelFormat::GRAY8).unwrap();
    assert!(encode_tga(&wide_spec, &vec![0u8; 65_536]).is_err());
}

// ============================================================================
// Radiance HDR tests
// ============================================================================

#[test]
fn hdr_differential_orientations_xyze_and_adversarial() {
    let budget = ResourceBudget::default();
    let (w, h) = (37, 11); // triggers adaptive RLE
    let mut floats = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            if x < 6 {
                // Constant run to exercise RLE encoding
                floats.extend_from_slice(&[0.5, 1.25, 4.0]);
            } else {
                floats.extend_from_slice(&[
                    (x as f32) * 0.1,
                    (y as f32) * 0.25,
                    if x == 10 && y == 0 {
                        0.0
                    } else {
                        0.01 * ((x + y) as f32)
                    },
                ]);
            }
        }
    }
    let bytes_f32: Vec<u8> = floats.iter().flat_map(|v| v.to_ne_bytes()).collect();
    let fmt_f32 =
        PixelFormat::new(ChannelLayout::Rgb, SampleType::F32, BitDepth::B32, false).unwrap();
    let spec = ImageSpec::new(w, h, fmt_f32).unwrap();
    let ours = encode_hdr(&spec, &bytes_f32).unwrap();
    let (fmt, dec) = decode_auto(&ours, &budget).unwrap();
    assert_eq!(fmt, CodecFormat::Hdr);
    assert_eq!(dec.spec.color.transfer, TransferFn::Linear);
    assert_eq!(dec.spec.color.primaries, Primaries::Srgb);
    let img_ref = image_decode(&ours, ImageFormat::Hdr).to_rgb32f().into_raw();
    let our_samples = dec.samples_f32().unwrap();
    assert_eq!(our_samples.len(), img_ref.len());
    for (a, b) in our_samples.iter().zip(&img_ref) {
        assert_eq!(a.to_bits(), b.to_bits(), "bit mismatch {a} vs {b}");
    }

    // DecodedImage::{to,from}_rgba_f32 round-trip for (F32, Rgb)
    let rgba_f32 = dec.to_rgba_f32().unwrap();
    let rebuilt =
        DecodedImage::from_rgba_f32(dec.spec.clone(), dec.capabilities, &rgba_f32).unwrap();
    assert_eq!(rebuilt.data, dec.data);

    // image-rs encoded -> libimg decoded (bit-exact)
    let theirs = image_encode(
        &DynamicImage::ImageRgb32F(Rgb32FImage::from_raw(w, h, floats).unwrap()),
        ImageFormat::Hdr,
    );
    let dec_theirs = decode_hdr(&theirs, &budget).unwrap().samples_f32().unwrap();
    let ref_theirs = image_decode(&theirs, ImageFormat::Hdr)
        .to_rgb32f()
        .into_raw();
    assert_eq!(dec_theirs, ref_theirs);

    // #?RGBE flat scanline (w=3 < 8) + exponent 0, 1, 255
    let mut flat = b"#?RGBE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 3\n".to_vec();
    flat.extend_from_slice(&[200, 150, 100, 0]); // exp 0 -> 0.0
    flat.extend_from_slice(&[128, 0, 0, 1]); // subnormal
    flat.extend_from_slice(&[255, 128, 0, 255]); // max finite
    let fs = decode_hdr(&flat, &budget).unwrap().samples_f32().unwrap();
    assert_eq!(&fs[0..3], &[0.0, 0.0, 0.0]);
    assert!(fs[3] > 0.0 && fs[3].is_finite());
    assert!(fs[6] > 1e30 && fs[6].is_finite());

    // Legacy (old) RLE with [1,1,1,count]
    let mut old = b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 4\n".to_vec();
    old.extend_from_slice(&[128, 64, 32, 129, 1, 1, 1, 3]);
    let os = decode_hdr(&old, &budget).unwrap().samples_f32().unwrap();
    for px in os.chunks_exact(3) {
        assert_eq!(px, &[1.0, 0.5, 0.25]);
    }

    // XYZE D65 white (X=0.95047, Y=1.0, Z=1.08883) -> ~[1, 1, 1] linear sRGB
    let mut xyze = b"#?RADIANCE\nFORMAT=32-bit_rle_xyze\n\n-Y 1 +X 1\n".to_vec();
    xyze.extend_from_slice(&[122, 128, 139, 129]); // 122/128=0.953, 1.0, 139/128=1.086
    let xs = decode_hdr(&xyze, &budget).unwrap().samples_f32().unwrap();
    for c in xs {
        assert!((c - 1.0).abs() < 0.03, "xyze white {c}");
    }

    // All 8 orientations on a 2x2 image with distinct R values 1, 2, 3, 4 (at e=131 -> /32)
    let px_vals = [
        [32u8, 0, 0, 131],
        [64, 0, 0, 131],
        [96, 0, 0, 131],
        [128, 0, 0, 131],
    ];
    let orientations = [
        ("-Y 2 +X 2", [1.0, 2.0, 3.0, 4.0]),
        ("-Y 2 -X 2", [2.0, 1.0, 4.0, 3.0]),
        ("+Y 2 +X 2", [3.0, 4.0, 1.0, 2.0]),
        ("+Y 2 -X 2", [4.0, 3.0, 2.0, 1.0]),
        ("+X 2 -Y 2", [1.0, 3.0, 2.0, 4.0]),
        ("+X 2 +Y 2", [2.0, 4.0, 1.0, 3.0]),
        ("-X 2 -Y 2", [3.0, 1.0, 4.0, 2.0]),
        ("-X 2 +Y 2", [4.0, 2.0, 3.0, 1.0]),
    ];
    for (res_line, expected) in orientations {
        let mut buf = format!("#?RADIANCE\n\n{res_line}\n").into_bytes();
        for p in px_vals {
            buf.extend_from_slice(&p);
        }
        let s = decode_hdr(&buf, &budget).unwrap().samples_f32().unwrap();
        assert_eq!([s[0], s[3], s[6], s[9]], expected, "orient {res_line}");
    }

    // encode_hdr sanitizes NaN / negative / Inf / subnormal and accepts RGBA F32
    let weird: [f32; 12] = [
        f32::NAN,
        -5.0,
        1e-45,
        0.5,
        f32::INFINITY,
        1.0,
        0.0,
        1.0,
        f32::MAX,
        0.0,
        0.0,
        0.0,
    ];
    let wb: Vec<u8> = weird.iter().flat_map(|v| v.to_ne_bytes()).collect();
    let enc_w = encode_hdr(&ImageSpec::new(3, 1, PixelFormat::RGBA_F32).unwrap(), &wb).unwrap();
    let dec_w = decode_hdr(&enc_w, &budget).unwrap().samples_f32().unwrap();
    assert_eq!(&dec_w[0..3], &[0.0, 0.0, 0.0]);
    assert!(dec_w.iter().all(|v| v.is_finite()));

    // Adversarial: zero literal count, adaptive RLE overrun, width mismatch, old RLE at pos 0,
    // old RLE shift overflow, header line-count bomb, overlong line, B1, B2
    let mut rle_zero = b"#?RADIANCE\n\n-Y 1 +X 8\n".to_vec();
    rle_zero.extend_from_slice(&[2, 2, 0, 8, 0]);
    assert!(decode_hdr(&rle_zero, &budget).is_err());

    let mut rle_over = b"#?RADIANCE\n\n-Y 1 +X 8\n".to_vec();
    rle_over.extend_from_slice(&[2, 2, 0, 8, 128 + 20, 42]);
    assert!(decode_hdr(&rle_over, &budget).is_err());

    let mut rle_w = b"#?RADIANCE\n\n-Y 1 +X 8\n".to_vec();
    rle_w.extend_from_slice(&[2, 2, 0, 9]);
    assert!(decode_hdr(&rle_w, &budget).is_err());

    let mut old_pos0 = b"#?RADIANCE\n\n-Y 1 +X 2\n".to_vec();
    old_pos0.extend_from_slice(&[1, 1, 1, 1]);
    assert!(decode_hdr(&old_pos0, &budget).is_err());

    let mut old_shift = b"#?RADIANCE\n\n-Y 1 +X 4\n".to_vec();
    old_shift.extend_from_slice(&[
        10, 10, 10, 128, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0,
    ]);
    assert!(decode_hdr(&old_shift, &budget).is_err());

    let mut many_lines = String::from("#?RADIANCE\n");
    for _ in 0..3000 {
        many_lines.push_str("#c\n");
    }
    many_lines.push_str("\n-Y 1 +X 1\n");
    assert!(check_container_preflight(many_lines.as_bytes(), &budget).is_err());

    let long_line = format!("#?RADIANCE\n#{}\n\n-Y 1 +X 1\n", "a".repeat(20_000));
    assert!(check_container_preflight(long_line.as_bytes(), &budget).is_err());

    assert!(matches!(
        check_container_preflight(b"#?RADIANCE\n\n-Y 100000 +X 100000\n", &budget),
        Err(ImgError::BudgetExceeded { .. })
    ));
    assert!(matches!(
        check_container_preflight(b"#?RADIANCE\n\n-Y 512 +X 512\n\x02\x02\x02\x00", &budget),
        Err(ImgError::BudgetExceeded { .. })
    ));
}

// ============================================================================
// ICO tests
// ============================================================================

fn wrap_single_ico(w: u8, h: u8, bpp: u16, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(22 + payload.len());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&[w, h, 0, 0]);
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&bpp.to_le_bytes());
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(&22u32.to_le_bytes());
    out.extend_from_slice(payload);
    out
}

#[test]
fn ico_differential_multi_entry_and_mask_and_adversarial() {
    let budget = ResourceBudget::default();

    // Multi-entry: 16x16 BMP DIB + 32x32 PNG
    let px16 = pattern_rgba(16, 16);
    let px32 = pattern_rgba(32, 32);
    let s16 = ImageSpec::new(16, 16, PixelFormat::RGBA8).unwrap();
    let s32 = ImageSpec::new(32, 32, PixelFormat::RGBA8).unwrap();
    let multi = encode_ico_entries(&[
        IcoEntryInput {
            spec: &s16,
            data: &px16,
            payload: IcoPayloadFormat::Bmp,
        },
        IcoEntryInput {
            spec: &s32,
            data: &px32,
            payload: IcoPayloadFormat::Png,
        },
    ])
    .unwrap();
    let (fmt, best) = decode_auto(&multi, &budget).unwrap();
    assert_eq!(fmt, CodecFormat::Ico);
    assert_eq!(best.data, px32);
    assert_eq!(
        image_decode(&multi, ImageFormat::Ico).to_rgba8().into_raw(),
        px32
    );
    let all = decode_ico_entries(&multi, &budget).unwrap();
    assert_eq!(all.len(), 2);
    assert_eq!(all[0].data, px16);
    assert_eq!(all[1].data, px32);

    // Single BMP-backed ICO compared against image-rs
    let bmp_only = encode_ico_entries(&[IcoEntryInput {
        spec: &s16,
        data: &px16,
        payload: IcoPayloadFormat::Bmp,
    }])
    .unwrap();
    assert_eq!(
        image_decode(&bmp_only, ImageFormat::Ico)
            .to_rgba8()
            .into_raw(),
        px16
    );

    // 256x256 encoded as 0x00 in ICONDIRENTRY
    let px256 = pattern_rgba(256, 256);
    let ico256 = encode_ico(
        &ImageSpec::new(256, 256, PixelFormat::RGBA8).unwrap(),
        &px256,
    )
    .unwrap();
    assert_eq!((ico256[6], ico256[7]), (0, 0));
    assert_eq!(decode_ico(&ico256, &budget).unwrap().data, px256);
    assert_eq!(
        image_decode(&ico256, ImageFormat::Ico)
            .to_rgba8()
            .into_raw(),
        px256
    );

    // 24-bpp BMP DIB (5x2, doubled height=4) with 1-bit AND mask
    let mut dib24 = Vec::new();
    dib24.extend_from_slice(&40u32.to_le_bytes());
    dib24.extend_from_slice(&5i32.to_le_bytes());
    dib24.extend_from_slice(&4i32.to_le_bytes()); // 2 * 2
    dib24.extend_from_slice(&1u16.to_le_bytes());
    dib24.extend_from_slice(&24u16.to_le_bytes());
    dib24.extend_from_slice(&[0u8; 24]);
    // row_stride = ceil(5*24/32)*4 = 16
    let mut row = [0u8; 16];
    for x in 0..5 {
        row[x * 3] = 10;
        row[x * 3 + 1] = 20;
        row[x * 3 + 2] = 30 + x as u8;
    }
    dib24.extend_from_slice(&row); // bottom
    dib24.extend_from_slice(&row); // top
    // AND mask (bottom-up, stride 4): bottom = 0b1010_0000 (x=0,2 transparent), top = 0b0000_1000 (x=4 transparent)
    dib24.extend_from_slice(&[0b1010_0000, 0, 0, 0]);
    dib24.extend_from_slice(&[0b0000_1000, 0, 0, 0]);
    let ico24 = wrap_single_ico(5, 2, 24, &dib24);
    let dec24 = decode_ico(&ico24, &budget).unwrap();
    let alphas: Vec<u8> = dec24.data.chunks_exact(4).map(|p| p[3]).collect();
    assert_eq!(alphas, vec![255, 255, 255, 255, 0, 0, 255, 0, 255, 255]);
    assert_eq!(
        image_decode(&ico24, ImageFormat::Ico).to_rgba8().into_raw(),
        dec24.data
    );

    // 32-bpp fully transparent (all-zero alpha + all-1 AND mask) round-trips as alpha=0
    let clear = vec![0u8; 2 * 2 * 4];
    let ico_clear = encode_ico_entries(&[IcoEntryInput {
        spec: &ImageSpec::new(2, 2, PixelFormat::RGBA8).unwrap(),
        data: &clear,
        payload: IcoPayloadFormat::Bmp,
    }])
    .unwrap();
    assert_eq!(decode_ico(&ico_clear, &budget).unwrap().data, clear);

    // 32-bpp legacy RGB0 (all-zero alpha + all-0 AND mask) -> opaque 255
    let mut legacy = ico_clear.clone();
    let l = legacy.len();
    legacy[l - 8..].fill(0);
    let dec_leg = decode_ico(&legacy, &budget).unwrap();
    assert!(dec_leg.data.chunks_exact(4).all(|p| p[3] == 255));

    // Adversarial: odd DIB height, zero height, truncated AND mask, count=0, overlap, OOB,
    // entry-count budget, cumulative max_live_bytes, encode > 256
    let mut odd = dib24.clone();
    odd[8..12].copy_from_slice(&3i32.to_le_bytes());
    assert!(decode_ico(&wrap_single_ico(5, 2, 24, &odd), &budget).is_err());
    let mut zero_h = dib24.clone();
    zero_h[8..12].copy_from_slice(&0i32.to_le_bytes());
    assert!(decode_ico(&wrap_single_ico(5, 2, 24, &zero_h), &budget).is_err());
    assert!(
        decode_ico(
            &wrap_single_ico(5, 2, 24, &dib24[..dib24.len() - 4]),
            &budget
        )
        .is_err()
    );
    assert!(decode_ico(&[0, 0, 1, 0, 0, 0], &budget).is_err());
    let mut overlap = ico24.clone();
    overlap[18..22].copy_from_slice(&10u32.to_le_bytes());
    assert!(decode_ico(&overlap, &budget).is_err());
    let mut oob = ico24.clone();
    oob[14..18].copy_from_slice(&9999u32.to_le_bytes());
    assert!(decode_ico(&oob, &budget).is_err());

    let tight_frames = ResourceBudget {
        max_frames: 1,
        ..ResourceBudget::default()
    };
    assert!(decode_ico(&multi, &tight_frames).is_err());

    let tight_live = ResourceBudget {
        max_live_bytes: 4096, // fits 32x32 (4096) alone, not 16x16 (1024) + 32x32 (4096)
        ..ResourceBudget::default()
    };
    assert!(decode_ico_entries(&multi, &tight_live).is_err());
    assert!(
        encode_ico(
            &ImageSpec::new(257, 1, PixelFormat::RGBA8).unwrap(),
            &vec![0; 257 * 4]
        )
        .is_err()
    );
}

// ============================================================================
// AVIF tests
// ============================================================================

fn mp4_box(fourcc: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + body.len());
    out.extend_from_slice(&((8 + body.len()) as u32).to_be_bytes());
    out.extend_from_slice(fourcc);
    out.extend_from_slice(body);
    out
}

fn full_box(fourcc: &[u8; 4], version: u8, flags: u32, body: &[u8]) -> Vec<u8> {
    let mut inner = Vec::with_capacity(4 + body.len());
    inner.push(version);
    inner.push(((flags >> 16) & 0xFF) as u8);
    inner.push(((flags >> 8) & 0xFF) as u8);
    inner.push((flags & 0xFF) as u8);
    inner.extend_from_slice(body);
    mp4_box(fourcc, &inner)
}

fn ftyp_box(major: &[u8; 4], compat: &[[u8; 4]]) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(major);
    body.extend_from_slice(&0u32.to_be_bytes());
    for c in compat {
        body.extend_from_slice(c);
    }
    mp4_box(b"ftyp", &body)
}

fn infe_v2(id: u16, item_type: &[u8; 4]) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(&id.to_be_bytes());
    b.extend_from_slice(&0u16.to_be_bytes());
    b.extend_from_slice(item_type);
    b.push(0);
    full_box(b"infe", 2, 0, &b)
}

fn extract_mdat_payload(avif: &[u8]) -> Vec<u8> {
    let mut pos = 0;
    while pos + 8 <= avif.len() {
        let sz = u32::from_be_bytes(avif[pos..pos + 4].try_into().unwrap()) as usize;
        if &avif[pos + 4..pos + 8] == b"mdat" {
            return avif[pos + 8..pos + sz].to_vec();
        }
        pos += sz;
    }
    panic!("no mdat box found");
}

fn find_box<'a>(buf: &'a [u8], target: &[u8; 4]) -> Option<&'a [u8]> {
    let mut pos = 0;
    while pos + 8 <= buf.len() {
        let sz = u32::from_be_bytes(buf[pos..pos + 4].try_into().unwrap()) as usize;
        if sz < 8 || pos + sz > buf.len() {
            return None;
        }
        if &buf[pos + 4..pos + 8] == target {
            return Some(&buf[pos + 8..pos + sz]);
        }
        pos += sz;
    }
    None
}

fn build_idat_iloc(entries: &[(u16, u32, u32)]) -> Vec<u8> {
    let mut b = Vec::new();
    b.push(0x44); // offset_size=4, length_size=4
    b.push(0x00); // base_offset_size=0, index_size=0
    b.extend_from_slice(&(entries.len() as u16).to_be_bytes());
    for &(id, off, len) in entries {
        b.extend_from_slice(&id.to_be_bytes());
        b.extend_from_slice(&1u16.to_be_bytes()); // construction_method = 1 (idat)
        b.extend_from_slice(&0u16.to_be_bytes()); // dref = 0
        b.extend_from_slice(&1u16.to_be_bytes()); // extent_count = 1
        b.extend_from_slice(&off.to_be_bytes());
        b.extend_from_slice(&len.to_be_bytes());
    }
    full_box(b"iloc", 1, 0, &b)
}

fn iref_entry_v0(kind: &[u8; 4], from: u16, to: &[u16]) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(&from.to_be_bytes());
    b.extend_from_slice(&(to.len() as u16).to_be_bytes());
    for &t in to {
        b.extend_from_slice(&t.to_be_bytes());
    }
    mp4_box(kind, &b)
}

#[test]
fn avif_brand_detection() {
    assert!(is_avif_brand(&ftyp_box(b"avif", &[*b"mif1"])));
    assert!(is_avif_brand(&ftyp_box(b"avis", &[*b"avif"])));
    assert!(is_avif_brand(&ftyp_box(b"mif1", &[*b"miaf"])));
    assert!(is_avif_brand(&ftyp_box(b"mif1", &[*b"heic", *b"avif"])));
    assert!(!is_avif_brand(&ftyp_box(b"heic", &[*b"mif1"])));
    assert!(!is_avif_brand(&ftyp_box(b"mif1", &[*b"heic"])));
    assert!(!is_avif_brand(&ftyp_box(b"mp42", &[*b"isom"])));
}

#[test]
fn avif_roundtrip_8bit_alpha_10bit_and_mono() {
    let budget = ResourceBudget::default();
    let (w, h) = (16, 16);
    let fast_opts = AvifEncodeOptions {
        quality: 95.0,
        alpha_quality: 95.0,
        speed: 10,
        bit_depth: AvifBitDepth::Eight,
    };

    // 8-bit RGB smooth gradient
    let mut rgb = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            rgb.extend_from_slice(&[(x * 16) as u8, (y * 16) as u8, 128]);
        }
    }
    let spec_rgb = ImageSpec::new(w, h, PixelFormat::RGB8).unwrap();
    let avif_rgb = encode_avif_with_options(&spec_rgb, &rgb, fast_opts).unwrap();
    let (fmt, dec_rgb) = decode_auto(&avif_rgb, &budget).unwrap();
    assert_eq!(fmt, CodecFormat::Avif);
    assert_eq!(dec_rgb.spec.format, PixelFormat::RGB8);
    assert_eq!(dec_rgb.spec.color.alpha, AlphaMode::Opaque);
    let max_err = rgb
        .iter()
        .zip(&dec_rgb.data)
        .map(|(&a, &b)| a.abs_diff(b))
        .max()
        .unwrap();
    assert!(max_err <= 12, "8-bit RGB AVIF max_err={max_err}");

    // 8-bit RGBA with varying alpha (0, 128, 255)
    let mut rgba = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            let a = if x < 4 {
                0
            } else if x < 12 {
                128
            } else {
                255
            };
            rgba.extend_from_slice(&[200, (y * 12) as u8, 60, a]);
        }
    }
    let spec_rgba = ImageSpec::new(w, h, PixelFormat::RGBA8).unwrap();
    let avif_rgba = encode_avif_with_options(&spec_rgba, &rgba, fast_opts).unwrap();
    let dec_rgba = decode_avif(&avif_rgba, &budget).unwrap();
    assert_eq!(dec_rgba.spec.format, PixelFormat::RGBA8);
    assert_eq!(dec_rgba.spec.color.alpha, AlphaMode::Straight);
    for (s, d) in rgba.chunks_exact(4).zip(dec_rgba.data.chunks_exact(4)) {
        assert!(s[3].abs_diff(d[3]) <= 12, "alpha {} vs {}", s[3], d[3]);
        if s[3] > 0 {
            for c in 0..3 {
                assert!(s[c].abs_diff(d[c]) <= 20, "ch {c}: {} vs {}", s[c], d[c]);
            }
        }
    }

    // Monochrome: decode the alpha item directly as primary by flipping pitm in avif_rgba
    let meta_body = &find_box(&avif_rgba, b"meta").unwrap()[4..];
    let iref_body = &find_box(meta_body, b"iref").unwrap()[4..];
    let auxl_body = find_box(iref_body, b"auxl").unwrap();
    let alpha_item_id = u16::from_be_bytes([auxl_body[0], auxl_body[1]]);
    let mut mono_avif = avif_rgba.clone();
    let pitm_pos = mono_avif
        .windows(4)
        .position(|w| w == b"pitm")
        .expect("pitm");
    mono_avif[pitm_pos + 8..pitm_pos + 10].copy_from_slice(&alpha_item_id.to_be_bytes());
    let dec_mono = decode_avif(&mono_avif, &budget).unwrap();
    assert_eq!(dec_mono.spec.format, PixelFormat::RGB8);
    for (s, d) in rgba.chunks_exact(4).zip(dec_mono.data.chunks_exact(3)) {
        assert_eq!(d[0], d[1]);
        assert_eq!(d[1], d[2]);
        assert!(s[3].abs_diff(d[0]) <= 12, "mono {} vs {}", s[3], d[0]);
    }

    // 10-bit U8 -> AvifBitDepth::Ten
    let avif_10 = encode_avif_with_options(
        &spec_rgb,
        &rgb,
        AvifEncodeOptions {
            bit_depth: AvifBitDepth::Ten,
            ..fast_opts
        },
    )
    .unwrap();
    let dec_10 = decode_avif(&avif_10, &budget).unwrap();
    assert_eq!(dec_10.spec.format.sample_type, SampleType::U16);
    assert_eq!(dec_10.spec.format.bit_depth.bits(), 10);
    let f10 = dec_10.to_rgba_f32().unwrap();
    for (s, d) in rgb.chunks_exact(3).zip(&f10) {
        for c in 0..3 {
            assert!((f32::from(s[c]) / 255.0 - d[c]).abs() < 0.06);
        }
    }

    // 10-bit U16 RGBA (Identity/GBR) via encode_avif default
    let fmt_u16 = PixelFormat::new(
        ChannelLayout::Rgba,
        SampleType::U16,
        BitDepth::new(10).unwrap(),
        false,
    )
    .unwrap();
    let mut u16_bytes = Vec::with_capacity((w * h * 8) as usize);
    for y in 0..h {
        for x in 0..w {
            for v in [(x * 60) as u16, (y * 60) as u16, 512u16, 768u16] {
                u16_bytes.extend_from_slice(&v.to_ne_bytes());
            }
        }
    }
    let spec_u16 = ImageSpec::new(w, h, fmt_u16).unwrap();
    let avif_u16 = encode_avif(&spec_u16, &u16_bytes).unwrap();
    let dec_u16 = decode_avif(&avif_u16, &budget).unwrap();
    assert_eq!(dec_u16.spec.format.bit_depth.bits(), 10);
    assert_eq!(dec_u16.spec.format.layout, ChannelLayout::Rgba);
    let s_out = dec_u16.samples_u16().unwrap();
    assert!(s_out.iter().all(|&v| v <= 1023));
    for y in 0..h as usize {
        for x in 0..w as usize {
            let base = (y * w as usize + x) * 4;
            let exp = [(x * 60) as i32, (y * 60) as i32, 512, 768];
            for c in 0..4 {
                assert!(
                    (i32::from(s_out[base + c]) - exp[c]).abs() <= 40,
                    "10-bit U16 mismatch at ({x},{y}) c={c}: got {} exp {}",
                    s_out[base + c],
                    exp[c]
                );
            }
        }
    }

    // U16 input with explicit AvifBitDepth::Eight honors 8-bit output & RGBA values
    let avif_u16_to_8 = encode_avif_with_options(
        &spec_u16,
        &u16_bytes,
        AvifEncodeOptions {
            quality: 90.0,
            alpha_quality: 95.0,
            speed: 10,
            bit_depth: AvifBitDepth::Eight,
        },
    )
    .unwrap();
    let dec_u16_to_8 = decode_avif(&avif_u16_to_8, &budget).unwrap();
    assert_eq!(dec_u16_to_8.spec.format, PixelFormat::RGBA8);
    for y in 0..h as usize {
        for x in 0..w as usize {
            let base = (y * w as usize + x) * 4;
            let exp10 = [(x * 60) as i32, (y * 60) as i32, 512, 768];
            for (c, &e10) in exp10.iter().enumerate() {
                let exp8 = (e10 * 255 + 511) / 1023;
                assert!(
                    (i32::from(dec_u16_to_8.data[base + c]) - exp8).abs() <= 16,
                    "U16->8-bit mismatch at ({x},{y}) c={c}: got {} exp {exp8}",
                    dec_u16_to_8.data[base + c]
                );
            }
        }
    }

    // encode_format dispatch smoke for Gray8
    let gray_img = DecodedImage::new(
        ImageSpec::new(8, 8, PixelFormat::GRAY8).unwrap(),
        DecodeCapabilities::default(),
        vec![180u8; 64],
    )
    .unwrap();
    let enc_g = encode_format(&gray_img, CodecFormat::Avif).unwrap();
    let dec_g = decode_avif(&enc_g, &budget).unwrap();
    assert!((i32::from(dec_g.data[0]) - 180).abs() <= 10);
}

#[test]
fn avif_grid_and_b7_bombs() {
    let budget = ResourceBudget::default();
    let opts = AvifEncodeOptions {
        quality: 98.0,
        alpha_quality: 98.0,
        speed: 10,
        bit_depth: AvifBitDepth::Eight,
    };
    let s8 = ImageSpec::new(8, 8, PixelFormat::RGB8).unwrap();
    let red_avif = encode_avif_with_options(&s8, &[240, 10, 10].repeat(64), opts).unwrap();
    let blue_avif = encode_avif_with_options(&s8, &[10, 20, 240].repeat(64), opts).unwrap();
    let red_obu = extract_mdat_payload(&red_avif);
    let blue_obu = extract_mdat_payload(&blue_avif);

    // 2x2 ImageGrid cropped to 14x13 using idat construction_method=1
    let grid_desc = [
        0u8, 0, // version=0, flags=0 (16-bit dims)
        1, 1, // rows_minus_1=1 (2), cols_minus_1=1 (2)
        0, 14, 0, 13, // output 14x13
    ];
    let mut idat = Vec::new();
    let off_grid = 0u32;
    idat.extend_from_slice(&grid_desc);
    let off_red = idat.len() as u32;
    idat.extend_from_slice(&red_obu);
    let off_blue = idat.len() as u32;
    idat.extend_from_slice(&blue_obu);

    let mut iinf_body = 3u16.to_be_bytes().to_vec();
    iinf_body.extend_from_slice(&infe_v2(1, b"grid"));
    iinf_body.extend_from_slice(&infe_v2(2, b"av01"));
    iinf_body.extend_from_slice(&infe_v2(3, b"av01"));

    let iloc = build_idat_iloc(&[
        (1, off_grid, grid_desc.len() as u32),
        (2, off_red, red_obu.len() as u32),
        (3, off_blue, blue_obu.len() as u32),
    ]);
    let iref = full_box(b"iref", 0, 0, &iref_entry_v0(b"dimg", 1, &[2, 3, 3, 2]));
    let mut meta_inner = Vec::new();
    meta_inner.extend_from_slice(&full_box(b"pitm", 0, 0, &1u16.to_be_bytes()));
    meta_inner.extend_from_slice(&full_box(b"iinf", 0, 0, &iinf_body));
    meta_inner.extend_from_slice(&iloc);
    meta_inner.extend_from_slice(&iref);
    meta_inner.extend_from_slice(&mp4_box(b"idat", &idat));

    let mut grid_avif = ftyp_box(b"mif1", &[*b"avif"]);
    grid_avif.extend_from_slice(&full_box(b"meta", 0, 0, &meta_inner));
    let dec = decode_avif(&grid_avif, &budget).unwrap();
    assert_eq!((dec.spec.width, dec.spec.height), (14, 13));
    assert_eq!(dec.capabilities.tile_grid, Some((2, 2)));
    assert_eq!(dec.capabilities.tile_shape, Some((8, 8)));
    let px = |x: usize, y: usize| &dec.data[(y * 14 + x) * 3..(y * 14 + x + 1) * 3];
    assert!(px(2, 2)[0] > 200 && px(2, 2)[2] < 40); // top-left red
    assert!(px(10, 2)[2] > 200 && px(10, 2)[0] < 40); // top-right blue
    assert!(px(2, 10)[2] > 200 && px(2, 10)[0] < 40); // bottom-left blue
    assert!(px(10, 10)[0] > 200 && px(10, 10)[2] < 40); // bottom-right red

    // B7: self-referential dimg (1 -> 1)
    let make_iref_bomb = |entries: Vec<u8>| {
        let mut b = ftyp_box(b"avif", &[*b"mif1"]);
        let iref = full_box(b"iref", 0, 0, &entries);
        b.extend_from_slice(&full_box(b"meta", 0, 0, &iref));
        b
    };
    let self_loop = make_iref_bomb(iref_entry_v0(b"dimg", 1, &[1]));
    assert!(matches!(
        check_container_preflight(&self_loop, &budget),
        Err(ImgError::CycleDetected { .. })
    ));

    // B7: 2-node cyclic dimg (1 -> 2 -> 1) and cyclic auxl (1 -> 2 -> 1)
    for kind in [b"dimg", b"auxl"] {
        let mut e = iref_entry_v0(kind, 1, &[2]);
        e.extend_from_slice(&iref_entry_v0(kind, 2, &[1]));
        let bomb = make_iref_bomb(e);
        assert!(matches!(
            check_container_preflight(&bomb, &budget),
            Err(ImgError::CycleDetected { .. })
        ));
    }

    // Valid premultiplied pair (auxl: 2 -> 1, prem: 1 -> 2) is NOT flagged as a cycle
    let mut prem_ok = iref_entry_v0(b"auxl", 2, &[1]);
    prem_ok.extend_from_slice(&iref_entry_v0(b"prem", 1, &[2]));
    assert!(check_container_preflight(&make_iref_bomb(prem_ok), &budget).is_ok());

    // B7: deeply nested meta boxes
    let mut nested = Vec::new();
    for _ in 0..80 {
        nested = full_box(b"meta", 0, 0, &nested);
    }
    let mut deep = ftyp_box(b"avif", &[]);
    deep.extend_from_slice(&nested);
    assert!(check_container_preflight(&deep, &budget).is_err());

    // B1: huge ispe
    let mut ispe_body = Vec::new();
    ispe_body.extend_from_slice(&100_000u32.to_be_bytes());
    ispe_body.extend_from_slice(&100_000u32.to_be_bytes());
    let ipco = mp4_box(b"ipco", &full_box(b"ispe", 0, 0, &ispe_body));
    let iprp = mp4_box(b"iprp", &ipco);
    let mut b1 = ftyp_box(b"avif", &[]);
    b1.extend_from_slice(&full_box(b"meta", 0, 0, &iprp));
    assert!(matches!(
        check_container_preflight(&b1, &budget),
        Err(ImgError::BudgetExceeded { .. })
    ));

    // Spoofed small ispe (1x1) with huge AV1 OBU_SEQUENCE_HEADER (65536x65536)
    // reduced_still_picture_header=1: profile=0(3), still=1(1), reduced=1(1), level=0(5),
    // w_bits-1=15(4), h_bits-1=15(4), max_w-1=0xFFFF(16), max_h-1=0xFFFF(16) -> 50 bits
    let seq_payload = [
        0b0001_1000,
        0b0011_1111,
        0b1111_1111,
        0xFF,
        0xFF,
        0xFF,
        0xFF,
    ];
    let mut obu = vec![0x0A, seq_payload.len() as u8]; // OBU_SEQUENCE_HEADER + has_size
    obu.extend_from_slice(&seq_payload);
    let mut spoof_iinf = 1u16.to_be_bytes().to_vec();
    spoof_iinf.extend_from_slice(&infe_v2(1, b"av01"));
    let mut spoof_meta = Vec::new();
    spoof_meta.extend_from_slice(&full_box(b"pitm", 0, 0, &1u16.to_be_bytes()));
    spoof_meta.extend_from_slice(&full_box(b"iinf", 0, 0, &spoof_iinf));
    spoof_meta.extend_from_slice(&build_idat_iloc(&[(1, 0, obu.len() as u32)]));
    spoof_meta.extend_from_slice(&mp4_box(b"idat", &obu));
    let mut spoof = ftyp_box(b"avif", &[]);
    spoof.extend_from_slice(&full_box(b"meta", 0, 0, &spoof_meta));
    let tight_dim = ResourceBudget {
        max_width: 64,
        max_height: 64,
        ..ResourceBudget::default()
    };
    assert!(matches!(
        decode_avif(&spoof, &tight_dim),
        Err(ImgError::BudgetExceeded { .. })
    ));

    // B4: oversized colr prof ICC metadata
    let mut prof = b"prof".to_vec();
    prof.extend_from_slice(&[0u8; 64]);
    let icc_iprp = mp4_box(b"iprp", &mp4_box(b"ipco", &mp4_box(b"colr", &prof)));
    let mut b4 = ftyp_box(b"avif", &[]);
    b4.extend_from_slice(&full_box(b"meta", 0, 0, &icc_iprp));
    let tight_meta = ResourceBudget {
        max_metadata_bytes: 16,
        ..ResourceBudget::default()
    };
    assert!(matches!(
        decode_avif(&b4, &tight_meta),
        Err(ImgError::BudgetExceeded { .. })
    ));

    // Invalid encode options
    assert!(
        encode_avif_with_options(
            &s8,
            &[0; 192],
            AvifEncodeOptions {
                quality: f32::NAN,
                ..opts
            }
        )
        .is_err()
    );
    assert!(
        encode_avif_with_options(&s8, &[0; 192], AvifEncodeOptions { speed: 0, ..opts }).is_err()
    );
}

fn ipma_v0(entries: &[(u16, &[(bool, u8)])]) -> Vec<u8> {
    let mut body = (entries.len() as u32).to_be_bytes().to_vec();
    for &(item_id, assocs) in entries {
        body.extend_from_slice(&item_id.to_be_bytes());
        body.push(assocs.len() as u8);
        for &(essential, idx) in assocs {
            body.push(if essential { 0x80 | idx } else { idx });
        }
    }
    full_box(b"ipma", 0, 0, &body)
}

#[test]
fn avif_budget_amplification_metadata_and_cicp_guards() {
    let budget = ResourceBudget::default();
    let opts = AvifEncodeOptions {
        quality: 90.0,
        alpha_quality: 90.0,
        speed: 10,
        bit_depth: AvifBitDepth::Eight,
    };
    let s8 = ImageSpec::new(8, 8, PixelFormat::RGB8).unwrap();
    let red_avif = encode_avif_with_options(&s8, &[240, 20, 20].repeat(64), opts).unwrap();
    let red_obu = extract_mdat_payload(&red_avif);

    // P1-3(b): decoded RGB Cicp reports Identity matrix (0) and full_range = true,
    // even when the container colr nclx specifies BT.601 (6) limited-range.
    let nclx_601_limited = mp4_box(b"colr", b"nclx\x00\x01\x00\x0d\x00\x06\x00");
    let mut iinf1 = 1u16.to_be_bytes().to_vec();
    iinf1.extend_from_slice(&infe_v2(1, b"av01"));
    let mut iprp_body = mp4_box(b"ipco", &nclx_601_limited);
    iprp_body.extend_from_slice(&ipma_v0(&[(1, &[(false, 1)])]));
    let mut m = full_box(b"pitm", 0, 0, &1u16.to_be_bytes());
    m.extend_from_slice(&full_box(b"iinf", 0, 0, &iinf1));
    m.extend_from_slice(&build_idat_iloc(&[(1, 0, red_obu.len() as u32)]));
    m.extend_from_slice(&mp4_box(b"iprp", &iprp_body));
    m.extend_from_slice(&mp4_box(b"idat", &red_obu));
    let mut cicp_avif = ftyp_box(b"avif", &[*b"mif1"]);
    cicp_avif.extend_from_slice(&full_box(b"meta", 0, 0, &m));
    let dec_cicp = decode_avif(&cicp_avif, &budget).unwrap();
    let cicp = dec_cicp.spec.color.cicp.expect("cicp present");
    assert_eq!(cicp.matrix_coefficients, 0);
    assert!(cicp.full_range);

    // P1-1(a): nested 1x2 grids G1 -> [leaf, G2], G2 -> [leaf, leaf] (each 8x8 RGB = 192 B).
    // Peak live is G1 canvas (192) + G2 canvas (192) + leaf (192) = 576 B.
    let grid_1x2 = [0u8, 0, 0, 1, 0, 8, 0, 8];
    let mut idat = grid_1x2.to_vec();
    let off_leaf = idat.len() as u32;
    idat.extend_from_slice(&red_obu);
    let mut iinf3 = 3u16.to_be_bytes().to_vec();
    iinf3.extend_from_slice(&infe_v2(1, b"grid"));
    iinf3.extend_from_slice(&infe_v2(2, b"grid"));
    iinf3.extend_from_slice(&infe_v2(3, b"av01"));
    let mut iref_b = iref_entry_v0(b"dimg", 1, &[3, 2]);
    iref_b.extend_from_slice(&iref_entry_v0(b"dimg", 2, &[3, 3]));
    let mut nm = full_box(b"pitm", 0, 0, &1u16.to_be_bytes());
    nm.extend_from_slice(&full_box(b"iinf", 0, 0, &iinf3));
    nm.extend_from_slice(&build_idat_iloc(&[
        (1, 0, grid_1x2.len() as u32),
        (2, 0, grid_1x2.len() as u32),
        (3, off_leaf, red_obu.len() as u32),
    ]));
    nm.extend_from_slice(&full_box(b"iref", 0, 0, &iref_b));
    nm.extend_from_slice(&mp4_box(b"idat", &idat));
    let mut nested_grid = ftyp_box(b"avif", &[*b"mif1"]);
    nested_grid.extend_from_slice(&full_box(b"meta", 0, 0, &nm));
    let tight_384 = ResourceBudget {
        max_live_bytes: 384, // fits 2 * 192, not 3 * 192
        ..ResourceBudget::default()
    };
    assert!(matches!(
        decode_avif(&nested_grid, &tight_384),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::LiveBytes,
            ..
        })
    ));
    let fit_576 = ResourceBudget {
        max_live_bytes: 576,
        ..ResourceBudget::default()
    };
    assert!(decode_avif(&nested_grid, &fit_576).is_ok());

    // P1-1(a): color + alpha + out peak live check (8x8 RGBA: 192 + 64 + 256 = 512 B).
    let s8a = ImageSpec::new(8, 8, PixelFormat::RGBA8).unwrap();
    let rgba_avif = encode_avif_with_options(&s8a, &[200, 10, 10, 128].repeat(64), opts).unwrap();
    assert!(matches!(
        decode_avif(
            &rgba_avif,
            &ResourceBudget {
                max_live_bytes: 511,
                ..ResourceBudget::default()
            }
        ),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::LiveBytes,
            ..
        })
    ));
    assert!(
        decode_avif(
            &rgba_avif,
            &ResourceBudget {
                max_live_bytes: 512,
                ..ResourceBudget::default()
            }
        )
        .is_ok()
    );

    // P1-1(b): ispe-less B2 ratio bomb via 1024x1024 OBU_SEQUENCE_HEADER (3 MiB from ~120 B)
    // profile=0(3), still=1(1), reduced=1(1), level=0(5), w_bits-1=9(4), h_bits-1=9(4),
    // max_w-1=1023(10), max_h-1=1023(10) -> 38 bits
    let seq_1024 = [0b0001_1000, 0b0010_0110, 0b0111_1111, 0xFF, 0b1111_1100];
    let mut obu_1024 = vec![0x0A, seq_1024.len() as u8];
    obu_1024.extend_from_slice(&seq_1024);
    let mut b2m = full_box(b"pitm", 0, 0, &1u16.to_be_bytes());
    b2m.extend_from_slice(&full_box(b"iinf", 0, 0, &iinf1));
    b2m.extend_from_slice(&build_idat_iloc(&[(1, 0, obu_1024.len() as u32)]));
    b2m.extend_from_slice(&mp4_box(b"idat", &obu_1024));
    let mut b2_av01 = ftyp_box(b"avif", &[]);
    b2_av01.extend_from_slice(&full_box(b"meta", 0, 0, &b2m));
    assert!(matches!(
        decode_avif(&b2_av01, &budget),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::DecompressedRatio,
            ..
        })
    ));

    // P1-1(b): ispe-less B2 ratio bomb via ImageGrid descriptor (1024x1024 = 3 MiB from ~120 B)
    let big_grid = [0u8, 0, 0, 0, 0x04, 0x00, 0x04, 0x00];
    let mut iinf_g = 1u16.to_be_bytes().to_vec();
    iinf_g.extend_from_slice(&infe_v2(1, b"grid"));
    let mut gm = full_box(b"pitm", 0, 0, &1u16.to_be_bytes());
    gm.extend_from_slice(&full_box(b"iinf", 0, 0, &iinf_g));
    gm.extend_from_slice(&build_idat_iloc(&[(1, 0, big_grid.len() as u32)]));
    gm.extend_from_slice(&mp4_box(b"idat", &big_grid));
    let mut b2_grid = ftyp_box(b"avif", &[]);
    b2_grid.extend_from_slice(&full_box(b"meta", 0, 0, &gm));
    assert!(matches!(
        decode_avif(&b2_grid, &budget),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::DecompressedRatio,
            ..
        })
    ));

    // P1-2(a): sibling zero-sized iloc boxes (2 * 2048 extents) rejected in preflight,
    // and single 2048-extent iloc rejected under max_live_bytes = 1024 in decode_avif.
    let zero_iloc = |item_id: u16, ext_count: u16| {
        let mut b = vec![0u8, 0]; // offset_size=length_size=base_offset_size=0
        b.extend_from_slice(&1u16.to_be_bytes());
        b.extend_from_slice(&item_id.to_be_bytes());
        b.extend_from_slice(&0u16.to_be_bytes()); // dref=0
        b.extend_from_slice(&ext_count.to_be_bytes());
        full_box(b"iloc", 0, 0, &b)
    };
    let mut dup_iloc_meta = zero_iloc(1, 2048);
    dup_iloc_meta.extend_from_slice(&zero_iloc(2, 2048));
    let mut dup_iloc = ftyp_box(b"avif", &[]);
    dup_iloc.extend_from_slice(&full_box(b"meta", 0, 0, &dup_iloc_meta));
    assert!(matches!(
        check_container_preflight(&dup_iloc, &budget),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::IfdEntries,
            ..
        })
    ));
    let mut one_iloc = ftyp_box(b"avif", &[]);
    one_iloc.extend_from_slice(&full_box(b"meta", 0, 0, &zero_iloc(1, 2048)));
    assert!(matches!(
        decode_avif(
            &one_iloc,
            &ResourceBudget {
                max_live_bytes: 1024,
                ..ResourceBudget::default()
            }
        ),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::LiveBytes,
            ..
        })
    ));
    // Duplicate small iinf / iloc / iref rejected in decode_avif
    for dup_box in [
        full_box(b"iinf", 0, 0, &0u16.to_be_bytes()),
        zero_iloc(1, 0),
        full_box(b"iref", 0, 0, &[]),
    ] {
        let mut dm = dup_box.clone();
        dm.extend_from_slice(&dup_box);
        let mut f = ftyp_box(b"avif", &[]);
        f.extend_from_slice(&full_box(b"meta", 0, 0, &dm));
        let err = decode_avif(&f, &budget).unwrap_err();
        assert!(err.to_string().contains("duplicate"), "got: {err}");
    }
    // Cumulative ipma associations across multiple ipma boxes
    let mut multi_ipma = mp4_box(b"ipco", &mp4_box(b"pasp", &[0, 0, 0, 1, 0, 0, 0, 1]));
    let ten = [(false, 1u8); 10];
    multi_ipma.extend_from_slice(&ipma_v0(&[(1, &ten)]));
    multi_ipma.extend_from_slice(&ipma_v0(&[(1, &ten)]));
    let mut ipma_f = ftyp_box(b"avif", &[]);
    ipma_f.extend_from_slice(&full_box(b"meta", 0, 0, &mp4_box(b"iprp", &multi_ipma)));
    assert!(matches!(
        decode_avif(
            &ipma_f,
            &ResourceBudget {
                max_ifd_entries: 16,
                ..ResourceBudget::default()
            }
        ),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::IfdEntries,
            ..
        })
    ));

    // P1-2(b): > 1 irot or > 1 imir per item rejected
    for prop in [mp4_box(b"irot", &[1]), mp4_box(b"imir", &[1])] {
        let mut ip = mp4_box(b"ipco", &prop);
        ip.extend_from_slice(&ipma_v0(&[(1, &[(true, 1), (true, 1)])]));
        let mut tm = full_box(b"pitm", 0, 0, &1u16.to_be_bytes());
        tm.extend_from_slice(&full_box(b"iinf", 0, 0, &iinf1));
        tm.extend_from_slice(&build_idat_iloc(&[(1, 0, red_obu.len() as u32)]));
        tm.extend_from_slice(&mp4_box(b"iprp", &ip));
        tm.extend_from_slice(&mp4_box(b"idat", &red_obu));
        let mut tf = ftyp_box(b"avif", &[]);
        tf.extend_from_slice(&full_box(b"meta", 0, 0, &tm));
        assert!(decode_avif(&tf, &budget).is_err());
    }

    // P1-2(c): oversized auxC rejected under max_metadata_bytes = 16
    let big_auxc = full_box(b"auxC", 0, 0, &[b'a'; 64]);
    let mut auxc_f = ftyp_box(b"avif", &[]);
    auxc_f.extend_from_slice(&full_box(
        b"meta",
        0,
        0,
        &mp4_box(b"iprp", &mp4_box(b"ipco", &big_auxc)),
    ));
    assert!(matches!(
        decode_avif(
            &auxc_f,
            &ResourceBudget {
                max_metadata_bytes: 16,
                ..ResourceBudget::default()
            }
        ),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::MetadataBytes,
            ..
        })
    ));

    // P2-1: decreasing-ID iref chain 100 -> 99 -> ... -> 1 rejected in preflight,
    // and > 2048 dimg edges fail closed even when max_ifd_entries is raised.
    let mut dec_chain = Vec::new();
    for id in (2u16..=100).rev() {
        dec_chain.extend_from_slice(&iref_entry_v0(b"dimg", id, &[id - 1]));
    }
    let mut chain_f = ftyp_box(b"avif", &[]);
    chain_f.extend_from_slice(&full_box(
        b"meta",
        0,
        0,
        &full_box(b"iref", 0, 0, &dec_chain),
    ));
    assert!(matches!(
        check_container_preflight(&chain_f, &budget),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::RecursionDepth,
            ..
        })
    ));
    let many_targets: Vec<u16> = (2u16..=2050).collect(); // 2049 edges
    let mut many_f = ftyp_box(b"avif", &[]);
    many_f.extend_from_slice(&full_box(
        b"meta",
        0,
        0,
        &full_box(b"iref", 0, 0, &iref_entry_v0(b"dimg", 1, &many_targets)),
    ));
    assert!(matches!(
        check_container_preflight(
            &many_f,
            &ResourceBudget {
                max_ifd_entries: 4096,
                ..ResourceBudget::default()
            }
        ),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::IfdEntries,
            ..
        })
    ));

    // P2-4(a): unrelated non-alpha auxl item with essential unknown property is ignored
    let mut ipco_aux = full_box(b"auxC", 0, 0, b"urn:example:gainmap\0");
    ipco_aux.extend_from_slice(&mp4_box(b"zzzz", &[1, 2, 3, 4]));
    let mut iprp_aux = mp4_box(b"ipco", &ipco_aux);
    iprp_aux.extend_from_slice(&ipma_v0(&[(2, &[(false, 1), (true, 2)])]));
    let mut iinf2 = 2u16.to_be_bytes().to_vec();
    iinf2.extend_from_slice(&infe_v2(1, b"av01"));
    iinf2.extend_from_slice(&infe_v2(2, b"av01"));
    let mut am = full_box(b"pitm", 0, 0, &1u16.to_be_bytes());
    am.extend_from_slice(&full_box(b"iinf", 0, 0, &iinf2));
    am.extend_from_slice(&build_idat_iloc(&[(1, 0, red_obu.len() as u32)]));
    am.extend_from_slice(&full_box(b"iref", 0, 0, &iref_entry_v0(b"auxl", 2, &[1])));
    am.extend_from_slice(&mp4_box(b"iprp", &iprp_aux));
    am.extend_from_slice(&mp4_box(b"idat", &red_obu));
    let mut aux_f = ftyp_box(b"avif", &[]);
    aux_f.extend_from_slice(&full_box(b"meta", 0, 0, &am));
    let dec_aux = decode_avif(&aux_f, &budget).unwrap();
    assert_eq!(dec_aux.spec.format, PixelFormat::RGB8);

    // P2-4(b): grid tile without its own colr nclx inherits parent grid's colr nclx
    let grid_1x1 = [0u8, 0, 0, 0, 0, 8, 0, 8];
    let mut g_idat = grid_1x1.to_vec();
    g_idat.extend_from_slice(&red_obu);
    let mut iinf_gt = 2u16.to_be_bytes().to_vec();
    iinf_gt.extend_from_slice(&infe_v2(1, b"grid"));
    iinf_gt.extend_from_slice(&infe_v2(2, b"av01"));
    let mut iprp_g = mp4_box(b"ipco", &nclx_601_limited);
    iprp_g.extend_from_slice(&ipma_v0(&[(1, &[(false, 1)])]));
    let mut gnm = full_box(b"pitm", 0, 0, &1u16.to_be_bytes());
    gnm.extend_from_slice(&full_box(b"iinf", 0, 0, &iinf_gt));
    gnm.extend_from_slice(&build_idat_iloc(&[
        (1, 0, grid_1x1.len() as u32),
        (2, grid_1x1.len() as u32, red_obu.len() as u32),
    ]));
    gnm.extend_from_slice(&full_box(b"iref", 0, 0, &iref_entry_v0(b"dimg", 1, &[2])));
    gnm.extend_from_slice(&mp4_box(b"iprp", &iprp_g));
    gnm.extend_from_slice(&mp4_box(b"idat", &g_idat));
    let mut grid_nclx = ftyp_box(b"avif", &[]);
    grid_nclx.extend_from_slice(&full_box(b"meta", 0, 0, &gnm));
    let dec_gn = decode_avif(&grid_nclx, &budget).unwrap();
    assert_eq!(dec_gn.data, dec_cicp.data);
    assert_ne!(dec_gn.data, dec_aux.data);
}

#[test]
fn ico_overlap_tie_bitfields_and_hdr_exponent_guards() {
    let budget = ResourceBudget::default();

    // P2-2: overlapping/duplicate ICO entry payload ranges rejected in preflight
    let s1 = ImageSpec::new(2, 2, PixelFormat::RGBA8).unwrap();
    let png = encode_png(&s1, &[255, 0, 0, 255].repeat(4)).unwrap();
    let mut dup_ico = Vec::new();
    dup_ico.extend_from_slice(&[0, 0, 1, 0, 2, 0]);
    let off = 6u32 + 32;
    for _ in 0..2 {
        dup_ico.extend_from_slice(&[2, 2, 0, 0, 1, 0, 32, 0]);
        dup_ico.extend_from_slice(&(png.len() as u32).to_le_bytes());
        dup_ico.extend_from_slice(&off.to_le_bytes());
    }
    dup_ico.extend_from_slice(&png);
    assert!(check_container_preflight(&dup_ico, &budget).is_err());
    assert!(decode_ico_entries(&dup_ico, &budget).is_err());

    // P2-2: cumulative decompressed ratio check across disjoint ICO entries (> 64 KiB total)
    let s128 = ImageSpec::new(128, 128, PixelFormat::RGBA8).unwrap();
    let zeros = vec![0u8; 128 * 128 * 4];
    let two_ico = encode_ico_entries(&[
        IcoEntryInput {
            spec: &s128,
            data: &zeros,
            payload: IcoPayloadFormat::Png,
        },
        IcoEntryInput {
            spec: &s128,
            data: &zeros,
            payload: IcoPayloadFormat::Png,
        },
    ])
    .unwrap();
    assert!(matches!(
        decode_ico_entries(
            &two_ico,
            &ResourceBudget {
                max_decompressed_ratio: 100,
                ..ResourceBudget::default()
            }
        ),
        Err(ImgError::BudgetExceeded {
            kind: BudgetKind::DecompressedRatio,
            ..
        })
    ));

    // P2-3: 32-bpp BI_BITFIELDS ICO DIB with zero alpha mask (dib_size=40) applies 1-bit AND mask
    let mut dib = Vec::new();
    dib.extend_from_slice(&40u32.to_le_bytes());
    dib.extend_from_slice(&2i32.to_le_bytes());
    dib.extend_from_slice(&2i32.to_le_bytes()); // doubled height: 2 * 1
    dib.extend_from_slice(&1u16.to_le_bytes());
    dib.extend_from_slice(&32u16.to_le_bytes());
    dib.extend_from_slice(&3u32.to_le_bytes()); // BI_BITFIELDS
    dib.extend_from_slice(&[0u8; 20]);
    for m in [0x00FF_0000u32, 0x0000_FF00, 0x0000_00FF] {
        dib.extend_from_slice(&m.to_le_bytes());
    }
    dib.extend_from_slice(&[0, 0, 255, 0, 0, 255, 0, 0]); // XOR: red, green (BGR0)
    dib.extend_from_slice(&[0b1000_0000, 0, 0, 0]); // AND: px0 transparent, px1 opaque
    let mut bf_ico = vec![0, 0, 1, 0, 1, 0, 2, 1, 0, 0, 1, 0, 32, 0];
    bf_ico.extend_from_slice(&(dib.len() as u32).to_le_bytes());
    bf_ico.extend_from_slice(&22u32.to_le_bytes());
    bf_ico.extend_from_slice(&dib);
    assert_eq!(
        decode_ico(&bf_ico, &budget).unwrap().data,
        vec![255, 0, 0, 0, 0, 255, 0, 255]
    );

    // P3-2: 2-way tie picks the first entry (matching preflight_ico)
    let red = [255u8, 0, 0, 255].repeat(4);
    let blue = [0u8, 0, 255, 255].repeat(4);
    let tie_ico = encode_ico_entries(&[
        IcoEntryInput {
            spec: &s1,
            data: &red,
            payload: IcoPayloadFormat::Png,
        },
        IcoEntryInput {
            spec: &s1,
            data: &blue,
            payload: IcoPayloadFormat::Png,
        },
    ])
    .unwrap();
    assert_eq!(decode_ico(&tie_ico, &budget).unwrap().data, red);

    // P3-3: HDR RGBE exponent for value just below 2^64 does not round up (biased = 64 + 128 = 192)
    let near_pow2 = f32::from_bits(2.0_f32.powi(64).to_bits() - 1);
    let f32_fmt =
        PixelFormat::new(ChannelLayout::Rgb, SampleType::F32, BitDepth::B32, false).unwrap();
    let px: Vec<u8> = [near_pow2; 3]
        .iter()
        .flat_map(|v| v.to_ne_bytes())
        .collect();
    let hdr = encode_hdr(&ImageSpec::new(1, 1, f32_fmt).unwrap(), &px).unwrap();
    assert_eq!(&hdr[hdr.len() - 4..], &[255, 255, 255, 192]);
}
