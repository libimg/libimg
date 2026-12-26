//! Clean-room DirectDraw Surface (`DDS`) decoder and uncompressed encoder.
//!
//! Supports DX9 headers and DX10 (`DDS_HEADER_DXT10`) extended headers:
//! - Uncompressed decode: `RGB8`/`BGR8`, `RGBA8`/`RGBX8`, `BGRA8`/`BGRX8`, `L8`, `A8`,
//!   `R16F`, `RGBA16F`, `R32F`, `RGBA32F` (base mip level 0, slice/face 0; full
//!   mipmap/cubemap/array/volume bounds are validated by preflight before allocation).
//! - Block-compressed decode: `BC1` (DXT1), `BC2` (DXT2/DXT3), `BC3` (DXT4/DXT5),
//!   `BC4` (UNORM/SNORM), `BC5` (UNORM/SNORM), and `BC7` (modes 0–7, per Khronos
//!   `ARB_texture_compression_bptc` Rev. 9; reserved mode byte `0x00` returns
//!   `ImgError::MalformedContainer`).
//! - Uncompressed encode: interleaved `RGBA8`, `RGBA16F`, and `RGBA32F` written with a
//!   DX10 extended header preserving sRGB/linear transfer (for `RGBA8`) and alpha mode.

use libimg_core::{
    AlphaMode, BitDepth, ChannelLayout, ColorInfo, DecodeCapabilities, ImageSpec, ImgError,
    ImgResult, PixelFormat, Primaries, ResourceBudget, SampleType, SeekTier, TransferFn,
};

use crate::preflight::{self, DdsFormat, DdsHeader, parse_dds_header};
use crate::{ContainerKind, DecodedImage};

const DDS_DX10_TOTAL_HEADER: usize = 148;
const DDSD_ENCODE_FLAGS: u32 = 0x1 | 0x2 | 0x4 | 0x8 | 0x1000; // CAPS|HEIGHT|WIDTH|PITCH|PIXELFORMAT
const DDPF_FOURCC: u32 = 0x4;
const DDSCAPS_TEXTURE: u32 = 0x1000;
const D3D10_RESOURCE_DIMENSION_TEXTURE2D: u32 = 3;

const DXGI_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_R16G16B16A16_FLOAT: u32 = 10;
const DXGI_R8G8B8A8_UNORM: u32 = 28;
const DXGI_R8G8B8A8_UNORM_SRGB: u32 = 29;

/// BC7 mode parameters (`Table.M`, Khronos `ARB_texture_compression_bptc` Rev. 9).
#[derive(Clone, Copy)]
struct Bc7Mode {
    ns: usize,
    pb: u32,
    rb: u32,
    isb: u32,
    cb: u32,
    ab: u32,
    epb: bool,
    spb: bool,
    ib: u32,
    ib2: u32,
}

#[rustfmt::skip]
const BC7_MODES: [Bc7Mode; 8] = [
    Bc7Mode { ns: 3, pb: 4, rb: 0, isb: 0, cb: 4, ab: 0, epb: true,  spb: false, ib: 3, ib2: 0 },
    Bc7Mode { ns: 2, pb: 6, rb: 0, isb: 0, cb: 6, ab: 0, epb: false, spb: true,  ib: 3, ib2: 0 },
    Bc7Mode { ns: 3, pb: 6, rb: 0, isb: 0, cb: 5, ab: 0, epb: false, spb: false, ib: 2, ib2: 0 },
    Bc7Mode { ns: 2, pb: 6, rb: 0, isb: 0, cb: 7, ab: 0, epb: true,  spb: false, ib: 2, ib2: 0 },
    Bc7Mode { ns: 1, pb: 0, rb: 2, isb: 1, cb: 5, ab: 6, epb: false, spb: false, ib: 2, ib2: 3 },
    Bc7Mode { ns: 1, pb: 0, rb: 2, isb: 0, cb: 7, ab: 8, epb: false, spb: false, ib: 2, ib2: 2 },
    Bc7Mode { ns: 1, pb: 0, rb: 0, isb: 0, cb: 7, ab: 7, epb: true,  spb: false, ib: 4, ib2: 0 },
    Bc7Mode { ns: 2, pb: 6, rb: 0, isb: 0, cb: 5, ab: 5, epb: true,  spb: false, ib: 2, ib2: 0 },
];

/// Two-subset BC7 partition table (`Table.P2`), bit `t` = subset (`0..=1`) of texel `t`.
#[rustfmt::skip]
const BC7_PARTITIONS_2: [u16; 64] = [
    0xCCCC, 0x8888, 0xEEEE, 0xECC8, 0xC880, 0xFEEC, 0xFEC8, 0xEC80,
    0xC800, 0xFFEC, 0xFE80, 0xE800, 0xFFE8, 0xFF00, 0xFFF0, 0xF000,
    0xF710, 0x008E, 0x7100, 0x08CE, 0x008C, 0x7310, 0x3100, 0x8CCE,
    0x088C, 0x3110, 0x6666, 0x366C, 0x17E8, 0x0FF0, 0x718E, 0x399C,
    0xAAAA, 0xF0F0, 0x5A5A, 0x33CC, 0x3C3C, 0x55AA, 0x9696, 0xA55A,
    0x73CE, 0x13C8, 0x324C, 0x3BDC, 0x6996, 0xC33C, 0x9966, 0x0660,
    0x0272, 0x04E4, 0x4E40, 0x2720, 0xC936, 0x936C, 0x39C6, 0x639C,
    0x9336, 0x9CC6, 0x817E, 0xE718, 0xCCF0, 0x0FCC, 0x7744, 0xEE22,
];

/// Three-subset BC7 partition table (`Table.P3`), bits `2*t..2*t+2` = subset (`0..=2`) of texel `t`.
#[rustfmt::skip]
const BC7_PARTITIONS_3: [u32; 64] = [
    0xAA68_5050, 0x6A5A_5040, 0x5A5A_4200, 0x5450_A0A8, 0xA5A5_0000, 0xA0A0_5050, 0x5555_A0A0, 0x5A5A_5050,
    0xAA55_0000, 0xAA55_5500, 0xAAAA_5500, 0x9090_9090, 0x9494_9494, 0xA4A4_A4A4, 0xA9A5_9450, 0x2A0A_4250,
    0xA594_5040, 0x0A42_5054, 0xA5A5_A500, 0x55A0_A0A0, 0xA8A8_5454, 0x6A6A_4040, 0xA4A4_5000, 0x1A1A_0500,
    0x0050_A4A4, 0xAAA5_9090, 0x1469_6914, 0x6969_1400, 0xA085_85A0, 0xAA82_1414, 0x50A4_A450, 0x6A5A_0200,
    0xA9A5_8000, 0x5090_A0A8, 0xA8A0_9050, 0x2424_2424, 0x00AA_5500, 0x2492_4924, 0x2449_9224, 0x50A5_0A50,
    0x500A_A550, 0xAAAA_4444, 0x6666_0000, 0xA5A0_A5A0, 0x50A0_50A0, 0x6928_6928, 0x44AA_AA44, 0x6666_6600,
    0xAA44_4444, 0x54A8_54A8, 0x9580_9580, 0x9696_9600, 0xA854_54A8, 0x8095_9580, 0xAA14_1414, 0x9696_0000,
    0xAAAA_1414, 0xA050_50A0, 0xA0A5_A5A0, 0x9600_0000, 0x4080_4080, 0xA9A8_A9A8, 0xAAAA_AA44, 0x2A4A_5254,
];

/// Anchor index for subset 1 of two-subset BC7 partitions (`Table.A2`).
#[rustfmt::skip]
const BC7_ANCHOR_2: [u8; 64] = [
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15,  2,  8,  2,  2,  8,  8, 15,  2,  8,  2,  2,  8,  8,  2,  2,
    15, 15,  6,  8,  2,  8, 15, 15,  2,  8,  2,  2,  2, 15, 15,  6,
     6,  2,  6,  8, 15, 15,  2,  2, 15, 15, 15, 15, 15,  2,  2, 15,
];

/// Anchor index for subset 1 of three-subset BC7 partitions (`Table.A3a`).
#[rustfmt::skip]
const BC7_ANCHOR_3A: [u8; 64] = [
     3,  3, 15, 15,  8,  3, 15, 15,  8,  8,  6,  6,  6,  5,  3,  3,
     3,  3,  8, 15,  3,  3,  6, 10,  5,  8,  8,  6,  8,  5, 15, 15,
     8, 15,  3,  5,  6, 10,  8, 15, 15,  3, 15,  5, 15, 15, 15, 15,
     3, 15,  5,  5,  5,  8,  5, 10,  5, 10,  8, 13, 15, 12,  3,  3,
];

/// Anchor index for subset 2 of three-subset BC7 partitions (`Table.A3b`).
#[rustfmt::skip]
const BC7_ANCHOR_3B: [u8; 64] = [
    15,  8,  8,  3, 15, 15,  3,  8, 15, 15, 15, 15, 15, 15, 15,  8,
    15,  8, 15,  3, 15,  8, 15,  8,  3, 15,  6, 10, 15, 15, 10,  8,
    15,  3, 15, 10, 10,  8,  9, 10,  6, 15,  8, 15,  3,  6,  6,  8,
    15,  3, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,  3, 15, 15,  8,
];

const BC7_WEIGHTS_2: [u32; 4] = [0, 21, 43, 64];
const BC7_WEIGHTS_3: [u32; 8] = [0, 9, 18, 27, 37, 46, 55, 64];
const BC7_WEIGHTS_4: [u32; 16] = [0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64];

struct BitReader128 {
    bits: u128,
    pos: u32,
}

impl BitReader128 {
    #[inline]
    fn new(block: [u8; 16]) -> Self {
        Self {
            bits: u128::from_le_bytes(block),
            pos: 0,
        }
    }

    #[inline]
    fn read(&mut self, count: u32) -> u8 {
        if count == 0 {
            return 0;
        }
        debug_assert!(count <= 8 && self.pos + count <= 128);
        let mask = (1u128 << count) - 1;
        let val = ((self.bits >> self.pos) & mask) as u8;
        self.pos += count;
        val
    }
}

#[inline]
fn rgb565_to_rgb8(c: u16) -> [u8; 3] {
    let r5 = ((c >> 11) & 0x1F) as u8;
    let g6 = ((c >> 5) & 0x3F) as u8;
    let b5 = (c & 0x1F) as u8;
    [
        (r5 << 3) | (r5 >> 2),
        (g6 << 2) | (g6 >> 4),
        (b5 << 3) | (b5 >> 2),
    ]
}

#[inline]
fn decode_bc1_block(block: [u8; 8], four_color_only: bool, opaque_alpha: bool) -> [[u8; 4]; 16] {
    let c0 = u16::from_le_bytes([block[0], block[1]]);
    let c1 = u16::from_le_bytes([block[2], block[3]]);
    let indices = u32::from_le_bytes([block[4], block[5], block[6], block[7]]);
    let [r0, g0, b0] = rgb565_to_rgb8(c0);
    let [r1, g1, b1] = rgb565_to_rgb8(c1);

    let (p2, p3) = if four_color_only || c0 > c1 {
        let lerp2 = |a: u8, b: u8| ((2 * u16::from(a) + u16::from(b) + 1) / 3) as u8;
        (
            [lerp2(r0, r1), lerp2(g0, g1), lerp2(b0, b1), 255],
            [lerp2(r1, r0), lerp2(g1, g0), lerp2(b1, b0), 255],
        )
    } else {
        let mid = |a: u8, b: u8| ((u16::from(a) + u16::from(b)) / 2) as u8;
        let a3 = if opaque_alpha { 255 } else { 0 };
        ([mid(r0, r1), mid(g0, g1), mid(b0, b1), 255], [0, 0, 0, a3])
    };
    let palette = [[r0, g0, b0, 255], [r1, g1, b1, 255], p2, p3];

    let mut out = [[0u8; 4]; 16];
    for (t, px) in out.iter_mut().enumerate() {
        *px = palette[((indices >> (2 * t)) & 0x3) as usize];
    }
    out
}

#[inline]
fn decode_bc4_unorm_block(block: [u8; 8]) -> [u8; 16] {
    let e0 = block[0];
    let e1 = block[1];
    let mut palette = [0u8; 8];
    palette[0] = e0;
    palette[1] = e1;
    let a = u16::from(e0);
    let b = u16::from(e1);
    if e0 > e1 {
        for (k, slot) in palette.iter_mut().enumerate().skip(2) {
            let k = k as u16;
            *slot = (((8 - k) * a + (k - 1) * b + 3) / 7) as u8;
        }
    } else {
        for (k, slot) in palette.iter_mut().enumerate().take(6).skip(2) {
            let k = k as u16;
            *slot = (((6 - k) * a + (k - 1) * b + 2) / 5) as u8;
        }
        palette[6] = 0;
        palette[7] = 255;
    }

    let indices = u64::from_le_bytes(block) >> 16;
    let mut out = [0u8; 16];
    for (t, slot) in out.iter_mut().enumerate() {
        *slot = palette[((indices >> (3 * t)) & 0x7) as usize];
    }
    out
}

#[inline]
fn decode_bc4_snorm_block(block: [u8; 8]) -> [f32; 16] {
    // Per D3D11 / Khronos RGTC spec, both -128 and -127 represent -1.0.
    let e0 = (block[0] as i8).max(-127);
    let e1 = (block[1] as i8).max(-127);
    let f0 = f32::from(e0) / 127.0;
    let f1 = f32::from(e1) / 127.0;
    let mut palette = [0.0f32; 8];
    palette[0] = f0;
    palette[1] = f1;
    if e0 > e1 {
        for (k, slot) in palette.iter_mut().enumerate().skip(2) {
            let k = k as f32;
            *slot = ((8.0 - k) * f0 + (k - 1.0) * f1) / 7.0;
        }
    } else {
        for (k, slot) in palette.iter_mut().enumerate().take(6).skip(2) {
            let k = k as f32;
            *slot = ((6.0 - k) * f0 + (k - 1.0) * f1) / 5.0;
        }
        palette[6] = -1.0;
        palette[7] = 1.0;
    }

    let indices = u64::from_le_bytes(block) >> 16;
    let mut out = [0.0f32; 16];
    for (t, slot) in out.iter_mut().enumerate() {
        *slot = palette[((indices >> (3 * t)) & 0x7) as usize];
    }
    out
}

#[inline]
fn bc7_unquantize(raw: u8, bits: u32, pbit: Option<u8>) -> u8 {
    let (val, prec) = match pbit {
        Some(p) => ((u16::from(raw) << 1) | u16::from(p), bits + 1),
        None => (u16::from(raw), bits),
    };
    let shifted = val << (8 - prec);
    // Compute in u16 because `prec == 8` would overflow a `u8` right shift.
    (shifted | (shifted >> prec)) as u8
}

#[inline]
fn bc7_weight(index_bits: u32, index: u8) -> u32 {
    match index_bits {
        2 => BC7_WEIGHTS_2[index as usize],
        3 => BC7_WEIGHTS_3[index as usize],
        _ => BC7_WEIGHTS_4[index as usize],
    }
}

#[inline]
fn bc7_interp(e0: u8, e1: u8, w: u32) -> u8 {
    (((64 - w) * u32::from(e0) + w * u32::from(e1) + 32) >> 6) as u8
}

fn decode_bc7_block(block: [u8; 16], offset: u64) -> ImgResult<[[u8; 4]; 16]> {
    if block[0] == 0 {
        return Err(ImgError::malformed(
            "reserved BC7 block mode (8 leading zero bits)",
            Some(offset),
        ));
    }
    let mode_idx = block[0].trailing_zeros() as usize;
    let m = BC7_MODES[mode_idx];
    let mut br = BitReader128::new(block);
    let _ = br.read((mode_idx + 1) as u32);

    let part = br.read(m.pb) as usize;
    let rot = br.read(m.rb);
    let idx_sel = br.read(m.isb);
    let num_ep = 2 * m.ns;

    let mut ep = [[0u8; 4]; 6];
    for ch in 0..3 {
        for slot in ep.iter_mut().take(num_ep) {
            slot[ch] = br.read(m.cb);
        }
    }
    if m.ab > 0 {
        for slot in ep.iter_mut().take(num_ep) {
            slot[3] = br.read(m.ab);
        }
    }

    let mut pbits = [0u8; 6];
    let has_p = m.epb || m.spb;
    if m.epb {
        for slot in pbits.iter_mut().take(num_ep) {
            *slot = br.read(1);
        }
    } else if m.spb {
        for s in 0..m.ns {
            let p = br.read(1);
            pbits[2 * s] = p;
            pbits[2 * s + 1] = p;
        }
    }

    for e in 0..num_ep {
        let p = has_p.then_some(pbits[e]);
        for c in &mut ep[e][..3] {
            *c = bc7_unquantize(*c, m.cb, p);
        }
        ep[e][3] = if m.ab > 0 {
            bc7_unquantize(ep[e][3], m.ab, p)
        } else {
            255
        };
    }

    let (anchor1, anchor2) = match m.ns {
        2 => (BC7_ANCHOR_2[part] as usize, usize::MAX),
        3 => (BC7_ANCHOR_3A[part] as usize, BC7_ANCHOR_3B[part] as usize),
        _ => (usize::MAX, usize::MAX),
    };

    let mut idx1 = [0u8; 16];
    for (t, slot) in idx1.iter_mut().enumerate() {
        let is_anchor = t == 0 || t == anchor1 || t == anchor2;
        *slot = br.read(m.ib - u32::from(is_anchor));
    }

    let mut idx2 = [0u8; 16];
    if m.ib2 > 0 {
        for (t, slot) in idx2.iter_mut().enumerate() {
            let is_anchor = t == 0 || t == anchor1 || t == anchor2;
            *slot = br.read(m.ib2 - u32::from(is_anchor));
        }
    }
    debug_assert_eq!(br.pos, 128);

    let mut out = [[0u8; 4]; 16];
    for (t, px) in out.iter_mut().enumerate() {
        let subset = match m.ns {
            1 => 0,
            2 => ((BC7_PARTITIONS_2[part] >> t) & 1) as usize,
            _ => ((BC7_PARTITIONS_3[part] >> (2 * t)) & 3) as usize,
        };
        let e0 = ep[2 * subset];
        let e1 = ep[2 * subset + 1];
        let w1 = bc7_weight(m.ib, idx1[t]);
        let (cw, aw) = if m.ib2 == 0 {
            (w1, w1)
        } else {
            let w2 = bc7_weight(m.ib2, idx2[t]);
            if idx_sel == 1 { (w2, w1) } else { (w1, w2) }
        };
        let mut rgba = [
            bc7_interp(e0[0], e1[0], cw),
            bc7_interp(e0[1], e1[1], cw),
            bc7_interp(e0[2], e1[2], cw),
            bc7_interp(e0[3], e1[3], aw),
        ];
        match rot {
            1 => rgba.swap(3, 0),
            2 => rgba.swap(3, 1),
            3 => rgba.swap(3, 2),
            _ => {}
        }
        *px = rgba;
    }
    Ok(out)
}

fn dds_pixel_format(fmt: DdsFormat) -> ImgResult<PixelFormat> {
    match fmt {
        DdsFormat::Rgb8
        | DdsFormat::Bgr8
        | DdsFormat::Rgbx8
        | DdsFormat::Bgrx8
        | DdsFormat::Bc5Unorm => Ok(PixelFormat::RGB8),
        DdsFormat::Rgba8
        | DdsFormat::Bgra8
        | DdsFormat::A8
        | DdsFormat::Bc1
        | DdsFormat::Bc2
        | DdsFormat::Bc3
        | DdsFormat::Bc7 => Ok(PixelFormat::RGBA8),
        DdsFormat::L8 | DdsFormat::Bc4Unorm => Ok(PixelFormat::GRAY8),
        DdsFormat::R16F => {
            PixelFormat::new(ChannelLayout::Gray, SampleType::F16, BitDepth::B16, false)
        }
        DdsFormat::Rgba16F => Ok(PixelFormat::RGBA_F16),
        DdsFormat::R32F | DdsFormat::Bc4Snorm => {
            PixelFormat::new(ChannelLayout::Gray, SampleType::F32, BitDepth::B32, false)
        }
        DdsFormat::Rgba32F => Ok(PixelFormat::RGBA_F32),
        DdsFormat::Bc5Snorm => {
            PixelFormat::new(ChannelLayout::Rgb, SampleType::F32, BitDepth::B32, false)
        }
    }
}

fn resolve_alpha_mode(has_alpha: bool, raw_mode: u8) -> AlphaMode {
    if !has_alpha {
        return AlphaMode::Opaque;
    }
    match raw_mode {
        2 => AlphaMode::Premultiplied,
        3 => AlphaMode::Opaque,
        _ => AlphaMode::Straight,
    }
}

fn copy_le_u16_row(src: &[u8], dst: &mut [u8]) {
    for (s, d) in src
        .as_chunks::<2>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<2>().0)
    {
        *d = u16::from_le_bytes(*s).to_ne_bytes();
    }
}

fn copy_le_u32_row(src: &[u8], dst: &mut [u8]) {
    for (s, d) in src
        .as_chunks::<4>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<4>().0)
    {
        *d = u32::from_le_bytes(*s).to_ne_bytes();
    }
}

fn decode_uncompressed(hdr: &DdsHeader, slice: &[u8], out: &mut [u8]) {
    let w = hdr.width as usize;
    let h = hdr.height as usize;
    let stride = hdr.base_row_stride;

    for y in 0..h {
        let row = &slice[y * stride..];
        match hdr.format {
            DdsFormat::L8 => {
                out[y * w..(y + 1) * w].copy_from_slice(&row[..w]);
            }
            DdsFormat::A8 => {
                let dst = &mut out[y * w * 4..(y + 1) * w * 4];
                for (&a, px) in row[..w].iter().zip(dst.as_chunks_mut::<4>().0) {
                    *px = [0, 0, 0, a];
                }
            }
            DdsFormat::Rgb8 => {
                let n = w * 3;
                out[y * n..(y + 1) * n].copy_from_slice(&row[..n]);
            }
            DdsFormat::Bgr8 => {
                let n = w * 3;
                let dst = &mut out[y * n..(y + 1) * n];
                for (s, d) in row[..n]
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .zip(dst.as_chunks_mut::<3>().0)
                {
                    *d = [s[2], s[1], s[0]];
                }
            }
            DdsFormat::Rgba8 => {
                let n = w * 4;
                out[y * n..(y + 1) * n].copy_from_slice(&row[..n]);
            }
            DdsFormat::Bgra8 => {
                let n = w * 4;
                let dst = &mut out[y * n..(y + 1) * n];
                for (s, d) in row[..n]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(dst.as_chunks_mut::<4>().0)
                {
                    *d = [s[2], s[1], s[0], s[3]];
                }
            }
            DdsFormat::Rgbx8 => {
                let dst = &mut out[y * w * 3..(y + 1) * w * 3];
                for (s, d) in row[..w * 4]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(dst.as_chunks_mut::<3>().0)
                {
                    *d = [s[0], s[1], s[2]];
                }
            }
            DdsFormat::Bgrx8 => {
                let dst = &mut out[y * w * 3..(y + 1) * w * 3];
                for (s, d) in row[..w * 4]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(dst.as_chunks_mut::<3>().0)
                {
                    *d = [s[2], s[1], s[0]];
                }
            }
            DdsFormat::R16F => {
                let n = w * 2;
                copy_le_u16_row(&row[..n], &mut out[y * n..(y + 1) * n]);
            }
            DdsFormat::Rgba16F => {
                let n = w * 8;
                copy_le_u16_row(&row[..n], &mut out[y * n..(y + 1) * n]);
            }
            DdsFormat::R32F => {
                let n = w * 4;
                copy_le_u32_row(&row[..n], &mut out[y * n..(y + 1) * n]);
            }
            DdsFormat::Rgba32F => {
                let n = w * 16;
                copy_le_u32_row(&row[..n], &mut out[y * n..(y + 1) * n]);
            }
            DdsFormat::Bc1
            | DdsFormat::Bc2
            | DdsFormat::Bc3
            | DdsFormat::Bc4Unorm
            | DdsFormat::Bc4Snorm
            | DdsFormat::Bc5Unorm
            | DdsFormat::Bc5Snorm
            | DdsFormat::Bc7 => unreachable!("block-compressed format routed separately"),
        }
    }
}

fn scatter_blocks<const BLK: usize, const BPP: usize>(
    hdr: &DdsHeader,
    slice: &[u8],
    out: &mut [u8],
    mut decode_block: impl FnMut([u8; BLK], u64) -> ImgResult<[[u8; BPP]; 16]>,
) -> ImgResult<()> {
    let w = hdr.width as usize;
    let h = hdr.height as usize;
    let bw = w.div_ceil(4);
    let bh = h.div_ceil(4);
    let blocks = slice.as_chunks::<BLK>().0;
    let base_off = hdr.data_offset as u64;

    for by in 0..bh {
        let y0 = by * 4;
        let rows = (h - y0).min(4);
        for bx in 0..bw {
            let idx = by * bw + bx;
            let off = base_off + (idx * BLK) as u64;
            let tile = decode_block(blocks[idx], off)?;
            let x0 = bx * 4;
            let cols = (w - x0).min(4);
            for ty in 0..rows {
                let dst_row = ((y0 + ty) * w + x0) * BPP;
                for tx in 0..cols {
                    let dst = dst_row + tx * BPP;
                    out[dst..dst + BPP].copy_from_slice(&tile[ty * 4 + tx]);
                }
            }
        }
    }
    Ok(())
}

#[inline]
fn split_16(block: [u8; 16]) -> ([u8; 8], [u8; 8]) {
    let mut lo = [0u8; 8];
    let mut hi = [0u8; 8];
    lo.copy_from_slice(&block[..8]);
    hi.copy_from_slice(&block[8..]);
    (lo, hi)
}

/// Decode the base 2D surface (mip 0, slice/face 0) of a DDS container under [`ResourceBudget`].
///
/// Full mipmap, cubemap, array, and volume dimensions and payload bounds are validated
/// before allocating the output pixel buffer.
pub fn decode_dds(src: &[u8], budget: &ResourceBudget) -> ImgResult<DecodedImage> {
    let report = preflight::check_container_preflight(src, budget)?;
    decode_dds_preflighted(src, budget, &report)
}

pub(crate) fn decode_dds_preflighted(
    src: &[u8],
    budget: &ResourceBudget,
    report: &preflight::PreflightReport,
) -> ImgResult<DecodedImage> {
    if report.container != ContainerKind::Dds {
        return Err(ImgError::malformed(
            format!("expected DDS container, got {:?}", report.container),
            Some(0),
        ));
    }
    let hdr = parse_dds_header(src, true, budget)?
        .ok_or_else(|| ImgError::malformed("truncated DDS header", Some(0)))?;

    let format = dds_pixel_format(hdr.format)?;
    let mut spec = ImageSpec::new(hdr.width, hdr.height, format)?;
    spec.frame_count = hdr.frames;
    let alpha = resolve_alpha_mode(format.layout.has_alpha(), hdr.alpha_mode);
    spec.color = ColorInfo {
        primaries: Primaries::Srgb,
        transfer: if hdr.srgb {
            TransferFn::Srgb
        } else {
            TransferFn::Linear
        },
        alpha,
        cicp: None,
        icc_profile: None,
    };
    budget.check_spec(&spec)?;

    let slice = &src[hdr.data_offset..hdr.data_offset + hdr.base_slice_bytes];
    // Reject reserved BC7 mode blocks before allocating the decoded raster.
    if hdr.format == DdsFormat::Bc7 {
        for (i, blk) in slice.as_chunks::<16>().0.iter().enumerate() {
            if blk[0] == 0 {
                return Err(ImgError::malformed(
                    "reserved BC7 block mode (8 leading zero bits)",
                    Some((hdr.data_offset + i * 16) as u64),
                ));
            }
        }
    }

    let out_bytes = spec.buffer_bytes()?;
    let mut out = vec![0u8; out_bytes];
    let opaque_alpha = alpha == AlphaMode::Opaque;

    match hdr.format {
        DdsFormat::Bc1 => scatter_blocks::<8, 4>(&hdr, slice, &mut out, |blk, _| {
            Ok(decode_bc1_block(blk, false, opaque_alpha))
        })?,
        DdsFormat::Bc2 => scatter_blocks::<16, 4>(&hdr, slice, &mut out, |blk, _| {
            let (a_blk, c_blk) = split_16(blk);
            let a_bits = u64::from_le_bytes(a_blk);
            let mut tile = decode_bc1_block(c_blk, true, false);
            for (t, px) in tile.iter_mut().enumerate() {
                let a4 = ((a_bits >> (4 * t)) & 0xF) as u8;
                px[3] = a4 | (a4 << 4);
            }
            Ok(tile)
        })?,
        DdsFormat::Bc3 => scatter_blocks::<16, 4>(&hdr, slice, &mut out, |blk, _| {
            let (a_blk, c_blk) = split_16(blk);
            let alphas = decode_bc4_unorm_block(a_blk);
            let mut tile = decode_bc1_block(c_blk, true, false);
            for (px, a) in tile.iter_mut().zip(alphas) {
                px[3] = a;
            }
            Ok(tile)
        })?,
        DdsFormat::Bc4Unorm => scatter_blocks::<8, 1>(&hdr, slice, &mut out, |blk, _| {
            Ok(decode_bc4_unorm_block(blk).map(|v| [v]))
        })?,
        DdsFormat::Bc4Snorm => scatter_blocks::<8, 4>(&hdr, slice, &mut out, |blk, _| {
            Ok(decode_bc4_snorm_block(blk).map(f32::to_ne_bytes))
        })?,
        DdsFormat::Bc5Unorm => scatter_blocks::<16, 3>(&hdr, slice, &mut out, |blk, _| {
            let (r_blk, g_blk) = split_16(blk);
            let rs = decode_bc4_unorm_block(r_blk);
            let gs = decode_bc4_unorm_block(g_blk);
            let mut tile = [[0u8; 3]; 16];
            for t in 0..16 {
                tile[t] = [rs[t], gs[t], 0];
            }
            Ok(tile)
        })?,
        DdsFormat::Bc5Snorm => scatter_blocks::<16, 12>(&hdr, slice, &mut out, |blk, _| {
            let (r_blk, g_blk) = split_16(blk);
            let rs = decode_bc4_snorm_block(r_blk);
            let gs = decode_bc4_snorm_block(g_blk);
            let mut tile = [[0u8; 12]; 16];
            for t in 0..16 {
                tile[t][0..4].copy_from_slice(&rs[t].to_ne_bytes());
                tile[t][4..8].copy_from_slice(&gs[t].to_ne_bytes());
            }
            Ok(tile)
        })?,
        DdsFormat::Bc7 => scatter_blocks::<16, 4>(&hdr, slice, &mut out, decode_bc7_block)?,
        _ => decode_uncompressed(&hdr, slice, &mut out),
    }

    let capabilities = DecodeCapabilities {
        seek_tier: SeekTier::TierATile2D,
        supports_roi: false,
        supports_streaming: false,
        max_bit_depth: format.bit_depth.bits(),
        min_working_set_bytes: out_bytes as u64,
        ..DecodeCapabilities::default()
    };
    DecodedImage::new(spec, capabilities, out)
}

/// Encode an interleaved uncompressed `RGBA8`, `RGBA16F`, or `RGBA32F` image as a DX10 DDS.
pub fn encode_dds(spec: &ImageSpec, data: &[u8]) -> ImgResult<Vec<u8>> {
    if spec.width == 0 || spec.height == 0 {
        return Err(ImgError::malformed(
            "DDS image dimensions must be non-zero",
            None,
        ));
    }
    if spec.format.is_planar || spec.format.layout != ChannelLayout::Rgba {
        return Err(ImgError::unsupported(
            format!(
                "DDS encoder requires interleaved RGBA8, RGBA16F, or RGBA32F, got {:?}",
                spec.format
            ),
            None,
        ));
    }
    let dxgi_format = match (spec.format.sample_type, spec.format.bit_depth) {
        (SampleType::U8, BitDepth::B8) => {
            if spec.color.transfer == TransferFn::Srgb {
                DXGI_R8G8B8A8_UNORM_SRGB
            } else {
                DXGI_R8G8B8A8_UNORM
            }
        }
        (SampleType::F16, BitDepth::B16) => DXGI_R16G16B16A16_FLOAT,
        (SampleType::F32, BitDepth::B32) => DXGI_R32G32B32A32_FLOAT,
        _ => {
            return Err(ImgError::unsupported(
                format!(
                    "DDS encoder requires interleaved RGBA8, RGBA16F, or RGBA32F, got {:?}",
                    spec.format
                ),
                None,
            ));
        }
    };

    let row_bytes = spec.row_bytes()?;
    let pitch = u32::try_from(row_bytes)
        .map_err(|_| ImgError::overflow("dds_encode_pitch", Some(row_bytes as u64), None))?;
    let expected = spec.buffer_bytes()?;
    if data.len() != expected {
        return Err(ImgError::malformed_bounds(
            "DDS encode input buffer length mismatch",
            None,
            expected as u64,
            data.len() as u64,
        ));
    }
    let total = expected.checked_add(DDS_DX10_TOTAL_HEADER).ok_or_else(|| {
        ImgError::overflow(
            "dds_encode_bytes",
            Some(expected as u64),
            Some(DDS_DX10_TOTAL_HEADER as u64),
        )
    })?;

    let alpha_mode: u32 = match spec.color.alpha {
        AlphaMode::Straight => 1,
        AlphaMode::Premultiplied => 2,
        AlphaMode::Opaque => 3,
    };

    let mut out = Vec::with_capacity(total);
    // Magic + DDS_HEADER (128 bytes).
    out.extend_from_slice(b"DDS ");
    for field in [
        124u32,
        DDSD_ENCODE_FLAGS,
        spec.height,
        spec.width,
        pitch,
        0u32, // dwDepth
        1u32, // dwMipMapCount
    ] {
        out.extend_from_slice(&field.to_le_bytes());
    }
    out.extend_from_slice(&[0u8; 44]); // dwReserved1[11]
    // DDS_PIXELFORMAT (32 bytes, FourCC = "DX10").
    out.extend_from_slice(&32u32.to_le_bytes());
    out.extend_from_slice(&DDPF_FOURCC.to_le_bytes());
    out.extend_from_slice(b"DX10");
    out.extend_from_slice(&[0u8; 20]); // bit count + RGBA masks
    // dwCaps, dwCaps2, dwCaps3, dwCaps4, dwReserved2 (20 bytes).
    out.extend_from_slice(&DDSCAPS_TEXTURE.to_le_bytes());
    out.extend_from_slice(&[0u8; 16]);
    // DDS_HEADER_DXT10 (20 bytes).
    for field in [
        dxgi_format,
        D3D10_RESOURCE_DIMENSION_TEXTURE2D,
        0u32, // miscFlag
        1u32, // arraySize
        alpha_mode,
    ] {
        out.extend_from_slice(&field.to_le_bytes());
    }
    debug_assert_eq!(out.len(), DDS_DX10_TOTAL_HEADER);

    match spec.format.sample_type {
        SampleType::U8 => out.extend_from_slice(data),
        SampleType::F16 => {
            for pair in data.as_chunks::<2>().0 {
                out.extend_from_slice(&u16::from_ne_bytes(*pair).to_le_bytes());
            }
        }
        SampleType::F32 => {
            for quad in data.as_chunks::<4>().0 {
                out.extend_from_slice(&u32::from_ne_bytes(*quad).to_le_bytes());
            }
        }
        SampleType::U16 => unreachable!("validated above"),
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bc7_partition_and_anchor_tables_satisfy_spec_invariants() {
        for (mode_idx, m) in BC7_MODES.iter().enumerate() {
            let num_ep = (2 * m.ns) as u32;
            let p_bits = if m.epb {
                num_ep
            } else if m.spb {
                m.ns as u32
            } else {
                0
            };
            let idx1_bits = 16 * m.ib - m.ns as u32;
            let idx2_bits = if m.ib2 > 0 {
                16 * m.ib2 - m.ns as u32
            } else {
                0
            };
            let total = (mode_idx as u32 + 1)
                + m.pb
                + m.rb
                + m.isb
                + num_ep * (3 * m.cb + m.ab)
                + p_bits
                + idx1_bits
                + idx2_bits;
            assert_eq!(total, 128, "BC7 mode {mode_idx} bit budget");
        }
        for i in 0..64 {
            let p2 = BC7_PARTITIONS_2[i];
            let a2 = BC7_ANCHOR_2[i];
            assert_eq!(p2 & 1, 0, "P2[{i}] texel 0 must be subset 0");
            assert_eq!((p2 >> a2) & 1, 1, "P2[{i}] anchor {a2} must be subset 1");

            let p3 = BC7_PARTITIONS_3[i];
            let a3a = BC7_ANCHOR_3A[i];
            let a3b = BC7_ANCHOR_3B[i];
            assert_eq!(p3 & 3, 0, "P3[{i}] texel 0 must be subset 0");
            assert_eq!(
                (p3 >> (2 * a3a)) & 3,
                1,
                "P3[{i}] anchor_a {a3a} must be subset 1"
            );
            assert_eq!(
                (p3 >> (2 * a3b)) & 3,
                2,
                "P3[{i}] anchor_b {a3b} must be subset 2"
            );
            for t in 0..16 {
                assert!(((p3 >> (2 * t)) & 3) < 3, "P3[{i}] texel {t} < 3");
            }
        }
    }
}
