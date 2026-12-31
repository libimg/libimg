#![forbid(unsafe_code)]
#![cfg(feature = "raw")]

//! Clean-room M20 Wave 1/4 RAW format expansion & adversarial boundary tests:
//! Pentax/Ricoh PEF, Samsung SRW, Leica RWL, Hasselblad 3FR, Leaf MOS, Epson ERF,
//! Minolta MRW, Nikon NEF 12-bit lossless & 12/14-bit lossy, Canon CR2 MakerNote &
//! `cr2_to_dng`, `CodecFormat` / `serde`, odd-origin seekable ROI (`MeteredSource`),
//! non-mis-sniffing of plain TIFF / DNG, `ResourceBudget`, and `CycleGuard`.

use libimg::codec::CodecFormat;
use libimg::core::{BitDepth, CfaPattern, ImgError, ResourceBudget};
use libimg::io::{MeteredSource, SliceSource};
use libimg::raw::{
    CameraRawFormat, DngWriteOptions, RawMosaicBuffer, RawPackFormat, cr2_to_dng,
    cr2_to_dng_with_options, decode_camera_raw, decode_camera_raw_roi_source,
    decode_camera_raw_source, decode_dng, erf_to_dng, erf_to_dng_with_options, mos_to_dng,
    mos_to_dng_with_options, mrw_to_dng, mrw_to_dng_with_options, pef_to_dng,
    pef_to_dng_with_options, preflight_camera_raw_source, rw2_to_dng, rwl_to_dng,
    rwl_to_dng_with_options, srw_to_dng, srw_to_dng_with_options, three_fr_to_dng,
    three_fr_to_dng_with_options, unpack::pack_raw_bayer,
};

const T_BYTE: u16 = 1;
const T_ASCII: u16 = 2;
const T_SHORT: u16 = 3;
const T_LONG: u16 = 4;
const T_UNDEF: u16 = 7;

fn put_u16(out: &mut Vec<u8>, v: u16, be: bool) {
    out.extend_from_slice(&if be { v.to_be_bytes() } else { v.to_le_bytes() });
}
fn put_u32(out: &mut Vec<u8>, v: u32, be: bool) {
    out.extend_from_slice(&if be { v.to_be_bytes() } else { v.to_le_bytes() });
}
fn write_u32(buf: &mut [u8], off: usize, v: u32, be: bool) {
    buf[off..off + 4].copy_from_slice(&if be { v.to_be_bytes() } else { v.to_le_bytes() });
}

struct Tag {
    id: u16,
    ty: u16,
    count: u32,
    data: Vec<u8>,
}

impl Tag {
    fn short(id: u16, v: u16, be: bool) -> Self {
        Self::shorts(id, &[v], be)
    }
    fn shorts(id: u16, vs: &[u16], be: bool) -> Self {
        let mut data = Vec::with_capacity(vs.len() * 2);
        for &v in vs {
            put_u16(&mut data, v, be);
        }
        Self {
            id,
            ty: T_SHORT,
            count: vs.len() as u32,
            data,
        }
    }
    fn long(id: u16, v: u32, be: bool) -> Self {
        Self::longs(id, &[v], be)
    }
    fn longs(id: u16, vs: &[u32], be: bool) -> Self {
        let mut data = Vec::with_capacity(vs.len() * 4);
        for &v in vs {
            put_u32(&mut data, v, be);
        }
        Self {
            id,
            ty: T_LONG,
            count: vs.len() as u32,
            data,
        }
    }
    fn bytes(id: u16, bs: &[u8]) -> Self {
        Self {
            id,
            ty: T_BYTE,
            count: bs.len() as u32,
            data: bs.to_vec(),
        }
    }
    fn undef(id: u16, bs: &[u8]) -> Self {
        Self {
            id,
            ty: T_UNDEF,
            count: bs.len() as u32,
            data: bs.to_vec(),
        }
    }
    fn ascii(id: u16, s: &str) -> Self {
        let mut data = s.as_bytes().to_vec();
        data.push(0);
        Self {
            id,
            ty: T_ASCII,
            count: data.len() as u32,
            data,
        }
    }
}

/// Appends a classic TIFF IFD at the current end of `buf`, returning its byte offset.
/// Out-of-line tag offsets are stored relative to `offset_base`.
fn append_ifd(
    buf: &mut Vec<u8>,
    be: bool,
    offset_base: usize,
    mut tags: Vec<Tag>,
    next: u32,
) -> u32 {
    if !buf.len().is_multiple_of(2) {
        buf.push(0);
    }
    tags.sort_by_key(|t| t.id);
    let ifd_off = buf.len();
    let count = tags.len();
    let mut payload_off = ifd_off + 2 + count * 12 + 4;
    let mut payloads = Vec::new();
    put_u16(buf, count as u16, be);
    for t in tags {
        put_u16(buf, t.id, be);
        put_u16(buf, t.ty, be);
        put_u32(buf, t.count, be);
        if t.data.len() <= 4 {
            let mut inline = [0u8; 4];
            inline[..t.data.len()].copy_from_slice(&t.data);
            buf.extend_from_slice(&inline);
        } else {
            put_u32(buf, (payload_off - offset_base) as u32, be);
            payload_off += t.data.len();
            payloads.extend_from_slice(&t.data);
            if !payload_off.is_multiple_of(2) {
                payload_off += 1;
                payloads.push(0);
            }
        }
    }
    put_u32(buf, next, be);
    buf.extend_from_slice(&payloads);
    ifd_off as u32
}

fn new_tiff(be: bool, magic: u16) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(if be { b"MM" } else { b"II" });
    put_u16(&mut b, magic, be);
    put_u32(&mut b, 0, be);
    b
}

fn append_blob(buf: &mut Vec<u8>, data: &[u8]) -> u32 {
    if !buf.len().is_multiple_of(2) {
        buf.push(0);
    }
    let off = buf.len() as u32;
    buf.extend_from_slice(data);
    off
}

struct BitWriter {
    bytes: Vec<u8>,
    cur: u8,
    used: u8,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            cur: 0,
            used: 0,
        }
    }
    fn push(&mut self, val: u32, len: u8) {
        for i in (0..len).rev() {
            let bit = ((val >> i) & 1) as u8;
            self.cur = (self.cur << 1) | bit;
            self.used += 1;
            if self.used == 8 {
                self.bytes.push(self.cur);
                self.cur = 0;
                self.used = 0;
            }
        }
    }
    fn finish(mut self) -> Vec<u8> {
        if self.used > 0 {
            self.bytes.push(self.cur << (8 - self.used));
        }
        self.bytes
    }
}

fn cat_and_bits(diff: i32) -> (u8, u32) {
    if diff == 0 {
        return (0, 0);
    }
    let mag = diff.unsigned_abs();
    let k = (32 - mag.leading_zeros()) as u8;
    let bits = if diff > 0 {
        diff as u32
    } else {
        (diff + ((1i32 << k) - 1)) as u32
    };
    (k, bits)
}

fn encode_vpred_dpcm(
    px: &[u16],
    w: usize,
    h: usize,
    mut vpred: [[i32; 2]; 2],
    codes: &[(u16, u8)],
) -> Vec<u8> {
    let mut bw = BitWriter::new();
    for r in 0..h {
        let mut hpred = [0i32; 2];
        for c in 0..w {
            let val = i32::from(px[r * w + c]);
            let pred = if c < 2 { vpred[r & 1][c] } else { hpred[c & 1] };
            let diff = val - pred;
            let (sym, bits) = cat_and_bits(diff);
            let (code, len) = codes[usize::from(sym)];
            bw.push(u32::from(code), len);
            bw.push(bits, sym);
            if c < 2 {
                vpred[r & 1][c] = val;
            }
            hpred[c & 1] = val;
        }
    }
    bw.finish()
}

fn canonical_codes(bits: &[u8; 16], vals: &[u8]) -> Vec<(u16, u8)> {
    let max_sym = vals.iter().copied().max().unwrap_or(0) as usize;
    let mut out = vec![(0u16, 0u8); max_sym + 1];
    let mut code = 0u32;
    let mut idx = 0usize;
    for (i, &cnt) in bits.iter().enumerate() {
        let len = (i + 1) as u8;
        for _ in 0..cnt {
            out[usize::from(vals[idx])] = (code as u16, len);
            code += 1;
            idx += 1;
        }
        code <<= 1;
    }
    out
}

fn build_pef_huff_table(nsym: usize, be: bool) -> (Vec<u8>, Vec<(u16, u8)>) {
    // Complete prefix-free code over nsym in 9..=16 using 3-bit and 4-bit codes.
    let n3 = 16 - nsym;
    let mut codes = Vec::with_capacity(nsym);
    let mut c = 0u16;
    for _ in 0..n3 {
        codes.push((c, 3));
        c += 1;
    }
    c <<= 1;
    for _ in n3..nsym {
        codes.push((c, 4));
        c += 1;
    }
    let mut raw = vec![0u8; 14];
    for &(code, len) in &codes {
        put_u16(&mut raw, code << (12 - len), be);
    }
    for &(_, len) in &codes {
        raw.push(len);
    }
    (raw, codes)
}

fn base_cfa_tags(
    w: u32,
    h: u32,
    bps: u16,
    comp: u16,
    strip_off: u32,
    strip_len: u32,
    be: bool,
) -> Vec<Tag> {
    vec![
        Tag::long(256, w, be),
        Tag::long(257, h, be),
        Tag::short(258, bps, be),
        Tag::short(259, comp, be),
        Tag::short(262, 32803, be),
        Tag::long(273, strip_off, be),
        Tag::short(277, 1, be),
        Tag::long(278, h, be),
        Tag::long(279, strip_len, be),
        Tag::shorts(33421, &[2, 2], be),
        Tag::bytes(33422, &[0, 1, 1, 2]),
    ]
}

fn pack_samples(px: &[u16], fmt: RawPackFormat) -> Vec<u8> {
    let bits = match fmt {
        RawPackFormat::Packed12Be | RawPackFormat::Packed12Le => BitDepth::B12,
        RawPackFormat::Unpacked16Le { bit_depth: 14 } => BitDepth::B14,
        _ => BitDepth::B12,
    };
    let m = RawMosaicBuffer::new(px.len() as u32, 1, CfaPattern::Rggb, bits, px.to_vec()).unwrap();
    pack_raw_bayer(&m, fmt).unwrap()
}

fn sample_mosaic(w: usize, h: usize, mask: u16) -> Vec<u16> {
    (0..w * h)
        .map(|i| ((i * 37 + (i / w) * 113 + 64) as u16) & mask)
        .collect()
}

fn assert_odd_roi(
    bytes: &[u8],
    full: &[u16],
    w: usize,
    expected_cfa: CfaPattern,
    check_subread: bool,
) {
    let b = ResourceBudget::default();
    let full_src = MeteredSource::new(SliceSource::new(bytes));
    let _ = decode_camera_raw_source(&full_src, &b).unwrap();
    let roi_src = MeteredSource::new(SliceSource::new(bytes));
    let (rx, ry, rw, rh) = (1u32, 3u32, 4u32, 4u32);
    let roi = decode_camera_raw_roi_source(&roi_src, (rx, ry, rw, rh), &b).unwrap();
    assert_eq!(roi.width(), rw);
    assert_eq!(roi.height(), rh);
    assert_eq!(roi.pattern().unwrap(), expected_cfa);
    for y in 0..rh as usize {
        for x in 0..rw as usize {
            assert_eq!(
                roi.samples[y * rw as usize + x],
                full[(ry as usize + y) * w + (rx as usize + x)]
            );
        }
    }
    if check_subread {
        assert!(
            roi_src.meter().bytes_read() * 2 < full_src.meter().bytes_read(),
            "expected ROI sub-strip read < 50%: roi={} full={}",
            roi_src.meter().bytes_read(),
            full_src.meter().bytes_read()
        );
    }
}

fn assert_dng_roundtrip(dng: &[u8], want: &[u16], w: u32, h: u32) {
    let dec = decode_dng(dng, &ResourceBudget::default()).unwrap();
    assert_eq!(dec.mosaic.width(), w);
    assert_eq!(dec.mosaic.height(), h);
    assert_eq!(dec.mosaic.samples.as_slice(), want);
}

#[test]
fn codec_format_extensions_and_format_names() {
    for ext in [
        "pef", "srw", "rwl", "3fr", "mos", "erf", "mrw", "PEF", "3FR",
    ] {
        assert_eq!(
            CodecFormat::from_extension(ext),
            Some(CodecFormat::Raw),
            "ext={ext}"
        );
    }
    assert_eq!(CameraRawFormat::ThreeFr.as_str(), "3fr");
    assert_eq!(CameraRawFormat::Pef.as_str(), "pef");
    assert_eq!(CameraRawFormat::Srw.as_str(), "srw");
    assert_eq!(CameraRawFormat::Rwl.as_str(), "rwl");
    assert_eq!(CameraRawFormat::Mos.as_str(), "mos");
    assert_eq!(CameraRawFormat::Erf.as_str(), "erf");
    assert_eq!(CameraRawFormat::Mrw.as_str(), "mrw");
}

#[test]
fn pef_packed_and_huffman_12_14_and_adversarial() {
    let b = ResourceBudget::default();
    // 1. Packed 12-bit (Compression = 32773) with seekable odd-origin ROI.
    let (w, h) = (16usize, 64usize);
    let px = sample_mosaic(w, h, 0x0FFF);
    let packed = pack_samples(&px, RawPackFormat::Packed12Be);
    let mut tiff = new_tiff(true, 42);
    let soff = append_blob(&mut tiff, &packed);
    let mut tags = base_cfa_tags(
        w as u32,
        h as u32,
        12,
        32773,
        soff,
        packed.len() as u32,
        true,
    );
    tags.push(Tag::ascii(271, "PENTAX Corporation"));
    tags.push(Tag::ascii(272, "PENTAX *ist DS"));
    let ifd0 = append_ifd(&mut tiff, true, 0, tags, 0);
    write_u32(&mut tiff, 4, ifd0, true);

    let img = decode_camera_raw(&tiff, &b).unwrap();
    assert_eq!(img.metadata.format, CameraRawFormat::Pef);
    assert_eq!(img.mosaic.samples.as_slice(), px.as_slice());
    assert_odd_roi(&tiff, &px, w, CfaPattern::Bggr, true);
    assert_dng_roundtrip(&pef_to_dng(&tiff, &b).unwrap(), &px, w as u32, h as u32);
    assert_dng_roundtrip(
        &pef_to_dng_with_options(&tiff, &DngWriteOptions::default(), &b).unwrap(),
        &px,
        w as u32,
        h as u32,
    );
    assert!(srw_to_dng(&tiff, &b).is_err());

    // 2. Lossless 12-bit (AOC\0MM file-relative) and 14-bit (PENTAX \0II MN-relative).
    for (bits, be, mn_rel) in [(12u8, true, false), (14u8, false, true)] {
        let (hw, hh) = (8usize, 6usize);
        let mask = (1u16 << bits) - 1;
        let hpx = sample_mosaic(hw, hh, mask);
        let (htab, codes) = build_pef_huff_table(usize::from(bits) + 1, be);
        let stream = encode_vpred_dpcm(&hpx, hw, hh, [[0; 2]; 2], &codes);

        let build = |table: &[u8]| -> Vec<u8> {
            let mut buf = new_tiff(be, 42);
            let s_off = append_blob(&mut buf, &stream);
            let mn_tags = vec![
                Tag::short(0x0037, 0, be),
                Tag::shorts(0x0200, &[16, 16, 16, 16], be),
                Tag::shorts(0x0201, &[16384, 8192, 8192, 12288], be),
                Tag::undef(0x0220, table),
                Tag::ascii(0x0229, "SN12345"),
            ];
            let mn_off = if mn_rel {
                let mut mn = b"PENTAX \0II".to_vec();
                append_ifd(&mut mn, false, 0, mn_tags, 0);
                let off = append_blob(&mut buf, &mn);
                (off, mn.len() as u32)
            } else {
                if !buf.len().is_multiple_of(2) {
                    buf.push(0);
                }
                let start = buf.len();
                buf.extend_from_slice(b"AOC\0MM");
                append_ifd(&mut buf, true, 0, mn_tags, 0);
                (start as u32, (buf.len() - start) as u32)
            };
            // EXIF IFD pointing MakerNote (37500) directly at mn_off.
            let exif_off = buf.len() as u32;
            put_u16(&mut buf, 1, be);
            put_u16(&mut buf, 37500, be);
            put_u16(&mut buf, T_UNDEF, be);
            put_u32(&mut buf, mn_off.1, be);
            put_u32(&mut buf, mn_off.0, be);
            put_u32(&mut buf, 0, be);

            let mut t = base_cfa_tags(
                hw as u32,
                hh as u32,
                u16::from(bits),
                65535,
                s_off,
                stream.len() as u32,
                be,
            );
            t.push(Tag::ascii(
                271,
                if mn_rel {
                    "RICOH IMAGING COMPANY, LTD."
                } else {
                    "PENTAX"
                },
            ));
            t.push(Tag::ascii(
                272,
                if mn_rel {
                    "PENTAX K-1 Mark II"
                } else {
                    "PENTAX K10D"
                },
            ));
            t.push(Tag::long(34665, exif_off, be));
            let i0 = append_ifd(&mut buf, be, 0, t, 0);
            write_u32(&mut buf, 4, i0, be);
            buf
        };

        let ok = build(&htab);
        let dec = decode_camera_raw(&ok, &b).unwrap();
        assert_eq!(dec.metadata.format, CameraRawFormat::Pef);
        assert_eq!(dec.mosaic.samples.as_slice(), hpx.as_slice());
        assert_eq!(dec.metadata.black_level, Some([16.0; 4]));
        assert!(dec.metadata.as_shot_neutral.is_some());
        assert_eq!(dec.metadata.serial_number.as_deref(), Some("SN12345"));

        // Misaligned low bit in 0x0220 fails closed.
        let mut misaligned = htab.clone();
        misaligned[if be { 15 } else { 14 }] |= 1;
        assert!(decode_camera_raw(&build(&misaligned), &b).is_err());

        // Overlapping codes (sym 1 == sym 0) fail closed.
        let mut overlap = htab.clone();
        overlap[16] = overlap[14];
        overlap[17] = overlap[15];
        assert!(decode_camera_raw(&build(&overlap), &b).is_err());

        // Incomplete table (lengthen last symbol from 4 to 5) fails closed.
        let mut incomplete = htab.clone();
        *incomplete.last_mut().unwrap() = 5;
        assert!(decode_camera_raw(&build(&incomplete), &b).is_err());
    }

    // 3. Budget enforcement & IFD0 self-cycle.
    let tight_w = ResourceBudget {
        max_width: 8,
        ..ResourceBudget::default()
    };
    assert!(decode_camera_raw(&tiff, &tight_w).is_err());
    let tight_mem = ResourceBudget {
        max_live_bytes: 16,
        ..ResourceBudget::default()
    };
    assert!(decode_camera_raw(&tiff, &tight_mem).is_err());
    let tight_read = ResourceBudget {
        max_bytes_read: 16,
        ..ResourceBudget::default()
    };
    assert!(decode_camera_raw(&tiff, &tight_read).is_err());
    let mut cyc = tiff.clone();
    let ntags = u16::from_be_bytes([cyc[ifd0 as usize], cyc[ifd0 as usize + 1]]) as usize;
    write_u32(&mut cyc, ifd0 as usize + 2 + ntags * 12, ifd0, true);
    assert!(decode_camera_raw(&cyc, &b).is_err());
}

#[test]
fn srw_variants_makernote_key_and_fail_closed() {
    let b = ResourceBudget::default();
    // 1. 32769 unpacked 16-bit LE inside BE TIFF, masked to 14 bits.
    let (w, h) = (8usize, 32usize);
    let mut px = sample_mosaic(w, h, 0x3FFF);
    px[0] = 0x3FFF;
    let mut le_bytes = Vec::with_capacity(px.len() * 2);
    for (i, &v) in px.iter().enumerate() {
        le_bytes.extend_from_slice(&(if i == 0 { 0xFFFFu16 } else { v }).to_le_bytes());
    }
    let mut tiff = new_tiff(true, 42);
    let soff = append_blob(&mut tiff, &le_bytes);
    let mut tags = base_cfa_tags(
        w as u32,
        h as u32,
        14,
        32769,
        soff,
        le_bytes.len() as u32,
        true,
    );
    tags.push(Tag::ascii(271, "SAMSUNG"));
    tags.push(Tag::ascii(272, "EX1"));
    let i0 = append_ifd(&mut tiff, true, 0, tags, 0);
    write_u32(&mut tiff, 4, i0, true);
    let dec = decode_camera_raw(&tiff, &b).unwrap();
    assert_eq!(dec.metadata.format, CameraRawFormat::Srw);
    assert_eq!(dec.mosaic.samples.as_slice(), px.as_slice());
    assert_odd_roi(&tiff, &px, w, CfaPattern::Bggr, true);
    assert_dng_roundtrip(&srw_to_dng(&tiff, &b).unwrap(), &px, w as u32, h as u32);
    assert_dng_roundtrip(
        &srw_to_dng_with_options(&tiff, &DngWriteOptions::default(), &b).unwrap(),
        &px,
        w as u32,
        h as u32,
    );
    assert!(pef_to_dng(&tiff, &b).is_err());

    // 2. 32770 without 0xA010: spp=1 MSB, spp=3 LSB.
    let px12 = sample_mosaic(8, 6, 0x0FFF);
    for (spp, fmt) in [
        (1u16, RawPackFormat::Packed12Be),
        (3u16, RawPackFormat::Packed12Le),
    ] {
        let p = pack_samples(&px12, fmt);
        let mut buf = new_tiff(false, 42);
        let so = append_blob(&mut buf, &p);
        let mut t = base_cfa_tags(8, 6, 12, 32770, so, p.len() as u32, false);
        t.retain(|x| x.id != 277);
        t.push(Tag::short(277, spp, false));
        t.push(Tag::ascii(271, "SAMSUNG"));
        t.push(Tag::ascii(272, if spp == 1 { "NX5" } else { "NX210" }));
        let off = append_ifd(&mut buf, false, 0, t, 0);
        write_u32(&mut buf, 4, off, false);
        assert_eq!(
            decode_camera_raw(&buf, &b)
                .unwrap()
                .mosaic
                .samples
                .as_slice(),
            px12.as_slice()
        );
    }

    // 3. 32770 + non-zero 0xA010 (V2) and 32773 (V3) -> UnsupportedFeature.
    for (comp, has_a010) in [(32770u16, true), (32773u16, false)] {
        let mut buf = new_tiff(false, 42);
        let so = append_blob(&mut buf, &[0u8; 64]);
        let mut t = base_cfa_tags(8, 6, 12, comp, so, 64, false);
        t.push(Tag::ascii(271, "SAMSUNG"));
        t.push(Tag::ascii(272, "NX500"));
        if has_a010 {
            t.push(Tag::long(0xA010, so, false));
        }
        let off = append_ifd(&mut buf, false, 0, t, 0);
        write_u32(&mut buf, 4, off, false);
        assert!(matches!(
            decode_camera_raw(&buf, &b),
            Err(ImgError::UnsupportedFeature { .. })
        ));
    }

    // 4. 32772 13-symbol Huffman DPCM + 0xA020 additive key + NX3000 CFA override + invalid prefix.
    let srw_codes: [(u16, u8); 13] = [
        (0b110100, 6),
        (0b11011, 5),
        (0b1111, 4),
        (0b1100, 4),
        (0b000, 3),
        (0b10, 2),
        (0b01, 2),
        (0b001, 3),
        (0b1110, 4),
        (0b1101010, 7),
        (0b11010110, 8),
        (0b110101110, 9),
        (0b1101011110, 10),
    ];
    let mut px_hi = sample_mosaic(8, 4, 0x0FFF);
    px_hi[0] = 3000; // exercises sym 12
    px_hi[1] = 1500; // exercises sym 11
    let stream = encode_vpred_dpcm(&px_hi, 8, 4, [[0; 2]; 2], &srw_codes);
    let build_32772 = |payload: &[u8], dup_tag: u16| -> Vec<u8> {
        let mut mn = Vec::new();
        let mut key = vec![0u32; 11];
        key[0] = 100;
        key[1] = 200;
        key[2] = 300;
        key[3] = 400;
        let mn_tags = vec![
            Tag::long(0, 0, false),
            Tag::long(dup_tag, 0, false),
            Tag::longs(0xA010, &[8, 4, 8, 4, 0, 0, 8, 4], false),
            Tag::longs(0xA020, &key, false),
            Tag::longs(0xA021, &[2100, 1200, 1300, 1900], false),
            Tag::longs(0xA028, &[164, 264, 364, 464], false),
        ];
        append_ifd(&mut mn, false, 0, mn_tags, 0);
        let mut buf = new_tiff(false, 42);
        let so = append_blob(&mut buf, payload);
        let exif = append_ifd(&mut buf, false, 0, vec![Tag::undef(37500, &mn)], 0);
        let mut t = base_cfa_tags(8, 4, 12, 32772, so, payload.len() as u32, false);
        t.retain(|x| x.id != 33422);
        t.push(Tag::bytes(33422, &[1, 2, 0, 1])); // NX3000 GBRG placeholder
        t.push(Tag::ascii(271, "SAMSUNG"));
        t.push(Tag::ascii(272, "NX3000"));
        t.push(Tag::long(34665, exif, false));
        let off = append_ifd(&mut buf, false, 0, t, 0);
        write_u32(&mut buf, 4, off, false);
        buf
    };
    let ok = decode_camera_raw(&build_32772(&stream, 0), &b).unwrap();
    assert_eq!(ok.mosaic.samples.as_slice(), px_hi.as_slice());
    assert_eq!(ok.metadata.black_level, Some([64.0; 4]));
    assert!(ok.metadata.as_shot_neutral.is_some());
    assert_eq!(ok.mosaic.pattern().unwrap(), CfaPattern::Grbg); // NX3000 placeholder corrected
    // Invalid 10-bit prefix 1101011111 fails closed.
    assert!(decode_camera_raw(&build_32772(&[0b1101_0111, 0b1100_0000, 0, 0], 0), &b).is_err());
    // Duplicate non-zero MakerNote tag fails closed.
    assert!(decode_camera_raw(&build_32772(&stream, 0xA010), &b).is_err());
}

#[test]
fn rwl_leica_vs_rw2_panasonic_dispatch_and_dng() {
    let b = ResourceBudget::default();
    let (w, h) = (8usize, 6usize);
    let px = sample_mosaic(w, h, 0x0FFF);
    let raw = pack_samples(&px, RawPackFormat::Unpacked16Le { bit_depth: 12 });
    let build = |make: &str| -> Vec<u8> {
        let mut buf = new_tiff(false, 0x0055);
        let so = append_blob(&mut buf, &raw);
        let tags = vec![
            Tag::short(0x0002, w as u16, false),
            Tag::short(0x0003, h as u16, false),
            Tag::short(0x0004, 0, false),
            Tag::short(0x0005, 0, false),
            Tag::short(0x0006, h as u16, false),
            Tag::short(0x0007, w as u16, false),
            Tag::short(0x0009, 1, false), // BGGR
            Tag::short(0x000A, 12, false),
            Tag::short(0x002D, 1, false), // RawFormat 1 (uncompressed)
            Tag::long(0x0118, so, false),
            Tag::long(279, raw.len() as u32, false),
            Tag::ascii(271, make),
            Tag::ascii(272, "V-Lux 5"),
        ];
        let i0 = append_ifd(&mut buf, false, 0, tags, 0);
        write_u32(&mut buf, 4, i0, false);
        buf
    };
    let rwl = build("LEICA CAMERA AG");
    let rw2 = build("Panasonic");
    let dec = decode_camera_raw(&rwl, &b).unwrap();
    assert_eq!(dec.metadata.format, CameraRawFormat::Rwl);
    assert_eq!(dec.mosaic.samples.as_slice(), px.as_slice());
    assert_dng_roundtrip(&rwl_to_dng(&rwl, &b).unwrap(), &px, w as u32, h as u32);
    assert_dng_roundtrip(
        &rwl_to_dng_with_options(&rwl, &DngWriteOptions::default(), &b).unwrap(),
        &px,
        w as u32,
        h as u32,
    );
    assert!(rw2_to_dng(&rwl, &b).is_err());
    assert!(rwl_to_dng(&rw2, &b).is_err());
}

fn build_ljpeg_header(
    (w, h): (u16, u16),
    prec: u8,
    (sof_ids, sos_ids): (&[u8], &[u8]),
    ss: u8,
    bits: &[u8; 16],
    vals: &[u8],
) -> Vec<u8> {
    let ncomp = sof_ids.len() as u8;
    let mut j = vec![0xFF, 0xD8];
    // SOF3
    j.extend_from_slice(&[0xFF, 0xC3]);
    put_u16(&mut j, 8 + 3 * u16::from(ncomp), true);
    j.push(prec);
    put_u16(&mut j, h, true);
    put_u16(&mut j, w, true);
    j.push(ncomp);
    for &cid in sof_ids {
        j.extend_from_slice(&[cid, 0x11, 0]);
    }
    // DHT (table 0)
    j.extend_from_slice(&[0xFF, 0xC4]);
    put_u16(&mut j, 2 + 1 + 16 + vals.len() as u16, true);
    j.push(0);
    j.extend_from_slice(bits);
    j.extend_from_slice(vals);
    // SOS
    j.extend_from_slice(&[0xFF, 0xDA]);
    put_u16(&mut j, 6 + 2 * u16::from(ncomp), true);
    j.push(ncomp);
    for &cid in sos_ids {
        j.extend_from_slice(&[cid, 0]);
    }
    j.extend_from_slice(&[ss, 0, 0]);
    j
}

#[test]
fn three_fr_ss8_paired_k16_clamp_and_adversarial() {
    let b = ResourceBudget::default();
    let (w, h) = (4usize, 2usize);
    // Row 0 starts with 0 (diff = -32768 -> k=16!) and 32768 (diff = 0 -> k=0).
    let px: [u16; 8] = [0, 32768, 100, 32770, 32768, 32767, 32769, 32768];
    let bits: [u8; 16] = [0, 0, 0, 0, 17, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    let vals: Vec<u8> = (0u8..=16).collect();
    let mut bw = BitWriter::new();
    for r in 0..h {
        let mut pred = [0x8000i32; 2];
        for p in 0..(w / 2) {
            let v0 = i32::from(px[r * w + p * 2]);
            let v1 = i32::from(px[r * w + p * 2 + 1]);
            let (k0, b0) = cat_and_bits(v0 - pred[0]);
            let (k1, b1) = cat_and_bits(v1 - pred[1]);
            bw.push(u32::from(k0), 5);
            bw.push(u32::from(k1), 5);
            bw.push(b0, k0);
            bw.push(b1, k1);
            pred = [v0, v1];
        }
    }
    let mut raw_bits = bw.finish();
    while !raw_bits.len().is_multiple_of(4) {
        raw_bits.push(0);
    }
    // Store as unstuffed 32-bit LE words (each 4-byte MSB-first chunk byte-swapped).
    for chunk in raw_bits.as_chunks_mut::<4>().0 {
        chunk.reverse();
    }
    let mut ljpg = build_ljpeg_header((w as u16, h as u16), 16, (&[1], &[1]), 8, &bits, &vals);
    ljpg.extend_from_slice(&raw_bits);

    let mut tiff = new_tiff(false, 42);
    let so = append_blob(&mut tiff, &ljpg);
    let mut tags = base_cfa_tags(w as u32, h as u32, 16, 7, so, ljpg.len() as u32, false);
    tags.push(Tag::ascii(271, "Hasselblad"));
    tags.push(Tag::ascii(272, "Hasselblad H3D"));
    let i0 = append_ifd(&mut tiff, false, 0, tags, 0);
    write_u32(&mut tiff, 4, i0, false);
    let dec = decode_camera_raw(&tiff, &b).unwrap();
    assert_eq!(dec.metadata.format, CameraRawFormat::ThreeFr);
    assert_eq!(dec.mosaic.samples.as_slice(), &px);
    // Odd-origin ROI skips leading row and slices mid-pair inside SS=8 Hasselblad LJPEG.
    let roi = decode_camera_raw_roi_source(&SliceSource::new(&tiff), (1, 1, 2, 1), &b).unwrap();
    assert_eq!((roi.width(), roi.height()), (2, 1));
    for rx in 0..2usize {
        assert_eq!(roi.samples[rx], px[w + (1 + rx)]);
    }
    // Standard (non-SS=8) LJPEG-92 3FR full-strip and sub-rect ROI paths.
    {
        let mut std_ljpg = build_ljpeg_header(
            (2, 4),
            16,
            (&[1, 2], &[1, 2]),
            1,
            &[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            &[0],
        );
        std_ljpg.extend_from_slice(&[0, 0, 0xFF, 0xD9]);
        let mut st = new_tiff(false, 42);
        let sso = append_blob(&mut st, &std_ljpg);
        let mut stags = base_cfa_tags(4, 4, 16, 7, sso, std_ljpg.len() as u32, false);
        stags.push(Tag::ascii(271, "Hasselblad"));
        stags.push(Tag::ascii(272, "Hasselblad H3D"));
        let si0 = append_ifd(&mut st, false, 0, stags, 0);
        write_u32(&mut st, 4, si0, false);
        let sdec = decode_camera_raw(&st, &b).unwrap();
        assert_eq!(sdec.mosaic.samples.as_slice(), &[32768u16; 16]);
        let sroi = decode_camera_raw_roi_source(&SliceSource::new(&st), (1, 1, 2, 2), &b).unwrap();
        assert_eq!(sroi.samples.as_slice(), &[32768u16; 4]);
    }
    assert_dng_roundtrip(
        &three_fr_to_dng(&tiff, &b).unwrap(),
        &px,
        w as u32,
        h as u32,
    );
    assert_dng_roundtrip(
        &three_fr_to_dng_with_options(&tiff, &DngWriteOptions::default(), &b).unwrap(),
        &px,
        w as u32,
        h as u32,
    );

    // Uncompressed StripByteCounts == w * h * 2 clamped to EOF on larger compressed image.
    let (lw, lh) = (16usize, 8usize);
    let mut bw2 = BitWriter::new();
    for _ in 0..(lw * lh) {
        bw2.push(0, 1); // all diff=0 -> 32768
    }
    let mut rb2 = bw2.finish();
    while !rb2.len().is_multiple_of(4) {
        rb2.push(0);
    }
    let bits1: [u8; 16] = [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    let mut ljpg2 = build_ljpeg_header((lw as u16, lh as u16), 16, (&[1], &[1]), 8, &bits1, &[0]);
    ljpg2.extend_from_slice(&rb2);
    assert!(ljpg2.len() < lw * lh * 2);
    let mut t2 = new_tiff(false, 42);
    let mut tags2 = base_cfa_tags(lw as u32, lh as u32, 16, 7, 0, (lw * lh * 2) as u32, false);
    tags2.push(Tag::ascii(271, "Hasselblad"));
    tags2.push(Tag::ascii(272, "H3D"));
    let i2 = append_ifd(&mut t2, false, 0, tags2, 0);
    let so2 = append_blob(&mut t2, &ljpg2);
    // Patch StripOffsets (tag 273) inside IFD0.
    let n = u16::from_le_bytes([t2[i2 as usize], t2[i2 as usize + 1]]) as usize;
    for k in 0..n {
        let e = i2 as usize + 2 + k * 12;
        if u16::from_le_bytes([t2[e], t2[e + 1]]) == 273 {
            write_u32(&mut t2, e + 8, so2, false);
        }
    }
    write_u32(&mut t2, 4, i2, false);
    let d2 = decode_camera_raw(&t2, &b).unwrap();
    assert!(d2.mosaic.samples.iter().all(|&v| v == 32768));

    // Odd width fails closed.
    let mut odd = tiff.clone();
    let no = u16::from_le_bytes([odd[i0 as usize], odd[i0 as usize + 1]]) as usize;
    for k in 0..no {
        let e = i0 as usize + 2 + k * 12;
        if u16::from_le_bytes([odd[e], odd[e + 1]]) == 256 {
            write_u32(&mut odd, e + 8, 3, false);
        }
    }
    assert!(decode_camera_raw(&odd, &b).is_err());

    // Truncated Ss=8 bitstream fails closed.
    let mut trunc_ljpg = build_ljpeg_header((4, 2), 16, (&[1], &[1]), 8, &bits, &vals);
    trunc_ljpg.extend_from_slice(&[0, 0]);
    let mut tt = new_tiff(false, 42);
    let sot = append_blob(&mut tt, &trunc_ljpg);
    let mut tagst = base_cfa_tags(4, 2, 16, 7, sot, trunc_ljpg.len() as u32, false);
    tagst.push(Tag::ascii(271, "Hasselblad"));
    let it = append_ifd(&mut tt, false, 0, tagst, 0);
    write_u32(&mut tt, 4, it, false);
    assert!(decode_camera_raw(&tt, &b).is_err());
}

fn make_pkts(name: &str, body: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; 52];
    out[0..4].copy_from_slice(b"PKTS");
    let nb = name.as_bytes();
    out[8..8 + nb.len()].copy_from_slice(nb);
    out[48..52].copy_from_slice(&(body.len() as u32).to_be_bytes());
    out.extend_from_slice(body);
    out
}

#[test]
fn mos_comp99_pkts_tiled_and_adversarial() {
    let b = ResourceBudget::default();
    let (w, h) = (4usize, 4usize);
    // 2-component LJPEG-92 with 0-based SOF3 (0,1) and 1-based SOS (1,2), all diff=0 -> 32768.
    let bits: [u8; 16] = [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    let mut ljpg = build_ljpeg_header((2, 4), 16, (&[0, 1], &[1, 2]), 1, &bits, &[0]);
    ljpg.extend_from_slice(&[0, 0, 0xFF, 0xD9]);

    let neut = make_pkts("NeutObj_neutrals", b"1000 2000 2000 1500\0");
    let ser = make_pkts("CaptProf_serial_number", b"LEAF-42\0");
    let bounds = make_pkts("CaptProf_image_bounds", b"0 0 4 4\0");
    let pat = make_pkts("CaptProf_mosaic_pattern", b"1 3 2 0\0");
    let mut inner = neut;
    inner.extend_from_slice(&ser);
    inner.extend_from_slice(&bounds);
    inner.extend_from_slice(&pat);
    let pkts = make_pkts("camera_profile", &make_pkts("sub", &inner));

    let mut tiff = new_tiff(true, 42);
    let so = append_blob(&mut tiff, &ljpg);
    let mut tags = base_cfa_tags(w as u32, h as u32, 16, 99, so, ljpg.len() as u32, true);
    tags.push(Tag::ascii(271, "Leaf"));
    tags.push(Tag::ascii(272, "Leaf Aptus 22"));
    tags.push(Tag::undef(0x8606, &pkts));
    let i0 = append_ifd(&mut tiff, true, 0, tags, 0);
    write_u32(&mut tiff, 4, i0, true);
    let dec = decode_camera_raw(&tiff, &b).unwrap();
    assert_eq!(dec.metadata.format, CameraRawFormat::Mos);
    assert_eq!(dec.mosaic.samples.as_slice(), vec![32768u16; 16].as_slice());
    assert!(dec.metadata.as_shot_neutral.is_some());
    assert_eq!(dec.metadata.serial_number.as_deref(), Some("LEAF-42"));
    let mroi = decode_camera_raw_roi_source(&SliceSource::new(&tiff), (1, 1, 2, 2), &b).unwrap();
    assert_eq!(mroi.samples.as_slice(), &[32768u16; 4]);
    assert_dng_roundtrip(&mos_to_dng(&tiff, &b).unwrap(), &[32768u16; 16], 4, 4);
    assert_dng_roundtrip(
        &mos_to_dng_with_options(&tiff, &DngWriteOptions::default(), &b).unwrap(),
        &[32768u16; 16],
        4,
        4,
    );

    // Out-of-bounds PKTS length fails closed.
    let mut bad_pkts = pkts.clone();
    bad_pkts[48..52].copy_from_slice(&0x00FF_FFFFu32.to_be_bytes());
    let mut tb = new_tiff(true, 42);
    let sob = append_blob(&mut tb, &ljpg);
    let mut tagsb = base_cfa_tags(4, 4, 16, 99, sob, ljpg.len() as u32, true);
    tagsb.push(Tag::undef(0x8606, &bad_pkts));
    let ib = append_ifd(&mut tb, true, 0, tagsb, 0);
    write_u32(&mut tb, 4, ib, true);
    assert!(decode_camera_raw(&tb, &b).is_err());

    // Multi-column tiled MOS fails closed with UnsupportedFeature.
    let mut tm = new_tiff(true, 42);
    let som = append_blob(&mut tm, &ljpg);
    let som2 = append_blob(&mut tm, &ljpg);
    let mut tagsm = base_cfa_tags(4, 4, 16, 99, som, ljpg.len() as u32, true);
    tagsm.retain(|t| !matches!(t.id, 273 | 278 | 279));
    tagsm.push(Tag::long(322, 2, true));
    tagsm.push(Tag::long(323, 4, true));
    tagsm.push(Tag::longs(324, &[som, som2], true));
    tagsm.push(Tag::longs(
        325,
        &[ljpg.len() as u32, ljpg.len() as u32],
        true,
    ));
    tagsm.push(Tag::undef(0x8606, &pkts));
    let im = append_ifd(&mut tm, true, 0, tagsm, 0);
    write_u32(&mut tm, 4, im, true);
    let tm_res = decode_camera_raw(&tm, &b);
    assert!(
        matches!(tm_res, Err(ImgError::UnsupportedFeature { .. })),
        "got {tm_res:?}"
    );
}

#[test]
fn erf_10_in_16_and_mrw_unpacked_packed_and_adversarial() {
    let b = ResourceBudget::default();
    // 1. Epson ERF 10-px-per-16-byte MSB-12 + EPSON\0\x01\0 MakerNote.
    let (w, h) = (20usize, 48usize);
    let px = sample_mosaic(w, h, 0x0FFF);
    let mut erf_raw = Vec::new();
    for chunk in px.as_chunks::<10>().0 {
        erf_raw.extend_from_slice(&pack_samples(chunk, RawPackFormat::Packed12Be));
        erf_raw.push(0xAA); // ignored pad byte
    }
    let mut info = vec![0u8; 64];
    info[48..50].copy_from_slice(&200u16.to_be_bytes());
    info[50..52].copy_from_slice(&250u16.to_be_bytes());
    let mut tiff = new_tiff(true, 42);
    let so = append_blob(&mut tiff, &erf_raw);
    let mn_start = tiff.len();
    tiff.extend_from_slice(b"EPSON\0\x01\0");
    append_ifd(
        &mut tiff,
        true,
        0,
        vec![
            Tag::longs(0x0401, &[12, 12, 12, 12], true),
            Tag::undef(0x0E80, &info),
        ],
        0,
    );
    let mn_len = (tiff.len() - mn_start) as u32;
    let exif_off = tiff.len() as u32;
    put_u16(&mut tiff, 1, true);
    put_u16(&mut tiff, 37500, true);
    put_u16(&mut tiff, T_UNDEF, true);
    put_u32(&mut tiff, mn_len, true);
    put_u32(&mut tiff, mn_start as u32, true);
    put_u32(&mut tiff, 0, true);

    let mut tags = base_cfa_tags(
        w as u32,
        h as u32,
        12,
        32769,
        so,
        erf_raw.len() as u32,
        true,
    );
    tags.push(Tag::ascii(271, "SEIKO EPSON CORP."));
    tags.push(Tag::ascii(272, "R-D1"));
    tags.push(Tag::long(34665, exif_off, true));
    let i0 = append_ifd(&mut tiff, true, 0, tags, 0);
    write_u32(&mut tiff, 4, i0, true);
    let dec = decode_camera_raw(&tiff, &b).unwrap();
    assert_eq!(dec.metadata.format, CameraRawFormat::Erf);
    assert_eq!(dec.mosaic.samples.as_slice(), px.as_slice());
    assert_eq!(dec.metadata.black_level, Some([12.0; 4]));
    assert!(dec.metadata.as_shot_neutral.is_some());
    assert_odd_roi(&tiff, &px, w, CfaPattern::Bggr, true);
    assert_dng_roundtrip(&erf_to_dng(&tiff, &b).unwrap(), &px, w as u32, h as u32);
    assert_dng_roundtrip(
        &erf_to_dng_with_options(&tiff, &DngWriteOptions::default(), &b).unwrap(),
        &px,
        w as u32,
        h as u32,
    );

    // 2. Minolta MRW 0x52 (Unpacked16Be) and 0x59 (Packed12Be) + WBG + TTW.
    let (mw, mh) = (16usize, 48usize);
    let mpx = sample_mosaic(mw, mh, 0x0FFF);
    let build_mrw =
        |storage: u8, dbits: u8, payload: &[u8], ttw_cycle: bool, dup_prd: bool| -> Vec<u8> {
            let mut prd = [0u8; 24];
            prd[0..8].copy_from_slice(b"21700001");
            prd[8..10].copy_from_slice(&(mh as u16).to_be_bytes());
            prd[10..12].copy_from_slice(&(mw as u16).to_be_bytes());
            prd[12..14].copy_from_slice(&(mh as u16).to_be_bytes());
            prd[14..16].copy_from_slice(&(mw as u16).to_be_bytes());
            prd[16] = dbits;
            prd[17] = 12;
            prd[18] = storage;
            prd[22..24].copy_from_slice(&1u16.to_be_bytes()); // RGGB
            let mut wbg = [0u8; 12];
            wbg[0..4].copy_from_slice(&[2, 2, 2, 2]); // denom 256
            wbg[4..6].copy_from_slice(&512u16.to_be_bytes());
            wbg[6..8].copy_from_slice(&256u16.to_be_bytes());
            wbg[8..10].copy_from_slice(&256u16.to_be_bytes());
            wbg[10..12].copy_from_slice(&384u16.to_be_bytes());
            let mut ttw = new_tiff(true, 42);
            let ti = append_ifd(
                &mut ttw,
                true,
                0,
                vec![
                    Tag::ascii(271, "KONICA MINOLTA"),
                    Tag::ascii(272, "DiMAGE A2"),
                ],
                if ttw_cycle { 8 } else { 0 },
            );
            write_u32(&mut ttw, 4, ti, true);

            let mut blocks = Vec::new();
            for _ in 0..(if dup_prd { 2 } else { 1 }) {
                blocks.extend_from_slice(b"\0PRD");
                put_u32(&mut blocks, 24, true);
                blocks.extend_from_slice(&prd);
            }
            blocks.extend_from_slice(b"\0WBG");
            put_u32(&mut blocks, 12, true);
            blocks.extend_from_slice(&wbg);
            blocks.extend_from_slice(b"\0TTW");
            put_u32(&mut blocks, ttw.len() as u32, true);
            blocks.extend_from_slice(&ttw);

            let mut out = b"\0MRM".to_vec();
            put_u32(&mut out, blocks.len() as u32, true);
            out.extend_from_slice(&blocks);
            out.extend_from_slice(payload);
            out
        };
    for (storage, dbits, fmt) in [
        (0x52u8, 16u8, RawPackFormat::Unpacked16Be { bit_depth: 12 }),
        (0x59u8, 12u8, RawPackFormat::Packed12Be),
    ] {
        let p = pack_samples(&mpx, fmt);
        let mrw = build_mrw(storage, dbits, &p, false, false);
        let d = decode_camera_raw(&mrw, &b).unwrap();
        assert_eq!(d.metadata.format, CameraRawFormat::Mrw);
        assert_eq!(d.mosaic.samples.as_slice(), mpx.as_slice());
        assert_eq!(d.metadata.make.as_deref(), Some("KONICA MINOLTA"));
        assert!(d.metadata.as_shot_neutral.is_some());
        assert_odd_roi(&mrw, &mpx, mw, CfaPattern::Bggr, true);
        assert_dng_roundtrip(&mrw_to_dng(&mrw, &b).unwrap(), &mpx, mw as u32, mh as u32);
        assert_dng_roundtrip(
            &mrw_to_dng_with_options(&mrw, &DngWriteOptions::default(), &b).unwrap(),
            &mpx,
            mw as u32,
            mh as u32,
        );
    }
    let p12 = pack_samples(&mpx, RawPackFormat::Packed12Be);
    assert!(decode_camera_raw(&build_mrw(0x59, 12, &p12, true, false), &b).is_err());
    assert!(decode_camera_raw(&build_mrw(0x59, 12, &p12, false, true), &b).is_err());
    assert!(matches!(
        decode_camera_raw(&build_mrw(0x99, 12, &p12, false, false), &b),
        Err(ImgError::UnsupportedFeature { .. })
    ));
    assert!(decode_camera_raw(b"\0MRM\xFF\xFF\xFF\xFF", &b).is_err());
    // >64 blocks rejected.
    let mut many = b"\0MRM".to_vec();
    put_u32(&mut many, 65 * 8, true);
    for _ in 0..65 {
        many.extend_from_slice(b"\0PAD\0\0\0\0");
    }
    assert!(decode_camera_raw(&many, &b).is_err());
}

#[test]
fn nef_12_lossless_and_lossy_12_14_and_cr2_to_dng() {
    let b = ResourceBudget::default();
    let build_nef = |bps: u16, lin: &[u8], stream: &[u8]| -> Vec<u8> {
        let mut mn = b"Nikon\0\x02\x10\0\0".to_vec();
        let mut sub = new_tiff(true, 42);
        let si = append_ifd(&mut sub, true, 0, vec![Tag::undef(0x0096, lin)], 0);
        write_u32(&mut sub, 4, si, true);
        mn.extend_from_slice(&sub);
        let mut buf = new_tiff(true, 42);
        let so = append_blob(&mut buf, stream);
        let exif = append_ifd(&mut buf, true, 0, vec![Tag::undef(37500, &mn)], 0);
        let mut t = base_cfa_tags(4, 2, bps, 34713, so, stream.len() as u32, true);
        t.push(Tag::ascii(271, "NIKON CORPORATION"));
        t.push(Tag::ascii(272, "NIKON D300"));
        t.push(Tag::long(34665, exif, true));
        let i0 = append_ifd(&mut buf, true, 0, t, 0);
        write_u32(&mut buf, 4, i0, true);
        buf
    };

    // 1. 12-bit lossless (0x46, 0x30) with trailing 32-byte metadata + 2-byte zero pad.
    let ll12_bits = [0, 1, 4, 2, 3, 1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    let ll12_vals = [5, 4, 6, 3, 7, 2, 8, 1, 9, 0, 10, 11, 12];
    let ll12_codes = canonical_codes(&ll12_bits, &ll12_vals);
    let px12: [u16; 8] = [100, 200, 150, 250, 300, 400, 350, 450];
    let mut lin_ll = vec![0x46, 0x30];
    for v in [100u16, 200, 300, 400] {
        put_u16(&mut lin_ll, v, true);
    }
    put_u16(&mut lin_ll, 0x0020, true);
    lin_ll.extend_from_slice(&[0u8; 34]);
    let s_ll = encode_vpred_dpcm(&px12, 4, 2, [[100, 200], [300, 400]], &ll12_codes);
    assert_eq!(
        decode_camera_raw(&build_nef(12, &lin_ll, &s_ll), &b)
            .unwrap()
            .mosaic
            .samples
            .as_slice(),
        &px12
    );

    // 2. 12-bit lossy (0x44, 0x10) with curve + unobserved 1111111 fails closed.
    let l12_bits = [0, 1, 5, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    let l12_vals = [5, 4, 3, 6, 2, 7, 1, 0, 8, 9];
    let l12_codes = canonical_codes(&l12_bits, &l12_vals);
    let mut lin_l12 = vec![0x44, 0x10];
    for v in [10u16, 10, 10, 10] {
        put_u16(&mut lin_l12, v, true);
    }
    put_u16(&mut lin_l12, 32, true);
    for k in 0..32u16 {
        put_u16(&mut lin_l12, k * 3, true);
    }
    let idx12: [u16; 8] = [10, 12, 11, 15, 10, 9, 13, 14];
    let s_l12 = encode_vpred_dpcm(&idx12, 4, 2, [[10, 10], [10, 10]], &l12_codes);
    let want12: Vec<u16> = idx12.iter().map(|&v| v * 3).collect();
    assert_eq!(
        decode_camera_raw(&build_nef(12, &lin_l12, &s_l12), &b)
            .unwrap()
            .mosaic
            .samples
            .as_slice(),
        want12.as_slice()
    );
    assert!(decode_camera_raw(&build_nef(12, &lin_l12, &[0xFF, 0xFF, 0xFF, 0xFF]), &b).is_err());

    // 3. 14-bit lossy type 2 (0x44, 0x20) 257-knot step=64 curve + unobserved 111111111 fails closed.
    let l14_bits = [0, 1, 4, 3, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0];
    let l14_vals = [5, 6, 4, 7, 8, 3, 9, 2, 1, 0, 10, 11, 12];
    let l14_codes = canonical_codes(&l14_bits, &l14_vals);
    let mut lin_l14 = vec![0x44, 0x20];
    for v in [0u16; 4] {
        put_u16(&mut lin_l14, v, true);
    }
    put_u16(&mut lin_l14, 257, true); // csize
    for k in 0..257u32 {
        put_u16(&mut lin_l14, (k * 128).min(16383) as u16, true); // slope 2 per index
    }
    let idx14: [u16; 8] = [0, 32, 64, 96, 16, 48, 80, 128];
    let s_l14 = encode_vpred_dpcm(&idx14, 4, 2, [[0; 2]; 2], &l14_codes);
    let dec14 = decode_camera_raw(&build_nef(14, &lin_l14, &s_l14), &b).unwrap();
    let want14: Vec<u16> = idx14.iter().map(|&v| v * 2).collect();
    assert_eq!(dec14.mosaic.samples.as_slice(), want14.as_slice());
    assert!(decode_camera_raw(&build_nef(14, &lin_l14, &[0xFF, 0xFF, 0xFF, 0xFF]), &b).is_err());

    // 4. Canon CR2 cr2_to_dng + MakerNote 0x4001 (692-word EOS 40D layout) + 0x000C + 0x00B4.
    let cpx = sample_mosaic(8, 4, 0x3FFF);
    let craw = pack_samples(&cpx, RawPackFormat::Unpacked16Le { bit_depth: 14 });
    let mut cr2 = new_tiff(false, 42);
    cr2.extend_from_slice(&[b'C', b'R', 2, 0, 0, 0, 0, 0]);
    let so = append_blob(&mut cr2, &craw);
    let mut cd = vec![0u16; 692];
    cd[63..67].copy_from_slice(&[2048, 1024, 1024, 1536]);
    cd[163..167].copy_from_slice(&[1024, 1024, 1024, 1024]);
    let mn_start = cr2.len();
    append_ifd(
        &mut cr2,
        false,
        0,
        vec![
            Tag::long(0x000C, 987654, false),
            Tag::short(0x00B4, 1, false),
            Tag::shorts(0x4001, &cd, false),
        ],
        0,
    );
    let mn_len = (cr2.len() - mn_start) as u32;
    let exif_off = cr2.len() as u32;
    put_u16(&mut cr2, 1, false);
    put_u16(&mut cr2, 37500, false);
    put_u16(&mut cr2, T_UNDEF, false);
    put_u32(&mut cr2, mn_len, false);
    put_u32(&mut cr2, mn_start as u32, false);
    put_u32(&mut cr2, 0, false);
    let mut ctags = base_cfa_tags(8, 4, 14, 1, so, craw.len() as u32, false);
    ctags.push(Tag::ascii(271, "Canon"));
    ctags.push(Tag::ascii(272, "Canon EOS 40D"));
    ctags.push(Tag::long(34665, exif_off, false));
    let ci0 = append_ifd(&mut cr2, false, 0, ctags, 0);
    write_u32(&mut cr2, 4, ci0, false);
    write_u32(&mut cr2, 12, ci0, false);
    let cdec = decode_camera_raw(&cr2, &b).unwrap();
    assert_eq!(cdec.metadata.format, CameraRawFormat::Cr2);
    assert_eq!(cdec.metadata.black_level, Some([1024.0; 4]));
    assert!(cdec.metadata.as_shot_neutral.is_some());
    assert_dng_roundtrip(&cr2_to_dng(&cr2, &b).unwrap(), &cpx, 8, 4);
    assert_dng_roundtrip(
        &cr2_to_dng_with_options(&cr2, &DngWriteOptions::default(), &b).unwrap(),
        &cpx,
        8,
        4,
    );
}

#[test]
fn plain_tiff_and_dng_are_not_missniffed_as_vendor_raw() {
    let b = ResourceBudget::default();
    for make in [
        "PENTAX",
        "RICOH IMAGING",
        "SAMSUNG",
        "SEIKO EPSON CORP.",
        "Hasselblad",
    ] {
        // Plain RGB PackBits TIFF (Photometric = 2, Compression = 32773, no CFA).
        let mut buf = new_tiff(false, 42);
        let so = append_blob(&mut buf, &[0u8; 48]);
        let tags = vec![
            Tag::long(256, 4, false),
            Tag::long(257, 4, false),
            Tag::shorts(258, &[8, 8, 8], false),
            Tag::short(259, 32773, false),
            Tag::short(262, 2, false),
            Tag::ascii(271, make),
            Tag::long(273, so, false),
            Tag::short(277, 3, false),
            Tag::long(278, 4, false),
            Tag::long(279, 48, false),
        ];
        let i0 = append_ifd(&mut buf, false, 0, tags, 0);
        write_u32(&mut buf, 4, i0, false);
        assert!(
            preflight_camera_raw_source(&SliceSource::new(&buf), &b).is_err(),
            "plain RGB TIFF from {make} must not sniff as vendor RAW"
        );

        // CFA TIFF carrying DNGVersion (50706) must be excluded from vendor RAW sniffing.
        let mut dng = new_tiff(false, 42);
        let sod = append_blob(&mut dng, &[0u8; 32]);
        let mut dt = base_cfa_tags(4, 4, 16, 1, sod, 32, false);
        dt.push(Tag::ascii(271, make));
        dt.push(Tag::bytes(50706, &[1, 4, 0, 0]));
        let id = append_ifd(&mut dng, false, 0, dt, 0);
        write_u32(&mut dng, 4, id, false);
        assert!(
            preflight_camera_raw_source(&SliceSource::new(&dng), &b).is_err(),
            "DNG from {make} must not sniff as vendor RAW"
        );
    }
}

#[test]
fn nikon_makernote_preview_ifd_jpeg_is_discovered_and_extracted() {
    use libimg::codec::{DecodedImage, encode_format};
    use libimg::core::{DecodeCapabilities, ImageSpec, PixelFormat};
    use libimg::raw::{extract_raw_preview_entry, list_raw_previews};

    let b = ResourceBudget::default();
    let jspec = ImageSpec::new(8, 8, PixelFormat::RGB8).unwrap();
    let jimg = DecodedImage {
        spec: jspec,
        data: vec![128u8; 8 * 8 * 3],
        capabilities: DecodeCapabilities::default(),
        gain_map: None,
    };
    let jpeg = encode_format(&jimg, CodecFormat::Jpeg).unwrap();

    for be in [false, true] {
        // Build embedded Nikon type-3 MakerNote: "Nikon\0\x02\x10\0\0" + mini-TIFF with tag 0x0011 -> PreviewIFD.
        let mut mini = new_tiff(be, 42);
        let joff = append_blob(&mut mini, &jpeg);
        let prev_ifd = append_ifd(
            &mut mini,
            be,
            0,
            vec![
                Tag::long(0x0201, joff, be),
                Tag::long(0x0202, jpeg.len() as u32, be),
            ],
            0,
        );
        let mn_ifd0 = append_ifd(&mut mini, be, 0, vec![Tag::long(0x0011, prev_ifd, be)], 0);
        write_u32(&mut mini, 4, mn_ifd0, be);
        let mut mn = b"Nikon\0\x02\x10\0\0".to_vec();
        mn.extend_from_slice(&mini);

        // Wrap in a synthetic Nikon NEF TIFF with EXIF IFD (0x8769) carrying MakerNote (0x927C).
        let mut nef = new_tiff(be, 42);
        let so = append_blob(&mut nef, &[0u8; 32]);
        let exif_ifd = append_ifd(&mut nef, be, 0, vec![Tag::undef(0x927C, &mn)], 0);
        let mut tags = base_cfa_tags(4, 4, 16, 1, so, 32, be);
        tags.push(Tag::ascii(271, "NIKON CORPORATION"));
        tags.push(Tag::ascii(272, "NIKON Z 8"));
        tags.push(Tag::long(0x8769, exif_ifd, be));
        let i0 = append_ifd(&mut nef, be, 0, tags, 0);
        write_u32(&mut nef, 4, i0, be);

        let src = SliceSource::new(&nef);
        let entries = list_raw_previews(&src, &b).unwrap();
        assert!(
            !entries.is_empty(),
            "be={be}: expected Nikon PreviewIFD JPEG"
        );
        let extracted = extract_raw_preview_entry(&src, &entries[0], &b).unwrap();
        assert_eq!(extracted.bytes.as_slice(), jpeg.as_slice());
    }
}
