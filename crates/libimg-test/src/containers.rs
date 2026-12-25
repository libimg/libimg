use std::io::{Cursor, Write};

use flate2::Compression;
use flate2::write::ZlibEncoder;

/// Build a valid PNG chunk (`len | type | payload | IEEE CRC32`).
pub fn png_chunk_crc(chunk_type: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let mut hasher = crc32fast::Hasher::new();
    hasher.update(chunk_type);
    hasher.update(payload);
    let crc = hasher.finalize();

    let mut out = Vec::with_capacity(12 + payload.len());
    out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    out.extend_from_slice(chunk_type);
    out.extend_from_slice(payload);
    out.extend_from_slice(&crc.to_be_bytes());
    out
}

/// Compress `raw` bytes into a standard zlib stream.
pub fn zlib_compress(raw: &[u8]) -> Vec<u8> {
    let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
    enc.write_all(raw).expect("zlib write to Vec cannot fail");
    enc.finish().expect("zlib finish cannot fail")
}

/// Configuration for encoding custom PngSuite-style PNG test vectors.
pub struct PngEncodeOptions<'a> {
    pub width: u32,
    pub height: u32,
    pub color_type: png::ColorType,
    pub bit_depth: png::BitDepth,
    pub filter: png::Filter,
    pub palette: Option<&'a [u8]>,
    pub trns: Option<&'a [u8]>,
}

/// Encode a non-interlaced PNG with explicit color type, bit depth, filter, PLTE, and tRNS.
pub fn encode_png_custom(opts: &PngEncodeOptions<'_>, raw_data: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    {
        let mut enc = png::Encoder::new(Cursor::new(&mut out), opts.width, opts.height);
        enc.set_color(opts.color_type);
        enc.set_depth(opts.bit_depth);
        enc.set_filter(opts.filter);
        if let Some(pal) = opts.palette {
            enc.set_palette(pal);
        }
        if let Some(trns) = opts.trns {
            enc.set_trns(trns);
        }
        let mut writer = enc.write_header().expect("valid PNG header");
        writer
            .write_image_data(raw_data)
            .expect("valid PNG image data");
    }
    out
}

/// Encode a true Adam7 interlaced PNG across all 7 passes (including empty passes on `1x1..7x7`),
/// supporting `1/2/4/8/16`-bit depths, `PLTE`/`tRNS`, and explicit PNG filter predictor (`Filter::*`).
pub fn encode_png_adam7(opts: &PngEncodeOptions<'_>, raw_image_bytes: &[u8]) -> Vec<u8> {
    const ADAM7: [(u32, u32, u32, u32); 7] = [
        (0, 0, 8, 8),
        (4, 0, 8, 8),
        (0, 4, 4, 8),
        (2, 0, 4, 4),
        (0, 2, 2, 4),
        (1, 0, 2, 2),
        (0, 1, 1, 2),
    ];

    let width = opts.width;
    let height = opts.height;
    let color_type = opts.color_type;
    let bit_depth = opts.bit_depth;
    let filter_type: u8 = match opts.filter {
        png::Filter::NoFilter => 0,
        png::Filter::Sub => 1,
        png::Filter::Up => 2,
        png::Filter::Avg => 3,
        png::Filter::Paeth => 4,
        other => panic!("unsupported PNG filter for Adam7 helper: {other:?}"),
    };
    let palette = opts.palette;
    let trns = opts.trns;

    let depth_bits = bit_depth as u32;
    let channels: u32 = match color_type {
        png::ColorType::Grayscale | png::ColorType::Indexed => 1,
        png::ColorType::GrayscaleAlpha => 2,
        png::ColorType::Rgb => 3,
        png::ColorType::Rgba => 4,
    };
    let bpp_bits = channels * depth_bits;
    let full_stride = (width as usize * bpp_bits as usize).div_ceil(8);
    assert_eq!(
        raw_image_bytes.len(),
        full_stride * height as usize,
        "raw_image_bytes length mismatch for {width}x{height} {color_type:?} {bit_depth:?}"
    );
    let filter_bpp = bpp_bits.div_ceil(8) as usize;
    let mut filtered_stream = Vec::new();

    for &(x0, y0, dx, dy) in &ADAM7 {
        if width <= x0 || height <= y0 {
            continue;
        }
        let pass_w = (width - x0).div_ceil(dx);
        let pass_h = (height - y0).div_ceil(dy);
        let pass_stride = (pass_w as usize * bpp_bits as usize).div_ceil(8);
        let mut prev_row = vec![0u8; pass_stride];

        for py in 0..pass_h {
            let sy = (y0 + py * dy) as usize;
            let mut cur_row = vec![0u8; pass_stride];

            if depth_bits < 8 {
                let spb = 8 / depth_bits as usize; // samples per byte
                let mask = (1u8 << depth_bits) - 1;
                for px in 0..pass_w {
                    let sx = (x0 + px * dx) as usize;
                    let src_byte = raw_image_bytes[sy * full_stride + sx / spb];
                    let src_shift = 8 - (depth_bits as usize) * (1 + (sx % spb));
                    let val = (src_byte >> src_shift) & mask;

                    let dst_idx = (px as usize) / spb;
                    let dst_shift = 8 - (depth_bits as usize) * (1 + ((px as usize) % spb));
                    cur_row[dst_idx] |= val << dst_shift;
                }
            } else {
                let px_bytes = (bpp_bits / 8) as usize;
                for px in 0..pass_w {
                    let sx = (x0 + px * dx) as usize;
                    let s_off = sy * full_stride + sx * px_bytes;
                    let d_off = (px as usize) * px_bytes;
                    cur_row[d_off..d_off + px_bytes]
                        .copy_from_slice(&raw_image_bytes[s_off..s_off + px_bytes]);
                }
            }

            filtered_stream.push(filter_type);
            for i in 0..pass_stride {
                let x = cur_row[i];
                let a = if i >= filter_bpp {
                    cur_row[i - filter_bpp]
                } else {
                    0
                };
                let b = prev_row[i];
                let c = if i >= filter_bpp {
                    prev_row[i - filter_bpp]
                } else {
                    0
                };
                let pred = match filter_type {
                    0 => 0,
                    1 => a,
                    2 => b,
                    3 => ((u16::from(a) + u16::from(b)) >> 1) as u8,
                    4 => paeth_predictor(a, b, c),
                    other => panic!("unsupported PNG filter {other}"),
                };
                filtered_stream.push(x.wrapping_sub(pred));
            }
            prev_row = cur_row;
        }
    }

    let mut out = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.push(bit_depth as u8);
    ihdr.push(color_type as u8);
    ihdr.push(0); // deflate
    ihdr.push(0); // adaptive filter method 0
    ihdr.push(1); // Adam7 interlace
    out.extend_from_slice(&png_chunk_crc(b"IHDR", &ihdr));
    if let Some(pal) = palette {
        out.extend_from_slice(&png_chunk_crc(b"PLTE", pal));
    }
    if let Some(t) = trns {
        out.extend_from_slice(&png_chunk_crc(b"tRNS", t));
    }
    let z = zlib_compress(&filtered_stream);
    out.extend_from_slice(&png_chunk_crc(b"IDAT", &z));
    out.extend_from_slice(&png_chunk_crc(b"IEND", &[]));
    out
}

#[inline]
fn paeth_predictor(a: u8, b: u8, c: u8) -> u8 {
    let a = i32::from(a);
    let b = i32::from(b);
    let c = i32::from(c);
    let p = a + b - c;
    let pa = (p - a).abs();
    let pb = (p - b).abs();
    let pc = (p - c).abs();
    if pa <= pb && pa <= pc {
        a as u8
    } else if pb <= pc {
        b as u8
    } else {
        c as u8
    }
}

/// Flip one bit in the CRC trailer of the first PNG chunk matching `target_type`.
pub fn corrupt_png_chunk_crc(png: &[u8], target_type: &[u8; 4]) -> Vec<u8> {
    let mut out = png.to_vec();
    let mut pos = 8usize;
    while pos + 12 <= out.len() {
        let len = u32::from_be_bytes([out[pos], out[pos + 1], out[pos + 2], out[pos + 3]]) as usize;
        let end = pos + 12 + len;
        if end > out.len() {
            break;
        }
        if &out[pos + 4..pos + 8] == target_type {
            out[end - 1] ^= 0x01;
            return out;
        }
        pos = end;
    }
    panic!("chunk {target_type:?} not found in PNG");
}

/// Corrupt the zlib payload inside the first `IDAT` chunk while recomputing valid chunk CRC32.
pub fn corrupt_png_idat_zlib(png: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(png.len());
    out.extend_from_slice(&png[..8]);
    let mut pos = 8usize;
    let mut corrupted = false;
    while pos + 12 <= png.len() {
        let len = u32::from_be_bytes([png[pos], png[pos + 1], png[pos + 2], png[pos + 3]]) as usize;
        let ctype: [u8; 4] = png[pos + 4..pos + 8].try_into().unwrap();
        let payload = &png[pos + 8..pos + 8 + len];
        if !corrupted && &ctype == b"IDAT" && !payload.is_empty() {
            let mut bad = payload.to_vec();
            let mid = bad.len() / 2;
            bad[mid] ^= 0xFF;
            out.extend_from_slice(&png_chunk_crc(&ctype, &bad));
            corrupted = true;
        } else {
            out.extend_from_slice(&png[pos..pos + 12 + len]);
        }
        pos += 12 + len;
    }
    assert!(corrupted, "IDAT chunk not found");
    out
}

/// Strip the trailing `IEND` chunk from a valid PNG.
pub fn strip_png_iend(png: &[u8]) -> Vec<u8> {
    assert!(png.len() >= 20);
    png[..png.len() - 12].to_vec()
}

/// Insert a valid-CRC PNG chunk immediately before `IEND`.
pub fn inject_png_chunk_before_iend(png: &[u8], chunk_type: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    assert!(png.len() >= 20);
    let split = png.len() - 12;
    let mut out = Vec::with_capacity(png.len() + 12 + payload.len());
    out.extend_from_slice(&png[..split]);
    out.extend_from_slice(&png_chunk_crc(chunk_type, payload));
    out.extend_from_slice(&png[split..]);
    out
}

/// Encode ASCII PBM (`P1`). When `compact == true`, omits whitespace between `'0'`/`'1'` bits.
pub fn encode_pbm_p1(
    width: u32,
    height: u32,
    bits: &[u8],
    header_comment: Option<&str>,
    compact: bool,
) -> Vec<u8> {
    assert_eq!(bits.len(), (width as usize) * (height as usize));
    let mut out = String::from("P1\n");
    if let Some(c) = header_comment {
        out.push_str(&format!("# {c}\n"));
    }
    out.push_str(&format!("{width}\n"));
    if let Some(c) = header_comment {
        out.push_str(&format!("# mid {c}\n"));
    }
    out.push_str(&format!("{height}\n"));
    for y in 0..height as usize {
        for x in 0..width as usize {
            let b = if bits[y * width as usize + x] != 0 {
                '1'
            } else {
                '0'
            };
            out.push(b);
            if !compact && x + 1 < width as usize {
                out.push(' ');
            }
        }
        out.push('\n');
    }
    out.into_bytes()
}

/// Encode binary PBM (`P4`) with MSB-first bit packing and per-row byte padding.
pub fn encode_pbm_p4(
    width: u32,
    height: u32,
    bits: &[u8],
    header_comment: Option<&str>,
) -> Vec<u8> {
    assert_eq!(bits.len(), (width as usize) * (height as usize));
    let mut header = String::from("P4\n");
    if let Some(c) = header_comment {
        header.push_str(&format!("# {c}\n"));
    }
    header.push_str(&format!("{width} "));
    if let Some(c) = header_comment {
        header.push_str(&format!("\n# {c}\n"));
    }
    header.push_str(&format!("{height}\n"));

    let row_bytes = (width as usize).div_ceil(8);
    let mut out = Vec::with_capacity(header.len() + row_bytes * height as usize);
    out.extend_from_slice(header.as_bytes());
    for y in 0..height as usize {
        let mut row = vec![0u8; row_bytes];
        for x in 0..width as usize {
            if bits[y * width as usize + x] != 0 {
                row[x >> 3] |= 1u8 << (7 - (x & 7));
            }
        }
        out.extend_from_slice(&row);
    }
    out
}

/// Encode ASCII PGM (`P2`) or ASCII PPM (`P3`) with optional header comments between tokens.
pub fn encode_ascii_pnm(
    magic: &str,
    width: u32,
    height: u32,
    maxval: u32,
    samples: &[u32],
    header_comment: Option<&str>,
) -> Vec<u8> {
    let channels = match magic {
        "P2" => 1usize,
        "P3" => 3usize,
        _ => panic!("expected P2 or P3, got {magic}"),
    };
    assert_eq!(
        samples.len(),
        (width as usize) * (height as usize) * channels
    );
    let mut out = format!("{magic}\n");
    if let Some(c) = header_comment {
        out.push_str(&format!("# {c}\n"));
    }
    out.push_str(&format!("{width} "));
    if let Some(c) = header_comment {
        out.push_str(&format!("\n# h {c}\n"));
    }
    out.push_str(&format!("{height}\n"));
    if let Some(c) = header_comment {
        out.push_str(&format!("# mv {c}\n"));
    }
    out.push_str(&format!("{maxval}\n"));
    for (idx, &s) in samples.iter().enumerate() {
        if idx > 0 {
            out.push(if idx % 12 == 0 { '\n' } else { ' ' });
        }
        out.push_str(&s.to_string());
    }
    out.push('\n');
    out.into_bytes()
}

/// JPEG chroma subsampling variants for test-vector synthesis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JpegSubsampling {
    Y8,
    S444,
    S422,
    S420,
}

/// JPEG frame coding mode for test-vector synthesis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JpegMode {
    BaselineSof0,
    ProgressiveSof2,
}

/// Encode a spec-compliant JPEG test vector supporting `Y8`/`4:4:4`/`4:2:2`/`4:2:0`,
/// baseline `SOF0` or progressive `SOF2`, and optional `DRI`/`RST` restart markers.
pub fn encode_jpeg_synthetic(
    width: u16,
    height: u16,
    subsampling: JpegSubsampling,
    mode: JpegMode,
    restart_interval: u16,
    pixels: &[u8],
) -> Vec<u8> {
    assert!(width > 0 && height > 0);
    let w = usize::from(width);
    let h = usize::from(height);

    // Prepare component planes in float `[0, 255]` with edge-replicated MCU padding.
    let (comps, planes, max_h, max_v) = match subsampling {
        JpegSubsampling::Y8 => {
            assert_eq!(pixels.len(), w * h);
            let comps = vec![JpegComp {
                id: 1,
                h: 1,
                v: 1,
                tq: 0,
                dc_tbl: 0,
                ac_tbl: 0,
            }];
            let p0 = pixels.iter().map(|&v| f64::from(v)).collect::<Vec<_>>();
            (comps, vec![p0], 1usize, 1usize)
        }
        _ => {
            assert_eq!(pixels.len(), w * h * 3);
            let (yh, yv) = match subsampling {
                JpegSubsampling::S444 => (1usize, 1usize),
                JpegSubsampling::S422 => (2usize, 1usize),
                JpegSubsampling::S420 => (2usize, 2usize),
                JpegSubsampling::Y8 => unreachable!(),
            };
            let mut y_plane = Vec::with_capacity(w * h);
            let mut cb_full = Vec::with_capacity(w * h);
            let mut cr_full = Vec::with_capacity(w * h);
            for rgb in pixels.as_chunks::<3>().0 {
                let r = f64::from(rgb[0]);
                let g = f64::from(rgb[1]);
                let b = f64::from(rgb[2]);
                y_plane.push(0.299 * r + 0.587 * g + 0.114 * b);
                cb_full.push(-0.168_736 * r - 0.331_264 * g + 0.5 * b + 128.0);
                cr_full.push(0.5 * r - 0.418_688 * g - 0.081_312 * b + 128.0);
            }
            let cw = w.div_ceil(yh);
            let ch = h.div_ceil(yv);
            let mut cb_sub = Vec::with_capacity(cw * ch);
            let mut cr_sub = Vec::with_capacity(cw * ch);
            for cy in 0..ch {
                for cx in 0..cw {
                    let mut sum_cb = 0.0;
                    let mut sum_cr = 0.0;
                    let mut cnt = 0.0;
                    for dy in 0..yv {
                        let sy = (cy * yv + dy).min(h - 1);
                        for dx in 0..yh {
                            let sx = (cx * yh + dx).min(w - 1);
                            sum_cb += cb_full[sy * w + sx];
                            sum_cr += cr_full[sy * w + sx];
                            cnt += 1.0;
                        }
                    }
                    cb_sub.push(sum_cb / cnt);
                    cr_sub.push(sum_cr / cnt);
                }
            }
            let comps = vec![
                JpegComp {
                    id: 1,
                    h: yh as u8,
                    v: yv as u8,
                    tq: 0,
                    dc_tbl: 0,
                    ac_tbl: 0,
                },
                JpegComp {
                    id: 2,
                    h: 1,
                    v: 1,
                    tq: 1,
                    dc_tbl: 1,
                    ac_tbl: 1,
                },
                JpegComp {
                    id: 3,
                    h: 1,
                    v: 1,
                    tq: 1,
                    dc_tbl: 1,
                    ac_tbl: 1,
                },
            ];
            (comps, vec![y_plane, cb_sub, cr_sub], yh, yv)
        }
    };

    let mcu_cols = w.div_ceil(8 * max_h);
    let mcu_rows = h.div_ceil(8 * max_v);

    // Precompute quantized zigzag 8x8 blocks for each component.
    let qtables = [STD_LUMA_QTABLE_Q92, STD_CHROMA_QTABLE_Q92];
    let mut comp_blocks: Vec<Vec<[i32; 64]>> = Vec::with_capacity(comps.len());
    let mut comp_grid_dims: Vec<(usize, usize)> = Vec::with_capacity(comps.len());

    for (ci, comp) in comps.iter().enumerate() {
        let cw = if ci == 0 { w } else { w.div_ceil(max_h) };
        let ch = if ci == 0 { h } else { h.div_ceil(max_v) };
        let bx_count = mcu_cols * usize::from(comp.h);
        let by_count = mcu_rows * usize::from(comp.v);
        comp_grid_dims.push((bx_count, by_count));

        let qt = &qtables[usize::from(comp.tq)];
        let plane = &planes[ci];
        let mut blocks = Vec::with_capacity(bx_count * by_count);
        for by in 0..by_count {
            for bx in 0..bx_count {
                let mut block = [0.0f64; 64];
                for py in 0..8 {
                    let sy = (by * 8 + py).min(ch - 1);
                    for px in 0..8 {
                        let sx = (bx * 8 + px).min(cw - 1);
                        block[py * 8 + px] = plane[sy * cw + sx] - 128.0;
                    }
                }
                blocks.push(fdct_and_quantize(&block, qt));
            }
        }
        comp_blocks.push(blocks);
    }

    let dc_luts = [
        build_huff_lut(&STD_LUMA_DC_BITS, &STD_LUMA_DC_VALS),
        build_huff_lut(&STD_CHROMA_DC_BITS, &STD_CHROMA_DC_VALS),
    ];
    let ac_luts = [
        build_huff_lut(&STD_LUMA_AC_BITS, &STD_LUMA_AC_VALS),
        build_huff_lut(&STD_CHROMA_AC_BITS, &STD_CHROMA_AC_VALS),
    ];

    let mut out = Vec::new();
    // SOI + APP0 JFIF
    out.extend_from_slice(&[0xFF, 0xD8]);
    write_jpeg_seg(
        &mut out,
        0xE0,
        b"JFIF\0\x01\x01\x00\x00\x01\x00\x01\x00\x00",
    );

    // DQT
    let num_qt = if comps.len() == 1 { 1 } else { 2 };
    for (qi, qt) in qtables[..num_qt].iter().enumerate() {
        let mut seg = Vec::with_capacity(65);
        seg.push(qi as u8);
        for &zz in &ZIGZAG {
            seg.push(qt[zz]);
        }
        write_jpeg_seg(&mut out, 0xDB, &seg);
    }

    // SOF0 or SOF2
    let sof_marker = match mode {
        JpegMode::BaselineSof0 => 0xC0,
        JpegMode::ProgressiveSof2 => 0xC2,
    };
    let mut sof = Vec::with_capacity(6 + 3 * comps.len());
    sof.push(8);
    sof.extend_from_slice(&height.to_be_bytes());
    sof.extend_from_slice(&width.to_be_bytes());
    sof.push(comps.len() as u8);
    for c in &comps {
        sof.push(c.id);
        sof.push((c.h << 4) | c.v);
        sof.push(c.tq);
    }
    write_jpeg_seg(&mut out, sof_marker, &sof);

    // DHT
    write_dht(&mut out, 0, 0, &STD_LUMA_DC_BITS, &STD_LUMA_DC_VALS);
    write_dht(&mut out, 1, 0, &STD_LUMA_AC_BITS, &STD_LUMA_AC_VALS);
    if comps.len() > 1 {
        write_dht(&mut out, 0, 1, &STD_CHROMA_DC_BITS, &STD_CHROMA_DC_VALS);
        write_dht(&mut out, 1, 1, &STD_CHROMA_AC_BITS, &STD_CHROMA_AC_VALS);
    }

    // Optional DRI
    if restart_interval > 0 {
        write_jpeg_seg(&mut out, 0xDD, &restart_interval.to_be_bytes());
    }

    match mode {
        JpegMode::BaselineSof0 => {
            let mut sos = Vec::new();
            sos.push(comps.len() as u8);
            for c in &comps {
                sos.push(c.id);
                sos.push((c.dc_tbl << 4) | c.ac_tbl);
            }
            sos.extend_from_slice(&[0, 63, 0]);
            write_jpeg_seg(&mut out, 0xDA, &sos);

            let mut bw = JpegBitWriter::new(&mut out);
            let mut dc_pred = [0i32; 3];
            let total_mcus = mcu_cols * mcu_rows;
            let mut rst_idx = 0u8;

            for mcu_y in 0..mcu_rows {
                for mcu_x in 0..mcu_cols {
                    let mcu_idx = mcu_y * mcu_cols + mcu_x;
                    for (ci, comp) in comps.iter().enumerate() {
                        let (bx_count, _) = comp_grid_dims[ci];
                        let dc_lut = &dc_luts[usize::from(comp.dc_tbl)];
                        let ac_lut = &ac_luts[usize::from(comp.ac_tbl)];
                        for vy in 0..usize::from(comp.v) {
                            let by = mcu_y * usize::from(comp.v) + vy;
                            for hx in 0..usize::from(comp.h) {
                                let bx = mcu_x * usize::from(comp.h) + hx;
                                let blk = &comp_blocks[ci][by * bx_count + bx];
                                encode_block_baseline(
                                    &mut bw,
                                    blk,
                                    &mut dc_pred[ci],
                                    dc_lut,
                                    ac_lut,
                                );
                            }
                        }
                    }
                    if restart_interval > 0
                        && (mcu_idx + 1) % usize::from(restart_interval) == 0
                        && mcu_idx + 1 < total_mcus
                    {
                        bw.flush_with_rst(rst_idx);
                        rst_idx = (rst_idx + 1) & 7;
                        dc_pred = [0i32; 3];
                    }
                }
            }
            bw.flush_to_byte();
        }
        JpegMode::ProgressiveSof2 => {
            // Scan 1: Interleaved DC-only scan (Ss=0, Se=0, Ah=0, Al=0).
            let mut sos_dc = Vec::new();
            sos_dc.push(comps.len() as u8);
            for c in &comps {
                sos_dc.push(c.id);
                sos_dc.push(c.dc_tbl << 4);
            }
            sos_dc.extend_from_slice(&[0, 0, 0]);
            write_jpeg_seg(&mut out, 0xDA, &sos_dc);

            {
                let mut bw = JpegBitWriter::new(&mut out);
                let mut dc_pred = [0i32; 3];
                let total_mcus = mcu_cols * mcu_rows;
                let mut rst_idx = 0u8;
                for mcu_y in 0..mcu_rows {
                    for mcu_x in 0..mcu_cols {
                        let mcu_idx = mcu_y * mcu_cols + mcu_x;
                        for (ci, comp) in comps.iter().enumerate() {
                            let (bx_count, _) = comp_grid_dims[ci];
                            let dc_lut = &dc_luts[usize::from(comp.dc_tbl)];
                            for vy in 0..usize::from(comp.v) {
                                let by = mcu_y * usize::from(comp.v) + vy;
                                for hx in 0..usize::from(comp.h) {
                                    let bx = mcu_x * usize::from(comp.h) + hx;
                                    let dc = comp_blocks[ci][by * bx_count + bx][0];
                                    encode_dc(&mut bw, dc, &mut dc_pred[ci], dc_lut);
                                }
                            }
                        }
                        if restart_interval > 0
                            && (mcu_idx + 1) % usize::from(restart_interval) == 0
                            && mcu_idx + 1 < total_mcus
                        {
                            bw.flush_with_rst(rst_idx);
                            rst_idx = (rst_idx + 1) & 7;
                            dc_pred = [0i32; 3];
                        }
                    }
                }
                bw.flush_to_byte();
            }

            // Scans 2+: Non-interleaved AC scans per component in two spectral bands: 1..=15 and 16..=63.
            for (ci, comp) in comps.iter().enumerate() {
                let (bx_count, by_count) = comp_grid_dims[ci];
                let total_blocks = bx_count * by_count;
                let ac_lut = &ac_luts[usize::from(comp.ac_tbl)];

                for (ss, se) in [(1u8, 15u8), (16u8, 63u8)] {
                    let sos_ac = [1, comp.id, comp.ac_tbl, ss, se, 0];
                    write_jpeg_seg(&mut out, 0xDA, &sos_ac);

                    let mut bw = JpegBitWriter::new(&mut out);
                    let mut rst_idx = 0u8;
                    for (blk_idx, blk) in comp_blocks[ci].iter().enumerate() {
                        encode_ac_band(&mut bw, blk, usize::from(ss), usize::from(se), ac_lut);
                        if restart_interval > 0
                            && (blk_idx + 1) % usize::from(restart_interval) == 0
                            && blk_idx + 1 < total_blocks
                        {
                            bw.flush_with_rst(rst_idx);
                            rst_idx = (rst_idx + 1) & 7;
                        }
                    }
                    bw.flush_to_byte();
                }
            }
        }
    }

    // EOI
    out.extend_from_slice(&[0xFF, 0xD9]);
    out
}

#[derive(Clone, Copy)]
struct JpegComp {
    id: u8,
    h: u8,
    v: u8,
    tq: u8,
    dc_tbl: u8,
    ac_tbl: u8,
}

fn write_jpeg_seg(out: &mut Vec<u8>, marker: u8, payload: &[u8]) {
    let seg_len = (payload.len() + 2) as u16;
    out.push(0xFF);
    out.push(marker);
    out.extend_from_slice(&seg_len.to_be_bytes());
    out.extend_from_slice(payload);
}

fn write_dht(out: &mut Vec<u8>, class: u8, dest: u8, bits: &[u8; 16], vals: &[u8]) {
    let mut seg = Vec::with_capacity(17 + vals.len());
    seg.push((class << 4) | dest);
    seg.extend_from_slice(bits);
    seg.extend_from_slice(vals);
    write_jpeg_seg(out, 0xC4, &seg);
}

fn build_huff_lut(bits: &[u8; 16], vals: &[u8]) -> [(u8, u16); 256] {
    let mut lut = [(0u8, 0u16); 256];
    let mut code: u16 = 0;
    let mut vi = 0usize;
    for (len_idx, &count) in bits.iter().enumerate() {
        let len = (len_idx + 1) as u8;
        for _ in 0..count {
            let sym = vals[vi] as usize;
            lut[sym] = (len, code);
            code += 1;
            vi += 1;
        }
        code <<= 1;
    }
    lut
}

struct JpegBitWriter<'a> {
    out: &'a mut Vec<u8>,
    acc: u32,
    bits: u8,
}

impl<'a> JpegBitWriter<'a> {
    fn new(out: &'a mut Vec<u8>) -> Self {
        Self {
            out,
            acc: 0,
            bits: 0,
        }
    }

    #[inline]
    fn write_bits(&mut self, code: u16, len: u8) {
        self.acc = (self.acc << len) | u32::from(code);
        self.bits += len;
        while self.bits >= 8 {
            self.bits -= 8;
            let byte = ((self.acc >> self.bits) & 0xFF) as u8;
            self.out.push(byte);
            if byte == 0xFF {
                self.out.push(0x00);
            }
        }
    }

    fn flush_to_byte(&mut self) {
        if self.bits > 0 {
            let pad = 8 - self.bits;
            let pad_bits = (1u16 << pad) - 1;
            self.write_bits(pad_bits, pad);
        }
    }

    fn flush_with_rst(&mut self, rst_idx: u8) {
        self.flush_to_byte();
        self.out.push(0xFF);
        self.out.push(0xD0 + (rst_idx & 7));
    }
}

#[inline]
fn coeff_bits(v: i32) -> (u8, u16) {
    let abs = v.unsigned_abs() as u16;
    let len = (16 - abs.leading_zeros()) as u8;
    let mask = (1u16 << len) - 1;
    let val = if v < 0 {
        (v - 1) as u16 & mask
    } else {
        v as u16 & mask
    };
    (len, val)
}

fn encode_dc(bw: &mut JpegBitWriter<'_>, dc: i32, dc_pred: &mut i32, dc_lut: &[(u8, u16); 256]) {
    let diff = dc - *dc_pred;
    *dc_pred = dc;
    if diff == 0 {
        let (hlen, hcode) = dc_lut[0];
        bw.write_bits(hcode, hlen);
    } else {
        let (len, bits) = coeff_bits(diff);
        let (hlen, hcode) = dc_lut[usize::from(len)];
        bw.write_bits(hcode, hlen);
        bw.write_bits(bits, len);
    }
}

fn encode_ac_band(
    bw: &mut JpegBitWriter<'_>,
    zz: &[i32; 64],
    ss: usize,
    se: usize,
    ac_lut: &[(u8, u16); 256],
) {
    let mut zeros = 0u8;
    for &c in &zz[ss..=se] {
        if c == 0 {
            zeros += 1;
        } else {
            while zeros >= 16 {
                let (hlen, hcode) = ac_lut[0xF0];
                bw.write_bits(hcode, hlen);
                zeros -= 16;
            }
            let (len, bits) = coeff_bits(c);
            let sym = (zeros << 4) | len;
            let (hlen, hcode) = ac_lut[usize::from(sym)];
            bw.write_bits(hcode, hlen);
            bw.write_bits(bits, len);
            zeros = 0;
        }
    }
    if zeros > 0 {
        let (hlen, hcode) = ac_lut[0x00];
        bw.write_bits(hcode, hlen);
    }
}

fn encode_block_baseline(
    bw: &mut JpegBitWriter<'_>,
    zz: &[i32; 64],
    dc_pred: &mut i32,
    dc_lut: &[(u8, u16); 256],
    ac_lut: &[(u8, u16); 256],
) {
    encode_dc(bw, zz[0], dc_pred, dc_lut);
    encode_ac_band(bw, zz, 1, 63, ac_lut);
}

fn fdct_and_quantize(block: &[f64; 64], qt: &[u8; 64]) -> [i32; 64] {
    let mut tmp = [0.0f64; 64];
    for y in 0..8 {
        for u in 0..8 {
            let cu = if u == 0 {
                std::f64::consts::FRAC_1_SQRT_2
            } else {
                1.0
            };
            let mut sum = 0.0;
            for x in 0..8 {
                let angle = ((2 * x + 1) * u) as f64 * std::f64::consts::PI / 16.0;
                sum += block[y * 8 + x] * angle.cos();
            }
            tmp[y * 8 + u] = 0.5 * cu * sum;
        }
    }
    let mut dct = [0.0f64; 64];
    for v in 0..8 {
        let cv = if v == 0 {
            std::f64::consts::FRAC_1_SQRT_2
        } else {
            1.0
        };
        for u in 0..8 {
            let mut sum = 0.0;
            for y in 0..8 {
                let angle = ((2 * y + 1) * v) as f64 * std::f64::consts::PI / 16.0;
                sum += tmp[y * 8 + u] * angle.cos();
            }
            dct[v * 8 + u] = 0.5 * cv * sum;
        }
    }
    let mut zz = [0i32; 64];
    for (zi, &ri) in ZIGZAG.iter().enumerate() {
        zz[zi] = (dct[ri] / f64::from(qt[ri])).round() as i32;
    }
    zz
}

#[rustfmt::skip]
const ZIGZAG: [usize; 64] = [
     0,  1,  8, 16,  9,  2,  3, 10,
    17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63,
];

// High-quality (~Q92) JPEG luma/chroma quantization tables derived from ITU-T T.81 K.1/K.2.
#[rustfmt::skip]
const STD_LUMA_QTABLE_Q92: [u8; 64] = [
    3, 2, 2, 3, 4, 6, 8, 10,
    2, 2, 2, 3, 4, 9, 10, 9,
    2, 2, 3, 4, 6, 9, 11, 9,
    2, 3, 4, 5, 8, 14, 13, 10,
    3, 4, 6, 9, 11, 17, 16, 12,
    4, 6, 9, 10, 13, 17, 18, 15,
    8, 10, 12, 14, 16, 19, 19, 16,
    12, 15, 15, 16, 18, 16, 16, 16,
];

#[rustfmt::skip]
const STD_CHROMA_QTABLE_Q92: [u8; 64] = [
    3, 3, 4, 8, 16, 16, 16, 16,
    3, 3, 4, 11, 16, 16, 16, 16,
    4, 4, 9, 16, 16, 16, 16, 16,
    8, 11, 16, 16, 16, 16, 16, 16,
    16, 16, 16, 16, 16, 16, 16, 16,
    16, 16, 16, 16, 16, 16, 16, 16,
    16, 16, 16, 16, 16, 16, 16, 16,
    16, 16, 16, 16, 16, 16, 16, 16,
];

const STD_LUMA_DC_BITS: [u8; 16] = [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0];
const STD_LUMA_DC_VALS: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
const STD_CHROMA_DC_BITS: [u8; 16] = [0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0];
const STD_CHROMA_DC_VALS: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
const STD_LUMA_AC_BITS: [u8; 16] = [0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7D];
const STD_LUMA_AC_VALS: [u8; 162] = [
    0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07,
    0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xA1, 0x08, 0x23, 0x42, 0xB1, 0xC1, 0x15, 0x52, 0xD1, 0xF0,
    0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0A, 0x16, 0x17, 0x18, 0x19, 0x1A, 0x25, 0x26, 0x27, 0x28,
    0x29, 0x2A, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
    0x4A, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5A, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
    0x6A, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7A, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
    0x8A, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9A, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7,
    0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3, 0xC4, 0xC5,
    0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA, 0xE1, 0xE2,
    0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA, 0xF1, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8,
    0xF9, 0xFA,
];
const STD_CHROMA_AC_BITS: [u8; 16] = [0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 0x77];
const STD_CHROMA_AC_VALS: [u8; 162] = [
    0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71,
    0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xA1, 0xB1, 0xC1, 0x09, 0x23, 0x33, 0x52, 0xF0,
    0x15, 0x62, 0x72, 0xD1, 0x0A, 0x16, 0x24, 0x34, 0xE1, 0x25, 0xF1, 0x17, 0x18, 0x19, 0x1A, 0x26,
    0x27, 0x28, 0x29, 0x2A, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48,
    0x49, 0x4A, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5A, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68,
    0x69, 0x6A, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7A, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87,
    0x88, 0x89, 0x8A, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9A, 0xA2, 0xA3, 0xA4, 0xA5,
    0xA6, 0xA7, 0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3,
    0xC4, 0xC5, 0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA,
    0xE2, 0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8,
    0xF9, 0xFA,
];
