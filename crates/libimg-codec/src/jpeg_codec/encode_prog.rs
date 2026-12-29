//! Clean-room ITU-T T.81 progressive DCT (`SOF2`, 8-bit) JPEG encoder (non-`wasm32`).
//!
//! Implements Annex G.1.2 spectral selection and successive approximation (DC first/refine,
//! AC first/refine with `EOB0..=EOB14` runs up to `32,767` blocks and a fixed stack-resident
//! refinement-bit buffer), per-scan length-limited 16-bit Huffman tables excluding the all-ones
//! codeword (Annex K.2), optional `DRI`/`RST0..=RST7` restart markers, and joint
//! [`ResourceBudget`] enforcement over quantized coefficient planes and output bytes.
//!
//! Reuses [`super::encode_fast`]'s Q4 YCbCr conversion, FMA-free AAN FDCT/quantization,
//! [`FastBitWriter`], and metadata/gain-map validation, producing quantized DCT coefficients
//! identical to baseline `SOF0` and bit-exact output between `simd_enabled = false` and `true`.

use core::cmp::Reverse;

use libimg_core::{
    BitDepth, BudgetKind, ChannelLayout, ImageSpec, ImgError, ImgResult, ResourceBudget, SampleType,
};

use super::encode_fast::{
    FastBitWriter, JFIF_APP0_PAYLOAD, JPEG_MAX_DIMENSION, JpegEncodeOptions, JpegSubsampling,
    McuScratch, Raster, ScanJob, ScanMode, alloc_vec_cap, build_packed_huff_lut, coeff_bits,
    make_comp_tables, precheck_metadata, quantize_mcu, write_dht, write_dqt, write_sof,
    write_sos_params,
};
use super::{JpegMetadata, embed_jpeg_metadata, write_app_segment};
use crate::exif::strip_exif_prefix;
use crate::gainmap::GainMap;

/// Maximum `EOBRUN` representable by ITU-T T.81 `EOB14` (`(1 << 14) + ((1 << 14) - 1)`).
const MAX_EOBRUN: u32 = 0x7FFF;

/// Fixed stack-resident AC refinement correction-bit buffer capacity (bits).
/// Kept at `2,048` bits (256 bytes) so `EOBRUN` flushes deterministically with zero heap growth
/// and identical boundaries during frequency counting and bitstream emission.
const REFINE_WORDS: usize = 64;
const REFINE_CAP_BITS: usize = REFINE_WORDS * 32;
const MAX_AC_COEFFS: usize = 63;

/// Maximum Huffman code bit length in ITU-T T.81 `DHT`.
const JPEG_MAX_HUFF_BITS: usize = 16;

/// Bytes stored per quantized `8×8` block (`[i16; 64]` = 128 B + `u64` nonzero mask = 8 B).
const BYTES_PER_BLOCK: u64 = 128 + 8;

/// Base frame header bytes before per-scan `DHT`/`SOS` (excluding optional 6-byte `DRI`):
/// `SOI(2) + APP0(18) + DQT(69) + SOF2(13)` for gray,
/// `SOI(2) + APP0(18) + 2*DQT(138) + SOF2(19)` for color.
const GRAY_BASE_HEADER_BYTES: u64 = 102;
const COLOR_BASE_HEADER_BYTES: u64 = 177;
const DRI_BYTES: u64 = 6;
const DHT_FIXED_BYTES: usize = 21; // marker(2) + len(2) + TcTh(1) + bits(16)

/// Options controlling progressive (`SOF2`) 8-bit JPEG encoding via
/// [`encode_jpeg_progressive`], [`encode_jpeg_progressive_with_budget`], and
/// [`encode_jpeg_progressive_with_simd`].
///
/// Kept as a separate additive struct (matching `WebpLossyOptions`, `ExrDwaOptions`, and
/// `TiffCmykOptions`) so existing [`JpegEncodeOptions`] struct literals and `wasm32` parity
/// remain intact. Convert from [`JpegEncodeOptions`] via [`JpegEncodeOptions::progressive`] or
/// [`From`].
///
/// Available on non-`wasm32` targets only (`#[cfg(not(target_arch = "wasm32"))]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct JpegProgressiveOptions {
    /// Quantization quality in `1..=100` (default `85`).
    ///
    /// Values outside `1..=100` (`0` or `> 100`) are rejected with
    /// [`ImgError::MalformedContainer`].
    pub quality: u8,
    /// Chroma subsampling for `Rgb8`/`Rgba8` inputs (default [`JpegSubsampling::S420`]).
    /// `Gray8` inputs always encode as single-component `4:0:0` luminance.
    pub subsampling: JpegSubsampling,
    /// Optional ITU-T T.81 `DRI` restart interval in MCUs (`0` disables restart markers,
    /// default `0`). When non-zero, emits `DRI` and inserts `RST0..=RST7` between intervals,
    /// resetting DC predictors and flushing any pending `EOBRUN` before each marker.
    pub restart_interval: u16,
}

impl Default for JpegProgressiveOptions {
    fn default() -> Self {
        Self {
            quality: 85,
            subsampling: JpegSubsampling::S420,
            restart_interval: 0,
        }
    }
}

impl From<JpegEncodeOptions> for JpegProgressiveOptions {
    fn from(opts: JpegEncodeOptions) -> Self {
        opts.progressive()
    }
}

#[derive(Clone, Copy)]
enum ProgScan {
    DcFirst {
        al: u8,
    },
    DcRefine {
        ah: u8,
        al: u8,
    },
    AcFirst {
        comp: usize,
        ss: u8,
        se: u8,
        al: u8,
    },
    AcRefine {
        comp: usize,
        ss: u8,
        se: u8,
        ah: u8,
        al: u8,
    },
}

/// 6-scan grayscale progressive script (fits strict `ResourceBudget::max_scans = 16`).
const GRAY_SCANS: &[ProgScan] = &[
    ProgScan::DcFirst { al: 1 },
    ProgScan::AcFirst {
        comp: 0,
        ss: 1,
        se: 5,
        al: 2,
    },
    ProgScan::AcFirst {
        comp: 0,
        ss: 6,
        se: 63,
        al: 2,
    },
    ProgScan::AcRefine {
        comp: 0,
        ss: 1,
        se: 63,
        ah: 2,
        al: 1,
    },
    ProgScan::DcRefine { ah: 1, al: 0 },
    ProgScan::AcRefine {
        comp: 0,
        ss: 1,
        se: 63,
        ah: 1,
        al: 0,
    },
];

/// 10-scan YCbCr progressive script (fits strict `ResourceBudget::max_scans = 16`).
/// Interleaves DC scans and separates luma low/high AC bands with successive approximation.
const COLOR_SCANS: &[ProgScan] = &[
    ProgScan::DcFirst { al: 1 },
    ProgScan::AcFirst {
        comp: 0,
        ss: 1,
        se: 5,
        al: 2,
    },
    ProgScan::AcFirst {
        comp: 2,
        ss: 1,
        se: 63,
        al: 1,
    },
    ProgScan::AcFirst {
        comp: 1,
        ss: 1,
        se: 63,
        al: 1,
    },
    ProgScan::AcFirst {
        comp: 0,
        ss: 6,
        se: 63,
        al: 2,
    },
    ProgScan::AcRefine {
        comp: 0,
        ss: 1,
        se: 63,
        ah: 2,
        al: 1,
    },
    ProgScan::DcRefine { ah: 1, al: 0 },
    ProgScan::AcRefine {
        comp: 2,
        ss: 1,
        se: 63,
        ah: 1,
        al: 0,
    },
    ProgScan::AcRefine {
        comp: 1,
        ss: 1,
        se: 63,
        ah: 1,
        al: 0,
    },
    ProgScan::AcRefine {
        comp: 0,
        ss: 1,
        se: 63,
        ah: 1,
        al: 0,
    },
];

/// Encode an interleaved 8-bit `Gray`, `Rgb`, or `Rgba` image (alpha dropped) as a progressive
/// ITU-T T.81 (`SOF2`) JPEG under [`ResourceBudget::default()`].
///
/// Available on non-`wasm32` targets only (`#[cfg(not(target_arch = "wasm32"))]`).
pub fn encode_jpeg_progressive(
    spec: &ImageSpec,
    data: &[u8],
    opts: JpegProgressiveOptions,
) -> ImgResult<Vec<u8>> {
    encode_jpeg_progressive_with_budget(spec, data, opts, None, &ResourceBudget::default())
}

/// Encode an interleaved 8-bit `Gray`, `Rgb`, or `Rgba` image (alpha dropped) as a progressive
/// ITU-T T.81 (`SOF2`) JPEG with an optional unmodified JPEG [`GainMap`] and explicit
/// [`ResourceBudget`].
///
/// Enforces `budget.check_dimensions`, `budget.check_scans` (`6` scans for `Gray8`, `10` for
/// `Rgb8`/`Rgba8`), and joint `max_live_bytes`/`max_total_bytes` accounting across the full-frame
/// quantized DCT coefficient planes (`136` bytes per `8×8` block) and the encoded output buffer.
///
/// Available on non-`wasm32` targets only (`#[cfg(not(target_arch = "wasm32"))]`).
pub fn encode_jpeg_progressive_with_budget(
    spec: &ImageSpec,
    data: &[u8],
    opts: JpegProgressiveOptions,
    gain_map: Option<&GainMap>,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>> {
    encode_jpeg_progressive_with_simd(spec, data, opts, gain_map, budget, false)
}

/// Encode a progressive ITU-T T.81 (`SOF2`) JPEG like [`encode_jpeg_progressive_with_budget`],
/// optionally dispatching YCbCr conversion and AAN `8×8` FDCT/quantization to `libimg-simd` when
/// `simd_enabled` is `true` and `feature = "simd"` is compiled in.
///
/// Output is bit-exact with [`encode_jpeg_progressive_with_budget`].
///
/// Available on non-`wasm32` targets only (`#[cfg(not(target_arch = "wasm32"))]`).
pub fn encode_jpeg_progressive_with_simd(
    spec: &ImageSpec,
    data: &[u8],
    opts: JpegProgressiveOptions,
    gain_map: Option<&GainMap>,
    budget: &ResourceBudget,
    simd_enabled: bool,
) -> ImgResult<Vec<u8>> {
    budget.validate()?;
    let pixels = budget.check_dimensions(spec.width, spec.height)?;
    let width_u16 = u16::try_from(spec.width).map_err(|_| {
        ImgError::malformed_bounds(
            "JPEG SOF2 width exceeds 16-bit limit",
            None,
            u64::from(JPEG_MAX_DIMENSION),
            u64::from(spec.width),
        )
    })?;
    let height_u16 = u16::try_from(spec.height).map_err(|_| {
        ImgError::malformed_bounds(
            "JPEG SOF2 height exceeds 16-bit limit",
            None,
            u64::from(JPEG_MAX_DIMENSION),
            u64::from(spec.height),
        )
    })?;
    if !(1..=100).contains(&opts.quality) {
        return Err(ImgError::malformed_bounds(
            "JPEG quality must be in 1..=100",
            None,
            100,
            u64::from(opts.quality),
        ));
    }

    spec.format.validate()?;
    if spec.format.is_planar
        || spec.format.sample_type != SampleType::U8
        || spec.format.bit_depth != BitDepth::B8
    {
        return Err(ImgError::unsupported(
            format!(
                "JPEG encoder requires interleaved 8-bit U8 pixels, got {:?} {:?} (planar={})",
                spec.format.sample_type, spec.format.bit_depth, spec.format.is_planar
            ),
            None,
        ));
    }
    let in_channels = match spec.format.layout {
        ChannelLayout::Gray => 1usize,
        ChannelLayout::Rgb => 3usize,
        ChannelLayout::Rgba => 4usize,
        other => {
            return Err(ImgError::unsupported(
                format!("JPEG encoder requires Gray, Rgb, or Rgba layout, got {other:?}"),
                None,
            ));
        }
    };

    let expected_u64 = spec.buffer_bytes_u64()?;
    budget.check_alloc_bytes(expected_u64)?;
    let expected = usize::try_from(expected_u64)
        .map_err(|_| ImgError::overflow("jpeg_prog_input_usize", Some(expected_u64), None))?;
    if data.len() != expected {
        return Err(ImgError::malformed_bounds(
            "JPEG encoder input byte length mismatch",
            None,
            expected_u64,
            data.len() as u64,
        ));
    }

    let icc = spec.color.icc_profile.as_deref().filter(|b| !b.is_empty());
    let exif = spec
        .exif
        .as_deref()
        .filter(|b| !strip_exif_prefix(b).is_empty());
    let orientation = spec.orientation;
    let has_exif = exif.is_some() || orientation.is_some_and(|o| !o.is_identity());
    let has_metadata = icc.is_some() || has_exif || gain_map.is_some();
    if has_metadata {
        precheck_metadata(icc, exif, has_exif, gain_map, budget)?;
    }

    let mode = if in_channels == 1 {
        ScanMode::Gray
    } else {
        match opts.subsampling {
            JpegSubsampling::S444 => ScanMode::S444,
            JpegSubsampling::S420 => ScanMode::S420,
        }
    };
    let scans = if mode == ScanMode::Gray {
        GRAY_SCANS
    } else {
        COLOR_SCANS
    };
    budget.check_scans(scans.len() as u32)?;

    let w = usize::from(width_u16);
    let h = usize::from(height_u16);
    let (dims, num_comps) = comp_block_dims(w, h, mode);
    let mut total_blocks = 0u64;
    for &(bx, by) in &dims[..num_comps] {
        let cnt = (bx as u64)
            .checked_mul(by as u64)
            .ok_or_else(|| ImgError::overflow("jpeg_prog_comp_blocks", None, None))?;
        total_blocks = total_blocks
            .checked_add(cnt)
            .ok_or_else(|| ImgError::overflow("jpeg_prog_total_blocks", None, None))?;
    }
    let coeff_bytes = total_blocks
        .checked_mul(BYTES_PER_BLOCK)
        .ok_or_else(|| ImgError::overflow("jpeg_prog_coeff_bytes", Some(total_blocks), None))?;
    let base_hdr = if mode == ScanMode::Gray {
        GRAY_BASE_HEADER_BYTES
    } else {
        COLOR_BASE_HEADER_BYTES
    } + if opts.restart_interval > 0 {
        DRI_BYTES
    } else {
        0
    };
    let min_out = base_hdr + 2; // + EOI
    let min_joint = coeff_bytes
        .checked_add(min_out)
        .ok_or_else(|| ImgError::overflow("jpeg_prog_joint_bytes", Some(coeff_bytes), None))?;
    budget.check_alloc_bytes(min_joint)?;

    let mut planes = alloc_planes(&dims[..num_comps], budget, coeff_bytes)?;

    #[cfg(feature = "simd")]
    let use_simd = simd_enabled && libimg_simd::has_hw_jpeg();
    #[cfg(not(feature = "simd"))]
    let use_simd = {
        let _ = simd_enabled;
        false
    };

    let (luma_qt, luma, chroma_qt, chroma) = make_comp_tables(opts.quality);
    let job = ScanJob {
        raster: Raster {
            data,
            width: w,
            height: h,
            stride: w * in_channels,
            channels: in_channels,
        },
        mode,
        luma: &luma,
        chroma: &chroma,
        use_simd,
    };
    let (mcu_cols, mcu_rows) = job.mcu_grid();
    quantize_into_planes(&job, mcu_cols, mcu_rows, &mut planes[..num_comps]);

    // Enforce joint `coeff_bytes + out` budget while the coefficient planes remain live.
    let rem_live = budget.max_live_bytes - coeff_bytes;
    let rem_total = budget.max_total_bytes - coeff_bytes;
    let out_budget = ResourceBudget {
        max_live_bytes: rem_live,
        max_total_bytes: rem_total,
        ..*budget
    };
    let out_cap_limit = rem_live.min(rem_total).min(isize::MAX as u64);
    let out_channels = if mode == ScanMode::Gray { 1u64 } else { 3u64 };
    let est_cap = min_out
        .saturating_add(pixels.saturating_mul(out_channels) / 4)
        .max(min_out + 256)
        .min(out_cap_limit);
    let init_cap = if out_budget.check_alloc_bytes(est_cap).is_ok() {
        est_cap
    } else {
        min_out
    };
    let mut out = alloc_vec_cap(init_cap, &out_budget)?;

    out.extend_from_slice(&[0xFF, 0xD8]);
    write_app_segment(&mut out, 0xE0, &[], JFIF_APP0_PAYLOAD);
    if mode == ScanMode::Gray {
        write_dqt(&mut out, 0, &luma_qt);
        write_sof(&mut out, 0xC2, width_u16, height_u16, &[(1, 0x11, 0)]);
    } else {
        let y_hv = if mode == ScanMode::S444 { 0x11 } else { 0x22 };
        write_dqt(&mut out, 0, &luma_qt);
        write_dqt(&mut out, 1, &chroma_qt);
        write_sof(
            &mut out,
            0xC2,
            width_u16,
            height_u16,
            &[(1, y_hv, 0), (2, 0x11, 1), (3, 0x11, 1)],
        );
    }
    if opts.restart_interval > 0 {
        out.extend_from_slice(&[0xFF, 0xDD, 0x00, 0x04]);
        out.extend_from_slice(&opts.restart_interval.to_be_bytes());
    }
    debug_assert_eq!(out.len() as u64, base_hdr);

    let frame = ProgFrame {
        planes: &planes[..num_comps],
        mode,
        mcu_cols,
        mcu_rows,
        restart_interval: usize::from(opts.restart_interval),
    };
    {
        let mut bw = FastBitWriter::<true>::new(&mut out, &out_budget);
        for &scan in scans {
            emit_scan(&frame, scan, &mut bw)?;
        }
        bw.emit_marker(0xD9)?;
    }

    // Release quantized coefficient planes before attaching optional metadata.
    drop(planes);

    if !has_metadata {
        return Ok(out);
    }
    out.shrink_to_fit();
    let meta_budget = ResourceBudget {
        max_live_bytes: budget.max_live_bytes.min(rem_total),
        max_total_bytes: rem_total,
        ..*budget
    };
    embed_jpeg_metadata(
        &out,
        &JpegMetadata {
            icc_profile: icc,
            exif,
            orientation,
            gain_map,
        },
        &meta_budget,
    )
}

struct CoeffPlane {
    blocks_x: usize,
    blocks_y: usize,
    blocks: Vec<[i16; 64]>,
    masks: Vec<u64>,
}

impl CoeffPlane {
    const fn empty() -> Self {
        Self {
            blocks_x: 0,
            blocks_y: 0,
            blocks: Vec::new(),
            masks: Vec::new(),
        }
    }
}

struct ProgFrame<'a> {
    planes: &'a [CoeffPlane],
    mode: ScanMode,
    mcu_cols: usize,
    mcu_rows: usize,
    restart_interval: usize,
}

fn comp_block_dims(w: usize, h: usize, mode: ScanMode) -> ([(usize, usize); 3], usize) {
    let yx = w.div_ceil(8);
    let yy = h.div_ceil(8);
    match mode {
        ScanMode::Gray => ([(yx, yy), (0, 0), (0, 0)], 1),
        ScanMode::S444 => ([(yx, yy), (yx, yy), (yx, yy)], 3),
        ScanMode::S420 => {
            // ITU-T T.81 A.1.1: `x_i = ceil(X * H_i / H_max)`, blocks = `ceil(x_i / 8)`.
            let cx = w.div_ceil(2).div_ceil(8);
            let cy = h.div_ceil(2).div_ceil(8);
            ([(yx, yy), (cx, cy), (cx, cy)], 3)
        }
    }
}

fn alloc_planes(
    dims: &[(usize, usize)],
    budget: &ResourceBudget,
    coeff_bytes: u64,
) -> ImgResult<[CoeffPlane; 3]> {
    let mut planes = [
        CoeffPlane::empty(),
        CoeffPlane::empty(),
        CoeffPlane::empty(),
    ];
    for (slot, &(bx, by)) in planes.iter_mut().zip(dims.iter()) {
        let count = bx
            .checked_mul(by)
            .ok_or_else(|| ImgError::overflow("jpeg_prog_plane_usize", None, None))?;
        let mut blocks = Vec::new();
        blocks.try_reserve_exact(count).map_err(|_| {
            ImgError::budget_exceeded(BudgetKind::LiveBytes, budget.max_live_bytes, coeff_bytes)
        })?;
        blocks.resize(count, [0i16; 64]);
        let mut masks = Vec::new();
        masks.try_reserve_exact(count).map_err(|_| {
            ImgError::budget_exceeded(BudgetKind::LiveBytes, budget.max_live_bytes, coeff_bytes)
        })?;
        masks.resize(count, 0u64);
        *slot = CoeffPlane {
            blocks_x: bx,
            blocks_y: by,
            blocks,
            masks,
        };
    }
    Ok(planes)
}

fn quantize_into_planes(
    job: &ScanJob<'_>,
    mcu_cols: usize,
    mcu_rows: usize,
    planes: &mut [CoeffPlane],
) {
    let mut scratch = McuScratch::new();
    let mut out = [[0i16; 64]; 6];
    let mut masks = [0u64; 6];
    for my in 0..mcu_rows {
        for mx in 0..mcu_cols {
            quantize_mcu(job, mx, my, &mut scratch, &mut out, &mut masks);
            match job.mode {
                ScanMode::Gray => {
                    let idx = my * mcu_cols + mx;
                    planes[0].blocks[idx] = out[0];
                    planes[0].masks[idx] = masks[0];
                }
                ScanMode::S444 => {
                    let idx = my * mcu_cols + mx;
                    for c in 0..3 {
                        planes[c].blocks[idx] = out[c];
                        planes[c].masks[idx] = masks[c];
                    }
                }
                ScanMode::S420 => {
                    let yx = planes[0].blocks_x;
                    let yy = planes[0].blocks_y;
                    for v in 0..2 {
                        let by = my * 2 + v;
                        if by >= yy {
                            continue;
                        }
                        for h in 0..2 {
                            let bx = mx * 2 + h;
                            if bx >= yx {
                                continue;
                            }
                            let k = v * 2 + h;
                            let idx = by * yx + bx;
                            planes[0].blocks[idx] = out[k];
                            planes[0].masks[idx] = masks[k];
                        }
                    }
                    let cidx = my * mcu_cols + mx;
                    planes[1].blocks[cidx] = out[4];
                    planes[1].masks[cidx] = masks[4];
                    planes[2].blocks[cidx] = out[5];
                    planes[2].masks[cidx] = masks[5];
                }
            }
        }
    }
}

struct JpegHuffTable {
    bits: [u8; 16],
    vals: [u8; 256],
    nvals: usize,
    lut: [u32; 256],
}

/// Build a canonical, 16-bit length-limited ITU-T T.81 Huffman table from symbol frequencies,
/// reserving a dummy sentinel symbol at the lowest rank so the all-ones codeword is never emitted
/// (Annex K.2).
fn build_jpeg_huff_table(freqs: &[u64; 256]) -> JpegHuffTable {
    let mut active = [(0u64, 0u16); 257];
    let mut n = 0usize;
    for (sym, &f) in freqs.iter().enumerate() {
        if f > 0 {
            active[n] = (f, sym as u16);
            n += 1;
        }
    }
    if n == 0 {
        let mut bits = [0u8; 16];
        bits[0] = 1;
        let vals = [0u8; 256];
        let lut = build_packed_huff_lut(&bits, &vals[..1]);
        return JpegHuffTable {
            bits,
            vals,
            nvals: 1,
            lut,
        };
    }

    let n_real = n;
    // Dummy sentinel (freq = 0, sym = 256) sorts strictly to index 0 and absorbs the longest
    // (all-ones) canonical codeword.
    active[n] = (0, 256);
    n += 1;
    active[..n].sort_unstable_by_key(|&(f, s)| (f, Reverse(s)));

    let mut parent = [0u16; 2 * 257];
    let mut internal_freq = [0u64; 257];
    let mut leaf_i = 0usize;
    let mut int_i = 0usize;
    for int_end in 0..(n - 1) {
        let mut pick = || -> (u64, usize) {
            if leaf_i < n && (int_i == int_end || active[leaf_i].0 <= internal_freq[int_i]) {
                let res = (active[leaf_i].0, leaf_i);
                leaf_i += 1;
                res
            } else {
                let res = (internal_freq[int_i], n + int_i);
                int_i += 1;
                res
            }
        };
        let (fa, a) = pick();
        let (fb, b) = pick();
        let node = n + int_end;
        internal_freq[int_end] = fa.saturating_add(fb);
        parent[a] = node as u16;
        parent[b] = node as u16;
    }

    let mut depth = [0u16; 2 * 257];
    for node in (0..(2 * n - 2)).rev() {
        depth[node] = depth[usize::from(parent[node])] + 1;
    }

    let mut bl_count = [0u16; JPEG_MAX_HUFF_BITS + 1];
    for &d in &depth[..n] {
        bl_count[usize::from(d).min(JPEG_MAX_HUFF_BITS)] += 1;
    }

    // Rebalance Kraft sum to exactly `2^16` (including the dummy sentinel).
    let mut kraft = 0i32;
    for (len, &c) in bl_count.iter().enumerate().skip(1) {
        kraft += i32::from(c) << (JPEG_MAX_HUFF_BITS - len);
    }
    let mut excess = kraft - (1i32 << JPEG_MAX_HUFF_BITS);
    while excess > 0 {
        let mut len = JPEG_MAX_HUFF_BITS - 1;
        while bl_count[len] == 0 {
            len -= 1;
        }
        bl_count[len] -= 1;
        bl_count[len + 1] += 1;
        excess -= 1i32 << (JPEG_MAX_HUFF_BITS - 1 - len);
    }
    while excess < 0 {
        let deficit = -excess;
        let mut len = 2usize;
        while bl_count[len] == 0 || (1i32 << (JPEG_MAX_HUFF_BITS - len)) > deficit {
            len += 1;
        }
        bl_count[len] -= 1;
        bl_count[len - 1] += 1;
        excess += 1i32 << (JPEG_MAX_HUFF_BITS - len);
    }
    debug_assert_eq!(excess, 0);

    // Drop the dummy sentinel from the longest populated code length so `kraft < 2^16` and the
    // all-ones codeword is never assigned. Because `n <= 257` and `kraft == 2^16` before dropping,
    // no remaining `bl_count[len]` can exceed 255.
    let mut max_len = JPEG_MAX_HUFF_BITS;
    while bl_count[max_len] == 0 {
        max_len -= 1;
    }
    bl_count[max_len] -= 1;

    let mut bits = [0u8; 16];
    for (dst, &c) in bits.iter_mut().zip(bl_count[1..].iter()) {
        debug_assert!(c <= 255);
        *dst = c as u8;
    }

    // Assign real symbols (`active[1..n]`) from highest to lowest frequency (ties broken by
    // ascending symbol index) to shortest through longest canonical code lengths.
    let mut vals = [0u8; 256];
    for (dst, &(_, sym)) in vals[..n_real].iter_mut().zip(active[1..n].iter().rev()) {
        *dst = sym as u8;
    }
    let lut = build_packed_huff_lut(&bits, &vals[..n_real]);
    JpegHuffTable {
        bits,
        vals,
        nvals: n_real,
        lut,
    }
}

/// MSB-first packed buffer of pending AC refinement correction bits.
struct RefineBits {
    words: [u32; REFINE_WORDS],
    len: usize,
}

impl RefineBits {
    const fn new() -> Self {
        Self {
            words: [0; REFINE_WORDS],
            len: 0,
        }
    }

    #[inline(always)]
    fn push<const STORE: bool>(&mut self, bit: u32) {
        debug_assert!(self.len < REFINE_CAP_BITS);
        if STORE {
            let wi = self.len >> 5;
            let shift = 31 - (self.len & 31);
            self.words[wi] |= bit << shift;
        }
        self.len += 1;
    }

    #[inline(always)]
    fn clear<const STORE: bool>(&mut self) {
        if STORE && self.len > 0 {
            let used = self.len.div_ceil(32);
            self.words[..used].fill(0);
        }
        self.len = 0;
    }
}

trait AcSink {
    const STORE_BITS: bool;
    fn emit_sym(&mut self, sym: u8) -> ImgResult<()>;
    fn emit_sym_bits(&mut self, sym: u8, extra: u32, nbits: u32) -> ImgResult<()>;
    fn emit_refine(&mut self, be: &RefineBits) -> ImgResult<()>;
    fn emit_restart(&mut self, rst_idx: u8) -> ImgResult<()>;
}

struct AcCountSink<'a> {
    freqs: &'a mut [u64; 256],
}

impl AcSink for AcCountSink<'_> {
    const STORE_BITS: bool = false;

    #[inline(always)]
    fn emit_sym(&mut self, sym: u8) -> ImgResult<()> {
        self.freqs[usize::from(sym)] += 1;
        Ok(())
    }

    #[inline(always)]
    fn emit_sym_bits(&mut self, sym: u8, _extra: u32, _nbits: u32) -> ImgResult<()> {
        self.freqs[usize::from(sym)] += 1;
        Ok(())
    }

    #[inline(always)]
    fn emit_refine(&mut self, _be: &RefineBits) -> ImgResult<()> {
        Ok(())
    }

    #[inline(always)]
    fn emit_restart(&mut self, _rst_idx: u8) -> ImgResult<()> {
        Ok(())
    }
}

struct AcEmitSink<'a, 'b> {
    bw: &'a mut FastBitWriter<'b, true>,
    lut: &'a [u32; 256],
}

impl AcSink for AcEmitSink<'_, '_> {
    const STORE_BITS: bool = true;

    #[inline(always)]
    fn emit_sym(&mut self, sym: u8) -> ImgResult<()> {
        let entry = self.lut[usize::from(sym)];
        self.bw.write_bits(entry & 0xFFFF, entry >> 16)
    }

    #[inline(always)]
    fn emit_sym_bits(&mut self, sym: u8, extra: u32, nbits: u32) -> ImgResult<()> {
        let entry = self.lut[usize::from(sym)];
        let code = entry & 0xFFFF;
        let hlen = entry >> 16;
        // `hlen <= 16` and `nbits <= 14`, so `hlen + nbits <= 30 <= 32`.
        self.bw.write_bits((code << nbits) | extra, hlen + nbits)
    }

    #[inline]
    fn emit_refine(&mut self, be: &RefineBits) -> ImgResult<()> {
        let full = be.len >> 5;
        for &w in &be.words[..full] {
            self.bw.write_bits(w, 32)?;
        }
        let rem = be.len & 31;
        if rem != 0 {
            self.bw
                .write_bits(be.words[full] >> (32 - rem), rem as u32)?;
        }
        Ok(())
    }

    #[inline]
    fn emit_restart(&mut self, rst_idx: u8) -> ImgResult<()> {
        self.bw.emit_marker(0xD0 | (rst_idx & 7))
    }
}

#[inline]
fn emit_eobrun_sym<S: AcSink>(sink: &mut S, eobrun: u32) -> ImgResult<()> {
    debug_assert!((1..=MAX_EOBRUN).contains(&eobrun));
    let n = 31 - eobrun.leading_zeros();
    let sym = (n as u8) << 4;
    if n == 0 {
        sink.emit_sym(sym)
    } else {
        let extra = eobrun & ((1u32 << n) - 1);
        sink.emit_sym_bits(sym, extra, n)
    }
}

#[inline]
fn flush_eobrun_refine<S: AcSink, const STORE: bool>(
    sink: &mut S,
    eobrun: &mut u32,
    be: &mut RefineBits,
) -> ImgResult<()> {
    if *eobrun > 0 {
        emit_eobrun_sym(sink, *eobrun)?;
        *eobrun = 0;
        if be.len > 0 {
            sink.emit_refine(be)?;
            be.clear::<STORE>();
        }
    }
    Ok(())
}

#[inline]
fn band_mask(ss: usize, se: usize) -> u64 {
    let hi = if se >= 63 {
        u64::MAX
    } else {
        (1u64 << (se + 1)) - 1
    };
    hi & !((1u64 << ss) - 1)
}

fn emit_scan(
    frame: &ProgFrame<'_>,
    scan: ProgScan,
    bw: &mut FastBitWriter<'_, true>,
) -> ImgResult<()> {
    match scan {
        ProgScan::DcFirst { al } => emit_dc_first_scan(frame, al, bw),
        ProgScan::DcRefine { ah, al } => emit_dc_refine_scan(frame, ah, al, bw),
        ProgScan::AcFirst { comp, ss, se, al } => {
            let plane = &frame.planes[comp];
            let mut freqs = [0u64; 256];
            run_ac_first(
                plane,
                usize::from(ss),
                usize::from(se),
                u32::from(al),
                frame.restart_interval,
                &mut AcCountSink { freqs: &mut freqs },
            )?;
            let tbl = build_jpeg_huff_table(&freqs);
            let th = u8::from(comp != 0);
            let hdr_len = DHT_FIXED_BYTES + tbl.nvals + 10;
            {
                let out = bw.reserve_raw(hdr_len)?;
                write_dht(out, 1, th, &tbl.bits, &tbl.vals[..tbl.nvals]);
                write_sos_params(out, &[((comp + 1) as u8, th)], ss, se, 0, al);
            }
            run_ac_first(
                plane,
                usize::from(ss),
                usize::from(se),
                u32::from(al),
                frame.restart_interval,
                &mut AcEmitSink { bw, lut: &tbl.lut },
            )?;
            bw.flush_scan()
        }
        ProgScan::AcRefine {
            comp,
            ss,
            se,
            ah,
            al,
        } => {
            let plane = &frame.planes[comp];
            let mut freqs = [0u64; 256];
            run_ac_refine::<_, false>(
                plane,
                usize::from(ss),
                usize::from(se),
                u32::from(al),
                frame.restart_interval,
                &mut AcCountSink { freqs: &mut freqs },
            )?;
            let tbl = build_jpeg_huff_table(&freqs);
            let th = u8::from(comp != 0);
            let hdr_len = DHT_FIXED_BYTES + tbl.nvals + 10;
            {
                let out = bw.reserve_raw(hdr_len)?;
                write_dht(out, 1, th, &tbl.bits, &tbl.vals[..tbl.nvals]);
                write_sos_params(out, &[((comp + 1) as u8, th)], ss, se, ah, al);
            }
            run_ac_refine::<_, true>(
                plane,
                usize::from(ss),
                usize::from(se),
                u32::from(al),
                frame.restart_interval,
                &mut AcEmitSink { bw, lut: &tbl.lut },
            )?;
            bw.flush_scan()
        }
    }
}

enum DcEvent {
    Diff(usize, i32),
    Restart(u8),
}

/// Visit every DC differential in an ITU-T T.81 Annex G.1.2.1 first DC scan.
/// Uses arithmetic right shift (`dc >> al`) so subsequent `DcRefine` scans reconstruct the exact
/// two's-complement coefficient via `block[0] |= bit << al`.
fn run_dc_first<F>(frame: &ProgFrame<'_>, al: u32, mut on_event: F) -> ImgResult<()>
where
    F: FnMut(DcEvent) -> ImgResult<()>,
{
    let ri = frame.restart_interval;
    let mut dc_pred = [0i32; 3];
    let mut mcu_idx = 0usize;
    let mut rst_idx = 0u8;

    if frame.mode == ScanMode::Gray {
        for blk in &frame.planes[0].blocks {
            if ri != 0 && mcu_idx != 0 && mcu_idx.is_multiple_of(ri) {
                on_event(DcEvent::Restart(rst_idx))?;
                rst_idx = (rst_idx + 1) & 7;
                dc_pred[0] = 0;
            }
            let cur = i32::from(blk[0]) >> al;
            let diff = cur - dc_pred[0];
            dc_pred[0] = cur;
            on_event(DcEvent::Diff(0, diff))?;
            mcu_idx += 1;
        }
        return Ok(());
    }

    let y_samp = if frame.mode == ScanMode::S420 { 2 } else { 1 };
    let y_plane = &frame.planes[0];
    let cb_plane = &frame.planes[1];
    let cr_plane = &frame.planes[2];
    for my in 0..frame.mcu_rows {
        for mx in 0..frame.mcu_cols {
            if ri != 0 && mcu_idx != 0 && mcu_idx.is_multiple_of(ri) {
                on_event(DcEvent::Restart(rst_idx))?;
                rst_idx = (rst_idx + 1) & 7;
                dc_pred = [0; 3];
            }
            for v in 0..y_samp {
                let by = my * y_samp + v;
                for h in 0..y_samp {
                    let bx = mx * y_samp + h;
                    if bx < y_plane.blocks_x && by < y_plane.blocks_y {
                        let cur = i32::from(y_plane.blocks[by * y_plane.blocks_x + bx][0]) >> al;
                        let diff = cur - dc_pred[0];
                        dc_pred[0] = cur;
                        on_event(DcEvent::Diff(0, diff))?;
                    } else {
                        // ITU-T T.81 A.2.4 dummy edge block: repeat previous DC (`diff = 0`).
                        on_event(DcEvent::Diff(0, 0))?;
                    }
                }
            }
            let cidx = my * frame.mcu_cols + mx;
            let cb_cur = i32::from(cb_plane.blocks[cidx][0]) >> al;
            on_event(DcEvent::Diff(1, cb_cur - dc_pred[1]))?;
            dc_pred[1] = cb_cur;
            let cr_cur = i32::from(cr_plane.blocks[cidx][0]) >> al;
            on_event(DcEvent::Diff(1, cr_cur - dc_pred[2]))?;
            dc_pred[2] = cr_cur;
            mcu_idx += 1;
        }
    }
    Ok(())
}

fn emit_dc_first_scan(
    frame: &ProgFrame<'_>,
    al: u8,
    bw: &mut FastBitWriter<'_, true>,
) -> ImgResult<()> {
    let mut freqs = [[0u64; 256]; 2];
    run_dc_first(frame, u32::from(al), |ev| {
        if let DcEvent::Diff(td, diff) = ev {
            let cat = if diff == 0 {
                0usize
            } else {
                coeff_bits(diff).0 as usize
            };
            freqs[td][cat] += 1;
        }
        Ok(())
    })?;

    let luma_tbl = build_jpeg_huff_table(&freqs[0]);
    let chroma_tbl = if frame.mode == ScanMode::Gray {
        None
    } else {
        Some(build_jpeg_huff_table(&freqs[1]))
    };

    if let Some(ref ct) = chroma_tbl {
        let hdr_len = (DHT_FIXED_BYTES + luma_tbl.nvals) + (DHT_FIXED_BYTES + ct.nvals) + 14;
        let out = bw.reserve_raw(hdr_len)?;
        write_dht(out, 0, 0, &luma_tbl.bits, &luma_tbl.vals[..luma_tbl.nvals]);
        write_dht(out, 0, 1, &ct.bits, &ct.vals[..ct.nvals]);
        write_sos_params(out, &[(1, 0x00), (2, 0x10), (3, 0x10)], 0, 0, 0, al);
    } else {
        let hdr_len = DHT_FIXED_BYTES + luma_tbl.nvals + 10;
        let out = bw.reserve_raw(hdr_len)?;
        write_dht(out, 0, 0, &luma_tbl.bits, &luma_tbl.vals[..luma_tbl.nvals]);
        write_sos_params(out, &[(1, 0x00)], 0, 0, 0, al);
    }

    let luts = [
        &luma_tbl.lut,
        chroma_tbl.as_ref().map_or(&luma_tbl.lut, |t| &t.lut),
    ];
    run_dc_first(frame, u32::from(al), |ev| match ev {
        DcEvent::Restart(rst_idx) => bw.emit_marker(0xD0 | (rst_idx & 7)),
        DcEvent::Diff(td, 0) => {
            let e = luts[td][0];
            bw.write_bits(e & 0xFFFF, e >> 16)
        }
        DcEvent::Diff(td, diff) => {
            let (nbits, val) = coeff_bits(diff);
            let e = luts[td][nbits as usize];
            bw.write_bits(((e & 0xFFFF) << nbits) | val, (e >> 16) + nbits)
        }
    })?;
    bw.flush_scan()
}

fn emit_dc_refine_scan(
    frame: &ProgFrame<'_>,
    ah: u8,
    al: u8,
    bw: &mut FastBitWriter<'_, true>,
) -> ImgResult<()> {
    if frame.mode == ScanMode::Gray {
        let out = bw.reserve_raw(10)?;
        write_sos_params(out, &[(1, 0x00)], 0, 0, ah, al);
    } else {
        let out = bw.reserve_raw(14)?;
        write_sos_params(out, &[(1, 0x00), (2, 0x00), (3, 0x00)], 0, 0, ah, al);
    }

    let ri = frame.restart_interval;
    let al_u32 = u32::from(al);
    let mut mcu_idx = 0usize;
    let mut rst_idx = 0u8;

    if frame.mode == ScanMode::Gray {
        for blk in &frame.planes[0].blocks {
            if ri != 0 && mcu_idx != 0 && mcu_idx.is_multiple_of(ri) {
                bw.emit_marker(0xD0 | (rst_idx & 7))?;
                rst_idx = (rst_idx + 1) & 7;
            }
            bw.write_bits(((blk[0] as u16) >> al_u32) as u32 & 1, 1)?;
            mcu_idx += 1;
        }
    } else {
        let y_samp = if frame.mode == ScanMode::S420 { 2 } else { 1 };
        let y_plane = &frame.planes[0];
        let cb_plane = &frame.planes[1];
        let cr_plane = &frame.planes[2];
        for my in 0..frame.mcu_rows {
            for mx in 0..frame.mcu_cols {
                if ri != 0 && mcu_idx != 0 && mcu_idx.is_multiple_of(ri) {
                    bw.emit_marker(0xD0 | (rst_idx & 7))?;
                    rst_idx = (rst_idx + 1) & 7;
                }
                for v in 0..y_samp {
                    let by = my * y_samp + v;
                    for h in 0..y_samp {
                        let bx = mx * y_samp + h;
                        let bit = if bx < y_plane.blocks_x && by < y_plane.blocks_y {
                            ((y_plane.blocks[by * y_plane.blocks_x + bx][0] as u16) >> al_u32)
                                as u32
                                & 1
                        } else {
                            0
                        };
                        bw.write_bits(bit, 1)?;
                    }
                }
                let cidx = my * frame.mcu_cols + mx;
                bw.write_bits(((cb_plane.blocks[cidx][0] as u16) >> al_u32) as u32 & 1, 1)?;
                bw.write_bits(((cr_plane.blocks[cidx][0] as u16) >> al_u32) as u32 & 1, 1)?;
                mcu_idx += 1;
            }
        }
    }
    bw.flush_scan()
}

/// Non-interleaved progressive AC first scan (`Ah = 0`, ITU-T T.81 Annex G.1.2.2).
/// Uses sign-magnitude point transform (`|c| >> al`) and emits strictly `blocks_x * blocks_y`
/// raster-order blocks (no dummy 4:2:0 MCU padding blocks, per Annex A.2.2).
fn run_ac_first<S: AcSink>(
    plane: &CoeffPlane,
    ss: usize,
    se: usize,
    al: u32,
    ri: usize,
    sink: &mut S,
) -> ImgResult<()> {
    let bmask = band_mask(ss, se);
    let mut eobrun = 0u32;
    let mut rst_idx = 0u8;

    for (idx, (block, &mask)) in plane.blocks.iter().zip(plane.masks.iter()).enumerate() {
        if ri != 0 && idx != 0 && idx.is_multiple_of(ri) {
            if eobrun > 0 {
                emit_eobrun_sym(sink, eobrun)?;
                eobrun = 0;
            }
            sink.emit_restart(rst_idx)?;
            rst_idx = (rst_idx + 1) & 7;
        }

        let mut m = mask & bmask;
        let mut prev_k = ss;
        while m != 0 {
            let k = m.trailing_zeros() as usize;
            m &= m - 1;
            let c = i32::from(block[k]);
            let abs_s = c.unsigned_abs() >> al;
            if abs_s == 0 {
                continue;
            }
            if eobrun > 0 {
                emit_eobrun_sym(sink, eobrun)?;
                eobrun = 0;
            }
            let mut r = k - prev_k;
            while r >= 16 {
                sink.emit_sym(0xF0)?;
                r -= 16;
            }
            let val = if c < 0 { -(abs_s as i32) } else { abs_s as i32 };
            let (nbits, bits) = coeff_bits(val);
            sink.emit_sym_bits(((r as u8) << 4) | (nbits as u8), bits, nbits)?;
            prev_k = k + 1;
        }
        if prev_k <= se {
            eobrun += 1;
            if eobrun == MAX_EOBRUN {
                emit_eobrun_sym(sink, eobrun)?;
                eobrun = 0;
            }
        }
    }
    if eobrun > 0 {
        emit_eobrun_sym(sink, eobrun)?;
    }
    Ok(())
}

/// Non-interleaved progressive AC refinement scan (`Ah = Al + 1`, ITU-T T.81 Annex G.1.2.3).
fn run_ac_refine<S: AcSink, const STORE: bool>(
    plane: &CoeffPlane,
    ss: usize,
    se: usize,
    al: u32,
    ri: usize,
    sink: &mut S,
) -> ImgResult<()> {
    debug_assert_eq!(STORE, S::STORE_BITS);
    let bmask = band_mask(ss, se);
    let mut eobrun = 0u32;
    let mut be = RefineBits::new();
    let mut rst_idx = 0u8;

    for (idx, (block, &mask)) in plane.blocks.iter().zip(plane.masks.iter()).enumerate() {
        if ri != 0 && idx != 0 && idx.is_multiple_of(ri) {
            flush_eobrun_refine::<S, STORE>(sink, &mut eobrun, &mut be)?;
            sink.emit_restart(rst_idx)?;
            rst_idx = (rst_idx + 1) & 7;
        }

        let m = mask & bmask;
        if m == 0 {
            eobrun += 1;
            if eobrun == MAX_EOBRUN {
                flush_eobrun_refine::<S, STORE>(sink, &mut eobrun, &mut be)?;
            }
            continue;
        }

        let mut new_mask = 0u64;
        let mut prev_mask = 0u64;
        let mut t = m;
        while t != 0 {
            let k = t.trailing_zeros() as usize;
            t &= t - 1;
            let abs_s = block[k].unsigned_abs() >> al;
            if abs_s == 1 {
                new_mask |= 1u64 << k;
            } else if abs_s > 1 {
                prev_mask |= 1u64 << k;
            }
        }

        if new_mask == 0 {
            let mut p = prev_mask;
            while p != 0 {
                let k = p.trailing_zeros() as usize;
                p &= p - 1;
                be.push::<STORE>(u32::from((block[k].unsigned_abs() >> al) & 1));
            }
            eobrun += 1;
            if eobrun == MAX_EOBRUN || be.len > REFINE_CAP_BITS - MAX_AC_COEFFS {
                flush_eobrun_refine::<S, STORE>(sink, &mut eobrun, &mut be)?;
            }
            continue;
        }

        // Flush any prior EOBRUN (and its correction bits) before coding this block's symbols.
        flush_eobrun_refine::<S, STORE>(sink, &mut eobrun, &mut be)?;

        let eob_k = 63 - new_mask.leading_zeros() as usize;
        let mut r = 0usize;
        for (k, &coeff) in block.iter().enumerate().take(eob_k + 1).skip(ss) {
            let bit = 1u64 << k;
            if (prev_mask & bit) != 0 {
                be.push::<STORE>(u32::from((coeff.unsigned_abs() >> al) & 1));
            } else if (new_mask & bit) != 0 {
                let sign = u32::from(coeff > 0);
                sink.emit_sym_bits(((r as u8) << 4) | 1, sign, 1)?;
                if be.len > 0 {
                    sink.emit_refine(&be)?;
                    be.clear::<STORE>();
                }
                r = 0;
            } else {
                r += 1;
                if r == 16 {
                    sink.emit_sym(0xF0)?;
                    if be.len > 0 {
                        sink.emit_refine(&be)?;
                        be.clear::<STORE>();
                    }
                    r = 0;
                }
            }
        }

        if eob_k < se {
            let mut tail = prev_mask & !((1u64 << (eob_k + 1)) - 1);
            while tail != 0 {
                let k = tail.trailing_zeros() as usize;
                tail &= tail - 1;
                be.push::<STORE>(u32::from((block[k].unsigned_abs() >> al) & 1));
            }
            eobrun += 1;
            if eobrun == MAX_EOBRUN || be.len > REFINE_CAP_BITS - MAX_AC_COEFFS {
                flush_eobrun_refine::<S, STORE>(sink, &mut eobrun, &mut be)?;
            }
        }
    }

    flush_eobrun_refine::<S, STORE>(sink, &mut eobrun, &mut be)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn verify_huff_table(freqs: &[u64; 256]) {
        let tbl = build_jpeg_huff_table(freqs);
        let sum_bits: usize = tbl.bits.iter().map(|&b| usize::from(b)).sum();
        assert_eq!(sum_bits, tbl.nvals);
        assert!(tbl.nvals >= 1 && tbl.nvals <= 256);
        let mut kraft = 0u32;
        for (i, &c) in tbl.bits.iter().enumerate() {
            kraft += u32::from(c) << (15 - i);
        }
        // Strictly less than 2^16 guarantees the all-ones codeword is never assigned.
        assert!(kraft < (1 << 16), "kraft={kraft}");
        for &sym in &tbl.vals[..tbl.nvals] {
            let e = tbl.lut[usize::from(sym)];
            let len = e >> 16;
            let code = e & 0xFFFF;
            assert!((1..=16).contains(&len));
            assert_ne!(code, (1u32 << len) - 1, "all-ones code for sym {sym}");
        }
        for (sym, &f) in freqs.iter().enumerate() {
            if f > 0 {
                assert!((tbl.lut[sym] >> 16) >= 1, "missing sym {sym}");
            }
        }
    }

    #[test]
    fn huff_table_handles_empty_single_uniform_and_deep_fibonacci() {
        verify_huff_table(&[0u64; 256]);
        let mut single = [0u64; 256];
        single[0xE0] = 42;
        verify_huff_table(&single);
        verify_huff_table(&[1u64; 256]);
        let mut fib = [0u64; 256];
        fib[0] = 1;
        fib[1] = 1;
        for i in 2..60 {
            fib[i] = fib[i - 1] + fib[i - 2];
        }
        verify_huff_table(&fib);
        let mut full_skew = [1u64; 256];
        for (i, slot) in full_skew.iter_mut().enumerate().take(40) {
            *slot = 1u64 << i;
        }
        verify_huff_table(&full_skew);
    }
}
