//! Clean-room ITU-T T.81 baseline sequential DCT (`SOF0`, 8-bit) JPEG encoder (non-`wasm32`)
//! with ITU-T T.871 (JFIF 1.01) `APP0` header, Annex K quantization/Huffman tables, 15-bit
//! fixed-point Q4 YCbCr, FMA-free Arai–Agui–Nakajima (1988) `f32` FDCT, 64-bit SWAR
//! `0xFF`-stuffing Huffman bitwriter, opt-in `libimg-simd` dispatch, and bit-exact
//! `ResourceBudget`-capped parallel MCU-row band encoding.

use std::sync::atomic::{AtomicU64, Ordering};

use libimg_core::{
    BitDepth, BudgetKind, ChannelLayout, ImageSpec, ImgError, ImgResult, Orientation,
    ResourceBudget, SampleType,
};

use super::{
    JPEG_ICC_MAX_CHUNK_BYTES, JPEG_ICC_MAX_TOTAL_BYTES, JPEG_MAX_SEGMENT_PAYLOAD, JpegMetadata,
    ZIGZAG, embed_jpeg_metadata, write_app_segment,
};
use crate::exif::{JPEG_EXIF_PREFIX, strip_exif_prefix};
use crate::gainmap::{GainMap, GainMapImageFormat, parse_iso_21496_1};

/// Maximum dimension representable in an ITU-T T.81 `SOF0`/`SOF2` 16-bit `X`/`Y` field.
pub(super) const JPEG_MAX_DIMENSION: u32 = u16::MAX as u32;

/// Exact non-entropy framing bytes for single-component (`4:0:0`) baseline JPEG:
/// `SOI(2) + APP0(18) + DQT(69) + SOF0(13) + DHT_DC(33) + DHT_AC(183) + SOS(10) + EOI(2)`.
const GRAY_FRAMING_BYTES: u64 = 330;

/// Exact non-entropy framing bytes for three-component (`4:4:4` / `4:2:0`) baseline JPEG:
/// `SOI(2) + APP0(18) + 2*DQT(138) + SOF0(19) + 2*DHT_DC(66) + 2*DHT_AC(366) + SOS(14) + EOI(2)`.
const COLOR_FRAMING_BYTES: u64 = 625;

/// JFIF 1.01 `APP0` payload (no density units, 1:1 aspect ratio, no thumbnail).
pub(super) const JFIF_APP0_PAYLOAD: &[u8; 14] = b"JFIF\0\x01\x01\x00\x00\x01\x00\x01\x00\x00";

/// Minimum total MCUs before dispatching parallel band encoding.
const MIN_PARALLEL_MCUS: usize = 64;

/// Minimum per-band scratch reserve (bytes) required to enable parallel encoding.
const MIN_BAND_RESERVE_BYTES: u64 = 4096;

/// Arai–Agui–Nakajima (1988) 1D output scale factors (matches `libimg_simd::scalar`).
const AAN_SCALE: [f64; 8] = [
    1.0,
    1.387_039_845_322_147_5,
    1.306_562_964_876_376_6,
    1.175_875_602_419_358_8,
    1.0,
    0.785_694_958_387_102_3,
    0.541_196_100_146_197_1,
    0.275_899_379_282_943_1,
];

const AAN_C4: f32 = core::f32::consts::FRAC_1_SQRT_2;
const AAN_C6: f32 = 0.382_683_43;
const AAN_C2_M_C6: f32 = 0.541_196_1;
const AAN_C2_P_C6: f32 = 1.306_563;

/// Maps transposed index `u * 8 + v` to ITU-T T.81 zigzag index `zi` (`ZIGZAG[zi] = v * 8 + u`).
const INV_ZIGZAG_T: [u8; 64] = {
    let mut t = [0u8; 64];
    let mut zi = 0usize;
    while zi < 64 {
        let ri = ZIGZAG[zi];
        let v = ri >> 3;
        let u = ri & 7;
        t[u * 8 + v] = zi as u8;
        zi += 1;
    }
    t
};

/// Chroma subsampling mode for baseline 8-bit JPEG encoding of `Rgb8`/`Rgba8` images.
///
/// `Gray8` inputs are always encoded as single-component `4:0:0` luminance regardless of
/// this setting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum JpegSubsampling {
    /// Full chroma resolution (`4:4:4`: `1x1` Y, `1x1` Cb, `1x1` Cr; `8x8` MCU).
    S444,
    /// Half horizontal and vertical chroma resolution (`4:2:0`: `2x2` Y, `1x1` Cb, `1x1` Cr;
    /// `16x16` MCU).
    #[default]
    S420,
}

/// Options controlling [`encode_jpeg_with_options`] and [`encode_jpeg_with_budget`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct JpegEncodeOptions {
    /// Quantization quality in `1..=100` (default `85`).
    ///
    /// Values outside `1..=100` (`0` or `> 100`) are rejected with
    /// [`ImgError::MalformedContainer`]. `50` emits the exact ITU-T T.81 Annex K.1/K.2
    /// tables; `100` clamps every quantization entry to `1`.
    pub quality: u8,
    /// Chroma subsampling for `Rgb8`/`Rgba8` inputs (default [`JpegSubsampling::S420`]).
    /// `Gray8` inputs always encode as single-component `4:0:0` luminance.
    pub subsampling: JpegSubsampling,
}

impl Default for JpegEncodeOptions {
    fn default() -> Self {
        Self {
            quality: 85,
            subsampling: JpegSubsampling::S420,
        }
    }
}

impl JpegEncodeOptions {
    /// Convert these baseline options into progressive (`SOF2`) [`super::JpegProgressiveOptions`]
    /// with `restart_interval = 0`.
    ///
    /// Available on non-`wasm32` targets only (`#[cfg(not(target_arch = "wasm32"))]`).
    #[must_use]
    pub const fn progressive(self) -> super::JpegProgressiveOptions {
        super::JpegProgressiveOptions {
            quality: self.quality,
            subsampling: self.subsampling,
            restart_interval: 0,
        }
    }
}

/// Opaque per-band output slot populated by [`JpegBandTask`] during [`encode_jpeg_with_bands`].
#[derive(Debug)]
pub struct JpegBandSlot {
    first_blocks: [[i16; 64]; 6],
    first_masks: [u64; 6],
    last_dc: [i32; 3],
    bytes: Vec<u8>,
    tail_acc: u32,
    tail_bits: u32,
    overflowed: bool,
    done: bool,
}

impl Default for JpegBandSlot {
    fn default() -> Self {
        Self {
            first_blocks: [[0i16; 64]; 6],
            first_masks: [0u64; 6],
            last_dc: [0i32; 3],
            bytes: Vec::new(),
            tail_acc: 0,
            tail_bits: 0,
            overflowed: false,
            done: false,
        }
    }
}

/// Fallible per-band worker closure invoked by [`JpegBandExecutor`].
pub type JpegBandTask<'a> = dyn Fn(usize, &mut [JpegBandSlot]) -> ImgResult<()> + Send + Sync + 'a;

/// Caller-supplied parallel band dispatcher for [`encode_jpeg_with_bands`].
pub type JpegBandExecutor<'a> =
    dyn Fn(&mut [&mut [JpegBandSlot]], &JpegBandTask<'_>) -> ImgResult<()> + Sync + 'a;

/// Encode an interleaved 8-bit `Gray`, `Rgb`, or `Rgba` image (alpha dropped) as a baseline
/// ITU-T T.81 (`SOF0`) JPEG using default [`JpegEncodeOptions`] (`quality = 85`, `4:2:0` for
/// color, `4:0:0` for `Gray`) under [`ResourceBudget::default()`].
///
/// Preserves non-empty `spec.color.icc_profile`, `spec.exif`, and non-identity
/// `spec.orientation` via [`embed_jpeg_metadata`] when present.
pub fn encode_jpeg(spec: &ImageSpec, data: &[u8]) -> ImgResult<Vec<u8>> {
    encode_jpeg_with_options(spec, data, JpegEncodeOptions::default())
}

/// Encode an interleaved 8-bit `Gray`, `Rgb`, or `Rgba` image (alpha dropped) as a baseline
/// ITU-T T.81 (`SOF0`) JPEG with explicit [`JpegEncodeOptions`] under
/// [`ResourceBudget::default()`].
pub fn encode_jpeg_with_options(
    spec: &ImageSpec,
    data: &[u8],
    opts: JpegEncodeOptions,
) -> ImgResult<Vec<u8>> {
    encode_jpeg_with_budget(spec, data, opts, None, &ResourceBudget::default())
}

/// Encode an interleaved 8-bit `Gray`, `Rgb`, or `Rgba` image (alpha dropped) as a baseline
/// ITU-T T.81 (`SOF0`) JPEG with explicit [`JpegEncodeOptions`], an optional unmodified JPEG
/// [`GainMap`], and an explicit [`ResourceBudget`].
///
/// - `Gray8` emits single-component `4:0:0` luminance; `Rgb8` and `Rgba8` (alpha channel
///   discarded because baseline JPEG is opaque) emit `4:4:4` or `4:2:0` ITU-T T.871 YCbCr.
/// - Dimensions must satisfy `budget.check_dimensions` and fit in `1..=65535` (`SOF0`).
/// - `opts.quality` must lie in `1..=100` (`0` and `> 100` return
///   [`ImgError::MalformedContainer`]).
/// - MCUs are encoded directly from `data` using fixed stack-resident `8x8` blocks (no
///   full-frame intermediate YCbCr allocation); output buffer initial reservation and every
///   subsequent growth are checked against `budget.check_alloc_bytes`.
/// - When `spec.color.icc_profile`, `spec.exif`, non-identity `spec.orientation`, and
///   `gain_map` are all absent, the encoded buffer is returned in a single pass. Otherwise,
///   metadata is attached via [`embed_jpeg_metadata`] (rejecting non-JPEG `gain_map` payloads
///   with [`ImgError::UnsupportedFeature`]).
pub fn encode_jpeg_with_budget(
    spec: &ImageSpec,
    data: &[u8],
    opts: JpegEncodeOptions,
    gain_map: Option<&GainMap>,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>> {
    encode_jpeg_with_bands(spec, data, opts, gain_map, budget, false, None)
}

/// Encode a baseline ITU-T T.81 (`SOF0`) JPEG like [`encode_jpeg_with_budget`], optionally
/// dispatching YCbCr conversion and AAN `8×8` FDCT/quantization to `libimg-simd` when
/// `simd_enabled` is `true` and `feature = "simd"` is compiled in.
///
/// Output is bit-exact with [`encode_jpeg_with_budget`].
pub fn encode_jpeg_with_simd(
    spec: &ImageSpec,
    data: &[u8],
    opts: JpegEncodeOptions,
    gain_map: Option<&GainMap>,
    budget: &ResourceBudget,
    simd_enabled: bool,
) -> ImgResult<Vec<u8>> {
    encode_jpeg_with_bands(spec, data, opts, gain_map, budget, simd_enabled, None)
}

/// Validated JPEG encoder input dimensions, pixel layout, and optional metadata slices
/// shared between baseline (`SOF0`) and progressive (`SOF2`) encoders.
pub(super) struct ValidatedJpegInput<'a> {
    pub(super) pixels: u64,
    pub(super) width_u16: u16,
    pub(super) height_u16: u16,
    pub(super) in_channels: usize,
    pub(super) mode: ScanMode,
    pub(super) icc: Option<&'a [u8]>,
    pub(super) exif: Option<&'a [u8]>,
    pub(super) orientation: Option<Orientation>,
    pub(super) has_metadata: bool,
}

/// Validate budget, 16-bit frame dimensions, quality, interleaved 8-bit format, input
/// byte length, and optional metadata for `SOF0` (`progressive = false`) or `SOF2`.
pub(super) fn validate_jpeg_encode_input<'a>(
    spec: &'a ImageSpec,
    data: &[u8],
    quality: u8,
    subsampling: JpegSubsampling,
    gain_map: Option<&GainMap>,
    budget: &ResourceBudget,
    progressive: bool,
) -> ImgResult<ValidatedJpegInput<'a>> {
    budget.validate()?;
    let pixels = budget.check_dimensions(spec.width, spec.height)?;
    let (w_msg, h_msg, ovf_ctx) = if progressive {
        (
            "JPEG SOF2 width exceeds 16-bit limit",
            "JPEG SOF2 height exceeds 16-bit limit",
            "jpeg_prog_input_usize",
        )
    } else {
        (
            "JPEG SOF0 width exceeds 16-bit limit",
            "JPEG SOF0 height exceeds 16-bit limit",
            "jpeg_encode_input_usize",
        )
    };
    let width_u16 = u16::try_from(spec.width).map_err(|_| {
        ImgError::malformed_bounds(
            w_msg,
            None,
            u64::from(JPEG_MAX_DIMENSION),
            u64::from(spec.width),
        )
    })?;
    let height_u16 = u16::try_from(spec.height).map_err(|_| {
        ImgError::malformed_bounds(
            h_msg,
            None,
            u64::from(JPEG_MAX_DIMENSION),
            u64::from(spec.height),
        )
    })?;
    if !(1..=100).contains(&quality) {
        return Err(ImgError::malformed_bounds(
            "JPEG quality must be in 1..=100",
            None,
            100,
            u64::from(quality),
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
        .map_err(|_| ImgError::overflow(ovf_ctx, Some(expected_u64), None))?;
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
        match subsampling {
            JpegSubsampling::S444 => ScanMode::S444,
            JpegSubsampling::S420 => ScanMode::S420,
        }
    };

    Ok(ValidatedJpegInput {
        pixels,
        width_u16,
        height_u16,
        in_channels,
        mode,
        icc,
        exif,
        orientation,
        has_metadata,
    })
}

/// Encode a baseline ITU-T T.81 (`SOF0`) JPEG like [`encode_jpeg_with_simd`], optionally
/// dispatching MCU-row bands in parallel through `parallel = Some((max_workers, executor))`.
///
/// Each band encodes its unstuffed Huffman bitstream independently and the caller stitches the
/// first MCU's DC differential per band, producing output **bit-exact** with single-threaded
/// [`encode_jpeg_with_budget`] (no `DRI` restart-marker overhead). Falls back sequentially when
/// `budget` cannot fit the parallel scratch reserve or when fewer than two bands apply; errors
/// returned by `executor` propagate directly.
pub fn encode_jpeg_with_bands(
    spec: &ImageSpec,
    data: &[u8],
    opts: JpegEncodeOptions,
    gain_map: Option<&GainMap>,
    budget: &ResourceBudget,
    simd_enabled: bool,
    parallel: Option<(usize, &JpegBandExecutor<'_>)>,
) -> ImgResult<Vec<u8>> {
    let ValidatedJpegInput {
        pixels,
        width_u16,
        height_u16,
        in_channels,
        mode,
        icc,
        exif,
        orientation,
        has_metadata,
    } = validate_jpeg_encode_input(
        spec,
        data,
        opts.quality,
        opts.subsampling,
        gain_map,
        budget,
        false,
    )?;
    let framing_bytes = if mode == ScanMode::Gray {
        GRAY_FRAMING_BYTES
    } else {
        COLOR_FRAMING_BYTES
    };
    budget.check_alloc_bytes(framing_bytes)?;

    #[cfg(feature = "simd")]
    let use_simd = simd_enabled && libimg_simd::has_hw_jpeg();
    #[cfg(not(feature = "simd"))]
    let use_simd = {
        let _ = simd_enabled;
        false
    };

    let luma_qt = scale_qtable(&ANNEX_K_LUMA_QTABLE, opts.quality);
    let luma = FastCompTables::new(&luma_qt, &LUMA_DC_LUT, &LUMA_AC_LUT);
    let chroma_qt = scale_qtable(&ANNEX_K_CHROMA_QTABLE, opts.quality);
    let chroma = FastCompTables::new(&chroma_qt, &CHROMA_DC_LUT, &CHROMA_AC_LUT);

    let w = usize::from(width_u16);
    let h = usize::from(height_u16);
    let raster = Raster {
        data,
        width: w,
        height: h,
        stride: w * in_channels,
        channels: in_channels,
    };
    let job = ScanJob {
        raster,
        mode,
        luma: &luma,
        chroma: &chroma,
        use_simd,
    };

    let cap_limit = budget
        .max_live_bytes
        .min(budget.max_total_bytes)
        .min(isize::MAX as u64);
    let out_channels = if mode == ScanMode::Gray { 1u64 } else { 3u64 };

    let mut out = if let Some((max_workers, exec)) = parallel
        && let Some(par_out) = try_encode_parallel(
            &job,
            &HeaderSpec {
                width_u16,
                height_u16,
                framing_bytes,
                luma_qt: &luma_qt,
                chroma_qt: &chroma_qt,
            },
            budget,
            cap_limit,
            max_workers,
            exec,
        )? {
        par_out
    } else {
        let est_cap = framing_bytes
            .saturating_add(pixels.saturating_mul(out_channels) / 4)
            .max(framing_bytes + 64)
            .min(cap_limit);
        let init_cap = if budget.check_alloc_bytes(est_cap).is_ok() {
            est_cap
        } else {
            framing_bytes
        };
        let mut buf = alloc_vec_cap(init_cap, budget)?;
        write_headers(
            &mut buf,
            mode,
            &HeaderSpec {
                width_u16,
                height_u16,
                framing_bytes,
                luma_qt: &luma_qt,
                chroma_qt: &chroma_qt,
            },
        );
        let mut bw = FastBitWriter::<true>::new(&mut buf, budget);
        let mut dc_pred = [0i32; 3];
        let (_, mcu_rows) = job.mcu_grid();
        encode_mcu_rows_seq(&job, 0, mcu_rows, &mut dc_pred, &mut bw)?;
        bw.finish_eoi()?;
        buf
    };

    if !has_metadata {
        return Ok(out);
    }
    out.shrink_to_fit();
    embed_jpeg_metadata(
        &out,
        &JpegMetadata {
            icc_profile: icc,
            exif,
            orientation,
            gain_map,
        },
        budget,
    )
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ScanMode {
    Gray,
    S444,
    S420,
}

struct HeaderSpec<'a> {
    width_u16: u16,
    height_u16: u16,
    framing_bytes: u64,
    luma_qt: &'a [u8; 64],
    chroma_qt: &'a [u8; 64],
}

#[derive(Clone, Copy)]
pub(super) struct Raster<'a> {
    pub(super) data: &'a [u8],
    pub(super) width: usize,
    pub(super) height: usize,
    pub(super) stride: usize,
    pub(super) channels: usize,
}

pub(super) struct FastCompTables {
    inv_q_t: [f32; 64],
    #[cfg(feature = "simd")]
    simd_qt: libimg_simd::JpegQuantTable,
    dc_lut: &'static [u32; 256],
    ac_lut: &'static [u32; 256],
}

impl FastCompTables {
    fn new(qt: &[u8; 64], dc_lut: &'static [u32; 256], ac_lut: &'static [u32; 256]) -> Self {
        let mut inv_q_t = [0.0f32; 64];
        for u in 0..8 {
            for v in 0..8 {
                let q = f64::from(qt[v * 8 + u].max(1));
                inv_q_t[u * 8 + v] = (1.0 / (q * AAN_SCALE[u] * AAN_SCALE[v] * 128.0)) as f32;
            }
        }
        Self {
            inv_q_t,
            #[cfg(feature = "simd")]
            simd_qt: libimg_simd::JpegQuantTable::from_qtable(qt),
            dc_lut,
            ac_lut,
        }
    }
}

pub(super) struct ScanJob<'a> {
    pub(super) raster: Raster<'a>,
    pub(super) mode: ScanMode,
    pub(super) luma: &'a FastCompTables,
    pub(super) chroma: &'a FastCompTables,
    pub(super) use_simd: bool,
}

impl ScanJob<'_> {
    #[inline]
    pub(super) fn mcu_grid(&self) -> (usize, usize) {
        let step = if self.mode == ScanMode::S420 { 16 } else { 8 };
        (
            self.raster.width.div_ceil(step),
            self.raster.height.div_ceil(step),
        )
    }

    #[inline]
    fn blocks_per_mcu(&self) -> usize {
        match self.mode {
            ScanMode::Gray => 1,
            ScanMode::S444 => 3,
            ScanMode::S420 => 6,
        }
    }
}

pub(super) fn make_comp_tables(
    quality: u8,
) -> ([u8; 64], FastCompTables, [u8; 64], FastCompTables) {
    let luma_qt = scale_qtable(&ANNEX_K_LUMA_QTABLE, quality);
    let luma = FastCompTables::new(&luma_qt, &LUMA_DC_LUT, &LUMA_AC_LUT);
    let chroma_qt = scale_qtable(&ANNEX_K_CHROMA_QTABLE, quality);
    let chroma = FastCompTables::new(&chroma_qt, &CHROMA_DC_LUT, &CHROMA_AC_LUT);
    (luma_qt, luma, chroma_qt, chroma)
}

pub(super) fn alloc_vec_cap(cap: u64, budget: &ResourceBudget) -> ImgResult<Vec<u8>> {
    let cap_usize = usize::try_from(cap)
        .map_err(|_| ImgError::overflow("jpeg_encode_init_usize", Some(cap), None))?;
    let mut v = Vec::new();
    v.try_reserve_exact(cap_usize).map_err(|_| {
        ImgError::budget_exceeded(BudgetKind::LiveBytes, budget.max_live_bytes, cap)
    })?;
    Ok(v)
}

fn write_headers(out: &mut Vec<u8>, mode: ScanMode, hdr: &HeaderSpec<'_>) {
    out.extend_from_slice(&[0xFF, 0xD8]);
    write_app_segment(out, 0xE0, &[], JFIF_APP0_PAYLOAD);
    if mode == ScanMode::Gray {
        write_dqt(out, 0, hdr.luma_qt);
        write_sof0(out, hdr.width_u16, hdr.height_u16, &[(1, 0x11, 0)]);
        write_dht(out, 0, 0, &ANNEX_K_LUMA_DC_BITS, &ANNEX_K_LUMA_DC_VALS);
        write_dht(out, 1, 0, &ANNEX_K_LUMA_AC_BITS, &ANNEX_K_LUMA_AC_VALS);
        write_sos(out, &[(1, 0x00)]);
    } else {
        let y_hv = if mode == ScanMode::S444 { 0x11 } else { 0x22 };
        write_dqt(out, 0, hdr.luma_qt);
        write_dqt(out, 1, hdr.chroma_qt);
        write_sof0(
            out,
            hdr.width_u16,
            hdr.height_u16,
            &[(1, y_hv, 0), (2, 0x11, 1), (3, 0x11, 1)],
        );
        write_dht(out, 0, 0, &ANNEX_K_LUMA_DC_BITS, &ANNEX_K_LUMA_DC_VALS);
        write_dht(out, 1, 0, &ANNEX_K_LUMA_AC_BITS, &ANNEX_K_LUMA_AC_VALS);
        write_dht(out, 0, 1, &ANNEX_K_CHROMA_DC_BITS, &ANNEX_K_CHROMA_DC_VALS);
        write_dht(out, 1, 1, &ANNEX_K_CHROMA_AC_BITS, &ANNEX_K_CHROMA_AC_VALS);
        write_sos(out, &[(1, 0x00), (2, 0x11), (3, 0x11)]);
    }
    debug_assert_eq!(out.len() as u64, hdr.framing_bytes - 2);
}

fn try_encode_parallel(
    job: &ScanJob<'_>,
    hdr: &HeaderSpec<'_>,
    budget: &ResourceBudget,
    cap_limit: u64,
    max_workers: usize,
    exec: &JpegBandExecutor<'_>,
) -> ImgResult<Option<Vec<u8>>> {
    let (mcu_cols, mcu_rows) = job.mcu_grid();
    let total_mcus = mcu_cols.saturating_mul(mcu_rows);
    if max_workers < 2 || mcu_rows < 2 || total_mcus < MIN_PARALLEL_MCUS {
        return Ok(None);
    }
    // Keep all unstuffed band buffers + slot metadata within half of `cap_limit` so stitching
    // into the final output buffer stays inside `budget.max_live_bytes`.
    let avail = cap_limit.saturating_sub(hdr.framing_bytes);
    let scratch_cap = avail / 2;
    let slot_bytes = core::mem::size_of::<JpegBandSlot>() as u64;
    let per_slot_min = MIN_BAND_RESERVE_BYTES + slot_bytes;
    let max_by_budget = (scratch_cap / per_slot_min) as usize;
    let n_bands = max_workers.min(mcu_rows).min(max_by_budget).min(64);
    if n_bands < 2 {
        return Ok(None);
    }
    let slots_overhead = (n_bands as u64) * slot_bytes;
    if budget.check_alloc_bytes(slots_overhead).is_err() {
        return Ok(None);
    }
    let mut slots: Vec<JpegBandSlot> = Vec::new();
    if slots.try_reserve_exact(n_bands).is_err() {
        return Ok(None);
    }
    slots.resize_with(n_bands, JpegBandSlot::default);

    let shared_used = AtomicU64::new(slots_overhead);
    let rows_per_band = mcu_rows.div_ceil(n_bands);
    let active_bands = mcu_rows.div_ceil(rows_per_band);
    slots.truncate(active_bands);
    if active_bands < 2 {
        return Ok(None);
    }

    let out_ch = if job.mode == ScanMode::Gray {
        1u64
    } else {
        3u64
    };
    let total_est = (job.raster.width as u64)
        .saturating_mul(job.raster.height as u64)
        .saturating_mul(out_ch)
        / 6;
    let band_init = (total_est / active_bands as u64)
        .max(256)
        .min((scratch_cap - slots_overhead) / active_bands as u64);

    let task = |idx: usize, band: &mut [JpegBandSlot]| -> ImgResult<()> {
        if idx >= active_bands {
            return Err(ImgError::malformed_bounds(
                "JpegBandExecutor passed out-of-range band index",
                None,
                active_bands as u64,
                idx as u64,
            ));
        }
        let Some(slot) = band.first_mut() else {
            return Err(ImgError::malformed(
                "JpegBandExecutor passed empty band slot slice",
                None,
            ));
        };
        let r_start = idx * rows_per_band;
        let r_end = (r_start + rows_per_band).min(mcu_rows);
        encode_band(
            job,
            r_start,
            r_end,
            band_init,
            scratch_cap,
            &shared_used,
            slot,
        );
        slot.done = true;
        Ok(())
    };
    {
        let mut refs: Vec<&mut [JpegBandSlot]> = slots.chunks_mut(1).collect();
        exec(&mut refs, &task)?;
    }

    if slots.iter().any(|s| !s.done || s.overflowed) {
        return Ok(None);
    }

    // Reserve output capacity within the remaining budget alongside live band buffers.
    let mut raw_total = 0u64;
    let mut live_band_cap = slots_overhead;
    for s in &slots {
        raw_total = raw_total.saturating_add(s.bytes.len() as u64 + 8);
        live_band_cap = live_band_cap.saturating_add(s.bytes.capacity() as u64);
    }
    let first_mcu_slack = (active_bands as u64) * (job.blocks_per_mcu() as u64) * 512;
    let est_out = hdr
        .framing_bytes
        .saturating_add(raw_total)
        .saturating_add(raw_total / 32)
        .saturating_add(first_mcu_slack);
    let max_out_with_bands = cap_limit.saturating_sub(live_band_cap);
    if max_out_with_bands < hdr.framing_bytes.saturating_add(raw_total) {
        return Ok(None);
    }
    let init_out = est_out.min(max_out_with_bands);
    if budget
        .check_alloc_bytes(init_out.saturating_add(live_band_cap))
        .is_err()
    {
        return Ok(None);
    }
    let mut out = match alloc_vec_cap(init_out, budget) {
        Ok(v) => v,
        Err(_) => return Ok(None),
    };
    write_headers(&mut out, job.mode, hdr);

    let mut dc_pred = [0i32; 3];
    let mut acc = 0u64;
    let mut bits = 0u32;
    for slot in &mut slots {
        let stitch_limit = cap_limit.saturating_sub(live_band_cap);
        let mut stitch_budget = budget.clone();
        stitch_budget.max_live_bytes = stitch_budget.max_live_bytes.min(stitch_limit);
        let step = {
            let mut bw = FastBitWriter::<true> {
                out: &mut out,
                budget: &stitch_budget,
                acc,
                bits,
            };
            let r = (|| -> ImgResult<()> {
                emit_mcu_blocks(
                    job,
                    &slot.first_blocks,
                    &slot.first_masks,
                    &mut dc_pred,
                    &mut bw,
                )?;
                let (words, rem) = slot.bytes.as_chunks::<4>();
                for &w in words {
                    bw.write_bits(u32::from_be_bytes(w), 32)?;
                }
                for &b in rem {
                    bw.write_bits(u32::from(b), 8)?;
                }
                if slot.tail_bits > 0 {
                    bw.write_bits(slot.tail_acc, slot.tail_bits)?;
                }
                Ok(())
            })();
            acc = bw.acc;
            bits = bw.bits;
            r
        };
        if step.is_err() {
            // Reclaim parallel scratch and let sequential mode enforce the exact byte budget.
            return Ok(None);
        }
        dc_pred = slot.last_dc;
        let freed = slot.bytes.capacity() as u64;
        slot.bytes = Vec::new();
        live_band_cap = live_band_cap.saturating_sub(freed);
    }
    drop(slots);
    let mut bw = FastBitWriter::<true> {
        out: &mut out,
        budget,
        acc,
        bits,
    };
    bw.finish_eoi()?;
    Ok(Some(out))
}

fn try_reserve_shared(used: &AtomicU64, cap: u64, delta: u64) -> bool {
    let mut cur = used.load(Ordering::Relaxed);
    loop {
        let Some(next) = cur.checked_add(delta) else {
            return false;
        };
        if next > cap {
            return false;
        }
        match used.compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return true,
            Err(actual) => cur = actual,
        }
    }
}

/// Unstuffed 64-bit bitwriter backed by the shared parallel scratch budget.
struct BandBitWriter<'a> {
    out: &'a mut Vec<u8>,
    used: &'a AtomicU64,
    cap: u64,
    acc: u64,
    bits: u32,
}

impl<'a> BandBitWriter<'a> {
    fn new(out: &'a mut Vec<u8>, used: &'a AtomicU64, cap: u64, init: u64) -> Self {
        if init > 0 && try_reserve_shared(used, cap, init) {
            let ok = usize::try_from(init)
                .ok()
                .is_some_and(|n| out.try_reserve_exact(n).is_ok());
            if !ok {
                used.fetch_sub(init, Ordering::Relaxed);
            }
        }
        Self {
            out,
            used,
            cap,
            acc: 0,
            bits: 0,
        }
    }

    #[cold]
    fn grow_and_push(&mut self, bytes: &[u8]) -> Result<(), ()> {
        let need = self.out.len().checked_add(bytes.len()).ok_or(())?;
        let old_cap = self.out.capacity();
        let min_add = (need - old_cap) as u64;
        let grow_to = old_cap.max(512).saturating_mul(2).max(need);
        let pref_add = (grow_to - old_cap) as u64;
        let (target, charged) = if try_reserve_shared(self.used, self.cap, pref_add) {
            (grow_to, pref_add)
        } else if try_reserve_shared(self.used, self.cap, min_add) {
            (need, min_add)
        } else {
            return Err(());
        };
        if self.out.try_reserve_exact(target - self.out.len()).is_err() {
            self.used.fetch_sub(charged, Ordering::Relaxed);
            return Err(());
        }
        self.out.extend_from_slice(bytes);
        Ok(())
    }

    #[inline(always)]
    fn emit_u32(&mut self, word: u32) -> Result<(), ()> {
        let be = word.to_be_bytes();
        if self.out.len() + 4 <= self.out.capacity() {
            self.out.extend_from_slice(&be);
            Ok(())
        } else {
            self.grow_and_push(&be)
        }
    }

    fn finish_tail(mut self) -> Result<(u32, u32), ()> {
        while self.bits >= 8 {
            self.bits -= 8;
            let b = (self.acc >> self.bits) as u8;
            if self.out.len() < self.out.capacity() {
                self.out.push(b);
            } else {
                self.grow_and_push(&[b])?;
            }
        }
        let mask = if self.bits == 0 {
            0
        } else {
            (1u32 << self.bits) - 1
        };
        Ok(((self.acc as u32) & mask, self.bits))
    }
}

trait BitSink {
    type Err;
    fn state(&self) -> (u64, u32);
    fn set_state(&mut self, acc: u64, bits: u32);
    fn emit_word(&mut self, word: u32) -> Result<(), Self::Err>;
}

impl BitSink for BandBitWriter<'_> {
    type Err = ();
    #[inline(always)]
    fn state(&self) -> (u64, u32) {
        (self.acc, self.bits)
    }
    #[inline(always)]
    fn set_state(&mut self, acc: u64, bits: u32) {
        self.acc = acc;
        self.bits = bits;
    }
    #[inline(always)]
    fn emit_word(&mut self, word: u32) -> Result<(), ()> {
        self.emit_u32(word)
    }
}

impl<const STUFF: bool> BitSink for FastBitWriter<'_, STUFF> {
    type Err = ImgError;
    #[inline(always)]
    fn state(&self) -> (u64, u32) {
        (self.acc, self.bits)
    }
    #[inline(always)]
    fn set_state(&mut self, acc: u64, bits: u32) {
        self.acc = acc;
        self.bits = bits;
    }
    #[inline(always)]
    fn emit_word(&mut self, word: u32) -> ImgResult<()> {
        self.emit_u32(word)
    }
}

pub(super) struct McuScratch {
    y: [[i16; 64]; 4],
    cb: [i16; 64],
    cr: [i16; 64],
}

impl McuScratch {
    pub(super) const fn new() -> Self {
        Self {
            y: [[0; 64]; 4],
            cb: [0; 64],
            cr: [0; 64],
        }
    }
}

fn encode_band(
    job: &ScanJob<'_>,
    r_start: usize,
    r_end: usize,
    init_cap: u64,
    scratch_cap: u64,
    shared_used: &AtomicU64,
    slot: &mut JpegBandSlot,
) {
    let (mcu_cols, _) = job.mcu_grid();
    let mut scratch = McuScratch::new();
    quantize_mcu(
        job,
        0,
        r_start,
        &mut scratch,
        &mut slot.first_blocks,
        &mut slot.first_masks,
    );
    let mut dc_pred = match job.mode {
        ScanMode::Gray => [i32::from(slot.first_blocks[0][0]), 0, 0],
        ScanMode::S444 => [
            i32::from(slot.first_blocks[0][0]),
            i32::from(slot.first_blocks[1][0]),
            i32::from(slot.first_blocks[2][0]),
        ],
        ScanMode::S420 => [
            i32::from(slot.first_blocks[3][0]),
            i32::from(slot.first_blocks[4][0]),
            i32::from(slot.first_blocks[5][0]),
        ],
    };
    let mut bw = BandBitWriter::new(&mut slot.bytes, shared_used, scratch_cap, init_cap);
    let mut blocks = [[0i16; 64]; 6];
    let mut masks = [0u64; 6];
    for my in r_start..r_end {
        let mx_start = usize::from(my == r_start);
        for mx in mx_start..mcu_cols {
            quantize_mcu(job, mx, my, &mut scratch, &mut blocks, &mut masks);
            if emit_mcu_blocks(job, &blocks, &masks, &mut dc_pred, &mut bw).is_err() {
                slot.overflowed = true;
                return;
            }
        }
    }
    match bw.finish_tail() {
        Ok((tacc, tbits)) => {
            slot.tail_acc = tacc;
            slot.tail_bits = tbits;
            slot.last_dc = dc_pred;
        }
        Err(()) => slot.overflowed = true,
    }
}

fn encode_mcu_rows_seq<S: BitSink>(
    job: &ScanJob<'_>,
    r_start: usize,
    r_end: usize,
    dc_pred: &mut [i32; 3],
    bw: &mut S,
) -> Result<(), S::Err> {
    let (mcu_cols, _) = job.mcu_grid();
    let mut scratch = McuScratch::new();
    let mut blocks = [[0i16; 64]; 6];
    let mut masks = [0u64; 6];
    for my in r_start..r_end {
        for mx in 0..mcu_cols {
            quantize_mcu(job, mx, my, &mut scratch, &mut blocks, &mut masks);
            emit_mcu_blocks(job, &blocks, &masks, dc_pred, bw)?;
        }
    }
    Ok(())
}

#[inline(always)]
fn emit_mcu_blocks<S: BitSink>(
    job: &ScanJob<'_>,
    blocks: &[[i16; 64]; 6],
    masks: &[u64; 6],
    dc_pred: &mut [i32; 3],
    bw: &mut S,
) -> Result<(), S::Err> {
    match job.mode {
        ScanMode::Gray => {
            encode_block_huff(bw, &blocks[0], masks[0], job.luma, &mut dc_pred[0])?;
        }
        ScanMode::S444 => {
            encode_block_huff(bw, &blocks[0], masks[0], job.luma, &mut dc_pred[0])?;
            encode_block_huff(bw, &blocks[1], masks[1], job.chroma, &mut dc_pred[1])?;
            encode_block_huff(bw, &blocks[2], masks[2], job.chroma, &mut dc_pred[2])?;
        }
        ScanMode::S420 => {
            encode_block_huff(bw, &blocks[0], masks[0], job.luma, &mut dc_pred[0])?;
            encode_block_huff(bw, &blocks[1], masks[1], job.luma, &mut dc_pred[0])?;
            encode_block_huff(bw, &blocks[2], masks[2], job.luma, &mut dc_pred[0])?;
            encode_block_huff(bw, &blocks[3], masks[3], job.luma, &mut dc_pred[0])?;
            encode_block_huff(bw, &blocks[4], masks[4], job.chroma, &mut dc_pred[1])?;
            encode_block_huff(bw, &blocks[5], masks[5], job.chroma, &mut dc_pred[2])?;
        }
    }
    Ok(())
}

#[inline(always)]
pub(super) fn quantize_mcu(
    job: &ScanJob<'_>,
    mx: usize,
    my: usize,
    scratch: &mut McuScratch,
    out: &mut [[i16; 64]; 6],
    masks: &mut [u64; 6],
) {
    let r = job.raster;
    match job.mode {
        ScanMode::Gray => {
            let bx = mx * 8;
            let by = my * 8;
            let y = &mut scratch.y[0];
            if bx + 8 <= r.width && by + 8 <= r.height {
                for py in 0..8 {
                    let row = &r.data[(by + py) * r.width + bx..(by + py) * r.width + bx + 8];
                    let dst = &mut y[py * 8..py * 8 + 8];
                    for (d, &s) in dst.iter_mut().zip(row.iter()) {
                        *d = (i16::from(s) - 128) << 4;
                    }
                }
            } else {
                for py in 0..8 {
                    let sy = (by + py).min(r.height - 1);
                    let row = &r.data[sy * r.width..sy * r.width + r.width];
                    for px in 0..8 {
                        let sx = (bx + px).min(r.width - 1);
                        y[py * 8 + px] = (i16::from(row[sx]) - 128) << 4;
                    }
                }
            }
            masks[0] = fdct_quant(y, job.luma, job.use_simd, &mut out[0]);
        }
        ScanMode::S444 => {
            let bx = mx * 8;
            let by = my * 8;
            if bx + 8 <= r.width && by + 8 <= r.height {
                let off = by * r.stride + bx * r.channels;
                rgb_to_ycbcr_444(
                    &r.data[off..],
                    r.stride,
                    r.channels,
                    job.use_simd,
                    &mut scratch.y[0],
                    &mut scratch.cb,
                    &mut scratch.cr,
                );
            } else {
                let mut pad = [0u8; 8 * 8 * 3];
                fill_padded_rgb::<8>(r, bx, by, &mut pad);
                rgb_to_ycbcr_444(
                    &pad,
                    24,
                    3,
                    job.use_simd,
                    &mut scratch.y[0],
                    &mut scratch.cb,
                    &mut scratch.cr,
                );
            }
            masks[0] = fdct_quant(&scratch.y[0], job.luma, job.use_simd, &mut out[0]);
            masks[1] = fdct_quant(&scratch.cb, job.chroma, job.use_simd, &mut out[1]);
            masks[2] = fdct_quant(&scratch.cr, job.chroma, job.use_simd, &mut out[2]);
        }
        ScanMode::S420 => {
            let bx = mx * 16;
            let by = my * 16;
            if bx + 16 <= r.width && by + 16 <= r.height {
                let off = by * r.stride + bx * r.channels;
                rgb_to_ycbcr_420(
                    &r.data[off..],
                    r.stride,
                    r.channels,
                    job.use_simd,
                    &mut scratch.y,
                    &mut scratch.cb,
                    &mut scratch.cr,
                );
            } else {
                let mut pad = [0u8; 16 * 16 * 3];
                fill_padded_rgb::<16>(r, bx, by, &mut pad);
                rgb_to_ycbcr_420(
                    &pad,
                    48,
                    3,
                    job.use_simd,
                    &mut scratch.y,
                    &mut scratch.cb,
                    &mut scratch.cr,
                );
            }
            for k in 0..4 {
                masks[k] = fdct_quant(&scratch.y[k], job.luma, job.use_simd, &mut out[k]);
            }
            masks[4] = fdct_quant(&scratch.cb, job.chroma, job.use_simd, &mut out[4]);
            masks[5] = fdct_quant(&scratch.cr, job.chroma, job.use_simd, &mut out[5]);
        }
    }
}

#[cold]
fn fill_padded_rgb<const N: usize>(r: Raster<'_>, bx: usize, by: usize, dst: &mut [u8]) {
    for py in 0..N {
        let sy = (by + py).min(r.height - 1);
        let row = &r.data[sy * r.stride..sy * r.stride + r.stride];
        let drow = &mut dst[py * N * 3..(py + 1) * N * 3];
        for px in 0..N {
            let sx = (bx + px).min(r.width - 1);
            let so = sx * r.channels;
            let doff = px * 3;
            drow[doff] = row[so];
            drow[doff + 1] = row[so + 1];
            drow[doff + 2] = row[so + 2];
        }
    }
}

#[inline(always)]
fn y_q4(r: i32, g: i32, b: i32) -> i16 {
    (((9_798 * r + 19_235 * g + 3_735 * b + 1_024) >> 11) - 2_048) as i16
}

#[inline(always)]
fn rgb_to_ycbcr_444(
    src: &[u8],
    stride: usize,
    channels: usize,
    use_simd: bool,
    y: &mut [i16; 64],
    cb: &mut [i16; 64],
    cr: &mut [i16; 64],
) {
    #[cfg(feature = "simd")]
    if use_simd {
        libimg_simd::jpeg_rgb_to_ycbcr_444_8x8(src, stride, channels, y, cb, cr);
        return;
    }
    let _ = use_simd;
    for py in 0..8 {
        let row = &src[py * stride..py * stride + 8 * channels];
        for px in 0..8 {
            let off = px * channels;
            let r = i32::from(row[off]);
            let g = i32::from(row[off + 1]);
            let b = i32::from(row[off + 2]);
            let idx = py * 8 + px;
            y[idx] = y_q4(r, g, b);
            cb[idx] = ((-5_529 * r - 10_855 * g + 16_384 * b + 1_024) >> 11) as i16;
            cr[idx] = ((16_384 * r - 13_720 * g - 2_664 * b + 1_024) >> 11) as i16;
        }
    }
}

#[inline(always)]
fn rgb_to_ycbcr_420(
    src: &[u8],
    stride: usize,
    channels: usize,
    use_simd: bool,
    y: &mut [[i16; 64]; 4],
    cb: &mut [i16; 64],
    cr: &mut [i16; 64],
) {
    #[cfg(feature = "simd")]
    if use_simd {
        libimg_simd::jpeg_rgb_to_ycbcr_420_16x16(src, stride, channels, y, cb, cr);
        return;
    }
    let _ = use_simd;
    for cy in 0..8 {
        let r0 = &src[(cy * 2) * stride..(cy * 2) * stride + 16 * channels];
        let r1 = &src[(cy * 2 + 1) * stride..(cy * 2 + 1) * stride + 16 * channels];
        let by = cy >> 2;
        let ly = (cy & 3) * 2;
        for cx in 0..8 {
            let o0 = (cx * 2) * channels;
            let o1 = o0 + channels;
            let (r00, g00, b00) = (
                i32::from(r0[o0]),
                i32::from(r0[o0 + 1]),
                i32::from(r0[o0 + 2]),
            );
            let (r01, g01, b01) = (
                i32::from(r0[o1]),
                i32::from(r0[o1 + 1]),
                i32::from(r0[o1 + 2]),
            );
            let (r10, g10, b10) = (
                i32::from(r1[o0]),
                i32::from(r1[o0 + 1]),
                i32::from(r1[o0 + 2]),
            );
            let (r11, g11, b11) = (
                i32::from(r1[o1]),
                i32::from(r1[o1 + 1]),
                i32::from(r1[o1 + 2]),
            );
            let bx = cx >> 2;
            let lx = (cx & 3) * 2;
            let blk = &mut y[by * 2 + bx];
            blk[ly * 8 + lx] = y_q4(r00, g00, b00);
            blk[ly * 8 + lx + 1] = y_q4(r01, g01, b01);
            blk[(ly + 1) * 8 + lx] = y_q4(r10, g10, b10);
            blk[(ly + 1) * 8 + lx + 1] = y_q4(r11, g11, b11);
            let rs = r00 + r01 + r10 + r11;
            let gs = g00 + g01 + g10 + g11;
            let bs = b00 + b01 + b10 + b11;
            cb[cy * 8 + cx] = ((-5_529 * rs - 10_855 * gs + 16_384 * bs + 4_096) >> 13) as i16;
            cr[cy * 8 + cx] = ((16_384 * rs - 13_720 * gs - 2_664 * bs + 4_096) >> 13) as i16;
        }
    }
}

#[inline(always)]
fn aan_1d_f32(x: [f32; 8]) -> [f32; 8] {
    let t0 = x[0] + x[7];
    let t7 = x[0] - x[7];
    let t1 = x[1] + x[6];
    let t6 = x[1] - x[6];
    let t2 = x[2] + x[5];
    let t5 = x[2] - x[5];
    let t3 = x[3] + x[4];
    let t4 = x[3] - x[4];

    let t10 = t0 + t3;
    let t13 = t0 - t3;
    let t11 = t1 + t2;
    let t12 = t1 - t2;
    let y0 = t10 + t11;
    let y4 = t10 - t11;
    let z1 = (t12 + t13) * AAN_C4;
    let y2 = t13 + z1;
    let y6 = t13 - z1;

    let t10o = t4 + t5;
    let t11o = t5 + t6;
    let t12o = t6 + t7;
    let z5 = (t10o - t12o) * AAN_C6;
    let z2 = AAN_C2_M_C6 * t10o + z5;
    let z4 = AAN_C2_P_C6 * t12o + z5;
    let z3 = t11o * AAN_C4;
    let z11 = t7 + z3;
    let z13 = t7 - z3;
    [y0, z11 + z4, y2, z13 - z2, y4, z13 + z2, y6, z11 - z4]
}

#[inline(always)]
fn fdct_quant(
    block: &[i16; 64],
    tables: &FastCompTables,
    use_simd: bool,
    out_zz: &mut [i16; 64],
) -> u64 {
    #[cfg(feature = "simd")]
    if use_simd {
        return libimg_simd::jpeg_fdct_quant_8x8(block, &tables.simd_qt, out_zz);
    }
    let _ = use_simd;
    let mut col = [[0.0f32; 8]; 8];
    for x in 0..8 {
        let c = aan_1d_f32([
            f32::from(block[x]),
            f32::from(block[8 + x]),
            f32::from(block[16 + x]),
            f32::from(block[24 + x]),
            f32::from(block[32 + x]),
            f32::from(block[40 + x]),
            f32::from(block[48 + x]),
            f32::from(block[56 + x]),
        ]);
        for v in 0..8 {
            col[v][x] = c[v];
        }
    }
    // IEEE-754 exact round-ties-to-even for `|x| < 2^22` (`|val * inv_q_t| <= 16_400` for all
    // `i16` inputs): `1.5 * 2^23` puts the sum in `[2^23, 2^24)` where `1 ULP == 1.0`, avoiding
    // a `libm` `roundevenf` call on SSE2-baseline `x86_64` while staying bit-exact with
    // `f32::round_ties_even`, `_mm256_cvtps_epi32`, and `vcvtnq_s32_f32`.
    const ROUND_MAGIC: f32 = 12_582_912.0;
    const ROUND_MAGIC_BITS: i32 = ROUND_MAGIC.to_bits() as i32;
    let mut mask = 0u64;
    for (v, row) in col.iter().enumerate() {
        let r = aan_1d_f32(*row);
        for (u, &val) in r.iter().enumerate() {
            let ti = u * 8 + v;
            let scaled = val * tables.inv_q_t[ti];
            let qv = ((scaled + ROUND_MAGIC).to_bits() as i32) - ROUND_MAGIC_BITS;
            let lo = if ti == 0 { -1024 } else { -1023 };
            let clamped = qv.clamp(lo, 1023) as i16;
            let zi = usize::from(INV_ZIGZAG_T[ti]);
            out_zz[zi] = clamped;
            if clamped != 0 {
                mask |= 1u64 << zi;
            }
        }
    }
    mask
}

#[inline(always)]
pub(super) fn coeff_bits(v: i32) -> (u32, u32) {
    debug_assert!(v != 0 && (-2047..=2047).contains(&v));
    let sign = v >> 31;
    let abs = ((v ^ sign) - sign) as u32;
    let len = 32 - abs.leading_zeros();
    let val = ((v + sign) as u32) & ((1u32 << len) - 1);
    (len, val)
}

#[inline(always)]
fn encode_block_huff<S: BitSink>(
    bw: &mut S,
    zz: &[i16; 64],
    nz_mask: u64,
    tables: &FastCompTables,
    dc_pred: &mut i32,
) -> Result<(), S::Err> {
    let (mut acc, mut bits) = bw.state();
    macro_rules! put {
        ($code:expr, $len:expr) => {{
            let l: u32 = $len;
            acc = (acc << l) | u64::from($code);
            bits += l;
            if bits >= 32 {
                bits -= 32;
                bw.emit_word((acc >> bits) as u32)?;
            }
        }};
    }

    // DC differential coding (ITU-T T.81 F.1.2.1).
    let dc = i32::from(zz[0]);
    let diff = (dc - *dc_pred).clamp(-2047, 2047);
    *dc_pred = dc;
    if diff == 0 {
        let entry = tables.dc_lut[0];
        put!(entry & 0xFFFF, entry >> 16);
    } else {
        let (len, val) = coeff_bits(diff);
        let entry = tables.dc_lut[len as usize];
        let hcode = entry & 0xFFFF;
        let hlen = entry >> 16;
        put!((hcode << len) | val, hlen + len);
    }

    // AC run-length coding (ITU-T T.81 F.1.2.2) driven by the zigzag nonzero bitmask.
    let mut mask = nz_mask & !1;
    let mut prev = 0u32;
    let zrl = tables.ac_lut[0xF0];
    while mask != 0 {
        let idx = mask.trailing_zeros();
        mask &= mask - 1;
        let mut run = idx - prev - 1;
        prev = idx;
        while run >= 16 {
            put!(zrl & 0xFFFF, zrl >> 16);
            run -= 16;
        }
        let (len, val) = coeff_bits(i32::from(zz[idx as usize]));
        let sym = ((run << 4) | len) as usize;
        let entry = tables.ac_lut[sym];
        let hcode = entry & 0xFFFF;
        let hlen = entry >> 16;
        put!((hcode << len) | val, hlen + len);
    }
    if prev != 63 {
        let eob = tables.ac_lut[0x00];
        put!(eob & 0xFFFF, eob >> 16);
    }
    bw.set_state(acc, bits);
    Ok(())
}

pub(super) struct FastBitWriter<'a, const STUFF: bool> {
    out: &'a mut Vec<u8>,
    budget: &'a ResourceBudget,
    acc: u64,
    bits: u32,
}

impl<'a, const STUFF: bool> FastBitWriter<'a, STUFF> {
    pub(super) fn new(out: &'a mut Vec<u8>, budget: &'a ResourceBudget) -> Self {
        Self {
            out,
            budget,
            acc: 0,
            bits: 0,
        }
    }

    #[cold]
    fn grow(&mut self, additional: usize) -> ImgResult<()> {
        let required = (self.out.len() as u64)
            .checked_add(additional as u64)
            .ok_or_else(|| ImgError::overflow("jpeg_encode_output_bytes", None, None))?;
        self.budget.check_alloc_bytes(required)?;
        let max_vec = isize::MAX as u64;
        if required > max_vec {
            return Err(ImgError::overflow(
                "jpeg_encode_output_capacity",
                Some(required),
                None,
            ));
        }
        let cap_limit = self
            .budget
            .max_live_bytes
            .min(self.budget.max_total_bytes)
            .min(max_vec);
        let doubled = (self.out.capacity().max(64) as u64)
            .saturating_mul(2)
            .max(required)
            .min(cap_limit);
        let target = if self.budget.check_alloc_bytes(doubled).is_ok() {
            doubled
        } else {
            required
        };
        let target_usize = usize::try_from(target)
            .map_err(|_| ImgError::overflow("jpeg_encode_output_usize", Some(target), None))?;
        self.out
            .try_reserve_exact(target_usize - self.out.len())
            .map_err(|_| {
                ImgError::budget_exceeded(BudgetKind::LiveBytes, self.budget.max_live_bytes, target)
            })?;
        Ok(())
    }

    #[inline]
    fn push_raw_byte(&mut self, byte: u8) -> ImgResult<()> {
        if self.out.len() == self.out.capacity() {
            self.grow(1)?;
        }
        self.out.push(byte);
        Ok(())
    }

    #[cold]
    fn emit_u32_slow(&mut self, word: u32) -> ImgResult<()> {
        for b in word.to_be_bytes() {
            self.push_raw_byte(b)?;
            if STUFF && b == 0xFF {
                self.push_raw_byte(0x00)?;
            }
        }
        Ok(())
    }

    #[inline(always)]
    fn emit_u32(&mut self, word: u32) -> ImgResult<()> {
        let has_ff = if STUFF {
            let inv = !word;
            (inv.wrapping_sub(0x0101_0101) & word & 0x8080_8080) != 0
        } else {
            false
        };
        if !has_ff && self.out.len() + 4 <= self.out.capacity() {
            self.out.extend_from_slice(&word.to_be_bytes());
            return Ok(());
        }
        self.emit_u32_slow(word)
    }

    #[inline(always)]
    pub(super) fn write_bits(&mut self, code: u32, len: u32) -> ImgResult<()> {
        debug_assert!((1..=32).contains(&len));
        self.acc = (self.acc << len) | u64::from(code);
        self.bits += len;
        if self.bits >= 32 {
            self.bits -= 32;
            self.emit_u32((self.acc >> self.bits) as u32)?;
        }
        Ok(())
    }

    /// Flush remaining buffered bytes and pad any trailing partial byte with `1`-bits
    /// (ITU-T T.81 F.1.2.3, stuffing `0xFF` -> `0xFF 0x00`).
    pub(super) fn flush_scan(&mut self) -> ImgResult<()> {
        let rem = self.bits & 7;
        if rem != 0 {
            let pad = 8 - rem;
            self.acc = (self.acc << pad) | ((1u64 << pad) - 1);
            self.bits += pad;
        }
        while self.bits >= 8 {
            self.bits -= 8;
            let b = (self.acc >> self.bits) as u8;
            self.push_raw_byte(b)?;
            if STUFF && b == 0xFF {
                self.push_raw_byte(0x00)?;
            }
        }
        self.acc = 0;
        Ok(())
    }

    /// Flush the current entropy segment and emit an unstuffed marker `0xFF, marker`.
    pub(super) fn emit_marker(&mut self, marker: u8) -> ImgResult<()> {
        self.flush_scan()?;
        self.push_raw_byte(0xFF)?;
        self.push_raw_byte(marker)
    }

    /// Reserve `additional` raw bytes under `self.budget` (caller must have `bits == 0`).
    pub(super) fn reserve_raw(&mut self, additional: usize) -> ImgResult<&mut Vec<u8>> {
        debug_assert_eq!(self.bits, 0);
        if self.out.capacity() - self.out.len() < additional {
            self.grow(additional)?;
        }
        Ok(self.out)
    }

    /// Flush remaining buffered bytes, pad any trailing partial byte with `1`-bits
    /// (ITU-T T.81 F.1.2.3, stuffing `0xFF` -> `0xFF 0x00`), and append `EOI` (`0xFF 0xD9`).
    fn finish_eoi(&mut self) -> ImgResult<()> {
        self.emit_marker(0xD9)
    }
}

pub(super) fn precheck_metadata(
    icc: Option<&[u8]>,
    exif: Option<&[u8]>,
    has_exif: bool,
    gain_map: Option<&GainMap>,
    budget: &ResourceBudget,
) -> ImgResult<()> {
    let mut pre_meta = 0u64;
    if let Some(icc_bytes) = icc {
        if icc_bytes.len() > JPEG_ICC_MAX_TOTAL_BYTES {
            return Err(ImgError::malformed_bounds(
                "ICC profile exceeds JPEG 255-chunk APP2 limit",
                None,
                JPEG_ICC_MAX_TOTAL_BYTES as u64,
                icc_bytes.len() as u64,
            ));
        }
        let chunks = icc_bytes.len().div_ceil(JPEG_ICC_MAX_CHUNK_BYTES);
        pre_meta = pre_meta
            .checked_add((icc_bytes.len() + chunks * 14) as u64)
            .ok_or_else(|| ImgError::overflow("jpeg_encode_icc_bytes", None, None))?;
    }
    if let Some(exif_bytes) = exif {
        budget.check_metadata_bytes(exif_bytes.len() as u64)?;
        let stripped = strip_exif_prefix(exif_bytes);
        let max_exif = JPEG_MAX_SEGMENT_PAYLOAD - JPEG_EXIF_PREFIX.len();
        if stripped.len() > max_exif {
            return Err(ImgError::malformed_bounds(
                "EXIF payload exceeds single JPEG APP1 segment limit",
                None,
                max_exif as u64,
                stripped.len() as u64,
            ));
        }
        pre_meta = pre_meta
            .checked_add(stripped.len() as u64)
            .ok_or_else(|| ImgError::overflow("jpeg_encode_exif_bytes", None, None))?;
    } else if has_exif {
        pre_meta = pre_meta
            .checked_add((26 + JPEG_EXIF_PREFIX.len()) as u64)
            .ok_or_else(|| ImgError::overflow("jpeg_encode_exif_bytes", None, None))?;
    }
    if let Some(gm) = gain_map {
        if gm.image_format != GainMapImageFormat::Jpeg {
            return Err(ImgError::unsupported(
                format!(
                    "cannot embed {:?} gain-map bitstream into a JPEG container",
                    gm.image_format
                ),
                None,
            ));
        }
        budget.check_chunk_bytes(gm.image_data.len() as u64)?;
        if let Some(ref iso) = gm.iso_21496 {
            let _ = parse_iso_21496_1(iso)?;
        }
    }
    budget.check_metadata_bytes(pre_meta)
}

pub(super) fn write_dqt(out: &mut Vec<u8>, dest: u8, qt: &[u8; 64]) {
    out.extend_from_slice(&[0xFF, 0xDB, 0x00, 67, dest]);
    for &ri in &ZIGZAG {
        out.push(qt[ri]);
    }
}

pub(super) fn write_sof(
    out: &mut Vec<u8>,
    marker: u8,
    width: u16,
    height: u16,
    comps: &[(u8, u8, u8)],
) {
    let seg_len = (8 + 3 * comps.len()) as u16;
    out.extend_from_slice(&[0xFF, marker]);
    out.extend_from_slice(&seg_len.to_be_bytes());
    out.push(8);
    out.extend_from_slice(&height.to_be_bytes());
    out.extend_from_slice(&width.to_be_bytes());
    out.push(comps.len() as u8);
    for &(id, hv, tq) in comps {
        out.extend_from_slice(&[id, hv, tq]);
    }
}

fn write_sof0(out: &mut Vec<u8>, width: u16, height: u16, comps: &[(u8, u8, u8)]) {
    write_sof(out, 0xC0, width, height, comps);
}

pub(super) fn write_dht(out: &mut Vec<u8>, class: u8, dest: u8, bits: &[u8; 16], vals: &[u8]) {
    let seg_len = (2 + 1 + 16 + vals.len()) as u16;
    out.extend_from_slice(&[0xFF, 0xC4]);
    out.extend_from_slice(&seg_len.to_be_bytes());
    out.push((class << 4) | dest);
    out.extend_from_slice(bits);
    out.extend_from_slice(vals);
}

pub(super) fn write_sos_params(
    out: &mut Vec<u8>,
    comps: &[(u8, u8)],
    ss: u8,
    se: u8,
    ah: u8,
    al: u8,
) {
    let seg_len = (6 + 2 * comps.len()) as u16;
    out.extend_from_slice(&[0xFF, 0xDA]);
    out.extend_from_slice(&seg_len.to_be_bytes());
    out.push(comps.len() as u8);
    for &(id, td_ta) in comps {
        out.extend_from_slice(&[id, td_ta]);
    }
    out.extend_from_slice(&[ss, se, (ah << 4) | al]);
}

fn write_sos(out: &mut Vec<u8>, comps: &[(u8, u8)]) {
    write_sos_params(out, comps, 0, 63, 0, 0);
}

fn scale_qtable(base: &[u8; 64], quality: u8) -> [u8; 64] {
    debug_assert!((1..=100).contains(&quality));
    let q = u32::from(quality);
    let scale = if q < 50 { 5000 / q } else { 200 - q * 2 };
    let mut out = [1u8; 64];
    for (dst, &src) in out.iter_mut().zip(base.iter()) {
        *dst = ((u32::from(src) * scale + 50) / 100).clamp(1, 255) as u8;
    }
    out
}

pub(super) const fn build_packed_huff_lut(bits: &[u8; 16], vals: &[u8]) -> [u32; 256] {
    let mut lut = [0u32; 256];
    let mut code = 0u32;
    let mut vi = 0usize;
    let mut len_idx = 0usize;
    while len_idx < 16 {
        let len = (len_idx + 1) as u32;
        let count = bits[len_idx] as usize;
        let mut k = 0usize;
        while k < count {
            lut[vals[vi] as usize] = code | (len << 16);
            code += 1;
            vi += 1;
            k += 1;
        }
        code <<= 1;
        len_idx += 1;
    }
    lut
}

// ITU-T T.81 Table K.1: luminance quantization table (natural order).
#[rustfmt::skip]
const ANNEX_K_LUMA_QTABLE: [u8; 64] = [
    16,  11,  10,  16,  24,  40,  51,  61,
    12,  12,  14,  19,  26,  58,  60,  55,
    14,  13,  16,  24,  40,  57,  69,  56,
    14,  17,  22,  29,  51,  87,  80,  62,
    18,  22,  37,  56,  68, 109, 103,  77,
    24,  35,  55,  64,  81, 104, 113,  92,
    49,  64,  78,  87, 103, 121, 120, 101,
    72,  92,  95,  98, 112, 100, 103,  99,
];

// ITU-T T.81 Table K.2: chrominance quantization table (natural order).
#[rustfmt::skip]
const ANNEX_K_CHROMA_QTABLE: [u8; 64] = [
    17,  18,  24,  47,  99,  99,  99,  99,
    18,  21,  26,  66,  99,  99,  99,  99,
    24,  26,  56,  99,  99,  99,  99,  99,
    47,  66,  99,  99,  99,  99,  99,  99,
    99,  99,  99,  99,  99,  99,  99,  99,
    99,  99,  99,  99,  99,  99,  99,  99,
    99,  99,  99,  99,  99,  99,  99,  99,
    99,  99,  99,  99,  99,  99,  99,  99,
];

// ITU-T T.81 Tables K.3–K.6: standard baseline DC/AC Huffman tables.
const ANNEX_K_LUMA_DC_BITS: [u8; 16] = [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0];
const ANNEX_K_LUMA_DC_VALS: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
const ANNEX_K_CHROMA_DC_BITS: [u8; 16] = [0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0];
const ANNEX_K_CHROMA_DC_VALS: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
const ANNEX_K_LUMA_AC_BITS: [u8; 16] = [0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7D];
const ANNEX_K_LUMA_AC_VALS: [u8; 162] = [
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
const ANNEX_K_CHROMA_AC_BITS: [u8; 16] = [0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 0x77];
const ANNEX_K_CHROMA_AC_VALS: [u8; 162] = [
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

static LUMA_DC_LUT: [u32; 256] =
    build_packed_huff_lut(&ANNEX_K_LUMA_DC_BITS, &ANNEX_K_LUMA_DC_VALS);
static LUMA_AC_LUT: [u32; 256] =
    build_packed_huff_lut(&ANNEX_K_LUMA_AC_BITS, &ANNEX_K_LUMA_AC_VALS);
static CHROMA_DC_LUT: [u32; 256] =
    build_packed_huff_lut(&ANNEX_K_CHROMA_DC_BITS, &ANNEX_K_CHROMA_DC_VALS);
static CHROMA_AC_LUT: [u32; 256] =
    build_packed_huff_lut(&ANNEX_K_CHROMA_AC_BITS, &ANNEX_K_CHROMA_AC_VALS);

#[cfg(test)]
mod tests {
    use libimg_core::PixelFormat;

    use super::*;

    #[test]
    fn fast_encoder_matches_wasm_f64_reference_headers_and_quality() {
        let budget = ResourceBudget::default();
        let (w, h) = (33u32, 19u32);
        let mut rgb = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            for x in 0..w {
                rgb.push(((x * 7 + y * 3) & 255) as u8);
                rgb.push(((x * 5 + y * 11) & 255) as u8);
                rgb.push(((x * 2 + y * 13 + 40) & 255) as u8);
            }
        }
        let spec = ImageSpec::new(w, h, PixelFormat::RGB8).unwrap();
        let ref_420 = super::super::encoder::encode_jpeg(&spec, &rgb).unwrap();
        let fast_420 = encode_jpeg(&spec, &rgb).unwrap();
        // Identical framing headers (SOI + APP0 + DQT + SOF0 + DHT + SOS).
        let hdr_len = (COLOR_FRAMING_BYTES - 2) as usize;
        assert_eq!(&fast_420[..hdr_len], &ref_420[..hdr_len]);
        let d_ref = super::super::decode_jpeg(&ref_420, &budget).unwrap();
        let d_fast = super::super::decode_jpeg(&fast_420, &budget).unwrap();
        let max_diff = d_ref
            .data
            .iter()
            .zip(&d_fast.data)
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap();
        assert!(max_diff <= 2, "420 max_diff={max_diff}");

        let ref_444 = super::super::encoder::encode_jpeg_with_options(
            &spec,
            &rgb,
            super::super::encoder::JpegEncodeOptions {
                quality: 95,
                subsampling: super::super::encoder::JpegSubsampling::S444,
            },
        )
        .unwrap();
        let fast_444 = encode_jpeg_with_options(
            &spec,
            &rgb,
            JpegEncodeOptions {
                quality: 95,
                subsampling: JpegSubsampling::S444,
            },
        )
        .unwrap();
        assert_eq!(&fast_444[..hdr_len], &ref_444[..hdr_len]);
        let d_ref = super::super::decode_jpeg(&ref_444, &budget).unwrap();
        let d_fast = super::super::decode_jpeg(&fast_444, &budget).unwrap();
        let max_diff = d_ref
            .data
            .iter()
            .zip(&d_fast.data)
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap();
        let sum_diff: u64 = d_ref
            .data
            .iter()
            .zip(&d_fast.data)
            .map(|(&a, &b)| u64::from(a.abs_diff(b)))
            .sum();
        let mean_diff = sum_diff as f64 / d_ref.data.len() as f64;
        // At q=95 chroma Q reaches 10, so a single half-way rounding tie-break between f64
        // `round()` and Q4/f32 `round_ties_even()` can move one pixel by up to 4 LSB.
        assert!(max_diff <= 4, "444 q95 max_diff={max_diff}");
        assert!(mean_diff < 0.25, "444 q95 mean_diff={mean_diff}");
    }

    #[test]
    fn band_executor_guards_skipped_oob_and_empty_slots() {
        let (w, h) = (128u32, 128u32); // 8x8 = 64 MCUs in 4:2:0
        let mut data = vec![0u8; (w * h * 3) as usize];
        for (i, b) in data.iter_mut().enumerate() {
            *b = ((i * 37 + 11) & 0xFF) as u8;
        }
        let spec = ImageSpec::new(w, h, PixelFormat::RGB8).unwrap();
        let opts = JpegEncodeOptions::default();
        let budget = ResourceBudget::default();
        let seq = encode_jpeg_with_budget(&spec, &data, opts, None, &budget).unwrap();

        // Skipping a band slot must fall back to sequential (never emit a truncated JPEG).
        let skip_exec = |bands: &mut [&mut [JpegBandSlot]], task: &JpegBandTask<'_>| {
            if let Some(first) = bands.first_mut() {
                task(0, first)?;
            }
            Ok(())
        };
        let skipped = encode_jpeg_with_bands(
            &spec,
            &data,
            opts,
            None,
            &budget,
            false,
            Some((4, &skip_exec)),
        )
        .unwrap();
        assert_eq!(skipped, seq);

        // Out-of-range band index must return MalformedContainer instead of panicking.
        let oob_exec = |bands: &mut [&mut [JpegBandSlot]], task: &JpegBandTask<'_>| {
            let n = bands.len();
            task(n, bands[0])
        };
        let oob_err = encode_jpeg_with_bands(
            &spec,
            &data,
            opts,
            None,
            &budget,
            false,
            Some((4, &oob_exec)),
        )
        .unwrap_err();
        assert!(matches!(oob_err, ImgError::MalformedContainer { .. }));

        // Empty slot slice must return MalformedContainer instead of panicking.
        let empty_exec = |_bands: &mut [&mut [JpegBandSlot]], task: &JpegBandTask<'_>| {
            let mut empty: [JpegBandSlot; 0] = [];
            task(0, &mut empty)
        };
        let empty_err = encode_jpeg_with_bands(
            &spec,
            &data,
            opts,
            None,
            &budget,
            false,
            Some((4, &empty_exec)),
        )
        .unwrap_err();
        assert!(matches!(empty_err, ImgError::MalformedContainer { .. }));
    }
}
