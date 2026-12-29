//! Clean-room still AVIF (AVIF v1.1.0 / MIAF / ISO/IEC 23008-12) and animated
//! all-intra `avis` ISOBMFF encoding and direct single-pass muxing backed by
//! [`super::av1_enc`].

#[cfg(not(target_arch = "wasm32"))]
use super::av1_enc::encode_av1_frame_with;
use super::av1_enc::{
    AV1_MAX_DIMENSION, Av1ColorConfig, Av1FrameInput, ChromaFormat, EncodedAv1, LiveBudget,
    PlaneView, encode_av1_frame, quality_to_qindex,
};
#[cfg(not(target_arch = "wasm32"))]
pub use super::av1_enc::{
    AvifBandExecutor, AvifBandSlot, AvifBandTask, AvifEncodeExec, AvifTileGrid,
};
use super::*;

/// Encode an interleaved `U8` or `U16` image (`Gray`, `GrayAlpha`, `Rgb`, `Rgba`) as AVIF using
/// default [`AvifEncodeOptions`] (8-bit for `U8`, 10-bit for `U16`).
pub fn encode_avif(spec: &ImageSpec, data: &[u8]) -> ImgResult<Vec<u8>> {
    let mut opts = AvifEncodeOptions::default();
    if spec.format.sample_type == SampleType::U16 {
        opts.bit_depth = AvifBitDepth::Ten;
    }
    encode_avif_with_options(spec, data, opts)
}

/// Encode an interleaved `U8` or `U16` image (`Gray`, `GrayAlpha`, `Rgb`, `Rgba`) as AVIF with
/// explicit [`AvifEncodeOptions`].
pub fn encode_avif_with_options(
    spec: &ImageSpec,
    data: &[u8],
    opts: AvifEncodeOptions,
) -> ImgResult<Vec<u8>> {
    encode_avif_with_gain_map(spec, data, opts, None)
}

/// Encode an AVIF image while preserving an optional unmodified AV1 [`GainMap`] (`tmap` and/or
/// `urn:com:photo:aux:hdrgainmap` auxiliary item), `spec.color.icc_profile` (`colr prof`), CICP
/// (`colr nclx`), `spec.color.alpha` (`prem` when premultiplied), and `spec.exif` /
/// `spec.orientation` (`Exif` item), under [`ResourceBudget::default()`].
pub fn encode_avif_with_gain_map(
    spec: &ImageSpec,
    data: &[u8],
    opts: AvifEncodeOptions,
    gain_map: Option<&GainMap>,
) -> ImgResult<Vec<u8>> {
    encode_avif_with_budget(spec, data, opts, gain_map, &ResourceBudget::default())
}

/// Encode an interleaved `U8` or `U16` image (`Gray`, `GrayAlpha`, `Rgb`, `Rgba`) as a still AVIF
/// container under an explicit [`ResourceBudget`], mirroring `encode_jpeg_with_budget`.
///
/// Every plane, AV1 OBU, and ISOBMFF allocation is gated through
/// [`ResourceBudget::check_alloc_bytes`] and `max_total_bytes` prior to `try_reserve_exact`.
pub fn encode_avif_with_budget(
    spec: &ImageSpec,
    data: &[u8],
    opts: AvifEncodeOptions,
    gain_map: Option<&GainMap>,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>> {
    encode_avif_with_xmp_and_budget(spec, data, opts, gain_map, None, budget)
}

/// Encode an interleaved `U8` or `U16` image as a still AVIF under `budget`
/// with explicit SIMD dispatch control (active when `feature = "simd"` is
/// enabled). Output is bit-exact with [`encode_avif_with_budget`].
#[cfg(not(target_arch = "wasm32"))]
pub fn encode_avif_with_simd(
    spec: &ImageSpec,
    data: &[u8],
    opts: AvifEncodeOptions,
    gain_map: Option<&GainMap>,
    budget: &ResourceBudget,
    simd_enabled: bool,
) -> ImgResult<Vec<u8>> {
    encode_avif_with_bands(
        spec,
        data,
        opts,
        gain_map,
        budget,
        AvifEncodeExec {
            simd_enabled,
            tiles: AvifTileGrid::SINGLE,
            parallel: None,
        },
    )
}

/// Encode an interleaved `U8` or `U16` image as a still AVIF under `budget`
/// with explicit SIMD, uniform AV1 tile grid, and optional parallel tile
/// dispatch via [`AvifEncodeExec`].
///
/// For any fixed [`AvifTileGrid`], output is SHA-256 bit-exact across Safe,
/// SIMD, sequential, and parallel execution. Falls back to sequential tile
/// encoding when `budget` cannot fit the per-tile split reserve.
#[cfg(not(target_arch = "wasm32"))]
pub fn encode_avif_with_bands(
    spec: &ImageSpec,
    data: &[u8],
    opts: AvifEncodeOptions,
    gain_map: Option<&GainMap>,
    budget: &ResourceBudget,
    exec: AvifEncodeExec<'_>,
) -> ImgResult<Vec<u8>> {
    exec.tiles.validate()?;
    encode_avif_inner(spec, data, opts, gain_map, None, budget, exec)
}

pub(crate) fn encode_avif_with_xmp_and_budget(
    spec: &ImageSpec,
    data: &[u8],
    opts: AvifEncodeOptions,
    gain_map: Option<&GainMap>,
    primary_xmp: Option<&[u8]>,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>> {
    encode_avif_inner(
        spec,
        data,
        opts,
        gain_map,
        primary_xmp,
        budget,
        #[cfg(not(target_arch = "wasm32"))]
        AvifEncodeExec::default(),
    )
}

fn encode_avif_inner(
    spec: &ImageSpec,
    data: &[u8],
    opts: AvifEncodeOptions,
    gain_map: Option<&GainMap>,
    primary_xmp: Option<&[u8]>,
    budget: &ResourceBudget,
    #[cfg(not(target_arch = "wasm32"))] exec: AvifEncodeExec<'_>,
) -> ImgResult<Vec<u8>> {
    if spec.width == 0 || spec.height == 0 {
        return Err(ImgError::malformed(
            "AVIF encoder requires non-zero dimensions",
            None,
        ));
    }
    validate_avif_encode_options(opts)?;
    budget.validate()?;
    let _ = budget.check_dimensions(spec.width, spec.height)?;
    if spec.width > AV1_MAX_DIMENSION || spec.height > AV1_MAX_DIMENSION {
        return Err(ImgError::unsupported(
            format!(
                "AVIF dimensions {}x{} exceed AV1 maximum {AV1_MAX_DIMENSION}",
                spec.width, spec.height
            ),
            None,
        ));
    }
    if spec.format.is_planar {
        return Err(ImgError::unsupported(
            "AVIF encoder requires interleaved pixels",
            None,
        ));
    }
    let expected = spec.buffer_bytes()?;
    if data.len() != expected {
        return Err(ImgError::malformed_bounds(
            "AVIF encoder input byte length mismatch",
            None,
            expected as u64,
            data.len() as u64,
        ));
    }
    validate_avif_pixel_format(spec.format)?;

    let av1_gm = gain_map.filter(|gm| gm.image_format == GainMapImageFormat::Av1);
    if let Some(gm) = av1_gm {
        if let Some(ref iso) = gm.iso_21496 {
            let _ = parse_iso_21496_1(iso)?;
        }
        if gm.image_data.is_empty() {
            return Err(ImgError::malformed(
                "AVIF gain-map image_data must be non-empty",
                None,
            ));
        }
    }

    let icc = spec.color.icc_profile.as_deref().filter(|b| !b.is_empty());
    let xmp = primary_xmp.filter(|b| !b.is_empty());
    let pre_meta = icc
        .map_or(0u64, |b| b.len() as u64)
        .saturating_add(spec.exif.as_deref().map_or(0u64, |b| b.len() as u64))
        .saturating_add(xmp.map_or(0u64, |b| b.len() as u64))
        .saturating_add(av1_gm.map_or(0u64, |gm| {
            gm.iso_21496
                .as_deref()
                .map_or(0u64, |b| (b.len() as u64).saturating_add(1))
                .saturating_add(gm.xmp.as_deref().map_or(0u64, |b| b.len() as u64))
        }));
    if pre_meta > 0 {
        budget.check_metadata_bytes(pre_meta)?;
    }

    if let Some(ref raw_exif) = spec.exif {
        budget.check_alloc_bytes(raw_exif.len() as u64)?;
    }
    let mut live = LiveBudget::new(budget);
    let exif = prepare_exif_for_encode(spec.exif.as_deref(), spec.orientation)?;
    if let Some(ref ex) = exif {
        let total_meta = icc
            .map_or(0u64, |b| b.len() as u64)
            .saturating_add((ex.len() as u64).saturating_add(4))
            .saturating_add(xmp.map_or(0u64, |b| b.len() as u64))
            .saturating_add(av1_gm.map_or(0u64, |gm| {
                gm.iso_21496
                    .as_deref()
                    .map_or(0u64, |b| (b.len() as u64).saturating_add(1))
                    .saturating_add(gm.xmp.as_deref().map_or(0u64, |b| b.len() as u64))
            }));
        budget.check_metadata_bytes(total_meta)?;
        if let Cow::Owned(v) = ex {
            live.reserve(v.capacity() as u64)?;
        }
    }

    let parts = encode_frame_parts(
        spec,
        data,
        opts,
        true,
        0,
        #[cfg(not(target_arch = "wasm32"))]
        exec,
        &mut live,
    )?;
    let premultiplied = parts.alpha.is_some() && spec.color.alpha == AlphaMode::Premultiplied;
    let bit_depth = bit_depth_u8(opts.bit_depth);
    let out = mux_still_avif(
        &StillMuxInput {
            width: spec.width,
            height: spec.height,
            bit_depth,
            parts: &parts,
            premultiplied,
            icc,
            exif: exif.as_deref(),
            xmp,
            gain_map: av1_gm,
        },
        &mut live,
    )?;
    if let Some(Cow::Owned(ex)) = exif {
        live.release_vec(ex);
    }
    Ok(out)
}

#[inline]
const fn bit_depth_u8(bd: AvifBitDepth) -> u8 {
    match bd {
        AvifBitDepth::Eight => 8,
        AvifBitDepth::Ten => 10,
    }
}

fn validate_avif_pixel_format(fmt: PixelFormat) -> ImgResult<()> {
    let ok_layout = matches!(
        fmt.layout,
        ChannelLayout::Gray | ChannelLayout::GrayAlpha | ChannelLayout::Rgb | ChannelLayout::Rgba
    );
    match (fmt.sample_type, ok_layout) {
        (SampleType::U8 | SampleType::U16, true) => Ok(()),
        (SampleType::U16, false) => Err(ImgError::unsupported(
            format!("AVIF encoder does not support U16 layout {:?}", fmt.layout),
            None,
        )),
        (st, _) => Err(ImgError::unsupported(
            format!("AVIF encoder does not support {st:?} {:?}", fmt.layout),
            None,
        )),
    }
}

fn validate_avif_encode_options(opts: AvifEncodeOptions) -> ImgResult<()> {
    if !opts.quality.is_finite() || !(1.0..=100.0).contains(&opts.quality) {
        return Err(ImgError::malformed(
            format!(
                "AVIF quality {} must be finite in 1.0..=100.0",
                opts.quality
            ),
            None,
        ));
    }
    if !opts.alpha_quality.is_finite() || !(1.0..=100.0).contains(&opts.alpha_quality) {
        return Err(ImgError::malformed(
            format!(
                "AVIF alpha_quality {} must be finite in 1.0..=100.0",
                opts.alpha_quality
            ),
            None,
        ));
    }
    if !(1..=10).contains(&opts.speed) {
        return Err(ImgError::malformed_bounds(
            "AVIF speed must be in 1..=10",
            None,
            10,
            u64::from(opts.speed),
        ));
    }
    Ok(())
}

/// Resolve ITU-T H.273 `(color_primaries, transfer_characteristics)` from [`ColorInfo`].
fn resolve_primaries_transfer(color: &ColorInfo) -> (u8, u8) {
    if let Some(c) = color.cicp {
        return (c.color_primaries, c.transfer_characteristics);
    }
    let cp = match color.primaries {
        Primaries::Srgb => 1,
        Primaries::Rec2020 => 9,
        Primaries::Xyz => 10,
        Primaries::DisplayP3 => 12,
        Primaries::AdobeRgb | Primaries::ProPhotoRgb | Primaries::Unspecified => 2,
        Primaries::Custom(v) => v,
    };
    let tc = match color.transfer {
        TransferFn::Srgb => 13,
        TransferFn::Linear => 8,
        TransferFn::Pq => 16,
        TransferFn::Hlg => 18,
        TransferFn::Gamma22 => 4,
        TransferFn::Gamma24 | TransferFn::Unspecified => 2,
        TransferFn::Custom(v) => v,
    };
    (cp, tc)
}

fn default_ycbcr_matrix(cp: u8, cicp: Option<Cicp>) -> u8 {
    if let Some(c) = cicp
        && matches!(c.matrix_coefficients, 1 | 4 | 5 | 6 | 7 | 8 | 9)
    {
        return c.matrix_coefficients;
    }
    match cp {
        9 => 9,      // BT.2020 NCL
        1 | 12 => 1, // BT.709
        _ => 6,      // BT.601
    }
}

/// Choose AV1 chroma format and CICP `color_config` for the primary image.
fn resolve_color_config(spec: &ImageSpec, opts: AvifEncodeOptions) -> Av1ColorConfig {
    let bit_depth = bit_depth_u8(opts.bit_depth);
    let (cp, tc) = resolve_primaries_transfer(&spec.color);
    let is_gray = matches!(
        spec.format.layout,
        ChannelLayout::Gray | ChannelLayout::GrayAlpha
    );
    let (chroma, mc) = if is_gray {
        // AV1 §6.4.2 forbids MC_IDENTITY when subsampling_x/y == 1 (4:0:0).
        (
            ChromaFormat::Mono400,
            default_ycbcr_matrix(cp, spec.color.cicp),
        )
    } else if quality_to_qindex(opts.quality) == 0
        || (spec.format.sample_type == SampleType::U16 && opts.bit_depth == AvifBitDepth::Ten)
    {
        // Full-range Identity (GBR) 4:4:4 for bit-exact lossless (quality = 100)
        // and native 10-bit U16 precision without YCbCr rounding loss.
        (ChromaFormat::Yuv444, 0)
    } else {
        let mc = default_ycbcr_matrix(cp, spec.color.cicp);
        let chroma = if opts.quality >= 90.0 {
            ChromaFormat::Yuv444
        } else {
            ChromaFormat::Yuv420
        };
        (chroma, mc)
    };
    Av1ColorConfig {
        bit_depth,
        chroma,
        color_primaries: cp,
        transfer_characteristics: tc,
        matrix_coefficients: mc,
        full_range: true,
    }
}

#[derive(Clone, Copy)]
struct SampleReader<'a> {
    data: &'a [u8],
    is_u16: bool,
    src_max: u32,
    dst_max: u32,
    channels: usize,
}

impl<'a> SampleReader<'a> {
    fn new(spec: &ImageSpec, data: &'a [u8], dst_bd: u8) -> Self {
        let is_u16 = spec.format.sample_type == SampleType::U16;
        let src_max = if is_u16 {
            let bits = u32::from(spec.format.bit_depth.bits().clamp(1, 16));
            (1u32 << bits) - 1
        } else {
            255
        };
        let dst_max = (1u32 << u32::from(dst_bd)) - 1;
        let channels = match spec.format.layout {
            ChannelLayout::Gray => 1,
            ChannelLayout::GrayAlpha => 2,
            ChannelLayout::Rgb => 3,
            _ => 4,
        };
        Self {
            data,
            is_u16,
            src_max,
            dst_max,
            channels,
        }
    }

    #[inline]
    fn read_sample(&self, px_idx: usize, ch: usize) -> u16 {
        let si = px_idx * self.channels + ch;
        let raw = if self.is_u16 {
            let bi = si * 2;
            u32::from(u16::from_ne_bytes([self.data[bi], self.data[bi + 1]])).min(self.src_max)
        } else {
            u32::from(self.data[si])
        };
        if self.src_max == self.dst_max {
            raw as u16
        } else {
            ((raw * self.dst_max + self.src_max / 2) / self.src_max) as u16
        }
    }

    #[inline]
    fn read_rgb(&self, px_idx: usize) -> (u16, u16, u16) {
        (
            self.read_sample(px_idx, 0),
            self.read_sample(px_idx, 1),
            self.read_sample(px_idx, 2),
        )
    }
}

#[derive(Clone, Copy)]
struct YuvConverter {
    matrix: YuvMatrix,
    c_mid: f32,
    max_f: f32,
}

impl YuvConverter {
    fn new(mc: u8, bit_depth: u8) -> Self {
        let shift = u32::from(bit_depth - 8);
        Self {
            matrix: select_yuv_matrix(mc),
            c_mid: (128u32 << shift) as f32,
            max_f: ((1u32 << u32::from(bit_depth)) - 1) as f32,
        }
    }

    #[inline]
    fn rgb_to_yuv(self, r: f32, g: f32, b: f32) -> (u16, u16, u16) {
        match self.matrix {
            YuvMatrix::Identity => (
                g.clamp(0.0, self.max_f).round() as u16,
                b.clamp(0.0, self.max_f).round() as u16,
                r.clamp(0.0, self.max_f).round() as u16,
            ),
            YuvMatrix::YCgCo => {
                let y = 0.25 * r + 0.5 * g + 0.25 * b;
                let cg = -0.25 * r + 0.5 * g - 0.25 * b + self.c_mid;
                let co = 0.5 * r - 0.5 * b + self.c_mid;
                (
                    y.clamp(0.0, self.max_f).round() as u16,
                    cg.clamp(0.0, self.max_f).round() as u16,
                    co.clamp(0.0, self.max_f).round() as u16,
                )
            }
            YuvMatrix::KrKb { kr, kb } => {
                let kg = 1.0 - kr - kb;
                let y = kr * r + kg * g + kb * b;
                let cb = (b - y) / (2.0 * (1.0 - kb)) + self.c_mid;
                let cr = (r - y) / (2.0 * (1.0 - kr)) + self.c_mid;
                (
                    y.clamp(0.0, self.max_f).round() as u16,
                    cb.clamp(0.0, self.max_f).round() as u16,
                    cr.clamp(0.0, self.max_f).round() as u16,
                )
            }
        }
    }

    #[inline]
    fn rgb_to_y(self, r: f32, g: f32, b: f32) -> u16 {
        let y = match self.matrix {
            YuvMatrix::Identity => g,
            YuvMatrix::YCgCo => 0.25 * r + 0.5 * g + 0.25 * b,
            YuvMatrix::KrKb { kr, kb } => kr * r + (1.0 - kr - kb) * g + kb * b,
        };
        y.clamp(0.0, self.max_f).round() as u16
    }
}

enum OwnedPlane {
    U8(Vec<u8>),
    U16(Vec<u16>),
    Empty,
}

impl OwnedPlane {
    fn alloc(len: usize, high_bd: bool, live: &mut LiveBudget<'_>) -> ImgResult<Self> {
        if high_bd {
            Ok(Self::U16(live.alloc_vec(len)?))
        } else {
            Ok(Self::U8(live.alloc_vec(len)?))
        }
    }

    #[inline]
    fn push(&mut self, v: u16) {
        match self {
            Self::U8(b) => b.push(v as u8),
            Self::U16(b) => b.push(v),
            Self::Empty => {}
        }
    }

    fn view(&self, width: usize, height: usize) -> PlaneView<'_> {
        match self {
            Self::U8(data) => PlaneView::U8 {
                data,
                width,
                height,
            },
            Self::U16(data) => PlaneView::U16 {
                data,
                width,
                height,
            },
            Self::Empty => PlaneView::Constant(0),
        }
    }

    fn release(self, live: &mut LiveBudget<'_>) {
        match self {
            Self::U8(v) => live.release_vec(v),
            Self::U16(v) => live.release_vec(v),
            Self::Empty => {}
        }
    }
}

#[inline]
fn run_av1_frame(
    input: &Av1FrameInput<'_>,
    #[cfg(not(target_arch = "wasm32"))] exec: AvifEncodeExec<'_>,
    live: &mut LiveBudget<'_>,
) -> ImgResult<EncodedAv1> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        encode_av1_frame_with(input, exec, live)
    }
    #[cfg(target_arch = "wasm32")]
    {
        encode_av1_frame(input, live)
    }
}

fn encode_color_obu(
    spec: &ImageSpec,
    reader: SampleReader<'_>,
    color: Av1ColorConfig,
    opts: AvifEncodeOptions,
    still_picture: bool,
    #[cfg(not(target_arch = "wasm32"))] exec: AvifEncodeExec<'_>,
    live: &mut LiveBudget<'_>,
) -> ImgResult<EncodedAv1> {
    let w = spec.width as usize;
    let h = spec.height as usize;
    let px_count = w
        .checked_mul(h)
        .ok_or_else(|| ImgError::overflow("avif_enc_pixels", Some(w as u64), Some(h as u64)))?;
    let high_bd = color.bit_depth > 8;

    // Zero-copy fast path for 8-bit Gray -> 8-bit 4:0:0.
    if color.chroma == ChromaFormat::Mono400 && !high_bd && !reader.is_u16 && reader.channels == 1 {
        return run_av1_frame(
            &Av1FrameInput {
                width: spec.width,
                height: spec.height,
                color,
                planes: [
                    PlaneView::U8 {
                        data: reader.data,
                        width: w,
                        height: h,
                    },
                    PlaneView::Constant(0),
                    PlaneView::Constant(0),
                ],
                quality: opts.quality,
                speed: opts.speed,
                still_picture,
            },
            #[cfg(not(target_arch = "wasm32"))]
            exec,
            live,
        );
    }

    let (uv_w, uv_h) = match color.chroma {
        ChromaFormat::Mono400 => (0, 0),
        ChromaFormat::Yuv420 => (w.div_ceil(2), h.div_ceil(2)),
        ChromaFormat::Yuv444 => (w, h),
    };

    let mut y_plane = OwnedPlane::alloc(px_count, high_bd, live)?;
    let (mut u_plane, mut v_plane) = if color.chroma.is_mono() {
        (OwnedPlane::Empty, OwnedPlane::Empty)
    } else {
        let uv_len = uv_w * uv_h;
        (
            OwnedPlane::alloc(uv_len, high_bd, live)?,
            OwnedPlane::alloc(uv_len, high_bd, live)?,
        )
    };

    match color.chroma {
        ChromaFormat::Mono400 => {
            for i in 0..px_count {
                y_plane.push(reader.read_sample(i, 0));
            }
        }
        ChromaFormat::Yuv444 if color.matrix_coefficients == 0 => {
            // Exact integer GBR (AV1 §6.4.2 / H.273 MC=0).
            for i in 0..px_count {
                let (r, g, b) = reader.read_rgb(i);
                y_plane.push(g);
                u_plane.push(b);
                v_plane.push(r);
            }
        }
        ChromaFormat::Yuv444 => {
            let conv = YuvConverter::new(color.matrix_coefficients, color.bit_depth);
            #[cfg(all(feature = "simd", not(target_arch = "wasm32")))]
            let done_simd = if exec.simd_enabled
                && libimg_simd::has_hw_av1()
                && !high_bd
                && !reader.is_u16
                && matches!(reader.channels, 3 | 4)
                && let YuvMatrix::KrKb { kr, kb } = conv.matrix
                && let (OwnedPlane::U8(yb), OwnedPlane::U8(ub), OwnedPlane::U8(vb)) =
                    (&mut y_plane, &mut u_plane, &mut v_plane)
            {
                yb.resize(px_count, 0);
                ub.resize(px_count, 0);
                vb.resize(px_count, 0);
                let p = libimg_simd::Av1RgbToYuvParams {
                    kr,
                    kg: 1.0 - kr - kb,
                    kb,
                    cb_denom: 2.0 * (1.0 - kb),
                    cr_denom: 2.0 * (1.0 - kr),
                    c_mid: conv.c_mid,
                    channels: reader.channels as u8,
                    weight_alpha: false,
                };
                libimg_simd::av1_rgb8_to_yuv444_row(reader.data, yb, ub, vb, &p);
                true
            } else {
                false
            };
            #[cfg(not(all(feature = "simd", not(target_arch = "wasm32"))))]
            let done_simd = false;
            if !done_simd {
                for i in 0..px_count {
                    let (r, g, b) = reader.read_rgb(i);
                    let (y, u, v) = conv.rgb_to_yuv(f32::from(r), f32::from(g), f32::from(b));
                    y_plane.push(y);
                    u_plane.push(u);
                    v_plane.push(v);
                }
            }
        }
        ChromaFormat::Yuv420 => {
            let conv = YuvConverter::new(color.matrix_coefficients, color.bit_depth);
            let weight_alpha = reader.channels == 4 && spec.color.alpha != AlphaMode::Premultiplied;
            #[cfg(all(feature = "simd", not(target_arch = "wasm32")))]
            let done_simd = if exec.simd_enabled
                && libimg_simd::has_hw_av1()
                && !high_bd
                && !reader.is_u16
                && matches!(reader.channels, 3 | 4)
                && let YuvMatrix::KrKb { kr, kb } = conv.matrix
                && let (OwnedPlane::U8(yb), OwnedPlane::U8(ub), OwnedPlane::U8(vb)) =
                    (&mut y_plane, &mut u_plane, &mut v_plane)
            {
                let pairs = h / 2;
                let even_h = pairs * 2;
                yb.resize(even_h * w, 0);
                ub.resize(pairs * uv_w, 0);
                vb.resize(pairs * uv_w, 0);
                let row_bytes = w * reader.channels;
                let p = libimg_simd::Av1RgbToYuvParams {
                    kr,
                    kg: 1.0 - kr - kb,
                    kb,
                    cb_denom: 2.0 * (1.0 - kb),
                    cr_denom: 2.0 * (1.0 - kr),
                    c_mid: conv.c_mid,
                    channels: reader.channels as u8,
                    weight_alpha,
                };
                for cy in 0..pairs {
                    let s0 = cy * 2 * row_bytes;
                    let (y_top, y_bot) = yb[cy * 2 * w..(cy * 2 + 2) * w].split_at_mut(w);
                    let u_row = &mut ub[cy * uv_w..(cy + 1) * uv_w];
                    let v_row = &mut vb[cy * uv_w..(cy + 1) * uv_w];
                    libimg_simd::av1_rgb8_to_yuv420_pair(
                        &reader.data[s0..s0 + row_bytes],
                        &reader.data[s0 + row_bytes..s0 + 2 * row_bytes],
                        y_top,
                        y_bot,
                        u_row,
                        v_row,
                        &p,
                    );
                }
                pairs
            } else {
                0
            };
            #[cfg(not(all(feature = "simd", not(target_arch = "wasm32"))))]
            let done_simd = 0usize;
            for i in (done_simd * 2 * w)..px_count {
                let (r, g, b) = reader.read_rgb(i);
                y_plane.push(conv.rgb_to_y(f32::from(r), f32::from(g), f32::from(b)));
            }
            for cy in done_simd..uv_h {
                let y0 = cy * 2;
                let y_end = (y0 + 2).min(h);
                for cx in 0..uv_w {
                    let x0 = cx * 2;
                    let x_end = (x0 + 2).min(w);
                    let (mut sr, mut sg, mut sb, mut cnt) = (0u32, 0u32, 0u32, 0u32);
                    let (mut ar, mut ag, mut ab, mut acnt) = (0u32, 0u32, 0u32, 0u32);
                    for py in y0..y_end {
                        for px in x0..x_end {
                            let idx = py * w + px;
                            let (r, g, b) = reader.read_rgb(idx);
                            ar += u32::from(r);
                            ag += u32::from(g);
                            ab += u32::from(b);
                            acnt += 1;
                            if !weight_alpha || reader.read_sample(idx, 3) > 0 {
                                sr += u32::from(r);
                                sg += u32::from(g);
                                sb += u32::from(b);
                                cnt += 1;
                            }
                        }
                    }
                    let (tr, tg, tb, n) = if cnt > 0 {
                        (sr, sg, sb, cnt)
                    } else {
                        (ar, ag, ab, acnt)
                    };
                    let inv = 1.0 / (n as f32);
                    let (_, u, v) =
                        conv.rgb_to_yuv((tr as f32) * inv, (tg as f32) * inv, (tb as f32) * inv);
                    u_plane.push(u);
                    v_plane.push(v);
                }
            }
        }
    }

    let encoded = run_av1_frame(
        &Av1FrameInput {
            width: spec.width,
            height: spec.height,
            color,
            planes: [
                y_plane.view(w, h),
                u_plane.view(uv_w, uv_h),
                v_plane.view(uv_w, uv_h),
            ],
            quality: opts.quality,
            speed: opts.speed,
            still_picture,
        },
        #[cfg(not(target_arch = "wasm32"))]
        exec,
        live,
    );
    y_plane.release(live);
    u_plane.release(live);
    v_plane.release(live);
    encoded
}

fn alpha_color_config(bit_depth: u8) -> Av1ColorConfig {
    // AVIF v1.1.0 §4: mono_chrome = 1, color_range = 1 (full range).
    Av1ColorConfig {
        bit_depth,
        chroma: ChromaFormat::Mono400,
        color_primaries: 1,
        transfer_characteristics: 13,
        matrix_coefficients: 6,
        full_range: true,
    }
}

fn encode_optional_alpha_obu(
    spec: &ImageSpec,
    reader: SampleReader<'_>,
    opts: AvifEncodeOptions,
    still_picture: bool,
    #[cfg(not(target_arch = "wasm32"))] exec: AvifEncodeExec<'_>,
    live: &mut LiveBudget<'_>,
) -> ImgResult<Option<EncodedAv1>> {
    let alpha_ch = match spec.format.layout {
        ChannelLayout::GrayAlpha => 1,
        ChannelLayout::Rgba => 3,
        _ => return Ok(None),
    };
    let w = spec.width as usize;
    let h = spec.height as usize;
    let px_count = w * h;
    let max_a = reader.dst_max as u16;

    // Scan first so fully opaque frames avoid allocating or encoding an alpha plane.
    let first_a = reader.read_sample(0, alpha_ch);
    let mut all_same = true;
    let mut any_non_opaque = first_a < max_a;
    for i in 1..px_count {
        let a = reader.read_sample(i, alpha_ch);
        if a != first_a {
            all_same = false;
        }
        if a < max_a {
            any_non_opaque = true;
        }
        if !all_same && any_non_opaque {
            break;
        }
    }
    if !any_non_opaque {
        return Ok(None);
    }

    let bd = bit_depth_u8(opts.bit_depth);
    let color = alpha_color_config(bd);
    if all_same {
        return run_av1_frame(
            &Av1FrameInput {
                width: spec.width,
                height: spec.height,
                color,
                planes: [
                    PlaneView::Constant(first_a),
                    PlaneView::Constant(0),
                    PlaneView::Constant(0),
                ],
                quality: opts.alpha_quality,
                speed: opts.speed,
                still_picture,
            },
            #[cfg(not(target_arch = "wasm32"))]
            exec,
            live,
        )
        .map(Some);
    }

    let mut a_plane = OwnedPlane::alloc(px_count, bd > 8, live)?;
    for i in 0..px_count {
        a_plane.push(reader.read_sample(i, alpha_ch));
    }
    let encoded = run_av1_frame(
        &Av1FrameInput {
            width: spec.width,
            height: spec.height,
            color,
            planes: [
                a_plane.view(w, h),
                PlaneView::Constant(0),
                PlaneView::Constant(0),
            ],
            quality: opts.alpha_quality,
            speed: opts.speed,
            still_picture,
        },
        #[cfg(not(target_arch = "wasm32"))]
        exec,
        live,
    );
    a_plane.release(live);
    encoded.map(Some)
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct EncodedSampleDesc {
    av1c: [u8; 4],
    nclx: Option<NclxColor>,
}

impl EncodedSampleDesc {
    #[inline]
    const fn is_mono(self) -> bool {
        (self.av1c[2] & 0x10) != 0
    }
}

struct EncodedFrameParts {
    color_obu: Vec<u8>,
    color_desc: EncodedSampleDesc,
    alpha: Option<(Vec<u8>, EncodedSampleDesc)>,
    delay_ms: u32,
}

fn encode_frame_parts(
    spec: &ImageSpec,
    data: &[u8],
    opts: AvifEncodeOptions,
    still_picture: bool,
    delay_ms: u32,
    #[cfg(not(target_arch = "wasm32"))] exec: AvifEncodeExec<'_>,
    live: &mut LiveBudget<'_>,
) -> ImgResult<EncodedFrameParts> {
    let color = resolve_color_config(spec, opts);
    let reader = SampleReader::new(spec, data, color.bit_depth);
    let c_enc = encode_color_obu(
        spec,
        reader,
        color,
        opts,
        still_picture,
        #[cfg(not(target_arch = "wasm32"))]
        exec,
        live,
    )?;
    let a_enc = encode_optional_alpha_obu(
        spec,
        reader,
        opts,
        still_picture,
        #[cfg(not(target_arch = "wasm32"))]
        exec,
        live,
    )?;
    let nclx = NclxColor {
        primaries: u16::from(color.color_primaries),
        transfer: u16::from(color.transfer_characteristics),
        matrix: u16::from(color.matrix_coefficients),
        full_range: color.full_range,
    };
    Ok(EncodedFrameParts {
        color_obu: c_enc.obu,
        color_desc: EncodedSampleDesc {
            av1c: c_enc.av1c,
            nclx: Some(nclx),
        },
        alpha: a_enc.map(|a| {
            (
                a.obu,
                EncodedSampleDesc {
                    av1c: a.av1c,
                    // AVIF v1.1.0 §4: omit `colr` on alpha items (color_range=1 is in seq header).
                    nclx: None,
                },
            )
        }),
        delay_ms,
    })
}

fn encode_opaque_alpha_sample(
    width: u32,
    height: u32,
    bit_depth: AvifBitDepth,
    live: &mut LiveBudget<'_>,
) -> ImgResult<(Vec<u8>, EncodedSampleDesc)> {
    let bd = bit_depth_u8(bit_depth);
    let max_a = (1u16 << bd) - 1;
    let enc = encode_av1_frame(
        &Av1FrameInput {
            width,
            height,
            color: alpha_color_config(bd),
            planes: [
                PlaneView::Constant(max_a),
                PlaneView::Constant(0),
                PlaneView::Constant(0),
            ],
            quality: 100.0,
            speed: 10,
            still_picture: false,
        },
        live,
    )?;
    Ok((
        enc.obu,
        EncodedSampleDesc {
            av1c: enc.av1c,
            nclx: None,
        },
    ))
}

// ============================================================================
// Budget-checked ISOBMFF box helpers
// ============================================================================

fn push_bmff_box(
    out: &mut Vec<u8>,
    fourcc: &[u8; 4],
    payload: &[u8],
    live: &mut LiveBudget<'_>,
) -> ImgResult<()> {
    let size = u32::try_from(payload.len().saturating_add(8))
        .map_err(|_| ImgError::overflow("avif_box_size", Some(payload.len() as u64), None))?;
    live.ensure_capacity(out, size as usize)?;
    out.extend_from_slice(&size.to_be_bytes());
    out.extend_from_slice(fourcc);
    out.extend_from_slice(payload);
    Ok(())
}

fn push_full_box(
    out: &mut Vec<u8>,
    fourcc: &[u8; 4],
    version: u8,
    flags: [u8; 3],
    payload: &[u8],
    live: &mut LiveBudget<'_>,
) -> ImgResult<()> {
    let size = u32::try_from(payload.len().saturating_add(12))
        .map_err(|_| ImgError::overflow("avif_box_size", Some(payload.len() as u64), None))?;
    live.ensure_capacity(out, size as usize)?;
    out.extend_from_slice(&size.to_be_bytes());
    out.extend_from_slice(fourcc);
    out.push(version);
    out.extend_from_slice(&flags);
    out.extend_from_slice(payload);
    Ok(())
}

fn build_bmff_box(
    fourcc: &[u8; 4],
    payload: &[u8],
    live: &mut LiveBudget<'_>,
) -> ImgResult<Vec<u8>> {
    let size = payload
        .len()
        .checked_add(8)
        .ok_or_else(|| ImgError::overflow("avif_box_size", Some(payload.len() as u64), None))?;
    let mut out = live.alloc_vec(size)?;
    push_bmff_box(&mut out, fourcc, payload, live)?;
    Ok(out)
}

fn build_full_box(
    fourcc: &[u8; 4],
    version: u8,
    flags: [u8; 3],
    payload: &[u8],
    live: &mut LiveBudget<'_>,
) -> ImgResult<Vec<u8>> {
    let size = payload
        .len()
        .checked_add(12)
        .ok_or_else(|| ImgError::overflow("avif_box_size", Some(payload.len() as u64), None))?;
    let mut out = live.alloc_vec(size)?;
    push_full_box(&mut out, fourcc, version, flags, payload, live)?;
    Ok(out)
}

fn push_infe_v2(
    out: &mut Vec<u8>,
    item_id: u16,
    flags: [u8; 3],
    item_type: &[u8; 4],
    content_type: Option<&[u8]>,
    live: &mut LiveBudget<'_>,
) -> ImgResult<()> {
    let ct_len = content_type.map_or(0, |c| c.len() + 1);
    let body_len = 13 + ct_len;
    let size = u32::try_from(8 + body_len)
        .map_err(|_| ImgError::overflow("avif_infe_size", None, None))?;
    live.ensure_capacity(out, size as usize)?;
    out.extend_from_slice(&size.to_be_bytes());
    out.extend_from_slice(b"infe");
    out.push(2);
    out.extend_from_slice(&flags);
    out.extend_from_slice(&item_id.to_be_bytes());
    out.extend_from_slice(&0u16.to_be_bytes());
    out.extend_from_slice(item_type);
    out.push(0); // empty item_name
    if let Some(ct) = content_type {
        out.extend_from_slice(ct);
        out.push(0);
    }
    Ok(())
}

fn push_iref_entry_v0(
    out: &mut Vec<u8>,
    typ: &[u8; 4],
    from_id: u16,
    to_ids: &[u16],
    live: &mut LiveBudget<'_>,
) -> ImgResult<()> {
    let size = u32::try_from(12 + to_ids.len() * 2)
        .map_err(|_| ImgError::overflow("avif_iref_size", None, None))?;
    live.ensure_capacity(out, size as usize)?;
    out.extend_from_slice(&size.to_be_bytes());
    out.extend_from_slice(typ);
    out.extend_from_slice(&from_id.to_be_bytes());
    out.extend_from_slice(&(to_ids.len() as u16).to_be_bytes());
    for &to in to_ids {
        out.extend_from_slice(&to.to_be_bytes());
    }
    Ok(())
}

fn push_colr_nclx(out: &mut Vec<u8>, n: NclxColor, live: &mut LiveBudget<'_>) -> ImgResult<()> {
    let mut body = [0u8; 11];
    body[0..4].copy_from_slice(b"nclx");
    body[4..6].copy_from_slice(&n.primaries.to_be_bytes());
    body[6..8].copy_from_slice(&n.transfer.to_be_bytes());
    body[8..10].copy_from_slice(&n.matrix.to_be_bytes());
    body[10] = if n.full_range { 0x80 } else { 0x00 };
    push_bmff_box(out, b"colr", &body, live)
}

fn push_colr_prof(out: &mut Vec<u8>, icc: &[u8], live: &mut LiveBudget<'_>) -> ImgResult<()> {
    let size = u32::try_from(icc.len().saturating_add(12))
        .map_err(|_| ImgError::overflow("avif_colr_prof_size", Some(icc.len() as u64), None))?;
    live.ensure_capacity(out, size as usize)?;
    out.extend_from_slice(&size.to_be_bytes());
    out.extend_from_slice(b"colr");
    out.extend_from_slice(b"prof");
    out.extend_from_slice(icc);
    Ok(())
}

fn push_hdlr(out: &mut Vec<u8>, handler: &[u8; 4], live: &mut LiveBudget<'_>) -> ImgResult<()> {
    let mut body = [0u8; 21];
    body[4..8].copy_from_slice(handler);
    push_full_box(out, b"hdlr", 0, [0, 0, 0], &body, live)
}

fn push_urn_full_box(
    out: &mut Vec<u8>,
    fourcc: &[u8; 4],
    urn: &str,
    live: &mut LiveBudget<'_>,
) -> ImgResult<()> {
    let size = u32::try_from(urn.len().saturating_add(13))
        .map_err(|_| ImgError::overflow("avif_urn_size", None, None))?;
    live.ensure_capacity(out, size as usize)?;
    out.extend_from_slice(&size.to_be_bytes());
    out.extend_from_slice(fourcc);
    out.extend_from_slice(&[0, 0, 0, 0]);
    out.extend_from_slice(urn.as_bytes());
    out.push(0);
    Ok(())
}

fn push_ispe(out: &mut Vec<u8>, w: u32, h: u32, live: &mut LiveBudget<'_>) -> ImgResult<()> {
    let mut body = [0u8; 8];
    body[0..4].copy_from_slice(&w.to_be_bytes());
    body[4..8].copy_from_slice(&h.to_be_bytes());
    push_full_box(out, b"ispe", 0, [0, 0, 0], &body, live)
}

fn push_pixi(
    out: &mut Vec<u8>,
    mono: bool,
    bit_depth: u8,
    live: &mut LiveBudget<'_>,
) -> ImgResult<()> {
    if mono {
        push_full_box(out, b"pixi", 0, [0, 0, 0], &[1, bit_depth], live)
    } else {
        push_full_box(
            out,
            b"pixi",
            0,
            [0, 0, 0],
            &[3, bit_depth, bit_depth, bit_depth],
            live,
        )
    }
}

/// Select the AVIF v1.1.0 §7 profile brand (`MA1B` / `MA1A`), or `None` when
/// no single profile covers all supplied `av1C` records.
///
/// - `MA1B` (§7.2): all image items and sequences are Main Profile
///   (`seq_profile == 0`), level `<= 5.1` (`seq_level_idx <= 13`); bit depth
///   (8/10-bit within Main) and tier are unconstrained.
/// - `MA1A` (§7.3): all image items are High Profile (`seq_profile == 1`),
///   level `<= 6.0` (`seq_level_idx <= 16`); all image sequences are Main or
///   High Profile (`seq_profile <= 1`), level `<= 5.1` (`seq_level_idx <= 13`).
fn select_profile_brand<'a>(
    item_av1cs: impl Iterator<Item = &'a [u8]>,
    seq_av1cs: impl Iterator<Item = &'a [u8]>,
) -> Option<&'static [u8; 4]> {
    let mut all_ma1b = true;
    let mut all_ma1a = true;
    for av1c in item_av1cs {
        let profile = av1c[1] >> 5;
        let level = av1c[1] & 0x1F;
        if !(profile == 0 && level <= 13) {
            all_ma1b = false;
        }
        if !(profile == 1 && level <= 16) {
            all_ma1a = false;
        }
    }
    for av1c in seq_av1cs {
        let profile = av1c[1] >> 5;
        let level = av1c[1] & 0x1F;
        if !(profile == 0 && level <= 13) {
            all_ma1b = false;
        }
        if !(profile <= 1 && level <= 13) {
            all_ma1a = false;
        }
    }
    if all_ma1b {
        Some(b"MA1B")
    } else if all_ma1a {
        Some(b"MA1A")
    } else {
        None
    }
}

// ============================================================================
// Direct single-pass still AVIF ISOBMFF muxer
// ============================================================================

struct StillMuxInput<'a> {
    width: u32,
    height: u32,
    bit_depth: u8,
    parts: &'a EncodedFrameParts,
    premultiplied: bool,
    icc: Option<&'a [u8]>,
    exif: Option<&'a [u8]>,
    xmp: Option<&'a [u8]>,
    gain_map: Option<&'a GainMap>,
}

#[derive(Clone, Copy)]
struct MdatItem<'a> {
    id: u16,
    prefix: &'a [u8],
    body: &'a [u8],
}

fn mux_still_avif(inp: &StillMuxInput<'_>, live: &mut LiveBudget<'_>) -> ImgResult<Vec<u8>> {
    let gm_av1c = inp
        .gain_map
        .and_then(|gm| gm.av1c.as_deref())
        .filter(|b| b.len() >= 4);
    let profile_brand = select_profile_brand(
        std::iter::once(inp.parts.color_desc.av1c.as_slice())
            .chain(inp.parts.alpha.as_ref().map(|(_, d)| d.av1c.as_slice()))
            .chain(gm_av1c),
        std::iter::empty(),
    );
    let has_tmap = inp.gain_map.is_some_and(|gm| gm.iso_21496.is_some());
    let mut ftyp_buf = [0u8; 36];
    let mut ftyp_len = 28usize;
    ftyp_buf[4..8].copy_from_slice(b"ftyp");
    ftyp_buf[8..12].copy_from_slice(b"avif");
    ftyp_buf[12..16].copy_from_slice(&0u32.to_be_bytes());
    ftyp_buf[16..20].copy_from_slice(b"avif");
    ftyp_buf[20..24].copy_from_slice(b"mif1");
    ftyp_buf[24..28].copy_from_slice(b"miaf");
    if let Some(brand) = profile_brand {
        ftyp_buf[ftyp_len..ftyp_len + 4].copy_from_slice(brand);
        ftyp_len += 4;
    }
    if has_tmap {
        // ISO/IEC 23008-12 / AVIF `tmap` compatible brand for tone-mapped gain-map images.
        ftyp_buf[ftyp_len..ftyp_len + 4].copy_from_slice(b"tmap");
        ftyp_len += 4;
    }
    ftyp_buf[0..4].copy_from_slice(&(ftyp_len as u32).to_be_bytes());

    let mut iinf_entries = Vec::new();
    let mut iref_entries = Vec::new();
    let mut ipco_body = Vec::new();
    let mut ipma_entries = Vec::new();
    let mut ipma_count = 0u32;
    let mut prop_count = 0u8;
    let mut items = [MdatItem {
        id: 0,
        prefix: &[],
        body: &[],
    }; 7];
    let mut item_count = 0usize;

    let push_ipma = |entries: &mut Vec<u8>,
                     count: &mut u32,
                     id: u16,
                     assocs: &[u8],
                     live: &mut LiveBudget<'_>|
     -> ImgResult<()> {
        live.ensure_capacity(entries, 3 + assocs.len())?;
        entries.extend_from_slice(&id.to_be_bytes());
        entries.push(assocs.len() as u8);
        entries.extend_from_slice(assocs);
        *count += 1;
        Ok(())
    };

    // Item 1: primary color av01.
    let primary_id = 1u16;
    push_infe_v2(
        &mut iinf_entries,
        primary_id,
        [0, 0, 0],
        b"av01",
        None,
        live,
    )?;
    items[item_count] = MdatItem {
        id: primary_id,
        prefix: &[],
        body: &inp.parts.color_obu,
    };
    item_count += 1;

    push_ispe(&mut ipco_body, inp.width, inp.height, live)?;
    prop_count += 1;
    let ispe_idx = prop_count;

    push_pixi(
        &mut ipco_body,
        inp.parts.color_desc.is_mono(),
        inp.bit_depth,
        live,
    )?;
    prop_count += 1;
    let c_pixi_idx = prop_count;

    push_bmff_box(&mut ipco_body, b"av1C", &inp.parts.color_desc.av1c, live)?;
    prop_count += 1;
    let c_av1c_idx = prop_count;

    let mut c_assocs = [0u8; 5];
    c_assocs[0] = ispe_idx;
    c_assocs[1] = c_pixi_idx;
    c_assocs[2] = 0x80 | c_av1c_idx;
    let mut c_assoc_len = 3usize;
    if let Some(nclx) = inp.parts.color_desc.nclx {
        push_colr_nclx(&mut ipco_body, nclx, live)?;
        prop_count += 1;
        c_assocs[c_assoc_len] = prop_count;
        c_assoc_len += 1;
    }
    if let Some(icc) = inp.icc {
        push_colr_prof(&mut ipco_body, icc, live)?;
        prop_count += 1;
        c_assocs[c_assoc_len] = prop_count;
        c_assoc_len += 1;
    }
    push_ipma(
        &mut ipma_entries,
        &mut ipma_count,
        primary_id,
        &c_assocs[..c_assoc_len],
        live,
    )?;

    let mut next_id = 2u16;

    // Optional alpha auxiliary av01 item (4:0:0, full range in sequence header).
    if let Some((ref a_obu, ref a_desc)) = inp.parts.alpha {
        let alpha_id = next_id;
        next_id += 1;
        push_infe_v2(&mut iinf_entries, alpha_id, [0, 0, 1], b"av01", None, live)?;
        push_iref_entry_v0(&mut iref_entries, b"auxl", alpha_id, &[primary_id], live)?;
        if inp.premultiplied {
            push_iref_entry_v0(&mut iref_entries, b"prem", primary_id, &[alpha_id], live)?;
        }
        push_pixi(&mut ipco_body, true, inp.bit_depth, live)?;
        prop_count += 1;
        let a_pixi_idx = prop_count;
        push_bmff_box(&mut ipco_body, b"av1C", &a_desc.av1c, live)?;
        prop_count += 1;
        let a_av1c_idx = prop_count;
        push_urn_full_box(&mut ipco_body, b"auxC", ALPHA_URN_CICP, live)?;
        prop_count += 1;
        let auxc_idx = prop_count;
        push_ipma(
            &mut ipma_entries,
            &mut ipma_count,
            alpha_id,
            &[ispe_idx, a_pixi_idx, 0x80 | a_av1c_idx, 0x80 | auxc_idx],
            live,
        )?;
        items[item_count] = MdatItem {
            id: alpha_id,
            prefix: &[],
            body: a_obu,
        };
        item_count += 1;
    }

    // Optional Exif metadata item (ISO/IEC 23008-12 Annex A.2.1: 4-byte TIFF offset + TIFF).
    if let Some(exif) = inp.exif {
        let exif_id = next_id;
        next_id += 1;
        push_infe_v2(&mut iinf_entries, exif_id, [0, 0, 1], b"Exif", None, live)?;
        push_iref_entry_v0(&mut iref_entries, b"cdsc", exif_id, &[primary_id], live)?;
        items[item_count] = MdatItem {
            id: exif_id,
            prefix: &[0, 0, 0, 0],
            body: exif,
        };
        item_count += 1;
    }

    if let Some(xmp) = inp.xmp {
        let xmp_id = next_id;
        next_id += 1;
        push_infe_v2(
            &mut iinf_entries,
            xmp_id,
            [0, 0, 0],
            b"mime",
            Some(b"application/rdf+xml"),
            live,
        )?;
        push_iref_entry_v0(&mut iref_entries, b"cdsc", xmp_id, &[primary_id], live)?;
        items[item_count] = MdatItem {
            id: xmp_id,
            prefix: &[],
            body: xmp,
        };
        item_count += 1;
    }

    // Optional unmodified AV1 HDR gain map (+ ISO 21496-1 `tmap` + `grpl`/`altr` + XMP `mime`).
    let mut tmap_item_id: Option<u16> = None;
    if let Some(gm) = inp.gain_map {
        let gm_id = next_id;
        next_id += 1;
        push_infe_v2(&mut iinf_entries, gm_id, [0, 0, 1], b"av01", None, live)?;
        let mut gm_assocs = [0u8; 4];
        let mut gm_len = 0usize;
        if let (Some(gw), Some(gh)) = (gm.width, gm.height)
            && gw > 0
            && gh > 0
        {
            push_ispe(&mut ipco_body, gw, gh, live)?;
            prop_count += 1;
            gm_assocs[gm_len] = prop_count;
            gm_len += 1;
        }
        if let Some(ref av1c) = gm.av1c
            && av1c.len() >= 4
        {
            // MIAF / ISO/IEC 23000-22 mandatory `pixi` derived from `AV1CodecConfigurationRecord`
            // byte 2: bit 6 `high_bitdepth`, bit 5 `twelve_bit`, bit 4 `monochrome`.
            let gm_mono = (av1c[2] & 0x10) != 0;
            let gm_bd = if (av1c[2] & 0x40) != 0 {
                if (av1c[2] & 0x20) != 0 { 12 } else { 10 }
            } else {
                8
            };
            push_pixi(&mut ipco_body, gm_mono, gm_bd, live)?;
            prop_count += 1;
            gm_assocs[gm_len] = prop_count;
            gm_len += 1;
            push_bmff_box(&mut ipco_body, b"av1C", av1c, live)?;
            prop_count += 1;
            gm_assocs[gm_len] = 0x80 | prop_count;
            gm_len += 1;
        }
        push_urn_full_box(&mut ipco_body, b"auxC", AVIF_GAIN_MAP_AUX_URN, live)?;
        prop_count += 1;
        gm_assocs[gm_len] = prop_count;
        gm_len += 1;
        push_ipma(
            &mut ipma_entries,
            &mut ipma_count,
            gm_id,
            &gm_assocs[..gm_len],
            live,
        )?;
        push_iref_entry_v0(&mut iref_entries, b"auxl", gm_id, &[primary_id], live)?;
        items[item_count] = MdatItem {
            id: gm_id,
            prefix: &[],
            body: &gm.image_data,
        };
        item_count += 1;

        if let Some(ref iso) = gm.iso_21496 {
            let tmap_id = next_id;
            next_id += 1;
            push_infe_v2(&mut iinf_entries, tmap_id, [0, 0, 0], b"tmap", None, live)?;
            push_ipma(
                &mut ipma_entries,
                &mut ipma_count,
                tmap_id,
                &[ispe_idx, c_pixi_idx],
                live,
            )?;
            push_iref_entry_v0(
                &mut iref_entries,
                b"dimg",
                tmap_id,
                &[primary_id, gm_id],
                live,
            )?;
            items[item_count] = MdatItem {
                id: tmap_id,
                prefix: &[0], // tmap version 0
                body: iso,
            };
            item_count += 1;
            tmap_item_id = Some(tmap_id);
        }

        if let Some(ref xmp) = gm.xmp
            && !xmp.is_empty()
        {
            let xmp_id = next_id;
            next_id += 1;
            push_infe_v2(
                &mut iinf_entries,
                xmp_id,
                [0, 0, 0],
                b"mime",
                Some(b"application/rdf+xml"),
                live,
            )?;
            push_iref_entry_v0(&mut iref_entries, b"cdsc", xmp_id, &[gm_id], live)?;
            items[item_count] = MdatItem {
                id: xmp_id,
                prefix: &[],
                body: xmp,
            };
            item_count += 1;
        }
    }

    // Compute exact single-pass box lengths.
    let hdlr_len = 33usize; // 12 + 21
    let pitm_len = 14usize; // 12 + 2
    let iinf_len = 14usize
        .checked_add(iinf_entries.len())
        .ok_or_else(|| ImgError::overflow("avif_iinf_size", None, None))?;
    let iref_len = if iref_entries.is_empty() {
        0usize
    } else {
        12usize
            .checked_add(iref_entries.len())
            .ok_or_else(|| ImgError::overflow("avif_iref_size", None, None))?
    };
    let ipco_len = 8usize
        .checked_add(ipco_body.len())
        .ok_or_else(|| ImgError::overflow("avif_ipco_size", None, None))?;
    let ipma_len = 16usize
        .checked_add(ipma_entries.len())
        .ok_or_else(|| ImgError::overflow("avif_ipma_size", None, None))?;
    let iprp_len = 8usize
        .checked_add(ipco_len)
        .and_then(|v| v.checked_add(ipma_len))
        .ok_or_else(|| ImgError::overflow("avif_iprp_size", None, None))?;
    let iloc_len = 16usize + item_count * 14;
    // ISO/IEC 23008-12 §6.8 `grpl` (8 B) containing `altr` FullBox v0 (12 B + group_id
    // + num_entities + [tmap_id, primary_id] = 28 B); `group_id` is distinct from all item IDs.
    let altr_group_id = u32::from(next_id);
    let grpl_len = if tmap_item_id.is_some() { 36usize } else { 0 };
    let meta_len = 12usize
        .checked_add(hdlr_len + pitm_len + iloc_len + grpl_len)
        .and_then(|v| v.checked_add(iinf_len))
        .and_then(|v| v.checked_add(iref_len))
        .and_then(|v| v.checked_add(iprp_len))
        .ok_or_else(|| ImgError::overflow("avif_meta_size", None, None))?;

    let mut mdat_payload_len = 0u64;
    for it in &items[..item_count] {
        let len = (it.prefix.len() as u64)
            .checked_add(it.body.len() as u64)
            .ok_or_else(|| ImgError::overflow("avif_item_len", None, None))?;
        mdat_payload_len = mdat_payload_len
            .checked_add(len)
            .ok_or_else(|| ImgError::overflow("avif_mdat_len", None, None))?;
    }
    let mdat_start = (ftyp_len as u64)
        .checked_add(meta_len as u64)
        .and_then(|v| v.checked_add(8))
        .ok_or_else(|| ImgError::overflow("avif_mdat_start", None, None))?;
    let total_len_u64 = mdat_start
        .checked_add(mdat_payload_len)
        .ok_or_else(|| ImgError::overflow("avif_total_size", None, None))?;
    let total_len_u32 = u32::try_from(total_len_u64)
        .map_err(|_| ImgError::overflow("avif_total_size_u32", Some(total_len_u64), None))?;
    let mdat_box_len = (mdat_payload_len + 8) as u32;

    let mut out = live.alloc_vec(total_len_u32 as usize)?;
    out.extend_from_slice(&ftyp_buf[..ftyp_len]);

    // meta
    out.extend_from_slice(&(meta_len as u32).to_be_bytes());
    out.extend_from_slice(b"meta");
    out.extend_from_slice(&[0, 0, 0, 0]);
    push_hdlr(&mut out, b"pict", live)?;
    push_full_box(
        &mut out,
        b"pitm",
        0,
        [0, 0, 0],
        &primary_id.to_be_bytes(),
        live,
    )?;

    // iinf
    out.extend_from_slice(&(iinf_len as u32).to_be_bytes());
    out.extend_from_slice(b"iinf");
    out.extend_from_slice(&[0, 0, 0, 0]);
    out.extend_from_slice(&(item_count as u16).to_be_bytes());
    out.extend_from_slice(&iinf_entries);
    live.release_vec(iinf_entries);

    // iref
    if iref_len > 0 {
        out.extend_from_slice(&(iref_len as u32).to_be_bytes());
        out.extend_from_slice(b"iref");
        out.extend_from_slice(&[0, 0, 0, 0]);
        out.extend_from_slice(&iref_entries);
    }
    live.release_vec(iref_entries);

    // iprp (ipco + ipma)
    out.extend_from_slice(&(iprp_len as u32).to_be_bytes());
    out.extend_from_slice(b"iprp");
    out.extend_from_slice(&(ipco_len as u32).to_be_bytes());
    out.extend_from_slice(b"ipco");
    out.extend_from_slice(&ipco_body);
    live.release_vec(ipco_body);
    out.extend_from_slice(&(ipma_len as u32).to_be_bytes());
    out.extend_from_slice(b"ipma");
    out.extend_from_slice(&[0, 0, 0, 0]);
    out.extend_from_slice(&ipma_count.to_be_bytes());
    out.extend_from_slice(&ipma_entries);
    live.release_vec(ipma_entries);

    // iloc v0 (offset_size = 4, length_size = 4, base_offset_size = 0)
    out.extend_from_slice(&(iloc_len as u32).to_be_bytes());
    out.extend_from_slice(b"iloc");
    out.extend_from_slice(&[0, 0, 0, 0, 0x44, 0x00]);
    out.extend_from_slice(&(item_count as u16).to_be_bytes());
    let mut cur_off = mdat_start as u32;
    for it in &items[..item_count] {
        let len = (it.prefix.len() + it.body.len()) as u32;
        out.extend_from_slice(&it.id.to_be_bytes());
        out.extend_from_slice(&0u16.to_be_bytes()); // data_reference_index
        out.extend_from_slice(&1u16.to_be_bytes()); // extent_count
        out.extend_from_slice(&cur_off.to_be_bytes());
        out.extend_from_slice(&len.to_be_bytes());
        cur_off += len;
    }

    // ISO/IEC 23008-12 `grpl`/`altr` entity group listing `tmap` ahead of `primary_id`
    // in decreasing order of preference (ISO/TS 21496-1 / AVIF tone-mapped image signaling).
    if let Some(tmap_id) = tmap_item_id {
        out.extend_from_slice(&36u32.to_be_bytes());
        out.extend_from_slice(b"grpl");
        out.extend_from_slice(&28u32.to_be_bytes());
        out.extend_from_slice(b"altr");
        out.extend_from_slice(&[0, 0, 0, 0]);
        out.extend_from_slice(&altr_group_id.to_be_bytes());
        out.extend_from_slice(&2u32.to_be_bytes());
        out.extend_from_slice(&u32::from(tmap_id).to_be_bytes());
        out.extend_from_slice(&u32::from(primary_id).to_be_bytes());
    }

    // mdat
    out.extend_from_slice(&mdat_box_len.to_be_bytes());
    out.extend_from_slice(b"mdat");
    for it in &items[..item_count] {
        out.extend_from_slice(it.prefix);
        out.extend_from_slice(it.body);
    }
    debug_assert_eq!(out.len(), total_len_u32 as usize);
    Ok(out)
}

// ============================================================================
// Animated all-intra `avis` ISOBMFF encoder
// ============================================================================

struct EncodedTrackPlan<'a> {
    track_id: u32,
    width: u16,
    height: u16,
    is_alpha: bool,
    prem_alpha_track: Option<u32>,
    descs: &'a [EncodedSampleDesc],
    icc: Option<&'a [u8]>,
    sample_sizes: &'a [u32],
    sample_descs: &'a [u32],
    delays: &'a [u32],
    media_duration: u64,
    movie_duration: u64,
    elst_box: Option<&'a [u8]>,
    data_offset: u32,
}

fn default_avif_sequence_options(sequence: &ImageSequence) -> AvifEncodeOptions {
    let mut opts = AvifEncodeOptions::default();
    if sequence
        .frames
        .iter()
        .any(|f| f.image.spec.format.sample_type == SampleType::U16)
    {
        opts.bit_depth = AvifBitDepth::Ten;
    }
    opts
}

/// Encode an [`ImageSequence`] as an all-intra animated AVIF (`avis`/`msf1`) container using
/// default [`AvifEncodeOptions`] (8-bit for `U8`, 10-bit when any frame is `U16`) and
/// [`ResourceBudget::default()`].
pub fn encode_avif_frames(sequence: &ImageSequence) -> ImgResult<Vec<u8>> {
    encode_avif_frames_inner(
        sequence,
        default_avif_sequence_options(sequence),
        &ResourceBudget::default(),
    )
}

/// Encode an [`ImageSequence`] as an all-intra animated AVIF (`avis`/`msf1`) container using
/// `opts` and [`ResourceBudget::default()`].
pub fn encode_avif_frames_with_options(
    sequence: &ImageSequence,
    opts: AvifEncodeOptions,
) -> ImgResult<Vec<u8>> {
    encode_avif_frames_inner(sequence, opts, &ResourceBudget::default())
}

pub(crate) fn encode_avif_frames_with_budget(
    sequence: &ImageSequence,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>> {
    encode_avif_frames_inner(sequence, default_avif_sequence_options(sequence), budget)
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn encode_avif_frames_with_bands(
    sequence: &ImageSequence,
    budget: &ResourceBudget,
    simd_enabled: bool,
    parallel: Option<(usize, &crate::sequence::SequenceBandExecutor<'_>)>,
) -> ImgResult<Vec<u8>> {
    encode_avif_frames_impl(
        sequence,
        default_avif_sequence_options(sequence),
        budget,
        simd_enabled,
        parallel,
    )
}

fn build_elst_and_duration(
    loop_count: LoopCount,
    media_duration: u64,
    budget: &ResourceBudget,
    live: &mut LiveBudget<'_>,
) -> ImgResult<(Option<Vec<u8>>, u64)> {
    let (repeat_flag, entry_count, seg_dur, movie_dur) = match loop_count {
        // ISO/IEC 14496-12 §§8.2.2.3/8.3.2.3/8.6.6.3: repeat a single-pass
        // edit segment against an all-1s indeterminate v1 mvhd/tkhd duration.
        LoopCount::Infinite if media_duration > 0 => (1u8, 1u32, media_duration, u64::MAX),
        LoopCount::Infinite => return Ok((None, 0u64)),
        LoopCount::Finite(1) => (0u8, 1u32, media_duration, media_duration),
        LoopCount::Finite(n) if media_duration > 0 => {
            let total = media_duration
                .checked_mul(u64::from(n))
                .filter(|&d| !is_indefinite_bmff_duration(1, d))
                .ok_or_else(|| {
                    ImgError::overflow(
                        "avis_movie_duration",
                        Some(media_duration),
                        Some(u64::from(n)),
                    )
                })?;
            (1u8, 1u32, media_duration, total)
        }
        LoopCount::Finite(n) if n <= MAX_ZERO_DURATION_ELST_LOOPS => {
            budget.check_ifd_entries(n)?;
            (0u8, n, 0u64, 0u64)
        }
        LoopCount::Finite(n) => {
            return Err(ImgError::unsupported(
                format!(
                    "animated AVIF cannot encode LoopCount::Finite({n}) with zero total duration (max {MAX_ZERO_DURATION_ELST_LOOPS})"
                ),
                None,
            ));
        }
    };
    let mut body = live.alloc_vec(4 + (entry_count as usize) * 20)?;
    body.extend_from_slice(&entry_count.to_be_bytes());
    for _ in 0..entry_count {
        body.extend_from_slice(&seg_dur.to_be_bytes());
        body.extend_from_slice(&0i64.to_be_bytes());
        body.extend_from_slice(&1i16.to_be_bytes());
        body.extend_from_slice(&0i16.to_be_bytes());
    }
    let bx = build_full_box(b"elst", 1, [0, 0, repeat_flag], &body, live)?;
    live.release_vec(body);
    Ok((Some(bx), movie_dur))
}

struct AvisPrimaryMeta<'a> {
    width: u32,
    height: u32,
    bit_depth: u8,
    color_desc: &'a EncodedSampleDesc,
    color_extent: (u32, u32),
    alpha: Option<(&'a EncodedSampleDesc, (u32, u32))>,
    premultiplied: bool,
    icc: Option<&'a [u8]>,
}

fn build_avis_meta(p: &AvisPrimaryMeta<'_>, live: &mut LiveBudget<'_>) -> ImgResult<Vec<u8>> {
    let mut meta = Vec::new();
    push_hdlr(&mut meta, b"pict", live)?;
    push_full_box(&mut meta, b"pitm", 0, [0, 0, 0], &1u16.to_be_bytes(), live)?;

    let item_count: u16 = if p.alpha.is_some() { 2 } else { 1 };
    let mut iinf = Vec::new();
    live.push_slice(&mut iinf, &item_count.to_be_bytes())?;
    push_infe_v2(&mut iinf, 1, [0, 0, 0], b"av01", None, live)?;
    if p.alpha.is_some() {
        push_infe_v2(&mut iinf, 2, [0, 0, 1], b"av01", None, live)?;
    }
    push_full_box(&mut meta, b"iinf", 0, [0, 0, 0], &iinf, live)?;
    live.release_vec(iinf);

    if p.alpha.is_some() {
        let mut iref = Vec::new();
        push_iref_entry_v0(&mut iref, b"auxl", 2, &[1], live)?;
        if p.premultiplied {
            push_iref_entry_v0(&mut iref, b"prem", 1, &[2], live)?;
        }
        push_full_box(&mut meta, b"iref", 0, [0, 0, 0], &iref, live)?;
        live.release_vec(iref);
    }

    let mut ipco = Vec::new();
    let mut prop_count = 0u8;
    push_ispe(&mut ipco, p.width, p.height, live)?;
    prop_count += 1;
    let ispe_idx = prop_count;
    push_pixi(&mut ipco, p.color_desc.is_mono(), p.bit_depth, live)?;
    prop_count += 1;
    let c_pixi_idx = prop_count;
    push_bmff_box(&mut ipco, b"av1C", &p.color_desc.av1c, live)?;
    prop_count += 1;
    let c_av1c_idx = prop_count;
    let mut c_assocs = [ispe_idx, c_pixi_idx, 0x80 | c_av1c_idx, 0, 0];
    let mut c_len = 3usize;
    if let Some(nclx) = p.color_desc.nclx {
        push_colr_nclx(&mut ipco, nclx, live)?;
        prop_count += 1;
        c_assocs[c_len] = prop_count;
        c_len += 1;
    }
    if let Some(icc) = p.icc {
        push_colr_prof(&mut ipco, icc, live)?;
        prop_count += 1;
        c_assocs[c_len] = prop_count;
        c_len += 1;
    }
    let a_assocs = if let Some((a_desc, _)) = p.alpha {
        push_pixi(&mut ipco, true, p.bit_depth, live)?;
        prop_count += 1;
        let a_pixi_idx = prop_count;
        push_bmff_box(&mut ipco, b"av1C", &a_desc.av1c, live)?;
        prop_count += 1;
        let a_av1c_idx = prop_count;
        push_urn_full_box(&mut ipco, b"auxC", ALPHA_URN_CICP, live)?;
        prop_count += 1;
        let auxc_idx = prop_count;
        Some([ispe_idx, a_pixi_idx, 0x80 | a_av1c_idx, 0x80 | auxc_idx])
    } else {
        None
    };

    let mut ipma = [0u8; 24];
    ipma[0..4].copy_from_slice(&u32::from(item_count).to_be_bytes());
    ipma[4..6].copy_from_slice(&1u16.to_be_bytes());
    ipma[6] = c_len as u8;
    ipma[7..7 + c_len].copy_from_slice(&c_assocs[..c_len]);
    let mut ipma_len = 7 + c_len;
    if let Some(aa) = a_assocs {
        ipma[ipma_len..ipma_len + 2].copy_from_slice(&2u16.to_be_bytes());
        ipma[ipma_len + 2] = aa.len() as u8;
        ipma[ipma_len + 3..ipma_len + 7].copy_from_slice(&aa);
        ipma_len += 7;
    }
    let mut iprp = live.alloc_vec(8 + ipco.len() + 12 + ipma_len)?;
    push_bmff_box(&mut iprp, b"ipco", &ipco, live)?;
    live.release_vec(ipco);
    push_full_box(&mut iprp, b"ipma", 0, [0, 0, 0], &ipma[..ipma_len], live)?;
    push_bmff_box(&mut meta, b"iprp", &iprp, live)?;
    live.release_vec(iprp);

    let mut iloc = [0u8; 32];
    iloc[0..2].copy_from_slice(&[0x44, 0x00]);
    iloc[2..4].copy_from_slice(&item_count.to_be_bytes());
    let mut pos = 4usize;
    for (id, (off, len)) in
        std::iter::once((1u16, p.color_extent)).chain(p.alpha.map(|(_, ext)| (2u16, ext)))
    {
        iloc[pos..pos + 2].copy_from_slice(&id.to_be_bytes());
        iloc[pos + 2..pos + 4].copy_from_slice(&0u16.to_be_bytes());
        iloc[pos + 4..pos + 6].copy_from_slice(&1u16.to_be_bytes());
        iloc[pos + 6..pos + 10].copy_from_slice(&off.to_be_bytes());
        iloc[pos + 10..pos + 14].copy_from_slice(&len.to_be_bytes());
        pos += 14;
    }
    push_full_box(&mut meta, b"iloc", 0, [0, 0, 0], &iloc[..pos], live)?;
    let out = build_full_box(b"meta", 0, [0, 0, 0], &meta, live)?;
    live.release_vec(meta);
    Ok(out)
}

fn build_avis_trak(plan: &EncodedTrackPlan<'_>, live: &mut LiveBudget<'_>) -> ImgResult<Vec<u8>> {
    let mut tkhd = [0u8; 92];
    tkhd[16..20].copy_from_slice(&plan.track_id.to_be_bytes());
    tkhd[24..32].copy_from_slice(&plan.movie_duration.to_be_bytes());
    tkhd[48..84].copy_from_slice(&ISOBMFF_IDENTITY_MATRIX);
    tkhd[84..88].copy_from_slice(&(u32::from(plan.width) << 16).to_be_bytes());
    tkhd[88..92].copy_from_slice(&(u32::from(plan.height) << 16).to_be_bytes());

    let mut trak = Vec::new();
    push_full_box(&mut trak, b"tkhd", 1, [0, 0, 1], &tkhd, live)?;
    if plan.is_alpha {
        let mut auxl = [0u8; 12];
        auxl[0..4].copy_from_slice(&12u32.to_be_bytes());
        auxl[4..8].copy_from_slice(b"auxl");
        auxl[8..12].copy_from_slice(&1u32.to_be_bytes());
        push_bmff_box(&mut trak, b"tref", &auxl, live)?;
    } else if let Some(aid) = plan.prem_alpha_track {
        let mut prem = [0u8; 12];
        prem[0..4].copy_from_slice(&12u32.to_be_bytes());
        prem[4..8].copy_from_slice(b"prem");
        prem[8..12].copy_from_slice(&aid.to_be_bytes());
        push_bmff_box(&mut trak, b"tref", &prem, live)?;
    }
    if let Some(elst) = plan.elst_box {
        push_bmff_box(&mut trak, b"edts", elst, live)?;
    }

    let mut mdhd = [0u8; 32];
    mdhd[16..20].copy_from_slice(&AVIS_TIMESCALE_MS.to_be_bytes());
    mdhd[20..28].copy_from_slice(&plan.media_duration.to_be_bytes());
    mdhd[28..30].copy_from_slice(&0x55c4u16.to_be_bytes()); // `und`

    let mut stsd = Vec::new();
    live.push_slice(&mut stsd, &(plan.descs.len() as u32).to_be_bytes())?;
    for desc in plan.descs {
        let mut vse = live.alloc_filled(78, 0u8)?;
        vse[6..8].copy_from_slice(&1u16.to_be_bytes());
        vse[24..26].copy_from_slice(&plan.width.to_be_bytes());
        vse[26..28].copy_from_slice(&plan.height.to_be_bytes());
        vse[28..32].copy_from_slice(&0x0048_0000u32.to_be_bytes());
        vse[32..36].copy_from_slice(&0x0048_0000u32.to_be_bytes());
        vse[40..42].copy_from_slice(&1u16.to_be_bytes());
        vse[74..76].copy_from_slice(&0x0018u16.to_be_bytes());
        vse[76..78].copy_from_slice(&0xffffu16.to_be_bytes());
        push_bmff_box(&mut vse, b"av1C", &desc.av1c, live)?;
        if let Some(nclx) = desc.nclx {
            push_colr_nclx(&mut vse, nclx, live)?;
        }
        if let Some(icc) = plan.icc {
            push_colr_prof(&mut vse, icc, live)?;
        }
        if plan.is_alpha {
            push_urn_full_box(&mut vse, b"auxi", ALPHA_URN_CICP, live)?;
        }
        push_full_box(&mut vse, b"ccst", 0, [0, 0, 0], &[0xC0, 0, 0, 0], live)?;
        push_bmff_box(&mut stsd, b"av01", &vse, live)?;
        live.release_vec(vse);
    }

    let mut stts_runs: Vec<(u32, u32)> = Vec::new();
    for &d in plan.delays {
        if let Some(last) = stts_runs.last_mut()
            && last.1 == d
        {
            last.0 += 1;
        } else {
            live.push_item(&mut stts_runs, (1, d))?;
        }
    }
    let mut stts = live.alloc_vec(4 + stts_runs.len() * 8)?;
    stts.extend_from_slice(&(stts_runs.len() as u32).to_be_bytes());
    for &(cnt, delta) in &stts_runs {
        stts.extend_from_slice(&cnt.to_be_bytes());
        stts.extend_from_slice(&delta.to_be_bytes());
    }
    live.release_vec(stts_runs);

    // Group contiguous samples sharing a sample description into one chunk each.
    let mut stsc_runs: Vec<(u32, u32, u32)> = Vec::new();
    let mut chunk_offsets: Vec<u32> = Vec::new();
    let mut rel_off = 0u32;
    for (&sz, &desc_idx) in plan.sample_sizes.iter().zip(plan.sample_descs.iter()) {
        if let Some(last) = stsc_runs.last_mut()
            && last.2 == desc_idx
        {
            last.1 += 1;
        } else {
            let chunk_num = (chunk_offsets.len() + 1) as u32;
            let abs_off = plan.data_offset.checked_add(rel_off).ok_or_else(|| {
                ImgError::overflow(
                    "avis_chunk_offset",
                    Some(u64::from(plan.data_offset)),
                    Some(u64::from(rel_off)),
                )
            })?;
            live.push_item(&mut chunk_offsets, abs_off)?;
            live.push_item(&mut stsc_runs, (chunk_num, 1, desc_idx))?;
        }
        rel_off = rel_off.checked_add(sz).ok_or_else(|| {
            ImgError::overflow(
                "avis_track_bytes",
                Some(u64::from(rel_off)),
                Some(u64::from(sz)),
            )
        })?;
    }
    let mut stsc = live.alloc_vec(4 + stsc_runs.len() * 12)?;
    stsc.extend_from_slice(&(stsc_runs.len() as u32).to_be_bytes());
    for &(fc, spc, sdi) in &stsc_runs {
        stsc.extend_from_slice(&fc.to_be_bytes());
        stsc.extend_from_slice(&spc.to_be_bytes());
        stsc.extend_from_slice(&sdi.to_be_bytes());
    }
    live.release_vec(stsc_runs);

    let mut stsz = live.alloc_vec(8 + plan.sample_sizes.len() * 4)?;
    stsz.extend_from_slice(&0u32.to_be_bytes());
    stsz.extend_from_slice(&(plan.sample_sizes.len() as u32).to_be_bytes());
    for &sz in plan.sample_sizes {
        stsz.extend_from_slice(&sz.to_be_bytes());
    }

    let mut stco = live.alloc_vec(4 + chunk_offsets.len() * 4)?;
    stco.extend_from_slice(&(chunk_offsets.len() as u32).to_be_bytes());
    for &off in &chunk_offsets {
        stco.extend_from_slice(&off.to_be_bytes());
    }
    live.release_vec(chunk_offsets);

    let mut stbl = Vec::new();
    push_full_box(&mut stbl, b"stsd", 0, [0, 0, 0], &stsd, live)?;
    live.release_vec(stsd);
    push_full_box(&mut stbl, b"stts", 0, [0, 0, 0], &stts, live)?;
    live.release_vec(stts);
    push_full_box(&mut stbl, b"stsc", 0, [0, 0, 0], &stsc, live)?;
    live.release_vec(stsc);
    push_full_box(&mut stbl, b"stsz", 0, [0, 0, 0], &stsz, live)?;
    live.release_vec(stsz);
    push_full_box(&mut stbl, b"stco", 0, [0, 0, 0], &stco, live)?;
    live.release_vec(stco);

    // dinf -> dref(v0, count=1) -> url (v0, flags=1, empty).
    let dref_box: [u8; 28] = [
        0, 0, 0, 28, b'd', b'r', b'e', b'f', 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 12, b'u', b'r', b'l',
        b' ', 0, 0, 0, 1,
    ];
    let mut minf = Vec::new();
    if plan.is_alpha {
        push_full_box(&mut minf, b"nmhd", 0, [0, 0, 0], &[], live)?;
    } else {
        push_full_box(&mut minf, b"vmhd", 0, [0, 0, 1], &[0u8; 8], live)?;
    }
    push_bmff_box(&mut minf, b"dinf", &dref_box, live)?;
    push_bmff_box(&mut minf, b"stbl", &stbl, live)?;
    live.release_vec(stbl);

    let mut mdia = Vec::new();
    push_full_box(&mut mdia, b"mdhd", 1, [0, 0, 0], &mdhd, live)?;
    push_hdlr(
        &mut mdia,
        if plan.is_alpha { b"auxv" } else { b"pict" },
        live,
    )?;
    push_bmff_box(&mut mdia, b"minf", &minf, live)?;
    live.release_vec(minf);
    push_bmff_box(&mut trak, b"mdia", &mdia, live)?;
    live.release_vec(mdia);

    let out = build_bmff_box(b"trak", &trak, live)?;
    live.release_vec(trak);
    Ok(out)
}

fn build_avis_moov(
    movie_duration: u64,
    color_plan: &EncodedTrackPlan<'_>,
    alpha_plan: Option<&EncodedTrackPlan<'_>>,
    live: &mut LiveBudget<'_>,
) -> ImgResult<Vec<u8>> {
    let mut mvhd = [0u8; 108];
    mvhd[16..20].copy_from_slice(&AVIS_TIMESCALE_MS.to_be_bytes());
    mvhd[20..28].copy_from_slice(&movie_duration.to_be_bytes());
    mvhd[28..32].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    mvhd[44..80].copy_from_slice(&ISOBMFF_IDENTITY_MATRIX);
    let next_id: u32 = if alpha_plan.is_some() { 3 } else { 2 };
    mvhd[104..108].copy_from_slice(&next_id.to_be_bytes());

    let mut moov = Vec::new();
    push_full_box(&mut moov, b"mvhd", 1, [0, 0, 0], &mvhd, live)?;
    let c_trak = build_avis_trak(color_plan, live)?;
    live.push_slice(&mut moov, &c_trak)?;
    live.release_vec(c_trak);
    if let Some(ap) = alpha_plan {
        let a_trak = build_avis_trak(ap, live)?;
        live.push_slice(&mut moov, &a_trak)?;
        live.release_vec(a_trak);
    }
    let out = build_bmff_box(b"moov", &moov, live)?;
    live.release_vec(moov);
    Ok(out)
}

fn intern_sample_desc(
    descs: &mut Vec<EncodedSampleDesc>,
    desc: EncodedSampleDesc,
    live: &mut LiveBudget<'_>,
) -> ImgResult<u32> {
    if let Some(pos) = descs.iter().position(|&d| d == desc) {
        Ok((pos + 1) as u32)
    } else {
        live.push_item(descs, desc)?;
        Ok(descs.len() as u32)
    }
}

fn encode_avif_frames_inner(
    sequence: &ImageSequence,
    opts: AvifEncodeOptions,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>> {
    encode_avif_frames_impl(
        sequence,
        opts,
        budget,
        #[cfg(not(target_arch = "wasm32"))]
        false,
        #[cfg(not(target_arch = "wasm32"))]
        None,
    )
}

#[cfg(not(target_arch = "wasm32"))]
fn pack_sample_desc(d: EncodedSampleDesc) -> [u8; 12] {
    let mut out = [0u8; 12];
    out[0..4].copy_from_slice(&d.av1c);
    if let Some(n) = d.nclx {
        out[4] = 1;
        out[5] = u8::from(n.full_range);
        out[6..8].copy_from_slice(&n.primaries.to_le_bytes());
        out[8..10].copy_from_slice(&n.transfer.to_le_bytes());
        out[10..12].copy_from_slice(&n.matrix.to_le_bytes());
    }
    out
}

#[cfg(not(target_arch = "wasm32"))]
fn unpack_sample_desc(b: &[u8]) -> EncodedSampleDesc {
    let av1c = [b[0], b[1], b[2], b[3]];
    let nclx = if b[4] != 0 {
        Some(NclxColor {
            primaries: u16::from_le_bytes([b[6], b[7]]),
            transfer: u16::from_le_bytes([b[8], b[9]]),
            matrix: u16::from_le_bytes([b[10], b[11]]),
            full_range: b[5] != 0,
        })
    } else {
        None
    };
    EncodedSampleDesc { av1c, nclx }
}

#[cfg(not(target_arch = "wasm32"))]
fn avif_frames_same_input(
    a: &crate::ImageFrame,
    b: &crate::ImageFrame,
    opts: AvifEncodeOptions,
    simd_enabled: bool,
) -> bool {
    let sa = &a.image.spec;
    let sb = &b.image.spec;
    sa.width == sb.width
        && sa.height == sb.height
        && sa.format == sb.format
        && sa.color.alpha == sb.color.alpha
        && resolve_color_config(sa, opts) == resolve_color_config(sb, opts)
        && crate::sequence::frame_bytes_equal(&a.image.data, &b.image.data, simd_enabled)
}

#[cfg(not(target_arch = "wasm32"))]
fn try_encode_avif_frames_parallel(
    sequence: &ImageSequence,
    opts: AvifEncodeOptions,
    simd_enabled: bool,
    max_workers: usize,
    exec: &crate::sequence::SequenceBandExecutor<'_>,
    live: &mut LiveBudget<'_>,
) -> ImgResult<Option<Vec<EncodedFrameParts>>> {
    let n = sequence.frames.len();
    if n < 2 || max_workers < 2 {
        return Ok(None);
    }
    let mut unique_indices = Vec::with_capacity(n);
    let mut frame_to_unique = Vec::with_capacity(n);
    for (i, frame) in sequence.frames.iter().enumerate() {
        if i > 0 && avif_frames_same_input(&sequence.frames[i - 1], frame, opts, simd_enabled) {
            frame_to_unique.push(unique_indices.len() - 1);
        } else {
            frame_to_unique.push(unique_indices.len());
            unique_indices.push(i);
        }
    }
    let u = unique_indices.len();
    if u < 2 {
        return Ok(None);
    }
    let rem_live = live.remaining();
    let rem_total = live.budget().max_total_bytes.saturating_sub(live.total());
    let per_live = rem_live / (u as u64);
    let per_total = rem_total / (u as u64);
    let px = u64::from(sequence.width) * u64::from(sequence.height);
    if per_live < px.saturating_add(65_536) || per_total < px.saturating_add(65_536) {
        return Ok(None);
    }
    let mut worker_budget = live.budget().clone();
    worker_budget.max_live_bytes = per_live;
    worker_budget.max_total_bytes = per_total;
    let mut slots: Vec<crate::sequence::SequenceBandSlot> =
        (0..u).map(|_| Default::default()).collect();
    {
        let mut bands: Vec<&mut [crate::sequence::SequenceBandSlot]> =
            slots.chunks_mut(1).collect();
        let frame_exec = AvifEncodeExec {
            simd_enabled,
            tiles: AvifTileGrid::SINGLE,
            parallel: None,
        };
        let task = |idx: usize, band: &mut [crate::sequence::SequenceBandSlot]| -> ImgResult<()> {
            let slot = &mut band[0];
            let frame = &sequence.frames[unique_indices[idx]];
            let mut wlive = LiveBudget::new(&worker_budget);
            match encode_frame_parts(
                &frame.image.spec,
                &frame.image.data,
                opts,
                false,
                frame.delay_ms,
                frame_exec,
                &mut wlive,
            ) {
                Ok(parts) => {
                    slot.meta[0..12].copy_from_slice(&pack_sample_desc(parts.color_desc));
                    slot.bytes = parts.color_obu;
                    if let Some((a_obu, a_desc)) = parts.alpha {
                        slot.flag = true;
                        slot.meta[12..24].copy_from_slice(&pack_sample_desc(a_desc));
                        slot.aux = a_obu;
                    }
                    slot.total_bytes = wlive.total();
                    Ok(())
                }
                Err(ImgError::BudgetExceeded { .. }) => {
                    slot.budget_hit = true;
                    Ok(())
                }
                Err(e) => Err(e),
            }
        };
        exec(&mut bands, &task)?;
    }
    if slots.iter().any(|s| s.budget_hit) {
        return Ok(None);
    }
    let mut unique_parts: Vec<Option<EncodedFrameParts>> = Vec::with_capacity(u);
    for slot in slots {
        let held = (slot.bytes.capacity() as u64).saturating_add(slot.aux.capacity() as u64);
        live.merge_worker(held, slot.total_bytes)?;
        let color_desc = unpack_sample_desc(&slot.meta[0..12]);
        let alpha = if slot.flag {
            Some((slot.aux, unpack_sample_desc(&slot.meta[12..24])))
        } else {
            None
        };
        unique_parts.push(Some(EncodedFrameParts {
            color_obu: slot.bytes,
            color_desc,
            alpha,
            delay_ms: 0,
        }));
    }
    let mut out = live.alloc_vec(n)?;
    for (i, &uidx) in frame_to_unique.iter().enumerate() {
        let delay_ms = sequence.frames[i].delay_ms;
        if let Some(mut parts) = unique_parts[uidx].take() {
            parts.delay_ms = delay_ms;
            out.push(parts);
        } else {
            let prev: &EncodedFrameParts = &out[i - 1];
            let color_obu = live.clone_bytes(&prev.color_obu)?;
            let alpha = match &prev.alpha {
                Some((a, d)) => Some((live.clone_bytes(a)?, *d)),
                None => None,
            };
            out.push(EncodedFrameParts {
                color_obu,
                color_desc: prev.color_desc,
                alpha,
                delay_ms,
            });
        }
    }
    Ok(Some(out))
}

fn encode_avif_frames_impl(
    sequence: &ImageSequence,
    opts: AvifEncodeOptions,
    budget: &ResourceBudget,
    #[cfg(not(target_arch = "wasm32"))] simd_enabled: bool,
    #[cfg(not(target_arch = "wasm32"))] parallel: Option<(
        usize,
        &crate::sequence::SequenceBandExecutor<'_>,
    )>,
) -> ImgResult<Vec<u8>> {
    validate_encode_sequence(sequence, budget)?;
    validate_avif_encode_options(opts)?;
    let (Ok(w16), Ok(h16)) = (
        u16::try_from(sequence.width),
        u16::try_from(sequence.height),
    ) else {
        return Err(ImgError::unsupported(
            format!(
                "animated AVIF dimensions {}x{} exceed 65535",
                sequence.width, sequence.height
            ),
            None,
        ));
    };

    let mut media_duration = 0u64;
    for (idx, frame) in sequence.frames.iter().enumerate() {
        let spec = &frame.image.spec;
        if frame.x_offset != 0
            || frame.y_offset != 0
            || spec.width != sequence.width
            || spec.height != sequence.height
        {
            return Err(ImgError::unsupported(
                format!(
                    "animated AVIF encoder requires full-canvas frames at offset (0, 0) (frame {idx})"
                ),
                None,
            ));
        }
        if spec.format.is_planar
            || !matches!(spec.format.sample_type, SampleType::U8 | SampleType::U16)
            || !matches!(
                spec.format.layout,
                ChannelLayout::Gray
                    | ChannelLayout::GrayAlpha
                    | ChannelLayout::Rgb
                    | ChannelLayout::Rgba
            )
        {
            return Err(ImgError::unsupported(
                format!(
                    "animated AVIF encoder does not support frame {idx} format {:?}",
                    spec.format
                ),
                None,
            ));
        }
        media_duration = media_duration
            .checked_add(u64::from(frame.delay_ms))
            .ok_or_else(|| {
                ImgError::overflow(
                    "avis_media_duration",
                    Some(media_duration),
                    Some(u64::from(frame.delay_ms)),
                )
            })?;
    }

    let mut live = LiveBudget::new(budget);
    let (elst_box, movie_duration) =
        build_elst_and_duration(sequence.loop_count, media_duration, budget, &mut live)?;
    let icc = sequence.frames[0]
        .image
        .spec
        .color
        .icc_profile
        .as_deref()
        .filter(|b| !b.is_empty());
    if let Some(icc_bytes) = icc {
        budget.check_metadata_bytes(icc_bytes.len() as u64)?;
    }

    #[cfg(not(target_arch = "wasm32"))]
    let par_encoded = if let Some((max_workers, exec)) = parallel {
        try_encode_avif_frames_parallel(sequence, opts, simd_enabled, max_workers, exec, &mut live)?
    } else {
        None
    };
    #[cfg(target_arch = "wasm32")]
    let par_encoded: Option<Vec<EncodedFrameParts>> = None;

    let mut mdat_bytes = 0u64;
    let mut encoded = if let Some(parts_vec) = par_encoded {
        for parts in &parts_vec {
            let frame_bytes = (parts.color_obu.len() as u64)
                .saturating_add(parts.alpha.as_ref().map_or(0, |(a, _)| a.len() as u64));
            mdat_bytes = mdat_bytes.checked_add(frame_bytes).ok_or_else(|| {
                ImgError::overflow("avis_mdat_bytes", Some(mdat_bytes), Some(frame_bytes))
            })?;
            budget.check_alloc_bytes(mdat_bytes)?;
        }
        parts_vec
    } else {
        let mut encoded: Vec<EncodedFrameParts> = live.alloc_vec(sequence.frames.len())?;
        for (i, frame) in sequence.frames.iter().enumerate() {
            #[cfg(not(target_arch = "wasm32"))]
            let parts = if i > 0
                && avif_frames_same_input(&sequence.frames[i - 1], frame, opts, simd_enabled)
            {
                let prev = &encoded[i - 1];
                let color_obu = live.clone_bytes(&prev.color_obu)?;
                let alpha = match &prev.alpha {
                    Some((a, d)) => Some((live.clone_bytes(a)?, *d)),
                    None => None,
                };
                EncodedFrameParts {
                    color_obu,
                    color_desc: prev.color_desc,
                    alpha,
                    delay_ms: frame.delay_ms,
                }
            } else {
                encode_frame_parts(
                    &frame.image.spec,
                    &frame.image.data,
                    opts,
                    false,
                    frame.delay_ms,
                    AvifEncodeExec {
                        simd_enabled,
                        tiles: AvifTileGrid::SINGLE,
                        parallel: None,
                    },
                    &mut live,
                )?
            };
            #[cfg(target_arch = "wasm32")]
            let parts = {
                let _ = i;
                encode_frame_parts(
                    &frame.image.spec,
                    &frame.image.data,
                    opts,
                    false,
                    frame.delay_ms,
                    &mut live,
                )?
            };
            let frame_bytes = (parts.color_obu.len() as u64)
                .saturating_add(parts.alpha.as_ref().map_or(0, |(a, _)| a.len() as u64));
            mdat_bytes = mdat_bytes.checked_add(frame_bytes).ok_or_else(|| {
                ImgError::overflow("avis_mdat_bytes", Some(mdat_bytes), Some(frame_bytes))
            })?;
            budget.check_alloc_bytes(mdat_bytes)?;
            encoded.push(parts);
        }
        encoded
    };

    let has_alpha = encoded.iter().any(|f| f.alpha.is_some());
    let premultiplied = has_alpha
        && sequence
            .frames
            .iter()
            .filter(|f| {
                matches!(
                    f.image.spec.format.layout,
                    ChannelLayout::GrayAlpha | ChannelLayout::Rgba
                )
            })
            .all(|f| f.image.spec.color.alpha == AlphaMode::Premultiplied);
    if has_alpha && encoded.iter().any(|f| f.alpha.is_none()) {
        let (opaque_obu, opaque_desc) =
            encode_opaque_alpha_sample(sequence.width, sequence.height, opts.bit_depth, &mut live)?;
        for f in &mut encoded {
            if f.alpha.is_none() {
                mdat_bytes = mdat_bytes
                    .checked_add(opaque_obu.len() as u64)
                    .ok_or_else(|| {
                        ImgError::overflow(
                            "avis_mdat_bytes",
                            Some(mdat_bytes),
                            Some(opaque_obu.len() as u64),
                        )
                    })?;
                budget.check_alloc_bytes(mdat_bytes)?;
                let copy = live.clone_bytes(&opaque_obu)?;
                f.alpha = Some((copy, opaque_desc));
            }
        }
        live.release_vec(opaque_obu);
    }

    let mut color_descs = Vec::new();
    let mut color_sizes = live.alloc_vec(encoded.len())?;
    let mut color_desc_ids = live.alloc_vec(encoded.len())?;
    let mut delays = live.alloc_vec(encoded.len())?;
    let mut color_total = 0u32;
    let mut alpha_descs = Vec::new();
    let mut alpha_sizes = live.alloc_vec(if has_alpha { encoded.len() } else { 0 })?;
    let mut alpha_desc_ids = live.alloc_vec(if has_alpha { encoded.len() } else { 0 })?;
    for f in &encoded {
        let csz = u32::try_from(f.color_obu.len()).map_err(|_| {
            ImgError::overflow("avis_sample_size", Some(f.color_obu.len() as u64), None)
        })?;
        color_total = color_total.checked_add(csz).ok_or_else(|| {
            ImgError::overflow(
                "avis_color_total",
                Some(u64::from(color_total)),
                Some(u64::from(csz)),
            )
        })?;
        color_sizes.push(csz);
        color_desc_ids.push(intern_sample_desc(
            &mut color_descs,
            f.color_desc,
            &mut live,
        )?);
        delays.push(f.delay_ms);
        if let Some((ref a_obu, a_desc)) = f.alpha {
            let asz = u32::try_from(a_obu.len()).map_err(|_| {
                ImgError::overflow("avis_alpha_size", Some(a_obu.len() as u64), None)
            })?;
            alpha_sizes.push(asz);
            alpha_desc_ids.push(intern_sample_desc(&mut alpha_descs, a_desc, &mut live)?);
        }
    }
    let total_meta = icc
        .map_or(0u64, |b| {
            (b.len() as u64).saturating_mul((1 + color_descs.len()) as u64)
        })
        .saturating_add(if has_alpha {
            ((ALPHA_URN_CICP.len() + 1) as u64).saturating_mul((1 + alpha_descs.len()) as u64)
        } else {
            0
        });
    if total_meta > 0 {
        budget.check_metadata_bytes(total_meta)?;
    }

    let bit_depth = bit_depth_u8(opts.bit_depth);
    let profile_brand = select_profile_brand(
        color_descs
            .first()
            .into_iter()
            .chain(alpha_descs.first())
            .map(|d| d.av1c.as_slice()),
        color_descs
            .iter()
            .chain(alpha_descs.iter())
            .map(|d| d.av1c.as_slice()),
    );
    let mut ftyp_buf = [0u8; 40];
    let ftyp_len = if profile_brand.is_some() { 40 } else { 36 };
    ftyp_buf[0..4].copy_from_slice(&(ftyp_len as u32).to_be_bytes());
    ftyp_buf[4..8].copy_from_slice(b"ftyp");
    ftyp_buf[8..12].copy_from_slice(b"avis");
    ftyp_buf[12..16].copy_from_slice(&0u32.to_be_bytes());
    for (i, brand) in [b"avis", b"msf1", b"avif", b"mif1", b"miaf"]
        .iter()
        .enumerate()
    {
        ftyp_buf[16 + i * 4..20 + i * 4].copy_from_slice(*brand);
    }
    if let Some(brand) = profile_brand {
        ftyp_buf[36..40].copy_from_slice(brand);
    }

    let assemble_headers = |color_off: u32,
                            alpha_off: u32,
                            live: &mut LiveBudget<'_>|
     -> ImgResult<(Vec<u8>, Vec<u8>)> {
        let primary = AvisPrimaryMeta {
            width: sequence.width,
            height: sequence.height,
            bit_depth,
            color_desc: &encoded[0].color_desc,
            color_extent: (color_off, color_sizes[0]),
            alpha: encoded[0]
                .alpha
                .as_ref()
                .map(|(_, d)| (d, (alpha_off, alpha_sizes[0]))),
            premultiplied,
            icc,
        };
        let meta = build_avis_meta(&primary, live)?;
        let color_plan = EncodedTrackPlan {
            track_id: 1,
            width: w16,
            height: h16,
            is_alpha: false,
            prem_alpha_track: premultiplied.then_some(2),
            descs: &color_descs,
            icc,
            sample_sizes: &color_sizes,
            sample_descs: &color_desc_ids,
            delays: &delays,
            media_duration,
            movie_duration,
            elst_box: elst_box.as_deref(),
            data_offset: color_off,
        };
        let alpha_plan = has_alpha.then_some(EncodedTrackPlan {
            track_id: 2,
            width: w16,
            height: h16,
            is_alpha: true,
            prem_alpha_track: None,
            descs: &alpha_descs,
            icc: None,
            sample_sizes: &alpha_sizes,
            sample_descs: &alpha_desc_ids,
            delays: &delays,
            media_duration,
            movie_duration,
            elst_box: elst_box.as_deref(),
            data_offset: alpha_off,
        });
        let moov = build_avis_moov(movie_duration, &color_plan, alpha_plan.as_ref(), live)?;
        Ok((meta, moov))
    };

    let (draft_meta_len, draft_moov_len) = {
        let (draft_meta, draft_moov) = assemble_headers(0, 0, &mut live)?;
        let lens = (draft_meta.len(), draft_moov.len());
        live.release_vec(draft_meta);
        live.release_vec(draft_moov);
        lens
    };
    let mdat_data_off_u64 = (ftyp_len as u64)
        .checked_add(draft_meta_len as u64)
        .and_then(|v| v.checked_add(draft_moov_len as u64))
        .and_then(|v| v.checked_add(8))
        .ok_or_else(|| ImgError::overflow("avis_header_size", None, None))?;
    let total_len_u64 = mdat_data_off_u64.checked_add(mdat_bytes).ok_or_else(|| {
        ImgError::overflow("avis_total_size", Some(mdat_data_off_u64), Some(mdat_bytes))
    })?;
    let _ = u32::try_from(total_len_u64)
        .map_err(|_| ImgError::overflow("avis_total_size_u32", Some(total_len_u64), None))?;
    let peak_len_u64 = total_len_u64.checked_add(mdat_bytes).ok_or_else(|| {
        ImgError::overflow(
            "avis_encode_peak_bytes",
            Some(total_len_u64),
            Some(mdat_bytes),
        )
    })?;
    budget.check_alloc_bytes(peak_len_u64)?;

    let color_off = mdat_data_off_u64 as u32;
    let alpha_off = color_off + color_total;
    let (meta, moov) = assemble_headers(color_off, alpha_off, &mut live)?;
    debug_assert_eq!(meta.len(), draft_meta_len);
    debug_assert_eq!(moov.len(), draft_moov_len);

    let mdat_box_len = (mdat_bytes + 8) as u32;
    let mut out = live.alloc_vec(total_len_u64 as usize)?;
    out.extend_from_slice(&ftyp_buf[..ftyp_len]);
    out.extend_from_slice(&meta);
    live.release_vec(meta);
    out.extend_from_slice(&moov);
    live.release_vec(moov);
    out.extend_from_slice(&mdat_box_len.to_be_bytes());
    out.extend_from_slice(b"mdat");
    for f in &encoded {
        out.extend_from_slice(&f.color_obu);
    }
    if has_alpha {
        for f in &encoded {
            if let Some((ref a_obu, _)) = f.alpha {
                out.extend_from_slice(a_obu);
            }
        }
    }
    Ok(out)
}

/// Encode a `Gray` or `Rgb` (`U8`/`U16`) gain-map image into a raw still-picture
/// AV1 OBU bitstream and its 4-byte `av1C` configuration record under `budget`.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn encode_av1_gain_map_item(
    spec: &ImageSpec,
    data: &[u8],
    opts: AvifEncodeOptions,
    budget: &ResourceBudget,
) -> ImgResult<(Vec<u8>, [u8; 4])> {
    if spec.width == 0 || spec.height == 0 {
        return Err(ImgError::malformed(
            "AVIF gain-map encoder requires non-zero dimensions",
            None,
        ));
    }
    validate_avif_encode_options(opts)?;
    budget.validate()?;
    let _ = budget.check_dimensions(spec.width, spec.height)?;
    if spec.width > AV1_MAX_DIMENSION || spec.height > AV1_MAX_DIMENSION {
        return Err(ImgError::unsupported(
            format!(
                "AVIF gain-map dimensions {}x{} exceed AV1 maximum {AV1_MAX_DIMENSION}",
                spec.width, spec.height
            ),
            None,
        ));
    }
    if spec.format.is_planar {
        return Err(ImgError::unsupported(
            "AVIF gain-map encoder requires interleaved pixels",
            None,
        ));
    }
    if !matches!(spec.format.layout, ChannelLayout::Gray | ChannelLayout::Rgb) {
        return Err(ImgError::unsupported(
            format!(
                "AVIF gain-map encoder requires Gray or Rgb layout, got {:?}",
                spec.format.layout
            ),
            None,
        ));
    }
    let expected = spec.buffer_bytes()?;
    if data.len() != expected {
        return Err(ImgError::malformed_bounds(
            "AVIF gain-map input byte length mismatch",
            None,
            expected as u64,
            data.len() as u64,
        ));
    }
    validate_avif_pixel_format(spec.format)?;
    let mut live = LiveBudget::new(budget);
    let parts = encode_frame_parts(
        spec,
        data,
        opts,
        true,
        0,
        #[cfg(not(target_arch = "wasm32"))]
        AvifEncodeExec::default(),
        &mut live,
    )?;
    Ok((parts.color_obu, parts.color_desc.av1c))
}
