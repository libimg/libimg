//! Unified multi-frame animation and multi-page image sequence API spanning `GIF`, `APNG`,
//! animated `WebP`, animated `AVIF` (`avis`), and multi-page `TIFF`.

use libimg_core::{BudgetKind, ImgError, ImgResult, ResourceBudget};
use libimg_io::{ByteSource, IoSnapshot, MeteredSource};
use serde::{Deserialize, Serialize};

use crate::{
    CodecFormat, ContainerKind, DecodedImage, PREFLIGHT_HEADER_WINDOW,
    check_container_prefix_preflight, resolve_container_format, sequence_format_for_container,
    sniff_container,
};

/// Frame disposal method applied to the frame rectangle after displaying a frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FrameDisposal {
    /// Leave the rendered frame contents on the canvas for the next frame.
    #[default]
    None,
    /// Clear the frame rectangle to transparent black / background before the next frame.
    Background,
    /// Restore the frame rectangle to the canvas contents prior to rendering this frame.
    Previous,
}

/// Frame blending mode used when compositing a frame onto the canvas.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FrameBlend {
    /// Overwrite the destination rectangle (including alpha).
    #[default]
    Source,
    /// Alpha-composite the frame over the existing canvas contents (Porter-Duff `Over`).
    Over,
}

/// Animation playback loop count.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LoopCount {
    /// Repeat indefinitely.
    #[default]
    Infinite,
    /// Play the sequence a finite number of times (`Finite(1)` plays once).
    Finite(u32),
}

impl LoopCount {
    /// Play once (no repeat).
    pub const ONCE: Self = Self::Finite(1);
}

/// A single frame (or document page) inside an [`ImageSequence`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageFrame {
    /// Decoded pixel raster for this frame (composited full-canvas on decode for `GIF`, `APNG`,
    /// and `WebP`; individual page raster for `TIFF`; may be a sub-rectangle on encode for
    /// `APNG` and `WebP`).
    pub image: DecodedImage,
    /// Display duration in milliseconds (`0` for static images and `TIFF` pages).
    pub delay_ms: u32,
    /// Disposal operation signaled for this frame.
    pub disposal: FrameDisposal,
    /// Blend operation signaled for this frame.
    pub blend: FrameBlend,
    /// Horizontal offset of this frame rectangle within the canvas (pixels).
    pub x_offset: u32,
    /// Vertical offset of this frame rectangle within the canvas (pixels).
    pub y_offset: u32,
}

impl ImageFrame {
    /// Wrap a [`DecodedImage`] with default timing (`0 ms`), [`FrameDisposal::None`],
    /// [`FrameBlend::Source`], and `(0, 0)` offset.
    pub fn new(image: DecodedImage) -> Self {
        Self {
            image,
            delay_ms: 0,
            disposal: FrameDisposal::None,
            blend: FrameBlend::Source,
            x_offset: 0,
            y_offset: 0,
        }
    }

    /// Set the frame display duration in milliseconds.
    pub const fn with_delay_ms(mut self, delay_ms: u32) -> Self {
        self.delay_ms = delay_ms;
        self
    }

    /// Set the frame disposal method.
    pub const fn with_disposal(mut self, disposal: FrameDisposal) -> Self {
        self.disposal = disposal;
        self
    }

    /// Set the frame blend mode.
    pub const fn with_blend(mut self, blend: FrameBlend) -> Self {
        self.blend = blend;
        self
    }

    /// Set the frame `(x_offset, y_offset)` within the sequence canvas.
    pub const fn with_offset(mut self, x_offset: u32, y_offset: u32) -> Self {
        self.x_offset = x_offset;
        self.y_offset = y_offset;
        self
    }
}

/// Ordered sequence of animation frames or document pages.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageSequence {
    /// Logical canvas width in pixels (page 0 width for multi-page `TIFF`).
    pub width: u32,
    /// Logical canvas height in pixels (page 0 height for multi-page `TIFF`).
    pub height: u32,
    /// Playback loop count ([`LoopCount::ONCE`] for multi-page `TIFF` and static images).
    pub loop_count: LoopCount,
    /// Non-empty ordered list of frames or pages.
    pub frames: Vec<ImageFrame>,
}

impl ImageSequence {
    /// Construct a validated [`ImageSequence`] with explicit canvas dimensions and
    /// [`LoopCount::Infinite`].
    pub fn new(width: u32, height: u32, frames: Vec<ImageFrame>) -> ImgResult<Self> {
        if width == 0 || height == 0 {
            return Err(ImgError::malformed(
                "ImageSequence canvas dimensions must be strictly positive",
                None,
            ));
        }
        if frames.is_empty() {
            return Err(ImgError::malformed(
                "ImageSequence must contain at least one frame",
                None,
            ));
        }
        Ok(Self {
            width,
            height,
            loop_count: LoopCount::Infinite,
            frames,
        })
    }

    /// Construct a validated [`ImageSequence`] using frame 0's dimensions as the canvas size.
    pub fn from_frames(frames: Vec<ImageFrame>) -> ImgResult<Self> {
        let first = frames.first().ok_or_else(|| {
            ImgError::malformed("ImageSequence must contain at least one frame", None)
        })?;
        Self::new(first.image.width(), first.image.height(), frames)
    }

    /// Set the sequence loop count.
    pub const fn with_loop_count(mut self, loop_count: LoopCount) -> Self {
        self.loop_count = loop_count;
        self
    }

    /// Number of frames or pages in this sequence.
    #[inline]
    pub fn len(&self) -> usize {
        self.frames.len()
    }

    /// Returns `true` when the sequence has zero frames.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }

    /// Checked sum of all frame pixel buffer byte lengths.
    pub fn total_pixel_bytes(&self) -> ImgResult<u64> {
        let mut total = 0u64;
        for frame in &self.frames {
            let n = frame.image.spec.buffer_bytes_u64()?;
            total = total.checked_add(n).ok_or_else(|| {
                ImgError::overflow("sequence_total_pixel_bytes", Some(total), Some(n))
            })?;
        }
        Ok(total)
    }
}

/// Decode all frames or pages of a `GIF`, `PNG`/`APNG`, `WebP`, `AVIF` (`avis`/still/`unci`), or
/// `TIFF` container under `budget`, enforcing `budget.check_frames` and cumulative live-byte caps
/// before allocating frame buffers.
///
/// DNG containers (when the `dng` feature is enabled) are rejected with
/// [`ImgError::UnsupportedFeature`]; use `decode_dng` instead.
pub fn decode_frames(src: &[u8], budget: &ResourceBudget) -> ImgResult<ImageSequence> {
    decode_frames_with_simd(src, budget, false)
}

/// Same as [`decode_frames`], forwarding `simd_enabled` to multi-frame decoders that support
/// opt-in isolated `libimg-simd` kernels (PNG/APNG, WebP, and AVIF/`avis` when
/// `libimg-codec/simd` is enabled).
pub fn decode_frames_with_simd(
    src: &[u8],
    budget: &ResourceBudget,
    simd_enabled: bool,
) -> ImgResult<ImageSequence> {
    let _ = simd_enabled;
    budget.validate()?;
    if src.is_empty() {
        return Err(ImgError::malformed("empty input buffer", Some(0)));
    }
    budget.check_bytes_read(src.len() as u64)?;
    let container = sniff_container(src);
    if let Some(fmt) = resolve_container_format(container, src) {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(res) = dispatch_decode_sequence_fast(fmt, src, budget, simd_enabled, None) {
            return res;
        }
        return fmt
            .as_descriptor()
            .decode_sequence(src, budget, simd_enabled);
    }
    Err(ImgError::unsupported(
        format!(
            "multi-frame decode_frames does not support container {container:?} (or its codec feature is disabled)"
        ),
        Some(0),
    ))
}

/// Decode all frames or pages from any [`ByteSource`] under `budget`, running bounded prefix
/// preflight (`<= PREFLIGHT_HEADER_WINDOW`) before reading the remainder of the stream and
/// accounting for the buffered encoded bytes against `budget.max_live_bytes`.
pub fn decode_frames_source<S: ByteSource + ?Sized>(
    source: &S,
    budget: &ResourceBudget,
) -> ImgResult<(ImageSequence, IoSnapshot)> {
    decode_frames_source_with_simd(source, budget, false)
}

/// Same as [`decode_frames_source`], forwarding `simd_enabled` to [`decode_frames_with_simd`].
pub fn decode_frames_source_with_simd<S: ByteSource + ?Sized>(
    source: &S,
    budget: &ResourceBudget,
    simd_enabled: bool,
) -> ImgResult<(ImageSequence, IoSnapshot)> {
    budget.validate()?;
    if let Some(total) = source.len() {
        if total == 0 {
            return Err(ImgError::malformed("empty byte source", Some(0)));
        }
        budget.check_bytes_read(total)?;
    }

    let metered = MeteredSource::with_budget(BorrowSource(source), budget.clone());
    if let Some(slice) = source.as_slice() {
        let seq = decode_frames_with_simd(slice, budget, simd_enabled)?;
        metered.meter().record_read(0, slice.len() as u64);
        return Ok((seq, metered.meter().snapshot()));
    }

    let window_cap = usize::try_from(
        budget
            .max_bytes_read
            .min(budget.max_live_bytes)
            .min(PREFLIGHT_HEADER_WINDOW as u64),
    )
    .unwrap_or(PREFLIGHT_HEADER_WINDOW);
    let first_len = source.len().map_or(window_cap, |n| {
        usize::try_from(n).unwrap_or(window_cap).min(window_cap)
    });
    if first_len == 0 {
        return Err(ImgError::budget_exceeded(
            BudgetKind::BytesRead,
            budget.max_bytes_read,
            1,
        ));
    }
    let mut buf = vec![0u8; first_len];
    let n = read_source_chunk(&metered, 0, &mut buf)?;
    buf.truncate(n);
    if buf.is_empty() {
        return Err(ImgError::malformed("empty byte source", Some(0)));
    }

    let max_buf = budget.max_bytes_read.min(budget.max_live_bytes);
    let cap_kind = if budget.max_live_bytes < budget.max_bytes_read {
        BudgetKind::LiveBytes
    } else {
        BudgetKind::BytesRead
    };
    let is_complete = match source.len() {
        Some(total) => (buf.len() as u64) >= total,
        None => n < first_len,
    };
    let report = match check_container_prefix_preflight(&buf, is_complete, budget) {
        Ok(r) => r,
        Err(err)
            if !is_complete
                && !matches!(err, ImgError::BudgetExceeded { .. })
                && (buf.len() as u64) >= max_buf =>
        {
            return Err(ImgError::budget_exceeded(
                cap_kind,
                max_buf,
                (buf.len() as u64).saturating_add(1),
            ));
        }
        Err(err) => return Err(err),
    };
    let seq_supported = sequence_format_for_container(report.container).is_some_and(|fmt| {
        let desc = fmt.as_descriptor();
        desc.matches_container(report.container, &buf)
            && (report.container != ContainerKind::Isobmff || desc.is_enabled())
    });
    if !seq_supported {
        return Err(ImgError::unsupported(
            format!(
                "multi-frame decode_frames_source does not support container {:?}",
                report.container
            ),
            Some(0),
        ));
    }
    budget.check_frames(report.frames)?;

    if !is_complete {
        if let Some(total) = source.len() {
            budget.check_bytes_read(total)?;
            budget.check_alloc_bytes(total)?;
            let total_usize = usize::try_from(total)
                .map_err(|_| ImgError::overflow("decode_frames_source_len", Some(total), None))?;
            buf.reserve_exact(total_usize.saturating_sub(buf.len()));
            while buf.len() < total_usize {
                let offset = buf.len() as u64;
                let want = (total_usize - buf.len()).min(PREFLIGHT_HEADER_WINDOW);
                let old_len = buf.len();
                buf.resize(old_len + want, 0);
                let got = read_source_chunk(&metered, offset, &mut buf[old_len..])?;
                buf.truncate(old_len + got);
                if got == 0 {
                    break;
                }
            }
        } else {
            loop {
                let cur_len = buf.len() as u64;
                if cur_len >= max_buf {
                    // Probe the underlying source directly (matching `stream.rs`) because
                    // `MeteredSource::read_at` rejects non-empty reads when `remaining == 0`
                    // before checking for EOF, which would reject exact-budget streams.
                    let next_req = metered.meter().range_requests().saturating_add(1);
                    budget.check_range_requests(next_req)?;
                    let mut probe = [0u8; 1];
                    let got = source.read_at(cur_len, &mut probe)?;
                    metered.meter().record_read(cur_len, got as u64);
                    if got > 0 {
                        return Err(ImgError::budget_exceeded(
                            cap_kind,
                            max_buf,
                            cur_len.saturating_add(1),
                        ));
                    }
                    break;
                }
                let rem = max_buf - cur_len;
                let want = usize::try_from(rem.min(PREFLIGHT_HEADER_WINDOW as u64))
                    .unwrap_or(PREFLIGHT_HEADER_WINDOW);
                let old_len = buf.len();
                if buf.capacity().saturating_sub(old_len) < want {
                    let rem_usize = usize::try_from(rem).unwrap_or(want);
                    let grow = old_len.max(want).min(rem_usize);
                    buf.reserve_exact(grow);
                }
                buf.resize(old_len + want, 0);
                let got = read_source_chunk(&metered, cur_len, &mut buf[old_len..])?;
                buf.truncate(old_len + got);
                if got == 0 {
                    break;
                }
            }
        }
    }

    buf.shrink_to_fit();
    let held = buf.len() as u64;
    let remaining_live = budget.max_live_bytes.checked_sub(held).ok_or_else(|| {
        ImgError::budget_exceeded(BudgetKind::LiveBytes, budget.max_live_bytes, held)
    })?;
    if remaining_live == 0 {
        return Err(ImgError::budget_exceeded(
            BudgetKind::LiveBytes,
            budget.max_live_bytes,
            held.saturating_add(1),
        ));
    }
    let mut decode_budget = budget.clone();
    decode_budget.max_live_bytes = remaining_live;
    let seq = decode_frames_with_simd(&buf, &decode_budget, simd_enabled)?;
    Ok((seq, metered.meter().snapshot()))
}

/// Encode an [`ImageSequence`] as `GIF`, `PNG`/`APNG`, animated lossless `WebP`, animated `AVIF`
/// (`avis`), or multi-page `TIFF` under [`ResourceBudget::default()`].
pub fn encode_frames(sequence: &ImageSequence, format: CodecFormat) -> ImgResult<Vec<u8>> {
    encode_frames_with_budget(sequence, format, &ResourceBudget::default())
}

pub(crate) fn validate_encode_sequence(
    sequence: &ImageSequence,
    budget: &ResourceBudget,
) -> ImgResult<()> {
    budget.validate()?;
    if sequence.width == 0 || sequence.height == 0 {
        return Err(ImgError::malformed(
            "ImageSequence canvas dimensions must be strictly positive",
            None,
        ));
    }
    if sequence.frames.is_empty() {
        return Err(ImgError::malformed(
            "ImageSequence must contain at least one frame",
            None,
        ));
    }
    if matches!(sequence.loop_count, LoopCount::Finite(0)) {
        return Err(ImgError::malformed(
            "LoopCount::Finite must be >= 1 (use LoopCount::Infinite to loop forever)",
            None,
        ));
    }
    let frame_count = u32::try_from(sequence.frames.len()).map_err(|_| {
        ImgError::overflow(
            "sequence_frame_count",
            Some(sequence.frames.len() as u64),
            None,
        )
    })?;
    budget.check_frames(frame_count)?;
    budget.check_dimensions(sequence.width, sequence.height)?;

    let mut cumulative = 0u64;
    for frame in &sequence.frames {
        budget.check_spec(&frame.image.spec)?;
        let expected = frame.image.spec.buffer_bytes()?;
        if frame.image.data.len() != expected {
            return Err(ImgError::malformed_bounds(
                "sequence frame pixel buffer byte length mismatch",
                None,
                expected as u64,
                frame.image.data.len() as u64,
            ));
        }
        cumulative = cumulative.checked_add(expected as u64).ok_or_else(|| {
            ImgError::overflow(
                "sequence_encode_cumulative_bytes",
                Some(cumulative),
                Some(expected as u64),
            )
        })?;
        budget.check_alloc_bytes(cumulative)?;
    }
    Ok(())
}

/// Encode an [`ImageSequence`] as `GIF`, `PNG`/`APNG`, animated lossless `WebP`, animated `AVIF`
/// (`avis`), or multi-page `TIFF`, validating frame count, dimensions, and cumulative pixel bytes
/// against `budget`.
pub fn encode_frames_with_budget(
    sequence: &ImageSequence,
    format: CodecFormat,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>> {
    validate_encode_sequence(sequence, budget)?;
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(res) = dispatch_encode_sequence_fast(sequence, format, budget, false, None) {
        return res;
    }
    format
        .as_descriptor()
        .encode_sequence_validated(sequence, budget)
}

/// Validate that a frame rectangle `(x_offset, y_offset, fw, fh)` is non-empty and fits inside
/// `(canvas_w, canvas_h)` without integer overflow.
#[cfg(any(feature = "png", feature = "webp", feature = "gif"))]
pub(crate) fn check_frame_rect(
    canvas_w: u32,
    canvas_h: u32,
    x_offset: u32,
    y_offset: u32,
    fw: u32,
    fh: u32,
    label: &str,
) -> ImgResult<()> {
    if fw == 0
        || fh == 0
        || x_offset.checked_add(fw).is_none_or(|ex| ex > canvas_w)
        || y_offset.checked_add(fh).is_none_or(|ey| ey > canvas_h)
    {
        return Err(ImgError::malformed(
            format!(
                "{label} frame rect ({x_offset}, {y_offset}, {fw}x{fh}) exceeds canvas {canvas_w}x{canvas_h}"
            ),
            None,
        ));
    }
    Ok(())
}

fn read_source_chunk<S: ByteSource>(
    source: &S,
    mut offset: u64,
    dst: &mut [u8],
) -> ImgResult<usize> {
    let mut filled = 0usize;
    while filled < dst.len() {
        let got = source.read_at(offset, &mut dst[filled..])?;
        if got == 0 {
            break;
        }
        filled += got;
        offset = offset.checked_add(got as u64).ok_or_else(|| {
            ImgError::overflow("sequence_source_offset", Some(offset), Some(got as u64))
        })?;
    }
    Ok(filled)
}

struct BorrowSource<'a, S: ByteSource + ?Sized>(&'a S);

impl<S: ByteSource + ?Sized> ByteSource for BorrowSource<'_, S> {
    fn len(&self) -> Option<u64> {
        self.0.len()
    }

    fn is_seekable(&self) -> bool {
        self.0.is_seekable()
    }

    fn read_at(&self, offset: u64, dst: &mut [u8]) -> ImgResult<usize> {
        self.0.read_at(offset, dst)
    }

    fn as_slice(&self) -> Option<&[u8]> {
        self.0.as_slice()
    }
}

/// Opaque per-frame output slot passed through [`SequenceBandExecutor`].
#[cfg(not(target_arch = "wasm32"))]
#[derive(Default)]
pub struct SequenceBandSlot {
    #[cfg(any(feature = "webp", feature = "gif", feature = "avif"))]
    pub(crate) bytes: Vec<u8>,
    #[cfg(feature = "avif")]
    pub(crate) aux: Vec<u8>,
    #[cfg(feature = "avif")]
    pub(crate) frame: Option<ImageFrame>,
    #[cfg(feature = "avif")]
    pub(crate) meta: [u8; 24],
    #[cfg(any(feature = "webp", feature = "avif"))]
    pub(crate) flag: bool,
    #[cfg(feature = "avif")]
    pub(crate) total_bytes: u64,
    #[cfg(any(feature = "webp", feature = "gif", feature = "avif"))]
    pub(crate) budget_hit: bool,
    #[cfg(not(any(feature = "webp", feature = "gif", feature = "avif")))]
    _private: (),
}

/// Fallible per-band worker closure invoked by [`SequenceBandExecutor`].
#[cfg(not(target_arch = "wasm32"))]
pub type SequenceBandTask<'a> =
    dyn Fn(usize, &mut [SequenceBandSlot]) -> ImgResult<()> + Send + Sync + 'a;

/// Zero-dependency parallel frame dispatcher for [`decode_frames_with_bands`]
/// and [`encode_frames_with_bands`].
#[cfg(not(target_arch = "wasm32"))]
pub type SequenceBandExecutor<'a> =
    dyn Fn(&mut [&mut [SequenceBandSlot]], &SequenceBandTask<'_>) -> ImgResult<()> + Sync + 'a;

#[cfg(not(target_arch = "wasm32"))]
fn dispatch_decode_sequence_fast(
    fmt: CodecFormat,
    src: &[u8],
    budget: &ResourceBudget,
    simd_enabled: bool,
    parallel: Option<(usize, &SequenceBandExecutor<'_>)>,
) -> Option<ImgResult<ImageSequence>> {
    let _ = (src, budget, simd_enabled, parallel);
    match fmt {
        #[cfg(feature = "webp")]
        CodecFormat::Webp => Some(crate::webp_codec::decode_webp_sequence_with_bands(
            src,
            budget,
            simd_enabled,
            parallel,
        )),
        #[cfg(feature = "gif")]
        CodecFormat::Gif => Some(crate::gif_codec::decode_gif_sequence_with_simd(
            src,
            budget,
            simd_enabled,
        )),
        #[cfg(feature = "avif")]
        CodecFormat::Avif => Some(crate::avif_codec::decode_avif_frames_with_bands(
            src,
            budget,
            simd_enabled,
            parallel,
        )),
        _ => None,
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn dispatch_encode_sequence_fast(
    sequence: &ImageSequence,
    fmt: CodecFormat,
    budget: &ResourceBudget,
    simd_enabled: bool,
    parallel: Option<(usize, &SequenceBandExecutor<'_>)>,
) -> Option<ImgResult<Vec<u8>>> {
    let _ = (sequence, budget, simd_enabled, parallel);
    match fmt {
        #[cfg(feature = "webp")]
        CodecFormat::Webp => Some(crate::webp_codec::encode_webp_frames_with_bands(
            sequence,
            budget,
            simd_enabled,
            parallel,
        )),
        #[cfg(feature = "gif")]
        CodecFormat::Gif => Some(crate::gif_codec::encode_gif_sequence_with_bands(
            sequence,
            budget,
            simd_enabled,
            parallel,
        )),
        #[cfg(feature = "avif")]
        CodecFormat::Avif => Some(crate::avif_codec::encode_avif_frames_with_bands(
            sequence,
            budget,
            simd_enabled,
            parallel,
        )),
        _ => None,
    }
}

/// Decode all frames or pages of a supported multi-frame container under
/// `budget`, forwarding `simd_enabled` and dispatching eligible independent
/// frames (animated WebP `ANMF` payloads and self-contained all-intra AVIF
/// `avis` keyframes) through `parallel`.
///
/// Output is bit-exact with [`decode_frames`] and [`decode_frames_with_simd`].
/// Falls back to sequential decoding when `budget` cannot fit concurrent worker
/// frames or when `avis` samples are not self-contained keyframes.
#[cfg(not(target_arch = "wasm32"))]
pub fn decode_frames_with_bands(
    src: &[u8],
    budget: &ResourceBudget,
    simd_enabled: bool,
    parallel: Option<(usize, &SequenceBandExecutor<'_>)>,
) -> ImgResult<ImageSequence> {
    budget.validate()?;
    if src.is_empty() {
        return Err(ImgError::malformed("empty input buffer", Some(0)));
    }
    budget.check_bytes_read(src.len() as u64)?;
    let container = sniff_container(src);
    if let Some(fmt) = resolve_container_format(container, src) {
        if let Some(res) = dispatch_decode_sequence_fast(fmt, src, budget, simd_enabled, parallel) {
            return res;
        }
        return fmt
            .as_descriptor()
            .decode_sequence(src, budget, simd_enabled);
    }
    Err(ImgError::unsupported(
        format!(
            "multi-frame decode_frames does not support container {container:?} (or its codec feature is disabled)"
        ),
        Some(0),
    ))
}

/// Same as [`encode_frames_with_budget`], forwarding `simd_enabled` to
/// sequence encoders (AVIF `avis` AV1 SIMD encoding and SIMD inter-frame
/// diffing when `libimg-codec/simd` is enabled). Output is bit-exact with
/// [`encode_frames_with_budget`].
#[cfg(not(target_arch = "wasm32"))]
pub fn encode_frames_with_simd(
    sequence: &ImageSequence,
    format: CodecFormat,
    budget: &ResourceBudget,
    simd_enabled: bool,
) -> ImgResult<Vec<u8>> {
    encode_frames_with_bands(sequence, format, budget, simd_enabled, None)
}

/// Same as [`encode_frames_with_simd`], dispatching eligible independent
/// frames (animated WebP `VP8L`, GIF quantization/LZW, and all-intra AVIF
/// `avis`) through `parallel` under split [`ResourceBudget`] caps with
/// sequential fallback. Output is bit-exact with [`encode_frames_with_budget`].
#[cfg(not(target_arch = "wasm32"))]
pub fn encode_frames_with_bands(
    sequence: &ImageSequence,
    format: CodecFormat,
    budget: &ResourceBudget,
    simd_enabled: bool,
    parallel: Option<(usize, &SequenceBandExecutor<'_>)>,
) -> ImgResult<Vec<u8>> {
    validate_encode_sequence(sequence, budget)?;
    if let Some(res) =
        dispatch_encode_sequence_fast(sequence, format, budget, simd_enabled, parallel)
    {
        return res;
    }
    format
        .as_descriptor()
        .encode_sequence_validated(sequence, budget)
}

/// Fast byte-equality check for inter-frame duplicate detection, using
/// `libimg_simd::rgba_diff_bounds_u8` on 4-byte-chunked buffers when enabled.
#[cfg(all(
    not(target_arch = "wasm32"),
    any(feature = "webp", feature = "gif", feature = "avif")
))]
#[inline]
pub(crate) fn frame_bytes_equal(a: &[u8], b: &[u8], simd_enabled: bool) -> bool {
    if a.len() != b.len() {
        return false;
    }
    #[cfg(feature = "simd")]
    if simd_enabled {
        let (ac, ar) = a.as_chunks::<4>();
        let (bc, br) = b.as_chunks::<4>();
        return libimg_simd::rgba_diff_bounds_u8(ac, bc).is_none() && ar == br;
    }
    let _ = simd_enabled;
    a == b
}
