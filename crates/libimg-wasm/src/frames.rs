//! Multi-frame animation and multi-page sequence bindings for `libimg-wasm`.
//!
//! Gated behind the explicit `frames` Cargo feature (enabled by `web_default`
//! and `full_raw_hdr`, intentionally excluded from `minimal` so the `minimal`
//! `png` + `jpeg` bundle stays within its Brotli q9 size budget).

use libimg_codec::{
    CodecFormat, ContainerKind, DecodedImage, FrameBlend, FrameDisposal, ImageFrame, ImageSequence,
    LoopCount, sniff_container,
};
use libimg_core::{
    BudgetKind, DecodeCapabilities, ImageSpec, ImgError, PixelFormat, ResourceBudget, TransferFn,
};
use wasm_bindgen::prelude::*;

use crate::{
    WasmEngine, WasmError, WasmResourceBudget, active_profile_name, decoded_to_rgba8_bytes,
    is_format_enabled, parse_format_str, parse_optional_budget, rgba8_bytes_checked,
    validate_rgba8_slice,
};

fn parse_disposal(disposal: &str) -> Result<FrameDisposal, WasmError> {
    if disposal.eq_ignore_ascii_case("none") {
        Ok(FrameDisposal::None)
    } else if disposal.eq_ignore_ascii_case("background") {
        Ok(FrameDisposal::Background)
    } else if disposal.eq_ignore_ascii_case("previous") {
        Ok(FrameDisposal::Previous)
    } else {
        Err(WasmError::invalid_argument(format!(
            "invalid frame disposal `{disposal}`; expected `none`, `background`, or `previous`"
        )))
    }
}

#[inline]
const fn disposal_str(disposal: FrameDisposal) -> &'static str {
    match disposal {
        FrameDisposal::None => "none",
        FrameDisposal::Background => "background",
        FrameDisposal::Previous => "previous",
    }
}

fn parse_blend(blend: &str) -> Result<FrameBlend, WasmError> {
    if blend.eq_ignore_ascii_case("source") {
        Ok(FrameBlend::Source)
    } else if blend.eq_ignore_ascii_case("over") {
        Ok(FrameBlend::Over)
    } else {
        Err(WasmError::invalid_argument(format!(
            "invalid frame blend `{blend}`; expected `source` or `over`"
        )))
    }
}

#[inline]
const fn blend_str(blend: FrameBlend) -> &'static str {
    match blend {
        FrameBlend::Source => "source",
        FrameBlend::Over => "over",
    }
}

fn parse_loop_count(loop_count: Option<u32>) -> Result<LoopCount, WasmError> {
    match loop_count {
        None => Ok(LoopCount::Infinite),
        Some(0) => Err(WasmError::invalid_argument(
            "loop_count must be >= 1 (omit or pass undefined/None for infinite looping)",
        )),
        Some(n) => Ok(LoopCount::Finite(n)),
    }
}

#[inline]
const fn loop_count_to_option(loop_count: LoopCount) -> Option<u32> {
    match loop_count {
        LoopCount::Infinite => None,
        LoopCount::Finite(n) => Some(n),
    }
}

fn check_frame_count(len: usize, budget: &ResourceBudget) -> Result<(), WasmError> {
    let count = u32::try_from(len).map_err(|_| {
        ImgError::budget_exceeded(BudgetKind::Frames, u64::from(budget.max_frames), len as u64)
    })?;
    budget.check_frames(count)?;
    Ok(())
}

fn checked_add_bytes(acc: u64, add: u64, op: &'static str) -> Result<u64, WasmError> {
    acc.checked_add(add)
        .ok_or_else(|| WasmError::from(ImgError::overflow(op, Some(acc), Some(add))))
}

fn sequence_container_format(kind: ContainerKind) -> Option<CodecFormat> {
    match kind {
        ContainerKind::Gif => Some(CodecFormat::Gif),
        ContainerKind::Png => Some(CodecFormat::Png),
        ContainerKind::Webp => Some(CodecFormat::Webp),
        ContainerKind::Isobmff => Some(CodecFormat::Avif),
        ContainerKind::Tiff => Some(CodecFormat::Tiff),
        _ => None,
    }
}

/// Single RGBA8 animation frame or document page with timing and compositing metadata.
#[wasm_bindgen]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WasmImageFrame {
    width: u32,
    height: u32,
    rgba: Vec<u8>,
    delay_ms: u32,
    disposal: FrameDisposal,
    blend: FrameBlend,
    x_offset: u32,
    y_offset: u32,
}

impl WasmImageFrame {
    /// Construct a validated RGBA8 frame under `budget`.
    pub fn from_rgba8_raw(
        width: u32,
        height: u32,
        rgba: &[u8],
        delay_ms: u32,
        budget: &ResourceBudget,
    ) -> Result<Self, WasmError> {
        budget.validate()?;
        validate_rgba8_slice(width, height, rgba, budget)?;
        Ok(Self {
            width,
            height,
            rgba: rgba.to_vec(),
            delay_ms,
            disposal: FrameDisposal::None,
            blend: FrameBlend::Source,
            x_offset: 0,
            y_offset: 0,
        })
    }

    /// Construct a validated RGBA8 frame under the default `wasm32`-clamped budget.
    pub fn new_raw(width: u32, height: u32, rgba: &[u8], delay_ms: u32) -> Result<Self, WasmError> {
        let default_budget = WasmResourceBudget::new();
        Self::from_rgba8_raw(width, height, rgba, delay_ms, default_budget.as_budget())
    }

    /// Set the disposal mode (`"none"`, `"background"`, or `"previous"`).
    pub fn set_disposal_raw(&mut self, disposal: &str) -> Result<(), WasmError> {
        self.disposal = parse_disposal(disposal)?;
        Ok(())
    }

    /// Set the blending mode (`"source"` or `"over"`).
    pub fn set_blend_raw(&mut self, blend: &str) -> Result<(), WasmError> {
        self.blend = parse_blend(blend)?;
        Ok(())
    }

    /// Borrow the underlying RGBA8 pixel bytes without cloning.
    #[inline]
    pub fn rgba_slice(&self) -> &[u8] {
        &self.rgba
    }
}

#[wasm_bindgen]
impl WasmImageFrame {
    /// Construct a validated RGBA8 frame (`disposal = "none"`, `blend = "source"`, offset `(0, 0)`).
    #[wasm_bindgen(constructor)]
    pub fn new(width: u32, height: u32, rgba: &[u8], delay_ms: u32) -> Result<Self, JsValue> {
        Self::new_raw(width, height, rgba, delay_ms).map_err(WasmError::into_js_value)
    }

    /// Set the disposal mode (`"none"`, `"background"`, or `"previous"`).
    pub fn set_disposal(&mut self, disposal: &str) -> Result<(), JsValue> {
        self.set_disposal_raw(disposal)
            .map_err(WasmError::into_js_value)
    }

    /// Set the blending mode (`"source"` or `"over"`).
    pub fn set_blend(&mut self, blend: &str) -> Result<(), JsValue> {
        self.set_blend_raw(blend).map_err(WasmError::into_js_value)
    }

    /// Set the frame rectangle offset within the logical canvas (in pixels).
    pub fn set_offset(&mut self, x_offset: u32, y_offset: u32) {
        self.x_offset = x_offset;
        self.y_offset = y_offset;
    }

    #[wasm_bindgen(getter)]
    pub fn width(&self) -> u32 {
        self.width
    }

    #[wasm_bindgen(getter)]
    pub fn height(&self) -> u32 {
        self.height
    }

    #[wasm_bindgen(getter)]
    pub fn delay_ms(&self) -> u32 {
        self.delay_ms
    }

    #[wasm_bindgen(getter)]
    pub fn disposal(&self) -> String {
        disposal_str(self.disposal).to_owned()
    }

    #[wasm_bindgen(getter)]
    pub fn blend(&self) -> String {
        blend_str(self.blend).to_owned()
    }

    #[wasm_bindgen(getter)]
    pub fn x_offset(&self) -> u32 {
        self.x_offset
    }

    #[wasm_bindgen(getter)]
    pub fn y_offset(&self) -> u32 {
        self.y_offset
    }

    #[wasm_bindgen(getter)]
    pub fn rgba(&self) -> Vec<u8> {
        self.rgba.clone()
    }

    /// Consume this frame and return the underlying RGBA8 buffer without cloning.
    pub fn take_rgba(self) -> Vec<u8> {
        self.rgba
    }
}

/// Multi-frame RGBA8 animation or multi-page image sequence.
#[wasm_bindgen]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WasmImageSequence {
    width: u32,
    height: u32,
    loop_count: LoopCount,
    frames: Vec<WasmImageFrame>,
    total_rgba_bytes: u64,
}

impl WasmImageSequence {
    /// Construct an empty sequence builder with logical canvas `(width, height)`
    /// and `loop_count` (`None` = infinite, `Some(n >= 1)` = finite).
    pub fn new_raw(width: u32, height: u32, loop_count: Option<u32>) -> Result<Self, WasmError> {
        if width == 0 || height == 0 {
            return Err(WasmError::invalid_argument(
                "sequence canvas width and height must be greater than 0",
            ));
        }
        Ok(Self {
            width,
            height,
            loop_count: parse_loop_count(loop_count)?,
            frames: Vec::new(),
            total_rgba_bytes: 0,
        })
    }

    fn validate_next_frame(
        &self,
        frame: &WasmImageFrame,
        budget: &ResourceBudget,
    ) -> Result<u64, WasmError> {
        budget.validate()?;
        let next_len = self.frames.len().checked_add(1).ok_or_else(|| {
            ImgError::overflow(
                "wasm_sequence_frame_count",
                Some(self.frames.len() as u64),
                Some(1),
            )
        })?;
        check_frame_count(next_len, budget)?;
        let frame_bytes = validate_rgba8_slice(frame.width, frame.height, &frame.rgba, budget)?;
        let next_total = checked_add_bytes(
            self.total_rgba_bytes,
            frame_bytes as u64,
            "wasm_sequence_total_rgba_bytes",
        )?;
        budget.check_alloc_bytes(next_total)?;
        Ok(next_total)
    }

    /// Append `frame` after validating `max_frames`, frame dimensions, and
    /// cumulative RGBA8 bytes against `budget`.
    pub fn push_frame_raw(
        &mut self,
        frame: WasmImageFrame,
        budget: &ResourceBudget,
    ) -> Result<(), WasmError> {
        let next_total = self.validate_next_frame(&frame, budget)?;
        self.frames.push(frame);
        self.total_rgba_bytes = next_total;
        Ok(())
    }

    /// Borrow all frames in this sequence without cloning.
    #[inline]
    pub fn frames_slice(&self) -> &[WasmImageFrame] {
        &self.frames
    }
}

#[wasm_bindgen]
impl WasmImageSequence {
    /// Construct an empty sequence builder (`loop_count` omitted/`undefined` =
    /// infinite, `>= 1` = finite play count).
    #[wasm_bindgen(constructor)]
    pub fn new(width: u32, height: u32, loop_count: Option<u32>) -> Result<Self, JsValue> {
        Self::new_raw(width, height, loop_count).map_err(WasmError::into_js_value)
    }

    /// Validate and clone `frame` onto this sequence under `budget_json` (or the
    /// default `wasm32`-clamped budget when omitted).
    pub fn push_frame(
        &mut self,
        frame: &WasmImageFrame,
        budget_json: Option<String>,
    ) -> Result<(), JsValue> {
        let budget =
            parse_optional_budget(budget_json.as_deref()).map_err(WasmError::into_js_value)?;
        let next_total = self
            .validate_next_frame(frame, budget.as_budget())
            .map_err(WasmError::into_js_value)?;
        self.frames.push(frame.clone());
        self.total_rgba_bytes = next_total;
        Ok(())
    }

    #[wasm_bindgen(getter)]
    pub fn width(&self) -> u32 {
        self.width
    }

    #[wasm_bindgen(getter)]
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Playback loop count (`undefined`/`None` for infinite, `>= 1` for finite).
    #[wasm_bindgen(getter)]
    pub fn loop_count(&self) -> Option<u32> {
        loop_count_to_option(self.loop_count)
    }

    /// Number of frames or pages currently stored in this sequence.
    #[wasm_bindgen(getter)]
    pub fn len(&self) -> usize {
        self.frames.len()
    }

    /// `true` when this sequence contains zero frames.
    #[wasm_bindgen(getter)]
    pub fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }

    /// Total RGBA8 pixel bytes held across all frames.
    #[wasm_bindgen(getter)]
    pub fn total_rgba_bytes(&self) -> u64 {
        self.total_rgba_bytes
    }

    /// Return a cloned [`WasmImageFrame`] at `index`, or `None`/`undefined` if out of bounds.
    pub fn frame(&self, index: usize) -> Option<WasmImageFrame> {
        self.frames.get(index).cloned()
    }
}

impl WasmEngine {
    /// Decode all frames or pages into RGBA8 under this engine's budget.
    pub fn decode_frames_raw(&self, bytes: &[u8]) -> Result<WasmImageSequence, WasmError> {
        decode_frames_with_budget(self.budget.as_budget(), bytes)
    }

    /// Encode a [`WasmImageSequence`] into `format` under this engine's budget.
    pub fn encode_frames_raw(
        &self,
        sequence: &WasmImageSequence,
        format: &str,
    ) -> Result<Vec<u8>, WasmError> {
        encode_frames_with_budget(self.budget.as_budget(), sequence, format)
    }
}

#[wasm_bindgen]
impl WasmEngine {
    /// Decode all frames or pages (`GIF`, `PNG`/`APNG`, `WebP`, and — when
    /// enabled — `AVIF`/`avis` or multi-page `TIFF`) into RGBA8 under this
    /// engine's budget.
    pub fn decode_frames(&self, bytes: &[u8]) -> Result<WasmImageSequence, JsValue> {
        self.decode_frames_raw(bytes)
            .map_err(WasmError::into_js_value)
    }

    /// Encode a [`WasmImageSequence`] into `format` under this engine's budget.
    pub fn encode_frames(
        &self,
        sequence: &WasmImageSequence,
        format: &str,
    ) -> Result<Vec<u8>, JsValue> {
        self.encode_frames_raw(sequence, format)
            .map_err(WasmError::into_js_value)
    }
}

/// Pure-Rust entry point decoding all frames or pages into RGBA8 under an
/// optional JSON [`ResourceBudget`].
pub fn decode_frames_raw(
    bytes: &[u8],
    budget_json: Option<&str>,
) -> Result<WasmImageSequence, WasmError> {
    let budget = parse_optional_budget(budget_json)?;
    decode_frames_with_budget(budget.as_budget(), bytes)
}

/// Pure-Rust entry point encoding a [`WasmImageSequence`] into `format` under
/// an optional JSON [`ResourceBudget`].
pub fn encode_frames_raw(
    sequence: &WasmImageSequence,
    format: &str,
    budget_json: Option<&str>,
) -> Result<Vec<u8>, WasmError> {
    let budget = parse_optional_budget(budget_json)?;
    encode_frames_with_budget(budget.as_budget(), sequence, format)
}

/// Decode all frames or pages into RGBA8 under an optional JSON [`ResourceBudget`].
#[wasm_bindgen]
pub fn decode_frames(
    bytes: &[u8],
    budget_json: Option<String>,
) -> Result<WasmImageSequence, JsValue> {
    decode_frames_raw(bytes, budget_json.as_deref()).map_err(WasmError::into_js_value)
}

/// Encode a [`WasmImageSequence`] into `format` under an optional JSON [`ResourceBudget`].
#[wasm_bindgen]
pub fn encode_frames(
    sequence: &WasmImageSequence,
    format: &str,
    budget_json: Option<String>,
) -> Result<Vec<u8>, JsValue> {
    encode_frames_raw(sequence, format, budget_json.as_deref()).map_err(WasmError::into_js_value)
}

fn decode_frames_with_budget(
    budget: &ResourceBudget,
    bytes: &[u8],
) -> Result<WasmImageSequence, WasmError> {
    budget.validate()?;
    if bytes.is_empty() {
        return Err(WasmError::from(ImgError::malformed(
            "empty input buffer",
            Some(0),
        )));
    }
    budget.check_bytes_read(bytes.len() as u64)?;
    // Guard against Cargo workspace feature unification on `libimg-codec` so
    // `web_default` never exposes `tiff` or `avif` when those WASM features are off.
    if let Some(fmt) = sequence_container_format(sniff_container(bytes))
        && !is_format_enabled(fmt)
    {
        return Err(WasmError::unsupported(format!(
            "codec feature `{}` is not enabled in this `{}` WASM profile",
            fmt.id(),
            active_profile_name()
        )));
    }

    let seq = libimg_codec::decode_frames(bytes, budget)?;
    check_frame_count(seq.frames.len(), budget)?;

    let mut remaining_decoded = 0u64;
    for frame in &seq.frames {
        remaining_decoded = checked_add_bytes(
            remaining_decoded,
            frame.image.data.len() as u64,
            "wasm_decode_frames_src_bytes",
        )?;
    }

    let mut frames = Vec::with_capacity(seq.frames.len());
    let mut converted_rgba = 0u64;
    for frame in seq.frames {
        let width = frame.image.spec.width;
        let height = frame.image.spec.height;
        let src_len = frame.image.data.len() as u64;
        let rgba_len = rgba8_bytes_checked(width, height, budget)? as u64;
        let next_converted =
            checked_add_bytes(converted_rgba, rgba_len, "wasm_decode_frames_rgba_bytes")?;
        budget.check_alloc_bytes(next_converted)?;

        let is_inplace = frame.image.spec.color.transfer != TransferFn::Linear
            && frame.image.spec.format == PixelFormat::RGBA8
            && src_len == rgba_len;
        let rgba = if is_inplace {
            decoded_to_rgba8_bytes(frame.image, budget)?
        } else {
            let held = checked_add_bytes(
                converted_rgba,
                remaining_decoded,
                "wasm_decode_frames_held_bytes",
            )?;
            let peak = checked_add_bytes(held, rgba_len, "wasm_decode_frames_peak_bytes")?;
            budget.check_alloc_bytes(peak)?;
            let mut step_budget = budget.clone();
            step_budget.max_live_bytes = budget.max_live_bytes - held;
            decoded_to_rgba8_bytes(frame.image, &step_budget)?
        };
        remaining_decoded = remaining_decoded.saturating_sub(src_len);
        converted_rgba = next_converted;
        frames.push(WasmImageFrame {
            width,
            height,
            rgba,
            delay_ms: frame.delay_ms,
            disposal: frame.disposal,
            blend: frame.blend,
            x_offset: frame.x_offset,
            y_offset: frame.y_offset,
        });
    }

    Ok(WasmImageSequence {
        width: seq.width,
        height: seq.height,
        loop_count: seq.loop_count,
        frames,
        total_rgba_bytes: converted_rgba,
    })
}

fn encode_frames_with_budget(
    budget: &ResourceBudget,
    sequence: &WasmImageSequence,
    format: &str,
) -> Result<Vec<u8>, WasmError> {
    let fmt = parse_format_str(format)?;
    budget.validate()?;
    if sequence.width == 0 || sequence.height == 0 {
        return Err(WasmError::invalid_argument(
            "sequence canvas width and height must be greater than 0",
        ));
    }
    if sequence.frames.is_empty() {
        return Err(WasmError::invalid_argument(
            "sequence must contain at least one frame",
        ));
    }
    budget.check_dimensions(sequence.width, sequence.height)?;
    check_frame_count(sequence.frames.len(), budget)?;

    // Validate every frame and cumulative RGBA8 bytes before cloning any raster.
    let mut cumulative = 0u64;
    for frame in &sequence.frames {
        let len = validate_rgba8_slice(frame.width, frame.height, &frame.rgba, budget)?;
        cumulative = checked_add_bytes(
            cumulative,
            len as u64,
            "wasm_encode_frames_cumulative_bytes",
        )?;
        budget.check_alloc_bytes(cumulative)?;
    }

    let mut owned = Vec::with_capacity(sequence.frames.len());
    for frame in &sequence.frames {
        let spec = ImageSpec::new(frame.width, frame.height, PixelFormat::RGBA8)?;
        let img = DecodedImage::new(spec, DecodeCapabilities::default(), frame.rgba.clone())?;
        owned.push(
            ImageFrame::new(img)
                .with_delay_ms(frame.delay_ms)
                .with_disposal(frame.disposal)
                .with_blend(frame.blend)
                .with_offset(frame.x_offset, frame.y_offset),
        );
    }
    let inner = ImageSequence::new(sequence.width, sequence.height, owned)?
        .with_loop_count(sequence.loop_count);
    Ok(libimg_codec::encode_frames_with_budget(
        &inner, fmt, budget,
    )?)
}
