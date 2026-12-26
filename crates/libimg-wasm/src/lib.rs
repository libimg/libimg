#![forbid(unsafe_code)]

//! Tier-1 WebAssembly (`wasm32-unknown-unknown`) bindings and pure-Rust wrappers for `libimg`.
//!
//! Feature profiles:
//! - `minimal`: `png` + `jpeg` (JPEG decode-only, no multi-frame API; keeps `minimal` within the
//!   `H7` Brotli budget)
//! - `web_default` (default): `png` + `jpeg` + `jpeg_encode` + `frames` + `webp` + `gif` + `qoi`
//!   + `pnm`
//! - `full_raw_hdr`: all web codecs + `exr` + `tiff` + `dng` + `raw` + `bmp` + `tga` + `hdr` +
//!   `ico` + `avif` + `farbfeld` + `dds` + `psd`

use std::fmt;
use std::ops::Deref;

use libimg::{CpuBackend, SequentialExecutor};
use libimg_codec::{
    CodecFormat, ContainerKind, DecodedImage, PreflightReport, check_container_preflight,
    decode_auto, decode_format, encode_format,
};
use libimg_core::{
    BudgetKind, DecodeCapabilities, ErrorContext, ImageSpec, ImgError, PixelFormat, Primaries,
    ResourceBudget, SampleType, TransferFn,
};
use libimg_ir::{AlphaPrecision, ImageViewF32Mut, Mask, Op, OpChain, RectU32, from_rect};
use libimg_ops::color::eval_linear_to_srgb;
#[cfg(any(feature = "exr", feature = "hdr"))]
use libimg_ops::color::srgb_to_linear_channel;
#[cfg(any(feature = "dng", feature = "raw"))]
use libimg_raw::CameraProfile;
#[cfg(feature = "dng")]
use libimg_raw::DevelopParams;
use serde::de::{Deserializer, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Serialize};
use thiserror::Error;
use wasm_bindgen::prelude::*;

#[cfg(feature = "frames")]
mod frames;
#[cfg(feature = "frames")]
pub use frames::{
    WasmImageFrame, WasmImageSequence, decode_frames, decode_frames_raw, encode_frames,
    encode_frames_raw,
};

/// Detailed fields carried inside [`WasmError`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WasmErrorDetail {
    pub error_type: String,
    pub code: String,
    pub category: String,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<BudgetKind>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limit: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observed: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub offset: Option<u64>,
}

/// Structured, JS/JSON-friendly error returned by all `libimg-wasm` entry points.
///
/// Boxed internally to keep `Result<_, WasmError>` stack frames compact (`8 B` on 64-bit, `4 B` on `wasm32`).
#[derive(Debug, Clone, PartialEq, Eq, Error, Serialize, Deserialize)]
#[error("[{}] {}", .0.code, .0.message)]
pub struct WasmError(Box<WasmErrorDetail>);

impl Deref for WasmError {
    type Target = WasmErrorDetail;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl WasmError {
    fn invalid_argument(message: impl Into<String>) -> Self {
        Self(Box::new(WasmErrorDetail {
            error_type: "invalid_argument".to_owned(),
            code: "INVALID_ARGUMENT".to_owned(),
            category: "input".to_owned(),
            message: message.into(),
            kind: None,
            limit: None,
            observed: None,
            offset: None,
        }))
    }

    fn unsupported(message: impl Into<String>) -> Self {
        Self::from(ImgError::unsupported(message, None))
    }

    /// Serialize this error as compact JSON for JS consumers.
    pub fn to_json(&self) -> String {
        match serde_json::to_string(&self.0) {
            Ok(json) => json,
            Err(_) => {
                r#"{"error_type":"internal","code":"INTERNAL","message":"serialization failure"}"#
                    .to_owned()
            }
        }
    }

    fn into_js_value(self) -> JsValue {
        JsValue::from_str(&self.to_json())
    }
}

impl From<ImgError> for WasmError {
    fn from(err: ImgError) -> Self {
        let error_type = match &err {
            ImgError::BudgetExceeded { .. } => "budget_exceeded",
            ImgError::MalformedContainer { .. } => "malformed_container",
            ImgError::UnsupportedFeature { .. } => "unsupported_feature",
            ImgError::IoError { .. } => "io_error",
            ImgError::CycleDetected { .. } => "cycle_detected",
            ImgError::Cancelled { .. } => "cancelled",
            ImgError::IntegerOverflow { .. } => "integer_overflow",
        }
        .to_owned();
        let ctx: ErrorContext = err.context();
        Self(Box::new(WasmErrorDetail {
            error_type,
            code: err.code().to_owned(),
            category: err.category().to_owned(),
            message: err.to_string(),
            kind: ctx.kind,
            limit: ctx.limit,
            observed: ctx.observed,
            offset: ctx.offset,
        }))
    }
}

/// Validated, `wasm32`-clamped [`ResourceBudget`] handle exposed to JS and Rust callers.
#[wasm_bindgen]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WasmResourceBudget {
    inner: ResourceBudget,
}

impl Default for WasmResourceBudget {
    fn default() -> Self {
        Self::new()
    }
}

impl WasmResourceBudget {
    /// Construct from an existing [`ResourceBudget`], validating before `wasm32` clamping.
    pub fn from_resource_budget(budget: ResourceBudget) -> Result<Self, WasmError> {
        budget.validate()?;
        #[cfg(target_arch = "wasm32")]
        let budget = budget.clamped_for_wasm32();
        Ok(Self { inner: budget })
    }

    /// Borrow the underlying [`ResourceBudget`].
    #[inline]
    pub fn as_budget(&self) -> &ResourceBudget {
        &self.inner
    }

    /// Consume and return the underlying [`ResourceBudget`].
    #[inline]
    pub fn into_budget(self) -> ResourceBudget {
        self.inner
    }

    /// Parse and validate from a JSON string.
    pub fn from_json_str(json: &str) -> Result<Self, WasmError> {
        let parsed = parse_budget_json(json)?;
        Self::from_resource_budget(parsed)
    }

    /// Serialize to compact JSON.
    pub fn to_json_string(&self) -> Result<String, WasmError> {
        serde_json::to_string(&self.inner)
            .map_err(|e| WasmError::invalid_argument(format!("budget JSON serialize error: {e}")))
    }
}

#[wasm_bindgen]
impl WasmResourceBudget {
    /// Construct the default budget (automatically clamped below `4 GiB` on `wasm32`).
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self {
            inner: ResourceBudget::default(),
        }
    }

    /// Construct the strict adversarial-hardened web budget.
    pub fn strict() -> Self {
        #[cfg(target_arch = "wasm32")]
        let budget = ResourceBudget::strict().clamped_for_wasm32();
        #[cfg(not(target_arch = "wasm32"))]
        let budget = ResourceBudget::strict();
        Self { inner: budget }
    }

    /// Parse and validate a [`WasmResourceBudget`] from JSON.
    pub fn from_json(json: &str) -> Result<Self, JsValue> {
        Self::from_json_str(json).map_err(WasmError::into_js_value)
    }

    /// Serialize this budget to JSON.
    pub fn to_json(&self) -> Result<String, JsValue> {
        self.to_json_string().map_err(WasmError::into_js_value)
    }

    #[wasm_bindgen(getter)]
    pub fn max_width(&self) -> u32 {
        self.inner.max_width
    }

    #[wasm_bindgen(getter)]
    pub fn max_height(&self) -> u32 {
        self.inner.max_height
    }

    #[wasm_bindgen(getter)]
    pub fn max_pixels(&self) -> u64 {
        self.inner.max_pixels
    }

    #[wasm_bindgen(getter)]
    pub fn max_live_bytes(&self) -> u64 {
        self.inner.max_live_bytes
    }

    #[wasm_bindgen(getter)]
    pub fn max_total_bytes(&self) -> u64 {
        self.inner.max_total_bytes
    }

    #[wasm_bindgen(getter)]
    pub fn max_decompressed_ratio(&self) -> u32 {
        self.inner.max_decompressed_ratio
    }

    #[wasm_bindgen(getter)]
    pub fn max_bytes_read(&self) -> u64 {
        self.inner.max_bytes_read
    }
}

/// Container preflight probe summary returned by [`probe_bytes`].
#[wasm_bindgen]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WasmProbeReport {
    container: String,
    width: Option<u32>,
    height: Option<u32>,
    estimated_live_bytes: u64,
    frames: u32,
    progressive_scans: u32,
    metadata_bytes: u64,
    chunks_or_boxes_inspected: u64,
    #[serde(default)]
    has_gain_map: bool,
}

impl WasmProbeReport {
    fn from_preflight(report: PreflightReport) -> Self {
        Self {
            container: container_kind_str(report.container).to_owned(),
            width: report.width,
            height: report.height,
            estimated_live_bytes: report.estimated_live_bytes,
            frames: report.frames,
            progressive_scans: report.progressive_scans,
            metadata_bytes: report.metadata_bytes,
            chunks_or_boxes_inspected: report.chunks_or_boxes_inspected,
            has_gain_map: report.has_gain_map,
        }
    }

    /// Serialize report to compact JSON.
    pub fn to_json_string(&self) -> Result<String, WasmError> {
        serde_json::to_string(self)
            .map_err(|e| WasmError::invalid_argument(format!("probe report JSON error: {e}")))
    }
}

#[wasm_bindgen]
impl WasmProbeReport {
    #[wasm_bindgen(getter)]
    pub fn container(&self) -> String {
        self.container.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn width(&self) -> Option<u32> {
        self.width
    }

    #[wasm_bindgen(getter)]
    pub fn height(&self) -> Option<u32> {
        self.height
    }

    #[wasm_bindgen(getter)]
    pub fn estimated_live_bytes(&self) -> u64 {
        self.estimated_live_bytes
    }

    #[wasm_bindgen(getter)]
    pub fn frames(&self) -> u32 {
        self.frames
    }

    #[wasm_bindgen(getter)]
    pub fn progressive_scans(&self) -> u32 {
        self.progressive_scans
    }

    #[wasm_bindgen(getter)]
    pub fn metadata_bytes(&self) -> u64 {
        self.metadata_bytes
    }

    #[wasm_bindgen(getter)]
    pub fn chunks_or_boxes_inspected(&self) -> u64 {
        self.chunks_or_boxes_inspected
    }

    /// `true` when the container signals an ISO/TS 21496-1 or UltraHDR gain map.
    #[wasm_bindgen(getter)]
    pub fn has_gain_map(&self) -> bool {
        self.has_gain_map
    }

    /// Serialize this probe report as a JSON string.
    pub fn to_json(&self) -> Result<String, JsValue> {
        self.to_json_string().map_err(WasmError::into_js_value)
    }
}

/// Decoded RGBA8 pixel buffer paired with dimensions, format, and color/metadata flags.
#[wasm_bindgen]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WasmDecodedRgba8 {
    width: u32,
    height: u32,
    format: &'static str,
    color_primaries: &'static str,
    transfer_function: &'static str,
    has_gain_map: bool,
    has_icc_profile: bool,
    has_exif: bool,
    rgba: Vec<u8>,
}

impl WasmDecodedRgba8 {
    fn from_decoded(
        format: &'static str,
        decoded: DecodedImage,
        budget: &ResourceBudget,
    ) -> Result<Self, WasmError> {
        let width = decoded.spec.width;
        let height = decoded.spec.height;
        let color_primaries = primaries_str(decoded.spec.color.primaries);
        let transfer = if decoded.spec.color.transfer == TransferFn::Linear {
            TransferFn::Srgb
        } else {
            decoded.spec.color.transfer
        };
        let transfer_function = transfer_fn_str(transfer);
        let has_gain_map = decoded.spec.has_gain_map || decoded.gain_map.is_some();
        let has_icc_profile = decoded
            .spec
            .color
            .icc_profile
            .as_ref()
            .is_some_and(|b| !b.is_empty());
        let has_exif = decoded.spec.exif.as_ref().is_some_and(|b| !b.is_empty());
        let rgba = decoded_to_rgba8_bytes(decoded, budget)?;
        Ok(Self {
            width,
            height,
            format,
            color_primaries,
            transfer_function,
            has_gain_map,
            has_icc_profile,
            has_exif,
            rgba,
        })
    }

    /// Borrow the tightly-packed RGBA8 pixel bytes (`width * height * 4`).
    #[inline]
    pub fn rgba_slice(&self) -> &[u8] {
        &self.rgba
    }

    /// Consume and return the owned RGBA8 pixel bytes (`width * height * 4`).
    #[inline]
    pub fn into_rgba(self) -> Vec<u8> {
        self.rgba
    }
}

#[wasm_bindgen]
impl WasmDecodedRgba8 {
    #[wasm_bindgen(getter)]
    pub fn width(&self) -> u32 {
        self.width
    }

    #[wasm_bindgen(getter)]
    pub fn height(&self) -> u32 {
        self.height
    }

    #[wasm_bindgen(getter)]
    pub fn format(&self) -> String {
        self.format.to_owned()
    }

    /// Color primaries name (`"srgb"`, `"display_p3"`, `"rec2020"`, `"adobe_rgb"`,
    /// `"pro_photo_rgb"`, `"xyz"`, `"unspecified"`, or `"custom"`).
    #[wasm_bindgen(getter)]
    pub fn color_primaries(&self) -> String {
        self.color_primaries.to_owned()
    }

    /// Transfer function name of the returned RGBA8 buffer (linear inputs are converted to
    /// `"srgb"` during RGBA8 conversion).
    #[wasm_bindgen(getter)]
    pub fn transfer_function(&self) -> String {
        self.transfer_function.to_owned()
    }

    /// `true` when the decoded container signaled or carried an ISO/TS 21496-1 or UltraHDR gain
    /// map.
    #[wasm_bindgen(getter)]
    pub fn has_gain_map(&self) -> bool {
        self.has_gain_map
    }

    /// `true` when the decoded container carried a non-empty embedded ICC profile.
    #[wasm_bindgen(getter)]
    pub fn has_icc_profile(&self) -> bool {
        self.has_icc_profile
    }

    /// `true` when the decoded container carried a non-empty EXIF metadata payload.
    #[wasm_bindgen(getter)]
    pub fn has_exif(&self) -> bool {
        self.has_exif
    }

    #[wasm_bindgen(getter)]
    pub fn rgba(&self) -> Vec<u8> {
        self.rgba.clone()
    }

    /// Consume this result and return the underlying RGBA8 buffer without cloning.
    pub fn take_rgba(self) -> Vec<u8> {
        self.rgba
    }
}

/// Stateful WASM engine owning a validated [`WasmResourceBudget`] and [`CpuBackend`].
#[wasm_bindgen]
#[derive(Debug, Clone)]
pub struct WasmEngine {
    backend: CpuBackend,
    budget: WasmResourceBudget,
}

impl WasmEngine {
    /// Construct a [`WasmEngine`] from a validated [`WasmResourceBudget`].
    pub fn with_budget(budget: WasmResourceBudget) -> Result<Self, WasmError> {
        budget.as_budget().validate()?;
        Ok(Self {
            backend: CpuBackend::new(),
            budget,
        })
    }

    /// Borrow the configured [`WasmResourceBudget`].
    #[inline]
    pub fn budget(&self) -> &WasmResourceBudget {
        &self.budget
    }

    /// Pure-Rust container preflight probe under `self.budget`.
    pub fn probe_bytes_raw(&self, bytes: &[u8]) -> Result<WasmProbeReport, WasmError> {
        let report = check_container_preflight(bytes, self.budget.as_budget())?;
        Ok(WasmProbeReport::from_preflight(report))
    }

    /// Pure-Rust decode to RGBA8 under `self.budget`.
    pub fn decode_to_rgba8_raw(
        &self,
        bytes: &[u8],
        format_hint: Option<&str>,
    ) -> Result<WasmDecodedRgba8, WasmError> {
        decode_to_rgba8_with_budget(self.budget.as_budget(), bytes, format_hint)
    }

    /// Pure-Rust encode from RGBA8 under `self.budget`.
    pub fn encode_from_rgba8_raw(
        &self,
        width: u32,
        height: u32,
        rgba: &[u8],
        format: &str,
    ) -> Result<Vec<u8>, WasmError> {
        encode_from_rgba8_with_budget(self.budget.as_budget(), width, height, rgba, format)
    }

    /// Pure-Rust masked `OpChain` execution over RGBA8 pixels under `self.budget`.
    pub fn apply_op_chain_rgba8_raw(
        &self,
        width: u32,
        height: u32,
        rgba: &[u8],
        ops_json: &str,
        rect_json: Option<&str>,
    ) -> Result<Vec<u8>, WasmError> {
        apply_op_chain_rgba8_with_backend(
            &self.backend,
            self.budget.as_budget(),
            width,
            height,
            rgba,
            ops_json,
            rect_json,
        )
    }

    /// Pure-Rust DNG Bayer development to RGBA8 under `self.budget`.
    pub fn develop_dng_to_rgba8_raw(
        &self,
        bytes: &[u8],
        profile_toml: Option<&str>,
    ) -> Result<WasmDecodedRgba8, WasmError> {
        develop_dng_to_rgba8_with_budget(self.budget.as_budget(), bytes, profile_toml)
    }

    /// Pure-Rust vendor camera RAW (`CR2`/`NEF`/`ARW`/`ORF`/`RW2`/`RAF`) development to sRGB
    /// RGBA8 under `self.budget`.
    #[cfg(feature = "raw")]
    pub fn develop_camera_raw_to_rgba8_raw(
        &self,
        bytes: &[u8],
        profile_toml: Option<&str>,
    ) -> Result<WasmDecodedRgba8, WasmError> {
        develop_camera_raw_to_rgba8_with_budget(self.budget.as_budget(), bytes, profile_toml)
    }
}

#[wasm_bindgen]
impl WasmEngine {
    /// Construct a [`WasmEngine`] from optional budget JSON (`undefined`/`null`/`""` uses default).
    #[wasm_bindgen(constructor)]
    pub fn new(budget_json: Option<String>) -> Result<Self, JsValue> {
        let budget =
            parse_optional_budget(budget_json.as_deref()).map_err(WasmError::into_js_value)?;
        Self::with_budget(budget).map_err(WasmError::into_js_value)
    }

    /// Run `B1-B10` preflight probing on untrusted image bytes.
    pub fn probe_bytes(&self, bytes: &[u8]) -> Result<WasmProbeReport, JsValue> {
        self.probe_bytes_raw(bytes)
            .map_err(WasmError::into_js_value)
    }

    /// Decode bytes to tightly-packed RGBA8 using an optional format hint.
    pub fn decode_to_rgba8(
        &self,
        bytes: &[u8],
        format_hint: Option<String>,
    ) -> Result<WasmDecodedRgba8, JsValue> {
        self.decode_to_rgba8_raw(bytes, format_hint.as_deref())
            .map_err(WasmError::into_js_value)
    }

    /// Encode tightly-packed RGBA8 pixels into the requested codec format.
    pub fn encode_from_rgba8(
        &self,
        width: u32,
        height: u32,
        rgba: &[u8],
        format: &str,
    ) -> Result<Vec<u8>, JsValue> {
        self.encode_from_rgba8_raw(width, height, rgba, format)
            .map_err(WasmError::into_js_value)
    }

    /// Execute a JSON `OpChain` over RGBA8 pixels restricted to an optional JSON `RectU32`.
    pub fn apply_op_chain_rgba8(
        &self,
        width: u32,
        height: u32,
        rgba: &[u8],
        ops_json: &str,
        rect_json: Option<String>,
    ) -> Result<Vec<u8>, JsValue> {
        self.apply_op_chain_rgba8_raw(width, height, rgba, ops_json, rect_json.as_deref())
            .map_err(WasmError::into_js_value)
    }

    /// Develop a DNG container into sRGB RGBA8 pixels using an optional camera profile TOML.
    pub fn develop_dng_to_rgba8(
        &self,
        bytes: &[u8],
        profile_toml: Option<String>,
    ) -> Result<WasmDecodedRgba8, JsValue> {
        self.develop_dng_to_rgba8_raw(bytes, profile_toml.as_deref())
            .map_err(WasmError::into_js_value)
    }

    /// Return the active Cargo profile name (`"minimal"`, `"web_default"`, or `"full_raw_hdr"`).
    pub fn profile_name(&self) -> String {
        active_profile_name()
    }

    /// Return the list of enabled codec IDs as JSON.
    pub fn supported_codecs_json(&self) -> String {
        supported_codecs_json()
    }
}

#[cfg(feature = "raw")]
#[wasm_bindgen]
impl WasmEngine {
    /// Develop a vendor camera RAW container (`CR2`/`NEF`/`ARW`/`ORF`/`RW2`/`RAF`) into sRGB
    /// RGBA8 pixels using an optional fallback camera profile TOML (defaults to the built-in
    /// clean-room camera registry).
    pub fn develop_camera_raw_to_rgba8(
        &self,
        bytes: &[u8],
        profile_toml: Option<String>,
    ) -> Result<WasmDecodedRgba8, JsValue> {
        self.develop_camera_raw_to_rgba8_raw(bytes, profile_toml.as_deref())
            .map_err(WasmError::into_js_value)
    }
}

/// Return the compile-time feature profile name for this build.
#[wasm_bindgen]
pub fn active_profile_name() -> String {
    if cfg!(all(
        feature = "exr",
        feature = "tiff",
        feature = "dng",
        feature = "raw",
        feature = "bmp",
        feature = "tga",
        feature = "hdr",
        feature = "ico",
        feature = "avif",
        feature = "farbfeld",
        feature = "dds",
        feature = "psd",
        feature = "webp",
        feature = "gif",
        feature = "qoi",
        feature = "pnm",
        feature = "png",
        feature = "jpeg",
        feature = "jpeg_encode",
        feature = "frames"
    )) {
        "full_raw_hdr".to_owned()
    } else if cfg!(all(
        feature = "webp",
        feature = "gif",
        feature = "qoi",
        feature = "pnm",
        feature = "png",
        feature = "jpeg",
        feature = "jpeg_encode",
        feature = "frames"
    )) {
        "web_default".to_owned()
    } else {
        "minimal".to_owned()
    }
}

/// Return the list of enabled codec IDs in the current feature profile.
pub fn enabled_codec_ids() -> Vec<&'static str> {
    let all = [
        CodecFormat::Png,
        CodecFormat::Jpeg,
        CodecFormat::Webp,
        CodecFormat::Gif,
        CodecFormat::Qoi,
        CodecFormat::Pnm,
        CodecFormat::Tiff,
        CodecFormat::Exr,
        CodecFormat::Dng,
        CodecFormat::Raw,
        CodecFormat::Bmp,
        CodecFormat::Tga,
        CodecFormat::Hdr,
        CodecFormat::Ico,
        CodecFormat::Avif,
        CodecFormat::Farbfeld,
        CodecFormat::Dds,
        CodecFormat::Psd,
    ];
    all.into_iter()
        .filter(|&fmt| is_format_enabled(fmt))
        .map(CodecFormat::id)
        .collect()
}

/// Return enabled codec IDs serialized as a JSON array string.
///
/// Note that `"jpeg"` is decode-only in `minimal` and supports baseline 8-bit encoding (alpha
/// dropped) via [`encode_from_rgba8`] when `feature = "jpeg_encode"` is enabled (`web_default`
/// and `full_raw_hdr`).
#[wasm_bindgen]
pub fn supported_codecs_json() -> String {
    match serde_json::to_string(&enabled_codec_ids()) {
        Ok(json) => json,
        Err(_) => "[]".to_owned(),
    }
}

/// Return `true` when `format` is enabled by the crate's active Cargo feature flags.
#[inline]
pub const fn is_format_enabled(format: CodecFormat) -> bool {
    match format {
        CodecFormat::Png => cfg!(feature = "png"),
        CodecFormat::Jpeg => cfg!(feature = "jpeg"),
        CodecFormat::Webp => cfg!(feature = "webp"),
        CodecFormat::Gif => cfg!(feature = "gif"),
        CodecFormat::Qoi => cfg!(feature = "qoi"),
        CodecFormat::Pnm => cfg!(feature = "pnm"),
        CodecFormat::Tiff => cfg!(feature = "tiff"),
        CodecFormat::Exr => cfg!(feature = "exr"),
        CodecFormat::Dng => cfg!(feature = "dng"),
        CodecFormat::Raw => cfg!(feature = "raw"),
        CodecFormat::Bmp => cfg!(feature = "bmp"),
        CodecFormat::Tga => cfg!(feature = "tga"),
        CodecFormat::Hdr => cfg!(feature = "hdr"),
        CodecFormat::Ico => cfg!(feature = "ico"),
        CodecFormat::Avif => cfg!(feature = "avif"),
        CodecFormat::Farbfeld => cfg!(feature = "farbfeld"),
        CodecFormat::Dds => cfg!(feature = "dds"),
        CodecFormat::Psd => cfg!(feature = "psd"),
    }
}

/// Pure-Rust `probe_bytes` entry point returning [`WasmError`] on invalid input or budget violation.
pub fn probe_bytes_raw(
    bytes: &[u8],
    budget_json: Option<&str>,
) -> Result<WasmProbeReport, WasmError> {
    let budget = parse_optional_budget(budget_json)?;
    let report = check_container_preflight(bytes, budget.as_budget())?;
    Ok(WasmProbeReport::from_preflight(report))
}

/// Pure-Rust `decode_to_rgba8` entry point returning [`WasmError`].
pub fn decode_to_rgba8_raw(
    bytes: &[u8],
    format_hint: Option<&str>,
    budget_json: Option<&str>,
) -> Result<WasmDecodedRgba8, WasmError> {
    let budget = parse_optional_budget(budget_json)?;
    decode_to_rgba8_with_budget(budget.as_budget(), bytes, format_hint)
}

/// Pure-Rust `encode_from_rgba8` entry point returning [`WasmError`].
pub fn encode_from_rgba8_raw(
    width: u32,
    height: u32,
    rgba: &[u8],
    format: &str,
) -> Result<Vec<u8>, WasmError> {
    let budget = WasmResourceBudget::new();
    encode_from_rgba8_with_budget(budget.as_budget(), width, height, rgba, format)
}

/// Pure-Rust `apply_op_chain_rgba8` entry point returning [`WasmError`].
pub fn apply_op_chain_rgba8_raw(
    width: u32,
    height: u32,
    rgba: &[u8],
    ops_json: &str,
    rect_json: Option<&str>,
) -> Result<Vec<u8>, WasmError> {
    let budget = WasmResourceBudget::new();
    let backend = CpuBackend::new();
    apply_op_chain_rgba8_with_backend(
        &backend,
        budget.as_budget(),
        width,
        height,
        rgba,
        ops_json,
        rect_json,
    )
}

/// Pure-Rust `develop_dng_to_rgba8` entry point returning [`WasmError`].
pub fn develop_dng_to_rgba8_raw(
    bytes: &[u8],
    profile_toml: Option<&str>,
    budget_json: Option<&str>,
) -> Result<WasmDecodedRgba8, WasmError> {
    let budget = parse_optional_budget(budget_json)?;
    develop_dng_to_rgba8_with_budget(budget.as_budget(), bytes, profile_toml)
}

/// Pure-Rust `develop_camera_raw_to_rgba8` entry point returning [`WasmError`].
#[cfg(feature = "raw")]
pub fn develop_camera_raw_to_rgba8_raw(
    bytes: &[u8],
    profile_toml: Option<&str>,
    budget_json: Option<&str>,
) -> Result<WasmDecodedRgba8, WasmError> {
    let budget = parse_optional_budget(budget_json)?;
    develop_camera_raw_to_rgba8_with_budget(budget.as_budget(), bytes, profile_toml)
}

/// Probe untrusted image bytes (`B1-B10` container preflight) without decoding pixel buffers.
#[wasm_bindgen]
pub fn probe_bytes(bytes: &[u8], budget_json: Option<String>) -> Result<WasmProbeReport, JsValue> {
    probe_bytes_raw(bytes, budget_json.as_deref()).map_err(WasmError::into_js_value)
}

/// Decode encoded image bytes into tightly-packed RGBA8 `{ width, height, format, rgba }`.
#[wasm_bindgen]
pub fn decode_to_rgba8(
    bytes: &[u8],
    format_hint: Option<String>,
    budget_json: Option<String>,
) -> Result<WasmDecodedRgba8, JsValue> {
    decode_to_rgba8_raw(bytes, format_hint.as_deref(), budget_json.as_deref())
        .map_err(WasmError::into_js_value)
}

/// Encode tightly-packed RGBA8 pixels into the requested codec container format.
#[wasm_bindgen]
pub fn encode_from_rgba8(
    width: u32,
    height: u32,
    rgba: &[u8],
    format: &str,
) -> Result<Vec<u8>, JsValue> {
    encode_from_rgba8_raw(width, height, rgba, format).map_err(WasmError::into_js_value)
}

/// Execute a JSON `OpChain` over RGBA8 pixels restricted to an optional JSON `RectU32`.
#[wasm_bindgen]
pub fn apply_op_chain_rgba8(
    width: u32,
    height: u32,
    rgba: &[u8],
    ops_json: &str,
    rect_json: Option<String>,
) -> Result<Vec<u8>, JsValue> {
    apply_op_chain_rgba8_raw(width, height, rgba, ops_json, rect_json.as_deref())
        .map_err(WasmError::into_js_value)
}

/// Develop a DNG Bayer CFA container into sRGB RGBA8 using an optional camera profile TOML.
#[wasm_bindgen]
pub fn develop_dng_to_rgba8(
    bytes: &[u8],
    profile_toml: Option<String>,
    budget_json: Option<String>,
) -> Result<WasmDecodedRgba8, JsValue> {
    develop_dng_to_rgba8_raw(bytes, profile_toml.as_deref(), budget_json.as_deref())
        .map_err(WasmError::into_js_value)
}

/// Develop a vendor camera RAW container (`CR2`/`NEF`/`ARW`/`ORF`/`RW2`/`RAF`) into sRGB RGBA8
/// using an optional fallback camera profile TOML (defaults to the built-in clean-room camera
/// registry).
#[cfg(feature = "raw")]
#[wasm_bindgen]
pub fn develop_camera_raw_to_rgba8(
    bytes: &[u8],
    profile_toml: Option<String>,
    budget_json: Option<String>,
) -> Result<WasmDecodedRgba8, JsValue> {
    develop_camera_raw_to_rgba8_raw(bytes, profile_toml.as_deref(), budget_json.as_deref())
        .map_err(WasmError::into_js_value)
}

fn parse_optional_budget(budget_json: Option<&str>) -> Result<WasmResourceBudget, WasmError> {
    match budget_json
        .map(str::trim)
        .filter(|s| !s.is_empty() && *s != "null")
    {
        None => Ok(WasmResourceBudget::new()),
        Some(json) => WasmResourceBudget::from_json_str(json),
    }
}

fn parse_format_str(format: &str) -> Result<CodecFormat, WasmError> {
    let trimmed = format.trim();
    if trimmed.is_empty() {
        return Err(WasmError::invalid_argument(
            "codec format must be non-empty",
        ));
    }
    let fmt = CodecFormat::from_id(trimmed)
        .ok_or_else(|| WasmError::unsupported(format!("unknown image format `{trimmed}`")))?;
    if !is_format_enabled(fmt) {
        return Err(WasmError::unsupported(format!(
            "codec feature `{}` is not enabled in this `{}` WASM profile",
            fmt.id(),
            active_profile_name()
        )));
    }
    Ok(fmt)
}

fn rgba8_bytes_checked(
    width: u32,
    height: u32,
    budget: &ResourceBudget,
) -> Result<usize, WasmError> {
    let pixels = budget.check_dimensions(width, height)?;
    let rgba_bytes = pixels
        .checked_mul(4)
        .ok_or_else(|| ImgError::overflow("rgba8_byte_count", Some(pixels), Some(4)))?;
    budget.check_alloc_bytes(rgba_bytes)?;
    usize::try_from(rgba_bytes)
        .map_err(|_| WasmError::from(ImgError::overflow("rgba8_usize", Some(rgba_bytes), None)))
}

fn validate_rgba8_slice(
    width: u32,
    height: u32,
    rgba: &[u8],
    budget: &ResourceBudget,
) -> Result<usize, WasmError> {
    let expected = rgba8_bytes_checked(width, height, budget)?;
    if rgba.len() != expected {
        return Err(WasmError::from(ImgError::malformed_bounds(
            "RGBA8 buffer byte length mismatch",
            None,
            expected as u64,
            rgba.len() as u64,
        )));
    }
    Ok(expected)
}

fn decode_to_rgba8_with_budget(
    budget: &ResourceBudget,
    bytes: &[u8],
    format_hint: Option<&str>,
) -> Result<WasmDecodedRgba8, WasmError> {
    let hint = format_hint
        .map(str::trim)
        .filter(|s| !s.is_empty() && *s != "null");
    let (fmt, decoded) = match hint {
        Some(f) => {
            let fmt = parse_format_str(f)?;
            let _ = check_container_preflight(bytes, budget)?;
            let decoded = decode_format(bytes, fmt, budget)?;
            (fmt, decoded)
        }
        None => {
            let (fmt, decoded) = decode_auto(bytes, budget)?;
            if !is_format_enabled(fmt) {
                return Err(WasmError::unsupported(format!(
                    "codec feature `{}` is not enabled in this `{}` WASM profile",
                    fmt.id(),
                    active_profile_name()
                )));
            }
            (fmt, decoded)
        }
    };

    WasmDecodedRgba8::from_decoded(fmt.id(), decoded, budget)
}

fn decoded_to_rgba8_bytes(
    decoded: DecodedImage,
    budget: &ResourceBudget,
) -> Result<Vec<u8>, WasmError> {
    let expected = rgba8_bytes_checked(decoded.spec.width, decoded.spec.height, budget)?;
    let spec_bytes = decoded.spec.buffer_bytes()?;
    if decoded.data.len() != spec_bytes {
        return Err(WasmError::from(ImgError::malformed_bounds(
            "decoded pixel buffer byte length mismatch",
            None,
            spec_bytes as u64,
            decoded.data.len() as u64,
        )));
    }

    let is_linear = decoded.spec.color.transfer == TransferFn::Linear;
    if !is_linear && decoded.spec.format == PixelFormat::RGBA8 && decoded.data.len() == expected {
        return Ok(decoded.data);
    }

    if !is_linear
        && !decoded.spec.format.is_planar
        && decoded.spec.format.sample_type == libimg_core::SampleType::U8
    {
        let mut out = Vec::with_capacity(expected);
        match decoded.spec.format.layout {
            libimg_core::ChannelLayout::Gray => {
                for &g in &decoded.data {
                    out.extend_from_slice(&[g, g, g, 255]);
                }
                return Ok(out);
            }
            libimg_core::ChannelLayout::GrayAlpha => {
                for px in decoded.data.as_chunks::<2>().0 {
                    out.extend_from_slice(&[px[0], px[0], px[0], px[1]]);
                }
                return Ok(out);
            }
            libimg_core::ChannelLayout::Rgb => {
                for px in decoded.data.as_chunks::<3>().0 {
                    out.extend_from_slice(&[px[0], px[1], px[2], 255]);
                }
                return Ok(out);
            }
            libimg_core::ChannelLayout::Rgba => {
                return Ok(decoded.data);
            }
            _ => {}
        }
    }

    let rgba_f32_bytes = decoded
        .spec
        .pixel_count()?
        .checked_mul(16)
        .ok_or_else(|| ImgError::overflow("decoded_to_rgba_f32", None, None))?;
    budget.check_alloc_bytes(rgba_f32_bytes)?;

    let mut pixels = decoded.to_rgba_f32()?;
    if is_linear {
        for px in &mut pixels {
            *px = eval_linear_to_srgb(*px);
        }
    }

    let px_count = expected / 4;
    if pixels.len() != px_count {
        return Err(WasmError::from(ImgError::malformed_bounds(
            "RGBA f32 slice length mismatch",
            None,
            px_count as u64,
            pixels.len() as u64,
        )));
    }
    let mut out = vec![0u8; expected];
    CpuBackend::new().rgba_f32_to_u8(&pixels, &mut out);
    Ok(out)
}

fn encode_from_rgba8_with_budget(
    budget: &ResourceBudget,
    width: u32,
    height: u32,
    rgba: &[u8],
    format: &str,
) -> Result<Vec<u8>, WasmError> {
    let _ = validate_rgba8_slice(width, height, rgba, budget)?;
    let fmt = parse_format_str(format)?;

    #[cfg(any(feature = "exr", feature = "hdr"))]
    if matches!(fmt, CodecFormat::Exr | CodecFormat::Hdr) {
        let pixels = budget.check_dimensions(width, height)?;
        let f32_bytes = pixels
            .checked_mul(16)
            .ok_or_else(|| ImgError::overflow("encode_exr_f32_bytes", Some(pixels), Some(16)))?;
        budget.check_alloc_bytes(f32_bytes)?;
        let f32_len = usize::try_from(f32_bytes)
            .map_err(|_| ImgError::overflow("encode_exr_f32_usize", Some(f32_bytes), None))?;
        let mut linear_bytes = Vec::with_capacity(f32_len);
        for px in rgba.as_chunks::<4>().0 {
            let r = srgb_to_linear_channel(f32::from(px[0]) / 255.0);
            let g = srgb_to_linear_channel(f32::from(px[1]) / 255.0);
            let b = srgb_to_linear_channel(f32::from(px[2]) / 255.0);
            let a = f32::from(px[3]) / 255.0;
            for ch in [r, g, b, a] {
                linear_bytes.extend_from_slice(&ch.to_ne_bytes());
            }
        }
        let mut spec = ImageSpec::new(width, height, PixelFormat::RGBA_F32)?;
        spec.color.transfer = TransferFn::Linear;
        let img = DecodedImage::new(spec, DecodeCapabilities::default(), linear_bytes)?;
        return Ok(encode_format(&img, fmt)?);
    }

    #[cfg(feature = "farbfeld")]
    if fmt == CodecFormat::Farbfeld {
        let pixels = budget.check_dimensions(width, height)?;
        let u16_bytes = pixels.checked_mul(8).ok_or_else(|| {
            ImgError::overflow("encode_farbfeld_u16_bytes", Some(pixels), Some(8))
        })?;
        budget.check_alloc_bytes(u16_bytes)?;
        let u16_len = usize::try_from(u16_bytes)
            .map_err(|_| ImgError::overflow("encode_farbfeld_u16_usize", Some(u16_bytes), None))?;
        let mut expanded = Vec::with_capacity(u16_len);
        for &b in rgba {
            expanded.extend_from_slice(&(u16::from(b) * 257).to_ne_bytes());
        }
        let spec = ImageSpec::new(width, height, PixelFormat::RGBA16)?;
        let img = DecodedImage::new(spec, DecodeCapabilities::default(), expanded)?;
        return Ok(encode_format(&img, fmt)?);
    }

    #[cfg(feature = "jpeg_encode")]
    if fmt == CodecFormat::Jpeg {
        let spec = ImageSpec::new(width, height, PixelFormat::RGBA8)?;
        return Ok(libimg_codec::encode_jpeg_with_budget(
            &spec,
            rgba,
            libimg_codec::JpegEncodeOptions::default(),
            None,
            budget,
        )?);
    }

    let spec = ImageSpec::new(width, height, PixelFormat::RGBA8)?;
    #[cfg(feature = "png")]
    if fmt == CodecFormat::Png {
        return Ok(libimg_codec::encode_png(&spec, rgba)?);
    }
    let img = DecodedImage::new(spec, DecodeCapabilities::default(), rgba.to_vec())?;
    Ok(encode_format(&img, fmt)?)
}

/// Compact `Vec`-backed JSON value parsed via `serde_json`'s `deserialize_any`.
///
/// Reuses `serde_json` for RFC 8259 parsing and recursion limits while avoiding
/// `serde::private::de::Content` monomorphization (from `#[serde(untagged)]` and
/// `#[serde(tag = "op")]`), `BTreeMap`, and `serde::de::Error::invalid_type` (which
/// otherwise pulls `zmij` and `core::num::flt2dec` into the WASM bundle).
enum JsonVal {
    Null,
    Bool(bool),
    U64(u64),
    I64(i64),
    F64(f64),
    Str(String),
    Array(Vec<JsonVal>),
    Object(Vec<(String, JsonVal)>),
}

impl<'de> Deserialize<'de> for JsonVal {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct JsonValVisitor;

        impl<'de> Visitor<'de> for JsonValVisitor {
            type Value = JsonVal;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("any valid JSON value")
            }

            fn visit_bool<E>(self, v: bool) -> Result<JsonVal, E> {
                Ok(JsonVal::Bool(v))
            }

            fn visit_i64<E>(self, v: i64) -> Result<JsonVal, E> {
                Ok(JsonVal::I64(v))
            }

            fn visit_u64<E>(self, v: u64) -> Result<JsonVal, E> {
                Ok(JsonVal::U64(v))
            }

            fn visit_f64<E>(self, v: f64) -> Result<JsonVal, E> {
                Ok(JsonVal::F64(v))
            }

            fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<JsonVal, E> {
                Ok(JsonVal::Str(v.to_owned()))
            }

            fn visit_string<E>(self, v: String) -> Result<JsonVal, E> {
                Ok(JsonVal::Str(v))
            }

            fn visit_none<E>(self) -> Result<JsonVal, E> {
                Ok(JsonVal::Null)
            }

            fn visit_unit<E>(self) -> Result<JsonVal, E> {
                Ok(JsonVal::Null)
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<JsonVal, A::Error> {
                let mut out = Vec::new();
                while let Some(elem) = seq.next_element()? {
                    out.push(elem);
                }
                Ok(JsonVal::Array(out))
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<JsonVal, A::Error> {
                let mut out = Vec::new();
                while let Some((k, v)) = map.next_entry::<String, JsonVal>()? {
                    out.push((k, v));
                }
                Ok(JsonVal::Object(out))
            }
        }

        deserializer.deserialize_any(JsonValVisitor)
    }
}

impl JsonVal {
    fn as_obj(&self) -> Result<JsonObj<'_>, String> {
        match self {
            Self::Object(entries) => Ok(JsonObj(entries)),
            _ => Err("expected JSON object".to_owned()),
        }
    }

    fn as_array(&self) -> Result<&[JsonVal], String> {
        match self {
            Self::Array(items) => Ok(items),
            _ => Err("expected JSON array".to_owned()),
        }
    }

    fn as_str(&self) -> Result<&str, String> {
        match self {
            Self::Str(s) => Ok(s),
            _ => Err("expected string".to_owned()),
        }
    }

    fn as_u64(&self) -> Result<u64, String> {
        match *self {
            Self::U64(v) => Ok(v),
            Self::I64(v) => u64::try_from(v).map_err(|_| "expected unsigned integer".to_owned()),
            _ => Err("expected unsigned integer".to_owned()),
        }
    }

    fn as_f32(&self) -> Result<f32, String> {
        match *self {
            Self::F64(v) => Ok(v as f32),
            Self::U64(v) => Ok(v as f32),
            Self::I64(v) => Ok(v as f32),
            _ => Err("expected number".to_owned()),
        }
    }
}

fn fill_f32_slice(val: &JsonVal, out: &mut [f32]) -> Result<(), String> {
    let items = val.as_array()?;
    if items.len() != out.len() {
        return Err(format!(
            "expected array of length {}, got {}",
            out.len(),
            items.len()
        ));
    }
    for (dst, item) in out.iter_mut().zip(items) {
        *dst = item.as_f32()?;
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct JsonObj<'a>(&'a [(String, JsonVal)]);

impl<'a> JsonObj<'a> {
    fn get_opt(self, key: &str) -> Result<Option<&'a JsonVal>, String> {
        let mut found = None;
        for (k, v) in self.0 {
            if k == key {
                if found.is_some() {
                    return Err(format!("duplicate field `{key}`"));
                }
                found = Some(v);
            }
        }
        Ok(found)
    }

    fn get(self, key: &str) -> Result<&'a JsonVal, String> {
        self.get_opt(key)?
            .ok_or_else(|| format!("missing field `{key}`"))
    }

    fn u64(self, key: &str) -> Result<u64, String> {
        self.get(key)?.as_u64()
    }

    fn u32(self, key: &str) -> Result<u32, String> {
        u32::try_from(self.u64(key)?).map_err(|_| format!("field `{key}` out of u32 range"))
    }

    fn f32(self, key: &str) -> Result<f32, String> {
        self.get(key)?.as_f32()
    }

    fn f32x4(self, key: &str) -> Result<[f32; 4], String> {
        let mut out = [0.0; 4];
        fill_f32_slice(self.get(key)?, &mut out)?;
        Ok(out)
    }

    fn f32_mat<const N: usize>(self, key: &str) -> Result<[[f32; N]; N], String> {
        let rows = self.get(key)?.as_array()?;
        if rows.len() != N {
            return Err(format!("expected array of length {N}, got {}", rows.len()));
        }
        let mut out = [[0.0; N]; N];
        for (dst, row) in out.iter_mut().zip(rows) {
            fill_f32_slice(row, dst)?;
        }
        Ok(out)
    }

    fn sample_type(self, key: &str) -> Result<SampleType, String> {
        match self.get(key)?.as_str()? {
            "u8" => Ok(SampleType::U8),
            "u16" => Ok(SampleType::U16),
            "f16" => Ok(SampleType::F16),
            "f32" => Ok(SampleType::F32),
            other => Err(format!("unknown sample type `{other}`")),
        }
    }
}

fn parse_json_val(json: &str, label: &str) -> Result<JsonVal, WasmError> {
    serde_json::from_str(json)
        .map_err(|e| WasmError::invalid_argument(format!("invalid {label} JSON: {e}")))
}

fn invalid_json(label: &str, err: String) -> WasmError {
    WasmError::invalid_argument(format!("invalid {label} JSON: {err}"))
}

fn parse_budget_json(json: &str) -> Result<ResourceBudget, WasmError> {
    let val = parse_json_val(json, "budget")?;
    let parse = || -> Result<ResourceBudget, String> {
        let o = val.as_obj()?;
        Ok(ResourceBudget {
            max_width: o.u32("max_width")?,
            max_height: o.u32("max_height")?,
            max_pixels: o.u64("max_pixels")?,
            max_live_bytes: o.u64("max_live_bytes")?,
            max_total_bytes: o.u64("max_total_bytes")?,
            max_wall_ms: o.u64("max_wall_ms")?,
            max_frames: o.u32("max_frames")?,
            max_ifd_entries: o.u32("max_ifd_entries")?,
            max_scans: o.u32("max_scans")?,
            max_decompressed_ratio: o.u32("max_decompressed_ratio")?,
            max_chunk_bytes: o.u64("max_chunk_bytes")?,
            max_recursion_depth: o.u32("max_recursion_depth")?,
            max_bytes_read: o.u64("max_bytes_read")?,
            max_range_requests: o.u64("max_range_requests")?,
            max_metadata_bytes: o.u64("max_metadata_bytes")?,
            max_tile_count: o.u64("max_tile_count")?,
        })
    };
    parse().map_err(|e| invalid_json("budget", e))
}

fn parse_rect_json(json: &str) -> Result<RectU32, WasmError> {
    let val = parse_json_val(json, "rect")?;
    let parse = || -> Result<RectU32, String> {
        let o = val.as_obj()?;
        Ok(RectU32 {
            x: o.u32("x")?,
            y: o.u32("y")?,
            width: o.u32("width")?,
            height: o.u32("height")?,
        })
    };
    parse().map_err(|e| invalid_json("rect", e))
}

fn parse_op_val(val: &JsonVal) -> Result<Op, String> {
    let o = val.as_obj()?;
    // Tag names match `Op`'s `#[serde(tag = "op", rename_all = "snake_case")]` wire format.
    match o.get("op")?.as_str()? {
        "add" => Ok(Op::Add {
            value: o.f32x4("value")?,
        }),
        "mul" => Ok(Op::Mul {
            value: o.f32x4("value")?,
        }),
        "fma" => Ok(Op::Fma {
            mul: o.f32x4("mul")?,
            add: o.f32x4("add")?,
        }),
        "clamp" => Ok(Op::Clamp {
            min: o.f32x4("min")?,
            max: o.f32x4("max")?,
        }),
        "gamma" => Ok(Op::Gamma {
            gamma: o.f32x4("gamma")?,
        }),
        "levels" => Ok(Op::Levels {
            in_min: o.f32x4("in_min")?,
            in_max: o.f32x4("in_max")?,
            gamma: o.f32x4("gamma")?,
            out_min: o.f32x4("out_min")?,
            out_max: o.f32x4("out_max")?,
        }),
        "exposure" => Ok(Op::Exposure { ev: o.f32("ev")? }),
        "white_balance" => {
            let mut scales = [0.0; 3];
            fill_f32_slice(o.get("scales")?, &mut scales)?;
            Ok(Op::WhiteBalance { scales })
        }
        "color_matrix3x3" => Ok(Op::ColorMatrix3x3 {
            matrix: o.f32_mat("matrix")?,
        }),
        "color_matrix4x4" => Ok(Op::ColorMatrix4x4 {
            matrix: o.f32_mat("matrix")?,
        }),
        "invert" => Ok(Op::Invert),
        "threshold" => {
            let preserve_alpha = match o.get_opt("preserve_alpha")? {
                None => false,
                Some(JsonVal::Bool(b)) => *b,
                Some(_) => return Err("expected boolean for `preserve_alpha`".to_owned()),
            };
            Ok(Op::Threshold {
                threshold: o.f32x4("threshold")?,
                low: o.f32x4("low")?,
                high: o.f32x4("high")?,
                preserve_alpha,
            })
        }
        "lut1_d" => {
            let items = o.get("table")?.as_array()?;
            let mut table = Vec::with_capacity(items.len());
            for item in items {
                table.push(item.as_f32()?);
            }
            Ok(Op::Lut1D { table })
        }
        "srgb_to_linear" => Ok(Op::SrgbToLinear),
        "linear_to_srgb" => Ok(Op::LinearToSrgb),
        "rgb_to_luma" => Ok(Op::RgbToLuma),
        "premul" => Ok(Op::Premul),
        "unpremul" => Ok(Op::Unpremul),
        "swizzle" => {
            let items = o.get("order")?.as_array()?;
            if items.len() != 4 {
                return Err(format!("expected array of length 4, got {}", items.len()));
            }
            let mut order = [0u8; 4];
            for (dst, item) in order.iter_mut().zip(items) {
                *dst = u8::try_from(item.as_u64()?)
                    .map_err(|_| "field `order` element out of u8 range".to_owned())?;
            }
            Ok(Op::Swizzle { order })
        }
        "depth_convert" => Ok(Op::DepthConvert {
            from: o.sample_type("from")?,
            to: o.sample_type("to")?,
        }),
        "dither" => Ok(Op::Dither {
            levels: u16::try_from(o.u64("levels")?)
                .map_err(|_| "field `levels` out of u16 range".to_owned())?,
            seed: o.u64("seed")?,
        }),
        "mask_lerp" => Ok(Op::MaskLerp {
            target: o.f32x4("target")?,
            amount: o.f32("amount")?,
        }),
        other => Err(format!("unknown op variant `{other}`")),
    }
}

fn parse_ops_json(ops_json: &str) -> Result<OpChain, WasmError> {
    let val = parse_json_val(ops_json, "ops")?;
    let parse = || -> Result<Vec<Op>, String> {
        let items = match &val {
            JsonVal::Array(items) => items.as_slice(),
            JsonVal::Object(entries) => JsonObj(entries).get("ops")?.as_array()?,
            _ => return Err("expected op array or `{\"ops\": [...]}` object".to_owned()),
        };
        let mut ops = Vec::with_capacity(items.len());
        for item in items {
            ops.push(parse_op_val(item)?);
        }
        Ok(ops)
    };
    let ops = parse().map_err(|e| invalid_json("ops", e))?;
    Ok(OpChain::from_ops(ops)?)
}

fn parse_mask_from_rect_json(
    width: u32,
    height: u32,
    rect_json: Option<&str>,
    budget: &ResourceBudget,
) -> Result<Mask, WasmError> {
    match rect_json
        .map(str::trim)
        .filter(|s| !s.is_empty() && *s != "null")
    {
        None => Ok(Mask::new_full((width, height), AlphaPrecision::U8, budget)?),
        Some(json) => {
            let rect = parse_rect_json(json)?;
            let validated = RectU32::new(rect.x, rect.y, rect.width, rect.height)?;
            Ok(from_rect(
                (width, height),
                validated,
                AlphaPrecision::U8,
                budget,
            )?)
        }
    }
}

fn apply_op_chain_rgba8_with_backend(
    backend: &CpuBackend,
    budget: &ResourceBudget,
    width: u32,
    height: u32,
    rgba: &[u8],
    ops_json: &str,
    rect_json: Option<&str>,
) -> Result<Vec<u8>, WasmError> {
    let expected = validate_rgba8_slice(width, height, rgba, budget)?;
    let chain = parse_ops_json(ops_json)?;
    let mask = parse_mask_from_rect_json(width, height, rect_json, budget)?;
    let spec = ImageSpec::new(width, height, PixelFormat::RGBA8)?;
    budget.check_spec(&spec)?;
    let px_count_u64 = spec.pixel_count()?;
    let rgba_f32_bytes = px_count_u64
        .checked_mul(16)
        .ok_or_else(|| ImgError::overflow("execute_masked_pipeline_rgba_f32", None, None))?;
    budget.check_alloc_bytes(rgba_f32_bytes)?;
    let compiled = chain.compile_with_budget(budget)?;
    let px_count = usize::try_from(px_count_u64)
        .map_err(|_| ImgError::overflow("decoded_px_count_usize", None, None))?;
    let mut pixels = vec![[0.0f32; 4]; px_count];
    backend.rgba_u8_to_f32(rgba, &mut pixels);
    let mut view = ImageViewF32Mut::new(width, height, &mut pixels)?;
    let _stats =
        backend.execute_opchain_f32(&mut view, &mask, &compiled, &SequentialExecutor::new())?;
    let mut out = vec![0u8; expected];
    backend.rgba_f32_to_u8(&pixels, &mut out);
    Ok(out)
}

#[cfg(any(feature = "dng", feature = "raw"))]
fn parse_optional_profile(profile_toml: Option<&str>) -> Result<Option<CameraProfile>, WasmError> {
    match profile_toml
        .map(str::trim)
        .filter(|s| !s.is_empty() && *s != "null")
    {
        None => Ok(None),
        Some(toml_src) => Ok(Some(CameraProfile::from_toml_str(toml_src)?)),
    }
}

fn develop_dng_to_rgba8_with_budget(
    budget: &ResourceBudget,
    bytes: &[u8],
    profile_toml: Option<&str>,
) -> Result<WasmDecodedRgba8, WasmError> {
    budget.validate()?;
    #[cfg(feature = "dng")]
    {
        let report = check_container_preflight(bytes, budget)?;
        if report.container != ContainerKind::Tiff {
            return Err(WasmError::from(ImgError::malformed(
                format!("expected TIFF/DNG container, got {:?}", report.container),
                Some(0),
            )));
        }
        let fallback = parse_optional_profile(profile_toml)?;
        let dng = libimg_raw::decode_dng(bytes, budget)?;
        let params = DevelopParams::from_dng_metadata(&dng.metadata, fallback.as_ref())?;
        let (spec, caps, data) = libimg_raw::develop_raw(&dng.mosaic, &params, budget)?;
        drop(dng);
        let decoded = DecodedImage::new(spec, caps, data)?;
        WasmDecodedRgba8::from_decoded(CodecFormat::Dng.id(), decoded, budget)
    }
    #[cfg(not(feature = "dng"))]
    {
        let _ = (bytes, profile_toml, ContainerKind::Tiff);
        Err(WasmError::unsupported(format!(
            "codec feature `dng` is not enabled in this `{}` WASM profile",
            active_profile_name()
        )))
    }
}

#[cfg(feature = "raw")]
fn develop_camera_raw_to_rgba8_with_budget(
    budget: &ResourceBudget,
    bytes: &[u8],
    profile_toml: Option<&str>,
) -> Result<WasmDecodedRgba8, WasmError> {
    budget.validate()?;
    let fallback = parse_optional_profile(profile_toml)?;
    let decoded = libimg_codec::decode_camera_raw_with_profile(bytes, fallback.as_ref(), budget)?;
    WasmDecodedRgba8::from_decoded(CodecFormat::Raw.id(), decoded, budget)
}

const fn primaries_str(primaries: Primaries) -> &'static str {
    match primaries {
        Primaries::Srgb => "srgb",
        Primaries::DisplayP3 => "display_p3",
        Primaries::Rec2020 => "rec2020",
        Primaries::AdobeRgb => "adobe_rgb",
        Primaries::ProPhotoRgb => "pro_photo_rgb",
        Primaries::Xyz => "xyz",
        Primaries::Unspecified => "unspecified",
        Primaries::Custom(_) => "custom",
    }
}

const fn transfer_fn_str(transfer: TransferFn) -> &'static str {
    match transfer {
        TransferFn::Srgb => "srgb",
        TransferFn::Linear => "linear",
        TransferFn::Pq => "pq",
        TransferFn::Hlg => "hlg",
        TransferFn::Gamma22 => "gamma22",
        TransferFn::Gamma24 => "gamma24",
        TransferFn::Unspecified => "unspecified",
        TransferFn::Custom(_) => "custom",
    }
}

const fn container_kind_str(kind: ContainerKind) -> &'static str {
    match kind {
        ContainerKind::Png => "png",
        ContainerKind::Jpeg => "jpeg",
        ContainerKind::Tiff => "tiff",
        ContainerKind::Gif => "gif",
        ContainerKind::Webp => "webp",
        ContainerKind::Isobmff => "isobmff",
        ContainerKind::OpenExr => "exr",
        ContainerKind::Jxl => "jxl",
        ContainerKind::Pnm => "pnm",
        ContainerKind::Qoi => "qoi",
        ContainerKind::Bmp => "bmp",
        ContainerKind::Tga => "tga",
        ContainerKind::Hdr => "hdr",
        ContainerKind::Ico => "ico",
        ContainerKind::Farbfeld => "farbfeld",
        ContainerKind::Dds => "dds",
        ContainerKind::Psd => "psd",
        ContainerKind::Raw => "raw",
        ContainerKind::Unknown => "unknown",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn all_op_variants() -> Vec<Op> {
        vec![
            Op::Add {
                value: [0.1, -0.2, 0.0, 0.5],
            },
            Op::Mul {
                value: [1.0, 2.0, 0.5, 1.0],
            },
            Op::Fma {
                mul: [1.5, 0.5, 1.0, 1.0],
                add: [-0.1, 0.2, 0.0, 0.0],
            },
            Op::Clamp {
                min: [0.0, 0.1, 0.2, 0.0],
                max: [1.0, 0.9, 0.8, 1.0],
            },
            Op::Gamma {
                gamma: [2.2, 1.8, 1.0, 1.0],
            },
            Op::Levels {
                in_min: [0.0, 0.0, 0.0, 0.0],
                in_max: [1.0, 1.0, 1.0, 1.0],
                gamma: [1.0, 1.2, 0.8, 1.0],
                out_min: [0.05, 0.0, 0.0, 0.0],
                out_max: [0.95, 1.0, 1.0, 1.0],
            },
            Op::Exposure { ev: -0.75 },
            Op::WhiteBalance {
                scales: [1.1, 1.0, 0.9],
            },
            Op::ColorMatrix3x3 {
                matrix: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            },
            Op::ColorMatrix4x4 {
                matrix: [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ],
            },
            Op::Invert,
            Op::Threshold {
                threshold: [0.5, 0.4, 0.6, 0.5],
                low: [0.0; 4],
                high: [1.0; 4],
                preserve_alpha: true,
            },
            Op::Lut1D {
                table: vec![0.0, 0.25, 0.75, 1.0],
            },
            Op::SrgbToLinear,
            Op::LinearToSrgb,
            Op::RgbToLuma,
            Op::Premul,
            Op::Unpremul,
            Op::Swizzle {
                order: [2, 1, 0, 3],
            },
            Op::DepthConvert {
                from: SampleType::U8,
                to: SampleType::F16,
            },
            Op::Dither {
                levels: 16,
                seed: u64::MAX,
            },
            Op::MaskLerp {
                target: [0.2, 0.4, 0.6, 0.8],
                amount: 0.5,
            },
        ]
    }

    #[test]
    fn parse_ops_json_roundtrips_every_op_and_sample_type_variant() {
        let ops = all_op_variants();
        // Exhaustive match forces a compile error here whenever a new `Op` variant is added.
        let mut seen = [false; 22];
        for op in &ops {
            let idx = match op {
                Op::Add { .. } => 0,
                Op::Mul { .. } => 1,
                Op::Fma { .. } => 2,
                Op::Clamp { .. } => 3,
                Op::Gamma { .. } => 4,
                Op::Levels { .. } => 5,
                Op::Exposure { .. } => 6,
                Op::WhiteBalance { .. } => 7,
                Op::ColorMatrix3x3 { .. } => 8,
                Op::ColorMatrix4x4 { .. } => 9,
                Op::Invert => 10,
                Op::Threshold { .. } => 11,
                Op::Lut1D { .. } => 12,
                Op::SrgbToLinear => 13,
                Op::LinearToSrgb => 14,
                Op::RgbToLuma => 15,
                Op::Premul => 16,
                Op::Unpremul => 17,
                Op::Swizzle { .. } => 18,
                Op::DepthConvert { .. } => 19,
                Op::Dither { .. } => 20,
                Op::MaskLerp { .. } => 21,
            };
            seen[idx] = true;
        }
        assert!(seen.iter().all(|&b| b));

        let arr_json = serde_json::to_string(&ops).unwrap();
        let parsed_arr = parse_ops_json(&arr_json).unwrap();
        let serde_arr: Vec<Op> = serde_json::from_str(&arr_json).unwrap();
        assert_eq!(parsed_arr.ops, serde_arr);
        assert_eq!(parsed_arr.ops, ops);

        let chain = OpChain::from_ops(ops.clone()).unwrap();
        let obj_json = serde_json::to_string(&chain).unwrap();
        let parsed_obj = parse_ops_json(&obj_json).unwrap();
        assert_eq!(parsed_obj, chain);

        // Exhaustive SampleType coverage.
        let sample_types = [
            SampleType::U8,
            SampleType::U16,
            SampleType::F16,
            SampleType::F32,
        ];
        for st in sample_types {
            match st {
                SampleType::U8 | SampleType::U16 | SampleType::F16 | SampleType::F32 => {}
            }
            let op = Op::DepthConvert { from: st, to: st };
            let json = serde_json::to_string(std::slice::from_ref(&op)).unwrap();
            assert_eq!(parse_ops_json(&json).unwrap().ops, vec![op]);
        }

        // Execution parity against `libimg::ImgContext::execute_masked_pipeline`.
        let rgba: Vec<u8> = (0..(4 * 3 * 4)).map(|i| (i * 17 % 256) as u8).collect();
        let rect = RectU32::new(1, 0, 2, 2).unwrap();
        let rect_json = serde_json::to_string(&rect).unwrap();
        let got = apply_op_chain_rgba8_raw(4, 3, &rgba, &arr_json, Some(&rect_json)).unwrap();
        let ctx = libimg::ImgContext::default_context().unwrap();
        let mask = from_rect((4, 3), rect, AlphaPrecision::U8, ctx.budget()).unwrap();
        let input = DecodedImage::new(
            ImageSpec::new(4, 3, PixelFormat::RGBA8).unwrap(),
            DecodeCapabilities::default(),
            rgba,
        )
        .unwrap();
        let (exp, _) = ctx.execute_masked_pipeline(&input, &mask, &chain).unwrap();
        assert_eq!(got, exp.data);
    }

    #[test]
    fn compact_json_parsers_match_serde_edge_cases() {
        // Reordered `op` tag, omitted `#[serde(default)] preserve_alpha`, unknown fields, ints as f32.
        let thr_json = r#"[{"threshold":[0,0,0,0],"low":[-1,0,0,0],"high":[1,1,1,1],"extra":null,"op":"threshold"}]"#;
        assert_eq!(
            parse_ops_json(thr_json).unwrap().ops,
            serde_json::from_str::<Vec<Op>>(thr_json).unwrap()
        );
        // Unit variant with extra field and escaped key.
        let unit_json = r#"{"ops":[{"\u006fp":"invert","ignored":[1,2]}],"extra":true}"#;
        assert_eq!(
            parse_ops_json(unit_json).unwrap(),
            serde_json::from_str::<OpChain>(unit_json).unwrap()
        );
        // Extra field on RectU32 is ignored; `-0` is parsed by serde_json as `-0.0` (f64),
        // so it is rejected for unsigned integers and preserved as `-0.0` for floats.
        let rect_extra = r#"{"x":0,"y":0,"width":2,"height":3,"extra":"ok"}"#;
        assert_eq!(
            parse_rect_json(rect_extra).unwrap(),
            serde_json::from_str::<RectU32>(rect_extra).unwrap()
        );
        let rect_neg_zero = r#"{"x":-0,"y":0,"width":2,"height":3}"#;
        assert!(serde_json::from_str::<RectU32>(rect_neg_zero).is_err());
        assert_eq!(
            parse_rect_json(rect_neg_zero).unwrap_err().code,
            "INVALID_ARGUMENT"
        );
        let ev_neg_zero = r#"[{"op":"exposure","ev":-0}]"#;
        let Op::Exposure { ev: got_ev } = parse_ops_json(ev_neg_zero).unwrap().ops[0] else {
            panic!("expected Exposure");
        };
        let Op::Exposure { ev: exp_ev } = serde_json::from_str::<Vec<Op>>(ev_neg_zero).unwrap()[0]
        else {
            panic!("expected Exposure");
        };
        assert_eq!(got_ev.to_bits(), exp_ev.to_bits());

        // Invalid ops JSON cases rejected with INVALID_ARGUMENT.
        for bad in [
            "null",
            "123",
            r#"{}"#,
            r#"{"ops":[],"ops":[]}"#,
            r#"[{"op":"invert","op":"invert"}]"#,
            r#"[{"op":"unknown_op"}]"#,
            r#"[{"op":42}]"#,
            r#"[{"op":"exposure"}]"#,
            r#"[{"op":"exposure","ev":1.0,"ev":2.0}]"#,
            r#"[{"op":"exposure","ev":"1.0"}]"#,
            r#"[{"op":"exposure","ev":1e400}]"#,
            r#"[{"op":"add","value":[1,2,3]}]"#,
            r#"[{"op":"white_balance","scales":[1,2,3,4]}]"#,
            r#"[{"op":"color_matrix3x3","matrix":[[1,0,0],[0,1,0]]}]"#,
            r#"[{"op":"threshold","threshold":[0,0,0,0],"low":[0,0,0,0],"high":[1,1,1,1],"preserve_alpha":null}]"#,
            r#"[{"op":"swizzle","order":[0,1,2,256]}]"#,
            r#"[{"op":"swizzle","order":[0,1,2]}]"#,
            r#"[{"op":"depth_convert","from":"u8","to":"f64"}]"#,
            r#"[{"op":"dither","levels":65536,"seed":0}]"#,
            r#"[{"op":"dither","levels":2,"seed":-1}]"#,
            r#"[{"op":"dither","levels":2,"seed":1.5}]"#,
            r#"[{"op":"dither","levels":2,"seed":18446744073709551616}]"#,
        ] {
            let err = parse_ops_json(bad).unwrap_err();
            assert_eq!(err.code, "INVALID_ARGUMENT", "case: {bad}");
            assert!(
                serde_json::from_str::<Vec<Op>>(bad).is_err()
                    && serde_json::from_str::<OpChain>(bad).is_err(),
                "serde parity mismatch for case: {bad}"
            );
        }

        // `1e300` fits in f64 and overflows f32 to inf, rejected by `Op::validate()` (matches serde).
        let inf_op = r#"[{"op":"exposure","ev":1e300}]"#;
        assert!(serde_json::from_str::<Vec<Op>>(inf_op).is_ok());
        assert_eq!(
            parse_ops_json(inf_op).unwrap_err().code,
            "MALFORMED_CONTAINER"
        );

        // Deep nesting hits serde_json's recursion limit cleanly without stack overflow.
        let deep = format!("{}{}", "[".repeat(200), "]".repeat(200));
        assert_eq!(parse_ops_json(&deep).unwrap_err().code, "INVALID_ARGUMENT");

        // Rect edge cases.
        for bad in [
            r#"[]"#,
            r#"{"x":0,"y":0,"width":1}"#,
            r#"{"x":0,"x":0,"y":0,"width":1,"height":1}"#,
            r#"{"x":-1,"y":0,"width":1,"height":1}"#,
            r#"{"x":1.0,"y":0,"width":1,"height":1}"#,
            r#"{"x":4294967296,"y":0,"width":1,"height":1}"#,
        ] {
            assert_eq!(
                parse_rect_json(bad).unwrap_err().code,
                "INVALID_ARGUMENT",
                "case: {bad}"
            );
        }

        // Budget edge cases: roundtrip, duplicate field, missing field, u32 overflow, float.
        let base_json = serde_json::to_string(&ResourceBudget::strict()).unwrap();
        assert_eq!(
            parse_budget_json(&base_json).unwrap(),
            ResourceBudget::strict()
        );
        let dup_json = format!(r#"{{"max_width":1,{}"#, &base_json[1..]);
        assert_eq!(
            parse_budget_json(&dup_json).unwrap_err().code,
            "INVALID_ARGUMENT"
        );
        let mut val: serde_json::Value = serde_json::from_str(&base_json).unwrap();
        val["max_width"] = serde_json::json!(u64::from(u32::MAX) + 1);
        assert_eq!(
            parse_budget_json(&val.to_string()).unwrap_err().code,
            "INVALID_ARGUMENT"
        );
        val["max_width"] = serde_json::json!(16.5);
        assert_eq!(
            parse_budget_json(&val.to_string()).unwrap_err().code,
            "INVALID_ARGUMENT"
        );
        val.as_object_mut().unwrap().remove("max_width");
        assert_eq!(
            parse_budget_json(&val.to_string()).unwrap_err().code,
            "INVALID_ARGUMENT"
        );

        // `WasmEngine::with_budget` still rejects an unvalidated deserialized budget.
        let bad_budget = WasmResourceBudget {
            inner: ResourceBudget {
                max_live_bytes: 0,
                ..ResourceBudget::default()
            },
        };
        assert_eq!(
            WasmEngine::with_budget(bad_budget).unwrap_err().code,
            "MALFORMED_CONTAINER"
        );
    }

    #[test]
    fn decoded_to_rgba8_bytes_matches_from_rgba_f32() {
        let budget = ResourceBudget::default();

        // All 65,536 u16 channel values (packed as 16,384 RGBA16 pixels).
        let mut u16_bytes = Vec::with_capacity(65_536 * 2);
        for v in 0u16..=u16::MAX {
            u16_bytes.extend_from_slice(&v.to_ne_bytes());
        }
        let u16_spec = ImageSpec::new(128, 128, PixelFormat::RGBA16).unwrap();
        let u16_img =
            DecodedImage::new(u16_spec, DecodeCapabilities::default(), u16_bytes).unwrap();
        let u16_f32 = u16_img.to_rgba_f32().unwrap();
        let exp_u16 = DecodedImage::from_rgba_f32(
            ImageSpec::new(128, 128, PixelFormat::RGBA8).unwrap(),
            DecodeCapabilities::default(),
            &u16_f32,
        )
        .unwrap()
        .data;
        assert_eq!(decoded_to_rgba8_bytes(u16_img, &budget).unwrap(), exp_u16);

        // Edge-case f32 values in both sRGB and linear transfer.
        let samples: [f32; 12] = [
            f32::NAN,
            -f32::NAN,
            f32::NEG_INFINITY,
            f32::INFINITY,
            -1.0,
            -0.0,
            0.0,
            f32::from_bits(0x3eff_ffff) / 255.0,
            0.5 / 255.0,
            0.5,
            1.0,
            2.0,
        ];
        let mut f32_bytes = Vec::with_capacity(samples.len() * 4);
        for s in samples {
            f32_bytes.extend_from_slice(&s.to_ne_bytes());
        }
        for transfer in [TransferFn::Srgb, TransferFn::Linear] {
            let mut spec = ImageSpec::new(3, 1, PixelFormat::RGBA_F32).unwrap();
            spec.color.transfer = transfer;
            let img =
                DecodedImage::new(spec, DecodeCapabilities::default(), f32_bytes.clone()).unwrap();
            let mut px = img.to_rgba_f32().unwrap();
            if transfer == TransferFn::Linear {
                for p in &mut px {
                    *p = eval_linear_to_srgb(*p);
                }
            }
            let exp = DecodedImage::from_rgba_f32(
                ImageSpec::new(3, 1, PixelFormat::RGBA8).unwrap(),
                DecodeCapabilities::default(),
                &px,
            )
            .unwrap()
            .data;
            assert_eq!(decoded_to_rgba8_bytes(img, &budget).unwrap(), exp);
        }
    }
}
