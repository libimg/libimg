#![forbid(unsafe_code)]

//! Tier-1 WebAssembly (`wasm32-unknown-unknown`) bindings and pure-Rust wrappers for `libimg`.
//!
//! Feature profiles:
//! - `minimal`: `png` + `jpeg` (JPEG decode-only; keeps `minimal` within the `H7` Brotli budget)
//! - `web_default` (default): `png` + `jpeg` + `jpeg_encode` + `webp` + `gif` + `qoi` + `pnm`
//! - `full_raw_hdr`: all web codecs + `exr` + `tiff` + `dng` + `raw` + `bmp` + `tga` + `hdr` +
//!   `ico` + `avif` + `farbfeld` + `dds` + `psd`

use std::ops::Deref;

use libimg::ImgContext;
use libimg_codec::{
    CodecFormat, ContainerKind, DecodedImage, PreflightReport, check_container_preflight,
    decode_auto,
};
use libimg_core::{
    BudgetKind, DecodeCapabilities, ErrorContext, ImageSpec, ImgError, PixelFormat, Primaries,
    ResourceBudget, TransferFn,
};
use libimg_ir::{AlphaPrecision, Mask, Op, OpChain, RectU32, from_rect};
use libimg_ops::color::eval_linear_to_srgb;
#[cfg(any(feature = "exr", feature = "hdr"))]
use libimg_ops::color::srgb_to_linear_channel;
#[cfg(not(any(feature = "dng", feature = "raw")))]
use libimg_raw as _;
#[cfg(any(feature = "dng", feature = "raw"))]
use libimg_raw::CameraProfile;
#[cfg(feature = "dng")]
use libimg_raw::DevelopParams;
use serde::{Deserialize, Serialize};
use thiserror::Error;
use wasm_bindgen::prelude::*;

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
        let parsed: ResourceBudget = serde_json::from_str(json)
            .map_err(|e| WasmError::invalid_argument(format!("invalid budget JSON: {e}")))?;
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

/// Stateful WASM engine owning a validated [`WasmResourceBudget`] and [`ImgContext`].
#[wasm_bindgen]
#[derive(Debug, Clone)]
pub struct WasmEngine {
    ctx: ImgContext,
    budget: WasmResourceBudget,
}

impl WasmEngine {
    /// Construct a [`WasmEngine`] from a validated [`WasmResourceBudget`].
    pub fn with_budget(budget: WasmResourceBudget) -> Result<Self, WasmError> {
        let ctx = ImgContext::new(budget.as_budget().clone())?;
        Ok(Self { ctx, budget })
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
        decode_to_rgba8_with_ctx(&self.ctx, self.budget.as_budget(), bytes, format_hint)
    }

    /// Pure-Rust encode from RGBA8 under `self.budget`.
    pub fn encode_from_rgba8_raw(
        &self,
        width: u32,
        height: u32,
        rgba: &[u8],
        format: &str,
    ) -> Result<Vec<u8>, WasmError> {
        encode_from_rgba8_with_ctx(
            &self.ctx,
            self.budget.as_budget(),
            width,
            height,
            rgba,
            format,
        )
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
        apply_op_chain_rgba8_with_ctx(
            &self.ctx,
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
        feature = "jpeg_encode"
    )) {
        "full_raw_hdr".to_owned()
    } else if cfg!(all(
        feature = "webp",
        feature = "gif",
        feature = "qoi",
        feature = "pnm",
        feature = "png",
        feature = "jpeg",
        feature = "jpeg_encode"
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
    let ctx = ImgContext::new(budget.as_budget().clone())?;
    decode_to_rgba8_with_ctx(&ctx, budget.as_budget(), bytes, format_hint)
}

/// Pure-Rust `encode_from_rgba8` entry point returning [`WasmError`].
pub fn encode_from_rgba8_raw(
    width: u32,
    height: u32,
    rgba: &[u8],
    format: &str,
) -> Result<Vec<u8>, WasmError> {
    let budget = WasmResourceBudget::new();
    let ctx = ImgContext::new(budget.as_budget().clone())?;
    encode_from_rgba8_with_ctx(&ctx, budget.as_budget(), width, height, rgba, format)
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
    let ctx = ImgContext::new(budget.as_budget().clone())?;
    apply_op_chain_rgba8_with_ctx(
        &ctx,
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

fn decode_to_rgba8_with_ctx(
    ctx: &ImgContext,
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
            let decoded = ctx.decode_bytes_as(bytes, fmt)?;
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

    let target_spec = ImageSpec::new(decoded.spec.width, decoded.spec.height, PixelFormat::RGBA8)?;
    let rgba_img = DecodedImage::from_rgba_f32(target_spec, decoded.capabilities, &pixels)?;
    Ok(rgba_img.data)
}

fn encode_from_rgba8_with_ctx(
    ctx: &ImgContext,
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
        return Ok(ctx.encode_bytes(&img, fmt)?);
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
        return Ok(ctx.encode_bytes(&img, fmt)?);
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
    let img = DecodedImage::new(spec, DecodeCapabilities::default(), rgba.to_vec())?;
    Ok(ctx.encode_bytes(&img, fmt)?)
}

#[derive(Deserialize)]
#[serde(untagged)]
enum OpChainJson {
    Chain(OpChain),
    Ops(Vec<Op>),
}

fn parse_ops_json(ops_json: &str) -> Result<OpChain, WasmError> {
    let parsed: OpChainJson = serde_json::from_str(ops_json)
        .map_err(|e| WasmError::invalid_argument(format!("invalid ops JSON: {e}")))?;
    let ops = match parsed {
        OpChainJson::Chain(chain) => chain.ops,
        OpChainJson::Ops(ops) => ops,
    };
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
            let rect: RectU32 = serde_json::from_str(json)
                .map_err(|e| WasmError::invalid_argument(format!("invalid rect JSON: {e}")))?;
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

fn apply_op_chain_rgba8_with_ctx(
    ctx: &ImgContext,
    budget: &ResourceBudget,
    width: u32,
    height: u32,
    rgba: &[u8],
    ops_json: &str,
    rect_json: Option<&str>,
) -> Result<Vec<u8>, WasmError> {
    let _ = validate_rgba8_slice(width, height, rgba, budget)?;
    let chain = parse_ops_json(ops_json)?;
    let mask = parse_mask_from_rect_json(width, height, rect_json, budget)?;
    let spec = ImageSpec::new(width, height, PixelFormat::RGBA8)?;
    let input = DecodedImage::new(spec, DecodeCapabilities::default(), rgba.to_vec())?;
    let (out, _stats) = ctx.execute_masked_pipeline(&input, &mask, &chain)?;
    Ok(out.data)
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
