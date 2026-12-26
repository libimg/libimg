//! `#[repr(C)]` ABI types, opaque handles, and boundary conversions matching
//! `include/libimg.h` 1:1.

use std::fmt;
use std::ptr;

use libimg::{
    AlphaMode, BorderMode, ColorInfo, ContainerKind, DecodedImage, FrameBlend, FrameDisposal,
    ImageSequence, ImgContext, ImgError, LoopCount, Pipeline, PreflightReport, Primaries,
    ResourceBudget, SampleType, SpatialOp, TransferFn,
};

/// Internal error pair carrying a [`LibimgStatus`] and UTF-8 diagnostic message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct FfiError {
    pub(crate) status: LibimgStatus,
    pub(crate) message: String,
}

impl FfiError {
    pub(crate) fn new(status: LibimgStatus, message: impl Into<String>) -> Self {
        Self {
            status,
            message: message.into(),
        }
    }

    pub(crate) fn null_arg(name: &str) -> Self {
        Self::new(
            LibimgStatus::NullArg,
            format!("argument `{name}` must not be null"),
        )
    }

    pub(crate) fn invalid_arg(message: impl Into<String>) -> Self {
        Self::new(LibimgStatus::InvalidArg, message)
    }
}

impl From<ImgError> for FfiError {
    fn from(err: ImgError) -> Self {
        Self {
            status: LibimgStatus::from(&err),
            message: err.to_string(),
        }
    }
}

/// Status code returned by fallible `libimg_*` C-ABI functions.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LibimgStatus {
    /// Operation succeeded.
    Ok = 0,
    /// A required pointer argument was null.
    NullArg = 1,
    /// A C string argument was not valid UTF-8.
    InvalidUtf8 = 2,
    /// An argument failed validation (length, alignment, enum tag, empty path, or budget).
    InvalidArg = 3,
    /// A [`ResourceBudget`] limit was exceeded.
    BudgetExceeded = 4,
    /// Input container, buffer, or operator parameter failed structural validation.
    MalformedContainer = 5,
    /// Requested format, extension, or operation is unsupported.
    UnsupportedFeature = 6,
    /// Underlying filesystem or transport I/O error.
    IoError = 7,
    /// Container offset/IFD/box cycle detected.
    CycleDetected = 8,
    /// Operation was cancelled.
    Cancelled = 9,
    /// Checked integer arithmetic overflowed.
    IntegerOverflow = 10,
    /// An unexpected Rust panic was caught at the FFI boundary.
    InternalPanic = 11,
}

impl From<&ImgError> for LibimgStatus {
    fn from(err: &ImgError) -> Self {
        match err {
            ImgError::BudgetExceeded { .. } => Self::BudgetExceeded,
            ImgError::MalformedContainer { .. } => Self::MalformedContainer,
            ImgError::UnsupportedFeature { .. } => Self::UnsupportedFeature,
            ImgError::IoError { .. } => Self::IoError,
            ImgError::CycleDetected { .. } => Self::CycleDetected,
            ImgError::Cancelled { .. } => Self::Cancelled,
            ImgError::IntegerOverflow { .. } => Self::IntegerOverflow,
        }
    }
}

/// Per-channel scalar sample representation returned by [`crate::libimg_image_sample_type`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LibimgSampleType {
    /// Sentinel returned when the image pointer is null, misaligned, or on panic.
    Unknown = 0,
    /// Unsigned 8-bit integer.
    U8 = 1,
    /// Unsigned 16-bit integer (native endian).
    U16 = 2,
    /// IEEE 754 binary16 float (native endian).
    F16 = 3,
    /// IEEE 754 binary32 float (native endian).
    F32 = 4,
}

impl From<SampleType> for LibimgSampleType {
    fn from(sample: SampleType) -> Self {
        match sample {
            SampleType::U8 => Self::U8,
            SampleType::U16 => Self::U16,
            SampleType::F16 => Self::F16,
            SampleType::F32 => Self::F32,
        }
    }
}

/// Container family identified by zero-pixel [`crate::libimg_preflight`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LibimgContainerKind {
    /// Unrecognized container signature.
    Unknown = 0,
    /// PNG / APNG.
    Png = 1,
    /// JPEG (JFIF / Exif).
    Jpeg = 2,
    /// TIFF / BigTIFF / DNG.
    Tiff = 3,
    /// GIF.
    Gif = 4,
    /// WebP (RIFF).
    Webp = 5,
    /// ISOBMFF (e.g. AVIF / HEIF).
    Isobmff = 6,
    /// OpenEXR.
    OpenExr = 7,
    /// JPEG XL.
    Jxl = 8,
    /// PNM / PAM.
    Pnm = 9,
    /// QOI.
    Qoi = 10,
    /// BMP / DIB.
    Bmp = 11,
    /// TGA.
    Tga = 12,
    /// Radiance HDR / RGBE.
    Hdr = 13,
    /// ICO.
    Ico = 14,
    /// farbfeld.
    Farbfeld = 15,
    /// DirectDraw Surface (DDS).
    Dds = 16,
    /// Adobe Photoshop PSD / PSB.
    Psd = 17,
    /// Non-TIFF vendor camera RAW container (ORF / RW2 / RAF).
    Raw = 18,
}

impl From<ContainerKind> for LibimgContainerKind {
    fn from(kind: ContainerKind) -> Self {
        match kind {
            ContainerKind::Unknown => Self::Unknown,
            ContainerKind::Png => Self::Png,
            ContainerKind::Jpeg => Self::Jpeg,
            ContainerKind::Tiff => Self::Tiff,
            ContainerKind::Gif => Self::Gif,
            ContainerKind::Webp => Self::Webp,
            ContainerKind::Isobmff => Self::Isobmff,
            ContainerKind::OpenExr => Self::OpenExr,
            ContainerKind::Jxl => Self::Jxl,
            ContainerKind::Pnm => Self::Pnm,
            ContainerKind::Qoi => Self::Qoi,
            ContainerKind::Bmp => Self::Bmp,
            ContainerKind::Tga => Self::Tga,
            ContainerKind::Hdr => Self::Hdr,
            ContainerKind::Ico => Self::Ico,
            ContainerKind::Farbfeld => Self::Farbfeld,
            ContainerKind::Dds => Self::Dds,
            ContainerKind::Psd => Self::Psd,
            ContainerKind::Raw => Self::Raw,
        }
    }
}

/// Boundary sampling policy for border-aware spatial operators.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum LibimgBorderMode {
    /// Clamp out-of-bounds coordinates to `[0, len - 1]`.
    #[default]
    Clamp = 0,
    /// Return `[0.0; 4]` outside image bounds.
    Zero = 1,
    /// Mirror around border pixels (`reflect-101`).
    Reflect = 2,
}

impl TryFrom<u32> for LibimgBorderMode {
    type Error = u32;

    fn try_from(raw: u32) -> Result<Self, Self::Error> {
        match raw {
            0 => Ok(Self::Clamp),
            1 => Ok(Self::Zero),
            2 => Ok(Self::Reflect),
            other => Err(other),
        }
    }
}

impl From<LibimgBorderMode> for BorderMode {
    fn from(mode: LibimgBorderMode) -> Self {
        match mode {
            LibimgBorderMode::Clamp => Self::Clamp,
            LibimgBorderMode::Zero => Self::Zero,
            LibimgBorderMode::Reflect => Self::Reflect,
        }
    }
}

/// Pipeline operator tag stored in [`LibimgOp::kind`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LibimgOpKind {
    /// RGB exposure in stops (`params.ev`).
    Exposure = 0,
    /// Uniform RGB gamma (`params.gamma`).
    Gamma = 1,
    /// Invert RGB channels (no params).
    Invert = 2,
    /// RGB white-balance multipliers (`params.white_balance`).
    WhiteBalance = 3,
    /// RGB levels remap (`params.levels`).
    Levels = 4,
    /// Uniform binary RGB threshold (`params.threshold`).
    Threshold = 5,
    /// IEC 61966-2-1 sRGB to linear light (no params).
    SrgbToLinear = 6,
    /// Linear light to IEC 61966-2-1 sRGB (no params).
    LinearToSrgb = 7,
    /// Premultiply RGB by alpha (no params).
    Premul = 8,
    /// Unpremultiply RGB by alpha, zero-safe (no params).
    Unpremul = 9,
    /// Clamp all four RGBA channels (`params.clamp`).
    Clamp = 10,
    /// Row-major 3×3 RGB color matrix (`params.matrix3x3`).
    ColorMatrix3x3 = 11,
    /// Separable box blur (`params.radius`, `border`).
    BoxBlur = 12,
    /// Separable Gaussian blur (`params.sigma`, `border`).
    GaussianBlur = 13,
    /// Sobel edge-magnitude filter (`border`).
    Sobel = 14,
    /// Row-major 3×3 convolution (`params.kernel3x3`, `border`).
    Convolve3x3 = 15,
    /// Crop rectangle (`params.crop`).
    Crop = 16,
    /// Bilinear resize (`params.resize`, `border`).
    Resize = 17,
    /// Horizontal and/or vertical flip (`params.flip`).
    Flip = 18,
    /// Clockwise rotation by `quarter_turns * 90°` (`params.quarter_turns`).
    Rotate90 = 19,
}

impl TryFrom<u32> for LibimgOpKind {
    type Error = u32;

    fn try_from(raw: u32) -> Result<Self, Self::Error> {
        match raw {
            0 => Ok(Self::Exposure),
            1 => Ok(Self::Gamma),
            2 => Ok(Self::Invert),
            3 => Ok(Self::WhiteBalance),
            4 => Ok(Self::Levels),
            5 => Ok(Self::Threshold),
            6 => Ok(Self::SrgbToLinear),
            7 => Ok(Self::LinearToSrgb),
            8 => Ok(Self::Premul),
            9 => Ok(Self::Unpremul),
            10 => Ok(Self::Clamp),
            11 => Ok(Self::ColorMatrix3x3),
            12 => Ok(Self::BoxBlur),
            13 => Ok(Self::GaussianBlur),
            14 => Ok(Self::Sobel),
            15 => Ok(Self::Convolve3x3),
            16 => Ok(Self::Crop),
            17 => Ok(Self::Resize),
            18 => Ok(Self::Flip),
            19 => Ok(Self::Rotate90),
            other => Err(other),
        }
    }
}

/// Opaque execution context handle wrapping [`ImgContext`].
pub struct LibimgContext {
    pub(crate) inner: ImgContext,
}

/// Opaque decoded image handle wrapping [`DecodedImage`].
///
/// Marked `#[repr(transparent)]` so [`crate::libimg_sequence_frame`] can return
/// a borrowed `*const LibimgImage` directly into an owned [`ImageSequence`]
/// frame without cloning pixel buffers.
#[repr(transparent)]
pub struct LibimgImage {
    pub(crate) inner: DecodedImage,
}

/// Opaque multi-frame animation or multi-page image sequence handle wrapping
/// [`ImageSequence`].
pub struct LibimgSequence {
    pub(crate) inner: ImageSequence,
}

/// Context-scoped resource and adversarial-bomb limits mirroring [`ResourceBudget`].
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LibimgBudget {
    /// Maximum image width in pixels.
    pub max_width: u32,
    /// Maximum image height in pixels.
    pub max_height: u32,
    /// Maximum total `width * height` pixel count.
    pub max_pixels: u64,
    /// Maximum live memory allocation in bytes.
    pub max_live_bytes: u64,
    /// Maximum cumulative memory allocation in bytes (`>= max_live_bytes`).
    pub max_total_bytes: u64,
    /// Maximum wall-clock budget in milliseconds.
    pub max_wall_ms: u64,
    /// Maximum frame/page count.
    pub max_frames: u32,
    /// Maximum TIFF/EXIF IFD entry count.
    pub max_ifd_entries: u32,
    /// Maximum progressive JPEG scan count.
    pub max_scans: u32,
    /// Maximum allowed decompressed-to-compressed ratio.
    pub max_decompressed_ratio: u32,
    /// Maximum single chunk/box size in bytes.
    pub max_chunk_bytes: u64,
    /// Maximum container recursion/nesting depth.
    pub max_recursion_depth: u32,
    /// Maximum bytes read from an input source.
    pub max_bytes_read: u64,
    /// Maximum positional range requests issued to an input source.
    pub max_range_requests: u64,
    /// Maximum metadata payload size in bytes.
    pub max_metadata_bytes: u64,
    /// Maximum tile count.
    pub max_tile_count: u64,
}

impl From<ResourceBudget> for LibimgBudget {
    fn from(b: ResourceBudget) -> Self {
        Self {
            max_width: b.max_width,
            max_height: b.max_height,
            max_pixels: b.max_pixels,
            max_live_bytes: b.max_live_bytes,
            max_total_bytes: b.max_total_bytes,
            max_wall_ms: b.max_wall_ms,
            max_frames: b.max_frames,
            max_ifd_entries: b.max_ifd_entries,
            max_scans: b.max_scans,
            max_decompressed_ratio: b.max_decompressed_ratio,
            max_chunk_bytes: b.max_chunk_bytes,
            max_recursion_depth: b.max_recursion_depth,
            max_bytes_read: b.max_bytes_read,
            max_range_requests: b.max_range_requests,
            max_metadata_bytes: b.max_metadata_bytes,
            max_tile_count: b.max_tile_count,
        }
    }
}

impl From<LibimgBudget> for ResourceBudget {
    fn from(b: LibimgBudget) -> Self {
        Self {
            max_width: b.max_width,
            max_height: b.max_height,
            max_pixels: b.max_pixels,
            max_live_bytes: b.max_live_bytes,
            max_total_bytes: b.max_total_bytes,
            max_wall_ms: b.max_wall_ms,
            max_frames: b.max_frames,
            max_ifd_entries: b.max_ifd_entries,
            max_scans: b.max_scans,
            max_decompressed_ratio: b.max_decompressed_ratio,
            max_chunk_bytes: b.max_chunk_bytes,
            max_recursion_depth: b.max_recursion_depth,
            max_bytes_read: b.max_bytes_read,
            max_range_requests: b.max_range_requests,
            max_metadata_bytes: b.max_metadata_bytes,
            max_tile_count: b.max_tile_count,
        }
    }
}

/// Zero-pixel container preflight summary mirroring [`PreflightReport`].
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LibimgPreflight {
    /// [`LibimgContainerKind`] discriminant.
    pub container: u32,
    /// Reported width in pixels (`0` when `has_width == 0`).
    pub width: u32,
    /// Reported height in pixels (`0` when `has_height == 0`).
    pub height: u32,
    /// `1` if `width` was reported, else `0`.
    pub has_width: u8,
    /// `1` if `height` was reported, else `0`.
    pub has_height: u8,
    /// Reported frame/page count.
    pub frames: u32,
    /// Reported progressive scan count.
    pub progressive_scans: u32,
    /// Estimated live decode bytes.
    pub estimated_live_bytes: u64,
    /// Total inspected metadata bytes.
    pub metadata_bytes: u64,
    /// Number of container chunks or boxes inspected.
    pub chunks_or_boxes_inspected: u64,
}

impl From<PreflightReport> for LibimgPreflight {
    fn from(r: PreflightReport) -> Self {
        let (has_width, width) = match r.width {
            Some(w) => (1, w),
            None => (0, 0),
        };
        let (has_height, height) = match r.height {
            Some(h) => (1, h),
            None => (0, 0),
        };
        Self {
            container: LibimgContainerKind::from(r.container) as u32,
            width,
            height,
            has_width,
            has_height,
            frames: r.frames,
            progressive_scans: r.progressive_scans,
            estimated_live_bytes: r.estimated_live_bytes,
            metadata_bytes: r.metadata_bytes,
            chunks_or_boxes_inspected: r.chunks_or_boxes_inspected,
        }
    }
}

/// Color primaries discriminant stored in [`LibimgColorSpace::primaries`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LibimgPrimaries {
    /// Unspecified primaries.
    Unspecified = 0,
    /// sRGB / Rec. 709.
    Srgb = 1,
    /// Display P3 (D65).
    DisplayP3 = 2,
    /// ITU-R BT.2020 / Rec. 2020.
    Rec2020 = 3,
    /// Adobe RGB (1998).
    AdobeRgb = 4,
    /// ProPhoto RGB (ROMM RGB).
    ProPhotoRgb = 5,
    /// CIE XYZ.
    Xyz = 6,
    /// Custom/other CICP primaries code.
    Custom = 7,
}

impl From<Primaries> for LibimgPrimaries {
    fn from(p: Primaries) -> Self {
        match p {
            Primaries::Unspecified => Self::Unspecified,
            Primaries::Srgb => Self::Srgb,
            Primaries::DisplayP3 => Self::DisplayP3,
            Primaries::Rec2020 => Self::Rec2020,
            Primaries::AdobeRgb => Self::AdobeRgb,
            Primaries::ProPhotoRgb => Self::ProPhotoRgb,
            Primaries::Xyz => Self::Xyz,
            Primaries::Custom(_) => Self::Custom,
        }
    }
}

/// Electro-optical transfer function discriminant stored in [`LibimgColorSpace::transfer`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LibimgTransferFn {
    /// Unspecified transfer function.
    Unspecified = 0,
    /// IEC 61966-2-1 sRGB transfer curve.
    Srgb = 1,
    /// Linear light.
    Linear = 2,
    /// SMPTE ST 2084 PQ.
    Pq = 3,
    /// ARIB STD-B67 HLG.
    Hlg = 4,
    /// Pure gamma 2.2.
    Gamma22 = 5,
    /// Pure gamma 2.4.
    Gamma24 = 6,
    /// Custom/other CICP transfer code.
    Custom = 7,
}

impl From<TransferFn> for LibimgTransferFn {
    fn from(t: TransferFn) -> Self {
        match t {
            TransferFn::Unspecified => Self::Unspecified,
            TransferFn::Srgb => Self::Srgb,
            TransferFn::Linear => Self::Linear,
            TransferFn::Pq => Self::Pq,
            TransferFn::Hlg => Self::Hlg,
            TransferFn::Gamma22 => Self::Gamma22,
            TransferFn::Gamma24 => Self::Gamma24,
            TransferFn::Custom(_) => Self::Custom,
        }
    }
}

/// Alpha channel interpretation stored in [`LibimgColorSpace::alpha`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LibimgAlphaMode {
    /// Unassociated (straight) alpha.
    Straight = 0,
    /// Associated (premultiplied) alpha.
    Premultiplied = 1,
    /// Opaque (no transparency).
    Opaque = 2,
}

impl From<AlphaMode> for LibimgAlphaMode {
    fn from(a: AlphaMode) -> Self {
        match a {
            AlphaMode::Straight => Self::Straight,
            AlphaMode::Premultiplied => Self::Premultiplied,
            AlphaMode::Opaque => Self::Opaque,
        }
    }
}

/// Additive color-space descriptor mirroring [`ColorInfo`] (20 bytes, 4-byte aligned, no
/// implicit padding).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LibimgColorSpace {
    /// [`LibimgPrimaries`] discriminant.
    pub primaries: u32,
    /// [`LibimgTransferFn`] discriminant.
    pub transfer: u32,
    /// [`LibimgAlphaMode`] discriminant.
    pub alpha: u32,
    /// `1` if CICP signaling is present, else `0`.
    pub has_cicp: u8,
    /// ITU-T H.273 `color_primaries` (`0` when `has_cicp == 0`).
    pub cicp_primaries: u8,
    /// ITU-T H.273 `transfer_characteristics` (`0` when `has_cicp == 0`).
    pub cicp_transfer: u8,
    /// ITU-T H.273 `matrix_coefficients` (`0` when `has_cicp == 0`).
    pub cicp_matrix: u8,
    /// `1` if CICP full-range flag is set, else `0`.
    pub cicp_full_range: u8,
    /// `1` if a non-empty ICC profile is attached, else `0`.
    pub has_icc_profile: u8,
    /// Reserved padding bytes (always `0`).
    pub reserved: [u8; 2],
}

impl From<&ColorInfo> for LibimgColorSpace {
    fn from(color: &ColorInfo) -> Self {
        let (has_cicp, cicp_primaries, cicp_transfer, cicp_matrix, cicp_full_range) =
            match color.cicp {
                Some(c) => (
                    1,
                    c.color_primaries,
                    c.transfer_characteristics,
                    c.matrix_coefficients,
                    u8::from(c.full_range),
                ),
                None => (0, 0, 0, 0, 0),
            };
        Self {
            primaries: LibimgPrimaries::from(color.primaries) as u32,
            transfer: LibimgTransferFn::from(color.transfer) as u32,
            alpha: LibimgAlphaMode::from(color.alpha) as u32,
            has_cicp,
            cicp_primaries,
            cicp_transfer,
            cicp_matrix,
            cicp_full_range,
            has_icc_profile: u8::from(color.icc_profile.as_ref().is_some_and(|b| !b.is_empty())),
            reserved: [0; 2],
        }
    }
}

/// Frame disposal method discriminant stored in [`LibimgFrame::disposal`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum LibimgFrameDisposal {
    /// Leave the rendered frame contents on the canvas for the next frame.
    #[default]
    None = 0,
    /// Clear the frame rectangle to transparent black / background before the next frame.
    Background = 1,
    /// Restore the frame rectangle to the canvas contents prior to rendering this frame.
    Previous = 2,
}

impl From<FrameDisposal> for LibimgFrameDisposal {
    fn from(disposal: FrameDisposal) -> Self {
        match disposal {
            FrameDisposal::None => Self::None,
            FrameDisposal::Background => Self::Background,
            FrameDisposal::Previous => Self::Previous,
        }
    }
}

impl From<LibimgFrameDisposal> for FrameDisposal {
    fn from(disposal: LibimgFrameDisposal) -> Self {
        match disposal {
            LibimgFrameDisposal::None => Self::None,
            LibimgFrameDisposal::Background => Self::Background,
            LibimgFrameDisposal::Previous => Self::Previous,
        }
    }
}

impl TryFrom<u32> for LibimgFrameDisposal {
    type Error = u32;

    fn try_from(raw: u32) -> Result<Self, Self::Error> {
        match raw {
            0 => Ok(Self::None),
            1 => Ok(Self::Background),
            2 => Ok(Self::Previous),
            other => Err(other),
        }
    }
}

/// Frame blending mode discriminant stored in [`LibimgFrame::blend`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum LibimgFrameBlend {
    /// Overwrite the destination rectangle (including alpha).
    #[default]
    Source = 0,
    /// Alpha-composite the frame over the existing canvas contents (Porter-Duff `Over`).
    Over = 1,
}

impl From<FrameBlend> for LibimgFrameBlend {
    fn from(blend: FrameBlend) -> Self {
        match blend {
            FrameBlend::Source => Self::Source,
            FrameBlend::Over => Self::Over,
        }
    }
}

impl From<LibimgFrameBlend> for FrameBlend {
    fn from(blend: LibimgFrameBlend) -> Self {
        match blend {
            LibimgFrameBlend::Source => Self::Source,
            LibimgFrameBlend::Over => Self::Over,
        }
    }
}

impl TryFrom<u32> for LibimgFrameBlend {
    type Error = u32;

    fn try_from(raw: u32) -> Result<Self, Self::Error> {
        match raw {
            0 => Ok(Self::Source),
            1 => Ok(Self::Over),
            other => Err(other),
        }
    }
}

/// Additive canvas and loop-count descriptor passed to
/// [`crate::libimg_sequence_new`] (12 bytes, 4-byte aligned, no implicit padding).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LibimgSequenceInfo {
    /// Logical canvas width in pixels (must be `> 0`).
    pub width: u32,
    /// Logical canvas height in pixels (must be `> 0`).
    pub height: u32,
    /// Playback loop count (`0` / [`crate::LIBIMG_LOOP_INFINITE`] = infinite,
    /// `>= 1` = finite play count, `1` = play once).
    pub loop_count: u32,
}

/// Additive frame descriptor pairing a borrowed [`LibimgImage`] handle with
/// timing and compositing metadata (no implicit padding on 32-bit or 64-bit
/// targets; `reserved` must be `0`).
///
/// `disposal` and `blend` are fixed-width `u32` fields so out-of-range tags are
/// rejected cleanly with [`LibimgStatus::InvalidArg`] instead of causing UB.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LibimgFrame {
    /// Borrowed image handle (must be non-null and live for
    /// [`crate::libimg_sequence_new`]; when returned by
    /// [`crate::libimg_sequence_frame`], valid until
    /// [`crate::libimg_sequence_free`] — do **not** free it).
    pub image: *const LibimgImage,
    /// Display duration in milliseconds (`0` for static images and TIFF pages).
    pub delay_ms: u32,
    /// [`LibimgFrameDisposal`] discriminant.
    pub disposal: u32,
    /// [`LibimgFrameBlend`] discriminant.
    pub blend: u32,
    /// Horizontal offset of the frame rectangle within the canvas (pixels).
    pub x_offset: u32,
    /// Vertical offset of the frame rectangle within the canvas (pixels).
    pub y_offset: u32,
    /// Reserved padding field (must be `0` on input; always `0` on output).
    pub reserved: u32,
}

impl Default for LibimgFrame {
    fn default() -> Self {
        Self {
            image: ptr::null(),
            delay_ms: 0,
            disposal: 0,
            blend: 0,
            x_offset: 0,
            y_offset: 0,
            reserved: 0,
        }
    }
}

#[inline]
pub(crate) const fn loop_count_to_u32(loop_count: LoopCount) -> u32 {
    match loop_count {
        LoopCount::Infinite => crate::LIBIMG_LOOP_INFINITE,
        LoopCount::Finite(n) => n,
    }
}

#[inline]
pub(crate) const fn loop_count_from_u32(raw: u32) -> LoopCount {
    if raw == crate::LIBIMG_LOOP_INFINITE {
        LoopCount::Infinite
    } else {
        LoopCount::Finite(raw)
    }
}

/// Parameters for [`LibimgOpKind::Levels`].
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LibimgOpLevels {
    /// Input black point.
    pub in_min: f32,
    /// Input white point.
    pub in_max: f32,
    /// Midtone gamma exponent.
    pub gamma: f32,
    /// Output black point.
    pub out_min: f32,
    /// Output white point.
    pub out_max: f32,
}

/// Parameters for [`LibimgOpKind::Clamp`].
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LibimgOpClamp {
    /// Lower bound applied to all four RGBA channels.
    pub min: f32,
    /// Upper bound applied to all four RGBA channels.
    pub max: f32,
}

/// Parameters for [`LibimgOpKind::Crop`].
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LibimgOpCrop {
    /// Left origin in pixels.
    pub x: u32,
    /// Top origin in pixels.
    pub y: u32,
    /// Output width in pixels.
    pub width: u32,
    /// Output height in pixels.
    pub height: u32,
}

/// Parameters for [`LibimgOpKind::Resize`].
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LibimgOpResize {
    /// Destination width in pixels.
    pub width: u32,
    /// Destination height in pixels.
    pub height: u32,
}

/// Parameters for [`LibimgOpKind::Flip`] (`0` = false, non-zero = true).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LibimgOpFlip {
    /// Flip horizontally when non-zero.
    pub horizontal: u32,
    /// Flip vertically when non-zero.
    pub vertical: u32,
}

/// Parameter payload union selected by [`LibimgOp::kind`].
#[repr(C)]
#[derive(Clone, Copy)]
pub union LibimgOpParams {
    /// Exposure stops for [`LibimgOpKind::Exposure`].
    pub ev: f32,
    /// Uniform RGB gamma for [`LibimgOpKind::Gamma`].
    pub gamma: f32,
    /// Uniform RGB threshold for [`LibimgOpKind::Threshold`].
    pub threshold: f32,
    /// Gaussian standard deviation for [`LibimgOpKind::GaussianBlur`].
    pub sigma: f32,
    /// RGB gains for [`LibimgOpKind::WhiteBalance`].
    pub white_balance: [f32; 3],
    /// Levels parameters for [`LibimgOpKind::Levels`].
    pub levels: LibimgOpLevels,
    /// Clamp bounds for [`LibimgOpKind::Clamp`].
    pub clamp: LibimgOpClamp,
    /// Row-major 3×3 RGB matrix for [`LibimgOpKind::ColorMatrix3x3`].
    pub matrix3x3: [f32; 9],
    /// Row-major 3×3 kernel for [`LibimgOpKind::Convolve3x3`].
    pub kernel3x3: [f32; 9],
    /// Blur radius for [`LibimgOpKind::BoxBlur`].
    pub radius: u32,
    /// Clockwise quarter turns for [`LibimgOpKind::Rotate90`].
    pub quarter_turns: u32,
    /// Crop rectangle for [`LibimgOpKind::Crop`].
    pub crop: LibimgOpCrop,
    /// Destination size for [`LibimgOpKind::Resize`].
    pub resize: LibimgOpResize,
    /// Flip axes for [`LibimgOpKind::Flip`].
    pub flip: LibimgOpFlip,
}

impl Default for LibimgOpParams {
    fn default() -> Self {
        Self {
            matrix3x3: [0.0; 9],
        }
    }
}

/// Single pipeline operation descriptor passed to [`crate::libimg_apply_ops`].
///
/// `kind` and `border` are stored as raw `u32` values rather than Rust enums so
/// out-of-range discriminants supplied by C are rejected with
/// [`LibimgStatus::InvalidArg`] instead of triggering undefined behavior.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct LibimgOp {
    /// Raw [`LibimgOpKind`] discriminant.
    pub kind: u32,
    /// Raw [`LibimgBorderMode`] discriminant (validated for border-aware spatial ops).
    pub border: u32,
    /// Operator-specific parameter payload.
    pub params: LibimgOpParams,
}

impl Default for LibimgOp {
    fn default() -> Self {
        Self {
            kind: LibimgOpKind::Exposure as u32,
            border: LibimgBorderMode::Clamp as u32,
            params: LibimgOpParams::default(),
        }
    }
}

impl fmt::Debug for LibimgOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LibimgOp")
            .field("kind", &self.kind)
            .field("border", &self.border)
            .finish_non_exhaustive()
    }
}

fn parse_border(raw: u32, index: usize) -> Result<BorderMode, FfiError> {
    LibimgBorderMode::try_from(raw)
        .map(BorderMode::from)
        .map_err(|bad| FfiError::invalid_arg(format!("ops[{index}]: invalid border mode {bad}")))
}

const fn row_major_3x3(m: [f32; 9]) -> [[f32; 3]; 3] {
    [[m[0], m[1], m[2]], [m[3], m[4], m[5]], [m[6], m[7], m[8]]]
}

/// Append a validated [`LibimgOp`] onto `pipeline`.
///
/// # Safety
/// The [`LibimgOpParams`] member corresponding to `op.kind` (when `op.kind` is a
/// valid [`LibimgOpKind`] carrying parameters) must be initialized; all members
/// are plain `f32`/`u32` POD types with no invalid initialized bit patterns.
pub(crate) unsafe fn append_op<'a>(
    pipeline: Pipeline<'a>,
    op: &LibimgOp,
    index: usize,
) -> Result<Pipeline<'a>, FfiError> {
    let kind = LibimgOpKind::try_from(op.kind)
        .map_err(|bad| FfiError::invalid_arg(format!("ops[{index}]: invalid op kind {bad}")))?;

    let next = match kind {
        LibimgOpKind::Exposure => {
            // SAFETY: Caller guarantees `params.ev` is initialized for `Exposure` (`f32` POD).
            let ev = unsafe { op.params.ev };
            pipeline.exposure(ev)
        }
        LibimgOpKind::Gamma => {
            // SAFETY: Caller guarantees `params.gamma` is initialized for `Gamma` (`f32` POD).
            let gamma = unsafe { op.params.gamma };
            pipeline.gamma(gamma)
        }
        LibimgOpKind::Invert => pipeline.invert(),
        LibimgOpKind::WhiteBalance => {
            // SAFETY: Caller guarantees `params.white_balance` is initialized (`[f32; 3]` POD).
            let scales = unsafe { op.params.white_balance };
            pipeline.white_balance(scales)
        }
        LibimgOpKind::Levels => {
            // SAFETY: Caller guarantees `params.levels` is initialized (all-`f32` POD).
            let lv = unsafe { op.params.levels };
            pipeline.levels(lv.in_min, lv.in_max, lv.gamma, lv.out_min, lv.out_max)
        }
        LibimgOpKind::Threshold => {
            // SAFETY: Caller guarantees `params.threshold` is initialized (`f32` POD).
            let threshold = unsafe { op.params.threshold };
            pipeline.threshold(threshold)
        }
        LibimgOpKind::SrgbToLinear => pipeline.srgb_to_linear(),
        LibimgOpKind::LinearToSrgb => pipeline.linear_to_srgb(),
        LibimgOpKind::Premul => pipeline.premul(),
        LibimgOpKind::Unpremul => pipeline.unpremul(),
        LibimgOpKind::Clamp => {
            // SAFETY: Caller guarantees `params.clamp` is initialized (all-`f32` POD).
            let c = unsafe { op.params.clamp };
            pipeline.clamp(c.min, c.max)
        }
        LibimgOpKind::ColorMatrix3x3 => {
            // SAFETY: Caller guarantees `params.matrix3x3` is initialized (`[f32; 9]` POD).
            let m = unsafe { op.params.matrix3x3 };
            pipeline.color_matrix(row_major_3x3(m))
        }
        LibimgOpKind::BoxBlur => {
            let border = parse_border(op.border, index)?;
            // SAFETY: Caller guarantees `params.radius` is initialized (`u32` POD).
            let radius = unsafe { op.params.radius };
            pipeline.spatial(SpatialOp::BoxBlur { radius, border })
        }
        LibimgOpKind::GaussianBlur => {
            let border = parse_border(op.border, index)?;
            // SAFETY: Caller guarantees `params.sigma` is initialized (`f32` POD).
            let sigma = unsafe { op.params.sigma };
            pipeline.spatial(SpatialOp::SeparableGaussian { sigma, border })
        }
        LibimgOpKind::Sobel => {
            let border = parse_border(op.border, index)?;
            pipeline.spatial(SpatialOp::Sobel { border })
        }
        LibimgOpKind::Convolve3x3 => {
            let border = parse_border(op.border, index)?;
            // SAFETY: Caller guarantees `params.kernel3x3` is initialized (`[f32; 9]` POD).
            let k = unsafe { op.params.kernel3x3 };
            pipeline.spatial(SpatialOp::Convolve3x3 {
                kernel: row_major_3x3(k),
                border,
            })
        }
        LibimgOpKind::Crop => {
            // SAFETY: Caller guarantees `params.crop` is initialized (all-`u32` POD).
            let c = unsafe { op.params.crop };
            pipeline.crop(c.x, c.y, c.width, c.height)
        }
        LibimgOpKind::Resize => {
            let border = parse_border(op.border, index)?;
            // SAFETY: Caller guarantees `params.resize` is initialized (all-`u32` POD).
            let r = unsafe { op.params.resize };
            pipeline.spatial(SpatialOp::BilinearResize {
                dst_width: r.width,
                dst_height: r.height,
                border,
            })
        }
        LibimgOpKind::Flip => {
            // SAFETY: Caller guarantees `params.flip` is initialized (all-`u32` POD).
            let fl = unsafe { op.params.flip };
            pipeline.flip(fl.horizontal != 0, fl.vertical != 0)
        }
        LibimgOpKind::Rotate90 => {
            // SAFETY: Caller guarantees `params.quarter_turns` is initialized (`u32` POD).
            let quarter_turns = unsafe { op.params.quarter_turns };
            pipeline.rotate90(quarter_turns)
        }
    };
    Ok(next)
}
