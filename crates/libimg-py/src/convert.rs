//! Boundary conversions between Python values/exceptions and `libimg` types.

use std::path::Path;
use std::sync::Arc;

use ::libimg::core::IoErrorKind;
use ::libimg::{
    BorderMode, ChannelLayout, CodecFormat, ContainerKind, FrameBlend, FrameDisposal,
    GainMapImageFormat, GainMapKind, ImgError, LoopCount, Primaries, ResourceBudget, SampleType,
    TransferFn,
};
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{
    PyFileNotFoundError, PyInterruptedError, PyMemoryError, PyNotImplementedError, PyOSError,
    PyOverflowError, PyPermissionError, PyRuntimeError, PyTimeoutError, PyTypeError, PyValueError,
};
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedBytes;
use pyo3::types::{PyBool, PyByteArray, PyBytes, PyDict, PyString};

/// Map a [`libimg::ImgError`] to the corresponding built-in Python exception.
///
/// - `BudgetExceeded` -> `MemoryError`
/// - `MalformedContainer` | `CycleDetected` -> `ValueError`
/// - `UnsupportedFeature` -> `NotImplementedError`
/// - `IoError` -> `OSError` (specific subclass for `NotFound`,
///   `PermissionDenied`, `TimedOut`, and `Interrupted`)
/// - `IntegerOverflow` -> `OverflowError`
/// - `Cancelled` -> `RuntimeError`
pub(crate) fn img_err_to_py(err: ImgError) -> PyErr {
    let msg = err.to_string();
    match err {
        ImgError::BudgetExceeded { .. } => PyMemoryError::new_err(msg),
        ImgError::MalformedContainer { .. } | ImgError::CycleDetected { .. } => {
            PyValueError::new_err(msg)
        }
        ImgError::UnsupportedFeature { .. } => PyNotImplementedError::new_err(msg),
        ImgError::IoError { io_kind, .. } => match io_kind {
            IoErrorKind::NotFound => PyFileNotFoundError::new_err(msg),
            IoErrorKind::PermissionDenied => PyPermissionError::new_err(msg),
            IoErrorKind::TimedOut => PyTimeoutError::new_err(msg),
            IoErrorKind::Interrupted => PyInterruptedError::new_err(msg),
            IoErrorKind::UnexpectedEof
            | IoErrorKind::InvalidData
            | IoErrorKind::OutOfMemory
            | IoErrorKind::NonSeekable
            | IoErrorKind::Other => PyOSError::new_err(msg),
        },
        ImgError::IntegerOverflow { .. } => PyOverflowError::new_err(msg),
        ImgError::Cancelled { .. } => PyRuntimeError::new_err(msg),
    }
}

/// Parse a codec ID or extension (without leading `.`) via [`CodecFormat::from_id`].
pub(crate) fn parse_format(format: &str) -> PyResult<CodecFormat> {
    CodecFormat::from_id(format).ok_or_else(|| {
        img_err_to_py(ImgError::unsupported(
            format!("unsupported image format `{format}`"),
            None,
        ))
    })
}

/// Parse a spatial [`BorderMode`] string (`"clamp"`, `"zero"`, or `"reflect"`),
/// case-insensitively in ASCII.
pub(crate) fn parse_border_mode(mode: &str) -> PyResult<BorderMode> {
    if mode.eq_ignore_ascii_case("clamp") {
        Ok(BorderMode::Clamp)
    } else if mode.eq_ignore_ascii_case("zero") {
        Ok(BorderMode::Zero)
    } else if mode.eq_ignore_ascii_case("reflect") {
        Ok(BorderMode::Reflect)
    } else {
        Err(PyValueError::new_err(format!(
            "invalid border mode `{mode}`; expected 'clamp', 'zero', or 'reflect'"
        )))
    }
}

/// Canonical lowercase label for a [`BorderMode`].
#[inline]
pub(crate) const fn border_mode_str(mode: BorderMode) -> &'static str {
    match mode {
        BorderMode::Clamp => "clamp",
        BorderMode::Zero => "zero",
        BorderMode::Reflect => "reflect",
    }
}

/// Canonical lowercase label for a [`SampleType`].
#[inline]
pub(crate) const fn sample_type_str(sample_type: SampleType) -> &'static str {
    match sample_type {
        SampleType::U8 => "u8",
        SampleType::U16 => "u16",
        SampleType::F16 => "f16",
        SampleType::F32 => "f32",
    }
}

/// Canonical lowercase label for a [`ChannelLayout`].
#[inline]
pub(crate) const fn channel_layout_str(layout: ChannelLayout) -> &'static str {
    match layout {
        ChannelLayout::Gray => "gray",
        ChannelLayout::GrayAlpha => "gray_alpha",
        ChannelLayout::Rgb => "rgb",
        ChannelLayout::Rgba => "rgba",
        ChannelLayout::Bgr => "bgr",
        ChannelLayout::Bgra => "bgra",
        ChannelLayout::Cmyk => "cmyk",
        ChannelLayout::YCbCr => "ycbcr",
        ChannelLayout::Cfa { .. } => "cfa",
        ChannelLayout::Custom { .. } => "custom",
    }
}

/// Canonical lowercase label for a [`ContainerKind`] (matching `libimg-wasm`
/// and [`CodecFormat::id`]).
#[inline]
pub(crate) const fn container_kind_str(kind: ContainerKind) -> &'static str {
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

/// Canonical lowercase label for [`Primaries`] (matching `libimg-wasm`).
#[inline]
pub(crate) const fn primaries_str(primaries: Primaries) -> &'static str {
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

/// Canonical lowercase label for [`TransferFn`] (matching `libimg-wasm`).
#[inline]
pub(crate) const fn transfer_fn_str(transfer: TransferFn) -> &'static str {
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

/// Canonical lowercase label for [`GainMapKind`].
#[inline]
pub(crate) const fn gain_map_kind_str(kind: GainMapKind) -> &'static str {
    match kind {
        GainMapKind::Iso21496 => "iso_21496",
        GainMapKind::UltraHdrXmp => "ultra_hdr_xmp",
        GainMapKind::Auxiliary => "auxiliary",
    }
}

/// Canonical lowercase label for [`GainMapImageFormat`].
#[inline]
pub(crate) const fn gain_map_image_format_str(format: GainMapImageFormat) -> &'static str {
    match format {
        GainMapImageFormat::Jpeg => "jpeg",
        GainMapImageFormat::Av1 => "av1",
        GainMapImageFormat::Jxl => "jxl",
    }
}

/// Parse a [`FrameDisposal`] string (`"none"`, `"background"`, or `"previous"`),
/// case-insensitively in ASCII.
pub(crate) fn parse_frame_disposal(disposal: &str) -> PyResult<FrameDisposal> {
    if disposal.eq_ignore_ascii_case("none") {
        Ok(FrameDisposal::None)
    } else if disposal.eq_ignore_ascii_case("background") {
        Ok(FrameDisposal::Background)
    } else if disposal.eq_ignore_ascii_case("previous") {
        Ok(FrameDisposal::Previous)
    } else {
        Err(PyValueError::new_err(format!(
            "invalid frame disposal `{disposal}`; expected 'none', 'background', or 'previous'"
        )))
    }
}

/// Canonical lowercase label for a [`FrameDisposal`].
#[inline]
pub(crate) const fn frame_disposal_str(disposal: FrameDisposal) -> &'static str {
    match disposal {
        FrameDisposal::None => "none",
        FrameDisposal::Background => "background",
        FrameDisposal::Previous => "previous",
    }
}

/// Parse a [`FrameBlend`] string (`"source"` or `"over"`), case-insensitively
/// in ASCII.
pub(crate) fn parse_frame_blend(blend: &str) -> PyResult<FrameBlend> {
    if blend.eq_ignore_ascii_case("source") {
        Ok(FrameBlend::Source)
    } else if blend.eq_ignore_ascii_case("over") {
        Ok(FrameBlend::Over)
    } else {
        Err(PyValueError::new_err(format!(
            "invalid frame blend `{blend}`; expected 'source' or 'over'"
        )))
    }
}

/// Canonical lowercase label for a [`FrameBlend`].
#[inline]
pub(crate) const fn frame_blend_str(blend: FrameBlend) -> &'static str {
    match blend {
        FrameBlend::Source => "source",
        FrameBlend::Over => "over",
    }
}

/// Parse an optional Python `loop_count` (`None` = infinite, integer `>= 1` =
/// finite play count; `0` raises `ValueError`, `bool` raises `TypeError`).
pub(crate) fn parse_loop_count(value: Option<&Bound<'_, PyAny>>) -> PyResult<LoopCount> {
    let Some(obj) = value else {
        return Ok(LoopCount::Infinite);
    };
    if obj.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(
            "loop_count must be a positive int or None, not bool",
        ));
    }
    let count: u32 = obj.extract()?;
    if count == 0 {
        return Err(PyValueError::new_err(
            "loop_count must be >= 1 (use None for infinite looping)",
        ));
    }
    Ok(LoopCount::Finite(count))
}

/// Convert a [`LoopCount`] to Python (`None` for infinite, `Some(n)` for finite).
#[inline]
pub(crate) const fn loop_count_to_py(loop_count: LoopCount) -> Option<u32> {
    match loop_count {
        LoopCount::Infinite => None,
        LoopCount::Finite(n) => Some(n),
    }
}

/// Reject empty filesystem paths with `ValueError` before performing I/O.
pub(crate) fn validate_non_empty_path(path: &Path) -> PyResult<()> {
    if path.as_os_str().is_empty() {
        return Err(PyValueError::new_err("path must not be empty"));
    }
    Ok(())
}

/// Immutable, `Send + Sync` input byte buffer safe to read while the GIL is
/// released via [`Python::detach`].
///
/// Python `bytes` objects are borrowed zero-copy through [`PyBackedBytes`];
/// mutable `bytearray` and generic unsigned-byte buffers (`memoryview`, etc.)
/// are copied into owned Rust storage while the GIL is held, after checking
/// `budget.max_bytes_read`.
#[derive(Debug)]
pub(crate) enum InputBytes {
    Backed(PyBackedBytes),
    Owned(Vec<u8>),
}

impl InputBytes {
    #[inline]
    pub(crate) fn as_slice(&self) -> &[u8] {
        match self {
            Self::Backed(bytes) => bytes.as_ref(),
            Self::Owned(bytes) => bytes.as_slice(),
        }
    }
}

/// Extract a bytes-like Python object (`bytes`, `bytearray`, or `u8` buffer
/// such as `memoryview`), enforcing `budget.max_bytes_read` (and
/// `budget.check_alloc_bytes` before copying any mutable/generic buffer into
/// owned Rust storage).
pub(crate) fn extract_input_bytes(
    data: &Bound<'_, PyAny>,
    budget: &ResourceBudget,
) -> PyResult<InputBytes> {
    if let Ok(bytes) = data.cast::<PyBytes>() {
        budget
            .check_bytes_read(bytes.len()? as u64)
            .map_err(img_err_to_py)?;
        return Ok(InputBytes::Backed(PyBackedBytes::from(bytes.clone())));
    }
    if let Ok(bytearray) = data.cast::<PyByteArray>() {
        let len = bytearray.len() as u64;
        budget.check_bytes_read(len).map_err(img_err_to_py)?;
        budget.check_alloc_bytes(len).map_err(img_err_to_py)?;
        return Ok(InputBytes::Backed(PyBackedBytes::from(bytearray.clone())));
    }
    let buf = PyBuffer::<u8>::get(data)?;
    let len = buf.len_bytes() as u64;
    budget.check_bytes_read(len).map_err(img_err_to_py)?;
    budget.check_alloc_bytes(len).map_err(img_err_to_py)?;
    Ok(InputBytes::Owned(buf.to_vec(data.py())?))
}

/// Extract a non-empty bytes-like metadata payload (such as an ICC profile) into
/// `Arc<[u8]>`, enforcing `budget.max_metadata_bytes`, `budget.check_alloc_bytes`,
/// and `budget.max_bytes_read` before copying into owned Rust storage.
pub(crate) fn extract_metadata_bytes(
    data: &Bound<'_, PyAny>,
    budget: &ResourceBudget,
) -> PyResult<Arc<[u8]>> {
    let check_len = |len: u64| -> PyResult<()> {
        if len == 0 {
            return Err(PyValueError::new_err("ICC profile must not be empty"));
        }
        budget.check_metadata_bytes(len).map_err(img_err_to_py)?;
        budget.check_alloc_bytes(len).map_err(img_err_to_py)?;
        budget.check_bytes_read(len).map_err(img_err_to_py)?;
        Ok(())
    };
    if let Ok(bytes) = data.cast::<PyBytes>() {
        let slice = bytes.as_bytes();
        check_len(slice.len() as u64)?;
        return Ok(Arc::from(slice));
    }
    if let Ok(bytearray) = data.cast::<PyByteArray>() {
        check_len(bytearray.len() as u64)?;
        return Ok(Arc::from(bytearray.to_vec()));
    }
    let buf = PyBuffer::<u8>::get(data)?;
    check_len(buf.len_bytes() as u64)?;
    Ok(Arc::from(buf.to_vec(data.py())?))
}

fn assign_budget_u32(slot: &mut u32, name: &str, value: &Bound<'_, PyAny>) -> PyResult<()> {
    if value.is_none() {
        return Ok(());
    }
    if value.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(format!(
            "ResourceBudget `{name}` must be an int, not bool"
        )));
    }
    *slot = value.extract::<u32>()?;
    Ok(())
}

fn assign_budget_u64(slot: &mut u64, name: &str, value: &Bound<'_, PyAny>) -> PyResult<()> {
    if value.is_none() {
        return Ok(());
    }
    if value.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(format!(
            "ResourceBudget `{name}` must be an int, not bool"
        )));
    }
    *slot = value.extract::<u64>()?;
    Ok(())
}

/// Apply keyword-argument overrides to `budget` and validate the result.
///
/// Unknown keyword names raise `TypeError` (even when their value is `None`),
/// `None` preserves the existing field value, `bool` values raise `TypeError`,
/// and invalid limits (zero or `max_live_bytes > max_total_bytes`) raise
/// `ValueError`.
pub(crate) fn apply_budget_kwargs(
    budget: &mut ResourceBudget,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<()> {
    if let Some(kwargs) = kwargs {
        for (key, value) in kwargs.iter() {
            let name = key.cast::<PyString>()?.to_str()?;
            match name {
                "max_width" => assign_budget_u32(&mut budget.max_width, name, &value)?,
                "max_height" => assign_budget_u32(&mut budget.max_height, name, &value)?,
                "max_pixels" => assign_budget_u64(&mut budget.max_pixels, name, &value)?,
                "max_live_bytes" => assign_budget_u64(&mut budget.max_live_bytes, name, &value)?,
                "max_total_bytes" => assign_budget_u64(&mut budget.max_total_bytes, name, &value)?,
                "max_wall_ms" => assign_budget_u64(&mut budget.max_wall_ms, name, &value)?,
                "max_frames" => assign_budget_u32(&mut budget.max_frames, name, &value)?,
                "max_ifd_entries" => assign_budget_u32(&mut budget.max_ifd_entries, name, &value)?,
                "max_scans" => assign_budget_u32(&mut budget.max_scans, name, &value)?,
                "max_decompressed_ratio" => {
                    assign_budget_u32(&mut budget.max_decompressed_ratio, name, &value)?
                }
                "max_chunk_bytes" => assign_budget_u64(&mut budget.max_chunk_bytes, name, &value)?,
                "max_recursion_depth" => {
                    assign_budget_u32(&mut budget.max_recursion_depth, name, &value)?
                }
                "max_bytes_read" => assign_budget_u64(&mut budget.max_bytes_read, name, &value)?,
                "max_range_requests" => {
                    assign_budget_u64(&mut budget.max_range_requests, name, &value)?
                }
                "max_metadata_bytes" => {
                    assign_budget_u64(&mut budget.max_metadata_bytes, name, &value)?
                }
                "max_tile_count" => assign_budget_u64(&mut budget.max_tile_count, name, &value)?,
                _ => {
                    return Err(PyTypeError::new_err(format!(
                        "ResourceBudget got an unexpected keyword argument `{name}`"
                    )));
                }
            }
        }
    }
    budget.validate().map_err(img_err_to_py)
}
