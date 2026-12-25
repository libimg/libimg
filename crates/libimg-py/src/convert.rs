//! Boundary conversions between Python values/exceptions and `libimg` types.

use std::path::Path;

use ::libimg::core::IoErrorKind;
use ::libimg::{
    BorderMode, ChannelLayout, CodecFormat, ContainerKind, ImgError, ResourceBudget, SampleType,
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
