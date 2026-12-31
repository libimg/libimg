#![deny(unsafe_op_in_unsafe_fn)]
#![forbid(clippy::undocumented_unsafe_blocks)]
#![deny(missing_docs)]

//! Python bindings (`libimg` extension module) over the Layer-1 [`::libimg`] API.
//!
//! Exposes budget-enforced probing, decoding, encoding, file I/O, an immutable
//! fluent [`PyPipeline`] builder, and a read-only, zero-copy PEP 3118 buffer
//! protocol on [`PyImage`] (`memoryview` / NumPy-compatible `(H, W, C)` views).
//!
//! All `unsafe` code is restricted to the PyO3 / PEP 3118 `Py_buffer` boundary;
//! the underlying `libimg` core, codec, I/O, IR, ops, and facade crates retain
//! `#![forbid(unsafe_code)]`.

use std::ffi::c_int;
use std::path::PathBuf;
use std::sync::Arc;

use ::libimg::{
    BudgetKind, CodecFormat, CodecRegistry, DecodedImage, FrameBlend, FrameDisposal, GainMap,
    ImageFrame, ImageSequence, ImgContext, ImgError, LoopCount, PreflightReport, ResourceBudget,
    register_builtin_codecs,
};
use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyIterator, PyList};

mod buffer;
mod convert;
mod pipeline;
#[cfg(test)]
mod tests;

pub use pipeline::PyPipeline;

use crate::buffer::{fill_image_buffer, release_image_buffer};
use crate::convert::{
    apply_budget_kwargs, channel_layout_str, container_kind_str, extract_input_bytes,
    frame_blend_str, frame_disposal_str, gain_map_image_format_str, gain_map_kind_str,
    img_err_to_py, loop_count_to_py, parse_format, parse_frame_blend, parse_frame_disposal,
    parse_loop_count, primaries_str, sample_type_str, transfer_fn_str, validate_non_empty_path,
};

fn resolve_budget(budget: Option<&PyResourceBudget>) -> ResourceBudget {
    budget.map_or_else(ResourceBudget::default, |b| b.inner.clone())
}

fn encode_image<'py>(
    py: Python<'py>,
    image: &Arc<DecodedImage>,
    format: &str,
) -> PyResult<Bound<'py, PyBytes>> {
    let fmt = parse_format(format)?;
    let inner = Arc::clone(image);
    let encoded = py
        .detach(move || ::libimg::encode_bytes(&inner, fmt))
        .map_err(img_err_to_py)?;
    Ok(PyBytes::new(py, &encoded))
}

fn save_image(py: Python<'_>, image: &Arc<DecodedImage>, path: PathBuf) -> PyResult<()> {
    validate_non_empty_path(&path)?;
    #[cfg(not(target_arch = "wasm32"))]
    {
        let inner = Arc::clone(image);
        py.detach(move || ::libimg::save(&inner, &path))
            .map_err(img_err_to_py)
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (py, image);
        Err(img_err_to_py(::libimg::ImgError::unsupported(
            "save is not supported on wasm32",
            None,
        )))
    }
}

fn save_image_as(
    py: Python<'_>,
    image: &Arc<DecodedImage>,
    path: PathBuf,
    format: &str,
) -> PyResult<()> {
    validate_non_empty_path(&path)?;
    let fmt = parse_format(format)?;
    #[cfg(not(target_arch = "wasm32"))]
    {
        let inner = Arc::clone(image);
        py.detach(move || ::libimg::save_as(&inner, &path, fmt))
            .map_err(img_err_to_py)
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (py, image, fmt);
        Err(img_err_to_py(::libimg::ImgError::unsupported(
            "save_as is not supported on wasm32",
            None,
        )))
    }
}

/// Immutable resource and adversarial-bomb limits enforced before and during
/// probing, decoding, and pipeline execution.
///
/// Construct with `ResourceBudget.default()`, `ResourceBudget.strict()`, or
/// `ResourceBudget(**limits)` to override any subset of the 16 positive integer
/// limits starting from `default()`.
#[pyclass(name = "ResourceBudget", module = "libimg", frozen, eq)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PyResourceBudget {
    pub(crate) inner: ResourceBudget,
}

#[pymethods]
impl PyResourceBudget {
    /// Create a validated `ResourceBudget` starting from `default()` with
    /// optional keyword overrides for any of the 16 limit fields.
    #[new]
    #[pyo3(
        signature = (**kwargs),
        text_signature = "(*, max_width=None, max_height=None, max_pixels=None, max_live_bytes=None, max_total_bytes=None, max_wall_ms=None, max_frames=None, max_ifd_entries=None, max_scans=None, max_decompressed_ratio=None, max_chunk_bytes=None, max_recursion_depth=None, max_bytes_read=None, max_range_requests=None, max_metadata_bytes=None, max_tile_count=None)"
    )]
    fn new(kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let mut inner = ResourceBudget::default();
        apply_budget_kwargs(&mut inner, kwargs)?;
        Ok(Self { inner })
    }

    /// Return the default `ResourceBudget`.
    #[staticmethod]
    fn default() -> Self {
        Self {
            inner: ResourceBudget::default(),
        }
    }

    /// Return the strict adversarial-hardened `ResourceBudget` for untrusted inputs.
    #[staticmethod]
    fn strict() -> Self {
        Self {
            inner: ResourceBudget::strict(),
        }
    }

    /// Return a validated copy of this budget with the specified keyword fields replaced.
    #[pyo3(
        signature = (**kwargs),
        text_signature = "($self, *, max_width=None, max_height=None, max_pixels=None, max_live_bytes=None, max_total_bytes=None, max_wall_ms=None, max_frames=None, max_ifd_entries=None, max_scans=None, max_decompressed_ratio=None, max_chunk_bytes=None, max_recursion_depth=None, max_bytes_read=None, max_range_requests=None, max_metadata_bytes=None, max_tile_count=None)"
    )]
    fn replace(&self, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let mut inner = self.inner.clone();
        apply_budget_kwargs(&mut inner, kwargs)?;
        Ok(Self { inner })
    }

    /// Maximum image width in pixels.
    #[getter]
    fn max_width(&self) -> u32 {
        self.inner.max_width
    }

    /// Maximum image height in pixels.
    #[getter]
    fn max_height(&self) -> u32 {
        self.inner.max_height
    }

    /// Maximum total pixel count (`width * height`).
    #[getter]
    fn max_pixels(&self) -> u64 {
        self.inner.max_pixels
    }

    /// Maximum concurrent live pixel/working bytes.
    #[getter]
    fn max_live_bytes(&self) -> u64 {
        self.inner.max_live_bytes
    }

    /// Maximum cumulative allocated bytes (`>= max_live_bytes`).
    #[getter]
    fn max_total_bytes(&self) -> u64 {
        self.inner.max_total_bytes
    }

    /// Maximum wall-clock budget in milliseconds.
    #[getter]
    fn max_wall_ms(&self) -> u64 {
        self.inner.max_wall_ms
    }

    /// Maximum frame/page count.
    #[getter]
    fn max_frames(&self) -> u32 {
        self.inner.max_frames
    }

    /// Maximum TIFF/EXIF IFD entry count.
    #[getter]
    fn max_ifd_entries(&self) -> u32 {
        self.inner.max_ifd_entries
    }

    /// Maximum progressive JPEG scan count.
    #[getter]
    fn max_scans(&self) -> u32 {
        self.inner.max_scans
    }

    /// Maximum allowed decompressed-to-compressed expansion ratio.
    #[getter]
    fn max_decompressed_ratio(&self) -> u32 {
        self.inner.max_decompressed_ratio
    }

    /// Maximum single container chunk/box size in bytes.
    #[getter]
    fn max_chunk_bytes(&self) -> u64 {
        self.inner.max_chunk_bytes
    }

    /// Maximum container nesting/recursion depth.
    #[getter]
    fn max_recursion_depth(&self) -> u32 {
        self.inner.max_recursion_depth
    }

    /// Maximum input bytes read from a source or buffer.
    #[getter]
    fn max_bytes_read(&self) -> u64 {
        self.inner.max_bytes_read
    }

    /// Maximum positional range requests issued to a source.
    #[getter]
    fn max_range_requests(&self) -> u64 {
        self.inner.max_range_requests
    }

    /// Maximum metadata bytes inspected/retained.
    #[getter]
    fn max_metadata_bytes(&self) -> u64 {
        self.inner.max_metadata_bytes
    }

    /// Maximum tile/chunk count.
    #[getter]
    fn max_tile_count(&self) -> u64 {
        self.inner.max_tile_count
    }

    fn __repr__(&self) -> String {
        let b = &self.inner;
        format!(
            "ResourceBudget(max_width={}, max_height={}, max_pixels={}, max_live_bytes={}, \
             max_total_bytes={}, max_wall_ms={}, max_frames={}, max_ifd_entries={}, \
             max_scans={}, max_decompressed_ratio={}, max_chunk_bytes={}, \
             max_recursion_depth={}, max_bytes_read={}, max_range_requests={}, \
             max_metadata_bytes={}, max_tile_count={})",
            b.max_width,
            b.max_height,
            b.max_pixels,
            b.max_live_bytes,
            b.max_total_bytes,
            b.max_wall_ms,
            b.max_frames,
            b.max_ifd_entries,
            b.max_scans,
            b.max_decompressed_ratio,
            b.max_chunk_bytes,
            b.max_recursion_depth,
            b.max_bytes_read,
            b.max_range_requests,
            b.max_metadata_bytes,
            b.max_tile_count,
        )
    }
}

/// Zero-pixel container inspection summary returned by `probe()`.
#[pyclass(name = "PreflightReport", module = "libimg", frozen, eq)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PyPreflightReport {
    inner: PreflightReport,
}

#[pymethods]
impl PyPreflightReport {
    /// Detected container family identifier (e.g. `'png'`, `'isobmff'`, `'exr'`, `'unknown'`).
    #[getter]
    fn container(&self) -> &'static str {
        container_kind_str(self.inner.container)
    }

    /// Reported image width in pixels, or `None` if unavailable.
    #[getter]
    fn width(&self) -> Option<u32> {
        self.inner.width
    }

    /// Reported image height in pixels, or `None` if unavailable.
    #[getter]
    fn height(&self) -> Option<u32> {
        self.inner.height
    }

    /// Estimated decoded live pixel bytes.
    #[getter]
    fn estimated_live_bytes(&self) -> u64 {
        self.inner.estimated_live_bytes
    }

    /// Number of frames/pages discovered during preflight.
    #[getter]
    fn frames(&self) -> u32 {
        self.inner.frames
    }

    /// Number of progressive scans discovered during preflight.
    #[getter]
    fn progressive_scans(&self) -> u32 {
        self.inner.progressive_scans
    }

    /// Total metadata bytes inspected during preflight.
    #[getter]
    fn metadata_bytes(&self) -> u64 {
        self.inner.metadata_bytes
    }

    /// Number of container chunks or boxes inspected during preflight.
    #[getter]
    fn chunks_or_boxes_inspected(&self) -> u64 {
        self.inner.chunks_or_boxes_inspected
    }

    /// Optional EXIF/TIFF IFD0 display orientation (`1..=8`), or `None` if absent.
    #[getter]
    fn orientation(&self) -> Option<u16> {
        self.inner.orientation.map(::libimg::Orientation::to_exif)
    }

    /// `True` when the container signals an ISO/TS 21496-1 or UltraHDR gain map.
    #[getter]
    fn has_gain_map(&self) -> bool {
        self.inner.has_gain_map
    }

    fn __repr__(&self) -> String {
        let w = self
            .inner
            .width
            .map_or_else(|| "None".to_owned(), |v| v.to_string());
        let h = self
            .inner
            .height
            .map_or_else(|| "None".to_owned(), |v| v.to_string());
        let orientation = self
            .orientation()
            .map_or_else(|| "None".to_owned(), |v| v.to_string());
        let has_gain_map = if self.inner.has_gain_map {
            "True"
        } else {
            "False"
        };
        format!(
            "PreflightReport(container='{}', width={w}, height={h}, estimated_live_bytes={}, \
             frames={}, progressive_scans={}, metadata_bytes={}, chunks_or_boxes_inspected={}, \
             orientation={orientation}, has_gain_map={has_gain_map})",
            container_kind_str(self.inner.container),
            self.inner.estimated_live_bytes,
            self.inner.frames,
            self.inner.progressive_scans,
            self.inner.metadata_bytes,
            self.inner.chunks_or_boxes_inspected,
        )
    }
}

/// Preserved HDR gain-map payload extracted from a JPEG (MPF + ISO/TS 21496-1 / XMP `hdrgm`)
/// or AVIF (`tmap` / `urn:com:photo:aux:hdrgainmap`) container.
#[pyclass(name = "GainMap", module = "libimg", frozen, eq)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PyGainMap {
    inner: GainMap,
}

#[pymethods]
impl PyGainMap {
    /// Gain-map signaling kind (`'iso_21496'`, `'ultra_hdr_xmp'`, or `'auxiliary'`).
    #[getter]
    fn kind(&self) -> &'static str {
        gain_map_kind_str(self.inner.kind)
    }

    /// Encoded bitstream format of `image_data` (`'jpeg'` or `'av1'`).
    #[getter]
    fn image_format(&self) -> &'static str {
        gain_map_image_format_str(self.inner.image_format)
    }

    /// Raw encoded secondary gain-map image bytes.
    #[getter]
    fn image_data<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.image_data)
    }

    /// Gain-map width in pixels, or `None` if unknown.
    #[getter]
    fn width(&self) -> Option<u32> {
        self.inner.width
    }

    /// Gain-map height in pixels, or `None` if unknown.
    #[getter]
    fn height(&self) -> Option<u32> {
        self.inner.height
    }

    /// Raw ISO/TS 21496-1 `GainMapMetadata` bytes, or `None`.
    #[getter]
    fn iso_21496<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyBytes>> {
        self.inner.iso_21496.as_deref().map(|b| PyBytes::new(py, b))
    }

    /// Raw gain-map XMP packet bytes, or `None`.
    #[getter]
    fn xmp<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyBytes>> {
        self.inner.xmp.as_deref().map(|b| PyBytes::new(py, b))
    }

    /// Optional primary-image XMP packet bytes, or `None`.
    #[getter]
    fn primary_xmp<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyBytes>> {
        self.inner
            .primary_xmp
            .as_deref()
            .map(|b| PyBytes::new(py, b))
    }

    /// Optional raw AVIF `av1C` codec configuration property bytes, or `None`.
    #[getter]
    fn av1c<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyBytes>> {
        self.inner.av1c.as_deref().map(|b| PyBytes::new(py, b))
    }

    /// Total size of attached gain-map metadata blobs in bytes.
    #[getter]
    fn metadata_bytes(&self) -> u64 {
        self.inner.metadata_bytes()
    }

    /// Total size of `image_data` plus attached gain-map metadata blobs in bytes.
    #[getter]
    fn total_bytes(&self) -> u64 {
        self.inner.total_bytes()
    }

    fn __repr__(&self) -> String {
        let w = self
            .inner
            .width
            .map_or_else(|| "None".to_owned(), |v| v.to_string());
        let h = self
            .inner
            .height
            .map_or_else(|| "None".to_owned(), |v| v.to_string());
        format!(
            "GainMap(kind='{}', image_format='{}', width={w}, height={h}, total_bytes={})",
            self.kind(),
            self.image_format(),
            self.total_bytes(),
        )
    }
}

/// Immutable decoded pixel raster backed by `Arc<DecodedImage>`.
///
/// Implements the PEP 3118 read-only, zero-copy buffer protocol for non-empty,
/// single-frame (`frame_count == 1`), interleaved (`is_planar == False`) images,
/// exporting C-contiguous `(H, W, C)` views with native-endian format codes
/// `'B'` (`u8`), `'H'` (`u16`), `'e'` (`f16`), and `'f'` (`f32`). Note that the
/// underlying `DecodedImage` stores bytes in a `Vec<u8>`, so Rust only
/// guarantees 1-byte pointer alignment (CPython `memoryview` and NumPy handle
/// unaligned buffers safely; direct C consumers should check alignment or use
/// `memcpy`).
#[pyclass(name = "Image", module = "libimg", frozen, weakref)]
#[derive(Debug, Clone)]
pub struct PyImage {
    pub(crate) inner: Arc<DecodedImage>,
}

impl PyImage {
    #[inline]
    pub(crate) fn from_decoded(image: DecodedImage) -> Self {
        Self {
            inner: Arc::new(image),
        }
    }
}

#[pymethods]
impl PyImage {
    /// Image width in pixels.
    #[getter]
    fn width(&self) -> u32 {
        self.inner.width()
    }

    /// Image height in pixels.
    #[getter]
    fn height(&self) -> u32 {
        self.inner.height()
    }

    /// Image dimensions as `(width, height)`.
    #[getter]
    fn dimensions(&self) -> (u32, u32) {
        self.inner.dimensions()
    }

    /// Number of channels per pixel.
    #[getter]
    fn channels(&self) -> u16 {
        self.inner.pixel_format().channel_count()
    }

    /// Scalar sample type (`'u8'`, `'u16'`, `'f16'`, or `'f32'`).
    #[getter]
    fn sample_type(&self) -> &'static str {
        sample_type_str(self.inner.sample_type())
    }

    /// Validated sample bit depth (`1..=32`).
    #[getter]
    fn bit_depth(&self) -> u8 {
        self.inner.bit_depth().bits()
    }

    /// Semantic channel layout (e.g. `'gray'`, `'rgb'`, `'rgba'`, `'cfa'`).
    #[getter]
    fn channel_layout(&self) -> &'static str {
        channel_layout_str(self.inner.channel_layout())
    }

    /// Whether channels are stored in planar (non-interleaved) order.
    #[getter]
    fn is_planar(&self) -> bool {
        self.inner.is_planar()
    }

    /// Number of frames/pages recorded in the image specification.
    #[getter]
    fn frame_count(&self) -> u32 {
        self.inner.frame_count()
    }

    /// Embedded ICC profile bytes, or `None` if absent or empty.
    #[getter]
    fn icc_profile<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyBytes>> {
        self.inner
            .spec()
            .color
            .icc_profile
            .as_deref()
            .filter(|b| !b.is_empty())
            .map(|b| PyBytes::new(py, b))
    }

    /// Raw TIFF-headered EXIF metadata bytes, or `None` if absent or empty.
    #[getter]
    fn exif<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyBytes>> {
        self.inner
            .exif()
            .filter(|b| !b.is_empty())
            .map(|b| PyBytes::new(py, b))
    }

    /// Parsed EXIF display orientation (`1..=8`), or `None` if absent.
    #[getter]
    fn orientation(&self) -> Option<u16> {
        self.inner.orientation().map(::libimg::Orientation::to_exif)
    }

    /// `True` when this image signals or carries an ISO/TS 21496-1 or UltraHDR gain map.
    #[getter]
    fn has_gain_map(&self) -> bool {
        self.inner.spec().has_gain_map || self.inner.gain_map().is_some()
    }

    /// Preserved ISO/TS 21496-1 or UltraHDR [`GainMap`](PyGainMap) payload, or `None`.
    #[getter]
    fn gain_map(&self) -> Option<PyGainMap> {
        self.inner
            .gain_map()
            .cloned()
            .map(|inner| PyGainMap { inner })
    }

    /// Color primaries label (`'srgb'`, `'display_p3'`, `'rec2020'`, `'adobe_rgb'`,
    /// `'pro_photo_rgb'`, `'xyz'`, `'unspecified'`, or `'custom'`).
    #[getter]
    fn color_primaries(&self) -> &'static str {
        primaries_str(self.inner.spec().color.primaries)
    }

    /// Transfer function label (`'srgb'`, `'linear'`, `'pq'`, `'hlg'`, `'gamma22'`,
    /// `'gamma24'`, `'unspecified'`, or `'custom'`).
    #[getter]
    fn transfer_function(&self) -> &'static str {
        transfer_fn_str(self.inner.spec().color.transfer)
    }

    /// Return a copy of the raw native-endian pixel buffer as Python `bytes`.
    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, self.inner.as_bytes())
    }

    /// Encode this image into `format` (e.g. `'png'`, `'qoi'`, `'avif'`),
    /// releasing the GIL during encoding.
    fn encode<'py>(&self, py: Python<'py>, format: &str) -> PyResult<Bound<'py, PyBytes>> {
        encode_image(py, &self.inner, format)
    }

    /// Encode and write this image to `path`, inferring the format from its
    /// extension. Encoding finishes before opening `path`; releases the GIL.
    fn save(&self, py: Python<'_>, path: PathBuf) -> PyResult<()> {
        save_image(py, &self.inner, path)
    }

    /// Encode and write this image to `path` using the explicit `format`.
    /// Encoding finishes before opening `path`; releases the GIL.
    fn save_as(&self, py: Python<'_>, path: PathBuf, format: &str) -> PyResult<()> {
        save_image_as(py, &self.inner, path, format)
    }

    /// Start an immutable fluent `Pipeline` over this image.
    #[pyo3(signature = (budget=None))]
    fn pipeline(&self, budget: Option<&PyResourceBudget>) -> PyPipeline {
        PyPipeline::from_parts(Arc::clone(&self.inner), resolve_budget(budget))
    }

    fn __repr__(&self) -> String {
        format!(
            "Image(width={}, height={}, channels={}, sample_type='{}', bit_depth={}, \
             channel_layout='{}', is_planar={}, frame_count={})",
            self.width(),
            self.height(),
            self.channels(),
            self.sample_type(),
            self.bit_depth(),
            self.channel_layout(),
            if self.is_planar() { "True" } else { "False" },
            self.frame_count(),
        )
    }

    /// Export a read-only, zero-copy PEP 3118 buffer view.
    ///
    /// # Safety
    /// Invoked by CPython's `bf_getbuffer` slot; when non-null and aligned,
    /// `view` must point to writable storage for a single [`ffi::Py_buffer`].
    unsafe fn __getbuffer__(
        slf: Bound<'_, Self>,
        view: *mut ffi::Py_buffer,
        flags: c_int,
    ) -> PyResult<()> {
        let image = Arc::clone(&slf.get().inner);
        // SAFETY: CPython passes a writable `Py_buffer` slot (or null, handled
        // inside `fill_image_buffer`), and `slf` is the `Image` whose
        // `__releasebuffer__` pairs with `fill_image_buffer`.
        unsafe { fill_image_buffer(view, flags, image, slf.into_any()) }
    }

    /// Release metadata and the pinned `Arc<DecodedImage>` for a PEP 3118 view.
    ///
    /// # Safety
    /// Invoked by CPython's `bf_releasebuffer` slot with a `Py_buffer`
    /// previously initialized by [`Self::__getbuffer__`].
    unsafe fn __releasebuffer__(&self, view: *mut ffi::Py_buffer) {
        // SAFETY: CPython calls `bf_releasebuffer` with the `Py_buffer`
        // populated by `Self::__getbuffer__` once the buffer is released.
        unsafe { release_image_buffer(view) }
    }
}

fn encode_sequence<'py>(
    py: Python<'py>,
    sequence: &PyImageSequence,
    format: &str,
    budget: Option<&PyResourceBudget>,
) -> PyResult<Bound<'py, PyBytes>> {
    let fmt = parse_format(format)?;
    let budget = resolve_budget(budget);
    let width = sequence.width;
    let height = sequence.height;
    let loop_count = sequence.loop_count;
    let frames = Arc::clone(&sequence.frames);
    let encoded = py
        .detach(move || {
            let ctx = ImgContext::new(budget)?;
            let b = ctx.budget();
            b.check_dimensions(width, height)?;
            let count = u32::try_from(frames.len()).map_err(|_| {
                ImgError::budget_exceeded(
                    BudgetKind::Frames,
                    u64::from(b.max_frames),
                    frames.len() as u64,
                )
            })?;
            b.check_frames(count)?;

            // Validate every frame and cumulative pixel bytes before cloning any raster.
            let mut cumulative = 0u64;
            for f in frames.iter() {
                b.check_spec(&f.image.spec)?;
                let expected = f.image.spec.buffer_bytes()?;
                if f.image.data.len() != expected {
                    return Err(ImgError::malformed_bounds(
                        "sequence frame pixel buffer byte length mismatch",
                        None,
                        expected as u64,
                        f.image.data.len() as u64,
                    ));
                }
                cumulative = cumulative.checked_add(expected as u64).ok_or_else(|| {
                    ImgError::overflow(
                        "encode_frames_cumulative_bytes",
                        Some(cumulative),
                        Some(expected as u64),
                    )
                })?;
                b.check_alloc_bytes(cumulative)?;
            }

            let mut owned = Vec::with_capacity(frames.len());
            for f in frames.iter() {
                owned.push(
                    ImageFrame::new((*f.image).clone())
                        .with_delay_ms(f.delay_ms)
                        .with_disposal(f.disposal)
                        .with_blend(f.blend)
                        .with_offset(f.x_offset, f.y_offset),
                );
            }
            let seq = ImageSequence::new(width, height, owned)?.with_loop_count(loop_count);
            ctx.encode_frames(&seq, fmt)
        })
        .map_err(img_err_to_py)?;
    Ok(PyBytes::new(py, &encoded))
}

/// Immutable single frame or page pairing a shared `Image` with timing and
/// compositing metadata.
#[pyclass(name = "ImageFrame", module = "libimg", frozen)]
#[derive(Debug, Clone)]
pub struct PyImageFrame {
    image: Arc<DecodedImage>,
    delay_ms: u32,
    disposal: FrameDisposal,
    blend: FrameBlend,
    x_offset: u32,
    y_offset: u32,
}

impl PyImageFrame {
    fn from_frame(mut frame: ImageFrame) -> Self {
        // Each `ImageFrame` owns a single `(H, W, C)` raster (`len(seq)` holds
        // the sequence length); normalize `frame_count` to 1 so PEP 3118
        // `memoryview` / NumPy export works directly on decoded frames.
        frame.image.spec.frame_count = 1;
        Self {
            image: Arc::new(frame.image),
            delay_ms: frame.delay_ms,
            disposal: frame.disposal,
            blend: frame.blend,
            x_offset: frame.x_offset,
            y_offset: frame.y_offset,
        }
    }
}

#[pymethods]
impl PyImageFrame {
    /// Construct an immutable `ImageFrame` sharing `image`'s pixel buffer.
    #[new]
    #[pyo3(signature = (image, delay_ms=0, disposal="none", blend="source", x_offset=0, y_offset=0))]
    fn new(
        image: &PyImage,
        delay_ms: u32,
        disposal: &str,
        blend: &str,
        x_offset: u32,
        y_offset: u32,
    ) -> PyResult<Self> {
        Ok(Self {
            image: Arc::clone(&image.inner),
            delay_ms,
            disposal: parse_frame_disposal(disposal)?,
            blend: parse_frame_blend(blend)?,
            x_offset,
            y_offset,
        })
    }

    /// Decoded frame or page raster (shares the underlying `Arc<DecodedImage>`).
    #[getter]
    fn image(&self) -> PyImage {
        PyImage {
            inner: Arc::clone(&self.image),
        }
    }

    /// Display duration in milliseconds (`0` for static images and TIFF pages).
    #[getter]
    fn delay_ms(&self) -> u32 {
        self.delay_ms
    }

    /// Disposal method (`'none'`, `'background'`, or `'previous'`).
    #[getter]
    fn disposal(&self) -> &'static str {
        frame_disposal_str(self.disposal)
    }

    /// Blending mode (`'source'` or `'over'`).
    #[getter]
    fn blend(&self) -> &'static str {
        frame_blend_str(self.blend)
    }

    /// Horizontal offset of the frame rectangle within the canvas in pixels.
    #[getter]
    fn x_offset(&self) -> u32 {
        self.x_offset
    }

    /// Vertical offset of the frame rectangle within the canvas in pixels.
    #[getter]
    fn y_offset(&self) -> u32 {
        self.y_offset
    }

    fn __repr__(&self) -> String {
        format!(
            "ImageFrame(width={}, height={}, delay_ms={}, disposal='{}', blend='{}', \
             x_offset={}, y_offset={})",
            self.image.width(),
            self.image.height(),
            self.delay_ms,
            self.disposal(),
            self.blend(),
            self.x_offset,
            self.y_offset,
        )
    }
}

/// Immutable multi-frame animation or multi-page image sequence.
// Intentionally omit PyO3's `sequence` option: PyO3 still populates `Py_sq_item` (via
// `get_sequence_item_from_mapping`, so `PySequence_Check` and iteration work), while keeping
// `Py_mp_length` instead of `Py_sq_length` so CPython's `PySequence_GetItem` does not add `len`
// to negative indices a first time before `__getitem__` normalizes them. `__reversed__` below
// preserves `reversed(seq)` without requiring `Py_sq_length`.
#[pyclass(name = "ImageSequence", module = "libimg", frozen)]
#[derive(Debug, Clone)]
pub struct PyImageSequence {
    width: u32,
    height: u32,
    loop_count: LoopCount,
    frames: Arc<[PyImageFrame]>,
}

impl PyImageSequence {
    fn from_sequence(seq: ImageSequence) -> Self {
        let frames: Vec<PyImageFrame> = seq
            .frames
            .into_iter()
            .map(PyImageFrame::from_frame)
            .collect();
        Self {
            width: seq.width,
            height: seq.height,
            loop_count: seq.loop_count,
            frames: Arc::from(frames),
        }
    }
}

#[pymethods]
impl PyImageSequence {
    /// Construct an immutable `ImageSequence` from a non-empty sequence of
    /// `ImageFrame` objects.
    ///
    /// When `width` or `height` is `None`, it defaults to the bounding extent
    /// (`max(x_offset + frame.width)` / `max(y_offset + frame.height)`).
    /// `loop_count=None` means infinite looping; an integer `>= 1` sets a
    /// finite play count (`0` raises `ValueError`).
    #[new]
    #[pyo3(signature = (frames, width=None, height=None, loop_count=None))]
    fn new(
        frames: Vec<PyRef<'_, PyImageFrame>>,
        width: Option<u32>,
        height: Option<u32>,
        loop_count: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        if frames.is_empty() {
            return Err(PyValueError::new_err(
                "ImageSequence must contain at least one frame",
            ));
        }
        let loop_count = parse_loop_count(loop_count)?;
        let mut max_w = 0u32;
        let mut max_h = 0u32;
        if width.is_none() || height.is_none() {
            for f in &frames {
                if width.is_none() {
                    let right = f.x_offset.checked_add(f.image.width()).ok_or_else(|| {
                        img_err_to_py(ImgError::overflow(
                            "sequence_canvas_width",
                            Some(u64::from(f.x_offset)),
                            Some(u64::from(f.image.width())),
                        ))
                    })?;
                    max_w = max_w.max(right);
                }
                if height.is_none() {
                    let bottom = f.y_offset.checked_add(f.image.height()).ok_or_else(|| {
                        img_err_to_py(ImgError::overflow(
                            "sequence_canvas_height",
                            Some(u64::from(f.y_offset)),
                            Some(u64::from(f.image.height())),
                        ))
                    })?;
                    max_h = max_h.max(bottom);
                }
            }
        }
        let width = width.unwrap_or(max_w);
        let height = height.unwrap_or(max_h);
        if width == 0 || height == 0 {
            return Err(PyValueError::new_err(
                "ImageSequence canvas width and height must be greater than 0",
            ));
        }
        let owned: Vec<PyImageFrame> = frames.into_iter().map(|f| (*f).clone()).collect();
        Ok(Self {
            width,
            height,
            loop_count,
            frames: Arc::from(owned),
        })
    }

    /// Logical canvas width in pixels.
    #[getter]
    fn width(&self) -> u32 {
        self.width
    }

    /// Logical canvas height in pixels.
    #[getter]
    fn height(&self) -> u32 {
        self.height
    }

    /// Logical canvas dimensions as `(width, height)`.
    #[getter]
    fn dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Playback loop count (`None` for infinite, `>= 1` for finite play count).
    #[getter]
    fn loop_count(&self) -> Option<u32> {
        loop_count_to_py(self.loop_count)
    }

    /// Return a list of `ImageFrame` items sharing the underlying pixel buffers.
    #[getter]
    fn frames(&self) -> Vec<PyImageFrame> {
        self.frames.to_vec()
    }

    /// Encode this sequence into `format` (`'gif'`, `'png'`/`'apng'`, `'webp'`,
    /// `'avif'`, or `'tiff'`/`'tif'`) under `budget` and return encoded `bytes`.
    #[pyo3(signature = (format, budget=None))]
    fn encode<'py>(
        &self,
        py: Python<'py>,
        format: &str,
        budget: Option<&PyResourceBudget>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        encode_sequence(py, self, format, budget)
    }

    fn __len__(&self) -> usize {
        self.frames.len()
    }

    fn __getitem__(&self, index: isize) -> PyResult<PyImageFrame> {
        let len = self.frames.len();
        let resolved = if index < 0 {
            let len_i = isize::try_from(len).unwrap_or(isize::MAX);
            len_i
                .checked_add(index)
                .and_then(|i| usize::try_from(i).ok())
        } else {
            usize::try_from(index).ok()
        };
        resolved
            .and_then(|i| self.frames.get(i))
            .cloned()
            .ok_or_else(|| PyIndexError::new_err("ImageSequence index out of range"))
    }

    fn __reversed__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyIterator>> {
        PyList::new(py, self.frames.iter().rev().cloned())?.try_iter()
    }

    fn __repr__(&self) -> String {
        let lc = self
            .loop_count()
            .map_or_else(|| "None".to_owned(), |n| n.to_string());
        format!(
            "ImageSequence(width={}, height={}, frames={}, loop_count={lc})",
            self.width,
            self.height,
            self.frames.len(),
        )
    }
}

/// Return a sorted list of built-in codec IDs usable with `decode_as()`.
///
/// Note that `'psd'` is decode-only (`'jpeg'` encodes baseline 8-bit JPEG,
/// dropping alpha on `rgba8`). `'raw'` is excluded because
/// headerless Bayer buffers require explicit unpack parameters; vendor camera
/// RAW containers (`CR2`/`CR3`/`NEF`/`ARW`/`ORF`/`RW2`/`RAF`) decode via `decode()`
/// or `decode_as(..., "raw")` (or their extension alias).
#[pyfunction]
fn supported_formats() -> PyResult<Vec<String>> {
    let mut registry = CodecRegistry::new();
    register_builtin_codecs(&mut registry).map_err(img_err_to_py)?;
    let mut ids: Vec<String> = registry
        .list()
        .into_iter()
        .filter(|info| {
            info.can_decode
                && CodecFormat::from_id(&info.id).is_some_and(|fmt| fmt != CodecFormat::Raw)
        })
        .map(|info| info.id.clone())
        .collect();
    ids.sort_unstable();
    Ok(ids)
}

/// Run zero-pixel `B1–B10` container preflight on bytes-like `data`.
#[pyfunction]
#[pyo3(signature = (data, budget=None))]
fn probe(
    py: Python<'_>,
    data: &Bound<'_, PyAny>,
    budget: Option<&PyResourceBudget>,
) -> PyResult<PyPreflightReport> {
    let budget = resolve_budget(budget);
    let input = extract_input_bytes(data, &budget)?;
    let slice = input.as_slice();
    let report = py
        .detach(|| ::libimg::check_container_preflight(slice, &budget))
        .map_err(img_err_to_py)?;
    Ok(PyPreflightReport { inner: report })
}

/// Open and decode an image file at `path` (`str` or `os.PathLike[str]`),
/// streaming via `FileSource` and enforcing `budget` before buffering.
#[pyfunction]
#[pyo3(signature = (path, budget=None))]
fn open(py: Python<'_>, path: PathBuf, budget: Option<&PyResourceBudget>) -> PyResult<PyImage> {
    validate_non_empty_path(&path)?;
    let budget = resolve_budget(budget);
    #[cfg(not(target_arch = "wasm32"))]
    {
        let decoded = py
            .detach(move || ::libimg::open_with(&path, budget))
            .map_err(img_err_to_py)?;
        Ok(PyImage::from_decoded(decoded))
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (py, budget);
        Err(img_err_to_py(::libimg::ImgError::unsupported(
            "open is not supported on wasm32",
            None,
        )))
    }
}

/// Auto-detect format, run `B1–B10` preflight, and decode bytes-like `data`.
#[pyfunction]
#[pyo3(signature = (data, budget=None))]
fn decode(
    py: Python<'_>,
    data: &Bound<'_, PyAny>,
    budget: Option<&PyResourceBudget>,
) -> PyResult<PyImage> {
    let budget = resolve_budget(budget);
    let input = extract_input_bytes(data, &budget)?;
    let slice = input.as_slice();
    let decoded = py
        .detach(|| ImgContext::new(budget)?.decode_bytes(slice))
        .map_err(img_err_to_py)?;
    Ok(PyImage::from_decoded(decoded))
}

/// Decode bytes-like `data` explicitly using `format` under `budget`.
#[pyfunction]
#[pyo3(signature = (data, format, budget=None))]
fn decode_as(
    py: Python<'_>,
    data: &Bound<'_, PyAny>,
    format: &str,
    budget: Option<&PyResourceBudget>,
) -> PyResult<PyImage> {
    let fmt = parse_format(format)?;
    let budget = resolve_budget(budget);
    let input = extract_input_bytes(data, &budget)?;
    let slice = input.as_slice();
    let decoded = py
        .detach(|| ImgContext::new(budget)?.decode_bytes_as(slice, fmt))
        .map_err(img_err_to_py)?;
    Ok(PyImage::from_decoded(decoded))
}

/// Encode `image` into `format` and return the encoded `bytes`.
#[pyfunction]
fn encode<'py>(py: Python<'py>, image: &PyImage, format: &str) -> PyResult<Bound<'py, PyBytes>> {
    encode_image(py, &image.inner, format)
}

/// Decode all frames or pages (`GIF`, `PNG`/`APNG`, `WebP`, `AVIF`/`avis`, or
/// multi-page `TIFF`) from bytes-like `data` under `budget`.
///
/// Each returned `ImageFrame.image` has `frame_count` normalized to `1` so
/// interleaved frames can be exported directly via `memoryview` / NumPy.
#[pyfunction]
#[pyo3(signature = (data, budget=None))]
fn decode_frames(
    py: Python<'_>,
    data: &Bound<'_, PyAny>,
    budget: Option<&PyResourceBudget>,
) -> PyResult<PyImageSequence> {
    let budget = resolve_budget(budget);
    let input = extract_input_bytes(data, &budget)?;
    let slice = input.as_slice();
    let seq = py
        .detach(|| ImgContext::new(budget)?.decode_frames(slice))
        .map_err(img_err_to_py)?;
    Ok(PyImageSequence::from_sequence(seq))
}

/// Encode an `ImageSequence` into `format` (`'gif'`, `'png'`/`'apng'`, `'webp'`,
/// `'avif'`, or `'tiff'`/`'tif'`) under `budget` and return the encoded `bytes`.
#[pyfunction]
#[pyo3(signature = (sequence, format, budget=None))]
fn encode_frames<'py>(
    py: Python<'py>,
    sequence: &PyImageSequence,
    format: &str,
    budget: Option<&PyResourceBudget>,
) -> PyResult<Bound<'py, PyBytes>> {
    encode_sequence(py, sequence, format, budget)
}

/// Encode and write `image` to `path`, inferring the format from its extension.
#[pyfunction]
fn save(py: Python<'_>, image: &PyImage, path: PathBuf) -> PyResult<()> {
    save_image(py, &image.inner, path)
}

/// Python extension module `libimg` (exports `PyInit_libimg`).
#[pymodule]
pub fn libimg(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_class::<PyResourceBudget>()?;
    m.add_class::<PyPreflightReport>()?;
    m.add_class::<PyGainMap>()?;
    m.add_class::<PyImage>()?;
    m.add_class::<PyImageFrame>()?;
    m.add_class::<PyImageSequence>()?;
    m.add_class::<PyPipeline>()?;
    m.add_function(wrap_pyfunction!(supported_formats, m)?)?;
    m.add_function(wrap_pyfunction!(probe, m)?)?;
    m.add_function(wrap_pyfunction!(open, m)?)?;
    m.add_function(wrap_pyfunction!(decode, m)?)?;
    m.add_function(wrap_pyfunction!(decode_as, m)?)?;
    m.add_function(wrap_pyfunction!(decode_frames, m)?)?;
    m.add_function(wrap_pyfunction!(encode, m)?)?;
    m.add_function(wrap_pyfunction!(encode_frames, m)?)?;
    m.add_function(wrap_pyfunction!(save, m)?)?;
    Ok(())
}
