//! PEP 3118 read-only, zero-copy buffer protocol support for [`crate::PyImage`].
//!
//! Layout validation and checked stride arithmetic live in safe, pure helpers;
//! raw `Py_buffer` manipulation is confined to [`fill_image_buffer`] and
//! [`release_image_buffer`].

use std::ffi::{c_char, c_int, c_void};
use std::ptr;
use std::sync::Arc;

use ::libimg::{ChannelLayout, DecodedImage, SampleType};
use pyo3::exceptions::PyBufferError;
use pyo3::ffi;
use pyo3::prelude::*;

/// Validated C-contiguous `(H, W, C)` buffer descriptor for a single-frame,
/// interleaved [`DecodedImage`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BufferLayout {
    pub(crate) shape: [ffi::Py_ssize_t; 3],
    pub(crate) strides: [ffi::Py_ssize_t; 3],
    pub(crate) itemsize: ffi::Py_ssize_t,
    pub(crate) len: ffi::Py_ssize_t,
    pub(crate) format: [c_char; 2],
}

impl BufferLayout {
    /// Returns `true` when this C-contiguous `(H, W, C)` layout is also
    /// Fortran-contiguous (at most one axis has extent greater than 1).
    #[inline]
    pub(crate) fn is_f_contiguous(&self) -> bool {
        self.shape.iter().filter(|&&dim| dim > 1).count() <= 1
    }
}

/// Heap-pinned metadata stored in `Py_buffer.internal` for the lifetime of an
/// exported buffer view and freed in [`release_image_buffer`].
struct BufferExport {
    /// Keeps the immutable pixel allocation alive alongside `Py_buffer.obj`.
    _image: Arc<DecodedImage>,
    shape: [ffi::Py_ssize_t; 3],
    strides: [ffi::Py_ssize_t; 3],
    format: [c_char; 2],
}

/// Map a [`SampleType`] to its PEP 3118 / `struct` native-endian format code.
#[inline]
pub(crate) const fn sample_type_format(sample_type: SampleType) -> [c_char; 2] {
    let code = match sample_type {
        SampleType::U8 => b'B',
        SampleType::U16 => b'H',
        SampleType::F16 => b'e',
        SampleType::F32 => b'f',
    };
    [code as c_char, 0]
}

/// Validate that `image` can be safely exposed as a non-empty, single-frame,
/// interleaved, C-contiguous `(H, W, C)` PEP 3118 buffer and compute its
/// checked `Py_ssize_t` shape, strides, itemsize, and byte length.
pub(crate) fn compute_buffer_layout(image: &DecodedImage) -> Result<BufferLayout, String> {
    if image.is_planar() {
        return Err("cannot export planar image as a C-contiguous (H, W, C) buffer".to_owned());
    }
    let frame_count = image.frame_count();
    if frame_count != 1 {
        return Err(format!(
            "cannot export image with frame_count={frame_count} as a single-frame (H, W, C) buffer"
        ));
    }
    let pixel_format = image.pixel_format();
    pixel_format
        .validate()
        .map_err(|err| format!("cannot export image with unsupported pixel format: {err}"))?;

    let channels_u16 = match pixel_format.layout {
        ChannelLayout::Gray
        | ChannelLayout::GrayAlpha
        | ChannelLayout::Rgb
        | ChannelLayout::Rgba
        | ChannelLayout::Bgr
        | ChannelLayout::Bgra
        | ChannelLayout::Cmyk
        | ChannelLayout::YCbCr
        | ChannelLayout::Cfa { .. } => pixel_format.layout.channel_count(),
        ChannelLayout::Custom { channels: 0 } => {
            return Err("cannot export image with zero-channel custom layout".to_owned());
        }
        ChannelLayout::Custom { channels } => channels,
    };

    let width_u32 = image.width();
    let height_u32 = image.height();
    let data_len = image.as_bytes().len();
    if width_u32 == 0 || height_u32 == 0 || channels_u16 == 0 || data_len == 0 {
        return Err("cannot export empty image buffer".to_owned());
    }

    let itemsize = isize::try_from(pixel_format.sample_type.byte_size())
        .map_err(|_| "buffer itemsize overflows Py_ssize_t".to_owned())?;
    let h =
        isize::try_from(height_u32).map_err(|_| "buffer height overflows Py_ssize_t".to_owned())?;
    let w =
        isize::try_from(width_u32).map_err(|_| "buffer width overflows Py_ssize_t".to_owned())?;
    let c = isize::try_from(channels_u16)
        .map_err(|_| "buffer channel count overflows Py_ssize_t".to_owned())?;

    let stride_c = itemsize;
    let stride_w = c
        .checked_mul(itemsize)
        .ok_or_else(|| "buffer pixel stride overflows Py_ssize_t".to_owned())?;
    let stride_h = w
        .checked_mul(stride_w)
        .ok_or_else(|| "buffer row stride overflows Py_ssize_t".to_owned())?;
    let len = h
        .checked_mul(stride_h)
        .ok_or_else(|| "buffer byte length overflows Py_ssize_t".to_owned())?;

    let expected_len =
        usize::try_from(len).map_err(|_| "buffer byte length is negative".to_owned())?;
    if data_len != expected_len {
        return Err(format!(
            "image buffer byte length mismatch: expected {expected_len}, got {data_len}"
        ));
    }

    Ok(BufferLayout {
        shape: [h, w, c],
        strides: [stride_h, stride_w, stride_c],
        itemsize,
        len,
        format: sample_type_format(pixel_format.sample_type),
    })
}

/// Populate a CPython `Py_buffer` view for a read-only, zero-copy export of
/// `image`, transferring ownership of `owner`'s Python reference into
/// `view.obj` on success.
///
/// On any failure where `view` is non-null and aligned, `view.obj` is set to
/// null as required by PEP 3118 and `owner` is dropped normally.
///
/// # Safety
/// - When non-null and aligned, `view` must point to writable (possibly
///   uninitialized) memory for a single [`ffi::Py_buffer`].
/// - `owner` must be the Python `Image` object whose `bf_releasebuffer` calls
///   [`release_image_buffer`] on the same `Py_buffer` once consumers finish.
pub(crate) unsafe fn fill_image_buffer(
    view: *mut ffi::Py_buffer,
    flags: c_int,
    image: Arc<DecodedImage>,
    owner: Bound<'_, PyAny>,
) -> PyResult<()> {
    if view.is_null() {
        return Err(PyBufferError::new_err("buffer view pointer is null"));
    }
    if !view.is_aligned() {
        return Err(PyBufferError::new_err(
            "buffer view pointer is not properly aligned",
        ));
    }

    // SAFETY: `view` is non-null, aligned, and valid for writes of `Py_buffer`
    // per caller; PEP 3118 requires `view->obj = NULL` on error paths, and
    // `addr_of_mut!` avoids creating a reference to potentially uninitialized
    // fields.
    unsafe {
        ptr::addr_of_mut!((*view).obj).write(ptr::null_mut());
        ptr::addr_of_mut!((*view).internal).write(ptr::null_mut());
    }

    if (flags & ffi::PyBUF_WRITABLE) != 0 {
        return Err(PyBufferError::new_err("Image buffer is read-only"));
    }

    let layout = compute_buffer_layout(&image).map_err(PyBufferError::new_err)?;

    let want_format = (flags & ffi::PyBUF_FORMAT) == ffi::PyBUF_FORMAT;
    let want_nd = (flags & ffi::PyBUF_ND) == ffi::PyBUF_ND;
    let want_strides = (flags & ffi::PyBUF_STRIDES) == ffi::PyBUF_STRIDES;
    let want_f_contiguous = (flags & ffi::PyBUF_F_CONTIGUOUS) == ffi::PyBUF_F_CONTIGUOUS;

    if want_f_contiguous && !layout.is_f_contiguous() {
        return Err(PyBufferError::new_err(
            "Image buffer is C-contiguous, not Fortran-contiguous",
        ));
    }

    // For pure `PyBUF_SIMPLE` (neither `PyBUF_ND` nor `PyBUF_FORMAT`), expose a
    // flat 1-D buffer of unsigned bytes (`itemsize = 1`, `format = NULL`).
    // Whenever `PyBUF_ND` or `PyBUF_FORMAT` is requested, keep the sample's
    // native `itemsize` so `H * W * C * itemsize == len` and `format` matches.
    let itemsize = if want_nd || want_format {
        layout.itemsize
    } else {
        1
    };
    let ndim: c_int = if want_nd { 3 } else { 1 };

    let buf_ptr = image.as_bytes().as_ptr().cast_mut().cast::<c_void>();
    let export_ptr = Box::into_raw(Box::new(BufferExport {
        _image: image,
        shape: layout.shape,
        strides: layout.strides,
        format: layout.format,
    }));

    // SAFETY: `export_ptr` was just produced by `Box::into_raw` and remains
    // exclusively owned at a stable heap address until `release_image_buffer`
    // reclaims it. `view` is non-null, aligned, and writable for `Py_buffer`.
    // `buf_ptr` stays valid and immutable because `BufferExport._image` and
    // `owner` (transferred via `into_ptr` to `view.obj`) both hold strong
    // references, and `readonly` is set to `1`.
    unsafe {
        let format_ptr = if want_format {
            ptr::addr_of_mut!((*export_ptr).format).cast::<c_char>()
        } else {
            ptr::null_mut()
        };
        let shape_ptr = if want_nd {
            ptr::addr_of_mut!((*export_ptr).shape).cast::<ffi::Py_ssize_t>()
        } else {
            ptr::null_mut()
        };
        let strides_ptr = if want_strides {
            ptr::addr_of_mut!((*export_ptr).strides).cast::<ffi::Py_ssize_t>()
        } else {
            ptr::null_mut()
        };

        ptr::write(
            view,
            ffi::Py_buffer {
                buf: buf_ptr,
                obj: owner.into_ptr(),
                len: layout.len,
                itemsize,
                readonly: 1,
                ndim,
                format: format_ptr,
                shape: shape_ptr,
                strides: strides_ptr,
                suboffsets: ptr::null_mut(),
                internal: export_ptr.cast::<c_void>(),
            },
        );
    }

    Ok(())
}

/// Release the heap-pinned [`BufferExport`] attached by [`fill_image_buffer`]
/// and clear exported pointers in `view` to avoid dangling references.
///
/// Leaves `view.obj` untouched because CPython's `PyBuffer_Release` clears and
/// decrements `view.obj` after invoking `bf_releasebuffer`.
///
/// # Safety
/// - When non-null and aligned, `view` must point to an initialized
///   [`ffi::Py_buffer`] previously populated by [`fill_image_buffer`] (or one
///   whose `internal` pointer is already null), and no consumer may continue
///   reading `view.buf`, `view.shape`, `view.strides`, or `view.format` after
///   this call.
pub(crate) unsafe fn release_image_buffer(view: *mut ffi::Py_buffer) {
    if view.is_null() || !view.is_aligned() {
        return;
    }

    // SAFETY: `view` is non-null, aligned, and initialized per caller. Clearing
    // `internal` and the derived pointers before dropping makes repeated calls
    // a safe no-op and prevents dangling pointers in `view`.
    let internal = unsafe {
        let raw = ptr::addr_of!((*view).internal).read();
        ptr::addr_of_mut!((*view).internal).write(ptr::null_mut());
        ptr::addr_of_mut!((*view).buf).write(ptr::null_mut());
        ptr::addr_of_mut!((*view).format).write(ptr::null_mut());
        ptr::addr_of_mut!((*view).shape).write(ptr::null_mut());
        ptr::addr_of_mut!((*view).strides).write(ptr::null_mut());
        ptr::addr_of_mut!((*view).suboffsets).write(ptr::null_mut());
        raw
    };

    if !internal.is_null() {
        // SAFETY: Non-null `internal` was allocated by `Box::into_raw` for a
        // `BufferExport` in `fill_image_buffer` and has just been detached from
        // `view`, so it is reclaimed at most once.
        drop(unsafe { Box::from_raw(internal.cast::<BufferExport>()) });
    }
}
