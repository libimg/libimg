#![deny(unsafe_op_in_unsafe_fn)]
#![deny(missing_docs)]
#![forbid(clippy::undocumented_unsafe_blocks)]

//! Panic-free C99 ABI shared/static library bindings over the Layer-1 [`libimg`] API.
//!
//! The matching self-contained C99 header lives at `include/libimg.h`.
//!
//! # Safety Boundary
//!
//! This crate is the isolated C-ABI boundary for `libimg`; all underlying core,
//! codec, I/O, IR, ops, and facade crates retain `#![forbid(unsafe_code)]`.
//! Every `extern "C"` entrypoint wraps execution in
//! [`std::panic::catch_unwind`] so panics never unwind across the C boundary,
//! validates pointer nullability, alignment, slice byte-length bounds, UTF-8,
//! and raw `u32` enum tags before dereferencing or delegating, and reports
//! errors via caller-owned `char **out_err` strings (no global mutable state).

use std::any::Any;
use std::ffi::{CStr, CString, c_char};
use std::mem::size_of;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;
use std::slice;

use libimg::{
    BudgetKind, CodecFormat, CodecRegistry, FrameBlend, FrameDisposal, ImageFrame, ImageSequence,
    ImgContext, ImgError, ResourceBudget, register_builtin_codecs,
};

#[cfg(test)]
mod tests;
mod types;

use types::{FfiError, append_op, loop_count_from_u32, loop_count_to_u32};
pub use types::{
    LibimgAlphaMode, LibimgBorderMode, LibimgBudget, LibimgColorSpace, LibimgContainerKind,
    LibimgContext, LibimgFrame, LibimgFrameBlend, LibimgFrameDisposal, LibimgImage, LibimgOp,
    LibimgOpClamp, LibimgOpCrop, LibimgOpFlip, LibimgOpKind, LibimgOpLevels, LibimgOpParams,
    LibimgOpResize, LibimgPreflight, LibimgPrimaries, LibimgSampleType, LibimgSequence,
    LibimgSequenceInfo, LibimgStatus, LibimgTransferFn,
};

/// Monotonic C-ABI version matching `LIBIMG_FFI_ABI_VERSION` in `include/libimg.h`.
pub const LIBIMG_FFI_ABI_VERSION: u32 = 1;

/// Sentinel `loop_count` value meaning repeat indefinitely (`LoopCount::Infinite`).
pub const LIBIMG_LOOP_INFINITE: u32 = 0;

const VERSION_CSTR: &[u8] = concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes();

// ---- Internal boundary helpers ----

/// Safe, non-dereferencing C-ABI boundary validators shared directly by the
/// `extern "C"` entrypoints and `#![forbid(unsafe_code)]` fuzz/test harnesses.
#[doc(hidden)]
pub mod boundary {
    use super::{
        BudgetKind, CStr, CString, FfiError, ImgError, LibimgFrame, LibimgStatus, ResourceBudget,
        loop_count_from_u32 as raw_loop_count_from_u32, loop_count_to_u32 as raw_loop_count_to_u32,
        size_of,
    };

    /// Convert `message` into a NUL-terminated [`CString`], replacing any
    /// interior NUL byte with `U+FFFD`.
    pub fn sanitize_c_string(message: &str) -> Result<CString, std::ffi::NulError> {
        if message.as_bytes().contains(&0) {
            CString::new(message.replace('\0', "\u{FFFD}"))
        } else {
            CString::new(message)
        }
    }

    pub(super) fn check_ptr(is_null: bool, is_aligned: bool, name: &str) -> Result<(), FfiError> {
        if is_null {
            return Err(FfiError::null_arg(name));
        }
        if !is_aligned {
            return Err(FfiError::invalid_arg(format!(
                "argument `{name}` is not properly aligned"
            )));
        }
        Ok(())
    }

    pub(super) fn check_input_span(
        is_null: bool,
        len: usize,
        budget: &ResourceBudget,
        name: &str,
    ) -> Result<(), FfiError> {
        if is_null {
            return Err(FfiError::null_arg(name));
        }
        if len == 0 {
            return Err(FfiError::invalid_arg(format!(
                "argument `{name}` length must be greater than 0"
            )));
        }
        if len > isize::MAX as usize {
            return Err(FfiError::invalid_arg(format!(
                "argument `{name}` length {len} exceeds maximum slice size ({})",
                isize::MAX
            )));
        }
        budget.check_bytes_read(len as u64)?;
        Ok(())
    }

    pub(super) fn check_optional_slice_span(
        is_null: bool,
        is_aligned: bool,
        len: usize,
        elem_size: usize,
        name: &str,
    ) -> Result<(), FfiError> {
        if len == 0 {
            return Ok(());
        }
        check_ptr(is_null, is_aligned, name)?;
        let total_bytes = len.checked_mul(elem_size).ok_or_else(|| {
            FfiError::invalid_arg(format!("argument `{name}` byte length overflows usize"))
        })?;
        if total_bytes > isize::MAX as usize {
            return Err(FfiError::invalid_arg(format!(
                "argument `{name}` byte length {total_bytes} exceeds maximum slice size ({})",
                isize::MAX
            )));
        }
        Ok(())
    }

    pub(super) fn check_utf8_cstr<'a>(
        cstr: Option<&'a CStr>,
        name: &str,
    ) -> Result<&'a str, FfiError> {
        let Some(cstr) = cstr else {
            return Err(FfiError::null_arg(name));
        };
        cstr.to_str().map_err(|err| {
            FfiError::new(
                LibimgStatus::InvalidUtf8,
                format!("argument `{name}` is not valid UTF-8: {err}"),
            )
        })
    }

    pub(super) fn check_metadata_span(
        is_null: bool,
        len: usize,
        budget: &ResourceBudget,
        name: &str,
    ) -> Result<(), FfiError> {
        if is_null {
            return Err(FfiError::null_arg(name));
        }
        if len == 0 {
            return Err(FfiError::invalid_arg(format!(
                "argument `{name}` length must be greater than zero"
            )));
        }
        if len > isize::MAX as usize {
            return Err(FfiError::invalid_arg(format!(
                "argument `{name}` length {len} exceeds maximum slice size ({})",
                isize::MAX
            )));
        }
        let len_u64 = len as u64;
        budget.check_metadata_bytes(len_u64)?;
        budget.check_alloc_bytes(len_u64)?;
        budget.check_bytes_read(len_u64)?;
        Ok(())
    }

    pub(super) fn check_frames_span(
        is_null: bool,
        is_aligned: bool,
        frames_len: usize,
        budget: &ResourceBudget,
    ) -> Result<(), FfiError> {
        if is_null {
            return Err(FfiError::null_arg("frames"));
        }
        if frames_len == 0 {
            return Err(FfiError::invalid_arg(
                "argument `frames_len` must be greater than 0",
            ));
        }
        if !is_aligned {
            return Err(FfiError::invalid_arg(
                "argument `frames` is not properly aligned",
            ));
        }
        let total_bytes = frames_len
            .checked_mul(size_of::<LibimgFrame>())
            .ok_or_else(|| {
                FfiError::invalid_arg("argument `frames` byte length overflows usize")
            })?;
        if total_bytes > isize::MAX as usize {
            return Err(FfiError::invalid_arg(format!(
                "argument `frames` byte length {total_bytes} exceeds maximum slice size ({})",
                isize::MAX
            )));
        }
        let count = match u32::try_from(frames_len) {
            Ok(c) => c,
            Err(_) => {
                return Err(ImgError::budget_exceeded(
                    BudgetKind::Frames,
                    u64::from(budget.max_frames),
                    frames_len as u64,
                )
                .into());
            }
        };
        budget.check_frames(count)?;
        Ok(())
    }

    fn into_status(err: FfiError) -> (LibimgStatus, String) {
        (err.status, err.message)
    }

    /// Validate pointer nullability and alignment without dereferencing.
    pub fn validate_ptr(
        is_null: bool,
        is_aligned: bool,
        name: &str,
    ) -> Result<(), (LibimgStatus, String)> {
        check_ptr(is_null, is_aligned, name).map_err(into_status)
    }

    /// Validate a required, non-empty input byte span against `isize::MAX` and
    /// `budget.max_bytes_read`.
    pub fn validate_input_span(
        is_null: bool,
        len: usize,
        budget: &ResourceBudget,
        name: &str,
    ) -> Result<(), (LibimgStatus, String)> {
        check_input_span(is_null, len, budget, name).map_err(into_status)
    }

    /// Validate a possibly-empty typed slice span (`len * elem_size <= isize::MAX`).
    pub fn validate_optional_slice_span(
        is_null: bool,
        is_aligned: bool,
        len: usize,
        elem_size: usize,
        name: &str,
    ) -> Result<(), (LibimgStatus, String)> {
        check_optional_slice_span(is_null, is_aligned, len, elem_size, name).map_err(into_status)
    }

    /// Validate an optional NUL-terminated C string as UTF-8.
    pub fn validate_utf8_cstr<'a>(
        cstr: Option<&'a CStr>,
        name: &str,
    ) -> Result<&'a str, (LibimgStatus, String)> {
        check_utf8_cstr(cstr, name).map_err(into_status)
    }

    /// Validate a non-empty metadata byte span against `isize::MAX` and
    /// `budget`'s metadata, allocation, and read caps.
    pub fn validate_metadata_span(
        is_null: bool,
        len: usize,
        budget: &ResourceBudget,
        name: &str,
    ) -> Result<(), (LibimgStatus, String)> {
        check_metadata_span(is_null, len, budget, name).map_err(into_status)
    }

    /// Validate a non-empty [`LibimgFrame`] array span against nullability,
    /// alignment, `isize::MAX` byte size, and `budget.max_frames`.
    pub fn validate_frames_span(
        is_null: bool,
        is_aligned: bool,
        frames_len: usize,
        budget: &ResourceBudget,
    ) -> Result<(), (LibimgStatus, String)> {
        check_frames_span(is_null, is_aligned, frames_len, budget).map_err(into_status)
    }

    /// Convert a raw C `loop_count` (`0` = infinite) into a [`libimg::LoopCount`].
    pub const fn loop_count_from_u32(raw: u32) -> libimg::LoopCount {
        raw_loop_count_from_u32(raw)
    }

    /// Convert a [`libimg::LoopCount`] into its raw C `u32` representation.
    pub const fn loop_count_to_u32(loop_count: libimg::LoopCount) -> u32 {
        raw_loop_count_to_u32(loop_count)
    }
}

/// Allocate a NUL-terminated `CString`, replacing any interior NUL byte with `U+FFFD`.
fn into_c_string_ptr(message: &str) -> *mut c_char {
    match boundary::sanitize_c_string(message) {
        Ok(s) => s.into_raw(),
        Err(_) => ptr::null_mut(),
    }
}

fn format_panic_payload(payload: &(dyn Any + Send)) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        format!("internal panic: {s}")
    } else if let Some(s) = payload.downcast_ref::<String>() {
        format!("internal panic: {s}")
    } else {
        "internal panic: non-string payload".to_owned()
    }
}

/// Write a sanitized error message into `out_err` without allowing unwinding.
///
/// # Safety
/// `out_err` must be non-null, properly aligned, and writable for `*mut c_char`.
unsafe fn write_err_no_unwind(out_err: *mut *mut c_char, message: &str) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let raw = into_c_string_ptr(message);
        // SAFETY: Caller guarantees `out_err` is non-null, aligned, and writable.
        unsafe { ptr::write(out_err, raw) };
    }));
}

/// Reset an output pointer to `value` when it is non-null and properly aligned.
///
/// # Safety
/// If `out` is non-null and aligned, it must be valid for writes of `T`.
unsafe fn clear_out<T>(out: *mut T, value: T) {
    if !out.is_null() && out.is_aligned() {
        // SAFETY: `out` is non-null, aligned, and valid for writes per caller contract.
        unsafe { ptr::write(out, value) };
    }
}

/// Execute a fallible FFI body inside `catch_unwind`, mapping errors and panics
/// to [`LibimgStatus`] and optionally populating `*out_err`.
///
/// # Safety
/// If `out_err` is non-null and aligned, it must be valid for writes of `*mut c_char`.
unsafe fn ffi_guard<F>(out_err: *mut *mut c_char, f: F) -> LibimgStatus
where
    F: FnOnce() -> Result<(), FfiError>,
{
    let can_write_err = !out_err.is_null() && out_err.is_aligned();
    if can_write_err {
        // SAFETY: `out_err` is non-null, aligned, and writable per caller contract.
        unsafe { ptr::write(out_err, ptr::null_mut()) };
    } else if !out_err.is_null() {
        return LibimgStatus::InvalidArg;
    }

    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => LibimgStatus::Ok,
        Ok(Err(err)) => {
            if can_write_err {
                // SAFETY: `out_err` is non-null, aligned, and writable per caller contract.
                unsafe { write_err_no_unwind(out_err, &err.message) };
            }
            err.status
        }
        Err(payload) => {
            let _ = catch_unwind(AssertUnwindSafe(move || {
                if can_write_err {
                    let msg = format_panic_payload(payload.as_ref());
                    let raw = into_c_string_ptr(&msg);
                    // SAFETY: `out_err` is non-null, aligned, and writable per caller contract.
                    unsafe { ptr::write(out_err, raw) };
                }
                drop(payload);
            }));
            LibimgStatus::InternalPanic
        }
    }
}

/// Execute an infallible FFI body inside `catch_unwind`, returning `fallback` on panic.
fn ffi_guard_value<T, F>(fallback: T, f: F) -> T
where
    F: FnOnce() -> T,
{
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(val) => val,
        Err(payload) => {
            let _ = catch_unwind(AssertUnwindSafe(move || drop(payload)));
            fallback
        }
    }
}

fn require_out_ptr<T>(out: *mut T, name: &str) -> Result<*mut T, FfiError> {
    boundary::check_ptr(out.is_null(), out.is_aligned(), name)?;
    Ok(out)
}

/// Validate a non-null, aligned raw pointer and borrow it for `'a`.
///
/// # Safety
/// If `ptr` is non-null and aligned, it must point to a valid, initialized `T`
/// that remains alive and unmutated for `'a`.
unsafe fn borrow_ref<'a, T>(ptr: *const T, name: &str) -> Result<&'a T, FfiError> {
    boundary::check_ptr(ptr.is_null(), ptr.is_aligned(), name)?;
    // SAFETY: `ptr` is verified non-null and aligned; caller guarantees validity for `'a`.
    Ok(unsafe { &*ptr })
}

/// Validate a required, non-empty input byte buffer against `isize::MAX` and
/// `budget.max_bytes_read` before constructing a Rust slice.
///
/// # Safety
/// If `data` is non-null and `0 < len <= min(isize::MAX, budget.max_bytes_read)`,
/// `[data, data + len)` must be valid for reads of initialized `u8` bytes within
/// a single allocated object and unmutated for `'a`.
unsafe fn borrow_input_bytes<'a>(
    data: *const u8,
    len: usize,
    budget: &ResourceBudget,
    name: &str,
) -> Result<&'a [u8], FfiError> {
    boundary::check_input_span(data.is_null(), len, budget, name)?;
    // SAFETY: `data` is non-null, `u8` has alignment 1, `0 < len <= isize::MAX`,
    // and caller guarantees `[data, data + len)` is initialized and live for `'a`.
    Ok(unsafe { slice::from_raw_parts(data, len) })
}

/// Validate a possibly-empty slice of `T`. When `len == 0`, returns `&[]`
/// without calling `slice::from_raw_parts` (so `ptr` may be null).
///
/// # Safety
/// When `len > 0`, `ptr` is non-null, aligned, and `len * size_of::<T>() <= isize::MAX`,
/// `[ptr, ptr + len)` must refer to `len` initialized `T` values within a single
/// allocated object and remain unmutated for `'a`.
unsafe fn borrow_optional_slice<'a, T>(
    ptr: *const T,
    len: usize,
    name: &str,
) -> Result<&'a [T], FfiError> {
    boundary::check_optional_slice_span(
        ptr.is_null(),
        ptr.is_aligned(),
        len,
        size_of::<T>(),
        name,
    )?;
    if len == 0 {
        return Ok(&[]);
    }
    // SAFETY: `ptr` is non-null and aligned, `len * size_of::<T>() <= isize::MAX`,
    // and caller guarantees `[ptr, ptr + len)` is initialized and live for `'a`.
    Ok(unsafe { slice::from_raw_parts(ptr, len) })
}

/// Validate a required NUL-terminated UTF-8 C string.
///
/// # Safety
/// If `ptr` is non-null, it must point to a valid NUL-terminated byte sequence
/// of length `<= isize::MAX` within a single allocation, unmutated for `'a`.
unsafe fn borrow_utf8_cstr<'a>(ptr: *const c_char, name: &str) -> Result<&'a str, FfiError> {
    let cstr = if ptr.is_null() {
        None
    } else {
        // SAFETY: `ptr` is non-null; caller guarantees a valid NUL-terminated C string for `'a`.
        Some(unsafe { CStr::from_ptr(ptr) })
    };
    boundary::check_utf8_cstr(cstr, name)
}

/// Validate a non-empty metadata byte slice against `isize::MAX` and `budget`'s
/// metadata, allocation, and read caps before constructing a slice.
///
/// # Safety
/// If `data` is non-null and `0 < len <= min(isize::MAX, max_metadata_bytes,
/// max_live_bytes, max_total_bytes, max_bytes_read)`, `[data, data + len)` must
/// point to initialized readable bytes for `'a`.
unsafe fn borrow_metadata_bytes<'a>(
    data: *const u8,
    len: usize,
    budget: &ResourceBudget,
    name: &str,
) -> Result<&'a [u8], FfiError> {
    boundary::check_metadata_span(data.is_null(), len, budget, name)?;
    // SAFETY: `data` is non-null, `u8` has alignment 1, `0 < len <= isize::MAX`,
    // and caller guarantees `[data, data + len)` is initialized and live for `'a`.
    Ok(unsafe { slice::from_raw_parts(data, len) })
}

/// Transfer an owned `Vec<u8>` into caller-owned `(*out_data, *out_len)` for
/// release via [`libimg_bytes_free`].
///
/// # Safety
/// `out_data` and `out_len` must be non-null, properly aligned, and writable.
unsafe fn write_owned_bytes(bytes: Vec<u8>, out_data: *mut *mut u8, out_len: *mut usize) {
    let boxed = bytes.into_boxed_slice();
    let (raw, len) = if boxed.is_empty() {
        (ptr::null_mut(), 0)
    } else {
        let len = boxed.len();
        (Box::into_raw(boxed).cast::<u8>(), len)
    };
    // SAFETY: Caller guarantees `out_data` and `out_len` are non-null, aligned, and writable.
    unsafe {
        ptr::write(out_data, raw);
        ptr::write(out_len, len);
    }
}

/// Validate a non-empty [`LibimgFrame`] array against nullability, alignment,
/// `isize::MAX` byte size, and `budget.max_frames` before forming a Rust slice.
///
/// # Safety
/// If `frames` is non-null, aligned, `0 < frames_len <= budget.max_frames`, and
/// `frames_len * size_of::<LibimgFrame>() <= isize::MAX`,
/// `[frames, frames + frames_len)` must point to initialized [`LibimgFrame`]
/// values within a single allocated object and remain unmutated for `'a`.
unsafe fn borrow_frames_slice<'a>(
    frames: *const LibimgFrame,
    frames_len: usize,
    budget: &ResourceBudget,
) -> Result<&'a [LibimgFrame], FfiError> {
    boundary::check_frames_span(frames.is_null(), frames.is_aligned(), frames_len, budget)?;
    // SAFETY: `frames` is non-null, aligned, `0 < frames_len <= budget.max_frames`,
    // `frames_len * size_of::<LibimgFrame>() <= isize::MAX`, and caller guarantees
    // `[frames, frames + frames_len)` is initialized and live for `'a`.
    Ok(unsafe { slice::from_raw_parts(frames, frames_len) })
}

// ---- Version & capability queries ----

/// Return the compiled C-ABI version ([`LIBIMG_FFI_ABI_VERSION`]).
#[unsafe(no_mangle)]
pub extern "C" fn libimg_abi_version() -> u32 {
    ffi_guard_value(0, || LIBIMG_FFI_ABI_VERSION)
}

/// Return a static, NUL-terminated UTF-8 crate version string.
///
/// The returned pointer is owned by the library and must **not** be passed to
/// [`libimg_string_free`].
#[unsafe(no_mangle)]
pub extern "C" fn libimg_version_string() -> *const c_char {
    ffi_guard_value(ptr::null(), || VERSION_CSTR.as_ptr().cast::<c_char>())
}

/// Write a heap-allocated, sorted, comma-separated list of built-in codec IDs
/// usable through [`libimg_decode_bytes_as`] into `*out_formats`.
///
/// Note that `psd` is decode-only (`jpeg` encodes baseline 8-bit JPEG via
/// `libimg`'s default `jpeg_encode` feature, dropping alpha on `RGBA8`), and
/// `raw` is excluded because headerless Bayer RAW requires explicit unpack
/// parameters (vendor camera RAW containers `CR2`/`CR3`/`NEF`/`ARW`/`ORF`/`RW2`/`RAF`
/// decode via [`libimg_decode_bytes`] or [`libimg_decode_bytes_as`] with
/// `"raw"` or their extension). Free `*out_formats` with [`libimg_string_free`].
///
/// # Safety
/// - If non-null and aligned, `out_formats` and `out_err` must be valid for
///   writes of `*mut c_char`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libimg_supported_formats(
    out_formats: *mut *mut c_char,
    out_err: *mut *mut c_char,
) -> LibimgStatus {
    // SAFETY: Caller guarantees `out_formats` is writable when non-null and aligned.
    unsafe { clear_out(out_formats, ptr::null_mut()) };
    let body = || {
        let out_formats = require_out_ptr(out_formats, "out_formats")?;
        let mut registry = CodecRegistry::new();
        register_builtin_codecs(&mut registry)?;
        let mut ids: Vec<&str> = registry
            .list()
            .into_iter()
            .filter(|info| {
                info.can_decode
                    && CodecFormat::from_id(&info.id).is_some_and(|fmt| fmt != CodecFormat::Raw)
            })
            .map(|info| info.id.as_str())
            .collect();
        ids.sort_unstable();
        let joined = ids.join(",");
        let raw = into_c_string_ptr(&joined);
        // SAFETY: `out_formats` is validated non-null and aligned, and writable per caller.
        unsafe { ptr::write(out_formats, raw) };
        Ok(())
    };
    // SAFETY: Caller guarantees `out_err` is writable when non-null and aligned.
    unsafe { ffi_guard(out_err, body) }
}

// ---- Budgets & contexts ----

/// Return [`ResourceBudget::default()`] as a [`LibimgBudget`].
#[unsafe(no_mangle)]
pub extern "C" fn libimg_budget_default() -> LibimgBudget {
    ffi_guard_value(LibimgBudget::default(), || {
        LibimgBudget::from(ResourceBudget::default())
    })
}

/// Return [`ResourceBudget::strict()`] as a [`LibimgBudget`].
#[unsafe(no_mangle)]
pub extern "C" fn libimg_budget_strict() -> LibimgBudget {
    ffi_guard_value(LibimgBudget::default(), || {
        LibimgBudget::from(ResourceBudget::strict())
    })
}

/// Create a new [`LibimgContext`] from a validated copy of `*budget`.
///
/// # Safety
/// - If non-null and aligned, `budget` must point to an initialized [`LibimgBudget`].
/// - If non-null and aligned, `out_ctx` and `out_err` must be valid for writes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libimg_context_new(
    budget: *const LibimgBudget,
    out_ctx: *mut *mut LibimgContext,
    out_err: *mut *mut c_char,
) -> LibimgStatus {
    // SAFETY: Caller guarantees `out_ctx` is writable when non-null and aligned.
    unsafe { clear_out(out_ctx, ptr::null_mut()) };
    let body = || {
        // SAFETY: Caller guarantees `budget` is initialized when non-null and aligned.
        let budget_ref = unsafe { borrow_ref(budget, "budget") }?;
        let out_ctx = require_out_ptr(out_ctx, "out_ctx")?;
        let budget = ResourceBudget::from(*budget_ref);
        budget
            .validate()
            .map_err(|err| FfiError::invalid_arg(err.to_string()))?;
        let inner = ImgContext::new(budget)?;
        let handle = Box::into_raw(Box::new(LibimgContext { inner }));
        // SAFETY: `out_ctx` is validated non-null and aligned, and writable per caller.
        unsafe { ptr::write(out_ctx, handle) };
        Ok(())
    };
    // SAFETY: Caller guarantees `out_err` is writable when non-null and aligned.
    unsafe { ffi_guard(out_err, body) }
}

/// Create a new [`LibimgContext`] using [`ResourceBudget::default()`].
///
/// # Safety
/// - If non-null and aligned, `out_ctx` and `out_err` must be valid for writes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libimg_context_default(
    out_ctx: *mut *mut LibimgContext,
    out_err: *mut *mut c_char,
) -> LibimgStatus {
    // SAFETY: Caller guarantees `out_ctx` is writable when non-null and aligned.
    unsafe { clear_out(out_ctx, ptr::null_mut()) };
    let body = || {
        let out_ctx = require_out_ptr(out_ctx, "out_ctx")?;
        let inner = ImgContext::default_context()?;
        let handle = Box::into_raw(Box::new(LibimgContext { inner }));
        // SAFETY: `out_ctx` is validated non-null and aligned, and writable per caller.
        unsafe { ptr::write(out_ctx, handle) };
        Ok(())
    };
    // SAFETY: Caller guarantees `out_err` is writable when non-null and aligned.
    unsafe { ffi_guard(out_err, body) }
}

// ---- Preflight, decode, encode & file I/O ----

/// Run zero-pixel `B1–B10` container preflight on `[data, data + len)` under `ctx`'s budget.
///
/// # Safety
/// - If non-null and aligned, `ctx` must be a live [`LibimgContext`] handle.
/// - If `data` is non-null and `0 < len <= min(isize::MAX, ctx.budget.max_bytes_read)`,
///   `[data, data + len)` must point to initialized readable bytes for this call.
/// - If non-null and aligned, `out_preflight` and `out_err` must be valid for writes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libimg_preflight(
    ctx: *const LibimgContext,
    data: *const u8,
    len: usize,
    out_preflight: *mut LibimgPreflight,
    out_err: *mut *mut c_char,
) -> LibimgStatus {
    // SAFETY: Caller guarantees `out_preflight` is writable when non-null and aligned.
    unsafe { clear_out(out_preflight, LibimgPreflight::default()) };
    let body = || {
        // SAFETY: Caller guarantees `ctx` is live when non-null and aligned.
        let ctx = unsafe { borrow_ref(ctx, "ctx") }?;
        let out_preflight = require_out_ptr(out_preflight, "out_preflight")?;
        // SAFETY: Caller guarantees `[data, data + len)` is readable when within bounds.
        let bytes = unsafe { borrow_input_bytes(data, len, ctx.inner.budget(), "data") }?;
        let report = ctx.inner.probe(bytes)?;
        // SAFETY: `out_preflight` is validated non-null and aligned, and writable per caller.
        unsafe { ptr::write(out_preflight, LibimgPreflight::from(report)) };
        Ok(())
    };
    // SAFETY: Caller guarantees `out_err` is writable when non-null and aligned.
    unsafe { ffi_guard(out_err, body) }
}

/// Run zero-pixel `B1–B10` container preflight on `[data, data + len)` under
/// `ctx`'s budget and write `1` to `*out_has_gain_map` if the container signals
/// an ISO/TS 21496-1 or UltraHDR gain map, else `0`.
///
/// Exposed additively so [`LibimgPreflight`]'s ABI v1 layout remains unchanged.
///
/// # Safety
/// - If non-null and aligned, `ctx` must be a live [`LibimgContext`] handle.
/// - If `data` is non-null and `0 < len <= min(isize::MAX, ctx.budget.max_bytes_read)`,
///   `[data, data + len)` must point to initialized readable bytes for this call.
/// - If non-null and aligned, `out_has_gain_map` and `out_err` must be valid for writes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libimg_preflight_has_gain_map(
    ctx: *const LibimgContext,
    data: *const u8,
    len: usize,
    out_has_gain_map: *mut u8,
    out_err: *mut *mut c_char,
) -> LibimgStatus {
    // SAFETY: Caller guarantees `out_has_gain_map` is writable when non-null and aligned.
    unsafe { clear_out(out_has_gain_map, 0) };
    let body = || {
        // SAFETY: Caller guarantees `ctx` is live when non-null and aligned.
        let ctx = unsafe { borrow_ref(ctx, "ctx") }?;
        let out_has_gain_map = require_out_ptr(out_has_gain_map, "out_has_gain_map")?;
        // SAFETY: Caller guarantees `[data, data + len)` is readable when within bounds.
        let bytes = unsafe { borrow_input_bytes(data, len, ctx.inner.budget(), "data") }?;
        let report = ctx.inner.probe(bytes)?;
        // SAFETY: `out_has_gain_map` is validated non-null and aligned, and writable per caller.
        unsafe { ptr::write(out_has_gain_map, u8::from(report.has_gain_map)) };
        Ok(())
    };
    // SAFETY: Caller guarantees `out_err` is writable when non-null and aligned.
    unsafe { ffi_guard(out_err, body) }
}

/// Open and decode the image file at NUL-terminated UTF-8 `path` under `ctx`'s budget.
///
/// Returns [`LibimgStatus::UnsupportedFeature`] on `wasm32`.
///
/// # Safety
/// - If non-null and aligned, `ctx` must be a live [`LibimgContext`] handle.
/// - If non-null, `path` must point to a valid NUL-terminated C string.
/// - If non-null and aligned, `out_image` and `out_err` must be valid for writes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libimg_open(
    ctx: *const LibimgContext,
    path: *const c_char,
    out_image: *mut *mut LibimgImage,
    out_err: *mut *mut c_char,
) -> LibimgStatus {
    // SAFETY: Caller guarantees `out_image` is writable when non-null and aligned.
    unsafe { clear_out(out_image, ptr::null_mut()) };
    let body = || {
        // SAFETY: Caller guarantees `ctx` is live when non-null and aligned.
        let ctx = unsafe { borrow_ref(ctx, "ctx") }?;
        // SAFETY: Caller guarantees `path` is a valid NUL-terminated C string when non-null.
        let path = unsafe { borrow_utf8_cstr(path, "path") }?;
        let out_image = require_out_ptr(out_image, "out_image")?;
        if path.is_empty() {
            return Err(FfiError::invalid_arg("argument `path` must not be empty"));
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let inner = ctx.inner.open(path)?;
            let handle = Box::into_raw(Box::new(LibimgImage { inner }));
            // SAFETY: `out_image` is validated non-null and aligned, and writable per caller.
            unsafe { ptr::write(out_image, handle) };
            Ok(())
        }
        #[cfg(target_arch = "wasm32")]
        {
            let _ = (ctx, out_image);
            Err(FfiError::new(
                LibimgStatus::UnsupportedFeature,
                "libimg_open is not supported on wasm32",
            ))
        }
    };
    // SAFETY: Caller guarantees `out_err` is writable when non-null and aligned.
    unsafe { ffi_guard(out_err, body) }
}

/// Auto-detect format, run `B1–B10` preflight, and decode `[data, data + len)`
/// under `ctx`'s budget.
///
/// # Safety
/// - If non-null and aligned, `ctx` must be a live [`LibimgContext`] handle.
/// - If `data` is non-null and `0 < len <= min(isize::MAX, ctx.budget.max_bytes_read)`,
///   `[data, data + len)` must point to initialized readable bytes for this call.
/// - If non-null and aligned, `out_image` and `out_err` must be valid for writes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libimg_decode_bytes(
    ctx: *const LibimgContext,
    data: *const u8,
    len: usize,
    out_image: *mut *mut LibimgImage,
    out_err: *mut *mut c_char,
) -> LibimgStatus {
    // SAFETY: Caller guarantees `out_image` is writable when non-null and aligned.
    unsafe { clear_out(out_image, ptr::null_mut()) };
    let body = || {
        // SAFETY: Caller guarantees `ctx` is live when non-null and aligned.
        let ctx = unsafe { borrow_ref(ctx, "ctx") }?;
        let out_image = require_out_ptr(out_image, "out_image")?;
        // SAFETY: Caller guarantees `[data, data + len)` is readable when within bounds.
        let bytes = unsafe { borrow_input_bytes(data, len, ctx.inner.budget(), "data") }?;
        let inner = ctx.inner.decode_bytes(bytes)?;
        let handle = Box::into_raw(Box::new(LibimgImage { inner }));
        // SAFETY: `out_image` is validated non-null and aligned, and writable per caller.
        unsafe { ptr::write(out_image, handle) };
        Ok(())
    };
    // SAFETY: Caller guarantees `out_err` is writable when non-null and aligned.
    unsafe { ffi_guard(out_err, body) }
}

/// Decode `[data, data + len)` explicitly using `format` under `ctx`'s budget.
///
/// # Safety
/// - If non-null and aligned, `ctx` must be a live [`LibimgContext`] handle.
/// - If `data` is non-null and `0 < len <= min(isize::MAX, ctx.budget.max_bytes_read)`,
///   `[data, data + len)` must point to initialized readable bytes for this call.
/// - If non-null, `format` must point to a valid NUL-terminated C string.
/// - If non-null and aligned, `out_image` and `out_err` must be valid for writes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libimg_decode_bytes_as(
    ctx: *const LibimgContext,
    data: *const u8,
    len: usize,
    format: *const c_char,
    out_image: *mut *mut LibimgImage,
    out_err: *mut *mut c_char,
) -> LibimgStatus {
    // SAFETY: Caller guarantees `out_image` is writable when non-null and aligned.
    unsafe { clear_out(out_image, ptr::null_mut()) };
    let body = || {
        // SAFETY: Caller guarantees `ctx` is live when non-null and aligned.
        let ctx = unsafe { borrow_ref(ctx, "ctx") }?;
        // SAFETY: Caller guarantees `format` is a valid NUL-terminated C string when non-null.
        let format_str = unsafe { borrow_utf8_cstr(format, "format") }?;
        let out_image = require_out_ptr(out_image, "out_image")?;
        // SAFETY: Caller guarantees `[data, data + len)` is readable when within bounds.
        let bytes = unsafe { borrow_input_bytes(data, len, ctx.inner.budget(), "data") }?;
        let inner = ctx.inner.decode_bytes_as_id(bytes, format_str)?;
        let handle = Box::into_raw(Box::new(LibimgImage { inner }));
        // SAFETY: `out_image` is validated non-null and aligned, and writable per caller.
        unsafe { ptr::write(out_image, handle) };
        Ok(())
    };
    // SAFETY: Caller guarantees `out_err` is writable when non-null and aligned.
    unsafe { ffi_guard(out_err, body) }
}

/// Encode `image` into `format`, returning an owned byte buffer via `*out_data`
/// and `*out_len` (free with [`libimg_bytes_free`]).
///
/// # Safety
/// - If non-null and aligned, `ctx` and `image` must be live handles.
/// - If non-null, `format` must point to a valid NUL-terminated C string.
/// - If non-null and aligned, `out_data`, `out_len`, and `out_err` must be valid
///   for writes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libimg_encode_bytes(
    ctx: *const LibimgContext,
    image: *const LibimgImage,
    format: *const c_char,
    out_data: *mut *mut u8,
    out_len: *mut usize,
    out_err: *mut *mut c_char,
) -> LibimgStatus {
    // SAFETY: Caller guarantees `out_data` is writable when non-null and aligned.
    unsafe { clear_out(out_data, ptr::null_mut()) };
    // SAFETY: Caller guarantees `out_len` is writable when non-null and aligned.
    unsafe { clear_out(out_len, 0) };
    let body = || {
        // SAFETY: Caller guarantees `ctx` is live when non-null and aligned.
        let ctx = unsafe { borrow_ref(ctx, "ctx") }?;
        // SAFETY: Caller guarantees `image` is live when non-null and aligned.
        let image = unsafe { borrow_ref(image, "image") }?;
        // SAFETY: Caller guarantees `format` is a valid NUL-terminated C string when non-null.
        let format_str = unsafe { borrow_utf8_cstr(format, "format") }?;
        let out_data = require_out_ptr(out_data, "out_data")?;
        let out_len = require_out_ptr(out_len, "out_len")?;
        let encoded = ctx.inner.encode_bytes_as_id(&image.inner, format_str)?;
        // SAFETY: `out_data` and `out_len` are validated non-null, aligned, and writable.
        unsafe { write_owned_bytes(encoded, out_data, out_len) };
        Ok(())
    };
    // SAFETY: Caller guarantees `out_err` is writable when non-null and aligned.
    unsafe { ffi_guard(out_err, body) }
}

/// Encode `image` and write it to NUL-terminated UTF-8 `path`, inferring the
/// format from `path`'s extension.
///
/// Returns [`LibimgStatus::UnsupportedFeature`] on `wasm32`.
///
/// # Safety
/// - If non-null and aligned, `ctx` and `image` must be live handles.
/// - If non-null, `path` must point to a valid NUL-terminated C string.
/// - If non-null and aligned, `out_err` must be valid for writes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libimg_save(
    ctx: *const LibimgContext,
    image: *const LibimgImage,
    path: *const c_char,
    out_err: *mut *mut c_char,
) -> LibimgStatus {
    let body = || {
        // SAFETY: Caller guarantees `ctx` is live when non-null and aligned.
        let ctx = unsafe { borrow_ref(ctx, "ctx") }?;
        // SAFETY: Caller guarantees `image` is live when non-null and aligned.
        let image = unsafe { borrow_ref(image, "image") }?;
        // SAFETY: Caller guarantees `path` is a valid NUL-terminated C string when non-null.
        let path = unsafe { borrow_utf8_cstr(path, "path") }?;
        if path.is_empty() {
            return Err(FfiError::invalid_arg("argument `path` must not be empty"));
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            ctx.inner.save(&image.inner, path)?;
            Ok(())
        }
        #[cfg(target_arch = "wasm32")]
        {
            let _ = (ctx, image);
            Err(FfiError::new(
                LibimgStatus::UnsupportedFeature,
                "libimg_save is not supported on wasm32",
            ))
        }
    };
    // SAFETY: Caller guarantees `out_err` is writable when non-null and aligned.
    unsafe { ffi_guard(out_err, body) }
}

// ---- Multi-frame / multi-page sequences ----

/// Decode all frames or pages (`GIF`, `PNG`/`APNG`, `WebP`, `AVIF`/`avis`, or
/// multi-page `TIFF`) from `[data, data + len)` under `ctx`'s budget.
///
/// Free `*out_seq` with [`libimg_sequence_free`].
///
/// # Safety
/// - If non-null and aligned, `ctx` must be a live [`LibimgContext`] handle.
/// - If `data` is non-null and `0 < len <= min(isize::MAX, ctx.budget.max_bytes_read)`,
///   `[data, data + len)` must point to initialized readable bytes for this call.
/// - If non-null and aligned, `out_seq` and `out_err` must be valid for writes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libimg_decode_frames(
    ctx: *const LibimgContext,
    data: *const u8,
    len: usize,
    out_seq: *mut *mut LibimgSequence,
    out_err: *mut *mut c_char,
) -> LibimgStatus {
    // SAFETY: Caller guarantees `out_seq` is writable when non-null and aligned.
    unsafe { clear_out(out_seq, ptr::null_mut()) };
    let body = || {
        // SAFETY: Caller guarantees `ctx` is live when non-null and aligned.
        let ctx = unsafe { borrow_ref(ctx, "ctx") }?;
        let out_seq = require_out_ptr(out_seq, "out_seq")?;
        // SAFETY: Caller guarantees `[data, data + len)` is readable when in bounds.
        let src = unsafe { borrow_input_bytes(data, len, ctx.inner.budget(), "data") }?;
        let inner = ctx.inner.decode_frames(src)?;
        let handle = Box::into_raw(Box::new(LibimgSequence { inner }));
        // SAFETY: `out_seq` is validated non-null and aligned, and writable per caller.
        unsafe { ptr::write(out_seq, handle) };
        Ok(())
    };
    // SAFETY: Caller guarantees `out_err` is writable when non-null and aligned.
    unsafe { ffi_guard(out_err, body) }
}

/// Construct a new owned [`LibimgSequence`] by validating and cloning
/// `frames[0..frames_len)` under `ctx`'s [`ResourceBudget`].
///
/// Every frame pointer, enum tag, `reserved == 0`, specification, and
/// cumulative pixel byte count is validated before cloning any pixel buffer,
/// so mid-sequence errors perform no partial pixel clones and leak nothing.
/// Free `*out_seq` with [`libimg_sequence_free`].
///
/// # Safety
/// - If non-null and aligned, `ctx` must be a live [`LibimgContext`] handle.
/// - If non-null and aligned, `info` must point to an initialized [`LibimgSequenceInfo`].
/// - If `frames` is non-null, aligned, `0 < frames_len <= ctx.budget.max_frames`,
///   and `frames_len * size_of::<LibimgFrame>() <= isize::MAX`,
///   `[frames, frames + frames_len)` must point to initialized [`LibimgFrame`]
///   values whose non-null, aligned `image` pointers are live [`LibimgImage`]
///   handles for the duration of this call.
/// - If non-null and aligned, `out_seq` and `out_err` must be valid for writes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libimg_sequence_new(
    ctx: *const LibimgContext,
    info: *const LibimgSequenceInfo,
    frames: *const LibimgFrame,
    frames_len: usize,
    out_seq: *mut *mut LibimgSequence,
    out_err: *mut *mut c_char,
) -> LibimgStatus {
    // SAFETY: Caller guarantees `out_seq` is writable when non-null and aligned.
    unsafe { clear_out(out_seq, ptr::null_mut()) };
    let body = || {
        // SAFETY: Caller guarantees `ctx` is live when non-null and aligned.
        let ctx = unsafe { borrow_ref(ctx, "ctx") }?;
        // SAFETY: Caller guarantees `info` is initialized when non-null and aligned.
        let info = unsafe { borrow_ref(info, "info") }?;
        let out_seq = require_out_ptr(out_seq, "out_seq")?;
        let budget = ctx.inner.budget();
        // SAFETY: Caller guarantees `[frames, frames + frames_len)` is readable when in bounds.
        let raw_frames = unsafe { borrow_frames_slice(frames, frames_len, budget) }?;
        if info.width == 0 || info.height == 0 {
            return Err(FfiError::invalid_arg(
                "sequence canvas `width` and `height` must be greater than 0",
            ));
        }
        budget.check_dimensions(info.width, info.height)?;

        let mut cumulative = 0u64;
        for (idx, raw) in raw_frames.iter().enumerate() {
            // SAFETY: Caller guarantees each non-null, aligned `raw.image` is live for this call.
            let img = unsafe { borrow_ref(raw.image, "frames[i].image") }?;
            if raw.reserved != 0 {
                return Err(FfiError::invalid_arg(format!(
                    "frames[{idx}].reserved must be 0 (got {})",
                    raw.reserved
                )));
            }
            LibimgFrameDisposal::try_from(raw.disposal).map_err(|bad| {
                FfiError::invalid_arg(format!("frames[{idx}].disposal has invalid tag {bad}"))
            })?;
            LibimgFrameBlend::try_from(raw.blend).map_err(|bad| {
                FfiError::invalid_arg(format!("frames[{idx}].blend has invalid tag {bad}"))
            })?;
            budget.check_spec(&img.inner.spec)?;
            let expected = img.inner.spec.buffer_bytes()?;
            if img.inner.data.len() != expected {
                return Err(ImgError::malformed_bounds(
                    "sequence frame pixel buffer byte length mismatch",
                    None,
                    expected as u64,
                    img.inner.data.len() as u64,
                )
                .into());
            }
            cumulative = cumulative.checked_add(expected as u64).ok_or_else(|| {
                ImgError::overflow(
                    "sequence_new_cumulative_bytes",
                    Some(cumulative),
                    Some(expected as u64),
                )
            })?;
            budget.check_alloc_bytes(cumulative)?;
        }

        let mut owned = Vec::with_capacity(raw_frames.len());
        for (idx, raw) in raw_frames.iter().enumerate() {
            // SAFETY: Validated non-null and aligned above; live and unmutated for this call.
            let img = unsafe { borrow_ref(raw.image, "frames[i].image") }?;
            let disposal = LibimgFrameDisposal::try_from(raw.disposal).map_err(|bad| {
                FfiError::invalid_arg(format!("frames[{idx}].disposal has invalid tag {bad}"))
            })?;
            let blend = LibimgFrameBlend::try_from(raw.blend).map_err(|bad| {
                FfiError::invalid_arg(format!("frames[{idx}].blend has invalid tag {bad}"))
            })?;
            owned.push(
                ImageFrame::new(img.inner.clone())
                    .with_delay_ms(raw.delay_ms)
                    .with_disposal(FrameDisposal::from(disposal))
                    .with_blend(FrameBlend::from(blend))
                    .with_offset(raw.x_offset, raw.y_offset),
            );
        }

        let inner = ImageSequence::new(info.width, info.height, owned)?
            .with_loop_count(loop_count_from_u32(info.loop_count));
        let handle = Box::into_raw(Box::new(LibimgSequence { inner }));
        // SAFETY: `out_seq` is validated non-null and aligned, and writable per caller.
        unsafe { ptr::write(out_seq, handle) };
        Ok(())
    };
    // SAFETY: Caller guarantees `out_err` is writable when non-null and aligned.
    unsafe { ffi_guard(out_err, body) }
}

/// Encode a [`LibimgSequence`] into `format` (`"gif"`, `"png"`/`"apng"`,
/// `"webp"`, `"avif"`, or `"tiff"`/`"tif"`) under `ctx`'s [`ResourceBudget`],
/// returning an owned byte buffer via `*out_data` and `*out_len` (free with
/// [`libimg_bytes_free`]).
///
/// # Safety
/// - If non-null and aligned, `ctx` and `seq` must be live handles.
/// - If non-null, `format` must point to a valid NUL-terminated C string.
/// - If non-null and aligned, `out_data`, `out_len`, and `out_err` must be valid
///   for writes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libimg_encode_frames(
    ctx: *const LibimgContext,
    seq: *const LibimgSequence,
    format: *const c_char,
    out_data: *mut *mut u8,
    out_len: *mut usize,
    out_err: *mut *mut c_char,
) -> LibimgStatus {
    // SAFETY: Caller guarantees `out_data` is writable when non-null and aligned.
    unsafe { clear_out(out_data, ptr::null_mut()) };
    // SAFETY: Caller guarantees `out_len` is writable when non-null and aligned.
    unsafe { clear_out(out_len, 0) };
    let body = || {
        // SAFETY: Caller guarantees `ctx` is live when non-null and aligned.
        let ctx = unsafe { borrow_ref(ctx, "ctx") }?;
        // SAFETY: Caller guarantees `seq` is live when non-null and aligned.
        let seq = unsafe { borrow_ref(seq, "seq") }?;
        // SAFETY: Caller guarantees `format` is a valid NUL-terminated C string when non-null.
        let format_str = unsafe { borrow_utf8_cstr(format, "format") }?;
        let out_data = require_out_ptr(out_data, "out_data")?;
        let out_len = require_out_ptr(out_len, "out_len")?;
        let fmt = CodecFormat::from_id(format_str).ok_or_else(|| {
            ImgError::unsupported(format!("unsupported image format `{format_str}`"), None)
        })?;
        let encoded = ctx.inner.encode_frames(&seq.inner, fmt)?;
        // SAFETY: `out_data` and `out_len` are validated non-null, aligned, and writable.
        unsafe { write_owned_bytes(encoded, out_data, out_len) };
        Ok(())
    };
    // SAFETY: Caller guarantees `out_err` is writable when non-null and aligned.
    unsafe { ffi_guard(out_err, body) }
}

/// Read a field from a live `LibimgSequence` inside `catch_unwind`, returning
/// `fallback` if `seq` is null, misaligned, or on panic.
///
/// # Safety
/// If `seq` is non-null and aligned, it must be a live [`LibimgSequence`] handle.
unsafe fn with_sequence<T: Copy, F>(seq: *const LibimgSequence, fallback: T, f: F) -> T
where
    F: FnOnce(&ImageSequence) -> T,
{
    ffi_guard_value(fallback, || {
        if seq.is_null() || !seq.is_aligned() {
            return fallback;
        }
        // SAFETY: `seq` is non-null and aligned; caller guarantees it is a live handle.
        let s = unsafe { &*seq };
        f(&s.inner)
    })
}

/// Return logical canvas width in pixels, or `0` if `seq` is null or misaligned.
///
/// # Safety
/// If non-null and aligned, `seq` must be a live [`LibimgSequence`] handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libimg_sequence_width(seq: *const LibimgSequence) -> u32 {
    // SAFETY: Caller guarantees `seq` is live when non-null and aligned.
    unsafe { with_sequence(seq, 0, |s| s.width) }
}

/// Return logical canvas height in pixels, or `0` if `seq` is null or misaligned.
///
/// # Safety
/// If non-null and aligned, `seq` must be a live [`LibimgSequence`] handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libimg_sequence_height(seq: *const LibimgSequence) -> u32 {
    // SAFETY: Caller guarantees `seq` is live when non-null and aligned.
    unsafe { with_sequence(seq, 0, |s| s.height) }
}

/// Return playback loop count (`0` / [`LIBIMG_LOOP_INFINITE`] for infinite,
/// `>= 1` for finite play count), or `0` if `seq` is null or misaligned.
///
/// # Safety
/// If non-null and aligned, `seq` must be a live [`LibimgSequence`] handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libimg_sequence_loop_count(seq: *const LibimgSequence) -> u32 {
    // SAFETY: Caller guarantees `seq` is live when non-null and aligned.
    unsafe { with_sequence(seq, 0, |s| loop_count_to_u32(s.loop_count)) }
}

/// Return the number of frames or pages in `seq`, or `0` if `seq` is null or misaligned.
///
/// # Safety
/// If non-null and aligned, `seq` must be a live [`LibimgSequence`] handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libimg_sequence_len(seq: *const LibimgSequence) -> usize {
    // SAFETY: Caller guarantees `seq` is live when non-null and aligned.
    unsafe { with_sequence(seq, 0, ImageSequence::len) }
}

/// Populate `*out_frame` with frame `index` of `seq`.
///
/// `out_frame->image` is a borrowed pointer valid until
/// [`libimg_sequence_free`] is called on `seq`; do **not** pass it to
/// [`libimg_image_free`]. Returns [`LibimgStatus::InvalidArg`] if
/// `index >= libimg_sequence_len(seq)`.
///
/// # Safety
/// - If non-null and aligned, `seq` must be a live [`LibimgSequence`] handle.
/// - If non-null and aligned, `out_frame` and `out_err` must be valid for writes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libimg_sequence_frame(
    seq: *const LibimgSequence,
    index: usize,
    out_frame: *mut LibimgFrame,
    out_err: *mut *mut c_char,
) -> LibimgStatus {
    // SAFETY: Caller guarantees `out_frame` is writable when non-null and aligned.
    unsafe { clear_out(out_frame, LibimgFrame::default()) };
    let body = || {
        // SAFETY: Caller guarantees `seq` is live when non-null and aligned.
        let seq = unsafe { borrow_ref(seq, "seq") }?;
        let out_frame = require_out_ptr(out_frame, "out_frame")?;
        let frame = seq.inner.frames.get(index).ok_or_else(|| {
            FfiError::invalid_arg(format!(
                "frame index {index} out of bounds (len {})",
                seq.inner.frames.len()
            ))
        })?;
        // `LibimgImage` is `#[repr(transparent)]` over `DecodedImage`, so this
        // borrowed pointer shares exact layout, alignment, and lifetime with `seq`.
        let desc = LibimgFrame {
            image: ptr::from_ref(&frame.image).cast::<LibimgImage>(),
            delay_ms: frame.delay_ms,
            disposal: LibimgFrameDisposal::from(frame.disposal) as u32,
            blend: LibimgFrameBlend::from(frame.blend) as u32,
            x_offset: frame.x_offset,
            y_offset: frame.y_offset,
            reserved: 0,
        };
        // SAFETY: `out_frame` is validated non-null and aligned, and writable per caller.
        unsafe { ptr::write(out_frame, desc) };
        Ok(())
    };
    // SAFETY: Caller guarantees `out_err` is writable when non-null and aligned.
    unsafe { ffi_guard(out_err, body) }
}

// ---- Image inspection ----

/// Read a field from a live `LibimgImage` inside `catch_unwind`, returning
/// `fallback` if `image` is null, misaligned, or on panic.
///
/// # Safety
/// If `image` is non-null and aligned, it must be a live [`LibimgImage`] handle.
unsafe fn with_image<T: Copy, F>(image: *const LibimgImage, fallback: T, f: F) -> T
where
    F: FnOnce(&libimg::DecodedImage) -> T,
{
    ffi_guard_value(fallback, || {
        if image.is_null() || !image.is_aligned() {
            return fallback;
        }
        // SAFETY: `image` is non-null and aligned; caller guarantees it is a live handle.
        let img = unsafe { &*image };
        f(&img.inner)
    })
}

/// Return image width in pixels, or `0` if `image` is null or misaligned.
///
/// # Safety
/// If non-null and aligned, `image` must be a live [`LibimgImage`] handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libimg_image_width(image: *const LibimgImage) -> u32 {
    // SAFETY: Caller guarantees `image` is live when non-null and aligned.
    unsafe { with_image(image, 0, libimg::DecodedImage::width) }
}

/// Return image height in pixels, or `0` if `image` is null or misaligned.
///
/// # Safety
/// If non-null and aligned, `image` must be a live [`LibimgImage`] handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libimg_image_height(image: *const LibimgImage) -> u32 {
    // SAFETY: Caller guarantees `image` is live when non-null and aligned.
    unsafe { with_image(image, 0, libimg::DecodedImage::height) }
}

/// Return channel count per pixel, or `0` if `image` is null or misaligned.
///
/// # Safety
/// If non-null and aligned, `image` must be a live [`LibimgImage`] handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libimg_image_channels(image: *const LibimgImage) -> u32 {
    // SAFETY: Caller guarantees `image` is live when non-null and aligned.
    unsafe {
        with_image(image, 0, |img| {
            u32::from(img.channel_layout().channel_count())
        })
    }
}

/// Return per-channel sample type, or [`LibimgSampleType::Unknown`] if `image`
/// is null or misaligned.
///
/// # Safety
/// If non-null and aligned, `image` must be a live [`LibimgImage`] handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libimg_image_sample_type(image: *const LibimgImage) -> LibimgSampleType {
    // SAFETY: Caller guarantees `image` is live when non-null and aligned.
    unsafe {
        with_image(image, LibimgSampleType::Unknown, |img| {
            LibimgSampleType::from(img.sample_type())
        })
    }
}

/// Return per-sample bit depth (`1..=32`), or `0` if `image` is null or misaligned.
///
/// # Safety
/// If non-null and aligned, `image` must be a live [`LibimgImage`] handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libimg_image_bit_depth(image: *const LibimgImage) -> u8 {
    // SAFETY: Caller guarantees `image` is live when non-null and aligned.
    unsafe { with_image(image, 0, |img| img.bit_depth().bits()) }
}

/// Return a borrowed pointer to raw native-endian pixel bytes, or null if
/// `image` is null, misaligned, or empty.
///
/// Valid until [`libimg_image_free`] is called on `image`. Do **not** free this pointer.
///
/// # Safety
/// If non-null and aligned, `image` must be a live [`LibimgImage`] handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libimg_image_data(image: *const LibimgImage) -> *const u8 {
    // SAFETY: Caller guarantees `image` is live when non-null and aligned.
    unsafe {
        with_image(image, ptr::null(), |img| {
            let bytes = img.as_bytes();
            if bytes.is_empty() {
                ptr::null()
            } else {
                bytes.as_ptr()
            }
        })
    }
}

/// Return the byte length of [`libimg_image_data`], or `0` if `image` is null or misaligned.
///
/// # Safety
/// If non-null and aligned, `image` must be a live [`LibimgImage`] handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libimg_image_len(image: *const LibimgImage) -> usize {
    // SAFETY: Caller guarantees `image` is live when non-null and aligned.
    unsafe { with_image(image, 0, |img| img.as_bytes().len()) }
}

/// Return a borrowed pointer to an optional non-empty metadata slice owned by
/// `image`, writing its length to `*out_len` when non-null and aligned.
///
/// # Safety
/// - If non-null and aligned, `image` must be a live [`LibimgImage`] handle.
/// - If non-null and aligned, `out_len` must be valid for writes of `usize`.
unsafe fn with_image_blob<F>(image: *const LibimgImage, out_len: *mut usize, select: F) -> *const u8
where
    F: FnOnce(&libimg::DecodedImage) -> Option<&[u8]>,
{
    // SAFETY: Caller guarantees `out_len` is writable when non-null and aligned.
    unsafe { clear_out(out_len, 0) };
    if !out_len.is_null() && !out_len.is_aligned() {
        return ptr::null();
    }
    // SAFETY: Caller guarantees `image` is live when non-null and aligned.
    unsafe {
        with_image(image, ptr::null(), |img| match select(img) {
            Some(bytes) if !bytes.is_empty() => {
                if !out_len.is_null() {
                    ptr::write(out_len, bytes.len());
                }
                bytes.as_ptr()
            }
            _ => ptr::null(),
        })
    }
}

/// Return a borrowed pointer to the embedded ICC profile bytes, or null if
/// `image` is null/misaligned, `out_len` is misaligned, or no non-empty ICC
/// profile is attached.
///
/// When `out_len` is non-null and aligned, writes the byte length (or `0` when
/// returning null). Valid until [`libimg_image_free`] is called on `image`.
/// Do **not** free this pointer.
///
/// # Safety
/// - If non-null and aligned, `image` must be a live [`LibimgImage`] handle.
/// - If non-null and aligned, `out_len` must be valid for writes of `usize`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libimg_image_icc_profile(
    image: *const LibimgImage,
    out_len: *mut usize,
) -> *const u8 {
    // SAFETY: Caller guarantees `image` and `out_len` validity when non-null and aligned.
    unsafe {
        with_image_blob(image, out_len, |img| {
            img.spec().color.icc_profile.as_deref()
        })
    }
}

/// Return a borrowed pointer to the raw TIFF-headered EXIF metadata bytes, or
/// null if `image` is null/misaligned, `out_len` is misaligned, or no non-empty
/// EXIF payload is attached.
///
/// When `out_len` is non-null and aligned, writes the byte length (or `0` when
/// returning null). Valid until [`libimg_image_free`] is called on `image`.
/// Do **not** free this pointer.
///
/// # Safety
/// - If non-null and aligned, `image` must be a live [`LibimgImage`] handle.
/// - If non-null and aligned, `out_len` must be valid for writes of `usize`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libimg_image_exif(
    image: *const LibimgImage,
    out_len: *mut usize,
) -> *const u8 {
    // SAFETY: Caller guarantees `image` and `out_len` validity when non-null and aligned.
    unsafe { with_image_blob(image, out_len, libimg::DecodedImage::exif) }
}

/// Return EXIF display orientation (`1..=8`), or `0` if absent or `image` is
/// null or misaligned.
///
/// # Safety
/// If non-null and aligned, `image` must be a live [`LibimgImage`] handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libimg_image_orientation(image: *const LibimgImage) -> u8 {
    // SAFETY: Caller guarantees `image` is live when non-null and aligned.
    unsafe {
        with_image(image, 0, |img| {
            img.orientation().map_or(0, |o| o.to_exif() as u8)
        })
    }
}

/// Return `1` if `image` signals or carries an ISO/TS 21496-1 or UltraHDR gain
/// map, else `0` (including when `image` is null or misaligned).
///
/// # Safety
/// If non-null and aligned, `image` must be a live [`LibimgImage`] handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libimg_image_has_gain_map(image: *const LibimgImage) -> u8 {
    // SAFETY: Caller guarantees `image` is live when non-null and aligned.
    unsafe {
        with_image(image, 0, |img| {
            u8::from(img.spec().has_gain_map || img.gain_map().is_some())
        })
    }
}

/// Populate `*out_color` with `image`'s color-space metadata.
///
/// # Safety
/// - If non-null and aligned, `image` must be a live [`LibimgImage`] handle.
/// - If non-null and aligned, `out_color` and `out_err` must be valid for writes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libimg_image_color_space(
    image: *const LibimgImage,
    out_color: *mut LibimgColorSpace,
    out_err: *mut *mut c_char,
) -> LibimgStatus {
    // SAFETY: Caller guarantees `out_color` is writable when non-null and aligned.
    unsafe { clear_out(out_color, LibimgColorSpace::default()) };
    let body = || {
        // SAFETY: Caller guarantees `image` is live when non-null and aligned.
        let image = unsafe { borrow_ref(image, "image") }?;
        let out_color = require_out_ptr(out_color, "out_color")?;
        let color = LibimgColorSpace::from(&image.inner.spec().color);
        // SAFETY: `out_color` is validated non-null and aligned, and writable per caller.
        unsafe { ptr::write(out_color, color) };
        Ok(())
    };
    // SAFETY: Caller guarantees `out_err` is writable when non-null and aligned.
    unsafe { ffi_guard(out_err, body) }
}

// ---- Pipeline execution & color conversion ----

/// Apply `ops[0..ops_len)` to `image` via [`libimg::Pipeline`] under `ctx`'s
/// [`ResourceBudget`].
///
/// When `ops_len == 0`, `ops` may be null or non-null and a validated clone of
/// `image` is returned.
///
/// # Safety
/// - If non-null and aligned, `ctx` and `image` must be live handles.
/// - When `ops_len > 0`, `ops` is non-null, aligned, and
///   `ops_len * size_of::<LibimgOp>() <= isize::MAX`, `[ops, ops + ops_len)`
///   must point to `ops_len` [`LibimgOp`] values whose `kind`, `border`, and
///   active `params` union member are initialized for the duration of this call.
/// - If non-null and aligned, `out_image` and `out_err` must be valid for writes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libimg_apply_ops(
    ctx: *const LibimgContext,
    image: *const LibimgImage,
    ops: *const LibimgOp,
    ops_len: usize,
    out_image: *mut *mut LibimgImage,
    out_err: *mut *mut c_char,
) -> LibimgStatus {
    // SAFETY: Caller guarantees `out_image` is writable when non-null and aligned.
    unsafe { clear_out(out_image, ptr::null_mut()) };
    let body = || {
        // SAFETY: Caller guarantees `ctx` is live when non-null and aligned.
        let ctx = unsafe { borrow_ref(ctx, "ctx") }?;
        // SAFETY: Caller guarantees `image` is live when non-null and aligned.
        let image = unsafe { borrow_ref(image, "image") }?;
        let out_image = require_out_ptr(out_image, "out_image")?;
        // SAFETY: Caller guarantees `ops[0..ops_len)` is initialized when non-empty and in bounds.
        let ops_slice = unsafe { borrow_optional_slice(ops, ops_len, "ops") }?;

        let mut pipeline = ctx.inner.pipeline(&image.inner);
        for (index, op) in ops_slice.iter().enumerate() {
            // SAFETY: Caller guarantees the active `params` union member for `op.kind` is initialized.
            pipeline = unsafe { append_op(pipeline, op, index) }?;
        }
        let inner = pipeline.run()?;
        let handle = Box::into_raw(Box::new(LibimgImage { inner }));
        // SAFETY: `out_image` is validated non-null and aligned, and writable per caller.
        unsafe { ptr::write(out_image, handle) };
        Ok(())
    };
    // SAFETY: Caller guarantees `out_err` is writable when non-null and aligned.
    unsafe { ffi_guard(out_err, body) }
}

/// Convert `image` into standard sRGB via [`libimg::Pipeline::convert_to_srgb`]
/// under `ctx`'s [`ResourceBudget`].
///
/// # Safety
/// - If non-null and aligned, `ctx` and `image` must be live handles.
/// - If non-null and aligned, `out_image` and `out_err` must be valid for writes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libimg_image_convert_to_srgb(
    ctx: *const LibimgContext,
    image: *const LibimgImage,
    out_image: *mut *mut LibimgImage,
    out_err: *mut *mut c_char,
) -> LibimgStatus {
    // SAFETY: Caller guarantees `out_image` is writable when non-null and aligned.
    unsafe { clear_out(out_image, ptr::null_mut()) };
    let body = || {
        // SAFETY: Caller guarantees `ctx` is live when non-null and aligned.
        let ctx = unsafe { borrow_ref(ctx, "ctx") }?;
        // SAFETY: Caller guarantees `image` is live when non-null and aligned.
        let image = unsafe { borrow_ref(image, "image") }?;
        let out_image = require_out_ptr(out_image, "out_image")?;
        let inner = ctx.inner.pipeline(&image.inner).convert_to_srgb().run()?;
        let handle = Box::into_raw(Box::new(LibimgImage { inner }));
        // SAFETY: `out_image` is validated non-null and aligned, and writable per caller.
        unsafe { ptr::write(out_image, handle) };
        Ok(())
    };
    // SAFETY: Caller guarantees `out_err` is writable when non-null and aligned.
    unsafe { ffi_guard(out_err, body) }
}

/// Convert `image` into the destination ICC profile `[icc_data, icc_data + icc_len)`
/// via [`libimg::Pipeline::convert_icc`] under `ctx`'s [`ResourceBudget`].
///
/// # Safety
/// - If non-null and aligned, `ctx` and `image` must be live handles.
/// - If `icc_data` is non-null and `0 < icc_len <= min(isize::MAX,
///   max_metadata_bytes, max_live_bytes, max_total_bytes, max_bytes_read)`,
///   `[icc_data, icc_data + icc_len)` must point to initialized readable bytes
///   for this call.
/// - If non-null and aligned, `out_image` and `out_err` must be valid for writes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libimg_image_convert_icc(
    ctx: *const LibimgContext,
    image: *const LibimgImage,
    icc_data: *const u8,
    icc_len: usize,
    out_image: *mut *mut LibimgImage,
    out_err: *mut *mut c_char,
) -> LibimgStatus {
    // SAFETY: Caller guarantees `out_image` is writable when non-null and aligned.
    unsafe { clear_out(out_image, ptr::null_mut()) };
    let body = || {
        // SAFETY: Caller guarantees `ctx` is live when non-null and aligned.
        let ctx = unsafe { borrow_ref(ctx, "ctx") }?;
        // SAFETY: Caller guarantees `image` is live when non-null and aligned.
        let image = unsafe { borrow_ref(image, "image") }?;
        let out_image = require_out_ptr(out_image, "out_image")?;
        // SAFETY: Caller guarantees `[icc_data, icc_data + icc_len)` is readable when in bounds.
        let icc =
            unsafe { borrow_metadata_bytes(icc_data, icc_len, ctx.inner.budget(), "icc_data") }?;
        let inner = ctx.inner.pipeline(&image.inner).convert_icc(icc).run()?;
        let handle = Box::into_raw(Box::new(LibimgImage { inner }));
        // SAFETY: `out_image` is validated non-null and aligned, and writable per caller.
        unsafe { ptr::write(out_image, handle) };
        Ok(())
    };
    // SAFETY: Caller guarantees `out_err` is writable when non-null and aligned.
    unsafe { ffi_guard(out_err, body) }
}

/// Apply `image`'s EXIF display orientation (`1..=8`) via
/// [`libimg::Pipeline::auto_orient`] under `ctx`'s [`ResourceBudget`].
///
/// # Safety
/// - If non-null and aligned, `ctx` and `image` must be live handles.
/// - If non-null and aligned, `out_image` and `out_err` must be valid for writes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libimg_image_auto_orient(
    ctx: *const LibimgContext,
    image: *const LibimgImage,
    out_image: *mut *mut LibimgImage,
    out_err: *mut *mut c_char,
) -> LibimgStatus {
    // SAFETY: Caller guarantees `out_image` is writable when non-null and aligned.
    unsafe { clear_out(out_image, ptr::null_mut()) };
    let body = || {
        // SAFETY: Caller guarantees `ctx` is live when non-null and aligned.
        let ctx = unsafe { borrow_ref(ctx, "ctx") }?;
        // SAFETY: Caller guarantees `image` is live when non-null and aligned.
        let image = unsafe { borrow_ref(image, "image") }?;
        let out_image = require_out_ptr(out_image, "out_image")?;
        let inner = ctx.inner.pipeline(&image.inner).auto_orient().run()?;
        let handle = Box::into_raw(Box::new(LibimgImage { inner }));
        // SAFETY: `out_image` is validated non-null and aligned, and writable per caller.
        unsafe { ptr::write(out_image, handle) };
        Ok(())
    };
    // SAFETY: Caller guarantees `out_err` is writable when non-null and aligned.
    unsafe { ffi_guard(out_err, body) }
}

// ---- Deallocation ----

/// Free a string returned by [`libimg_supported_formats`] or `out_err`.
///
/// Passing null is a safe no-op.
///
/// # Safety
/// If non-null, `s` must have been returned by this library via `out_err` or
/// [`libimg_supported_formats`], must not have been freed previously, and must
/// not have had its length or NUL terminator altered.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libimg_string_free(s: *mut c_char) {
    ffi_guard_value((), || {
        if !s.is_null() {
            // SAFETY: `s` is non-null and was created by `CString::into_raw` per caller contract.
            drop(unsafe { CString::from_raw(s) });
        }
    });
}

/// Free a byte buffer returned by [`libimg_encode_bytes`] or
/// [`libimg_encode_frames`].
///
/// Passing null is a safe no-op.
///
/// # Safety
/// If non-null, `data` must have been returned by [`libimg_encode_bytes`] or
/// [`libimg_encode_frames`] with the exact matching `len`, and must not have
/// been freed previously.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libimg_bytes_free(data: *mut u8, len: usize) {
    ffi_guard_value((), || {
        if data.is_null() || len == 0 || len > isize::MAX as usize {
            return;
        }
        let slice_ptr = ptr::slice_from_raw_parts_mut(data, len);
        // SAFETY: `data` is non-null with `0 < len <= isize::MAX` and originated from
        // `Box::<[u8]>::into_raw` with the exact length `len` per caller contract.
        drop(unsafe { Box::from_raw(slice_ptr) });
    });
}

/// Free an image handle returned by [`libimg_open`], [`libimg_decode_bytes`],
/// [`libimg_decode_bytes_as`], or [`libimg_apply_ops`].
///
/// Passing null is a safe no-op.
///
/// # Safety
/// If non-null, `image` must be a uniquely owned handle returned by this library
/// that has not been freed previously and is not concurrently accessed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libimg_image_free(image: *mut LibimgImage) {
    ffi_guard_value((), || {
        if !image.is_null() && image.is_aligned() {
            // SAFETY: `image` is non-null, aligned, and uniquely owned from `Box::into_raw`.
            drop(unsafe { Box::from_raw(image) });
        }
    });
}

/// Free a sequence handle returned by [`libimg_decode_frames`] or
/// [`libimg_sequence_new`].
///
/// Passing null is a safe no-op. Invalidates all borrowed
/// [`LibimgFrame::image`] pointers previously returned by
/// [`libimg_sequence_frame`] for `seq`.
///
/// # Safety
/// If non-null, `seq` must be a uniquely owned handle returned by this library
/// that has not been freed previously and is not concurrently accessed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libimg_sequence_free(seq: *mut LibimgSequence) {
    ffi_guard_value((), || {
        if !seq.is_null() && seq.is_aligned() {
            // SAFETY: `seq` is non-null, aligned, and uniquely owned from `Box::into_raw`.
            drop(unsafe { Box::from_raw(seq) });
        }
    });
}

/// Free a context handle returned by [`libimg_context_new`] or [`libimg_context_default`].
///
/// Passing null is a safe no-op.
///
/// # Safety
/// If non-null, `ctx` must be a uniquely owned handle returned by this library
/// that has not been freed previously and is not concurrently accessed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libimg_context_free(ctx: *mut LibimgContext) {
    ffi_guard_value((), || {
        if !ctx.is_null() && ctx.is_aligned() {
            // SAFETY: `ctx` is non-null, aligned, and uniquely owned from `Box::into_raw`.
            drop(unsafe { Box::from_raw(ctx) });
        }
    });
}
