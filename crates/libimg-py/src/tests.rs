use std::ffi::{CStr, c_char, c_int};
use std::mem::MaybeUninit;
use std::ptr;
use std::slice;
use std::sync::Arc;

use ::libimg::core::IoErrorKind;
use ::libimg::{
    BitDepth, BudgetKind, CfaPattern, ChannelLayout, DecodeCapabilities, DecodedImage, ImageSpec,
    ImgError, PixelFormat, ResourceBudget, SampleType,
};
use pyo3::exceptions::{
    PyBufferError, PyFileNotFoundError, PyInterruptedError, PyMemoryError, PyNotImplementedError,
    PyOSError, PyOverflowError, PyPermissionError, PyRuntimeError, PyTimeoutError, PyTypeError,
    PyValueError,
};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyBytes, PyMemoryView};

use crate::PyImage;
use crate::buffer::{
    compute_buffer_layout, fill_image_buffer, release_image_buffer, sample_type_format,
};
use crate::convert::{extract_input_bytes, img_err_to_py};

fn with_py<R>(f: impl FnOnce(Python<'_>) -> R) -> R {
    Python::initialize();
    Python::attach(f)
}

fn make_image(width: u32, height: u32, format: PixelFormat, fill: u8) -> DecodedImage {
    let spec = ImageSpec::new(width, height, format).expect("valid spec");
    let len = spec.buffer_bytes().expect("buffer bytes");
    DecodedImage::new(spec, DecodeCapabilities::default(), vec![fill; len]).expect("valid image")
}

#[test]
fn compute_buffer_layout_covers_all_sample_types_and_f_contiguity() {
    let cases = [
        (4, 3, PixelFormat::GRAY8, [3, 4, 1], [4, 1, 1], 1, b'B'),
        (4, 3, PixelFormat::RGB8, [3, 4, 3], [12, 3, 1], 1, b'B'),
        (4, 3, PixelFormat::RGBA8, [3, 4, 4], [16, 4, 1], 1, b'B'),
        (4, 3, PixelFormat::GRAY16, [3, 4, 1], [8, 2, 2], 2, b'H'),
        (4, 3, PixelFormat::RGBA16, [3, 4, 4], [32, 8, 2], 2, b'H'),
        (4, 3, PixelFormat::RGBA_F16, [3, 4, 4], [32, 8, 2], 2, b'e'),
        (4, 3, PixelFormat::RGBA_F32, [3, 4, 4], [64, 16, 4], 4, b'f'),
        (
            5,
            2,
            PixelFormat::new(
                ChannelLayout::Cfa {
                    pattern: CfaPattern::Rggb,
                },
                SampleType::U16,
                BitDepth::B12,
                false,
            )
            .expect("cfa"),
            [2, 5, 1],
            [10, 2, 2],
            2,
            b'H',
        ),
        (
            3,
            2,
            PixelFormat::new(
                ChannelLayout::custom(5).expect("custom"),
                SampleType::U8,
                BitDepth::B8,
                false,
            )
            .expect("custom fmt"),
            [2, 3, 5],
            [15, 5, 1],
            1,
            b'B',
        ),
    ];

    for (w, h, fmt, shape, strides, itemsize, code) in cases {
        let img = make_image(w, h, fmt, 0x42);
        let layout = compute_buffer_layout(&img).expect("layout");
        assert_eq!(layout.shape, shape);
        assert_eq!(layout.strides, strides);
        assert_eq!(layout.itemsize, itemsize);
        assert_eq!(layout.len, shape[0] * strides[0]);
        assert_eq!(layout.format, [code as c_char, 0]);
        assert_eq!(sample_type_format(fmt.sample_type), [code as c_char, 0]);
        assert!(!layout.is_f_contiguous());
    }

    for (w, h, fmt, expected_f) in [
        (1, 1, PixelFormat::GRAY8, true),
        (1, 1, PixelFormat::RGBA8, true),
        (5, 1, PixelFormat::GRAY8, true),
        (1, 5, PixelFormat::GRAY8, true),
        (2, 1, PixelFormat::RGB8, false),
        (1, 2, PixelFormat::RGB8, false),
        (2, 2, PixelFormat::GRAY8, false),
    ] {
        let layout = compute_buffer_layout(&make_image(w, h, fmt, 0)).expect("layout");
        assert_eq!(layout.is_f_contiguous(), expected_f, "{w}x{h} {fmt:?}");
    }
}

#[test]
fn compute_buffer_layout_rejects_planar_multiframe_empty_invalid_and_overflow() {
    let planar_fmt =
        PixelFormat::new(ChannelLayout::Rgb, SampleType::U8, BitDepth::B8, true).expect("planar");
    let planar = make_image(4, 3, planar_fmt, 1);
    assert!(
        compute_buffer_layout(&planar)
            .unwrap_err()
            .contains("planar")
    );

    let mut multi = make_image(4, 3, PixelFormat::RGBA8, 1);
    multi.spec.frame_count = 2;
    assert!(
        compute_buffer_layout(&multi)
            .unwrap_err()
            .contains("frame_count=2")
    );

    let mut zero_frame = make_image(4, 3, PixelFormat::RGBA8, 1);
    zero_frame.spec.frame_count = 0;
    assert!(
        compute_buffer_layout(&zero_frame)
            .unwrap_err()
            .contains("frame_count=0")
    );

    let mut zero_w = make_image(2, 2, PixelFormat::RGBA8, 1);
    zero_w.spec.width = 0;
    assert!(
        compute_buffer_layout(&zero_w)
            .unwrap_err()
            .contains("empty")
    );

    let mut zero_h = make_image(2, 2, PixelFormat::RGBA8, 1);
    zero_h.spec.height = 0;
    assert!(
        compute_buffer_layout(&zero_h)
            .unwrap_err()
            .contains("empty")
    );

    let mut empty_data = make_image(2, 2, PixelFormat::RGBA8, 1);
    empty_data.data.clear();
    assert!(
        compute_buffer_layout(&empty_data)
            .unwrap_err()
            .contains("empty")
    );

    let mut short_data = make_image(2, 2, PixelFormat::RGBA8, 1);
    short_data.data.pop();
    assert!(
        compute_buffer_layout(&short_data)
            .unwrap_err()
            .contains("mismatch")
    );

    let mut long_data = make_image(2, 2, PixelFormat::RGBA8, 1);
    long_data.data.push(0);
    assert!(
        compute_buffer_layout(&long_data)
            .unwrap_err()
            .contains("mismatch")
    );

    let mut zero_ch = make_image(2, 2, PixelFormat::RGBA8, 1);
    zero_ch.spec.format.layout = ChannelLayout::Custom { channels: 0 };
    assert!(compute_buffer_layout(&zero_ch).is_err());

    let mut bad_depth = make_image(2, 2, PixelFormat::RGBA8, 1);
    bad_depth.spec.format.bit_depth = BitDepth::B16;
    assert!(compute_buffer_layout(&bad_depth).is_err());

    let mut huge = make_image(1, 1, PixelFormat::RGBA_F32, 1);
    huge.spec.width = u32::MAX;
    huge.spec.height = u32::MAX;
    assert!(
        compute_buffer_layout(&huge)
            .unwrap_err()
            .contains("overflows")
    );
}

#[test]
fn embedded_memoryview_f16_and_all_sample_types_zero_copy() {
    with_py(|py| {
        // 2x1 RGBA_F16: exact IEEE 754 binary16 values [1.0, -2.5, 0.5, 0.0, 3.25, -0.25, 2.0, 1.5]
        let f16_bits: [u16; 8] = [
            0x3c00, 0xc100, 0x3800, 0x0000, 0x4280, 0xb400, 0x4000, 0x3e00,
        ];
        let f16_bytes: Vec<u8> = f16_bits.iter().flat_map(|b| b.to_ne_bytes()).collect();
        let f16_img = DecodedImage::new(
            ImageSpec::new(2, 1, PixelFormat::RGBA_F16).expect("spec"),
            DecodeCapabilities::default(),
            f16_bytes.clone(),
        )
        .expect("f16 img");
        let py_f16 = Bound::new(py, PyImage::from_decoded(f16_img)).expect("py f16");
        assert_eq!(py_f16.get().sample_type(), "f16");
        assert_eq!(py_f16.get().bit_depth(), 16);

        let mv = PyMemoryView::from(&py_f16).expect("memoryview f16");
        assert_eq!(
            mv.getattr("format").unwrap().extract::<String>().unwrap(),
            "e"
        );
        assert_eq!(
            mv.getattr("itemsize").unwrap().extract::<usize>().unwrap(),
            2
        );
        assert_eq!(mv.getattr("ndim").unwrap().extract::<usize>().unwrap(), 3);
        assert_eq!(
            mv.getattr("shape")
                .unwrap()
                .extract::<(isize, isize, isize)>()
                .unwrap(),
            (1, 2, 4)
        );
        assert_eq!(
            mv.getattr("strides")
                .unwrap()
                .extract::<(isize, isize, isize)>()
                .unwrap(),
            (16, 8, 2)
        );
        assert!(mv.getattr("readonly").unwrap().extract::<bool>().unwrap());
        assert!(
            mv.getattr("c_contiguous")
                .unwrap()
                .extract::<bool>()
                .unwrap()
        );
        assert_eq!(
            mv.call_method0("tobytes")
                .unwrap()
                .extract::<Vec<u8>>()
                .unwrap(),
            f16_bytes
        );
        let values: Vec<Vec<Vec<f64>>> = mv.call_method0("tolist").unwrap().extract().unwrap();
        assert_eq!(
            values,
            vec![vec![vec![1.0, -2.5, 0.5, 0.0], vec![3.25, -0.25, 2.0, 1.5],]]
        );
        mv.call_method0("release").unwrap();

        // Verify exact zero-copy pointer identity and format codes across U8/U16/F16/F32.
        for (fmt, expected_fmt, expected_itemsize) in [
            (PixelFormat::RGBA8, "B", 1isize),
            (PixelFormat::RGBA16, "H", 2isize),
            (PixelFormat::RGBA_F16, "e", 2isize),
            (PixelFormat::RGBA_F32, "f", 4isize),
        ] {
            let py_img =
                Bound::new(py, PyImage::from_decoded(make_image(3, 2, fmt, 7))).expect("py img");
            let expected_ptr = py_img.get().inner.as_bytes().as_ptr();
            let mut raw = MaybeUninit::<ffi::Py_buffer>::uninit();
            // SAFETY: `py_img.as_ptr()` is a live Python object while attached
            // to `py`, and `raw.as_mut_ptr()` points to writable `Py_buffer` storage.
            let rc = unsafe {
                ffi::PyObject_GetBuffer(py_img.as_ptr(), raw.as_mut_ptr(), ffi::PyBUF_FULL_RO)
            };
            assert_eq!(rc, 0, "PyObject_GetBuffer failed for {fmt:?}");
            // SAFETY: `PyObject_GetBuffer` succeeded (`rc == 0`), initializing `raw`.
            let mut view = unsafe { raw.assume_init() };
            assert_eq!(view.buf.cast_const().cast::<u8>(), expected_ptr);
            assert_eq!(view.itemsize, expected_itemsize);
            assert_eq!(view.readonly, 1);
            assert_eq!(view.ndim, 3);
            assert!(view.suboffsets.is_null());
            // SAFETY: `view.format` is a non-null NUL-terminated string owned by
            // `BufferExport` until `PyBuffer_Release`.
            let actual_fmt = unsafe { CStr::from_ptr(view.format) }.to_str().unwrap();
            assert_eq!(actual_fmt, expected_fmt);
            // SAFETY: `view` was initialized by `PyObject_GetBuffer` above and
            // is released exactly once here.
            unsafe { ffi::PyBuffer_Release(&mut view) };
            assert!(view.obj.is_null());
            assert!(view.internal.is_null());
            assert!(view.buf.is_null());
            assert!(view.format.is_null());
            assert!(view.shape.is_null());
            assert!(view.strides.is_null());
        }
    });
}

#[test]
fn embedded_buffer_flags_lifetime_arc_unpin_and_error_paths() {
    with_py(|py| {
        let py_img = Bound::new(
            py,
            PyImage::from_decoded(make_image(3, 2, PixelFormat::RGBA_F16, 0x11)),
        )
        .expect("py img");
        let weak = Arc::downgrade(&py_img.get().inner);
        assert_eq!(weak.strong_count(), 1);

        let check_flags = |flags: c_int,
                           expect_ndim: c_int,
                           expect_itemsize: isize,
                           expect_fmt: Option<&str>,
                           expect_shape: Option<[isize; 3]>,
                           expect_strides: Option<[isize; 3]>| {
            let mut raw = MaybeUninit::<ffi::Py_buffer>::uninit();
            // SAFETY: `py_img` is live and `raw` is writable `Py_buffer` storage.
            let rc = unsafe { ffi::PyObject_GetBuffer(py_img.as_ptr(), raw.as_mut_ptr(), flags) };
            assert_eq!(rc, 0, "flags={flags:#x} unexpectedly failed");
            // SAFETY: `rc == 0` guarantees `raw` is initialized.
            let mut view = unsafe { raw.assume_init() };
            assert_eq!(view.ndim, expect_ndim);
            assert_eq!(view.itemsize, expect_itemsize);
            assert_eq!(view.len, 2 * 3 * 4 * 2);
            assert_eq!(view.readonly, 1);
            match expect_fmt {
                None => assert!(view.format.is_null()),
                Some(expected) => {
                    assert!(!view.format.is_null());
                    // SAFETY: `view.format` is valid NUL-terminated C string until release.
                    let s = unsafe { CStr::from_ptr(view.format) }.to_str().unwrap();
                    assert_eq!(s, expected);
                }
            }
            match expect_shape {
                None => assert!(view.shape.is_null()),
                Some(expected) => {
                    assert!(!view.shape.is_null());
                    // SAFETY: `view.shape` points to 3 initialized `Py_ssize_t` elements.
                    assert_eq!(unsafe { slice::from_raw_parts(view.shape, 3) }, expected);
                }
            }
            match expect_strides {
                None => assert!(view.strides.is_null()),
                Some(expected) => {
                    assert!(!view.strides.is_null());
                    // SAFETY: `view.strides` points to 3 initialized `Py_ssize_t` elements.
                    assert_eq!(unsafe { slice::from_raw_parts(view.strides, 3) }, expected);
                }
            }
            // SAFETY: `view` was initialized by `PyObject_GetBuffer`.
            unsafe { ffi::PyBuffer_Release(&mut view) };
            // SAFETY: `view.internal` is now null; verify idempotent re-release.
            unsafe { release_image_buffer(&mut view) };
        };

        check_flags(ffi::PyBUF_SIMPLE, 1, 1, None, None, None);
        check_flags(ffi::PyBUF_FORMAT, 1, 2, Some("e"), None, None);
        check_flags(ffi::PyBUF_ND, 3, 2, None, Some([2, 3, 4]), None);
        check_flags(
            ffi::PyBUF_STRIDES,
            3,
            2,
            None,
            Some([2, 3, 4]),
            Some([24, 8, 2]),
        );
        check_flags(
            ffi::PyBUF_C_CONTIGUOUS,
            3,
            2,
            None,
            Some([2, 3, 4]),
            Some([24, 8, 2]),
        );
        check_flags(
            ffi::PyBUF_ANY_CONTIGUOUS | ffi::PyBUF_FORMAT,
            3,
            2,
            Some("e"),
            Some([2, 3, 4]),
            Some([24, 8, 2]),
        );

        // Reject writable and non-Fortran-contiguous requests without leaking refs.
        for bad_flags in [
            ffi::PyBUF_WRITABLE,
            ffi::PyBUF_FULL,
            ffi::PyBUF_F_CONTIGUOUS,
        ] {
            let mut raw = MaybeUninit::<ffi::Py_buffer>::uninit();
            // SAFETY: `py_img` is live and `raw` is writable `Py_buffer` storage.
            let rc =
                unsafe { ffi::PyObject_GetBuffer(py_img.as_ptr(), raw.as_mut_ptr(), bad_flags) };
            assert_eq!(rc, -1, "flags={bad_flags:#x} should fail");
            let err = PyErr::fetch(py);
            assert!(err.is_instance_of::<PyBufferError>(py));
            // SAFETY: `fill_image_buffer` initializes `view.obj` to null on error.
            let obj_ptr = unsafe { ptr::addr_of!((*raw.as_ptr()).obj).read() };
            assert!(obj_ptr.is_null());
            assert_eq!(weak.strong_count(), 1);
        }

        // Null and misaligned `view` pointers are rejected cleanly.
        let mut aligned = MaybeUninit::<[ffi::Py_buffer; 2]>::uninit();
        // SAFETY: `aligned` is 2 * size_of::<Py_buffer>() bytes (> 1); offsetting
        // by 1 byte stays in bounds and is never dereferenced.
        let misaligned =
            unsafe { aligned.as_mut_ptr().cast::<u8>().add(1) }.cast::<ffi::Py_buffer>();
        for bad_ptr in [ptr::null_mut(), misaligned] {
            // SAFETY: `fill_image_buffer` checks null/alignment before touching `view`.
            let err = unsafe {
                fill_image_buffer(
                    bad_ptr,
                    ffi::PyBUF_SIMPLE,
                    Arc::clone(&py_img.get().inner),
                    py_img.clone().into_any(),
                )
            }
            .unwrap_err();
            assert!(err.is_instance_of::<PyBufferError>(py));
            // SAFETY: `release_image_buffer` checks null/alignment before touching `view`.
            unsafe { release_image_buffer(bad_ptr) };
        }
        assert_eq!(weak.strong_count(), 1);

        // Drop Python `Image` handle while buffer is held; `Arc` stays pinned
        // until `PyBuffer_Release`, then drops to 0 (no leak, no UAF).
        let mut raw = MaybeUninit::<ffi::Py_buffer>::uninit();
        // SAFETY: `py_img` is live and `raw` is writable `Py_buffer` storage.
        let rc = unsafe {
            ffi::PyObject_GetBuffer(py_img.as_ptr(), raw.as_mut_ptr(), ffi::PyBUF_FULL_RO)
        };
        assert_eq!(rc, 0);
        // SAFETY: `rc == 0` guarantees `raw` is initialized.
        let mut view = unsafe { raw.assume_init() };
        assert_eq!(weak.strong_count(), 2); // `PyImage` + `BufferExport`
        drop(py_img);
        assert_eq!(weak.strong_count(), 2); // `view.obj` keeps `PyImage` alive
        // SAFETY: `view.buf` remains live and readable for `view.len` bytes.
        let bytes = unsafe { slice::from_raw_parts(view.buf.cast::<u8>(), view.len as usize) };
        assert!(bytes.iter().all(|&b| b == 0x11));
        // SAFETY: `view` was acquired above and is released once here.
        unsafe { ffi::PyBuffer_Release(&mut view) };
        assert_eq!(weak.strong_count(), 0);

        // 1x1x4 is both C- and F-contiguous.
        let tiny = Bound::new(
            py,
            PyImage::from_decoded(make_image(1, 1, PixelFormat::RGBA8, 9)),
        )
        .expect("tiny");
        let mut raw = MaybeUninit::<ffi::Py_buffer>::uninit();
        // SAFETY: `tiny` is live and `raw` is writable `Py_buffer` storage.
        let rc = unsafe {
            ffi::PyObject_GetBuffer(tiny.as_ptr(), raw.as_mut_ptr(), ffi::PyBUF_F_CONTIGUOUS)
        };
        assert_eq!(rc, 0);
        // SAFETY: `rc == 0` guarantees `raw` is initialized.
        let mut view = unsafe { raw.assume_init() };
        // SAFETY: `view` was acquired above and is released once here.
        unsafe { ffi::PyBuffer_Release(&mut view) };

        // Planar, multi-frame, zero-frame, empty, and mismatched images raise BufferError.
        let planar_fmt =
            PixelFormat::new(ChannelLayout::Rgb, SampleType::U8, BitDepth::B8, true).unwrap();
        let mut multi = make_image(2, 2, PixelFormat::RGBA8, 0);
        multi.spec.frame_count = 3;
        let mut zero_frame = make_image(2, 2, PixelFormat::RGBA8, 0);
        zero_frame.spec.frame_count = 0;
        let mut empty = make_image(2, 2, PixelFormat::RGBA8, 0);
        empty.data.clear();
        let mut mismatch = make_image(2, 2, PixelFormat::RGBA8, 0);
        mismatch.data.pop();

        for bad in [
            make_image(2, 2, planar_fmt, 0),
            multi,
            zero_frame,
            empty,
            mismatch,
        ] {
            let obj = Bound::new(py, PyImage::from_decoded(bad)).unwrap();
            let err = PyMemoryView::from(&obj).unwrap_err();
            assert!(err.is_instance_of::<PyBufferError>(py), "got {err}");
        }
    });
}

#[test]
fn img_err_maps_to_expected_python_exceptions() {
    with_py(|py| {
        assert!(
            img_err_to_py(ImgError::budget_exceeded(BudgetKind::Width, 10, 20))
                .is_instance_of::<PyMemoryError>(py)
        );
        assert!(
            img_err_to_py(ImgError::malformed("bad", Some(4))).is_instance_of::<PyValueError>(py)
        );
        assert!(
            img_err_to_py(ImgError::CycleDetected {
                offset: 8,
                step: 2,
                depth: 1,
                limit: None,
            })
            .is_instance_of::<PyValueError>(py)
        );
        assert!(
            img_err_to_py(ImgError::unsupported("nope", None))
                .is_instance_of::<PyNotImplementedError>(py)
        );
        assert!(
            img_err_to_py(ImgError::overflow("mul", Some(1), Some(2)))
                .is_instance_of::<PyOverflowError>(py)
        );
        assert!(
            img_err_to_py(ImgError::Cancelled {
                reason: "stop".to_owned(),
            })
            .is_instance_of::<PyRuntimeError>(py)
        );

        let io = |io_kind| {
            img_err_to_py(ImgError::IoError {
                io_kind,
                message: "io".to_owned(),
                offset: None,
            })
        };
        let nf = io(IoErrorKind::NotFound);
        assert!(nf.is_instance_of::<PyFileNotFoundError>(py));
        assert!(nf.is_instance_of::<PyOSError>(py));

        let pd = io(IoErrorKind::PermissionDenied);
        assert!(pd.is_instance_of::<PyPermissionError>(py));
        assert!(pd.is_instance_of::<PyOSError>(py));

        let to = io(IoErrorKind::TimedOut);
        assert!(to.is_instance_of::<PyTimeoutError>(py));
        assert!(to.is_instance_of::<PyOSError>(py));

        let intr = io(IoErrorKind::Interrupted);
        assert!(intr.is_instance_of::<PyInterruptedError>(py));
        assert!(intr.is_instance_of::<PyOSError>(py));

        for kind in [
            IoErrorKind::UnexpectedEof,
            IoErrorKind::InvalidData,
            IoErrorKind::OutOfMemory,
            IoErrorKind::NonSeekable,
            IoErrorKind::Other,
        ] {
            assert!(io(kind).is_instance_of::<PyOSError>(py));
        }
    });
}

#[test]
fn extract_input_bytes_checks_budget_and_copies_mutable_bytearray() {
    with_py(|py| {
        let budget = ResourceBudget {
            max_bytes_read: 4,
            ..ResourceBudget::strict()
        };

        let py_bytes = PyBytes::new(py, b"abcd");
        let extracted = extract_input_bytes(py_bytes.as_any(), &budget).unwrap();
        assert_eq!(extracted.as_slice(), b"abcd");
        assert_eq!(extracted.as_slice().as_ptr(), py_bytes.as_bytes().as_ptr());

        let py_ba = PyByteArray::new(py, b"abcd");
        let extracted_ba = extract_input_bytes(py_ba.as_any(), &budget).unwrap();
        py_ba.set_item(0, b'Z').unwrap();
        assert_eq!(extracted_ba.as_slice(), b"abcd");

        let mv = PyMemoryView::from(&py_bytes).unwrap();
        let extracted_mv = extract_input_bytes(mv.as_any(), &budget).unwrap();
        assert_eq!(extracted_mv.as_slice(), b"abcd");

        let big_bytes = PyBytes::new(py, b"abcde");
        let big_ba = PyByteArray::new(py, b"abcde");
        let big_mv = PyMemoryView::from(&big_bytes).unwrap();
        for obj in [big_bytes.as_any(), big_ba.as_any(), big_mv.as_any()] {
            let err = extract_input_bytes(obj, &budget).unwrap_err();
            assert!(err.is_instance_of::<PyMemoryError>(py));
        }

        // Copying paths also enforce `max_live_bytes` when smaller than `max_bytes_read`.
        let tight_alloc = ResourceBudget {
            max_bytes_read: 4,
            max_live_bytes: 2,
            ..ResourceBudget::strict()
        };
        assert_eq!(
            extract_input_bytes(py_bytes.as_any(), &tight_alloc)
                .unwrap()
                .as_slice(),
            b"abcd"
        );
        for obj in [py_ba.as_any(), mv.as_any()] {
            let err = extract_input_bytes(obj, &tight_alloc).unwrap_err();
            assert!(err.is_instance_of::<PyMemoryError>(py));
        }

        let s = "abcd".into_pyobject(py).unwrap();
        assert!(
            extract_input_bytes(s.as_any(), &budget)
                .unwrap_err()
                .is_instance_of::<PyTypeError>(py)
        );
        let n = 42i32.into_pyobject(py).unwrap();
        assert!(
            extract_input_bytes(n.as_any(), &budget)
                .unwrap_err()
                .is_instance_of::<PyTypeError>(py)
        );
    });
}
