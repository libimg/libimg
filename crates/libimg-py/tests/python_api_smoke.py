"""End-to-end stdlib-only smoke and parity suite for the `libimg` PyO3 module.

Requires Python 3.12+ to run (uses `tomllib`, `inspect.BufferFlags`, and PEP 688
`__buffer__`), though the packaged extension itself targets `>=3.9`.
"""

from concurrent.futures import ThreadPoolExecutor
import ctypes
import gc
import inspect
import os
from pathlib import Path
import struct
import sys
import tomllib
import weakref

import libimg


class PyBuffer(ctypes.Structure):
    """CPython PEP 3118 `Py_buffer` layout for raw C-API buffer checks."""

    _fields_ = [
        ("buf", ctypes.c_void_p),
        ("obj", ctypes.c_void_p),
        ("len", ctypes.c_ssize_t),
        ("itemsize", ctypes.c_ssize_t),
        ("readonly", ctypes.c_int),
        ("ndim", ctypes.c_int),
        ("format", ctypes.c_char_p),
        ("shape", ctypes.POINTER(ctypes.c_ssize_t)),
        ("strides", ctypes.POINTER(ctypes.c_ssize_t)),
        ("suboffsets", ctypes.POINTER(ctypes.c_ssize_t)),
        ("internal", ctypes.c_void_p),
    ]


_GET_BUFFER = ctypes.pythonapi.PyObject_GetBuffer
_GET_BUFFER.argtypes = [ctypes.py_object, ctypes.POINTER(PyBuffer), ctypes.c_int]
_GET_BUFFER.restype = ctypes.c_int

_RELEASE_BUFFER = ctypes.pythonapi.PyBuffer_Release
_RELEASE_BUFFER.argtypes = [ctypes.POINTER(PyBuffer)]
_RELEASE_BUFFER.restype = None

_SEQ_CHECK = ctypes.pythonapi.PySequence_Check
_SEQ_CHECK.argtypes = [ctypes.py_object]
_SEQ_CHECK.restype = ctypes.c_int

_SEQ_GET_ITEM = ctypes.pythonapi.PySequence_GetItem
_SEQ_GET_ITEM.argtypes = [ctypes.py_object, ctypes.c_ssize_t]
_SEQ_GET_ITEM.restype = ctypes.py_object


def assert_raises(exc_type, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_type as exc:
        return exc
    raise AssertionError(f"expected {exc_type!r} from {fn!r}")


def read_oracle(path: Path) -> tuple[int, int, bytes]:
    blob = path.read_bytes()
    w, h = struct.unpack_from("<II", blob, 0)
    return w, h, blob[8:]


def test_module_and_pyproject(staged_so: Path, pyproject: Path, version: str) -> None:
    assert Path(libimg.__file__).resolve() == staged_so.resolve()
    assert libimg.__version__ == version
    for cls in (
        libimg.ResourceBudget,
        libimg.PreflightReport,
        libimg.GainMap,
        libimg.Image,
        libimg.ImageFrame,
        libimg.ImageSequence,
        libimg.Pipeline,
    ):
        assert cls.__module__ == "libimg"

    fmts = libimg.supported_formats()
    assert fmts == sorted(fmts)
    assert "raw" not in fmts
    for required in (
        "png",
        "qoi",
        "bmp",
        "tga",
        "hdr",
        "ico",
        "avif",
        "jpeg",
        "exr",
        "gif",
        "farbfeld",
        "dds",
        "psd",
        "jxl",
    ):
        assert required in fmts, f"missing {required} in {fmts}"

    meta = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    assert meta["build-system"]["build-backend"] == "maturin"
    assert meta["project"]["name"] == "libimg"
    assert meta["project"]["license"]["text"] == "MIT OR Apache-2.0"
    assert meta["tool"]["maturin"]["module-name"] == "libimg"
    assert "extension-module" in meta["tool"]["maturin"]["features"]


def test_resource_budget() -> None:
    default = libimg.ResourceBudget.default()
    strict = libimg.ResourceBudget.strict()
    assert default == libimg.ResourceBudget()
    assert default != strict
    assert strict.max_width == 16_384
    assert default.max_width == 65_536
    assert "ResourceBudget(" in repr(strict)

    fields = {
        "max_width": 100,
        "max_height": 200,
        "max_pixels": 20_000,
        "max_live_bytes": 1_000_000,
        "max_total_bytes": 2_000_000,
        "max_wall_ms": 1_500,
        "max_frames": 8,
        "max_ifd_entries": 64,
        "max_scans": 4,
        "max_decompressed_ratio": 32,
        "max_chunk_bytes": 500_000,
        "max_recursion_depth": 12,
        "max_bytes_read": 750_000,
        "max_range_requests": 50,
        "max_metadata_bytes": 16_384,
        "max_tile_count": 256,
    }
    sig = inspect.signature(libimg.ResourceBudget)
    assert set(sig.parameters.keys()) == set(fields.keys())
    replace_sig = inspect.signature(libimg.ResourceBudget.replace)
    assert set(replace_sig.parameters.keys()) == {"self", *fields.keys()}

    custom = libimg.ResourceBudget(**fields)
    for k, v in fields.items():
        assert getattr(custom, k) == v

    kept = custom.replace(max_width=None, max_height=300)
    assert kept.max_width == 100
    assert kept.max_height == 300
    assert custom.max_height == 200

    assert_raises(TypeError, libimg.ResourceBudget, bogus=1)
    assert_raises(TypeError, libimg.ResourceBudget, bogus=None)
    assert_raises(TypeError, libimg.ResourceBudget, max_width=True)
    assert_raises(TypeError, libimg.ResourceBudget, max_pixels=False)
    assert_raises(TypeError, libimg.ResourceBudget, max_width="16")
    assert_raises(OverflowError, libimg.ResourceBudget, max_width=-1)
    assert_raises(ValueError, libimg.ResourceBudget, max_width=0)
    assert_raises(
        ValueError,
        libimg.ResourceBudget,
        max_live_bytes=4096,
        max_total_bytes=2048,
    )
    assert_raises(AttributeError, setattr, strict, "max_width", 10)


def test_buffer_protocol(fixtures: Path) -> None:
    bf = inspect.BufferFlags
    rgba8_raw = (fixtures / "sample_rgba8.raw").read_bytes()
    img = libimg.open(fixtures / "sample_rgba8.png", libimg.ResourceBudget.strict())
    assert img.width == 16
    assert img.height == 12
    assert img.dimensions == (16, 12)
    assert img.channels == 4
    assert img.sample_type == "u8"
    assert img.bit_depth == 8
    assert img.channel_layout == "rgba"
    assert img.is_planar is False
    assert img.frame_count == 1
    assert img.to_bytes() == rgba8_raw
    assert bytes(img) == rgba8_raw
    assert "Image(width=16, height=12" in repr(img)
    assert_raises(AttributeError, setattr, img, "width", 1)

    mv = memoryview(img)
    assert mv.ndim == 3
    assert mv.shape == (12, 16, 4)
    assert mv.strides == (64, 4, 1)
    assert mv.format == "B"
    assert mv.itemsize == 1
    assert mv.nbytes == len(rgba8_raw)
    assert mv.readonly is True
    assert mv.c_contiguous is True
    assert mv.f_contiguous is False
    assert mv.tobytes() == rgba8_raw
    assert bytes(mv) == rgba8_raw
    assert mv[3, 5, 2] == rgba8_raw[(3 * 16 + 5) * 4 + 2]

    def try_write():
        mv[0, 0, 0] = 0

    assert_raises(TypeError, try_write)
    assert_raises(BufferError, img.__buffer__, bf.WRITABLE)
    assert_raises(BufferError, img.__buffer__, bf.FULL)
    assert_raises(BufferError, img.__buffer__, bf.F_CONTIGUOUS)
    # ctypes.from_buffer wraps read-only rejection as TypeError after PyBUF_WRITABLE fails;
    # verify raw PyObject_GetBuffer raises BufferError directly.
    raw_err = PyBuffer()
    assert_raises(BufferError, _GET_BUFFER, img, ctypes.byref(raw_err), int(bf.WRITABLE))
    assert raw_err.obj is None
    assert_raises((BufferError, TypeError), ctypes.c_char.from_buffer, img)

    # Zero-copy: two independent Py_buffer exports point to the exact same address.
    v1 = PyBuffer()
    v2 = PyBuffer()
    try:
        assert _GET_BUFFER(img, ctypes.byref(v1), int(bf.FULL_RO)) == 0
        assert _GET_BUFFER(img, ctypes.byref(v2), int(bf.SIMPLE)) == 0
        assert v1.buf == v2.buf and v1.buf is not None
        assert v1.ndim == 3
        assert (v1.shape[0], v1.shape[1], v1.shape[2]) == (12, 16, 4)
        assert (v1.strides[0], v1.strides[1], v1.strides[2]) == (64, 4, 1)
        assert v1.format == b"B"
        assert v1.readonly == 1
        assert v2.ndim == 1
        assert v2.itemsize == 1
        assert v2.format is None
        assert not v2.shape
        assert not v2.strides
    finally:
        _RELEASE_BUFFER(ctypes.byref(v1))
        _RELEASE_BUFFER(ctypes.byref(v2))
    assert v1.obj is None and v1.internal is None and v1.buf is None
    assert v2.obj is None and v2.internal is None and v2.buf is None

    # PyBUF_ND (shape set, strides NULL) and PyBUF_STRIDES (both set, format NULL).
    vnd = PyBuffer()
    vstr = PyBuffer()
    try:
        assert _GET_BUFFER(img, ctypes.byref(vnd), int(bf.ND)) == 0
        assert vnd.ndim == 3
        assert (vnd.shape[0], vnd.shape[1], vnd.shape[2]) == (12, 16, 4)
        assert not vnd.strides
        assert vnd.format is None

        assert _GET_BUFFER(img, ctypes.byref(vstr), int(bf.STRIDES)) == 0
        assert vstr.ndim == 3
        assert (vstr.shape[0], vstr.shape[1], vstr.shape[2]) == (12, 16, 4)
        assert (vstr.strides[0], vstr.strides[1], vstr.strides[2]) == (64, 4, 1)
        assert vstr.format is None
    finally:
        _RELEASE_BUFFER(ctypes.byref(vnd))
        _RELEASE_BUFFER(ctypes.byref(vstr))

    # Lifetime / GC safety: drop `img` while `mv` and a derived slice are held.
    ref = weakref.ref(img)
    sub = mv.cast("B")[4:20]
    del img
    gc.collect()
    assert ref() is not None, "Image was freed while memoryview was still alive"
    assert bytes(mv) == rgba8_raw
    assert bytes(sub) == rgba8_raw[4:20]
    mv.release()
    del mv
    gc.collect()
    assert ref() is not None, "Image was freed while derived memoryview slice was alive"
    assert bytes(sub) == rgba8_raw[4:20]
    sub.release()
    del sub
    gc.collect()
    assert ref() is None, "Image leaked after all memoryviews were released"

    # GRAY8 -> consistent (H, W, 1).
    gray = libimg.open(fixtures / "sample_gray8.png")
    gray_raw = (fixtures / "sample_gray8.raw").read_bytes()
    with memoryview(gray) as gmv:
        assert gmv.shape == (7, 9, 1)
        assert gmv.strides == (9, 1, 1)
        assert gmv.format == "B"
        assert gmv.tobytes() == gray_raw

    # RGBA16 -> format 'H', itemsize 2, plus PyBUF_SIMPLE byte view.
    u16_img = libimg.open(fixtures / "sample_rgba16.png")
    u16_raw = (fixtures / "sample_rgba16.raw").read_bytes()
    assert u16_img.sample_type == "u16" and u16_img.bit_depth == 16
    with memoryview(u16_img) as umv:
        assert umv.shape == (5, 6, 4)
        assert umv.strides == (48, 8, 2)
        assert umv.format == "H"
        assert umv.itemsize == 2
        assert umv.readonly is True
        assert umv.tobytes() == u16_raw
        expected_val = struct.unpack_from("=H", u16_raw, ((2 * 6 + 3) * 4 + 1) * 2)[0]
        assert umv[2, 3, 1] == expected_val
    with u16_img.__buffer__(bf.SIMPLE) as smv:
        assert smv.ndim == 1
        assert smv.itemsize == 1
        assert smv.shape == (len(u16_raw),)
        assert smv[0] == u16_raw[0]
        assert smv.tobytes() == u16_raw
    with u16_img.__buffer__(bf.FORMAT) as fmv:
        assert fmv.ndim == 1
        assert fmv.itemsize == 2
        assert fmv.format == "H"
        assert fmv.shape == (5 * 6 * 4,)

    # RGBA_F32 (OpenEXR) -> format 'f', itemsize 4, exact values.
    exr_bytes = (fixtures / "sample_rgba_f32.exr").read_bytes()
    exr_raw = (fixtures / "sample_rgba_f32.raw").read_bytes()
    exr_report = libimg.probe(exr_bytes)
    assert exr_report.container == "exr"
    assert (exr_report.width, exr_report.height) == (4, 3)
    exr_img = libimg.decode(exr_bytes)
    assert exr_img.sample_type == "f32" and exr_img.bit_depth == 32
    with memoryview(exr_img) as emv:
        assert emv.shape == (3, 4, 4)
        assert emv.strides == (64, 16, 4)
        assert emv.format == "f"
        assert emv.itemsize == 4
        assert emv.tobytes() == exr_raw
        expected_f = struct.unpack_from("=f", exr_raw, ((1 * 4 + 2) * 4 + 3) * 4)[0]
        assert emv[1, 2, 3] == expected_f

    # 1x1x4 is both C- and F-contiguous.
    tiny = libimg.open(fixtures / "sample_1x1.png")
    with tiny.__buffer__(bf.F_CONTIGUOUS | bf.FORMAT) as tmv:
        assert tmv.shape == (1, 1, 4)
        assert tmv.f_contiguous is True

    # Multi-frame GIF (frame_count == 2) is rejected cleanly with BufferError.
    anim = libimg.open(fixtures / "sample_anim_2f.gif")
    assert anim.frame_count == 2
    assert_raises(BufferError, memoryview, anim)


def test_codecs_and_io(fixtures: Path) -> None:
    out_dir = fixtures / "out"
    out_dir.mkdir()
    strict = libimg.ResourceBudget.strict()

    rgba8 = libimg.open(str(fixtures / "sample_rgba8.png"), strict)
    rgba8_raw = rgba8.to_bytes()
    assert libimg.open(fixtures / "sample_rgba8.png", strict).to_bytes() == rgba8_raw
    assert_raises(TypeError, libimg.open, os.fsencode(fixtures / "sample_rgba8.png"))

    # Lossless RGBA8 roundtrips: PNG, QOI, BMP, TGA, ICO.
    for fmt in ("png", "qoi", "bmp", "tga", "ico"):
        encoded = libimg.encode(rgba8, fmt)
        assert encoded == rgba8.encode(fmt)

        rep = libimg.probe(encoded, strict)
        assert rep.container == fmt, f"{fmt}: got {rep.container}"
        assert (rep.width, rep.height) == (16, 12)
        assert rep.estimated_live_bytes > 0
        assert rep.frames >= 1
        assert rep.progressive_scans == 0
        assert rep.metadata_bytes >= 0
        assert rep.chunks_or_boxes_inspected >= 0
        assert rep == libimg.probe(bytearray(encoded), strict)
        assert "PreflightReport(" in repr(rep)

        dec_auto = libimg.decode(encoded, strict)
        dec_as = libimg.decode_as(memoryview(encoded), fmt.upper(), strict)
        assert dec_auto.dimensions == (16, 12)
        assert dec_auto.channels == 4
        assert dec_auto.to_bytes() == rgba8_raw, f"{fmt} auto decode mismatch"
        assert dec_as.to_bytes() == rgba8_raw, f"{fmt} decode_as mismatch"

        path = out_dir / f"roundtrip.{fmt}"
        libimg.save(rgba8, path)
        assert libimg.open(path, strict).to_bytes() == rgba8_raw

        path_method = out_dir / f"method.{fmt}"
        rgba8.save(path_method)
        assert libimg.open(path_method, strict).to_bytes() == rgba8_raw

        path_as = out_dir / f"explicit_{fmt}.bin"
        rgba8.save_as(path_as, fmt)
        assert libimg.open(path_as, strict).to_bytes() == rgba8_raw

    # Radiance HDR (RGB F32): probe, decode, decode_as, encode, save, save_as, open.
    hdr_bytes = (fixtures / "sample_rgb_f32.hdr").read_bytes()
    hdr_rep = libimg.probe(hdr_bytes, strict)
    assert hdr_rep.container == "hdr"
    assert (hdr_rep.width, hdr_rep.height) == (12, 8)
    hdr_img = libimg.decode(hdr_bytes, strict)
    assert hdr_img.dimensions == (12, 8)
    assert hdr_img.channels == 3
    assert hdr_img.sample_type == "f32"
    assert hdr_img.bit_depth == 32
    with memoryview(hdr_img) as hmv:
        assert hmv.shape == (8, 12, 3)
        assert hmv.strides == (144, 12, 4)
        assert hmv.format == "f"
        assert hmv.tobytes() == hdr_img.to_bytes()
    hdr_reenc = libimg.encode(hdr_img, "hdr")
    assert libimg.probe(hdr_reenc, strict).container == "hdr"
    hdr_rt = libimg.decode_as(hdr_reenc, "hdr", strict)
    assert hdr_rt.dimensions == (12, 8)
    assert hdr_rt.to_bytes() == hdr_img.to_bytes()
    hdr_path = out_dir / "roundtrip.hdr"
    libimg.save(hdr_img, hdr_path)
    assert libimg.open(hdr_path, strict).to_bytes() == hdr_img.to_bytes()

    # AVIF (lossy ISOBMFF): probe, encode, decode, decode_as, save, open.
    rgb8 = libimg.open(fixtures / "sample_rgb8.png", strict)
    avif_bytes = libimg.encode(rgb8, "avif")
    avif_rep = libimg.probe(avif_bytes, strict)
    assert avif_rep.container == "isobmff"
    assert (avif_rep.width, avif_rep.height) == (16, 12)
    avif_dec = libimg.decode(avif_bytes, strict)
    avif_as = libimg.decode_as(avif_bytes, "avif", strict)
    assert avif_dec.dimensions == (16, 12)
    assert avif_dec.channels in (3, 4)
    assert avif_dec.sample_type == "u8"
    assert avif_dec.to_bytes() == avif_as.to_bytes()
    with memoryview(avif_dec) as amv, memoryview(rgb8) as rmv:
        assert amv.shape == (12, 16, avif_dec.channels)
        diffs = [
            abs(amv[y, x, c] - rmv[y, x, c])
            for y in range(12)
            for x in range(16)
            for c in range(3)
        ]
        assert sum(diffs) / len(diffs) < 20.0, f"AVIF MAE too high: {sum(diffs) / len(diffs)}"
    avif_path = out_dir / "roundtrip.avif"
    rgb8.save(avif_path)
    assert libimg.open(avif_path, strict).to_bytes() == avif_dec.to_bytes()

    # PreflightReport is frozen.
    assert_raises(AttributeError, setattr, hdr_rep, "width", 1)

    # Error handling & atomic encode-before-open on save.
    bad_ext = out_dir / "should_not_exist.unknownext"
    assert_raises(NotImplementedError, libimg.save, rgba8, bad_ext)
    assert not bad_ext.exists()

    # Baseline 8-bit JPEG encode/save/probe/decode round-trip (RGBA8 drops alpha -> RGB8).
    jpg_bytes = libimg.encode(rgba8, "jpeg")
    assert jpg_bytes == rgba8.encode("jpeg")
    assert jpg_bytes[:2] == b"\xff\xd8" and jpg_bytes[-2:] == b"\xff\xd9"
    jpg_rep = libimg.probe(jpg_bytes, strict)
    assert jpg_rep.container == "jpeg"
    assert (jpg_rep.width, jpg_rep.height) == (16, 12)
    jpg_dec = libimg.decode(jpg_bytes, strict)
    assert (jpg_dec.width, jpg_dec.height, jpg_dec.channels) == (16, 12, 3)
    assert jpg_dec.to_bytes() == libimg.decode_as(jpg_bytes, "JPEG", strict).to_bytes()
    jpg_path = out_dir / "saved.jpg"
    rgba8.save(jpg_path)
    assert jpg_path.read_bytes() == jpg_bytes
    jpg_as_path = out_dir / "saved_as.jpeg"
    rgba8.save_as(jpg_as_path, "jpeg")
    assert jpg_as_path.read_bytes() == jpg_bytes
    assert libimg.open(jpg_path, strict).to_bytes() == jpg_dec.to_bytes()

    existing_psd = out_dir / "keep.psd"
    existing_psd.write_bytes(b"sentinel")
    assert_raises(NotImplementedError, rgba8.save, existing_psd)
    assert existing_psd.read_bytes() == b"sentinel"
    assert_raises(NotImplementedError, rgba8.save_as, existing_psd, "psd")
    assert existing_psd.read_bytes() == b"sentinel"

    assert_raises(NotImplementedError, libimg.encode, rgba8, "psd")
    assert_raises(NotImplementedError, libimg.encode, rgba8, "hdr")
    assert_raises(NotImplementedError, libimg.encode, rgba8, "no_such_fmt")
    assert_raises(NotImplementedError, libimg.decode_as, b"1234", "raw")
    assert_raises(NotImplementedError, libimg.decode_as, b"1234", "no_such_fmt")
    assert_raises(NotImplementedError, libimg.decode, b"not any known image format")

    assert_raises(ValueError, libimg.probe, b"")
    assert_raises(ValueError, libimg.decode, b"")
    assert_raises(ValueError, libimg.decode_as, b"\x89PNG\r\n\x1a\nshort", "png")
    assert_raises(ValueError, libimg.open, "")
    assert_raises(ValueError, libimg.save, rgba8, "")
    assert_raises(ValueError, rgba8.save_as, "", "png")

    assert_raises(TypeError, libimg.probe, "not-bytes")
    assert_raises(TypeError, libimg.decode, 12345)

    missing_err = assert_raises(OSError, libimg.open, out_dir / "does_not_exist.png")
    assert isinstance(missing_err, FileNotFoundError)
    assert_raises(OSError, libimg.save, rgba8, out_dir / "missing_dir" / "out.png")

    # B1 header bomb rejection under ResourceBudget.strict() and custom limits.
    bomb_path = fixtures / "b1_bomb.png"
    bomb_bytes = bomb_path.read_bytes()
    assert_raises(MemoryError, libimg.probe, bomb_bytes, strict)
    assert_raises(MemoryError, libimg.decode, bomb_bytes, strict)
    assert_raises(MemoryError, libimg.decode_as, bomb_bytes, "png", strict)
    assert_raises(MemoryError, libimg.open, bomb_path, strict)

    png_bytes = (fixtures / "sample_rgba8.png").read_bytes()
    tiny_read = strict.replace(max_bytes_read=8)
    assert_raises(MemoryError, libimg.probe, png_bytes, tiny_read)
    assert_raises(MemoryError, libimg.decode, bytearray(png_bytes), tiny_read)
    assert_raises(MemoryError, libimg.decode, memoryview(png_bytes), tiny_read)
    assert_raises(MemoryError, libimg.open, fixtures / "sample_rgba8.png", tiny_read)

    narrow = strict.replace(max_width=8)
    assert_raises(MemoryError, libimg.decode, png_bytes, narrow)


def test_pipeline_parity(fixtures: Path) -> None:
    strict = libimg.ResourceBudget.strict()
    img = libimg.open(fixtures / "sample_rgba8.png", strict)
    oracle_dir = fixtures / "oracles"

    color_mat = [[0.7, 0.2, 0.1], [0.05, 0.8, 0.25], [0.3, 0.1, 0.5]]
    asym_kernel = [[-0.25, 0.0, 0.5], [-0.1, 0.9, 0.2], [0.05, -0.15, 0.1]]

    cases = {
        "empty": img.pipeline(strict),
        "exposure": img.pipeline(strict).exposure(0.5),
        "gamma": img.pipeline(strict).gamma(1.6),
        "invert": img.pipeline(strict).invert(),
        "white_balance": img.pipeline(strict).white_balance([1.15, 0.9, 0.75]),
        "levels": img.pipeline(strict).levels(0.05, 0.9, 1.3, 0.1, 0.95),
        "threshold": img.pipeline(strict).threshold(0.45),
        "srgb_to_linear": img.pipeline(strict).srgb_to_linear(),
        "linear_to_srgb": img.pipeline(strict).linear_to_srgb(),
        "premul": img.pipeline(strict).premul(),
        "unpremul": img.pipeline(strict).unpremul(),
        "clamp": img.pipeline(strict).clamp(0.2, 0.7),
        "color_matrix": img.pipeline(strict).color_matrix(color_mat),
        "box_blur": img.pipeline(strict).box_blur(2),
        "gaussian_blur_clamp": img.pipeline(strict).gaussian_blur(1.25).border("clamp"),
        "gaussian_blur_zero": img.pipeline(strict).gaussian_blur(1.25).border("zero"),
        "gaussian_blur_reflect": img.pipeline(strict).gaussian_blur(1.25).border("reflect"),
        "sobel": img.pipeline(strict).sobel(),
        "convolve3x3": img.pipeline(strict).convolve3x3(asym_kernel).border("REFLECT"),
        "crop": img.pipeline(strict).crop(2, 3, 10, 6),
        "resize": img.pipeline(strict).resize(11, 7),
        "flip_h": img.pipeline(strict).flip(True, False),
        "flip_v": img.pipeline(strict).flip(horizontal=False, vertical=True),
        "rotate90": img.pipeline(strict).rotate90(1),
        "chained": (
            libimg.Pipeline(img, strict)
            .srgb_to_linear()
            .exposure(0.5)
            .white_balance((1.05, 1.0, 0.95))
            .linear_to_srgb()
            .gaussian_blur(1.0)
            .border("reflect")
            .crop(2, 2, 10, 6)
            .flip(True, False)
            .clamp(0.05, 0.95)
        ),
    }

    src_bytes = img.to_bytes()
    for name, pipe in cases.items():
        exp_w, exp_h, exp_bytes = read_oracle(oracle_dir / f"{name}.oracle")
        out = pipe.run()
        assert out.dimensions == (exp_w, exp_h), f"{name}: {out.dimensions} != {(exp_w, exp_h)}"
        assert out.to_bytes() == exp_bytes, f"{name}: pixel bytes diverged from Rust oracle"
        if name != "empty":
            assert out.to_bytes() != src_bytes, f"{name}: oracle unexpectedly matched input"

    # Border mode is independent of call order and distinguishes zero vs clamp.
    before = img.pipeline().border("zero").gaussian_blur(1.25).run().to_bytes()
    after = img.pipeline().gaussian_blur(1.25).border("zero").run().to_bytes()
    clamped = img.pipeline().gaussian_blur(1.25).border("clamp").run().to_bytes()
    assert before == after
    assert before != clamped

    # Immutable branching: appending to `base` never mutates `base`.
    base = img.pipeline().exposure(0.5)
    assert len(base) == 1
    assert "steps=1" in repr(base)
    branch_a = base.invert()
    branch_b = base.gamma(1.6)
    assert len(base) == 1 and len(branch_a) == 2 and len(branch_b) == 2
    assert base.run().to_bytes() == read_oracle(oracle_dir / "exposure.oracle")[2]
    assert branch_a.run().to_bytes() != branch_b.run().to_bytes()

    # Budget override & invalid parameter errors.
    tiny_live = strict.replace(max_live_bytes=64)
    assert_raises(MemoryError, base.run, tiny_live)
    assert_raises(MemoryError, img.pipeline(tiny_live).exposure(0.5).run)
    assert_raises(ValueError, img.pipeline().border, "wrap")
    assert_raises(ValueError, img.pipeline().box_blur(1000).run)
    assert_raises(ValueError, img.pipeline().gaussian_blur(float("nan")).run)
    assert_raises(ValueError, img.pipeline().crop(10, 10, 10, 10).run)


def test_multithreaded_gil_released_execution(fixtures: Path) -> None:
    png_bytes = (fixtures / "sample_rgba8.png").read_bytes()
    _, _, expected_chained = read_oracle(fixtures / "oracles" / "chained.oracle")
    shared_img = libimg.decode(png_bytes)
    shared_pipe = (
        shared_img.pipeline()
        .srgb_to_linear()
        .exposure(0.5)
        .white_balance([1.05, 1.0, 0.95])
        .linear_to_srgb()
        .gaussian_blur(1.0)
        .border("reflect")
        .crop(2, 2, 10, 6)
        .flip(True, False)
        .clamp(0.05, 0.95)
    )

    def worker(idx: int) -> bool:
        buf = bytearray(png_bytes) if idx % 2 == 0 else png_bytes
        dec = libimg.decode(buf)
        if isinstance(buf, bytearray):
            buf[:] = b"\x00" * len(buf)
        assert dec.to_bytes() == shared_img.to_bytes()
        out = shared_pipe.run()
        assert out.to_bytes() == expected_chained
        qoi = out.encode("qoi")
        assert libimg.decode_as(qoi, "qoi").to_bytes() == expected_chained
        return True

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(worker, range(16)))
    assert results == [True] * 16


def test_m6_metadata_color_and_codecs(fixtures: Path) -> None:
    strict = libimg.ResourceBudget.strict()
    oracle_dir = fixtures / "oracles"

    # Plain PNG defaults.
    plain_bytes = (fixtures / "sample_rgba8.png").read_bytes()
    plain_rep = libimg.probe(plain_bytes, strict)
    assert plain_rep.has_gain_map is False
    assert plain_rep.orientation is None
    plain = libimg.decode(plain_bytes, strict)
    assert plain.icc_profile is None
    assert plain.exif is None
    assert plain.orientation is None
    assert plain.has_gain_map is False
    assert plain.gain_map is None
    assert plain.color_primaries == "srgb"
    assert plain.transfer_function == "srgb"

    # OpenEXR reports linear transfer function.
    exr = libimg.open(fixtures / "sample_rgba_f32.exr", strict)
    assert exr.transfer_function == "linear"

    # Display P3 ICC + EXIF (Rotate90) PNG + Pipeline color/orient/resize parity.
    p3_icc = (fixtures / "display_p3.icc").read_bytes()
    srgb_icc = (fixtures / "srgb.icc").read_bytes()
    exif = (fixtures / "sample_exif.bin").read_bytes()
    p3_img = libimg.open(fixtures / "sample_p3_meta.png", strict)
    assert p3_img.icc_profile == p3_icc
    assert p3_img.exif == exif
    assert p3_img.orientation == 6
    assert p3_img.has_gain_map is False

    for name, pipe in (
        ("resize_bicubic", plain.pipeline(strict).resize_bicubic(11, 7)),
        ("resize_lanczos3", plain.pipeline(strict).resize_lanczos3(11, 7)),
        ("auto_orient", p3_img.pipeline(strict).auto_orient()),
        ("convert_to_srgb", p3_img.pipeline(strict).convert_to_srgb()),
        ("convert_icc_srgb", p3_img.pipeline(strict).convert_icc(srgb_icc)),
        ("convert_icc_srgb", p3_img.pipeline(strict).convert_icc(bytearray(srgb_icc))),
        ("convert_icc_srgb", p3_img.pipeline(strict).convert_icc(memoryview(srgb_icc))),
    ):
        exp_w, exp_h, exp_bytes = read_oracle(oracle_dir / f"{name}.oracle")
        out = pipe.run()
        assert out.dimensions == (exp_w, exp_h), f"{name}: {out.dimensions}"
        got_bytes = out.to_bytes()
        if name in ("convert_to_srgb", "convert_icc_srgb"):
            # The test harness enables moxcms/avx via dev-dep libimg-test -> image, while the
            # standalone --lib cdylib compiles moxcms with scalar `lut` only (<= 1 LSB rounding).
            assert len(got_bytes) == len(exp_bytes)
            assert got_bytes != p3_img.to_bytes(), f"{name}: expected non-identity conversion"
            max_diff = max(abs(a - b) for a, b in zip(got_bytes, exp_bytes))
            assert max_diff <= 1, f"{name}: max_diff={max_diff} vs Rust oracle"
            assert got_bytes[3::4] == exp_bytes[3::4], f"{name}: alpha channel diverged"
        else:
            assert got_bytes == exp_bytes, f"{name}: diverged from Rust oracle"

    srgb_out = p3_img.pipeline(strict).convert_to_srgb().run()
    assert srgb_out.color_primaries == "srgb"
    assert srgb_out.transfer_function == "srgb"
    oriented = p3_img.pipeline(strict).auto_orient().run()
    assert oriented.dimensions == (12, 16)
    assert oriented.orientation in (None, 1)

    assert_raises(TypeError, p3_img.pipeline(strict).convert_icc, "not-bytes")
    assert_raises(ValueError, p3_img.pipeline(strict).convert_icc(b"bad-icc").run)
    tiny_meta = strict.replace(max_metadata_bytes=16)
    assert_raises(MemoryError, p3_img.pipeline(tiny_meta).convert_icc, srgb_icc)

    # AVIF with ISO 21496-1 GainMap + ICC + EXIF.
    gm_bytes = (fixtures / "sample_gainmap.avif").read_bytes()
    gm_rep = libimg.probe(gm_bytes, strict)
    assert gm_rep.has_gain_map is True
    assert gm_rep.orientation == 6
    gm_img = libimg.decode(gm_bytes, strict)
    assert gm_img.has_gain_map is True
    assert gm_img.icc_profile == p3_icc
    assert gm_img.orientation == 6
    gm = gm_img.gain_map
    assert isinstance(gm, libimg.GainMap)
    assert gm.kind == "iso_21496"
    assert gm.image_format == "av1"
    assert gm.image_data == (fixtures / "sample_gm_av1.bin").read_bytes()
    assert (gm.width, gm.height) == (8, 6)
    assert gm.iso_21496 == (fixtures / "sample_gm_iso.bin").read_bytes()
    assert gm.xmp == (fixtures / "sample_gm_xmp.bin").read_bytes()
    assert gm.primary_xmp is None
    assert gm.av1c == b"\x81\x00\x0c\x00"
    assert gm.metadata_bytes > 0
    assert gm.total_bytes == len(gm.image_data) + gm.metadata_bytes
    assert gm == libimg.decode(gm_bytes, strict).gain_map
    assert "GainMap(" in repr(gm)
    assert_raises(AttributeError, setattr, gm, "width", 1)

    # Farbfeld (RGBA16) and DDS (RGBA8) lossless round-trips.
    rgba16 = libimg.open(fixtures / "sample_rgba16.png", strict)
    ff_bytes = libimg.encode(rgba16, "farbfeld")
    assert libimg.probe(ff_bytes, strict).container == "farbfeld"
    assert libimg.decode_as(ff_bytes, "ff", strict).to_bytes() == rgba16.to_bytes()

    dds_bytes = libimg.encode(plain, "dds")
    assert libimg.probe(dds_bytes, strict).container == "dds"
    assert libimg.decode_as(dds_bytes, "dds", strict).to_bytes() == plain.to_bytes()

    # PSD decode-only and camera RAW (NEF) auto + explicit decode_as.
    psd_bytes = (fixtures / "sample_psd.psd").read_bytes()
    assert libimg.probe(psd_bytes, strict).container == "psd"
    psd_img = libimg.decode_as(psd_bytes, "psd", strict)
    assert psd_img.width > 0 and psd_img.height > 0
    assert_raises(NotImplementedError, libimg.encode, psd_img, "psd")

    raw_bytes = (fixtures / "sample_raw.nef").read_bytes()
    raw_auto = libimg.decode(raw_bytes, strict)
    raw_id = libimg.decode_as(raw_bytes, "raw", strict)
    raw_ext = libimg.decode_as(raw_bytes, "nef", strict)
    assert raw_auto.to_bytes() == raw_id.to_bytes() == raw_ext.to_bytes()
    assert raw_auto.width > 0 and raw_auto.height > 0


def test_m9_sequences(fixtures: Path) -> None:
    strict = libimg.ResourceBudget.strict()
    img0 = libimg.open(fixtures / "sample_rgba8.png", strict)
    img1 = img0.pipeline(strict).flip(True, False).run()
    assert img0.to_bytes() != img1.to_bytes()

    # Decode existing 2-frame GIF fixture (bytes, bytearray, memoryview).
    gif_bytes = (fixtures / "sample_anim_2f.gif").read_bytes()
    gif_seq = libimg.decode_frames(gif_bytes, strict)
    assert isinstance(gif_seq, libimg.ImageSequence)
    assert len(gif_seq) == 2
    assert len(libimg.decode_frames(bytearray(gif_bytes), strict)) == 2
    assert len(libimg.decode_frames(memoryview(gif_bytes), strict)) == 2

    # ImageFrame construction, defaults, case-insensitive enums, and frozenness.
    f0 = libimg.ImageFrame(img0, delay_ms=40)
    assert f0.delay_ms == 40
    assert f0.disposal == "none" and f0.blend == "source"
    assert f0.x_offset == 0 and f0.y_offset == 0
    assert "ImageFrame(" in repr(f0)
    f1 = libimg.ImageFrame(img1, delay_ms=80, disposal="BACKGROUND", blend="Over")
    assert f1.disposal == "background" and f1.blend == "over"
    assert libimg.ImageFrame(img0, disposal="previous").disposal == "previous"
    assert_raises(ValueError, libimg.ImageFrame, img0, 0, "bogus")
    assert_raises(ValueError, libimg.ImageFrame, img0, 0, "none", "bogus")
    assert_raises(AttributeError, setattr, f0, "delay_ms", 10)

    # ImageSequence validation (empty, loop_count=0/bool/neg, zero dims, overflow).
    assert_raises(ValueError, libimg.ImageSequence, [])
    assert_raises(ValueError, lambda: libimg.ImageSequence([f0], loop_count=0))
    assert_raises(TypeError, lambda: libimg.ImageSequence([f0], loop_count=True))
    assert_raises(TypeError, lambda: libimg.ImageSequence([f0], loop_count=False))
    assert_raises(OverflowError, lambda: libimg.ImageSequence([f0], loop_count=-1))
    assert_raises(ValueError, lambda: libimg.ImageSequence([f0], width=0))
    assert_raises(ValueError, lambda: libimg.ImageSequence([f0], height=0))
    f_ovf = libimg.ImageFrame(img0, x_offset=0xFFFF_FFFF)
    assert_raises(OverflowError, libimg.ImageSequence, [f_ovf])

    seq = libimg.ImageSequence([f0, f1], loop_count=3)
    assert seq.width == img0.width and seq.height == img0.height
    assert seq.dimensions == (img0.width, img0.height)
    assert seq.loop_count == 3
    assert len(seq) == 2
    assert len(seq.frames) == 2
    assert seq[0].delay_ms == 40 and seq[1].delay_ms == 80
    assert seq[-1].delay_ms == 80 and seq[-2].delay_ms == 40
    assert [f.delay_ms for f in seq] == [40, 80]
    assert [f.delay_ms for f in reversed(seq)] == [80, 40]
    assert [f.delay_ms for f in libimg.ImageSequence(seq)] == [40, 80]
    assert_raises(IndexError, lambda: seq[2])
    assert_raises(IndexError, lambda: seq[-3])
    # Direct C-API `PySequence_GetItem` must not double-add `len` on negative indices.
    assert _SEQ_CHECK(seq) == 1
    assert _SEQ_GET_ITEM(seq, 0).delay_ms == 40
    assert _SEQ_GET_ITEM(seq, 1).delay_ms == 80
    assert _SEQ_GET_ITEM(seq, -1).delay_ms == 80
    assert _SEQ_GET_ITEM(seq, -2).delay_ms == 40
    assert_raises(IndexError, _SEQ_GET_ITEM, seq, 2)
    assert_raises(IndexError, _SEQ_GET_ITEM, seq, -3)
    assert_raises(IndexError, _SEQ_GET_ITEM, seq, -4)
    assert_raises(AttributeError, setattr, seq, "width", 1)
    assert "ImageSequence(" in repr(seq)

    # APNG round-trip via encode_frames() and seq.encode() (decode_frames
    # composites onto the full canvas, so disposal="background" on frame 0
    # clears before blending semi-transparent frame 1 with blend="over").
    apng_seq = libimg.ImageSequence(
        [libimg.ImageFrame(img0, delay_ms=40, disposal="background"), f1],
        loop_count=3,
    )
    apng = libimg.encode_frames(apng_seq, "apng", strict)
    assert apng == apng_seq.encode("apng", strict)
    apng_rt = libimg.decode_frames(apng, strict)
    assert apng_rt.dimensions == seq.dimensions
    assert apng_rt.loop_count == 3
    assert len(apng_rt) == 2
    assert apng_rt[0].delay_ms == 40 and apng_rt[0].disposal == "background"
    assert apng_rt[0].blend == "source"
    assert apng_rt[0].image.to_bytes() == img0.to_bytes()
    assert apng_rt[1].delay_ms == 80 and apng_rt[1].disposal == "background"
    assert apng_rt[1].blend == "over"
    # Porter-Duff `over` on transparent black leaves alpha==0 pixels as (0,0,0,0).
    img1_raw = img1.to_bytes()
    expected_over = bytearray(img1_raw)
    for i in range(0, len(expected_over), 4):
        if expected_over[i + 3] == 0:
            expected_over[i : i + 4] = b"\x00\x00\x00\x00"
    assert apng_rt[1].image.to_bytes() == bytes(expected_over)
    # `blend="source"` preserves straight RGB even where alpha == 0.
    src_seq = libimg.ImageSequence(
        [f0, libimg.ImageFrame(img1, delay_ms=80, disposal="none", blend="source")],
        loop_count=2,
    )
    src_rt = libimg.decode_frames(src_seq.encode("apng", strict), strict)
    assert src_rt[0].disposal == "none" and src_rt[1].blend == "source"
    assert src_rt[1].image.to_bytes() == img1_raw
    # Decoded frame images normalize frame_count=1 for PEP 3118 zero-copy views.
    assert apng_rt[0].image.frame_count == 1
    with memoryview(apng_rt[0].image) as mv:
        assert mv.shape == (img0.height, img0.width, 4)
        assert mv.readonly
    with memoryview(gif_seq[0].image) as gmv:
        assert gmv.shape == (gif_seq.height, gif_seq.width, 4)

    # Multi-page TIFF round-trip (including mixed-size pages via bounding canvas).
    tiny = libimg.open(fixtures / "sample_1x1.png", strict)
    tiff_seq = libimg.ImageSequence([libimg.ImageFrame(img0), libimg.ImageFrame(tiny)])
    assert tiff_seq.dimensions == (img0.width, img0.height)
    tiff_bytes = libimg.encode_frames(tiff_seq, "tiff", strict)
    tiff_rt = libimg.decode_frames(tiff_bytes, strict)
    assert len(tiff_rt) == 2
    assert tiff_rt[0].image.to_bytes() == img0.to_bytes()
    assert tiff_rt[1].image.dimensions == (1, 1)
    assert tiff_rt[1].image.to_bytes() == tiny.to_bytes()

    # Infinite loop_count=None round-trip via GIF and WebP.
    inf_seq = libimg.ImageSequence(
        [libimg.ImageFrame(img0, delay_ms=50), libimg.ImageFrame(img1, delay_ms=50)],
        loop_count=None,
    )
    assert inf_seq.loop_count is None
    for fmt in ("gif", "webp"):
        enc = libimg.encode_frames(inf_seq, fmt, strict)
        rt = libimg.decode_frames(enc, strict)
        assert len(rt) == 2
        assert rt.loop_count is None

    # Budget and error paths.
    one_frame = strict.replace(max_frames=1)
    assert_raises(MemoryError, libimg.encode_frames, seq, "apng", one_frame)
    assert_raises(MemoryError, libimg.decode_frames, apng, one_frame)
    tight_live = strict.replace(max_live_bytes=len(img0.to_bytes()) + 16)
    assert_raises(MemoryError, libimg.encode_frames, seq, "apng", tight_live)
    bomb_bytes = (fixtures / "b1_bomb.png").read_bytes()
    assert_raises(MemoryError, libimg.decode_frames, bomb_bytes, strict)
    assert_raises(ValueError, libimg.decode_frames, b"", strict)
    assert_raises(NotImplementedError, libimg.encode_frames, seq, "jpeg", strict)
    assert_raises(NotImplementedError, libimg.encode_frames, seq, "nope", strict)
    assert_raises(TypeError, libimg.decode_frames, "not-bytes", strict)


def main() -> None:
    fixtures = Path(sys.argv[1])
    staged_so = Path(sys.argv[2])
    pyproject = Path(sys.argv[3])
    version = sys.argv[4]

    assert os.environ.get("PYTHONPATH")
    test_module_and_pyproject(staged_so, pyproject, version)
    test_resource_budget()
    test_buffer_protocol(fixtures)
    test_codecs_and_io(fixtures)
    test_pipeline_parity(fixtures)
    test_m6_metadata_color_and_codecs(fixtures)
    test_m9_sequences(fixtures)
    test_multithreaded_gil_released_execution(fixtures)
    print("PYTHON_API_SMOKE_OK")


if __name__ == "__main__":
    main()
