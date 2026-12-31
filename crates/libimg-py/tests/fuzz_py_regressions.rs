#![forbid(unsafe_code)]

//! Deterministic replay of `fuzz/corpus/fuzz_wasm_ffi_py` through the real
//! `libimg_py` PyO3 module and PEP 3118 `memoryview` buffer protocol.

use std::fs;
use std::path::PathBuf;

use pyo3::exceptions::PyAttributeError;
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyBytes, PyDict, PyMemoryView, PyModule, PySlice};

fn corpus_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fuzz/corpus/fuzz_wasm_ffi_py")
}

#[test]
fn replay_fuzz_py_corpus_and_buffer_protocol() {
    let mut entries: Vec<PathBuf> = fs::read_dir(corpus_dir())
        .expect("read fuzz_wasm_ffi_py corpus")
        .map(|e| e.expect("entry").path())
        .filter(|p| p.is_file())
        .collect();
    entries.sort();
    assert!(entries.len() >= 15);

    Python::initialize();
    Python::attach(|py| {
        let m = PyModule::new(py, "libimg").expect("create PyModule");
        libimg_py::libimg(&m).expect("register libimg_py");

        let rb_cls = m.getattr("ResourceBudget").unwrap();
        let kw = PyDict::new(py);
        kw.set_item("max_width", 64u32).unwrap();
        kw.set_item("max_height", 64u32).unwrap();
        kw.set_item("max_pixels", 4096u64).unwrap();
        kw.set_item("max_live_bytes", 256u64 * 1024).unwrap();
        kw.set_item("max_total_bytes", 512u64 * 1024).unwrap();
        kw.set_item("max_frames", 4u32).unwrap();
        kw.set_item("max_bytes_read", 128u64 * 1024).unwrap();
        kw.set_item("max_metadata_bytes", 64u64 * 1024).unwrap();
        let budget = rb_cls.call((), Some(&kw)).unwrap();

        let mut decoded_ok = 0usize;
        for (idx, path) in entries.iter().enumerate() {
            let data = fs::read(path).unwrap();
            let py_bytes = PyBytes::new(py, &data);
            let py_ba = PyByteArray::new(py, &data);
            let mv = PyMemoryView::from(&py_bytes).unwrap();
            let sliced = mv
                .get_item(PySlice::new(py, 0, data.len() as isize, 2))
                .unwrap();

            for obj in [
                py_bytes.as_any(),
                py_ba.as_any(),
                mv.as_any(),
                sliced.as_any(),
            ] {
                let _ = m.call_method1("probe", (obj, &budget));
            }
            if let Ok(img) = m.call_method1("decode", (&py_bytes, &budget)) {
                decoded_ok += 1;
                let view = PyMemoryView::from(&img).expect("PEP 3118 memoryview");
                assert!(view.getattr("readonly").unwrap().extract::<bool>().unwrap());
                let _ = view.getattr("shape").unwrap();
                let _ = view.getattr("format").unwrap();
                view.call_method0("release").unwrap();
                let pipe = m
                    .call_method1("Pipeline", (&img, &budget))
                    .expect("Pipeline(img, budget)");
                for icc_obj in [
                    py_bytes.as_any(),
                    py_ba.as_any(),
                    mv.as_any(),
                    sliced.as_any(),
                ] {
                    if let Err(err) = pipe.call_method1("convert_icc", (icc_obj,)) {
                        assert!(
                            !err.is_instance_of::<PyAttributeError>(py),
                            "Pipeline.convert_icc must exist: {err}"
                        );
                    }
                }
                let _ = m.call_method1("encode", (&img, "png"));
            }
            let fmt = std::str::from_utf8(&data[..data.len().min(16)]).unwrap_or("png");
            let _ = m.call_method1("decode_as", (&py_bytes, fmt, &budget));
            let _ = m.call_method1("decode_frames", (&py_bytes, &budget));

            if let Ok(text) = std::str::from_utf8(&data)
                && text.len() <= 24
            {
                let bad_kw = PyDict::new(py);
                if idx % 2 == 0 {
                    bad_kw.set_item(text, true).unwrap();
                } else {
                    bad_kw.set_item(text, -1i64).unwrap();
                }
                assert!(rb_cls.call((), Some(&bad_kw)).is_err());
            }
        }
        assert!(
            decoded_ok >= 4,
            "expected >= 4 valid image seeds, got {decoded_ok}"
        );

        // Dimension bomb must fail closed with MemoryError (BudgetExceeded).
        let bomb = fs::read(corpus_dir().join("img_bomb.ppm")).unwrap();
        let err = m
            .call_method1("decode", (PyBytes::new(py, &bomb), &budget))
            .unwrap_err();
        assert!(err.is_instance_of::<pyo3::exceptions::PyMemoryError>(py));
    });
}
