#![cfg(feature = "ai")]

//! Facade wiring test for the opt-in `libimg` `ai` feature (M27 Wave 1/4).

#[test]
fn libimg_ai_facade_reexport_and_feature_forwarding() {
    assert_eq!(libimg::ai::simd_compiled(), cfg!(feature = "simd"));
    assert_eq!(libimg::ai::wgpu_compiled(), cfg!(feature = "wgpu"));
    #[cfg(feature = "wgpu")]
    {
        let validated = libimg::wgpu::validate_all_tensor_shaders().unwrap();
        assert_eq!(validated.len(), libimg::wgpu::ALL_TENSOR_SHADERS.len());
        #[cfg(not(target_arch = "wasm32"))]
        {
            fn assert_backend_trait<B: libimg::ai::VisionModelBackend + Clone + Send + Sync>() {}
            assert_backend_trait::<libimg::ai::WgpuVisionBackend>();
        }
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        assert_eq!(
            libimg::ai::DEFAULT_AI_WORKERS,
            libimg::ops::DEFAULT_GRADE_WORKERS
        );
        assert_eq!(libimg::ai::MAX_AI_WORKERS, libimg::ops::MAX_GRADE_WORKERS);
    }

    let hal = libimg::CpuBackend::new_simd();
    let ai_be = libimg::ai::CpuVisionBackend::from_cpu_backend(&hal);
    assert_eq!(ai_be.simd_enabled(), cfg!(feature = "simd"));

    let q = libimg::ai::l2_normalize(&[3.0, 4.0]).unwrap();
    let cands = [0.0f32, 1.0, 0.6, 0.8];
    let top = libimg::ai::cosine_top_k(&q, &cands, 1).unwrap();
    assert_eq!(top.len(), 1);
    assert_eq!(top[0].index, 1);
    assert!((top[0].score - 1.0).abs() < 1e-6);
}
