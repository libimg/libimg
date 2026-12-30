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

    // M27 Wave 3 facade re-exports: tokenizer, provider selector, TextEmbedder.
    let budget = libimg::core::ResourceBudget::strict();
    let tok = libimg::ai::ClipBpeTokenizer::from_byte_level_merges(
        [("h", "i</w>")],
        libimg::ai::ClipTokenizerConfig::default().with_context_length(8),
        &budget,
    )
    .unwrap();
    let batch = tok.encode("Hi", &budget).unwrap();
    assert_eq!(batch.token_lengths, [3]);
    assert_eq!(
        libimg::ai::BackendSelector::probe(&libimg::TargetCapabilities::portable_default())
            .selected,
        libimg::ai::ProviderKind::CpuScalar
    );
    fn assert_text_embedder<T: libimg::ai::TextEmbedder + Send + Sync>() {}
    assert_text_embedder::<libimg::ai::GraphTextEmbedder<libimg::ai::SelectedBackend>>();

    #[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
    if let Some(info) = libimg::wgpu::probe_default_adapter() {
        let caps = libimg::TargetCapabilities::detect()
            .with_gpu(libimg::gpu_capabilities_from_adapter(&info));
        let sel = libimg::ai::BackendSelector::new()
            .with_policy(libimg::ai::ProviderPolicy::prefer_gpu().with_allow_software_gpu(true))
            .select(&caps)
            .unwrap();
        assert_eq!(sel.selected, libimg::ai::ProviderKind::Wgpu);
    }
}
