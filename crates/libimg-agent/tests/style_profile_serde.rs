#![cfg(not(target_arch = "wasm32"))]

use libimg::raw::{HighlightRecoveryMode, HighlightRecoveryParams};
use libimg::{
    AdaptiveApplyMode, ClarityStage, ColorMatchOptions, GrainStage, HalationStage, LookFitOptions,
    LutColorSpace, ResourceBudget, SharpenStage, StyleProfile, VignetteStage, evaluate_color_match,
    fit_look_from_patches,
};

#[test]
fn style_profile_and_color_match_report_json_roundtrip() {
    let budget = ResourceBudget::default();
    let mut src = Vec::new();
    let mut tgt = Vec::new();
    for i in 0..12 {
        let v = (i as f32) / 11.0;
        src.push([v, v * 0.85, v * 0.7]);
        tgt.push([v * 0.9, v * 0.8, v * 0.72]);
    }
    let fitted = fit_look_from_patches(
        &src,
        &tgt,
        LutColorSpace::LinearSrgb,
        &LookFitOptions {
            lut_size: 17,
            ..LookFitOptions::single_pair()
        },
        &budget,
    )
    .unwrap();
    let mut profile = StyleProfile::from_fitted_look(
        &fitted,
        HighlightRecoveryParams {
            mode: HighlightRecoveryMode::Lch,
            threshold: 0.98,
            strength: 1.0,
        },
        AdaptiveApplyMode::SceneAdaptive,
    );

    // Minimal JSON omits reserved Stage 3/5/6 keys and roundtrips losslessly.
    let json_min = serde_json::to_string_pretty(&profile).unwrap();
    assert!(!json_min.contains("\"vignette\""));
    assert!(!json_min.contains("\"halation\""));
    assert!(!json_min.contains("\"clarity\""));
    assert!(!json_min.contains("\"sharpen\""));
    assert!(!json_min.contains("\"grain\""));
    let back_min: StyleProfile = serde_json::from_str(&json_min).unwrap();
    back_min.validate().unwrap();
    assert_eq!(back_min, profile);

    // Populated Stage 3/5/6 JSON roundtrip matches TOML roundtrip.
    profile.name = Some("JSON/TOML Parity".to_owned());
    profile.vignette = Some(VignetteStage {
        k2: -0.25,
        k4: 0.05,
        center: [0.5, 0.5],
    });
    profile.halation = Some(HalationStage {
        threshold: 0.85,
        bloom_strength: 0.2,
        bloom_radius: 10.0,
        halation_strength: 0.08,
        halation_radius: 5.0,
        tint: [1.0, 0.25, 0.05],
    });
    profile.clarity = Some(ClarityStage {
        amount: 0.15,
        radius: 8.0,
        edge_eps: 0.04,
    });
    profile.sharpen = Some(SharpenStage {
        amount: 0.3,
        radius: 1.0,
        threshold: 0.01,
    });
    profile.grain = Some(GrainStage {
        strength: 0.04,
        size: 1.25,
        shadow_weight: 1.1,
        midtone_weight: 1.0,
        highlight_weight: 0.5,
        chroma_ratio: 0.1,
        seed: u32::MAX,
    });
    let json_full = serde_json::to_string_pretty(&profile).unwrap();
    let back_json: StyleProfile = serde_json::from_str(&json_full).unwrap();
    let back_toml = StyleProfile::from_toml_str(&profile.to_toml_string().unwrap()).unwrap();
    assert_eq!(back_json, profile);
    assert_eq!(back_json, back_toml);

    // LookFitOptions & StyleApplyOptions default cleanly when new spatial keys are omitted.
    let legacy_opts = serde_json::json!({
        "lut_size": 33,
        "color_space": "srgb",
        "fit_parametric": true,
        "smoothness": 0.6,
        "identity_weight": 0.08,
        "enforce_monotonic": true,
        "tone_curve_knots": 33,
        "min_samples": 8,
        "max_samples_per_pair": 131072,
        "clip_threshold": 0.995
    });
    let parsed_opts: LookFitOptions = serde_json::from_value(legacy_opts).unwrap();
    assert!(parsed_opts.fit_spatial);
    assert_eq!(parsed_opts.grain_seed, 0);
    let apply_js = serde_json::to_string(&libimg::StyleApplyOptions::default()).unwrap();
    assert!(!apply_js.contains("grain_seed"));
    let apply_back: libimg::StyleApplyOptions = serde_json::from_str(&apply_js).unwrap();
    assert_eq!(apply_back, libimg::StyleApplyOptions::default());

    // ColorMatchReport roundtrips in JSON for both exact (psnr_db = None) and non-zero MSE.
    for (p, t) in [(&src, &src), (&src, &tgt)] {
        let rep = evaluate_color_match(
            p,
            t,
            ColorMatchOptions {
                include_residuals: true,
                ..ColorMatchOptions::default()
            },
            &budget,
        )
        .unwrap();
        let js = serde_json::to_string(&rep).unwrap();
        let back: libimg::ColorMatchReport = serde_json::from_str(&js).unwrap();
        assert_eq!(back, rep);
    }
}

#[test]
fn geometry_transform_and_crop_spec_json_roundtrip() {
    use libimg::{
        BorderMode, CropRect, CropSpec, GeometryTransform, Homography, Keystone, RadialDistortion,
        ResampleFilter,
    };

    // Empty JSON object deserializes to exact defaults, and optional fields are omitted.
    let from_empty: GeometryTransform = serde_json::from_str("{}").unwrap();
    assert_eq!(from_empty, GeometryTransform::default());
    let js_def = serde_json::to_string(&from_empty).unwrap();
    assert!(!js_def.contains("\"homography\""));
    assert!(!js_def.contains("\"output_size\""));
    assert!(!js_def.contains("\"crop\""));

    for crop in [
        CropSpec::Pixels(CropRect::new(10, 20, 300, 200)),
        CropSpec::Normalized {
            x: 0.1,
            y: 0.2,
            width: 0.5,
            height: 0.6,
        },
        CropSpec::Aspect {
            aspect_w: 4,
            aspect_h: 5,
            anchor: [0.5, 0.25],
            offset: [-0.05, 0.1],
        },
    ] {
        let tf = GeometryTransform {
            distortion: RadialDistortion {
                k1: -0.18,
                k2: 0.03,
                center: [0.49, 0.51],
            },
            keystone: Keystone {
                vertical_deg: 12.5,
                horizontal_deg: -4.0,
                focal: 1.25,
            },
            homography: Some(
                Homography::new([[1.0, 0.0, 4.0], [0.0, 1.0, -2.0], [0.0, 0.0, 1.0]]).unwrap(),
            ),
            rotate_deg: -2.25,
            scale: 1.1,
            output_size: Some((800, 600)),
            auto_crop: true,
            crop: Some(crop),
            filter: ResampleFilter::Lanczos3,
            border: BorderMode::Reflect,
        };
        tf.validate().unwrap();
        let js = serde_json::to_string(&tf).unwrap();
        let back: GeometryTransform = serde_json::from_str(&js).unwrap();
        assert_eq!(back, tf);
    }

    // Minimal aspect JSON defaults `anchor` to `[0.5, 0.5]` and `offset` to `[0.0, 0.0]`.
    let aspect_min: CropSpec =
        serde_json::from_str(r#"{"kind":"aspect","aspect_w":16,"aspect_h":9}"#).unwrap();
    assert_eq!(aspect_min, CropSpec::aspect(16, 9));
}
