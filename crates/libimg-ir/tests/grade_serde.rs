#![forbid(unsafe_code)]
#![cfg(not(target_arch = "wasm32"))]

use libimg_core::ResourceBudget;
use libimg_ops::{
    ChannelCurves, ClutInterpolation, ColorGradeParams, CubeLut, Curve1D, HueBandAdjust,
    HueBandDelta, LiftGammaGain, Lut1D, Lut3dlOptions, LutApplyOptions, LutBakeOptions,
    LutColorSpace, LutShaper1D, MAX_CSP_METADATA_BYTES, PointwiseGradeChain, ShapedLut,
    ToneCurve1D, ZoneGrade, parse_csp_lut,
};

#[test]
fn pointwise_grade_chain_and_luts_serde_roundtrip_and_reject_invalid() {
    let budget = ResourceBudget::default();
    let lut = CubeLut::identity_3d(2, &budget)
        .unwrap()
        .with_title(Some("unit"))
        .unwrap()
        .with_color_space(Some(LutColorSpace::Srgb));
    let mut hb = HueBandAdjust::default();
    hb.bands[0] = HueBandDelta {
        hue_shift_deg: 12.5,
        sat_scale: 1.25,
        luma_shift: -0.05,
    };
    let chain = PointwiseGradeChain::from_params(ColorGradeParams {
        exposure_ev: 0.5,
        zones: ZoneGrade {
            shadows: LiftGammaGain {
                lift: [0.02, 0.0, 0.04],
                gamma: [0.9, 1.0, 1.1],
                ..Default::default()
            },
            ..Default::default()
        },
        hue_bands: hb,
        curves: ChannelCurves {
            master: Some(Curve1D::Tone(ToneCurve1D {
                color_space: LutColorSpace::Srgb,
                points: vec![[0.0, 0.0], [0.5, 0.6], [1.0, 1.0]],
            })),
            red: Some(Curve1D::Lut(Lut1D::new(vec![0.0, 0.5, 1.0]).unwrap())),
            ..Default::default()
        },
        lut_options: LutApplyOptions {
            interpolation: ClutInterpolation::Trilinear,
            color_space: LutColorSpace::Srgb,
            strength: 0.75,
        },
        ..Default::default()
    })
    .with_lut(Some(lut));

    let json = serde_json::to_string(&chain).unwrap();
    let rt: PointwiseGradeChain = serde_json::from_str(&json).unwrap();
    assert_eq!(rt, chain);
    rt.validate().unwrap();

    // Defaults deserialize cleanly from `{}`.
    let empty: PointwiseGradeChain = serde_json::from_str("{}").unwrap();
    assert!(empty.is_identity());

    let shaped = parse_csp_lut(
        b"CSPLUTV100\n1D\nBEGIN METADATA\nk=v\nEND METADATA\n\
          2\n0 1\n0 1\n2\n0 1\n0 1\n2\n0 1\n0 1\n2\n0 0 0\n1 1 1\n",
        &budget,
    )
    .unwrap();
    let sjson = serde_json::to_string(&shaped).unwrap();
    let srt: ShapedLut = serde_json::from_str(&sjson).unwrap();
    assert_eq!(srt, shaped);

    let o3 = Lut3dlOptions {
        input_bit_depth: Some(10),
        output_bit_depth: Some(12),
    };
    assert_eq!(
        serde_json::from_str::<Lut3dlOptions>(&serde_json::to_string(&o3).unwrap()).unwrap(),
        o3
    );
    let ob = LutBakeOptions::default();
    assert_eq!(
        serde_json::from_str::<LutBakeOptions>(&serde_json::to_string(&ob).unwrap()).unwrap(),
        ob
    );

    // Malformed CubeLut wire payloads fail closed during Deserialize.
    for bad in [
        r#"{"kind":"one_d","size":1,"domain_min":[0,0,0],"domain_max":[1,1,1],"entries":[[0,0,0]]}"#,
        r#"{"kind":"one_d","size":2,"domain_min":[0,0,0],"domain_max":[1,1,1],"entries":[[0,0,0]]}"#,
        r#"{"kind":"one_d","size":2,"domain_min":[1,0,0],"domain_max":[0,1,1],"entries":[[0,0,0],[1,1,1]]}"#,
        r#"{"kind":"one_d","size":2,"title":"bad\"q","domain_min":[0,0,0],"domain_max":[1,1,1],"entries":[[0,0,0],[1,1,1]]}"#,
    ] {
        assert!(serde_json::from_str::<CubeLut>(bad).is_err(), "bad={bad}");
    }

    // Malformed LutShaper1D, ShapedLut metadata, and LutApplyOptions.
    for bad in [
        r#"{"inputs":[0.0],"outputs":[0.0]}"#,
        r#"{"inputs":[0.0,1.0],"outputs":[0.0]}"#,
        r#"{"inputs":[0.5,0.5],"outputs":[0.0,1.0]}"#,
    ] {
        assert!(
            serde_json::from_str::<LutShaper1D>(bad).is_err(),
            "bad={bad}"
        );
    }
    let mut val: serde_json::Value = serde_json::from_str(&sjson).unwrap();
    val["metadata"] = serde_json::json!(["x".repeat(MAX_CSP_METADATA_BYTES as usize + 1)]);
    assert!(serde_json::from_value::<ShapedLut>(val).is_err());
    // Bounded metadata visitor also rejects excessive empty-string line counts.
    let mut val_empty: serde_json::Value = serde_json::from_str(&sjson).unwrap();
    let too_many_lines = (MAX_CSP_METADATA_BYTES as usize / core::mem::size_of::<String>()) + 1;
    val_empty["metadata"] = serde_json::json!(vec![""; too_many_lines]);
    assert!(serde_json::from_value::<ShapedLut>(val_empty).is_err());
    // Bounded pre-LUT visitor rejects > MAX_CSP_PRELUT_SIZE knots.
    let over_knots = vec![0.0f32; libimg_ops::MAX_CSP_PRELUT_SIZE + 1];
    let bad_shaper = serde_json::json!({ "inputs": over_knots, "outputs": [0.0, 1.0] });
    assert!(serde_json::from_value::<LutShaper1D>(bad_shaper).is_err());
    assert!(serde_json::from_str::<LutApplyOptions>(r#"{"interpolation":"cubic"}"#).is_err());
}

#[test]
fn blend_modes_and_masks_serde_roundtrip() {
    use libimg_core::AlphaMode;
    use libimg_ops::{
        BlendMode, BlendOptions, ColorRangeMask, GuidedEdgeRefine, LinearGradientMask,
        LuminosityRangeMask, MaskFalloff, MaskSpec, RadialGradientMask, TileMaskCoverage,
    };

    for &mode in &BlendMode::ALL {
        let s = serde_json::to_string(&mode).unwrap();
        let back: BlendMode = serde_json::from_str(&s).unwrap();
        assert_eq!(back, mode);
    }
    assert_eq!(
        serde_json::from_str::<BlendMode>(r#""add""#).unwrap(),
        BlendMode::LinearDodge
    );
    assert!(serde_json::from_str::<BlendMode>(r#""dissolve""#).is_err());

    let opts = BlendOptions::new(BlendMode::SoftLight)
        .with_opacity(0.625)
        .with_alpha_mode(AlphaMode::Premultiplied);
    let ojson = serde_json::to_string(&opts).unwrap();
    assert_eq!(serde_json::from_str::<BlendOptions>(&ojson).unwrap(), opts);
    assert_eq!(
        serde_json::from_str::<BlendOptions>("{}").unwrap(),
        BlendOptions::default()
    );
    assert!(
        serde_json::from_str::<BlendOptions>(r#"{"opacity":1.5}"#)
            .unwrap()
            .validate()
            .is_err()
    );

    let specs = [
        MaskSpec::Linear(LinearGradientMask {
            start: [10.0, 20.0],
            end: [110.0, 220.0],
            feather: 0.5,
            falloff: MaskFalloff::Linear,
            invert: true,
        }),
        MaskSpec::Radial(RadialGradientMask {
            center: [64.0, 64.0],
            radii: [32.0, 16.0],
            rotation_rad: 0.75,
            feather: 0.25,
            falloff: MaskFalloff::Smoothstep,
            invert: false,
        }),
        MaskSpec::Luminosity(LuminosityRangeMask {
            lo: 0.125,
            hi: 0.875,
            feather: 0.25,
            invert: true,
        }),
        MaskSpec::ColorRange(ColorRangeMask {
            target_oklab: [0.5, 0.125, -0.0625],
            distance_tolerance: 0.25,
            chroma_tolerance: 0.125,
            hue_tolerance_deg: 30.0,
            smoothness: 0.125,
            invert: false,
        }),
    ];
    for spec in specs {
        let s = serde_json::to_string(&spec).unwrap();
        let back: MaskSpec = serde_json::from_str(&s).unwrap();
        assert_eq!(back, spec);
        back.validate().unwrap();
    }

    let gr = GuidedEdgeRefine {
        radius: 12,
        eps: 0.0025,
    };
    let gjson = serde_json::to_string(&gr).unwrap();
    assert_eq!(
        serde_json::from_str::<GuidedEdgeRefine>(&gjson).unwrap(),
        gr
    );

    for cov in [
        TileMaskCoverage::Empty,
        TileMaskCoverage::Uniform(0.5),
        TileMaskCoverage::Partial,
    ] {
        let s = serde_json::to_string(&cov).unwrap();
        let back: TileMaskCoverage = serde_json::from_str(&s).unwrap();
        assert_eq!(back, cov);
        back.validate().unwrap();
    }
    assert!(
        serde_json::from_str::<TileMaskCoverage>(r#"{"uniform":0.0}"#)
            .unwrap()
            .validate()
            .is_err()
    );
    assert!(
        serde_json::from_str::<TileMaskCoverage>(r#"{"uniform":1.5}"#)
            .unwrap()
            .validate()
            .is_err()
    );
}

#[test]
fn spatial_fx_serde_roundtrip_and_validate() {
    use libimg_ops::{
        BandpassDetail, BilateralFilter, GuidedFilter, HighPass, MedianFilter, MotionBlur,
        RadialBlur, SpatialFx, UnsharpMask,
    };

    let variants = [
        SpatialFx::Guided(GuidedFilter {
            radius: 6,
            eps: 0.005,
            detail_gain: 1.25,
        }),
        SpatialFx::Bilateral(BilateralFilter {
            radius: 4,
            sigma_spatial: 2.0,
            sigma_range: 0.15,
        }),
        SpatialFx::Bandpass(BandpassDetail::three_band(1.0, 2.5, 6.0, 1.5, 0.8, 1.1)),
        SpatialFx::UnsharpMask(UnsharpMask {
            radius: 1.5,
            amount: 1.2,
            threshold: 0.03,
        }),
        SpatialFx::HighPass(HighPass {
            radius: 2.0,
            contrast: 1.5,
        }),
        SpatialFx::Median(MedianFilter { radius: 2 }),
        SpatialFx::MotionBlur(MotionBlur {
            angle_rad: 0.5,
            distance: 12.0,
        }),
        SpatialFx::RadialBlur(RadialBlur {
            center: [0.25, 0.75],
            zoom: 0.3,
            spin_rad: -0.2,
            steps: 11,
        }),
    ];
    for fx in variants {
        fx.validate().unwrap();
        let json = serde_json::to_string(&fx).unwrap();
        let back: SpatialFx = serde_json::from_str(&json).unwrap();
        assert_eq!(back, fx);
        back.validate().unwrap();
    }
    assert!(
        serde_json::from_str::<MedianFilter>(r#"{"radius":99}"#)
            .unwrap()
            .validate()
            .is_err()
    );
    assert!(
        serde_json::from_str::<RadialBlur>(r#"{"steps":0}"#)
            .unwrap()
            .validate()
            .is_err()
    );
}
