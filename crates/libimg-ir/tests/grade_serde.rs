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
