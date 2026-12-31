#![cfg(not(target_arch = "wasm32"))]
#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::io::{Cursor, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

use libimg::ops::color::linear_to_srgb_channel;
use libimg::raw::{
    DevelopParams, RawMosaicBuffer, bayer_channel_at, decode_dng, develop_raw_pixels_with_simd,
    encode_dng_simple,
};
use libimg::{
    BitDepth, CfaPattern, CodecFormat, ColorInfo, DecodeCapabilities, DecodedImage, ImageSpec,
    ImgContext, LutColorSpace, PixelFormat, ResourceBudget, StyleProfile, TransferFn,
    parse_cube_lut,
};
use libimg_agent::{
    AgentContext, ApplyModeArg, ApplyStyleReport, DAG_SCHEMA_VERSION, DagApplyStyleOp,
    FitStyleReport, GeometryReport, GeometrySpec, MAX_MCP_RESPONSE_BYTES, MAX_STYLE_FIT_PAIRS,
    STYLE_APPLY_SCHEMA_VERSION, STYLE_FIT_SCHEMA_VERSION, StyleProfileFormat,
    build_registry_json_schema, run_mcp_stdio,
};
use serde_json::{Value, json};
use tempfile::TempDir;

fn libimg_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_img"))
}

fn run_cli(args: &[&str]) -> Output {
    Command::new(libimg_bin())
        .arg("--json")
        .args(args)
        .output()
        .expect("spawn img binary")
}

fn run_cli_raw(args: &[&str]) -> Output {
    Command::new(libimg_bin())
        .env_remove("IMG_AGENT")
        .env_remove("LIBIMG_AGENT")
        .env_remove("IMG_FORMAT")
        .env_remove("LIBIMG_FORMAT")
        .args(args)
        .output()
        .expect("spawn img binary")
}

fn assert_cli_ok(out: &Output, label: &str) -> Value {
    assert!(
        out.status.success(),
        "{label} failed (status={:?})\nstdout: {}\nstderr: {}",
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    serde_json::from_slice(&out.stdout).unwrap_or_else(|e| {
        panic!(
            "{label}: invalid JSON stdout ({e}): {}",
            String::from_utf8_lossy(&out.stdout)
        )
    })
}

fn assert_cli_err(out: &Output, label: &str) {
    assert!(
        !out.status.success(),
        "{label} unexpectedly succeeded\nstdout: {}",
        String::from_utf8_lossy(&out.stdout)
    );
}

fn mcp_call(ctx: &AgentContext, name: &str, args: Value) -> Value {
    let req = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": { "name": name, "arguments": args }
    });
    let mut line = serde_json::to_string(&req).unwrap();
    line.push('\n');
    let mut out = Vec::new();
    run_mcp_stdio(ctx, Cursor::new(line.as_bytes()), &mut out).unwrap();
    assert!(out.len() <= MAX_MCP_RESPONSE_BYTES);
    serde_json::from_slice(&out).unwrap()
}

/// Build a smooth, colorful synthetic Bayer RGGB DNG and an aligned warm-graded
/// target image (JPEG or PNG) derived directly from its developed linear sRGB.
fn write_raw_target_pair(
    raw_path: &Path,
    target_path: &Path,
    target_fmt: CodecFormat,
    (w, h): (u32, u32),
    exposure_scale: f32,
) {
    let budget = ResourceBudget::default();
    let mut samples = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        let fy = (y as f32 + 0.5) / (h as f32);
        for x in 0..w {
            let fx = (x as f32 + 0.5) / (w as f32);
            let r = (0.04 + 0.72 * fx * fx + 0.08 * (1.0 - fy)) * exposure_scale;
            let g = (0.05 + 0.65 * fy + 0.10 * (fx * core::f32::consts::PI).sin()) * exposure_scale;
            let b = (0.06 + 0.60 * (1.0 - fx) * (0.3 + 0.7 * fy)) * exposure_scale;
            let rgb = [r.clamp(0.0, 0.92), g.clamp(0.0, 0.92), b.clamp(0.0, 0.92)];
            let ch = bayer_channel_at(CfaPattern::Rggb, x, y)
                .unwrap()
                .rgb_index();
            samples.push((rgb[ch] * 65535.0).round() as u16);
        }
    }
    let mosaic = RawMosaicBuffer::new(w, h, CfaPattern::Rggb, BitDepth::B16, samples).unwrap();
    let dng_bytes = encode_dng_simple(&mosaic).unwrap();
    std::fs::write(raw_path, &dng_bytes).unwrap();

    // Develop through the exact DNG decode path so the target is pixel-aligned.
    let dng = decode_dng(&dng_bytes, &budget).unwrap();
    let mut params = DevelopParams::from_dng_metadata(&dng.metadata, None).unwrap();
    params.clamp_output = false;
    let lin = develop_raw_pixels_with_simd(&dng.mosaic, &params, &budget, false).unwrap();

    // Apply a smooth warm, slightly lifted film-like grade (+0.3 EV, warm R/B, gentle S-curve).
    let ev = 0.30f32.exp2();
    let mut srgb_px = Vec::with_capacity(lin.len());
    for p in &lin {
        let lr = (p[0] * ev * 1.12).clamp(0.0, 1.0);
        let lg = (p[1] * ev * 1.00).clamp(0.0, 1.0);
        let lb = (p[2] * ev * 0.88).clamp(0.0, 1.0);
        let tone = |v: f32| -> f32 {
            let s = linear_to_srgb_channel(v).clamp(0.0, 1.0);
            let sc = s * s * (3.0 - 2.0 * s);
            (0.02 + 0.94 * (0.75 * s + 0.25 * sc)).clamp(0.0, 1.0)
        };
        srgb_px.push([tone(lr), tone(lg), tone(lb), 1.0]);
    }
    let mut spec = ImageSpec::new(w, h, PixelFormat::RGB8).unwrap();
    spec.color = ColorInfo::srgb();
    let img = DecodedImage::from_rgba_f32(spec, DecodeCapabilities::default(), &srgb_px).unwrap();
    let ctx = ImgContext::new(budget).unwrap();
    let encoded = ctx.encode_bytes(&img, target_fmt).unwrap();
    std::fs::write(target_path, &encoded).unwrap();
}

fn write_test_png(path: &Path, w: u32, h: u32) {
    let mut px = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        let fy = (y as f32 + 0.5) / (h as f32);
        for x in 0..w {
            let fx = (x as f32 + 0.5) / (w as f32);
            // Include a bright center highlight spot so halation is exercised.
            let dx = fx - 0.5;
            let dy = fy - 0.5;
            if dx * dx + dy * dy < 0.01 {
                px.push([1.0, 1.0, 1.0, 1.0]);
            } else {
                px.push([0.2 + 0.5 * fx, 0.25 + 0.4 * fy, 0.3 + 0.3 * (1.0 - fx), 1.0]);
            }
        }
    }
    let mut spec = ImageSpec::new(w, h, PixelFormat::RGBA8).unwrap();
    spec.color = ColorInfo::srgb();
    let img = DecodedImage::from_rgba_f32(spec, DecodeCapabilities::default(), &px).unwrap();
    let ctx = ImgContext::new(ResourceBudget::default()).unwrap();
    std::fs::write(path, ctx.encode_bytes(&img, CodecFormat::Png).unwrap()).unwrap();
}

fn mean_rgb(path: &Path) -> [f64; 3] {
    let ctx = ImgContext::new(ResourceBudget::default()).unwrap();
    let img = ctx.open(path).unwrap();
    let px = img.to_rgba_f32().unwrap();
    let mut sum = [0.0f64; 3];
    for p in &px {
        sum[0] += f64::from(p[0]);
        sum[1] += f64::from(p[1]);
        sum[2] += f64::from(p[2]);
    }
    let n = px.len() as f64;
    [sum[0] / n, sum[1] / n, sum[2] / n]
}

#[test]
fn cli_fit_style_single_and_multi_pair_toml_json_and_cube() {
    let dir = TempDir::new().unwrap();
    let r1 = dir.path().join("r1.dng");
    let t1_jpg = dir.path().join("t1.jpg");
    let t1_png = dir.path().join("t1.png");
    let r2 = dir.path().join("r2.dng");
    let t2_png = dir.path().join("t2.png");
    write_raw_target_pair(&r1, &t1_jpg, CodecFormat::Jpeg, (64, 48), 0.9);
    write_raw_target_pair(&r1, &t1_png, CodecFormat::Png, (64, 48), 0.9);
    write_raw_target_pair(&r2, &t2_png, CodecFormat::Png, (64, 48), 0.55);

    // 1. Single-pair TOML + sibling SHA-256-linked residual .cube LUT.
    let prof_toml = dir.path().join("look.toml");
    let cube_path = dir.path().join("look.cube");
    let out = run_cli(&[
        "fit-style",
        "--pair",
        r1.to_str().unwrap(),
        t1_jpg.to_str().unwrap(),
        "-o",
        prof_toml.to_str().unwrap(),
        "--cube",
        cube_path.to_str().unwrap(),
        "--lut-size",
        "17",
        "--name",
        "Warm Exemplar",
        "--grain-seed",
        "42",
    ]);
    let val = assert_cli_ok(&out, "fit-style 1-pair toml+cube");
    let rep: FitStyleReport = serde_json::from_value(val).unwrap();
    assert_eq!(rep.schema_version, STYLE_FIT_SCHEMA_VERSION);
    assert_eq!(rep.profile_format, StyleProfileFormat::Toml);
    assert_eq!(rep.pair_count, 1);
    assert_eq!(rep.default_apply_mode, ApplyModeArg::SceneAdaptive);
    assert!(rep.residual_lut_linked);
    assert!(rep.stages.residual_lut);
    assert_eq!(rep.stages.lut_size, 17);
    assert!(
        rep.mean_de2000.is_finite() && rep.mean_de2000 < 5.0,
        "de={}",
        rep.mean_de2000
    );
    assert!(
        rep.psnr_db.is_some_and(|p| p.is_finite() && p > 25.0),
        "psnr={:?}",
        rep.psnr_db
    );
    assert!(rep.learned_ev_delta.is_finite());
    assert!(rep.reference_source_headroom.valid_pixels == 64 * 48);
    assert!(rep.target_headroom.valid_pixels == 64 * 48);
    assert!(rep.cube_bytes.unwrap() > 0);
    assert_eq!(rep.cube_sha256.as_ref().unwrap().len(), 64);

    let budget = ResourceBudget::default();
    let cube_bytes = std::fs::read(&cube_path).unwrap();
    let parsed_cube = parse_cube_lut(&cube_bytes, &budget).unwrap();
    assert_eq!(parsed_cube.size(), 17);
    assert_eq!(parsed_cube.color_space(), Some(LutColorSpace::Srgb));

    let prof = StyleProfile::from_toml_str(&std::fs::read_to_string(&prof_toml).unwrap()).unwrap();
    assert_eq!(prof.name.as_deref(), Some("Warm Exemplar"));
    assert_eq!(prof.residual_lut_path.as_deref(), Some("look.cube"));
    assert!(prof.color_grade.residual_lut.unwrap().digest.is_some());

    // 2. Multi-pair JSON without --cube stays self-contained & directly applicable.
    let prof_json = dir.path().join("look2.json");
    let out2 = run_cli(&[
        "fit-style",
        "--pair",
        r1.to_str().unwrap(),
        t1_png.to_str().unwrap(),
        "--pair",
        r2.to_str().unwrap(),
        t2_png.to_str().unwrap(),
        "-o",
        prof_json.to_str().unwrap(),
        "--lut-size",
        "17",
        "--no-spatial",
    ]);
    let rep2: FitStyleReport =
        serde_json::from_value(assert_cli_ok(&out2, "fit-style 2-pair json")).unwrap();
    assert_eq!(rep2.profile_format, StyleProfileFormat::Json);
    assert_eq!(rep2.pair_count, 2);
    assert_eq!(rep2.pairs.len(), 2);
    assert_eq!(rep2.default_apply_mode, ApplyModeArg::Static);
    assert!(!rep2.residual_lut_linked);
    assert!(!rep2.stages.residual_lut);
    assert!(rep2.stages.vignette.is_none());
    assert!(rep2.stages.halation.is_none());
    assert!(rep2.stages.clarity.is_none());
    assert!(rep2.stages.sharpen.is_none());
    assert!(rep2.stages.grain.is_none());
    assert!(rep2.mean_de2000 < 5.0, "2-pair de={}", rep2.mean_de2000);
    let prof2: StyleProfile =
        serde_json::from_str(&std::fs::read_to_string(&prof_json).unwrap()).unwrap();
    prof2.validate().unwrap();
    assert!(prof2.color_grade.residual_lut.is_none());
    assert!(prof2.residual_lut_path.is_none());

    let applied2 = dir.path().join("applied2.png");
    let app2 = run_cli(&[
        "apply-style",
        r1.to_str().unwrap(),
        "--profile",
        prof_json.to_str().unwrap(),
        "-o",
        applied2.to_str().unwrap(),
    ]);
    let app2_rep: ApplyStyleReport =
        serde_json::from_value(assert_cli_ok(&app2, "apply-style self-contained json")).unwrap();
    assert!(!app2_rep.active_stages.residual_lut);
    assert_eq!(app2_rep.mode, ApplyModeArg::Static);

    // 3. Non-sibling --cube does not record a traversing hint; requires explicit --cube.
    let sub_a = dir.path().join("profiles");
    let sub_b = dir.path().join("external_luts");
    let ext_prof = sub_a.join("ext.toml");
    let ext_cube = sub_b.join("ext.cube");
    let out3 = run_cli(&[
        "fit-style",
        "--pair",
        r1.to_str().unwrap(),
        t1_png.to_str().unwrap(),
        "-o",
        ext_prof.to_str().unwrap(),
        "--cube",
        ext_cube.to_str().unwrap(),
        "--lut-size",
        "17",
        "--no-spatial",
        "--mode",
        "highlights-only",
    ]);
    let rep3: FitStyleReport =
        serde_json::from_value(assert_cli_ok(&out3, "fit-style external cube")).unwrap();
    assert!(!rep3.residual_lut_linked);
    assert!(rep3.stages.residual_lut);
    assert_eq!(rep3.default_apply_mode, ApplyModeArg::HighlightsOnly);

    let ext_out = dir.path().join("ext_out.png");
    assert_cli_err(
        &run_cli(&[
            "apply-style",
            r1.to_str().unwrap(),
            "--profile",
            ext_prof.to_str().unwrap(),
            "-o",
            ext_out.to_str().unwrap(),
        ]),
        "apply-style missing explicit external cube",
    );
    assert!(!ext_out.exists());
    let human = run_cli_raw(&[
        "--format",
        "human",
        "apply-style",
        r1.to_str().unwrap(),
        "--profile",
        ext_prof.to_str().unwrap(),
        "--cube",
        ext_cube.to_str().unwrap(),
        "-o",
        ext_out.to_str().unwrap(),
    ]);
    assert!(
        human.status.success(),
        "{}",
        String::from_utf8_lossy(&human.stderr)
    );
    let human_txt = String::from_utf8_lossy(&human.stdout);
    assert!(!human.stdout.contains(&0x1b));
    assert!(
        human_txt.contains("64×48 → 64×48 · png") && human_txt.contains("stages"),
        "{human_txt}"
    );

    let fit_human_prof = dir.path().join("fit_human.toml");
    let fit_human = run_cli_raw(&[
        "fit-style",
        "--pair",
        r1.to_str().unwrap(),
        t1_png.to_str().unwrap(),
        "-o",
        fit_human_prof.to_str().unwrap(),
        "--lut-size",
        "17",
        "--no-spatial",
    ]);
    assert!(
        fit_human.status.success(),
        "{}",
        String::from_utf8_lossy(&fit_human.stderr)
    );
    let fit_txt = String::from_utf8_lossy(&fit_human.stdout);
    assert!(!fit_human.stdout.contains(&0x1b));
    assert!(
        fit_txt.contains("✓ 1 pair →") && fit_txt.contains("ΔE00") && fit_txt.contains("PSNR"),
        "{fit_txt}"
    );

    eprintln!(
        "CLI_FIT_STYLE 1pair_de={:.4} 1pair_psnr={:?} 1pair_ev={:+.3} 2pair_de={:.4} 2pair_psnr={:?}",
        rep.mean_de2000, rep.psnr_db, rep.learned_ev_delta, rep2.mean_de2000, rep2.psnr_db
    );
}

#[test]
fn cli_apply_style_editorial_and_geometry_overrides_and_determinism() {
    let dir = TempDir::new().unwrap();
    let r1 = dir.path().join("r1.dng");
    let t1 = dir.path().join("t1.jpg");
    write_raw_target_pair(&r1, &t1, CodecFormat::Jpeg, (80, 64), 0.75);

    let prof = dir.path().join("look.toml");
    let cube = dir.path().join("look.cube");
    assert_cli_ok(
        &run_cli(&[
            "fit-style",
            "--pair",
            r1.to_str().unwrap(),
            t1.to_str().unwrap(),
            "-o",
            prof.to_str().unwrap(),
            "--cube",
            cube.to_str().unwrap(),
            "--lut-size",
            "17",
            "--no-spatial",
        ]),
        "fit base",
    );

    // Linear EXR export vs sRGB PNG export.
    let out_exr = dir.path().join("styled.exr");
    let exr_rep: ApplyStyleReport = serde_json::from_value(assert_cli_ok(
        &run_cli(&[
            "apply-style",
            r1.to_str().unwrap(),
            "--profile",
            prof.to_str().unwrap(),
            "-o",
            out_exr.to_str().unwrap(),
        ]),
        "apply-style exr",
    ))
    .unwrap();
    assert_eq!(exr_rep.schema_version, STYLE_APPLY_SCHEMA_VERSION);
    assert!(exr_rep.input_is_raw);
    assert_eq!(exr_rep.output_transfer, "linear");
    assert!(exr_rep.active_stages.residual_lut);
    let ctx = ImgContext::new(ResourceBudget::default()).unwrap();
    let exr_img = ctx.open(&out_exr).unwrap();
    assert_eq!(exr_img.spec.color.transfer, TransferFn::Linear);

    // Full editorial + geometry override pass (and deterministic seed check).
    let run_full = |out_name: &str, seed: &str| -> ApplyStyleReport {
        let out_p = dir.path().join(out_name);
        let val = assert_cli_ok(
            &run_cli(&[
                "apply-style",
                r1.to_str().unwrap(),
                "--profile",
                prof.to_str().unwrap(),
                "-o",
                out_p.to_str().unwrap(),
                "--ev",
                "0.35",
                "--wb-temp",
                "600",
                "--wb-tint",
                "-10",
                "--vignette",
                "-0.3",
                "--halation",
                "0.15",
                "--clarity",
                "0.25",
                "--sharpen",
                "0.4",
                "--grain",
                "0.08",
                "--grain-seed",
                seed,
                "--keystone-v",
                "10",
                "--keystone-h",
                "-4",
                "--rotate",
                "-2.5",
                "--k1",
                "-0.1",
                "--k2",
                "0.02",
                "--auto-crop",
                "--aspect",
                "4:5",
                "--anchor",
                "top",
                "--offset",
                "0.0,0.05",
                "--filter",
                "lanczos3",
                "--border",
                "zero",
            ]),
            out_name,
        );
        serde_json::from_value(val).unwrap()
    };

    let a = run_full("full_a.png", "123");
    let b = run_full("full_b.png", "123");
    let c = run_full("full_c.png", "999");
    assert_eq!(a.output_transfer, "srgb");
    assert_eq!(
        a.output_sha256, b.output_sha256,
        "same seed must be bit-exact"
    );
    assert_ne!(
        a.output_sha256, c.output_sha256,
        "different grain seed must differ"
    );
    assert!(a.active_stages.vignette);
    assert!(
        a.active_stages.halation,
        "halation override must default radius > 0"
    );
    assert!(a.active_stages.residual_lut);
    assert!(a.active_stages.clarity);
    assert!(a.active_stages.sharpen);
    assert!(a.active_stages.grain);
    assert_eq!(a.active_stages.grain_seed, Some(123));
    let g = a.geometry.expect("geometry summary");
    assert!(g.auto_crop_rect.is_some());
    assert!(!g.is_identity_warp);
    let ratio = f64::from(a.output_width) / f64::from(a.output_height);
    assert!(
        (ratio - 0.8).abs() < 0.04,
        "expected ~4:5, got {}x{}",
        a.output_width,
        a.output_height
    );

    // Directional EV and WB overrides.
    let ev_lo = dir.path().join("ev_lo.png");
    let ev_hi = dir.path().join("ev_hi.png");
    let rep_lo: ApplyStyleReport = serde_json::from_value(assert_cli_ok(
        &run_cli(&[
            "apply-style",
            r1.to_str().unwrap(),
            "--profile",
            prof.to_str().unwrap(),
            "--mode",
            "static",
            "--ev",
            "-1.0",
            "-o",
            ev_lo.to_str().unwrap(),
        ]),
        "ev -1",
    ))
    .unwrap();
    let rep_hi: ApplyStyleReport = serde_json::from_value(assert_cli_ok(
        &run_cli(&[
            "apply-style",
            r1.to_str().unwrap(),
            "--profile",
            prof.to_str().unwrap(),
            "--mode",
            "static",
            "--ev",
            "1.0",
            "-o",
            ev_hi.to_str().unwrap(),
        ]),
        "ev +1",
    ))
    .unwrap();
    assert!(rep_hi.output_headroom.luma_p50 > rep_lo.output_headroom.luma_p50);

    let wb_cool = dir.path().join("wb_cool.png");
    let wb_warm = dir.path().join("wb_warm.png");
    assert_cli_ok(
        &run_cli(&[
            "apply-style",
            r1.to_str().unwrap(),
            "--profile",
            prof.to_str().unwrap(),
            "--mode",
            "static",
            "--wb-temp",
            "-1500",
            "-o",
            wb_cool.to_str().unwrap(),
        ]),
        "wb cool",
    );
    assert_cli_ok(
        &run_cli(&[
            "apply-style",
            r1.to_str().unwrap(),
            "--profile",
            prof.to_str().unwrap(),
            "--mode",
            "static",
            "--wb-temp",
            "1500",
            "-o",
            wb_warm.to_str().unwrap(),
        ]),
        "wb warm",
    );
    let cool_rgb = mean_rgb(&wb_cool);
    let warm_rgb = mean_rgb(&wb_warm);
    assert!(warm_rgb[0] / warm_rgb[2] > cool_rgb[0] / cool_rgb[2]);

    // Zero overrides disable all 5 populated spatial stages (incl. bloom & k4).
    let mut rich = StyleProfile::from_toml_str(&std::fs::read_to_string(&prof).unwrap()).unwrap();
    rich.vignette = Some(libimg::VignetteStage {
        k2: -0.4,
        k4: 0.1,
        center: [0.5, 0.5],
    });
    rich.halation = Some(libimg::HalationStage {
        bloom_strength: 0.2,
        bloom_radius: 6.0,
        halation_strength: 0.1,
        halation_radius: 4.0,
        ..libimg::HalationStage::default()
    });
    rich.clarity = Some(libimg::ClarityStage {
        amount: 0.3,
        ..libimg::ClarityStage::default()
    });
    rich.sharpen = Some(libimg::SharpenStage {
        amount: 0.5,
        ..libimg::SharpenStage::default()
    });
    rich.grain = Some(libimg::GrainStage {
        strength: 0.06,
        seed: 55,
        ..libimg::GrainStage::default()
    });
    let rich_path = dir.path().join("rich.toml");
    std::fs::write(&rich_path, rich.to_toml_string().unwrap()).unwrap();
    let zero_out = dir.path().join("zero.png");
    let zero_rep: ApplyStyleReport = serde_json::from_value(assert_cli_ok(
        &run_cli(&[
            "apply-style",
            r1.to_str().unwrap(),
            "--profile",
            rich_path.to_str().unwrap(),
            "--vignette",
            "0",
            "--halation",
            "0",
            "--clarity",
            "0",
            "--sharpen",
            "0",
            "--grain",
            "0",
            "-o",
            zero_out.to_str().unwrap(),
        ]),
        "zero spatial",
    ))
    .unwrap();
    assert!(!zero_rep.active_stages.vignette);
    assert!(!zero_rep.active_stages.halation);
    assert!(!zero_rep.active_stages.clarity);
    assert!(!zero_rep.active_stages.sharpen);
    assert!(!zero_rep.active_stages.grain);
    assert_eq!(zero_rep.active_stages.grain_seed, None);

    // Standalone apply-style on decoded PNG (no --profile) + normalized crop + halation changes pixels.
    let src_png = dir.path().join("src.png");
    write_test_png(&src_png, 64, 48);
    let st_no_hal = dir.path().join("st_no_hal.png");
    let st_hal = dir.path().join("st_hal.png");
    let r_nh: ApplyStyleReport = serde_json::from_value(assert_cli_ok(
        &run_cli(&[
            "apply-style",
            src_png.to_str().unwrap(),
            "--ev",
            "0.2",
            "--wb-temp",
            "300",
            "--crop",
            "norm:0.125,0.25,0.75,0.5",
            "-o",
            st_no_hal.to_str().unwrap(),
        ]),
        "standalone no halation",
    ))
    .unwrap();
    let r_h: ApplyStyleReport = serde_json::from_value(assert_cli_ok(
        &run_cli(&[
            "apply-style",
            src_png.to_str().unwrap(),
            "--ev",
            "0.2",
            "--wb-temp",
            "300",
            "--halation",
            "0.4",
            "--crop",
            "norm:0.125,0.25,0.75,0.5",
            "-o",
            st_hal.to_str().unwrap(),
        ]),
        "standalone halation",
    ))
    .unwrap();
    assert!(!r_h.input_is_raw);
    assert_eq!((r_h.output_width, r_h.output_height), (48, 24));
    assert_ne!(
        r_nh.output_sha256, r_h.output_sha256,
        "halation must visibly alter bright-spot image"
    );

    // Visual-loop preview composition on rendered asset.
    let prev = dir.path().join("preview.png");
    assert_cli_ok(
        &run_cli(&[
            "preview",
            dir.path().join("full_a.png").to_str().unwrap(),
            "--max-edge",
            "32",
            "-o",
            prev.to_str().unwrap(),
        ]),
        "preview styled",
    );
    assert!(prev.exists());

    eprintln!(
        "CLI_APPLY_STYLE full={}x{} ev_p50=({:.4}->{:.4}) wb_rb=({:.3}->{:.3}) sha={}",
        a.output_width,
        a.output_height,
        rep_lo.output_headroom.luma_p50,
        rep_hi.output_headroom.luma_p50,
        cool_rgb[0] / cool_rgb[2],
        warm_rgb[0] / warm_rgb[2],
        &a.output_sha256[..12]
    );
}

#[test]
fn cli_geometry_subcommand_dag_parity_and_schema_contract() {
    let dir = TempDir::new().unwrap();
    let src = dir.path().join("src.png");
    write_test_png(&src, 64, 48);

    // Identity-warp pixel crop fast path.
    let crop_out = dir.path().join("crop.png");
    let crop_rep: GeometryReport = serde_json::from_value(assert_cli_ok(
        &run_cli(&[
            "geometry",
            src.to_str().unwrap(),
            "-o",
            crop_out.to_str().unwrap(),
            "--crop",
            "4,6,32,24",
        ]),
        "geometry pixel crop",
    ))
    .unwrap();
    assert!(crop_rep.plan.is_identity_warp);
    assert_eq!(
        (crop_rep.output_spec.width, crop_rep.output_spec.height),
        (32, 24)
    );

    // Homography + aspect + anchor + distortion + keystone + output-size.
    let hom_out = dir.path().join("hom.png");
    let hom_rep: GeometryReport = serde_json::from_value(assert_cli_ok(
        &run_cli(&[
            "geometry",
            src.to_str().unwrap(),
            "-o",
            hom_out.to_str().unwrap(),
            "--homography",
            "1,0,2,0,1,-1,0,0,1",
            "--aspect",
            "16:9",
            "--anchor",
            "bottom-right",
            "--border",
            "reflect",
        ]),
        "geometry homography",
    ))
    .unwrap();
    assert!(!hom_rep.plan.is_identity_warp);
    assert_eq!(
        (hom_rep.output_spec.width, hom_rep.output_spec.height),
        (64, 36)
    );

    let warp_out = dir.path().join("warp.png");
    let warp_rep: GeometryReport = serde_json::from_value(assert_cli_ok(
        &run_cli(&[
            "geometry",
            src.to_str().unwrap(),
            "-o",
            warp_out.to_str().unwrap(),
            "--keystone-v",
            "12",
            "--rotate",
            "3",
            "--k1",
            "-0.12",
            "--k2",
            "0.02",
            "--distortion-center",
            "0.5,0.5",
            "--output-size",
            "64x48",
            "--auto-crop",
        ]),
        "geometry warp",
    ))
    .unwrap();
    assert!(warp_rep.plan.auto_crop_rect.is_some());
    assert!(
        warp_rep.output_spec.width <= 64
            && warp_rep.output_spec.height <= 48
            && (warp_rep.output_spec.width < 64 || warp_rep.output_spec.height < 48),
        "expected auto-crop to shrink at least one axis of 64x48, got {}x{}",
        warp_rep.output_spec.width,
        warp_rep.output_spec.height
    );
    let warp_img = ImgContext::new(ResourceBudget::default())
        .unwrap()
        .open(&warp_out)
        .unwrap();
    assert_eq!(warp_img.spec.format, PixelFormat::RGBA8);
    assert!(
        warp_img
            .to_rgba_f32()
            .unwrap()
            .iter()
            .all(|px| px[3] == 1.0),
        "auto-cropped geometry output must contain zero invalid border pixels"
    );

    // Fit a self-contained JSON profile and run a 2-node DAG: apply_style -> geometry.
    let r1 = dir.path().join("r1.dng");
    let t1 = dir.path().join("t1.png");
    write_raw_target_pair(&r1, &t1, CodecFormat::Png, (48, 32), 0.8);
    let prof_json = dir.path().join("inline.json");
    assert_cli_ok(
        &run_cli(&[
            "fit-style",
            "--pair",
            r1.to_str().unwrap(),
            t1.to_str().unwrap(),
            "-o",
            prof_json.to_str().unwrap(),
            "--lut-size",
            "17",
            "--no-spatial",
        ]),
        "fit inline",
    );
    let prof_val: Value =
        serde_json::from_str(&std::fs::read_to_string(&prof_json).unwrap()).unwrap();

    let dag_path = dir.path().join("pipe.json");
    let dag = json!({
        "version": DAG_SCHEMA_VERSION,
        "source": { "path": src.to_str().unwrap() },
        "nodes": [
            {
                "id": "s",
                "op": "apply_style",
                "params": {
                    "profile": prof_val,
                    "mode": "scene_adaptive",
                    "ev": 0.15,
                    "clarity": 0.1
                }
            },
            {
                "id": "g",
                "inputs": ["s"],
                "op": "geometry",
                "params": {
                    "keystone_v": 8.0,
                    "rotate_deg": -2.0,
                    "auto_crop": true,
                    "crop": { "kind": "aspect", "aspect_w": 1, "aspect_h": 1, "anchor": [0.5, 0.5] }
                }
            }
        ]
    });
    std::fs::write(&dag_path, serde_json::to_string(&dag).unwrap()).unwrap();
    let plan_val = assert_cli_ok(&run_cli(&["plan", dag_path.to_str().unwrap()]), "dag plan");
    assert_eq!(plan_val["verdict"]["status"], "pass");
    let dag_out = dir.path().join("dag_out.png");
    let run_val = assert_cli_ok(
        &run_cli(&[
            "run",
            dag_path.to_str().unwrap(),
            "-o",
            dag_out.to_str().unwrap(),
        ]),
        "dag run",
    );
    assert_eq!(run_val["content_hash"], plan_val["content_hash"]);
    assert_eq!(
        run_val["output_spec"]["width"],
        plan_val["output_spec"]["width"]
    );
    assert_eq!(
        run_val["output_spec"]["height"],
        plan_val["output_spec"]["height"]
    );
    assert_eq!(
        run_val["output_spec"]["width"],
        run_val["output_spec"]["height"]
    );

    // DAG apply_style must stay strictly path-free and reject external residual_lut refs.
    let ctx = AgentContext::default_context().unwrap();
    for bad_params in [
        json!({ "profile": prof_json.to_str().unwrap() }),
        json!({ "mode": "scene_adaptive" }),
        json!({ "ev": null }),
        json!({ "wb_temp": null }),
        json!({ "wb_tint": null }),
        json!({ "vignette": null }),
        json!({ "halation": null }),
        json!({ "clarity": null }),
        json!({ "sharpen": null }),
        json!({ "grain": null }),
        json!({ "grain_seed": null }),
        {
            let mut with_lut = prof_val.clone();
            with_lut["color_grade"]["residual_lut"] = json!({
                "color_space": "srgb",
                "interpolation": "tetrahedral",
                "strength": 1.0
            });
            json!({ "profile": with_lut })
        },
        {
            let mut with_path_only = prof_val.clone();
            with_path_only["color_grade"]["residual_lut"] = Value::Null;
            with_path_only["residual_lut_path"] = json!("look.cube");
            json!({ "profile": with_path_only })
        },
    ] {
        let resp = mcp_call(
            &ctx,
            "plan",
            json!({
                "dag": {
                    "version": DAG_SCHEMA_VERSION,
                    "source": { "width": 32, "height": 32 },
                    "nodes": [{ "id": "s", "op": "apply_style", "params": bad_params }]
                }
            }),
        );
        assert_eq!(
            resp["result"]["isError"], true,
            "expected error for {bad_params}"
        );
    }

    // `ops --kind style` and exact schema property parity for `geometry` & `apply_style`.
    let style_ops = assert_cli_ok(&run_cli(&["ops", "--kind", "style"]), "ops --kind style");
    let ids: Vec<&str> = style_ops["ops"]
        .as_array()
        .unwrap()
        .iter()
        .map(|o| o["id"].as_str().unwrap())
        .collect();
    assert_eq!(ids, vec!["apply_style"]);

    let bundle = build_registry_json_schema(&ctx);
    assert!(bundle["properties"]["style_fit"].is_object());
    assert!(bundle["properties"]["style_apply"].is_object());
    assert!(bundle["properties"]["geometry_report"].is_object());

    let geom_keys: BTreeSet<&str> = bundle
        .pointer("/properties/ops/properties/geometry/properties")
        .unwrap()
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    assert_eq!(
        geom_keys,
        GeometrySpec::FIELD_NAMES.iter().copied().collect()
    );
    let aspect_schema = bundle
        .pointer("/properties/ops/properties/geometry/properties/aspect")
        .unwrap()
        .as_object()
        .unwrap();
    assert!(
        !aspect_schema.contains_key("default"),
        "geometry.aspect must not advertise an invalid empty default: {aspect_schema:?}"
    );
    let empty_aspect = mcp_call(
        &ctx,
        "plan",
        json!({
            "dag": {
                "version": DAG_SCHEMA_VERSION,
                "source": { "width": 32, "height": 32 },
                "nodes": [{ "id": "g", "op": "geometry", "params": { "aspect": "" } }]
            }
        }),
    );
    assert_eq!(empty_aspect["result"]["isError"], true);
    let p95_desc = bundle
        .pointer("/properties/style_fit/properties/p95_de2000/description")
        .and_then(Value::as_str)
        .unwrap_or("");
    assert!(
        p95_desc.contains("worst-pair"),
        "expected worst-pair p95 doc in schema, got {p95_desc:?}"
    );

    let style_keys: BTreeSet<&str> = bundle
        .pointer("/properties/ops/properties/apply_style/properties")
        .unwrap()
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    assert_eq!(
        style_keys,
        DagApplyStyleOp::FIELD_NAMES.iter().copied().collect()
    );
}

#[test]
fn cli_fail_closed_invalid_flags_singular_geometry_and_budgets() {
    let dir = TempDir::new().unwrap();
    let src = dir.path().join("src.png");
    write_test_png(&src, 48, 32);
    let transposed = dir.path().join("transposed.png");
    write_test_png(&transposed, 32, 48);
    let r1 = dir.path().join("r1.dng");
    let t1 = dir.path().join("t1.png");
    write_raw_target_pair(&r1, &t1, CodecFormat::Png, (48, 32), 0.8);
    let bad_out = dir.path().join("should_not_exist.png");
    let src_s = src.to_str().unwrap();
    let out_s = bad_out.to_str().unwrap();

    let bad_apply_cases: &[&[&str]] = &[
        &["--ev", "20"],
        &["--ev", "NaN"],
        &["--wb-temp", "9000"],
        &["--wb-tint", "-300"],
        &["--vignette", "-3"],
        &["--halation", "-0.1"],
        &["--halation", "2.5"],
        &["--clarity", "3"],
        &["--sharpen", "-2"],
        &["--grain", "1.5"],
        &["--grain", "-0.1"],
        &["--keystone-v", "75"],
        &["--keystone-h", "-61"],
        &["--focal", "0.1"],
        &["--rotate", "400"],
        &["--rotate", "inf"],
        &["--scale", "0.01"],
        &["--k1", "3"],
        &["--k2", "-3"],
        &["--crop", "0,0,10,10", "--aspect", "1:1"],
        &["--anchor", "top"],
        &["--offset", "0.1,0"],
        &["--aspect", "0:5"],
        &["--aspect", "bad"],
        &["--crop", "0,0,0,10"],
        &["--crop", "norm:0.8,0,0.5,1"],
        &["--output-size", "0x10"],
        &["--mode", "scene-adaptive"],
        &["--camera-profile", "no-such-camera"],
        &["--out-format", "dng"],
        &["--homography", "1,0,0,0,0,0,0,0,1"],
        &["--homography", "1,2,3"],
        &["--keystone-v", "60", "--focal", "0.25"], // crosses projective horizon (w <= 0)
    ];
    for extra in bad_apply_cases {
        let mut args = vec!["apply-style", src_s, "-o", out_s];
        args.extend_from_slice(extra);
        assert_cli_err(&run_cli(&args), &format!("apply-style {extra:?}"));
        assert!(!bad_out.exists(), "output created for invalid {extra:?}");
    }

    // A valid registered `--camera-profile` fails closed on decoded inputs (matching `--dcp`),
    // while succeeding on RAW/DNG inputs.
    let cam_cfg = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../configs/cameras/dng_generic_bayer.toml");
    let cam_dec = run_cli(&[
        "--config",
        cam_cfg.to_str().unwrap(),
        "apply-style",
        src_s,
        "--camera-profile",
        "dng_generic_bayer",
        "-o",
        out_s,
    ]);
    assert_cli_err(&cam_dec, "apply-style --camera-profile on decoded PNG");
    let cam_err: Value = serde_json::from_slice(&cam_dec.stderr).unwrap();
    assert_eq!(cam_err["code"], "INVALID_INPUT", "{cam_err}");
    assert!(
        cam_err["message"]
            .as_str()
            .is_some_and(|m| m.contains("RAW/DNG")),
        "expected RAW/DNG message, got {cam_err}"
    );
    assert!(!bad_out.exists());
    let cam_raw_out = dir.path().join("cam_raw_ok.png");
    assert_cli_ok(
        &run_cli(&[
            "--config",
            cam_cfg.to_str().unwrap(),
            "apply-style",
            r1.to_str().unwrap(),
            "--camera-profile",
            "dng_generic_bayer",
            "-o",
            cam_raw_out.to_str().unwrap(),
        ]),
        "apply-style --camera-profile on DNG",
    );

    // Singular homography & horizon-crossing keystone on `geometry`.
    for extra in [
        &["--homography", "0,0,0,0,0,0,0,0,0"][..],
        &["--keystone-v", "60", "--focal", "0.25"][..],
        &["--keystone-h", "-60", "--focal", "0.25"][..],
    ] {
        let mut args = vec!["geometry", src_s, "-o", out_s];
        args.extend_from_slice(extra);
        assert_cli_err(&run_cli(&args), &format!("geometry {extra:?}"));
        assert!(!bad_out.exists());
    }

    // Invalid `fit-style` cases.
    let bad_prof = dir.path().join("bad.toml");
    let bad_txt = dir.path().join("bad.txt");
    for (label, args) in [
        (
            "non-raw source",
            vec![
                "fit-style",
                "--pair",
                src_s,
                t1.to_str().unwrap(),
                "-o",
                bad_prof.to_str().unwrap(),
            ],
        ),
        (
            "transposed dims",
            vec![
                "fit-style",
                "--pair",
                r1.to_str().unwrap(),
                transposed.to_str().unwrap(),
                "-o",
                bad_prof.to_str().unwrap(),
            ],
        ),
        (
            "lut-size low",
            vec![
                "fit-style",
                "--pair",
                r1.to_str().unwrap(),
                t1.to_str().unwrap(),
                "-o",
                bad_prof.to_str().unwrap(),
                "--lut-size",
                "8",
            ],
        ),
        (
            "lut-size high",
            vec![
                "fit-style",
                "--pair",
                r1.to_str().unwrap(),
                t1.to_str().unwrap(),
                "-o",
                bad_prof.to_str().unwrap(),
                "--lut-size",
                "99",
            ],
        ),
        (
            "unknown ext",
            vec![
                "fit-style",
                "--pair",
                r1.to_str().unwrap(),
                t1.to_str().unwrap(),
                "-o",
                bad_txt.to_str().unwrap(),
            ],
        ),
    ] {
        assert_cli_err(&run_cli(&args), label);
        assert!(
            !bad_prof.exists() && !bad_txt.exists(),
            "{label} wrote output"
        );
    }

    // ResourceBudget enforcement returns exit code 2 (BUDGET_EXCEEDED).
    for budget_args in [
        &["--max-width", "16"][..],
        &["--max-mem", "16K"][..],
        &["--max-bytes-read", "64"][..],
    ] {
        let mut args = budget_args.to_vec();
        args.extend_from_slice(&["apply-style", src_s, "--ev", "0.2", "-o", out_s]);
        let out = run_cli(&args);
        assert_eq!(
            out.status.code(),
            Some(2),
            "budget {budget_args:?}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(!bad_out.exists());
    }
}

#[test]
fn path_safety_and_untrusted_profile_boundaries() {
    let dir = TempDir::new().unwrap();
    let r1 = dir.path().join("r1.dng");
    let t1 = dir.path().join("t1.png");
    write_raw_target_pair(&r1, &t1, CodecFormat::Png, (32, 24), 0.8);

    let prof_dir = dir.path().join("prof");
    let prof_path = prof_dir.join("look.json");
    let cube_path = prof_dir.join("look.cube");
    assert_cli_ok(
        &run_cli(&[
            "fit-style",
            "--pair",
            r1.to_str().unwrap(),
            t1.to_str().unwrap(),
            "-o",
            prof_path.to_str().unwrap(),
            "--cube",
            cube_path.to_str().unwrap(),
            "--lut-size",
            "17",
            "--no-spatial",
        ]),
        "fit for path safety",
    );

    // Copy valid cube outside `prof_dir` to ensure traversal/symlink is blocked even when target exists.
    let outside_cube = dir.path().join("secret.cube");
    std::fs::copy(&cube_path, &outside_cube).unwrap();

    let base_prof: Value =
        serde_json::from_str(&std::fs::read_to_string(&prof_path).unwrap()).unwrap();
    let out_img = dir.path().join("never.png");
    let mut bad_hints = vec![
        "../secret.cube".to_owned(),
        outside_cube.to_str().unwrap().to_owned(),
        "./look.cube".to_owned(),
        "sub/./look.cube".to_owned(),
        "sub//look.cube".to_owned(),
        "look.cube/".to_owned(),
        "sub\\look.cube".to_owned(),
        "C:look.cube".to_owned(),
        String::new(),
        "look\0.cube".to_owned(),
    ];
    #[cfg(unix)]
    {
        let link = prof_dir.join("link.cube");
        std::os::unix::fs::symlink(&outside_cube, &link).unwrap();
        bad_hints.push("link.cube".to_owned());
    }

    let evil_prof = prof_dir.join("evil.json");
    for hint in &bad_hints {
        let mut p = base_prof.clone();
        p["residual_lut_path"] = Value::String(hint.clone());
        std::fs::write(&evil_prof, serde_json::to_string(&p).unwrap()).unwrap();
        let out = run_cli(&[
            "apply-style",
            t1.to_str().unwrap(),
            "--profile",
            evil_prof.to_str().unwrap(),
            "-o",
            out_img.to_str().unwrap(),
        ]);
        assert_cli_err(&out, &format!("hint {hint:?}"));
        let err: Value = serde_json::from_slice(&out.stderr).unwrap();
        assert_eq!(err["code"], "INVALID_INPUT", "hint {hint:?}: {err}");
        assert!(!out_img.exists());
    }

    // `residual_lut_path` without `color_grade.residual_lut` must not auto-load
    // an unreferenced/undigested `.cube` (even when confined inside `prof_dir`),
    // while an explicit `--cube` still succeeds.
    let mut unref_prof = base_prof.clone();
    unref_prof["color_grade"]["residual_lut"] = Value::Null;
    unref_prof["residual_lut_path"] = Value::String("look.cube".to_owned());
    let unref_path = prof_dir.join("unref.json");
    std::fs::write(&unref_path, serde_json::to_string(&unref_prof).unwrap()).unwrap();
    let out_unref = run_cli(&[
        "apply-style",
        t1.to_str().unwrap(),
        "--profile",
        unref_path.to_str().unwrap(),
        "-o",
        out_img.to_str().unwrap(),
    ]);
    assert_cli_err(&out_unref, "unreferenced residual_lut_path auto-load");
    let unref_err: Value = serde_json::from_slice(&out_unref.stderr).unwrap();
    assert_eq!(unref_err["code"], "INVALID_INPUT", "{unref_err}");
    assert!(!out_img.exists());
    let explicit_out = dir.path().join("unref_explicit_ok.png");
    assert_cli_ok(
        &run_cli(&[
            "apply-style",
            t1.to_str().unwrap(),
            "--profile",
            unref_path.to_str().unwrap(),
            "--cube",
            cube_path.to_str().unwrap(),
            "-o",
            explicit_out.to_str().unwrap(),
        ]),
        "unreferenced residual_lut_path with explicit --cube",
    );

    // Tampered .cube fails closed on SHA-256 digest mismatch.
    let tampered = prof_dir.join("tampered.cube");
    let mut cube_bytes = std::fs::read(&cube_path).unwrap();
    cube_bytes.extend_from_slice(b"# tampered\n");
    std::fs::write(&tampered, &cube_bytes).unwrap();
    let out_tamper = run_cli(&[
        "apply-style",
        t1.to_str().unwrap(),
        "--profile",
        prof_path.to_str().unwrap(),
        "--cube",
        tampered.to_str().unwrap(),
        "-o",
        out_img.to_str().unwrap(),
    ]);
    assert_cli_err(&out_tamper, "tampered cube");
    assert!(String::from_utf8_lossy(&out_tamper.stderr).contains("SHA-256 digest"));
    assert!(!out_img.exists());

    // Output collision & directory checks.
    let r1_s = r1.to_str().unwrap();
    let t1_s = t1.to_str().unwrap();
    let pp_s = prof_path.to_str().unwrap();
    let cp_s = cube_path.to_str().unwrap();
    let dir_s = prof_dir.to_str().unwrap();
    for (label, args) in [
        (
            "fit output==cube",
            vec![
                "fit-style",
                "--pair",
                r1_s,
                t1_s,
                "-o",
                pp_s,
                "--cube",
                pp_s,
            ],
        ),
        (
            "fit output==raw",
            vec![
                "fit-style",
                "--pair",
                r1_s,
                t1_s,
                "-o",
                r1_s,
                "--profile-format",
                "toml",
            ],
        ),
        (
            "fit cube==target",
            vec![
                "fit-style",
                "--pair",
                r1_s,
                t1_s,
                "-o",
                pp_s,
                "--cube",
                t1_s,
            ],
        ),
        ("apply output==input", vec!["apply-style", t1_s, "-o", t1_s]),
        (
            "apply output==profile",
            vec![
                "apply-style",
                t1_s,
                "--profile",
                pp_s,
                "-o",
                pp_s,
                "--out-format",
                "png",
            ],
        ),
        (
            "apply output==cube",
            vec![
                "apply-style",
                t1_s,
                "--profile",
                pp_s,
                "-o",
                cp_s,
                "--out-format",
                "png",
            ],
        ),
        (
            "apply output is dir",
            vec!["apply-style", t1_s, "-o", dir_s, "--out-format", "png"],
        ),
        (
            "apply input is dir",
            vec!["apply-style", dir_s, "-o", out_img.to_str().unwrap()],
        ),
        ("geom output==input", vec!["geometry", t1_s, "-o", t1_s]),
    ] {
        assert_cli_err(&run_cli(&args), label);
    }

    // Empty/NUL paths and 0 / >64 pairs via MCP.
    let ctx = AgentContext::default_context().unwrap();
    assert_eq!(
        mcp_call(
            &ctx,
            "geometry",
            json!({ "input": "", "output": out_img.to_str().unwrap() })
        )["result"]["isError"],
        true
    );
    assert_eq!(
        mcp_call(
            &ctx,
            "geometry",
            json!({ "input": "a\0b.png", "output": out_img.to_str().unwrap() })
        )["result"]["isError"],
        true
    );
    assert_eq!(
        mcp_call(
            &ctx,
            "fit_style",
            json!({ "pairs": [], "output": dir.path().join("z.toml").to_str().unwrap() })
        )["result"]["isError"],
        true
    );
    let too_many: Vec<Value> = (0..=MAX_STYLE_FIT_PAIRS)
        .map(|_| json!({ "raw": r1_s, "target": t1_s }))
        .collect();
    let r_many = mcp_call(
        &ctx,
        "fit_style",
        json!({ "pairs": too_many, "output": dir.path().join("z.toml").to_str().unwrap() }),
    );
    assert_eq!(r_many["result"]["isError"], true);
    assert_eq!(
        r_many["result"]["structuredContent"]["code"],
        "BUDGET_EXCEEDED"
    );
}

#[test]
fn mcp_subprocess_fit_apply_geometry_roundtrip() {
    let dir = TempDir::new().unwrap();
    let r1 = dir.path().join("r1.dng");
    let t1 = dir.path().join("t1.jpg");
    write_raw_target_pair(&r1, &t1, CodecFormat::Jpeg, (64, 48), 0.85);
    let prof = dir.path().join("mcp_look.toml");
    let cube = dir.path().join("mcp_look.cube");
    let styled = dir.path().join("mcp_styled.png");
    let geom_out = dir.path().join("mcp_geom.png");

    let reqs = [
        json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {} }),
        json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/list" }),
        json!({ "jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": { "name": "ops", "arguments": { "json_schema": true } } }),
        json!({
            "jsonrpc": "2.0", "id": 4, "method": "tools/call",
            "params": {
                "name": "fit_style",
                "arguments": {
                    "pairs": [{ "raw": r1.to_str().unwrap(), "target": t1.to_str().unwrap() }],
                    "output": prof.to_str().unwrap(),
                    "cube": cube.to_str().unwrap(),
                    "lut_size": 17,
                    "fit_spatial": false
                }
            }
        }),
        json!({
            "jsonrpc": "2.0", "id": 5, "method": "tools/call",
            "params": {
                "name": "apply_style",
                "arguments": {
                    "input": r1.to_str().unwrap(),
                    "output": styled.to_str().unwrap(),
                    "profile": prof.to_str().unwrap(),
                    "ev": 0.2,
                    "wb_temp": 250.0,
                    "vignette": -0.2,
                    "grain": 0.03,
                    "grain_seed": 77,
                    "keystone_v": 8.0,
                    "rotate_deg": -1.5,
                    "auto_crop": true,
                    "aspect": "4:3",
                    "anchor": [0.5, 0.25]
                }
            }
        }),
        json!({
            "jsonrpc": "2.0", "id": 6, "method": "tools/call",
            "params": {
                "name": "geometry",
                "arguments": {
                    "input": styled.to_str().unwrap(),
                    "output": geom_out.to_str().unwrap(),
                    "crop": { "kind": "normalized", "x": 0.1, "y": 0.1, "width": 0.8, "height": 0.8 }
                }
            }
        }),
        json!({
            "jsonrpc": "2.0", "id": 7, "method": "tools/call",
            "params": { "name": "fit_style", "arguments": { "pairs": [[r1.to_str().unwrap(), t1.to_str().unwrap()]], "output": prof.to_str().unwrap() } }
        }),
        json!({
            "jsonrpc": "2.0", "id": 8, "method": "tools/call",
            "params": { "name": "apply_style", "arguments": { "input": t1.to_str().unwrap(), "output": geom_out.to_str().unwrap(), "bogus": 1 } }
        }),
        json!({
            "jsonrpc": "2.0", "id": 9, "method": "tools/call",
            "params": { "name": "geometry", "arguments": { "input": t1.to_str().unwrap(), "output": geom_out.to_str().unwrap(), "keystone_v": 60.0, "focal": 0.25 } }
        }),
    ];

    let mut child = Command::new(libimg_bin())
        .arg("mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    {
        let mut stdin = child.stdin.take().unwrap();
        for r in &reqs {
            writeln!(stdin, "{}", serde_json::to_string(r).unwrap()).unwrap();
        }
    }
    let out = child.wait_with_output().unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).unwrap();
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), reqs.len());
    for line in &lines {
        assert!(line.len() < MAX_MCP_RESPONSE_BYTES);
    }

    let r_list: Value = serde_json::from_str(lines[1]).unwrap();
    assert_eq!(r_list["result"]["tools"].as_array().unwrap().len(), 10);
    let r_schema: Value = serde_json::from_str(lines[2]).unwrap();
    assert_eq!(
        r_schema["result"]["isError"], false,
        "schema overflow? {}",
        lines[2]
    );
    let r_fit: Value = serde_json::from_str(lines[3]).unwrap();
    assert_eq!(r_fit["result"]["isError"], false, "{r_fit}");
    assert_eq!(
        r_fit["result"]["structuredContent"]["residual_lut_linked"],
        true
    );
    let r_apply: Value = serde_json::from_str(lines[4]).unwrap();
    assert_eq!(r_apply["result"]["isError"], false, "{r_apply}");
    assert!(styled.exists());
    let r_geom: Value = serde_json::from_str(lines[5]).unwrap();
    assert_eq!(r_geom["result"]["isError"], false, "{r_geom}");
    assert!(geom_out.exists());
    for idx in [6, 7, 8] {
        let r_err: Value = serde_json::from_str(lines[idx]).unwrap();
        assert_eq!(r_err["result"]["isError"], true, "req {idx}: {r_err}");
    }

    // Server-side budget clamping applies to new tools.
    let tight = AgentContext::new(ResourceBudget {
        max_width: 16,
        ..ResourceBudget::default()
    })
    .unwrap();
    let clamped = mcp_call(
        &tight,
        "geometry",
        json!({
            "input": t1.to_str().unwrap(),
            "output": dir.path().join("clamped.png").to_str().unwrap(),
            "max_width": 999_999
        }),
    );
    assert_eq!(clamped["result"]["isError"], true);
    assert_eq!(
        clamped["result"]["structuredContent"]["code"],
        "BUDGET_EXCEEDED"
    );

    eprintln!(
        "MCP_STYLE_E2E tools_list_bytes={} ops_schema_bytes={} fit_de={}",
        lines[1].len(),
        lines[2].len(),
        r_fit["result"]["structuredContent"]["mean_de2000"]
    );
}

#[test]
fn cli_and_mcp_remaining_style_geometry_and_probe_surface() {
    let dir = TempDir::new().unwrap();
    let r1 = dir.path().join("r1.dng");
    let t1 = dir.path().join("t1.png");
    write_raw_target_pair(&r1, &t1, CodecFormat::Png, (48, 36), 0.9);
    let src_png = dir.path().join("src.png");
    write_test_png(&src_png, 32, 24);

    let cam_cfg = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../configs/cameras/dng_generic_bayer.toml");
    let dcp_path = dir.path().join("synth.dcp");
    let dcp_bytes = libimg_raw::DngCameraProfile::default()
        .to_dcp_bytes()
        .expect("serialize synthetic default DCP");
    std::fs::write(&dcp_path, &dcp_bytes).unwrap();

    // fit-style: --camera-profile, --profile-format, and --dcp.
    let prof_json = dir.path().join("look.profile");
    let fit_cam = assert_cli_ok(
        &run_cli(&[
            "--config",
            cam_cfg.to_str().unwrap(),
            "fit-style",
            "--pair",
            r1.to_str().unwrap(),
            t1.to_str().unwrap(),
            "--camera-profile",
            "dng_generic_bayer",
            "--profile-format",
            "json",
            "--lut-size",
            "17",
            "--no-spatial",
            "-o",
            prof_json.to_str().unwrap(),
        ]),
        "fit-style --camera-profile --profile-format json",
    );
    assert!(fit_cam["mean_de2000"].as_f64().is_some_and(f64::is_finite));
    let parsed_prof: Value = serde_json::from_slice(&std::fs::read(&prof_json).unwrap()).unwrap();
    assert!(parsed_prof.is_object());

    let prof_dcp = dir.path().join("look_dcp.toml");
    let fit_dcp = assert_cli_ok(
        &run_cli(&[
            "fit-style",
            "--pair",
            r1.to_str().unwrap(),
            t1.to_str().unwrap(),
            "--dcp",
            dcp_path.to_str().unwrap(),
            "--lut-size",
            "17",
            "--no-spatial",
            "-o",
            prof_dcp.to_str().unwrap(),
        ]),
        "fit-style --dcp",
    );
    assert!(fit_dcp["mean_de2000"].as_f64().is_some_and(f64::is_finite));

    // apply-style: --dcp, --distortion-center, --focal, --out-format, --output-size, --scale,
    // plus --homography.
    let styled_bin = dir.path().join("styled.bin");
    let ap = assert_cli_ok(
        &run_cli(&[
            "apply-style",
            r1.to_str().unwrap(),
            "--dcp",
            dcp_path.to_str().unwrap(),
            "--keystone-v",
            "2.0",
            "--focal",
            "1.5",
            "--scale",
            "1.05",
            "--k1",
            "-0.02",
            "--distortion-center",
            "0.5,0.5",
            "--output-size",
            "24x18",
            "--out-format",
            "png",
            "-o",
            styled_bin.to_str().unwrap(),
        ]),
        "apply-style dcp + geometry flags",
    );
    assert_eq!(ap["output_width"], 24, "{ap}");
    assert_eq!(ap["output_height"], 18, "{ap}");
    assert!(
        std::fs::read(&styled_bin)
            .unwrap()
            .starts_with(b"\x89PNG\r\n\x1a\n")
    );

    let styled_h = dir.path().join("styled_h.png");
    let ap_h = assert_cli_ok(
        &run_cli(&[
            "apply-style",
            src_png.to_str().unwrap(),
            "--homography",
            "1,0,0,0,1,0,0,0,1",
            "-o",
            styled_h.to_str().unwrap(),
        ]),
        "apply-style --homography",
    );
    assert_eq!(ap_h["output_width"], 32, "{ap_h}");

    // geometry: --filter, --focal, --keystone-h, --offset, --out-format, --scale.
    let geom_bin = dir.path().join("geom.bin");
    let gm = assert_cli_ok(
        &run_cli(&[
            "geometry",
            src_png.to_str().unwrap(),
            "--keystone-h",
            "3.0",
            "--focal",
            "1.25",
            "--scale",
            "1.1",
            "--aspect",
            "1:1",
            "--offset",
            "0.05,-0.05",
            "--filter",
            "bilinear",
            "--out-format",
            "png",
            "-o",
            geom_bin.to_str().unwrap(),
        ]),
        "geometry remaining flags",
    );
    assert_eq!(gm["output_spec"]["width"], 24, "{gm}");
    assert_eq!(gm["output_spec"]["height"], 24, "{gm}");
    assert!(
        std::fs::read(&geom_bin)
            .unwrap()
            .starts_with(b"\x89PNG\r\n\x1a\n")
    );

    // MCP: exercise every remaining inputSchema property across probe, fit_style,
    // apply_style, and geometry.
    let mut ctx = AgentContext::new(ResourceBudget::default()).unwrap();
    ctx.load_config_path(&cam_cfg).unwrap();

    let mp = mcp_call(
        &ctx,
        "probe",
        json!({
            "path": src_png.to_str().unwrap(),
            "exif": true,
            "icc": true,
            "xmp": true,
            "previews": true,
            "no_cull": true
        }),
    );
    assert_ne!(mp["result"]["isError"], true, "{mp}");
    assert_eq!(mp["result"]["structuredContent"]["width"], 32, "{mp}");

    let mcp_prof = dir.path().join("mcp_fit.profile");
    let mf = mcp_call(
        &ctx,
        "fit_style",
        json!({
            "pairs": [{ "raw": r1.to_str().unwrap(), "target": t1.to_str().unwrap() }],
            "output": mcp_prof.to_str().unwrap(),
            "camera_profile": "dng_generic_bayer",
            "profile_format": "json",
            "lut_size": 17,
            "fit_spatial": false
        }),
    );
    assert_ne!(mf["result"]["isError"], true, "{mf}");
    assert!(mcp_prof.is_file());

    let mcp_ap_out = dir.path().join("mcp_ap.png");
    let ma = mcp_call(
        &ctx,
        "apply_style",
        json!({
            "input": r1.to_str().unwrap(),
            "output": mcp_ap_out.to_str().unwrap(),
            "camera_profile": "dng_generic_bayer",
            "keystone_h": 2.0,
            "scale": 1.05,
            "k1": -0.01,
            "k2": 0.005,
            "distortion_center": [0.5, 0.5],
            "output_size": [20, 16],
            "aspect": "1:1",
            "offset": [0.0, 0.0]
        }),
    );
    assert_ne!(ma["result"]["isError"], true, "{ma}");
    assert_eq!(
        ma["result"]["structuredContent"]["output_width"], 16,
        "{ma}"
    );

    let mcp_ap_h = dir.path().join("mcp_ap_h.png");
    let mah = mcp_call(
        &ctx,
        "apply_style",
        json!({
            "input": src_png.to_str().unwrap(),
            "output": mcp_ap_h.to_str().unwrap(),
            "homography": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        }),
    );
    assert_ne!(mah["result"]["isError"], true, "{mah}");
    assert_eq!(
        mah["result"]["structuredContent"]["output_width"], 32,
        "{mah}"
    );

    let mcp_g_out = dir.path().join("mcp_g.png");
    let mg = mcp_call(
        &ctx,
        "geometry",
        json!({
            "input": src_png.to_str().unwrap(),
            "output": mcp_g_out.to_str().unwrap(),
            "keystone_h": -1.5,
            "scale": 1.0,
            "k1": 0.01,
            "k2": -0.002,
            "distortion_center": [0.5, 0.5],
            "output_size": [24, 20],
            "aspect": "1:1",
            "offset": [0.0, 0.0]
        }),
    );
    assert_ne!(mg["result"]["isError"], true, "{mg}");
    assert_eq!(
        mg["result"]["structuredContent"]["output_spec"]["width"], 20,
        "{mg}"
    );
    assert_eq!(
        mg["result"]["structuredContent"]["output_spec"]["height"], 20,
        "{mg}"
    );

    let mcp_gh_out = dir.path().join("mcp_gh.png");
    let mgh = mcp_call(
        &ctx,
        "geometry",
        json!({
            "input": src_png.to_str().unwrap(),
            "output": mcp_gh_out.to_str().unwrap(),
            "homography": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        }),
    );
    assert_ne!(mgh["result"]["isError"], true, "{mgh}");
    assert_eq!(
        mgh["result"]["structuredContent"]["output_spec"]["height"], 24,
        "{mgh}"
    );
}
