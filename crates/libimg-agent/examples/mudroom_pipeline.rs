#![forbid(unsafe_code)]

//! Host-agnostic, stateless, pure-image Mudroom batch workflow example.
//!
//! Demonstrates composing `libimg` and `libimg-agent` primitives end-to-end with
//! **zero** catalogs, project databases, or persistent document state:
//!
//! 1. **Ingest / `probe --agent`** — deterministic NDJSON header, cull,
//!    perceptual-hash, and burst/bracket clustering (`probe.ndjson`).
//! 2. **SmartRAW develop** — DNG and vendor camera RAW decoding with a
//!    [`SmartRawPreset`] (or standard raster decode to linear `RGBA_F32`).
//! 3. **`.cube` LUT grade** — bounded 1D/3D `.cube` parse and tetrahedral apply.
//! 4. **ICC soft-proof** — Display P3 -> sRGB (or sRGB -> sRGB) soft-proofing
//!    with out-of-gamut percentage and CIE76 `ΔE*ab` telemetry, writing proofed
//!    sRGB master PNGs under `masters/`.
//! 5. **Single-decode `srcset` export** — responsive multi-width, multi-format
//!    export with metadata redaction and deterministic JSON manifests
//!    (`srcset/` and `manifests/`).
//! 6. **Contact sheet + 3-way sidecar XMP merge** — labeled thumbnail grid
//!    (`contact_sheet.png`) and disjoint `merge_xmp_disjoint` sidecar merge
//!    (`sidecars/<stem>.xmp`) preserving foreign namespaces and surfacing any
//!    same-field conflicts without silently clobbering `base`.
//!
//! Run on a self-contained synthetic 4-camera DNG batch:
//! ```sh
//! cargo run -p libimg-agent --example mudroom_pipeline -- --demo --out-dir /tmp/mudroom-out
//! ```

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{Parser, ValueEnum};
use libimg::ops::ColorProfile;
use libimg::ops::color::{linear_to_srgb_span_inplace, srgb_to_linear_span_inplace};
use libimg::raw::{
    CameraRegistry, DevelopParams, DngMetadata, DngWriteOptions, RawMosaicBuffer, SmartRawPreset,
    decode_camera_raw, decode_dng, develop_raw_pixels, encode_dng,
};
use libimg::{
    BitDepth, CfaPattern, ClutInterpolation, ContactSheetCellMode, ContactSheetItem,
    ContactSheetSpec, CubeLut, ImageSpec, LutApplyOptions, LutColorSpace, PixelFormat,
    ResourceBudget, SoftProofOptions, SoftProofTransform, TransferFn, XmpDocument,
    compose_contact_sheet, merge_xmp_disjoint, parse_cube_lut,
};
use libimg_agent::{
    AgentContext, AgentProbeOptions, DagMetadataPolicy, DagSrcsetSpec, ExportColorSpace,
    export_srcset_path, probe_agent_paths, write_agent_probe_ndjson,
};
use serde::Serialize;

type DynResult<T> = Result<T, Box<dyn std::error::Error>>;

#[derive(Debug, Clone, Copy, ValueEnum)]
enum PresetArg {
    Neutral,
    HighlightSafe,
    HighIsoFilmic,
    FlatLog,
}

impl PresetArg {
    const fn into_preset(self) -> SmartRawPreset {
        match self {
            Self::Neutral => SmartRawPreset::Neutral,
            Self::HighlightSafe => SmartRawPreset::HighlightSafe,
            Self::HighIsoFilmic => SmartRawPreset::HighIsoFilmic,
            Self::FlatLog => SmartRawPreset::FlatLog,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum MetadataArg {
    KeepAll,
    WebSafe,
    StripAllExceptColor,
}

impl MetadataArg {
    const fn into_policy(self) -> DagMetadataPolicy {
        match self {
            Self::KeepAll => DagMetadataPolicy::KeepAll,
            Self::WebSafe => DagMetadataPolicy::WebSafe,
            Self::StripAllExceptColor => DagMetadataPolicy::StripAllExceptColor,
        }
    }
}

#[derive(Debug, Parser)]
#[command(
    name = "mudroom_pipeline",
    about = "Stateless, pure-image Mudroom batch workflow example (no catalogs or databases)"
)]
struct Cli {
    /// Destination directory for generated pipeline outputs
    #[arg(long, short = 'o')]
    out_dir: PathBuf,

    /// Generate a deterministic 4-camera synthetic DNG batch, .cube LUT, and XMP sidecars
    #[arg(long, conflicts_with = "inputs")]
    demo: bool,

    /// Input image paths (DNG, vendor camera RAW, or raster formats)
    #[arg(long, num_args = 1..)]
    inputs: Vec<PathBuf>,

    /// Optional 1D/3D Adobe `.cube` LUT file (defaults to a built-in synthetic 9^3 warm LUT)
    #[arg(long)]
    lut: Option<PathBuf>,

    /// LUT blend strength in `0.0..=1.0`
    #[arg(long, default_value_t = 0.75)]
    lut_strength: f32,

    /// SmartRAW development preset for DNG / camera RAW inputs
    #[arg(long, value_enum, default_value_t = PresetArg::Neutral)]
    preset: PresetArg,

    /// Comma-separated responsive `srcset` target widths in pixels
    #[arg(long, value_delimiter = ',', default_values_t = vec![128u32, 256u32])]
    widths: Vec<u32>,

    /// Comma-separated responsive `srcset` output formats
    #[arg(long, value_delimiter = ',', default_values_t = vec!["jpeg".to_owned(), "webp".to_owned(), "png".to_owned()])]
    formats: Vec<String>,

    /// Metadata redaction policy applied to `srcset` exports
    #[arg(long, value_enum, default_value_t = MetadataArg::WebSafe)]
    metadata: MetadataArg,

    /// Optional base XMP sidecar for 3-way merge (overrides `<stem>.base.xmp`)
    #[arg(long)]
    xmp_base: Option<PathBuf>,

    /// Optional "ours" XMP sidecar for 3-way merge (overrides `<stem>.ours.xmp`)
    #[arg(long)]
    xmp_ours: Option<PathBuf>,

    /// Optional "theirs" XMP sidecar for 3-way merge (overrides `<stem>.theirs.xmp`)
    #[arg(long)]
    xmp_theirs: Option<PathBuf>,

    /// Override `ResourceBudget::max_live_bytes`
    #[arg(long)]
    max_live_bytes: Option<u64>,
}

#[derive(Debug, Serialize)]
struct FrameReceipt {
    stem: String,
    source_kind: String,
    width: u32,
    height: u32,
    master_path: String,
    softproof_oog_pct: f32,
    softproof_max_delta_e76: f32,
    srcset_manifest: String,
    srcset_outputs: usize,
    srcset_total_bytes: u64,
    sidecar_path: Option<String>,
    xmp_merged_fields: Vec<String>,
    xmp_conflicts: usize,
}

#[derive(Debug, Serialize)]
struct PipelineReceipt {
    schema: &'static str,
    probe_ndjson: String,
    probe_ok: usize,
    contact_sheet: String,
    contact_sheet_width: u32,
    contact_sheet_height: u32,
    frames: Vec<FrameReceipt>,
}

fn synth_warm_cube_text(size: u32) -> DynResult<String> {
    let n = size.max(2);
    let denom = (n - 1) as f32;
    let mut out = String::with_capacity((n as usize).pow(3) * 28 + 64);
    writeln!(out, "TITLE \"mudroom_demo_warm_{n}\"")?;
    writeln!(out, "LUT_3D_SIZE {n}")?;
    for bi in 0..n {
        let b = (bi as f32) / denom;
        for gi in 0..n {
            let g = (gi as f32) / denom;
            for ri in 0..n {
                let r = (ri as f32) / denom;
                let ro = (r * 1.04 + 0.01 * g).clamp(0.0, 1.0);
                let go = (g + 0.005 * r).clamp(0.0, 1.0);
                let bo = (b * 0.95).clamp(0.0, 1.0);
                writeln!(out, "{ro:.6} {go:.6} {bo:.6}")?;
            }
        }
    }
    Ok(out)
}

fn demo_xmp_packet(
    rating: Option<i8>,
    label: Option<&str>,
    title: Option<&str>,
    tag: &str,
) -> String {
    let mut attrs = format!(" custom:SessionTag=\"{tag}\"");
    if let Some(r) = rating {
        let _ = write!(attrs, " xmp:Rating=\"{r}\"");
    }
    if let Some(l) = label {
        let _ = write!(attrs, " xmp:Label=\"{l}\"");
    }
    let title_xml = match title {
        Some(t) => format!(
            "<dc:title><rdf:Alt><rdf:li xml:lang=\"x-default\">{t}</rdf:li></rdf:Alt></dc:title>"
        ),
        None => String::new(),
    };
    format!(
        "<x:xmpmeta xmlns:x=\"adobe:ns:meta/\">\
<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">\
<rdf:Description rdf:about=\"\" \
xmlns:xmp=\"http://ns.adobe.com/xap/1.0/\" \
xmlns:dc=\"http://purl.org/dc/elements/1.1/\" \
xmlns:custom=\"https://example.invalid/ns/custom/1.0/\"{attrs}>{title_xml}</rdf:Description>\
</rdf:RDF></x:xmpmeta>\n"
    )
}

struct DemoBody {
    stem: &'static str,
    model: &'static str,
    pattern: CfaPattern,
    neutral: [f32; 3],
    rating: i8,
    label: &'static str,
}

fn generate_demo_inputs(in_dir: &Path) -> DynResult<(Vec<PathBuf>, PathBuf)> {
    fs::create_dir_all(in_dir)?;
    let (w, h) = (180u32, 120u32); // divisible by 6 for X-Trans 6x6 and 2 for Bayer
    let bodies = [
        DemoBody {
            stem: "cam_a_rggb",
            model: "DemoBody-A",
            pattern: CfaPattern::Rggb,
            neutral: [0.54, 1.0, 0.68],
            rating: 4,
            label: "Green",
        },
        DemoBody {
            stem: "cam_b_bggr",
            model: "DemoBody-B",
            pattern: CfaPattern::Bggr,
            neutral: [0.58, 1.0, 0.63],
            rating: 5,
            label: "Blue",
        },
        DemoBody {
            stem: "cam_c_grbg",
            model: "DemoBody-C",
            pattern: CfaPattern::Grbg,
            neutral: [0.50, 1.0, 0.72],
            rating: 3,
            label: "Yellow",
        },
        DemoBody {
            stem: "cam_d_xtrans",
            model: "DemoBody-X",
            pattern: CfaPattern::XTrans6x6,
            neutral: [0.55, 1.0, 0.66],
            rating: 4,
            label: "Green",
        },
    ];
    let mut paths = Vec::with_capacity(bodies.len());
    for (idx, body) in bodies.iter().enumerate() {
        let DemoBody {
            stem,
            model,
            pattern,
            neutral,
            rating,
            label,
        } = body;
        let mut samples = Vec::with_capacity((w * h) as usize);
        let shift = (idx as f32) * 0.12;
        for y in 0..h {
            let v = (y as f32) / ((h - 1) as f32);
            for x in 0..w {
                let u = (x as f32) / ((w - 1) as f32);
                let rgb = [
                    (0.15 + 0.75 * u + shift).clamp(0.0, 1.0),
                    (0.10 + 0.70 * v + 0.15 * ((u * 6.0).sin() * 0.5 + 0.5)).clamp(0.0, 1.0),
                    (0.80 - 0.60 * u + 0.10 * v).clamp(0.0, 1.0),
                ];
                let ch = match pattern {
                    CfaPattern::Rggb => [[0, 1], [1, 2]][(y & 1) as usize][(x & 1) as usize],
                    CfaPattern::Bggr => [[2, 1], [1, 0]][(y & 1) as usize][(x & 1) as usize],
                    CfaPattern::Grbg => [[1, 0], [2, 1]][(y & 1) as usize][(x & 1) as usize],
                    CfaPattern::Gbrg => [[1, 2], [0, 1]][(y & 1) as usize][(x & 1) as usize],
                    CfaPattern::XTrans6x6 => libimg::raw::XTransPattern::STANDARD
                        .channel_at(x, y)
                        .rgb_index(),
                    _ => 1,
                };
                let code = (512.0 + rgb[ch] * (16383.0 - 512.0)).round() as u16;
                samples.push(code);
            }
        }
        let mosaic = RawMosaicBuffer::new(w, h, *pattern, BitDepth::B14, samples)?;
        let mut meta = DngMetadata::from_mosaic(&mosaic)?;
        meta.make = Some("libimg".to_owned());
        meta.model = Some((*model).to_owned());
        meta.unique_camera_model = Some(format!("libimg {model}"));
        meta.black_level = Some([512.0; 4]);
        meta.white_level = Some([16383.0; 4]);
        meta.as_shot_neutral = Some(*neutral);
        meta.calibration_illuminant1 = Some(21);
        // Standard IEC 61966-2-1 XYZ (D65) -> linear sRGB matrix for synthetic DNGs.
        meta.color_matrix_1 = Some([
            [3.240_454_2, -1.537_138_5, -0.498_531_4],
            [-0.969_266, 1.876_010_8, 0.041_556],
            [0.055_643_4, -0.204_025_9, 1.057_225_2],
        ]);
        let dng_bytes = encode_dng(&mosaic, &meta, &DngWriteOptions::default())?;
        let dng_path = in_dir.join(format!("{stem}.dng"));
        fs::write(&dng_path, &dng_bytes)?;

        let tag = format!("demo-{stem}");
        fs::write(
            in_dir.join(format!("{stem}.base.xmp")),
            demo_xmp_packet(Some(0), None, None, &tag),
        )?;
        fs::write(
            in_dir.join(format!("{stem}.ours.xmp")),
            demo_xmp_packet(Some(*rating), None, None, &tag),
        )?;
        fs::write(
            in_dir.join(format!("{stem}.theirs.xmp")),
            demo_xmp_packet(Some(0), Some(label), Some(model), &tag),
        )?;
        paths.push(dng_path);
    }
    let lut_path = in_dir.join("warm_9.cube");
    fs::write(&lut_path, synth_warm_cube_text(9)?)?;
    Ok((paths, lut_path))
}

fn safe_stem(path: &Path, idx: usize) -> String {
    let raw = path
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("frame");
    let cleaned: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if cleaned.is_empty() {
        format!("frame_{idx:03}")
    } else {
        cleaned
    }
}

fn develop_to_linear_rgba(
    path: &Path,
    preset: SmartRawPreset,
    registry: &CameraRegistry,
    budget: &ResourceBudget,
) -> DynResult<(&'static str, u32, u32, Vec<[f32; 4]>)> {
    let bytes = fs::read(path)?;
    let ext = match path.extension().and_then(|e| e.to_str()) {
        Some(e) => e.to_ascii_lowercase(),
        None => String::new(),
    };
    if ext == "dng" {
        let dng = decode_dng(&bytes, budget)?;
        let params =
            DevelopParams::from_dng_metadata(&dng.metadata, None)?.with_smart_raw_preset(preset);
        let px = develop_raw_pixels(&dng.mosaic, &params, budget)?;
        return Ok(("dng_smartraw", dng.mosaic.width(), dng.mosaic.height(), px));
    }
    if matches!(
        ext.as_str(),
        "cr2"
            | "cr3"
            | "nef"
            | "arw"
            | "orf"
            | "rw2"
            | "raf"
            | "pef"
            | "srw"
            | "rwl"
            | "3fr"
            | "mos"
            | "erf"
            | "mrw"
    ) {
        let raw = decode_camera_raw(&bytes, budget)?;
        let fallback = registry.lookup_for_raw(&raw.metadata);
        let params = DevelopParams::from_camera_raw_metadata(&raw.metadata, fallback)?
            .with_smart_raw_preset(preset);
        let px = develop_raw_pixels(&raw.mosaic, &params, budget)?;
        return Ok(("raw_smartraw", raw.mosaic.width(), raw.mosaic.height(), px));
    }
    let (_fmt, decoded) = libimg_codec::decode_auto(&bytes, budget)?;
    let (w, h) = (decoded.spec.width, decoded.spec.height);
    let mut px = decoded.to_rgba_f32()?;
    if decoded.spec.color.transfer != TransferFn::Linear {
        srgb_to_linear_span_inplace(&mut px);
    }
    Ok(("raster", w, h, px))
}

fn load_xmp_opt(path: Option<&Path>, budget: &ResourceBudget) -> DynResult<Option<XmpDocument>> {
    match path {
        Some(p) if p.is_file() => Ok(Some(XmpDocument::parse(&fs::read(p)?, budget)?)),
        Some(p) => Err(format!("XMP sidecar not found: {}", p.display()).into()),
        None => Ok(None),
    }
}

fn sidecar_candidate(input: &Path, suffix: &str) -> Option<PathBuf> {
    let stem = input.file_stem()?.to_str()?;
    let parent = input.parent().unwrap_or_else(|| Path::new("."));
    let p = parent.join(format!("{stem}.{suffix}.xmp"));
    p.is_file().then_some(p)
}

fn run(cli: Cli) -> DynResult<()> {
    if !cli.demo && cli.inputs.is_empty() {
        return Err("pass either --demo or one or more --inputs <PATH>".into());
    }
    let mut budget = ResourceBudget::default();
    if let Some(max_live) = cli.max_live_bytes {
        budget.max_live_bytes = max_live;
    }
    budget.validate()?;

    fs::create_dir_all(&cli.out_dir)?;
    let (mut inputs, default_lut_path) = if cli.demo {
        let (paths, lut_p) = generate_demo_inputs(&cli.out_dir.join("inputs"))?;
        (paths, Some(lut_p))
    } else {
        (cli.inputs.clone(), None)
    };
    inputs.sort();

    let lut: CubeLut = match cli.lut.as_deref().or(default_lut_path.as_deref()) {
        Some(p) => parse_cube_lut(&fs::read(p)?, &budget)?,
        None => parse_cube_lut(synth_warm_cube_text(9)?.as_bytes(), &budget)?,
    };
    let lut_opts = LutApplyOptions {
        interpolation: ClutInterpolation::Tetrahedral,
        color_space: LutColorSpace::LinearSrgb,
        strength: cli.lut_strength,
    };
    let p3 = ColorProfile::display_p3();
    let srgb = ColorProfile::srgb();
    let softproof =
        SoftProofTransform::new(&p3, &srgb, &srgb, SoftProofOptions::default(), &budget)?;
    let registry = CameraRegistry::with_builtin_defaults()?;
    let agent_ctx = AgentContext::new(budget.clone())?;

    // Stage 1: Ingest / `probe --agent` NDJSON.
    let probe_opts = AgentProbeOptions::default();
    let records = probe_agent_paths(&inputs, &probe_opts, &agent_ctx)?;
    let probe_ok = records.iter().filter(|r| r.ok).count();
    let mut ndjson = Vec::new();
    write_agent_probe_ndjson(&records, &mut ndjson)?;
    let probe_path = cli.out_dir.join("probe.ndjson");
    fs::write(&probe_path, &ndjson)?;
    if probe_ok != inputs.len() {
        return Err(format!(
            "probe failed for {} of {} input(s)",
            inputs.len() - probe_ok,
            inputs.len()
        )
        .into());
    }

    let masters_dir = cli.out_dir.join("masters");
    let srcset_dir = cli.out_dir.join("srcset");
    let manifests_dir = cli.out_dir.join("manifests");
    let sidecars_dir = cli.out_dir.join("sidecars");
    for d in [&masters_dir, &srcset_dir, &manifests_dir, &sidecars_dir] {
        fs::create_dir_all(d)?;
    }

    let preset = cli.preset.into_preset();
    let metadata_policy = cli.metadata.into_policy();
    let mut frames = Vec::with_capacity(inputs.len());
    let mut sheet_images: Vec<(ImageSpec, Vec<u8>)> = Vec::with_capacity(inputs.len());

    let mut seen_stems = std::collections::BTreeSet::new();
    for (idx, input) in inputs.iter().enumerate() {
        let mut stem = safe_stem(input, idx);
        while !seen_stems.insert(stem.clone()) {
            stem = format!("{stem}_{idx:03}");
        }

        // Stage 2: SmartRAW (or raster) develop to linear RGBA f32.
        let (source_kind, w, h, mut px) =
            develop_to_linear_rgba(input, preset, &registry, &budget)?;

        // Stage 3: .cube LUT grade in linear space.
        lut.apply_rgba_f32_with_options(&mut px, lut_opts)?;

        // Stage 4: ICC soft-proof (Display P3 -> sRGB -> sRGB) & master PNG write.
        // Intentionally interpret sRGB-encoded develop_raw_pixels output as Display P3
        // here to exercise the P3->sRGB soft-proof and out-of-gamut path.
        linear_to_srgb_span_inplace(&mut px);
        let mut proofed = vec![[0.0f32; 4]; px.len()];
        let sp_rep = softproof.apply_rgba_f32(&px, &mut proofed, false, &budget)?;
        let mut rgb8 = Vec::with_capacity(proofed.len() * 3);
        for p in &proofed {
            rgb8.push((p[0].clamp(0.0, 1.0) * 255.0).round() as u8);
            rgb8.push((p[1].clamp(0.0, 1.0) * 255.0).round() as u8);
            rgb8.push((p[2].clamp(0.0, 1.0) * 255.0).round() as u8);
        }
        let rgb_spec = ImageSpec::new(w, h, PixelFormat::RGB8)?;
        let master_png = libimg_codec::encode_png(&rgb_spec, &rgb8)?;
        let master_path = masters_dir.join(format!("{stem}.png"));
        fs::write(&master_path, &master_png)?;

        // Stage 5: Single-decode responsive `srcset` export + JSON manifest.
        let srcset = DagSrcsetSpec {
            from: None,
            out_dir: Some(srcset_dir.to_string_lossy().into_owned()),
            stem: Some(stem.clone()),
            widths: cli.widths.clone(),
            formats: cli.formats.clone(),
            color_spaces: vec![ExportColorSpace::Srgb],
            metadata_policy,
            embed_icc: None,
            allow_upscale: false,
            multichannel_gain_map: false,
        };
        let manifest = export_srcset_path(&master_path, srcset, &agent_ctx)?;
        let manifest_path = manifests_dir.join(format!("{stem}.json"));
        fs::write(&manifest_path, serde_json::to_vec_pretty(&manifest)?)?;

        // Stage 6a: Optional 3-way disjoint XMP sidecar merge.
        let base_p = cli
            .xmp_base
            .clone()
            .or_else(|| sidecar_candidate(input, "base"));
        let ours_p = cli
            .xmp_ours
            .clone()
            .or_else(|| sidecar_candidate(input, "ours"));
        let theirs_p = cli
            .xmp_theirs
            .clone()
            .or_else(|| sidecar_candidate(input, "theirs"));
        let (sidecar_path, xmp_merged_fields, xmp_conflicts) =
            if base_p.is_some() || ours_p.is_some() || theirs_p.is_some() {
                let base_doc =
                    load_xmp_opt(base_p.as_deref(), &budget)?.unwrap_or_else(XmpDocument::new);
                let ours_doc =
                    load_xmp_opt(ours_p.as_deref(), &budget)?.unwrap_or_else(|| base_doc.clone());
                let theirs_doc =
                    load_xmp_opt(theirs_p.as_deref(), &budget)?.unwrap_or_else(|| base_doc.clone());
                let merged = merge_xmp_disjoint(&base_doc, &ours_doc, &theirs_doc, &budget)?;
                let xml = merged.document.to_xml_with_budget(&budget)?;
                let out_xmp = sidecars_dir.join(format!("{stem}.xmp"));
                fs::write(&out_xmp, xml.as_bytes())?;
                (
                    Some(format!("sidecars/{stem}.xmp")),
                    merged.merged_fields,
                    merged.conflicts.len(),
                )
            } else {
                (None, Vec::new(), 0)
            };

        sheet_images.push((rgb_spec, rgb8));
        frames.push(FrameReceipt {
            stem: stem.clone(),
            source_kind: source_kind.to_owned(),
            width: w,
            height: h,
            master_path: format!("masters/{stem}.png"),
            softproof_oog_pct: sp_rep.out_of_gamut_pct,
            softproof_max_delta_e76: sp_rep.max_gamut_delta_e,
            srcset_manifest: format!("manifests/{stem}.json"),
            srcset_outputs: manifest.outputs.len(),
            srcset_total_bytes: manifest.total_bytes,
            sidecar_path,
            xmp_merged_fields,
            xmp_conflicts,
        });
    }

    // Stage 6b: Contact sheet composition.
    let cols = if sheet_images.len() <= 1 {
        1
    } else if sheet_images.len() <= 4 {
        2
    } else {
        4
    };
    let sheet_spec = ContactSheetSpec {
        columns: cols,
        cell_width: 160,
        cell_height: 120,
        padding: 4,
        border_px: 1,
        draw_frame_indices: true,
        ..ContactSheetSpec::default()
    };
    let items: Vec<ContactSheetItem<'_>> = sheet_images
        .iter()
        .enumerate()
        .map(|(idx, (spec, data))| ContactSheetItem {
            frame_index: u32::try_from(idx).unwrap_or(u32::MAX),
            spec,
            data,
            mode: ContactSheetCellMode::Fit,
        })
        .collect();
    let sheet = compose_contact_sheet(&items, &sheet_spec, &budget)?;
    let sheet_png = libimg_codec::encode_png(&sheet.spec, &sheet.data)?;
    fs::write(cli.out_dir.join("contact_sheet.png"), &sheet_png)?;

    let receipt = PipelineReceipt {
        schema: "libimg.example.mudroom_pipeline@v1",
        probe_ndjson: "probe.ndjson".to_owned(),
        probe_ok,
        contact_sheet: "contact_sheet.png".to_owned(),
        contact_sheet_width: sheet.spec.width,
        contact_sheet_height: sheet.spec.height,
        frames,
    };
    let json = serde_json::to_string_pretty(&receipt)?;
    fs::write(cli.out_dir.join("summary.json"), format!("{json}\n"))?;
    println!("{json}");
    Ok(())
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("mudroom_pipeline error: {err}");
            ExitCode::FAILURE
        }
    }
}
