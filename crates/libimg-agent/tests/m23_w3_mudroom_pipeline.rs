//! M23 Wave 3 integration tests for the stateless, pure-image Mudroom batch
//! pipeline example (`crates/libimg-agent/examples/mudroom_pipeline.rs`) and
//! companion CLI workflow script (`examples/mudroom_cli_pipeline.sh`).

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use libimg::{ImageSpec, PixelFormat, ResourceBudget, XmpDocument};
use libimg_agent::{AGENT_PROBE_SCHEMA_VERSION, EXPORT_MANIFEST_SCHEMA_VERSION};

fn libimg_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_img"))
}

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

fn mudroom_example_bin() -> PathBuf {
    static BIN: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();
    BIN.get_or_init(|| {
        let profile_dir = libimg_bin().parent().expect("profile dir").to_path_buf();
        let exe = format!("mudroom_pipeline{}", std::env::consts::EXE_SUFFIX);
        let candidate = profile_dir.join("examples").join(exe);
        if !candidate.is_file() {
            let target_dir = profile_dir.parent().expect("target dir");
            let mut cmd = Command::new(env!("CARGO"));
            cmd.args([
                "build",
                "--locked",
                "--offline",
                "-p",
                "libimg-agent",
                "--example",
                "mudroom_pipeline",
            ]);
            match profile_dir.file_name().and_then(|s| s.to_str()) {
                Some("debug") | None => {}
                Some("release") => {
                    cmd.arg("--release");
                }
                Some(profile) => {
                    cmd.args(["--profile", profile]);
                }
            }
            let status = cmd
                .arg("--target-dir")
                .arg(target_dir)
                .current_dir(workspace_root())
                .status()
                .expect("invoke cargo build --example mudroom_pipeline");
            assert!(status.success(), "building mudroom_pipeline example failed");
        }
        candidate
    })
    .clone()
}

fn collect_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(dir).expect("read_dir") {
        let p = entry.expect("entry").path();
        if p.is_dir() {
            collect_files(&p, out);
        } else {
            out.push(p);
        }
    }
}

#[test]
fn mudroom_pipeline_demo_is_pure_image_complete_and_deterministic() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let out1 = tmp.path().join("run1");
    let out2 = tmp.path().join("run2");
    let bin = mudroom_example_bin();

    for out in [&out1, &out2] {
        let res = Command::new(&bin)
            .args([
                "--demo",
                "--widths",
                "96,180",
                "--formats",
                "jpeg,webp,png",
                "--out-dir",
            ])
            .arg(out)
            .output()
            .expect("run mudroom_pipeline --demo");
        assert!(
            res.status.success(),
            "stderr: {}",
            String::from_utf8_lossy(&res.stderr)
        );
    }

    // Summary receipt is identical across runs (deterministic, relative paths).
    let s1 = fs::read_to_string(out1.join("summary.json")).expect("summary1");
    let s2 = fs::read_to_string(out2.join("summary.json")).expect("summary2");
    assert_eq!(s1, s2, "demo summary must be deterministic");
    let summary: serde_json::Value = serde_json::from_str(&s1).expect("parse summary");
    assert_eq!(summary["probe_ok"], 4);
    let frames = summary["frames"].as_array().expect("frames array");
    assert_eq!(frames.len(), 4);

    // 1. probe.ndjson has 4 valid schema-bound records.
    let probe_txt = fs::read_to_string(out1.join("probe.ndjson")).expect("probe.ndjson");
    let probe_lines: Vec<&str> = probe_txt.lines().collect();
    assert_eq!(probe_lines.len(), 4);
    for ln in probe_lines {
        let rec: serde_json::Value = serde_json::from_str(ln).expect("probe line json");
        assert_eq!(rec["v"], AGENT_PROBE_SCHEMA_VERSION);
        assert_eq!(rec["ok"], true);
    }

    // 2. Each frame produced a master PNG, single-decode 6-branch srcset manifest,
    //    and a cleanly merged XMP sidecar preserving both sides + foreign namespace.
    let budget = ResourceBudget::default();
    for fr in frames {
        let stem = fr["stem"].as_str().expect("stem");
        assert_eq!(fr["source_kind"], "dng_smartraw");
        assert_eq!(fr["srcset_outputs"], 6); // 2 widths x 3 formats
        assert_eq!(fr["xmp_conflicts"], 0);

        let master_bytes = fs::read(out1.join(format!("masters/{stem}.png"))).expect("master");
        let (_fmt, master) = libimg_codec::decode_auto(&master_bytes, &budget).expect("decode");
        assert_eq!((master.spec.width, master.spec.height), (180, 120));

        let m_txt = fs::read_to_string(out1.join(format!("manifests/{stem}.json"))).expect("man");
        let man: serde_json::Value = serde_json::from_str(&m_txt).expect("parse man");
        assert_eq!(man["schema_version"], EXPORT_MANIFEST_SCHEMA_VERSION);
        assert_eq!(man["decode_count"], 1);
        let outputs = man["outputs"].as_array().expect("outputs");
        assert_eq!(outputs.len(), 6);
        for o in outputs {
            let p = Path::new(o["path"].as_str().expect("output path"));
            assert!(p.is_file(), "missing srcset artifact {}", p.display());
        }

        let xmp_bytes = fs::read(out1.join(format!("sidecars/{stem}.xmp"))).expect("xmp");
        let xmp_str = std::str::from_utf8(&xmp_bytes).expect("utf8 xmp");
        assert!(
            xmp_str.contains(&format!("demo-{stem}")),
            "foreign namespace attribute must be preserved: {xmp_str}"
        );
        let doc = XmpDocument::parse(&xmp_bytes, &budget).expect("parse merged xmp");
        assert!(doc.metadata.rating.unwrap_or(0) >= 3);
        assert!(doc.metadata.label.is_some());
        assert!(doc.metadata.title.is_some());
    }

    // 3. Contact sheet decodes cleanly and matches across runs.
    let cs1 = fs::read(out1.join("contact_sheet.png")).expect("cs1");
    let cs2 = fs::read(out2.join("contact_sheet.png")).expect("cs2");
    assert_eq!(cs1, cs2);
    let (_fmt, cs_img) = libimg_codec::decode_auto(&cs1, &budget).expect("decode cs");
    assert_eq!(
        cs_img.spec.width,
        summary["contact_sheet_width"].as_u64().expect("w") as u32
    );
    assert_eq!(
        cs_img.spec.height,
        summary["contact_sheet_height"].as_u64().expect("h") as u32
    );

    // 4. Strictly pure-image: zero catalog / database files emitted.
    let mut files = Vec::new();
    collect_files(&out1, &mut files);
    for f in &files {
        let ext = f.extension().and_then(|e| e.to_str()).unwrap_or("");
        assert!(
            !matches!(ext, "sqlite" | "sqlite3" | "db" | "lrcat" | "cocatalogdb"),
            "unexpected database/catalog artifact: {}",
            f.display()
        );
    }
}

#[test]
fn mudroom_pipeline_reports_xmp_conflict_and_fails_closed_on_bad_input() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let bin = mudroom_example_bin();
    let budget = ResourceBudget::default();

    // Small raster PNG input + conflicting `xmp:Rating` (base=1, ours=5, theirs=2).
    let spec = ImageSpec::new(32, 24, PixelFormat::RGB8).expect("spec");
    let rgb: Vec<u8> = (0..32 * 24 * 3).map(|i| ((i * 7) & 0xFF) as u8).collect();
    let png_path = tmp.path().join("shot.png");
    fs::write(
        &png_path,
        libimg_codec::encode_png(&spec, &rgb).expect("png"),
    )
    .expect("write png");

    let mk_xmp = |rating: i8, label: Option<&str>| -> String {
        let mut d = XmpDocument::new();
        d.metadata.rating = Some(rating);
        d.metadata.label = label.map(str::to_owned);
        d.to_xml_with_budget(&budget).expect("xml")
    };
    let base_p = tmp.path().join("base.xmp");
    let ours_p = tmp.path().join("ours.xmp");
    let theirs_p = tmp.path().join("theirs.xmp");
    fs::write(&base_p, mk_xmp(1, None)).expect("base");
    fs::write(&ours_p, mk_xmp(5, None)).expect("ours");
    fs::write(&theirs_p, mk_xmp(2, Some("Red"))).expect("theirs");

    let out = tmp.path().join("out");
    let res = Command::new(&bin)
        .args(["--widths", "16,32", "--formats", "png", "--out-dir"])
        .arg(&out)
        .arg("--inputs")
        .arg(&png_path)
        .arg("--xmp-base")
        .arg(&base_p)
        .arg("--xmp-ours")
        .arg(&ours_p)
        .arg("--xmp-theirs")
        .arg(&theirs_p)
        .output()
        .expect("run conflict case");
    assert!(
        res.status.success(),
        "{}",
        String::from_utf8_lossy(&res.stderr)
    );
    let summary: serde_json::Value =
        serde_json::from_slice(&res.stdout).expect("parse stdout summary");
    assert_eq!(summary["frames"][0]["source_kind"], "raster");
    assert_eq!(summary["frames"][0]["xmp_conflicts"], 1);
    let merged = XmpDocument::parse(
        &fs::read(out.join("sidecars/shot.xmp")).expect("merged"),
        &budget,
    )
    .expect("parse");
    assert_eq!(merged.metadata.rating, Some(1), "conflict preserves base");
    assert_eq!(merged.metadata.label.as_deref(), Some("Red"));

    // Missing input fails closed with non-zero exit.
    let bad = Command::new(&bin)
        .arg("--out-dir")
        .arg(tmp.path().join("bad_out"))
        .arg("--inputs")
        .arg(tmp.path().join("missing.dng"))
        .output()
        .expect("run missing");
    assert!(!bad.status.success());

    // Neither --demo nor --inputs fails closed.
    let empty = Command::new(&bin)
        .arg("--out-dir")
        .arg(tmp.path().join("empty_out"))
        .output()
        .expect("run empty");
    assert!(!empty.status.success());
}

#[cfg(unix)]
#[test]
fn mudroom_cli_shell_script_runs_end_to_end() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let script = workspace_root().join("examples/mudroom_cli_pipeline.sh");
    for (env_var, subdir) in [("IMG_BIN", "cli_out"), ("LIBIMG_BIN", "cli_out_legacy")] {
        let out = tmp.path().join(subdir);
        let res = Command::new("bash")
            .arg(&script)
            .arg(&out)
            .env_remove("IMG_BIN")
            .env_remove("LIBIMG_BIN")
            .env(env_var, libimg_bin())
            .env("MUDROOM_EXAMPLE_BIN", mudroom_example_bin())
            .env("SRCSET_WIDTHS", "96,180")
            .env("SRCSET_FORMATS", "jpeg,png")
            .output()
            .expect("run mudroom_cli_pipeline.sh");
        assert!(
            res.status.success(),
            "{env_var} stdout: {}\nstderr: {}",
            String::from_utf8_lossy(&res.stdout),
            String::from_utf8_lossy(&res.stderr)
        );
        let cli_probe = fs::read_to_string(out.join("cli_probe.ndjson")).expect("cli_probe");
        assert_eq!(cli_probe.lines().count(), 4);
        for stem in ["cam_a_rggb", "cam_b_bggr", "cam_c_grbg", "cam_d_xtrans"] {
            let man = fs::read_to_string(out.join(format!("cli_manifests/{stem}.ndjson")))
                .expect("cli manifest");
            assert_eq!(
                man.lines().count(),
                4,
                "{env_var} {stem} expected 2 widths x 2 formats"
            );
        }
        assert!(out.join("contact_sheet.png").is_file());
    }
}
