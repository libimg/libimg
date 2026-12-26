use libimg_core::{BitDepth, CfaPattern, ImgError};
use libimg_raw::{CameraProfile, CameraRegistry, DevelopParams, DngMetadata, RawMosaicBuffer};

#[test]
fn builtin_camera_registry_loads_and_matches() {
    let reg = CameraRegistry::with_builtin_defaults().unwrap();
    assert!(reg.len() >= 2);

    let dng = reg.lookup_make_model("Generic", "DNG Bayer").unwrap();
    assert_eq!(dng.cfa_pattern, CfaPattern::Rggb);
    assert_eq!(dng.bit_depth, 12);

    let apsc = reg
        .lookup_unique_model("LibImg Labs Synthetic APS-C 14-bit")
        .unwrap();
    assert_eq!(apsc.bit_depth, 14);
    assert_eq!(apsc.white_level, [16383.0; 4]);

    let mosaic =
        RawMosaicBuffer::new(4, 4, CfaPattern::Rggb, BitDepth::B14, vec![100; 16]).unwrap();
    let mut meta = DngMetadata::from_mosaic(&mosaic).unwrap();
    meta.unique_camera_model = Some("libimg labs synthetic aps-c 14-bit".to_owned());
    meta.black_level = None;
    meta.white_level = None;
    let matched = reg
        .lookup_unique_model(meta.unique_camera_model.as_deref().unwrap())
        .unwrap();
    assert_eq!(matched.id, apsc.id);

    let params = DevelopParams::from_dng_metadata(&meta, Some(matched)).unwrap();
    assert_eq!(params.black_level, matched.black_level);
    assert_eq!(params.white_level, matched.white_level);
}

#[test]
fn camera_registry_hot_loads_from_temp_dir() {
    let dir = tempfile::tempdir().unwrap();
    let p_path = dir.path().join("custom_cam.toml");
    let toml_src = r#"
id = "custom_cam"
make = "Acme"
model = "RawOne"
unique_camera_model = "Acme RawOne"
cfa_pattern = "bggr"
bit_depth = 14
black_level = [128.0, 128.0, 128.0, 128.0]
white_level = [16000.0, 16000.0, 16000.0, 16000.0]
as_shot_neutral = [0.55, 1.0, 0.72]
color_matrix_1 = [
  [1.4, -0.3, -0.1],
  [-0.2, 1.25, -0.05],
  [0.02, -0.32, 1.3],
]
"#;
    std::fs::write(&p_path, toml_src).unwrap();

    let mut reg = CameraRegistry::new();
    let loaded = reg.load_dir(dir.path()).unwrap();
    assert_eq!(loaded, 1);

    let prof = reg.get("custom_cam").unwrap();
    assert_eq!(prof.cfa_pattern, CfaPattern::Bggr);
    assert_eq!(prof.as_shot_neutral, [0.55, 1.0, 0.72]);
}

#[test]
fn invalid_camera_toml_profiles_fail_validation() {
    let bad_levels = r#"
id = "bad_levels"
make = "Acme"
model = "Broken"
cfa_pattern = "rggb"
bit_depth = 12
black_level = [4000.0, 4000.0, 4000.0, 4000.0]
white_level = [1000.0, 1000.0, 1000.0, 1000.0]
as_shot_neutral = [1.0, 1.0, 1.0]
color_matrix_1 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
"#;
    let err = CameraProfile::from_toml_str(bad_levels).unwrap_err();
    assert!(matches!(err, ImgError::MalformedContainer { .. }));

    let singular_matrix = r#"
id = "singular"
make = "Acme"
model = "Broken"
cfa_pattern = "rggb"
bit_depth = 12
black_level = [0.0, 0.0, 0.0, 0.0]
white_level = [4095.0, 4095.0, 4095.0, 4095.0]
as_shot_neutral = [1.0, 1.0, 1.0]
color_matrix_1 = [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
"#;
    let err2 = CameraProfile::from_toml_str(singular_matrix).unwrap_err();
    assert!(matches!(err2, ImgError::MalformedContainer { .. }));

    // Unknown TOML field rejected (deny_unknown_fields)
    let unknown_field = r#"
id = "typo"
make = "Acme"
model = "Typo"
cfa_pattern = "rggb"
bit_depth = 12
black_level = 0.0
white_level = 4095.0
color_matrix_one = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
"#;
    assert!(matches!(
        CameraProfile::from_toml_str(unknown_field).unwrap_err(),
        ImgError::MalformedContainer { .. }
    ));
}

#[test]
fn camera_registry_load_dir_is_atomic_on_invalid_file() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("01_valid.toml"),
        r#"
id = "valid_cam"
make = "Acme"
model = "Good"
cfa_pattern = "rggb"
bit_depth = 12
black_level = 0.0
white_level = 4095.0
"#,
    )
    .unwrap();
    std::fs::write(
        dir.path().join("02_broken.toml"),
        r#"
id = "broken_cam"
make = "Acme"
model = "Bad"
cfa_pattern = "rggb"
bit_depth = 12
black_level = 4095.0
white_level = 4095.0
"#,
    )
    .unwrap();

    let mut reg = CameraRegistry::new();
    assert!(reg.load_dir(dir.path()).is_err());
    assert!(
        reg.is_empty(),
        "load_dir must not partially mutate registry on error"
    );
}

#[test]
fn packaged_camera_profiles_match_repo_configs_byte_for_byte() {
    let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let packaged_dir = manifest_dir.join("assets/cameras");
    let repo_dir = manifest_dir.join("../../configs/cameras");

    let list_entries = |dir: &std::path::Path, skip_gitkeep: bool| -> Vec<String> {
        let mut names = Vec::new();
        for entry in std::fs::read_dir(dir)
            .unwrap_or_else(|e| panic!("failed reading {}: {e}", dir.display()))
        {
            let entry = entry.unwrap();
            let name = entry.file_name().into_string().expect("UTF-8 filename");
            if skip_gitkeep && name == ".gitkeep" {
                continue;
            }
            assert!(
                entry.file_type().unwrap().is_file(),
                "{} must be a regular file (not a symlink or directory)",
                entry.path().display()
            );
            assert!(
                name.ends_with(".toml"),
                "unexpected non-TOML entry in {}: {name}",
                dir.display()
            );
            names.push(name);
        }
        names.sort();
        names
    };

    let packaged_names = list_entries(&packaged_dir, false);
    let repo_names = list_entries(&repo_dir, true);
    assert!(!repo_names.is_empty(), "configs/cameras must not be empty");
    assert_eq!(
        packaged_names, repo_names,
        "crates/libimg-raw/assets/cameras and configs/cameras filename sets drifted"
    );

    let builtin = CameraRegistry::with_builtin_defaults().unwrap();
    assert_eq!(
        builtin.len(),
        repo_names.len(),
        "EMBEDDED_PROFILES count must match configs/cameras/*.toml"
    );

    for name in &repo_names {
        let packaged_bytes = std::fs::read(packaged_dir.join(name)).unwrap();
        let repo_bytes = std::fs::read(repo_dir.join(name)).unwrap();
        assert_eq!(
            packaged_bytes, repo_bytes,
            "crates/libimg-raw/assets/cameras/{name} drifted from configs/cameras/{name}"
        );
        let parsed =
            CameraProfile::from_toml_str(std::str::from_utf8(&packaged_bytes).unwrap()).unwrap();
        assert_eq!(
            builtin.get(&parsed.id),
            Some(&parsed),
            "builtin CameraRegistry missing or drifted from {name}"
        );
    }
}
