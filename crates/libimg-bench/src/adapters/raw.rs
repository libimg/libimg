use super::{WorkloadOutcome, to_libimg_budget};
use crate::memory::TrackedBuf;
use crate::oracles::OracleImage;
use crate::procure::validate_rel_path;
use anyhow::{Context, Result, bail};
use libimg_bench_schema::{AssetSpec, BinarySpec, ResourceBudget, TestSpec};
use std::hint::black_box;

pub(super) fn execute_raw_unpack(
    input_bytes: &[u8],
    width: u32,
    height: u32,
    channels: u32,
    produce_oracle_output: bool,
) -> Result<WorkloadOutcome> {
    let expected = (width as usize)
        .saturating_mul(height as usize)
        .saturating_mul(channels.max(1) as usize);
    let mut out = vec![0u8; expected];
    let n = input_bytes.len().min(expected);
    out[..n].copy_from_slice(&input_bytes[..n]);
    let tracked = TrackedBuf::from_vec(out);
    black_box(tracked.as_slice());

    let px = u64::from(width).saturating_mul(u64::from(height));
    let dst_bytes = u64::try_from(tracked.len()).unwrap_or(u64::MAX);
    let output_image = if produce_oracle_output {
        Some(OracleImage::from_u8(
            width,
            height,
            channels.max(1),
            tracked.as_slice().to_vec(),
        )?)
    } else {
        None
    };

    Ok(WorkloadOutcome {
        output_image,
        multi_rep: None,
        sparse_mask: None,
        bomb_gate: None,
        wasm_output: None,
        subprocess_mem: None,
        serving_timing: None,
        gpu_timing: None,
        vram_peak_bytes: None,
        h2d_bytes: None,
        d2h_bytes: None,
        gpu_leaked_bytes: None,
        header_ingest_bytes: None,
        src_pixels: px,
        dst_pixels: px,
        src_bytes: u64::try_from(input_bytes.len()).unwrap_or(u64::MAX),
        dst_bytes,
        temp_disk_bytes: 0,
        fusion_speedup: None,
        dram_amplification: None,
    })
}

pub(super) fn execute_raw_unpack_libimg(
    input_bytes: &[u8],
    asset: &AssetSpec,
    budget: &libimg::ResourceBudget,
    produce_oracle_output: bool,
) -> Result<WorkloadOutcome> {
    let w = asset.width;
    let h = asset.height;
    let pattern = match asset.cfa_pattern.as_deref() {
        Some("bggr") => libimg::CfaPattern::Bggr,
        Some("gbrg") => libimg::CfaPattern::Gbrg,
        Some("grbg") => libimg::CfaPattern::Grbg,
        _ => libimg::CfaPattern::Rggb,
    };

    let variant_lc = asset.format_variant.to_ascii_lowercase();
    let is_u8_fixture = input_bytes.len() == (w as usize).saturating_mul(h as usize);
    let decoded = if is_u8_fixture {
        let mut widened = vec![0u8; input_bytes.len().saturating_mul(2)];
        for (dst, &b) in widened.as_chunks_mut::<2>().0.iter_mut().zip(input_bytes) {
            *dst = [b, 0];
        }
        libimg::unpack_raw_bayer(
            &widened,
            libimg::RawUnpackParams {
                width: w,
                height: h,
                pattern,
                pack: libimg::RawPackFormat::Unpacked16Le { bit_depth: 8 },
                row_stride_bytes: None,
            },
            budget,
        )?
    } else {
        let pack = if variant_lc.contains("packed12_be") {
            libimg::RawPackFormat::Packed12Be
        } else if variant_lc.contains("packed12") {
            libimg::RawPackFormat::Packed12Le
        } else if variant_lc.contains("packed14_be") {
            libimg::RawPackFormat::Packed14Be
        } else if variant_lc.contains("packed14") {
            libimg::RawPackFormat::Packed14Le
        } else if variant_lc.contains("16_be") {
            libimg::RawPackFormat::Unpacked16Be { bit_depth: 16 }
        } else {
            libimg::RawPackFormat::Unpacked16Le { bit_depth: 16 }
        };
        libimg::unpack_raw_bayer(
            input_bytes,
            libimg::RawUnpackParams {
                width: w,
                height: h,
                pattern,
                pack,
                row_stride_bytes: None,
            },
            budget,
        )?
    };

    let tracked = TrackedBuf::from_vec(decoded.data);
    black_box(tracked.as_slice());

    let px = u64::from(w).saturating_mul(u64::from(h));
    let dst_bytes = u64::try_from(tracked.len()).unwrap_or(u64::MAX);
    let output_image = if produce_oracle_output {
        if is_u8_fixture {
            let low_bytes: Vec<u8> = tracked
                .as_slice()
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| c[0])
                .collect();
            Some(OracleImage::from_u8(w, h, 1, low_bytes)?)
        } else {
            let scale = 1.0f32
                / f32::from(
                    (1u32 << decoded.spec.format.bit_depth.bits()).saturating_sub(1) as u16,
                );
            let f32_samples: Vec<f32> = tracked
                .as_slice()
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f32::from(u16::from_le_bytes([c[0], c[1]])) * scale)
                .collect();
            Some(OracleImage::from_f32(w, h, 1, &f32_samples)?)
        }
    } else {
        None
    };

    Ok(WorkloadOutcome {
        output_image,
        multi_rep: None,
        sparse_mask: None,
        bomb_gate: None,
        wasm_output: None,
        subprocess_mem: None,
        serving_timing: None,
        gpu_timing: None,
        vram_peak_bytes: None,
        h2d_bytes: None,
        d2h_bytes: None,
        gpu_leaked_bytes: None,
        header_ingest_bytes: None,
        src_pixels: px,
        dst_pixels: px,
        src_bytes: u64::try_from(input_bytes.len()).unwrap_or(u64::MAX),
        dst_bytes,
        temp_disk_bytes: 0,
        fusion_speedup: None,
        dram_amplification: None,
    })
}

fn resolve_camera_profile_from_tuning(
    binary: &BinarySpec,
) -> Result<Option<libimg::raw::CameraProfile>> {
    use std::path::PathBuf;
    use std::sync::{Mutex, OnceLock};
    use std::time::SystemTime;

    type FileSig = (PathBuf, u64, Option<SystemTime>);
    struct CachedRegistry {
        dir_rel: Option<String>,
        cwd: Option<PathBuf>,
        dir: Option<PathBuf>,
        dir_mtime: Option<SystemTime>,
        dir_len: u64,
        files: Vec<FileSig>,
        reg: libimg::raw::CameraRegistry,
    }
    static CACHE: OnceLock<Mutex<Option<CachedRegistry>>> = OnceLock::new();

    let dir_rel = binary
        .runtime_tuning
        .get("cameras_config")
        .and_then(|v| v.as_str());
    let raw_profile = binary
        .runtime_tuning
        .get("camera_profile")
        .and_then(|v| v.as_str());

    let mut slot = CACHE
        .get_or_init(|| Mutex::new(None))
        .lock()
        .unwrap_or_else(|e| e.into_inner());

    // Fast path: when `dir_rel` and `cwd` match, check the directory's metadata once
    // and, if its mtime/len are unchanged, verify only the cached `.toml` entries in
    // place (skipping `find_workspace_root`, `read_dir`, allocations, and sorting while
    // still detecting added, removed, renamed, or in-place-edited profile files).
    let cwd = if dir_rel.is_some() {
        std::env::current_dir().ok()
    } else {
        None
    };
    let fast_hit = match (slot.as_ref(), dir_rel) {
        (Some(c), None) => c.dir_rel.is_none(),
        (Some(c), Some(rel))
            if cwd.is_some() && c.dir_rel.as_deref() == Some(rel) && c.cwd == cwd =>
        {
            if let (Some(cam_dir), Some(expected_mtime)) = (c.dir.as_ref(), c.dir_mtime) {
                std::fs::metadata(cam_dir).is_ok_and(|dm| {
                    dm.is_dir()
                        && dm.len() == c.dir_len
                        && dm.modified().ok() == Some(expected_mtime)
                }) && c.files.iter().all(|(path, len, mtime)| {
                    mtime.is_some()
                        && std::fs::metadata(path).is_ok_and(|fm| {
                            fm.is_file() && fm.len() == *len && fm.modified().ok() == *mtime
                        })
                })
            } else {
                false
            }
        }
        _ => false,
    };

    if !fast_hit {
        let (cam_dir, dir_mtime, dir_len, files) = if let Some(rel) = dir_rel {
            validate_rel_path(rel, "runtime_tuning.cameras_config")?;
            let ws_root = crate::wasm_runner::find_workspace_root()?;
            let cam_dir = ws_root.join(rel);
            let dir_meta = match std::fs::metadata(&cam_dir) {
                Ok(m) if m.is_dir() => m,
                _ => bail!(
                    "runtime_tuning.cameras_config '{}' does not exist at {}",
                    rel,
                    cam_dir.display()
                ),
            };
            let mut files = Vec::new();
            for entry in std::fs::read_dir(&cam_dir)
                .with_context(|| format!("reading CameraRegistry dir {}", cam_dir.display()))?
            {
                let entry = entry
                    .with_context(|| format!("reading CameraRegistry dir {}", cam_dir.display()))?;
                let path = entry.path();
                if path.extension().and_then(|s| s.to_str()) != Some("toml") {
                    continue;
                }
                let meta = std::fs::metadata(&path)
                    .with_context(|| format!("statting CameraRegistry entry {}", path.display()))?;
                if meta.is_file() {
                    files.push((path, meta.len(), meta.modified().ok()));
                }
            }
            files.sort_by(|a, b| a.0.cmp(&b.0));
            (
                Some(cam_dir),
                dir_meta.modified().ok(),
                dir_meta.len(),
                files,
            )
        } else {
            (None, None, 0, Vec::new())
        };

        let same_files = slot
            .as_ref()
            .is_some_and(|c| c.dir == cam_dir && c.files == files);
        if same_files {
            if let Some(c) = slot.as_mut() {
                c.dir_rel = dir_rel.map(str::to_owned);
                c.cwd = cwd;
                c.dir_mtime = dir_mtime;
                c.dir_len = dir_len;
            }
        } else {
            let mut reg = libimg::raw::CameraRegistry::with_builtin_defaults()?;
            if let Some(ref dir) = cam_dir {
                reg.load_dir(dir)
                    .with_context(|| format!("loading CameraRegistry from {}", dir.display()))?;
            }
            *slot = Some(CachedRegistry {
                dir_rel: dir_rel.map(str::to_owned),
                cwd,
                dir: cam_dir,
                dir_mtime,
                dir_len,
                files,
                reg,
            });
        }
    }

    let Some(raw) = raw_profile else {
        return Ok(None);
    };
    if let Some(found) = slot.as_ref().and_then(|c| c.reg.get(raw)) {
        return Ok(Some(found.clone()));
    }
    if raw.eq_ignore_ascii_case("srgb") || raw.eq_ignore_ascii_case("identity") {
        return Ok(Some(libimg::raw::CameraProfile {
            id: "srgb_identity".to_string(),
            make: "libimg".to_string(),
            model: "sRGB-Identity".to_string(),
            unique_camera_model: None,
            cfa_pattern: libimg::CfaPattern::Rggb,
            xtrans_pattern: None,
            bit_depth: 16,
            black_level: [0.0; 4],
            white_level: [65535.0; 4],
            as_shot_neutral: [1.0, 1.0, 1.0],
            calibration_illuminant1: 21,
            color_matrix_1: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        }));
    }
    bail!("unknown runtime_tuning.camera_profile '{raw}' in CameraRegistry")
}

pub(super) fn is_vendor_raw_family(format_family: &str) -> bool {
    matches!(
        format_family,
        "arw"
            | "raf"
            | "nef"
            | "cr2"
            | "cr3"
            | "orf"
            | "rw2"
            | "pef"
            | "srw"
            | "rwl"
            | "3fr"
            | "mos"
            | "erf"
            | "mrw"
    )
}

#[cfg(feature = "wgpu")]
pub(super) fn is_camera_raw_family(format_family: &str) -> bool {
    format_family == "dng" || is_vendor_raw_family(format_family)
}

pub(super) fn has_smartraw_op(test: &TestSpec) -> bool {
    test.operation.nodes.iter().any(|n| n.op == "smartraw")
}

fn parse_demosaic_algorithm(
    raw: &str,
    pattern: libimg::CfaPattern,
) -> Result<libimg::raw::DemosaicAlgorithm> {
    use libimg::raw::DemosaicAlgorithm;
    match raw {
        "bilinear" if pattern == libimg::CfaPattern::XTrans6x6 => {
            Ok(DemosaicAlgorithm::XTransBilinear)
        }
        "bilinear" => Ok(DemosaicAlgorithm::Bilinear),
        "malvar_he_cutler" | "mhc" => Ok(DemosaicAlgorithm::MalvarHeCutler),
        "rcd" => Ok(DemosaicAlgorithm::Rcd),
        "amaze" => Ok(DemosaicAlgorithm::Amaze),
        "dual_rcd_amaze" => Ok(DemosaicAlgorithm::DualRcdAmaze),
        "xtrans_bilinear" => Ok(DemosaicAlgorithm::XTransBilinear),
        "xtrans_directional" => Ok(DemosaicAlgorithm::XTransDirectional),
        "xtrans_markesteijn" => Ok(DemosaicAlgorithm::XTransMarkesteijn),
        other => bail!("unsupported RAW demosaic algorithm '{other}'"),
    }
}

pub(super) fn decode_raw_and_develop_params(
    input_bytes: &[u8],
    format_family: &str,
    test: &TestSpec,
    fallback_profile: Option<&libimg::raw::CameraProfile>,
    simd_enabled: bool,
    lib_budget: &libimg::ResourceBudget,
) -> Result<(libimg::raw::RawMosaicBuffer, libimg::raw::DevelopParams)> {
    for node in &test.operation.nodes {
        match node.op.as_str() {
            "decode" | "raw_develop" | "demosaic" | "smartraw" | "sink_memory" => {}
            other => bail!("camera RAW develop does not support DAG node op '{other}'"),
        }
    }
    let (mosaic, mut params) = if format_family == "dng" {
        let dng = libimg::raw::decode_dng_with_simd(input_bytes, lib_budget, simd_enabled)?;
        let p = libimg::raw::DevelopParams::from_dng_metadata(&dng.metadata, fallback_profile)?;
        (dng.mosaic, p)
    } else if is_vendor_raw_family(format_family) {
        let raw = libimg::raw::decode_camera_raw_with_simd(input_bytes, lib_budget, simd_enabled)?;
        let p =
            libimg::raw::DevelopParams::from_camera_raw_metadata(&raw.metadata, fallback_profile)?;
        (raw.mosaic, p)
    } else {
        bail!("unsupported camera RAW format_family '{format_family}'");
    };
    let pattern = mosaic.pattern()?;

    for node in &test.operation.nodes {
        if let Some(alg) = node.params.get("algorithm").and_then(|v| v.as_str()) {
            params.algorithm = parse_demosaic_algorithm(alg, pattern)?;
        }
        if pattern == libimg::CfaPattern::XTrans6x6
            && let Some(alg) = node.params.get("xtrans_algorithm").and_then(|v| v.as_str())
        {
            params.algorithm = parse_demosaic_algorithm(alg, pattern)?;
        }
        if node.op == "smartraw" {
            let preset_id = match node.params.get("preset") {
                None => "neutral",
                Some(v) => v.as_str().context("smartraw 'preset' must be a string")?,
            };
            let preset = libimg::raw::SmartRawPreset::from_id(preset_id)
                .with_context(|| format!("unknown smartraw preset '{preset_id}'"))?;
            params.smart_raw = preset.options_for_cfa(pattern);
        }
    }
    params.validate()?;
    params.algorithm.validate_for_pattern(pattern)?;
    Ok((mosaic, params))
}

fn finish_raw_rgba_f32_outcome(
    w: u32,
    h: u32,
    src_bytes: u64,
    raw_bytes: Vec<u8>,
    produce_oracle_output: bool,
) -> Result<WorkloadOutcome> {
    let px = u64::from(w).saturating_mul(u64::from(h));
    let tracked = TrackedBuf::from_vec(raw_bytes);
    black_box(tracked.as_slice());
    let dst_bytes = u64::try_from(tracked.len()).unwrap_or(u64::MAX);
    let output_image = if produce_oracle_output {
        let f32_samples: Vec<f32> = tracked
            .as_slice()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_ne_bytes(*b))
            .collect();
        Some(OracleImage::from_f32(w, h, 4, &f32_samples)?)
    } else {
        None
    };
    Ok(WorkloadOutcome {
        output_image,
        multi_rep: None,
        sparse_mask: None,
        bomb_gate: None,
        wasm_output: None,
        subprocess_mem: None,
        serving_timing: None,
        gpu_timing: None,
        vram_peak_bytes: None,
        h2d_bytes: None,
        d2h_bytes: None,
        gpu_leaked_bytes: None,
        header_ingest_bytes: None,
        src_pixels: px,
        dst_pixels: px,
        src_bytes,
        dst_bytes,
        temp_disk_bytes: 0,
        fusion_speedup: None,
        dram_amplification: None,
    })
}

pub(super) fn execute_camera_raw_cpu(
    input_bytes: &[u8],
    asset: &AssetSpec,
    test: &TestSpec,
    fallback_profile: Option<&libimg::raw::CameraProfile>,
    simd_enabled: bool,
    lib_budget: &libimg::ResourceBudget,
    produce_oracle_output: bool,
) -> Result<WorkloadOutcome> {
    let src_bytes = u64::try_from(input_bytes.len()).unwrap_or(u64::MAX);
    let (mosaic, params) = decode_raw_and_develop_params(
        input_bytes,
        &asset.format_family,
        test,
        fallback_profile,
        simd_enabled,
        lib_budget,
    )?;
    let (spec, _caps, raw_bytes) =
        libimg::raw::develop_raw_with_simd(&mosaic, &params, lib_budget, simd_enabled)?;
    finish_raw_rgba_f32_outcome(
        spec.width,
        spec.height,
        src_bytes,
        raw_bytes,
        produce_oracle_output,
    )
}

pub(super) fn execute_libimg_raw(
    input_bytes: &[u8],
    binary: &BinarySpec,
    asset: &AssetSpec,
    test: &TestSpec,
    budget: &ResourceBudget,
    produce_oracle_output: bool,
) -> Result<WorkloadOutcome> {
    let lib_budget = to_libimg_budget(budget);
    let src_bytes = u64::try_from(input_bytes.len()).unwrap_or(u64::MAX);

    if is_vendor_raw_family(&asset.format_family)
        || (asset.format_family == "dng" && has_smartraw_op(test))
    {
        let fallback_profile = resolve_camera_profile_from_tuning(binary)?;
        return execute_camera_raw_cpu(
            input_bytes,
            asset,
            test,
            fallback_profile.as_ref(),
            false,
            &lib_budget,
            produce_oracle_output,
        );
    }

    if asset.format_family == "dng" {
        let wants_unpack_only = test.operation.nodes.iter().any(|n| n.op == "raw_unpack")
            && !test
                .operation
                .nodes
                .iter()
                .any(|n| matches!(n.op.as_str(), "raw_develop" | "demosaic"));
        if wants_unpack_only {
            let dng = libimg::raw::decode_dng(input_bytes, &lib_budget)?;
            let w = dng.mosaic.width();
            let h = dng.mosaic.height();
            let px = u64::from(w).saturating_mul(u64::from(h));
            let mut f32_samples = Vec::with_capacity(dng.mosaic.samples.len());
            let denom = f32::from(((1u32 << dng.mosaic.bit_depth().bits().min(16)) - 1) as u16);
            for &s in &dng.mosaic.samples {
                f32_samples.push(f32::from(s) / denom.max(1.0));
            }
            let tracked =
                TrackedBuf::from_vec(f32_samples.iter().flat_map(|v| v.to_le_bytes()).collect());
            black_box(tracked.as_slice());
            let dst_bytes = u64::try_from(tracked.len()).unwrap_or(u64::MAX);
            let output_image = if produce_oracle_output {
                Some(OracleImage::from_f32(w, h, 1, &f32_samples)?)
            } else {
                None
            };
            return Ok(WorkloadOutcome {
                output_image,
                multi_rep: None,
                sparse_mask: None,
                bomb_gate: None,
                wasm_output: None,
                subprocess_mem: None,
                serving_timing: None,
                gpu_timing: None,
                vram_peak_bytes: None,
                h2d_bytes: None,
                d2h_bytes: None,
                gpu_leaked_bytes: None,
                header_ingest_bytes: None,
                src_pixels: px,
                dst_pixels: px,
                src_bytes,
                dst_bytes,
                temp_disk_bytes: 0,
                fusion_speedup: None,
                dram_amplification: None,
            });
        }
        let fallback_profile = resolve_camera_profile_from_tuning(binary)?;
        let wants_bilinear = test
            .operation
            .nodes
            .iter()
            .any(|n| n.params.get("algorithm").and_then(|v| v.as_str()) == Some("bilinear"));
        let (spec, _caps, raw_bytes) = if fallback_profile.is_none() && !wants_bilinear {
            libimg::raw::decode_and_develop_dng(input_bytes, None, &lib_budget, false)?
        } else {
            let dng = libimg::raw::decode_dng(input_bytes, &lib_budget)?;
            let mut params = libimg::raw::DevelopParams::from_dng_metadata(
                &dng.metadata,
                fallback_profile.as_ref(),
            )?;
            if wants_bilinear {
                params.algorithm = libimg::raw::DemosaicAlgorithm::Bilinear;
            }
            libimg::raw::develop_raw(&dng.mosaic, &params, &lib_budget)?
        };
        let w = spec.width;
        let h = spec.height;
        let px = u64::from(w).saturating_mul(u64::from(h));
        let tracked = TrackedBuf::from_vec(raw_bytes);
        black_box(tracked.as_slice());
        let dst_bytes = u64::try_from(tracked.len()).unwrap_or(u64::MAX);
        let output_image = if produce_oracle_output {
            let f32_samples: Vec<f32> = tracked
                .as_slice()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_ne_bytes(*b))
                .collect();
            Some(OracleImage::from_f32(w, h, 4, &f32_samples)?)
        } else {
            None
        };
        return Ok(WorkloadOutcome {
            output_image,
            multi_rep: None,
            sparse_mask: None,
            bomb_gate: None,
            wasm_output: None,
            subprocess_mem: None,
            serving_timing: None,
            gpu_timing: None,
            vram_peak_bytes: None,
            h2d_bytes: None,
            d2h_bytes: None,
            gpu_leaked_bytes: None,
            header_ingest_bytes: None,
            src_pixels: px,
            dst_pixels: px,
            src_bytes,
            dst_bytes,
            temp_disk_bytes: 0,
            fusion_speedup: None,
            dram_amplification: None,
        });
    }

    execute_raw_unpack_libimg(input_bytes, asset, &lib_budget, produce_oracle_output)
}

/// f64-precision reference DNG develop oracle (verifies f32-vs-f64 linearization + MHC demosaic parity).
pub(super) fn execute_reference_dng_develop_f64(
    input_bytes: &[u8],
    budget: &ResourceBudget,
    produce_oracle_output: bool,
) -> Result<WorkloadOutcome> {
    let lib_budget = to_libimg_budget(budget);
    let dng = libimg::raw::decode_dng(input_bytes, &lib_budget)?;
    let params = libimg::raw::DevelopParams::from_dng_metadata(&dng.metadata, None)?;
    let w = dng.mosaic.width() as usize;
    let h = dng.mosaic.height() as usize;
    let pattern = dng.mosaic.pattern()?;

    let wb_gains = [
        1.0f64 / f64::from(params.as_shot_neutral[0]),
        1.0f64 / f64::from(params.as_shot_neutral[1]),
        1.0f64 / f64::from(params.as_shot_neutral[2]),
    ];
    let cam_wb_to_srgb_f32 =
        libimg::raw::camera_wb_to_linear_srgb(&params.color_matrix_1, params.as_shot_neutral)?;
    let cam_wb_to_srgb = [
        [
            f64::from(cam_wb_to_srgb_f32[0][0]),
            f64::from(cam_wb_to_srgb_f32[0][1]),
            f64::from(cam_wb_to_srgb_f32[0][2]),
        ],
        [
            f64::from(cam_wb_to_srgb_f32[1][0]),
            f64::from(cam_wb_to_srgb_f32[1][1]),
            f64::from(cam_wb_to_srgb_f32[1][2]),
        ],
        [
            f64::from(cam_wb_to_srgb_f32[2][0]),
            f64::from(cam_wb_to_srgb_f32[2][1]),
            f64::from(cam_wb_to_srgb_f32[2][2]),
        ],
    ];

    let mut norm = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            let phase = ((y & 1) << 1) | (x & 1);
            let ch = libimg::raw::bayer_channel_at(pattern, x as u32, y as u32)?;
            let raw = f64::from(dng.mosaic.samples[y * w + x]);
            let black = f64::from(params.black_level[phase]);
            let white = f64::from(params.white_level[phase]);
            let lin = ((raw - black) / (white - black)).max(0.0);
            norm.push(lin * wb_gains[ch.rgb_index()]);
        }
    }

    let sample = |ix: isize, iy: isize| -> f64 {
        let mirror2 = |idx: isize, len: usize| -> usize {
            if idx < 0 {
                (idx + 2).clamp(0, (len - 1) as isize) as usize
            } else if idx >= len as isize {
                (idx - 2).clamp(0, (len - 1) as isize) as usize
            } else {
                idx as usize
            }
        };
        let cx = mirror2(ix, w);
        let cy = mirror2(iy, h);
        norm[cy * w + cx]
    };

    let mut out_f32 = Vec::with_capacity(w * h * 4);
    for y in 0..h {
        for x in 0..w {
            let xi = x as isize;
            let yi = y as isize;
            let c = sample(xi, yi);
            let ch = libimg::raw::bayer_channel_at(pattern, x as u32, y as u32)?;
            let (r, g, b) = match ch {
                libimg::raw::CfaChannel::Red => {
                    let g_val = (4.0 * c
                        + 2.0
                            * (sample(xi - 1, yi)
                                + sample(xi + 1, yi)
                                + sample(xi, yi - 1)
                                + sample(xi, yi + 1))
                        - (sample(xi - 2, yi)
                            + sample(xi + 2, yi)
                            + sample(xi, yi - 2)
                            + sample(xi, yi + 2)))
                        / 8.0;
                    let b_val = (6.0 * c
                        + 2.0
                            * (sample(xi - 1, yi - 1)
                                + sample(xi + 1, yi - 1)
                                + sample(xi - 1, yi + 1)
                                + sample(xi + 1, yi + 1))
                        - 1.5
                            * (sample(xi - 2, yi)
                                + sample(xi + 2, yi)
                                + sample(xi, yi - 2)
                                + sample(xi, yi + 2)))
                        / 8.0;
                    (c, g_val, b_val)
                }
                libimg::raw::CfaChannel::Blue => {
                    let g_val = (4.0 * c
                        + 2.0
                            * (sample(xi - 1, yi)
                                + sample(xi + 1, yi)
                                + sample(xi, yi - 1)
                                + sample(xi, yi + 1))
                        - (sample(xi - 2, yi)
                            + sample(xi + 2, yi)
                            + sample(xi, yi - 2)
                            + sample(xi, yi + 2)))
                        / 8.0;
                    let r_val = (6.0 * c
                        + 2.0
                            * (sample(xi - 1, yi - 1)
                                + sample(xi + 1, yi - 1)
                                + sample(xi - 1, yi + 1)
                                + sample(xi + 1, yi + 1))
                        - 1.5
                            * (sample(xi - 2, yi)
                                + sample(xi + 2, yi)
                                + sample(xi, yi - 2)
                                + sample(xi, yi + 2)))
                        / 8.0;
                    (r_val, g_val, c)
                }
                libimg::raw::CfaChannel::GreenOnRedRow => {
                    let r_val = (5.0 * c + 4.0 * (sample(xi - 1, yi) + sample(xi + 1, yi))
                        - (sample(xi - 1, yi - 1)
                            + sample(xi + 1, yi - 1)
                            + sample(xi - 1, yi + 1)
                            + sample(xi + 1, yi + 1)
                            + sample(xi - 2, yi)
                            + sample(xi + 2, yi))
                        + 0.5 * (sample(xi, yi - 2) + sample(xi, yi + 2)))
                        / 8.0;
                    let b_val = (5.0 * c + 4.0 * (sample(xi, yi - 1) + sample(xi, yi + 1))
                        - (sample(xi - 1, yi - 1)
                            + sample(xi + 1, yi - 1)
                            + sample(xi - 1, yi + 1)
                            + sample(xi + 1, yi + 1)
                            + sample(xi, yi - 2)
                            + sample(xi, yi + 2))
                        + 0.5 * (sample(xi - 2, yi) + sample(xi + 2, yi)))
                        / 8.0;
                    (r_val, c, b_val)
                }
                libimg::raw::CfaChannel::GreenOnBlueRow => {
                    let b_val = (5.0 * c + 4.0 * (sample(xi - 1, yi) + sample(xi + 1, yi))
                        - (sample(xi - 1, yi - 1)
                            + sample(xi + 1, yi - 1)
                            + sample(xi - 1, yi + 1)
                            + sample(xi + 1, yi + 1)
                            + sample(xi - 2, yi)
                            + sample(xi + 2, yi))
                        + 0.5 * (sample(xi, yi - 2) + sample(xi, yi + 2)))
                        / 8.0;
                    let r_val = (5.0 * c + 4.0 * (sample(xi, yi - 1) + sample(xi, yi + 1))
                        - (sample(xi - 1, yi - 1)
                            + sample(xi + 1, yi - 1)
                            + sample(xi - 1, yi + 1)
                            + sample(xi + 1, yi + 1)
                            + sample(xi, yi - 2)
                            + sample(xi, yi + 2))
                        + 0.5 * (sample(xi - 2, yi) + sample(xi + 2, yi)))
                        / 8.0;
                    (r_val, c, b_val)
                }
            };
            let (mut sr, mut sg, mut sb) = if (r - g).abs() < 1e-12 && (g - b).abs() < 1e-12 {
                (r, r, r)
            } else {
                (
                    cam_wb_to_srgb[0][0] * r + cam_wb_to_srgb[0][1] * g + cam_wb_to_srgb[0][2] * b,
                    cam_wb_to_srgb[1][0] * r + cam_wb_to_srgb[1][1] * g + cam_wb_to_srgb[1][2] * b,
                    cam_wb_to_srgb[2][0] * r + cam_wb_to_srgb[2][1] * g + cam_wb_to_srgb[2][2] * b,
                )
            };
            if params.clamp_output {
                sr = sr.clamp(0.0, 1.0);
                sg = sg.clamp(0.0, 1.0);
                sb = sb.clamp(0.0, 1.0);
            }
            out_f32.push(sr as f32);
            out_f32.push(sg as f32);
            out_f32.push(sb as f32);
            out_f32.push(1.0);
        }
    }

    let px = u64::try_from(w * h).unwrap_or(u64::MAX);
    let dst_bytes = u64::try_from(out_f32.len().saturating_mul(4)).unwrap_or(u64::MAX);
    let output_image = if produce_oracle_output {
        Some(OracleImage::from_f32(w as u32, h as u32, 4, &out_f32)?)
    } else {
        None
    };
    Ok(WorkloadOutcome {
        output_image,
        multi_rep: None,
        sparse_mask: None,
        bomb_gate: None,
        wasm_output: None,
        subprocess_mem: None,
        serving_timing: None,
        gpu_timing: None,
        vram_peak_bytes: None,
        h2d_bytes: None,
        d2h_bytes: None,
        gpu_leaked_bytes: None,
        header_ingest_bytes: None,
        src_pixels: px,
        dst_pixels: px,
        src_bytes: u64::try_from(input_bytes.len()).unwrap_or(u64::MAX),
        dst_bytes,
        temp_disk_bytes: 0,
        fusion_speedup: None,
        dram_amplification: None,
    })
}
