use super::WorkloadOutcome;
use crate::memory::run_subprocess_with_memory_probe;
use crate::oracles::OracleImage;
use anyhow::{Context, Result, bail};
use image::{DynamicImage, ImageReader};
use libimg_bench_schema::ResourceBudget;
use std::collections::BTreeMap;
use std::fs;
use std::io::Cursor;
use std::path::Path;
use std::time::Duration;

pub(super) struct SubprocessWorkloadReq<'a> {
    pub(super) executable: &'a Path,
    pub(super) template_args: &'a [String],
    pub(super) library_name: &'a str,
    pub(super) env_overrides: &'a BTreeMap<String, String>,
    pub(super) asset_path: &'a Path,
    pub(super) asset: &'a libimg_bench_schema::AssetSpec,
    pub(super) src_pixels: u64,
    pub(super) src_bytes: u64,
    pub(super) threads: u32,
    pub(super) budget: &'a ResourceBudget,
    pub(super) produce_oracle_output: bool,
}

pub(super) fn execute_subprocess_cli(req: SubprocessWorkloadReq<'_>) -> Result<WorkloadOutcome> {
    let SubprocessWorkloadReq {
        executable,
        template_args,
        library_name,
        env_overrides,
        asset_path,
        asset,
        src_pixels,
        src_bytes,
        threads,
        budget,
        produce_oracle_output,
    } = req;
    let tmp_dir = tempfile::tempdir()?;
    let out_file = tmp_dir.path().join(if asset.channels == 4 {
        "out.pam"
    } else {
        "out.ppm"
    });
    let args = build_subprocess_args_for_asset(
        template_args,
        library_name,
        asset_path,
        &out_file,
        asset,
        threads,
    )?;
    let envs = build_subprocess_env(env_overrides, library_name, threads);
    let timeout = Duration::from_millis(budget.max_wall_ms.max(500));

    let sub = run_subprocess_with_memory_probe(executable, &args, &envs, timeout)?;
    if !sub.status.success() {
        bail!(
            "subprocess {} failed ({}): {}",
            executable.display(),
            sub.status,
            String::from_utf8_lossy(&sub.stderr).trim()
        );
    }

    let (dst_bytes, output_image) = if out_file.is_file() {
        let raw = fs::read(&out_file)?;
        let len = u64::try_from(raw.len()).unwrap_or(u64::MAX);
        let img = if produce_oracle_output {
            Some(decode_ppm_oracle(&raw).with_context(|| {
                format!("decoding subprocess oracle output {}", out_file.display())
            })?)
        } else {
            None
        };
        (len, img)
    } else {
        (
            src_pixels.saturating_mul(u64::from(asset.channels.max(1))),
            None,
        )
    };

    Ok(WorkloadOutcome {
        output_image,
        multi_rep: None,
        sparse_mask: None,
        bomb_gate: None,
        wasm_output: None,
        subprocess_mem: Some(sub.mem),
        serving_timing: None,
        gpu_timing: None,
        vram_peak_bytes: None,
        h2d_bytes: None,
        d2h_bytes: None,
        gpu_leaked_bytes: None,
        header_ingest_bytes: None,
        src_pixels,
        dst_pixels: src_pixels,
        src_bytes,
        dst_bytes,
        temp_disk_bytes: 0,
        fusion_speedup: None,
        dram_amplification: None,
    })
}

pub(super) fn decode_ppm_oracle(raw: &[u8]) -> Result<OracleImage> {
    if raw.starts_with(b"P7\n") || raw.starts_with(b"P7\r\n") {
        return decode_pam_p7_oracle(raw);
    }
    let img = ImageReader::new(Cursor::new(raw))
        .with_guessed_format()?
        .decode()?;
    match img {
        DynamicImage::ImageLuma8(g) => OracleImage::from_u8(g.width(), g.height(), 1, g.into_raw()),
        DynamicImage::ImageRgba8(rgba) => {
            OracleImage::from_u8(rgba.width(), rgba.height(), 4, rgba.into_raw())
        }
        other => {
            let rgb = other.to_rgb8();
            OracleImage::from_u8(rgb.width(), rgb.height(), 3, rgb.into_raw())
        }
    }
}

fn decode_pam_p7_oracle(raw: &[u8]) -> Result<OracleImage> {
    let endhdr = raw
        .windows(7)
        .position(|w| w == b"ENDHDR\n")
        .ok_or_else(|| anyhow::anyhow!("PAM P7 output missing ENDHDR"))?;
    let header_str = std::str::from_utf8(&raw[..endhdr]).context("non-UTF8 PAM header")?;
    let mut width = 0u32;
    let mut height = 0u32;
    let mut depth = 0u32;
    let mut maxval = 0u32;
    for line in header_str.lines() {
        let mut parts = line.split_whitespace();
        match parts.next() {
            Some("WIDTH") => {
                width = parts.next().and_then(|v| v.parse().ok()).unwrap_or(0);
            }
            Some("HEIGHT") => {
                height = parts.next().and_then(|v| v.parse().ok()).unwrap_or(0);
            }
            Some("DEPTH") => {
                depth = parts.next().and_then(|v| v.parse().ok()).unwrap_or(0);
            }
            Some("MAXVAL") => {
                maxval = parts.next().and_then(|v| v.parse().ok()).unwrap_or(0);
            }
            _ => {}
        }
    }
    if width == 0 || height == 0 || !(1..=4).contains(&depth) || maxval != 255 {
        bail!("unsupported PAM P7 header: {width}x{height} depth={depth} maxval={maxval}");
    }
    let payload = &raw[endhdr + 7..];
    OracleImage::from_u8(width, height, depth, payload.to_vec())
}

/// Build strict argv-only command arguments with validated placeholder substitution (zero shell).
pub fn build_subprocess_args(
    template_args: &[String],
    library_name: &str,
    input_path: &Path,
    output_path: &Path,
    width: u32,
    height: u32,
    threads: u32,
) -> Result<Vec<String>> {
    build_subprocess_args_inner(
        template_args,
        library_name,
        input_path,
        output_path,
        (width, height, 3),
        threads,
    )
}

fn build_subprocess_args_for_asset(
    template_args: &[String],
    library_name: &str,
    input_path: &Path,
    output_path: &Path,
    asset: &libimg_bench_schema::AssetSpec,
    threads: u32,
) -> Result<Vec<String>> {
    build_subprocess_args_inner(
        template_args,
        library_name,
        input_path,
        output_path,
        (asset.width, asset.height, asset.channels),
        threads,
    )
}

fn build_subprocess_args_inner(
    template_args: &[String],
    library_name: &str,
    input_path: &Path,
    output_path: &Path,
    dims: (u32, u32, u32),
    threads: u32,
) -> Result<Vec<String>> {
    let (width, height, channels) = dims;
    let in_abs = fs::canonicalize(input_path).unwrap_or_else(|_| input_path.to_path_buf());
    let in_str = in_abs.to_string_lossy().to_string();
    let out_str = output_path.to_string_lossy().to_string();
    if in_str.starts_with('-') || out_str.starts_with('-') {
        bail!("subprocess input/output path must not start with '-'");
    }

    if !template_args.is_empty() {
        let mut resolved = Vec::with_capacity(template_args.len());
        for arg in template_args {
            if arg.contains("..") {
                bail!("disallowed '..' in invocation_args template '{arg}'");
            }
            let s = arg
                .replace("{input}", &in_str)
                .replace("{output}", &out_str)
                .replace("{width}", &width.to_string())
                .replace("{height}", &height.to_string())
                .replace("{threads}", &threads.to_string());
            resolved.push(s);
        }
        return Ok(resolved);
    }

    let codec = if channels == 4 { "pam" } else { "ppm" };
    // Default clean argv recipes for discovered system tools
    let args = match library_name {
        "ffmpeg" => vec![
            "-y".to_string(),
            "-loglevel".to_string(),
            "error".to_string(),
            "-threads".to_string(),
            threads.to_string(),
            "-i".to_string(),
            in_str,
            "-frames:v".to_string(),
            "1".to_string(),
            "-f".to_string(),
            "image2".to_string(),
            "-vcodec".to_string(),
            codec.to_string(),
            out_str,
        ],
        "magick" | "imagemagick" => vec![in_str, format!("{codec}:{out_str}")],
        "vips" | "libvips" => vec!["copy".to_string(), in_str, out_str],
        _ => vec![in_str, out_str],
    };
    Ok(args)
}

pub(super) fn build_subprocess_env(
    overrides: &BTreeMap<String, String>,
    library_name: &str,
    threads: u32,
) -> Vec<(String, String)> {
    let mut envs: Vec<(String, String)> = overrides
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    match library_name {
        "magick" | "imagemagick" => {
            envs.push(("MAGICK_THREAD_LIMIT".to_string(), threads.to_string()))
        }
        "vips" | "libvips" => envs.push(("VIPS_CONCURRENCY".to_string(), threads.to_string())),
        "image" | "zune-image" | "rayon" => {
            envs.push(("RAYON_NUM_THREADS".to_string(), threads.to_string()))
        }
        _ => {}
    }
    envs
}
