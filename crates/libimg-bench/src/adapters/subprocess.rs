use super::WorkloadOutcome;
use super::image_rs_exec::{resolve_crop_rect, resolve_resize_dims};
use crate::memory::run_subprocess_with_memory_probe;
use crate::oracles::OracleImage;
use anyhow::{Context, Result, bail};
use image::{DynamicImage, ImageReader};
use libimg_bench_schema::{AssetSpec, DagNodeSpec, ResourceBudget};
use std::collections::BTreeMap;
use std::fs;
use std::io::Cursor;
use std::path::Path;
use std::time::Duration;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SubprocessOutFormat {
    Ppm,
    Pam,
    Pfm,
}

impl SubprocessOutFormat {
    fn for_input(format_family: &str, channels: u32) -> Self {
        if matches!(format_family, "exr" | "hdr") && channels <= 3 {
            Self::Pfm
        } else if channels == 4 || format_family == "dng" {
            Self::Pam
        } else {
            Self::Ppm
        }
    }

    const fn codec(self) -> &'static str {
        match self {
            Self::Ppm => "ppm",
            Self::Pam => "pam",
            Self::Pfm => "pfm",
        }
    }

    const fn file_name(self) -> &'static str {
        match self {
            Self::Ppm => "out.ppm",
            Self::Pam => "out.pam",
            Self::Pfm => "out.pfm",
        }
    }
}

pub(super) struct SubprocessWorkloadReq<'a> {
    pub(super) executable: &'a Path,
    pub(super) template_args: &'a [String],
    pub(super) library_name: &'a str,
    pub(super) env_overrides: &'a BTreeMap<String, String>,
    pub(super) asset_path: &'a Path,
    pub(super) asset: &'a AssetSpec,
    pub(super) ops: &'a [DagNodeSpec],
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
        ops,
        src_pixels,
        src_bytes,
        threads,
        budget,
        produce_oracle_output,
    } = req;
    let out_fmt = SubprocessOutFormat::for_input(&asset.format_family, asset.channels);
    let tmp_dir = tempfile::tempdir()?;
    let out_file = tmp_dir.path().join(out_fmt.file_name());
    let (args, pred_w, pred_h) = build_subprocess_args_for_asset(
        template_args,
        library_name,
        asset_path,
        &out_file,
        asset,
        ops,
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

    let pred_dst_pixels = u64::from(pred_w).saturating_mul(u64::from(pred_h));
    let (dst_bytes, output_image) = if out_file.is_file() {
        if produce_oracle_output {
            let raw = fs::read(&out_file)?;
            let len = u64::try_from(raw.len()).unwrap_or(u64::MAX);
            let img = decode_ppm_oracle(&raw).with_context(|| {
                format!("decoding subprocess oracle output {}", out_file.display())
            })?;
            (len, Some(img))
        } else {
            (fs::metadata(&out_file)?.len(), None)
        }
    } else {
        (
            pred_dst_pixels.saturating_mul(u64::from(asset.channels.max(1))),
            None,
        )
    };
    let dst_pixels = output_image.as_ref().map_or(pred_dst_pixels, |img| {
        u64::from(img.width).saturating_mul(u64::from(img.height))
    });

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
        dst_pixels,
        src_bytes,
        dst_bytes,
        temp_disk_bytes: 0,
        fusion_speedup: None,
        dram_amplification: None,
    })
}

pub(super) fn decode_ppm_oracle(raw: &[u8]) -> Result<OracleImage> {
    if raw.starts_with(b"PF\n")
        || raw.starts_with(b"PF\r\n")
        || raw.starts_with(b"Pf\n")
        || raw.starts_with(b"Pf\r\n")
    {
        return decode_pfm_oracle(raw);
    }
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
        DynamicImage::ImageLuma16(g) => OracleImage::from_u16(g.width(), g.height(), 1, g.as_raw()),
        DynamicImage::ImageRgb16(rgb) => {
            OracleImage::from_u16(rgb.width(), rgb.height(), 3, rgb.as_raw())
        }
        DynamicImage::ImageRgba16(rgba) => {
            OracleImage::from_u16(rgba.width(), rgba.height(), 4, rgba.as_raw())
        }
        other => {
            let rgb = other.to_rgb8();
            OracleImage::from_u8(rgb.width(), rgb.height(), 3, rgb.into_raw())
        }
    }
}

fn next_header_line<'a>(raw: &'a [u8], offset: &mut usize) -> Result<&'a str> {
    let rel = raw[*offset..]
        .iter()
        .position(|&b| b == b'\n')
        .ok_or_else(|| anyhow::anyhow!("truncated PFM header"))?;
    let line = std::str::from_utf8(&raw[*offset..*offset + rel])
        .context("non-UTF8 PFM header")?
        .trim_end_matches('\r');
    *offset += rel + 1;
    Ok(line)
}

fn decode_pfm_oracle(raw: &[u8]) -> Result<OracleImage> {
    let mut offset = 0usize;
    let magic = next_header_line(raw, &mut offset)?;
    let channels = match magic {
        "PF" => 3u32,
        "Pf" => 1u32,
        other => bail!("unsupported PFM magic '{other}'"),
    };
    let dims_line = next_header_line(raw, &mut offset)?;
    let mut dims = dims_line.split_whitespace();
    let width: u32 = dims
        .next()
        .ok_or_else(|| anyhow::anyhow!("PFM header missing width"))?
        .parse()
        .context("invalid PFM width")?;
    let height: u32 = dims
        .next()
        .ok_or_else(|| anyhow::anyhow!("PFM header missing height"))?
        .parse()
        .context("invalid PFM height")?;
    if dims.next().is_some() || width == 0 || height == 0 {
        bail!("invalid PFM dimensions line '{dims_line}'");
    }
    let scale_line = next_header_line(raw, &mut offset)?.trim();
    let scale: f32 = scale_line.parse().context("invalid PFM scale factor")?;
    if !scale.is_finite() || scale == 0.0 {
        bail!("invalid PFM scale factor '{scale_line}'");
    }
    let little_endian = scale < 0.0;
    let factor = scale.abs();

    let row_samples = (width as usize)
        .checked_mul(channels as usize)
        .ok_or_else(|| anyhow::anyhow!("PFM row size overflow"))?;
    let total_samples = row_samples
        .checked_mul(height as usize)
        .ok_or_else(|| anyhow::anyhow!("PFM image dimensions overflow"))?;
    let expected_bytes = total_samples
        .checked_mul(4)
        .ok_or_else(|| anyhow::anyhow!("PFM byte length overflow"))?;
    let payload = &raw[offset..];
    if payload.len() != expected_bytes {
        bail!(
            "PFM payload length {} != {}x{}x{}x4 ({expected_bytes})",
            payload.len(),
            width,
            height,
            channels
        );
    }

    // PFM stores scanlines bottom-to-top; flip to canonical top-to-bottom order.
    let row_bytes = row_samples * 4;
    let mut samples = Vec::with_capacity(total_samples);
    for row in (0..height as usize).rev() {
        let slice = &payload[row * row_bytes..(row + 1) * row_bytes];
        for chunk in slice.as_chunks::<4>().0 {
            let bytes = [chunk[0], chunk[1], chunk[2], chunk[3]];
            let v = if little_endian {
                f32::from_le_bytes(bytes)
            } else {
                f32::from_be_bytes(bytes)
            };
            samples.push(if factor == 1.0 { v } else { v * factor });
        }
    }
    OracleImage::from_f32(width, height, channels, &samples)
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
    if width == 0 || height == 0 || !(1..=4).contains(&depth) || !matches!(maxval, 255 | 65535) {
        bail!("unsupported PAM P7 header: {width}x{height} depth={depth} maxval={maxval}");
    }
    let payload = &raw[endhdr + 7..];
    if maxval == 65535 {
        if !payload.len().is_multiple_of(2) {
            bail!("PAM P7 16-bit payload length {} is not even", payload.len());
        }
        let samples: Vec<u16> = payload
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_be_bytes([c[0], c[1]]))
            .collect();
        OracleImage::from_u16(width, height, depth, &samples)
    } else {
        OracleImage::from_u8(width, height, depth, payload.to_vec())
    }
}

struct SubprocessArgCtx<'a> {
    template_args: &'a [String],
    library_name: &'a str,
    input_path: &'a Path,
    output_path: &'a Path,
    width: u32,
    height: u32,
    channels: u32,
    format_family: &'a str,
    sample_type: &'a str,
    ops: &'a [DagNodeSpec],
    threads: u32,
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
    let (args, _, _) = build_subprocess_args_inner(SubprocessArgCtx {
        template_args,
        library_name,
        input_path,
        output_path,
        width,
        height,
        channels: 3,
        format_family: "",
        sample_type: "u8",
        ops: &[],
        threads,
    })?;
    Ok(args)
}

pub(super) fn build_subprocess_args_for_asset(
    template_args: &[String],
    library_name: &str,
    input_path: &Path,
    output_path: &Path,
    asset: &AssetSpec,
    ops: &[DagNodeSpec],
    threads: u32,
) -> Result<(Vec<String>, u32, u32)> {
    build_subprocess_args_inner(SubprocessArgCtx {
        template_args,
        library_name,
        input_path,
        output_path,
        width: asset.width,
        height: asset.height,
        channels: asset.channels,
        format_family: &asset.format_family,
        sample_type: &asset.sample_type,
        ops,
        threads,
    })
}

fn parse_blur_sigma(node: &DagNodeSpec) -> Result<f64> {
    let sigma = node
        .params
        .get("sigma")
        .and_then(|v| v.as_f64())
        .unwrap_or(1.0);
    if !sigma.is_finite() || sigma <= 0.0 {
        bail!("invalid blur sigma {sigma} for subprocess adapter");
    }
    Ok(sigma)
}

fn build_ffmpeg_args(
    ctx: &SubprocessArgCtx<'_>,
    in_str: String,
    out_str: String,
    out_fmt: SubprocessOutFormat,
) -> Result<(Vec<String>, u32, u32)> {
    let mut cur_w = ctx.width;
    let mut cur_h = ctx.height;
    let mut filters = Vec::new();
    let mut has_resize = false;
    let mut in_planar_rgb = false;

    for node in ctx.ops {
        match node.op.as_str() {
            "decode" | "sink_memory" | "convert_f32" => {}
            "crop" => {
                let (cx, cy, cw, ch) = resolve_crop_rect(node, cur_w, cur_h);
                filters.push(format!("crop={cw}:{ch}:{cx}:{cy}"));
                cur_w = cw;
                cur_h = ch;
            }
            "blur" => {
                let sigma = parse_blur_sigma(node)?;
                if !in_planar_rgb {
                    // Convert to planar RGB before gblur so YUV420 inputs are not blurred
                    // on subsampled chroma planes and 16-bit/alpha precision is retained.
                    let gbr_fmt = match (ctx.sample_type, ctx.channels == 4) {
                        ("u16", true) => "gbrap16le",
                        ("u16", false) => "gbrp16le",
                        (_, true) => "gbrap",
                        (_, false) => "gbrp",
                    };
                    filters.push(format!("format={gbr_fmt}"));
                    in_planar_rgb = true;
                }
                filters.push(format!("gblur=sigma={sigma}:steps=3"));
            }
            "resize" => {
                let (nw, nh) = resolve_resize_dims(node, cur_w, cur_h);
                let sws_filter = match node.params.get("kernel").and_then(|v| v.as_str()) {
                    Some("nearest") => "neighbor",
                    Some("lanczos3") => "lanczos",
                    Some("catmull_rom") => "bicubic",
                    _ => "bilinear",
                };
                filters.push(format!(
                    "scale={nw}:{nh}:flags={sws_filter}+accurate_rnd+full_chroma_int"
                ));
                cur_w = nw;
                cur_h = nh;
                has_resize = true;
            }
            other => bail!("ffmpeg subprocess adapter does not support DAG op '{other}'"),
        }
    }

    // Use zscale for float PFM output so libswscale does not clamp HDR EXR/HDR values to [0, 1].
    if out_fmt == SubprocessOutFormat::Pfm {
        filters.push("zscale,format=gbrpf32le".to_string());
    }

    let mut args = vec![
        "-y".to_string(),
        "-loglevel".to_string(),
        "error".to_string(),
        "-threads".to_string(),
        ctx.threads.to_string(),
    ];
    if !filters.is_empty() {
        args.push("-filter_threads".to_string());
        args.push(ctx.threads.to_string());
    }
    args.push("-i".to_string());
    args.push(in_str);
    if !filters.is_empty() {
        args.push("-vf".to_string());
        args.push(filters.join(","));
    }
    if matches!(ctx.format_family, "jpeg" | "webp")
        && !has_resize
        && out_fmt != SubprocessOutFormat::Pfm
    {
        args.push("-sws_flags".to_string());
        args.push("accurate_rnd+bitexact+full_chroma_int+full_chroma_inp".to_string());
    }
    if ctx.format_family == "dng" {
        args.push("-pix_fmt".to_string());
        args.push("rgba64be".to_string());
    }
    args.extend([
        "-frames:v".to_string(),
        "1".to_string(),
        "-update".to_string(),
        "1".to_string(),
        "-f".to_string(),
        "image2".to_string(),
        "-vcodec".to_string(),
        out_fmt.codec().to_string(),
        out_str,
    ]);
    Ok((args, cur_w, cur_h))
}

fn build_magick_args(
    ctx: &SubprocessArgCtx<'_>,
    in_str: String,
    out_str: String,
    out_fmt: SubprocessOutFormat,
) -> Result<(Vec<String>, u32, u32)> {
    let mut cur_w = ctx.width;
    let mut cur_h = ctx.height;
    let mut args = Vec::new();
    if ctx.format_family == "dng" {
        args.extend([
            "-define".to_string(),
            "dng:use-camera-wb=true".to_string(),
            "-define".to_string(),
            "dng:no-auto-bright=true".to_string(),
            "-define".to_string(),
            "dng:output-color=1".to_string(),
        ]);
    }
    args.push(in_str);

    for node in ctx.ops {
        match node.op.as_str() {
            "decode" | "sink_memory" | "convert_f32" => {}
            "crop" => {
                let (cx, cy, cw, ch) = resolve_crop_rect(node, cur_w, cur_h);
                args.extend([
                    "-crop".to_string(),
                    format!("{cw}x{ch}+{cx}+{cy}"),
                    "+repage".to_string(),
                ]);
                cur_w = cw;
                cur_h = ch;
            }
            "blur" => {
                let sigma = parse_blur_sigma(node)?;
                args.extend([
                    "-virtual-pixel".to_string(),
                    "Edge".to_string(),
                    "-blur".to_string(),
                    format!("0x{sigma}"),
                ]);
            }
            "resize" => {
                let (nw, nh) = resolve_resize_dims(node, cur_w, cur_h);
                let im_filter = match node.params.get("kernel").and_then(|v| v.as_str()) {
                    Some("nearest") => "Point",
                    Some("lanczos3") => "Lanczos",
                    Some("catmull_rom") => "Catrom",
                    _ => "Triangle",
                };
                args.extend([
                    "-filter".to_string(),
                    im_filter.to_string(),
                    "-resize".to_string(),
                    format!("{nw}x{nh}!"),
                ]);
                cur_w = nw;
                cur_h = nh;
            }
            other => bail!("magick subprocess adapter does not support DAG op '{other}'"),
        }
    }

    if ctx.format_family == "dng" {
        args.extend([
            "-colorspace".to_string(),
            "RGB".to_string(),
            "-alpha".to_string(),
            "opaque".to_string(),
        ]);
    }
    args.push(format!("{}:{out_str}", out_fmt.codec()));
    Ok((args, cur_w, cur_h))
}

fn build_subprocess_args_inner(ctx: SubprocessArgCtx<'_>) -> Result<(Vec<String>, u32, u32)> {
    let in_abs = fs::canonicalize(ctx.input_path).unwrap_or_else(|_| ctx.input_path.to_path_buf());
    let in_str = in_abs.to_string_lossy().to_string();
    let out_str = ctx.output_path.to_string_lossy().to_string();
    if in_str.starts_with('-') || out_str.starts_with('-') {
        bail!("subprocess input/output path must not start with '-'");
    }

    if !ctx.template_args.is_empty() {
        let mut resolved = Vec::with_capacity(ctx.template_args.len());
        for arg in ctx.template_args {
            if arg.contains("..") {
                bail!("disallowed '..' in invocation_args template '{arg}'");
            }
            let s = arg
                .replace("{input}", &in_str)
                .replace("{output}", &out_str)
                .replace("{width}", &ctx.width.to_string())
                .replace("{height}", &ctx.height.to_string())
                .replace("{threads}", &ctx.threads.to_string());
            resolved.push(s);
        }
        return Ok((resolved, ctx.width, ctx.height));
    }

    let out_fmt = SubprocessOutFormat::for_input(ctx.format_family, ctx.channels);
    // Default clean argv recipes for discovered system tools
    match ctx.library_name {
        "ffmpeg" => build_ffmpeg_args(&ctx, in_str, out_str, out_fmt),
        "magick" | "imagemagick" => build_magick_args(&ctx, in_str, out_str, out_fmt),
        other => {
            if let Some(bad) = ctx
                .ops
                .iter()
                .find(|n| !matches!(n.op.as_str(), "decode" | "sink_memory" | "convert_f32"))
            {
                bail!(
                    "{other} subprocess adapter does not support DAG op '{}'",
                    bad.op
                );
            }
            let args = match other {
                "vips" | "libvips" => vec!["copy".to_string(), in_str, out_str],
                _ => vec![in_str, out_str],
            };
            Ok((args, ctx.width, ctx.height))
        }
    }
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
            envs.push(("MAGICK_THREAD_LIMIT".to_string(), threads.to_string()));
            if !overrides.contains_key("OMP_NUM_THREADS") {
                envs.push(("OMP_NUM_THREADS".to_string(), threads.to_string()));
            }
            if !overrides.contains_key("MAGICK_OCL_DEVICE") {
                envs.push(("MAGICK_OCL_DEVICE".to_string(), "OFF".to_string()));
            }
        }
        "vips" | "libvips" => envs.push(("VIPS_CONCURRENCY".to_string(), threads.to_string())),
        "image" | "zune-image" | "rayon" => {
            envs.push(("RAYON_NUM_THREADS".to_string(), threads.to_string()))
        }
        _ => {}
    }
    envs
}
