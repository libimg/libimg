use super::WorkloadOutcome;
use crate::memory::TrackedBuf;
use crate::oracles::OracleImage;
use anyhow::{Context, Result, bail};
use image::DynamicImage;
use image::imageops::FilterType;
use libimg_bench_schema::{
    AssetSpec, DagNodeSpec, InputSpec, ResourceBudget, TestSpec, TransportProfile,
};
use std::fs;
use std::hint::black_box;
use std::io::{BufReader, Cursor};
use std::path::Path;

/// Applies the canonical 6-op `build_bench_opchain()` over an `image::Rgba32FImage`
/// in idiomatic `image-rs` unfused per-stage form (in-place, zero extra allocations).
fn apply_image_rs_bench_opchain(buf: &mut image::Rgba32FImage) {
    let gain_ev = 2.0_f32.powf(0.25);
    for px in buf.pixels_mut() {
        px.0[0] *= gain_ev;
        px.0[1] *= gain_ev;
        px.0[2] *= gain_ev;
    }
    for px in buf.pixels_mut() {
        px.0[0] *= 1.04;
        px.0[1] *= 1.0;
        px.0[2] *= 0.96;
    }
    let m = [
        [1.02_f32, -0.01, 0.0],
        [0.0, 1.01, -0.01],
        [-0.01, 0.0, 1.03],
    ];
    for px in buf.pixels_mut() {
        let [r, g, b, a] = px.0;
        px.0 = [
            m[0][0] * r + m[0][1] * g + m[0][2] * b,
            m[1][0] * r + m[1][1] * g + m[1][2] * b,
            m[2][0] * r + m[2][1] * g + m[2][2] * b,
            a,
        ];
    }
    let fma_mul = [0.98_f32, 0.99, 1.01, 1.0];
    let fma_add = [0.005_f32, 0.0, -0.005, 0.0];
    for px in buf.pixels_mut() {
        for c in 0..4 {
            px.0[c] = px.0[c].mul_add(fma_mul[c], fma_add[c]);
        }
    }
    let add_v = [0.01_f32, 0.01, 0.01, 0.0];
    for px in buf.pixels_mut() {
        for (p, &a) in px.0.iter_mut().zip(add_v.iter()) {
            *p += a;
        }
    }
    let mul_v = [0.95_f32, 0.96, 0.97, 1.0];
    for px in buf.pixels_mut() {
        for (p, &m) in px.0.iter_mut().zip(mul_v.iter()) {
            *p *= m;
        }
    }
}

/// Resolves a clamped `(x, y, width, height)` crop rectangle against `(src_w, src_h)`.
pub(super) fn resolve_crop_rect(
    node: &DagNodeSpec,
    src_w: u32,
    src_h: u32,
) -> (u32, u32, u32, u32) {
    let x = node.params.get("x").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
    let y = node.params.get("y").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
    let w = node
        .params
        .get("w")
        .or_else(|| node.params.get("width"))
        .and_then(|v| v.as_u64())
        .unwrap_or(u64::from(src_w)) as u32;
    let h = node
        .params
        .get("h")
        .or_else(|| node.params.get("height"))
        .and_then(|v| v.as_u64())
        .unwrap_or(u64::from(src_h)) as u32;
    let cx = x.min(src_w.saturating_sub(1));
    let cy = y.min(src_h.saturating_sub(1));
    let cw = w.min(src_w.saturating_sub(cx)).max(1);
    let ch = h.min(src_h.saturating_sub(cy)).max(1);
    (cx, cy, cw, ch)
}

/// Resolves target `(dst_w, dst_h)` resize dimensions against `(src_w, src_h)`.
pub(super) fn resolve_resize_dims(node: &DagNodeSpec, src_w: u32, src_h: u32) -> (u32, u32) {
    let nw = node
        .params
        .get("dst_w")
        .or_else(|| node.params.get("width"))
        .and_then(|v| v.as_u64())
        .map(|v| (v as u32).max(1))
        .unwrap_or_else(|| {
            let sx = node
                .params
                .get("scale_x")
                .and_then(|v| v.as_f64())
                .unwrap_or(1.0);
            ((src_w as f64) * sx).round().max(1.0) as u32
        });
    let nh = node
        .params
        .get("dst_h")
        .or_else(|| node.params.get("height"))
        .and_then(|v| v.as_u64())
        .map(|v| (v as u32).max(1))
        .unwrap_or_else(|| {
            let sy = node
                .params
                .get("scale_y")
                .and_then(|v| v.as_f64())
                .unwrap_or(1.0);
            ((src_h as f64) * sy).round().max(1.0) as u32
        });
    (nw, nh)
}

pub(super) fn apply_pipeline_ops(mut img: DynamicImage, ops: &[DagNodeSpec]) -> DynamicImage {
    for node in ops {
        match node.op.as_str() {
            "decode" | "sink_memory" => {}
            "convert_f32" => {
                let f32_buf = img.to_rgba32f();
                black_box(f32_buf.as_raw().len());
                img = DynamicImage::ImageRgba32F(f32_buf);
            }
            "opchain" | "stream_opchain" => {
                let mut f32_buf = match img {
                    DynamicImage::ImageRgba32F(b) => b,
                    other => other.to_rgba32f(),
                };
                apply_image_rs_bench_opchain(&mut f32_buf);
                img = DynamicImage::ImageRgba32F(f32_buf);
            }
            "crop" => {
                let (cx, cy, cw, ch) = resolve_crop_rect(node, img.width(), img.height());
                img = img.crop_imm(cx, cy, cw, ch);
            }
            "resize" => {
                let (nw, nh) = resolve_resize_dims(node, img.width(), img.height());
                let filter = match node.params.get("kernel").and_then(|v| v.as_str()) {
                    Some("nearest") => FilterType::Nearest,
                    Some("lanczos3") => FilterType::Lanczos3,
                    Some("catmull_rom") => FilterType::CatmullRom,
                    _ => FilterType::Triangle,
                };
                img = img.resize_exact(nw, nh, filter);
            }
            "blur" => {
                let sigma = node
                    .params
                    .get("sigma")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(1.0) as f32;
                img = img.blur(sigma);
            }
            _ => {}
        }
    }
    img
}

pub(super) fn execute_image_rs(
    asset_path: &Path,
    input_bytes: &[u8],
    input: &InputSpec,
    asset: &AssetSpec,
    test: &TestSpec,
    budget: &ResourceBudget,
    produce_oracle_output: bool,
) -> Result<WorkloadOutcome> {
    if asset.format_family == "raw" {
        bail!("image-rs adapter does not support raw planar/bayer inputs");
    }
    if asset.format_family == "avif" {
        bail!("image-rs adapter does not enable a pure-Rust AVIF decoder");
    }
    if asset.format_family == "dng" {
        bail!("image-rs adapter does not support Bayer CFA DNG inputs");
    }
    if asset.format_family == "jxl" {
        bail!("image-rs adapter does not support JPEG XL inputs");
    }

    let mut limits = image::Limits::default();
    limits.max_alloc = Some(budget.max_live_bytes);

    let (decoded, effective_src_bytes) =
        if input.transport.profile == TransportProfile::TStream && input_bytes.is_empty() {
            let meta_len = fs::metadata(asset_path)
                .with_context(|| format!("stating asset {}", asset_path.display()))?
                .len();
            let file = fs::File::open(asset_path).with_context(|| {
                format!("opening asset {} for image-rs stream", asset_path.display())
            })?;
            let chunk =
                usize::try_from(input.transport.chunk_bytes.unwrap_or(65_536)).unwrap_or(65_536);
            let mut reader = image::ImageReader::new(BufReader::with_capacity(chunk, file))
                .with_guessed_format()
                .context("guessing image format for image-rs stream")?;
            if reader.format().is_none() && asset.format_family == "tga" {
                reader.set_format(image::ImageFormat::Tga);
            }
            reader.limits(limits);
            (
                reader.decode().context("image-rs stream decode failed")?,
                meta_len,
            )
        } else {
            let mut reader = image::ImageReader::new(Cursor::new(input_bytes))
                .with_guessed_format()
                .context("guessing image format for image-rs")?;
            if reader.format().is_none() && asset.format_family == "tga" {
                reader.set_format(image::ImageFormat::Tga);
            }
            reader.limits(limits);
            (
                reader.decode().context("image-rs decode failed")?,
                u64::try_from(input_bytes.len()).unwrap_or(u64::MAX),
            )
        };
    let src_pixels = u64::from(decoded.width()).saturating_mul(u64::from(decoded.height()));
    let had_alpha = decoded.color().has_alpha();
    let has_post_ops = test.operation.nodes.iter().any(|n| {
        matches!(
            n.op.as_str(),
            "crop" | "resize" | "blur" | "opchain" | "stream_opchain" | "convert_f32"
        )
    });

    if matches!(asset.format_family.as_str(), "exr" | "hdr") {
        let img = if has_post_ops {
            apply_pipeline_ops(decoded, &test.operation.nodes)
        } else {
            decoded
        };
        let w = img.width();
        let h = img.height();
        let force_rgba = test
            .operation
            .nodes
            .iter()
            .any(|n| matches!(n.op.as_str(), "opchain" | "stream_opchain" | "convert_f32"));
        let (channels, f32_samples) = if had_alpha || force_rgba {
            (4u32, img.to_rgba32f().into_raw())
        } else {
            (3u32, img.to_rgb32f().into_raw())
        };
        let mut raw_bytes = Vec::with_capacity(f32_samples.len().saturating_mul(4));
        for &v in &f32_samples {
            raw_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let tracked = TrackedBuf::from_vec(raw_bytes);
        black_box(tracked.as_slice());
        let dst_pixels = u64::from(w).saturating_mul(u64::from(h));
        let dst_bytes = u64::try_from(tracked.len()).unwrap_or(u64::MAX);
        let output_image = if produce_oracle_output {
            Some(OracleImage::from_f32(w, h, channels, &f32_samples)?)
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
            src_pixels,
            dst_pixels,
            src_bytes: effective_src_bytes,
            dst_bytes,
            temp_disk_bytes: 0,
            fusion_speedup: None,
            dram_amplification: None,
        });
    }

    let img = if test.math_contract.working_precision == "f32"
        && test.operation.nodes.iter().any(|n| n.op == "blur")
    {
        apply_pipeline_ops(
            DynamicImage::ImageRgba32F(decoded.to_rgba32f()),
            &test.operation.nodes,
        )
    } else {
        apply_pipeline_ops(decoded, &test.operation.nodes)
    };

    let w = img.width();
    let h = img.height();
    let dst_pixels = u64::from(w).saturating_mul(u64::from(h));
    let (dst_bytes, output_image) = if asset.sample_type == "u16" {
        let (channels, samples) = if had_alpha {
            (4u32, img.to_rgba16().into_raw())
        } else {
            (3u32, img.to_rgb16().into_raw())
        };
        let mut raw_bytes = Vec::with_capacity(samples.len().saturating_mul(2));
        for &v in &samples {
            raw_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let tracked = TrackedBuf::from_vec(raw_bytes);
        black_box(tracked.as_slice());
        let len = u64::try_from(tracked.len()).unwrap_or(u64::MAX);
        let oracle = if produce_oracle_output {
            Some(OracleImage::from_u16(w, h, channels, &samples)?)
        } else {
            None
        };
        (len, oracle)
    } else {
        let (channels, raw) = if had_alpha {
            (4u32, img.to_rgba8().into_raw())
        } else {
            (3u32, img.to_rgb8().into_raw())
        };
        let tracked = TrackedBuf::from_vec(raw);
        black_box(tracked.as_slice());
        let len = u64::try_from(tracked.len()).unwrap_or(u64::MAX);
        let oracle = if produce_oracle_output {
            Some(OracleImage::from_u8(
                w,
                h,
                channels,
                tracked.as_slice().to_vec(),
            )?)
        } else {
            None
        };
        (len, oracle)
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
        src_pixels,
        dst_pixels,
        src_bytes: effective_src_bytes,
        dst_bytes,
        temp_disk_bytes: 0,
        fusion_speedup: None,
        dram_amplification: None,
    })
}

pub(super) fn execute_zune_jpeg(
    input_bytes: &[u8],
    format_family: &str,
    test: &TestSpec,
    budget: &ResourceBudget,
    produce_oracle_output: bool,
) -> Result<WorkloadOutcome> {
    if format_family != "jpeg" {
        bail!("zune-jpeg adapter only handles JPEG assets (got '{format_family}')");
    }
    let max_dim = budget.max_live_bytes.min(65535) as usize;
    let opts = zune_core::options::DecoderOptions::default()
        .set_max_width(max_dim)
        .set_max_height(max_dim);
    let mut dec = zune_jpeg::JpegDecoder::new_with_options(
        zune_core::bytestream::ZCursor::new(input_bytes),
        opts,
    );
    dec.decode_headers()
        .map_err(|e| anyhow::anyhow!("zune-jpeg header error: {e:?}"))?;
    let info = dec.info().context("missing zune-jpeg image info")?;
    let est_bytes = u64::from(info.width)
        .saturating_mul(u64::from(info.height))
        .saturating_mul(u64::from(info.components.max(1)));
    if est_bytes > budget.max_live_bytes {
        bail!(
            "zune-jpeg decoded size {} exceeds budget.max_live_bytes {}",
            est_bytes,
            budget.max_live_bytes
        );
    }
    let pixels = dec
        .decode()
        .map_err(|e| anyhow::anyhow!("zune-jpeg decode error: {e:?}"))?;

    let src_w = u32::from(info.width);
    let src_h = u32::from(info.height);
    let src_ch = u32::from(info.components.max(1));
    let src_pixels = u64::from(src_w).saturating_mul(u64::from(src_h));

    let has_post_ops = test
        .operation
        .nodes
        .iter()
        .any(|n| matches!(n.op.as_str(), "crop" | "resize" | "blur"));

    let (w, h, ch, tracked) = if has_post_ops {
        let dyn_img = match src_ch {
            1 => image::DynamicImage::ImageLuma8(
                image::GrayImage::from_raw(src_w, src_h, pixels)
                    .context("invalid zune-jpeg grayscale buffer")?,
            ),
            3 => image::DynamicImage::ImageRgb8(
                image::RgbImage::from_raw(src_w, src_h, pixels)
                    .context("invalid zune-jpeg RGB buffer")?,
            ),
            4 => image::DynamicImage::ImageRgba8(
                image::RgbaImage::from_raw(src_w, src_h, pixels)
                    .context("invalid zune-jpeg RGBA buffer")?,
            ),
            other => bail!("unsupported zune-jpeg channel count {other} for pipeline ops"),
        };
        let transformed = apply_pipeline_ops(dyn_img, &test.operation.nodes);
        let tw = transformed.width();
        let th = transformed.height();
        let (tch, raw) = match transformed.color().channel_count() {
            1 => (1u32, transformed.to_luma8().into_raw()),
            4 => (4u32, transformed.to_rgba8().into_raw()),
            _ => (3u32, transformed.to_rgb8().into_raw()),
        };
        (tw, th, tch, TrackedBuf::from_vec(raw))
    } else {
        (src_w, src_h, src_ch, TrackedBuf::from_vec(pixels))
    };

    black_box(tracked.as_slice());

    let dst_pixels = u64::from(w).saturating_mul(u64::from(h));
    let dst_bytes = u64::try_from(tracked.len()).unwrap_or(u64::MAX);
    let output_image = if produce_oracle_output {
        Some(OracleImage::from_u8(w, h, ch, tracked.as_slice().to_vec())?)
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
        src_pixels,
        dst_pixels,
        src_bytes: u64::try_from(input_bytes.len()).unwrap_or(u64::MAX),
        dst_bytes,
        temp_disk_bytes: 0,
        fusion_speedup: None,
        dram_amplification: None,
    })
}
