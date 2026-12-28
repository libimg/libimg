use super::image_rs_exec::execute_image_rs;
use super::libimg_exec::{build_bench_opchain, finalize_decoded_libimg_outcome};
use super::raw::{
    execute_camera_raw_cpu, execute_raw_unpack, execute_reference_dng_develop_f64, has_smartraw_op,
    is_vendor_raw_family,
};
use super::{WorkloadOutcome, to_libimg_budget};
use crate::memory::TrackedBuf;
use crate::oracles::OracleImage;
use anyhow::{Context, Result};
use libimg_bench_schema::{AssetSpec, InputSpec, ResourceBudget, TestSpec, TransportProfile};
use std::fs;
use std::hint::black_box;
use std::io::{BufReader, Cursor};
use std::path::Path;

pub(super) fn execute_reference_codec(
    asset_path: &Path,
    input_bytes: &[u8],
    input: &InputSpec,
    asset: &AssetSpec,
    test: &TestSpec,
    budget: &ResourceBudget,
    produce_oracle_output: bool,
) -> Result<WorkloadOutcome> {
    let oracle_budget;
    let effective_budget =
        if produce_oracle_output && input.transport.profile == TransportProfile::TStream {
            oracle_budget = ResourceBudget {
                max_live_bytes: budget.max_live_bytes.max(2 * 1024 * 1024 * 1024),
                max_total_bytes: budget.max_total_bytes.max(4 * 1024 * 1024 * 1024),
                max_wall_ms: budget.max_wall_ms.max(120_000),
                ..budget.clone()
            };
            &oracle_budget
        } else {
            budget
        };
    if test
        .operation
        .nodes
        .iter()
        .any(|n| n.op == "range_coalesce")
    {
        let lib_budget = to_libimg_budget(effective_budget);
        let report = libimg::check_container_prefix_preflight(input_bytes, false, &lib_budget)?;
        let w = report.width.unwrap_or(asset.width);
        let h = report.height.unwrap_or(asset.height);
        let mut summary = Vec::with_capacity(8);
        summary.extend_from_slice(&w.to_le_bytes());
        summary.extend_from_slice(&h.to_le_bytes());
        let output_image = if produce_oracle_output {
            Some(OracleImage::from_u8(8, 1, 1, summary)?)
        } else {
            None
        };
        let px = u64::from(w).saturating_mul(u64::from(h));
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
            src_bytes: u64::try_from(input_bytes.len()).unwrap_or(u64::MAX),
            dst_bytes: 8,
            temp_disk_bytes: 0,
            fusion_speedup: None,
            dram_amplification: None,
        });
    }
    if test
        .operation
        .nodes
        .iter()
        .any(|n| n.op == "opchain" || n.op == "stream_opchain")
        && !test
            .operation
            .nodes
            .iter()
            .any(|n| matches!(n.op.as_str(), "crop" | "resize" | "blur"))
    {
        let mut limits = image::Limits::default();
        limits.max_alloc = Some(effective_budget.max_live_bytes);
        let (decoded, effective_src_bytes) =
            if input.transport.profile == TransportProfile::TStream && input_bytes.is_empty() {
                let meta_len = fs::metadata(asset_path)
                    .with_context(|| format!("stating asset {}", asset_path.display()))?
                    .len();
                let file = fs::File::open(asset_path).with_context(|| {
                    format!(
                        "opening asset {} for reference opchain",
                        asset_path.display()
                    )
                })?;
                let mut reader = image::ImageReader::new(BufReader::with_capacity(65_536, file))
                    .with_guessed_format()
                    .context("guessing image format for reference opchain stream")?;
                reader.limits(limits);
                (
                    reader
                        .decode()
                        .context("reference opchain stream decode failed")?,
                    meta_len,
                )
            } else {
                let mut reader = image::ImageReader::new(Cursor::new(input_bytes))
                    .with_guessed_format()
                    .context("guessing image format for reference opchain")?;
                reader.limits(limits);
                (
                    reader.decode().context("reference opchain decode failed")?,
                    u64::try_from(input_bytes.len()).unwrap_or(u64::MAX),
                )
            };
        let w = decoded.width();
        let h = decoded.height();
        let has_alpha = decoded.color().has_alpha();
        let chain = build_bench_opchain();
        if matches!(asset.format_family.as_str(), "exr" | "hdr") {
            let rgba_f32 = decoded.to_rgba32f().into_raw();
            let mut out_f32 = Vec::with_capacity(rgba_f32.len());
            for y in 0..h {
                for x in 0..w {
                    let idx = ((y as usize) * (w as usize) + (x as usize)) * 4;
                    let px = [
                        rgba_f32[idx],
                        rgba_f32[idx + 1],
                        rgba_f32[idx + 2],
                        rgba_f32[idx + 3],
                    ];
                    let out_px = chain.eval_unfused_pixel(x, y, px)?;
                    out_f32.extend_from_slice(&out_px);
                }
            }
            let mut raw_bytes = Vec::with_capacity(out_f32.len().saturating_mul(4));
            for &v in &out_f32 {
                raw_bytes.extend_from_slice(&v.to_le_bytes());
            }
            let tracked = TrackedBuf::from_vec(raw_bytes);
            black_box(tracked.as_slice());
            let px_total = u64::from(w).saturating_mul(u64::from(h));
            let dst_bytes = u64::try_from(tracked.len()).unwrap_or(u64::MAX);
            let output_image = if produce_oracle_output {
                Some(OracleImage::from_f32(w, h, 4, &out_f32)?)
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
                src_pixels: px_total,
                dst_pixels: px_total,
                src_bytes: effective_src_bytes,
                dst_bytes,
                temp_disk_bytes: 0,
                fusion_speedup: None,
                dram_amplification: None,
            });
        }
        let rgba = decoded.to_rgba8().into_raw();
        let mut out_raw = Vec::with_capacity(if has_alpha {
            (w as usize) * (h as usize) * 4
        } else {
            (w as usize) * (h as usize) * 3
        });
        for y in 0..h {
            for x in 0..w {
                let idx = ((y as usize) * (w as usize) + (x as usize)) * 4;
                let px = [
                    f32::from(rgba[idx]) / 255.0,
                    f32::from(rgba[idx + 1]) / 255.0,
                    f32::from(rgba[idx + 2]) / 255.0,
                    f32::from(rgba[idx + 3]) / 255.0,
                ];
                let out_px = chain.eval_unfused_pixel(x, y, px)?;
                out_raw.push((out_px[0].clamp(0.0, 1.0) * 255.0).round() as u8);
                out_raw.push((out_px[1].clamp(0.0, 1.0) * 255.0).round() as u8);
                out_raw.push((out_px[2].clamp(0.0, 1.0) * 255.0).round() as u8);
                if has_alpha {
                    out_raw.push((out_px[3].clamp(0.0, 1.0) * 255.0).round() as u8);
                }
            }
        }
        let channels = if has_alpha { 4u32 } else { 3u32 };
        let tracked = TrackedBuf::from_vec(out_raw);
        black_box(tracked.as_slice());
        let px_total = u64::from(w).saturating_mul(u64::from(h));
        let dst_bytes = u64::try_from(tracked.len()).unwrap_or(u64::MAX);
        let output_image = if produce_oracle_output {
            Some(OracleImage::from_u8(
                w,
                h,
                channels,
                tracked.as_slice().to_vec(),
            )?)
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
            src_pixels: px_total,
            dst_pixels: px_total,
            src_bytes: effective_src_bytes,
            dst_bytes,
            temp_disk_bytes: 0,
            fusion_speedup: None,
            dram_amplification: None,
        });
    }
    if asset.format_family == "raw" {
        return execute_raw_unpack(
            input_bytes,
            asset.width,
            asset.height,
            asset.channels,
            produce_oracle_output,
        );
    }
    if is_vendor_raw_family(&asset.format_family)
        || (asset.format_family == "dng" && has_smartraw_op(test))
    {
        // Scalar (`simd_enabled = false`) clean-room CPU RAW/SmartRAW reference
        // for SIMD and GPU-resident `libimg-wgpu` parity checks.
        let lib_budget = to_libimg_budget(effective_budget);
        return execute_camera_raw_cpu(
            input_bytes,
            asset,
            test,
            None,
            false,
            &lib_budget,
            produce_oracle_output,
        );
    }
    if asset.format_family == "dng" {
        return execute_reference_dng_develop_f64(
            input_bytes,
            effective_budget,
            produce_oracle_output,
        );
    }
    if asset.format_family == "avif" {
        // `image` 0.25 has no pure-Rust AVIF decoder enabled in this workspace;
        // decode via `libimg::decode_avif` (in-house clean-room AV1 decoder) for determinism checks.
        let lib_budget = to_libimg_budget(effective_budget);
        let decoded = libimg::decode_avif(input_bytes, &lib_budget)?;
        let src_pixels =
            u64::from(decoded.spec.width).saturating_mul(u64::from(decoded.spec.height));
        let src_bytes = u64::try_from(input_bytes.len()).unwrap_or(u64::MAX);
        return finalize_decoded_libimg_outcome(
            decoded,
            src_pixels,
            src_bytes,
            false,
            produce_oracle_output,
            None,
            None,
        );
    }
    // Use image-rs with strict limits as canonical reference decoder + DAG evaluator.
    execute_image_rs(
        asset_path,
        input_bytes,
        input,
        asset,
        test,
        effective_budget,
        produce_oracle_output,
    )
}
