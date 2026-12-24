use super::image_rs_exec::{apply_pipeline_ops, resolve_crop_rect, resolve_resize_dims};
use super::raw::execute_raw_unpack_libimg;
use super::streaming::{execute_libimg_stream, supports_zero_preload_tstream};
use super::{AdapterKind, WorkloadOutcome, to_libimg_budget};
use crate::memory::TrackedBuf;
use crate::oracles::OracleImage;
use anyhow::{Context, Result};
use image::DynamicImage;
use libimg_bench_schema::{InputSpec, TestSpec};
use std::hint::black_box;
use std::path::Path;
use std::time::Instant;

pub(super) fn build_bench_opchain() -> libimg::OpChain {
    libimg::OpChain::new()
        .push(libimg::Op::Exposure { ev: 0.25 })
        .push(libimg::Op::WhiteBalance {
            scales: [1.04, 1.0, 0.96],
        })
        .push(libimg::Op::ColorMatrix3x3 {
            matrix: [[1.02, -0.01, 0.0], [0.0, 1.01, -0.01], [-0.01, 0.0, 1.03]],
        })
        .push(libimg::Op::Fma {
            mul: [0.98, 0.99, 1.01, 1.0],
            add: [0.005, 0.0, -0.005, 0.0],
        })
        .push(libimg::Op::Add {
            value: [0.01, 0.01, 0.01, 0.0],
        })
        .push(libimg::Op::Mul {
            value: [0.95, 0.96, 0.97, 1.0],
        })
}

pub(super) fn execute_libimg_with_simd(
    asset_path: &Path,
    input_bytes: &[u8],
    input: &InputSpec,
    test: &TestSpec,
    threads: u32,
    simd_enabled: bool,
    produce_oracle_output: bool,
) -> Result<WorkloadOutcome> {
    let asset = &input.assets[0];
    let lib_budget = to_libimg_budget(&test.budget);
    let src_bytes = u64::try_from(input_bytes.len()).unwrap_or(u64::MAX);
    let self_kind = if simd_enabled {
        AdapterKind::LibimgSimd
    } else {
        AdapterKind::LibimgSafe
    };

    if supports_zero_preload_tstream(&self_kind, input, test) {
        return execute_libimg_stream(
            asset_path,
            input_bytes,
            input,
            test,
            &lib_budget,
            simd_enabled,
            produce_oracle_output,
        );
    }

    if test
        .operation
        .nodes
        .iter()
        .any(|n| n.op == "range_coalesce")
    {
        let coalescer = libimg::RangeCoalescer {
            max_gap: input.transport.coalesce_max_gap_bytes,
            max_span: 4 * 1024 * 1024,
            align: 1,
        };
        let len_u64 = src_bytes;
        let mut ranges = Vec::new();
        if len_u64 > 0 {
            ranges.push(libimg::ByteRange::new(0, len_u64.min(32_768))?);
            if len_u64 > 34_816 {
                ranges.push(libimg::ByteRange::new(
                    34_816,
                    len_u64.min(65_536) - 34_816,
                )?);
            }
        }
        let spans = coalescer.plan(&ranges, Some(len_u64))?;
        let src = libimg::SliceSource::new(input_bytes);
        let metered = libimg::MeteredSource::with_budget(src, lib_budget.clone());
        let mut head = Vec::new();
        for sp in &spans {
            if sp.len > 0 {
                let mut buf = vec![0u8; usize::try_from(sp.len).unwrap_or(0)];
                let n = libimg::ByteSource::read_at(&metered, sp.offset, &mut buf)?;
                let start = usize::try_from(sp.offset).unwrap_or(0);
                let end = start.saturating_add(n);
                if end > head.len() {
                    head.resize(end, 0);
                }
                head[start..end].copy_from_slice(&buf[..n]);
            }
        }
        let report = libimg::check_container_prefix_preflight(&head, false, &lib_budget)?;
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
            header_ingest_bytes: Some(metered.meter().snapshot().bytes_read),
            src_pixels: px,
            dst_pixels: px,
            src_bytes,
            dst_bytes: 8,
            temp_disk_bytes: 0,
            fusion_speedup: None,
            dram_amplification: None,
        });
    }

    if asset.format_family == "raw" {
        return execute_raw_unpack_libimg(input_bytes, asset, &lib_budget, produce_oracle_output);
    }

    let ctx = libimg::ImgContext::new(lib_budget.clone())?.with_simd_enabled(simd_enabled);
    let decoded = ctx.decode_bytes(input_bytes)?;
    let src_pixels = u64::from(decoded.spec.width).saturating_mul(u64::from(decoded.spec.height));

    let is_native_resize = |n: &libimg_bench_schema::DagNodeSpec| {
        matches!(
            n.params.get("kernel").and_then(|v| v.as_str()),
            None | Some("bilinear" | "triangle")
        )
    };
    let has_native_f32_ops = test.operation.nodes.iter().any(|n| {
        matches!(n.op.as_str(), "opchain" | "convert_f32" | "blur" | "crop")
            || (n.op == "resize" && is_native_resize(n))
    });
    let has_legacy_geom_ops = test
        .operation
        .nodes
        .iter()
        .any(|n| n.op == "resize" && !is_native_resize(n));
    let prefer_f32_oracle = matches!(asset.format_family.as_str(), "exr" | "hdr" | "dng");
    let force_rgba = test
        .operation
        .nodes
        .iter()
        .any(|n| matches!(n.op.as_str(), "opchain" | "stream_opchain" | "convert_f32"));
    let strip_opaque_exr_alpha = asset.format_family == "exr"
        && asset.channels == 3
        && !force_rgba
        && decoded.spec.color.alpha == libimg::AlphaMode::Opaque;

    if has_native_f32_ops && !has_legacy_geom_ops {
        let backend = ctx.backend();
        let rayon_exec = if threads > 1 {
            Some(libimg::RayonExecutor::new(threads as usize)?)
        } else {
            None
        };
        let seq_exec = libimg::SequentialExecutor::new();
        let mut w = decoded.spec.width;
        let mut h = decoded.spec.height;
        let mut rgba = ctx.image_to_rgba_f32(&decoded)?;
        let mut compiled_for_fusion: Option<(libimg::OpChain, libimg::CompiledOpChain)> = None;
        let pure_opchain = test
            .operation
            .nodes
            .iter()
            .all(|n| matches!(n.op.as_str(), "decode" | "opchain" | "sink_memory"));

        for node in &test.operation.nodes {
            match node.op.as_str() {
                "decode" | "sink_memory" | "convert_f32" => {}
                "opchain" => {
                    let chain = build_bench_opchain();
                    let compiled = chain.compile_with_budget(&lib_budget)?;
                    let mask =
                        libimg::Mask::new_full((w, h), libimg::AlphaPrecision::U8, &lib_budget)?;
                    let mut view = libimg::ImageViewF32Mut::new(w, h, &mut rgba)?;
                    if let Some(ref exec) = rayon_exec {
                        backend.execute_opchain_f32(&mut view, &mask, &compiled, exec)?;
                    } else {
                        backend.execute_opchain_f32(&mut view, &mask, &compiled, &seq_exec)?;
                    }
                    if pure_opchain {
                        compiled_for_fusion = Some((chain, compiled));
                    }
                }
                "blur" | "crop" | "resize" => {
                    let (op, out_w, out_h) = match node.op.as_str() {
                        "blur" => {
                            let sigma = node
                                .params
                                .get("sigma")
                                .and_then(|v| v.as_f64())
                                .unwrap_or(1.0) as f32;
                            (
                                libimg::SpatialOp::SeparableGaussian {
                                    sigma,
                                    border: libimg::BorderMode::Clamp,
                                },
                                w,
                                h,
                            )
                        }
                        "crop" => {
                            let (cx, cy, cw, ch) = resolve_crop_rect(node, w, h);
                            (
                                libimg::SpatialOp::Crop {
                                    x: cx,
                                    y: cy,
                                    width: cw,
                                    height: ch,
                                },
                                cw,
                                ch,
                            )
                        }
                        _ => {
                            let (nw, nh) = resolve_resize_dims(node, w, h);
                            (
                                libimg::SpatialOp::BilinearResize {
                                    dst_width: nw,
                                    dst_height: nh,
                                    border: libimg::BorderMode::Clamp,
                                },
                                nw,
                                nh,
                            )
                        }
                    };
                    let max_workers = rayon_exec
                        .as_ref()
                        .map_or(1, libimg::TileExecutor::max_workers);
                    let scratch = backend.spatial_op_scratch_bytes(w, h, &op, max_workers)?;
                    let in_bytes = (rgba.len() as u64).saturating_mul(16);
                    let out_bytes = u64::from(out_w)
                        .saturating_mul(u64::from(out_h))
                        .saturating_mul(16);
                    let peak = in_bytes.saturating_add(out_bytes).saturating_add(scratch);
                    lib_budget.check_alloc_bytes(peak)?;
                    let view = libimg::ImageViewF32::new(w, h, &rgba)?;
                    let (next_w, next_h, next) = if let Some(ref exec) = rayon_exec {
                        backend.execute_spatial_op_f32_with(&view, &op, exec)?
                    } else {
                        backend.execute_spatial_op_f32_with(&view, &op, &seq_exec)?
                    };
                    w = next_w;
                    h = next_h;
                    rgba = next;
                }
                _ => {}
            }
        }

        let out_spec = if w == decoded.spec.width && h == decoded.spec.height {
            decoded.spec.clone()
        } else {
            let mut s = libimg::ImageSpec::new(w, h, decoded.spec.format)?;
            s.color = decoded.spec.color.clone();
            s
        };
        let out_img = ctx.image_from_rgba_f32(out_spec, decoded.capabilities, &rgba)?;

        let (fusion_speedup, dram_amplification) =
            if produce_oracle_output && let Some((chain, compiled)) = compiled_for_fusion {
                let mask = libimg::Mask::new_full((w, h), libimg::AlphaPrecision::U8, &lib_budget)?;
                let base_rgba = ctx.image_to_rgba_f32(&decoded)?;
                let mut fused_ns = [0u64; 3];
                let mut unfused_ns = [0u64; 3];
                let stage_chains: Vec<libimg::CompiledOpChain> = chain
                    .ops
                    .iter()
                    .cloned()
                    .map(|op| libimg::OpChain::from_ops(vec![op])?.compile_with_budget(&lib_budget))
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                for i in 0..3 {
                    let mut f_buf = base_rgba.clone();
                    let tf = Instant::now();
                    let mut view_f = libimg::ImageViewF32Mut::new(w, h, &mut f_buf)?;
                    if let Some(ref exec) = rayon_exec {
                        backend.execute_opchain_f32(&mut view_f, &mask, &compiled, exec)?;
                    } else {
                        backend.execute_opchain_f32(&mut view_f, &mask, &compiled, &seq_exec)?;
                    }
                    black_box(view_f.pixels.len());
                    fused_ns[i] = u64::try_from(tf.elapsed().as_nanos()).unwrap_or(1).max(1);

                    let mut u_buf = base_rgba.clone();
                    let tu = Instant::now();
                    let mut view_u = libimg::ImageViewF32Mut::new(w, h, &mut u_buf)?;
                    for sc in &stage_chains {
                        if let Some(ref exec) = rayon_exec {
                            backend.execute_opchain_f32(&mut view_u, &mask, sc, exec)?;
                        } else {
                            backend.execute_opchain_f32(&mut view_u, &mask, sc, &seq_exec)?;
                        }
                    }
                    black_box(view_u.pixels.len());
                    unfused_ns[i] = u64::try_from(tu.elapsed().as_nanos()).unwrap_or(1).max(1);
                }
                fused_ns.sort_unstable();
                unfused_ns.sort_unstable();
                let speedup = (unfused_ns[1] as f64) / (fused_ns[1] as f64);
                let dram_amp = compiled.stage_count().max(1) as f64;
                (Some(speedup), Some(dram_amp))
            } else {
                (None, None)
            };

        let mut outcome = finalize_decoded_libimg_outcome(
            out_img,
            src_pixels,
            src_bytes,
            prefer_f32_oracle,
            produce_oracle_output,
            fusion_speedup,
            dram_amplification,
        )?;
        if strip_opaque_exr_alpha {
            drop_oracle_alpha_f32(&mut outcome.output_image)?;
        }
        return Ok(outcome);
    }

    if has_legacy_geom_ops {
        let dyn_img = decoded_image_to_dynamic(&decoded)?;
        let had_alpha = dyn_img.color().has_alpha();
        let transformed = apply_pipeline_ops(dyn_img, &test.operation.nodes);
        let w = transformed.width();
        let h = transformed.height();
        let (channels, raw) = if had_alpha {
            (4u32, transformed.to_rgba8().into_raw())
        } else {
            (3u32, transformed.to_rgb8().into_raw())
        };
        let tracked = TrackedBuf::from_vec(raw);
        black_box(tracked.as_slice());
        let dst_pixels = u64::from(w).saturating_mul(u64::from(h));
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
            src_pixels,
            dst_pixels,
            src_bytes,
            dst_bytes,
            temp_disk_bytes: 0,
            fusion_speedup: None,
            dram_amplification: None,
        });
    }

    let mut outcome = finalize_decoded_libimg_outcome(
        decoded,
        src_pixels,
        src_bytes,
        prefer_f32_oracle,
        produce_oracle_output,
        None,
        None,
    )?;
    if strip_opaque_exr_alpha {
        drop_oracle_alpha_f32(&mut outcome.output_image)?;
    }
    Ok(outcome)
}

/// Drops the synthetic opaque alpha channel that `libimg::decode_exr` appends to 3-channel RGB
/// EXR images, keeping out-of-loop oracle comparisons aligned with 3-channel `image-rs` and PFM.
fn drop_oracle_alpha_f32(slot: &mut Option<OracleImage>) -> Result<()> {
    let Some(img) = slot.as_ref() else {
        return Ok(());
    };
    if img.channels != 4 || img.bits_per_sample != 32 {
        return Ok(());
    }
    let mut rgb = Vec::with_capacity((img.width as usize) * (img.height as usize) * 3);
    for px in img.raw_bytes.chunks_exact(16) {
        rgb.push(f32::from_le_bytes([px[0], px[1], px[2], px[3]]));
        rgb.push(f32::from_le_bytes([px[4], px[5], px[6], px[7]]));
        rgb.push(f32::from_le_bytes([px[8], px[9], px[10], px[11]]));
    }
    *slot = Some(OracleImage::from_f32(img.width, img.height, 3, &rgb)?);
    Ok(())
}

fn decode_u16_ne_samples(bytes: &[u8]) -> Result<Vec<u16>> {
    if !bytes.len().is_multiple_of(2) {
        anyhow::bail!("U16 DecodedImage byte length {} is not even", bytes.len());
    }
    Ok(bytes
        .chunks_exact(2)
        .map(|c| u16::from_ne_bytes([c[0], c[1]]))
        .collect())
}

pub(super) fn decoded_image_to_dynamic(decoded: &libimg::DecodedImage) -> Result<DynamicImage> {
    let w = decoded.spec.width;
    let h = decoded.spec.height;
    match (decoded.spec.format.sample_type, decoded.spec.format.layout) {
        (libimg::SampleType::U8, libimg::ChannelLayout::Gray) => Ok(DynamicImage::ImageLuma8(
            image::GrayImage::from_raw(w, h, decoded.data.clone())
                .context("invalid Gray8 DecodedImage")?,
        )),
        (libimg::SampleType::U8, libimg::ChannelLayout::GrayAlpha) => {
            Ok(DynamicImage::ImageLumaA8(
                image::GrayAlphaImage::from_raw(w, h, decoded.data.clone())
                    .context("invalid GrayAlpha8 DecodedImage")?,
            ))
        }
        (libimg::SampleType::U8, libimg::ChannelLayout::Rgb) => Ok(DynamicImage::ImageRgb8(
            image::RgbImage::from_raw(w, h, decoded.data.clone())
                .context("invalid Rgb8 DecodedImage")?,
        )),
        (libimg::SampleType::U8, libimg::ChannelLayout::Rgba) => Ok(DynamicImage::ImageRgba8(
            image::RgbaImage::from_raw(w, h, decoded.data.clone())
                .context("invalid Rgba8 DecodedImage")?,
        )),
        (libimg::SampleType::U16, libimg::ChannelLayout::Gray) => Ok(DynamicImage::ImageLuma16(
            image::ImageBuffer::from_raw(w, h, decode_u16_ne_samples(&decoded.data)?)
                .context("invalid Gray16 DecodedImage")?,
        )),
        (libimg::SampleType::U16, libimg::ChannelLayout::GrayAlpha) => {
            Ok(DynamicImage::ImageLumaA16(
                image::ImageBuffer::from_raw(w, h, decode_u16_ne_samples(&decoded.data)?)
                    .context("invalid GrayAlpha16 DecodedImage")?,
            ))
        }
        (libimg::SampleType::U16, libimg::ChannelLayout::Rgb) => Ok(DynamicImage::ImageRgb16(
            image::ImageBuffer::from_raw(w, h, decode_u16_ne_samples(&decoded.data)?)
                .context("invalid Rgb16 DecodedImage")?,
        )),
        (libimg::SampleType::U16, libimg::ChannelLayout::Rgba) => Ok(DynamicImage::ImageRgba16(
            image::ImageBuffer::from_raw(w, h, decode_u16_ne_samples(&decoded.data)?)
                .context("invalid Rgba16 DecodedImage")?,
        )),
        _ => {
            let rgba = decoded.to_rgba_f32()?;
            let mut raw = Vec::with_capacity(rgba.len() * 4);
            for p in rgba {
                for v in p {
                    raw.push((v.clamp(0.0, 1.0) * 255.0).round() as u8);
                }
            }
            Ok(DynamicImage::ImageRgba8(
                image::RgbaImage::from_raw(w, h, raw)
                    .context("invalid fallback Rgba8 DecodedImage")?,
            ))
        }
    }
}

pub(super) fn finalize_decoded_libimg_outcome(
    decoded: libimg::DecodedImage,
    src_pixels: u64,
    src_bytes: u64,
    prefer_f32_oracle: bool,
    produce_oracle_output: bool,
    fusion_speedup: Option<f64>,
    dram_amplification: Option<f64>,
) -> Result<WorkloadOutcome> {
    let w = decoded.spec.width;
    let h = decoded.spec.height;
    let dst_pixels = u64::from(w).saturating_mul(u64::from(h));
    let output_image = if produce_oracle_output {
        if prefer_f32_oracle {
            match (decoded.spec.format.sample_type, decoded.spec.format.layout) {
                (libimg::SampleType::F32, libimg::ChannelLayout::Rgb) => {
                    let f32_samples: Vec<f32> = decoded
                        .data
                        .chunks_exact(4)
                        .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
                        .collect();
                    Some(OracleImage::from_f32(w, h, 3, &f32_samples)?)
                }
                (libimg::SampleType::F32, libimg::ChannelLayout::Rgba) => {
                    let f32_samples: Vec<f32> = decoded
                        .data
                        .chunks_exact(4)
                        .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
                        .collect();
                    Some(OracleImage::from_f32(w, h, 4, &f32_samples)?)
                }
                _ => {
                    let rgba = decoded.to_rgba_f32()?;
                    let mut f32_samples = Vec::with_capacity(rgba.len().saturating_mul(4));
                    for p in rgba {
                        f32_samples.extend_from_slice(&p);
                    }
                    Some(OracleImage::from_f32(w, h, 4, &f32_samples)?)
                }
            }
        } else {
            match (decoded.spec.format.sample_type, decoded.spec.format.layout) {
                (libimg::SampleType::U8, libimg::ChannelLayout::Rgb) => {
                    Some(OracleImage::from_u8(w, h, 3, decoded.data.clone())?)
                }
                (libimg::SampleType::U8, libimg::ChannelLayout::Rgba) => {
                    Some(OracleImage::from_u8(w, h, 4, decoded.data.clone())?)
                }
                (libimg::SampleType::U16, libimg::ChannelLayout::Rgb) => {
                    let samples = decode_u16_ne_samples(&decoded.data)?;
                    Some(OracleImage::from_u16(w, h, 3, &samples)?)
                }
                (libimg::SampleType::U16, libimg::ChannelLayout::Rgba) => {
                    let samples = decode_u16_ne_samples(&decoded.data)?;
                    Some(OracleImage::from_u16(w, h, 4, &samples)?)
                }
                (
                    libimg::SampleType::U16,
                    libimg::ChannelLayout::Gray | libimg::ChannelLayout::GrayAlpha,
                ) => {
                    let dyn_img = decoded_image_to_dynamic(&decoded)?;
                    if dyn_img.color().has_alpha() {
                        Some(OracleImage::from_u16(
                            w,
                            h,
                            4,
                            &dyn_img.to_rgba16().into_raw(),
                        )?)
                    } else {
                        Some(OracleImage::from_u16(
                            w,
                            h,
                            3,
                            &dyn_img.to_rgb16().into_raw(),
                        )?)
                    }
                }
                _ => {
                    let dyn_img = decoded_image_to_dynamic(&decoded)?;
                    if dyn_img.color().has_alpha() {
                        Some(OracleImage::from_u8(
                            w,
                            h,
                            4,
                            dyn_img.to_rgba8().into_raw(),
                        )?)
                    } else {
                        Some(OracleImage::from_u8(w, h, 3, dyn_img.to_rgb8().into_raw())?)
                    }
                }
            }
        }
    } else {
        None
    };
    let tracked = TrackedBuf::from_vec(decoded.data);
    black_box(tracked.as_slice());
    let dst_bytes = u64::try_from(tracked.len()).unwrap_or(u64::MAX);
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
        src_bytes,
        dst_bytes,
        temp_disk_bytes: 0,
        fusion_speedup,
        dram_amplification,
    })
}
