use super::{AdapterKind, WorkloadOutcome, WorkloadRequest, to_libimg_budget};
use crate::memory::TrackedBuf;
use crate::oracles::OracleImage;
use anyhow::{Result, bail};
use libimg_bench_schema::{MaskSpec, SparseMaskMetrics};
use std::hint::black_box;
use std::time::Instant;

fn build_mask_opchain() -> libimg::OpChain {
    libimg::OpChain::new()
        .push(libimg::Op::Exposure { ev: 0.25 })
        .push(libimg::Op::WhiteBalance {
            scales: [1.05, 1.0, 0.95],
        })
        .push(libimg::Op::Fma {
            mul: [1.02, 1.01, 0.99, 1.0],
            add: [0.01, 0.0, -0.01, 0.0],
        })
}

fn build_sample_binary_tile(
    topology: libimg_bench_schema::MaskTopology,
) -> libimg::ir::mask::BinaryTile {
    let mut rows = [0u64; 64];
    match topology {
        libimg_bench_schema::MaskTopology::T4 => {
            for (y, row) in rows.iter_mut().enumerate() {
                *row = if y % 2 == 0 {
                    0x5555_5555_5555_5555
                } else {
                    0xAAAA_AAAA_AAAA_AAAA
                };
            }
        }
        libimg_bench_schema::MaskTopology::T3 => {
            for (y, row) in rows.iter_mut().enumerate() {
                let shift = (y % 56) as u32;
                *row = 0xFFu64 << shift;
            }
        }
        _ => {
            for row in &mut rows[..32] {
                *row = 0xFFFF_FFFF_0000_0000;
            }
        }
    }
    libimg::ir::mask::BinaryTile { rows }
}

fn build_sample_alpha_tile() -> [u8; libimg::ir::mask::MASK_TILE_PIXELS] {
    let mut tile = [0u8; libimg::ir::mask::MASK_TILE_PIXELS];
    for (idx, v) in tile.iter_mut().enumerate() {
        *v = u8::try_from((idx % 253) + 1).unwrap_or(128);
    }
    tile
}

fn build_libimg_mask_from_limbmask(
    width: u32,
    height: u32,
    tiles_x: u32,
    tags: &[u8],
    topology: libimg_bench_schema::MaskTopology,
    budget: &libimg::ResourceBudget,
) -> Result<(libimg::Mask, u64, u64, u64, u64)> {
    let mut builder =
        libimg::MaskBuilder::new((width, height), libimg::AlphaPrecision::U8, budget)?;
    let bin_tile = build_sample_binary_tile(topology);
    let alpha_tile = build_sample_alpha_tile();
    let cols = usize::try_from(tiles_x.max(1)).unwrap_or(1);

    let mut empty = 0u64;
    let mut full = 0u64;
    let mut p_bin = 0u64;
    let mut p_alpha = 0u64;
    for (idx, &tag) in tags.iter().enumerate() {
        let tx = u32::try_from(idx % cols).unwrap_or(0);
        let ty = u32::try_from(idx / cols).unwrap_or(0);
        match tag {
            0 => empty += 1,
            1 => {
                full += 1;
                builder.set_full(tx, ty);
            }
            2 => {
                p_bin += 1;
                builder.set_binary(tx, ty, bin_tile)?;
            }
            _ => {
                p_alpha += 1;
                builder.set_alpha_u8(tx, ty, alpha_tile)?;
            }
        }
    }
    let mask = builder.build(budget)?;
    Ok((mask, empty, full, p_bin, p_alpha))
}

#[inline]
fn eval_tile_delta_checksum(tile_buf: &[[f32; 4]], vw: usize, vh: usize, orig: [f32; 4]) -> u64 {
    let mut sum0 = 0.0f32;
    let mut sum1 = 0.0f32;
    let mut sum2 = 0.0f32;
    for &px in &tile_buf[..vw * vh] {
        sum0 += (px[0] - orig[0]).abs();
        sum1 += (px[1] - orig[1]).abs();
        sum2 += (px[2] - orig[2]).abs();
    }
    ((sum0 + sum1 + sum2) * 16.0).round() as u64
}

fn eval_mask_tiles(
    mask: &libimg::Mask,
    compiled: &libimg::CompiledOpChain,
    sparse: bool,
    simd_enabled: bool,
    exec: Option<&libimg::RayonExecutor>,
) -> Result<(u64, u64)> {
    use libimg::hal::TileExecutor;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

    const ORIG: [f32; 4] = [0.25, 0.5, 0.625, 1.0];
    let backend = if simd_enabled {
        libimg::CpuBackend::new_simd()
    } else {
        libimg::CpuBackend::new_safe()
    };
    let (cols, rows) = mask.grid_dims();

    let eval_sparse_row = |ty: u32, tile_buf: &mut [[f32; 4]]| -> Result<(u64, u64)> {
        let mut acc = 0u64;
        let mut px_eval = 0u64;
        for tx in 0..cols {
            if mask.tile_tag(tx, ty).is_empty() {
                continue;
            }
            let (vw, vh) = mask.tile_valid_dims(tx, ty);
            let vw_us = vw as usize;
            let vh_us = vh as usize;
            tile_buf[..vw_us * vh_us].fill(ORIG);
            let stats = backend.process_standalone_tile(tx, ty, mask, compiled, tile_buf, vw_us)?;
            px_eval = px_eval.saturating_add(stats.pixels_evaluated);
            acc = acc.wrapping_add(eval_tile_delta_checksum(tile_buf, vw_us, vh_us, ORIG));
        }
        Ok((acc, px_eval))
    };

    if sparse {
        if mask.is_empty() {
            return Ok((0, 0));
        }
        if let Some(rayon_exec) = exec {
            let total_acc = AtomicU64::new(0);
            let total_px = AtomicU64::new(0);
            let had_err = AtomicBool::new(false);
            rayon_exec.for_each_tile_row(rows, &|ty| {
                let mut tile_buf = vec![ORIG; libimg::ir::mask::MASK_TILE_PIXELS];
                match eval_sparse_row(ty, &mut tile_buf) {
                    Ok((a, p)) => {
                        total_acc.fetch_add(a, Ordering::Relaxed);
                        total_px.fetch_add(p, Ordering::Relaxed);
                    }
                    Err(_) => {
                        had_err.store(true, Ordering::Relaxed);
                    }
                }
            });
            if had_err.load(Ordering::Relaxed) {
                bail!("sparse tile execution failed");
            }
            return Ok((
                total_acc.load(Ordering::Relaxed),
                total_px.load(Ordering::Relaxed),
            ));
        }
        let mut tile_buf = vec![ORIG; libimg::ir::mask::MASK_TILE_PIXELS];
        let mut acc = 0u64;
        let mut px_eval = 0u64;
        for ty in 0..rows {
            let (a, p) = eval_sparse_row(ty, &mut tile_buf)?;
            acc = acc.wrapping_add(a);
            px_eval = px_eval.saturating_add(p);
        }
        return Ok((acc, px_eval));
    }

    // Dense tiling + branchless per-pixel no-op ablation (touches every tile including Empty).
    let eval_dense_row = |ty: u32, tile_buf: &mut [[f32; 4]]| -> (u64, u64) {
        let zero_alpha = [0.0f32; 64];
        let full_alpha = [1.0f32; 64];
        let mut dyn_alpha = [0.0f32; 64];
        let mut acc = 0u64;
        let mut px_eval = 0u64;
        for tx in 0..cols {
            let (vw, vh) = mask.tile_valid_dims(tx, ty);
            let vw_us = vw as usize;
            let vh_us = vh as usize;
            tile_buf[..vw_us * vh_us].fill(ORIG);
            let tag = mask.tile_tag(tx, ty);
            let x0 = tx * libimg::MASK_TILE_EDGE;
            let y0 = ty * libimg::MASK_TILE_EDGE;
            match tag.state() {
                libimg::TileState::Empty => {
                    for ly in 0..vh {
                        let off = (ly as usize) * vw_us;
                        backend.eval_opchain_span_masked_alpha(
                            compiled,
                            y0 + ly,
                            x0,
                            &mut tile_buf[off..off + vw_us],
                            &zero_alpha[..vw_us],
                        );
                    }
                }
                libimg::TileState::Full => {
                    for ly in 0..vh {
                        let off = (ly as usize) * vw_us;
                        backend.eval_opchain_span_masked_alpha(
                            compiled,
                            y0 + ly,
                            x0,
                            &mut tile_buf[off..off + vw_us],
                            &full_alpha[..vw_us],
                        );
                    }
                }
                libimg::TileState::PartialBinary => {
                    let btile = &mask.binary_slab()[tag.slab_index()];
                    for ly in 0..vh {
                        let bits = btile.rows[ly as usize];
                        for (lx, dst) in dyn_alpha.iter_mut().enumerate().take(vw_us) {
                            *dst = if ((bits >> lx) & 1) != 0 { 1.0 } else { 0.0 };
                        }
                        let off = (ly as usize) * vw_us;
                        backend.eval_opchain_span_masked_alpha(
                            compiled,
                            y0 + ly,
                            x0,
                            &mut tile_buf[off..off + vw_us],
                            &dyn_alpha[..vw_us],
                        );
                    }
                }
                libimg::TileState::PartialAlpha => {
                    let slab_idx = tag.slab_index();
                    match mask.alpha_slab() {
                        libimg::ir::mask::AlphaSlab::U8(tiles) => {
                            let atile = &tiles[slab_idx];
                            for ly in 0..vh {
                                let src_row = (ly as usize) * 64;
                                for lx in 0..vw_us {
                                    dyn_alpha[lx] = f32::from(atile[src_row + lx]) * (1.0 / 255.0);
                                }
                                let off = (ly as usize) * vw_us;
                                backend.eval_opchain_span_masked_alpha(
                                    compiled,
                                    y0 + ly,
                                    x0,
                                    &mut tile_buf[off..off + vw_us],
                                    &dyn_alpha[..vw_us],
                                );
                            }
                        }
                        libimg::ir::mask::AlphaSlab::U16(tiles) => {
                            let atile = &tiles[slab_idx];
                            for ly in 0..vh {
                                let src_row = (ly as usize) * 64;
                                for lx in 0..vw_us {
                                    dyn_alpha[lx] =
                                        f32::from(atile[src_row + lx]) * (1.0 / 65535.0);
                                }
                                let off = (ly as usize) * vw_us;
                                backend.eval_opchain_span_masked_alpha(
                                    compiled,
                                    y0 + ly,
                                    x0,
                                    &mut tile_buf[off..off + vw_us],
                                    &dyn_alpha[..vw_us],
                                );
                            }
                        }
                    }
                }
            }
            px_eval = px_eval.saturating_add(u64::from(vw) * u64::from(vh));
            acc = acc.wrapping_add(eval_tile_delta_checksum(tile_buf, vw_us, vh_us, ORIG));
        }
        (acc, px_eval)
    };

    if let Some(rayon_exec) = exec {
        let total_acc = AtomicU64::new(0);
        let total_px = AtomicU64::new(0);
        rayon_exec.for_each_tile_row(rows, &|ty| {
            let mut tile_buf = vec![ORIG; libimg::ir::mask::MASK_TILE_PIXELS];
            let (a, p) = eval_dense_row(ty, &mut tile_buf);
            total_acc.fetch_add(a, Ordering::Relaxed);
            total_px.fetch_add(p, Ordering::Relaxed);
        });
        return Ok((
            total_acc.load(Ordering::Relaxed),
            total_px.load(Ordering::Relaxed),
        ));
    }

    let mut tile_buf = vec![ORIG; libimg::ir::mask::MASK_TILE_PIXELS];
    let mut acc = 0u64;
    let mut px_eval = 0u64;
    for ty in 0..rows {
        let (a, p) = eval_dense_row(ty, &mut tile_buf);
        acc = acc.wrapping_add(a);
        px_eval = px_eval.saturating_add(p);
    }
    Ok((acc, px_eval))
}

pub(super) fn execute_sparse_mask_workload(
    req: &WorkloadRequest<'_>,
    mask_spec: &MaskSpec,
    dims: (u32, u32),
) -> Result<WorkloadOutcome> {
    let adapter = req.adapter;
    let bytes = req.input_bytes;
    let (width, height) = dims;
    let budget = &req.test.budget;
    let threads = req.threads;
    let produce_oracle_output = req.produce_oracle_output;
    if bytes.len() < 44 || &bytes[..8] != b"LIMBMASK" {
        bail!("invalid LIMBMASK v1 header");
    }
    let tiles_x = u32::from_le_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
    let tiles_y = u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]);
    let total_tiles = (tiles_x as usize).saturating_mul(tiles_y as usize);
    let tag_end = 44usize.saturating_add(total_tiles);
    if bytes.len() < tag_end {
        bail!("truncated LIMBMASK tile table");
    }

    let tags = &bytes[44..tag_end];
    let lib_budget = to_libimg_budget(budget);
    let t_build = Instant::now();
    let (mask, empty, full, p_bin, p_alpha) = build_libimg_mask_from_limbmask(
        width,
        height,
        tiles_x,
        tags,
        mask_spec.topology,
        &lib_budget,
    )?;
    let mask_build_ns = u64::try_from(t_build.elapsed().as_nanos())
        .unwrap_or(1)
        .max(1);
    let compiled = build_mask_opchain().compile_with_budget(&lib_budget)?;
    let use_sparse = !matches!(adapter, AdapterKind::DenseNoopTile);
    let rayon_exec = if threads > 1 {
        Some(libimg::RayonExecutor::new(threads as usize)?)
    } else {
        None
    };

    let use_simd = matches!(adapter, AdapterKind::LibimgSimd);
    let t_exec = Instant::now();
    let (acc, _px_eval) =
        eval_mask_tiles(&mask, &compiled, use_sparse, use_simd, rayon_exec.as_ref())?;
    black_box(acc);
    let exec_ns = u64::try_from(t_exec.elapsed().as_nanos())
        .unwrap_or(1)
        .max(1);
    let total_ns = mask_build_ns.saturating_add(exec_ns);

    let (speedup_vs_dense, overhead_at_full) = if produce_oracle_output
        && matches!(adapter, AdapterKind::LibimgSafe | AdapterKind::LibimgSimd)
    {
        let rounds = if threads > 1 { 3usize } else { 1usize };
        let mut sp_samples = Vec::with_capacity(rounds);
        let mut dn_samples = Vec::with_capacity(rounds);
        for _ in 0..rounds {
            let ts = Instant::now();
            let (a_s, _) = eval_mask_tiles(&mask, &compiled, true, use_simd, rayon_exec.as_ref())?;
            black_box(a_s);
            sp_samples.push(u64::try_from(ts.elapsed().as_nanos()).unwrap_or(1).max(1));

            let td = Instant::now();
            let (a_d, _) = eval_mask_tiles(&mask, &compiled, false, use_simd, rayon_exec.as_ref())?;
            black_box(a_d);
            dn_samples.push(u64::try_from(td.elapsed().as_nanos()).unwrap_or(1).max(1));
        }
        sp_samples.sort_unstable();
        dn_samples.sort_unstable();
        let sp_tot = mask_build_ns.saturating_add(sp_samples[rounds / 2]);
        let dn_tot = mask_build_ns.saturating_add(dn_samples[rounds / 2]);
        let ovh = if (mask_spec.alpha - 1.0).abs() < 1e-6 {
            Some((sp_tot as f64) / (dn_tot as f64))
        } else {
            None
        };
        (Some((dn_tot as f64) / (sp_tot as f64)), ovh)
    } else {
        (None, None)
    };

    let tt = total_tiles.max(1) as f64;
    let frame_px = u64::from(width).saturating_mul(u64::from(height)).max(1);
    let active_px = ((frame_px as f64) * mask_spec.alpha.clamp(0.0, 1.0)).max(1.0);
    let active_mp_s = (active_px / 1e6) / ((total_ns as f64) / 1e9);

    let mask_bytes = u64::try_from(mask.memory_bytes()).unwrap_or(u64::MAX);
    let tracked = TrackedBuf::from_vec(vec![
        0u8;
        usize::try_from(mask_bytes.min(64 * 1024 * 1024))
            .unwrap_or(0)
    ]);
    black_box(tracked.as_slice());

    let sparse_mask = SparseMaskMetrics {
        alpha: mask_spec.alpha,
        topology: mask_spec.topology,
        halo_radius_px: mask_spec.halo_radius_px,
        mask_build_ns,
        mask_bytes,
        mask_bytes_per_frame_px: (mask_bytes as f64) / (frame_px as f64),
        speedup_vs_dense,
        overhead_at_full,
        active_mp_s,
        tiles_empty_frac: (empty as f64) / tt,
        tiles_full_frac: (full as f64) / tt,
        tiles_partial_bin_frac: (p_bin as f64) / tt,
        tiles_partial_alpha_frac: (p_alpha as f64) / tt,
        halo_dilated_frac: ((full + p_bin + p_alpha) as f64) / tt,
    };

    let mut summary = Vec::with_capacity(8);
    summary.extend_from_slice(&acc.to_le_bytes());
    let ref_img = OracleImage::from_u8(8, 1, 1, summary)?;
    Ok(WorkloadOutcome {
        output_image: Some(ref_img),
        multi_rep: None,
        sparse_mask: Some(sparse_mask),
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
        src_pixels: frame_px,
        dst_pixels: frame_px,
        src_bytes: u64::try_from(bytes.len()).unwrap_or(u64::MAX),
        dst_bytes: u64::try_from(total_tiles).unwrap_or(0),
        temp_disk_bytes: 0,
        fusion_speedup: None,
        dram_amplification: None,
    })
}
