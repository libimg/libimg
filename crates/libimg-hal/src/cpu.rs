use libimg_core::{ImgError, ImgResult};
use libimg_ir::mask::row_valid_mask;
use libimg_ir::{
    AlphaSlab, CompiledOpChain, ImageViewF32, ImageViewF32Mut, MASK_TILE_EDGE, Mask, SpanCtx,
    TileState,
};
use libimg_ops::{Op, PorterDuff, SpatialOp};
use serde::{Deserialize, Serialize};

use crate::exec::TileExecutor;

/// Portable SIMD ISA capability level detected safely at runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SimdLevel {
    Scalar,
    Sse42,
    Avx2Fma,
    Avx512,
    Neon,
    Sve2,
    WasmSimd128,
    Rvv,
}

/// Safe runtime CPU capability token (zero `unsafe`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CpuCapabilities {
    pub level: SimdLevel,
    pub has_fma: bool,
    pub vector_lanes_f32: usize,
}

impl Default for CpuCapabilities {
    fn default() -> Self {
        Self::detect()
    }
}

impl CpuCapabilities {
    /// Detect best safe CPU SIMD capability level for the current host/target.
    pub fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx512f") {
                return Self {
                    level: SimdLevel::Avx512,
                    has_fma: std::arch::is_x86_feature_detected!("fma"),
                    vector_lanes_f32: 16,
                };
            }
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                return Self {
                    level: SimdLevel::Avx2Fma,
                    has_fma: true,
                    vector_lanes_f32: 8,
                };
            }
            if std::arch::is_x86_feature_detected!("sse4.2") {
                return Self {
                    level: SimdLevel::Sse42,
                    has_fma: false,
                    vector_lanes_f32: 4,
                };
            }
            Self::scalar()
        }
        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("sve2") {
                return Self {
                    level: SimdLevel::Sve2,
                    has_fma: true,
                    vector_lanes_f32: 8,
                };
            }
            if std::arch::is_aarch64_feature_detected!("neon") {
                return Self {
                    level: SimdLevel::Neon,
                    has_fma: true,
                    vector_lanes_f32: 4,
                };
            }
            Self::scalar()
        }
        #[cfg(target_arch = "wasm32")]
        {
            #[cfg(target_feature = "simd128")]
            {
                return Self {
                    level: SimdLevel::WasmSimd128,
                    has_fma: false,
                    vector_lanes_f32: 4,
                };
            }
            #[cfg(not(target_feature = "simd128"))]
            {
                Self::scalar()
            }
        }
        #[cfg(not(any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            target_arch = "wasm32"
        )))]
        {
            Self::scalar()
        }
    }

    /// Explicit scalar fallback capability token.
    pub const fn scalar() -> Self {
        Self {
            level: SimdLevel::Scalar,
            has_fma: false,
            vector_lanes_f32: 1,
        }
    }
}

/// Dispatch mode for `PartialBinary` rows (adaptive crossover vs explicit testing override).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PartialBinaryDispatchMode {
    /// Coherent runs (`trailing_zeros`/`trailing_ones`) when `transitions <= transition_cutoff`,
    /// automatic branchless select on high-transition dithered rows.
    Auto,
    ForceCoherentRuns,
    ForceBranchlessSelect,
}

/// Configuration for the 4-path sparse tile kernel executor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TileKernelConfig {
    /// Row `0<->1` transition count above which `Auto` switches from coherent-run spans to
    /// branchless vector select.
    pub transition_cutoff: u32,
    pub binary_dispatch: PartialBinaryDispatchMode,
}

impl Default for TileKernelConfig {
    fn default() -> Self {
        Self {
            transition_cutoff: 8,
            binary_dispatch: PartialBinaryDispatchMode::Auto,
        }
    }
}

/// Execution telemetry emitted by [`CpuBackend`] across the 4 mask tile paths.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExecutionStats {
    pub tiles_empty_skipped: usize,
    pub tiles_full: usize,
    pub tiles_partial_binary: usize,
    pub partial_binary_coherent_rows: usize,
    pub partial_binary_branchless_rows: usize,
    pub tiles_partial_alpha: usize,
    pub partial_alpha_zero_rows: usize,
    pub partial_alpha_full_rows: usize,
    pub partial_alpha_fringe_rows: usize,
    pub pixels_evaluated: u64,
}

impl ExecutionStats {
    fn merge(&mut self, other: &Self) {
        self.tiles_empty_skipped += other.tiles_empty_skipped;
        self.tiles_full += other.tiles_full;
        self.tiles_partial_binary += other.tiles_partial_binary;
        self.partial_binary_coherent_rows += other.partial_binary_coherent_rows;
        self.partial_binary_branchless_rows += other.partial_binary_branchless_rows;
        self.tiles_partial_alpha += other.tiles_partial_alpha;
        self.partial_alpha_zero_rows += other.partial_alpha_zero_rows;
        self.partial_alpha_full_rows += other.partial_alpha_full_rows;
        self.partial_alpha_fringe_rows += other.partial_alpha_fringe_rows;
        self.pixels_evaluated += other.pixels_evaluated;
    }
}

/// Portable CPU capability-dispatched 4-path sparse tile kernel backend.
#[derive(Debug, Clone, Copy)]
pub struct CpuBackend {
    pub capabilities: CpuCapabilities,
    pub config: TileKernelConfig,
}

impl Default for CpuBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl CpuBackend {
    pub fn new() -> Self {
        Self {
            capabilities: CpuCapabilities::detect(),
            config: TileKernelConfig::default(),
        }
    }

    pub const fn with_config(capabilities: CpuCapabilities, config: TileKernelConfig) -> Self {
        Self {
            capabilities,
            config,
        }
    }

    /// Execute a compiled [`CompiledOpChain`] over an RGBA `f32` image view using
    /// the 4-path sparse tile kernel and the supplied [`TileExecutor`].
    pub fn execute_opchain_f32<E: TileExecutor + ?Sized>(
        &self,
        view: &mut ImageViewF32Mut<'_>,
        mask: &Mask,
        chain: &CompiledOpChain,
        executor: &E,
    ) -> ImgResult<ExecutionStats> {
        if (view.width, view.height) != mask.dims() {
            return Err(ImgError::malformed(
                format!(
                    "image view dims ({}x{}) do not match mask dims ({}x{})",
                    view.width,
                    view.height,
                    mask.width(),
                    mask.height()
                ),
                None,
            ));
        }
        let (cols, rows) = mask.grid_dims();
        let total_tiles = (cols as usize) * (rows as usize);
        if mask.is_empty() || chain.is_identity() {
            return Ok(ExecutionStats {
                tiles_empty_skipped: total_tiles,
                ..ExecutionStats::default()
            });
        }

        let band_stride = (view.width as usize) * (MASK_TILE_EDGE as usize);
        let mut bands: Vec<&mut [[f32; 4]]> = view.pixels.chunks_mut(band_stride).collect();
        let mut band_stats = vec![ExecutionStats::default(); bands.len()];

        // Pair each disjoint 64-row image band with its stats slot for lock-free parallel execution.
        let mut paired: Vec<(&mut [[f32; 4]], &mut ExecutionStats)> = bands
            .iter_mut()
            .map(|b| &mut **b)
            .zip(band_stats.iter_mut())
            .collect();

        let width = view.width;
        executor.for_each_mut_band(&mut paired, &|ty_idx, (band_pixels, stats)| {
            let ty = ty_idx as u32;
            let row_stride = width as usize;
            for tx in 0..cols {
                let st = self.process_tile_in_band(tx, ty, mask, chain, band_pixels, row_stride);
                stats.merge(&st);
            }
        });

        let mut total = ExecutionStats::default();
        for st in &band_stats {
            total.merge(st);
        }
        Ok(total)
    }

    /// Execute a single `64x64` tile located inside a full-width `64`-row horizontal band
    /// (`band_pixels`), where `row_stride_px >= (tx * 64) + vw` and
    /// `band_pixels.len() >= (vh - 1) * row_stride_px + (tx * 64) + vw`.
    /// For standalone `64x64` tile buffers, use [`Self::process_standalone_tile`].
    pub fn process_tile_in_band(
        &self,
        tx: u32,
        ty: u32,
        mask: &Mask,
        chain: &CompiledOpChain,
        band_pixels: &mut [[f32; 4]],
        row_stride_px: usize,
    ) -> ExecutionStats {
        let (vw, vh) = mask.tile_valid_dims(tx, ty);
        let x0 = tx * MASK_TILE_EDGE;
        if vw > 0 && vh > 0 {
            let needed = (vh as usize - 1) * row_stride_px + (x0 as usize) + (vw as usize);
            assert!(
                row_stride_px >= (x0 as usize) + (vw as usize) && band_pixels.len() >= needed,
                "band_pixels too small for tile ({tx}, {ty}): len={}, needed={needed}, row_stride={row_stride_px}",
                band_pixels.len()
            );
        }
        self.process_tile_slice_with_x_offset(
            (tx, ty),
            mask,
            chain,
            band_pixels,
            row_stride_px,
            x0 as usize,
        )
    }

    /// Execute a standalone tile buffer (`tile_pixels` starting at local `(0, 0)` of tile `(tx, ty)`),
    /// validating `row_stride_px >= vw` and `tile_pixels.len() >= (vh - 1) * row_stride_px + vw`.
    pub fn process_standalone_tile(
        &self,
        tx: u32,
        ty: u32,
        mask: &Mask,
        chain: &CompiledOpChain,
        tile_pixels: &mut [[f32; 4]],
        row_stride_px: usize,
    ) -> ImgResult<ExecutionStats> {
        let (vw, vh) = mask.tile_valid_dims(tx, ty);
        if vw > 0 && vh > 0 {
            let vw_us = vw as usize;
            let vh_us = vh as usize;
            if row_stride_px < vw_us {
                return Err(ImgError::malformed(
                    format!("tile row_stride_px {row_stride_px} < tile valid width {vw_us}"),
                    None,
                ));
            }
            let needed = (vh_us - 1) * row_stride_px + vw_us;
            if tile_pixels.len() < needed {
                return Err(ImgError::malformed(
                    format!(
                        "tile_pixels len {} < required {needed} for tile ({tx}, {ty})",
                        tile_pixels.len()
                    ),
                    None,
                ));
            }
        }
        Ok(self.process_tile_slice_with_x_offset(
            (tx, ty),
            mask,
            chain,
            tile_pixels,
            row_stride_px,
            0,
        ))
    }

    fn process_tile_slice_with_x_offset(
        &self,
        (tx, ty): (u32, u32),
        mask: &Mask,
        chain: &CompiledOpChain,
        pixels: &mut [[f32; 4]],
        row_stride_px: usize,
        x_buf_offset: usize,
    ) -> ExecutionStats {
        let mut stats = ExecutionStats::default();
        let tag = mask.tile_tag(tx, ty);
        let (vw, vh) = mask.tile_valid_dims(tx, ty);
        let vw_us = vw as usize;
        let vh_us = vh as usize;
        let x0 = tx * MASK_TILE_EDGE;
        let y0 = ty * MASK_TILE_EDGE;

        match tag.state() {
            TileState::Empty => {
                stats.tiles_empty_skipped = 1;
            }
            TileState::Full => {
                stats.tiles_full = 1;
                for ly in 0..vh_us {
                    let gy = y0 + ly as u32;
                    let off = ly * row_stride_px + x_buf_offset;
                    let row = &mut pixels[off..off + vw_us];
                    eval_full_row_chunked(chain, gy, x0, row);
                    stats.pixels_evaluated += vw as u64;
                }
            }
            TileState::PartialBinary => {
                stats.tiles_partial_binary = 1;
                let bin = &mask.binary_slab()[tag.slab_index()];
                let row_mask = row_valid_mask(vw);

                for ly in 0..vh_us {
                    let gy = y0 + ly as u32;
                    let word = bin.rows[ly] & row_mask;
                    if word == 0 {
                        continue;
                    }
                    let off = ly * row_stride_px + x_buf_offset;
                    let row = &mut pixels[off..off + vw_us];

                    if word == row_mask {
                        stats.partial_binary_coherent_rows += 1;
                        eval_full_row_chunked(chain, gy, x0, row);
                        stats.pixels_evaluated += vw as u64;
                        continue;
                    }

                    let use_branchless = match self.config.binary_dispatch {
                        PartialBinaryDispatchMode::ForceCoherentRuns => false,
                        PartialBinaryDispatchMode::ForceBranchlessSelect => true,
                        PartialBinaryDispatchMode::Auto => {
                            let transitions = ((word ^ (word << 1)) & !1u64).count_ones();
                            transitions > self.config.transition_cutoff
                        }
                    };

                    if use_branchless {
                        stats.partial_binary_branchless_rows += 1;
                        eval_binary_row_branchless(chain, gy, x0, word, row);
                        stats.pixels_evaluated += vw as u64;
                    } else {
                        stats.partial_binary_coherent_rows += 1;
                        let mut rem = word;
                        while rem != 0 {
                            let rx = rem.trailing_zeros() as usize;
                            let len = (rem >> rx).trailing_ones() as usize;
                            chain.eval_span_inplace(gy, x0 + rx as u32, &mut row[rx..rx + len]);
                            stats.pixels_evaluated += len as u64;
                            let clear = if len >= 64 {
                                u64::MAX
                            } else {
                                ((1u64 << len) - 1) << rx
                            };
                            rem &= !clear;
                        }
                    }
                }
            }
            TileState::PartialAlpha => {
                stats.tiles_partial_alpha = 1;
                let sidx = tag.slab_index();
                let mut alpha_f32 = [0.0f32; 64];

                for ly in 0..vh_us {
                    let gy = y0 + ly as u32;
                    let off = ly * row_stride_px + x_buf_offset;
                    let row = &mut pixels[off..off + vw_us];

                    let (all_zero, all_max) = match mask.alpha_slab() {
                        AlphaSlab::U8(slab) => {
                            let src = &slab[sidx][ly * 64..ly * 64 + vw_us];
                            let mut az = true;
                            let mut am = true;
                            for (i, &a) in src.iter().enumerate() {
                                if a != 0 {
                                    az = false;
                                }
                                if a != u8::MAX {
                                    am = false;
                                }
                                alpha_f32[i] = f32::from(a) * (1.0 / 255.0);
                            }
                            (az, am)
                        }
                        AlphaSlab::U16(slab) => {
                            let src = &slab[sidx][ly * 64..ly * 64 + vw_us];
                            let mut az = true;
                            let mut am = true;
                            for (i, &a) in src.iter().enumerate() {
                                if a != 0 {
                                    az = false;
                                }
                                if a != u16::MAX {
                                    am = false;
                                }
                                alpha_f32[i] = f32::from(a) * (1.0 / 65535.0);
                            }
                            (az, am)
                        }
                    };

                    if all_zero {
                        stats.partial_alpha_zero_rows += 1;
                    } else if all_max {
                        stats.partial_alpha_full_rows += 1;
                        eval_full_row_chunked(chain, gy, x0, row);
                        stats.pixels_evaluated += vw as u64;
                    } else {
                        stats.partial_alpha_fringe_rows += 1;
                        chain.eval_span_masked_alpha(gy, x0, row, &alpha_f32[..vw_us]);
                        stats.pixels_evaluated += vw as u64;
                    }
                }
            }
        }
        stats
    }

    /// Execute a safe Rust span closure (`zero mini-DSL`) across active tiles using
    /// the same 4-path sparse tile kernel culling and exact-endpoint `PartialAlpha` FMA blending.
    pub fn execute_span_fn_f32<F, E>(
        &self,
        view: &mut ImageViewF32Mut<'_>,
        mask: &Mask,
        span_fn: &F,
        executor: &E,
    ) -> ImgResult<ExecutionStats>
    where
        F: Fn(SpanCtx, &mut [[f32; 4]]) + Send + Sync,
        E: TileExecutor + ?Sized,
    {
        if (view.width, view.height) != mask.dims() {
            return Err(ImgError::malformed(
                format!(
                    "image view dims ({}x{}) do not match mask dims ({}x{})",
                    view.width,
                    view.height,
                    mask.width(),
                    mask.height()
                ),
                None,
            ));
        }
        let (cols, rows) = mask.grid_dims();
        let total_tiles = (cols as usize) * (rows as usize);
        if mask.is_empty() {
            return Ok(ExecutionStats {
                tiles_empty_skipped: total_tiles,
                ..ExecutionStats::default()
            });
        }

        let band_stride = (view.width as usize) * (MASK_TILE_EDGE as usize);
        let mut bands: Vec<&mut [[f32; 4]]> = view.pixels.chunks_mut(band_stride).collect();
        let mut band_stats = vec![ExecutionStats::default(); bands.len()];
        let mut paired: Vec<(&mut [[f32; 4]], &mut ExecutionStats)> = bands
            .iter_mut()
            .map(|b| &mut **b)
            .zip(band_stats.iter_mut())
            .collect();

        let width = view.width as usize;
        executor.for_each_mut_band(&mut paired, &|ty_idx, (band_pixels, stats)| {
            let ty = ty_idx as u32;
            let mut orig_buf = [[0.0f32; 4]; 64];
            let mut alpha_buf = [0.0f32; 64];

            for tx in 0..cols {
                let tag = mask.tile_tag(tx, ty);
                let (vw, vh) = mask.tile_valid_dims(tx, ty);
                let vw_us = vw as usize;
                let vh_us = vh as usize;
                let x0 = tx * MASK_TILE_EDGE;
                let y0 = ty * MASK_TILE_EDGE;

                match tag.state() {
                    TileState::Empty => {
                        stats.tiles_empty_skipped += 1;
                    }
                    TileState::Full => {
                        stats.tiles_full += 1;
                        for ly in 0..vh_us {
                            let gy = y0 + ly as u32;
                            let off = ly * width + (x0 as usize);
                            span_fn(
                                SpanCtx {
                                    y: gy,
                                    x_start: x0,
                                    len: vw,
                                    tile_tx: tx,
                                    tile_ty: ty,
                                },
                                &mut band_pixels[off..off + vw_us],
                            );
                            stats.pixels_evaluated += vw as u64;
                        }
                    }
                    TileState::PartialBinary => {
                        stats.tiles_partial_binary += 1;
                        let bin = &mask.binary_slab()[tag.slab_index()];
                        let row_mask = row_valid_mask(vw);
                        for ly in 0..vh_us {
                            let gy = y0 + ly as u32;
                            let mut rem = bin.rows[ly] & row_mask;
                            if rem == 0 {
                                continue;
                            }
                            stats.partial_binary_coherent_rows += 1;
                            let off = ly * width + (x0 as usize);
                            let row = &mut band_pixels[off..off + vw_us];
                            while rem != 0 {
                                let rx = rem.trailing_zeros() as usize;
                                let len = (rem >> rx).trailing_ones() as usize;
                                span_fn(
                                    SpanCtx {
                                        y: gy,
                                        x_start: x0 + rx as u32,
                                        len: len as u32,
                                        tile_tx: tx,
                                        tile_ty: ty,
                                    },
                                    &mut row[rx..rx + len],
                                );
                                stats.pixels_evaluated += len as u64;
                                let clear = if len >= 64 {
                                    u64::MAX
                                } else {
                                    ((1u64 << len) - 1) << rx
                                };
                                rem &= !clear;
                            }
                        }
                    }
                    TileState::PartialAlpha => {
                        stats.tiles_partial_alpha += 1;
                        let sidx = tag.slab_index();
                        for ly in 0..vh_us {
                            let gy = y0 + ly as u32;
                            let off = ly * width + (x0 as usize);
                            let row = &mut band_pixels[off..off + vw_us];
                            let (az, am) = match mask.alpha_slab() {
                                AlphaSlab::U8(slab) => {
                                    let src = &slab[sidx][ly * 64..ly * 64 + vw_us];
                                    let mut z = true;
                                    let mut m = true;
                                    for (i, &a) in src.iter().enumerate() {
                                        if a != 0 {
                                            z = false;
                                        }
                                        if a != u8::MAX {
                                            m = false;
                                        }
                                        alpha_buf[i] = f32::from(a) * (1.0 / 255.0);
                                    }
                                    (z, m)
                                }
                                AlphaSlab::U16(slab) => {
                                    let src = &slab[sidx][ly * 64..ly * 64 + vw_us];
                                    let mut z = true;
                                    let mut m = true;
                                    for (i, &a) in src.iter().enumerate() {
                                        if a != 0 {
                                            z = false;
                                        }
                                        if a != u16::MAX {
                                            m = false;
                                        }
                                        alpha_buf[i] = f32::from(a) * (1.0 / 65535.0);
                                    }
                                    (z, m)
                                }
                            };
                            if az {
                                stats.partial_alpha_zero_rows += 1;
                                continue;
                            }
                            if am {
                                stats.partial_alpha_full_rows += 1;
                                span_fn(
                                    SpanCtx {
                                        y: gy,
                                        x_start: x0,
                                        len: vw,
                                        tile_tx: tx,
                                        tile_ty: ty,
                                    },
                                    row,
                                );
                                stats.pixels_evaluated += vw as u64;
                                continue;
                            }
                            stats.partial_alpha_fringe_rows += 1;
                            orig_buf[..vw_us].copy_from_slice(row);
                            span_fn(
                                SpanCtx {
                                    y: gy,
                                    x_start: x0,
                                    len: vw,
                                    tile_tx: tx,
                                    tile_ty: ty,
                                },
                                row,
                            );
                            for i in 0..vw_us {
                                let a = alpha_buf[i];
                                if a <= 0.0 {
                                    row[i] = orig_buf[i];
                                } else if a < 1.0 {
                                    for c in 0..4 {
                                        row[i][c] =
                                            a.mul_add(row[i][c] - orig_buf[i][c], orig_buf[i][c]);
                                    }
                                }
                            }
                            stats.pixels_evaluated += vw as u64;
                        }
                    }
                }
            }
        });

        let mut total = ExecutionStats::default();
        for st in &band_stats {
            total.merge(st);
        }
        Ok(total)
    }

    /// Execute a single validated [`Op`] over `view` masked by `mask`, delegating per-pixel
    /// semantics to `libimg-ops` without intermediate compilation overhead.
    pub fn execute_op_f32<E: TileExecutor + ?Sized>(
        &self,
        view: &mut ImageViewF32Mut<'_>,
        mask: &Mask,
        op: &Op,
        executor: &E,
    ) -> ImgResult<ExecutionStats> {
        op.validate()?;
        self.execute_span_fn_f32(
            view,
            mask,
            &|ctx, span| op.eval_span_inplace(ctx.y, ctx.x_start, span),
            executor,
        )
    }

    /// Execute a [`SpatialOp`] over `src` via `libimg-ops`.
    pub fn execute_spatial_op_f32(
        &self,
        src: &ImageViewF32<'_>,
        op: &SpatialOp,
    ) -> ImgResult<(u32, u32, Vec<[f32; 4]>)> {
        op.apply_rgba_f32(src.width, src.height, src.pixels)
    }

    /// Execute masked premultiplied [`PorterDuff`] compositing (`src` onto `dst`) across active
    /// sparse mask tiles using the supplied [`TileExecutor`].
    pub fn execute_porter_duff_f32<E: TileExecutor + ?Sized>(
        &self,
        dst: &mut ImageViewF32Mut<'_>,
        src: &ImageViewF32<'_>,
        mask: &Mask,
        mode: PorterDuff,
        executor: &E,
    ) -> ImgResult<ExecutionStats> {
        if (src.width, src.height) != (dst.width, dst.height) {
            return Err(ImgError::malformed(
                format!(
                    "compose src dims ({}x{}) do not match dst dims ({}x{})",
                    src.width, src.height, dst.width, dst.height
                ),
                None,
            ));
        }
        let width = dst.width as usize;
        self.execute_span_fn_f32(
            dst,
            mask,
            &|ctx, span| {
                let base = (ctx.y as usize) * width + (ctx.x_start as usize);
                let src_span = &src.pixels[base..base + span.len()];
                for (d, &s) in span.iter_mut().zip(src_span.iter()) {
                    *d = mode.compose_pixel(s, *d);
                }
            },
            executor,
        )
    }
}

/// Unmasked autovectorizable SIMD-friendly row loop in 16-pixel / 8-pixel chunks.
#[inline]
fn eval_full_row_chunked(chain: &CompiledOpChain, y: u32, x0: u32, row: &mut [[f32; 4]]) {
    chain.eval_span_inplace(y, x0, row);
}

/// Branchless vector select path for high-transition dithered `PartialBinary` rows.
/// Evaluates `CompiledOpChain` in 8-pixel register chunks and blends bit-identically with `word`.
#[inline]
fn eval_binary_row_branchless(
    chain: &CompiledOpChain,
    y: u32,
    x0: u32,
    word: u64,
    row: &mut [[f32; 4]],
) {
    let mut scratch = [[0.0f32; 4]; 64];
    let len = row.len();
    scratch[..len].copy_from_slice(row);
    chain.eval_span_inplace(y, x0, &mut scratch[..len]);
    for (lx, (dst, &cand)) in row.iter_mut().zip(scratch[..len].iter()).enumerate() {
        let active = ((word >> lx) & 1) != 0;
        let orig = *dst;
        *dst = [
            if active { cand[0] } else { orig[0] },
            if active { cand[1] } else { orig[1] },
            if active { cand[2] } else { orig[2] },
            if active { cand[3] } else { orig[3] },
        ];
    }
}
