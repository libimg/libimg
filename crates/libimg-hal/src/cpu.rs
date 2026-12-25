use libimg_core::{ImgError, ImgResult};
use libimg_ir::mask::row_valid_mask;
#[cfg(feature = "simd")]
use libimg_ir::opchain::CompiledStage;
use libimg_ir::{
    AlphaSlab, CompiledOpChain, ImageViewF32, ImageViewF32Mut, MASK_TILE_EDGE, Mask, SpanCtx,
    TileState,
};
use libimg_ops::{BorderMode, Op, PorterDuff, SpatialOp, spatial::gaussian_kernel_1d};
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
///
/// By default ([`CpuBackend::new`] / [`CpuBackend::new_safe`]), execution stays strictly on the
/// `#![forbid(unsafe_code)]` portable path even when `libimg-hal/simd` is compiled in. Call
/// [`CpuBackend::new_simd`] or [`CpuBackend::with_simd_enabled`] to opt into the isolated
/// `libimg-simd` kernels (`UnsafeTier::IsolatedSimdAsm`).
#[derive(Debug, Clone, Copy)]
pub struct CpuBackend {
    pub capabilities: CpuCapabilities,
    pub config: TileKernelConfig,
    simd_enabled: bool,
}

impl Default for CpuBackend {
    fn default() -> Self {
        Self::new_safe()
    }
}

impl CpuBackend {
    /// Construct a default portable safe [`CpuBackend`] (equivalent to [`Self::new_safe`]).
    pub fn new() -> Self {
        Self::new_safe()
    }

    /// Construct a [`CpuBackend`] pinned to the portable `#![forbid(unsafe_code)]` path,
    /// keeping `libimg-safe` strictly separable from `libimg-native-simd` in the same binary.
    pub fn new_safe() -> Self {
        Self {
            capabilities: CpuCapabilities::detect(),
            config: TileKernelConfig::default(),
            simd_enabled: false,
        }
    }

    /// Construct a [`CpuBackend`] that dispatches hot pixel, mask, and separable stencil kernels
    /// through `libimg-simd` when compiled with the `simd` feature (falls back cleanly to the
    /// portable safe path when compiled without `simd`).
    pub fn new_simd() -> Self {
        Self {
            capabilities: CpuCapabilities::detect(),
            config: TileKernelConfig::default(),
            simd_enabled: Self::simd_compiled(),
        }
    }

    pub const fn with_config(capabilities: CpuCapabilities, config: TileKernelConfig) -> Self {
        Self {
            capabilities,
            config,
            simd_enabled: false,
        }
    }

    /// Return `self` with isolated `libimg-simd` dispatch enabled or disabled (clamped to `false`
    /// when `libimg-hal` is compiled without the `simd` feature).
    #[must_use]
    #[inline]
    pub const fn with_simd_enabled(mut self, enabled: bool) -> Self {
        self.simd_enabled = enabled && Self::simd_compiled();
        self
    }

    /// Toggle isolated `libimg-simd` dispatch in place (clamped to `false` when `libimg-hal` is
    /// compiled without the `simd` feature).
    #[inline]
    pub fn set_simd_enabled(&mut self, enabled: bool) {
        self.simd_enabled = enabled && Self::simd_compiled();
    }

    /// Returns `true` when this backend instance will dispatch to isolated `libimg-simd` kernels.
    #[inline]
    pub const fn simd_enabled(&self) -> bool {
        self.simd_enabled
    }

    /// Returns `true` when `libimg-hal` was compiled with the `simd` Cargo feature.
    #[inline]
    pub const fn simd_compiled() -> bool {
        cfg!(feature = "simd")
    }

    /// Convert packed RGBA `u8` bytes (`4 * n`) into normalized `[0.0, 1.0]` RGBA `f32` pixels.
    #[inline]
    pub fn rgba_u8_to_f32(&self, src: &[u8], dst: &mut [[f32; 4]]) {
        #[cfg(feature = "simd")]
        if self.simd_enabled {
            libimg_simd::rgba_u8_to_f32(src, dst);
            return;
        }
        let n = dst.len().min(src.len() / 4);
        for (px, out) in src[..n * 4].chunks_exact(4).zip(dst[..n].iter_mut()) {
            *out = [
                f32::from(px[0]) / 255.0,
                f32::from(px[1]) / 255.0,
                f32::from(px[2]) / 255.0,
                f32::from(px[3]) / 255.0,
            ];
        }
    }

    /// Expand packed RGB `u8` bytes (`3 * n`) into normalized `[0.0, 1.0]` RGBA `f32` pixels
    /// with opaque alpha `1.0`.
    #[inline]
    pub fn rgb_u8_to_rgba_f32(&self, src: &[u8], dst: &mut [[f32; 4]]) {
        #[cfg(feature = "simd")]
        if self.simd_enabled {
            libimg_simd::rgb_u8_to_rgba_f32(src, dst);
            return;
        }
        let n = dst.len().min(src.len() / 3);
        for (px, out) in src[..n * 3].chunks_exact(3).zip(dst[..n].iter_mut()) {
            *out = [
                f32::from(px[0]) / 255.0,
                f32::from(px[1]) / 255.0,
                f32::from(px[2]) / 255.0,
                1.0,
            ];
        }
    }

    /// Quantize normalized RGBA `f32` pixels into packed RGBA `u8` bytes (`4 * n`), clamping to
    /// `[0.0, 1.0]` (`NaN -> 0`) and rounding ties away from zero.
    #[inline]
    pub fn rgba_f32_to_u8(&self, src: &[[f32; 4]], dst: &mut [u8]) {
        #[cfg(feature = "simd")]
        if self.simd_enabled {
            libimg_simd::rgba_f32_to_u8(src, dst);
            return;
        }
        let n = src.len().min(dst.len() / 4);
        for (px, out) in src[..n].iter().zip(dst[..n * 4].chunks_exact_mut(4)) {
            out[0] = (px[0].clamp(0.0, 1.0) * 255.0).round() as u8;
            out[1] = (px[1].clamp(0.0, 1.0) * 255.0).round() as u8;
            out[2] = (px[2].clamp(0.0, 1.0) * 255.0).round() as u8;
            out[3] = (px[3].clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    }

    /// Quantize normalized RGBA `f32` pixels into packed RGB `u8` bytes (`3 * n`, dropping alpha),
    /// clamping to `[0.0, 1.0]` (`NaN -> 0`) and rounding ties away from zero.
    #[inline]
    pub fn rgba_f32_to_rgb_u8(&self, src: &[[f32; 4]], dst: &mut [u8]) {
        #[cfg(feature = "simd")]
        if self.simd_enabled {
            libimg_simd::rgba_f32_to_rgb_u8(src, dst);
            return;
        }
        let n = src.len().min(dst.len() / 3);
        for (px, out) in src[..n].iter().zip(dst[..n * 3].chunks_exact_mut(3)) {
            out[0] = (px[0].clamp(0.0, 1.0) * 255.0).round() as u8;
            out[1] = (px[1].clamp(0.0, 1.0) * 255.0).round() as u8;
            out[2] = (px[2].clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    }

    /// Evaluate a compiled [`CompiledOpChain`] in place across an unmasked RGBA `f32` span,
    /// dispatching affine/matrix stages to `libimg-simd` when [`Self::simd_enabled`] is active.
    #[inline]
    pub fn eval_opchain_span_inplace(
        &self,
        chain: &CompiledOpChain,
        y: u32,
        x_start: u32,
        row: &mut [[f32; 4]],
    ) {
        #[cfg(feature = "simd")]
        if self.simd_enabled {
            eval_opchain_span_simd(chain, y, x_start, row);
            return;
        }
        chain.eval_span_inplace(y, x_start, row);
    }

    /// Apply clamped-border horizontal 1D convolution across an RGBA `f32` row, dispatching to
    /// `libimg-simd` when [`Self::simd_enabled`] is active.
    #[inline]
    pub fn convolve_h_rgba_f32(
        &self,
        src_row: &[[f32; 4]],
        dst_row: &mut [[f32; 4]],
        kernel: &[f32],
    ) {
        #[cfg(feature = "simd")]
        if self.simd_enabled {
            libimg_simd::convolve_h_rgba_f32(src_row, dst_row, kernel);
            return;
        }
        convolve_h_rgba_f32_safe(src_row, dst_row, kernel);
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
        let coord_dependent = chain.has_coord_dependent_stage();
        executor.for_each_mut_band(&mut paired, &|ty_idx, (band_pixels, stats)| {
            let ty = ty_idx as u32;
            let row_stride = width as usize;
            #[cfg(feature = "simd")]
            if self.simd_enabled
                && (0..cols).all(|tx| mask.tile_tag(tx, ty).state() == TileState::Full)
            {
                let y0 = ty * MASK_TILE_EDGE;
                if coord_dependent {
                    for (ly, row) in band_pixels.chunks_exact_mut(row_stride).enumerate() {
                        eval_opchain_span_simd(chain, y0 + (ly as u32), 0, row);
                    }
                } else {
                    eval_opchain_span_simd(chain, y0, 0, band_pixels);
                }
                stats.tiles_full += cols as usize;
                stats.pixels_evaluated += band_pixels.len() as u64;
                return;
            }
            let _ = coord_dependent;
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
                    self.eval_opchain_span_inplace(chain, gy, x0, row);
                    stats.pixels_evaluated += vw as u64;
                }
            }
            TileState::PartialBinary => {
                stats.tiles_partial_binary = 1;
                let bin = &mask.binary_slab()[tag.slab_index()];
                let row_mask = row_valid_mask(vw);

                for (ly, &bin_row) in bin.rows.iter().enumerate().take(vh_us) {
                    let gy = y0 + ly as u32;
                    let word = bin_row & row_mask;
                    if word == 0 {
                        continue;
                    }
                    let off = ly * row_stride_px + x_buf_offset;
                    let row = &mut pixels[off..off + vw_us];

                    if word == row_mask {
                        stats.partial_binary_coherent_rows += 1;
                        self.eval_opchain_span_inplace(chain, gy, x0, row);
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
                        eval_binary_row_branchless(self, chain, gy, x0, word, row);
                        stats.pixels_evaluated += vw as u64;
                    } else {
                        stats.partial_binary_coherent_rows += 1;
                        let mut rem = word;
                        while rem != 0 {
                            let rx = rem.trailing_zeros() as usize;
                            let len = (rem >> rx).trailing_ones() as usize;
                            self.eval_opchain_span_inplace(
                                chain,
                                gy,
                                x0 + rx as u32,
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
            }
            TileState::PartialAlpha => {
                stats.tiles_partial_alpha = 1;
                let sidx = tag.slab_index();
                let mut alpha_f32 = [0.0f32; 64];
                #[cfg(feature = "simd")]
                let mut fringe_scratch = [[0.0f32; 4]; 64];

                for ly in 0..vh_us {
                    let gy = y0 + ly as u32;
                    let off = ly * row_stride_px + x_buf_offset;
                    let row = &mut pixels[off..off + vw_us];

                    let (all_zero, all_max) = match mask.alpha_slab() {
                        AlphaSlab::U8(slab) => {
                            let src = &slab[sidx][ly * 64..ly * 64 + vw_us];
                            self.scan_alpha_u8(src, &mut alpha_f32[..vw_us])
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
                        self.eval_opchain_span_inplace(chain, gy, x0, row);
                        stats.pixels_evaluated += vw as u64;
                    } else {
                        stats.partial_alpha_fringe_rows += 1;
                        #[cfg(feature = "simd")]
                        if self.simd_enabled {
                            if !chain.is_identity() {
                                fringe_scratch[..vw_us].copy_from_slice(row);
                                eval_opchain_span_simd(chain, gy, x0, &mut fringe_scratch[..vw_us]);
                                libimg_simd::masked_lerp_rgba_f32(
                                    row,
                                    &fringe_scratch[..vw_us],
                                    &alpha_f32[..vw_us],
                                );
                            }
                        } else {
                            chain.eval_span_masked_alpha(gy, x0, row, &alpha_f32[..vw_us]);
                        }
                        #[cfg(not(feature = "simd"))]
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
                        for (ly, &bin_row) in bin.rows.iter().enumerate().take(vh_us) {
                            let gy = y0 + ly as u32;
                            let mut rem = bin_row & row_mask;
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
                                    self.scan_alpha_u8(src, &mut alpha_buf[..vw_us])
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
                            #[cfg(feature = "simd")]
                            if self.simd_enabled {
                                orig_buf[..vw_us].copy_from_slice(row);
                                span_fn(
                                    SpanCtx {
                                        y: gy,
                                        x_start: x0,
                                        len: vw,
                                        tile_tx: tx,
                                        tile_ty: ty,
                                    },
                                    &mut orig_buf[..vw_us],
                                );
                                libimg_simd::masked_lerp_rgba_f32(
                                    row,
                                    &orig_buf[..vw_us],
                                    &alpha_buf[..vw_us],
                                );
                                stats.pixels_evaluated += vw as u64;
                                continue;
                            }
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
    /// semantics to `libimg-ops` (or `libimg-simd` when [`Self::simd_enabled`] is active).
    pub fn execute_op_f32<E: TileExecutor + ?Sized>(
        &self,
        view: &mut ImageViewF32Mut<'_>,
        mask: &Mask,
        op: &Op,
        executor: &E,
    ) -> ImgResult<ExecutionStats> {
        op.validate()?;
        #[cfg(feature = "simd")]
        if self.simd_enabled {
            return self.execute_span_fn_f32(
                view,
                mask,
                &|ctx, span| eval_single_op_span_simd(op, ctx.y, ctx.x_start, span),
                executor,
            );
        }
        self.execute_span_fn_f32(
            view,
            mask,
            &|ctx, span| op.eval_span_inplace(ctx.y, ctx.x_start, span),
            executor,
        )
    }

    /// Evaluate `chain` over a contiguous pixel span with per-pixel `alpha` blending
    /// (`alpha == 0.0` leaves `row` bit-exact, `alpha == 1.0` copies evaluated pixel bit-exact),
    /// honoring [`Self::simd_enabled`].
    #[inline]
    pub fn eval_opchain_span_masked_alpha(
        &self,
        chain: &CompiledOpChain,
        y: u32,
        x_start: u32,
        row: &mut [[f32; 4]],
        alpha: &[f32],
    ) {
        #[cfg(feature = "simd")]
        if self.simd_enabled {
            let n = row.len().min(alpha.len());
            if n == 0 || chain.is_identity() {
                return;
            }
            let mut scratch = [[0.0f32; 4]; 64];
            let mut off = 0usize;
            while off < n {
                let len = (n - off).min(scratch.len());
                scratch[..len].copy_from_slice(&row[off..off + len]);
                eval_opchain_span_simd(
                    chain,
                    y,
                    x_start.saturating_add(off as u32),
                    &mut scratch[..len],
                );
                libimg_simd::masked_lerp_rgba_f32(
                    &mut row[off..off + len],
                    &scratch[..len],
                    &alpha[off..off + len],
                );
                off += len;
            }
            return;
        }
        chain.eval_span_masked_alpha(y, x_start, row, alpha);
    }

    /// Execute a [`SpatialOp`] over `src` via `libimg-ops` (or isolated `libimg-simd` stencil
    /// kernels when [`Self::simd_enabled`] is active).
    pub fn execute_spatial_op_f32(
        &self,
        src: &ImageViewF32<'_>,
        op: &SpatialOp,
    ) -> ImgResult<(u32, u32, Vec<[f32; 4]>)> {
        self.execute_spatial_op_f32_with(src, op, &crate::exec::SequentialExecutor::new())
    }

    /// Execute a [`SpatialOp`] over `src` using the supplied [`TileExecutor`].
    ///
    /// When [`Self::simd_enabled`] is active, clamped `SeparableGaussian` and `BoxBlur` dispatch
    /// row kernels through `libimg-simd` and parallelize across `64`-row horizontal bands when
    /// `executor.max_workers() > 1` and `src.height > 64`. On the safe path (and for other
    /// spatial ops or border modes), `executor` is unused and execution runs sequentially via
    /// [`SpatialOp::apply_rgba_f32`].
    pub fn execute_spatial_op_f32_with<E: TileExecutor + ?Sized>(
        &self,
        src: &ImageViewF32<'_>,
        op: &SpatialOp,
        executor: &E,
    ) -> ImgResult<(u32, u32, Vec<[f32; 4]>)> {
        #[cfg(feature = "simd")]
        if self.simd_enabled
            && let Some(res) = try_execute_spatial_op_simd(src, op, executor)?
        {
            return Ok(res);
        }
        let _ = executor;
        op.apply_rgba_f32(src.width, src.height, src.pixels)
    }

    /// Return the transient scratch working-set bytes allocated inside
    /// [`Self::execute_spatial_op_f32_with`] (in addition to `src` and the returned `dst` buffer)
    /// for budget validation prior to allocation.
    pub fn spatial_op_scratch_bytes(
        &self,
        src_width: u32,
        src_height: u32,
        op: &SpatialOp,
        max_workers: usize,
    ) -> ImgResult<u64> {
        op.validate()?;
        let _ = op.output_dims(src_width, src_height)?;
        let (taps, border): (u64, BorderMode) = match *op {
            SpatialOp::BoxBlur { radius, border } => {
                if radius == 0 {
                    return Ok(0);
                }
                (u64::from(radius) * 2 + 1, border)
            }
            SpatialOp::SeparableGaussian { sigma, border } => {
                if sigma == 0.0 {
                    return Ok(0);
                }
                let len = gaussian_kernel_1d(sigma).len() as u64;
                if len <= 1 {
                    return Ok(0);
                }
                (len, border)
            }
            _ => return Ok(0),
        };
        let row_bytes = u64::from(src_width)
            .checked_mul(16)
            .ok_or_else(|| ImgError::overflow("spatial_op_scratch_row_bytes", None, None))?;
        let sh = u64::from(src_height);
        if border == BorderMode::Clamp {
            let ring_rows = taps.min(sh);
            let per_worker = ring_rows
                .checked_mul(row_bytes)
                .ok_or_else(|| ImgError::overflow("spatial_op_scratch_ring_bytes", None, None))?;
            let active_workers =
                if self.simd_enabled && max_workers > 1 && src_height > MASK_TILE_EDGE {
                    let band_count = src_height.div_ceil(MASK_TILE_EDGE) as usize;
                    u64::try_from(max_workers.min(band_count)).unwrap_or(u64::MAX)
                } else {
                    1
                };
            per_worker
                .checked_mul(active_workers)
                .ok_or_else(|| ImgError::overflow("spatial_op_scratch_total_bytes", None, None))
        } else {
            sh.checked_mul(row_bytes)
                .ok_or_else(|| ImgError::overflow("spatial_op_scratch_tmp_bytes", None, None))
        }
    }

    #[inline]
    fn scan_alpha_u8(&self, src: &[u8], dst: &mut [f32]) -> (bool, bool) {
        #[cfg(feature = "simd")]
        if self.simd_enabled {
            return libimg_simd::alpha_u8_to_f32_scan(src, dst);
        }
        let n = src.len().min(dst.len());
        let mut az = true;
        let mut am = true;
        for (i, &a) in src[..n].iter().enumerate() {
            if a != 0 {
                az = false;
            }
            if a != u8::MAX {
                am = false;
            }
            dst[i] = f32::from(a) * (1.0 / 255.0);
        }
        (az, am)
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

/// Safe portable horizontal clamped-border 1D convolution fallback for [`CpuBackend::convolve_h_rgba_f32`].
fn convolve_h_rgba_f32_safe(src_row: &[[f32; 4]], dst_row: &mut [[f32; 4]], kernel: &[f32]) {
    let n = src_row.len().min(dst_row.len());
    if n == 0 {
        return;
    }
    if kernel.is_empty() {
        dst_row[..n].fill([0.0; 4]);
        return;
    }
    let radius = (kernel.len() / 2) as isize;
    let max_x = (src_row.len() - 1) as isize;
    for (x, out) in dst_row[..n].iter_mut().enumerate() {
        let mut acc = [0.0f32; 4];
        let xi = x as isize;
        for (ki, &w) in kernel.iter().enumerate() {
            let sx = (xi + (ki as isize) - radius).clamp(0, max_x) as usize;
            let px = src_row[sx];
            acc[0] += px[0] * w;
            acc[1] += px[1] * w;
            acc[2] += px[2] * w;
            acc[3] += px[3] * w;
        }
        *out = acc;
    }
}

/// Branchless vector select path for high-transition dithered `PartialBinary` rows.
/// Evaluates `CompiledOpChain` in scratch storage and blends bit-identically with `word`.
#[inline]
fn eval_binary_row_branchless(
    backend: &CpuBackend,
    chain: &CompiledOpChain,
    y: u32,
    x0: u32,
    word: u64,
    row: &mut [[f32; 4]],
) {
    let mut scratch = [[0.0f32; 4]; 64];
    let len = row.len();
    scratch[..len].copy_from_slice(row);
    backend.eval_opchain_span_inplace(chain, y, x0, &mut scratch[..len]);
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

#[cfg(feature = "simd")]
#[inline]
fn pure_rgb_3x3(matrix: &[[f32; 4]; 4], bias: &[f32; 4]) -> Option<[[f32; 3]; 3]> {
    if *bias == [0.0; 4]
        && matrix[0][3] == 0.0
        && matrix[1][3] == 0.0
        && matrix[2][3] == 0.0
        && matrix[3] == [0.0, 0.0, 0.0, 1.0]
    {
        Some([
            [matrix[0][0], matrix[0][1], matrix[0][2]],
            [matrix[1][0], matrix[1][1], matrix[1][2]],
            [matrix[2][0], matrix[2][1], matrix[2][2]],
        ])
    } else {
        None
    }
}

/// L1-resident chunk size (`1024` RGBA `f32` pixels = `16 KiB`) for multi-stage SIMD opchain
/// evaluation so intermediate stages stay in L1D on wide bands (e.g. `64 * width` streaming rows).
#[cfg(feature = "simd")]
const SIMD_OPCHAIN_CHUNK_PX: usize = 1024;

#[cfg(feature = "simd")]
#[inline]
fn eval_opchain_span_simd(chain: &CompiledOpChain, y: u32, x_start: u32, row: &mut [[f32; 4]]) {
    let stages = chain.stages();
    if row.is_empty() || stages.is_empty() {
        return;
    }
    let eval_chunk = |cx: u32, chunk: &mut [[f32; 4]]| {
        for (idx, stage) in stages.iter().enumerate() {
            match stage {
                CompiledStage::DiagFma { mul, add } => {
                    libimg_simd::gain_bias_rgba_f32(chunk, *mul, *add);
                }
                CompiledStage::Affine4x4 { matrix, bias } => {
                    if let Some(m3) = pure_rgb_3x3(matrix, bias) {
                        libimg_simd::color_matrix_3x3_rgba_f32(chunk, m3);
                    } else {
                        libimg_simd::affine_4x4_rgba_f32(chunk, *matrix, *bias);
                    }
                }
                _ => chain.eval_stage_span_inplace(idx, y, cx, chunk),
            }
        }
    };
    if stages.len() > 1 && row.len() > SIMD_OPCHAIN_CHUNK_PX {
        for (ci, chunk) in row.chunks_mut(SIMD_OPCHAIN_CHUNK_PX).enumerate() {
            let off = u32::try_from(ci * SIMD_OPCHAIN_CHUNK_PX).unwrap_or(u32::MAX);
            eval_chunk(x_start.saturating_add(off), chunk);
        }
    } else {
        eval_chunk(x_start, row);
    }
}

#[cfg(feature = "simd")]
#[inline]
fn eval_single_op_span_simd(op: &Op, y: u32, x_start: u32, span: &mut [[f32; 4]]) {
    match op {
        Op::Add { value } => libimg_simd::gain_bias_rgba_f32(span, [1.0; 4], *value),
        Op::Mul { value } => libimg_simd::gain_bias_rgba_f32(span, *value, [-0.0; 4]),
        Op::Fma { mul, add } => libimg_simd::gain_bias_rgba_f32(span, *mul, *add),
        Op::Exposure { ev } => {
            let s = 2.0f32.powf(*ev);
            // `-0.0` alpha bias preserves `-0.0` alpha sign under IEEE 754 `a * 1.0 + (-0.0)`.
            libimg_simd::gain_bias_rgba_f32(span, [s, s, s, 1.0], [0.0, 0.0, 0.0, -0.0]);
        }
        Op::WhiteBalance { scales } => {
            libimg_simd::gain_bias_rgba_f32(
                span,
                [scales[0], scales[1], scales[2], 1.0],
                [0.0, 0.0, 0.0, -0.0],
            );
        }
        Op::Invert => {
            libimg_simd::gain_bias_rgba_f32(span, [-1.0, -1.0, -1.0, 1.0], [1.0, 1.0, 1.0, -0.0]);
        }
        Op::ColorMatrix3x3 { matrix } => libimg_simd::color_matrix_3x3_rgba_f32(span, *matrix),
        Op::ColorMatrix4x4 { matrix } => {
            libimg_simd::affine_4x4_rgba_f32(span, *matrix, [0.0; 4]);
        }
        _ => op.eval_span_inplace(y, x_start, span),
    }
}

#[cfg(feature = "simd")]
type SpatialOutput = (u32, u32, Vec<[f32; 4]>);

#[cfg(feature = "simd")]
fn try_execute_spatial_op_simd<E: TileExecutor + ?Sized>(
    src: &ImageViewF32<'_>,
    op: &SpatialOp,
    executor: &E,
) -> ImgResult<Option<SpatialOutput>> {
    let kernel: Vec<f32> = match *op {
        SpatialOp::BoxBlur {
            radius,
            border: BorderMode::Clamp,
        } => {
            op.validate()?;
            let _ = op.output_dims(src.width, src.height)?;
            if radius == 0 {
                return Ok(Some((src.width, src.height, src.pixels.to_vec())));
            }
            let taps = (2 * radius + 1) as usize;
            vec![1.0 / (taps as f32); taps]
        }
        SpatialOp::SeparableGaussian {
            sigma,
            border: BorderMode::Clamp,
        } => {
            op.validate()?;
            let _ = op.output_dims(src.width, src.height)?;
            if sigma == 0.0 {
                return Ok(Some((src.width, src.height, src.pixels.to_vec())));
            }
            let k = gaussian_kernel_1d(sigma);
            if k.len() == 1 {
                return Ok(Some((src.width, src.height, src.pixels.to_vec())));
            }
            k
        }
        _ => return Ok(None),
    };

    let sw = src.width as usize;
    let sh = src.height as usize;
    let taps = kernel.len();
    // Clamped source rows for any output row span at most `min(taps, sh)` distinct rows, avoiding
    // slot collisions while preventing `taps * sw` amplification on ultra-wide strips (`sh < taps`).
    let ring_rows = taps.min(sh);
    let ring_len = ring_rows
        .checked_mul(sw)
        .ok_or_else(|| ImgError::overflow("separable_blur_ring", None, None))?;
    let radius = (taps / 2) as isize;
    let max_y = (sh - 1) as isize;
    let mut dst = vec![[0.0f32; 4]; sw * sh];

    let process_band = |y_start: usize, dst_band: &mut [[f32; 4]]| {
        let band_rows = dst_band.len() / sw;
        let mut ring = vec![[0.0f32; 4]; ring_len];
        let mut ring_row_y = vec![usize::MAX; ring_rows];
        let mut row_slots = vec![0usize; taps];

        for local_y in 0..band_rows {
            let y = (y_start + local_y) as isize;
            for (ki, slot_out) in row_slots.iter_mut().enumerate() {
                let sy = (y + (ki as isize) - radius).clamp(0, max_y) as usize;
                let slot = sy % ring_rows;
                if ring_row_y[slot] != sy {
                    libimg_simd::convolve_h_rgba_f32(
                        &src.pixels[sy * sw..(sy + 1) * sw],
                        &mut ring[slot * sw..(slot + 1) * sw],
                        &kernel,
                    );
                    ring_row_y[slot] = sy;
                }
                *slot_out = slot;
            }

            let dst_row = &mut dst_band[local_y * sw..(local_y + 1) * sw];
            // Stack array handles all Gaussian kernels (`radius <= 64`, `taps <= 129`) with zero
            // per-row heap allocation; falls back to `Vec` only for huge `BoxBlur` radii (`> 64`).
            if taps <= 129 {
                let mut stack_refs: [&[[f32; 4]]; 129] = [&[]; 129];
                for (r_out, &slot) in stack_refs[..taps].iter_mut().zip(row_slots.iter()) {
                    *r_out = &ring[slot * sw..(slot + 1) * sw];
                }
                libimg_simd::convolve_v_row_rgba_f32(&stack_refs[..taps], dst_row, &kernel);
            } else {
                let refs: Vec<&[[f32; 4]]> = row_slots
                    .iter()
                    .map(|&slot| &ring[slot * sw..(slot + 1) * sw])
                    .collect();
                libimg_simd::convolve_v_row_rgba_f32(&refs, dst_row, &kernel);
            }
        }
    };

    if executor.max_workers() > 1 && sh > (MASK_TILE_EDGE as usize) {
        let rows_per_band = MASK_TILE_EDGE as usize;
        let mut bands: Vec<&mut [[f32; 4]]> = dst.chunks_mut(rows_per_band * sw).collect();
        executor.for_each_mut_band(&mut bands, &|band_idx, band| {
            process_band(band_idx * rows_per_band, band);
        });
    } else {
        process_band(0, &mut dst);
    }

    Ok(Some((src.width, src.height, dst)))
}
