use libimg_core::{ImgError, ImgResult};
use libimg_ir::mask::row_valid_mask;
#[cfg(feature = "simd")]
use libimg_ir::opchain::CompiledStage;
use libimg_ir::{
    AlphaSlab, CompiledOpChain, ImageViewF32, ImageViewF32Mut, MASK_TILE_EDGE, Mask, SpanCtx,
    TileState,
};
use libimg_ops::{
    BorderMode, Op, PorterDuff, ResampleFilter, ResampleTable, SpatialOp,
    color::{linear_to_srgb_span_inplace, srgb_to_linear_span_inplace},
    spatial::{
        MAX_STACK_TAPS, convolve_h_row_safe, convolve_v_row_safe, crop_rgba_f32_in_place,
        gaussian_kernel_1d, resample_h_row_safe, resample_v_row_safe, resolve_border_coord,
    },
};
use serde::{Deserialize, Serialize};

use crate::exec::TileExecutor;
use crate::profile::{TargetCapabilities, TuningProfile};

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
                Self {
                    level: SimdLevel::WasmSimd128,
                    has_fma: false,
                    vector_lanes_f32: 4,
                }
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

impl TileKernelConfig {
    /// Derive a [`TileKernelConfig`] from a [`TuningProfile`].
    ///
    /// Wider-tile / larger-L1 profiles switch slightly earlier to branchless vector
    /// select on dithered `PartialBinary` rows while keeping standard `64`-edge
    /// profiles at the default cutoff of `8`.
    #[inline]
    pub const fn from_profile(profile: &TuningProfile) -> Self {
        let transition_cutoff = if profile.tile_edge >= 128 { 6 } else { 8 };
        Self {
            transition_cutoff,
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
    profile: TuningProfile,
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
            profile: TuningProfile::portable_default(),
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
            profile: TuningProfile::portable_default(),
            simd_enabled: Self::simd_compiled(),
        }
    }

    pub const fn with_config(capabilities: CpuCapabilities, config: TileKernelConfig) -> Self {
        Self {
            capabilities,
            config,
            profile: TuningProfile::portable_default(),
            simd_enabled: false,
        }
    }

    /// Construct a safe [`CpuBackend`] configured from probed [`TargetCapabilities`]
    /// (call [`Self::with_simd_enabled`] to opt into `libimg-simd` kernels).
    pub fn from_capabilities(caps: &TargetCapabilities) -> Self {
        let profile = TuningProfile::for_capabilities(caps);
        Self {
            capabilities: caps.cpu,
            config: TileKernelConfig::from_profile(&profile),
            profile,
            simd_enabled: false,
        }
    }

    /// Return the active [`TuningProfile`].
    #[inline]
    pub const fn tuning_profile(&self) -> &TuningProfile {
        &self.profile
    }

    /// Return `self` with a validated [`TuningProfile`] (and derived `l1_block_elems`
    /// chunking), leaving `self.config` and `self.simd_enabled` unchanged.
    pub fn with_tuning_profile(mut self, profile: TuningProfile) -> ImgResult<Self> {
        profile.validate()?;
        self.profile = profile;
        Ok(self)
    }

    /// Replace the active [`TuningProfile`] in place after validation.
    pub fn set_tuning_profile(&mut self, profile: TuningProfile) -> ImgResult<()> {
        profile.validate()?;
        self.profile = profile;
        Ok(())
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
        let (chunks, _) = src[..n * 4].as_chunks::<4>();
        for (px, out) in chunks.iter().zip(dst[..n].iter_mut()) {
            *out = [
                U8_TO_F32_LUT[px[0] as usize],
                U8_TO_F32_LUT[px[1] as usize],
                U8_TO_F32_LUT[px[2] as usize],
                U8_TO_F32_LUT[px[3] as usize],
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
        let (chunks, _) = src[..n * 3].as_chunks::<3>();
        for (px, out) in chunks.iter().zip(dst[..n].iter_mut()) {
            *out = [
                U8_TO_F32_LUT[px[0] as usize],
                U8_TO_F32_LUT[px[1] as usize],
                U8_TO_F32_LUT[px[2] as usize],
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
        let (chunks, _) = dst[..n * 4].as_chunks_mut::<4>();
        for (px, out) in src[..n].iter().zip(chunks.iter_mut()) {
            *out = [
                quantize_unorm8_fast(px[0]),
                quantize_unorm8_fast(px[1]),
                quantize_unorm8_fast(px[2]),
                quantize_unorm8_fast(px[3]),
            ];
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
        let (chunks, _) = dst[..n * 3].as_chunks_mut::<3>();
        for (px, out) in src[..n].iter().zip(chunks.iter_mut()) {
            *out = [
                quantize_unorm8_fast(px[0]),
                quantize_unorm8_fast(px[1]),
                quantize_unorm8_fast(px[2]),
            ];
        }
    }

    /// Evaluate a compiled [`CompiledOpChain`] in place across an unmasked RGBA `f32` span,
    /// dispatching affine/matrix and sRGB transfer stages to `libimg-simd` when
    /// [`Self::simd_enabled`] is active.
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
            eval_opchain_span_simd(chain, y, x_start, row, self.profile.l1_block_elems);
            return;
        }
        chain.eval_span_inplace(y, x_start, row);
    }

    /// Convert an RGBA `f32` span from IEC 61966-2-1 sRGB to linear light in place, preserving
    /// alpha verbatim and dispatching to `libimg-simd` when [`Self::simd_enabled`] is active.
    #[inline]
    pub fn srgb_to_linear_rgba_f32(&self, pixels: &mut [[f32; 4]]) {
        #[cfg(feature = "simd")]
        if self.simd_enabled {
            libimg_simd::srgb_to_linear_rgba_f32(pixels);
            return;
        }
        srgb_to_linear_span_inplace(pixels);
    }

    /// Convert an RGBA `f32` span from linear light to IEC 61966-2-1 sRGB in place, preserving
    /// alpha verbatim and dispatching to `libimg-simd` when [`Self::simd_enabled`] is active.
    #[inline]
    pub fn linear_to_srgb_rgba_f32(&self, pixels: &mut [[f32; 4]]) {
        #[cfg(feature = "simd")]
        if self.simd_enabled {
            libimg_simd::linear_to_srgb_rgba_f32(pixels);
            return;
        }
        linear_to_srgb_span_inplace(pixels);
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
        self.convolve_h_border_rgba_f32(src_row, dst_row, kernel, BorderMode::Clamp);
    }

    /// Apply border-aware horizontal 1D convolution across an RGBA `f32` row, dispatching to
    /// `libimg-simd` when [`Self::simd_enabled`] is active.
    #[inline]
    pub fn convolve_h_border_rgba_f32(
        &self,
        src_row: &[[f32; 4]],
        dst_row: &mut [[f32; 4]],
        kernel: &[f32],
        border: BorderMode,
    ) {
        #[cfg(feature = "simd")]
        if self.simd_enabled {
            libimg_simd::convolve_h_border_rgba_f32(
                src_row,
                dst_row,
                kernel,
                to_simd_border(border),
            );
            return;
        }
        convolve_h_row_safe(src_row, dst_row, kernel, border);
    }

    /// Apply vertical 1D convolution across `src_rows` into `dst_row`, dispatching to
    /// `libimg-simd` when [`Self::simd_enabled`] is active.
    #[inline]
    pub fn convolve_v_row_rgba_f32(
        &self,
        src_rows: &[&[[f32; 4]]],
        dst_row: &mut [[f32; 4]],
        kernel: &[f32],
    ) {
        #[cfg(feature = "simd")]
        if self.simd_enabled {
            libimg_simd::convolve_v_row_rgba_f32(src_rows, dst_row, kernel);
            return;
        }
        convolve_v_row_safe(src_rows, dst_row, kernel);
    }

    /// Horizontally resample an RGBA `f32` row using a precomputed [`ResampleTable`], dispatching
    /// to `libimg-simd` when [`Self::simd_enabled`] is active.
    #[inline]
    pub fn resample_h_rgba_f32(
        &self,
        src_row: &[[f32; 4]],
        dst_row: &mut [[f32; 4]],
        table: &ResampleTable,
    ) {
        #[cfg(feature = "simd")]
        if self.simd_enabled {
            libimg_simd::resample_h_rgba_f32(
                src_row,
                dst_row,
                &table.indices,
                &table.weights,
                table.taps_per_pixel,
            );
            return;
        }
        resample_h_row_safe(src_row, dst_row, table);
    }

    /// Vertically combine `src_rows` weighted by `weights` into `dst_row`, dispatching to
    /// `libimg-simd` when [`Self::simd_enabled`] is active.
    #[inline]
    pub fn resample_v_row_rgba_f32(
        &self,
        src_rows: &[&[[f32; 4]]],
        dst_row: &mut [[f32; 4]],
        weights: &[f32],
    ) {
        #[cfg(feature = "simd")]
        if self.simd_enabled {
            libimg_simd::resample_v_row_rgba_f32(src_rows, dst_row, weights);
            return;
        }
        resample_v_row_safe(src_rows, dst_row, weights);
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
            if (0..cols).all(|tx| mask.tile_tag(tx, ty).state() == TileState::Full) {
                let y0 = ty * MASK_TILE_EDGE;
                if coord_dependent {
                    for (ly, row) in band_pixels.chunks_exact_mut(row_stride).enumerate() {
                        self.eval_opchain_span_inplace(chain, y0 + (ly as u32), 0, row);
                    }
                } else {
                    self.eval_opchain_span_inplace(chain, y0, 0, band_pixels);
                }
                stats.tiles_full += cols as usize;
                stats.pixels_evaluated += band_pixels.len() as u64;
                return;
            }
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
                                eval_opchain_span_simd(
                                    chain,
                                    gy,
                                    x0,
                                    &mut fringe_scratch[..vw_us],
                                    self.profile.l1_block_elems,
                                );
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
                    self.profile.l1_block_elems,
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
    /// `SeparableGaussian`, `BoxBlur`, `BilinearResize`, `BicubicResize`, and `Lanczos3Resize`
    /// (across all [`BorderMode`]s) dispatch row kernels through `libimg-simd` when
    /// [`Self::simd_enabled`] is active (or zero-unsafe ring-buffered kernels otherwise) and
    /// parallelize across horizontal bands when `executor.max_workers() > 1` and output height
    /// exceeds `64`. Other spatial ops run sequentially via [`SpatialOp::apply_rgba_f32`].
    pub fn execute_spatial_op_f32_with<E: TileExecutor + ?Sized>(
        &self,
        src: &ImageViewF32<'_>,
        op: &SpatialOp,
        executor: &E,
    ) -> ImgResult<(u32, u32, Vec<[f32; 4]>)> {
        if let Some(res) = self.try_execute_spatial_op_fast(src, op, executor)? {
            return Ok(res);
        }
        op.apply_rgba_f32(src.width, src.height, src.pixels)
    }

    /// Execute a [`SpatialOp`] consuming an owned RGBA `f32` buffer, avoiding a full-frame
    /// destination allocation for `Crop`, identity ops, and sequential separable blurs
    /// (`BoxBlur` / `SeparableGaussian`), and otherwise delegating to
    /// [`Self::execute_spatial_op_f32_with`].
    pub fn execute_spatial_op_f32_owned<E: TileExecutor + ?Sized>(
        &self,
        width: u32,
        height: u32,
        mut pixels: Vec<[f32; 4]>,
        op: &SpatialOp,
        executor: &E,
    ) -> ImgResult<(u32, u32, Vec<[f32; 4]>)> {
        let _ = ImageViewF32::new(width, height, &pixels)?;
        let (out_w, out_h) = op.output_dims(width, height)?;
        match *op {
            SpatialOp::Crop {
                x,
                y,
                width: cw,
                height: ch,
            } => {
                crop_rgba_f32_in_place(width, height, &mut pixels, (x, y, cw, ch))?;
                return Ok((out_w, out_h, pixels));
            }
            SpatialOp::Flip {
                horizontal: false,
                vertical: false,
            } => return Ok((out_w, out_h, pixels)),
            SpatialOp::Rotate90 { quarter_turns } if quarter_turns % 4 == 0 => {
                return Ok((out_w, out_h, pixels));
            }
            SpatialOp::BoxBlur { radius, border } => {
                if radius == 0 {
                    return Ok((out_w, out_h, pixels));
                }
                if executor.max_workers() <= 1 || height <= MASK_TILE_EDGE {
                    let taps = (2 * radius + 1) as usize;
                    let kernel = vec![1.0 / (taps as f32); taps];
                    self.separable_convolve_in_place(
                        &mut pixels,
                        width as usize,
                        height as usize,
                        &kernel,
                        border,
                    )?;
                    return Ok((out_w, out_h, pixels));
                }
            }
            SpatialOp::SeparableGaussian { sigma, border } => {
                if sigma == 0.0 {
                    return Ok((out_w, out_h, pixels));
                }
                let kernel = gaussian_kernel_1d(sigma);
                if kernel.len() == 1 {
                    return Ok((out_w, out_h, pixels));
                }
                if executor.max_workers() <= 1 || height <= MASK_TILE_EDGE {
                    self.separable_convolve_in_place(
                        &mut pixels,
                        width as usize,
                        height as usize,
                        &kernel,
                        border,
                    )?;
                    return Ok((out_w, out_h, pixels));
                }
            }
            _ => {}
        }
        let view = ImageViewF32::new(width, height, &pixels)?;
        self.execute_spatial_op_f32_with(&view, op, executor)
    }

    /// Return a conservative upper bound on transient scratch working-set bytes allocated inside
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
        let active_workers_for = |out_h: u32| -> u64 {
            if max_workers > 1 && out_h > MASK_TILE_EDGE {
                let band_count = out_h.div_ceil(MASK_TILE_EDGE) as usize;
                u64::try_from(max_workers.min(band_count)).unwrap_or(u64::MAX)
            } else {
                1
            }
        };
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
            SpatialOp::BilinearResize {
                dst_width,
                dst_height,
                ..
            }
            | SpatialOp::BicubicResize {
                dst_width,
                dst_height,
                ..
            }
            | SpatialOp::Lanczos3Resize {
                dst_width,
                dst_height,
                ..
            } => {
                let filter = match op {
                    SpatialOp::BilinearResize { .. } => ResampleFilter::Bilinear,
                    SpatialOp::BicubicResize { .. } => ResampleFilter::Bicubic,
                    _ => ResampleFilter::Lanczos3,
                };
                let xt_bytes = ResampleTable::byte_size_estimate(src_width, dst_width, filter)?;
                let yt_bytes = ResampleTable::byte_size_estimate(src_height, dst_height, filter)?;
                let ytaps =
                    ResampleTable::taps_per_pixel_for(src_height, dst_height, filter) as u64;
                let ring_rows = ytaps.min(u64::from(src_height));
                let ring_total = ring_rows
                    .checked_mul(u64::from(dst_width))
                    .and_then(|px| px.checked_mul(16))
                    .and_then(|b| b.checked_mul(active_workers_for(dst_height)))
                    .ok_or_else(|| {
                        ImgError::overflow("spatial_op_scratch_resample_ring", None, None)
                    })?;
                return xt_bytes
                    .checked_add(yt_bytes)
                    .and_then(|b| b.checked_add(ring_total))
                    .ok_or_else(|| {
                        ImgError::overflow("spatial_op_scratch_resample_total", None, None)
                    });
            }
            _ => return Ok(0),
        };
        let row_bytes = u64::from(src_width)
            .checked_mul(16)
            .ok_or_else(|| ImgError::overflow("spatial_op_scratch_row_bytes", None, None))?;
        let sh = u64::from(src_height);
        let ring_rows = taps.min(sh);
        let per_worker = ring_rows
            .checked_mul(row_bytes)
            .ok_or_else(|| ImgError::overflow("spatial_op_scratch_ring_bytes", None, None))?;
        let ring_total = per_worker
            .checked_mul(active_workers_for(src_height))
            .ok_or_else(|| ImgError::overflow("spatial_op_scratch_total_bytes", None, None))?;
        if border == BorderMode::Clamp {
            Ok(ring_total)
        } else {
            // Preserve the conservative full-frame upper bound for non-clamp blurs while still
            // covering multi-worker ring buffers when `active_workers * ring_rows > sh`.
            let full_tmp = sh
                .checked_mul(row_bytes)
                .ok_or_else(|| ImgError::overflow("spatial_op_scratch_tmp_bytes", None, None))?;
            Ok(ring_total.max(full_tmp))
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

/// Bit-exact lookup table for `f32::from(v) / 255.0` (1 KiB, avoids per-channel `divss`).
const U8_TO_F32_LUT: [f32; 256] = {
    let mut table = [0.0f32; 256];
    let mut i = 0;
    while i < 256 {
        table[i] = (i as f32) / 255.0;
        i += 1;
    }
    table
};

/// Largest `f32` strictly below `0.5` (`0.5 - 2^-25`). Under IEEE-754 round-to-nearest-even,
/// `(s + HALF_MINUS_ULP) as u8` matches `s.round() as u8` for every `s in [0.0, 255.0]`
/// (including `0.49999997 -> 0` and `0.5 -> 1`) without calling `libm::roundf`.
const HALF_MINUS_ULP: f32 = f32::from_bits(0x3eff_ffff);

#[inline]
fn quantize_unorm8_fast(v: f32) -> u8 {
    // Branchless clamp preserving `NaN -> 0`, `<= 0.0 -> 0`, `>= 1.0 -> 255`, and exact
    // ties-away-from-zero rounding on `(0.0, 1.0)`.
    let lo = if v > 0.0 { v } else { 0.0 };
    let clamped = if lo < 1.0 { lo } else { 1.0 };
    (clamped * 255.0 + HALF_MINUS_ULP) as u8
}

#[cfg(feature = "simd")]
#[inline]
const fn to_simd_border(border: BorderMode) -> libimg_simd::SimdBorder {
    match border {
        BorderMode::Clamp => libimg_simd::SimdBorder::Clamp,
        BorderMode::Zero => libimg_simd::SimdBorder::Zero,
        BorderMode::Reflect => libimg_simd::SimdBorder::Reflect,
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

#[cfg(feature = "simd")]
#[inline]
fn eval_opchain_span_simd(
    chain: &CompiledOpChain,
    y: u32,
    x_start: u32,
    row: &mut [[f32; 4]],
    chunk_px: usize,
) {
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
                CompiledStage::SrgbToLinear => libimg_simd::srgb_to_linear_rgba_f32(chunk),
                CompiledStage::LinearToSrgb => libimg_simd::linear_to_srgb_rgba_f32(chunk),
                _ => chain.eval_stage_span_inplace(idx, y, cx, chunk),
            }
        }
    };
    let chunk_px = chunk_px.max(1);
    if stages.len() > 1 && row.len() > chunk_px {
        for (ci, chunk) in row.chunks_mut(chunk_px).enumerate() {
            let off = u32::try_from(ci * chunk_px).unwrap_or(u32::MAX);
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
        Op::SrgbToLinear => libimg_simd::srgb_to_linear_rgba_f32(span),
        Op::LinearToSrgb => libimg_simd::linear_to_srgb_rgba_f32(span),
        _ => op.eval_span_inplace(y, x_start, span),
    }
}

type SpatialOutput = (u32, u32, Vec<[f32; 4]>);

impl CpuBackend {
    fn try_execute_spatial_op_fast<E: TileExecutor + ?Sized>(
        &self,
        src: &ImageViewF32<'_>,
        op: &SpatialOp,
        executor: &E,
    ) -> ImgResult<Option<SpatialOutput>> {
        match *op {
            SpatialOp::BoxBlur { radius, border } => {
                op.validate()?;
                let _ = op.output_dims(src.width, src.height)?;
                if radius == 0 {
                    return Ok(Some((src.width, src.height, src.pixels.to_vec())));
                }
                let taps = (2 * radius + 1) as usize;
                let kernel = vec![1.0 / (taps as f32); taps];
                self.execute_separable_blur(src, &kernel, border, executor)
                    .map(Some)
            }
            SpatialOp::SeparableGaussian { sigma, border } => {
                op.validate()?;
                let _ = op.output_dims(src.width, src.height)?;
                if sigma == 0.0 {
                    return Ok(Some((src.width, src.height, src.pixels.to_vec())));
                }
                let kernel = gaussian_kernel_1d(sigma);
                if kernel.len() == 1 {
                    return Ok(Some((src.width, src.height, src.pixels.to_vec())));
                }
                self.execute_separable_blur(src, &kernel, border, executor)
                    .map(Some)
            }
            SpatialOp::BilinearResize {
                dst_width,
                dst_height,
                border,
            } => self
                .execute_resample(
                    src,
                    (dst_width, dst_height),
                    ResampleFilter::Bilinear,
                    border,
                    executor,
                )
                .map(Some),
            SpatialOp::BicubicResize {
                dst_width,
                dst_height,
                border,
            } => self
                .execute_resample(
                    src,
                    (dst_width, dst_height),
                    ResampleFilter::Bicubic,
                    border,
                    executor,
                )
                .map(Some),
            SpatialOp::Lanczos3Resize {
                dst_width,
                dst_height,
                border,
            } => self
                .execute_resample(
                    src,
                    (dst_width, dst_height),
                    ResampleFilter::Lanczos3,
                    border,
                    executor,
                )
                .map(Some),
            _ => Ok(None),
        }
    }

    #[inline]
    fn emit_ring_convolve_v(
        &self,
        ring: &[[f32; 4]],
        sw: usize,
        slots: &[usize],
        weights: &[f32],
        dst_row: &mut [[f32; 4]],
    ) {
        let active = slots.len();
        if active <= MAX_STACK_TAPS {
            let mut stack_refs: [&[[f32; 4]]; MAX_STACK_TAPS] = [&[]; MAX_STACK_TAPS];
            for (r_out, &slot) in stack_refs[..active].iter_mut().zip(slots.iter()) {
                *r_out = &ring[slot * sw..(slot + 1) * sw];
            }
            self.convolve_v_row_rgba_f32(&stack_refs[..active], dst_row, weights);
        } else {
            let refs: Vec<&[[f32; 4]]> = slots
                .iter()
                .map(|&slot| &ring[slot * sw..(slot + 1) * sw])
                .collect();
            self.convolve_v_row_rgba_f32(&refs, dst_row, weights);
        }
    }

    /// In-place sequential separable 2D convolution using a `min(taps, sh)`-row ring buffer.
    ///
    /// For odd `taps = 2 * r + 1`, loading `0..min(y + r + 1, sh)` monotonically into `ring`
    /// ensures every `resolve_border_coord(y + ki - r, sh, border)` stays resident in `ring`
    /// (since `resolve_border_coord` is 1-Lipschitz and `|y + ki - r| <= y + r`) and `pixels[y]`
    /// is never read again after being overwritten.
    fn separable_convolve_in_place(
        &self,
        pixels: &mut [[f32; 4]],
        sw: usize,
        sh: usize,
        kernel: &[f32],
        border: BorderMode,
    ) -> ImgResult<()> {
        if sw == 0 || sh == 0 {
            return Ok(());
        }
        let taps = kernel.len();
        let r = taps / 2;
        let r_is = r as isize;
        let ring_rows = taps.min(sh);
        let ring_len = ring_rows
            .checked_mul(sw)
            .ok_or_else(|| ImgError::overflow("separable_blur_ring", None, None))?;
        let mut ring = vec![[0.0f32; 4]; ring_len];
        let mut row_slots = vec![0usize; taps];
        let mut row_ws = vec![0.0f32; taps];
        let mut loaded_up_to = 0usize;

        for y in 0..sh {
            let need_end = (y + r + 1).min(sh);
            while loaded_up_to < need_end {
                let slot = loaded_up_to % ring_rows;
                self.convolve_h_border_rgba_f32(
                    &pixels[loaded_up_to * sw..(loaded_up_to + 1) * sw],
                    &mut ring[slot * sw..(slot + 1) * sw],
                    kernel,
                    border,
                );
                loaded_up_to += 1;
            }
            let mut active = 0usize;
            for (ki, &w) in kernel.iter().enumerate() {
                if let Some(sy) =
                    resolve_border_coord((y as isize) + (ki as isize) - r_is, sh, border)
                {
                    row_slots[active] = sy % ring_rows;
                    row_ws[active] = w;
                    active += 1;
                }
            }
            self.emit_ring_convolve_v(
                &ring,
                sw,
                &row_slots[..active],
                &row_ws[..active],
                &mut pixels[y * sw..(y + 1) * sw],
            );
        }
        Ok(())
    }

    fn execute_separable_blur<E: TileExecutor + ?Sized>(
        &self,
        src: &ImageViewF32<'_>,
        kernel: &[f32],
        border: BorderMode,
        executor: &E,
    ) -> ImgResult<SpatialOutput> {
        let sw = src.width as usize;
        let sh = src.height as usize;
        let taps = kernel.len();
        let ring_rows = taps.min(sh);
        let ring_len = ring_rows
            .checked_mul(sw)
            .ok_or_else(|| ImgError::overflow("separable_blur_ring", None, None))?;
        let r_is = (taps / 2) as isize;
        let mut dst = vec![[0.0f32; 4]; sw * sh];

        let process_band = |y_start: usize, dst_band: &mut [[f32; 4]]| {
            let band_rows = dst_band.len() / sw;
            let mut ring = vec![[0.0f32; 4]; ring_len];
            let mut ring_row_y = vec![usize::MAX; ring_rows];
            let mut row_slots = vec![0usize; taps];
            let mut row_ws = vec![0.0f32; taps];

            for local_y in 0..band_rows {
                let y = (y_start + local_y) as isize;
                let mut active = 0usize;
                for (ki, &w) in kernel.iter().enumerate() {
                    if let Some(sy) = resolve_border_coord(y + (ki as isize) - r_is, sh, border) {
                        let slot = sy % ring_rows;
                        if ring_row_y[slot] != sy {
                            self.convolve_h_border_rgba_f32(
                                &src.pixels[sy * sw..(sy + 1) * sw],
                                &mut ring[slot * sw..(slot + 1) * sw],
                                kernel,
                                border,
                            );
                            ring_row_y[slot] = sy;
                        }
                        row_slots[active] = slot;
                        row_ws[active] = w;
                        active += 1;
                    }
                }
                self.emit_ring_convolve_v(
                    &ring,
                    sw,
                    &row_slots[..active],
                    &row_ws[..active],
                    &mut dst_band[local_y * sw..(local_y + 1) * sw],
                );
            }
        };

        let workers = executor.max_workers();
        if workers > 1 && sh > (MASK_TILE_EDGE as usize) {
            let rows_per_band = sh.div_ceil(workers).max(MASK_TILE_EDGE as usize);
            let mut bands: Vec<&mut [[f32; 4]]> = dst.chunks_mut(rows_per_band * sw).collect();
            executor.for_each_mut_band(&mut bands, &|band_idx, band| {
                process_band(band_idx * rows_per_band, band);
            });
        } else {
            process_band(0, &mut dst);
        }

        Ok((src.width, src.height, dst))
    }

    fn execute_resample<E: TileExecutor + ?Sized>(
        &self,
        src: &ImageViewF32<'_>,
        dst_dims: (u32, u32),
        filter: ResampleFilter,
        border: BorderMode,
        executor: &E,
    ) -> ImgResult<SpatialOutput> {
        let (dw_u32, dh_u32) = dst_dims;
        if src.width == 0 || src.height == 0 || dw_u32 == 0 || dh_u32 == 0 {
            return Err(ImgError::malformed(
                "resample dimensions must be strictly positive",
                None,
            ));
        }
        let sw = src.width as usize;
        let sh = src.height as usize;
        let dw = dw_u32 as usize;
        let dh = dh_u32 as usize;
        let dst_len = dw
            .checked_mul(dh)
            .filter(|n| n.checked_mul(core::mem::size_of::<[f32; 4]>()).is_some())
            .ok_or_else(|| {
                ImgError::overflow(
                    "resample_dst_pixels",
                    Some(u64::from(dw_u32)),
                    Some(u64::from(dh_u32)),
                )
            })?;
        let ytaps = ResampleTable::taps_per_pixel_for(src.height, dh_u32, filter);
        let ring_rows = ytaps.min(sh);
        let ring_len = ring_rows
            .checked_mul(dw)
            .filter(|n| n.checked_mul(core::mem::size_of::<[f32; 4]>()).is_some())
            .ok_or_else(|| ImgError::overflow("resample_ring", None, None))?;
        let x_table = ResampleTable::build(src.width, dw_u32, filter, border)?;
        let y_table = ResampleTable::build(src.height, dh_u32, filter, border)?;
        let mut dst = vec![[0.0f32; 4]; dst_len];

        let process_band = |y_start: usize, dst_band: &mut [[f32; 4]]| {
            let band_rows = dst_band.len() / dw;
            let mut ring = vec![[0.0f32; 4]; ring_len];
            let mut ring_row_y = vec![usize::MAX; ring_rows];
            let mut active_slots = [0usize; MAX_STACK_TAPS];
            let mut active_ws = [0.0f32; MAX_STACK_TAPS];

            for local_y in 0..band_rows {
                let b = (y_start + local_y) * ytaps;
                let mut active = 0usize;
                for k in 0..ytaps {
                    let sy = y_table.indices[b + k] as usize;
                    if sy < sh {
                        let slot = sy % ring_rows;
                        if ring_row_y[slot] != sy {
                            self.resample_h_rgba_f32(
                                &src.pixels[sy * sw..(sy + 1) * sw],
                                &mut ring[slot * dw..(slot + 1) * dw],
                                &x_table,
                            );
                            ring_row_y[slot] = sy;
                        }
                        active_slots[active] = slot;
                        active_ws[active] = y_table.weights[b + k];
                        active += 1;
                    }
                }
                let mut refs: [&[[f32; 4]]; MAX_STACK_TAPS] = [&[]; MAX_STACK_TAPS];
                for (r_out, &slot) in refs[..active].iter_mut().zip(&active_slots[..active]) {
                    *r_out = &ring[slot * dw..(slot + 1) * dw];
                }
                self.resample_v_row_rgba_f32(
                    &refs[..active],
                    &mut dst_band[local_y * dw..(local_y + 1) * dw],
                    &active_ws[..active],
                );
            }
        };

        let workers = executor.max_workers();
        if workers > 1 && dh > (MASK_TILE_EDGE as usize) {
            let rows_per_band = dh.div_ceil(workers).max(MASK_TILE_EDGE as usize);
            let mut bands: Vec<&mut [[f32; 4]]> = dst.chunks_mut(rows_per_band * dw).collect();
            executor.for_each_mut_band(&mut bands, &|band_idx, band| {
                process_band(band_idx * rows_per_band, band);
            });
        } else {
            process_band(0, &mut dst);
        }

        Ok((dw_u32, dh_u32, dst))
    }
}

// Appended at EOF so `wasm32` panic-location line numbers and codegen remain
// byte-identical (`+0 B`).
#[cfg(all(feature = "simd", not(target_arch = "wasm32")))]
#[inline]
const fn to_simd_lgg(v: libimg_ops::LiftGammaGain) -> libimg_simd::SimdLiftGammaGain {
    libimg_simd::SimdLiftGammaGain {
        lift: v.lift,
        gamma: v.gamma,
        gain: v.gain,
        offset: v.offset,
    }
}

#[cfg(all(feature = "simd", not(target_arch = "wasm32")))]
#[inline]
const fn to_simd_zones(z: &libimg_ops::PreparedZoneGrade) -> libimg_simd::SimdZoneGrade {
    libimg_simd::SimdZoneGrade {
        has_zoned: z.has_zoned,
        has_zoned_gamma: z.has_zoned_gamma,
        has_global: z.has_global,
        has_global_gamma: z.has_global_gamma,
        shadow_edge0: z.shadow_edge0,
        highlight_edge0: z.highlight_edge0,
        inv_span: z.inv_span,
        balance_shift: z.balance_shift,
        shadows: to_simd_lgg(z.shadows),
        midtones: to_simd_lgg(z.midtones),
        highlights: to_simd_lgg(z.highlights),
        global: to_simd_lgg(z.global),
    }
}

#[cfg(all(feature = "simd", not(target_arch = "wasm32")))]
#[inline]
const fn to_simd_hue_bands(h: &libimg_ops::PreparedHueBands) -> libimg_simd::SimdHueBands {
    libimg_simd::SimdHueBands {
        hue_shift_rad: h.hue_shift_rad,
        sat_scale: h.sat_scale,
        luma_shift: h.luma_shift,
        inv_chroma_gate: h.inv_chroma_gate,
    }
}

#[cfg(all(feature = "simd", not(target_arch = "wasm32")))]
#[inline]
fn to_simd_cube_lut_3d(
    lut: &libimg_ops::CubeLut,
    opts: libimg_ops::LutApplyOptions,
) -> Option<libimg_simd::SimdCubeLut3D<'_>> {
    if lut.kind() != libimg_ops::CubeLutKind::ThreeD
        || opts.interpolation != libimg_ops::ClutInterpolation::Tetrahedral
    {
        return None;
    }
    Some(libimg_simd::SimdCubeLut3D {
        size: lut.size(),
        entries: lut.entries(),
        domain_min: lut.domain_min(),
        domain_max: lut.domain_max(),
        inv_span: lut.inv_span(),
        unit_domain: lut.is_unit_domain(),
        srgb: opts.color_space == libimg_ops::LutColorSpace::Srgb,
        strength: opts.strength,
    })
}

#[cfg(not(target_arch = "wasm32"))]
impl CpuBackend {
    /// Apply a compiled [`libimg_ops::PreparedGradeChain`] in place to `rgba`
    /// in a single fused pass with zero heap allocations, preserving alpha
    /// bit-identically.
    ///
    /// Dispatches to `libimg_simd::pointwise_grade_rgba_f32` when compiled with
    /// `feature = "simd"`, [`Self::simd_enabled`] is `true`, and any attached
    /// trailing LUT is 3D tetrahedral (1D and trilinear trailing LUTs fall back
    /// seamlessly to the safe scalar path). Output is bit-exact with
    /// [`libimg_ops::PreparedGradeChain::apply_rgba_f32`].
    pub fn apply_pointwise_grade_rgba_f32(
        &self,
        chain: &libimg_ops::PreparedGradeChain,
        rgba: &mut [[f32; 4]],
    ) {
        if chain.is_identity() || rgba.is_empty() {
            return;
        }
        #[cfg(feature = "simd")]
        if self.simd_enabled {
            let view = chain.as_view();
            let simd_lut = match view.lut {
                Some(lut) => match to_simd_cube_lut_3d(lut, view.lut_options) {
                    Some(sl) => Some(sl),
                    None => {
                        chain.apply_rgba_f32(rgba);
                        return;
                    }
                },
                None => None,
            };
            let simd_zones = view.zones.map(to_simd_zones);
            let simd_hue = view.hue_bands.map(to_simd_hue_bands);
            let params = libimg_simd::SimdGradeParams {
                matrix: view.matrix,
                zones: simd_zones.as_ref(),
                hue_bands: simd_hue.as_ref(),
                curves_srgb: view.curves_srgb,
                curves: view.curves,
                lut: simd_lut.as_ref(),
            };
            libimg_simd::pointwise_grade_rgba_f32(rgba, &params);
            return;
        }
        chain.apply_rgba_f32(rgba);
    }

    /// Apply a compiled [`libimg_ops::PreparedGradeChain`] in place to `rgba`
    /// using capped `std::thread::scope` parallelism
    /// (`<= libimg_ops::MAX_GRADE_WORKERS`) and optional SIMD dispatch,
    /// returning the number of participating workers.
    ///
    /// Output is bit-exact with [`Self::apply_pointwise_grade_rgba_f32`].
    pub fn apply_pointwise_grade_parallel_rgba_f32(
        &self,
        chain: &libimg_ops::PreparedGradeChain,
        rgba: &mut [[f32; 4]],
        max_workers: Option<usize>,
    ) -> ImgResult<usize> {
        if chain.is_identity() {
            if max_workers == Some(0) {
                return Err(ImgError::malformed_bounds(
                    "grade max_workers must be at least 1",
                    None,
                    1,
                    0,
                ));
            }
            return Ok(1);
        }
        libimg_ops::for_each_rgba_chunk_parallel(rgba, max_workers, |chunk| {
            self.apply_pointwise_grade_rgba_f32(chain, chunk);
        })
    }

    /// Apply a compiled [`libimg_ops::PreparedGradeChain`] in place to `rgba`
    /// across disjoint 64-pixel-aligned bands using `executor` (capped at
    /// [`libimg_ops::MAX_GRADE_WORKERS`] bands, zero heap allocations).
    pub fn apply_pointwise_grade_with_executor<E: TileExecutor + ?Sized>(
        &self,
        chain: &libimg_ops::PreparedGradeChain,
        rgba: &mut [[f32; 4]],
        executor: &E,
    ) {
        if chain.is_identity() || rgba.is_empty() {
            return;
        }
        let workers = executor
            .max_workers()
            .clamp(1, libimg_ops::MAX_GRADE_WORKERS);
        if workers <= 1 || rgba.len() < libimg_ops::DEFAULT_GRADE_PARALLEL_THRESHOLD_PX {
            self.apply_pointwise_grade_rgba_f32(chain, rgba);
            return;
        }
        let chunk_px = rgba
            .len()
            .div_ceil(workers)
            .max(libimg_ops::MIN_GRADE_CHUNK_PX)
            .next_multiple_of(64);
        if chunk_px >= rgba.len() {
            self.apply_pointwise_grade_rgba_f32(chain, rgba);
            return;
        }
        let mut bands: [&mut [[f32; 4]]; libimg_ops::MAX_GRADE_WORKERS] =
            core::array::from_fn(|_| &mut [][..]);
        let mut n = 0usize;
        for chunk in rgba.chunks_mut(chunk_px) {
            if n < bands.len() {
                bands[n] = chunk;
                n += 1;
            } else {
                self.apply_pointwise_grade_rgba_f32(chain, chunk);
            }
        }
        executor.for_each_mut_band(&mut bands[..n], &|_, band| {
            self.apply_pointwise_grade_rgba_f32(chain, band);
        });
    }

    /// Apply a compiled [`libimg_ops::PreparedGradeChain`] in place to a
    /// strided `tile_w × tile_h` tile inside `rgba`, dispatching each row
    /// through [`Self::apply_pointwise_grade_rgba_f32`].
    pub fn apply_pointwise_grade_tile_rgba_f32(
        &self,
        chain: &libimg_ops::PreparedGradeChain,
        tile_w: u32,
        tile_h: u32,
        row_stride_px: usize,
        rgba: &mut [[f32; 4]],
    ) -> ImgResult<()> {
        if tile_w == 0 || tile_h == 0 {
            return Err(ImgError::malformed(
                "tile dimensions must be strictly positive",
                None,
            ));
        }
        let w = tile_w as usize;
        let h = tile_h as usize;
        if row_stride_px < w {
            return Err(ImgError::malformed(
                format!("tile row_stride_px {row_stride_px} < tile_w {w}"),
                None,
            ));
        }
        let needed = (h - 1)
            .checked_mul(row_stride_px)
            .and_then(|base| base.checked_add(w))
            .ok_or_else(|| {
                ImgError::overflow(
                    "hal_grade_apply_tile",
                    Some(h as u64),
                    Some(row_stride_px as u64),
                )
            })?;
        if rgba.len() < needed {
            return Err(ImgError::malformed_bounds(
                "tile buffer shorter than required stride * height",
                None,
                needed as u64,
                rgba.len() as u64,
            ));
        }
        if chain.is_identity() {
            return Ok(());
        }
        for row in 0..h {
            let off = row * row_stride_px;
            self.apply_pointwise_grade_rgba_f32(chain, &mut rgba[off..off + w]);
        }
        Ok(())
    }

    /// Apply a [`libimg_ops::CubeLut`] in place to `rgba` using validated
    /// `opts`, dispatching 3D tetrahedral lookups to
    /// `libimg_simd::cube_lut_3d_tetra_rgba_f32` when [`Self::simd_enabled`]
    /// is active (bit-exact with [`libimg_ops::CubeLut::apply_rgba_f32_with_options`]).
    pub fn apply_cube_lut_rgba_f32(
        &self,
        lut: &libimg_ops::CubeLut,
        opts: libimg_ops::LutApplyOptions,
        rgba: &mut [[f32; 4]],
    ) -> ImgResult<()> {
        opts.validate()?;
        if rgba.is_empty() {
            return Ok(());
        }
        #[cfg(feature = "simd")]
        if self.simd_enabled
            && let Some(simd_lut) = to_simd_cube_lut_3d(lut, opts)
        {
            libimg_simd::cube_lut_3d_tetra_rgba_f32(rgba, &simd_lut);
            return Ok(());
        }
        lut.apply_rgba_f32_with_options(rgba, opts)
    }

    /// Apply a [`libimg_ops::CubeLut`] in place to `rgba` using validated
    /// `opts`, capped `std::thread::scope` parallelism
    /// (`<= libimg_ops::MAX_GRADE_WORKERS`), and optional SIMD dispatch.
    pub fn apply_cube_lut_parallel_rgba_f32(
        &self,
        lut: &libimg_ops::CubeLut,
        opts: libimg_ops::LutApplyOptions,
        rgba: &mut [[f32; 4]],
        max_workers: Option<usize>,
    ) -> ImgResult<usize> {
        opts.validate()?;
        #[cfg(feature = "simd")]
        if self.simd_enabled
            && let Some(simd_lut) = to_simd_cube_lut_3d(lut, opts)
        {
            return libimg_ops::for_each_rgba_chunk_parallel(rgba, max_workers, |chunk| {
                libimg_simd::cube_lut_3d_tetra_rgba_f32(chunk, &simd_lut);
            });
        }
        libimg_ops::for_each_rgba_chunk_parallel(rgba, max_workers, |chunk| {
            let _ = lut.apply_rgba_f32_with_options(chunk, opts);
        })
    }
}

// M26 Wave 2: SIMD + mask-sparse 256×256 halo-tiled blend & mask dispatch
// (appended at EOF behind `not(wasm32)` for `+0 B` WASM parity).
#[cfg(all(feature = "simd", not(target_arch = "wasm32")))]
#[inline]
const fn to_simd_blend_mode(mode: libimg_ops::BlendMode) -> libimg_simd::SimdBlendMode {
    use libimg_ops::BlendMode as O;
    use libimg_simd::SimdBlendMode as S;
    match mode {
        O::Normal => S::Normal,
        O::Multiply => S::Multiply,
        O::Screen => S::Screen,
        O::Overlay => S::Overlay,
        O::Darken => S::Darken,
        O::Lighten => S::Lighten,
        O::ColorDodge => S::ColorDodge,
        O::ColorBurn => S::ColorBurn,
        O::HardLight => S::HardLight,
        O::SoftLight => S::SoftLight,
        O::Difference => S::Difference,
        O::Exclusion => S::Exclusion,
        O::LinearDodge => S::LinearDodge,
        O::LinearBurn => S::LinearBurn,
        O::VividLight => S::VividLight,
        O::LinearLight => S::LinearLight,
        O::PinLight => S::PinLight,
        O::HardMix => S::HardMix,
        O::Subtract => S::Subtract,
        O::Divide => S::Divide,
        O::Hue => S::Hue,
        O::Saturation => S::Saturation,
        O::Color => S::Color,
        O::Luminosity => S::Luminosity,
    }
}

#[cfg(all(feature = "simd", not(target_arch = "wasm32")))]
#[inline]
const fn to_simd_blend_alpha(alpha: libimg_core::AlphaMode) -> libimg_simd::SimdBlendAlpha {
    match alpha {
        libimg_core::AlphaMode::Straight => libimg_simd::SimdBlendAlpha::Straight,
        libimg_core::AlphaMode::Premultiplied => libimg_simd::SimdBlendAlpha::Premultiplied,
        libimg_core::AlphaMode::Opaque => libimg_simd::SimdBlendAlpha::Opaque,
    }
}

#[cfg(all(feature = "simd", not(target_arch = "wasm32")))]
#[inline]
const fn to_simd_blend_params(opts: libimg_ops::BlendOptions) -> libimg_simd::SimdBlendParams {
    libimg_simd::SimdBlendParams {
        mode: to_simd_blend_mode(opts.mode),
        alpha: to_simd_blend_alpha(opts.alpha_mode),
        opacity: opts.opacity,
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn hal_checked_pixels(width: u32, height: u32) -> ImgResult<usize> {
    if width == 0 || height == 0 {
        return Err(ImgError::malformed(
            "image dimensions must be strictly positive",
            None,
        ));
    }
    let total = u64::from(width)
        .checked_mul(u64::from(height))
        .ok_or_else(|| {
            ImgError::overflow(
                "hal_pixel_count",
                Some(u64::from(width)),
                Some(u64::from(height)),
            )
        })?;
    usize::try_from(total)
        .map_err(|_| ImgError::overflow("hal_pixel_count_usize", Some(total), None))
}

#[cfg(not(target_arch = "wasm32"))]
fn hal_validate_blend_slices(
    expected: usize,
    src_len: usize,
    dst_len: usize,
    mask: Option<&[f32]>,
) -> ImgResult<()> {
    if src_len != expected {
        return Err(ImgError::malformed_bounds(
            "blend src slice length does not match expected pixel count",
            None,
            expected as u64,
            src_len as u64,
        ));
    }
    if dst_len != expected {
        return Err(ImgError::malformed_bounds(
            "blend dst slice length does not match expected pixel count",
            None,
            expected as u64,
            dst_len as u64,
        ));
    }
    if let Some(cov) = mask
        && cov.len() != expected
    {
        return Err(ImgError::malformed_bounds(
            "blend mask slice length does not match expected pixel count",
            None,
            expected as u64,
            cov.len() as u64,
        ));
    }
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
impl CpuBackend {
    #[inline]
    fn blend_span_dispatch(
        &self,
        src: &[[f32; 4]],
        dst: &mut [[f32; 4]],
        options: libimg_ops::BlendOptions,
        mask: Option<&[f32]>,
    ) {
        #[cfg(feature = "simd")]
        if self.simd_enabled {
            let params = to_simd_blend_params(options);
            libimg_simd::blend_mode_rgba_f32(dst, src, mask, &params);
            return;
        }
        let _ = libimg_ops::blend_span_rgba_f32(src, dst, options, mask);
    }

    /// Composite a flat `src` span onto `dst` in place with `options` and
    /// optional per-pixel `mask` coverage, dispatching to
    /// `libimg_simd::blend_mode_rgba_f32` when [`Self::simd_enabled`] is active
    /// (0-ULP bit-exact with [`libimg_ops::blend_span_rgba_f32`]).
    pub fn blend_span_rgba_f32(
        &self,
        src: &[[f32; 4]],
        dst: &mut [[f32; 4]],
        options: libimg_ops::BlendOptions,
        mask: Option<&[f32]>,
    ) -> ImgResult<()> {
        options.validate()?;
        hal_validate_blend_slices(dst.len(), src.len(), dst.len(), mask)?;
        if dst.is_empty() || libimg_ops::sanitize_mask_coverage(options.opacity) <= 0.0 {
            return Ok(());
        }
        self.blend_span_dispatch(src, dst, options, mask);
        Ok(())
    }

    /// Composite `src` onto `dst` in place over `width × height` with `options`
    /// and optional per-pixel `mask` coverage, honoring [`Self::simd_enabled`]
    /// (0-ULP bit-exact with [`libimg_ops::blend_rgba_f32`]).
    pub fn blend_rgba_f32(
        &self,
        width: u32,
        height: u32,
        src: &[[f32; 4]],
        dst: &mut [[f32; 4]],
        options: libimg_ops::BlendOptions,
        mask: Option<&[f32]>,
    ) -> ImgResult<()> {
        options.validate()?;
        let expected = hal_checked_pixels(width, height)?;
        hal_validate_blend_slices(expected, src.len(), dst.len(), mask)?;
        if libimg_ops::sanitize_mask_coverage(options.opacity) <= 0.0 {
            return Ok(());
        }
        self.blend_span_dispatch(src, dst, options, mask);
        Ok(())
    }

    /// Composite `src` onto `dst` in place using capped `std::thread::scope`
    /// parallelism (`<= libimg_ops::MAX_GRADE_WORKERS`) and optional SIMD
    /// dispatch (0-ULP bit-exact with [`Self::blend_span_rgba_f32`]).
    pub fn blend_rgba_f32_parallel(
        &self,
        src: &[[f32; 4]],
        dst: &mut [[f32; 4]],
        options: libimg_ops::BlendOptions,
        mask: Option<&[f32]>,
        max_workers: Option<usize>,
    ) -> ImgResult<usize> {
        options.validate()?;
        hal_validate_blend_slices(dst.len(), src.len(), dst.len(), mask)?;
        if libimg_ops::sanitize_mask_coverage(options.opacity) <= 0.0 {
            if max_workers == Some(0) {
                return Err(ImgError::malformed_bounds(
                    "grade max_workers must be at least 1",
                    None,
                    1,
                    0,
                ));
            }
            return Ok(1);
        }
        libimg_ops::for_each_indexed_chunk_parallel(dst, max_workers, |off, d_chunk| {
            let end = off + d_chunk.len();
            self.blend_span_dispatch(&src[off..end], d_chunk, options, mask.map(|m| &m[off..end]));
        })
    }

    /// Composite `src` onto `dst` in place over the `256×256` tiles of
    /// `summary` using capped `std::thread::scope` parallelism
    /// (`<= libimg_ops::MAX_GRADE_WORKERS`) and optional SIMD dispatch.
    ///
    /// Skips [`libimg_ops::TileMaskCoverage::Empty`] tiles in `O(1)` without
    /// reading or writing `src`/`dst`/`mask`, and folds
    /// [`libimg_ops::TileMaskCoverage::Uniform`] tiles into `opacity * u`
    /// without reading `mask`. Output is 0-ULP bit-exact with
    /// [`Self::blend_rgba_f32`] whenever `summary` accurately classifies `mask`.
    pub fn blend_rgba_f32_sparse_parallel(
        &self,
        src: &[[f32; 4]],
        dst: &mut [[f32; 4]],
        options: libimg_ops::BlendOptions,
        mask: Option<&[f32]>,
        summary: &libimg_ops::MaskTileSummary,
        max_workers: Option<usize>,
    ) -> ImgResult<libimg_ops::SparseTileStats> {
        options.validate()?;
        if max_workers == Some(0) {
            return Err(ImgError::malformed_bounds(
                "grade max_workers must be at least 1",
                None,
                1,
                0,
            ));
        }
        let expected = hal_checked_pixels(summary.width(), summary.height())?;
        hal_validate_blend_slices(expected, src.len(), dst.len(), mask)?;
        if summary.partial_tiles() > 0 && mask.is_none() {
            return Err(ImgError::malformed(
                "blend mask slice is required when MaskTileSummary contains Partial tiles",
                None,
            ));
        }
        let op = libimg_ops::sanitize_mask_coverage(options.opacity);
        if op <= 0.0 {
            return Ok(libimg_ops::SparseTileStats {
                total_tiles: summary.tile_count(),
                empty_tiles: summary.tile_count(),
                uniform_tiles: 0,
                partial_tiles: 0,
                workers_used: 1,
            });
        }
        let width = summary.width() as usize;
        libimg_ops::for_each_sparse_tile_strip_parallel(
            summary,
            dst,
            max_workers,
            |x0, y0, cov, row_dst| {
                let off = (y0 as usize) * width + (x0 as usize);
                let end = off + row_dst.len();
                match cov {
                    libimg_ops::TileMaskCoverage::Empty => {}
                    libimg_ops::TileMaskCoverage::Uniform(u) => {
                        let eff = op * u;
                        if eff > 0.0 {
                            self.blend_span_dispatch(
                                &src[off..end],
                                row_dst,
                                options.with_opacity(eff),
                                None,
                            );
                        }
                    }
                    libimg_ops::TileMaskCoverage::Partial => {
                        if let Some(m) = mask {
                            self.blend_span_dispatch(
                                &src[off..end],
                                row_dst,
                                options,
                                Some(&m[off..end]),
                            );
                        }
                    }
                }
            },
        )
    }

    /// Composite `src` onto `dst` in place across disjoint 64-pixel-aligned
    /// bands using `executor` (capped at [`libimg_ops::MAX_GRADE_WORKERS`]
    /// bands, zero heap allocations).
    pub fn blend_rgba_f32_with_executor<E: TileExecutor + ?Sized>(
        &self,
        src: &[[f32; 4]],
        dst: &mut [[f32; 4]],
        options: libimg_ops::BlendOptions,
        mask: Option<&[f32]>,
        executor: &E,
    ) -> ImgResult<()> {
        options.validate()?;
        hal_validate_blend_slices(dst.len(), src.len(), dst.len(), mask)?;
        if dst.is_empty() || libimg_ops::sanitize_mask_coverage(options.opacity) <= 0.0 {
            return Ok(());
        }
        let workers = executor
            .max_workers()
            .clamp(1, libimg_ops::MAX_GRADE_WORKERS);
        if workers <= 1 || dst.len() < libimg_ops::DEFAULT_GRADE_PARALLEL_THRESHOLD_PX {
            self.blend_span_dispatch(src, dst, options, mask);
            return Ok(());
        }
        let chunk_px = dst
            .len()
            .div_ceil(workers)
            .max(libimg_ops::MIN_GRADE_CHUNK_PX)
            .next_multiple_of(64);
        if chunk_px >= dst.len() {
            self.blend_span_dispatch(src, dst, options, mask);
            return Ok(());
        }
        let mut bands: [(usize, &mut [[f32; 4]]); libimg_ops::MAX_GRADE_WORKERS] =
            core::array::from_fn(|_| (0, &mut [][..]));
        let mut n = 0usize;
        for (idx, chunk) in dst.chunks_mut(chunk_px).enumerate() {
            let off = idx * chunk_px;
            if n < bands.len() {
                bands[n] = (off, chunk);
                n += 1;
            } else {
                let end = off + chunk.len();
                self.blend_span_dispatch(
                    &src[off..end],
                    chunk,
                    options,
                    mask.map(|m| &m[off..end]),
                );
            }
        }
        executor.for_each_mut_band(&mut bands[..n], &|_, (off, band)| {
            let start = *off;
            let end = start + band.len();
            self.blend_span_dispatch(
                &src[start..end],
                band,
                options,
                mask.map(|m| &m[start..end]),
            );
        });
        Ok(())
    }

    #[inline]
    fn eval_mask_row_dispatch(
        &self,
        mask: &libimg_ops::PreparedMask,
        x0: u32,
        y: u32,
        rgba_row: Option<&[[f32; 4]]>,
        out: &mut [f32],
    ) {
        #[cfg(feature = "simd")]
        if self.simd_enabled {
            let params = match (mask, rgba_row) {
                (libimg_ops::PreparedMask::Linear(m), _) => libimg_simd::SimdMaskParams::Linear {
                    x0,
                    y,
                    start_x: m.start_x,
                    start_y: m.start_y,
                    dir_x: m.dir_x,
                    dir_y: m.dir_y,
                    edge0: m.edge0,
                    inv_feather: m.inv_feather,
                    smoothstep: m.smoothstep,
                    invert: m.invert,
                },
                (libimg_ops::PreparedMask::Radial(m), _) => libimg_simd::SimdMaskParams::Radial {
                    x0,
                    y,
                    center_x: m.center_x,
                    center_y: m.center_y,
                    m00: m.m00,
                    m01: m.m01,
                    m10: m.m10,
                    m11: m.m11,
                    inner: m.inner,
                    inv_feather: m.inv_feather,
                    smoothstep: m.smoothstep,
                    invert: m.invert,
                },
                (libimg_ops::PreparedMask::Luminosity(m), Some(rgba)) => {
                    libimg_simd::SimdMaskParams::Luminosity {
                        rgba,
                        lo: m.lo,
                        hi: m.hi,
                        inv_feather: m.inv_feather,
                        invert: m.invert,
                    }
                }
                (libimg_ops::PreparedMask::ColorRange(m), Some(rgba)) => {
                    libimg_simd::SimdMaskParams::ColorRange {
                        rgba,
                        target_l: m.target_l,
                        target_a: m.target_a,
                        target_b: m.target_b,
                        target_chroma: m.target_chroma,
                        target_oct: m.target_oct,
                        dist_tol: m.dist_tol,
                        chroma_tol: m.chroma_tol,
                        hue_tol_oct: m.hue_tol_oct,
                        inv_smooth: m.inv_smooth,
                        inv_hue_smooth_oct: m.inv_hue_smooth_oct,
                        use_hue: m.use_hue,
                        invert: m.invert,
                    }
                }
                _ => return,
            };
            libimg_simd::mask_eval_f32(out, &params);
            return;
        }
        let _ = mask.eval_row(x0, y, rgba_row, out);
    }

    /// Evaluate a single horizontal row of `mask` starting at `(x0, y)` into
    /// `out`, dispatching to `libimg_simd::mask_eval_f32` when
    /// [`Self::simd_enabled`] is active (0-ULP bit-exact with
    /// [`libimg_ops::PreparedMask::eval_row`]).
    ///
    /// Matching [`Self::eval_mask_f32_into`], any provided `Some(rgba_row)`
    /// must have length equal to `out.len()`, including for analytical masks.
    pub fn eval_mask_row_f32(
        &self,
        mask: &libimg_ops::PreparedMask,
        x0: u32,
        y: u32,
        rgba_row: Option<&[[f32; 4]]>,
        out: &mut [f32],
    ) -> ImgResult<()> {
        if mask.requires_image() {
            let Some(src) = rgba_row else {
                return Err(ImgError::malformed(
                    "image-dependent mask (Luminosity/ColorRange) requires an RGBA input slice",
                    None,
                ));
            };
            if src.len() != out.len() {
                return Err(ImgError::malformed_bounds(
                    "mask input RGBA row length does not match output row length",
                    None,
                    out.len() as u64,
                    src.len() as u64,
                ));
            }
        } else if let Some(src) = rgba_row
            && src.len() != out.len()
        {
            return Err(ImgError::malformed_bounds(
                "mask input RGBA row length does not match output row length",
                None,
                out.len() as u64,
                src.len() as u64,
            ));
        }
        self.eval_mask_row_dispatch(mask, x0, y, rgba_row, out);
        Ok(())
    }

    /// Evaluate `mask` into a caller-provided `width × height` buffer, honoring
    /// [`Self::simd_enabled`] (0-ULP bit-exact with
    /// [`libimg_ops::PreparedMask::eval_into`]).
    pub fn eval_mask_f32_into(
        &self,
        mask: &libimg_ops::PreparedMask,
        width: u32,
        height: u32,
        rgba: Option<&[[f32; 4]]>,
        out: &mut [f32],
    ) -> ImgResult<()> {
        let expected = hal_checked_pixels(width, height)?;
        if out.len() != expected {
            return Err(ImgError::malformed_bounds(
                "mask out slice length does not match image dimensions",
                None,
                expected as u64,
                out.len() as u64,
            ));
        }
        let src = if mask.requires_image() {
            let Some(s) = rgba else {
                return Err(ImgError::malformed(
                    "image-dependent mask (Luminosity/ColorRange) requires an RGBA input slice",
                    None,
                ));
            };
            if s.len() != expected {
                return Err(ImgError::malformed_bounds(
                    "mask input RGBA slice length does not match image dimensions",
                    None,
                    expected as u64,
                    s.len() as u64,
                ));
            }
            Some(s)
        } else {
            if let Some(s) = rgba
                && s.len() != expected
            {
                return Err(ImgError::malformed_bounds(
                    "mask input RGBA slice length does not match image dimensions",
                    None,
                    expected as u64,
                    s.len() as u64,
                ));
            }
            None
        };
        let w = width as usize;
        for (y, row_out) in out.chunks_mut(w).enumerate() {
            let row_src = src.map(|s| &s[y * w..(y + 1) * w]);
            self.eval_mask_row_dispatch(mask, 0, y as u32, row_src, row_out);
        }
        Ok(())
    }

    /// Evaluate `mask` in parallel across up to `max_workers` (capped at
    /// [`libimg_ops::MAX_GRADE_WORKERS`]) into a new `width × height` buffer
    /// plus its exact `256×256` [`libimg_ops::MaskTileSummary`], skipping
    /// provably empty analytical tiles in `O(1)` and honoring
    /// [`Self::simd_enabled`].
    pub fn eval_mask_with_summary_parallel(
        &self,
        mask: &libimg_ops::PreparedMask,
        width: u32,
        height: u32,
        rgba: Option<&[[f32; 4]]>,
        budget: &libimg_core::ResourceBudget,
        max_workers: Option<usize>,
    ) -> ImgResult<(Vec<f32>, libimg_ops::MaskTileSummary)> {
        mask.eval_with_summary_using(width, height, rgba, budget, max_workers, |x0, y, s, o| {
            self.eval_mask_row_dispatch(mask, x0, y, s, o);
        })
    }

    /// Refine `mask` guided by `guide` using the mask-sparse `256×256`
    /// halo-tiled parallel scheduler (`halo = 2 * params.radius`,
    /// `<= libimg_ops::MAX_GRADE_WORKERS` workers), skipping `Empty` halo tiles
    /// in `O(1)` (0-ULP bit-exact with
    /// [`libimg_ops::GuidedEdgeRefine::refine_rgba_f32`]).
    pub fn refine_mask_guided_sparse_parallel(
        &self,
        params: &libimg_ops::GuidedEdgeRefine,
        guide: &[[f32; 4]],
        mask: &[f32],
        summary: &libimg_ops::MaskTileSummary,
        budget: &libimg_core::ResourceBudget,
        max_workers: Option<usize>,
    ) -> ImgResult<(Vec<f32>, libimg_ops::SparseTileStats)> {
        params.refine_rgba_f32_sparse_parallel(guide, mask, summary, budget, max_workers)
    }

    #[inline]
    fn spatial_fx_kernels(&self) -> libimg_ops::SpatialFxKernels {
        #[cfg(feature = "simd")]
        if self.simd_enabled {
            return libimg_ops::SpatialFxKernels {
                convolve_sym_h: libimg_simd::convolve_sym_h_rgba_f32,
                convolve_sym_v: libimg_simd::convolve_sym_v_rgba_f32,
                median3x3_row: libimg_simd::median3x3_row_rgba_f32,
            };
        }
        libimg_ops::SpatialFxKernels::SAFE
    }

    /// Apply a [`libimg_ops::SpatialFx`] primitive over `dims = (width, height)`
    /// into a newly allocated buffer using halo-padded `256×256` tiles
    /// (`<= libimg_ops::MAX_GRADE_WORKERS` workers, optional
    /// [`libimg_ops::MaskTileSummary`] skip), honoring [`Self::simd_enabled`]
    /// (0-ULP bit-exact with [`libimg_ops::apply_spatial_fx_rgba_f32`]).
    pub fn apply_spatial_fx_rgba_f32(
        &self,
        dims: (u32, u32),
        src: &[[f32; 4]],
        fx: libimg_ops::SpatialFx,
        options: libimg_ops::SpatialFxOptions<'_>,
        budget: &libimg_core::ResourceBudget,
    ) -> ImgResult<(Vec<[f32; 4]>, libimg_ops::SparseTileStats)> {
        libimg_ops::apply_spatial_fx_rgba_f32_with_kernels(
            dims,
            src,
            fx,
            options,
            self.spatial_fx_kernels(),
            budget,
        )
    }

    /// Apply a [`libimg_ops::SpatialFx`] primitive over `dims = (width, height)`
    /// into caller-provided `out` (leaving `Empty` mask tiles untouched),
    /// honoring [`Self::simd_enabled`] (0-ULP bit-exact with
    /// [`libimg_ops::apply_spatial_fx_rgba_f32_into`]).
    pub fn apply_spatial_fx_rgba_f32_into(
        &self,
        dims: (u32, u32),
        src: &[[f32; 4]],
        out: &mut [[f32; 4]],
        fx: libimg_ops::SpatialFx,
        options: libimg_ops::SpatialFxOptions<'_>,
        budget: &libimg_core::ResourceBudget,
    ) -> ImgResult<libimg_ops::SparseTileStats> {
        libimg_ops::apply_spatial_fx_rgba_f32_into_with_kernels(
            dims,
            src,
            out,
            fx,
            options,
            self.spatial_fx_kernels(),
            budget,
        )
    }
}
