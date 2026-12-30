//! [`ImgContext`] execution context and tile/raster conversion helpers.

use std::fmt;
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;
use std::sync::{Arc, OnceLock};

use libimg_codec::stream::row_bytes_to_rgba_f32;
use libimg_codec::{
    CodecFormat, CodecPlugin, ContainerKind, DecodedImage, PreflightReport, PreflightedBytes,
    check_container_preflight, decode_format, direct_container_candidates,
    encode_format_with_budget, register_builtin_codecs, validate_plugin_image,
    validate_plugin_preflight,
};
use libimg_core::{
    ChannelLayout, CodecInfo, CodecOrigin, CodecRegistry, DecodeCapabilities, ImageSpec, ImgError,
    ImgResult, OpRegistry, ResourceBudget, SampleType, SeekTier, TileGridSpec,
};
use libimg_hal::{CpuBackend, ExecutionStats, SequentialExecutor, TileExecutor};
#[cfg(not(target_arch = "wasm32"))]
use libimg_io::FileSource;
use libimg_ir::{ImageViewF32Mut, MASK_TILE_EDGE, Mask, OpChain, register_builtin_ops};
use libimg_ops::SpatialOp;
use libimg_store::{ImageStore, RepKind, StorePool, TileCoord, TileData};
#[cfg(feature = "wgpu")]
use libimg_wgpu::{GpuStage, GpuTransferStats, WgpuBackend, lower_compiled_opchain};

use crate::pipeline::Pipeline;

pub(crate) const MAX_PLUGIN_ID_LEN: usize = 128;

#[derive(Clone)]
struct RegisteredPlugin {
    id: String,
    plugin: Arc<dyn CodecPlugin>,
}

impl fmt::Debug for RegisteredPlugin {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RegisteredPlugin")
            .field("id", &self.id)
            .field("plugin", &"<CodecPlugin>")
            .finish()
    }
}

pub(crate) fn validate_plugin_id(id: &str) -> ImgResult<()> {
    if id.is_empty() || id.len() > MAX_PLUGIN_ID_LEN {
        return Err(ImgError::malformed(
            format!("codec plugin id must be 1..={MAX_PLUGIN_ID_LEN} bytes"),
            None,
        ));
    }
    if id.starts_with('.') || id.chars().any(|c| c.is_whitespace() || c.is_control()) {
        return Err(ImgError::malformed(
            "codec plugin id must not start with '.' or contain whitespace/control characters",
            None,
        ));
    }
    Ok(())
}

/// Match [`CodecRegistry`]'s ordering: higher `priority` wins, then lexicographically smaller `id`.
#[inline]
fn ranks_before(a_priority: i32, a_id: &str, b_priority: i32, b_id: &str) -> bool {
    a_priority > b_priority || (a_priority == b_priority && a_id < b_id)
}

fn builtin_codecs() -> &'static CodecRegistry {
    static CODECS: OnceLock<CodecRegistry> = OnceLock::new();
    CODECS.get_or_init(|| {
        let mut registry = CodecRegistry::new();
        register_builtin_codecs(&mut registry).expect("built-in codec descriptors are valid");
        registry
    })
}

fn builtin_ops() -> &'static OpRegistry {
    static OPS: OnceLock<OpRegistry> = OnceLock::new();
    OPS.get_or_init(|| {
        let mut registry = OpRegistry::new();
        register_builtin_ops(&mut registry).expect("built-in operator descriptors are valid");
        registry
    })
}

/// Top-level execution context owning a shared [`ResourceBudget`], [`CodecRegistry`],
/// [`OpRegistry`], [`StorePool`], and [`CpuBackend`].
///
/// Built-in codec and operator registries are shared lazily and cloned only on mutation
/// ([`Self::codecs_mut`], [`Self::ops_mut`], [`Self::register_codec_plugin`],
/// [`Self::unregister_codec`]) so constructing a short-lived context for a single decode
/// avoids rebuilding dozens of registry descriptors.
#[derive(Debug, Clone)]
pub struct ImgContext {
    pub(crate) budget: ResourceBudget,
    codecs: Option<Box<CodecRegistry>>,
    plugins: Vec<RegisteredPlugin>,
    ops: Option<Box<OpRegistry>>,
    pool: Arc<StorePool>,
    backend: CpuBackend,
}

impl ImgContext {
    /// Create a new [`ImgContext`] with `budget`, exposing all built-in codecs and operators.
    pub fn new(budget: ResourceBudget) -> ImgResult<Self> {
        let pool = StorePool::from_budget(budget.clone())?;
        Ok(Self {
            budget,
            codecs: None,
            plugins: Vec::new(),
            ops: None,
            pool,
            backend: CpuBackend::new(),
        })
    }

    /// Create an [`ImgContext`] with [`ResourceBudget::default()`].
    pub fn default_context() -> ImgResult<Self> {
        Self::new(ResourceBudget::default())
    }

    #[inline]
    pub fn budget(&self) -> &ResourceBudget {
        &self.budget
    }

    #[inline]
    pub fn codecs(&self) -> &CodecRegistry {
        match &self.codecs {
            Some(codecs) => codecs,
            None => builtin_codecs(),
        }
    }

    #[inline]
    pub fn codecs_mut(&mut self) -> &mut CodecRegistry {
        self.codecs
            .get_or_insert_with(|| Box::new(builtin_codecs().clone()))
    }

    /// Register an executable [`CodecPlugin`] alongside its [`CodecInfo`] metadata descriptor.
    ///
    /// Rejects invalid IDs, invalid probes, duplicate IDs (call [`Self::unregister_codec`] first
    /// to replace an existing built-in or plugin), [`CodecOrigin::Builtin`] (reserved for
    /// compiled-in codecs), and descriptors with both `can_decode` and `can_encode` set to
    /// `false`.
    pub fn register_codec_plugin(
        &mut self,
        info: CodecInfo,
        plugin: Arc<dyn CodecPlugin>,
    ) -> ImgResult<()> {
        validate_plugin_id(&info.id)?;
        if info.origin == CodecOrigin::Builtin {
            return Err(ImgError::malformed(
                "codec plugin origin cannot be Builtin",
                None,
            ));
        }
        if !info.can_decode && !info.can_encode {
            return Err(ImgError::malformed(
                "codec plugin must enable can_decode or can_encode",
                None,
            ));
        }
        let id = info.id.clone();
        self.codecs_mut().register(info)?;
        // Drop any stale plugin entry left behind if the caller previously removed `id` via
        // `codecs_mut().unregister(...)` directly.
        self.plugins.retain(|entry| entry.id != id);
        self.plugins.push(RegisteredPlugin { id, plugin });
        Ok(())
    }

    /// Unregister a built-in or plugin codec by `id`, removing both its [`CodecRegistry`]
    /// metadata entry and any attached executable [`CodecPlugin`].
    pub fn unregister_codec(&mut self, id: &str) -> Option<CodecInfo> {
        self.plugins.retain(|entry| entry.id != id);
        self.codecs_mut().unregister(id)
    }

    #[inline]
    pub fn ops(&self) -> &OpRegistry {
        match &self.ops {
            Some(ops) => ops,
            None => builtin_ops(),
        }
    }

    #[inline]
    pub fn ops_mut(&mut self) -> &mut OpRegistry {
        self.ops
            .get_or_insert_with(|| Box::new(builtin_ops().clone()))
    }

    #[inline]
    pub fn pool(&self) -> &Arc<StorePool> {
        &self.pool
    }

    #[inline]
    pub fn backend(&self) -> CpuBackend {
        self.backend
    }

    pub fn set_backend(&mut self, backend: CpuBackend) {
        self.backend = backend;
    }

    /// Return `self` with isolated `libimg-simd` execution enabled or disabled on its
    /// [`CpuBackend`] (clamped to `false` when `libimg` is compiled without the `simd` feature).
    #[must_use]
    #[inline]
    pub fn with_simd_enabled(mut self, enabled: bool) -> Self {
        self.backend.set_simd_enabled(enabled);
        self
    }

    /// Enable or disable isolated `libimg-simd` kernel dispatch on this context's [`CpuBackend`]
    /// (clamped to `false` when `libimg` is compiled without the `simd` feature).
    #[inline]
    pub fn set_simd_enabled(&mut self, enabled: bool) {
        self.backend.set_simd_enabled(enabled);
    }

    /// Returns `true` when this context dispatches pixel conversions, `OpChain`s, mask blending,
    /// and separable blurs through `libimg-simd`.
    #[inline]
    pub const fn simd_enabled(&self) -> bool {
        self.backend.simd_enabled()
    }

    /// Convert `image` into normalized `[0.0, 1.0]` RGBA `f32` pixels, accelerating `U8` RGB/RGBA
    /// buffers via `self.backend` (SIMD when [`Self::simd_enabled`] is active, bit-exact LUT
    /// otherwise) and `U16` RGB/RGBA via reciprocal scaling, falling back to
    /// [`DecodedImage::to_rgba_f32`] for other formats.
    pub fn image_to_rgba_f32(&self, image: &DecodedImage) -> ImgResult<Vec<[f32; 4]>> {
        if !image.spec.format.is_planar {
            let st = image.spec.format.sample_type;
            let layout = image.spec.format.layout;
            if matches!(
                (st, layout),
                (
                    SampleType::U8 | SampleType::U16,
                    ChannelLayout::Rgb | ChannelLayout::Rgba
                )
            ) {
                let px_count = usize::try_from(image.spec.pixel_count()?)
                    .map_err(|_| ImgError::overflow("decoded_px_count_usize", None, None))?;
                let expected = image.spec.buffer_bytes()?;
                if image.data.len() != expected {
                    return Err(ImgError::malformed_bounds(
                        "decoded pixel buffer length mismatch",
                        None,
                        expected as u64,
                        image.data.len() as u64,
                    ));
                }
                let mut out = vec![[0.0f32; 4]; px_count];
                self.convert_fast_row_to_rgba_f32(&image.spec, &image.data, &mut out);
                return Ok(out);
            }
        }
        image.to_rgba_f32()
    }

    /// Convert only the validated sub-rectangle `(x, y, width, height)` of `image` into normalized
    /// RGBA `f32` pixels, avoiding full-frame conversion and an extra crop allocation.
    pub(crate) fn image_rect_to_rgba_f32(
        &self,
        image: &DecodedImage,
        rect: (u32, u32, u32, u32),
    ) -> ImgResult<Vec<[f32; 4]>> {
        let (x, y, width, height) = rect;
        if x == 0 && y == 0 && width == image.spec.width && height == image.spec.height {
            return self.image_to_rgba_f32(image);
        }
        if image.spec.format.is_planar {
            return Err(ImgError::unsupported(
                "to_rgba_f32 requires interleaved pixels",
                None,
            ));
        }
        let expected = image.spec.buffer_bytes()?;
        if image.data.len() != expected {
            return Err(ImgError::malformed_bounds(
                "decoded pixel buffer length mismatch",
                None,
                expected as u64,
                image.data.len() as u64,
            ));
        }
        let st = image.spec.format.sample_type;
        let layout = image.spec.format.layout;
        let is_fast = matches!(
            (st, layout),
            (
                SampleType::U8 | SampleType::U16,
                ChannelLayout::Rgb | ChannelLayout::Rgba
            )
        );
        let is_supported = is_fast
            || matches!(
                (st, layout),
                (
                    SampleType::U8 | SampleType::U16,
                    ChannelLayout::Gray | ChannelLayout::GrayAlpha
                ) | (SampleType::F32, ChannelLayout::Rgb | ChannelLayout::Rgba)
            );
        if !is_supported {
            return Err(ImgError::unsupported(
                format!("to_rgba_f32 does not support {st:?} {layout:?}"),
                None,
            ));
        }
        let mut row_spec = image.spec.clone();
        row_spec.width = width;
        row_spec.height = 1;
        let src_row_bytes = image.spec.row_bytes()?;
        let dst_row_bytes = row_spec.row_bytes()?;
        let bpp = image.spec.format.bytes_per_pixel()?;
        let x_byte = (x as usize) * bpp;
        let cw = width as usize;
        let ch = height as usize;
        let mut out = vec![[0.0f32; 4]; cw * ch];
        for row in 0..ch {
            let src_off = ((y as usize) + row) * src_row_bytes + x_byte;
            let src_row = &image.data[src_off..src_off + dst_row_bytes];
            let dst_row = &mut out[row * cw..(row + 1) * cw];
            if is_fast {
                self.convert_fast_row_to_rgba_f32(&image.spec, src_row, dst_row);
            } else {
                row_bytes_to_rgba_f32(&row_spec, src_row, dst_row)?;
            }
        }
        Ok(out)
    }

    /// Copy a validated crop rectangle directly from raw interleaved bytes when
    /// `to_rgba_f32 -> from_rgba_f32` is an exact byte identity for `image.spec.format`.
    pub(crate) fn try_crop_image_bytes(
        &self,
        image: &DecodedImage,
        out_spec: &ImageSpec,
        x: u32,
        y: u32,
    ) -> ImgResult<Option<DecodedImage>> {
        let fmt = image.spec.format;
        if fmt.is_planar {
            return Ok(None);
        }
        let exact_identity = match (fmt.sample_type, fmt.layout) {
            (
                SampleType::U8,
                ChannelLayout::Gray
                | ChannelLayout::GrayAlpha
                | ChannelLayout::Rgb
                | ChannelLayout::Rgba,
            ) => true,
            (
                SampleType::U16,
                ChannelLayout::Gray
                | ChannelLayout::GrayAlpha
                | ChannelLayout::Rgb
                | ChannelLayout::Rgba,
            ) => fmt.bit_depth.bits() == 16,
            (SampleType::F32, ChannelLayout::Rgb | ChannelLayout::Rgba) => true,
            _ => false,
        };
        if !exact_identity {
            return Ok(None);
        }
        let expected = image.spec.buffer_bytes()?;
        if image.data.len() != expected {
            return Err(ImgError::malformed_bounds(
                "decoded pixel buffer length mismatch",
                None,
                expected as u64,
                image.data.len() as u64,
            ));
        }
        let src_row_bytes = image.spec.row_bytes()?;
        let dst_row_bytes = out_spec.row_bytes()?;
        let x_byte = (x as usize) * fmt.bytes_per_pixel()?;
        let ch = out_spec.height as usize;
        let mut data = Vec::with_capacity(out_spec.buffer_bytes()?);
        if x == 0 && dst_row_bytes == src_row_bytes {
            let start = (y as usize) * src_row_bytes;
            data.extend_from_slice(&image.data[start..start + ch * dst_row_bytes]);
        } else {
            for row in 0..ch {
                let start = ((y as usize) + row) * src_row_bytes + x_byte;
                data.extend_from_slice(&image.data[start..start + dst_row_bytes]);
            }
        }
        DecodedImage::new(out_spec.clone(), image.capabilities, data).map(Some)
    }

    #[inline]
    pub(crate) const fn is_fast_rgb_spec(spec: &ImageSpec) -> bool {
        !spec.format.is_planar
            && matches!(
                (spec.format.sample_type, spec.format.layout),
                (
                    SampleType::U8 | SampleType::U16,
                    ChannelLayout::Rgb | ChannelLayout::Rgba
                )
            )
    }

    #[inline]
    pub(crate) fn convert_fast_row_to_rgba_f32(
        &self,
        spec: &ImageSpec,
        src: &[u8],
        dst: &mut [[f32; 4]],
    ) {
        match (spec.format.sample_type, spec.format.layout) {
            (SampleType::U8, ChannelLayout::Rgba) => self.backend.rgba_u8_to_f32(src, dst),
            (SampleType::U8, ChannelLayout::Rgb) => self.backend.rgb_u8_to_rgba_f32(src, dst),
            (SampleType::U16, ChannelLayout::Rgb) => {
                let scale = f32::from(
                    (1u32 << spec.format.bit_depth.bits().min(16)).saturating_sub(1) as u16,
                );
                let (chunks, _) = src.as_chunks::<6>();
                for (c, out) in chunks.iter().zip(dst.iter_mut()) {
                    *out = [
                        f32::from(u16::from_ne_bytes([c[0], c[1]])) / scale,
                        f32::from(u16::from_ne_bytes([c[2], c[3]])) / scale,
                        f32::from(u16::from_ne_bytes([c[4], c[5]])) / scale,
                        1.0,
                    ];
                }
            }
            (SampleType::U16, ChannelLayout::Rgba) => {
                let scale = f32::from(
                    (1u32 << spec.format.bit_depth.bits().min(16)).saturating_sub(1) as u16,
                );
                let (chunks, _) = src.as_chunks::<8>();
                for (c, out) in chunks.iter().zip(dst.iter_mut()) {
                    *out = [
                        f32::from(u16::from_ne_bytes([c[0], c[1]])) / scale,
                        f32::from(u16::from_ne_bytes([c[2], c[3]])) / scale,
                        f32::from(u16::from_ne_bytes([c[4], c[5]])) / scale,
                        f32::from(u16::from_ne_bytes([c[6], c[7]])) / scale,
                    ];
                }
            }
            _ => unreachable!("guarded by caller"),
        }
    }

    #[inline]
    pub(crate) fn convert_fast_row_from_rgba_f32(
        &self,
        spec: &ImageSpec,
        rgba: &[[f32; 4]],
        dst: &mut [u8],
    ) {
        match (spec.format.sample_type, spec.format.layout) {
            (SampleType::U8, ChannelLayout::Rgba) => {
                self.backend.rgba_f32_to_u8(rgba, dst);
            }
            (SampleType::U8, ChannelLayout::Rgb) => {
                self.backend.rgba_f32_to_rgb_u8(rgba, dst);
            }
            (SampleType::U16, ChannelLayout::Rgb) => {
                let bits = spec.format.bit_depth.bits().min(16);
                let max_v = ((1u32 << bits) - 1) as u16;
                let scale = f32::from(max_v);
                let (chunks, _) = dst.as_chunks_mut::<6>();
                for (p, out) in rgba.iter().zip(chunks.iter_mut()) {
                    let r = quantize_unorm16_fast(p[0], scale, max_v).to_ne_bytes();
                    let g = quantize_unorm16_fast(p[1], scale, max_v).to_ne_bytes();
                    let b = quantize_unorm16_fast(p[2], scale, max_v).to_ne_bytes();
                    *out = [r[0], r[1], g[0], g[1], b[0], b[1]];
                }
            }
            (SampleType::U16, ChannelLayout::Rgba) => {
                let bits = spec.format.bit_depth.bits().min(16);
                let max_v = ((1u32 << bits) - 1) as u16;
                let scale = f32::from(max_v);
                let (chunks, _) = dst.as_chunks_mut::<8>();
                for (p, out) in rgba.iter().zip(chunks.iter_mut()) {
                    let r = quantize_unorm16_fast(p[0], scale, max_v).to_ne_bytes();
                    let g = quantize_unorm16_fast(p[1], scale, max_v).to_ne_bytes();
                    let b = quantize_unorm16_fast(p[2], scale, max_v).to_ne_bytes();
                    let a = quantize_unorm16_fast(p[3], scale, max_v).to_ne_bytes();
                    *out = [r[0], r[1], g[0], g[1], b[0], b[1], a[0], a[1]];
                }
            }
            _ => unreachable!("guarded by caller"),
        }
    }

    /// Reconstruct a [`DecodedImage`] with `target_spec` from normalized RGBA `f32` pixels,
    /// accelerating `U8` RGB/RGBA quantization via `self.backend` and `U16` RGB/RGBA without
    /// per-channel `roundf` calls, falling back to [`DecodedImage::from_rgba_f32`] otherwise.
    pub fn image_from_rgba_f32(
        &self,
        target_spec: ImageSpec,
        capabilities: DecodeCapabilities,
        rgba: &[[f32; 4]],
    ) -> ImgResult<DecodedImage> {
        if !target_spec.format.is_planar {
            let st = target_spec.format.sample_type;
            let layout = target_spec.format.layout;
            if matches!(
                (st, layout),
                (
                    SampleType::U8 | SampleType::U16,
                    ChannelLayout::Rgb | ChannelLayout::Rgba
                )
            ) {
                let px_count = usize::try_from(target_spec.pixel_count()?)
                    .map_err(|_| ImgError::overflow("from_rgba_f32_px_usize", None, None))?;
                if rgba.len() != px_count {
                    return Err(ImgError::malformed_bounds(
                        "RGBA f32 slice length mismatch",
                        None,
                        px_count as u64,
                        rgba.len() as u64,
                    ));
                }
                let mut data = vec![0u8; target_spec.buffer_bytes()?];
                self.convert_fast_row_from_rgba_f32(&target_spec, rgba, &mut data);
                return DecodedImage::new(target_spec, capabilities, data);
            }
        }
        DecodedImage::from_rgba_f32(target_spec, capabilities, rgba)
    }

    /// Start a fluent [`Pipeline`] over `image` executing under this context's
    /// [`ResourceBudget`] and [`CpuBackend`].
    #[must_use]
    #[inline]
    pub fn pipeline<'a>(&'a self, image: &'a DecodedImage) -> Pipeline<'a> {
        Pipeline::with_context(self, image)
    }

    /// Run zero-pixel `B1–B10` container preflight on `src` under `self.budget`.
    ///
    /// When a registered [`CodecPlugin`] with `can_decode = true` outranks any matching built-in
    /// decoder and matches `src`, its [`CodecPlugin::preflight`] is invoked after host `B1–B10`
    /// preflight and validated on the host via [`validate_plugin_preflight`].
    pub fn probe(&self, src: &[u8]) -> ImgResult<PreflightReport> {
        let report = check_container_preflight(src, &self.budget)?;
        if !self.plugins.is_empty()
            && let Some(plugin) = self.winning_plugin_for(report.container, src)
        {
            return self.preflight_with_plugin(plugin, src);
        }
        Ok(report)
    }

    /// Open `path` via [`FileSource`] and decode it through [`Self::decode_source`], enforcing
    /// `self.budget` (including `max_bytes_read`) before buffering or allocating pixels.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn open(&self, path: impl AsRef<Path>) -> ImgResult<DecodedImage> {
        let source = FileSource::open(path)?;
        let (decoded, _io) = self.decode_source(&source)?;
        Ok(decoded)
    }

    /// Probe container magic via the registered [`CodecRegistry`] (and any runtime
    /// [`CodecPlugin`]s in descending priority order, then lexicographically by `id`), run
    /// `B1–B10` preflight, and decode bytes under `self.budget`.
    pub fn decode_bytes(&self, src: &[u8]) -> ImgResult<DecodedImage> {
        let checked = PreflightedBytes::check(src, &self.budget)?;
        if self.codecs.is_none() && self.plugins.is_empty() {
            if let Some(fmt) = self.resolve_default_builtin_format(&checked, src) {
                return self.decode_preflighted(checked, fmt);
            }
            return Err(ImgError::unsupported(
                "no registered enabled decoder matched input bytes",
                None,
            ));
        }
        let builtin = self.resolve_builtin_decoder(checked.report().container, src);
        if !self.plugins.is_empty()
            && let Some(plugin) = self.select_winning_plugin(builtin, src)
        {
            return self.decode_with_plugin(plugin, src);
        }
        if let Some((fmt, _)) = builtin {
            return self.decode_preflighted(checked, fmt);
        }
        Err(ImgError::unsupported(
            "no registered enabled decoder matched input bytes",
            None,
        ))
    }

    #[inline]
    fn decode_preflighted(
        &self,
        checked: PreflightedBytes<'_>,
        fmt: CodecFormat,
    ) -> ImgResult<DecodedImage> {
        #[cfg(feature = "simd")]
        if self.simd_enabled() {
            return checked.decode_format_with_simd(fmt, true);
        }
        checked.decode_format(fmt)
    }

    /// Decode bytes explicitly using a registered codec `id` (either a runtime [`CodecPlugin`]
    /// or a built-in [`CodecFormat`] ID/alias) under `self.budget`.
    ///
    /// Plugin outputs are validated against `self.budget` (dimensions, pixel buffer length,
    /// metadata/gain-map totals, live bytes, and decompression ratio) before returning.
    pub fn decode_bytes_as_id(&self, src: &[u8], id: &str) -> ImgResult<DecodedImage> {
        if let Some((info, plugin)) = self.active_plugin(id) {
            return self.decode_with_named_plugin(id, info, plugin, src);
        }
        if let Some(fmt) = CodecFormat::from_id(id) {
            if let Some((info, plugin)) = self.active_plugin(fmt.id()) {
                return self.decode_with_named_plugin(id, info, plugin, src);
            }
            return match self.codecs().get(fmt.id()) {
                Some(info) if info.can_decode => self.decode_bytes_as(src, fmt),
                Some(_) => Err(ImgError::unsupported(
                    format!("codec `{id}` does not support decoding"),
                    None,
                )),
                None => Err(ImgError::unsupported(
                    format!("codec `{id}` is not registered"),
                    None,
                )),
            };
        }
        Err(ImgError::unsupported(
            format!("unsupported image format `{id}`"),
            None,
        ))
    }

    /// Encode `image` explicitly using a registered codec `id` (either a runtime [`CodecPlugin`]
    /// or a built-in [`CodecFormat`] ID/alias).
    ///
    /// For runtime plugins, `image` is validated against `self.budget` before invoking
    /// [`CodecPlugin::encode`], and the returned byte buffer length is checked against
    /// [`ResourceBudget::check_alloc_bytes`].
    pub fn encode_bytes_as_id(&self, image: &DecodedImage, id: &str) -> ImgResult<Vec<u8>> {
        if let Some((info, plugin)) = self.active_plugin(id) {
            return self.encode_with_named_plugin(id, info, plugin, image);
        }
        if let Some(fmt) = CodecFormat::from_id(id) {
            if let Some((info, plugin)) = self.active_plugin(fmt.id()) {
                return self.encode_with_named_plugin(id, info, plugin, image);
            }
            return match self.codecs().get(fmt.id()) {
                Some(info) if info.can_encode => self.encode_bytes(image, fmt),
                Some(_) => Err(ImgError::unsupported(
                    format!("codec `{id}` does not support encoding"),
                    None,
                )),
                None => Err(ImgError::unsupported(
                    format!("codec `{id}` is not registered"),
                    None,
                )),
            };
        }
        Err(ImgError::unsupported(
            format!("unsupported image format `{id}`"),
            None,
        ))
    }

    #[inline]
    pub(crate) fn has_plugins(&self) -> bool {
        !self.plugins.is_empty()
    }

    fn active_plugin(&self, id: &str) -> Option<(&CodecInfo, &dyn CodecPlugin)> {
        if self.plugins.is_empty() {
            return None;
        }
        let entry = self.plugins.iter().find(|entry| entry.id == id)?;
        let info = self.codecs().get(id)?;
        (info.origin != CodecOrigin::Builtin).then_some((info, entry.plugin.as_ref()))
    }

    #[inline]
    fn has_active_plugin(&self, id: &str) -> bool {
        self.active_plugin(id).is_some()
    }

    #[inline]
    fn builtin_decoder_info(&self, id: &str) -> Option<&CodecInfo> {
        self.codecs()
            .get(id)
            .filter(|info| info.can_decode && !self.has_active_plugin(id))
    }

    #[cfg(all(feature = "tiff", any(feature = "dng", feature = "raw")))]
    #[inline]
    pub(crate) fn codec_can_decode(&self, id: &str) -> bool {
        self.codecs().get(id).is_some_and(|info| info.can_decode)
    }

    #[cfg(feature = "tiff")]
    #[inline]
    pub(crate) fn builtin_can_decode(&self, id: &str) -> bool {
        self.builtin_decoder_info(id).is_some()
    }

    /// Zero-allocation fast path for [`Self::resolve_builtin_decoder`] when neither the built-in
    /// [`CodecRegistry`] nor the plugin list has been modified.
    fn resolve_default_builtin_format(
        &self,
        checked: &PreflightedBytes<'_>,
        src: &[u8],
    ) -> Option<CodecFormat> {
        checked.resolve_format().or_else(|| {
            self.resolve_builtin_decoder(checked.report().container, src)
                .map(|(fmt, _)| fmt)
        })
    }

    fn resolve_builtin_decoder(
        &self,
        container: ContainerKind,
        src: &[u8],
    ) -> Option<(CodecFormat, &CodecInfo)> {
        // Route shared TIFF (vendor RAW -> DNG -> TIFF), footer-sniffed TGA 2.0,
        // multi-magic HDR, multi-brand ISOBMFF/AVIF, and non-TIFF camera RAW via
        // the static descriptor registry before generic magic-byte fallback.
        for desc in direct_container_candidates(container, src) {
            if let Some(info) = self.builtin_decoder_info(desc.id) {
                return Some((desc.format, info));
            }
        }
        self.resolve_probed_builtin(src)
    }

    fn resolve_probed_builtin(&self, src: &[u8]) -> Option<(CodecFormat, &CodecInfo)> {
        for info in self.codecs().probe_bytes(src) {
            if info.can_decode
                && !self.has_active_plugin(&info.id)
                && let Some(fmt) = CodecFormat::from_id(&info.id)
                && fmt.as_descriptor().allow_magic_probe_fallback
            {
                return Some((fmt, info));
            }
        }
        None
    }

    #[cfg(any(
        feature = "png",
        feature = "pnm",
        feature = "qoi",
        feature = "farbfeld"
    ))]
    pub(crate) fn resolve_probed_format(&self, src: &[u8]) -> Option<CodecFormat> {
        self.resolve_probed_builtin(src).map(|(fmt, _)| fmt)
    }

    pub(crate) fn winning_plugin_for(
        &self,
        container: ContainerKind,
        head: &[u8],
    ) -> Option<&dyn CodecPlugin> {
        if self.plugins.is_empty() {
            return None;
        }
        let builtin = self.resolve_builtin_decoder(container, head);
        self.select_winning_plugin(builtin, head)
    }

    fn select_winning_plugin(
        &self,
        builtin: Option<(CodecFormat, &CodecInfo)>,
        head: &[u8],
    ) -> Option<&dyn CodecPlugin> {
        let mut candidates: Vec<(&CodecInfo, &dyn CodecPlugin)> = self
            .plugins
            .iter()
            .filter_map(|entry| {
                let info = self.codecs().get(&entry.id)?;
                if info.origin == CodecOrigin::Builtin || !info.can_decode {
                    return None;
                }
                if let Some((_, b)) = builtin
                    && !ranks_before(info.priority, &info.id, b.priority, &b.id)
                {
                    return None;
                }
                Some((info, entry.plugin.as_ref()))
            })
            .collect();
        candidates.sort_by(|a, b| {
            b.0.priority
                .cmp(&a.0.priority)
                .then_with(|| a.0.id.cmp(&b.0.id))
        });
        candidates
            .into_iter()
            .find_map(|(_, plugin)| plugin.probe(head).then_some(plugin))
    }

    /// Returns `true` when an active decoding plugin outranks `builtin_id` and either matches
    /// `head` or declares a magic window extending beyond the already-read `head` prefix.
    #[cfg(any(
        feature = "png",
        feature = "pnm",
        feature = "qoi",
        feature = "farbfeld",
        feature = "tiff"
    ))]
    pub(crate) fn plugin_may_override_builtin(&self, builtin_id: &str, head: &[u8]) -> bool {
        if self.plugins.is_empty() {
            return false;
        }
        let Some(builtin) = self.builtin_decoder_info(builtin_id) else {
            return true;
        };
        let head_len = head.len() as u64;
        self.plugins.iter().any(|entry| {
            let Some(info) = self.codecs().get(&entry.id) else {
                return false;
            };
            if info.origin == CodecOrigin::Builtin
                || !info.can_decode
                || !ranks_before(info.priority, &info.id, builtin.priority, &builtin.id)
            {
                return false;
            }
            let magic_end = info
                .probe
                .magic_offset
                .saturating_add(info.probe.magic_bytes.len() as u64);
            magic_end > head_len || entry.plugin.probe(head)
        })
    }

    pub(crate) fn preflight_with_plugin(
        &self,
        plugin: &dyn CodecPlugin,
        src: &[u8],
    ) -> ImgResult<PreflightReport> {
        let report = plugin.preflight(src, &self.budget)?;
        validate_plugin_preflight(&report, &self.budget)?;
        Ok(report)
    }

    fn decode_with_plugin(&self, plugin: &dyn CodecPlugin, src: &[u8]) -> ImgResult<DecodedImage> {
        let image = plugin.decode(src, &self.budget)?;
        validate_plugin_image(&image, &self.budget)?;
        let gain_map_bytes = image
            .gain_map
            .as_ref()
            .map_or(0, |gm| gm.image_data.len() as u64);
        let decompressed_bytes = (image.data.len() as u64).saturating_add(gain_map_bytes);
        self.budget
            .check_decompressed_ratio(src.len() as u64, decompressed_bytes)?;
        Ok(image)
    }

    fn decode_with_named_plugin(
        &self,
        id: &str,
        info: &CodecInfo,
        plugin: &dyn CodecPlugin,
        src: &[u8],
    ) -> ImgResult<DecodedImage> {
        if !info.can_decode {
            return Err(ImgError::unsupported(
                format!("codec `{id}` does not support decoding"),
                None,
            ));
        }
        check_container_preflight(src, &self.budget)?;
        self.decode_with_plugin(plugin, src)
    }

    fn encode_with_named_plugin(
        &self,
        id: &str,
        info: &CodecInfo,
        plugin: &dyn CodecPlugin,
        image: &DecodedImage,
    ) -> ImgResult<Vec<u8>> {
        if !info.can_encode {
            return Err(ImgError::unsupported(
                format!("codec `{id}` does not support encoding"),
                None,
            ));
        }
        validate_plugin_image(image, &self.budget)?;
        let encoded = plugin.encode(image, &self.budget)?;
        self.budget.check_alloc_bytes(encoded.len() as u64)?;
        Ok(encoded)
    }

    /// Decode bytes explicitly using `format` under `self.budget`.
    pub fn decode_bytes_as(&self, src: &[u8], format: CodecFormat) -> ImgResult<DecodedImage> {
        #[cfg(feature = "simd")]
        if self.simd_enabled() && format.as_descriptor().supports_simd_decode() {
            return PreflightedBytes::check(src, &self.budget)?
                .decode_format_with_simd(format, true);
        }
        decode_format(src, format, &self.budget)
    }

    /// Encode a [`DecodedImage`] using `format`.
    pub fn encode_bytes(&self, image: &DecodedImage, format: CodecFormat) -> ImgResult<Vec<u8>> {
        #[cfg(all(feature = "jpeg_encode", not(target_arch = "wasm32")))]
        if format == CodecFormat::Jpeg && self.simd_enabled() {
            return libimg_codec::encode_jpeg_with_simd(
                &image.spec,
                &image.data,
                libimg_codec::JpegEncodeOptions::default(),
                image
                    .gain_map
                    .as_ref()
                    .filter(|gm| gm.image_format == libimg_codec::GainMapImageFormat::Jpeg),
                &self.budget,
                true,
            );
        }
        #[cfg(all(feature = "png", not(target_arch = "wasm32")))]
        if format == CodecFormat::Png && self.simd_enabled() {
            return libimg_codec::encode_png_with_simd(&image.spec, &image.data, true);
        }
        #[cfg(all(feature = "avif", not(target_arch = "wasm32")))]
        if format == CodecFormat::Avif && self.simd_enabled() {
            let mut opts = libimg_codec::AvifEncodeOptions::default();
            if image.spec.format.sample_type == libimg_core::SampleType::U16 {
                opts.bit_depth = libimg_codec::AvifBitDepth::Ten;
            }
            return libimg_codec::encode_avif_with_simd(
                &image.spec,
                &image.data,
                opts,
                image.gain_map.as_ref(),
                &self.budget,
                true,
            );
        }
        encode_format_with_budget(image, format, &self.budget)
    }

    /// Decode all frames or pages (`GIF`, `APNG`/`PNG`, `WebP`, `AVIF`/`avis`, multi-page `TIFF`)
    /// from `src` under `self.budget`.
    pub fn decode_frames(&self, src: &[u8]) -> ImgResult<libimg_codec::ImageSequence> {
        #[cfg(all(
            feature = "simd",
            any(
                feature = "png",
                feature = "webp",
                feature = "avif",
                all(feature = "gif", not(target_arch = "wasm32"))
            )
        ))]
        if self.simd_enabled() {
            return libimg_codec::sequence::decode_frames_with_simd(src, &self.budget, true);
        }
        libimg_codec::decode_frames(src, &self.budget)
    }

    /// Decode all frames or pages from any [`libimg_io::ByteSource`] under `self.budget`.
    pub fn decode_frames_source<S: libimg_io::ByteSource + ?Sized>(
        &self,
        source: &S,
    ) -> ImgResult<(libimg_codec::ImageSequence, libimg_io::IoSnapshot)> {
        #[cfg(all(
            feature = "simd",
            any(feature = "png", feature = "webp", feature = "avif")
        ))]
        if self.simd_enabled() {
            return libimg_codec::sequence::decode_frames_source_with_simd(
                source,
                &self.budget,
                true,
            );
        }
        libimg_codec::decode_frames_source(source, &self.budget)
    }

    /// Decode a vendor camera RAW CFA mosaic from any [`libimg_io::ByteSource`] under
    /// `self.budget`, honoring [`Self::simd_enabled`] and dispatching eligible seekable
    /// multi-tile/multi-strip work (Sony ARW, Nikon NEF, and Fujifilm RAF) through `executor`
    /// (e.g. [`SequentialExecutor`] or `RayonExecutor` under `feature = "parallel"`).
    pub fn decode_camera_raw_source_with<
        S: libimg_io::ByteSource + ?Sized,
        E: TileExecutor + ?Sized,
    >(
        &self,
        source: &S,
        executor: &E,
    ) -> ImgResult<libimg_raw::CameraRawImage> {
        let run = |bands: &mut [&mut [u16]], task: &libimg_raw::RawBandTask<'_>| {
            executor.try_for_each_mut_band(bands, &|idx, band| task(idx, band))
        };
        libimg_raw::decode_camera_raw_source_with_bands(
            source,
            &self.budget,
            self.simd_enabled(),
            executor.max_workers(),
            Some(&run),
        )
    }

    /// Decode an integer Bayer CFA DNG from any [`libimg_io::ByteSource`] under `self.budget`,
    /// honoring [`Self::simd_enabled`] and dispatching eligible seekable multi-tile/multi-strip
    /// LJPEG/Deflate/uncompressed work through `executor`.
    pub fn decode_dng_source_with<S: libimg_io::ByteSource + ?Sized, E: TileExecutor + ?Sized>(
        &self,
        source: &S,
        executor: &E,
    ) -> ImgResult<libimg_raw::DngImage> {
        let run = |bands: &mut [&mut [u16]], task: &libimg_raw::RawBandTask<'_>| {
            executor.try_for_each_mut_band(bands, &|idx, band| task(idx, band))
        };
        libimg_raw::decode_dng_source_with_bands(
            source,
            &self.budget,
            self.simd_enabled(),
            executor.max_workers(),
            Some(&run),
        )
    }

    /// Decode any supported DNG (integer CFA, floating-point `16`/`24`/`32`-bit CFA, or
    /// 1-/3-channel `LinearRaw`) from any [`libimg_io::ByteSource`] under `self.budget`,
    /// honoring [`Self::simd_enabled`] and dispatching eligible seekable multi-tile/multi-strip
    /// LJPEG/Deflate/uncompressed work through `executor`.
    pub fn decode_dng_any_source_with<
        S: libimg_io::ByteSource + ?Sized,
        E: TileExecutor + ?Sized,
    >(
        &self,
        source: &S,
        executor: &E,
    ) -> ImgResult<libimg_raw::DngAnyImage> {
        let run_u16 = |bands: &mut [&mut [u16]], task: &libimg_raw::RawBandTask<'_>| {
            executor.try_for_each_mut_band(bands, &|idx, band| task(idx, band))
        };
        let run_f32 = |bands: &mut [&mut [f32]], task: &libimg_raw::RawF32BandTask<'_>| {
            executor.try_for_each_mut_band(bands, &|idx, band| task(idx, band))
        };
        libimg_raw::decode_dng_any_source_with_bands(
            source,
            &self.budget,
            self.simd_enabled(),
            executor.max_workers(),
            libimg_raw::DngBandExecutors {
                u16_exec: Some(&run_u16),
                f32_exec: Some(&run_f32),
            },
        )
    }

    /// Demosaic a 6×6 X-Trans [`libimg_raw::RawMosaicBuffer`] under `self.budget`, honoring
    /// [`Self::simd_enabled`] and dispatching budget-capped row bands through `executor`.
    pub fn demosaic_xtrans_with<E: TileExecutor + ?Sized>(
        &self,
        mosaic: &libimg_raw::RawMosaicBuffer,
        algorithm: libimg_raw::DemosaicAlgorithm,
        executor: &E,
    ) -> ImgResult<Vec<[f32; 4]>> {
        let run_f32 = |bands: &mut [&mut [f32]], task: &libimg_raw::RawF32BandTask<'_>| {
            executor.try_for_each_mut_band(bands, &|idx, band| task(idx, band))
        };
        libimg_raw::demosaic_xtrans_with_bands(
            mosaic,
            algorithm,
            &self.budget,
            self.simd_enabled(),
            executor.max_workers(),
            Some(&run_f32),
        )
    }

    /// Encode a multi-frame or multi-page [`libimg_codec::ImageSequence`] into `format` under
    /// `self.budget`.
    pub fn encode_frames(
        &self,
        sequence: &libimg_codec::ImageSequence,
        format: CodecFormat,
    ) -> ImgResult<Vec<u8>> {
        #[cfg(all(feature = "simd", not(target_arch = "wasm32")))]
        if self.simd_enabled() {
            return libimg_codec::encode_frames_with_simd(sequence, format, &self.budget, true);
        }
        libimg_codec::encode_frames_with_budget(sequence, format, &self.budget)
    }

    /// Encode `image` and write it to `path`, inferring the format from `path`'s extension via
    /// [`CodecFormat::from_path`].
    ///
    /// Encoding completes before `path` is opened so unsupported formats or extensions never
    /// create or truncate the destination file.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn save(&self, image: &DecodedImage, path: impl AsRef<Path>) -> ImgResult<()> {
        let path = path.as_ref();
        let format = CodecFormat::from_path(path)?;
        self.save_as(image, path, format)
    }

    /// Encode `image` using `format` and write the resulting bytes to `path`.
    ///
    /// Encoding completes before `path` is opened so encode errors never create or truncate the
    /// destination file.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn save_as(
        &self,
        image: &DecodedImage,
        path: impl AsRef<Path>,
        format: CodecFormat,
    ) -> ImgResult<()> {
        let encoded = self.encode_bytes(image, format)?;
        std::fs::write(path, encoded)?;
        Ok(())
    }

    /// Populate a `64x64`-tiled [`ImageStore`] backed by `self.pool` from `image`.
    pub fn store_from_decoded(&self, image: &DecodedImage) -> ImgResult<ImageStore> {
        let mut spec = image.spec.clone();
        spec.tile_grid = Some(TileGridSpec::default());
        let store = ImageStore::with_pool(spec.clone(), Arc::clone(&self.pool))?;

        let rep = if matches!(spec.format.layout, ChannelLayout::Cfa { .. }) {
            RepKind::CfaMosaic
        } else {
            RepKind::Interleaved
        };
        let (cols, rows) = store.grid_dims();
        let grid = store.grid();

        for ty in 0..rows {
            for tx in 0..cols {
                let coord = TileCoord::new(tx, ty);
                let rect = coord.pixel_rect(&spec, &grid)?;
                let tile_data = extract_tile_data(&image.data, &spec, rect)?;
                store.seed_source_tile(rep, coord, tile_data)?;
            }
        }
        Ok(store)
    }

    /// Reconstruct a contiguous interleaved [`DecodedImage`] from `store` in representation `rep`.
    pub fn decoded_from_store(&self, store: &ImageStore, rep: RepKind) -> ImgResult<DecodedImage> {
        if matches!(rep, RepKind::Planar | RepKind::Pyramid) {
            return Err(ImgError::unsupported(
                format!(
                    "decoded_from_store produces an interleaved DecodedImage and does not accept {rep:?}; use RepKind::Interleaved, RepKind::Tiled, or RepKind::CfaMosaic"
                ),
                None,
            ));
        }
        let spec = store.spec().clone();
        self.budget.check_spec(&spec)?;
        let out_bytes = spec.buffer_bytes()?;
        let mut out = vec![0u8; out_bytes];
        let (cols, rows) = store.grid_dims();
        let grid = store.grid();

        for ty in 0..rows {
            for tx in 0..cols {
                let coord = TileCoord::new(tx, ty);
                let rect = coord.pixel_rect(&spec, &grid)?;
                let tile = store.read_tile(rep, coord)?;
                write_tile_to_raster(&tile, &mut out, &spec, rect)?;
            }
        }

        let capabilities = DecodeCapabilities {
            seek_tier: SeekTier::TierATile2D,
            supports_roi: true,
            supports_streaming: true,
            max_bit_depth: spec.format.bit_depth.bits(),
            ..DecodeCapabilities::default()
        }
        .with_normalized_tile_grid(cols, rows);

        DecodedImage::new(spec, capabilities, out)
    }

    /// Execute a fused [`OpChain`] masked by `mask` over `image` using [`SequentialExecutor`],
    /// preserving `image.spec` pixel format.
    pub fn execute_masked_pipeline(
        &self,
        image: &DecodedImage,
        mask: &Mask,
        chain: &OpChain,
    ) -> ImgResult<(DecodedImage, ExecutionStats)> {
        self.execute_masked_pipeline_with(image, mask, chain, &SequentialExecutor::new())
    }

    /// Execute a fused [`OpChain`] masked by `mask` over `image` using a custom [`TileExecutor`],
    /// preserving `image.spec` pixel format.
    pub fn execute_masked_pipeline_with<E: TileExecutor + ?Sized>(
        &self,
        image: &DecodedImage,
        mask: &Mask,
        chain: &OpChain,
        executor: &E,
    ) -> ImgResult<(DecodedImage, ExecutionStats)> {
        if (image.spec.width, image.spec.height) != mask.dims() {
            return Err(ImgError::malformed(
                format!(
                    "image dims ({}x{}) do not match mask dims ({}x{})",
                    image.spec.width,
                    image.spec.height,
                    mask.width(),
                    mask.height()
                ),
                None,
            ));
        }
        self.budget.check_spec(&image.spec)?;
        let rgba_f32_bytes =
            image.spec.pixel_count()?.checked_mul(16).ok_or_else(|| {
                ImgError::overflow("execute_masked_pipeline_rgba_f32", None, None)
            })?;
        self.budget.check_alloc_bytes(rgba_f32_bytes)?;
        let compiled = chain.compile_with_budget(&self.budget)?;
        let mut rgba = self.image_to_rgba_f32(image)?;
        let mut view = ImageViewF32Mut::new(image.spec.width, image.spec.height, &mut rgba)?;
        let stats = self
            .backend
            .execute_opchain_f32(&mut view, mask, &compiled, executor)?;
        let mut out = self.image_from_rgba_f32(image.spec.clone(), image.capabilities, &rgba)?;
        out.gain_map = image.gain_map.clone();
        Ok((out, stats))
    }

    /// Execute a fused [`OpChain`] (optionally masked by `mask`) on `gpu` with GPU-resident
    /// ping-pong storage buffers and a single final readback, honoring `self.budget` and
    /// preserving `image.spec` pixel format (`Rgb8`/`Rgba8` pack directly on-device).
    #[cfg(feature = "wgpu")]
    pub fn execute_wgpu_masked_pipeline(
        &self,
        gpu: &WgpuBackend,
        image: &DecodedImage,
        mask: &Mask,
        chain: &OpChain,
    ) -> ImgResult<(DecodedImage, GpuTransferStats)> {
        if (image.spec.width, image.spec.height) != mask.dims() {
            return Err(ImgError::malformed(
                format!(
                    "image dims ({}x{}) do not match mask dims ({}x{})",
                    image.spec.width,
                    image.spec.height,
                    mask.width(),
                    mask.height()
                ),
                None,
            ));
        }
        self.budget.check_spec(&image.spec)?;
        let compiled = chain.compile_with_budget(&self.budget)?;
        let mut stages = lower_compiled_opchain(&compiled)?;
        if mask.is_empty() {
            let expected = image.spec.buffer_bytes()?;
            if image.data.len() != expected {
                return Err(ImgError::malformed_bounds(
                    "execute_wgpu_masked_pipeline source byte length mismatch",
                    None,
                    expected as u64,
                    image.data.len() as u64,
                ));
            }
            return Ok((image.clone(), GpuTransferStats::default()));
        }
        if !is_mask_all_full(mask) && !stages.is_empty() {
            stages.push(GpuStage::MaskedLerp { mask: mask.clone() });
        }
        self.execute_wgpu_stages(gpu, image, &stages)
    }

    /// Execute already-lowered, dimension-preserving [`GpuStage`]s on `gpu` with a single final
    /// readback, reusing the packed-`u8` fast path for single-frame interleaved `Rgb8`/`Rgba8`.
    #[cfg(feature = "wgpu")]
    pub(crate) fn execute_wgpu_stages(
        &self,
        gpu: &WgpuBackend,
        image: &DecodedImage,
        stages: &[GpuStage],
    ) -> ImgResult<(DecodedImage, GpuTransferStats)> {
        let channels = if !image.spec.format.is_planar && image.spec.frame_count == 1 {
            match (image.spec.format.sample_type, image.spec.format.layout) {
                (SampleType::U8, ChannelLayout::Rgb) => Some(3u32),
                (SampleType::U8, ChannelLayout::Rgba) => Some(4u32),
                _ => None,
            }
        } else {
            None
        };
        if let Some(ch) = channels {
            let out = gpu.execute_chain_packed_u8(
                image.spec.width,
                image.spec.height,
                ch,
                &image.data,
                stages,
                &self.budget,
            )?;
            let decoded = DecodedImage::new(image.spec.clone(), image.capabilities, out.data)?;
            return Ok((decoded, out.stats));
        }
        let f32_bytes = image
            .spec
            .pixel_count()?
            .checked_mul(16)
            .ok_or_else(|| ImgError::overflow("execute_wgpu_rgba_f32_bytes", None, None))?;
        let host_peak = f32_bytes
            .checked_mul(2)
            .ok_or_else(|| ImgError::overflow("execute_wgpu_host_peak_bytes", None, None))?
            .max(
                f32_bytes
                    .checked_add(image.spec.buffer_bytes_u64()?)
                    .ok_or_else(|| {
                        ImgError::overflow("execute_wgpu_host_pack_bytes", None, None)
                    })?,
            );
        self.budget.check_alloc_bytes(host_peak)?;
        let rgba = self.image_to_rgba_f32(image)?;
        let out = gpu.execute_chain_rgba_f32(
            image.spec.width,
            image.spec.height,
            &rgba,
            stages,
            &self.budget,
        )?;
        drop(rgba);
        let decoded =
            self.image_from_rgba_f32(image.spec.clone(), image.capabilities, &out.data)?;
        Ok((decoded, out.stats))
    }

    /// Execute a validated [`SpatialOp`] over `image` using [`SequentialExecutor`] under
    /// `self.budget`, preserving `image.spec` pixel format and honoring [`Self::simd_enabled`].
    pub fn execute_spatial_pipeline(
        &self,
        image: &DecodedImage,
        op: &SpatialOp,
    ) -> ImgResult<DecodedImage> {
        self.execute_spatial_pipeline_with(image, op, &SequentialExecutor::new())
    }

    /// Execute a validated [`SpatialOp`] over `image` using `executor` under `self.budget`,
    /// preserving `image.spec` pixel format and honoring [`Self::simd_enabled`].
    pub fn execute_spatial_pipeline_with<E: TileExecutor + ?Sized>(
        &self,
        image: &DecodedImage,
        op: &SpatialOp,
        executor: &E,
    ) -> ImgResult<DecodedImage> {
        self.budget.check_spec(&image.spec)?;
        let (out_w, out_h) = op.output_dims(image.spec.width, image.spec.height)?;
        let mut out_spec = image.spec.clone();
        out_spec.width = out_w;
        out_spec.height = out_h;
        out_spec.has_gain_map = false;
        self.budget.check_spec(&out_spec)?;
        let src_f32_bytes = image
            .spec
            .pixel_count()?
            .checked_mul(16)
            .ok_or_else(|| ImgError::overflow("execute_spatial_src_rgba_f32", None, None))?;
        let dst_f32_bytes = out_spec
            .pixel_count()?
            .checked_mul(16)
            .ok_or_else(|| ImgError::overflow("execute_spatial_dst_rgba_f32", None, None))?;
        let scratch_bytes = self.backend.spatial_op_scratch_bytes(
            image.spec.width,
            image.spec.height,
            op,
            executor.max_workers(),
        )?;
        let exec_live_bytes = src_f32_bytes
            .checked_add(dst_f32_bytes)
            .and_then(|v| v.checked_add(scratch_bytes))
            .ok_or_else(|| ImgError::overflow("execute_spatial_peak_live_bytes", None, None))?;
        let pack_live_bytes = dst_f32_bytes
            .checked_add(out_spec.buffer_bytes_u64()?)
            .ok_or_else(|| ImgError::overflow("execute_spatial_pack_live_bytes", None, None))?;
        self.budget
            .check_alloc_bytes(exec_live_bytes.max(pack_live_bytes))?;
        if let SpatialOp::Crop { x, y, .. } = *op
            && let Some(cropped) = self.try_crop_image_bytes(image, &out_spec, x, y)?
        {
            return Ok(cropped);
        }
        let src_rgba = self.image_to_rgba_f32(image)?;
        let (_, _, dst_rgba) = self.backend.execute_spatial_op_f32_owned(
            image.spec.width,
            image.spec.height,
            src_rgba,
            op,
            executor,
        )?;
        self.image_from_rgba_f32(out_spec, image.capabilities, &dst_rgba)
    }

    /// Execute a fused [`OpChain`] directly against active `64x64` tiles in an [`ImageStore`],
    /// skipping `Empty` mask tiles without touching or copying their data.
    pub fn execute_store_masked_pipeline(
        &self,
        store: &ImageStore,
        mask: &Mask,
        chain: &OpChain,
    ) -> ImgResult<ExecutionStats> {
        let spec = store.spec();
        if (spec.width, spec.height) != mask.dims() {
            return Err(ImgError::malformed(
                format!(
                    "store dims ({}x{}) do not match mask dims ({}x{})",
                    spec.width,
                    spec.height,
                    mask.width(),
                    mask.height()
                ),
                None,
            ));
        }
        let grid = store.grid();
        if grid.tile_width != MASK_TILE_EDGE || grid.tile_height != MASK_TILE_EDGE {
            return Err(ImgError::unsupported(
                "execute_store_masked_pipeline requires 64x64 tile grid matching Mask",
                None,
            ));
        }
        let layout = spec.format.layout;
        let sample_type = spec.format.sample_type;
        let bit_depth = spec.format.bit_depth.bits();
        if !matches!(
            (sample_type, layout),
            (
                SampleType::U8 | SampleType::U16,
                ChannelLayout::Gray
                    | ChannelLayout::GrayAlpha
                    | ChannelLayout::Rgb
                    | ChannelLayout::Rgba
            ) | (SampleType::F32, ChannelLayout::Rgba)
        ) {
            return Err(ImgError::unsupported(
                format!("store masked pipeline does not support {sample_type:?} {layout:?}"),
                None,
            ));
        }

        let compiled = chain.compile_with_budget(&self.budget)?;
        let (cols, rows) = mask.grid_dims();
        let total_tiles = (cols as usize) * (rows as usize);

        if mask.is_empty() || compiled.is_identity() {
            return Ok(ExecutionStats {
                tiles_empty_skipped: total_tiles,
                ..ExecutionStats::default()
            });
        }

        let mut total_stats = ExecutionStats::default();
        let active_tiles = mask.active_tiles();
        total_stats.tiles_empty_skipped = total_tiles.saturating_sub(active_tiles.len());

        for (tx, ty, _tag) in active_tiles {
            let coord = TileCoord::new(tx, ty);
            let (_, _, tw, th) = coord.pixel_rect(spec, &grid)?;
            let mut tile_stats = ExecutionStats::default();
            store.mutate_tile_region(
                RepKind::Interleaved,
                coord,
                (0, 0, tw, th),
                |base, tile_w, _tile_h| {
                    let mut rgba = tile_data_to_rgba_f32(&self.backend, base, layout, bit_depth)?;
                    tile_stats = self.backend.process_standalone_tile(
                        tx,
                        ty,
                        mask,
                        &compiled,
                        &mut rgba,
                        tile_w as usize,
                    )?;
                    rgba_f32_to_tile_data(&self.backend, &rgba, layout, sample_type, bit_depth)
                },
            )?;
            merge_execution_stats(&mut total_stats, &tile_stats);
        }

        Ok(total_stats)
    }
}

#[inline]
pub(crate) fn is_mask_all_full(mask: &Mask) -> bool {
    let counts = mask.tile_counts();
    counts.empty == 0 && counts.partial_binary == 0 && counts.partial_alpha == 0
}

#[inline]
pub(crate) fn merge_execution_stats(dst: &mut ExecutionStats, src: &ExecutionStats) {
    dst.tiles_empty_skipped += src.tiles_empty_skipped;
    dst.tiles_full += src.tiles_full;
    dst.tiles_partial_binary += src.tiles_partial_binary;
    dst.partial_binary_coherent_rows += src.partial_binary_coherent_rows;
    dst.partial_binary_branchless_rows += src.partial_binary_branchless_rows;
    dst.tiles_partial_alpha += src.tiles_partial_alpha;
    dst.partial_alpha_zero_rows += src.partial_alpha_zero_rows;
    dst.partial_alpha_full_rows += src.partial_alpha_full_rows;
    dst.partial_alpha_fringe_rows += src.partial_alpha_fringe_rows;
    dst.pixels_evaluated += src.pixels_evaluated;
}

fn extract_tile_data(
    raster: &[u8],
    spec: &ImageSpec,
    rect: (u32, u32, u32, u32),
) -> ImgResult<TileData> {
    let channels = usize::from(spec.format.channel_count());
    let bpp = spec.format.bytes_per_pixel()?;
    let row_bytes = spec.row_bytes()?;
    let (x0, y0, tw, th) = (
        rect.0 as usize,
        rect.1 as usize,
        rect.2 as usize,
        rect.3 as usize,
    );
    let tile_row_bytes = tw * bpp;
    let sample_count = tw * th * channels;
    match spec.format.sample_type {
        SampleType::U8 => {
            let mut buf = Vec::with_capacity(sample_count);
            for y in 0..th {
                let start = (y0 + y) * row_bytes + x0 * bpp;
                buf.extend_from_slice(&raster[start..start + tile_row_bytes]);
            }
            Ok(TileData::from_u8(buf))
        }
        SampleType::U16 | SampleType::F16 => {
            let mut buf = Vec::with_capacity(sample_count);
            for y in 0..th {
                let start = (y0 + y) * row_bytes + x0 * bpp;
                for pair in raster[start..start + tile_row_bytes].as_chunks::<2>().0 {
                    buf.push(u16::from_ne_bytes([pair[0], pair[1]]));
                }
            }
            if spec.format.sample_type == SampleType::U16 {
                Ok(TileData::from_u16(buf))
            } else {
                Ok(TileData::from_f16_bits(buf))
            }
        }
        SampleType::F32 => {
            let mut buf = Vec::with_capacity(sample_count);
            for y in 0..th {
                let start = (y0 + y) * row_bytes + x0 * bpp;
                for quad in raster[start..start + tile_row_bytes].as_chunks::<4>().0 {
                    buf.push(f32::from_ne_bytes([quad[0], quad[1], quad[2], quad[3]]));
                }
            }
            Ok(TileData::from_f32(buf))
        }
    }
}

fn write_tile_to_raster(
    tile: &TileData,
    raster: &mut [u8],
    spec: &ImageSpec,
    rect: (u32, u32, u32, u32),
) -> ImgResult<()> {
    let bpp = spec.format.bytes_per_pixel()?;
    let row_bytes = spec.row_bytes()?;
    let (x0, y0, tw, th) = (
        rect.0 as usize,
        rect.1 as usize,
        rect.2 as usize,
        rect.3 as usize,
    );
    let tile_row_bytes = tw * bpp;
    match tile {
        TileData::U8(src) => {
            for y in 0..th {
                let dst_start = (y0 + y) * row_bytes + x0 * bpp;
                let src_start = y * tile_row_bytes;
                raster[dst_start..dst_start + tile_row_bytes]
                    .copy_from_slice(&src[src_start..src_start + tile_row_bytes]);
            }
        }
        TileData::U16(src) | TileData::F16(src) => {
            let row_samples = tile_row_bytes / 2;
            for y in 0..th {
                let dst_start = (y0 + y) * row_bytes + x0 * bpp;
                let src_start = y * row_samples;
                for (i, &val) in src[src_start..src_start + row_samples].iter().enumerate() {
                    raster[dst_start + i * 2..dst_start + i * 2 + 2]
                        .copy_from_slice(&val.to_ne_bytes());
                }
            }
        }
        TileData::F32(src) => {
            let row_samples = tile_row_bytes / 4;
            for y in 0..th {
                let dst_start = (y0 + y) * row_bytes + x0 * bpp;
                let src_start = y * row_samples;
                for (i, &val) in src[src_start..src_start + row_samples].iter().enumerate() {
                    raster[dst_start + i * 4..dst_start + i * 4 + 4]
                        .copy_from_slice(&val.to_ne_bytes());
                }
            }
        }
    }
    Ok(())
}

fn tile_data_to_rgba_f32(
    backend: &CpuBackend,
    tile: &TileData,
    layout: ChannelLayout,
    bit_depth: u8,
) -> ImgResult<Vec<[f32; 4]>> {
    match (tile, layout) {
        (TileData::U8(s), ChannelLayout::Gray) => Ok(s
            .iter()
            .map(|&v| {
                let g = f32::from(v) / 255.0;
                [g, g, g, 1.0]
            })
            .collect()),
        (TileData::U8(s), ChannelLayout::GrayAlpha) => Ok(s
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| {
                let g = f32::from(c[0]) / 255.0;
                [g, g, g, f32::from(c[1]) / 255.0]
            })
            .collect()),
        (TileData::U8(s), ChannelLayout::Rgb) => {
            let mut out = vec![[0.0f32; 4]; s.len() / 3];
            backend.rgb_u8_to_rgba_f32(s, &mut out);
            Ok(out)
        }
        (TileData::U8(s), ChannelLayout::Rgba) => {
            let mut out = vec![[0.0f32; 4]; s.len() / 4];
            backend.rgba_u8_to_f32(s, &mut out);
            Ok(out)
        }
        (TileData::U16(s), ChannelLayout::Gray) => {
            let scale = f32::from((1u32 << bit_depth).saturating_sub(1) as u16);
            Ok(s.iter()
                .map(|&v| {
                    let g = f32::from(v) / scale;
                    [g, g, g, 1.0]
                })
                .collect())
        }
        (TileData::U16(s), ChannelLayout::GrayAlpha) => {
            let scale = f32::from((1u32 << bit_depth).saturating_sub(1) as u16);
            Ok(s.as_chunks::<2>()
                .0
                .iter()
                .map(|c| {
                    let g = f32::from(c[0]) / scale;
                    [g, g, g, f32::from(c[1]) / scale]
                })
                .collect())
        }
        (TileData::U16(s), ChannelLayout::Rgb) => {
            let scale = f32::from((1u32 << bit_depth).saturating_sub(1) as u16);
            Ok(s.as_chunks::<3>()
                .0
                .iter()
                .map(|c| {
                    [
                        f32::from(c[0]) / scale,
                        f32::from(c[1]) / scale,
                        f32::from(c[2]) / scale,
                        1.0,
                    ]
                })
                .collect())
        }
        (TileData::U16(s), ChannelLayout::Rgba) => {
            let scale = f32::from((1u32 << bit_depth).saturating_sub(1) as u16);
            Ok(s.as_chunks::<4>()
                .0
                .iter()
                .map(|c| {
                    [
                        f32::from(c[0]) / scale,
                        f32::from(c[1]) / scale,
                        f32::from(c[2]) / scale,
                        f32::from(c[3]) / scale,
                    ]
                })
                .collect())
        }
        (TileData::F32(s), ChannelLayout::Rgba) => Ok(s
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| [c[0], c[1], c[2], c[3]])
            .collect()),
        _ => Err(ImgError::unsupported(
            format!(
                "store masked pipeline does not support {:?} {layout:?}",
                tile.sample_type()
            ),
            None,
        )),
    }
}

fn rgba_f32_to_tile_data(
    backend: &CpuBackend,
    rgba: &[[f32; 4]],
    layout: ChannelLayout,
    sample_type: SampleType,
    bit_depth: u8,
) -> ImgResult<TileData> {
    let q8 = |v: f32| -> u8 { (v.clamp(0.0, 1.0) * 255.0).round() as u8 };
    let scale16 = if sample_type == SampleType::U16 {
        ((1u32 << bit_depth.min(16)) - 1) as f32
    } else {
        0.0
    };
    let q16 = |v: f32| -> u16 { (v.clamp(0.0, 1.0) * scale16).round() as u16 };
    match (sample_type, layout) {
        (SampleType::U8, ChannelLayout::Gray) => Ok(TileData::from_u8(
            rgba.iter().map(|p| q8(p[0])).collect::<Vec<u8>>(),
        )),
        (SampleType::U8, ChannelLayout::GrayAlpha) => {
            let mut v = Vec::with_capacity(rgba.len() * 2);
            for p in rgba {
                v.push(q8(p[0]));
                v.push(q8(p[3]));
            }
            Ok(TileData::from_u8(v))
        }
        (SampleType::U8, ChannelLayout::Rgb) => {
            let mut v = vec![0u8; rgba.len() * 3];
            backend.rgba_f32_to_rgb_u8(rgba, &mut v);
            Ok(TileData::from_u8(v))
        }
        (SampleType::U8, ChannelLayout::Rgba) => {
            let mut v = vec![0u8; rgba.len() * 4];
            backend.rgba_f32_to_u8(rgba, &mut v);
            Ok(TileData::from_u8(v))
        }
        (SampleType::U16, ChannelLayout::Gray) => Ok(TileData::from_u16(
            rgba.iter().map(|p| q16(p[0])).collect::<Vec<u16>>(),
        )),
        (SampleType::U16, ChannelLayout::GrayAlpha) => {
            let mut v = Vec::with_capacity(rgba.len() * 2);
            for p in rgba {
                v.push(q16(p[0]));
                v.push(q16(p[3]));
            }
            Ok(TileData::from_u16(v))
        }
        (SampleType::U16, ChannelLayout::Rgb) => {
            let mut v = Vec::with_capacity(rgba.len() * 3);
            for p in rgba {
                v.push(q16(p[0]));
                v.push(q16(p[1]));
                v.push(q16(p[2]));
            }
            Ok(TileData::from_u16(v))
        }
        (SampleType::U16, ChannelLayout::Rgba) => {
            let mut v = Vec::with_capacity(rgba.len() * 4);
            for p in rgba {
                v.push(q16(p[0]));
                v.push(q16(p[1]));
                v.push(q16(p[2]));
                v.push(q16(p[3]));
            }
            Ok(TileData::from_u16(v))
        }
        (SampleType::F32, ChannelLayout::Rgba) => {
            let mut v = Vec::with_capacity(rgba.len() * 4);
            for p in rgba {
                v.extend_from_slice(p);
            }
            Ok(TileData::from_f32(v))
        }
        _ => Err(ImgError::unsupported(
            format!("store masked pipeline does not support {sample_type:?} {layout:?}"),
            None,
        )),
    }
}

/// Bit-exact `(v.clamp(0.0, 1.0) * scale).round() as u16` for `scale = f32::from(max_v)` without
/// calling libm `roundf` (`0x3eff_ffff` is `0.5 - 2^-25`, matching round-half-away-from-zero on
/// `[0.0, 65535.0]`, and `NaN` maps to `0`).
#[inline]
fn quantize_unorm16_fast(v: f32, scale: f32, max_v: u16) -> u16 {
    if v >= 1.0 {
        max_v
    } else if v > 0.0 {
        ((v * scale + f32::from_bits(0x3eff_ffff)) as u16).min(max_v)
    } else {
        0
    }
}

// Appended at EOF so `wasm32` panic-location line numbers remain byte-identical.
#[cfg(not(target_arch = "wasm32"))]
impl ImgContext {
    /// Decode a JPEG using scaled DCT shrink-on-load (`1/1`, `1/2`, `1/4`, or
    /// `1/8`) and optional EXIF orientation under `self.budget`.
    #[cfg(feature = "jpeg")]
    pub fn decode_jpeg_scaled(
        &self,
        src: &[u8],
        opts: libimg_codec::JpegScaledDecodeOptions,
    ) -> ImgResult<DecodedImage> {
        #[cfg(feature = "simd")]
        let simd = self.simd_enabled();
        #[cfg(not(feature = "simd"))]
        let simd = false;
        libimg_codec::decode_jpeg_scaled_with_simd(src, opts, &self.budget, simd)
    }

    /// Encode a [`DecodedImage`] into `format` after applying `policy` under
    /// `self.budget`.
    pub fn encode_bytes_with_policy(
        &self,
        image: &DecodedImage,
        format: CodecFormat,
        policy: libimg_core::MetadataPolicy,
    ) -> ImgResult<Vec<u8>> {
        libimg_codec::encode_format_with_policy(image, format, policy, &self.budget)
    }

    /// Encode a [`DecodedImage`] and optional XMP packet into `format` after
    /// applying `policy` under `self.budget`.
    pub fn encode_bytes_with_policy_and_xmp(
        &self,
        image: &DecodedImage,
        xmp: Option<&[u8]>,
        format: CodecFormat,
        policy: libimg_core::MetadataPolicy,
    ) -> ImgResult<Vec<u8>> {
        libimg_codec::encode_format_with_policy_and_xmp(image, xmp, format, policy, &self.budget)
    }

    /// Encode `image` after applying `policy` and write the result to `path`,
    /// inferring the format from `path`'s extension.
    pub fn save_with_policy(
        &self,
        image: &DecodedImage,
        path: impl AsRef<Path>,
        policy: libimg_core::MetadataPolicy,
    ) -> ImgResult<()> {
        let path = path.as_ref();
        let format = CodecFormat::from_path(path)?;
        self.save_as_with_policy(image, path, format, policy)
    }

    /// Encode `image` using `format` after applying `policy` and write the
    /// result to `path`.
    ///
    /// Encoding completes before `path` is opened so encode or redaction errors
    /// never create or truncate the destination file.
    pub fn save_as_with_policy(
        &self,
        image: &DecodedImage,
        path: impl AsRef<Path>,
        format: CodecFormat,
        policy: libimg_core::MetadataPolicy,
    ) -> ImgResult<()> {
        let encoded = self.encode_bytes_with_policy(image, format, policy)?;
        std::fs::write(path, encoded)?;
        Ok(())
    }

    /// Decode a JPEG XL image under `self.budget`, honoring [`Self::simd_enabled`]
    /// and dispatching eligible multi-group VarDCT tiles and restoration row bands
    /// through `executor` (e.g. [`SequentialExecutor`] or `RayonExecutor` under
    /// `feature = "parallel"`).
    #[cfg(all(feature = "jxl", not(target_arch = "wasm32")))]
    pub fn decode_jxl_with<E: TileExecutor + ?Sized>(
        &self,
        src: &[u8],
        executor: &E,
    ) -> ImgResult<DecodedImage> {
        let run = |bands: &mut [&mut [f32]], task: &libimg_codec::JxlBandTask<'_>| {
            executor.try_for_each_mut_band(bands, &|idx, band| task(idx, band))
        };
        libimg_codec::decode_jxl_with_bands(
            src,
            &self.budget,
            self.simd_enabled(),
            executor.max_workers(),
            Some(&run),
        )
    }

    /// Encode a baseline JPEG under `self.budget`, honoring [`Self::simd_enabled`] and
    /// dispatching eligible MCU-row bands through `executor` (e.g. [`SequentialExecutor`] or
    /// `RayonExecutor` under `feature = "parallel"`). Output is bit-exact with single-threaded
    /// [`libimg_codec::encode_jpeg_with_budget`].
    #[cfg(all(feature = "jpeg_encode", not(target_arch = "wasm32")))]
    pub fn encode_jpeg_with<E: TileExecutor + ?Sized>(
        &self,
        image: &DecodedImage,
        opts: libimg_codec::JpegEncodeOptions,
        executor: &E,
    ) -> ImgResult<Vec<u8>> {
        let run = |bands: &mut [&mut [libimg_codec::JpegBandSlot]],
                   task: &libimg_codec::JpegBandTask<'_>| {
            executor.try_for_each_mut_band(bands, &|idx, band| task(idx, band))
        };
        libimg_codec::encode_jpeg_with_bands(
            &image.spec,
            &image.data,
            opts,
            image
                .gain_map
                .as_ref()
                .filter(|gm| gm.image_format == libimg_codec::GainMapImageFormat::Jpeg),
            &self.budget,
            self.simd_enabled(),
            Some((executor.max_workers(), &run)),
        )
    }

    /// Encode a lossy WebP (`VP8 `, plus lossless `ALPH` when alpha is present) under
    /// `self.budget`, honoring [`Self::simd_enabled`]. Output is bit-exact between safe and SIMD.
    #[cfg(all(feature = "webp", not(target_arch = "wasm32")))]
    pub fn encode_webp_lossy(
        &self,
        image: &DecodedImage,
        opts: libimg_codec::WebpLossyOptions,
    ) -> ImgResult<Vec<u8>> {
        libimg_codec::encode_webp_lossy_with_simd(
            &image.spec,
            &image.data,
            opts,
            &self.budget,
            self.simd_enabled(),
        )
    }

    /// Encode a progressive ITU-T T.81 (`SOF2`) JPEG under `self.budget`, honoring
    /// [`Self::simd_enabled`]. Output is bit-exact with
    /// [`libimg_codec::encode_jpeg_progressive_with_budget`].
    #[cfg(all(feature = "jpeg_encode", not(target_arch = "wasm32")))]
    pub fn encode_jpeg_progressive(
        &self,
        image: &DecodedImage,
        opts: libimg_codec::JpegProgressiveOptions,
    ) -> ImgResult<Vec<u8>> {
        libimg_codec::encode_jpeg_progressive_with_simd(
            &image.spec,
            &image.data,
            opts,
            image
                .gain_map
                .as_ref()
                .filter(|gm| gm.image_format == libimg_codec::GainMapImageFormat::Jpeg),
            &self.budget,
            self.simd_enabled(),
        )
    }

    /// Fit a 6-stage [`libimg_raw::StyleProfile`] (Stages 2–6, plus optional
    /// embedded Stage 1 `.dcp`) from `1` or more aligned `(RAW, target)` pairs
    /// under `self.budget`, honoring [`Self::simd_enabled`].
    #[cfg(not(target_arch = "wasm32"))]
    pub fn fit_style_from_raw_pairs(
        &self,
        pairs: &[libimg_raw::RawStylePair<'_>],
        dcp: Option<&libimg_raw::DngCameraProfile>,
        opts: &libimg_ops::LookFitOptions,
    ) -> ImgResult<libimg_raw::FittedStyleProfile> {
        libimg_raw::fit_style_from_raw_pairs_with_simd(
            pairs,
            dcp,
            opts,
            &self.budget,
            self.simd_enabled(),
        )
    }

    /// Develop a CFA [`libimg_raw::RawMosaicBuffer`] through Stage 1 (`T1`
    /// `.dcp` + WB + RAW highlight recovery), Stage 2 (scene-adaptive edit +
    /// highlight compression), Stage 3 (optional vignette + bloom/halation),
    /// Stage 4 (1D tone curve + residual 3D [`libimg_ops::CubeLut`]), Stage 5
    /// (optional clarity + sharpen), and Stage 6 (optional deterministic film
    /// grain) into a linear sRGB `RGBA_F32` [`DecodedImage`] under
    /// `self.budget`, honoring [`Self::simd_enabled`].
    #[cfg(not(target_arch = "wasm32"))]
    pub fn develop_raw_with_style(
        &self,
        mosaic: &libimg_raw::RawMosaicBuffer,
        params: &libimg_raw::DevelopParams,
        apply: &libimg_raw::RawStyleApply<'_>,
    ) -> ImgResult<(DecodedImage, libimg_raw::StyleApplyReport)> {
        self.budget.validate()?;
        let w = mosaic.width();
        let h = mosaic.height();
        let px_u64 = self.budget.check_dimensions(w, h)?;
        let peak_bytes = px_u64.checked_mul(32).ok_or_else(|| {
            libimg_core::ImgError::overflow("develop_raw_with_style_peak", Some(px_u64), Some(32))
        })?;
        self.budget.check_alloc_bytes(peak_bytes)?;
        let (pixels, report) = libimg_raw::develop_raw_with_style_with_simd(
            mosaic,
            params,
            apply,
            &self.budget,
            self.simd_enabled(),
        )?;
        let mut spec = libimg_core::ImageSpec::new(w, h, libimg_core::PixelFormat::RGBA_F32)?;
        spec.color = libimg_core::ColorInfo {
            primaries: libimg_core::Primaries::Srgb,
            transfer: libimg_core::TransferFn::Linear,
            alpha: libimg_core::AlphaMode::Opaque,
            cicp: None,
            icc_profile: None,
        };
        let mut caps = mosaic.capabilities;
        caps.max_bit_depth = 32;
        let image = DecodedImage::from_rgba_f32(spec, caps, &pixels)?;
        Ok((image, report))
    }

    /// Apply a [`libimg_raw::StyleProfile`] (Stages 2–6) in place to a linear
    /// sRGB `RGBA_F32` buffer under `self.budget`, preserving alpha.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn apply_style_profile_rgba_f32(
        &self,
        width: u32,
        height: u32,
        rgba: &mut [[f32; 4]],
        apply: &libimg_raw::RawStyleApply<'_>,
    ) -> ImgResult<libimg_raw::StyleApplyReport> {
        apply.profile.apply_rgba_f32(
            width,
            height,
            rgba,
            apply.residual_lut,
            &apply.options,
            &self.budget,
        )
    }

    /// Validate and plan a single-pass [`libimg_ops::GeometryTransform`]
    /// (including optional inscribed `auto_crop` and editorial `crop`) under
    /// `self.budget` without reading or allocating pixel buffers.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn plan_geometry(
        &self,
        src_width: u32,
        src_height: u32,
        transform: &libimg_ops::GeometryTransform,
    ) -> ImgResult<libimg_ops::GeometryPlan> {
        libimg_ops::plan_geometry(src_width, src_height, transform, &self.budget)
    }

    /// Execute a single-pass [`libimg_ops::GeometryTransform`] on a dense
    /// `RGBA_F32` buffer under `self.budget`, allocating only the final cropped
    /// output buffer (`0` bytes of heap scratch).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn apply_geometry_rgba_f32(
        &self,
        src_width: u32,
        src_height: u32,
        src: &[[f32; 4]],
        transform: &libimg_ops::GeometryTransform,
    ) -> ImgResult<libimg_ops::GeometryOutput> {
        libimg_ops::apply_geometry_rgba_f32(src_width, src_height, src, transform, &self.budget)
    }

    /// Execute a single-pass [`libimg_ops::GeometryTransform`] over `image`
    /// under `self.budget`, preserving `image.spec` pixel format and color
    /// metadata (clearing `has_gain_map`, matching
    /// [`Self::execute_spatial_pipeline`]) and honoring [`Self::simd_enabled`]
    /// for `RGBA_F32` pixel conversion.
    ///
    /// Identity-warp crops fitting inside `image` take a direct byte-copy fast
    /// path for eligible interleaved formats (or in-place `RGBA_F32` crop).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn apply_geometry(
        &self,
        image: &DecodedImage,
        transform: &libimg_ops::GeometryTransform,
    ) -> ImgResult<(DecodedImage, libimg_ops::GeometryPlan)> {
        self.budget.validate()?;
        transform.validate()?;
        self.budget.check_spec(&image.spec)?;
        let plan = libimg_ops::plan_geometry(
            image.spec.width,
            image.spec.height,
            transform,
            &self.budget,
        )?;
        let (out_w, out_h) = plan.output_dims();
        let mut out_spec = image.spec.clone();
        out_spec.width = out_w;
        out_spec.height = out_h;
        out_spec.has_gain_map = false;
        self.budget.check_spec(&out_spec)?;

        let out_buf_bytes = out_spec.buffer_bytes_u64()?;
        let rect = plan.output_rect();
        if plan.is_identity_warp() && rect.fits_in(image.spec.width, image.spec.height) {
            if let Some(cropped) = self.try_crop_image_bytes(image, &out_spec, rect.x, rect.y)? {
                return Ok((cropped, plan));
            }
            let src_f32_bytes = image
                .spec
                .pixel_count()?
                .checked_mul(16)
                .ok_or_else(|| ImgError::overflow("apply_geometry_src_rgba_f32", None, None))?;
            let peak_bytes = src_f32_bytes
                .checked_add(out_buf_bytes)
                .ok_or_else(|| ImgError::overflow("apply_geometry_crop_peak_bytes", None, None))?;
            self.budget.check_alloc_bytes(peak_bytes)?;
            let mut rgba = self.image_to_rgba_f32(image)?;
            libimg_ops::spatial::crop_rgba_f32_in_place(
                image.spec.width,
                image.spec.height,
                &mut rgba,
                (rect.x, rect.y, rect.width, rect.height),
            )?;
            let out = self.image_from_rgba_f32(out_spec, image.capabilities, &rgba)?;
            return Ok((out, plan));
        }

        let src_f32_bytes = image
            .spec
            .pixel_count()?
            .checked_mul(16)
            .ok_or_else(|| ImgError::overflow("apply_geometry_src_rgba_f32", None, None))?;
        let dst_f32_bytes = plan.output_bytes();
        let exec_live_bytes = src_f32_bytes
            .checked_add(dst_f32_bytes)
            .and_then(|v| v.checked_add(plan.scratch_bytes()))
            .ok_or_else(|| ImgError::overflow("apply_geometry_peak_live_bytes", None, None))?;
        let pack_live_bytes = dst_f32_bytes
            .checked_add(out_buf_bytes)
            .ok_or_else(|| ImgError::overflow("apply_geometry_pack_live_bytes", None, None))?;
        self.budget
            .check_alloc_bytes(exec_live_bytes.max(pack_live_bytes))?;

        let src_rgba = self.image_to_rgba_f32(image)?;
        let warped = plan.apply_rgba_f32(&src_rgba, &self.budget)?;
        drop(src_rgba);
        let out = self.image_from_rgba_f32(out_spec, image.capabilities, &warped.pixels)?;
        Ok((out, plan))
    }

    /// Apply an editorial [`libimg_ops::CropSpec`] (pixel, normalized, or
    /// aspect-ratio) to `image` under `self.budget` with zero resampling.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn apply_crop(
        &self,
        image: &DecodedImage,
        spec: &libimg_ops::CropSpec,
    ) -> ImgResult<(DecodedImage, libimg_ops::CropRect)> {
        let transform = libimg_ops::GeometryTransform {
            crop: Some(*spec),
            ..libimg_ops::GeometryTransform::default()
        };
        let (out, plan) = self.apply_geometry(image, &transform)?;
        Ok((out, plan.output_rect()))
    }

    /// Encode an AVIF image under `self.budget`, honoring [`Self::simd_enabled`] and
    /// dispatching independent AV1 tiles (per `tiles`) through `executor` (e.g.
    /// [`SequentialExecutor`] or `RayonExecutor` under `feature = "parallel"`).
    ///
    /// For any fixed `tiles` grid, output bytes are SHA-256 bit-exact across
    /// safe/SIMD and sequential/parallel execution; [`libimg_codec::AvifTileGrid::SINGLE`]
    /// is wire-identical to [`libimg_codec::encode_avif_with_budget`].
    #[cfg(all(feature = "avif", not(target_arch = "wasm32")))]
    pub fn encode_avif_with<E: TileExecutor + ?Sized>(
        &self,
        image: &DecodedImage,
        opts: libimg_codec::AvifEncodeOptions,
        tiles: libimg_codec::AvifTileGrid,
        executor: &E,
    ) -> ImgResult<Vec<u8>> {
        let run = |bands: &mut [&mut [libimg_codec::AvifBandSlot]],
                   task: &libimg_codec::AvifBandTask<'_>| {
            executor.try_for_each_mut_band(bands, &|idx, band| task(idx, band))
        };
        libimg_codec::encode_avif_with_bands(
            &image.spec,
            &image.data,
            opts,
            image.gain_map.as_ref(),
            &self.budget,
            libimg_codec::AvifEncodeExec {
                simd_enabled: self.simd_enabled(),
                tiles,
                parallel: Some((executor.max_workers(), &run)),
            },
        )
    }

    /// Decode a WebP image under `self.budget`, honoring [`Self::simd_enabled`] and
    /// dispatching multi-partition RFC 6386 §9.5 VP8 keyframes (`2`, `4`, or `8`
    /// token partitions) through `executor` (e.g. [`SequentialExecutor`] or
    /// `RayonExecutor` under `feature = "parallel"`). Output is SHA-256 bit-exact
    /// with [`libimg_codec::decode_webp`].
    #[cfg(all(feature = "webp", not(target_arch = "wasm32")))]
    pub fn decode_webp_with<E: TileExecutor + ?Sized>(
        &self,
        src: &[u8],
        executor: &E,
    ) -> ImgResult<DecodedImage> {
        let run = |bands: &mut [&mut [u8]], task: &libimg_codec::WebpBandTask<'_>| {
            executor.try_for_each_mut_band(bands, &|idx, band| task(idx, band))
        };
        libimg_codec::decode_webp_with_bands(
            src,
            &self.budget,
            self.simd_enabled(),
            Some((executor.max_workers(), &run)),
        )
    }

    /// Encode a lossy WebP with `partitions` (`1`, `2`, `4`, or `8`) RFC 6386 §9.5
    /// DCT token partitions under `self.budget`, honoring [`Self::simd_enabled`].
    #[cfg(all(feature = "webp", not(target_arch = "wasm32")))]
    pub fn encode_webp_lossy_with_partitions(
        &self,
        image: &DecodedImage,
        opts: libimg_codec::WebpLossyOptions,
        partitions: libimg_codec::WebpTokenPartitions,
    ) -> ImgResult<Vec<u8>> {
        libimg_codec::encode_webp_lossy_with_partitions(
            &image.spec,
            &image.data,
            opts,
            partitions,
            &self.budget,
            self.simd_enabled(),
        )
    }

    /// Decode all frames of a multi-frame container under `self.budget`, honoring
    /// [`Self::simd_enabled`] and dispatching eligible independent frames (animated
    /// WebP `ANMF` payloads and self-contained all-intra AVIF `avis` keyframes)
    /// through `executor`. Output is bit-exact with [`Self::decode_frames`].
    #[cfg(not(target_arch = "wasm32"))]
    pub fn decode_frames_with<E: TileExecutor + ?Sized>(
        &self,
        src: &[u8],
        executor: &E,
    ) -> ImgResult<libimg_codec::ImageSequence> {
        let run = |bands: &mut [&mut [libimg_codec::SequenceBandSlot]],
                   task: &libimg_codec::SequenceBandTask<'_>| {
            executor.try_for_each_mut_band(bands, &|idx, band| task(idx, band))
        };
        libimg_codec::decode_frames_with_bands(
            src,
            &self.budget,
            self.simd_enabled(),
            Some((executor.max_workers(), &run)),
        )
    }

    /// Encode a multi-frame [`libimg_codec::ImageSequence`] under `self.budget`,
    /// honoring [`Self::simd_enabled`] and dispatching eligible independent frames
    /// (animated WebP `VP8L`, GIF quantization/LZW, and all-intra AVIF `avis`)
    /// through `executor`. Output is bit-exact with [`Self::encode_frames`].
    #[cfg(not(target_arch = "wasm32"))]
    pub fn encode_frames_with<E: TileExecutor + ?Sized>(
        &self,
        sequence: &libimg_codec::ImageSequence,
        format: CodecFormat,
        executor: &E,
    ) -> ImgResult<Vec<u8>> {
        let run = |bands: &mut [&mut [libimg_codec::SequenceBandSlot]],
                   task: &libimg_codec::SequenceBandTask<'_>| {
            executor.try_for_each_mut_band(bands, &|idx, band| task(idx, band))
        };
        libimg_codec::encode_frames_with_bands(
            sequence,
            format,
            &self.budget,
            self.simd_enabled(),
            Some((executor.max_workers(), &run)),
        )
    }

    /// Apply a compiled [`libimg_ops::PreparedGradeChain`] in place to `rgba`
    /// in a single fused pass, honoring [`Self::simd_enabled`].
    #[cfg(not(target_arch = "wasm32"))]
    pub fn apply_pointwise_grade_rgba_f32(
        &self,
        chain: &libimg_ops::PreparedGradeChain,
        rgba: &mut [[f32; 4]],
    ) {
        self.backend.apply_pointwise_grade_rgba_f32(chain, rgba);
    }

    /// Apply a compiled [`libimg_ops::PreparedGradeChain`] in place to `rgba`
    /// across up to `max_workers` (capped at [`libimg_ops::MAX_GRADE_WORKERS`])
    /// scoped threads, honoring [`Self::simd_enabled`].
    #[cfg(not(target_arch = "wasm32"))]
    pub fn apply_pointwise_grade_parallel_rgba_f32(
        &self,
        chain: &libimg_ops::PreparedGradeChain,
        rgba: &mut [[f32; 4]],
        max_workers: Option<usize>,
    ) -> ImgResult<usize> {
        self.backend
            .apply_pointwise_grade_parallel_rgba_f32(chain, rgba, max_workers)
    }

    /// Apply a [`libimg_ops::CubeLut`] in place to `rgba` using validated
    /// `opts`, honoring [`Self::simd_enabled`].
    #[cfg(not(target_arch = "wasm32"))]
    pub fn apply_cube_lut_rgba_f32(
        &self,
        lut: &libimg_ops::CubeLut,
        opts: libimg_ops::LutApplyOptions,
        rgba: &mut [[f32; 4]],
    ) -> ImgResult<()> {
        self.backend.apply_cube_lut_rgba_f32(lut, opts, rgba)
    }

    /// Apply a [`libimg_ops::CubeLut`] in place to `rgba` using validated
    /// `opts` across up to `max_workers` (capped at
    /// [`libimg_ops::MAX_GRADE_WORKERS`]) scoped threads, honoring
    /// [`Self::simd_enabled`].
    #[cfg(not(target_arch = "wasm32"))]
    pub fn apply_cube_lut_parallel_rgba_f32(
        &self,
        lut: &libimg_ops::CubeLut,
        opts: libimg_ops::LutApplyOptions,
        rgba: &mut [[f32; 4]],
        max_workers: Option<usize>,
    ) -> ImgResult<usize> {
        self.backend
            .apply_cube_lut_parallel_rgba_f32(lut, opts, rgba, max_workers)
    }

    /// Composite `src` onto `dst` in place over `width × height` with `options`
    /// and optional per-pixel `mask` coverage, honoring [`Self::simd_enabled`].
    #[cfg(not(target_arch = "wasm32"))]
    pub fn blend_rgba_f32(
        &self,
        width: u32,
        height: u32,
        src: &[[f32; 4]],
        dst: &mut [[f32; 4]],
        options: libimg_ops::BlendOptions,
        mask: Option<&[f32]>,
    ) -> ImgResult<()> {
        self.backend
            .blend_rgba_f32(width, height, src, dst, options, mask)
    }

    /// Composite `src` onto `dst` in place across up to `max_workers` (capped
    /// at [`libimg_ops::MAX_GRADE_WORKERS`]) scoped threads, honoring
    /// [`Self::simd_enabled`].
    #[cfg(not(target_arch = "wasm32"))]
    pub fn blend_rgba_f32_parallel(
        &self,
        src: &[[f32; 4]],
        dst: &mut [[f32; 4]],
        options: libimg_ops::BlendOptions,
        mask: Option<&[f32]>,
        max_workers: Option<usize>,
    ) -> ImgResult<usize> {
        self.backend
            .blend_rgba_f32_parallel(src, dst, options, mask, max_workers)
    }

    /// Composite `src` onto `dst` in place over the `256×256` tiles of
    /// `summary`, skipping [`libimg_ops::TileMaskCoverage::Empty`] tiles in
    /// `O(1)` and honoring [`Self::simd_enabled`].
    #[cfg(not(target_arch = "wasm32"))]
    pub fn blend_rgba_f32_sparse_parallel(
        &self,
        src: &[[f32; 4]],
        dst: &mut [[f32; 4]],
        options: libimg_ops::BlendOptions,
        mask: Option<&[f32]>,
        summary: &libimg_ops::MaskTileSummary,
        max_workers: Option<usize>,
    ) -> ImgResult<libimg_ops::SparseTileStats> {
        self.backend
            .blend_rgba_f32_sparse_parallel(src, dst, options, mask, summary, max_workers)
    }

    /// Evaluate a [`libimg_ops::PreparedMask`] into a caller-provided
    /// `width × height` buffer, honoring [`Self::simd_enabled`].
    #[cfg(not(target_arch = "wasm32"))]
    pub fn eval_mask_f32_into(
        &self,
        mask: &libimg_ops::PreparedMask,
        width: u32,
        height: u32,
        rgba: Option<&[[f32; 4]]>,
        out: &mut [f32],
    ) -> ImgResult<()> {
        self.backend
            .eval_mask_f32_into(mask, width, height, rgba, out)
    }

    /// Evaluate a [`libimg_ops::PreparedMask`] in parallel into a new
    /// `width × height` buffer and its exact `256×256`
    /// [`libimg_ops::MaskTileSummary`], enforcing `budget` and honoring
    /// [`Self::simd_enabled`].
    #[cfg(not(target_arch = "wasm32"))]
    pub fn eval_mask_with_summary_parallel(
        &self,
        mask: &libimg_ops::PreparedMask,
        width: u32,
        height: u32,
        rgba: Option<&[[f32; 4]]>,
        budget: &libimg_core::ResourceBudget,
        max_workers: Option<usize>,
    ) -> ImgResult<(Vec<f32>, libimg_ops::MaskTileSummary)> {
        self.backend
            .eval_mask_with_summary_parallel(mask, width, height, rgba, budget, max_workers)
    }

    /// Refine `mask` guided by `guide` using the mask-sparse `256×256`
    /// halo-tiled parallel scheduler (`halo = 2 * params.radius`,
    /// `<= libimg_ops::MAX_GRADE_WORKERS` workers), enforcing `budget`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn refine_mask_guided_sparse_parallel(
        &self,
        params: &libimg_ops::GuidedEdgeRefine,
        guide: &[[f32; 4]],
        mask: &[f32],
        summary: &libimg_ops::MaskTileSummary,
        budget: &libimg_core::ResourceBudget,
        max_workers: Option<usize>,
    ) -> ImgResult<(Vec<f32>, libimg_ops::SparseTileStats)> {
        self.backend.refine_mask_guided_sparse_parallel(
            params,
            guide,
            mask,
            summary,
            budget,
            max_workers,
        )
    }

    /// Apply a [`libimg_ops::SpatialFx`] primitive over `dims = (width, height)`
    /// into a newly allocated buffer using halo-padded `256×256` tiles
    /// (`<= libimg_ops::MAX_GRADE_WORKERS` workers, optional
    /// [`libimg_ops::MaskTileSummary`] skip), enforcing `budget` and honoring
    /// [`Self::simd_enabled`].
    #[cfg(not(target_arch = "wasm32"))]
    pub fn apply_spatial_fx_rgba_f32(
        &self,
        dims: (u32, u32),
        src: &[[f32; 4]],
        fx: libimg_ops::SpatialFx,
        options: libimg_ops::SpatialFxOptions<'_>,
        budget: &libimg_core::ResourceBudget,
    ) -> ImgResult<(Vec<[f32; 4]>, libimg_ops::SparseTileStats)> {
        self.backend
            .apply_spatial_fx_rgba_f32(dims, src, fx, options, budget)
    }

    /// Apply a [`libimg_ops::SpatialFx`] primitive over `dims = (width, height)`
    /// into caller-provided `out` (leaving `Empty` mask tiles untouched),
    /// enforcing `budget` and honoring [`Self::simd_enabled`].
    #[cfg(not(target_arch = "wasm32"))]
    pub fn apply_spatial_fx_rgba_f32_into(
        &self,
        dims: (u32, u32),
        src: &[[f32; 4]],
        out: &mut [[f32; 4]],
        fx: libimg_ops::SpatialFx,
        options: libimg_ops::SpatialFxOptions<'_>,
        budget: &libimg_core::ResourceBudget,
    ) -> ImgResult<libimg_ops::SparseTileStats> {
        self.backend
            .apply_spatial_fx_rgba_f32_into(dims, src, out, fx, options, budget)
    }
}
