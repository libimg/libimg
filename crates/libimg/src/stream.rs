use std::io::{Read, Seek, Write};
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
use std::time::Instant;

use libimg_codec::CodecFormat;
use libimg_codec::stream::{
    RowDecoder, StreamEncoderSink, StreamSink, open_seekable_stream_decoder, open_stream_decoder,
    rgba_f32_to_row_bytes, row_bytes_to_rgba_f32,
};
use libimg_core::{
    AlphaMode, BudgetKind, ChannelLayout, ImageSpec, ImgError, ImgResult, PixelFormat,
    ResourceBudget, SampleType,
};
use libimg_hal::CpuBackend;
use libimg_ir::{CompiledStage, OpChain};
use libimg_ops::spatial::{MAX_STACK_TAPS, resolve_border_coord};
use libimg_ops::{
    BorderMode, ResampleFilter, ResampleTable, SpatialOp, ZERO_TAP_INDEX, gaussian_kernel_1d,
};

#[derive(Clone, Copy)]
struct WallClock {
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    start: Instant,
}

impl WallClock {
    #[inline]
    fn start() -> Self {
        Self {
            #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
            start: Instant::now(),
        }
    }

    #[inline]
    fn elapsed_ms(self) -> u64 {
        #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
        {
            u64::try_from(self.start.elapsed().as_millis()).unwrap_or(u64::MAX)
        }
        #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
        {
            0
        }
    }
}

/// Default bounded horizontal strip height in scanlines for [`StreamPipeline`].
pub const DEFAULT_STREAM_STRIP_ROWS: u32 = 64;

/// Configuration for [`StreamPipeline`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamPipelineConfig {
    /// Maximum number of scanlines buffered per strip (or max allowed 2D halo radius).
    pub strip_rows: u32,
    /// Optional target output pixel format; `None` preserves the decoded source format.
    pub output_format: Option<PixelFormat>,
}

impl Default for StreamPipelineConfig {
    fn default() -> Self {
        Self {
            strip_rows: DEFAULT_STREAM_STRIP_ROWS,
            output_format: None,
        }
    }
}

/// Optional spatial stage executable inside a bounded-memory horizontal [`StreamPipeline`].
#[derive(Debug, Clone, PartialEq)]
pub enum StreamSpatial {
    Op(SpatialOp),
    Unsharp {
        sigma: f32,
        amount: f32,
        threshold: f32,
        border: BorderMode,
    },
}

impl StreamSpatial {
    pub fn validate(&self) -> ImgResult<()> {
        match self {
            Self::Op(op) => op.validate(),
            Self::Unsharp {
                sigma,
                amount,
                threshold,
                ..
            } => {
                if !sigma.is_finite()
                    || *sigma < 0.0
                    || *sigma > 256.0
                    || !amount.is_finite()
                    || !threshold.is_finite()
                    || *threshold < 0.0
                {
                    return Err(ImgError::malformed(
                        "invalid unsharp parameters in StreamSpatial",
                        None,
                    ));
                }
                Ok(())
            }
        }
    }

    pub fn halo_radius(&self) -> (u32, u32) {
        match self {
            Self::Op(op) => op.halo_radius(),
            Self::Unsharp { sigma, .. } => {
                if !sigma.is_finite() || *sigma <= 0.0 {
                    (0, 0)
                } else {
                    let k = gaussian_kernel_1d(*sigma);
                    let r = ((k.len() - 1) / 2) as u32;
                    (r, r)
                }
            }
        }
    }

    pub fn output_dims(&self, src_width: u32, src_height: u32) -> ImgResult<(u32, u32)> {
        self.validate()?;
        match self {
            Self::Op(op) => op.output_dims(src_width, src_height),
            Self::Unsharp { .. } => Ok((src_width, src_height)),
        }
    }
}

/// Telemetry returned upon completion of a [`StreamPipeline`] run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamReport {
    pub input_spec: ImageSpec,
    pub output_spec: ImageSpec,
    pub rows_processed: u64,
    pub bytes_read: u64,
    pub peak_working_set_bytes: u64,
    pub strip_rows_used: u32,
    pub temp_disk_bytes: u64,
}

struct StreamRunSpec<'a> {
    input_spec: &'a ImageSpec,
    output_spec: &'a ImageSpec,
    in_row_bytes: usize,
    out_row_bytes: usize,
    base_row_scratches: u64,
    start: WallClock,
}

struct RingView<'a> {
    ring: &'a [Vec<[f32; 4]>],
    sw: usize,
    sh: usize,
    y_out: usize,
}

/// Bounded-memory horizontal strip/scanline streaming pipeline (`Decode -> PreOps -> Spatial -> PostOps -> Sink`).
#[derive(Debug, Clone)]
pub struct StreamPipeline {
    budget: ResourceBudget,
    config: StreamPipelineConfig,
    pre_ops: OpChain,
    spatial: Option<StreamSpatial>,
    post_ops: OpChain,
    backend: CpuBackend,
}

impl StreamPipeline {
    pub fn new(budget: ResourceBudget) -> ImgResult<Self> {
        budget.validate()?;
        Ok(Self {
            budget,
            config: StreamPipelineConfig::default(),
            pre_ops: OpChain::new(),
            spatial: None,
            post_ops: OpChain::new(),
            backend: CpuBackend::new_safe(),
        })
    }

    /// Return `self` with isolated `libimg-simd` kernel dispatch enabled or disabled (clamped to
    /// `false` when `libimg` is compiled without the `simd` feature).
    #[must_use]
    #[inline]
    pub fn with_simd_enabled(mut self, enabled: bool) -> Self {
        self.backend.set_simd_enabled(enabled);
        self
    }

    /// Toggle isolated `libimg-simd` kernel dispatch in place.
    #[inline]
    pub fn set_simd_enabled(&mut self, enabled: bool) {
        self.backend.set_simd_enabled(enabled);
    }

    /// Returns `true` when this streaming pipeline dispatches to `libimg-simd` kernels.
    #[inline]
    pub const fn simd_enabled(&self) -> bool {
        self.backend.simd_enabled()
    }

    #[must_use]
    pub fn with_strip_rows(mut self, strip_rows: u32) -> Self {
        self.config.strip_rows = strip_rows;
        self
    }

    #[must_use]
    pub fn with_output_format(mut self, format: PixelFormat) -> Self {
        self.config.output_format = Some(format);
        self
    }

    #[must_use]
    pub fn with_opchain(mut self, chain: OpChain) -> Self {
        self.pre_ops = chain;
        self
    }

    #[must_use]
    pub fn with_pre_ops(mut self, chain: OpChain) -> Self {
        self.pre_ops = chain;
        self
    }

    #[must_use]
    pub fn with_spatial(mut self, spatial: StreamSpatial) -> Self {
        self.spatial = Some(spatial);
        self
    }

    #[must_use]
    pub fn with_post_ops(mut self, chain: OpChain) -> Self {
        self.post_ops = chain;
        self
    }

    /// Stream from any `R: Read` (`PNG`, `PNM`/`PAM`, `QOI`) into `sink`.
    pub fn execute_reader<R: Read, S: StreamSink>(
        &self,
        reader: R,
        sink: &mut S,
    ) -> ImgResult<StreamReport> {
        let mut decoder = open_stream_decoder(reader, &self.budget)?;
        decoder.set_simd_enabled(self.simd_enabled());
        self.execute_row_decoder(&mut decoder, sink)
    }

    /// Stream from any `R: Read + Seek` (`PNG`, `PNM`/`PAM`, `QOI`, strip `TIFF`) into `sink`.
    pub fn execute_seekable<R: Read + Seek, S: StreamSink>(
        &self,
        reader: R,
        sink: &mut S,
    ) -> ImgResult<StreamReport> {
        let mut decoder = open_seekable_stream_decoder(reader, &self.budget)?;
        decoder.set_simd_enabled(self.simd_enabled());
        self.execute_row_decoder(&mut decoder, sink)
    }

    /// Stream from an opened [`RowDecoder`] into `sink`.
    pub fn execute_row_decoder<D: RowDecoder, S: StreamSink>(
        &self,
        decoder: &mut D,
        sink: &mut S,
    ) -> ImgResult<StreamReport> {
        let start = WallClock::start();
        self.budget.validate()?;
        if self.config.strip_rows == 0 {
            return Err(ImgError::malformed(
                "StreamPipelineConfig::strip_rows must be >= 1",
                None,
            ));
        }

        let input_spec = decoder.spec().clone();
        self.budget
            .check_dimensions(input_spec.width, input_spec.height)?;
        self.budget.check_frames(input_spec.frame_count)?;
        input_spec.format.validate()?;

        let (dst_w, dst_h) = match &self.spatial {
            Some(sp) => sp.output_dims(input_spec.width, input_spec.height)?,
            None => (input_spec.width, input_spec.height),
        };
        self.budget.check_dimensions(dst_w, dst_h)?;

        let out_format = self.config.output_format.unwrap_or(input_spec.format);
        out_format.validate()?;
        let mut output_spec = ImageSpec::new(dst_w, dst_h, out_format)?;
        output_spec.color = input_spec.color.clone();
        if !out_format.layout.has_alpha() {
            output_spec.color.alpha = AlphaMode::Opaque;
        } else if output_spec.color.alpha == AlphaMode::Opaque {
            output_spec.color.alpha = AlphaMode::Straight;
        }
        output_spec.frame_count = input_spec.frame_count;

        let in_row_bytes = input_spec.row_bytes()?;
        let out_row_bytes = output_spec.row_bytes()?;
        let decoder_working_set = decoder.capabilities().min_working_set_bytes;
        let base_row_scratches = decoder_working_set
            .saturating_add(in_row_bytes as u64)
            .saturating_add(out_row_bytes as u64);
        let run_spec = StreamRunSpec {
            input_spec: &input_spec,
            output_spec: &output_spec,
            in_row_bytes,
            out_row_bytes,
            base_row_scratches,
            start,
        };

        match &self.spatial {
            None => self.run_pointwise(decoder, sink, &run_spec),
            Some(StreamSpatial::Op(SpatialOp::Flip {
                horizontal,
                vertical,
            })) => {
                if *vertical {
                    return Err(ImgError::unsupported(
                        "vertical Flip cannot execute in bounded horizontal strip memory",
                        None,
                    ));
                }
                if !*horizontal {
                    return self.run_pointwise(decoder, sink, &run_spec);
                }
                self.run_horizontal_flip(decoder, sink, &run_spec)
            }
            Some(StreamSpatial::Op(SpatialOp::Rotate90 { quarter_turns })) => {
                if *quarter_turns % 4 == 0 {
                    return self.run_pointwise(decoder, sink, &run_spec);
                }
                Err(ImgError::unsupported(
                    "non-identity Rotate90 cannot execute in bounded horizontal strip memory",
                    None,
                ))
            }
            Some(StreamSpatial::Op(SpatialOp::Crop {
                x,
                y,
                width,
                height,
            })) => self.run_crop(decoder, sink, &run_spec, (*x, *y, *width, *height)),
            Some(StreamSpatial::Op(SpatialOp::BilinearResize {
                dst_width,
                dst_height,
                border,
            })) => self.run_separable_resize(
                decoder,
                sink,
                &run_spec,
                (*dst_width, *dst_height, ResampleFilter::Bilinear, *border),
            ),
            Some(StreamSpatial::Op(SpatialOp::BicubicResize {
                dst_width,
                dst_height,
                border,
            })) => self.run_separable_resize(
                decoder,
                sink,
                &run_spec,
                (*dst_width, *dst_height, ResampleFilter::Bicubic, *border),
            ),
            Some(StreamSpatial::Op(SpatialOp::Lanczos3Resize {
                dst_width,
                dst_height,
                border,
            })) => self.run_separable_resize(
                decoder,
                sink,
                &run_spec,
                (*dst_width, *dst_height, ResampleFilter::Lanczos3, *border),
            ),
            Some(spatial) => self.run_stencil_ring(decoder, sink, &run_spec, spatial),
        }
    }

    /// Stream-decode `reader`, execute pipeline stages, and stream-encode into `writer` (`PNG`, `PNM`, `QOI`).
    pub fn execute_to_format<R: Read, W: Write + 'static>(
        &self,
        reader: R,
        writer: W,
        out_format: CodecFormat,
    ) -> ImgResult<StreamReport> {
        let mut sink = StreamEncoderSink::new(writer, out_format)?;
        self.execute_reader(reader, &mut sink)
    }

    /// Stream-decode seekable `reader` (including strip `TIFF`), execute pipeline stages, and stream-encode.
    pub fn execute_seekable_to_format<R: Read + Seek, W: Write + 'static>(
        &self,
        reader: R,
        writer: W,
        out_format: CodecFormat,
    ) -> ImgResult<StreamReport> {
        let mut sink = StreamEncoderSink::new(writer, out_format)?;
        self.execute_seekable(reader, &mut sink)
    }

    fn check_wall_budget(&self, start: WallClock) -> ImgResult<()> {
        let elapsed_ms = start.elapsed_ms();
        if elapsed_ms > self.budget.max_wall_ms {
            return Err(ImgError::budget_exceeded(
                BudgetKind::WallMs,
                self.budget.max_wall_ms,
                elapsed_ms,
            ));
        }
        Ok(())
    }

    fn run_pointwise<D: RowDecoder, S: StreamSink>(
        &self,
        decoder: &mut D,
        sink: &mut S,
        run: &StreamRunSpec<'_>,
    ) -> ImgResult<StreamReport> {
        let pre = self.pre_ops.compile_with_budget(&self.budget)?;
        let post = self.post_ops.compile_with_budget(&self.budget)?;
        let bypass_f32 = pre.stages().is_empty()
            && post.stages().is_empty()
            && run.input_spec.format == run.output_spec.format;

        if bypass_f32 {
            let working = decoder
                .capabilities()
                .min_working_set_bytes
                .saturating_add(run.in_row_bytes as u64);
            self.budget.check_alloc_bytes(working)?; /* check includes decoder + 1 raw row */
            sink.begin(run.output_spec, &self.budget)?;
            let mut raw_row = vec![0u8; run.in_row_bytes];
            let mut rows_processed = 0u64;
            for y in 0..run.input_spec.height {
                if !decoder.read_next_row(&mut raw_row)? {
                    return Err(ImgError::malformed_bounds(
                        "stream ended before declared height",
                        Some(decoder.bytes_read()),
                        u64::from(run.input_spec.height),
                        rows_processed,
                    ));
                }
                sink.write_row(y, &raw_row)?;
                rows_processed += 1;
                if y & 63 == 63 {
                    self.check_wall_budget(run.start)?;
                }
            }
            self.check_wall_budget(run.start)?;
            decoder.finish()?;
            sink.finish()?;
            return Ok(StreamReport {
                input_spec: run.input_spec.clone(),
                output_spec: run.output_spec.clone(),
                rows_processed,
                bytes_read: decoder.bytes_read(),
                peak_working_set_bytes: working,
                strip_rows_used: 1,
                temp_disk_bytes: 0,
            });
        }

        let w = run.input_spec.width as usize;
        let row_f32_bytes = (w as u64).saturating_mul(16);
        let min_needed = run.base_row_scratches.saturating_add(row_f32_bytes);
        self.budget.check_alloc_bytes(min_needed)?;

        // Pointwise chains have no vertical dependency: process interleaved U8 RGB/RGBA rows in
        // L1-resident 512-pixel (`8 KiB`) spans (and all other formats in a single reused row)
        // instead of cycling through a multi-MiB `strip_rows * w` `f32` buffer.
        const SPAN_PX: usize = 512;
        let fast_u8_bpp = |spec: &ImageSpec| -> Option<usize> {
            if spec.format.is_planar || spec.format.sample_type != SampleType::U8 {
                return None;
            }
            match spec.format.layout {
                ChannelLayout::Rgb => Some(3),
                ChannelLayout::Rgba => Some(4),
                _ => None,
            }
        };
        let span_bpps = fast_u8_bpp(run.input_spec).zip(fast_u8_bpp(run.output_spec));
        let total_px = (w as u64).saturating_mul(u64::from(run.input_spec.height));
        let single_affine = match (pre.stages(), post.stages()) {
            ([CompiledStage::Affine4x4 { matrix, bias }], [])
            | ([], [CompiledStage::Affine4x4 { matrix, bias }]) => Some((*matrix, *bias)),
            _ => None,
        };
        let lut_size = std::mem::size_of::<AffineRgb8Lut>() as u64;
        let affine_rgb8_lut = if !self.simd_enabled()
            && span_bpps == Some((3, 3))
            && total_px >= 4096
            && self
                .budget
                .check_alloc_bytes(run.base_row_scratches.saturating_add(lut_size))
                .is_ok()
            && let Some((matrix, bias)) = single_affine
        {
            Some(Box::new(AffineRgb8Lut::new(&matrix, &bias)))
        } else {
            None
        };
        let scratch_px = if affine_rgb8_lut.is_some() {
            0
        } else if span_bpps.is_some() {
            w.min(SPAN_PX)
        } else {
            w
        };
        let lut_bytes = if affine_rgb8_lut.is_some() {
            lut_size
        } else {
            0
        };
        let peak_bytes = run
            .base_row_scratches
            .saturating_add((scratch_px as u64).saturating_mul(16))
            .saturating_add(lut_bytes);
        self.budget.check_alloc_bytes(peak_bytes)?;
        let strip_rows = self.config.strip_rows.min(run.input_spec.height).max(1);

        sink.begin(run.output_spec, &self.budget)?;
        let mut raw_row = vec![0u8; run.in_row_bytes];
        let mut out_row = vec![0u8; run.out_row_bytes];
        let mut row_rgba = vec![[0.0f32; 4]; scratch_px];

        let mut rows_processed = 0u64;
        let mut y_base = 0u32;
        while y_base < run.input_spec.height {
            self.check_wall_budget(run.start)?;
            let batch = (run.input_spec.height - y_base).min(strip_rows);
            for local_y in 0..batch as usize {
                if !decoder.read_next_row(&mut raw_row)? {
                    return Err(ImgError::malformed_bounds(
                        "stream ended before declared height",
                        Some(decoder.bytes_read()),
                        u64::from(run.input_spec.height),
                        rows_processed,
                    ));
                }
                let y = y_base + (local_y as u32);
                if let Some(lut) = affine_rgb8_lut.as_deref() {
                    lut.apply_row(&raw_row, &mut out_row);
                } else if let Some((in_bpp, out_bpp)) = span_bpps {
                    let mut x = 0usize;
                    while x < w {
                        let n = (w - x).min(SPAN_PX);
                        let span = &mut row_rgba[..n];
                        let src = &raw_row[x * in_bpp..(x + n) * in_bpp];
                        if in_bpp == 3 {
                            self.backend.rgb_u8_to_rgba_f32(src, span);
                        } else {
                            self.backend.rgba_u8_to_f32(src, span);
                        }
                        if !pre.stages().is_empty() {
                            self.backend
                                .eval_opchain_span_inplace(&pre, y, x as u32, span);
                        }
                        if !post.stages().is_empty() {
                            self.backend
                                .eval_opchain_span_inplace(&post, y, x as u32, span);
                        }
                        let dst = &mut out_row[x * out_bpp..(x + n) * out_bpp];
                        if out_bpp == 3 {
                            self.backend.rgba_f32_to_rgb_u8(span, dst);
                        } else {
                            self.backend.rgba_f32_to_u8(span, dst);
                        }
                        x += n;
                    }
                } else {
                    decode_stream_row(&self.backend, run.input_spec, &raw_row, &mut row_rgba)?;
                    if !pre.stages().is_empty() {
                        self.backend
                            .eval_opchain_span_inplace(&pre, y, 0, &mut row_rgba);
                    }
                    if !post.stages().is_empty() {
                        self.backend
                            .eval_opchain_span_inplace(&post, y, 0, &mut row_rgba);
                    }
                    encode_stream_row(&self.backend, run.output_spec, &row_rgba, &mut out_row)?;
                }
                sink.write_row(y, &out_row)?;
                rows_processed += 1;
            }
            y_base += batch;
        }
        self.check_wall_budget(run.start)?;
        decoder.finish()?;
        sink.finish()?;

        Ok(StreamReport {
            input_spec: run.input_spec.clone(),
            output_spec: run.output_spec.clone(),
            rows_processed,
            bytes_read: decoder.bytes_read(),
            peak_working_set_bytes: peak_bytes,
            strip_rows_used: strip_rows,
            temp_disk_bytes: 0,
        })
    }

    fn run_horizontal_flip<D: RowDecoder, S: StreamSink>(
        &self,
        decoder: &mut D,
        sink: &mut S,
        run: &StreamRunSpec<'_>,
    ) -> ImgResult<StreamReport> {
        let pre = self.pre_ops.compile_with_budget(&self.budget)?;
        let post = self.post_ops.compile_with_budget(&self.budget)?;
        let w = run.input_spec.width as usize;
        let peak_bytes = run
            .base_row_scratches
            .saturating_add((w as u64).saturating_mul(16));
        self.budget.check_alloc_bytes(peak_bytes)?;

        sink.begin(run.output_spec, &self.budget)?;
        let mut raw_row = vec![0u8; run.in_row_bytes];
        let mut out_row = vec![0u8; run.out_row_bytes];
        let mut row_rgba = vec![[0.0f32; 4]; w];
        let mut rows_processed = 0u64;

        for y in 0..run.input_spec.height {
            if !decoder.read_next_row(&mut raw_row)? {
                return Err(ImgError::malformed_bounds(
                    "stream ended before declared height",
                    Some(decoder.bytes_read()),
                    u64::from(run.input_spec.height),
                    rows_processed,
                ));
            }
            decode_stream_row(&self.backend, run.input_spec, &raw_row, &mut row_rgba)?;
            self.backend
                .eval_opchain_span_inplace(&pre, y, 0, &mut row_rgba);
            row_rgba.reverse();
            self.backend
                .eval_opchain_span_inplace(&post, y, 0, &mut row_rgba);
            encode_stream_row(&self.backend, run.output_spec, &row_rgba, &mut out_row)?;
            sink.write_row(y, &out_row)?;
            rows_processed += 1;
            if y & 63 == 63 {
                self.check_wall_budget(run.start)?;
            }
        }
        self.check_wall_budget(run.start)?;
        decoder.finish()?;
        sink.finish()?;

        Ok(StreamReport {
            input_spec: run.input_spec.clone(),
            output_spec: run.output_spec.clone(),
            rows_processed,
            bytes_read: decoder.bytes_read(),
            peak_working_set_bytes: peak_bytes,
            strip_rows_used: 1,
            temp_disk_bytes: 0,
        })
    }

    fn run_crop<D: RowDecoder, S: StreamSink>(
        &self,
        decoder: &mut D,
        sink: &mut S,
        run: &StreamRunSpec<'_>,
        crop: (u32, u32, u32, u32),
    ) -> ImgResult<StreamReport> {
        let (cx, cy, cw, ch) = crop;
        let pre = self.pre_ops.compile_with_budget(&self.budget)?;
        let post = self.post_ops.compile_with_budget(&self.budget)?;
        let interleaved = !run.input_spec.format.is_planar;
        let buf_w = if interleaved {
            cw as usize
        } else {
            run.input_spec.width as usize
        };
        let peak_bytes = run
            .base_row_scratches
            .saturating_add((buf_w as u64).saturating_mul(16));
        self.budget.check_alloc_bytes(peak_bytes)?;

        let mut crop_in_spec = run.input_spec.clone();
        crop_in_spec.width = cw;
        crop_in_spec.height = 1;
        let bpp = run.input_spec.format.bytes_per_pixel()?;
        let x_byte_start = (cx as usize) * bpp;
        let x_byte_end = x_byte_start + (cw as usize) * bpp;

        sink.begin(run.output_spec, &self.budget)?;
        let mut raw_row = vec![0u8; run.in_row_bytes];
        let mut out_row = vec![0u8; run.out_row_bytes];
        let mut row_rgba = vec![[0.0f32; 4]; buf_w];
        let mut rows_processed = 0u64;
        let cy_end = cy + ch;

        for y in 0..run.input_spec.height {
            if !decoder.read_next_row(&mut raw_row)? {
                return Err(ImgError::malformed_bounds(
                    "stream ended before declared height",
                    Some(decoder.bytes_read()),
                    u64::from(run.input_spec.height),
                    u64::from(y),
                ));
            }
            if y >= cy && y < cy_end {
                let cropped = if interleaved {
                    decode_stream_row(
                        &self.backend,
                        &crop_in_spec,
                        &raw_row[x_byte_start..x_byte_end],
                        &mut row_rgba,
                    )?;
                    &mut row_rgba[..]
                } else {
                    decode_stream_row(&self.backend, run.input_spec, &raw_row, &mut row_rgba)?;
                    &mut row_rgba[cx as usize..(cx + cw) as usize]
                };
                self.backend.eval_opchain_span_inplace(&pre, y, cx, cropped);
                let dst_y = y - cy;
                self.backend
                    .eval_opchain_span_inplace(&post, dst_y, 0, cropped);
                encode_stream_row(&self.backend, run.output_spec, cropped, &mut out_row)?;
                sink.write_row(dst_y, &out_row)?;
                rows_processed += 1;
            }
            if y & 63 == 63 {
                self.check_wall_budget(run.start)?;
            }
        }
        self.check_wall_budget(run.start)?;
        decoder.finish()?;
        sink.finish()?;

        Ok(StreamReport {
            input_spec: run.input_spec.clone(),
            output_spec: run.output_spec.clone(),
            rows_processed,
            bytes_read: decoder.bytes_read(),
            peak_working_set_bytes: peak_bytes,
            strip_rows_used: 1,
            temp_disk_bytes: 0,
        })
    }

    fn run_separable_resize<D: RowDecoder, S: StreamSink>(
        &self,
        decoder: &mut D,
        sink: &mut S,
        run: &StreamRunSpec<'_>,
        params: (u32, u32, ResampleFilter, BorderMode),
    ) -> ImgResult<StreamReport> {
        let (dw_u32, dh_u32, filter, border) = params;
        let pre = self.pre_ops.compile_with_budget(&self.budget)?;
        let post = self.post_ops.compile_with_budget(&self.budget)?;
        let sw_u32 = run.input_spec.width;
        let sh_u32 = run.input_spec.height;
        let sw = sw_u32 as usize;
        let sh = sh_u32 as usize;
        let dw = dw_u32 as usize;
        let dh = dh_u32 as usize;

        let table_bytes = ResampleTable::byte_size_estimate(sw_u32, dw_u32, filter)?
            .saturating_add(ResampleTable::byte_size_estimate(sh_u32, dh_u32, filter)?);
        self.budget
            .check_alloc_bytes(run.base_row_scratches.saturating_add(table_bytes))?;
        let table_x = ResampleTable::build(sw_u32, dw_u32, filter, border)?;
        let table_y = ResampleTable::build(sh_u32, dh_u32, filter, border)?;
        let taps_y = table_y.taps_per_pixel;

        // Compute the exact sliding-ring window so every active vertical tap stays resident
        // even when `BorderMode::Reflect` pulls an earlier row back after advancing.
        let mut running_max_end = 0usize;
        let mut max_span = 1usize;
        for dy in 0..dh {
            let base = dy * taps_y;
            let mut row_min = usize::MAX;
            let mut row_max_end = 0usize;
            for t in 0..taps_y {
                let idx = table_y.indices[base + t];
                let w = table_y.weights[base + t];
                if idx != ZERO_TAP_INDEX && w != 0.0 {
                    let ry = idx as usize;
                    row_min = row_min.min(ry);
                    row_max_end = row_max_end.max(ry + 1);
                }
            }
            if row_min != usize::MAX {
                running_max_end = running_max_end.max(row_max_end.min(sh));
                max_span = max_span.max(running_max_end - row_min);
            }
        }
        let ring_len = max_span.min(sh);
        let src_row_f32_bytes = (sw as u64).saturating_mul(16);
        let dst_row_f32_bytes = (dw as u64).saturating_mul(16);
        let ring_bytes = (ring_len as u64).saturating_mul(dst_row_f32_bytes);
        let peak_bytes = run
            .base_row_scratches
            .saturating_add(table_bytes)
            .saturating_add(src_row_f32_bytes)
            .saturating_add(ring_bytes)
            .saturating_add(dst_row_f32_bytes);
        self.budget.check_alloc_bytes(peak_bytes)?;

        sink.begin(run.output_spec, &self.budget)?;
        let mut raw_row = vec![0u8; run.in_row_bytes];
        let mut out_row = vec![0u8; run.out_row_bytes];
        let mut src_rgba = vec![[0.0f32; 4]; sw];
        let mut ring = vec![vec![[0.0f32; 4]; dw]; ring_len];
        let mut dst_rgba = vec![[0.0f32; 4]; dw];
        let mut loaded_up_to = 0usize;

        for dy in 0..dh {
            let base = dy * taps_y;
            let mut needed_max = 0usize;
            for t in 0..taps_y {
                let idx = table_y.indices[base + t];
                let w = table_y.weights[base + t];
                if idx != ZERO_TAP_INDEX && w != 0.0 {
                    needed_max = needed_max.max((idx as usize) + 1);
                }
            }
            needed_max = needed_max.min(sh);
            let keep_from = needed_max.saturating_sub(ring_len);

            while loaded_up_to < needed_max {
                if !decoder.read_next_row(&mut raw_row)? {
                    return Err(ImgError::malformed_bounds(
                        "stream ended before declared height",
                        Some(decoder.bytes_read()),
                        sh as u64,
                        loaded_up_to as u64,
                    ));
                }
                if loaded_up_to >= keep_from {
                    decode_stream_row(&self.backend, run.input_spec, &raw_row, &mut src_rgba)?;
                    self.backend.eval_opchain_span_inplace(
                        &pre,
                        loaded_up_to as u32,
                        0,
                        &mut src_rgba,
                    );
                    let slot = &mut ring[loaded_up_to % ring_len];
                    self.backend.resample_h_rgba_f32(&src_rgba, slot, &table_x);
                }
                loaded_up_to += 1;
                if loaded_up_to & 63 == 0 {
                    self.check_wall_budget(run.start)?;
                }
            }

            let empty: &[[f32; 4]] = &[];
            let mut row_refs = [empty; MAX_STACK_TAPS];
            let mut row_weights = [0.0f32; MAX_STACK_TAPS];
            let mut active = 0usize;
            for t in 0..taps_y {
                let idx = table_y.indices[base + t];
                let w = table_y.weights[base + t];
                if idx != ZERO_TAP_INDEX && w != 0.0 {
                    row_refs[active] = &ring[(idx as usize) % ring_len];
                    row_weights[active] = w;
                    active += 1;
                }
            }
            if active == 0 {
                dst_rgba.fill([0.0; 4]);
            } else {
                self.backend.resample_v_row_rgba_f32(
                    &row_refs[..active],
                    &mut dst_rgba,
                    &row_weights[..active],
                );
            }
            self.backend
                .eval_opchain_span_inplace(&post, dy as u32, 0, &mut dst_rgba);
            encode_stream_row(&self.backend, run.output_spec, &dst_rgba, &mut out_row)?;
            sink.write_row(dy as u32, &out_row)?;
            if dy & 63 == 63 {
                self.check_wall_budget(run.start)?;
            }
        }

        while loaded_up_to < sh {
            if !decoder.read_next_row(&mut raw_row)? {
                return Err(ImgError::malformed_bounds(
                    "stream ended before declared height",
                    Some(decoder.bytes_read()),
                    sh as u64,
                    loaded_up_to as u64,
                ));
            }
            loaded_up_to += 1;
            if loaded_up_to & 63 == 0 {
                self.check_wall_budget(run.start)?;
            }
        }
        self.check_wall_budget(run.start)?;
        decoder.finish()?;
        sink.finish()?;

        Ok(StreamReport {
            input_spec: run.input_spec.clone(),
            output_spec: run.output_spec.clone(),
            rows_processed: u64::from(dh_u32),
            bytes_read: decoder.bytes_read(),
            peak_working_set_bytes: peak_bytes,
            strip_rows_used: ring_len as u32,
            temp_disk_bytes: 0,
        })
    }

    fn run_stencil_ring<D: RowDecoder, S: StreamSink>(
        &self,
        decoder: &mut D,
        sink: &mut S,
        run: &StreamRunSpec<'_>,
        spatial: &StreamSpatial,
    ) -> ImgResult<StreamReport> {
        let (_rx, ry) = spatial.halo_radius();
        if ry > self.config.strip_rows {
            return Err(ImgError::unsupported(
                format!(
                    "spatial halo radius {ry} exceeds configured strip_rows {}",
                    self.config.strip_rows
                ),
                None,
            ));
        }
        if ry == 0 {
            return self.run_pointwise(decoder, sink, run);
        }

        let pre = self.pre_ops.compile_with_budget(&self.budget)?;
        let post = self.post_ops.compile_with_budget(&self.budget)?;

        let sw = run.input_spec.width as usize;
        let sh = run.input_spec.height as usize;
        let ring_len = ((2 * ry + 1) as usize).min(sh);
        let needs_orig_ring = matches!(spatial, StreamSpatial::Unsharp { .. });
        let ring_count: u64 = if needs_orig_ring { 2 } else { 1 };
        let row_f32_bytes = (sw as u64).saturating_mul(16);
        let total_f32_rows = 2u64.saturating_add((ring_len as u64).saturating_mul(ring_count));
        let peak_bytes = run
            .base_row_scratches
            .saturating_add(total_f32_rows.saturating_mul(row_f32_bytes));
        self.budget.check_alloc_bytes(peak_bytes)?;

        let kernel_opt: Option<Vec<f32>> = match spatial {
            StreamSpatial::Op(SpatialOp::SeparableGaussian { sigma, .. })
            | StreamSpatial::Unsharp { sigma, .. } => Some(gaussian_kernel_1d(*sigma)),
            _ => None,
        };

        sink.begin(run.output_spec, &self.budget)?;
        let mut raw_row = vec![0u8; run.in_row_bytes];
        let mut out_row = vec![0u8; run.out_row_bytes];
        let mut src_rgba = vec![[0.0f32; 4]; sw];
        let mut dst_rgba = vec![[0.0f32; 4]; sw];
        let mut ring_primary = vec![vec![[0.0f32; 4]; sw]; ring_len];
        let mut ring_orig = if needs_orig_ring {
            vec![vec![[0.0f32; 4]; sw]; ring_len]
        } else {
            Vec::new()
        };

        let mut loaded_rows = 0usize;
        for y_out in 0..sh {
            let need_end = (y_out + (ry as usize) + 1).min(sh);
            while loaded_rows < need_end {
                if !decoder.read_next_row(&mut raw_row)? {
                    return Err(ImgError::malformed_bounds(
                        "stream ended before declared height",
                        Some(decoder.bytes_read()),
                        sh as u64,
                        loaded_rows as u64,
                    ));
                }
                decode_stream_row(&self.backend, run.input_spec, &raw_row, &mut src_rgba)?;
                self.backend
                    .eval_opchain_span_inplace(&pre, loaded_rows as u32, 0, &mut src_rgba);
                let slot_idx = loaded_rows % ring_len;

                match spatial {
                    StreamSpatial::Op(SpatialOp::BoxBlur { radius, border }) => {
                        horiz_box_blur(&src_rgba, &mut ring_primary[slot_idx], *radius, *border);
                    }
                    StreamSpatial::Op(SpatialOp::SeparableGaussian { border, .. }) => {
                        if let Some(ref k) = kernel_opt {
                            self.backend.convolve_h_border_rgba_f32(
                                &src_rgba,
                                &mut ring_primary[slot_idx],
                                k,
                                *border,
                            );
                        }
                    }
                    StreamSpatial::Unsharp { border, .. } => {
                        ring_orig[slot_idx].copy_from_slice(&src_rgba);
                        if let Some(ref k) = kernel_opt {
                            self.backend.convolve_h_border_rgba_f32(
                                &src_rgba,
                                &mut ring_primary[slot_idx],
                                k,
                                *border,
                            );
                        }
                    }
                    StreamSpatial::Op(SpatialOp::Sobel { .. } | SpatialOp::Convolve3x3 { .. }) => {
                        ring_primary[slot_idx].copy_from_slice(&src_rgba);
                    }
                    _ => {}
                }
                loaded_rows += 1;
            }

            let view = RingView {
                ring: &ring_primary,
                sw,
                sh,
                y_out,
            };
            match spatial {
                StreamSpatial::Op(SpatialOp::BoxBlur { radius, border }) => {
                    vert_box_blur(&view, *radius, *border, &mut dst_rgba);
                }
                StreamSpatial::Op(SpatialOp::SeparableGaussian { border, .. }) => {
                    if let Some(ref k) = kernel_opt {
                        vert_convolve_1d(&self.backend, &view, k, *border, &mut dst_rgba);
                    }
                }
                StreamSpatial::Unsharp {
                    amount,
                    threshold,
                    border,
                    ..
                } => {
                    if let Some(ref k) = kernel_opt {
                        vert_convolve_1d(&self.backend, &view, k, *border, &mut dst_rgba);
                        let orig_row = &ring_orig[y_out % ring_len];
                        for (dst_px, &orig) in dst_rgba.iter_mut().zip(orig_row.iter()) {
                            let raw_blur = *dst_px;
                            let mut out = orig;
                            for c in 0..3 {
                                let diff = orig[c] - raw_blur[c];
                                if diff.abs() >= *threshold {
                                    out[c] = orig[c] + (*amount) * diff;
                                }
                            }
                            *dst_px = out;
                        }
                    }
                }
                StreamSpatial::Op(SpatialOp::Sobel { border }) => {
                    eval_sobel_row(&view, *border, &mut dst_rgba);
                }
                StreamSpatial::Op(SpatialOp::Convolve3x3 { kernel, border }) => {
                    eval_convolve3x3_row(&view, kernel, *border, &mut dst_rgba);
                }
                _ => {}
            }

            self.backend
                .eval_opchain_span_inplace(&post, y_out as u32, 0, &mut dst_rgba);
            encode_stream_row(&self.backend, run.output_spec, &dst_rgba, &mut out_row)?;
            sink.write_row(y_out as u32, &out_row)?;
            if y_out & 63 == 63 {
                self.check_wall_budget(run.start)?;
            }
        }

        self.check_wall_budget(run.start)?;
        decoder.finish()?;
        sink.finish()?;

        Ok(StreamReport {
            input_spec: run.input_spec.clone(),
            output_spec: run.output_spec.clone(),
            rows_processed: u64::from(run.input_spec.height),
            bytes_read: decoder.bytes_read(),
            peak_working_set_bytes: peak_bytes,
            strip_rows_used: ring_len as u32,
            temp_disk_bytes: 0,
        })
    }
}

/// Bit-exact fused `RGB8 -> Affine4x4 -> RGB8` LUT (`12 KiB`) for scalar streaming.
///
/// Preserves the exact IEEE-754 evaluation order of `rgb_u8_to_rgba_f32` +
/// `CompiledStage::Affine4x4` + `rgba_f32_to_rgb_u8` (`(((m0*r + m1*g) + m2*b) + m3*1.0) + bias`)
/// while eliminating the intermediate `[[f32; 4]]` buffer and per-pixel matrix multiplies.
#[repr(align(16))]
struct AffineRgb8Lut {
    r: [[f32; 4]; 256],
    g: [[f32; 4]; 256],
    b: [[f32; 4]; 256],
    m3: [f32; 4],
    bias: [f32; 4],
}

impl AffineRgb8Lut {
    fn new(matrix: &[[f32; 4]; 4], bias: &[f32; 4]) -> Self {
        let mut r = [[0.0f32; 4]; 256];
        let mut g = [[0.0f32; 4]; 256];
        let mut b = [[0.0f32; 4]; 256];
        for i in 0..256 {
            let v = (i as f32) / 255.0;
            for c in 0..4 {
                r[i][c] = matrix[c][0] * v;
                g[i][c] = matrix[c][1] * v;
                b[i][c] = matrix[c][2] * v;
            }
        }
        Self {
            r,
            g,
            b,
            m3: [matrix[0][3], matrix[1][3], matrix[2][3], matrix[3][3]],
            bias: *bias,
        }
    }

    #[inline(never)]
    fn apply_row(&self, src: &[u8], dst: &mut [u8]) {
        const HALF_MINUS_ULP: f32 = f32::from_bits(0x3eff_ffff);
        let m3 = self.m3;
        let bias = self.bias;
        let (sc, _) = src.as_chunks::<3>();
        let (dc, _) = dst.as_chunks_mut::<3>();
        for (inp, out) in sc.iter().zip(dc.iter_mut()) {
            let rv = self.r[inp[0] as usize];
            let gv = self.g[inp[1] as usize];
            let bv = self.b[inp[2] as usize];
            for c in 0..3 {
                let v = (((rv[c] + gv[c]) + bv[c]) + m3[c]) + bias[c];
                let clamped = if v > 0.0 {
                    if v < 1.0 { v } else { 1.0 }
                } else {
                    0.0
                };
                out[c] = (clamped * 255.0 + HALF_MINUS_ULP) as u8;
            }
        }
    }
}

#[inline]
fn decode_stream_row(
    backend: &CpuBackend,
    spec: &ImageSpec,
    row: &[u8],
    out: &mut [[f32; 4]],
) -> ImgResult<()> {
    if !spec.format.is_planar && out.len() == spec.width as usize {
        match (spec.format.sample_type, spec.format.layout) {
            (SampleType::U8, ChannelLayout::Rgba) if row.len() == out.len() * 4 => {
                backend.rgba_u8_to_f32(row, out);
                return Ok(());
            }
            (SampleType::U8, ChannelLayout::Rgb) if row.len() == out.len() * 3 => {
                backend.rgb_u8_to_rgba_f32(row, out);
                return Ok(());
            }
            _ => {}
        }
    }
    row_bytes_to_rgba_f32(spec, row, out)
}

#[inline]
fn encode_stream_row(
    backend: &CpuBackend,
    spec: &ImageSpec,
    row: &[[f32; 4]],
    out: &mut [u8],
) -> ImgResult<()> {
    if !spec.format.is_planar && row.len() == spec.width as usize {
        match (spec.format.sample_type, spec.format.layout) {
            (SampleType::U8, ChannelLayout::Rgba) if out.len() == row.len() * 4 => {
                backend.rgba_f32_to_u8(row, out);
                return Ok(());
            }
            (SampleType::U8, ChannelLayout::Rgb) if out.len() == row.len() * 3 => {
                backend.rgba_f32_to_rgb_u8(row, out);
                return Ok(());
            }
            _ => {}
        }
    }
    rgba_f32_to_row_bytes(spec, row, out)
}

/// Convenience function to stream `reader` through `chain` into `sink` with default `strip_rows = 64`.
pub fn execute_stream_pipeline<R: Read, S: StreamSink>(
    reader: R,
    chain: &OpChain,
    budget: &ResourceBudget,
    sink: &mut S,
) -> ImgResult<StreamReport> {
    StreamPipeline::new(budget.clone())?
        .with_opchain(chain.clone())
        .execute_reader(reader, sink)
}

/// Convenience function to stream-decode `reader`, apply `chain`, and stream-encode into `writer`.
pub fn execute_stream_to_format<R: Read, W: Write + 'static>(
    reader: R,
    chain: &OpChain,
    budget: &ResourceBudget,
    writer: W,
    out_format: CodecFormat,
) -> ImgResult<StreamReport> {
    StreamPipeline::new(budget.clone())?
        .with_opchain(chain.clone())
        .execute_to_format(reader, writer, out_format)
}

#[inline]
fn sample_row_px(src: &[[f32; 4]], x: isize, border: BorderMode) -> [f32; 4] {
    match resolve_border_coord(x, src.len(), border) {
        Some(sx) => src[sx],
        None => [0.0; 4],
    }
}

fn horiz_box_blur(src: &[[f32; 4]], dst: &mut [[f32; 4]], radius: u32, border: BorderMode) {
    let r = radius as isize;
    let inv = 1.0 / ((2 * radius + 1) as f32);
    for (x, out) in dst.iter_mut().enumerate() {
        let mut acc = [0.0f32; 4];
        for dx in -r..=r {
            let px = sample_row_px(src, (x as isize) + dx, border);
            for c in 0..4 {
                acc[c] += px[c];
            }
        }
        *out = [acc[0] * inv, acc[1] * inv, acc[2] * inv, acc[3] * inv];
    }
}

fn vert_box_blur(view: &RingView<'_>, radius: u32, border: BorderMode, dst: &mut [[f32; 4]]) {
    let ring_len = view.ring.len();
    let r = radius as isize;
    let inv = 1.0 / ((2 * radius + 1) as f32);
    for px in dst.iter_mut() {
        *px = [0.0; 4];
    }
    for dy in -r..=r {
        if let Some(sy) = resolve_border_coord((view.y_out as isize) + dy, view.sh, border) {
            let row = &view.ring[sy % ring_len];
            for x in 0..view.sw {
                for c in 0..4 {
                    dst[x][c] += row[x][c];
                }
            }
        }
    }
    for px in dst.iter_mut() {
        px[0] *= inv;
        px[1] *= inv;
        px[2] *= inv;
        px[3] *= inv;
    }
}

fn vert_convolve_1d(
    backend: &CpuBackend,
    view: &RingView<'_>,
    kernel: &[f32],
    border: BorderMode,
    dst: &mut [[f32; 4]],
) {
    let ring_len = view.ring.len();
    let r = ((kernel.len() - 1) / 2) as isize;
    if kernel.len() <= MAX_STACK_TAPS {
        let empty: &[[f32; 4]] = &[];
        let mut row_refs = [empty; MAX_STACK_TAPS];
        let mut row_weights = [0.0f32; MAX_STACK_TAPS];
        let mut active = 0usize;
        for (ki, &w) in kernel.iter().enumerate() {
            let dy = (ki as isize) - r;
            if let Some(sy) = resolve_border_coord((view.y_out as isize) + dy, view.sh, border) {
                row_refs[active] = &view.ring[sy % ring_len];
                row_weights[active] = w;
                active += 1;
            }
        }
        backend.convolve_v_row_rgba_f32(&row_refs[..active], dst, &row_weights[..active]);
        return;
    }
    let mut row_refs = Vec::with_capacity(kernel.len());
    let mut row_weights = Vec::with_capacity(kernel.len());
    for (ki, &w) in kernel.iter().enumerate() {
        let dy = (ki as isize) - r;
        if let Some(sy) = resolve_border_coord((view.y_out as isize) + dy, view.sh, border) {
            row_refs.push(view.ring[sy % ring_len].as_slice());
            row_weights.push(w);
        }
    }
    backend.convolve_v_row_rgba_f32(&row_refs, dst, &row_weights);
}

fn eval_sobel_row(view: &RingView<'_>, border: BorderMode, dst: &mut [[f32; 4]]) {
    const GX: [[f32; 3]; 3] = [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]];
    const GY: [[f32; 3]; 3] = [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]];
    let ring_len = view.ring.len();
    let r_top = resolve_border_coord((view.y_out as isize) - 1, view.sh, border);
    let r_mid = Some(view.y_out);
    let r_bot = resolve_border_coord((view.y_out as isize) + 1, view.sh, border);
    let rows = [
        r_top.map(|i| &view.ring[i % ring_len]),
        r_mid.map(|i| &view.ring[i % ring_len]),
        r_bot.map(|i| &view.ring[i % ring_len]),
    ];
    let center_row = &view.ring[view.y_out % ring_len];

    for x in 0..view.sw {
        let mut gx = [0.0f32; 3];
        let mut gy = [0.0f32; 3];
        for (ky, row_opt) in rows.iter().enumerate() {
            if let Some(row) = row_opt {
                for kx in 0..3 {
                    let sx = (x as isize) + (kx as isize) - 1;
                    let px = sample_row_px(row, sx, border);
                    let wx = GX[ky][kx];
                    let wy = GY[ky][kx];
                    for c in 0..3 {
                        gx[c] += wx * px[c];
                        gy[c] += wy * px[c];
                    }
                }
            }
        }
        dst[x] = [
            gx[0].hypot(gy[0]),
            gx[1].hypot(gy[1]),
            gx[2].hypot(gy[2]),
            center_row[x][3],
        ];
    }
}

fn eval_convolve3x3_row(
    view: &RingView<'_>,
    kernel: &[[f32; 3]; 3],
    border: BorderMode,
    dst: &mut [[f32; 4]],
) {
    let ring_len = view.ring.len();
    let rows = [
        resolve_border_coord((view.y_out as isize) - 1, view.sh, border)
            .map(|i| &view.ring[i % ring_len]),
        Some(&view.ring[view.y_out % ring_len]),
        resolve_border_coord((view.y_out as isize) + 1, view.sh, border)
            .map(|i| &view.ring[i % ring_len]),
    ];
    for (x, out) in dst.iter_mut().enumerate().take(view.sw) {
        let mut acc = [0.0f32; 4];
        for (ky, row_opt) in rows.iter().enumerate() {
            if let Some(row) = row_opt {
                for (kx, &w) in kernel[ky].iter().enumerate() {
                    let sx = (x as isize) + (kx as isize) - 1;
                    let px = sample_row_px(row, sx, border);
                    for c in 0..4 {
                        acc[c] += w * px[c];
                    }
                }
            }
        }
        *out = acc;
    }
}
