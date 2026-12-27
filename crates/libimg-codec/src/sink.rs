//! Monomorphized, zero-`unsafe` [`RowSink`] and [`TileSink`] pixel-output traits
//! and adapters connecting Tier-1 codec frontends to contiguous rasters,
//! streaming encoders, and tiled image consumers without per-pixel dynamic dispatch.

use libimg_core::{DecodeCapabilities, ImageSpec, ImgError, ImgResult, ResourceBudget};

use crate::DecodedImage;
use crate::stream::{RowDecoder, StreamSink};

/// Non-empty 2D pixel rectangle `(x, y, width, height)` for [`TileSink::write_tile`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TileRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl TileRect {
    /// Construct a [`TileRect`], rejecting zero `width` or `height`.
    pub fn new(x: u32, y: u32, width: u32, height: u32) -> ImgResult<Self> {
        if width == 0 || height == 0 {
            return Err(ImgError::malformed(
                "TileRect dimensions must be strictly positive",
                None,
            ));
        }
        Ok(Self {
            x,
            y,
            width,
            height,
        })
    }

    /// Validate that this rectangle is non-empty and fits within
    /// `(canvas_w, canvas_h)` without integer overflow.
    pub fn validate_in(self, canvas_w: u32, canvas_h: u32) -> ImgResult<()> {
        if self.width == 0
            || self.height == 0
            || self
                .x
                .checked_add(self.width)
                .is_none_or(|ex| ex > canvas_w)
            || self
                .y
                .checked_add(self.height)
                .is_none_or(|ey| ey > canvas_h)
        {
            return Err(ImgError::malformed(
                format!(
                    "tile rect ({}, {}, {}x{}) exceeds canvas {canvas_w}x{canvas_h}",
                    self.x, self.y, self.width, self.height
                ),
                None,
            ));
        }
        Ok(())
    }
}

/// Scanline-oriented pixel-output sink for codec frontends.
///
/// Sinks backed by a contiguous buffer may override [`RowSink::row_mut`] (and
/// optionally [`RowSink::commit_row`]) so [`decode_rows_into`] decodes each
/// scanline directly into the destination slice with zero intermediate copy or
/// scratch allocation.
pub trait RowSink {
    /// Initialize the sink for `spec` and `capabilities` under `budget`.
    fn begin(
        &mut self,
        spec: &ImageSpec,
        capabilities: &DecodeCapabilities,
        budget: &ResourceBudget,
    ) -> ImgResult<()>;

    /// Receive a complete decoded scanline `y` (`row.len() == spec.row_bytes()`).
    fn write_row(&mut self, y: u32, row: &[u8]) -> ImgResult<()>;

    /// Optional zero-copy destination slice for scanline `y`
    /// (`len == spec.row_bytes()`). When `Some`, callers write the row directly
    /// and then invoke [`RowSink::commit_row`] instead of [`RowSink::write_row`].
    #[inline]
    fn row_mut(&mut self, y: u32) -> Option<&mut [u8]> {
        let _ = y;
        None
    }

    /// Notify the sink that scanline `y` returned by [`RowSink::row_mut`] has
    /// been populated.
    #[inline]
    fn commit_row(&mut self, y: u32) -> ImgResult<()> {
        let _ = y;
        Ok(())
    }

    /// Finalize output after all scanlines have been delivered.
    #[inline]
    fn finish(&mut self) -> ImgResult<()> {
        Ok(())
    }
}

/// 2D tile-oriented pixel-output sink for tiled/strip codec frontends.
pub trait TileSink {
    /// Initialize the sink for `spec` and `capabilities` under `budget`.
    fn begin(
        &mut self,
        spec: &ImageSpec,
        capabilities: &DecodeCapabilities,
        budget: &ResourceBudget,
    ) -> ImgResult<()>;

    /// Receive an interleaved pixel tile covering `rect` with byte stride
    /// `row_stride >= rect.width * bytes_per_pixel`.
    fn write_tile(&mut self, rect: TileRect, row_stride: usize, data: &[u8]) -> ImgResult<()>;

    /// Finalize output after all tiles have been delivered.
    #[inline]
    fn finish(&mut self) -> ImgResult<()> {
        Ok(())
    }
}

/// Contiguous, budget-checked [`DecodedImage`] collector implementing both
/// [`RowSink`] (zero-copy via [`RowSink::row_mut`]) and [`TileSink`].
#[derive(Debug, Default)]
pub struct ImageBufferSink {
    spec: Option<ImageSpec>,
    capabilities: DecodeCapabilities,
    row_bytes: usize,
    data: Vec<u8>,
    finished: bool,
}

impl ImageBufferSink {
    /// Create an empty, uninitialized [`ImageBufferSink`].
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    fn init_buffer(
        &mut self,
        spec: &ImageSpec,
        capabilities: &DecodeCapabilities,
        budget: &ResourceBudget,
    ) -> ImgResult<()> {
        budget.check_spec(spec)?;
        let row_bytes = spec.row_bytes()?;
        let out_bytes = spec.buffer_bytes()?;
        self.data = vec![0u8; out_bytes];
        self.spec = Some(spec.clone());
        self.capabilities = *capabilities;
        self.row_bytes = row_bytes;
        self.finished = false;
        Ok(())
    }

    fn mark_finished(&mut self) -> ImgResult<()> {
        if self.spec.is_none() {
            return Err(ImgError::malformed(
                "ImageBufferSink::finish called before begin",
                None,
            ));
        }
        self.finished = true;
        Ok(())
    }

    /// Consume the finalized sink and return the validated [`DecodedImage`].
    pub fn into_image(self) -> ImgResult<DecodedImage> {
        let Some(spec) = self.spec else {
            return Err(ImgError::malformed(
                "ImageBufferSink::into_image called before begin",
                None,
            ));
        };
        if !self.finished {
            return Err(ImgError::malformed(
                "ImageBufferSink::into_image called before finish",
                None,
            ));
        }
        DecodedImage::new(spec, self.capabilities, self.data)
    }
}

impl RowSink for ImageBufferSink {
    fn begin(
        &mut self,
        spec: &ImageSpec,
        capabilities: &DecodeCapabilities,
        budget: &ResourceBudget,
    ) -> ImgResult<()> {
        self.init_buffer(spec, capabilities, budget)
    }

    fn write_row(&mut self, y: u32, row: &[u8]) -> ImgResult<()> {
        let Some(ref spec) = self.spec else {
            return Err(ImgError::malformed(
                "ImageBufferSink::write_row called before begin",
                None,
            ));
        };
        if y >= spec.height {
            return Err(ImgError::malformed_bounds(
                "ImageBufferSink row index out of range",
                None,
                u64::from(spec.height),
                u64::from(y),
            ));
        }
        if row.len() != self.row_bytes {
            return Err(ImgError::malformed_bounds(
                "ImageBufferSink row byte length mismatch",
                None,
                self.row_bytes as u64,
                row.len() as u64,
            ));
        }
        let start = (y as usize) * self.row_bytes;
        self.data[start..start + self.row_bytes].copy_from_slice(row);
        Ok(())
    }

    #[inline]
    fn row_mut(&mut self, y: u32) -> Option<&mut [u8]> {
        let spec = self.spec.as_ref()?;
        if y >= spec.height {
            return None;
        }
        let start = (y as usize) * self.row_bytes;
        Some(&mut self.data[start..start + self.row_bytes])
    }

    #[inline]
    fn finish(&mut self) -> ImgResult<()> {
        self.mark_finished()
    }
}

impl TileSink for ImageBufferSink {
    fn begin(
        &mut self,
        spec: &ImageSpec,
        capabilities: &DecodeCapabilities,
        budget: &ResourceBudget,
    ) -> ImgResult<()> {
        if spec.format.is_planar {
            return Err(ImgError::unsupported(
                "ImageBufferSink TileSink requires interleaved pixels",
                None,
            ));
        }
        self.init_buffer(spec, capabilities, budget)
    }

    fn write_tile(&mut self, rect: TileRect, row_stride: usize, data: &[u8]) -> ImgResult<()> {
        let Some(ref spec) = self.spec else {
            return Err(ImgError::malformed(
                "ImageBufferSink::write_tile called before begin",
                None,
            ));
        };
        if spec.format.is_planar {
            return Err(ImgError::unsupported(
                "ImageBufferSink TileSink requires interleaved pixels",
                None,
            ));
        }
        rect.validate_in(spec.width, spec.height)?;
        let bpp = spec.format.bytes_per_pixel()?;
        let tile_row_bytes = (rect.width as usize).checked_mul(bpp).ok_or_else(|| {
            ImgError::overflow(
                "tile_row_bytes",
                Some(u64::from(rect.width)),
                Some(bpp as u64),
            )
        })?;
        if row_stride < tile_row_bytes {
            return Err(ImgError::malformed_bounds(
                "ImageBufferSink tile row_stride smaller than tile row width",
                None,
                tile_row_bytes as u64,
                row_stride as u64,
            ));
        }
        let rows = rect.height as usize;
        let required = (rows - 1)
            .checked_mul(row_stride)
            .and_then(|v| v.checked_add(tile_row_bytes))
            .ok_or_else(|| {
                ImgError::overflow(
                    "tile_data_bytes",
                    Some(rows as u64),
                    Some(row_stride as u64),
                )
            })?;
        if data.len() < required {
            return Err(ImgError::malformed_bounds(
                "ImageBufferSink tile buffer shorter than required stride extent",
                None,
                required as u64,
                data.len() as u64,
            ));
        }
        let x_byte = (rect.x as usize) * bpp;
        for ty in 0..rows {
            let src_start = ty * row_stride;
            let dst_start = (rect.y as usize + ty) * self.row_bytes + x_byte;
            self.data[dst_start..dst_start + tile_row_bytes]
                .copy_from_slice(&data[src_start..src_start + tile_row_bytes]);
        }
        Ok(())
    }

    #[inline]
    fn finish(&mut self) -> ImgResult<()> {
        self.mark_finished()
    }
}

/// Adapter exposing any existing [`StreamSink`] as a [`RowSink`].
#[derive(Debug)]
pub struct StreamSinkAdapter<S>(pub S);

impl<S> StreamSinkAdapter<S> {
    /// Wrap `sink` as a [`RowSink`].
    #[inline]
    pub const fn new(sink: S) -> Self {
        Self(sink)
    }

    /// Unwrap the inner [`StreamSink`].
    #[inline]
    pub fn into_inner(self) -> S {
        self.0
    }
}

impl<S: StreamSink> RowSink for StreamSinkAdapter<S> {
    #[inline]
    fn begin(
        &mut self,
        spec: &ImageSpec,
        _capabilities: &DecodeCapabilities,
        budget: &ResourceBudget,
    ) -> ImgResult<()> {
        self.0.begin(spec, budget)
    }

    #[inline]
    fn write_row(&mut self, y: u32, row: &[u8]) -> ImgResult<()> {
        self.0.write_row(y, row)
    }

    #[inline]
    fn finish(&mut self) -> ImgResult<()> {
        self.0.finish()
    }
}

/// Pump all scanlines from `decoder` into `sink` under `budget` using
/// monomorphized dispatch (zero-copy when [`RowSink::row_mut`] returns `Some`,
/// otherwise reusing a single budget-checked scanline scratch buffer).
pub fn decode_rows_into<D: RowDecoder, S: RowSink>(
    decoder: &mut D,
    sink: &mut S,
    budget: &ResourceBudget,
) -> ImgResult<()> {
    let height = decoder.spec().height;
    let row_bytes = decoder.spec().row_bytes()?;
    sink.begin(decoder.spec(), decoder.capabilities(), budget)?;

    let mut scratch: Vec<u8> = Vec::new();
    for y in 0..height {
        if let Some(dst) = sink.row_mut(y) {
            if dst.len() != row_bytes {
                return Err(ImgError::malformed_bounds(
                    "RowSink::row_mut byte length mismatch",
                    None,
                    row_bytes as u64,
                    dst.len() as u64,
                ));
            }
            if !decoder.read_next_row(dst)? {
                return Err(ImgError::malformed_bounds(
                    "streaming decoder ended before expected image height",
                    Some(decoder.bytes_read()),
                    u64::from(height),
                    u64::from(y),
                ));
            }
            sink.commit_row(y)?;
        } else {
            if scratch.is_empty() {
                budget.check_alloc_bytes(row_bytes as u64)?;
                scratch.resize(row_bytes, 0);
            }
            if !decoder.read_next_row(&mut scratch)? {
                return Err(ImgError::malformed_bounds(
                    "streaming decoder ended before expected image height",
                    Some(decoder.bytes_read()),
                    u64::from(height),
                    u64::from(y),
                ));
            }
            sink.write_row(y, &scratch)?;
        }
    }
    decoder.finish()?;
    sink.finish()
}
