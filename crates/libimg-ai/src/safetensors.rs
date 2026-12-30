//! Strict, `ResourceBudget`-bounded, zero-copy `.safetensors` reader and
//! deterministic serializer.
//!
//! Container layout (SafeTensors specification):
//! - Bytes `0..8`: little-endian `u64` JSON header byte length `N`.
//! - Bytes `8..8 + N`: UTF-8 JSON object beginning with `{` (optional trailing
//!   ASCII space padding), mapping optional `"__metadata__"` to a
//!   `string -> string` object and each tensor name to
//!   `{ "dtype", "shape", "data_offsets": [begin, end] }`.
//! - Bytes `8 + N..`: raw little-endian tensor payload buffer.
//!
//! Rejects truncated buffers, oversized headers, invalid UTF-8/JSON, duplicate
//! JSON keys, unknown descriptor fields, unsupported dtypes, rank/shape
//! overflows, `begin > end`, out-of-bounds spans, misaligned `begin` offsets
//! (`begin % dtype.alignment() != 0`), overlapping spans, and `ResourceBudget`
//! violations (including `U8`/`I8`/`F16`/`BF16 -> F32` expansion bombs).

use std::collections::BTreeMap;
use std::fmt;

use libimg_core::{BudgetKind, ImgError, ImgResult, ResourceBudget};
use serde::Serialize;
use serde::de::{self, Deserialize, Deserializer, MapAccess, Visitor};

use crate::tensor::{
    AiTensor, BoundedDims, ModelManifest, TensorDType, TensorShape, bf16_to_f32, f16_to_f32,
    sha256_hex,
};

/// Hard ceiling on SafeTensors JSON header size (100 MB, matching the
/// SafeTensors format limit); also bounded by `ResourceBudget::max_metadata_bytes`.
pub const MAX_SAFETENSORS_HEADER_BYTES: u64 = 100_000_000;

/// Maximum number of tensor entries allowed in a single SafeTensors header.
pub const MAX_SAFETENSORS_TENSORS: usize = 65_536;

/// Maximum number of key-value pairs allowed inside `"__metadata__"`.
pub const MAX_SAFETENSORS_METADATA_ENTRIES: usize = 4_096;

/// Reserved SafeTensors header key for string-valued container metadata.
const METADATA_KEY: &str = "__metadata__";

/// Validated metadata for one tensor inside a [`SafeTensorsFile`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    /// Element data type.
    pub dtype: TensorDType,
    /// Validated row-major shape.
    pub shape: TensorShape,
    /// Byte span `[begin, end)` relative to the start of the data buffer.
    pub data_offsets: [usize; 2],
}

impl TensorInfo {
    /// Raw byte length (`end.saturating_sub(begin)`).
    #[inline]
    pub const fn byte_len(&self) -> usize {
        self.data_offsets[1].saturating_sub(self.data_offsets[0])
    }
}

/// Zero-copy borrowed view of one validated tensor inside a [`SafeTensorsFile`].
#[derive(Debug, Clone, Copy)]
pub struct TensorView<'a> {
    name: &'a str,
    info: &'a TensorInfo,
    bytes: &'a [u8],
}

impl<'a> TensorView<'a> {
    /// Tensor name in the SafeTensors header.
    #[inline]
    pub const fn name(&self) -> &'a str {
        self.name
    }

    /// Element dtype.
    #[inline]
    pub const fn dtype(&self) -> TensorDType {
        self.info.dtype
    }

    /// Validated shape.
    #[inline]
    pub const fn shape(&self) -> &'a TensorShape {
        &self.info.shape
    }

    /// Byte offsets `[begin, end)` relative to the data section.
    #[inline]
    pub const fn data_offsets(&self) -> [usize; 2] {
        self.info.data_offsets
    }

    /// Raw little-endian tensor bytes (zero-copy).
    #[inline]
    pub const fn raw_bytes(&self) -> &'a [u8] {
        self.bytes
    }

    /// Zero-copy `&[f32]` view when `dtype == F32`, the host is little-endian,
    /// and the backing slice pointer is 4-byte aligned in memory.
    #[inline]
    pub fn as_f32_slice(&self) -> Option<&'a [f32]> {
        if self.info.dtype != TensorDType::F32 || !cfg!(target_endian = "little") {
            return None;
        }
        bytemuck::try_cast_slice(self.bytes).ok()
    }

    /// Zero-copy `&[u8]` view when `dtype == U8`.
    #[inline]
    pub const fn as_u8_slice(&self) -> Option<&'a [u8]> {
        if matches!(self.info.dtype, TensorDType::U8) {
            Some(self.bytes)
        } else {
            None
        }
    }

    /// Zero-copy `&[i8]` view when `dtype == I8`.
    #[inline]
    pub fn as_i8_slice(&self) -> Option<&'a [i8]> {
        if self.info.dtype != TensorDType::I8 {
            return None;
        }
        bytemuck::try_cast_slice(self.bytes).ok()
    }

    /// Decode this tensor into an owned [`AiTensor`] (`f32`), checking the
    /// expanded `f32` byte size against `budget` before allocating.
    ///
    /// `I8` and `U8` are widened directly as unscaled numeric values; use
    /// [`Self::to_f32_tensor_dequant`] for affine-quantized `I8`/`U8` weights.
    pub fn to_f32_tensor(&self, budget: &ResourceBudget) -> ImgResult<AiTensor> {
        self.info.shape.check_budget(TensorDType::F32, budget)?;
        let n = self.info.shape.numel();
        let mut out = Vec::with_capacity(n);
        match self.info.dtype {
            TensorDType::F32 => {
                if let Some(aligned) = self.as_f32_slice() {
                    out.extend_from_slice(aligned);
                } else {
                    let (chunks, _) = self.bytes.as_chunks::<4>();
                    for &c in chunks {
                        out.push(f32::from_le_bytes(c));
                    }
                }
            }
            TensorDType::F16 => {
                let (chunks, _) = self.bytes.as_chunks::<2>();
                for &c in chunks {
                    out.push(f16_to_f32(u16::from_le_bytes(c)));
                }
            }
            TensorDType::BF16 => {
                let (chunks, _) = self.bytes.as_chunks::<2>();
                for &c in chunks {
                    out.push(bf16_to_f32(u16::from_le_bytes(c)));
                }
            }
            TensorDType::I8 => {
                for &b in self.bytes {
                    out.push(f32::from(b as i8));
                }
            }
            TensorDType::U8 => {
                for &b in self.bytes {
                    out.push(f32::from(b));
                }
            }
        }
        AiTensor::from_vec(self.info.shape.clone(), out)
    }

    /// Affine-dequantize an `I8` or `U8` tensor as `(q - zero_point) * scale`
    /// into an owned [`AiTensor`], failing closed on non-finite `scale` or
    /// non-integer dtype.
    pub fn to_f32_tensor_dequant(
        &self,
        scale: f32,
        zero_point: i32,
        budget: &ResourceBudget,
    ) -> ImgResult<AiTensor> {
        if !scale.is_finite() {
            return Err(ImgError::malformed(
                format!("dequantization scale for '{}' must be finite", self.name),
                None,
            ));
        }
        if !matches!(self.info.dtype, TensorDType::I8 | TensorDType::U8) {
            return Err(ImgError::unsupported(
                format!(
                    "affine dequantization expects I8 or U8 tensor, '{}' has {:?}",
                    self.name, self.info.dtype
                ),
                None,
            ));
        }
        self.info.shape.check_budget(TensorDType::F32, budget)?;
        let mut out = Vec::with_capacity(self.info.shape.numel());
        let zp = i64::from(zero_point);
        match self.info.dtype {
            TensorDType::I8 => {
                for &b in self.bytes {
                    let diff = (i64::from(b as i8) - zp) as f32;
                    out.push(diff * scale);
                }
            }
            TensorDType::U8 => {
                for &b in self.bytes {
                    let diff = (i64::from(b) - zp) as f32;
                    out.push(diff * scale);
                }
            }
            TensorDType::F32 | TensorDType::F16 | TensorDType::BF16 => {}
        }
        AiTensor::from_vec(self.info.shape.clone(), out)
    }
}

/// Validated, zero-copy reader over an in-memory `.safetensors` byte buffer.
#[derive(Debug, Clone)]
pub struct SafeTensorsFile<'a> {
    raw: &'a [u8],
    data: &'a [u8],
    header_len: usize,
    metadata: BTreeMap<String, String>,
    tensors: BTreeMap<String, TensorInfo>,
    total_tensor_bytes: u64,
}

impl<'a> SafeTensorsFile<'a> {
    /// Parse and strictly validate a `.safetensors` buffer against `budget`.
    pub fn from_bytes(bytes: &'a [u8], budget: &ResourceBudget) -> ImgResult<Self> {
        budget.validate()?;
        let total_len = bytes.len() as u64;
        budget.check_bytes_read(total_len)?;

        let Some((len_prefix, rest)) = bytes.split_first_chunk::<8>() else {
            return Err(ImgError::malformed_bounds(
                "safetensors buffer truncated before 8-byte header length",
                Some(0),
                8,
                total_len,
            ));
        };
        let header_len_u64 = u64::from_le_bytes(*len_prefix);
        if header_len_u64 == 0 {
            return Err(ImgError::malformed(
                "safetensors JSON header length must be non-zero",
                Some(0),
            ));
        }
        if header_len_u64 > MAX_SAFETENSORS_HEADER_BYTES {
            return Err(ImgError::budget_exceeded_at(
                BudgetKind::MetadataBytes,
                MAX_SAFETENSORS_HEADER_BYTES.min(budget.max_metadata_bytes),
                header_len_u64,
                0,
                "safetensors header exceeds maximum allowed size",
            ));
        }
        budget.check_metadata_bytes(header_len_u64)?;

        let data_start_u64 = 8u64.checked_add(header_len_u64).ok_or_else(|| {
            ImgError::overflow("safetensors_data_start", Some(8), Some(header_len_u64))
        })?;
        if data_start_u64 > total_len {
            return Err(ImgError::malformed_bounds(
                "safetensors buffer truncated inside JSON header",
                Some(8),
                data_start_u64,
                total_len,
            ));
        }
        let header_len = usize::try_from(header_len_u64).map_err(|_| {
            ImgError::overflow("safetensors_header_usize", Some(header_len_u64), None)
        })?;
        let (header_bytes, data) = rest.split_at(header_len);

        if header_bytes.first() != Some(&b'{') {
            return Err(ImgError::malformed(
                "safetensors JSON header must start with '{'",
                Some(8),
            ));
        }
        let header_str = std::str::from_utf8(header_bytes).map_err(|e| {
            ImgError::malformed(
                format!("safetensors header is not valid UTF-8: {e}"),
                Some(8 + e.valid_up_to() as u64),
            )
        })?;

        let parsed: RawHeader = serde_json::from_str(header_str).map_err(|e| {
            ImgError::malformed(format!("invalid safetensors JSON header: {e}"), Some(8))
        })?;

        let data_len_u64 = data.len() as u64;
        let mut tensors = BTreeMap::new();
        let mut spans: Vec<(u64, u64, String)> = Vec::with_capacity(parsed.tensors.len());
        let mut total_tensor_bytes = 0u64;

        for (name, entry) in parsed.tensors {
            if name.is_empty() {
                return Err(ImgError::malformed(
                    "safetensors tensor name must be non-empty",
                    Some(8),
                ));
            }
            let dtype = TensorDType::from_safetensors_name(&entry.dtype)?;
            let shape = TensorShape::from_u64_slice(&entry.shape)?;
            let expected_bytes = shape.check_budget(dtype, budget)?;

            let [begin, end] = entry.data_offsets;
            if begin > end {
                return Err(ImgError::malformed_bounds(
                    format!(
                        "safetensors tensor '{name}' has inverted data_offsets [{begin}, {end}]"
                    ),
                    Some(data_start_u64),
                    end,
                    begin,
                ));
            }
            if end > data_len_u64 {
                return Err(ImgError::malformed_bounds(
                    format!(
                        "safetensors tensor '{name}' span [{begin}, {end}) exceeds data length {data_len_u64}"
                    ),
                    Some(data_start_u64),
                    data_len_u64,
                    end,
                ));
            }
            let span_len = end - begin;
            if span_len != expected_bytes {
                return Err(ImgError::malformed_bounds(
                    format!(
                        "safetensors tensor '{name}' byte span ({span_len}) does not match shape*dtype ({expected_bytes})"
                    ),
                    Some(data_start_u64.saturating_add(begin)),
                    expected_bytes,
                    span_len,
                ));
            }
            let align = dtype.alignment() as u64;
            if !begin.is_multiple_of(align) {
                return Err(ImgError::malformed(
                    format!(
                        "safetensors tensor '{name}' offset {begin} is not {align}-byte aligned for {:?}",
                        dtype
                    ),
                    Some(data_start_u64.saturating_add(begin)),
                ));
            }

            total_tensor_bytes = total_tensor_bytes.checked_add(span_len).ok_or_else(|| {
                ImgError::overflow(
                    "safetensors_total_tensor_bytes",
                    Some(total_tensor_bytes),
                    Some(span_len),
                )
            })?;
            if total_tensor_bytes > budget.max_total_bytes {
                return Err(ImgError::budget_exceeded(
                    BudgetKind::TotalBytes,
                    budget.max_total_bytes,
                    total_tensor_bytes,
                ));
            }

            let begin_usize = usize::try_from(begin)
                .map_err(|_| ImgError::overflow("safetensors_begin_usize", Some(begin), None))?;
            let end_usize = usize::try_from(end)
                .map_err(|_| ImgError::overflow("safetensors_end_usize", Some(end), None))?;

            spans.push((begin, end, name.clone()));
            tensors.insert(
                name,
                TensorInfo {
                    dtype,
                    shape,
                    data_offsets: [begin_usize, end_usize],
                },
            );
        }

        // Reject overlapping spans (including zero-length spans strictly inside
        // a non-empty span). Alignment padding gaps between spans are permitted.
        spans.sort_by(|a, b| {
            a.0.cmp(&b.0)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.2.cmp(&b.2))
        });
        let mut prev: Option<(u64, &str)> = None;
        for (begin, end, name) in &spans {
            if let Some((prev_end, prev_name)) = prev
                && *begin < prev_end
            {
                return Err(ImgError::malformed(
                    format!(
                        "safetensors tensor '{name}' [{begin}, {end}) overlaps '{prev_name}' ending at {prev_end}"
                    ),
                    Some(data_start_u64.saturating_add(*begin)),
                ));
            }
            if *end > prev.map_or(0, |(pe, _)| pe) {
                prev = Some((*end, name.as_str()));
            }
        }

        Ok(Self {
            raw: bytes,
            data,
            header_len,
            metadata: parsed.metadata,
            tensors,
            total_tensor_bytes,
        })
    }

    /// Verify `bytes` against `manifest`'s SHA-256 digest (after checking
    /// `budget.max_bytes_read`) and parse as a [`SafeTensorsFile`].
    pub fn from_bytes_verified(
        bytes: &'a [u8],
        manifest: &ModelManifest,
        budget: &ResourceBudget,
    ) -> ImgResult<Self> {
        budget.validate()?;
        budget.check_bytes_read(bytes.len() as u64)?;
        manifest.verify_weights(bytes)?;
        Self::from_bytes(bytes, budget)
    }

    /// Compute the lowercase 64-hex SHA-256 digest of the full container buffer.
    pub fn sha256_hex(&self) -> String {
        sha256_hex(self.raw)
    }

    /// Byte length of the JSON header section (excluding the 8-byte length prefix).
    #[inline]
    pub const fn header_len(&self) -> usize {
        self.header_len
    }

    /// Byte length of the raw payload section.
    #[inline]
    pub const fn data_len(&self) -> usize {
        self.data.len()
    }

    /// Sum of validated tensor byte spans (excluding any alignment padding).
    #[inline]
    pub const fn total_tensor_bytes(&self) -> u64 {
        self.total_tensor_bytes
    }

    /// Number of tensors in the container.
    #[inline]
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    /// Returns `true` when the container holds zero tensors.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    /// Optional `"__metadata__"` key-value map (empty if omitted).
    #[inline]
    pub const fn metadata(&self) -> &BTreeMap<String, String> {
        &self.metadata
    }

    /// Sorted iterator over tensor names.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    /// Look up validated [`TensorInfo`] by name.
    pub fn info(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.get(name)
    }

    /// Borrow a zero-copy [`TensorView`] by name, failing closed if absent.
    pub fn tensor(&self, name: &str) -> ImgResult<TensorView<'_>> {
        let (key, info) = self.tensors.get_key_value(name).ok_or_else(|| {
            ImgError::malformed(format!("missing safetensors tensor '{name}'"), None)
        })?;
        let [begin, end] = info.data_offsets;
        Ok(TensorView {
            name: key.as_str(),
            info,
            bytes: &self.data[begin..end],
        })
    }

    /// Iterate over all tensors in deterministic lexicographical name order.
    pub fn iter(&self) -> impl Iterator<Item = TensorView<'_>> {
        self.tensors.iter().map(|(name, info)| TensorView {
            name: name.as_str(),
            info,
            bytes: &self.data[info.data_offsets[0]..info.data_offsets[1]],
        })
    }
}

/// Borrowed tensor entry passed to [`serialize_safetensors`].
#[derive(Debug, Clone, Copy)]
pub struct SafeTensorEntry<'a> {
    /// Non-empty tensor name (must not be `"__metadata__"`).
    pub name: &'a str,
    /// Element dtype.
    pub dtype: TensorDType,
    /// Row-major shape.
    pub shape: &'a TensorShape,
    /// Raw little-endian bytes of exact length `shape.byte_len(dtype)`.
    pub bytes: &'a [u8],
}

/// Deterministically serialize tensors (header keys sorted by name,
/// 8-byte-padded JSON header, payload spans ordered by descending dtype
/// alignment then name so every offset is both dtype-aligned and contiguous
/// with zero padding gaps) into a `.safetensors` byte buffer bounded by
/// `budget`.
pub fn serialize_safetensors(
    entries: &[SafeTensorEntry<'_>],
    metadata: Option<&BTreeMap<String, String>>,
    budget: &ResourceBudget,
) -> ImgResult<Vec<u8>> {
    budget.validate()?;
    if entries.len() > MAX_SAFETENSORS_TENSORS {
        return Err(ImgError::malformed_bounds(
            "safetensors tensor count exceeds MAX_SAFETENSORS_TENSORS",
            None,
            MAX_SAFETENSORS_TENSORS as u64,
            entries.len() as u64,
        ));
    }
    if let Some(meta) = metadata
        && meta.len() > MAX_SAFETENSORS_METADATA_ENTRIES
    {
        return Err(ImgError::malformed_bounds(
            "safetensors metadata entry count exceeds MAX_SAFETENSORS_METADATA_ENTRIES",
            None,
            MAX_SAFETENSORS_METADATA_ENTRIES as u64,
            meta.len() as u64,
        ));
    }

    let mut sorted: BTreeMap<&str, SafeTensorEntry<'_>> = BTreeMap::new();
    for &entry in entries {
        if entry.name.is_empty() || entry.name == METADATA_KEY {
            return Err(ImgError::malformed(
                format!("invalid safetensors tensor name '{}'", entry.name),
                None,
            ));
        }
        let expected = entry.shape.check_budget(entry.dtype, budget)?;
        if entry.bytes.len() as u64 != expected {
            return Err(ImgError::malformed_bounds(
                format!("safetensors entry '{}' byte length mismatch", entry.name),
                None,
                expected,
                entry.bytes.len() as u64,
            ));
        }
        if sorted.insert(entry.name, entry).is_some() {
            return Err(ImgError::malformed(
                format!("duplicate safetensors tensor name '{}'", entry.name),
                None,
            ));
        }
    }

    #[derive(Serialize)]
    struct HeaderEntry<'a> {
        dtype: &'static str,
        shape: &'a [usize],
        data_offsets: [u64; 2],
    }

    #[derive(Serialize)]
    #[serde(untagged)]
    enum HeaderVal<'a> {
        Meta(&'a BTreeMap<String, String>),
        Tensor(HeaderEntry<'a>),
    }

    let mut header_map: BTreeMap<&str, HeaderVal<'_>> = BTreeMap::new();
    if let Some(meta) = metadata
        && !meta.is_empty()
    {
        header_map.insert(METADATA_KEY, HeaderVal::Meta(meta));
    }

    // Order payload layout by `(Reverse(alignment), name)` while keeping
    // `header_map` sorted by `name`. Because every supported dtype has
    // power-of-two `byte_size == alignment` (4, 2, 1), all spans are naturally
    // aligned and strictly contiguous with zero padding gaps (compatible with
    // strict SafeTensors readers that reject `start != current_offset`).
    let mut ordered: Vec<(&str, &SafeTensorEntry<'_>)> =
        sorted.iter().map(|(&name, entry)| (name, entry)).collect();
    ordered.sort_by_key(|&(name, entry)| (core::cmp::Reverse(entry.dtype.alignment()), name));

    let mut cursor = 0u64;
    let mut layout: Vec<(u64, &[u8])> = Vec::with_capacity(ordered.len());
    for (name, entry) in ordered {
        let align = entry.dtype.alignment() as u64;
        let rem = cursor % align;
        if rem != 0 {
            cursor = cursor
                .checked_add(align - rem)
                .ok_or_else(|| ImgError::overflow("safetensors_align_pad", Some(cursor), None))?;
        }
        let begin = cursor;
        let end = begin
            .checked_add(entry.bytes.len() as u64)
            .ok_or_else(|| ImgError::overflow("safetensors_offset_end", Some(begin), None))?;
        cursor = end;
        layout.push((begin, entry.bytes));
        header_map.insert(
            name,
            HeaderVal::Tensor(HeaderEntry {
                dtype: entry.dtype.safetensors_name(),
                shape: entry.shape.dims(),
                data_offsets: [begin, end],
            }),
        );
    }

    struct BoundedHeaderWriter {
        buf: Vec<u8>,
        limit: u64,
        attempted: u64,
    }

    impl std::io::Write for BoundedHeaderWriter {
        fn write(&mut self, chunk: &[u8]) -> std::io::Result<usize> {
            let next = (self.buf.len() as u64).saturating_add(chunk.len() as u64);
            if next > self.limit {
                self.attempted = next;
                return Err(std::io::Error::other("safetensors header budget exceeded"));
            }
            self.buf.extend_from_slice(chunk);
            Ok(chunk.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    let header_limit = MAX_SAFETENSORS_HEADER_BYTES.min(budget.max_metadata_bytes);
    let mut writer = BoundedHeaderWriter {
        buf: Vec::new(),
        limit: header_limit,
        attempted: 0,
    };
    if let Err(e) = serde_json::to_writer(&mut writer, &header_map) {
        if writer.attempted > header_limit {
            return Err(ImgError::budget_exceeded(
                BudgetKind::MetadataBytes,
                header_limit,
                writer.attempted,
            ));
        }
        return Err(ImgError::malformed(
            format!("failed to encode safetensors header: {e}"),
            None,
        ));
    }
    let mut header_json = writer.buf;
    // Pad header with trailing ASCII spaces to an 8-byte boundary so `8 + N`
    // preserves 4/8-byte alignment for zero-copy `F32` views.
    let pad = (8 - (header_json.len() % 8)) % 8;
    let header_len_u64 = (header_json.len() as u64).saturating_add(pad as u64);
    if header_len_u64 > header_limit {
        return Err(ImgError::budget_exceeded(
            BudgetKind::MetadataBytes,
            header_limit,
            header_len_u64,
        ));
    }
    budget.check_metadata_bytes(header_len_u64)?;
    header_json.resize(header_json.len() + pad, b' ');

    let total_u64 = 8u64
        .checked_add(header_len_u64)
        .and_then(|v| v.checked_add(cursor))
        .ok_or_else(|| ImgError::overflow("safetensors_serialize_total", None, None))?;
    budget.check_alloc_bytes(total_u64)?;
    let total = usize::try_from(total_u64)
        .map_err(|_| ImgError::overflow("safetensors_serialize_usize", Some(total_u64), None))?;

    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&header_len_u64.to_le_bytes());
    out.extend_from_slice(&header_json);
    let data_base = out.len();
    for (begin, bytes) in layout {
        let target = data_base + (begin as usize);
        if out.len() < target {
            out.resize(target, 0);
        }
        out.extend_from_slice(bytes);
    }
    Ok(out)
}

// ============================================================================
// Strict duplicate-key-rejecting JSON header deserializers
// ============================================================================

struct RawHeader {
    metadata: BTreeMap<String, String>,
    tensors: BTreeMap<String, RawTensorEntry>,
}

struct StrictMetadata(BTreeMap<String, String>);

impl<'de> Deserialize<'de> for StrictMetadata {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct MetaVisitor;
        impl<'de> Visitor<'de> for MetaVisitor {
            type Value = StrictMetadata;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a JSON object mapping unique string keys to string values")
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut out = BTreeMap::new();
                while let Some(key) = map.next_key::<String>()? {
                    if out.len() >= MAX_SAFETENSORS_METADATA_ENTRIES {
                        return Err(de::Error::custom(format!(
                            "__metadata__ exceeds {MAX_SAFETENSORS_METADATA_ENTRIES} entries"
                        )));
                    }
                    let val = map.next_value::<String>()?;
                    if out.insert(key.clone(), val).is_some() {
                        return Err(de::Error::custom(format!(
                            "duplicate __metadata__ key '{key}'"
                        )));
                    }
                }
                Ok(StrictMetadata(out))
            }
        }
        deserializer.deserialize_map(MetaVisitor)
    }
}

struct RawTensorEntry {
    dtype: String,
    shape: Vec<u64>,
    data_offsets: [u64; 2],
}

impl<'de> Deserialize<'de> for RawTensorEntry {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct EntryVisitor;
        impl<'de> Visitor<'de> for EntryVisitor {
            type Value = RawTensorEntry;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a tensor descriptor object with dtype, shape, and data_offsets")
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut dtype: Option<String> = None;
                let mut shape: Option<Vec<u64>> = None;
                let mut data_offsets: Option<[u64; 2]> = None;

                while let Some(key) = map.next_key::<String>()? {
                    match key.as_str() {
                        "dtype" => {
                            if dtype.is_some() {
                                return Err(de::Error::duplicate_field("dtype"));
                            }
                            dtype = Some(map.next_value()?);
                        }
                        "shape" => {
                            if shape.is_some() {
                                return Err(de::Error::duplicate_field("shape"));
                            }
                            shape = Some(map.next_value::<BoundedDims>()?.0);
                        }
                        "data_offsets" => {
                            if data_offsets.is_some() {
                                return Err(de::Error::duplicate_field("data_offsets"));
                            }
                            data_offsets = Some(map.next_value()?);
                        }
                        other => {
                            return Err(de::Error::unknown_field(
                                other,
                                &["dtype", "shape", "data_offsets"],
                            ));
                        }
                    }
                }

                Ok(RawTensorEntry {
                    dtype: dtype.ok_or_else(|| de::Error::missing_field("dtype"))?,
                    shape: shape.ok_or_else(|| de::Error::missing_field("shape"))?,
                    data_offsets: data_offsets
                        .ok_or_else(|| de::Error::missing_field("data_offsets"))?,
                })
            }
        }
        deserializer.deserialize_map(EntryVisitor)
    }
}

impl<'de> Deserialize<'de> for RawHeader {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct HeaderVisitor;
        impl<'de> Visitor<'de> for HeaderVisitor {
            type Value = RawHeader;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a SafeTensors JSON header object")
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut seen_metadata = false;
                let mut metadata = BTreeMap::new();
                let mut tensors = BTreeMap::new();

                while let Some(key) = map.next_key::<String>()? {
                    if key == METADATA_KEY {
                        if seen_metadata {
                            return Err(de::Error::duplicate_field(METADATA_KEY));
                        }
                        seen_metadata = true;
                        metadata = map.next_value::<StrictMetadata>()?.0;
                    } else {
                        if tensors.len() >= MAX_SAFETENSORS_TENSORS {
                            return Err(de::Error::custom(format!(
                                "safetensors header exceeds {MAX_SAFETENSORS_TENSORS} tensors"
                            )));
                        }
                        let entry = map.next_value::<RawTensorEntry>()?;
                        if tensors.insert(key.clone(), entry).is_some() {
                            return Err(de::Error::custom(format!(
                                "duplicate safetensors tensor key '{key}'"
                            )));
                        }
                    }
                }

                Ok(RawHeader { metadata, tensors })
            }
        }
        deserializer.deserialize_map(HeaderVisitor)
    }
}
